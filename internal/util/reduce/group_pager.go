// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package reduce

import (
	"errors"
	"io"
	"math"
	"slices"
	"sort"
	"sync"
	"sync/atomic"

	"golang.org/x/sync/errgroup"

	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Page quotas count groups. RPC chunks still obey the byte budget.
type groupChild struct {
	stream ReduceStream[*internalpb.SearchResults]
	page   *GroupPage
	quota  int64
}

// GroupPageOptions applies to one level of the request's quota scheduler.
// The zero value keeps the quantity-first stopping rule.
type GroupPageOptions struct {
	Shard      bool
	ScoreAware bool
}

// GroupPager coordinates cumulative group quotas independently of the reducer.
// A merge sees one complete, immutable candidate window per child.
type GroupPager struct {
	request    *internalpb.SearchRequest
	children   []groupChild
	options    GroupPageOptions
	mergePages GroupPageMerge
	output     []*internalpb.SearchResults
	draining   bool
	closed     atomic.Bool
	closeOnce  sync.Once
	closeErr   error
}

// GroupPageMerge reduces the visible windows to at most target groups per query.
type GroupPageMerge func(target int64, pages []*GroupPage) (*GroupPage, error)

func NewGroupPager(req *internalpb.SearchRequest, children []ReduceStream[*internalpb.SearchResults], options GroupPageOptions, merge GroupPageMerge) *GroupPager {
	s := &GroupPager{request: req, options: options, mergePages: merge, children: make([]groupChild, len(children))}
	for i, child := range children {
		s.children[i].stream = child
	}
	return s
}

func (s *GroupPager) merge(target int64) (*GroupPage, error) {
	pages := make([]*GroupPage, len(s.children))
	for i, child := range s.children {
		pages[i] = child.page
	}
	return s.mergePages(target, pages)
}

func (s *GroupPager) fetch(quotas []int64) error {
	var g errgroup.Group
	var first error
	var once sync.Once
	for i, k := range quotas {
		if k == 0 {
			continue
		}
		g.Go(func() error {
			child := &s.children[i]
			page, err := ReadGroupPage(child.stream, k)
			if err != nil {
				once.Do(func() {
					first = err
					_ = s.Close()
				})
				return err
			}
			child.page = page
			child.quota = k
			return nil
		})
	}
	_ = g.Wait()
	return first
}

// Count sorted hits strictly ahead of a candidate frontier, independently for
// each query. These ranks choose peers to pull together when groups overlap.
func (s *GroupPager) ranks(q int, score float32) int64 {
	var n int64
	for _, child := range s.children {
		for _, chunk := range child.page.Chunks {
			data := chunk.GetResultData()
			if q >= len(data.GetTopks()) {
				continue
			}
			var off int64
			for _, k := range data.Topks[:q] {
				off += k
			}
			size := data.Topks[q]
			if off < 0 || size < 0 || off > int64(len(data.Scores))-size {
				continue
			}
			n += int64(sort.Search(int(size), func(i int) bool { return data.Scores[off+int64(i)] <= score }))
		}
	}
	return n
}

// For scalar integer grouping a union of visible group keys gives an upper
// bound before PK deduplication. A short union needs another page regardless
// of score order. This skips building and encoding a doomed intermediate result.
func (s *GroupPager) integerGroupCount(target int64) (int64, bool) {
	if s.request.GetNq() != 1 || len(s.request.GetGroupByFieldIds()) > 1 {
		return 0, false
	}
	id := s.request.GetGroupByFieldId()
	if ids := s.request.GetGroupByFieldIds(); len(ids) > 0 {
		id = ids[0]
	}
	keys := make(map[int64]struct{})
	for _, c := range s.children {
		for _, chunk := range c.page.Chunks {
			data := chunk.GetResultData()
			if data == nil {
				return 0, false
			}
			if len(data.Scores) == 0 {
				continue
			}
			field := FindGroupByFieldData(data, id, true)
			if field == nil || slices.Contains(field.GetValidData(), false) {
				return 0, false
			}
			ints := field.GetScalars().GetIntData().GetData()
			longs := field.GetScalars().GetLongData().GetData()
			if len(ints)+len(longs) != len(data.Scores) {
				return 0, false
			}
			for _, v := range ints {
				keys[int64(v)] = struct{}{}
			}
			for _, v := range longs {
				keys[v] = struct{}{}
			}
			if int64(len(keys)) >= target {
				return target, true
			}
		}
	}
	return int64(len(keys)), true
}

// CollectBatch returns the winning shard windows, before Proxy applies its
// ordinary batch reduction, offset and ordering. Each shard produces one result.
func (s *GroupPager) CollectBatch() ([]*internalpb.SearchResults, error) {
	_, err := s.advance(s.request.GetTopk(), true)
	closeErr := s.Close()
	if err != nil {
		return nil, err
	}
	if closeErr != nil {
		return nil, closeErr
	}
	results := make([]*internalpb.SearchResults, len(s.children))
	for i, c := range s.children {
		if len(c.page.Chunks) != 1 {
			return nil, merr.WrapErrServiceInternalMsg("expected one batch result for shard %d", i)
		}
		results[i] = c.page.Chunks[0]
	}
	return results, nil
}

func (s *GroupPager) Page(target int64) (*GroupPage, error) {
	return s.advance(target, false)
}

func (s *GroupPager) advance(target int64, collect bool) (*GroupPage, error) {
	if s.closed.Load() {
		return nil, io.ErrClosedPipe
	}
	if target <= 0 || target > s.request.GetTopk() || s.request.GetNq() <= 0 {
		return nil, merr.WrapErrServiceInternalMsg("invalid group page target %d or query count %d", target, s.request.GetNq())
	}
	nq := int(s.request.GetNq())
	width := max(1, int64(len(s.children)))
	share := 1 + (target-1)/width
	quotas := make([]int64, len(s.children))
	// Let the global reducer see every shard's initial frontier before any
	// vchannel spends another round filling its share.
	firstShardPage := s.options.Shard && target < s.request.GetTopk() && len(s.children) > 0 && s.children[0].page == nil
	for i, c := range s.children {
		if c.page == nil {
			quotas[i] = share
		}
	}
	for {
		if err := s.fetch(quotas); err != nil {
			return nil, err
		}
		end := &viewpb.GroupByPageEnd{NextScores: make([]float32, nq), HasMore: make([]bool, nq)}
		for q := range end.HasMore {
			best := float32(-math.MaxFloat32)
			for _, c := range s.children {
				if e := c.page.End; e != nil && e.HasMore[q] && c.quota < s.request.GetTopk() {
					end.HasMore[q] = true
					best = max(best, e.NextScores[q])
				}
			}
			end.NextScores[q] = best
		}
		expandable := slices.Contains(end.HasMore, true)
		if collect && !expandable {
			return nil, nil
		}
		var out *GroupPage
		counts := make([]int64, nq)
		// Batch mode leaves the final merge to Proxy. For one integer key
		// and one member, the key union of the deduplicated shard results
		// determines whether another round is needed without copying rows.
		var n int64
		var known bool
		if !firstShardPage && expandable {
			n, known = s.integerGroupCount(target)
		}
		if collect && !s.options.ScoreAware && known && n >= target && s.request.GetGroupSize() <= 1 {
			return nil, nil
		}
		// A full window may still need a higher-scoring group or a better
		// member of a selected group. Only reduced rows establish the cutoff.
		var cutoffs []float32
		if s.options.ScoreAware && expandable && !firstShardPage {
			cutoffs = make([]float32, nq)
			for q := range cutoffs {
				cutoffs[q] = math.MaxFloat32
			}
		}
		if !known || n >= target {
			var err error
			out, err = s.merge(target)
			if err != nil {
				return nil, err
			}
			for _, chunk := range out.Chunks {
				data := chunk.GetResultData()
				var offset int64
				for q, n := range data.GetTopks() {
					counts[q] += n
					if cutoffs != nil && n > 0 {
						// Both reducers use higher-is-better scores here, including
						// negated L2. A query may span several response chunks.
						cutoffs[q] = min(cutoffs[q], slices.Min(data.Scores[offset:offset+n]))
					}
					offset += n
				}
			}
		}
		clear(quotas)
		need := make([]bool, len(quotas))
		rowTarget := target
		if !s.options.Shard && !collect {
			rowTarget = max(0, target-s.request.GetOffset())
		}
		size := max(int64(1), s.request.GetGroupSize())
		for q := 0; q < nq; q++ {
			best := end.NextScores[q]
			if firstShardPage || !end.HasMore[q] {
				continue
			}
			full := counts[q] >= rowTarget*size
			if full && (cutoffs == nil || best < cutoffs[q]) {
				continue
			}
			// Keep the normal rank lookahead for competing sources. Resolve
			// the best frontier first and recheck weaker peers after merging.
			threshold := s.ranks(q, best) + share*size
			for i, c := range s.children {
				e := c.page.End
				if e == nil || !e.HasMore[q] || c.quota >= s.request.GetTopk() {
					continue
				}
				score := e.NextScores[q]
				// A frontier has no tie-breaking PK. Read equal scores too.
				if full && score < cutoffs[q] {
					continue
				}
				if score == best || s.ranks(q, score) < threshold {
					need[i] = true
				}
			}
		}
		active := int64(0)
		for _, v := range need {
			if v {
				active++
			}
		}
		if active == 0 {
			if collect {
				return nil, nil
			}
			if out == nil {
				var err error
				out, err = s.merge(target)
				if err != nil {
					return nil, err
				}
			}
			out.End = end
			if s.options.Shard && target < s.request.GetTopk() {
				MarkGroupPageBoundary(end, out.Chunks, target)
			}
			return out, nil
		}
		for i, v := range need {
			if v {
				previous := s.children[i].quota
				// Reserve half a share for overlapping keys. Geometric growth
				// bounds the number of rounds even with heavy duplication.
				quotas[i] = min(s.request.GetTopk(), max(previous+(previous+1)/2, 1+(target-1)/active+(share+1)/2))
			}
		}
	}
}

func (s *GroupPager) Recv() (*internalpb.SearchResults, error) {
	if s.closed.Load() {
		return nil, io.ErrClosedPipe
	}
	if !s.draining {
		page, err := s.Page(s.request.GetTopk())
		if err != nil {
			return nil, err
		}
		s.output = page.Chunks
		s.draining = true
		if err := s.closeChildren(); err != nil {
			return nil, err
		}
	}
	if len(s.output) == 0 {
		return nil, io.EOF
	}
	c := s.output[0]
	s.output = s.output[1:]
	return c, nil
}

func (s *GroupPager) Close() error {
	s.closed.Store(true)
	return s.closeChildren()
}

func (s *GroupPager) closeChildren() error {
	s.closeOnce.Do(func() {
		for i := range s.children {
			s.closeErr = errors.Join(s.closeErr, s.children[i].stream.Close())
		}
	})
	return s.closeErr
}
func (s *GroupPager) Interrupt() (*internalpb.SearchResults, error) {
	return nil, merr.ErrServiceUnimplemented
}
