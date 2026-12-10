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

package reducestream

import (
	"errors"
	"io"
	"math"
	"sort"
	"sync"
	"sync/atomic"

	"golang.org/x/sync/errgroup"

	"github.com/milvus-io/milvus/internal/util/reduce"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Page quotas count groups. RPC chunks still obey the byte budget.
type groupChild struct {
	stream ReduceStream
	page   *reduce.GroupPage
	quota  int64
}

type groupPageReducer struct {
	request    *internalpb.SearchRequest
	children   []groupChild
	shard      bool
	chunkBytes int
	output     []*internalpb.SearchResults
	draining   bool
	closed     atomic.Bool
	closeOnce  sync.Once
	closeErr   error
}

// NewGroupPageReducer merges worker snapshots within a vchannel or shard snapshots at Proxy.
func NewGroupPageReducer(req *internalpb.SearchRequest, children []ReduceStream, chunkBytes int, shard bool) ReduceStream {
	s := &groupPageReducer{request: req, chunkBytes: chunkBytes, shard: shard, children: make([]groupChild, len(children))}
	for i, c := range children {
		s.children[i].stream = c
	}
	return s
}

type snapshotReader struct{ chunks []*internalpb.SearchResults }

func (s *snapshotReader) Recv() (*internalpb.SearchResults, error) {
	if len(s.chunks) == 0 {
		return nil, io.EOF
	}
	c := s.chunks[0]
	s.chunks = s.chunks[1:]
	return c, nil
}
func (s *snapshotReader) Close() error { return nil }
func (s *snapshotReader) Interrupt() (*internalpb.SearchResults, error) {
	return nil, merr.ErrServiceUnimplemented
}

func (s *groupPageReducer) merge(target int64) (*reduce.GroupPage, error) {
	readers := make([]ReduceStream, len(s.children))
	for i, c := range s.children {
		readers[i] = &snapshotReader{c.page.Chunks}
	}
	newStream := NewReduceStream
	if s.shard {
		newStream = NewShardReduceStream
	}
	stream, err := newStream(s.request, readers, s.chunkBytes)
	if err != nil {
		return nil, err
	}
	defer stream.Close()
	stream.(*OrderedReduceStream).limit = target
	return reduce.ReadGroupPage(stream, s.request.GetTopk())
}

func (s *groupPageReducer) fetch(quotas []int64) error {
	var g errgroup.Group
	var first error
	var once sync.Once
	for i, k := range quotas {
		if k == 0 {
			continue
		}
		g.Go(func() error {
			child := &s.children[i]
			page, err := reduce.ReadGroupPage(child.stream, k)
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
func (s *groupPageReducer) ranks(q int, score float32) int64 {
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
func (s *groupPageReducer) knownShort(target int64) bool {
	if s.request.GetNq() != 1 || len(s.request.GetGroupByFieldIds()) > 1 {
		return false
	}
	id := s.request.GetGroupByFieldId()
	if ids := s.request.GetGroupByFieldIds(); len(ids) > 0 {
		id = ids[0]
	}
	keys := make(map[int64]struct{})
	expandable := false
	for _, c := range s.children {
		if c.page.End != nil && c.page.End.HasMore[0] && c.quota < s.request.GetTopk() {
			expandable = true
		}
		for _, chunk := range c.page.Chunks {
			data := chunk.GetResultData()
			if data == nil {
				return false
			}
			if len(data.Scores) == 0 {
				continue
			}
			field := reduce.FindGroupByFieldData(data, id, true)
			if field == nil || len(field.GetValidData()) > 0 {
				return false
			}
			ints := field.GetScalars().GetIntData().GetData()
			longs := field.GetScalars().GetLongData().GetData()
			if len(ints)+len(longs) != len(data.Scores) {
				return false
			}
			for _, v := range ints {
				keys[int64(v)] = struct{}{}
			}
			for _, v := range longs {
				keys[v] = struct{}{}
			}
			if int64(len(keys)) >= target {
				return false
			}
		}
	}
	return expandable
}

func (s *groupPageReducer) Page(target int64) (*reduce.GroupPage, error) {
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
	firstShardPage := s.shard && target < s.request.GetTopk() && len(s.children) > 0 && s.children[0].page == nil
	for i, c := range s.children {
		if c.page == nil {
			quotas[i] = share
		}
	}
	for {
		if err := s.fetch(quotas); err != nil {
			return nil, err
		}
		var out *reduce.GroupPage
		counts := make([]int64, nq)
		if firstShardPage || !s.knownShort(target) {
			var err error
			out, err = s.merge(target)
			if err != nil {
				return nil, err
			}
			for _, chunk := range out.Chunks {
				for q, n := range chunk.GetResultData().GetTopks() {
					counts[q] += n
				}
			}
		}
		end := &viewpb.GroupByPageEnd{NextScores: make([]float32, nq), HasMore: make([]bool, nq)}
		clear(quotas)
		need := make([]bool, len(quotas))
		rowTarget := target
		if !s.shard {
			rowTarget = max(0, target-s.request.GetOffset())
		}
		size := max(int64(1), s.request.GetGroupSize())
		for q := 0; q < nq; q++ {
			best := float32(-math.MaxFloat32)
			for _, c := range s.children {
				if e := c.page.End; e != nil && e.HasMore[q] && c.quota < s.request.GetTopk() {
					end.HasMore[q] = true
					best = max(best, e.NextScores[q])
				}
			}
			end.NextScores[q] = best
			if firstShardPage || !end.HasMore[q] || counts[q] >= rowTarget*size {
				continue
			}
			threshold := s.ranks(q, best) + share*size
			for i, c := range s.children {
				if e := c.page.End; e != nil && e.HasMore[q] && c.quota < s.request.GetTopk() && (e.NextScores[q] == best || s.ranks(q, e.NextScores[q]) < threshold) {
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
			if out == nil {
				var err error
				out, err = s.merge(target)
				if err != nil {
					return nil, err
				}
			}
			out.End = end
			if s.shard && target < s.request.GetTopk() {
				reduce.MarkGroupPageBoundary(end, out.Chunks, target)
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

func (s *groupPageReducer) Recv() (*internalpb.SearchResults, error) {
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

func (s *groupPageReducer) Close() error {
	s.closed.Store(true)
	return s.closeChildren()
}

func (s *groupPageReducer) closeChildren() error {
	s.closeOnce.Do(func() {
		for i := range s.children {
			s.closeErr = errors.Join(s.closeErr, s.children[i].stream.Close())
		}
	})
	return s.closeErr
}
func (s *groupPageReducer) Interrupt() (*internalpb.SearchResults, error) {
	return nil, merr.ErrServiceUnimplemented
}
