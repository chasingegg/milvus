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
	"context"
	"errors"
	"io"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// GroupPage replaces the previous snapshot from this child. Chunk boundaries
// bound gRPC message size independently of the logical candidate quota.
type GroupPage struct {
	Chunks []*internalpb.SearchResults
	End    *viewpb.GroupByPageEnd
}

// GroupPageSource serves serial, cumulative group quotas. A nil End marks a terminal response.
type GroupPageSource interface {
	Page(target int64) (*GroupPage, error)
}

// ReadGroupPage accepts a batch-only peer as a single terminal snapshot.
func ReadGroupPage(s ReduceStream[*internalpb.SearchResults], target int64) (*GroupPage, error) {
	if pages, ok := s.(GroupPageSource); ok {
		return pages.Page(target)
	}
	page := &GroupPage{}
	for {
		chunk, err := s.Recv()
		if errors.Is(err, io.EOF) {
			return page, nil
		}
		if err != nil {
			return nil, err
		}
		page.Chunks = append(page.Chunks, chunk)
	}
}

type groupPageRPC struct {
	client             viewpb.ViewQueryService_SearchOnViewStreamClient
	cancel             context.CancelFunc
	sendMu             sync.Mutex
	closeOnce          sync.Once
	closed             atomic.Bool
	closeErr           error
	quota, maximum, nq int64
	started            bool
	acceptUpdates      bool
	// Only a completed update can become a reference base for the next quota.
	previous    []*internalpb.SearchResults
	initialPage *GroupPage
	output      []*internalpb.SearchResults
	draining    bool
}

func (s *groupPageRPC) Page(target int64) (*GroupPage, error) {
	if s.closed.Load() {
		return nil, io.ErrClosedPipe
	}
	if target <= 0 || target > s.maximum {
		return nil, merr.WrapErrServiceInternalMsg("group cursor quota %d outside [1, %d]", target, s.maximum)
	}
	// The initial quota is dispatched concurrently with shard setup. A replan
	// or a caller consuming the complete stream may ask for another window.
	if s.initialPage != nil && target <= s.quota {
		return s.initialPage, nil
	}
	first := !s.started
	page, err := s.readPage(target)
	if err != nil {
		return nil, err
	}
	if first && target < s.quota {
		s.initialPage = page
	}
	if first && target > s.quota && slices.Contains(page.End.GetHasMore(), true) {
		return s.readPage(target)
	}
	return page, nil
}

func (s *groupPageRPC) readPage(target int64) (*GroupPage, error) {
	if s.started {
		s.initialPage = nil
		if target <= s.quota || target > s.maximum {
			return nil, merr.WrapErrServiceInternalMsg("invalid group cursor advance from %d to %d", s.quota, target)
		}
		s.sendMu.Lock()
		err := s.client.Send(&viewpb.SearchOnViewStreamRequest{Payload: &viewpb.SearchOnViewStreamRequest_NextGroupQuota{NextGroupQuota: target}})
		s.sendMu.Unlock()
		if err != nil && !errors.Is(err, io.EOF) {
			return nil, err
		}
		s.quota = target
	}
	first := !s.started
	s.started = true
	updating := false
	page := &GroupPage{}
	for {
		response, err := s.client.Recv()
		// Old workers ignore the optional quota and finish their complete result.
		if errors.Is(err, io.EOF) && first && !updating {
			return page, nil
		}
		if errors.Is(err, io.EOF) {
			return nil, merr.WrapErrServiceInternalMsg("group cursor closed before its page boundary")
		}
		if err != nil {
			return nil, err
		}
		end := response.GetGroupPageEnd()
		if frame := response.GetGroupUpdate(); frame != nil {
			if !s.acceptUpdates || (!updating && len(page.Chunks) != 0) || len(frame.Blocks) == 0 {
				return nil, merr.WrapErrServiceInternalMsg("unexpected group update frame")
			}
			updating = true
			if err := applyGroupBlocks(page, s.previous, frame); err != nil {
				return nil, err
			}
			if frame.End == nil {
				s.sendMu.Lock()
				err := s.client.Send(&viewpb.SearchOnViewStreamRequest{Payload: &viewpb.SearchOnViewStreamRequest_NextGroupFrame{NextGroupFrame: true}})
				s.sendMu.Unlock()
				if err != nil && !errors.Is(err, io.EOF) {
					return nil, err
				}
				continue
			}
			end = frame.End
		} else if updating || s.previous != nil {
			return nil, merr.WrapErrServiceInternalMsg("group update missing continuation frame")
		} else if chunk := response.GetChunk(); chunk != nil {
			page.Chunks = append(page.Chunks, chunk)
			continue
		}
		if end == nil || int64(len(end.HasMore)) != s.nq || len(end.NextScores) != len(end.HasMore) {
			return nil, merr.WrapErrServiceInternalMsg("invalid group cursor page boundary")
		}
		if updating {
			s.previous = page.Chunks
			page.Chunks = groupPageReadView(s.previous)
		}
		page.End = end
		return page, nil
	}
}

func (s *groupPageRPC) Recv() (*internalpb.SearchResults, error) {
	if s.closed.Load() {
		return nil, io.ErrClosedPipe
	}
	if !s.draining {
		p, err := s.Page(s.maximum)
		if err != nil {
			return nil, err
		}
		s.draining = true
		s.output = p.Chunks
	}
	if len(s.output) == 0 {
		return nil, io.EOF
	}
	c := s.output[0]
	s.output = s.output[1:]
	return c, nil
}

func (s *groupPageRPC) Close() error {
	s.closeOnce.Do(func() {
		s.closed.Store(true)
		s.cancel()
		s.sendMu.Lock()
		defer s.sendMu.Unlock()
		s.closeErr = s.client.CloseSend()
	})
	return s.closeErr
}
func (s *groupPageRPC) Interrupt() (*internalpb.SearchResults, error) {
	return nil, merr.ErrServiceUnimplemented
}

// MarkGroupPageBoundary accounts for buffered candidates beyond the published window,
// even if its ANN iterator is exhausted. The last admitted group's score gives
// the parent a conservative scheduling hint. A larger quota exposes the tail.
func MarkGroupPageBoundary(end *viewpb.GroupByPageEnd, chunks []*internalpb.SearchResults, quota int64) {
	seen := make([]int64, len(end.HasMore))
	for _, chunk := range chunks {
		data := chunk.GetResultData()
		off := int64(0)
		for q, n := range data.GetTopks() {
			if seen[q] < quota && seen[q]+n >= quota {
				score := data.Scores[off+quota-seen[q]-1]
				if !end.HasMore[q] || score > end.NextScores[q] {
					end.NextScores[q] = score
				}
				end.HasMore[q] = true
			}
			seen[q] += n
			off += n
		}
	}
}
