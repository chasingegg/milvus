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
	"io"

	"github.com/milvus-io/milvus/internal/util/reduce"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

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

// NewGroupPageReducer applies the ordered stream reducer to each complete window.
func NewGroupPageReducer(req *internalpb.SearchRequest, children []ReduceStream, chunkBytes int, options reduce.GroupPageOptions) ReduceStream {
	newStream := NewReduceStream
	if options.Shard {
		newStream = NewShardReduceStream
	}
	return reduce.NewGroupPager(req, children, options, func(target int64, pages []*reduce.GroupPage) (*reduce.GroupPage, error) {
		readers := make([]ReduceStream, len(pages))
		for i, page := range pages {
			readers[i] = &snapshotReader{page.Chunks}
		}
		stream, err := newStream(req, readers, chunkBytes)
		if err != nil {
			return nil, err
		}
		defer stream.Close()
		ordered := stream.(*OrderedReduceStream)
		ordered.limit = target
		if page, err := ordered.integerGroupPage(pages); page != nil || err != nil {
			return page, err
		}
		return reduce.ReadGroupPage(stream, req.GetTopk())
	})
}
