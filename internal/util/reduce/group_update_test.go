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
	"io"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

type updateFrames struct {
	viewpb.ViewQueryService_SearchOnViewStreamClient
	frames []*viewpb.SearchOnViewStreamResponse
	sent   []*viewpb.SearchOnViewStreamRequest
}

func (f *updateFrames) Send(r *viewpb.SearchOnViewStreamRequest) error {
	f.sent = append(f.sent, r)
	return nil
}
func (f *updateFrames) Recv() (*viewpb.SearchOnViewStreamResponse, error) {
	if len(f.frames) == 0 {
		return nil, io.EOF
	}
	r := f.frames[0]
	f.frames = f.frames[1:]
	return r, nil
}

func TestGroupUpdateReaderAcceptsOlderWorker(t *testing.T) {
	first := &internalpb.SearchResults{ReqID: 1}
	second := &internalpb.SearchResults{ReqID: 2}
	end := func(more bool) *viewpb.SearchOnViewStreamResponse {
		return &viewpb.SearchOnViewStreamResponse{Payload: &viewpb.SearchOnViewStreamResponse_GroupPageEnd{
			GroupPageEnd: &viewpb.GroupByPageEnd{HasMore: []bool{more}, NextScores: []float32{0}},
		}}
	}
	f := &updateFrames{frames: []*viewpb.SearchOnViewStreamResponse{
		{Payload: &viewpb.SearchOnViewStreamResponse_Chunk{Chunk: first}}, end(true),
		{Payload: &viewpb.SearchOnViewStreamResponse_Chunk{Chunk: second}}, end(false),
	}}
	s := &groupPageRPC{client: f, acceptUpdates: true, quota: 1, maximum: 5, nq: 1}
	page, err := s.Page(1)
	require.NoError(t, err)
	require.Equal(t, []*internalpb.SearchResults{first}, page.Chunks)
	page, err = s.Page(5)
	require.NoError(t, err)
	require.Equal(t, []*internalpb.SearchResults{second}, page.Chunks)
	require.Len(t, f.sent, 1)
	require.EqualValues(t, 5, f.sent[0].GetNextGroupQuota())
}

func TestGroupUpdatesRejectIncompleteOrInvalidWindows(t *testing.T) {
	for _, tc := range []struct {
		name  string
		block *viewpb.GroupByBlock
		end   *viewpb.GroupByPageEnd
	}{
		{"truncated", &viewpb.GroupByBlock{Value: &viewpb.GroupByBlock_Rows{Rows: &internalpb.SearchResults{ResultData: &schemapb.SearchResultData{NumQueries: 1, TopK: 5, Topks: []int64{0}}}}}, nil},
		{"unknown block", &viewpb.GroupByBlock{Value: &viewpb.GroupByBlock_Retained{Retained: &viewpb.GroupByBlockRange{PreviousBlock: 4, Count: 1}}}, &viewpb.GroupByPageEnd{}},
		{"empty block", &viewpb.GroupByBlock{}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &updateFrames{frames: []*viewpb.SearchOnViewStreamResponse{{Payload: &viewpb.SearchOnViewStreamResponse_GroupUpdate{GroupUpdate: &viewpb.GroupByUpdate{Blocks: []*viewpb.GroupByBlock{tc.block}, End: tc.end}}}}}
			s := &groupPageRPC{client: f, quota: 1, maximum: 5, nq: 1, acceptUpdates: true}
			page, err := s.Page(1)
			require.ErrorIs(t, err, merr.ErrServiceInternal)
			require.Nil(t, page)
			require.Nil(t, s.previous)
		})
	}
}

func TestRetainedGroupRangeHandlesNullableKeysAndElements(t *testing.T) {
	b, err := typeutil.NewFieldDataBuilder(schemapb.DataType_VarChar, true, 4)
	require.NoError(t, err)
	for _, v := range []any{"x", nil, "z", nil} {
		b.Add(v)
	}
	field := b.Build()
	field.FieldId = 201
	data := &schemapb.SearchResultData{NumQueries: 2, TopK: 8, Topks: []int64{0, 4}, Scores: []float32{5, 4, 3, 2},
		Ids:                &schemapb.IDs{IdField: &schemapb.IDs_StrId{StrId: &schemapb.StringArray{Data: []string{"a", "b", "b", "c"}}}},
		GroupByFieldValues: []*schemapb.FieldData{field}, ElementIndices: &schemapb.LongArray{Data: []int64{0, 1, 2, 0}}}
	chunks := []*internalpb.SearchResults{GroupCandidateChunk(data)}
	chunk, err := retainedGroupBlock(chunks, &viewpb.GroupByBlockRange{First: 1, Count: 2})
	require.NoError(t, err)
	d := chunk.ResultData
	require.Equal(t, []int64{0, 2}, d.Topks)
	require.Equal(t, []int64{1, 2}, d.ElementIndices.Data)
	require.Equal(t, []string{"b", "b"}, d.Ids.GetStrId().Data)
	// The normal reducer can normalize the grouping fields on its read view.
	views := groupPageReadView(chunks)
	views[0].ResultData.GroupByFieldValue = views[0].ResultData.GroupByFieldValues[0]
	views[0].ResultData.GroupByFieldValues = nil
	require.Same(t, field, chunks[0].ResultData.GroupByFieldValues[0])
	require.Nil(t, chunks[0].ResultData.GroupByFieldValue)
	it := typeutil.GetDataIterator(d.GroupByFieldValues[0])
	require.Nil(t, it(0))
	require.Equal(t, "z", it(1))
	_, err = retainedGroupBlock(chunks, &viewpb.GroupByBlockRange{First: 3, Count: 2})
	require.ErrorIs(t, err, merr.ErrServiceInternal)
}
