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
	"context"
	"io"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/util/reduce"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func TestSplitSearchResultPreservesGroupColumns(t *testing.T) {
	for _, legacy := range []bool{false, true} {
		result := newSearchChunk(2, 2, []testHit{{1, .9}, {2, .8}}, []testHit{{3, .7}, {4, .6}})
		builder, err := typeutil.NewFieldDataBuilder(schemapb.DataType_Int64, true, 4)
		require.NoError(t, err)
		for _, value := range []any{int64(10), nil, int64(20), int64(10)} {
			builder.Add(value)
		}
		field := builder.Build()
		field.FieldId = 200
		if legacy {
			field.FieldId = 0
			result.ResultData.GroupByFieldValue = field
		} else {
			result.ResultData.GroupByFieldValues = []*schemapb.FieldData{field}
		}
		chunks, err := SplitSearchResult(result, 1)
		require.NoError(t, err)
		require.Len(t, chunks, 4)
		var values []any
		for _, chunk := range chunks {
			group := chunk.GetResultData().GetGroupByFieldValue()
			if !legacy {
				group = chunk.GetResultData().GetGroupByFieldValues()[0]
			}
			values = append(values, typeutil.GetDataIterator(group)(0))
			buffer := &orderedChildBuffer{}
			_, err := buffer.accept(chunk, 2, 2)
			require.NoError(t, err)
			unit := buffer.front()
			withGroup, err := buffer.reducibleByteSize(unit)
			require.NoError(t, err)
			unit.data.GroupByFieldValue = nil
			unit.data.GroupByFieldValues = nil
			buffer = &orderedChildBuffer{}
			_, err = buffer.accept(chunk, 2, 2)
			require.NoError(t, err)
			withoutGroup, err := buffer.reducibleByteSize(unit)
			require.NoError(t, err)
			require.Greater(t, withGroup, withoutGroup)
		}
		require.Equal(t, []any{int64(10), nil, int64(20), int64(10)}, values)
	}
}

func TestSearchGroupByStreamRejectsMissingGroupColumn(t *testing.T) {
	child := &fakeReduceStream{recv: []fakeStreamRecv{{chunk: newSearchChunk(1, 1, []testHit{{1, .9}})}}}
	stream, err := NewReduceStream(&internalpb.SearchRequest{Nq: 1, Topk: 1, GroupByFieldIds: []int64{200}}, []ReduceStream{child}, 1)
	require.NoError(t, err)
	_, err = stream.Recv()
	require.ErrorIs(t, err, merr.ErrServiceInternal)
	require.ErrorContains(t, err, "missing group-by field 200")
	require.NoError(t, stream.Close())
	_, closeCalls := child.calls()
	require.Equal(t, 1, closeCalls)
}

func TestSearchGroupByStreamEmptyChildren(t *testing.T) {
	stream, err := NewReduceStream(&internalpb.SearchRequest{Nq: 1, Topk: 2, GroupSize: 3, GroupByFieldIds: []int64{200}}, nil, 1)
	require.NoError(t, err)
	_, err = stream.Recv()
	require.ErrorIs(t, err, io.EOF)
	require.NoError(t, stream.Close())
}

type testGroupPages struct {
	fakeReduceStream
	quotas []int64
	pages  []*reduce.GroupPage
}

func (s *testGroupPages) Page(k int64) (*reduce.GroupPage, error) {
	s.quotas = append(s.quotas, k)
	if len(s.pages) == 0 {
		return nil, context.DeadlineExceeded
	}
	p := s.pages[0]
	s.pages = s.pages[1:]
	return p, nil
}
func groupPageForTest(t *testing.T, keys []int64, hits []testHit, frontier float32, more bool) *reduce.GroupPage {
	t.Helper()
	b, err := typeutil.NewFieldDataBuilder(schemapb.DataType_Int64, false, len(keys))
	require.NoError(t, err)
	for _, k := range keys {
		b.Add(k)
	}
	field := b.Build()
	field.FieldId = 200
	chunk := newSearchChunk(1, 4, hits)
	chunk.ResultData.GroupByFieldValues = []*schemapb.FieldData{field}
	return &reduce.GroupPage{Chunks: []*internalpb.SearchResults{chunk}, End: &viewpb.GroupByPageEnd{HasMore: []bool{more}, NextScores: []float32{frontier}}}
}
func TestGroupPageReducerReplacesHotWorker(t *testing.T) {
	hot := &testGroupPages{pages: []*reduce.GroupPage{
		groupPageForTest(t, []int64{1, 2}, []testHit{{1, 10}, {2, 9}}, 8, true),
		groupPageForTest(t, []int64{1, 2, 3, 4}, []testHit{{10, 11}, {2, 9}, {3, 8}, {4, 7}}, 0, false),
	}}
	cold := &testGroupPages{pages: []*reduce.GroupPage{
		groupPageForTest(t, []int64{1, 2}, []testHit{{101, 1}, {102, 0}}, -1, true),
	}}
	req := &internalpb.SearchRequest{Topk: 4, Nq: 1, GroupSize: 1, GroupByFieldIds: []int64{200}}
	root := NewGroupPageReducer(req, []ReduceStream{hot, cold}, 1<<20, reduce.GroupPageOptions{})
	chunk, err := root.Recv()
	require.NoError(t, err)
	require.Equal(t, []int64{10, 2, 3, 4}, chunk.ResultData.GetIds().GetIntId().GetData())
	require.Equal(t, []int64{2, 4}, hot.quotas)
	require.Equal(t, []int64{2}, cold.quotas)
	_, err = root.Recv()
	require.ErrorIs(t, err, io.EOF)
	require.NoError(t, root.Close())
	for _, c := range []*testGroupPages{hot, cold} {
		_, closes := c.calls()
		require.Equal(t, 1, closes)
	}
}
func TestGroupPageReducerStopsOnQuantityOrExhaustion(t *testing.T) {
	for _, tc := range []struct {
		name     string
		keys     []int64
		expected []int64
		tail     bool
	}{
		{"full", []int64{3, 4}, []int64{1, 2, 3, 4}, true},
		{"exhausted", []int64{1, 2}, []int64{1, 2}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := &testGroupPages{pages: []*reduce.GroupPage{groupPageForTest(t, []int64{1, 2}, []testHit{{1, 10}, {2, 9}}, 20, tc.tail)}}
			b := &fakeReduceStream{recv: []fakeStreamRecv{{chunk: groupPageForTest(t, tc.keys, []testHit{{3, 2}, {4, 1}}, 0, false).Chunks[0]}}}
			root := NewGroupPageReducer(&internalpb.SearchRequest{Topk: 4, Nq: 1, GroupByFieldIds: []int64{200}}, []ReduceStream{a, b}, 1<<20, reduce.GroupPageOptions{})
			chunk, err := root.Recv()
			require.NoError(t, err)
			require.Equal(t, tc.expected, chunk.ResultData.GetIds().GetIntId().GetData())
			require.Equal(t, []int64{2}, a.quotas)
			require.NoError(t, root.Close())
		})
	}
}
func TestGroupPageReducerContinuationFailure(t *testing.T) {
	p := groupPageForTest(t, []int64{1}, []testHit{{1, 3}}, 3, true)
	a := &testGroupPages{pages: []*reduce.GroupPage{p}}
	b := &fakeReduceStream{}
	root := NewGroupPageReducer(&internalpb.SearchRequest{Topk: 4, Nq: 1, GroupByFieldIds: []int64{200}}, []ReduceStream{a, b}, 1<<20, reduce.GroupPageOptions{})
	chunk, err := root.Recv()
	require.Nil(t, chunk)
	require.ErrorIs(t, err, context.DeadlineExceeded)
	require.NoError(t, root.Close())
	_, closed := b.calls()
	require.Equal(t, 1, closed)
}

func TestGroupUpdateEncodesRowChanges(t *testing.T) {
	var encoder GroupUpdateEncoder
	var ids []int64
	for i := int64(0); i < 128; i++ {
		ids = append(ids, i)
	}
	result := func(ids []int64, rev int) *internalpb.SearchResults {
		hits := make([]testHit, len(ids))
		keys := make([]int64, len(ids))
		for i, id := range ids {
			hits[i] = testHit{id: id, score: float32(200 - id)}
			keys[i] = id
		}
		// Change the key and the projected field of different existing hits.
		if rev == 2 {
			keys[38] = -10
		}
		r := groupPageForTest(t, keys, hits, 0, false).Chunks[0]
		if rev == 2 {
			r.ResultData.FieldsData[0].GetScalars().GetLongData().Data[10] = -11
		}
		r.TopK = 256
		r.ResultData.TopK = 256
		return r
	}
	var literals map[int64]bool
	run := func(r *internalpb.SearchResults, fail bool) (int, int, error) {
		literals = make(map[int64]bool)
		sent, kept := 0, 0
		err := encoder.Send(t.Context(), r, r.TopK, &viewpb.GroupByPageEnd{HasMore: []bool{false}, NextScores: []float32{0}}, 128, func(frame *viewpb.GroupByUpdate) error {
			for _, b := range frame.Blocks {
				rows := b.GetRows().GetResultData()
				for _, id := range rows.GetIds().GetIntId().GetData() {
					literals[id] = true
				}
				sent += len(rows.GetScores())
				kept += int(b.GetRetained().GetCount())
			}
			if fail {
				return context.Canceled
			}
			return nil
		})
		return sent, kept, err
	}
	a, b, err := run(result(ids, 1), false)
	require.NoError(t, err)
	require.Equal(t, 128, a)
	require.Zero(t, b)
	// Drop two rows, reorder a retained range, insert a new ID and replace a value.
	next := append(append(append([]int64{}, ids[64:]...), ids[1:63]...), 222)
	_, _, err = run(result(next, 2), true)
	require.ErrorIs(t, err, context.Canceled)
	a, b, err = run(result(next, 2), false)
	require.NoError(t, err)
	require.Equal(t, len(next), a+b)
	require.Positive(t, a)
	require.Greater(t, b, 64)
	require.Contains(t, literals, next[38])
	require.Contains(t, literals, next[10])
	require.Contains(t, literals, int64(222))
}

func TestGroupUpdateRetainsOnlyUnchangedQueryPrefixes(t *testing.T) {
	first := newSearchChunk(2, 10, []testHit{{1, 9}, {2, 8}}, []testHit{{1, 4}, {2, 3}})
	next := newSearchChunk(2, 10, []testHit{{1, 9}, {2, 8}, {3, 7}}, []testHit{{1, 6}})
	encoder := GroupUpdateEncoder{}
	end := &viewpb.GroupByPageEnd{HasMore: []bool{true, true}, NextScores: []float32{0, 0}}
	require.NoError(t, encoder.Send(t.Context(), first, 2, end, 8192, func(*viewpb.GroupByUpdate) error { return nil }))

	var retained uint32
	var scores []float32
	require.NoError(t, encoder.Send(t.Context(), next, 3, end, 8192, func(frame *viewpb.GroupByUpdate) error {
		for _, b := range frame.Blocks {
			retained += b.GetRetained().GetCount()
			scores = append(scores, b.GetRows().GetResultData().GetScores()...)
		}
		return nil
	}))
	require.EqualValues(t, 2, retained)
	require.Equal(t, []float32{7, 6}, scores)
}

func TestScoreAwareGroupPages(t *testing.T) {
	for _, tc := range []struct {
		name     string
		next     float32
		more     bool
		second   []testHit
		expected []int64
	}{
		{"better groups", -3, true, []testHit{{1, -1}, {2, -2}, {3, -3}, {4, -4}}, []int64{2, 3, 4}},
		{"tie needs PK", -10, true, []testHit{{1, -1}, {2, -2}, {3, -10}}, []int64{2, 11, 3}},
		{"worse frontier", -11, true, nil, []int64{2, 11, 12}},
		{"exhausted", 0, false, nil, []int64{2, 11, 12}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			hot := &testGroupPages{pages: []*reduce.GroupPage{groupPageForTest(t, []int64{1, 2}, []testHit{{1, -1}, {2, -2}}, tc.next, tc.more)}}
			if tc.second != nil {
				hot.pages = append(hot.pages, groupPageForTest(t, []int64{1, 2, 3, 4}[:len(tc.second)], tc.second, 0, false))
			}
			cold := &testGroupPages{pages: []*reduce.GroupPage{groupPageForTest(t, []int64{11, 12}, []testHit{{11, -9}, {12, -10}}, -12, true)}}
			req := &internalpb.SearchRequest{Topk: 4, Nq: 1, GroupSize: 1, GroupByFieldIds: []int64{200}, Offset: 1}
			root := NewGroupPageReducer(req, []ReduceStream{hot, cold}, 1, reduce.GroupPageOptions{ScoreAware: true})
			defer root.Close()
			var ids []int64
			for {
				c, err := root.Recv()
				if err == io.EOF {
					break
				}
				require.NoError(t, err)
				ids = append(ids, c.GetResultData().GetIds().GetIntId().GetData()...)
			}
			require.Equal(t, tc.expected, ids)
			require.Equal(t, []int64{2}, cold.quotas)
			if tc.second != nil {
				require.Equal(t, []int64{2, 4}, hot.quotas)
			} else {
				require.Equal(t, []int64{2}, hot.quotas)
			}
		})
	}
}

func TestScoreAwareGroupMemberReplacement(t *testing.T) {
	// All four groups already have two members. The frontier can only
	// improve an existing member, not the fourth group's leading score.
	hot := &testGroupPages{pages: []*reduce.GroupPage{
		groupPageForTest(t, []int64{1, 2, 1, 2}, []testHit{{1, 10}, {2, 9}, {3, 8}, {4, 7}}, 5, true),
		groupPageForTest(t, []int64{1, 2, 1, 2, 4}, []testHit{{1, 10}, {2, 9}, {3, 8}, {4, 7}, {5, 5}}, 0, false),
	}}
	cold := &testGroupPages{pages: []*reduce.GroupPage{
		groupPageForTest(t, []int64{3, 4, 3, 4}, []testHit{{6, 6.5}, {7, 6}, {8, 3}, {9, 2}}, 1, true),
	}}
	req := &internalpb.SearchRequest{Topk: 4, Nq: 1, GroupSize: 2, GroupByFieldIds: []int64{200}}
	root := NewGroupPageReducer(req, []ReduceStream{hot, cold}, 1<<20, reduce.GroupPageOptions{ScoreAware: true})
	defer root.Close()
	c, err := root.Recv()
	require.NoError(t, err)
	require.Equal(t, []int64{1, 2, 3, 4, 6, 7, 5, 8}, c.GetResultData().GetIds().GetIntId().GetData())
	require.Equal(t, []int64{2, 4}, hot.quotas)
	require.Equal(t, []int64{2}, cold.quotas)
}

func TestScoreAwareCutoffPerQuery(t *testing.T) {
	page := func(first, second []testHit, frontier []float32) *reduce.GroupPage {
		chunk := newSearchChunk(2, 4, first, second)
		field := chunk.ResultData.FieldsData[0]
		field.FieldId = 200
		chunk.ResultData.GroupByFieldValues = []*schemapb.FieldData{field}
		return &reduce.GroupPage{Chunks: []*internalpb.SearchResults{chunk}, End: &viewpb.GroupByPageEnd{
			HasMore: []bool{true, true}, NextScores: frontier,
		}}
	}
	// The first query has a high cutoff. Reusing the second query's cutoff
	// would incorrectly fetch another page from the cold worker.
	first := []testHit{{1, 100}, {2, 99}}
	hot := &testGroupPages{pages: []*reduce.GroupPage{
		page(first, []testHit{{1, -1}, {2, -2}}, []float32{95, -3}),
		page(first, []testHit{{1, -1}, {2, -2}, {3, -3}, {4, -4}}, []float32{95, -5}),
	}}
	cold := &testGroupPages{pages: []*reduce.GroupPage{
		page([]testHit{{11, 98}, {12, 97}}, []testHit{{11, -9}, {12, -10}}, []float32{96, -11}),
	}}
	req := &internalpb.SearchRequest{Topk: 4, Nq: 2, GroupSize: 1, GroupByFieldIds: []int64{200}}
	root := NewGroupPageReducer(req, []ReduceStream{hot, cold}, 1<<20, reduce.GroupPageOptions{ScoreAware: true})
	defer root.Close()
	c, err := root.Recv()
	require.NoError(t, err)
	require.Equal(t, []int64{1, 2, 11, 12, 1, 2, 3, 4}, c.GetResultData().GetIds().GetIntId().GetData())
	require.Equal(t, []int64{2, 4}, hot.quotas)
	require.Equal(t, []int64{2}, cold.quotas)
}
