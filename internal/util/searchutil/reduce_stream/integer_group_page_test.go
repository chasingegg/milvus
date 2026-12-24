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
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/util/reduce"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func integerPageChunk(t *testing.T, dt schemapb.DataType, legacy bool, keys []int64, hits ...[]testHit) *internalpb.SearchResults {
	t.Helper()
	chunk := newSearchChunk(3, 4, hits...)
	data := chunk.ResultData
	data.FieldsData = nil
	require.Len(t, keys, len(data.Scores))
	if len(keys) == 0 {
		return chunk
	}
	b, err := typeutil.NewFieldDataBuilder(dt, true, len(keys))
	require.NoError(t, err)
	for _, k := range keys {
		if dt == schemapb.DataType_Int64 {
			b.Add(k)
		} else {
			b.Add(int32(k))
		}
	}
	f := b.Build()
	f.FieldName = "group"
	if legacy {
		data.GroupByFieldValue = f
	} else {
		f.FieldId = 103
		data.GroupByFieldValues = []*schemapb.FieldData{f}
	}
	return chunk
}

// Compare each output chunk against the original reducer, including metadata,
// not just its concatenated IDs. Feed it independent protobuf headers because
// it normalizes legacy group fields in place.
func checkIntegerPage(t *testing.T, pages []*reduce.GroupPage, shard bool, offset, target, size int64, budget int) {
	t.Helper()
	req := &internalpb.SearchRequest{Nq: 3, Topk: 4, Offset: offset, GroupSize: size, MetricType: "IP", GroupByFieldIds: []int64{103}}
	newStream := NewReduceStream
	if shard {
		newStream = NewShardReduceStream
	}
	makeStream := func() *OrderedReduceStream {
		readers := make([]ReduceStream, len(pages))
		for i, page := range pages {
			reader := &snapshotReader{}
			for _, c := range page.Chunks {
				reader.chunks = append(reader.chunks, proto.CloneOf(c))
			}
			readers[i] = reader
		}
		stream, err := newStream(req, readers, budget)
		require.NoError(t, err)
		t.Cleanup(func() { require.NoError(t, stream.Close()) })
		ordered := stream.(*OrderedReduceStream)
		ordered.limit = target
		return ordered
	}
	ref := makeStream()
	want, err := reduce.ReadGroupPage(ref, req.Topk)
	require.NoError(t, err)
	fast := makeStream()
	got, err := fast.integerGroupPage(pages)
	require.NoError(t, err)
	require.NotNil(t, got)
	require.Len(t, got.Chunks, len(want.Chunks))
	for i, c := range got.Chunks {
		require.True(t, proto.Equal(want.Chunks[i], c), "chunk %d expected %s, got %s", i, want.Chunks[i], c)
	}
}

func TestIntegerGroupPageMatchesOrderedStream(t *testing.T) {
	for _, dt := range []schemapb.DataType{schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64} {
		head := integerPageChunk(t, dt, false, nil)
		head.ResultData.AllSearchCount = 91
		head.ScannedTotalBytes = 72
		head.FeatureBits = 3
		head.ChannelsMvcc = map[string]uint64{"a": 7}
		// Ties across workers, rejected PKs and groups, a query split between
		// blocks, an empty middle query and a last query with surplus rows.
		left := []*internalpb.SearchResults{
			head,
			integerPageChunk(t, dt, true, []int64{10, -1}, []testHit{{1, 10}, {2, 8}}),
			integerPageChunk(t, dt, false, []int64{20, 30, 10, 30}, []testHit{{3, 7}, {4, 6}}, nil, []testHit{{1, 11}, {2, 9}}),
			integerPageChunk(t, dt, false, []int64{20, 40}, nil, nil, []testHit{{3, 8}, {4, 5}}),
		}
		right := []*internalpb.SearchResults{
			integerPageChunk(t, dt, false, []int64{10, 40, 50, 20, 30, 40}, []testHit{{2, 10}, {1, 9}, {5, 8}}, nil, []testHit{{5, 12}, {6, 9}, {7, 7}}),
		}
		right[0].ScannedRemoteBytes = 42
		right[0].ResultData.AllSearchCount = 33
		right[0].ChannelsMvcc = map[string]uint64{"b": 8}
		typeutil.SetFieldDataValidData(right[0].ResultData.GroupByFieldValues[0], []bool{true, true, true, true, true, true})
		pages := []*reduce.GroupPage{{Chunks: left}, {Chunks: right}, {}}
		for _, bytes := range []int{1, 17, 40, 1 << 20} {
			t.Run(fmt.Sprintf("%s/%d", dt, bytes), func(t *testing.T) {
				checkIntegerPage(t, pages, false, 0, 4, 1, bytes)
				checkIntegerPage(t, pages, false, 2, 4, 1, bytes)
				checkIntegerPage(t, pages, true, 1, 2, 1, bytes)
				checkIntegerPage(t, pages, true, 0, 4, 1, bytes)
				checkIntegerPage(t, pages, false, 1, 4, 2, bytes)
				checkIntegerPage(t, pages, true, 0, 2, 2, bytes)
				checkIntegerPage(t, []*reduce.GroupPage{{Chunks: left[:2]}}, false, 3, 4, 1, bytes)
			})
		}
	}
}

func TestIntegerGroupPageFallback(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(*internalpb.SearchResults)
	}{
		{"projected", func(c *internalpb.SearchResults) { c.ResultData.FieldsData = c.ResultData.GroupByFieldValues }},
		{"null", func(c *internalpb.SearchResults) {
			typeutil.SetFieldDataValidData(c.ResultData.GroupByFieldValues[0], []bool{false})
		}},
		{"string PK", func(c *internalpb.SearchResults) {
			c.ResultData.Ids = &schemapb.IDs{}
			typeutil.AppendPKs(c.ResultData.Ids, "pk")
		}},
		{"element", func(c *internalpb.SearchResults) { c.ResultData.ElementIndices = &schemapb.LongArray{Data: []int64{0}} }},
		{"wrong metric", func(c *internalpb.SearchResults) { c.MetricType = "L2" }},
		{"failed status", func(c *internalpb.SearchResults) {
			c.Status = &commonpb.Status{ErrorCode: commonpb.ErrorCode_UnexpectedError}
		}},
		{"unaligned", func(c *internalpb.SearchResults) { c.ResultData.Topks[0] = 2 }},
		{"missing key", func(c *internalpb.SearchResults) { c.ResultData.GroupByFieldValues = nil }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			first := integerPageChunk(t, schemapb.DataType_Int64, false, []int64{1}, []testHit{{1, 10}})
			last := proto.CloneOf(first)
			tc.change(last)
			stream, err := NewReduceStream(&internalpb.SearchRequest{Nq: 3, Topk: 4, MetricType: "IP", GroupByFieldIds: []int64{103}}, nil, 100)
			require.NoError(t, err)
			defer stream.Close()
			ordered := stream.(*OrderedReduceStream)
			got, err := ordered.integerGroupPage([]*reduce.GroupPage{{Chunks: []*internalpb.SearchResults{first, last}}})
			require.NoError(t, err)
			require.Nil(t, got)
			require.Nil(t, ordered.metadata)
		})
	}
}

func TestIntegerPageRejectsTrailingError(t *testing.T) {
	first := integerPageChunk(t, schemapb.DataType_Int64, false, []int64{1, 2, 3, 4}, nil, nil, []testHit{{1, 10}, {2, 9}, {3, 8}, {4, 7}})
	bad := proto.CloneOf(first)
	bad.Status = merr.Status(merr.ErrServiceNotReady)
	reader := &snapshotReader{chunks: []*internalpb.SearchResults{first, bad}}
	stream := NewGroupPageReducer(&internalpb.SearchRequest{Nq: 3, Topk: 4, MetricType: "IP", GroupByFieldIds: []int64{103}}, []ReduceStream{reader}, 64, reduce.GroupPageOptions{})
	defer stream.Close()
	c, err := stream.Recv()
	require.ErrorIs(t, err, merr.ErrServiceNotReady)
	require.Nil(t, c)
}

func TestIntegerPageOutOfOrderQueries(t *testing.T) {
	second := integerPageChunk(t, schemapb.DataType_Int32, false, []int64{1}, nil, []testHit{{1, 10}})
	first := integerPageChunk(t, schemapb.DataType_Int32, false, []int64{1}, []testHit{{1, 10}})
	reader := &snapshotReader{chunks: []*internalpb.SearchResults{second, first}}
	req := &internalpb.SearchRequest{Nq: 3, Topk: 4, MetricType: "IP", GroupByFieldIds: []int64{103}}
	stream := NewGroupPageReducer(req, []ReduceStream{reader}, 64, reduce.GroupPageOptions{})
	defer stream.Close()
	c, err := stream.Recv()
	require.ErrorContains(t, err, "query 0 after query 1")
	require.Nil(t, c)
}
