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

package queryclient

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/util/reduce"
	searchreducestream "github.com/milvus-io/milvus/internal/util/searchutil/reduce_stream"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

type batchTestWorker struct {
	fakeSearchStream
	hot         bool
	disjoint    bool
	initial     int64
	quotas      []int64
	refillError error
	idBase      int64
}

func (w *batchTestWorker) Page(k int64) (*reduce.GroupPage, error) {
	w.quotas = append(w.quotas, k)
	if k > w.initial && w.refillError != nil {
		return nil, w.refillError
	}
	keys := []int64{1, 2, 3, 4}
	scores := []float32{10, 9, 8, 7}
	if !w.hot {
		scores = []float32{1, 0, -1, -2}
		if w.disjoint {
			keys = []int64{11, 12, 13, 14}
		}
	}
	ids := []int64{w.idBase + 1, w.idBase + 2, w.idBase + 3, w.idBase + 4}
	chunk := newTestSearchChunk(4, ids[:k], scores[:k])
	chunk.ResultData.GroupByFieldValues = []*schemapb.FieldData{shardTestField(101, keys[:k]...)}
	chunk.ScannedTotalBytes = 123
	chunk.ResultData.AllSearchCount = 42
	return &reduce.GroupPage{Chunks: []*internalpb.SearchResults{chunk},
		End: &viewpb.GroupByPageEnd{HasMore: []bool{k < 4}, NextScores: []float32{scores[k-1]}}}, nil
}

func TestBatchGroupCursorRefill(t *testing.T) {
	setupTestReplicaRouting(t)
	for _, tc := range []struct {
		name                 string
		fail                 error
		attempts             int
		wantError            bool
		disjoint, scoreAware bool
	}{
		{name: "success", attempts: 1},
		{name: "full window by count", attempts: 1, disjoint: true},
		{name: "full window by score", attempts: 1, disjoint: true, scoreAware: true},
		{name: "replace failed attempt", fail: status.Error(codes.Unavailable, "refill unavailable"), attempts: 2},
		{name: "retry keeps score policy", fail: status.Error(codes.Unavailable, "refill unavailable"), attempts: 2, disjoint: true, scoreAware: true},
		{name: "terminal", fail: merr.WrapErrServiceInternalMsg("invalid refill"), attempts: 1, wantError: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			plans := &legacyPlanClient{getQueryPlan: func(_ context.Context, shard qviews.ShardID, r *viewpb.GetQueryPlanRequest) (*viewpb.GetQueryPlanResponse, error) {
				node := int64(11)
				if shard.VChannel == "cold" {
					node = 12
				}
				plan := legacySearchPlan(shard, qviews.NewQueryNode(node))
				plan.Request = &viewpb.QueryPlan_LegacySearchRequest{LegacySearchRequest: proto.CloneOf(r.GetLegacySearchRequest())}
				return &viewpb.GetQueryPlanResponse{Primary: &viewpb.PlannedQuery{Plan: plan}}, nil
			}}
			var mu sync.Mutex
			byChannel := make(map[string][]*batchTestWorker)
			service := &legacyServiceClient{searchOnViewStream: func(_ context.Context, _ qviews.WorkNode, r *viewpb.SearchOnViewRequest) (searchreducestream.ReduceStream, error) {
				mu.Lock()
				defer mu.Unlock()
				ch := r.GetShardId().GetVchannel()
				attempt := len(byChannel[ch])
				w := &batchTestWorker{disjoint: tc.disjoint, hot: ch == "hot", initial: r.GetInitialGroupQuota(), idBase: int64(attempt * 100)}
				if tc.disjoint && !w.hot {
					w.idBase += 10
				}
				if attempt == 0 && w.hot {
					w.refillError = tc.fail
				}
				byChannel[ch] = append(byChannel[ch], w)
				return w, nil
			}}
			c := NewLegacyViewQueryClient(ViewQueryClientConfig{MaxRetries: 2}, plans, service, &legacyResolver{vchannels: []string{"hot", "cold"}})
			defer c.Close()
			refill := !tc.disjoint || tc.scoreAware
			result, err := c.Legacy().Search(ctx, &LegacySearchRequest{GroupByScoreAware: tc.scoreAware, Req: &internalpb.SearchRequest{
				CollectionID: 100, ConsistencyLevel: commonpb.ConsistencyLevel_Bounded, Nq: 1, Topk: 4, Offset: 1, GroupSize: 1, GroupByFieldIds: []int64{101}, MetricType: "IP",
			}})
			if tc.wantError {
				require.ErrorContains(t, err, "invalid refill")
				require.Nil(t, result)
			} else {
				require.NoError(t, err)
				require.Nil(t, result.Stream)
				require.Len(t, result.Results, 2)
				for i, r := range result.Results {
					channel := result.Plans[i].ShardID.VChannel
					require.Equal(t, map[string]uint64{channel: 100}, r.GetChannelsMvcc())
					require.EqualValues(t, 123, r.GetScannedTotalBytes())
					require.EqualValues(t, 42, r.GetResultData().GetAllSearchCount())
					// Proxy applies offset only after it receives the complete shard windows.
					require.EqualValues(t, 4, r.GetTopK())
					ids := r.GetResultData().GetIds().GetIntId().GetData()
					wantRows, first := 2, 1+(tc.attempts-1)*100
					if channel == "hot" && refill {
						wantRows = 4
					}
					if channel == "cold" && tc.disjoint {
						first += 10
					}
					require.Len(t, ids, wantRows)
					require.EqualValues(t, first, ids[0])
				}
			}
			for _, ch := range []string{"hot", "cold"} {
				require.Len(t, byChannel[ch], tc.attempts)
				for _, w := range byChannel[ch] {
					require.EqualValues(t, 2, w.initial)
					if w.hot && refill {
						require.Equal(t, []int64{2, 4}, w.quotas)
					} else {
						require.Equal(t, []int64{2}, w.quotas)
					}
					require.Equal(t, 1, w.closeCount())
				}
			}
		})
	}
}

func TestBatchGroupMultiQuery(t *testing.T) {
	req := &internalpb.SearchRequest{Nq: 2, Topk: 2, GroupSize: 2, GroupByFieldIds: []int64{101, 102}, MetricType: "IP"}
	chunk := newTestSearchChunk(2, []int64{1, 2, 3, 4}, []float32{10, 9, 8, 7})
	chunk.NumQueries, chunk.ResultData.NumQueries = 2, 2
	chunk.ResultData.Topks = []int64{3, 1}
	chunk.ResultData.GroupByFieldValues = []*schemapb.FieldData{shardTestField(101, 1, 1, 1, 2), shardTestField(102, 1, 2, 1, 3)}
	header := &internalpb.SearchResults{ResultData: &schemapb.SearchResultData{NumQueries: 2, TopK: 2, AllSearchCount: 31}}
	s := &fakeSearchStream{recv: []fakeSearchStreamRecv{{chunk: header}, {chunk: chunk}}}
	pager := newBatchGroupPager(t.Context(), req, []searchreducestream.ReduceStream{s}, reduce.GroupPageOptions{Shard: true})
	defer pager.Close()
	page, err := pager.Page(2)
	require.NoError(t, err)
	require.Len(t, page.Chunks, 1)
	data := page.Chunks[0].GetResultData()
	require.Equal(t, []int64{3, 1}, data.GetTopks())
	require.True(t, proto.Equal(chunk.ResultData.Ids, data.Ids))
	require.Len(t, data.GroupByFieldValues, 2)
	require.EqualValues(t, 31, data.GetAllSearchCount())
}

func TestBatchGroupInvalidChunk(t *testing.T) {
	req := &internalpb.SearchRequest{Nq: 1, Topk: 4, GroupByFieldIds: []int64{101}, MetricType: "IP"}
	chunk := newTestSearchChunk(4, []int64{1}, []float32{2})
	chunk.ResultData.Topks = []int64{2}
	s := &fakeSearchStream{recv: []fakeSearchStreamRecv{{chunk: chunk}}}
	pager := newBatchGroupPager(t.Context(), req, []searchreducestream.ReduceStream{s}, reduce.GroupPageOptions{Shard: true})
	defer pager.Close()
	_, err := pager.Page(4)
	require.ErrorContains(t, err, "Topks total")
}

func TestBatchGroupUnaryFallback(t *testing.T) {
	setupTestReplicaRouting(t)
	for _, tc := range []struct {
		name  string
		k     int64
		usage bool
	}{
		{"single group", 1, false},
		{"read usage", 4, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			shard := qviews.ShardID{ReplicaID: 1, VChannel: "group"}
			plans := &legacyPlanClient{plans: map[string]*viewpb.QueryPlan{"group": legacySearchPlan(shard, qviews.NewQueryNode(11))}}
			// Stop at dispatch. A read usage request expects metering data
			// from the original unary response.
			unary := merr.WrapErrServiceInternalMsg("reached unary search")
			service := &legacyServiceClient{
				searchOnView: func(context.Context, qviews.WorkNode, *viewpb.SearchOnViewRequest) (*viewpb.SearchOnViewResponse, error) {
					return nil, unary
				},
				searchOnViewStream: func(context.Context, qviews.WorkNode, *viewpb.SearchOnViewRequest) (searchreducestream.ReduceStream, error) {
					return nil, merr.WrapErrServiceInternalMsg("unexpected group cursor")
				},
			}
			c := NewLegacyViewQueryClient(ViewQueryClientConfig{MaxRetries: 1}, plans, service, &legacyResolver{vchannels: []string{"group"}})
			defer c.Close()
			_, err := c.Legacy().Search(t.Context(), &LegacySearchRequest{Req: &internalpb.SearchRequest{
				CollectionID: 100, ConsistencyLevel: commonpb.ConsistencyLevel_Bounded, Nq: 1, Topk: tc.k, GroupByFieldId: 101, MetricType: "IP", CollectSearchReadUsage: tc.usage,
			}})
			require.ErrorContains(t, err, "reached unary search")
		})
	}
}

func TestWorkerGroupPageRejectsFailureStatus(t *testing.T) {
	chunk := newTestSearchChunk(4, []int64{1}, []float32{10})
	chunk.Status = merr.Status(merr.WrapErrServiceInternalMsg("worker failed"))
	s := &fakeSearchStream{recv: []fakeSearchStreamRecv{{chunk: chunk}}}
	worker := &workerGroupPages{workerReduceStream: &workerReduceStream[*internalpb.SearchResults]{ReduceStream: s}}
	page, err := worker.Page(2)
	require.Nil(t, page)
	require.ErrorContains(t, err, "worker failed")
}

func TestScoreAwareSingleShard(t *testing.T) {
	// A single shard receives the full K at once. Only its pager can ask
	// the workers for a better result after their initial windows fill K.
	req := &internalpb.SearchRequest{Nq: 1, Topk: 4, GroupSize: 1, GroupByFieldIds: []int64{101}, MetricType: "IP"}
	hot := &batchTestWorker{hot: true, initial: 2}
	cold := &batchTestWorker{disjoint: true, initial: 2, idBase: 10}
	pager := newBatchGroupPager(t.Context(), req, []searchreducestream.ReduceStream{hot, cold}, reduce.GroupPageOptions{Shard: true, ScoreAware: true})
	defer pager.Close()
	page, err := pager.Page(4)
	require.NoError(t, err)
	require.Len(t, page.Chunks, 1)
	require.Equal(t, []int64{1, 2, 3, 4}, page.Chunks[0].GetResultData().GetIds().GetIntId().GetData())
	require.Equal(t, []int64{2, 4}, hot.quotas)
	require.Equal(t, []int64{2}, cold.quotas)
}
