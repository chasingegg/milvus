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

//go:build test && dynamic

package viewquery

import (
	"context"
	"encoding/binary"
	"math"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	mock_segcore "github.com/milvus-io/milvus/internal/mocks/util/mock_segcore"
	"github.com/milvus-io/milvus/internal/querynodev2/segments"
	"github.com/milvus-io/milvus/internal/storage"
	chainexpr "github.com/milvus-io/milvus/internal/util/function/chain/expr"
	"github.com/milvus-io/milvus/internal/util/function/chain/types"
	"github.com/milvus-io/milvus/internal/util/searchutil/groupcursor"
	"github.com/milvus-io/milvus/internal/views/execution"
	"github.com/milvus-io/milvus/internal/views/execution/executiontest"
	"github.com/milvus-io/milvus/internal/views/optimizer"
	sq "github.com/milvus-io/milvus/internal/views/sqscheduler"
	"github.com/milvus-io/milvus/pkg/v3/metrics"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
)

// Each Pin returns a fresh read set with the same loaded native segments.
type groupTestProvider struct {
	collection *segments.Collection
	segments   []segments.Segment
	timestamp  uint64
}

func (p groupTestProvider) OpenScope(_ context.Context, scope ReadScope) (*OpenedReadScope, error) {
	return &OpenedReadScope{Release: func() {}, Pin: func(context.Context, *viewpb.SegmentSelection) (*sq.PinnedSegments, error) {
		pins := make([]sq.PinnedSegment, len(p.segments))
		for i, seg := range p.segments {
			pins[i] = sq.PinnedSegment{Segment: seg, ReadIdentity: seg.ID()}
		}
		return sq.NewPinnedSegments(p.collection, querypb.DataScope_Historical, p.timestamp, scope.ShardID.VChannel, pins, nil), nil
	}}, nil
}

// The two queries have different hot segments. Every segment has the same
// group keys, so returning just their first pages cannot fill the group quota.
func TestGroupByStreamSealedSegments(t *testing.T) {
	const rows, segmentCount = 192, 4
	const groupField = 103
	ts := executiontest.NewSegments(t, segmentCount, rows, executiontest.Options{
		SkipSearchReq: true,
		MutateInsertData: func(segment int, data *storage.InsertData) {
			vectors := data.Data[107].(*storage.FloatVectorFieldData)
			groups := data.Data[groupField].(*storage.Int32FieldData)
			pks := data.Data[109].(*storage.Int64FieldData)
			clear(vectors.Data)
			for row := range pks.Data {
				pks.Data[row] = int64(segment*rows + row)
				vectors.Data[row*vectors.Dim] = float32(segment*1000 + row)
				groups.Data[row] = int32(row / 3)
			}
		},
	})
	defer ts.Cleanup()
	hotSegmentFilter := func() *planpb.Expr {
		return &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{
			ColumnInfo: &planpb.ColumnInfo{FieldId: 109, DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
			Op:         planpb.OpType_GreaterEqual, Value: &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: rows}},
		}}}
	}
	for _, tc := range []struct {
		name                  string
		topk, groupSize, want int64
		strict                bool
	}{
		{"hot_segments", 48, 1, 48, false},
		{"strict", 48, 3, 144, true},
		{"exhausted", 100000, 1, 64, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			compareGroupByStream(t, ts, 2, tc.topk, tc.groupSize, tc.strict, tc.want)
		})
	}
	t.Run("strict_single_query", func(t *testing.T) {
		compareGroupByStream(t, ts, 1, 48, 3, true, 144)
	})
	for _, tc := range []struct {
		name  string
		chain func(...*schemapb.FunctionChainOp) *schemapb.FunctionChain
	}{
		{"l0_rerank", executiontest.L0FunctionChain},
		{"l1_rerank", executiontest.L1FunctionChain},
	} {
		t.Run(tc.name, func(t *testing.T) {
			compareGroupByStream(t, ts, 1, 48, 1, false, 48, func(plan *planpb.PlanNode) {
				plan.QuerynodeFunctionChains = []*schemapb.FunctionChain{tc.chain(
					executiontest.MapOpWithParams(types.ScoreFieldName, chainexpr.NumCombineFuncName,
						map[string]*schemapb.FunctionParamValue{
							types.NumCombineParamMode: executiontest.StringParam(types.NumCombineModeSum),
						},
						executiontest.ColumnArg(types.IDFieldName), executiontest.ColumnArg(types.IDFieldName)),
				)}
			})
		})
	}
	t.Run("score_boost", func(t *testing.T) {
		compareGroupByStream(t, ts, 1, 48, 1, false, 48, func(plan *planpb.PlanNode) {
			plan.GetVectorAnns().Predicates = hotSegmentFilter()
			plan.Scorers = []*planpb.ScoreFunction{{Weight: 2}}
			plan.ScoreOption = &planpb.ScoreOption{
				FunctionMode: planpb.FunctionMode_FunctionModeSum,
				BoostMode:    planpb.BoostMode_BoostModeMultiply,
			}
		})
	})
	t.Run("composite_with_empty_segment", func(t *testing.T) {
		compareGroupByStream(t, ts, 2, 48, 1, false, 48, func(plan *planpb.PlanNode) {
			ann := plan.GetVectorAnns()
			ann.QueryInfo.GroupByFieldIds = []int64{103, 101}
			ann.Predicates = hotSegmentFilter()
		})
	})
}

func TestGroupByStreamTop100K(t *testing.T) {
	const rows = 32768
	ts := executiontest.NewSegments(t, 4, rows, executiontest.Options{
		SkipSearchReq: true,
		MutateInsertData: func(segment int, data *storage.InsertData) {
			vectors := data.Data[107].(*storage.FloatVectorFieldData)
			pks := data.Data[109].(*storage.Int64FieldData)
			groups := data.Data[103].(*storage.Int32FieldData)
			clear(vectors.Data)
			for row := range pks.Data {
				id := segment*rows + row
				pks.Data[row], groups.Data[row] = int64(id), int32(id)
				vectors.Data[row*vectors.Dim] = float32(id) / 1024
			}
		},
	})
	defer ts.Cleanup()
	compareGroupByStream(t, ts, 1, 100000, 1, false, 100000)
}

func compareGroupByStream(t *testing.T, ts *executiontest.Segments, nq, topk, groupSize int64, strict bool, want int64, customize ...func(*planpb.PlanNode)) {
	t.Helper()
	const groupField = 103
	request, err := mock_segcore.GenQueryRequest(ts.Collection.GetCCollection(), ts.SegmentIDs, nq, topk, executiontest.CollectionID)
	require.NoError(t, err)
	plan := &planpb.PlanNode{}
	require.NoError(t, proto.Unmarshal(request.Req.SerializedExprPlan, plan))
	info := plan.GetVectorAnns().GetQueryInfo()
	info.GroupByFieldIds, info.GroupSize, info.StrictGroupSize = []int64{groupField}, groupSize, strict
	info.MetricType = "L2"
	plan.OutputFieldIds = []int64{109}
	for _, modify := range customize {
		modify(plan)
	}
	request.Req.GroupByFieldIds, request.Req.GroupSize = info.GroupByFieldIds, groupSize
	request.Req.MetricType, request.Req.OutputFieldsId = info.MetricType, plan.OutputFieldIds
	request.Req.SerializedExprPlan, err = proto.Marshal(plan)
	require.NoError(t, err)
	ph := &commonpb.PlaceholderGroup{}
	require.NoError(t, proto.Unmarshal(request.Req.PlaceholderGroup, ph))
	for q, vec := range ph.Placeholders[0].Values {
		clear(vec)
		binary.LittleEndian.PutUint32(vec, math.Float32bits(float32(q*3000)))
	}
	request.Req.PlaceholderGroup, err = proto.Marshal(ph)
	require.NoError(t, err)
	scheduler := sq.NewSQScheduler(1, metrics.QueryNodeSQScheduler)
	defer scheduler.Close()
	server := NewFramework(groupTestProvider{ts.Collection, ts.Segments, request.Req.MvccTimestamp}, optimizer.NewNoopLocalOptimizer(), scheduler)
	viewRequest := &viewpb.SearchOnViewRequest{ShardId: &viewpb.ShardID{Vchannel: "group-test"}, Version: &viewpb.QueryViewVersion{DataVersion: &viewpb.DataVersion{}}, Mvcc: &viewpb.QueryPlanMVCC{}, LegacyReq: request.Req}
	run := func() *schemapb.SearchResultData {
		t.Helper()
		ctx := t.Context()
		result, err := server.SearchOnView(ctx, viewRequest)
		require.NoError(t, err)
		results, err := segments.DecodeSearchResults(ctx, []*internalpb.SearchResults{result.LegacyResults})
		require.NoError(t, err)
		require.Len(t, results, 1)
		return results[0]
	}
	// The unary RPC now also iterates locally. Force the eager reference
	// explicitly and observe native window preparation on the real unary path.
	eager := func() *schemapb.SearchResultData {
		disable := mockey.Mock((*execution.PreparedViewSearch).ConfigureGroupIteration).Return(false).Build()
		defer disable.UnPatch()
		return run()
	}()
	unary := func() *schemapb.SearchResultData {
		pages := mockey.Mock(execution.PrepareGroupPage).Build()
		defer pages.UnPatch()
		data := run()
		if len(plan.GetScorers()) == 0 && len(plan.GetQuerynodeFunctionChains()) == 0 {
			require.Positive(t, pages.Times())
		} else {
			require.Zero(t, pages.Times())
		}
		return data
	}()
	require.Len(t, unary.Topks, int(nq))
	for _, count := range unary.Topks {
		require.Equal(t, want, count)
	}
	require.True(t, proto.Equal(eager, unary), "grouped rows, scores, output fields and counts must agree")

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	quota := max(int64(1), min(int64(8), topk/4))
	viewRequest.AcceptGroupUpdates = true
	ctx, cursor := groupcursor.Open(ctx, quota)
	defer cursor.Close()

	response, err := server.SearchOnView(ctx, viewRequest)
	require.NoError(t, err)
	remote := response.LegacyResults
	if len(plan.GetScorers()) > 0 || len(plan.GetQuerynodeFunctionChains()) > 0 {
		require.Nil(t, cursor.Next)
	} else {
		require.NotNil(t, cursor.Next)
		page, err := segments.DecodeSearchResults(ctx, []*internalpb.SearchResults{remote})
		require.NoError(t, err)
		for _, n := range page[0].Topks {
			require.LessOrEqual(t, n, quota*groupSize)
		}
		remote, err = cursor.Next(topk)
		require.NoError(t, err)
		require.NotContains(t, cursor.End.HasMore, true)
		cancel()
		_, err = cursor.Next(topk)
		require.ErrorIs(t, err, context.Canceled)
	}
	page, err := segments.DecodeSearchResults(t.Context(), []*internalpb.SearchResults{remote})
	require.NoError(t, err)
	require.True(t, proto.Equal(eager, page[0]), "resuming the pinned segment search must preserve the full result")
}

// A worker shutdown must close the SQ handle even while the Proxy is idle
// between snapshots. The client deliberately leaves its send side open.
func TestGroupCursorWorkerShutdown(t *testing.T) {
	ts := executiontest.NewSegments(t, 1, 64, executiontest.Options{SkipSearchReq: true, MutateInsertData: func(_ int, data *storage.InsertData) {
		keys := data.Data[103].(*storage.Int32FieldData)
		for i := range keys.Data {
			keys.Data[i] = int32(i)
		}
	}})
	defer ts.Cleanup()
	req, err := mock_segcore.GenQueryRequest(ts.Collection.GetCCollection(), ts.SegmentIDs, 1, 16, executiontest.CollectionID)
	require.NoError(t, err)
	plan := &planpb.PlanNode{}
	require.NoError(t, proto.Unmarshal(req.Req.SerializedExprPlan, plan))
	plan.GetVectorAnns().QueryInfo.GroupByFieldId = 103
	req.Req.GroupByFieldId = 103
	req.Req.SerializedExprPlan, err = proto.Marshal(plan)
	require.NoError(t, err)
	scheduler := sq.NewSQScheduler(1, metrics.QueryNodeSQScheduler)
	defer scheduler.Close()
	server := NewFramework(groupTestProvider{ts.Collection, ts.Segments, req.Req.MvccTimestamp}, optimizer.NewNoopLocalOptimizer(), scheduler)
	client, cleanup := startSearchStreamTestServer(t, server)
	defer cleanup()
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	rpc, err := client.SearchOnViewStream(ctx)
	require.NoError(t, err)
	search := &viewpb.SearchOnViewRequest{LegacyReq: req.Req, ShardId: &viewpb.ShardID{Vchannel: "group-test"}, Version: &viewpb.QueryViewVersion{DataVersion: &viewpb.DataVersion{}}, Mvcc: &viewpb.QueryPlanMVCC{}, InitialGroupQuota: 1, StreamChunkBytes: 4096}
	require.NoError(t, rpc.Send(&viewpb.SearchOnViewStreamRequest{Payload: &viewpb.SearchOnViewStreamRequest_Request{Request: search}}))
	for {
		resp, err := rpc.Recv()
		require.NoError(t, err)
		if end := resp.GetGroupPageEnd(); end != nil {
			require.Equal(t, []bool{true}, end.HasMore)
			break
		}
	}
	stopped := make(chan struct{})
	go func() { scheduler.Close(); close(stopped) }()
	select {
	case <-stopped:
	case <-time.After(5 * time.Second):
		t.Fatal("scheduler waited for an idle group cursor")
	}
	_, err = rpc.Recv()
	require.Error(t, err)
}
