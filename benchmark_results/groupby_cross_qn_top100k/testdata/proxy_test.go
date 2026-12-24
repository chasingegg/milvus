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
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sync/atomic"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/internal/util/reduce"
	sr "github.com/milvus-io/milvus/internal/util/searchutil/reduce_stream"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
)

var distDir = os.Getenv("GROUP_BENCH_DIR")

type benchRPCStat struct {
	next, bytes, quota, credits, retained, requestBytes atomic.Int64
	snapshot                                            atomic.Bool
}
type benchClientStream struct {
	grpc.ClientStream
	stat *benchRPCStat
}

func (s *benchClientStream) SendMsg(m any) error {
	if r, ok := m.(*viewpb.SearchOnViewStreamRequest); ok && r.GetNextGroupFrame() {
		s.stat.credits.Add(1)
	}
	if r, ok := m.(*viewpb.SearchOnViewStreamRequest); ok && r.GetNextGroupQuota() > 0 {
		s.stat.next.Add(1)
		s.stat.quota.Store(r.GetNextGroupQuota())
	}
	err := s.ClientStream.SendMsg(m)
	if msg, ok := m.(proto.Message); err == nil && ok {
		s.stat.requestBytes.Add(int64(proto.Size(msg)))
	}
	return err
}
func (s *benchClientStream) RecvMsg(m any) error {
	err := s.ClientStream.RecvMsg(m)
	if err == nil {
		if response, ok := m.(*viewpb.SearchOnViewStreamResponse); ok {
			var kept int64
			for _, block := range response.GetGroupUpdate().GetBlocks() {
				kept += int64(block.GetRetained().GetCount())
			}
			if kept > 0 {
				s.stat.retained.Add(kept)
			}
		}
		if r, ok := m.(proto.Message); ok {
			s.stat.bytes.Add(int64(proto.Size(r)))
		}
	}
	return err
}
func TestRealGroupProxy(t *testing.T) {
	if os.Getenv("GROUP_PROXY") == "" {
		t.Skip()
	}
	source := distDir
	queries, err := os.ReadFile(source + "/queries.fbin")
	require.NoError(t, err)
	blob, err := os.ReadFile(distDir + "/request.pb")
	require.NoError(t, err)
	req := &internalpb.SearchRequest{}
	require.NoError(t, proto.Unmarshal(blob, req))
	req.MetricType = "L2"
	stats := make([]benchRPCStat, 8)
	var clients []viewpb.ViewQueryServiceClient
	for i := 0; i < 8; i++ {
		address, err := os.ReadFile(fmt.Sprintf("%s/worker%d.addr", distDir, i))
		require.NoError(t, err)
		st := &stats[i]
		conn, err := grpc.NewClient(string(address), grpc.WithTransportCredentials(insecure.NewCredentials()), grpc.WithStreamInterceptor(func(ctx context.Context, d *grpc.StreamDesc, cc *grpc.ClientConn, m string, streamer grpc.Streamer, opts ...grpc.CallOption) (grpc.ClientStream, error) {
			stream, err := streamer(ctx, d, cc, m, opts...)
			return &benchClientStream{stream, st}, err
		}))
		require.NoError(t, err)
		defer conn.Close()
		clients = append(clients, viewpb.NewViewQueryServiceClient(conn))
	}
	setupTestReplicaRouting(t)
	channels := []string{"by-dev-rootcoord-dml_0_100v0", "by-dev-rootcoord-dml_1_100v1"}
	planner := &legacyPlanClient{getQueryPlan: func(_ context.Context, id qviews.ShardID, r *viewpb.GetQueryPlanRequest) (*viewpb.GetQueryPlanResponse, error) {
		offset := 0
		if id.VChannel == channels[1] {
			offset = 1
		}
		p := newTestSearchQueryPlan(id, &viewpb.QueryPlanMVCC{GrowingTimetick: ^uint64(0), TransformingTimetick: ^uint64(0)})
		p.Request = &viewpb.QueryPlan_LegacySearchRequest{LegacySearchRequest: proto.Clone(r.GetLegacySearchRequest()).(*internalpb.SearchRequest)}
		p.Version.DataVersion = &viewpb.DataVersion{}
		p.WorkNodes = nil
		for i := offset; i < 8; i += 2 {
			p.WorkNodes = append(p.WorkNodes, &viewpb.QueryPlanWorkNode{Node: &viewpb.QueryPlanWorkNode_QueryNode{QueryNode: &viewpb.QueryWorkNode{NodeId: int64(i + 1)}}})
		}
		return &viewpb.GetQueryPlanResponse{Primary: &viewpb.PlannedQuery{Plan: p}}, nil
	}}
	rpc := &legacyServiceClient{searchOnViewStream: func(ctx context.Context, node qviews.WorkNode, r *viewpb.SearchOnViewRequest) (sr.ReduceStream, error) {
		i := node.(qviews.QueryNode).ID - 1
		if stats[i].snapshot.Load() {
			// Exercise the original PR protocol and native pull policy.
			r.AcceptGroupUpdates = false
		}
		return reduce.NewSearchGRPCReduceStream(ctx, clients[i], r)
	}}
	proxy := NewLegacyViewQueryClient(ViewQueryClientConfig{MaxRetries: 1}, planner, rpc, &legacyResolver{vchannels: channels})
	defer proxy.Close()
	f, err := os.Create(distDir + "/results.jsonl")
	require.NoError(t, err)
	defer f.Close()
	encoder := json.NewEncoder(f)
	compareUpdates := os.Getenv("GROUP_COMPARE_UPDATES") == "1"
	repetitions := 3
	if compareUpdates {
		// Give each protocol three first and three second runs per query.
		repetitions = 6
	}
	for rep := -1; rep < repetitions; rep++ {
		for q := 0; q < 6; q++ {
			val := queries[8+q*768*4 : 8+(q+1)*768*4]
			req.PlaceholderGroup, err = proto.Marshal(&commonpb.PlaceholderGroup{Placeholders: []*commonpb.PlaceholderValue{{Tag: "$0", Type: commonpb.PlaceholderType_FloatVector, Values: [][]byte{val}}}})
			require.NoError(t, err)
			for order := 0; order < 2; order++ {
				mode := (q+rep+1)%2 == order
				ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
				for i := range stats {
					stats[i].next.Store(0)
					stats[i].bytes.Store(0)
					stats[i].quota.Store(0)
					stats[i].credits.Store(0)
					stats[i].retained.Store(0)
					stats[i].requestBytes.Store(0)
					stats[i].snapshot.Store(compareUpdates && !mode)
				}
				var baseline *mockey.Mocker
				if !mode && !compareUpdates {
					baseline = mockey.Mock(groupedCursorRequest).Return(false).Build()
				}
				start := time.Now()
				result, err := proxy.Legacy().Search(ctx, &LegacySearchRequest{Req: req, AllowStreaming: true, ReduceStreamChunkBytes: 262144})
				require.NoError(t, err)
				root := result.Stream
				var ids []int64
				var groupKeys []int32
				for {
					chunk, e := root.Recv()
					if errors.Is(e, io.EOF) {
						break
					}
					require.NoError(t, e)
					ids = append(ids, chunk.ResultData.GetIds().GetIntId().GetData()...)
					group := reduce.FindGroupByFieldData(chunk.ResultData, 103, true)
					groupKeys = append(groupKeys, group.GetScalars().GetIntData().GetData()...)
				}
				require.NoError(t, root.Close())
				cancel()
				ms := float64(time.Since(start).Nanoseconds()) / 1e6
				if baseline != nil {
					baseline.UnPatch()
				}
				require.Len(t, ids, 100000)
				require.Len(t, groupKeys, len(ids))
				for row, id := range ids {
					if int64(groupKeys[row]) != id/4 {
						t.Fatalf("row %d: ID %d has group key %d", row, id, groupKeys[row])
					}
				}
				if rep >= 0 {
					record := map[string]any{"q": q, "rep": rep, "mode": mode, "ms": ms, "count": len(ids)}
					record["ids"] = ids
					var more, bytes, quotas, credits, retained, requestBytes []int64
					for i := range stats {
						requestBytes = append(requestBytes, stats[i].requestBytes.Load())
						credits = append(credits, stats[i].credits.Load())
						retained = append(retained, stats[i].retained.Load())
						more = append(more, stats[i].next.Load())
						bytes = append(bytes, stats[i].bytes.Load())
						quotas = append(quotas, stats[i].quota.Load())
					}
					if compareUpdates {
						record["comparison"] = "updates"
						record["request_bytes"] = requestBytes
						record["credits"] = credits
						record["retained"] = retained
					}
					record["next"] = more
					record["bytes"] = bytes
					record["quota"] = quotas
					require.NoError(t, encoder.Encode(record))
				}
			}
		}
	}
}
