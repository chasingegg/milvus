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

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/querynodev2/segments"
	"github.com/milvus-io/milvus/internal/util/reduce"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// The worker protocol is shared with streaming reduction. Batch mode merges
// complete windows with the ordinary shard reducer and leaves the final group
// offset, distance restoration and ordering to the Proxy batch pipeline.
func newBatchGroupPager(ctx context.Context, req *internalpb.SearchRequest, children []reduce.ReduceStream[*internalpb.SearchResults], options reduce.GroupPageOptions) *reduce.GroupPager {
	return reduce.NewGroupPager(req, children, options, func(target int64, pages []*reduce.GroupPage) (*reduce.GroupPage, error) {
		var inputs []*internalpb.SearchResults
		var rows []*schemapb.SearchResultData
		var metadataCount int64
		metric := req.GetMetricType()
		for _, page := range pages {
			for _, chunk := range page.Chunks {
				data, err := reduce.DecodeSearchChunk(chunk, req.GetNq(), req.GetTopk())
				if err != nil {
					return nil, err
				}
				if metric == "" {
					metric = chunk.GetMetricType()
				}
				if chunk.GetMetricType() != "" && metric != chunk.GetMetricType() {
					return nil, merr.WrapErrServiceInternalMsg("group cursor metric %q does not match %q", chunk.GetMetricType(), metric)
				}
				inputs = append(inputs, chunk)
				// The batch reducer scans every input for each selected row.
				// Keep accounting-only update headers out of its merge.
				if len(data.GetScores()) == 0 && len(data.GetFieldsData()) == 0 {
					metadataCount += data.GetAllSearchCount()
					continue
				}
				rows = append(rows, data)
			}
		}
		info := reduce.NewReduceSearchResultInfo(req.GetNq(), target).WithMetricType(metric).
			WithGroupSize(req.GetGroupSize()).WithGroupByFieldIdsFromProto(req.GetGroupByFieldId(), req.GetGroupByFieldIds())
		data, err := segments.InitSearchReducer(info).ReduceSearchResultData(ctx, rows, info)
		if err != nil {
			return nil, err
		}
		// The quota bounds rows selected in this round. The outer request's
		// topK remains the wire and Proxy shape even on a short first page.
		data.TopK = req.GetTopk()
		data.AllSearchCount += metadataCount
		result := reduce.GroupCandidateChunk(data)
		result.MetricType = metric
		applyCosts := legacySearchCosts(inputs)
		applyCosts(result)
		return &reduce.GroupPage{Chunks: []*internalpb.SearchResults{result}}, nil
	})
}
