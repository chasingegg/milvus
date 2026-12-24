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
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/util/reduce"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
)

// Measure the ordered window merge alone, without RPCs or ANN search.
func BenchmarkGroupPageTop100K(b *testing.B) {
	const k = 100000
	req := &internalpb.SearchRequest{Nq: 1, Topk: k, GroupSize: 1, GroupByFieldIds: []int64{103}, MetricType: "IP"}
	for _, shard := range []bool{true, false} {
		name := "root"
		sizes := []int{75000, 75000}
		if shard {
			name = "shard"
			sizes = []int{84000, 12500, 12500, 12500}
		}
		b.Run(name, func(b *testing.B) {
			inputs := make([][]*internalpb.SearchResults, len(sizes))
			for i, n := range sizes {
				for start := 0; start < n; start += 16384 {
					rows := min(n-start, 16384)
					ids := make([]int64, rows)
					scores := make([]float32, rows)
					keys := make([]int32, rows)
					for j := range ids {
						id := (start+j)*len(sizes) + i
						ids[j] = int64(id)
						scores[j] = -float32(id)
						keys[j] = int32(id)
					}
					column := &schemapb.ScalarField_IntData{IntData: &schemapb.IntArray{Data: keys}}
					field := &schemapb.FieldData{
						Type: schemapb.DataType_Int32, FieldId: 103,
						Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: column}},
					}
					data := &schemapb.SearchResultData{
						NumQueries: 1, TopK: k, Topks: []int64{int64(rows)}, Scores: scores,
						Ids:                &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: ids}}},
						GroupByFieldValues: []*schemapb.FieldData{field},
					}
					inputs[i] = append(inputs[i], reduce.GroupCandidateChunk(data))
				}
			}
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				readers := make([]ReduceStream, len(inputs))
				for i, chunks := range inputs {
					readers[i] = &snapshotReader{chunks: chunks}
				}
				stream := NewGroupPageReducer(req, readers, 256<<10, reduce.GroupPageOptions{Shard: shard, ScoreAware: true})
				p, err := reduce.ReadGroupPage(stream, k)
				if err != nil {
					b.Fatal(err)
				}
				if err := stream.Close(); err != nil {
					b.Fatal(err)
				}
				var total int
				for _, chunk := range p.Chunks {
					total += len(chunk.GetResultData().Scores)
				}
				if total != k {
					b.Fatalf("got %d hits", total)
				}
			}
		})
	}
}
