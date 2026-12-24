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
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/util/fastpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// DecodeSearchChunk validates the shape of a worker frame before either
// reducer uses per-query offsets to access rows.
func DecodeSearchChunk(chunk *internalpb.SearchResults, nq, topK int64) (*schemapb.SearchResultData, error) {
	if chunk.GetNumQueries() != 0 && chunk.GetNumQueries() != nq {
		return nil, merr.WrapErrServiceInternalMsg("Search Chunk nq %d does not match request nq %d", chunk.GetNumQueries(), nq)
	}
	if chunk.GetTopK() != 0 && chunk.GetTopK() != topK {
		return nil, merr.WrapErrServiceInternalMsg("Search Chunk topK %d does not match request topK %d", chunk.GetTopK(), topK)
	}

	data := chunk.GetResultData()
	if data == nil && len(chunk.GetSlicedBlob()) > 0 {
		data = &schemapb.SearchResultData{}
		if err := fastpb.UnmarshalSearchResultData(chunk.GetSlicedBlob(), data); err != nil {
			return nil, merr.WrapErrServiceInternalErr(err, "decode Search Chunk")
		}
	}
	if data == nil {
		data = &schemapb.SearchResultData{
			NumQueries: nq,
			TopK:       topK,
			Topks:      make([]int64, nq),
		}
	}

	if data.GetNumQueries() != nq {
		return nil, merr.WrapErrServiceInternalMsg("Search Chunk data nq %d does not match request nq %d", data.GetNumQueries(), nq)
	}
	if data.GetTopK() != topK {
		return nil, merr.WrapErrServiceInternalMsg("Search Chunk data topK %d does not match request topK %d", data.GetTopK(), topK)
	}
	data, err := NormalizeSearchResultTopks(data, nq)
	if err != nil {
		return nil, err
	}
	if err := validateSearchChunkRows(data); err != nil {
		return nil, err
	}
	return data, nil
}

func validateSearchChunkRows(data *schemapb.SearchResultData) error {
	hitCount := typeutil.GetSizeOfIDs(data.GetIds())
	if len(data.GetScores()) != hitCount {
		return merr.WrapErrServiceInternalMsg("Search Chunk score count %d does not match hit count %d", len(data.GetScores()), hitCount)
	}

	totalTopK := int64(0)
	for _, count := range data.GetTopks() {
		if count < 0 {
			return merr.WrapErrServiceInternalMsg("Search Chunk contains a negative per-query hit count %d", count)
		}
		if count > int64(hitCount)-totalTopK {
			return merr.WrapErrServiceInternalMsg("Search Chunk Topks total exceeds hit count %d", hitCount)
		}
		totalTopK += count
	}
	if totalTopK != int64(hitCount) {
		return merr.WrapErrServiceInternalMsg("Search Chunk Topks total %d does not match hit count %d", totalTopK, hitCount)
	}

	if data.ElementIndices != nil && len(data.ElementIndices.Data) != hitCount {
		return merr.WrapErrServiceInternalMsg("unaligned search chunk element indices")
	}
	return nil
}
