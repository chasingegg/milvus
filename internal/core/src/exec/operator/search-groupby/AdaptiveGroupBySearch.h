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

#pragma once

#include <vector>

#include "common/QueryInfo.h"
#include "common/QueryResult.h"

namespace milvus::query {
struct Plan;
}

namespace milvus::segcore {
class SegmentInternalInterface;
class SegmentReadSnapshot;
}  // namespace milvus::segcore

namespace milvus::exec {

// Release only iterator-owned state. Result columns and the segment read
// lease/snapshot are still needed by reduction, export and field retrieval.
void
ReleaseGroupByIterators(SearchResult& result);

void
InitializeAdaptiveGroupBy(SearchResult& result,
                          const SearchInfo& info,
                          const segcore::SegmentInternalInterface& segment,
                          OpContext* op_context,
                          const segcore::SegmentReadSnapshot* snapshot,
                          bool use_json_stats);

bool
RequestGroupByPages(const std::vector<SearchResult*>& results,
                    const SearchInfo& info,
                    int64_t nq,
                    int64_t* quotas,
                    OpContext* op_context);

void
ReadGroupByPage(SearchResult& result,
                const query::Plan& plan,
                const int64_t* quotas,
                int64_t nq,
                OpContext& op_context);

}  // namespace milvus::exec
