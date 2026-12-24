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

#include "AdaptiveGroupBySearch.h"

#include <gtest/gtest.h>

#include "exec/operator/search-groupby/GroupCandidateReader.h"
#include "query/PlanImpl.h"
#include "query/PlanNode.h"
#include "segcore/Utils.h"
#include "segcore/search_result_export_c.h"

namespace milvus::exec {
namespace {

class TestCursor final : public GroupBySearchIterator {
 public:
    explicit TestCursor(std::vector<float> scores)
        : frontier_(std::move(scores)) {
    }

    int64_t
    GroupCount(int64_t) const override {
        return 1;
    }
    bool
    CanExpand(int64_t) const override {
        return true;
    }
    float
    Frontier(int64_t q) const override {
        return frontier_.at(q);
    }
    void
    Expand(SearchResult&,
           const std::vector<int64_t>&,
           OpContext*,
           bool) override {
        FAIL() << "Demand calculation must not advance a cursor";
    }

 private:
    std::vector<float> frontier_;
};

SearchResult
FirstPage(std::vector<float> scores,
          std::vector<float> frontier,
          int64_t pk,
          int64_t key) {
    SearchResult r;
    r.total_nq_ = scores.size();
    r.distances_ = std::move(scores);
    r.composite_group_by_values_.emplace();
    r.topk_per_nq_prefix_sum_.push_back(0);
    for (int64_t q = 0; q < r.total_nq_; ++q) {
        r.seg_offsets_.push_back(0);
        r.primary_keys_.push_back(pk);
        CompositeGroupKey group;
        group.Add(key);
        r.composite_group_by_values_->push_back(std::move(group));
        r.topk_per_nq_prefix_sum_.push_back(q + 1);
    }
    r.group_by_iterator_ = std::make_shared<TestCursor>(std::move(frontier));
    return r;
}

TEST(GroupByPageDemand, ChoosesHotChildPerQueryAndStopsAtQuota) {
    SearchInfo info;
    info.topk_ = 2;
    info.group_size_ = 1;
    auto a = FirstPage({10, 5}, {9, 4}, 1, 1);
    auto b = FirstPage({5, 10}, {4, 9}, 2, 2);
    SearchResult empty;
    std::vector<SearchResult*> results{&a, &b, &empty};
    std::vector<int64_t> requests(6);
    EXPECT_TRUE(
        RequestGroupByPages(results, info, 2, requests.data(), nullptr));
    EXPECT_EQ(requests, (std::vector<int64_t>{2, 0, 0, 2, 0, 0}));

    a.group_by_iterator_ =
        std::make_shared<TestCursor>(std::vector<float>{3, 3});
    b.group_by_iterator_ =
        std::make_shared<TestCursor>(std::vector<float>{3, 3});
    EXPECT_FALSE(
        RequestGroupByPages(results, info, 2, requests.data(), nullptr));
    EXPECT_EQ(requests, (std::vector<int64_t>(6, 0)));

    // The same PK cannot fill two groups. Request every available tail, and
    // return a short result once all cursors are exhausted.
    b.primary_keys_ = a.primary_keys_;
    EXPECT_TRUE(
        RequestGroupByPages(results, info, 2, requests.data(), nullptr));
    EXPECT_EQ(requests, (std::vector<int64_t>{1, 1, 1, 1, 0, 0}));
    a.group_by_iterator_.reset();
    b.group_by_iterator_.reset();
    EXPECT_FALSE(
        RequestGroupByPages(results, info, 2, requests.data(), nullptr));
}
TEST(GroupByPageDemand, CompactAndEagerKeysShareOneGroupBudget) {
    SearchInfo info;
    info.topk_ = 2;
    info.group_size_ = 1;
    auto a = FirstPage({10}, {3}, 1, -7);
    auto b = FirstPage({9}, {2}, 2, -7);
    a.composite_group_by_values_.reset();
    a.integer_group_by_values_.emplace(1, -7);
    std::vector<int64_t> quotas(2);
    // Two rows but one group. A cold frontier must still be available.
    EXPECT_TRUE(RequestGroupByPages({&a, &b}, info, 1, quotas.data(), nullptr));
    a.integer_group_by_values_->front().reset();
    EXPECT_FALSE(
        RequestGroupByPages({&a, &b}, info, 1, quotas.data(), nullptr));
    b.composite_group_by_values_.reset();
    b.integer_group_by_values_.emplace(1, std::nullopt);
    EXPECT_TRUE(RequestGroupByPages({&a, &b}, info, 1, quotas.data(), nullptr));
}

TEST(GroupByPageDemand, RetainsColdChildrenUntilTheFinalWindow) {
    query::Plan plan(std::make_shared<Schema>());
    plan.plan_node_ = std::make_unique<query::VectorPlanNode>();
    plan.plan_node_->search_info_.topk_ = 2;
    plan.plan_node_->search_info_.group_size_ = 1;
    auto a = FirstPage({10}, {3}, 1, 1);
    auto b = FirstPage({9}, {2}, 2, 2);
    CSearchResult inputs[] = {&a, &b};
    int64_t quotas[2]{};
    bool more = false;
    float frontier = 0;
    uint8_t expandable = 0;
    folly::CancellationSource source;
    for (int64_t target : {1, 2}) {
        auto status = RequestGroupByWindow(&plan,
                                           inputs,
                                           2,
                                           1,
                                           true,
                                           quotas,
                                           &more,
                                           target,
                                           &frontier,
                                           &expandable,
                                           &source);
        ASSERT_EQ(status.error_code, 0) << status.error_msg;
        EXPECT_FALSE(more);
        if (target == 1) {
            EXPECT_EQ(expandable, 1);
            EXPECT_EQ(frontier, 3);
        }
        for (const auto* child : {&a, &b}) {
            EXPECT_EQ(child->group_by_iterator_ != nullptr, target == 1);
            EXPECT_EQ(child->GroupByRowCount(), 1);
        }
    }
}

TEST(GroupByPageDemand, TerminalReleaseKeepsAlignedRows) {
    auto result = FirstPage({10}, {3}, 1, 5);
    auto pin = std::make_shared<int>(1);
    result.resource_pins_.push_back(pin);
    result.vector_search_filter_owner_ = pin;
    result.vector_iterators_.emplace(1);
    result.element_iterators_.emplace(1);
    result.chunk_buffers_.push_back(std::make_unique<uint8_t[]>(64));
    result.iterator_op_context_ =
        std::make_shared<OpContext>(folly::CancellationToken{});
    ReleaseGroupByIterators(result);
    ReleaseGroupByIterators(result);
    EXPECT_EQ(pin.use_count(), 1);
    EXPECT_FALSE(result.group_by_iterator_);
    EXPECT_FALSE(result.vector_iterators_);
    EXPECT_FALSE(result.element_iterators_);
    EXPECT_FALSE(result.iterator_op_context_);
    EXPECT_TRUE(result.chunk_buffers_.empty());
    EXPECT_EQ(result.GroupByRowCount(), 1);
    EXPECT_EQ(std::get<int64_t>(result.primary_keys_.at(0)), 1);
    EXPECT_EQ(result.seg_offsets_, (std::vector<int64_t>{0}));
    EXPECT_EQ(result.distances_, (std::vector<float>{10}));
    EXPECT_EQ(result.topk_per_nq_prefix_sum_, (std::vector<size_t>{0, 1}));
}

TEST(GroupByPageDemand, ShortResultPrioritizesEarlierFrontiers) {
    auto a = FirstPage({10}, {9}, 1, 1);
    auto b = FirstPage({6}, {5}, 2, 2);
    auto c = FirstPage({2}, {1}, 3, 3);
    SearchInfo info;
    info.topk_ = 4;
    info.group_size_ = 1;
    std::vector<SearchResult*> results{&a, &b, &c};
    std::vector<int64_t> quotas(3);
    EXPECT_TRUE(RequestGroupByPages(results, info, 1, quotas.data(), nullptr));
    EXPECT_EQ(quotas, (std::vector<int64_t>{3, 3, 0}));
    a.group_by_iterator_.reset();
    b.group_by_iterator_.reset();
    EXPECT_TRUE(RequestGroupByPages(results, info, 1, quotas.data(), nullptr));
    EXPECT_EQ(quotas, (std::vector<int64_t>{0, 0, 4}));
}

TEST(GroupByPageDemand, PropagatesCancellationDuringMerge) {
    auto result = FirstPage({10}, {9}, 1, 1);
    SearchInfo info;
    info.topk_ = 2;
    info.group_size_ = 1;
    int64_t request = 0;
    folly::CancellationSource source;
    OpContext ctx(source.getToken());
    source.requestCancellation();
    try {
        RequestGroupByPages({&result}, info, 1, &request, &ctx);
        FAIL() << "Expected cancellation before selecting more pages";
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), ErrorCode::FollyCancel);
    }
}

// Demand is a bound on work, even when the iterator has many more hits.
TEST(GroupByPageDemand, PrefetchPreservesOrderAndNeverExceedsGrantedDemand) {
    class CountingIterator final : public VectorIterator {
     public:
        bool
        HasNext() override {
            return read < 10000;
        }
        std::optional<std::pair<int64_t, float>>
        Next() override {
            return std::pair<int64_t, float>{read++, 1};
        }
        int64_t read = 0;
    } iterator;
    for (const int64_t demand : {0, 1, 1024, 1025, 2050, 1777, 3100, 4000}) {
        auto first = iterator.read;
        const auto available = std::min<int64_t>(demand, 10000 - first);
        {
            GroupCandidateReader reader(iterator, nullptr);
            for (int64_t i = 0; i < available; ++i) {
                auto next = reader.Next(demand - i);
                ASSERT_TRUE(next.has_value());
                EXPECT_EQ(next->first, first + i);
            }
            if (demand > available) {
                EXPECT_FALSE(reader.Next(demand - available).has_value());
            }
        }
        EXPECT_EQ(iterator.read, first + available);
    }
}

TEST(GroupByPageDemand, SurfacesFailedPrefetchWhenTheCurrentBlockDrains) {
    class FailingIterator final : public VectorIterator {
     public:
        bool
        HasNext() override {
            return true;
        }
        std::optional<std::pair<int64_t, float>>
        Next() override {
            if (read == 1200) {
                throw SegcoreError(ErrorCode::FollyCancel,
                                   "cancelled candidate pull");
            }
            return std::pair<int64_t, float>{read++, 1};
        }
        int64_t read = 0;
    } iterator;
    GroupCandidateReader reader(iterator, nullptr);
    for (int64_t i = 0; i < 1024; ++i) {
        EXPECT_EQ(reader.Next(3000 - i)->first, i);
    }
    try {
        reader.Next(3000 - 1024);
        FAIL() << "prefetched failure lost";
    } catch (const SegcoreError& e) {
        EXPECT_EQ(e.get_error_code(), ErrorCode::FollyCancel);
    }
}
}  // namespace
}  // namespace milvus::exec
