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
#include "segcore/Utils.h"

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
