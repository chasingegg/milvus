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

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>

#include "exec/operator/search-groupby/GroupCandidateReader.h"
#include "exec/operator/search-groupby/SearchGroupByOperator.h"
#include "folly/ScopeGuard.h"
#include "query/PlanImpl.h"
#include "query/Utils.h"
#include "segcore/Utils.h"

namespace milvus::exec {
namespace {

using IntegerKey = SearchResult::IntegerGroupKey;

bool
UseIntegerKey(const SearchInfo& info,
              const segcore::SegmentInternalInterface& segment) {
    if (info.group_by_field_ids_.size() != 1) {
        return false;
    }
    switch (segment.GetFieldDataType(info.group_by_field_ids_.front())) {
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
        case DataType::INT64:
            return true;
        default:
            return false;
    }
}

IntegerKey
IntegerValue(const CompositeGroupKey& key) {
    const auto& value = key[0];
    if (!value || std::holds_alternative<std::monostate>(*value)) {
        return std::nullopt;
    }
    return std::visit(
        [](const auto& v) -> int64_t {
            if constexpr (std::is_integral_v<std::decay_t<decltype(v)>>) {
                return v;
            } else {
                ThrowInfo(UnexpectedError,
                          "non-integer value in integer group column");
            }
        },
        *value);
}

int64_t
StrictPhaseOneBudget(const SearchInfo& info,
                     int64_t nq,
                     const segcore::SegmentInternalInterface& segment) {
    if (!query::CanUseStrictGroupControls(info, nq)) {
        return 0;
    }
    // Match TryStrictGroupFilteredSearch's typed dispatch. In particular,
    // JSON grouping uses the composite path, which has no phase-one budget.
    switch (segment.GetFieldDataType(info.group_by_field_ids_.front())) {
        case DataType::BOOL:
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
        case DataType::INT64:
        case DataType::TIMESTAMPTZ:
        case DataType::VARCHAR:
            return query::StrictGroupPhase1CandidateLimit(info);
        default:
            return 0;
    }
}

// Replay accepted phase-one rows when the existing strict completion strategy
// takes over. The ANN cursor itself is retained and continues after this prefix.
class ReplayGroupCandidates final : public VectorIterator {
 public:
    ReplayGroupCandidates(std::vector<std::pair<int64_t, float>> prefix,
                          std::optional<std::pair<int64_t, float>> pending,
                          std::shared_ptr<VectorIterator> tail,
                          OpContext* context)
        : prefix_(std::move(prefix)),
          pending_(pending),
          tail_(std::move(tail)),
          context_(context) {
    }

    bool
    HasNext() override {
        segcore::CheckCancellation(context_, 0, "strict group-by continuation");
        return position_ < prefix_.size() || pending_ || tail_->HasNext();
    }

    std::optional<std::pair<int64_t, float>>
    Next() override {
        segcore::CheckCancellation(context_, 0, "strict group-by continuation");
        if (position_ < prefix_.size()) {
            return prefix_[position_++];
        }
        if (pending_) {
            return std::exchange(pending_, std::nullopt);
        }
        return tail_->Next();
    }

 private:
    std::vector<std::pair<int64_t, float>> prefix_;
    size_t position_ = 0;
    std::optional<std::pair<int64_t, float>> pending_;
    std::shared_ptr<VectorIterator> tail_;
    OpContext* context_;
};

template <typename Key, typename Hash = std::hash<Key>>
class AdaptiveGroupByIterator final : public GroupBySearchIterator {
    // Only used while assembling a page. Between pulls SearchResult owns
    // the rows, and the cursor owns just the counts and continuation state.
    struct GroupCandidate {
        int64_t offset;
        float distance;
        const Key* key;
        int32_t element_index;
    };

    static auto&
    GroupKeys(SearchResult& result) {
        if constexpr (std::is_same_v<Key, IntegerKey>) {
            return result.integer_group_by_values_;
        } else {
            return result.composite_group_by_values_;
        }
    }

    static decltype(auto)
    Value(const CompositeGroupKey& key) {
        if constexpr (std::is_same_v<Key, IntegerKey>) {
            return IntegerValue(key);
        } else {
            return (key);
        }
    }

 public:
    AdaptiveGroupByIterator(const SearchInfo& info,
                            int64_t num_queries,
                            std::unique_ptr<OpContext> scalar_context,
                            std::shared_ptr<MultiFieldDataGetter> getter,
                            const segcore::SegmentInternalInterface& segment,
                            const segcore::SegmentReadSnapshot* snapshot,
                            bool use_json_stats)
        : info_(info),
          scalar_context_(std::move(scalar_context)),
          getter_(std::move(getter)),
          queries_(num_queries),
          segment_(segment),
          snapshot_(snapshot),
          use_json_stats_(use_json_stats) {
    }

    int64_t
    GroupCount(int64_t query) const override {
        const auto& state = queries_.at(query);
        return state.finished_groups.value_or(state.counts.size());
    }

    bool
    CanExpand(int64_t query) const override {
        const auto& state = queries_.at(query);
        return !state.exhausted && !state.strict_complete &&
               GroupCount(query) < info_.topk_;
    }

    float
    Frontier(int64_t query) const override {
        // This is the next buffered candidate's score, not a certified bound
        // on the rest of an ANN iterator. Use it only to schedule continuation.
        const auto score = queries_.at(query).frontier;
        return std::isfinite(score) ? score
                                    : std::numeric_limits<float>::infinity();
    }

    void
    Expand(SearchResult& result,
           const std::vector<int64_t>& limits,
           OpContext* op_context,
           bool normalize_scores) override {
        AssertInfo(limits.size() == queries_.size(),
                   "adaptive group-by query count mismatch");
        if (scalar_context_) {
            scalar_context_->cancellation_token =
                op_context->cancellation_token;
            scalar_context_->trace_context = op_context->trace_context;
            scalar_context_->trace_span = op_context->trace_span;
        }
        auto record_scalar_reads = folly::makeGuard([&] {
            if (scalar_context_) {
                op_context->storage_usage.scanned_cold_bytes.fetch_add(
                    scalar_context_->storage_usage.scanned_cold_bytes.exchange(
                        0));
                op_context->storage_usage.scanned_total_bytes.fetch_add(
                    scalar_context_->storage_usage.scanned_total_bytes.exchange(
                        0));
            }
        });
        const float sign = PositivelyRelated(info_.metric_type_) ? 1.0F : -1.0F;
        const bool strict = info_.strict_group_size_ && info_.group_size_ > 1;
        const auto phase1_budget =
            StrictPhaseOneBudget(info_, queries_.size(), segment_);
        // Completed queries may share a result with other queries that
        // still advance. Rebuild their rows from the aligned output too.
        auto previous = std::move(GroupKeys(result));
        std::vector<std::vector<GroupCandidate>> pages(queries_.size());
        for (size_t query = 0; query < queries_.size(); ++query) {
            auto& rows = pages[query];
            if (previous) {
                const auto begin = result.topk_per_nq_prefix_sum_[query];
                const auto end = result.topk_per_nq_prefix_sum_[query + 1];
                rows.reserve(end - begin);
                for (size_t i = begin; i < end; ++i) {
                    // Continuations read scores normalized by the initial
                    // segment search. Sort raw distances in both phases.
                    rows.push_back({result.seg_offsets_[i],
                                    sign * result.distances_[i],
                                    &(*previous)[i],
                                    info_.element_level()
                                        ? result.element_indices_[i]
                                        : -1});
                }
            }
            auto& state = queries_[query];
            const auto limit = std::min(limits[query], info_.topk_);
            if (limit <= GroupCount(query) || !CanExpand(query)) {
                continue;
            }
            const auto capacity = std::min(limit, result.total_data_cnt_);
            state.counts.reserve(capacity);
            rows.reserve(capacity);
            const auto& iterator = result.vector_iterators_->at(query);
            std::optional<GroupCandidateReader> reader;
            if (info_.group_by_iterator_prefetch_ && normalize_scores) {
                reader.emplace(*iterator, op_context);
            }
            auto read_candidate =
                [&](bool frontier) -> std::optional<std::pair<int64_t, float>> {
                segcore::CheckCancellation(op_context, 0, "adaptive group-by");
                std::optional<std::pair<int64_t, float>> candidate;
                if (reader) {
                    auto demand = frontier ? 1 : limit - GroupCount(query);
                    if (!frontier && phase1_budget > 0) {
                        demand = std::min(
                            demand, phase1_budget - state.phase1_candidates);
                    }
                    candidate = reader->Next(demand);
                } else if (iterator->HasNext()) {
                    candidate = iterator->Next();
                    AssertInfo(
                        candidate.has_value(),
                        "adaptive group-by iterator returned no candidate");
                }
                if (!candidate) {
                    state.exhausted = true;
                    return std::nullopt;
                }
                const auto [offset, distance] = *candidate;
                AssertInfo(
                    offset >= 0 && offset < result.total_data_cnt_,
                    "adaptive group-by iterator returned invalid offset {}",
                    offset);
                state.frontier = sign * distance;
                return candidate;
            };
            CompositeGroupKey key;
            while (GroupCount(query) < limit && !state.exhausted &&
                   !state.strict_complete &&
                   (phase1_budget == 0 ||
                    state.phase1_candidates < phase1_budget)) {
                segcore::CheckCancellation(op_context, 0, "adaptive group-by");
                auto candidate =
                    state.pending ? std::exchange(state.pending, std::nullopt)
                                  : read_candidate(false);
                if (!candidate) {
                    break;
                }
                ++state.phase1_candidates;
                const auto [raw_offset, distance] = *candidate;
                auto offset = raw_offset;
                int32_t element_index = -1;
                if (info_.element_level()) {
                    const auto row =
                        info_.struct_element_offsets_->ElementIDToRowInfo(
                            raw_offset);
                    offset = row.row_id;
                    element_index = row.element_index;
                }
                getter_->GetInto(offset, key);
                auto group = state.counts.try_emplace(Value(key), 0).first;
                if (group->second < info_.KeptGroupSize()) {
                    ++group->second;
                    rows.push_back(
                        {offset, distance, &group->first, element_index});
                    if (strict) {
                        state.strict_prefix.push_back(*candidate);
                    }
                }
            }
            if (strict && !state.strict_complete &&
                (GroupCount(query) == info_.topk_ ||
                 (phase1_budget > 0 &&
                  state.phase1_candidates == phase1_budget))) {
                CompleteStrictGroups(result, query, op_context, rows);
            }
            if (GroupCount(query) < info_.topk_ && !state.exhausted &&
                !state.strict_complete && !state.pending) {
                state.pending = read_candidate(true);
            }
            auto closer = [sign](const auto& left, const auto& right) {
                if (left.distance != right.distance) {
                    return sign * left.distance > sign * right.distance;
                }
                return left.offset < right.offset;
            };
            if (!std::is_sorted(rows.begin(), rows.end(), closer)) {
                std::sort(rows.begin(), rows.end(), closer);
            }
        }
        result.seg_offsets_.clear();
        result.distances_.clear();
        result.primary_keys_.clear();
        result.element_indices_.clear();
        auto& group_keys = GroupKeys(result).emplace();
        size_t row_count = 0;
        for (const auto& rows : pages) {
            row_count += rows.size();
        }
        group_keys.reserve(row_count);
        result.seg_offsets_.reserve(row_count);
        result.distances_.reserve(row_count);
        result.topk_per_nq_prefix_sum_ = {0};
        for (size_t query = 0; query < pages.size(); ++query) {
            for (const auto& row : pages[query]) {
                result.seg_offsets_.push_back(row.offset);
                result.distances_.push_back(
                    normalize_scores ? sign * row.distance : row.distance);
                group_keys.push_back(*row.key);
                if (info_.element_level()) {
                    result.element_indices_.push_back(row.element_index);
                }
            }
            result.topk_per_nq_prefix_sum_.push_back(
                result.seg_offsets_.size());
            // No reader or row references remain for this query. A sibling
            // may still need shared filter pins and the scalar getter.
            if (!CanExpand(query)) {
                auto& state = queries_[query];
                state.finished_groups = GroupCount(query);
                decltype(state.counts){}.swap(state.counts);
                decltype(state.strict_prefix){}.swap(state.strict_prefix);
                result.vector_iterators_->at(query).reset();
            }
        }
        result.unity_topK_ = info_.topk_;
        result.group_size_ = info_.KeptGroupSize();
        result.element_level_ = info_.element_level();
    }

 private:
    struct QueryState {
        std::unordered_map<Key, int64_t, Hash> counts;
        std::optional<int64_t> finished_groups;
        std::optional<std::pair<int64_t, float>> pending;
        bool exhausted = false;
        bool strict_complete = false;
        int64_t phase1_candidates = 0;
        std::vector<std::pair<int64_t, float>> strict_prefix;
        float frontier = std::numeric_limits<float>::infinity();
    };

    void
    CompleteStrictGroups(SearchResult& result,
                         size_t query,
                         OpContext* op_context,
                         std::vector<GroupCandidate>& rows) {
        auto& state = queries_[query];
        auto completion_info = info_;
        // Phase one already enforced the original request's candidate budget.
        // Lock exactly the discovered group set, including a budget-truncated
        // set, before applying the existing completion strategy.
        completion_info.topk_ = state.counts.size();
        completion_info.strict_group_phase1_candidate_weight_ = 0;
        if (!query::CanUseStrictGroupControls(info_, queries_.size())) {
            completion_info.strict_group_strategy_ =
                StrictGroupStrategy::Original;
        }
        auto replay = std::make_shared<ReplayGroupCandidates>(
            std::move(state.strict_prefix),
            std::exchange(state.pending, std::nullopt),
            result.vector_iterators_->at(query),
            op_context);
        std::vector<CompositeGroupKey> groups;
        std::vector<int64_t> offsets;
        std::vector<float> distances;
        std::vector<size_t> prefix;
        std::vector<int32_t> elements;
        // Strict completion clears its per-group provider. Other query
        // iterators still reference the common input bitmap until completion.
        auto filter_owner = result.vector_search_filter_owner_;
        auto restore_filter = folly::makeGuard([&] {
            result.vector_search_filter_owner_ = std::move(filter_owner);
        });
        SearchGroupBy(op_context,
                      {replay},
                      completion_info,
                      groups,
                      segment_,
                      offsets,
                      distances,
                      prefix,
                      info_.element_level() ? &elements : nullptr,
                      &result,
                      snapshot_,
                      use_json_stats_);
        rows.clear();
        state.counts.clear();
        for (size_t i = 0; i < offsets.size(); ++i) {
            auto group = state.counts.try_emplace(Value(groups[i]), 0).first;
            ++group->second;
            rows.push_back({offsets[i],
                            distances[i],
                            &group->first,
                            info_.element_level() ? elements[i] : -1});
        }
        state.strict_complete = true;
    }

    SearchInfo info_;
    std::unique_ptr<OpContext> scalar_context_;
    std::shared_ptr<MultiFieldDataGetter> getter_;
    std::vector<QueryState> queries_;
    const segcore::SegmentInternalInterface& segment_;
    const segcore::SegmentReadSnapshot* snapshot_;
    bool use_json_stats_;
};

std::vector<bool>
GroupByContinuation(const std::vector<SearchResult*>& results,
                    int64_t query,
                    int64_t topk,
                    int64_t group_size,
                    OpContext* op_context) {
    segcore::CheckCancellation(op_context, 0, "adaptive group-by merge");
    std::vector<bool> needs_expansion(results.size(), false);
    std::vector<std::pair<float, size_t>> frontiers;
    for (size_t s = 0; s < results.size(); ++s) {
        const auto& cursor = results[s]->group_by_iterator_;
        if (cursor && cursor->CanExpand(query)) {
            frontiers.emplace_back(cursor->Frontier(query), s);
        }
    }
    if (frontiers.empty()) {
        return needs_expansion;
    }
    const int64_t target = topk * group_size;
    const int64_t lookahead = (1 + (topk - 1) / results.size()) * group_size;
    // Distinct groups and PK deduplication can only reduce the number of
    // accepted rows. If even the raw rows ahead of a cursor cannot fill the
    // request, that cursor must advance. Sorted pages let us pick the next
    // batch without rebuilding the deduplication tables for a partial result.
    auto rows_ahead = [&](float score) {
        int64_t count = 0;
        for (const auto* r : results) {
            if (r->seg_offsets_.empty()) {
                continue;
            }
            const auto begin =
                r->distances_.begin() + r->topk_per_nq_prefix_sum_[query];
            const auto end =
                r->distances_.begin() + r->topk_per_nq_prefix_sum_[query + 1];
            count +=
                std::lower_bound(begin, end, score, std::greater<float>()) -
                begin;
        }
        return count;
    };
    std::sort(frontiers.begin(), frontiers.end(), std::greater<>());
    const auto first_rank = rows_ahead(frontiers.front().first);
    if (first_rank < target) {
        const auto window = std::min(target, first_rank + lookahead);
        const auto end = std::partition_point(
            frontiers.begin() + 1, frontiers.end(), [&](const auto& f) {
                return rows_ahead(f.first) < window;
            });
        for (auto it = frontiers.begin(); it != end; ++it) {
            needs_expansion[it->second] = true;
        }
        return needs_expansion;
    }
    struct CandidateRef {
        const SearchResult* result;
        size_t row;
        size_t segment;
        bool continuation = false;
    };
    auto farther = [query](const CandidateRef& left,
                           const CandidateRef& right) {
        const auto left_score =
            left.continuation ? left.result->group_by_iterator_->Frontier(query)
                              : left.result->distances_[left.row];
        const auto right_score =
            right.continuation
                ? right.result->group_by_iterator_->Frontier(query)
                : right.result->distances_[right.row];
        if (left_score != right_score) {
            return left_score < right_score;
        }
        // A continuation has no PK yet. Expand before resolving a score tie.
        if (left.continuation || right.continuation) {
            return left.continuation != right.continuation
                       ? !left.continuation
                       : left.segment > right.segment;
        }
        const auto& left_pk = left.result->primary_keys_[left.row];
        const auto& right_pk = right.result->primary_keys_[right.row];
        if (left_pk != right_pk) {
            return left_pk > right_pk;
        }
        if (left.result->element_level_ && right.result->element_level_) {
            const auto lhs = left.result->element_indices_[left.row];
            const auto rhs = right.result->element_indices_[right.row];
            if (lhs != rhs) {
                return lhs > rhs;
            }
        }
        return left.segment > right.segment;
    };
    std::priority_queue<CandidateRef,
                        std::vector<CandidateRef>,
                        decltype(farther)>
        candidates(farther);
    for (size_t segment = 0; segment < results.size(); ++segment) {
        const auto* result = results[segment];
        if (result->group_by_iterator_ &&
            result->group_by_iterator_->CanExpand(query)) {
            candidates.push({result, 0, segment, true});
        }
        if (result->seg_offsets_.empty()) {
            continue;
        }
        AssertInfo(
            result->HasGroupByColumns() &&
                result->primary_keys_.size() == result->seg_offsets_.size(),
            "adaptive group-by requires grouped results with primary keys");
        const auto row = result->topk_per_nq_prefix_sum_.at(query);
        if (row < result->topk_per_nq_prefix_sum_.at(query + 1)) {
            candidates.push({result, row, segment});
        }
    }
    std::unordered_set<PkType> accepted_pks;
    std::unordered_map<PkType, std::unordered_set<int32_t>> accepted_elements;
    // A window can also contain an eager child. Normalize its single
    // integer key when comparing it with compact cursor results.
    const bool compact =
        std::any_of(results.begin(), results.end(), [](const auto* r) {
            return r->integer_group_by_values_.has_value();
        });
    GroupByKeyMap<IntegerKey> integers(compact ? topk : 0, group_size, true);
    CompositeGroupByMap groups(compact ? 0 : topk, group_size, true);
    auto accept_group = [&](const SearchResult& r, size_t row) {
        if (!compact) {
            return groups.Push(r.composite_group_by_values_->at(row));
        }
        return integers.Push(
            r.integer_group_by_values_
                ? r.integer_group_by_values_->at(row)
                : IntegerValue(r.composite_group_by_values_->at(row)));
    };
    // Once a frontier is reached we need another page. Look ahead by one
    // segment's fair share to find peers at similar ranks, then pull them
    // together. Scanning every weaker child here makes cold segments advance
    // just because their combined first pages contain duplicate keys.
    int64_t accepted = 0;
    std::optional<int64_t> stop_after;
    while (!candidates.empty()) {
        segcore::CheckCancellation(op_context, 0, "adaptive group-by merge");
        const auto candidate = candidates.top();
        candidates.pop();
        if (candidate.continuation) {
            needs_expansion[candidate.segment] = true;
            if (!stop_after) {
                stop_after = accepted + lookahead;
            }
            continue;
        }
        const auto& pk = candidate.result->primary_keys_[candidate.row];
        const auto element =
            candidate.result->element_level_
                ? candidate.result->element_indices_[candidate.row]
                : -1;
        const bool duplicate = candidate.result->element_level_
                                   ? accepted_elements[pk].count(element) != 0
                                   : accepted_pks.count(pk) != 0;
        if (!duplicate && accept_group(*candidate.result, candidate.row)) {
            if (candidate.result->element_level_) {
                accepted_elements[pk].insert(element);
            } else {
                accepted_pks.insert(pk);
            }
            ++accepted;
            if ((compact ? integers.IsGroupResEnough()
                         : groups.IsGroupResEnough()) ||
                (stop_after && accepted >= *stop_after)) {
                // Recheck the cutoff after these children have advanced.
                return needs_expansion;
            }
        }
        if (candidate.row + 1 <
            candidate.result->topk_per_nq_prefix_sum_[query + 1]) {
            candidates.push(
                {candidate.result, candidate.row + 1, candidate.segment});
        }
    }
    return needs_expansion;
}

// Expansion can reorder earlier rows and strict completion can replace them.
// Reuse their keys by segment offset and read only new offsets from storage.
void
FillPagePrimaryKeys(SearchResult& result,
                    const query::Plan& plan,
                    const std::vector<int64_t>& previous_offsets,
                    std::vector<PkType> keys,
                    OpContext& context) {
    std::unordered_map<int64_t, size_t> positions;
    positions.reserve(result.seg_offsets_.size());
    for (size_t i = 0; i < previous_offsets.size(); ++i) {
        positions.try_emplace(previous_offsets[i], i);
    }
    SearchResult missing;
    for (auto offset : result.seg_offsets_) {
        const auto index = keys.size() + missing.seg_offsets_.size();
        if (positions.try_emplace(offset, index).second) {
            missing.seg_offsets_.push_back(offset);
        }
    }
    if (!missing.seg_offsets_.empty()) {
        missing.distances_.resize(missing.seg_offsets_.size());
        static_cast<segcore::SegmentInterface*>(result.segment_)
            ->FillPrimaryKeys(&plan, missing, &context);
        result.pk_type_ = missing.pk_type_;
        keys.insert(keys.end(),
                    std::make_move_iterator(missing.primary_keys_.begin()),
                    std::make_move_iterator(missing.primary_keys_.end()));
        result.search_storage_cost_.scanned_remote_bytes +=
            missing.search_storage_cost_.scanned_remote_bytes;
        result.search_storage_cost_.scanned_total_bytes +=
            missing.search_storage_cost_.scanned_total_bytes;
    }
    result.primary_keys_.reserve(result.seg_offsets_.size());
    for (auto offset : result.seg_offsets_) {
        result.primary_keys_.push_back(keys[positions.at(offset)]);
    }
}

void
ReleaseIfComplete(SearchResult& result) {
    for (int64_t q = 0; q < result.total_nq_; ++q) {
        if (result.group_by_iterator_->CanExpand(q)) {
            return;
        }
    }
    ReleaseGroupByIterators(result);
}

}  // namespace

void
ReleaseGroupByIterators(SearchResult& result) {
    if (!result.group_by_iterator_) {
        return;
    }
    result.group_by_iterator_.reset();
    result.vector_iterators_.reset();
    result.element_iterators_.reset();
    result.ClearVectorSearchProvider();
    result.pinned_bitsets_.clear();
    result.chunk_buffers_.clear();
    result.resource_pins_.clear();
    result.growing_index_pin_.reset();
    result.iterator_op_context_.reset();
}

void
InitializeAdaptiveGroupBy(SearchResult& result,
                          const SearchInfo& info,
                          const segcore::SegmentInternalInterface& segment,
                          OpContext* op_context,
                          const segcore::SegmentReadSnapshot* snapshot,
                          bool use_json_stats) {
    // ANN prefetch and scalar grouping can enter storage concurrently. Each
    // needs its own tracing slot while reading the same pinned segment state.
    std::unique_ptr<OpContext> scalar_context;
    if (info.group_by_iterator_prefetch_ && op_context) {
        scalar_context = std::make_unique<OpContext>(
            op_context->cancellation_token, op_context->sequence_id);
        scalar_context->runtime_load_priority =
            op_context->runtime_load_priority;
        scalar_context->coload_fields = op_context->coload_fields;
        scalar_context->pinned_segment_state = op_context->pinned_segment_state;
        scalar_context->pinned_state_owner = op_context->pinned_state_owner;
        scalar_context->build_id = op_context->build_id;
        scalar_context->trace_context = op_context->trace_context;
        scalar_context->trace_span = op_context->trace_span;
    }
    auto* getter_context = scalar_context ? scalar_context.get() : op_context;
    auto getter =
        std::make_shared<MultiFieldDataGetter>(getter_context,
                                               segment,
                                               info.group_by_field_ids_,
                                               info.json_path_,
                                               info.json_type_,
                                               info.strict_cast_,
                                               snapshot,
                                               use_json_stats);
    auto make_cursor = [&](auto key, auto hash) {
        using Cursor = AdaptiveGroupByIterator<decltype(key), decltype(hash)>;
        return std::make_shared<Cursor>(info,
                                        result.total_nq_,
                                        std::move(scalar_context),
                                        std::move(getter),
                                        segment,
                                        snapshot,
                                        use_json_stats);
    };
    if (UseIntegerKey(info, segment)) {
        result.group_by_iterator_ =
            make_cursor(IntegerKey{}, std::hash<IntegerKey>{});
    } else {
        result.group_by_iterator_ =
            make_cursor(CompositeGroupKey{}, CompositeGroupKeyHash{});
    }
    result.group_by_iterator_->Expand(
        result,
        std::vector<int64_t>(result.total_nq_,
                             info.group_by_iterator_batch_size_),
        op_context,
        false);
    ReleaseIfComplete(result);
}

bool
RequestGroupByPages(const std::vector<SearchResult*>& results,
                    const SearchInfo& info,
                    int64_t nq,
                    int64_t* quotas,
                    OpContext* op_context) {
    if (results.empty()) {
        return false;
    }
    bool more = false;
    for (int64_t q = 0; q < nq; ++q) {
        auto next = GroupByContinuation(
            results, q, info.topk_, info.KeptGroupSize(), op_context);
        const auto active = std::count(next.begin(), next.end(), true);
        // Give the hot children one initial page of headroom. An exact
        // K/active split would require a new round for even one shared group
        // or a slightly uneven distribution between these children.
        const auto share = active ? 1 + (info.topk_ - 1) / active : 0;
        const auto page = info.topk_ / static_cast<int64_t>(results.size());
        const auto quota = share + std::min(page, info.topk_ - share);
        for (size_t s = 0; s < results.size(); ++s) {
            quotas[s * nq + q] = next[s] ? quota : 0;
        }
        more |= active > 0;
    }
    return more;
}

void
ReadGroupByPage(SearchResult& result,
                const query::Plan& plan,
                const int64_t* quotas,
                int64_t nq,
                OpContext& op_context) {
    auto& cursor = *result.group_by_iterator_;
    auto& retained = *result.iterator_op_context_;
    retained.cancellation_token = op_context.cancellation_token;
    const auto cold = retained.storage_usage.scanned_cold_bytes.load();
    const auto total = retained.storage_usage.scanned_total_bytes.load();
    std::vector<int64_t> limits(nq);
    const auto k = plan.plan_node_->search_info_.topk_;
    for (int64_t q = 0; q < nq; ++q) {
        const auto count = cursor.GroupCount(q);
        const auto doubled =
            count + std::min(std::max<int64_t>(1, count), k - count);
        limits[q] = quotas[q] > 0 ? std::max(doubled, quotas[q]) : count;
    }
    const auto previous_offsets = result.seg_offsets_;
    auto previous_keys = std::move(result.primary_keys_);
    cursor.Expand(result, limits, &retained, true);
    result.search_storage_cost_.scanned_remote_bytes +=
        retained.storage_usage.scanned_cold_bytes.load() - cold;
    result.search_storage_cost_.scanned_total_bytes +=
        retained.storage_usage.scanned_total_bytes.load() - total;
    FillPagePrimaryKeys(
        result, plan, previous_offsets, std::move(previous_keys), op_context);
    segcore::SortEqualScoresByPks(&result);
    ReleaseIfComplete(result);
}
}  // namespace milvus::exec
