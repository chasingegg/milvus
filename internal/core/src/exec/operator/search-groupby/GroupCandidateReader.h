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

#include <algorithm>
#include <optional>
#include <vector>

#include "common/QueryResult.h"
#include "folly/futures/Future.h"
#include "segcore/Utils.h"
#include "storage/PrefetchThreadPool.h"

namespace milvus::exec {
// Advance a single ANN iterator serially. While grouping the current block,
// fetch at most one more block, and only from a quota already granted. One raw
// hit can add at most one group, so the deficit is a lower bound on needed
// candidates. This leaves strict completion and the frontier at exactly the
// same iterator position as scalar pulls.
class GroupCandidateReader {
    using Hit = std::pair<int64_t, float>;
    using Batch = std::vector<Hit>;
    static constexpr int64_t kBlock = 1024;

 public:
    GroupCandidateReader(VectorIterator& iterator, OpContext* context)
        : iterator_(iterator), context_(context) {
    }

    ~GroupCandidateReader() {
        if (pending_) {
            pending_->wait();
        }
    }

    std::optional<Hit>
    Next(int64_t demand) {
        if (position_ == current_.size()) {
            if (pending_) {
                auto future = std::move(*pending_);
                pending_.reset();
                current_ = std::move(future).get();
            } else if (demand >= kBlock) {
                current_ = ReadBlock();
            } else {
                return ReadOne();
            }
            position_ = 0;
            if (current_.empty()) {
                return std::nullopt;
            }
        }
        const auto remaining =
            static_cast<int64_t>(current_.size() - position_);
        if (!pending_ && remaining == kBlock / 2 &&
            demand >= remaining + kBlock) {
            pending_.emplace(folly::via(GetPrefetchThreadPool().get(),
                                        [this] { return ReadBlock(); }));
        }
        return current_[position_++];
    }

 private:
    std::optional<Hit>
    ReadOne() {
        segcore::CheckCancellation(
            context_, 0, "adaptive group-by candidate pull");
        if (!iterator_.HasNext()) {
            return std::nullopt;
        }
        auto hit = iterator_.Next();
        AssertInfo(hit.has_value(),
                   "adaptive group-by iterator returned no candidate");
        return hit;
    }

    Batch
    ReadBlock() {
        Batch batch;
        batch.reserve(kBlock);
        while (batch.size() < kBlock) {
            auto hit = ReadOne();
            if (!hit) {
                break;
            }
            batch.push_back(*hit);
        }
        return batch;
    }

    VectorIterator& iterator_;
    OpContext* context_;
    Batch current_;
    size_t position_ = 0;
    std::optional<folly::Future<Batch>> pending_;
};

}  // namespace milvus::exec
