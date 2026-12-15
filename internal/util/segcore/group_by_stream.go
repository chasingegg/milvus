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

package segcore

/*
#cgo pkg-config: milvus_core
#include "segcore/plan_c.h"
#include "segcore/search_result_export_c.h"
*/
import "C"

import (
	"context"
	"slices"
	"unsafe"

	"github.com/milvus-io/milvus/internal/util/reduce"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/conc"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

func (plan *SearchPlan) ConfigureGroupByIteration(segmentCount int, prefetch bool) bool {
	return bool(C.ConfigureGroupByIteration(plan.cSearchPlan, C.int64_t(segmentCount), C.bool(prefetch)))
}

// A child owns one native segment cursor for the duration of a QN reduce. Recv
// appends to the retained result so Arrow export sees all accepted candidates.
type groupByPageStream struct {
	plan   *SearchPlan
	result *SearchResult
	quotas []int64
	pool   *conc.Pool[any]
	guard  *CancellationGuard
	cancel context.CancelFunc
}

func (s *groupByPageStream) Recv() (*SearchResult, error) {
	_, err := s.pool.Submit(s.readPage).Await()
	return s.result, err
}

func (s *groupByPageStream) readPage() (any, error) {
	status := C.ReadGroupByPage(s.plan.cSearchPlan, s.result.cSearchResult,
		C.int64_t(len(s.quotas)), (*C.int64_t)(unsafe.Pointer(&s.quotas[0])), s.guard.Source())
	return nil, ConsumeCStatusIntoError(&status)
}

func (s *groupByPageStream) Close() error {
	s.cancel()
	return nil
}

func (s *groupByPageStream) Interrupt() (*SearchResult, error) {
	return nil, merr.ErrServiceUnimplemented
}

// PullGroupByWindow retains native iterators for a positive target. A zero
// target fills the worker-local window and releases completed cursor state.
func PullGroupByWindow(ctx context.Context, plan *SearchPlan, results []*SearchResult, nq int64, pool *conc.Pool[any], target int64, end *viewpb.GroupByPageEnd) error {
	if len(results) == 0 || nq == 0 {
		return nil
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	guard := NewCancellationGuard(ctx)
	defer guard.Close()
	quotas := make([]int64, int64(len(results))*nq)
	handles := make([]C.CSearchResult, len(results))
	streams := make([]*groupByPageStream, len(results))
	for i, r := range results {
		handles[i] = r.cSearchResult
		start := int64(i) * nq
		streams[i] = &groupByPageStream{
			plan: plan, result: r, quotas: quotas[start : start+nq], pool: pool,
			guard: guard, cancel: cancel,
		}
	}
	receiver := reduce.NewChildStreams[*SearchResult](streams)
	defer receiver.Close()
	pull := func() error {
		return receiver.ReceiveUntilReady(
			func(i int) bool {
				return !slices.ContainsFunc(streams[i].quotas, func(k int64) bool { return k > 0 })
			},
			func(i int, _ *SearchResult) error {
				clear(streams[i].quotas)
				return nil
			},
		)
	}
	var scores *C.float
	var expandable *C.uint8_t
	var available []byte
	if end != nil {
		end.NextScores = make([]float32, nq)
		end.HasMore = make([]bool, nq)
		available = make([]byte, nq)
		scores = (*C.float)(unsafe.Pointer(&end.NextScores[0]))
		expandable = (*C.uint8_t)(unsafe.Pointer(&available[0]))
	}
	for initial := true; ; initial = false {
		if err := ctx.Err(); err != nil {
			return err
		}
		var more C.bool
		status := C.RequestGroupByWindow(plan.cSearchPlan, &handles[0], C.int64_t(len(results)), C.int64_t(nq), C.bool(initial),
			(*C.int64_t)(unsafe.Pointer(&quotas[0])), &more, C.int64_t(target), scores, expandable, guard.Source())
		if err := ConsumeCStatusIntoError(&status); err != nil {
			return err
		}
		if !bool(more) {
			for i, v := range available {
				end.HasMore[i] = v != 0 && target < plan.GetTopK()
			}
			return nil
		}
		err := pull()
		if err != nil {
			return err
		}
	}
}
