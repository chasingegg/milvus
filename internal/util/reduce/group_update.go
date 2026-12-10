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
	"slices"

	"google.golang.org/protobuf/reflect/protoreflect"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// GroupRowRanges slices one immutable query-major window. Build nullable
// position maps once; constructing one per emitted range can be quadratic.
type GroupRowRanges struct {
	data     *schemapb.SearchResultData
	fields   *typeutil.FieldDataIdxComputer
	groups   []*schemapb.FieldData
	nullable []func(int) any
}

func NewGroupRowRanges(data *schemapb.SearchResultData) *GroupRowRanges {
	groups := data.GroupByFieldValues
	if data.GroupByFieldValue != nil {
		groups = append(slices.Clip(groups), data.GroupByFieldValue)
	}
	return &GroupRowRanges{data: data, groups: groups}
}

// Rows returns a range in one query. Dense columns share their backing storage.
func (r *GroupRowRanges) Rows(query, first, last int) *schemapb.SearchResultData {
	data := r.data
	if first < 0 || first >= last || last > len(data.GetScores()) || last > typeutil.GetSizeOfIDs(data.GetIds()) || query < 0 || query >= len(data.GetTopks()) {
		return nil
	}
	rows := &schemapb.SearchResultData{
		NumQueries: data.NumQueries, TopK: data.TopK, Topks: make([]int64, len(data.Topks)), Scores: data.Scores[first:last:last],
		OutputFields: data.OutputFields, PrimaryFieldName: data.PrimaryFieldName,
	}
	rows.Topks[query] = int64(last - first)
	if ids := data.Ids.GetIntId(); ids != nil {
		rows.Ids = &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: ids.Data[first:last:last]}}}
	} else if ids := data.Ids.GetStrId(); ids != nil {
		rows.Ids = &schemapb.IDs{IdField: &schemapb.IDs_StrId{StrId: &schemapb.StringArray{Data: ids.Data[first:last:last]}}}
	} else {
		return nil
	}
	if elements := data.ElementIndices; elements != nil {
		if last > len(elements.Data) {
			return nil
		}
		rows.ElementIndices = &schemapb.LongArray{Data: elements.Data[first:last:last]}
	}
	if len(data.FieldsData) > 0 {
		if r.fields == nil {
			r.fields = typeutil.NewFieldDataIdxComputer(data.FieldsData)
		}
		starts := slices.Clone(r.fields.Compute(int64(first)))
		var ok bool
		rows.FieldsData, ok = typeutil.CreateFieldDataRangeView(data.FieldsData, int64(first), int64(last), starts, r.fields.Compute(int64(last)))
		if !ok {
			return nil
		}
	}
	groups := r.groups
	if len(groups) > 0 {
		views := make([]*schemapb.FieldData, len(groups))
		for i, group := range groups {
			if len(group.GetValidData()) == 0 {
				view, ok := typeutil.CreateFieldDataRangeView(groups[i:i+1], int64(first), int64(last), nil, nil)
				if !ok {
					return nil
				}
				views[i] = view[0]
				continue
			}
			// Group columns may pack only valid values. GetDataIterator maps
			// logical row positions to their compact scalar slots.
			if r.nullable == nil {
				r.nullable = make([]func(int) any, len(groups))
			}
			if r.nullable[i] == nil {
				r.nullable[i] = typeutil.GetDataIterator(group)
			}
			iter := r.nullable[i]
			builder, err := typeutil.NewFieldDataBuilder(group.GetType(), true, last-first)
			if err != nil {
				return nil
			}
			for row := first; row < last; row++ {
				builder.Add(iter(row))
			}
			view := builder.Build()
			view.FieldId, view.FieldName = group.FieldId, group.FieldName
			views[i] = view
		}
		rows.GroupByFieldValues = views[:len(data.GroupByFieldValues)]
		if data.GroupByFieldValue != nil {
			rows.GroupByFieldValue = views[len(views)-1]
		}
	}
	return rows
}

// GroupCandidateChunk attaches the routing fields shared by row blocks.
func GroupCandidateChunk(data *schemapb.SearchResultData) *internalpb.SearchResults {
	return &internalpb.SearchResults{NumQueries: data.NumQueries, TopK: data.TopK, ResultData: data}
}

func retainedGroupBlock(previous []*internalpb.SearchResults, ref *viewpb.GroupByBlockRange) (*internalpb.SearchResults, error) {
	if ref == nil || uint64(ref.PreviousBlock) >= uint64(len(previous)) || ref.Count == 0 {
		return nil, merr.WrapErrServiceInternalMsg("invalid group update block reference")
	}
	src := previous[ref.PreviousBlock]
	data := src.GetResultData()
	if uint64(ref.First)+uint64(ref.Count) > uint64(len(data.GetScores())) {
		return nil, merr.WrapErrServiceInternalMsg("group update row range exceeds previous block")
	}
	if ref.First == 0 && int(ref.Count) == len(data.Scores) {
		return src, nil
	}
	q := slices.IndexFunc(data.GetTopks(), func(n int64) bool { return n > 0 })
	if q < 0 || data.Topks[q] != int64(len(data.Scores)) {
		return nil, merr.WrapErrServiceInternalMsg("invalid query in retained group block")
	}
	rows := NewGroupRowRanges(data).Rows(q, int(ref.First), int(ref.First)+int(ref.Count))
	if rows == nil {
		return nil, merr.WrapErrServiceInternalMsg("unsupported retained group row range")
	}
	return GroupCandidateChunk(rows), nil
}

// The grouped reducer normalizes the two group-column fields in place. Give it
// private message headers while keeping row arrays and output columns shared.
// The next update may reference the original blocks in a different order.
func groupPageReadView(blocks []*internalpb.SearchResults) []*internalpb.SearchResults {
	shallow := func(dst, src protoreflect.Message) {
		src.Range(func(field protoreflect.FieldDescriptor, value protoreflect.Value) bool {
			dst.Set(field, value)
			return true
		})
		dst.SetUnknown(src.GetUnknown())
	}
	views := slices.Clone(blocks)
	for i, block := range blocks {
		if len(block.ResultData.Scores) == 0 {
			continue
		}
		rows := &schemapb.SearchResultData{}
		shallow(rows.ProtoReflect(), block.ResultData.ProtoReflect())
		view := &internalpb.SearchResults{}
		shallow(view.ProtoReflect(), block.ProtoReflect())
		view.ResultData = rows
		views[i] = view
	}
	return views
}

func applyGroupBlocks(page *GroupPage, previous []*internalpb.SearchResults, frame *viewpb.GroupByUpdate) error {
	for _, block := range frame.Blocks {
		switch value := block.GetValue().(type) {
		case *viewpb.GroupByBlock_Rows:
			if value.Rows.GetResultData() == nil {
				return merr.WrapErrServiceInternalMsg("empty group update rows")
			}
			page.Chunks = append(page.Chunks, value.Rows)
		case *viewpb.GroupByBlock_Retained:
			retained, err := retainedGroupBlock(previous, value.Retained)
			if err != nil {
				return err
			}
			page.Chunks = append(page.Chunks, retained)
		default:
			return merr.WrapErrServiceInternalMsg("missing group update block")
		}
	}
	return nil
}
