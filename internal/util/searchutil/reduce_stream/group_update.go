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
	"context"
	"slices"

	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/util/reduce"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// GroupUpdateEncoder belongs to exactly one worker RPC. Keep one acknowledged
// window as a dictionary. Indices are never shared across attempts or workers.
type GroupUpdateEncoder struct {
	previous []*internalpb.SearchResults
}

type candidateAddress struct{ block, row int }
type candidateIdentity struct {
	query   int
	integer int64
	text    string
	element int64
}

func candidateID(data *schemapb.SearchResultData, q, row int) candidateIdentity {
	id := candidateIdentity{query: q}
	if ids := data.Ids.GetIntId(); ids != nil {
		id.integer = ids.Data[row]
	} else {
		id.text = data.Ids.GetStrId().Data[row]
	}
	if elements := data.ElementIndices; elements != nil {
		id.element = elements.Data[row]
	}
	return id
}

// Index only the part that failed ordered prefix comparison. Growing FLAT
// windows frequently retain the entire prefix and need no per-PK hash table.
func (s *GroupUpdateEncoder) index(q int, blocks []int) map[candidateIdentity]candidateAddress {
	if len(blocks) == 0 {
		return nil
	}
	n := 0
	for _, b := range blocks {
		n += len(s.previous[b].ResultData.Scores)
	}
	index := make(map[candidateIdentity]candidateAddress, n)
	for _, b := range blocks {
		d := s.previous[b].ResultData
		for i := range d.Scores {
			index[candidateID(d, q, i)] = candidateAddress{b, i}
		}
	}
	return index
}

// The metadata of a growing window replaces earlier measurements. Copy only
// its envelope; cloning the payload here copies all output vectors as well.
func groupUpdateHeader(result *internalpb.SearchResults, data *schemapb.SearchResultData) *internalpb.SearchResults {
	header := &internalpb.SearchResults{}
	dst := header.ProtoReflect()
	result.ProtoReflect().Range(func(f protoreflect.FieldDescriptor, v protoreflect.Value) bool {
		switch f.Name() {
		case "sliced_blob", "sliced_num_count", "sliced_offset", "result_data":
		default:
			dst.Set(f, v)
		}
		return true
	})
	if len(data.Scores) == 0 {
		header.ResultData = data
		return header
	}
	// The ordinary reducer uses its first chunk as the schema for an empty
	// final result (for example when the global group offset skips all hits).
	empty := &schemapb.SearchResultData{
		NumQueries: data.NumQueries, TopK: data.TopK, Topks: make([]int64, len(data.Topks)),
		OutputFields: data.OutputFields, PrimaryFieldName: data.PrimaryFieldName, AllSearchCount: data.AllSearchCount,
		FieldsData: typeutil.PrepareResultFieldData(data.FieldsData, 0),
	}
	if data.Ids.GetIntId() != nil {
		empty.Ids = &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{}}}
	} else if data.Ids.GetStrId() != nil {
		empty.Ids = &schemapb.IDs{IdField: &schemapb.IDs_StrId{StrId: &schemapb.StringArray{}}}
	}
	if data.ElementIndices != nil {
		empty.ElementIndices = &schemapb.LongArray{}
	}
	header.ResultData = empty
	return header
}

type groupUpdatePage struct {
	previous     []*internalpb.SearchResults
	next         []*internalpb.SearchResults
	frame        *viewpb.GroupByUpdate
	bytes, limit int
	send         func(*viewpb.GroupByUpdate) error
}

// Each length-delimited field in the update frame has a one-byte tag.
func groupDelimitedSize(payload int) int {
	return 1 + protowire.SizeBytes(payload)
}

func groupLiteralFits(rows *schemapb.SearchResultData, limit int) bool {
	if rows == nil {
		return false
	}
	editSize := groupDelimitedSize(proto.Size(reduce.GroupCandidateChunk(rows)))
	return groupDelimitedSize(editSize) <= limit
}

func (p *groupUpdatePage) add(block *internalpb.SearchResults, ref *viewpb.GroupByBlockRange) error {
	edit := &viewpb.GroupByBlock{Value: &viewpb.GroupByBlock_Rows{Rows: block}}
	if ref != nil {
		edit.Value = &viewpb.GroupByBlock_Retained{Retained: ref}
	}
	// Account for the repeated-field tag and length prefix too.
	size := groupDelimitedSize(proto.Size(edit))
	if len(p.frame.Blocks) > 0 && p.bytes+size > p.limit {
		if err := p.send(p.frame); err != nil {
			return err
		}
		p.frame = &viewpb.GroupByUpdate{}
		p.bytes = 0
	}
	p.frame.Blocks = append(p.frame.Blocks, edit)
	p.bytes += size
	p.next = append(p.next, block)
	return nil
}

// Matched primary keys only propose reuse. Verify all columns, including the
// score, output fields, nullable group keys and element index, before emitting
// a reference. Bisect a changed run to isolate replaced rows.
func (p *groupUpdatePage) matched(block *internalpb.SearchResults, q int, from candidateAddress) error {
	rows := block.ResultData
	old := p.previous[from.block].ResultData
	count := len(rows.Scores)
	prior := old
	if from.row != 0 || count != len(old.Scores) {
		prior = reduce.NewGroupRowRanges(old).Rows(q, from.row, from.row+count)
	}
	if prior != nil && proto.Equal(rows, prior) {
		return p.add(block, &viewpb.GroupByBlockRange{PreviousBlock: uint32(from.block), First: uint32(from.row), Count: uint32(count)})
	}
	// Limit edit fragmentation when many retained PKs change at once.
	// At most a small literal run is resent around a changed payload.
	if prior != nil && count > 8 {
		half := count / 2
		ranges := reduce.NewGroupRowRanges(rows)
		left := ranges.Rows(q, 0, half)
		right := ranges.Rows(q, half, count)
		if left != nil && right != nil {
			if err := p.matched(reduce.GroupCandidateChunk(left), q, from); err != nil {
				return err
			}
			from.row += half
			return p.matched(reduce.GroupCandidateChunk(right), q, from)
		}
	}
	return p.add(block, nil)
}

// Send emits ordered changes for a single granted quota. A synchronous send
// callback implements the credit gate; after one send the encoder prepares at
// most one more frame before it must wait for the reader.
func (s *GroupUpdateEncoder) Send(ctx context.Context, result *internalpb.SearchResults, quota int64, end *viewpb.GroupByPageEnd, chunkBytes int, send func(*viewpb.GroupByUpdate) error) error {
	if result.GetNumQueries() <= 0 || result.GetTopK() <= 0 || chunkBytes <= 0 || int64(len(end.GetHasMore())) != result.GetNumQueries() || len(end.GetNextScores()) != len(end.GetHasMore()) {
		return merr.WrapErrServiceInternalMsg("invalid group update window")
	}
	if err := merr.Error(result.GetStatus()); err != nil {
		return err
	}
	data, err := decodeChunk(result, result.NumQueries, result.TopK)
	if err != nil {
		return err
	}
	hitCount, err := searchChunkRowCount(data)
	if err != nil {
		return err
	}
	if data.ElementIndices != nil && len(data.ElementIndices.Data) != len(data.Scores) {
		return merr.WrapErrServiceInternalMsg("unaligned group update element indices")
	}
	if quota < result.TopK {
		reduce.MarkGroupPageBoundary(end, []*internalpb.SearchResults{{ResultData: data}}, quota)
	}
	page := groupUpdatePage{previous: s.previous, frame: &viewpb.GroupByUpdate{}, limit: chunkBytes, send: send}
	if err := page.add(groupUpdateHeader(result, data), nil); err != nil {
		return err
	}
	prior := make([][]int, len(data.Topks))
	for i, block := range s.previous {
		if len(block.ResultData.Scores) > 0 {
			q := slices.IndexFunc(block.ResultData.Topks, func(n int64) bool { return n > 0 })
			prior[q] = append(prior[q], i)
		}
	}
	ranges := reduce.NewGroupRowRanges(data)
	var buffer orderedChildBuffer
	bufferRows := func() {
		if buffer.units == nil {
			buffer.bufferRows(result, data, hitCount)
		}
	}
	var copier map[*schemapb.SearchResultData]*typeutil.FieldDataIdxComputer
	start := 0
	for q, count := range data.Topks {
		stop := start + int(count)
		blocks := prior[q]
		for len(blocks) > 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
			b := blocks[0]
			old := s.previous[b].ResultData
			next := start + len(old.Scores)
			if next > stop {
				break
			}
			rows := ranges.Rows(q, start, next)
			if rows == nil || !proto.Equal(rows, old) {
				break
			}
			ref := &viewpb.GroupByBlockRange{PreviousBlock: uint32(b), Count: uint32(next - start)}
			if err := page.add(reduce.GroupCandidateChunk(rows), ref); err != nil {
				return err
			}
			start = next
			blocks = blocks[1:]
		}
		index := s.index(q, blocks)
		write := func(first, last int, addr candidateAddress, keep bool) error {
			rows := ranges.Rows(q, first, last)
			var block *internalpb.SearchResults
			if rows != nil {
				block = reduce.GroupCandidateChunk(rows)
			} else {
				bufferRows()
				if copier == nil {
					copier = make(map[*schemapb.SearchResultData]*typeutil.FieldDataIdxComputer)
				}
				var err error
				block, err = buildSearchChunk(buffer.units[first:last], result.NumQueries, result.TopK, result.MetricType, result.IsTopkReduce, result.IsRecallEvaluation, copier)
				if err != nil {
					return err
				}
				block = reduce.GroupCandidateChunk(block.ResultData)
			}
			if keep {
				return page.matched(block, q, addr)
			}
			return page.add(block, nil)
		}
		for start < stop {
			if err := ctx.Err(); err != nil {
				return err
			}
			last := min(stop, start+4096)
			rows := ranges.Rows(q, start, last)
			// A size check on an entire columnar block usually avoids sizing
			// or allocating a reducer unit for every row in the window.
			if groupLiteralFits(rows, chunkBytes) {
				if len(index) == 0 {
					if err := page.add(reduce.GroupCandidateChunk(rows), nil); err != nil {
						return err
					}
					start = last
					continue
				}
			} else {
				bufferRows()
				bytes := 0
				for i := start; i < last; i++ {
					size, err := buffer.reducibleByteSize(buffer.units[i])
					if err != nil {
						return err
					}
					if i > start && bytes+size > chunkBytes {
						last = i
						break
					}
					bytes += size
				}
			}
			if err := writeGroupChanges(data, q, start, last, index, write); err != nil {
				return err
			}
			start = last
		}
	}
	page.frame.End = end
	if err := send(page.frame); err != nil {
		return err
	}
	s.previous = page.next
	return nil
}

// Isolated matches in a heavily reordered block cost more to describe than
// to send. Preserve small windows and otherwise combine short runs as literals.
func writeGroupChanges(data *schemapb.SearchResultData, q, first, last int, index map[candidateIdentity]candidateAddress, write func(int, int, candidateAddress, bool) error) error {
	literal := first
	if len(index) > 0 {
		for i := first; i < last; {
			address, exists := index[candidateID(data, q, i)]
			if !exists {
				i++
				continue
			}
			stop := i + 1
			for stop < last {
				at, ok := index[candidateID(data, q, stop)]
				if !ok || at.block != address.block || at.row != address.row+stop-i {
					break
				}
				stop++
			}
			if stop-i >= 8 || last-first < 8 {
				if literal < i {
					if err := write(literal, i, candidateAddress{}, false); err != nil {
						return err
					}
				}
				if err := write(i, stop, address, true); err != nil {
					return err
				}
				literal = stop
			}
			i = stop
		}
	}
	if literal < last {
		return write(literal, last, candidateAddress{}, false)
	}
	return nil
}
