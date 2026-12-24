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
	"slices"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/util/queryutil"
	"github.com/milvus-io/milvus/internal/util/reduce"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// An integerGroupCursor borrows the columns of one child window. The window
// is immutable until the next quota, so there is no need to buffer a unit per hit.
type integerGroupCursor struct {
	chunks          []*internalpb.SearchResults
	source          *internalpb.SearchResults
	ids             []int64
	scores          []float32
	ints            []int32
	longs           []int64
	row, query, end int
}

// advance skips empty queries and accounting-only headers. Consume metadata
// at the same time as the ordered stream, before its first output chunk.
func (c *integerGroupCursor) advance(s *OrderedReduceStream) {
	for c.row == c.end {
		if c.row < len(c.scores) {
			c.query++
			c.end += int(c.source.ResultData.Topks[c.query])
			continue
		}
		if len(c.chunks) == 0 {
			c.source = nil
			return
		}
		c.source, c.chunks = c.chunks[0], c.chunks[1:]
		data := c.source.ResultData
		s.isTopKReduce = s.isTopKReduce || c.source.IsTopkReduce
		s.isRecallEval = s.isRecallEval || c.source.IsRecallEvaluation
		s.acceptMetadata(c.source, data)
		if len(data.Scores) == 0 {
			continue
		}
		c.row, c.query, c.end = 0, 0, int(data.Topks[0])
		c.ids, c.scores = data.Ids.GetIntId().Data, data.Scores
		field := reduce.FindGroupByFieldData(data, s.groupByFieldIDs[0], true).GetScalars()
		c.ints, c.longs = field.GetIntData().GetData(), field.GetLongData().GetData()
	}
}

// Check the entire window before consuming metadata or emitting rows. On
// unsupported layouts or invalid input the ordinary reducer handles every
// chunk, including its usual validation and error reporting.
func (s *OrderedReduceStream) integerPageLayout(pages []*reduce.GroupPage) (rows int64, rowBytes int) {
	if len(s.groupByFieldIDs) != 1 || s.groupOffset >= s.limit {
		return 0, 0
	}
	var field *schemapb.FieldData
	for _, p := range pages {
		lastQuery := 0
		for _, chunk := range p.Chunks {
			if chunk.GetResultData() == nil || !merr.Ok(chunk.GetStatus()) ||
				(chunk.MetricType != "" && chunk.MetricType != s.metricType) {
				return 0, 0
			}
			data, err := reduce.DecodeSearchChunk(chunk, s.nq, s.topK)
			if err != nil || data != chunk.ResultData {
				return 0, 0
			}
			// The cursor only moves forward. Leave out-of-order frames to
			// produceNextUnit so it can report the protocol error.
			for q, count := range data.Topks {
				if count == 0 {
					continue
				}
				if q < lastQuery {
					return 0, 0
				}
				lastQuery = q
			}
			n := len(data.Scores)
			if n == 0 {
				continue
			}
			if data.Ids.GetIntId() == nil || len(data.FieldsData) != 0 || data.ElementIndices != nil {
				return 0, 0
			}
			f := reduce.FindGroupByFieldData(data, s.groupByFieldIDs[0], true)
			if f == nil || (field != nil && f.Type != field.Type) {
				return 0, 0
			}
			if valid := typeutil.GetFieldDataValidData(f); len(valid) != 0 && (len(valid) != n || slices.Contains(valid, false)) {
				return 0, 0
			}
			switch f.Type {
			case schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32:
				if len(f.GetScalars().GetIntData().GetData()) != n {
					return 0, 0
				}
			case schemapb.DataType_Int64:
				if len(f.GetScalars().GetLongData().GetData()) != n {
					return 0, 0
				}
			default:
				return 0, 0
			}
			field = f
			rows += int64(n)
		}
	}
	if field == nil {
		return 0, 0
	}
	// All rows have one int64 PK, one float32 score and one fixed-width key.
	size := queryutil.NewOrderedRowSizeCalculator(nil, nil, []*schemapb.FieldData{field})
	return rows, 12 + int(size.RowSize(0))
}

// Build directly into the response columns. Keep the wire K even for an
// intermediate shard quota.
func (s *OrderedReduceStream) newIntegerChunk(source *internalpb.SearchResults, capacity int) *internalpb.SearchResults {
	src := source.ResultData
	group := typeutil.PrepareFieldData(reduce.FindGroupByFieldData(src, s.groupByFieldIDs[0], true), int64(capacity), -1)
	group.FieldId = s.groupByFieldIDs[0]
	group.IsDynamic = false
	ids := &schemapb.LongArray{Data: make([]int64, 0, capacity)}
	data := &schemapb.SearchResultData{
		NumQueries:         s.nq,
		TopK:               s.topK,
		Topks:              make([]int64, s.nq),
		Ids:                &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: ids}},
		Scores:             make([]float32, 0, capacity),
		GroupByFieldValues: []*schemapb.FieldData{group},
		PrimaryFieldName:   src.PrimaryFieldName,
		OutputFields:       slices.Clone(src.OutputFields),
	}
	chunk := reduce.GroupCandidateChunk(data)
	chunk.Base, chunk.ReqID = source.GetBase(), source.ReqID
	chunk.Status, chunk.MetricType = merr.Success(), s.metricType
	return chunk
}

// Keep output in columns throughout the merge. The writer never shares its
// storage with a retained worker block or a previously returned result.
type integerPageWriter struct {
	stream     *OrderedReduceStream
	capacity   int
	page       reduce.GroupPage
	chunk      *internalpb.SearchResults
	ids, longs *schemapb.LongArray
	ints       *schemapb.IntArray
}

func (w *integerPageWriter) append(c *integerGroupCursor, key int64) {
	if w.chunk == nil {
		w.chunk = w.stream.newIntegerChunk(c.source, w.capacity)
		w.ids = w.chunk.ResultData.Ids.GetIntId()
		col := w.chunk.ResultData.GroupByFieldValues[0].GetScalars()
		w.ints, w.longs = col.GetIntData(), col.GetLongData()
	}
	w.ids.Data = append(w.ids.Data, c.ids[c.row])
	data := w.chunk.ResultData
	data.Scores = append(data.Scores, c.scores[c.row])
	data.Topks[c.query]++
	if w.ints != nil {
		w.ints.Data = append(w.ints.Data, int32(key))
	} else {
		w.longs.Data = append(w.longs.Data, key)
	}
	if len(w.ids.Data) == w.capacity {
		w.flush()
	}
}

func (w *integerPageWriter) flush() {
	if w.chunk == nil {
		return
	}
	w.chunk.IsTopkReduce = w.stream.isTopKReduce
	w.chunk.IsRecallEvaluation = w.stream.isRecallEval
	w.stream.attachMetadata(w.chunk)
	w.page.Chunks = append(w.page.Chunks, w.chunk)
	w.chunk = nil
}

func bestIntegerCursor(cursors []integerGroupCursor, q int) *integerGroupCursor {
	var best *integerGroupCursor
	for i := range cursors {
		c := &cursors[i]
		if c.source == nil || c.query != q {
			continue
		}
		if best == nil || c.scores[c.row] > best.scores[best.row] ||
			(c.scores[c.row] == best.scores[best.row] && c.ids[c.row] < best.ids[best.row]) {
			best = c
		}
	}
	return best
}

// integerGroupPage merges complete, decoded windows. No network reads take
// place here. The pager still owns all quota and score-based refill decisions.
func (s *OrderedReduceStream) integerGroupPage(pages []*reduce.GroupPage) (*reduce.GroupPage, error) {
	rows, rowBytes := s.integerPageLayout(pages)
	if rows == 0 {
		return nil, nil
	}
	// Match Recv's soft byte limit, including a single oversized hit.
	capacity := min(1+(s.chunkBytes-1)/rowBytes, int(rows))
	w := integerPageWriter{stream: s, capacity: capacity}
	cursors := make([]integerGroupCursor, len(pages))
	for i, p := range pages {
		cursors[i].chunks = p.Chunks
		cursors[i].advance(s)
	}
	counts := make(map[int64]int64, min(rows, s.limit))
	hitLimit := (s.limit - s.groupOffset) * s.groupSize
	var pks map[int64]struct{}
	if s.seenPKs != nil {
		pks = make(map[int64]struct{}, min(rows, hitLimit))
	}
	for q := 0; q < int(s.nq); q++ {
		clear(counts)
		clear(pks)
		var emitted int64
		for emitted < hitLimit {
			best := bestIntegerCursor(cursors, q)
			if best == nil {
				break
			}
			pk := best.ids[best.row]
			var key int64
			if best.ints != nil {
				key = int64(best.ints[best.row])
			} else {
				key = best.longs[best.row]
			}
			count, known := counts[key]
			_, duplicate := pks[pk]
			newGroup := !known && int64(len(counts)) < s.limit
			if !duplicate && (newGroup || known && count < s.groupSize) {
				if newGroup && int64(len(counts)) < s.groupOffset {
					// Treat skipped groups as full so later members stay skipped.
					counts[key] = s.groupSize
				} else {
					counts[key] = count + 1
					// Only an accepted row reserves its PK at the shard.
					if pks != nil {
						pks[pk] = struct{}{}
					}
					w.append(best, key)
					emitted++
				}
			}
			if emitted == hitLimit {
				break
			}
			best.row++
			best.advance(s)
		}
		// Skip surplus hits of a full query. No need to visit the tail of the
		// last query because the complete window was validated up front.
		if q+1 < int(s.nq) {
			for i := range cursors {
				c := &cursors[i]
				for c.source != nil && c.query == q {
					c.row = c.end
					c.advance(s)
				}
			}
		}
	}
	w.flush()
	if len(w.page.Chunks) == 0 {
		// The offset can remove the whole window. Preserve its accounting.
		chunk, err := s.createOutputChunk(&orderedOutputBuffer{})
		if err != nil {
			return nil, err
		}
		s.attachMetadata(chunk)
		w.page.Chunks = append(w.page.Chunks, chunk)
	}
	return &w.page, nil
}
