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

package viewquery

import (
	"context"
	"encoding/binary"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strconv"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	mock_segcore "github.com/milvus-io/milvus/internal/mocks/util/mock_segcore"
	"github.com/milvus-io/milvus/internal/querynodev2/segments"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/util/initcore"
	"github.com/milvus-io/milvus/internal/views/execution/executiontest"
	"github.com/milvus-io/milvus/internal/views/optimizer"
	sq "github.com/milvus-io/milvus/internal/views/sqscheduler"
	"github.com/milvus-io/milvus/pkg/v3/metrics"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func loadBenchmarkSegments(t *testing.T, workerID int, lengths []int, schema *schemapb.CollectionSchema, fill func(int, *storage.InsertData)) *executiontest.Segments {
	t.Helper()
	numSegments := len(lengths)

	paramtable.Init()
	paramtable.Get().Save(paramtable.Get().LocalStorageCfg.Path.Key, t.TempDir())

	localDataRootPath := filepath.Join(paramtable.Get().LocalStorageCfg.Path.GetValue(), typeutil.QueryNodeRole)
	initcore.InitLocalChunkManager(localDataRootPath)
	if err := initcore.InitMmapManager(paramtable.Get(), 1); err != nil {
		t.Fatal(err)
	}
	if err := initcore.InitTieredStorage(paramtable.Get()); err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	rootPath := fmt.Sprintf("%s-%s-%d", t.Name(), filepath.Base(distDir), workerID)
	chunkManagerFactory := storage.NewTestChunkManagerFactory(paramtable.Get(), rootPath)
	chunkManager, err := chunkManagerFactory.NewPersistentStorageChunkManager(ctx)
	require.NoError(t, err)
	initcore.InitRemoteChunkManager(paramtable.Get())

	collectionID := executiontest.CollectionID
	partitionID := executiontest.PartitionID

	indexMeta := mock_segcore.GenTestIndexMeta(collectionID, schema)
	// Keep this comparison on the raw backend even if another initializer
	// enables sealed interim indexes. No vector index is loaded by this fixture.
	for _, field := range indexMeta.GetIndexMetas() {
		for _, param := range field.GetIndexParams() {
			if param.Key == "index_type" {
				param.Value = "FLAT"
			}
		}
	}

	manager := segments.NewManager()
	manager.Collection.PutOrRef(collectionID, schema, indexMeta, &querypb.LoadMetaInfo{
		LoadType:     querypb.LoadType_LoadCollection,
		CollectionID: collectionID,
		PartitionIDs: []int64{partitionID},
	})
	collection := manager.Collection.Get(collectionID)

	ts := &executiontest.Segments{Manager: manager, Collection: collection, SegmentIDs: make([]int64, numSegments)}
	t.Cleanup(func() {
		for _, seg := range ts.Segments {
			seg.Release(context.Background())
		}
		manager.Collection.Unref(collectionID, 1)
		chunkManager.RemoveWithPrefix(context.Background(), rootPath)
	})

	for i := 0; i < numSegments; i++ {
		msgLength := lengths[i]
		segmentID := int64(2*workerID + i + 1)
		ts.SegmentIDs[i] = segmentID

		seg, err := segments.NewSegment(ctx, collection, manager.Segment,
			segments.SegmentTypeSealed, 0,
			&querypb.SegmentLoadInfo{
				SegmentID:     segmentID,
				CollectionID:  collectionID,
				PartitionID:   partitionID,
				NumOfRows:     int64(msgLength),
				InsertChannel: fmt.Sprintf("by-dev-rootcoord-dml_%d_%dv%d", workerID%2, collectionID, workerID%2),
				Level:         datapb.SegmentLevel_Legacy,
			})
		if err != nil {
			t.Fatal(err)
		}

		// Generate + save via the explicit helper so tests that need to
		// verify per-row data (e.g., nullable vector output) can inspect
		// ts.insertData[i] as ground truth.
		scalarSchema := proto.Clone(schema).(*schemapb.CollectionSchema)
		scalarSchema.Fields = nil
		for _, field := range schema.Fields {
			if field.FieldID != 107 {
				scalarSchema.Fields = append(scalarSchema.Fields, field)
			}
		}
		insertData, err := mock_segcore.GenInsertData(msgLength, scalarSchema)
		if err != nil {
			t.Fatal(err)
		}
		fill(i, insertData)
		binlogs, _, err := mock_segcore.SaveBinLogWithData(ctx,
			collectionID, partitionID, segmentID, insertData, schema, chunkManager)
		if err != nil {
			t.Fatal(err)
		}

		// Transition segment state from OnlyMeta → DataLoaded so subsequent
		// operations see it as "loaded". LoadFieldData itself does not drive
		// this transition; production code goes through Loader.loadSegment,
		// which wraps the loads in StartLoadData() / guard.Done().
		guard, err := seg.(*segments.LocalSegment).StartLoadData()
		if err != nil {
			t.Fatal(err)
		}
		for _, binlog := range binlogs {
			if err := seg.(*segments.LocalSegment).LoadFieldData(ctx, binlog.FieldID, int64(msgLength), binlog); err != nil {
				t.Fatal(err)
			}
		}
		guard.Done(nil)

		manager.Segment.Put(ctx, segments.SegmentTypeSealed, seg)
		ts.Segments = append(ts.Segments, seg)
	}

	return ts
}

// Explicitly opt in: the benchmark uses existing real embeddings and external
// test storage. It is never part of the normal regression workload.

var distDir = os.Getenv("GROUP_BENCH_DIR")

func TestRealGroupWorker(t *testing.T) {
	if os.Getenv("WORKER_ID") == "" {
		t.Skip()
	}
	i, err := strconv.Atoi(os.Getenv("WORKER_ID"))
	require.NoError(t, err)
	source := distDir
	f, err := os.Open(os.Getenv("GROUP_BENCH_TRAIN"))
	require.NoError(t, err)
	defer f.Close()
	corpus, err := syscall.Mmap(int(f.Fd()), 0, 8+500000*768*4, syscall.PROT_READ, syscall.MAP_SHARED)
	require.NoError(t, err)
	defer syscall.Munmap(corpus)
	vectors := unsafe.Slice((*float32)(unsafe.Pointer(&corpus[8])), 500000*768)
	b, err := os.ReadFile(filepath.Join(source, fmt.Sprintf("hot_two_%d.ids", i)))
	require.NoError(t, err)
	ids := make([]int64, len(b)/8)
	for j := range ids {
		ids[j] = int64(binary.LittleEndian.Uint64(b[j*8:]))
	}
	mappings := [][]int64{ids[:len(ids)/2], ids[len(ids)/2:]}
	lengths := []int{len(mappings[0]), len(mappings[1])}
	schema := mock_segcore.GenTestCollectionSchema("expanded-real", schemapb.DataType_Int64, false)
	fields := make([]*schemapb.FieldSchema, 0)
	for _, field := range schema.Fields {
		if field.FieldID < 100 || field.FieldID == 109 || field.FieldID == 103 || field.FieldID == 107 {
			fields = append(fields, field)
			if field.FieldID == 107 {
				field.TypeParams = []*commonpb.KeyValuePair{{Key: "dim", Value: "768"}}
				field.IndexParams = []*commonpb.KeyValuePair{{Key: "metric_type", Value: "L2"}}
			}
		}
	}
	schema.Fields = fields
	ts := loadBenchmarkSegments(t, i, lengths, schema, func(s int, data *storage.InsertData) {
		ids := mappings[s]
		pks := data.Data[109].(*storage.Int64FieldData)
		groups := data.Data[103].(*storage.Int32FieldData)
		values := make([]float32, len(ids)*768)
		for r, id := range ids {
			pks.Data[r] = id
			groups.Data[r] = int32(id / 4)
			copy(values[r*768:(r+1)*768], vectors[id*768:(id+1)*768])
		}
		data.Data[107] = &storage.FloatVectorFieldData{Dim: 768, Data: values}
	})
	req, e := mock_segcore.GenQueryRequest(ts.Collection.GetCCollection(), ts.SegmentIDs, 1, 100000, executiontest.CollectionID)
	require.NoError(t, e)
	plan := &planpb.PlanNode{}
	require.NoError(t, proto.Unmarshal(req.Req.SerializedExprPlan, plan))
	info := plan.GetVectorAnns().QueryInfo
	info.GroupByFieldId = 103
	info.GroupSize = 1
	info.MetricType = "L2"
	info.RoundDecimal = -1
	req.Req.GroupByFieldIds, req.Req.GroupSize = []int64{103}, 1
	req.Req.SerializedExprPlan, e = proto.Marshal(plan)
	require.NoError(t, e)

	if i == 0 {
		bytes, err := proto.Marshal(req.Req)
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(distDir+"/request.pb", bytes, 0644))
	}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	server := grpc.NewServer()
	scheduler := sq.NewSQScheduler(int64(i+1), metrics.QueryNodeSQScheduler)
	defer scheduler.Close()
	viewpb.RegisterViewQueryServiceServer(server, NewFramework(groupTestProvider{ts.Collection, ts.Segments, req.Req.MvccTimestamp}, optimizer.NewNoopLocalOptimizer(), scheduler))
	go server.Serve(l)
	defer server.Stop()
	require.NoError(t, os.WriteFile(fmt.Sprintf("%s/worker%d.addr", distDir, i), []byte(l.Addr().String()), 0644))
	for {
		if _, err := os.Stat(distDir + "/stop"); err == nil {
			return
		}
		time.Sleep(time.Second)
	}
}
