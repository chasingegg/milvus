# Top100K grouped search across QueryNodes

[runs.csv](runs.csv) contains the 36 timed observations from the implementation based on upstream commit `63c919e94bc0`. The reproduction driver uses the segment scheduler in the current checkout. Each pair uses the same query and eight workers. The response counters sum serialized QN messages before gRPC framing. The last three columns list counters for QNs 0 through 7 in order. A zero refill quota means that QN received only its initial search request.

[runs-58a85232ea.csv](runs-58a85232ea.csv) contains a second set of 36 observations after rebasing onto `58a85232ea56`. These workers used the production segment scheduler. The query vectors, row placements, limits, and alternating run order matched the earlier experiment.

[runs-group-updates.csv](runs-group-updates.csv) contains 36 pairs comparing the original cross-QN snapshot protocol with incremental updates. Each query ran six times per mode after one warm-up. The `snapshot` and `delta` rows use the same hot-QN quota policy.

[The design and measurements](../../docs/design-docs/design_docs/20261210-qn-groupby-iteration.md) describe the two modes, query placement and recall definition.

## Top100K worker memory on 10M vectors

Compare the PR at [dbd4cb6f19](https://github.com/chasingegg/milvus/commit/dbd4cb6f190e9794258d4c8f22bd46c293491717) with the compact-cursor change. [Per-request times and result fingerprints](qn-latency-10m.csv) and [per-burst memory samples](qn-memory-10m.csv) cover a single QueryView worker. These measurements are separate from the eight-worker runs below.

| In flight | Version | Peak allocated Δ (MiB) | Peak anonymous RSS Δ (MiB) | Held at 12,500 / 84,375 (MiB) | p50 / p95 (ms) | Group / PK recall |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | before | 979.7 | 787.5 | 695.0 / 944.0 | 1,022.8 / 1,062.9 | 100% / 100% |
| 1 | after | 681.7 | 452.0 | 594.1 / 647.5 | 936.8 / 963.2 | 100% / 100% |
| 8 | before | 7,819.1 | 5,865.0 | 5,561.9 / 7,562.5 | 2,152.4 / 3,192.1 | 100% / 100% |
| 8 | after | 5,404.7 | 3,357.6 | 4,776.4 / 5,211.3 | 2,058.3 / 3,097.8 | 100% / 100% |
| 16 | before | 15,369.9 | 11,170.8 | 11,109.4 / 15,041.9 | 3,538.6 / 5,823.7 | 100% / 100% |
| 16 | after | 10,650.2 | 6,465.5 | 9,577.8 / 10,404.1 | 3,342.8 / 5,551.6 | 100% / 100% |

At concurrency 16 the median peak fell by 4.6 GiB per worker. A large share of temporary memory is still live at the first window. These changes leave the ANN state of expandable segments and the existing refill policy in place. Across all 78 paired timed requests and 75 paired memory-run results, ordered IDs and scores matched byte for byte. Per-window reduction input row counts also matched across versions in the instrumented runs.

### Workload and reference

- Read the 768-dimensional float32 `emb` column of `train-00-of-100.parquet` through `train-09-of-100.parquet` in file order. Assign each row its zero-based ordinal as the INT64 primary key. The synthetic INT32 group is `pk % 2500000`, so each group has four members on four different segments.
- Split 10,000,000 rows into 128 contiguous sealed segments of 78,125 rows. Both builds reused the same loaded IVF_FLAT indexes with one list and one probe. Search with squared L2, NQ 1, group size 1, K 100,000 and no projected fields.
- Use rows 137, 298, 266, 763, 740 and 857 from `test.fbin`. For each query, compute all ten million squared distances by summing float32 coordinate differences squared. Keep the minimum for each group and take the first 100,000 groups ordered by distance then group ID. Compare both group IDs and winning primary keys with that reference. The busiest segment contributed 839 to 866 of the reference winners across queries. This workload keeps many segments active.
- Compare full ordered INT64 ID and float32 score buffers byte for byte between versions. The CSV stores a SHA-256 digest over those two concatenated little-endian buffers. It also records the number of groups, group hits and winning PK hits against the reference. Each recall denominator is 100,000. The two CSV files use the same version labels as the table.

### Worker measurement boundaries

One ARM64 host with 16 CPUs and 123 GiB of RAM ran a Go test process with GOMAXPROCS 4, one OpenMP thread per operation and GCC 12 release segcore. The Go harness used `-tags dynamic,test -gcflags="all=-N -l" -count=1`. The same worker binary loaded each version of the native library. A stream adapter called `SearchOnViewStream`, acknowledged frames, and requested 12,500, 84,375 and 100,000 groups. This exercises SQ scheduling, local candidate expansion, Arrow reduction and delta encoding. It excludes SDK, discovery, network, live Proxy decisions, index loading and writing the observed output. The final ordered result is captured at the encoder input.

The default one-second queue wait budget rejected work in an eight-request burst on both versions. These failed probes are excluded. To measure completed requests, both test processes used `queryNode.scheduler.maxQueueWait=120s`. No scheduler setting or quota policy changed in the product.

One warm-up preceded the observations in each process. Measure time separately from memory, with no forced collection, barrier between requests or polling during timed execution. Start all requests in a burst together and record completion from the common start, including queueing. Run the six queries once serially. For each concurrency level above one, run three bursts with query index `(slot + repeat - 1) % 6` (zero-based slot, one-based repeat). Use linear interpolation for percentiles. The 1 and 8 request cases ran baseline first. The 16 request case ran the new build first. These small samples describe this run only.

For each memory trial, collect garbage and purge unused allocator pages before measuring a warmed, idle baseline. Sample jemalloc `stats.allocated`, Go heap object bytes and Linux `RssAnon` on a 2 ms timer and at phase boundaries. Take the maximum increase of the simultaneous native and Go sum through completion. The two component peaks can occur at different times. Report the median of three trials. The anonymous RSS delta is separate and depends on reuse of resident pages. No metric includes the idle baseline of approximately 30,000 MiB in its delta.

For the two intermediate windows, wait for all streams, run Go GC twice and sample after 25 ms. Record the sum of rows entering reduction across streams for each quota. After close, sample again after two GCs and 75 ms, then purge unused pages and sample once more. Background allocations and releases can yield a small negative delta. These pauses occur only during the memory runs. A separate eight-request cancellation at the first window checked that all handlers returned cancellation errors.

## Ordered window merge rerun

[runs-ordered-merge.csv](runs-ordered-merge.csv) contains 420 measured requests. The [data layout](#data-layout) and [measurement boundaries](#measurement-boundaries) below also apply here. Both layouts use the same six vectors as the earlier experiment. Each query ran once per mode to warm up and five times per mode for timing. We issued one request at a time. The seven modes rotated by one position per vector and per repeat. Each P50 and P95 uses 30 requests and linear interpolation. The 30 observations include repeated measurements of six queries.

| CSV prefix | Implementation |
| --- | --- |
| `before_` | #1 at [13b989f32f](https://github.com/chasingegg/milvus/commit/13b989f32fe7e2f3d7f24ce5530018ca65fce447), ordered stream |
| `after_` | #1 with direct integer window merging and single-member finalization, ordered stream |
| `batch_` | #1 in the updated checkout, reduce stream disabled |
| `pr7` | [#7 at 59795aa35b](https://github.com/jamesgao-jpg/milvus/commit/59795aa35b00875c463d62e7860c5c5938a9f668), ordered stream |

The `count` suffix means quantity first. The `score` suffix enables score-aware stopping. The two #1 Proxy binaries used the same eight running workers. A Go overlay restored the previous Proxy and stream reducer for the baseline. The batch and optimized stream cases used the same Proxy binary. The #7 workers read the same serialized indexes and used two additional delegator processes. This isolates the #1 change more closely than a comparison across branches.

For every response we checked that the returned key matches its row ID and that there are exactly 100,000 distinct groups. We checked the sorted ID digest against the previous run and compared ordered ID digests for #1 with the same query and policy. The CSV includes both digests. Group recall and winning-ID recall divide the corresponding match counts by 100,000. The hot and cold refill columns count quota requests to the first two and remaining six workers. They do not apply to #7's pull protocol. `payload_bytes` sums request and response protobuf bytes across all hops. It equals `worker_bytes` plus `delegator_proxy_bytes`.

For an isolated comparison, copy the benchmark file into the previous checkout as well and use the same build settings. The benchmark provides decoded pages, bypassing native search, the network and Proxy finalization.

```sh
GOMAXPROCS=4 go test -tags dynamic,test -gcflags='all=-N -l' -count=3 \
    -run '^$' -bench '^BenchmarkGroupPageTop100K$' -benchmem -benchtime=8x \
    ./internal/util/searchutil/reduce_stream
```

## Score-aware Top100K comparison

[runs-score-aware.csv](runs-score-aware.csv) has 300 timed requests. Each layout has six held-out query rows (137, 298, 266, 763, 740, 857), five modes and five repeats. Each query and mode had one unmeasured warm-up per layout. Only one request was in flight. Rotating the five modes by one position per repeat puts each mode in each position once per vector. Use the median and linearly interpolated 95th percentile of the 30 request times per layout and mode. Repeats measure timing variability on six queries.

| Mode | Reducer | Stop rule |
| --- | --- | --- |
| `quantity`, `score` | #1 batch | Quantity first, score aware respectively |
| `quantity_on`, `score_on` | #1 ordered stream | Quantity first, score aware respectively |
| `pr7` | [#7 at 59795aa35b](https://github.com/jamesgao-jpg/milvus/pull/7) on 3.0 | Ordered stream with pull credits and segment iterator batch size 1,024 |

### Data layout

Both builds read identical sealed IVF_FLAT indexes with one list and one probe. The real vectors are the first 500,000 rows of the 768-dimensional fbin corpus identified below. Keys and placement are synthetic. We used NQ 1, group size 1 and offset 0. For every query, compute all float32 squared L2 distances with the same NumPy reduction as `prepare()` in [reproduce.py](reproduce.py). Pick the best ID per key, sort by distance then key and retain 100,000.

- `hot` uses `prepare()` unchanged, with key `row_id // 4`. The union of winning IDs is randomly split across QNs 0 and 1. All other IDs go to the other six QNs. Keys can overlap across workers.
- `gap` uses key `row_id // 2`. Rank the 250,000 keys by descending number of appearances in the six ground truth sets, breaking ties by ascending key. Use a fresh `numpy.random.default_rng(20261210)` to permute the first 168,000 keys and divide them equally between QNs 0 and 1. Permute and split the remaining keys across six QNs with `array_split`. For each QN in order, concatenate its even IDs and odd IDs, permute, then bisect into segments. Both rows of each key belong to a single QN. The initial eight quotas of 12,500 therefore fill K without any refill. The two hot QNs own 86.946% to 99.196% of winning rows, averaging 94.016%.

### Measurement boundaries

Eight worker processes each served two segments. Even and odd workers belong to different vchannels. Each worker used two pinned CPU cores, two Go threads and one OpenMP thread. Proxy and each separate delegator used four Go threads. Both builds used GCC 12 release segcore, Go test flags `-tags dynamic,test -gcflags='all=-N -l'`, a 262,144-byte chunk budget and loopback gRPC on the same ARM64 host. We reused local dependency builds with build-only adaptations for unrelated JSON metadata, text, Azure and cache configuration APIs. A test overlay adapted a stale #7 delegator unit-test call signature. No benchmark adaptation changed vector indexing, group selection, scoring or the RPC data path.

The timer covers dispatch from Proxy through final reduction and ID/key extraction. Routing, collection metadata and worker assignments are fixture supplied. The benchmark omits the SDK, service discovery, index loading, verification and disk writes for the returned IDs. #1 enters `SearchTask.executeByQueryView` and includes final batch reduction when applicable. #7 uses `openSearchStream`, two delegator processes running `reduceSearchStreams`, `QueryNode.SearchSegmentsStream` and Proxy's `consumeSearchResultStream`. We verified native segment iteration was enabled on each #7 worker. These are cross-branch execution-path measurements. Architecture and reducer costs are included.

`payload_bytes` sums both directions of all server-side gRPC protobuf payloads before compression and framing. It equals `worker_bytes` plus `delegator_proxy_bytes`. The second hop applies only to #7. `request_bytes` is already included. Quota refill columns count additional group quotas sent to QNs 0 and 1 and QNs 2 through 7 respectively. They are blank for #7, which uses credits. Recall equals the number of matching distinct keys or winning IDs divided by 100,000. Every ID was checked against its returned key. The digest covers the ascending returned IDs as little-endian int64 values. It compares membership independently of ordering.

## Batch and streaming reduction

[runs-batch-iterator.csv](runs-batch-iterator.csv) contains the four-way comparison of `eb7e824ea4` and the decoupled cursor implementation. The suffix in `baseline_off`, `new_off`, `baseline_on` and `new_on` is the value of `proxy.queryView.enableReduceStream`. Each combination has 48 observations. Pair rows by `query_row` and `repeat`. Worker arrays use QN order 0 through 7, separated by pipes. Payload is the sum of request and response protobuf bytes. The 24 warm-ups are excluded.

This run uses the same corpus, oracle and two-hot-QN placement as `prepare()` in `reproduce.py`. Each segment has a loaded IVF_FLAT index with a single probed list. Two builds used the same GCC 12 release segcore. Each build had a separate set of eight workers and a Proxy test process. Workers used two CPU cores each and one OpenMP thread. Proxy used four Go threads and a 262,144-byte chunk budget. Only one search ran at a time. Each vector visited the four configurations in a balanced Latin square twice. The timer includes `SearchTask.executeByQueryView`, final batch reduction where applicable and extraction of IDs and group keys.

## Reproduction of the FLAT comparisons

Use a built Linux Milvus checkout with segcore, the Go toolchain, NumPy, and the MinIO configuration used by the sealed-segment Go tests. The driver creates an isolated working directory and writes the individual results, exact-hit comparisons, worker logs and test binaries there.

```bash
source scripts/setenv.sh
python3 benchmark_results/groupby_cross_qn_top100k/reproduce.py \
  /path/to/train-00-of-100.fbin /path/to/test.fbin --scratch /dev/shm
```

The corpus and query files use the float32 fbin format with a two-int32 header. The driver derives the placements from exhaustive L2, builds two test binaries via Go overlays, and starts eight workers and a Proxy QueryView client. The baseline disables the distributed cursor eligibility check for that request in the test process. Both modes use the production QN-local group iterator. Each worker handles its two sealed segments on the same stream across all continuation messages for one search.

Pass `--compare-updates` to keep distributed group quotas enabled in both arms. In the snapshot arm the test client removes the update capability from the opening worker request. Both arms share the search binary, placement, reducer and group quotas. The additional CSV columns count follow-up frame credits, reused candidate rows, serialized requests and total bidirectional protobuf bytes. They exclude HTTP/2 framing and compression.

For this comparison, the SHA-256 of the first 500,000 corpus vectors (float32 little-endian payload, excluding the fbin header) was `fc9cdcb285bb439fad6563b034fd294617d6fb414f7c219ae4926e95f021cc19`. The six selected queries together with their fbin header hashed to `f0e970a277a1659a9ee4fbc4612b2f9e132fb2504e81430b7a1a3ba093ae1efe`.
