# Group-by candidate iteration across QueryNodes

On a grouped QueryView search, a QueryNode may own several sealed segments.
Previously each segment searched for K distinct groups before the node could
merge any results. When the nearest rows come from one segment, the other
segments can spend most of their search reading groups the node discards.

## Worker execution

1. Keep K in the search plan. Give each segment an initial group quota of
   `ceil(K / segment_count)` per query. Preserve the ANN cursor,
   accepted rows and the next candidate alongside the segment read lease.
2. Fill primary keys. Merge known rows by score and apply the group and
   primary-key limits, including element indices for element-level searches.
   Place each cursor's next score in the same merge. When the merge reaches
   a cursor before filling K groups and their member quotas, look ahead by
   one segment's share of rows. When even the raw row count above a cursor
   cannot fill the request, binary-search the sorted pages to select peers
   before building group and primary-key tables. Pull the cursors reached
   within that window together. This lets hot segments
   advance without waiting for colder segments to fill another page.
3. The worker pulls demanded segment streams through `reduce.ChildStreams`.
   Each receive at least doubles the previous group count, up to K. It also
   covers a fair share of K among the requested children, plus one initial
   page for overlapping groups or uneven demand, capped at K.
   The QN search/query pool bounds concurrent native reads. Each read reuses
   known primary keys and continues the existing ANN cursors. The worker
   merges the updated candidates after all requested pages arrive.
4. When the quota is satisfied and no higher-priority cursor needs a page,
   or all cursors are exhausted, pass the local candidates to the existing
   Arrow reducer and materialize the selected output fields. Closing the
   child streams cancels and joins outstanding reads before releasing results.

Each query has its own page quotas. A batch can have a different hot segment
for every vector. ANN output order can be approximate, so the next score is a
scheduling hint. A later page could contain a better candidate. Early stopping
prioritizes filling the result and can change recall relative to eager search.

## Distributed reduction

For ordinary grouped ANN with K greater than one, the SDK sends one search request. Proxy opens one bidirectional stream per work-node selection and shares the requested K across vchannels and workers. Each eligible QN divides its initial quota among the selected segments. The worker keeps its original plan, MVCC view, pinned segments and native ANN state until its RPC ends. The read scheduler releases the initial task slot while the worker waits for demand.

The Proxy captures `proxy.queryView.enableReduceStream` once per request. The shared `reduce.GroupPager` chooses how many groups to request next. Both reduction modes use the same worker cursor RPC, frame credits and incremental updates.

| Setting | Shard result | Proxy final reduction |
| --- | --- | --- |
| `false` | The batch group reducer merges the current worker windows into one result per vchannel. | The pager returns the winning shard results through `LegacySearchResult.Results`. The Proxy batch pipeline applies the final offset, distance correction and ordering. |
| `true` | The ordered reducer merges the same worker windows. | The ordered root reducer emits final chunks to Proxy. |

In batch mode the pager can count a single integer group key directly when NQ and group size are one. Other group shapes use the batch reducer to measure whether the window is full. The requested K includes the offset throughout scheduling. A shard retry may replace its plan before publishing its first window. A retryable error on a later refill discards all windows and restarts the request within its retry budget. Only the winning attempt contributes MVCC and costs.

Each shard forwards its first window even when locally short, so Proxy sees every shard's frontier before expanding any one shard. The ordinary reducer applies the group, PK, offset and member rules. When a query is short, Proxy ranks the children's frontier scores against the visible results and can expand close frontiers together. The next group quota grows by at least half the previous quota or to the active children's share plus half an initial share, capped at K.

The opening request advertises `accept_group_updates`. On that RPC a worker represents the next ordered window as literal candidate rows and references to row ranges in its previous completed window. The worker checks each query’s retained prefix as columnar blocks. For an unmatched suffix it indexes the previous candidates by query, PK and element index to locate contiguous runs. Both paths compare scores, keys and output columns before reusing rows. New or changed members travel as literals. The new sequence determines ordering and drops any members it omits. Short, fragmented matches can be cheaper to resend. Page metadata is sent once per window. The receiver installs the new window only at its final frame. The worker still reduces and materializes the granted local window, and the Proxy still holds the current candidates for each worker.

Quota and transport flow control are independent. The quota grants the first frame. Each further frame consumes one explicit credit on the same RPC. The worker can prepare one outgoing frame while the consumer processes the preceding frame. On segment continuation, the native reader overlaps grouping the current block of raw ANN candidates with one queued pull of up to 1,024 candidates. It schedules a pull at half a block only when the outstanding group deficit and the strict phase-one budget justify all those candidates. The consumer joins an outstanding pull before its iterator or read context is released.

The root emits its final result once the visible, reduced rows fill the requested window for every query, or all eligible sources reach K or exhaustion. A frontier only guides scheduling. A filled result can still omit a better group or a better member of the same group, including with ordered FLAT results when the first pages already contain enough distinct groups.

## Compatibility and lifetime

- A worker without cursor support sends its complete result and EOF. Without an initial group quota a QN fills K locally. Eligible sealed segments can iterate on unary RPCs as well. A worker implementing the earlier group cursor can send replacement snapshots. A client omitting the update capability receives that earlier format. Every retry opens a fresh reference base.
- Search read-usage collection keeps the metered unary path. A single-group batch request also uses unary RPCs. Cursor requests use the stream transport's replica routing and do not use the unary path's adaptive selection or hedging. Plain ANN and Hybrid routing are unchanged.
- QN-local score boosting and L0/L1 function chains consume the full candidate set before reranking. Those workers and searches with staged local refinement provide a terminal snapshot. Hybrid sub-search fusion keeps its existing candidate collection. StreamingNodes can contribute terminal snapshots.
- The stream owns the view pin, native results and search plan. Exhaustion, early close, cancellation, invalid continuation and worker failures unwind these resources. Continuations stay on the same RPC. The existing shard/whole-attempt retry boundaries determine when Proxy can discard a failed snapshot and restart.
- The local group quota is independent of the K in the response metadata and of the gRPC chunk size. Group sizes above one, strict grouping, composite keys, exhausted/empty segments and NQ batches use the ordinary decoding and reduction contracts.

## Top100K with batch and streaming reduction

This comparison uses the previous PR head `eb7e824ea4` as the baseline. With `proxy.queryView.enableReduceStream=false`, group iteration reduced P50 by **12.54%**, P95 by **12.68%**, and average bidirectional protobuf bytes by **37.78%**. It was faster on all 48 paired requests. With streaming reduction enabled, P50 changed by −0.40% and P95 by −1.07%. The small streaming differences do not establish a speedup.

| Revision | Reduce Stream | P50 (ms) | P95 (ms) | Mean payload (MB) | Minimum distinct groups | Group recall | Winning ID recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous PR | Off | 514.7 | 536.0 | 3.903 | 100,000 | 100% | 100% |
| Updated PR | Off | 450.2 | 468.0 | 2.429 | 100,000 | 100% | 100% |
| Previous PR | On | 962.0 | 986.3 | 2.429 | 100,000 | 100% | 100% |
| Updated PR | On | 958.1 | 975.7 | 2.429 | 100,000 | 100% | 100% |

The test used the first 500,000 real 768-dimensional vectors, group key `floor(row_id / 4)`, NQ 1, group size 1 and six held-out queries. We recomputed exhaustive L2 winners and placed them on QNs 0 and 1 in separate vchannels. Eight QN worker processes each loaded two sealed IVF_FLAT segments with `nlist=nprobe=1`. With cursors, all eight started at 12,500 groups. Only QNs 0 and 1 received another quota, once each to 84,375. Both reduction modes reused 25,000 rows and transferred the same mean payload on the updated PR. The batch and ordered reducers still had different costs.

Each query and configuration had one warm-up and eight measured runs in balanced order. All 192 measured requests matched the exhaustive group and winning ID sets. For each query the four configurations returned identical IDs in identical order. The stopping rule prioritizes filling the requested window. Other distributions or approximate indexes can change recall.

The timer covers Proxy QueryView dispatch through final reduction and ID/key extraction. It excludes SDK traffic, service discovery and result verification. Workers use the production SQ scheduler and segcore on an ARM64 host, with fixture-supplied routing and loopback gRPC. Go tests disable optimization and inlining. Payload sums both directions before transport framing or compression, in decimal MB. [Per-request timing, recall and worker counters](../../../benchmark_results/groupby_cross_qn_top100k/runs-batch-iterator.csv)

In a separate 12-request CPU profile per mode, Proxy accumulated 17.29 CPU seconds with streaming reduction and 5.19 with batch reduction. The ordered reducer's `produceNextUnit` accounted for 8.88 cumulative CPU seconds (51% of the streaming profile). Both modes used the same worker quotas. These profiles are diagnostic and excluded from the latency sample.

## Sealed FLAT measurements

The QN search task was measured on ARM64 with GCC 12, release-mode segcore, and Go optimizations and inlining disabled. Each layout contains 500,000 real 768-dimensional embeddings in eight sealed segments. The integer group key is the original row ID divided by four, giving 125,000 groups of four rows. For each K the test placed all exhaustive winners in two segments. Six query vectors were submitted separately with L2 and group size one. Each mode had one warm-up and three timed runs per vector, alternating execution order. Timings include local search, reduce and result preparation.

| K | Eager P50 / P95 (ms) | Iterator P50 / P95 (ms) | Group / ID recall vs exhaustive L2, both modes |
| ---: | ---: | ---: | ---: |
| 8,192 | 41.5 / 43.1 | 38.8 / 39.8 | 100% / 100% |
| 100,000 | 372.6 / 386.7 | 360.0 / 369.5 | 100% / 100% |

All 18 paired runs per K returned identical ordered ID and score hashes. For the first query, the native page trace recorded the following work.

- At K = 8,192, each segment returned 1,024 groups initially. 2 segments received continuation requests. The local reducer saw 16,384 candidate rows after 1 additional round.
- At K = 100,000, each segment returned 12,500 groups initially. 2 segments received continuation requests. The local reducer saw 200,000 candidate rows after 1 additional round.

## Top100K with hits concentrated on two QueryNodes

These measurements were collected with the implementation on upstream master at base `63c919e94bc0`, before the segment-scheduled QueryView implementation on the rebased branch. The corpus used the first 500,000 768-dimensional embeddings of `train-00-of-100.fbin`. Six held-out rows from `test.fbin` were queried separately (137, 298, 266, 763, 740 and 857). Integer group key `row_id / 4` gives 125,000 groups with four rows per group. Ground truth was computed independently by exhaustive squared L2 over every vector, choosing the best row for each group and ranking the groups. To control skew, the union of all six queries' winning row IDs was shuffled and distributed across QN 0 and QN 1. The remaining rows were shuffled across the other six QNs. Each QN owned two sealed FLAT segments. The two hot QNs belonged to different vchannels.

The benchmark ran the production Proxy QueryView search client, shard and final reducers, QN streaming RPC handler, search task and native segment search, using eight independent worker processes over loopback TCP gRPC. Routing metadata, pinned-segment selection and scheduler admission used a fixture. Timings cover opening the QueryView request through consuming and closing the final stream. They exclude SDK rendering, deployment control-plane and inter-host network latency. ARM64, GCC 12, release-mode segcore, Go test binaries with optimizations and inlining disabled. Each worker had two CPUs and one OpenMP thread. Each query and mode had one warm-up and three paired timed runs with alternating order, 18 timings per mode. The baseline used the same binaries, QN-local iterator, RPC chunk size and data, with distributed group quotas disabled.

| Mode | P50 (ms) | P95 (ms) | Distinct groups each run | Group recall | Best-row ID recall | Mean worker response payload (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QN-local iteration | 1301.7 | 1323.8 | 100,000 | 100% | 100% | 3.878 |
| Distributed iteration | 826.1 | 841.9 | 100,000 | 100% | 100% | 2.645 |

Both modes returned all 100,000 exact group keys and their winning IDs on every measured run. Distributed iteration reduced median latency by 36.5%, P95 latency by 36.4%, and serialized QN response bytes by 31.8%. Each QN started at 12,500 groups. Only the two hot QNs received a continuation, once each, to 84,375 groups per QN. Wire measurements sum protobuf response sizes including page boundaries, before transport framing. FLAT still scans the initial vectors in every selected segment. The measured recall applies to this controlled placement and these six queries. [Paired measurements and per-QN counters](../../../benchmark_results/groupby_cross_qn_top100k/runs.csv)

### Rebased master with the segment scheduler

On upstream base `58a85232ea56`, we repeated the experiment using the production QueryView coordinator and SQ scheduler on every worker. A fixture supplied the pinned sealed segments and routing metadata. The eight placement files and six query vectors matched the original run byte for byte. Both modes used the same release-mode GCC 12 objects linked with LLD.

| Mode | P50 (ms) | P95 (ms) | Distinct groups per run | Group recall | Best-row ID recall | Mean worker response (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QN-local iteration | 1372.1 | 1400.8 | 100,000 | 100% | 100% | 3.879 |
| Cross-QN iteration | 883.9 | 900.9 | 100,000 | 100% | 100% | 2.645 |

Across 18 runs per mode, cross-QN iteration reduced median latency by 35.6%, P95 by 35.7%, and mean serialized worker response size by 31.8%. Only QN 0 and QN 1 received a continuation, once each to a quota of 84,375. Every search returned all 100,000 exact groups and best-row IDs for its query. [Individual runs on rebased master](../../../benchmark_results/groupby_cross_qn_top100k/runs-58a85232ea.csv)

### Incremental updates versus the original cross-QN snapshot protocol

Both arms used the same GCC 12 release segcore, Go binaries, Proxy quota policy and eight QN processes. The snapshot arm omitted the update capability to exercise the original PR’s full-page transport and scalar candidate pulls. Six held-out queries searched 500,000 real 768-dimensional vectors, with 125,000 groups of four and one winning row per group. The exact Top100K winners for every query were placed on two of the eight QNs in separate vchannels. Each QN served two sealed FLAT segments. We recomputed the exhaustive L2 oracle and checked every placement file. Each query and mode had one warm-up and six timed repetitions, with each mode going first three times. The shared ARM64 host also ran a CPU-intensive workload.

| Per request | Snapshot protocol | Incremental updates | Change |
| --- | ---: | ---: | ---: |
| P50 latency | 989.5 ms | 963.2 ms | -2.65% |
| P95 latency | 1042.8 ms | 998.1 ms | -4.29% |
| Mean QN response payload | 2.645 MB | 2.402 MB | -9.18% |
| Mean Proxy request payload | 26.112 kB | 26.136 kB | +0.09% |
| Mean bidirectional payload | 2.671 MB | 2.429 MB | -9.09% |
| Minimum distinct groups | 100,000 | 100,000 | — |
| Minimum group recall | 100.00% | 100.00% | — |
| Minimum winning row ID recall | 100.00% | 100.00% | — |

Proxy gave each QN 12,500 groups initially. Only QNs 0 and 1 received a refill, once each to 84,375 groups in every request in both arms. Each incremental search reused 25,000 candidate rows across these two QNs and sent four frame credits. Mean bidirectional payload fell by 242,809.5 bytes per request. The incremental mode was faster in 27 of 36 paired comparisons. All 36 pairs returned identical IDs in identical order. Every run matched the exhaustive group and winning-row sets. These recall results apply to this placement and FLAT index. The latency measurement uses loopback gRPC with fixture-supplied routing and pinned segments. Byte counters measure protobuf messages in each direction before gRPC framing or compression. [Paired measurements and per-QN counters](../../../benchmark_results/groupby_cross_qn_top100k/runs-group-updates.csv)
