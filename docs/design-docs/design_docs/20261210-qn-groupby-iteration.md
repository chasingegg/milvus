# Group-by candidate iteration across QueryNodes

On a streaming QueryView search, a QueryNode may own several sealed segments.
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

The existing `proxy.queryView.enableReduceStream` setting enables the path for ordinary grouped ANN searches. The SDK sends one search request. Proxy opens one bidirectional stream per work-node selection and shares the requested K across vchannels and workers. Each eligible QN divides its initial quota among the selected segments. The worker keeps its original plan, MVCC view, pinned segments and native ANN state until its RPC ends. The read scheduler releases the initial task slot while the worker waits for demand.

Each worker sends a snapshot in byte-bounded chunks, followed by per-query continuation flags and frontier scores in the reducer's larger-is-better score space. A QN can have extra prefetched groups. It publishes at most the requested group quota per query and keeps the extra groups available for a subsequent pull. Each shard forwards its first snapshot even when locally short so that Proxy can compare all shard frontiers before issuing more reads.

Proxy merges the visible candidates using the ordinary reducer's group, PK, offset and member rules. If a query is short, it selects promising children using the ranks of their frontiers among already visible scores. Close frontiers can advance together. At each distributed level the next quota grows by at least half the previous quota or to the active children's share plus half an initial share, up to K. The chosen QNs continue the relevant segment iterators. A later snapshot replaces that child's earlier snapshot, so changes in order or the winning row for a group are preserved. Unchanged children keep their snapshots and do no further work. Retained memory includes these candidate snapshots in addition to the worker's iterator state.

The root emits its final result once the visible, reduced rows fill the requested window for every query, or all eligible sources reach K or exhaustion. A frontier only guides scheduling. A filled result can still omit a better group or a better member of the same group, including with ordered FLAT results when the first pages already contain enough distinct groups.

## Compatibility and lifetime

- A worker without cursor support sends its complete result and EOF. A QN receiving a request without an initial group quota uses its ordinary streaming response. Mixed-version peers can participate in the same reduction.
- QN-local score boosting and L0/L1 function chains consume the full candidate set before reranking. Those workers and searches with staged local refinement provide a terminal snapshot. Hybrid sub-search fusion keeps its existing candidate collection. StreamingNodes can contribute terminal snapshots.
- The stream owns the view pin, native results and search plan. Exhaustion, early close, cancellation, invalid continuation and worker failures unwind these resources. Continuations stay on the same RPC. The existing shard/whole-attempt retry boundaries determine when Proxy can discard a failed snapshot and restart.
- The local group quota is independent of the K in the response metadata and of the gRPC chunk size. Group sizes above one, strict grouping, composite keys, exhausted/empty segments and NQ batches use the ordinary decoding and reduction contracts.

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
