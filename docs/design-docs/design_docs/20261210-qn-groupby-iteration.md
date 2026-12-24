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

### Memory held between pulls

The worker stores accepted offsets, scores, group keys and optional element
indices in the aligned search result. A cursor retains membership counts,
the next candidate and, for strict completion, the accepted phase-one prefix
needed for replay. It assembles temporary row references during expansion
and discards them before returning. Prior scores are already normalized
by the segment search, so the cursor restores raw distances before sorting
the old and new rows together.

A single INT8, INT16, INT32 or INT64 group field uses a nullable integer in
both the group table and result column. Arrow export restores the schema's
integer width. Composite keys, strings and JSON paths retain the general
representation. Both representations follow the same permutations as PKs
when scores tie.

When a query cannot advance, its ANN iterator, count table and replay prefix
can be released. Shared filters, buffers and index pins live until the last
query on that segment finishes or the worker completes its final window.
A cold segment that can still contribute to a larger quota remains live.
The read lease, snapshot and materialized rows stay available for field
retrieval and export. This changes neither the quota calculation nor the
conditions for accepting a candidate. Many live ANN iterators can still
dominate a large request's working set.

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

### Stopping policy

Proxy captures the refreshable `proxy.queryView.groupByScoreAware` flag when it starts the search and keeps that value for all vchannels and retry attempts. The setting is independent of `proxy.queryView.enableReduceStream`. It changes the Proxy and shard decisions without changing the worker protocol or the SDK.

- **Quantity first** (default, `false`). Stop once every query fills its window or all eligible sources reach K or exhaustion. The frontier ranks sources only while a query is short. Even an ordered index can miss better groups if the first windows contain enough distinct keys.
- **Score aware** (`true`). Use the same refill policy while short. Once full, reduce the visible candidates and record the weakest selected member score separately for each query across all output chunks. Scores are higher-is-better at this stage, including negated L2. A worker or shard with a frontier at least as good as that cutoff can still contribute. Read the most competitive sources, then recompute the cutoff. Equal scores stay eligible because a frontier has no primary key to break ties. The single integer key count alone cannot prove that a window is final.

For example, two QNs return distinct groups with scores [10, 9] and [2, 1] for K = 4. Quantity first returns all four. If the first QN reports 8 as its next score and the second reports 0, score aware reopens demand on the first QN alone. With two further groups scoring 8 and 7, the result becomes [10, 9, 8, 7].

The quota still caps each child at K. Buffered rows can cause conservative extra reads. An approximate ANN iterator's next score offers no bound on all later scores, so this policy cannot guarantee exact recall. For groups with multiple members the weakest selected member may be worse than the last group leader. This can increase work even when the set of winning groups is stable.

## Compatibility and lifetime

- A worker without cursor support sends its complete result and EOF. Without an initial group quota a QN fills K locally. Eligible sealed segments can iterate on unary RPCs as well. A worker implementing the earlier group cursor can send replacement snapshots. A client omitting the update capability receives that earlier format. Every retry opens a fresh reference base.
- Search read-usage collection keeps the metered unary path. A single-group batch request also uses unary RPCs. Cursor requests use the stream transport's replica routing and do not use the unary path's adaptive selection or hedging. Plain ANN and Hybrid routing are unchanged.
- QN-local score boosting and L0/L1 function chains consume the full candidate set before reranking. Those workers and searches with staged local refinement provide a terminal snapshot. Hybrid sub-search fusion keeps its existing candidate collection. StreamingNodes can contribute terminal snapshots.
- The stream owns the view pin, native results and search plan. Exhaustion, early close, cancellation, invalid continuation and worker failures unwind these resources. Continuations stay on the same RPC. The existing shard/whole-attempt retry boundaries determine when Proxy can discard a failed snapshot and restart.
- The local group quota is independent of the K in the response metadata and of the gRPC chunk size. Group sizes above one, strict grouping, composite keys, exhausted/empty segments and NQ batches use the ordinary decoding and reduction contracts.

## Ordered window merging

With reduce stream enabled, QueryView runs the shard and final reducers in Proxy. Each quota refill can change the winners in a previously accepted prefix. The pager keeps the worker blocks and merges the affected windows again. Before this change the generic ordered stream expanded those blocks into per-hit units, rebuilt the set of ready children for each selection, hashed composite keys and copied accepted units into response columns. A separate final grouping pass copied even single-member groups. The [3.0 comparison](https://github.com/jamesgao-jpg/milvus/pull/7) instead advances child cursors under pull credits, with shard reduction in two separate delegators.

The ordered pager now merges decoded windows directly when the PK is int64, the group key is a single non-null integer column and the window has no projected fields or element indices. Each child cursor references its current ID, score and group columns. The merge compares scores and then PKs, counts accepted members by integer key and deduplicates accepted PKs at the shard. The root applies group offset. Output chunks own their column storage and use the existing row-size budget. The pager can still revisit a window after a refill. This change reduces the work per merge and leaves the quota, cutoff and network protocols intact.

Before taking this path the reducer checks all frames, including the unused tail, for status, frame shape, metric, query order and column eligibility. Any failed check delegates the whole window to the existing ordered reducer before any metadata is consumed. Composite or nullable keys with nulls, string PKs and projected fields keep that reducer. For a single member per group the final stream already emits one row in group order, so Proxy can skip the second grouping pass. Multi-member regrouping and hybrid candidate preservation keep their previous behavior.

### CPU and allocation diagnosis

A separate diagnostic run profiled the Proxy process for 12 score-aware requests on the disjoint layout, one warm-up and one repeat per query. The table reports sampled CPU time across all Proxy threads. Cumulative entries overlap. They exclude worker processes and cannot be summed to obtain wall time.

| Proxy measurement | #1 before | #1 after |
| --- | ---: | ---: |
| Process CPU samples | 19.83 s | 2.58 s |
| Window merge, cumulative | 12.86 s | 1.06 s |
| GC marking (`runtime.gcDrain`), cumulative | 4.58 s | 0.37 s |
| Final regroup, cumulative | 0.91 s | skipped |
| Sampled Go allocation volume | 4,914 MiB | 829 MiB |

The old `produceNextUnit` call tree alone accounted for 9.87 CPU seconds, 49.8% of Proxy samples. The new direct cursor loop handles that work on these inputs. The separate `integerGroupCount` check still cost 0.43 CPU seconds after the change.

The isolated `BenchmarkGroupPageTop100K` uses decoded inputs. Medians below are over three runs, each containing eight window merges with four Go threads. These times exclude native search, network transfer, quota refills and Proxy finalization.

| Window | Time before → after | Allocated bytes per merge | Allocations per merge |
| --- | ---: | ---: | ---: |
| Four children, shard | 231.8 → 23.7 ms | 76.92 → 6.84 MB | 1,351,071 → 713 |
| Two children, root | 210.6 → 14.4 ms | 71.20 → 4.47 MB | 1,550,024 → 445 |

### Top100K rerun with the ordered merge

The baseline is [13b989f32f](https://github.com/chasingegg/milvus/commit/13b989f32fe7e2f3d7f24ce5530018ca65fce447). Before and after both use reduce stream. Batch controls use the updated build with reduce stream disabled.

| Layout | Path | P50 ms | P95 ms | Worker MB | Delegator hop MB | Total MB | Group and ID recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All winners on two QNs | #1 quantity first, before | 969.1 | 985.9 | 2.429 | 0.000 | 2.429 | 100.00000% |
| All winners on two QNs | #1 quantity first, after | 342.5 | 351.9 | 2.429 | 0.000 | 2.429 | 100.00000% |
| All winners on two QNs | #1 quantity first, batch control | 454.2 | 466.7 | 2.429 | 0.000 | 2.429 | 100.00000% |
| All winners on two QNs | #1 score aware, before | 974.5 | 996.1 | 2.429 | 0.000 | 2.429 | 100.00000% |
| All winners on two QNs | #1 score aware, after | 338.5 | 353.3 | 2.429 | 0.000 | 2.429 | 100.00000% |
| All winners on two QNs | #1 score aware, batch control | 547.1 | 557.8 | 2.429 | 0.000 | 2.429 | 100.00000% |
| All winners on two QNs | #7 reference | 594.9 | 609.4 | 2.742 | 1.558 | 4.301 | 100.00000% |
| Disjoint keys | #1 quantity first, before | 456.4 | 472.5 | 1.022 | 0.000 | 1.022 | 30.98383% |
| Disjoint keys | #1 quantity first, after | 117.1 | 129.4 | 1.022 | 0.000 | 1.022 | 30.98383% |
| Disjoint keys | #1 quantity first, batch control | 169.8 | 183.6 | 1.022 | 0.000 | 1.022 | 30.98383% |
| Disjoint keys | #1 score aware, before | 1161.7 | 1190.3 | 2.437 | 0.000 | 2.437 | 99.99983% |
| Disjoint keys | #1 score aware, after | 404.1 | 419.4 | 2.437 | 0.000 | 2.437 | 99.99983% |
| Disjoint keys | #1 score aware, batch control | 648.5 | 663.5 | 2.437 | 0.000 | 2.437 | 99.99983% |
| Disjoint keys | #7 reference | 680.2 | 697.6 | 2.565 | 1.567 | 4.132 | 99.99983% |

For score-aware search, ordered-stream P50 fell by 65.3% when two QNs held every winner and by 65.2% when keys were disjoint. On these layouts it was 43.1% and 40.6% lower than [#7 at 59795aa35b](https://github.com/jamesgao-jpg/milvus/pull/7), respectively. Both searches returned the same winning-ID sets as #7. The branches and service topologies differ, so only the #1 before/after pair isolates the merge change.

All searches returned 100,000 distinct groups. All 120 paired #1 stream comparisons had identical ordered ID files, quota refill counts, response frame counts and total protobuf byte counts. The default still prioritizes quantity. In the disjoint layout its initial quotas filled K with only 30.98383% recall. Score aware refilled only the two hot QNs and reached 99.99983% recall. The one near-tie versus the float32 oracle on query 763 is described below.

One ARM64 host, loopback gRPC, fixed routing, 500,000 real 768-dimensional embeddings, synthetic grouping and placement, two sealed IVF_FLAT segments per worker, eight workers, NQ 1 and group size 1. Each row covers 30 unprofiled searches across six queries. MB is mean bidirectional protobuf payload per search across all hops, excluding transport framing. #7 also runs two delegator processes. Both builds used GCC 12 release segcore and Go tests with optimizations and inlining disabled.

[Method and build details](../../../benchmark_results/groupby_cross_qn_top100k/README.md#ordered-window-merge-rerun) and [420 per-request observations](../../../benchmark_results/groupby_cross_qn_top100k/runs-ordered-merge.csv).

## Top100K stopping policy comparison

These earlier measurements predate the ordered window optimization.

Every measured request returned 100,000 distinct groups. **Filling K early can cost recall.** With disjoint keys, the first 12,500 groups from each worker filled K immediately. Quantity first recovered 30.98383% of the true groups. Score aware raised each hot QN’s quota from 12,500 to 84,375 in one refill, bringing group and winning-ID recall to 99.99983%. The other six QNs received no refill.

| Layout | Policy | Reduce stream | P50 ms | P95 ms | Worker MB | Delegator to Proxy hop MB | Total MB | Group and ID recall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All winners on two QNs | #1 quantity first | off | 455.7 | 468.5 | 2.429 | 0.000 | 2.429 | 100.00000% |
| All winners on two QNs | #1 score aware | off | 538.6 | 562.8 | 2.429 | 0.000 | 2.429 | 100.00000% |
| All winners on two QNs | #1 quantity first | on | 966.2 | 982.7 | 2.429 | 0.000 | 2.429 | 100.00000% |
| All winners on two QNs | #1 score aware | on | 964.7 | 975.8 | 2.429 | 0.000 | 2.429 | 100.00000% |
| All winners on two QNs | #7 | on | 591.5 | 602.9 | 2.742 | 1.558 | 4.301 | 100.00000% |
| Disjoint keys | #1 quantity first | off | 164.4 | 177.6 | 1.022 | 0.000 | 1.022 | 30.98383% |
| Disjoint keys | #1 score aware | off | 636.3 | 671.2 | 2.437 | 0.000 | 2.437 | 99.99983% |
| Disjoint keys | #1 quantity first | on | 454.7 | 467.5 | 1.022 | 0.000 | 1.022 | 30.98383% |
| Disjoint keys | #1 score aware | on | 1152.3 | 1174.0 | 2.437 | 0.000 | 2.437 | 99.99983% |
| Disjoint keys | #7 | on | 672.6 | 692.1 | 2.565 | 1.567 | 4.132 | 99.99983% |

- **All winners on two QNs** uses overlapping keys across workers. Both #1 policies needed two total refills and reached the same recall. In batch mode score aware runs an extra reduction to check the score cutoff where quantity first can stop after counting integer keys.
- **Disjoint keys** places 94.016% of winning rows on the two hot QNs on average. Against [jamesgao-jpg/milvus#7](https://github.com/jamesgao-jpg/milvus/pull/7) at `59795aa35b`, #1 score aware had 5.4% lower P50 with batch reduction and 71.3% higher P50 with streaming reduction. The mean total payload was 41.0% lower. The worker hop alone used 5.0% fewer bytes. #7 has a second hop between two delegators and Proxy.
- Score aware and #7 returned identical winning-ID sets for every query and repeat. In the disjoint layout both missed one oracle winner on query row 763. The final position contained ID 210041 instead of 234080. Their squared L2 distances differ by about 1.48 × 10⁻⁸ in float64. Two float32 accumulation orders reverse their ranking. The reported recall counts this as a miss.

These are single-host execution-path measurements with fixed routing, real vectors, synthetic keys and placement, loaded IVF_FLAT indexes, NQ 1 and group size 1. There were 30 timed requests per row across six queries. MB is mean bidirectional protobuf payload per search, excluding framing and compression. #1 uses QueryView on master and #7 uses the 3.0 delegator path with stream credits and 1,024-hit segment pulls. The benchmark includes final reduction and excludes SDK transport and service discovery. The results describe these layouts and builds, without an exactness guarantee for approximate indexes.

[Method, topology and build notes](../../../benchmark_results/groupby_cross_qn_top100k/README.md#score-aware-top100k-comparison) and [300 per-request records](../../../benchmark_results/groupby_cross_qn_top100k/runs-score-aware.csv).

## Previous Top100K comparison with batch and streaming reduction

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
