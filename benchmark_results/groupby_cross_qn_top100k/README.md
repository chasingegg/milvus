# Top100K grouped search across QueryNodes

[runs.csv](runs.csv) contains the 36 timed observations from the implementation based on upstream commit `63c919e94bc0`. The reproduction driver uses the segment scheduler in the current checkout. Each pair uses the same query and eight workers. The response counters sum serialized QN messages before gRPC framing. The last three columns list counters for QNs 0 through 7 in order. A zero refill quota means that QN received only its initial search request.

[runs-58a85232ea.csv](runs-58a85232ea.csv) contains a second set of 36 observations after rebasing onto `58a85232ea56`. These workers used the production segment scheduler. The query vectors, row placements, limits, and alternating run order matched the earlier experiment.

[runs-group-updates.csv](runs-group-updates.csv) contains 36 pairs comparing the original cross-QN snapshot protocol with incremental updates. Each query ran six times per mode after one warm-up. The `snapshot` and `delta` rows use the same hot-QN quota policy.

[The design and measurements](../../docs/design-docs/design_docs/20261210-qn-groupby-iteration.md) describe the two modes, query placement and recall definition.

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
