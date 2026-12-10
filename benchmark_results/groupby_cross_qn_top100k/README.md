# Top100K grouped search across QueryNodes

[runs.csv](runs.csv) contains the 36 timed observations from the implementation based on upstream commit `63c919e94bc0`. The reproduction driver uses the segment scheduler in the current checkout. Each pair uses the same query and eight workers. The response counters sum serialized QN messages before gRPC framing. The last three columns list counters for QNs 0 through 7 in order. A zero refill quota means that QN received only its initial search request.

[runs-58a85232ea.csv](runs-58a85232ea.csv) contains a second set of 36 observations after rebasing onto `58a85232ea56`. These workers used the production segment scheduler. The query vectors, row placements, limits, and alternating run order matched the earlier experiment.

[The design and measurements](../../docs/design-docs/design_docs/20261210-qn-groupby-iteration.md) describe the two modes, query placement and recall definition.

## Reproduction

Use a built Linux Milvus checkout with segcore, the Go toolchain, NumPy, and the MinIO configuration used by the sealed-segment Go tests. The driver creates an isolated working directory and writes the individual results, exact-hit comparisons, worker logs and test binaries there.

```bash
source scripts/setenv.sh
python3 benchmark_results/groupby_cross_qn_top100k/reproduce.py \
  /path/to/train-00-of-100.fbin /path/to/test.fbin --scratch /dev/shm
```

The corpus and query files use the float32 fbin format with a two-int32 header. The driver derives the placements from exhaustive L2, builds two test binaries via Go overlays, and starts eight workers and a Proxy QueryView client. The baseline disables the distributed cursor eligibility check for that request in the test process. Both modes use the production QN-local group iterator. Each worker handles its two sealed segments on the same stream across all continuation messages for one search.
