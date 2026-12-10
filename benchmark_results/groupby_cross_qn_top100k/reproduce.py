"""Run from the built Milvus checkout with the segcore Go test environment and test MinIO configured."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np


QUERIES = [137, 298, 266, 763, 740, 857]
N, DIM, K = 500_000, 768, 100_000
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def embeddings(path):
    rows, dim = np.fromfile(path, dtype="<i4", count=2)
    if dim != DIM:
        raise ValueError(f"expected {DIM} columns in {path}")
    return np.memmap(path, dtype="<f4", mode="r", offset=8, shape=(rows, dim))


def prepare(work, train, test):
    data = embeddings(train)[:N]
    queries = embeddings(test)[QUERIES]
    with (work / "queries.fbin").open("wb") as f:
        np.array(queries.shape, dtype="<i4").tofile(f)
        queries.tofile(f)
    truth = []
    keys = np.arange(N // 4)
    for query in queries:
        scores = np.empty(N, np.float32)
        for start in range(0, N, 8192):
            delta = data[start:start + 8192] - query
            scores[start:start + len(delta)] = np.einsum("ij,ij->i", delta, delta)
        scores = scores.reshape(-1, 4)
        best = scores.argmin(1)
        order = np.lexsort((keys, scores[keys, best]))[:K]
        truth.append(order * 4 + best[order])
    winners = np.unique(truth)
    others = np.setdiff1d(np.arange(N), winners, assume_unique=True)
    rng = np.random.default_rng(20261210)
    nodes = list(np.array_split(rng.permutation(winners), 2))
    nodes.extend(np.array_split(rng.permutation(others), 6))
    for i, ids in enumerate(nodes):
        ids.astype("<i8").tofile(work / f"hot_two_{i}.ids")
    return truth


def build(work, name, package):
    source = HERE / "testdata" / f"{name}_test.go"
    overlay = work / f"{name}.json"
    overlay.write_text(json.dumps({"Replace": {str(ROOT / package / "dist_group_perf_test.go"): str(source)}}))
    subprocess.run(["go", "test", "-c", "-p", "6", "-overlay", str(overlay), "-tags", "dynamic,test",
                    "-gcflags=all=-N -l", "-o", str(work / name), "./" + package], cwd=ROOT, check=True)


def benchmark(work, train, compare_updates=False):
    env = dict(os.environ, GROUP_BENCH_DIR=str(work), GROUP_BENCH_TRAIN=str(train), GROUP_COMPARE_UPDATES="1" if compare_updates else "0")
    cpus = sorted(os.sched_getaffinity(0))
    workers = []
    try:
        for i in range(8):
            affinity = ",".join(str(cpus[(2 * i + j) % len(cpus)]) for j in range(2))
            with (work / f"worker{i}.log").open("w") as log:
                workers.append(subprocess.Popen(
                    ["taskset", "-c", affinity, str(work / "worker"), "-test.run=^TestRealGroupWorker$", "-test.timeout=15m"],
                    cwd=ROOT / "internal/views/viewquery", stdout=log, stderr=subprocess.STDOUT,
                    env=dict(env, WORKER_ID=str(i), GOMAXPROCS="2", OMP_NUM_THREADS="1")))
        deadline = time.monotonic() + 300
        while len(list(work.glob("worker*.addr"))) < 8:
            if any(worker.poll() is not None for worker in workers) or time.monotonic() > deadline:
                raise RuntimeError(f"worker startup failed, see logs in {work}")
            time.sleep(.25)
        subprocess.run([str(work / "proxy"), "-test.run=^TestRealGroupProxy$", "-test.timeout=15m"],
                       cwd=ROOT / "internal/views/queryclient", env=dict(env, GROUP_PROXY="1"), check=True)
    finally:
        (work / "stop").touch()
        for worker in workers:
            try:
                worker.wait(timeout=45)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


def summarize(work, truth, compare_updates=False):
    with (work / "results.jsonl").open() as src, (work / "runs.csv").open("w") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(["query_row", "repetition", "mode", "latency_ms", "unique_groups", "group_recall",
                         "best_id_recall", "response_bytes", "next_requests_by_qn", "last_refill_quota_by_qn",
                         "response_bytes_by_qn"] + (["frame_credits", "retained_rows", "request_bytes", "total_payload_bytes"] if compare_updates else []))
        for line in src:
            row = json.loads(line)
            ids = np.array(row["ids"])
            expected = truth[row["q"]]
            groups = np.unique(ids // 4)
            mode = ("delta" if row["mode"] else "snapshot") if compare_updates else ("cross_qn" if row["mode"] else "qn_local")
            writer.writerow([QUERIES[row["q"]], row["rep"] + 1, mode,
                             row["ms"], len(groups), len(np.intersect1d(groups, expected // 4)) / K,
                             len(np.intersect1d(ids, expected)) / K, sum(row["bytes"]),
                             *[" ".join(map(str, row[k])) for k in ("next", "quota", "bytes")]] + ([sum(row["credits"]), sum(row["retained"]), sum(row["request_bytes"]), sum(row["request_bytes"])+sum(row["bytes"])] if compare_updates else []))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--scratch", type=Path, help="parent directory for a new benchmark run")
    parser.add_argument("--compare-updates", action="store_true", help="compare the snapshot and delta protocols with identical distributed quotas")
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix="groupby-qn-", dir=args.scratch)).resolve()
    print(work, flush=True)
    truth = prepare(work, args.train, args.test)
    build(work, "worker", "internal/views/viewquery")
    build(work, "proxy", "internal/views/queryclient")
    benchmark(work, args.train.resolve(), args.compare_updates)
    summarize(work, truth, args.compare_updates)
    print(work / "runs.csv")
