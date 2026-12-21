"""Three-pass hnswlib comparator over the verified Phase 4 raw-dot export."""
import csv
import hashlib
import sys
import time
from pathlib import Path

import hnswlib
import numpy as np

VHASH = "0a541c92d7c29ce1cc6d04b9b9e9ca4d2f8c69652878c87c1847433e612f30f2"
QHASH = "94f53fb21dc1eac3126b4da9e978e8d295f55ef5871e81eeb5b26bab02d7d588"
THASH = "901b0a7fc40bc25337bed645078db66c5b83579dbc5482d85ac8e9d082e27f99"


def main():
    root, out, m = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(line.split("=", 1) for line in (root / "export-meta.txt").read_text().splitlines())
    rows, dim, nq, k = (int(meta[x]) for x in ("rows", "dimension", "queries", "k"))
    files = {name: (root / name).read_bytes() for name in ("vectors.f32", "queries.f32", "exact.u64")}
    expected = {
        "vectors.f32": meta.get("vector_sha256"),
        "queries.f32": meta.get("query_sha256"),
        "exact.u64": meta.get("truth_sha256"),
    }
    if rows == 50000 and dim == 768 and nq == 100:
        expected = {"vectors.f32": VHASH, "queries.f32": QHASH, "exact.u64": THASH}
    for name, data in files.items():
        if not expected[name] or hashlib.sha256(data).hexdigest() != expected[name]:
            raise SystemExit(f"dataset checksum mismatch: {name}")
    if meta.get("metric") != "dot" or len(files["vectors.f32"]) != rows * dim * 4 or len(files["queries.f32"]) != nq * dim * 4 or len(files["exact.u64"]) != nq * k * 8:
        raise SystemExit("Phase 4 metadata, metric or file lengths mismatch")
    vectors = np.frombuffer(files["vectors.f32"], dtype="<f4").reshape(rows, dim)
    queries = np.frombuffer(files["queries.f32"], dtype="<f4").reshape(nq, dim)
    truth = np.frombuffer(files["exact.u64"], dtype="<u8").reshape(nq, k)
    index = hnswlib.Index(space="ip", dim=dim)
    index.init_index(max_elements=rows, ef_construction=128, M=m, random_seed=1)
    index.set_num_threads(1)
    start = time.perf_counter_ns()
    index.add_items(vectors, np.arange(rows, dtype=np.int64))
    build_ns = time.perf_counter_ns() - start
    with (out / "hnswlib_build.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["m", "ef_construction", "build_ns", "threads", "serialized_size_bytes"]); w.writerow([m, 128, build_ns, 1, "not_exposed"])
    with (out / "hnswlib_samples.csv").open("w", newline="") as f, (out / "hnswlib_summary.csv").open("w", newline="") as sf, (out / "hnswlib_batch.csv").open("w", newline="") as bf:
        w, sw = csv.writer(f), csv.writer(sf)
        bw = csv.writer(bf)
        w.writerow(["m", "ef", "trial", "query", "latency_ns", "returned"])
        sw.writerow(["m", "ef", "p50_ns", "p95_ns", "batch_qps", "recall1", "recall10", "returned_mean", "result_id_digest", "score_counters"])
        bw.writerow(["m", "ef", "threads", "trial", "batch_ns", "qps", "recall1", "recall10"])
        for ef in (128, 256, 512, 1024, 2048, 4096):
            index.set_ef(ef)
            index.knn_query(queries[:1], k=k)
            latencies, batch_total, r1, r10, returned, digest_ids = [], 0, 0, 0, 0, bytearray()
            for trial in range(1, 4):
                started_batch = time.perf_counter_ns()
                for qi, (query, gt) in enumerate(zip(queries, truth)):
                    start = time.perf_counter_ns()
                    labels, _ = index.knn_query(query.reshape(1, -1), k=k)
                    ns = time.perf_counter_ns() - start
                    ids = labels[0]
                    if len(ids) != k: raise SystemExit(f"short result at query {qi}")
                    r1 += int(ids[0] == gt[0]); r10 += sum(int(x in gt) for x in ids[:10]); returned += len(ids)
                    digest_ids.extend(ids.astype("<u8", copy=False).tobytes())
                    w.writerow([m, ef, trial, qi, ns, len(ids)]); latencies.append(ns)
                batch_total += time.perf_counter_ns() - started_batch
            latencies.sort(); n = 3 * nq
            p50, p95 = latencies[(len(latencies)*50+99)//100-1], latencies[(len(latencies)*95+99)//100-1]
            qps = n / (batch_total / 1e9)
            digest = hashlib.sha256(digest_ids).hexdigest()
            sw.writerow([m, ef, p50, p95, f"{qps:.3f}", f"{r1/n:.6f}", f"{r10/(n*k):.6f}", f"{returned/n:.2f}", digest, "not exposed"])
            print(f"hnswlib,m={m},ef={ef},p50_ns={p50},p95_ns={p95},batch_qps={qps:.3f},recall1={r1/n:.6f},recall10={r10/(n*k):.6f},result_id_digest={digest},score_counters=not_exposed")
            index.set_num_threads(4)
            for threads in (1, 4):
                index.set_num_threads(threads)
                for trial in range(1, 4):
                    start = time.perf_counter_ns()
                    labels, _ = index.knn_query(queries, k=k)
                    batch_ns = time.perf_counter_ns() - start
                    batch_r1 = int(np.sum(labels[:, 0] == truth[:, 0]))
                    batch_r10 = sum(int(x in truth[i]) for i, row in enumerate(labels[:, :10]) for x in row)
                    bw.writerow([m, ef, threads, trial, batch_ns, f"{nq/(batch_ns/1e9):.3f}", f"{batch_r1/nq:.6f}", f"{batch_r10/(nq*k):.6f}"])


if __name__ == "__main__":
    main()
