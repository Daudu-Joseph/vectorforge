"""Score the vectors exported by hnsw_benchmark with official hnswlib.

The script does not draw a second dataset. One thread. Raw inner product.
"""

import sys
import time
from pathlib import Path

import hnswlib
import numpy as np


def main() -> None:
    root = Path(sys.argv[1])
    m = int(sys.argv[2])
    ef_construction = int(sys.argv[3])
    ef_list = [int(part) for part in sys.argv[4].split(",")]
    meta = {}
    for line in (root / "export-meta.txt").read_text(encoding="utf-8").splitlines():
        key, value = line.split("=", 1)
        meta[key] = value
    rows = int(meta["rows"])
    dimension = int(meta["dimension"])
    if meta.get("metric") != "dot":
        raise SystemExit(f"unsupported metric {meta.get('metric')!r}; this script only evaluates dot product")
    vectors = np.fromfile(root / "vectors.f32", dtype="<f4").reshape(rows, dimension)
    queries = np.fromfile(root / "queries.f32", dtype="<f4").reshape(-1, dimension)
    exact = np.fromfile(root / "exact.u64", dtype="<u8").reshape(len(queries), -1)
    if len(queries) != int(meta["queries"]) or vectors.size * 4 != int(meta["vector_bytes"]):
        raise SystemExit("export dimensions or file lengths do not match metadata")
    index = hnswlib.Index(space="ip", dim=dimension)
    index.init_index(
        max_elements=rows,
        ef_construction=ef_construction,
        M=m,
        random_seed=1,
    )
    index.set_num_threads(1)
    started = time.perf_counter()
    index.add_items(vectors, np.arange(rows, dtype=np.int64))
    build_s = time.perf_counter() - started
    print(f"hnswlib,m={m},build_s={build_s:.3f},rows={rows}")
    for ef in ef_list:
        index.set_ef(ef)
        index.knn_query(queries[:1], k=exact.shape[1])
        samples = []
        matched = 0
        total = 0
        recall1 = 0
        for query, truth in zip(queries, exact):
            started = time.perf_counter()
            labels, _distances = index.knn_query(query.reshape(1, -1), k=exact.shape[1])
            samples.append(time.perf_counter() - started)
            found = labels[0]
            if truth[0] == found[0]:
                recall1 += 1
            for expected in truth[:10]:
                total += 1
                if expected in found[:10]:
                    matched += 1
        ordered = sorted(samples)
        median = ordered[(len(ordered) * 50 + 99) // 100 - 1]
        p95 = ordered[(len(ordered) * 95 + 99) // 100 - 1]
        print(
            f"hnswlib,m={m},ef={ef},recall1={recall1}/{len(queries)},recall10={matched}/{total},"
            f"median_s={median:.6f},p95_s={p95:.6f}"
        )


if __name__ == "__main__":
    main()
