"""Score the exported VectorForge files with official hnswlib.

Recall uses the exact logical ids written by the Rust example.
The script does not draw vectors.
"""

import os
import tempfile
import time
from pathlib import Path

import hnswlib
import numpy as np

ROOT = Path(os.environ.get("VECTORFORGE_HNSWLIB_REFERENCE_OUT", str(Path(tempfile.gettempdir()) / "vectorforge-hnswlib-reference")))


def sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_meta(path: Path) -> dict[str, str]:
    meta = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, value = line.split("=", 1)
        meta[key] = value
    return meta


def recall(exact: np.ndarray, labels: np.ndarray, k: int) -> tuple[int, int]:
    matched = 0
    for expected in exact[:k]:
        if expected in labels[:k]:
            matched += 1
    return matched, k


def one_case(case: Path) -> str:
    meta = load_meta(case / "meta.txt")
    if meta.get("metric") != "dot":
        raise SystemExit(f"{case.name} metric {meta.get('metric')!r} is unsupported; reference script only evaluates dot")
    for name, filename in (
        ("vector_sha256", "vectors.f32"),
        ("query_sha256", "queries.f32"),
        ("id_sha256", "ids.u64"),
        ("exact_sha256", "exact.u64"),
    ):
        found = sha256(case / filename)
        if found != meta[name]:
            raise SystemExit(f"{case.name} {filename} checksum {found} != {meta[name]}")
    rows = int(meta["rows"])
    dimension = int(meta["dimension"])
    k = int(meta["k"])
    vectors = np.fromfile(case / "vectors.f32", dtype="<f4").reshape(rows, dimension)
    queries = np.fromfile(case / "queries.f32", dtype="<f4").reshape(-1, dimension)
    ids = np.fromfile(case / "ids.u64", dtype="<u8")
    exact = np.fromfile(case / "exact.u64", dtype="<u8").reshape(len(queries), k)
    index = hnswlib.Index(space="ip", dim=dimension)
    index.init_index(
        max_elements=rows,
        ef_construction=int(meta["ef_construction"]),
        M=int(meta["m"]),
        random_seed=1,
    )
    index.set_num_threads(1)
    started = time.perf_counter()
    index.add_items(vectors, ids.astype(np.int64))
    build_s = time.perf_counter() - started
    index.set_ef(int(meta["ef_search"]))
    index.knn_query(queries[:1], k=k)
    samples = []
    labels = np.empty((len(queries), k), dtype=np.int64)
    short = 0
    for pass_index in range(3):
        for query_index, query in enumerate(queries):
            started = time.perf_counter()
            found, _distances = index.knn_query(query.reshape(1, -1), k=k)
            samples.append(time.perf_counter() - started)
            if pass_index == 0:
                row = found[0]
                if len(row) < k:
                    short += 1
                labels[query_index, : len(row)] = row
    recall1 = recall5 = recall10 = 0
    total1 = total5 = total10 = 0
    for query_index in range(len(queries)):
        matched, total = recall(exact[query_index], labels[query_index], 1)
        recall1 += matched
        total1 += total
        matched, total = recall(exact[query_index], labels[query_index], min(5, k))
        recall5 += matched
        total5 += total
        matched, total = recall(exact[query_index], labels[query_index], k)
        recall10 += matched
        total10 += total
    ordered = sorted(samples)
    median = ordered[(len(ordered) * 50 + 99) // 100 - 1]
    p95 = ordered[(len(ordered) * 95 + 99) // 100 - 1]
    batch_started = time.perf_counter()
    index.knn_query(queries, k=k)
    batch_s = time.perf_counter() - batch_started
    return (
        f"{case.name},hnswlib,{recall1}/{total1},{recall5}/{total5},{recall10}/{total10},"
        f"{median * 1e9:.0f},{p95 * 1e9:.0f},{build_s * 1e9:.0f},,"
        f"{rows},,,,,,,{short},{batch_s:.6f}\n"
    )


def main() -> None:
    lines = [
        "case,mode,recall1,recall5,recall10,median_ns,p95_ns,build_ns,layer0,any_layer,nodes,"
        "scores,expansions,prunes,back_links,repaired,displaced,short,batch_s\n"
    ]
    for case in sorted(path for path in ROOT.iterdir() if (path / "meta.txt").is_file()):
        lines.append(one_case(case))
        print(lines[-1], end="")
    (ROOT / "hnswlib.csv").write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
