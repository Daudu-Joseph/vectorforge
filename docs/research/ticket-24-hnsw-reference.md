# Ticket 24, phase 2: hnswlib and the one-edge repair

The default build is unchanged. `HnswIndex::build_keeping_an_in_edge` is opt-in. hnswlib is not a Cargo dependency.

## Tooling

Isolated environment `D:\DevTools\PythonEnvs\VectorForge-HNSW`, about 66.9 MB and 2,331 files.

- Python 3.13.17, MSC v.1944 64-bit.
- hnswlib 0.8.0, built from the official PyPI sdist `hnswlib-0.8.0.tar.gz` (home page `https://github.com/yurymalkov/hnsw`). No binary wheel was used. MSVC 19.44.35230 compiled it.
- NumPy 2.5.5, the release hnswlib 0.8.0 required.
- Pip cache and the build temp were on D:. Global environment variables were not changed.

hnswlib's inner-product distance is `1.0f -` the f32 dot product (`space_ip.h`). Recall uses logical ids, not that distance. Its level generator is not VectorForge's SplitMix draw, and its level cap is not VectorForge's cap of 16. Equal seeds do not make the graphs the same. The Python bindings do not expose adjacency, so hnswlib reachability is not available.

## Same bytes

The Rust example wrote the f32 payloads, ids, queries, and exact top-10 ids. The Python script checked SHA-256 before search. Two of those hashes:

- Orthogonal 160: `c2e1217dd918493317203c7ca41c64e0d52516497d3fe60ce8199fa6f6b31fe9`
- Clustered 10,000×768: `98193c167c57184ddc658b5eb69d6dbe2f5f0da7b3302963eeebbf53349f622a`

Files are under `[local path redacted]`. Dot product, one thread, `efConstruction` 128 and `efSearch` 128 except the orthogonal fixture (`M=4`, `efConstruction` 8, `efSearch` 16, level cap 4). The 10,000-row cases use 10 queries. The smaller harness cases use 20 or 8. VectorForge timings are three passes after five warmups of the first query, release build. hnswlib timings are three per-query passes after one warmup. The two processes were not interleaved, so a latency ratio is only a single-run indication. Recall and reach counts repeated exactly when the Rust example was run again.

## Recall and reach

`layer0` is a directed walk on layer 0. `any` follows every layer. hnswlib has no reach column.

| case | VectorForge baseline | one-edge repair | hnswlib |
| --- | --- | --- | --- |
| orthogonal seed 1 | recall@10 80/80, layer0 149, any 149 | 80/80, layer0 100, any 160 | 66/80 |
| orthogonal seed 2 | 50/80, layer0 114, any 114 | 70/80, layer0 160, any 160 | 66/80 |
| 200×32 dot, M=8 | 79/80, 200/200 | same graph | 80/80 |
| 200×32 dot, second seed, M=8 | 79/80, 200/200 | same graph | 79/80 |
| 200×32 dot, M=16 | 80/80, 200/200 | same graph | 79/80 |
| 1,000×128 spread | 199/200, 1,000/1,000 | same graph | 199/200 |
| 1,000×128 second seed | 200/200 | same graph | 200/200 |
| 1,000×768 spread | 196/200, 1,000/1,000 | same graph | 197/200 |
| 1,000×768, 32 clusters | 200/200, 1,000/1,000 | same graph | 198/200 |
| 10,000×128 spread | 91/100, 10,000/10,000 | same graph | 87/100 |
| 10,000×768, 32 clusters | 41/100, layer0 6,262, any 6,486 | 41/100, layer0 6,265, any 6,489 | 22/100 |

The clustered 10,000×768 layer-0 and any-layer counts match the cloud run: 6,262 and 6,486. That was `efSearch` 128 here. The cloud 62.3% figure was `efSearch` 1024, so these recall fractions are not that measurement. The 50,000×768 headline was not rerun. Nothing here reaches 99% recall and 10 ms together on that headline.

On the connected sets, hnswlib and VectorForge are within a few hits. On the orthogonal fixture and on both 10,000-row sets, VectorForge's recall was higher in this sample. hnswlib's build was faster on the same machine, single runs, not interleaved: 0.224 s versus 2.06 s at 1,000×128, 0.503 s versus 14.7 s at 1,000×768 spread, and 5.11 s versus 77.6 s at 10,000×768 clustered. Repair builds of an identical graph moved with the clock; the counters did not.

## What the repair does

On the orthogonal fixture, seed 1, the opt-in repair adds 5 edges, all by displacing an existing neighbour. Every new predecessor was already reachable on some layer. Four edges that were once a node's only in-edge are gone by the end of the build, and those nodes stay reachable by another path. Any-layer reach goes from 149 to 160. Layer-0 reach goes from 149 to 100. Recall stays 80/80. Seed 2 goes from 114/114 to 160/160 and from 50/80 to 70/80, still short of 80/80.

On the 10,000×768 clustered graph the repair adds 325 edges and reaches 3 more nodes. Recall stays 41/100. It does not repair the 3,511 nodes that remain unreachable on every layer.

A hand graph with in-degree 1 on every node is still only 2/4 reachable from the entry. Positive in-degree is not entry reachability.

The same orthogonal coordinates are fully reachable under cosine and squared Euclidean (160/160) and 149/160 under dot product at scales 5 and 1. Eighty identical vectors split into two opposite directions are 9/80 reachable under dot product, cosine, and squared Euclidean. Near-duplicates along one axis stay 80/80 under dot product. The orthogonal miss is specific to raw dot product on that geometry. The identical-vector miss is not.

Restoring every rejected reverse edge, measured earlier and not kept, reached 160/160 on the first orthogonal fixture and dropped top-5 matches from 40/40 to 35/40. One-hop candidate extension stayed at 149/160 and 40/40.

## Not enabled

The repair stays off. It can lower layer-0 reach, it does not fix the clustered 10,000-vector graph, and the recall change depends on the seed.

## Cloud job, not started

The local graphs that are already fully reachable do not need this repair, and the 10,000×768 cluster only gained three nodes. The measurement still missing is the 50,000×768 spread headline against hnswlib at `efSearch` 128 and 1024, plus the 10,000×768 cluster at `efSearch` 1024 so the cloud 62.3% figure has a reference beside it. One Ubuntu job, two hours, baseline and hnswlib only. Repair is optional and off unless that job is explicitly asked to include it. The extra-spending limit stays $0. This job was not launched.
