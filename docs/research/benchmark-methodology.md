# Benchmark methodology

No benchmark was run in Phase 06. This document is the rule for later runs. It follows the installed benchmark checklist: name the claim, tune both sides, count errors, repeat, and do not treat a micro-benchmark as the whole product.

## Claim limits

- An in-process function call is not the same workload as an HTTP round trip to Qdrant, Milvus, or Weaviate. Report those only as end-to-end figures, with the client and server named.
- A debug build is not a release build.
- One query on a warm cache is not a distribution. Report p50, p95, and p99 from repeated queries, and the min and max across at least five alternating runs.
- Recall without the exact neighbour list is not recall.

## What to measure, and when

| Measure | First time it is meaningful |
| --- | --- |
| Exact match against hand-computed scores | Milestone 01 |
| Latency and queries per second of exact scan | Milestone 01, release build, after correctness |
| Recall at k | Milestone 02, against the milestone 01 oracle |
| Build time, bytes, insert and delete time | Milestone 02 and 03 |
| Recovery time after a killed process | Milestone 04 |
| Filter selectivity versus latency | Milestone 05 |

## Controls

Hold fixed, and write them down in the result file:

- Dataset: generated vectors first (seed, distribution, n, d). A public set such as SIFT only after a separate approval, stored outside the source tree.
- Queries: a held-out slice, same seed.
- Metric: cosine, dot, or squared L2, one per run.
- k, thread count, and whether the process was warmed up.
- Build profile: release. Debug only if the claim is about debug.
- Hardware: i7-10510U, 16 GB, AVX2. Record `rustc -V` once Cargo exists.
- Index parameters for ANN: `M`, `ef_construction`, `ef_search`. Defaults are not a tuned comparison. If one side is left on defaults, say so and do not pick a winner.

Interleave A and B when comparing two implementations so thermal and background load hit both. On Windows, note other heavy processes. Five runs is the minimum for a comparison. A gap inside the run-to-run range is “no measurable difference.”

## Fair external targets

- **FAISS `IndexFlat`:** same metric, same `f32` matrix, in process. This is the honest peer for milestone 01.
- **FAISS HNSW or IVF:** only at the same recall target as VectorForge, in process.
- **pgvector:** same Postgres instance, same table, SQL timing separated from network if the client is remote. State that it includes the executor.
- **Qdrant:** local process, HTTP or gRPC timed as an end-to-end call. Do not subtract the network and still call it the index time unless the server reports index time and that source is cited.

## Memory arithmetic, not a measurement

Raw `f32` payload is `n * d * 4` bytes. Identifiers, the map, and the allocator sit on top. A first allowance for the exact collection is on the order of one extra pointer-sized id per row plus hash-map overhead, not a second copy of the vectors. HNSW with `M = 16` stores on the order of tens of links per node. Treat graph bytes as a separate line in the result. Quantised codes, if they ever exist, replace the `f32` line rather than adding to it silently.

| n | d | Raw f32 vectors |
| --- | ---: | --- |
| 10,000 | 128 | 5.1 MB |
| 10,000 | 384 | 15.4 MB |
| 10,000 | 768 | 30.7 MB |
| 10,000 | 1,536 | 61.4 MB |
| 100,000 | 384 | 154 MB |
| 100,000 | 768 | 307 MB |
| 100,000 | 1,536 | 614 MB |
| 1,000,000 | 384 | 1.54 GB |
| 1,000,000 | 768 | 3.07 GB |
| 1,000,000 | 1,536 | 6.14 GB |

One million vectors of dimension 768 fit in 16 GB with the OS and Cursor still resident. Dimension 1536 of the same count also fits as raw vectors, with less room for a graph, a second copy, or a debug allocator. Start correctness tests at tens and hundreds of vectors. Use 10,000 for the first timing. Move to 100,000 only in a release build. Treat 1,000,000 as optional until the 100,000 run is understood. Do not download a public dataset for this.

## Evolving collections

Not run in Phase 07. When versions exist, each experiment records:

- n, d, and the seed.
- The fraction replaced or deleted: 1%, 5%, 10%, 25%, 50%.
- Whether edits are sequential or random, and whether a second branch diverges.
- How many versions are retained.
- Duplicate rate in the generated payload.
- Logical count, raw `f32` bytes, physical bytes, index bytes, metadata bytes, peak RAM, and scratch space.
- Exact historical recall, not only the latest version.
- Query latency after the edit, and the time to publish the version.

Baselines include a full copy per version and at least one system that already shares unchanged storage, such as Lance, when the comparison is end-to-end and labelled as such. An in-process scan is not the same number as an HTTP call.

A storage reduction with a failed recall target is a negative result for the design under test.

## Compressed candidate search

When measuring TurboVec-derived search, record candidate budget, k, recall@k
against the exhaustive exact oracle, candidate-selection misses, exact
reranked score bits, historical membership, and whether the run used
independent prepared indexes, shared-generation disk search, or
shared-generation prepared search. Report prepared in-memory latency and
memory separately from disk-backed `read_direct_payloads` search. Do not
treat exact reranking as exhaustive recall. Do not assign a guaranteed recall
percentage to `fast`, `standard`, or a higher budget without a matched
measurement on that workload. Clustered, spread, and duplicate-heavy fixtures
can disagree; publish the fixture with the number.

When comparing a faithful compressed scorer with the production SIMD
kernel, keep the packed codes, queries, metric, and candidate budget
fixed. Report compressed ranking and exact reranked recall separately
from scan latency. Do not compare a research kernel scan with a full
VectorForge end-to-end historical search as if they were the same
workload. Record packed bytes and retained allocations separately.

## Result file

Each run writes a note outside the source tree and, when retained, a short summary in `docs/research/`. The first retained summary is `docs/research/exact-scan-baseline.md`. A missing error count makes the run invalid. Generated numbers and downloaded datasets stay out of Git.
