# Ticket 24R Phase 6: algorithm-agnostic search performance

## Status

The local TurboVec, exact-scan, hnswlib, CPU-scoring, and bounded pair-cache experiments are recorded below. This is an evidence report, not a claim that every Phase 6 or inherited Phase 5B acceptance item is closed. No production dependency or search-backend architecture was added. Keep the existing HNSW construction default.

Phase 5B remains open. Its workspace equivalence and concurrency checks are in the tree and passed in the latest full suite; this phase adds a bounded entry budget to its opt-in pair cache. Phase 5B's full export-corruption regression matrix, faithful A–F traversal/workspace release comparison, and some expanded construction-policy evidence remain deferred. Phase 6 does not treat those unfinished items as complete.

## TurboVec feasibility

The isolated adapter used the upstream `turbovec` crate at commit [`c3b043b992290ff223b903046af7f6683768241c`](https://github.com/RyanCodrai/turbovec/tree/c3b043b992290ff223b903046af7f6683768241c), release 1.1.2. Its license is MIT and its declared minimum Rust version is 1.89. It is not a VectorForge dependency. The pinned crate uses Rayon, `ordered-float`, `rand`, `rand_chacha`, and `statrs`; several pinned versions protect encoded output. Upstream has its own unsafe SIMD implementation. No unsafe code was added to VectorForge.

The API supports 2–4 bit quantization, raw inner-product search, batched queries, append, `swap_remove`, `prepare`, and `.tv` persistence. Dimensions must be divisible by eight. Search returns approximate scores and slot positions; slot positions can move after `swap_remove`, so callers needing stable identities need an external ID map. The adapter kept the original `f32` matrix and used the returned slots only to form candidates, then rescored those rows with the VectorForge sequential `f64` dot contract. It did not normalize the raw-dot vectors. TurboQuant's paper describes the quantization and inner-product distortion method: [TurboQuant, arXiv:2504.19874](https://arxiv.org/abs/2504.19874).

Build and persistence APIs exist upstream, but mutation/recovery behavior and persistence compatibility with VectorForge's immutable version manifests were not integrated or tested. The adapter and upstream checkout are under `[local path redacted]`; raw trial output is stored there. The adapter is outside VectorForge's production dependency graph.

## Matched release results

Machine: the Windows 11 workstation documented in the Phase 3 research note, Intel Core i7-10510U (4 physical cores, 8 logical), 16 GB visible RAM. Compiler: rustc/cargo 1.100.1, release profile. TurboVec reported runtime SSE2, SSE4.1, AVX, AVX2, and FMA support; AVX-512F/BW were unavailable. The portable VectorForge build enables SSE2 only. `target-cpu=native` enabled SSE4.1/AVX/AVX2/FMA in the compiler target. These are runtime/compile target capabilities; generated instruction streams were not disassembled, so this report does not claim every enabled instruction was emitted or used.

The 50,000 × 768 run used the existing Phase 4 files, unchanged: 153,600,000 vector bytes, 307,200 query bytes, and 8,000 exact-ID bytes. SHA-256: vectors `0a541c92d7c29ce1cc6d04b9b9e9ca4d2f8c69652878c87c1847433e612f30f2`; queries `94f53fb21dc1eac3126b4da9e978e8d295f55ef5871e81eeb5b26bab02d7d588`; truth `901b0a7fc40bc25337bed645078db66c5b83579dbc5482d85ac8e9d082e27f99`. The three smaller fixtures were the existing checksummed Phase 3 reference exports (`spread1000x768`, `spread10000x128`, and `cluster10000x768`). All exact-scan trials matched all supplied ground-truth IDs.

For each workload, the table reports the median of three trial-level medians. TurboVec `query + rerank` percentiles are for single-query calls, while QPS is separately measured for one batched call over all fixture queries. Construction is `add` plus `prepare`. The 50k figures use three independent fresh processes; the smaller TurboVec workloads use three index builds in one process, with the first trial shown separately because one-time initialization makes it much slower. hnswlib results are one local build with three query passes, and VectorForge HNSW figures are the existing local reference artifact; neither was rebuilt for this report. Do not compare these laptop observations to cloud latency records.

| Workload | Search path | Build/encode | p50 / p95 query | Measured batch QPS | Recall@10 |
|---|---|---:|---:|---:|---:|
| 1,000 × 768 spread | Exact f64 | — | 0.991 / 1.713 ms | 850.6 | 100% |
|  | VectorForge HNSW, M16/ef128 | 14.688 s | 3.332 / 3.941 ms | — | 98.0% |
|  | hnswlib 0.8.0, M16/ef128 | 264.5 ms | 0.270 / 0.537 ms | — | 98.5% |
|  | TurboVec 4-bit, k=50 + f64 rerank | 188.7 ms first; 4.96 ms warm median | 0.255 / 0.405 ms | 10,161 | 100% |
| 10,000 × 128 spread | Exact f64 | — | 2.475 / 3.750 ms | 377.4 | 100% |
|  | VectorForge HNSW, M16/ef128 | 47.30 s | 2.908 / 3.555 ms | — | 91% |
|  | hnswlib 0.8.0, M16/ef128 | 2.452 s | 0.167 / 0.188 ms | — | 87% |
|  | TurboVec 4-bit, k=50 + f64 rerank | 254.5 ms first; 8.16 ms warm median | 0.291 / 0.500 ms | 6,876 | 100% |
| 10,000 × 768 clustered | Exact f64 | — | 11.384 / 13.794 ms | 86.2 | 100% |
|  | VectorForge HNSW, M16/ef128 | 77.57 s | 1.528 / 2.094 ms | — | 41% |
|  | hnswlib 0.8.0, M16/ef128 | 2.919 s | 0.174 / 0.235 ms | — | 22% |
|  | TurboVec 4-bit, k=500 + f64 rerank | 216.1 ms first; 36.40 ms warm median | 2.505 / 4.460 ms | 631 | 100% |
| 50,000 × 768 spread | Exact f64 | — | 69.532 / 87.340 ms | 13.85 | 100% |
|  | TurboVec 4-bit, k=50 + f64 rerank | 404.9 ms fresh-process median | 2.010 / 3.047 ms | 1,486 | 99.9% |
|  | TurboVec 4-bit, k=100 + f64 rerank | same index | 2.361 / 3.333 ms | 1,670 | 100% |

The 50k k=50 path measured about 107× the exact scan's batched throughput and 35× lower single-query median, with 99.9% recall. At k=100 it reached 100% recall in these trials at a 2.36 ms p50. Candidate counts 10, 50, 100, 200, 500, and 1,000 were tested. On the 50k spread set, candidate recall was 83.5%, 99.9%, and 100% at k=10, 50, and 100; k≥100 remained 100%. On the clustered 10k set, k=200 reached 92%, and k=500 reached 100%. These are finite fixtures, not a general recall guarantee.

For counter context, the exact scans evaluated 20,000 row scores on 1k × 768, 100,000 on each 10k fixture, and 5,000,000 on the 50k fixture. Existing HNSW artifacts report 2,569,442 scores / 124,999 expansions at 1k × 768, 53,165,989 / 1,402,138 at 10k × 128, and 21,801,422 / 1,398,547 at clustered 10k × 768. TurboVec's public Rust search result does not expose score-evaluation or expansion counters; no proxy count is inferred.

`serialized_len()` reported 20,233,188 bytes for the 50k compressed index (about 7.6× smaller than the raw matrix), 1,224,292 bytes at 1k × 768, 843,108 bytes at 10k × 128, and 4,713,188 bytes at 10k × 768. These are serialized index sizes, not total in-memory footprints. Sampled peak working sets across the three fresh 50k processes were 185,262,080–291,446,784 bytes (median 237,948,928); the adapter held both the raw matrix for reranking and the quantized index. Sampling is approximate and noisy. No TurboVec score/expansion counters are exposed by this API.

Raw artifacts:

- `[local path redacted]`
- `[local path redacted]`
- `[local path redacted]`
- `[local path redacted]`
- Fresh-process headline trials: `[local path redacted]` through `headline50kx768-fresh-3.txt`
- Fresh-process working-set samples: `[local path redacted]`
- Portable/native scoring samples: `[local path redacted]`
- hnswlib one-case outputs in the same directory with `-hnswlib-phase6.txt` suffix

The initial `pilot-50k-release.txt` is preserved but superseded for latency percentiles: its first adapter revision mislabeled rerank samples as search p50/p95. The corrected artifacts above separately time batched search, individual search, and search plus rerank. A same-process corrected 50k run is also preserved; the table uses the noisier but more realistic fresh-process trials.

## CPU scoring and numeric contract

Three release samples of the existing 768-dimensional dot microbenchmark gave public validated `f64` medians of 1.868 μs portable and 1.737 μs native (about 7% lower with native flags). Prevalidated-loop medians were 1.003 μs and 0.965 μs (about 4% lower). The samples varied: portable public was 1.686–2.075 μs and native was 1.673–1.761 μs. This is a modest microbenchmark difference, not evidence to change portable production flags. The benchmark's `f32` versus `f64` loop remains the earlier Phase 3 result (about 1.19× for the isolated `f32` loop); it does not establish safe candidate recall or score equivalence. Public scoring remains sequential `f64`; no approximate VectorForge scoring path was added.

The workstation has AVX2/FMA and TurboVec's runtime dispatch can use those kernels. The default VectorForge release target still uses the portable SSE2 baseline. A native build changes enabled target features but was not adopted globally. Source review confirms the established implementations invest in vectorized scoring: [hnswlib's inner-product space](https://github.com/nmslib/hnswlib/blob/master/hnswlib/space_ip.h) implements the raw-dot distance path; [FAISS distance kernels](https://github.com/facebookresearch/faiss/blob/main/faiss/utils/distances_simd.cpp) provide specialized SIMD and dispatch paths; [Qdrant TurboQuant](https://github.com/qdrant/qdrant/blob/master/lib/quantization/src/turboquant/quantization.rs) includes SIMD weighted-dot scoring for quantized codes. The experiment did not inspect VectorForge machine code or profile the scorer, and those upstream kernels were not independently rebuilt in this phase.

## Bounded pair-score cache

The opt-in per-insertion pair cache now has a hard 4,096-entry ceiling. It calls `HashMap::try_reserve(1)` before scoring a storable miss and maps reservation failure to `GraphError::Capacity`; after the entry ceiling it computes without caching. The default construction path remains cache-free. `BuildStats` reports cache hits, recomputed misses, peak entries, and peak table capacity.

Three paired release trials on the deterministic 1,000 × 768 spread fixture (`M=16`, `efConstruction=128`, seed unchanged) measured:

| Trial | No-cache build | Capped-cache build | Scores without / with cache |
|---:|---:|---:|---:|
| 1 | 2.692 s | 2.554 s | 2,569,442 / 2,312,293 |
| 2 | 2.778 s | 2.546 s | 2,569,442 / 2,312,293 |
| 3 | 2.715 s | 2.508 s | 2,569,442 / 2,312,293 |

Each cached build recorded 257,149 hits and 1,819,990 computed misses. The observed maximum was 4,096 live entries and 7,168 hash-table slots. The latter is a capacity observation, not an allocator-byte measurement; payload storage for 7,168 key/value slots alone is about 168 KiB, before control bytes and allocator overhead. Median build time improved from 2.715 s to 2.546 s (6.2%); score calls fell 10.0%. Query IDs matched, and the regression test compares every layer's neighbor list and search results between cached and uncached builds. This small gain does not justify enabling the cache by default; peak process memory was not sampled specifically for cache builds.

Raw output: `[local path redacted]`.

## API and architecture assessment

The strongest measured option on the tested spread workloads is a quantized flat candidate index followed by exact `f64` reranking: it met or exceeded 99% recall at sub-2 ms p50 on the 50k headline while preserving raw inner-product semantics. The 10k clustered fixture required a larger shortlist, and query-tail variability was high. HNSW remains useful where very low latency matters and moderate recall is acceptable; the existing clustered results show it is not a general substitute for exact recall.

Do not add TurboVec to VectorForge yet. It is an MIT, Rust-1.89-compatible candidate, but the production integration decision still needs review of transitive dependency and SIMD/unsafe policy, memory accounting, mutation semantics, and persistence behavior. A minimal future shape is to retain immutable payloads and exact scan as the oracle, then associate an optional derived index snapshot with a specific version and a stable row-to-ContentId mapping. Reuse should be keyed by the exact ordered content/mapping identity, not by approximate graph rows. Keep the candidate index and exact reranker separable so an index can be rebuilt without rewriting payloads. No storage format or public backend abstraction is proposed by this experiment.

`HnswIndex::build/search` and experimental builders remain visible Rust APIs in the current crate. `SearchWorkspace` correctly provides caller-owned reusable scratch but retains capacity and still allocates result/per-layer collections and returned hits. This phase did not redesign or declare those APIs stable. TurboVec supports append/removal and persistence, but its slot movement after removal means it cannot directly supply VectorForge's stable logical identity. Historical index sharing and versioned persistence remain untested.

## Verification and remaining work

Verification on this tree: `cargo fmt --all -- --check` passed; `cargo clippy --all-targets --locked --target-dir target --jobs 4 -- -D warnings` passed; `cargo test --locked --target-dir target --jobs 4` passed 201 unit, 45 integration/harness, and 3 doc tests (249 total); `cargo build --locked --target-dir target --jobs 4` passed; and `cargo tree --locked` showed only the existing direct `sha2` dependency. `$env:RUSTFLAGS='--cfg vectorforge_public_score'; cargo test --locked --target-dir target --jobs 4` also passed all 249 tests, with a non-fatal dead-code warning for `cosine_from_norms`. The capped-cache targeted regression passed before the full run. No Phase 4 dataset file was written by the experiments. Build and raw benchmark artifacts stayed on D:. No cloud jobs, paid services, new production dependencies, unsafe VectorForge code, persistence changes, commits, pushes, or merges were used.

Remaining before claiming Phase 6 fully complete:

- Finish the inherited Phase 5B export-integrity test matrix (missing companion files, incomplete exports, lengths, parameters, checksums, stale truth, unsupported metrics, and valid reuse).
- Complete Phase 5B's faithful traversal/workspace A–F benchmark matrix at its requested operating points, including topology, score-bit, and counter equivalence.
- Repeat the fresh-process TurboVec measurements at 1k and 10k; those trials currently share one process and show first-build initialization overhead.
- Run a same-machine 50k HNSW/hnswlib comparison only if the existing matching artifacts provide enough hardware/provenance evidence; no 50k graph was rebuilt here.
- Disassemble/profile the portable and native scoring binaries, and evaluate the broader batched scoring alternatives against the exact contract.
- Decide whether the capped cache's modest construction gain is worth carrying the experimental code and telemetry.
- Review TurboVec's dependencies, upstream unsafe implementation, persistence/mutation guarantees, and the versioned-index identity design before any integration.
