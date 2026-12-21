# Known limitations

VectorForge 0.1.0 is an experimental Rust library. It is not certified as a production database and has not been publicly released.

## Implemented capabilities

The crate provides exact in-memory search, single-collection files, packed collection storage, SHA-256 content identity, immutable object segments and manifests, named versions, historical exact search, and an optional TurboVec-derived candidate path followed by canonical `f64` reranking. The public search policies are explicit. Fast and Standard use finite candidate budgets; ForgePrecision uses an exhaustive compressed shortlist of a configured size; ForgeExact scans all eligible rows. Reranking cannot recover a true neighbor omitted by candidate selection.

HNSW remains in the source tree for compatibility and history. Native immutable segmented compressed search and isolated Phase 7 SIMD/staged scorers remain research. `ForgeAdaptive` is feature-gated. `ForgeRouter` is not implemented. Canonical ObjectStore and VersionStore records remain authoritative; derived indexes are rebuildable.

## Search and benchmark limits

Measured recall depends on fixture, query set, search mode, and candidate budget. The final 50,000 × 768 generated matrix reached 1.000 recall in spread for all policies, but Fast-200 reached 0.839 on clustered and 0.599 on near-duplicate data. ForgePrecision-2000 and -3000 measured 1.000 in those three fixture groups. These observations do not establish universal recall.

The final benchmark run used one AMD EPYC 7763 Linux runner. It recorded CPU feature classification, not actual runtime-kernel entry. Native planes reconstruction passed on an earlier Intel Xeon Platinum 8573C runner. The data does not establish broad cross-vendor consistency. Synthetic vectors and one transformed GloVe subset do not represent all real embedding distributions.

The exact API's score contract evaluates all rows under widened finite-precision `f64` arithmetic. It is the correctness reference for its collection, not infinite real arithmetic. HNSW measurements did not meet the project's earlier paired accuracy/latency target on the main spread and clustered cases.

## Storage and safety limits

Process interruption tests do not prove power-loss durability. Directory-entry sync support varies by operating system and filesystem. Direct object retrieval verifies the selected object; it does not necessarily detect corruption elsewhere in the containing segment. Content ids are not authentication. There is no approved garbage-collection retention model or multi-writer protocol.

The VectorForge crate itself adds no `unsafe` code. Its internally maintained TurboVec crate retains upstream SIMD unsafe code. The line-by-line review is in [`simd-safety-public-alpha.md`](simd-safety-public-alpha.md). Run 50558249380 passed instrumented AddressSanitizer tests, Miri scalar contracts, Linux/Windows integrated checks, ARM64 NEON tests, durability/corruption suites, and large-memory tests. Miri did not validate SIMD instructions. See the per-job counts and failures in [`VALIDATION.md`](VALIDATION.md). The all-features library job in that run still had two failures; later run 50676900267 passed 229 library tests and five doctests.

The original k=7149 parallel collector failure remains historically unexplained. A missing synchronization around a shared test fallback flag is plausible but not confirmed as the old cause. Later passes are evidence about their tested executions only.

## Release status

Run 50676900267 passed the final library, doctest, and supported native reconstruction checks but stopped benchmark acceptance at CSV parsing. Run 50678640229 passed the corrected smoke and all 78 matrix rows. This supports experimental public-release preparation after maintainer review. It does not establish production certification, universal recall, guaranteed performance, cross-vendor consistency, power-loss durability, or scientific superiority over every existing vector database.
