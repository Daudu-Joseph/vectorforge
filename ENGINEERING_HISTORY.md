# Engineering history

The motivation was the anticipated growth of AI applications and the increasing role of vector retrieval in application infrastructure. VectorForge was developed as an embeddable Rust library so application developers could integrate vector storage and search without maintaining an entire database engine. The project began with exact search, then added durable storage, immutable versions, historical retrieval, and caller-selected approximate search policies.

## Exact search and score semantics

The initial implementation used one Rust crate, a fixed-dimension collection, and a full scan. Vectors are stored as `f32`; operands widen to `f64` before arithmetic. Dot product is:

```text
dot(q, x) = Σᵢ f64(qᵢ) · f64(xᵢ)
```

Squared Euclidean distance is:

```text
d²(q, x) = Σᵢ (f64(qᵢ) − f64(xᵢ))²
```

Cosine similarity uses the widened dot product and norms. Results follow the metric direction, with ties ordered by logical `u64` id. This is the finite-precision contract for exact search and the oracle for later candidate-search experiments. The initial release-build baseline measures this scan on generated data and does not compare it with another database.

## Durable storage and content identity

Collection persistence writes through a temporary path and publishes by rename. Process interruption tests cover the tested publication states; they do not establish sudden power-loss durability or every filesystem's metadata behavior.

`ContentId` separates a caller's logical id from the identity of vector bytes. SHA-256 operates on a versioned canonical sequence: the `VFID` tag, format version, dimension, and little-endian `f32` bit patterns. This makes identical vector bits addressable across records and versions. It does not provide model provenance, document identity, authentication, or whole-file integrity. The byte layout is specified in [`content-identity-v1.md`](docs/specs/content-identity-v1.md).

Packed collection version 1 stores each distinct vector bit pattern once while keeping every logical id. Its size is `28 + U × (32 + 4D) + N × 12`, compared with `20 + N × (8 + 4D)` for ordinary version 1. This can save space when duplicate payloads are common and vectors are wide; unique vectors or low dimensions can increase file size. Loading expands records into ordinary rows, preserving search behavior.

## Immutable versions and historical retrieval

Packed files deduplicate only within one snapshot. Immutable object segments and manifests allow versions to share content across snapshots. A segment stores content ids and payloads; a manifest maps logical ids to content ids. Publishing a named version makes its manifest immutable. Resolving a version verifies references and reconstructs a collection for exact historical search.

In one generated 50,000-row, dimension-768, ten-version history, changing 5% per version produced 72,500 unique objects. Shared storage used 245,041,136 bytes versus 1,540,000,200 bytes for ten ordinary files, an 84.09% reduction. Replacing every row in each version made shared metadata 2.08% larger than ten ordinary snapshots. These are generated workloads, not observed application histories.

Direct object lookup reduces bytes read, but historical exact search still scans the resolved matrix. Prepared historical search avoids repeated resolve/read work by keeping a collection in caller memory; it does not accelerate the score loop. Disk-backed and prepared measurements therefore remain separate. Automatic cache management and garbage collection were not added because no retention rule was defined.

## HNSW evaluation

The implementation added a layered proximity graph with `M`, `efConstruction`, and `efSearch` controls. The method follows the design described by [Malkov and Yashunin](https://ieeexplore.ieee.org/abstract/document/8594636/); implementation decisions and limitations are recorded in [Milestone 06](docs/research/milestone-06-hnsw.md).

On one 50,000-row spread fixture, increasing `efSearch` from 256 to 1,024 raised recall@10 from 28.4% to 70.3% while median latency rose from 7.75 ms to 25.5 ms. A separate clustered run had a disconnected graph. Increasing graph width improved connectivity and recall while increasing construction and memory costs. These results are bounded to their fixtures and machines. HNSW remains in the tree for history and compatibility; active optimization work moved toward a compressed candidate engine already available upstream.

## TurboQuant research and TurboVec integration

[TurboQuant](https://arxiv.org/abs/2504.19874) analyzes randomized orthogonal rotation followed by scalar quantization. In simplified notation, a vector is rotated by an orthogonal transform `R`, quantized as `Q(Rx)`, and approximated in the original space as `RᵀQ(Rx)`. Its reconstruction-MSE estimator and residual-corrected inner-product estimator have different score distributions. [QJL](https://arxiv.org/abs/2406.03482) studies a one-bit residual sketch; [RaBitQ](https://arxiv.org/abs/2405.12497) and [Practical and Asymptotically Optimal Quantization](https://arxiv.org/abs/2409.09913) provide related quantization approaches examined in Phase 7.

TurboVec 1.1.2 is pinned at revision `c3b043b992290ff223b903046af7f6683768241c` and maintained under `crates/turbovec`. Its implementation uses deterministic block-Hadamard rotation, stored vector norms, and Lloyd through Max scalar codebooks; it is not a line-by-line implementation of TurboQuant's product estimator. The crate retains its MIT license and upstream copyright. The VectorForge integration supplies an adapter and policy boundary around compressed candidate search, canonical content/version storage, exact `f64` reranking, and rebuildable derived indexes.

Candidate generation is approximate. Exact reranking can correct scores and order among candidates that arrive, but cannot recover a true neighbour omitted by the earlier stage. Quantized score comparisons therefore remain separate from the canonical `f64` oracle.

## SIMD, staging, and candidate collection

Phases 7C and 7D tested isolated scalar, AVX2, AVX-512, and VNNI scoring paths. Integer accumulation, bias correction, quantization, and float conversion have distinct contracts. CPU feature classification does not establish which runtime kernel was entered.

Phases 7E and 7F tested multiple scoring stages and selective exact refinement. An approximate first stage can prune a true neighbour before exact scoring. Larger canonical shortlists restored recall on selected synthetic fixtures, sometimes above the early latency target. Native immutable segmented compressed search was explored as an alternative layout and is retired from active production development; its results remain in the research archive.

The shared score scan costs `O(nd)` for `n` eligible rows and dimension `d`. The production collector keeps a `k`-entry heap, but replacement rescans all `k` slots; `R` replacements therefore add `O(Rk)`, worst-case `O(nk)`. Each of `r` parallel ranges retains a heap, so scratch is `O(rk)`. The buffered research collector keeps `2k` entries, rejects under-threshold lanes in `O(1)`, and compacts to the best `k` with selection; expected collector cost is `O(n)` plus a final `O(k log k)` sort, with `O(2rk)` scratch.

A 50,000 × 768 clustered AVX2 profile measured about 152 ms for the heap and 5.8 ms for the buffer at budget 8,000, with candidate set, order, and scores matching on eight queries. This remains research evidence; production uses the heap collector.

## Search policies

The caller selects Fast, Standard, ForgePrecision, or ForgeExact. Fast and Standard use fixed candidate budgets of 200 and 500. ForgePrecision runs the configured exhaustive compressed shortlist and reranks its selected candidates; size 3,000 was selected as a high-recall default on measured fixtures. ForgeExact scans canonical rows. ForgeSearch names the TurboVec-derived engine, ForgeStore the content-addressed storage layer, and ForgeHistory the historical search layer. `ForgeAdaptive` remains feature-gated. `ForgeRouter` is reserved and unimplemented; the library does not infer a policy from the query.

## Failures and validation

The 50,000-row, k=10 failure reproduced under normal dispatch and forced VNNI. Forced scalar, AVX2, and AVX-512 LUT runs passed. A separate unpruned score-reference replay had zero score mismatches, but it did not establish that the filtered failing execution scored and retained every eligible row correctly. Later investigation showed the observed omission was consistent with staged approximation; the corrected exhaustive collector test passed. The trace did not establish a VNNI-specific production defect.

The original k=7149 collector failure appeared in the full parallel library suite and passed in later focused and full validation runs. A test that temporarily changed a global fallback flag had a synchronization omission, making shared-state interference plausible. The historical cause remains unconfirmed. Original failure arrays and assertions remain preserved.

A two-worker trace test failed because its instrumentation expected stages that the Rayon execution path did not emit. One-worker and exhaustive collector tests passed. The trace used a process-wide mutex; available evidence did not support per-worker trace isolation as the cause. This was a diagnostic contract failure, not evidence of another algorithm defect.

The first final benchmark attempt passed library, doctest, native reconstruction, and smoke execution, then failed CSV validation because a comma in a cache-observation field was unquoted. CSV output was changed to quote every field, with regression checks for delimiters, quotes, and embedded line breaks. The next benchmark run passed smoke and full-matrix validation. Run details are in the [failure register](FAILURE_REGISTER.md).

Run 50676900267 at `a955eb97ea05c427e7cbaf6ddeec019b751eacba` passed 229 all-features release library tests, with zero failures and one ignored test; five doctests passed; native planes reconstruction ran on Intel Xeon Platinum 8573C. The benchmark job failed CSV validation and did not complete its full matrix.

Run 50678640229 completed a 28-row smoke check and all 78 matrix rows on a two-vCPU AMD EPYC 7763 Azure Linux x64 runner. Three measured rounds cover 50,000 × 768 generated spread, clustered, near-duplicate, prepared-history, and disk-history fixtures. Fast-200 and Standard-500 measured recall of 0.839 and 0.972 on clustered data, and 0.599 and 0.706 on near-duplicate data. ForgePrecision-2000 and ForgePrecision-3000 measured 1.000 on those rows. These are fixture-level observations, not guarantees. The final artifact includes latency percentiles, throughput, index-build time, storage sizes, memory, hardware, and hashes.

The final CSV records CPU feature classification but not actual runtime-kernel entry. It represents one vendor and one cloud runner. Linux, Windows, ARM64, Miri, sanitizer, and Intel planes results are summarized in [`docs/VALIDATION.md`](docs/VALIDATION.md). Unavailable or unexecuted paths are not counted as passes.

## Engineering lessons and limits

The project contribution is the integrated Rust library architecture: exact score semantics, canonical bit identity, immutable segment and manifest storage, historical retrieval, optional compressed candidate search, exact reranking, and caller-visible policies with explicit limits.

The investigations show the value of explicit test-state isolation, diagnostic observability for parallel paths, and stable artifact schemas. Runtime-kernel observations must remain separate from CPU capability classification.

VectorForge remains experimental. Real-embedding coverage is limited, broad cross-vendor consistency is not established, power-loss durability is unproven, automatic routing is absent, and these runs do not establish a universal accuracy or speed guarantee.

## Branch snapshot

This snapshot was taken at documentation checkpoint `e6edd44a178fec19a800e55d1236e9000fbac98c`. It lists all local branch refs and their tips at that moment. Remote-tracking refs mirror these names and sometimes lag a registration/trigger commit; they are not counted as extra independent branches. Branch names are historical pointers, not claims that every branch is still active.

Local branch refs: **34**. The accepted branch is `research/advanced-search-20261218`. The current `main` ref is listed for orientation; this documentation does not modify it.

| Branch | Tip | Tip subject |
| --- | --- | --- |
| `bench/hnsw-headline-phase4` | `8cc9bb664d8e10349b8077c1307dd287cddbe1e8` | Measure the headline HNSW workload with the accepted scoring path. |
| `bench/hnsw-linux-pilot` | `bbe007df9e7580075bcd8fc9dec4dc85a562bb00` | docs: record the HNSW benchmark measurements |
| `bench/phase7-cloud-search-20261215` | `195ed29d7ee3c04a4d07181aefe429486d47ab35` | docs: report matched Phase 7 cloud results |
| `bench/phase8-cloud-20261216` | `91b623a6631c2148f55f1cb95b1b8c454bf8ee0b` | Integrate pinned TurboVec production boundary |
| `bench/phase8-search-architecture-20261216` | `195ed29d7ee3c04a4d07181aefe429486d47ab35` | docs: report matched Phase 7 cloud results |
| `checkpoint/production-integration-20261217` | `91b623a6631c2148f55f1cb95b1b8c454bf8ee0b` | Integrate pinned TurboVec production boundary |
| `feat/baseline-benchmark` | `08e2b767e1c36b3857807ad4f276ee4615fb2d51` | bench: establish reproducible exact-search performance baseline |
| `feat/binary-storage-format` | `1a05df59d3b202a7acde790e6cd5921bcb1c3ea2` | feat: implement portable binary collection encoding and decoding |
| `feat/collection-manifests` | `d454cfb412a88eb5f2a375a6f630e92024e99e9b` | feat: implement collection manifests and stable content references |
| `feat/content-identity` | `e512792ee3bacd9c258f1bc335c38d1b3500d24c` | feat: implement stable SHA-256 vector content identities |
| `feat/crash-recovery-tests` | `cb519e9c23c3081ebdadefd1b699c23dfb987f16` | test: keep the directory-sync probe on Windows builds |
| `feat/cross-version-benchmarks` | `b621ae91b50e7548e6dd9795d2d7403e4f4bca48` | bench: validate cross-version vector storage efficiency |
| `feat/deduplication-benchmarks` | `c95c7f615320f122af4b7bf118146e38c8504789` | bench: measure packed vector deduplication and storage trade-offs |
| `feat/efficient-object-retrieval` | `aaa3d0129694aca4e05ea2e93a7c56182e6ccfb4` | perf: implement direct object retrieval and grouped verification |
| `feat/exact-search` | `f8c90565965006c50f10feb483c42cba56601e50` | feat: implement exact nearest-neighbour vector search |
| `feat/file-persistence` | `c9548468afcfed054f237a46ed730a62f77dc871` | feat: implement collection file persistence and safe replacement |
| `feat/historical-exact-search` | `2d8bac65c16a34c65b9198312ed1b0097262453e` | feat: implement historical exact search and prepared collections |
| `feat/historical-retrieval-benchmarks` | `3bfbc7d5f4db37cb730cb824506dcb830aff1521` | bench: evaluate historical retrieval and object reuse performance |
| `feat/hnsw-approximate-search` | `f72daeaa26c90e4710a0dc092888cf117e8f33bf` | feat: implement HNSW approximate nearest-neighbour search |
| `feat/hnsw-distance-foundations` | `20464869d98682fdba227e6f348643cca900ec0e` | docs: propose the unconnected HNSW graph layout |
| `feat/hnsw-graph-construction` | `c3a39dea3f5f4253b838af8b9c7054b3daaa505a` | feat: implement HNSW graph construction and neighbour selection |
| `feat/hnsw-graph-foundations` | `ff56e52e5e16e4e83beeb0e84c06b8d0e9df7c3c` | feat: implement deterministic HNSW graph layout and hierarchical levels |
| `feat/hnsw-performance-benchmarks` | `1a694775debce185c4dc67615844b381bb2f6417` | bench: evaluate HNSW recall, latency and graph connectivity |
| `feat/immutable-named-versions` | `3ce40e7e2c6b1a4371e814d31cafe76752b9f3ee` | feat: implement immutable named collection versions |
| `feat/incremental-index-foundations` | `bde4829a3ae4477cb69530f83fdfc930d62ab564` | feat: detect manifest changes by logical id and content id |
| `feat/packed-object-storage` | `130ff393a7ca932f91176fddf2df34200171cecb` | feat: implement packed content-addressed vector storage |
| `feat/shared-object-segments` | `b1ab454401737bfa9d62e036ea4e76e17546240d` | feat: implement persistent shared immutable vector segments |
| `feat/vector-collection` | `a48aeb4924b0591796182d07e380ed143c387d19` | feat: implement in-memory vector collections and insertion |
| `feat/vector-math` | `a76304bf5e82b60469d5fd98749d10443d7d7b96` | feat: implement vector similarity and distance metrics |
| `fix/hnsw-connectivity-and-search-quality` | `7485969d0b38fbfd0d38a6e733938b6aff5eeb2c` | fix: record why HNSW can leave a new node with no incoming edge |
| `integrate/internal-turbovec-20261218` | `d0f31b10ef6f5e40e476d9bc4f64ff7dea3a99cf` | feat: integrate the internally maintained TurboVec engine |
| `main` | `b8b3880cb8cdf72ebb402b212c7903a52fdf120a` | Merge pull request #21 from Daudu-Joseph/feat/hnsw-approximate-search |
| `research/advanced-search-20261218` | `e6edd44a178fec19a800e55d1236e9000fbac98c` | Quote benchmark CSV fields consistently |
| `research/native-compressed-20261217` | `ffab366150683378b835412af3818d4a274fbe41` | docs: close phase 5 native compressed-search research |

The all-ref commit count includes branch history and two retained local backup commits. The accepted research branch itself has 116 reachable commits; five additional commits belong to the alternate HNSW research line. The total across local refs is 123. The [validation record](docs/VALIDATION.md) describes the repository inventory boundary.
