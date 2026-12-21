# Ticket 24R Phase 7: matched cloud search and version-aware prototype

## Status

The authorized private GitHub Actions experiment completed on standard `ubuntu-24.04` runners. The full 50,000 × 768 comparison, including exact search, both VectorForge graph sizes, hnswlib, and TurboVec, ran in one matched 41m08s job. All three scalability fixtures ran in a separate successful 43m38s job. Both runs reproduced the Phase 4 primary input checksums. An isolated exact-only confirmation and a recall@1 instrumentation confirmation followed.

The measurements are finite-fixture observations, not a general recall guarantee. TurboVec remains isolated under `benchmarks/phase7/turbovec-adapter`; no production dependency, unsafe VectorForge code, persistence format, or public search API was changed. The prototype below is an in-memory research adapter, not a working database feature.

## Run provenance and environment

- Private repository: `Daudu-Joseph/vectorforge-development`.
- Temporary branch: `bench/phase7-cloud-search-20261215`.
- Matched primary benchmark commit: `923fdbbac2c86a802c9803c42de73895c9ca9648`.
- Matched primary run: `49670397571`, conclusion `success`, elapsed 41m08s. One Ubuntu runner executed exact, VectorForge HNSW M16/M32, hnswlib M16/M32, and all TurboVec primary trials.
- Scalability run: `49655927481`, conclusion `success`, elapsed 43m38s. It completed all three scale fixtures. These results are reported separately from the matched primary comparison.
- Partial first run: `49653869552`, retained and uploaded; its initial timer mistakenly compared elapsed seconds with a minute value. It produced exact and M=16 evidence, then the cutoff skipped remaining work. The timer was corrected and run 2 reused the checksum-verified data and M=16 results, avoiding a second expensive M=16 graph build.
- Exact-only confirmation run: `49667069622`, conclusion `success`, elapsed 56s. Its three timings are superseded by the matched primary exact trials; the artifact remains preserved.
- A routine repository CI workflow also started on the first branch push before the branch-specific skip was in place; its Ubuntu and Windows jobs completed. Later CI matrix jobs were skipped. No paid runner was selected, no budget control or token scope was changed, and no production branch was pushed or merged.
- Billing allowance usage was not queried through the API. The project owner confirmed included allowance was sufficient. No budget changes were made.
- The workflow has a 90-minute job timeout, 80-minute hard deadline, and no automatic rerun configuration. The matched primary run completed in 41m08s; all scale fixtures completed in the separate successful run.

The matched primary `environment.txt` records Ubuntu 24.04 on Azure, AMD EPYC 9V74, 2 visible vCPUs (one core with SMT), 7.75 GiB total RAM, and 6.91 GiB initially available; runtime flags included AVX2 and FMA. rustc/cargo 1.100.1, Python 3.12.3, hnswlib 0.8.0, NumPy 2.1.3. Release builds used Cargo's default optimized release profile (`opt-level=3`), no `RUSTFLAGS`, and two Cargo build jobs. VectorForge exact/HNSW and exact reranking were single-threaded; hnswlib measured 1-thread and 4-thread batch calls; TurboVec ran in fresh processes with Rayon set to 1 and 4. The runner exposed two vCPUs, so four-thread numbers are oversubscribed.

### Input identity

The primary dataset is the unchanged Phase 4 50,000 × 768 raw-dot fixture. The runner regenerated it and matched all expected hashes:

| File | Bytes | SHA-256 |
|---|---:|---|
| `vectors.f32` | 153,600,000 | `0a541c92d7c29ce1cc6d04b9b9e9ca4d2f8c69652878c87c1847433e612f30f2` |
| `queries.f32` | 307,200 | `94f53fb21dc1eac3126b4da9e978e8d295f55ef5871e81eeb5b26bab02d7d588` |
| `exact.u64` | 8,000 | `901b0a7fc40bc25337bed645078db66c5b83579dbc5482d85ac8e9d082e27f99` |

Every exact-search query matched the supplied ordered ground-truth IDs. HNSW and hnswlib were checked against the same IDs. The query matrix, truth, and vector bytes were shared by the implementations in each runner. VectorForge HNSW used M=16/32 and `efConstruction=128`; hnswlib used M=16/32 and `ef_construction=128`; both swept `efSearch` 128, 256, 512, 1024, 2048, and 4096. Each graph was built once per M and reused for all six settings. TurboVec 1.1.2 at pinned commit `c3b043b992290ff223b903046af7f6683768241c` used 4-bit encoding and candidate counts 10, 50, 100, 200, 500, and 1,000, with approximate-only and exact-f64-reranked results. Three fresh encoding/query processes were measured at each of Rayon thread counts 1 and 4.

## Matched primary 50,000 × 768 results

The table selects each method's highest tested recall point, plus TurboVec's 99.9% point. Percentiles are per-query latency distributions over the 100 queries. QPS is measured wall-clock throughput for the full 100-query batch: for exact and HNSW it is the serial batch; for hnswlib the table is one thread; for TurboVec it is the serial sequence of per-query search plus exact rerank. TurboVec's direct batched compressed-search QPS is listed separately below. All methods returned 10 hits for these queries.

| Method/configuration | Build or encode | p50 / p95 | Batch QPS | Recall@1 / @10 | Process peak RSS or graph memory |
|---|---:|---:|---:|---:|---:|
| VectorForge exact f64 | — | 90.21 / 93.03 ms | 10.99 | 100% / 100% | 443.6 MiB peak RSS |
| VectorForge HNSW M16, ef=4096 | 347.101 s | 52.15 / 53.62 ms | 9.57 | 99.0% / 96.6% | 443.6 MiB peak RSS; 12.52 MB graph allocations |
| VectorForge HNSW M32, ef=4096 | 1,450.239 s | 61.32 / 64.02 ms | 8.13 | 100% / 99.9% | 443.6 MiB peak RSS; 18.92 MB graph allocations |
| hnswlib M16, ef=4096 | 65.897 s | 16.77 / 17.44 ms | 59.16 | 96% / 96.3% | 340.0 MiB peak RSS |
| hnswlib M32, ef=4096 | 166.383 s | 19.76 / 20.46 ms | 50.25 | 99% / 99.8% | 346.1 MiB peak RSS |
| TurboVec 4-bit, k=50, exact f64 rerank | 0.418 s median | 2.96 / 3.08 ms | 336.3 | 100% / 93.5–99.9% | 315.2 MiB peak RSS (runtime processes) |
| TurboVec 4-bit, k=100, exact f64 rerank | same index | 3.09 / 3.22 ms | 321.2 | 100% / 97.1–100% | same index/process class |
| TurboVec 4-bit, k=500, exact f64 rerank | same index | 4.81 / 4.94 ms | 207.9 | 100% / 99.9–100% | same index/process class |

Exact/HNSW/hnswlib and TurboVec latency/QPS figures are medians across three measured query trials on one physical VM. Each graph was built once and reused across its six efSearch settings. TurboVec recall@1 and the lower endpoints of its Recall@10 ranges come from a separate three-process confirmation on an Intel Xeon 6975P-C runner using byte-identical inputs; the upper endpoints come from the matched AMD primary run. TurboVec's first matched-run adapter version reported only recall@10, so recall@1 is not available for that VM. The exact-only confirmation data is retained separately but excluded from the matched figures.

The VectorForge M16 graph had topology SHA-256 `7befbf7790dece0fbe3ba5382d2bf4171c4c348836e340c8d5028322639adcbf`; M32 topology was `f926bf94e840fea098889cf25537759f2a9000669bb919df837faa86c11080da`. The graph build counters were 365,431,839 score evaluations / 7,638,204 expansions for M16, and 1,654,379,133 / 7,155,494 for M32. At ef=4096, HNSW M16 averaged 40,930 query score evaluations / 4,103 expansions and M32 averaged 48,182 / 4,102. Exact scanned 5,000,000 rows over 100 queries. hnswlib does not expose compatible score/expansion counters in this adapter. All measured HNSW settings returned exactly 10 hits. Result digests were stable across three query trials; the instrumented search was checked against the public search IDs and public sequential-f64 score bits.

All measurements in this matched primary table ran on the same AMD EPYC 9V74 VM with identical primary inputs. The earlier Intel partial run is retained as a separate artifact and does not contribute to this table.

The VectorForge graph builds took 5.27× (M16) and 8.72× (M32) the corresponding hnswlib build times here. TurboVec's median 0.418 s encode/prepare was far shorter than either graph build, with the caveat that it creates a compressed flat candidate index rather than a graph. Exact scanning had no index construction cost. These differences are specific to the implementation versions and runner.

At the requested 99% recall@10 / under-10-ms median target, k=500 is the conservative measured TurboVec setting: it reached 100% on the matched AMD trials and 99.9% on all three Intel confirmation encodings, at 4.81 ms matched p50 and 4.94 ms p95. The faster k=50 and k=100 settings were less stable across those runs: Recall@10 fell from 99.9% / 100% on the matched AMD VM to 93.5% / 97.1% on the Intel confirmation. Use k=500 for the conservative comparison, not the best-looking single run. At k=500, median latency was 94.7% lower (18.7× faster) than exact f64 at 100% matched-run recall, 92.2% lower than VectorForge HNSW M32 at 99.9%, and 75.7% lower than hnswlib M32 at 99.8%. hnswlib M32 reached 99.8% but took 19.76 ms. HNSW M16 did not reach 99% recall@10 at ef≤4096. Exact search remains the accuracy reference and took 90.21 ms median.

TurboVec's direct 100-query batch API throughput at k=50 was approximately 1,188 queries/s with one Rayon thread and 1,285 with four; these figures time batched compressed search without per-query exact reranking. At k=100 the respective batch QPS were 1,077 and 1,191. hnswlib's 4-thread M32/ef4096 batch reached a median 72.5 QPS versus 50.2 at one thread. TurboVec k=50 serial search-plus-rerank throughput was 336.3 queries/s at one thread and 330.2 at four. The four-thread configuration did not improve this per-query path on a two-vCPU runner. The recall confirmation's approximate-only Recall@1/Recall@10 was 81.0%/81.7% at k=50 and 81.0%/83.1% at k=100. Reranking recovered top-1 to 100%; top-10 recall depended on candidate count and encoding run. At k=500, the matched run reranked 50,000 scores for its 100 queries and the independent confirmation observed 99.9% Recall@10; k=100 reranked 10,000. TurboVec does not expose internal score-evaluation or expansion counters.

The primary compressed index serialized to 20,233,188 bytes, about 7.6× smaller than the 153.6 MB raw matrix. Runtime RSS for repeated single-thread TurboVec processes was 315–316 MiB; the first trial including Cargo compilation peaked at 496 MiB and is excluded from the runtime figure. hnswlib's Python binding did not expose serialized size in this experiment; its peak RSS is recorded. VectorForge exposes in-memory graph accounting, not a serialized HNSW index format.

The full six-setting sweeps, three-trial samples, returned-count fields, latency samples, build counters, RSS, and summary CSVs are in the raw artifacts on D: (locations below). hnswlib 4-thread batch QPS is recorded alongside the single-thread numbers; it improved M32/ef4096 batch throughput to a median 72.5 QPS on this runner but does not alter the single-query latency distribution.

## Additional scalability observations

These generated fixtures are deterministic for this benchmark revision. Exact f64 produced and verified their ground truth before the methods were compared. TurboVec was encoded once per scale fixture; unlike the primary 50k case, these scale encoding times are single observations.

| Workload | Exact f64 p50 / p95, QPS | hnswlib M16 ef=4096 p50 / p95, recall@10 | TurboVec 4-bit + exact rerank | Turbo serialized size | Turbo process peak RSS |
|---|---:|---:|---:|---:|---:|
| 10k × 768 clustered (128 clusters) | 15.69 / 16.06 ms, 63.45; 90.9 MiB RSS | build 1.56 s; 2.21 / 2.38 ms, 85.0%; 95.4 MiB RSS | encode 0.168 s; k=500: 1.76 / 1.84 ms, 100%; 562 serial QPS; 68.8 MiB RSS | 4.71 MB | 68.8 MiB |
| 100k × 768 spread | 160.25 / 166.68 ms, 6.20; 884.3 MiB RSS | build 127.67 s; 19.14 / 19.89 ms, 85.5%; 644.9 MiB RSS | encode 0.690 s; k=50: 5.44 / 5.80 ms, 100%; 180.8 serial QPS; 627.0 MiB RSS | 39.64 MB | 627.0 MiB |
| 250k × 768 spread | 403.88 / 417.76 ms, 2.45; 2,210.2 MiB RSS | build 358.34 s; 25.08 / 26.32 ms, 60.0%; 1,559.6 MiB RSS | encode 1.569 s; k=100: 13.53 / 13.73 ms, 100%; 73.2 serial QPS; 1,562 MiB RSS | 97.83 MB | 1,562 MiB |

The 10k clustered fixture required k=500 to reach full recall; k=200 returned 99.5%. The 100k spread fixture reached full recall with k=50. The 250k fixture reached 99.9% with k=50 and 100% with k=100, but its median exceeded the provisional 10 ms target. Exact f64 evaluated 1 million, 10 million, and 25 million row scores per 100-query batch, respectively, and remained the 100% recall reference; its median rose from 15.7 ms to 403.9 ms. TurboVec's exact reranker evaluated 50,000 scores at 10k/k500, 5,000 at 100k/k50, and 10,000 at 250k/k100. hnswlib does not expose comparable counters. The selected hnswlib operating point is the highest tested ef; its recall fell on the larger spread sets. No expensive VectorForge HNSW graph was built for these scale fixtures.

Scale SHA-256 triplets (vectors / queries / exact truth):

- 10k clustered: `eb80ba4031c5f0c9e6a1f540ecc0bbaea0ddd8566ed9c85eaa808965523db98a` / `d029057240f253cc8fecf6ca56873f224a3f65cf011fb3f792e42f7ad001349a` / `a3f516c6748dced142a061e3a30493f4f116d9e5f1ffda23208d63ed260f2991`.
- 100k spread: `d3013e08641180d9fb8cdd43eefa08d456cf2c91e267be0124317f25e12d75f3` / `8fea7d9e719cb27f24260066476eb405cf9672f0ee92f13c3fdea5d72e0c9dda` / `7867a8c477041ee84a7e3ff6fcbf99226d44444718e81c29b981f2066cc30677`.
- 250k spread: `1333481668f1c4cc512112f4f2ab8c2b3c786ed3ce22ce59ebad3bdc5ad616a0` / `fb8ae07145291af11c981fd1f75e5450385a81c5f385c472914c00dff628f06e` / `d39d36f11225e922632c623d70c54560a315aee6ef8f2b229aadf3dc6a2e0f77`.

## Version-aware compressed-search prototype

The isolated prototype is `benchmarks/phase7/turbovec-adapter/src/versioned.rs`. It uses VectorForge's existing `ContentId` hash over canonical vector bits, one append-only TurboVec slot per distinct `ContentId`, a reverse slot-to-content mapping, an exact payload map, and one complete logical-id-to-content membership map per named snapshot. Duplicate logical rows with identical vector bits point to one compressed row and fan out to their separate logical IDs on search. New versions copy membership, then apply append/delete/replace changes. Old snapshots remain addressable and are not mutated. Search chooses compressed candidates, filters against the selected snapshot, scores original vectors in the existing sequential f64 order, and orders equal scores by logical ID.

The adapter has three passing tests: history through append/delete/replace matches a freshly built exact `Collection` including score bits; duplicate logical IDs share a compressed representation and both return; and an invalid change batch does not publish a partial named snapshot. Content identities for positive and negative zero remain distinct through VectorForge's established `ContentId` contract. The index currently retains content rows after all latest versions stop referencing them; this safely preserves historical snapshots but has no retention or physical compaction policy. No snapshot bytes are persisted, and this prototype only covers raw dot product. TurboVec requires dimensions divisible by eight and uses its own upstream unsafe SIMD code; the pinned crate is MIT-licensed and brings Rayon, ordered-float, rand, rand_chacha, statrs, and their transitive graph. It remains outside the production dependency tree. TurboVec slot reuse/removal, corruption recovery, persistent identity binding, and production dependency/safety review remain prerequisites before integration.

Recommended architecture: retain immutable VectorForge payloads and exact scan as the correctness oracle; attach a derived compressed index snapshot to a specific immutable version/mapping identity; map each unique `ContentId` to one compressed row while keeping stable logical IDs in a version-specific membership table; exact-rescore candidates against canonical f32 payloads using VectorForge's f64 scoring contract; and keep index snapshots rebuildable without rewriting payloads. Index reuse must key on the exact ordered content and logical membership identity. Historical manifests remain authoritative for membership. Start with immutable snapshots; define deletion, retention, index invalidation, and recovery before any mutable production index or persistent-format work.

## Raw artifacts and verification

The requested local artifact root is `[local path redacted]`:

- Successful matched primary artifact: `run-49670397571`.
- Successful scalability artifact: `run-49655927481`.
- Three-process TurboVec recall@1/encoding confirmation artifact: `run-49678731112`.
- Preserved partial first-run artifact: `run-49653869552`.
- Three-trial exact confirmation artifact: `run-49667069622`.
- Environment and full raw CSV/log/RSS files are under each run's `environment.txt` and `results/` directories.
- The original Phase 4 source dataset remains unchanged; the cloud fixture was regenerated and checksum-matched.
- The recall-confirmation workflow uploaded its generated input copy and release `target/` tree along with the compact CSV/log evidence. Those raw results are on D:. Removing the generated `target/` directory from the downloaded artifact was blocked by D: file ACLs (`Access is denied`); the directory was left intact. This cleanup limitation does not affect the source repo or benchmark results.

The benchmark binaries and adapter are release builds with `--locked`; no new production dependency was added. Local Phase 7 preflight and root tests/checks from the prior phase are recorded in the Phase 6 note. Current checks on this tree: root and adapter `cargo fmt --all -- --check` passed; root `cargo clippy --all-targets --locked --jobs 4 -- -D warnings` passed; root `cargo test --locked --jobs 4` passed 201 unit + 45 integration/harness + 3 doc tests (249 total); root `cargo build --locked --jobs 4` passed; and `cargo tree --locked -e normal` shows only the pre-existing direct `sha2` dependency. With `RUSTFLAGS='--cfg vectorforge_public_score'` and `RUST_MIN_STACK=16777216`, the root test suite also passed all 249 tests; its only warning was the existing unused `cosine_from_norms`. The adapter's `cargo test --offline --locked --jobs 4` passed all 3 version-aware prototype tests, adapter `cargo clippy --offline --locked --lib -- -D warnings` passed, and `cargo build --release --locked --jobs 4` passed. The requested D: target directory was inaccessible locally (`Access is denied` on `.cargo-build-lock`); the adapter checks therefore used the isolated adapter's local default target, which was cleaned after verification. The root production source is unchanged by the prototype.

The hnswlib adapter did not expose serialized size or compatible internal score/expansion counters; no values are inferred for those fields. TurboVec search likewise does not expose internal scoring counters. The initial exact-only confirmation did not record CPU details, but its figures are superseded by the exact rows from matched run `49670397571`. All primary latency comparisons are from one physical runner. TurboVec Recall@1 and encoding stability were measured in confirmation run `49678731112` on a second standard runner (Intel Xeon 6975P-C); the data hashes match, and its three fresh encodings reproduced identical recall results. Recall differed between the two runner groups; the reason was not isolated. Treat k=500 as the conservative observed point; no general recall guarantee is established.
