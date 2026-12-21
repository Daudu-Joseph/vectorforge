# Ticket 24R Phase 8: search architecture and version-aware acceleration

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](../benchmarks/run-50678640229/README.md).

## Status

This note records the Phase 8A investigation, approved Phase 8B implementation and validation, the experimental Phase 8C/8D adapter, and the production-integration checkpoint that followed. The historical Phase 8C/8D measurements were isolated in the benchmark adapter; the current root crate now exposes a pinned optional-by-feature TurboVec API without changing canonical storage formats. This does not close Phase 5B, Phase 6, or the incremental-index tickets.

The Phase 8A source review is complete. CPU sampling profiles and controlled cross-CPU reproduction remain open; the Phase 7 records are insufficient to identify the cause of the AMD/Intel recall difference. Phase 8B's required local checks, membership-mask fixture, and repeatable diagnostic trace validation passed on 2026-12-16. The detailed evidence and one adapter trace defect found and corrected during validation are recorded below.

## Repository state and inherited work

The current branch is `bench/phase8-search-architecture-20261216`, created at `195ed29` (`docs: report matched Phase 7 cloud results`). Its parent/base remains the Phase 7 cloud branch at that commit. `HEAD` is still `195ed29`; no commit, push, merge, reset, stash, clean, or cherry-pick occurred. The package is still an in-progress Rust library, not a complete database product.

Git verification found local `main` at `b8b3880`; `origin/main` is `d436879`, four commits ahead of local `main`. The Phase 8 branch descends from `origin/main`. `git diff --stat main...HEAD` reports 36 Phase 7 and inherited files changed (9,712 insertions, 130 deletions), including benchmark workflows, experiments, docs, and HNSW/source changes. These are branch-only work; this Phase 8 task did not merge or publish them.

The earlier `fix/hnsw-connectivity-and-search-quality` branch remains at `7485969`, with merge base `bde4829` against the Phase 8 branch. Its experimental `keep_one_in_edge` implementation is present in current `src/hnsw.rs`. `stash@{0}` (`phase7-tracked-backup`) is also still present and has parent `7485969`; `git diff --quiet refs/stash HEAD -- src/hnsw.rs src/lib.rs` returned 0. The accepted scoring source (`score_stored`, sequential f64 public scoring, and HNSW score caching) is present. No accepted implementation or backup was discarded. The separate fix branch is preserved and was not merged as history.

The current implementation has a public exact `Collection::search`, an approximate borrowed HNSW graph, content-addressed immutable object segments, complete immutable manifests, named versions, and exact historical search. A manifest resolve reads and verifies payloads, then copies every logical row into a new row-major `Collection`. A duplicate `ContentId` can therefore be stored once on disk but is repeated in the resolved matrix for each logical id. `VersionStore::prepare_version` returns an owned, detached copy; `search_version` resolves and scans on each call. Version names have no parent/branch semantics, and the storage docs assume one writer. There is no cache, concurrent snapshot publisher, garbage collector, or derived-index lifecycle.

Inherited incomplete work remains open:

- Phase 5B is explicitly marked incomplete in `ticket-24-hnsw-phase5b.md`. Its export-corruption regression matrix, faithful matched A–F release comparison, full fixture/policy matrix, and clean raw capture remain unfinished. Phase 8 must not silently treat these as passed.
- Phase 6 adds useful TurboVec feasibility, local performance, and bounded pair-cache evidence, but explicitly leaves the same Phase 5B gaps open.
- Ticket 23 distinguishes ordinary incremental maintenance from shared historical index structures. Manifest diffing exists; a mutable, transaction-safe HNSW index, correct deletions, and shared historical graphs are not implemented.
- Phase 7's cloud comparison and the original in-memory versioned TurboVec prototype are documented. That prototype remains isolated under `benchmarks/phase7/turbovec-adapter`; the production-facing root integration is described in the later checkpoint section and deliberately has no retention/compaction policy.

Phase 8 validation was prepared on a dedicated local branch before commit, push, or merge.

## Existing contracts and measured evidence

`Collection::search` validates `k`, query shape and values, scores every logical row with the existing sequential `f64` arithmetic, and sorts by score then logical id. `Hit` exposes the score. This arithmetic and tie order are observable behavior. The full sort and `Vec<Hit>` are allocated even for small `k`; that is a measurable optimization candidate, not yet a demonstrated bottleneck. A selection algorithm may reduce sorting work only if returned IDs and public score bits stay identical.

The HNSW graph borrows a `Collection`, and graph nodes are collection row indexes. It is consequently safe only while that collection remains immutable. Query scratch is reusable through `SearchWorkspace`, but graph search still creates intermediate layer/result vectors and a returned hit vector. The measured cloud run reported for M32/ef=4096 about 48,182 query score evaluations and 4,102 expansions per query; M32 construction scored 1.654 billion pairs and took 1,450.2 seconds on the Phase 7 runner. hnswlib on the same runner built its M32 graph in 166.4 seconds and returned 99.8% recall@10 at 19.76 ms p50, compared with VectorForge HNSW's 99.9% at 61.32 ms. These observations justify profiling construction scoring, graph layout and search allocation/cache behavior. They do not identify a single causal hotspot.

The same Phase 7 runner measured exact f64 at 90.21 ms p50 for 50k × 768, and TurboVec 4-bit with exact reranking at 4.81 ms p50 for 500 candidates. The compressed index was 20,233,188 serialized bytes versus 153,600,000 bytes for the raw f32 matrix, but the measured TurboVec RSS included runtime structures and the retained raw matrix used for reranking. The compressed file size is not a measure of total database memory.

Local Phase 6 and Phase 5B notes contain additional results, but include one-run or incomplete comparisons. Any new speed claim must use current, matched release builds, repeated measurements, and checksummed inputs. A profile should accompany rather than replace those measurements.

## Phase 8B implementation

`src/search.rs` adds a private `SearchBackend<'index, 'collection>` enum with only implemented routes: `Exact(&Collection)` and a borrowed `HnswIndex` plus `ef_search`. `Collection::search` and `HnswIndex::search` use this query-level router. Dispatch occurs once per call, outside row scoring. The enum borrows the existing collection/graph; it neither owns nor copies either object and introduces no self-reference. `HnswIndex::search_with_stats` remains the existing direct instrumentation path.

Each route returns its backend's existing final `Vec<Hit>`. Exact search still uses its prior sequential f64 score and ordering code, and HNSW still calls the same `search_with_stats` path and discards only the counters just as its prior `search` implementation did. There is no common reranker, score conversion, per-vector virtual dispatch, new public API, global lock, or compressed variant. A future compressed backend must produce candidates and apply authoritative VectorForge scoring through a separately implemented path; the enum will not claim to support that before it exists. `VersionStore::search_version` still reaches the exact route through resolved `Collection::search`.

Focused tests were added for exact score bits/tie order and validation precedence, and for HNSW route equivalence with `search_with_stats`. Source diff inspection shows the former HNSW `search` body was exactly a call to `search_with_stats(...).0`; the new route preserves that call. Runtime verification remains blocked as detailed below.

### Isolated membership-mask feasibility implementation

The Phase 7 adapter's `VersionedCompressedIndex` now has `search_masked`. It creates a slot bitmap from the selected immutable version's `ContentId` membership, calls the pinned TurboVec `try_search_with_mask`, exact-rescores candidates, expands one content slot back to all visible logical IDs, and orders equal scores by logical ID. If the candidate budget does not produce enough logical hits, it doubles the budget until enough hits exist or all visible unique payloads have been searched. Reaching the requested count is not treated as exactness; only exhaustive visible-payload scoring guarantees exact top-k.

An adversarial regression fixture is implemented with six logical records/five unique payloads in a sparse historical version and 64 newer, closer vectors. It compares global top-N then membership filtering, masked candidates with adaptive expansion, a version-only compressed index, and exact historical search. It also measures one-budget candidate recall separately from expanded-result recall, checks count and membership, checks duplicate expansion/ties/public score bits, confirms the old version after publishing a deletion/replacement version, and tests the replacement's new score. The test prints candidate/final recall and counts for evidence. This fixture has not run yet because Cargo cannot acquire the configured D: build lock, so no recall figure is claimed.

### Cross-CPU diagnostic instrumentation

The isolated command-line adapter can now emit an encoded-index SHA-256, source/rotation identity, calibration state, dimensions, input hashes, architecture, detected CPU features, compile-time target-feature booleans, Rayon thread setting, and an explicit `upstream_selected_kernel=not_exposed_by_public_api`. Setting `VECTORFORGE_PHASE8_TRACE=1` writes raw per-query candidate slot IDs and approximate f32 score bits, exact-reranked logical IDs and f64 score bits, and ordering digests. Trace writing is disabled by default because it perturbs timing. Runtime kernel dispatch cannot be reported exactly through the pinned public API; source commit plus available CPU features do not prove which kernel ran. The diagnostic source is implemented but is not yet built or exercised.

The adapter adds SHA-256 only to its isolated benchmark package. Root `cargo tree --locked -e normal` still lists only the existing `sha2` direct dependency; no production dependency was introduced. The adapter lockfile already contains sha2 through the VectorForge path dependency; it is now also a direct adapter dependency for trace hashes.

### Verification blocker

Both root and adapter formatting checks passed. Root and adapter dependency-tree commands passed, and the root tree is unchanged. Root tests, Clippy, build, alternate `vectorforge_public_score` tests, adapter tests, adapter Clippy, and adapter release build all failed before compilation when Cargo tried to open `[local path redacted]` (release build: the corresponding `release\\.cargo-build-lock`): `Access is denied. (os error 5)`. No alternate target directory, C: build cache, permission change, or security bypass was attempted, as prohibited by the Phase 8 authorization. Rustfmt parsing succeeded, but it does not substitute for type checking. The Phase 8B implementation and mask experiment remain unverified until D: access is restored through the normal owner-controlled configuration.

## TurboVec source investigation

The local audit checkout at `[local path redacted]` has `turbovec` version 1.1.2 and `.git/HEAD` equal to the requested commit `c3b043b992290ff223b903046af7f6683768241c`. The primary benchmark lockfile independently records that exact Git revision. Source observations below are about this pinned revision, not the moving upstream branch.

### Algorithm and numerical behavior

TurboQuant's paper describes a data-oblivious random orthogonal rotation that makes coordinates amenable to scalar quantization; it also presents QJL residual correction for unbiased inner-product estimation. The pinned TurboVec implementation has a deterministic two-round, globally permuted block-Hadamard rotation, norm scaling, and Lloyd–Max scalar codebooks at 2–4 bits per coordinate. The rotation seed and draw order are frozen because they affect encoded bytes. The 4-bit candidate search used in Phase 7 does not make its approximate ranks exact; VectorForge reranks only the returned candidate subset using canonical f32 payloads and its sequential f64 dot score. Exact reranking cannot recover a true neighbor omitted by candidate selection.

The index is positional: a returned slot is not a stable identity, and `swap_remove` moves the final row into a removed slot. The crate also offers an ID-map wrapper with stable u64 IDs and removal, but that is not VectorForge's `ContentId`/snapshot identity model and does not itself make batches transactional. The lower-level `add` API can panic on malformed values; a VectorForge adapter must validate dimensions, finiteness and magnitude before calling it, and must publish a new built index only after a whole operation succeeds.

The source uses runtime-dispatched x86 SIMD paths, including AVX2 and AVX-512 kernels, and an aarch64 NEON path, with scalar/fallback implementations. The source contains `unsafe` in upstream SIMD and pointer-oriented kernels. This is outside VectorForge's unsafe-code boundary but remains a transitive safety and platform-support dependency. TurboVec requires dimensions divisible by eight; VectorForge currently accepts any valid dimension. A compressed backend therefore needs a recoverable unsupported-dimension result and exact fallback, or a separately approved padding design that is proven to preserve scores and mapping.

TurboVec has batched search, `prepare`, append/removal, and `.tv` serialization APIs. Its API is concurrent-read oriented, but mutations require exclusive `&mut` access. Its persisted index is TurboVec's format, not a VectorForge manifest-bound artifact. Using its writer directly for authoritative VectorForge data would couple recovery and compatibility to a third-party format and would not bind the bytes to a named VectorForge snapshot.

The pinned crate is MIT-licensed. Its declared direct dependencies include Rayon, `ordered-float`, `rand`, `rand_chacha`, and `statrs`, with exact pins protecting some byte-producing math. Direct production integration would add a substantial dependency and transitive build/safety surface to a crate that currently has only its pre-existing direct `sha2` dependency. The production dependency tree should remain unchanged until the maintainer explicitly accepts this trade-off. C/FFI or a native reimplementation is not justified by current evidence.

### AMD/Intel recall difference: evidence and unresolved cause

The primary AMD runner and the Intel confirmation used the same checked vectors, queries and ground-truth SHA-256 values. The Phase 7 note reports 50-candidate reranked recall@10 of 99.9% on the AMD run and 93.5% on the Intel confirmation; at 100 candidates it reports 100% and 97.1%. Three fresh Intel processes reproduced the same recall values. The discrepancy is real for those trial groups.

The retained summaries/logs include recall, latency, process RSS, encoded file size and input hashes. They do **not** include the serialized index SHA-256, per-query approximate candidate IDs/scores, kernel dispatch path, or a digest of approximate result ordering. Equal serialized byte counts do not establish equal encoded contents. The source pins a deterministic rotation and frozen code-producing dependencies, which makes random initialization a weak hypothesis, but the artifacts do not prove cross-CPU encoded-byte equality. CPU-specific SIMD score accumulation and near-tie candidate ordering are plausible hypotheses, not findings. The old Phase 7 evidence cannot distinguish those causes from different encoded bytes or another implementation-path difference.

Resolution requires a small matched diagnostic, not inference from the headline: for each runner, record the hash of the `.tv` bytes, the same pinned source/lockfile/build flags, runtime-dispatch capabilities, candidate ID and approximate-score digests for every query and candidate count, and exact f64 rerank ID/score-bit digests. Compare fresh single-thread builds first, then thread counts; repeat the same artifacts on each runner. If index hashes match but candidate order differs, isolate CPU search kernels with a scalar-forced build and near-tie margins. If index hashes differ, compare encoder intermediate/final bytes and calibration state. Until that experiment runs, the recall cause remains undetermined.

## Version correctness and candidate starvation

The Phase 7 prototype searches one global append-only TurboVec index and then discards candidate contents not present in the requested version. Its `candidate_count` is capped by global physical length, so it can return fewer than `k` hits even when the snapshot has enough records. More seriously, 480 out-of-snapshot entries in the first 500 global candidates can starve the correct 10 version members. Existing tests use `candidate_count == all physical rows`, which proves one exhaustive fixture, not approximate membership correctness.

Duplicate logical rows that share content are represented once in the prototype's compressed index and expanded back to logical IDs. This is a sound space-saving mapping if ranking is performed after expansion: for score ties, logical IDs decide which duplicate records enter `k`. Candidate count must be based on distinct visible content for candidate generation, while the final hit count/rank is by logical row. Requesting `k` unique content IDs is sufficient for at least `k` visible logical rows only in the no-duplicate case; duplicates can satisfy `k` from fewer content IDs. A robust implementation should over-fetch distinct visible contents or continue until it has sufficient exact-scored logical hits, and must not assume one candidate equals one logical hit.

For an immutable backend snapshot, TurboVec's pinned API includes membership-masked search. A mask can exclude nonmembers during candidate selection rather than after taking a global top-N, provided the mask and slot mapping are immutable and bound to the exact snapshot/index generation. This avoids historical nonmember starvation but does not guarantee ANN recall: an approximate search can still miss a member. A per-version index is simpler to reason about but duplicates compressed storage/build work. Progressive expansion can reach exhaustive correctness only when it includes every eligible content row; exact fallback is the clear correctness oracle. The first implementation should prefer version-bound immutable membership masks or version-specific indexes, and never label a heuristic candidate cap as complete.

## Integration options

| Option | Evidence-based benefit | Cost/risk | Assessment |
|---|---|---|---|
| A. Optional direct TurboVec dependency | Fastest route to reproduce the measured compressed scan; keeps engine code upstream | Adds substantial pinned dependency graph, upstream unsafe SIMD, platform/version behavior; slot semantics and index bytes need an adapter; transitive dependency is still in production builds under Cargo features | Keep as an isolated experimental backend until safety, license and dependency review passes |
| B. Pinned audited fork | Can patch deterministic outputs, APIs or performance while retaining TurboVec kernels | Owns upstream rebase/security burden, fork provenance and format compatibility; does not remove unsafe audit or dependency costs | Not justified until an isolated experiment identifies a needed upstream fix |
| C. Native reimplementation | Full control over byte format, dispatch and safety boundary | Recreates complex kernels and format; likely unsafe SIMD requires approval; substantial correctness and maintenance burden; no measured requirement | Reject for now; reconsider only if one specific upstream limitation blocks requirements |
| D. Hybrid exact + HNSW + compressed candidate generation | Keeps exact fallback, existing graph option, and compressed path behind VectorForge identity/version checks | Multiple derived index formats/backends to test; recall still approximate until exhaustive fallback; more config/observability work | Best long-term direction, staged and opt-in; no backend is authoritative data |

Current recommendation: preserve exact search as public correctness reference, keep HNSW as the native graph backend, and prototype TurboVec only behind a private/experimental adapter. Do not select a production TurboVec dependency or fork yet. First resolve cross-CPU determinism, profile native paths, and establish version-aware candidate correctness. This defers a dependency decision until its necessity and operational consequences are measured.

## Proposed backend and snapshot boundary (not yet approved)

Keep `Collection`, `Manifest`, `ObjectStore`, and existing version files authoritative. A derived `PreparedSearchSnapshot` should bind one immutable manifest identity (including dimension, metric and exact membership order) to an immutable backend generation and a logical-id/content/slot mapping. Its index identity should also include backend kind, backend serialization revision, content-identity revision, dimensions/metric, and build parameters. It must never be reused for a different manifest merely because most contents overlap.

Initially expose no new production-facing trait or query DSL. Preserve `Collection::search` and `VersionStore::search_version`; add the smallest internal enum or private interface only when the first alternate backend is approved. Exact scan remains the fallback and oracle. Search backends return logical candidates, after which the canonical payload and public scoring function determine final `Hit` scores/order. Public score bits are tested against the exact path. Approximate backends can return lower recall, but must return truthful completeness/status metadata and must never substitute an approximate score for a public score.

Prepared immutable snapshots are the initial concurrency unit: readers retain an `Arc` to one published snapshot, while a writer builds a separate replacement and atomically swaps the current pointer only after validation and durable publication. Existing named manifests remain resolvable. A failed build or failed publication leaves the previous snapshot usable. The current code has no `ArcSwap` dependency and no concurrent writer protocol; use standard-library `RwLock<Arc<_>>` only if the initial design requires a shared current pointer, and keep lock scope out of the query loop. Multi-writer transactions, named branches and persistent version history remain separate requirements because the current version store assumes one writer and has no parent links.

For candidate starvation, first prototype the pinned TurboVec membership mask against immutable visible unique-content slots. Rebuild a snapshot-specific mask whenever membership changes. If there is no supported membership-aware path, use a version-specific compressed index or exact fallback, not a fixed global top-N followed by filtering. Validate duplicate fan-out, ties, deleted/replaced records, branches and sparse histories with adversarial fixtures.

## Persistence, memory and recovery proposal

Do not modify `VFST`, `VFSG`, `VFML`, `VFCL`, or `VFPK`. Store an optional derived index beside existing immutable data, with a new separately versioned format. The envelope should record magic, format version, backend ID/revision, dimension, metric, manifest digest, content-identity version, build configuration, payload length and a cryptographic checksum. Decode under strict size/count bounds before allocating. Verify mapping and manifest identity before accepting the index. Unknown, missing, stale or corrupt derived indexes fall back to canonical payloads and exact search, then may be rebuilt.

Build to a same-directory temporary file, flush and sync bytes, verify the completed file, and publish a unique immutable name atomically. Never overwrite a published index. Recovery ignores temporary files and uses the manifest as authority. A crash before publication leaves the old index; a crash after publication leaves a checksum-verifiable index. As current docs explain, standard safe Rust on Windows cannot sync directory entries, so a portable implementation must state the weaker power-loss guarantee. Garbage collection and physical compaction require a separately defined retention/root policy; until then retain old index files and payloads. Index persistence is rebuildable cache persistence, not a commit of database contents.

For memory, first measure total RSS and per-structure capacities with canonical payloads, backend codes, mapping, manifests, query scratch and cache included. The 256 MiB expanded-manifest limit currently prevents million-row × 768 resolution; the 1M × 768 benchmark in Phase 8 cannot use the present `Collection` path without a planned budget/storage change. Do not silently raise this cap. Candidate payload retrieval can use `ObjectStore::read_payloads`, which groups reads by segment, rather than eagerly resolving every vector; benchmark seek/OS-cache behavior. Memory mapping needs an external platform-specific crate with unsafe internals and is not recommended before a measured need. A bounded cache and structural sharing are later choices only after memory profiles quantify the dominant bytes.

## Profiling and optimization plan

Current code and artifacts support these testable candidates, not yet code changes:

1. Exact scan: profile sequential f64 scoring versus allocating/scoring every `Hit` and sorting all `N` results; compare full stable sort with bounded top-k/selection while verifying identical IDs and score bits for all metrics and ties.
2. HNSW search: profile graph adjacency reads, f64 scoring, visited stamps, heap operations, and per-layer/result allocations. Existing workspace and zero-copy controls must first close the Phase 5B A–F comparison on release builds; do not extrapolate the earlier one-run 0.7% figure.
3. HNSW construction: capture sampled stacks and hardware counters around pair scoring, candidate selection, pruning, and allocation for matched 1k and 10k cases. The billion-score M32 counter is a strong profiling target, not a root-cause diagnosis.
4. Flat compressed search: compare plain TurboVec and exact rerank separately, record encoded bytes and candidate-ID digests, and profile payload reads/rerank; candidate count is a quality/performance control, not a recall guarantee.
5. SIMD: keep the sequential f64 public contract. Any approximate internal score or SIMD path must be isolated from returned-score computation and demonstrate recall/topology impacts on matched tests. Do not add unsafe VectorForge SIMD in Phase 8 without separate approval and written invariants.

Potential scoring-loop reduction or alternate heaps remain proposals until a profile shows their cost and release benchmarks show benefit. Do not select another algorithm because an external project uses it; inspect exact source and compare equivalent data/recall points first.

## Sequential milestones and measurable acceptance criteria

Each stage is a separate review checkpoint. A failed correctness checkpoint blocks later performance work.

### 8A — technical investigation and profiling

Source and architecture review is recorded here. Before closing 8A fully, collect a reproducible sampling profile for exact scan, HNSW search and HNSW build on at least one feasible fixture, plus the cross-CPU TurboVec diagnostic above. Record compiler/flags, CPU features, dataset hash, commands, profile artifact location and limitations. The existing artifacts do not fulfill these two diagnostic requirements.

### 8B — search backend architecture

Acceptance: reviewed internal boundary; existing public APIs and all score bits/IDs remain unchanged; exact and current HNSW route through the boundary without an extra per-row virtual dispatch; no production dependency or persistence changes; full existing tests/fmt/Clippy/build pass. Do not add the TurboVec production dependency in this milestone absent separate approval.

### 8C — version-aware compressed search

Acceptance: experimental-only, opt-in adapter; exact manifest binding; safe dimension/magnitude checks; slot/content/logical mapping verified; branching histories tested where supported; old snapshots immutable; duplicate IDs fan out and tie rank matches exact; candidate starvation adversarial tests prove membership filtering and no fewer-than-available hits; compare approximate recall to exact across additions/deletes/replacements and differing snapshot selectivity; exact fallback remains available; concurrent readers cannot observe a partially built snapshot.

### 8D — persistence and recovery

Acceptance: new documented derived-index format only; size limits, checksum, corrupt/truncated/stale/missing-index tests; interrupted-temp/publish recovery tests; restart produces identical IDs and public score bits to exact; old `VFST`/`VFSG`/`VFML` fixtures remain byte-compatible; rebuild from canonical data succeeds; failed publication leaves prior snapshot usable. State platform-specific durability limits. No garbage collector until retention semantics are approved.

### 8E — memory and search optimization

Acceptance: baseline and changed release runs on identical checksummed data, at least three measured trials; report p50/p95/p99, actual batch QPS, recall@1/10/100, RSS/peak RSS, serialized bytes, build time and capacity/accounting. Any exact/HNSW optimization preserves required public results/scores and passes both normal and alternate `vectorforge_public_score` configurations. Memory mapping or unsafe code requires separate architecture/safety approval.

### 8F — scalability and alternatives

Use a staged matrix, not the full Cartesian product. Core matched sizes: 10k, 50k, 100k and 250k at 768 dimensions, plus 128/384/1536/3072 dimension slices and duplicate/cluster/adversarial/history-selectivity fixtures. Add 500k/1M only after RAM and expanded-storage limits are addressed; 5M/10M are resource-gated. Use public licensed text/code embeddings with recorded source/licence/checksum if available. Compare embedded engines separately from complete systems; start with exact, VectorForge HNSW, hnswlib and TurboVec. Add FAISS/USearch only when adapters use equivalent metrics, concurrency and recall. Qdrant/LanceDB/pgvector end-to-end comparisons are separate system workloads, not raw-kernel claims. Acceptance requires raw artifacts, environment, commands, cold/warm conditions, unfavorable results, and matched recall operating points.

### 8G — final technical review

Acceptance: code/doc diff and dependency tree reviewed; license and upstream unsafe surface documented; all required test/config/build checks have real output; persistence/recovery and version-history evidence complete; every Phase 5B inherited item explicitly passed or retained as open; reproducible artifacts retained; no commit/push/merge until separately authorized.

## Technical review checkpoint

The maintainer authorized Phase 8B and the isolated membership-mask experiment. Both are implemented on the local Phase 8 branch, with no production TurboVec integration or format change. The private router selects exact or HNSW once per query and passes through each backend's `Hit` values; any future compressed candidate path still needs a reviewed membership-bound snapshot plus authoritative reranking.

### D: permission diagnosis and build locations

The workspace configuration listed `sandbox_mode = "workspace-write"` and three writable roots. A shell probe received `Access is denied` on a temporary file despite the configured roots. A narrowly scoped permission request for approved build locations succeeded; all build, test, and diagnostic writes below used those locations. No ACL was changed, no existing lock was removed, and no system-drive build target was used. Available space on the build volume was recorded in the original local log. The three final targets were:

- `[local path redacted]`
- `[local path redacted]`
- `[local path redacted]`

`CARGO_HOME` and `RUSTUP_HOME` remain under `D:\DevTools`; `CARGO_TARGET_DIR` was set explicitly per command. The ordinary shell's D: permission is still not active; validation succeeded through the scoped permission route.

### Root validation

| Check | Result |
| --- | --- |
| `cargo fmt --all -- --check` | Passed; rustfmt printed `warn: could not canonicalize path [local path redacted]`, exit 0. |
| `cargo test --locked --jobs 4` | Passed: 203 unit, 45 integration, and 3 doctests; 251 total. |
| `cargo clippy --locked --all-targets --jobs 4 -- -D warnings` | Passed. |
| `cargo build --locked --jobs 4` | Passed. |
| `cargo tree --locked -e normal` | Passed; the production dependency tree still has only direct `sha2 0.11.3`. |
| `RUSTFLAGS='--cfg vectorforge_public_score' cargo test --locked --jobs 4` | Passed: 251 tests. It emitted one configuration-specific dead-code warning for `cosine_from_norms`; no test failed. |

The exact-route test compares public and routed IDs plus score bits and confirms smaller-ID tie ordering. It also checks that `k == 0` keeps precedence over an invalid query. The HNSW-route test compares IDs and score bits with the existing stats search. Existing root tests cover invalid queries, historical search, workspace reuse after errors, and concurrent independent readers. The enum holds borrows only; dispatch occurs outside row scoring, and route results are not rescored. No public API or numerical contract changed.

### Adapter validation and membership experiment

| Check | Result |
| --- | --- |
| Adapter `cargo fmt --manifest-path benchmarks/phase7/turbovec-adapter/Cargo.toml -- --check` | Passed; rustfmt printed the same path-canonicalization warning, exit 0. |
| Adapter locked Clippy, all targets, `-D warnings` | Passed after the fixes listed below. |
| Adapter locked tests with `--nocapture` | Passed: 4 versioned-index tests and 1 digest regression test. |
| Adapter `cargo tree --locked -e normal` | Passed; TurboVec is pinned to 1.1.2 at `c3b043b992290ff223b903046af7f6683768241c`. |
| Adapter locked release build | Passed. |

The first compile found that `sha2 0.11.3` digest values do not implement `LowerHex`; the trace helper now hashes input bytes and formats digest bytes separately. A standard SHA-256 `abc` regression test verifies the 64-character digest. Clippy also found fixed-size `chunks_exact` parsing and an unused test import; the checked readers now use `as_chunks`, and the import was removed. The final adapter Clippy and test runs passed.

The adversarial fixture compared global candidate retrieval plus membership filtering, one-budget masked retrieval, adaptive masked retrieval, a v1-only compressed index, and the independent exact historical result. The global path returned 0 eligible hits from its top-4 and one-budget candidate recall@4 was 0.5. Adaptive masked retrieval returned 4 hits with recall@4 1.0 in this fixture; exhaustive masked retrieval and the v1-only index matched the exact historical ID and public-score-bit sequence. The v1 snapshot remained unchanged after v2 publication, deleted ID 2 stayed absent from v2, replacement ID 9 had the expected exact score bits, duplicate payloads expanded to logical IDs in tie order, and no result crossed version membership. Adaptive expansion is bounded by visible unique payloads and makes at most `ceil(log2(visible_unique)) + 1` attempts from a budget of one. The exhaustive masked mode is the tested exact fallback: it considers every visible unique payload and then reranks with the sequential f64 score. Retrieving enough candidates at a smaller budget is still approximate and is not an exactness guarantee.

### Repeatable local trace

The release adapter ran twice as fresh processes against the same generated 64 x 8 vectors, 3 queries, and exact top-10 dot-product IDs. Inputs and outputs are under `[local path redacted]`. Both runs reported 38,108 serialized bytes and encoded-index SHA-256 `6cc9940da195aa43e7fd02f196489d0617b8e04b1e0e8381598cd1fac6efbd5f`. Vector, query, and ground-truth hashes were also identical. `diagnostic.txt`, `candidate_trace.csv`, `reranked_trace.csv`, and `ordering_digests.csv` matched byte-for-byte across processes. The trace contains candidate IDs and approximate score bits, reranked IDs and exact public score bits, and per-query order digests. The selected upstream kernel is not exposed by TurboVec's public API. These tiny runs validate trace repeatability only; their noisy timings are not performance evidence.

The trace fix was rebuilt in release mode before the successful repeat. One earlier diagnostic attempt exposed that the first formatter version emitted encoded bytes instead of a SHA-256 digest; those outputs were overwritten by the corrected runs and are not used as evidence.

## Phase 8C implementation and local measurements

The approved experimental path is implemented in `benchmarks/phase7/turbovec-adapter/src/stored.rs`. `SharedIndexGeneration` builds a pinned TurboVec 1.1.2 4-bit index over unique `ContentId`s read from actual `VersionStore` manifests. A generation identity binds the ordered content slots, dimension, metric, bit width, calibration mode, and pinned TurboVec revision. `PreparedSnapshot` hashes canonical encoded manifest bytes, builds a membership mask for that exact generation, maps content slots back to logical IDs, and optionally retains one canonical payload per visible unique content. Stale masks and content absent from a generation fail closed.

The adapter supports independent per-version indexes, one shared union index, and append-only extension by serializing and validating the earlier TurboVec index before adding new content. Shared and extended generations have the same generation ID and serialized bytes for the same ordered membership. Extension preserves old slot order and scores; it does not mutate existing snapshots. This is a copied compressed generation, not physical sharing of TurboVec's allocations.

Search validates through VectorForge's existing `Collection::search` rules, filters candidate slots against the prepared manifest mask, resolves payloads through grouped reads, direct object reads, or the prepared cache, and reranks with VectorForge's exact sequential f64 scoring. Duplicate payloads fan back out to all logical IDs with the public score and ID tie order. The adaptive policy expands while it lacks enough logical hits and falls back to a full visible-membership exact scan when candidate coverage is exhaustive. Unsupported metrics, dimensions, magnitudes, norms, and upstream rejection use exact fallback. Smaller candidate sets remain approximate; returning k hits is not a recall guarantee.

### Correctness coverage

The tests build real `VersionStore`, object segments, and immutable manifests. They cover old and new manifests, append/delete/replace history, duplicate logical IDs sharing one content payload, duplicate and tied scores, historical candidate starvation, exact fallback, unsupported inputs, query validation precedence, stale-mask rejection, extension equivalence, old-snapshot immutability, and concurrent distinct queries with different k values. The distinct-query concurrent test uses the same prepared cached snapshot and compares both ID/score-bit sequences against exact historical search. The tests also compare extension and fresh shared-build candidate IDs and approximate score bits. The adapter has 9 library tests total: 5 store-backed and 4 existing in-memory versioned tests, plus its SHA-256 digest test.

The production crate was not changed for Phase 8C. The only third-party search engine remains in the isolated adapter; the root dependency tree is still `vectorforge -> sha2`. Root persistence files and public scoring behavior are unchanged. The adapter's locked dependency tree contains TurboVec at `c3b043b992290ff223b903046af7f6683768241c`; TurboVec's transitive unsafe SIMD remains an upstream safety surface, outside the VectorForge source tree.

### Experimental API assessment

`build` and `extend` take a borrowed `VersionStore` and named version slice; they return a new immutable, shareable generation. `snapshot` borrows the same store for its lifetime and binds one manifest to that generation. `search` is read-only and returns `Hit`s plus counters/timings/fallback evidence. This keeps publication and persistence outside the adapter and prevents a snapshot from silently switching stores. `Arc` makes concurrent reads straightforward, while each call owns its own temporary result and exact-rerank collection.

The current interface is suitable for a benchmark adapter, not yet for production: `retain_unique_payloads: bool` is too implicit for a public cache policy; `PayloadSource` exposes benchmark mechanics; `SearchPolicy` exposes approximate candidate controls; `SearchEvidence` timings are instrumentation rather than a stable contract. The generation has no deletion/compaction operation because removing slots would invalidate prepared masks and old snapshots. TurboVec format bytes are only used for an in-memory validated clone during extension, never published as authoritative data. A production API would need an approved lifecycle, named cache policy, cancellation/resource limits, index replacement rules, and exact-fallback policy before these experiment types are promoted.

### Matched workload and method

The source is the existing Phase 4 `optimised-m16` export at `[local path redacted]`: 50,000 x 768 f32 vectors, 100 x 768 queries, and its original exact top-10 file. Raw vectors and queries were read without modifying that export. The full vector SHA-256 is `0a541c92d7c29ce1cc6d04b9b9e9ca4d2f8c69652878c87c1847433e612f30f2`; full query SHA-256 is `94f53fb21dc1eac3126b4da9e978e8d295f55ef5871e81ee5b26bab02d7d588`; the 25 measured query prefix SHA-256 is `6b57ef7689ec9611036f8bfb4cb090985561e1ce0b2bf4d156a528ba67f8cd6d`. The Phase 4 `exact.u64` SHA-256 is `901b0a7fc40bc25337bed645078db66c5b83579dbc5482d85ac8e9d082e27f99`. For each row count, the benchmark takes a prefix of the same source vectors and the same first 25 queries. It creates real `v1` and `v2` manifests with stable logical IDs; v2 replaces every tenth row (10%) while retaining the other content IDs. Exact ground truth is recomputed with a prepared VectorForge v2 collection, then every benchmark result is checked against it.

The full 1,000- and 10,000-row release matrices each have 3 measured trials, 25 queries per trial, candidate budget 100, all three membership policies, and grouped/direct/cached payload retrieval. They compare independent v1/v2 generations, one shared generation, and extension from v1 to v1+v2. The 50,000-row cached comparison has 3 trials for all three generation strategies and is paired with a 3-trial exact prepared-search baseline. All timed code was built with `cargo build --release`; `RAYON_NUM_THREADS=1`. Queries are single-threaded. The 50k uncached matrix was stopped after two grouped-read trials because 25 queries took about 4.8 seconds per trial row; the in-progress output was preserved. Completing every uncached source and policy at that rate was projected to exceed two hours. No 50k direct-read or all-policy claim is made.

### Query results

Entries are the median of the three per-trial p50 or p95 values. Each compressed cached result matched all 25 exact ID and public score-bit sequences at k=10. Strict recall@10 was 1.0 in every full 1k/10k policy/source group and every completed 50k cached group.

| Rows x dimension | Exact prepared p50 / p95 | Shared compressed + prepared cache p50 / p95 | Batch QPS | p50 reduction | Cached payload bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,000 x 768 | 6.28 / 7.07 ms | 0.747 / 0.866 ms | 1,373 | 88.1% (8.4x) | 3.07 MB |
| 10,000 x 768 | 56.87 / 65.81 ms | 3.07 / 3.35 ms | 323 | 94.6% (18.5x) | 30.72 MB |
| 50,000 x 768 | 300.77 / 365.55 ms | 11.42 / 12.34 ms | 87.6 | 96.2% (26.3x) | 153.60 MB |

The 50k cached row's median results are from the shared generation; the independent and incremental cached trials also returned all 25 exact ID/score-bit sequences. Their p50 medians were 10.73 ms and 11.82 ms respectively. This is a search-latency result after payloads are retained in memory, not a total-system claim that includes the cache's 153.6 MB payload copy.

At 1k, shared adaptive p50 was 77.2 ms with grouped object reads, 8.04 ms with direct object reads, and 0.747 ms from the prepared cache. At 10k those medians were 943 ms, 19.8 ms, and 3.07 ms. The first two 50k grouped trials were 4.86 s and 4.80 s p50; measured payload retrieval accounted for about 4.80 s of each trial's 4.8 s query latency. Retrieval dominates uncached versioned queries on this Windows object-store path. Direct and grouped reads are materially slower than retaining one payload copy per visible `ContentId`.

Index build plus one cached snapshot took about 0.203 s / 2.34 s / 11.18 s at 1k / 10k / 50k, versus exact `prepare_version` resolution of 0.108 s / 0.993 s / 5.39 s. Using the measured median query savings gives a rough 17-25 query break-even for this workload. This local estimate excludes invalidation, eviction, publication coordination, and long-lived memory pressure.

### Construction, index size, and memory

The build-only summary records both independently built version indexes (the query CSV's first run labeled the queried v2 generation `independent-v2`; its build time already included v1 plus v2, while that raw row's byte/op columns covered only the queried v2 index). Use `phase8c-generation-summary.csv` as the corrected total for the independent representation. Shared and incremental totals are one generation each.

| Rows | Representation | Build time | Encoded payloads | Copied compressed bytes | Retained serialized index bytes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1k | Independent v1 + v2 | 0.635 s | 2,000 | 0 | 2.449 MB |
| 1k | Shared v1 + v2 | 0.108 s | 1,100 | 0 | 1.262 MB |
| 1k | Extend v1 to v1 + v2 | 0.128 s | 100 new | 1.224 MB | 1.262 MB |
| 10k | Independent v1 + v2 | 2.165 s | 20,000 | 0 | 9.426 MB |
| 10k | Shared v1 + v2 | 1.113 s | 11,000 | 0 | 5.098 MB |
| 10k | Extend v1 to v1 + v2 | 1.209 s | 1,000 new | 4.713 MB | 5.098 MB |
| 50k | Independent v1 + v2 | 10.859 s | 100,000 | 0 | 40.466 MB |
| 50k | Shared v1 + v2 | 6.129 s | 55,000 | 0 | 22.170 MB |
| 50k | Extend v1 to v1 + v2 | 5.818 s | 5,000 new | 20.233 MB | 22.170 MB |

These are one build-summary pass, so construction numbers are point measurements, not three-trial estimates. Shared generation cut measured independent total build time by 44-83% across these sizes and reduced serialized index bytes by about 45-49%. Incremental extension encoded only the 10% changed content, but its byte-round-trip copy means it was slightly slower than a fresh shared build at 1k/10k and about 5% faster at 50k. Reuse reduces encoding work; it does not eliminate generation copying or guarantee a construction speedup.

Prepared snapshot mapping estimates were approximately 106 KB, 1.26 MB, and 5.75 MB at 1k, 10k, and 50k. These include retained mapping vectors, logical ID slots, unique ContentIds, and the boolean mask. HashMap buckets, allocation metadata, and vector headers are excluded. They are not RSS estimates. The 50k run's sampled process working set stayed below about 0.94 GB; this is periodic `Get-Process` sampling, not an OS-recorded peak. Available RAM was reported as 15.8 GB total and 6.6 GB free before the large run; D: had about 98 GB free. Later WMI reads were denied, so no post-run free-RAM figure is claimed.

### Environment, artifacts, and limitations

The host is Windows x86_64 MSVC with `rustc 1.100.1`, `cargo 1.100.1`, `Intel64 Family 6 Model 142 Stepping 12`, and 8 logical processors. The Windows processor and memory CIM queries were denied; the exact marketing CPU model and runtime SIMD feature list were not independently obtained. Cargo's release profile was used with its normal optimization settings, without a custom `target-cpu` flag. TurboVec is pinned to the stated revision. No cloud runner, paid service, production dependency, unsafe VectorForge code, or production persistence format was used.

Raw inputs and outputs are on D:. The complete 1k/10k matrix is `[local path redacted]`; the focused 50k exact/cache results are `...\phase8c-50k-cache-20261216`; exact prepared baselines are under `...\phase8c-exact-small-20261216` and `...\phase8c-exact-10k-20261216`; corrected build totals are under `...\phase8c-generation-summary-20261216`. These contain raw CSVs, exact ID/score-bit ground truth, input checksums, and logs. The interrupted broad 50k attempt remains in the first directory and was not cleaned up. The extra `phase8c-exact-small` run also contains an interrupted duplicate 1k matrix; only its first three exact baseline rows are used here.

### Phase 8C checkpoint

The adapter is now backed by real VectorForge version storage and has adversarial history, membership, fallback, identity, and concurrency evidence. Release comparisons quantify the large benefit of payload caching and shared compressed generations, alongside the memory cost and the slow uncached ObjectStore path. Phase 8C's 1k and 10k matrices and the focused 50k cached matrix are complete. The full uncached 50k matrix remains skipped for runtime; the two completed grouped trials and all result files are retained. Persistence, crash recovery, cache invalidation/lifetime, background publication, and garbage collection remain Phase 8D work. For the tested read-heavy shape, results favor a shared immutable generation with an exact payload-cached snapshot over repeated ObjectStore retrieval or independently encoded indexes. The evidence supports an opt-in derived-cache design for review; it does not justify production integration or a persistent TurboVec format. A workload with few queries per snapshot may not amortize preparation.

### Verification output

On 2026-12-16, root `cargo fmt --all -- --check`, `cargo clippy --locked --all-targets --jobs 4 -- -D warnings`, `cargo test --locked --jobs 4`, and `cargo build --locked --jobs 4` passed using `[local path redacted]`. The root suite reported 203 unit tests, 45 integration tests, and 3 doctests passing (251 total). The isolated adapter's format check, Clippy `-D warnings`, and locked tests passed using `[local path redacted]`; it reported 9 library tests (5 stored + 4 in-memory), 1 digest test, and 0 doctests. The release `phase8c_stored` binary built successfully.

The root suite also passed with `RUSTFLAGS="--cfg vectorforge_public_score"` using `[local path redacted]` (251 total tests). That alternate build emitted the existing `cosine_from_norms` dead-code warning because the alternate score cfg does not call it; no test failed. Locked dependency trees were saved: root remains `vectorforge -> sha2`; TurboVec and its dependencies appear only in the isolated adapter tree. No commit, push, merge, cloud job, or production dependency change occurred.

### Completion boundary

Phase 8B's requested root/adapter checks, membership experiment, and diagnostic trace validation passed. Phase 8C's experimental store-backed adapter, correctness checks, release measurements, and local validation are now complete for the stated workload; the uncached 50k Cartesian sweep was resource-gated as documented. This does not resolve Phase 8A's AMD/Intel recall cause or close the inherited Phase 5B/Phase 6 gaps. The adapter remains isolated and in-memory, has no persistence or retention policy, and adds no production dependency. Stop for technical review before beginning Phase 8D.

## Phase 8 cloud execution arrangement and results

The experimental branch is `bench/phase8-cloud-20261216`, based on production HEAD `195ed29d7ee3c04a4d07181aefe429486d47ab35`. The repository remained private. The workflow `.github/workflows/phase8-cloud.yml` uses a push trigger limited to that branch and changes to that workflow file. A unique commit-message guard limits benchmark execution to the approved trigger commit. There is no schedule, matrix, or retry. It uses one standard `ubuntu-24.04` job with a 120-minute timeout, read-only `contents` permission, and immutable checkout/artifact action pins. A branch-local guard skipped standard CI jobs for the trigger commit without changing production CI. The workflow uploads compact logs, environment details, checksums, test output, resource reports, and CSV results with 14-day retention. Generated vectors, object-store files, and Cargo output stay under runner temporary storage. The job runs independently of the local workstation.

The script sets Cargo and test data below `RUNNER_TEMP`, records kernel, Rust/Python versions, CPU flags, memory/disk information and dependency trees, then runs root/adapter tests and builds the adapter benchmark binary in release mode before measuring. Its deterministic stdlib-only SplitMix64 fixture contains 50,000 x 768 f32 vectors and 25 queries. It verifies byte lengths and post-write SHA-256 checksums; the Rust harness computes separate exact ground truth for each VersionStore snapshot. No dataset was uploaded. The focused comparison measured five queries at 10k and 50k rows for v1 and v2, using adaptive membership search with grouped ObjectStore reads, direct object reads, and a prepared payload cache, across independent, shared and extended compressed generations. Each measurement row has three trials. It records exact IDs and public score bits, recall, latency, retrieval/rerank counters, retained bytes, and GNU `time -v` peak RSS. This targets the payload retrieval bottleneck rather than repeating the full uncached 50k matrix.

Run [49907644609](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/49907644609) used commit `918795e90442d147eec9253107dedee2c85337ae`, completed successfully in 3 minutes 23 seconds, and ran once. The script exited 0 after 193 seconds. Both snapshot benchmarks exited 0; peak RSS was 1,083,456 KiB for v1 and 1,089,392 KiB for v2. The release binary compiled successfully before benchmarking. Root tests passed (204 unit, 45 integration, 3 doctests); adapter tests passed (9 library tests and 1 digest test). The artifact is 26,410 bytes (artifact-service digest `sha256:391f625eec4733c5625e72b05ddb5fb428d1ab809fbc30f070e18d4a2906d06d`) and is preserved at `[local path redacted]`. The standard CI workflow record for this commit was skipped and ran no jobs.

The maintainer confirmed sufficient included allowance and that the zero-paid-spending protection remained active before launch. No billing control or token scope was changed. The runner was a standard private-repository Ubuntu 24.04 VM with 2 vCPUs and 8 GB RAM; its CPU was an AMD EPYC 7763. GitHub lists the Linux 2-core rate at $0.006 per minute ([runner specifications](https://docs.github.com/en/actions/reference/runners/github-hosted-runners), [pricing](https://docs.github.com/en/billing/reference/actions-runner-pricing)). The 3:23 job is approximately four billable minutes, or $0.024 of included allowance under minute rounding. The configured upper bound remained 120 minutes/$0.72; the workload cutoff was 100 minutes. No production branch was changed.

### Matched workload and checksum evidence

The same generated vectors and queries were used for every representation, retrieval source and snapshot on the same runner. The generator manifest reports 50,000 x 768 vectors (153,600,000 bytes), 25 x 768 queries (76,800 bytes), seed `0x8c20261216`, and verified post-write checksums. Vector SHA-256 is `656f0b0acc58270ed5874eedee322a173e650e0e5ec6e2cfb42282d10daa3b14`; query SHA-256 is `3323ebc2c5785012081d974aff423dae358e55245674637b2f42c40dd47835d4`. The v2 snapshot changes 10% of rows; v1 and v2 exact ground truth were calculated separately from their manifests. Each snapshot has 60 measurement rows and 100 ground-truth rows. All 60 rows per snapshot report Recall@10 1.0 and all five query results exactly matching the ground-truth ID and public score-bit sequence in every trial. That is 5 distinct queries repeated across three trials, not a large accuracy sample. The fixture is generated synthetic data, not the earlier Phase 4 export; absolute timings should not be compared directly with the prior Windows Phase 8C runs.

The preserved measurement CSV SHA-256 values are v1 `8e0fae1a123adf79625754ecdf9de824e6822a0c9ad7d789793bf24956d295ab` and v2 `ae13940acc03d544c9c08422a6870abe1e18bfd3a4c8132b77495934ddab554e`. The corresponding ground-truth CSV hashes are v1 `65b6f305e78994761a0ad773fda0f16cf5abad8179d6f32e8168b46047e416e9` and v2 `e8825475a932dc6d9ff7fa240f031b4acbcd82729aa80b2c5d43dd5fdf1e687c`.

The p95 values below are the medians of each trial's nearest-rank p95 from only five query timings; with five samples, each trial's p95 is effectively its slowest query. Treat p95 as a small-fixture observation, not a stable production tail-latency estimate.

### Query latency and retrieval cost

Values below are medians across the three measured trials. Each trial measured the same five queries. The compressed rows use the shared v1+v2 generation; independent and incremental generations had similar query latency.

| Rows / snapshot | Exact prepared p50 / p95 | Grouped ObjectStore p50 / p95 | Direct object p50 / p95 | Prepared cache p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| 10k / v1 | 16.02 / 16.27 ms | 70.47 / 70.79 ms | 2.06 / 2.07 ms | 0.876 / 0.894 ms |
| 10k / v2 | 15.90 / 16.11 ms | 76.03 / 76.31 ms | 2.05 / 2.06 ms | 0.923 / 0.979 ms |
| 50k / v1 | 81.57 / 82.14 ms | 472.44 / 475.08 ms | 4.06 / 4.11 ms | 2.97 / 3.06 ms |
| 50k / v2 | 80.93 / 82.74 ms | 497.54 / 505.35 ms | 4.31 / 4.35 ms | 3.19 / 3.22 ms |

At 50k, grouped retrieval makes compressed search about 115-116 times slower than direct reads and roughly 6 times slower than the exact prepared scan. Direct reads lower end-to-end latency to about 4.1-4.3 ms; caching lowers it to about 3.0-3.2 ms. At 10k, direct reads are about 34-37 times faster than grouped reads, while caching is about 2.2-2.4 times faster than direct reads. All tested methods kept exact top-10 IDs and score bits for the five sampled queries. The synthetic fixture therefore met the provisional 10 ms median target at 50k with direct or cached retrieval, but this does not establish 99% recall on a broad workload.

The instrumentation explains the large gap. At 50k, grouped payload retrieval alone averages about 469 ms/query for v1 and 496 ms/query for v2. Direct reads take about 1.16-1.19 ms/query; cached payload lookup takes about 0.05-0.08 ms/query. Exact reranking and logical-ID expansion usually take about 0.21-0.24 ms/query (one incremental-v2 median was 0.30 ms). The remaining measured search/control time is about 2.65-2.90 ms/query, including candidate search, validation, masking and adapter overhead; it is not a pure TurboVec kernel measurement. Searches processed 100 candidate scores per query and did not invoke exact fallback.

The grouped API `ObjectStore::read_payloads` groups requested objects by segment, but then reads and parses each whole segment and verifies every object in it on every call. The query requests only 100 candidates, yet this repeated whole-segment work dominates the hundreds of milliseconds. `get_direct` reads the segment header and only the selected records, verifying each requested content ID, but it does not verify neighboring records or the segment trailer. That integrity difference matters: its speed is a useful comparison, but it is not a drop-in replacement for the full-segment verification contract. The prepared cache avoids per-query segment reads after paying snapshot preparation and memory costs.

### Snapshot preparation, index size and memory

At 50k, compressed snapshot plus payload-cache preparation took about 0.53-0.57 seconds; at 10k it took about 0.083-0.090 seconds. Exact `prepare_version` took 0.625 seconds for v1 and 0.707 seconds for v2 at 50k. The query cache retains 153.6 MB of f32 payloads at 50k (30.72 MB at 10k), plus about 5.75 MB of reported mapping capacities at 50k (1.25 MB at 10k). These are retained-capacity estimates, not total process memory.

| Rows | Representation | Build time | Encodes | Serialized compressed bytes |
| ---: | --- | ---: | ---: | ---: |
| 10k | Independent v1 + v2 | 0.416-0.489 s | 20,000 | 9.426 MB |
| 10k | Shared union | 0.183-0.187 s | 11,000 | 5.098 MB |
| 10k | Extend v1 to v1+v2 | 0.164-0.172 s | 1,000 new | 5.098 MB |
| 50k | Independent v1 + v2 | 1.976-2.004 s | 100,000 | 40.466 MB |
| 50k | Shared union | 1.062-1.066 s | 55,000 | 22.170 MB |
| 50k | Extend v1 to v1+v2 | 1.047-1.055 s | 5,000 new | 22.170 MB |

The shared index cuts serialized bytes by about 45% and build time by about 46-62% versus independently building both snapshots. Incremental extension encodes only changed payloads, but copies about 20.23 MB of compressed bytes at 50k; its roughly 1% build-time advantage over a fresh shared build is one measurement and not a reliable speedup claim. Shared and extended generations had the same identity and serialized size. None of these generation choices materially changed query latency.

GNU `time -v` measured peak process RSS of 1,083,456 KiB for v1 and 1,089,392 KiB for v2 (about 1.04 GiB). This covers each complete benchmark process, including stores, exact collections and all compressed generations; it does not isolate the cache's incremental RSS. The exact collection reported about 201.85 MB of component/id capacity at 50k. The compressed index byte counts are serialized sizes, not resident-memory measurements.

### Finding and next step

The unexpectedly slow historical query is caused primarily by repeated full-segment reads and verification in grouped payload retrieval, not by historical membership filtering or compressed-index sharing. Direct indexed reads are dramatically faster while preserving per-record content-hash checks, but they do not verify the whole segment or trailer. Payload caching is fastest, at the cost of roughly 154 MB of copied vectors for a 50k snapshot and about half a second of preparation. Once payload retrieval is cached, candidate/index-control and adapter overhead (about 2.7-2.9 ms/query at 50k) becomes the next visible latency floor.

Recommended next implementation: a bounded, immutable cache of **validated segments** in the experimental adapter, keyed by segment identity. Verify a segment once, then serve requested payloads from its verified bytes while preserving the existing full-segment integrity guarantee. Measure its memory, preparation cost, historical snapshot behavior, concurrent readers, and eviction separately against grouped reads, direct reads, and the existing payload cache. Keep direct reads as a comparison only until the integrity contract is explicitly addressed. After that, profile the 2.7-2.9 ms/query residual. This run provides a clear next step; Phase 8D has not started.

The previous local release rebuild remained blocked by Windows error 112 due to insufficient disk space; no further local builds or cleanup were performed for this run. The cloud release build and benchmark succeeded independently. Existing local benchmark artifacts and the downloaded cloud artifact remain preserved.

### Focused validated-segment-cache prototype (cloud evaluation pending)

The experimental adapter now has a byte-capped LRU of complete ObjectStore segments. On a miss, it reads the segment and validates its header, exact length, trailer digest, and every stored ContentId against its payload before retaining immutable bytes. Search copies selected payloads from those verified bytes and keeps the existing sequential VectorForge f64 rerank. The cache is tied to the exact borrowed ObjectStore; attaching it to another store fails. The byte cap covers retained segment buffers, not HashMap/LRU metadata, returned candidate payload copies, or temporary in-flight Arc references. A segment larger than the cap is validated and served for that call without retention. Cold fills are serialized per cache to avoid duplicate full-segment verification; warm readers take an Arc and copy outside the mutex.

Corruption behavior is intentionally snapshot-based. If a segment is edited on disk after it has been successfully cached, a warm cache hit continues to serve the earlier verified bytes and does not notice the edit. After that entry is evicted or the cache is cleared, the next miss rereads the current file and reports corruption. This relies on the existing immutable-segment contract for normal operation; it is not a live disk-tamper detector. The direct-read comparator remains a serious option: it verifies the requested object's identity and hash but does not verify neighboring objects or the segment trailer. The cloud comparison will report both integrity contracts alongside latency.

Local adapter tests passed for byte-bound eviction, historical v1/v2 exact ID and score-bit equality, concurrent distinct-query historical searches, and corruption after a warm fill followed by detection after `clear`. Root tests passed (203 unit tests, all integration suites, and 3 doctests); root Clippy passed. Adapter tests passed (12 library tests and 1 digest test), adapter Clippy passed, and the release benchmark binary source compiled in a local debug test build. The deterministic 10-row/100-query harness smoke was stopped after confirming that the new comparison rows were being produced; it entered the full debug policy loop, so its timings and partial CSV are discarded and are not evidence. A debug-only exact-baseline smoke is used for final CSV schema validation. No further large local build or release benchmark is planned.

The proposed GitHub benchmark remains on `bench/phase8-cloud-20261216` and is not pushed or launched yet. Its one-job, `ubuntu-24.04`, 120-minute workflow retains the 100-minute overall cutoff and compact partial artifact upload. It uses 100 distinct queries from the deterministic SHA-256-verified 50k x 768 synthetic fixture, with the same query/vector bytes for each v1 and v2 snapshot and a separately computed exact ground truth for each. The release comparison includes grouped full-segment retrieval, direct record retrieval, prepared payload caching, and the validated-segment LRU in cold-trial and prewarmed-trial modes. The segment cap is 160 MiB: enough for the 50k base segment, but less than the combined base and 10% replacement segments, so v2 pressure produces measurable eviction. Per-row cache counters report hits, misses, evictions, bypasses, verification bytes/time, and retained/peak bytes. A separate two-worker, 100-query evaluation compares all retrieval sources on the shared generation and checks every concurrent result against exact IDs and public score bits. The cloud branch trigger and CI skip are guarded by the exact future commit subject `Phase 8C retrieval cache benchmark trigger`; the workflow path filter prevents ordinary source-only pushes from starting another benchmark.

No production storage format or dependency changed. Phase 8D has not started. Do not choose the cache as the default until the matched 100-query release results establish a material advantage over direct retrieval after accounting for integrity guarantees, cold cost, evictions, concurrency, and memory. Once that retrieval choice is validated, move to the already requested persistent compressed-index investigation rather than spending more cycles on small search-path differences.

## References

- VectorForge Phase 5B: `ticket-24-hnsw-phase5b.md` (explicitly incomplete).
- VectorForge Phase 6: `ticket-24-search-performance-phase6.md`.
- VectorForge Phase 7: `ticket-24-search-performance-phase7.md`.
- VectorForge versioning foundations: `ticket-23-incremental-index-foundations.md`, `milestone-04-versioned-collections.md`, `milestone-05-historical-search.md`.
- TurboQuant paper: [arXiv:2504.19874](https://arxiv.org/abs/2504.19874).
- Pinned TurboVec source: [commit c3b043b992290ff223b903046af7f6683768241c](https://github.com/RyanCodrai/turbovec/tree/c3b043b992290ff223b903046af7f6683768241c).
- hnswlib search/construction implementation for source comparison: [hnswalg.h](https://github.com/nmslib/hnswlib/blob/master/hnswlib/hnswalg.h).
- USearch implementation reference: [index.hpp](https://github.com/unum-cloud/usearch/blob/main/include/usearch/index.hpp).

### 8H — open-source alpha release preparation

After Phase 8D persistence/recovery is validated and the initial production integration is reviewed, prepare an open-source alpha release candidate. Work includes repository, license, security, dependency, contribution, reproducibility, release-note, versioning, and known-limitations review. This milestone is preparation only: do not publish or change repository visibility without maintainer approval.

## Focused 100-query cloud results: run 49919718226

Run [49919718226](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/49919718226) used commit `1a13c3fd9fd48550ba1ef52aeea54d928ad24870`. Its artifacts remain in the workflow record. The script exited 0 after 2,512 seconds. The runner had two vCPUs, an Intel Xeon Platinum 8370C, and Rust 1.100.1. Comparisons below are within this run only; do not infer speed changes from the earlier AMD run. Each value is the median across three trials of 100 deterministic queries. Cold means application-cache empty, not a flushed operating-system disk cache.

### Shared generation: sequential query results

| Rows | Snapshot | Retrieval | p50 ms | p95 ms | Batch QPS | Recall@10 | Exact ID/score-bit queries |
|---|---|---|---:|---:|---:|---:|---:|
| 10000 | v1 | prepared-exact | 19.613 | 20.084 | 50.79 | 100.000% | 100/100 |
| 10000 | v1 | grouped-object-store | 81.581 | 83.502 | 12.22 | 100.000% | 100/100 |
| 10000 | v1 | direct-object-store | 1.767 | 2.533 | 535.91 | 100.000% | 100/100 |
| 10000 | v1 | prepared-cache | 0.780 | 0.815 | 1311.93 | 100.000% | 100/100 |
| 10000 | v1 | validated-segment-cache-cold | 0.874 | 1.160 | 595.37 | 100.000% | 100/100 |
| 10000 | v1 | validated-segment-cache-warm | 0.850 | 0.898 | 1181.64 | 100.000% | 100/100 |
| 50000 | v1 | prepared-exact | 99.799 | 103.657 | 9.98 | 100.000% | 100/100 |
| 50000 | v1 | grouped-object-store | 450.949 | 456.392 | 2.21 | 97.000% | 74/100 |
| 50000 | v1 | direct-object-store | 1.866 | 2.244 | 518.86 | 97.000% | 74/100 |
| 50000 | v1 | prepared-cache | 1.062 | 1.546 | 902.17 | 97.000% | 74/100 |
| 50000 | v1 | validated-segment-cache-cold | 1.145 | 1.681 | 178.32 | 97.000% | 74/100 |
| 50000 | v1 | validated-segment-cache-warm | 1.109 | 1.560 | 868.27 | 97.000% | 74/100 |
| 10000 | v2 | prepared-exact | 19.555 | 19.895 | 50.96 | 100.000% | 100/100 |
| 10000 | v2 | grouped-object-store | 89.365 | 91.636 | 11.15 | 100.000% | 100/100 |
| 10000 | v2 | direct-object-store | 1.758 | 2.519 | 546.65 | 100.000% | 100/100 |
| 10000 | v2 | prepared-cache | 0.778 | 0.830 | 1294.83 | 100.000% | 100/100 |
| 10000 | v2 | validated-segment-cache-cold | 0.867 | 0.917 | 576.17 | 100.000% | 100/100 |
| 10000 | v2 | validated-segment-cache-warm | 0.865 | 0.920 | 1156.89 | 100.000% | 100/100 |
| 50000 | v2 | prepared-exact | 98.290 | 101.468 | 10.11 | 100.000% | 100/100 |
| 50000 | v2 | grouped-object-store | 490.862 | 496.022 | 2.04 | 96.900% | 74/100 |
| 50000 | v2 | direct-object-store | 1.879 | 2.215 | 523.89 | 96.900% | 74/100 |
| 50000 | v2 | prepared-cache | 1.064 | 1.241 | 918.23 | 96.900% | 74/100 |
| 50000 | v2 | validated-segment-cache-cold | 491.584 | 496.830 | 2.03 | 96.900% | 74/100 |
| 50000 | v2 | validated-segment-cache-warm | 491.001 | 496.513 | 2.03 | 96.900% | 74/100 |

### Two-worker shared-generation results at 50k

| Snapshot | Retrieval | p50 ms | p95 ms | Batch QPS | Recall@10 |
|---|---|---:|---:|---:|---:|
| v1 | grouped-object-store | 644.645 | 665.236 | 3.08 | 97.000% |
| v1 | direct-object-store | 2.990 | 3.592 | 638.05 | 97.000% |
| v1 | prepared-cache | 1.672 | 1.979 | 1168.34 | 97.000% |
| v1 | validated-segment-cache-cold | 1.853 | 2.991 | 182.96 | 97.000% |
| v1 | validated-segment-cache-warm | 1.832 | 2.493 | 1059.50 | 97.000% |
| v2 | grouped-object-store | 706.645 | 724.390 | 2.82 | 96.900% |
| v2 | direct-object-store | 2.955 | 3.369 | 668.21 | 96.900% |
| v2 | prepared-cache | 1.681 | 2.170 | 1144.25 | 96.900% |
| v2 | validated-segment-cache-cold | 490.686 | 495.829 | 4.08 | 96.900% |
| v2 | validated-segment-cache-warm | 492.085 | 497.203 | 3.99 | 96.900% |

### Memory, cold cost, and eviction

At 50k v1, the segment cache retains 155,200,052 bytes; its cold first query costs 442.38 ms and prewarming costs 544.34 ms. Its cold-trial throughput is only 178.32 QPS despite a 1.145 ms median. At 50k v2 the two required segments total 170,720,104 bytes, exceeding the 167,772,160-byte cap. Cold trials report 199 evictions and prewarmed trials 200 per 100 queries. Prewarming costs 595.77 ms but cannot keep both segments resident; both modes remain around 491 ms/query. This is working-set thrashing, not a small tuning difference.

The prepared payload cache retains 153,600,000 payload bytes at 50k plus mapping/storage overhead. Direct retrieval has no retained payload or segment cache requirement. Process peak RSS is 1,311,688 KiB for v1 and 1,226,308 KiB for v2, covering the complete benchmark process; these do not isolate individual methods. Some concurrency rows for non-cache methods contain residual segment resident-byte counters from earlier modes: those values must not be attributed to direct/grouped retrieval. The segment byte cap excludes metadata, transient full-segment loads, copied candidate payloads and in-flight Arc references.

### Accuracy, historical correctness, and limits

At 10k all shared retrieval methods return exact IDs and public score bits on all 100 queries. At 50k every shared sequential retrieval method reports 97.0% recall and only 74/100 fully exact query results. Exact search remains 100%. The 100-query sample invalidates any broad accuracy inference from the previous five-query fixture. Sequential f64 reranking cannot recover neighbors absent from the approximate candidate set.

Two-worker v1 recall is 97.0%; v2 is 96.9% across every retrieval method, with 74/100 fully exact results. These figures match the sequential results for the corresponding version; the earlier claimed sequential-versus-concurrent discrepancy was a mistaken comparison of v1 with v2. Aggregate outputs still do not establish per-query equivalence, because the retained CSVs lack per-query candidate traces. Historical unit tests cover snapshot membership, replacements, and exact score bits, but aggregate benchmark recall alone does not prove full historical correctness.

Cached corruption semantics remain unchanged: warm reads serve the previously validated immutable bytes after an external disk edit; eviction/clear forces revalidation and detects corruption. Direct reads validate requested content, not the entire segment or its trailer.

### Recommendation and Phase 8D review gates

Recommend direct object retrieval as the initial default candidate, subject to explicit acceptance of per-request content integrity rather than whole-segment verification. At 50k it gives roughly 1.87-1.88 ms medians and 519-524 QPS without retaining a full payload cache. Prepared payload caching is an optional read-heavy mode: roughly 1.06 ms and 902-918 QPS, with about 154 MB payload retention. Keep full-segment verification for integrity validation rather than every latency-sensitive query.

Retain the bounded segment implementation as experimental evidence and a regression fixture, not as the default or a production requirement. It is slightly slower than prepared payload caching when the working set fits and about 261 times slower than direct retrieval when v2 exceeds its cap. Raising the cap would change the memory trade-off and is not a measured remedy in this run.

Before Phase 8D implementation approval, resolve or explicitly scope the 99% recall target failure at candidate budget 100, verify per-query sequential/concurrent equivalence with candidate traces, and approve the retrieval integrity contract and derived-index identity/publication/recovery design. Isolated per-method RSS and broader real-data accuracy remain limitations. Once those decisions are settled, proceed to persistent compressed-index work instead of further small retrieval optimizations. No new benchmark, production integration, or Phase 8D implementation was started for this analysis.

### Artifact checksums

- v1/phase8c-concurrency.csv: SHA-256 e7f97483f2ce00d4eecfa8383818548d449e48c1361c2132b35d82c792c1f270
- v1/phase8c-dataset-metadata.csv: SHA-256 dbfe7c921de65358e39a03139006da378d0e003d0bf2a45a6f053d32faf633cc
- v1/phase8c-generation-summary.csv: SHA-256 9d80fddf84a7e434c25f61519b9d7bc5be67ceea50f4e726005d423e96b5ad75
- v1/phase8c-groundtruth.csv: SHA-256 58f4e2e758f16074b2bfdfe71450b24e4be6bb8ef547d52c4b2692e6b057a3a2
- v1/phase8c-measurements.csv: SHA-256 8771bc9b773e0effeb69be83d529f5681a7807948a2b48cdddb94235638fe50d
- v2/phase8c-concurrency.csv: SHA-256 bf3c3967ae2541fb1a975daf4fb43a44546eedb884eb2b51f6a8afeed760da67
- v2/phase8c-dataset-metadata.csv: SHA-256 b2d4913c19741e430e524e58f7c1c2b8901dc6491c40ce1649fed1fa629a1c2f
- v2/phase8c-generation-summary.csv: SHA-256 74e06b59cd6ad89114b3555941afc67c5d9c7522d2b6069dd597492d3989f96a
- v2/phase8c-groundtruth.csv: SHA-256 6a274257cb186847965ad7be37d0a8e579985c26e5a576d82387da872569de59
- v2/phase8c-measurements.csv: SHA-256 efbe24a2e91253004f3fb4b292a8de0127a1cb5f5810d9143078edefa2ecef47

## Phase 8C accuracy checkpoint (cloud evaluation pending)

The prior 50k run did not show a sequential versus concurrent aggregate recall difference within either historical version. Both modes reported 97.0% for v1 and 96.9% for v2. The remaining question is per-query determinism. The new untimed diagnostic pass records selected physical candidate slots, final logical IDs, and exact public f64 score bits for every query at each budget. It also records how many exact top-10 logical hits had their physical content slot selected and whether every selected slot belongs to the historical snapshot. These fields distinguish candidate omissions from a later mapping/reranking fault and expose membership-mask violations. It runs the same immutable shared generation and direct retrieval source sequentially and with two concurrent workers, then fails on any difference in candidate order, IDs, or score bits. Tracing is opt-in and excluded from timed trials.

The focused benchmark uses a new 200-query deterministic fixture. Queries 0–99 form the calibration split; queries 100–199 form a disjoint confirmation split. Both historical v1 and v2 use the same raw vectors and query bytes, with independently computed exact ground truth. It measures adaptive masked search with direct per-record retrieval at budgets 100, 200, 500, and 1,000. Each split/budget/version has three release-mode trials recording recall@10, exact full-query matches, p50/p95, batch QPS, exact fallback count, serialized index bytes, and process RSS. The workflow also retains whole-process peak RSS and input checksums. Any exact fallback is reported explicitly; a budget qualifies only if the held-out confirmation split reaches at least 99% recall@10 with median latency below 10 ms and no unreported fallback.

Direct retrieval is the preferred candidate because the prior matched run measured 1.87–1.88 ms medians at 50k without retaining a full payload cache. It validates each requested object's ID and content hash, but does not validate neighboring records or the segment trailer on each query. Prepared payload caching remains optional for read-heavy use. The bounded segment cache remains an experimental comparison artifact and receives no further optimization in this checkpoint.

Lightweight local verification passed: adapter library tests (12/12), adapter Clippy with warnings denied, formatting, and a 200-row/four-query debug smoke for both historical versions. The smoke produced 24 measurement rows and 32 diagnostic trace rows per version. Every sequential/concurrent candidate order, logical ID and public score-bit sequence matched, every selected slot belonged to its version, and budget 100 used no exact fallback. Budgets 200 and above exhaust that tiny fixture and explicitly report fallback. These debug runs are correctness checks, not accuracy or performance evidence for 50k. The proposed cloud run uses one standard Ubuntu 24.04 job with the existing 120-minute job limit and 100-minute internal cutoff, release compilation before measurements, and compact partial artifacts. It has not been launched. The trigger subject is `Phase 8C accuracy benchmark trigger` on the dedicated private experiment branch. After its result, select the smallest budget that passes both versions' confirmation gates; if none passes, keep Phase 8C open and identify the candidate-stage cause before Phase 8D.

## Phase 8C focused accuracy result: run 49931864045

The approved [GitHub Actions run 49931864045](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/49931864045) completed successfully on commit `857d1c2fb112790b6c70e767a7ba8782bafad16b`. The release build, root and adapter tests, dataset generation, both version passes, and artifact upload succeeded. The script exited 0 after 198 seconds. The artifact is preserved at `[local path redacted]`. The runner used two vCPUs with an Intel Xeon Platinum 8370C; all budget comparisons below come from this same runner.

The fixture contains 50,000 x 768 f32 vectors and 200 deterministic, distinct queries. Queries 0-99 were calibration; queries 100-199 were held-out confirmation. Both historical versions used identical query and original vector bytes. Dataset generation verified lengths and post-write SHA-256 values: vectors `656f0b0acc58270ed5874eedee322a173e650e0e5ec6e2cfb42282d10daa3b14`, queries `bd8b00106885ea11ac02b2bf654ea38b593acfab31afb5538f46e97be8fce417`. Separate exact f64 ground truth was computed for v1 and v2. Every compressed row used adaptive historical membership masking, direct per-record ObjectStore reads, exact sequential f64 reranking, and three measured query trials. The figures are medians across those three trials.

| Version | Budget | Calibration recall@10 | Confirmation recall@10 | Confirmation p50 | Confirmation p95 | Confirmation QPS | Process RSS after trial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | 100 | 97.0% | 96.6% | 1.296 ms | 1.422 ms | 760.88 | 809.7 MiB |
| v1 | 200 | 99.2% | 99.0% | 2.580 ms | 3.044 ms | 381.25 | 812.1 MiB |
| v1 | 500 | 99.8% | 100.0% | 5.715 ms | 5.890 ms | 174.20 | 813.8 MiB |
| v1 | 1,000 | 100.0% | 100.0% | 11.472 ms | 13.510 ms | 84.19 | 818.5 MiB |
| v2 | 100 | 96.9% | 96.5% | 1.302 ms | 1.341 ms | 752.93 | 809.7 MiB |
| v2 | 200 | 99.2% | 99.0% | 2.475 ms | 2.595 ms | 402.40 | 812.1 MiB |
| v2 | 500 | 99.8% | 100.0% | 5.993 ms | 6.216 ms | 167.04 | 813.8 MiB |
| v2 | 1,000 | 100.0% | 100.0% | 10.905 ms | 11.331 ms | 91.12 | 818.5 MiB |

The RSS column is the whole process's `VmRSS` observed after each trial. It includes the store, exact prepared oracle and compressed generation; because budgets ran in one process, it does **not** measure standalone memory per budget. GNU `time -v` recorded peak whole-process RSS of 1,164,088 KiB for v1 and 1,163,908 KiB for v2. The serialized shared index size is recorded in every raw CSV row.

The untimed trace pass compared the same 200 queries, four budgets, immutable index generation and retrieval source sequentially and with two concurrent workers. All **800 query-budget comparisons per version** had identical candidate slot order, final logical ID ranking, and public f64 score bits. All traced slots belonged to the requested version. Among held-out exact top-10 hits, the number whose content slot reached the candidate list exactly equaled the number returned: v1/v2 at budget 100 were 966/965 of 1,000; at 200 both were 990; at 500 and 1,000 both were 1,000. There were **zero score-bit mismatches** for returned hits that also appeared in exact top-10 ground truth. Thus the observed recall misses arise in compressed candidate selection at the selected budget, rather than historical membership rejection or exact reranking. No exact-search fallback occurred in any 50k timed trial.

**Decision:** budget **200** is the smallest tested budget that meets at least 99% held-out average recall@10 and median latency below 10 ms on *both* historical versions. At this budget, 90/100 confirmation queries had a completely exact top-10 sequence in each version; average recall is 99.0% because the other queries each missed one exact neighbor. Budget 100 misses the accuracy target; 500 offers more recall at higher latency; 1,000 exceeds the median target. Direct retrieval is the preferred default candidate with its per-record ID/content-hash verification; whole-segment/trailer verification is a separate integrity operation. Prepared payload caching remains optional for read-heavy use, and the bounded segment cache remains experimental. This result supports closing the **experimental Phase 8C accuracy/concurrency checkpoint** and seeking separate approval for Phase 8D design and implementation. It does not prove the 99% target across real embeddings, other CPUs or larger histories; those remain later validation work. No Phase 8D implementation was started.

Raw accuracy CSV SHA-256: v1 `e9a918d2315edfb7a2891956a13d0e4777985b00edaaeba96bbd03dd611676a6`, v2 `be86c9e6a18eeaf364a6ea5fa3d7fd640edce41b51f91a2ce11371f72fb35f2b`. Candidate trace CSV SHA-256: v1 `62023632094c7359eb12ba88bd3851aec6f6a481e07da92593221d2178ef8807`, v2 `1711c03bcf82ffc544fe054345e21e36dda1b0fd15133c93e3836663cb5ace47`.

## Phase 8D derived generation implementation and validation

The experimental adapter now writes a separate `VFCI` version 1 derived generation. Its header records dimension, metric, four-bit configuration, the pinned 40-byte TurboVec revision, generation identity, slot count, and serialized TurboVec byte length. A stable ordered table of 32-byte ContentId digests follows, then the TurboVec image and a SHA-256 checksum over all preceding bytes. The loader enforces exact lengths and a 2 GiB file cap, validates the checksum and TurboVec image, reconstructs the slot table solely from the requested canonical manifests, and checks the generation identity and every stored slot before publishing the loaded object. It does not read vector payloads or call the encoder. Reopened searches still retrieve canonical payloads for exact f64 reranking. Unsupported or corrupt derived files return a recoverable error; callers can use `VersionStore::search_version` for explicit exact search.

Publication writes a unique temporary file, syncs its bytes, and creates the immutable final name with a same-filesystem hard link. This atomic create cannot replace an existing generation, including one published concurrently; an existing identical final file is reused and a different file is rejected. The temporary name is removed after publication. Orphaned temporary files are ignored by the loader, so an interrupted write cannot become a readable generation. Publication requires hard-link support on the derived-index filesystem; failure is a recoverable I/O error. Directory sync is best effort because Windows and filesystems differ in support; this is a stated durability limit. No garbage collection or production format change is part of this implementation.

The local regression fixture reopens the canonical store, loads the derived generation with zero encoding operations, and checks v1/v2 historical search IDs and public score bits against exact search. It checks checksum corruption, truncation, a missing file, incompatible version selection, reuse of an identical published file, and an ignored orphaned temporary file. The explicit `open_or_rebuild` API exposes whether it loaded or rebuilt and carries the failure reason; `search_or_exact(None, ...)` marks exact fallback in search evidence. It does not silently return approximate results after a derived-index error. The adapter's 13 library tests and Clippy with warnings denied pass locally.

The focused checkpoint ran as the guarded `Phase 8D persistence benchmark trigger` on the private experiment branch. One standard Ubuntu 24.04 job retained the 120-minute cap, 100-minute internal cutoff, release compilation before measurement, and compact partial artifact upload. It generated checksum-verified 50k x 768 vectors and 200 deterministic queries on the runner. For both v1 and v2, three trials compared fresh and reopened shared generations at candidate budgets 200 and 500, checking exact top-10 recall, public score bits, p50/p95, actual batch QPS, process RSS, persisted bytes, build/save/reopen/rebuild times, and zero encoding operations on reopen. An untimed full-query parity pass failed on any fresh/reopened final-ID or score-bit difference. A separately labeled ten-query exact-fallback row measured recovery cost without hiding it in compressed timings. The derived index stayed in runner temporary storage rather than the uploaded artifact; logs, checksums and CSV results were uploaded. The upper bound was 120 included Linux runner minutes (previously estimated at $0.72); paid spending controls were untouched. Real-embedding validation and AMD/Intel consistency remain on the research roadmap, as does the later alpha release preparation and open-source application milestone.

## Phase 8D cloud result: run 49937486170

The approved [GitHub Actions run 49937486170](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/49937486170) completed successfully on commit `c422fb578788994b9af6388aa1420e2b5ab5df07`. The script and both snapshot passes exited 0 after 220 seconds. Root tests passed (204 unit, 45 integration, 3 doctests); adapter tests passed (13 library, 1 digest); the release binary built successfully. The compact artifact is preserved at `[local path redacted]`. This runner had two AMD EPYC 9V45 vCPUs. The generated 50k x 768 vector SHA-256 was `656f0b0acc58270ed5874eedee322a173e650e0e5ec6e2cfb42282d10daa3b14`; the 200-query SHA-256 was `bd8b00106885ea11ac02b2bf654ea38b593acfab31afb5538f46e97be8fce417`. These match the Phase 8C accuracy fixture bytes. Absolute latency comparisons should use results on this runner, not the earlier Intel Phase 8C runner.

| Snapshot | Fresh build | Save | Reopen | Rebuild from canonical data | Persisted file | TurboVec image | Reopen encoding operations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | 789.224 ms | 271.213 ms | 25.708 ms | 659.026 ms | 23,930,220 B | 22,170,084 B | 0 |
| v2 | 749.811 ms | 238.786 ms | 24.162 ms | 630.554 ms | 23,930,220 B | 22,170,084 B | 0 |

Reopening is **30.7x faster than building** for v1 and **31.0x** for v2, a 96.7-96.8% time reduction. Build/save/reopen/rebuild happened once per snapshot process; their values repeat in the query rows and have no three-run spread. The derived file is 22.82 MiB, including a 21.14 MiB TurboVec image and 1.68 MiB of ordered ContentId mapping plus envelope. Reopening reads the derived bytes and canonical manifests; the instrumentation reports zero vector encodes, and source review confirms it does not call the encoder or retrieve original payloads during load. The saved index itself stayed in runner temporary storage and was not uploaded, so its reported size cannot be independently rehashed from the compact artifact.

| Snapshot | Budget | Representation | Recall@10 | p50 | p95 | QPS | Fully exact queries |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| v1 | 200 | Fresh | 99.1% | 2.569 ms | 2.649 ms | 385.85 | 182/200 |
| v1 | 200 | Reopened | 99.1% | 2.616 ms | 2.706 ms | 379.79 | 182/200 |
| v1 | 500 | Fresh | 99.9% | 6.258 ms | 6.674 ms | 157.99 | 198/200 |
| v1 | 500 | Reopened | 99.9% | 6.200 ms | 6.586 ms | 160.44 | 198/200 |
| v2 | 200 | Fresh | 99.1% | 2.514 ms | 2.785 ms | 395.28 | 182/200 |
| v2 | 200 | Reopened | 99.1% | 2.522 ms | 2.636 ms | 392.79 | 182/200 |
| v2 | 500 | Fresh | 99.9% | 5.935 ms | 6.482 ms | 166.51 | 198/200 |
| v2 | 500 | Reopened | 99.9% | 6.037 ms | 6.563 ms | 162.52 | 198/200 |

Each query row is the median of three measured 200-query release trials. The untimed parity pass compared all 200 queries at both budgets for each version and failed the run on any final logical-ID order or public f64 score-bit difference between fresh and reopened; no mismatch occurred. The loaded generation ID and stable ContentId slot count were checked, and the historical snapshot mask was rebuilt from each canonical manifest. Phase 8C's earlier untimed trace proved candidate-slot and membership parity for sequential versus concurrent search, but **this Phase 8D artifact does not record fresh-versus-reopened candidate slot order**. Final ranking parity is established; separate candidate ranking parity is not directly evidenced. Recall matches Phase 8C's 200-query combined values (99.1% at budget 200, 99.9% at 500) on the identical fixture bytes, even though the earlier runner used an Intel CPU and this runner used AMD. This single synthetic cohort does not resolve the broader cross-CPU consistency question.

Whole-process `VmRSS` after trials was about 903,852 KiB for v1 and 903,972 KiB for v2 (about 883 MiB). GNU `time -v` recorded peaks of 1,218,112 and 1,218,208 KiB (about 1.16 GiB). The process retained fresh, reopened and rebuilt generations together with stores and the exact oracle, so these figures do not isolate production resident cost for one reopened index. No material fresh/reopened query regression appears in these three trials; differences are at most a few percent and are not a speedup claim.

The separately labeled exact fallback measured **10 queries per trial**, three trials: v1 p50 453.797 ms, p95 461.850 ms and 2.20 QPS; v2 p50 475.215 ms, p95 489.247 ms and 2.10 QPS. All 10/10 returned exactly the oracle's IDs and score bits in each trial, with 10 explicit fallback completions. These are unprepared `VersionStore::search_version` calls that resolve the stored snapshot each time; they do not represent a prepared exact search. They make the degraded path visible but are too slow for the compressed-search latency target.

The focused local correctness fixture now covers all remaining Phase 8D gates. A child test process is deliberately aborted after preparing an orphaned temporary generation but before publishing the requested final name; after the parent reopens the store, the prior published/canonical v1 data remains searchable and the final derived name is absent. A second child is deliberately aborted immediately after publishing the final name; the parent loads that generation after the child has gone away and observes zero encoding operations. This is a real subprocess crash boundary, not an in-process flag. The same fixture then corrupts and truncates the published bytes and calls `open_or_rebuild` through the recovery API. The API returns the typed corruption reason, rebuilds from canonical manifests/payloads, and the rebuilt v2 historical search matches the exact IDs and public f64 score bits. Missing and incompatible files remain explicit recoverable cases; no approximate result is silently returned after a derived-index error.

The fixture also runs fresh and reopened generations with direct retrieval at candidate budgets 200 and 500 on identical v1 and v2 queries. It compares candidate slot order, approximate score `f32` bits, final logical-ID order, and exact public `f64` score bits; every sequence matches, and the reopened results match the exact historical oracle for both versions. The timed benchmark remains trace-disabled. The adapter has 13 library tests and one digest test; all pass with Clippy warnings denied. Root tests, adapter tests, formatting, builds, the alternate `vectorforge_public_score` configuration, compatibility checks, and locked dependency-tree checks also pass. The slow unprepared exact fallback (about 454-475 ms p50 on the cloud fixture) remains a documented performance limitation and was not optimized here.

**Acceptance assessment:** the three remaining Phase 8D correctness requirements now pass locally: subprocess interruption before and after publication, end-to-end corrupt-index rejection/rebuild through the recovery API, and fresh/reopened candidate and score-bit parity. Phase 8D can therefore be closed at the experimental adapter boundary. This does not make the adapter a production database, and it does not remove the stated durability limit that directory sync is best effort across filesystems. Real embeddings, AMD/Intel consistency, isolated production memory accounting, and the unprepared exact-fallback cost remain open research/integration requirements. No additional cloud run was needed.

### Focused production-integration proposal (approval required)

1. Keep TurboVec optional and pinned to revision `c3b043b992290ff223b903046af7f6683768241c` behind an adapter feature or separate integration crate. Before enabling it, review the dependency tree, MIT licence compatibility, upstream SIMD/unsafe-code surface, CPU dispatch, and maintenance policy. VectorForge itself remains safe Rust and gains no new production dependency in this checkpoint.
2. Keep `VFST`, `VFSG`, `VFML`, `VFCL`, and `VFPK` canonical. Treat `VFCI` as rebuildable derived data with the existing atomic-publication, checksum, generation-identity, and strict-size checks. On missing, stale, incompatible, or corrupt bytes, expose a named rebuild action or an explicit exact-search fallback and emit the reason; never silently present approximate results as complete.
3. Expose only a small public search configuration: backend selection, candidate budget, and fallback policy. Preserve configurable budgets with **200** as the fast setting and **500** as the conservative high-accuracy setting. Keep payload retrieval direct by default with per-record identity/hash checks; prepared payload caching is opt-in for read-heavy workloads.
4. Reuse unchanged ContentId slots and canonical payloads across historical manifests. Publish a new immutable generation, reopen it without encoding, and retain old generations until an approved retention/garbage-collection policy exists. Validate process-crash recovery and corruption handling on every supported filesystem class.

## Production integration checkpoint

The approved production boundary is now present in the root crate behind the
default `turbovec` feature. `TurboVecIndex` accelerates one unchanged
`Collection`; `TurboVecVersionedIndex` builds one shared generation over named
manifests, applies historical membership masks, retrieves canonical payloads
directly, and expands duplicate logical IDs. Both APIs expose explicit exact
search, configurable 200/500 candidate budgets, `VFCI` save/open/rebuild
validation, atomic publication, and no hidden fallback. `Collection::search` and
`VersionStore::search_version` remain unchanged exact APIs, and HNSW remains an
explicit alternative. `--no-default-features` removes TurboVec for specialized
deployments.

The root integration has deterministic tests for exact public score bits,
duplicate tie ordering, shared historical content slots, persistence/reopen,
and explicit exact comparison. The pinned TurboVec 1.1.2 revision and locked
dependency tree are documented in `docs/production-integration.md`. This is an
API and lifecycle checkpoint, not a claim that synthetic Phase 8C/8D numbers
transfer to real embeddings or every CPU. Real text/code embeddings, AMD/Intel
consistency, upstream unsafe/SIMD review, Windows/Linux release validation, and
one approved focused cloud run remain before public alpha publication.

Artifact SHA-256: v1 `phase8d-persistence.csv` `c4f56a11409f2f44d765c25be0252a8cc6953f9d7bb4ea2fd1785242802aa438`; v2 `phase8d-persistence.csv` `68cf53f11ead67c3c822600b09ccd033de05ca2ba69de8447174472423d00230`.
