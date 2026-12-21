# Production integration and search contracts

This note records the Phase 6 TurboVec integration boundary, public API
contracts, persistence behavior, and platform limitations. The accelerated
path is optional at build time and remains experimental.

## Current integration

The root crate enables the `turbovec` feature by default. `--no-default-features`
removes the dependency for unsupported or dependency-sensitive deployments.
The engine is the internally maintained path crate `crates/turbovec`, copied
from TurboVec 1.1.2 at revision
`c3b043b992290ff223b903046af7f6683768241c`. The public module still exposes:

- `TurboVecConfig::standard()` (500 candidates), `fast()` (200), and explicit
  positive budgets.
- `SearchPolicy::{Fast, Standard, HighRecall, HighRecallCompressed, Exact}`
  through `search_with_policy`. HighRecall is exhaustive compressed
  ForgePrecision at default size 3,000. HighRecallCompressed is an alias.
  Fast and Standard budgets stay 200 and 500. There is no automatic
  routing. Official names are ForgeSearch, ForgeAdaptive, ForgePrecision,
  ForgeExact, ForgeHistory, ForgeStore and reserved ForgeRouter.
- `TurboVecIndex` for an immutable in-memory collection.
- `TurboVecVersionedIndex` for one shared compressed generation over named
  immutable manifests.
- `TurboVecSearch`, which reports hits, candidate count, and whether the
  candidate set was exhaustive.
- Explicit `search_exact` methods for the authoritative exhaustive path.
- Atomic `save`, validated `open`, typed `open_or_rebuild`, checksum and
  generation-identity checks.

TurboVec candidates are never returned as public scores. Every returned hit is
reranked through VectorForge's exact `f64` dot-product contract, with logical ID
tie ordering preserved. Unsupported metrics, unsupported dimensions, changed
canonical collections, missing versions, and invalid derived files return typed
errors; callers choose exact search or an explicit rebuild. There is no hidden
exact fallback.

The canonical object store and manifests remain authoritative. Versioned search
uses membership masks, stable ContentId slots, duplicate logical-ID expansion,
and `ObjectStore::read_direct_payloads`. Query validation stays O(d) and does
not call exhaustive `Collection::search`. Prepared historical search keeps the
resolved collection in memory and is a separate latency and memory path from
disk-backed search. The compressed file is `VFCI` version 1, with the pinned
TurboVec revision, dimension, metric, generation identity, ordered ContentIds,
serialized TurboVec bytes, and a SHA-256 digest. Publication writes and syncs a
temporary file, creates the final name without replacement, and ignores
orphaned temporary files. Directory-entry durability is best effort on
platforms where the standard library cannot sync a directory.

Independent prepared indexes remain the latency-sensitive path. Shared-
generation indexes remain the storage-efficient historical path. Native
immutable segmented compressed search is retired from active production
development and preserved as research evidence.

Search configurations and measured recall are in
`docs/search-configuration.md`. Attribution is in `docs/attribution.md`.
Known limitations are in `docs/known-limitations.md`. The architecture
decision is `docs/adr/0016-internal-turbovec-engine.md`.

## Dependency and safety review

The default dependency is the path crate `turbovec` 1.1.2. The root lock file
no longer records a git source for that crate. Direct TurboVec dependencies
remain `ordered-float`, `rand`, `rand_chacha`, `rayon`, and `statrs`. The
copied `src/`, `tests/`, and `LICENSE` match the audited upstream revision.
Upstream MIT copyright and license notices are preserved.

`vectorforge` itself adds no `unsafe` code. TurboVec's SIMD, packing,
persistence and pointer-oriented code remain outside VectorForge's safe-Rust
boundary. The public-alpha line-by-line review is
`docs/simd-safety-public-alpha.md`. Runtime dispatch uses
`is_x86_feature_detected!` and aarch64 feature checks, with scalar
fallbacks. The crate refuses to compile on non-64-bit targets. Clippy on
the unmodified copy reports 77 library findings, mostly
`too_many_arguments`, `is_multiple_of`, `div_ceil`, and constant-chunk
suggestions. Those findings were classified and left unchanged so the
parity source does not diverge from upstream.

CPU feature detection and actual dispatch remain upstream concerns. Windows
and Linux builds must be checked in CI; real embeddings and AMD/Intel
consistency are still required before performance is presented as portable.

## API and lifecycle decisions

1. Keep `Collection::search` and `VersionStore::search_version` exact and
   backwards-compatible.
2. Select TurboVec explicitly through the existing index API; keep HNSW as an
   explicitly selected alternative rather than silently routing to it.
3. Keep 500 as the standard candidate budget and 200 as the fast measured
   setting. ForgePrecision uses exhaustive compressed candidate selection
   and a default shortlist of 3,000, bounded by eligible unique contents.
   Do not advertise either as a universal recall guarantee.
4. Reuse ContentIds and canonical payloads across versions. Do not duplicate
   vectors inside a derived index and do not claim physical copy-on-write for
   compressed allocations.
5. Treat `VFCI` files as rebuildable derived data. Missing, stale, incompatible
   or corrupt files are rejected; recovery is an explicit rebuild or exact
   search decision. No retention collector or compaction system is introduced.
6. Keep public VectorForge APIs unchanged by the internal crate boundary.

## Validation completed and still required

Completed locally on this branch: root default and no-default tests, Clippy
with warnings denied, formatting of `vectorforge`, locked builds, the
quickstart example, external-versus-internal parity of encoded bytes,
candidate order, approximate score bits and exact rerank IDs, historical
membership and duplicate logical-ID expansion, persisted-index reopening,
corruption rejection, batched canonical payload reads, and prepared versus
disk historical search.

Still required before calling this a usable public alpha:

- real text and code embedding fixtures under compatible public licences;
- clustered recall policy confirmation on additional fixtures if a 99% target
  is later required;
- matched AMD and Intel runs, encoded-byte checksums, candidate traces, exact
  reranking, recall, latency, throughput, and isolated memory measurements;
- Windows and Linux release builds with the default and disabled feature sets;
- continued unsafe/SIMD review beyond the completed local upstream suite;
- README/API/example review, reproducible benchmark instructions, known
  limitations, contribution guide, security policy, and repository-history
  secret review.

Heavy real-embedding validation must use one approved GitHub Actions workflow;
no cloud benchmark is launched by this change.

## Private alpha checklist and roadmap

The alpha milestone is preparation only. Before publication, the maintainer
must approve the release branch, repository visibility, version/tag plan,
third-party attribution, release notes, and the final known-limitations list.
Do not start Phase 7 without approval.
