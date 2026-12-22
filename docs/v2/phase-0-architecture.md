# VectorForge V2 Phase 0: version-control architecture

Status: Phase 0 architecture and research record. V2.1 implementation status is recorded at the end; this document does not authorize future implementation.

## Scope and design constraints

V2 adds version-control semantics around the existing canonical vector store. It does not replace exact search, change the public release, or make compressed indexes authoritative. Canonical `ContentId` payloads and manifests remain the source of truth; `Collection::search` and exact historical search remain the correctness oracle. HNSW is retired from active development, ForgeRouter stays deferred, and SCC and Gitty remain outside the core.

The initial V2 scope should deliver immutable commit ancestry, named movable branch references, detached access, explicit rollback, deterministic manifest merge planning, and a crash-aware branch-head publication protocol. Safe destructive garbage collection and compressed-generation reuse require separate evidence gates. No third-party version-control or Prolly-tree dependency is proposed.

## Current architecture audit

| Component | Implemented contract | V2 consequence |
| --- | --- | --- |
| `ContentId` (`src/content.rs`) | SHA-256 identity format 1 over a domain-separated header, dimension, and exact little-endian `f32` bits. It distinguishes positive and negative zero. It is a payload identity, not a logical row ID or model identity. | Preserve its format and meaning. Model provenance cannot be inferred from this digest. |
| `ObjectStore` (`src/store.rs`) | Fixed-dimension store, content-indexed immutable `VFSG` segments, batch deduplication, segment/object integrity checking, and single-writer assumption. It has no deletion or reachability model. | New canonical objects must be durable before a commit can become branch-reachable. Segment reclamation is a compaction operation, not per-object unlink. |
| `Manifest` (`src/manifest.rs`) | Full ordered logical-ID-to-`ContentId` mapping with dimension and metric. `compare` classifies unchanged, modified, added, and removed IDs; it reports row movement and reads no payloads. Manifest bytes have a digest trailer. | Use the logical-ID map as the merge unit. Keep manifest digest distinct from commit identity. |
| `VersionStore` (`src/version.rs`) | Publishes immutable named manifest files under `versions/`; names cannot be overwritten. Resolving versions verifies referenced object segments. There is no parent metadata, branch pointer, ancestry, rollback, merge, or GC. Existing code assumes one writer and documents weaker Windows directory durability. | Preserve existing named-version files. Add separate commit and branch namespaces; never reinterpret or overwrite `v-*.vfml`. |
| `TurboVecVersionedIndex` (`src/turbovec.rs`) | Builds a compressed generation over unique content IDs across supplied manifests, assigns slots by first encounter (version argument order, then manifest record order), and stores a per-version logical-ID-to-slot map. VFCI v1 binds dimension, metric, bit width, pinned TurboVec revision, ordered content IDs, index bytes, and checksum. | A branch commit does not automatically define a reusable index generation. Membership and generation identity remain separate. |
| Search policies | Fast and Standard use bounded candidate budgets; HighRecall/HighRecallCompressed use exhaustive compressed candidate selection followed by exact sequential `f64` reranking; Exact is exhaustive canonical search. | Preserve all policies and exact score authority. No policy routing change is part of V2. |
| Persistence | Existing files use immutable publication patterns and checksums. Process-kill evidence is not a power-loss guarantee; platform-specific directory sync limitations are documented. | Branch-head replacement needs an explicit durability contract and platform capability reporting. |

### Existing documentation corrections required

The following statements are historical but inaccurate as descriptions of the current tree and should be corrected in the owning documents during a separately reviewed documentation pass:

1. `docs/adr/0003-versioning-is-not-in-v0.1.md` says there is no hash, snapshot, or historical query and that versioning is not in v0.1. `ContentId`, `Manifest`, `VersionStore`, and exact historical search now exist. Preserve the ADR's original decision as historical context and add a dated superseding status.
2. `docs/specs/collection-manifest-v1.md` says publishing a manifest name is a later ticket. Named immutable publication is implemented by `VersionStore` and specified in `docs/specs/named-versions-v1.md`.
3. `docs/adr/0010-named-versions.md` remains accurate for immutable named manifest files but must not be used to imply branches or ancestry exist.
4. `ARCHITECTURE.md` describes a “Version” as an immutable ID with parents while also documenting named manifest files. That definition is aspirational and should be explicitly labelled proposed until V2 commit objects exist.
5. `ROADMAP.md` milestone rows 07, 08, and 10 describe older HNSW index edits, shared approximate-index experiments, and initial branches. The current tree has a retired HNSW path, a TurboVec-derived historical shared generation, and immutable named versions. Rebaseline those rows against current implementations before V2.1 planning; do not mark a branch or merge capability complete based on named manifests.

## Proposed object model

All V2 objects are immutable and content-addressed. A branch is a mutable reference to a commit. The first format should use distinct types and namespaces for manifest IDs, commit IDs, and branch names.

### Manifest identity

`ManifestId = H(domain || canonical_manifest_bytes)` where `H` is the existing SHA-256 convention and the domain includes a new format identifier. A manifest is the complete logical snapshot: dimension, metric, optional declared embedding-space metadata, and canonical records sorted by logical ID. Existing VFML v1 bytes and named files remain readable and immutable. A V2 manifest format must have its own magic/version and canonical encoding; it must not silently reinterpret VFML v1.

Sorting V2 records by logical ID makes snapshot identity independent of insertion order. This is a proposed V2 rule; existing V1 record order remains part of V1 bytes and resolution order. Merging does not use row position as identity.

### Commit identity

`CommitId = H(domain || canonical_commit_bytes)`. A commit contains:

- a format version;
- one `ManifestId`;
- zero, one, or two ordered parent `CommitId`s (root, ordinary, or two-parent merge);
- optional author/committer metadata and timestamp, treated as descriptive fields;
- a message or operation descriptor.

The exact inclusion and canonical encoding of metadata is an open ADR decision. If metadata is included, changing it creates a distinct commit ID even when the manifest and parents are unchanged. Parent order is significant and must be stable. Reject more than two parents in the initial format. A commit never stores vector payloads.

Commit ID is separate from manifest ID: the same snapshot can be committed from different parents or with different provenance, while the manifest identity continues to identify only snapshot content. This supports no-op commits only if explicitly requested; default commit creation should reject a commit whose manifest and parent are unchanged unless the caller asks for an audit event.

### Branches, labels, rollback, and detached access

- `refs/heads/<validated-name>` points to one `CommitId` and is the only mutable history pointer in the first release.
- Creating a branch stores the selected current commit ID. It does not copy payloads or manifests.
- A branch update is compare-and-swap: it succeeds only if the on-disk current head equals the caller's expected old head (or is absent for create).
- Deleting a branch removes only the reference. It does not immediately delete any commit or payload.
- Existing `versions/v-<name>.vfml` labels remain immutable V1 references to manifests, not branch refs. They are permanent GC roots unless a separately designed deletion policy is approved.
- Detached historical access takes an explicit `CommitId`; it resolves that commit's manifest and never changes a branch.
- Rollback is a new commit on the current branch whose manifest is the selected historical manifest and whose parent is the current head. Moving a branch backward is a separate force-update operation and must be named as such, require the expected old head, and be disabled by default.

### Ancestry and common ancestor

History is a directed acyclic graph with parent edges. A root commit has none; ordinary commits have one; merge commits have two. Common-ancestor lookup computes all lowest common ancestors (LCAs), not merely the first traversal match. If there is exactly one LCA, use it as the merge base. Criss-cross histories can have multiple incomparable best common ancestors; the first merge implementation must return `AmbiguousBase` and make no writes. Recursive/virtual merge bases are deferred until a deterministic algorithm is separately specified and tested. Missing parents or cycles are integrity errors.

## Three-way merge contract

Merge input is `(base, ours, theirs)` selected by two branch heads and their unique LCA. Compare records by logical ID, with `None` representing absence. Per ID, let `B`, `O`, and `T` be optional `ContentId`s:

| Base | Ours | Theirs | Result |
| --- | --- | --- | --- |
| x | x | x | x, unchanged |
| x | y | x | y, ours-only change |
| x | x | y | y, theirs-only change |
| x | y | y | y, identical concurrent change |
| x | y | z, where y ≠ z | conflict: divergent modification |
| absent | y | absent | y, ours-only addition |
| absent | absent | y | y, theirs-only addition |
| absent | y | y | y, identical addition |
| absent | y | z, where y ≠ z | conflict: same-ID divergent addition |
| x | absent | x | absent, ours-only deletion |
| x | x | absent | absent, theirs-only deletion |
| x | absent | absent | absent, both deleted |
| x | absent | y, where y ≠ x | conflict: delete/modify |
| x | y, where y ≠ x | absent | conflict: modify/delete |

An explicit resolver may select `ours`, `theirs`, a provided validated `ContentId`, or deletion for each conflict. No “last writer wins,” row-order tie break, score-based choice, or implicit delete-wins rule is allowed. Resolutions are keyed by logical ID and bound to the exact base/ours/theirs commit IDs; a stale plan must be rejected.

Before per-record merge, dimension and metric must agree across all three snapshots. A mismatch returns a global incompatibility error and no merge plan. If both manifests declare embedding-space/model fingerprints, unequal fingerprints are incompatible. Missing/unknown fingerprints remain unknown: the system must not infer model compatibility from vector values, dimension, or ContentId. The default can permit structural ID/ContentId merge with an explicit `EmbeddingSpaceUnknown` diagnostic; callers requiring semantic compatibility must supply a matching declared fingerprint. Whether V2 metadata is mandatory is an open decision.

### Dry-run and publication

`plan_merge` is pure and read-only: it reads commit objects and manifest records, produces a deterministic merged logical map plus sorted conflict and diagnostic lists, and writes no objects, manifests, commits, caches, or refs. A resolved plan is immutable and records the exact inputs and selected conflict outcomes. `publish_merge` validates the plan inputs and expected target head again, writes/validates referenced canonical payloads and manifest, writes the two-parent commit, then compare-and-swaps the target branch. Losing the head race returns `StaleHead`; the immutable outputs become unreachable and are retained for later GC. A failed/aborted merge never moves a branch.

## Persistence and crash consistency

### Required publication order

1. Validate the source branch heads, unique LCA, merge/base metadata, dimensions, metric, all result references, and target branch expected head.
2. Publish any new immutable object segment(s); sync each file and the containing object directory where the platform supports the required barrier. Reopen/verify every referenced `ContentId` before proceeding.
3. Publish the complete immutable manifest file. Sync file and parent directory where supported.
4. Publish the immutable commit object referencing the manifest and parents. Sync file and commit-object directory where supported.
5. Acquire/hold the branch-ref writer lock; reread and verify the expected old head while holding it.
6. Write a complete temporary ref file in the same directory, flush/sync it, atomically replace the branch ref, then sync the refs directory. No ref bytes are modified in place.
7. Release the lock and report the durability level actually achieved.

The decisive invariant is: every visible branch head names a valid commit, its manifest exists and verifies, and every `ContentId` in that manifest resolves to verified canonical payload bytes. Publication may leave unreachable immutable objects after a crash; it must not publish a ref before its dependencies.

### Recovery table

| Interruption point | Expected restart state |
| --- | --- |
| Before object publication | Old branch head; no visible new canonical objects. |
| During temp object/manifest/commit write | Old head; ignore or quarantine incomplete temp files; never treat them as objects. |
| After dependency publication, before ref replacement | Old head; complete but unreachable objects/manifest/commit may remain. Do not delete during ordinary open. |
| During atomic ref replacement | Ref is either old or new under filesystems that provide atomic same-directory replacement; validate the referenced closure on open. |
| After ref replacement, before refs-directory durability barrier | Process restart sees a valid old or new ref; after power loss, persistence is platform/filesystem dependent and must be reported as unconfirmed if the directory barrier cannot be made. |
| Ref points to missing/corrupt commit, manifest, or payload | Treat store as corrupted; do not silently fall back, clear the ref, or return an empty snapshot. Offer read-only diagnosis and explicit repair tooling later. |

Existing `VersionStore::publish_version` demonstrates immutable manifest publication but does not supply branch CAS or Windows power-loss durability. Existing process-kill tests do not prove power-cut safety. Atomic rename alone does not prove durable directory metadata. The initial V2 guarantee should state exact process-crash and power-loss boundaries for each supported OS/filesystem; where directory sync is unavailable through the supported API, return a visible “published, durability unconfirmed” outcome rather than claiming power-loss durability.

Cross-process writers are an unresolved safety boundary. A process-local `&mut VersionStore` is insufficient for CAS across separate store handles. Before implementation, choose and document either (a) an OS-backed exclusive writer lock with stale-lock-safe release semantics or (b) explicit single-process exclusive ownership and fail closed when another process owns the store. Do not implement a lock using a removable marker file without solving stale ownership and PID reuse.

## Reachability, retention, and garbage collection

Phase 0 authorizes no destructive collector. Design for a future dry-run mark-and-sweep and make every retention root explicit. Persistent reference counts are not recommended initially: a crash between increment/decrement and object publication can leak or prematurely free data, while counts do not by themselves handle ancestry and prepared readers.

### Roots and graph traversal

Mark all commits reachable from:

1. every branch head;
2. every explicitly retained immutable named version, by retaining its manifest and its payloads;
3. user-created retention/tag refs, if later added;
4. active prepared snapshot/search leases;
5. in-progress publication roots held under the writer protocol.

For every marked commit, mark its manifest and recursively mark all parents. For every marked manifest, mark each unique `ContentId`. This makes branch ancestry a retention root, so deleting/moving a branch head does not automatically destroy its history while a descendant commit remains reachable. A “shallow history” or squash operation would require a separate explicit feature.

VFCI generations are derived and rebuildable. Their liveness derives from active handles and explicit cache-retention policy, never from being the only copy of canonical data. Cache corruption or absence cannot make canonical history unavailable.

### Segment compaction and safety

ObjectStore stores many objects in immutable segments. Marking individual ContentIds is not equivalent to unlinking individual files. Reclaiming any segment requires a new compacted segment containing only marked objects, verified/reopened against the intended object set, then an atomic index/segment-set publication protocol. Do not delete source segments while a reader may still use their location map or an open handle. A first collector should only report reclaimable bytes and candidate segment sets; actual compaction/deletion is a separate milestone with crash recovery, reader lease, and Windows-open-handle design.

Dry-run output must bind to a store generation/ref snapshot, enumerate roots and marked/unmarked commit/manifest/content/cache IDs, estimate reclaimable bytes by whole segment, identify active leases and in-flight writers, and state that a later run may differ. If the root snapshot changes before execution, abort. Recovery must prefer leaks over loss: interrupted compaction leaves both old and new segment sets until an authoritative publication record selects one.

## Compressed historical generation reuse

Canonical object and manifest data remain authoritative; exact `f64` reranking remains mandatory for approximate candidates. VFCI is a checksummed, versioned, rebuildable derived artifact. Existing Fast, Standard, HighRecall/ForgePrecision, and Exact policies remain compatible.

Current generation identity hashes dimension, metric, bit width, pinned TurboVec revision, and the ordered `ContentId` slot list. `TurboVecVersionedIndex::build` creates that list by first encounter across the caller-provided version sequence and each manifest's row sequence. Thus equal mathematical content sets can produce different slot orders and different IDs. Existing identity does not include a model fingerprint or explicit calibration-policy identifier; VFCI v1's bit width and pinned engine revision are not evidence that arbitrary calibration outputs match.

Proposed V2 generation contract:

- Keep logical membership (`logical ID -> ContentId`) separate from physical generation slots.
- Define a canonical generation input: sorted unique `ContentId`s plus dimension, metric, engine revision, encoding configuration and calibration contract. Only after proving deterministic calibration and byte-stable encoding may that tuple become the reusable generation key.
- A snapshot-specific membership map binds visible logical IDs to generation slots. Two snapshots can reuse a generation only when every key input and exact slot mapping is equal.
- Added content may require a new generation. Removed content can leave an over-complete superset generation with a snapshot membership mask only if the adapter proves masked-out entries cannot be returned and all memory/quality bounds remain valid. Otherwise rebuild.
- Do not use TurboVec positional slots as stable IDs. `swap_remove` moves slots; adapter mappings must be rebuilt after mutation. Study `add`, `remove`, `swap_remove`, prepare/calibrate, serialization, and reload behavior before proposing incremental encoding.
- Compare incremental add/remove output to a full rebuild on identical canonical inputs, including exact encoded bytes where the API promises determinism, candidate/recall behavior, and exact reranked output. If the calibration or insertion history changes encoded output, no content-set-only reuse claim is valid.
- A search handle captures one immutable commit/manifest and one matching membership/generation pair. Branch movement after handle creation cannot alter its results.

Research questions: deterministic slot ordering and calibration; whether TurboVec add/remove can preserve encoding invariants without slot churn; safe superset masks for removed members; generation cache naming; parity after serialization/reopen; concurrency and lease behavior; worst-case extra RAM from shared supersets. These are evidence gates, not assumptions.

## Compatibility and migration

1. Keep all existing V1 `VFML` manifests and `versions/v-*.vfml` immutable and readable. Never overwrite or rename them.
2. Add V2 commit and branch formats in new directories/magics, with explicit checksums, size limits, canonical encoding, and unknown-version errors.
3. A V1 named version may be imported as a root commit referencing the existing manifest bytes/digest. The import map is explicit and idempotent; the source named version remains intact. Imported root commits have no parent and do not claim historical ancestry before import.
4. Import must validate every referenced object before the new branch can point to the root commit. Missing/corrupt V1 dependencies block import.
5. Existing callers and exact search APIs retain behavior. New V2 APIs are additive and initially opt-in. No transparent conversion on `VersionStore::open`.
6. Do not delete or GC V1 named manifests during migration. Their permanence is a current API behavior; changing that needs an explicit compatibility decision.
7. Unknown embedding/model provenance remains unknown after migration. No model compatibility is synthesized from vector shape or values.

## Evaluation methodology (future, not executed)

### Workload matrix

Use 10K, 50K, 100K, and 1M logical vectors. For each size, include dimensions 128, 768, and 1536 where memory permits; at least 1, 4, and 16 active branches; linear, balanced-divergent, and high-divergence histories; 0.1%, 1%, 10%, and 50% replacements; independent additions; same-ID conflicting additions/modifications; delete/modify conflicts; identical concurrent changes; and repeated merges. Use fixed dataset and operation seeds and record payload duplication rate, ContentId uniqueness, and manifest sizes.

The 1M-vector workload is cloud-only future evaluation. Do not execute any of these workloads during Phase 0.

### Metrics and acceptance gates

- correctness: merge table exhaustiveness, deterministic output bytes, stable ordering, no unresolved conflict publication, ancestry/LCA correctness, expected-head race behavior;
- durability: injected process interruption at every write/sync/ref boundary; reopen closure integrity; platform/filesystem stated separately; power-cut claims only with an appropriate harness;
- storage: bytes per version, shared-object ratio, segment compaction write amplification, orphan bytes, retained-history bytes, derived-index bytes;
- operations: branch create/delete/rollback, manifest diff/merge-plan/publish latency (p50/p95/p99), peak RSS, bytes read/written, reopen and recovery time;
- index reuse: generation-build time, reuse hit rate, full rebuild versus incremental path, cache bytes, membership-mask build cost, exact result equivalence, recall@k against exact scan, and latency distributions across all supported search policies;
- GC: dry-run agreement with an independent reachability oracle, no reclamation of any marked object, segment-level reclaimed bytes, concurrent reader behavior, restart at compaction stages.

No performance threshold is approved in Phase 0. Report raw measurements and repeat dispersion; do not infer broad performance from a single vendor or runner.

## Primary-source survey

| System/source | Relevant finding | Limit when applying to VectorForge |
| --- | --- | --- |
| Git data model, commit objects, refs, `update-ref`, `merge-base`, and `prune` | Git separates immutable hash-addressed objects from mutable refs; commits carry parent IDs; ref updates can verify an expected old ID; history can have multiple best merge bases; prune uses reachability from refs. | Git's file tree and blob model is not the same as a vector manifest. Its ref transaction rules do not prove VectorForge filesystem durability. [Git data model](https://git-scm.com/docs/gitdatamodel), [commit-tree](https://git-scm.com/docs/git-commit-tree), [update-ref](https://git-scm.com/docs/git-update-ref), [merge-base](https://git-scm.com/docs/git-merge-base), [prune](https://git-scm.com/docs/git-prune). |
| Dolt storage-engine docs and Prolly Tree material | Dolt combines a commit graph with content-addressed, history-independent tree nodes; equal subtree hashes enable structural sharing and efficient diff. | This is a data structure and database-specific layout, not a drop-in design requirement. VectorForge's current full manifest is small/simple and should be measured before introducing a Merkle tree. The described Dolt vector/proximity work is exploratory implementation writing, not independent evidence that it fits this engine. [Dolt storage engine](https://www.dolthub.com/docs/architecture/storage-engine/), [Proximity Map discussion](https://www.dolthub.com/blog/2025-06-23-vector-index-deep-dive/). |
| Decibel | Evaluates branchable relational datasets and alternative versioned physical layouts, emphasizing overlap-aware storage and cross-version operations. | Relational tuple storage, SQL semantics, and its benchmark results do not establish VectorForge's vector/index behavior. [Decibel paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5278666/). |
| DataHub and dataset-versioning work | Frames dataset history as a directed version graph and analyzes storage/recreation trade-offs for dataset collections. | DataHub is a collaborative platform and broader system; its claims and heuristics are not local measurements for this library. [DataHub paper](https://arxiv.org/abs/1409.0798), [dataset versioning study](https://arxiv.org/abs/1505.05211). |
| MatrixOne data-branch docs and paper | Provides database branch lineage and branch-oriented data operations; docs describe lineage/LCA and note operation granularity limitations. | A SQL/cloud database's branch model, current docs, and product claims are not equivalent to local embedded file-store semantics. [MatrixOne Git for Data docs](https://docs.matrixorigin.cn/mo/en/v26.4.2.5/MatrixOne/Overview/feature/git-for-data.html), [paper](https://arxiv.org/abs/2604.03927). |
| SQLite atomic-commit documentation and crash-consistency research | Durable publication depends on ordered file and directory flushes and on the operating system/filesystem/device contract; atomic rename alone is not a power-loss proof. | SQLite's journal protocol is not an implementation recipe for VectorForge's refs. The claims must be tested on supported platforms and stated at the supported durability level. [SQLite atomic commit](https://www.sqlite.org/atomiccommit.html), [TxFS](https://www.usenix.org/conference/atc18/presentation/hinger). |
| IPFS pinning/lifecycle documentation | Content-addressed data is not necessarily retained: explicit roots/pins protect data from GC. | IPFS is a distributed block network with different rooting and availability semantics; only the explicit-root lesson transfers. [IPFS persistence](https://docs.ipfs.tech/concepts/persistence/), [data lifecycle](https://docs.ipfs.tech/concepts/lifecycle/). |

Research wording is limited to claims supported by those sources. No external performance result is treated as verified for VectorForge.

## Architecture decisions proposed for review

### ADR V2-0001: Separate snapshot and commit identities

**Decision:** Keep `ManifestId` as snapshot identity and introduce a distinct immutable `CommitId` that includes parent IDs and references one manifest. **Reason:** Snapshot equality and historical event/ancestry identity answer different questions. **Consequence:** Identical content may have multiple commits, and GC traverses both commits and manifests. **Open:** Exact metadata inclusion/canonicalization and no-op commit policy.

### ADR V2-0002: Branches are compare-and-swap refs

**Decision:** A branch name is a mutable ref to a commit; every update requires expected old head. V1 named versions remain immutable labels. **Reason:** Preserves current compatibility while allowing concurrent histories. **Consequence:** Need a real writer exclusion/locking contract and atomic same-directory replacement. **Open:** Cross-process locking and OS durability guarantees.

### ADR V2-0003: Initial merge is a pure, explicit three-way operation

**Decision:** Merge by logical ID and optional ContentId with the table above; dry-run is read-only; unresolved or ambiguous-base merges cannot publish. **Reason:** Deterministic behavior and no silent conflict policy. **Consequence:** Some histories require user resolution or are unsupported. **Open:** Multiple-LCA recursive merge and embedding metadata schema.

### ADR V2-0004: Mark-and-sweep design, no deletion in Phase 0

**Decision:** Use reachability from branches, permanent named versions, explicit retention roots, and active leases. Start with dry-run only. **Reason:** Object/manifest/commit graphs are explicit; persistent refcounts add crash coupling. **Consequence:** Segment reclamation needs compaction and reader coordination. **Open:** Retention policy, leases, cross-process readers, compaction transaction/recovery.

### ADR V2-0005: Compressed indexes remain derived and reuse is gated

**Decision:** Preserve canonical manifests/payloads and exact reranking; VFCI absence/corruption means rebuild or explicit exact fallback. Reuse is allowed only after generation inputs, calibration, slot order, and membership binding are proven. **Reason:** Current first-seen slot order means content-set equality alone does not establish byte identity. **Consequence:** V2 correctness does not depend on index reuse. **Open:** Stable canonical slot map, deterministic calibration, incremental parity, cache retention and concurrent leases.

## Decision closure (maintainer-approved direction)

These decisions supersede the “open” labels above for V2.1 planning. They were approved before implementation; the remaining questions listed below are genuine implementation boundaries.

### ADR V2-0001 closed: commit identity and canonical metadata

`ManifestId` and `CommitId` are distinct. V2.1 keeps V1 manifest bytes unchanged and identifies a V1 manifest by its existing SHA-256 trailer. A commit record uses the `VFCM` magic, format version 1, fixed little-endian fields, explicitly tagged optional fields, an ordered parent list, and a SHA-256 checksum. The identity is:

```text
CommitId = SHA-256("VectorForge commit identity v1\\0" || canonical_commit_body)
checksum = SHA-256(canonical_commit_body)
```

The body contains, in this exact order: `VFCM`; `u16` format version; 32-byte ManifestId; `u16` parent count; each 32-byte parent ID in caller-provided semantic order; timestamp presence byte and, when present, signed `i64` Unix seconds plus `u32` nanoseconds; author presence byte and, when present, `u32` UTF-8 byte length plus bytes; message presence byte and, when present, `u32` UTF-8 byte length plus bytes. The checksum trailer follows the body. Every listed field participates in CommitId; optional absence is encoded distinctly from presence, including an empty author or message. No machine clock, locale, map iteration, or implicit metadata is added by the encoder. Nanoseconds must be below 1,000,000,000. Strings are identity-bearing UTF-8 byte sequences; no Unicode normalization is performed. Parent order is significant. V1 allows zero through 1,024 parents so the record representation can express root, ordinary, and multi-parent commits; merge policy is a later phase.

Canonical validation requires exact length, valid UTF-8, bounded strings and record size, supported version, valid timestamp, unique parents, valid checksum, and a recomputed CommitId match. Version 1 has no reserved fields. The decoder rejects unknown option tags and trailing bytes. Metadata is descriptive only; author and message do not confer authority. The exact limits and byte layout are specified in [`commit-record-v1.md`](../specs/commit-record-v1.md).

### ADR V2-0002 closed for V2.1; branch locking remains deferred

V2.1 publishes immutable commit files only. It introduces no branch refs and therefore no mutable cross-process ref protocol. Commit files are created through the existing same-directory temporary-file, file-sync, hard-link, and parent-directory-sync helper. Identical duplicate publication is idempotent after byte verification; an existing ID with different bytes is an integrity/collision error. Process interruption before the final hard link leaves no visible commit; interruption after linking leaves a complete commit with directory durability governed by platform behavior.

Branch refs remain blocked on an evaluated cross-process writer lock. An existence-only lock file is rejected. An OS-backed lock library/platform API assessment and a failure/restart contract are required before refs ship. On Unix, successful parent-directory `sync_all` is reported as the available directory barrier, not a universal power-loss guarantee. On Windows, the standard-library helper cannot sync directory entries; publication can be visible and file-synced while power-loss persistence of the directory entry remains unconfirmed. Process-kill recovery and power-loss durability are separate claims.

### ADR V2-0003 closed for initial merge policy

Initial merge planning must reject multiple best common ancestors with a typed `AmbiguousBase` result. It may not select the first traversal result. Merge implementation is not part of V2.1.

### ADR V2-0004 closed for retention default

All reachable commits, all existing immutable named versions, and the canonical objects they reference are retained by default. No destructive history pruning, object deletion, or GC occurs without an explicit retention policy and separate authorization. V2.1 performs no GC.

### ADR V2-0005 closed for index reuse safety

Compressed generations are reused only when engine/configuration compatibility, exact ContentId-to-slot mapping, and snapshot membership integrity are established. Otherwise derived data is rebuilt. Equal content sets alone do not prove the same encoded generation. No index code changes are in V2.1.

### Embedding-space metadata

V2 manifests may carry an optional, explicit embedding-space identifier (opaque application-defined UTF-8 identifier with a documented length limit in the eventual manifest format). Missing means unknown, not compatible. If both sides provide unequal identifiers, a future merge must reject them unless the caller selects an explicit reviewed override policy. V2.1 references existing V1 manifests, which have no such field; their embedding-space identity remains unknown. No identifier is inferred from vector values, dimension, metric, or ContentId. V1 manifest bytes and behavior remain unchanged.

## Phase V2.1 specification: immutable commits

V2.1 adds distinct `CommitId` and `ManifestId` newtypes and immutable commit files under a new `commits/c-<lowercase-hex>.vfcm` namespace. The canonical record and identity rules are specified in [`commit-record-v1.md`](../specs/commit-record-v1.md) and ADR 0017. Commit files do not contain vector payloads. They point to a manifest identity; manifests continue to name canonical payloads by existing ContentIds.

Publication requires the referenced manifest to be present under one or more existing immutable named-version files, decode correctly, and resolve successfully against the existing ObjectStore. Every direct parent must exist and decode. An ancestry walk rejects missing/corrupt ancestors, duplicate/cyclic ancestry, and a candidate ID already present in its parent closure. Commits are immutable and never replace existing files. Reopening verifies format, bounded length, checksum, identity, and parent/manifest availability when history validation is requested.

Existing named versions enter V2 history only as explicit root commits referencing their manifest identity. No ancestry is invented before that root. Their original `v-*.vfml` files are never rewritten. Two names with identical manifest bytes map to the same ManifestId and can be imported as the same snapshot; this does not imply one existed before the other.

### Durability contract for commit files

The complete temporary file is flushed and file-synced before an immutable hard link publishes the final name. On Unix, the parent directory is synced after publication; a directory-sync error means the commit name is already visible but durability is unconfirmed. On Windows, the standard library cannot sync the parent directory; success confirms process-visible publication and file sync, not persistence of the directory entry across power loss. Process-kill tests can verify old-or-complete visibility and reopening, but do not establish power-loss safety. No branch pointer is written in V2.1.

### Decisions still open but not blocking V2.1

- Cross-process writer locking is required before V2.3 mutable branch refs, but not for immutable, collision-safe commit publication.
- Merge resolution and embedding-space override policy are required before merge implementation, not before storing commit records.
- GC retention beyond the approved preserve-all default is deferred; no deletion path is implemented.
- Canonical V2 manifest format/version, including embedding-space field encoding, is deferred. V2.1 references the existing immutable V1 manifest identity without rewriting it.
- Multiple-LCA merge synthesis remains unsupported by explicit decision.

The first four items are scoped boundaries, not permissions to weaken validation. V2.1 is implemented; the proposal below is retained as historical planning and is superseded by the public V2.2 issue sequence.

## Earlier dependency-ordered implementation proposal (superseded)

| Ticket | Depends on | Deliverable and acceptance criteria |
| --- | --- | --- |
| V2.1 Formats and typed IDs | Phase 0 review; V2-0001 | New bounded canonical manifest/commit encoders and decoders; explicit domain-separated IDs; malformed/unknown versions reject; V1 bytes unchanged; round-trip and golden-byte tests. |
| V2.2 Read-only graph and V1 import | V2.1 | Load/validate commits, parents, manifests, and payload closure; import V1 named version idempotently as root; missing dependencies reject; detect missing parents/cycles; no ref mutation. |
| V2.3 Branch refs and CAS publication | V2.1–2.2; V2-0002 | Create/list/read/update/delete refs with expected-head checks; failure/race leaves old head; crash-injection at every boundary; exact per-platform durability report; no public behavior regressions. |
| V2.4 Ancestry and diff | V2.2 | Deterministic all-LCA traversal, unique-base result, explicit ambiguous-base error; diff by logical ID/ContentId; bounded memory and cancellation/limits. |
| V2.5 Merge planner | V2.4; V2-0003 | Exhaustive decision-table tests; sorted deterministic output; compatibility checks; unresolved conflicts have no side effects; stale plans reject. |
| V2.6 Explicit resolution and merge publication | V2.3, V2.5 | Resolver bound to exact inputs; verify all selected content; publish manifest/merge commit then CAS target; stale target or injected interruption never exposes incomplete closure. |
| V2.7 Reachability diagnostics | V2.2–2.3; V2-0004 | Read-only GC report over all root classes and active leases; independent graph oracle agrees; changed roots invalidate report; no deletes. |
| V2.8 Segment compaction prototype | V2.7 and separate approval | Only after read leases and publication/recovery protocol are approved; compact whole segments, verify object set, crash-inject and retain old segments until commit. No automatic deletion. |
| V2.9 Generation identity investigation | V2.2; V2-0005 | Test canonical ordering/calibration and VFCI reopen parity; compare incremental changes with full rebuild; report reuse eligibility without changing default search. |
| V2.10 Optional safe generation reuse | V2.9 and separate approval | Implement only proven reuse keys, membership masks, leases, invalidation and exact-result equivalence; preserve all existing search policy outputs/contracts. |

The issue plan at [`github-plan.md`](github-plan.md) and the V2.2 sequence in the completion status below supersede this proposal.

## Historical open questions and remaining risks

1. The metadata inclusion and encoding question is closed by ADR 0017 and the VFCM v1 specification.
2. V2 manifests may omit embedding-space identifiers; omission means unknown. The canonical V2 manifest format remains deferred.
3. Initial merge rejects multiple best common ancestors with a typed error; recursive-base synthesis is deferred.
4. Cross-process writer coordination is implemented for mutable refs by ADR 0018 and PR #14; power-loss boundaries and lock-hold performance remain documented limitations.
5. Process-crash behavior is covered on Linux and Windows runners. Power-loss guarantees remain filesystem-specific; Windows parent-directory durability is unconfirmed.
6. How are active search leases represented across processes, and how can GC distinguish a dead process from a paused one?
7. Is V1 named-version retention permanently non-deletable, or may a later opt-in retention policy remove labels?
8. Is a stable canonical content-slot ordering sufficient for TurboVec generation determinism, or does encoding/calibration depend on insertion history or platform execution?
9. How much memory and quality degradation is acceptable for superset generations with membership masks?
10. Full manifests are currently simple. At what measured history/manifest scale would a content-addressed tree or delta format justify format and migration complexity?

## Phase 0 completion boundary

Phase 0 decisions are closed for the V2.1 scope by the decision closure above and ADR 0017. PR #12 implemented V2.1 and merged into `development/v2` on 2026-12-21; issues #1-#3 and the V2.1 milestone are closed. CI passed on Linux and Windows for default and no-default feature configurations. PR #14 merged V2.2 persistent branch references at merge commit `6851bb92063cce84d57372617de13f465940ed07`; issues #4 and #5 closed after Linux, Windows, and Rust 1.89 validation. PR #15 merged detached commit access and ancestry at merge commit `a2040c4ed1e65448e8c59b20918e42641bc88815`; Issue #6 and the V2.2 milestone are closed after Linux/Windows default and no-default CI and Rust 1.89 validation.

V2.2 is complete for persistent references, detached access, historical exact search, and ancestry queries. Rollback mutation remains deferred and is not claimed. Branch updates preserve immutable commits; deletion and GC remain excluded. Windows parent-directory power-loss durability is not claimed. The earlier proposed ticket table below is historical planning and is superseded by the public V2.2 issue sequence.

V2.3 Issue #7 is complete in PR #17, merged at `ccee730150ce8281856606e53edb347c8dee59af`. It implements read-only three-way planning, uses the unique best common ancestor, compares optional ContentIds by logical ID, and reports unresolved conflicts without writes. Multiple best common ancestors remain a typed unsupported outcome.

Issue #8 completed the additive ID-addressed immutable manifest namespace and explicit merge resolution/publication in PR #18, merged at `f60c10bc31fa8109ec8d4d523d22d1314cd7b506`. It uses existing VFML V1 bytes and ManifestId calculation, introduces no migration or payload copies, and binds resolutions to exact input commits and conflict identities. Issue #8 and the V2.3 milestone are closed.

V2.4A Issue #9 is in progress on `feat/v2-reachability-and-retention`. ADR 0019 and `docs/specs/reachability-report.md` define a bounded read-only mark-and-inventory report. The report includes branch ancestry, every V1 named version, detached commit and manifest inventories, unique payload identities, and segment classes. It reports non-atomic cross-namespace observations and cannot authorize deletion. Reclamation, expiration, and compaction remain unimplemented and require a separate design and authorization.

V2.4A completed in PR #19 at merge commit `f2397bc21007c00895583214b5ae2c6ddd0503ac`; Issue #9 is closed. PR #23 merged into `development/v2` at `7aef7bbe511247226587e3a81ee2621058ff0362`, preserving its CI, research, and lock-test commits. Its CI passed on Linux and Windows with default/no-default features and Rust 1.89. The V2.4 milestone remains open.

V2.4B is now scoped as online-capable storage lifecycle architecture in ADR 0021 and `docs/v2/online-storage-lifecycle.md`. The leading proposal is immutable physical segment inventories selected by a checksummed current-generation reference, independent of logical ContentIds and manifest/commit identities. Offline and online maintenance would share generation publication, root validation, COW verification, and crash recovery; online mode adds cross-process reader pins and participating writer transactions. Issues #20–#25 define B architecture, C dry-run planning, D offline reclamation, E online reclamation, and F maintenance benchmarking. The proposal introduces no production coordination or persistent format change. Current flat scanning, stale ObjectStore maps, independent publisher APIs, old binaries, unregistered external VFCI files, Windows power-loss limits, and unverified filesystems remain blockers to destructive reclamation.
