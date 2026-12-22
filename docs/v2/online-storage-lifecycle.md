# V2.4B: online-capable storage lifecycle architecture

## Status and decision boundary

This is an architecture proposal for V2.4B. It authorizes no persistent format change, reclamation, segment rewrite, automatic expiration, or online compaction. The objective is one lifecycle protocol that can run first in operator-enforced offline mode and later in online mode with protected readers and publishers.

The leading design is an immutable physical storage generation containing an authoritative inventory of immutable payload segments, selected by one checksummed atomically replaced current-generation reference. Logical manifests and commits continue to identify payloads only by `ContentId`. The per-object location map remains derived in memory from the selected, validated inventory; no persistent ContentId-to-slot mapping is proposed yet. This is a design direction for review, not a format decision.

## Source audit

The audit covered `src/content.rs`, `src/store.rs`, `src/manifest.rs`, `src/version.rs`, `src/commit.rs`, `src/branch.rs`, `src/merge.rs`, `src/reachability.rs`, `src/turbovec.rs`, and `src/storage.rs`.

| Component | Current identity or state | Physical dependency and lifecycle gap |
| --- | --- | --- |
| `ContentId` | SHA-256 identity format 1 covers the dimension and exact little-endian `f32` bits, including signed zero distinctions. | It identifies payload bytes, not segment number or ordinal. Relocation can preserve the identity if bytes are copied exactly and revalidated. |
| `ObjectStore` | `store.vfst` stores the V1 dimension/configuration. `sNNNNNNNN.vfsg` files are immutable and contiguous. `ObjectStore::open` lists and verifies those files, then rebuilds a process-local `HashMap<ContentId, Location>` and `next_segment`. | Directory membership is the implicit active inventory. A handle does not refresh its map after another handle publishes a segment. `put_batch(&mut self, ...)` deduplicates and verifies against that cached map, then publishes one segment. `&mut self` serializes only callers sharing that Rust object. |
| Payload reads | `read_payloads` verifies complete segments; direct reads verify the requested records and header/length. | Methods use the handle's cached locations and open segment paths during each call. They have no cross-process read guard. Returned vectors are owned after the call. |
| V1 named versions | `versions/v-*.vfml` files contain immutable logical manifests. | Each manifest names logical IDs and ContentIds, not physical locations. All named versions are current reachability roots. |
| V2 manifests and commits | ID-addressed manifests name logical IDs and ContentIds. Immutable commits name a ManifestId and ordered parent CommitIds. | `CommitStore::publish_manifest` resolves payloads before immutable publication; `CommitStore::publish` resolves the manifest and ancestry before publishing a commit. Standalone APIs do not take the BranchStore writer lock. |
| Branches and merge | Branch refs are small replaceable records. Branch create/advance/merge use a stable OS writer-lock file. Merge publishes manifest and commit records before advancing the target ref. | The lock serializes cooperating BranchStore transactions only. It does not coordinate direct ObjectStore/VersionStore/CommitStore publishers or readers. Existing immutable residue after an interrupted merge is retained. |
| Reachability | `BranchStore::reachability_report` marks branch ancestry and every V1 named version, validates manifest/payload closure, and classifies segments. It reports `NonAtomicObservation`. | It is read-only evidence, not a stable generation snapshot or deletion authorization. Detached commits and unreferenced objects appear in the report but remain preserved by policy. |
| Historical search | `prepare_commit` resolves a commit's manifest and payloads into an owned `Collection`; `search_commit` prepares for that call. | A prepared collection has no storage dependency after return. Repeated `search_commit` calls reread and validate history/payloads. |
| Accelerated search | Fast/Standard/ForgeSearch and ForgePrecision use compressed candidates followed by exact `f64` reranking; ForgeExact scans exactly. Historical versioned indexes store ContentId slot mappings and named-version membership. | A prepared index plus owned collection searches memory. `TurboVecVersionedIndex::search` performs direct canonical payload reads for reranking, so those reads remain storage-dependent. VFCI files are caller-path-managed and not registered roots. Physical location changes need not change VFCI identity if ContentIds and membership stay fixed. |
| Publication durability | Shared storage helpers write sibling temporary files, sync file contents, rename, then sync the parent directory on Unix. On Windows, safe standard-library code does not sync the directory entry. | Existing process-crash and replacement tests are not power-loss proofs. Any generation reference must preserve the existing distinction between pre-publication failure and visible-but-durability-unconfirmed publication. |

The key limitations are therefore structural: flat directory scanning cannot represent old and replacement sets separately; a cached map cannot follow a cross-process mapping change; no API pins a persistent read snapshot; and the current BranchStore lock does not close the deduplication-to-commit race. Existing APIs also expose standalone publishers that a future lifecycle protocol must include or explicitly reject.

## Prior-art review

The following mechanisms are comparisons, not templates. Their guarantees depend on their metadata services, filesystem/object-store semantics, retention policies, and server processes.

| System | Publication and reader view | Writer coordination | Obsolete-file rule and recovery | Transferable lesson / incompatibility |
| --- | --- | --- | --- | --- |
| LanceDB | Writes create table versions; compaction writes merged files and a new version. Readers can use versioned/tagged views. | Version-aware commits and deployment-specific maintenance coordination; enterprise cleanup documentation requires operators to prevent concurrent cleanup, tag, branch, restore, and direct-storage operations for some jobs. | Cleanup prunes expired versions and files only referenced by them; failed transaction files get a conservative age window because they may belong to live writers. | Separate logical version retention from physical compaction and cleanup. Age grace alone is insufficient for VectorForge because operation lifetime and old processes are not enforceable by a timer. |
| Apache Iceberg | Immutable data/manifests feed new table metadata and snapshots; readers load a metadata snapshot and continue on it. | Writers stage files and atomically compare/swap the current metadata pointer; conflicting writers refresh/rebase or fail. | Snapshot expiration makes data eligible only when no retained snapshot references it; orphan removal uses a safety interval because in-progress writers may own recent unreferenced files. | Strong model for immutable inventory plus atomic root and optimistic revalidation. Catalog/object-store commit semantics are not automatically portable to a local directory. |
| Delta Lake | Writers stage immutable files; the transaction log defines a consistent MVCC snapshot. | Optimistic read, stage, validate, commit; conflicts abort rather than silently lose updates. | `VACUUM` removes files unreferenced beyond retention; documentation warns that concurrent long readers/writers can still be using files. | Validate the exact base and read/write set. Delta's retention and transaction-log model differs from indefinite VectorForge history and local single-directory atomic replacement. |
| Qdrant | Optimizer builds a replacement segment while old segments remain readable; a proxy directs operations and writes changes to a copy-on-write segment. | WAL/update ordering and segment proxies coordinate search-visible updates with optimization. | Old optimized segments are replaced after the new representation is ready; vacuum rebuilds without tombstoned points. | Closest vector-search example for online segment replacement and concurrent writes. It has a running service, mutable segment and WAL/update machinery that VectorForge does not have. |
| Milvus | Flush/compaction creates sealed/output segments; query coordination hands off from growing to sealed segments. | Distributed coordinators and consistency/timestamp mechanisms manage writers and query nodes. | Compacted segments are marked dropped; GC later removes them. Snapshot-referenced files remain until snapshots are dropped. | Separate compaction publication from delayed physical GC. Its distributed object storage and coordinator topology are not comparable to an embedded local store. |
| Weaviate | LSM memtables become immutable disk segments; snapshots/compacted logs use temporary files and atomic rename. | A server owns shard-level object, inverted and vector stores and their write paths. | Tombstones are cleaned from HNSW; orphan temporary files are removed on startup. | Atomic temporary-file publication and explicit recovery classification are useful. Server-owned shard coordination and LSM semantics are absent here. |
| PostgreSQL / pgvector | PostgreSQL MVCC gives a transaction a visibility snapshot; pgvector stores vector values/indexes inside PostgreSQL relations and inherits its transaction/WAL lifecycle. | PostgreSQL transaction and lock manager coordinate changes. | Plain VACUUM reclaims dead tuple space for reuse while allowing ordinary operations; VACUUM FULL rewrites under an exclusive lock. | Reader snapshots define when versions can be removed. A long-running RDBMS transaction system is not present in VectorForge; pgvector does not solve external file leases for this crate. |
| RocksDB | Flush/compaction publishes a new Version/VersionSet of SSTs; active iterators pin older versions. | Internal DB mutexes, write pipeline and manifest/version-set publication coordinate changes. | Obsolete SSTs are deleted only after no live Version/iterator/compaction references them. Recovery must succeed before cleanup trusts liveness. | Explicit immutable file-set snapshots plus pins closely match the desired concept. RocksDB has one native process/DB lifecycle; VectorForge must add cross-process protection and preserve named history. |
| Git | Objects are immutable; refs name commits and pack/repack changes physical representation. Readers resolve through refs/object indexes. | Ref transactions and repository maintenance coordination protect updates; multi-process details are Git-specific. | Reachability from refs/reflogs and cruft/grace periods governs pruning. `prune=now` increases corruption risk during concurrent writers. | Logical reachability and physical packing are separate. Git's grace period is a risk reduction, not a proof for VectorForge's ContentId reuse race. |
| Rust `Arc` / epoch reclamation | `Arc` pins heap objects across threads; epoch guards defer destruction while pinned participants may hold pointers. | In-process atomic counts/epoch participants. | Memory is reclaimed after local owners/readers release or after the grace period. | Useful for in-process immutable generation snapshots only. Neither `Arc` nor a thread epoch proves that another process has finished reading disk files. |

Primary references: [LanceDB compaction and cleanup](https://docs.lancedb.com/enterprise/v1-16-1/maintenance/compaction), [LanceDB garbage collection](https://docs.lancedb.com/enterprise/v1-16-0/maintenance/cleanup), [Iceberg reliability](https://github.com/apache/iceberg/blob/main/docs/docs/reliability.md), [Iceberg maintenance](https://iceberg.apache.org/docs/latest/maintenance/), [Delta concurrency](https://docs.delta.io/concurrency-control/), [Delta VACUUM](https://docs.delta.io/delta-utility/), [Qdrant immutable data structures](https://qdrant.tech/articles/immutable-data-structures/), [Qdrant optimizer](https://qdrant.tech/documentation/operations/optimizer/), [Milvus data processing](https://milvus.io/docs/data_processing.md), [Milvus snapshots](https://milvus.io/docs/snapshots.md), [Weaviate storage](https://docs.weaviate.io/weaviate/concepts/storage), [Weaviate tombstones](https://docs.weaviate.io/weaviate/config-refs/indexing/vector-index), [PostgreSQL MVCC](https://www.postgresql.org/docs/15/mvcc-intro.html), [PostgreSQL vacuum](https://www.postgresql.org/docs/16/routine-vacuuming.html), [pgvector](https://github.com/pgvector/pgvector), [RocksDB obsolete files](https://github.com/facebook/rocksdb/wiki/Delete-Stale-Files), [RocksDB versions](https://github.com/facebook/rocksdb/wiki/Terminology), [Git maintenance](https://git-scm.com/docs/git-gc.html), [Rust `Arc`](https://doc.rust-lang.org/std/sync/struct.Arc.html), and [Crossbeam epoch](https://docs.rs/crossbeam-epoch/latest/crossbeam_epoch/).

## Physical mapping alternatives

| Alternative | What it provides | Main cost or failure mode | Assessment |
| --- | --- | --- | --- |
| Keep flat directory scan as authority | No new metadata; startup scan already builds the map. | Old and new segment files are simultaneously visible; scan creates duplicate ContentIds or stale/ambiguous locations. It cannot publish an atomic active set. | Insufficient for compaction. |
| Mutable current inventory file listing segments | Small metadata, atomic sibling-file replacement can switch the active set. | Replacing the one file destroys its old value unless readers already hold a separate immutable snapshot; concurrent readers need a pin handshake. | Better than directory inference, but unsafe alone for online retirement. |
| Immutable full inventory per generation plus `CURRENT` reference | Each generation fixes the exact segment set; atomic current-reference replacement publishes a complete set. Existing readers can retain the prior inventory. | Inventory rewrite is O(number of segments) per generation; startup still verifies/derives an object-location map. Temporary space includes old and new segments. | Recommended proposal: smallest understandable persistent model that names a whole file set. Measure inventory cost before considering a persistent tree/delta chain. |
| Persist a full ContentId-to-segment/ordinal map | Faster handle open and an explicit physical mapping. | Duplicates per-object metadata, creates another large checksummed format and consistency invariant, and map publication must match segment publication exactly. | Not needed initially; derive from a validated generation inventory. Reconsider only with measured open/refresh cost. |
| Generation-independent ContentId directory/shards | Direct map lookup independent of segment relocation. | Adds a second storage hierarchy, per-object indirection and migration/repair obligations. | Unnecessary until inventory scan is shown to be a bottleneck. |
| Append new files and delete old after copying | Simple-looking file operations. | No atomic switch exists; old/new files coexist in the current flat scan and an interrupted rename/delete sequence may expose an invalid set. | Reject. |

### Proposed generation model

1. A generation record is immutable, checksummed, versioned and names the exact active immutable segment files with each file's size, segment digest and object count. A deterministic generation identity covers canonical metadata. The segment contents retain the existing ContentId encoding.
2. `CURRENT` is a small checksummed reference to one generation identity. It is replaced atomically only after the generation record and all new segment files have been synchronized and verified. A compare-against-expected-generation check prevents publishing work based on a stale physical set.
3. On open/read, validate the chosen generation record and derive `ContentId -> (segment, ordinal)` by scanning exactly its segment set. Reject duplicate ContentIds, missing segments, checksum/length mismatches and unsupported versions. Never include a file merely because it is present in the directory.
4. A logical manifest, commit, or named version continues to contain only its current logical fields and ContentIds. Compaction copies exact canonical payload bytes; it does not alter the ContentId, ManifestId, CommitId, branch head, V1 named-version file, or historical logical contents.
5. Appending a new payload must also publish a generation that includes its immutable segment before any manifest/commit/reference can make that ContentId reachable. Batching amortizes inventory publication. The full inventory is O(S) in segment count; if this becomes material, a persistent tree is a later design option, not an assumed optimization.

The V1 `store.vfst` format has a strict version field. A new sidecar alone is invisible to older binaries, which would keep scanning the old flat root. A safe migration likely needs a new capability/format version that supported V2 readers recognize and old readers reject, plus an operator-enforced quiescent conversion. That change is not approved here. Backward readability and safe concurrent mixed-version use are different claims.

## Copy-on-write compaction and writer race

### Common transaction shape

1. Capture a validated current generation and all policy roots. Mark every protected payload and manifest. All data is protected by default; unreachable is not deletion authority.
2. An explicit selection policy authorizes exact whole-segment candidates or the retained payload set needed to rebuild mixed segments. Build a deterministic plan bound to store identity, current generation identity, root/pin digest, and exact inspected file digests.
3. Write replacement immutable segments under unique temporary names. Copy canonical bytes, recompute ContentIds, compare the exact retained set, verify each segment digest/length, sync the files, close them, and reopen/validate them. Never rewrite a published source segment in place.
4. At the publication barrier, prevent logical publishers from crossing the barrier. Refresh current generation and roots; reject or replan if the plan's input generation, roots, pins, protected set, file identities, or integrity results changed. Do not publish a mapping that omits a newly protected ContentId.
5. Publish the immutable new generation record, then atomically compare-and-replace `CURRENT` from the expected old generation. A visible replacement with an unconfirmed directory sync is an ambiguous result: retain both generations and return a typed published-unconfirmed outcome.
6. New readers acquire the new generation. Existing readers continue with the old pinned generation. Retired physical files are removed only after no old-generation reader can hold a storage dependency and the new current reference is durably authoritative under the supported platform contract.
7. Interrupted or abandoned files are reported as residue. They are not deleted merely because they are absent from the current generation; an explicit, stale-checked maintenance plan must authorize cleanup.

### ContentId A reuse versus reclamation

The minimal correctness boundary is a store-wide lifecycle admission guard held from before a writer's authoritative ContentId lookup through payload publication/reuse and publication of every manifest/commit/reference that makes the payload reachable. Writers additionally serialize on the existing-style writer lock. A maintenance publication/retirement barrier takes exclusive lifecycle ownership.

If a writer sees A in generation G0, its shared lifecycle transaction remains live through commit/reference publication. Maintenance may build replacement data concurrently, but it cannot switch the mapping while that writer is in flight. At the exclusive barrier it waits for existing writers, refreshes roots, and revalidates. If the writer published a root, A is now protected and the candidate plan fails or is rebuilt. If the writer started after G1 became current, it must resolve through G1; if A is absent, it writes the exact payload again before publishing a reference.

A generation-bound compare-and-swap is necessary to detect a stale mapping but is not sufficient by itself: the writer's payload lookup and logical publication must participate in the same lifecycle boundary. A grace period is not a correctness proof unless maximum operation time, crashed-process behavior, and all writer/reader participation can be enforced. A temporary dependency root could shorten a global writer lock in a later design, but it creates durable in-flight metadata and crash cleanup rules; it is not the first choice.

All publication routes must join the boundary: direct `ObjectStore::put_batch`, V1 named-version publication, ID-manifest publication, `CommitStore::publish`, BranchStore creation/advance, and merge publication. Missing participation must fail closed or remain unsupported when lifecycle maintenance is enabled.

## Reader protection

| Reader | Storage-dependent interval | Proposed protection |
| --- | --- | --- |
| `ObjectStore` payload lookup / `Manifest::resolve` | From generation selection and map lookup through final file read and integrity check. | Select and pin one immutable generation; one guard per batch/operation, never per vector. Returned payloads are owned. |
| V1 named historical search / `prepare_commit` | Manifest and payload materialization. | Hold one snapshot guard for the full resolve, then release it. Repeated search over the returned `Collection` is independent. |
| `search_commit` convenience call | Full preparation on each call. | One guard per call; repeated callers pay preparation and guard costs. |
| `TurboVecVersionedIndex::search` | Candidate selection in memory, then canonical ContentId payload reads for exact reranking. | Protect the entire payload read batch. Score reranking after vectors are owned needs no storage guard. Preserve policy and `f64` behavior. |
| Independent VFCI + owned Collection | VFCI open, then in-memory search. | No canonical-storage guard after successful open/materialization. The caller owns the external VFCI path; never delete it automatically. |
| `VerifiedSegment` | Whole segment read and validation. | Pin the generation during file open/read/verification; returned bytes are owned afterward. |

An in-process `Arc<GenerationSnapshot>` can cheaply share immutable metadata and maps among threads, but `Arc` counts only process-local owners. The online design needs cross-process generation protection as well, most plausibly an OS-held shared lease for the selected generation plus an atomic selection handshake. A reader briefly holds the lifecycle gate while loading `CURRENT` and acquiring the generation lease, then releases the global gate and keeps the generation lease until its last file-dependent read ends. Maintenance publishes a new current generation under exclusive lifecycle ownership, so no new reader can pin the retired generation; it then waits for the retired generation's exclusive lease before deleting files.

Long-lived `VersionStore` handles must not silently keep a stale map while doing new operations. The implementation phase must choose explicit `StorageSnapshot`/read-guard APIs or per-operation current-generation refresh with synchronization. A simple `Arc` held for the whole store handle is safe but can indefinitely postpone reclamation; it is not the final online model. Search over already materialized `Collection`s remains outside all lifecycle locks.

Epoch reclamation can defer in-process destruction of old maps. It cannot observe readers in another process, so it cannot replace the OS generation lease. No per-vector locks are needed or proposed.

## Retention and reachability

Mark-and-inventory remains authoritative. Reachability is computed from a consistent generation/root observation, not from the directory listing alone. The rules are:

- Preserve every branch head, all reachable commit ancestors, and their manifests/payloads.
- Preserve every V1 named version and its complete manifest/payload closure.
- Preserve detached commits by default. An unreachable commit becomes a candidate only under a later explicit retention rule and explicit selection; no automatic orphan age rule is assumed.
- Treat explicitly protected/pinned commits as roots if a durable pin feature is separately approved. No pin file/API is added here.
- Treat in-flight publisher dependencies as temporarily protected for the complete lifecycle transaction.
- Retain current and previous generation metadata, reader lease files, recovery records, and any files needed to resolve an ambiguous publication until recovery classifies them.
- Treat derived VFCI files as caller-managed and unregistered. Never delete them automatically.

Logical history removal, candidate authorization, and physical storage reclamation are separate events. A dry-run report alone never authorizes deletion.

## One protocol, offline first and online later

| Protocol piece | Offline mode | Online mode |
| --- | --- | --- |
| Immutable segments and generation inventory | Required. | Required. |
| Atomic current-generation publication and stale expected-old validation | Required. | Required. |
| ContentId/ManifestId/CommitId invariance and exact byte verification | Required. | Required. |
| Root mark-and-inventory and explicit candidate selection | Required. | Required. |
| In-flight publication exclusion and recovery residue classification | Required. | Required. |
| Reader protection | Operator proves all processes/handles are quiesced; fresh reopen after maintenance. | Cross-process generation pin acquired before use and held until dependency ends. |
| Writer protection | Operator excludes writers; still exercise the same transaction boundary and validation logic. | Lifecycle shared guard plus writer serialization; maintenance switches under exclusive lifecycle barrier. |
| Old-segment retirement | After verified publication and proven quiescence. | After current switch, no old-generation leases, and durable publication confirmation. |
| Legacy binary handling | Operator-enforced exclusion before migration/maintenance. | Unsupported mixed-version access unless a new format/capability makes old binaries reject safely. |

Offline is a deployment/admission mode over the same generation and recovery protocol, not a second file format. Zero active readers is necessary for the offline mode but does not make every unreachable commit or object disposable; retention policy and explicit authorization still apply.

## Crash-recovery state model

Let G0 be the old authoritative generation, G1 a proposed generation, and C the current-generation reference. “May be used” includes an active process reader pinned to that generation. Recovery never guesses based solely on age.

| Interruption point | Authoritative mapping | Files that must remain | Reopen/resume behavior | Loss risk if ordering is followed |
| --- | --- | --- | --- | --- |
| Before replacement creation | G0 via C. | All G0 segments and metadata. | Open G0. No resume needed. | None from maintenance. |
| During replacement creation | G0 via C. | G0; partial G1 temp files are not authoritative. | Validate G0; report/remove temp only through an authorized stale-safe cleanup. Rebuild G1. | None if temp files are never selected by directory scan. |
| Replacement files synced and verified, before G1 inventory publication | G0 via C. | G0 and complete G1 segments. | G1 segments are unreferenced residue; reverify and either resume publication or retain them. | None while C stays G0. |
| G1 inventory published, before C replacement | G0 via C. | G0 and G1 inventory/segments. | G1 remains staged; resume only after revalidating its exact inputs, otherwise retain as residue. | None. |
| C replacement visible, directory durability pending/unknown | Process-visible C may be G1; after a crash it may resolve to old or new according to filesystem semantics. | Both G0 and all G1 files. Do not retire G0. | Reopen validates C and the chosen complete generation. Return/report publication durability as unconfirmed when applicable. | No protected bytes removed; durable authority can remain uncertain. |
| C replacement durability confirmed | G1 via C. | All G1 files and G0 files still used by existing readers. | New readers select G1; existing leases continue G0. | None if publication barriers were respected. |
| Before old-generation retirement | G1 via C. G0 is obsolete but may be pinned. | G1 plus G0 until the exclusive G0 lease succeeds. | Wait or defer; no lease timeout may imply a reader is dead. | None. |
| During retirement | G1 via C; G0 has no permitted readers and a durable retirement marker identifies it. | All G1. Some G0 files may remain; partial G0 deletion is acceptable only after durable G1 publication and exclusive G0 lease. | Reopen G1. Resume deleting marked G0 residue or leave it for a later plan. | No loss of current protected payloads. |
| After maintenance completion | G1 via C. | G1 plus any explicitly retained generations/recovery evidence. | Normal open validates G1 and rebuilds its map. | No logical identity changes. |

Process-crash recovery can be tested on supported local filesystems. Power-loss guarantees are separate. Unix code can sync file and parent directory entries where supported, but this still is not a universal hardware/filesystem durability proof. Safe standard-library Windows code can sync file contents but cannot sync the parent directory in the existing helper; a pointer may be process-visible without a power-loss-confirmed entry. Therefore old files must not be retired on a Windows durability outcome that remains unconfirmed unless a separately approved Windows-specific durability mechanism and its guarantees are established. Network, synced, FUSE, NFS and SMB behavior is unverified and must fail closed or remain unsupported.

## Compatibility, performance, and proof obligations

The store V1 config parser rejects unknown config versions. A new generation sidecar that V1 ignores is not a compatibility barrier. A plausible migration is: quiesce all old processes, verify the V1 flat inventory, write and validate initial generation metadata, then atomically publish a new config/capability version that V2 readers understand and old readers reject. Exact byte ordering, format version, migration rollback and downgrade behavior require separate ADR/spec review before implementation.

Expected costs, not benchmark claims:

- Owned collection search remains free of storage locks. A persistent-read batch pays one generation-selection/pin operation, not one lock per vector.
- Writers serialize at the shared writer boundary. The A deduplication-to-publication transaction may hold that boundary while verifying existing segments and writing metadata; large closure validation could create contention. The protocol must minimize protected work without splitting dependency validation from publication.
- Full inventory publication is O(S) metadata per generation and an in-memory map is O(N) ContentIds/locations. Copy-on-write requires temporary space for retained replacement bytes plus old files and staged metadata; worst-case peak approaches old plus full replacement storage, plus abandoned attempts.
- Copying all retained data has write amplification proportional to retained bytes. No quantitative estimate is defensible before workload measurement.
- Old reader generations pin entire segment files, even if one payload is needed. Long-lived reader guards can delay reclamation indefinitely; reader durations and oldest pinned generation need observability before online enablement.
- Historical exact and accelerated policies remain unchanged. Prepared histories own vectors; unprepared commit search pays existing preparation cost. Physical generation refresh and inventory scan costs need later measurement.

Acceptance proof obligations before any destructive implementation:

1. Every successful V1/version/manifest/commit/branch publication validates payload closure against a generation that cannot be retired before the logical publication completes.
2. Every persistent reader pins a generation before its first location lookup and releases it only after its last dependent file read; new readers cannot pin a retired generation.
3. A single authoritative current-generation transition is atomic and bound to an expected old generation. Unknown outcomes retain both generations.
4. Recovery opens only a fully checksummed generation; an incomplete stage is never inferred active from directory presence.
5. Retention authorization covers every deleted logical/physical object; all roots, pins and in-flight references are captured and revalidated.
6. Exact payload bytes and ContentIds are preserved; logical ManifestIds, CommitIds, history search, ties, and V1 named-version behavior remain unchanged.
7. Old binaries cannot silently read/write a migrated store; unsupported filesystems and durability modes fail closed.
8. Windows replacement, generation lease, open-handle, process-death and failure ordering are verified independently from Unix. No power-loss claim exceeds observed/documented platform guarantees.

## V2.4 roadmap and dependency proposal

| Phase | Outcome | Dependency |
| --- | --- | --- |
| V2.4A Reachability analysis | Completed (PR #19). Read-only report only. | Complete. |
| V2.4B Online-capable lifecycle architecture | This proposal: shared generation, reader/writer boundary, retention and crash model. | Depends on #9/ADR 0018 history; requires architecture review before acceptance. |
| V2.4C Dry-run reclamation planning | Deterministic read-only plan bound to generation and roots; explicit candidate selection and stale-plan rejection. | B accepted. No mutation. |
| V2.4D Offline reclamation | First destructive implementation using the same format, plan validation and recovery rules; operator-enforced quiescence. | B accepted and C complete; separate approval. |
| V2.4E Online reclamation | Cross-process reader pins, writer transaction participation, generation switch and deferred retirement. | B accepted; D's generation/recovery foundations proven; separate approval. |
| V2.4F Maintenance benchmarking | Measure reclaimed bytes, write amplification, peak temp space, concurrent latency/throughput, publication impact and recovery. | D required; E required for online-interference measurements. |

V2.5/V2.6 indexing work need not wait for online reclamation if it preserves ContentId-based canonical references and does not assume stable segment numbers/ordinals or delete files. VFCI/index generation reuse and incremental indexing may proceed independently behind that contract. Any feature that mutates/retire physical segments or persists physical locations must depend on the lifecycle protocol. This avoids blocking unrelated index work while keeping the destructive boundary explicit.

## References

See the linked primary sources in the prior-art table. Additional exact format and API details should be rechecked against the supported upstream versions when a later implementation phase is approved; this proposal does not set compatibility claims for those systems.
