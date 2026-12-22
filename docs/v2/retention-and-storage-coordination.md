# V2.4B: retention and storage coordination research

## Status and boundary

This document is an architecture proposal for Issues #20–#22. It does not change production coordination, delete data, expire history, or rewrite segments. The V2.4A report in [`reachability-report.md`](../specs/reachability-report.md) is an observation, not a reclamation plan.

**Research history:** This document preserves the initial V2.4B inventory and shared-maintenance-gate study from PR #23. The revised unified offline/online direction is in [`online-storage-lifecycle.md`](online-storage-lifecycle.md) and proposed ADR 0021. The earlier shared-gate design remains evidence, not the selected final architecture.

## Persistent storage inventory

| Operation | Persistent data touched | Current coordination | Reader or recovery consequence |
| --- | --- | --- | --- |
| `ObjectStore::open` | Reads `store.vfst` and enumerates/validates all `sNNNNNNNN.vfsg` files to rebuild the in-memory ContentId-to-segment map. | No cross-process lock. | A live handle keeps a mapping built at open. Another process can append segments and leave that map stale. |
| `ObjectStore::put_batch` | Verifies existing payloads, writes a new immutable segment, and updates that handle's in-memory map and next sequence. | Rust `&mut self` serializes one handle only; no process-wide coordination. | Two handles/processes can choose from stale sequence state. A safe writer protocol must refresh state after taking its transaction guard. |
| Direct `ObjectStore::read_payload(s)` | Uses the in-memory location map, opens selected segment files, verifies/reads payload records, and returns owned vectors. | No reader guard. | Files are needed until reads finish. A stale map can miss newly appended content; future compaction can invalidate old locations. Returned vectors are owned and safe after return. |
| `VersionStore::publish_version` | Resolves payloads, syncs supported parent metadata, writes a new immutable V1 named-version file. | No global lock. Name publication is immutable and atomic at the file-entry boundary; it is not coordinated with branch/commit publishers. | The VersionStore's ObjectStore map may be stale after another handle appends payloads. |
| `VersionStore::publish_manifest` | Resolves payload closure and publishes/reuses `manifests/m-{ManifestId}.vfml`. | No global lock; immutable destination and duplicate confirmation. | Same stale ObjectStore map issue. Unreachable manifests can remain after failed later publication. |
| `CommitStore::publish` | Resolves a manifest and payloads, reads parent ancestry, publishes immutable `commits/c-{CommitId}.vfcm`. | No global lock; immutable destination and duplicate confirmation. | It can race other publishers or future reclamation unless all dependencies remain protected. An interrupted publication may leave an unreachable commit. |
| `BranchStore::create_branch`, `advance_branch`, `publish_merge` | Reads/validates commit closure; branch operations publish or atomically replace `refs/branch-*.vfref`. Merge may publish a manifest and commit before advancing its target. | Uses the stable `refs/.branch-writer.lock` exclusively for cooperating BranchStore writers. `create_branch`, advancement and merge hold it across their transaction. | It does not coordinate the other store publishers/readers. Immutable merge residue is intentionally retained on an interrupted operation. |
| Branch lookup/listing and ancestry APIs | Reads ref files, commits, and sometimes manifests/payloads through later API calls. | Lookup/list and ancestry reads do not hold the branch writer lock for their full lifetime. | Individual atomic reference replacement avoids partial ref bytes, but a multi-call traversal is not a stable repository snapshot. Returned commit/ancestry values are owned; subsequent resolution needs storage. |
| V1 named search | Reads a V1 manifest, resolves canonical payloads to an owned `Collection`, then scores the collection. | No shared reader guard during the read. | Search after materialization is independent of files; the materialization interval still needs protection against future reclamation. |
| Commit-addressed `manifest_for_commit` / `prepare_commit` / `search_commit` | Reads commit ancestry and manifests; preparation resolves payloads into an owned `Collection`. `search_commit` prepares per call. | No global reader guard. | The returned prepared Collection is self-contained. The persistent traversal/materialization must not race deletion. |
| `VerifiedSegment` | `read_verified_segment` reads and verifies a whole segment, then owns its bytes. | No retained file handle or coordination guard. | Returned verified bytes remain usable after the file changes, but creation itself can race future file retirement. |
| Independent TurboVec index build/save/open | Builds from a caller-supplied owned Collection; VFCI persistence uses a caller-selected path and stores derived data. | No repository-wide registration or lock. | An index paired with an owned Collection needs no canonical reads during search. The external path cannot be inventoried by V2.4A. |
| `TurboVecVersionedIndex` build/save/open/search | Build resolves named manifests and reads canonical vectors; save writes a caller-selected VFCI. Open validates supplied named-version membership. Search chooses compressed candidates and later performs direct canonical payload reads for exact reranking. | No global publisher or reader coordination. | Search needs canonical payloads during reranking. The VFCI path is unregistered and is not a retention root by itself; canonical manifests and ContentIds remain authoritative. |

No existing persisted reader leases are recorded. There is no global storage generation that all open `VersionStore`/`ObjectStore` handles refresh against. That stale-handle issue must be addressed before compaction can safely replace a segment set.

## Retention policy proposal

The default remains preserve-all. Existing roots are every branch head and ancestry plus every immutable V1 named version. Detached commits and ID-addressed manifests are retained even when the report calls them unreferenced. An interrupted publication can leave a valid record with no root; that state alone does not establish that no consumer uses it.

V2.4B should specify an explicit pin/reference mechanism for detached history before any deletion is possible. Pins must be durable, typed, integrity checked, and changed only through explicit caller action. No deadline, TTL, automatic branch expiration, or implicit “last seen” rule is proposed. Deleting a pin or requesting reclamation would be an explicit, auditable operation in a later phase, gated by a dry-run plan and separate approval.

VFCI is derived, rebuildable, and caller-path-managed. It is never canonical data and no unregistered VFCI file may be deleted. Any future registered index must bind to the canonical IDs and membership it uses; its live reader may still require canonical payloads for reranking.

## Publisher coordination alternatives

### Existing branch-only lock

Keep the current lock only for refs. This is the current behavior and is insufficient for reclamation: payload, V1 manifest, ID-manifest, and commit publication can proceed concurrently, and current readers do not join the lock protocol.

### One exclusive lock for every operation

Simple to reason about, but serializes direct readers with writers and can put the search hot path behind a global exclusive lock. This is not recommended without measurements and conflicts with the requirement to avoid per-query exclusive locking.

### Shared maintenance gate plus serialized writer transaction

Recommended for further protocol design, not yet accepted for implementation:

1. A stable root-level maintenance gate is acquired shared by each cooperating persistent read or publication operation and exclusive by an explicitly invoked maintenance/reclamation transaction.
2. A separate stable writer lock serializes all state-changing operations across processes while allowing ordinary readers to coexist with a writer.
3. The documented lock order is always maintenance gate first, writer lock second. A caller holds guards through its entire logical operation, including reference publication or payload reads. No public method may reacquire a guard already held by a composite transaction; internal “already guarded” helpers are needed for merge and nested store calls.
4. Both lock files are permanent coordination identities and are never replaced or removed during normal operation. RAII file-handle ownership releases OS locks on process termination.
5. A writer must refresh or rebuild its in-memory ObjectStore location map after acquiring the writer lock. Otherwise two open handles can still publish from stale `next_segment` and content maps even when file publication is serialized.

This model avoids an exclusive lock for ordinary queries: readers hold a shared gate; publishers hold a shared gate plus the exclusive writer lock. It still serializes publishers and a maintenance operation blocks all cooperating reads/writes for its full duration. Lock hold times need measurement before a production API decision.

Guard ownership would be explicit. Public persistent operations acquire the guard they need at their outer boundary. Composite operations such as merge, commit publication, or a maintenance transaction call private guarded helpers rather than calling another public method that would reacquire the same lock. No operation upgrades a shared gate to exclusive or recursively takes either lock. A failure unwinds RAII guards; process termination closes handles and releases OS lock ownership on the tested local filesystems. A lock acquisition error must remain distinguishable from a storage read or publication error.

The proposed order is maintenance gate, then writer lock. Readers take only the shared maintenance gate. Writers take shared maintenance and then exclusive writer ownership. Maintenance takes exclusive maintenance ownership and does not then acquire writer ownership: exclusive maintenance already excludes cooperating publishers. This avoids a lock-order cycle. The standard-library API does not promise fairness, so writer starvation under a continuous reader stream and exclusive-maintenance starvation remain unresolved. A production design must either establish a supported fairness property or define bounded admission/quiescence behavior without unsafe lock upgrades.

`std::fs::File` locking currently maps to `flock` on Unix and `LockFileEx` on Windows. The locks are cooperative/advisory on some platforms; direct filesystem operations that ignore the protocol remain outside the guarantee. The Rust API documents process-handle lifetime release and platform-specific interactions. Local Unix and Windows CI evidence is not proof for NFS, SMB, FUSE, cloud-synced directories, or other filesystems; those must be unsupported until separately tested.

### Stale ObjectStore location-map alternatives

Every `ObjectStore` handle currently builds its ContentId-to-segment map at open. A writer lock alone does not fix this: after waiting for another writer, a handle may still choose an old next segment number or fail to find a payload published by that writer. Future compaction also relocates payloads while old handles retain prior locations. Candidate approaches have different costs:

| Approach | Correctness and complexity | Memory, refresh cost, and interruption behavior |
| --- | --- | --- |
| Refresh at transaction boundaries | A writer refreshes after obtaining the writer lock, before duplicate checks, sequence selection, or append. Persistent readers also need a coherent refresh while holding shared maintenance protection. This is the smallest format change, but every relevant operation must use the boundary. | Re-scans segment metadata and payload records; can be expensive and lengthens lock holds. A crash during refresh changes no authoritative data. It does not by itself solve old-reader locations after segment replacement. |
| Persistent generation identifier | A published generation lets a handle detect that its map is stale and lets a plan bind to a precise store state. Readers still need a lease/gate while using the chosen generation. | Small per-handle state, but adds an on-disk format and publication/recovery ordering. Older binaries ignore the identifier, so it cannot exclude them. No format is approved. |
| Immutable location-map snapshots | Readers use a stable snapshot while a writer publishes a replacement snapshot. This can reduce repeated scans and clarify one-process visibility. | Requires snapshot persistence or rebuilding and an atomic cross-process selection mechanism; retained snapshots consume memory/disk. It still needs process-lifetime protection before old segments can be retired. |
| Explicit handle invalidation | A caller is told to discard/reopen a handle after publication or maintenance. | Simple semantics for controlled callers, but cannot notify independent processes and is easy to violate. Reopen is a safe refresh boundary only when no dependent operation is in flight. |
| Reopen after offline maintenance | All handles and processes are stopped, maintenance rewrites/rebuilds, then clients reopen. | No live cache-coherence protocol is needed, but it requires operator-enforced exclusive access and outage. It is the most defensible initial boundary if legacy exclusion cannot be proved. |

The proposal is to refresh writer maps after acquiring writer ownership and to require a coherent reader view under the maintenance gate. This remains incomplete until the map refresh can identify the authoritative segment set and the lock hold cost is measured. A persistent generation format is not introduced by this research.

### Explicit maintenance mode

An offline operation with exclusive maintenance ownership is the simplest initial reclamation boundary. It requires all older and non-cooperating programs to be stopped. Current V1 binaries do not take a common maintenance gate, so an OS lock used only by new binaries cannot prove that old programs are absent. A safe design must explicitly require operator-enforced exclusive ownership or introduce a compatibility/version gate that old binaries reject; no automatic process census is treated as proof.

## Reader protection

| Reader class | Dependency during lifetime | Protection implication |
| --- | --- | --- |
| Owned `Collection` returned from V1 or commit preparation | None after successful materialization. | Protection starts before the first persistent dependency is read and ends after all vectors are owned and validation succeeds. Later search needs no persistent guard. |
| Owned `Manifest`, `Commit`, ancestry vectors | Values are in memory, but resolving a manifest or payload later touches storage. | Protect the complete resolution operation. A multi-step caller workflow needs one explicit read guard if it requires a consistent cross-record view. |
| Open `ObjectStore` / `VersionStore` handle | Retains a location map; later calls reopen segment paths. | A handle alone is not a reader lease. Refresh at the chosen transaction boundary and hold protection from before map use through the final dependent file read. Rust borrowing is process-local only. |
| `read_payloads` / `VerifiedSegment` call | Files are needed during the call; returned vectors/verified bytes are owned. | Shared protection through open, read, and verification; release when the owned result is complete. |
| Commit-addressed exact search | `search_commit` rereads storage each call; prepared commit returns an owned snapshot. | Protect each full prepare/read. After preparation succeeds, repeated exact searches are independent of persistent storage. |
| Versioned accelerated search | VFCI data and membership may be in memory, but reranking reads canonical payloads later. | Shared protection from before candidate payload lookup through completion of canonical reads and ContentId checks. |
| Independent compressed index + owned `Collection` | Both are in memory during search; VFCI file is only needed to open. | No persistent canonical-storage guard after successful open/materialization. External VFCI lifecycle remains caller-managed. |

Time-based lease files are not recommended: a paused process cannot be distinguished safely from a dead process using a timeout alone. OS-held shared locks or explicit offline maintenance ownership provide process-death release without guessing based on clocks. Windows open-handle semantics must be tested against actual publication/replacement code before claiming old-file retirement behavior.

## Reclamation consistency protocol proposal

No prior `ReachabilityReport` is sufficient for deletion. A future transaction must:

1. Acquire exclusive maintenance ownership before validating roots; prevent new cooperating readers and publishers from entering.
2. Verify the supported filesystem and coordination schema, and reject unsupported or non-cooperating-process conditions.
3. Capture all durable roots and explicit pins, then validate every reachable commit, manifest, payload, and registered derived dependency.
4. Build a deterministic plan bound to store identity, format/coordination generation, root digest, and the exact files/ContentIds inspected.
5. Revalidate the plan while the exclusive gate remains held. A root, file identity, generation, or integrity mismatch aborts before mutation.
6. Keep the gate held until any future publication/retirement outcome is known and recovery can identify an authoritative state. Process interruption must prefer leaks over loss.

This proposal is deliberately conservative and may make maintenance long-running. A complete future transaction is:

1. Establish supported-filesystem and coordination-format preconditions. Require operator-enforced exclusive access if older or non-cooperating binaries cannot be excluded; a new marker alone cannot stop them.
2. Acquire the exclusive maintenance gate. This blocks new cooperating readers and publishers and waits for existing guarded operations to finish. Do not claim safety if legacy processes remain active.
3. Refresh authoritative state only after exclusive ownership: enumerate all supported roots, manifests, commits, payload segments, explicit pins, and registered derived dependencies. Validate their checksums, closure, and relationships.
4. Produce a deterministic dry-run plan bound to store identity, exact root/pin digest, generation or inventory identity, candidate paths, and file identities. Unreachable status alone is not authority to delete: every candidate must be covered by an explicit retention rule and authorization.
5. Revalidate the plan under the same exclusive gate immediately before mutation. Abort before mutation if roots, pins, generation, file identities, or integrity results differ.
6. Write replacement segments to unique sibling temporary files, synchronize them according to the documented platform contract, and verify/reopen every record and segment digest. Keep old files intact.
7. Publish the new active-segment inventory atomically only after replacements validate. This metadata does not exist today and requires a separately approved format and backward-compatibility plan. If publication outcome is ambiguous, retain both generations and recover by validating the authoritative inventory.
8. Keep the gate through publication and recovery classification. A process crash should prefer leaked old files to lost canonical data. Distinguish process-crash recovery from power-loss guarantees; do not claim universal durability.
9. Retire old files only after the new inventory is authoritative and all dependent readers are excluded. If reader exclusion or legacy-process absence cannot be proved, do not retire them.

A later design can evaluate generation-based online maintenance only after reader lifetime, cache refresh, and cross-process race proofs are complete.

## Segment compaction proposal

The current ObjectStore rebuilds a location map by scanning a flat, append-only `sNNNNNNNN.vfsg` sequence. It has no active-generation manifest. Appending replacement payloads alongside old files would currently make both sets visible to a reopened store, and old handles retain old locations. Therefore safe compaction cannot be implemented by merely writing new segments and deleting old ones.

Architecture work should compare:

- **Exclusive offline rebuild:** hold exclusive maintenance ownership; copy only protected payload bytes into new immutable standard-format segments; verify each ContentId and complete segment digest; publish a durable active-segment inventory/generation record; reopen and validate it; retain old files until recovery state is settled; only then consider retirement.
- **Online generations:** add a versioned active-segment manifest and generation identity; readers pin one generation under shared synchronization; writers publish a replacement generation; old generations remain until all readers release. This needs a robust process-lifetime registry/lock protocol and migration from stores with no generation manifest.

Both preserve the existing segment format. They require new metadata and an upgrade/compatibility plan. Byte estimates must include simultaneous old plus replacement data, manifest/index writes, failed-attempt residue, and filesystem allocation overhead. Report write amplification as workload-dependent until measured.

## Concurrency and failure matrix

| Event | Existing behavior | Future proof obligation |
| --- | --- | --- |
| Two payload publishers from separate handles | No common writer lock; each can have stale sequence/index state. | Serialize publication and refresh store generation after lock acquisition. |
| V1 name and commit/branch publication overlap | Immutable files may publish independently; no shared transaction boundary. | Ensure all referenced dependencies are durable before root publication and capture stable roots. |
| Branch advancement during V2.4A report | Report locks branch snapshot when possible and rechecks roots; it can return stale-root error. | Exclusive maintenance must prevent new root changes through reclamation. |
| V1 named version publishes during report | Not coordinated with branch lock; final root recheck detects a visible name change in ordinary cases, but does not establish an atomic snapshot. | Include all V1 publishers in coordination. |
| Direct payload reader and future compaction | No reader guard; handle map can reference old files. | Shared reader gate or generation lease held until bytes are owned. |
| Process terminates while holding a std file lock | Linux and Windows public CI harnesses exercise shared/exclusive acquisition and child-process termination on hosted local filesystems. | Observed process-release behavior is scoped to those runner/filesystem combinations. It does not prove network filesystem semantics or power-loss durability. |
| Process terminates during immutable publication | Temp/orphan state may remain; V2.4A does not delete it. | Startup recovery classifies only after authoritative state; prefer leak over loss. |
| Process terminates during proposed compaction | No compaction exists. | Recovery matrix for temp segments, generation record before/after publication, and old file retirement. |
| Detached commit is read by another process | Commit is not a root unless branch ancestry or V1 name protects it; no leases/pins are persisted. | Explicit pins or process-lifetime reader protection before retention decisions. |
| Windows reader handle during segment retirement | No supported retirement protocol exists. | Test real file replacement/delete sharing modes and report exact behavior; never infer from Linux. |
| Network, synced, or unusual filesystem | Not validated by current CI. | Fail closed or document unsupported until locking, atomicity, and durability are tested there. |

## Validation evidence and limits

The existing BranchStore process tests exercise exclusive lock contention and process-death release on Linux and Windows. They prove the tested branch-writer mechanism on those hosted runners; they do not prove coordination for ObjectStore, VersionStore, CommitStore, direct readers, arbitrary filesystems, or power-loss recovery. The V2.4A report tests prove bounded fixture behavior and unchanged files for the tested calls; they are not reclamation safety evidence.

No performance benchmark is required for this architecture PR. Any later performance claim must measure lock acquisition, wait time, writer hold time, reader latency, refresh/reopen cost, and maintenance duration under reproducible conditions.
