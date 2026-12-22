# ADR 0020: Retention and storage coordination proposal

## Status

Proposed for Issues #20–#22; not accepted for production implementation.

## Context

V2.4A provides a bounded read-only reachability observation. Canonical storage spans a rebuilt in-memory ObjectStore location map, immutable payload segments, V1 named manifests, ID-addressed manifests, immutable commits, and mutable branch refs. Independent APIs can publish or read these objects without a common process-wide protocol. A BranchStore OS lock protects cooperating branch transactions only.

Several readers own materialized data after preparation, while direct reads and `TurboVecVersionedIndex` reranking access canonical payload files later. Derived VFCI paths are caller selected and not registered. Consequently, neither a branch lock nor a static reachability report proves that a segment or commit has no active reader.

## Proposed retention policy

Keep the current default: preserve all branch-reachable history, all V1 named versions and their manifests/payloads, detached immutable commits, and residue from interrupted publication. Add no expiry deadlines. Investigate explicit durable pins for detached history and make any future reclamation an explicit maintenance action that consumes a fresh, revalidated plan. Treat external VFCI files as unowned unless a later registration contract is approved.

## Coordination direction for study

Continue evaluating a stable shared/exclusive maintenance gate plus a separate serialized writer transaction lock. Public persistent readers and publishers acquire the maintenance gate shared at the outer operation boundary. Writers then acquire the writer lock exclusively. Explicit maintenance acquires the maintenance gate exclusively and does not then acquire the writer lock. The order is therefore always maintenance gate before writer lock. Composite operations use private already-guarded helpers; public methods do not recursively reacquire guards, and no shared-to-exclusive upgrade is allowed. RAII guard ownership releases locks on returned errors and handle/process termination.

This remains a proposal, not implementation approval. The reader gate must cover each operation from its first persistent dereference until every required byte is owned or the last dependent read completes. A fully materialized `Collection` has no persistent dependency afterward. Versioned accelerated reranking still reads canonical payloads and must remain protected during those reads. The standard-library locking API does not establish fairness: writer and exclusive-maintenance starvation need a supported admission policy or remain an explicit unresolved risk.

Writer handles must refresh the ObjectStore location map after obtaining writer ownership, before lookup or segment sequence decisions. Alternatives are evaluated in the V2.4B research document: transaction-boundary refresh, persistent generation identifiers, immutable map snapshots, explicit invalidation, and quiesced reopen after offline maintenance. Generation metadata would add a format and recovery contract and is not approved here. Refresh cost and lock duration are future measurements, not grounds for an unmeasured optimization.

Existing binaries do not recognize a new maintenance marker or gate. A marker can document a new format but cannot exclude an older process that ignores it. Backward readability and safe mixed-version concurrency are separate properties. Unless an existing-format compatibility gate is proven, destructive maintenance requires operator-enforced exclusive access with all old and non-cooperating processes stopped. There is no process census treated as proof. Network/synced filesystems remain unsupported and unverified pending direct evidence.

## Alternatives

- Branch-only locking is insufficient because payload, manifest, commit, and reader paths do not use it.
- One exclusive lock for every query and write is simpler but serializes the read hot path and has no measurements supporting that trade-off.
- A generation/epoch alone detects change but does not protect open readers from file retirement; it still needs leases or an exclusive maintenance gate.
- Time-expiring leases can mistake a paused process for a dead reader and are rejected absent a correctness proof.
- Reference counting alone is not a transaction across these namespaces and does not protect an in-flight reader.

## Reclamation and compaction gate

No previously computed V2.4A report authorizes deletion. Preserve branch-reachable commits and their closure, all V1 named versions, detached commits, explicitly pinned commits, in-flight publication dependencies, and interrupted-publication residue by default. Pinning and deletion are not implemented. Derived VFCI indexes are rebuildable and caller-managed; they are neither canonical roots nor candidates for deletion unless a future registration and ownership contract is approved.

Any future request must identify authorized candidates under an explicit retention rule; unreachable does not mean disposable. The transaction must establish exclusive maintenance access, refresh authoritative state, validate roots/pins/full closure, create a fresh deterministic plan bound to exact store/root/inventory identities, revalidate under the same gate, prevent publication and reader entry, write/sync/reopen/verify replacement segments, atomically publish a separately approved active-generation inventory, and retire old files only after the new state is authoritative and all dependent readers are excluded. If legacy exclusion or publication outcome is uncertain, retain old files. Recovery prefers leaks over loss and must distinguish process-crash semantics from platform-specific power-loss durability. The existing flat segment scan has no active-generation metadata, so “append replacements then delete old” is not safe.

## Consequences

If adopted after review, ordinary persistent readers could share the maintenance gate and avoid per-query exclusive locking. Fully materialized collection search would not retain a storage guard. Publishers would still serialize and exclusive maintenance would pause cooperating persistent operations unless a more complex generation/lease protocol is proved. Older or non-cooperating programs remain a blocker absent externally enforced offline exclusivity. Lock fairness, stale-map refresh cost, actual replacement/open-handle behavior across supported filesystems, and power-loss guarantees remain unresolved. No production code changes follow from this proposal.

## Sources

- Rust `File` locking documents exclusive/shared lock lifetime, process-handle release, and platform-specific mappings to Unix `flock` and Windows `LockFileEx`: [std::fs::File](https://doc.rust-lang.org/std/fs/struct.File.html).
- Git protects unreachable objects with configurable prune grace periods and warns that immediate pruning increases concurrent-writer risk: [git-gc](https://git-scm.com/docs/git-gc.html).
- lakeFS documents retention windows and races where shared physical objects or references can be missed by collection: [garbage collection](https://docs.lakefs.io/admin/garbage-collection/) and [data retention](https://docs.lakefs.io/data-retention/).
- RocksDB pins live versions for active reads and tracks which files remain in use: [stale-file deletion](https://github.com/facebook/rocksdb/wiki/Delete-Stale-Files) and [live SST files](https://github.com/facebook/rocksdb/wiki/How-we-keep-track-of-live-SST-files).

These systems are comparisons, not implementations to copy. Their semantics do not establish VectorForge's cross-platform guarantees.
