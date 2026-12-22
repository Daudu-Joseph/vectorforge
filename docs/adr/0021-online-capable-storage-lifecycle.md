# ADR 0021: Online-capable storage lifecycle

## Status

Proposed for V2.4B architecture review. No persistent format change, destructive operation, or production coordination implementation is approved by this record.

## Context

V1 logical manifests and V2 commits refer to content by stable `ContentId`; their identities do not encode physical segment locations. `ObjectStore`, however, discovers locations by scanning every flat `sNNNNNNNN.vfsg` file at open and stores a process-local map. The flat scan is the only active-segment inventory. Keeping old and replacement files together therefore gives the current code no way to distinguish active files from retired files.

Writers validate and publish through several independent public paths. The BranchStore OS lock covers cooperating branch create/advance/merge transactions, not direct payload, V1 version, ID-manifest, or CommitStore publication. Readers cache a location map and open segment files during payload resolution and versioned-index reranking. Prepared `Collection`s are owned and independent after successful materialization. The read-only reachability report does not freeze all namespaces or readers.

The intended lifecycle should support an initial operator-enforced offline mode and later online mode using the same persistent mapping and crash protocol.

## Proposed decision

Treat the physical active segment set as an immutable storage generation selected by a small authoritative current-generation reference. Keep logical ManifestIds, CommitIds, ContentIds, V1 version files, and VFCI logical membership independent of physical location.

Each generation record would canonically list its exact immutable segment set and validate file size, count, identity and checksum. The current reference would point to one generation and be replaced atomically with an expected-old-generation check. The in-memory ContentId-to-location map would be derived only from the selected generation. A full persisted per-object map is not justified without evidence that rebuilding this derived map is too costly.

Every payload publication must publish a generation containing the new segment before a manifest, commit, named version, or branch can make the payload reachable. Batch publication can amortize generation metadata. The initial simple full segment inventory has O(S) metadata size and publication work; a persistent tree or delta chain is not introduced without measurements.

## Reader and writer protocol proposal

All persistent writers participate in a store-wide lifecycle boundary. A writer holds shared lifecycle admission and serialized writer ownership from before authoritative ContentId lookup/reuse through payload publication and publication of the logical record/reference that depends on it. A maintenance publication takes exclusive lifecycle ownership, waits for those writers, refreshes current generation and roots, and rejects or replans any stale candidate set before switching the current reference.

Persistent readers select the current generation while protected by a brief lifecycle handshake, acquire an OS-backed shared generation pin, then release the global selection gate. They retain the generation pin through the last file-dependent read. Existing readers can finish on the previous generation while new readers select the newly published one. Retirement requires that the generation is no longer current and that an exclusive generation pin succeeds. `Arc` may share an immutable snapshot within one process but cannot replace cross-process pins.

An object-store handle must not use a stale generation map for a new operation. V2.4E must choose explicit per-operation snapshot/read-guard APIs or synchronized current-generation refresh. Pinning every generation for the entire lifetime of a `VersionStore` handle is safe but can prevent reclamation indefinitely and is not the desired online behavior.

Composite operations use internal already-guarded helpers. Lock order and release paths must be explicit; no recursive acquisition or shared-to-exclusive upgrade is allowed. Lock fairness, starvation behavior, and platform-specific shared-lock/open-file semantics remain proof obligations.

## Offline and online modes

Both modes use the same generation inventories, integrity validation, stale-plan checks, COW publication, and recovery classification.

- Offline mode substitutes an operator-enforced quiescence proof for active-reader pins and writer admission. It still requires explicit retention authorization and the full integrity/publication protocol; reopening is required after maintenance.
- Online mode permits searches and writes during replacement construction. It adds cross-process generation pins, participating writer transactions, an exclusive current-generation switch barrier, and deferred old-generation retirement after all pins end.

Zero readers does not make every unreachable commit disposable. Retention policy and explicit candidate authorization remain separate.

## Content reuse race

If a writer finds ContentId A and plans to publish a manifest/commit while maintenance plans to remove A, a generation CAS alone is insufficient. The writer must keep lifecycle admission across the lookup and all dependent logical publication. Maintenance cannot switch generations during that interval. At its publication barrier, maintenance re-reads all roots and validates the full plan; a newly reachable A invalidates the plan. After a successful generation switch, a later writer resolves through the new generation and, if A is absent, republishes the exact payload before any reference.

## Migration and compatibility

The V1 `store.vfst` parser checks an exact format version. A sidecar-only generation protocol would be ignored by an older binary, which would continue scanning the legacy flat segment directory. Safe mixed-version concurrency is therefore not established by adding a marker. A future migration likely needs a capability/version transition that old binaries reject, preceded by operator-enforced quiescence. Backward readability must be documented separately from safe concurrent access. No migration or format update is approved in V2.4B.

## Recovery and durability

Write and verify replacement segments and the immutable generation record before replacing the current reference. Keep the old generation and files through an ambiguous pointer-publication outcome. New readers select the current reference; existing readers retain pins on older generations. Only after pointer durability is confirmed and the old-generation exclusive pin succeeds may retirement begin. If interruption occurs during retirement, the current generation remains authoritative; leftover old files are residue and can be reported or safely resumed later. Prefer leaks to data loss.

Unix parent-directory synchronization and Windows process-visible rename behavior are distinct. The existing safe standard-library helper cannot sync a Windows parent directory and does not claim power-loss durability. Windows retirement must not proceed on an unconfirmed durable-current outcome without a separately reviewed platform mechanism. Network and synced filesystems remain unsupported until validated.

## Retention

Mark-and-inventory remains authoritative. Preserve branches and ancestry, every V1 named version, detached commits by default, explicit future pins, in-flight dependency roots, active reader snapshots, and required generation/recovery metadata. No automatic expiration is introduced. Caller-managed VFCI files are not roots or deletion candidates. The reachability report is not deletion authority.

## Alternatives rejected or deferred

- Flat directory scanning cannot represent generations and is insufficient for COW replacement.
- A mutable inventory without immutable generation snapshots cannot protect existing readers.
- A full persistent per-object location map duplicates metadata and adds consistency obligations without measured need.
- A grace period alone cannot prove no paused writer or reader still depends on a candidate.
- `Arc` and thread epochs are process-local and cannot establish cross-process file safety.
- Appending replacement segments and deleting old files without an authoritative mapping transition is unsafe.

## Consequences and unresolved questions

The proposal creates a clear logical/physical boundary and gives offline and online maintenance one protocol. It adds format/migration work, generation metadata publication, cross-process reader protection, stale-map refresh, lifecycle participation for every publisher, and a second delayed-retirement phase. Full inventory metadata and lock duration may become costs; these are not yet measured.

Before implementation, reviewers must resolve exact generation encoding and migration behavior, failure handling for current-reference replacement on Windows, reader-pin admission/retirement races, lock fairness, handle refresh semantics, and how external/non-cooperating processes are excluded. Unsupported filesystems must fail closed. Index-generation reuse and incremental indexing may proceed independently only if they retain ContentId references and do not depend on physical segment locations or deletion.

## References

Prior-art references and adaptation limits are recorded in [`online-storage-lifecycle.md`](../v2/online-storage-lifecycle.md). Relevant primary sources include the Iceberg [reliability model](https://github.com/apache/iceberg/blob/main/docs/docs/reliability.md), Delta [concurrency protocol](https://docs.delta.io/concurrency-control/), Qdrant [immutable segment design](https://qdrant.tech/articles/immutable-data-structures/), RocksDB [obsolete-file lifetime](https://github.com/facebook/rocksdb/wiki/Delete-Stale-Files), PostgreSQL [MVCC](https://www.postgresql.org/docs/15/mvcc-intro.html), and Rust [`Arc`](https://doc.rust-lang.org/std/sync/struct.Arc.html) / [epoch guards](https://docs.rs/crossbeam-epoch/latest/crossbeam_epoch/).
