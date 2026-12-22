# ADR 0020: Retention and storage coordination proposal

## Status

Proposed for Issues #20–#22; not accepted for production implementation.

## Context

V2.4A provides a bounded read-only reachability observation. Canonical storage spans a rebuilt in-memory ObjectStore location map, immutable payload segments, V1 named manifests, ID-addressed manifests, immutable commits, and mutable branch refs. Independent APIs can publish or read these objects without a common process-wide protocol. A BranchStore OS lock protects cooperating branch transactions only.

Several readers own materialized data after preparation, while direct reads and `TurboVecVersionedIndex` reranking access canonical payload files later. Derived VFCI paths are caller selected and not registered. Consequently, neither a branch lock nor a static reachability report proves that a segment or commit has no active reader.

## Proposed retention policy

Keep the current default: preserve all branch-reachable history, all V1 named versions and their manifests/payloads, detached immutable commits, and residue from interrupted publication. Add no expiry deadlines. Investigate explicit durable pins for detached history and make any future reclamation an explicit maintenance action that consumes a fresh, revalidated plan. Treat external VFCI files as unowned unless a later registration contract is approved.

## Coordination direction for study

Evaluate a stable shared/exclusive maintenance gate plus a separate serialized writer transaction lock. Cooperating persistent readers and publishers would take a shared maintenance guard; writers would additionally take the exclusive writer guard. A future maintenance operation would take the maintenance guard exclusively for root validation, planning, mutation, and recovery publication. Lock order would be maintenance first, writer second; nested public methods would be refactored to guarded internal helpers.

This direction is not accepted yet. Writers must refresh stale ObjectStore maps while serialized. Compatibility with older binaries that do not take the new gate must be resolved. Local filesystem and process-crash tests are not enough for network filesystems or power-loss claims. Exclusive offline maintenance remains a simpler alternative only when an operator can ensure all non-cooperating processes are stopped.

## Alternatives

- Branch-only locking is insufficient because payload, manifest, commit, and reader paths do not use it.
- One exclusive lock for every query and write is simpler but serializes the read hot path and has no measurements supporting that trade-off.
- A generation/epoch alone detects change but does not protect open readers from file retirement; it still needs leases or an exclusive maintenance gate.
- Time-expiring leases can mistake a paused process for a dead reader and are rejected absent a correctness proof.
- Reference counting alone is not a transaction across these namespaces and does not protect an in-flight reader.

## Reclamation and compaction gate

No previously computed V2.4A report authorizes deletion. Any later design must exclude publishers and readers, capture roots and explicit pins, validate full closure, bind a plan to exact identities and generation, revalidate under exclusive maintenance ownership, and prefer retained leaks after interruption. Segment compaction needs active-generation metadata because the current flat segment scan would expose old and replacement files together. Replacement records must preserve exact payload bits and ContentIds, be fully reopened and verified, and remain alongside old files until a recoverable publication selects the new generation and readers are known safe.

## Consequences

If adopted after review, ordinary readers could share the maintenance gate and avoid per-query exclusive locking. Publishers would still serialize and compaction would pause cooperating readers unless a more complex generation/lease protocol is proved. Older or non-cooperating programs remain a blocker until an upgrade compatibility contract exists. No production code changes follow from this proposal.

## Sources

- Rust `File` locking documents exclusive/shared lock lifetime, process-handle release, and platform-specific mappings to Unix `flock` and Windows `LockFileEx`: [std::fs::File](https://doc.rust-lang.org/std/fs/struct.File.html).
- Git protects unreachable objects with configurable prune grace periods and warns that immediate pruning increases concurrent-writer risk: [git-gc](https://git-scm.com/docs/git-gc.html).
- lakeFS documents retention windows and races where shared physical objects or references can be missed by collection: [garbage collection](https://docs.lakefs.io/admin/garbage-collection/) and [data retention](https://docs.lakefs.io/data-retention/).
- RocksDB pins live versions for active reads and tracks which files remain in use: [stale-file deletion](https://github.com/facebook/rocksdb/wiki/Delete-Stale-Files) and [live SST files](https://github.com/facebook/rocksdb/wiki/How-we-keep-track-of-live-SST-files).

These systems are comparisons, not implementations to copy. Their semantics do not establish VectorForge's cross-platform guarantees.
