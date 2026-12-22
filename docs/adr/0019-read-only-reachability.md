# ADR 0019: Read-only reachability before reclamation

## Status

Accepted for V2.4A. Destructive reclamation is not part of this decision.

## Context

VectorForge stores canonical vector payloads in immutable segments, V1 manifests under named-version and ID-addressed namespaces, immutable VFCM commits, and mutable branch references. Existing V1 names, detached commits, and caller-managed search-index files can outlive a branch head. A record absent from current branch ancestry therefore cannot be treated as disposable.

The report must show logical reachability without changing files, deleting data, or claiming an atomic snapshot across storage subsystems. The existing branch lock coordinates cooperating branch operations only. It does not coordinate V1 version publication, standalone CommitStore publication, ObjectStore writes, or prepared readers.

## Decision

Use deterministic mark-and-inventory analysis. Mark roots are all persistent branch heads and their complete commit ancestry, plus all published V1 named versions. Marking continues from reachable commits to their manifests and from protected manifests to unique ContentIds. All commit records, ID-addressed manifest records, and payload segments are inventoried so detached and unreferenced records are reported separately.

Every on-disk commit is integrity-decoded and the complete commit graph is checked for missing parents and cycles. Missing or corrupt roots and dependencies fail the operation without returning a partial report. Detached commits and ID-addressed manifests remain listed as unreferenced; the report never interprets that state as deletion permission.

Payloads are classified by their containing immutable segment. A fully unreferenced segment is a measurement of current contents only. An unreferenced record in a mixed segment is counted separately because recovering its bytes would require a future compaction operation. No segment is rewritten here.

Root references are captured under the existing branch writer lock only when its coordination file already exists; the read-only operation does not create that file. Roots are captured again after inventory. A changed branch or V1 root returns a stale-snapshot error. Matching before and after does not prove a cross-namespace atomic snapshot: standalone immutable publishers, V1 writers, payload writers, and readers are not held under one shared lock. The report explicitly says `NonAtomicObservation` and cannot authorize reclamation.

The report is bounded to 1,048,576 inventoried records per object namespace and 4,194,304 total commit parent edges. Exceeding a cap or failing a fallible allocation returns a typed resource error. Output IDs, names, and segment rows have canonical deterministic ordering.

## Alternatives considered

- **Reference counts:** rejected for this phase. Every publication, merge, legacy name, and interrupted publication would need transactional count maintenance and repair semantics. Immutable sharing also makes a count describe references, not whether a physical segment can be reclaimed.
- **Immediate delete of unreachable records:** rejected. Detached commits and old named versions are valid historical data, and current reader/publisher coordination is insufficient to establish safe reclamation.
- **Full segment rewrite / compaction:** deferred. It changes physical storage and needs an explicit retention policy, crash protocol, reader protection, and post-write verification.
- **Unbounded mark-and-sweep:** rejected for an API that can be called on externally grown stores. Explicit caps and all-or-error results make resource limits visible.

## Prior art

Git's `git gc` and `git prune` derive object liveness from refs and other protected roots, with grace periods for recently unreachable objects. IPFS distinguishes recursively pinned content from cached, unpinned blocks. lakeFS scans retained branch state and documents races and retention windows around collection. RocksDB retains obsolete files while live versions and readers may still reference them. These systems provide useful comparisons, but their storage and coordination models are not interchangeable with VectorForge.

- [Git `git-gc`](https://git-scm.com/docs/git-gc.html) and [Git `git-prune`](https://git-scm.com/docs/git-prune)
- [IPFS pinning](https://docs.ipfs.tech/how-to/pin-files/)
- [lakeFS garbage collection](https://docs.lakefs.io/admin/garbage-collection/) and [data retention](https://docs.lakefs.io/data-retention/)
- [RocksDB stale-file deletion](https://github.com/facebook/rocksdb/wiki/Delete-Stale-Files) and [live SST tracking](https://github.com/facebook/rocksdb/wiki/How-we-keep-track-of-live-SST-files)

## Consequences and later gates

The report can cost a full scan of all commit files, all ID-addressed manifest files, and all payload segments, even when only a small fraction is branch-reachable. It does not inventory arbitrary external VFCI search indexes. It reports `derived_search_index_bytes: None` because those paths are caller-selected and are not registered in persistent store metadata.

Before any destructive operation, a later design must establish explicit retention roots and policies for detached commits and historical names, coordinate all publishers, protect readers and prepared collections, define cross-platform publication and recovery, account for mixed segments, and provide a dry-run/revalidation protocol. V2.4A authorizes none of those mutations.
