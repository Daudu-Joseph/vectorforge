# Read-only reachability report

## Purpose and API

`BranchStore::reachability_report()` returns a deterministic `ReachabilityReport` or a typed error. It performs no persistent mutation and exposes no deletion, expiration, or compaction operation. A missing or corrupt dependency causes an error; callers never receive a partial result that could be mistaken for a complete inventory.

Root classes are:

1. Every persistent named branch reference. Its target commit and all parent ancestors are protected.
2. Every V1 named version in `versions/`. Its decoded manifest and referenced ContentIds are protected even when no V2 commit refers to them.

For each protected commit, the referenced ID-addressed manifest is protected. ContentIds are deduplicated across all protected manifests. Detached commits and ID-addressed manifests without a root path remain in the report as unreachable or unreferenced. “Unreachable” means absent from the defined root graph; it never means disposable.

The report includes the observed roots and root-snapshot digest, sorted reachable/unreachable commit IDs, sorted protected/unreferenced manifest IDs, sorted unique protected/unreferenced ContentIds, segment classifications, and storage counters. It also states `ReachabilityConsistency::NonAtomicObservation`.

## Bounds and deterministic behavior

The report accepts at most 1,048,576 commit records, 1,048,576 manifest records, 1,048,576 payload records, and 1,048,576 roots in each root class. The complete commit graph is capped at 4,194,304 parent edges. A limit or allocation failure returns `ReachabilityError::Resource`; no truncated report is returned.

Directory-derived commit and manifest IDs are sorted by their typed identity. Branch and version roots are sorted by name. Reachable and unreferenced IDs are sorted by identity bytes, and segment entries by segment number. Hash maps/sets are used only for membership and do not determine output order.

## Integrity behavior

The analyzer decodes each commit record, checks file identity and checksum through the existing CommitStore decoder, rejects missing parents and cycles, and resolves every root-reachable manifest. It decodes every ID-addressed manifest in the inventory, checks its content identity, and verifies every payload segment and payload ContentId. A protected manifest or payload that is absent returns a typed `MissingManifest` or `MissingPayload`; malformed records and storage failures preserve their underlying typed errors.

All persisted commits are graph-validated, including detached commits. A corrupt detached record therefore also fails the complete inventory rather than being silently classified. Orphan temporary files outside canonical record-name patterns are not part of the object inventory.

## Segment and byte accounting

Each segment is `FullyProtected` when every record ContentId is protected, `Mixed` when it contains both protected and unreferenced records, and `FullyUnreferenced` when no record is protected. Duplicate logical rows and repeated ContentIds across manifests count once as physical payload identity. Segment records themselves must have unique ContentIds; a duplicate physical identity is treated as corrupt storage.

- `payload_segment_file_bytes` is the sum of complete segment-file lengths.
- `payload_segment_overhead_bytes` is 52 header and digest bytes per segment.
- `protected_payload_record_bytes` and `unreferenced_payload_record_bytes` use the encoded record stride of 32 ContentId bytes plus `dimension * 4` payload bytes.
- `fully_unreferenced_segment_file_bytes` counts complete files currently classified fully unreferenced.
- `mixed_segment_unreferenced_record_bytes` counts only unreferenced record bytes in mixed files; recovering them would require a future rewrite.
- `commit_metadata_bytes` sums complete canonical commit file lengths.
- `manifest_metadata_bytes` sums complete ID-addressed and named V1 manifest file lengths, including separate duplicate encodings if both are persisted.
- `derived_search_index_bytes` is `None`; arbitrary external VFCI paths are not registered by the store.

These measurements do not include filesystem allocation rounding, branch-reference files, coordination/configuration files, or unregistered indexes. Logical unreferenced record bytes do not equal immediately reclaimable disk space. No physical byte count is a deletion recommendation.

## Consistency and concurrency

The branch-reference set is read while holding the existing store-wide OS lock if the lock file already exists. The analyzer never creates the lock file. It captures branch and V1 named-version roots a second time before returning and fails with `StaleRootSnapshot` when the root digest changed.

This is not an atomic store snapshot. The branch lock coordinates cooperating BranchStore writers, including branch advancement and merge publication. It does not coordinate V1 named-version writers, direct CommitStore or manifest publishers, ObjectStore writers, or readers holding prepared collections. Immutable files can be published during the scan. A matching root digest only says the observed branch and named-version roots matched at the two checks; it does not establish that every immutable namespace was frozen between them. The API must not be used to reclaim storage.

## Complexity

Let `C` be inventoried commits, `E` their parent edges, `M` inventoried manifest records plus named manifest entries, `L` total logical records in manifests that must be decoded, `P` unique physical payload records, and `S` payload segments. Commit graph validation and branch reachability are `O(C + E)`. Manifest and payload closure work is `O(L + P)` plus full segment byte/hash validation. Sorting the returned deterministic identities costs `O(C log C + M log M + P log P + S log S)`. Peak memory is `O(C + E + M + P + S)` for bounded graph and report indexes, plus the largest decoded manifest and one verified segment at a time. The implementation does not materialize vector payloads as `Collection` values.

Because the current storage API exposes all ContentIds from one verified segment, the report performs one bounded full-segment verification at a time. The object-count cap is checked before allocating report payload vectors.

## Retention and future work

All files remain unchanged after analysis. Detached commits, orphan manifests, and unreferenced payload records remain stored. Future destructive retention requires a separate approved design for history policy, root coordination, concurrent readers and publishers, mixed-segment compaction, crash recovery, platform-specific durability, and revalidation immediately before mutation.
