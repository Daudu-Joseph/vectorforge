# Resolved merge publication

**Status: implementation prepared for PR review.** The additive manifest namespace and transaction semantics are approved. Linux and Windows CI validation is pending.

## Manifest namespace and lookup

New immutable manifests are stored at `manifests/m-{ManifestId}.vfml`. Each file contains the existing canonical VFML V1 encoding. `ManifestId` calculation, existing named-version files, and their identities remain unchanged. The namespace is authoritative immutable metadata, not a derived search cache. It is created lazily, requires no migration, and never stores vector payloads.

Lookup checks the direct identity path first, bounds the file read to the V1 format maximum of 41,943,100 bytes (one header, at most 1,048,576 records of 40 bytes, and one 32-byte digest), decodes and checks the checksum, and verifies that the decoded manifest computes to the requested ID. A present corrupt or misidentified file is returned as an error; it is never concealed by legacy fallback. Only a missing direct file allows lookup to scan legacy named versions. Direct lookup performs one path lookup and a bounded decode. Legacy discovery is O(V) opens and decodes, where V is the number of named versions.

Publication validates the complete payload closure and then publishes by the existing same-directory temporary-file, file-sync, immutable hard-link, and supported directory-sync mechanism. An existing record is reused only after it decodes, verifies to the requested ID, and matches the canonical bytes. A corrupt record is not repaired or overwritten. Concurrent identical publishers converge on one immutable path. Directory synchronization limitations remain platform-specific; Windows parent-directory power-loss durability is unverified.

## Merge resolution

The authoritative plan is recomputed from immutable `base`, `target`, and `source` CommitIds at publication. A supplied plan must be structurally equal to that recomputed plan. Each resolution binds the full input triple and exact conflict identity, including logical ID, conflict kind, and optional base/target/source ContentIds.

Every conflict requires exactly one choice: use an available base, target, or source entry; delete the entry; or select an existing ContentId. Missing, duplicate, extra, stale, altered, and invalid choices reject publication. Selected ContentIds are validated as part of resolving the complete result manifest. No new vectors, interpolation, averaging, or semantic-equivalence inference is performed. Unknown embedding-space compatibility remains unknown.

Identical target/source CommitIds return a documented no-op and publish nothing. Distinct ancestor/descendant inputs retain explicit two-parent merge behavior; fast-forward optimization is deferred. Unrelated histories and multiple best common ancestors remain errors.

## Publication transaction

The source is pinned by immutable CommitId. The target branch's writer lock is acquired before reading the authoritative target head and held through plan recomputation, resolution validation, payload verification, immutable manifest and commit publication, and reference publication. The merge calls a helper that assumes the lock is already held; it does not reacquire the lock.

The result manifest is deterministic and sorted by logical ID. Publication order is: validate exact inputs and plan; resolve all conflicts; verify selected payload dependencies; publish/reuse the immutable manifest; publish an immutable commit with ordered parents `[target, source]`; atomically advance the target reference using expected-old target validation. A stale target is rejected before new records are published. The source branch is not reread because the source CommitId is pinned.

Any interruption after manifest or commit publication can leave unreachable immutable data. No automatic cleanup occurs. If the reference has advanced but durability is unconfirmed, the operation reports that ambiguous outcome; retry with the old expected target cannot overwrite a subsequent update. Process-crash guarantees and supported directory synchronization are retained; power-loss durability is not claimed universally.

The lock covers payload validation and immutable writes to preserve the required transaction boundary. This increases global writer-lock hold time and is recorded for later measurement rather than weakened here. Merge work does not copy payloads. Cost includes manifest discovery, result construction, payload reads and validation, immutable writes, ancestry validation, and the serialized branch update; no constant-time or zero-cost claim is made.

## Failure states and reachability

Failures distinguish no publication, manifest without commit, commit without reference advancement, stale target, successful advancement, and visible advancement with durability unconfirmed. Unreachable immutable records are retained.

V2.4A's read-only report accounts for named branch heads, reachable commit ancestry, ID-addressed manifests, legacy named-version roots, referenced canonical payloads, and unreachable immutable records. It implements no garbage collection or deletion and is not an atomic cross-namespace snapshot.
