# 0017. Immutable commit identity and persistence

**Status:** Accepted for V2.1.

## Context

V1 named versions identify immutable manifest snapshots but carry no ancestry. V2 needs an immutable event identity that remains distinct from snapshot identity, while preserving V1 files and canonical ContentId payloads.

## Decision

Add `ManifestId` and `CommitId` as distinct 32-byte types. A V1 `ManifestId` is its existing SHA-256 trailer. A V2 commit uses the exact canonical `VFCM` version 1 encoding and domain-separated identity in [`commit-record-v1.md`](../specs/commit-record-v1.md). All encoded fields participate in identity; parent order is significant; metadata is explicit and deterministic.

Commit records are immutable files under `commits/`, published using the existing temporary-write, file-sync, and hard-link mechanism. Publication validates the candidate manifest and payload closure and the existing parent graph. Full reachable payload verification is an explicit history-validation operation; publication does not reread every ancestor payload. V1 named versions can be explicitly represented by root commits and are never rewritten.

## Consequences

- The same manifest may have several commit identities because parents or descriptive metadata differ.
- Root, single-parent, and multi-parent records are representable, but V2.1 does not implement branch refs, rollback, merge, or GC.
- Parent traversal is O(C + E) for reachable commits and parent edges; V1 manifest discovery scans existing names and bytes. No cache is added before measurements justify one.
- Existing V1 APIs and bytes remain unchanged.
- Unix directory synchronization and Windows directory-entry limitations are reported separately. Process-crash evidence is not a power-loss guarantee.
- Cross-process writer locking is a prerequisite for mutable refs, not immutable commit publication.

## Rejected alternatives

- Reusing a manifest digest as commit identity would erase parent and metadata distinctions.
- Nondeterministic serialization or implicit timestamps would make identity depend on local execution.
- Rewriting V1 manifests to add ancestry would break compatibility and fabricate history.
- Selecting one parent implicitly for a multi-parent record would lose semantic information.

## Validation

V2.1 tests deterministic identity, canonical decoding and rejection, immutable publication, interrupted publication, ancestry validation, V1 root references, and existing exact historical search compatibility. Heavy suites and cloud validation are outside this decision.
