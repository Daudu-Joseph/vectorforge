# Proposed GitHub plan for VectorForge V2

Draft for maintainer review. No milestones, labels, or issues have been created on GitHub.

## Milestones

### V2.1 — Immutable commit records

Scope: canonical typed identities, immutable commit storage, parent links, and explicit V1 named-manifest participation. No branch refs or merge operation.

### V2.2 — Branches and ancestry

Scope: evaluated cross-process writer coordination, compare-and-swap branch refs, detached history access, rollback semantics, and unique/multiple lowest-common-ancestor handling. This milestone cannot start branch implementation until the locking and per-platform durability design is reviewed.

### V2.3 — Merge and retention foundations

Scope: read-only deterministic merge planning, explicit conflict resolution, reachability diagnostics, and evidence-based compressed-generation reuse. Destructive GC and segment compaction remain separately gated.

## Proposed issues

### Milestone V2.1 — Immutable commit records

1. **Specify canonical V2 commit identity and record format** (`design`, `phase:v2.1`)
   - Freeze VFCM v1 field order, domain separation, parent ordering, metadata encoding, size limits, typed errors, and golden byte examples.
   - Acceptance: every identity-bearing field is specified; absent versus empty optional values are distinct; no implicit timestamp or nondeterministic map serialization exists.

2. **Add typed manifest and commit identities** (`implementation`, `phase:v2.1`)
   - Expose a typed V1 manifest identity without changing VFML v1 bytes; add typed CommitId and deterministic commit encode/decode.
   - Acceptance: deterministic identity; manifest, parents, timestamp, author, and message changes alter identity; malformed, truncated, corrupt, and unsupported records reject.

3. **Persist immutable commits with validated history** (`implementation`, `phase:v2.1`, `safety`)
   - Add immutable commit publication/reopen, validate manifest resolution and parent closure, and make identical duplicate publication idempotent.
   - Acceptance: root/single/multiple parents round-trip; missing dependencies, cycles, and ID/path mismatch reject; interruption leaves no partial final record; V1 named files and exact historical search remain unchanged.

   - V1 participation is part of issue 3: a root commit may reference an existing V1 manifest identity without rewriting its file or inventing pre-import ancestry.

### Milestone V2.2 — Branches and ancestry

4. **Evaluate safe cross-process writer locks and durability by platform** (`design`, `phase:v2.2`, `safety`, `needs-evidence`)
   - Compare OS-backed lock options and support/liveness behavior on Windows and Unix; define stale-owner, process death, and filesystem limits.
   - Acceptance: no existence-only lock; tested competing-process behavior and documented process-crash versus power-loss guarantees; decision approved before branch refs.

5. **Add branch refs with expected-head compare-and-swap** (`implementation`, `phase:v2.2`, `safety`)
   - Create/read/list/update/delete refs only after issue 5 approval.
   - Acceptance: stale expected head cannot publish; ref is old or new after injected process interruption; branch never names an incomplete commit closure; durability status is explicit.

6. **Implement detached access, rollback, and common-ancestor queries** (`implementation`, `phase:v2.2`)
   - Add read-only commit checkout and explicit rollback semantics; return all best common ancestors.
   - Acceptance: missing/cyclic history is typed; multiple best bases return `AmbiguousBase`; rollback cannot silently rewrite a branch head.

### Milestone V2.3 — Merge and retention foundations

7. **Implement deterministic read-only three-way merge planning** (`implementation`, `phase:v2.3`)
   - Merge by logical ID and ContentId with dimension, metric, and embedding-space compatibility diagnostics.
   - Acceptance: complete decision-table tests; stable output ordering; unknown embedding identity stays unknown; conflicts produce no writes; multiple-base history rejects.

8. **Publish explicitly resolved merge commits** (`implementation`, `phase:v2.3`, `safety`)
   - Bind per-ID resolutions to exact base/ours/theirs commits and publish the two-parent commit with expected target head.
   - Acceptance: no implicit winner; stale plans/heads reject; canonical objects and manifest verify before ref movement; injected interruption preserves a valid old or new branch closure.

9. **Add read-only reachability and retention reports** (`implementation`, `phase:v2.3`, `safety`)
    - Report roots, reachable commits/manifests/ContentIds, active leases, whole-segment candidates, and estimated reclaimable bytes.
    - Acceptance: independent reachability oracle agrees; changed roots invalidate a report; no object or history is deleted.

10. **Validate compressed-generation reuse keys and membership integrity** (`research`, `phase:v2.3`, `needs-evidence`)
    - Compare canonical slot ordering, calibration, engine/config compatibility, membership masks, serialization/reopen, and incremental updates against full rebuild.
    - Acceptance: reuse is recommended only for proven exact mapping/configuration; otherwise explicit rebuild; exact search remains authoritative; no HNSW or routing work.

11. **Evaluate V2 storage and search workloads** (`benchmark`, `phase:v2.3`, `needs-evidence`)
    - Prepare deterministic 10K/50K/100K/1M workload matrix covering history shapes, branch counts, replacement rates, merge, recovery, GC reports, and index reuse.
    - Acceptance: fixed seeds, raw artifacts and hardware recorded; 1M runs are cloud-only and separately authorized; no performance threshold is claimed before approval.

## Labels

Suggested labels: `phase:v2.1`, `phase:v2.2`, `phase:v2.3`, `type:design`, `type:implementation`, `type:research`, `type:benchmark`, `safety`, `needs-review`, and `needs-evidence`. Labels remain optional metadata and should not substitute for issue dependencies.

## Review and release workflow

- Keep `main` on reviewed release commits; open focused pull requests from feature branches based on the public V2 development branch.
- Each issue should link its acceptance criteria, tests, documentation, and dependent issue IDs before work starts.
- Keep the V2 Phase 0 specification and ADR decisions versioned in this public checkout after review. Record failed experiments and measured limitations with commands, data identity, hardware, and raw artifacts.
- Inspect workflow triggers before any push. Cloud execution, issue creation, remote branch publication, pull requests, and releases each require their own explicit authorization.
- Preserve the private development repository as separate historical evidence. Do not add it as a remote or import its commits.
