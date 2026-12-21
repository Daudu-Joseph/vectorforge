# 0018. Cross-process locking and mutable reference publication

**Status:** Accepted for Issue #5 implementation. Issue #4 remains open until the cross-process release/death tests pass on supported CI runners.

## Context

V2.1 stores immutable commits and has no mutable branch references. A later branch update must serialize cooperating writers, compare the current reference against the caller's expected value, then publish a complete replacement. The lock must be released after process termination, and its file's existence must not represent whether a lock is held.

## Decision

Use `std::fs::File::lock` on a persistent, store-wide coordination file for every branch-reference writer. Open the existing file for read and write, creating it if absent without truncation; acquire the OS lock on a newly opened handle and retain that handle for the full compare-and-swap transaction. Never remove or replace the coordination file. Its on-disk presence is only a stable rendezvous path; the operating-system lock is the coordination state. The canonical V1 branch-reference record and filename rules are specified in [`branch-reference-v1.md`](../specs/branch-reference-v1.md).

`File::lock` is stable from Rust 1.89. Its current Unix implementation uses `flock`; its Windows implementation uses `LockFileEx`. The operating system releases the lock when the owning handle closes, including process termination. The lock is advisory or mandatory according to platform behavior and coordinates only writers that follow the VectorForge protocol. Open a distinct handle for each transaction; do not clone a held handle or acquire the same lock twice through one handle. If the project adopts this API, its supported Rust version must be documented as 1.89 or newer.

A single store-wide lock is proposed initially. It keeps creation and lifetime rules simple and prevents two updates from racing while either is checking a current head or publishing a replacement. It serializes updates to different branches. A per-branch lock can be considered only after contention is measured and after a race-free lock-file naming and lifecycle protocol is specified.

### Reference update transaction

1. Validate the branch name using one portable grammar and open/acquire the persistent writer lock.
2. Read and validate the current reference while holding the lock. Compare it with the expected old `Option<CommitId>`; return a typed concurrent-update error without writing on mismatch.
3. Validate that the new CommitId resolves to a valid immutable commit before publication.
4. Encode a bounded, versioned, checksummed reference record in a unique sibling temporary file created with `create_new`; write all bytes and call `sync_all` on the temporary file.
5. Atomically replace the reference using same-directory `std::fs::rename` without deleting the old target first. Keep the writer lock until the replacement and required directory barrier finish.
6. On Unix, sync the parent directory after replacement. If this barrier fails, report that the new reference is already visible and its directory-entry durability is unconfirmed; do not report an ordinary pre-publication failure.

The exact reference encoding, error variants, branch-name grammar, and temporary-name cleanup rules remain part of Issue #5 implementation review. They must not weaken VFCM commit immutability.

### Reader and recovery behavior

Readers do not acquire the writer lock. Each lookup opens one reference file once and decodes that file as one snapshot. On filesystems where same-directory replacement is atomic, a reader that overlaps an update sees the complete old record or complete new record, never an in-place mixture. Separate lookups may straddle a concurrent update and need not form a multi-reference snapshot. A missing reference is a typed not-found result; a malformed or checksum-invalid record is a typed integrity error and is not silently repaired.

On process termination before replacement, the old reference remains authoritative; an incomplete unique temporary file may be left behind and is ignored. After replacement, the new complete reference is visible. Reopening must validate its record and target commit. Startup must not promote temporary files. Tests must cover the Windows sharing behavior while readers hold open handles and the exact replacement behavior on supported Windows and Unix filesystems.

## Durability boundary

On Unix, file `sync_all` plus successful parent-directory `sync_all` is the intended publication barrier. It is an OS/filesystem request, not proof against every power failure, controller cache, or filesystem implementation. If directory sync fails after rename, publication has occurred but power-loss persistence is unconfirmed.

On Windows, the safe Rust standard library provides file sync and replacement but no portable safe parent-directory sync. A successful update therefore establishes process-visible replacement and file sync, not confirmed power-loss persistence of the directory entry. Process-kill tests do not establish power-loss durability. No stronger Windows claim is permitted without a reviewed API/dependency and appropriate platform evidence.

This proposal is for supported local filesystems. NFS, SMB/CIFS, removable-media behavior, and non-cooperating writers are outside the guarantee until separately tested. A lock is coordination, not an access-control or security boundary.

## Alternatives considered

- **Lock-file existence or PID files:** rejected. Creation/check/removal is subject to races, and process termination can leave stale files. File presence does not prove a live lock.
- **Process-local mutex:** rejected because separate processes do not share it.
- **A new locking crate (`fs4`, `fd-lock`, or similar):** not selected. Rust 1.89+ already exposes the required OS lock through `std::fs::File`; adding a wrapper and transitive dependency has no demonstrated benefit for the current local-filesystem scope. Revisit if the supported Rust version must remain below 1.89 or if network filesystem semantics are required.
- **Named Windows mutex plus Unix file locks:** rejected for this design because it needs separate platform backends, adds namespace/abandonment behavior to maintain, and has no benefit over the standard cross-platform file-lock API for cooperating local writers.
- **Per-reference locks:** deferred. They add path identity, case-folding, creation, and stale-path concerns before update contention has been measured.
- **Readers also take the writer lock:** rejected for ordinary single-reference lookups. Immutable records plus atomic replacement provide snapshot reads without blocking readers. Multi-reference transactions are out of scope.
- **Delete the old reference then rename:** rejected because a crash between operations creates a missing reference.

## Validation required before Issue #5 is complete

- Linux and Windows CI must exercise two independent processes racing to advance the same reference; exactly one matching expected-old update succeeds.
- A child process must acquire the lock and terminate; a second process must then acquire it without stale-lock cleanup.
- Fault injection before temp creation, during write, after file sync, before replacement, after replacement, and during the Unix directory barrier must classify whether old or new is visible and whether durability is confirmed.
- Readers must repeatedly open/decode while writers replace the reference; every observed record must be valid and equal to one published head.
- Stale expected-old values, missing commits, malformed/corrupt refs, duplicate branch creation, branch-name edge cases, and Windows open-handle replacement must have deterministic tests.
- A successful process-crash test must be described only as process-crash evidence, never as a power-loss test.

## References

- Rust `File` locking API and platform mapping: [std::fs::File](https://doc.rust-lang.org/std/fs/struct.File.html#method.lock).
- Rust same-filesystem replacement API: [std::fs::rename](https://doc.rust-lang.org/std/fs/fn.rename.html).
- Windows replacement behavior and limitations: [ReplaceFileW](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-replacefilew).
- Existing VectorForge process-crash evidence and platform limitations: [Persistence and recovery](../specs/persistence-recovery.md).
