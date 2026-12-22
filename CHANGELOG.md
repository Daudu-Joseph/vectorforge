# Changelog

Notable changes are recorded here for each release and development milestone.

## Unreleased

### Added

- Root-package MSRV metadata and CI validation for Rust 1.89.
- ADR 0018 records the accepted OS-backed writer lock and reference publication contract. Persistent CAS branch references were added in PR #14; Linux, Windows, and Rust 1.89 CI passed.

## Development milestones

### V2.1 - Immutable commit records (2026-12-21)

- Added typed `ManifestId` and `CommitId`, VFCM v1 canonical encoding, checksummed immutable commit persistence, ancestry validation, and explicit V1-root compatibility.
- Added independent golden vectors for manifest identity, parent relationships and order, metadata presence, timestamp boundaries, and record encoding.
- Validated default and no-default feature builds, Clippy, formatting, unit, integration, and documentation tests on Linux and Windows in [PR #12](https://github.com/Daudu-Joseph/vectorforge/pull/12).

### V2.2 - Branches and ancestry (complete)

- Issues #4–#6 are closed. PR #14 added persistent named references to immutable CommitIds with store-wide OS locking, expected-old comparison, atomic replacement, and typed durability outcomes. PR #15 added detached commit access, historical exact search, and deterministic ancestry discovery.
- Rollback mutation remains deferred; this milestone does not claim rollback support. Windows parent-directory power-loss durability remains unconfirmed.
- Future performance investigations: measure global writer-lock hold duration, repeated target-closure validation, and historical commit preparation cost before considering changes.

### V2.3 - Merge and retention foundations (complete)

- Issue #7 is complete in PR #17, merged to `development/v2` at `ccee730150ce8281856606e53edb347c8dee59af`. It adds deterministic read-only three-way merge planning by logical ID and ContentId.
- PR #18 completed explicit merge resolution and publication without copying payloads. The merge commit is `f60c10bc31fa8109ec8d4d523d22d1314cd7b506`; Issue #8 and the V2.3 milestone are closed. Automatic fast-forward remains deferred.
- CI maintenance for the checkout-action Node.js deprecation warning is tracked separately in Issue #16.

### V2.4A - Reachability and retention foundations (complete)

- PR #19 added the bounded, deterministic, read-only reachability report across branch roots, commit ancestry, manifests, canonical payloads, and immutable segments. It merged at `f2397bc21007c00895583214b5ae2c6ddd0503ac`; Issue #9 is closed. Unreachable data remains retained; destructive collection and compaction are excluded.
- ADR 0019 records mark-and-inventory, preservation defaults, and the non-atomic consistency contract. Cross-namespace writer and reader coordination remains unresolved before any reclamation design.

### V2.4B - Online-capable storage lifecycle architecture (in review)

- PR #23 merged the first retention and coordination inventory at `7aef7bbe511247226587e3a81ee2621058ff0362`. Linux, Windows, default/no-default, and Rust 1.89 checks passed in run 51113781684.
- `docs/v2/online-storage-lifecycle.md` and ADR 0021 compare immutable physical generations, reader pins, writer publication boundaries, retention, migration, and crash recovery for an offline-first protocol that can later support online maintenance.
- The generation mapping and lifecycle protocol remain proposed. No storage format change, production reader/writer coordination, deletion, or segment rewrite is introduced. Issues #20–#22 are re-sequenced under V2.4B–D; #24–#25 cover V2.4E–F.

### CI

- Run Rust validation for code changes and pull requests while allowing documentation-only pull requests to use a lightweight scope and whitespace check.
- Scope rustfmt to the VectorForge package, validate default and no-default feature configurations on Linux and Windows, and bound job runtimes.

## 0.1.0 — 2026-12-21

- Initial experimental public release.
