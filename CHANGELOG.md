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

### V2.2 - Branches and ancestry (in progress)

- Issues #4 and #5 are closed. PR #14 added persistent named references to immutable CommitIds with store-wide OS locking, expected-old comparison, atomic replacement, and typed durability outcomes.
- Issue #6 is in progress: commit-addressed dataset access, historical exact search, and deterministic ancestry discovery.
- Future performance investigations: measure global writer-lock hold duration and repeated target-closure validation before considering any changes.

### CI

- Run Rust validation for code changes and pull requests while allowing documentation-only pull requests to use a lightweight scope and whitespace check.
- Scope rustfmt to the VectorForge package, validate default and no-default feature configurations on Linux and Windows, and bound job runtimes.

## 0.1.0 — 2026-12-21

- Initial experimental public release.
