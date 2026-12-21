# Changelog

Notable changes are recorded here for each release and development milestone.

## Unreleased

### Added

- Root-package MSRV metadata and CI validation for Rust 1.89.
- ADR 0018 records the proposed V2.2 OS-backed writer lock and branch-reference publication contract for maintainer review.

## Development milestones

### V2.1 - Immutable commit records (2026-12-21)

- Added typed `ManifestId` and `CommitId`, VFCM v1 canonical encoding, checksummed immutable commit persistence, ancestry validation, and explicit V1-root compatibility.
- Added independent golden vectors for manifest identity, parent relationships and order, metadata presence, timestamp boundaries, and record encoding.
- Validated default and no-default feature builds, Clippy, formatting, unit, integration, and documentation tests on Linux and Windows in [PR #12](https://github.com/Daudu-Joseph/vectorforge/pull/12).

### V2.2 - Branches and ancestry (planned)

- Issue #4 evaluates cross-process writer locking and platform durability before mutable references are implemented.
- Issues #5 and #6 cover compare-and-swap branch references, detached commit access, historical search, and ancestry queries after the locking decision is reviewed.

### CI

- Run Rust validation for code changes and pull requests while allowing documentation-only pull requests to use a lightweight scope and whitespace check.
- Scope rustfmt to the VectorForge package, validate default and no-default feature configurations on Linux and Windows, and bound job runtimes.

## 0.1.0 — 2026-12-21

- Initial experimental public release.
