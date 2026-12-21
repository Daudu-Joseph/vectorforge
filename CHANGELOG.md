# Changelog

Notable changes are recorded here for each release and development milestone.

## Unreleased

### Added

- Public V2 Phase 0 architecture, compatibility decisions, persistence constraints, and proposed implementation plan.
- A proposed GitHub milestone and issue structure for review.
- VFCM v1 commit identity, canonical encoding, validation, and persistence specification for V2.1.
- ADR 0017 recording the immutable commit identity and persistence decision.
- Add typed ManifestId and CommitId APIs, immutable commit persistence, ancestry checks, and explicit history-closure validation.
- Add independent canonical record and identity golden vectors for manifest, parent, metadata, timestamp, and parent-order variations.

### CI

- Run Rust validation for code changes and pull requests while allowing documentation-only pull requests to use a lightweight scope and whitespace check.
- Scope rustfmt to the VectorForge package, validate default and no-default feature configurations on Linux and Windows, and bound job runtimes.

## 0.1.0 — 2026-12-21

- Initial experimental public release.
