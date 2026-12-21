# Isolated TurboVec source copy

This directory is an experimental vendored copy of TurboVec 1.1.2 from
revision `c3b043b992290ff223b903046af7f6683768241c` of
`https://github.com/RyanCodrai/turbovec`.

The source and `LICENSE` file are retained for research comparison only. The
upstream project is MIT-licensed and remains distinct from VectorForge's
Apache-2.0 code. Do not publish or redistribute this copy without preserving
the upstream copyright and license notices and completing the dependency and
legal review.

This crate intentionally preserves upstream unsafe SIMD and packing code. It
is not a production VectorForge dependency. The Phase 2 parity harness must
compare it with the pinned external crate before any modification is made.
