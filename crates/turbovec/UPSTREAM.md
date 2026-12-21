# Internally maintained TurboVec

This crate is VectorForge's internally maintained copy of TurboVec 1.1.2 from
revision `c3b043b992290ff223b903046af7f6683768241c` of
`https://github.com/RyanCodrai/turbovec`.

TurboVec 1.1.2 is the upstream software implementation maintained by Ryan
Codrai. The TurboQuant algorithm is described in the academic work by Amir
Zandieh, Hooman Daliri, Matan Hadian, and Vahab Mirrokni; its attribution and
reference are recorded in `docs/research/advanced-search-phase7a.md`. The
VectorForge contribution is the integration of compressed candidate search
with content-addressed historical storage, exact `f64` reranking, and
rebuildable derived-index persistence.

The copied `src/`, `tests/`, `LICENSE`, and dependency pins match that
revision. The crate keeps the upstream MIT license and copyright notice.
VectorForge itself remains Apache-2.0.

The research copy in `benchmarks/native-compressed-vendored` is preserved
separately as Phase 2–5 evidence. This crate is the production-candidate
internal engine. It is not a public crates.io release.
