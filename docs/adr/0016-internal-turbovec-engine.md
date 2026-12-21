# Internally maintained TurboVec-derived compressed search

Phase 5 rejected native immutable segmented compressed search as the
production backend. That decision does not freeze the external TurboVec git
dependency. VectorForge now keeps an internally maintained copy of TurboVec
1.1.2 from revision `c3b043b992290ff223b903046af7f6683768241c` in
`crates/turbovec`, and the default `turbovec` feature depends on that path
crate.

The copy stays a separate MIT crate so upstream SIMD, CPU-feature detection,
serialization and copyright notices remain intact. Mixing that code into the
Apache-2.0 `vectorforge` crate would blur attribution and force VectorForge
Clippy rules onto unmodified upstream kernels. A full Cargo workspace was
unnecessary: the root package can depend on the path crate without converting
the repository.

TurboVec and TurboQuant remain upstream work by Ryan Codrai. VectorForge's
contribution is the integration of compressed candidate search with
content-addressed historical storage, exact `f64` reranking, and rebuildable
derived-index persistence. Native segmentation stays in the tree as retired
research evidence. HNSW stays for history and compatibility. Production
promotion of this branch still requires review.
