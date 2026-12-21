# Phase 7C SIMD safety note

This note covers only the isolated research kernels in
`benchmarks/advanced-search-phase7c/src/simd.rs`. It is not a production
unsafe-code audit.

## Dispatch

`detect_kernel` returns AVX2 only when runtime detection reports both
`avx2` and `fma`. Otherwise the scalar packed scorer runs.

## Invariants

- Bounds: query length equals `dim`; packed row length equals
  `ceil(dim * bits / 8)`; codebook length equals `1 << bits`; `dim` is a
  multiple of 2 for 4-bit rows and a multiple of 8 for 5-bit and 8-bit
  rows.
- Alignment: AVX2 loads are unaligned.
- Initialization: each output score is written after the row scan.
- Aliasing: query, packed codes, codebook, and output buffers do not
  overlap.
- Pointer validity and lifetimes: pointers are used only during the
  scoring call.
- Integer overflow: 4-bit and 5-bit unpacking uses masked shifts in a
  `u64`.
- Thread safety: the kernels read immutable inputs and write a disjoint
  score slot.

## Tests run locally

- Scalar packed scores matched `tv4f32` and the Phase 7B scalar indexes.
- AVX2 scores matched the scalar packed scores within 0.001 on 4,096 ×
  768 clustered vectors.
- Unsupported widths panic in the research harness rather than scoring
  silently.

Passing these checks does not prove the kernels sound on every CPU or
input. Production promotion still needs the outstanding unsafe-code
audit, malformed-input tests, and a matched cloud run.
