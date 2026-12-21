# Phase 7E SIMD safety note

This note covers only the isolated research kernels in
`benchmarks/advanced-search-phase7e`. It is not a production
unsafe-code audit. Production TurboVec kernels are unchanged.

## Dispatch

`detect_kernel` returns AVX-512 only when runtime detection reports
`avx2`, `fma`, and `avx512f`. Otherwise it returns AVX2, then scalar.
An AVX-512 request on a host without `avx512f` falls back to AVX2 or
scalar. Unsupported instructions are not executed.

`score_slots` scores only the requested slots. Each slot is checked
against `n` before a row is read. The query length must equal `dim`.

## AVX2 and AVX-512 invariants

The 4-bit and 8-bit kernels are the Phase 7D research scorers, reused
here for shortlist refinement.

- CPU: `avx2` and `fma` are detected before any AVX2 call. `avx512f`
  is detected before any AVX-512 call.
- Bounds: packed row length matches `dim` and bit width. 4-bit rows
  require `dim` even. 8-bit rows contain `dim` bytes. The codebook
  length is `1 << bits`.
- Alignment: loads use unaligned `_mm256_loadu_*` / `_mm_loadu_*`.
- Gather: each 4-bit index is `< 16`. Each 8-bit index is `< 256`.
- Accumulators: AVX2 uses `__m256` FMA. The 8-bit AVX-512 path uses
  two `__m512` sums and `_mm512_reduce_add_ps`.
- Fallback: a missing feature, or a 4-bit AVX-512 request, uses AVX2
  or the scalar reference.

## Tests

Local `PHASE7E_MODE=check` compared full-scan scores with
`score_slots` on the first 32 slots. Max abs difference was
0.00000000. The laptop has AVX2 and no AVX-512, so AVX-512 requests
fell back. A packed dimension of 7 was rejected before packing.
