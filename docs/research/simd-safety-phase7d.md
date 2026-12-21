# Phase 7D SIMD safety note

This note covers only the isolated research kernels in
`benchmarks/advanced-search-phase7d`. It is not a production
unsafe-code audit.

## Dispatch

`detect_kernel` returns AVX-512 only when runtime detection reports
`avx2`, `fma`, and `avx512f`. Otherwise it returns AVX2, then scalar.
An AVX-512 request on a host without `avx512f` falls back to AVX2 or
scalar. Unsupported instructions are not executed.

## AVX-512 8-bit invariants

- CPU: `avx512f` is detected before `score_all_avx512` or
  `dot_8bit_avx512`.
- Bounds: 8-bit rows contain `dim` bytes; the 512-bit path consumes
  16-byte chunks and finishes any remainder with the scalar reference;
  the codebook has 256 `f32` entries.
- Alignment: loads are unaligned.
- Widening: 16 code bytes are zero-extended to 16 `i32` indices.
- Gather: each index is `< 256` because it came from a `u8`.
- Accumulators: two independent `__m512` sums reduce dependency
  chains; the horizontal sum is `_mm512_reduce_add_ps`.
- Overflow: accumulation is `f32` FMA, matching the scalar reference
  within ordinary rounding.
- Fallback: 4-bit and 5-bit AVX-512 requests use the AVX2 kernels.

## 4-bit int16 invariants

- Query and codebook values are quantized to `i16` with scale
  `max_abs / 32767`.
- Each product is at most `32767 * 32767 = 1_073_676_289`.
- For dimension `d`, `|dot| <= d * 1_073_676_289`. At `d = 768` the
  bound is `824_583_389_952`, which fits in `i64` and exceeds `i32`.
- SIMD products are widened to `i64` before the row sum.
- AVX2 loads 4 packed bytes and widens the eight nibbles to `i32`
  indices. AVX-512 loads 8 packed bytes and widens sixteen nibbles.
- Each nibble index is `< 16` because it came from a 4-bit field.
- AVX2 processes 8 coordinates per step; AVX-512 processes 16.
  Remainders use the scalar int16 reference.
- Packed storage remains the existing 4-bit rows plus `i16` centroids.

## Tests

Local `PHASE7D_MODE=check` covers accumulator bounds, AVX2 versus
scalar parity, AVX-512 request fallback on the laptop, and malformed
packed-dimension panics. Cloud run `50245375573` executed the
AVX-512 kernels on an AMD EPYC 9V45 runner. 8-bit AVX-512 versus
scalar max abs was 0.00085449. 4-bit int16 AVX-512 versus scalar
max abs was 0.00000000.
