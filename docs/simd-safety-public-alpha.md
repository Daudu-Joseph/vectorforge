# Public-alpha unsafe-code review

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](benchmarks/run-50678640229/README.md).

This note records the inherited TurboVec SIMD safety contracts after the
public-alpha hardening pass. Passing tests do not establish memory
safety. Miri cannot validate SIMD instructions.

`vectorforge` adds no `unsafe` code. The reviewed crate is
`crates/turbovec`, MIT, TurboVec 1.1.2 revision
`c3b043b992290ff223b903046af7f6683768241c`.

## Finding classification

| Finding | Class | Resolution |
| --- | --- | --- |
| LUT, scale, mask and buffer geometry | Confirmed missing boundary checks | `search_with_mode` now asserts bit width, dimension, `n_blocks`, scale coverage, query length, mask words, blocked-buffer length, TQ+ lengths and LUT lengths before kernels run. Late-built LUTs are checked again |
| `exact4_sum` AVX-512 VNNI without local detection | Confirmed defect | Every x86_64 call detects `avx512f`, `avx512bw` and `avx512vnni`. A missing feature uses `exact4_sum_scalar` |
| `exact4_sum` VNNI unsigned bias omitted in tests | Confirmed defect | `Exact4::new` reconstructs `zero = -128 * Σ w` from kernel weights. Uncorrected `vpdpbusd` sums were 8320 vs 128 and 25086 vs 510 |
| Safety-critical `debug_assert` bounds | Confirmed defect | Pack unit multiples, VNNI batch widths, split-LUT lengths, planes mask lengths, NEON table-sum bounds, `RANK_BATCH`, TQ+ lengths and LUT quantisation range are release asserts at function entry |
| Rotation permutation indices | Valid invariant, now enforced | `fisher_yates` already emits `0..dim`. `Rotation::new` now asserts every index is in range. `block_size` asserts the constructor dimension contract |
| Partial `BLOCK` handling | Confirmed silent remainder | Native transform, interleave, deinterleave and vector-major unit transforms reject a non-multiple length |
| Warning-hook function-pointer conversion | Valid 64-bit invariant | Compile-time size equality is asserted. The transmute remains, with the setter-only contract documented |
| Scalar and NEON fallbacks | Existing contracts, incomplete architecture coverage | x86 scalar fallback remains feature-gated and tested. aarch64 NEON is prepared for cloud validation and is not claimed from this laptop |

## CPU requirements

The crate refuses to compile unless `target_pointer_width = "64"`.

x86_64 production dispatch:

- AVX2 scoring requires runtime `avx2` and `fma`.
- Classic AVX-512BW scoring requires `avx512f`, `avx512bw`, `avx2` and `fma`.
- Vector-major VNNI scoring requires `avx512f`, `avx512bw`, `avx512vnni`,
  `avx512vl`, `avx2` and `fma`. Layout selection also requires `avx512vbmi`.
- Permute-dot scoring uses the same vector-major feature set. GFNI is optional.
- Planes low-dot AVX-512 requires `avx512f`, `avx512bw` and `avx512vpopcntdq`.
- `exact4_sum` detects AVX-512 VNNI locally and otherwise uses the scalar kernel.
- Encode uses AVX2 when present, otherwise AVX for norms, otherwise scalar.
- Pack interleave uses AVX2, else SSSE3, else scalar. Deinterleave uses SSSE3,
  else scalar.
- CRC-32C uses SSE4.2 when present.
- Missing scoring features take the scalar heap path.

aarch64 uses baseline NEON. Dotprod is detected before vector-major layout.
I8MM is optional. CRC uses the `crc` feature when present.

## Boundary contracts

Public `TurboQuantIndex::search_masked` rejects a malformed query, a
wrong-length mask and a cache that fails `validate_layout`.

`search_with_mode` is the crate-internal boundary in front of the SIMD
kernels. It asserts:

- `bits` is 2, 3 or 4
- `dim` is a positive multiple of 8
- `n_blocks == n_vectors.div_ceil(BLOCK)`
- `vec_scales.len() >= n_vectors`
- `queries.len() >= nq * dim`
- a present mask has at least `n_vectors.div_ceil(64)` words
- classic or planes buffer lengths match the claimed layout
- each built query LUT has length `n_byte_groups * 32`
- TQ+ shift and scale are both empty or both length `dim`
- a planes cache is used only with bit width 2 or 4

Hot SIMD loops still use unaligned loads and, in a few rescoring paths,
`get_unchecked` after those slices have been taken. Those inner accesses
are not rechecked on every lane.

## Unsafe contracts

| Site | Safety contract |
| --- | --- |
| AVX2 / AVX-512BW / VNNI / permute-dot scoring kernels | Caller detected the declared features. `blocked_codes` covers `n_blocks` blocks. LUTs and scales cover the scored queries and vectors. Mask words cover `n_vectors` when a mask is present |
| AVX2 / AVX-512 heap epilogues | Full 32-lane blocks may SIMD-load `vec_scales`. A tail uses scalar loads. `base_vec + live lanes <= n_vectors` |
| NEON block kernels | NEON is baseline. `lut.pd` is present only for the vector-major layout selected at pack time. Slices are range-relative and consistent |
| `AlignedBytes` | Copy length is `<=` allocated 64-byte units. The returned slice uses the recorded initialized length |
| `build_low_masks_avx512` / `low_dot_*` | Features detected or NEON baseline. Masks are padded to whole `LOW_CHUNK` groups. `low_dot` asserts that padding before the kernel |
| `legacy_score` unchecked reads | Sign block, low row and LUT slices match `nsg`. Unchecked indices stay inside those slices |
| `exact4_sum_avx512` | Local VNNI detection succeeded. `v < n_vectors`. Sign and low regions match `nsg`. Weights are padded to a multiple of 64 |
| `exact4_sum_neon` | NEON baseline. Same region bounds as the scalar kernel |
| `quantise_tables` | Each value is clamped to `0.0..=max_lut <= 255.0` and is not NaN |
| Pack interleave / deinterleave | Feature detected. Buffer length is a multiple of `BLOCK`. Deinterleave output is at least as long as the input. Streaming stores require 16-byte output alignment |
| Vector-major pack transforms | Buffer length is a multiple of `VM_UNIT` or `VM8_UNIT`. A remainder is rejected rather than dropped |
| NEON `table_sums_neon` | NEON baseline. Table length covers `nsg * 32`. Row batch is at most `RANK_BATCH` |
| Rotation gather | Lengths match. Every permutation index is `< dim`. `dim <= MAX_DIM` so gather indices cannot sign-extend. Features detected. Walsh-Hadamard block size is established by `Rotation::new` |
| Walsh-Hadamard SIMD | Feature detected. Block length is a power of two and at least 8. The slice covers `block` floats |
| Encode validation, norm, quantize | Feature detected or NEON baseline. `dim % 8 == 0`. Loads stay inside the row |
| Encode `set_len` | Every spare slot in the extended range was written |
| CRC-32C hardware | SSE4.2 or aarch64 `crc` detected. The function reads only the provided slices |
| Prefetch | Hint only. A prefetch does not architecturally read memory |
| Warning-hook transmute | 64-bit pointers. `HOOK` is written only by `set_warning_hook` with null or a `WarningHook` |

## Validation coverage and limits

Run [50558249380](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50558249380)
passed the instrumented AddressSanitizer safety tests and exact4/VNNI
regressions, Miri scalar contracts, ARM64 NEON and policy checks, plus
integrated Linux and Windows checks. The all-features library job in that
same workflow still had two failures; see [`VALIDATION.md`](VALIDATION.md)
for job-level results. Miri validates only the scalar contracts and cannot
execute SIMD instructions.

Run [50676900267](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50676900267)
passed the native planes reconstruction test on its Intel Xeon Platinum
8573C runner, along with the 229-test library suite and five doctests. This
is the direct native-layout reconstruction observation. It is not a broad
cross-CPU test and does not establish that each supported SIMD kernel ran.

The final benchmark run 50678640229 used an AMD EPYC 7763 runner but recorded
only CPU feature classification, not actual runtime-kernel entry. Neither
that field nor a successful test suite should be described as proof of
cross-vendor consistency. The historical k=7149 test failure has a plausible
test-global synchronization explanation, but its historical cause is not
confirmed.

Passing tests do not establish memory safety. The upstream-derived TurboVec
unsafe surface remains separate from the safe VectorForge crate and should
remain visible in release review.
