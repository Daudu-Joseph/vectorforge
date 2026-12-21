# Advanced search research, Phase 7G-R local correction

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](../benchmarks/run-50678640229/README.md).

This note records the Phase 7G-R cache-layout correction. It is
not a production change, a safety sign-off, or a release. Default
VectorForge search behaviour is unchanged. No cloud job was
dispatched.

The failed Phase 7G cloud run remains
[50327502168](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50327502168)
on commit `944f4eaa4822e94039447bf7101125463f752689`. The failed-run
review is `54d786463bbb02406f7a6b5e87dc53840f2e18fc`. Downloaded
artifacts remain under `[local path redacted]`.

The laptop is an Intel i7-10510U with AVX2 and without AVX-512.
These laptop timings are diagnostic. They are not a cloud claim.

## 1. Root cause

A prepared 4-bit cache has two layouts. The classic layout stores
nibble codes in blocks of `n_byte_groups * 32` bytes. The planes
layout stores a sign region of `(dim / 8) * 32` bytes per block
and a separate low region. Production search reads whichever
layout `prepare` built.

`try_compressed_topk_with_mask` forces the planes path off and
then scanned `&blocked.data` with the classic stride. On an
AVX-512 host at 50,000 × 768, `prepare` builds the planes cache,
so `blocked.data` is the sign region. At that shape the sign
region is 4,801,536 bytes and the classic block is 12,288 bytes.
The parallel scan asked for index `392 * 12,288 = 4,816,896` and
panicked.

The canonical packed rows are layout-independent. The classic
scanner cannot read those packed rows directly. It needs the
native classic blocked layout from `pack::repack`. Planes search
was left enabled. AVX-512 was left enabled.

## 2. Correction

`search_masked` now validates the prepared cache against the
layout it claims: block count, classic length, or planes sign
and low lengths. A mismatch returns
`SearchError::CacheLayoutMismatch`.

When research compressed top-k meets a planes cache, the index
rebuilds classic blocked codes from the packed rows and scans
that buffer. Production `try_search_with_mask` still passes the
planes cache to the planes path and does not read the derived
classic cache.

The derived cache is lazy. It is empty until the first research
compressed top-k against a planes cache. Add, remove, calibrate
and lazy append drop it. Canonical storage is unchanged.

`search_with_mode` also checks that a classic scanner received a
classic-length buffer and that a planes scanner received a
sign-length buffer and a matching low region. `scan_with_luts`
checks `blocked_codes.len() == n_blocks * block_bytes` before
slicing.

## 3. Derived cache cost

At 50,000 × 768 4-bit the derived classic cache is 19,206,144
bytes. A release measurement on this laptop, with a forced
planes cache and the packed rows kept, took 90.334 ms for the
first compressed top-k that built that cache. That time includes
reconstruction and the scan. Later queries reuse the cache. The
1,024-row rebuild was 393,216 bytes and 4.232 ms.

On this laptop `prepare` never builds a planes cache, so the
derived cache stays empty unless a test installs one.

## 4. Regression tests

Hardware-independent tests live in `crates/turbovec/src/layout_tests.rs`.
They construct classic and planes buffers without executing
AVX-512 instructions. Production search is not called on a forced
planes cache on this host.

Covered:

- classic and planes lengths at 32,767, 32,768, 32,769 and 50,000
- packed-row reconstruction of the classic blocked layout
- forced planes caches at those threshold counts, dim 64
- the exact 50,000 × 768 shape, budgets 10 through 8,000
- partial final blocks
- membership masks
- duplicate scores and deterministic ties
- truncated classic, planes-sign and planes-low lengths
- scalar fallback against the host SIMD path

On this host, `planes_to_seq` addresses the sign region with the
x86 vector-major slot map, while `planes_repack` writes the
classic native order. The forced-planes tests therefore keep the
canonical packed rows. Rebuilding packed rows from a native
planes cache, native planes search, and AVX-512 classic loads
remain AVX-512 requirements.

## 5. Collector parity and local AVX2 profile

The buffered collector still matches the production heap in
candidate set, order and scores. Local 50,000 × 768 clustered
profile, AVX2, 2 threads, planes env unset, 8 queries:

```text
collector fixture=clustered budget=10 heap_p50_ms=4.321 buffered_p50_ms=4.147 set_match=8/8 order_match=8/8 score_match=8/8
collector fixture=clustered budget=50 heap_p50_ms=4.298 buffered_p50_ms=4.306 set_match=8/8 order_match=8/8 score_match=8/8
collector fixture=clustered budget=100 heap_p50_ms=4.730 buffered_p50_ms=4.735 set_match=8/8 order_match=8/8 score_match=8/8
collector fixture=clustered budget=200 heap_p50_ms=4.971 buffered_p50_ms=4.641 set_match=8/8 order_match=8/8 score_match=8/8
collector fixture=clustered budget=500 heap_p50_ms=7.346 buffered_p50_ms=4.816 set_match=8/8 order_match=8/8 score_match=8/8
collector fixture=clustered budget=1000 heap_p50_ms=12.266 buffered_p50_ms=4.337 set_match=8/8 order_match=8/8 score_match=8/8
collector fixture=clustered budget=2000 heap_p50_ms=29.091 buffered_p50_ms=5.046 set_match=8/8 order_match=8/8 score_match=8/8
collector fixture=clustered budget=4000 heap_p50_ms=74.609 buffered_p50_ms=5.325 set_match=8/8 order_match=8/8 score_match=8/8
collector fixture=clustered budget=8000 heap_p50_ms=152.107 buffered_p50_ms=5.763 set_match=8/8 order_match=8/8 score_match=8/8
collector_mask fixture=clustered set=true order=true
```

The large-candidate regression did not return. Production search
still uses the heap collector.

## 6. Unsafe-code audit

This is a focused audit of the paths that read the prepared
cache. It is not a complete engine safety claim.

Classic AVX2 scoring takes
`codes_base.add((b * n_byte_groups + g) * BLOCK)` and loads 32
bytes with `_mm256_loadu_si256`. Classic AVX-512 scoring uses
`block_bytes = n_byte_groups * BLOCK` and loads 64 bytes at
`block_base + q4 * 128 + h * 64`. The single-query parallel path
slices
`blocked_codes[block_start * block_bytes .. (block_start + range_blocks) * block_bytes]`.
That slice is the panic site of the failed cloud run. The scalar
fallback reads classic codes through `pack::read_code` with the
classic `n_byte_groups` stride.

Planes 4-bit rescoring takes
`sign.as_ptr().add((v / BLOCK) * nsg * BLOCK)` and
`low.as_ptr().add(v * 3 * nsg)`. Those offsets are valid only
when the sign and low regions have the planes lengths.

The loads use unaligned SIMD reads, so alignment is not the
failure mode. The invariants are: the buffer length matches the
scanner's block stride; `n_blocks` covers `n_vectors`; the CPU
feature required by the kernel is present; and a planes cache is
passed only to a planes scanner. Prefetch checks the buffer
length. The scoring loads themselves do not.

The same representation mismatch could cause an out-of-bounds
read in any classic kernel that received a planes sign buffer
with a classic stride. The failed call was research compressed
top-k. Production search on that cloud host used the planes path
and did not take that slice.

## 7. Cloud preflight

`run_cloud.sh` runs `PHASE7G_MODE=preflight` after `check` and
before the 4,096-vector matrix. Preflight covers 32,768 × 768
and 50,000 × 768. For each shape it builds a classic-layout
reference in a child process with `TURBOVEC_4BIT_PLANES=0`,
then checks packed-row reconstruction after the packed rows
have been dropped, classic compressed top-k at budgets 10 and
8,000, production search, and cache invalidation after add,
remove, calibrate and lazy append. Cold first-query latency,
warm latency, derived-cache bytes, packed-row bytes and RSS
are printed separately.

On an AVX-512 host the parent process must build the planes
cache and exercise native planes search. The cloud script
requires those planes markers. A failure stops the matrix.
The workflow still records CPU flags, keeps the 120-minute
timeout and 100-minute cutoff, and uploads partial artifacts.

Local preflight on this laptop reported `layout=classic` and
matched the classic reference. Native planes preflight remains
an AVX-512 requirement.

## 8. Checks

```text
cargo fmt -p vectorforge -- --check
FMT_EXIT=0
cargo clippy --all-targets --target-dir target --jobs 4 -- -D warnings
CLIPPY_EXIT=0
cargo test --target-dir target --jobs 4
TEST_EXIT=0
cargo build --target-dir target --jobs 4
BUILD_EXIT=0
cargo test --manifest-path crates/turbovec/Cargo.toml --features research-shortlist --target-dir target --jobs 4 --lib
test result: ok. 188 passed; 0 failed
TURBOVEC_TEST_EXIT=0
```

## 9. Recommendation

Do not change production defaults. The local correction was
accepted. The next step is the single authorized Phase 7G-R
cloud validation job, which must pass the planes preflight
before the full matrix.
