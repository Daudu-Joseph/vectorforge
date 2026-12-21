# Advanced search research, Phase 7G local checkpoint

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](../benchmarks/run-50678640229/README.md).

This note records the Phase 7G portable candidate-generation
checkpoint. It is not a production change, a safety sign-off, or a
release. Default VectorForge search behaviour is unchanged.
Production 4-bit TurboVec kernels, packed storage, candidate
budgets, and staged-plane dispatch were left as they were.

Phase 7F review is
`cfff8af99be8d9a84d480f656e5d0978ab13e268`. Phase 7F implementation
remains `ce7eda85ab8a9848bf307b6f94c7e3b3478dc39f`. The Phase 7F
cloud job remains run `50254837372`. Phase 7E review remains
`2e8ea75766e503b4c0e348c5eed3b3d4b89f3b07`.

The isolated harness is `benchmarks/advanced-search-phase7g`. The
laptop is an Intel i7-10510U with AVX2 and without AVX-512. Local
runs set `TURBOVEC_4BIT_PLANES=0` and, where noted,
`RAYON_NUM_THREADS=2` to match the Phase 7F cloud runner's 2 vCPU
shape. These laptop timings are diagnostic. They are not a cloud
claim.

## 1. Root cause of the 123 ms shortlist

Phase 7F reported experimental shortlist generation at 123.263 ms
against production VectorForge at 5.511 ms. The dedicated kernel
returned `planes_shortlist_len(500) = 8,000` compressed candidates.
On an AVX2 host without AVX-512 the planes layout is inactive, so
that request became a production compressed scan with `k = 8,000`.

The production scan keeps a `k`-entry heap. Every replacement
rescans all `k` slots in `rescan_min`. At `k = 500` that cost is
small. At `k = 8,000` it dominates.

The shortlist path was not dispatched to a scalar kernel, and it
did reuse the AVX2 scan. Query rotation, mask handling, and result
materialization were not the source of the 123 ms.

Independent local measurements on 50,000 × 768 clustered vectors,
AVX2, 2 threads, planes off:

```text
production_k=1     about 4.0–4.7 ms
production_k=500   about 6.1–7.2 ms
production_k=8000  135–200 ms
shortlist_k=500    152–178 ms before the correction
```

`k = 1` is the compressed scoring cost plus a trivial selection.
Raising production `k` from 500 to 8,000 reproduced the shortlist
latency. The same shortlist on the laptop's default 8 threads was
about 8 ms, which hid the 2-thread cloud failure.

A 4,096-vector serial scan did not reproduce the regression,
because the shortlist then covered the whole index and the heap
never replaced.

## 2. Correction

The research shortlist now keeps the existing AVX2 compressed
scan and replaces the large-`k` heap with the buffered collector
already used by the planes shortlist. A collector of capacity
`2 × want` admits lanes above a rising threshold and keeps the
best half. The AVX2 nibble kernel, the AVX2 heap epilogue, and
the scalar fallback now implement that collector. Production
`try_search_with_mask` still passes `buffered = false`.

Returned candidates stay ordered by score descending, then slot
ascending. Masked scans still exclude forbidden slots. On the
50,000-vector probe the shortlist matched production
`search(k = 8,000)` in both set and order, with identical scores.

After the correction, 2-thread local medians:

```text
shortlist_k=500                 5.5–5.9 ms
compressed collector budget 500 4.2–5.8 ms
compressed collector budget 8000 5.6–7.3 ms
production heap budget 8000     189–200 ms
```

The collector cost stays near the scoring cost across budgets
500, 1,000, 2,000, 3,000, 4,000 and 8,000. The production heap
does not.

`try_compressed_topk_with_mask` is a research-only exhaustive
compressed top-`k` for those budget measurements. It does not
change production search.

## 3. Portable AVX2 sign-plane generation

On x86 the 4-bit planes layout requires AVX-512 vector-major
kernels. This laptop cannot take that layout. A 4-bit code stores
its sign in the high bit and three low bits beneath it.

A local AVX2 sign pass scored `sum_d q_d * sign_d` over unpacked
signs. It was not a translation of the AVX-512 VNNI sign kernel.
On 50,000 × 768, 4 queries, 2 threads:

```text
clustered exhaustive compressed top-8000  5.643 ms  survival 1.0000
clustered AVX2 sign top-8000              8.185 ms  survival 0.7250
near exhaustive compressed top-8000       5.555 ms  survival 1.0000
near AVX2 sign top-8000                   8.593 ms  survival 0.3000
```

The exhaustive compressed collector is faster and keeps every
measured exact top-10 neighbour inside 8,000 candidates. The
portable sign pass does neither. A later low-plane rank would add
work on top of the slower, weaker first pass. AVX2 candidate
generation should keep the exhaustive compressed scan. The scalar
sign scorer remains the reference for that experiment.

## 4. Exact refinement

The experimental AVX2 `f64` scorer from Phase 7F is unchanged.
Reported exact scores remain the sequential canonical sum.

Local 4,000-candidate refinement, 4 queries:

```text
clustered seq 5.215 ms  simd 1.579 ms  id_agree 4/4  max_abs 2.274e-12
near      seq 5.164 ms  simd 1.835 ms  id_agree 4/4  max_abs 2.274e-12
magnitudes seq 5.677 ms simd 1.844 ms  id_agree 4/4  max_abs 1.080e-12
```

Canonical sequential scores matched the reported hits. A near-tie
pair, a cancellation query, and a magnitude-extreme query kept
the same SIMD-versus-sequential order on this host. The SIMD
score still differs from the sequential sum by about `1e-12`, so
it is not a substitute for the canonical score. A conservative
SIMD shortlist followed by sequential verification remains
available; it is not required for the measured top-10 ids here.

## 5. Historical near recall

Phase 7F reported independent near recall 0.7050 and historical
near production recall 0.2370. Those two numbers are not the same
workload. The historical fixture publishes `v1` after
`changed_rows(..., 5%)`, which adds `0.25` to coordinate 0 of
every twentieth row. The near fixture's within-cluster noise is
0.002, so that mutation is large relative to neighbour spacing.

Local near 50,000, 20 queries, budget 500:

```text
unmodified independent     0.7450
v1 independent             0.2050
v1 shared historical       0.2050
v1 compressed survival 500 0.2050
shared masked survival 500 0.2050
```

Independent `v1` and shared historical `v1` match. Membership,
shared slot layout, and duplicate expansion are not the cause of
the drop from 0.7450 to 0.2050. The historical mutation plus the
production candidate budget of 500 is. Raising the budget to
4,000 restored recall 1.0000 on this sample, for independent and
shared search alike. Canonical integrity checks, batched payload
reads, and duplicate expansion were left unchanged.

Clustered historical and independent budget-500 recall both
measured 0.9000 on a 4-query local sample.

## 6. Local checks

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
test result: ok. 176 passed; 0 failed
TURBOVEC_TEST_EXIT=0
```

Harness check:

```text
shortlist_deterministic_order=true
shortlist_mask_excludes_slot0=true
compressed_topk_matches_search=true
canonical_dot seq_public_abs=0.000e0 simd_seq_abs=2.274e-13
check complete
```

## 7. Collector complexity

Let `n` be the number of allowed vectors, `k` the requested
candidate count, `d` the dimension, and `r` the number of
parallel scan ranges.

Both collectors first score every allowed compressed row. That
scan is `O(n d)` and is the same AVX2 or scalar kernel in both
paths.

The production collector keeps a `k`-entry heap. While the heap
is filling, admission is `O(1)`. After it is full, every
replacement calls `rescan_min`, which inspects all `k` slots.
If `R` replacements occur after the heap is full, that collector
costs `O(R k)` besides the scan. In the worst case `R` is
`Θ(n)`, so the collector is `O(n k)`. Each parallel range keeps
its own heap, so the scan also materializes `r k` candidates
and the merge sorts that list. Memory is `O(r k)` score and
index slots.

The buffered collector keeps capacity `2k`. A lane at or below
the current threshold is rejected in `O(1)`. When the buffer
fills, `compact_half` keeps the best `k` with
`select_nth_unstable`, which is `O(k)` expected work, then
raises the threshold to the worst kept score. Compaction can
occur at most `⌈n / k⌉` times per range, so the collector work
is `O(n)` expected besides the scan, plus a final `O(k log k)`
sort. Memory is `O(r · 2k)` slots. The returned set is the same
top-`k` the heap would keep, ordered by score descending and
slot ascending.

The buffered collector therefore removes the `O(k)` replacement
scan that made production `k = 8,000` expensive. It uses twice
the collector slots. Whether that extra memory is worth using
at small `k` is a measurement question for the cloud matrix.

## 8. Cloud validation harness

The Phase 7G implementation remains
`5c6808445c1053e1ed43d8d22df7f794d66aecfa`. Production search
still passes `buffered = false`.

The isolated harness now compares the production heap with the
buffered collector at budgets 10, 50, 100, 200, 500, 1,000,
2,000, 4,000 and 8,000. It also measures Method D with the
corrected shortlist, sequential canonical refinement,
experimental SIMD refinement, sign-plane selection where the
host supports it, exhaustive compressed generation, and
faithful 4-bit selection. Reported exact scores stay sequential
`f64`. SIMD scores are compared with those canonical scores and
are not substituted for them. A conservative SIMD shortlist
followed by sequential verification is included.

Matched engines are exact `f64`, Phase 6 internal TurboVec,
pinned upstream TurboVec, and the Phase 7G Method D paths.
Historical search covers independent and shared indexes at
budgets 500 and 4,000, with prepared and storage-backed
refinement kept separate. Storage-backed reads still use
`read_direct_payloads`.

The focused workflow is `.github/workflows/phase7g-cloud.yml`.
It uses a 120-minute timeout, a 100-minute internal cutoff, and
uploads partial artifacts. It records CPU flags and thread
count. GitHub did not register the dispatch-only workflow on
this branch, so a skip-gated push trigger was added to register
it. The registration push was skipped.

Local smoke on this laptop used 1,024 × 768 vectors, 4 queries,
AVX2, 2 threads, planes off, and a debug build. Heap and
buffered collectors matched in set, order and scores, including
duplicate-heavy rows and a membership mask. Those timings are
not a cloud claim.

```text
cargo fmt -p vectorforge -- --check
FMT_EXIT=0
cargo clippy --all-targets --target-dir target --jobs 4 -- -D warnings
CLIPPY_EXIT=0
cargo test --target-dir target --jobs 4
TEST_EXIT=0
cargo build --target-dir target --jobs 4
BUILD_EXIT=0
```

Harness check:

```text
collector_parity_k1 set=true order=true scores=true ordered=true
collector_parity_k10 set=true order=true scores=true ordered=true
collector_parity_k64 set=true order=true scores=true ordered=true
collector_parity_k512 set=true order=true scores=true ordered=true
collector_mask_parity=true excludes_slot0=true
collector_duplicate_parity=true order=true
canonical_dot seq_public_abs=0.000e0 simd_seq_abs=2.274e-13
check complete
```

## 9. Cloud job

The maintainer confirmed that sufficient included GitHub Actions
allowance remains and that additional paid spending is blocked.
Billing settings and token permissions were not changed.

The single authorized benchmark is workflow_dispatch run
[50327502168](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50327502168)
on commit `944f4eaa4822e94039447bf7101125463f752689`. The earlier
registration push `50327418949` was skipped. No second job was
dispatched.

Job wall time was 1 min 22 s, from 15:31:56Z to 15:33:18Z. The
runner was an Intel Xeon 6975P-C with 2 vCPU, 1 core / 2 threads,
7,962,872 kB RAM, AVX-512F/BW/VL/VBMI/VNNI. The harness reported
`kernel=Avx512`, `avx512f=true`, `threads=2`, planes env unset.
This host meets the 4-bit planes dispatch conditions. The job was
not retried to obtain a different processor.

Artifacts are under
`[local path redacted]`. Source SHA-256
values match the git blobs of the job commit. The log ends in the
panic below, not `complete`.

```text
cpu kernel=Avx512 avx2=true avx512f=true avx2_f64=true planes_env=unset threads=2
```

Check, the 4,096 collector comparison, and the 4,096 Method D
smoke completed. Those 4,096 rows are below `PLANES_MIN_VECTORS`
(32,768), so they used the classic blocked layout. Heap and
buffered collectors matched in set, order and scores at every
printed budget. On that smoke the buffered collector was already
faster from budget 100 upward. Those 4,096 numbers are not a
50,000-vector claim.

The 50,000-vector clustered collector step then panicked:

```text
thread '<unnamed>' panicked at crates/turbovec/src/search.rs:6701:35:
range start index 4816896 out of range for slice of length 4801536
```

At 50,000 × 768 on this AVX-512 host, `prepare` builds the planes
cache. For 4-bit, `n_byte_groups = 384` and `planes_geom` gives
`nsg = 96`. The sign region is `1,563` blocks × `96 × 32` =
4,801,536 bytes. The classic nibble block is `384 × 32` = 12,288
bytes. Index `392 × 12,288` = 4,816,896, which is past the sign
region. The parallel scan therefore walked planes sign bytes with
the classic block stride.

`try_compressed_topk_with_mask` forces planes off and still
passes `blocked.data`. On a planes cache that buffer is the sign
region, not the classic 4-bit layout. Production
`try_search_with_mask` still uses the planes path and was not the
panicking call. The laptop has no AVX-512, so local checks never
built that cache. The 50,000-vector matrix, historical search,
selective search, and isolated memory measurements did not run.

This is a research-API layout bug. It is not evidence for or
against replacing the production collector. Production defaults
remain unchanged.

## 10. Recommendation

Do not change production defaults. Do not treat the 4,096 smoke
as a 50,000-vector result. Do not dispatch another cloud job
from this failed run. The next engineering task is to make the
research compressed top-k scan classic 4-bit codes when the
cache is in the planes layout, then wait for authorization
before any further cloud measurement.
