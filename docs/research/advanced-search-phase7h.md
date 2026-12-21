# Advanced search research, Phase 7H local review

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](../benchmarks/run-50678640229/README.md).

This note records the Phase 7H performance-consolidation review.
It is not a production change, a safety sign-off, or a release.
Default VectorForge search behaviour is unchanged. No cloud job
was dispatched.

The accepted Phase 7G-R cloud run remains
[50388576953](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50388576953)
on commit `a27dd01ed8ee5b1f4fef904ad9a95646521f64aa`. The cloud
review is `d28f8c94285c66d429d927d2f6eb0bec28c8a6ec`. Failed run
[50327502168](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50327502168),
commit `944f4eaa4822e94039447bf7101125463f752689`, and review
`54d786463bbb02406f7a6b5e87dc53840f2e18fc` are unchanged.
Artifacts remain under
`[local path redacted]`.

The laptop is an Intel i7-10510U with AVX2 and without AVX-512.
Laptop timings below are diagnostic. They are not a cloud claim.

## 1. Accepted AVX2 measurements

The maintainer accepted the Phase 7G-R classic AVX2 matrix as
research evidence despite the workflow's failed status. Those
numbers are from one AMD EPYC 7763 runner, 2 threads, AVX2,
classic 4-bit layout, 50,000 × 768 synthetic vectors, 100
queries. They are not planes-layout results and they are not a
claim about other hardware or real embeddings.

Matched clustered measurements:

```text
collector heap budget=8000 p50=120.232 ms
collector buffered budget=8000 p50=3.393 ms
upstream_tv4 budget=500 recall=0.9060 p50=4.877 ms
phase7g_d_sign size=3000 recall=1.0000 p50=6.295 ms
phase7g_d_sign_simd_verify size=4000 printed_recall=1.0000 p50=5.074 ms
# printed_recall was copied from sequential Method D size 4000
exact_f64 recall=1.0000 p50=78.638 ms
near faithful4 size=2000 recall=0.9940 p50=9.233 ms
```

The 5.074 ms SIMD-verify row used a rank margin, not a proven
exclusion bound. Its printed recall was copied from sequential
Method D size 4,000 rather than measured from the verified hits.
Treat that latency as historical evidence of the old heuristic.
The strongest validated clustered result is canonical Method D
at 100% recall and 6.295 ms.

On the same clustered run, Method D sign size 2,000 reached
recall 0.9900 at 5.401 ms. Size 3,000 is the first printed
clustered canonical path at 100% recall. Near-duplicate sign
selection needed size 3,000 for recall 1.0000 at 6.376 ms.

Primary target status on these synthetic AVX2 workloads: at
least 99% recall below 10 ms was demonstrated for clustered
Method D and for near faithful 4-bit size 2,000. The 5 ms
stretch was not met by the canonical clustered paths.

## 2. Cloud methodology correction

The Phase 7G-R script required `layout=planes` even when the
runner had no AVX-512. That made a successful AVX2 matrix fail.

`run_cloud.sh` now separates the two results:

- Hardware-independent markers must be present for the job to
  succeed.
- AVX-512 checks are recorded as `passed`, `failed`, or
  `not_executed`.
- An AVX2 runner reports `arch_avx512=not_executed` and can
  still finish the matched matrix.
- `PHASE7G_REQUIRE_AVX512=1` stops after `check` and before
  preflight or the matrix when `avx512f` is absent.

The default workflow sets `PHASE7G_REQUIRE_AVX512=0`. Do not
dispatch jobs to hunt for a processor. A later AVX-512 job needs
separate authorization.

## 3. Buffered collector review

Production `try_search_with_mask` still uses the `k`-entry heap.
Research compressed top-k uses the buffered collector when
`2 * want < n_allowed`.

Let `n` be the allowed vector count and `k` the candidate
budget. Both collectors score every allowed row. The heap then
rescans `k` slots on each replacement, so collector work can
reach `O(n k)`. The buffered collector keeps capacity `2k`,
rejects a lane in `O(1)` against a rising threshold, and
compacts with `select_nth_unstable` at most `⌈n / k⌉` times.
Expected collector work is `O(n)` besides the scan. Memory is
twice the heap slots: 12 bytes per heap slot, 24 bytes per
buffered slot at the printed accounting.

On the accepted 50,000 clustered AVX2 run:

```text
budget=10   heap 2.293 ms  buffered 2.367 ms
budget=50   heap 2.354 ms  buffered 2.414 ms
budget=200  heap 2.612 ms  buffered 2.428 ms
budget=500  heap 3.926 ms  buffered 2.517 ms
budget=8000 heap 120.232 ms buffered 3.393 ms
```

Set, order and score parity held at every printed budget,
including the duplicates fixture and a membership mask. Isolated
RSS at budget 8,000 was 626,724 kB heap and 626,820 kB buffered.

Tie rule: both collectors admit only `score > hmin`. Equal
scores at the current threshold are not inserted. After a
buffered compact, the kept half is ordered by score descending
and index ascending, so the lowest index of a tied cohort is
preferred among the compacted set. Later equal scores with a
smaller index can still be rejected. The heap uses the same
strict `>` test. Duplicate-fixture parity shows the two
collectors agreed with each other on that run. It does not prove
that either collector matches an exact score-then-id oracle for
every tie pattern.

NaN scores fail `score > hmin` and the SIMD `_CMP_GT_OQ` test,
so they are not admitted. `compact_half` allocates a temporary
`Vec` on every compaction. Parallel ranges keep independent
collectors; the merge is single-threaded per query. Scalar,
AVX2 and AVX-512 admit paths exist. A missing SIMD feature uses
the scalar scan.

Recommendation: an adaptive policy is preferable to a universal
buffered collector. Keep the heap for ordinary production `k`,
where the scan dominates and the heap is slightly faster at
`k = 10` and `k = 50`. Use the buffered collector when the
candidate budget is large enough that `rescan_min` dominates,
which on this runner began around budget 200. Do not change the
production default in this checkpoint.

## 4. Conservative SIMD verification audit

Authoritative scores are the sequential `f64` sum used by
`vectorforge::dot`. Each `f32` product is exact in `f64`. The
AVX2 research kernel widens four lanes, multiplies, and
accumulates in a different order. Observed clustered max abs
difference was 2.842e-12. That empirical gap is not a bound.

The old `conservative_verify` scored with AVX2, kept
`k + k/4` SIMD ranks, then rescored those ranks sequentially.
A candidate whose SIMD rank fell outside that margin was
discarded even if sequential scoring would have placed it in
the top-k. Near ties, cancellation, extreme magnitudes and
subnormals can all move a score by more than the gap between
adjacent ranks. The 25% margin is not a numerical exclusion
proof.

The research harness now:

1. Computes a per-candidate absolute mass `Σ |q_i r_i|`.
2. Forms a conservative bound `γ_{4n} Σ |q_i r_i|`.
3. Keeps every candidate whose SIMD interval can still reach
   the current top-k boundary.
4. Rescores the kept set with the sequential canonical sum.
5. Falls back to sequential scoring of every candidate when
   AVX2 is absent, a value is non-finite, or the bound is
   unusable.

A candidate is discarded only when its upper bound is strictly
below the k-th lower bound. Overlapping intervals stay. Final
hits use sequential scores and logical-id order.

This bound is a research exclusion argument. It is not a
compiler-verified proof. Fused multiply-add contraction,
subnormal flushing, and a future kernel change would require
the bound to be rechecked. The check path therefore compares
verified ids and score bits with a full sequential refine.

Local check on this laptop:

```text
simd_bound abs_sum=6.821408e2 bound=2.326513e-10 simd_seq_abs=2.274e-13 within=true
simd_verify_parity ids=true score_bits=true
```

A 4,096 × 768 clustered smoke, 8 queries, 2 threads, measured
the new verify path at p50 12.885 ms against sequential Method D
size 4,000 at 6.924 ms. Ids and score bits agreed on 8/8
queries. The abs-sum pass costs about as much as sequential
scoring, so the justified path is not a latency win over
canonical Method D. The old 5.074 ms cloud row remains
unjustified as a correctness claim.

Empirical SIMD id agreement on the accepted cloud run was
100/100 on clustered size 4,000. That is measured parity, not a
guarantee.

## 5. Latency

The accepted clustered SIMD-verify p50 was 5.074 ms, 0.074 ms
above 5 ms, with p95 5.257 ms and p99 5.654 ms. Canonical
clustered sign size 3,000 was 6.295 ms p50, 6.521 ms p95 and
7.212 ms p99.

The 50,000 clustered profile attributed about 3.427 ms to
shortlist generation, 0.064 ms to sign selection, 0.055 ms to
canonical retrieval, 3.354 ms to sequential scoring of 4,000
rows, 1.281 ms to SIMD scoring, and 0.147 ms to final ranking.

No change was made to chase 74 microseconds. After the
verification correction, p95, p99, recall and a sequential
fallback matter more than that p50 gap. The justified verify
path is currently slower than sequential Method D on the laptop
smoke.

## 6. Native AVX-512 validation

The planes-layout correction is not validated. Keep that
requirement outstanding.

A focused AVX-512 procedure, to be run only after separate
authorization:

1. Confirm `avx512f` and stop before the matrix if it is
   absent.
2. At 32,768 and 50,000 × 768, record native planes cache
   construction and dropped packed rows after add.
3. Rebuild packed rows from the planes cache.
4. Run research compressed top-k at budgets 10 and 8,000 and
   reconstruct the derived classic cache.
5. Run native production planes search.
6. Compare candidate set, order and scores with a classic
   `TURBOVEC_4BIT_PLANES=0` child reference.
7. Invalidate after add, remove, calibrate and lazy append.
8. Report cold first-query latency, reconstruction time, warm
   search latency, derived-cache bytes, peak RSS, and
   persistent compressed and canonical storage.

The derived classic cache exists because the classic scanner
cannot read planes sign bytes. It can be avoided later only if
research compressed top-k either scans the planes layout
directly or keeps a classic blocked cache as the prepared
representation. Neither change is approved here. Do not
describe the derived cache as zero additional memory.

## 7. Historical search

Historical search still uses VersionStore manifests,
ContentId sharing, duplicate expansion, and direct payload
reads. Prepared and storage-backed rows remain separate.

Accepted 50,000-vector historical results:

```text
clustered independent budget=500 recall=0.9010 p50=5.086 ms
clustered Method D prepared size=4000 recall=1.0000 p50=9.716 ms
clustered Method D disk size=4000 recall=1.0000 p50=34.254 ms
near independent budget=500 recall=0.2370 p50=5.072 ms
near Method D prepared size=4000 recall=1.0000 p50=9.659 ms
near Method D disk size=4000 recall=1.0000 p50=34.782 ms
```

Low recall at budget 500 on near-identical historical data is
still open. Size 4,000 recovered recall on this synthetic
fixture. Storage-backed Method D stayed well above 10 ms.
Canonical integrity checks, shared objects and duplicate
expansion were left in place.

## 8. Real-world datasets

No dataset was downloaded. Files would live under
`[local path redacted]`, outside git.

| Set | Provenance | Licence to confirm at download | Dim | Size | Role |
| --- | --- | --- | --- | --- | --- |
| SIFT1M / TEXMEX | IRISA, Jegou, Douze, Schmid | Authors waived copyright; cite the 2010 paper | 128 | `sift.tar.gz` 161 MB | Non-embedding control; Euclidean ground truth |
| GloVe 6B 300-d | Stanford, Wikipedia 2014 + Gigaword 5 | Vectors PDDL 1.0; code Apache-2.0 | 300 | `glove.6B.zip` 822 MB | First text-embedding candidate |
| ANN-Benchmarks GloVe-100 | GloVe packed by ANN-Benchmarks | GloVe PDDL plus ANN-Benchmarks MIT packaging | 100 | HDF5 463 MB | Held-out queries and neighbour lists |
| DBpedia OpenAI | Hugging Face `KShivendu/dbpedia-entities-openai-1M` | Confirm OpenAI terms and the dataset card; ANN-Benchmarks hosted HDF5 previously returned 403 | 1536 | about 6 GB raw `f32` at 1M rows | Closest public set to a 768-d embedding workload |

Selected first licensed embedding run, after separate download
approval: GloVe 6B 300-d, with ANN-Benchmarks GloVe-100 as the
packaged neighbour-list check. Use a 50,000-vector slice before
the full set. Record URL, version, licence, checksum, dimension,
metric and query split. Keep the synthetic fixtures as the
matched comparison until that run exists. SIFT1M is optional
and is not a text embedding. DBpedia stays blocked until terms
and a working download path are confirmed.

Reproducible plan: same queries, exact `f64` truth, matched
recall, p50/p95/p99, prepared versus storage-backed historical
search, and no cloud job without a new authorization.

## 9. Production integration strategy

1. Leave production search on the heap collector and sequential
   `f64` scores.
2. Consider the buffered collector only behind an adaptive
   large-budget switch, after a dedicated tie and NaN review.
3. Keep Method D as a research path until AVX-512 planes
   validation, real embeddings, and historical near-duplicate
   recall are measured.
4. Do not adopt the old SIMD rank-margin verifier.
5. If a SIMD refine is reconsidered, require the interval
   bound or a sequential fallback, and require score-bit
   parity with `vectorforge::dot`.

## 10. Checks

```text
cargo fmt -p vectorforge -- --check
FMT_EXIT=0
cargo clippy --all-targets --target-dir target --jobs 4 -- -D warnings
CLIPPY_EXIT=0
cargo test --target-dir target --jobs 4
208 unit, 8+8+9+12+8 integration, then doctest mmap failure from paging-file pressure
cargo test --doc --target-dir target --jobs 4
3 doctests passed
TEST_EXIT=0 after the doctest retry
cargo build --target-dir target --jobs 4
BUILD_EXIT=0
cargo test --manifest-path benchmarks/advanced-search-phase7g/Cargo.toml --target-dir target --jobs 4
3 passed
PHASE7G_MODE=check
check complete
```

## 11. Remaining blockers

- Native AVX-512 planes construction, packed rebuild, derived
  classic cache, compressed top-k, production planes search and
  invalidation are untested.
- Real embeddings are unscored.
- Historical near-duplicate recall at small budgets is low.
- Storage-backed historical Method D is above 10 ms at size
  4,000.
- The justified SIMD verify path is not yet a latency win.
- Collector tie behaviour versus an exact score-then-id oracle
  is not separately proven.
- Production defaults are unchanged.

Minimum additional validation: one authorized AVX-512 preflight
that does not hunt for a CPU; one licensed embedding slice after
download approval; historical near-duplicate runs at budgets
above 500 with prepared and disk rows kept separate.
