# Advanced search research, Phase 7 consolidation and production integration proposal

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](../benchmarks/run-50678640229/README.md).

This note records the accepted Phase 7 recovery cloud review
and a production integration proposal. It is not a production
change, a safety sign-off, or a release. Default VectorForge
search behaviour is unchanged. No new cloud job was dispatched.
No dataset was downloaded for this review.

The accepted recovery commit is
`ff31e5d80371662381fb4df4b7fd0b4d7e67e114`. The successful
recovery run is
[50503330852](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50503330852).
The earlier failed validation run remains
[50500557178](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50500557178).
Previous commits, research notes, artifacts, stash
`phase7-tracked-backup` and worktree `[local path redacted]`
were preserved.

Recovery artifacts are under
`[local path redacted]`. Failed-run
artifacts remain under
`[local path redacted]`.

## 1. Recovery run

The recovery workflow ran only the two outstanding jobs.
Historical profiling and the completed AVX-512 preflight were
not repeated. Wall time was 1 min 56 s, from 15:12:04Z to
15:14:00Z. Combined job time was about 3.4 minutes.

| Job | Result | Hardware |
| --- | --- | --- |
| Corrected collector oracle | 9 passed; AVX-512 regression `not_executed` | AMD EPYC 9V74, 2 vCPU, AVX2/FMA, no AVX-512 |
| GloVe-100 benchmark | `glove_bench complete` | Intel Xeon Platinum 8573C, 2 vCPU, AVX-512 |

The oracle runner had no AVX-512. The job recorded
`arch_check name=avx512_oracle_regression status=not_executed`
and did not hunt for another CPU. On that classic AVX2 cache,
the 32,768-row fixture matched the exhaustive classic scan:

```text
oracle_diag layout=classic k=10
exhaustive_ids=[22744, 22745, 22746, 22747, 22748, 22749, 22750, 22751, 3576, 3577]
production_ids=[22744, 22745, 22746, 22747, 22748, 22749, 22750, 22751, 3576, 3577]
production_full_ids=[22744, 22745, 22746, 22747, 22748, 22749, 22750, 22751, 3576, 3577]
```

That validates exhaustive collector correctness on this classic
AVX2 runner. It does not measure staged planes-search recall.

The earlier AVX-512 preflight on run 50500557178 remains a
successful check of planes construction, packed reconstruction,
production planes search, cache invalidation and the named
adaptive collector checks
`oracle_preflight heap=true buffered=true adaptive=true adaptive_k200=true`.
It is not complete architecture correctness. The failed oracle
on that run used an Intel Xeon 6975P-C with AVX-512. The failed
GloVe job downloaded the file on an AMD EPYC 7763 and then
stopped at extraction.

## 2. GloVe-100 methodology

Source: `http://ann-benchmarks.com/glove-100-angular.hdf5`.
The recovery download matched 485,413,888 bytes and the
observed SHA-256
`544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4`.
That checksum was first observed on run 50500557178. It is not
an independently published authoritative checksum.

The file has `distance=angular`, train shape `1183514x100` and
test shape `10000x100`. It has no `dimension` attribute. The
extractor inferred dimension 100 from the matching matrix
widths.

The scored slice is the first 50,000 train rows and the first
100 test queries. Each 100-d row was rejected if non-finite or
zero, L2-normalized, then zero-padded to 104 dimensions. After
that transform, cosine ranking matches sequential `f64` dot
product. Sample transform error was `max_abs=1.360e-8`.

Exact subset ground truth was recomputed with sequential `f64`
on the transformed 104-d rows. The packaged full-dataset
neighbour lists were not used. Recall is measured recall@10
against that subset truth.

Each approximate engine returned compressed candidates, then
canonical sequential `f64` rerank. Matched-recall rows report
the cheapest measured budget or Method D size that reached the
named recall target on this slice.

These results apply to one 50,000-vector subset, 100 queries
and one runner. They are not a full 1,183,514-vector GloVe
result and they are not a universal performance claim.

The GloVe runner had AVX-512, but dimension 104 is not a
multiple of 32, so 4-bit planes search was unavailable. The
GloVe compressed path used the classic layout.

## 3. GloVe results

All five reported engines achieved 100% measured recall@10 at
the budgets below.

| Engine | Reported budget or size | p50 | p95 | p99 | Sequential qps |
| --- | --- | --- | --- | --- | --- |
| Exact `f64` | 50,000 | 16.476 ms | 17.311 ms | 17.660 ms | 60.58 |
| Upstream TurboVec | 50 | 0.229 ms | 0.273 ms | 0.450 ms | 4,175.08 |
| Internal TurboVec | 50 | 0.221 ms | 0.257 ms | 0.300 ms | 4,432.57 |
| Adaptive collector | 50 | 0.218 ms | 0.244 ms | 0.288 ms | 4,501.19 |
| Canonical Method D | 500 | 1.770 ms | 1.968 ms | 2.587 ms | 554.99 |

At candidate budget 10, upstream, internal and adaptive recall
were all 0.8710. Budget 50 was the first measured TurboVec
budget at recall 1.0000 on this slice. Method D was first
measured at size 500, where recall was already 1.0000. Smaller
Method D sizes were not scored on this run.

The adaptive policy selects the heap below budget 200 and the
buffered collector from budget 200. The budget-50 adaptive row
is therefore a heap result. It is not evidence that buffered
collection produced 0.218 ms or 4,501.19 qps.

The 0.218 ms, 0.221 ms and 0.229 ms rows are single-run p50
values on the same slice. They do not establish that the
adaptive collector is universally faster than ordinary
TurboVec search.

Current public defaults are budget 500 (`standard()`) and
budget 200 (`fast()`). On this same slice those ordinary
internal TurboVec rows were:

```text
internal_turbovec budget=200 recall=1.0000 e2e_p50_ms=0.736 seq_qps=1335.53
internal_turbovec budget=500 recall=1.0000 e2e_p50_ms=2.748 seq_qps=362.59
```

Large-budget rows on this slice, where the adaptive policy
selects buffered collection:

```text
internal_turbovec budget=200 recall=1.0000 e2e_p50_ms=0.736
adaptive_collector budget=200 recall=1.0000 e2e_p50_ms=0.338
internal_turbovec budget=500 recall=1.0000 e2e_p50_ms=2.748
adaptive_collector budget=500 recall=1.0000 e2e_p50_ms=0.566
internal_turbovec budget=4000 recall=1.0000 e2e_p50_ms=71.737
adaptive_collector budget=4000 recall=1.0000 e2e_p50_ms=1.919
```

Those large-budget adaptive rows are slice-specific evidence
for buffered collection. They are not a production default and
they are not a planes-layout result.

Encoding and storage on that runner:

```text
internal_turbovec encode_ms=155.8
upstream_tv4 encode_ms=152.0
canonical_bytes=20800000
internal_tv_bytes=2937980
upstream_tv_bytes=2937980
exact_f64 rss_kb=226180
```

`canonical_bytes=20800000` is the transformed 50,000 × 104
`f32` collection. `internal_tv_bytes=2937980` is the compressed
index file alone. Keeping both is 23,737,980 bytes. RSS after
the exact scan was 226,180 kB. Later engine rows reported
276,260 kB to 278,432 kB. Those figures are process RSS, not
index-file size.

## 4. Other preserved measurements

These earlier accepted numbers remain in force for their own
workloads. They are not replaced by the GloVe slice.

```text
7G-R clustered Method D size=3000 recall=1.0000 p50=6.295 ms
7G-R historical near prepared Method D size=4000 recall=1.0000 p50=9.659 ms
7G-R historical near disk Method D size=4000 recall=1.0000 p50=34.782 ms
7J Intel historical prepared Method D size=4000 recall=1.0000 p50=6.848 ms
7J Intel historical disk Method D size=4000 recall=1.0000 p50=21.967 ms
```

The 5.074 ms SIMD-verify row remains historical latency of a
rank-margin heuristic. Its printed recall was copied from
sequential Method D and was not an independent 100% recall
measurement. The sub-5 ms synthetic stretch target is not a
production priority.

On the 7G-R classic AVX2 clustered fixture, ordinary TurboVec
at budget 500 reached recall 0.9060 at 4.877 ms, while Method D
at size 3,000 reached recall 1.0000 at 6.295 ms. That synthetic
result is why Method D remains a candidate for an explicitly
requested higher-recall policy. The GloVe slice did not need
Method D to reach measured recall 1.0000.

## 5. Proposed production architecture

Prefer explicit caller-selected policies. Do not add automatic
routing that tries to detect difficult queries. There is no
evidence that the engine can identify those queries or
guarantee recall without measuring the collection.

Every accelerated policy keeps canonical sequential `f64`
refinement. `Collection::search` and `search_exact` remain the
authoritative fallback.

| Policy | Candidate generation | Accuracy contract | Latency evidence | Memory / storage |
| --- | --- | --- | --- | --- |
| Exact | Full canonical scan | Authoritative `f64` ranking | GloVe slice p50 16.476 ms; 7G-R clustered 78.638 ms | Canonical rows only |
| Ordinary TurboVec | Production compressed top-k, caller budget | Approximate; recall depends on budget and collection | GloVe budget 50 p50 0.221 ms at measured recall 1.0000; budget 10 recall 0.8710; 7G-R clustered budget 500 recall 0.9060 | Compressed index plus canonical rows |
| Adaptive collector | Heap below budget 200, buffered from 200 | Same exhaustive compressed contract as the research collector, once validated | GloVe budget 50 is a heap result; GloVe budget 500 p50 0.566 ms on this slice | Same index; collector scratch grows with budget |
| Method D | Sign-plane or faithful shortlist, then canonical select | Higher measured recall on synthetic clustered/near fixtures when size is large enough | GloVe size 500 p50 1.770 ms; 7G-R clustered size 3000 p50 6.295 ms | Same index plus shortlist buffers |
| Historical shared | Masked compressed search over a shared generation, then canonical retrieval and `f64` score | Same approximate contract; integrity hashes remain | Accepted EPYC disk Method D 34.782 ms; retrieval dominates | Shared compressed generation; canonical objects stay authoritative |

Recommended default after approval, not before:

1. Keep exact search as the public correctness baseline.
2. Keep ordinary TurboVec search with an explicit candidate
   budget as the inexpensive accelerated path.
3. Keep sequential `f64` rerank on every accelerated path.
4. Offer Method D only as an explicitly requested
   higher-recall policy.
5. Keep historical search on the shared compressed generation,
   with prepared and storage-backed timings reported
   separately.
6. Leave adaptive collection experimental until the AVX-512
   planes oracle and large-budget measurements are complete.
7. Do not auto-switch policies from query features.

Current public defaults stay `TurboVecConfig::standard()` at
budget 500 and `fast()` at budget 200 until this proposal is
approved. The GloVe budget-50 result is not a reason to change
those defaults by itself.

## 6. Correctness checklist

Completed validation:

- Collector total order: higher score, then lower slot, on the
  AVX2 classic path, including ties, masks and the release
  oracle suite.
- Recovery oracle on classic AVX2, including the 8,000-budget
  sweep and the 32,768-row fixture.
- AVX2 production search and research compressed path on the
  accepted 7G-R matrix.
- AVX-512 preflight of planes construction, packed rebuild,
  derived classic cache, production planes search,
  invalidation and named adaptive collector checks on run
  50500557178.
- GloVe-100 subset scoring with documented normalize-and-pad
  transform and recomputed subset truth.
- Canonical sequential `f64` remains the reported exact score.
- NaN and infinity queries are rejected on the oracle path.

Outstanding validation:

- Corrected oracle execution on native AVX-512 planes
  hardware. The recovery oracle runner had no AVX-512.
- Staged planes-search recall against exhaustive compressed
  scoring. The earlier 32,768-row AVX-512 mismatch is not yet
  remeasured against the corrected oracle.
- Scalar fallback on a host or forced path without AVX2.
- Deterministic candidate ordering under the total order on
  planes and classic layouts.
- Parallel range merge against the exhaustive oracle on a
  planes cache.
- Unsafe-code audit of SIMD loads, cache slices and planes
  kernels.
- Persistence and recovery of collection files, object
  segments, named versions and derived TurboVec generations.
- Memory consumption of prepared caches, derived classic
  caches and large collector budgets.
- Historical search integrity: object hashes, membership
  masks, and separate prepared versus storage-backed rows.
  Near-duplicate recall at small budgets remains open.
- Licensing and attribution: VectorForge Apache-2.0, internal
  TurboVec MIT, upstream credit preserved.

The successful AVX-512 preflight does not close the
architecture-correctness items above.

## 7. Integration readiness

Ready to integrate after approval, without changing canonical
storage or the public exact-search API:

- Ordinary TurboVec candidate generation with explicit budgets.
- Canonical sequential `f64` refinement.
- Exact fallback.
- Shared historical compressed search with existing integrity
  checks.
- Collector total-order correction already present in the
  internal crate, subject to the outstanding planes oracle.

Remain experimental:

- Adaptive heap/buffered collector.
- Canonical Method D research shortlist path, until the
  integration ticket adds an explicit public policy and tests.
- Bounded SIMD verifier.
- Any automatic policy router.
- Native planes staged search as a recall-guaranteed default.

HNSW remains in the tree for history and compatibility. It is
not part of this integration.

## 8. Finite implementation plan

This plan starts only after the maintainer approves the
proposal. It is not a new algorithm-research phase.

1. Add explicit search-policy configuration without changing
   current defaults. Keep `standard()` and `fast()` as they
   are until a later approved default change.
2. Keep ordinary TurboVec plus sequential `f64` rerank as the
   accelerated default path.
3. Add an explicit Method D policy behind the existing
   research shortlist, with canonical scoring only.
4. Keep adaptive collection behind its research feature until
   the planes oracle passes.
5. Preserve collection, object, manifest and version formats.
   Derived TurboVec files remain rebuildable.
6. Document the GloVe transform, subset limits and policy
   trade-offs in the integration note.

Dependencies: existing internal TurboVec crate, existing
canonical storage, GitHub Actions for expensive validation.
No new substantial crate is proposed.

Estimated engineering effort after approval: about 3 to 5
focused implementation tickets, plus one authorized cloud
validation run for the planes oracle and policy tests. This is
a planning estimate, not a schedule commitment.

Mandatory tests:

- Existing VectorForge fmt, clippy, test and build checks.
- Collector oracle on classic AVX2.
- Corrected oracle on an assigned AVX-512 runner, or
  `not_executed` if that runner lacks planes kernels.
- Staged planes-search recall recorded separately from
  exhaustive collector checks.
- Policy tests: exact, ordinary TurboVec, explicit Method D,
  historical prepared and storage-backed search.
- Persistence reopen and rebuild of derived indexes.
- Scalar fallback test.
- No change to canonical file formats.

Release acceptance criteria:

- Public exact search remains authoritative and compatible.
- Accelerated search always reranks with sequential `f64`.
- Recall claims name the collection, budget, hardware and
  query set.
- Outstanding checklist items above are either completed or
  explicitly deferred by the maintainer.
- Licences and TurboVec attribution remain unchanged.
- No merge or publication without separate approval.

## 9. Compute policy

Expensive tests, benchmark matrices and architecture-specific
validation stay on GitHub Actions. Successful historical
profiling, AVX-512 preflight and the GloVe recovery benchmark
are not repeated here. No cloud dispatch, dataset download,
retry, CPU hunt or paid compute is part of this checkpoint.

This review is documentation only. No local Cargo suite was
rerun for the note.

## 10. Remaining blockers

- Native AVX-512 planes oracle and staged-search recall.
- Scalar fallback, unsafe-code audit, persistence, memory and
  historical integrity reviews.
- Method D and adaptive collection are not production defaults.
- Storage-backed historical search remains above 10 ms on the
  accepted EPYC run.
- Production defaults are unchanged.

This checkpoint stops at production integration approval.
No production default change, merge, or publication.
