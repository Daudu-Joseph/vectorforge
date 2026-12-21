# Advanced search research, Phase 7E checkpoint

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](../benchmarks/run-50678640229/README.md).

This note records the Phase 7E multi-stage mixed-precision checkpoint.
It is not a production change, a safety sign-off, or a release.
Default VectorForge search behaviour is unchanged. Production 4-bit
TurboVec kernels, packed storage, candidate budgets, and staged-plane
dispatch were left as they were.

Phase 7E implementation is
`fd63a8d510dbceca64939296c918c04bfc6ae815`. Phase 7D review remains
`8101cb4771654b52302edb62240ea43fcf94ab90`. Phase 7D implementation is
`b38be15d161ea919ab8f40ef76a5e7024eacdbd5`. The Phase 7D cloud job ran
commit `0e9af12479c79d7ef0a715bc12f008b789340ec3`, run `50245375573`.
The Phase 6 checkpoint remains `d0f31b10ef6f5e40e476d9bc4f64ff7dea3a99cf`.

The isolated harness is `benchmarks/advanced-search-phase7e`. The
laptop is an Intel i7-10510U with AVX2 and without AVX-512. Cloud
outputs from run `50249718061` are under
`[local path redacted]`.

## 1. Staged pipeline

For a candidate budget of 500, 4-bit planes search does this:

1. Sign-plane scan keeps a shortlist of `max(256, 20 * k) = 8,000`.
2. First ranking pass uses the sign score plus the top low plane.
3. The list is cut to `max(256, 6 * k) = 3,000`.
4. Full three-plane ranking scores those 3,000.
5. The list is cut to `max(64, 3 * k / 2) = 750`.
6. Exact 4-bit rescoring of those 750 keeps the compressed top 500.
7. VectorForge reranks those 500 with canonical `f64` scores.

On this x86 pool the first ranking and the 3,000 cut happen inside
the scan workers. The trace therefore records `after_first` and
`after_mid` as the same 3,000-candidate list. Those two operations
are not separable from this run.

## 2. Research alternatives

All alternatives keep the fast shortlist and avoid a full
high-precision scan.

- A: faithful 4-bit scoring of the shortlist, then exact `f64` of the
  best 500.
- B: 8-bit scoring of the same shortlist. Packed 8-bit storage is
  additional and is printed.
- C: a separately stored residual 4-bit code after the coarse
  reconstruction. Independent 4-bit and 8-bit codebooks are not
  treated as compatible.
- D: exact `f64` scoring of the top 500, 1,000, 2,000, 4,000, or
  8,000 shortlist members, ranked by the shortlist sign scores.
- E: planes-off production search with budgets 100 through 4,000.

Adaptive search calibrates a faithful 4-bit 10th-versus-11th
shortlist margin on 20 separate queries. Calibration time is printed
separately. Held-out truth is not used at runtime. A tight margin
exact-scores the whole shortlist. A wide margin keeps faithful 4-bit
top-500 of that shortlist, then exact-reranks those 500.

Headline alternative latencies are reconstructed: shortlist
generation plus refinement and exact rerank. Instrumented traced
production timings are printed separately and are not used as the
optimized search times.

## 3. Local checks

`PHASE7E_MODE=check` passed on the laptop. Planes did not run there.
The 4,096 smoke is not a headline 50,000 result.

## 4. Cloud job

The maintainer confirmed that sufficient included GitHub Actions
allowance remains and that additional paid spending is blocked.
Billing settings and token permissions were not changed.

The single authorized benchmark is workflow_dispatch run
[50249718061](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50249718061)
on commit `fd63a8d`. The earlier push run `50248770906` was skipped.

Job wall time was 9 min 28 s, from 07:38:03Z to 07:47:31Z. The
matrix log ends with `complete`. No `stop,reason=internal_deadline`
line appears. Remaining time at the last step was 5,498 s of the
6,000 s cutoff.

Runner: AMD EPYC 9V74, 2 vCPU, 1 core / 2 threads, 8,122,960 kB RAM,
Microsoft hypervisor, rustc 1.100.1. Flags include AVX2, FMA, and
AVX-512F/BW/VL/VBMI/VNNI. The harness reported `kernel=Avx512`.
This is a different CPU from the Phase 7D EPYC 9V45 runner, so
Phase 7D and Phase 7E timings are not a matched hardware comparison.

Artifact files: `environment.txt`, `measurements.log`, and
`source-sha256.txt`. The recorded source hashes match the git blobs
of commit `fd63a8d`. Clustered 50,000 vector and query SHA-256 values
match the Phase 7D fixture. Completeness checks passed.

### Cloud check

```text
cpu kernel=Avx512 avx2=true avx512f=true planes_env=unset
parity_slots max_abs=0.00000000
hier_codebook_compat equal_centroid_frac=0.0063 mean_abs_centroid_gap=0.002704
malformed packed_dim_rejected=true
check complete
```

### Staged survival, 50,000 × 768, 100 queries, budget 500

Clustered, planes on: shortlist 1.0000, after the 3,000 cut 0.9970,
rescore input 0.7450, compressed top-500 0.7370. Lost counts:
shortlist 0, first/mid cut 3, 3,000-to-750 cut 252, top-500 cut 8.

Near, planes on: shortlist 1.0000, after the 3,000 cut 0.9470,
rescore input 0.9060, compressed top-500 0.9050. Lost counts:
shortlist 0, first/mid cut 53, 3,000-to-750 cut 41, top-500 cut 1.

Spread shortlist survival was 0.9960. Magnitudes kept 1.0000 at
every stage. Duplicates did not enter planes: `n_allowed=12500`.
Duplicate compressed-slot survival is not a logical-ID measure and
is not used as recall.

The clustered recall loss is mainly the cut from 3,000 to 750, not
a shortlist miss. The near fixture loses more true neighbours at
the 8,000-to-3,000 cut.

### Clustered 50,000 alternatives, reconstructed end-to-end

| Method | Recall@10 | e2e p50 ms | Extra packed storage |
| --- | ---: | ---: | --- |
| Phase 6 internal, optimized | 0.7370 | 2.779 | 4-bit only |
| A faithful 4-bit shortlist | 0.9650 | 5.180 | 4-bit only |
| B 8-bit shortlist | 1.0000 | 5.502 | +38,600,000 bytes |
| C residual refine | 0.9730 | 8.297 | +38,600,000 bytes |
| D exact 2,000 | 0.7100 | 4.185 | none |
| D exact 4,000 | 1.0000 | 7.519 | none |
| D exact 8,000 | 1.0000 | 14.537 | none |
| E planes-off budget 500 | 0.9640 | 3.215 | 4-bit only |
| E planes-off budget 2,000 | 0.9920 | 21.283 | 4-bit only |

Matched bench clustered recall: exact f64 1.0000 at 69.092 ms,
Phase 6 0.7370 at 2.770 ms, upstream 0.7370 at 2.436 ms, faithful
full 4-bit 0.9650 at 15.456 ms, full 8-bit 1.0000 at 15.316 ms.

Near D-4,000 reached 1.0000 at 7.465 ms. Near B reached 0.9720 at
5.560 ms. Spread A reached 0.9960 at 5.385 ms. Adaptive clustered
recall was 0.9730 at p50 5.480 ms and p95 18.300 ms after 25
exact-shortlist fallbacks. Calibration took 114.341 ms and was not
included in held-out latency.

### Planes-on and planes-off budgets

Clustered planes-on budget 2,000 reached 0.9920 at 10.756 ms.
Clustered planes-off never reached 99% below 10 ms: budget 1,000
was 0.9770 at 8.083 ms, and budget 2,000 was 0.9920 at 21.283 ms.

### Historical and selective

Clustered historical production recall 0.7430. Independent /
shared prepared / shared disk p50: 2.725 / 9.587 / 12.674 ms.
Historical A recall 0.9600 at 5.611 ms. Historical D-2,000 recall
0.7130 at 4.959 ms. Near historical production recall 0.9520.
Selective 10% membership recall 0.9970 at 1.340 ms.

### Isolated memory, clustered 50,000

Child-process peak RSS: exact f64 308,348 kB, Phase 6 783,980 kB,
faithful 4-bit 626,744 kB, 8-bit 533,304 kB. Diagnose-process RSS
is not an isolated measurement.

## 5. Combined objectives

Clustered 99% recall below 10 ms was reached by B at 5.502 ms with
extra 8-bit storage, and by D-4,000 at 7.519 ms with no extra
compressed index. Near 99% below 10 ms was reached by D-4,000 at
7.465 ms. No challenging clustered or near configuration reached
99% recall below 5 ms.

At the existing 4-bit footprint, A raised clustered recall from
0.7370 to 0.9650, and D-4,000 raised it to 1.0000. Upstream and
Phase 6 remained matched at 0.7370 clustered recall. At 1.0000
clustered recall, D-4,000 and B were faster than a full 8-bit scan.

These are one-runner research measurements. They do not authorize
a production default change.

## 6. Outstanding measurements and risks

Real licensed embeddings are not in this repository. One AMD runner
is not a cross-CPU claim. On this x86 pool the 8,000-to-3,000 loss
cannot be split into first-pass ranking versus the mid cut.
Reconstructed alternative times include measured shortlist
generation, not a separately optimized shortlist-only kernel.
Storage-backed exact shortlist refinement was not measured.

## 7. Recommendation

Do not change production defaults. Do not launch another cloud job
from this review.

The fast 8,000 shortlist can support 99% clustered and near recall
without a full high-precision scan. The measured configurations
that did so are D-4,000 exact refinement, and clustered B with
extra 8-bit storage. Planes-off budget increases did not meet 99%
recall below 10 ms on the clustered fixture.
