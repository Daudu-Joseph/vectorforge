# Advanced search research, Phase 7F checkpoint

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](../benchmarks/run-50678640229/README.md).

This note records the Phase 7F selective-exact checkpoint. It is not
a production change, a safety sign-off, or a release. Default
VectorForge search behaviour is unchanged. Production 4-bit
TurboVec kernels, packed storage, candidate budgets, and staged-plane
dispatch were left as they were.

Phase 7F implementation is
`ce7eda85ab8a9848bf307b6f94c7e3b3478dc39f`. Phase 7E review remains
`2e8ea75766e503b4c0e348c5eed3b3d4b89f3b07`. Phase 7E implementation
remains `fd63a8d510dbceca64939296c918c04bfc6ae815`. The Phase 7E
cloud job remains run `50249718061`. Phase 7D review remains
`8101cb4771654b52302edb62240ea43fcf94ab90`. The Phase 6 checkpoint
remains `d0f31b10ef6f5e40e476d9bc4f64ff7dea3a99cf`.

The isolated harness is `benchmarks/advanced-search-phase7f`. The
laptop is an Intel i7-10510U with AVX2 and without AVX-512. Cloud
outputs from run `50254837372` are under
`[local path redacted]`.

## 1. Shortlist-only kernel

The `research-shortlist` feature adds
`TurboQuantIndex::try_shortlist_with_mask`. Production
`try_search_with_mask` still calls the unchanged ranking path.

When planes are active, the kernel runs the sign-plane shortlist and
returns those identifiers and scores. It does not run the later
3,000, 750, or compressed top-k cuts. Candidates are ordered by
score descending, then slot ascending. A membership mask is applied
in the same scan as production search.

When planes are inactive, the kernel returns the compressed scan's
top `planes_shortlist_len(k)` rows. That fallback is the path this
cloud runner actually executed.

## 2. Cloud job

The maintainer confirmed that sufficient included GitHub Actions
allowance remains and that additional paid spending is blocked.
Billing settings and token permissions were not changed.

The single authorized benchmark is workflow_dispatch run
[50254837372](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50254837372)
on commit `ce7eda8`. The earlier push run `50254801590` was skipped.

Job wall time was 23 min 46 s, from 08:13:46Z to 08:37:32Z. The
matrix log ends with `complete`. No `stop,reason=internal_deadline`
line appears. Remaining time at the selective step was 4,651 s of
the 6,000 s cutoff.

Runner: AMD EPYC 7763, 2 vCPU, 1 core / 2 threads, 8,122,960 kB RAM,
Microsoft hypervisor, rustc 1.100.1. Flags include AVX2 and FMA.
The harness reported `kernel=Avx2 avx512f=false`. This runner has
no AVX-512, so planes search did not run. Phase 7E used an AVX-512
EPYC 9V74 runner. These timings are not a matched hardware
comparison with Phase 7E.

Artifact files: `environment.txt`, `measurements.log`, and
`source-sha256.txt`. The recorded source hashes match the git blobs
of commit `ce7eda8`. Clustered 50,000 vector and query SHA-256
values match the Phase 7E fixture. Completeness checks passed.

### Cloud check

```text
cpu kernel=Avx2 avx2=true avx512f=false avx2_f64=true planes_env=unset
parity_slots max_abs=0.00000000
shortlist_kernel len=512 first=368 last=143 planes_possible=false
shortlist_deterministic_order=true
shortlist_mask_excludes_slot0=true
exact_refine_matches_truth=true simd_ids_match=true simd_max_abs=1.137e-12
canonical_dot seq=682.140777262425 public=682.140777262425 simd=682.140777262424 seq_public_abs=0.000e0 simd_seq_abs=2.274e-13
check complete
```

## 3. Profile, 50,000 × 768, 100 queries, planes off

The dedicated kernel returned 8,000 compressed-scan candidates.
Mean shortlist generation was about 123 ms on every fixture. That
cost dominates Method D end-to-end time on this runner.

Clustered split profile:

```text
profile fixture=clustered rows=50000 queries=100 shortlist_ms=123.263 sign_select_ms=0.065 faithful_select_ms=4.290 canonical_retrieve_ms=0.058 exact_score_seq_ms=3.467 exact_score_simd_ms=1.278 final_rank_ms=0.151 exact_seq_ms=3.503 exact_simd_ms=1.329 simd_id_agree=100/100 simd_top_max_abs=1.478e-12 simd_score_max_abs=2.842e-12
```

After the shortlist, sequential exact scoring of 4,000 rows took
3.467 ms and experimental AVX2 `f64` scoring took 1.278 ms. Top-10
ids agreed on all 100 queries. The largest clustered score gap was
`2.842e-12`. Reported recall stayed on sequential canonical scores.

## 4. Clustered 50,000 alternatives, actual end-to-end

| Method | Recall@10 | e2e p50 ms | Extra packed storage |
| --- | ---: | ---: | --- |
| Exact f64 | 1.0000 | 79.779 | canonical only |
| Phase 6 internal, budget 500 | 0.9060 | 5.511 | 4-bit only |
| Upstream TurboVec, budget 500 | 0.9060 | 4.919 | 4-bit only |
| D sign 2,000 | 0.9900 | 123.245 | 4-bit only |
| D faithful 4-bit 2,000 | 0.9920 | 127.429 | 4-bit only |
| D sign 2,500 | 0.9990 | 123.804 | 4-bit only |
| D sign 3,000 | 1.0000 | 124.215 | 4-bit only |
| D faithful 4-bit 3,000 | 1.0000 | 128.186 | 4-bit only |
| D sign 4,000 | 1.0000 | 125.025 | 4-bit only |
| B 8-bit shortlist 500 | 1.0000 | 126.287 | +38,600,000 bytes |
| D sign 4,000, experimental SIMD | 1.0000 | 122.899 | 4-bit only |

The fastest clustered configuration that preserved 100% measured
recall is D sign 3,000 at 124.215 ms. No clustered configuration
reached 99% recall below 5 ms.

Storage: 4-bit 19,400,000 bytes, 8-bit 38,600,000 bytes, canonical
153,600,000 bytes. Phase 6 encode 737.5 ms. Upstream encode 464.4 ms.
8-bit encode 2,423.0 ms.

## 5. Other 50,000 fixtures

Near shortlist survival was 1.0000. D sign 2,000 recall was 0.9600
at 123.786 ms. D faithful 4-bit 2,000 recall was 0.9940 at
128.255 ms. D sign 3,000 reached 1.0000 at 124.583 ms. Near B
reached 0.9720 at 127.103 ms. Phase 6 near recall was 0.7050 at
5.520 ms. Upstream near recall was 0.7050 at 4.948 ms.

Spread, duplicates, and magnitudes already had 1.0000 recall at
D sign 2,000. Those fixtures are not the challenging recall cases.

On near, faithful 4-bit ranking kept more true neighbours at 2,000
and 2,500 than sign order. It did not produce a lower latency,
because shortlist generation dominated.

## 6. Historical and selective

Clustered historical production recall was 0.9010. Independent /
shared prepared / shared disk p50: 5.568 / 12.258 / 15.552 ms.
Historical D sign 4,000 prepared / disk: 1.0000 at 129.359 /
155.347 ms. Historical D faithful 4-bit 4,000 prepared / disk:
1.0000 at 133.552 / 159.212 ms.

Near historical production recall was 0.2370. Historical D sign
4,000 prepared / disk: 1.0000 at 129.344 / 155.893 ms. Independent
collection results do not transfer to this historical near workload.

Selective 10% membership: production mask budget 500 recall 0.9960
at 3.836 ms. D sign 4,000 recall 1.0000 at 6.790 ms. D faithful
4-bit 4,000 recall 1.0000 at 9.392 ms.

## 7. Isolated memory, clustered 50,000

Child-process peak RSS: exact f64 308,308 kB, Phase 6 784,060 kB,
D faithful 4-bit 626,652 kB, B 8-bit 626,464 kB. Bench-process RSS
is not an isolated measurement.

## 8. Combined objectives

On this AVX2 runner the dedicated shortlist kernel ran the
planes-off compressed scan. Method D reached 99% clustered recall
and 100% clustered and near recall, at about 123–125 ms. The 5 ms
target was not met. The fast sign-plane shortlist was not timed.

At the existing 4-bit footprint, D raised clustered recall from
0.9060 to 1.0000. Method B also reached 1.0000 clustered recall,
with extra 8-bit storage, and did not beat D on latency. B is not
the primary direction.

These are one-runner research measurements. They do not authorize
a production default change.

## 9. Datasets and remaining blockers

Suitable licensed embedding sets are listed in
`docs/research/phase7f-embedding-provenance.md`. No embedding
dataset was downloaded or scored.

- The AVX-512 planes shortlist was not executed on this cloud
  runner.
- 99% recall below 5 ms is not demonstrated.
- Real licensed embeddings have not been scored.
- Cross-CPU performance, including an AVX-512 rematch of this
  kernel, is unmeasured.
- Production defaults stay unchanged.

## 10. Recommendation

Do not change production defaults. Do not launch another cloud job
from this review. A later matched measurement of the planes
shortlist needs an AVX-512 runner.
