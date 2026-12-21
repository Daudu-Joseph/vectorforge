# Advanced search research, Phase 7J cloud authorization checkpoint

This note records Phase 7J preparation and the later workflow
correction. It is not a production change, a safety sign-off, a
release, or a cloud result. Default VectorForge search behaviour
is unchanged. No cloud job was dispatched. No dataset was
downloaded. Billing APIs were not retried after the earlier
permission stop.

The accepted Phase 7I commit is
`390fd0923d5612f3755f5799063cc68df2358418`. Previous commits,
research checkpoints, artifacts, stash `phase7-tracked-backup`
and worktree `[local path redacted]` were preserved.

The strongest validated clustered result remains canonical
Method D at 100% recall and 6.295 ms. The accepted historical
near-duplicate results remain prepared Method D at 100% recall
and 9.659 ms, and storage-backed Method D at 100% recall and
34.782 ms.

## 1. Computation policy

`AGENTS.md` now records that the laptop is the development
environment and GitHub Actions is the heavy computation
environment. Exhaustive oracle sweeps, large benchmarks,
architecture-specific validation and dataset processing move to
the cloud. Local work stays on editing, formatting, lightweight
analysis, incremental compilation, small correctness tests and
smoke tests. A local operation expected to exceed two minutes
must be assessed for cloud execution before it starts.

This checkpoint did not repeat the Phase 7I local oracle,
collector, historical or VectorForge test suites.

## 2. AVX-512 validation

The focused preflight is
`benchmarks/advanced-search-phase7g/run_avx512_preflight.sh`
and workflow job `avx512-preflight`.

Required features are AVX2, FMA, AVX-512F and AVX-512BW. The job
also records AVX-512VL, AVX-512VNNI and AVX-512VPOPCNTDQ. The job
checks `/proc/cpuinfo` before installing Rust or compiling. If a
required feature is absent, it records `not_executed` and stops.
It does not retry and does not hunt for another processor. The
job has no `needs` edge, so that stop does not cancel the oracle,
historical or GloVe jobs.

If the required features are present, the release harness runs
`PHASE7G_MODE=avx512_preflight` at 32,768 and 50,000 × 768:

- native planes cache construction
- packed-row reconstruction
- derived classic-cache reconstruction
- corrected collector ordering against the independent oracle
- adaptive collector results against that oracle at `k = 16`
  and `k = 200`
- production planes search
- cache invalidation after add, remove, calibrate and lazy
  append
- cold and warm latency
- packed, planes, derived-cache and RSS accounting

The previous 7G-R runner was an AMD EPYC 7763 without AVX-512.
A later assigned runner may again lack AVX-512. That outcome is
`not_executed`, not a planes claim.

## 3. GloVe-100 methodology

No file was downloaded. The proposed source remains
`http://ann-benchmarks.com/glove-100-angular.hdf5`.

Verified without fetching the body, from the Phase 7I HEAD
request and public ANN-Benchmarks sources:

| Field | Value |
| --- | --- |
| Size | 485,413,888 bytes |
| Last-Modified | Mon, 09 Dec 2024 01:21:26 GMT |
| ETag | `"9ef1a69a639809d4ae43efd5e6707fa1-58"` |
| Source vectors | Stanford GloVe Twitter 27B, 100-d |
| Vector licence | PDDL 1.0 |
| Packaging | ANN-Benchmarks, MIT |
| Train / test | 1,183,514 / 10,000 |
| Dimension | 100 |
| Metric | angular, cosine distance `1 - cos(u, v)` |
| Ground truth | brute-force top-100 on the full train split |

Redistribution of the vectors is allowed by PDDL 1.0.
ANN-Benchmarks code is MIT. The HDF5 file still stays outside
git, under the dataset directory, and is not downloaded until
separately approved.

### Dimension and padding

TurboVec requires a positive dimension divisible by 8.
VectorForge `TurboVecIndex::build` rejects any other width.
GloVe-100 has 100 dimensions, so the engine cannot ingest the
raw rows.

Zero-padding from 100 to 104 preserves the intended metric.
For vectors `v, q` in `R^100`, let
`pad(v) = (v_1, ..., v_100, 0, 0, 0, 0)`. Then:

- `pad(v) · pad(q) = v · q`
- `||pad(v)|| = ||v||`
- cosine of the padded pair equals cosine of the original pair

The four zero coordinates add nothing to the dot product or the
Euclidean norm. Dimension 104 is divisible by 8 and is below
TurboVec `MAX_DIM`.

### Normalization

Raw GloVe vectors are not unit length. Raw dot product is not
angular or cosine similarity. The authorized transform is:

1. Reject or skip a zero vector. Cosine is undefined at the
   origin.
2. L2-normalize each 100-d train and query vector.
3. Zero-pad to 104 dimensions.

After step 2, cosine equals dot product. After step 3, both
remain unchanged. Padding before normalization is also valid
here, because the padded zeros do not change the norm. The
recorded order is normalize, then pad.

Exact `f64` ground truth must use the same transformed 104-d
vectors, or the original 100-d cosine scores. Those rankings
match for non-zero vectors. The packaged full-dataset neighbour
lists are not valid for a 50,000-vector subset.

### Reproducible subset

After download approval, in the cloud:

1. Verify URL, byte count 485,413,888, and SHA-256 of the HDF5
   file. The checksum is recorded at download time; it was not
   computed here because the body was not fetched.
2. Read `train` and `test`. Confirm shapes, `distance=angular`
   and dimension 100.
3. Take the first 50,000 train rows and the first 100 test
   queries, unless a later note records a different documented
   slice.
4. Apply the normalize-and-pad transform.
5. Recompute exact top-10 and top-100 neighbours on the subset
   with sequential `f64` cosine or normalized dot product.
6. Encode and search with pinned upstream TurboVec, current
   internal TurboVec, the corrected adaptive collector, and
   canonical Method D.
7. Report recall, p50, p95, p99, throughput, memory, encoding
   time, candidate survival and storage.
8. Compare engines at matched recall, not only at identical
   candidate budgets. Sweep each engine's budget or Method D
   size to the same recall targets, then compare latency.

The cloud pipeline is
`benchmarks/advanced-search-phase7g/run_phase7j_glove.sh`.
It stops unless `PHASE7J_ALLOW_DATASET_DOWNLOAD=1`. After that
gate, a later authorized run downloads the HDF5, checks the
byte count, records SHA-256, extracts the first 50,000 train
rows and the first 100 test queries, then runs the release
harness in `PHASE7G_MODE=glove`.

That harness L2-normalizes each 100-d row, zero-pads to 104,
validates cosine against padded sequential `f64` dot product,
builds exact top-10 and top-100 ground truth on the subset,
then compares pinned upstream TurboVec, internal TurboVec, the
adaptive collector and canonical Method D after exact `f64`
rerank. Exact `f64` search is the authoritative baseline.
Each approximate engine is swept across candidate budgets.
The log then reports the cheapest budget that reaches recall
0.90, 0.95, 0.99 and 1.00. Recorded fields include latency,
throughput, RSS, encoding time, candidate survival and storage.

Local `PHASE7G_MODE=glove_check` validates the transform on
synthetic rows. It does not read the dataset.

## 4. Historical search

The validated cloud numbers stay:

```text
prepared Method D size=4000 recall=1.0000 p50=9.659 ms
storage-backed Method D size=4000 recall=1.0000 p50=34.782 ms
```

The targeted cloud profile is job `historical-profile`. It
runs the existing 50,000-vector near historical mode and
requires the `historical_profile` split of shortlist,
`read_direct_payloads` retrieval, and sequential scoring.
Integrity checks stay in place: each requested object is still
hashed. Canonical storage formats stay unchanged. This is
measurement, not another optimization phase.

Laptop Phase 7I profiles already showed retrieval dominating
local disk time. Those laptop numbers do not replace 9.659 ms
or 34.782 ms.

## 5. Cloud execution plan

Workflow: `.github/workflows/phase7j-cloud.yml`

Trigger: `workflow_dispatch` only. A push does not start it.
`allow_dataset_download` defaults to false.

Jobs, kept separate:

| Job | Purpose | Architecture |
| --- | --- | --- |
| `oracle-release` | Release collector oracle, including the 8,000-budget sweep | Any x86_64 runner |
| `avx512-preflight` | Planes, collector, adaptive, invalidation, latency, memory | AVX2, FMA, AVX-512F and AVX-512BW, else `not_executed` |
| `historical-profile` | Storage-backed retrieval split | Any runner |
| `glove-benchmark` | Download, validate, extract and score GloVe-100 | Any runner; download off by default |

Compatible jobs are not merged into one matrix, because an
AVX-512 miss must not cancel the oracle, historical or GloVe
results. No job lists `needs`.

The proposed 15 / 10 / 20 / 40 split was reviewed against the
Phase 7G-R wall time of 8 min 9 s. Ten minutes is tight for
AVX-512 if the assigned runner has the required features and
must compile the release harness. Twenty minutes is more than
the historical profile needs. The committed allocation is:

| Job | Timeout |
| --- | --- |
| `oracle-release` | 15 minutes |
| `avx512-preflight` | 15 minutes |
| `historical-profile` | 15 minutes |
| `glove-benchmark` | 40 minutes |

The combined maximum is 85 job-minutes, inside the 90-minute
cap.

Estimated duration on an `ubuntu-24.04` runner:

| Job | If the early stop fires | If the full path runs |
| --- | --- | --- |
| `oracle-release` | n/a | about 8 to 15 minutes |
| `avx512-preflight` | about 1 minute, no compile | about 8 to 15 minutes |
| `historical-profile` | n/a | about 8 to 15 minutes |
| `glove-benchmark` | about 1 minute, no download | about 15 to 35 minutes |

If all four jobs take the full path, expected consumption is
about 40 to 80 job-minutes, with a hard ceiling of 85. These
are planning estimates, not a bill. Paid compute stays blocked.
The maintainer must confirm that included allowance remains.

Dataset download: none for the first three jobs. GloVe-100 is
485,413,888 bytes and requires separate approval.

Expected artifacts: compact logs and environment text, well
under 10 MB per job. The GloVe HDF5, if later downloaded,
stays on the runner dataset directory and is not the default
artifact.

Mandatory validation:

- Oracle job prints `oracle_release=passed`.
- AVX-512 job prints either `stop,reason=avx512_unavailable`
  or `avx512_preflight complete` with planes markers.
- Historical job prints `historical_profile` and the preserved
  Method D rows.
- GloVe job prints `download=not_authorized` unless download
  was separately approved. After an authorized download it
  prints `glove_bench complete` and the matched-recall rows.

Early termination:

- Missing AVX2, FMA, AVX-512F or AVX-512BW: record
  `not_executed`, stop that job, do not retry.
- Dataset download not authorized: stop the GloVe job.
- Dataset size mismatch: fail that job, do not substitute
  another file.
- No automatic retry of any job.

## 6. Outstanding release blockers

- Native AVX-512 planes validation is untested.
- Real embeddings are unscored.
- Historical near-duplicate recall at budget 500 is low.
- Storage-backed historical Method D is above 10 ms at size
  4,000 on the accepted cloud run.
- The SIMD exclusion bound is not rounded outward.
- Collector, AVX2, scalar fallback, persistence, memory,
  unsafe-code and attribution checks remain release blockers
  until a release review says otherwise.
- Production defaults are unchanged.

This checkpoint stops at billing authorization. Dispatch needs
explicit authorization and a manual confirmation of remaining
included Actions allowance and spending protection. Dataset
download needs a separate approval. The earlier billing API
stop stands: the current token lacks the `user` scope, and that
scope is not refreshed here.
