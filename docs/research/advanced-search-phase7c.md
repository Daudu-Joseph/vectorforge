# Advanced search research, Phase 7C checkpoint

This note records the Phase 7C SIMD scoring checkpoint. It is not a
production change, a safety sign-off, or a release. Default VectorForge
search behaviour is unchanged. Production 4-bit TurboVec kernels, packed
storage, and candidate budgets were left as they were.

Phase 7B was committed locally as
`ff3e043190df1460e31e29408fc2de42fc195fff` on
`research/advanced-search-20261218`. Phase 7A remains
`8c64d827fce4986a6b90a9c4dab0a736d6dcce97`. The Phase 6 checkpoint remains
`d0f31b10ef6f5e40e476d9bc4f64ff7dea3a99cf`.

The isolated harness is `benchmarks/advanced-search-phase7c`. Local
outputs are under `[local path redacted]`. The laptop is an Intel
i7-10510U with AVX2 and without AVX-512, rustc 1.100.1. Cloud outputs
from run `50240790313` are under `[local path redacted]`.

## 1. Root cause of the existing 4-bit SIMD ranking loss

On this AVX2 host, production 4-bit search and a reconstruction of the
uint8 query lookup-table scorer returned the same ranking. Clustered
4,096 × 768, 8 queries:

| Scorer | Compressed top-10 | Budget 50 survival | Mean abs score error |
| --- | ---: | ---: | ---: |
| Production SIMD | 0.3000 | 0.7250 | 0.622 |
| uint8 LUT reconstruction | 0.3000 | 0.7250 | 0.622 |
| Faithful f32 codes | 0.9625 | 1.0000 | 0.013 |
| f32 LUT, no uint8 rounding | 0.9625 | 1.0000 | 0.013 |
| int8 query and int8 codebook | 0.9125 | 1.0000 | 0.754 |
| f64 accumulation of f32 products | 0.9625 | 1.0000 | 0.013 |

The production SIMD scores matched the uint8 LUT reconstruction to a
maximum absolute difference of 0.001038. They did not match the
permute-dot int8 reconstruction. Near-identical 4,096 showed the same
split: SIMD and uint8 LUT top-10 recall 0.2000, faithful f32 0.8875.

The ranking loss is therefore the 7-bit query-table quantization used by
the fast kernel: each nibble sub-table is shifted by its minimum, scaled
so the largest span maps to 127, and rounded to `u8`. The packed 4-bit
codes themselves are not the cause. Float lookup tables, f32 codebook
scoring, and f64 accumulation all recovered the faithful ranking.
Integer accumulation width is not the measured cause. Length
renormalization remains necessary, as Phase 7B already showed.

A small kernel correction is not enough if the kernel keeps 7-bit
tables. The useful correction is faithful f32 scoring of the same packed
codes.

## 2. Faithful 4-bit SIMD

The isolated AVX2 scorer unpacks the existing 4-bit codes, gathers f32
centroids, and accumulates `query * centroid` with FMA. Query even/odd
coordinates are prepared once per query. The scalar packed scorer is the
reference. On 4,096 × 768 the AVX2 scores matched the scalar packed
scorer within 0.000428 and matched `tv4f32` exactly in the scalar path.

Local 50,000 × 768 clustered, 8 held-out queries, scan only:

| Scorer | Compressed top-10 | Budget 50 | Budget 200 | Budget 500 | Scan p50 ms | Packed bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Production 4-bit SIMD | 0.2125 | 0.5125 | 0.8250 | 0.9500 | 8.2 | 19,400,000 |
| Faithful 4-bit AVX2 | 0.7625 | 1.0000 | 1.0000 | 1.0000 | 22.7 | 19,400,000 |
| Faithful 4-bit scalar | 0.7625 | 1.0000 | 1.0000 | 1.0000 | 290.5 | 19,400,000 |

Faithful 4-bit SIMD recovered clustered ranking at the same packed
storage. On this laptop sample it missed the 10 ms median scan target.
These 8-query figures are diagnostic. They are not the 24-query Phase 7B
sample.

## 3. Packed 8-bit and 5-bit SIMD

8-bit codes are stored as one byte per coordinate. 5-bit codes are
packed 8 coordinates into 5 bytes and unpacked into a reusable 8-byte
block. Neither kernel retains an f32 reconstruction matrix. The scalar
encoder still holds unpacked codes during the research run; that
retained cost is reported separately from packed bytes.

Local 50,000 × 768 clustered, 8 queries:

| Scorer | Compressed top-10 | Budget 50 | Scan p50 ms | Packed bytes |
| --- | ---: | ---: | ---: | ---: |
| sq5 scalar | 0.8250 | 1.0000 | 51.1 | 24,200,000 |
| sq5 AVX2 | 0.8250 | 1.0000 | 28.6 | 24,200,000 |
| sq6 scalar | 0.9250 | 1.0000 | 53.7 | 29,000,000 |
| sq8 scalar | 0.9250 | 1.0000 | 68.6 | 38,600,000 |
| sq8 AVX2 | 0.9250 | 1.0000 | 30.7 | 38,600,000 |

On this 8-query sample, 5-bit and 8-bit SIMD both kept every true
clustered neighbour inside budget 50. 8-bit used more storage and was
not faster than faithful 4-bit SIMD. A dedicated 6-bit SIMD kernel was
not written; scalar 6-bit remains the control.

4,096 parity: AVX2 versus scalar max abs difference 0.000610 at 5 bits
and 0.000854 at 8 bits. Scalar packed scores matched the Phase 7B
scalar indexes exactly.

## 4. Near-identical and historical findings

Local 4,096 near-identical, 8 queries: production SIMD top-10 0.2000 and
budget-50 survival 0.2000. Faithful 4-bit AVX2 top-10 0.8875 and
budget-50 survival 1.0000. Higher bits did not monotonically raise
compressed top-10 recall: sq5 0.9250, sq6 0.9500, sq8 0.9125. Ranking
near ties is sensitive to small score changes, which is why extra bits
do not always improve top-10 order even when candidate survival is
already complete.

Local 4,096 historical v1, 5% first-coordinate replacement, budget 500:
independent, shared prepared, and shared disk 4-bit search all reached
recall 1.0000 on both clustered and near fixtures. Faithful 4-bit and
8-bit AVX2 also reached 1.0000. Shared disk p50 was 23.9 ms clustered
and 34.3 ms near, against independent 2.9 ms and 3.9 ms. The shared
path still scores a union generation under a membership mask and then
reranks. That overhead remains.

The 50,000 near-identical and historical matrices were reserved for the
authorized cloud job.

## 5. QJL correctness review

TurboQuant Algorithm 2 stores MSE codes, QJL signs of the residual, and
`gamma = ||r||`. The estimator is
`<y, x_hat_mse> + gamma * <y, Q_qjl^{-1}(Q_qjl(r))>`, with
`Q_qjl^{-1}(z) = sqrt(pi/2)/d * S^T z`.

The Phase 7B prototype normalizes the residual before the sign sketch.
That does not change the signs, because `sign(S r) = sign(S r / ||r||)`
for `||r|| > 0`. The score then multiplies by `gamma` and
`sqrt(pi/2)/d`, which matches the paper reconstruction. The prototype
does not apply RaBitQ length renormalization; it uses `||v|| * (...)`.
That is a scoring-policy difference from TurboVec, not a sign-sketch
error.

A local 4,096 clustered pair had exact score 779.104, MSE reconstruction
771.319, true residual contribution 7.785, and QJL score 779.964. One
pair can look close. Ranking did not: clustered compressed top-10
recall was 0.0000, budget-50 survival 0.1250. Near-identical top-10
recall was 0.1000. The paper's unbiasedness is an expectation over the
sketch randomness. Lemma 4 bounds variance by `(pi/(2d)) ||y||^2` for a
unit residual, then the residual contribution is scaled by `gamma`. On
these small-margin fixtures that variance is large enough to scramble
nearest-neighbour order. No credible ranking correction was found.
QJL stays out of the expensive cloud matrix except for a 4,096
correctness check.

## 6. What is implemented, and what is not

Implemented, isolated, and rebuildable:

- Component diagnosis of the 4-bit SIMD ranking loss.
- Faithful 4-bit AVX2 scoring of the existing packed codes.
- Packed 5-bit and 8-bit AVX2 scorers with scalar fallbacks.
- Local parity, 4,096 benches, one 50,000 clustered diagnostic, local
  historical and QJL checks.
- One authorized GitHub Actions matrix on commit
  `2b4e2b2261581fe3af76cda366cae280711cdab3`.

Not implemented:

- Production integration of any new scorer.
- A 6-bit SIMD kernel.
- Isolated AVX-512 research kernels. The research scorers used AVX2
  even on the cloud runner.
- External pinned TurboVec matched timings on the cloud runner.
- Real text-embedding fixtures.
- End-to-end bench latency, concurrent throughput, and peak RSS.

Unsafe AVX2 code lives only in the research harness. Each kernel
requires runtime `avx2` and `fma` detection, length checks, unaligned
loads, and a scalar fallback. Clippy is not a soundness proof. The
production unsafe-code audit remains outstanding.

## 7. Cloud job

One focused GitHub Actions job ran:
`.github/workflows/phase7c-cloud.yml`, run `50240790313`, standard
`ubuntu-24.04`, commit `2b4e2b2261581fe3af76cda366cae280711cdab3`.
The job succeeded. Artifact `phase7c-cloud-results` contains
`environment.txt`, `measurements.log`, and `source-sha256.txt`. The
log ends with `complete`. No `stop,reason=internal_deadline` line
appears. Remaining time at the last step was 5908 s of the 6000 s
internal cutoff.

Runner: Intel Xeon 6975P-C, 2 vCPU, 1 core / 2 threads, 7,962,880 kB
RAM, KVM, rustc 1.100.1. Flags include AVX2, FMA, AVX-512F/BW/VL/VBMI/
VNNI, and GFNI. The research harness still reported `kernel=Avx2`.

Job wall time was about 2 min 38 s. Compile took 43.11 s. The matrix
ran from 06:33:22Z to 06:34:56Z, about 94 s. Each 50,000 fixture took
about 14 s. The earlier 40–80 minute estimate used laptop scalar scan
times and a slower host. On this Xeon, scalar 4-bit f32 scan p50 was
88.9 ms, SIMD scans were 5–16 ms, and QJL ran only on 4,096 rows.

### Matrix completeness

Executed, in order: parity-4096; diagnose-clustered-4096; bench-50000
for clustered, near, spread, duplicates, and magnitudes; historical
clustered and near at 50,000; qjl-clustered-4096; `complete`.

The planned cloud script ran in full. Relative to the original Phase
7C brief, these items were never in that script: external TurboVec,
6-bit SIMD, near-identical 4,096 diagnosis, QJL on 50,000 or near
fixtures, peak memory, concurrent throughput, and end-to-end bench
latency with exact rerank. Bench `scan_p50_ms` times the compressed
scan only. Historical p50 times include candidate generation and exact
`f64` rerank.

### Cloud diagnosis, 4,096 clustered, 8 queries

On this AVX-512 runner, production 4-bit SIMD top-10 recall was 0.9125
and matched the int8 query / int8 codebook reconstruction
(`i8_q_i8_c_vs_simd_max_abs=0.000061`). The uint8 LUT reconstruction
still scored top-10 0.3000. Faithful f32 scoring remained 0.9625. The
laptop AVX2 uint8-LUT diagnosis therefore does not describe this
runner's production kernel.

Parity at 4,096 matched the laptop: AVX2 versus scalar max abs
0.000427 at 4 bits, 0.000610 at 5 bits, and 0.000854 at 8 bits.

### Cloud 50,000 × 768, 24 queries, scan only

Packed bytes: 4-bit 19,400,000; 5-bit 24,200,000; 6-bit 29,000,000;
8-bit 38,600,000. Sequential scan throughput below is `1000 / scan_p50`
and was not printed by the harness.

Clustered:

| Scorer | Top-10 | Budget 50 | Budget 200 | Budget 500 | Scan p50 ms | Derived qps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tv4 SIMD | 0.7333 | 0.9583 | 0.9583 | 0.9625 | 5.151 | 194 |
| tv4 f32 scalar | 0.7625 | 0.9583 | 0.9583 | 0.9667 | 88.904 | 11 |
| tv4 AVX2 f32 | 0.7625 | 0.9583 | 0.9583 | 0.9667 | 9.520 | 105 |
| sq5 AVX2 | 0.8208 | 0.9583 | 0.9792 | 0.9917 | 16.072 | 62 |
| sq6 scalar | 0.8917 | 0.9708 | 0.9792 | 0.9917 | 23.969 | 42 |
| sq8 AVX2 | 0.9292 | 0.9917 | 1.0000 | 1.0000 | 14.318 | 70 |

Near-identical budget 500: tv4 SIMD 0.9625 at 5.317 ms; tv4 AVX2 f32
0.9625 at 9.136 ms; sq5 AVX2 0.9667 at 16.062 ms; sq8 AVX2 0.9792 at
11.206 ms. sq8 AVX2 first reached 0.9917 at budget 1,000. No tested
scorer reached 0.99 on near-identical vectors at budgets 200–500.

Spread, duplicates, and magnitudes kept budget-50 survival 1.0000 for
every listed scorer. The duplicates fixture encoded all 50,000 rows.

### Historical 50,000 v1, budget 500, end-to-end

Clustered: independent, shared prepared, and shared disk production
4-bit recall 0.7292, p50 2.797 / 8.794 / 10.464 ms. Faithful 4-bit
AVX2 0.9667 at 10.091 ms. 8-bit AVX2 1.0000 at 16.696 ms.

Near: production 4-bit 0.9625 on all three paths, p50 2.847 / 9.251 /
10.718 ms. Faithful 4-bit 0.9625 at 10.320 ms. 8-bit AVX2 0.9833 at
16.063 ms.

This runner meets the 4-bit planes dispatch conditions: AVX-512
VBMI/VNNI/BW/F and 50,000 vectors. Historical production search asks
TurboVec for 500 candidates. The bench production ranking asked for
all 50,000 scores. The harness did not log whether planes ran, and it
did not repeat historical search with planes disabled. The clustered
historical drop from exhaustive ranking 0.9625 and faithful 4-bit
0.9667 to production 0.7292 is therefore an observed path difference,
with staged planes as the leading unconfirmed cause.

### Combined 99% recall and sub-10 ms

No challenging 50,000 clustered or near-identical implementation
achieved both 99% recall@10 and sub-10 ms end-to-end latency. The
easy fixtures reached 99% at budget 50 with production scan p50 under
10 ms, but those bench timings exclude rerank. Historical independent
4-bit search was under 10 ms and missed 99% on both clustered and
near v1.

### QJL, 4,096 clustered

One pair: exact 779.104, reconstruction 771.319, true residual 7.785,
QJL 779.964. Ranking: top-10 0.0000, budget 50 survival 0.1250.
Encode 1,345 ms. Packed bytes 4,358,144.

## 8. Recommendation

Do not change production defaults. Do not launch another cloud job
from this review.

On this AVX-512 runner, production 4-bit SIMD already ranks close to
faithful f32 when the harness scores the whole index: clustered
budget-500 recall 0.9625 against 0.9667. Faithful 4-bit AVX2 scan p50
was 9.520 ms and still missed 99% at budget 500. Packed 5-bit and
8-bit SIMD reached 0.9917 clustered recall and missed 10 ms.

The next highest-value algorithmic work is packed 8-bit SIMD scan
speed, because 8-bit is the representation that reached 0.9917 at
budget 50 and 1.0000 at budget 200 on clustered 50,000. That work
should keep exact `f64` rerank in the timed path. Near-identical
recall at budgets 200–500 remains below 99% for every tested scorer.

A separate production-path check is still needed before any default
change: historical clustered recall 0.7292 on this runner, against
0.9042 on the laptop Phase 7B run, needs a planes-on versus planes-off
comparison. That check is diagnostic. It is not authorized here.

Do not claim superiority over external TurboVec. No matched external
cloud comparison has been run in this checkpoint.
