# Advanced search research, Phase 7A checkpoint

This note records the first Phase 7A research checkpoint. It is not a
production change, a safety sign-off, or a release. Default VectorForge
search behaviour is unchanged. The isolated branch is
`research/advanced-search-20261218`, created from
`d0f31b10ef6f5e40e476d9bc4f64ff7dea3a99cf`.

Local diagnostic outputs are under `[local path redacted]`. They are
not a substitute for a later matched cloud run.

## 1. Literature and upstream implementation

### Sources

- Zandieh, Daliri, Hadian, Mirrokni. [*TurboQuant: Online Vector
  Quantization with Near-optimal Distortion Rate*](https://arxiv.org/abs/2504.19874),
  28 April 2025. ICLR 2026.
- Zandieh, Daliri, Han. [*QJL: 1-Bit Quantized JL Transform for KV Cache
  Quantization with Zero Overhead*](https://arxiv.org/abs/2406.03482).
- Gao, Long. [*RaBitQ: Quantizing High-Dimensional Vectors with a
  Theoretical Error Bound for Approximate Nearest Neighbor Search*](https://arxiv.org/abs/2405.12497).
  SIGMOD 2024.
- Gao, Long. [*Practical and Asymptotically Optimal Quantization of
  High-Dimensional Vectors*](https://arxiv.org/abs/2409.09913).
- Pinned TurboVec 1.1.2 at
  `c3b043b992290ff223b903046af7f6683768241c`, internally copied to
  `crates/turbovec`. Upstream `docs/how-it-works.md`, `docs/api.md`,
  and `CHANGELOG.md` through 1.1.2.

### Mathematical assumptions in the paper

TurboQuant assumes a randomized orthogonal rotation of a worst-case
vector. After rotation, each coordinate of a unit vector follows a Beta
law that concentrates near `N(0, 1/d)` in high dimension, and distinct
coordinates become nearly independent. That is what licenses independent
Lloyd-Max scalar quantization.

`TurboQuant_mse` minimises reconstruction MSE. The paper states that this
estimator is biased for inner products. `TurboQuant_prod` therefore spends
`b-1` bits on the MSE quantizer and one bit on a QJL sketch of the
residual, producing an unbiased inner-product estimator. Unbiasedness is
an expectation over the quantizer randomness. It is not a guarantee that
top-k ranking improves.

The paper's nearest-neighbour experiments use DBpedia OpenAI embeddings
and GloVe, and report recall of the true top inner-product result inside
the approximate top-k. Those corpora are not the Phase 5 clustered
fixture.

### What the pinned engine already implements

TurboVec is a TurboQuant-derived engine. It is not a line-by-line
implementation of `TurboQuant_prod`.

Already present in the pinned 1.1.2 tree:

- Random block-Hadamard rotation and stored vector norms.
- 2-, 3-, and 4-bit Lloyd-Max scalar quantization of rotated coordinates.
- Optional TQ+ per-coordinate shift and scale (`calibrate`).
- RaBitQ-style length renormalization: stored scale
  `||v|| / <u_rot, x_hat>`.
- SIMD nibble-LUT scoring, with AVX-512 / AVX2 / NEON dispatch.
- Optional staged 2-bit and 4-bit search on indexes of at least 32,768
  vectors, using separate bit planes, a shortlist, lower-plane ranking,
  and an exact compressed rescore of a smaller set.
- Allowlist / bitmask filtered search.
- The 1.1.2 centred sign-plane query for bunched, calibrated corpora.

Not present in the pinned engine:

- QJL residual correction from the TurboQuant paper.
- Stored reconstruction-error norms or certified score bounds.
- Adaptive, query-dependent candidate budgets.
- VectorForge historical membership, ContentId reuse, or cross-version
  score reuse. Those live above the engine.

VectorForge currently builds an uncalibrated 4-bit index and asks the
engine for `max(k, budget)` compressed candidates, then reranks those
candidates with exact `f64` scores.

### Staged 4-bit widths, when that path is active

For a 4-bit request of `k` compressed results:

- sign-plane shortlist `max(256, 20k)` if `k < 64`, else `max(256, 16k)`
- first lower-plane ranking keeps `max(256, 6k)`
- exact compressed rescore keeps `max(64, 1.5k)`
- the caller then receives the best `k`

VectorForge passes the candidate budget as that `k`. At budget 200 the
engine would shortlist 3,200 slots, keep 1,200, rescore 300, and return
200. Those stages exist only when the planes layout is active.

On x86 the planes layout requires AVX-512 VBMI, VNNI, BW, and F. The
Phase 5 cloud runner was an AMD EPYC 7763 with AVX2 and without AVX-512.
This local laptop is an Intel i7-10510U, also AVX2 without AVX-512.
Neither machine takes the staged planes path. The Phase 5 clustered
recall loss was measured on the whole-index compressed scan.

## 2. Candidate-selection pipeline

VectorForge independent search:

1. Validate the query in `O(d)`.
2. Ask TurboVec for `budget` compressed candidates.
3. Map those slots back to logical ids.
4. Rescore the candidates with VectorForge `f64` dots.
5. Return the exact top-k among that candidate set.

Shared historical search inserts a membership mask before step 2 and
reranks from disk payloads or a prepared collection. Phase 5 already
showed that independent, shared-disk, and shared-prepared clustered
recall matched, and that returned exact score bits matched the oracle.
This checkpoint therefore continues to treat membership filtering and
exact reranking as non-causes of the clustered recall loss.

On an AVX2 host the compressed stage is a whole-index scan of the 4-bit
codes. A true neighbour is lost only when its compressed rank is worse
than the candidate budget. Exact reranking then recovers every true
neighbour that survived into that budget: in every local 50K × 768 cell,
candidate recall, rerank recall, and VectorForge recall were identical.

Research instrumentation lives behind the off-by-default
`research-trace` feature. It copies stage slot lists only after a caller
arms the collector. Untraced and traced searches returned identical ids
and score bits in every diagnostic run.

## 3. Quantization versus pruning

The isolation used four rankings on the same vectors, queries, and
`Metric::Dot` oracle:

- A. Exhaustive canonical `f64` scoring.
- B. Exhaustive scoring of the 4-bit representation, requesting every
  unique slot so no budget cut is applied.
- C. The engine's ordinary compressed top-`budget` list.
- D. That list after VectorForge exact reranking.

On this AVX2 host, C is the whole-index compressed scan truncated to the
budget. B versus C therefore isolates the budget cut. D versus C
isolates reranking. A versus B isolates quantization.

Local 50,000 × 768 results, uncalibrated 4-bit, recall@10:

| Fixture | Queries | B exhaustive compressed top-10 | Budget 200 survival | Budget 500 | Budget 1000 | Budget 2000 | Budget 5000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | 12 | 0.200 | 0.767 | 0.883 | 0.933 | 0.992 | 1.000 |
| near-identical | 8 | 0.025 | 0.888 | 0.888 | 0.888 | 0.988 | 1.000 |
| spread | 8 | 0.713 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| varying magnitudes | 8 | 0.813 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| duplicate-heavy | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Clustered exact top-10 margin averaged 0.049. Mean absolute compressed
score error on those true neighbours was 0.563. The error is small
relative to the scores themselves (mean relative error 0.0016) and large
relative to the neighbour margin. That is enough to push true neighbours
far down the compressed ranking: mean true-neighbour compressed rank
209, worst rank 2,193. Query 8 recovered none of its exact top-10 inside
the compressed top-10, and its worst true neighbour sat at rank 2,193.

Near-identical vectors are harsher. Exact top-10 margin averaged 0.0066.
Budgets 200, 500, and 1,000 all stopped at 0.888 because a tail of true
neighbours remained between ranks 1,000 and 2,777.

Spread, magnitude, and duplicate-heavy workloads kept every true
neighbour inside budget 50, even though spread compressed top-10 recall
was only 0.713. Exact reranking repairs order inside the candidate set.
It cannot recover a neighbour the compressed ranking placed outside the
budget.

TQ+ calibration is already in the engine and unused by VectorForge. On
the same clustered queries it made ranking worse: exhaustive compressed
top-10 recall 0.125, budget-200 survival 0.442, budget-500 survival
0.625. Calibration is not the first remedy for this fixture.

Primary local cause: 4-bit score distortion relative to a small
clustered margin, followed by a fixed candidate-budget cut. Early
bit-plane pruning was not in the measured path. Insufficient budget is
the mechanism that turns rank distortion into lost recall. Approximate
score transformation is the source of that rank distortion. Exact
reranking is not the source.

## 4. Recall-versus-budget curves

Clustered 50K × 768, 12 queries, uncalibrated, AVX2 whole-index scan:

| Budget | True-neighbour survival / VectorForge recall@10 |
| ---: | ---: |
| 50 | 0.467 |
| 100 | 0.658 |
| 200 | 0.767 |
| 500 | 0.883 |
| 1,000 | 0.933 |
| 2,000 | 0.992 |
| 5,000 | 1.000 |

Phase 5 cloud clustered recall at budgets 200 / 500 / 1,000 was
0.728 / 0.904 / 0.970 on 50 queries. The local 12-query curve is the
same shape. Budget 1,000 still misses 0.99. Budget 2,000 reaches 0.992
on this local sample and still leaves one true neighbour outside the
set.

A 4,096-row clustered smoke test, below the 32,768 planes threshold even
on AVX-512, already showed the same pattern: exhaustive compressed
top-10 recall 0.300, budget-200 survival 1.000, worst true rank 148.
The 50K index is harder because more distractors can outrank a true
neighbour under the same distortion.

## 5. Per-stage performance

These local timings are diagnostic. The laptop is an i7-10510U with
8 logical processors. Repeated 50K clustered runs moved by several
milliseconds, and one budget-200 VectorForge p95 reached 32 ms. They
are not a matched replacement for the Phase 5 cloud figures.

On the AVX2 path there is no separate sign-plane, mid-list, or rescore
stage. Trace shortlist time was 0. The compressed search is one scan.
Raising the returned budget still raises latency because the top-k heap
and the later exact rerank grow with the budget.

Indicative local VectorForge p50 on the first 50K clustered pass:

| Budget | VectorForge p50 |
| ---: | ---: |
| 200 | 4.0 ms |
| 500 | 7.0 ms |
| 1,000 | 14.7 ms |
| 2,000 | 30.3 ms |
| 5,000 | 49.3 ms |

Budget 2,000 approached 99% recall on this sample and missed the 10 ms
median target. Budget 500 stayed nearer the latency target and missed
the recall target.

Shared historical search remains slower than independent prepared
search. Local clustered v1, budget 200, first pass: independent
2.8 ms p50, shared prepared 18.4 ms, shared disk 28.1 ms. Spread v1:
independent 3.4 ms, shared prepared 20.7 ms, shared disk 32.6 ms.
Recall matched across independent and shared prepared search. The
shared path scores a union generation under a membership mask and then
reranks. That extra work is still the first historical-efficiency
suspect. It was not the cause of the clustered recall loss.

Exact `Collection::search` on 50K × 768 took about 168–230 ms per query
locally. Encoding the uncalibrated clustered index took about 0.5–0.6 s.

The historical harness test
`historical_search_matches_the_hand_ranking_and_the_snapshot` finished
in this session as part of a 25.5 s `cargo test` invocation that also
compiled. The Phase 6 7,195 s wall time did not reproduce. The anomaly
remains unexplained and should be timed again on the next full default
suite.

## 6. Root causes

1. On the hardware that produced the Phase 5 clustered numbers, and on
   this laptop, 4-bit search is a whole-index compressed scan. Staged
   bit-plane pruning did not cause those recall figures.
2. Clustered and near-identical workloads have exact top-10 margins
   smaller than the 4-bit score error. True neighbours therefore receive
   compressed ranks of hundreds or thousands.
3. A fixed budget then drops every true neighbour whose compressed rank
   exceeds that budget. Exact reranking recovers the survivors and
   cannot invent the missing ones.
4. Spread, magnitude, and duplicate-heavy workloads keep true neighbours
   inside a small budget, so reranking restores 100% recall@10.
5. Shared historical latency is a separate efficiency problem. It did
   not change clustered recall.

## 7. Ranked optimization opportunities

1. Improve 4-bit compressed ranking on small-margin workloads so true
   neighbours move inside a latency-feasible budget. This attacks the
   measured cause.
2. Keep the current representation as the baseline and test higher
   compressed fidelity at a measured memory and encode cost: selective
   higher-precision refinement, mixed precision, or a residual term.
   Do not assume QJL's unbiased estimator improves top-k recall.
3. Query-dependent budgets or score-margin expansion, using held-out
   queries. Useful only after ranking quality is measured. A larger
   fixed budget already buys recall and spends latency.
4. Reconstruction-error bounds for selective exact scoring. First
   measure whether the bounds are tight enough to beat a plain larger
   budget. Do not claim certified exactness without a complete proof
   over rotation, scaling, rounding, and every eligible vector.
5. AVX-512 staged-search survival, on a runner that actually enables
   planes. This is a compatibility and latency question. It is not the
   explanation of the Phase 5 AVX2 recall numbers.
6. Shared-generation mask and union-scan cost, after the candidate
   ranking problem is understood.
7. TQ+ calibration as a default. The clustered measurement moved the
   wrong way.
8. Adaptive early pruning. There is no local evidence that pruning is
   the current recall bottleneck, and the Phase 5 runner never entered
   that path.

## 8. Recommended first algorithmic modification

Do not change production search yet.

The first algorithmic experiment, after this checkpoint is accepted,
should keep the current 4-bit encoding as the baseline and measure
whether a higher-fidelity compressed score reduces the exhaustive rank
of true clustered and near-identical neighbours. The success metric is
the budget needed to keep those neighbours, and the latency of that
budget. The experiment should use calibration and held-out queries, and
it should not combine a representation change with a budget-policy
change.

Widening the default budget to 2,000 is a measurement control, not the
recommended production change: it approached 99% recall locally and
missed the 10 ms target.

## 9. Safety and compatibility

- Default search is unchanged. `research-trace` is off unless a
  diagnostic binary enables it.
- No canonical format change, no new production dependency, no HNSW
- VectorForge still adds no `unsafe`. The internal TurboVec crate still
  contains the Phase 6 unsafe surface: SIMD dispatch, `MaybeUninit`
  encoding, unchecked indexing, raw copies, CRC, and the Unix warning
  hook transmute. Clippy still does not prove that surface sound.
- The research collector uses a mutex and copies slot ids. It is not a
  production search path.
- Planes search is architecture- and CPU-feature-dependent. Any later
  recall claim must record AVX-512 flags. An AVX2 result and an
  AVX-512 result are different pipelines.
- Existing corruption tests were not weakened. The full upstream
  corruption suite was not rerun for this diagnostic checkpoint.
- `cargo fmt -p vectorforge -- --check` passed. The default
  `vectorforge` library rebuilt with the internal crate.

## 10. Focused cloud benchmark plan

Do not launch this plan until it is authorized.

Use one AVX2 runner matching Phase 5 and one AVX-512 runner, and record
CPU flags, thread count, rustc, and commit. Keep the Phase 5 fixtures
and seeds. Compare the pinned external TurboVec, the Phase 6 internal
checkpoint, and this research branch with tracing disarmed.

Measure, for 50K × 768 spread, clustered, near-identical, duplicate-heavy,
and magnitude fixtures, and for two historical versions with 5%
replacement:

- exhaustive compressed true-neighbour ranks
- recall@10 at budgets 50, 100, 200, 500, 1,000, 2,000, and 5,000
- candidate survival by stage on the AVX-512 runner, with
  `TURBOVEC_4BIT_PLANES=0` as the whole-index control
- p50, p95, and p99 latency, throughput, encode time, and compressed
  bytes
- independent prepared, shared prepared, and shared disk paths
- exact score-bit identity against the canonical oracle

Hold out a second query seed before any later adaptive-budget
experiment. Do not combine representation, budget, and historical-mask
changes in the first cloud job.

## What this checkpoint does not claim

The 99% recall and sub-10 ms targets remain experimental. Local 12-query
curves are diagnostic. No certified error bound was implemented. No
production search behaviour was changed.
