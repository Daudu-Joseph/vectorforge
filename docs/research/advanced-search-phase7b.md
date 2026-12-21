# Advanced search research, Phase 7B checkpoint

This note records the Phase 7B higher-fidelity compressed-search
checkpoint. It is not a production change, a safety sign-off, or a
release. Default VectorForge search behaviour is unchanged. Production
defaults, canonical storage formats, and the pinned 4-bit TurboVec
engine were left as they were.

Phase 7A was committed locally as
`8c64d827fce4986a6b90a9c4dab0a736d6dcce97` on
`research/advanced-search-20261218`. The Phase 6 integration checkpoint
`d0f31b10ef6f5e40e476d9bc4f64ff7dea3a99cf` remains on
`integrate/internal-turbovec-20261218`.

Local diagnostic outputs are under `[local path redacted]`. They are
not a substitute for a later matched cloud run. The host is an Intel
i7-10510U with AVX2 and without AVX-512, rustc 1.100.1, 16 GB RAM.

## 1. What was measured

The isolated harness is `benchmarks/advanced-search-phase7b`. It keeps
the Phase 7A fixtures and seeds, the canonical `f64` exact oracle, and
the uncalibrated production 4-bit engine. Held-out queries were expanded
to 24, with 8 separate calibration queries used only to choose the
refinement shortlist.

Representations:

- `tv4`: production 4-bit AVX2 SIMD ranking.
- `tv4f32`: the same packed 4-bit codes, scored in scalar `f32` with
  the stored RaBitQ-style scale.
- `tv4recon`: the same 4-bit codes, scored as `||v|| * <q_rot, x_hat>`
  without length renormalization.
- `sq4`, `sq5`, `sq6`, `sq8`: isolated scalar Lloyd-Max indexes at 4, 5,
  6, and 8 bits, with the same rotation and length renormalization.
- `qjl3`, `qjl4`: isolated 3-bit or 4-bit base plus a 1-bit QJL residual.

QJL was measured on clustered and near-identical 50K × 768 workloads.
Spread, duplicate-heavy, and magnitude fixtures skipped QJL after those
two difficult workloads already showed that the residual estimator
destroyed ranking.

Candidate budgets were 50, 100, 200, 500, 1,000, 2,000, and 5,000.
Budgets 2,000 and 5,000 remain high-recall controls.

## 2. Higher-bit scalar quantization

The practical extension is to keep the existing TurboQuant pipeline and
only widen the scalar codebook: rotate, Lloyd-Max quantize each
coordinate, store a RaBitQ-style scale `||v|| / <u_rot, x_hat>`, then
score `scale * <q_rot, x_hat>`. Production TurboVec still accepts only
2, 3, and 4 bits. The research encoder lives outside that crate and
uses safe Rust.

A 4-bit scalar reference was required before any higher-bit claim.
On the 4,096-row clustered smoke test, production SIMD top-10 recall was
0.300, while scalar `f32` scoring of those same packed codes reached
0.9625. Length renormalization is required: `tv4recon` ranked worse than
both. The AVX2 SIMD kernel, not the 4-bit codes alone, is a large part
of the current ranking loss.

Local 50,000 × 768 clustered, 24 held-out queries, reranked recall@10:

| Representation | Compressed top-10 | Budget 200 | Budget 500 | Budget 2,000 | Packed bytes | Encode ms | Scan p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tv4 | 0.1917 | 0.7875 | 0.9042 | 0.9958 | 19,400,000 | 823 | 12.7 |
| tv4f32 | 0.7625 | 0.9583 | 0.9667 | 0.9958 | 19,400,000 | 823 | 309 |
| sq4 | 0.7125 | 0.9583 | 0.9625 | 0.9958 | 19,400,000 | 1,662 | 96 |
| sq5 | 0.8208 | 0.9792 | 0.9917 | 1.0000 | 24,200,000 | 2,104 | 96 |
| sq6 | 0.8917 | 0.9792 | 0.9917 | 1.0000 | 29,000,000 | 3,114 | 100 |
| sq8 | 0.9292 | 1.0000 | 1.0000 | 1.0000 | 38,600,000 | 6,591 | 91 |

Clustered true-neighbour ranks:

| Representation | p50 rank | p95 rank | max rank | mean abs score error |
| --- | ---: | ---: | ---: | ---: |
| tv4 | 50 | 819 | 2,193 | 0.509 |
| tv4f32 | 5 | 20 | 2,183 | 0.0145 |
| sq5 | 5 | 21 | 1,820 | 0.0071 |
| sq6 | 5 | 12 | 1,178 | 0.0045 |
| sq8 | 5 | 10 | 138 | 0.0029 |

On clustered vectors, 5-bit is the smallest tested width that reached
0.9917 at budget 500. 8-bit is the only width that collapsed the rank
tail: budget 50 already reached 0.9917, and budget 200 reached 1.000.

Near-identical 50K × 768 is harder. Exact margins are smaller, and a
few true neighbours remain far down the compressed list even at 8 bits:

| Representation | Compressed top-10 | Budget 200 | Budget 500 | Budget 1,000 | Budget 2,000 | max rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tv4 | 0.0417 | 0.7500 | 0.7708 | 0.8750 | 0.9667 | 2,852 |
| tv4f32 | 0.8000 | 0.9625 | 0.9625 | 0.9875 | 0.9958 | 2,797 |
| sq4 | 0.7208 | 0.9750 | 0.9750 | 0.9750 | 0.9917 | 2,838 |
| sq5 | 0.8250 | 0.9625 | 0.9667 | 0.9792 | 0.9875 | 2,529 |
| sq6 | 0.9000 | 0.9750 | 0.9750 | 0.9917 | 0.9958 | 2,327 |
| sq8 | 0.8917 | 0.9667 | 0.9792 | 0.9917 | 0.9958 | 2,068 |

Higher bits reduced near-identical score error, but they did not
monotonically lift budget-500 recall. `sq4` at 0.9750 beat `sq5` at
0.9667 on this sample. No tested representation reached 99% recall@10
on near-identical vectors at budgets 200–500. `sq6` and `sq8` first
reached 0.9917 at budget 1,000.

Spread, duplicate-heavy, and magnitude fixtures kept every true
neighbour inside budget 50 for `tv4`, `tv4f32`, and every scalar width.
Exact reranking still repairs order inside a surviving candidate set.

The scalar scans currently take about 90–110 ms p50 on 50K unique
vectors. They miss the 10 ms median target. SIMD was not implemented,
because the representation choice is still a research question and the
near-identical tail is not yet solved.

## 3. QJL residual correction

The isolated prototype follows the TurboQuant `prod` reconstruction
`||v|| * (<q_rot, x_hat> + residual_qjl)`, with a stored residual norm
and a dense Gaussian projection. Packed bytes include the 1-bit signs,
residual norms, and the shared projection matrix.

Clustered 50K × 768:

| Representation | Compressed top-10 | Budget 500 | Budget 2,000 | Packed bytes | Encode ms | mean abs error | bias | variance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tv4 | 0.1917 | 0.9042 | 0.9958 | 19,400,000 | 823 | 0.509 | -0.315 | 0.380 |
| sq4 | 0.7125 | 0.9625 | 0.9958 | 19,400,000 | 1,662 | 0.0146 | 0.0004 | 0.0003 |
| qjl3 | 0.0000 | 0.1375 | 0.6667 | 21,959,296 | 76,933 | 1.072 | -0.019 | 2.143 |
| sq5 | 0.8208 | 0.9917 | 1.0000 | 24,200,000 | 2,104 | 0.0071 | 0.0012 | 0.0001 |
| qjl4 | 0.0000 | 0.1167 | 0.7542 | 26,759,296 | 87,138 | 0.954 | 0.404 | 1.657 |

Near-identical QJL was the same failure: compressed top-10 recall 0,
budget-500 survival 0.2667 for `qjl3` and 0.1708 for `qjl4`.

`qjl3` had a small clustered bias and a large variance. Unbiasedness, or
near-unbiasedness, did not produce usable nearest-neighbour ranking.
The 1-bit residual sketch added noise that swamped the small clustered
and near-identical margins. Encode time was about 80 s because each
vector is projected through a 768 × 768 matrix.

QJL is not a candidate for the next production representation.

## 4. Equal-bit-rate comparisons

Nominal payload bits, 50K × 768 unique vectors:

| Configuration | Nominal bits / coord | Packed bytes | Clustered budget 500 | Near budget 500 |
| --- | ---: | ---: | ---: | ---: |
| tv4 / tv4f32 / sq4 | 4 | 19,400,000 | 0.9042 / 0.9667 / 0.9625 | 0.7708 / 0.9625 / 0.9750 |
| qjl3 | 3 + 1, plus residual metadata | 21,959,296 | 0.1375 | 0.2667 |
| sq5 | 5 | 24,200,000 | 0.9917 | 0.9667 |
| qjl4 | 4 + 1, plus residual metadata | 26,759,296 | 0.1167 | 0.1708 |
| sq6 | 6 | 29,000,000 | 0.9917 | 0.9750 |
| sq8 | 8 | 38,600,000 | 1.0000 | 0.9792 |

At about 4 bits, scalar `f32` scoring of the existing 4-bit codes is
the useful equal-storage improvement. Adding a QJL residual at similar
or higher storage made ranking worse. At 5 bits, `sq5` beat `qjl4` on
both recall and bytes. Extra scalar bits bought clustered ranking
quality; they did not buy a 99% near-identical result at budget 500.

## 5. Recall-versus-budget curves

Clustered reranked recall@10, 24 held-out queries:

| Budget | tv4 | tv4f32 | sq5 | sq6 | sq8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.4958 | 0.9583 | 0.9583 | 0.9708 | 0.9917 |
| 100 | 0.6542 | 0.9583 | 0.9750 | 0.9792 | 0.9958 |
| 200 | 0.7875 | 0.9583 | 0.9792 | 0.9792 | 1.0000 |
| 500 | 0.9042 | 0.9667 | 0.9917 | 0.9917 | 1.0000 |
| 1,000 | 0.9625 | 0.9792 | 0.9958 | 0.9958 | 1.0000 |
| 2,000 | 0.9958 | 0.9958 | 1.0000 | 1.0000 | 1.0000 |
| 5,000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Near-identical reranked recall@10:

| Budget | tv4 | tv4f32 | sq5 | sq6 | sq8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.5542 | 0.9625 | 0.9625 | 0.9667 | 0.9625 |
| 100 | 0.6875 | 0.9625 | 0.9625 | 0.9750 | 0.9625 |
| 200 | 0.7500 | 0.9625 | 0.9625 | 0.9750 | 0.9667 |
| 500 | 0.7708 | 0.9625 | 0.9667 | 0.9750 | 0.9792 |
| 1,000 | 0.8750 | 0.9875 | 0.9792 | 0.9917 | 0.9917 |
| 2,000 | 0.9667 | 0.9958 | 0.9875 | 0.9958 | 0.9958 |
| 5,000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

In every measured cell, candidate survival and exact reranked recall@10
matched. A true neighbour is lost only when compressed ranking places
it outside the budget.

The stretch target of 99% recall at budgets 200–500 is met on clustered
vectors by `sq5` and `sq6` at 500, and by `sq8` at 50. It is not met on
near-identical vectors by any tested representation.

## 6. Latency and storage trade-offs

These timings are local and noisy. A later clustered cost pass measured
production `tv4` budget-500 scan p50 at 17.3 ms, against 12.7 ms in the
first representation pass. Treat the numbers as diagnostic.

Clustered cost pass, 24 queries, including exact `f64` rerank:

| Path | Budget | Scan p50 ms | Rerank p50 ms | Total p50 ms | Total p95 ms | qps at p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tv4 | 200 | 7.8 | 1.4 | 9.5 | 18.8 | 106 |
| tv4 | 500 | 17.3 | 4.5 | 22.1 | 132.6 | 45 |
| tv4 | 2,000 | 50.0 | 16.3 | 66.5 | 163.5 | 15 |
| sq5 scalar | 500 | 98.2 | 3.0 | 101.6 | 110.3 | 10 |
| sq8 scalar | 500 | 105.8 | 3.0 | 108.5 | 123.8 | 9 |

Exact rerank of 500 candidates is a few milliseconds. The scalar
compressed scan dominates the higher-bit prototypes. Production 4-bit
SIMD can sit near 10 ms at budget 200 and still miss clustered recall.

Packed storage for 50K × 768 unique vectors is 19.4 MB at 4 bits,
24.2 MB at 5 bits, 29.0 MB at 6 bits, and 38.6 MB at 8 bits, including
one `f32` scale per vector. The research prototype also retains unpacked
codes and an `f32` reconstruction, about 192 MB per scalar index. That
retained figure is an implementation artefact, not the packed size.
The cost process held the collection, `tv4`, `sq5`, and `sq8` together
and peaked at 868 MB working set.

Encode time on clustered 50K rose from 0.8 s for production 4-bit to
2.1 s for 5-bit and 6.6–10.3 s for 8-bit. QJL encode was about 80 s.

Selective refinement used the production SIMD ranking as a first pass,
then rescored that shortlist with `tv4f32`. Calibration chose a
shortlist of 2,000. Held-out clustered recall at budget 500 was 0.9667,
matching a full `tv4f32` scan, at 52.2 ms p50 against 7.8 ms for SIMD
budget 500. Near-identical held-out recall at budget 500 was 0.9333,
below the full `tv4f32` 0.9625. Refinement recovered some SIMD ranking
loss. It did not beat the remaining 4-bit rank tail, and it did not
reduce total latency at matched recall.

## 7. Recommended compressed representation

Do not change production defaults.

The most useful next representation is not QJL, and it is not a larger
default budget.

For the Phase 5 clustered 50K × 768 workload, 5-bit scalar quantization
is the smallest tested representation that reached 0.9917 recall@10 at
budget 500, at 24.2 MB packed. 8-bit is the representation that actually
repaired clustered ranking: max true-neighbour rank 138, recall 0.9917
at budget 50, and 1.000 at budget 200, at 38.6 MB packed.

Near-identical vectors remain unsolved at the stretch budgets. 8-bit
reached 0.9792 at budget 500 and 0.9917 at budget 1,000. A few true
neighbours still sit near rank 2,000. Raising bits from 5 to 8 helped
clustered tails more than it helped that near-identical tail.

Same-storage `f32` scoring of the current 4-bit codes is a separate,
cheaper ranking repair. It lifted clustered budget-500 recall from
0.9042 to 0.9667 without a new encoding. It still misses 99% at budget
500.

Phase 7C later isolated the remaining SIMD ranking gap: on the local
AVX2 host the production kernel matched uint8 query-table scoring, not
the faithful f32 reconstruction of the same packed codes. See
`docs/research/advanced-search-phase7c.md`.

If the next approved task is a production-shaped experiment, the
leading candidates are:

1. SIMD `f32` scoring of the current 4-bit packed codes, as a
   same-storage control.
2. Packed 8-bit scalar quantization, if clustered rank fidelity is the
   first requirement and the extra 19.2 MB is acceptable.
3. Packed 5-bit scalar quantization, if the clustered 99% / budget-500
   point is enough and near-identical remains a known limitation.

None of those scalar prototypes currently meets the 10 ms median
target. Representation fidelity and scan latency are still separate
problems.

## 8. SIMD optimization opportunities

Do this only after a representation is chosen.

- 4-bit already has AVX2 nibble-LUT scoring. The first SIMD experiment
  is a faithful `f32` reconstruction score of those packed codes,
  checked against the scalar `tv4f32` reference.
- 8-bit codes are byte-aligned. They are the simplest higher-bit SIMD
  packing: one byte per coordinate, a 256-entry codebook, and the same
  query rotation.
- 5-bit and 6-bit packing is denser and less regular. A first kernel
  can unpack to bytes, then reuse an 8-bit scorer. A later kernel can
  score packed bits directly if the unpack shows up in profiles.
- Query rotation and RaBitQ scales can stay shared across a batch.
- Any SIMD path needs runtime feature detection, bounds checks, and
  scalar-reference parity. The production unsafe-code audit remains
  outstanding.

The current research indexes store one unpacked code byte per
coordinate. A production derived index would store packed bits.

## 9. Historical compatibility

Canonical ObjectStore and VersionStore formats were not modified.
Experimental indexes were built from unique `ContentId` payloads and
discarded after the run. They remain rebuildable derived data.

A higher-bit or residual index can sit beside the current derived
TurboVec indexes:

- ContentId deduplication still maps logical ids onto unique slots.
- Shared historical generations can store one compressed payload per
  unique content object and apply a membership mask at search time.
- Immutable manifests and incremental version creation stay above the
  derived index.
- Exact canonical `f64` reranking still uses the authoritative vectors.

Clustered historical v1, 5% replacement, budget 500: independent `tv4`
0.9042, shared `tv4` 0.9042, independent `sq8` 1.0000. Independent and
shared production recall matched, as in earlier phases.

Near-identical historical v1, same replacement rule, budget 500:
independent `tv4` 0.2083, shared `tv4` 0.2083, independent `sq8`
0.9833. The first-coordinate perturbation changes this fixture's
geometry, so those figures are not the original near-identical curve.
Independent and shared production recall still matched. `sq8` remained
compatible with unique-slot encoding and exact rerank on that version.

A later shared-generation implementation must pack the chosen
representation per unique content object, not per logical row, and must
keep membership filtering outside the scorer.

## 10. Focused cloud validation plan

Do not launch this plan until it is authorized. No paid compute was
used for this checkpoint.

Use one AVX2 runner matching Phase 5 and, if available, one AVX-512
runner. Record CPU flags, thread count, rustc, and commit. Keep the
Phase 5 fixtures and seeds. Hold out a second query seed.

Compare:

- pinned external TurboVec 4-bit
- Phase 6 internal 4-bit engine
- scalar `f32` scoring of those 4-bit codes
- packed 5-bit and packed 8-bit research indexes, still isolated

Measure 50K × 768 clustered, near-identical, spread, duplicate-heavy,
and magnitude fixtures, plus two historical versions with 5%
replacement:

- compressed top-10 recall and true-neighbour rank distributions
- recall@10 at budgets 50, 100, 200, 500, 1,000, 2,000, and 5,000
- p50, p95, and p99 scan, rerank, and total latency
- throughput, encode time, packed bytes, and peak memory
- independent prepared, shared prepared, and shared disk paths
- exact score-bit identity against the canonical oracle

Do not include QJL unless a later estimator is shown to rank better
than scalar 4-bit on the same fixtures. Do not combine a representation
change with adaptive budgets in the first cloud job. Do not treat an
AVX2 result and an AVX-512 result as the same pipeline.

## What this checkpoint does not claim

The 99% recall and sub-10 ms targets remain experimental. Local 24-query
curves are diagnostic. No production search behaviour was changed. No
SIMD higher-bit kernel was written. No certified error bound was
implemented. The full upstream corruption suite was not rerun.
`cargo fmt -p vectorforge -- --check` passed. Default VectorForge
library sources were not edited.
