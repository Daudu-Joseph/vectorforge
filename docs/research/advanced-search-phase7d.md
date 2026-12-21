# Advanced search research, Phase 7D checkpoint

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](../benchmarks/run-50678640229/README.md).

This note records the Phase 7D quantized-scoring checkpoint. It is not
a production change, a safety sign-off, or a release. Default
VectorForge search behaviour is unchanged. Production 4-bit TurboVec
kernels, packed storage, candidate budgets, and staged-plane dispatch
were left as they were.

Phase 7C cloud findings remain
`078d455799a370354c56fea72d5d3fd596147ec3`. Phase 7D implementation is
`b38be15d161ea919ab8f40ef76a5e7024eacdbd5`. The cloud job ran commit
`0e9af12479c79d7ef0a715bc12f008b789340ec3`. Phase 7B remains
`ff3e043190df1460e31e29408fc2de42fc195fff`. The Phase 6 checkpoint
remains `d0f31b10ef6f5e40e476d9bc4f64ff7dea3a99cf`.

The isolated harness is `benchmarks/advanced-search-phase7d`. The
laptop is an Intel i7-10510U with AVX2 and without AVX-512. Cloud
outputs from run `50245375573` are under
`[local path redacted]`.

## 1. Unsuccessful scoring alternatives

These 8-bit alternatives were measured on the laptop and did not beat
the Phase 7C AVX2 gather kernel. They remain in the harness as
recorded experiments.

On 50,000 × 768 clustered vectors, first clean profile:

| Kernel | Scan p50 ms |
| --- | ---: |
| AVX2 f32 gather | 12.912 |
| AVX2 with scalar codebook loads | 39.348 |
| Four-vector AVX2 gather | 20.498 |
| f32 product-table scan | 58.261 |
| int16 product-table scan | 75.699 |

A later 16-wide unroll with prefetch raised the gather scan from
about 13–15 ms to 26–49 ms on repeated laptop runs. That unroll was
reverted.

int8 query and int8 codebook scoring of 8-bit codes damaged ranking:
50,000 clustered top-10 fell to 0.2000. int16 8-bit tables kept the
8-query ranking on that sample and remained slower than f32 gather.

Do not repeat gather-replacement, product-table, four-vector, or
int8 8-bit ranking experiments unless the layout or hardware changes.

## 2. New kernels

The 8-bit AVX-512 kernel widens 16 code bytes, gathers 16 codebook
values, and accumulates with two FMA registers. Local release
assembly contains `vpmovzxbd` into `zmm`, `vgatherdps`, and
`vfmadd231ps`. The cloud runner executed the kernel.

The 4-bit int16 scorer quantizes the rotated query and the 16
centroids to `i16`, accumulates in `i64`, and reconstructs
`scale * dot * q_scale * c_scale`. AVX2 unpacks four packed bytes
into eight nibble indices before the gather. AVX-512 unpacks eight
packed bytes into sixteen nibble indices.

Accumulator bound at dimension 768: `824_583_389_952`, which fits
`i64` and exceeds `i32`.

## 3. Local checks

`PHASE7D_MODE=check` passed on the laptop. AVX-512 requests fell
back to AVX2. Dimension-edge 8-bit parity at 16, 32, and 48 stayed
within 0.01 of the scalar reference. Production defaults were not
changed.

`cargo fmt -p vectorforge -- --check`, VectorForge clippy, VectorForge
tests, and Phase 7D clippy with `-D warnings` passed locally. A 4,096
clustered smoke run completed every engine. Those laptop figures are
not headline 50,000 results.

## 4. Cloud job

The maintainer confirmed that sufficient included GitHub Actions
allowance remains and that additional paid spending is blocked.
Billing settings and token permissions were not changed.

GitHub did not register the new workflow until a research-branch push
touched the workflow file, matching the Phase 7C registration path.
The registration push produced skipped run `50245338515`. The single
authorized benchmark is workflow_dispatch run
[50245375573](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50245375573).

Job wall time was 5 min 12 s, from 07:06:37Z to 07:11:49Z. Compile
took 54 s. The matrix ran from 07:07:39Z to 07:11:45Z. The log ends
with `complete`. No `stop,reason=internal_deadline` line appears.
Remaining time at the last step was 5,774 s of the 6,000 s cutoff.

Runner: AMD EPYC 9V45, 2 vCPU, 1 core / 2 threads, 8,122,960 kB RAM,
Microsoft hypervisor, rustc 1.100.1. Flags include AVX2, FMA, and
AVX-512F/BW/VL/VBMI/VNNI. The harness reported `kernel=Avx512`.
This is a different CPU from the Phase 7C Xeon 6975P-C runner, so
Phase 7C and Phase 7D timings are not a matched hardware comparison.

Artifact files: `environment.txt`, `measurements.log`, and
`source-sha256.txt`. The recorded source hashes match the git blobs
of commit `0e9af12`. Completeness checks for every required engine,
fixture, historical path, and planes-on/off step passed.

### AVX-512 numerical validation

The cloud check executed AVX-512:

```text
parity8 avx2_vs_scalar=0.00091553 avx512_request_vs_scalar=0.00085449 avx512_executed=true
parity4i16 avx2_vs_scalar=0.00000000 avx512_request_vs_scalar=0.00000000 f32_vs_int16=0.00811768
```

8-bit AVX-512 scores stayed within 0.01 of the scalar reference.
4-bit int16 AVX-512 matched the int16 scalar reference exactly on
that query. Faithful f32 versus int16 max abs was 0.00811768.

### Cloud 50,000 × 768, 100 queries, end-to-end

Headline timings include query rotation where the research scorer
needs it, compressed scan, candidate selection, and exact `f64`
rerank. Sequential throughput is completed queries divided by the
sum of end-to-end times. Production Phase 6 and upstream TurboVec
print scan and rerank as 0 because those APIs return reranked hits
without a split timer. Their candidate-survival fields are also 0
on this bench path.

Packed 4-bit bytes: 19,400,000. Persisted internal TurboVec:
20,233,188. Persisted Phase 6 generation: 21,833,324, except the
duplicates fixture at 6,081,772 because identical payloads share
content. int16 research storage: 19,400,032. Packed 8-bit:
38,600,000.

Clustered:

| Engine | Recall@10 | e2e p50 / p95 / p99 ms | seq qps | retained kB |
| --- | ---: | --- | ---: | ---: |
| exact f64 | 1.0000 | 53.650 / 60.855 / 64.188 | 18.03 | 386980 |
| Phase 6 internal | 0.7370 | 1.441 / 1.965 / 2.033 | 647.67 | 630628 |
| upstream TurboVec | 0.7370 | 1.533 / 1.889 / 1.987 | 630.70 | 630692 |
| faithful 4-bit AVX2 | 0.9650 | 14.104 / 14.602 / 16.483 | 70.46 | 705696 |
| 4-bit int16 | 0.9650 | 18.710 / 20.089 / 21.744 | 53.05 | 705696 |
| 8-bit AVX2 | 1.0000 | 14.670 / 15.585 / 16.427 | 67.89 | 930708 |
| 8-bit AVX-512 | 1.0000 | 14.851 / 15.133 / 15.400 | 67.25 | 930708 |

Clustered scan p50: faithful 4-bit 11.348 ms, int16 15.932 ms,
8-bit AVX2 11.892 ms, 8-bit AVX-512 12.115 ms. Exact rerank p50 was
about 0.8 ms at budget 500. Concurrent 2-thread throughput was
91.71 qps for 8-bit and 69.59 qps for int16.

Near-identical recall@10 at budget 500: Phase 6 and upstream 0.9050,
faithful 4-bit and int16 0.9580, 8-bit AVX2 and AVX-512 0.9720. No
near-identical engine reached 0.99. 8-bit AVX2 e2e p50 was 14.522 ms.

Spread recall@10: Phase 6 and upstream 0.9880 at about 1.6–1.7 ms;
faithful 4-bit, int16, and 8-bit 1.0000 at 14–19 ms.

Duplicates recall@10: Phase 6 1.0000 at 1.405 ms; upstream 0.9920 at
1.395 ms; faithful 4-bit, int16, and 8-bit 1.0000.

Magnitudes recall@10: every listed engine 1.0000. Phase 6 p50
1.482 ms. 8-bit AVX2 p50 14.727 ms.

Encode times on clustered 50,000: internal TurboVec 309.7 ms,
upstream 302.8 ms, Phase 6 448.4 ms, 8-bit 2,252.0 ms.

Wider SIMD did not automatically win. On this AMD runner the 8-bit
AVX-512 scan was slightly slower than the AVX2 gather. The 4-bit
int16 scorer matched faithful 4-bit recall and kept the 4-bit packed
footprint, and it was slower.

### Historical 50,000 v1, budget 500, end-to-end

Clustered production 4-bit recall 0.7430 on independent, shared
prepared, and shared disk paths. p50 2.334 / 7.510 / 9.859 ms.
p95 2.493 / 9.272 / 11.192 ms. p99 4.313 / 10.257 / 13.340 ms.

Near production 4-bit recall 0.9520 on all three paths. p50
2.467 / 8.500 / 10.820 ms.

Peak RSS during historical search was about 1,001,516 kB. RSS is
process-lifetime `VmHWM`, so later steps inherit earlier peaks.

### Staged-pruning diagnosis

The runner meets the 4-bit planes dispatch conditions. Planes-on
and planes-off historical searches used the same v1 vectors, queries,
budget 500, and exact ground truth.

Clustered, planes on: `planes_seen=100`, shortlist 8,000, after_full
3,000, topk 500. Shortlist survival 1.0000. Compressed top-500
survival 0.7430. Recall 0.7430. Independent p50 2.384 ms.

Clustered, planes off: `planes_seen=0`. Compressed survival 0.9610,
matching exhaustive TurboVec budget-500 survival 0.9610. Recall
0.9610. Independent p50 3.042 ms.

Near, planes on: recall 0.9520. Near, planes off: recall 0.9470,
matching exhaustive TurboVec 0.9470.

Staged pruning explains the clustered historical recall loss. The
shortlist still held every true top-10 neighbour. The later
compressed top-500 list did not. Disabling planes restored
exhaustive 4-bit ranking and cost about 0.7 ms independent p50.
Near-identical recall moved the other way: planes on was 0.005
higher than planes off.

This diagnosis does not authorize a production default change.

### Combined 99% recall and sub-10 ms

No challenging 50,000 clustered or near-identical implementation
achieved both 99% recall@10 and median end-to-end latency below
10 ms.

On clustered 50,000, 8-bit AVX2 reached 1.0000 recall at 14.670 ms.
Production 4-bit reached 1.441 ms and 0.7370 recall. Faithful 4-bit
reached 0.9650 at 14.104 ms. On near-identical 50,000, the best
research recall was 8-bit 0.9720 at 14.522 ms.

At matched 4-bit storage, faithful f32 scoring is the research
kernel that recovered ranking. Production TurboVec remains faster
and, with planes enabled, less accurate on the clustered fixture.
At matched 99% clustered recall, 8-bit AVX2 is the representation
that reached it, at twice the packed 4-bit storage and above 10 ms.

## 5. Outstanding measurements and risks

Production bench scan, rerank, and candidate-survival splits were
not printed. Planes-mode survival covers the historical production
path. One cloud run on one AMD host is not a portable speed claim.
Cross-CPU score consistency with the Phase 7C Intel runner was not
re-measured here. Unsafe SIMD invariants remain those in
`docs/research/simd-safety-phase7d.md`.

## 6. Recommendation

Do not change production defaults. Do not launch another cloud job
from this review. Do not treat planes-off clustered recall 0.9610 as
a release result.

The next production-path question is whether staged 4-bit pruning
should remain the default on AVX-512 hosts for clustered collections.
That is a separate authorized change. Isolated 8-bit AVX2 remains
the research scorer that reached 99% clustered recall, and it still
misses the 10 ms end-to-end objective.
