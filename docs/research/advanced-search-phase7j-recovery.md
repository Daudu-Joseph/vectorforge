# Advanced search research, Phase 7J targeted failure recovery

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](../benchmarks/run-50678640229/README.md).

This note records the review of cloud run
[50500557178](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50500557178)
and the local recovery preparation. It is not a production
change, a safety sign-off, a release, or a new cloud result.
Default VectorForge search behaviour is unchanged. No recovery
workflow was dispatched. The GloVe file was not downloaded
again.

The run commit is
`11142b7bd4614214b68523e11cd9da8417f3d9fa`. About 5.5
job-minutes were consumed. Successful and failed evidence from
that run is preserved.

## 1. Preserved cloud results

| Job | Status | Evidence |
| --- | --- | --- |
| AVX-512 planes preflight | success | `avx512_preflight complete` |
| Historical retrieval profile | success | prepared 6.848 ms, disk 21.967 ms, both recall 1.0000 |
| Release collector oracle | failure | `parallel_range_merge_matches_the_oracle` at `k=10` |
| GloVe-100 download and benchmark | failure | `hdf5_dimension=0`, `stop,reason=unexpected_dimension` |

Native AVX-512 preflight on the assigned runner recorded
planes construction, packed reconstruction, production planes
search, cache invalidation and adaptive collector checks as
passed. That is a successful preflight of those named checks.
It is not a complete AVX-512 correctness claim while the
parallel oracle contract failure remains unresolved on a
recovery run.

Historical Intel results from this run:

```text
phase7g_d_prepared size=4000 recall=1.0000 e2e_p50_ms=6.848
phase7g_d_disk size=4000 recall=1.0000 e2e_p50_ms=21.967
historical_profile size=4000 shortlist_ms=1.237 retrieve_ms=16.724 score_ms=1.975
```

Those numbers belong to this Xeon AVX-512 runner. They do not
replace the accepted EPYC results of 9.659 ms prepared and
34.782 ms disk. Historical profiling is not part of the
recovery workflow.

## 2. Oracle diagnosis

The failing fixture has 32,768 rows of dimension 32, with
duplicates in groups of 8. The cloud assertion was:

```text
heap ids k=10
  left:  [22744, 22745, 22746, 22747, 22748, 22749, 22750, 22751, 11584, 11585]
  right: [22744, 22745, 22746, 22747, 22748, 22749, 22750, 22751, 7112, 7113]
```

The first eight slots match. The last two do not.

On that runner the 4-bit planes layout is available: the CPU
has AVX-512F, AVX-512BW, AVX-512VBMI and AVX-512VNNI, dimension
32 gives 16 byte-groups, and 32,768 is the planes size gate.
Production `try_search_with_mask(..., k=10)` then uses staged
search: a sign-plane shortlist of `max(20k, 256) = 256`, a
low-plane rank, and an exact rescore of `max(3k/2, 64) = 64`
candidates. That path is approximate by design.

The previous oracle asked production search for `k = n`. At
that budget the planes path rescores every allowed slot, so the
full result can still be ranked into an exhaustive top-10. The
test then required the staged `k = 10` production result to
equal that exhaustive ranking. That comparison treats an
approximate staged search as exhaustive compressed scoring.

The mismatch is therefore an incorrect oracle contract, not
evidence that equal-score admission, parallel merge, local
truncation or AVX-512 score bits have already been shown
wrong. Those collector questions remain open until the
exhaustive classic scan is the oracle and the buffered and
adaptive collectors are checked against it on a planes cache.

A later laptop release run of the same fixture, without
AVX-512, used the classic layout. Its exhaustive top-10 was
`[22744, 22745, 22746, 22747, 22748, 22749, 22750, 22751, 3576, 3577]`.
That list matches neither cloud production list. The cloud
`right` side was production `k = n` on that AVX-512 runner,
not a separately recorded classic exhaustive scan. The
recovery oracle therefore has to print both lists on the
assigned runner.

The oracle now uses `try_compressed_topk_with_mask(..., k=n)`,
which reconstructs classic codes from a planes cache and scores
every allowed slot. Production heap results are compared with
that oracle only while the cache is classic. Buffered and
adaptive collectors remain exhaustive and must still match.
The 32,768-row fixture prints layout, exhaustive ids, production
ids and score bits. Production `k = n` top-10 must still equal
the exhaustive top-10, because that budget rescores every slot.

The oracle was not relaxed to accept the staged `k = 10` list.

## 3. GloVe extraction

Run 50500557178 downloaded 485,413,888 bytes and recorded
SHA-256
`544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4`.
That checksum was observed on that run. It is not an
independently published authoritative checksum.

The file reported `distance=angular`, train shape
`1183514x100` and test shape `10000x100`. It had no
`dimension` attribute. The extractor treated the missing
attribute as dimension 0 and stopped. The benchmark did not
run.

The extractor now infers dimension from matching train and
test widths when the attribute is absent. If the attribute is
present, it must equal those widths. Mismatched widths,
non-finite values, the wrong metric and short splits are
rejected. Synthetic fixtures cover missing metadata, valid
metadata, a conflicting attribute and mismatched widths.

A later authorized recovery download must match the observed
size and the observed checksum. A mismatch stops that job.

## 4. Recovery workflow

Workflow: `.github/workflows/phase7j-recovery.yml`

Trigger: `workflow_dispatch` only for the jobs. A push of the
workflow file registers it and skips every job.

| Job | Timeout | Purpose |
| --- | --- | --- |
| `oracle-regression` | 15 minutes | Corrected release oracle; AVX-512 planes regression if the assigned runner has the planes kernels |
| `glove-benchmark` | 40 minutes | Download gate, corrected extract, full GloVe benchmark |

Combined maximum: 55 job-minutes. Expected consumption if both
jobs take the full path: about 20 to 45 job-minutes. Historical
profiling and the completed AVX-512 preflight are not rerun.

If the oracle runner lacks AVX2, FMA, AVX-512F, AVX-512BW,
AVX-512VBMI or AVX-512VNNI, the job still runs the corrected
oracle on the classic layout and records
`arch_check name=avx512_oracle_regression status=not_executed`.
It does not hunt for another CPU.

`allow_dataset_download` defaults to false. Dispatch and a new
download need separate authorization.

## 5. Outstanding

- The corrected oracle has not yet been run on an AVX-512
  planes cache.
- GloVe-100 remains unscored.
- Production defaults are unchanged.

This checkpoint stops at cloud authorization.
