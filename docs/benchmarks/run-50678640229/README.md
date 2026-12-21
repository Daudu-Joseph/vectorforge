# Final pre-release benchmark run 50678640229

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](README.md).

This is the complete archived artifact set from workflow run [50678640229](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50678640229), at source revision `e6edd44a178fec19a800e55d1236e9000fbac98c`, branch `research/advanced-search-20261218`.

## Files

| File | Contents |
| --- | --- |
| [`measurements.csv`](measurements.csv) | Normalized RFC-style CSV, 78 data rows, 17 columns |
| [`measurements.json`](measurements.json) | Same 78 rows as JSON objects, plus run and schema metadata |
| [`measurements.raw`](measurements.raw) | Original benchmark stdout containing full measurement records |
| [`smoke.raw`](smoke.raw) | Smoke benchmark stdout, validated as 28 data rows |
| [`environment.txt`](environment.txt) | Runner, kernel, compiler, CPU model, capabilities, and environment details |
| [`memory.txt`](memory.txt) | Peak RSS sample and benchmark process exit status |
| [`status.txt`](status.txt) | Run, commit, fixture, seeds, policies, and row-count status |
| `benchmark.stderr`, `smoke.stderr` | Captured stderr; both were empty |
| [`artifact-checksums.sha256`](artifact-checksums.sha256) | Eight original artifact-service checksums |
| [`SHA256SUMS.txt`](SHA256SUMS.txt) | Locally verifiable SHA-256 values using relative archive paths |

## Workload and results

The main fixture has 50,000 rows, dimension 768, 100 queries, and three measured rounds. Deterministic data and query seeds are recorded in `environment.txt`. The matrix includes spread, clustered, near-duplicate, disk-backed historical, and prepared historical scenarios. It compares Fast-200, Standard-500, ForgePrecision-2000, ForgePrecision-3000, and ForgeExact. Three additional low-level cache rows document one cold first call per generated search layout. The complete row table is authoritative; summary rows must not replace it.

The normalized CSV contains 75 policy rows (five policies × five scenarios × three rounds) and three low-level rows. The CSV parser reported 78 rows and 17 columns. Smoke validation contained the expected 28 rows. Measurements include recall@10, p50/p95/p99, sequential and concurrent throughput, worker count, index-build time, compressed and canonical sizes, index kind, CPU feature classification, and cache observation.

The benchmark calculated exact ground truth in-process to produce recall values, but the workflow artifact did not serialize per-query exact neighbor IDs or raw generated vector/query arrays. The seed formula and generator code are preserved at [`pre_release.rs`](../../../benchmarks/forgeprecision-compare/src/bin/pre_release.rs): data seed `0x24_8b + rows + dimension`, query seed `0x51_9d + rows + dimension`, with the fixture mode passed to the generator. This makes regeneration possible from the pinned source, but the exact run's full ground-truth list is not present in the archive. Reconstructing it would require rerunning the large exact workload.

The benchmark process reported `peak_rss_kb=1350916`, exit 0. The runner was a two-vCPU Azure Linux x64 VM with AMD EPYC 7763. `cpu_feature_classification` is a classification field; this archive does not record the actual runtime kernel entered. Therefore this run does not establish cross-vendor consistency or a per-kernel timing claim.

## Reproduction and integrity

The source workflow is [`pre-release-comprehensive.yml`](../../../.github/workflows/pre-release-comprehensive.yml); the benchmark executable and fixture generators are in `benchmarks/`. The run used release mode and locked dependencies. Re-run results can differ with runner scheduling and hardware. Do not treat these latencies as thresholds.

Verify copied files from this directory with `sha256sum -c SHA256SUMS.txt` on a Unix-like host, or compare each entry with a SHA-256 implementation on another platform. The eight original checksums are retained separately. The two added normalized files (`measurements.json`, `SHA256SUMS.txt`) are not part of the original artifact-service checksum list.

## Data sensitivity review

The archived data contains generated numeric benchmark measurements, software versions, runner hardware/kernel facts, and fixed workflow paths. Review found no access token, credential, user document text, or private investigation register in the archived files. Runner-internal absolute paths are present in the original checksum manifest because those paths were part of the uploaded artifact; the new relative checksum manifest is provided for local verification. No local workstation or private-note path is included in the generated manifest or normalized data.
