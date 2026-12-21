# Benchmarks

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](docs/benchmarks/run-50678640229/README.md).

This page summarizes measurements already recorded in the repository. It does not claim a comparison against Qdrant, FAISS, pgvector, or another database. Comparisons are direct only where the harness used matched bytes, queries, compiler, runner, and timing method.

## Final policy matrix

The complete normalized data is archived in [`docs/benchmarks/run-50678640229/`](docs/benchmarks/run-50678640229/). Run [50678640229](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50678640229) used release mode and locked dependencies at commit `e6edd44a178fec19a800e55d1236e9000fbac98c`. The generated fixture contains 50,000 rows × 768 dimensions and 100 queries. Each policy/scenario combination has three rounds. The final CSV has 78 rows: 75 policy measurements and three low-level cache observations. The smoke check has 28 data rows.

Runner: Azure Linux x64, two vCPUs, AMD EPYC 7763; rustc/cargo 1.100.1. Peak process RSS was 1,350,916 KiB. The matrix stores the CPU feature classification; actual runtime kernel entry was not recorded. Recall@10 is against the generated exact ground truth. Values below are the median of three round values; latency is not a CI threshold.

The workflow computed exact ground truth in-process and persisted recall results, but its uploaded artifacts do not contain per-query ground-truth IDs or the generated raw vectors and queries. The deterministic seed formula and generator source are archived, so the workload can be regenerated. The exact run's ground-truth IDs were not reconstructed because doing so would require rerunning the large workload.

### Spread, clustered, and near-duplicate independent collections

| Policy | Spread recall / p50 ms | Clustered recall / p50 ms | Near recall / p50 ms |
| --- | ---: | ---: | ---: |
| Fast-200 | 1.000 / 3.066 | 0.839 / 3.053 | 0.599 / 3.027 |
| Standard-500 | 1.000 / 5.012 | 0.972 / 4.971 | 0.706 / 4.953 |
| ForgePrecision-2000 | 1.000 / 7.276 | 1.000 / 6.954 | 1.000 / 6.925 |
| ForgePrecision-3000 | 1.000 / 9.581 | 1.000 / 9.090 | 1.000 / 9.071 |
| ForgeExact | 1.000 / 79.703 | 1.000 / 79.029 | 1.000 / 79.027 |

ForgePrecision recorded 1.000 recall on these three generated query sets. That is an observed fixture result, not a universal recall contract. Exact scans are slower in these measurements and evaluate every row. The compressed policies can omit a true neighbor before reranking.

### Historical modes

| Policy | Prepared history recall / p50 ms | Disk history recall / p50 ms |
| --- | ---: | ---: |
| Fast-200 | 0.882 / 7.514 | 0.882 / 8.850 |
| Standard-500 | 0.982 / 9.386 | 0.982 / 12.722 |
| ForgePrecision-2000 | 1.000 / 11.331 | 1.000 / 24.771 |
| ForgePrecision-3000 | 1.000 / 13.506 | 1.000 / 33.842 |
| ForgeExact | 1.000 / 67.489 | 1.000 / 662.996 |

Prepared mode keeps a resolved collection in memory; disk mode performs canonical retrieval. They are different operations. Do not infer a storage-only speedup by comparing these rows without retaining that difference in the claim.

## Other measured engineering questions

### Exact scan baseline

The initial Windows baseline measured one exact scan on an Intel Core i7-10510U, release build. At 10,000 × 128 dot-product rows, the median p50 across five runs was 11.636 ms; at 50,000 × 128, one run measured 54.408 ms. The note records limited repeats and explains why these rows are not comparable with later cloud runs.

### Candidate-budget trade-off

The final matrix makes the recall/candidate-budget trade-off visible: on the near fixture, Fast-200 measured 0.599 recall, Standard-500 0.706, and ForgePrecision-2000/3000 1.000, with respective p50 3.027, 4.953, 6.925, and 9.071 ms. This is one generated family on one runner. The historical record also shows a 7G-R clustered classic-layout row where Standard-like budget 500 reached 0.906 recall at 4.877 ms and Method D size 3,000 reached 1.000 at 6.295 ms. These use distinct harnesses and should not be combined into a single continuous curve.

### Storage deduplication and cross-version sharing

Packed-storage formulas and synthetic duplicate-rate tables are in [`docs/research/packed-storage-benchmark.md`](docs/research/packed-storage-benchmark.md). In a separate ten-version synthetic test, 5% changed per version and shared storage reduced encoded bytes by 84.09% against ten full snapshots. With 100% replacement, it was 2.08% larger. The detailed table is [`cross-version-storage-results.md`](docs/research/cross-version-storage-results.md). Neither test measures real embedding duplicate rates.

### Historical retrieval

The historical retrieval benchmark reports separate direct-object and whole-segment reads. On its warm 50,000-object, dimension-768 case, the middle direct-read trial median was 86.5 μs, while whole-segment retrieval was 2.382 s; trial pairing, cache state, and sample-count qualifications are in [`historical-retrieval-benchmark-results.md`](docs/research/historical-retrieval-benchmark-results.md). Prepared exact query time remained in the same band as querying a loaded file because preparation removes resolution work, not the full score scan.

### HNSW construction and recall

The 50,000-row HNSW run constructed a graph in 402.4 seconds and sampled peak process RSS of 394,477,568 bytes. On its spread workload, `efSearch=256` measured 28.4% recall@10 at 7.75 ms; `efSearch=1024` measured 70.3% at 25.5 ms. A separate clustered graph had connectivity issues. These outcomes led me to keep HNSW for compatibility/history rather than treat it as the active search direction. Full parameters and tables are in [`hnsw-performance-benchmark-results.md`](docs/research/hnsw-performance-benchmark-results.md).

### Candidate collector and memory

The Phase 7G-R clustered AVX2 profile measured the heap collector at 152.107 ms and buffered collector at 5.763 ms for budget 8,000, with candidate-set, order, and score parity for eight queries. Production still uses the heap collector. Phase 7F isolated child-process RSS on a separate runner: exact `f64` 308,308 KiB, Method D faithful 4-bit 626,652 KiB, and B 8-bit 626,464 KiB. Those measurements are not comparable to final workflow RSS because the programs and operating conditions differed.

### Quantization, construction, and memory

Phase 7C through 7F records contain kernel score comparisons, recall, encoding time, storage, and process memory under their own data and hardware. Phase 7E reached high recall in a multi-stage setting on selected synthetic fixtures, but its latency target was workload dependent. Phase 7J and consolidation notes include GloVe-100 subset measurements. The public subset was transformed to 104 dimensions, so it did not use the AVX-512 planes path; it is not the full GloVe collection. Consult [`EXPERIMENT_INDEX.md`](EXPERIMENT_INDEX.md) before comparing any of these figures.

## Visualization and comparison rules

The chart files under [`docs/benchmarks/charts/`](docs/benchmarks/charts/) use only cited measurements. They show: policy recall/latency, budget effects, storage sharing, historical retrieval, HNSW trade-offs, collector cost, quantization results, construction, and memory. Figures with mixed runner/harness cohorts are split or labeled as separate observations. A chart is not evidence of a matched comparison unless its source rows are matched.

## Validation record

Run [50676900267](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50676900267) passed 229 all-features release library tests (zero failed, one ignored), five doctests, and native planes reconstruction on Intel Xeon Platinum 8573C. It also passed benchmark smoke execution but failed the CSV parser; the full matrix did not proceed. The serializer was corrected and regression checks added. Run 50678640229 passed the 28-row smoke and the 78-row matrix. These runs do not establish power-loss durability, universal recall, cross-vendor consistency, or runtime-kernel coverage on the final AMD runner.
