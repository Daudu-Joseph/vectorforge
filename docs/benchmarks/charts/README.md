# Benchmark charts

All figures are dependency-free SVG. Rebuild the final-matrix figures by running `python docs/benchmarks/generate_charts.py` from the repository root. The script reads the archived normalized CSV. Historical figures use values transcribed from the research note named in each row below.

| Figure | What it shows | Source and caveat |
| --- | --- | --- |
| [`final-policy-clustered-p50.svg`](final-policy-clustered-p50.svg) | Final five-policy p50 comparison | Run 50678640229, clustered fixture, three-round medians |
| [`final-policy-clustered-recall.svg`](final-policy-clustered-recall.svg) | Final five-policy recall comparison | Same fixture; observed recall, not a guarantee |
| [`candidate-budget-near-p50.svg`](candidate-budget-near-p50.svg) | Candidate policy latency | Final run near-duplicate fixture |
| [`candidate-budget-near-recall.svg`](candidate-budget-near-recall.svg) | Candidate policy recall | Same final fixture; exact scan included |
| [`packed-storage-deduplication.svg`](packed-storage-deduplication.svg) | Packed snapshot reduction as duplicate rate grows | [`packed-storage-benchmark.md`](../../research/packed-storage-benchmark.md), synthetic 50,000 × 768 snapshot; 0% duplicates is 1.17% larger and is stated in the subtitle |
| [`cross-version-storage-reduction.svg`](cross-version-storage-reduction.svg) | Deduplication as replacement rate grows | [`cross-version-storage-results.md`](../../research/cross-version-storage-results.md), synthetic 10-version D=768 fixture; 100% replacement is 2.08% larger and is stated in the subtitle |
| [`historical-object-read.svg`](historical-object-read.svg) | Direct object versus whole segment read | [`historical-retrieval-benchmark-results.md`](../../research/historical-retrieval-benchmark-results.md), warm-run median, different amounts of data |
| [`historical-prepared-p50.svg`](historical-prepared-p50.svg) | Final prepared historical policy timings | Final run, separate from disk-backed mode |
| [`historical-disk-p50.svg`](historical-disk-p50.svg) | Final disk-backed historical timings | Final run, includes canonical retrieval |
| [`candidate-collector-p50.svg`](candidate-collector-p50.svg) | Heap versus research buffered collector | [`advanced-search-phase7g-r.md`](../../research/advanced-search-phase7g-r.md), 8 clustered queries, AVX2; production still uses heap |
| [`quantization-clustered-p50.svg`](quantization-clustered-p50.svg) and [`quantization-clustered-recall.svg`](quantization-clustered-recall.svg) | End-to-end latency and recall by score path | [`advanced-search-phase7d.md`](../../research/advanced-search-phase7d.md), 50K clustered cohort; these are separate axes and do not show score-bit error |
| [`index-construction-time.svg`](index-construction-time.svg) | Final benchmark index-build time by fixture class | Final run CSV; three-round medians, same index family |
| [`memory-rss.svg`](memory-rss.svg) | Process RSS readings across runs | Final run and Phase 7F; separate workloads, not a controlled comparison |

The charts cover exact versus approximate search, recall versus latency, candidate budgets, packed/cross-version storage, historical retrieval, collector cost, quantized scorer outcomes, index construction, memory, and final policies. Where the harnesses or machines differ, the chart title or subtitle states that boundary. Consult the full CSV and original notes before reusing a plotted number.
