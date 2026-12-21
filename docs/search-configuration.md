# Search configuration

ForgeExact remains the correctness oracle. Accelerated search is optional
and explicit. Callers choose a [`SearchPolicy`]. The engine does not route
queries automatically. ForgeRouter is reserved and is not implemented.

The results below include earlier research cohorts and their original
configuration. Use [`BENCHMARKS.md`](../BENCHMARKS.md) and the archived final
matrix for the last validation run; unlike this summary, it includes the
prepared and disk-backed final policy measurements side by side.

## Official names

| Name | Policy or path |
| --- | --- |
| ForgeExact | `SearchPolicy::Exact` and the existing exact APIs |
| ForgeSearch | Fast and Standard compressed candidate search |
| ForgePrecision | High-recall Method D shortlist, then sequential `f64` rerank |
| ForgeAdaptive | Feature-gated adaptive collector. Not a public default |
| ForgeHistory | Historical prepared and disk-backed search |
| ForgeStore | Content-addressed payloads behind historical search |

## Paths

| Path | API | When to use |
| --- | --- | --- |
| ForgeExact | `SearchPolicy::Exact`, `Collection::search`, `VersionStore::search_version`, `TurboVecIndex::search_exact`, `TurboVecVersionedIndex::search_exact` | The caller needs every stored row scored |
| Fast | `SearchPolicy::Fast` or `TurboVecConfig::fast()` (200 candidates) | Lower latency on workloads whose recall has been measured |
| Standard | `SearchPolicy::Standard` or `TurboVecConfig::standard()` (500 candidates) | Default accelerated setting |
| ForgePrecision | `SearchPolicy::high_recall()` or `SearchPolicy::HighRecall { size }` | Exhaustive compressed top-k, then sequential `f64` rerank |
| ForgeHistory prepared | `search_prepared` / `search_prepared_with_policy` | Latency-sensitive historical queries after `prepare_version` |
| ForgeHistory disk-backed | `search` / `search_with_policy` | Storage-efficient historical queries that reread canonical payloads |

Existing `TurboVecConfig` methods remain. Default candidate budgets stay 200
and 500. `TurboVecConfig::new(0)` and `SearchPolicy::high_recall_with_size(0)`
are rejected. Approximate hits are always reranked with VectorForge's exact
`f64` scores. Exact reranking does not recover a true neighbour that
compressed candidate selection never returned.

## ForgePrecision default

The approved public-alpha ForgePrecision path is exhaustive compressed
candidate selection (`try_compressed_topk_with_mask`), then sequential
`f64` rerank. Staged sign-plane shortlisting is retired from this policy.
Fast and Standard still use production `try_search_with_mask`.

The default for `SearchPolicy::high_recall()` is shortlist size 3,000.
The effective shortlist is `min(max(size, k), eligible unique contents)`.
Explicit sizes remain available through `SearchPolicy::HighRecall { size }`
and `SearchPolicy::high_recall_with_size`, including 2,000.
`SearchPolicy::HighRecallCompressed` is an alias of the same path.
None of these sizes is a recall guarantee.

Size 500 is not a reliable high-recall default. On the accepted GloVe-100
recovery slice, ForgePrecision size 500 reached measured recall 1.0000 at
p50 1.770 ms. That slice is one 50,000-vector subset of an easier
embedding set.

The strongest clustered evidence is different. On the accepted 7G-R
classic AVX2 run of 50,000 × 768 synthetic clustered vectors:

```text
ForgePrecision size=2000 recall=0.9900 p50=5.401 ms
ForgePrecision size=3000 recall=1.0000 p50=6.295 ms
ordinary TurboVec budget=500 recall=0.9060 p50=4.877 ms
```

Near-duplicate Method D needed size 2,000 to reach recall 0.9940 and
size 3,000 for the printed 1.0000 clustered-class result. Historical
budget 500 stayed at recall 0.9010 clustered and 0.2370 near.

Trade-offs on that clustered fixture: size 2,000 was the first point at
or above 0.99 recall, at 5.401 ms. Size 3,000 was the first printed
1.0000 point, at 6.295 ms. A larger shortlist scores more compressed
candidates and then more exact `f64` rows, so latency and temporary
candidate memory rise with the shortlist. Collections smaller than the
requested size shortlist every eligible row.

## Staged pruning versus exact ranking

Cloud run `50509589079` measured **compressed** staged-planes ranking against
exhaustive compressed scoring on an AVX-512 VNNI runner (AMD EPYC 9V45):

```text
k=10  recall=0.8000
k=50  recall=0.6400
k=200 recall=0.9200
```

Those figures are not collector-oracle correctness and not VectorForge
`f64` rerank recall. The classic AVX2 collector oracle on the same run
passed 10/10, including non-finite query rejection and partial-block
membership.

Matched cloud run `50514424130` on commit
`1c566892756b99529bb681fe082272d35529cbe8`, Intel Xeon 6975P-C,
AVX-512F/BW/VNNI/VBMI, 50,000 × 768, 100 queries, peak RSS 886,392 KiB.
Staged pruning was active (`index_layout_planes=true`). Mean throughput
at size 500 includes a cold derived-classic rebuild. These numbers are
not a universal recall guarantee.

```text
clustered  exact            recall=1.0000 p50=61.764 ms p95=64.253 ms
clustered  compressed 2000  recall=0.9920 p50=3.726 ms  coverage=0.9920
clustered  compressed 3000  recall=1.0000 p50=5.126 ms p95=6.365 ms
clustered  staged 3000      recall=0.9470 p50=7.623 ms
near       exact            recall=1.0000 p50=61.940 ms p95=64.088 ms
near       compressed 2000  recall=0.9940 p50=3.720 ms
near       compressed 3000  recall=1.0000 p50=5.008 ms p95=7.435 ms
near       staged 3000      recall=0.9470 p50=7.941 ms
```

On a planes cache the first exhaustive compressed query may rebuild a
classic blocked buffer (about 19 MiB at this shape). Later queries reuse
it. `OnceLock` makes that rebuild safe for concurrent `&self` search.
Mutations drop the derived cache.

## Public examples

```rust
use vectorforge::turbovec::{SearchPolicy, TurboVecConfig, TurboVecIndex};
use vectorforge::{Collection, Metric};

let mut collection = Collection::new(8, Metric::Dot)?;
collection.insert(1, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])?;
let index = TurboVecIndex::build(&collection)?;
let query = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

let standard = index.search(&collection, &query, 1, TurboVecConfig::standard())?;
let fast = index.search_with_policy(&collection, &query, 1, SearchPolicy::Fast)?;
let high = index.search_with_policy(&collection, &query, 1, SearchPolicy::high_recall())?;
let exact = index.search_with_policy(&collection, &query, 1, SearchPolicy::Exact)?;
```

## Measured recall, not a guarantee

Phase 5 cloud run `50182806899` measured recall@10 on 50,000 × 768 synthetic
fixtures. Spread and duplicate-heavy workloads reached 1.000 at budgets 200,
500 and 1000 for independent, shared-disk and shared-prepared search. The
clustered fixture did not:

| Engine | Version | Budget 200 | Budget 500 | Budget 1000 |
| --- | --- | ---: | ---: | ---: |
| Independent prepared | v0 / v1 | 0.728 / 0.768 | 0.904 / 0.910 | 0.970 / 0.970 |

Raising the budget from 200 to 500 to 1000 improved clustered recall. It did
not reach 0.99 on that fixture. These numbers are workload-specific.

On the accepted GloVe-100 recovery slice of 50,000 vectors and 100 queries,
ordinary internal search at budget 500 measured p50 2.748 ms and recall
1.0000. ForgeAdaptive at the same budget measured p50 0.566 ms and recall
1.0000. Those adaptive numbers stay research evidence. ForgeAdaptive
remains feature-gated.

## Unsupported metrics and dimensions

Accelerated indexes currently accept `Metric::Dot` only. Cosine and squared
Euclidean collections return `TurboVecError::UnsupportedMetric`. Dimensions
must be positive, divisible by 8, and at most TurboVec `MAX_DIM`; otherwise
build returns `TurboVecError::Incompatible`. Callers then use ForgeExact.
There is no hidden exact fallback inside an accelerated search call.

`--no-default-features` removes ForgeSearch entirely. ForgeExact remains
available.
