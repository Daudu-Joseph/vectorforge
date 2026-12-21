# Advanced search research, Phase 7I local review

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](../benchmarks/run-50678640229/README.md).

This note records the Phase 7I correctness-closure and
real-world validation preparation review. It is not a production
change, a safety sign-off, or a release. Default VectorForge
search behaviour is unchanged. No cloud job was dispatched. No
dataset was downloaded.

The accepted Phase 7H commit is
`03a3bf915d816e5c2183547deee257d09923ebd4`. The Phase 7G-R cloud
review remains `d28f8c94285c66d429d927d2f6eb0bec28c8a6ec`. Cloud
run [50388576953](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50388576953)
and the earlier failed-run records are unchanged. Stash
`phase7-tracked-backup` and worktree `[local path redacted]`
were left in place.

The laptop is an Intel i7-10510U with AVX2 and without AVX-512.
Laptop timings below are diagnostic. They are not a cloud claim.

The strongest validated clustered result remains canonical
Method D at 100% recall and 6.295 ms. The old 5.074 ms
SIMD-verify row is historical latency of a rank-margin heuristic.
Its printed recall was copied from sequential Method D size
4,000 and was not an independent 100% recall measurement.

## 1. Collector ordering

Compressed search uses the total order: higher score, then lower
slot. That is slot order. Canonical rerank still uses sequential
`f64` scores and logical-id order.

The previous admission rule was `score > hmin`. Equal scores at
the current threshold were not inserted. After a buffered
compact, a later equal score with a preferable slot could be
dropped. Heap replacement used the same strict `>` test.

Scalar admission now uses:

- heap: a higher score, or an equal score with a lower slot
- buffered: a higher score, or an equal score while the
  threshold is finite, then `compact_half` by the same total
  order

`-inf` padding still fails the buffered test. NaN never beats a
threshold. Non-finite queries are rejected before collection.

Each collector range visits slots in ascending order. Under that
visit order, a later equal score has a higher slot, so a SIMD
`score > hmin` prune is equivalent to the total-order admission
rule. Cross-range merge still uses score descending and slot
ascending. An earlier experiment that changed the SIMD prune to
`>=` admitted every tied lane and made 50,000-vector duplicate
heap search at budget 8,000 take about 1,102 ms. That prune was
reverted. The slow numbers from that experiment are not used.

Correctness is checked against an independent exhaustive oracle:
a full scan that never evicts, then a sort by compressed score
descending and slot ascending. Agreement between the heap and
buffered collectors is not the oracle.

Release oracle tests, `research-shortlist`:

```text
identical_scores_keep_the_lowest_slots ... ok
duplicate_vectors_and_top_k_boundary_ties ... ok
reverse_and_randomized_insertion_match_the_oracle ... ok
membership_mask_and_partial_blocks_match_the_oracle ... ok
floating_point_edge_magnitudes_match_the_oracle ... ok
candidate_budgets_through_two_hundred_match_the_oracle ... ok
candidate_budgets_through_eight_thousand_match_the_oracle ... ok
parallel_range_merge_matches_the_oracle ... ok
non_finite_queries_are_rejected_before_collection ... ok
9 passed; finished in 120.00s
```

The 8,000-budget sweep checks the buffered collector at every
`k` from 1 to 8,000 on 16,384 rows. The heap is checked at every
`k` through 512, then every 25th budget through 8,000, because a
heap replacement is `O(k)`. Debug builds ignore that sweep.

Local harness check:

```text
collector_oracle_k1 heap=true buffered=true
collector_oracle_k10 heap=true buffered=true
collector_oracle_k64 heap=true buffered=true
collector_oracle_k512 heap=true buffered=true
```

Tie-handling cost is not a paired before/after on one process.
The earlier laptop 50,000 clustered profile, before this
correction, was:

```text
budget=10   heap 4.321 ms  buffered 4.147 ms
budget=200  heap 4.971 ms  buffered 4.641 ms
budget=500  heap 7.346 ms  buffered 4.816 ms
budget=8000 heap 152.107 ms buffered 5.763 ms
```

The Phase 7I laptop remasure, 8 queries, 2 threads, AVX2, after
the scalar total-order change, was:

```text
collector fixture=clustered budget=10 heap_p50_ms=4.119 buffered_p50_ms=4.494 adaptive_p50_ms=4.434
collector fixture=clustered budget=50 heap_p50_ms=4.840 buffered_p50_ms=5.075 adaptive_p50_ms=4.953
collector fixture=clustered budget=100 heap_p50_ms=6.666 buffered_p50_ms=6.334 adaptive_p50_ms=6.488
collector fixture=clustered budget=200 heap_p50_ms=6.025 buffered_p50_ms=5.966 adaptive_p50_ms=6.195
collector fixture=clustered budget=500 heap_p50_ms=7.568 buffered_p50_ms=4.857 adaptive_p50_ms=5.038
collector fixture=clustered budget=1000 heap_p50_ms=14.851 buffered_p50_ms=5.306 adaptive_p50_ms=5.641
collector fixture=clustered budget=2000 heap_p50_ms=37.236 buffered_p50_ms=7.900 adaptive_p50_ms=6.768
collector fixture=clustered budget=4000 heap_p50_ms=89.964 buffered_p50_ms=6.639 adaptive_p50_ms=6.529
collector fixture=clustered budget=8000 heap_p50_ms=254.803 buffered_p50_ms=8.808 adaptive_p50_ms=6.938
```

Heap budget 8,000 moved from 152.107 ms to 254.803 ms on this
laptop. Buffered budget 8,000 moved from 5.763 ms to 8.808 ms.
Laptop variance is large. These rows are diagnostic, not a
cloud claim. Production search still uses the heap.

## 2. Adaptive collector

`research-adaptive-collector` is off by default. Production
`try_search_with_mask` is unchanged. Research compressed top-k
still uses the buffered collector whenever `2 * want < n_allowed`.
The adaptive API keeps the heap below budget 200 and uses the
buffered collector from 200, and only when `2 * want < n_allowed`.

That cut is taken from the measurements, not assumed in advance.
On the 50,000 clustered laptop sample, heap was faster at
budgets 10 and 50, nearly tied at 200, and clearly slower from
500. On 50,000 duplicates, buffered was already faster at 200.
On 4,096 clustered rows, buffered was slightly faster from 50
to 100 and clearly faster from 200, at both 1 and 2 threads.
AVX-512 was not measured. A later policy can split by
architecture, thread count, allowed-row count and budget if
those measurements exist. This checkpoint keeps the single
budget-200 cut.

## 3. SIMD verification branch

The experimental bounded SIMD verifier is preserved. The old
rank-margin verifier is not adopted. Canonical sequential `f64`
is the authoritative refinement method for the next benchmark.

The current research bound is
`γ_{4n} Σ |q_i r_i|`, with
`γ = (4n · ε/2) / (1 - 4n · ε/2)`. A candidate is kept when
`estimate + bound >= kth_estimate - kth_bound`. Local check:

```text
simd_bound abs_sum=6.821408e2 bound=2.326513e-10 simd_seq_abs=2.274e-13 within=true
simd_verify_parity ids=true score_bits=true
```

This is not a correctness guarantee. Bound construction rounds
in `f64`. Interval endpoints `estimate ± bound` also round, and
can move inward. Fused multiply-add, subnormal flushing, and a
kernel change would require the bound to be rebuilt with
directed rounding or `nextafter` before any exclusion claim.
Further SIMD verification optimization is not the next task
unless profiling shows a credible route past sequential
canonical scoring. The justified path was already slower than
sequential Method D on the laptop smoke.

## 4. AVX-512 preflight

Local preflight on this laptop:

```text
cpu kernel=Avx2 avx2=true avx512f=false avx2_f64=true planes_env=unset threads=2
arch_check name=avx512f status=not_executed
stop,reason=avx512_unavailable
```

The expensive planes workloads were not started. No processor
was hunted.

A later authorized AVX-512 job should run
`benchmarks/advanced-search-phase7g/run_avx512_preflight.sh`
or `PHASE7G_MODE=avx512_preflight`. If `avx512f` is absent, the
script records `not_executed` and stops. If it is present, the
short preflight covers native planes cache construction,
packed-row reconstruction, derived classic-cache reconstruction,
compressed top-k at large candidate budgets, native production
planes search, collector correctness against the independent
oracle, cache invalidation, cold and warm latency, and
additional retained memory. Do not dispatch that job without
separate authorization and billing confirmation.

## 5. GloVe-100 preparation

No dataset was downloaded. Files would live under
`[local path redacted]`, outside git.

ANN-Benchmarks GloVe-100 is the first practical real-world
candidate. Confirmed from public pages and a HEAD request,
without fetching the body:

| Field | Value |
| --- | --- |
| Download | `http://ann-benchmarks.com/glove-100-angular.hdf5` |
| Size | 485,413,888 bytes |
| Last-Modified | Mon, 09 Dec 2024 01:21:26 GMT |
| ETag | `"9ef1a69a639809d4ae43efd5e6707fa1-58"` |
| Source vectors | Stanford `glove.twitter.27B.100d.txt` from `glove.twitter.27B.zip` |
| Packaging code | ANN-Benchmarks, MIT |
| Vector licence | GloVe PDDL 1.0 |
| Train / test | 1,183,514 / 10,000 |
| Dimension | 100 |
| Packaged metric | angular, implemented as cosine distance `1 - dot(a,b)/(|a||b|)` |
| Ground truth | brute-force top-100 neighbours of the test split against the full train split |
| Split | `sklearn.train_test_split(..., test_size=10000, random_state=1)` |

The Stanford zip HEAD requests timed out, so the Twitter 1.42 GB
and 6B 822 MB archive sizes were not reconfirmed from live
headers. The packaged 463 MiB HDF5 is the more economical first
file: it already has 100-d vectors, a held-out query split, and
does not require the full Twitter or 6B archives.

The accelerated engine currently accepts `Metric::Dot` only.
`TurboVecIndex::build` rejects `Metric::Cosine`. Raw GloVe
vectors are not unit length. Raw dot product is not a substitute
for angular or cosine distance. After download approval:

1. Record URL, size, checksum, licence, dimension, metric and
   split.
2. Take a controlled 50,000-vector train subset and at least
   100 held-out queries.
3. If the vectors are not unit length, L2-normalize them and
   document that transformation. Cosine ranking of non-zero
   vectors then matches dot product of the normalized rows.
4. Recompute exact neighbours for that subset. The packaged
   full-dataset neighbour lists are not valid for the subset.
5. Compare pinned upstream TurboVec, Phase 6 internal TurboVec,
   the corrected adaptive collector, canonical Method D, and
   exact `f64`. Report recall, latency, throughput, memory,
   storage and candidate survival.

Do not download until separately authorized.

## 6. Historical search

The accepted 50,000-vector cloud results are unchanged:

```text
near Method D prepared size=4000 recall=1.0000 p50=9.659 ms
near Method D disk size=4000 recall=1.0000 p50=34.782 ms
```

Laptop historical timings are diagnostic and much slower than
that cloud run. They are not a replacement for 9.659 ms or
34.782 ms.

Storage-backed retrieval was profiled separately from compressed
search and exact scoring, 8 queries, 2 threads, size 4,000:

```text
historical_profile fixture=near rows=4096 size=4000 shortlist_ms=2.166 retrieve_ms=245.759 score_ms=8.842
historical_profile fixture=clustered rows=4096 size=4000 shortlist_ms=1.840 retrieve_ms=232.767 score_ms=8.148
historical_profile fixture=near rows=50000 size=4000 shortlist_ms=8.935 retrieve_ms=252.444 score_ms=8.397
```

On this laptop, payload retrieval dominates. Sequential scoring
of 4,000 rows is about 8 ms. `read_direct_payloads` already
opens each needed segment once and still seeks, reads and hashes
each requested object. Candidate slots are not stored in
segment-ordinal order, so physical locality is weak. A bounded
prepared cache would avoid the disk path. None of those changes
is approved here. Integrity checks and canonical storage
formats stay as they are.

Near-duplicate recall at budget 500 remains open on the
accepted cloud run. Size 4,000 recovered recall on that
synthetic fixture.

## 7. Production-readiness checklist

Mandatory release blockers:

- Collector correctness against the independent score-and-slot
  oracle, including ties, masks, partial blocks and parallel
  merge.
- AVX2 validation of production search and the research
  compressed path.
- AVX-512 validation of native planes construction, packed
  rebuild, derived classic cache, compressed top-k, production
  planes search and invalidation. Currently outstanding.
- Scalar fallback on a host without AVX2.
- Real-world embedding performance on a licensed set, with the
  metric transformation documented and subset ground truth
  recomputed. Currently unscored.
- Historical search: prepared and storage-backed rows kept
  separate; near-duplicate recall at small budgets still open;
  storage-backed Method D above 10 ms on the accepted cloud
  run.
- Numerical correctness: sequential `f64` remains authoritative;
  NaN and infinity rejected; SIMD exclusion not claimed.
- Unsafe-code audit of the SIMD load and cache-slice paths.
- Persistence and recovery of collection files, object segments
  and named versions.
- Memory consumption of prepared caches, derived classic
  caches and collector slots.
- Documentation and attribution: Apache-2.0 for VectorForge,
  MIT and upstream credit for TurboVec.

Optional performance improvements, not release blockers:

- Adaptive heap/buffered collector as a production default.
- SIMD verification faster than sequential Method D.
- Historical locality, batched integrity verification, or a
  bounded prepared cache.
- Closing the 5 ms stretch target.

## 8. Checks

```text
cargo fmt -p vectorforge -- --check
FMT_EXIT=0
cargo clippy --all-targets --target-dir target --jobs 4 -- -D warnings
CLIPPY_EXIT=0
cargo test --target-dir target --jobs 4
208 unit, 8+8+9+12+8 integration, 3 doctests
TEST_EXIT=0
cargo build --target-dir target --jobs 4
BUILD_EXIT=0
cargo test --release --manifest-path crates/turbovec/Cargo.toml --features research-shortlist --target-dir target --jobs 4 --lib collector_oracle -- --test-threads=1
9 passed
cargo test --manifest-path crates/turbovec/Cargo.toml --features research-adaptive-collector --target-dir target --jobs 4 --lib collector_oracle -- --test-threads=1
8 passed; 1 ignored in debug
cargo test --manifest-path benchmarks/advanced-search-phase7g/Cargo.toml --target-dir target --jobs 4
3 passed
PHASE7G_MODE=check
check complete
PHASE7G_MODE=avx512_preflight
arch_check name=avx512f status=not_executed
```

`cargo clippy` on the TurboVec crate with `-D warnings` still
reports existing upstream lints. That crate was not reformatted.

## 9. Remaining blockers

- Native AVX-512 planes validation is untested.
- Real embeddings are unscored.
- Historical near-duplicate recall at budget 500 is low.
- Storage-backed historical Method D is above 10 ms at size
  4,000 on the accepted cloud run.
- The SIMD exclusion bound is not rounded outward.
- Production defaults are unchanged.

This checkpoint stops at the local review. No cloud dispatch,
dataset download, merge, or publication.
