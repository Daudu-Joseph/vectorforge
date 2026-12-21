# Ticket 24R Phase 5B evaluation (incomplete)

This ticket is still open. The current evidence supports retaining the existing construction default. This note separates measured results from unrun requirements.

## Changes and correctness

The earlier export validation and exact-ground-truth checks remain in `examples/hnsw_benchmark.rs`. An existing export is reused only after metadata and bytes match; older metadata is rejected without modifying its files. The hnswlib scripts reject metrics other than dot product. `GraphFootprint` now includes cosine norm capacity, and `SearchWorkspace::allocated_heap_bytes` estimates scratch capacities. A test checks those estimates. A workspace regression test now covers error recovery, distinct queries and k/ef settings, fresh/reused result and counter equality, and concurrent independent searches. Existing generation rollover coverage remains.

The regression suite does not yet test every requested export corruption case. Dedicated tests for missing companions, bad lengths, wrong parameters/checksums, stale truth, valid reuse, and Python metric rejection remain open. Phase 4 artifact files were only read for SHA-256 inventory and were not written by this work.

## Release measurements actually run

Machine/configuration: Windows workstation, rustc/cargo 1.100.1, release profile, SSE2 only, no AVX2/FMA. Command:

```text
cargo run --release --locked --target-dir target --jobs 4 --example hnsw_phase3 -- phase5
```

The first complete release run emitted the following one-run search-path result for the harness's 1,000 x 768 spread graph, M=16, efConstruction=128, efSearch=128, k=10. It used 150 measured calls per mode, one process, and 30 queries cycled across five passes. These are not three independent trials:

```text
fresh p50 2,322,900 ns; p95 3,073,200 ns
buffer-copy p50 2,316,900 ns; p95 3,113,300 ns
workspace p50 2,306,900 ns; p95 3,064,600 ns
expansions 133
```

From these single-run medians, reusable workspace was 0.7% faster than fresh scratch; buffer reuse was 0.3% faster. Tail values are close and do not establish a reliable improvement. These paths do not isolate a faithful allocating-copy control yet. Query-call throughput can be calculated as roughly 431, 432, and 434 queries/s respectively, but is the reciprocal of the one-call median, not measured batch throughput.

The rerun with raw output redirected to `[local path redacted]` completed all experiment sections. Its artifact contains PowerShell's native stderr diagnostic records along with program output, so it is preserved as raw evidence but is not a clean machine-readable benchmark file. Key results from that run:

| Fixture/policy | Build ns | query p50 ns | layer0/any | strict recall | scores | expansions |
|---|---:|---:|---:|---:|---:|---:|
| spread 1,000x768 current | 5,680,797,200 | 2,597,600 | 1000/1000 | 196/200 | 2,569,442 | 124,999 |
| spread 1,000x768 hnswlib-style | 2,437,766,100 | 2,391,000 | 1000/1000 | 196/200 | 844,738 | 125,019 |
| clustered 1,000x768 current | 3,597,236,000 | 927,700 | 1000/1000 | 200/200 | 1,407,284 | 125,017 |
| clustered 1,000x768 hnswlib-style | 1,482,248,800 | 1,217,300 | 1000/1000 | 198/200 | 583,717 | 125,462 |

These are single construction timings and one set of query samples, not three measured trials. The policy combines equality behavior, backfill, and short-list handling; it does not isolate each effect. The orthogonal deterministic regression fixture already shows the combined hnswlib-style policy reaches 160/160 versus 149/160 but loses strict recall from 40/40 to 35/40. The old eight-group fixture has four distinct directions and is still not corrected/preserved under separate names. The requested expanded fixtures, tie-aware recall, hit counts, zero-in-degree, degree, and multiple seeds are not complete.

## Interpretation and API

Keep current defaults. One local fixture shows hnswlib-style selection substantially reduces scoring and construction time, but the clustered query p50 worsened and strict recall fell by two hits; the orthogonal fixture loses five hits. The evidence does not justify adopting that policy globally.

`HnswIndex::build` and `search` are production-facing paths. `build_selecting`, pair tracing, adjacency-copy controls, and experimental repairs are research instrumentation and should eventually move behind a research/benchmark boundary. `SearchWorkspace` is a plausible caller-managed API, but needs documentation for retained memory, non-sharing across simultaneous calls, remaining per-search allocations, and compatibility expectations before it is treated as stable. This ticket did not remove or redesign public methods.

The reusable workspace still allocates result vectors, per-layer result vectors, entry vectors, and the returned hit vector. `allocated_heap_bytes` is a capacity estimate and excludes allocator metadata; process RSS/peak RSS are separate and were not captured in these Phase 5 runs. In Phase 6, the opt-in pair cache gained a 4,096-entry per-insertion ceiling and fallible reservation; its three-trial result is in `ticket-24-search-performance-phase6.md`. The f32 loop remains an isolated microbenchmark; public scores remain sequential f64.

## Verification

After the added workspace test, the ordinary locked suite passed: 201 unit, 45 integration/harness, and 3 doc tests (249 total). Clippy with `-D warnings` and `cargo fmt --all -- --check` passed. The alternate `vectorforge_public_score` test build passed the prior 248-test suite; it ran before the latest workspace test was added. Re-run that configuration before closure. Build and dependency-tree checks passed before the latest small test/API-control changes and should also be rerun at closure.

## Remaining acceptance work

Phase 5B is not complete. Still required: clean raw benchmark capture; three interleaved release trials for A-C and D-F; 1,000x128, 1,000x768, and feasible 10,000x128 workloads; query p50/p95 and real throughput; topology/score-bit/counter equivalence across traversal variants; a faithful allocating-copy versus reused-copy versus borrowed comparison; corrected duplicate-group fixture plus preserved historical case; independent construction-policy tests and required metric/seed cases; full export-integrity regression suite; Python metric tests; process memory observations; alternate-config rerun after latest changes; final build and dependency checks.

The full prior Phase 5 campaign (including 50,000x768) was not repeated. No cloud compute, paid services, dependencies, unsafe code, persistence changes, commit, push, or merge were used.
