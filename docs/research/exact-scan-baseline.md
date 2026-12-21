# Exact-scan baseline

This is one laptop, one release build, and the current in-memory scan. It is not a comparison with another database. Synthetic vectors are not a model of real embeddings.

The numbers were measured against library commit `dff0e27011a79a48c24f9a6d8f80916f3d8ccac4`. `src/lib.rs` was not edited after that commit. The harness, its tests, and this note were an uncommitted working tree at measurement time. This commit is that harness snapshot. No timing code was changed after the run.

The anchor table is five separate runs. Every other configuration in the following table is one run. A one-run result inside the anchor's p50 range is not a measured difference.

## Environment

- rustc 1.100.1, cargo 1.100.1
- Release profile, default flags. `RUSTFLAGS` was unset. No extra SIMD flags.
- Windows 11 Pro, build 10.0.26300
- Intel Core i7-10510U, 4 physical cores, 8 logical processors
- 16,185 MB visible memory. About 7,619 MB free before the reported run
- The editor and the operating system stayed open. No other application was closed
- The benchmark process is single-threaded. Cargo used 4 jobs only while compiling

## Method

Seed `0x5646303400000001`. SplitMix64 fills each component from 24 bits mapped onto `[-1, 1]`. Identifiers are `0..n`. Rows are generated, then queries, before the timer starts. Cosine rows and queries with a zero `f64` norm get `1.0` in the first component.

Each trial uses a new collection. Insertion time includes validation, copying, the identifier map, and capacity growth. It is a total for that trial, not a worst-case insert. Ten warmup queries are not included in the search times. One hundred queries are. Printing is outside the query timer. The first hit is passed to `std::hint::black_box`.

Percentiles are nearest-rank: sort the 100 latencies and take `ceil(percent / 100 * 100) - 1`. A p99 from 100 queries is the upper end of that sample, not a long-run tail. The anchor case is five separate process runs. The other rows are one run each. A gap inside the anchor's run-to-run range is not treated as a difference.

No CPU profile was taken. A change in time is an observation. It does not by itself name the limiter.

## Anchor

10,000 vectors, dimension 128, dot product, k = 10. Raw payload 5,120,000 bytes.

| Run | Insert | Vectors / s | p50 | p95 | p99 | Min | Max | Queries / s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12.495 ms | 800,314 | 11.203 ms | 20.459 ms | 25.471 ms | 9.619 ms | 27.526 ms | 75.5 |
| 2 | 10.699 ms | 934,702 | 14.863 ms | 17.581 ms | 20.153 ms | 9.629 ms | 24.450 ms | 73.4 |
| 3 | 10.444 ms | 957,515 | 12.743 ms | 18.215 ms | 18.544 ms | 9.527 ms | 20.985 ms | 74.5 |
| 4 | 10.645 ms | 939,391 | 11.636 ms | 18.870 ms | 23.222 ms | 9.632 ms | 23.301 ms | 73.0 |
| 5 | 10.888 ms | 918,468 | 10.243 ms | 17.299 ms | 17.739 ms | 6.891 ms | 19.448 ms | 88.8 |

Median of the five p50 values: 11.636 ms. Range: 10.243 ms to 14.863 ms. Median of the five query throughputs: 74.5 queries/s. Every trial returned 10 hits and recorded 0 errors.

Insert time per vector, using the median insert total, is about 1.07 µs. That average includes growth. It is not a worst-case figure.

## Single runs around that anchor

| Name | Rows | Dim | Metric | k | Payload bytes | Insert | p50 | Queries / s | Errors |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rows-1k | 1,000 | 128 | dot | 10 | 512,000 | 1.052 ms | 1.026 ms | 921.1 | 0 |
| rows-50k | 50,000 | 128 | dot | 10 | 25,600,000 | 58.273 ms | 54.408 ms | 15.8 | 0 |
| dim-32 | 10,000 | 32 | dot | 10 | 1,280,000 | 3.964 ms | 6.950 ms | 156.8 | 0 |
| dim-384 | 10,000 | 384 | dot | 10 | 15,360,000 | 47.725 ms | 29.323 ms | 31.4 | 0 |
| dim-768 | 10,000 | 768 | dot | 10 | 30,720,000 | 60.471 ms | 57.890 ms | 16.0 | 0 |
| cosine | 10,000 | 128 | cosine | 10 | 5,120,000 | 16.287 ms | 16.333 ms | 59.3 | 0 |
| squared | 10,000 | 128 | squared L2 | 10 | 5,120,000 | 15.217 ms | 11.716 ms | 82.0 | 0 |
| k-1 | 10,000 | 128 | dot | 1 | 5,120,000 | 11.508 ms | 10.820 ms | 85.6 | 0 |
| k-100 | 10,000 | 128 | dot | 100 | 5,120,000 | 13.964 ms | 10.383 ms | 87.0 | 0 |

## What the times did

Search p50 rose from 1.026 ms at 1,000 rows to 54.408 ms at 50,000 rows, about fifty times the rows and about fifty times the p50, in these single runs. Dimension 384 to 768 doubled the p50 (29.323 ms to 57.890 ms). Dimension 32 to 768 is a 24-fold increase in width and about an 8-fold increase in p50, so fixed work per row is still visible at dimension 32. That is consistent with a full scan. It was not confirmed with a profile.

The cosine run's p50, 16.333 ms, sits above the anchor p50 range. That is one run, not five interleaved runs, so it is not a settled gap. The squared-distance p50, 11.716 ms, sits inside the anchor range. k = 1 and k = 100 also sit inside that range, which fits a scan that scores every row and only then truncates. It does not prove that truncation is free.

## Memory

Raw payload is `n * d * 4` and is the Payload column. It is not process memory.

The benchmark process working set, sampled about five times a second, reached 67,096,576 bytes. That sample can miss a sharper peak. It includes code, queries, and the allocator. Identifier capacity, hash-map overhead, and the sort buffer were not measured separately. A hit record is 16 bytes of `u64` plus `f64` if the compiler keeps that layout. The stable sort may allocate another buffer. Those are descriptions, not measurements.

## Correctness beside the timer

Before timing, the harness checks the hand case: query `[1, 1]` returns id 103 at score 11 and id 102 at score 7. It also checks 16 synthetic rows of dimension 4 against a separate dot-product loop. The large trials check that each query returned `min(k, n)` hits. They do not recompute every large score from scratch. Agreement with that hand case is not a claim that all 50,000-row scores were checked against an independent proof.

## Reproduce

From a release build of the `baseline_benchmark` example, run `--smoke` first and `--matrix` second. Pass `--out` with a directory outside the source tree. The same seed rebuilds the same bytes. The times will not match exactly. Do not put timing limits in CI.
