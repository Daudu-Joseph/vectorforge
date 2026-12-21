# Packed storage benchmark

This compares two VectorForge formats on the same logical collections. Version 1 (`VFCL`) stores every record's payload. Packed version 1 (`VFPK`) stores each distinct payload once and points at it with a `u32` ordinal. It is not a comparison with another database. The vectors are synthetic. A repeated payload here was generated on purpose. It is not a measurement of duplication in real embeddings.

The library revision under test is `0bdd0226234171d904557830c9ac6caa228c3799`, the merge of packed storage. The benchmark harness was an uncommitted working tree on `feat/deduplication-benchmarks` when these numbers were taken. No production storage format was changed to improve a number.

## Execution incident

The first attempt at the 10,000-record matrix lost its process before it wrote a results file. Exit code 1. A few filesystem-layout notes from that attempt were overwritten by the successful rerun of the same workloads. No timing from that attempt is included below.

Completed result files were kept. Successful workloads were not run again to chase a faster sample.

## Environment

- rustc 1.100.1 (20ddd0171 2026-11-25), cargo 1.100.1 (3acc79c0c 2026-11-05)
- Direct dependency: `sha2` 0.11.3. No dependency was added for this benchmark.
- Release profile, default flags. `RUSTFLAGS` was unset. The example was compiled with 4 jobs.
- Windows 11 Pro, build 10.0.26300. NTFS. The benchmark directory was outside the source tree.
- Intel Core i7-10510U, 4 physical cores, 8 logical processors, 16,185 MB visible memory.
- Before the 50,000-record stage, about 6,347 MB was free. During a later workload in that stage, about 4,592 MB was free and about 101 GB was free on the data volume. The editor and the operating system stayed open. No other application was closed, and the system file cache was not flushed.
- The benchmark process is single-threaded.

## Method

Duplicate-payload rate means `1 - unique_payload_count / logical_record_count`. The harness draws the unique payloads first from SplitMix64, checks that their `f32` bits are distinct, then assigns logical records. The base seed is `0x5646303400000001`, mixed with the logical count, dimension, rate, and layout so each workload is reproducible. Components use 24 bits mapped onto `[-1, 1]`. A row whose `f64` norm is zero gets `1.0` in the first component, including dot-product runs, so the same rows are valid for cosine. Logical ids are `0..N-1`. The primary matrix interleaves references (`i mod U`). One smoke workload groups equal payloads into blocks. Both formats receive the same collection.

Dataset generation is outside the timers. One encode and decode of each format is discarded as warmup. Timed encoding starts from an empty `Vec`, so buffer growth is included. Save time includes a second encode plus flush, `sync_all`, and rename. On Windows that path does not sync the parent directory. Every timed save was the first save: the destination did not already exist. One extra packed replacement, on the 32-record smoke collection only, took 9.1 ms after a first save of 7.7 ms. Loads ran after those saves, so the file cache was warm. This is not a cold-cache result and not a power-loss result.

Odd-numbered trials encode and save version 1 first. Even-numbered trials do the packed file first. The 10,000-record matrix and the low-dimension matrix used five trials, so version 1 ran first three times and packed ran first twice. The 50,000-record matrix used three trials. Medians are nearest-rank. Ranges below are the minimum and maximum of those trials. A gap inside the range is not treated as a difference.

Search uses the collection returned by load, k = 10, dot product, except the smoke rows that request cosine or squared Euclidean distance. Primary search used 40 queries. Low-dimension search used 20. The 50,000-record search used 10. A p95 of a short query list is only the upper end of that list.

Correctness ran before the timers. For every workload the version-1 encoding of the in-memory collection matched the version-1 encoding after a version-1 decode and after a packed decode. Search hits for the timed queries matched across those three collections. Each timed load's first query matched the in-memory search. A mismatch would have stopped the run. The hand-checked scores for a three-record fixture live in the harness tests. On the large collections this is a differential check against the existing exact scan, not a separate mathematical proof.

File length is `metadata.len` and matched the formulas on every timed row:

- version 1: `20 + N × (8 + 4D)`
- packed: `28 + U × (32 + 4D) + N × 12`

`fsutil file layout` was read for selected files. The `$DATA` allocated size is the cluster rounding of that stream. It is not the same number as the file length, and it is not process memory.

Both formats fit the existing limits. 50,000 vectors of dimension 768 are 153,600,000 payload bytes, under the 256 MiB payload cap. The packed record table is `N × 12` and is overflow-checked but not capped at 256 MiB. At dimension 1 that table can be hundreds of megabytes while the payload is still under the cap. These workloads do not reach that case, and the cap was not raised.

## Storage

Percent reduction is `(VFCL - VFPK) / VFCL`. A negative percent means the packed file is larger. Every length matched the formula.

### 10,000 records, interleaved, dot product

| Dimension | Duplicate rate | Unique | VFCL bytes | VFPK bytes | Reduction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0% | 10,000 | 5,200,020 | 5,560,028 | −6.92% |
| 128 | 10% | 9,000 | 5,200,020 | 5,016,028 | 3.54% |
| 128 | 25% | 7,500 | 5,200,020 | 4,200,028 | 19.23% |
| 128 | 50% | 5,000 | 5,200,020 | 2,840,028 | 45.38% |
| 128 | 90% | 1,000 | 5,200,020 | 664,028 | 87.23% |
| 128 | 99% | 100 | 5,200,020 | 174,428 | 96.65% |
| 384 | 0% | 10,000 | 15,440,020 | 15,800,028 | −2.33% |
| 384 | 10% | 9,000 | 15,440,020 | 14,232,028 | 7.82% |
| 384 | 25% | 7,500 | 15,440,020 | 11,880,028 | 23.06% |
| 384 | 50% | 5,000 | 15,440,020 | 7,960,028 | 48.45% |
| 384 | 90% | 1,000 | 15,440,020 | 1,688,028 | 89.07% |
| 384 | 99% | 100 | 15,440,020 | 276,828 | 98.21% |
| 768 | 0% | 10,000 | 30,800,020 | 31,160,028 | −1.17% |
| 768 | 10% | 9,000 | 30,800,020 | 28,056,028 | 8.91% |
| 768 | 25% | 7,500 | 30,800,020 | 23,400,028 | 24.03% |
| 768 | 50% | 5,000 | 30,800,020 | 15,640,028 | 49.22% |
| 768 | 90% | 1,000 | 30,800,020 | 3,224,028 | 89.53% |
| 768 | 99% | 100 | 30,800,020 | 430,428 | 98.60% |

### Low dimension, 10,000 records

| Dimension | Duplicate rate | Unique | VFCL bytes | VFPK bytes | Reduction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0% | 10,000 | 200,020 | 560,028 | −179.99% |
| 3 | 50% | 5,000 | 200,020 | 340,028 | −70.00% |
| 3 | 90% | 1,000 | 200,020 | 164,028 | 17.99% |
| 3 | 99% | 100 | 200,020 | 124,428 | 37.79% |
| 32 | 0% | 10,000 | 1,360,020 | 1,720,028 | −26.47% |
| 32 | 25% | 7,500 | 1,360,020 | 1,320,028 | 2.94% |
| 32 | 50% | 5,000 | 1,360,020 | 920,028 | 32.35% |
| 32 | 90% | 1,000 | 1,360,020 | 280,028 | 79.41% |

### 50,000 records, dimension 768

| Duplicate rate | Unique | VFCL bytes | VFPK bytes | Reduction |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 50,000 | 154,000,020 | 155,800,028 | −1.17% |
| 25% | 37,500 | 154,000,020 | 117,000,028 | 24.03% |
| 50% | 25,000 | 154,000,020 | 78,200,028 | 49.22% |
| 90% | 5,000 | 154,000,020 | 16,120,028 | 89.53% |
| 99% | 500 | 154,000,020 | 2,152,028 | 98.60% |

The smoke collection of 32 records at dimension 8 was 1,300 version-1 bytes. With no duplicates the packed file was 2,460 bytes. With 16 unique payloads it was 1,436 bytes either interleaved or grouped. Grouping changes which record points where. It does not change the length when the unique count is the same.

Selected `$DATA` allocated sizes, which are not the file lengths:

| File length | Allocated `$DATA` |
| ---: | ---: |
| 1,300 | 4,096 |
| 5,200,020 | 5,201,920 |
| 30,800,020 | 30,801,920 |
| 31,160,028 | 31,162,368 |
| 430,428 | 434,176 |
| 154,000,020 | 154,001,408 |
| 155,800,028 | 155,803,648 |
| 2,152,028 | 2,154,496 |

Header bytes are 20 versus 28. Each unique object adds a 32-byte content id. Each logical record adds an 8-byte id in both formats, and the packed record also adds a 4-byte ordinal. The payload itself is `4D` bytes per stored copy.

## Break-even

Packed storage is smaller when `28 + U × (32 + 4D) + N × 12` is strictly less than `20 + N × (8 + 4D)`. For a large `N`, ignoring the 8-byte header gap, that threshold is `1 - (D - 1) / (D + 8)`, which is the same quantity as `9 / (D + 8)`. The approximate column below is that value. The exact columns include the header gap and an integer unique count. Those calculated rates are not all timed workloads. The timed workloads are the tables above. The approximation is not a timing threshold.

The largest unique count that still makes the packed file smaller, for these logical counts:

| Dimension | Approximate rate | Rate at N = 10,000 | Max unique at N = 10,000 | Rate at N = 50,000 |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0.818182 | 0.818300 | 1,817 | 0.818200 |
| 32 | 0.225000 | 0.225100 | 7,749 | 0.225020 |
| 128 | 0.066176 | 0.066200 | 9,338 | 0.066180 |
| 384 | 0.022959 | 0.023000 | 9,770 | 0.022960 |
| 768 | 0.011598 | 0.011600 | 9,884 | 0.011600 |
| 1,536 | 0.005829 | 0.005900 | 9,941 | 0.005840 |

Dimension 1,536 was calculated and not timed. The three-record, two-object, dimension-3 example is 80 version-1 bytes and 152 packed bytes. No positive unique count makes that tiny packed file smaller. That is the formula, not a failed encoder.

A 32-byte name is a large fraction of a 12-byte payload and a small fraction of a 3,072-byte payload. That is why a wide vector crosses into a smaller packed file at a lower duplicate rate. The measured lengths follow that curve: dimension 3 is still larger at 50% duplicates and smaller at 90%; dimension 32 is slightly smaller at 25%; dimension 128 is already smaller at 10% and larger at 0%.

## Time

Times are milliseconds. The pair is version 1, then packed. The range is the min and max trial.

Encoding was slower for the packed format in every workload, and the trial ranges did not overlap. At 10,000 by 768 and no duplicates, version 1 took 26.9 ms (18.7–35.8) and packed took 281.3 ms (253.9–303.6). At 99% duplicates the packed encode was still 199.4 ms (191.2–237.3) against 26.5 ms (21.7–34.1). At dimension 3 and no duplicates, version 1 took 0.32 ms (0.23–0.45) and packed took 10.2 ms (9.1–12.1). Hashing every logical row with the public content-id function, once per workload and not inside the encode timer, took 222 ms for that 10,000 by 768 unique case and 191 ms at 99% duplicates. The separate loop is not a production profiling result. It is consistent with hashing each logical row, including repeats, being most of the packed encode. The smaller output does not remove that pass.

Decoding verifies each stored object hash and then inserts every logical row. With no duplicates that verification dominates: 10,000 by 768 took 54.1 ms (44.0–67.0) for version 1 and 294.4 ms (272.6–375.3) for packed. At 99% duplicates the ranges overlapped (38.1–55.6 versus 25.0–55.0). The 50,000 by 768 case is clearer because the files are larger. With no duplicates, decode was 211 ms (200–410) versus 2,120 ms (1,607–2,792). At 99% duplicates, packed decode was faster and the ranges did not overlap: 251 ms (202–252) versus 141 ms (135–152).

Save time includes another encode plus the disk sync. It varies by seconds even for the same format. At 10,000 by 768 and no duplicates the ranges overlapped (1.11–1.55 s versus 1.18–1.90 s). At 99% duplicates they did not: version 1 was 1.16 s (0.94–1.59) and packed was 0.25 s (0.23–0.33). At 50,000 by 768 and no duplicates, packed save was slower with no overlap (4.69 s, range 4.45–5.15, versus 7.32 s, range 5.98–7.97). At 99% duplicates packed save was faster with no overlap (5.50 s, range 4.95–5.79, versus 1.49 s, range 1.27–1.54). At 25% duplicates the 50,000-record save ranges overlapped. Dimension 3 saves stayed on the order of 10–30 ms. There the packed file is larger at low duplication, and packed save was slower at 0% and 50% with no overlap. A smaller file can shorten the sync. It does not repay the hash on a tiny collection, and a single noisy save is not a disk profile.

Search after load is the same in-memory scan either way. Across the five-trial matrix, every search p50 range overlapped. Representative medians, version 1 then packed: 10,000 by 128 at 0% duplicates, 5.59 ms and 5.87 ms; 10,000 by 768 at 99%, 33.4 ms and 28.3 ms; 50,000 by 768 at 0%, 203 ms and 200 ms; at 99%, 176 ms and 175 ms. The 50,000-record search ranges also overlapped. Nothing here shows that a smaller file makes the scan faster. Both loads rebuild every logical row.

## Memory

Logical payload bytes are `N × D × 4` for both formats after load. Unique payload bytes are `U × D × 4` and describe the packed object table, not the loaded collection.

`WorkingSet64` was read once, while the in-memory collection and both encoded buffers for a 0% duplicate workload were still alive. It is one sample, not a peak, and it was not repeated at high duplication.

| Workload | Logical payload | Sampled working set |
| --- | ---: | ---: |
| 10,000 × 128, 0% | 5,120,000 | 26,595,328 |
| 10,000 × 384, 0% | 15,360,000 | 70,471,680 |
| 10,000 × 768, 0% | 30,720,000 | 132,141,056 |
| 50,000 × 768, 0% | 153,600,000 | 624,177,152 |

The 50,000-record sample is about the logical matrix plus two full-size encodings. A smaller packed file at 99% duplicates was not given a working-set sample. Packed decode still inserts every logical row, so the loaded collection stays `N × D × 4` bytes plus ids and the id map. A shorter file is not a smaller loaded collection.

## What the numbers support

Packed files are smaller once the duplicate rate passes a dimension-dependent break-even, and much smaller when almost every payload is repeated. They are larger when every payload is unique, and several times larger for short vectors. Encoding is slower across the whole grid because each logical row is hashed. Decoding is slower while most objects are unique, and it can be faster when the file has collapsed to a few objects that are then copied back out into logical rows. Save and load follow the file size only when the gap is larger than the run-to-run sync noise. Search does not.

These are internal format comparisons on synthetic duplicates. They do not say that VectorForge is smaller or faster than any other database.
