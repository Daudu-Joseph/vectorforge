# Historical retrieval benchmark results

These are release-build timings of VectorForge on synthetic vectors. They are not a comparison with another database. A faster read is not a faster similarity search. `get_direct` does not replace `get`: the direct read checks one object, and the whole-segment read checks the trailer and every object.

The library under test is merge `4ed7d44`. The previous `put_batch`, which called whole-segment `get` once per existing object, is merge `d5fe31b`. The benchmark source sits on `feat/historical-retrieval-benchmarks` and is not that library commit. Rustc was 1.100.1 (`20ddd0171`, 2026-11-25). Cargo was 1.100.1 (`3acc79c0c`, 2026-11-05). The direct dependency is `sha2` 0.11.3. The machine was Windows 11 Pro 10.0.26300, NTFS, an Intel Core i7-10510U (4 cores, 8 logical processors, 1.80 GHz), with 16,185 MB of RAM. A sample during the search run showed about 4,003 MB free and a process working set near 321 MB. That sample is not a peak and was not taken on an idle machine.

Compilation used four jobs and the release profile. The generator seed is `0x5646_3034_0000_0001`. Each timed trial deleted its directory when it finished. The page cache was not dropped. Nothing here is a cold-cache result. One untimed `get_direct`, one untimed `get`, and one untimed `search_version` ran before the corresponding samples and are not in the tables. Slow trials were kept. Where a trial recorded many samples, the harness kept that trial's nearest-rank median and its nearest-rank p95, then discarded the samples. The headline is the middle of those three medians after sorting. It is not a pooled percentile, and it is not "trial 1" unless that trial happens to hold the middle value. A batch phase was timed once per trial, so that phase has three times and no within-trial p95. Three samples cannot support a tail-latency claim: nearest-rank p95 of three values is the slowest of the three.

The release binary cannot read the test-only segment counters. Counts below are either the logical sizes of the reads the code performs, or the smaller fixture already in the library tests. They are not counter values from these timing runs.

## What was timed

`examples/historical_retrieval_benchmark.rs` times `get`, `get_direct`, `search_version`, `prepare_version`, and an ordinary VFCL snapshot. `examples/baseline_batch_probe.rs` times `put_batch` and publication. The same probe source was built twice: once in a detached worktree at `d5fe31b`, and once against `4ed7d44`. The probe does not call `get_direct`, so both revisions compile it. The old revision was not run at 10,000 or 50,000 records.

`hash_insert` is `put_batch` only. `publish_total` runs from that `put_batch` through `publish_version`. Known-changes passes only the new rows and builds the manifest from content ids the generator already holds. Full-input passes every row and rebuilds the manifest by hashing the collection again. The harness supplies that choice. The database does not discover which rows changed.

Logical bytes are the buffer sizes in the format: a full segment is `52 + N × (32 + 4D)`, and a direct read is `20 + 32 + 4D`. They are not disk transactions.

## Direct lookup and whole-segment get

Both calls returned the same payload bits on every sample. Direct lookup used 64 ids, sequential and then a deterministic shuffle. Whole-segment `get` was capped: 30 samples at 100 and 1,000 objects, 8 at 10,000, and 3 at 50,000. The table is the median of the three trial medians. Times are microseconds.

| Objects | D | Direct sequential | Direct random | Full `get` | Full samples | Direct bytes | Full bytes | Time ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 128 | 59 | 54 | 885 | 30 | 564 | 54,452 | 15× |
| 1,000 | 128 | 102 | 100 | 8,882 | 30 | 564 | 544,052 | 87× |
| 10,000 | 128 | 64 | 69 | 85,943 | 8 | 564 | 5,440,052 | 1,337× |
| 50,000 | 128 | 70 | 75 | 444,881 | 3 | 564 | 27,200,052 | 6,392× |
| 100 | 768 | 92 | 104 | 4,978 | 30 | 3,124 | 310,452 | 54× |
| 1,000 | 768 | 90 | 94 | 47,646 | 30 | 3,124 | 3,104,052 | 532× |
| 10,000 | 768 | 96 | 115 | 485,473 | 8 | 3,124 | 31,040,052 | 5,036× |
| 50,000 | 768 | 87 | 96 | 2,381,974 | 3 | 3,124 | 155,200,052 | 27,537× |

At 50,000 vectors of dimension 768 the direct sequential trial medians were 86,500 ns, 155,300 ns, and 86,500 ns. Their middle value is 86,500 ns. The whole-segment trial medians were 2,509,005,100 ns, 2,381,973,700 ns, and 2,242,688,700 ns. Their middle value is 2,381,973,700 ns. The ratio of those two middle values is 2,381,973,700 / 86,500 = 27,537.27. Rounded, that is about 27,500×. Those two middle values are not the same trial: the slow direct trial is the middle whole-segment trial. Pairing each trial with itself gives 29,006×, 15,338×, and 25,927×. Each whole-segment trial has three samples, so its p95 is its slowest sample. The byte ratio is 155,200,052 / 3,124 = 49,680. The time ratio is smaller. At 100 vectors of dimension 128 the byte ratio is 97 and the time ratio of the summary medians is 15. Fixed work in the call matters when the segment is small.

Random ids were not slower in a way that survives the trial spread. This run does not show a cold-disk seek penalty. One direct trial at 50,000 by 768 took 0.155 ms against 0.087 ms in the other two. It is included.

`get` still hashes the segment trailer and every object. `get_direct` hashes the requested object and can miss a damaged neighbour or a damaged trailer. The library tests cover that split. These timings used intact segments only.

## Batch publication

The matched workload is 2,000 records, dimension 128, three versions, 100 replacements. Both revisions finished every trial with 2,000, then 2,100, then 2,200 objects, and with 2,000, then 100, then 100 new objects. Version 2 is the comparison used in the earlier note. Times are milliseconds. The median is the middle of the three trials.

| Revision | Input | Version 2 `put_batch` | The three trials | Version 2 end to end | The three trials |
| --- | --- | ---: | --- | ---: | --- |
| `d5fe31b` | known changes | 10.4 | 13.8, 8.7, 10.4 | 47.4 | 60.2, 45.8, 47.4 |
| `4ed7d44` | known changes | 10.4 | 10.4, 12.4, 10.1 | 46.6 | 45.0, 46.6, 47.4 |
| `d5fe31b` | full input | 33,378 | 33,037, 33,378, 36,333 | 33,704 | 33,367, 33,704, 36,386 |
| `4ed7d44` | full input | 37.0 | 37.0, 34.3, 98.6 | 87.8 | 87.8, 77.2, 160.7 |

The preserved Ticket 14 figures, from an earlier run of the old behaviour, stay as they were: version-2 changed-only `put_batch` 14.2 ms, complete-input `put_batch` 38.5 s, changed-only end to end 58.9 ms, complete-input end to end 38.8 s. This run measured that old behaviour again at 10.4 ms, 33.4 s, 47.4 ms, and 33.7 s. The new numbers do not replace the old note.

On this matched pair, full-input version-2 `put_batch` went from 33.4 s to 37.0 ms, which is 902×. End-to-end publication went from 33.7 s to 87.8 ms, which is 384×. The third new trial took 98.6 ms and 161 ms. The median does not drop that trial; the middle value is still 37.0 ms and 87.8 ms.

Known-changes version 2 did not get faster: 10.4 ms against 10.4 ms for `put_batch`, and 47.4 ms against 46.6 ms end to end. That path already submitted only the 100 new vectors. There was no pile of existing objects to re-read.

Version 2's full input names 1,900 ids that all sit in the first segment. That segment is 1,088,052 bytes (`52 + 2,000 × 544`). The old `put_batch` reads it once per existing id, which is 1,900 × 1,088,052 = 2,067,298,800 logical bytes. The new `put_batch` reads that segment once. This is the format arithmetic, not a counter printed by the release binary. The library test that reads two existing segments once during a mixed batch is unchanged and was not re-timed here.

The new full-input path still hashes every supplied vector. That cost remains. The larger new-only runs replace 100 records per version, not 5 percent, and they have one trial:

| Records | Version 2 known `put_batch` | Version 2 full `put_batch` | Version 2 full end to end | Objects after version 3 |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 10.1 ms | 149 ms | 329 ms | 10,200 |
| 50,000 | 12.6 ms | 737 ms | 1.66 s | 50,200 |

At 50,000 records the full resubmit is still about 58× the changed-only `put_batch` (737 ms against 12.6 ms). That 737 ms is the whole `put_batch`: hashing the supplied rows, grouped verification of the existing segment, and the rest of the insert. Those parts were not timed separately. Grouping removed the repeated segment reads. The caller still submits every row. The old revision was not repeated at these sizes.

From the object counts, three segments of 2,000, 100, and 100 objects at dimension 128, three manifests of 2,000 records, and the 16-byte store file are 1,437,152 encoded bytes. The probe deleted each directory, so this is the format applied to the measured counts, not a directory listing. Both revisions reported the same counts. Complete resubmission did not add a second copy of an existing object: version 2 still stored 100 new objects, not 2,000.

## Historical search

The search workload is the Ticket 14 primary shape: 50,000 records, dimension 768, ten versions, 2,500 replacements, dot product, k = 10, seed `0x5646_3034_0000_0001`. Queries were the same deterministic vector. Versions 1, 5, and 10 were timed. One-shot is 10 calls of `search_version`. Prepared search calls `prepare_version` once, then `Collection::search` 100 times. The VFCL file for that version was loaded once and searched 100 times, and was also loaded before each of 5 searches. Hits matched across one-shot, the prepared collection, and the VFCL file on every finished trial.

Times are milliseconds. The median is the middle trial median.

| Version | One-shot median | One-shot p95 range | Prepare | Prepared query | Prepared p95 range | VFCL kept | VFCL reload |
| ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| 1 | 2,907 | 2,974–3,248 | 2,794 | 153 | 184–188 | 158 | 635 |
| 5 | 3,352 | 3,430–3,706 | 3,296 | 155 | 185–240 | 158 | 596 |
| 10 | 4,077 | 4,305–4,450 | 4,483 | 157 | 185–212 | 154 | 616 |

Prepared query rate at version 1 is about 6.5 searches per second (`1 / 0.153 s`). One-shot is about 0.34 searches per second. Those rates are one exact scan of 50,000 rows of dimension 768. They are not an index.

The prepared query and the kept VFCL query sit on top of each other: 153 ms and 158 ms at version 1, and the same band at versions 5 and 10. Preparing a historical version does not make the distance loop faster. It skips the resolve on later queries. One query does not benefit. Version 1 one-shot was 2.91 s. Prepare plus one search was 2.79 s + 0.15 s. The same work, split differently.

Prepare grew from 2.79 s at version 1 to 4.48 s at version 10. The scan stayed near 155 ms. Version 10's logical records span more segments than version 1. Once those payloads are in the matrix, the scan no longer sees that layout.

A hundred one-shot queries were not run. Ten were. Multiplying the version-1 median by 100 is a projection of 291 s, not a measurement. Multiplying the prepared median by the 100 measured samples is 15.3 s of scanning plus the 2.79 s prepare. That product is the median repeated, not a stored sum of the 100 samples.

## Repeated queries and memory

Alternating searches kept version 1 and version 5 prepared together and ran 20 searches, switching each time. The middle trial was 163 ms (trials 163, 188, and 155 ms). That is the same band as a single prepared scan. A third live version was not prepared. There is no automatic cache: the example holds the two `Collection` values itself.

Working-set samples, in bytes, after the per-version collections had been dropped:

| Trial | Before the pair | Both alive | After dropping version 5 |
| ---: | ---: | ---: | ---: |
| 0 | 174,006,272 | 623,071,232 | 467,251,200 |
| 1 | 323,743,744 | 633,081,856 | 478,371,840 |
| 2 | 329,576,448 | 641,339,392 | 485,289,984 |

The second collection added 156 MB, 155 MB, and 156 MB (both minus the one left). The `f32` matrix of 50,000 by 768 is 153,600,000 bytes. The samples are not peaks. The "before" column is not stable across trials, so the cost of the pair is the difference between both and one, not the difference from the first column. The rows recorded during a version's searches also include the prepared collection and the loaded VFCL collection at once, around 487 MB to 639 MB. That is not the cost of one search.

## Storage regression

Ticket 16 did not change the segment, manifest, VFCL, or VFPK layouts. `tests/versioned_harness.rs` still checks the primary formulas: ten VFCL files 1,540,000,200 bytes, ten VFPK files 1,558,000,280 bytes, shared store 245,041,136 bytes, reduction 84.088240% against the VFCL files. Those files were not generated again. The search trials deleted their own directories.

## What did not get faster

Changed-only publication of 100 new vectors stayed near 10 ms in `put_batch` and near 47 ms end to end. Exact scoring of a prepared historical collection matches scoring of a VFCL snapshot that is already loaded. One historical query still spends seconds in `search_version` or `prepare_version`. Full resubmission of 50,000 rows still spends hundreds of milliseconds hashing the input. Direct lookup's time ratio is smaller than its byte ratio, and this warm run does not show a random-read penalty.

The remaining scan is about 155 ms for 50,000 vectors of dimension 768, near 6.5 exact queries per second. That is the cost Milestone 06 has to beat, judged by this exact scan. The proposal is `docs/research/milestone-06-hnsw.md`. No graph was built here.

## Limits

Three trials, a warm page cache, and capped full-segment reads. One-shot used 10 queries. The 100-query one-shot figure is a projection. The alternating run kept two versions, not three, and ran 20 searches. The 10,000- and 50,000-record batches are one trial of the new code with 100 replacements. Release timings do not include the test-only read counters. Working-set samples are not peaks. Encoded length of the small batch is the format applied to the object counts, because the directories were deleted. No cold-cache procedure was run.
