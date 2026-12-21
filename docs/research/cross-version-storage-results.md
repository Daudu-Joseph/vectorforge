# Cross-version storage results

These are measured file lengths and timings from VectorForge release builds. The vectors are synthetic. This note does not compare VectorForge with another database, and it does not use an embedding dataset.

The harness is `examples/cross_version_benchmark.rs`. The measurements were taken against library merge `45c89d4` before this harness commit. Rustc and Cargo were 1.100.1. The direct dependency is `sha2` 0.11.3. The machine was Windows 11 Pro 10.0.26300 on NTFS, an Intel Core i7-10510U (4 cores, 8 logical processors), with 16,185 MB of RAM and about 4,727 MB free before the primary run. Compilation used four jobs and the release profile. The generator seed is `0x5646_3034_0000_0001`. Timers ran in a warm process. The filesystem cache was not dropped. A sampled working set is not a peak.

The benchmark tells the shared store which records changed. That list is an input, not a capability the database discovered.

## What was compared

Each architecture kept the same ten logical versions. Older versions were not deleted.

- VFCL: ten independent version-1 collection files.
- VFPK: ten independent packed files. Each version's payloads are distinct, so packing does not remove a payload inside the file.
- Shared: one object store, one new segment per batch of new payloads, and ten named manifests. Unchanged records keep their content ids and are not passed to `put_batch` again.

`publish_version` still resolves the whole manifest before it links the file. That resolve stays in the shared publication time. Integrity checks and file sync stay in place.

A separate smaller workload, labelled `full`, submits every payload again and rebuilds the manifest from the collection. It is not the primary incremental run.

## Primary workload

50,000 logical records, dimension 768, metric dot, ten versions. Each version after the first replaces exactly 2,500 payloads with values whose content ids had not been drawn before. Logical ids stay. The generator checked the unique count. It did not assume the random stream was unique. Every finished trial reported 0 redraws and 72,500 stored objects, which is `50,000 + 9 × 2,500`.

Three trials finished the publish, reopen, resolve, and search checks. The order rotated: VFCL then VFPK then shared; shared then VFPK then VFCL; VFPK then VFCL then shared. An earlier pass published all ten versions and then stopped because the harness expected numeric name order. `list_versions` sorts names as strings, so `v10` comes before `v2`. That pass's file lengths matched the finished trials. Its version-1 shared publish was 14.73 s and its version-10 shared publish was 4.96 s. A second overlapping process failed with "file already exists" and is not a timing sample.

## Encoded lengths

Every finished primary trial wrote the same lengths. The sum of the 41 regular files in one retained trial was 3,343,041,616 bytes: ten VFCL files, ten VFPK files, ten segments, ten manifests, and `store.vfst`. No temporary file remained.

| Architecture | Encoded bytes | Against ten VFCL files |
| --- | ---: | ---: |
| Ten VFCL files | 1,540,000,200 | 0 |
| Ten VFPK files | 1,558,000,280 | 1.17% larger |
| Shared store | 245,041,136 | 84.088240% smaller |

`1 − 245,041,136 / 1,540,000,200 = 0.84088240`, which rounds to 84.09%. That is the measured length of these files, and it is also the ten-segment prediction in `docs/research/manifest-storage-accounting.md`. The lengths matched the formulas. They were not adjusted after the run.

Against the ten VFPK files the shared store is 84.272074% smaller. VFPK is larger than VFCL here because every payload in a version is unique: the packed file pays a 32-byte content id per vector and still stores all 50,000 payloads.

The shared-store bytes split as:

| Piece | Bytes |
| --- | ---: |
| Payloads `72,500 × 768 × 4` | 222,720,000 |
| Content ids `72,500 × 32` | 2,320,000 |
| Segment headers and trailers `10 × 52` | 520 |
| Manifest record tables `10 × 50,000 × 40` | 20,000,000 |
| Manifest headers and trailers `10 × 60` | 600 |
| Store configuration | 16 |
| Total | 245,041,136 |

NTFS used 4,096-byte clusters. Summing the allocation extents of those 41 files gave 3,343,138,816 bytes, which is 97,200 bytes above the encoded length. Encoded length and allocated space are not the same number.

## Growth by version

Each later shared version wrote one 7,760,052-byte segment (2,500 new objects) and one 2,000,060-byte manifest. Previously published segments and manifests kept the same length and the same SHA-256. The first shared store is larger than one VFCL file.

| Version | Objects | Shared bytes | Ten-file VFCL pace | Reduction |
| --- | ---: | ---: | ---: | ---: |
| 1 | 50,000 | 157,200,128 | 154,000,020 | −2.08% |
| 2 | 52,500 | 166,960,240 | 308,000,040 | 45.79% |
| 3 | 55,000 | 176,720,352 | 462,000,060 | 61.75% |
| 4 | 57,500 | 186,480,464 | 616,000,080 | 69.73% |
| 5 | 60,000 | 196,240,576 | 770,000,100 | 74.51% |
| 6 | 62,500 | 206,000,688 | 924,000,120 | 77.71% |
| 7 | 65,000 | 215,760,800 | 1,078,000,140 | 79.99% |
| 8 | 67,500 | 225,520,912 | 1,232,000,160 | 81.69% |
| 9 | 70,000 | 235,281,024 | 1,386,000,180 | 83.02% |
| 10 | 72,500 | 245,041,136 | 1,540,000,200 | 84.09% |

The same shape shows up when almost nothing changes and when everything changes. For 10,000 records and ten unchanged versions, the encoded reduction against VFCL rises with dimension, because the repeated payload is a larger share of each snapshot: 81.84% at dimension 128 (9,440,668 shared bytes against 52,000,200), 87.25% at dimension 384 (19,680,668 against 154,400,200), and 88.62% at dimension 768 (35,040,668 against 308,000,200). Those three percentages are the `reduction_vs_vfcl` values on the version-10 shared rows. A second version of the 768-dimensional zero-change workload wrote 0 new segment bytes and one 400,060-byte manifest. Replacing every record at dimension 768 stored 314,401,136 shared bytes, 2.08% larger than the ten VFCL files. At dimension 128 that full replacement was 12.31% larger. Sharing helps when payloads repeat across versions. It costs more than a plain snapshot when every payload is new and the vectors are short.

## Publication time

Times are seconds for the three finished primary trials, minimum, median, and maximum. The incomplete name-order pass and the overlapping "file already exists" process are not in these figures. Publication includes building or hashing, writing, flushing, and `sync_all`. On Windows the standard library does not sync the parent directory. `Cursor::open` draws the version-1 vectors before the per-version `generate` timer starts, so that timer records 0 for version 1. Later versions spent about 0.12–0.15 s drawing the 2,500 replacements. That drawing is outside the publication times below.

| Version | VFCL | VFPK | Shared |
| --- | --- | --- | --- |
| 1 | 4.88 / 5.12 / 7.95 | 6.10 / 6.55 / 13.74 | 13.48 / 14.50 / 19.06 |
| 2 | 4.96 / 5.24 / 5.98 | 6.17 / 6.66 / 6.89 | 3.47 / 3.80 / 4.29 |
| 10 | 5.04 / 5.08 / 5.22 | 6.41 / 6.49 / 6.55 | 4.71 / 4.79 / 4.85 |

Summed across all ten versions, the three finished trials took 50.2–54.6 s (VFCL), 64.2–70.1 s (VFPK), and 52.2–56.8 s (shared). The shared total is in the same range as VFCL. The first shared version is slower. Later shared versions are a little faster on these trials, and the gap is about a quarter of a second by version 10.

Inside a later shared publish, hashing and inserting the 2,500 new vectors took about 0.52–0.71 s. Building the manifest from known content ids took about 2–4 ms. `publish_version`, which resolves all 50,000 records and then writes the manifest, took 2.84–3.55 s on version 2 and 4.04–4.22 s on version 10. Most of the later publication time is that full resolve, not the new payloads.

The comparison below is one trial of 2,000 records, dimension 128, three versions, and 100 replacements. It is a different workload from the primary run. `known-changes` passes only the new payloads to `put_batch` and builds the manifest from content ids the harness already holds. `full` passes the complete collection to `put_batch` and rebuilds the manifest by hashing the collection. VectorForge is not asked to discover which records changed.

On version 2, the `hash_insert` timer is `put_batch` alone. For `known-changes` that call received the 100 new vectors and took 14.2 ms. For `full` it received all 2,000 vectors and took 38.5 s. End-to-end publication of that version, which also builds the manifest and calls `publish_version`, was 58.9 ms for `known-changes` and 38.8 s for `full`. Both paths wrote the same 1,437,152 shared bytes. The current insert path rereads an existing object to confirm its bits, so resubmitting unchanged vectors repeats that read.

## Reopen, resolve, and search

Reopening the shared store, which rebuilds the object index and drops payloads, took 3.49 s, 3.73 s, and 3.83 s on the three finished trials. The incomplete name-order pass also reopened, in 3.57 s. That sample is supplementary and is not part of the three-trial figure. Listing names on the three finished trials took 0.13–0.15 ms. The incomplete pass listed names in 0.33 ms, also supplementary. Reading one manifest on the finished trials took about 16–44 ms. Resolution times below are from the three finished trials only. The overlapping process that found an existing file produced no reopen or resolve sample.

Resolving a manifest into a collection took 2.67–2.86 s for version 1 and 3.93–4.00 s for version 10. Resolving all ten versions one at a time, dropping each collection, took 32.4–34.3 s. Loading one VFCL file took about 0.37–0.45 s in the typical sample, with two samples near 4.7 s. Loading one VFPK file took about 2.0 s because the packed reader checks content ids. Shared resolution is slower than reading the matching VFCL file. The check reads each needed segment once per resolve in the library tests; this harness does not expose that counter. The growing resolve time is consistent with re-checking a larger set of segments.

After the collection existed, exact search of one query at k = 10 was timed for 21 calls, following one untimed call. Median latency on versions 1, 5, and 10 was about 126–188 ms for all three architectures. The ranges overlap. Twenty-one searches took about 2.6–4.0 s, roughly 5–8 queries per second. The shared store does not make this scan faster. The scan reads the loaded matrix, which is the same shape for every architecture. HNSW was not used.

Every finished version matched across the generator and the three files: dimension, dot metric, logical ids, order, and payload bits. Search hits and scores matched. A query built from a payload that first appears in version 10 produced different hits on version 1 and on version 10. Version 1 did not contain that payload.

## Other rates

One trial each, 10,000 records, ten versions. Encoded lengths matched the formulas. Object counts matched `records + 9 × replacements`.

| Dimension | Replacements | Shared bytes | VFCL bytes | Shared versus VFCL |
| --- | ---: | ---: | ---: | ---: |
| 768 | 0 | 35,040,668 | 308,000,200 | 88.62% smaller |
| 768 | 100 (1%) | 37,834,736 | 308,000,200 | 87.72% smaller |
| 768 | 1,000 (10%) | 62,977,136 | 308,000,200 | 79.55% smaller |
| 768 | 2,500 (25%) | 104,881,136 | 308,000,200 | 65.95% smaller |
| 768 | 5,000 (50%) | 174,721,136 | 308,000,200 | 43.27% smaller |
| 768 | 10,000 (100%) | 314,401,136 | 308,000,200 | 2.08% larger |
| 384 | 0 | 19,680,668 | 154,400,200 | 87.25% smaller |
| 384 | 1,000 | 33,793,136 | 154,400,200 | 78.11% smaller |
| 384 | 10,000 | 160,801,136 | 154,400,200 | 4.15% larger |
| 128 | 0 | 9,440,668 | 52,000,200 | 81.84% smaller |
| 128 | 1,000 | 14,337,136 | 52,000,200 | 72.43% smaller |
| 128 | 10,000 | 58,401,136 | 52,000,200 | 12.31% larger |

A separate harness test, not this table, puts an older payload back into a later version and checks that `put_batch` creates no new segment.

## Memory

After each finished primary trial, one `WorkingSet64` sample was about 159–161 MB. During trial 2's reload the same process was observed at about 745 MB. Neither sample is a peak. The three collections of one version were loaded together only while their bytes and hits were compared, then dropped.

## What this does and does not show

The shared files for this synthetic 5% workload are 84.09% smaller than ten VFCL snapshots, and the first version is larger than one VFCL file. Historical bits and exact-search hits survived reopening. Later publication still spends most of its time resolving the whole manifest. Search after that resolve is not faster. Resubmitting unchanged vectors is expensive. A 100% replacement does not save space.

This is not a result on real embeddings, not a cold-cache result, and not a comparison with another versioned database. Historical search is not yet a named API. That proposal is `docs/research/milestone-05-historical-search.md`.
