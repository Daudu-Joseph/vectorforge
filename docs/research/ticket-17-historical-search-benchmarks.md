# Ticket 17 proposal: historical search benchmarks

The run is `docs/research/historical-retrieval-benchmark-results.md`. This file is the plan. The results file is the measurement. Where they differ, the results file says so: full-segment `get` samples were capped, one-shot search used 10 queries rather than 100, the alternating search kept two versions, and the 10,000- and 50,000-record batches replaced 100 vectors rather than 5 percent.

The baseline for the old whole-segment `get` is merge `d5fe31b`. That revision rereads a segment once per existing object inside `put_batch`. The Ticket 14 full-input trial on that behaviour, 2,000 records, dimension 128, three versions, 100 replacements, spent 38.5 s in version-2 `put_batch` when every row was submitted and 14.2 ms when only the 100 new rows were submitted. A later run has to use the same shape, the same seed family, and both revisions if it wants to compare those phase times. The harness supplies the change list.

Use the Ticket 14 primary workload as well: 50,000 records, dimension 768, ten versions, 2,500 replacements, seed `0x5646_3034_0000_0001`. A smaller smoke shape can debug the harness. Do not add a timing threshold to CI.

## Individual retrieval

Compare `get` and `get_direct` on one segment and on several segments, with sequential ids and with a shuffled selection. Record whole-segment reads, direct reads, and logical bytes. Logical bytes are the buffers the code reads, not disk transactions. `get_direct` of a 768-dimensional object is a 20-byte header plus a 3,104-byte record. That arithmetic is not a measured latency.

## Batch reuse

Compare changed-only input, complete resubmission, repeated ids, a mix of old and new objects, and objects spread across segments. Include the 2,000-record dimension-128 full-input workload above. Count segment reads as well as time.

## Historical search

Compare one-shot `search_version`, `prepare_version` followed by several searches, repeated queries on one version, queries that alternate across versions, and loading one VFCL snapshot and searching it.

Record preparation time, one query, end-to-end time, segment reads, logical bytes, memory, and whether the hits match the exact scan. Report the command, the data, the machine, and the spread. A prepared collection owns its matrix. Holding several versions holds several matrices.
