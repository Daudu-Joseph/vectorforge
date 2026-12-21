# Follow-up: cap the packed record table

This is a hardening ticket. It is not implemented. The benchmarked packed format stays the revision recorded in `docs/research/packed-storage-benchmark.md`.

`packed_encoded_len` refuses an expanded payload `N × D × 4` above 256 MiB, and it refuses an object table above the same cap. The logical record table `N × 12` is overflow-checked and is not capped. At dimension 1 the payload cap still allows `N = 67,108,864`, and the record table alone is 768 MiB before the identifier map.

The follow-up should refuse `N × 12` above 256 MiB with the same checked arithmetic on encode and decode, without raising the payload cap and without treating that cap as process memory. Add a test that a declared record table over the cap is rejected before allocation. Do not rerun the deduplication benchmark for this change.
