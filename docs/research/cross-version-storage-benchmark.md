# Cross-version storage benchmark proposal

This was the plan for Ticket 14. The measured files are in `docs/research/cross-version-storage-results.md`.

## Workload

One deterministic generator. The same logical records go into every format.

- 50,000 vectors per version.
- Dimension 768.
- Ten retained versions.
- Each version after the first replaces 2,500 payloads with new values and keeps the other 47,500.
- No duplicate payloads inside one version.
- Unchanged payloads are the same bits across versions.

Expected unique objects: `50,000 + 9 × 2,500 = 72,500`. Expected logical records across versions: `10 × 50,000 = 500,000`.

The shared-object run publishes one new segment per version for the payloads that are new, then one named manifest per version. It passes known content ids for the payloads that did not change, so those rows are not hashed or inserted again. The VFCL and VFPK runs write a full file per version from the logical rows. That difference is the point of the comparison: the application already knows which content ids were kept.

## Three outputs

1. Ten independent VFCL files.
2. Ten independent VFPK files.
3. One VectorForge directory: object segments, `store.vfst`, and `versions/v-*.vfml`.

No other database is included.

## What to record

- Unique physical payloads and total logical records.
- Encoded byte lengths, separate from allocated filesystem space when the platform can report it.
- Segment headers, segment trailers, manifest headers, manifest trailers, and the store config.
- Time to publish each version, time to reopen, and time to resolve one retained version into a collection.
- Exact-search hits for one query on each retained version, checked against the VFCL load of that same version.
- A process memory sample, labelled as a sample.

The calculated ten-segment length is 245,041,136 bytes (`docs/research/manifest-storage-accounting.md`). A measurement that disagrees with that arithmetic is a result, not a reason to edit the formula after the fact.

Do not add a timing threshold to CI.
