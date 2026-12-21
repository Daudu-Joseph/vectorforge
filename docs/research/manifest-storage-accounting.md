# Calculated manifest storage

These figures are arithmetic. They were not produced by writing 50,000 vectors. Ticket 14 is the measurement.

The reference workload is 50,000 records, dimension 768, 10 manifests, and 2,500 new payloads on each version after the first. Unique objects:

`50,000 + 9 × 2,500 = 72,500`

The manifest length is `28 + 40N + 32`. One manifest of 50,000 records is `28 + 2,000,000 + 32 = 2,000,060` bytes. Ten manifests are 20,000,600 bytes. Of that, the record tables are 20,000,000 bytes and the headers plus trailers are 600 bytes.

One segment holding all 72,500 objects is the minimum header count, not a claim about how batches will be cut:

| Piece | Bytes |
| --- | --- |
| Vector payloads `72,500 × 768 × 4` | 222,720,000 |
| Content ids `72,500 × 32` | 2,320,000 |
| Segment header | 20 |
| Segment trailer | 32 |
| Manifest record tables | 20,000,000 |
| Manifest headers and trailers `10 × 60` | 600 |
| Store config | 16 |
| Total | 245,040,668 |

Ten VFCL files of the same records are `10 × (20 + 50,000 × (8 + 3,072)) = 1,540,000,200` bytes. The calculated reduction is `1 − 245,040,668 / 1,540,000,200 = 0.8408827`, which rounds to 84.09%. That one-segment total is the minimum header count. The benchmark wrote ten segments, so the measured length is the ten-segment total below.

A named version is the manifest file itself (`docs/specs/named-versions-v1.md`). There is no extra pointer file. Nine additional segment headers and trailers add `9 × 52 = 468` bytes. The ten-segment total is `245,040,668 + 468 = 245,041,136` bytes. These are encoded lengths, not allocated filesystem clusters.

Against the VFCL baseline of `1,540,000,200` bytes, `1 − 245,041,136 / 1,540,000,200 = 0.8408824`, which still rounds to 84.09%. Ticket 14 measured those file lengths. They matched this arithmetic. The measurement is `docs/research/cross-version-storage-results.md`.
