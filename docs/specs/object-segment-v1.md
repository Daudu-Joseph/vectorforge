# Object segment format, version 1

This is an experimental directory layout for shared vector payloads. It is not a collection manifest and not a named version. A logical record id and a collection metric are not stored here.

## Directory

| File | Role |
| --- | --- |
| `store.vfst` | Fixed dimension for the directory. Written once. |
| `s00000001.vfsg`, `s00000002.vfsg`, … | Immutable segments. Numbers start at 1 and have no gaps. |

A name that is not exactly `s` plus eight digits plus `.vfsg` is ignored, including a temporary file. Sequence `00000000` is not a segment. Opening a directory whose numbers are not exactly `1..=n` is an error. One writer is assumed. This is not a multi-writer protocol.

## Store config, 16 bytes, little-endian

| Offset | Width | Field |
| --- | --- | --- |
| 0 | 4 | ASCII `VFST` |
| 4 | u16 | Format version `1` |
| 6 | u16 | Reserved `0` |
| 8 | u32 | Dimension |
| 12 | u32 | Reserved `0` |

There is no digest. The file is 16 bytes. A different dimension on a later open is rejected. An empty directory receives this file on the first open. A directory that already has a segment and no config is rejected.

## Segment

| Offset | Width | Field |
| --- | --- | --- |
| 0 | 4 | ASCII `VFSG` |
| 4 | u16 | Segment format version `1` |
| 6 | u16 | Content-identity format version `1` |
| 8 | u32 | Dimension |
| 12 | u32 | Object count |
| 16 | u32 | Reserved `0` |
| 20 | `count × (32 + 4 × dimension)` | Objects |
| end | 32 | SHA-256 of every byte before this trailer |

Object `i` starts at `20 + i × (32 + 4 × dimension)`. The first 32 bytes are the content id from `docs/specs/content-identity-v1.md`. The rest are the exact little-endian `f32` bits. The content id does not include a logical record id or a metric.

The file length is `20 + count × (32 + 4 × dimension) + 32`.

## Integrity

Each object is checked by recomputing its content id. A stored id that does not match the payload is `Integrity`. The trailer is SHA-256 of the header and the objects, using the `sha2` crate already in this package. It covers the reserved bytes, the dimension, the count, and the object order. It is not a signature and not a proof that a trusted writer produced the file. A replacement that recomputes the trailer is a different file, not a detected accident. Damage that does not recompute the trailer is `Integrity`.

`+0` and `-0` remain different objects. Non-finite components are rejected before a segment is published.

`get` reads the whole file. It checks the trailer and every object hash, then returns the requested payload.

`get_direct` does not scan the other objects. Object `i` is at `20 + i × (32 + 4 × dimension)`. The call reads the 20-byte header and that one record, checks the header, the file length, the ordinal, the stored content id, and a recomputed SHA-256 of that payload. It does not read the trailer. Damage in another object, or a trailer that does not match an otherwise intact object, is not reported by `get_direct`. `get` still reports it. A location that does not hold the requested id is `Integrity`, not the payload that happens to be there.

`read_direct_payloads` uses that same per-object contract for a list of ids. It opens each needed segment once, then checks every requested object. It still does not check neighbouring objects or the trailer.

`put_batch` hashes every supplied vector. Existing ids are grouped by segment. Each of those segments is read and checked with the full `get` contract once. New payloads are still published as one new segment only after those checks succeed. A batch that fails writes nothing. A batch of only known payloads creates no file.

Test counters, when enabled, count whole-segment reads and direct reads separately. A whole-segment byte count is the length of the buffer passed to the verifier. A direct byte count is 20 plus one object record. Neither number is a count of physical disk transfers.

## Index

Opening reads the segments in sequence order. It checks the header, the length, the trailer, and each object id, then keeps `content id → (segment number, object ordinal)`. The payload is not kept in the index. `contains` uses only that map. `get` reads the object again and checks it. A duplicate content id across or inside segments is `Collision`, including when the bits match. The index is rebuilt on every open. There is no separate durable index.

## Publication

A new segment is written to a temporary file in the same directory, flushed, and synced. It is then published with `std::fs::hard_link`. That call fails if the name exists, so a published segment is not replaced. There is no rename fallback. The temporary name is removed after the link. On Unix the parent directory is synced. If that sync fails, the new name is already visible and the error is `PublishedUnconfirmed`. A crash before the link leaves no published segment. A crash after the link leaves the segment. Neither case is a power-loss test.

A batch whose payloads are all already indexed does not create a file.

## Limits

These are policy checks, not extra format fields. They do not change the VFCL or VFPK limits.

- Dimension is `1..=65_536`.
- One segment's object table, `count × (32 + 4 × dimension)`, is at most 256 MiB.
- The store indexes at most 1,048,576 objects.

A declared count is checked with that budget before an index slot is reserved for it. A short file is `Truncated` when the header itself is short. A count that cannot fit in the budget is `Limit` or `Overflow` even when the file is only a header and a trailer. Many small batches can create many files. This ticket does not merge them.

## What this file is not

A segment location is not a collection version. A later manifest can name these content ids and can move the bytes without changing the ids. Compaction, deletion, branches, and historical search are not part of this format.
