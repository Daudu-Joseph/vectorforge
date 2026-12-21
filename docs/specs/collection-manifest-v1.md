# Collection manifest format, version 1

A manifest names logical records by content id. It does not store vector payloads, segment numbers, or byte offsets. The layout is little-endian. VFCL, VFPK, VFST, and VFSG are unchanged.

This file is not a named version. Publishing a name for a manifest is a later ticket.

## Header, 28 bytes

| Offset | Width | Field |
| --- | --- | --- |
| 0 | 4 | ASCII `VFML` |
| 4 | u16 | Format version `1` |
| 6 | u16 | Content-identity format version `1` |
| 8 | u32 | Dimension |
| 12 | u8 | Metric: `1` dot, `2` cosine, `3` squared Euclidean |
| 13 | u8 | Reserved `0` |
| 14 | u16 | Reserved `0` |
| 16 | u64 | Logical record count |
| 24 | u32 | Reserved `0` |

## Records

Record `i` starts at `28 + i × 40`.

| Offset in the record | Width | Field |
| --- | --- | --- |
| 0 | u64 | Logical id |
| 8 | 32 | Content id |

The same content id may appear on more than one record. A repeated logical id is rejected. Order is the order of the records.

## Trailer

The last 32 bytes are SHA-256 of every preceding byte, using the `sha2` crate already in this package. The digest covers the header, the reserved bytes, and the record table. It is not a signature. A change that also recomputes the trailer is a different file.

The file length is `28 + 40N + 32`. An empty manifest is 60 bytes when the dimension and metric are valid.

## Two checks

`members_present` asks whether every content id is in the in-memory index and whether the dimensions match. It does not read a segment. A damaged file can still look present until the directory is reopened or the payloads are read.

`resolve` checks the dimension, reads each segment that holds a requested id once, checks that segment's digest and object ids, and builds a `Collection` in record order. Cosine still rejects a zero-norm payload. A content id that is not in the index is a missing object. A structurally valid manifest may name an object the store does not have.

Building a manifest from content ids does not hash the payloads. `from_collection` hashes because a collection stores the numbers, not the ids.

## Limits

These are policy, not extra format fields. They do not change VFCL or VFPK.

- Dimension is `1..=65_536`.
- A manifest names at most 1,048,576 logical records.
- The expanded matrix, `count × dimension × 4`, is at most 256 MiB.
- The record table, `count × 40`, is checked with the same 256 MiB ceiling.

A declared count is rejected against those budgets before the record table is reserved. Fifty thousand records at dimension 768 need `50,000 × 768 × 4 = 153,600,000` payload bytes when resolved, which is inside the ceiling. A larger deployment needs a configurable budget. Repeated references to one object still expand to one row per logical record.

## Publication

`PublishedUnconfirmed` means a new segment name is already visible and the directory sync was not confirmed. Reopening shows that name. Neither fact is a power-loss proof. A later named version must not treat an unconfirmed segment as a durable dependency.
