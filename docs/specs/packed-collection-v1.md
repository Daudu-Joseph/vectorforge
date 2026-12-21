# Packed collection, format 1

This file stores one collection. Identical vector bit patterns are stored once. Each logical `u64` stays its own record. Version 1 files (`VFCL`) are a different format and still load through `Collection::load`. A packed file loads through `Collection::load_packed`. Neither decoder accepts the other magic.

Saving a packed file rewrites the whole collection. It does not keep older versions, and a later save does not reuse objects from an earlier file. Loading rebuilds a normal in-memory collection, so duplicate payloads are separate rows again. Search is the existing scan.

`sync_all` and rename follow `docs/specs/collection-file.md`. That is not a power-loss proof.

## Header, 28 bytes, little-endian

| Offset | Width | Contents |
| --- | --- | --- |
| 0 | 4 | ASCII `VFPK` |
| 4 | 2 | packed format version, `u16` = 1 |
| 6 | 1 | metric tag, same as version 1: 1 dot, 2 cosine, 3 squared Euclidean |
| 7 | 1 | reserved, must be 0 |
| 8 | 4 | dimension, `u32` |
| 12 | 8 | logical record count, `u64` |
| 20 | 4 | unique object count, `u32` |
| 24 | 4 | reserved, must be 0 |

## Objects, then records

Object `i` begins at byte `28 + i × (32 + 4 × dimension)`. There is no offset table. The ordinal is the index.

Each object is the 32-byte SHA-256 content id, then `dimension` little-endian `f32` values. Objects are in the order their payload first appeared in the collection. A second copy of the same bits does not add an object.

Each logical record is 12 bytes: the `u64` id, then the `u32` object ordinal. Records stay in collection order. Ordinals are not part of the public record API.

Encoded size:

```text
28 + U × (32 + 4D) + N × 12
```

Version 1 size is `20 + N × (8 + 4D)`. When every payload is unique, or when the dimension is small, the packed file can be larger because each object carries a 32-byte id. For three records of dimension 3 with two distinct payloads, the packed file is 152 bytes and version 1 is 80 bytes.

## Checks

The declared expanded component bytes `N × D × 4`, and the object table, are each refused above 256 MiB before a matrix is allocated. A short file that declares a huge record count is refused from the header. Encode and decode use that same check.

The logical-record table is `N × 12` bytes. That product is checked for overflow. It is not capped at 256 MiB. At dimension 1 the payload cap still allows 67,108,864 records, so the record table alone is 768 MiB before the id map. A low dimension can therefore ask for much more metadata than vector payload. The 256 MiB figure is not a process-memory guarantee.

An object ordinal must name an object. Every object must be named by at least one record. Two objects must not share a content id. On read, the content id is recomputed from the payload beside it. A mismatch is an integrity error.

On write, a content id that is already assigned is reused only when the bits match, including the sign of zero. If the id matches and the bits do not, encoding returns a collision error and a save does not replace the destination.

## What an object hash does not cover

The hash covers that object's canonical payload. It does not cover the header, the logical ids, which record points at which object, or the record order. It is not authentication. Someone who can change both the payload and the stored id can still lie. A whole-file check is future work.
