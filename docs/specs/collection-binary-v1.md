# Collection bytes, version 1

Status: experimental. This version is not a promise that later files will use the same bytes. `encode` and `decode` do not open a file. `Collection::save` writes these bytes with the procedure in `docs/specs/collection-file.md`. That save is not a crash-safe copy.

There is no checksum. A flipped bit can still be a valid id or a finite `f32`. That change is not detected.

## Header

Little-endian. Offsets are from the start of the byte stream.

| Offset | Width | Field |
| ---: | ---: | --- |
| 0 | 4 | Magic `VFCL` |
| 4 | 2 | Version `1` |
| 6 | 1 | Metric: `1` dot, `2` cosine, `3` squared Euclidean |
| 7 | 1 | Reserved. Must be `0` |
| 8 | 4 | Dimension, `u32` |
| 12 | 8 | Row count, `u64` |

The header is 20 bytes. `usize` is not stored.

## Rows

Each row is one `u64` id, then `dimension` little-endian `f32` values. The id uses `u64::to_le_bytes`. Each component uses `f32::to_le_bytes`, so `+0` and `-0` stay distinct bits.

Rows are in collection order. The id-to-row map is rebuilt on decode. It is not stored.

## Encode and decode limits

Dimension zero is rejected. Dimension above 65,536 is rejected. The declared row bytes, `count * (8 + dimension * 4)`, must fit in `u64` and must be at most 256 MiB. Encode applies that check before it writes the first byte. Decode applies it before it reads the first row. A collection that encodes under these defaults can be decoded under the same defaults.

The 256 MiB figure is a conservative policy in this crate. It is not stored in the file and it is not a maximum defined by the layout. A later interface may pass a different cap. The default stays here until the memory of a real collection of that size has been measured. The payload length does not include the identifier map, the one-row decode buffer, or other process allocations.

A `Read` that does not know its length is still bounded by the declared size. `try_reserve` is not the check that stops a huge header. An accepted payload is at most 256 MiB, so its row count fits in a 32-bit `usize`. A 16-bit target is outside this policy.

A short read, an extra trailing byte, a bad magic, a version other than 1, a reserved byte other than 0, or an unknown metric tag is a format error. Duplicate ids, non-finite components, and a cosine zero-norm are the same collection errors as `insert`. A failed decode does not return a collection.

## Size

Encoded length is `20 + n * (8 + 4 * d)` bytes. Encode and decode time are O(n × d). Decode keeps one row buffer of `d` components besides the collection it builds.
