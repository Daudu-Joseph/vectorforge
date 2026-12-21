# Content identity, format 1

A content identifier names the bits of one vector. It is not a logical record id. Two records can share one payload and keep two `u64` ids. It is not embedding provenance: the same numbers can come from different documents or models, and the same document can produce different numbers. It is not a checksum of a collection file, and it is not encryption or a signature.

The hash is SHA-256, specified by [FIPS 180-4](https://csrc.nist.gov/pubs/fips/180-4/upd1/final), from the RustCrypto `sha2` crate at exactly `0.11.3`, with its default features off. The crate choice is [`0006-content-identity.md`](../adr/0006-content-identity.md).

## Canonical bytes

The hasher reads these bytes and nothing else. Integers and `f32` values are little-endian. The layout does not use the host's struct padding, pointer values, or `HashMap` order.

| Offset | Width | Contents |
| --- | --- | --- |
| 0 | 4 | ASCII `VFID` (`56 46 49 44`) |
| 4 | 2 | identity format version, `u16` = 1 (`01 00`) |
| 6 | 4 | component count, `u32` |
| 10 | 4 × count | each `f32` via its IEEE-754 bit pattern |

A later change to these bytes requires a new identity format version. Version 1 identifiers keep this meaning.

The header is 10 bytes. Each component adds 4 bytes, so the complete sequence for one component is 14 bytes.

Example, `[0.0]`:

```text
56 46 49 44 01 00 01 00 00 00 00 00 00 00
```

Example, `[1.0, 2.0, 3.0]`:

```text
56 46 49 44 01 00 03 00 00 00 00 00 80 3f 00 00 00 40 00 00 40 40
```

SHA-256 of that sequence, calculated with Python `hashlib` and checked in the crate tests:

```text
87f55428e66e044d8d874b8beeb8b90be0201a88841faeef58539eb6292eeb40
```

## What is accepted

The public function is `ContentId::from_components(&[f32])`. It borrows the slice. It feeds the header and each component into the hasher without copying the vector into a byte buffer.

An empty slice is rejected. A length above `MAX_DIMENSION` (65,536) is rejected. NaN and either infinity are rejected. Those limits match the collection file's dimension rule. They are a current implementation limit, not a law of content addressing.

Finite values are hashed as their exact bits. Component order matters. Dimension matters. Positive zero (`00000000`) and negative zero (`80000000`) are different identifiers. Search still treats those two values as equal numbers.

A digest is 32 bytes. Display is lowercase hexadecimal.

## Collision rule for the object store

SHA-256 collisions are not a normal case, and they are not impossible. Packed encoding compares the canonical bits before it reuses an object. If the digest matches and the bits differ, it returns a collision error and does not replace an existing destination. Packed decoding recomputes the digest from the stored payload. Insert and search still do not hash. Encoded-size measurements for synthetic duplicates are in `docs/research/packed-storage-benchmark.md`.
