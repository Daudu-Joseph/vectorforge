# VFCM immutable commit record, version 1

This record is an opt-in V2 format. It does not change V1 `VFML` manifests or named-version files.

## Identity and encoding

All integers are little-endian. The canonical body is the concatenation below, with no padding:

| Field | Encoding | Limit / meaning |
| --- | --- | --- |
| Magic | 4 bytes, `VFCM` | Required |
| Format version | `u16` | Exactly 1 |
| Manifest ID | 32 bytes | Existing V1 manifest SHA-256 trailer |
| Parent count | `u16` | 0 through 1,024 |
| Parents | `count * 32` bytes | Ordered; parent order is identity-bearing |
| Timestamp tag | `u8` | 0 absent; 1 present |
| Timestamp | `i64` seconds, `u32` nanoseconds | Present only for tag 1; nanoseconds below 1,000,000,000 |
| Author tag and value | `u8`, then optional `u32` byte length and UTF-8 bytes | 0 absent; 1 present; at most 65,536 bytes |
| Message tag and value | `u8`, then optional `u32` byte length and UTF-8 bytes | 0 absent; 1 present; at most 65,536 bytes |

The checksum trailer is `SHA-256(canonical_body)`. The commit identity is:

```text
CommitId = SHA-256(b"VectorForge commit identity v1\0" || canonical_body)
```

Every body field participates in identity, including format version, manifest ID, ordered parents, timestamp, author, and message. An absent optional value differs from a present empty value. Strings are their exact UTF-8 bytes; no Unicode normalization is applied. The encoder adds no clock, locale, process, or map-derived data. A commit may have zero parents (root), one parent, or multiple parents; V2.1 stores multiple parents but does not define merge semantics.

The complete record is limited to 1 MiB, including the 32-byte checksum. There are no reserved fields in version 1. Decoding rejects unknown option tags, unsupported versions, invalid UTF-8, duplicate parents, invalid timestamps, over-limit lengths, truncation, trailing bytes, checksum mismatch, and a record whose recomputed identity differs from its filename. A decoder must check lengths before allocating.

## Namespace and publication

The immutable path is `commits/c-<64 lowercase hexadecimal digits>.vfcm`. Publication validates that the referenced manifest exists as one or more immutable V1 named versions and resolves all of its ContentIds through the existing object store. Every direct parent and its ancestry must be present and structurally valid. An iterative graph walk rejects missing or corrupt ancestors, cycles, and a candidate ID already in its parent closure. No V1 file is rewritten and no pre-import ancestry is inferred.

Publication uses the existing immutable-file helper: write a same-directory temporary file, flush and sync it, then hard-link it to the final content-addressed path. Identical duplicate publication succeeds after byte verification; different bytes at the same identity are an integrity error. An interruption before linking leaves no visible record; after linking, the complete record is visible and directory-entry durability follows the platform contract below.

`CommitStore::get` verifies one record's syntax, checksum, and path identity. `CommitStore::validate_history` verifies the reachable commit graph, each referenced manifest identity, and every canonical payload. A publication verifies the candidate manifest and payload closure, and verifies the existing ancestry graph; it does not reread every ancestor's payloads. This bounds normal append work to the candidate snapshot plus the ancestor graph. Since the current V1 object store has no deletion API, missing historical objects indicate external damage or corruption; callers can request full closure validation explicitly.

For `V` immutable V1 names and total `N` bytes across manifests scanned, manifest discovery is O(V + N) in the current implementation. Candidate resolution is proportional to its `P` payload references and payload bytes. Ancestry validation is O(C + E) time and O(C + E) memory for `C` reachable commits and `E` parent edges; the traversal stack can hold pending edges, and each commit is loaded once. Since each record has at most 1,024 parents, E is bounded by 1,024C. No secondary lookup index or cache is introduced in V2.1.

## Durability and compatibility

On Unix, a successful parent-directory `sync_all` is the available directory-entry barrier; it is not a universal power-loss guarantee. If syncing fails after the hard link, publication returns a visible-but-unconfirmed result. On Windows, the standard library cannot sync a directory, so success confirms file sync and process-visible publication, not power-loss persistence of the directory entry. Process-kill tests do not establish power-loss behavior. V2.1 has no mutable refs and therefore no cross-process ref lock.

V1 manifests retain their existing bytes, checksum, names, and behavior. A V1 named version enters V2 only through an explicit root commit that references its existing trailer digest. Its embedding-space metadata is unknown. Canonical V2 manifest encoding and embedding-space field representation remain deferred.
