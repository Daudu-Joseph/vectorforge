# Branch reference record V1

This format stores one mutable name-to-commit pointer. It does not copy vector payloads, manifests, or commit records. A reference points to an existing immutable `CommitId`.

## Canonical encoding

All integers are unsigned little-endian except where stated. A record has exactly this layout:

| Field | Width | Encoding |
| --- | ---: | --- |
| Magic | 4 bytes | ASCII `VFBR` |
| Format version | 2 bytes | `u16`, value 1 |
| Branch-name length | 1 byte | `u8`, 1 through 63 |
| Branch name | 1-63 bytes | ASCII bytes, exact canonical spelling |
| Commit identity | 32 bytes | `CommitId` digest bytes |
| Checksum | 32 bytes | SHA-256 defined below |

The body is the magic, version, name length, name, and CommitId in the order shown. The checksum is:

```text
SHA-256("VectorForge branch reference checksum v1\0" || body)
```

The total record length is `71 + name_length`, from 72 through 134 bytes. Decoders reject short or extra bytes, unsupported versions, invalid names, a mismatch between the embedded name and filename, and checksum mismatch. Decode length is bounded before allocation. No optional fields, padding, or trailing bytes exist in V1.

## Branch names and paths

Names are 1-63 ASCII bytes matching `[a-z0-9]+(?:-[a-z0-9]+)*`. Uppercase, underscores, dots, separators, whitespace, Unicode, and empty names are rejected. The names `con`, `prn`, `aux`, `nul`, `com1` through `com9`, and `lpt1` through `lpt9` are rejected for Windows portability. This grammar prevents path traversal and case-folding collisions.

The reference path is `refs/branch-<name>.vfref`. The coordination file is `refs/.branch-writer.lock`; it is opened without truncation and is never replaced or deleted during normal operation. Its existence is not lock ownership.

## Operations

Branch creation holds the store-wide writer lock, validates the target commit, its reachable ancestry, manifests, and canonical payloads, rejects an existing name, then publishes a new reference without overwriting an existing destination. Advancement holds the same lock while reading and validating the old record, comparing the expected old CommitId, validating the new commit and its reachable data, and publishing the replacement. A stale expected value returns the current identity and makes no write.

Lookup opens and decodes one record. Listing accepts only files in the canonical namespace, validates every record and target commit, and returns branches sorted by name. A malformed candidate in the namespace is an error; it is not silently skipped. Temporary siblings do not match the canonical `.vfref` suffix and are never promoted during reopening.

## Work and lock scope

A lookup validates the target commit and its reachable commit ancestry, manifests, and canonical payloads. Its work grows with the reachable commit graph, manifest lookup work, and referenced payload data; no constant-time lookup claim is made. Listing performs that validation for each branch. Branch creation and advancement serialize writers through one store-wide lock, held from the branch-head read through target validation and reference publication. Lock hold time therefore includes target-history validation and file synchronization. Readers do not acquire this lock. No latency measurement is claimed for this implementation.
## Publication and durability

An advancement writes a unique same-directory temporary file with exclusive creation, writes the complete record, flushes and calls `sync_all`, then replaces the existing reference with same-directory `std::fs::rename`. It never deletes the current reference first. Branch creation uses the existing `publish_immutable_file` no-replace operation, implemented with a same-directory hard link. The refs filesystem must support same-filesystem hard links for branch creation.

On Unix, successful parent-directory synchronization after rename is the requested directory-entry durability barrier. A failure after rename is reported as published but durability unconfirmed. On Windows, safe standard-library code syncs the file but cannot sync the parent directory; successful replacement does not establish power-loss durability of the directory entry. These are operating-system requests and boundaries, not universal power-loss guarantees. Process-termination tests do not prove power-loss behavior.

Readers do not take the writer lock. They open one reference file and observe one committed record. Each lookup is a separate snapshot; multiple lookups can straddle an advancement. The protocol coordinates cooperating writers only and targets supported local filesystems. Network filesystem lock and rename semantics are not claimed.
