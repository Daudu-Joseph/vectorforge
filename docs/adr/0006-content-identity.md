# 0006. SHA-256 content identity, not a stored object

A vector payload needs a name that stays the same on another operating system, architecture, and compiler. `DefaultHasher` is not that name. A hash written for this crate would be a second implementation of SHA-256.

The name is SHA-256 of the versioned little-endian layout in `docs/specs/content-identity-v1.md`. The library calls RustCrypto `sha2` `0.11.3` with default features disabled, so the OID and allocation features are not pulled in. Rust 1.100 is above that crate's stated 1.88 minimum. The licence is MIT OR Apache-2.0. `Cargo.lock` records the resolution, including `digest` 0.11.3 and `block-buffer` 0.12.2.

`0.11.2` of `sha2` is yanked. `0.10.9` is older and does not receive the current fixes. `0.11.3` is the current stable release, not a release candidate.

This decision does not store payloads, deduplicate them, or protect the collection file. A matching digest is not proof of the same document or the same embedding model. Positive and negative zero stay distinct in the digest. Search ranking is unchanged.

If the layout changes, the identity format version changes with it.
