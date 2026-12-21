// Copyright 2026 Joseph Daudu
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! SHA-256 identity of one vector payload.
//!
//! This is not a logical record id, not an embedding-model name, and not a
//! checksum of a collection file. The byte layout is
//! `docs/specs/content-identity-v1.md`.

use std::fmt;

use sha2::{Digest, Sha256};

use crate::storage::MAX_DIMENSION;

/// Identity format 1. A later layout needs a new version, not a quiet change.
const IDENTITY_VERSION: u16 = 1;

/// Domain-separation prefix. ASCII `VFID`.
const IDENTITY_PREFIX: [u8; 4] = *b"VFID";

/// SHA-256 of the canonical payload bytes.
///
/// Equality is the digest, not the vector. Two copies compare equal and can
/// be a `HashMap` key. The 32 bytes are the digest; [`Display`] prints them
/// as lowercase hexadecimal.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContentId([u8; 32]);

impl ContentId {
    /// Hash `components` with identity format 1.
    ///
    /// Stops at the first failure: an empty slice, a length above
    /// [`MAX_DIMENSION`], then a NaN or an infinity. Positive zero and
    /// negative zero stay different bit patterns. The hasher receives the
    /// 10-byte header and then each component's 4 little-endian bytes. This
    /// function does not build a second copy of the vector.
    pub fn from_components(components: &[f32]) -> Result<Self, ContentError> {
        if components.is_empty() {
            return Err(ContentError::Empty);
        }
        let Ok(dimension) = u32::try_from(components.len()) else {
            return Err(ContentError::Dimension {
                dimension: components.len(),
            });
        };
        if dimension > MAX_DIMENSION {
            return Err(ContentError::Dimension {
                dimension: components.len(),
            });
        }
        if components.iter().any(|component| !component.is_finite()) {
            return Err(ContentError::NonFinite);
        }

        let mut hasher = Sha256::new();
        let mut header = [0u8; 10];
        header[..4].copy_from_slice(&IDENTITY_PREFIX);
        header[4..6].copy_from_slice(&IDENTITY_VERSION.to_le_bytes());
        header[6..10].copy_from_slice(&dimension.to_le_bytes());
        hasher.update(header);
        for component in components {
            hasher.update(component.to_le_bytes());
        }
        let digest = hasher.finalize();
        let mut bytes = [0u8; 32];
        bytes.copy_from_slice(digest.as_slice());
        Ok(Self(bytes))
    }

    /// The digest bytes read from a manifest. This does not hash a payload.
    pub(crate) fn from_digest(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// The 32 digest bytes, in SHA-256 order.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for ContentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in &self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for ContentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ContentId({self})")
    }
}

/// Why a slice is not a content identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentError {
    /// The slice has no components.
    Empty,
    /// The length is above [`MAX_DIMENSION`].
    Dimension { dimension: usize },
    /// A component is NaN or infinite.
    NonFinite,
}

impl fmt::Display for ContentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("a content identity needs at least one component"),
            Self::Dimension { dimension } => {
                write!(
                    f,
                    "dimension {dimension} is above the content-identity limit"
                )
            }
            Self::NonFinite => f.write_str("a content identity rejects NaN and infinity"),
        }
    }
}

impl std::error::Error for ContentError {}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use sha2::{Digest, Sha256};

    use super::{ContentError, ContentId};
    use crate::storage::MAX_DIMENSION;

    fn expect_id(components: &[f32], hex_digest: &str) -> ContentId {
        let id = ContentId::from_components(components).expect("finite");
        assert_eq!(id.to_string(), hex_digest);
        assert_eq!(id.as_bytes().len(), 32);
        id
    }

    #[test]
    fn sha256_of_abc_matches_the_fips_vector() {
        let digest = Sha256::digest(b"abc");
        let mut hex_digest = String::new();
        for byte in digest.as_slice() {
            hex_digest.push_str(&format!("{byte:02x}"));
        }
        assert_eq!(
            hex_digest,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn one_two_three_matches_the_independent_sha256_fixture() {
        // Canonical bytes, from Python hashlib, not from this function:
        // 56 46 49 44 01 00 03 00 00 00 00 00 80 3f 00 00 00 40 00 00 40 40
        let id = expect_id(
            &[1.0, 2.0, 3.0],
            "87f55428e66e044d8d874b8beeb8b90be0201a88841faeef58539eb6292eeb40",
        );
        let again = ContentId::from_components(&[1.0, 2.0, 3.0]).expect("finite");
        assert_eq!(id, again);
        let mut map = HashMap::new();
        map.insert(id, 7u64);
        assert_eq!(map.get(&again), Some(&7));
    }

    #[test]
    fn changed_bits_order_and_length_change_the_identifier() {
        let original = ContentId::from_components(&[1.0, 2.0, 3.0]).expect("finite");
        let changed = ContentId::from_components(&[1.0, 2.0, 3.000001]).expect("finite");
        assert_ne!(original, changed);
        let reordered = expect_id(
            &[1.0, 3.0, 2.0],
            "ec8ab13b9a668b05eb54ca3c32bd85f9f49e4cf4f344014f18001164fdb17714",
        );
        assert_ne!(original, reordered);
        let shorter = expect_id(
            &[1.0, 2.0],
            "7b0d8bd186ef59bdfae3379c31ad5a2f2de864c11a0225424c1e6369fd955ccb",
        );
        assert_ne!(original, shorter);
    }

    #[test]
    fn signed_zero_negative_and_extreme_finite_values_keep_their_bits() {
        let positive = expect_id(
            &[0.0],
            "fc7a9831bc13c1437c149523fbe75c6e32068787914ffe5225f39d02903bf4d3",
        );
        let negative = expect_id(
            &[-0.0],
            "d0afc155c4bcf163e4a218dbc08ac688a1bd6c23bb00d13851261a6d8e9d5baa",
        );
        assert_ne!(positive, negative);
        assert_eq!(0.0f32, -0.0f32);
        expect_id(
            &[-1.0],
            "682bbc239c381be5fdec60e950e4acac8a5ba6423f3b5f215137a1df71873b5a",
        );
        expect_id(
            &[f32::from_bits(0x0080_0000)],
            "7dc63182dfb0a2828ac5c816d88c257362ecc760d36e9e74f142b4a5df14a830",
        );
        expect_id(
            &[f32::from_bits(1)],
            "368e93b9fa29351be952a3a33cb856fce549319af165399d5db2503fb0e03429",
        );
        expect_id(
            &[f32::MAX],
            "724f438efcebd36a23850c1a7b8425eb95ca0499d7d581b9d7f988ab610dcf9b",
        );
        expect_id(
            &[f32::MIN],
            "cb078806f279cb6f2b947d4a9e7cc9a8feb6ef3da8f6eb4ab4eb6ec962b852b3",
        );
    }

    #[test]
    fn empty_wide_and_non_finite_slices_are_rejected() {
        assert_eq!(
            ContentId::from_components(&[]).expect_err("empty"),
            ContentError::Empty
        );
        let wide = vec![0.0; usize::try_from(MAX_DIMENSION).expect("cap") + 1];
        assert_eq!(
            ContentId::from_components(&wide).expect_err("wide"),
            ContentError::Dimension {
                dimension: wide.len()
            }
        );
        let at_limit = vec![1.0; usize::try_from(MAX_DIMENSION).expect("cap")];
        assert!(ContentId::from_components(&at_limit).is_ok());
        assert_eq!(
            ContentId::from_components(&[f32::NAN]).expect_err("nan"),
            ContentError::NonFinite
        );
        assert_eq!(
            ContentId::from_components(&[f32::INFINITY]).expect_err("inf"),
            ContentError::NonFinite
        );
        assert_eq!(
            ContentId::from_components(&[f32::NEG_INFINITY]).expect_err("-inf"),
            ContentError::NonFinite
        );
    }
}
