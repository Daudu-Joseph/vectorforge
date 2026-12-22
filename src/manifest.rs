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

//! A logical collection that names payloads by content id.
//!
//! The bytes are `docs/specs/collection-manifest-v1.md`. A manifest does not
//! contain vector payloads and does not name a segment file. Building one from
//! content ids does not hash those payloads. [`Manifest::resolve`] reads each
//! needed segment once and checks the stored ids. [`Manifest::members_present`]
//! only asks the in-memory index, which does not prove the files are intact.
//!
//! A manifest is not a named version. `PublishedUnconfirmed` means a segment
//! name is visible and the directory sync was not confirmed. Reopening shows
//! that name. Neither is a power-loss proof. Ticket 13 must not treat an
//! unconfirmed segment as a durable dependency of a published version.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;

use sha2::{Digest, Sha256};

use crate::commit::ManifestId;
use crate::content::{ContentError, ContentId};
use crate::storage::{self, FormatError, MAX_DIMENSION, MAX_PAYLOAD_BYTES, StorageError};
use crate::{Collection, Error, Metric, ObjectStore};

const MAGIC: &[u8; 4] = b"VFML";
const FORMAT_VERSION: u16 = 1;
const IDENTITY_VERSION: u16 = 1;
const HEADER_LEN: usize = 28;
const RECORD_LEN: u64 = 40;
const DIGEST_LEN: usize = 32;
/// Most logical records one manifest may name. This is not a format field.
pub const MAX_MANIFEST_RECORDS: u64 = 1_048_576;
pub(crate) const MAX_ENCODED_LEN: usize =
    HEADER_LEN + MAX_MANIFEST_RECORDS as usize * RECORD_LEN as usize + DIGEST_LEN;

/// One logical id and the content id of its vector. The id is not a location.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct LogicalRecord {
    pub id: u64,
    pub content_id: ContentId,
}

/// Why two manifests are not an incremental edit of one collection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IncompatibleManifests {
    pub earlier_dimension: usize,
    pub later_dimension: usize,
    pub earlier_metric: Metric,
    pub later_metric: Metric,
}

/// One logical id after comparing an earlier manifest with a later one.
///
/// [`RecordChange::Unchanged`] keeps a record whose content id is the same.
/// Its row fields still say whether the physical position moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordChange {
    Unchanged {
        id: u64,
        content_id: ContentId,
        earlier_row: usize,
        later_row: usize,
    },
    Modified {
        id: u64,
        earlier: ContentId,
        later: ContentId,
        earlier_row: usize,
        later_row: usize,
    },
    Removed {
        id: u64,
        content_id: ContentId,
        earlier_row: usize,
    },
    Added {
        id: u64,
        content_id: ContentId,
        later_row: usize,
    },
}

/// Deterministic logical changes. The vector payloads were not read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestChanges {
    examined_records: usize,
    changes: Vec<RecordChange>,
}

impl ManifestChanges {
    pub fn examined_records(&self) -> usize {
        self.examined_records
    }

    pub fn changes(&self) -> &[RecordChange] {
        &self.changes
    }

    pub fn unchanged(&self) -> usize {
        self.changes
            .iter()
            .filter(|change| matches!(change, RecordChange::Unchanged { .. }))
            .count()
    }

    pub fn modified(&self) -> usize {
        self.changes
            .iter()
            .filter(|change| matches!(change, RecordChange::Modified { .. }))
            .count()
    }

    pub fn added(&self) -> usize {
        self.changes
            .iter()
            .filter(|change| matches!(change, RecordChange::Added { .. }))
            .count()
    }

    pub fn removed(&self) -> usize {
        self.changes
            .iter()
            .filter(|change| matches!(change, RecordChange::Removed { .. }))
            .count()
    }

    /// Unchanged or modified records whose manifest row is not the earlier row.
    pub fn moved_rows(&self) -> usize {
        self.changes
            .iter()
            .filter(|change| match change {
                RecordChange::Unchanged {
                    earlier_row,
                    later_row,
                    ..
                }
                | RecordChange::Modified {
                    earlier_row,
                    later_row,
                    ..
                } => earlier_row != later_row,
                RecordChange::Removed { .. } | RecordChange::Added { .. } => false,
            })
            .count()
    }
}

#[derive(Clone, Copy)]
struct RecordPlace {
    row: usize,
    content_id: ContentId,
}

fn index_records(records: &[LogicalRecord]) -> BTreeMap<u64, RecordPlace> {
    let mut indexed = BTreeMap::new();
    for (row, record) in records.iter().enumerate() {
        indexed.insert(
            record.id,
            RecordPlace {
                row,
                content_id: record.content_id,
            },
        );
    }
    indexed
}

/// Dimension, metric, and ordered logical records. Payloads live in an object store.
pub struct Manifest {
    dimension: usize,
    metric: Metric,
    records: Vec<LogicalRecord>,
}

impl Manifest {
    /// Build a manifest from known content ids. This does not hash payloads
    /// and does not look in an object store.
    pub fn try_from_records(
        dimension: usize,
        metric: Metric,
        records: Vec<LogicalRecord>,
    ) -> Result<Self, StorageError> {
        let count =
            u64::try_from(records.len()).map_err(|_| StorageError::Format(FormatError::Integer))?;
        checked_budget(count, dimension)?;
        reject_duplicate_ids(&records)?;
        Ok(Self {
            dimension,
            metric,
            records,
        })
    }

    /// Hash each stored row. Use [`Self::try_from_records`] when the content
    /// ids are already known.
    pub fn from_collection(collection: &Collection) -> Result<Self, StorageError> {
        let mut records = Vec::new();
        records
            .try_reserve_exact(collection.len())
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        for (id, vector) in collection.rows() {
            let content_id = match ContentId::from_components(vector) {
                Ok(id) => id,
                Err(ContentError::NonFinite) => {
                    return Err(StorageError::Rejected(Error::NonFinite));
                }
                Err(ContentError::Empty) | Err(ContentError::Dimension { .. }) => {
                    return Err(StorageError::Format(FormatError::Dimension));
                }
            };
            records.push(LogicalRecord { id, content_id });
        }
        Self::try_from_records(collection.dimension(), collection.metric(), records)
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn records(&self) -> &[LogicalRecord] {
        &self.records
    }

    /// Identity of these exact V1 manifest bytes, equal to their SHA-256 trailer.
    pub fn id(&self) -> Result<ManifestId, StorageError> {
        let mut header = Vec::new();
        header
            .try_reserve_exact(HEADER_LEN)
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        write_header(&mut header, self.dimension, self.metric, self.records.len())?;
        let mut hasher = Sha256::new();
        hasher.update(header);
        for record in &self.records {
            hasher.update(record.id.to_le_bytes());
            hasher.update(record.content_id.as_bytes());
        }
        Ok(ManifestId::from_bytes(hasher.finalize().into()))
    }

    /// Logical bytes of the id and content-id table. This is not a payload size.
    pub fn record_bytes(&self) -> u64 {
        self.records.len() as u64 * RECORD_LEN
    }

    /// Compare `earlier` with this later manifest by logical id and content id.
    ///
    /// The same id and content id are unchanged even when their row positions differ.
    /// Row positions are still reported, because a graph node is currently a collection row.
    /// A shared content id does not merge two logical ids. This does not read payloads,
    /// segments, or the reason an application changed a vector.
    ///
    /// Different dimension or metric is [`IncompatibleManifests`]. Those collections are
    /// not treated as an incremental edit.
    pub fn compare(&self, earlier: &Manifest) -> Result<ManifestChanges, IncompatibleManifests> {
        if self.dimension != earlier.dimension || self.metric != earlier.metric {
            return Err(IncompatibleManifests {
                earlier_dimension: earlier.dimension,
                later_dimension: self.dimension,
                earlier_metric: earlier.metric,
                later_metric: self.metric,
            });
        }
        let earlier_at = index_records(&earlier.records);
        let later_at = index_records(&self.records);
        let mut changes = Vec::new();
        let mut left = earlier_at.iter().peekable();
        let mut right = later_at.iter().peekable();
        while left.peek().is_some() || right.peek().is_some() {
            match (left.peek().copied(), right.peek().copied()) {
                (Some((&id, &earlier_place)), Some((&other, &later_place))) if id == other => {
                    left.next();
                    right.next();
                    if earlier_place.content_id == later_place.content_id {
                        changes.push(RecordChange::Unchanged {
                            id,
                            content_id: earlier_place.content_id,
                            earlier_row: earlier_place.row,
                            later_row: later_place.row,
                        });
                    } else {
                        changes.push(RecordChange::Modified {
                            id,
                            earlier: earlier_place.content_id,
                            later: later_place.content_id,
                            earlier_row: earlier_place.row,
                            later_row: later_place.row,
                        });
                    }
                }
                (Some((&id, &place)), Some((&other, _))) if id < other => {
                    left.next();
                    changes.push(RecordChange::Removed {
                        id,
                        content_id: place.content_id,
                        earlier_row: place.row,
                    });
                }
                (Some(_), Some((&id, &place))) => {
                    right.next();
                    changes.push(RecordChange::Added {
                        id,
                        content_id: place.content_id,
                        later_row: place.row,
                    });
                }
                (Some((&id, &place)), None) => {
                    left.next();
                    changes.push(RecordChange::Removed {
                        id,
                        content_id: place.content_id,
                        earlier_row: place.row,
                    });
                }
                (None, Some((&id, &place))) => {
                    right.next();
                    changes.push(RecordChange::Added {
                        id,
                        content_id: place.content_id,
                        later_row: place.row,
                    });
                }
                (None, None) => break,
            }
        }
        Ok(ManifestChanges {
            examined_records: earlier.records.len() + self.records.len(),
            changes,
        })
    }

    /// `28 + 40N + 32`.
    pub fn encoded_len(&self) -> usize {
        HEADER_LEN + self.records.len() * RECORD_LEN as usize + DIGEST_LEN
    }

    pub fn encode(&self, writer: &mut impl Write) -> Result<(), StorageError> {
        let mut body = Vec::new();
        body.try_reserve_exact(self.encoded_len() - DIGEST_LEN)
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        write_header(&mut body, self.dimension, self.metric, self.records.len())?;
        for record in &self.records {
            body.write_all(&record.id.to_le_bytes())?;
            body.write_all(record.content_id.as_bytes())?;
        }
        let digest = Sha256::digest(&body);
        writer.write_all(&body)?;
        writer.write_all(&digest)?;
        Ok(())
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, StorageError> {
        if bytes.len() < HEADER_LEN + DIGEST_LEN {
            return Err(StorageError::Format(FormatError::Truncated));
        }
        if &bytes[0..4] != MAGIC {
            return Err(StorageError::Format(FormatError::Magic));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != FORMAT_VERSION {
            return Err(StorageError::Format(FormatError::Version {
                found: version,
            }));
        }
        let identity = u16::from_le_bytes([bytes[6], bytes[7]]);
        if identity != IDENTITY_VERSION {
            return Err(StorageError::Format(FormatError::Version {
                found: identity,
            }));
        }
        let dimension = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let metric = storage::metric_from_tag(bytes[12])?;
        if bytes[13] != 0 || bytes[14] != 0 || bytes[15] != 0 || bytes[24..28] != [0, 0, 0, 0] {
            return Err(StorageError::Format(FormatError::Reserved));
        }
        let count = u64::from_le_bytes(
            bytes[16..24]
                .try_into()
                .map_err(|_| StorageError::Format(FormatError::Integer))?,
        );
        let dimension_usize =
            usize::try_from(dimension).map_err(|_| StorageError::Format(FormatError::Integer))?;
        checked_budget(count, dimension_usize)?;
        let table = count
            .checked_mul(RECORD_LEN)
            .ok_or(StorageError::Format(FormatError::Overflow))?;
        let body_len = (HEADER_LEN as u64)
            .checked_add(table)
            .ok_or(StorageError::Format(FormatError::Overflow))?;
        let file_len = body_len
            .checked_add(DIGEST_LEN as u64)
            .ok_or(StorageError::Format(FormatError::Overflow))?;
        let file_len =
            usize::try_from(file_len).map_err(|_| StorageError::Format(FormatError::Integer))?;
        if bytes.len() < file_len {
            return Err(StorageError::Format(FormatError::Truncated));
        }
        if bytes.len() > file_len {
            return Err(StorageError::Format(FormatError::Trailing));
        }
        let body = &bytes[..bytes.len() - DIGEST_LEN];
        let digest = Sha256::digest(body);
        if digest.as_slice() != &bytes[bytes.len() - DIGEST_LEN..] {
            return Err(StorageError::Format(FormatError::Integrity));
        }
        let mut records = Vec::new();
        let count_usize =
            usize::try_from(count).map_err(|_| StorageError::Format(FormatError::Integer))?;
        records
            .try_reserve_exact(count_usize)
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        for index in 0..count_usize {
            let start = HEADER_LEN + index * RECORD_LEN as usize;
            let id = u64::from_le_bytes(
                body[start..start + 8]
                    .try_into()
                    .map_err(|_| StorageError::Format(FormatError::Integer))?,
            );
            let mut digest = [0u8; 32];
            digest.copy_from_slice(&body[start + 8..start + 40]);
            records.push(LogicalRecord {
                id,
                content_id: ContentId::from_digest(digest),
            });
        }
        reject_duplicate_ids(&records)?;
        Ok(Self {
            dimension: dimension_usize,
            metric,
            records,
        })
    }

    /// Index membership only. A `true` result does not read the segment files.
    pub fn members_present(&self, store: &ObjectStore) -> bool {
        self.dimension == store.dimension()
            && self
                .records
                .iter()
                .all(|record| store.contains(&record.content_id))
    }

    /// Check the store dimension, read each needed segment once, and build a
    /// collection in manifest order. Cosine still rejects a zero norm.
    pub fn resolve(&self, store: &ObjectStore) -> Result<Collection, StorageError> {
        if store.dimension() != self.dimension {
            return Err(StorageError::Format(FormatError::Dimension));
        }
        let ids: Vec<ContentId> = self
            .records
            .iter()
            .map(|record| record.content_id)
            .collect();
        let payloads = store.read_payloads(&ids)?;
        let mut collection =
            Collection::new(self.dimension, self.metric).map_err(StorageError::Rejected)?;
        for (record, payload) in self.records.iter().zip(payloads) {
            collection
                .insert(record.id, &payload)
                .map_err(StorageError::Rejected)?;
        }
        Ok(collection)
    }
}

fn checked_budget(count: u64, dimension: usize) -> Result<(), StorageError> {
    let dimension =
        u32::try_from(dimension).map_err(|_| StorageError::Format(FormatError::Integer))?;
    if dimension == 0 || dimension > MAX_DIMENSION {
        return Err(StorageError::Format(FormatError::Limit));
    }
    if count > MAX_MANIFEST_RECORDS {
        return Err(StorageError::Format(FormatError::Limit));
    }
    let table = count
        .checked_mul(RECORD_LEN)
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    if table > MAX_PAYLOAD_BYTES {
        return Err(StorageError::Format(FormatError::Limit));
    }
    let width = u64::from(dimension)
        .checked_mul(4)
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    let expanded = count
        .checked_mul(width)
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    if expanded > MAX_PAYLOAD_BYTES {
        return Err(StorageError::Format(FormatError::Limit));
    }
    Ok(())
}

fn reject_duplicate_ids(records: &[LogicalRecord]) -> Result<(), StorageError> {
    let mut seen = HashSet::new();
    seen.try_reserve(records.len())
        .map_err(|_| StorageError::Rejected(Error::Capacity))?;
    for record in records {
        if !seen.insert(record.id) {
            return Err(StorageError::Rejected(Error::DuplicateId));
        }
    }
    Ok(())
}

fn write_header(
    body: &mut Vec<u8>,
    dimension: usize,
    metric: Metric,
    count: usize,
) -> Result<(), StorageError> {
    let dimension =
        u32::try_from(dimension).map_err(|_| StorageError::Format(FormatError::Integer))?;
    let count = u64::try_from(count).map_err(|_| StorageError::Format(FormatError::Integer))?;
    body.write_all(MAGIC)?;
    body.write_all(&FORMAT_VERSION.to_le_bytes())?;
    body.write_all(&IDENTITY_VERSION.to_le_bytes())?;
    body.write_all(&dimension.to_le_bytes())?;
    body.write_all(&[storage::metric_tag(metric), 0])?;
    body.write_all(&0u16.to_le_bytes())?;
    body.write_all(&count.to_le_bytes())?;
    body.write_all(&0u32.to_le_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ObjectStore;
    use std::fs;
    use std::path::PathBuf;

    fn scratch(label: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::var_os("VECTORFORGE_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = root.join(format!(
            "vectorforge-manifest-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    fn id_of(vector: &[f32]) -> ContentId {
        ContentId::from_components(vector).expect("id")
    }

    fn encode(manifest: &Manifest) -> Vec<u8> {
        let mut bytes = Vec::new();
        manifest.encode(&mut bytes).expect("encode");
        bytes
    }

    #[test]
    fn an_empty_manifest_round_trips_and_a_duplicate_id_is_rejected() {
        let manifest = Manifest::try_from_records(4, Metric::Dot, Vec::new()).expect("empty");
        assert!(manifest.is_empty());
        assert_eq!(manifest.encoded_len(), 60);
        let bytes = encode(&manifest);
        assert_eq!(bytes.len(), 60);
        assert_eq!(&bytes[0..4], b"VFML");
        let again = encode(&manifest);
        assert_eq!(bytes, again);
        let decoded = Manifest::decode(&bytes).expect("decode");
        assert_eq!(decoded.dimension(), 4);
        assert_eq!(decoded.metric(), Metric::Dot);
        assert!(decoded.is_empty());
        let shared = id_of(&[1.0]);
        let records = vec![
            LogicalRecord {
                id: 1,
                content_id: shared,
            },
            LogicalRecord {
                id: u64::MAX,
                content_id: shared,
            },
        ];
        let manifest = Manifest::try_from_records(1, Metric::Cosine, records).expect("shared");
        assert_eq!(manifest.len(), 2);
        assert_eq!(manifest.records()[1].id, u64::MAX);
        let duplicate = vec![
            LogicalRecord {
                id: 7,
                content_id: shared,
            },
            LogicalRecord {
                id: 7,
                content_id: id_of(&[2.0]),
            },
        ];
        assert!(matches!(
            Manifest::try_from_records(1, Metric::SquaredEuclidean, duplicate),
            Err(StorageError::Rejected(Error::DuplicateId))
        ));
        assert!(matches!(
            Manifest::try_from_records(0, Metric::Dot, Vec::new()),
            Err(StorageError::Format(FormatError::Limit))
        ));
    }

    #[test]
    fn a_hand_built_record_matches_the_encoder() {
        let content = id_of(&[1.0]);
        let manifest = Manifest::try_from_records(
            1,
            Metric::Dot,
            vec![LogicalRecord {
                id: 7,
                content_id: content,
            }],
        )
        .expect("one");
        let mut expected = Vec::new();
        expected.extend_from_slice(b"VFML");
        expected.extend_from_slice(&1u16.to_le_bytes());
        expected.extend_from_slice(&1u16.to_le_bytes());
        expected.extend_from_slice(&1u32.to_le_bytes());
        expected.push(1);
        expected.push(0);
        expected.extend_from_slice(&0u16.to_le_bytes());
        expected.extend_from_slice(&1u64.to_le_bytes());
        expected.extend_from_slice(&0u32.to_le_bytes());
        expected.extend_from_slice(&7u64.to_le_bytes());
        expected.extend_from_slice(content.as_bytes());
        let digest = Sha256::digest(&expected);
        expected.extend_from_slice(&digest);
        assert_eq!(expected.len(), 28 + 40 + 32);
        assert_eq!(encode(&manifest), expected);
        let decoded = Manifest::decode(&expected).expect("decode");
        assert_eq!(decoded.records()[0].id, 7);
        assert_eq!(decoded.records()[0].content_id, content);
    }

    #[test]
    fn damaged_manifest_bytes_are_rejected() {
        let content = id_of(&[1.0, 2.0]);
        let manifest = Manifest::try_from_records(
            2,
            Metric::Dot,
            vec![LogicalRecord {
                id: 4,
                content_id: content,
            }],
        )
        .expect("manifest");
        let good = encode(&manifest);
        let mut magic = good.clone();
        magic[0] = b'X';
        assert!(matches!(
            Manifest::decode(&magic),
            Err(StorageError::Format(FormatError::Magic))
        ));
        let mut version = good.clone();
        version[4] = 2;
        assert!(matches!(
            Manifest::decode(&version),
            Err(StorageError::Format(FormatError::Version { found: 2 }))
        ));
        let mut metric = good.clone();
        metric[12] = 0;
        assert!(matches!(
            Manifest::decode(&metric),
            Err(StorageError::Format(FormatError::Metric { found: 0 }))
        ));
        let mut reserved = good.clone();
        reserved[13] = 1;
        assert!(matches!(
            Manifest::decode(&reserved),
            Err(StorageError::Format(FormatError::Reserved))
        ));
        let mut flipped = good.clone();
        flipped[28] ^= 0x01;
        assert!(matches!(
            Manifest::decode(&flipped),
            Err(StorageError::Format(FormatError::Integrity))
        ));
        let mut reference = good.clone();
        reference[36] ^= 0x01;
        assert!(matches!(
            Manifest::decode(&reference),
            Err(StorageError::Format(FormatError::Integrity))
        ));
        assert!(matches!(
            Manifest::decode(&good[..good.len() - 1]),
            Err(StorageError::Format(FormatError::Truncated))
        ));
        let mut trailing = good.clone();
        trailing.push(0);
        assert!(matches!(
            Manifest::decode(&trailing),
            Err(StorageError::Format(FormatError::Trailing))
        ));
        let mut huge = vec![0u8; HEADER_LEN + DIGEST_LEN];
        huge[0..4].copy_from_slice(b"VFML");
        huge[4..6].copy_from_slice(&1u16.to_le_bytes());
        huge[6..8].copy_from_slice(&1u16.to_le_bytes());
        huge[8..12].copy_from_slice(&1u32.to_le_bytes());
        huge[12] = 1;
        huge[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            Manifest::decode(&huge),
            Err(StorageError::Format(FormatError::Limit))
        ));
        huge[8..12].copy_from_slice(&768u32.to_le_bytes());
        huge[16..24].copy_from_slice(&87_382u64.to_le_bytes());
        assert!(matches!(
            Manifest::decode(&huge),
            Err(StorageError::Format(FormatError::Limit))
        ));
    }

    #[test]
    fn two_manifests_share_payloads_and_resolve_after_reopen() {
        let dir = scratch("share");
        let mut store = ObjectStore::open(&dir, 2).expect("open");
        let a = [1.0, 0.0];
        let b = [0.0, 1.0];
        let c = [1.0, 1.0];
        let d = [2.0, 0.0];
        store.put_batch(&[&a, &b, &c]).expect("three");
        let first = fs::read(dir.join("s00000001.vfsg")).expect("segment");
        assert_eq!(first.len(), 172);
        store.put_batch(&[&d]).expect("four");
        assert_eq!(
            fs::metadata(dir.join("s00000002.vfsg"))
                .expect("second")
                .len(),
            92
        );
        assert_eq!(fs::read(dir.join("s00000001.vfsg")).expect("same"), first);
        let manifest_a = Manifest::try_from_records(
            2,
            Metric::Dot,
            vec![
                LogicalRecord {
                    id: 101,
                    content_id: id_of(&a),
                },
                LogicalRecord {
                    id: 102,
                    content_id: id_of(&b),
                },
                LogicalRecord {
                    id: 103,
                    content_id: id_of(&c),
                },
            ],
        )
        .expect("a");
        let encoded_a = encode(&manifest_a);
        assert_eq!(encoded_a.len(), 180);
        let manifest_b = Manifest::try_from_records(
            2,
            Metric::SquaredEuclidean,
            vec![
                LogicalRecord {
                    id: 101,
                    content_id: id_of(&a),
                },
                LogicalRecord {
                    id: 102,
                    content_id: id_of(&b),
                },
                LogicalRecord {
                    id: 103,
                    content_id: id_of(&d),
                },
            ],
        )
        .expect("b");
        assert_eq!(encode(&manifest_a), encoded_a);
        assert_eq!(manifest_b.encoded_len(), 180);
        let resolved = manifest_a.resolve(&store).expect("resolve a");
        let rows: Vec<(u64, Vec<f32>)> = resolved
            .rows()
            .map(|(id, row)| (id, row.to_vec()))
            .collect();
        assert_eq!(
            rows,
            vec![
                (101, vec![1.0, 0.0]),
                (102, vec![0.0, 1.0]),
                (103, vec![1.0, 1.0])
            ]
        );
        assert_eq!(
            resolved.search(&[1.0, 0.0], 1).expect("search"),
            vec![crate::Hit {
                id: 101,
                score: 1.0
            }]
        );
        drop(store);
        let store = ObjectStore::open(&dir, 2).expect("reopen");
        assert_eq!(fs::read(dir.join("s00000001.vfsg")).expect("still"), first);
        let manifest_a = Manifest::decode(&encoded_a).expect("decode");
        let resolved_a = manifest_a.resolve(&store).expect("reopen a");
        assert_eq!(resolved_a.len(), 3);
        assert_eq!(resolved_a.rows().next().expect("row").0, 101);
        let resolved_b = manifest_b.resolve(&store).expect("resolve b");
        assert_eq!(resolved_b.metric(), Metric::SquaredEuclidean);
        let rows: Vec<(u64, Vec<f32>)> = resolved_b
            .rows()
            .map(|(id, row)| (id, row.to_vec()))
            .collect();
        assert_eq!(
            rows,
            vec![
                (101, vec![1.0, 0.0]),
                (102, vec![0.0, 1.0]),
                (103, vec![2.0, 0.0])
            ]
        );
        assert!(store.object_count() == 4);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn resolve_checks_the_store_and_cosine_rejects_a_zero_norm() {
        let dir = scratch("resolve");
        let mut store = ObjectStore::open(&dir, 1).expect("open");
        store.put_batch(&[&[0.0], &[3.0]]).expect("put");
        let zero = Manifest::try_from_records(
            1,
            Metric::Cosine,
            vec![LogicalRecord {
                id: 1,
                content_id: id_of(&[0.0]),
            }],
        )
        .expect("cosine");
        assert!(matches!(
            zero.resolve(&store),
            Err(StorageError::Rejected(Error::ZeroNorm))
        ));
        let missing = Manifest::try_from_records(
            1,
            Metric::Dot,
            vec![LogicalRecord {
                id: 9,
                content_id: id_of(&[4.0]),
            }],
        )
        .expect("missing");
        assert!(!missing.members_present(&store));
        assert!(matches!(
            missing.resolve(&store),
            Err(StorageError::Io(ref error)) if error.kind() == std::io::ErrorKind::NotFound
        ));
        let present = Manifest::try_from_records(
            1,
            Metric::Dot,
            vec![LogicalRecord {
                id: 2,
                content_id: id_of(&[3.0]),
            }],
        )
        .expect("present");
        assert!(present.members_present(&store));
        let path = dir.join("s00000001.vfsg");
        let mut damaged = fs::read(&path).expect("read");
        damaged[20] ^= 0xff;
        fs::write(&path, damaged).expect("damage");
        assert!(present.members_present(&store));
        assert!(matches!(
            present.resolve(&store),
            Err(StorageError::Format(FormatError::Integrity))
        ));
        let other = ObjectStore::open(scratch("other"), 2).expect("other");
        assert!(matches!(
            present.resolve(&other),
            Err(StorageError::Format(FormatError::Dimension))
        ));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn repeated_references_read_each_segment_once() {
        let dir = scratch("reads");
        let mut store = ObjectStore::open(&dir, 1).expect("open");
        store.put_batch(&[&[1.0], &[2.0], &[3.0]]).expect("first");
        store.put_batch(&[&[4.0]]).expect("second");
        let first = id_of(&[1.0]);
        let second = id_of(&[4.0]);
        let manifest = Manifest::try_from_records(
            1,
            Metric::Dot,
            vec![
                LogicalRecord {
                    id: 1,
                    content_id: first,
                },
                LogicalRecord {
                    id: 2,
                    content_id: first,
                },
                LogicalRecord {
                    id: 3,
                    content_id: first,
                },
                LogicalRecord {
                    id: 4,
                    content_id: second,
                },
                LogicalRecord {
                    id: 5,
                    content_id: second,
                },
            ],
        )
        .expect("manifest");
        let _ = crate::store::take_segment_reads();
        let resolved = manifest.resolve(&store).expect("resolve");
        assert_eq!(crate::store::take_segment_reads(), 2);
        assert_eq!(resolved.len(), 5);
        assert_eq!(resolved.rows().next().expect("row").1, &[1.0]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn from_collection_keeps_ids_order_and_metric() {
        let mut collection = Collection::new(1, Metric::Dot).expect("collection");
        collection.insert(8, &[2.0]).expect("8");
        collection.insert(3, &[1.0]).expect("3");
        let manifest = Manifest::from_collection(&collection).expect("manifest");
        assert_eq!(manifest.records()[0].id, 8);
        assert_eq!(manifest.records()[1].content_id, id_of(&[1.0]));
        let known = Manifest::try_from_records(
            1,
            Metric::Dot,
            vec![LogicalRecord {
                id: 3,
                content_id: manifest.records()[1].content_id,
            }],
        )
        .expect("known");
        assert_eq!(known.records()[0].content_id, id_of(&[1.0]));
    }

    fn manifest(metric: Metric, records: Vec<LogicalRecord>) -> Manifest {
        Manifest::try_from_records(1, metric, records).expect("manifest")
    }

    fn record(id: u64, vector: &[f32]) -> LogicalRecord {
        LogicalRecord {
            id,
            content_id: id_of(vector),
        }
    }

    #[test]
    fn identical_manifests_are_unchanged_including_an_empty_pair() {
        let empty = manifest(Metric::Dot, Vec::new());
        let none = empty.compare(&empty).expect("empty");
        assert_eq!(none.examined_records(), 0);
        assert!(none.changes().is_empty());
        let same = manifest(Metric::Dot, vec![record(7, &[1.0]), record(2, &[3.0])]);
        let changes = same.compare(&same).expect("same");
        assert_eq!(changes.unchanged(), 2);
        assert_eq!(changes.modified(), 0);
        assert_eq!(changes.added(), 0);
        assert_eq!(changes.removed(), 0);
        assert_eq!(
            changes.changes()[0],
            RecordChange::Unchanged {
                id: 2,
                content_id: id_of(&[3.0]),
                earlier_row: 1,
                later_row: 1,
            }
        );
    }

    #[test]
    fn replacements_additions_removals_and_reordered_rows_keep_logical_identity() {
        let shared = id_of(&[4.0]);
        let earlier = manifest(
            Metric::Dot,
            vec![
                record(1, &[1.0]),
                LogicalRecord {
                    id: 2,
                    content_id: shared,
                },
                record(9, &[9.0]),
            ],
        );
        let later = manifest(Metric::Cosine, vec![record(9, &[9.0])]);
        let mismatch = later.compare(&earlier).expect_err("metric");
        assert_eq!(mismatch.earlier_metric, Metric::Dot);
        assert_eq!(mismatch.later_metric, Metric::Cosine);
        let wrong_dimension =
            Manifest::try_from_records(2, Metric::Dot, vec![record(1, &[1.0, 0.0])]).expect("wide");
        let mismatch = wrong_dimension.compare(&earlier).expect_err("dimension");
        assert_eq!(mismatch.earlier_dimension, 1);
        assert_eq!(mismatch.later_dimension, 2);

        assert!(
            Manifest::try_from_records(1, Metric::Dot, vec![record(2, &[0.0]), record(2, &[5.0])])
                .is_err()
        );

        let later = manifest(
            Metric::Dot,
            vec![record(9, &[8.0]), record(4, &[4.0]), record(2, &[-0.0])],
        );
        let changes = later.compare(&earlier).expect("compare");
        assert_eq!(changes.examined_records(), 6);
        assert_eq!(earlier.record_bytes() + later.record_bytes(), 6 * 40);
        assert_eq!(changes.unchanged(), 0);
        assert_eq!(changes.modified(), 2);
        assert_eq!(changes.removed(), 1);
        assert_eq!(changes.added(), 1);
        assert_eq!(
            changes.changes(),
            &[
                RecordChange::Removed {
                    id: 1,
                    content_id: id_of(&[1.0]),
                    earlier_row: 0,
                },
                RecordChange::Modified {
                    id: 2,
                    earlier: shared,
                    later: id_of(&[-0.0]),
                    earlier_row: 1,
                    later_row: 2,
                },
                RecordChange::Added {
                    id: 4,
                    content_id: shared,
                    later_row: 1,
                },
                RecordChange::Modified {
                    id: 9,
                    earlier: id_of(&[9.0]),
                    later: id_of(&[8.0]),
                    earlier_row: 2,
                    later_row: 0,
                },
            ]
        );
        assert_eq!(changes.moved_rows(), 2);
        assert_ne!(id_of(&[0.0]), id_of(&[-0.0]));
        let positive = manifest(Metric::Dot, vec![record(1, &[0.0])]);
        let negative = manifest(Metric::Dot, vec![record(1, &[-0.0])]);
        assert_eq!(negative.compare(&positive).expect("sign").modified(), 1);
    }

    #[test]
    fn a_reordered_unchanged_record_is_not_modified_and_a_large_id_stays_put() {
        let earlier = manifest(
            Metric::SquaredEuclidean,
            vec![record(u64::MAX, &[2.0]), record(1, &[1.0])],
        );
        let later = manifest(
            Metric::SquaredEuclidean,
            vec![record(1, &[1.0]), record(u64::MAX, &[2.0])],
        );
        let changes = later.compare(&earlier).expect("reorder");
        assert_eq!(changes.unchanged(), 2);
        assert_eq!(changes.modified(), 0);
        assert_eq!(changes.added(), 0);
        assert_eq!(changes.removed(), 0);
        assert_eq!(changes.moved_rows(), 2);
        let only_new = manifest(Metric::Dot, vec![record(3, &[1.0])]);
        let added = only_new
            .compare(&manifest(Metric::Dot, Vec::new()))
            .expect("all added");
        assert_eq!(added.added(), 1);
        assert_eq!(added.unchanged(), 0);
        let removed = manifest(Metric::Dot, Vec::new())
            .compare(&only_new)
            .expect("all removed");
        assert_eq!(removed.removed(), 1);
    }

    #[test]
    fn fifty_thousand_replacements_do_not_read_payloads_or_invent_ids() {
        let earlier_records: Vec<_> = (0..50_000u64).map(|id| record(id, &[id as f32])).collect();
        let mut later_records = earlier_records.clone();
        for record in &mut later_records[..2_500] {
            record.content_id = id_of(&[-(record.id as f32) - 1.0]);
        }
        let earlier = manifest(Metric::Dot, earlier_records);
        let later = manifest(Metric::Dot, later_records);
        let changes = later.compare(&earlier).expect("fifty thousand");
        assert_eq!(changes.examined_records(), 100_000);
        assert_eq!(changes.unchanged(), 47_500);
        assert_eq!(changes.modified(), 2_500);
        assert_eq!(changes.added(), 0);
        assert_eq!(changes.removed(), 0);
        assert_eq!(changes.moved_rows(), 0);
        assert_eq!(earlier.record_bytes() + later.record_bytes(), 100_000 * 40);
    }
}
