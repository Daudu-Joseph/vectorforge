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

//! One packed file for a single collection.
//!
//! Identical payloads are stored once. Each logical id keeps its own record.
//! The layout is `docs/specs/packed-collection-v1.md`. Saving rewrites the
//! whole file. This is not shared storage across versions, and loading
//! rebuilds a normal in-memory collection, duplicates included.

use std::collections::HashMap;
use std::io::{Read, Write};

use crate::content::{ContentError, ContentId};
use crate::storage::{
    self, FormatError, MAX_DIMENSION, MAX_PAYLOAD_BYTES, StorageError, open_collection_reader,
    publish_new_file,
};
use crate::{Collection, Error};

const MAGIC: &[u8; 4] = b"VFPK";
const VERSION: u16 = 1;
const HEADER_LEN: usize = 28;

/// Bytes in a valid packed file: header, unique objects, then logical records.
///
/// `logical` is the record count. `objects` is the unique-payload count.
/// The expanded component bytes `logical × dimension × 4` and the object
/// table are each refused above [`MAX_PAYLOAD_BYTES`]. A short file can still
/// declare a huge record count; that declaration is refused here, before a
/// matrix is allocated. Passing this check is not a promise about process memory.
pub(crate) fn packed_encoded_len(
    dimension: u32,
    logical: u64,
    objects: u32,
) -> Result<u64, StorageError> {
    if dimension == 0 {
        return Err(StorageError::Format(FormatError::Dimension));
    }
    if dimension > MAX_DIMENSION {
        return Err(StorageError::Format(FormatError::Limit));
    }
    let width = u64::from(dimension)
        .checked_mul(4)
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    let expanded = logical
        .checked_mul(width)
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    if expanded > MAX_PAYLOAD_BYTES {
        return Err(StorageError::Format(FormatError::Limit));
    }
    let object_count = u64::from(objects);
    if object_count > logical {
        return Err(StorageError::Format(FormatError::Unreferenced));
    }
    if logical > 0 && object_count == 0 {
        return Err(StorageError::Format(FormatError::Reference));
    }
    let object_bytes = 32u64
        .checked_add(width)
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    let object_table = object_count
        .checked_mul(object_bytes)
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    if object_table > MAX_PAYLOAD_BYTES {
        return Err(StorageError::Format(FormatError::Limit));
    }
    let records = logical
        .checked_mul(12)
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    (HEADER_LEN as u64)
        .checked_add(object_table)
        .and_then(|sum| sum.checked_add(records))
        .ok_or(StorageError::Format(FormatError::Overflow))
}

struct Plan {
    /// Object ordinal of each logical row, in collection order.
    ordinals: Vec<u32>,
    /// First collection row of each unique payload, in first-seen order.
    first_row: Vec<usize>,
    /// Content id of each unique payload, parallel to `first_row`.
    ids: Vec<ContentId>,
}

fn same_bits(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

fn content_id_of(components: &[f32]) -> Result<ContentId, StorageError> {
    let id = ContentId::from_components(components).map_err(content_rejected)?;
    Ok(apply_forced_id(id))
}

fn content_rejected(error: ContentError) -> StorageError {
    let rejected = match error {
        ContentError::Empty => Error::ZeroDimension,
        ContentError::NonFinite => Error::NonFinite,
        ContentError::Dimension { dimension } => Error::DimensionMismatch {
            left: dimension,
            right: dimension,
        },
    };
    StorageError::Rejected(rejected)
}

fn plan(collection: &Collection) -> Result<Plan, StorageError> {
    let mut ordinals = Vec::new();
    ordinals
        .try_reserve(collection.ids.len())
        .map_err(|_| StorageError::Rejected(Error::Capacity))?;
    let mut first_row = Vec::new();
    let mut ids = Vec::new();
    let mut seen = HashMap::new();
    seen.try_reserve(collection.ids.len())
        .map_err(|_| StorageError::Rejected(Error::Capacity))?;
    for (row, _) in collection.ids.iter().enumerate() {
        let start = row * collection.dimension;
        let payload = &collection.components[start..start + collection.dimension];
        let id = content_id_of(payload)?;
        if let Some(&ordinal) = seen.get(&id) {
            let kept = first_row[usize::try_from(ordinal)
                .map_err(|_| StorageError::Format(FormatError::Integer))?];
            let kept_payload = &collection.components
                [kept * collection.dimension..kept * collection.dimension + collection.dimension];
            if !same_bits(payload, kept_payload) {
                return Err(StorageError::Format(FormatError::Collision));
            }
            ordinals.push(ordinal);
            continue;
        }
        let ordinal = u32::try_from(first_row.len())
            .map_err(|_| StorageError::Format(FormatError::Overflow))?;
        seen.insert(id, ordinal);
        first_row.push(row);
        ids.push(id);
        ordinals.push(ordinal);
    }
    let dimension = u32::try_from(collection.dimension)
        .map_err(|_| StorageError::Format(FormatError::Overflow))?;
    let logical = u64::try_from(collection.ids.len())
        .map_err(|_| StorageError::Format(FormatError::Overflow))?;
    let objects =
        u32::try_from(first_row.len()).map_err(|_| StorageError::Format(FormatError::Overflow))?;
    packed_encoded_len(dimension, logical, objects)?;
    Ok(Plan {
        ordinals,
        first_row,
        ids,
    })
}

impl Collection {
    /// Write this collection in the packed layout.
    ///
    /// Version 1 bytes are unchanged. Identical bit patterns share one object.
    /// Positive zero and negative zero do not. The collection is not modified.
    /// A content-id match with different bits returns [`FormatError::Collision`]
    /// and writes nothing further; a caller that is saving discards the
    /// temporary file. Time is O(n × d). Extra memory is the ordinal list and
    /// one content id per unique payload, not a second copy of every row.
    pub fn encode_packed<W: Write>(&self, writer: &mut W) -> Result<(), StorageError> {
        let planned = plan(self)?;
        let dimension = u32::try_from(self.dimension)
            .map_err(|_| StorageError::Format(FormatError::Overflow))?;
        let logical = u64::try_from(self.ids.len())
            .map_err(|_| StorageError::Format(FormatError::Overflow))?;
        let objects = u32::try_from(planned.first_row.len())
            .map_err(|_| StorageError::Format(FormatError::Overflow))?;
        writer.write_all(MAGIC)?;
        writer.write_all(&VERSION.to_le_bytes())?;
        writer.write_all(&[storage::metric_tag(self.metric), 0])?;
        writer.write_all(&dimension.to_le_bytes())?;
        writer.write_all(&logical.to_le_bytes())?;
        writer.write_all(&objects.to_le_bytes())?;
        writer.write_all(&0u32.to_le_bytes())?;
        #[cfg(test)]
        storage::pause_after_header(writer)?;
        for (row, id) in planned.first_row.iter().zip(&planned.ids) {
            writer.write_all(id.as_bytes())?;
            let start = row * self.dimension;
            for component in &self.components[start..start + self.dimension] {
                writer.write_all(&component.to_le_bytes())?;
            }
        }
        for (id, ordinal) in self.ids.iter().zip(&planned.ordinals) {
            writer.write_all(&id.to_le_bytes())?;
            writer.write_all(&ordinal.to_le_bytes())?;
        }
        Ok(())
    }

    /// Read a packed file into a normal collection.
    ///
    /// Each logical record is inserted, so duplicate ids and collection rules
    /// use the same errors as version 1. Shared payloads become separate rows
    /// again. A stored content id is recomputed from the payload beside it.
    pub fn decode_packed<R: Read>(reader: &mut R) -> Result<Self, StorageError> {
        let mut header = [0u8; HEADER_LEN];
        reader.read_exact(&mut header)?;
        if &header[0..4] != MAGIC {
            return Err(StorageError::Format(FormatError::Magic));
        }
        let version = u16::from_le_bytes([header[4], header[5]]);
        if version != VERSION {
            return Err(StorageError::Format(FormatError::Version {
                found: version,
            }));
        }
        if header[7] != 0 {
            return Err(StorageError::Format(FormatError::Reserved));
        }
        let metric = storage::metric_from_tag(header[6])?;
        let dimension = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        let mut logical_bytes = [0u8; 8];
        logical_bytes.copy_from_slice(&header[12..20]);
        let logical = u64::from_le_bytes(logical_bytes);
        let objects = u32::from_le_bytes([header[20], header[21], header[22], header[23]]);
        let reserved = u32::from_le_bytes([header[24], header[25], header[26], header[27]]);
        if reserved != 0 {
            return Err(StorageError::Format(FormatError::Reserved));
        }
        packed_encoded_len(dimension, logical, objects)?;
        let dimension_usize =
            usize::try_from(dimension).map_err(|_| StorageError::Format(FormatError::Integer))?;
        let logical_usize =
            usize::try_from(logical).map_err(|_| StorageError::Format(FormatError::Integer))?;
        let object_count =
            usize::try_from(objects).map_err(|_| StorageError::Format(FormatError::Integer))?;
        let mut payloads = Vec::new();
        let component_count = object_count
            .checked_mul(dimension_usize)
            .ok_or(StorageError::Format(FormatError::Overflow))?;
        payloads
            .try_reserve(component_count)
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        let mut seen = HashMap::new();
        seen.try_reserve(object_count)
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        let mut referenced = vec![false; object_count];
        for _ in 0..object_count {
            let mut digest = [0u8; 32];
            reader.read_exact(&mut digest)?;
            let mut row = vec![0.0f32; dimension_usize];
            for slot in &mut row {
                let mut component = [0u8; 4];
                reader.read_exact(&mut component)?;
                *slot = f32::from_le_bytes(component);
            }
            let computed = ContentId::from_components(&row).map_err(content_rejected)?;
            if computed.as_bytes() != &digest {
                return Err(StorageError::Format(FormatError::Integrity));
            }
            if seen.insert(computed, ()).is_some() {
                return Err(StorageError::Format(FormatError::Collision));
            }
            payloads.extend_from_slice(&row);
        }
        let mut collection =
            Collection::new(dimension_usize, metric).map_err(StorageError::Rejected)?;
        for _ in 0..logical_usize {
            let mut id_bytes = [0u8; 8];
            reader.read_exact(&mut id_bytes)?;
            let id = u64::from_le_bytes(id_bytes);
            let mut ordinal_bytes = [0u8; 4];
            reader.read_exact(&mut ordinal_bytes)?;
            let ordinal = u32::from_le_bytes(ordinal_bytes);
            let index =
                usize::try_from(ordinal).map_err(|_| StorageError::Format(FormatError::Integer))?;
            if index >= object_count {
                return Err(StorageError::Format(FormatError::Reference));
            }
            referenced[index] = true;
            let start = index * dimension_usize;
            collection
                .insert(id, &payloads[start..start + dimension_usize])
                .map_err(StorageError::Rejected)?;
        }
        if referenced.iter().any(|used| !used) {
            return Err(StorageError::Format(FormatError::Unreferenced));
        }
        let mut extra = [0u8; 1];
        match reader.read(&mut extra)? {
            0 => Ok(collection),
            _ => Err(StorageError::Format(FormatError::Trailing)),
        }
    }

    /// Save this collection as one packed file, replacing any file at `path`.
    ///
    /// The whole collection is rewritten. An older version is not kept beside
    /// it, and a later version does not reuse these objects. Publication is
    /// the same temporary file, sync, and rename as [`Collection::save`].
    /// `sync_all` is not a power-loss proof.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::fs;
    /// use vectorforge::{Collection, Metric};
    ///
    /// let dir = std::env::temp_dir().join(format!("vectorforge-packed-{}", std::process::id()));
    /// fs::create_dir_all(&dir).expect("doc dir");
    /// let version1 = dir.join("collection.vf");
    /// let packed = dir.join("collection.vfpk");
    /// let mut collection = Collection::new(3, Metric::Dot).expect("collection");
    /// collection.insert(101, &[1.0, 2.0, 3.0]).expect("101");
    /// collection.insert(102, &[4.0, 5.0, 6.0]).expect("102");
    /// collection.insert(103, &[1.0, 2.0, 3.0]).expect("103");
    /// collection.save(&version1).expect("version 1");
    /// let loaded = Collection::load(&version1).expect("load version 1");
    /// loaded.save_packed(&packed).expect("packed");
    /// let again = Collection::load_packed(&packed).expect("load packed");
    /// assert_eq!(again.len(), 3);
    /// let hits = again.search(&[1.0, 1.0, 1.0], 3).expect("search");
    /// assert_eq!(hits[0].id, 102);
    /// assert_eq!(hits[1].id, 101);
    /// assert_eq!(hits[2].id, 103);
    /// let _ = fs::remove_dir_all(dir);
    /// ```
    pub fn save_packed<P: AsRef<std::path::Path>>(&self, path: P) -> Result<(), StorageError> {
        let destination = path.as_ref();
        let dimension = u32::try_from(self.dimension)
            .map_err(|_| StorageError::Format(FormatError::Overflow))?;
        let logical = u64::try_from(self.ids.len())
            .map_err(|_| StorageError::Format(FormatError::Overflow))?;
        let objects = u32::try_from(self.ids.len())
            .map_err(|_| StorageError::Format(FormatError::Overflow))?;
        packed_encoded_len(dimension, logical, objects)?;
        publish_new_file(destination, |writer| self.encode_packed(writer))
    }

    /// Read a file written by [`Collection::save_packed`].
    pub fn load_packed<P: AsRef<std::path::Path>>(path: P) -> Result<Self, StorageError> {
        let mut reader = open_collection_reader(path.as_ref(), HEADER_LEN as u64)?;
        Self::decode_packed(&mut reader)
    }
}

#[cfg(test)]
std::thread_local! {
    static FORCED_AFTER: std::cell::Cell<Option<(usize, ContentId)>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn apply_forced_id(id: ContentId) -> ContentId {
    FORCED_AFTER.with(|slot| {
        let Some((skip, forced)) = slot.get() else {
            return id;
        };
        if skip == 0 {
            slot.set(None);
            forced
        } else {
            slot.set(Some((skip - 1, forced)));
            id
        }
    })
}

#[cfg(not(test))]
fn apply_forced_id(id: ContentId) -> ContentId {
    id
}

#[cfg(test)]
pub(crate) fn force_content_id_after(skip: usize, id: ContentId) {
    FORCED_AFTER.with(|slot| slot.set(Some((skip, id))));
}

#[cfg(test)]
pub(crate) fn clear_forced_content_id() {
    FORCED_AFTER.with(|slot| slot.set(None));
}

#[cfg(test)]
mod tests {
    use super::{HEADER_LEN, packed_encoded_len};
    use crate::storage::{FormatError, MAX_DIMENSION, MAX_PAYLOAD_BYTES, StorageError};
    use crate::{Collection, ContentId, Hit, Metric};

    fn sample() -> Collection {
        let mut collection = Collection::new(3, Metric::Dot).expect("dimension");
        collection.insert(101, &[1.0, 2.0, 3.0]).expect("101");
        collection.insert(102, &[4.0, 5.0, 6.0]).expect("102");
        collection.insert(103, &[1.0, 2.0, 3.0]).expect("103");
        collection
    }

    fn encode(collection: &Collection) -> Vec<u8> {
        let mut bytes = Vec::new();
        collection.encode_packed(&mut bytes).expect("encode");
        bytes
    }

    fn object_count(bytes: &[u8]) -> u32 {
        u32::from_le_bytes(bytes[20..24].try_into().expect("count"))
    }

    #[test]
    fn mixed_duplicates_store_two_objects_and_three_records() {
        let collection = sample();
        let bytes = encode(&collection);
        assert_eq!(bytes.len(), 28 + 2 * (32 + 12) + 3 * 12);
        assert_eq!(object_count(&bytes), 2);
        assert_eq!(&bytes[0..4], b"VFPK");
        let loaded = Collection::decode_packed(&mut bytes.as_slice()).expect("decode");
        assert_eq!(loaded.ids, vec![101, 102, 103]);
        assert_eq!(loaded.len(), 3);
        assert_eq!(
            loaded.search(&[1.0, 1.0, 1.0], 3).expect("search"),
            vec![
                Hit {
                    id: 102,
                    score: 15.0
                },
                Hit {
                    id: 101,
                    score: 6.0
                },
                Hit {
                    id: 103,
                    score: 6.0
                },
            ]
        );
        let again = encode(&collection);
        assert_eq!(bytes, again);
    }

    #[test]
    fn empty_one_and_all_identical_payloads_round_trip() {
        let empty = Collection::new(1, Metric::Dot).expect("dimension");
        let empty_bytes = encode(&empty);
        assert_eq!(empty_bytes.len(), HEADER_LEN);
        assert!(
            Collection::decode_packed(&mut empty_bytes.as_slice())
                .expect("empty")
                .is_empty()
        );

        let mut one = Collection::new(1, Metric::Dot).expect("dimension");
        one.insert(7, &[-2.0]).expect("insert");
        let one_bytes = encode(&one);
        assert_eq!(one_bytes.len(), 28 + (32 + 4) + 12);
        assert_eq!(object_count(&one_bytes), 1);
        let loaded = Collection::decode_packed(&mut one_bytes.as_slice()).expect("one");
        assert_eq!(loaded.components[0].to_bits(), (-2.0f32).to_bits());

        let mut same = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        same.insert(1, &[4.0]).expect("1");
        same.insert(2, &[4.0]).expect("2");
        same.insert(3, &[4.0]).expect("3");
        let same_bytes = encode(&same);
        assert_eq!(object_count(&same_bytes), 1);
        assert_eq!(same_bytes.len(), 28 + (32 + 4) + 3 * 12);
        let loaded = Collection::decode_packed(&mut same_bytes.as_slice()).expect("same");
        assert_eq!(loaded.ids, vec![1, 2, 3]);
        assert_eq!(
            loaded.search(&[0.0], 3).expect("search"),
            vec![
                Hit { id: 1, score: 16.0 },
                Hit { id: 2, score: 16.0 },
                Hit { id: 3, score: 16.0 },
            ]
        );
    }

    #[test]
    fn signed_zero_and_nearby_values_stay_distinct_objects() {
        let mut collection = Collection::new(1, Metric::Dot).expect("dimension");
        collection.insert(1, &[0.0]).expect("positive");
        collection.insert(2, &[-0.0]).expect("negative");
        collection.insert(3, &[f32::from_bits(1)]).expect("tiny");
        collection.insert(4, &[f32::MAX]).expect("max");
        collection.insert(5, &[1.0]).expect("one");
        collection
            .insert(6, &[f32::from_bits(1.0f32.to_bits() + 1)])
            .expect("near");
        let bytes = encode(&collection);
        assert_eq!(object_count(&bytes), 6);
        let loaded = Collection::decode_packed(&mut bytes.as_slice()).expect("decode");
        assert_eq!(loaded.components[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(loaded.components[1].to_bits(), (-0.0f32).to_bits());
        assert_ne!(
            loaded.components[0].to_bits(),
            loaded.components[1].to_bits()
        );
        assert_eq!(loaded.components[2].to_bits(), 1);
        assert_eq!(loaded.components[3].to_bits(), f32::MAX.to_bits());
        assert_ne!(
            loaded.components[4].to_bits(),
            loaded.components[5].to_bits()
        );
    }

    #[test]
    fn every_metric_keeps_rank_after_a_packed_round_trip() {
        for metric in [Metric::Dot, Metric::Cosine, Metric::SquaredEuclidean] {
            let mut collection = Collection::new(2, metric).expect("dimension");
            collection.insert(10, &[1.0, 0.0]).expect("10");
            collection.insert(30, &[0.0, 1.0]).expect("30");
            collection.insert(20, &[1.0, 0.0]).expect("20");
            let before = collection.search(&[1.0, 0.0], 3).expect("before");
            let loaded =
                Collection::decode_packed(&mut encode(&collection).as_slice()).expect("decode");
            assert_eq!(loaded.metric(), metric);
            assert_eq!(loaded.len(), 3);
            assert_eq!(loaded.search(&[1.0, 0.0], 3).expect("after"), before);
            assert_eq!(before[0].id, 10);
            assert_eq!(before[1].id, 20);
        }
    }

    #[test]
    fn a_forced_identifier_collision_writes_nothing_and_keeps_the_old_file() {
        let mut collection = Collection::new(1, Metric::Dot).expect("dimension");
        collection.insert(1, &[1.0]).expect("1");
        collection.insert(2, &[2.0]).expect("2");
        let first = ContentId::from_components(&[1.0]).expect("id");
        super::force_content_id_after(1, first);
        let mut sink = Vec::new();
        let error = collection.encode_packed(&mut sink).expect_err("collision");
        super::clear_forced_content_id();
        assert!(matches!(
            error,
            StorageError::Format(FormatError::Collision)
        ));
        assert!(sink.is_empty());

        let dir = scratch_dir("collision");
        let path = dir.join("collection.vf");
        let mut old = Collection::new(1, Metric::Dot).expect("dimension");
        old.insert(9, &[9.0]).expect("old");
        old.save(&path).expect("old");
        let previous = std::fs::read(&path).expect("previous");
        super::force_content_id_after(1, first);
        let error = collection.save_packed(&path).expect_err("save");
        super::clear_forced_content_id();
        assert!(matches!(
            error,
            StorageError::Format(FormatError::Collision)
        ));
        assert_eq!(std::fs::read(&path).expect("kept"), previous);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn tampered_payloads_bad_references_and_duplicates_are_rejected() {
        let bytes = encode(&sample());
        let mut flipped = bytes.clone();
        let payload = HEADER_LEN + 32;
        flipped[payload] ^= 0x01;
        assert!(matches!(
            Collection::decode_packed(&mut flipped.as_slice()),
            Err(StorageError::Format(FormatError::Integrity))
        ));
        let mut wrong_id = bytes.clone();
        wrong_id[HEADER_LEN] ^= 0x01;
        assert!(matches!(
            Collection::decode_packed(&mut wrong_id.as_slice()),
            Err(StorageError::Format(FormatError::Integrity))
        ));

        let mut magic = bytes.clone();
        magic[0] = b'X';
        assert!(matches!(
            Collection::decode_packed(&mut magic.as_slice()),
            Err(StorageError::Format(FormatError::Magic))
        ));
        let mut version = bytes.clone();
        version[4] = 2;
        assert!(matches!(
            Collection::decode_packed(&mut version.as_slice()),
            Err(StorageError::Format(FormatError::Version { found: 2 }))
        ));
        let mut metric = bytes.clone();
        metric[6] = 0;
        assert!(matches!(
            Collection::decode_packed(&mut metric.as_slice()),
            Err(StorageError::Format(FormatError::Metric { found: 0 }))
        ));
        let mut reserved = bytes.clone();
        reserved[7] = 1;
        assert!(matches!(
            Collection::decode_packed(&mut reserved.as_slice()),
            Err(StorageError::Format(FormatError::Reserved))
        ));
        let mut reserved_tail = bytes.clone();
        reserved_tail[24] = 1;
        assert!(matches!(
            Collection::decode_packed(&mut reserved_tail.as_slice()),
            Err(StorageError::Format(FormatError::Reserved))
        ));
        let mut dimension = bytes.clone();
        dimension[8] = 0;
        assert!(matches!(
            Collection::decode_packed(&mut dimension.as_slice()),
            Err(StorageError::Format(FormatError::Dimension))
        ));

        let mut truncated = bytes.clone();
        truncated.pop();
        assert!(matches!(
            Collection::decode_packed(&mut truncated.as_slice()),
            Err(StorageError::Format(FormatError::Truncated))
        ));
        let mut trailing = bytes.clone();
        trailing.push(1);
        assert!(matches!(
            Collection::decode_packed(&mut trailing.as_slice()),
            Err(StorageError::Format(FormatError::Trailing))
        ));

        let mut ordinal = bytes.clone();
        let ordinal_at = bytes.len() - 4;
        ordinal[ordinal_at] = 9;
        assert!(matches!(
            Collection::decode_packed(&mut ordinal.as_slice()),
            Err(StorageError::Format(FormatError::Reference))
        ));

        let mut duplicate_id = bytes.clone();
        let second_record = HEADER_LEN + 2 * (32 + 12) + 12;
        duplicate_id[second_record..second_record + 8].copy_from_slice(&101u64.to_le_bytes());
        assert!(matches!(
            Collection::decode_packed(&mut duplicate_id.as_slice()),
            Err(StorageError::Rejected(crate::Error::DuplicateId))
        ));
    }

    #[test]
    fn duplicate_content_ids_and_unreferenced_objects_are_rejected() {
        let mut collection = Collection::new(1, Metric::Dot).expect("dimension");
        collection.insert(1, &[1.0]).expect("insert");
        let encoded = encode(&collection);
        let object = encoded[HEADER_LEN..HEADER_LEN + 36].to_vec();
        let mut bytes = encoded[..HEADER_LEN].to_vec();
        bytes.extend_from_slice(&object);
        bytes.extend_from_slice(&object);
        bytes[12..20].copy_from_slice(&2u64.to_le_bytes());
        bytes[20..24].copy_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            Collection::decode_packed(&mut bytes.as_slice()),
            Err(StorageError::Format(FormatError::Collision))
        ));

        let encoded = encode(&collection);
        let extra = encoded[HEADER_LEN..HEADER_LEN + 36].to_vec();
        let mut other = extra.clone();
        other[32] = 0x00;
        other[33] = 0x00;
        other[34] = 0x00;
        other[35] = 0x40;
        let id = ContentId::from_components(&[2.0]).expect("id");
        other[..32].copy_from_slice(id.as_bytes());
        let mut unreferenced = encoded[..HEADER_LEN].to_vec();
        unreferenced.extend_from_slice(&extra);
        unreferenced.extend_from_slice(&other);
        unreferenced[12..20].copy_from_slice(&2u64.to_le_bytes());
        unreferenced[20..24].copy_from_slice(&2u32.to_le_bytes());
        unreferenced.extend_from_slice(&1u64.to_le_bytes());
        unreferenced.extend_from_slice(&0u32.to_le_bytes());
        unreferenced.extend_from_slice(&2u64.to_le_bytes());
        unreferenced.extend_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            Collection::decode_packed(&mut unreferenced.as_slice()),
            Err(StorageError::Format(FormatError::Unreferenced))
        ));
    }

    #[test]
    fn declared_sizes_are_refused_before_a_huge_allocation() {
        assert!(matches!(
            packed_encoded_len(0, 0, 0),
            Err(StorageError::Format(FormatError::Dimension))
        ));
        assert!(matches!(
            packed_encoded_len(MAX_DIMENSION + 1, 0, 0),
            Err(StorageError::Format(FormatError::Limit))
        ));
        assert!(matches!(
            packed_encoded_len(65_536, u64::MAX, 1),
            Err(StorageError::Format(FormatError::Overflow))
        ));
        let too_many = MAX_PAYLOAD_BYTES / 4 + 1;
        assert!(matches!(
            packed_encoded_len(1, too_many, 1),
            Err(StorageError::Format(FormatError::Limit))
        ));
        let mut header = [0u8; HEADER_LEN];
        header[0..4].copy_from_slice(b"VFPK");
        header[4] = 1;
        header[6] = 1;
        header[8] = 1;
        header[12..20].copy_from_slice(&too_many.to_le_bytes());
        header[20] = 1;
        assert!(matches!(
            Collection::decode_packed(&mut header.as_slice()),
            Err(StorageError::Format(FormatError::Limit))
        ));
        assert!(matches!(
            packed_encoded_len(1, 1, 2),
            Err(StorageError::Format(FormatError::Unreferenced))
        ));
        assert!(matches!(
            packed_encoded_len(1, 3, 0),
            Err(StorageError::Format(FormatError::Reference))
        ));
    }

    #[test]
    fn version1_and_packed_files_do_not_open_as_each_other() {
        let collection = sample();
        let mut version1 = Vec::new();
        collection.encode(&mut version1).expect("v1");
        assert!(Collection::decode_packed(&mut version1.as_slice()).is_err());
        let packed = encode(&collection);
        assert!(matches!(
            Collection::decode(&mut packed.as_slice()),
            Err(StorageError::Format(FormatError::Magic))
        ));
        assert!(packed.len() > version1.len());

        let dir = scratch_dir("migrate");
        let version1_path = dir.join("collection.vf");
        let packed_path = dir.join("collection.vfpk");
        collection.save(&version1_path).expect("save v1");
        let loaded = Collection::load(&version1_path).expect("load v1");
        loaded.save_packed(&packed_path).expect("save packed");
        assert!(Collection::load(&packed_path).is_err());
        assert!(Collection::load_packed(&version1_path).is_err());
        let again = Collection::load_packed(&packed_path).expect("packed");
        assert_eq!(again.ids, vec![101, 102, 103]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn non_adjacent_duplicates_keep_first_seen_object_order() {
        let mut collection = Collection::new(1, Metric::Dot).expect("dimension");
        collection.insert(1, &[1.0]).expect("1");
        collection.insert(2, &[2.0]).expect("2");
        collection.insert(3, &[1.0]).expect("3");
        let bytes = encode(&collection);
        assert_eq!(object_count(&bytes), 2);
        let loaded = Collection::decode_packed(&mut bytes.as_slice()).expect("decode");
        assert_eq!(loaded.components[0].to_bits(), 1.0f32.to_bits());
        assert_eq!(loaded.components[2].to_bits(), 1.0f32.to_bits());
        assert_eq!(loaded.ids, vec![1, 2, 3]);
    }

    fn scratch_dir(label: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::var_os("VECTORFORGE_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = root.join(format!(
            "vectorforge-packed-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }
}
