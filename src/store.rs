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

//! Immutable segments of content-addressed vector payloads.
//!
//! A store is one directory with a fixed dimension. Each published segment is
//! a new file. An existing segment is never rewritten. The layout is
//! `docs/specs/object-segment-v1.md`. This is not a collection manifest and
//! not a named version.
//!
//! Opening reads each segment header and hashes each payload once, then drops
//! the payload. The index keeps the content id and a segment ordinal. `get`
//! reads that whole segment again and checks every object plus the trailer.
//! `get_direct` reads the header and one object record. It checks that object
//! only, so damage elsewhere in the segment can go unnoticed.
//! `read_direct_payloads` applies that same per-object check to many ids and
//! opens each needed segment once. A batch hashes every supplied vector.
//! Existing objects are checked by reading each needed segment once. Reuse
//! does not skip the hash of the supplied vector.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::Error;
use crate::content::{ContentError, ContentId};
use crate::storage::{self, FormatError, MAX_DIMENSION, MAX_PAYLOAD_BYTES, StorageError};

const CONFIG_MAGIC: &[u8; 4] = b"VFST";
const SEGMENT_MAGIC: &[u8; 4] = b"VFSG";
const FORMAT_VERSION: u16 = 1;
const IDENTITY_VERSION: u16 = 1;
const CONFIG_LEN: usize = 16;
const SEGMENT_HEADER: usize = 20;
const DIGEST_LEN: usize = 32;
/// Policy cap on indexed objects. It is not a format field and not process memory.
pub const MAX_STORE_OBJECTS: u64 = 1_048_576;

#[derive(Clone, Copy)]
struct Location {
    segment: u32,
    ordinal: u32,
}

/// Physical location of one content-addressed object in an immutable segment.
///
/// This read-only handle is intended for experimental cache adapters. It is
/// valid only for the `ObjectStore` that produced it.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentLocation {
    segment: u32,
    ordinal: u32,
}

impl SegmentLocation {
    pub fn segment_number(self) -> u32 {
        self.segment
    }

    pub fn ordinal(self) -> u32 {
        self.ordinal
    }
}

/// An owned immutable segment that passed the complete segment and object
/// integrity checks at load time.
///
/// Callers may retain this value as a verified snapshot. It does not monitor
/// the backing file for later external edits; loading the segment again is
/// required to observe later on-disk corruption.
#[doc(hidden)]
pub struct VerifiedSegment {
    number: u32,
    dimension: usize,
    bytes: Vec<u8>,
    content_ids: Vec<ContentId>,
}

impl VerifiedSegment {
    pub fn number(&self) -> u32 {
        self.number
    }

    pub fn retained_bytes(&self) -> usize {
        self.bytes.capacity()
    }

    pub fn file_bytes(&self) -> usize {
        self.bytes.len()
    }

    pub(crate) fn content_ids(&self) -> &[ContentId] {
        &self.content_ids
    }

    /// Copy one previously validated payload from this segment.
    pub fn payload(
        &self,
        location: SegmentLocation,
        id: &ContentId,
    ) -> Result<Vec<f32>, StorageError> {
        if location.segment != self.number {
            return Err(StorageError::Format(FormatError::Reference));
        }
        let stride = object_stride(self.dimension)?;
        let offset = object_offset(u64::from(location.ordinal), stride as u64)?;
        let start =
            usize::try_from(offset).map_err(|_| StorageError::Format(FormatError::Integer))?;
        let end = start
            .checked_add(stride)
            .ok_or(StorageError::Format(FormatError::Overflow))?;
        let Some(record) = self.bytes.get(start..end) else {
            return Err(StorageError::Format(FormatError::Reference));
        };
        if record[..DIGEST_LEN] != id.as_bytes()[..] {
            return Err(StorageError::Format(FormatError::Integrity));
        }
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(self.dimension)
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        for component in record[DIGEST_LEN..].as_chunks::<4>().0 {
            payload.push(f32::from_le_bytes(*component));
        }
        Ok(payload)
    }
}

/// What one batch did. `segment` is set only when a new file was published.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PutBatch {
    /// A new segment file was linked into the directory.
    pub created_segment: bool,
    /// Payloads that were not already in the store.
    pub new_objects: u32,
    /// Sequence number of the new segment, starting at 1.
    pub segment: Option<u32>,
}

/// A directory of immutable segments for one dimension.
pub struct ObjectStore {
    root: PathBuf,
    dimension: usize,
    next_segment: u32,
    index: HashMap<ContentId, Location>,
}

impl ObjectStore {
    /// Open `directory`, or create it with `dimension` when it has no config.
    ///
    /// The directory's parent must already exist. A second open must pass the
    /// same dimension. Segment files are `s00000001.vfsg` onward with no gaps.
    /// One writer is assumed. Opening does not delete an orphan temporary file.
    pub fn open(directory: impl AsRef<Path>, dimension: usize) -> Result<Self, StorageError> {
        let dimension_u32 =
            u32::try_from(dimension).map_err(|_| StorageError::Format(FormatError::Dimension))?;
        if dimension_u32 == 0 || dimension_u32 > MAX_DIMENSION {
            return Err(StorageError::Format(FormatError::Limit));
        }
        let root = directory.as_ref();
        match fs::metadata(root) {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => {
                return Err(StorageError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "object store path is not a directory",
                )));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(root)?;
            }
            Err(error) => return Err(StorageError::Io(error)),
        }
        let config = root.join("store.vfst");
        if !config.exists() {
            if !segment_names(root)?.is_empty() {
                return Err(StorageError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "store.vfst is missing",
                )));
            }
            write_config(&config, dimension_u32)?;
        }
        let found = read_config(&config)?;
        if found != dimension_u32 {
            return Err(StorageError::Format(FormatError::Dimension));
        }
        let mut store = Self {
            root: root.to_path_buf(),
            dimension,
            next_segment: 1,
            index: HashMap::new(),
        };
        store.rebuild()?;
        Ok(store)
    }

    /// The dimension fixed when the directory was created.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Objects currently indexed. This is not a count of logical records.
    pub fn object_count(&self) -> usize {
        self.index.len()
    }

    /// Published segments. Numbers are `1..segment_count`.
    pub fn segment_count(&self) -> u32 {
        self.next_segment.saturating_sub(1)
    }

    /// Index lookup. This does not reread the payload or its segment digest.
    pub fn contains(&self, id: &ContentId) -> bool {
        self.index.contains_key(id)
    }

    /// Return the immutable segment and ordinal for an indexed content id.
    /// The returned location must only be used with this store.
    #[doc(hidden)]
    pub fn segment_location(&self, id: &ContentId) -> Option<SegmentLocation> {
        self.index.get(id).map(|location| SegmentLocation {
            segment: location.segment,
            ordinal: location.ordinal,
        })
    }

    /// Read one complete segment and validate its trailer and every payload.
    ///
    /// The returned bytes are a verified in-memory snapshot. If another
    /// process modifies the file after this call, this value will continue to
    /// serve the bytes verified here; call this method again to detect damage
    /// in the current file.
    #[doc(hidden)]
    pub fn read_verified_segment(&self, number: u32) -> Result<VerifiedSegment, StorageError> {
        if number == 0 || number >= self.next_segment {
            return Err(StorageError::Format(FormatError::Reference));
        }
        let file = File::open(self.segment_path(number))?;
        let declared = file.metadata()?.len();
        let maximum = MAX_PAYLOAD_BYTES
            .checked_add(SEGMENT_HEADER as u64)
            .and_then(|size| size.checked_add(DIGEST_LEN as u64))
            .ok_or(StorageError::Format(FormatError::Overflow))?;
        if declared > maximum {
            return Err(StorageError::Format(FormatError::Limit));
        }
        let capacity =
            usize::try_from(declared).map_err(|_| StorageError::Format(FormatError::Integer))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(capacity)
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        file.take(maximum + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > maximum {
            return Err(StorageError::Format(FormatError::Limit));
        }
        note_whole_read(bytes.len() as u64);
        let content_ids = parse_segment(&bytes, self.dimension)?;
        Ok(VerifiedSegment {
            number,
            dimension: self.dimension,
            bytes,
            content_ids,
        })
    }

    /// Read these payloads in request order.
    ///
    /// Each segment that holds a requested id is read and checked once.
    /// Payloads are not kept after this call returns. A missing id is
    /// [`std::io::ErrorKind::NotFound`] and does not skip a damaged segment
    /// that was going to be read for another id: every id is looked up in the
    /// index first, then the files are read.
    pub fn read_payloads(&self, ids: &[ContentId]) -> Result<Vec<Vec<f32>>, StorageError> {
        let mut grouped: BTreeMap<u32, Vec<(u32, usize)>> = BTreeMap::new();
        for (index, id) in ids.iter().enumerate() {
            let Some(location) = self.index.get(id).copied() else {
                return Err(StorageError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "object is not in the store",
                )));
            };
            grouped
                .entry(location.segment)
                .or_default()
                .push((location.ordinal, index));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(ids.len())
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        out.resize_with(ids.len(), Vec::new);
        for (segment, items) in grouped {
            let bytes = fs::read(self.segment_path(segment))?;
            note_whole_read(bytes.len() as u64);
            let verified = parse_segment(&bytes, self.dimension)?;
            for (ordinal, index) in items {
                let slot = usize::try_from(ordinal)
                    .map_err(|_| StorageError::Format(FormatError::Integer))?;
                let Some(found) = verified.get(slot) else {
                    return Err(StorageError::Format(FormatError::Reference));
                };
                if found != &ids[index] {
                    return Err(StorageError::Format(FormatError::Integrity));
                }
                out[index] = copy_payload(&bytes, self.dimension, slot)?;
            }
        }
        Ok(out)
    }

    /// Read one payload and verify the whole segment that holds it.
    ///
    /// The file is read from start to end. The trailer and every object hash
    /// are checked. This is the full-segment contract. It is not [`Self::get_direct`].
    pub fn get(&self, id: &ContentId) -> Result<Vec<f32>, StorageError> {
        let Some(location) = self.index.get(id).copied() else {
            return Err(StorageError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "object is not in the store",
            )));
        };
        let bytes = fs::read(self.segment_path(location.segment))?;
        note_whole_read(bytes.len() as u64);
        let payload = read_object(&bytes, self.dimension, location.ordinal, id)?;
        Ok(payload)
    }

    /// Read one object at its indexed offset.
    ///
    /// The offset is `20 + ordinal × (32 + 4 × dimension)`, with ordinal zero
    /// for the first object. The read is the 20-byte header plus that one
    /// record. The stored content id and a recomputed SHA-256 of the payload
    /// must both equal `id`. The header's magic, versions, dimension, reserved
    /// field, object count, and file length are checked, and the ordinal must
    /// fall inside that count.
    ///
    /// This does not read other payloads and does not check the segment
    /// trailer. A corrupted neighbour, or a trailer that does not match, can
    /// still return this object. [`Self::get`] is the whole-segment check.
    /// A wrong index slot returns [`FormatError::Integrity`] rather than the
    /// payload that happens to sit there. One writer and a trusted directory
    /// are assumed. The content id is not a physical location.
    pub fn get_direct(&self, id: &ContentId) -> Result<Vec<f32>, StorageError> {
        let Some(location) = self.index.get(id).copied() else {
            return Err(StorageError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "object is not in the store",
            )));
        };
        let mut file = File::open(self.segment_path(location.segment))?;
        let mut header = [0u8; SEGMENT_HEADER];
        file.read_exact(&mut header)?;
        let count = preface(&header, self.dimension)?;
        let stride = object_stride(self.dimension)?;
        let expected = segment_file_len(count, self.dimension)?;
        let actual = file.metadata()?.len();
        if actual < expected {
            return Err(StorageError::Format(FormatError::Truncated));
        }
        if actual > expected {
            return Err(StorageError::Format(FormatError::Trailing));
        }
        if location.ordinal >= count {
            return Err(StorageError::Format(FormatError::Reference));
        }
        let offset = object_offset(u64::from(location.ordinal), stride as u64)?;
        let record_end = offset
            .checked_add(stride as u64)
            .ok_or(StorageError::Format(FormatError::Overflow))?;
        if record_end > expected - DIGEST_LEN as u64 {
            return Err(StorageError::Format(FormatError::Reference));
        }
        file.seek(SeekFrom::Start(offset))?;
        let mut record = vec![0u8; stride];
        file.read_exact(&mut record)?;
        note_direct_read((SEGMENT_HEADER + stride) as u64);
        payload_from_direct_record(&record, self.dimension, id)
    }

    /// Read these payloads with the [`Self::get_direct`] integrity contract.
    ///
    /// Each needed segment is opened once. The header, file length, stored
    /// content id, and recomputed payload hash are checked for every requested
    /// object. Other objects and the segment trailer are not checked. Payloads
    /// are returned in request order. A missing id is
    /// [`std::io::ErrorKind::NotFound`].
    pub fn read_direct_payloads(&self, ids: &[ContentId]) -> Result<Vec<Vec<f32>>, StorageError> {
        let mut grouped: BTreeMap<u32, Vec<(u32, usize)>> = BTreeMap::new();
        for (index, id) in ids.iter().enumerate() {
            let Some(location) = self.index.get(id).copied() else {
                return Err(StorageError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "object is not in the store",
                )));
            };
            grouped
                .entry(location.segment)
                .or_default()
                .push((location.ordinal, index));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(ids.len())
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        out.resize_with(ids.len(), Vec::new);
        let stride = object_stride(self.dimension)?;
        for (segment, items) in grouped {
            let mut file = File::open(self.segment_path(segment))?;
            let mut header = [0u8; SEGMENT_HEADER];
            file.read_exact(&mut header)?;
            let count = preface(&header, self.dimension)?;
            let expected = segment_file_len(count, self.dimension)?;
            let actual = file.metadata()?.len();
            if actual < expected {
                return Err(StorageError::Format(FormatError::Truncated));
            }
            if actual > expected {
                return Err(StorageError::Format(FormatError::Trailing));
            }
            note_direct_read(SEGMENT_HEADER as u64);
            for (ordinal, index) in items {
                if ordinal >= count {
                    return Err(StorageError::Format(FormatError::Reference));
                }
                let offset = object_offset(u64::from(ordinal), stride as u64)?;
                let record_end = offset
                    .checked_add(stride as u64)
                    .ok_or(StorageError::Format(FormatError::Overflow))?;
                if record_end > expected - DIGEST_LEN as u64 {
                    return Err(StorageError::Format(FormatError::Reference));
                }
                file.seek(SeekFrom::Start(offset))?;
                let mut record = vec![0u8; stride];
                file.read_exact(&mut record)?;
                note_direct_read(stride as u64);
                out[index] = payload_from_direct_record(&record, self.dimension, &ids[index])?;
            }
        }
        Ok(out)
    }

    /// Store any payload whose bits are not already present.
    ///
    /// Every slice is hashed. Identifiers already in the index are grouped by
    /// segment. Each of those segments is read and fully verified once, and
    /// the supplied bits are compared with the stored object. A digest match
    /// with different bits returns [`FormatError::Collision`] and writes
    /// nothing. A batch of only known payloads does not create a segment.
    /// New payloads go into one new segment, in first-seen order.
    pub fn put_batch(&mut self, vectors: &[&[f32]]) -> Result<PutBatch, StorageError> {
        let mut unique: Vec<(&[f32], ContentId)> = Vec::new();
        unique
            .try_reserve(vectors.len())
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        let mut first = HashMap::<ContentId, usize>::new();
        first
            .try_reserve(vectors.len())
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        for vector in vectors {
            if vector.len() != self.dimension {
                return Err(StorageError::Rejected(Error::DimensionMismatch {
                    left: vector.len(),
                    right: self.dimension,
                }));
            }
            let id = content_id(vector)?;
            if let Some(&previous) = first.get(&id) {
                if !bits_eq(unique[previous].0, vector) {
                    return Err(StorageError::Format(FormatError::Collision));
                }
                continue;
            }
            first.insert(id, unique.len());
            unique.push((*vector, id));
        }
        let mut fresh: Vec<&[f32]> = Vec::new();
        fresh
            .try_reserve(unique.len())
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        let mut grouped: BTreeMap<u32, Vec<(u32, usize)>> = BTreeMap::new();
        for (index, (_, id)) in unique.iter().enumerate() {
            if let Some(location) = self.index.get(id).copied() {
                grouped
                    .entry(location.segment)
                    .or_default()
                    .push((location.ordinal, index));
            } else {
                fresh.push(unique[index].0);
            }
        }
        for (segment, items) in &grouped {
            self.verify_existing(*segment, items, &unique)?;
        }
        if fresh.is_empty() {
            return Ok(PutBatch {
                created_segment: false,
                new_objects: 0,
                segment: None,
            });
        }
        let count =
            u32::try_from(fresh.len()).map_err(|_| StorageError::Format(FormatError::Overflow))?;
        let next_total = (self.index.len() as u64)
            .checked_add(u64::from(count))
            .ok_or(StorageError::Format(FormatError::Overflow))?;
        if next_total > MAX_STORE_OBJECTS {
            return Err(StorageError::Format(FormatError::Limit));
        }
        segment_table_bytes(u64::from(count), self.dimension as u64)?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(fresh.len())
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        for vector in &fresh {
            ids.push(
                ContentId::from_components(vector)
                    .map_err(|_| StorageError::Format(FormatError::Integrity))?,
            );
        }
        self.index
            .try_reserve(ids.len())
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        let sequence = self.next_segment;
        let path = self.segment_path(sequence);
        let dimension = self.dimension;
        let published = storage::publish_immutable_file(&path, |writer| {
            write_segment(writer, dimension, &fresh)
        });
        match &published {
            Ok(()) | Err(StorageError::PublishedUnconfirmed { .. }) => {
                let mut ordinal = 0u32;
                for id in ids {
                    self.index.insert(
                        id,
                        Location {
                            segment: sequence,
                            ordinal,
                        },
                    );
                    ordinal = ordinal.saturating_add(1);
                }
                self.next_segment = sequence.saturating_add(1);
            }
            Err(_) => {}
        }
        published?;
        Ok(PutBatch {
            created_segment: true,
            new_objects: count,
            segment: Some(sequence),
        })
    }

    /// Read one existing segment once, check its trailer and every object, then
    /// compare the supplied payloads with the objects this batch named.
    fn verify_existing(
        &self,
        segment: u32,
        items: &[(u32, usize)],
        unique: &[(&[f32], ContentId)],
    ) -> Result<(), StorageError> {
        let bytes = fs::read(self.segment_path(segment))?;
        note_whole_read(bytes.len() as u64);
        let ids = parse_segment(&bytes, self.dimension)?;
        for &(ordinal, index) in items {
            let slot =
                usize::try_from(ordinal).map_err(|_| StorageError::Format(FormatError::Integer))?;
            let Some(found) = ids.get(slot) else {
                return Err(StorageError::Format(FormatError::Reference));
            };
            if found != &unique[index].1 {
                return Err(StorageError::Format(FormatError::Integrity));
            }
            let stored = copy_payload(&bytes, self.dimension, slot)?;
            if !bits_eq(&stored, unique[index].0) {
                return Err(StorageError::Format(FormatError::Collision));
            }
        }
        Ok(())
    }

    fn rebuild(&mut self) -> Result<(), StorageError> {
        let names = segment_names(&self.root)?;
        let mut expected = 1u32;
        for (sequence, path) in names {
            if sequence != expected {
                return Err(StorageError::Format(FormatError::Sequence));
            }
            index_segment(&path, sequence, self.dimension, &mut self.index)?;
            expected = expected.saturating_add(1);
        }
        self.next_segment = expected;
        Ok(())
    }

    fn segment_path(&self, sequence: u32) -> PathBuf {
        self.root.join(format!("s{sequence:08}.vfsg"))
    }
}

fn content_id(vector: &[f32]) -> Result<ContentId, StorageError> {
    match ContentId::from_components(vector) {
        Ok(id) => Ok(apply_forced_id(id)),
        Err(ContentError::NonFinite) => Err(StorageError::Rejected(Error::NonFinite)),
        Err(ContentError::Empty) | Err(ContentError::Dimension { .. }) => {
            Err(StorageError::Format(FormatError::Dimension))
        }
    }
}

fn bits_eq(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

fn write_config(path: &Path, dimension: u32) -> Result<(), StorageError> {
    storage::publish_immutable_file(path, |writer| {
        writer.write_all(CONFIG_MAGIC)?;
        writer.write_all(&FORMAT_VERSION.to_le_bytes())?;
        writer.write_all(&0u16.to_le_bytes())?;
        writer.write_all(&dimension.to_le_bytes())?;
        writer.write_all(&0u32.to_le_bytes())?;
        Ok(())
    })
}

fn read_config(path: &Path) -> Result<u32, StorageError> {
    let bytes = fs::read(path)?;
    if bytes.len() != CONFIG_LEN {
        return Err(if bytes.len() < CONFIG_LEN {
            StorageError::Format(FormatError::Truncated)
        } else {
            StorageError::Format(FormatError::Trailing)
        });
    }
    if &bytes[0..4] != CONFIG_MAGIC {
        return Err(StorageError::Format(FormatError::Magic));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != FORMAT_VERSION {
        return Err(StorageError::Format(FormatError::Version {
            found: version,
        }));
    }
    if bytes[6] != 0 || bytes[7] != 0 || bytes[12..16] != [0, 0, 0, 0] {
        return Err(StorageError::Format(FormatError::Reserved));
    }
    let dimension = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if dimension == 0 || dimension > MAX_DIMENSION {
        return Err(StorageError::Format(FormatError::Limit));
    }
    Ok(dimension)
}

fn segment_names(root: &Path) -> Result<Vec<(u32, PathBuf)>, StorageError> {
    let mut found = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(text) = name.to_str() else {
            continue;
        };
        if let Some(sequence) = parse_segment_name(text) {
            found.push((sequence, entry.path()));
        }
    }
    found.sort_by_key(|(sequence, _)| *sequence);
    Ok(found)
}

fn parse_segment_name(name: &str) -> Option<u32> {
    let number = name.strip_prefix('s')?.strip_suffix(".vfsg")?;
    if number.len() != 8 || !number.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let sequence = number.parse::<u32>().ok()?;
    if sequence == 0 { None } else { Some(sequence) }
}

fn segment_table_bytes(count: u64, dimension: u64) -> Result<u64, StorageError> {
    let stride = dimension
        .checked_mul(4)
        .and_then(|payload| payload.checked_add(DIGEST_LEN as u64))
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    let table = count
        .checked_mul(stride)
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    if table > MAX_PAYLOAD_BYTES {
        return Err(StorageError::Format(FormatError::Limit));
    }
    Ok(table)
}

fn write_segment(
    writer: &mut impl Write,
    dimension: usize,
    vectors: &[&[f32]],
) -> Result<(), StorageError> {
    let count =
        u32::try_from(vectors.len()).map_err(|_| StorageError::Format(FormatError::Overflow))?;
    let dimension_u32 =
        u32::try_from(dimension).map_err(|_| StorageError::Format(FormatError::Integer))?;
    let mut body = Vec::new();
    body.write_all(SEGMENT_MAGIC)?;
    body.write_all(&FORMAT_VERSION.to_le_bytes())?;
    body.write_all(&IDENTITY_VERSION.to_le_bytes())?;
    body.write_all(&dimension_u32.to_le_bytes())?;
    body.write_all(&count.to_le_bytes())?;
    body.write_all(&0u32.to_le_bytes())?;
    for vector in vectors {
        let id = ContentId::from_components(vector)
            .map_err(|_| StorageError::Format(FormatError::Integrity))?;
        body.write_all(id.as_bytes())?;
        for component in *vector {
            body.write_all(&component.to_le_bytes())?;
        }
    }
    let digest = Sha256::digest(&body);
    writer.write_all(&body)?;
    writer.write_all(&digest)?;
    Ok(())
}

fn index_segment(
    path: &Path,
    sequence: u32,
    dimension: usize,
    index: &mut HashMap<ContentId, Location>,
) -> Result<(), StorageError> {
    let bytes = fs::read(path)?;
    note_whole_read(bytes.len() as u64);
    let objects = parse_segment(&bytes, dimension)?;
    for (ordinal, id) in objects.into_iter().enumerate() {
        if index.contains_key(&id) {
            return Err(StorageError::Format(FormatError::Collision));
        }
        if (index.len() as u64) >= MAX_STORE_OBJECTS {
            return Err(StorageError::Format(FormatError::Limit));
        }
        index.insert(
            id,
            Location {
                segment: sequence,
                ordinal: u32::try_from(ordinal)
                    .map_err(|_| StorageError::Format(FormatError::Integer))?,
            },
        );
    }
    Ok(())
}

/// Header fields shared by a full segment check and a direct object read.
/// `bytes` may be longer than the header. The returned count is the declared
/// object count. The caller still checks the file length.
fn preface(bytes: &[u8], dimension: usize) -> Result<u32, StorageError> {
    if bytes.len() < SEGMENT_HEADER {
        return Err(StorageError::Format(FormatError::Truncated));
    }
    if &bytes[0..4] != SEGMENT_MAGIC {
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
    let declared = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if declared as usize != dimension {
        return Err(StorageError::Format(FormatError::Dimension));
    }
    if bytes[16..20] != [0, 0, 0, 0] {
        return Err(StorageError::Format(FormatError::Reserved));
    }
    Ok(u32::from_le_bytes([
        bytes[12], bytes[13], bytes[14], bytes[15],
    ]))
}

fn object_stride(dimension: usize) -> Result<usize, StorageError> {
    dimension
        .checked_mul(4)
        .and_then(|payload| payload.checked_add(DIGEST_LEN))
        .ok_or(StorageError::Format(FormatError::Overflow))
}

/// `20 + ordinal × stride`. Ordinal is zero-based.
fn object_offset(ordinal: u64, stride: u64) -> Result<u64, StorageError> {
    ordinal
        .checked_mul(stride)
        .and_then(|table| table.checked_add(SEGMENT_HEADER as u64))
        .ok_or(StorageError::Format(FormatError::Overflow))
}

fn segment_file_len(count: u32, dimension: usize) -> Result<u64, StorageError> {
    let table = segment_table_bytes(u64::from(count), dimension as u64)?;
    (SEGMENT_HEADER as u64)
        .checked_add(table)
        .and_then(|body| body.checked_add(DIGEST_LEN as u64))
        .ok_or(StorageError::Format(FormatError::Overflow))
}

/// Check the segment digest and each object hash. Payloads are not returned.
fn parse_segment(bytes: &[u8], dimension: usize) -> Result<Vec<ContentId>, StorageError> {
    if bytes.len() < SEGMENT_HEADER + DIGEST_LEN {
        return Err(StorageError::Format(FormatError::Truncated));
    }
    let count = preface(bytes, dimension)?;
    let table = segment_table_bytes(u64::from(count), dimension as u64)?;
    let body_len = (SEGMENT_HEADER as u64)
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
    let expected = Sha256::digest(body);
    if expected.as_slice() != &bytes[bytes.len() - DIGEST_LEN..] {
        return Err(StorageError::Format(FormatError::Integrity));
    }
    let stride = 32 + dimension * 4;
    let mut ids = Vec::new();
    ids.try_reserve_exact(count as usize)
        .map_err(|_| StorageError::Rejected(Error::Capacity))?;
    for ordinal in 0..count as usize {
        let start = SEGMENT_HEADER + ordinal * stride;
        let stored = &body[start..start + 32];
        let payload = &body[start + 32..start + stride];
        let mut components = Vec::with_capacity(dimension);
        for chunk in payload.as_chunks::<4>().0 {
            components.push(f32::from_le_bytes(*chunk));
        }
        let id = ContentId::from_components(&components)
            .map_err(|_| StorageError::Format(FormatError::Integrity))?;
        if id.as_bytes().as_slice() != stored {
            return Err(StorageError::Format(FormatError::Integrity));
        }
        ids.push(id);
    }
    Ok(ids)
}

/// A whole-segment read is one `fs::read` of a segment file. The byte count is
/// the length of that buffer. It is not a count of disk transactions.
fn note_whole_read(bytes: u64) {
    #[cfg(test)]
    {
        SEGMENT_READS.with(|reads| reads.set(reads.get().saturating_add(1)));
        SEGMENT_BYTES.with(|total| total.set(total.get().saturating_add(bytes)));
    }
    #[cfg(not(test))]
    {
        let _ = bytes;
    }
}

/// A direct read is the 20-byte header plus one object record. Other payloads
/// in the file are not included.
fn note_direct_read(bytes: u64) {
    #[cfg(test)]
    {
        DIRECT_READS.with(|reads| reads.set(reads.get().saturating_add(1)));
        DIRECT_BYTES.with(|total| total.set(total.get().saturating_add(bytes)));
    }
    #[cfg(not(test))]
    {
        let _ = bytes;
    }
}

#[cfg(test)]
std::thread_local! {
    static SEGMENT_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static SEGMENT_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static DIRECT_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static DIRECT_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn take_segment_reads() -> u64 {
    SEGMENT_READS.with(|reads| reads.replace(0))
}

/// Whole-segment reads, their buffer lengths, direct object reads, and the
/// header-plus-record lengths of those direct reads. Taking the account clears
/// all four counters, including the count [`take_segment_reads`] returns.
#[cfg(test)]
pub(crate) fn take_read_account() -> (u64, u64, u64, u64) {
    (
        SEGMENT_READS.with(|reads| reads.replace(0)),
        SEGMENT_BYTES.with(|bytes| bytes.replace(0)),
        DIRECT_READS.with(|reads| reads.replace(0)),
        DIRECT_BYTES.with(|bytes| bytes.replace(0)),
    )
}

fn payload_from_direct_record(
    record: &[u8],
    dimension: usize,
    id: &ContentId,
) -> Result<Vec<f32>, StorageError> {
    if record[..DIGEST_LEN] != id.as_bytes()[..] {
        return Err(StorageError::Format(FormatError::Integrity));
    }
    let mut payload = Vec::new();
    payload
        .try_reserve_exact(dimension)
        .map_err(|_| StorageError::Rejected(Error::Capacity))?;
    for chunk in record[DIGEST_LEN..].as_chunks::<4>().0 {
        payload.push(f32::from_le_bytes(*chunk));
    }
    let recomputed = ContentId::from_components(&payload)
        .map_err(|_| StorageError::Format(FormatError::Integrity))?;
    if recomputed != *id {
        return Err(StorageError::Format(FormatError::Integrity));
    }
    Ok(payload)
}

fn copy_payload(bytes: &[u8], dimension: usize, ordinal: usize) -> Result<Vec<f32>, StorageError> {
    let stride = 32usize
        .checked_add(
            dimension
                .checked_mul(4)
                .ok_or(StorageError::Format(FormatError::Overflow))?,
        )
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    let start = ordinal
        .checked_mul(stride)
        .and_then(|offset| offset.checked_add(SEGMENT_HEADER + 32))
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    let payload_bytes = dimension
        .checked_mul(4)
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    let end = start
        .checked_add(payload_bytes)
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    if end > bytes.len().saturating_sub(DIGEST_LEN) {
        return Err(StorageError::Format(FormatError::Reference));
    }
    let mut components = Vec::new();
    components
        .try_reserve_exact(dimension)
        .map_err(|_| StorageError::Rejected(Error::Capacity))?;
    for chunk in bytes[start..end].as_chunks::<4>().0 {
        components.push(f32::from_le_bytes(*chunk));
    }
    Ok(components)
}

fn read_object(
    bytes: &[u8],
    dimension: usize,
    ordinal: u32,
    expected: &ContentId,
) -> Result<Vec<f32>, StorageError> {
    let ids = parse_segment(bytes, dimension)?;
    let ordinal =
        usize::try_from(ordinal).map_err(|_| StorageError::Format(FormatError::Integer))?;
    let Some(found) = ids.get(ordinal) else {
        return Err(StorageError::Format(FormatError::Reference));
    };
    if found != expected {
        return Err(StorageError::Format(FormatError::Integrity));
    }
    let stride = 32 + dimension * 4;
    let start = SEGMENT_HEADER + ordinal * stride + 32;
    let payload = &bytes[start..start + dimension * 4];
    let mut components = Vec::with_capacity(dimension);
    for chunk in payload.as_chunks::<4>().0 {
        components.push(f32::from_le_bytes(*chunk));
    }
    Ok(components)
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
pub(crate) fn force_store_id_after(skip: usize, id: ContentId) {
    FORCED_AFTER.with(|slot| slot.set(Some((skip, id))));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(label: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::var_os("VECTORFORGE_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = root.join(format!(
            "vectorforge-store-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    #[test]
    fn an_empty_store_reopens_with_the_same_dimension() {
        let dir = scratch("empty");
        let store = ObjectStore::open(&dir, 4).expect("open");
        assert_eq!(store.object_count(), 0);
        assert_eq!(store.segment_count(), 0);
        drop(store);
        let again = ObjectStore::open(&dir, 4).expect("reopen");
        assert_eq!(again.dimension(), 4);
        assert!(ObjectStore::open(&dir, 5).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn one_vector_round_trips_and_a_repeat_does_not_add_a_segment() {
        let dir = scratch("one");
        let mut store = ObjectStore::open(&dir, 2).expect("open");
        let first = store.put_batch(&[&[1.0, -0.0], &[1.0, -0.0]]).expect("put");
        assert!(first.created_segment);
        assert_eq!(first.new_objects, 1);
        let id = ContentId::from_components(&[1.0, -0.0]).expect("id");
        assert!(store.contains(&id));
        assert_eq!(store.get(&id).expect("get"), vec![1.0, -0.0]);
        let second = store
            .put_batch(&[&[1.0, -0.0], &[1.0, -0.0]])
            .expect("again");
        assert!(!second.created_segment);
        assert_eq!(store.object_count(), 1);
        assert_eq!(store.segment_count(), 1);
        let positive = store.put_batch(&[&[1.0, 0.0]]).expect("positive zero");
        assert!(positive.created_segment);
        assert_eq!(store.object_count(), 2);
        drop(store);
        let mut reopened = ObjectStore::open(&dir, 2).expect("reopen");
        assert_eq!(reopened.object_count(), 2);
        let again = reopened.put_batch(&[&[1.0, -0.0]]).expect("reuse");
        assert!(!again.created_segment);
        assert_eq!(reopened.segment_count(), 2);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_later_batch_reuses_objects_and_leaves_the_first_segment_unchanged() {
        let dir = scratch("incremental");
        let mut store = ObjectStore::open(&dir, 4).expect("open");
        let mut first = Vec::new();
        for index in 0..100 {
            first.push([index as f32, 0.0, 0.0, 1.0]);
        }
        let refs: Vec<&[f32]> = first.iter().map(|row| row.as_slice()).collect();
        let put = store.put_batch(&refs).expect("batch a");
        assert_eq!(put.new_objects, 100);
        let original = fs::read(dir.join("s00000001.vfsg")).expect("segment");
        assert_eq!(original.len(), 20 + 100 * (32 + 16) + 32);
        let mut second = Vec::new();
        for index in 0..95 {
            second.push([index as f32, 0.0, 0.0, 1.0]);
        }
        for index in 100..105 {
            second.push([index as f32, 0.0, 0.0, 1.0]);
        }
        let refs: Vec<&[f32]> = second.iter().map(|row| row.as_slice()).collect();
        let put = store.put_batch(&refs).expect("batch b");
        assert!(put.created_segment);
        assert_eq!(put.new_objects, 5);
        assert_eq!(store.object_count(), 105);
        assert_eq!(
            fs::read(dir.join("s00000001.vfsg")).expect("same"),
            original
        );
        assert_eq!(
            fs::metadata(dir.join("s00000002.vfsg"))
                .expect("second")
                .len(),
            (20 + 5 * (32 + 16) + 32) as u64
        );
        drop(store);
        let reopened = ObjectStore::open(&dir, 4).expect("reopen");
        assert_eq!(reopened.object_count(), 105);
        let id = ContentId::from_components(&[104.0, 0.0, 0.0, 1.0]).expect("id");
        assert_eq!(reopened.get(&id).expect("104"), vec![104.0, 0.0, 0.0, 1.0]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn an_existing_segment_name_is_not_replaced() {
        let dir = scratch("clobber");
        let mut store = ObjectStore::open(&dir, 1).expect("open");
        fs::write(dir.join("s00000001.vfsg"), b"keep").expect("plant");
        let error = store.put_batch(&[&[1.0]]).expect_err("exists");
        assert!(matches!(
            error,
            StorageError::Io(ref io) if io.kind() == std::io::ErrorKind::AlreadyExists
        ));
        assert_eq!(fs::read(dir.join("s00000001.vfsg")).expect("same"), b"keep");
        assert_eq!(store.object_count(), 0);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn non_finite_and_the_wrong_width_write_nothing() {
        let dir = scratch("bad");
        let mut store = ObjectStore::open(&dir, 2).expect("open");
        assert!(store.put_batch(&[&[f32::NAN, 1.0]]).is_err());
        assert!(store.put_batch(&[&[1.0]]).is_err());
        assert_eq!(store.segment_count(), 0);
        assert!(!dir.join("s00000001.vfsg").exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_forced_collision_keeps_the_published_segment() {
        let dir = scratch("collision");
        let mut store = ObjectStore::open(&dir, 1).expect("open");
        store.put_batch(&[&[1.0]]).expect("first");
        let original = fs::read(dir.join("s00000001.vfsg")).expect("bytes");
        let id = ContentId::from_components(&[1.0]).expect("id");
        force_store_id_after(1, id);
        let error = store.put_batch(&[&[3.0], &[2.0]]).expect_err("collision");
        assert!(matches!(
            error,
            StorageError::Format(FormatError::Collision)
        ));
        assert_eq!(
            fs::read(dir.join("s00000001.vfsg")).expect("same"),
            original
        );
        assert!(!dir.join("s00000002.vfsg").exists());
        assert_eq!(store.object_count(), 1);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn tampered_segments_and_a_huge_count_are_rejected() {
        let dir = scratch("tamper");
        let mut store = ObjectStore::open(&dir, 1).expect("open");
        store.put_batch(&[&[1.0], &[2.0]]).expect("put");
        drop(store);
        let path = dir.join("s00000001.vfsg");
        let mut bytes = fs::read(&path).expect("read");
        let payload = SEGMENT_HEADER + 32;
        bytes[payload] ^= 0x01;
        fs::write(&path, &bytes).expect("write");
        match ObjectStore::open(&dir, 1) {
            Err(StorageError::Format(FormatError::Integrity)) => {}
            Err(error) => panic!("payload tamper: {error:?}"),
            Ok(_) => panic!("opened a tampered segment"),
        }
        let mut bytes = fs::read(&path).expect("reread");
        // The previous write is the tampered file. Restore by flipping back, then break the reserved word.
        bytes[payload] ^= 0x01;
        bytes[16] = 1;
        fs::write(&path, &bytes).expect("header");
        match ObjectStore::open(&dir, 1) {
            Err(StorageError::Format(FormatError::Reserved)) => {}
            Err(error) => panic!("reserved: {error:?}"),
            Ok(_) => panic!("opened a reserved-byte segment"),
        }
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        bad_magic[16] = 0;
        fs::write(&path, &bad_magic).expect("magic");
        match ObjectStore::open(&dir, 1) {
            Err(StorageError::Format(FormatError::Magic)) => {}
            Err(error) => panic!("magic: {error:?}"),
            Ok(_) => panic!("opened a bad magic"),
        }
        let mut bad_version = bytes.clone();
        bad_version[4] = 2;
        bad_version[16] = 0;
        fs::write(&path, &bad_version).expect("version");
        match ObjectStore::open(&dir, 1) {
            Err(StorageError::Format(FormatError::Version { found: 2 })) => {}
            Err(error) => panic!("version: {error:?}"),
            Ok(_) => panic!("opened a bad version"),
        }
        let mut huge = vec![0u8; SEGMENT_HEADER + DIGEST_LEN];
        huge[0..4].copy_from_slice(SEGMENT_MAGIC);
        huge[4..6].copy_from_slice(&1u16.to_le_bytes());
        huge[6..8].copy_from_slice(&1u16.to_le_bytes());
        huge[8..12].copy_from_slice(&1u32.to_le_bytes());
        huge[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        fs::write(&path, &huge).expect("huge");
        match ObjectStore::open(&dir, 1) {
            Err(StorageError::Format(FormatError::Limit)) => {}
            Err(error) => panic!("limit: {error:?}"),
            Ok(_) => panic!("opened a huge count"),
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_recomputed_trailer_does_not_hide_a_bad_object_hash() {
        let dir = scratch("hash");
        let mut store = ObjectStore::open(&dir, 1).expect("open");
        store.put_batch(&[&[1.0]]).expect("put");
        drop(store);
        let path = dir.join("s00000001.vfsg");
        let mut bytes = fs::read(&path).expect("read");
        let trailer = bytes.len() - DIGEST_LEN;
        bytes[SEGMENT_HEADER] ^= 0xff;
        let digest = Sha256::digest(&bytes[..trailer]);
        bytes[trailer..].copy_from_slice(&digest);
        fs::write(&path, &bytes).expect("write");
        match ObjectStore::open(&dir, 1) {
            Err(StorageError::Format(FormatError::Integrity)) => {}
            Err(error) => panic!("object hash: {error:?}"),
            Ok(_) => panic!("accepted a bad object hash"),
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn truncated_trailing_duplicate_and_missing_config_are_rejected() {
        let dir = scratch("shape");
        let mut store = ObjectStore::open(&dir, 1).expect("open");
        store.put_batch(&[&[1.0]]).expect("put");
        drop(store);
        let path = dir.join("s00000001.vfsg");
        let bytes = fs::read(&path).expect("read");
        fs::write(&path, &bytes[..bytes.len() - 1]).expect("short");
        match ObjectStore::open(&dir, 1) {
            Err(StorageError::Format(FormatError::Truncated)) => {}
            Err(error) => panic!("truncated: {error:?}"),
            Ok(_) => panic!("opened a short segment"),
        }
        let mut long = bytes.clone();
        long.push(0);
        fs::write(&path, &long).expect("long");
        match ObjectStore::open(&dir, 1) {
            Err(StorageError::Format(FormatError::Trailing)) => {}
            Err(error) => panic!("trailing: {error:?}"),
            Ok(_) => panic!("opened trailing bytes"),
        }
        fs::write(&path, &bytes).expect("restore");
        let mut body = bytes[..bytes.len() - DIGEST_LEN].to_vec();
        body[12..16].copy_from_slice(&2u32.to_le_bytes());
        let object = body[SEGMENT_HEADER..].to_vec();
        body.extend_from_slice(&object);
        let digest = Sha256::digest(&body);
        body.extend_from_slice(&digest);
        fs::write(&path, &body).expect("duplicate");
        match ObjectStore::open(&dir, 1) {
            Err(StorageError::Format(FormatError::Collision)) => {}
            Err(error) => panic!("duplicate id: {error:?}"),
            Ok(_) => panic!("indexed one id twice"),
        }
        fs::write(&path, &bytes).expect("restore");
        fs::write(dir.join("s00000001.vfsg.vf-tmp-orphan"), b"temp").expect("orphan");
        let store = ObjectStore::open(&dir, 1).expect("orphan ignored");
        assert_eq!(store.object_count(), 1);
        drop(store);
        fs::rename(&path, dir.join("s00000002.vfsg")).expect("gap");
        match ObjectStore::open(&dir, 1) {
            Err(StorageError::Format(FormatError::Sequence)) => {}
            Err(error) => panic!("gap: {error:?}"),
            Ok(_) => panic!("accepted a gap"),
        }
        fs::rename(dir.join("s00000002.vfsg"), &path).expect("back");
        fs::remove_file(dir.join("store.vfst")).expect("config");
        match ObjectStore::open(&dir, 1) {
            Err(StorageError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => panic!("missing config: {error:?}"),
            Ok(_) => panic!("opened without config"),
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_bad_config_and_exhausted_temporary_names_publish_nothing() {
        let dir = scratch("config");
        ObjectStore::open(&dir, 1).expect("open");
        let mut config = fs::read(dir.join("store.vfst")).expect("config");
        config[0] = b'X';
        fs::write(dir.join("store.vfst"), &config).expect("bad");
        match ObjectStore::open(&dir, 1) {
            Err(StorageError::Format(FormatError::Magic)) => {}
            Err(error) => panic!("config magic: {error:?}"),
            Ok(_) => panic!("opened a bad config"),
        }
        config[0] = b'V';
        fs::write(dir.join("store.vfst"), &config).expect("restore");
        let mut store = ObjectStore::open(&dir, 1).expect("reopen");
        let destination = dir.join("s00000001.vfsg");
        for attempt in 0..128 {
            let name = format!("s00000001.vfsg.vf-tmp-{}-{attempt}", std::process::id());
            fs::write(dir.join(name), b"taken").expect("temp");
        }
        let error = store.put_batch(&[&[1.0]]).expect_err("temps");
        assert!(matches!(
            error,
            StorageError::Io(ref io) if io.kind() == std::io::ErrorKind::AlreadyExists
        ));
        assert!(!destination.exists());
        assert_eq!(store.object_count(), 0);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn failure_after_the_link_keeps_the_segment_in_the_index() {
        let dir = scratch("unconfirmed");
        let mut store = ObjectStore::open(&dir, 1).expect("open");
        crate::storage::arm_after_immutable_link();
        let error = store.put_batch(&[&[3.0]]).expect_err("unconfirmed");
        assert!(matches!(error, StorageError::PublishedUnconfirmed { .. }));
        assert_eq!(store.object_count(), 1);
        let id = ContentId::from_components(&[3.0]).expect("id");
        assert_eq!(store.get(&id).expect("get"), vec![3.0]);
        drop(store);
        let reopened = ObjectStore::open(&dir, 1).expect("reopen");
        assert_eq!(reopened.object_count(), 1);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn crash_child_puts_a_segment() {
        let Ok(dir) = std::env::var("VECTORFORGE_CRASH_DIR") else {
            return;
        };
        let mut store = ObjectStore::open(&dir, 1).expect("open");
        store.put_batch(&[&[4.0], &[5.0]]).expect("put");
    }

    #[test]
    fn a_killed_put_before_publication_leaves_no_segment() {
        for stage in ["before-create", "after-sync"] {
            let dir = scratch("kill-before");
            ObjectStore::open(&dir, 1).expect("config");
            let status = kill_put(&dir, stage);
            assert!(!status.success(), "{stage}");
            assert!(!dir.join("s00000001.vfsg").exists());
            let store = ObjectStore::open(&dir, 1).expect("reopen");
            assert_eq!(store.object_count(), 0);
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn a_killed_put_after_the_link_keeps_the_segment() {
        let dir = scratch("kill-after");
        ObjectStore::open(&dir, 1).expect("config");
        let status = kill_put(&dir, "after-link");
        assert!(!status.success());
        let store = ObjectStore::open(&dir, 1).expect("reopen");
        assert_eq!(store.object_count(), 2);
        let id = ContentId::from_components(&[5.0]).expect("id");
        assert_eq!(store.get(&id).expect("get"), vec![5.0]);
        let _ = fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn a_killed_put_after_directory_sync_keeps_the_segment() {
        let dir = scratch("kill-dir");
        ObjectStore::open(&dir, 1).expect("config");
        let status = kill_put(&dir, "after-dir-sync");
        assert!(!status.success());
        let store = ObjectStore::open(&dir, 1).expect("reopen");
        assert_eq!(store.object_count(), 2);
        let _ = fs::remove_dir_all(dir);
    }

    fn kill_put(dir: &Path, stage: &str) -> std::process::ExitStatus {
        let ready = dir.join("ready.signal");
        let child = std::process::Command::new(std::env::current_exe().expect("exe"))
            .arg("store::tests::crash_child_puts_a_segment")
            .arg("--exact")
            .env("VECTORFORGE_CRASH_STAGE", stage)
            .env("VECTORFORGE_CRASH_DIR", dir)
            .env("VECTORFORGE_CRASH_READY", &ready)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .expect("spawn");
        let mut child = child;
        let started = std::time::Instant::now();
        loop {
            if ready.is_file() {
                break;
            }
            if let Some(status) = child.try_wait().expect("wait") {
                panic!("child exited before {stage}: {status}");
            }
            if started.elapsed() > std::time::Duration::from_secs(20) {
                let _ = child.kill();
                panic!("child did not reach {stage}");
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        child.kill().expect("kill");
        child.wait().expect("reap")
    }

    #[test]
    fn direct_lookup_reads_one_record_and_checks_its_hash() {
        let dir = scratch("direct");
        let mut store = ObjectStore::open(&dir, 2).expect("open");
        let rows = [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]];
        let refs: Vec<&[f32]> = rows.iter().map(|row| row.as_slice()).collect();
        store.put_batch(&refs).expect("put");
        let id = ContentId::from_components(&rows[2]).expect("id");
        let _ = take_read_account();
        assert_eq!(store.get_direct(&id).expect("direct"), rows[2]);
        let (whole, whole_bytes, direct, direct_bytes) = take_read_account();
        assert_eq!((whole, direct, direct_bytes), (0, 1, 60));
        assert_eq!(whole_bytes, 0);
        assert_eq!(store.get(&id).expect("full"), rows[2]);
        let (whole, whole_bytes, direct, _) = take_read_account();
        let file_len = fs::metadata(dir.join("s00000001.vfsg")).expect("len").len();
        assert_eq!((whole, whole_bytes, direct), (1, file_len, 0));
        assert_eq!(file_len, 20 + 4 * (32 + 8) + 32);
        assert!(matches!(
            object_offset(u64::MAX, 2),
            Err(StorageError::Format(FormatError::Overflow))
        ));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn batched_direct_reads_match_get_direct_and_open_each_segment_once() {
        let dir = scratch("direct-batch");
        let mut store = ObjectStore::open(&dir, 2).expect("open");
        let first = [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
        let second = [[4.0, 0.0], [5.0, 0.0]];
        store
            .put_batch(&first.iter().map(|row| row.as_slice()).collect::<Vec<_>>())
            .expect("s1");
        store
            .put_batch(&second.iter().map(|row| row.as_slice()).collect::<Vec<_>>())
            .expect("s2");
        let ids: Vec<ContentId> = first
            .iter()
            .chain(second.iter())
            .map(|row| ContentId::from_components(row).expect("id"))
            .collect();
        let requested = [ids[2], ids[0], ids[4], ids[2]];
        let expected: Vec<Vec<f32>> = requested
            .iter()
            .map(|id| store.get_direct(id).expect("direct"))
            .collect();
        let _ = take_read_account();
        let batched = store.read_direct_payloads(&requested).expect("batch");
        assert_eq!(batched, expected);
        let (whole, _, direct, _) = take_read_account();
        assert_eq!(whole, 0);
        assert_eq!(direct, 6);
        let path = dir.join("s00000001.vfsg");
        let original = fs::read(&path).expect("bytes");
        let mut neighbour = original.clone();
        let other_payload = SEGMENT_HEADER + (32 + 8) + 32;
        neighbour[other_payload] ^= 0x01;
        fs::write(&path, &neighbour).expect("neighbour");
        assert_eq!(
            store
                .read_direct_payloads(&[ids[0]])
                .expect("untouched neighbour"),
            vec![first[0].to_vec()]
        );
        assert!(matches!(
            store.get(&ids[0]),
            Err(StorageError::Format(FormatError::Integrity))
        ));
        let mut truncated = original;
        truncated.pop();
        fs::write(&path, truncated).expect("truncated");
        assert!(matches!(
            store.read_direct_payloads(&[ids[0]]),
            Err(StorageError::Format(FormatError::Truncated))
        ));
        let missing = ContentId::from_components(&[9.0, 0.0]).expect("missing");
        assert!(matches!(
            store.read_direct_payloads(&[missing]),
            Err(StorageError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound
        ));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn grouped_batches_read_each_existing_segment_once() {
        let dir = scratch("grouped");
        let mut store = ObjectStore::open(&dir, 2).expect("open");
        let first = [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
        let second = [[4.0, 0.0], [5.0, 0.0]];
        let first_refs: Vec<&[f32]> = first.iter().map(|row| row.as_slice()).collect();
        let second_refs: Vec<&[f32]> = second.iter().map(|row| row.as_slice()).collect();
        store.put_batch(&first_refs).expect("s1");
        store.put_batch(&second_refs).expect("s2");
        let mut repeated = Vec::new();
        for _ in 0..10 {
            repeated.push(first[0].as_slice());
        }
        let _ = take_read_account();
        let again = store.put_batch(&repeated).expect("repeat");
        assert!(!again.created_segment);
        let (whole, _, direct, _) = take_read_account();
        assert_eq!((whole, direct), (1, 0));
        let mixed = [first[1].as_slice(), second[0].as_slice(), &[9.0, 0.0][..]];
        let created = store.put_batch(&mixed).expect("mixed");
        assert!(created.created_segment);
        assert_eq!(created.new_objects, 1);
        let (whole, _, _, _) = take_read_account();
        assert_eq!(whole, 2);
        assert_eq!(store.object_count(), 6);
        store.put_batch(&[&[0.0, 0.0]]).expect("plus zero");
        let negative = store.put_batch(&[&[-0.0, 0.0]]).expect("minus zero");
        assert!(negative.created_segment);
        assert!(store.put_batch(&[&[f32::NAN, 0.0]]).is_err());
        assert!(!dir.join("s00000006.vfsg").exists());
        let known = ContentId::from_components(&[1.0, 0.0]).expect("known");
        force_store_id_after(0, known);
        assert!(matches!(
            store.put_batch(&[&[8.0, 0.0], &[7.0, 0.0]]),
            Err(StorageError::Format(FormatError::Collision))
        ));
        assert_eq!(store.object_count(), 8);
        let fresh_id = ContentId::from_components(&[6.0, 0.0]).expect("fresh id");
        force_store_id_after(1, fresh_id);
        assert!(matches!(
            store.put_batch(&[&[6.0, 0.0], &[6.5, 0.0]]),
            Err(StorageError::Format(FormatError::Collision))
        ));
        assert!(!dir.join("s00000006.vfsg").exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn direct_lookup_misses_damage_outside_the_requested_object() {
        let dir = scratch("narrow");
        let mut store = ObjectStore::open(&dir, 2).expect("open");
        let rows = [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
        let refs: Vec<&[f32]> = rows.iter().map(|row| row.as_slice()).collect();
        store.put_batch(&refs).expect("put");
        let ids: Vec<ContentId> = rows
            .iter()
            .map(|row| ContentId::from_components(row).expect("id"))
            .collect();
        let path = dir.join("s00000001.vfsg");
        let original = fs::read(&path).expect("bytes");
        let mut neighbour = original.clone();
        let other_payload = SEGMENT_HEADER + 2 * (32 + 8) + 32;
        neighbour[other_payload] ^= 0x01;
        fs::write(&path, &neighbour).expect("neighbour");
        assert_eq!(store.get_direct(&ids[0]).expect("untouched"), rows[0]);
        assert!(matches!(
            store.get(&ids[0]),
            Err(StorageError::Format(FormatError::Integrity))
        ));
        let mut trailer = original.clone();
        let last = trailer.len() - 1;
        trailer[last] ^= 0xff;
        fs::write(&path, &trailer).expect("trailer");
        assert_eq!(store.get_direct(&ids[0]).expect("still"), rows[0]);
        assert!(matches!(
            store.get(&ids[0]),
            Err(StorageError::Format(FormatError::Integrity))
        ));
        let mut swapped = original.clone();
        let stride = 32 + 8;
        let first = SEGMENT_HEADER;
        let third = SEGMENT_HEADER + 2 * stride;
        let record: Vec<u8> = swapped[first..first + stride].to_vec();
        swapped.copy_within(third..third + stride, first);
        swapped[third..third + stride].copy_from_slice(&record);
        let trailer_at = swapped.len() - 32;
        let digest = Sha256::digest(&swapped[..trailer_at]);
        swapped[trailer_at..].copy_from_slice(&digest);
        fs::write(&path, &swapped).expect("swap");
        assert!(matches!(
            store.get_direct(&ids[0]),
            Err(StorageError::Format(FormatError::Integrity))
        ));
        assert!(matches!(
            store.get(&ids[0]),
            Err(StorageError::Format(FormatError::Integrity))
        ));
        fs::write(&path, &original).expect("restore");
        let mut stored_id = original.clone();
        stored_id[SEGMENT_HEADER] ^= 0xff;
        fs::write(&path, &stored_id).expect("stored id");
        assert!(matches!(
            store.get_direct(&ids[0]),
            Err(StorageError::Format(FormatError::Integrity))
        ));
        let mut payload = original.clone();
        payload[SEGMENT_HEADER + 32] ^= 0x01;
        fs::write(&path, &payload).expect("payload");
        assert!(matches!(
            store.get_direct(&ids[0]),
            Err(StorageError::Format(FormatError::Integrity))
        ));
        fs::write(&path, &original[..original.len() - 1]).expect("short");
        assert!(matches!(
            store.get_direct(&ids[0]),
            Err(StorageError::Format(FormatError::Truncated))
        ));
        let mut longer = original.clone();
        longer.push(0);
        fs::write(&path, &longer).expect("long");
        assert!(matches!(
            store.get_direct(&ids[0]),
            Err(StorageError::Format(FormatError::Trailing))
        ));
        let mut magic = original.clone();
        magic[0] = b'X';
        fs::write(&path, &magic).expect("magic");
        assert!(matches!(
            store.get_direct(&ids[0]),
            Err(StorageError::Format(FormatError::Magic))
        ));
        let mut version = original.clone();
        version[4] = 9;
        fs::write(&path, &version).expect("version");
        assert!(matches!(
            store.get_direct(&ids[0]),
            Err(StorageError::Format(FormatError::Version { .. }))
        ));
        let mut identity = original.clone();
        identity[6] = 9;
        fs::write(&path, &identity).expect("identity");
        assert!(matches!(
            store.get_direct(&ids[0]),
            Err(StorageError::Format(FormatError::Version { .. }))
        ));
        let mut dimension = original.clone();
        dimension[8] = 9;
        fs::write(&path, &dimension).expect("dimension");
        assert!(matches!(
            store.get_direct(&ids[0]),
            Err(StorageError::Format(FormatError::Dimension))
        ));
        let mut reserved = original.clone();
        reserved[16] = 1;
        fs::write(&path, &reserved).expect("reserved");
        assert!(matches!(
            store.get_direct(&ids[0]),
            Err(StorageError::Format(FormatError::Reserved))
        ));
        let mut body = Vec::new();
        body.extend_from_slice(b"VFSG");
        body.extend_from_slice(&1u16.to_le_bytes());
        body.extend_from_slice(&1u16.to_le_bytes());
        body.extend_from_slice(&2u32.to_le_bytes());
        body.extend_from_slice(&1u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&original[SEGMENT_HEADER..SEGMENT_HEADER + 40]);
        let digest = Sha256::digest(&body);
        body.extend_from_slice(&digest);
        fs::write(&path, &body).expect("one object");
        assert!(matches!(
            store.get_direct(&ids[2]),
            Err(StorageError::Format(FormatError::Reference))
        ));
        fs::remove_file(&path).expect("remove");
        assert!(matches!(
            store.get_direct(&ids[0]),
            Err(StorageError::Io(_))
        ));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn one_hundred_and_fifty_existing_objects_are_checked_by_segment() {
        let dir = scratch("demo");
        let mut store = ObjectStore::open(&dir, 1).expect("open");
        let mut segment_one = Vec::new();
        for value in 0..100 {
            segment_one.push(vec![value as f32]);
        }
        let refs_one: Vec<&[f32]> = segment_one.iter().map(|row| row.as_slice()).collect();
        store.put_batch(&refs_one).expect("100");
        let mut segment_two = Vec::new();
        for value in 100..150 {
            segment_two.push(vec![(value as f32) + 0.5]);
        }
        let refs_two: Vec<&[f32]> = segment_two.iter().map(|row| row.as_slice()).collect();
        store.put_batch(&refs_two).expect("50");
        let kept_one = fs::read(dir.join("s00000001.vfsg")).expect("seg1");
        let kept_two = fs::read(dir.join("s00000002.vfsg")).expect("seg2");
        let early = ContentId::from_components(&segment_one[10]).expect("early");
        let late = ContentId::from_components(&segment_two[10]).expect("late");
        let _ = take_read_account();
        assert_eq!(
            store.get_direct(&early).expect("early"),
            segment_one[10].as_slice()
        );
        assert_eq!(
            store.get_direct(&late).expect("late"),
            segment_two[10].as_slice()
        );
        let (whole, _, direct, direct_bytes) = take_read_account();
        assert_eq!((whole, direct, direct_bytes), (0, 2, 2 * (20 + 32 + 4)));
        let mut batch: Vec<&[f32]> = Vec::new();
        for row in segment_one.iter().take(80) {
            batch.push(row.as_slice());
        }
        for row in segment_two.iter().take(20) {
            batch.push(row.as_slice());
        }
        let new_rows = [
            vec![1_000.0],
            vec![1_001.0],
            vec![1_002.0],
            vec![1_003.0],
            vec![1_004.0],
        ];
        for row in &new_rows {
            batch.push(row.as_slice());
        }
        let published = store.put_batch(&batch).expect("reuse");
        assert_eq!(published.new_objects, 5);
        assert_eq!(store.object_count(), 155);
        let (whole, _, direct, _) = take_read_account();
        assert_eq!((whole, direct), (2, 0));
        assert_eq!(
            fs::read(dir.join("s00000001.vfsg")).expect("same1"),
            kept_one
        );
        assert_eq!(
            fs::read(dir.join("s00000002.vfsg")).expect("same2"),
            kept_two
        );
        assert!(dir.join("s00000003.vfsg").exists());
        assert!(!dir.join("s00000004.vfsg").exists());
        drop(store);
        let mut store = ObjectStore::open(&dir, 1).expect("reopen");
        assert_eq!(store.object_count(), 155);
        assert_eq!(
            store.get_direct(&early).expect("early again"),
            segment_one[10].as_slice()
        );
        assert_eq!(
            store.get_direct(&late).expect("late again"),
            segment_two[10].as_slice()
        );
        for row in segment_one
            .iter()
            .chain(segment_two.iter())
            .chain(&new_rows)
        {
            let id = ContentId::from_components(row).expect("id");
            assert_eq!(store.get_direct(&id).expect("bits"), row.as_slice());
        }
        let mut known: Vec<&[f32]> = Vec::new();
        for row in segment_one
            .iter()
            .chain(segment_two.iter())
            .chain(&new_rows)
        {
            known.push(row.as_slice());
        }
        let _ = take_read_account();
        let idle = store.put_batch(&known).expect("known");
        assert!(!idle.created_segment);
        assert_eq!(store.object_count(), 155);
        let (whole, _, _, _) = take_read_account();
        assert_eq!(whole, 3);
        assert!(!dir.join("s00000004.vfsg").exists());
        let _ = fs::remove_dir_all(dir);
    }
}
