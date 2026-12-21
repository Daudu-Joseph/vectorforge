//! Experimental compressed search prepared from VectorForge's real stores.
//!
//! A generation owns a TurboVec copy plus stable ContentId slots. A snapshot
//! binds one verified manifest and its mask to that generation. Extending a
//! generation clones its serialized index before appending, so old snapshots
//! remain immutable; this copies compressed bytes and is not physical sharing.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::segment_cache::ValidatedSegmentCache;
use sha2::{Digest, Sha256};
use turbovec::TurboQuantIndex;
use vectorforge::{
    Collection, ContentId, Error as VectorError, Hit, Metric, StorageError, VersionStore,
};

const BIT_WIDTH: usize = 4;
const MIN_UPSTREAM_NORM: f32 = 1.0e-10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnsupportedReason {
    Metric,
    Dimension,
    CoordinateMagnitude,
    SmallNorm,
    QueryMagnitude,
    SmallQueryNorm,
    UpstreamRejected,
}

#[derive(Debug)]
pub enum StoredSearchError {
    Storage(StorageError),
    Vector(VectorError),
    Turbo(String),
    EmptyVersionSet,
    DuplicateVersion,
    IncompatibleGeneration,
    ContentNotInGeneration,
    StaleMask,
    InvalidCandidateBudget,
    MissingCachedPayload,
    MissingValidatedSegmentCache,
    SegmentCacheStoreMismatch,
    DerivedIndexIo,
    DerivedIndexCorrupt,
    DerivedIndexConflict,
}

impl From<StorageError> for StoredSearchError {
    fn from(value: StorageError) -> Self {
        Self::Storage(value)
    }
}

impl From<VectorError> for StoredSearchError {
    fn from(value: VectorError) -> Self {
        Self::Vector(value)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchPolicy {
    GlobalThenFilter,
    MaskedOneShot,
    AdaptiveMasked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PayloadSource {
    GroupedObjectStore,
    DirectObjectStore,
    PreparedUniqueCache,
    ValidatedSegmentCache,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchCompletion {
    Approximate,
    Expanded,
    ExactFallback,
    Empty,
}

#[derive(Clone, Debug, Default)]
pub struct SearchEvidence {
    pub completion: Option<SearchCompletion>,
    pub candidate_count: usize,
    pub expansion_attempts: usize,
    pub payloads_read: usize,
    pub unique_scores: usize,
    pub payload_retrieval_ns: u128,
    pub exact_scoring_and_expansion_ns: u128,
    pub end_to_end_ns: u128,
    pub fallback_reason: Option<UnsupportedReason>,
}

#[derive(Debug)]
pub struct SearchOutcome {
    pub hits: Vec<Hit>,
    pub evidence: SearchEvidence,
}

/// Untimed diagnostic data for comparing approximate candidate selection.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SearchTrace {
    pub candidate_slots: Vec<usize>,
    pub approximate_score_bits: Vec<u32>,
}

struct IndexGeneration {
    id: [u8; 32],
    dimension: usize,
    metric: Metric,
    bit_width: usize,
    calibrated: bool,
    content_by_slot: Vec<ContentId>,
    slot_by_content: HashMap<ContentId, usize>,
    index: Option<TurboQuantIndex>,
    unsupported: Option<UnsupportedReason>,
    encoding_operations: usize,
    copied_compressed_bytes: usize,
    serialized_bytes: usize,
}

/// Immutable compressed generation shared by prepared version snapshots.
#[derive(Clone)]
pub struct SharedIndexGeneration {
    inner: Arc<IndexGeneration>,
}

/// Result of opening a rebuildable derived generation.
pub enum DerivedOpen {
    Loaded(SharedIndexGeneration),
    Rebuilt {
        generation: SharedIndexGeneration,
        reason: StoredSearchError,
    },
}

impl SharedIndexGeneration {
    /// Search a loaded derived generation, or run explicit exact historical search.
    /// A caller that rejects a missing or corrupt derived file passes `None`.
    pub fn search_or_exact(
        generation: Option<&Self>,
        store: &VersionStore,
        version: &str,
        query: &[f32],
        k: usize,
        candidate_budget: usize,
    ) -> Result<SearchOutcome, StoredSearchError> {
        if let Some(generation) = generation {
            return generation.snapshot(store, version, false)?.search(
                query,
                k,
                candidate_budget,
                SearchPolicy::AdaptiveMasked,
                PayloadSource::DirectObjectStore,
            );
        }
        let started = Instant::now();
        let hits = store.search_version(version, query, k)?;
        Ok(SearchOutcome {
            hits,
            evidence: SearchEvidence {
                completion: Some(SearchCompletion::ExactFallback),
                end_to_end_ns: started.elapsed().as_nanos(),
                ..SearchEvidence::default()
            },
        })
    }

    /// Use a valid derived generation, or rebuild from canonical manifests.
    /// The reason remains visible so callers can measure the rebuild path.
    pub fn open_or_rebuild(
        path: impl AsRef<Path>,
        store: &VersionStore,
        versions: &[&str],
    ) -> Result<DerivedOpen, StoredSearchError> {
        match Self::load_derived(path, store, versions) {
            Ok(generation) => Ok(DerivedOpen::Loaded(generation)),
            Err(
                reason @ (StoredSearchError::DerivedIndexIo
                | StoredSearchError::DerivedIndexCorrupt
                | StoredSearchError::IncompatibleGeneration),
            ) => Ok(DerivedOpen::Rebuilt {
                generation: Self::build(store, versions)?,
                reason,
            }),
            Err(error) => Err(error),
        }
    }
    /// Persist a rebuildable compressed generation as an immutable derived file.
    pub fn save_derived(&self, path: impl AsRef<Path>) -> Result<(), StoredSearchError> {
        let index = self
            .inner
            .index
            .as_ref()
            .ok_or(StoredSearchError::IncompatibleGeneration)?;
        let turbo = index.to_bytes();
        let total = 104usize
            .checked_add(
                self.inner
                    .content_by_slot
                    .len()
                    .checked_mul(32)
                    .ok_or(StoredSearchError::DerivedIndexCorrupt)?,
            )
            .and_then(|size| size.checked_add(turbo.len()))
            .and_then(|size| size.checked_add(32))
            .ok_or(StoredSearchError::DerivedIndexCorrupt)?;
        if total > 2 * 1024 * 1024 * 1024 {
            return Err(StoredSearchError::DerivedIndexCorrupt);
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(total)
            .map_err(|_| StoredSearchError::DerivedIndexCorrupt)?;
        bytes.extend_from_slice(b"VFCI");
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&(self.inner.dimension as u64).to_le_bytes());
        bytes.push(metric_tag(self.inner.metric));
        bytes.push(self.inner.bit_width as u8);
        bytes.extend_from_slice(TURBOVEC_REVISION.as_bytes());
        bytes.extend_from_slice(&self.inner.id);
        bytes.extend_from_slice(&(self.inner.content_by_slot.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(turbo.len() as u64).to_le_bytes());
        for content in &self.inner.content_by_slot {
            bytes.extend_from_slice(content.as_bytes());
        }
        bytes.extend_from_slice(&turbo);
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        bytes.extend_from_slice(&digest);
        let path = path.as_ref();
        let parent = path.parent().ok_or(StoredSearchError::DerivedIndexIo)?;
        fs::create_dir_all(parent).map_err(|_| StoredSearchError::DerivedIndexIo)?;
        if path.exists() {
            let existing = fs::read(path).map_err(|_| StoredSearchError::DerivedIndexIo)?;
            if existing == bytes {
                return Ok(());
            }
            return Err(StoredSearchError::DerivedIndexConflict);
        }
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let temp = path.with_extension(format!("tmp-{}-{nonce}", std::process::id()));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .map_err(|_| StoredSearchError::DerivedIndexIo)?;
        file.write_all(&bytes)
            .and_then(|_| file.sync_all())
            .map_err(|_| StoredSearchError::DerivedIndexIo)?;
        drop(file);
        // A hard link creates the final name atomically without replacing an
        // existing generation, including one published by another writer.
        if fs::hard_link(&temp, path).is_err() {
            if path.exists() {
                let existing = fs::read(path).map_err(|_| StoredSearchError::DerivedIndexIo)?;
                if existing == bytes {
                    let _ = fs::remove_file(&temp);
                    return Ok(());
                }
                return Err(StoredSearchError::DerivedIndexConflict);
            }
            return Err(StoredSearchError::DerivedIndexIo);
        }
        let _ = fs::remove_file(&temp);
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
        Ok(())
    }

    /// Load and validate a persisted generation against current canonical manifests.
    pub fn load_derived(
        path: impl AsRef<Path>,
        store: &VersionStore,
        versions: &[&str],
    ) -> Result<Self, StoredSearchError> {
        const HEADER: usize = 4 + 2 + 8 + 1 + 1 + 40 + 32 + 8 + 8;
        const MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;
        let mut file = File::open(path).map_err(|_| StoredSearchError::DerivedIndexIo)?;
        let len = usize::try_from(
            file.metadata()
                .map_err(|_| StoredSearchError::DerivedIndexIo)?
                .len(),
        )
        .map_err(|_| StoredSearchError::DerivedIndexCorrupt)?;
        if !(HEADER + 32..=MAX_BYTES).contains(&len) {
            return Err(StoredSearchError::DerivedIndexCorrupt);
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|_| StoredSearchError::DerivedIndexCorrupt)?;
        file.read_to_end(&mut bytes)
            .map_err(|_| StoredSearchError::DerivedIndexIo)?;
        if bytes.len() != len
            || &bytes[..4] != b"VFCI"
            || u16::from_le_bytes([bytes[4], bytes[5]]) != 1
        {
            return Err(StoredSearchError::DerivedIndexCorrupt);
        }
        let payload_end = len - 32;
        if Sha256::digest(&bytes[..payload_end]).as_slice() != &bytes[payload_end..] {
            return Err(StoredSearchError::DerivedIndexCorrupt);
        }
        let dimension = usize::try_from(u64::from_le_bytes(
            bytes[6..14]
                .try_into()
                .map_err(|_| StoredSearchError::DerivedIndexCorrupt)?,
        ))
        .map_err(|_| StoredSearchError::DerivedIndexCorrupt)?;
        let metric = match bytes[14] {
            1 => Metric::Dot,
            2 => Metric::Cosine,
            3 => Metric::SquaredEuclidean,
            _ => return Err(StoredSearchError::DerivedIndexCorrupt),
        };
        let bit_width = bytes[15] as usize;
        if bit_width != BIT_WIDTH || &bytes[16..56] != TURBOVEC_REVISION.as_bytes() {
            return Err(StoredSearchError::IncompatibleGeneration);
        }
        let mut generation_id = [0u8; 32];
        generation_id.copy_from_slice(&bytes[56..88]);
        let count = usize::try_from(u64::from_le_bytes(
            bytes[88..96]
                .try_into()
                .map_err(|_| StoredSearchError::DerivedIndexCorrupt)?,
        ))
        .map_err(|_| StoredSearchError::DerivedIndexCorrupt)?;
        let turbo_len = usize::try_from(u64::from_le_bytes(
            bytes[96..104]
                .try_into()
                .map_err(|_| StoredSearchError::DerivedIndexCorrupt)?,
        ))
        .map_err(|_| StoredSearchError::DerivedIndexCorrupt)?;
        let map_end = HEADER
            .checked_add(
                count
                    .checked_mul(32)
                    .ok_or(StoredSearchError::DerivedIndexCorrupt)?,
            )
            .ok_or(StoredSearchError::DerivedIndexCorrupt)?;
        if map_end.checked_add(turbo_len) != Some(payload_end) {
            return Err(StoredSearchError::DerivedIndexCorrupt);
        }
        if versions.is_empty() {
            return Err(StoredSearchError::EmptyVersionSet);
        }
        let mut names = HashSet::new();
        let mut content_by_slot = Vec::new();
        let mut slot_by_content = HashMap::new();
        for name in versions {
            if !names.insert(*name) {
                return Err(StoredSearchError::DuplicateVersion);
            }
            let manifest = store.get_manifest(name)?;
            if manifest.dimension() != dimension
                || manifest.metric() != metric
                || store.objects().dimension() != dimension
            {
                return Err(StoredSearchError::IncompatibleGeneration);
            }
            for record in manifest.records() {
                if let std::collections::hash_map::Entry::Vacant(entry) =
                    slot_by_content.entry(record.content_id)
                {
                    entry.insert(content_by_slot.len());
                    content_by_slot.push(record.content_id);
                }
            }
        }
        let mut identity = Sha256::new();
        identity.update(b"VectorForge Phase8C compressed generation v1\0");
        identity.update((dimension as u64).to_le_bytes());
        identity.update([metric_tag(metric), BIT_WIDTH as u8, 0]);
        identity.update(TURBOVEC_REVISION.as_bytes());
        for content in &content_by_slot {
            identity.update(content.as_bytes());
        }
        let expected_id: [u8; 32] = identity.finalize().into();
        if expected_id != generation_id || content_by_slot.len() != count {
            return Err(StoredSearchError::IncompatibleGeneration);
        }
        for (i, id) in content_by_slot.iter().enumerate() {
            if id.as_bytes().as_slice() != &bytes[HEADER + i * 32..HEADER + (i + 1) * 32] {
                return Err(StoredSearchError::DerivedIndexCorrupt);
            }
        }
        let turbo = TurboQuantIndex::from_bytes(&bytes[map_end..payload_end])
            .map_err(|_| StoredSearchError::DerivedIndexCorrupt)?;
        if turbo.len() != count
            || turbo.dim_opt() != Some(dimension)
            || turbo.bit_width() != BIT_WIDTH
        {
            return Err(StoredSearchError::DerivedIndexCorrupt);
        }
        Ok(Self {
            inner: Arc::new(IndexGeneration {
                id: generation_id,
                dimension,
                metric,
                bit_width,
                calibrated: false,
                content_by_slot,
                slot_by_content,
                index: Some(turbo),
                unsupported: None,
                encoding_operations: 0,
                copied_compressed_bytes: 0,
                serialized_bytes: turbo_len,
            }),
        })
    }

    /// Build one index over unique payloads named by `versions`.
    pub fn build(store: &VersionStore, versions: &[&str]) -> Result<Self, StoredSearchError> {
        Self::build_inner(store, versions, None)
    }

    /// Clone a compatible generation through TurboVec's validated byte
    /// round-trip, then encode only content IDs not already in its slot map.
    pub fn extend(
        store: &VersionStore,
        earlier: &Self,
        versions: &[&str],
    ) -> Result<Self, StoredSearchError> {
        Self::build_inner(store, versions, Some(earlier))
    }

    fn build_inner(
        store: &VersionStore,
        versions: &[&str],
        earlier: Option<&Self>,
    ) -> Result<Self, StoredSearchError> {
        if versions.is_empty() {
            return Err(StoredSearchError::EmptyVersionSet);
        }
        let mut seen_names = HashSet::new();
        let mut manifests = Vec::new();
        manifests
            .try_reserve_exact(versions.len())
            .map_err(|_| StoredSearchError::Vector(VectorError::Capacity))?;
        for name in versions {
            if !seen_names.insert(*name) {
                return Err(StoredSearchError::DuplicateVersion);
            }
            manifests.push((*name, store.get_manifest(name)?));
        }

        let dimension = manifests[0].1.dimension();
        let metric = manifests[0].1.metric();
        if dimension != store.objects().dimension()
            || manifests.iter().any(|(_, manifest)| {
                manifest.dimension() != dimension || manifest.metric() != metric
            })
        {
            return Err(StoredSearchError::IncompatibleGeneration);
        }

        let mut content_by_slot = Vec::new();
        let mut slot_by_content = HashMap::new();
        if let Some(previous) = earlier {
            if previous.inner.dimension != dimension
                || previous.inner.metric != metric
                || previous.inner.bit_width != BIT_WIDTH
                || previous.inner.calibrated
                || previous.inner.index.is_none()
            {
                return Err(StoredSearchError::IncompatibleGeneration);
            }
            content_by_slot = previous.inner.content_by_slot.clone();
            slot_by_content = previous.inner.slot_by_content.clone();
        }

        let mut new_contents = Vec::new();
        for (_, manifest) in &manifests {
            for record in manifest.records() {
                if !slot_by_content.contains_key(&record.content_id) {
                    let slot = content_by_slot.len();
                    content_by_slot
                        .try_reserve(1)
                        .map_err(|_| StoredSearchError::Vector(VectorError::Capacity))?;
                    slot_by_content
                        .try_reserve(1)
                        .map_err(|_| StoredSearchError::Vector(VectorError::Capacity))?;
                    new_contents
                        .try_reserve(1)
                        .map_err(|_| StoredSearchError::Vector(VectorError::Capacity))?;
                    slot_by_content.insert(record.content_id, slot);
                    content_by_slot.push(record.content_id);
                    new_contents.push(record.content_id);
                }
            }
        }

        let unsupported = if metric != Metric::Dot {
            Some(UnsupportedReason::Metric)
        } else if dimension == 0 || dimension % 8 != 0 || dimension > turbovec::MAX_DIM {
            Some(UnsupportedReason::Dimension)
        } else {
            None
        };

        let mut index = None;
        let mut encoding_operations = 0;
        let mut copied_compressed_bytes = 0;
        let mut unsupported = unsupported;
        if unsupported.is_none() {
            let mut vectors = store.objects().read_payloads(&new_contents)?;
            if vectors.iter().any(|vector| {
                vector
                    .iter()
                    .any(|value| !value.is_finite() || value.abs() >= 1.0e16)
            }) {
                unsupported = Some(UnsupportedReason::CoordinateMagnitude);
            } else if vectors.iter().any(|vector| {
                vector.iter().map(|value| value * value).sum::<f32>().sqrt() <= MIN_UPSTREAM_NORM
            }) {
                unsupported = Some(UnsupportedReason::SmallNorm);
            } else {
                let mut turbo = if let Some(previous) = earlier {
                    let bytes = previous
                        .inner
                        .index
                        .as_ref()
                        .ok_or(StoredSearchError::IncompatibleGeneration)?
                        .to_bytes();
                    copied_compressed_bytes = bytes.len();
                    TurboQuantIndex::from_bytes(&bytes)
                        .map_err(|error| StoredSearchError::Turbo(error.to_string()))?
                } else {
                    TurboQuantIndex::new(dimension, BIT_WIDTH)
                        .map_err(|error| StoredSearchError::Turbo(format!("{error:?}")))?
                };
                let mut flat = Vec::new();
                let component_count = new_contents
                    .len()
                    .checked_mul(dimension)
                    .ok_or(StoredSearchError::Vector(VectorError::Capacity))?;
                flat.try_reserve_exact(component_count)
                    .map_err(|_| StoredSearchError::Vector(VectorError::Capacity))?;
                for vector in &vectors {
                    flat.extend_from_slice(vector);
                }
                if !flat.is_empty() {
                    if turbo.add_2d(&flat, dimension).is_err() {
                        unsupported = Some(UnsupportedReason::UpstreamRejected);
                    } else {
                        encoding_operations = new_contents.len();
                    }
                }
                if unsupported.is_none() {
                    turbo.prepare();
                    index = Some(turbo);
                }
                flat.clear();
                vectors.clear();
            }
        }

        let mut hasher = Sha256::new();
        hasher.update(b"VectorForge Phase8C compressed generation v1\0");
        hasher.update((dimension as u64).to_le_bytes());
        hasher.update([metric_tag(metric), BIT_WIDTH as u8, 0]); // 0 = uncalibrated.
        hasher.update(TURBOVEC_REVISION.as_bytes());
        for content in &content_by_slot {
            hasher.update(content.as_bytes());
        }
        let id: [u8; 32] = hasher.finalize().into();
        let serialized_bytes = index.as_ref().map_or(0, |index| index.serialized_len());

        Ok(Self {
            inner: Arc::new(IndexGeneration {
                id,
                dimension,
                metric,
                bit_width: BIT_WIDTH,
                calibrated: false,
                content_by_slot,
                slot_by_content,
                index,
                unsupported,
                encoding_operations,
                copied_compressed_bytes,
                serialized_bytes,
            }),
        })
    }

    /// Prepare one stored manifest and bind its exact membership mask to this
    /// generation. Setting `retain_unique_payloads` keeps one f32 copy per
    /// unique ContentId for a payload-cache comparison.
    pub fn snapshot<'a>(
        &self,
        store: &'a VersionStore,
        name: &str,
        retain_unique_payloads: bool,
    ) -> Result<PreparedSnapshot<'a>, StoredSearchError> {
        let manifest = store.get_manifest(name)?;
        if manifest.dimension() != self.inner.dimension || manifest.metric() != self.inner.metric {
            return Err(StoredSearchError::IncompatibleGeneration);
        }
        let mut manifest_bytes = Vec::new();
        manifest_bytes
            .try_reserve_exact(manifest.encoded_len())
            .map_err(|_| StoredSearchError::Vector(VectorError::Capacity))?;
        manifest.encode(&mut manifest_bytes)?;
        let manifest_identity: [u8; 32] = Sha256::digest(&manifest_bytes).into();

        let mut logical_to_content = Vec::new();
        logical_to_content
            .try_reserve_exact(manifest.len())
            .map_err(|_| StoredSearchError::Vector(VectorError::Capacity))?;
        let mut logical_ids_by_content: HashMap<ContentId, Vec<u64>> = HashMap::new();
        let mut unique_contents = Vec::new();
        let mut mask = vec![false; self.inner.content_by_slot.len()];
        for record in manifest.records() {
            logical_to_content.push((record.id, record.content_id));
            let Some(&slot) = self.inner.slot_by_content.get(&record.content_id) else {
                return Err(StoredSearchError::ContentNotInGeneration);
            };
            let Some(visible) = mask.get_mut(slot) else {
                return Err(StoredSearchError::ContentNotInGeneration);
            };
            *visible = true;
            let ids = logical_ids_by_content.entry(record.content_id).or_default();
            if ids.is_empty() {
                unique_contents.push(record.content_id);
            }
            ids.push(record.id);
        }

        let cached_payloads = if retain_unique_payloads && !unique_contents.is_empty() {
            let payloads = store.objects().read_payloads(&unique_contents)?;
            Some(unique_contents.iter().copied().zip(payloads).collect())
        } else {
            None
        };

        Ok(PreparedSnapshot {
            store,
            name: name.to_string(),
            manifest_identity,
            generation: self.inner.clone(),
            mask_generation: self.inner.id,
            dimension: manifest.dimension(),
            metric: manifest.metric(),
            logical_to_content,
            unique_contents,
            logical_ids_by_content,
            membership_mask: mask,
            cached_payloads,
            validated_segment_cache: None,
        })
    }

    pub fn id(&self) -> [u8; 32] {
        self.inner.id
    }

    pub fn unique_content_count(&self) -> usize {
        self.inner.content_by_slot.len()
    }

    pub fn encoding_operations(&self) -> usize {
        self.inner.encoding_operations
    }

    pub fn copied_compressed_bytes(&self) -> usize {
        self.inner.copied_compressed_bytes
    }

    pub fn serialized_bytes(&self) -> usize {
        self.inner.serialized_bytes
    }
}

const TURBOVEC_REVISION: &str = "c3b043b992290ff223b903046af7f6683768241c";

/// Immutable view of one real VectorForge named manifest and a generation.
pub struct PreparedSnapshot<'a> {
    store: &'a VersionStore,
    name: String,
    manifest_identity: [u8; 32],
    generation: Arc<IndexGeneration>,
    mask_generation: [u8; 32],
    dimension: usize,
    metric: Metric,
    logical_to_content: Vec<(u64, ContentId)>,
    unique_contents: Vec<ContentId>,
    logical_ids_by_content: HashMap<ContentId, Vec<u64>>,
    membership_mask: Vec<bool>,
    cached_payloads: Option<HashMap<ContentId, Vec<f32>>>,
    validated_segment_cache: Option<Arc<ValidatedSegmentCache<'a>>>,
}

impl<'a> PreparedSnapshot<'a> {
    /// Resolve a logical hit to its physical candidate slot for untimed diagnostics.
    pub fn diagnostic_slot_for_logical_id(&self, logical_id: u64) -> Option<usize> {
        let content = self
            .logical_to_content
            .iter()
            .find_map(|(id, content)| (*id == logical_id).then_some(content))?;
        self.generation.slot_by_content.get(content).copied()
    }

    /// Check whether a traced slot belongs to this historical snapshot.
    pub fn diagnostic_slot_is_visible(&self, slot: usize) -> bool {
        self.membership_mask.get(slot).copied().unwrap_or(false)
    }

    pub fn version_name(&self) -> &str {
        &self.name
    }

    pub fn manifest_identity(&self) -> [u8; 32] {
        self.manifest_identity
    }

    pub fn generation_id(&self) -> [u8; 32] {
        self.generation.id
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    pub fn logical_count(&self) -> usize {
        self.logical_to_content.len()
    }

    pub fn unique_content_count(&self) -> usize {
        self.unique_contents.len()
    }

    pub fn mask_bytes(&self) -> usize {
        self.membership_mask.capacity() * std::mem::size_of::<bool>()
    }

    pub fn logical_mapping_bytes(&self) -> usize {
        // Payload bytes are reported separately. Hash-table bucket arrays,
        // allocator metadata and per-entry Vec headers are not estimated.
        let logical_pairs = self
            .logical_to_content
            .capacity()
            .saturating_mul(std::mem::size_of::<(u64, ContentId)>());
        let content_ids = self
            .unique_contents
            .capacity()
            .saturating_mul(std::mem::size_of::<ContentId>());
        let mask = self
            .membership_mask
            .capacity()
            .saturating_mul(std::mem::size_of::<bool>());
        let logical_id_slots = self
            .logical_ids_by_content
            .values()
            .map(|ids| ids.capacity().saturating_mul(std::mem::size_of::<u64>()))
            .fold(0usize, usize::saturating_add);
        logical_pairs
            .saturating_add(content_ids)
            .saturating_add(mask)
            .saturating_add(logical_id_slots)
    }

    pub fn cached_payload_bytes(&self) -> usize {
        self.cached_payloads.as_ref().map_or(0, |rows| {
            rows.values()
                .map(|row| row.capacity() * std::mem::size_of::<f32>())
                .sum()
        })
    }

    /// Attach a bounded segment cache tied to this snapshot's ObjectStore.
    pub fn with_validated_segment_cache(
        mut self,
        cache: Arc<ValidatedSegmentCache<'a>>,
    ) -> Result<Self, StoredSearchError> {
        if !cache.belongs_to(self.store.objects()) {
            return Err(StoredSearchError::SegmentCacheStoreMismatch);
        }
        self.validated_segment_cache = Some(cache);
        Ok(self)
    }

    /// Load this snapshot's unique payload segments into its attached cache.
    /// Returns the elapsed preparation time; bounded caches may evict segments
    /// while warming and report that through their cache statistics.
    pub fn warm_validated_segments(&self) -> Result<u128, StoredSearchError> {
        let cache = self
            .validated_segment_cache
            .as_ref()
            .ok_or(StoredSearchError::MissingValidatedSegmentCache)?;
        let started = Instant::now();
        let _ = cache.read_payloads(&self.unique_contents)?;
        Ok(started.elapsed().as_nanos())
    }

    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        candidate_budget: usize,
        policy: SearchPolicy,
        payload_source: PayloadSource,
    ) -> Result<SearchOutcome, StoredSearchError> {
        self.search_impl(query, k, candidate_budget, policy, payload_source, None)
    }

    /// Diagnostic search. Records candidate slots only when explicitly called.
    pub fn search_traced(
        &self,
        query: &[f32],
        k: usize,
        candidate_budget: usize,
        policy: SearchPolicy,
        payload_source: PayloadSource,
        trace: &mut SearchTrace,
    ) -> Result<SearchOutcome, StoredSearchError> {
        trace.candidate_slots.clear();
        trace.approximate_score_bits.clear();
        self.search_impl(
            query,
            k,
            candidate_budget,
            policy,
            payload_source,
            Some(trace),
        )
    }

    fn search_impl(
        &self,
        query: &[f32],
        k: usize,
        candidate_budget: usize,
        policy: SearchPolicy,
        payload_source: PayloadSource,
        mut trace: Option<&mut SearchTrace>,
    ) -> Result<SearchOutcome, StoredSearchError> {
        let started = Instant::now();
        validate_query(self.dimension, self.metric, query, k)?;
        if candidate_budget == 0 {
            return Err(StoredSearchError::InvalidCandidateBudget);
        }
        if self.mask_generation != self.generation.id
            || self.membership_mask.len() != self.generation.content_by_slot.len()
        {
            return Err(StoredSearchError::StaleMask);
        }
        let wanted = k.min(self.logical_to_content.len());
        if wanted == 0 {
            return Ok(SearchOutcome {
                hits: Vec::new(),
                evidence: SearchEvidence {
                    completion: Some(SearchCompletion::Empty),
                    end_to_end_ns: started.elapsed().as_nanos(),
                    ..SearchEvidence::default()
                },
            });
        }

        let unsupported_query = if query.iter().any(|value| value.abs() >= 1.0e16) {
            Some(UnsupportedReason::QueryMagnitude)
        } else if query.iter().map(|value| value * value).sum::<f32>().sqrt() <= MIN_UPSTREAM_NORM {
            Some(UnsupportedReason::SmallQueryNorm)
        } else {
            None
        };
        if self.generation.unsupported.is_some() || unsupported_query.is_some() {
            let reason = self.generation.unsupported.or(unsupported_query);
            let mut evidence = SearchEvidence {
                fallback_reason: reason,
                ..SearchEvidence::default()
            };
            let hits = self.exact_fallback(query, k, &mut evidence)?;
            evidence.completion = Some(SearchCompletion::ExactFallback);
            evidence.end_to_end_ns = started.elapsed().as_nanos();
            return Ok(SearchOutcome { hits, evidence });
        }

        let visible_unique = self.unique_contents.len();
        if visible_unique == 0 {
            return Ok(SearchOutcome {
                hits: Vec::new(),
                evidence: SearchEvidence {
                    completion: Some(SearchCompletion::Empty),
                    end_to_end_ns: started.elapsed().as_nanos(),
                    ..SearchEvidence::default()
                },
            });
        }
        let index = self
            .generation
            .index
            .as_ref()
            .ok_or(StoredSearchError::StaleMask)?;
        let mut budget = candidate_budget.min(match policy {
            SearchPolicy::GlobalThenFilter => self.generation.content_by_slot.len(),
            SearchPolicy::MaskedOneShot | SearchPolicy::AdaptiveMasked => visible_unique,
        });
        budget = budget.max(1);
        let mut evidence = SearchEvidence::default();
        loop {
            evidence.expansion_attempts += 1;
            let result = match policy {
                SearchPolicy::GlobalThenFilter => index.try_search_with_mask(query, budget, None),
                SearchPolicy::MaskedOneShot | SearchPolicy::AdaptiveMasked => {
                    index.try_search_with_mask(query, budget, Some(&self.membership_mask))
                }
            }
            .map_err(|error| StoredSearchError::Turbo(error.to_string()))?;
            let mut slots = Vec::new();
            slots
                .try_reserve_exact(result.k)
                .map_err(|_| StoredSearchError::Vector(VectorError::Capacity))?;
            for &raw_slot in result.indices.iter().take(result.k) {
                let slot = usize::try_from(raw_slot)
                    .map_err(|_| StoredSearchError::Turbo("negative candidate slot".into()))?;
                if slot >= self.generation.content_by_slot.len() {
                    return Err(StoredSearchError::ContentNotInGeneration);
                }
                if policy == SearchPolicy::GlobalThenFilter && !self.membership_mask[slot] {
                    continue;
                }
                slots.push(slot);
            }
            evidence.candidate_count = slots.len();
            if let Some(trace) = trace.as_deref_mut() {
                trace.candidate_slots.extend_from_slice(&slots);
                trace.approximate_score_bits.extend(
                    result
                        .scores
                        .iter()
                        .take(result.k)
                        .zip(result.indices.iter().take(result.k))
                        .filter_map(|(score, raw_slot)| {
                            usize::try_from(*raw_slot)
                                .ok()
                                .and_then(|slot| slots.contains(&slot).then_some(score.to_bits()))
                        }),
                );
            }
            let contents: Vec<_> = slots
                .iter()
                .map(|&slot| self.generation.content_by_slot[slot])
                .collect();
            let retrieval_start = Instant::now();
            let payloads = self.read_selected_payloads(&contents, payload_source)?;
            evidence.payload_retrieval_ns += retrieval_start.elapsed().as_nanos();
            evidence.payloads_read += payloads.len();
            let exact_start = Instant::now();
            let hits = self.rerank_and_expand(query, k, &contents, payloads)?;
            evidence.exact_scoring_and_expansion_ns += exact_start.elapsed().as_nanos();
            evidence.unique_scores += contents.len();

            if policy != SearchPolicy::AdaptiveMasked {
                if slots.len() == visible_unique
                    && slots_cover_membership(&slots, &self.membership_mask)
                {
                    let hits = self.exact_fallback(query, k, &mut evidence)?;
                    evidence.completion = Some(SearchCompletion::ExactFallback);
                    evidence.end_to_end_ns = started.elapsed().as_nanos();
                    return Ok(SearchOutcome { hits, evidence });
                }
                evidence.completion = Some(SearchCompletion::Approximate);
                evidence.end_to_end_ns = started.elapsed().as_nanos();
                return Ok(SearchOutcome { hits, evidence });
            }

            if budget >= visible_unique || slots_cover_membership(&slots, &self.membership_mask) {
                let hits = self.exact_fallback(query, k, &mut evidence)?;
                evidence.completion = Some(SearchCompletion::ExactFallback);
                evidence.end_to_end_ns = started.elapsed().as_nanos();
                return Ok(SearchOutcome { hits, evidence });
            }
            if hits.len() >= wanted {
                evidence.completion = Some(if evidence.expansion_attempts == 1 {
                    SearchCompletion::Approximate
                } else {
                    SearchCompletion::Expanded
                });
                evidence.end_to_end_ns = started.elapsed().as_nanos();
                return Ok(SearchOutcome { hits, evidence });
            }
            let next = budget.saturating_mul(2).max(budget.saturating_add(1));
            budget = next.min(visible_unique);
        }
    }

    fn read_selected_payloads(
        &self,
        contents: &[ContentId],
        source: PayloadSource,
    ) -> Result<Vec<Vec<f32>>, StoredSearchError> {
        match source {
            PayloadSource::GroupedObjectStore => {
                Ok(self.store.objects().read_payloads(contents)?)
            }
            PayloadSource::DirectObjectStore => contents
                .iter()
                .map(|content| self.store.objects().get_direct(content).map_err(Into::into))
                .collect(),
            PayloadSource::PreparedUniqueCache => {
                let Some(cache) = &self.cached_payloads else {
                    return Err(StoredSearchError::MissingCachedPayload);
                };
                contents
                    .iter()
                    .map(|content| {
                        cache
                            .get(content)
                            .cloned()
                            .ok_or(StoredSearchError::MissingCachedPayload)
                    })
                    .collect()
            }
            PayloadSource::ValidatedSegmentCache => self
                .validated_segment_cache
                .as_ref()
                .ok_or(StoredSearchError::MissingValidatedSegmentCache)?
                .read_payloads(contents)
                .map_err(Into::into),
        }
    }

    fn rerank_and_expand(
        &self,
        query: &[f32],
        k: usize,
        contents: &[ContentId],
        payloads: Vec<Vec<f32>>,
    ) -> Result<Vec<Hit>, StoredSearchError> {
        if contents.is_empty() {
            return Ok(Vec::new());
        }
        let mut collection = Collection::new(self.dimension, self.metric)?;
        for (slot, payload) in payloads.into_iter().enumerate() {
            let id = u64::try_from(slot).map_err(|_| VectorError::Capacity)?;
            collection.insert(id, &payload)?;
        }
        let scores = collection.search(query, contents.len())?;
        let mut hits = Vec::new();
        for score in scores {
            let slot = usize::try_from(score.id).map_err(|_| VectorError::Capacity)?;
            let content = *contents
                .get(slot)
                .ok_or(StoredSearchError::ContentNotInGeneration)?;
            let ids = self
                .logical_ids_by_content
                .get(&content)
                .ok_or(StoredSearchError::ContentNotInGeneration)?;
            for &id in ids {
                hits.push(Hit {
                    id,
                    score: score.score,
                });
            }
        }
        hits.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then(left.id.cmp(&right.id))
        });
        hits.truncate(k);
        Ok(hits)
    }

    fn exact_fallback(
        &self,
        query: &[f32],
        k: usize,
        evidence: &mut SearchEvidence,
    ) -> Result<Vec<Hit>, StoredSearchError> {
        let start = Instant::now();
        let payloads = self.store.objects().read_payloads(&self.unique_contents)?;
        evidence.payload_retrieval_ns += start.elapsed().as_nanos();
        evidence.payloads_read += payloads.len();
        let exact_start = Instant::now();
        let hits = self.rerank_and_expand(query, k, &self.unique_contents, payloads)?;
        evidence.exact_scoring_and_expansion_ns += exact_start.elapsed().as_nanos();
        evidence.unique_scores += self.unique_contents.len();
        Ok(hits)
    }
}

fn validate_query(
    dimension: usize,
    metric: Metric,
    query: &[f32],
    k: usize,
) -> Result<(), StoredSearchError> {
    let empty = Collection::new(dimension, metric)?;
    empty.search(query, k)?;
    Ok(())
}

fn slots_cover_membership(slots: &[usize], mask: &[bool]) -> bool {
    let mut seen = vec![false; mask.len()];
    for &slot in slots {
        if let Some(entry) = seen.get_mut(slot) {
            *entry = true;
        } else {
            return false;
        }
    }
    mask.iter()
        .zip(seen)
        .all(|(&wanted, found)| wanted == found)
}

fn metric_tag(metric: Metric) -> u8 {
    match metric {
        Metric::Dot => 1,
        Metric::Cosine => 2,
        Metric::SquaredEuclidean => 3,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DerivedOpen, PayloadSource, SearchCompletion, SearchPolicy, SearchTrace,
        SharedIndexGeneration, StoredSearchError, UnsupportedReason,
    };
    use crate::segment_cache::ValidatedSegmentCache;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use vectorforge::{
        ContentId, Error as VectorError, LogicalRecord, Manifest, Metric, VersionStore,
    };

    type VersionRows = Vec<(u64, Vec<f32>)>;
    type VersionFixture = Vec<(&'static str, Metric, VersionRows)>;

    struct Fixture {
        path: PathBuf,
        store: VersionStore,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn fixture(dimension: usize, versions: VersionFixture) -> Fixture {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::var_os("VECTORFORGE_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        fs::create_dir_all(&root).expect("test root");
        let path = root.join(format!(
            "vectorforge-phase8c-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).expect("store root");
        let mut store = VersionStore::open(&path, dimension).expect("open store");
        for (name, metric, rows) in versions {
            let payloads: Vec<&[f32]> = rows.iter().map(|(_, vector)| vector.as_slice()).collect();
            store
                .objects_mut()
                .put_batch(&payloads)
                .expect("store payloads");
            let records = rows
                .iter()
                .map(|(id, vector)| LogicalRecord {
                    id: *id,
                    content_id: ContentId::from_components(vector).expect("content id"),
                })
                .collect();
            let manifest =
                Manifest::try_from_records(dimension, metric, records).expect("manifest");
            store
                .publish_version(name, &manifest)
                .expect("publish version");
        }
        Fixture { path, store }
    }

    fn row(first: f32, second: f32) -> Vec<f32> {
        vec![first, second, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    #[test]
    fn derived_generation_reopens_without_encoding_and_rejects_corruption() {
        if let Ok(mode) = std::env::var("VECTORFORGE_PHASE8D_CHILD_MODE") {
            let store_path = std::env::var_os("VECTORFORGE_PHASE8D_STORE").expect("child store");
            let derived_path =
                std::env::var_os("VECTORFORGE_PHASE8D_DERIVED").expect("child derived");
            let store = VersionStore::open(store_path, 8).expect("child open");
            let generation =
                SharedIndexGeneration::build(&store, &["v1", "v2"]).expect("child build");
            if mode == "before" {
                let temp = PathBuf::from(&derived_path).with_extension("tmp-child");
                generation
                    .save_derived(temp)
                    .expect("child temp publication");
                std::process::abort();
            }
            generation
                .save_derived(derived_path)
                .expect("child publication");
            std::process::abort();
        }
        let data = fixture(
            8,
            vec![
                (
                    "v1",
                    Metric::Dot,
                    vec![(1, row(1.0, 0.0)), (2, row(0.0, 1.0))],
                ),
                (
                    "v2",
                    Metric::Dot,
                    vec![(1, row(1.0, 0.0)), (3, row(0.5, 0.5))],
                ),
            ],
        );
        let generation = SharedIndexGeneration::build(&data.store, &["v1", "v2"]).expect("build");
        let generation_id = generation.id();
        let path = data.path.join("derived").join("generation.vfci");
        generation.save_derived(&path).expect("save");
        generation
            .save_derived(&path)
            .expect("reuse identical derived file");
        let original = fs::read(&path).expect("read original derived");
        fs::write(path.with_extension("tmp-interrupted"), &original[..16]).expect("orphan temp");
        let reopened_store = VersionStore::open(&data.path, 8).expect("reopen store");
        let reopened = SharedIndexGeneration::load_derived(&path, &reopened_store, &["v1", "v2"])
            .expect("load");
        assert_eq!(reopened.encoding_operations(), 0);
        assert_eq!(reopened.id(), generation.id());
        for version in ["v1", "v2"] {
            for budget in [200, 500] {
                let mut fresh_trace = SearchTrace::default();
                let mut reopened_trace = SearchTrace::default();
                let query = row(1.0, 0.0);
                let fresh_hits = generation
                    .snapshot(&data.store, version, false)
                    .expect("fresh snapshot")
                    .search_traced(
                        &query,
                        2,
                        budget,
                        SearchPolicy::AdaptiveMasked,
                        PayloadSource::DirectObjectStore,
                        &mut fresh_trace,
                    )
                    .expect("fresh trace")
                    .hits;
                let reopened_hits = reopened
                    .snapshot(&reopened_store, version, false)
                    .expect("reopened trace")
                    .search_traced(
                        &query,
                        2,
                        budget,
                        SearchPolicy::AdaptiveMasked,
                        PayloadSource::DirectObjectStore,
                        &mut reopened_trace,
                    )
                    .expect("reopened trace")
                    .hits;
                assert_eq!(fresh_trace, reopened_trace);
                assert_eq!(hit_bits(&fresh_hits), hit_bits(&reopened_hits));
                assert_eq!(
                    hit_bits(&reopened_hits),
                    exact(&reopened_store, version, &query, 2)
                );
            }
        }
        for version in ["v1", "v2"] {
            let query = row(1.0, 0.0);
            let snapshot = reopened
                .snapshot(&reopened_store, version, false)
                .expect("snapshot");
            let hits = snapshot
                .search(
                    &query,
                    2,
                    2,
                    SearchPolicy::AdaptiveMasked,
                    PayloadSource::DirectObjectStore,
                )
                .expect("search")
                .hits;
            assert_eq!(hit_bits(&hits), exact(&reopened_store, version, &query, 2));
        }
        assert!(matches!(
            SharedIndexGeneration::load_derived(&path, &reopened_store, &["v2"]),
            Err(StoredSearchError::IncompatibleGeneration)
        ));
        let mut bytes = original.clone();
        bytes[16] ^= 1;
        fs::write(&path, bytes).expect("corrupt derived");
        assert!(matches!(
            SharedIndexGeneration::load_derived(&path, &reopened_store, &["v1", "v2"]),
            Err(StoredSearchError::DerivedIndexCorrupt)
        ));
        let recovered =
            SharedIndexGeneration::open_or_rebuild(&path, &reopened_store, &["v1", "v2"])
                .expect("rebuild corrupt derived");
        assert!(matches!(
            recovered,
            DerivedOpen::Rebuilt {
                reason: StoredSearchError::DerivedIndexCorrupt,
                ..
            }
        ));
        let recovered_generation = match recovered {
            DerivedOpen::Rebuilt { generation, .. } => generation,
            DerivedOpen::Loaded(_) => unreachable!(),
        };
        let recovered_hits = recovered_generation
            .snapshot(&reopened_store, "v2", false)
            .expect("recovered snapshot")
            .search(
                &row(1.0, 0.0),
                2,
                200,
                SearchPolicy::AdaptiveMasked,
                PayloadSource::DirectObjectStore,
            )
            .expect("recovered search")
            .hits;
        assert_eq!(
            hit_bits(&recovered_hits),
            exact(&reopened_store, "v2", &row(1.0, 0.0), 2)
        );
        fs::write(&path, &original[..original.len() - 1]).expect("truncate derived");
        assert!(matches!(
            SharedIndexGeneration::load_derived(&path, &reopened_store, &["v1", "v2"]),
            Err(StoredSearchError::DerivedIndexCorrupt)
        ));
        let missing = data.path.join("derived").join("missing.vfci");
        assert!(matches!(
            SharedIndexGeneration::load_derived(&missing, &reopened_store, &["v1", "v2"]),
            Err(StoredSearchError::DerivedIndexIo)
        ));
        let recovered =
            SharedIndexGeneration::open_or_rebuild(&missing, &reopened_store, &["v1", "v2"])
                .expect("rebuild missing derived index");
        assert!(
            matches!(recovered, DerivedOpen::Rebuilt { generation, reason: StoredSearchError::DerivedIndexIo }
            if generation.id() == generation_id && generation.encoding_operations() > 0)
        );
        let executable = std::env::current_exe().expect("test executable");
        let crash_path = data.path.join("derived").join("crash.vfci");
        let child_common = |mode: &str, child_path: &Path| {
            std::process::Command::new(&executable)
                .args(["--exact", "stored::tests::derived_generation_reopens_without_encoding_and_rejects_corruption", "--nocapture"])
                .env("VECTORFORGE_PHASE8D_CHILD_MODE", mode)
                .env("VECTORFORGE_PHASE8D_STORE", &data.path)
                .env("VECTORFORGE_PHASE8D_DERIVED", child_path)
                .output()
                .expect("spawn recovery child")
        };
        let before = child_common("before", &crash_path);
        assert!(!before.status.success());
        assert!(!crash_path.exists());
        assert!(crash_path.with_extension("tmp-child").exists());
        assert_eq!(exact(&reopened_store, "v1", &row(1.0, 0.0), 2).len(), 2);
        let after = child_common("after", &crash_path);
        assert!(!after.status.success());
        let after_generation =
            SharedIndexGeneration::load_derived(&crash_path, &data.store, &["v1", "v2"])
                .expect("load after crash");
        assert_eq!(after_generation.encoding_operations(), 0);
        let query = row(1.0, 0.0);
        let fallback =
            SharedIndexGeneration::search_or_exact(None, &reopened_store, "v1", &query, 2, 200)
                .expect("explicit exact fallback");
        assert_eq!(
            fallback.evidence.completion,
            Some(SearchCompletion::ExactFallback)
        );
        assert_eq!(
            hit_bits(&fallback.hits),
            exact(&reopened_store, "v1", &query, 2)
        );
    }

    fn hit_bits(hits: &[vectorforge::Hit]) -> Vec<(u64, u64)> {
        hits.iter()
            .map(|hit| (hit.id, hit.score.to_bits()))
            .collect()
    }

    fn exact(store: &VersionStore, name: &str, query: &[f32], k: usize) -> Vec<(u64, u64)> {
        hit_bits(&store.search_version(name, query, k).expect("exact oracle"))
    }

    fn strict_recall(actual: &[vectorforge::Hit], truth: &[(u64, u64)], k: usize) -> f64 {
        let wanted = k.min(truth.len());
        if wanted == 0 {
            return 1.0;
        }
        let found = actual
            .iter()
            .take(wanted)
            .filter(|hit| truth.iter().take(wanted).any(|(id, _)| *id == hit.id))
            .count();
        found as f64 / wanted as f64
    }

    fn tie_aware_recall(actual: &[vectorforge::Hit], truth: &[(u64, u64)], k: usize) -> f64 {
        let wanted = k.min(truth.len());
        if wanted == 0 {
            return 1.0;
        }
        let cutoff = truth[wanted - 1].1;
        let relevant: std::collections::HashSet<_> = truth
            .iter()
            .filter_map(|&(id, bits)| {
                let score = f64::from_bits(bits);
                (score >= f64::from_bits(cutoff)).then_some(id)
            })
            .collect();
        let found = actual
            .iter()
            .take(wanted)
            .filter(|hit| relevant.contains(&hit.id))
            .count();
        (found as f64 / wanted as f64).min(1.0)
    }

    #[test]
    fn stored_manifests_drive_masks_starvation_duplicates_and_exact_fallback() {
        let a = row(1.0, 0.0);
        let b = row(1.0, -0.0);
        let c = row(0.5, 0.0);
        let d = row(-1.0, 0.0);
        assert_ne!(
            ContentId::from_components(&a).expect("a"),
            ContentId::from_components(&b).expect("signed zero")
        );
        let v1 = vec![
            (40, a.clone()),
            (2, a.clone()),
            (8, b.clone()),
            (90, c.clone()),
            (5, c.clone()),
            (7, d.clone()),
        ];
        let mut v2: Vec<_> = v1.iter().filter(|(id, _)| *id != 8).cloned().collect();
        for id in 100..164 {
            v2.push((id, row(2.0, (id - 100) as f32 * 0.0001)));
        }
        let mut v3 = vec![(1008, b), (7, d), (5, c.clone()), (40, a.clone())];
        v3.extend(v2.iter().skip(v1.len() - 1).cloned());
        let fixture = fixture(
            8,
            vec![
                ("v1", Metric::Dot, v1.clone()),
                ("v2", Metric::Dot, v2.clone()),
                ("v3", Metric::Dot, v3),
            ],
        );
        let old_manifest = fixture.store.get_manifest("v1").expect("v1");
        let later_manifest = fixture.store.get_manifest("v2").expect("v2");
        let changes = later_manifest.compare(&old_manifest).expect("compatible");
        assert_eq!(changes.unchanged(), 5);
        assert_eq!(changes.added(), 64);
        assert_eq!(changes.removed(), 1);

        let generation = SharedIndexGeneration::build(&fixture.store, &["v1", "v2", "v3"])
            .expect("shared generation");
        let old = generation
            .snapshot(&fixture.store, "v1", false)
            .expect("old snapshot");
        let v2_snapshot = generation
            .snapshot(&fixture.store, "v2", false)
            .expect("v2 snapshot");
        let v3_snapshot = generation
            .snapshot(&fixture.store, "v3", false)
            .expect("v3 snapshot");
        assert_ne!(old.manifest_identity(), v2_snapshot.manifest_identity());
        assert_eq!(old.generation_id(), v2_snapshot.generation_id());
        assert_eq!(old.unique_content_count(), 4);
        assert_eq!(generation.unique_content_count(), 68);
        assert_eq!(v2_snapshot.logical_count(), 69);
        assert!(
            !v2_snapshot
                .logical_to_content
                .iter()
                .any(|(id, _)| *id == 8)
        );
        assert!(
            v3_snapshot
                .logical_to_content
                .iter()
                .any(|(id, content)| *id == 1008
                    && *content == ContentId::from_components(&row(1.0, -0.0)).expect("b"))
        );

        let query = row(1.0, 0.0);
        let truth = exact(&fixture.store, "v1", &query, 4);
        let global = old
            .search(
                &query,
                4,
                4,
                SearchPolicy::GlobalThenFilter,
                PayloadSource::GroupedObjectStore,
            )
            .expect("global then filter");
        assert_eq!(global.hits.len(), 0);
        assert_eq!(
            global.evidence.completion,
            Some(SearchCompletion::Approximate)
        );

        let one = old
            .search(
                &query,
                4,
                1,
                SearchPolicy::MaskedOneShot,
                PayloadSource::GroupedObjectStore,
            )
            .expect("one masked candidate");
        assert!(one.hits.len() < 4);
        assert!(
            one.hits
                .iter()
                .all(|hit| v1.iter().any(|(id, _)| *id == hit.id))
        );
        assert_eq!(one.evidence.completion, Some(SearchCompletion::Approximate));

        let expanded = old
            .search(
                &query,
                3,
                1,
                SearchPolicy::AdaptiveMasked,
                PayloadSource::DirectObjectStore,
            )
            .expect("adaptive masked");
        assert_eq!(expanded.hits.len(), 3);
        assert_eq!(
            expanded.evidence.completion,
            Some(SearchCompletion::Expanded)
        );
        assert!(expanded.evidence.expansion_attempts > 1);
        assert_eq!(strict_recall(&expanded.hits, &truth, 3), 1.0);
        assert_eq!(tie_aware_recall(&expanded.hits, &truth, 3), 1.0);

        let all = old
            .search(
                &query,
                100,
                1,
                SearchPolicy::AdaptiveMasked,
                PayloadSource::GroupedObjectStore,
            )
            .expect("exhaustive fallback");
        assert_eq!(all.hits.len(), 6);
        assert_eq!(
            hit_bits(&all.hits),
            exact(&fixture.store, "v1", &query, 100)
        );
        assert_eq!(
            all.evidence.completion,
            Some(SearchCompletion::ExactFallback)
        );
        assert_eq!(all.evidence.fallback_reason, None);
        assert!(all.evidence.expansion_attempts <= 3); // ceil(log2(4)) + 1.

        let version_only =
            SharedIndexGeneration::build(&fixture.store, &["v1"]).expect("independent generation");
        let independent = version_only
            .snapshot(&fixture.store, "v1", false)
            .expect("independent snapshot")
            .search(
                &query,
                100,
                4,
                SearchPolicy::MaskedOneShot,
                PayloadSource::PreparedUniqueCache,
            );
        assert!(matches!(
            independent,
            Err(StoredSearchError::MissingCachedPayload)
        ));
        let cached = version_only
            .snapshot(&fixture.store, "v1", true)
            .expect("cached snapshot");
        let cached_all = cached
            .search(
                &query,
                100,
                4,
                SearchPolicy::MaskedOneShot,
                PayloadSource::PreparedUniqueCache,
            )
            .expect("cached retrieval");
        assert_eq!(hit_bits(&cached_all.hits), hit_bits(&all.hits));
        assert_eq!(cached.cached_payload_bytes(), 4 * 8 * 4);
        assert_eq!(
            cached_all.evidence.completion,
            Some(SearchCompletion::ExactFallback)
        );

        let v1_after = fixture
            .store
            .search_version("v1", &query, 100)
            .expect("historical v1 remains");
        assert_eq!(hit_bits(&v1_after), hit_bits(&all.hits));
    }

    #[test]
    fn incremental_generation_reuses_encoding_and_keeps_old_readers_immutable() {
        let v1: Vec<_> = (0..20u64)
            .map(|id| (id, row(id as f32 + 1.0, (id as f32 + 1.0) * 0.01)))
            .collect();
        let mut v2: Vec<_> = v1.iter().rev().cloned().collect();
        v2.iter_mut()
            .find(|(id, _)| *id == 18)
            .expect("replace row")
            .1 = row(99.0, 0.25);
        let fixture = fixture(
            8,
            vec![
                ("v1", Metric::Dot, v1.clone()),
                ("v2", Metric::Dot, v2.clone()),
            ],
        );
        let changes = fixture
            .store
            .get_manifest("v2")
            .expect("v2")
            .compare(&fixture.store.get_manifest("v1").expect("v1"))
            .expect("compare");
        assert_eq!(changes.unchanged(), 19);
        assert_eq!(changes.modified(), 1);
        assert_eq!(changes.moved_rows(), 20);

        let first = SharedIndexGeneration::build(&fixture.store, &["v1"]).expect("first");
        let old = first
            .snapshot(&fixture.store, "v1", false)
            .expect("old snapshot");
        let old_query = row(1.0, 0.0);
        let old_index = first.inner.index.as_ref().expect("compressed");
        let old_result = old_index
            .try_search_with_mask(&old_query, 10, Some(&[true; 20]))
            .expect("old candidates");

        let extended =
            SharedIndexGeneration::extend(&fixture.store, &first, &["v1", "v2"]).expect("extended");
        assert_eq!(extended.unique_content_count(), 21);
        assert_eq!(extended.encoding_operations(), 1);
        assert_eq!(extended.copied_compressed_bytes(), first.serialized_bytes());
        let mut old_mask = vec![true; 20];
        old_mask.push(false);
        let extended_result = extended
            .inner
            .index
            .as_ref()
            .expect("extended index")
            .try_search_with_mask(&old_query, 10, Some(&old_mask))
            .expect("extended candidates");
        assert_eq!(old_result.indices, extended_result.indices);
        assert_eq!(
            old_result
                .scores
                .iter()
                .map(|score| score.to_bits())
                .collect::<Vec<_>>(),
            extended_result
                .scores
                .iter()
                .map(|score| score.to_bits())
                .collect::<Vec<_>>()
        );

        let fresh =
            SharedIndexGeneration::build(&fixture.store, &["v1", "v2"]).expect("fresh combined");
        assert_eq!(fresh.id(), extended.id());
        assert_eq!(fresh.encoding_operations(), 21);
        assert_eq!(fresh.serialized_bytes(), extended.serialized_bytes());
        let new = extended
            .snapshot(&fixture.store, "v2", false)
            .expect("new snapshot");
        assert!(matches!(
            first.snapshot(&fixture.store, "v2", false),
            Err(StoredSearchError::ContentNotInGeneration)
        ));

        std::thread::scope(|scope| {
            let old_reader = scope.spawn(|| {
                old.search(
                    &old_query,
                    5,
                    2,
                    SearchPolicy::AdaptiveMasked,
                    PayloadSource::GroupedObjectStore,
                )
                .expect("old concurrent reader")
            });
            let new_reader = scope.spawn(|| {
                new.search(
                    &old_query,
                    5,
                    2,
                    SearchPolicy::AdaptiveMasked,
                    PayloadSource::GroupedObjectStore,
                )
                .expect("new concurrent reader")
            });
            assert_eq!(old_reader.join().expect("old join").hits.len(), 5);
            assert_eq!(new_reader.join().expect("new join").hits.len(), 5);
        });
        assert_eq!(
            hit_bits(
                &fixture
                    .store
                    .search_version("v1", &old_query, 5)
                    .expect("exact after extension")
            ),
            hit_bits(
                &old.search(
                    &old_query,
                    5,
                    2,
                    SearchPolicy::AdaptiveMasked,
                    PayloadSource::GroupedObjectStore
                )
                .expect("old after extension")
                .hits
            )
        );
    }

    #[test]
    fn concurrent_searches_with_distinct_queries_and_k_match_their_own_exact_results() {
        let rows: Vec<_> = (0..16u64)
            .map(|id| (id, row(id as f32 + 1.0, 17.0 - id as f32)))
            .collect();
        let fixture = fixture(8, vec![("v1", Metric::Dot, rows)]);
        let generation = SharedIndexGeneration::build(&fixture.store, &["v1"]).expect("gen");
        let snapshot = generation
            .snapshot(&fixture.store, "v1", true)
            .expect("cached snapshot");
        let query_a = row(1.0, 0.0);
        let query_b = row(0.0, 1.0);
        let expected_a = exact(&fixture.store, "v1", &query_a, 1);
        let expected_b = exact(&fixture.store, "v1", &query_b, 7);

        std::thread::scope(|scope| {
            let left = scope.spawn(|| {
                snapshot
                    .search(
                        &query_a,
                        1,
                        16,
                        SearchPolicy::AdaptiveMasked,
                        PayloadSource::PreparedUniqueCache,
                    )
                    .expect("query a")
            });
            let right = scope.spawn(|| {
                snapshot
                    .search(
                        &query_b,
                        7,
                        16,
                        SearchPolicy::AdaptiveMasked,
                        PayloadSource::PreparedUniqueCache,
                    )
                    .expect("query b")
            });
            let result_a = left.join().expect("join a");
            let result_b = right.join().expect("join b");
            assert_eq!(hit_bits(&result_a.hits), expected_a);
            assert_eq!(hit_bits(&result_b.hits), expected_b);
            assert_eq!(
                result_a.evidence.completion,
                Some(SearchCompletion::ExactFallback)
            );
            assert_eq!(
                result_b.evidence.completion,
                Some(SearchCompletion::ExactFallback)
            );
        });
    }

    #[test]
    fn bounded_segment_cache_evicts_and_keeps_historical_search_exact() {
        let old_rows = vec![(2, row(1.0, 0.0)), (7, row(0.0, 1.0))];
        let mut new_rows = old_rows.clone();
        new_rows.push((11, row(0.7, 0.7)));
        let fixture = fixture(
            8,
            vec![
                ("v1", Metric::Dot, old_rows.clone()),
                ("v2", Metric::Dot, new_rows.clone()),
            ],
        );
        let first_segment = fixture
            .store
            .objects()
            .read_verified_segment(1)
            .expect("verified first segment");
        let capacity = first_segment.retained_bytes();
        let cache = Arc::new(ValidatedSegmentCache::new(
            fixture.store.objects(),
            capacity,
        ));
        let old_id = ContentId::from_components(&old_rows[0].1).expect("old content id");
        let new_id = ContentId::from_components(&new_rows[2].1).expect("new content id");

        let old_payload = cache.read_payloads(&[old_id]).expect("cache old segment");
        assert_eq!(old_payload[0], old_rows[0].1);
        let new_payload = cache.read_payloads(&[new_id]).expect("cache new segment");
        assert_eq!(new_payload[0], new_rows[2].1);
        let stats = cache.stats().expect("cache stats after eviction");
        assert_eq!(stats.evictions, 1);
        assert!(stats.resident_bytes <= capacity);
        assert_eq!(stats.resident_segments, 1);

        let generation =
            SharedIndexGeneration::build(&fixture.store, &["v1", "v2"]).expect("shared generation");
        let old = generation
            .snapshot(&fixture.store, "v1", false)
            .expect("old snapshot")
            .with_validated_segment_cache(cache.clone())
            .expect("attach store cache");
        let current = generation
            .snapshot(&fixture.store, "v2", false)
            .expect("current snapshot")
            .with_validated_segment_cache(cache.clone())
            .expect("attach same store cache");
        for (name, snapshot, query, expected_k) in [
            ("v1", &old, row(1.0, 0.1), 2),
            ("v2", &current, row(0.7, 0.8), 3),
        ] {
            let expected = exact(&fixture.store, name, &query, expected_k);
            let result = snapshot
                .search(
                    &query,
                    expected_k,
                    expected_k,
                    SearchPolicy::AdaptiveMasked,
                    PayloadSource::ValidatedSegmentCache,
                )
                .expect("historical cached search");
            assert_eq!(hit_bits(&result.hits), expected);
            assert_eq!(
                result.evidence.completion,
                Some(SearchCompletion::ExactFallback)
            );
        }
        assert!(cache.stats().expect("final stats").evictions >= 1);
    }

    #[test]
    fn segment_cache_serves_verified_snapshot_after_disk_corruption_then_detects_it_after_clear() {
        use std::io::{Seek, SeekFrom, Write};

        let rows = vec![(3, row(1.0, 0.0)), (8, row(0.0, 1.0))];
        let fixture = fixture(8, vec![("v1", Metric::Dot, rows.clone())]);
        let cache = ValidatedSegmentCache::new(fixture.store.objects(), 1 << 20);
        let id = ContentId::from_components(&rows[0].1).expect("content id");
        assert_eq!(
            cache.read_payloads(&[id]).expect("cold cache")[0],
            rows[0].1
        );

        let segment_path = fixture.path.join("s00000001.vfsg");
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&segment_path)
            .expect("open segment for controlled corruption");
        let length = file.metadata().expect("segment metadata").len();
        file.seek(SeekFrom::Start(length - 1))
            .expect("seek trailer");
        let mut trailer_byte = [0u8; 1];
        std::io::Read::read_exact(&mut file, &mut trailer_byte)
            .expect("read original trailer byte");
        file.seek(SeekFrom::Start(length - 1))
            .expect("rewind trailer");
        file.write_all(&[trailer_byte[0] ^ 0xff])
            .expect("corrupt trailer byte");
        file.sync_all().expect("sync controlled corruption");

        // The cache is a snapshot of the verified bytes, not a live disk watcher.
        assert_eq!(
            cache.read_payloads(&[id]).expect("warm cache hit")[0],
            rows[0].1
        );
        assert_eq!(cache.stats().expect("cache stats").hits, 1);

        cache.clear().expect("clear cached snapshot");
        assert!(cache.read_payloads(&[id]).is_err());
    }

    #[test]
    fn concurrent_cached_historical_queries_keep_results_isolated() {
        let old_rows: Vec<_> = (0..16u64)
            .map(|id| (id, row(id as f32 + 1.0, 17.0 - id as f32)))
            .collect();
        let mut new_rows = old_rows.clone();
        new_rows[7].1 = row(99.0, 0.25);
        let fixture = fixture(
            8,
            vec![("v1", Metric::Dot, old_rows), ("v2", Metric::Dot, new_rows)],
        );
        let generation =
            SharedIndexGeneration::build(&fixture.store, &["v1", "v2"]).expect("generation");
        let cache = Arc::new(ValidatedSegmentCache::new(fixture.store.objects(), 1 << 20));
        let old = generation
            .snapshot(&fixture.store, "v1", false)
            .expect("old snapshot")
            .with_validated_segment_cache(cache.clone())
            .expect("attach old cache");
        let current = generation
            .snapshot(&fixture.store, "v2", false)
            .expect("new snapshot")
            .with_validated_segment_cache(cache)
            .expect("attach current cache");
        let query_old = row(1.0, 0.0);
        let query_new = row(0.0, 1.0);
        let expected_old = exact(&fixture.store, "v1", &query_old, 3);
        let expected_new = exact(&fixture.store, "v2", &query_new, 5);

        std::thread::scope(|scope| {
            let old_search = scope.spawn(|| {
                old.search(
                    &query_old,
                    3,
                    8,
                    SearchPolicy::AdaptiveMasked,
                    PayloadSource::ValidatedSegmentCache,
                )
                .expect("cached v1 search")
            });
            let new_search = scope.spawn(|| {
                current
                    .search(
                        &query_new,
                        5,
                        8,
                        SearchPolicy::AdaptiveMasked,
                        PayloadSource::ValidatedSegmentCache,
                    )
                    .expect("cached v2 search")
            });
            assert_eq!(
                hit_bits(&old_search.join().expect("v1 join").hits),
                expected_old
            );
            assert_eq!(
                hit_bits(&new_search.join().expect("v2 join").hits),
                expected_new
            );
        });
    }

    #[test]
    fn unsupported_inputs_fall_back_and_validation_precedence_is_preserved() {
        let cases = [
            (
                7usize,
                Metric::Dot,
                vec![1.0f32; 7],
                UnsupportedReason::Dimension,
            ),
            (8, Metric::Cosine, row(1.0, 0.0), UnsupportedReason::Metric),
            (
                8,
                Metric::Dot,
                row(1.0e20, 0.0),
                UnsupportedReason::CoordinateMagnitude,
            ),
            (8, Metric::Dot, vec![0.0; 8], UnsupportedReason::SmallNorm),
            (
                8,
                Metric::Dot,
                vec![f32::from_bits(1), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                UnsupportedReason::SmallNorm,
            ),
        ];
        for (dimension, metric, vector, reason) in cases {
            let fixture = fixture(dimension, vec![("v1", metric, vec![(7, vector.clone())])]);
            let generation =
                SharedIndexGeneration::build(&fixture.store, &["v1"]).expect("fallback generation");
            let snapshot = generation
                .snapshot(&fixture.store, "v1", false)
                .expect("fallback snapshot");
            let query = if metric == Metric::Cosine {
                row(1.0, 0.0)
            } else {
                vector.clone()
            };
            let result = snapshot
                .search(
                    &query,
                    10,
                    1,
                    SearchPolicy::AdaptiveMasked,
                    PayloadSource::GroupedObjectStore,
                )
                .expect("exact fallback");
            assert_eq!(
                result.evidence.completion,
                Some(SearchCompletion::ExactFallback)
            );
            assert_eq!(result.evidence.fallback_reason, Some(reason));
            assert_eq!(
                hit_bits(&result.hits),
                exact(&fixture.store, "v1", &query, 10)
            );
        }

        let base_fixture = fixture(8, vec![("v1", Metric::Dot, vec![(1, row(1.0, 0.0))])]);
        let generation = SharedIndexGeneration::build(&base_fixture.store, &["v1"]).expect("gen");
        let snapshot = generation
            .snapshot(&base_fixture.store, "v1", false)
            .expect("snapshot");
        let query = row(1.0, 0.0);
        assert!(matches!(
            snapshot.search(
                &[f32::NAN],
                0,
                0,
                SearchPolicy::AdaptiveMasked,
                PayloadSource::GroupedObjectStore
            ),
            Err(StoredSearchError::Vector(VectorError::EmptyK))
        ));
        assert!(matches!(
            snapshot.search(
                &query,
                1,
                0,
                SearchPolicy::AdaptiveMasked,
                PayloadSource::GroupedObjectStore
            ),
            Err(StoredSearchError::InvalidCandidateBudget)
        ));
        assert!(matches!(
            snapshot.search(
                &[f32::NAN; 8],
                1,
                1,
                SearchPolicy::AdaptiveMasked,
                PayloadSource::GroupedObjectStore
            ),
            Err(StoredSearchError::Vector(VectorError::NonFinite))
        ));
        assert_eq!(
            snapshot
                .search(
                    &[1.0e20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    1,
                    1,
                    SearchPolicy::AdaptiveMasked,
                    PayloadSource::GroupedObjectStore
                )
                .expect("large query fallback")
                .evidence
                .fallback_reason,
            Some(UnsupportedReason::QueryMagnitude)
        );
        assert_eq!(
            snapshot
                .search(
                    &[0.0; 8],
                    1,
                    1,
                    SearchPolicy::AdaptiveMasked,
                    PayloadSource::GroupedObjectStore
                )
                .expect("small query fallback")
                .evidence
                .fallback_reason,
            Some(UnsupportedReason::SmallQueryNorm)
        );

        let empty = fixture(8, vec![("empty", Metric::Dot, Vec::new())]);
        let empty_generation =
            SharedIndexGeneration::build(&empty.store, &["empty"]).expect("empty generation");
        let empty_snapshot = empty_generation
            .snapshot(&empty.store, "empty", false)
            .expect("empty snapshot");
        let outcome = empty_snapshot
            .search(
                &query,
                5,
                1,
                SearchPolicy::AdaptiveMasked,
                PayloadSource::GroupedObjectStore,
            )
            .expect("empty search");
        assert!(outcome.hits.is_empty());
        assert_eq!(outcome.evidence.completion, Some(SearchCompletion::Empty));
    }

    #[test]
    fn stale_generation_masks_are_rejected_without_poisoning_other_snapshots() {
        let fixture = fixture(8, vec![("v1", Metric::Dot, vec![(1, row(1.0, 0.0))])]);
        let generation = SharedIndexGeneration::build(&fixture.store, &["v1"]).expect("gen");
        let mut stale = generation
            .snapshot(&fixture.store, "v1", false)
            .expect("stale copy");
        stale.mask_generation = [0; 32];
        let query = row(1.0, 0.0);
        assert!(matches!(
            stale.search(
                &query,
                1,
                1,
                SearchPolicy::AdaptiveMasked,
                PayloadSource::GroupedObjectStore
            ),
            Err(StoredSearchError::StaleMask)
        ));
        let good = generation
            .snapshot(&fixture.store, "v1", false)
            .expect("good snapshot remains available");
        assert_eq!(
            hit_bits(
                &good
                    .search(
                        &query,
                        1,
                        1,
                        SearchPolicy::AdaptiveMasked,
                        PayloadSource::GroupedObjectStore
                    )
                    .expect("good search")
                    .hits
            ),
            exact(&fixture.store, "v1", &query, 1)
        );
    }
}
