//! Bounded, experimental cache of fully verified ObjectStore segments.
//!
//! The cache belongs to one borrowed ObjectStore. Cache hits serve the bytes
//! verified when that segment was loaded; they do not reread the file or
//! detect an external edit until eviction or `clear` causes a later miss.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use vectorforge::{ContentId, Error, ObjectStore, SegmentLocation, StorageError, VerifiedSegment};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentCacheStats {
    /// Segment-level lookups served from retained verified bytes.
    pub hits: u64,
    /// Segment-level lookups that required a full read and verification.
    pub misses: u64,
    /// Retained segments removed to make room for another segment.
    pub evictions: u64,
    /// Segments larger than the configured cap, verified but not retained.
    pub oversized_bypasses: u64,
    /// Full segment reads and verifications completed since construction.
    pub verified_segments: u64,
    /// Bytes read from segment files for full verification.
    pub verified_bytes: u64,
    /// Time spent reading and fully verifying segments.
    pub verification_ns: u128,
    /// Current bytes retained by the cache.
    pub resident_bytes: usize,
    /// Highest retained-byte total reached since construction.
    pub peak_resident_bytes: usize,
    /// Number of retained segments currently in the cache.
    pub resident_segments: usize,
    /// Explicit cache clears; these are not LRU evictions.
    pub clears: u64,
}

#[derive(Default)]
struct CacheState {
    segments: HashMap<u32, Arc<VerifiedSegment>>,
    lru: VecDeque<u32>,
    stats: SegmentCacheStats,
}

/// LRU cache with a byte cap for retained verified segment buffers.
///
/// The cap applies to retained segment allocations. A miss temporarily loads
/// one complete segment before insertion, and returned payload vectors are
/// separately allocated by the caller.
pub struct ValidatedSegmentCache<'store> {
    store: &'store ObjectStore,
    capacity_bytes: usize,
    state: Mutex<CacheState>,
}

impl<'store> ValidatedSegmentCache<'store> {
    pub fn new(store: &'store ObjectStore, capacity_bytes: usize) -> Self {
        Self {
            store,
            capacity_bytes,
            state: Mutex::new(CacheState::default()),
        }
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    pub(crate) fn belongs_to(&self, store: &ObjectStore) -> bool {
        std::ptr::eq(self.store, store)
    }

    /// Read payloads in request order, verifying each missing segment once.
    pub fn read_payloads(&self, ids: &[ContentId]) -> Result<Vec<Vec<f32>>, StorageError> {
        let mut grouped: BTreeMap<u32, Vec<(ContentId, SegmentLocation, usize)>> = BTreeMap::new();
        for (output_index, id) in ids.iter().copied().enumerate() {
            let Some(location) = self.store.segment_location(&id) else {
                return Err(StorageError::Io(io::Error::new(
                    io::ErrorKind::NotFound,
                    "object is not in the store",
                )));
            };
            grouped.entry(location.segment_number()).or_default().push((
                id,
                location,
                output_index,
            ));
        }

        let mut output = Vec::new();
        output
            .try_reserve_exact(ids.len())
            .map_err(|_| StorageError::Rejected(Error::Capacity))?;
        output.resize_with(ids.len(), Vec::new);

        for (segment_number, requests) in grouped {
            // Serialize cold fills so simultaneous misses do not read and hash
            // the same segment repeatedly. Arc lets warm readers release the
            // lock before copying their own payloads.
            let mut state = self.state.lock().map_err(|_| {
                StorageError::Io(io::Error::other("validated segment cache lock is poisoned"))
            })?;

            let verified = if let Some(cached) = state.segments.get(&segment_number).cloned() {
                state.stats.hits = state.stats.hits.saturating_add(1);
                state.lru.retain(|number| *number != segment_number);
                state.lru.push_back(segment_number);
                cached
            } else {
                state.stats.misses = state.stats.misses.saturating_add(1);
                let started = Instant::now();
                let segment = self.store.read_verified_segment(segment_number);
                state.stats.verification_ns = state
                    .stats
                    .verification_ns
                    .saturating_add(started.elapsed().as_nanos());
                let segment = Arc::new(segment?);
                state.stats.verified_segments = state.stats.verified_segments.saturating_add(1);
                state.stats.verified_bytes = state
                    .stats
                    .verified_bytes
                    .saturating_add(segment.file_bytes() as u64);

                let size = segment.retained_bytes();
                if size > self.capacity_bytes {
                    state.stats.oversized_bypasses =
                        state.stats.oversized_bypasses.saturating_add(1);
                    segment
                } else {
                    while state.stats.resident_bytes.saturating_add(size) > self.capacity_bytes {
                        let Some(oldest) = state.lru.pop_front() else {
                            return Err(StorageError::Rejected(Error::Capacity));
                        };
                        if let Some(evicted) = state.segments.remove(&oldest) {
                            state.stats.resident_bytes = state
                                .stats
                                .resident_bytes
                                .saturating_sub(evicted.retained_bytes());
                            state.stats.evictions = state.stats.evictions.saturating_add(1);
                        }
                    }
                    state.stats.resident_bytes = state.stats.resident_bytes.saturating_add(size);
                    state.stats.peak_resident_bytes = state
                        .stats
                        .peak_resident_bytes
                        .max(state.stats.resident_bytes);
                    state.segments.insert(segment_number, segment.clone());
                    state.lru.push_back(segment_number);
                    state.stats.resident_segments = state.segments.len();
                    segment
                }
            };
            drop(state);
            for (id, location, output_index) in requests {
                output[output_index] = verified.payload(location, &id)?;
            }
        }

        Ok(output)
    }

    pub fn stats(&self) -> Result<SegmentCacheStats, StorageError> {
        let state = self.state.lock().map_err(|_| {
            StorageError::Io(io::Error::other("validated segment cache lock is poisoned"))
        })?;
        let mut stats = state.stats;
        stats.resident_segments = state.segments.len();
        Ok(stats)
    }

    /// Drop retained verified bytes. A later miss rereads and revalidates disk.
    pub fn clear(&self) -> Result<(), StorageError> {
        let mut state = self.state.lock().map_err(|_| {
            StorageError::Io(io::Error::other("validated segment cache lock is poisoned"))
        })?;
        state.segments.clear();
        state.lru.clear();
        state.stats.resident_bytes = 0;
        state.stats.resident_segments = 0;
        state.stats.clears = state.stats.clears.saturating_add(1);
        Ok(())
    }
}
