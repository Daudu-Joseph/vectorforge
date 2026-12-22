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

//! VectorForge is an experimental vector database library.
//!
//! Scoring, an in-memory collection, and an exact scan live here.
//! The scan scores every stored row. A collection can be saved and loaded as one file.
//! Insert does not save. The scan does not approximate, and a saved file is not a
//! crash-recovery proof. [`ContentId`] names the bits of one vector.
//! [`Collection::save_packed`] stores identical payloads once in that one file.
//! Loading rebuilds separate rows. The content id is not a checksum of the
//! whole file. [`ObjectStore`] keeps those payloads in immutable segments so a
//! later batch can reuse them. A [`Manifest`] names logical records by content
//! id. [`VersionStore`] publishes a manifest under a permanent name. A later
//! name does not rewrite an earlier one. A name is not a content id.
//! [`Manifest::compare`] names added, removed, modified, and unchanged logical
//! records without reading their payloads.
//! [`VersionStore::search_version`] scans one named version.
//! [`VersionStore::prepare_version`] returns that collection so the caller
//! can scan it again without reading the segments.
//! [`hnsw::GraphLayout`] borrows one collection and assigns graph levels.
//! Its neighbour lists start empty. [`hnsw::HnswIndex::build`] fills those
//! lists. [`hnsw::HnswIndex::search`] walks that graph. [`GraphLayout`] does not.
//! The approved behaviour is specified in
//! `docs/specs/vectorforge-v0.1-draft.md`.

mod branch;
mod commit;
mod content;
pub mod hnsw;
mod manifest;
mod merge;
#[cfg(test)]
mod merge_recovery_tests;
mod packed;
mod reachability;
mod search;
mod storage;
mod store;
mod version;

#[cfg(feature = "turbovec")]
pub mod turbovec;

pub use branch::{BranchError, BranchFormatError, BranchName, BranchRef, BranchStore};
pub use commit::{
    Commit, CommitError, CommitFormatError, CommitId, CommitStore, CommitTimestamp, HistoryReport,
    ManifestId,
};
pub use content::{ContentError, ContentId};
pub use manifest::{IncompatibleManifests, LogicalRecord, Manifest, ManifestChanges, RecordChange};
pub use merge::{
    EmbeddingSpaceCompatibility, MergeCompatibility, MergeConflict, MergeConflictKind, MergeEntry,
    MergeInputs, MergePlan, MergePlanError, MergePublicationError, MergePublicationOutcome,
    MergeResolution, MergeResolutionChoice, MergeResolutionKind, MergeStatistics,
};
pub use reachability::{
    NamedVersionRoot, ReachabilityConsistency, ReachabilityError, ReachabilityReport,
    ReachabilityStorage, RootSnapshotId, SegmentReachability, SegmentReachabilityClass,
};
pub use storage::{FormatError, StorageError};
pub use store::{ObjectStore, PutBatch, SegmentLocation, VerifiedSegment};
pub use version::VersionStore;

use std::collections::HashMap;

#[cfg(all(test, feature = "turbovec"))]
thread_local! {
    static COLLECTION_SEARCH_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, feature = "turbovec"))]
pub(crate) fn reset_collection_search_calls() {
    COLLECTION_SEARCH_CALLS.with(|calls| calls.set(0));
}

#[cfg(all(test, feature = "turbovec"))]
pub(crate) fn collection_search_calls() -> usize {
    COLLECTION_SEARCH_CALLS.with(std::cell::Cell::get)
}

/// Why a score or an insert did not succeed.
///
/// Scoring two slices stops at the first failure, in this order:
///
/// 1. [`Error::ZeroDimension`] if either slice is empty.
/// 2. [`Error::DimensionMismatch`] if the lengths differ.
/// 3. [`Error::NonFinite`] if either slice contains NaN or an infinity.
///    The left slice is scanned before the right slice.
/// 4. [`Error::ZeroNorm`] from [`cosine`] only, if either Euclidean norm is zero.
///
/// [`Collection::insert`] stops at the first failure, in this order:
///
/// 1. [`Error::DimensionMismatch`] if the slice length is not the collection dimension.
///    An empty slice has length zero, so it misses a positive dimension here.
/// 2. [`Error::NonFinite`].
/// 3. [`Error::ZeroNorm`] when the metric is cosine and the magnitude is zero.
/// 4. [`Error::DuplicateId`].
/// 5. [`Error::Capacity`] if the next row would not fit in `usize`, or if
///    reserving memory is refused.
///
/// [`Collection::search`] stops at the first failure, in this order:
///
/// 1. [`Error::EmptyK`] when `k` is zero, even if the query is also invalid.
/// 2. [`Error::DimensionMismatch`], then [`Error::NonFinite`], then cosine
///    [`Error::ZeroNorm`], using the same rules as insert.
///
/// An empty slice has no components. A zero-norm vector has components whose
/// magnitude is zero. Those are different conditions.
///
/// A zero vector is a valid input for the dot product and for squared Euclidean
/// distance. `f64` accumulation is finite precision, not real-number arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// At least one slice has length zero.
    ZeroDimension,
    /// For two slices, `left` and `right` are the slice lengths.
    /// For insert and search, `left` is the slice length and `right` is the collection dimension.
    DimensionMismatch { left: usize, right: usize },
    /// A component is NaN or infinite.
    NonFinite,
    /// Cosine is undefined because a vector has Euclidean norm zero.
    ZeroNorm,
    /// This id is already stored. The new vector was not inserted.
    DuplicateId,
    /// The next row would not fit in `usize`, or the standard library refused
    /// to reserve memory. A process abort from the global allocator is not
    /// reported as this error.
    Capacity,
    /// Search was asked for zero hits.
    EmptyK,
    /// `efSearch` is zero, above the supported cap, or smaller than the number of hits this call may return.
    InvalidEf,
    /// A constructed graph failed an internal check while answering a query.
    Graph,
}

/// How a collection ranks vectors. One collection keeps one metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    /// Higher is nearer.
    Dot,
    /// Higher is nearer. A zero magnitude is rejected on insert.
    Cosine,
    /// Lower is nearer. The score is the squared distance, not the root.
    SquaredEuclidean,
}

/// Element counts for the collection buffers. These are not a process working set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollectionStorage {
    pub component_len: usize,
    pub component_capacity: usize,
    pub id_len: usize,
    pub id_capacity: usize,
    /// Entries in the id map.
    pub id_map_len: usize,
    /// Hash-map bucket count. This is not a byte size.
    pub id_map_buckets: usize,
}

impl CollectionStorage {
    pub fn component_bytes_len(self) -> u64 {
        self.component_len as u64 * 4
    }

    pub fn component_bytes_capacity(self) -> u64 {
        self.component_capacity as u64 * 4
    }

    pub fn id_bytes_len(self) -> u64 {
        self.id_len as u64 * 8
    }

    pub fn id_bytes_capacity(self) -> u64 {
        self.id_capacity as u64 * 8
    }
}

/// One identifier and the score of that stored vector.
///
/// The score stays in `f64`. The physical row is not part of the hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub id: u64,
    pub score: f64,
}

/// An in-memory set of vectors with one dimension and one metric.
///
/// The caller keeps their slice. The collection copies the components into a
/// private row-major buffer. Row positions stay private. Logical ids stay
/// independent of those positions. [`Collection::search`] reads that buffer
/// and does not change it.
///
/// Invariants, after every successful call: dimension is greater than zero;
/// `components.len() == ids.len() * dimension`; every stored value is finite;
/// cosine rows have nonzero magnitude; every id appears once and maps to its
/// row; `ids` and `components` share that row order.
pub struct Collection {
    dimension: usize,
    metric: Metric,
    components: Vec<f32>,
    ids: Vec<u64>,
    rows: HashMap<u64, usize>,
}

impl Collection {
    /// An empty collection. No vector storage is reserved yet.
    pub fn new(dimension: usize, metric: Metric) -> Result<Self, Error> {
        if dimension == 0 {
            return Err(Error::ZeroDimension);
        }
        Ok(Self {
            dimension,
            metric,
            components: Vec::new(),
            ids: Vec::new(),
            rows: HashMap::new(),
        })
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Length and allocated capacity of the component buffer, the id list, and the id map.
    ///
    /// Component and id sizes are element counts. Map capacity is the bucket count, not a byte size.
    pub fn storage(&self) -> CollectionStorage {
        CollectionStorage {
            component_len: self.components.len(),
            component_capacity: self.components.capacity(),
            id_len: self.ids.len(),
            id_capacity: self.ids.capacity(),
            id_map_len: self.rows.len(),
            id_map_buckets: self.rows.capacity(),
        }
    }

    /// Logical id at a row. Row 0 is the first successful insert.
    pub(crate) fn id_at(&self, row: usize) -> Option<u64> {
        self.ids.get(row).copied()
    }

    /// Borrow one stored row by its stable physical position.
    ///
    /// The position is valid only while this collection is unchanged. It is
    /// primarily useful to a derived index that has already verified the
    /// collection's row count and content identities.
    pub fn row_at(&self, row: usize) -> Option<&[f32]> {
        let start = row.checked_mul(self.dimension)?;
        let end = start.checked_add(self.dimension)?;
        self.components.get(start..end)
    }

    /// Borrow the stored vector for a logical id.
    pub fn vector(&self, id: u64) -> Option<&[f32]> {
        self.rows.get(&id).copied().and_then(|row| self.row_at(row))
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Logical ids in insertion order, each borrowed with its stored row.
    pub fn rows(&self) -> impl Iterator<Item = (u64, &[f32])> {
        let dimension = self.dimension;
        self.ids.iter().enumerate().map(move |(row, id)| {
            let start = row * dimension;
            (*id, &self.components[start..start + dimension])
        })
    }

    /// Copy `vector` under `id`.
    ///
    /// Logical contents change only after validation and a successful reserve.
    /// A refused reserve may still increase capacity. It does not add a row.
    pub fn insert(&mut self, id: u64, vector: &[f32]) -> Result<(), Error> {
        if vector.len() != self.dimension {
            return Err(Error::DimensionMismatch {
                left: vector.len(),
                right: self.dimension,
            });
        }
        if vector.iter().any(|component| !component.is_finite()) {
            return Err(Error::NonFinite);
        }
        if self.metric == Metric::Cosine && euclidean_norm(vector) == 0.0 {
            return Err(Error::ZeroNorm);
        }
        if self.rows.contains_key(&id) {
            return Err(Error::DuplicateId);
        }
        let next_rows = self.ids.len().checked_add(1).ok_or(Error::Capacity)?;
        let next_components = checked_component_len(next_rows, self.dimension)?;
        self.components
            .try_reserve(self.dimension)
            .map_err(|_| Error::Capacity)?;
        self.ids.try_reserve(1).map_err(|_| Error::Capacity)?;
        self.rows.try_reserve(1).map_err(|_| Error::Capacity)?;

        let row = self.ids.len();
        self.components.extend_from_slice(vector);
        self.ids.push(id);
        self.rows.insert(id, row);
        debug_assert_eq!(self.components.len(), next_components);
        debug_assert_eq!(self.rows.get(&id), Some(&row));
        Ok(())
    }

    /// Score every stored row and return at most `k` hits.
    ///
    /// # Examples
    ///
    /// ```
    /// use vectorforge::{Collection, Metric};
    ///
    /// let mut collection = Collection::new(2, Metric::Dot).unwrap();
    /// collection.insert(101, &[1.0, 2.0]).unwrap();
    /// collection.insert(102, &[3.0, 4.0]).unwrap();
    /// collection.insert(103, &[5.0, 6.0]).unwrap();
    /// let results = collection.search(&[1.0, 1.0], 2).unwrap();
    /// assert_eq!(results[0].id, 103);
    /// assert_eq!(results[0].score, 11.0);
    /// assert_eq!(results[1].id, 102);
    /// assert_eq!(results[1].score, 7.0);
    /// ```
    ///
    /// `k` is checked before the query. A valid query on an empty collection
    /// returns no hits. Each score comes from [`dot`], [`cosine`], or
    /// [`squared_euclidean`], which check the query again. That second pass
    /// keeps one numeric path.
    ///
    /// The hit list reserves one record per stored row, not per requested `k`.
    /// That `try_reserve` is the reservation reported as [`Error::Capacity`].
    /// [`slice::sort_by`] is the stable sort. Any temporary buffer it allocates
    /// is inside the standard library and is not returned as [`Error::Capacity`].
    /// The comparator is a total order, so an in-place unstable sort could be
    /// compared later. This scan keeps the stable sort.
    /// Truncation shortens the length and keeps the hit list's spare capacity.
    /// A product of two finite `f32` values, widened to `f64`, is finite.
    /// A non-finite score is [`Error::NonFinite`] and is not clamped or sorted.
    /// `+0` and `-0` compare equal. The smaller id then comes first.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<Hit>, Error> {
        #[cfg(all(test, feature = "turbovec"))]
        COLLECTION_SEARCH_CALLS.with(|calls| calls.set(calls.get() + 1));
        search::SearchBackend::Exact(self).search(query, k)
    }

    pub(crate) fn search_exact(&self, query: &[f32], k: usize) -> Result<Vec<Hit>, Error> {
        if k == 0 {
            return Err(Error::EmptyK);
        }
        if query.len() != self.dimension {
            return Err(Error::DimensionMismatch {
                left: query.len(),
                right: self.dimension,
            });
        }
        if query.iter().any(|component| !component.is_finite()) {
            return Err(Error::NonFinite);
        }
        if self.metric == Metric::Cosine && euclidean_norm(query) == 0.0 {
            return Err(Error::ZeroNorm);
        }
        if self.ids.is_empty() {
            return Ok(Vec::new());
        }

        let mut hits = Vec::new();
        hits.try_reserve(self.ids.len())
            .map_err(|_| Error::Capacity)?;
        for (id, row) in self
            .ids
            .iter()
            .zip(self.components.chunks_exact(self.dimension))
        {
            let score = score_pair(self.metric, query, row)?;
            hits.push(Hit { id: *id, score });
        }
        debug_assert_eq!(hits.len(), self.ids.len());
        hits.sort_by(|left, right| {
            cmp_nearer(self.metric, left, right)
                .expect("score_pair rejects a non-finite score before sorting")
        });
        hits.truncate(k.min(hits.len()));
        Ok(hits)
    }
}

/// Dot product of two borrowed vectors.
///
/// Each component is widened to `f64` before it is multiplied. The sum stays in `f64`.
pub fn dot(left: &[f32], right: &[f32]) -> Result<f64, Error> {
    validate(left, right)?;
    Ok(dot_sequential(left, right))
}

/// Squared Euclidean distance of two borrowed vectors.
///
/// Each component is widened to `f64` before the subtraction. The square and the
/// sum stay in `f64`. The square root is not taken: for nonnegative scores it
/// does not change which vector is nearer, and it is extra work. The square
/// root of a finite, nonnegative `f64` does not overflow.
pub fn squared_euclidean(left: &[f32], right: &[f32]) -> Result<f64, Error> {
    validate(left, right)?;
    Ok(squared_sequential(left, right))
}

/// Cosine similarity of two borrowed vectors.
///
/// The dot product and both norms use `f64`. A zero norm is [`Error::ZeroNorm`],
/// not a score. Negative similarity is a successful result.
pub fn cosine(left: &[f32], right: &[f32]) -> Result<f64, Error> {
    let dot_product = dot(left, right)?;
    let left_norm = euclidean_norm(left);
    let right_norm = euclidean_norm(right);
    if left_norm == 0.0 || right_norm == 0.0 {
        return Err(Error::ZeroNorm);
    }
    Ok(dot_product / (left_norm * right_norm))
}

/// Score two slices that [`Collection::insert`] or [`hnsw::HnswIndex::search`] already checked.
///
/// The sum walks left to right in `f64`, the same order as [`dot`], [`cosine`],
/// and [`squared_euclidean`]. A second finite scan of every component is not repeated.
pub(crate) fn cosine_from_norms(
    left: &[f32],
    right: &[f32],
    left_norm: f64,
    right_norm: f64,
) -> Result<f64, Error> {
    if left_norm == 0.0 || right_norm == 0.0 {
        return Err(Error::ZeroNorm);
    }
    let score = dot_sequential(left, right) / (left_norm * right_norm);
    if !score.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(score)
}

pub(crate) fn score_stored(metric: Metric, left: &[f32], right: &[f32]) -> Result<f64, Error> {
    debug_assert_eq!(left.len(), right.len());
    debug_assert!(!left.is_empty());
    let score = match metric {
        Metric::Dot => dot_sequential(left, right),
        Metric::SquaredEuclidean => squared_sequential(left, right),
        Metric::Cosine => {
            let product = dot_sequential(left, right);
            let left_norm = euclidean_norm(left);
            let right_norm = euclidean_norm(right);
            if left_norm == 0.0 || right_norm == 0.0 {
                return Err(Error::ZeroNorm);
            }
            product / (left_norm * right_norm)
        }
    };
    if !score.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(score)
}

fn dot_sequential(left: &[f32], right: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for (&left_component, &right_component) in left.iter().zip(right.iter()) {
        sum += f64::from(left_component) * f64::from(right_component);
    }
    sum
}

fn squared_sequential(left: &[f32], right: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for (&left_component, &right_component) in left.iter().zip(right.iter()) {
        let difference = f64::from(left_component) - f64::from(right_component);
        sum += difference * difference;
    }
    sum
}

fn validate(left: &[f32], right: &[f32]) -> Result<(), Error> {
    if left.is_empty() || right.is_empty() {
        return Err(Error::ZeroDimension);
    }
    if left.len() != right.len() {
        return Err(Error::DimensionMismatch {
            left: left.len(),
            right: right.len(),
        });
    }
    if left
        .iter()
        .chain(right.iter())
        .any(|component| !component.is_finite())
    {
        return Err(Error::NonFinite);
    }
    Ok(())
}

fn checked_component_len(rows: usize, dimension: usize) -> Result<usize, Error> {
    rows.checked_mul(dimension).ok_or(Error::Capacity)
}

/// Score one stored row with the collection's metric.
///
/// [`dot`], [`cosine`], and [`squared_euclidean`] validate both slices on every
/// call. A later graph query rejects a bad query once, before it walks
/// neighbours. This function still checks the stored row. [`navigation_cost`]
/// [`navigation_cost`] and [`cmp_nearer`] reject a non-finite score in every
/// build. They do not check vector shape again.
pub(crate) fn score_pair(metric: Metric, query: &[f32], stored: &[f32]) -> Result<f64, Error> {
    let score = match metric {
        Metric::Dot => dot(query, stored)?,
        Metric::Cosine => cosine(query, stored)?,
        Metric::SquaredEuclidean => squared_euclidean(query, stored)?,
    };
    if !score.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(score)
}

/// Lower-is-better cost of a public score.
///
/// Dot product and cosine negate the score. Squared Euclidean distance keeps
/// it. Negation reverses which finite score is nearer and leaves `+0` equal
/// to `-0`. [`Hit::score`] stays the original value. Inner product is not a
/// distance: the cost may be negative, and a vector need not outrank a longer
/// vector in its own direction. Squared Euclidean distance keeps Euclidean
/// neighbour order. It is not required to obey the triangle inequality.
pub(crate) fn navigation_cost(metric: Metric, score: f64) -> Result<f64, Error> {
    if !score.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(match metric {
        Metric::Dot | Metric::Cosine => -score,
        Metric::SquaredEuclidean => score,
    })
}

/// Nearer candidate first. Equal costs, including `+0` and `-0`, use the smaller id.
///
/// A non-finite score is [`Error::NonFinite`] in every build, so it cannot be
/// inserted into an ordered candidate list. [`Collection::search`] only sorts
/// scores that [`score_pair`] has already accepted.
pub(crate) fn cmp_nearer(
    metric: Metric,
    left: &Hit,
    right: &Hit,
) -> Result<std::cmp::Ordering, Error> {
    let left_cost = navigation_cost(metric, left.score)?;
    let right_cost = navigation_cost(metric, right.score)?;
    let by_cost = if left_cost == right_cost {
        std::cmp::Ordering::Equal
    } else {
        left_cost
            .partial_cmp(&right_cost)
            .expect("a finite cost has an order")
    };
    Ok(by_cost.then(left.id.cmp(&right.id)))
}

pub(crate) fn euclidean_norm(vector: &[f32]) -> f64 {
    let mut sum_of_squares = 0.0f64;
    for component in vector {
        let widened = f64::from(*component);
        sum_of_squares += widened * widened;
    }
    sum_of_squares.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Absolute band for cosine results that are not exact binary values.
    /// Short f64 sums land well inside this band. A wrong formula does not.
    const COSINE_ABS_TOLERANCE: f64 = 1e-12;

    fn assert_cosine_near(actual: f64, expected: f64) {
        let difference = (actual - expected).abs();
        assert!(
            difference <= COSINE_ABS_TOLERANCE,
            "cosine {actual} is not within {COSINE_ABS_TOLERANCE} of {expected}"
        );
    }

    #[test]
    fn dot_of_one_two_and_three_four_is_eleven() {
        assert_eq!(dot(&[1.0, 2.0], &[3.0, 4.0]), Ok(11.0));
    }

    #[test]
    fn stored_score_matches_the_public_score_on_valid_vectors() {
        let left = [1.0f32, -0.0, 2.5];
        let right = [3.0, 4.0, -1.0];
        assert_eq!(score_stored(Metric::Dot, &left, &right), dot(&left, &right));
        assert_eq!(
            score_stored(Metric::SquaredEuclidean, &left, &right),
            squared_euclidean(&left, &right)
        );
        assert_eq!(
            score_stored(Metric::Cosine, &left, &right),
            cosine(&left, &right)
        );
        assert_eq!(dot(&[f32::NAN], &[1.0]), Err(Error::NonFinite));
    }

    #[test]
    fn dot_of_a_vector_with_itself_is_the_sum_of_squares() {
        assert_eq!(dot(&[3.0, 4.0], &[3.0, 4.0]), Ok(25.0));
    }

    #[test]
    fn dot_accepts_negative_components() {
        assert_eq!(dot(&[-1.0, 2.0], &[3.0, -4.0]), Ok(-11.0));
    }

    #[test]
    fn dot_of_perpendicular_vectors_is_zero() {
        assert_eq!(dot(&[1.0, 0.0], &[0.0, 5.0]), Ok(0.0));
    }

    #[test]
    fn dot_accepts_zero_vectors() {
        assert_eq!(dot(&[0.0, 0.0], &[1.0, 2.0]), Ok(0.0));
        assert_eq!(dot(&[0.0, 0.0], &[0.0, 0.0]), Ok(0.0));
    }

    #[test]
    fn dot_of_one_component_is_the_product() {
        assert_eq!(dot(&[4.0], &[5.0]), Ok(20.0));
    }

    #[test]
    fn dot_treats_negative_zero_as_zero() {
        assert_eq!(dot(&[0.0], &[-0.0]), Ok(0.0));
    }

    #[test]
    fn squared_distance_of_origin_and_three_four_is_twenty_five() {
        assert_eq!(squared_euclidean(&[0.0, 0.0], &[3.0, 4.0]), Ok(25.0));
    }

    #[test]
    fn squared_distance_of_identical_vectors_is_zero() {
        assert_eq!(squared_euclidean(&[1.0, 2.0], &[1.0, 2.0]), Ok(0.0));
    }

    #[test]
    fn squared_distance_accepts_negative_components() {
        assert_eq!(squared_euclidean(&[-1.0, -1.0], &[1.0, 1.0]), Ok(8.0));
    }

    #[test]
    fn squared_distance_is_symmetric() {
        let left = [-2.0, 5.0];
        let right = [1.0, -3.0];
        assert_eq!(squared_euclidean(&left, &right), Ok(73.0));
        assert_eq!(squared_euclidean(&right, &left), Ok(73.0));
    }

    #[test]
    fn squared_distance_of_one_component_is_the_squared_gap() {
        assert_eq!(squared_euclidean(&[5.0], &[2.0]), Ok(9.0));
    }

    #[test]
    fn cosine_of_identical_vectors_is_one() {
        assert_eq!(cosine(&[3.0, 4.0], &[3.0, 4.0]), Ok(1.0));
    }

    #[test]
    fn cosine_of_perpendicular_vectors_is_zero() {
        assert_eq!(cosine(&[1.0, 0.0], &[0.0, 1.0]), Ok(0.0));
    }

    #[test]
    fn cosine_of_opposite_vectors_is_minus_one() {
        assert_eq!(cosine(&[1.0, 0.0], &[-1.0, 0.0]), Ok(-1.0));
    }

    #[test]
    fn cosine_of_a_positive_scale_is_near_one() {
        let score = cosine(&[1.0, 2.0], &[2.0, 4.0]).expect("nonzero");
        assert_cosine_near(score, 1.0);
    }

    #[test]
    fn cosine_of_an_awkward_vector_with_itself_is_near_one() {
        let score = cosine(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]).expect("nonzero");
        assert_cosine_near(score, 1.0);
    }

    #[test]
    fn cosine_rejects_a_zero_vector() {
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 0.0]), Err(Error::ZeroNorm));
        assert_eq!(cosine(&[0.0, 0.0], &[0.0, 0.0]), Err(Error::ZeroNorm));
    }

    #[test]
    fn cosine_of_tiny_nonzero_vectors_is_near_one() {
        let tiny = f32::MIN_POSITIVE;
        let score = cosine(&[tiny], &[tiny]).expect("nonzero norm");
        assert_cosine_near(score, 1.0);
    }

    #[test]
    fn empty_slice_is_zero_dimension_before_any_other_error() {
        assert_eq!(dot(&[], &[]), Err(Error::ZeroDimension));
        assert_eq!(dot(&[], &[f32::NAN]), Err(Error::ZeroDimension));
        assert_eq!(squared_euclidean(&[1.0], &[]), Err(Error::ZeroDimension));
    }

    #[test]
    fn different_lengths_are_a_mismatch_before_non_finite() {
        assert_eq!(
            dot(&[1.0], &[1.0, 2.0]),
            Err(Error::DimensionMismatch { left: 1, right: 2 })
        );
        assert_eq!(
            cosine(&[1.0, f32::NAN], &[1.0]),
            Err(Error::DimensionMismatch { left: 2, right: 1 })
        );
    }

    #[test]
    fn nan_and_infinities_are_non_finite() {
        assert_eq!(dot(&[f32::NAN], &[1.0]), Err(Error::NonFinite));
        assert_eq!(
            squared_euclidean(&[1.0], &[f32::INFINITY]),
            Err(Error::NonFinite)
        );
        assert_eq!(cosine(&[f32::NEG_INFINITY], &[1.0]), Err(Error::NonFinite));
        assert_eq!(dot(&[f32::NAN], &[f32::INFINITY]), Err(Error::NonFinite));
    }

    #[test]
    fn dot_widens_f32_max_before_multiplication() {
        let score = dot(&[f32::MAX], &[2.0]).expect("widened product is finite");
        let expected = f64::from(f32::MAX) * 2.0;
        assert_eq!(score, expected);
        assert!(score.is_finite());
        assert!(
            !(f32::MAX * 2.0).is_finite(),
            "the f32 product overflows, so widening after the multiply would be too late"
        );
    }

    #[test]
    fn squared_distance_widens_before_subtraction() {
        let score = squared_euclidean(&[f32::MAX], &[f32::MIN]).expect("widened gap is finite");
        let difference = f64::from(f32::MAX) - f64::from(f32::MIN);
        assert_eq!(score, difference * difference);
        assert!(score.is_finite());
        assert!(!(f32::MAX - f32::MIN).is_finite());
    }

    #[test]
    fn squared_distance_keeps_a_tiny_gap_that_f32_would_underflow() {
        let tiny = f32::MIN_POSITIVE;
        let score = squared_euclidean(&[tiny], &[0.0]).expect("tiny but finite");
        assert_eq!(score, f64::from(tiny) * f64::from(tiny));
        assert!(score > 0.0);
        assert_eq!(tiny * tiny, 0.0);
    }

    fn sample(metric: Metric) -> Collection {
        Collection::new(3, metric).expect("dimension 3")
    }

    #[test]
    fn new_collection_is_empty_and_keeps_its_metric() {
        let collection = sample(Metric::Dot);
        assert_eq!(collection.dimension(), 3);
        assert_eq!(collection.metric(), Metric::Dot);
        assert_eq!(collection.len(), 0);
        assert!(collection.is_empty());
        assert!(collection.components.is_empty());
    }

    #[test]
    fn new_rejects_dimension_zero() {
        assert_eq!(
            Collection::new(0, Metric::SquaredEuclidean).map(|collection| collection.len()),
            Err(Error::ZeroDimension)
        );
    }

    #[test]
    fn insert_copies_rows_in_order() {
        let mut collection = sample(Metric::Dot);
        assert_eq!(collection.insert(101, &[1.0, 2.0, 3.0]), Ok(()));
        assert_eq!(collection.insert(102, &[4.0, 5.0, 6.0]), Ok(()));
        assert_eq!(collection.insert(103, &[7.0, 8.0, 9.0]), Ok(()));
        assert_eq!(collection.len(), 3);
        assert!(!collection.is_empty());
        assert_eq!(
            collection.components,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        );
        assert_eq!(collection.ids, vec![101, 102, 103]);
        let row = *collection.rows.get(&102).expect("id 102");
        assert_eq!(row, 1);
        let offset = row * collection.dimension;
        assert_eq!(offset, 3);
        assert_eq!(&collection.components[offset..offset + 3], &[4.0, 5.0, 6.0]);
    }

    #[test]
    fn insert_accepts_negatives_zero_id_max_id_and_duplicate_payloads() {
        let mut collection = sample(Metric::SquaredEuclidean);
        assert_eq!(collection.insert(0, &[-1.0, 0.0, -0.0]), Ok(()));
        assert_eq!(collection.insert(u64::MAX, &[-1.0, 0.0, -0.0]), Ok(()));
        assert_eq!(
            collection.insert(7, &[f32::MAX, f32::MIN, f32::MIN_POSITIVE]),
            Ok(())
        );
        assert_eq!(collection.len(), 3);
        assert_eq!(collection.components[0], -1.0);
        assert_eq!(collection.components[6], f32::MAX);
    }

    #[test]
    fn insert_grows_without_losing_the_first_row() {
        let mut collection = Collection::new(2, Metric::Dot).expect("dimension 2");
        for id in 0..20 {
            let value = id as f32;
            assert_eq!(collection.insert(id, &[value, value + 1.0]), Ok(()));
        }
        assert_eq!(collection.len(), 20);
        assert_eq!(&collection.components[..2], &[0.0, 1.0]);
        assert_eq!(collection.rows.get(&19), Some(&19));
        assert_eq!(collection.components.len(), 40);
    }

    #[test]
    fn empty_or_wrong_length_does_not_insert() {
        let mut collection = sample(Metric::Dot);
        assert_eq!(collection.insert(1, &[1.0, 2.0, 3.0]), Ok(()));
        assert_eq!(
            collection.insert(2, &[]),
            Err(Error::DimensionMismatch { left: 0, right: 3 })
        );
        assert_eq!(
            collection.insert(2, &[1.0, 2.0]),
            Err(Error::DimensionMismatch { left: 2, right: 3 })
        );
        assert_eq!(collection.len(), 1);
        assert_eq!(collection.components, vec![1.0, 2.0, 3.0]);
        assert_eq!(collection.ids, vec![1]);
        assert_eq!(collection.rows.len(), 1);
    }

    #[test]
    fn non_finite_and_duplicate_do_not_insert() {
        let mut collection = sample(Metric::Dot);
        assert_eq!(collection.insert(1, &[1.0, 2.0, 3.0]), Ok(()));
        let before = collection.components.clone();
        assert_eq!(
            collection.insert(2, &[1.0, f32::NAN, 3.0]),
            Err(Error::NonFinite)
        );
        assert_eq!(
            collection.insert(2, &[f32::INFINITY, 0.0, 0.0]),
            Err(Error::NonFinite)
        );
        assert_eq!(
            collection.insert(2, &[f32::NEG_INFINITY, 0.0, 0.0]),
            Err(Error::NonFinite)
        );
        assert_eq!(
            collection.insert(1, &[9.0, 9.0, 9.0]),
            Err(Error::DuplicateId)
        );
        assert_eq!(collection.components, before);
        assert_eq!(collection.ids, vec![1]);
        assert_eq!(collection.rows.get(&1), Some(&0));
    }

    #[test]
    fn cosine_rejects_zero_and_accepts_a_tiny_vector() {
        let mut cosine = sample(Metric::Cosine);
        assert_eq!(cosine.insert(1, &[0.0, 0.0, 0.0]), Err(Error::ZeroNorm));
        assert!(cosine.is_empty());
        let tiny = f32::MIN_POSITIVE;
        assert_eq!(cosine.insert(1, &[tiny, 0.0, 0.0]), Ok(()));
        assert_eq!(cosine.len(), 1);
    }

    #[test]
    fn dot_and_squared_distance_accept_zero_vectors() {
        let mut dot = sample(Metric::Dot);
        assert_eq!(dot.insert(1, &[0.0, 0.0, 0.0]), Ok(()));
        let mut squared = sample(Metric::SquaredEuclidean);
        assert_eq!(squared.insert(1, &[0.0, -0.0, 0.0]), Ok(()));
    }

    #[test]
    fn caller_can_change_the_input_after_insert() {
        let mut collection = sample(Metric::Dot);
        let mut input = vec![1.0, 2.0, 3.0];
        assert_eq!(collection.insert(4, &input), Ok(()));
        input[0] = 99.0;
        drop(input);
        assert_eq!(&collection.components[..], &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn component_count_rejects_a_product_that_does_not_fit() {
        assert_eq!(checked_component_len(2, usize::MAX), Err(Error::Capacity));
    }

    #[test]
    fn search_returns_the_two_highest_dot_products() {
        let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
        collection.insert(101, &[1.0, 2.0]).expect("101");
        collection.insert(102, &[3.0, 4.0]).expect("102");
        collection.insert(103, &[5.0, 6.0]).expect("103");
        let results = collection.search(&[1.0, 1.0], 2).expect("search");
        assert_eq!(
            results,
            vec![
                Hit {
                    id: 103,
                    score: 11.0
                },
                Hit {
                    id: 102,
                    score: 7.0
                },
            ]
        );
    }

    #[test]
    fn search_one_vector_returns_that_id_and_score() {
        let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
        collection.insert(7, &[-2.0, 4.0]).expect("insert");
        let results = collection.search(&[3.0, 1.0], 1).expect("search");
        assert_eq!(results, vec![Hit { id: 7, score: -2.0 }]);
    }

    #[test]
    fn dot_search_orders_negative_zero_and_positive_scores() {
        let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
        collection.insert(2, &[-1.0, 0.0]).expect("negative");
        collection.insert(3, &[0.0, 1.0]).expect("zero");
        collection.insert(1, &[1.0, 0.0]).expect("positive");
        let results = collection.search(&[1.0, 0.0], 3).expect("search");
        assert_eq!(
            results,
            vec![
                Hit { id: 1, score: 1.0 },
                Hit { id: 3, score: 0.0 },
                Hit { id: 2, score: -1.0 },
            ]
        );
    }

    #[test]
    fn cosine_search_orders_direction_and_keeps_the_score() {
        let mut collection = Collection::new(2, Metric::Cosine).expect("dimension");
        collection.insert(4, &[-2.0, 0.0]).expect("opposite");
        collection.insert(1, &[0.0, 5.0]).expect("orthogonal");
        collection.insert(9, &[1.0, 1.0]).expect("diagonal");
        collection.insert(6, &[4.0, 0.0]).expect("same");
        let results = collection.search(&[1.0, 0.0], 4).expect("search");
        assert_eq!(
            results.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            vec![6, 9, 1, 4]
        );
        assert_cosine_near(results[0].score, 1.0);
        assert_cosine_near(results[1].score, std::f64::consts::FRAC_1_SQRT_2);
        assert_eq!(results[2].score, 0.0);
        assert_eq!(results[3].score, -1.0);
    }

    #[test]
    fn cosine_search_keeps_two_magnitudes_of_the_same_direction() {
        let mut collection = Collection::new(2, Metric::Cosine).expect("dimension");
        collection.insert(12, &[3.0, 0.0]).expect("short");
        collection.insert(2, &[8.0, 0.0]).expect("long");
        let results = collection.search(&[1.0, 0.0], 2).expect("search");
        assert_eq!(results[0].id, 2);
        assert_eq!(results[1].id, 12);
        assert_eq!(results[0].score, results[1].score);
        assert_cosine_near(results[0].score, 1.0);
    }

    #[test]
    fn squared_distance_search_puts_the_exact_match_first() {
        let mut collection = Collection::new(2, Metric::SquaredEuclidean).expect("dimension");
        collection.insert(9, &[3.0, 4.0]).expect("far");
        collection.insert(2, &[0.0, 0.0]).expect("exact");
        collection.insert(7, &[1.0, 0.0]).expect("near");
        let results = collection.search(&[0.0, 0.0], 3).expect("search");
        assert_eq!(
            results,
            vec![
                Hit { id: 2, score: 0.0 },
                Hit { id: 7, score: 1.0 },
                Hit { id: 9, score: 25.0 },
            ]
        );
    }

    #[test]
    fn equal_scores_use_the_smaller_id_even_across_the_limit() {
        let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
        collection.insert(30, &[1.0, 0.0]).expect("30");
        collection.insert(10, &[1.0, 0.0]).expect("10");
        collection.insert(20, &[1.0, 0.0]).expect("20");
        let results = collection.search(&[1.0, 0.0], 2).expect("search");
        assert_eq!(
            results,
            vec![Hit { id: 10, score: 1.0 }, Hit { id: 20, score: 1.0 },]
        );
    }

    #[test]
    fn different_vectors_with_the_same_score_tie_by_id() {
        let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
        collection.insert(7, &[1.0, 0.0]).expect("7");
        collection.insert(1, &[2.0, 2.0]).expect("1");
        collection.insert(4, &[0.0, 1.0]).expect("4");
        let results = collection.search(&[1.0, 1.0], 3).expect("search");
        assert_eq!(
            results,
            vec![
                Hit { id: 1, score: 4.0 },
                Hit { id: 4, score: 1.0 },
                Hit { id: 7, score: 1.0 },
            ]
        );
    }

    #[test]
    fn reverse_insertion_still_returns_ids_ascending_on_a_tie() {
        let mut collection = Collection::new(1, Metric::Dot).expect("dimension");
        collection.insert(50, &[1.0]).expect("50");
        collection.insert(40, &[1.0]).expect("40");
        collection.insert(30, &[1.0]).expect("30");
        let results = collection.search(&[4.0], 3).expect("search");
        assert_eq!(
            results.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            vec![30, 40, 50]
        );
        assert!(results.iter().all(|hit| hit.score == 4.0));
    }

    #[test]
    fn signed_zero_scores_tie_by_smaller_id() {
        let mut descending = [Hit { id: 9, score: -0.0 }, Hit { id: 2, score: 0.0 }];
        descending.sort_by(|left, right| cmp_nearer(Metric::Dot, left, right).expect("finite"));
        assert_eq!(descending[0].id, 2);
        assert_eq!(descending[1].id, 9);

        let mut ascending = [Hit { id: 9, score: 0.0 }, Hit { id: 2, score: -0.0 }];
        ascending.sort_by(|left, right| {
            cmp_nearer(Metric::SquaredEuclidean, left, right).expect("finite")
        });
        assert_eq!(ascending[0].id, 2);
        assert_eq!(ascending[1].id, 9);
    }

    #[test]
    fn search_limits_follow_k_and_an_empty_collection() {
        let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
        assert_eq!(collection.search(&[1.0, 1.0], 4), Ok(Vec::new()));
        collection.insert(1, &[1.0, 0.0]).expect("1");
        collection.insert(2, &[0.0, 1.0]).expect("2");
        collection.insert(3, &[1.0, 1.0]).expect("3");
        assert_eq!(collection.search(&[1.0, 1.0], 1).expect("one").len(), 1);
        assert_eq!(collection.search(&[1.0, 1.0], 3).expect("all").len(), 3);
        assert_eq!(collection.search(&[1.0, 1.0], 9).expect("over").len(), 3);
        let huge = collection.search(&[1.0, 1.0], usize::MAX).expect("max");
        assert_eq!(huge.len(), 3);
        assert_eq!(huge[0], Hit { id: 3, score: 2.0 });
    }

    #[test]
    fn zero_k_is_reported_before_a_bad_query() {
        let collection = Collection::new(2, Metric::Dot).expect("dimension");
        assert_eq!(collection.search(&[1.0], 0), Err(Error::EmptyK));
        assert_eq!(collection.search(&[f32::NAN, 1.0], 0), Err(Error::EmptyK));
        assert_eq!(collection.search(&[], 0), Err(Error::EmptyK));
    }

    #[test]
    fn invalid_queries_fail_before_any_hit_including_on_an_empty_collection() {
        let empty = Collection::new(2, Metric::Cosine).expect("dimension");
        assert_eq!(
            empty.search(&[], 1),
            Err(Error::DimensionMismatch { left: 0, right: 2 })
        );
        assert_eq!(empty.search(&[f32::NAN, 0.0], 1), Err(Error::NonFinite));
        assert_eq!(empty.search(&[0.0, 0.0], 1), Err(Error::ZeroNorm));

        let mut collection = Collection::new(2, Metric::Cosine).expect("dimension");
        collection.insert(1, &[1.0, 0.0]).expect("insert");
        let before = collection.components.clone();
        assert_eq!(
            collection.search(&[1.0], 1),
            Err(Error::DimensionMismatch { left: 1, right: 2 })
        );
        assert_eq!(
            collection.search(&[1.0, f32::NAN], 1),
            Err(Error::NonFinite)
        );
        assert_eq!(
            collection.search(&[f32::INFINITY, 1.0], 1),
            Err(Error::NonFinite)
        );
        assert_eq!(
            collection.search(&[f32::NEG_INFINITY, 1.0], 1),
            Err(Error::NonFinite)
        );
        assert_eq!(collection.search(&[0.0, 0.0], 1), Err(Error::ZeroNorm));
        assert_eq!(
            collection.search(&[f32::NAN, 0.0], 1),
            Err(Error::NonFinite)
        );
        assert_eq!(collection.components, before);
        assert_eq!(collection.len(), 1);
    }

    #[test]
    fn dot_and_squared_search_accept_a_zero_query() {
        let mut dot = Collection::new(2, Metric::Dot).expect("dimension");
        dot.insert(4, &[3.0, -4.0]).expect("insert");
        assert_eq!(
            dot.search(&[0.0, -0.0], 1),
            Ok(vec![Hit { id: 4, score: 0.0 }])
        );
        let mut squared = Collection::new(2, Metric::SquaredEuclidean).expect("dimension");
        squared.insert(4, &[3.0, 4.0]).expect("insert");
        assert_eq!(
            squared.search(&[0.0, 0.0], 1),
            Ok(vec![Hit { id: 4, score: 25.0 }])
        );
    }

    #[test]
    fn search_keeps_large_and_tiny_finite_scores() {
        let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
        collection.insert(1, &[1.0, 0.0]).expect("one");
        collection.insert(2, &[2.0, 0.0]).expect("two");
        let huge = collection.search(&[f32::MAX, f32::MIN], 2).expect("huge");
        assert_eq!(huge[0].id, 2);
        assert!(huge[0].score.is_finite());
        assert_eq!(huge[0].score, f64::from(f32::MAX) * 2.0);

        let mut cosine = Collection::new(1, Metric::Cosine).expect("dimension");
        cosine.insert(8, &[f32::MIN_POSITIVE]).expect("tiny row");
        let tiny = cosine.search(&[f32::MIN_POSITIVE], 1).expect("tiny");
        assert_eq!(tiny[0].id, 8);
        assert!(tiny[0].score.is_finite());
        assert_cosine_near(tiny[0].score, 1.0);
    }

    #[test]
    fn repeated_search_does_not_change_the_collection() {
        let mut collection = Collection::new(2, Metric::SquaredEuclidean).expect("dimension");
        collection.insert(5, &[-1.0, 2.0]).expect("5");
        collection.insert(6, &[4.0, 4.0]).expect("6");
        let components = collection.components.clone();
        let ids = collection.ids.clone();
        let rows = collection.rows.clone();
        let first = collection.search(&[0.0, 1.0], 2).expect("first");
        let second = collection.search(&[0.0, 1.0], 2).expect("second");
        assert_eq!(first, second);
        assert_eq!(collection.components, components);
        assert_eq!(collection.ids, ids);
        assert_eq!(collection.rows, rows);
        assert_eq!(collection.metric(), Metric::SquaredEuclidean);
        assert_eq!(collection.dimension(), 2);
        assert_eq!(collection.len(), 2);
    }

    #[test]
    fn separate_score_loop_matches_the_hand_ranking() {
        let rows = [
            (4u64, [1.0f32, 0.0]),
            (1, [0.0, 2.0]),
            (8, [-1.0, 1.0]),
            (3, [2.0, 2.0]),
        ];
        let query = [1.0f32, 1.0];
        let mut expected = Vec::new();
        for (id, row) in rows {
            let mut score = 0.0f64;
            for (left, right) in query.iter().zip(row.iter()) {
                score += f64::from(*left) * f64::from(*right);
            }
            expected.push(Hit { id, score });
        }
        expected.sort_by(|left, right| {
            let by_score = if left.score == right.score {
                std::cmp::Ordering::Equal
            } else {
                right.score.partial_cmp(&left.score).expect("finite")
            };
            by_score.then(left.id.cmp(&right.id))
        });
        expected.truncate(3);

        let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
        for (id, row) in rows {
            collection.insert(id, &row).expect("insert");
        }
        assert_eq!(collection.search(&query, 3).expect("search"), expected);
        assert_eq!(
            expected,
            vec![
                Hit { id: 3, score: 4.0 },
                Hit { id: 1, score: 2.0 },
                Hit { id: 4, score: 1.0 },
            ]
        );
    }

    #[test]
    fn navigation_cost_negates_similarities_and_keeps_squared_distance() {
        assert_eq!(navigation_cost(Metric::Dot, 4.0), Ok(-4.0));
        assert_eq!(navigation_cost(Metric::Dot, -2.0), Ok(2.0));
        assert_eq!(navigation_cost(Metric::Cosine, 1.0), Ok(-1.0));
        assert_eq!(navigation_cost(Metric::Cosine, -1.0), Ok(1.0));
        assert_eq!(navigation_cost(Metric::SquaredEuclidean, 25.0), Ok(25.0));
        assert_eq!(
            navigation_cost(Metric::Dot, 0.0),
            navigation_cost(Metric::Dot, -0.0)
        );
        assert_eq!(
            navigation_cost(Metric::SquaredEuclidean, 0.0),
            navigation_cost(Metric::SquaredEuclidean, -0.0)
        );
        assert_eq!(
            navigation_cost(Metric::Dot, f64::NAN),
            Err(Error::NonFinite)
        );
        assert_eq!(
            navigation_cost(Metric::Dot, f64::INFINITY),
            Err(Error::NonFinite)
        );
        assert_eq!(
            navigation_cost(Metric::SquaredEuclidean, f64::NEG_INFINITY),
            Err(Error::NonFinite)
        );
        assert_eq!(
            cmp_nearer(
                Metric::Dot,
                &Hit {
                    id: 1,
                    score: f64::INFINITY
                },
                &Hit { id: 2, score: 1.0 }
            ),
            Err(Error::NonFinite)
        );
    }

    #[test]
    fn cost_order_matches_exact_search_for_every_metric() {
        let rows = [
            (1u64, [1.0f32, 0.0]),
            (4, [1.0, 0.0]),
            (2, [0.0, 1.0]),
            (3, [-1.0, 0.0]),
            (5, [0.5, 0.5]),
        ];
        let query = [1.0f32, 0.0];
        let dot_scores = [1.0f64, 1.0, 0.0, -1.0, 0.5];
        let cosine_five = 0.5f64 / 0.5f64.sqrt();
        let cosine_scores = [1.0f64, 1.0, 0.0, -1.0, cosine_five];
        let squared_scores = [0.0f64, 0.0, 2.0, 4.0, 0.5];
        let cases = [
            (Metric::Dot, &dot_scores[..]),
            (Metric::Cosine, &cosine_scores[..]),
            (Metric::SquaredEuclidean, &squared_scores[..]),
        ];
        for (metric, scores) in cases {
            let mut expected = Vec::new();
            for ((id, _), score) in rows.iter().zip(scores.iter()) {
                expected.push(Hit {
                    id: *id,
                    score: *score,
                });
            }
            expected.sort_by(|left, right| {
                let left_cost = navigation_cost(metric, left.score).expect("finite");
                let right_cost = navigation_cost(metric, right.score).expect("finite");
                let by_cost = if left_cost == right_cost {
                    std::cmp::Ordering::Equal
                } else {
                    left_cost.partial_cmp(&right_cost).expect("finite cost")
                };
                by_cost.then(left.id.cmp(&right.id))
            });
            let mut collection = Collection::new(2, metric).expect("dimension");
            for (id, row) in rows {
                collection.insert(id, &row).expect("insert");
            }
            let found = collection.search(&query, rows.len()).expect("search");
            assert_eq!(found, expected);
            for pair in found.windows(2) {
                assert_ne!(
                    cmp_nearer(metric, &pair[0], &pair[1]).expect("finite"),
                    std::cmp::Ordering::Greater
                );
            }
        }
    }

    #[test]
    fn a_dot_product_query_need_not_rank_its_own_direction_first() {
        let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
        collection.insert(1, &[1.0, 0.0]).expect("self");
        collection.insert(2, &[3.0, 0.0]).expect("longer");
        let found = collection.search(&[1.0, 0.0], 2).expect("search");
        assert_eq!(
            found,
            vec![Hit { id: 2, score: 3.0 }, Hit { id: 1, score: 1.0 },]
        );
    }

    #[test]
    fn identical_payloads_remain_separate_logical_hits() {
        let mut collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        collection.insert(9, &[4.0]).expect("9");
        collection.insert(2, &[4.0]).expect("2");
        let found = collection.search(&[4.0], 2).expect("search");
        assert_eq!(
            found,
            vec![Hit { id: 2, score: 0.0 }, Hit { id: 9, score: 0.0 },]
        );
    }

    #[test]
    fn signed_zero_costs_still_break_ties_by_smaller_id() {
        for metric in [Metric::Dot, Metric::Cosine, Metric::SquaredEuclidean] {
            let mut hits = [Hit { id: 9, score: -0.0 }, Hit { id: 2, score: 0.0 }];
            hits.sort_by(|left, right| cmp_nearer(metric, left, right).expect("finite"));
            assert_eq!(hits[0].id, 2);
            assert_eq!(hits[1].score.abs(), 0.0);
        }
    }

    #[test]
    fn large_and_tiny_finite_scores_keep_the_exact_order() {
        let huge = f32::MAX;
        let mut wide = Collection::new(1, Metric::Dot).expect("dimension");
        wide.insert(2, &[1.0]).expect("small");
        wide.insert(1, &[huge]).expect("huge");
        let huge_score = f64::from(huge) * f64::from(huge);
        assert_eq!(
            wide.search(&[huge], 2).expect("huge"),
            vec![
                Hit {
                    id: 1,
                    score: huge_score,
                },
                Hit {
                    id: 2,
                    score: f64::from(huge),
                },
            ]
        );

        let tiny = 1.0e-20f32;
        let mut narrow = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        narrow.insert(3, &[tiny]).expect("near");
        narrow.insert(1, &[1.0]).expect("far");
        let gap = f64::from(tiny) - f64::from(tiny);
        assert_eq!(
            narrow.search(&[tiny], 1).expect("tiny"),
            vec![Hit {
                id: 3,
                score: gap * gap,
            }]
        );
    }

    #[test]
    fn score_pair_rejects_bad_inputs_before_a_cost_exists() {
        assert!(matches!(
            score_pair(Metric::Dot, &[], &[1.0]),
            Err(Error::ZeroDimension)
        ));
        assert!(matches!(
            score_pair(Metric::Dot, &[1.0], &[1.0, 2.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            score_pair(Metric::Dot, &[f32::NAN], &[1.0]),
            Err(Error::NonFinite)
        ));
        assert!(matches!(
            score_pair(Metric::SquaredEuclidean, &[f32::INFINITY], &[0.0]),
            Err(Error::NonFinite)
        ));
        assert!(matches!(
            score_pair(Metric::Cosine, &[0.0, 0.0], &[1.0, 0.0]),
            Err(Error::ZeroNorm)
        ));
        let collection = Collection::new(1, Metric::Cosine).expect("dimension");
        assert!(matches!(collection.search(&[0.0], 1), Err(Error::ZeroNorm)));
        assert!(matches!(
            collection.search(&[f32::NAN], 1),
            Err(Error::NonFinite)
        ));
    }
}
