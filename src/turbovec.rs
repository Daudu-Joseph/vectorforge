//! Optional TurboVec accelerated search.
//!
//! The compressed index is rebuildable derived data. Canonical collection
//! rows, object segments, and manifests remain authoritative. Search always
//! reranks candidates with VectorForge's public `f64` scoring contract.
//! The default feature uses the internally maintained TurboVec crate in
//! `crates/turbovec`.
//!
//! Callers choose an explicit [`SearchPolicy`]. There is no automatic
//! workload routing. A future planner may select a policy; execution stays
//! in [`TurboVecIndex::search_with_policy`] and the historical equivalents.
//! Official names: ForgeSearch, ForgePrecision, ForgeExact, ForgeHistory.
//! ForgeAdaptive remains feature-gated. ForgeRouter is not implemented.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};
use turbovec::TurboQuantIndex;

use crate::{Collection, ContentError, ContentId, Error, Hit, Metric, StorageError, VersionStore};

const BIT_WIDTH: usize = 4;
const TURBOVEC_REVISION: &str = "c3b043b992290ff223b903046af7f6683768241c";
const HEADER_LEN: usize = 104;
const DIGEST_LEN: usize = 32;
const MAX_INDEX_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// The conservative default candidate budget.
pub const STANDARD_CANDIDATE_BUDGET: usize = 500;
/// The lower-latency candidate budget measured in Phase 8C.
pub const FAST_CANDIDATE_BUDGET: usize = 200;
/// Default ForgePrecision shortlist size for [`SearchPolicy::HighRecall`].
///
/// Size 3,000 is the approved public-alpha default. The effective shortlist
/// is bounded by eligible unique contents. This is not a recall guarantee.
pub const HIGH_RECALL_SHORTLIST_SIZE: usize = 3_000;

/// Explicit search policy. The engine does not infer a policy from the query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchPolicy {
    /// Compressed candidates at [`FAST_CANDIDATE_BUDGET`], then sequential `f64` rerank.
    Fast,
    /// Compressed candidates at [`STANDARD_CANDIDATE_BUDGET`], then sequential `f64` rerank.
    Standard,
    /// ForgePrecision: exhaustive compressed shortlist of `size`, then
    /// sequential `f64` rerank.
    ///
    /// Default size is [`HIGH_RECALL_SHORTLIST_SIZE`]. The effective
    /// shortlist is `min(max(size, k), eligible unique contents)`. This is
    /// not a recall guarantee.
    HighRecall { size: usize },
    /// Alias of [`Self::HighRecall`]. Kept so existing matches compile.
    HighRecallCompressed { size: usize },
    /// Exhaustive sequential `f64` scan. This is the correctness baseline.
    Exact,
}

impl SearchPolicy {
    /// Method D with [`HIGH_RECALL_SHORTLIST_SIZE`].
    pub const fn high_recall() -> Self {
        Self::HighRecall {
            size: HIGH_RECALL_SHORTLIST_SIZE,
        }
    }

    /// Method D with an explicit positive shortlist size.
    pub fn high_recall_with_size(size: usize) -> Result<Self, TurboVecError> {
        if size == 0 {
            return Err(TurboVecError::InvalidCandidateBudget);
        }
        Ok(Self::HighRecall { size })
    }

    /// Explicit ForgePrecision shortlist size. Same path as [`Self::HighRecall`].
    pub fn high_recall_compressed_with_size(size: usize) -> Result<Self, TurboVecError> {
        if size == 0 {
            return Err(TurboVecError::InvalidCandidateBudget);
        }
        Ok(Self::HighRecallCompressed { size })
    }
}

/// Candidate-selection settings for accelerated search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TurboVecConfig {
    candidate_budget: usize,
}

impl TurboVecConfig {
    /// Build a configuration with an explicit positive candidate budget.
    pub fn new(candidate_budget: usize) -> Result<Self, TurboVecError> {
        if candidate_budget == 0 {
            return Err(TurboVecError::InvalidCandidateBudget);
        }
        Ok(Self { candidate_budget })
    }

    /// The standard high-accuracy setting.
    pub const fn standard() -> Self {
        Self {
            candidate_budget: STANDARD_CANDIDATE_BUDGET,
        }
    }

    /// The measured lower-latency setting.
    pub const fn fast() -> Self {
        Self {
            candidate_budget: FAST_CANDIDATE_BUDGET,
        }
    }

    pub const fn candidate_budget(self) -> usize {
        self.candidate_budget
    }
}

/// Why accelerated search or derived-index persistence was unavailable.
#[derive(Debug)]
pub enum TurboVecError {
    UnsupportedMetric(Metric),
    InvalidCandidateBudget,
    CollectionChanged,
    MissingVersion,
    DuplicateVersion,
    Vector(Error),
    Content(ContentError),
    Storage(StorageError),
    Index(String),
    Io(std::io::Error),
    Corrupt,
    Incompatible,
    Conflict,
}

impl From<Error> for TurboVecError {
    fn from(error: Error) -> Self {
        Self::Vector(error)
    }
}

impl From<ContentError> for TurboVecError {
    fn from(error: ContentError) -> Self {
        Self::Content(error)
    }
}

impl From<StorageError> for TurboVecError {
    fn from(error: StorageError) -> Self {
        Self::Storage(error)
    }
}

impl From<std::io::Error> for TurboVecError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl fmt::Display for TurboVecError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for TurboVecError {}

/// Search output with explicit completeness information.
#[derive(Debug)]
pub struct TurboVecSearch {
    pub hits: Vec<Hit>,
    pub candidate_count: usize,
    pub complete: bool,
}

/// Outcome of opening a collection-derived index.
pub enum TurboVecIndexOpen {
    Loaded(TurboVecIndex),
    Rebuilt {
        index: TurboVecIndex,
        reason: TurboVecError,
    },
}

/// Outcome of opening a historical derived index.
pub enum TurboVecVersionedOpen {
    Loaded(TurboVecVersionedIndex),
    Rebuilt {
        index: TurboVecVersionedIndex,
        reason: TurboVecError,
    },
}

struct CollectionRows {
    contents: Vec<ContentId>,
    vectors: Vec<Vec<f32>>,
    row_by_slot: Vec<usize>,
    logical_ids_by_slot: Vec<Vec<u64>>,
}

struct IndexData {
    dimension: usize,
    metric: Metric,
    content_by_slot: Vec<ContentId>,
    index: TurboQuantIndex,
    generation_id: [u8; 32],
}

/// A compressed index for one immutable [`Collection`].
///
/// The index borrows no collection data and stores no canonical payloads. A
/// query receives the unchanged collection so exact reranking reads the
/// authoritative rows. `Collection::search` remains the exact oracle.
pub struct TurboVecIndex {
    data: IndexData,
    row_by_slot: Vec<usize>,
    logical_ids_by_slot: Vec<Vec<u64>>,
    row_count: usize,
}

impl TurboVecIndex {
    /// Build a four-bit index from unique content payloads in `collection`.
    pub fn build(collection: &Collection) -> Result<Self, TurboVecError> {
        ensure_supported_metric(collection.metric())?;
        let rows = collection_rows(collection)?;
        let data = build_data(
            collection.dimension(),
            collection.metric(),
            &rows.contents,
            &rows.vectors,
        )?;
        Ok(Self {
            data,
            row_by_slot: rows.row_by_slot,
            logical_ids_by_slot: rows.logical_ids_by_slot,
            row_count: collection.len(),
        })
    }

    pub fn dimension(&self) -> usize {
        self.data.dimension
    }

    pub fn generation_id(&self) -> [u8; 32] {
        self.data.generation_id
    }

    pub fn unique_content_count(&self) -> usize {
        self.data.content_by_slot.len()
    }

    /// Search candidates and rerank them with exact public `f64` scores.
    pub fn search(
        &self,
        collection: &Collection,
        query: &[f32],
        k: usize,
        config: TurboVecConfig,
    ) -> Result<TurboVecSearch, TurboVecError> {
        self.ensure_collection(collection)?;
        validate_query(collection, query, k)?;
        if collection.is_empty() {
            return Ok(TurboVecSearch {
                hits: Vec::new(),
                candidate_count: 0,
                complete: true,
            });
        }
        let budget = config
            .candidate_budget()
            .max(k)
            .min(self.data.content_by_slot.len());
        let result = self.data.index.search(query, budget);
        let slots = result
            .indices
            .iter()
            .take(result.k)
            .map(|slot| {
                usize::try_from(*slot)
                    .map_err(|_| TurboVecError::Index("negative TurboVec slot".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let candidate_count = slots.len();
        let hits = self.rerank_collection(collection, query, k, slots)?;
        Ok(TurboVecSearch {
            hits,
            candidate_count,
            complete: candidate_count == self.data.content_by_slot.len(),
        })
    }

    /// Search with an explicit [`SearchPolicy`].
    ///
    /// Fast and Standard keep the existing candidate budgets. High recall
    /// is exhaustive compressed ForgePrecision, then sequential `f64`
    /// rerank. Exact is the exhaustive baseline. No policy is selected
    /// automatically.
    pub fn search_with_policy(
        &self,
        collection: &Collection,
        query: &[f32],
        k: usize,
        policy: SearchPolicy,
    ) -> Result<TurboVecSearch, TurboVecError> {
        match policy {
            SearchPolicy::Fast => self.search(collection, query, k, TurboVecConfig::fast()),
            SearchPolicy::Standard => self.search(collection, query, k, TurboVecConfig::standard()),
            SearchPolicy::Exact => {
                self.ensure_collection(collection)?;
                let hits = self.search_exact(collection, query, k)?;
                Ok(TurboVecSearch {
                    candidate_count: collection.len(),
                    complete: true,
                    hits,
                })
            }
            SearchPolicy::HighRecall { size } | SearchPolicy::HighRecallCompressed { size } => {
                self.search_high_recall(collection, query, k, size)
            }
        }
    }

    fn search_high_recall(
        &self,
        collection: &Collection,
        query: &[f32],
        k: usize,
        size: usize,
    ) -> Result<TurboVecSearch, TurboVecError> {
        self.ensure_collection(collection)?;
        validate_query(collection, query, k)?;
        if size == 0 {
            return Err(TurboVecError::InvalidCandidateBudget);
        }
        if collection.is_empty() {
            return Ok(TurboVecSearch {
                hits: Vec::new(),
                candidate_count: 0,
                complete: true,
            });
        }
        let visible = self.data.content_by_slot.len();
        let want = size.max(k).min(visible);
        let slots = compressed_candidate_slots(&self.data.index, query, want, None)?;
        let candidate_count = slots.len();
        let hits = self.rerank_collection(collection, query, k, slots)?;
        Ok(TurboVecSearch {
            hits,
            candidate_count,
            complete: candidate_count == visible,
        })
    }

    /// Run the authoritative exhaustive search explicitly.
    pub fn search_exact(
        &self,
        collection: &Collection,
        query: &[f32],
        k: usize,
    ) -> Result<Vec<Hit>, TurboVecError> {
        self.ensure_collection(collection)?;
        collection.search(query, k).map_err(TurboVecError::from)
    }

    /// Save the rebuildable derived generation atomically.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), TurboVecError> {
        save_data(&self.data, path)
    }

    /// Reopen a generation without re-encoding, validating it against the
    /// unchanged canonical collection.
    pub fn open(path: impl AsRef<Path>, collection: &Collection) -> Result<Self, TurboVecError> {
        ensure_supported_metric(collection.metric())?;
        let data = load_data(path, collection.dimension(), collection.metric())?;
        let rows = collection_rows(collection)?;
        if rows.contents != data.content_by_slot {
            return Err(TurboVecError::Incompatible);
        }
        Ok(Self {
            data,
            row_by_slot: rows.row_by_slot,
            logical_ids_by_slot: rows.logical_ids_by_slot,
            row_count: collection.len(),
        })
    }

    /// Open a valid generation or explicitly rebuild it from the collection.
    pub fn open_or_rebuild(
        path: impl AsRef<Path>,
        collection: &Collection,
    ) -> Result<TurboVecIndexOpen, TurboVecError> {
        match Self::open(&path, collection) {
            Ok(index) => Ok(TurboVecIndexOpen::Loaded(index)),
            Err(reason) if is_recoverable(&reason) => Ok(TurboVecIndexOpen::Rebuilt {
                index: Self::build(collection)?,
                reason,
            }),
            Err(error) => Err(error),
        }
    }

    fn ensure_collection(&self, collection: &Collection) -> Result<(), TurboVecError> {
        if collection.dimension() != self.data.dimension
            || collection.metric() != self.data.metric
            || collection.len() != self.row_count
        {
            return Err(TurboVecError::CollectionChanged);
        }
        Ok(())
    }

    fn rerank_collection(
        &self,
        collection: &Collection,
        query: &[f32],
        k: usize,
        slots: Vec<usize>,
    ) -> Result<Vec<Hit>, TurboVecError> {
        let mut hits = Vec::new();
        for slot in slots {
            let Some(row) = self.row_by_slot.get(slot).copied() else {
                return Err(TurboVecError::Index("slot mapping is missing".into()));
            };
            let Some(vector) = collection.row_at(row) else {
                return Err(TurboVecError::CollectionChanged);
            };
            let score = crate::dot(query, vector)?;
            let Some(ids) = self.logical_ids_by_slot.get(slot) else {
                return Err(TurboVecError::Index("logical mapping is missing".into()));
            };
            hits.extend(ids.iter().copied().map(|id| Hit { id, score }));
        }
        sort_hits(&mut hits, k);
        Ok(hits)
    }
}

/// One compressed generation shared by named historical manifests.
pub struct TurboVecVersionedIndex {
    data: IndexData,
    memberships: BTreeMap<String, BTreeMap<u64, usize>>,
}

impl TurboVecVersionedIndex {
    /// Build one shared generation from the requested immutable manifests.
    pub fn build(store: &VersionStore, versions: &[&str]) -> Result<Self, TurboVecError> {
        let manifests = load_manifests(store, versions)?;
        let dimension = manifests
            .first()
            .map(|(_, manifest)| manifest.dimension())
            .ok_or(TurboVecError::MissingVersion)?;
        let metric = manifests[0].1.metric();
        ensure_supported_metric(metric)?;
        if manifests
            .iter()
            .any(|(_, manifest)| manifest.dimension() != dimension || manifest.metric() != metric)
        {
            return Err(TurboVecError::Incompatible);
        }
        let mut contents = Vec::new();
        let mut seen = HashMap::new();
        let mut memberships = BTreeMap::new();
        for (name, manifest) in &manifests {
            let mut membership = BTreeMap::new();
            for record in manifest.records() {
                let slot = if let Some(slot) = seen.get(&record.content_id) {
                    *slot
                } else {
                    let slot = contents.len();
                    seen.insert(record.content_id, slot);
                    contents.push(record.content_id);
                    slot
                };
                membership.insert(record.id, slot);
            }
            memberships.insert(name.clone(), membership);
        }
        let vectors = store.objects().read_payloads(&contents)?;
        let data = build_data(dimension, metric, &contents, &vectors)?;
        Ok(Self { data, memberships })
    }

    pub fn generation_id(&self) -> [u8; 32] {
        self.data.generation_id
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), TurboVecError> {
        save_data(&self.data, path)
    }

    /// Reopen and validate a shared generation against canonical manifests.
    pub fn open(
        path: impl AsRef<Path>,
        store: &VersionStore,
        versions: &[&str],
    ) -> Result<Self, TurboVecError> {
        let manifests = load_manifests(store, versions)?;
        let dimension = manifests
            .first()
            .map(|(_, manifest)| manifest.dimension())
            .ok_or(TurboVecError::MissingVersion)?;
        let metric = manifests[0].1.metric();
        ensure_supported_metric(metric)?;
        let data = load_data(path, dimension, metric)?;
        let mut contents = Vec::new();
        let mut seen = HashMap::new();
        let mut memberships = BTreeMap::new();
        for (name, manifest) in &manifests {
            if manifest.dimension() != dimension || manifest.metric() != metric {
                return Err(TurboVecError::Incompatible);
            }
            let mut membership = BTreeMap::new();
            for record in manifest.records() {
                let slot = if let Some(slot) = seen.get(&record.content_id) {
                    *slot
                } else {
                    let slot = contents.len();
                    seen.insert(record.content_id, slot);
                    contents.push(record.content_id);
                    slot
                };
                membership.insert(record.id, slot);
            }
            memberships.insert(name.clone(), membership);
        }
        if contents != data.content_by_slot {
            return Err(TurboVecError::Incompatible);
        }
        Ok(Self { data, memberships })
    }

    /// Open a valid generation or explicitly rebuild it from canonical
    /// manifests and payloads.
    pub fn open_or_rebuild(
        path: impl AsRef<Path>,
        store: &VersionStore,
        versions: &[&str],
    ) -> Result<TurboVecVersionedOpen, TurboVecError> {
        match Self::open(&path, store, versions) {
            Ok(index) => Ok(TurboVecVersionedOpen::Loaded(index)),
            Err(reason) if is_recoverable(&reason) => Ok(TurboVecVersionedOpen::Rebuilt {
                index: Self::build(store, versions)?,
                reason,
            }),
            Err(error) => Err(error),
        }
    }

    /// Search one historical snapshot with batched direct canonical payload reads.
    pub fn search(
        &self,
        store: &VersionStore,
        version: &str,
        query: &[f32],
        k: usize,
        config: TurboVecConfig,
    ) -> Result<TurboVecSearch, TurboVecError> {
        let membership = self
            .memberships
            .get(version)
            .ok_or(TurboVecError::MissingVersion)?;
        validate_query_for_metric(self.data.dimension, self.data.metric, query, k)?;
        if membership.is_empty() {
            return Ok(TurboVecSearch {
                hits: Vec::new(),
                candidate_count: 0,
                complete: true,
            });
        }
        let mut mask = vec![false; self.data.content_by_slot.len()];
        for slot in membership.values() {
            let Some(visible) = mask.get_mut(*slot) else {
                return Err(TurboVecError::Incompatible);
            };
            *visible = true;
        }
        let visible = mask.iter().filter(|value| **value).count();
        let budget = config.candidate_budget().max(k).min(visible);
        let result = self
            .data
            .index
            .try_search_with_mask(query, budget, Some(&mask))
            .map_err(|error| TurboVecError::Index(format!("{error:?}")))?;
        let slots = result
            .indices
            .iter()
            .take(result.k)
            .map(|slot| {
                usize::try_from(*slot)
                    .map_err(|_| TurboVecError::Index("negative TurboVec slot".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let candidate_count = slots.len();
        let hits = self.rerank_version(store, membership, query, k, slots)?;
        Ok(TurboVecSearch {
            hits,
            candidate_count,
            complete: candidate_count == visible,
        })
    }

    /// Search one historical snapshot with an explicit [`SearchPolicy`].
    pub fn search_with_policy(
        &self,
        store: &VersionStore,
        version: &str,
        query: &[f32],
        k: usize,
        policy: SearchPolicy,
    ) -> Result<TurboVecSearch, TurboVecError> {
        match policy {
            SearchPolicy::Fast => self.search(store, version, query, k, TurboVecConfig::fast()),
            SearchPolicy::Standard => {
                self.search(store, version, query, k, TurboVecConfig::standard())
            }
            SearchPolicy::Exact => {
                let hits = self.search_exact(store, version, query, k)?;
                let membership = self
                    .memberships
                    .get(version)
                    .ok_or(TurboVecError::MissingVersion)?;
                Ok(TurboVecSearch {
                    candidate_count: membership.len(),
                    complete: true,
                    hits,
                })
            }
            SearchPolicy::HighRecall { size } | SearchPolicy::HighRecallCompressed { size } => {
                self.search_high_recall(store, version, query, k, size)
            }
        }
    }

    /// Search one historical snapshot and rerank from a prepared in-memory
    /// collection. Candidate selection matches [`Self::search`]. The collection
    /// must contain exactly the logical ids of `version`.
    pub fn search_prepared(
        &self,
        collection: &Collection,
        version: &str,
        query: &[f32],
        k: usize,
        config: TurboVecConfig,
    ) -> Result<TurboVecSearch, TurboVecError> {
        let membership = self
            .memberships
            .get(version)
            .ok_or(TurboVecError::MissingVersion)?;
        validate_query_for_metric(self.data.dimension, self.data.metric, query, k)?;
        if collection.dimension() != self.data.dimension || collection.metric() != self.data.metric
        {
            return Err(TurboVecError::CollectionChanged);
        }
        if membership.is_empty() {
            return Ok(TurboVecSearch {
                hits: Vec::new(),
                candidate_count: 0,
                complete: true,
            });
        }
        if collection.len() != membership.len() {
            return Err(TurboVecError::CollectionChanged);
        }
        let mut mask = vec![false; self.data.content_by_slot.len()];
        for slot in membership.values() {
            let Some(visible) = mask.get_mut(*slot) else {
                return Err(TurboVecError::Incompatible);
            };
            *visible = true;
        }
        let visible = mask.iter().filter(|value| **value).count();
        let budget = config.candidate_budget().max(k).min(visible);
        let result = self
            .data
            .index
            .try_search_with_mask(query, budget, Some(&mask))
            .map_err(|error| TurboVecError::Index(format!("{error:?}")))?;
        let slots = result
            .indices
            .iter()
            .take(result.k)
            .map(|slot| {
                usize::try_from(*slot)
                    .map_err(|_| TurboVecError::Index("negative TurboVec slot".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let candidate_count = slots.len();
        let hits = self.rerank_prepared(collection, membership, query, k, slots)?;
        Ok(TurboVecSearch {
            hits,
            candidate_count,
            complete: candidate_count == visible,
        })
    }

    /// Prepared historical search with an explicit [`SearchPolicy`].
    pub fn search_prepared_with_policy(
        &self,
        collection: &Collection,
        version: &str,
        query: &[f32],
        k: usize,
        policy: SearchPolicy,
    ) -> Result<TurboVecSearch, TurboVecError> {
        match policy {
            SearchPolicy::Fast => {
                self.search_prepared(collection, version, query, k, TurboVecConfig::fast())
            }
            SearchPolicy::Standard => {
                self.search_prepared(collection, version, query, k, TurboVecConfig::standard())
            }
            SearchPolicy::Exact => {
                let membership = self
                    .memberships
                    .get(version)
                    .ok_or(TurboVecError::MissingVersion)?;
                validate_query_for_metric(self.data.dimension, self.data.metric, query, k)?;
                if collection.dimension() != self.data.dimension
                    || collection.metric() != self.data.metric
                    || collection.len() != membership.len()
                {
                    return Err(TurboVecError::CollectionChanged);
                }
                let mut hits = Vec::new();
                for id in membership.keys() {
                    let Some(vector) = collection.vector(*id) else {
                        return Err(TurboVecError::CollectionChanged);
                    };
                    let score = crate::dot(query, vector)?;
                    hits.push(crate::Hit { id: *id, score });
                }
                sort_hits(&mut hits, k);
                Ok(TurboVecSearch {
                    candidate_count: membership.len(),
                    complete: true,
                    hits,
                })
            }
            SearchPolicy::HighRecall { size } | SearchPolicy::HighRecallCompressed { size } => {
                self.search_high_recall_prepared(collection, version, query, k, size)
            }
        }
    }

    fn search_high_recall(
        &self,
        store: &VersionStore,
        version: &str,
        query: &[f32],
        k: usize,
        size: usize,
    ) -> Result<TurboVecSearch, TurboVecError> {
        let membership = self
            .memberships
            .get(version)
            .ok_or(TurboVecError::MissingVersion)?;
        validate_query_for_metric(self.data.dimension, self.data.metric, query, k)?;
        if size == 0 {
            return Err(TurboVecError::InvalidCandidateBudget);
        }
        if membership.is_empty() {
            return Ok(TurboVecSearch {
                hits: Vec::new(),
                candidate_count: 0,
                complete: true,
            });
        }
        let mask = membership_mask(self.data.content_by_slot.len(), membership)?;
        let visible = mask.iter().filter(|value| **value).count();
        let want = size.max(k).min(visible);
        let slots = compressed_candidate_slots(&self.data.index, query, want, Some(&mask))?;
        let candidate_count = slots.len();
        let hits = self.rerank_version(store, membership, query, k, slots)?;
        Ok(TurboVecSearch {
            hits,
            candidate_count,
            complete: candidate_count == visible,
        })
    }

    fn search_high_recall_prepared(
        &self,
        collection: &Collection,
        version: &str,
        query: &[f32],
        k: usize,
        size: usize,
    ) -> Result<TurboVecSearch, TurboVecError> {
        let membership = self
            .memberships
            .get(version)
            .ok_or(TurboVecError::MissingVersion)?;
        validate_query_for_metric(self.data.dimension, self.data.metric, query, k)?;
        if size == 0 {
            return Err(TurboVecError::InvalidCandidateBudget);
        }
        if collection.dimension() != self.data.dimension || collection.metric() != self.data.metric
        {
            return Err(TurboVecError::CollectionChanged);
        }
        if membership.is_empty() {
            return Ok(TurboVecSearch {
                hits: Vec::new(),
                candidate_count: 0,
                complete: true,
            });
        }
        if collection.len() != membership.len() {
            return Err(TurboVecError::CollectionChanged);
        }
        let mask = membership_mask(self.data.content_by_slot.len(), membership)?;
        let visible = mask.iter().filter(|value| **value).count();
        let want = size.max(k).min(visible);
        let slots = compressed_candidate_slots(&self.data.index, query, want, Some(&mask))?;
        let candidate_count = slots.len();
        let hits = self.rerank_prepared(collection, membership, query, k, slots)?;
        Ok(TurboVecSearch {
            hits,
            candidate_count,
            complete: candidate_count == visible,
        })
    }

    /// Run exact historical search explicitly, without compressed candidates.
    pub fn search_exact(
        &self,
        store: &VersionStore,
        version: &str,
        query: &[f32],
        k: usize,
    ) -> Result<Vec<Hit>, TurboVecError> {
        if !self.memberships.contains_key(version) {
            return Err(TurboVecError::MissingVersion);
        }
        store
            .search_version(version, query, k)
            .map_err(TurboVecError::from)
    }

    fn rerank_version(
        &self,
        store: &VersionStore,
        membership: &BTreeMap<u64, usize>,
        query: &[f32],
        k: usize,
        slots: Vec<usize>,
    ) -> Result<Vec<Hit>, TurboVecError> {
        let mut ids_by_slot: HashMap<usize, Vec<u64>> = HashMap::new();
        for (id, slot) in membership {
            ids_by_slot.entry(*slot).or_default().push(*id);
        }
        let mut contents = Vec::new();
        contents
            .try_reserve_exact(slots.len())
            .map_err(|_| TurboVecError::Vector(crate::Error::Capacity))?;
        for slot in &slots {
            let Some(content) = self.data.content_by_slot.get(*slot) else {
                return Err(TurboVecError::Incompatible);
            };
            contents.push(*content);
        }
        let vectors = store.objects().read_direct_payloads(&contents)?;
        let mut hits = Vec::new();
        for (slot, vector) in slots.into_iter().zip(vectors) {
            let score = crate::dot(query, &vector)?;
            if let Some(ids) = ids_by_slot.get(&slot) {
                hits.extend(ids.iter().copied().map(|id| Hit { id, score }));
            }
        }
        sort_hits(&mut hits, k);
        Ok(hits)
    }

    fn rerank_prepared(
        &self,
        collection: &Collection,
        membership: &BTreeMap<u64, usize>,
        query: &[f32],
        k: usize,
        slots: Vec<usize>,
    ) -> Result<Vec<Hit>, TurboVecError> {
        let mut ids_by_slot: HashMap<usize, Vec<u64>> = HashMap::new();
        for (id, slot) in membership {
            ids_by_slot.entry(*slot).or_default().push(*id);
        }
        let mut hits = Vec::new();
        for slot in slots {
            let Some(ids) = ids_by_slot.get(&slot) else {
                return Err(TurboVecError::Incompatible);
            };
            let Some(id) = ids.first() else {
                return Err(TurboVecError::Incompatible);
            };
            let Some(vector) = collection.vector(*id) else {
                return Err(TurboVecError::CollectionChanged);
            };
            let score = crate::dot(query, vector)?;
            hits.extend(ids.iter().copied().map(|id| Hit { id, score }));
        }
        sort_hits(&mut hits, k);
        Ok(hits)
    }
}

fn ensure_supported_metric(metric: Metric) -> Result<(), TurboVecError> {
    if metric == Metric::Dot {
        Ok(())
    } else {
        Err(TurboVecError::UnsupportedMetric(metric))
    }
}

fn is_recoverable(error: &TurboVecError) -> bool {
    matches!(
        error,
        TurboVecError::Io(_)
            | TurboVecError::Corrupt
            | TurboVecError::Incompatible
            | TurboVecError::Conflict
    )
}

fn validate_query(collection: &Collection, query: &[f32], k: usize) -> Result<(), TurboVecError> {
    validate_query_for_metric(collection.dimension(), collection.metric(), query, k)
}

fn validate_query_for_metric(
    dimension: usize,
    metric: Metric,
    query: &[f32],
    k: usize,
) -> Result<(), TurboVecError> {
    if k == 0 {
        return Err(TurboVecError::Vector(Error::EmptyK));
    }
    if query.len() != dimension {
        return Err(TurboVecError::Vector(Error::DimensionMismatch {
            left: query.len(),
            right: dimension,
        }));
    }
    if query.iter().any(|component| !component.is_finite()) {
        return Err(TurboVecError::Vector(Error::NonFinite));
    }
    if metric == Metric::Cosine && crate::euclidean_norm(query) == 0.0 {
        return Err(TurboVecError::Vector(Error::ZeroNorm));
    }
    Ok(())
}

fn membership_mask(
    slot_count: usize,
    membership: &BTreeMap<u64, usize>,
) -> Result<Vec<bool>, TurboVecError> {
    let mut mask = vec![false; slot_count];
    for slot in membership.values() {
        let Some(visible) = mask.get_mut(*slot) else {
            return Err(TurboVecError::Incompatible);
        };
        *visible = true;
    }
    Ok(mask)
}

/// Retired ForgePrecision path: staged sign-plane shortlist.
///
/// Fast and Standard keep `try_search_with_mask`. Production
/// ForgePrecision uses [`compressed_candidate_slots`].
#[cfg(test)]
fn shortlist_candidate_slots(
    index: &TurboQuantIndex,
    query: &[f32],
    size: usize,
    mask: Option<&[bool]>,
) -> Result<Vec<usize>, TurboVecError> {
    let result = index
        .try_shortlist_with_mask(query, size, mask)
        .map_err(|error| TurboVecError::Index(format!("{error:?}")))?;
    let mut pairs = Vec::new();
    pairs
        .try_reserve(result.indices.len())
        .map_err(|_| TurboVecError::Vector(Error::Capacity))?;
    for (id, score) in result.indices.iter().zip(result.scores.iter()) {
        if *id < 0 {
            continue;
        }
        let slot = usize::try_from(*id)
            .map_err(|_| TurboVecError::Index("negative TurboVec slot".into()))?;
        pairs.push((slot, *score));
    }
    pairs.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
    pairs.truncate(size.min(pairs.len()));
    Ok(pairs.into_iter().map(|(slot, _)| slot).collect())
}

/// Exhaustive compressed top-`size` slots, without staged sign-plane pruning.
fn compressed_candidate_slots(
    index: &TurboQuantIndex,
    query: &[f32],
    size: usize,
    mask: Option<&[bool]>,
) -> Result<Vec<usize>, TurboVecError> {
    let result = index
        .try_compressed_topk_with_mask(query, size, mask)
        .map_err(|error| TurboVecError::Index(format!("{error:?}")))?;
    let mut slots = Vec::new();
    slots
        .try_reserve(result.k.min(size))
        .map_err(|_| TurboVecError::Vector(Error::Capacity))?;
    for id in result.indices.iter().take(result.k) {
        if *id < 0 {
            continue;
        }
        slots.push(
            usize::try_from(*id)
                .map_err(|_| TurboVecError::Index("negative TurboVec slot".into()))?,
        );
        if slots.len() == size {
            break;
        }
    }
    Ok(slots)
}

fn sort_hits(hits: &mut Vec<Hit>, k: usize) {
    hits.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then(left.id.cmp(&right.id))
    });
    hits.truncate(k);
}

fn collection_rows(collection: &Collection) -> Result<CollectionRows, TurboVecError> {
    let mut slots = HashMap::new();
    let mut contents = Vec::new();
    let mut vectors = Vec::new();
    let mut row_by_slot = Vec::new();
    let mut logical_ids_by_slot = Vec::new();
    for (row, (id, vector)) in collection.rows().enumerate() {
        let content = ContentId::from_components(vector)?;
        let slot = if let Some(slot) = slots.get(&content) {
            *slot
        } else {
            let slot = contents.len();
            slots.insert(content, slot);
            contents.push(content);
            vectors.push(vector.to_vec());
            row_by_slot.push(row);
            logical_ids_by_slot.push(Vec::new());
            slot
        };
        logical_ids_by_slot[slot].push(id);
    }
    Ok(CollectionRows {
        contents,
        vectors,
        row_by_slot,
        logical_ids_by_slot,
    })
}

fn build_data(
    dimension: usize,
    metric: Metric,
    contents: &[ContentId],
    vectors: &[Vec<f32>],
) -> Result<IndexData, TurboVecError> {
    ensure_supported_metric(metric)?;
    if dimension == 0 || !dimension.is_multiple_of(8) || dimension > turbovec::MAX_DIM {
        return Err(TurboVecError::Incompatible);
    }
    let mut index = TurboQuantIndex::new(dimension, BIT_WIDTH)
        .map_err(|error| TurboVecError::Index(format!("{error:?}")))?;
    let mut flat = Vec::new();
    let component_count = vectors
        .len()
        .checked_mul(dimension)
        .ok_or(Error::Capacity)?;
    flat.try_reserve_exact(component_count)
        .map_err(|_| TurboVecError::Vector(Error::Capacity))?;
    for vector in vectors {
        flat.extend_from_slice(vector);
    }
    if !flat.is_empty() {
        index
            .add_2d(&flat, dimension)
            .map_err(|error| TurboVecError::Index(format!("{error:?}")))?;
        index.prepare();
    }
    let generation_id = generation_id(dimension, metric, contents);
    Ok(IndexData {
        dimension,
        metric,
        content_by_slot: contents.to_vec(),
        index,
        generation_id,
    })
}

fn generation_id(dimension: usize, metric: Metric, contents: &[ContentId]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    // Keep the validated Phase 8 VFCI identity domain so reopeners can share
    // the persisted generation contract used by the experimental adapter.
    hasher.update(b"VectorForge Phase8C compressed generation v1\0");
    hasher.update((dimension as u64).to_le_bytes());
    hasher.update([metric_tag(metric), BIT_WIDTH as u8, 0]);
    hasher.update(TURBOVEC_REVISION.as_bytes());
    for content in contents {
        hasher.update(content.as_bytes());
    }
    hasher.finalize().into()
}

fn metric_tag(metric: Metric) -> u8 {
    match metric {
        Metric::Dot => 1,
        Metric::Cosine => 2,
        Metric::SquaredEuclidean => 3,
    }
}

fn load_manifests(
    store: &VersionStore,
    versions: &[&str],
) -> Result<Vec<(String, crate::Manifest)>, TurboVecError> {
    if versions.is_empty() {
        return Err(TurboVecError::MissingVersion);
    }
    let mut seen = HashSet::new();
    let mut manifests = Vec::new();
    for name in versions {
        if !seen.insert(*name) {
            return Err(TurboVecError::DuplicateVersion);
        }
        manifests.push(((*name).to_owned(), store.get_manifest(name)?));
    }
    Ok(manifests)
}

fn save_data(data: &IndexData, path: impl AsRef<Path>) -> Result<(), TurboVecError> {
    let turbo = data.index.to_bytes();
    let map_bytes = data
        .content_by_slot
        .len()
        .checked_mul(32)
        .ok_or(TurboVecError::Corrupt)?;
    let total = HEADER_LEN
        .checked_add(map_bytes)
        .and_then(|size| size.checked_add(turbo.len()))
        .and_then(|size| size.checked_add(DIGEST_LEN))
        .ok_or(TurboVecError::Corrupt)?;
    if total > MAX_INDEX_BYTES {
        return Err(TurboVecError::Corrupt);
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(total)
        .map_err(|_| TurboVecError::Corrupt)?;
    bytes.extend_from_slice(b"VFCI");
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&(data.dimension as u64).to_le_bytes());
    bytes.push(metric_tag(data.metric));
    bytes.push(BIT_WIDTH as u8);
    bytes.extend_from_slice(TURBOVEC_REVISION.as_bytes());
    bytes.extend_from_slice(&data.generation_id);
    bytes.extend_from_slice(&(data.content_by_slot.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(turbo.len() as u64).to_le_bytes());
    for content in &data.content_by_slot {
        bytes.extend_from_slice(content.as_bytes());
    }
    bytes.extend_from_slice(&turbo);
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    bytes.extend_from_slice(&digest);

    let path = path.as_ref();
    let parent = path
        .parent()
        .filter(|value| !value.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    if path.exists() {
        let existing = fs::read(path)?;
        if existing == bytes {
            return Ok(());
        }
        return Err(TurboVecError::Conflict);
    }
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let temp = path.with_extension(format!("tmp-{}-{nonce}", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    drop(file);
    if fs::hard_link(&temp, path).is_err() {
        if path.exists() && fs::read(path)? == bytes {
            let _ = fs::remove_file(&temp);
            return Ok(());
        }
        return Err(TurboVecError::Conflict);
    }
    let _ = fs::remove_file(temp);
    if let Ok(directory) = File::open(parent) {
        let _ = directory.sync_all();
    }
    Ok(())
}

fn load_data(
    path: impl AsRef<Path>,
    dimension: usize,
    metric: Metric,
) -> Result<IndexData, TurboVecError> {
    let mut file = File::open(path)?;
    let len = usize::try_from(file.metadata()?.len()).map_err(|_| TurboVecError::Corrupt)?;
    if !(HEADER_LEN + DIGEST_LEN..=MAX_INDEX_BYTES).contains(&len) {
        return Err(TurboVecError::Corrupt);
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| TurboVecError::Corrupt)?;
    file.read_to_end(&mut bytes)?;
    if bytes.len() != len || &bytes[..4] != b"VFCI" || u16::from_le_bytes([bytes[4], bytes[5]]) != 1
    {
        return Err(TurboVecError::Corrupt);
    }
    let payload_end = len - DIGEST_LEN;
    if Sha256::digest(&bytes[..payload_end]).as_slice() != &bytes[payload_end..] {
        return Err(TurboVecError::Corrupt);
    }
    let stored_dimension = usize::try_from(u64::from_le_bytes(
        bytes[6..14]
            .try_into()
            .map_err(|_| TurboVecError::Corrupt)?,
    ))
    .map_err(|_| TurboVecError::Corrupt)?;
    let stored_metric = match bytes[14] {
        1 => Metric::Dot,
        2 => Metric::Cosine,
        3 => Metric::SquaredEuclidean,
        _ => return Err(TurboVecError::Corrupt),
    };
    if stored_dimension != dimension
        || stored_metric != metric
        || bytes[15] as usize != BIT_WIDTH
        || &bytes[16..56] != TURBOVEC_REVISION.as_bytes()
    {
        return Err(TurboVecError::Incompatible);
    }
    let mut stored_generation_id = [0u8; 32];
    stored_generation_id.copy_from_slice(&bytes[56..88]);
    let count = usize::try_from(u64::from_le_bytes(
        bytes[88..96]
            .try_into()
            .map_err(|_| TurboVecError::Corrupt)?,
    ))
    .map_err(|_| TurboVecError::Corrupt)?;
    let turbo_len = usize::try_from(u64::from_le_bytes(
        bytes[96..104]
            .try_into()
            .map_err(|_| TurboVecError::Corrupt)?,
    ))
    .map_err(|_| TurboVecError::Corrupt)?;
    let map_end = HEADER_LEN
        .checked_add(count.checked_mul(32).ok_or(TurboVecError::Corrupt)?)
        .ok_or(TurboVecError::Corrupt)?;
    if map_end.checked_add(turbo_len) != Some(payload_end) {
        return Err(TurboVecError::Corrupt);
    }
    let mut contents = Vec::new();
    contents
        .try_reserve_exact(count)
        .map_err(|_| TurboVecError::Corrupt)?;
    for chunk in bytes[HEADER_LEN..map_end].as_chunks::<32>().0 {
        let mut digest = [0u8; 32];
        digest.copy_from_slice(chunk);
        contents.push(ContentId::from_digest(digest));
    }
    if stored_generation_id != generation_id(stored_dimension, stored_metric, &contents) {
        return Err(TurboVecError::Incompatible);
    }
    let index = TurboQuantIndex::from_bytes(&bytes[map_end..payload_end])
        .map_err(|error| TurboVecError::Index(format!("{error:?}")))?;
    if index.dim_opt() != Some(stored_dimension) || index.bit_width() != BIT_WIDTH {
        return Err(TurboVecError::Incompatible);
    }
    Ok(IndexData {
        dimension: stored_dimension,
        metric: stored_metric,
        content_by_slot: contents,
        index,
        generation_id: stored_generation_id,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        HIGH_RECALL_SHORTLIST_SIZE, SearchPolicy, TurboVecConfig, TurboVecIndex, TurboVecIndexOpen,
        TurboVecVersionedIndex, TurboVecVersionedOpen, compressed_candidate_slots,
        shortlist_candidate_slots,
    };
    use crate::{Collection, Manifest, Metric, VersionStore};
    use std::fs;
    use std::path::PathBuf;

    fn vector(seed: f32) -> Vec<f32> {
        (0..8).map(|offset| seed + offset as f32 / 10.0).collect()
    }

    fn temp_dir(label: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("vectorforge-turbo-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("temp dir");
        path
    }

    #[test]
    fn default_search_reranks_exact_bits_and_reopens_without_encoding() {
        let mut collection = Collection::new(8, Metric::Dot).expect("collection");
        collection.insert(9, &vector(1.0)).expect("9");
        collection.insert(3, &vector(1.0)).expect("3");
        collection.insert(5, &vector(0.1)).expect("5");
        let index = TurboVecIndex::build(&collection).expect("build");
        let path = temp_dir("collection").join("generation.vfci");
        index.save(&path).expect("save");
        let reopened = TurboVecIndex::open(&path, &collection).expect("open");
        let fresh = index
            .search(&collection, &vector(1.0), 3, TurboVecConfig::standard())
            .expect("fresh")
            .hits;
        let loaded = reopened
            .search(&collection, &vector(1.0), 3, TurboVecConfig::standard())
            .expect("loaded")
            .hits;
        let exact = collection.search(&vector(1.0), 3).expect("exact");
        let bits = |hits: &[crate::Hit]| {
            hits.iter()
                .map(|hit| (hit.id, hit.score.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&fresh), bits(&exact));
        assert_eq!(bits(&loaded), bits(&exact));
        assert_eq!(index.generation_id(), reopened.generation_id());
        let mut corrupted = fs::read(&path).expect("read index");
        corrupted[0] ^= 1;
        fs::write(&path, corrupted).expect("corrupt index");
        let recovered = TurboVecIndex::open_or_rebuild(&path, &collection).expect("rebuild");
        assert!(matches!(recovered, TurboVecIndexOpen::Rebuilt { .. }));
    }

    #[test]
    fn query_validation_keeps_public_error_order_without_scanning_rows() {
        let mut collection = Collection::new(8, Metric::Dot).expect("collection");
        collection.insert(1, &vector(1.0)).expect("row");
        let index = TurboVecIndex::build(&collection).expect("build");
        crate::reset_collection_search_calls();
        index
            .search(&collection, &vector(1.0), 1, TurboVecConfig::standard())
            .expect("accelerated search");
        assert_eq!(crate::collection_search_calls(), 0);
        assert!(matches!(
            index.search(&collection, &vector(1.0), 0, TurboVecConfig::standard()),
            Err(super::TurboVecError::Vector(crate::Error::EmptyK))
        ));
        assert!(matches!(
            index.search(&collection, &[1.0; 7], 1, TurboVecConfig::standard()),
            Err(super::TurboVecError::Vector(
                crate::Error::DimensionMismatch { .. }
            ))
        ));
        assert!(matches!(
            index.search(&collection, &[f32::NAN; 8], 1, TurboVecConfig::standard()),
            Err(super::TurboVecError::Vector(crate::Error::NonFinite))
        ));
    }

    #[test]
    fn historical_index_reuses_content_slots_and_explicit_exact_fallback() {
        let path = temp_dir("history");
        let mut store = VersionStore::open(&path, 8).expect("store");
        let payload_one = vector(1.0);
        let payload_two = vector(2.0);
        store
            .objects_mut()
            .put_batch(&[&payload_one, &payload_two])
            .expect("payloads");
        let mut first = Collection::new(8, Metric::Dot).expect("first");
        first.insert(1, &vector(1.0)).expect("first row");
        first.insert(2, &vector(2.0)).expect("second row");
        let first_manifest = Manifest::from_collection(&first).expect("manifest");
        store.publish_version("v1", &first_manifest).expect("v1");
        let mut second = first;
        second.insert(3, &vector(1.0)).expect("duplicate payload");
        let second_manifest = Manifest::from_collection(&second).expect("manifest");
        store.publish_version("v2", &second_manifest).expect("v2");
        let index = TurboVecVersionedIndex::build(&store, &["v1", "v2"]).expect("index");
        let result = index
            .search(&store, "v2", &vector(1.0), 3, TurboVecConfig::standard())
            .expect("search");
        let prepared = store.prepare_version("v2").expect("prepare");
        let prepared_result = index
            .search_prepared(&prepared, "v2", &vector(1.0), 3, TurboVecConfig::standard())
            .expect("prepared search");
        let exact = index
            .search_exact(&store, "v2", &vector(1.0), 3)
            .expect("exact");
        assert_eq!(
            prepared_result
                .hits
                .iter()
                .map(|hit| (hit.id, hit.score.to_bits()))
                .collect::<Vec<_>>(),
            result
                .hits
                .iter()
                .map(|hit| (hit.id, hit.score.to_bits()))
                .collect::<Vec<_>>()
        );
        assert_eq!(result.hits.len(), exact.len());
        assert_eq!(result.hits[0].id, exact[0].id);
        assert_eq!(
            result
                .hits
                .iter()
                .map(|hit| (hit.id, hit.score.to_bits()))
                .collect::<Vec<_>>(),
            exact
                .iter()
                .map(|hit| (hit.id, hit.score.to_bits()))
                .collect::<Vec<_>>()
        );
        assert!(result.complete);
        crate::reset_collection_search_calls();
        let _ = crate::store::take_read_account();
        index
            .search(&store, "v2", &vector(1.0), 3, TurboVecConfig::standard())
            .expect("disk historical search");
        let (whole, _, direct, _) = crate::store::take_read_account();
        assert_eq!(
            whole, 0,
            "disk historical search must not reopen whole segments"
        );
        assert!(
            direct > 0,
            "disk historical search must verify canonical payloads"
        );
        index
            .search_prepared(&prepared, "v2", &vector(1.0), 3, TurboVecConfig::standard())
            .expect("prepared historical search");
        let (prepared_whole, _, prepared_direct, _) = crate::store::take_read_account();
        assert_eq!(prepared_whole, 0);
        assert_eq!(
            prepared_direct, 0,
            "prepared historical search must not reread object segments"
        );
        assert_eq!(crate::collection_search_calls(), 0);
        let derived = path.join("generation.vfci");
        index.save(&derived).expect("save history");
        let mut corrupted = fs::read(&derived).expect("read history");
        corrupted[10] ^= 1;
        fs::write(&derived, corrupted).expect("corrupt history");
        let recovered = TurboVecVersionedIndex::open_or_rebuild(&derived, &store, &["v1", "v2"])
            .expect("rebuild history");
        assert!(matches!(recovered, TurboVecVersionedOpen::Rebuilt { .. }));
    }

    #[test]
    fn unsupported_metric_and_dimension_are_typed_errors() {
        let mut cosine = Collection::new(8, Metric::Cosine).expect("cosine");
        cosine.insert(1, &vector(1.0)).expect("row");
        assert!(matches!(
            TurboVecIndex::build(&cosine),
            Err(super::TurboVecError::UnsupportedMetric(Metric::Cosine))
        ));
        let mut euclidean = Collection::new(8, Metric::SquaredEuclidean).expect("euclidean");
        euclidean.insert(1, &vector(1.0)).expect("row");
        assert!(matches!(
            TurboVecIndex::build(&euclidean),
            Err(super::TurboVecError::UnsupportedMetric(
                Metric::SquaredEuclidean
            ))
        ));
        let mut odd = Collection::new(7, Metric::Dot).expect("odd dimension");
        odd.insert(1, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .expect("row");
        assert!(matches!(
            TurboVecIndex::build(&odd),
            Err(super::TurboVecError::Incompatible)
        ));
    }

    fn hit_bits(hits: &[crate::Hit]) -> Vec<(u64, u64)> {
        hits.iter()
            .map(|hit| (hit.id, hit.score.to_bits()))
            .collect()
    }

    #[test]
    fn search_policies_keep_exact_baseline_and_existing_budgets() {
        let mut collection = Collection::new(8, Metric::Dot).expect("collection");
        collection.insert(9, &vector(1.0)).expect("9");
        collection.insert(3, &vector(2.0)).expect("3");
        collection.insert(5, &vector(0.1)).expect("5");
        let index = TurboVecIndex::build(&collection).expect("build");
        let query = vector(1.0);
        let exact = collection.search(&query, 3).expect("exact");
        let policy_exact = index
            .search_with_policy(&collection, &query, 3, SearchPolicy::Exact)
            .expect("policy exact");
        assert_eq!(hit_bits(&policy_exact.hits), hit_bits(&exact));
        assert!(policy_exact.complete);

        let standard = index
            .search(&collection, &query, 3, TurboVecConfig::standard())
            .expect("standard");
        let policy_standard = index
            .search_with_policy(&collection, &query, 3, SearchPolicy::Standard)
            .expect("policy standard");
        assert_eq!(hit_bits(&policy_standard.hits), hit_bits(&standard.hits));

        let fast = index
            .search(&collection, &query, 3, TurboVecConfig::fast())
            .expect("fast");
        let policy_fast = index
            .search_with_policy(&collection, &query, 3, SearchPolicy::Fast)
            .expect("policy fast");
        assert_eq!(hit_bits(&policy_fast.hits), hit_bits(&fast.hits));

        let high = index
            .search_with_policy(&collection, &query, 3, SearchPolicy::high_recall())
            .expect("high recall");
        assert_eq!(hit_bits(&high.hits), hit_bits(&exact));
        assert!(high.complete);
        let path = temp_dir("policy-reopen").join("generation.vfci");
        index.save(&path).expect("save");
        let reopened = TurboVecIndex::open(&path, &collection).expect("open");
        let loaded = reopened
            .search_with_policy(&collection, &query, 3, SearchPolicy::high_recall())
            .expect("reopened high recall");
        assert_eq!(hit_bits(&loaded.hits), hit_bits(&high.hits));
        assert!(matches!(
            SearchPolicy::high_recall_with_size(0),
            Err(super::TurboVecError::InvalidCandidateBudget)
        ));
        assert!(matches!(
            index.search_with_policy(&collection, &query, 3, SearchPolicy::HighRecall { size: 0 }),
            Err(super::TurboVecError::InvalidCandidateBudget)
        ));
        assert_eq!(HIGH_RECALL_SHORTLIST_SIZE, 3_000);
        assert_eq!(high.candidate_count, 3);
        let explicit = index
            .search_with_policy(&collection, &query, 1, SearchPolicy::HighRecall { size: 2 })
            .expect("explicit high recall");
        assert_eq!(explicit.candidate_count, 2);
        let bounded = index
            .search_with_policy(
                &collection,
                &query,
                3,
                SearchPolicy::HighRecall { size: 10_000 },
            )
            .expect("bounded high recall");
        assert_eq!(bounded.candidate_count, 3);
        assert!(bounded.complete);
        assert!(matches!(
            SearchPolicy::high_recall_compressed_with_size(0),
            Err(super::TurboVecError::InvalidCandidateBudget)
        ));
        let compressed = index
            .search_with_policy(
                &collection,
                &query,
                3,
                SearchPolicy::HighRecallCompressed { size: 10_000 },
            )
            .expect("compressed high recall");
        assert_eq!(compressed.candidate_count, 3);
        assert!(compressed.complete);
        assert_eq!(hit_bits(&compressed.hits), hit_bits(&exact));
        assert_eq!(
            SearchPolicy::high_recall(),
            SearchPolicy::HighRecall {
                size: HIGH_RECALL_SHORTLIST_SIZE
            }
        );
        assert_eq!(hit_bits(&high.hits), hit_bits(&compressed.hits));
        let size_2000 = index
            .search_with_policy(
                &collection,
                &query,
                1,
                SearchPolicy::high_recall_with_size(2_000).expect("size 2000"),
            )
            .expect("size 2000 search");
        assert_eq!(size_2000.candidate_count, 3);
        let staged = shortlist_candidate_slots(&index.data.index, &query, 3, None)
            .expect("retired staged path");
        let approved = compressed_candidate_slots(&index.data.index, &query, 3, None)
            .expect("approved compressed path");
        assert_eq!(approved.len(), high.candidate_count);
        assert_eq!(staged.len(), 3);
        assert_eq!(
            SearchPolicy::high_recall(),
            SearchPolicy::HighRecall { size: 3_000 }
        );
        assert_ne!(SearchPolicy::high_recall(), SearchPolicy::Fast);
        assert_ne!(SearchPolicy::high_recall(), SearchPolicy::Standard);
    }

    #[test]
    fn search_policies_are_deterministic_and_keep_duplicate_id_order() {
        let mut collection = Collection::new(8, Metric::Dot).expect("collection");
        collection.insert(9, &vector(1.0)).expect("9");
        collection.insert(3, &vector(1.0)).expect("3");
        collection.insert(5, &vector(0.1)).expect("5");
        let index = TurboVecIndex::build(&collection).expect("build");
        let query = vector(1.0);
        for policy in [
            SearchPolicy::Fast,
            SearchPolicy::Standard,
            SearchPolicy::high_recall(),
            SearchPolicy::HighRecallCompressed { size: 3 },
            SearchPolicy::Exact,
        ] {
            let first = index
                .search_with_policy(&collection, &query, 3, policy)
                .expect("first");
            let second = index
                .search_with_policy(&collection, &query, 3, policy)
                .expect("second");
            assert_eq!(hit_bits(&first.hits), hit_bits(&second.hits));
            assert_eq!(first.hits[0].id, 3);
            assert_eq!(first.hits[1].id, 9);
            assert_eq!(first.hits[0].score.to_bits(), first.hits[1].score.to_bits());
        }
    }

    #[test]
    fn historical_policies_keep_membership_and_prepared_disk_agreement() {
        let path = temp_dir("policy-history");
        let mut store = VersionStore::open(&path, 8).expect("store");
        let payload_one = vector(1.0);
        let payload_two = vector(2.0);
        store
            .objects_mut()
            .put_batch(&[&payload_one, &payload_two])
            .expect("payloads");
        let mut first = Collection::new(8, Metric::Dot).expect("first");
        first.insert(1, &vector(1.0)).expect("id 1");
        first.insert(2, &vector(2.0)).expect("id 2");
        store
            .publish_version("v1", &Manifest::from_collection(&first).expect("m1"))
            .expect("v1");
        let mut second = first;
        second.insert(3, &vector(1.0)).expect("duplicate payload");
        store
            .publish_version("v2", &Manifest::from_collection(&second).expect("m2"))
            .expect("v2");
        let index = TurboVecVersionedIndex::build(&store, &["v1", "v2"]).expect("index");
        let query = vector(1.0);
        let v1_exact = index
            .search_with_policy(&store, "v1", &query, 3, SearchPolicy::Exact)
            .expect("v1 exact");
        let v1_baseline = index
            .search_exact(&store, "v1", &query, 3)
            .expect("v1 baseline");
        assert_eq!(hit_bits(&v1_exact.hits), hit_bits(&v1_baseline));
        assert_eq!(
            v1_exact.hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            vec![2, 1]
        );
        let v1_high = index
            .search_with_policy(&store, "v1", &query, 3, SearchPolicy::high_recall())
            .expect("v1 high");
        assert_eq!(hit_bits(&v1_high.hits), hit_bits(&v1_exact.hits));
        assert!(!v1_high.hits.iter().any(|hit| hit.id == 3));

        let prepared = store.prepare_version("v2").expect("prepare");
        for policy in [
            SearchPolicy::Fast,
            SearchPolicy::Standard,
            SearchPolicy::high_recall(),
            SearchPolicy::HighRecallCompressed { size: 3 },
            SearchPolicy::Exact,
        ] {
            let disk = index
                .search_with_policy(&store, "v2", &query, 3, policy)
                .expect("disk");
            let memory = index
                .search_prepared_with_policy(&prepared, "v2", &query, 3, policy)
                .expect("prepared");
            assert_eq!(hit_bits(&disk.hits), hit_bits(&memory.hits));
        }
        let exact = index.search_exact(&store, "v2", &query, 3).expect("exact");
        let policy_exact = index
            .search_with_policy(&store, "v2", &query, 3, SearchPolicy::Exact)
            .expect("policy exact");
        assert_eq!(hit_bits(&policy_exact.hits), hit_bits(&exact));
    }
}
