//! One HNSW graph over one borrowed collection.
//!
//! [`GraphLayout`] assigns levels and leaves every neighbour list empty. It is
//! not a searchable index. [`HnswIndex::build`] inserts those nodes in row
//! order and writes the links. [`HnswIndex::search`] walks that graph.
//! [`GraphLayout`] has no search method.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use crate::{Collection, Error, Hit, euclidean_norm, navigation_cost, score_stored};

/// Largest accepted `M`. Layer 0 then allows `2M` neighbours.
pub const MAX_M: u32 = 512;

/// Highest level a node may be assigned. Level 0 is always present.
pub const MAX_LEVEL: u32 = 16;

/// Why a graph layout was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphError {
    /// `M` was zero or larger than [`MAX_M`].
    InvalidM,
    /// The level cap was larger than [`MAX_LEVEL`].
    InvalidLevel,
    /// A count did not fit in `u32`, or a reservation was refused.
    Capacity,
    /// The node index is outside this layout.
    Node,
    /// The layer is above that node's assigned level.
    Layer,
    /// Construction refuses `M = 1`. A layout may still plan that `M`.
    DegenerateM,
    /// `efConstruction` is below `M` or above [`MAX_EF_CONSTRUCTION`].
    InvalidEf,
    /// A score or navigation cost was not finite.
    NonFinite,
    /// A constructed graph broke a structural invariant.
    Structure,
}

/// Largest `efConstruction`. The candidate set reserves at most this many slots.
pub const MAX_EF_CONSTRUCTION: u32 = 4096;

/// Largest `efSearch`. This caps the retained layer-0 candidate list, not the number of nodes a walk may touch.
pub const MAX_EF_SEARCH: u32 = MAX_EF_CONSTRUCTION;

/// Maximum entries retained by the opt-in per-insertion pair cache.
/// This bounds entries, not allocator metadata or hash-table spare slots.
const PAIR_CACHE_ENTRY_LIMIT: usize = 4_096;

/// `M`, the level cap, and the seed for level assignment.
///
/// `M` is the neighbour cap on every layer above 0. Layer 0 caps at `2M`.
/// Any `u64` seed is accepted. The same seed, `M`, cap, and row order assign
/// the same levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphParams {
    m: u32,
    max_level: u32,
    seed: u64,
}

impl GraphParams {
    pub fn new(m: u32, max_level: u32, seed: u64) -> Result<Self, GraphError> {
        if m == 0 || m > MAX_M {
            return Err(GraphError::InvalidM);
        }
        if max_level > MAX_LEVEL {
            return Err(GraphError::InvalidLevel);
        }
        let _ = m.checked_mul(2).ok_or(GraphError::Capacity)?;
        Ok(Self { m, max_level, seed })
    }

    /// Neighbour slots allowed on `layer`. This does not allocate them.
    pub fn neighbour_capacity(&self, layer: u32) -> Result<u32, GraphError> {
        if layer > self.max_level {
            return Err(GraphError::InvalidLevel);
        }
        if layer == 0 {
            self.m.checked_mul(2).ok_or(GraphError::Capacity)
        } else {
            Ok(self.m)
        }
    }
}

/// One unconnected graph. It borrows the collection, so that collection cannot
/// be inserted into while the layout exists. Payloads are not copied.
///
/// `planned_entry` is the node that sits on the highest assigned level. Ties
/// use the smaller logical id. It is not an active construction entry: Ticket
/// 20 may navigate only nodes it has already inserted.
pub struct GraphLayout<'a> {
    collection: &'a Collection,
    params: GraphParams,
    levels: Vec<u32>,
    links: Vec<Vec<Vec<u32>>>,
    planned_entry: Option<u32>,
    highest_layer: Option<u32>,
}

impl<'a> GraphLayout<'a> {
    pub fn plan(collection: &'a Collection, params: GraphParams) -> Result<Self, GraphError> {
        let count = try_node_count(collection.len())?;
        let mut levels = Vec::new();
        let mut links = Vec::new();
        levels
            .try_reserve(count as usize)
            .map_err(|_| GraphError::Capacity)?;
        links
            .try_reserve(count as usize)
            .map_err(|_| GraphError::Capacity)?;
        let mut rng = SplitMix64::new(params.seed);
        for _row in 0..count {
            let level = assign_level(&mut rng, params.m, params.max_level);
            let layers = usize::try_from(level)
                .ok()
                .and_then(|level| level.checked_add(1))
                .ok_or(GraphError::Capacity)?;
            let mut node_links = Vec::new();
            node_links
                .try_reserve(layers)
                .map_err(|_| GraphError::Capacity)?;
            node_links.resize(layers, Vec::new());
            levels.push(level);
            links.push(node_links);
        }
        let planned_entry = choose_entry(collection, &levels)?;
        let highest_layer = levels.iter().copied().max();
        Ok(Self {
            collection,
            params,
            levels,
            links,
            planned_entry,
            highest_layer,
        })
    }

    pub fn len(&self) -> usize {
        self.levels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    pub fn params(&self) -> GraphParams {
        self.params
    }

    pub fn logical_id(&self, node: u32) -> Result<u64, GraphError> {
        let row = usize::try_from(node).map_err(|_| GraphError::Node)?;
        self.collection.id_at(row).ok_or(GraphError::Node)
    }

    pub fn level(&self, node: u32) -> Result<u32, GraphError> {
        self.levels
            .get(node as usize)
            .copied()
            .ok_or(GraphError::Node)
    }

    pub fn highest_layer(&self) -> Option<u32> {
        self.highest_layer
    }

    pub fn planned_entry(&self) -> Option<u32> {
        self.planned_entry
    }

    pub fn layer_population(&self, layer: u32) -> usize {
        self.levels.iter().filter(|level| **level >= layer).count()
    }

    pub fn neighbours(&self, node: u32, layer: u32) -> Result<&[u32], GraphError> {
        let node_links = self.links.get(node as usize).ok_or(GraphError::Node)?;
        node_links
            .get(layer as usize)
            .map(Vec::as_slice)
            .ok_or(GraphError::Layer)
    }
}

fn try_node_count(len: usize) -> Result<u32, GraphError> {
    u32::try_from(len).map_err(|_| GraphError::Capacity)
}

fn choose_entry(collection: &Collection, levels: &[u32]) -> Result<Option<u32>, GraphError> {
    let mut best: Option<(u32, u64, u32)> = None;
    for (row, level) in levels.iter().copied().enumerate() {
        let node = u32::try_from(row).map_err(|_| GraphError::Capacity)?;
        let id = collection.id_at(row).ok_or(GraphError::Node)?;
        let replace = match best {
            None => true,
            Some((best_level, best_id, _)) => {
                level > best_level || (level == best_level && id < best_id)
            }
        };
        if replace {
            best = Some((level, id, node));
        }
    }
    Ok(best.map(|(_, _, node)| node))
}

/// `P(level >= l) = M^(-l)` until `max_level`. The draw is an unbiased integer
/// in `0..M`. The node stops climbing when the draw is not zero.
///
/// The paper samples a continuous uniform and has no hard cap. This layout
/// stops at `max_level` so a long run of zeros cannot build an unbounded tower.
fn assign_level(rng: &mut SplitMix64, m: u32, max_level: u32) -> u32 {
    let mut level = 0u32;
    let width = u64::from(m);
    while level < max_level {
        if next_below(rng, width) != 0 {
            break;
        }
        level += 1;
    }
    level
}

fn next_below(rng: &mut SplitMix64, width: u64) -> u64 {
    let limit = u64::MAX - (u64::MAX % width);
    loop {
        let draw = rng.next_u64();
        if draw < limit {
            return draw % width;
        }
    }
}

/// Same mixer as the benchmark generator. The seed is the state before the first step.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D049BB133111EB);
        mixed ^ (mixed >> 31)
    }
}

/// `M`, the level cap, the level seed, and `efConstruction`.
///
/// Construction requires `M >= 2`. `efConstruction` is at least `M` and at most
/// [`MAX_EF_CONSTRUCTION`]. The new node's selection target is `M` on every
/// layer. After a reciprocal link, layer 0 may retain `2M` neighbours and every
/// higher layer may retain `M`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildParams {
    graph: GraphParams,
    ef_construction: u32,
}

impl BuildParams {
    pub fn new(
        m: u32,
        max_level: u32,
        seed: u64,
        ef_construction: u32,
    ) -> Result<Self, GraphError> {
        if m == 1 {
            return Err(GraphError::DegenerateM);
        }
        let graph = GraphParams::new(m, max_level, seed)?;
        if ef_construction < m || ef_construction > MAX_EF_CONSTRUCTION {
            return Err(GraphError::InvalidEf);
        }
        Ok(Self {
            graph,
            ef_construction,
        })
    }

    pub fn ef_construction(&self) -> u32 {
        self.ef_construction
    }
}

/// How construction chooses neighbours. [`HnswIndex::build`] uses [`Self::current`].
///
/// hnswlib 0.8.0 `getNeighborsByHeuristic2` (`hnswalg.h` in the pinned 0.8.0
/// tarball) returns immediately when fewer than `M` candidates are present.
/// Otherwise it keeps a candidate unless some already selected neighbour is
/// strictly closer to it than the node being linked. It does not fill the
/// remaining slots with rejected candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectionPolicy {
    /// Equal navigation cost does not reject the candidate.
    pub equal_cost_is_diverse: bool,
    /// Fill unused neighbour slots with candidates the diversity test rejected.
    pub keep_rejected: bool,
    /// Keep every candidate when the list is already shorter than the target.
    pub keep_short_lists: bool,
}

impl SelectionPolicy {
    /// VectorForge's existing rule: equal cost rejects, and rejected candidates can fill spare slots.
    pub const fn current() -> Self {
        Self {
            equal_cost_is_diverse: false,
            keep_rejected: true,
            keep_short_lists: false,
        }
    }

    /// The pinned hnswlib 0.8.0 heuristic, including its short-list return.
    pub const fn hnswlib_0_8_0() -> Self {
        Self {
            equal_cost_is_diverse: true,
            keep_rejected: false,
            keep_short_lists: true,
        }
    }
}

/// Heap slots behind one constructed graph. A working-set sample is not this number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphFootprint {
    pub nodes: usize,
    pub node_capacity: usize,
    pub level_len: usize,
    pub level_capacity: usize,
    pub layer_lists: usize,
    pub layer_list_capacity: usize,
    pub adjacency_len: usize,
    pub adjacency_capacity: usize,
    pub cosine_norm_capacity: usize,
}

impl GraphFootprint {
    /// Used neighbour slots, four bytes each.
    pub fn adjacency_logical_bytes(self) -> u64 {
        self.adjacency_len as u64 * 4
    }

    /// Reserved neighbour slots, four bytes each. Empty lists can reserve nothing.
    pub fn adjacency_allocated_bytes(self) -> u64 {
        self.adjacency_capacity as u64 * 4
    }

    /// Level table, node-list headers, layer-list headers, and reserved neighbour slots.
    pub fn allocated_heap_bytes(self) -> u64 {
        let levels = self.level_capacity as u64 * std::mem::size_of::<u32>() as u64;
        let node_headers = self.node_capacity as u64 * std::mem::size_of::<Vec<Vec<u32>>>() as u64;
        let layer_headers =
            self.layer_list_capacity as u64 * std::mem::size_of::<Vec<u32>>() as u64;
        levels
            + node_headers
            + layer_headers
            + self.adjacency_allocated_bytes()
            + self.cosine_norm_capacity as u64 * std::mem::size_of::<f64>() as u64
    }
}

/// Counts from one build. These are operation counts, not timings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildStats {
    pub score_evaluations: u64,
    pub expansions: u64,
    pub prunes: u64,
    /// Times layer pruning dropped the node that was being inserted.
    ///
    /// The heuristic may remove that back-link. The node can then have no
    /// incoming edge. This count is not, by itself, a disconnected component.
    pub pruned_back_links: u64,
    /// Reverse edges added because a new node would otherwise have had in-degree zero.
    /// [`HnswIndex::build`] leaves this at zero.
    pub repaired_edges: u64,
    /// Repaired edges that replaced an existing neighbour because the degree cap was full.
    pub displaced_by_repair: u64,
    /// Stored-row scores served from the per-insertion pair cache. Zero unless that cache was requested.
    pub cache_hits: u64,
    /// Stored-row scores recomputed on a cache miss, including misses after the entry limit.
    pub cache_misses: u64,
    /// Maximum entries present in the per-insertion cache at once.
    pub cache_peak_entries: usize,
    /// Maximum hash-table capacity reserved by that cache, in entries.
    pub cache_peak_capacity: usize,
    /// Scores between two stored rows, rather than between the row being inserted and another row.
    ///
    /// These are included in [`Self::score_evaluations`]. Diversity checks and pruning use them.
    pub pair_scores: u64,
}

/// Result of [`HnswIndex::experimental_restore_unreachable_in_edges`].
///
/// This is not produced by [`HnswIndex::build`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InEdgeRepair {
    pub unreachable: u64,
    pub added: u64,
    pub displaced: u64,
    pub skipped: u64,
}

/// Result of [`HnswIndex::experimental_protect_layer0_reach`].
///
/// [`HnswIndex::build`] does not produce this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackboneRepair {
    pub reachable_before: u64,
    pub reachable_after: u64,
    pub added: u64,
    pub displaced: u64,
    pub skipped: u64,
    pub lost: u64,
}

/// How many stored-row pairs one traced build scored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PairTrace {
    pub evaluations: u64,
    pub unique_pairs: u64,
    pub stored_evaluations: u64,
    pub stored_unique: u64,
    pub stored_repeats_within: u64,
    pub stored_repeats_across: u64,
}

/// A constructed graph. It borrows the collection whose rows it links.
///
/// The active entry starts as the first inserted row and moves only after that
/// row's links are written. A later row replaces it when its level is higher,
/// or when the level is equal and its logical id is smaller. `efSearch` is
/// chosen per query. It is not stored on the index.
pub struct HnswIndex<'a> {
    layout: GraphLayout<'a>,
    entry: Option<u32>,
    scores: u64,
    expansions: u64,
    prunes: u64,
    pruned_back_links: u64,
    inserting: Option<u32>,
    preserve_insert_back_link: bool,
    extend_candidates: bool,
    /// During construction, equal navigation costs prefer the later row.
    /// Cleared before the index is returned, so search still prefers the smaller logical id.
    prefer_newer_tie: bool,
    /// Lengths of stored rows when the metric is cosine. Empty for the other metrics.
    stored_norms: Vec<f64>,
    repaired_edges: u64,
    displaced_by_repair: u64,
    pair_scores: u64,
    /// Canonical pairs scored while tracing. Absent unless tracing was requested.
    pair_counts: Option<std::collections::HashMap<(u32, u32), PairCount>>,
    trace_stored_evaluations: u64,
    trace_stored_unique: u64,
    trace_stored_within: u64,
    trace_stored_across: u64,
    equal_cost_is_diverse: bool,
    keep_rejected: bool,
    keep_short_lists: bool,
    cache_insertion_pairs: bool,
    cache_hits: u64,
    cache_misses: u64,
    cache_peak_entries: usize,
    cache_peak_capacity: usize,
}

struct PairCount {
    total: u32,
    stored: u32,
    last_insert: u32,
}

struct ConstructionOptions {
    preserve_insert_back_link: bool,
    extend_candidates: bool,
    prefer_newer_tie: bool,
    trace_pairs: bool,
    selection: SelectionPolicy,
    cache_insertion_pairs: bool,
}

#[cfg(test)]
impl ConstructionOptions {
    fn baseline() -> Self {
        Self {
            preserve_insert_back_link: false,
            extend_candidates: false,
            prefer_newer_tie: false,
            trace_pairs: false,
            selection: SelectionPolicy::current(),
            cache_insertion_pairs: false,
        }
    }
}

impl<'a> HnswIndex<'a> {
    pub fn build(collection: &'a Collection, params: BuildParams) -> Result<Self, GraphError> {
        Self::build_experiment(
            collection,
            params,
            ConstructionOptions {
                preserve_insert_back_link: false,
                extend_candidates: false,
                prefer_newer_tie: false,
                trace_pairs: false,
                selection: SelectionPolicy::current(),
                cache_insertion_pairs: false,
            },
        )
    }

    /// Opt-in build that keeps one incoming edge when pruning would leave a new
    /// node with in-degree zero. [`Self::build`] does not do this.
    ///
    /// On the 10,000 by 768 clustered graph this recovered three nodes and left
    /// recall unchanged. It is not a general repair.
    pub fn build_keeping_an_in_edge(
        collection: &'a Collection,
        params: BuildParams,
    ) -> Result<Self, GraphError> {
        Self::build_experiment(
            collection,
            params,
            ConstructionOptions {
                preserve_insert_back_link: true,
                extend_candidates: false,
                prefer_newer_tie: false,
                trace_pairs: false,
                selection: SelectionPolicy::current(),
                cache_insertion_pairs: false,
            },
        )
    }

    /// Opt-in build. Equal construction costs prefer the later row instead of the
    /// smaller logical id. Search results still prefer the smaller logical id.
    /// [`Self::build`] does not do this.
    pub fn build_preferring_newer_ties(
        collection: &'a Collection,
        params: BuildParams,
    ) -> Result<Self, GraphError> {
        Self::build_experiment(
            collection,
            params,
            ConstructionOptions {
                preserve_insert_back_link: false,
                extend_candidates: false,
                prefer_newer_tie: true,
                trace_pairs: false,
                selection: SelectionPolicy::current(),
                cache_insertion_pairs: false,
            },
        )
    }

    /// Opt-in construction. [`Self::build`] keeps [`SelectionPolicy::current`] and does not cache pair scores.
    /// When enabled, the per-insertion cache retains at most 4,096 pair entries;
    /// allocation failure is returned as [`GraphError::Capacity`].
    pub fn build_selecting(
        collection: &'a Collection,
        params: BuildParams,
        selection: SelectionPolicy,
        prefer_newer_tie: bool,
        cache_insertion_pairs: bool,
    ) -> Result<Self, GraphError> {
        Self::build_experiment(
            collection,
            params,
            ConstructionOptions {
                preserve_insert_back_link: false,
                extend_candidates: false,
                prefer_newer_tie,
                trace_pairs: false,
                selection,
                cache_insertion_pairs,
            },
        )
    }

    /// Same construction as [`Self::build`], plus how many stored-row pairs were scored.
    ///
    /// The map lives only for this build, then it is dropped. Search does not keep it.
    pub fn build_tracing_pairs(
        collection: &'a Collection,
        params: BuildParams,
    ) -> Result<(Self, PairTrace), GraphError> {
        let mut index = Self::build_experiment(
            collection,
            params,
            ConstructionOptions {
                preserve_insert_back_link: false,
                extend_candidates: false,
                prefer_newer_tie: false,
                trace_pairs: true,
                selection: SelectionPolicy::current(),
                cache_insertion_pairs: false,
            },
        )?;
        let counts = index.pair_counts.take().ok_or(GraphError::Structure)?;
        let evaluations = counts
            .values()
            .try_fold(0u64, |sum, count| sum.checked_add(u64::from(count.total)));
        let Some(evaluations) = evaluations else {
            return Err(GraphError::Capacity);
        };
        let stored_evaluations = index.trace_stored_evaluations;
        let stored_unique = index.trace_stored_unique;
        let stored_repeats_within = index.trace_stored_within;
        let stored_repeats_across = index.trace_stored_across;
        Ok((
            index,
            PairTrace {
                evaluations,
                unique_pairs: counts.len() as u64,
                stored_evaluations,
                stored_unique,
                stored_repeats_within,
                stored_repeats_across,
            },
        ))
    }

    /// `preserve_insert_back_link` adds one reverse edge when a new node would
    /// otherwise have in-degree zero. `extend_candidates` adds one hop of
    /// already-inserted neighbours before selection. Both default off.
    fn build_experiment(
        collection: &'a Collection,
        params: BuildParams,
        options: ConstructionOptions,
    ) -> Result<Self, GraphError> {
        let layout = GraphLayout::plan(collection, params.graph)?;
        let mut index = Self {
            layout,
            entry: None,
            scores: 0,
            expansions: 0,
            prunes: 0,
            pruned_back_links: 0,
            inserting: None,
            preserve_insert_back_link: options.preserve_insert_back_link,
            extend_candidates: options.extend_candidates,
            prefer_newer_tie: options.prefer_newer_tie,
            stored_norms: cosine_norms(collection),
            repaired_edges: 0,
            displaced_by_repair: 0,
            pair_scores: 0,
            pair_counts: if options.trace_pairs {
                Some(std::collections::HashMap::new())
            } else {
                None
            },
            trace_stored_evaluations: 0,
            trace_stored_unique: 0,
            trace_stored_within: 0,
            trace_stored_across: 0,
            equal_cost_is_diverse: options.selection.equal_cost_is_diverse,
            keep_rejected: options.selection.keep_rejected,
            keep_short_lists: options.selection.keep_short_lists,
            cache_insertion_pairs: options.cache_insertion_pairs,
            cache_hits: 0,
            cache_misses: 0,
            cache_peak_entries: 0,
            cache_peak_capacity: 0,
        };
        index.construct(params.ef_construction)?;
        index.prefer_newer_tie = false;
        index.validate()?;
        Ok(index)
    }

    /// After construction, give an unreachable layer-0 node one incoming edge
    /// from a neighbour it already points at, when that neighbour is reachable
    /// and the edge fits the degree cap without dropping a closer neighbour.
    ///
    /// [`Self::build`] does not call this. Equal cost does not replace an
    /// existing neighbour.
    pub fn experimental_restore_unreachable_in_edges(
        &mut self,
    ) -> Result<InEdgeRepair, GraphError> {
        let count = self.len();
        let reachable = self.layer0_reachable_mask()?;
        let cap = usize::try_from(self.layout.params.neighbour_capacity(0)?)
            .map_err(|_| GraphError::Capacity)?;
        let mut repair = InEdgeRepair {
            unreachable: reachable.iter().filter(|seen| !**seen).count() as u64,
            added: 0,
            displaced: 0,
            skipped: 0,
        };
        let candidates: Vec<u32> = (0..count as u32)
            .filter(|node| !reachable[*node as usize])
            .collect();
        for node in candidates {
            let outs = self.copied_neighbours(node, 0)?;
            let mut best: Option<(f64, u64, u32)> = None;
            for neighbor in outs {
                if !reachable[neighbor as usize] {
                    continue;
                }
                let cost = self.row_cost(node, neighbor)?;
                let id = self.layout.logical_id(neighbor)?;
                let replace = match best {
                    None => true,
                    Some((best_cost, best_id, _)) => {
                        cmp_cost(cost, best_cost) == Ordering::Less
                            || (cmp_cost(cost, best_cost) == Ordering::Equal && id < best_id)
                    }
                };
                if replace {
                    best = Some((cost, id, neighbor));
                }
            }
            let Some((cost, _, neighbor)) = best else {
                repair.skipped = repair.skipped.checked_add(1).ok_or(GraphError::Capacity)?;
                continue;
            };
            if self.layout.neighbours(neighbor, 0)?.contains(&node) {
                continue;
            }
            if self.layout.neighbours(neighbor, 0)?.len() < cap {
                self.layout.links[neighbor as usize][0]
                    .try_reserve(1)
                    .map_err(|_| GraphError::Capacity)?;
                self.layout.links[neighbor as usize][0].push(node);
                repair.added = repair.added.checked_add(1).ok_or(GraphError::Capacity)?;
                continue;
            }
            let snapshot = self.copied_neighbours(neighbor, 0)?;
            let mut worst_at = 0usize;
            let mut worst: Option<(f64, u64)> = None;
            for (index, &other) in snapshot.iter().enumerate() {
                let other_cost = self.row_cost(neighbor, other)?;
                let id = self.layout.logical_id(other)?;
                let further = match worst {
                    None => true,
                    Some((worst_cost, worst_id)) => {
                        cmp_cost(other_cost, worst_cost) == Ordering::Greater
                            || (cmp_cost(other_cost, worst_cost) == Ordering::Equal
                                && id > worst_id)
                    }
                };
                if further {
                    worst = Some((other_cost, id));
                    worst_at = index;
                }
            }
            let Some((worst_cost, _)) = worst else {
                repair.skipped = repair.skipped.checked_add(1).ok_or(GraphError::Capacity)?;
                continue;
            };
            if cmp_cost(cost, worst_cost) != Ordering::Less {
                repair.skipped = repair.skipped.checked_add(1).ok_or(GraphError::Capacity)?;
                continue;
            }
            self.layout.links[neighbor as usize][0][worst_at] = node;
            repair.added = repair.added.checked_add(1).ok_or(GraphError::Capacity)?;
            repair.displaced = repair
                .displaced
                .checked_add(1)
                .ok_or(GraphError::Capacity)?;
        }
        Ok(repair)
    }

    /// Protect a layer-0 tree from the entry, then add a reverse edge to an
    /// unreachable node when that node already points at a reachable neighbour
    /// and the slot is free or held by a non-tree neighbour that is not strictly
    /// closer. [`Self::build`] does not call this. The entry point is left as it is.
    pub fn experimental_protect_layer0_reach(&mut self) -> Result<BackboneRepair, GraphError> {
        let count = self.len();
        let Some(entry) = self.entry else {
            return Ok(BackboneRepair {
                reachable_before: 0,
                reachable_after: 0,
                added: 0,
                displaced: 0,
                skipped: 0,
                lost: 0,
            });
        };
        let mut seen = vec![false; count];
        let mut children: Vec<Vec<u32>> = vec![Vec::new(); count];
        let mut queue = std::collections::VecDeque::new();
        seen[entry as usize] = true;
        queue.push_back(entry);
        while let Some(node) = queue.pop_front() {
            for &next in self.layout.neighbours(node, 0)? {
                if !seen[next as usize] {
                    seen[next as usize] = true;
                    children[node as usize].push(next);
                    queue.push_back(next);
                }
            }
        }
        let before = seen.iter().filter(|item| **item).count() as u64;
        let cap = usize::try_from(self.layout.params.neighbour_capacity(0)?)
            .map_err(|_| GraphError::Capacity)?;
        let mut added = 0u64;
        let mut displaced = 0u64;
        let mut skipped = 0u64;
        let mut guard = 0u32;
        loop {
            guard = guard.saturating_add(1);
            if guard > count as u32 + 1 {
                break;
            }
            let pending: Vec<u32> = (0..count as u32)
                .filter(|node| !seen[*node as usize])
                .collect();
            if pending.is_empty() {
                break;
            }
            let mut progressed = false;
            for node in pending {
                let outs = self.copied_neighbours(node, 0)?;
                let mut best: Option<(f64, u32)> = None;
                for neighbor in outs {
                    if !seen[neighbor as usize] {
                        continue;
                    }
                    let cost = self.row_cost(node, neighbor)?;
                    let replace = match best {
                        None => true,
                        Some((best_cost, best_node)) => {
                            cmp_cost(cost, best_cost) == Ordering::Less
                                || (cmp_cost(cost, best_cost) == Ordering::Equal
                                    && neighbor < best_node)
                        }
                    };
                    if replace {
                        best = Some((cost, neighbor));
                    }
                }
                let Some((cost, neighbor)) = best else {
                    skipped = skipped.checked_add(1).ok_or(GraphError::Capacity)?;
                    continue;
                };
                if self.layout.neighbours(neighbor, 0)?.contains(&node) {
                    seen[node as usize] = true;
                    progressed = true;
                    continue;
                }
                if self.layout.neighbours(neighbor, 0)?.len() < cap {
                    self.layout.links[neighbor as usize][0]
                        .try_reserve(1)
                        .map_err(|_| GraphError::Capacity)?;
                    self.layout.links[neighbor as usize][0].push(node);
                    children[neighbor as usize].push(node);
                    seen[node as usize] = true;
                    added = added.checked_add(1).ok_or(GraphError::Capacity)?;
                    progressed = true;
                    continue;
                }
                let snapshot = self.copied_neighbours(neighbor, 0)?;
                let mut worst_at = None;
                let mut worst: Option<(f64, u32)> = None;
                for (index, &other) in snapshot.iter().enumerate() {
                    if children[neighbor as usize].contains(&other) {
                        continue;
                    }
                    let other_cost = self.row_cost(neighbor, other)?;
                    let further = match worst {
                        None => true,
                        Some((worst_cost, worst_node)) => {
                            cmp_cost(other_cost, worst_cost) == Ordering::Greater
                                || (cmp_cost(other_cost, worst_cost) == Ordering::Equal
                                    && other > worst_node)
                        }
                    };
                    if further {
                        worst = Some((other_cost, other));
                        worst_at = Some(index);
                    }
                }
                let (Some(worst_at), Some((worst_cost, _))) = (worst_at, worst) else {
                    skipped = skipped.checked_add(1).ok_or(GraphError::Capacity)?;
                    continue;
                };
                if cmp_cost(cost, worst_cost) == Ordering::Greater {
                    skipped = skipped.checked_add(1).ok_or(GraphError::Capacity)?;
                    continue;
                }
                self.layout.links[neighbor as usize][0][worst_at] = node;
                children[neighbor as usize].push(node);
                seen[node as usize] = true;
                added = added.checked_add(1).ok_or(GraphError::Capacity)?;
                displaced = displaced.checked_add(1).ok_or(GraphError::Capacity)?;
                progressed = true;
            }
            if !progressed {
                break;
            }
            skipped = 0;
        }
        let after_mask = self.layer0_reachable_mask()?;
        let reachable_after = after_mask.iter().filter(|item| **item).count() as u64;
        let lost = (0..count)
            .filter(|node| seen[*node] && !after_mask[*node])
            .count() as u64;
        Ok(BackboneRepair {
            reachable_before: before,
            reachable_after,
            added,
            displaced,
            skipped,
            lost,
        })
    }

    fn layer0_reachable_mask(&self) -> Result<Vec<bool>, GraphError> {
        let count = self.len();
        let mut seen = vec![false; count];
        let Some(entry) = self.entry else {
            return Ok(seen);
        };
        let mut stack = vec![entry];
        seen[entry as usize] = true;
        while let Some(node) = stack.pop() {
            let Ok(neighbors) = self.layout.neighbours(node, 0) else {
                continue;
            };
            for &next in neighbors {
                if !seen[next as usize] {
                    seen[next as usize] = true;
                    stack.push(next);
                }
            }
        }
        Ok(seen)
    }

    fn row_cost(&self, left: u32, right: u32) -> Result<f64, GraphError> {
        let left_row = self
            .layout
            .collection
            .row_at(left as usize)
            .ok_or(GraphError::Node)?;
        let right_row = self
            .layout
            .collection
            .row_at(right as usize)
            .ok_or(GraphError::Node)?;
        let score = score_stored(self.layout.collection.metric(), left_row, right_row)
            .map_err(|_| GraphError::NonFinite)?;
        navigation_cost(self.layout.collection.metric(), score).map_err(|_| GraphError::NonFinite)
    }

    pub fn len(&self) -> usize {
        self.layout.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    pub fn entry(&self) -> Option<u32> {
        self.entry
    }

    pub fn level(&self, node: u32) -> Result<u32, GraphError> {
        self.layout.level(node)
    }

    pub fn logical_id(&self, node: u32) -> Result<u64, GraphError> {
        self.layout.logical_id(node)
    }

    pub fn highest_layer(&self) -> Option<u32> {
        self.layout.highest_layer()
    }

    pub fn layer_population(&self, layer: u32) -> usize {
        self.layout.layer_population(layer)
    }

    pub fn neighbours(&self, node: u32, layer: u32) -> Result<&[u32], GraphError> {
        self.layout.neighbours(node, layer)
    }

    pub fn stats(&self) -> BuildStats {
        BuildStats {
            score_evaluations: self.scores,
            expansions: self.expansions,
            prunes: self.prunes,
            pruned_back_links: self.pruned_back_links,
            repaired_edges: self.repaired_edges,
            displaced_by_repair: self.displaced_by_repair,
            pair_scores: self.pair_scores,
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            cache_peak_entries: self.cache_peak_entries,
            cache_peak_capacity: self.cache_peak_capacity,
        }
    }

    /// Allocated level table and neighbour lists. Logical adjacency counts used slots only.
    pub fn footprint(&self) -> GraphFootprint {
        let mut layer_lists = 0usize;
        let mut layer_list_capacity = 0usize;
        let mut adjacency_len = 0usize;
        let mut adjacency_capacity = 0usize;
        for node in &self.layout.links {
            layer_lists += node.len();
            layer_list_capacity += node.capacity();
            for layer in node {
                adjacency_len += layer.len();
                adjacency_capacity += layer.capacity();
            }
        }
        GraphFootprint {
            nodes: self.layout.links.len(),
            node_capacity: self.layout.links.capacity(),
            level_len: self.layout.levels.len(),
            level_capacity: self.layout.levels.capacity(),
            layer_lists,
            layer_list_capacity,
            adjacency_len,
            adjacency_capacity,
            cosine_norm_capacity: self.stored_norms.capacity(),
        }
    }

    /// Approximate nearest neighbours already linked in this index.
    ///
    /// Checks, in order: `k == 0`, the query length, a non-finite component,
    /// a zero-norm cosine query, then `ef_search`. `ef_search` must be at least
    /// 1, at most [`MAX_EF_SEARCH`], and at least `min(k, len)` when the index
    /// is not empty. A value below that minimum is rejected. It is not raised.
    /// An empty index with a valid query returns no hits. The walk may return
    /// fewer than `k` hits when it cannot reach that many nodes. It does not
    /// scan the collection to fill the gap. Each hit's score is the public
    /// metric score. The smaller logical id breaks an equal cost, including
    /// `+0` and `-0`.
    pub fn search(&self, query: &[f32], k: usize, ef_search: u32) -> Result<Vec<Hit>, Error> {
        crate::search::SearchBackend::Hnsw {
            index: self,
            ef_search,
        }
        .search(query, k)
    }

    /// Same walk as [`Self::search`], plus the counters for that one call.
    ///
    /// `visited_nodes` is the number of distinct rows scored against this query.
    /// It matches `score_evaluations` for a vector query. `upper_visits` and
    /// `base_visits` can be larger, because one row can be entered on more than
    /// one layer and is still scored once. These counts are not a latency.
    pub fn search_with_stats(
        &self,
        query: &[f32],
        k: usize,
        ef_search: u32,
    ) -> Result<(Vec<Hit>, SearchStats), Error> {
        self.search_prepared(query, k, ef_search, None, false, false)
    }

    /// Same results as [`Self::search_with_stats`]. `copy_adjacency` allocates a
    /// neighbour snapshot on each expansion so a benchmark can time that copy.
    pub fn search_with_adjacency_copy(
        &self,
        query: &[f32],
        k: usize,
        ef_search: u32,
        copy_adjacency: bool,
    ) -> Result<(Vec<Hit>, SearchStats), Error> {
        self.search_prepared(query, k, ef_search, None, copy_adjacency, false)
    }

    /// Benchmark control matching allocation and copying a neighbour list per expansion.
    pub fn search_with_allocating_adjacency_copy(
        &self,
        query: &[f32],
        k: usize,
        ef_search: u32,
    ) -> Result<(Vec<Hit>, SearchStats), Error> {
        self.search_prepared(query, k, ef_search, None, true, false)
    }

    /// Reuse `workspace` for this search. The workspace must have been reserved
    /// for this index's node count. A fresh [`Self::search`] does not share it.
    pub fn search_with_workspace(
        &self,
        query: &[f32],
        k: usize,
        ef_search: u32,
        workspace: &mut SearchWorkspace,
    ) -> Result<(Vec<Hit>, SearchStats), Error> {
        self.search_prepared(query, k, ef_search, Some(workspace), false, false)
    }

    fn search_prepared(
        &self,
        query: &[f32],
        k: usize,
        ef_search: u32,
        workspace: Option<&mut SearchWorkspace>,
        copy_adjacency: bool,
        allocating_copy: bool,
    ) -> Result<(Vec<Hit>, SearchStats), Error> {
        if k == 0 {
            return Err(Error::EmptyK);
        }
        let collection = self.layout.collection;
        if query.len() != collection.dimension() {
            return Err(Error::DimensionMismatch {
                left: query.len(),
                right: collection.dimension(),
            });
        }
        if query.iter().any(|component| !component.is_finite()) {
            return Err(Error::NonFinite);
        }
        if collection.metric() == crate::Metric::Cosine && euclidean_norm(query) == 0.0 {
            return Err(Error::ZeroNorm);
        }
        let len = self.len();
        if ef_search == 0 || ef_search > MAX_EF_SEARCH {
            return Err(Error::InvalidEf);
        }
        let effective = k.min(len);
        if len > 0 {
            let effective = u32::try_from(effective).map_err(|_| Error::Capacity)?;
            if ef_search < effective {
                return Err(Error::InvalidEf);
            }
        }
        if len == 0 {
            return Ok((
                Vec::new(),
                SearchStats {
                    visited_nodes: 0,
                    score_evaluations: 0,
                    expansions: 0,
                    upper_visits: 0,
                    base_visits: 0,
                    returned: 0,
                },
            ));
        }
        let mut owned;
        let scratch = if let Some(workspace) = workspace {
            if workspace.scratch.visit_stamp.len() != len {
                return Err(Error::Capacity);
            }
            &mut workspace.scratch
        } else {
            owned = Scratch::reserve(len).map_err(search_error)?;
            &mut owned
        };
        scratch.copy_adjacency = copy_adjacency;
        scratch.allocating_copy = allocating_copy;
        scratch.prepare_search();
        if !self.stored_norms.is_empty() {
            scratch.query_norm = Some(euclidean_norm(query));
        }
        let mut tally = Tally {
            scores: 0,
            expansions: 0,
        };
        let entry = self.entry.ok_or(Error::Graph)?;
        let top = self.level(entry).map_err(search_error)?;
        let mut entries = vec![entry];
        if top > 0 {
            let mut layer = top;
            loop {
                let found = self
                    .explore(
                        &entries,
                        1,
                        layer,
                        Probe::Vector(query),
                        &mut *scratch,
                        &mut tally,
                    )
                    .map_err(search_error)?;
                entries = found.into_iter().map(|rank| rank.node).collect();
                if layer == 1 {
                    break;
                }
                layer -= 1;
            }
        }
        let found = self
            .explore(
                &entries,
                ef_search as usize,
                0,
                Probe::Vector(query),
                &mut *scratch,
                &mut tally,
            )
            .map_err(search_error)?;
        let take = k.min(found.len());
        let mut hits = Vec::new();
        hits.try_reserve(take).map_err(|_| Error::Capacity)?;
        for rank in found.into_iter().take(take) {
            hits.push(Hit {
                id: rank.id,
                score: rank.score,
            });
        }
        let stats = SearchStats {
            visited_nodes: scratch.unique_scores,
            score_evaluations: tally.scores,
            expansions: tally.expansions,
            upper_visits: scratch.upper_visits,
            base_visits: scratch.base_visits,
            returned: hits.len(),
        };
        Ok((hits, stats))
    }

    /// Layer-0 nodes that a directed walk from the active entry does not reach.
    pub fn unreachable_nodes(&self) -> Result<Vec<u32>, GraphError> {
        let Some(entry) = self.entry else {
            return Ok(Vec::new());
        };
        let count = self.layout.len();
        let mut seen = Vec::new();
        seen.try_reserve(count).map_err(|_| GraphError::Capacity)?;
        seen.resize(count, false);
        let mut stack = Vec::new();
        stack.try_reserve(count).map_err(|_| GraphError::Capacity)?;
        stack.push(entry);
        seen[entry as usize] = true;
        while let Some(node) = stack.pop() {
            let Ok(neighbors) = self.layout.neighbours(node, 0) else {
                continue;
            };
            for &next in neighbors {
                let Some(slot) = seen.get_mut(next as usize) else {
                    continue;
                };
                if !*slot {
                    *slot = true;
                    stack.push(next);
                }
            }
        }
        Ok((0..count as u32)
            .filter(|node| !seen[*node as usize])
            .collect())
    }

    fn construct(&mut self, ef_construction: u32) -> Result<(), GraphError> {
        let count = self.layout.len();
        let mut scratch = Scratch::reserve(count)?;
        scratch.pair_counts = self.pair_counts.take();
        let ef = usize::try_from(ef_construction).map_err(|_| GraphError::Capacity)?;
        let target = usize::try_from(self.layout.params.m).map_err(|_| GraphError::Capacity)?;
        // A few progress lines for a long cloud build. Unset, this is one branch per row.
        let progress = std::env::var_os("VECTORFORGE_BUILD_PROGRESS").is_some();
        let step = 2_500u32;
        for node in 0..count as u32 {
            self.insert_node(node, ef, target, &mut scratch)?;
            if progress && count > 0 && (node + 1).is_multiple_of(step) {
                eprintln!("hnsw build inserted {}/{count}", node + 1);
            }
        }
        if progress {
            eprintln!("hnsw build inserted {count}/{count}");
        }
        self.pair_counts = scratch.pair_counts.take();
        self.trace_stored_evaluations = scratch.trace_stored_evaluations;
        self.trace_stored_unique = scratch.trace_stored_unique;
        self.trace_stored_within = scratch.trace_stored_within;
        self.trace_stored_across = scratch.trace_stored_across;
        self.cache_hits = scratch.cache_hits;
        self.cache_misses = scratch.cache_misses;
        self.cache_peak_entries = scratch.cache_peak_entries;
        self.cache_peak_capacity = scratch.cache_peak_capacity;
        Ok(())
    }

    fn insert_node(
        &mut self,
        node: u32,
        ef: usize,
        target: usize,
        scratch: &mut Scratch,
    ) -> Result<(), GraphError> {
        self.inserting = Some(node);
        scratch.insert_node = node;
        scratch.pair_cache.clear();
        if self.entry.is_none() {
            self.entry = Some(node);
            self.inserting = None;
            return Ok(());
        }
        scratch.begin_query(node);
        let level = self.layout.level(node)?;
        let entry = self.entry.ok_or(GraphError::Structure)?;
        let top = self.layout.level(entry)?;
        let mut entries = vec![entry];
        if top > level {
            let mut layer = top;
            loop {
                entries = self.explore_rows(&entries, 1, layer, node, scratch)?;
                if layer == level + 1 {
                    break;
                }
                layer -= 1;
            }
        }
        let mut layer = level.min(top);
        loop {
            let found = self.explore_rows(&entries, ef, layer, node, scratch)?;
            let extended;
            let pool = if self.extend_candidates {
                extended = self.extend_pool(node, layer, &found, scratch)?;
                extended.as_slice()
            } else {
                found.as_slice()
            };
            let selected = self.select(node, pool, target, scratch)?;
            for neighbor in selected {
                self.link(node, neighbor, layer, scratch)?;
            }
            entries = found;
            if layer == 0 {
                break;
            }
            layer -= 1;
        }
        if self.preserve_insert_back_link {
            self.keep_one_in_edge(node, scratch)?;
        }
        let result = self.consider_entry(node);
        self.inserting = None;
        result
    }

    /// One hop beyond the searched candidates, limited to nodes already on
    /// `layer`. The pool is ordered by navigation cost. The bound is `2M`
    /// extra nodes per original candidate.
    fn extend_pool(
        &mut self,
        node: u32,
        layer: u32,
        found: &[u32],
        scratch: &mut Scratch,
    ) -> Result<Vec<u32>, GraphError> {
        let mut seen = vec![false; self.len()];
        let mut pool = Vec::new();
        for &candidate in found {
            if candidate == node || seen[candidate as usize] {
                continue;
            }
            seen[candidate as usize] = true;
            pool.push(candidate);
        }
        let originals = pool.clone();
        let extra = usize::try_from(self.layout.params.m.saturating_mul(2))
            .map_err(|_| GraphError::Capacity)?;
        let bound = originals
            .len()
            .saturating_mul(extra)
            .saturating_add(originals.len());
        for candidate in originals {
            if pool.len() >= bound {
                break;
            }
            let neighbors = self.layout.neighbours(candidate, layer)?;
            for &neighbor in neighbors {
                if pool.len() >= bound {
                    break;
                }
                if neighbor == node || seen[neighbor as usize] {
                    continue;
                }
                if self.layout.level(neighbor)? < layer {
                    continue;
                }
                seen[neighbor as usize] = true;
                pool.push(neighbor);
            }
        }
        let mut ranked = Vec::new();
        ranked
            .try_reserve(pool.len())
            .map_err(|_| GraphError::Capacity)?;
        for candidate in pool {
            ranked.push(Rank {
                score: 0.0,
                cost: self.navigation(node, candidate, scratch)?,
                id: self.tie_key(candidate)?,
                node: candidate,
            });
        }
        ranked.sort();
        Ok(ranked.into_iter().map(|rank| rank.node).collect())
    }

    /// If pruning removed every reverse edge, put one back on the nearest
    /// layer-0 neighbour, replacing that neighbour's furthest link when the
    /// degree cap is already full. This is off unless the experiment flag is set.
    fn keep_one_in_edge(&mut self, node: u32, scratch: &mut Scratch) -> Result<(), GraphError> {
        if self.incoming_on_layer(node, 0)? > 0 {
            return Ok(());
        }
        let outs = self.copied_neighbours(node, 0)?;
        let mut best: Option<(f64, u64, u32)> = None;
        for neighbor in outs {
            let cost = self.navigation(node, neighbor, scratch)?;
            let id = self.layout.logical_id(neighbor)?;
            let replace = match best {
                None => true,
                Some((best_cost, best_id, _)) => {
                    cmp_cost(cost, best_cost) == Ordering::Less
                        || (cmp_cost(cost, best_cost) == Ordering::Equal && id < best_id)
                }
            };
            if replace {
                best = Some((cost, id, neighbor));
            }
        }
        let Some((_, _, neighbor)) = best else {
            return Ok(());
        };
        let cap = usize::try_from(self.layout.params.neighbour_capacity(0)?)
            .map_err(|_| GraphError::Capacity)?;
        let list_snapshot = self.copied_neighbours(neighbor, 0)?;
        if list_snapshot.contains(&node) {
            return Ok(());
        }
        if list_snapshot.len() < cap {
            let list = &mut self.layout.links[neighbor as usize][0];
            list.try_reserve(1).map_err(|_| GraphError::Capacity)?;
            list.push(node);
            self.repaired_edges = self
                .repaired_edges
                .checked_add(1)
                .ok_or(GraphError::Capacity)?;
            return Ok(());
        }
        let mut worst_at = 0usize;
        let mut worst: Option<(f64, u64)> = None;
        for (index, &other) in list_snapshot.iter().enumerate() {
            let cost = self.navigation(neighbor, other, scratch)?;
            let id = self.layout.logical_id(other)?;
            let replace = match worst {
                None => true,
                Some((worst_cost, worst_id)) => {
                    cmp_cost(cost, worst_cost) == Ordering::Greater
                        || (cmp_cost(cost, worst_cost) == Ordering::Equal && id > worst_id)
                }
            };
            if replace {
                worst = Some((cost, id));
                worst_at = index;
            }
        }
        self.layout.links[neighbor as usize][0][worst_at] = node;
        self.repaired_edges = self
            .repaired_edges
            .checked_add(1)
            .ok_or(GraphError::Capacity)?;
        self.displaced_by_repair = self
            .displaced_by_repair
            .checked_add(1)
            .ok_or(GraphError::Capacity)?;
        Ok(())
    }

    fn incoming_on_layer(&self, node: u32, layer: u32) -> Result<usize, GraphError> {
        let mut count = 0usize;
        for other in 0..self.len() as u32 {
            if self.layout.level(other)? < layer {
                continue;
            }
            if self.layout.neighbours(other, layer)?.contains(&node) {
                count += 1;
            }
        }
        Ok(count)
    }

    fn consider_entry(&mut self, node: u32) -> Result<(), GraphError> {
        let Some(current) = self.entry else {
            self.entry = Some(node);
            return Ok(());
        };
        let node_level = self.layout.level(node)?;
        let current_level = self.layout.level(current)?;
        let node_id = self.layout.logical_id(node)?;
        let current_id = self.layout.logical_id(current)?;
        if node_level > current_level || (node_level == current_level && node_id < current_id) {
            self.entry = Some(node);
        }
        Ok(())
    }

    fn explore_rows(
        &mut self,
        entries: &[u32],
        ef: usize,
        layer: u32,
        query: u32,
        scratch: &mut Scratch,
    ) -> Result<Vec<u32>, GraphError> {
        let mut tally = Tally {
            scores: self.scores,
            expansions: self.expansions,
        };
        let found = self.explore(entries, ef, layer, Probe::Row(query), scratch, &mut tally)?;
        self.scores = tally.scores;
        self.expansions = tally.expansions;
        Ok(found.into_iter().map(|rank| rank.node).collect())
    }

    fn explore(
        &self,
        entries: &[u32],
        ef: usize,
        layer: u32,
        probe: Probe<'_>,
        scratch: &mut Scratch,
        tally: &mut Tally,
    ) -> Result<Vec<Rank>, GraphError> {
        scratch.begin_visit();
        scratch.frontier.clear();
        scratch.retained.clear();
        if scratch.frontier.capacity() < ef {
            scratch
                .frontier
                .try_reserve(ef - scratch.frontier.len())
                .map_err(|_| GraphError::Capacity)?;
        }
        if scratch.retained.capacity() < ef {
            scratch
                .retained
                .try_reserve(ef - scratch.retained.len())
                .map_err(|_| GraphError::Capacity)?;
        }
        for &entry in entries {
            if matches!(probe, Probe::Row(query) if query == entry) {
                return Err(GraphError::Structure);
            }
            let rank = self.rank_probe(probe, entry, scratch, tally)?;
            scratch.visit(entry, layer)?;
            heap_push(&mut scratch.frontier, Reverse(rank))?;
            heap_push(&mut scratch.retained, rank)?;
        }
        while scratch.retained.len() > ef {
            scratch.retained.pop();
        }
        while let Some(Reverse(current)) = scratch.frontier.pop() {
            if let Some(furthest) = scratch.retained.peek()
                && scratch.retained.len() >= ef
                && cmp_cost(current.cost, furthest.cost) == Ordering::Greater
            {
                break;
            }
            tally.expansions = tally
                .expansions
                .checked_add(1)
                .ok_or(GraphError::Capacity)?;
            let degree = self.layout.neighbours(current.node, layer)?.len();
            if scratch.copy_adjacency {
                if scratch.allocating_copy {
                    let adjacent = self.layout.neighbours(current.node, layer)?.to_vec();
                    for neighbor in adjacent {
                        self.consider_neighbor(neighbor, ef, layer, probe, scratch, tally)?;
                    }
                    continue;
                }
                scratch.adjacent_copy.clear();
                scratch
                    .adjacent_copy
                    .try_reserve(degree)
                    .map_err(|_| GraphError::Capacity)?;
                scratch
                    .adjacent_copy
                    .extend_from_slice(self.layout.neighbours(current.node, layer)?);
                for index in 0..scratch.adjacent_copy.len() {
                    let neighbor = scratch.adjacent_copy[index];
                    self.consider_neighbor(neighbor, ef, layer, probe, scratch, tally)?;
                }
            } else {
                for index in 0..degree {
                    let neighbor = self.layout.neighbours(current.node, layer)?[index];
                    self.consider_neighbor(neighbor, ef, layer, probe, scratch, tally)?;
                }
            }
        }
        let mut found = Vec::new();
        found
            .try_reserve(scratch.retained.len())
            .map_err(|_| GraphError::Capacity)?;
        while let Some(rank) = scratch.retained.pop() {
            found.push(rank);
        }
        found.sort();
        Ok(found)
    }

    fn consider_neighbor(
        &self,
        neighbor: u32,
        ef: usize,
        layer: u32,
        probe: Probe<'_>,
        scratch: &mut Scratch,
        tally: &mut Tally,
    ) -> Result<(), GraphError> {
        if matches!(probe, Probe::Row(query) if query == neighbor) || scratch.visited(neighbor) {
            return Ok(());
        }
        scratch.visit(neighbor, layer)?;
        let rank = self.rank_probe(probe, neighbor, scratch, tally)?;
        let accept = match scratch.retained.peek() {
            Some(furthest) if scratch.retained.len() >= ef => rank < *furthest,
            _ => true,
        };
        if accept {
            heap_push(&mut scratch.frontier, Reverse(rank))?;
            heap_push(&mut scratch.retained, rank)?;
            if scratch.retained.len() > ef {
                scratch.retained.pop();
            }
        }
        Ok(())
    }

    fn select(
        &mut self,
        query: u32,
        candidates: &[u32],
        target: usize,
        scratch: &mut Scratch,
    ) -> Result<Vec<u32>, GraphError> {
        if self.keep_short_lists && candidates.len() < target {
            let mut kept = Vec::new();
            kept.try_reserve(candidates.len())
                .map_err(|_| GraphError::Capacity)?;
            for &candidate in candidates {
                if candidate == query {
                    return Err(GraphError::Structure);
                }
                kept.push(candidate);
            }
            return Ok(kept);
        }
        let mut selected = Vec::new();
        let mut rejected = Vec::new();
        selected
            .try_reserve(target.min(candidates.len()))
            .map_err(|_| GraphError::Capacity)?;
        for &candidate in candidates {
            if candidate == query {
                return Err(GraphError::Structure);
            }
            if selected.len() == target {
                break;
            }
            if self.diverse(query, candidate, &selected, scratch)? {
                selected.push(candidate);
            } else {
                rejected.push(candidate);
            }
        }
        if self.keep_rejected {
            for candidate in rejected {
                if selected.len() == target {
                    break;
                }
                selected.push(candidate);
            }
        }
        Ok(selected)
    }

    /// Keep `candidate` when it is nearer the node receiving links than it is to
    /// every neighbour already kept.
    ///
    /// The default policy rejects an equal cost. The hnswlib 0.8.0 policy
    /// rejects only when the distance to an already chosen neighbour is strictly
    /// smaller than the distance to the node being linked.
    fn diverse(
        &mut self,
        query: u32,
        candidate: u32,
        selected: &[u32],
        scratch: &mut Scratch,
    ) -> Result<bool, GraphError> {
        let to_query = self.navigation(query, candidate, scratch)?;
        for &chosen in selected {
            let to_chosen = self.navigation(candidate, chosen, scratch)?;
            let rejected = if self.equal_cost_is_diverse {
                cmp_cost(to_chosen, to_query) == Ordering::Less
            } else {
                cmp_cost(to_query, to_chosen) != Ordering::Less
            };
            if rejected {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn link(
        &mut self,
        left: u32,
        right: u32,
        layer: u32,
        scratch: &mut Scratch,
    ) -> Result<(), GraphError> {
        if left == right {
            return Err(GraphError::Structure);
        }
        self.push_neighbour(left, layer, right)?;
        self.push_neighbour(right, layer, left)?;
        let cap = usize::try_from(self.layout.params.neighbour_capacity(layer)?)
            .map_err(|_| GraphError::Capacity)?;
        if self.layout.neighbours(right, layer)?.len() > cap {
            self.prune(right, layer, cap, scratch)?;
        }
        Ok(())
    }

    fn push_neighbour(&mut self, node: u32, layer: u32, neighbor: u32) -> Result<(), GraphError> {
        let list = self
            .layout
            .links
            .get_mut(node as usize)
            .ok_or(GraphError::Node)?
            .get_mut(layer as usize)
            .ok_or(GraphError::Layer)?;
        if list.contains(&neighbor) {
            return Ok(());
        }
        list.try_reserve(1).map_err(|_| GraphError::Capacity)?;
        list.push(neighbor);
        Ok(())
    }

    fn prune(
        &mut self,
        node: u32,
        layer: u32,
        cap: usize,
        scratch: &mut Scratch,
    ) -> Result<(), GraphError> {
        let degree = self.layout.neighbours(node, layer)?.len();
        let mut ranked = Vec::new();
        ranked
            .try_reserve(degree)
            .map_err(|_| GraphError::Capacity)?;
        for index in 0..degree {
            let neighbor = self.layout.neighbours(node, layer)?[index];
            let cost = self.navigation(node, neighbor, scratch)?;
            let id = self.tie_key(neighbor)?;
            ranked.push(Rank {
                score: 0.0,
                cost,
                id,
                node: neighbor,
            });
        }
        ranked.sort();
        let candidates: Vec<u32> = ranked.into_iter().map(|rank| rank.node).collect();
        let chosen = self.select(node, &candidates, cap, scratch)?;
        if let Some(fresh) = self.inserting
            && fresh != node
            && candidates.contains(&fresh)
            && !chosen.contains(&fresh)
        {
            self.pruned_back_links = self
                .pruned_back_links
                .checked_add(1)
                .ok_or(GraphError::Capacity)?;
        }
        self.layout.links[node as usize][layer as usize] = chosen;
        self.prunes = self.prunes.checked_add(1).ok_or(GraphError::Capacity)?;
        Ok(())
    }

    fn copied_neighbours(&self, node: u32, layer: u32) -> Result<Vec<u32>, GraphError> {
        let list = self.layout.neighbours(node, layer)?;
        let mut copied = Vec::new();
        copied
            .try_reserve(list.len())
            .map_err(|_| GraphError::Capacity)?;
        copied.extend_from_slice(list);
        Ok(copied)
    }

    fn rank_probe(
        &self,
        probe: Probe<'_>,
        node: u32,
        scratch: &mut Scratch,
        tally: &mut Tally,
    ) -> Result<Rank, GraphError> {
        let (score, cost) = match probe {
            Probe::Row(query) => {
                let cost = scratch.cached_cost(
                    query,
                    node,
                    tally,
                    self.layout.collection,
                    &self.stored_norms,
                )?;
                (scratch.public[node as usize], cost)
            }
            Probe::Vector(query) => scratch.cached_vector(
                query,
                node,
                tally,
                self.layout.collection,
                &self.stored_norms,
            )?,
        };
        Ok(Rank {
            score,
            cost,
            id: self.tie_key(node)?,
            node,
        })
    }

    /// Construction may prefer the later row. Search prefers the smaller logical id.
    fn tie_key(&self, node: u32) -> Result<u64, GraphError> {
        if self.prefer_newer_tie {
            Ok(u64::from(u32::MAX - node))
        } else {
            self.layout.logical_id(node)
        }
    }

    /// Dot, cosine, and squared Euclidean costs are symmetric, so a cached
    /// query cost is valid from either side.
    fn navigation(
        &mut self,
        left: u32,
        right: u32,
        scratch: &mut Scratch,
    ) -> Result<f64, GraphError> {
        if scratch.query == Some(left) {
            let mut tally = Tally {
                scores: self.scores,
                expansions: 0,
            };
            let cost = scratch.cached_cost(
                left,
                right,
                &mut tally,
                self.layout.collection,
                &self.stored_norms,
            )?;
            self.scores = tally.scores;
            return Ok(cost);
        }
        if scratch.query == Some(right) {
            let mut tally = Tally {
                scores: self.scores,
                expansions: 0,
            };
            let cost = scratch.cached_cost(
                right,
                left,
                &mut tally,
                self.layout.collection,
                &self.stored_norms,
            )?;
            self.scores = tally.scores;
            return Ok(cost);
        }
        note_pair(scratch, left, right, true);
        if self.cache_insertion_pairs {
            let key = if left <= right {
                (left, right)
            } else {
                (right, left)
            };
            if let Some(cost) = scratch.pair_cache.get(&key).copied() {
                scratch.cache_hits = scratch.cache_hits.saturating_add(1);
                return Ok(cost);
            }
            let cacheable = scratch.pair_cache.len() < PAIR_CACHE_ENTRY_LIMIT;
            if cacheable {
                scratch
                    .pair_cache
                    .try_reserve(1)
                    .map_err(|_| GraphError::Capacity)?;
            }
            let cost = pair_navigation(self.layout.collection, left, right, &mut self.scores)?;
            if cacheable {
                scratch.pair_cache.insert(key, cost);
                scratch.cache_peak_entries =
                    scratch.cache_peak_entries.max(scratch.pair_cache.len());
                scratch.cache_peak_capacity = scratch
                    .cache_peak_capacity
                    .max(scratch.pair_cache.capacity());
            }
            scratch.cache_misses = scratch.cache_misses.saturating_add(1);
            self.pair_scores = self
                .pair_scores
                .checked_add(1)
                .ok_or(GraphError::Capacity)?;
            return Ok(cost);
        }
        self.pair_scores = self
            .pair_scores
            .checked_add(1)
            .ok_or(GraphError::Capacity)?;
        pair_navigation(self.layout.collection, left, right, &mut self.scores)
    }

    fn validate(&self) -> Result<(), GraphError> {
        if self.layout.is_empty() {
            return if self.entry.is_none() {
                Ok(())
            } else {
                Err(GraphError::Structure)
            };
        }
        let entry = self.entry.ok_or(GraphError::Structure)?;
        let entry_level = self.layout.level(entry)?;
        let entry_id = self.layout.logical_id(entry)?;
        let mut highest = 0u32;
        for node in 0..self.layout.len() as u32 {
            let level = self.layout.level(node)?;
            highest = highest.max(level);
            if level == entry_level && self.layout.logical_id(node)? < entry_id {
                return Err(GraphError::Structure);
            }
            for layer in 0..=level {
                let list = self.layout.neighbours(node, layer)?;
                let cap = usize::try_from(self.layout.params.neighbour_capacity(layer)?)
                    .map_err(|_| GraphError::Capacity)?;
                if list.len() > cap {
                    return Err(GraphError::Structure);
                }
                for (index, &neighbor) in list.iter().enumerate() {
                    if neighbor == node || list[..index].contains(&neighbor) {
                        return Err(GraphError::Structure);
                    }
                    if self.layout.level(neighbor)? < layer {
                        return Err(GraphError::Structure);
                    }
                }
            }
        }
        if entry_level != highest {
            return Err(GraphError::Structure);
        }
        Ok(())
    }
}

/// Smaller finite cost is nearer. `+0` and `-0` compare equal.
fn cmp_cost(left: f64, right: f64) -> Ordering {
    if left == right {
        Ordering::Equal
    } else {
        left.partial_cmp(&right)
            .expect("a finite navigation cost has an order")
    }
}

fn pair_navigation(
    collection: &Collection,
    left: u32,
    right: u32,
    scores: &mut u64,
) -> Result<f64, GraphError> {
    Ok(scored_rows(collection, left, right, scores)?.1)
}

fn scored_rows(
    collection: &Collection,
    left: u32,
    right: u32,
    scores: &mut u64,
) -> Result<(f64, f64), GraphError> {
    let left_row = collection.row_at(left as usize).ok_or(GraphError::Node)?;
    let right_row = collection.row_at(right as usize).ok_or(GraphError::Node)?;
    scored_slice(collection, left_row, right_row, scores)
}

fn scored_slice(
    collection: &Collection,
    left: &[f32],
    right: &[f32],
    scores: &mut u64,
) -> Result<(f64, f64), GraphError> {
    #[cfg(vectorforge_public_score)]
    let score =
        crate::score_pair(collection.metric(), left, right).map_err(|_| GraphError::NonFinite)?;
    #[cfg(not(vectorforge_public_score))]
    let score =
        score_stored(collection.metric(), left, right).map_err(|_| GraphError::NonFinite)?;
    *scores = scores.checked_add(1).ok_or(GraphError::Capacity)?;
    let cost = navigation_cost(collection.metric(), score).map_err(|_| GraphError::NonFinite)?;
    Ok((score, cost))
}

fn search_error(err: GraphError) -> Error {
    match err {
        GraphError::NonFinite => Error::NonFinite,
        GraphError::Capacity => Error::Capacity,
        _ => Error::Graph,
    }
}

#[derive(Clone, Copy)]
struct Rank {
    score: f64,
    cost: f64,
    id: u64,
    node: u32,
}

impl PartialEq for Rank {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost && self.id == other.id && self.node == other.node
    }
}

impl Eq for Rank {}

impl PartialOrd for Rank {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Rank {
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_cost(self.cost, other.cost)
            .then_with(|| self.id.cmp(&other.id))
            .then_with(|| self.node.cmp(&other.node))
    }
}

struct Tally {
    scores: u64,
    expansions: u64,
}

/// Counters from one approximate search. Not a latency measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchStats {
    pub visited_nodes: u64,
    pub score_evaluations: u64,
    pub expansions: u64,
    pub upper_visits: u64,
    pub base_visits: u64,
    pub returned: usize,
}

/// Scratch reused across searches of one index. It is not shared between threads.
///
/// Each search bumps the visit and score generations, so a previous query's
/// stamps are not treated as visits. The heaps keep their capacity and are cleared.
pub struct SearchWorkspace {
    scratch: Scratch,
}

impl SearchWorkspace {
    pub fn reserve(nodes: usize) -> Result<Self, Error> {
        Ok(Self {
            scratch: Scratch::reserve(nodes).map_err(search_error)?,
        })
    }

    /// Capacity-backed scratch bytes, excluding allocator metadata and returned hits.
    pub fn allocated_heap_bytes(&self) -> u64 {
        let scratch = &self.scratch;
        (scratch.visit_stamp.capacity() + scratch.cost_stamp.capacity()) as u64 * 4
            + (scratch.public.capacity() + scratch.cost.capacity()) as u64 * 8
            + (scratch.frontier.capacity() + scratch.retained.capacity()) as u64
                * std::mem::size_of::<Rank>() as u64
            + scratch.adjacent_copy.capacity() as u64 * 4
            + scratch.pair_cache.capacity() as u64 * std::mem::size_of::<((u32, u32), f64)>() as u64
    }
}

#[derive(Clone, Copy)]
enum Probe<'a> {
    Row(u32),
    Vector(&'a [f32]),
}

struct Scratch {
    visit_stamp: Vec<u32>,
    visit_generation: u32,
    cost_stamp: Vec<u32>,
    public: Vec<f64>,
    cost: Vec<f64>,
    query_generation: u32,
    query: Option<u32>,
    upper_visits: u64,
    base_visits: u64,
    unique_scores: u64,
    query_norm: Option<f64>,
    pair_counts: Option<std::collections::HashMap<(u32, u32), PairCount>>,
    insert_node: u32,
    trace_stored_evaluations: u64,
    trace_stored_unique: u64,
    trace_stored_within: u64,
    trace_stored_across: u64,
    frontier: BinaryHeap<Reverse<Rank>>,
    retained: BinaryHeap<Rank>,
    adjacent_copy: Vec<u32>,
    allocating_copy: bool,
    pair_cache: std::collections::HashMap<(u32, u32), f64>,
    cache_hits: u64,
    cache_misses: u64,
    cache_peak_entries: usize,
    cache_peak_capacity: usize,
    copy_adjacency: bool,
}

impl Scratch {
    fn reserve(count: usize) -> Result<Self, GraphError> {
        let mut visit_stamp = Vec::new();
        let mut cost_stamp = Vec::new();
        let mut public = Vec::new();
        let mut cost = Vec::new();
        visit_stamp
            .try_reserve(count)
            .map_err(|_| GraphError::Capacity)?;
        cost_stamp
            .try_reserve(count)
            .map_err(|_| GraphError::Capacity)?;
        public
            .try_reserve(count)
            .map_err(|_| GraphError::Capacity)?;
        cost.try_reserve(count).map_err(|_| GraphError::Capacity)?;
        visit_stamp.resize(count, 0);
        cost_stamp.resize(count, 0);
        public.resize(count, 0.0);
        cost.resize(count, 0.0);
        Ok(Self {
            visit_stamp,
            visit_generation: 0,
            cost_stamp,
            public,
            cost,
            query_generation: 0,
            query: None,
            upper_visits: 0,
            base_visits: 0,
            unique_scores: 0,
            query_norm: None,
            pair_counts: None,
            insert_node: 0,
            trace_stored_evaluations: 0,
            trace_stored_unique: 0,
            trace_stored_within: 0,
            trace_stored_across: 0,
            frontier: BinaryHeap::new(),
            retained: BinaryHeap::new(),
            adjacent_copy: Vec::new(),
            allocating_copy: false,
            pair_cache: std::collections::HashMap::new(),
            cache_hits: 0,
            cache_misses: 0,
            cache_peak_entries: 0,
            cache_peak_capacity: 0,
            copy_adjacency: false,
        })
    }

    fn prepare_search(&mut self) {
        self.upper_visits = 0;
        self.base_visits = 0;
        self.unique_scores = 0;
        self.query_norm = None;
        self.query = None;
        self.begin_vector();
    }

    fn begin_vector(&mut self) {
        self.query_generation = bump(&mut self.cost_stamp, self.query_generation);
        self.query = None;
    }

    fn begin_query(&mut self, query: u32) {
        if self.query == Some(query) {
            return;
        }
        self.query_generation = bump(&mut self.cost_stamp, self.query_generation);
        self.query = Some(query);
    }

    fn begin_visit(&mut self) {
        self.visit_generation = bump(&mut self.visit_stamp, self.visit_generation);
    }

    fn visit(&mut self, node: u32, layer: u32) -> Result<(), GraphError> {
        self.visit_stamp[node as usize] = self.visit_generation;
        if layer == 0 {
            self.base_visits = self
                .base_visits
                .checked_add(1)
                .ok_or(GraphError::Capacity)?;
        } else {
            self.upper_visits = self
                .upper_visits
                .checked_add(1)
                .ok_or(GraphError::Capacity)?;
        }
        Ok(())
    }

    fn visited(&self, node: u32) -> bool {
        self.visit_stamp[node as usize] == self.visit_generation
    }

    fn cached_cost(
        &mut self,
        query: u32,
        node: u32,
        tally: &mut Tally,
        collection: &Collection,
        norms: &[f64],
    ) -> Result<f64, GraphError> {
        if self.cost_stamp[node as usize] == self.query_generation {
            return Ok(self.cost[node as usize]);
        }
        let (score, cost) = scored_cached_rows(collection, query, node, norms, &mut tally.scores)?;
        note_pair(self, query, node, false);
        self.cost_stamp[node as usize] = self.query_generation;
        self.public[node as usize] = score;
        self.cost[node as usize] = cost;
        self.unique_scores = self
            .unique_scores
            .checked_add(1)
            .ok_or(GraphError::Capacity)?;
        Ok(cost)
    }

    fn cached_vector(
        &mut self,
        query: &[f32],
        node: u32,
        tally: &mut Tally,
        collection: &Collection,
        norms: &[f64],
    ) -> Result<(f64, f64), GraphError> {
        if self.cost_stamp[node as usize] == self.query_generation {
            return Ok((self.public[node as usize], self.cost[node as usize]));
        }
        let row = collection.row_at(node as usize).ok_or(GraphError::Node)?;
        let (score, cost) = scored_cached_query(
            collection,
            query,
            row,
            self.query_norm,
            norms.get(node as usize).copied(),
            &mut tally.scores,
        )?;
        self.cost_stamp[node as usize] = self.query_generation;
        self.public[node as usize] = score;
        self.cost[node as usize] = cost;
        self.unique_scores = self
            .unique_scores
            .checked_add(1)
            .ok_or(GraphError::Capacity)?;
        Ok((score, cost))
    }
}

fn cosine_norms(collection: &Collection) -> Vec<f64> {
    if collection.metric() != crate::Metric::Cosine {
        return Vec::new();
    }
    (0..collection.len())
        .map(|row| {
            euclidean_norm(
                collection
                    .row_at(row)
                    .expect("a collection row exists for every index below len"),
            )
        })
        .collect()
}

fn note_pair(scratch: &mut Scratch, left: u32, right: u32, stored: bool) {
    let Some(counts) = scratch.pair_counts.as_mut() else {
        return;
    };
    let key = if left <= right {
        (left, right)
    } else {
        (right, left)
    };
    let insert = scratch.insert_node;
    let count = counts.entry(key).or_insert(PairCount {
        total: 0,
        stored: 0,
        last_insert: insert,
    });
    if stored {
        if count.stored == 0 {
            scratch.trace_stored_unique = scratch.trace_stored_unique.saturating_add(1);
        } else if count.last_insert == insert {
            scratch.trace_stored_within = scratch.trace_stored_within.saturating_add(1);
        } else {
            scratch.trace_stored_across = scratch.trace_stored_across.saturating_add(1);
        }
        count.stored = count.stored.saturating_add(1);
        count.last_insert = insert;
        scratch.trace_stored_evaluations = scratch.trace_stored_evaluations.saturating_add(1);
    }
    count.total = count.total.saturating_add(1);
}

fn scored_cached_rows(
    collection: &Collection,
    left: u32,
    right: u32,
    norms: &[f64],
    scores: &mut u64,
) -> Result<(f64, f64), GraphError> {
    #[cfg(vectorforge_public_score)]
    {
        let _ = norms;
        return scored_rows(collection, left, right, scores);
    }
    #[cfg(not(vectorforge_public_score))]
    {
        if norms.len() == collection.len() && collection.metric() == crate::Metric::Cosine {
            let left_row = collection.row_at(left as usize).ok_or(GraphError::Node)?;
            let right_row = collection.row_at(right as usize).ok_or(GraphError::Node)?;
            let score = crate::cosine_from_norms(
                left_row,
                right_row,
                norms[left as usize],
                norms[right as usize],
            )
            .map_err(|_| GraphError::NonFinite)?;
            *scores = scores.checked_add(1).ok_or(GraphError::Capacity)?;
            let cost =
                navigation_cost(collection.metric(), score).map_err(|_| GraphError::NonFinite)?;
            return Ok((score, cost));
        }
        scored_rows(collection, left, right, scores)
    }
}

fn scored_cached_query(
    collection: &Collection,
    query: &[f32],
    row: &[f32],
    query_norm: Option<f64>,
    stored_norm: Option<f64>,
    scores: &mut u64,
) -> Result<(f64, f64), GraphError> {
    #[cfg(vectorforge_public_score)]
    {
        let _ = (query_norm, stored_norm);
        return scored_slice(collection, query, row, scores);
    }
    #[cfg(not(vectorforge_public_score))]
    {
        if let (Some(query_norm), Some(stored_norm)) = (query_norm, stored_norm) {
            let score = crate::cosine_from_norms(query, row, query_norm, stored_norm)
                .map_err(|_| GraphError::NonFinite)?;
            *scores = scores.checked_add(1).ok_or(GraphError::Capacity)?;
            let cost =
                navigation_cost(collection.metric(), score).map_err(|_| GraphError::NonFinite)?;
            return Ok((score, cost));
        }
        scored_slice(collection, query, row, scores)
    }
}

fn heap_push<T: Ord>(heap: &mut BinaryHeap<T>, item: T) -> Result<(), GraphError> {
    if heap.len() == heap.capacity() {
        heap.try_reserve(1).map_err(|_| GraphError::Capacity)?;
    }
    heap.push(item);
    Ok(())
}

fn bump(stamps: &mut [u32], generation: u32) -> u32 {
    let next = generation.wrapping_add(1);
    if next == 0 {
        stamps.fill(0);
        1
    } else {
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Metric;

    fn collection(ids: &[u64]) -> Collection {
        let mut collection = Collection::new(1, Metric::Dot).expect("dimension");
        for id in ids {
            collection.insert(*id, &[1.0]).expect("insert");
        }
        collection
    }

    #[test]
    fn an_empty_collection_has_no_entry_and_no_layer() {
        let collection = Collection::new(2, Metric::Dot).expect("dimension");
        let params = GraphParams::new(8, 4, 1).expect("params");
        let layout = GraphLayout::plan(&collection, params).expect("plan");
        assert!(layout.is_empty());
        assert_eq!(layout.len(), 0);
        assert_eq!(layout.planned_entry(), None);
        assert_eq!(layout.highest_layer(), None);
        assert_eq!(layout.layer_population(0), 0);
        assert_eq!(layout.logical_id(0), Err(GraphError::Node));
    }

    #[test]
    fn identical_payloads_keep_distinct_nodes_and_large_ids() {
        let mut collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        collection.insert(u64::MAX, &[4.0]).expect("max id");
        collection.insert(2, &[4.0]).expect("same bits");
        let params = GraphParams::new(4, 3, 9).expect("params");
        let layout = GraphLayout::plan(&collection, params).expect("plan");
        assert_eq!(layout.len(), 2);
        assert_eq!(layout.logical_id(0), Ok(u64::MAX));
        assert_eq!(layout.logical_id(1), Ok(2));
        assert_eq!(layout.logical_id(2), Err(GraphError::Node));
        assert_ne!(layout.logical_id(0), layout.logical_id(1));
    }

    #[test]
    fn parameters_reject_zero_excessive_m_and_a_tall_cap() {
        assert_eq!(GraphParams::new(0, 4, 1), Err(GraphError::InvalidM));
        assert_eq!(GraphParams::new(MAX_M + 1, 4, 1), Err(GraphError::InvalidM));
        assert_eq!(
            GraphParams::new(8, MAX_LEVEL + 1, 1),
            Err(GraphError::InvalidLevel)
        );
        let params = GraphParams::new(MAX_M, 0, u64::MAX).expect("bounds");
        assert_eq!(params.neighbour_capacity(0), Ok(MAX_M * 2));
        assert_eq!(params.neighbour_capacity(1), Err(GraphError::InvalidLevel));
        let upper = GraphParams::new(16, 4, 1).expect("upper");
        assert_eq!(upper.neighbour_capacity(0), Ok(32));
        assert_eq!(upper.neighbour_capacity(3), Ok(16));
    }

    #[test]
    fn a_node_index_above_u32_is_rejected_without_a_layout() {
        let count = usize::try_from(u32::MAX).expect("u32 fits") + 1;
        assert_eq!(try_node_count(count), Err(GraphError::Capacity));
    }

    #[test]
    fn levels_match_the_hand_fixture_and_repeat() {
        let ids: Vec<u64> = (1..=20).collect();
        let first = collection(&ids);
        let second = collection(&ids);
        let params = GraphParams::new(4, 8, 0x5646_3034_0000_0019).expect("params");
        let left = GraphLayout::plan(&first, params).expect("left");
        let right = GraphLayout::plan(&second, params).expect("right");
        let expected = [0, 0, 0, 3, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 2, 1, 0, 0, 0];
        let mut levels = Vec::new();
        for node in 0..20u32 {
            levels.push(left.level(node).expect("level"));
            assert_eq!(left.logical_id(node), Ok(u64::from(node) + 1));
            assert_eq!(left.level(node), right.level(node));
            assert!(left.neighbours(node, 0).expect("layer 0").is_empty());
            assert_eq!(
                left.neighbours(node, left.level(node).expect("own") + 1),
                Err(GraphError::Layer)
            );
            let lists = left.level(node).expect("lists") + 1;
            assert!(lists >= 1);
        }
        assert_eq!(levels, expected);
        assert_eq!(left.highest_layer(), Some(3));
        assert_eq!(left.planned_entry(), Some(3));
        assert_eq!(left.logical_id(3), Ok(4));
        assert_eq!(left.layer_population(0), 20);
        assert_eq!(left.layer_population(1), 5);
        assert_eq!(left.layer_population(2), 2);
        assert_eq!(left.layer_population(3), 1);
        assert_eq!(left.layer_population(4), 0);
        assert_eq!(left.params().neighbour_capacity(0), Ok(8));
        assert_eq!(left.params().neighbour_capacity(1), Ok(4));
    }

    #[test]
    fn another_seed_occupies_several_layers() {
        let ids: Vec<u64> = (10..18).collect();
        let collection = collection(&ids);
        let params = GraphParams::new(2, 6, 1).expect("params");
        let layout = GraphLayout::plan(&collection, params).expect("plan");
        let expected = [0u32, 0, 1, 0, 1, 0, 2, 4];
        let levels: Vec<u32> = (0..8u32)
            .map(|node| layout.level(node).expect("level"))
            .collect();
        assert_eq!(levels, expected);
        assert_eq!(layout.highest_layer(), Some(4));
        assert_eq!(layout.planned_entry(), Some(7));
        assert!(expected.iter().any(|level| *level > 1));
    }

    #[test]
    fn equal_top_levels_pick_the_smaller_logical_id() {
        let collection = collection(&[40, 2, 9]);
        let params = GraphParams::new(1, 2, 7).expect("params");
        let layout = GraphLayout::plan(&collection, params).expect("plan");
        assert_eq!(
            (0..3u32)
                .map(|node| layout.level(node).expect("level"))
                .collect::<Vec<_>>(),
            vec![2, 2, 2]
        );
        assert_eq!(layout.highest_layer(), Some(2));
        assert_eq!(layout.planned_entry(), Some(1));
        assert_eq!(layout.logical_id(1), Ok(2));
    }

    #[test]
    fn different_seeds_change_a_fixed_population() {
        let ids: Vec<u64> = (0..64).collect();
        let collection = collection(&ids);
        let left =
            GraphLayout::plan(&collection, GraphParams::new(4, 8, 1).expect("left")).expect("plan");
        let right = GraphLayout::plan(&collection, GraphParams::new(4, 8, 2).expect("right"))
            .expect("plan");
        let left_levels: Vec<u32> = (0..64u32)
            .map(|node| left.level(node).expect("level"))
            .collect();
        let right_levels: Vec<u32> = (0..64u32)
            .map(|node| right.level(node).expect("level"))
            .collect();
        assert_ne!(left_levels, right_levels);
        assert!(left_levels.iter().all(|level| *level <= 8));
        assert_eq!(left.layer_population(0), 64);
    }

    #[test]
    fn a_broad_level_count_stays_near_one_over_m() {
        let ids: Vec<u64> = (0..2_000).collect();
        let collection = collection(&ids);
        let layout = GraphLayout::plan(&collection, GraphParams::new(4, 8, 0x11).expect("params"))
            .expect("plan");
        let climbed = layout.layer_population(1);
        assert!(
            (400..600).contains(&climbed),
            "level >= 1 count {climbed} is outside 400..600"
        );
        for node in 0..layout.len() as u32 {
            let level = layout.level(node).expect("level");
            assert!(layout.neighbours(node, 0).is_ok());
            assert!(level <= 8);
        }
    }

    #[test]
    fn exact_search_is_unchanged_while_a_layout_borrows_the_collection() {
        let mut collection = Collection::new(1, Metric::Dot).expect("dimension");
        collection.insert(3, &[2.0]).expect("3");
        collection.insert(1, &[5.0]).expect("1");
        let params = GraphParams::new(4, 2, 1).expect("params");
        let layout = GraphLayout::plan(&collection, params).expect("plan");
        assert_eq!(layout.len(), 2);
        let hits = collection.search(&[1.0], 2).expect("search");
        assert_eq!(hits[0].id, 1);
        assert_eq!(hits[1].id, 3);
        drop(layout);
        collection.insert(2, &[5.0]).expect("after drop");
    }

    #[test]
    fn signed_zero_costs_tie_on_the_smaller_logical_id() {
        let positive = Rank {
            score: 0.0,
            cost: 0.0,
            id: 2,
            node: 0,
        };
        let negative = Rank {
            score: -0.0,
            cost: -0.0,
            id: 1,
            node: 1,
        };
        assert_eq!(cmp_cost(0.0, -0.0), Ordering::Equal);
        assert!(negative < positive);
    }

    #[test]
    fn construction_rejects_m_of_one_and_a_short_or_huge_ef() {
        assert_eq!(BuildParams::new(1, 0, 1, 1), Err(GraphError::DegenerateM));
        assert_eq!(BuildParams::new(0, 0, 1, 2), Err(GraphError::InvalidM));
        assert_eq!(
            BuildParams::new(MAX_M + 1, 0, 1, 2),
            Err(GraphError::InvalidM)
        );
        assert_eq!(BuildParams::new(2, 0, 1, 1), Err(GraphError::InvalidEf));
        assert_eq!(
            BuildParams::new(2, 0, 1, MAX_EF_CONSTRUCTION + 1),
            Err(GraphError::InvalidEf)
        );
        assert!(GraphParams::new(1, 2, 7).is_ok());
        let params = BuildParams::new(2, 0, 1, 2).expect("params");
        assert_eq!(params.ef_construction(), 2);
    }

    #[test]
    fn an_empty_index_has_no_entry() {
        let collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        let params = BuildParams::new(2, 0, 1, 2).expect("params");
        let index = HnswIndex::build(&collection, params).expect("build");
        assert!(index.is_empty());
        assert_eq!(index.entry(), None);
        assert!(index.unreachable_nodes().expect("walk").is_empty());
        assert_eq!(index.stats().score_evaluations, 0);
    }

    #[test]
    fn one_node_is_the_entry_and_has_no_links() {
        let mut collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        collection.insert(4, &[1.0]).expect("insert");
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        assert_eq!(index.entry(), Some(0));
        assert!(index.neighbours(0, 0).expect("layer").is_empty());
        assert!(index.unreachable_nodes().expect("walk").is_empty());
    }

    #[test]
    fn two_nodes_link_both_ways() {
        let mut collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        collection.insert(1, &[0.0]).expect("first");
        collection.insert(2, &[1.0]).expect("second");
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        assert_eq!(index.entry(), Some(0));
        assert_eq!(index.neighbours(0, 0).expect("0"), &[1]);
        assert_eq!(index.neighbours(1, 0).expect("1"), &[0]);
        assert!(index.unreachable_nodes().expect("walk").is_empty());
    }

    #[test]
    fn a_line_keeps_the_hand_computed_links_and_the_smaller_id() {
        let mut collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        collection.insert(10, &[0.0]).expect("10");
        collection.insert(20, &[1.0]).expect("20");
        collection.insert(30, &[2.0]).expect("30");
        collection.insert(5, &[100.0]).expect("5");
        let params = BuildParams::new(2, 0, 1, 2).expect("params");
        let mut prefix = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        prefix.insert(10, &[0.0]).expect("10");
        let early = HnswIndex::build(&prefix, params).expect("prefix");
        assert_eq!(early.entry(), Some(0));
        drop(early);
        let index = HnswIndex::build(&collection, params).expect("build");
        let again = HnswIndex::build(&collection, params).expect("again");
        assert_eq!(index.entry(), Some(3));
        assert_eq!(index.logical_id(3), Ok(5));
        assert_eq!(index.neighbours(0, 0).expect("0"), &[1, 2]);
        assert_eq!(index.neighbours(1, 0).expect("1"), &[0, 2, 3]);
        assert_eq!(index.neighbours(2, 0).expect("2"), &[1, 0, 3]);
        assert_eq!(index.neighbours(3, 0).expect("3"), &[2, 1]);
        for node in 0..4u32 {
            assert_eq!(index.neighbours(node, 0), again.neighbours(node, 0));
        }
        assert!(index.unreachable_nodes().expect("walk").is_empty());
        let hits = collection.search(&[0.0], 4).expect("search");
        assert_eq!(
            hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            vec![10, 20, 30, 5]
        );
    }

    #[test]
    fn identical_payloads_stay_two_linked_nodes() {
        let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
        collection.insert(7, &[1.0, 1.0]).expect("7");
        collection.insert(4, &[1.0, 1.0]).expect("4");
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 3, 2).expect("params"))
            .expect("build");
        assert_eq!(index.len(), 2);
        assert_eq!(index.entry(), Some(1));
        assert_eq!(index.logical_id(1), Ok(4));
        assert_eq!(index.neighbours(0, 0).expect("0"), &[1]);
        assert_eq!(index.neighbours(1, 0).expect("1"), &[0]);
    }

    #[test]
    fn every_metric_builds_and_exact_search_stays_put() {
        let points = [(1u64, [1.0f32, 0.0]), (2, [0.0, 1.0]), (3, [1.0, 1.0])];
        for metric in [Metric::Dot, Metric::Cosine, Metric::SquaredEuclidean] {
            let mut collection = Collection::new(2, metric).expect("dimension");
            for (id, point) in points {
                collection.insert(id, &point).expect("insert");
            }
            let before = collection.search(&[1.0, 0.0], 3).expect("before");
            let index =
                HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
                    .expect("build");
            let during = collection.search(&[1.0, 0.0], 3).expect("during");
            assert_eq!(index.len(), 3);
            assert!(index.unreachable_nodes().expect("walk").is_empty());
            assert_eq!(
                before
                    .iter()
                    .map(|hit| (hit.id, hit.score))
                    .collect::<Vec<_>>(),
                during
                    .iter()
                    .map(|hit| (hit.id, hit.score))
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn a_higher_level_becomes_the_entry_only_after_that_row_exists() {
        let mut full = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        for id in 10..18 {
            full.insert(id, &[id as f32]).expect("insert");
        }
        let params = BuildParams::new(2, 6, 1, 4).expect("params");
        let mut prefix = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        prefix.insert(10, &[10.0]).expect("first");
        let early = HnswIndex::build(&prefix, params).expect("prefix");
        assert_eq!(early.entry(), Some(0));
        let index = HnswIndex::build(&full, params).expect("full");
        let levels: Vec<u32> = (0..8u32)
            .map(|node| index.level(node).expect("level"))
            .collect();
        assert_eq!(levels, vec![0, 0, 1, 0, 1, 0, 2, 4]);
        assert_eq!(index.entry(), Some(7));
        assert_eq!(index.highest_layer(), Some(4));
        for node in 0..8u32 {
            let level = index.level(node).expect("level");
            for layer in 0..=level {
                for &neighbor in index.neighbours(node, layer).expect("links") {
                    assert!(index.level(neighbor).expect("neighbor") >= layer);
                    assert_ne!(neighbor, node);
                }
            }
        }
    }

    #[test]
    fn insertion_order_changes_the_directed_links() {
        let forward = logical_edges(&[(1, 0.0), (2, 1.0), (3, 2.0), (4, 3.0), (5, 10.0)]);
        let reverse = logical_edges(&[(5, 10.0), (4, 3.0), (3, 2.0), (2, 1.0), (1, 0.0)]);
        assert_ne!(forward, reverse);
    }

    #[test]
    fn separated_clusters_record_layer0_reachability() {
        let mut collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        for (id, point) in [(1u64, 0.0f32), (2, 0.2), (3, 50.0), (4, 50.2)] {
            collection.insert(id, &[point]).expect("insert");
        }
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        let unreachable = index.unreachable_nodes().expect("walk");
        assert!(unreachable.is_empty(), "unreachable rows {unreachable:?}");
        assert!(index.stats().score_evaluations < 12);
    }

    #[test]
    fn reciprocal_links_prune_back_to_the_base_cap() {
        let mut collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        for id in 0..8u64 {
            collection.insert(id, &[0.0]).expect("insert");
        }
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 8).expect("params"))
            .expect("build");
        assert!(index.stats().prunes > 0);
        for node in 0..8u32 {
            let list = index.neighbours(node, 0).expect("layer");
            assert!(list.len() <= 4);
            assert!(!list.contains(&node));
            let mut sorted = list.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), list.len());
        }
    }

    #[test]
    fn a_twenty_point_layout_builds_the_same_links_twice() {
        let mut collection = Collection::new(2, Metric::SquaredEuclidean).expect("dimension");
        for row in 0..20u64 {
            let cluster = row / 5;
            let offset = (row % 5) as f32 * 0.1;
            let (x, y) = match cluster {
                0 => (0.0, offset),
                1 => (20.0, offset),
                2 => (0.0, 20.0 + offset),
                _ => (20.0, 20.0 + offset),
            };
            collection.insert(row + 1, &[x, y]).expect("insert");
        }
        let params = BuildParams::new(4, 8, 0x5646_3034_0000_0019, 8).expect("params");
        let index = HnswIndex::build(&collection, params).expect("build");
        let again = HnswIndex::build(&collection, params).expect("again");
        let expected_levels = [
            0u32, 0, 0, 3, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 2, 1, 0, 0, 0,
        ];
        for node in 0..20u32 {
            assert_eq!(
                index.level(node).expect("level"),
                expected_levels[node as usize]
            );
            assert_eq!(index.neighbours(node, 0), again.neighbours(node, 0));
            let level = index.level(node).expect("level");
            for layer in 1..=level {
                assert_eq!(index.neighbours(node, layer), again.neighbours(node, layer));
            }
        }
        assert_eq!(index.layer_population(0), 20);
        assert_eq!(index.layer_population(1), 5);
        assert_eq!(index.layer_population(2), 2);
        assert_eq!(index.layer_population(3), 1);
        assert_eq!(index.highest_layer(), Some(3));
        assert_eq!(index.entry(), Some(3));
        assert_eq!(index.logical_id(3), Ok(4));
        let stats = index.stats();
        let mut edges = 0usize;
        let mut by_layer = [0usize; 4];
        let mut max_degree = 0usize;
        for node in 0..20u32 {
            for layer in 0..=index.level(node).expect("level") {
                let degree = index.neighbours(node, layer).expect("links").len();
                edges += degree;
                by_layer[layer as usize] += degree;
                max_degree = max_degree.max(degree);
            }
        }
        assert_eq!(stats.score_evaluations, 409);
        assert_eq!(stats.expansions, 188);
        assert_eq!(stats.prunes, 4);
        assert_eq!(edges, 158);
        assert_eq!(by_layer, [136, 20, 2, 0]);
        assert_eq!(max_degree, 8);
        assert!(index.unreachable_nodes().expect("walk").is_empty());
        assert_eq!(index.neighbours(0, 0).expect("0"), &[1, 2, 3, 4, 5, 6]);
        assert_eq!(
            index.neighbours(3, 0).expect("base"),
            &[4, 2, 8, 1, 0, 10, 11, 12]
        );
        assert!(index.neighbours(3, 3).expect("top").is_empty());
    }

    fn logical_edges(points: &[(u64, f32)]) -> Vec<(u64, u64)> {
        let mut collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        for (id, point) in points {
            collection.insert(*id, &[*point]).expect("insert");
        }
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        let mut edges = Vec::new();
        for node in 0..index.len() as u32 {
            let id = index.logical_id(node).expect("id");
            for &neighbor in index.neighbours(node, 0).expect("layer") {
                edges.push((id, index.logical_id(neighbor).expect("neighbor")));
            }
        }
        edges
    }

    fn line_collection() -> Collection {
        let mut collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        collection.insert(10, &[0.0]).expect("10");
        collection.insert(20, &[1.0]).expect("20");
        collection.insert(30, &[2.0]).expect("30");
        collection.insert(5, &[100.0]).expect("5");
        collection
    }

    #[test]
    fn search_rejects_a_bad_query_before_a_bad_ef() {
        let collection = line_collection();
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        assert_eq!(index.search(&[0.0], 0, 1), Err(Error::EmptyK));
        assert_eq!(
            index.search(&[0.0, 1.0], 1, 0),
            Err(Error::DimensionMismatch { left: 2, right: 1 })
        );
        assert_eq!(index.search(&[f32::NAN], 1, 0), Err(Error::NonFinite));
        assert_eq!(index.search(&[f32::INFINITY], 1, 0), Err(Error::NonFinite));
        assert_eq!(index.search(&[0.0], 1, 0), Err(Error::InvalidEf));
        assert_eq!(
            index.search(&[0.0], 1, MAX_EF_SEARCH + 1),
            Err(Error::InvalidEf)
        );
        assert_eq!(index.search(&[0.0], 4, 3), Err(Error::InvalidEf));
        let mut cosine = Collection::new(1, Metric::Cosine).expect("dimension");
        cosine.insert(1, &[1.0]).expect("insert");
        let cosine = HnswIndex::build(&cosine, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        assert_eq!(cosine.search(&[0.0], 1, 1), Err(Error::ZeroNorm));
        let cosine_hit = cosine.search(&[1.0], 1, 1).expect("cosine");
        assert_eq!(cosine_hit[0].id, 1);
        assert_eq!(cosine_hit[0].score, 1.0);
    }

    #[test]
    fn footprint_counts_used_links_and_reserves_at_least_those_slots() {
        let collection = line_collection();
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        let foot = index.footprint();
        let mut used = 0usize;
        for node in 0..index.len() as u32 {
            let level = index.level(node).expect("level");
            for layer in 0..=level {
                used += index.neighbours(node, layer).expect("links").len();
            }
        }
        assert_eq!(foot.nodes, 4);
        assert_eq!(foot.level_len, 4);
        assert_eq!(foot.adjacency_len, used);
        assert!(foot.adjacency_capacity >= foot.adjacency_len);
        assert!(foot.allocated_heap_bytes() >= foot.adjacency_allocated_bytes());
        let storage = collection.storage();
        assert_eq!(storage.component_len, 4);
        assert_eq!(storage.component_bytes_len(), 16);
        assert!(storage.component_capacity >= storage.component_len);
        assert_eq!(storage.id_len, 4);
        assert_eq!(storage.id_bytes_len(), 32);
        assert_eq!(storage.id_map_len, 4);
        assert!(storage.id_map_buckets >= storage.id_map_len);
    }

    #[test]
    fn an_empty_index_search_returns_no_hits() {
        let collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        let (hits, stats) = index.search_with_stats(&[0.0], 3, 1).expect("search");
        assert!(hits.is_empty());
        assert_eq!(stats.score_evaluations, 0);
        assert_eq!(stats.returned, 0);
    }

    #[test]
    fn one_node_search_returns_that_logical_id_and_its_score() {
        let mut collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        collection.insert(4, &[3.0]).expect("insert");
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        let hits = index.search(&[1.0], 5, 1).expect("search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, 4);
        assert_eq!(hits[0].score, 4.0);
    }

    #[test]
    fn the_hand_line_matches_exact_search_when_ef_covers_the_graph() {
        let collection = line_collection();
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        let before = index.neighbours(0, 0).expect("links").to_vec();
        let hits = index.search(&[0.0], 4, 4).expect("search");
        let again = index.search(&[0.0], 4, 4).expect("again");
        let exact = collection.search(&[0.0], 4).expect("exact");
        assert_eq!(hit_pairs(&hits), hit_pairs(&exact));
        assert_eq!(hit_pairs(&hits), hit_pairs(&again));
        assert_eq!(index.neighbours(0, 0).expect("links"), before.as_slice());
        assert_eq!(
            hit_pairs(&hits),
            vec![(10, 0.0), (20, 1.0), (30, 4.0), (5, 10_000.0)]
        );
    }

    #[test]
    fn dot_product_keeps_a_negative_public_score() {
        let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
        collection.insert(1, &[1.0, 0.0]).expect("1");
        collection.insert(2, &[-2.0, 0.0]).expect("2");
        collection.insert(3, &[0.0, 1.0]).expect("3");
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        let hits = index.search(&[1.0, 0.0], 3, 3).expect("search");
        let exact = collection.search(&[1.0, 0.0], 3).expect("exact");
        assert_eq!(hit_pairs(&hits), hit_pairs(&exact));
        assert_eq!(hit_pairs(&hits), vec![(1, 1.0), (3, 0.0), (2, -2.0)]);
    }

    #[test]
    fn identical_payloads_remain_two_hits_with_the_smaller_id_first() {
        let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
        collection.insert(9, &[1.0, 0.0]).expect("9");
        collection.insert(2, &[1.0, 0.0]).expect("2");
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        let hits = index.search(&[1.0, 0.0], 2, 2).expect("search");
        assert_eq!(hit_pairs(&hits), vec![(2, 1.0), (9, 1.0)]);
    }

    #[test]
    fn a_second_query_does_not_reuse_the_first_query_scores() {
        let collection = line_collection();
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        let _ = index.search(&[0.0], 1, 1).expect("first");
        let second = index.search(&[100.0], 1, 4).expect("second");
        let fresh = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("fresh"))
            .expect("fresh");
        let alone = fresh.search(&[100.0], 1, 4).expect("alone");
        assert_eq!(hit_pairs(&second), hit_pairs(&alone));
        assert_eq!(second[0].id, 5);
        assert_eq!(second[0].score, 0.0);
    }

    #[test]
    fn a_small_ef_can_return_fewer_hits_than_an_exact_scan() {
        let mut collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        for id in 1..=6u64 {
            collection.insert(id, &[id as f32]).expect("insert");
        }
        let index = HnswIndex::build(&collection, BuildParams::new(2, 0, 1, 2).expect("params"))
            .expect("build");
        let (hits, stats) = index.search_with_stats(&[6.0], 1, 1).expect("search");
        let exact = collection.search(&[6.0], 1).expect("exact");
        assert_eq!(hits.len(), 1);
        assert_eq!(stats.returned, 1);
        assert_eq!(stats.visited_nodes, stats.score_evaluations);
        assert!(stats.score_evaluations >= 1);
        let exact_score = exact
            .iter()
            .find(|hit| hit.id == hits[0].id)
            .map(|hit| hit.score);
        assert_eq!(exact_score, Some(hits[0].score));
    }

    #[test]
    fn prepared_versions_search_only_their_own_records() {
        let root = std::env::var_os("VECTORFORGE_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = root.join(format!("vectorforge-hnsw-version-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dir");
        let mut store = crate::VersionStore::open(&dir, 1).expect("open");
        publish_version(&mut store, "left", &[(1, 0.0), (2, 1.0)]);
        publish_version(&mut store, "right", &[(8, 50.0), (9, 51.0)]);
        let left = store.prepare_version("left").expect("left");
        let right = store.prepare_version("right").expect("right");
        let params = BuildParams::new(2, 0, 1, 2).expect("params");
        let left_index = HnswIndex::build(&left, params).expect("left index");
        let right_index = HnswIndex::build(&right, params).expect("right index");
        let left_hits = left_index.search(&[0.0], 2, 2).expect("left search");
        let right_hits = right_index.search(&[50.0], 2, 2).expect("right search");
        assert_eq!(
            left_hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(
            right_hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            vec![8, 9]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_twenty_point_graph_reports_search_counts() {
        let collection = twenty_collection();
        let index = HnswIndex::build(
            &collection,
            BuildParams::new(4, 8, 0x5646_3034_0000_0019, 8).expect("params"),
        )
        .expect("build");
        let (hits, stats) = index.search_with_stats(&[0.0, 0.0], 3, 8).expect("search");
        let exact = collection.search(&[0.0, 0.0], 3).expect("exact");
        assert_eq!(hit_pairs(&hits), hit_pairs(&exact));
        for hit in &hits {
            let oracle = exact.iter().find(|row| row.id == hit.id).expect("id");
            assert_eq!(hit.score, oracle.score);
        }
        assert_eq!(
            hit_pairs(&hits),
            vec![
                (1, 0.0),
                (2, 0.010000000298023226),
                (3, 0.040000001192092904)
            ]
        );
        assert_eq!(stats.score_evaluations, 17);
        assert_eq!(stats.expansions, 11);
        assert_eq!(stats.upper_visits, 8);
        assert_eq!(stats.base_visits, 16);
        assert_eq!(stats.visited_nodes, 17);
        assert_eq!(stats.returned, 3);
        let (far, far_stats) = index.search_with_stats(&[20.0, 20.0], 3, 8).expect("far");
        assert_eq!(
            hit_pairs(&far),
            vec![
                (16, 0.0),
                (17, 0.010000076294090832),
                (18, 0.04000030517636333)
            ]
        );
        assert_eq!(far_stats.score_evaluations, 19);
        assert_eq!(far_stats.expansions, 12);
        assert_eq!(far_stats.upper_visits, 8);
        assert_eq!(far_stats.base_visits, 19);
        assert_eq!(far_stats.visited_nodes, 19);
        let (narrow, narrow_stats) = index
            .search_with_stats(&[20.0, 20.0], 1, 1)
            .expect("narrow");
        assert_eq!(hit_pairs(&narrow), vec![(16, 0.0)]);
        assert_eq!(narrow_stats.score_evaluations, 10);
        assert_eq!(narrow_stats.expansions, 5);
        assert_eq!(narrow_stats.upper_visits, 8);
        assert_eq!(narrow_stats.base_visits, 8);
        assert_eq!(narrow_stats.visited_nodes, 10);
    }

    fn twenty_collection() -> Collection {
        let mut collection = Collection::new(2, Metric::SquaredEuclidean).expect("dimension");
        for row in 0..20u64 {
            let cluster = row / 5;
            let offset = (row % 5) as f32 * 0.1;
            let (x, y) = match cluster {
                0 => (0.0, offset),
                1 => (20.0, offset),
                2 => (0.0, 20.0 + offset),
                _ => (20.0, 20.0 + offset),
            };
            collection.insert(row + 1, &[x, y]).expect("insert");
        }
        collection
    }

    fn hit_pairs(hits: &[crate::Hit]) -> Vec<(u64, f64)> {
        hits.iter().map(|hit| (hit.id, hit.score)).collect()
    }

    fn publish_version(store: &mut crate::VersionStore, name: &str, rows: &[(u64, f32)]) {
        let fresh: Vec<&[f32]> = rows
            .iter()
            .map(|(_, row)| std::slice::from_ref(row))
            .collect();
        store.objects_mut().put_batch(&fresh).expect(name);
        let records = rows
            .iter()
            .map(|(id, row)| crate::LogicalRecord {
                id: *id,
                content_id: crate::ContentId::from_components(std::slice::from_ref(row))
                    .expect("content"),
            })
            .collect();
        let manifest =
            crate::Manifest::try_from_records(1, Metric::SquaredEuclidean, records).expect(name);
        store.publish_version(name, &manifest).expect(name);
    }

    fn orthogonal_clusters() -> Collection {
        orthogonal_with(Metric::Dot, 5.0)
    }

    fn orthogonal_with(metric: Metric, scale: f32) -> Collection {
        let mut collection = Collection::new(8, metric).expect("dimension");
        for cluster in 0..8u64 {
            for i in 0..20u64 {
                let mut vector = [0.0f32; 8];
                vector[cluster as usize] = scale + i as f32 * 0.01;
                vector[(cluster as usize + 1) % 8] = 0.05;
                collection
                    .insert(cluster * 20 + i + 1, &vector)
                    .expect("insert");
            }
        }
        collection
    }

    fn opposite_clusters(metric: Metric) -> Collection {
        let mut collection = Collection::new(4, metric).expect("dimension");
        for i in 0..40u64 {
            let y = i as f32 * 0.01;
            collection.insert(i + 1, &[1.0, y, 0.0, 0.0]).expect("left");
        }
        for i in 0..40u64 {
            let y = i as f32 * 0.01;
            collection
                .insert(100 + i, &[-1.0, y, 0.0, 0.0])
                .expect("right");
        }
        collection
    }

    fn layer0_shape(
        index: &HnswIndex<'_>,
        group: impl Fn(u64) -> u64,
    ) -> (usize, usize, usize, usize) {
        let count = index.len();
        let mut out = vec![Vec::new(); count];
        let mut undirected = vec![Vec::new(); count];
        let mut cross = 0usize;
        for node in 0..count as u32 {
            let id = index.logical_id(node).expect("id");
            for &neighbor in index.neighbours(node, 0).expect("links") {
                out[node as usize].push(neighbor);
                undirected[node as usize].push(neighbor);
                undirected[neighbor as usize].push(node);
                let other = index.logical_id(neighbor).expect("other");
                if group(id) != group(other) {
                    cross += 1;
                }
            }
        }
        let directed = count - index.unreachable_nodes().expect("walk").len();
        let weak = undirected_components(&undirected);
        let strong = strong_components(&out);
        (directed, weak, strong, cross)
    }

    fn undirected_components(links: &[Vec<u32>]) -> usize {
        let mut seen = vec![false; links.len()];
        let mut components = 0usize;
        for start in 0..links.len() {
            if seen[start] {
                continue;
            }
            components += 1;
            let mut stack = vec![start as u32];
            seen[start] = true;
            while let Some(node) = stack.pop() {
                for &next in &links[node as usize] {
                    if !seen[next as usize] {
                        seen[next as usize] = true;
                        stack.push(next);
                    }
                }
            }
        }
        components
    }

    fn strong_components(out: &[Vec<u32>]) -> usize {
        let count = out.len();
        let mut reverse = vec![Vec::new(); count];
        for (node, links) in out.iter().enumerate() {
            for &next in links {
                reverse[next as usize].push(node as u32);
            }
        }
        let mut seen = vec![false; count];
        let mut order = Vec::new();
        for start in 0..count {
            if seen[start] {
                continue;
            }
            let mut stack = vec![(start as u32, false)];
            while let Some((node, done)) = stack.pop() {
                if done {
                    order.push(node);
                    continue;
                }
                if seen[node as usize] {
                    continue;
                }
                seen[node as usize] = true;
                stack.push((node, true));
                for &next in &out[node as usize] {
                    if !seen[next as usize] {
                        stack.push((next, false));
                    }
                }
            }
        }
        seen.fill(false);
        let mut components = 0usize;
        for start in order.into_iter().rev() {
            if seen[start as usize] {
                continue;
            }
            components += 1;
            let mut stack = vec![start];
            seen[start as usize] = true;
            while let Some(node) = stack.pop() {
                for &next in &reverse[node as usize] {
                    if !seen[next as usize] {
                        seen[next as usize] = true;
                        stack.push(next);
                    }
                }
            }
        }
        components
    }

    #[test]
    fn directed_entry_reach_can_miss_nodes_in_one_weak_component() {
        let mut report = String::new();
        for (name, metric) in [
            ("dot", Metric::Dot),
            ("cosine", Metric::Cosine),
            ("squared", Metric::SquaredEuclidean),
        ] {
            let collection = opposite_clusters(metric);
            let index =
                HnswIndex::build(&collection, BuildParams::new(4, 4, 1, 8).expect("params"))
                    .expect("build");
            let entry = index
                .logical_id(index.entry().expect("entry"))
                .expect("entry id");
            let (directed, weak, strong, cross) = layer0_shape(&index, |id| u64::from(id >= 100));
            report.push_str(&format!(
                "{name} entry={entry} directed={directed}/80 weak={weak} strong={strong} cross={cross}\n"
            ));
        }
        let orthogonal = orthogonal_clusters();
        let index = HnswIndex::build(&orthogonal, BuildParams::new(4, 4, 1, 8).expect("params"))
            .expect("orthogonal");
        let entry = index
            .logical_id(index.entry().expect("entry"))
            .expect("entry id");
        let (directed, weak, strong, cross) = layer0_shape(&index, |id| (id - 1) / 20);
        report.push_str(&format!(
            "orthogonal entry={entry} directed={directed}/160 weak={weak} strong={strong} cross={cross}\n"
        ));
        let spatial = twenty_collection();
        let index = HnswIndex::build(
            &spatial,
            BuildParams::new(4, 8, 0x5646_3034_0000_0019, 8).expect("params"),
        )
        .expect("twenty");
        let (directed, weak, strong, cross) = layer0_shape(&index, |id| (id - 1) / 5);
        report.push_str(&format!(
            "spatial directed={directed}/20 weak={weak} strong={strong} cross={cross}\n"
        ));
        let queries = [[0.0, 0.0], [20.0, 0.0], [0.0, 20.0], [20.0, 20.0]];
        for m in [2u32, 4] {
            let index = HnswIndex::build(
                &spatial,
                BuildParams::new(m, 8, 0x5646_3034_0000_0019, 8).expect("params"),
            )
            .expect("width");
            let reached = spatial.len() - index.unreachable_nodes().expect("walk").len();
            for ef in [2u32, 8] {
                let mut matched = 0usize;
                let mut exact_ids = 0usize;
                for query in queries {
                    let exact = spatial.search(&query, 2).expect("exact");
                    let hits = index.search(&query, 2, ef).expect("hnsw");
                    exact_ids += exact.len();
                    for hit in &exact {
                        if hits.iter().any(|found| found.id == hit.id) {
                            matched += 1;
                        }
                    }
                }
                report.push_str(&format!(
                    "width m={m} ef={ef} reached={reached} matched={matched}/{exact_ids}\n"
                ));
            }
        }
        assert_eq!(
            report,
            "dot entry=128 directed=80/80 weak=1 strong=1 cross=28\n\
cosine entry=128 directed=80/80 weak=1 strong=1 cross=24\n\
squared entry=128 directed=80/80 weak=1 strong=1 cross=70\n\
orthogonal entry=121 directed=149/160 weak=1 strong=12 cross=124\n\
spatial directed=20/20 weak=1 strong=1 cross=60\n\
width m=2 ef=2 reached=20 matched=8/8\n\
width m=2 ef=8 reached=20 matched=8/8\n\
width m=4 ef=2 reached=20 matched=8/8\n\
width m=4 ef=8 reached=20 matched=8/8\n"
        );
    }

    fn with_hand_graph(
        points: &[(u64, f32)],
        links: &[Vec<u32>],
        entry: u32,
        check: impl FnOnce(&Collection, &HnswIndex<'_>),
    ) {
        let mut collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        for (id, point) in points {
            collection.insert(*id, &[*point]).expect("insert");
        }
        let params = GraphParams::new(16, 0, 1).expect("params");
        let mut index = HnswIndex {
            layout: GraphLayout::plan(&collection, params).expect("plan"),
            entry: Some(entry),
            scores: 0,
            expansions: 0,
            prunes: 0,
            pruned_back_links: 0,
            inserting: None,
            preserve_insert_back_link: false,
            extend_candidates: false,
            prefer_newer_tie: false,
            stored_norms: Vec::new(),
            repaired_edges: 0,
            displaced_by_repair: 0,
            pair_scores: 0,
            pair_counts: None,
            trace_stored_evaluations: 0,
            trace_stored_unique: 0,
            trace_stored_within: 0,
            trace_stored_across: 0,
            equal_cost_is_diverse: false,
            keep_rejected: true,
            keep_short_lists: false,
            cache_insertion_pairs: false,
            cache_hits: 0,
            cache_misses: 0,
            cache_peak_entries: 0,
            cache_peak_capacity: 0,
        };
        for (node, neighbors) in links.iter().enumerate() {
            index.layout.links[node][0] = neighbors.clone();
        }
        check(&collection, &index);
    }

    fn reachable_mask(index: &HnswIndex<'_>) -> Vec<bool> {
        let count = index.len();
        let mut seen = vec![false; count];
        let Some(entry) = index.entry else {
            return seen;
        };
        let mut stack = vec![entry];
        seen[entry as usize] = true;
        while let Some(node) = stack.pop() {
            for layer in 0..=index.level(node).expect("level") {
                for &next in index.neighbours(node, layer).expect("links") {
                    if !seen[next as usize] {
                        seen[next as usize] = true;
                        stack.push(next);
                    }
                }
            }
        }
        seen
    }

    #[test]
    fn a_hand_built_chain_is_found_only_along_its_directed_edges() {
        let points = [(1, 0.0), (2, 1.0), (3, 2.0), (4, 3.0), (5, 4.0)];
        let forward = [vec![1], vec![2], vec![3], vec![4], vec![]];
        with_hand_graph(&points, &forward, 0, |_collection, index| {
            let hits = index.search(&[4.0], 1, 5).expect("search");
            assert_eq!(hits[0].id, 5);
        });
        let backward = [vec![], vec![0], vec![1], vec![2], vec![3]];
        with_hand_graph(&points, &backward, 0, |collection, index| {
            let hits = index.search(&[4.0], 1, 5).expect("search");
            assert_eq!(hits[0].id, 1);
            let exact = collection.search(&[4.0], 1).expect("exact");
            assert_eq!(exact[0].id, 5);
            assert_ne!(hits[0].id, exact[0].id);
        });
    }

    #[test]
    fn upper_descent_stays_in_the_region_the_upper_layer_selects() {
        let points = [(1, 0.0), (2, 0.15), (3, 50.0), (4, 0.2)];
        let mut collection = Collection::new(1, Metric::SquaredEuclidean).expect("dimension");
        for (id, point) in points {
            collection.insert(id, &[point]).expect("insert");
        }
        let params = GraphParams::new(16, 1, 1).expect("params");
        let mut index = HnswIndex {
            layout: GraphLayout::plan(&collection, params).expect("plan"),
            entry: Some(0),
            scores: 0,
            expansions: 0,
            prunes: 0,
            pruned_back_links: 0,
            inserting: None,
            preserve_insert_back_link: false,
            extend_candidates: false,
            prefer_newer_tie: false,
            stored_norms: Vec::new(),
            repaired_edges: 0,
            displaced_by_repair: 0,
            pair_scores: 0,
            pair_counts: None,
            trace_stored_evaluations: 0,
            trace_stored_unique: 0,
            trace_stored_within: 0,
            trace_stored_across: 0,
            equal_cost_is_diverse: false,
            keep_rejected: true,
            keep_short_lists: false,
            cache_insertion_pairs: false,
            cache_hits: 0,
            cache_misses: 0,
            cache_peak_entries: 0,
            cache_peak_capacity: 0,
        };
        index.layout.levels = vec![1, 1, 0, 0];
        index.layout.links = vec![
            vec![vec![3], vec![1]],
            vec![vec![], vec![]],
            vec![vec![]],
            vec![vec![]],
        ];
        let hits = index.search(&[0.2], 1, 4).expect("search");
        assert_eq!(hits[0].id, 2);
        index.layout.links[0][1].clear();
        let hits = index.search(&[0.2], 1, 4).expect("search");
        assert_eq!(hits[0].id, 4);
    }

    #[test]
    fn the_beam_accepts_a_worse_bridge_only_after_the_retained_set_has_room() {
        let points = [(1, 0.0), (2, 1.0), (3, 3.0), (4, 0.2)];
        let links = [vec![1, 2], vec![0], vec![0, 3], vec![2]];
        with_hand_graph(&points, &links, 0, |_collection, index| {
            let narrow = index.search(&[0.2], 1, 2).expect("ef 2");
            assert_eq!(narrow[0].id, 1);
            let wide = index.search(&[0.2], 1, 3).expect("ef 3");
            assert_eq!(wide[0].id, 4);
            let stats = index.search_with_stats(&[0.2], 1, 3).expect("stats").1;
            assert_eq!(stats.score_evaluations, stats.visited_nodes);
        });
    }

    #[test]
    fn orthogonal_nodes_lose_the_entry_when_prune_deletes_their_last_in_edge() {
        let collection = orthogonal_clusters();
        let params = GraphParams::new(4, 4, 1).expect("params");
        let mut index = HnswIndex {
            layout: GraphLayout::plan(&collection, params).expect("plan"),
            entry: None,
            scores: 0,
            expansions: 0,
            prunes: 0,
            pruned_back_links: 0,
            inserting: None,
            preserve_insert_back_link: false,
            extend_candidates: false,
            prefer_newer_tie: false,
            stored_norms: Vec::new(),
            repaired_edges: 0,
            displaced_by_repair: 0,
            pair_scores: 0,
            pair_counts: None,
            trace_stored_evaluations: 0,
            trace_stored_unique: 0,
            trace_stored_within: 0,
            trace_stored_across: 0,
            equal_cost_is_diverse: false,
            keep_rejected: true,
            keep_short_lists: false,
            cache_insertion_pairs: false,
            cache_hits: 0,
            cache_misses: 0,
            cache_peak_entries: 0,
            cache_peak_capacity: 0,
        };
        let mut scratch = Scratch::reserve(index.len()).expect("scratch");
        let mut lost_with_deleted_edge = 0usize;
        let mut lost_without_deleted_edge = 0usize;
        let mut sole_in_edges_deleted = 0usize;
        let mut fresh_unreachable_after_prune = 0usize;
        let mut fresh_unreachable_without_prune = 0usize;
        let mut first = String::new();
        for node in 0..index.len() as u32 {
            let before = reachable_mask(&index);
            let before_links: Vec<Vec<u32>> = (0..index.len() as u32)
                .map(|row| index.neighbours(row, 0).unwrap_or(&[]).to_vec())
                .collect();
            let prunes = index.prunes;
            index.insert_node(node, 8, 4, &mut scratch).expect("insert");
            let after = reachable_mask(&index);
            let after_links: Vec<Vec<u32>> = (0..index.len() as u32)
                .map(|row| index.neighbours(row, 0).unwrap_or(&[]).to_vec())
                .collect();
            let mut indegree = vec![0u32; index.len()];
            for links in &before_links {
                for &next in links {
                    indegree[next as usize] += 1;
                }
            }
            let mut deleted = 0usize;
            for (from, links) in before_links.iter().enumerate() {
                for &next in links {
                    if !after_links[from].contains(&next) {
                        deleted += 1;
                        if indegree[next as usize] == 1 {
                            sole_in_edges_deleted += 1;
                        }
                        indegree[next as usize] -= 1;
                    }
                }
            }
            let lost = (0..index.len())
                .filter(|row| before[*row] && !after[*row])
                .count();
            if lost > 0 && deleted > 0 {
                lost_with_deleted_edge += lost;
            }
            if lost > 0 && deleted == 0 {
                lost_without_deleted_edge += lost;
            }
            if !after[node as usize] && node > 0 {
                if index.prunes > prunes {
                    fresh_unreachable_after_prune += 1;
                } else {
                    fresh_unreachable_without_prune += 1;
                }
            }
            if first.is_empty() && (!after[node as usize] || lost > 0) && node > 0 {
                first = format!(
                    "first_loss node={node} id={} lost={lost} deleted={deleted} prunes_now={} fresh_reachable={}",
                    index.logical_id(node).expect("id"),
                    index.prunes,
                    after[node as usize]
                );
            }
        }
        let final_mask = reachable_mask(&index);
        let mut zero_in = 0usize;
        let mut zero_out = 0usize;
        let mut indegree = vec![0u32; index.len()];
        for node in 0..index.len() as u32 {
            let links = index.neighbours(node, 0).expect("links");
            if links.is_empty() {
                zero_out += 1;
            }
            for &next in links {
                indegree[next as usize] += 1;
            }
        }
        for (node, degree) in indegree.iter().enumerate() {
            if *degree == 0 && !final_mask[node] {
                zero_in += 1;
            }
        }
        let reached = final_mask.iter().filter(|seen| **seen).count();
        assert_eq!(
            first,
            "first_loss node=40 id=41 lost=0 deleted=0 prunes_now=40 fresh_reachable=false"
        );
        assert_eq!(reached, 149);
        assert_eq!(index.len(), 160);
        assert_eq!(lost_with_deleted_edge, 0);
        assert_eq!(lost_without_deleted_edge, 0);
        assert_eq!(sole_in_edges_deleted, 0);
        assert_eq!(fresh_unreachable_after_prune, 11);
        assert_eq!(fresh_unreachable_without_prune, 0);
        assert_eq!(zero_in, 11);
        assert_eq!(zero_out, 0);
        assert!(index.pruned_back_links >= 11);
    }

    fn recall_at(
        collection: &Collection,
        index: &HnswIndex<'_>,
        queries: &[Vec<f32>],
        k: usize,
        ef: u32,
    ) -> (usize, usize) {
        let mut matched = 0usize;
        let mut total = 0usize;
        for query in queries {
            let exact = collection.search(query, k).expect("exact");
            let hits = index.search(query, k, ef).expect("hnsw");
            total += exact.len();
            for hit in &exact {
                if hits.iter().any(|found| found.id == hit.id) {
                    matched += 1;
                }
            }
        }
        (matched, total)
    }

    fn orthogonal_queries() -> Vec<Vec<f32>> {
        (0..8)
            .map(|cluster| {
                let mut query = vec![0.0f32; 8];
                query[cluster] = 1.0;
                query
            })
            .collect()
    }

    #[test]
    fn preserving_the_insert_back_link_reaches_the_orthogonal_nodes() {
        let collection = orthogonal_clusters();
        let params = BuildParams::new(4, 4, 1, 8).expect("params");
        let queries = orthogonal_queries();
        let mut report = String::new();
        for (name, preserve, extend) in [
            ("baseline", false, false),
            ("extend", false, true),
            ("preserve", true, false),
        ] {
            let mut options = ConstructionOptions::baseline();
            options.preserve_insert_back_link = preserve;
            options.extend_candidates = extend;
            let index = HnswIndex::build_experiment(&collection, params, options).expect("build");
            let reached = reachable_mask(&index).iter().filter(|seen| **seen).count();
            let (matched, total) = recall_at(&collection, &index, &queries, 5, 16);
            report.push_str(&format!(
                "{name} reached={reached}/{} recall={matched}/{total} scores={} prunes={} back_links={}\n",
                index.len(),
                index.stats().score_evaluations,
                index.stats().prunes,
                index.stats().pruned_back_links
            ));
        }
        assert_eq!(
            report,
            "baseline reached=149/160 recall=40/40 scores=8460 prunes=248 back_links=154\n\
extend reached=149/160 recall=40/40 scores=8835 prunes=248 back_links=154\n\
preserve reached=160/160 recall=40/40 scores=7489 prunes=204 back_links=114\n"
        );
    }

    fn spread_rows(rows: u64, dimension: usize, metric: Metric, seed: u64) -> Collection {
        let mut rng = SplitMix64::new(seed);
        let mut collection = Collection::new(dimension, metric).expect("dimension");
        for id in 0..rows {
            let mut vector = vec![0.0f32; dimension];
            for value in &mut vector {
                let draw = rng.next_u64() >> 11;
                let unit = draw as f64 / (1u64 << 53) as f64;
                *value = (unit * 2.0 - 1.0) as f32;
            }
            collection.insert(id + 1, &vector).expect("insert");
        }
        collection
    }

    fn spread_queries(count: usize, dimension: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut rng = SplitMix64::new(seed);
        (0..count)
            .map(|_| {
                (0..dimension)
                    .map(|_| {
                        let draw = rng.next_u64() >> 11;
                        let unit = draw as f64 / (1u64 << 53) as f64;
                        (unit * 2.0 - 1.0) as f32
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn width_changes_recall_on_a_small_dot_product_set() {
        let queries = spread_queries(8, 32, 0x5646_3034_0000_0016);
        let mut report = String::new();
        for (metric_name, metric) in [
            ("dot", Metric::Dot),
            ("cosine", Metric::Cosine),
            ("squared", Metric::SquaredEuclidean),
        ] {
            let collection = spread_rows(200, 32, metric, 0x5646_3034_0000_0001);
            for (name, m, ef_construction, preserve) in [
                ("m8", 8u32, 32u32, false),
                ("m16", 16, 32, false),
                ("m32", 32, 32, false),
            ] {
                if metric != Metric::Dot && m != 8 {
                    continue;
                }
                let params = BuildParams::new(m, 4, 1, ef_construction).expect("params");
                let mut options = ConstructionOptions::baseline();
                options.preserve_insert_back_link = preserve;
                let index =
                    HnswIndex::build_experiment(&collection, params, options).expect("build");
                let reached = reachable_mask(&index).iter().filter(|seen| **seen).count();
                let (matched, total) = recall_at(&collection, &index, &queries, 10, 32);
                report.push_str(&format!(
                    "{metric_name}-{name} reached={reached}/{} recall={matched}/{total} scores={} back_links={}\n",
                    index.len(),
                    index.stats().score_evaluations,
                    index.stats().pruned_back_links
                ));
            }
        }
        let dot = spread_rows(200, 32, Metric::Dot, 0x5646_3034_0000_0001);
        let mut preserved = ConstructionOptions::baseline();
        preserved.preserve_insert_back_link = true;
        let index = HnswIndex::build_experiment(
            &dot,
            BuildParams::new(8, 4, 1, 32).expect("params"),
            preserved,
        )
        .expect("preserve");
        let reached = reachable_mask(&index).iter().filter(|seen| **seen).count();
        let (matched, total) = recall_at(&dot, &index, &queries, 10, 32);
        report.push_str(&format!(
            "dot-m8-preserve reached={reached}/{} recall={matched}/{total} scores={} back_links={}\n",
            index.len(),
            index.stats().score_evaluations,
            index.stats().pruned_back_links
        ));
        assert_eq!(
            report,
            "dot-m8 reached=200/200 recall=79/80 scores=74805 back_links=30\n\
dot-m16 reached=200/200 recall=80/80 scores=185649 back_links=1\n\
dot-m32 reached=200/200 recall=80/80 scores=455457 back_links=0\n\
cosine-m8 reached=200/200 recall=80/80 scores=71594 back_links=29\n\
squared-m8 reached=200/200 recall=80/80 scores=82878 back_links=106\n\
dot-m8-preserve reached=200/200 recall=79/80 scores=74805 back_links=30\n"
        );
    }

    fn link_invariants(index: &HnswIndex<'_>) -> Result<(), String> {
        for node in 0..index.len() as u32 {
            let level = index.level(node).map_err(|error| format!("{error:?}"))?;
            for layer in 0..=level {
                let list = index
                    .neighbours(node, layer)
                    .map_err(|error| format!("{error:?}"))?;
                let cap = index
                    .layout
                    .params
                    .neighbour_capacity(layer)
                    .map_err(|error| format!("{error:?}"))? as usize;
                if list.len() > cap {
                    return Err(format!("node {node} layer {layer} degree {}", list.len()));
                }
                let mut seen = Vec::new();
                for &neighbor in list {
                    if neighbor == node || seen.contains(&neighbor) {
                        return Err(format!("bad edge {node} -> {neighbor}"));
                    }
                    seen.push(neighbor);
                    let neighbor_level = index
                        .level(neighbor)
                        .map_err(|error| format!("{error:?}"))?;
                    if neighbor_level < layer {
                        return Err(format!("node {neighbor} is missing layer {layer}"));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn positive_in_degree_is_not_entry_reachability() {
        let points = [(1, 0.0), (2, 1.0), (3, 10.0), (4, 11.0)];
        let links = [vec![1], vec![0], vec![3], vec![2]];
        with_hand_graph(&points, &links, 0, |_collection, index| {
            let mut indegree = [0u32; 4];
            for node in 0..4u32 {
                for &neighbor in index.neighbours(node, 0).expect("links") {
                    indegree[neighbor as usize] += 1;
                }
            }
            assert_eq!(indegree, [1, 1, 1, 1]);
            let reached = reachable_mask(index).iter().filter(|seen| **seen).count();
            assert_eq!(reached, 2);
        });
    }

    #[test]
    fn one_in_edge_repair_keeps_a_reachable_predecessor_and_the_degree_cap() {
        let collection = orthogonal_clusters();
        let params = BuildParams::new(4, 4, 1, 8).expect("params");
        let graph = GraphParams::new(4, 4, 1).expect("graph");
        let mut index = HnswIndex {
            layout: GraphLayout::plan(&collection, graph).expect("plan"),
            entry: None,
            scores: 0,
            expansions: 0,
            prunes: 0,
            pruned_back_links: 0,
            inserting: None,
            preserve_insert_back_link: true,
            extend_candidates: false,
            prefer_newer_tie: false,
            stored_norms: Vec::new(),
            repaired_edges: 0,
            displaced_by_repair: 0,
            pair_scores: 0,
            pair_counts: None,
            trace_stored_evaluations: 0,
            trace_stored_unique: 0,
            trace_stored_within: 0,
            trace_stored_across: 0,
            equal_cost_is_diverse: false,
            keep_rejected: true,
            keep_short_lists: false,
            cache_insertion_pairs: false,
            cache_hits: 0,
            cache_misses: 0,
            cache_peak_entries: 0,
            cache_peak_capacity: 0,
        };
        let mut scratch = Scratch::reserve(index.len()).expect("scratch");
        let mut lost = 0usize;
        let mut new_pred_unreachable = 0usize;
        let mut watched: Vec<(u32, u32)> = Vec::new();
        for node in 0..index.len() as u32 {
            let before = reachable_mask(&index);
            let before_links: Vec<Vec<u32>> = (0..index.len() as u32)
                .map(|row| index.neighbours(row, 0).unwrap_or(&[]).to_vec())
                .collect();
            index.insert_node(node, 8, 4, &mut scratch).expect("insert");
            link_invariants(&index).expect("invariants");
            let after = reachable_mask(&index);
            lost += (0..index.len())
                .filter(|row| before[*row] && !after[*row])
                .count();
            for (other, links) in before_links.iter().enumerate() {
                let now = index.neighbours(other as u32, 0).expect("links");
                if now.contains(&node)
                    && !links.contains(&node)
                    && !before[other]
                    && other as u32 != node
                {
                    new_pred_unreachable += 1;
                }
            }
            let preds: Vec<u32> = (0..index.len() as u32)
                .filter(|other| index.neighbours(*other, 0).expect("links").contains(&node))
                .collect();
            if preds.len() == 1 {
                watched.push((preds[0], node));
            }
        }
        let final_mask = reachable_mask(&index);
        let mut removed = 0usize;
        let mut removed_and_unreachable = 0usize;
        for (pred, node) in watched {
            let still = index.neighbours(pred, 0).expect("links").contains(&node);
            if !still {
                removed += 1;
                if !final_mask[node as usize] {
                    removed_and_unreachable += 1;
                }
            }
        }
        let reached = final_mask.iter().filter(|seen| **seen).count();
        let layer0 = index.len() - index.unreachable_nodes().expect("layer0").len();
        let entry = index.logical_id(index.entry().expect("entry")).expect("id");
        let built = HnswIndex::build_keeping_an_in_edge(&collection, params).expect("public");
        assert_eq!(
            built.unreachable_nodes().expect("walk").len(),
            index.unreachable_nodes().expect("walk").len()
        );
        let report = format!(
            "reached={reached}/{} layer0={layer0} lost={lost} repaired={} displaced={} bad_pred={new_pred_unreachable} sole_removed={removed} sole_removed_unreachable={removed_and_unreachable} entry={entry}",
            index.len(),
            index.repaired_edges,
            index.displaced_by_repair
        );
        assert_eq!(
            report,
            "reached=160/160 layer0=100 lost=0 repaired=5 displaced=5 bad_pred=0 sole_removed=4 sole_removed_unreachable=0 entry=121"
        );
    }

    #[test]
    fn orthogonal_geometry_connectivity_depends_on_the_metric_and_the_scale() {
        let params = BuildParams::new(4, 4, 1, 8).expect("params");
        let mut report = String::new();
        for (name, metric, scale) in [
            ("dot-5", Metric::Dot, 5.0f32),
            ("cosine-5", Metric::Cosine, 5.0),
            ("squared-5", Metric::SquaredEuclidean, 5.0),
            ("dot-1", Metric::Dot, 1.0),
        ] {
            let collection = orthogonal_with(metric, scale);
            let index = HnswIndex::build(&collection, params).expect("build");
            let reached = collection.len() - index.unreachable_nodes().expect("walk").len();
            report.push_str(&format!("{name} reached={reached}/{}\n", collection.len()));
        }
        let mut identical = Collection::new(4, Metric::Dot).expect("dimension");
        for id in 1..=40u64 {
            identical.insert(id, &[1.0, 0.0, 0.0, 0.0]).expect("left");
        }
        for id in 41..=80u64 {
            identical.insert(id, &[-1.0, 0.0, 0.0, 0.0]).expect("right");
        }
        let index = HnswIndex::build(&identical, params).expect("identical");
        let reached = identical.len() - index.unreachable_nodes().expect("walk").len();
        report.push_str(&format!("identical-opposite-dot reached={reached}/80\n"));
        for metric in [Metric::Cosine, Metric::SquaredEuclidean] {
            let mut collection = Collection::new(4, metric).expect("dimension");
            for id in 1..=40u64 {
                collection.insert(id, &[1.0, 0.0, 0.0, 0.0]).expect("left");
            }
            for id in 41..=80u64 {
                collection
                    .insert(id, &[-1.0, 0.0, 0.0, 0.0])
                    .expect("right");
            }
            let index = HnswIndex::build(&collection, params).expect("metric");
            let reached = collection.len() - index.unreachable_nodes().expect("walk").len();
            let name = match metric {
                Metric::Cosine => "cosine",
                Metric::SquaredEuclidean => "squared",
                Metric::Dot => "dot",
            };
            report.push_str(&format!("identical-opposite-{name} reached={reached}/80\n"));
        }
        let mut near = Collection::new(4, Metric::Dot).expect("dimension");
        for id in 1..=80u64 {
            near.insert(id, &[1.0, id as f32 * 1.0e-4, 0.0, 0.0])
                .expect("near");
        }
        let index = HnswIndex::build(&near, params).expect("near");
        let reached = near.len() - index.unreachable_nodes().expect("walk").len();
        report.push_str(&format!("near-duplicate reached={reached}/80\n"));
        assert_eq!(
            report,
            "dot-5 reached=149/160\n\
cosine-5 reached=160/160\n\
squared-5 reached=160/160\n\
dot-1 reached=149/160\n\
identical-opposite-dot reached=9/80\n\
identical-opposite-cosine reached=9/80\n\
identical-opposite-squared reached=9/80\n\
near-duplicate reached=80/80\n"
        );
    }

    #[test]
    fn identical_payloads_stay_separate_records_and_lose_directed_reach() {
        let mut report = String::new();
        for (name, rows, groups, m, seed, reverse_ids) in [
            ("one-m4-seed1", 80usize, 1usize, 4u32, 1u64, false),
            ("one-m16-seed1", 80, 1, 16, 1, false),
            ("one-m4-seed2", 80, 1, 4, 2, false),
            ("one-m4-reversed-ids", 80, 1, 4, 1, true),
            ("eight-m4-seed1", 80, 8, 4, 1, false),
            ("eight-m16-seed1", 80, 8, 16, 1, false),
        ] {
            let mut collection = Collection::new(4, Metric::Dot).expect("dimension");
            let per_group = rows / groups;
            for row in 0..rows {
                let group = row / per_group;
                let id = if reverse_ids {
                    (rows - row) as u64
                } else {
                    (row + 1) as u64
                };
                let mut vector = vec![0.0f32; 4];
                vector[group % 4] = if group % 2 == 0 { 1.0 } else { -1.0 };
                collection.insert(id, &vector).expect("insert");
            }
            let ef = m.max(8);
            let index = HnswIndex::build(
                &collection,
                BuildParams::new(m, 4, seed, ef).expect("params"),
            )
            .expect("build");
            assert_eq!(index.len(), rows);
            assert_eq!(collection.len(), rows);
            let layer0 = rows - index.unreachable_nodes().expect("walk").len();
            let any = reachable_mask(&index).iter().filter(|seen| **seen).count();
            let mut incoming = vec![0u32; rows];
            for node in 0..rows as u32 {
                for &neighbor in index.neighbours(node, 0).expect("links") {
                    incoming[neighbor as usize] += 1;
                }
            }
            let unreachable = index.unreachable_nodes().expect("walk");
            let mut missing = vec![false; rows];
            for node in unreachable {
                missing[node as usize] = true;
            }
            let zero_in = incoming.iter().filter(|degree| **degree == 0).count();
            let positive_missing = incoming
                .iter()
                .enumerate()
                .filter(|(node, degree)| **degree > 0 && missing[*node])
                .count();
            let mut strict = 0usize;
            let mut tie = 0usize;
            let mut total = 0usize;
            for group in 0..groups {
                let mut vector = vec![0.0f32; 4];
                vector[group % 4] = if group % 2 == 0 { 1.0 } else { -1.0 };
                let exact = collection.search(&vector, 5).expect("exact");
                let hits = index.search(&vector, 5, ef).expect("hnsw");
                total += exact.len();
                let cutoff = exact.last().expect("k").score;
                for hit in &hits {
                    if exact.iter().any(|row| row.id == hit.id) {
                        strict += 1;
                    }
                    if hit.score >= cutoff {
                        tie += 1;
                    }
                }
            }
            report.push_str(&format!(
                "{name} layer0={layer0}/{rows} any={any}/{rows} zero_in={zero_in} positive_missing={positive_missing} strict={strict}/{total} tie={tie}/{total}\n"
            ));
        }
        let mut collection = Collection::new(4, Metric::Dot).expect("dimension");
        for id in 1..=80u64 {
            collection
                .insert(id, &[1.0, 0.0, 0.0, 0.0])
                .expect("insert");
        }
        let repaired = HnswIndex::build_keeping_an_in_edge(
            &collection,
            BuildParams::new(4, 4, 1, 8).expect("params"),
        )
        .expect("repair");
        let layer0 = collection.len() - repaired.unreachable_nodes().expect("walk").len();
        let any = reachable_mask(&repaired)
            .iter()
            .filter(|seen| **seen)
            .count();
        report.push_str(&format!(
            "one-m4-seed1-repair layer0={layer0}/80 any={any}/80 repaired={} displaced={}\n",
            repaired.stats().repaired_edges,
            repaired.stats().displaced_by_repair
        ));
        let mut end = HnswIndex::build(&collection, BuildParams::new(4, 4, 1, 8).expect("params"))
            .expect("build");
        let restore = end
            .experimental_restore_unreachable_in_edges()
            .expect("restore");
        let after = collection.len() - end.unreachable_nodes().expect("walk").len();
        for node in 0..end.len() as u32 {
            let list = end.neighbours(node, 0).expect("links");
            assert!(list.len() <= 8, "degree cap");
            assert!(!list.contains(&node), "self");
            assert_eq!(
                list.iter().collect::<std::collections::HashSet<_>>().len(),
                list.len(),
                "duplicate"
            );
        }
        report.push_str(&format!(
            "one-m4-seed1-end-restore layer0={after}/80 added={} displaced={} skipped={}\n",
            restore.added, restore.displaced, restore.skipped
        ));
        assert_eq!(
            report,
            "one-m4-seed1 layer0=10/80 any=15/80 zero_in=71 positive_missing=0 strict=5/5 tie=5/5\n\
one-m16-seed1 layer0=33/80 any=34/80 zero_in=47 positive_missing=0 strict=5/5 tie=5/5\n\
one-m4-seed2 layer0=10/80 any=17/80 zero_in=71 positive_missing=0 strict=5/5 tie=5/5\n\
one-m4-reversed-ids layer0=80/80 any=80/80 zero_in=0 positive_missing=0 strict=5/5 tie=5/5\n\
eight-m4-seed1 layer0=10/80 any=40/80 zero_in=44 positive_missing=27 strict=20/40 tie=40/40\n\
eight-m16-seed1 layer0=80/80 any=80/80 zero_in=0 positive_missing=0 strict=40/40 tie=40/40\n\
one-m4-seed1-repair layer0=11/80 any=16/80 repaired=71 displaced=71\n\
one-m4-seed1-end-restore layer0=10/80 added=0 displaced=0 skipped=70\n"
        );
    }

    fn duplicate_collection(metric: Metric, ids: &[u64]) -> Collection {
        let mut collection = Collection::new(4, metric).expect("dimension");
        for id in ids {
            collection
                .insert(*id, &[1.0, 0.0, 0.0, 0.0])
                .expect("insert");
        }
        collection
    }

    fn layer0_count(index: &HnswIndex<'_>) -> usize {
        index.len() - index.unreachable_nodes().expect("walk").len()
    }

    fn strict_and_tie(
        collection: &Collection,
        index: &HnswIndex<'_>,
        query: &[f32],
        k: usize,
        ef: u32,
    ) -> (usize, usize, usize) {
        let exact = collection.search(query, k).expect("exact");
        let hits = index.search(query, k, ef).expect("hnsw");
        let cutoff = exact.last().expect("k").score;
        let strict = exact
            .iter()
            .filter(|row| hits.iter().any(|hit| hit.id == row.id))
            .count();
        let tie = hits.iter().filter(|hit| hit.score >= cutoff).count();
        (strict, tie, hits.len())
    }

    #[test]
    fn newer_ties_and_a_protected_tree_change_duplicate_reach() {
        let query = [1.0f32, 0.0, 0.0, 0.0];
        let params = BuildParams::new(4, 4, 1, 8).expect("params");
        let forward: Vec<u64> = (1..=80).collect();
        let reversed: Vec<u64> = (1..=80).rev().collect();
        let mut rng = SplitMix64::new(7);
        let mut shuffled = forward.clone();
        for index in (1..shuffled.len()).rev() {
            let swap = (rng.next_u64() as usize) % (index + 1);
            shuffled.swap(index, swap);
        }
        let mut report = String::new();
        for (name, ids) in [
            ("forward", &forward),
            ("reversed", &reversed),
            ("shuffled", &shuffled),
        ] {
            let collection = duplicate_collection(Metric::Dot, ids);
            let baseline = HnswIndex::build(&collection, params).expect("base");
            let newer = HnswIndex::build_preferring_newer_ties(&collection, params).expect("newer");
            let mut tree = HnswIndex::build(&collection, params).expect("tree");
            let repair = tree.experimental_protect_layer0_reach().expect("repair");
            let (base_strict, base_tie, _) = strict_and_tie(&collection, &baseline, &query, 5, 8);
            let (new_strict, new_tie, _) = strict_and_tie(&collection, &newer, &query, 5, 8);
            let (tree_strict, tree_tie, tree_hits) =
                strict_and_tie(&collection, &tree, &query, 20, 20);
            let ordered = newer
                .search(&query, 5, 8)
                .expect("order")
                .windows(2)
                .all(|pair| pair[0].score > pair[1].score || pair[0].id <= pair[1].id);
            report.push_str(&format!(
                "{name} base={} newer={} new_strict={new_strict}/5 new_tie={new_tie}/5 base_strict={base_strict}/5 base_tie={base_tie}/5 tree={}/80 added={} displaced={} lost={} tree_strict={tree_strict}/20 tree_tie={tree_tie}/{tree_hits} ordered={ordered}\n",
                layer0_count(&baseline),
                layer0_count(&newer),
                repair.reachable_after,
                repair.added,
                repair.displaced,
                repair.lost
            ));
        }
        for (name, metric) in [
            ("cosine", Metric::Cosine),
            ("squared", Metric::SquaredEuclidean),
        ] {
            let collection = duplicate_collection(metric, &forward);
            let baseline = HnswIndex::build(&collection, params).expect("base");
            let newer = HnswIndex::build_preferring_newer_ties(&collection, params).expect("newer");
            report.push_str(&format!(
                "{name} base={} newer={}\n",
                layer0_count(&baseline),
                layer0_count(&newer)
            ));
        }
        let wide = BuildParams::new(16, 4, 1, 16).expect("wide");
        let collection = duplicate_collection(Metric::Dot, &forward);
        report.push_str(&format!(
            "forward-m16 base={} newer={}\n",
            layer0_count(&HnswIndex::build(&collection, wide).expect("base")),
            layer0_count(
                &HnswIndex::build_preferring_newer_ties(&collection, wide).expect("newer")
            )
        ));
        let mut near = Collection::new(4, Metric::Dot).expect("dimension");
        for id in 1..=80u64 {
            near.insert(id, &[1.0, id as f32 * 1.0e-4, 0.0, 0.0])
                .expect("near");
        }
        report.push_str(&format!(
            "near base={} newer={}\n",
            layer0_count(&HnswIndex::build(&near, params).expect("base")),
            layer0_count(&HnswIndex::build_preferring_newer_ties(&near, params).expect("newer"))
        ));
        let mut groups = Collection::new(4, Metric::Dot).expect("dimension");
        for row in 0..80u64 {
            let group = row / 10;
            let mut vector = [0.0f32; 4];
            vector[(group % 4) as usize] = if group % 2 == 0 { 1.0 } else { -1.0 };
            groups.insert(row + 1, &vector).expect("group");
        }
        let eight_base = HnswIndex::build(&groups, params).expect("base");
        let eight_newer = HnswIndex::build_preferring_newer_ties(&groups, params).expect("newer");
        let group_query = [1.0f32, 0.0, 0.0, 0.0];
        let (base_strict, base_tie, _) = strict_and_tie(&groups, &eight_base, &group_query, 5, 8);
        let (new_strict, new_tie, _) = strict_and_tie(&groups, &eight_newer, &group_query, 5, 8);
        report.push_str(&format!(
            "eight base={} newer={} base_strict={base_strict}/5 base_tie={base_tie}/5 new_strict={new_strict}/5 new_tie={new_tie}/5\n",
            layer0_count(&eight_base),
            layer0_count(&eight_newer)
        ));
        let mid = BuildParams::new(8, 4, 1, 8).expect("mid");
        let seed2 = BuildParams::new(4, 4, 2, 8).expect("seed2");
        let forward_collection = duplicate_collection(Metric::Dot, &forward);
        for (label, built) in [("forward-m8", mid), ("forward-seed2", seed2)] {
            report.push_str(&format!(
                "{label} base={} newer={}\n",
                layer0_count(&HnswIndex::build(&forward_collection, built).expect("base")),
                layer0_count(
                    &HnswIndex::build_preferring_newer_ties(&forward_collection, built)
                        .expect("newer")
                )
            ));
        }
        let (wide_base_strict, wide_base_tie, wide_base_hits) = strict_and_tie(
            &forward_collection,
            &HnswIndex::build(&forward_collection, params).expect("base"),
            &query,
            20,
            20,
        );
        let (wide_new_strict, wide_new_tie, wide_new_hits) = strict_and_tie(
            &forward_collection,
            &HnswIndex::build_preferring_newer_ties(&forward_collection, params).expect("newer"),
            &query,
            20,
            20,
        );
        report.push_str(&format!(
            "forward-k20 base_strict={wide_base_strict}/20 base_tie={wide_base_tie}/{wide_base_hits} new_strict={wide_new_strict}/20 new_tie={wide_new_tie}/{wide_new_hits}\n"
        ));
        assert_eq!(
            report,
            "forward base=10 newer=80 new_strict=5/5 new_tie=5/5 base_strict=5/5 base_tie=5/5 tree=13/80 added=3 displaced=3 lost=0 tree_strict=12/20 tree_tie=12/12 ordered=true\n\
reversed base=80 newer=80 new_strict=5/5 new_tie=5/5 base_strict=5/5 base_tie=5/5 tree=80/80 added=0 displaced=0 lost=0 tree_strict=20/20 tree_tie=20/20 ordered=true\n\
shuffled base=39 newer=80 new_strict=2/5 new_tie=5/5 base_strict=5/5 base_tie=5/5 tree=48/80 added=9 displaced=9 lost=0 tree_strict=18/20 tree_tie=20/20 ordered=true\n\
cosine base=10 newer=80\n\
squared base=10 newer=80\n\
forward-m16 base=33 newer=80\n\
near base=80 newer=80\n\
eight base=10 newer=80 base_strict=5/5 base_tie=5/5 new_strict=5/5 new_tie=5/5\n\
forward-m8 base=18 newer=80\n\
forward-seed2 base=10 newer=80\n\
forward-k20 base_strict=9/20 base_tie=9/9 new_strict=20/20 new_tie=20/20\n"
        );
    }

    #[test]
    fn cosine_cache_matches_the_public_cosine_of_each_hit() {
        let mut collection = Collection::new(4, Metric::Cosine).expect("dimension");
        for id in 1..=20u64 {
            collection
                .insert(id, &[id as f32, 1.0, 0.5, 0.25])
                .expect("insert");
        }
        let index = HnswIndex::build(&collection, BuildParams::new(4, 4, 1, 8).expect("params"))
            .expect("build");
        assert_eq!(index.stored_norms.len(), 20);
        let query = [1.0f32, 0.0, 0.0, 1.0];
        let hits = index.search(&query, 5, 8).expect("search");
        assert!(!hits.is_empty());
        for hit in hits {
            let row = collection.row_at(hit.id as usize - 1).expect("row");
            assert_eq!(hit.score, crate::cosine(&query, row).expect("cosine"));
        }
    }

    #[test]
    fn traced_pairs_count_each_construction_score_once() {
        let collection = duplicate_collection(Metric::Dot, &(1..=40).collect::<Vec<_>>());
        let (index, trace) = HnswIndex::build_tracing_pairs(
            &collection,
            BuildParams::new(4, 4, 1, 8).expect("params"),
        )
        .expect("trace");
        assert_eq!(trace.evaluations, index.stats().score_evaluations);
        assert!(trace.unique_pairs <= trace.evaluations);
        assert!(index.pair_counts.is_none());
        let spread = spread_rows(200, 32, Metric::Dot, 0x5646_3034_0000_0001);
        let (index, trace) =
            HnswIndex::build_tracing_pairs(&spread, BuildParams::new(8, 4, 1, 32).expect("params"))
                .expect("spread");
        assert_eq!(trace.evaluations, index.stats().score_evaluations);
        assert_eq!(trace.stored_evaluations, index.stats().pair_scores);
        assert_eq!(
            (
                trace.evaluations,
                trace.unique_pairs,
                trace.stored_evaluations,
                trace.stored_unique,
                trace.stored_repeats_within,
                trace.stored_repeats_across,
            ),
            (74805, 18466, 56401, 8183, 13861, 34357),
            "pair repetition on 200x32"
        );
    }

    fn any_layer_count(index: &HnswIndex<'_>) -> usize {
        reachable_mask(index).iter().filter(|seen| **seen).count()
    }

    fn zero_in_degree(index: &HnswIndex<'_>) -> usize {
        let mut incoming = vec![0u32; index.len()];
        for node in 0..index.len() as u32 {
            for &neighbor in index.neighbours(node, 0).expect("links") {
                incoming[neighbor as usize] += 1;
            }
        }
        incoming.iter().filter(|degree| **degree == 0).count()
    }

    fn selection_line(
        name: &str,
        collection: &Collection,
        index: &HnswIndex<'_>,
        query: &[f32],
    ) -> String {
        let (strict5, tie5, returned5) = strict_and_tie(collection, index, query, 5, 16);
        let (strict20, tie20, returned20) = strict_and_tie(collection, index, query, 20, 32);
        format!(
            "{name} layer0={} any={} zero={} s5={strict5}/5 t5={tie5}/{returned5} s20={strict20}/20 t20={tie20}/{returned20} scores={} expansions={} prunes={}\n",
            layer0_count(index),
            any_layer_count(index),
            zero_in_degree(index),
            index.stats().score_evaluations,
            index.stats().expansions,
            index.stats().prunes
        )
    }

    #[test]
    fn neighbour_policies_change_duplicate_reach_without_becoming_the_default() {
        let query = [1.0f32, 0.0, 0.0, 0.0];
        let params = BuildParams::new(4, 4, 1, 8).expect("params");
        let forward: Vec<u64> = (1..=80).collect();
        let collection = duplicate_collection(Metric::Dot, &forward);
        let baseline = HnswIndex::build(&collection, params).expect("build");
        let same = HnswIndex::build_selecting(
            &collection,
            params,
            SelectionPolicy::current(),
            false,
            false,
        )
        .expect("current");
        for node in 0..baseline.len() as u32 {
            assert_eq!(
                baseline.neighbours(node, 0).expect("links"),
                same.neighbours(node, 0).expect("links")
            );
        }
        let mut report = String::new();
        for (name, policy, newer) in [
            ("current", SelectionPolicy::current(), false),
            (
                "nofill",
                SelectionPolicy {
                    equal_cost_is_diverse: false,
                    keep_rejected: false,
                    keep_short_lists: false,
                },
                false,
            ),
            (
                "equalfill",
                SelectionPolicy {
                    equal_cost_is_diverse: true,
                    keep_rejected: true,
                    keep_short_lists: false,
                },
                false,
            ),
            ("hnswlib", SelectionPolicy::hnswlib_0_8_0(), false),
            ("hnswlib-newer", SelectionPolicy::hnswlib_0_8_0(), true),
        ] {
            let index = HnswIndex::build_selecting(&collection, params, policy, newer, false)
                .expect("policy");
            let ordered = index
                .search(&query, 5, 16)
                .expect("order")
                .windows(2)
                .all(|pair| pair[0].score > pair[1].score || pair[0].id <= pair[1].id);
            assert!(ordered, "{name}");
            report.push_str(&selection_line(name, &collection, &index, &query));
        }
        let reversed = duplicate_collection(Metric::Dot, &(1..=80).rev().collect::<Vec<_>>());
        let mut rng = SplitMix64::new(7);
        let mut ids: Vec<u64> = (1..=80).collect();
        for index in (1..ids.len()).rev() {
            let swap = (rng.next_u64() as usize) % (index + 1);
            ids.swap(index, swap);
        }
        let shuffled = duplicate_collection(Metric::Dot, &ids);
        let cosine = duplicate_collection(Metric::Cosine, &forward);
        let squared = duplicate_collection(Metric::SquaredEuclidean, &forward);
        let mut near = Collection::new(4, Metric::Dot).expect("dimension");
        for id in 1..=80u64 {
            near.insert(id, &[1.0, id as f32 * 1.0e-4, 0.0, 0.0])
                .expect("near");
        }
        let mut groups = Collection::new(4, Metric::Dot).expect("dimension");
        for row in 0..80u64 {
            let group = row / 10;
            let mut vector = [0.0f32; 4];
            vector[(group % 4) as usize] = if group % 2 == 0 { 1.0 } else { -1.0 };
            groups.insert(row + 1, &vector).expect("group");
        }
        for (label, rows) in [
            ("reversed", &reversed),
            ("shuffled", &shuffled),
            ("cosine", &cosine),
            ("squared", &squared),
            ("near", &near),
            ("eight", &groups),
        ] {
            for (name, policy, newer) in [
                ("current", SelectionPolicy::current(), false),
                ("hnswlib", SelectionPolicy::hnswlib_0_8_0(), false),
                ("hnswlib-newer", SelectionPolicy::hnswlib_0_8_0(), true),
            ] {
                let index =
                    HnswIndex::build_selecting(rows, params, policy, newer, false).expect("policy");
                report.push_str(&selection_line(
                    &format!("{label}-{name}"),
                    rows,
                    &index,
                    &query,
                ));
            }
        }
        for (label, m) in [("m8", 8u32), ("m16", 16u32)] {
            let wide = BuildParams::new(m, 4, 1, m.max(8)).expect("wide");
            for (name, policy, newer) in [
                ("current", SelectionPolicy::current(), false),
                ("hnswlib", SelectionPolicy::hnswlib_0_8_0(), false),
                ("hnswlib-newer", SelectionPolicy::hnswlib_0_8_0(), true),
            ] {
                let index = HnswIndex::build_selecting(&collection, wide, policy, newer, false)
                    .expect("wide");
                report.push_str(&selection_line(
                    &format!("{label}-{name}"),
                    &collection,
                    &index,
                    &query,
                ));
            }
        }
        let seed2 = BuildParams::new(4, 4, 2, 8).expect("seed2");
        for (name, policy) in [
            ("current", SelectionPolicy::current()),
            ("hnswlib", SelectionPolicy::hnswlib_0_8_0()),
        ] {
            let index =
                HnswIndex::build_selecting(&collection, seed2, policy, false, false).expect("seed");
            report.push_str(&selection_line(
                &format!("seed2-{name}"),
                &collection,
                &index,
                &query,
            ));
        }
        let orthogonal = orthogonal_clusters();
        let orthogonal_params = BuildParams::new(4, 4, 1, 8).expect("orthogonal");
        for (name, policy) in [
            ("current", SelectionPolicy::current()),
            ("hnswlib", SelectionPolicy::hnswlib_0_8_0()),
        ] {
            let index =
                HnswIndex::build_selecting(&orthogonal, orthogonal_params, policy, false, false)
                    .expect("orthogonal");
            let (matched, total) = recall_at(&orthogonal, &index, &orthogonal_queries(), 5, 16);
            report.push_str(&format!(
                "orthogonal-{name} layer0={} any={} recall={matched}/{total}\n",
                layer0_count(&index),
                any_layer_count(&index)
            ));
        }
        assert_eq!(
            report,
            "current layer0=10 any=15 zero=71 s5=5/5 t5=5/5 s20=9/20 t20=9/9 scores=8822 expansions=936 prunes=348
nofill layer0=9 any=15 zero=72 s5=2/5 t5=5/5 s20=3/20 t20=9/9 scores=1403 expansions=737 prunes=13
equalfill layer0=10 any=15 zero=71 s5=5/5 t5=5/5 s20=9/20 t20=9/9 scores=14938 expansions=936 prunes=348
hnswlib layer0=10 any=15 zero=71 s5=5/5 t5=5/5 s20=9/20 t20=9/9 scores=14929 expansions=936 prunes=348
hnswlib-newer layer0=80 any=80 zero=0 s5=5/5 t5=5/5 s20=20/20 t20=20/20 scores=2477 expansions=1168 prunes=64
reversed-current layer0=80 any=80 zero=0 s5=5/5 t5=5/5 s20=20/20 t20=20/20 scores=2347 expansions=1065 prunes=64
reversed-hnswlib layer0=80 any=80 zero=0 s5=5/5 t5=5/5 s20=20/20 t20=20/20 scores=2434 expansions=1065 prunes=64
reversed-hnswlib-newer layer0=80 any=80 zero=0 s5=5/5 t5=5/5 s20=20/20 t20=20/20 scores=2434 expansions=1065 prunes=64
shuffled-current layer0=39 any=42 zero=42 s5=5/5 t5=5/5 s20=18/20 t20=20/20 scores=7926 expansions=904 prunes=297
shuffled-hnswlib layer0=39 any=42 zero=42 s5=5/5 t5=5/5 s20=18/20 t20=20/20 scores=12180 expansions=904 prunes=297
shuffled-hnswlib-newer layer0=80 any=80 zero=0 s5=4/5 t5=5/5 s20=19/20 t20=20/20 scores=2449 expansions=1091 prunes=64
cosine-current layer0=10 any=15 zero=71 s5=5/5 t5=5/5 s20=9/20 t20=9/9 scores=8822 expansions=936 prunes=348
cosine-hnswlib layer0=10 any=15 zero=71 s5=5/5 t5=5/5 s20=9/20 t20=9/9 scores=14929 expansions=936 prunes=348
cosine-hnswlib-newer layer0=80 any=80 zero=0 s5=5/5 t5=5/5 s20=20/20 t20=20/20 scores=2477 expansions=1168 prunes=64
squared-current layer0=10 any=15 zero=71 s5=5/5 t5=5/5 s20=9/20 t20=9/9 scores=8822 expansions=936 prunes=348
squared-hnswlib layer0=10 any=15 zero=71 s5=5/5 t5=5/5 s20=9/20 t20=9/9 scores=14929 expansions=936 prunes=348
squared-hnswlib-newer layer0=80 any=80 zero=0 s5=5/5 t5=5/5 s20=20/20 t20=20/20 scores=2477 expansions=1168 prunes=64
near-current layer0=80 any=80 zero=0 s5=5/5 t5=5/5 s20=20/20 t20=20/20 scores=2224 expansions=941 prunes=64
near-hnswlib layer0=80 any=80 zero=0 s5=5/5 t5=5/5 s20=20/20 t20=20/20 scores=1855 expansions=941 prunes=19
near-hnswlib-newer layer0=80 any=80 zero=0 s5=5/5 t5=5/5 s20=20/20 t20=20/20 scores=1855 expansions=941 prunes=19
eight-current layer0=10 any=40 zero=44 s5=5/5 t5=5/5 s20=9/20 t20=9/9 scores=7849 expansions=968 prunes=300
eight-hnswlib layer0=10 any=21 zero=44 s5=0/5 t5=0/5 s20=0/20 t20=0/9 scores=8973 expansions=1014 prunes=201
eight-hnswlib-newer layer0=40 any=60 zero=0 s5=5/5 t5=5/5 s20=10/20 t20=10/20 scores=2615 expansions=1071 prunes=49
m8-current layer0=18 any=20 zero=63 s5=5/5 t5=5/5 s20=17/20 t20=17/17 scores=25561 expansions=782 prunes=504
m8-hnswlib layer0=18 any=20 zero=63 s5=5/5 t5=5/5 s20=17/20 t20=17/17 scores=79951 expansions=782 prunes=504
m8-hnswlib-newer layer0=80 any=80 zero=0 s5=5/5 t5=5/5 s20=20/20 t20=20/20 scores=4166 expansions=1632 prunes=0
m16-current layer0=33 any=34 zero=47 s5=5/5 t5=5/5 s20=20/20 t20=20/20 scores=74613 expansions=1219 prunes=752
m16-hnswlib layer0=33 any=34 zero=47 s5=5/5 t5=5/5 s20=20/20 t20=20/20 scores=430907 expansions=1219 prunes=752
m16-hnswlib-newer layer0=80 any=80 zero=0 s5=5/5 t5=5/5 s20=20/20 t20=20/20 scores=10336 expansions=2322 prunes=0
seed2-current layer0=10 any=17 zero=71 s5=5/5 t5=5/5 s20=9/20 t20=9/9 scores=8831 expansions=965 prunes=352
seed2-hnswlib layer0=10 any=17 zero=71 s5=5/5 t5=5/5 s20=9/20 t20=9/9 scores=14947 expansions=965 prunes=352
orthogonal-current layer0=149 any=149 recall=40/40
orthogonal-hnswlib layer0=160 any=160 recall=35/40
"
        );
    }

    #[test]
    fn orthogonal_selection_cells_separate_equality_from_backfill() {
        let collection = orthogonal_clusters();
        let params = BuildParams::new(4, 4, 1, 8).expect("params");
        let queries = orthogonal_queries();
        let mut report = String::new();
        for (name, policy) in [
            ("current", SelectionPolicy::current()),
            (
                "nofill",
                SelectionPolicy {
                    equal_cost_is_diverse: false,
                    keep_rejected: false,
                    keep_short_lists: false,
                },
            ),
            (
                "equalfill",
                SelectionPolicy {
                    equal_cost_is_diverse: true,
                    keep_rejected: true,
                    keep_short_lists: false,
                },
            ),
            ("hnswlib", SelectionPolicy::hnswlib_0_8_0()),
        ] {
            let index = HnswIndex::build_selecting(&collection, params, policy, false, false)
                .expect("build");
            let (matched, total) = recall_at(&collection, &index, &queries, 5, 16);
            report.push_str(&format!(
                "{name} layer0={} recall={matched}/{total} scores={}\n",
                layer0_count(&index),
                index.stats().score_evaluations
            ));
        }
        assert_eq!(
            report,
            "current layer0=149 recall=40/40 scores=8460\n\
nofill layer0=135 recall=40/40 scores=4487\n\
equalfill layer0=160 recall=35/40 scores=7221\n\
hnswlib layer0=160 recall=35/40 scores=5077\n"
        );
    }

    #[test]
    fn copied_adjacency_and_a_reused_workspace_match_the_public_search() {
        let collection = spread_rows(40, 16, Metric::Dot, 0x5646_3034_0000_0001);
        let index = HnswIndex::build(&collection, BuildParams::new(8, 4, 1, 16).expect("params"))
            .expect("build");
        let queries = spread_queries(4, 16, 0x5646_3034_0000_0016);
        let mut workspace = SearchWorkspace::reserve(index.len()).expect("workspace");
        workspace.scratch.visit_generation = u32::MAX;
        workspace.scratch.query_generation = u32::MAX;
        for (index_ef, ef) in [(8u32, 8u32), (1, 16)] {
            let query = &queries[index_ef as usize % queries.len()];
            let fresh = index.search_with_stats(query, 5, ef).expect("fresh");
            let copied = index
                .search_with_adjacency_copy(query, 5, ef, true)
                .expect("copy");
            let reused = index
                .search_with_workspace(query, 5, ef, &mut workspace)
                .expect("reuse");
            assert_eq!(fresh.0, reused.0);
            assert_eq!(fresh.1, reused.1);
            assert_eq!(fresh.0, copied.0);
            assert_eq!(fresh.1, copied.1);
        }
        let wrong = SearchWorkspace::reserve(3).expect("small");
        assert!(
            index
                .search_with_workspace(&queries[0], 5, 8, &mut { wrong })
                .is_err()
        );
    }

    #[test]
    fn workspace_recovers_after_query_errors_and_supports_independent_readers() {
        let collection = spread_rows(48, 12, Metric::Dot, 0x5646_3034_0000_0001);
        let index = HnswIndex::build(&collection, BuildParams::new(8, 4, 1, 16).expect("params"))
            .expect("build");
        let queries = spread_queries(2, 12, 0x5646_3034_0000_0016);
        let mut workspace = SearchWorkspace::reserve(index.len()).expect("workspace");
        assert_eq!(
            index.search_with_workspace(&[], 3, 8, &mut workspace),
            Err(Error::DimensionMismatch { left: 0, right: 12 })
        );
        for (query, k, ef) in [(&queries[0], 3, 8), (&queries[1], 7, 16)] {
            let fresh = index.search_with_stats(query, k, ef).expect("fresh");
            let reused = index
                .search_with_workspace(query, k, ef, &mut workspace)
                .expect("reused");
            assert_eq!(fresh, reused);
        }
        std::thread::scope(|scope| {
            let a = scope.spawn(|| index.search(&queries[0], 5, 8).expect("reader a"));
            let b = scope.spawn(|| index.search(&queries[1], 5, 8).expect("reader b"));
            assert_eq!(
                a.join().expect("join a"),
                index.search(&queries[0], 5, 8).expect("serial a")
            );
            assert_eq!(
                b.join().expect("join b"),
                index.search(&queries[1], 5, 8).expect("serial b")
            );
        });
    }

    #[test]
    fn an_insertion_pair_cache_keeps_the_graph_and_the_hits() {
        let collection = duplicate_collection(Metric::Dot, &(1..=40).collect::<Vec<_>>());
        let params = BuildParams::new(4, 4, 1, 8).expect("params");
        let plain = HnswIndex::build(&collection, params).expect("plain");
        let cached = HnswIndex::build_selecting(
            &collection,
            params,
            SelectionPolicy::current(),
            false,
            true,
        )
        .expect("cached");
        for node in 0..plain.len() as u32 {
            for layer in 0..=plain.level(node).expect("level") {
                assert_eq!(
                    plain.neighbours(node, layer).expect("plain"),
                    cached.neighbours(node, layer).expect("cached")
                );
            }
        }
        let query = [1.0f32, 0.0, 0.0, 0.0];
        assert_eq!(
            plain.search(&query, 5, 8).expect("plain"),
            cached.search(&query, 5, 8).expect("cached")
        );
        assert!(cached.stats().cache_hits > 0);
        assert!(cached.stats().cache_peak_entries > 0);
        assert!(cached.stats().cache_peak_entries <= PAIR_CACHE_ENTRY_LIMIT);
        assert!(cached.stats().cache_peak_capacity >= cached.stats().cache_peak_entries);
        assert!(cached.stats().score_evaluations < plain.stats().score_evaluations);
        assert_eq!(plain.stats().cache_hits, 0);
    }
}
