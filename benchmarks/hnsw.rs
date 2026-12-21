//! HNSW recall and latency harness. This is not part of the library API.
//!
//! Dataset rows and query rows use separate seeds. The timed call is the public
//! search. Recall, score checks, and file writes happen outside that call.
//! `efSearch` sweeps reuse one built graph.

#[path = "rng.rs"]
mod rng;

pub use rng::{SplitMix64, percentile, repair_zero_norm};

use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use vectorforge::hnsw::{BuildParams, BuildStats, GraphFootprint, HnswIndex};
use vectorforge::{Collection, CollectionStorage, Hit, Metric, cosine, dot, squared_euclidean};

/// Same stream as the exact-scan baseline.
pub const DATA_SEED: u64 = rng::SEED;
/// Queries are not a continuation of the dataset stream.
pub const QUERY_SEED: u64 = 0x5646_3034_0000_0016;
pub const GRAPH_SEED: u64 = 0x5646_3034_0000_0014;
pub const LEVEL_CAP: u32 = 16;
/// Added to a cluster centre. The centre itself comes from the spread generator.
pub const CLUSTER_NOISE: f32 = 0.05;
pub const STAGE_A_EF: [u32; 5] = [16, 32, 64, 128, 256];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Spread,
    Clustered { clusters: usize },
}

impl Shape {
    pub fn name(self) -> String {
        match self {
            Shape::Spread => "spread".to_string(),
            Shape::Clustered { clusters } => format!("clustered-{clusters}"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Spec {
    pub rows: usize,
    pub dimension: usize,
    pub k: usize,
    pub queries: usize,
    pub warmup: usize,
    pub metric: Metric,
    pub shape: Shape,
    pub data_seed: u64,
    pub query_seed: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct BuildSpec {
    pub m: u32,
    pub max_level: u32,
    pub graph_seed: u64,
    pub ef_construction: u32,
}

pub fn metric_name(metric: Metric) -> &'static str {
    match metric {
        Metric::Dot => "dot",
        Metric::Cosine => "cosine",
        Metric::SquaredEuclidean => "squared_euclidean",
    }
}

pub fn validate_spec(spec: &Spec) -> Result<(), String> {
    if spec.rows == 0 || spec.dimension == 0 || spec.k == 0 || spec.queries == 0 {
        return Err("rows, dimension, k, and measured queries must be greater than zero".into());
    }
    if spec.rows.checked_mul(spec.dimension).is_none() {
        return Err("row and dimension product does not fit in usize".into());
    }
    let query_rows = spec
        .warmup
        .checked_add(spec.queries)
        .ok_or("warmup plus queries overflow")?;
    if query_rows.checked_mul(spec.dimension).is_none() {
        return Err("query matrix does not fit in usize".into());
    }
    if let Shape::Clustered { clusters } = spec.shape
        && (clusters == 0 || clusters > spec.rows)
    {
        return Err("cluster count must be from 1 through the row count".into());
    }
    Ok(())
}

pub fn validate_build(spec: &BuildSpec) -> Result<(), String> {
    BuildParams::new(
        spec.m,
        spec.max_level,
        spec.graph_seed,
        spec.ef_construction,
    )
    .map(|_| ())
    .map_err(|error| format!("build parameters: {error:?}"))
}

pub fn validate_ef(rows: usize, k: usize, ef_search: u32) -> Result<(), String> {
    let effective = k.min(rows);
    let effective = u32::try_from(effective).map_err(|_| "effective k does not fit in u32")?;
    if ef_search == 0 || ef_search > vectorforge::hnsw::MAX_EF_SEARCH || ef_search < effective {
        return Err(format!(
            "efSearch {ef_search} is outside 1..={} and at least {effective}",
            vectorforge::hnsw::MAX_EF_SEARCH
        ));
    }
    Ok(())
}

pub fn fill_spread(
    rng: &mut SplitMix64,
    rows: usize,
    dimension: usize,
    cosine_safe: bool,
) -> Vec<f32> {
    let mut values = Vec::with_capacity(rows * dimension);
    for _ in 0..rows {
        let start = values.len();
        for _ in 0..dimension {
            values.push(rng.next_unit());
        }
        if cosine_safe {
            repair_zero_norm(&mut values[start..]);
        }
    }
    values
}

pub fn fill_clustered(
    rng: &mut SplitMix64,
    rows: usize,
    dimension: usize,
    clusters: usize,
    cosine_safe: bool,
) -> Vec<f32> {
    let centers = fill_spread(rng, clusters, dimension, false);
    let mut values = Vec::with_capacity(rows * dimension);
    for _ in 0..rows {
        let cluster = (rng.next_u64() as usize) % clusters;
        let center = &centers[cluster * dimension..(cluster + 1) * dimension];
        let start = values.len();
        for &component in center {
            values.push(component + rng.next_unit() * CLUSTER_NOISE);
        }
        if cosine_safe {
            repair_zero_norm(&mut values[start..]);
        }
    }
    values
}

/// Visit stamp, cost stamp, public score, and navigation cost: 24 bytes per row.
/// This omits the four vector headers and both candidate heaps.
pub fn scratch_element_bytes(rows: usize) -> Option<u64> {
    (rows as u64).checked_mul(24)
}

#[cfg(test)]
mod phase5_memory_tests {
    use super::*;
    use vectorforge::hnsw::{BuildParams, SearchWorkspace};

    #[test]
    fn workspace_capacity_is_reported_separately_from_graph_and_payload() {
        let mut collection = Collection::new(2, Metric::Cosine).expect("collection");
        collection.insert(1, &[1.0, 0.0]).expect("insert");
        let index = HnswIndex::build(&collection, BuildParams::new(2, 1, 7, 2).expect("params"))
            .expect("build");
        let graph = index.footprint();
        assert_eq!(graph.cosine_norm_capacity, 1);
        let workspace = SearchWorkspace::reserve(index.len()).expect("workspace");
        assert!(workspace.allocated_heap_bytes() >= 24);
    }
}

pub struct Corpus {
    spec: Spec,
    collection: Collection,
    matrix: Vec<f32>,
    queries: Vec<f32>,
    index_of: HashMap<u64, usize>,
    prepare_ns: u128,
}

impl Corpus {
    pub fn prepare(spec: &Spec) -> Result<Self, String> {
        validate_spec(spec)?;
        let cosine_safe = spec.metric == Metric::Cosine;
        let mut data_rng = SplitMix64::new(spec.data_seed);
        let matrix = match spec.shape {
            Shape::Spread => fill_spread(&mut data_rng, spec.rows, spec.dimension, cosine_safe),
            Shape::Clustered { clusters } => fill_clustered(
                &mut data_rng,
                spec.rows,
                spec.dimension,
                clusters,
                cosine_safe,
            ),
        };
        let mut query_rng = SplitMix64::new(spec.query_seed);
        let query_rows = spec.warmup + spec.queries;
        let queries = fill_spread(&mut query_rng, query_rows, spec.dimension, cosine_safe);
        let ids: Vec<u64> = (0..spec.rows as u64).collect();
        let started = Instant::now();
        let mut collection = Collection::new(spec.dimension, spec.metric).map_err(show_error)?;
        for (id, row) in ids.iter().copied().zip(matrix.chunks(spec.dimension)) {
            collection.insert(id, row).map_err(show_error)?;
        }
        let prepare_ns = started.elapsed().as_nanos();
        std::hint::black_box(collection.len());
        Self::from_parts(spec.clone(), collection, matrix, ids, queries, prepare_ns)
    }

    pub fn from_parts(
        spec: Spec,
        collection: Collection,
        matrix: Vec<f32>,
        ids: Vec<u64>,
        queries: Vec<f32>,
        prepare_ns: u128,
    ) -> Result<Self, String> {
        validate_spec(&spec)?;
        if ids.len() != spec.rows || matrix.len() != spec.rows * spec.dimension {
            return Err("matrix does not match the row and dimension counts".into());
        }
        if queries.len() != (spec.warmup + spec.queries) * spec.dimension {
            return Err("query matrix does not match the query count".into());
        }
        if collection.len() != spec.rows {
            return Err("collection length does not match the spec".into());
        }
        let mut index_of = HashMap::new();
        for (row, id) in ids.iter().copied().enumerate() {
            if index_of.insert(id, row).is_some() {
                return Err(format!("duplicate generated id {id}"));
            }
        }
        Ok(Self {
            spec,
            collection,
            matrix,
            queries,
            index_of,
            prepare_ns,
        })
    }

    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    pub fn time_exact(&self, trials: usize) -> Result<ExactRun, String> {
        if trials == 0 {
            return Err("exact trials must be greater than zero".into());
        }
        for query in self.warmup_queries() {
            let hits = self
                .collection
                .search(query, self.spec.k)
                .map_err(show_error)?;
            std::hint::black_box(hits.len());
        }
        let mut trial_latencies = Vec::with_capacity(trials);
        let mut saved = Vec::new();
        for trial in 0..trials {
            let mut latencies = Vec::with_capacity(self.spec.queries);
            for query in self.measured_queries() {
                let started = Instant::now();
                let hits = self
                    .collection
                    .search(query, self.spec.k)
                    .map_err(show_error)?;
                let elapsed = started.elapsed().as_nanos();
                std::hint::black_box(hits.first().map(|hit| (hit.id, hit.score)));
                if trial == 0 {
                    saved.push((query, hits));
                }
                latencies.push(elapsed);
            }
            trial_latencies.push(latencies);
        }
        let mut hits = Vec::with_capacity(saved.len());
        let mut tie_queries = 0usize;
        for (query, found) in &saved {
            let expected = self.spec.k.min(self.spec.rows);
            if found.len() != expected {
                return Err(format!(
                    "exact search returned {} hits, expected {expected}",
                    found.len()
                ));
            }
            self.verify(query, found, true)?;
            if has_adjacent_tie(found) {
                tie_queries += 1;
            }
            hits.push(found.clone());
        }
        Ok(ExactRun {
            trials: trial_latencies,
            hits,
            tie_queries,
        })
    }

    pub fn time_hnsw(
        &self,
        build: &BuildSpec,
        efs: &[u32],
        trials: usize,
        exact: &[Vec<Hit>],
        mut report: impl FnMut(Progress<'_>),
    ) -> Result<GraphFacts, String> {
        validate_build(build)?;
        if trials == 0 || efs.is_empty() {
            return Err("hnsw timing needs at least one trial and one efSearch".into());
        }
        if exact.len() != self.spec.queries {
            return Err("exact hit list does not match the measured query count".into());
        }
        for ef in efs {
            validate_ef(self.spec.rows, self.spec.k, *ef)?;
        }
        report(Progress::BeforeBuild);
        let started = Instant::now();
        let params = BuildParams::new(
            build.m,
            build.max_level,
            build.graph_seed,
            build.ef_construction,
        )
        .map_err(|error| format!("{error:?}"))?;
        let index =
            HnswIndex::build(&self.collection, params).map_err(|error| format!("{error:?}"))?;
        let build_ns = started.elapsed().as_nanos();
        std::hint::black_box(index.len());
        let facts = GraphFacts {
            prepare_ns: self.prepare_ns,
            build_ns,
            stats: index.stats(),
            layers: layer_report(&index)?,
            footprint: index.footprint(),
            storage: self.collection.storage(),
        };
        report(Progress::Built(&facts));
        let mut warmed = false;
        for ef in efs {
            let mut recall_at_1 = 0.0f64;
            let mut recall_at_k = 0.0f64;
            let mut worst_recall = 1.0f64;
            let mut perfect_queries = 0usize;
            let mut short_queries = 0usize;
            for (query_index, query) in self.measured_queries().enumerate() {
                let hits = index.search(query, self.spec.k, *ef).map_err(show_error)?;
                self.verify(query, &hits, false)?;
                let at_k = id_recall(&exact[query_index], &hits)?;
                let at_1 = first_id_match(&exact[query_index], &hits)?;
                recall_at_k += at_k;
                recall_at_1 += at_1;
                worst_recall = worst_recall.min(at_k);
                if at_k == 1.0 {
                    perfect_queries += 1;
                }
                if hits.len() < self.spec.k.min(self.spec.rows) {
                    short_queries += 1;
                }
            }
            let queries = self.spec.queries as f64;
            for query in self.warmup_queries() {
                let hits = index.search(query, self.spec.k, *ef).map_err(show_error)?;
                std::hint::black_box(hits.len());
            }
            if !warmed {
                report(Progress::AfterWarmup);
                warmed = true;
            }
            let mut trial_latencies = Vec::with_capacity(trials);
            for _trial in 0..trials {
                let mut latencies = Vec::with_capacity(self.spec.queries);
                for query in self.measured_queries() {
                    let started = Instant::now();
                    let hits = index.search(query, self.spec.k, *ef).map_err(show_error)?;
                    let elapsed = started.elapsed().as_nanos();
                    std::hint::black_box(hits.first().map(|hit| (hit.id, hit.score)));
                    latencies.push(elapsed);
                }
                trial_latencies.push(latencies);
            }
            let timed = TimedEf {
                ef_search: *ef,
                trials: trial_latencies,
                recall_at_1: recall_at_1 / queries,
                recall_at_k: recall_at_k / queries,
                worst_recall,
                perfect_queries,
                short_queries,
                queries: self.spec.queries,
            };
            report(Progress::Timed(&facts, &timed));
            let mut scores = 0.0f64;
            let mut expansions = 0.0f64;
            let mut visited = 0.0f64;
            let mut upper = 0.0f64;
            let mut base = 0.0f64;
            let mut returned = 0.0f64;
            let mut counted = 0usize;
            for query in self.measured_queries() {
                let (_hits, stats) = index
                    .search_with_stats(query, self.spec.k, *ef)
                    .map_err(show_error)?;
                scores += stats.score_evaluations as f64;
                expansions += stats.expansions as f64;
                visited += stats.visited_nodes as f64;
                upper += stats.upper_visits as f64;
                base += stats.base_visits as f64;
                returned += stats.returned as f64;
                counted += 1;
            }
            let denom = counted as f64;
            report(Progress::Counted(CountedEf {
                ef_search: *ef,
                queries: counted,
                mean_scores: scores / denom,
                mean_expansions: expansions / denom,
                mean_visited: visited / denom,
                mean_upper: upper / denom,
                mean_base: base / denom,
                mean_returned: returned / denom,
            }));
        }
        Ok(facts)
    }

    fn verify(&self, query: &[f32], hits: &[Hit], exact: bool) -> Result<(), String> {
        let limit = self.spec.k.min(self.spec.rows);
        if hits.len() > limit || (exact && hits.len() != limit) {
            return Err(format!("unexpected hit count {}", hits.len()));
        }
        let mut seen = HashSet::new();
        for hit in hits {
            if !seen.insert(hit.id) {
                return Err(format!("duplicate hit id {}", hit.id));
            }
            let Some(row) = self.index_of.get(&hit.id).copied() else {
                return Err(format!("hit id {} is not in this collection", hit.id));
            };
            let start = row * self.spec.dimension;
            let stored = &self.matrix[start..start + self.spec.dimension];
            let score = engine_score(self.spec.metric, query, stored)?;
            if hit.score != score {
                return Err(format!(
                    "id {} score {} does not match the scoring engine {score}",
                    hit.id, hit.score
                ));
            }
        }
        if !metric_order(self.spec.metric, hits) {
            return Err("hits are not in metric order".into());
        }
        Ok(())
    }

    fn warmup_queries(&self) -> impl Iterator<Item = &[f32]> {
        self.queries
            .chunks(self.spec.dimension)
            .take(self.spec.warmup)
    }

    pub fn matrix(&self) -> &[f32] {
        &self.matrix
    }

    pub fn measured_matrix(&self) -> &[f32] {
        let start = self.spec.warmup * self.spec.dimension;
        &self.queries[start..]
    }

    fn measured_queries(&self) -> impl Iterator<Item = &[f32]> {
        self.queries
            .chunks(self.spec.dimension)
            .skip(self.spec.warmup)
    }
}

#[derive(Debug)]
pub struct ExactRun {
    pub trials: Vec<Vec<u128>>,
    pub hits: Vec<Vec<Hit>>,
    pub tie_queries: usize,
}

#[derive(Debug)]
pub struct GraphFacts {
    pub prepare_ns: u128,
    pub build_ns: u128,
    pub stats: BuildStats,
    pub layers: LayerReport,
    pub footprint: GraphFootprint,
    pub storage: CollectionStorage,
}

#[derive(Debug)]
pub struct LayerReport {
    pub populations: Vec<usize>,
    pub edges: Vec<usize>,
    pub max_degree: usize,
    pub mean_degree_layer0: f64,
    pub reachable: usize,
    pub unreachable: usize,
    /// Nodes reached by following links on every layer, not only layer 0.
    /// This is a structural walk from the entry, not the hits of one query.
    pub any_layer_reachable: usize,
}

#[derive(Debug)]
pub struct TimedEf {
    pub ef_search: u32,
    pub trials: Vec<Vec<u128>>,
    pub recall_at_1: f64,
    pub recall_at_k: f64,
    pub worst_recall: f64,
    pub perfect_queries: usize,
    pub short_queries: usize,
    pub queries: usize,
}

#[derive(Debug)]
pub struct CountedEf {
    pub ef_search: u32,
    pub queries: usize,
    pub mean_scores: f64,
    pub mean_expansions: f64,
    pub mean_visited: f64,
    pub mean_upper: f64,
    pub mean_base: f64,
    pub mean_returned: f64,
}

pub enum Progress<'a> {
    BeforeBuild,
    Built(&'a GraphFacts),
    AfterWarmup,
    Timed(&'a GraphFacts, &'a TimedEf),
    Counted(CountedEf),
}

pub fn layer_report(index: &HnswIndex<'_>) -> Result<LayerReport, String> {
    let highest = index.highest_layer().unwrap_or(0);
    let nodes = index.len();
    let mut populations = Vec::new();
    let mut edges = Vec::new();
    let mut max_degree = 0usize;
    for layer in 0..=highest {
        populations.push(index.layer_population(layer));
        let mut count = 0usize;
        for node in 0..nodes as u32 {
            if index.level(node).map_err(|error| format!("{error:?}"))? < layer {
                continue;
            }
            let degree = index
                .neighbours(node, layer)
                .map_err(|error| format!("{error:?}"))?
                .len();
            count += degree;
            if layer == 0 {
                max_degree = max_degree.max(degree);
            }
        }
        edges.push(count);
    }
    let unreachable = index
        .unreachable_nodes()
        .map_err(|error| format!("{error:?}"))?
        .len();
    let any_layer_reachable = any_layer_reachable(index)?;
    let layer0 = edges.first().copied().unwrap_or(0);
    let mean = if nodes == 0 {
        0.0
    } else {
        layer0 as f64 / nodes as f64
    };
    Ok(LayerReport {
        populations,
        edges,
        max_degree,
        mean_degree_layer0: mean,
        reachable: nodes - unreachable,
        unreachable,
        any_layer_reachable,
    })
}

/// Nodes a directed walk from the entry can enter by taking a link on any layer.
///
/// Layer 0 alone can miss a node that search would enter from a higher layer and
/// then leave again. The walk is not a query and does not score vectors.
fn any_layer_reachable(index: &HnswIndex<'_>) -> Result<usize, String> {
    let Some(entry) = index.entry() else {
        return Ok(0);
    };
    let count = index.len();
    let mut seen = Vec::new();
    seen.try_reserve(count)
        .map_err(|_| "reachability walk could not reserve")?;
    seen.resize(count, false);
    let mut stack = Vec::new();
    stack
        .try_reserve(count)
        .map_err(|_| "reachability walk could not reserve")?;
    let slot = seen
        .get_mut(entry as usize)
        .ok_or("entry is outside the graph")?;
    *slot = true;
    stack.push(entry);
    while let Some(node) = stack.pop() {
        let level = index.level(node).map_err(|error| format!("{error:?}"))?;
        for layer in 0..=level {
            let neighbors = index
                .neighbours(node, layer)
                .map_err(|error| format!("{error:?}"))?;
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
    }
    let reached = seen.iter().filter(|seen| **seen).count();
    if reached
        < count
            - index
                .unreachable_nodes()
                .map_err(|error| format!("{error:?}"))?
                .len()
    {
        return Err("an any-layer walk missed a layer-0 node".into());
    }
    Ok(reached)
}

/// `VmRSS` and `VmHWM` from `/proc/self/status`, in bytes. Both fields are kB.
pub fn parse_proc_status(text: &str) -> Result<(u64, u64), String> {
    let mut current = None;
    let mut peak = None;
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let field = match key.trim() {
            "VmRSS" => &mut current,
            "VmHWM" => &mut peak,
            _ => continue,
        };
        let kb = rest
            .split_whitespace()
            .next()
            .ok_or_else(|| format!("{key} has no value"))?
            .parse::<u64>()
            .map_err(|_| format!("{key} is not an integer"))?;
        *field = Some(kb.checked_mul(1024).ok_or("resident memory overflow")?);
    }
    Ok((
        current.ok_or("VmRSS is missing")?,
        peak.ok_or("VmHWM is missing")?,
    ))
}

pub fn id_recall(exact: &[Hit], approx: &[Hit]) -> Result<f64, String> {
    if exact.is_empty() {
        return Err("exact result is empty".into());
    }
    let mut exact_ids = HashSet::new();
    for hit in exact {
        if !exact_ids.insert(hit.id) {
            return Err(format!("duplicate exact id {}", hit.id));
        }
    }
    let mut seen = HashSet::new();
    let mut matched = 0usize;
    for hit in approx {
        if !seen.insert(hit.id) {
            return Err(format!("duplicate approximate id {}", hit.id));
        }
        if exact_ids.contains(&hit.id) {
            matched += 1;
        }
    }
    Ok(matched as f64 / exact.len() as f64)
}

pub fn first_id_match(exact: &[Hit], approx: &[Hit]) -> Result<f64, String> {
    let exact_id = exact.first().ok_or("exact result is empty")?.id;
    Ok(match approx.first() {
        Some(hit) if hit.id == exact_id => 1.0,
        _ => 0.0,
    })
}

pub fn metric_order(metric: Metric, hits: &[Hit]) -> bool {
    hits.windows(2).all(|pair| {
        let (left, right) = (&pair[0], &pair[1]);
        if left.score == right.score {
            left.id < right.id
        } else if metric == Metric::SquaredEuclidean {
            left.score < right.score
        } else {
            left.score > right.score
        }
    })
}

fn has_adjacent_tie(hits: &[Hit]) -> bool {
    hits.windows(2).any(|pair| pair[0].score == pair[1].score)
}

fn engine_score(metric: Metric, query: &[f32], stored: &[f32]) -> Result<f64, String> {
    match metric {
        Metric::Dot => dot(query, stored),
        Metric::Cosine => cosine(query, stored),
        Metric::SquaredEuclidean => squared_euclidean(query, stored),
    }
    .map_err(show_error)
}

pub struct Latency {
    pub min_ns: u128,
    pub max_ns: u128,
    pub mean_ns: u128,
    pub p50_ns: u128,
    pub p95_ns: u128,
    pub total_ns: u128,
    pub queries_per_second: f64,
}

pub fn summarize(samples: &[u128]) -> Result<Latency, String> {
    if samples.is_empty() {
        return Err("latency summary needs at least one sample".into());
    }
    let total_ns = samples.iter().copied().sum::<u128>();
    Ok(Latency {
        min_ns: samples.iter().copied().min().expect("non-empty"),
        max_ns: samples.iter().copied().max().expect("non-empty"),
        mean_ns: total_ns / samples.len() as u128,
        p50_ns: percentile(samples, 50)?,
        p95_ns: percentile(samples, 95)?,
        total_ns,
        queries_per_second: per_second(samples.len(), total_ns),
    })
}

pub fn per_second(count: usize, ns: u128) -> f64 {
    if ns == 0 {
        0.0
    } else {
        count as f64 / (ns as f64 / 1_000_000_000.0)
    }
}

pub fn join_counts(values: &[usize]) -> String {
    values
        .iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(":")
}

/// Finished newline-terminated records. A trailing partial line is omitted.
#[cfg(test)]
pub fn complete_lines(text: &str) -> Vec<&str> {
    text.split_inclusive('\n')
        .filter(|line| line.ends_with('\n'))
        .map(|line| line.trim_end_matches(['\n', '\r']))
        .filter(|line| !line.is_empty())
        .collect()
}

pub fn append_record(path: &Path, header: &str, record: &str) -> Result<(), String> {
    if record.contains('\n') || header.contains('\n') {
        return Err("a csv record must be one line".into());
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| error.to_string())?;
    if file.metadata().map_err(|error| error.to_string())?.len() == 0 {
        writeln!(file, "{header}").map_err(|error| error.to_string())?;
    }
    writeln!(file, "{record}").map_err(|error| error.to_string())?;
    file.flush().map_err(|error| error.to_string())
}

pub fn show_error(error: impl std::fmt::Debug) -> String {
    format!("{error:?}")
}

pub fn percent_scored(mean_scores: f64, rows: usize) -> f64 {
    if rows == 0 {
        0.0
    } else {
        mean_scores / rows as f64 * 100.0
    }
}
