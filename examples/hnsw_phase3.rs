//! Phase 3 measurements. Does not overwrite the phase 2 reference files.
//!
//! `score` runs the scoring microbenchmark and one 1,000 by 768 build.
//! `graph` diagnoses the 10,000 by 768 clustered graph, including prefixes.

#[allow(dead_code)]
#[path = "../benchmarks/hnsw.rs"]
mod harness;

use std::hint::black_box;
use std::time::Instant;

use harness::{
    DATA_SEED, GRAPH_SEED, QUERY_SEED, SplitMix64, fill_clustered, fill_spread, percentile,
};
use vectorforge::hnsw::{BuildParams, HnswIndex, SearchWorkspace, SelectionPolicy};
use vectorforge::{Collection, Metric, cosine, dot, squared_euclidean};

fn main() {
    let mode = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "score".to_string());
    print_machine();
    match mode.as_str() {
        "score" => {
            scoring_microbench();
            allocation_microbench();
            build_spread_1000();
        }
        "dot" => dot_only(),
        "repeat" => {
            for pass in 1..=3 {
                println!("pass={pass}");
                build_spread_1000();
            }
        }
        "graph" => diagnose_cluster(),
        "bridge" => bridge_cluster(),
        "phase5" => phase5(),
        "cache" => measure_cache(),
        other => panic!("unknown mode {other}"),
    }
}

fn print_machine() {
    println!("debug_assertions={}", cfg!(debug_assertions));
    println!("target_feature_sse2={}", cfg!(target_feature = "sse2"));
    println!("target_feature_sse4_1={}", cfg!(target_feature = "sse4.1"));
    println!("target_feature_avx={}", cfg!(target_feature = "avx"));
    println!("target_feature_avx2={}", cfg!(target_feature = "avx2"));
    println!("target_feature_fma={}", cfg!(target_feature = "fma"));
    println!(
        "cargo_cfg_target_feature={}",
        option_env!("CARGO_CFG_TARGET_FEATURE").unwrap_or("")
    );
}

fn scoring_microbench() {
    println!("section,metric,dimension,kind,ns_per_call,calls");
    for dimension in [32usize, 128, 384, 768] {
        let rows = 256usize;
        let mut rng = SplitMix64::new(DATA_SEED);
        let matrix = fill_spread(&mut rng, rows, dimension, true);
        let calls = if dimension >= 384 { 200_000 } else { 800_000 };
        for metric in ["dot", "cosine", "squared"] {
            let public_ns = time_calls(calls, || {
                let mut acc = 0.0f64;
                for i in 0..calls {
                    let left = row(&matrix, dimension, i % rows);
                    let right = row(&matrix, dimension, (i * 17) % rows);
                    let score = match metric {
                        "dot" => dot(left, right),
                        "cosine" => cosine(left, right),
                        _ => squared_euclidean(left, right),
                    }
                    .expect("valid");
                    acc += score;
                }
                black_box(acc);
            });
            let raw_ns = time_calls(calls, || {
                let mut acc = 0.0f64;
                for i in 0..calls {
                    let left = row(&matrix, dimension, i % rows);
                    let right = row(&matrix, dimension, (i * 17) % rows);
                    acc += match metric {
                        "dot" => dot_finite(left, right),
                        "cosine" => cosine_finite(left, right),
                        _ => squared_finite(left, right),
                    };
                }
                black_box(acc);
            });
            let finite_ns = time_calls(calls, || {
                let mut acc = 0u32;
                for i in 0..calls {
                    let left = row(&matrix, dimension, i % rows);
                    let right = row(&matrix, dimension, (i * 17) % rows);
                    acc += u32::from(left.iter().chain(right.iter()).all(|v| v.is_finite()));
                }
                black_box(acc);
            });
            println!(
                "score,{metric},{dimension},public,{:.1},{calls}",
                public_ns as f64 / calls as f64
            );
            println!(
                "score,{metric},{dimension},prevalidated,{:.1},{calls}",
                raw_ns as f64 / calls as f64
            );
            println!(
                "score,{metric},{dimension},finite_scan,{:.1},{calls}",
                finite_ns as f64 / calls as f64
            );
        }
    }
}

fn dot_only() {
    let dimension = 768usize;
    let rows = 256usize;
    let calls = 100_000usize;
    let mut rng = SplitMix64::new(DATA_SEED);
    let matrix = fill_spread(&mut rng, rows, dimension, false);
    let public_ns = time_calls(calls, || {
        let mut acc = 0.0f64;
        for i in 0..calls {
            let left = row(&matrix, dimension, i % rows);
            let right = row(&matrix, dimension, (i * 17) % rows);
            acc += dot(left, right).expect("valid");
        }
        black_box(acc);
    });
    let raw_ns = time_calls(calls, || {
        let mut acc = 0.0f64;
        for i in 0..calls {
            let left = row(&matrix, dimension, i % rows);
            let right = row(&matrix, dimension, (i * 17) % rows);
            acc += dot_finite(left, right);
        }
        black_box(acc);
    });
    println!(
        "dot768,public,{:.1},prevalidated,{:.1},calls,{calls}",
        public_ns as f64 / calls as f64,
        raw_ns as f64 / calls as f64
    );
}

fn allocation_microbench() {
    let calls = 200_000usize;
    let fresh = time_calls(calls, || {
        for _ in 0..calls {
            let mut list = Vec::with_capacity(32);
            list.extend_from_slice(&[1u32; 32]);
            black_box(list);
        }
    });
    let mut reused = Vec::<u32>::with_capacity(32);
    let reuse = time_calls(calls, || {
        for _ in 0..calls {
            reused.clear();
            reused.extend_from_slice(&[1u32; 32]);
            black_box(reused.len());
        }
    });
    println!(
        "alloc,neighbours,32,fresh_vec,{:.1},{calls}",
        fresh as f64 / calls as f64
    );
    println!(
        "alloc,neighbours,32,reused_vec,{:.1},{calls}",
        reuse as f64 / calls as f64
    );
}

fn build_spread_1000() {
    let rows = 1000usize;
    let dimension = 768usize;
    let queries_n = 20usize;
    let mut rng = SplitMix64::new(DATA_SEED);
    let matrix = fill_spread(&mut rng, rows, dimension, false);
    let mut rng = SplitMix64::new(QUERY_SEED);
    let queries = fill_spread(&mut rng, queries_n, dimension, false);
    let mut collection = Collection::new(dimension, Metric::Dot).expect("dimension");
    for (row, values) in matrix.chunks(dimension).enumerate() {
        collection.insert(row as u64, values).expect("insert");
    }
    let mut mismatches = 0usize;
    for query in queries.chunks(dimension).take(4) {
        let exact = collection.search(query, 10).expect("exact");
        let oracle = independent_topk(&matrix, dimension, query, 10);
        if exact.len() != oracle.len()
            || exact.iter().zip(&oracle).any(|(hit, id)| {
                hit.id != *id || hit.score != oracle_score(&matrix, dimension, query, *id)
            })
        {
            mismatches += 1;
        }
    }
    println!("oracle_mismatches={mismatches}");
    let params = BuildParams::new(16, 16, GRAPH_SEED, 128).expect("params");
    let started = Instant::now();
    let index = HnswIndex::build(&collection, params).expect("build");
    let build_ns = started.elapsed().as_nanos();
    let layer0 = index.len() - index.unreachable_nodes().expect("walk").len();
    let mut samples = Vec::new();
    let mut strict = 0usize;
    let mut tie = 0usize;
    let mut total = 0usize;
    for _ in 0..5 {
        let _ = index
            .search(queries.chunks(dimension).next().expect("query"), 10, 128)
            .expect("warmup");
    }
    for pass in 0..3 {
        for (query_index, query) in queries.chunks(dimension).enumerate() {
            let started = Instant::now();
            let hits = index.search(query, 10, 128).expect("search");
            samples.push(started.elapsed().as_nanos());
            if pass != 0 {
                continue;
            }
            let exact = collection.search(query, 10).expect("exact");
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
            let _ = query_index;
        }
    }
    let stats = index.stats();
    println!(
        "build,spread1000x768,build_ns={build_ns},median_ns={},p95_ns={},strict={strict}/{total},tie={tie}/{total},layer0={layer0},scores={},pair_scores={},expansions={},prunes={},heap={}",
        percentile(&samples, 50).expect("median"),
        percentile(&samples, 95).expect("p95"),
        stats.score_evaluations,
        stats.pair_scores,
        stats.expansions,
        stats.prunes,
        index.footprint().allocated_heap_bytes()
    );
}

fn bridge_cluster() {
    let rows = 10_000usize;
    let dimension = 768usize;
    let (matrix, _labels) = clustered_with_labels(DATA_SEED, rows, dimension, 32);
    let mut rng = SplitMix64::new(QUERY_SEED);
    let queries = fill_spread(&mut rng, 10, dimension, false);
    let mut collection = Collection::new(dimension, Metric::Dot).expect("dimension");
    for (row, values) in matrix.chunks(dimension).enumerate() {
        collection.insert(row as u64, values).expect("insert");
    }
    let params = BuildParams::new(16, 16, GRAPH_SEED, 128).expect("params");
    let started = Instant::now();
    let mut index = HnswIndex::build(&collection, params).expect("build");
    let build_ms = started.elapsed().as_millis();
    let before = index.len() - index.unreachable_nodes().expect("walk").len();
    let (strict_before, total) = recall_sample(&collection, &index, &queries, dimension);
    let started = Instant::now();
    let repair = index
        .experimental_restore_unreachable_in_edges()
        .expect("restore");
    let repair_ms = started.elapsed().as_millis();
    let after = index.len() - index.unreachable_nodes().expect("walk").len();
    let (strict_after, _) = recall_sample(&collection, &index, &queries, dimension);
    let mut samples = Vec::new();
    for query in queries.chunks(dimension) {
        let started = Instant::now();
        let _ = index.search(query, 10, 128).expect("search");
        samples.push(started.elapsed().as_nanos());
    }
    println!(
        "bridge,build_ms={build_ms},repair_ms={repair_ms},layer0_before={before},layer0_after={after},added={},displaced={},skipped={},strict_before={strict_before}/{total},strict_after={strict_after}/{total},median_ns={}",
        repair.added,
        repair.displaced,
        repair.skipped,
        percentile(&samples, 50).expect("median")
    );
}

fn recall_sample(
    collection: &Collection,
    index: &HnswIndex<'_>,
    queries: &[f32],
    dimension: usize,
) -> (usize, usize) {
    let mut matched = 0usize;
    let mut total = 0usize;
    for query in queries.chunks(dimension) {
        let exact = collection.search(query, 10).expect("exact");
        let hits = index.search(query, 10, 128).expect("hnsw");
        total += exact.len();
        for hit in &exact {
            if hits.iter().any(|found| found.id == hit.id) {
                matched += 1;
            }
        }
    }
    (matched, total)
}

fn diagnose_cluster() {
    let rows = 10_000usize;
    let dimension = 768usize;
    let clusters = 32usize;
    let (matrix, labels) = clustered_with_labels(DATA_SEED, rows, dimension, clusters);
    let mut check = SplitMix64::new(DATA_SEED);
    let official = fill_clustered(&mut check, rows, dimension, clusters, false);
    assert_eq!(matrix, official, "label replay drifted from fill_clustered");
    for prefix in [1_000usize, 2_500, 5_000, 10_000] {
        let report = component_report(&matrix, &labels, dimension, prefix);
        println!("{report}");
    }
}

fn clustered_with_labels(
    seed: u64,
    rows: usize,
    dimension: usize,
    clusters: usize,
) -> (Vec<f32>, Vec<usize>) {
    let mut rng = SplitMix64::new(seed);
    let centers = fill_spread(&mut rng, clusters, dimension, false);
    let mut values = Vec::with_capacity(rows * dimension);
    let mut labels = Vec::with_capacity(rows);
    for _ in 0..rows {
        let cluster = (rng.next_u64() as usize) % clusters;
        labels.push(cluster);
        let center = &centers[cluster * dimension..(cluster + 1) * dimension];
        for &component in center {
            values.push(component + rng.next_unit() * harness::CLUSTER_NOISE);
        }
    }
    (values, labels)
}

fn component_report(matrix: &[f32], labels: &[usize], dimension: usize, rows: usize) -> String {
    let mut collection = Collection::new(dimension, Metric::Dot).expect("dimension");
    for (row, values) in matrix[..rows * dimension].chunks(dimension).enumerate() {
        collection.insert(row as u64, values).expect("insert");
    }
    let params = BuildParams::new(16, 16, GRAPH_SEED, 128).expect("params");
    let started = Instant::now();
    let index = HnswIndex::build(&collection, params).expect("build");
    let build_ms = started.elapsed().as_millis();
    let count = index.len();
    let mut out = vec![Vec::new(); count];
    let mut undirected = vec![Vec::new(); count];
    let mut incoming = vec![0u32; count];
    for node in 0..count as u32 {
        for &neighbor in index.neighbours(node, 0).expect("links") {
            out[node as usize].push(neighbor);
            undirected[node as usize].push(neighbor);
            undirected[neighbor as usize].push(node);
            incoming[neighbor as usize] += 1;
        }
    }
    let unreachable = index.unreachable_nodes().expect("walk");
    let mut unreachable_mark = vec![false; count];
    for node in &unreachable {
        unreachable_mark[*node as usize] = true;
    }
    let zero_in = incoming.iter().filter(|degree| **degree == 0).count();
    let positive_unreachable = incoming
        .iter()
        .enumerate()
        .filter(|(node, degree)| **degree > 0 && unreachable_mark[*node])
        .count();
    let strong = component_sizes(&out, true);
    let weak = component_sizes(&undirected, false);
    let strong_unreachable = sizes_touching(&strong, &unreachable_mark);
    let weak_unreachable = sizes_touching(&weak, &unreachable_mark);
    let entry = index.entry().expect("entry");
    let entry_cluster = labels[entry as usize];
    let mut cluster_of_unreachable = [0usize; 32];
    for node in &unreachable {
        cluster_of_unreachable[labels[*node as usize]] += 1;
    }
    let populated = cluster_of_unreachable
        .iter()
        .filter(|count| **count > 0)
        .count();
    format!(
        "graph,rows={rows},build_ms={build_ms},layer0={},any={},zero_in={zero_in},positive_unreachable={positive_unreachable},weak={},strong={},largest_weak={},largest_strong={},unreachable_weak_components={},largest_unreachable_weak={},unreachable_strong_components={},largest_unreachable_strong={},entry={entry},entry_cluster={entry_cluster},clusters_with_unreachable={populated},scores={}",
        count - unreachable.len(),
        reachable_any(&index),
        weak.len(),
        strong.len(),
        weak.iter()
            .map(|component| component.len())
            .max()
            .unwrap_or(0),
        strong
            .iter()
            .map(|component| component.len())
            .max()
            .unwrap_or(0),
        weak_unreachable.len(),
        weak_unreachable.iter().max().copied().unwrap_or(0),
        strong_unreachable.len(),
        strong_unreachable.iter().max().copied().unwrap_or(0),
        index.stats().score_evaluations
    )
}

fn reachable_any(index: &HnswIndex<'_>) -> usize {
    let count = index.len();
    let mut seen = vec![false; count];
    let Some(entry) = index.entry() else {
        return 0;
    };
    let mut stack = vec![entry];
    seen[entry as usize] = true;
    while let Some(node) = stack.pop() {
        let level = index.level(node).expect("level");
        for layer in 0..=level {
            for &next in index.neighbours(node, layer).expect("links") {
                if !seen[next as usize] {
                    seen[next as usize] = true;
                    stack.push(next);
                }
            }
        }
    }
    seen.iter().filter(|seen| **seen).count()
}

fn component_sizes(links: &[Vec<u32>], directed: bool) -> Vec<Vec<u32>> {
    if !directed {
        let mut seen = vec![false; links.len()];
        let mut components = Vec::new();
        for start in 0..links.len() {
            if seen[start] {
                continue;
            }
            let mut component = Vec::new();
            let mut stack = vec![start as u32];
            seen[start] = true;
            while let Some(node) = stack.pop() {
                component.push(node);
                for &next in &links[node as usize] {
                    if !seen[next as usize] {
                        seen[next as usize] = true;
                        stack.push(next);
                    }
                }
            }
            components.push(component);
        }
        return components;
    }
    let count = links.len();
    let mut reverse = vec![Vec::new(); count];
    for (node, nexts) in links.iter().enumerate() {
        for &next in nexts {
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
            for &next in &links[node as usize] {
                if !seen[next as usize] {
                    stack.push((next, false));
                }
            }
        }
    }
    seen.fill(false);
    let mut components = Vec::new();
    for start in order.into_iter().rev() {
        if seen[start as usize] {
            continue;
        }
        let mut component = Vec::new();
        let mut stack = vec![start];
        seen[start as usize] = true;
        while let Some(node) = stack.pop() {
            component.push(node);
            for &next in &reverse[node as usize] {
                if !seen[next as usize] {
                    seen[next as usize] = true;
                    stack.push(next);
                }
            }
        }
        components.push(component);
    }
    components
}

fn sizes_touching(components: &[Vec<u32>], mark: &[bool]) -> Vec<usize> {
    components
        .iter()
        .filter(|component| component.iter().any(|node| mark[*node as usize]))
        .map(|component| component.len())
        .collect()
}

fn independent_topk(matrix: &[f32], dimension: usize, query: &[f32], k: usize) -> Vec<u64> {
    let mut ranked = Vec::new();
    for (row, values) in matrix.chunks(dimension).enumerate() {
        ranked.push((row as u64, dot_finite(query, values)));
    }
    ranked.sort_by(|left, right| {
        right
            .1
            .partial_cmp(&left.1)
            .expect("finite")
            .then(left.0.cmp(&right.0))
    });
    ranked.truncate(k);
    ranked.into_iter().map(|(id, _)| id).collect()
}

fn oracle_score(matrix: &[f32], dimension: usize, query: &[f32], id: u64) -> f64 {
    dot_finite(query, row(matrix, dimension, id as usize))
}

fn row(matrix: &[f32], dimension: usize, index: usize) -> &[f32] {
    let start = index * dimension;
    &matrix[start..start + dimension]
}

fn time_calls(calls: usize, body: impl FnOnce()) -> u128 {
    let _ = calls;
    let started = Instant::now();
    body();
    started.elapsed().as_nanos()
}

fn dot_finite(left: &[f32], right: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for (&left_component, &right_component) in left.iter().zip(right.iter()) {
        sum += f64::from(left_component) * f64::from(right_component);
    }
    sum
}

fn squared_finite(left: &[f32], right: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for (&left_component, &right_component) in left.iter().zip(right.iter()) {
        let difference = f64::from(left_component) - f64::from(right_component);
        sum += difference * difference;
    }
    sum
}

fn cosine_finite(left: &[f32], right: &[f32]) -> f64 {
    let product = dot_finite(left, right);
    let left_norm = norm(left);
    let right_norm = norm(right);
    product / (left_norm * right_norm)
}

fn norm(vector: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for &component in vector {
        let widened = f64::from(component);
        sum += widened * widened;
    }
    sum.sqrt()
}

fn phase5() {
    numeric_microbench();
    for shape in ["spread", "clustered"] {
        measure_policy(shape, SelectionPolicy::current(), "current");
        measure_policy(shape, SelectionPolicy::hnswlib_0_8_0(), "hnswlib");
    }
    measure_cache();
    measure_traces();
    measure_search_paths();
}

fn numeric_microbench() {
    let mut rng = SplitMix64::new(DATA_SEED);
    let matrix = fill_spread(&mut rng, 64, 768, false);
    let calls = 100_000usize;
    let f64_ns = time_calls(calls, || {
        let mut acc = 0.0f64;
        for index in 0..calls {
            let left = row(&matrix, 768, index % 64);
            let right = row(&matrix, 768, (index * 3) % 64);
            let mut sum = 0.0f64;
            for (&left_component, &right_component) in left.iter().zip(right) {
                sum += f64::from(left_component) * f64::from(right_component);
            }
            acc += sum;
        }
        black_box(acc);
    });
    let f32_ns = time_calls(calls, || {
        let mut acc = 0.0f32;
        for index in 0..calls {
            let left = row(&matrix, 768, index % 64);
            let right = row(&matrix, 768, (index * 3) % 64);
            let mut sum = 0.0f32;
            for (&left_component, &right_component) in left.iter().zip(right) {
                sum += left_component * right_component;
            }
            acc += sum;
        }
        black_box(acc);
    });
    println!("numeric,dim=768,f64_ns={f64_ns},f32_ns={f32_ns},calls={calls}");
}

fn measure_policy(shape: &str, policy: SelectionPolicy, name: &str) {
    let (collection, queries) = rows_1000(shape);
    let params = BuildParams::new(16, 16, GRAPH_SEED, 128).expect("params");
    let started = Instant::now();
    let index =
        HnswIndex::build_selecting(&collection, params, policy, false, false).expect("build");
    let build_ns = started.elapsed().as_nanos();
    let layer0 = index.len() - index.unreachable_nodes().expect("walk").len();
    let mut any = vec![false; index.len()];
    if let Some(entry) = index.entry() {
        let mut stack = vec![entry];
        any[entry as usize] = true;
        while let Some(node) = stack.pop() {
            let level = index.level(node).expect("level");
            for layer in 0..=level {
                for &next in index.neighbours(node, layer).expect("links") {
                    if !any[next as usize] {
                        any[next as usize] = true;
                        stack.push(next);
                    }
                }
            }
        }
    }
    let mut samples = Vec::new();
    let mut strict = 0usize;
    let mut total = 0usize;
    for query in queries.chunks(768).take(20) {
        let _ = index.search(query, 10, 128).expect("warmup");
    }
    for query in queries.chunks(768).take(20) {
        let started = Instant::now();
        let hits = index.search(query, 10, 128).expect("search");
        samples.push(started.elapsed().as_nanos());
        let exact = collection.search(query, 10).expect("exact");
        total += exact.len();
        for hit in &hits {
            if exact.iter().any(|row| row.id == hit.id) {
                strict += 1;
            }
        }
    }
    println!(
        "policy,{shape},{name},build_ns={build_ns},median_ns={},layer0={layer0},any={},strict={strict}/{total},scores={},expansions={},prunes={},heap={}",
        percentile(&samples, 50).expect("median"),
        any.iter().filter(|seen| **seen).count(),
        index.stats().score_evaluations,
        index.stats().expansions,
        index.stats().prunes,
        index.footprint().allocated_heap_bytes()
    );
}

fn measure_cache() {
    let (collection, queries) = rows_1000("spread");
    let params = BuildParams::new(16, 16, GRAPH_SEED, 128).expect("params");
    for trial in 1..=3 {
        for cache in [false, true] {
            let started = Instant::now();
            let index = HnswIndex::build_selecting(
                &collection,
                params,
                SelectionPolicy::current(),
                false,
                cache,
            )
            .expect("build");
            let build_ns = started.elapsed().as_nanos();
            let hits = index
                .search(queries.chunks(768).next().expect("query"), 10, 128)
                .expect("search");
            println!(
                "cache,trial={trial},enabled={cache},build_ns={build_ns},scores={},hits={},misses={},peak_entries={},peak_capacity={},first_ids={:?}",
                index.stats().score_evaluations,
                index.stats().cache_hits,
                index.stats().cache_misses,
                index.stats().cache_peak_entries,
                index.stats().cache_peak_capacity,
                hits.iter().map(|hit| hit.id).collect::<Vec<_>>()
            );
        }
    }
}

fn measure_traces() {
    for (rows, dimension, ef) in [(1_000u64, 128usize, 64u32), (1_000, 768, 128)] {
        let mut rng = SplitMix64::new(DATA_SEED);
        let matrix = fill_spread(&mut rng, rows as usize, dimension, false);
        let mut collection = Collection::new(dimension, Metric::Dot).expect("dimension");
        for (row, values) in matrix.chunks(dimension).enumerate() {
            collection.insert(row as u64, values).expect("insert");
        }
        let params = BuildParams::new(16, 16, GRAPH_SEED, ef).expect("params");
        let started = Instant::now();
        let (index, trace) = HnswIndex::build_tracing_pairs(&collection, params).expect("trace");
        let elapsed_ms = started.elapsed().as_millis();
        println!(
            "trace,rows={rows},dim={dimension},ms={elapsed_ms},evaluations={},unique={},stored={},stored_unique={},within={},across={},scores={}",
            trace.evaluations,
            trace.unique_pairs,
            trace.stored_evaluations,
            trace.stored_unique,
            trace.stored_repeats_within,
            trace.stored_repeats_across,
            index.stats().score_evaluations
        );
    }
}

fn measure_search_paths() {
    let (collection, queries) = rows_1000("spread");
    let index = HnswIndex::build(
        &collection,
        BuildParams::new(16, 16, GRAPH_SEED, 128).expect("params"),
    )
    .expect("build");
    let mut workspace = SearchWorkspace::reserve(index.len()).expect("workspace");
    let query_rows: Vec<&[f32]> = queries.chunks(768).take(30).collect();
    let mut fresh = Vec::new();
    let mut copied = Vec::new();
    let mut reused = Vec::new();
    for pass in 0..5 {
        for (offset, query) in query_rows.iter().enumerate() {
            let shift = (pass + offset) % 3;
            for step in 0..3 {
                let kind = (shift + step) % 3;
                let started = Instant::now();
                let hits = match kind {
                    0 => index.search_with_stats(query, 10, 128).expect("fresh"),
                    1 => index
                        .search_with_adjacency_copy(query, 10, 128, true)
                        .expect("copy"),
                    _ => index
                        .search_with_workspace(query, 10, 128, &mut workspace)
                        .expect("reuse"),
                };
                let elapsed = started.elapsed().as_nanos();
                if pass == 0 && offset == 0 && kind != 0 {
                    let baseline = index.search_with_stats(query, 10, 128).expect("check");
                    assert_eq!(baseline.0, hits.0);
                    assert_eq!(baseline.1, hits.1);
                }
                match kind {
                    0 => fresh.push(elapsed),
                    1 => copied.push(elapsed),
                    _ => reused.push(elapsed),
                }
            }
        }
    }
    println!(
        "search,fresh_p50={},copy_p50={},reuse_p50={},fresh_p95={},copy_p95={},reuse_p95={},expansions={}",
        percentile(&fresh, 50).expect("p50"),
        percentile(&copied, 50).expect("p50"),
        percentile(&reused, 50).expect("p50"),
        percentile(&fresh, 95).expect("p95"),
        percentile(&copied, 95).expect("p95"),
        percentile(&reused, 95).expect("p95"),
        index
            .search_with_stats(query_rows[0], 10, 128)
            .expect("stats")
            .1
            .expansions
    );
}

fn rows_1000(shape: &str) -> (Collection, Vec<f32>) {
    let mut rng = SplitMix64::new(DATA_SEED);
    let matrix = if shape == "clustered" {
        fill_clustered(&mut rng, 1_000, 768, 32, false)
    } else {
        fill_spread(&mut rng, 1_000, 768, false)
    };
    let mut queries = SplitMix64::new(QUERY_SEED);
    let query_matrix = fill_spread(&mut queries, 40, 768, false);
    let mut collection = Collection::new(768, Metric::Dot).expect("dimension");
    for (row, values) in matrix.chunks(768).enumerate() {
        collection.insert(row as u64, values).expect("insert");
    }
    (collection, query_matrix)
}
