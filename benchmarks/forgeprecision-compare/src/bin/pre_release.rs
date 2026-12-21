//! Release benchmark matrix for the explicit production policies.
//!
//! The harness emits CSV to stdout so the cloud workflow can retain raw
//! measurements without adding a serialization dependency.

use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use vectorforge::turbovec::{SearchPolicy, TurboVecIndex, TurboVecVersionedIndex};
use vectorforge::{Collection, Hit, Manifest, Metric, VersionStore};

const K: usize = 10;
const POLICIES: [(&str, SearchPolicy); 5] = [
    ("Fast-200", SearchPolicy::Fast),
    ("Standard-500", SearchPolicy::Standard),
    (
        "ForgePrecision-2000",
        SearchPolicy::HighRecall { size: 2_000 },
    ),
    (
        "ForgePrecision-3000",
        SearchPolicy::HighRecall { size: 3_000 },
    ),
    ("ForgeExact", SearchPolicy::Exact),
];

fn csv_field(value: &str) -> String {
    if value.contains([',', '"', '\r', '\n']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_owned()
    }
}

fn csv_row<const N: usize>(fields: [&str; N]) -> String {
    fields
        .into_iter()
        .map(csv_field)
        .collect::<Vec<_>>()
        .join(",")
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

fn fixture(rows: usize, dim: usize, mut state: u64, mode: &str) -> Vec<Vec<f32>> {
    let mut vectors: Vec<Vec<f32>> = (0..rows)
        .map(|_| {
            (0..dim)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    ((state >> 33) as f64 / (1u64 << 31) as f64 - 1.0) as f32
                })
                .collect()
        })
        .collect();
    match mode {
        "spread" => {}
        "clustered" => {
            for (id, vector) in vectors.iter_mut().enumerate() {
                let center = (id % 32) as f32 / 16.0 - 1.0;
                for (component, value) in vector.iter_mut().enumerate() {
                    *value = center + *value * 0.02 + (component % 7) as f32 * 0.001;
                }
            }
        }
        "near" => {
            for (id, vector) in vectors.iter_mut().enumerate() {
                let center = (id % 32) as f32 / 16.0 - 1.0;
                for (component, value) in vector.iter_mut().enumerate() {
                    *value = center + *value * 0.002 + (component % 7) as f32 * 0.0001;
                }
            }
        }
        _ => unreachable!("fixed benchmark fixture name"),
    }
    vectors
}

fn make_collection(rows: &[Vec<f32>], dim: usize) -> Collection {
    let mut collection = Collection::new(dim, Metric::Dot).expect("collection");
    for (id, row) in rows.iter().enumerate() {
        collection.insert(id as u64, row).expect("insert row");
    }
    collection
}

fn percentile_ms(times: &mut [Duration], percentile: f64) -> f64 {
    times.sort_unstable();
    let index = ((percentile * (times.len() - 1) as f64).round() as usize)
        .min(times.len().saturating_sub(1));
    times[index].as_secs_f64() * 1_000.0
}

fn recall_at_k(got: &[Hit], truth: &[Hit]) -> f64 {
    let wanted: std::collections::HashSet<u64> = truth.iter().map(|hit| hit.id).collect();
    let found = got.iter().filter(|hit| wanted.contains(&hit.id)).count();
    found as f64 / wanted.len().max(1) as f64
}

fn temp_root(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock before epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "vectorforge-prerelease-{label}-{}-{nanos}",
        std::process::id()
    ))
}

fn directory_bytes(path: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .map(|entry| {
            let path = entry.path();
            if path.is_dir() {
                directory_bytes(&path)
            } else {
                entry.metadata().map(|metadata| metadata.len()).unwrap_or(0)
            }
        })
        .sum()
}

fn cpu_feature_classification() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            return "x86_64-avx512";
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return "x86_64-avx2-fma";
        }
        return "scalar";
    }
    #[cfg(target_arch = "aarch64")]
    {
        return "aarch64-neon";
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    "scalar"
}

fn emit_policy_rows(
    scenario: &str,
    collection: &Collection,
    queries: &[Vec<f32>],
    truths: &[Vec<Hit>],
    index: &TurboVecIndex,
    build_ms: f64,
    compressed_bytes: u64,
    canonical_bytes: u64,
    rounds: usize,
) {
    for round in 1..=rounds {
        for (name, policy) in POLICIES {
            let cold_start = Instant::now();
            index
                .search_with_policy(collection, &queries[0], K, policy)
                .expect("first policy search");
            let first_ms = cold_start.elapsed().as_secs_f64() * 1_000.0;

            let mut times = Vec::with_capacity(queries.len());
            let mut recall = 0.0;
            for (query, truth) in queries.iter().zip(truths) {
                let started = Instant::now();
                let result = index
                    .search_with_policy(collection, query, K, policy)
                    .expect("policy search");
                times.push(started.elapsed());
                recall += recall_at_k(&result.hits, truth);
            }
            let warm_ms = times[0].as_secs_f64() * 1_000.0;
            let total: f64 = times.iter().map(Duration::as_secs_f64).sum();
            let p50 = percentile_ms(&mut times.clone(), 0.50);
            let p95 = percentile_ms(&mut times.clone(), 0.95);
            let p99 = percentile_ms(&mut times, 0.99);

            let concurrent_started = Instant::now();
            let workers = thread::available_parallelism()
                .map_or(2, usize::from)
                .min(4)
                .max(2);
            thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(move || {
                        for query in queries {
                            index
                                .search_with_policy(collection, query, K, policy)
                                .expect("concurrent policy search");
                        }
                    });
                }
            });
            let concurrent_seconds = concurrent_started.elapsed().as_secs_f64().max(1e-9);
            let concurrent_qps = (workers * queries.len()) as f64 / concurrent_seconds;
            let sequential_qps = queries.len() as f64 / total.max(1e-9);
            println!(
                "{}",
                csv_row([
                    scenario,
                    &round.to_string(),
                    name,
                    &queries.len().to_string(),
                    &format!("{:.6}", recall / queries.len() as f64),
                    &format!("{p50:.6}"),
                    &format!("{p95:.6}"),
                    &format!("{p99:.6}"),
                    &format!("{sequential_qps:.3}"),
                    &format!("{concurrent_qps:.3}"),
                    &workers.to_string(),
                    &format!("{build_ms:.3}"),
                    &compressed_bytes.to_string(),
                    &canonical_bytes.to_string(),
                    "prepared-index",
                    cpu_feature_classification(),
                    &format!("first-call-ms={first_ms:.6};warm-call-ms={warm_ms:.6}"),
                ])
            );
        }
    }
}

fn benchmark_fixture(
    mode: &str,
    rows: usize,
    dim: usize,
    query_count: usize,
    rounds: usize,
) -> Vec<Vec<Vec<f32>>> {
    let data = fixture(rows, dim, 0x24_8b_u64 + rows as u64 + dim as u64, mode);
    let queries = fixture(
        query_count,
        dim,
        0x51_9d_u64 + rows as u64 + dim as u64,
        mode,
    );
    let collection = make_collection(&data, dim);
    let truth: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| collection.search(query, K).expect("exact ground truth"))
        .collect();
    let mut raw_index = turbovec::TurboQuantIndex::new(dim, 4).expect("raw index");
    let mut flat = Vec::with_capacity(data.len() * dim);
    for vector in &data {
        flat.extend_from_slice(vector);
    }
    raw_index.add_2d(&flat, dim).expect("raw add");
    let cold_started = Instant::now();
    let cold = raw_index.search(&queries[0], K);
    let cold_ms = cold_started.elapsed().as_secs_f64() * 1_000.0;
    let mut warm_times = Vec::with_capacity(20);
    for _ in 0..20 {
        let started = Instant::now();
        raw_index.search(&queries[0], K);
        warm_times.push(started.elapsed());
    }
    let warm_p50 = percentile_ms(&mut warm_times.clone(), 0.50);
    let warm_p95 = percentile_ms(&mut warm_times.clone(), 0.95);
    let warm_p99 = percentile_ms(&mut warm_times, 0.99);
    let cold_ids: Vec<u64> = cold
        .indices
        .iter()
        .filter_map(|id| u64::try_from(*id).ok())
        .collect();
    let exact_ids: std::collections::HashSet<u64> = truth[0].iter().map(|hit| hit.id).collect();
    let cold_recall = cold_ids.iter().filter(|id| exact_ids.contains(id)).count() as f64
        / exact_ids.len().max(1) as f64;
    println!(
        "{}",
        csv_row([
            &format!("{mode}-cache"),
            "0",
            "low-level-top10",
            "1",
            &format!("{cold_recall:.6}"),
            &format!("{warm_p50:.6}"),
            &format!("{warm_p95:.6}"),
            &format!("{warm_p99:.6}"),
            "not_measured",
            "not_measured",
            "0",
            "not_measured",
            "not_measured",
            "not_measured",
            "raw-index",
            cpu_feature_classification(),
            &format!(
                "layout={};cold-first-call-ms={cold_ms:.6}",
                raw_index.cache_layout()
            ),
        ])
    );
    drop(raw_index);
    drop(flat);
    let index_started = Instant::now();
    let index = TurboVecIndex::build(&collection).expect("build production index");
    let build_ms = index_started.elapsed().as_secs_f64() * 1_000.0;
    let root = temp_root(mode);
    fs::create_dir_all(&root).expect("benchmark temp directory");
    let index_path = root.join("compressed.vftv");
    let canonical_path = root.join("canonical.vfc");
    index.save(&index_path).expect("save compressed index");
    collection
        .save(&canonical_path)
        .expect("save canonical collection");
    let compressed_bytes = fs::metadata(index_path).expect("index metadata").len();
    let canonical_bytes = fs::metadata(canonical_path)
        .expect("collection metadata")
        .len();
    emit_policy_rows(
        mode,
        &collection,
        &queries,
        &truth,
        &index,
        build_ms,
        compressed_bytes,
        canonical_bytes,
        rounds,
    );
    fs::remove_dir_all(root).expect("remove unique benchmark scratch directory");
    vec![data, queries]
}

fn benchmark_historical(rows: &[Vec<f32>], queries: &[Vec<f32>], dim: usize, rounds: usize) {
    let split = (rows.len() * 4 / 5).max(K);
    let historical_collection = make_collection(&rows[..split], dim);
    let current_collection = make_collection(rows, dim);
    let root = temp_root("history");
    let mut store = VersionStore::open(&root, dim).expect("version store");
    let payload_refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
    store
        .objects_mut()
        .put_batch(&payload_refs)
        .expect("persist canonical objects");
    for (name, collection) in [
        ("historical", &historical_collection),
        ("current", &current_collection),
    ] {
        let manifest = Manifest::from_collection(collection).expect("manifest");
        store
            .publish_version(name, &manifest)
            .expect("publish fixture version");
    }
    let started = Instant::now();
    let index = TurboVecVersionedIndex::build(&store, &["historical", "current"])
        .expect("build shared historical index");
    let build_ms = started.elapsed().as_secs_f64() * 1_000.0;
    let canonical_bytes = directory_bytes(&root);
    let index_path = root.join("history.vftv");
    index.save(&index_path).expect("save historical index");
    let compressed_bytes = fs::metadata(index_path)
        .expect("history index metadata")
        .len();
    let prepared = store
        .prepare_version("historical")
        .expect("prepare historical snapshot");
    let truth: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| {
            historical_collection
                .search(query, K)
                .expect("historical exact truth")
        })
        .collect();

    for prepared_path in [false, true] {
        let scenario = if prepared_path {
            "history-prepared"
        } else {
            "history-disk"
        };
        for round in 1..=rounds {
            for (name, policy) in POLICIES {
                let cold = Instant::now();
                if prepared_path {
                    index
                        .search_prepared_with_policy(
                            &prepared,
                            "historical",
                            &queries[0],
                            K,
                            policy,
                        )
                        .expect("first prepared historical search");
                } else {
                    index
                        .search_with_policy(&store, "historical", &queries[0], K, policy)
                        .expect("first disk historical search");
                }
                let first_ms = cold.elapsed().as_secs_f64() * 1_000.0;
                let mut times = Vec::with_capacity(queries.len());
                let mut recall = 0.0;
                for (query, expected) in queries.iter().zip(&truth) {
                    let begin = Instant::now();
                    let result = if prepared_path {
                        index.search_prepared_with_policy(&prepared, "historical", query, K, policy)
                    } else {
                        index.search_with_policy(&store, "historical", query, K, policy)
                    }
                    .expect("historical search");
                    recall += recall_at_k(&result.hits, expected);
                    times.push(begin.elapsed());
                }
                let p50 = percentile_ms(&mut times.clone(), 0.50);
                let p95 = percentile_ms(&mut times.clone(), 0.95);
                let p99 = percentile_ms(&mut times, 0.99);
                let seq_qps = queries.len() as f64
                    / times
                        .iter()
                        .map(Duration::as_secs_f64)
                        .sum::<f64>()
                        .max(1e-9);
                let workers = thread::available_parallelism()
                    .map_or(2, usize::from)
                    .min(4)
                    .max(2);
                let index_ref = &index;
                let store_ref = &store;
                let prepared_ref = &prepared;
                let queries_ref = queries;
                let concurrent_started = Instant::now();
                thread::scope(|scope| {
                    for _ in 0..workers {
                        scope.spawn(move || {
                            for query in queries_ref {
                                if prepared_path {
                                    index_ref.search_prepared_with_policy(
                                        prepared_ref,
                                        "historical",
                                        query,
                                        K,
                                        policy,
                                    )
                                } else {
                                    index_ref.search_with_policy(
                                        store_ref,
                                        "historical",
                                        query,
                                        K,
                                        policy,
                                    )
                                }
                                .expect("concurrent historical search");
                            }
                        });
                    }
                });
                let concurrent_qps = (workers * queries.len()) as f64
                    / concurrent_started.elapsed().as_secs_f64().max(1e-9);
                println!(
                    "{}",
                    csv_row([
                        scenario,
                        &round.to_string(),
                        name,
                        &queries.len().to_string(),
                        &format!("{:.6}", recall / queries.len() as f64),
                        &format!("{p50:.6}"),
                        &format!("{p95:.6}"),
                        &format!("{p99:.6}"),
                        &format!("{seq_qps:.3}"),
                        &format!("{concurrent_qps:.3}"),
                        &workers.to_string(),
                        &format!("{build_ms:.3}"),
                        &compressed_bytes.to_string(),
                        &canonical_bytes.to_string(),
                        "shared-index",
                        cpu_feature_classification(),
                        &format!("first-call-ms={first_ms:.6}"),
                    ])
                );
            }
        }
    }
    fs::remove_dir_all(root).expect("remove unique historical scratch directory");
}

fn main() {
    let smoke = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [arg] if arg == "--smoke" => true,
        _ => panic!("usage: pre_release [--smoke]"),
    };
    let (rows, dim, query_count, rounds) = if smoke {
        // Small fixed inputs still exercise every production policy, all
        // three fixture shapes, historical search, scoped workers and CSV.
        (128, 32, 3, 1)
    } else {
        (
            env_usize("FORGEPRECISION_ROWS", 50_000),
            env_usize("FORGEPRECISION_DIM", 768),
            env_usize("FORGEPRECISION_QUERIES", 100),
            env_usize("FORGEPRECISION_ROUNDS", 3),
        )
    };
    println!(
        "{}",
        csv_row([
            "scenario",
            "round",
            "policy",
            "queries",
            "recall_at_10",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "sequential_qps",
            "concurrent_qps",
            "concurrent_workers",
            "index_build_ms",
            "compressed_bytes",
            "canonical_bytes",
            "index_kind",
            "cpu_feature_classification",
            "cache_observation",
        ])
    );
    let mut history_data = None;
    let mut history_queries = None;
    for mode in ["spread", "clustered", "near"] {
        let mut pair = benchmark_fixture(mode, rows, dim, query_count, rounds);
        if mode == "clustered" {
            history_data = Some(pair.remove(0));
            history_queries = Some(pair.remove(0));
        }
    }
    if let (Some(data), Some(queries)) = (history_data, history_queries) {
        benchmark_historical(&data, &queries, dim, rounds);
    }
}

#[cfg(test)]
mod csv_tests {
    use super::{csv_field, csv_row};

    #[test]
    fn quotes_fields_containing_commas() {
        assert_eq!(
            csv_field("layout=classic,lanes=8"),
            "\"layout=classic,lanes=8\""
        );
    }

    #[test]
    fn doubles_quotes_inside_quoted_fields() {
        assert_eq!(
            csv_field("engine says \"ready\""),
            "\"engine says \"\"ready\"\"\""
        );
    }

    #[test]
    fn quotes_embedded_line_breaks() {
        assert_eq!(
            csv_field("first line\nsecond line"),
            "\"first line\nsecond line\""
        );
        assert_eq!(
            csv_row(["plain", "first\r\nsecond"]),
            "plain,\"first\r\nsecond\""
        );
    }
}
