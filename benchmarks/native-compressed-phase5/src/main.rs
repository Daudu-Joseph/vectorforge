use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use prototype::{CompressedSegment, HistoricalSegments};
use vectorforge::turbovec::{TurboVecConfig, TurboVecIndex, TurboVecVersionedIndex};
use vectorforge::{Collection, Hit, Manifest, Metric, VersionStore};

const K: usize = 10;
const BUDGETS: [usize; 3] = [200, 500, 1_000];

fn fixture(rows: usize, dimension: usize, mut state: u64, mode: &str) -> Vec<Vec<f32>> {
    let mut vectors: Vec<Vec<f32>> = (0..rows)
        .map(|_| {
            (0..dimension)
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
                let cluster = (id % 16) as f32 / 8.0 - 1.0;
                for (component, value) in vector.iter_mut().enumerate() {
                    *value = cluster + *value * 0.02 + (component % 7) as f32 * 0.001;
                }
            }
        }
        "duplicates" => {
            for id in 1..rows {
                if id % 4 != 0 {
                    vectors[id] = vectors[id - 1].clone();
                }
            }
        }
        other => panic!("unsupported PHASE5_FIXTURE={other}; use spread, clustered, or duplicates"),
    }
    vectors
}

fn collection(rows: &[Vec<f32>]) -> Collection {
    let mut collection = Collection::new(rows[0].len(), Metric::Dot).expect("dimension");
    for (id, row) in rows.iter().enumerate() {
        collection.insert(id as u64, row).expect("row");
    }
    collection
}

fn changed_rows(rows: &[Vec<f32>], version: usize, replacement_percent: usize) -> Vec<Vec<f32>> {
    let period = 100 / replacement_percent;
    rows.iter()
        .enumerate()
        .map(|(id, row)| {
            let mut row = row.clone();
            let change_version = id % period;
            if change_version <= version {
                row[0] += 0.25 + change_version as f32 * 0.01;
            }
            row
        })
        .collect()
}

fn exact(collection: &Collection, queries: &[Vec<f32>]) -> Vec<Vec<Hit>> {
    queries
        .iter()
        .map(|query| collection.search(query, K).expect("exact"))
        .collect()
}

fn recall(results: &[Hit], truth: &[Hit]) -> f64 {
    let expected: std::collections::HashSet<u64> = truth.iter().map(|hit| hit.id).collect();
    results
        .iter()
        .filter(|hit| expected.contains(&hit.id))
        .count() as f64
        / K as f64
}

fn hits_match(left: &[Hit], right: &[Hit]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            left.id == right.id && left.score.to_bits() == right.score.to_bits()
        })
}

fn exact_score_bits_match(collection: &Collection, query: &[f32], hits: &[Hit]) -> bool {
    hits.iter().all(|hit| {
        collection
            .vector(hit.id)
            .and_then(|row| vectorforge::dot(query, row).ok())
            .is_some_and(|score| score.to_bits() == hit.score.to_bits())
    })
}

fn percentile(samples: &mut [Duration], pct: usize) -> Duration {
    samples.sort_unstable();
    let rank = ((samples.len() * pct).div_ceil(100)).saturating_sub(1);
    samples[rank.min(samples.len() - 1)]
}

struct SearchStats {
    p50: Duration,
    p95: Duration,
    recall: f64,
    qps: f64,
}

fn measure_search(
    queries: &[Vec<f32>],
    truth: &[Vec<Hit>],
    mut search: impl FnMut(&[f32]) -> Vec<Hit>,
) -> SearchStats {
    let mut samples = Vec::with_capacity(queries.len() * 3);
    let mut recall_total = 0.0;
    let started = Instant::now();
    for _ in 0..3 {
        for (query, expected) in queries.iter().zip(truth) {
            let start = Instant::now();
            let hits = search(query);
            samples.push(start.elapsed());
            recall_total += recall(&hits, expected);
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    let completed = (queries.len() * 3) as f64;
    let p95 = percentile(&mut samples, 95);
    let p50 = percentile(&mut samples, 50);
    SearchStats {
        p50,
        p95,
        recall: recall_total / completed,
        qps: if elapsed > 0.0 {
            completed / elapsed
        } else {
            0.0
        },
    }
}

fn rss_kib() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            if let Some(line) = status.lines().find(|line| line.starts_with("VmHWM:")) {
                return line
                    .split_whitespace()
                    .nth(1)
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(0);
            }
        }
    }
    0
}

fn directory_bytes(path: &Path, suffix: &str) -> u64 {
    fs::read_dir(path)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter_map(|entry| {
            if entry.path().extension().and_then(|value| value.to_str()) == Some(suffix) {
                entry.metadata().ok().map(|metadata| metadata.len())
            } else {
                None
            }
        })
        .sum()
}

fn rows_for_segment(
    rows: &[Vec<f32>],
    ids: impl Iterator<Item = usize>,
    slot_base: u64,
) -> Vec<(u64, Vec<f32>)> {
    ids.map(|id| (slot_base + id as u64, rows[id].clone()))
        .collect()
}

fn native_view(
    base: &std::sync::Arc<CompressedSegment>,
    replacements: &[std::sync::Arc<CompressedSegment>],
    changed: &[Vec<usize>],
    version: usize,
    rows: usize,
) -> HistoricalSegments {
    let mut segments = vec![base.clone()];
    segments.extend(replacements.iter().take(version + 1).cloned());
    let mut replaced = std::collections::HashSet::new();
    for ids in changed.iter().take(version + 1) {
        replaced.extend(ids.iter().copied());
    }
    let base_members = (0..rows)
        .filter(|id| !replaced.contains(id))
        .map(|id| id as u64)
        .collect();
    let mut memberships = vec![base_members];
    memberships.extend(
        changed
            .iter()
            .take(version + 1)
            .map(|ids| ids.iter().map(|id| rows as u64 + *id as u64).collect()),
    );
    HistoricalSegments::new_with_membership(segments, memberships).expect("native membership")
}

fn config(budget: usize) -> TurboVecConfig {
    TurboVecConfig::new(budget).expect("budget")
}

fn emit_search(engine: &str, version: usize, budget: usize, stats: &SearchStats, extra: &str) {
    assert!(
        stats.recall.is_finite(),
        "recall missing for {engine} v{version} budget {budget}"
    );
    println!(
        "{engine},version=v{version},budget={budget},search_p50_us={},search_p95_us={},recall_at_10={:.3},qps={:.1}{extra}",
        stats.p50.as_micros(),
        stats.p95.as_micros(),
        stats.recall,
        stats.qps
    );
}

fn measure_isolated_memory(root: &Path, engine: &str) {
    let exe = std::env::current_exe().expect("current exe");
    let output = Command::new(exe)
        .env("PHASE5_ENGINE", engine)
        .env("PHASE5_ROOT", root)
        .env(
            "PHASE5_ROWS",
            std::env::var("PHASE5_ROWS").unwrap_or_else(|_| "1000".into()),
        )
        .env(
            "PHASE5_DIM",
            std::env::var("PHASE5_DIM").unwrap_or_else(|_| "128".into()),
        )
        .env(
            "PHASE5_VERSIONS",
            std::env::var("PHASE5_VERSIONS").unwrap_or_else(|_| "2".into()),
        )
        .env(
            "PHASE5_REPLACEMENT_PERCENT",
            std::env::var("PHASE5_REPLACEMENT_PERCENT").unwrap_or_else(|_| "5".into()),
        )
        .env(
            "PHASE5_FIXTURE",
            std::env::var("PHASE5_FIXTURE").unwrap_or_else(|_| "spread".into()),
        )
        .output()
        .expect("isolated engine");
    assert!(
        output.status.success(),
        "isolated {engine} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    print!("{}", String::from_utf8_lossy(&output.stdout));
}

fn main() {
    let rows = std::env::var("PHASE5_ROWS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1_000usize);
    let dimension = std::env::var("PHASE5_DIM")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(128usize);
    let versions = std::env::var("PHASE5_VERSIONS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(2usize);
    let replacement_percent = std::env::var("PHASE5_REPLACEMENT_PERCENT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(5usize);
    let query_count = std::env::var("PHASE5_QUERIES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(50usize);
    let fixture_mode = std::env::var("PHASE5_FIXTURE").unwrap_or_else(|_| "spread".to_owned());
    assert!(matches!(
        fixture_mode.as_str(),
        "spread" | "clustered" | "duplicates"
    ));
    assert!([5, 10].contains(&replacement_percent));
    assert!((1..=10).contains(&versions));
    let isolated = std::env::var("PHASE5_ENGINE").ok();
    let root = std::env::var("PHASE5_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::env::temp_dir().join(format!("vectorforge-phase5-{}", std::process::id()))
        });
    if isolated.is_none() {
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("root");
    }
    let store_path = root.join("object-store");
    let base_rows = fixture(
        rows,
        dimension,
        0x24_8b_u64 + rows as u64 + dimension as u64,
        &fixture_mode,
    );
    let queries = fixture(
        query_count,
        dimension,
        0x51_9d_u64 + rows as u64 + dimension as u64,
        if fixture_mode == "duplicates" {
            "spread"
        } else {
            &fixture_mode
        },
    );
    if isolated.is_none() {
        println!(
            "fixture={fixture_mode},rows={rows},dimension={dimension},queries={query_count},schema=phase5-v2"
        );
    }
    let mut store = if isolated.is_some() {
        VersionStore::open(&store_path, dimension).expect("reopen store")
    } else {
        VersionStore::open(&store_path, dimension).expect("store")
    };
    let mut names = Vec::new();
    let mut prepared = Vec::new();
    let mut changed_sets = Vec::new();
    let mut object_bytes = 0u64;
    for version in 0..versions {
        let version_rows = changed_rows(&base_rows, version, replacement_percent);
        let collection = collection(&version_rows);
        let name = format!("v{version}");
        if isolated.is_none() {
            let vectors: Vec<&[f32]> = version_rows.iter().map(Vec::as_slice).collect();
            let before = directory_bytes(&store_path, "vfsg");
            let put_start = Instant::now();
            let put = store.objects_mut().put_batch(&vectors).expect("put");
            let put_us = put_start.elapsed().as_micros();
            let after = directory_bytes(&store_path, "vfsg");
            object_bytes += after.saturating_sub(before);
            let manifest = Manifest::from_collection(&collection).expect("manifest");
            let publish_start = Instant::now();
            store.publish_version(&name, &manifest).expect("publish");
            let publish_us = publish_start.elapsed().as_micros();
            let published = store.get_manifest(&name).expect("published manifest");
            assert_eq!(published.dimension(), dimension);
            assert_eq!(published.metric(), Metric::Dot);
            assert_eq!(published.len(), rows);
            println!(
                "version,name={name},changed_vectors={},object_new={},object_bytes_delta={},put_us={put_us},publish_us={publish_us},manifest_verified=true,total_object_bytes={object_bytes},rss_kib={}",
                if version == 0 {
                    rows
                } else {
                    rows / (100 / replacement_percent)
                },
                put.new_objects,
                after.saturating_sub(before),
                rss_kib()
            );
        }
        names.push(name);
        prepared.push(collection);
        changed_sets.push(
            (0..rows)
                .filter(|id| id % (100 / replacement_percent) == version)
                .collect::<Vec<_>>(),
        );
    }

    let run_independent = isolated
        .as_deref()
        .is_none_or(|engine| engine == "independent");
    let run_shared = isolated.as_deref().is_none_or(|engine| engine == "shared");
    let run_native = isolated.as_deref().is_none_or(|engine| engine == "native");

    if run_independent {
        let mut independent_bytes = 0u64;
        let mut retained = Vec::new();
        for (version, collection) in prepared.iter().enumerate() {
            let start = Instant::now();
            let index = TurboVecIndex::build(collection).expect("independent index");
            let build_us = start.elapsed().as_micros();
            let path = root.join(format!("independent-{version}.vfci"));
            let save_start = Instant::now();
            index.save(&path).expect("independent save");
            let save_us = save_start.elapsed().as_micros();
            let bytes = fs::metadata(&path).expect("index bytes").len();
            independent_bytes += bytes;
            let reopen_start = Instant::now();
            let reopened = TurboVecIndex::open(&path, collection).expect("reopen");
            let reopen_us = reopen_start.elapsed().as_micros();
            if isolated.is_none() {
                println!(
                    "independent_persist,version=v{version},newly_encoded_vectors={},reused_vectors=0,build_us={build_us},save_us={save_us},reopen_us={reopen_us},bytes={bytes},total_bytes={independent_bytes},rss_kib={}",
                    collection.len(),
                    rss_kib()
                );
                let truth = exact(collection, &queries);
                for budget in BUDGETS {
                    let fresh_reopened_parity = queries.iter().all(|query| {
                        let fresh = index
                            .search(collection, query, K, config(budget))
                            .expect("fresh independent search");
                        let loaded = reopened
                            .search(collection, query, K, config(budget))
                            .expect("reopened independent search");
                        hits_match(&fresh.hits, &loaded.hits)
                            && exact_score_bits_match(collection, query, &fresh.hits)
                    });
                    let stats = measure_search(&queries, &truth, |query| {
                        reopened
                            .search(collection, query, K, config(budget))
                            .expect("independent search")
                            .hits
                    });
                    emit_search(
                        "independent",
                        version,
                        budget,
                        &stats,
                        &format!(",fresh_reopened_parity={fresh_reopened_parity}"),
                    );
                }
            } else {
                retained.push(reopened);
            }
        }
        if isolated.as_deref() == Some("independent") {
            println!(
                "isolated_memory,engine=independent,retained_indexes={},hwm_kib={}",
                retained.len(),
                rss_kib()
            );
            return;
        }
    }

    let version_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    if run_shared {
        let shared_start = Instant::now();
        let shared = TurboVecVersionedIndex::build(&store, &version_refs).expect("shared index");
        let shared_build_us = shared_start.elapsed().as_micros();
        let shared_path = root.join("shared.vfci");
        let shared_save_start = Instant::now();
        shared.save(&shared_path).expect("shared save");
        let shared_save_us = shared_save_start.elapsed().as_micros();
        let shared_bytes = fs::metadata(&shared_path).expect("shared bytes").len();
        let shared_reopen_start = Instant::now();
        let shared_reopened = TurboVecVersionedIndex::open(&shared_path, &store, &version_refs)
            .expect("shared reopen");
        let shared_reopen_us = shared_reopen_start.elapsed().as_micros();
        if isolated.is_none() {
            println!(
                "shared_persist,versions={},build_us={shared_build_us},save_us={shared_save_us},reopen_us={shared_reopen_us},bytes={shared_bytes},rebuild=true,rss_kib={}",
                version_refs.len(),
                rss_kib()
            );
            for (version, collection) in prepared.iter().enumerate() {
                let truth = exact(collection, &queries);
                for budget in BUDGETS {
                    let disk_score_bits = queries.iter().all(|query| {
                        let result = shared_reopened
                            .search(&store, &names[version], query, K, config(budget))
                            .expect("shared score check");
                        exact_score_bits_match(collection, query, &result.hits)
                    });
                    let prepared_score_bits = queries.iter().all(|query| {
                        let result = shared_reopened
                            .search_prepared(collection, &names[version], query, K, config(budget))
                            .expect("prepared shared score check");
                        exact_score_bits_match(collection, query, &result.hits)
                    });
                    let disk = measure_search(&queries, &truth, |query| {
                        shared_reopened
                            .search(&store, &names[version], query, K, config(budget))
                            .expect("shared search")
                            .hits
                    });
                    let prepared_stats = measure_search(&queries, &truth, |query| {
                        shared_reopened
                            .search_prepared(collection, &names[version], query, K, config(budget))
                            .expect("prepared shared search")
                            .hits
                    });
                    emit_search(
                        "shared_disk",
                        version,
                        budget,
                        &disk,
                        &format!(",exact_score_bits={disk_score_bits}"),
                    );
                    emit_search(
                        "shared_prepared",
                        version,
                        budget,
                        &prepared_stats,
                        &format!(",exact_score_bits={prepared_score_bits}"),
                    );
                }
            }
        }
        if isolated.as_deref() == Some("shared") {
            println!("isolated_memory,engine=shared,hwm_kib={}", rss_kib());
            return;
        }
    }

    if run_native {
        let native_base_rows_src = changed_rows(&base_rows, 0, replacement_percent);
        let unreplaced: Vec<usize> = (0..rows)
            .filter(|id| id % (100 / replacement_percent) != 0)
            .collect();
        let base_segment_rows =
            rows_for_segment(&native_base_rows_src, unreplaced.iter().copied(), 0);
        let base_logical_ids: Vec<Vec<u64>> =
            unreplaced.iter().map(|id| vec![*id as u64]).collect();
        let encode_start = Instant::now();
        let base_segment =
            CompressedSegment::build_with_logical_ids(&base_segment_rows, &base_logical_ids)
                .expect("base segment");
        let base_encode_us = encode_start.elapsed().as_micros();
        let mut replacement_segments = Vec::new();
        let mut replacement_rows = Vec::new();
        let mut replacement_logical_ids = Vec::new();
        let mut replacement_encode_us = Vec::new();
        for (version, ids) in changed_sets.iter().enumerate() {
            let version_rows = changed_rows(&base_rows, version, replacement_percent);
            let segment_rows: Vec<(u64, Vec<f32>)> = ids
                .iter()
                .map(|id| {
                    (
                        base_rows.len() as u64 + *id as u64,
                        version_rows[*id].clone(),
                    )
                })
                .collect();
            let logical_ids = ids.iter().map(|id| vec![*id as u64]).collect::<Vec<_>>();
            let encode_start = Instant::now();
            replacement_segments.push(
                CompressedSegment::build_with_logical_ids(&segment_rows, &logical_ids)
                    .expect("replacement segment"),
            );
            replacement_encode_us.push(encode_start.elapsed().as_micros());
            replacement_rows.push(segment_rows);
            replacement_logical_ids.push(logical_ids);
        }
        let mut native_bytes = 0u64;
        let mut replacement_paths = Vec::new();
        for (version, segment) in replacement_segments.iter().enumerate() {
            let path = root.join(format!("native-replacement-{version}.vfci"));
            native_bytes += segment.persisted_bytes(&path).expect("native save");
            replacement_paths.push(path);
        }
        let base_path = root.join("native-base.vfci");
        native_bytes += base_segment
            .persisted_bytes(&base_path)
            .expect("native base save");
        let native_reopen_start = Instant::now();
        let reopened_base =
            CompressedSegment::open(&base_path, &base_segment_rows, &base_logical_ids)
                .expect("reopen native base");
        let mut reopened_replacements = Vec::new();
        for version in 0..versions {
            reopened_replacements.push(
                CompressedSegment::open(
                    &replacement_paths[version],
                    &replacement_rows[version],
                    &replacement_logical_ids[version],
                )
                .expect("reopen native replacement"),
            );
        }
        let native_reopen_us = native_reopen_start.elapsed().as_micros();
        if isolated.is_none() {
            println!(
                "native_persist,base_encode_us={base_encode_us},reopen_us={native_reopen_us},native_reencoding=false,persisted_bytes={native_bytes},rss_kib={}",
                rss_kib()
            );
        }
        for version in 0..versions {
            let view_start = Instant::now();
            let fresh_view = native_view(
                &base_segment,
                &replacement_segments,
                &changed_sets,
                version,
                rows,
            );
            let reopened_view = native_view(
                &reopened_base,
                &reopened_replacements,
                &changed_sets,
                version,
                rows,
            );
            let view_assembly_us = view_start.elapsed().as_micros();
            let newly_encoded = if version == 0 {
                unreplaced.len() + changed_sets[0].len()
            } else {
                changed_sets[version].len()
            };
            let reused_vectors = rows.saturating_sub(newly_encoded);
            let base_shared = version == 0
                || native_view(&base_segment, &replacement_segments, &changed_sets, 0, rows)
                    .segment_for_benchmark(0)
                    .zip(fresh_view.segment_for_benchmark(0))
                    .is_some_and(|(left, right)| std::sync::Arc::ptr_eq(&left, &right));
            if isolated.is_none() {
                println!(
                    "native_version,version=v{version},newly_encoded_vectors={newly_encoded},reused_vectors={reused_vectors},encode_us={},view_assembly_us={view_assembly_us},base_ptr_eq={base_shared},persisted_bytes={native_bytes}",
                    if version == 0 {
                        base_encode_us + replacement_encode_us[0]
                    } else {
                        replacement_encode_us[version]
                    }
                );
                let truth = exact(&prepared[version], &queries);
                for budget in BUDGETS {
                    let fresh_reopened_parity = queries.iter().all(|query| {
                        let fresh = fresh_view
                            .search_with_budget(query, K, budget)
                            .expect("fresh native search");
                        let reopened = reopened_view
                            .search_with_budget(query, K, budget)
                            .expect("reopened native search");
                        hits_match(&fresh.hits, &reopened.hits)
                            && exact_score_bits_match(&prepared[version], query, &fresh.hits)
                    });
                    let fresh = measure_search(&queries, &truth, |query| {
                        fresh_view
                            .search_with_budget(query, K, budget)
                            .expect("native search")
                            .hits
                    });
                    let reopened = measure_search(&queries, &truth, |query| {
                        reopened_view
                            .search_with_budget(query, K, budget)
                            .expect("reopened native search")
                            .hits
                    });
                    emit_search(
                        "native_fresh",
                        version,
                        budget,
                        &fresh,
                        &format!(",fresh_reopened_parity={fresh_reopened_parity}"),
                    );
                    emit_search("native_reopened", version, budget, &reopened, "");
                }
            }
        }
        if isolated.as_deref() == Some("native") {
            println!(
                "isolated_memory,engine=native,segments={},hwm_kib={}",
                1 + replacement_segments.len(),
                rss_kib()
            );
            return;
        }
    }

    if isolated.is_none() {
        measure_isolated_memory(&root, "independent");
        measure_isolated_memory(&root, "shared");
        measure_isolated_memory(&root, "native");
        let _ = fs::remove_dir_all(root);
    }
}
