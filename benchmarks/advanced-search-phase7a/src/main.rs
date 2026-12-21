use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use turbovec::research_trace::{enable_stage_trace, take_stage_trace, StageTrace};
use turbovec::TurboQuantIndex;
use vectorforge::turbovec::{TurboVecConfig, TurboVecIndex, TurboVecVersionedIndex};
use vectorforge::{Collection, ContentId, Hit, LogicalRecord, Manifest, Metric, VersionStore};

const K: usize = 10;
const BIT_WIDTH: usize = 4;
const BUDGETS: [usize; 7] = [50, 100, 200, 500, 1_000, 2_000, 5_000];

fn env_usize(name: &str, default: usize) -> usize {
    env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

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
        "near" => {
            for (id, vector) in vectors.iter_mut().enumerate() {
                let cluster = (id % 16) as f32 / 8.0 - 1.0;
                for (component, value) in vector.iter_mut().enumerate() {
                    *value = cluster + *value * 0.002 + (component % 7) as f32 * 0.0001;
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
        "magnitudes" => {
            for (id, vector) in vectors.iter_mut().enumerate() {
                let scale = 0.25 + (id % 17) as f32 * 0.15;
                for value in vector.iter_mut() {
                    *value *= scale;
                }
            }
        }
        other => panic!("unsupported fixture {other}"),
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

fn unique_slots(collection: &Collection) -> (Vec<Vec<f32>>, HashMap<u64, usize>) {
    let mut slots = HashMap::new();
    let mut vectors = Vec::new();
    let mut id_to_slot = HashMap::new();
    for (id, vector) in collection.rows() {
        let content = ContentId::from_components(vector).expect("content");
        let slot = if let Some(slot) = slots.get(&content) {
            *slot
        } else {
            let slot = vectors.len();
            slots.insert(content, slot);
            vectors.push(vector.to_vec());
            slot
        };
        id_to_slot.insert(id, slot);
    }
    (vectors, id_to_slot)
}

fn build_engine(vectors: &[Vec<f32>], calibrate: bool) -> TurboQuantIndex {
    let dim = vectors[0].len();
    let mut index = TurboQuantIndex::new(dim, BIT_WIDTH).expect("index");
    let mut flat = Vec::with_capacity(vectors.len() * dim);
    for vector in vectors {
        flat.extend_from_slice(vector);
    }
    if calibrate {
        let sample_rows = vectors.len().min(1024);
        index
            .calibrate_2d(&flat[..sample_rows * dim], dim)
            .expect("calibrate");
    }
    index.add_2d(&flat, dim).expect("add");
    index.prepare();
    index
}

fn exact(collection: &Collection, queries: &[Vec<f32>]) -> Vec<Vec<Hit>> {
    queries
        .iter()
        .map(|query| collection.search(query, K).expect("exact"))
        .collect()
}

fn recall_ids(found: &[u64], truth: &[Hit]) -> f64 {
    let expected: HashSet<u64> = truth.iter().map(|hit| hit.id).collect();
    found.iter().filter(|id| expected.contains(id)).count() as f64 / K as f64
}

fn percentile(samples: &mut [Duration], pct: usize) -> Duration {
    samples.sort_unstable();
    let rank = ((samples.len() * pct).div_ceil(100)).saturating_sub(1);
    samples[rank.min(samples.len() - 1)]
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn contains_slot(list: &[usize], slot: usize) -> bool {
    list.contains(&slot)
}

fn elimination_stage(trace: &StageTrace, slot: usize) -> &'static str {
    if !trace.planes {
        return if trace.compressed_topk.iter().any(|id| *id as usize == slot) {
            "survived_compressed_topk"
        } else {
            "whole_index_compressed_rank"
        };
    }
    if !contains_slot(&trace.shortlist, slot) {
        return "sign_plane_shortlist";
    }
    if !trace.after_first.is_empty() && !contains_slot(&trace.after_first, slot) {
        return "first_low_plane_rank";
    }
    if !trace.after_mid.is_empty() && !contains_slot(&trace.after_mid, slot) {
        return "mid_shortlist";
    }
    if !trace.after_full.is_empty() && !contains_slot(&trace.after_full, slot) {
        return "full_low_plane_rank";
    }
    if !trace.rescore_input.is_empty() && !contains_slot(&trace.rescore_input, slot) {
        return "exact_rescore_cut";
    }
    if !trace.compressed_topk.iter().any(|id| *id as usize == slot) {
        return "final_compressed_budget";
    }
    "survived_compressed_topk"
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

fn publish(store: &mut VersionStore, name: &str, rows: &[Vec<f32>]) {
    let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
    store.objects_mut().put_batch(&refs).expect("put");
    let records = rows
        .iter()
        .enumerate()
        .map(|(id, row)| LogicalRecord {
            id: id as u64,
            content_id: ContentId::from_components(row).expect("id"),
        })
        .collect();
    let manifest = Manifest::try_from_records(rows[0].len(), Metric::Dot, records).expect("manifest");
    store.publish_version(name, &manifest).expect("publish");
}

fn main() {
    let rows = env_usize("PHASE7A_ROWS", 4_096);
    let dimension = env_usize("PHASE7A_DIM", 768);
    let query_count = env_usize("PHASE7A_QUERIES", 12);
    let fixture_mode = env::var("PHASE7A_FIXTURE").unwrap_or_else(|_| "clustered".to_owned());
    let historical = env::var("PHASE7A_HISTORICAL").ok().as_deref() == Some("1");
    let calibrate = env::var("PHASE7A_CALIBRATE").ok().as_deref() == Some("1");
    let out_dir = env::var_os("PHASE7A_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("vectorforge-phase7a"));
    fs::create_dir_all(&out_dir).expect("out");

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
    let collection = collection(&base_rows);
    let (unique, id_to_slot) = unique_slots(&collection);
    let mut slot_to_ids: Vec<Vec<u64>> = vec![Vec::new(); unique.len()];
    for (id, slot) in &id_to_slot {
        slot_to_ids[*slot].push(*id);
    }
    for ids in &mut slot_to_ids {
        ids.sort_unstable();
    }
    let encode_started = Instant::now();
    let engine = build_engine(&unique, calibrate);
    let encode_ms = ms(encode_started.elapsed());
    let vf_index = TurboVecIndex::build(&collection).expect("vf index");

    let truth_started = Instant::now();
    let truth = exact(&collection, &queries);
    let exact_ms = ms(truth_started.elapsed()) / query_count as f64;

    let exhaustive = engine.search(
        &queries.iter().flatten().copied().collect::<Vec<_>>(),
        unique.len(),
    );
    let mut exhaustive_recall = 0.0;
    let mut exhaustive_rank_sum = 0.0;
    let mut exhaustive_rank_max = 0usize;
    let mut missing_from_budget = vec![0usize; BUDGETS.len()];
    let mut score_abs_err = 0.0;
    let mut score_rel_err = 0.0;
    let mut score_n = 0.0f64;
    let mut neighbor_margin_sum = 0.0;
    let mut compressed_margin_sum = 0.0;
    let mut query_rows = Vec::new();

    for (qi, query) in queries.iter().enumerate() {
        let scores = exhaustive.scores_for_query(qi);
        let indices = exhaustive.indices_for_query(qi);
        let mut rank_of = vec![usize::MAX; unique.len()];
        for (rank, slot) in indices.iter().enumerate() {
            if *slot >= 0 {
                rank_of[*slot as usize] = rank;
            }
        }
        let mut found = Vec::new();
        let mut worst_rank = 0usize;
        for hit in &truth[qi] {
            let slot = id_to_slot[&hit.id];
            let rank = rank_of[slot];
            worst_rank = worst_rank.max(rank);
            exhaustive_rank_sum += rank as f64;
            if rank < K {
                found.push(hit.id);
            }
            for (bi, budget) in BUDGETS.iter().enumerate() {
                if rank >= *budget {
                    missing_from_budget[bi] += 1;
                }
            }
            if let Some(vector) = collection.vector(hit.id) {
                let exact_score = vectorforge::dot(query, vector).expect("dot");
                let compressed = scores[rank] as f64;
                score_abs_err += (compressed - exact_score).abs();
                if exact_score.abs() > 1e-12 {
                    score_rel_err += ((compressed - exact_score) / exact_score).abs();
                }
                score_n += 1.0;
            }
        }
        exhaustive_rank_max = exhaustive_rank_max.max(worst_rank);
        exhaustive_recall += recall_ids(&found, &truth[qi]);
        if truth[qi].len() == K {
            neighbor_margin_sum += truth[qi][0].score - truth[qi][K - 1].score;
        }
        if scores.len() > K {
            compressed_margin_sum += (scores[0] - scores[K - 1]) as f64;
        }
        query_rows.push(format!(
            "exhaustive_query fixture={fixture_mode} qi={qi} recall_at_10={:.3} worst_true_rank={worst_rank}",
            recall_ids(&found, &truth[qi])
        ));
    }
    exhaustive_recall /= query_count as f64;

    println!(
        "setup fixture={fixture_mode} rows={rows} unique={} dim={dimension} queries={query_count} calibrate={calibrate} encode_ms={encode_ms:.1} exact_ms_per_query={exact_ms:.3} planes_min=32768",
        unique.len()
    );
    println!(
        "exhaustive_compressed recall@10={exhaustive_recall:.4} mean_true_rank={:.2} max_true_rank={exhaustive_rank_max} mean_abs_score_err={:.6} mean_rel_score_err={:.6} exact_top10_margin={:.6} compressed_top10_margin={:.6}",
        exhaustive_rank_sum / (query_count * K) as f64,
        score_abs_err / score_n.max(1.0),
        score_rel_err / score_n.max(1.0),
        neighbor_margin_sum / query_count as f64,
        compressed_margin_sum / query_count as f64
    );
    for (budget, missing) in BUDGETS.iter().zip(&missing_from_budget) {
        let survival = 1.0 - (*missing as f64 / (query_count * K) as f64);
        println!("exhaustive_budget budget={budget} true_neighbor_survival={survival:.4}");
    }

    let mut identity_ok = true;
    for budget in BUDGETS {
        if budget > unique.len() {
            continue;
        }
        let mut staged_candidate_recall = 0.0;
        let mut rerank_recall = 0.0;
        let mut vf_recall = 0.0;
        let mut survival_counts: HashMap<&'static str, usize> = HashMap::new();
        let mut missing = 0usize;
        let mut shortlist_sum = 0usize;
        let mut rescore_sum = 0usize;
        let mut stage_shortlist_ns = 0u128;
        let mut stage_rerank_ns = 0u128;
        let mut untraced = Vec::new();
        let mut traced = Vec::new();
        let mut vf_times = Vec::new();
        let mut compressed_only = Vec::new();

        for (qi, query) in queries.iter().enumerate() {
            let start = Instant::now();
            let staged = engine.search(query, budget);
            compressed_only.push(start.elapsed());

            enable_stage_trace();
            let trace_start = Instant::now();
            let traced_result = engine.search(query, budget);
            traced.push(trace_start.elapsed());
            let trace = take_stage_trace().unwrap_or_default();
            if staged.indices != traced_result.indices || staged.scores != traced_result.scores {
                identity_ok = false;
            }
            shortlist_sum += trace.shortlist.len();
            rescore_sum += trace.rescore_input.len();
            stage_shortlist_ns += trace.shortlist_ns;
            stage_rerank_ns += trace.rerank_ns;

            let candidate_ids: HashSet<u64> = staged
                .indices
                .iter()
                .filter(|slot| **slot >= 0)
                .flat_map(|slot| slot_to_ids[*slot as usize].iter().copied())
                .collect();
            let mut present = Vec::new();
            for hit in &truth[qi] {
                if candidate_ids.contains(&hit.id) {
                    present.push(hit.id);
                } else {
                    missing += 1;
                    let slot = id_to_slot[&hit.id];
                    *survival_counts
                        .entry(elimination_stage(&trace, slot))
                        .or_insert(0) += 1;
                }
            }
            staged_candidate_recall += present.len() as f64 / K as f64;

            let mut reranked: Vec<Hit> = staged
                .indices
                .iter()
                .filter(|slot| **slot >= 0)
                .flat_map(|slot| {
                    slot_to_ids[*slot as usize].iter().copied().map(|id| Hit {
                        id,
                        score: vectorforge::dot(query, collection.vector(id).expect("vector"))
                            .expect("dot"),
                    })
                })
                .collect();
            reranked.sort_by(|left, right| {
                right
                    .score
                    .total_cmp(&left.score)
                    .then(left.id.cmp(&right.id))
            });
            reranked.truncate(K);
            rerank_recall += recall_ids(
                &reranked.iter().map(|hit| hit.id).collect::<Vec<_>>(),
                &truth[qi],
            );

            let vf_start = Instant::now();
            let vf = vf_index
                .search(
                    &collection,
                    query,
                    K,
                    TurboVecConfig::new(budget).expect("budget"),
                )
                .expect("vf search");
            vf_times.push(vf_start.elapsed());
            vf_recall += recall_ids(
                &vf.hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
                &truth[qi],
            );

            let start = Instant::now();
            let _ = engine.search(query, budget);
            untraced.push(start.elapsed());

            query_rows.push(format!(
                "staged_query fixture={fixture_mode} budget={budget} qi={qi} candidate_recall={:.3} rerank_recall={:.3} vf_recall={:.3} shortlist={} rescore={}",
                present.len() as f64 / K as f64,
                recall_ids(
                    &reranked.iter().map(|hit| hit.id).collect::<Vec<_>>(),
                    &truth[qi]
                ),
                recall_ids(
                    &vf.hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
                    &truth[qi]
                ),
                trace.shortlist.len(),
                trace.rescore_input.len()
            ));
        }

        let nq = query_count as f64;
        println!(
            "staged budget={budget} candidate_recall@10={:.4} rerank_recall@10={:.4} vf_recall@10={:.4} missing_neighbors={missing} mean_shortlist={:.1} mean_rescore={:.1}",
            staged_candidate_recall / nq,
            rerank_recall / nq,
            vf_recall / nq,
            shortlist_sum as f64 / nq,
            rescore_sum as f64 / nq
        );
        let mut stages: Vec<_> = survival_counts.into_iter().collect();
        stages.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        for (stage, count) in stages {
            println!("eliminated budget={budget} stage={stage} count={count}");
        }
        println!(
            "latency budget={budget} compressed_p50_ms={:.3} compressed_p95_ms={:.3} compressed_p99_ms={:.3} vf_p50_ms={:.3} vf_p95_ms={:.3} vf_p99_ms={:.3} traced_p50_ms={:.3} trace_shortlist_ms={:.3} trace_rerank_ms={:.3}",
            ms(percentile(&mut compressed_only, 50)),
            ms(percentile(&mut compressed_only, 95)),
            ms(percentile(&mut compressed_only, 99)),
            ms(percentile(&mut vf_times, 50)),
            ms(percentile(&mut vf_times, 95)),
            ms(percentile(&mut vf_times, 99)),
            ms(percentile(&mut traced, 50)),
            stage_shortlist_ns as f64 / nq / 1_000_000.0,
            stage_rerank_ns as f64 / nq / 1_000_000.0
        );
        let _ = untraced;
    }

    println!("trace_identity_matches_untraced={identity_ok}");

    if historical {
        let scratch = out_dir.join(format!("hist-{}-{}", fixture_mode, std::process::id()));
        let _ = fs::remove_dir_all(&scratch);
        fs::create_dir_all(&scratch).expect("scratch");
        let mut store = VersionStore::open(&scratch, dimension).expect("store");
        let v0 = base_rows.clone();
        let v1 = changed_rows(&base_rows, 0, 5);
        publish(&mut store, "v0", &v0);
        publish(&mut store, "v1", &v1);
        let prepared = {
            let mut prepared = Collection::new(dimension, Metric::Dot).expect("dimension");
            for (id, row) in v1.iter().enumerate() {
                prepared.insert(id as u64, row).expect("row");
            }
            prepared
        };
        let independent = TurboVecIndex::build(&prepared).expect("independent");
        let shared = TurboVecVersionedIndex::build(&store, &["v0", "v1"]).expect("shared");
        let budget = 200usize;
        let mut independent_times = Vec::new();
        let mut shared_times = Vec::new();
        let mut disk_times = Vec::new();
        let mut independent_recall = 0.0;
        let mut shared_recall = 0.0;
        let v1_truth = exact(&prepared, &queries);
        for (qi, query) in queries.iter().enumerate() {
            let start = Instant::now();
            let hits = independent
                .search(
                    &prepared,
                    query,
                    K,
                    TurboVecConfig::new(budget).expect("budget"),
                )
                .expect("independent");
            independent_times.push(start.elapsed());
            independent_recall += recall_ids(
                &hits.hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
                &v1_truth[qi],
            );

            let start = Instant::now();
            let hits = shared
                .search_prepared(
                    &prepared,
                    "v1",
                    query,
                    K,
                    TurboVecConfig::new(budget).expect("budget"),
                )
                .expect("shared prepared");
            shared_times.push(start.elapsed());
            shared_recall += recall_ids(
                &hits.hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
                &v1_truth[qi],
            );

            let start = Instant::now();
            let _ = shared
                .search(
                    &store,
                    "v1",
                    query,
                    K,
                    TurboVecConfig::new(budget).expect("budget"),
                )
                .expect("shared disk");
            disk_times.push(start.elapsed());
        }
        let nq = query_count as f64;
        println!(
            "historical fixture={fixture_mode} version=v1 budget={budget} independent_recall={:.4} shared_prepared_recall={:.4} independent_p50_ms={:.3} shared_prepared_p50_ms={:.3} shared_disk_p50_ms={:.3} independent_unique={}",
            independent_recall / nq,
            shared_recall / nq,
            ms(percentile(&mut independent_times, 50)),
            ms(percentile(&mut shared_times, 50)),
            ms(percentile(&mut disk_times, 50)),
            independent.unique_content_count()
        );
        let _ = fs::remove_dir_all(&scratch);
    }

    let report = out_dir.join(format!("{fixture_mode}-{rows}x{dimension}.txt"));
    fs::write(&report, query_rows.join("\n") + "\n").expect("write");
    println!("wrote {}", report.display());
}
