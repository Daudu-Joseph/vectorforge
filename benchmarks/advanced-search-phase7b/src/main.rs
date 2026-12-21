mod scalar;

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use scalar::{QjlIndex, ScalarIndex};
use turbovec::TurboQuantIndex;
use vectorforge::turbovec::{TurboVecConfig, TurboVecIndex, TurboVecVersionedIndex};
use vectorforge::{Collection, ContentId, Hit, LogicalRecord, Manifest, Metric, VersionStore};

const K: usize = 10;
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

fn unique_slots(collection: &Collection) -> (Vec<Vec<f32>>, HashMap<u64, usize>, Vec<Vec<u64>>) {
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
    let mut slot_to_ids = vec![Vec::new(); vectors.len()];
    for (id, slot) in &id_to_slot {
        slot_to_ids[*slot].push(*id);
    }
    (vectors, id_to_slot, slot_to_ids)
}

fn percentile(samples: &mut [Duration], pct: usize) -> Duration {
    if samples.is_empty() {
        return Duration::ZERO;
    }
    samples.sort_unstable();
    let rank = ((samples.len() * pct).div_ceil(100)).saturating_sub(1);
    samples[rank.min(samples.len() - 1)]
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn recall_ids(found: &[u64], truth: &[Hit]) -> f64 {
    let expected: HashSet<u64> = truth.iter().map(|hit| hit.id).collect();
    found.iter().filter(|id| expected.contains(id)).count() as f64 / K as f64
}

fn top_slots(scores: &[f32], budget: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    let budget = budget.min(order.len());
    if budget == 0 {
        return Vec::new();
    }
    order.select_nth_unstable_by(budget - 1, |a, b| {
        scores[*b]
            .total_cmp(&scores[*a])
            .then(a.cmp(b))
    });
    order.truncate(budget);
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
    order
}

fn rank_of(scores: &[f32], slot: usize) -> usize {
    let target = scores[slot];
    scores
        .iter()
        .enumerate()
        .filter(|(other, score)| {
            score.total_cmp(&target).is_gt() || (score.total_cmp(&target).is_eq() && *other < slot)
        })
        .count()
}

struct Report {
    name: String,
    encode_ms: f64,
    packed_bytes: usize,
    compressed_top10: f64,
    mean_rank: f64,
    p50_rank: usize,
    p95_rank: usize,
    max_rank: usize,
    mean_abs_err: f64,
    mean_bias: f64,
    score_var: f64,
    survival: Vec<(usize, f64)>,
    rerank: Vec<(usize, f64)>,
    scan_p50: f64,
    scan_p95: f64,
    scan_p99: f64,
}

fn evaluate_scores(
    name: &str,
    encode_ms: f64,
    packed_bytes: usize,
    queries: &[Vec<f32>],
    truth: &[Vec<Hit>],
    id_to_slot: &HashMap<u64, usize>,
    slot_to_ids: &[Vec<u64>],
    collection: &Collection,
    mut score_query: impl FnMut(&[f32]) -> Vec<f32>,
) -> Report {
    let mut compressed_top10 = 0.0;
    let mut ranks = Vec::new();
    let mut abs_err = 0.0;
    let mut bias = 0.0;
    let mut err_sq = 0.0;
    let mut err_n = 0.0f64;
    let mut survival_hits = vec![0usize; BUDGETS.len()];
    let mut rerank_hits = vec![0.0; BUDGETS.len()];
    let mut scan_times = Vec::new();

    for (qi, query) in queries.iter().enumerate() {
        let started = Instant::now();
        let scores = score_query(query);
        scan_times.push(started.elapsed());
        let top10 = top_slots(&scores, K);
        let mut found = Vec::new();
        for slot in &top10 {
            found.extend(slot_to_ids[*slot].iter().copied());
        }
        found.sort_unstable();
        found.dedup();
        // Compressed top-10 is over unique slots; map back through logical ids
        // by taking the first K logical hits after expanding ties by id.
        let mut logical: Vec<Hit> = top10
            .iter()
            .flat_map(|slot| {
                slot_to_ids[*slot].iter().copied().map(|id| Hit {
                    id,
                    score: f64::from(scores[*slot]),
                })
            })
            .collect();
        logical.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        logical.truncate(K);
        compressed_top10 += recall_ids(
            &logical.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            &truth[qi],
        );

        for hit in &truth[qi] {
            let slot = id_to_slot[&hit.id];
            let rank = rank_of(&scores, slot);
            ranks.push(rank);
            if let Some(vector) = collection.vector(hit.id) {
                let exact = vectorforge::dot(query, vector).expect("dot");
                let approx = f64::from(scores[slot]);
                let err = approx - exact;
                abs_err += err.abs();
                bias += err;
                err_sq += err * err;
                err_n += 1.0;
            }
            for (bi, budget) in BUDGETS.iter().enumerate() {
                if rank < *budget {
                    survival_hits[bi] += 1;
                }
            }
        }

        for (bi, budget) in BUDGETS.iter().enumerate() {
            let candidates = top_slots(&scores, *budget);
            let mut reranked: Vec<Hit> = candidates
                .iter()
                .flat_map(|slot| {
                    slot_to_ids[*slot].iter().copied().map(|id| Hit {
                        id,
                        score: vectorforge::dot(query, collection.vector(id).expect("vector"))
                            .expect("dot"),
                    })
                })
                .collect();
            reranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
            reranked.truncate(K);
            rerank_hits[bi] += recall_ids(
                &reranked.iter().map(|hit| hit.id).collect::<Vec<_>>(),
                &truth[qi],
            );
        }
        let _ = found;
    }

    ranks.sort_unstable();
    let nq = queries.len() as f64;
    let mean_rank = ranks.iter().map(|r| *r as f64).sum::<f64>() / ranks.len().max(1) as f64;
    let p50_rank = ranks[ranks.len() / 2];
    let p95_rank = ranks[((ranks.len() * 95).div_ceil(100)).saturating_sub(1).min(ranks.len() - 1)];
    let max_rank = *ranks.last().unwrap_or(&0);
    let mean = bias / err_n.max(1.0);
    Report {
        name: name.to_owned(),
        encode_ms,
        packed_bytes,
        compressed_top10: compressed_top10 / nq,
        mean_rank,
        p50_rank,
        p95_rank,
        max_rank,
        mean_abs_err: abs_err / err_n.max(1.0),
        mean_bias: mean,
        score_var: (err_sq / err_n.max(1.0)) - mean * mean,
        survival: BUDGETS
            .iter()
            .enumerate()
            .map(|(i, budget)| (*budget, survival_hits[i] as f64 / (nq * K as f64)))
            .collect(),
        rerank: BUDGETS
            .iter()
            .enumerate()
            .map(|(i, budget)| (*budget, rerank_hits[i] / nq))
            .collect(),
        scan_p50: ms(percentile(&mut scan_times, 50)),
        scan_p95: ms(percentile(&mut scan_times, 95)),
        scan_p99: ms(percentile(&mut scan_times, 99)),
    }
}

fn print_report(fixture: &str, report: &Report) {
    println!(
        "repr fixture={fixture} name={} encode_ms={:.1} packed_bytes={} compressed_top10={:.4} mean_rank={:.2} p50_rank={} p95_rank={} max_rank={} abs_err={:.6} bias={:.6} var={:.6} scan_p50_ms={:.3} scan_p95_ms={:.3} scan_p99_ms={:.3}",
        report.name,
        report.encode_ms,
        report.packed_bytes,
        report.compressed_top10,
        report.mean_rank,
        report.p50_rank,
        report.p95_rank,
        report.max_rank,
        report.mean_abs_err,
        report.mean_bias,
        report.score_var,
        report.scan_p50,
        report.scan_p95,
        report.scan_p99
    );
    for ((budget, survival), (_, rerank)) in report.survival.iter().zip(&report.rerank) {
        println!(
            "curve fixture={fixture} name={} budget={budget} survival={survival:.4} rerank_recall={rerank:.4}",
            report.name
        );
    }
}

fn unpack_tv4_code(row: &[u8], dim: usize, coord: usize) -> u8 {
    let bytes_per_plane = dim / 8;
    let byte = coord / 8;
    let bit = 7 - (coord % 8);
    let mut code = 0u8;
    for plane in 0..4 {
        let value = row[plane * bytes_per_plane + byte];
        code |= ((value >> bit) & 1) << plane;
    }
    code
}

fn tv4_f32_slot(
    packed: &[u8],
    scales: &[f32],
    centroids: &[f32],
    q_rot: &[f32],
    dim: usize,
    slot: usize,
) -> f32 {
    let row_bytes = dim / 2;
    let row = &packed[slot * row_bytes..(slot + 1) * row_bytes];
    let mut dot = 0.0f32;
    for (coord, q) in q_rot.iter().enumerate() {
        let code = unpack_tv4_code(row, dim, coord);
        dot += *q * centroids[code as usize];
    }
    scales[slot] * dot
}

fn tv4_f32_scores(
    index: &TurboQuantIndex,
    vectors: &[Vec<f32>],
    query: &[f32],
    rabitq: bool,
) -> Vec<f32> {
    let dim = vectors[0].len();
    let packed = index.packed_codes();
    let scales = index.scales();
    let (_, centroids) = index.codebook_for_write();
    let rotation = turbovec::rotation::Rotation::new(dim);
    let mut q_rot = query.to_vec();
    rotation.apply(&mut q_rot);
    let mut scores = vec![0.0f32; vectors.len()];
    for slot in 0..vectors.len() {
        if rabitq {
            scores[slot] = tv4_f32_slot(packed, scales, &centroids, &q_rot, dim, slot);
        } else {
            let row_bytes = dim / 2;
            let row = &packed[slot * row_bytes..(slot + 1) * row_bytes];
            let mut dot = 0.0f32;
            for (coord, q) in q_rot.iter().enumerate() {
                let code = unpack_tv4_code(row, dim, coord);
                dot += *q * centroids[code as usize];
            }
            let mut norm_sq = 0.0f32;
            for value in &vectors[slot] {
                norm_sq += *value * *value;
            }
            scores[slot] = norm_sq.sqrt() * dot;
        }
    }
    scores
}

fn debug_qjl(vectors: &[Vec<f32>], query: &[f32]) {
    let (index, _) = QjlIndex::encode(&vectors[..64.min(vectors.len())], 4);
    let (q_rot, q_proj) = index.prepare_query(query);
    let slot = 0usize;
    let dim = index.base.dim;
    let vector = &vectors[slot];
    let exact = vectorforge::dot(query, vector).expect("dot");
    let mut norm_sq = 0.0f32;
    for value in vector {
        norm_sq += *value * *value;
    }
    let norm = norm_sq.sqrt();
    let mut unit = vector.iter().map(|v| *v / norm).collect::<Vec<_>>();
    index.base.rotation.apply(&mut unit);
    let recon = &index.base.recon[slot * dim..(slot + 1) * dim];
    let mut mse = 0.0f32;
    let mut residual_true = 0.0f32;
    for d in 0..dim {
        mse += q_rot[d] * recon[d];
        residual_true += q_rot[d] * (unit[d] - recon[d]);
    }
    let qjl = index.score(&q_rot, &q_proj, slot);
    println!(
        "qjl_debug exact={exact:.6} recon={:.6} true_residual={:.6} qjl={qjl:.6} gamma={:.6} norm={norm:.6}",
        norm * mse,
        norm * residual_true,
        index.residual_norms[slot]
    );
}

fn retained_bytes_scalar(index: &ScalarIndex) -> usize {
    index.codes.len()
        + index.recon.len() * 4
        + index.scales.len() * 4
        + index.codebook.centroids.len() * 4
        + index.codebook.boundaries.len() * 4
}

fn measure_cost(
    fixture_mode: &str,
    unique: &[Vec<f32>],
    queries: &[Vec<f32>],
    slot_to_ids: &[Vec<u64>],
    collection: &Collection,
) {
    let (tv4, tv4_encode) = tv4_engine(unique);
    let (sq5, sq5_encode) = ScalarIndex::encode(unique, 5);
    let (sq8, sq8_encode) = ScalarIndex::encode(unique, 8);
    println!(
        "cost_encode fixture={fixture_mode} tv4_ms={tv4_encode:.1} sq5_ms={sq5_encode:.1} sq8_ms={sq8_encode:.1} tv4_packed={} sq5_packed={} sq8_packed={} sq5_retained={} sq8_retained={}",
        unique.len() * (unique[0].len() / 2) + unique.len() * 4,
        sq5.packed_bytes(),
        sq8.packed_bytes(),
        retained_bytes_scalar(&sq5),
        retained_bytes_scalar(&sq8)
    );

    for budget in [200usize, 500, 2_000] {
        let mut scan = Vec::new();
        let mut rerank = Vec::new();
        let mut total = Vec::new();
        for query in queries {
            let started = Instant::now();
            let result = tv4.search(query, budget.min(unique.len()));
            scan.push(started.elapsed());
            let rerank_started = Instant::now();
            let mut reranked: Vec<Hit> = result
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
            reranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
            reranked.truncate(K);
            rerank.push(rerank_started.elapsed());
            total.push(started.elapsed());
        }
        println!(
            "cost_tv4 fixture={fixture_mode} budget={budget} scan_p50_ms={:.3} scan_p95_ms={:.3} scan_p99_ms={:.3} rerank_p50_ms={:.3} rerank_p95_ms={:.3} rerank_p99_ms={:.3} total_p50_ms={:.3} total_p95_ms={:.3} total_p99_ms={:.3} qps_p50={:.2}",
            ms(percentile(&mut scan, 50)),
            ms(percentile(&mut scan, 95)),
            ms(percentile(&mut scan, 99)),
            ms(percentile(&mut rerank, 50)),
            ms(percentile(&mut rerank, 95)),
            ms(percentile(&mut rerank, 99)),
            ms(percentile(&mut total, 50)),
            ms(percentile(&mut total, 95)),
            ms(percentile(&mut total, 99)),
            1_000.0 / ms(percentile(&mut total, 50)).max(1e-9)
        );
    }

    for (name, index) in [("sq5", &sq5), ("sq8", &sq8)] {
        for budget in [200usize, 500, 2_000] {
            let mut scan = Vec::new();
            let mut rerank = Vec::new();
            let mut total = Vec::new();
            for query in queries {
                let started = Instant::now();
                let q_rot = index.rotate_query(query);
                let scores = index.score_all(&q_rot);
                let candidates = top_slots(&scores, budget.min(unique.len()));
                scan.push(started.elapsed());
                let rerank_started = Instant::now();
                let mut reranked: Vec<Hit> = candidates
                    .iter()
                    .flat_map(|slot| {
                        slot_to_ids[*slot].iter().copied().map(|id| Hit {
                            id,
                            score: vectorforge::dot(query, collection.vector(id).expect("vector"))
                                .expect("dot"),
                        })
                    })
                    .collect();
                reranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
                reranked.truncate(K);
                rerank.push(rerank_started.elapsed());
                total.push(started.elapsed());
            }
            println!(
                "cost_{name} fixture={fixture_mode} budget={budget} scan_p50_ms={:.3} scan_p95_ms={:.3} scan_p99_ms={:.3} rerank_p50_ms={:.3} rerank_p95_ms={:.3} rerank_p99_ms={:.3} total_p50_ms={:.3} total_p95_ms={:.3} total_p99_ms={:.3} qps_p50={:.2}",
                ms(percentile(&mut scan, 50)),
                ms(percentile(&mut scan, 95)),
                ms(percentile(&mut scan, 99)),
                ms(percentile(&mut rerank, 50)),
                ms(percentile(&mut rerank, 95)),
                ms(percentile(&mut rerank, 99)),
                ms(percentile(&mut total, 50)),
                ms(percentile(&mut total, 95)),
                ms(percentile(&mut total, 99)),
                1_000.0 / ms(percentile(&mut total, 50)).max(1e-9)
            );
        }
    }
}

fn tv4_engine(vectors: &[Vec<f32>]) -> (TurboQuantIndex, f64) {
    let started = Instant::now();
    let dim = vectors[0].len();
    let mut index = TurboQuantIndex::new(dim, 4).expect("index");
    let mut flat = Vec::with_capacity(vectors.len() * dim);
    for vector in vectors {
        flat.extend_from_slice(vector);
    }
    index.add_2d(&flat, dim).expect("add");
    index.prepare();
    (index, started.elapsed().as_secs_f64() * 1_000.0)
}

fn changed_rows(rows: &[Vec<f32>], version: usize, replacement_percent: usize) -> Vec<Vec<f32>> {
    let period = 100 / replacement_percent;
    rows.iter()
        .enumerate()
        .map(|(id, row)| {
            let mut row = row.clone();
            if id % period <= version {
                row[0] += 0.25 + version as f32 * 0.01;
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
    let rows = env_usize("PHASE7B_ROWS", 4_096);
    let dimension = env_usize("PHASE7B_DIM", 768);
    let held_out = env_usize("PHASE7B_QUERIES", 16);
    let calibrate_n = env_usize("PHASE7B_CAL_QUERIES", 8);
    let fixture_mode = env::var("PHASE7B_FIXTURE").unwrap_or_else(|_| "clustered".to_owned());
    let historical = env::var("PHASE7B_HISTORICAL").ok().as_deref() == Some("1");
    let refine = env::var("PHASE7B_REFINE").ok().as_deref() == Some("1");
    let skip_qjl = env::var("PHASE7B_SKIP_QJL").ok().as_deref() == Some("1");
    let out_dir = env::var_os("PHASE7B_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("vectorforge-phase7b"));
    fs::create_dir_all(&out_dir).expect("out");

    let base_rows = fixture(
        rows,
        dimension,
        0x24_8b_u64 + rows as u64 + dimension as u64,
        &fixture_mode,
    );
    let query_mode = if fixture_mode == "duplicates" {
        "spread"
    } else {
        fixture_mode.as_str()
    };
    let held_queries = fixture(
        held_out,
        dimension,
        0x51_9d_u64 + rows as u64 + dimension as u64,
        query_mode,
    );
    let cal_queries = fixture(
        calibrate_n,
        dimension,
        0xC1_u64 + rows as u64 + dimension as u64,
        query_mode,
    );
    let collection = collection(&base_rows);
    let (unique, id_to_slot, slot_to_ids) = unique_slots(&collection);
    let truth = held_queries
        .iter()
        .map(|query| collection.search(query, K).expect("exact"))
        .collect::<Vec<_>>();
    let cal_truth = cal_queries
        .iter()
        .map(|query| collection.search(query, K).expect("exact"))
        .collect::<Vec<_>>();

    println!(
        "setup fixture={fixture_mode} rows={rows} unique={} dim={dimension} held_out={held_out} calibration={calibrate_n}",
        unique.len()
    );
    if env::var("PHASE7B_QJL_DEBUG").ok().as_deref() == Some("1") {
        debug_qjl(&unique, &held_queries[0]);
        return;
    }
    if env::var("PHASE7B_COST").ok().as_deref() == Some("1") {
        measure_cost(
            &fixture_mode,
            &unique,
            &held_queries,
            &slot_to_ids,
            &collection,
        );
        return;
    }

    let (tv4, tv4_encode) = tv4_engine(&unique);
    let tv4_bytes = unique.len() * (dimension / 2) + unique.len() * 4;
    let tv4_report = evaluate_scores(
        "tv4",
        tv4_encode,
        tv4_bytes,
        &held_queries,
        &truth,
        &id_to_slot,
        &slot_to_ids,
        &collection,
        |query| {
            let result = tv4.search(query, unique.len());
            let mut scores = vec![f32::NEG_INFINITY; unique.len()];
            for (score, slot) in result.scores.iter().zip(&result.indices) {
                if *slot >= 0 {
                    scores[*slot as usize] = *score;
                }
            }
            scores
        },
    );
    print_report(&fixture_mode, &tv4_report);

    let tv4_f32 = evaluate_scores(
        "tv4f32",
        tv4_encode,
        tv4_bytes,
        &held_queries,
        &truth,
        &id_to_slot,
        &slot_to_ids,
        &collection,
        |query| tv4_f32_scores(&tv4, &unique, query, true),
    );
    print_report(&fixture_mode, &tv4_f32);

    let tv4_recon = evaluate_scores(
        "tv4recon",
        tv4_encode,
        tv4_bytes,
        &held_queries,
        &truth,
        &id_to_slot,
        &slot_to_ids,
        &collection,
        |query| tv4_f32_scores(&tv4, &unique, query, false),
    );
    print_report(&fixture_mode, &tv4_recon);

    let mut reports = vec![tv4_report, tv4_f32, tv4_recon];
    for bits in [4usize, 5, 6, 8] {
        let (index, encode_ms) = ScalarIndex::encode(&unique, bits);
        let report = evaluate_scores(
            &format!("sq{bits}"),
            encode_ms,
            index.packed_bytes(),
            &held_queries,
            &truth,
            &id_to_slot,
            &slot_to_ids,
            &collection,
            |query| {
                let q_rot = index.rotate_query(query);
                index.score_all(&q_rot)
            },
        );
        print_report(&fixture_mode, &report);
        reports.push(report);
    }

    for base_bits in [3usize, 4] {
        if skip_qjl {
            break;
        }
        let (index, encode_ms) = QjlIndex::encode(&unique, base_bits);
        let report = evaluate_scores(
            &format!("qjl{base_bits}"),
            encode_ms,
            index.packed_bytes(),
            &held_queries,
            &truth,
            &id_to_slot,
            &slot_to_ids,
            &collection,
            |query| {
                let (q_rot, q_proj) = index.prepare_query(query);
                index.score_all(&q_rot, &q_proj)
            },
        );
        print_report(&fixture_mode, &report);
        reports.push(report);
    }

    if refine {
        let mut cal_best = (2_000usize, 0.0f64);
        for shortlist in [200usize, 500, 1_000, 2_000, 5_000] {
            let mut recall = 0.0;
            for (qi, query) in cal_queries.iter().enumerate() {
                let first = tv4.search(query, shortlist.min(unique.len()));
                let packed = tv4.packed_codes();
                let scales = tv4.scales();
                let (_, centroids) = tv4.codebook_for_write();
                let rotation = turbovec::rotation::Rotation::new(dimension);
                let mut q_rot = query.to_vec();
                rotation.apply(&mut q_rot);
                let mut refined: Vec<(usize, f32)> = first
                    .indices
                    .iter()
                    .filter(|slot| **slot >= 0)
                    .map(|slot| {
                        (
                            *slot as usize,
                            tv4_f32_slot(packed, scales, &centroids, &q_rot, dimension, *slot as usize),
                        )
                    })
                    .collect();
                refined.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                refined.truncate(500.min(refined.len()));
                let mut reranked: Vec<Hit> = refined
                    .iter()
                    .flat_map(|(slot, _)| {
                        slot_to_ids[*slot].iter().copied().map(|id| Hit {
                            id,
                            score: vectorforge::dot(query, collection.vector(id).expect("v"))
                                .expect("dot"),
                        })
                    })
                    .collect();
                reranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
                reranked.truncate(K);
                recall += recall_ids(
                    &reranked.iter().map(|h| h.id).collect::<Vec<_>>(),
                    &cal_truth[qi],
                );
            }
            recall /= cal_queries.len() as f64;
            println!(
                "refine_cal fixture={fixture_mode} shortlist={shortlist} budget=500 recall={recall:.4}"
            );
            if recall > cal_best.1 {
                cal_best = (shortlist, recall);
            }
        }
        let shortlist = cal_best.0;
        let mut recall200 = 0.0;
        let mut recall500 = 0.0;
        let mut times = Vec::new();
        let mut simd_times = Vec::new();
        for (qi, query) in held_queries.iter().enumerate() {
            let started = Instant::now();
            let first = tv4.search(query, shortlist.min(unique.len()));
            let packed = tv4.packed_codes();
            let scales = tv4.scales();
            let (_, centroids) = tv4.codebook_for_write();
            let rotation = turbovec::rotation::Rotation::new(dimension);
            let mut q_rot = query.to_vec();
            rotation.apply(&mut q_rot);
            let mut refined: Vec<(usize, f32)> = first
                .indices
                .iter()
                .filter(|slot| **slot >= 0)
                .map(|slot| {
                    (
                        *slot as usize,
                        tv4_f32_slot(packed, scales, &centroids, &q_rot, dimension, *slot as usize),
                    )
                })
                .collect();
            refined.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let mut take = |budget: usize| {
                let mut reranked: Vec<Hit> = refined
                    .iter()
                    .take(budget)
                    .flat_map(|(slot, _)| {
                        slot_to_ids[*slot].iter().copied().map(|id| Hit {
                            id,
                            score: vectorforge::dot(query, collection.vector(id).expect("v"))
                                .expect("dot"),
                        })
                    })
                    .collect();
                reranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
                reranked.truncate(K);
                recall_ids(
                    &reranked.iter().map(|h| h.id).collect::<Vec<_>>(),
                    &truth[qi],
                )
            };
            recall200 += take(200);
            recall500 += take(500);
            times.push(started.elapsed());

            let started = Instant::now();
            let _ = tv4.search(query, 500);
            simd_times.push(started.elapsed());
        }
        println!(
            "refine_held fixture={fixture_mode} shortlist={shortlist} recall200={:.4} recall500={:.4} refine_p50_ms={:.3} simd500_p50_ms={:.3}",
            recall200 / held_queries.len() as f64,
            recall500 / held_queries.len() as f64,
            ms(percentile(&mut times, 50)),
            ms(percentile(&mut simd_times, 50))
        );
    }

    if historical {
        let scratch = out_dir.join(format!("hist-{}-{}", fixture_mode, std::process::id()));
        let _ = fs::remove_dir_all(&scratch);
        fs::create_dir_all(&scratch).expect("scratch");
        let mut store = VersionStore::open(&scratch, dimension).expect("store");
        let v1 = changed_rows(&base_rows, 0, 5);
        publish(&mut store, "v0", &base_rows);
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
        let v1_truth: Vec<Vec<Hit>> = held_queries
            .iter()
            .map(|query| prepared.search(query, K).expect("exact"))
            .collect();
        let (unique_v1, id_to_slot_v1, slot_to_ids_v1) = unique_slots(&prepared);
        let (sq8, _) = ScalarIndex::encode(&unique_v1, 8);
        let mut independent_recall = 0.0;
        let mut shared_recall = 0.0;
        let mut sq8_recall = 0.0;
        for (qi, query) in held_queries.iter().enumerate() {
            let hits = independent
                .search(
                    &prepared,
                    query,
                    K,
                    TurboVecConfig::new(500).expect("budget"),
                )
                .expect("independent");
            independent_recall += recall_ids(
                &hits.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
                &v1_truth[qi],
            );
            let hits = shared
                .search_prepared(
                    &prepared,
                    "v1",
                    query,
                    K,
                    TurboVecConfig::new(500).expect("budget"),
                )
                .expect("shared");
            shared_recall += recall_ids(
                &hits.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
                &v1_truth[qi],
            );
            let q = sq8.rotate_query(query);
            let scores = sq8.score_all(&q);
            let cand = top_slots(&scores, 500.min(unique_v1.len()));
            let mut reranked: Vec<Hit> = cand
                .iter()
                .flat_map(|slot| {
                    slot_to_ids_v1[*slot].iter().copied().map(|id| Hit {
                        id,
                        score: vectorforge::dot(query, prepared.vector(id).expect("v")).expect("dot"),
                    })
                })
                .collect();
            reranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
            reranked.truncate(K);
            sq8_recall += recall_ids(
                &reranked.iter().map(|h| h.id).collect::<Vec<_>>(),
                &v1_truth[qi],
            );
            let _ = id_to_slot_v1;
        }
        let nq = held_queries.len() as f64;
        println!(
            "historical fixture={fixture_mode} independent_tv4_b500={:.4} shared_tv4_b500={:.4} independent_sq8_b500={:.4}",
            independent_recall / nq,
            shared_recall / nq,
            sq8_recall / nq
        );
        let _ = fs::remove_dir_all(&scratch);
    }

    let summary = out_dir.join(format!("{fixture_mode}-{rows}x{dimension}.txt"));
    let mut lines = Vec::new();
    for report in &reports {
        lines.push(format!(
            "{} top10={:.4} mean_rank={:.2} max_rank={} bytes={}",
            report.name, report.compressed_top10, report.mean_rank, report.max_rank, report.packed_bytes
        ));
    }
    fs::write(summary, lines.join("\n") + "\n").expect("write");
}
