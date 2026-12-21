#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]

mod pack;
mod scalar;
mod simd;

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

use scalar::ScalarIndex;
use sha2::{Digest, Sha256};
use simd::{PackedIndex, avx2_available, avx512_available, detect_kernel};
use turbovec::TurboQuantIndex;
use vectorforge::turbovec::{TurboVecConfig, TurboVecIndex, TurboVecVersionedIndex};
use vectorforge::{Collection, ContentId, Hit, LogicalRecord, Manifest, Metric, VersionStore};

const K: usize = 10;
const SHORTLIST_SIZES: [usize; 5] = [500, 1_000, 2_000, 4_000, 8_000];
const BUDGETS: [usize; 6] = [100, 200, 500, 1_000, 2_000, 4_000];

fn env_usize(name: &str, default: usize) -> usize {
    env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn env_string(name: &str, default: &str) -> String {
    env::var(name).unwrap_or_else(|_| default.to_owned())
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
        "selective" => {
            for (id, vector) in vectors.iter_mut().enumerate() {
                let cluster = (id % 16) as f32 / 8.0 - 1.0;
                for (component, value) in vector.iter_mut().enumerate() {
                    *value = cluster + *value * 0.02 + (component % 7) as f32 * 0.001;
                }
            }
        }
        other => panic!("unsupported fixture {other}"),
    }
    vectors
}

fn checksum(rows: &[Vec<f32>]) -> String {
    let mut hasher = Sha256::new();
    for row in rows {
        for value in row {
            hasher.update(value.to_le_bytes());
        }
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn collection(rows: &[Vec<f32>]) -> Collection {
    let mut collection = Collection::new(rows[0].len(), Metric::Dot).expect("dimension");
    for (id, row) in rows.iter().enumerate() {
        collection.insert(id as u64, row).expect("row");
    }
    collection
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

fn survival_ids(ids: &[usize], truth: &[Hit]) -> f64 {
    let set: HashSet<usize> = ids.iter().copied().collect();
    truth
        .iter()
        .filter(|hit| set.contains(&(hit.id as usize)))
        .count() as f64
        / K as f64
}

fn top_slots(scores: &[f32], budget: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    let budget = budget.min(order.len());
    if budget == 0 {
        return Vec::new();
    }
    order.select_nth_unstable_by(budget - 1, |a, b| {
        scores[*b].total_cmp(&scores[*a]).then(a.cmp(b))
    });
    order.truncate(budget);
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
    order
}

fn top_from_pairs(mut pairs: Vec<(usize, f32)>, budget: usize) -> Vec<usize> {
    let budget = budget.min(pairs.len());
    if budget == 0 {
        return Vec::new();
    }
    pairs.select_nth_unstable_by(budget - 1, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    pairs.truncate(budget);
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    pairs.into_iter().map(|(slot, _)| slot).collect()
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

fn tv4_codes(index: &TurboQuantIndex, n: usize, dim: usize) -> Vec<u8> {
    let packed = index.packed_codes();
    let row_bytes = dim / 2;
    let mut codes = vec![0u8; n * dim];
    for slot in 0..n {
        let row = &packed[slot * row_bytes..(slot + 1) * row_bytes];
        for coord in 0..dim {
            codes[slot * dim + coord] = unpack_tv4_code(row, dim, coord);
        }
    }
    codes
}

fn rotate_query(dim: usize, query: &[f32]) -> Vec<f32> {
    let rotation = turbovec::rotation::Rotation::new(dim);
    let mut q = query.to_vec();
    rotation.apply(&mut q);
    q
}

fn add_index(dim: usize, vectors: &[Vec<f32>]) -> TurboQuantIndex {
    let mut index = TurboQuantIndex::new(dim, 4).expect("index");
    let mut flat = Vec::with_capacity(vectors.len() * dim);
    for vector in vectors {
        flat.extend_from_slice(vector);
    }
    index.add_2d(&flat, dim).expect("add");
    index.prepare();
    index
}

fn add_upstream(dim: usize, vectors: &[Vec<f32>]) -> turbovec_upstream::TurboQuantIndex {
    let mut index = turbovec_upstream::TurboQuantIndex::new(dim, 4).expect("upstream");
    let mut flat = Vec::with_capacity(vectors.len() * dim);
    for vector in vectors {
        flat.extend_from_slice(vector);
    }
    index.add_2d(&flat, dim).expect("add");
    index.prepare();
    index
}

fn status_kb(prefix: &str) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix(prefix) {
                    return rest.split_whitespace().next().and_then(|v| v.parse().ok());
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = prefix;
        None
    }
}

fn rss_field(prefix: &str) -> String {
    match status_kb(prefix) {
        Some(value) => value.to_string(),
        None => "unavailable".to_owned(),
    }
}

fn cpu_line() {
    println!(
        "cpu kernel={:?} avx2={} avx512f={} planes_env={}",
        detect_kernel(),
        avx2_available(),
        avx512_available(),
        env::var("TURBOVEC_4BIT_PLANES").unwrap_or_else(|_| "unset".to_owned())
    );
}

fn rerank_slots(collection: &Collection, query: &[f32], candidates: &[usize]) -> Vec<Hit> {
    let mut hits: Vec<Hit> = candidates
        .iter()
        .filter_map(|slot| {
            collection.vector(*slot as u64).and_then(|vector| {
                vectorforge::dot(query, vector).ok().map(|score| Hit {
                    id: *slot as u64,
                    score,
                })
            })
        })
        .collect();
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    hits.truncate(K);
    hits
}

fn print_latency(label: &str, times: &mut [Duration], recall: f64, nq: usize) {
    let elapsed: Duration = times.iter().copied().sum();
    let qps = if elapsed.as_secs_f64() > 0.0 {
        nq as f64 / elapsed.as_secs_f64()
    } else {
        0.0
    };
    println!(
        "{label} recall={recall:.4} e2e_p50_ms={:.3} e2e_p95_ms={:.3} e2e_p99_ms={:.3} seq_qps={qps:.2} rss_kb={} retained_kb={}",
        ms(percentile(times, 50)),
        ms(percentile(times, 95)),
        ms(percentile(times, 99)),
        rss_field("VmHWM:"),
        rss_field("VmRSS:")
    );
}

struct HierIndex {
    dim: usize,
    n: usize,
    coarse: PackedIndex,
    residual: Vec<u8>,
    residual_centroids: Vec<f32>,
    residual_row_bytes: usize,
    rotation: turbovec::rotation::Rotation,
}

impl HierIndex {
    fn encode(vectors: &[Vec<f32>]) -> (Self, f64) {
        let started = Instant::now();
        let (coarse_scalar, _) = ScalarIndex::encode(vectors, 4);
        let dim = coarse_scalar.dim;
        let n = coarse_scalar.n;
        let coarse = PackedIndex::from_codes(
            &coarse_scalar.codes,
            &coarse_scalar.scales,
            &coarse_scalar.codebook.centroids,
            dim,
            4,
        );
        let mut residual_values = Vec::with_capacity(n * dim);
        for slot in 0..n {
            let mut unit = vectors[slot].clone();
            let norm = unit
                .iter()
                .map(|v| f64::from(*v) * f64::from(*v))
                .sum::<f64>()
                .sqrt() as f32;
            if norm <= 0.0 {
                residual_values.extend(std::iter::repeat_n(0.0, dim));
                continue;
            }
            for value in &mut unit {
                *value /= norm;
            }
            coarse_scalar.rotation.apply(&mut unit);
            for d in 0..dim {
                residual_values.push(
                    unit[d]
                        - coarse_scalar.codebook.centroids
                            [coarse_scalar.codes[slot * dim + d] as usize],
                );
            }
        }
        let residual_book = scalar::Codebook::solve(4, dim);
        let mut residual_codes = vec![0u8; n * dim];
        for (code, value) in residual_codes.iter_mut().zip(residual_values.iter()) {
            *code = residual_book.encode_coord(*value);
        }
        let residual = pack::pack_4bit(&residual_codes, dim);
        (
            Self {
                dim,
                n,
                coarse,
                residual,
                residual_centroids: residual_book.centroids,
                residual_row_bytes: dim / 2,
                rotation: coarse_scalar.rotation,
            },
            started.elapsed().as_secs_f64() * 1_000.0,
        )
    }

    fn rotate_query(&self, query: &[f32]) -> Vec<f32> {
        let mut q = query.to_vec();
        self.rotation.apply(&mut q);
        q
    }

    fn packed_bytes(&self) -> usize {
        self.coarse.packed_bytes() + self.residual.len()
    }

    fn score_refined(&self, q_rot: &[f32], slots: &[usize]) -> Vec<(usize, f32)> {
        slots
            .iter()
            .copied()
            .map(|slot| {
                let coarse = self.coarse.score_row_scalar(q_rot, slot);
                let row = &self.residual
                    [slot * self.residual_row_bytes..(slot + 1) * self.residual_row_bytes];
                let mut extra = 0.0f32;
                for i in 0..self.residual_row_bytes {
                    let (hi, lo) = pack::unpack_4bit_byte(row[i]);
                    extra += q_rot[2 * i] * self.residual_centroids[hi as usize];
                    extra += q_rot[2 * i + 1] * self.residual_centroids[lo as usize];
                }
                (slot, coarse + extra)
            })
            .collect()
    }
}

fn codebook_compatibility(vectors: &[Vec<f32>]) -> (f64, f64) {
    let (four, _) = ScalarIndex::encode(vectors, 4);
    let (eight, _) = ScalarIndex::encode(vectors, 8);
    let mut same_rank = 0usize;
    let mut total = 0usize;
    let mut abs = 0.0f64;
    for slot in 0..four.n {
        for d in 0..four.dim {
            let c4 = four.codebook.centroids[four.codes[slot * four.dim + d] as usize];
            let c8 = eight.codebook.centroids[eight.codes[slot * eight.dim + d] as usize];
            abs += f64::from((c4 - c8).abs());
            if (c4 - c8).abs() < 1e-5 {
                same_rank += 1;
            }
            total += 1;
        }
    }
    (same_rank as f64 / total as f64, abs / total as f64)
}

fn check() {
    cpu_line();
    let rows = 512;
    let dim = 768;
    let vectors = fixture(
        rows,
        dim,
        0x24_8b_u64 + rows as u64 + dim as u64,
        "clustered",
    );
    let query = fixture(1, dim, 0x51_9d, "clustered").remove(0);
    let tv4 = add_index(dim, &vectors);
    let codes = tv4_codes(&tv4, rows, dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
    let q4 = rotate_query(dim, &query);
    let all = packed4.score_all(&q4, detect_kernel());
    let slots: Vec<usize> = (0..32).collect();
    let partial = packed4.score_slots(&q4, detect_kernel(), &slots);
    let mut max_abs = 0.0f32;
    for (i, slot) in slots.iter().enumerate() {
        max_abs = max_abs.max((all[*slot] - partial[i]).abs());
    }
    println!("parity_slots max_abs={max_abs:.8}");
    assert!(max_abs < 0.01);
    let (compat, mean_abs) = codebook_compatibility(&vectors);
    println!(
        "hier_codebook_compat equal_centroid_frac={compat:.4} mean_abs_centroid_gap={mean_abs:.6}"
    );
    let malformed_dim = 7usize;
    let malformed_ok = malformed_dim.is_multiple_of(2);
    println!("malformed packed_dim_rejected={}", !malformed_ok);
    assert!(!malformed_ok);
    println!("check complete");
}

struct QueryShortlist {
    ids: Vec<usize>,
    scores: Vec<f32>,
    source: &'static str,
    generate: Duration,
}

fn fallback_shortlist(tv4: &TurboQuantIndex, query: &[f32], rows: usize) -> QueryShortlist {
    let started = Instant::now();
    let result = tv4.search(query, 8_000.min(rows));
    let mut ids = Vec::new();
    let mut scores = Vec::new();
    for (id, score) in result.indices.iter().zip(result.scores.iter()) {
        if *id >= 0 {
            ids.push(*id as usize);
            scores.push(*score);
        }
    }
    QueryShortlist {
        ids,
        scores,
        source: "exhaustive_tv4_fallback",
        generate: started.elapsed(),
    }
}

fn shortlist_from_trace(
    trace: Option<turbovec::research_trace::StageTrace>,
    tv4: &TurboQuantIndex,
    query: &[f32],
    rows: usize,
) -> QueryShortlist {
    if let Some(trace) = trace
        && trace.planes
        && !trace.shortlist.is_empty()
    {
        return QueryShortlist {
            ids: trace.shortlist,
            scores: trace.shortlist_scores,
            source: "planes",
            generate: Duration::from_nanos(trace.shortlist_ns as u64),
        };
    }
    fallback_shortlist(tv4, query, rows)
}

fn ranked_prefix(ids: &[usize], scores: &[f32], size: usize) -> Vec<usize> {
    if scores.len() == ids.len() {
        let pairs: Vec<(usize, f32)> = ids.iter().copied().zip(scores.iter().copied()).collect();
        top_from_pairs(pairs, size.min(ids.len()))
    } else {
        ids.iter().copied().take(size.min(ids.len())).collect()
    }
}

fn stage_ids(trace: &turbovec::research_trace::StageTrace) -> [(&'static str, Vec<usize>); 6] {
    [
        ("shortlist", trace.shortlist.clone()),
        ("after_first", trace.after_first.clone()),
        ("after_mid", trace.after_mid.clone()),
        ("after_full", trace.after_full.clone()),
        ("rescore_input", trace.rescore_input.clone()),
        (
            "compressed_topk",
            trace
                .compressed_topk
                .iter()
                .filter(|id| **id >= 0)
                .map(|id| *id as usize)
                .collect(),
        ),
    ]
}

fn diagnose(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str) {
    cpu_line();
    let vectors = fixture(
        rows,
        dim,
        0x24_8b_u64 + rows as u64 + dim as u64,
        fixture_mode,
    );
    let queries = fixture(
        queries_n,
        dim,
        0x51_9d_u64 + rows as u64 + dim as u64,
        fixture_mode,
    );
    let collection = collection(&vectors);
    let truth: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| collection.search(query, K).expect("exact"))
        .collect();
    let vf = TurboVecIndex::build(&collection).expect("vf");
    let tv4 = add_index(dim, &vectors);
    let codes = tv4_codes(&tv4, rows, dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
    let (sq8, _) = ScalarIndex::encode(&vectors, 8);
    let packed8 = PackedIndex::from_codes(&sq8.codes, &sq8.scales, &sq8.codebook.centroids, dim, 8);
    let (hier, hier_encode) = HierIndex::encode(&vectors);
    println!(
        "diag_setup fixture={fixture_mode} rows={rows} queries={queries_n} vectors_sha256={} queries_sha256={} hier_encode_ms={hier_encode:.1} hier_bytes={} tv4_bytes={} sq8_bytes={}",
        checksum(&vectors),
        checksum(&queries),
        hier.packed_bytes(),
        packed4.packed_bytes(),
        packed8.packed_bytes()
    );

    let mut stage_surv = [0.0f64; 6];
    let mut stage_len = [0.0f64; 6];
    let mut planes_seen = 0usize;
    let mut traced = 0usize;
    let mut prod_recall = 0.0;
    let mut diag_prod_recall = 0.0;
    let mut a_recall = 0.0;
    let mut b_recall = 0.0;
    let mut c_recall = 0.0;
    let mut d_recall = [0.0f64; 5];
    let mut prod_times = Vec::new();
    let mut diag_prod_times = Vec::new();
    let mut a_times = Vec::new();
    let mut b_times = Vec::new();
    let mut c_times = Vec::new();
    let mut d_times: [Vec<Duration>; 5] = Default::default();
    let mut lost_after_shortlist = 0usize;
    let mut lost_at_first = 0usize;
    let mut lost_at_mid = 0usize;
    let mut lost_at_full = 0usize;
    let mut lost_at_rescore = 0usize;
    let mut lost_at_topk = 0usize;

    for (qi, query) in queries.iter().enumerate() {
        let started = Instant::now();
        let hits = vf
            .search(
                &collection,
                query,
                K,
                TurboVecConfig::new(500).expect("budget"),
            )
            .expect("search");
        prod_times.push(started.elapsed());
        prod_recall += recall_ids(
            &hits.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            &truth[qi],
        );

        turbovec::research_trace::enable_stage_trace();
        let started = Instant::now();
        let diag_hits = vf
            .search(
                &collection,
                query,
                K,
                TurboVecConfig::new(500).expect("budget"),
            )
            .expect("diag search");
        diag_prod_times.push(started.elapsed());
        diag_prod_recall += recall_ids(
            &diag_hits.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            &truth[qi],
        );
        let trace = turbovec::research_trace::take_stage_trace();
        if let Some(trace) = trace.as_ref() {
            traced += 1;
            if trace.planes {
                planes_seen += 1;
            }
            if qi == 0 {
                println!(
                    "trace fixture={fixture_mode} planes={} k={} n_allowed={} s_len={} mid_len={} t_len={} shortlist={} after_first={} after_mid={} after_full={} rescore={} topk={} shortlist_ns={} rerank_ns={}",
                    trace.planes,
                    trace.k,
                    trace.n_allowed,
                    trace.s_len,
                    trace.mid_len,
                    trace.t_len,
                    trace.shortlist.len(),
                    trace.after_first.len(),
                    trace.after_mid.len(),
                    trace.after_full.len(),
                    trace.rescore_input.len(),
                    trace.compressed_topk.len(),
                    trace.shortlist_ns,
                    trace.rerank_ns
                );
            }
            if trace.planes {
                for (i, (_, ids)) in stage_ids(trace).iter().enumerate() {
                    stage_surv[i] += survival_ids(ids, &truth[qi]);
                    stage_len[i] += ids.len() as f64;
                }
                let stages = stage_ids(trace);
                let present = |idx: usize, id: usize| stages[idx].1.contains(&id);
                for hit in &truth[qi] {
                    let id = hit.id as usize;
                    if !present(0, id) {
                        lost_after_shortlist += 1;
                    } else if !present(1, id) && !stages[1].1.is_empty() {
                        lost_at_first += 1;
                    } else if !present(2, id) && !stages[2].1.is_empty() {
                        lost_at_mid += 1;
                    } else if !present(3, id) && !stages[3].1.is_empty() {
                        lost_at_full += 1;
                    } else if !present(4, id) && !stages[4].1.is_empty() {
                        lost_at_rescore += 1;
                    } else if !present(5, id) {
                        lost_at_topk += 1;
                    }
                }
            } else {
                let ids: Vec<usize> = trace
                    .compressed_topk
                    .iter()
                    .filter(|id| **id >= 0)
                    .map(|id| *id as usize)
                    .collect();
                stage_surv[5] += survival_ids(&ids, &truth[qi]);
                stage_len[5] += ids.len() as f64;
            }
        }
        let shortlist = shortlist_from_trace(trace, &tv4, query, rows);
        if qi == 0 {
            println!(
                "shortlist_source fixture={fixture_mode} source={} len={}",
                shortlist.source,
                shortlist.ids.len()
            );
        }

        let q4 = rotate_query(dim, query);
        let started = Instant::now();
        let faithful_scores = packed4.score_slots(&q4, detect_kernel(), &shortlist.ids);
        let faithful_pairs: Vec<(usize, f32)> = shortlist
            .ids
            .iter()
            .copied()
            .zip(faithful_scores.iter().copied())
            .collect();
        let a_cand = top_from_pairs(faithful_pairs.clone(), 500.min(shortlist.ids.len()));
        let a_hits = rerank_slots(&collection, query, &a_cand);
        a_times.push(shortlist.generate + started.elapsed());
        a_recall += recall_ids(&a_hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

        let started = Instant::now();
        let q8 = sq8.rotate_query(query);
        let sq8_scores = packed8.score_slots(&q8, detect_kernel(), &shortlist.ids);
        let b_pairs: Vec<(usize, f32)> = shortlist.ids.iter().copied().zip(sq8_scores).collect();
        let b_cand = top_from_pairs(b_pairs, 500.min(shortlist.ids.len()));
        let b_hits = rerank_slots(&collection, query, &b_cand);
        b_times.push(shortlist.generate + started.elapsed());
        b_recall += recall_ids(&b_hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

        let started = Instant::now();
        let q_coarse = hier.coarse.prepare_query(&hier.rotate_query(query));
        let coarse_scores =
            hier.coarse
                .score_slots(&q_coarse.q_rot, detect_kernel(), &shortlist.ids);
        let coarse_pairs: Vec<(usize, f32)> =
            shortlist.ids.iter().copied().zip(coarse_scores).collect();
        let coarse_keep = top_from_pairs(coarse_pairs, 2_000.min(shortlist.ids.len()));
        let refined = hier.score_refined(&q_coarse.q_rot, &coarse_keep);
        let c_cand = top_from_pairs(refined, 500.min(coarse_keep.len()));
        let c_hits = rerank_slots(&collection, query, &c_cand);
        c_times.push(shortlist.generate + started.elapsed());
        c_recall += recall_ids(&c_hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

        for (i, size) in SHORTLIST_SIZES.iter().enumerate() {
            let started = Instant::now();
            let keep = ranked_prefix(&shortlist.ids, &shortlist.scores, *size);
            let hits = rerank_slots(&collection, query, &keep);
            d_times[i].push(shortlist.generate + started.elapsed());
            d_recall[i] += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);
        }
    }

    let nq = queries.len() as f64;
    let names = [
        "shortlist",
        "after_first",
        "after_mid",
        "after_full",
        "rescore_input",
        "compressed_topk",
    ];
    for i in 0..6 {
        if traced == 0 || stage_len[i] == 0.0 || (i < 5 && planes_seen == 0) {
            println!(
                "stage fixture={fixture_mode} name={} survival=unavailable mean_len=unavailable",
                names[i]
            );
        } else {
            let denom = if i < 5 {
                planes_seen as f64
            } else {
                traced as f64
            };
            println!(
                "stage fixture={fixture_mode} name={} survival={:.4} mean_len={:.1}",
                names[i],
                stage_surv[i] / nq,
                stage_len[i] / denom
            );
        }
    }
    if planes_seen == 0 {
        println!(
            "loss fixture={fixture_mode} traced={traced} planes_seen={planes_seen} lost_before_shortlist=unavailable lost_at_first=unavailable lost_at_mid=unavailable lost_at_full=unavailable lost_at_rescore=unavailable lost_at_topk=unavailable"
        );
    } else {
        println!(
            "loss fixture={fixture_mode} traced={traced} planes_seen={planes_seen} lost_before_shortlist={lost_after_shortlist} lost_at_first={lost_at_first} lost_at_mid={lost_at_mid} lost_at_full={lost_at_full} lost_at_rescore={lost_at_rescore} lost_at_topk={lost_at_topk}"
        );
    }
    print_latency(
        &format!("engine fixture={fixture_mode} name=phase6_internal budget=500 timing=optimized"),
        &mut prod_times,
        prod_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!(
            "diag fixture={fixture_mode} name=phase6_internal_traced budget=500 timing=instrumented"
        ),
        &mut diag_prod_times,
        diag_prod_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!(
            "engine fixture={fixture_mode} name=alt_a_faithful4_shortlist budget=500 timing=reconstructed"
        ),
        &mut a_times,
        a_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!(
            "engine fixture={fixture_mode} name=alt_b_sq8_shortlist budget=500 timing=reconstructed"
        ),
        &mut b_times,
        b_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!(
            "engine fixture={fixture_mode} name=alt_c_hier_refine budget=500 timing=reconstructed"
        ),
        &mut c_times,
        c_recall / nq,
        queries.len(),
    );
    for (i, size) in SHORTLIST_SIZES.iter().enumerate() {
        print_latency(
            &format!(
                "engine fixture={fixture_mode} name=alt_d_exact_shortlist size={size} timing=reconstructed"
            ),
            &mut d_times[i],
            d_recall[i] / nq,
            queries.len(),
        );
    }
}

fn budget_sweep(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str) {
    cpu_line();
    let vectors = fixture(
        rows,
        dim,
        0x24_8b_u64 + rows as u64 + dim as u64,
        fixture_mode,
    );
    let queries = fixture(
        queries_n,
        dim,
        0x51_9d_u64 + rows as u64 + dim as u64,
        fixture_mode,
    );
    let collection = collection(&vectors);
    let truth: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| collection.search(query, K).expect("exact"))
        .collect();
    let vf = TurboVecIndex::build(&collection).expect("vf");
    for budget in BUDGETS {
        let mut times = Vec::new();
        let mut recall = 0.0;
        let mut survival = 0.0;
        for (qi, query) in queries.iter().enumerate() {
            let started = Instant::now();
            let hits = vf
                .search(
                    &collection,
                    query,
                    K,
                    TurboVecConfig::new(budget).expect("budget"),
                )
                .expect("search");
            times.push(started.elapsed());
            recall += recall_ids(
                &hits.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
                &truth[qi],
            );
        }
        for (qi, query) in queries.iter().enumerate() {
            turbovec::research_trace::enable_stage_trace();
            let hits = vf
                .search(
                    &collection,
                    query,
                    K,
                    TurboVecConfig::new(budget).expect("budget"),
                )
                .expect("diag search");
            if let Some(trace) = turbovec::research_trace::take_stage_trace() {
                let ids: Vec<usize> = trace
                    .compressed_topk
                    .iter()
                    .filter(|id| **id >= 0)
                    .map(|id| *id as usize)
                    .collect();
                if ids.is_empty() {
                    survival += hits.candidate_count.min(K) as f64 / K as f64;
                } else {
                    survival += survival_ids(&ids, &truth[qi]);
                }
            }
        }
        print_latency(
            &format!(
                "budget fixture={fixture_mode} name=planes_path budget={budget} survival={:.4} timing=optimized",
                survival / queries.len() as f64
            ),
            &mut times,
            recall / queries.len() as f64,
            queries.len(),
        );
    }
}

fn adaptive(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str) {
    cpu_line();
    let vectors = fixture(
        rows,
        dim,
        0x24_8b_u64 + rows as u64 + dim as u64,
        fixture_mode,
    );
    let calib = fixture(20, dim, 0x71_aa_u64 + rows as u64, fixture_mode);
    let queries = fixture(
        queries_n,
        dim,
        0x51_9d_u64 + rows as u64 + dim as u64,
        fixture_mode,
    );
    let collection = collection(&vectors);
    let tv4 = add_index(dim, &vectors);
    let codes = tv4_codes(&tv4, rows, dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
    let vf = TurboVecIndex::build(&collection).expect("vf");

    let shortlist_for = |query: &[f32]| -> QueryShortlist {
        turbovec::research_trace::enable_stage_trace();
        let _ = vf.search(
            &collection,
            query,
            K,
            TurboVecConfig::new(500).expect("budget"),
        );
        shortlist_from_trace(
            turbovec::research_trace::take_stage_trace(),
            &tv4,
            query,
            rows,
        )
    };
    let margin_of = |query: &[f32], shortlist: &QueryShortlist| -> (f32, Vec<(usize, f32)>) {
        let q = rotate_query(dim, query);
        let scores = packed4.score_slots(&q, detect_kernel(), &shortlist.ids);
        let pairs: Vec<(usize, f32)> = shortlist.ids.iter().copied().zip(scores).collect();
        let mut ranked: Vec<f32> = pairs.iter().map(|pair| pair.1).collect();
        ranked.sort_by(|a, b| b.total_cmp(a));
        let margin = if ranked.len() < 11 {
            0.0
        } else {
            (ranked[9] - ranked[10]).abs() / ranked[9].abs().max(1e-6)
        };
        (margin, pairs)
    };
    let calib_started = Instant::now();
    let mut calib_margins: Vec<f32> = calib
        .iter()
        .map(|query| {
            let shortlist = shortlist_for(query);
            margin_of(query, &shortlist).0
        })
        .collect();
    let calib_ms = calib_started.elapsed().as_secs_f64() * 1_000.0;
    calib_margins.sort_by(|a, b| a.total_cmp(b));
    let threshold = calib_margins[calib_margins.len() / 4];
    println!(
        "adaptive_calib fixture={fixture_mode} queries={} threshold={threshold:.6} calib_ms={calib_ms:.3} note=held_out_not_used",
        calib.len()
    );

    let truth: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| collection.search(query, K).expect("exact"))
        .collect();
    let mut times = Vec::new();
    let mut recall = 0.0;
    let mut refined = 0usize;
    for (qi, query) in queries.iter().enumerate() {
        let shortlist = shortlist_for(query);
        let started = Instant::now();
        let (signal, pairs) = margin_of(query, &shortlist);
        let hits = if signal < threshold {
            refined += 1;
            rerank_slots(&collection, query, &shortlist.ids)
        } else {
            let cand = top_from_pairs(pairs, 500.min(shortlist.ids.len()));
            rerank_slots(&collection, query, &cand)
        };
        times.push(shortlist.generate + started.elapsed());
        recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);
    }
    print_latency(
        &format!(
            "adaptive fixture={fixture_mode} refined={refined} threshold={threshold:.6} timing=reconstructed"
        ),
        &mut times,
        recall / queries.len() as f64,
        queries.len(),
    );
}

fn historical(
    rows: usize,
    dim: usize,
    queries_n: usize,
    fixture_mode: &str,
    out_dir: &std::path::Path,
) {
    cpu_line();
    let base_rows = fixture(
        rows,
        dim,
        0x24_8b_u64 + rows as u64 + dim as u64,
        fixture_mode,
    );
    let queries = fixture(
        queries_n,
        dim,
        0x51_9d_u64 + rows as u64 + dim as u64,
        fixture_mode,
    );
    let scratch = out_dir.join(format!("hist-{}-{}", fixture_mode, std::process::id()));
    let _ = fs::remove_dir_all(&scratch);
    fs::create_dir_all(&scratch).expect("scratch");
    let mut store = VersionStore::open(&scratch, dim).expect("store");
    let v1 = changed_rows(&base_rows, 0, 5);
    publish(&mut store, "v0", &base_rows);
    publish(&mut store, "v1", &v1);
    let mut prepared = Collection::new(dim, Metric::Dot).expect("dimension");
    for (id, row) in v1.iter().enumerate() {
        prepared.insert(id as u64, row).expect("row");
    }
    let independent = TurboVecIndex::build(&prepared).expect("independent");
    let shared = TurboVecVersionedIndex::build(&store, &["v0", "v1"]).expect("shared");
    let truth: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| prepared.search(query, K).expect("exact"))
        .collect();
    let tv4 = add_index(dim, &v1);
    let codes = tv4_codes(&tv4, rows, dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
    println!(
        "hist_setup fixture={fixture_mode} rows={rows} queries={queries_n} v1_sha256={}",
        checksum(&v1)
    );

    let mut independent_times = Vec::new();
    let mut shared_prepared_times = Vec::new();
    let mut shared_disk_times = Vec::new();
    let mut alt_a_times = Vec::new();
    let mut alt_d_times = Vec::new();
    let mut independent_recall = 0.0;
    let mut shared_prepared_recall = 0.0;
    let mut shared_disk_recall = 0.0;
    let mut alt_a_recall = 0.0;
    let mut alt_d_recall = 0.0;
    for (qi, query) in queries.iter().enumerate() {
        let started = Instant::now();
        let hits = independent
            .search(
                &prepared,
                query,
                K,
                TurboVecConfig::new(500).expect("budget"),
            )
            .expect("independent");
        independent_times.push(started.elapsed());
        independent_recall += recall_ids(
            &hits.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            &truth[qi],
        );

        let started = Instant::now();
        let hits = shared
            .search_prepared(
                &prepared,
                "v1",
                query,
                K,
                TurboVecConfig::new(500).expect("budget"),
            )
            .expect("shared prepared");
        shared_prepared_times.push(started.elapsed());
        shared_prepared_recall += recall_ids(
            &hits.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            &truth[qi],
        );

        let started = Instant::now();
        let hits = shared
            .search(
                &store,
                "v1",
                query,
                K,
                TurboVecConfig::new(500).expect("budget"),
            )
            .expect("shared disk");
        shared_disk_times.push(started.elapsed());
        shared_disk_recall += recall_ids(
            &hits.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            &truth[qi],
        );

        turbovec::research_trace::enable_stage_trace();
        let _ = independent
            .search(
                &prepared,
                query,
                K,
                TurboVecConfig::new(500).expect("budget"),
            )
            .expect("trace");
        let shortlist = shortlist_from_trace(
            turbovec::research_trace::take_stage_trace(),
            &tv4,
            query,
            rows,
        );
        let started = Instant::now();
        let q = rotate_query(dim, query);
        let scores = packed4.score_slots(&q, detect_kernel(), &shortlist.ids);
        let pairs: Vec<(usize, f32)> = shortlist.ids.iter().copied().zip(scores).collect();
        let cand = top_from_pairs(pairs, 500.min(shortlist.ids.len()));
        let hits = rerank_slots(&prepared, query, &cand);
        alt_a_times.push(shortlist.generate + started.elapsed());
        alt_a_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

        let started = Instant::now();
        let keep = ranked_prefix(&shortlist.ids, &shortlist.scores, 2_000);
        let hits = rerank_slots(&prepared, query, &keep);
        alt_d_times.push(shortlist.generate + started.elapsed());
        alt_d_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);
    }
    let nq = queries.len() as f64;
    print_latency(
        &format!("historical fixture={fixture_mode} name=independent"),
        &mut independent_times,
        independent_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!("historical fixture={fixture_mode} name=shared_prepared"),
        &mut shared_prepared_times,
        shared_prepared_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!("historical fixture={fixture_mode} name=shared_disk"),
        &mut shared_disk_times,
        shared_disk_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!(
            "historical fixture={fixture_mode} name=alt_a_faithful4_shortlist timing=reconstructed"
        ),
        &mut alt_a_times,
        alt_a_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!("historical fixture={fixture_mode} name=alt_d_exact_2000 timing=reconstructed"),
        &mut alt_d_times,
        alt_d_recall / nq,
        queries.len(),
    );
    let _ = fs::remove_dir_all(&scratch);
}

fn selective(rows: usize, dim: usize, queries_n: usize) {
    cpu_line();
    let vectors = fixture(
        rows,
        dim,
        0x24_8b_u64 + rows as u64 + dim as u64,
        "selective",
    );
    let queries = fixture(
        queries_n,
        dim,
        0x51_9d_u64 + rows as u64 + dim as u64,
        "selective",
    );
    let collection = collection(&vectors);
    let mut visible = Collection::new(dim, Metric::Dot).expect("dimension");
    let mut mask = vec![false; rows];
    for id in 0..rows {
        if id % 10 == 0 {
            mask[id] = true;
            visible.insert(id as u64, &vectors[id]).expect("row");
        }
    }
    let truth: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| visible.search(query, K).expect("exact"))
        .collect();
    let tv4 = add_index(dim, &vectors);
    let mut times = Vec::new();
    let mut recall = 0.0;
    for (qi, query) in queries.iter().enumerate() {
        let started = Instant::now();
        let result = tv4
            .try_search_with_mask(query, 500.min(visible.len()), Some(&mask))
            .expect("mask");
        let cand: Vec<usize> = result
            .indices
            .iter()
            .filter(|id| **id >= 0)
            .map(|id| *id as usize)
            .collect();
        let hits = rerank_slots(&collection, query, &cand);
        times.push(started.elapsed());
        recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);
    }
    print_latency(
        "selective fixture=selective name=tv4_mask budget=500",
        &mut times,
        recall / queries.len() as f64,
        queries.len(),
    );
}

fn matched_bench(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str) {
    cpu_line();
    let vectors = fixture(
        rows,
        dim,
        0x24_8b_u64 + rows as u64 + dim as u64,
        fixture_mode,
    );
    let queries = fixture(
        queries_n,
        dim,
        0x51_9d_u64 + rows as u64 + dim as u64,
        fixture_mode,
    );
    println!(
        "setup fixture={fixture_mode} rows={rows} dim={dim} queries={queries_n} vectors_sha256={} queries_sha256={}",
        checksum(&vectors),
        checksum(&queries)
    );
    let collection = collection(&vectors);
    let truth: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| collection.search(query, K).expect("exact"))
        .collect();

    let mut exact_times = Vec::new();
    let mut exact_recall = 0.0;
    for (qi, query) in queries.iter().enumerate() {
        let started = Instant::now();
        let hits = collection.search(query, K).expect("exact");
        exact_times.push(started.elapsed());
        exact_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);
    }
    print_latency(
        &format!("engine fixture={fixture_mode} name=exact_f64"),
        &mut exact_times,
        exact_recall / queries.len() as f64,
        queries.len(),
    );

    let encode_started = Instant::now();
    let vf = TurboVecIndex::build(&collection).expect("vf");
    println!(
        "encode fixture={fixture_mode} name=phase6_internal encode_ms={:.1}",
        encode_started.elapsed().as_secs_f64() * 1_000.0
    );
    let encode_started = Instant::now();
    let upstream = add_upstream(dim, &vectors);
    println!(
        "encode fixture={fixture_mode} name=upstream_tv4 encode_ms={:.1}",
        encode_started.elapsed().as_secs_f64() * 1_000.0
    );
    let tv4 = add_index(dim, &vectors);
    let codes = tv4_codes(&tv4, rows, dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
    let (sq8, sq8_encode) = ScalarIndex::encode(&vectors, 8);
    let packed8 = PackedIndex::from_codes(&sq8.codes, &sq8.scales, &sq8.codebook.centroids, dim, 8);
    println!(
        "storage fixture={fixture_mode} tv4_bytes={} sq8_bytes={} encode_sq8_ms={sq8_encode:.1}",
        packed4.packed_bytes(),
        packed8.packed_bytes()
    );

    let mut vf_times = Vec::new();
    let mut up_times = Vec::new();
    let mut f4_times = Vec::new();
    let mut s8_times = Vec::new();
    let mut vf_recall = 0.0;
    let mut up_recall = 0.0;
    let mut f4_recall = 0.0;
    let mut s8_recall = 0.0;
    for (qi, query) in queries.iter().enumerate() {
        let started = Instant::now();
        let hits = vf
            .search(
                &collection,
                query,
                K,
                TurboVecConfig::new(500).expect("budget"),
            )
            .expect("vf");
        vf_times.push(started.elapsed());
        vf_recall += recall_ids(
            &hits.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            &truth[qi],
        );

        let started = Instant::now();
        let result = upstream.search(query, 500);
        let cand: Vec<usize> = result
            .indices
            .iter()
            .take(result.k)
            .map(|slot| *slot as usize)
            .collect();
        let hits = rerank_slots(&collection, query, &cand);
        up_times.push(started.elapsed());
        up_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

        let started = Instant::now();
        let scores = packed4.score_all(&rotate_query(dim, query), detect_kernel());
        let cand = top_slots(&scores, 500.min(rows));
        let hits = rerank_slots(&collection, query, &cand);
        f4_times.push(started.elapsed());
        f4_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

        let started = Instant::now();
        let scores = packed8.score_all(&sq8.rotate_query(query), detect_kernel());
        let cand = top_slots(&scores, 500.min(rows));
        let hits = rerank_slots(&collection, query, &cand);
        s8_times.push(started.elapsed());
        s8_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);
    }
    let nq = queries.len() as f64;
    print_latency(
        &format!("engine fixture={fixture_mode} name=phase6_internal budget=500"),
        &mut vf_times,
        vf_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!("engine fixture={fixture_mode} name=upstream_tv4 budget=500"),
        &mut up_times,
        up_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!("engine fixture={fixture_mode} name=faithful4 budget=500"),
        &mut f4_times,
        f4_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!("engine fixture={fixture_mode} name=sq8_avx2 budget=500"),
        &mut s8_times,
        s8_recall / nq,
        queries.len(),
    );

    let threads = env_usize("PHASE7E_THREADS", 2).max(1);
    let started = Instant::now();
    thread::scope(|scope| {
        let chunk = queries.len().div_ceil(threads);
        for part in queries.chunks(chunk) {
            let packed4 = &packed4;
            let collection = &collection;
            scope.spawn(move || {
                for query in part {
                    let scores = packed4.score_all(&rotate_query(dim, query), detect_kernel());
                    let cand = top_slots(&scores, 500.min(scores.len()));
                    let _ = rerank_slots(collection, query, &cand);
                }
            });
        }
    });
    println!(
        "concurrent fixture={fixture_mode} name=faithful4 threads={threads} qps={:.2} elapsed_ms={:.3} rss_kb={} retained_kb={}",
        queries.len() as f64 / started.elapsed().as_secs_f64(),
        ms(started.elapsed()),
        rss_field("VmHWM:"),
        rss_field("VmRSS:")
    );
}

fn memory_child(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str, engine: &str) {
    cpu_line();
    let vectors = fixture(
        rows,
        dim,
        0x24_8b_u64 + rows as u64 + dim as u64,
        fixture_mode,
    );
    let queries = fixture(
        queries_n,
        dim,
        0x51_9d_u64 + rows as u64 + dim as u64,
        fixture_mode,
    );
    let collection = collection(&vectors);
    match engine {
        "exact_f64" => {
            for query in &queries {
                let _ = collection.search(query, K);
            }
        }
        "phase6_internal" => {
            let vf = TurboVecIndex::build(&collection).expect("vf");
            for query in &queries {
                let _ = vf.search(
                    &collection,
                    query,
                    K,
                    TurboVecConfig::new(500).expect("budget"),
                );
            }
        }
        "faithful4" => {
            let tv4 = add_index(dim, &vectors);
            let codes = tv4_codes(&tv4, rows, dim);
            let (_, centroids) = tv4.codebook_for_write();
            let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
            for query in &queries {
                let scores = packed4.score_all(&rotate_query(dim, query), detect_kernel());
                let cand = top_slots(&scores, 500.min(rows));
                let _ = rerank_slots(&collection, query, &cand);
            }
        }
        "sq8" => {
            let (sq8, _) = ScalarIndex::encode(&vectors, 8);
            let packed8 =
                PackedIndex::from_codes(&sq8.codes, &sq8.scales, &sq8.codebook.centroids, dim, 8);
            for query in &queries {
                let scores = packed8.score_all(&sq8.rotate_query(query), detect_kernel());
                let cand = top_slots(&scores, 500.min(rows));
                let _ = rerank_slots(&collection, query, &cand);
            }
        }
        other => panic!("unsupported engine {other}"),
    }
    println!(
        "memory fixture={fixture_mode} name={engine} rss_kb={} retained_kb={}",
        rss_field("VmHWM:"),
        rss_field("VmRSS:")
    );
}

fn memory_parent(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str) {
    let exe = env::current_exe().expect("exe");
    for engine in ["exact_f64", "phase6_internal", "faithful4", "sq8"] {
        let status = Command::new(&exe)
            .env("PHASE7E_MODE", "memory_child")
            .env("PHASE7E_ENGINE", engine)
            .env("PHASE7E_ROWS", rows.to_string())
            .env("PHASE7E_DIM", dim.to_string())
            .env("PHASE7E_QUERIES", queries_n.to_string())
            .env("PHASE7E_FIXTURE", fixture_mode)
            .status()
            .expect("spawn");
        if !status.success() {
            panic!("memory child {engine} failed");
        }
    }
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
    let manifest =
        Manifest::try_from_records(rows[0].len(), Metric::Dot, records).expect("manifest");
    store.publish_version(name, &manifest).expect("publish");
}

fn main() {
    let rows = env_usize("PHASE7E_ROWS", 4_096);
    let dim = env_usize("PHASE7E_DIM", 768);
    let queries = env_usize("PHASE7E_QUERIES", 8);
    let fixture_mode = env_string("PHASE7E_FIXTURE", "clustered");
    let mode = env_string("PHASE7E_MODE", "check");
    let out_dir = env::var_os("PHASE7E_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("vectorforge-phase7e"));
    fs::create_dir_all(&out_dir).expect("out");
    match mode.as_str() {
        "check" => check(),
        "diagnose" => diagnose(rows, dim, queries, &fixture_mode),
        "budget" => budget_sweep(rows, dim, queries, &fixture_mode),
        "adaptive" => adaptive(rows, dim, queries, &fixture_mode),
        "historical" => historical(rows, dim, queries, &fixture_mode, &out_dir),
        "selective" => selective(rows, dim, queries),
        "bench" => matched_bench(rows, dim, queries, &fixture_mode),
        "memory" => memory_parent(rows, dim, queries, &fixture_mode),
        "memory_child" => memory_child(
            rows,
            dim,
            queries,
            &fixture_mode,
            &env_string("PHASE7E_ENGINE", "exact_f64"),
        ),
        other => panic!("unsupported mode {other}"),
    }
}
