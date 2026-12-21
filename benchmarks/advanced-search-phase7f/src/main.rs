#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]

mod exact;
mod pack;
mod scalar;
mod simd;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use exact::{
    ExactWorkspace, K, avx2_dot, avx2_f64_available, max_abs_diff, max_score_gap, rank_scored,
    refine_collection, retrieve_rows, same_ids, score_rows, sequential_dot,
};
use scalar::ScalarIndex;
use sha2::{Digest, Sha256};
use simd::{PackedIndex, avx2_available, avx512_available, detect_kernel};
use turbovec::TurboQuantIndex;
use turbovec::research_shortlist::pairs;
use vectorforge::turbovec::{TurboVecConfig, TurboVecIndex, TurboVecVersionedIndex};
use vectorforge::{Collection, ContentId, Hit, LogicalRecord, Manifest, Metric, VersionStore};

const BUDGETS: [usize; 5] = [2_000, 2_500, 3_000, 3_500, 4_000];
const SHORTLIST_K: usize = 500;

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
        "cpu kernel={:?} avx2={} avx512f={} avx2_f64={} planes_env={}",
        detect_kernel(),
        avx2_available(),
        avx512_available(),
        avx2_f64_available(),
        env::var("TURBOVEC_4BIT_PLANES").unwrap_or_else(|_| "unset".to_owned())
    );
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

fn shortlist_of(
    index: &TurboQuantIndex,
    query: &[f32],
    mask: Option<&[bool]>,
) -> (Vec<usize>, Vec<f32>, Duration) {
    let started = Instant::now();
    let result = index
        .try_shortlist_with_mask(query, SHORTLIST_K, mask)
        .expect("shortlist");
    let elapsed = started.elapsed();
    let pairs = pairs(&result);
    let ids = pairs.iter().map(|(slot, _)| *slot).collect();
    let scores = pairs.iter().map(|(_, score)| *score).collect();
    (ids, scores, elapsed)
}

fn ranked_prefix(ids: &[usize], scores: &[f32], size: usize) -> Vec<usize> {
    if scores.len() == ids.len() {
        let pairs: Vec<(usize, f32)> = ids.iter().copied().zip(scores.iter().copied()).collect();
        top_from_pairs(pairs, size.min(ids.len()))
    } else {
        ids.iter().copied().take(size.min(ids.len())).collect()
    }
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
    let collection = collection(&vectors);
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

    let production = tv4.search(&query, 10);
    assert_eq!(production.k, 10);
    let (ids, scores, _) = shortlist_of(&tv4, &query, None);
    println!(
        "shortlist_kernel len={} first={} last={} planes_possible={}",
        ids.len(),
        ids.first().copied().unwrap_or(usize::MAX),
        ids.last().copied().unwrap_or(usize::MAX),
        rows >= 32_768
    );
    assert!(!ids.is_empty());
    assert_eq!(ids.len(), scores.len());
    let mut ordered = true;
    for window in scores.windows(2).zip(ids.windows(2)) {
        let (score_pair, id_pair) = window;
        if score_pair[0] < score_pair[1]
            || (score_pair[0] == score_pair[1] && id_pair[0] > id_pair[1])
        {
            ordered = false;
        }
    }
    println!("shortlist_deterministic_order={ordered}");
    assert!(ordered);

    let mut mask = vec![true; rows];
    mask[0] = false;
    let (masked_ids, _, _) = shortlist_of(&tv4, &query, Some(&mask));
    let hid_zero = !masked_ids.contains(&0);
    println!("shortlist_mask_excludes_slot0={hid_zero}");
    assert!(hid_zero);

    let mut workspace = ExactWorkspace::new();
    let sequential = refine_collection(&collection, &query, &ids, &mut workspace, true, false);
    let simd_hits = refine_collection(&collection, &query, &ids, &mut workspace, true, true);
    let truth = collection.search(&query, K).expect("exact");
    let seq_match = sequential
        .iter()
        .zip(truth.iter())
        .all(|(left, right)| left.id == right.id);
    println!(
        "exact_refine_matches_truth={} simd_ids_match={} simd_max_abs={:.3e}",
        seq_match && ids.len() == rows,
        same_ids(&sequential, &simd_hits),
        max_abs_diff(&sequential, &simd_hits)
    );
    if ids.len() == rows {
        assert!(seq_match);
    }
    let row = collection.row_at(1).expect("row");
    let seq = sequential_dot(&query, row);
    let simd = avx2_dot(&query, row);
    let public = vectorforge::dot(&query, row).expect("dot");
    println!(
        "canonical_dot seq={seq:.12} public={public:.12} simd={simd:.12} seq_public_abs={:.3e} simd_seq_abs={:.3e}",
        (seq - public).abs(),
        (simd - seq).abs()
    );
    assert!((seq - public).abs() == 0.0);
    println!("check complete");
}

fn profile(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str) {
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
    let tv4 = add_index(dim, &vectors);
    let codes = tv4_codes(&tv4, rows, dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
    let mut workspace = ExactWorkspace::new();
    let mut shortlist_ns = 0u128;
    let mut sign_ns = 0u128;
    let mut faithful_ns = 0u128;
    let mut retrieve_ns = 0u128;
    let mut score_seq_ns = 0u128;
    let mut score_simd_ns = 0u128;
    let mut rank_ns = 0u128;
    let mut exact_seq_ns = 0u128;
    let mut exact_simd_ns = 0u128;
    let mut simd_agree = 0usize;
    let mut simd_max = 0.0f64;
    let mut simd_score_max = 0.0f64;
    for query in &queries {
        let (ids, scores, generate) = shortlist_of(&tv4, query, None);
        shortlist_ns += generate.as_nanos();
        let started = Instant::now();
        let keep = ranked_prefix(&ids, &scores, 4_000.min(ids.len()));
        sign_ns += started.elapsed().as_nanos();
        let started = Instant::now();
        let q4 = rotate_query(dim, query);
        let faithful = packed4.score_slots(&q4, detect_kernel(), &ids);
        let faithful_pairs: Vec<(usize, f32)> = ids.iter().copied().zip(faithful).collect();
        let faithful_keep = top_from_pairs(faithful_pairs, 4_000.min(ids.len()));
        faithful_ns += started.elapsed().as_nanos();

        let started = Instant::now();
        let rows = retrieve_rows(&collection, &keep, true, &mut workspace.order);
        retrieve_ns += started.elapsed().as_nanos();
        let started = Instant::now();
        score_rows(query, &rows, &mut workspace.scored, false);
        score_seq_ns += started.elapsed().as_nanos();
        let sequential_scores = workspace.scored.clone();
        let started = Instant::now();
        let local_hits = rank_scored(&mut workspace.scored);
        rank_ns += started.elapsed().as_nanos();
        let started = Instant::now();
        score_rows(query, &rows, &mut workspace.scored, true);
        score_simd_ns += started.elapsed().as_nanos();
        simd_score_max = simd_score_max.max(max_score_gap(&sequential_scores, &workspace.scored));
        let simd_hits = rank_scored(&mut workspace.scored);
        if same_ids(&local_hits, &simd_hits) {
            simd_agree += 1;
        }
        simd_max = simd_max.max(max_abs_diff(&local_hits, &simd_hits));

        let started = Instant::now();
        let _ = refine_collection(&collection, query, &keep, &mut workspace, true, false);
        exact_seq_ns += started.elapsed().as_nanos();
        let started = Instant::now();
        let _ = refine_collection(&collection, query, &keep, &mut workspace, true, true);
        exact_simd_ns += started.elapsed().as_nanos();
        let _ = faithful_keep;
    }
    let nq = queries.len() as f64;
    println!(
        "profile fixture={fixture_mode} rows={rows} queries={queries_n} shortlist_ms={:.3} sign_select_ms={:.3} faithful_select_ms={:.3} canonical_retrieve_ms={:.3} exact_score_seq_ms={:.3} exact_score_simd_ms={:.3} final_rank_ms={:.3} exact_seq_ms={:.3} exact_simd_ms={:.3} simd_id_agree={}/{} simd_top_max_abs={:.3e} simd_score_max_abs={:.3e}",
        shortlist_ns as f64 / nq / 1_000_000.0,
        sign_ns as f64 / nq / 1_000_000.0,
        faithful_ns as f64 / nq / 1_000_000.0,
        retrieve_ns as f64 / nq / 1_000_000.0,
        score_seq_ns as f64 / nq / 1_000_000.0,
        score_simd_ns as f64 / nq / 1_000_000.0,
        rank_ns as f64 / nq / 1_000_000.0,
        exact_seq_ns as f64 / nq / 1_000_000.0,
        exact_simd_ns as f64 / nq / 1_000_000.0,
        simd_agree,
        queries.len(),
        simd_max,
        simd_score_max
    );
}

fn select_and_bench(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str) {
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
    let encode_started = Instant::now();
    let (sq8, sq8_encode) = ScalarIndex::encode(&vectors, 8);
    let packed8 = PackedIndex::from_codes(&sq8.codes, &sq8.scales, &sq8.codebook.centroids, dim, 8);
    println!(
        "storage fixture={fixture_mode} tv4_bytes={} sq8_bytes={} encode_sq8_ms={sq8_encode:.1} canonical_bytes={}",
        packed4.packed_bytes(),
        packed8.packed_bytes(),
        rows * dim * 4
    );
    let _ = encode_started;

    let mut vf_times = Vec::new();
    let mut up_times = Vec::new();
    let mut vf_recall = 0.0;
    let mut up_recall = 0.0;
    let mut workspace = ExactWorkspace::new();
    let mut d7e_times: [Vec<Duration>; 5] = Default::default();
    let mut d7e_recall = [0.0f64; 5];
    let mut dsign_times: [Vec<Duration>; 5] = Default::default();
    let mut dsign_recall = [0.0f64; 5];
    let mut dsign_surv = [0.0f64; 5];
    let mut dfaith_times: [Vec<Duration>; 5] = Default::default();
    let mut dfaith_recall = [0.0f64; 5];
    let mut dfaith_surv = [0.0f64; 5];
    let mut b_times = Vec::new();
    let mut b_recall = 0.0;
    let mut b_surv = 0.0;
    let mut shortlist_surv = 0.0;
    let mut dsign_simd_times = Vec::new();
    let mut dfaith_simd_times = Vec::new();
    let mut dsign_simd_agree = 0usize;
    let mut dfaith_simd_agree = 0usize;
    let mut dsign_simd_max = 0.0f64;
    let mut dfaith_simd_max = 0.0f64;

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
        let hits = refine_collection(&collection, query, &cand, &mut workspace, true, false);
        up_times.push(started.elapsed());
        up_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

        turbovec::research_trace::enable_stage_trace();
        let _ = tv4.search(query, SHORTLIST_K);
        let trace = turbovec::research_trace::take_stage_trace();
        let reconstructed = if let Some(trace) = trace.as_ref()
            && trace.planes
            && !trace.shortlist.is_empty()
        {
            (
                trace.shortlist.clone(),
                trace.shortlist_scores.clone(),
                Duration::from_nanos(trace.shortlist_ns as u64),
                "planes_trace",
            )
        } else {
            let fallback = shortlist_of(&tv4, query, None);
            (fallback.0, fallback.1, fallback.2, "shortlist_kernel")
        };

        let started = Instant::now();
        let (ids, _scores, _) = shortlist_of(&tv4, query, None);
        let shortlist_e2e_prefix = started.elapsed();
        if qi == 0 {
            println!(
                "shortlist fixture={fixture_mode} kernel_len={} reconstructed_source={} reconstructed_len={}",
                ids.len(),
                reconstructed.3,
                reconstructed.0.len()
            );
        }
        shortlist_surv += survival_ids(&ids, &truth[qi]);

        let q4 = rotate_query(dim, query);
        let faithful_scores = packed4.score_slots(&q4, detect_kernel(), &ids);
        let faithful_pairs: Vec<(usize, f32)> = ids.iter().copied().zip(faithful_scores).collect();

        for (i, budget) in BUDGETS.iter().enumerate() {
            let started = Instant::now();
            let keep = ranked_prefix(&reconstructed.0, &reconstructed.1, *budget);
            let hits = refine_collection(&collection, query, &keep, &mut workspace, false, false);
            d7e_times[i].push(reconstructed.2 + started.elapsed());
            d7e_recall[i] += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

            let started = Instant::now();
            let (ids_e2e, scores_e2e, _) = shortlist_of(&tv4, query, None);
            let keep = ranked_prefix(&ids_e2e, &scores_e2e, *budget);
            dsign_surv[i] += survival_ids(&keep, &truth[qi]);
            let hits = refine_collection(&collection, query, &keep, &mut workspace, true, false);
            dsign_times[i].push(started.elapsed());
            dsign_recall[i] +=
                recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

            let started = Instant::now();
            let (ids_e2e, _, _) = shortlist_of(&tv4, query, None);
            let q4 = rotate_query(dim, query);
            let faithful_scores = packed4.score_slots(&q4, detect_kernel(), &ids_e2e);
            let pairs: Vec<(usize, f32)> = ids_e2e.iter().copied().zip(faithful_scores).collect();
            let keep = top_from_pairs(pairs, (*budget).min(ids_e2e.len()));
            dfaith_surv[i] += survival_ids(&keep, &truth[qi]);
            let hits = refine_collection(&collection, query, &keep, &mut workspace, true, false);
            dfaith_times[i].push(started.elapsed());
            dfaith_recall[i] +=
                recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);
        }

        let started = Instant::now();
        let (ids_e2e, scores_e2e, _) = shortlist_of(&tv4, query, None);
        let keep = ranked_prefix(&ids_e2e, &scores_e2e, 4_000.min(ids_e2e.len()));
        let simd_hits = refine_collection(&collection, query, &keep, &mut workspace, true, true);
        dsign_simd_times.push(started.elapsed());
        let canonical_hits =
            refine_collection(&collection, query, &keep, &mut workspace, true, false);
        if same_ids(&canonical_hits, &simd_hits) {
            dsign_simd_agree += 1;
        }
        dsign_simd_max = dsign_simd_max.max(max_abs_diff(&canonical_hits, &simd_hits));

        let started = Instant::now();
        let (ids_e2e, _, _) = shortlist_of(&tv4, query, None);
        let q4 = rotate_query(dim, query);
        let faithful_scores = packed4.score_slots(&q4, detect_kernel(), &ids_e2e);
        let pairs: Vec<(usize, f32)> = ids_e2e.iter().copied().zip(faithful_scores).collect();
        let keep = top_from_pairs(pairs, 4_000.min(ids_e2e.len()));
        let simd_hits = refine_collection(&collection, query, &keep, &mut workspace, true, true);
        dfaith_simd_times.push(started.elapsed());
        let canonical_hits =
            refine_collection(&collection, query, &keep, &mut workspace, true, false);
        if same_ids(&canonical_hits, &simd_hits) {
            dfaith_simd_agree += 1;
        }
        dfaith_simd_max = dfaith_simd_max.max(max_abs_diff(&canonical_hits, &simd_hits));

        let started = Instant::now();
        let (ids_e2e, _, _) = shortlist_of(&tv4, query, None);
        let q8 = sq8.rotate_query(query);
        let sq8_scores = packed8.score_slots(&q8, detect_kernel(), &ids_e2e);
        let b_pairs: Vec<(usize, f32)> = ids_e2e.iter().copied().zip(sq8_scores).collect();
        let b_cand = top_from_pairs(b_pairs, 500.min(ids_e2e.len()));
        b_surv += survival_ids(&b_cand, &truth[qi]);
        let hits = refine_collection(&collection, query, &b_cand, &mut workspace, true, false);
        b_times.push(started.elapsed());
        b_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);
        let _ = (shortlist_e2e_prefix, faithful_pairs);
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
    println!(
        "survival fixture={fixture_mode} name=shortlist survival={:.4}",
        shortlist_surv / nq
    );
    for (i, budget) in BUDGETS.iter().enumerate() {
        print_latency(
            &format!(
                "engine fixture={fixture_mode} name=phase7e_d_reconstructed size={budget} timing=reconstructed"
            ),
            &mut d7e_times[i],
            d7e_recall[i] / nq,
            queries.len(),
        );
        println!(
            "survival fixture={fixture_mode} name=phase7f_d_sign size={budget} survival={:.4}",
            dsign_surv[i] / nq
        );
        print_latency(
            &format!("engine fixture={fixture_mode} name=phase7f_d_sign size={budget} timing=e2e"),
            &mut dsign_times[i],
            dsign_recall[i] / nq,
            queries.len(),
        );
        println!(
            "survival fixture={fixture_mode} name=phase7f_d_faithful4 size={budget} survival={:.4}",
            dfaith_surv[i] / nq
        );
        print_latency(
            &format!(
                "engine fixture={fixture_mode} name=phase7f_d_faithful4 size={budget} timing=e2e"
            ),
            &mut dfaith_times[i],
            dfaith_recall[i] / nq,
            queries.len(),
        );
    }
    println!(
        "survival fixture={fixture_mode} name=phase7f_b_sq8 size=500 survival={:.4}",
        b_surv / nq
    );
    print_latency(
        &format!(
            "engine fixture={fixture_mode} name=phase7f_b_sq8 size=500 timing=e2e extra_bytes={}",
            packed8.packed_bytes()
        ),
        &mut b_times,
        b_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!(
            "engine fixture={fixture_mode} name=phase7f_d_sign_simd size=4000 timing=e2e scoring=experimental_simd"
        ),
        &mut dsign_simd_times,
        dsign_recall[4] / nq,
        queries.len(),
    );
    print_latency(
        &format!(
            "engine fixture={fixture_mode} name=phase7f_d_faithful4_simd size=4000 timing=e2e scoring=experimental_simd"
        ),
        &mut dfaith_simd_times,
        dfaith_recall[4] / nq,
        queries.len(),
    );
    println!(
        "simd_compare fixture={fixture_mode} name=phase7f_d_sign size=4000 id_agree={}/{} max_abs={:.3e} reported_recall=canonical",
        dsign_simd_agree,
        queries.len(),
        dsign_simd_max
    );
    println!(
        "simd_compare fixture={fixture_mode} name=phase7f_d_faithful4 size=4000 id_agree={}/{} max_abs={:.3e} reported_recall=canonical",
        dfaith_simd_agree,
        queries.len(),
        dfaith_simd_max
    );
}

fn shared_layout(
    store: &VersionStore,
    versions: &[&str],
) -> (Vec<ContentId>, BTreeMap<String, BTreeMap<u64, usize>>) {
    let mut contents = Vec::new();
    let mut seen = HashMap::new();
    let mut memberships = BTreeMap::new();
    for name in versions {
        let manifest = store.get_manifest(name).expect("manifest");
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
        memberships.insert((*name).to_owned(), membership);
    }
    (contents, memberships)
}

fn historical(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str, out_dir: &Path) {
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
    let (contents, memberships) = shared_layout(&store, &["v0", "v1"]);
    let membership = memberships.get("v1").expect("v1");
    let mut mask = vec![false; contents.len()];
    for slot in membership.values() {
        mask[*slot] = true;
    }
    let mut ids_by_slot: HashMap<usize, Vec<u64>> = HashMap::new();
    for (id, slot) in membership {
        ids_by_slot.entry(*slot).or_default().push(*id);
    }
    let truth: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| prepared.search(query, K).expect("exact"))
        .collect();
    let tv4 = add_index(dim, &{
        contents
            .iter()
            .map(|id| store.objects().get_direct(id).expect("payload"))
            .collect::<Vec<_>>()
    });
    let codes = tv4_codes(&tv4, contents.len(), dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
    println!(
        "hist_setup fixture={fixture_mode} rows={rows} queries={queries_n} unique={} v1_sha256={}",
        contents.len(),
        checksum(&v1)
    );

    let mut independent_times = Vec::new();
    let mut shared_prepared_times = Vec::new();
    let mut shared_disk_times = Vec::new();
    let mut d_prepared_times = Vec::new();
    let mut d_disk_times = Vec::new();
    let mut d_faith_prepared_times = Vec::new();
    let mut d_faith_disk_times = Vec::new();
    let mut independent_recall = 0.0;
    let mut shared_prepared_recall = 0.0;
    let mut shared_disk_recall = 0.0;
    let mut d_prepared_recall = 0.0;
    let mut d_disk_recall = 0.0;
    let mut d_faith_prepared_recall = 0.0;
    let mut d_faith_disk_recall = 0.0;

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

        let started = Instant::now();
        let (ids, scores, _) = shortlist_of(&tv4, query, Some(&mask));
        let keep = ranked_prefix(&ids, &scores, 4_000.min(ids.len()));
        let mut expanded = Vec::new();
        for slot in &keep {
            if let Some(logical) = ids_by_slot.get(slot) {
                for id in logical {
                    if let Some(vector) = prepared.vector(*id) {
                        let score = sequential_dot(query, vector);
                        expanded.push((*id, score));
                    }
                }
            }
        }
        expanded.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        expanded.truncate(K);
        let hits: Vec<Hit> = expanded
            .iter()
            .map(|&(id, score)| Hit { id, score })
            .collect();
        d_prepared_times.push(started.elapsed());
        d_prepared_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

        let started = Instant::now();
        let (ids, _, _) = shortlist_of(&tv4, query, Some(&mask));
        let q4 = rotate_query(dim, query);
        let faithful = packed4.score_slots(&q4, detect_kernel(), &ids);
        let pairs: Vec<(usize, f32)> = ids.iter().copied().zip(faithful).collect();
        let keep = top_from_pairs(pairs, 4_000.min(ids.len()));
        let mut expanded = Vec::new();
        for slot in &keep {
            if let Some(logical) = ids_by_slot.get(slot) {
                for id in logical {
                    if let Some(vector) = prepared.vector(*id) {
                        expanded.push((*id, sequential_dot(query, vector)));
                    }
                }
            }
        }
        expanded.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        expanded.truncate(K);
        let hits: Vec<Hit> = expanded
            .iter()
            .map(|&(id, score)| Hit { id, score })
            .collect();
        d_faith_prepared_times.push(started.elapsed());
        d_faith_prepared_recall +=
            recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

        let started = Instant::now();
        let (ids, scores, _) = shortlist_of(&tv4, query, Some(&mask));
        let mut keep = ranked_prefix(&ids, &scores, 4_000.min(ids.len()));
        keep.sort_unstable();
        let mut request = Vec::new();
        for slot in &keep {
            request.push(contents[*slot]);
        }
        let payloads = store
            .objects()
            .read_direct_payloads(&request)
            .expect("payloads");
        let mut expanded = Vec::new();
        for (slot, vector) in keep.iter().zip(payloads.iter()) {
            let score = sequential_dot(query, vector);
            if let Some(logical) = ids_by_slot.get(slot) {
                expanded.extend(logical.iter().copied().map(|id| (id, score)));
            }
        }
        expanded.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        expanded.truncate(K);
        let hits: Vec<Hit> = expanded
            .iter()
            .map(|&(id, score)| Hit { id, score })
            .collect();
        d_disk_times.push(started.elapsed());
        d_disk_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

        let started = Instant::now();
        let (ids, _, _) = shortlist_of(&tv4, query, Some(&mask));
        let q4 = rotate_query(dim, query);
        let faithful = packed4.score_slots(&q4, detect_kernel(), &ids);
        let pairs: Vec<(usize, f32)> = ids.iter().copied().zip(faithful).collect();
        let mut keep = top_from_pairs(pairs, 4_000.min(ids.len()));
        keep.sort_unstable();
        let mut request = Vec::new();
        for slot in &keep {
            request.push(contents[*slot]);
        }
        let payloads = store
            .objects()
            .read_direct_payloads(&request)
            .expect("payloads");
        let mut expanded = Vec::new();
        for (slot, vector) in keep.iter().zip(payloads.iter()) {
            let score = sequential_dot(query, vector);
            if let Some(logical) = ids_by_slot.get(slot) {
                expanded.extend(logical.iter().copied().map(|id| (id, score)));
            }
        }
        expanded.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        expanded.truncate(K);
        let hits: Vec<Hit> = expanded
            .iter()
            .map(|&(id, score)| Hit { id, score })
            .collect();
        d_faith_disk_times.push(started.elapsed());
        d_faith_disk_recall +=
            recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);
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
            "historical fixture={fixture_mode} name=phase7f_d_sign_prepared size=4000 timing=e2e"
        ),
        &mut d_prepared_times,
        d_prepared_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!(
            "historical fixture={fixture_mode} name=phase7f_d_faithful4_prepared size=4000 timing=e2e"
        ),
        &mut d_faith_prepared_times,
        d_faith_prepared_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!("historical fixture={fixture_mode} name=phase7f_d_sign_disk size=4000 timing=e2e"),
        &mut d_disk_times,
        d_disk_recall / nq,
        queries.len(),
    );
    print_latency(
        &format!(
            "historical fixture={fixture_mode} name=phase7f_d_faithful4_disk size=4000 timing=e2e"
        ),
        &mut d_faith_disk_times,
        d_faith_disk_recall / nq,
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
    let codes = tv4_codes(&tv4, rows, dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
    let mut workspace = ExactWorkspace::new();
    let mut prod_times = Vec::new();
    let mut d_times = Vec::new();
    let mut f_times = Vec::new();
    let mut prod_recall = 0.0;
    let mut d_recall = 0.0;
    let mut f_recall = 0.0;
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
        let hits = refine_collection(&collection, query, &cand, &mut workspace, true, false);
        prod_times.push(started.elapsed());
        prod_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

        let started = Instant::now();
        let (ids, scores, _) = shortlist_of(&tv4, query, Some(&mask));
        let keep = ranked_prefix(&ids, &scores, 4_000.min(ids.len()));
        let hits = refine_visible(&collection, query, &keep, &mask, &mut workspace);
        d_times.push(started.elapsed());
        d_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);

        let started = Instant::now();
        let (ids, _, _) = shortlist_of(&tv4, query, Some(&mask));
        let q4 = rotate_query(dim, query);
        let faithful = packed4.score_slots(&q4, detect_kernel(), &ids);
        let pairs: Vec<(usize, f32)> = ids.iter().copied().zip(faithful).collect();
        let keep = top_from_pairs(pairs, 4_000.min(ids.len()));
        let hits = refine_visible(&collection, query, &keep, &mask, &mut workspace);
        f_times.push(started.elapsed());
        f_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);
    }
    let nq = queries.len() as f64;
    print_latency(
        "selective fixture=selective name=tv4_mask budget=500",
        &mut prod_times,
        prod_recall / nq,
        queries.len(),
    );
    print_latency(
        "selective fixture=selective name=phase7f_d_sign size=4000 timing=e2e",
        &mut d_times,
        d_recall / nq,
        queries.len(),
    );
    print_latency(
        "selective fixture=selective name=phase7f_d_faithful4 size=4000 timing=e2e",
        &mut f_times,
        f_recall / nq,
        queries.len(),
    );
}

fn refine_visible(
    collection: &Collection,
    query: &[f32],
    candidates: &[usize],
    mask: &[bool],
    workspace: &mut ExactWorkspace,
) -> Vec<Hit> {
    let visible: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|slot| mask.get(*slot).copied().unwrap_or(false))
        .collect();
    refine_collection(collection, query, &visible, workspace, true, false)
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
    let mut workspace = ExactWorkspace::new();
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
        "phase7f_d_faithful4" => {
            let tv4 = add_index(dim, &vectors);
            let codes = tv4_codes(&tv4, rows, dim);
            let (_, centroids) = tv4.codebook_for_write();
            let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
            for query in &queries {
                let (ids, _, _) = shortlist_of(&tv4, query, None);
                let q4 = rotate_query(dim, query);
                let scores = packed4.score_slots(&q4, detect_kernel(), &ids);
                let pairs: Vec<(usize, f32)> = ids.iter().copied().zip(scores).collect();
                let keep = top_from_pairs(pairs, 4_000.min(ids.len()));
                let _ = refine_collection(&collection, query, &keep, &mut workspace, true, false);
            }
        }
        "phase7f_b_sq8" => {
            let tv4 = add_index(dim, &vectors);
            let (sq8, _) = ScalarIndex::encode(&vectors, 8);
            let packed8 =
                PackedIndex::from_codes(&sq8.codes, &sq8.scales, &sq8.codebook.centroids, dim, 8);
            for query in &queries {
                let (ids, _, _) = shortlist_of(&tv4, query, None);
                let scores = packed8.score_slots(&sq8.rotate_query(query), detect_kernel(), &ids);
                let pairs: Vec<(usize, f32)> = ids.iter().copied().zip(scores).collect();
                let keep = top_from_pairs(pairs, 500.min(ids.len()));
                let _ = refine_collection(&collection, query, &keep, &mut workspace, true, false);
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
    for engine in [
        "exact_f64",
        "phase6_internal",
        "phase7f_d_faithful4",
        "phase7f_b_sq8",
    ] {
        let status = Command::new(&exe)
            .env("PHASE7F_MODE", "memory_child")
            .env("PHASE7F_ENGINE", engine)
            .env("PHASE7F_ROWS", rows.to_string())
            .env("PHASE7F_DIM", dim.to_string())
            .env("PHASE7F_QUERIES", queries_n.to_string())
            .env("PHASE7F_FIXTURE", fixture_mode)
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
    let rows = env_usize("PHASE7F_ROWS", 4_096);
    let dim = env_usize("PHASE7F_DIM", 768);
    let queries = env_usize("PHASE7F_QUERIES", 8);
    let fixture_mode = env_string("PHASE7F_FIXTURE", "clustered");
    let mode = env_string("PHASE7F_MODE", "check");
    let out_dir = env::var_os("PHASE7F_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("vectorforge-phase7f"));
    fs::create_dir_all(&out_dir).expect("out");
    match mode.as_str() {
        "check" => check(),
        "profile" => profile(rows, dim, queries, &fixture_mode),
        "bench" => select_and_bench(rows, dim, queries, &fixture_mode),
        "historical" => historical(rows, dim, queries, &fixture_mode, &out_dir),
        "selective" => selective(rows, dim, queries),
        "memory" => memory_parent(rows, dim, queries, &fixture_mode),
        "memory_child" => memory_child(
            rows,
            dim,
            queries,
            &fixture_mode,
            &env_string("PHASE7F_ENGINE", "exact_f64"),
        ),
        other => panic!("unsupported mode {other}"),
    }
}
