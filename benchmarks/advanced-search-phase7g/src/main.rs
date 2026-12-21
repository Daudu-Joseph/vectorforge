#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]

mod exact;
mod glove;
mod pack;
mod simd;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use exact::{
    abs_product_sum, accumulation_bound, avx2_dot, avx2_f64_available, max_abs_diff, max_score_gap,
    overlapping_top_k, rank_scored, refine_collection, retrieve_rows, same_id_score_bits, same_ids,
    score_rows, sequential_dot, ExactWorkspace, K,
};
use sha2::{Digest, Sha256};
use simd::{detect_kernel, PackedIndex};
use turbovec::research_shortlist::pairs;
use turbovec::TurboQuantIndex;
use vectorforge::turbovec::{TurboVecConfig, TurboVecIndex, TurboVecVersionedIndex};
use vectorforge::{Collection, ContentId, Hit, LogicalRecord, Manifest, Metric, VersionStore};

const SHORTLIST_K: usize = 500;
const COLLECTOR_BUDGETS: [usize; 9] = [10, 50, 100, 200, 500, 1_000, 2_000, 4_000, 8_000];
const REFINE_BUDGETS: [usize; 5] = [500, 1_000, 2_000, 3_000, 4_000];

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
        "clustered" | "selective" => {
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

pub(crate) fn collection(rows: &[Vec<f32>]) -> Collection {
    let mut collection = Collection::new(rows[0].len(), Metric::Dot).expect("dimension");
    for (id, row) in rows.iter().enumerate() {
        collection.insert(id as u64, row).expect("row");
    }
    collection
}

pub(crate) fn add_index(dim: usize, vectors: &[Vec<f32>]) -> TurboQuantIndex {
    let mut index = TurboQuantIndex::new(dim, 4).expect("index");
    let mut flat = Vec::with_capacity(vectors.len() * dim);
    for vector in vectors {
        flat.extend_from_slice(vector);
    }
    index.add_2d(&flat, dim).expect("add");
    index.prepare();
    index
}

pub(crate) fn add_upstream(dim: usize, vectors: &[Vec<f32>]) -> turbovec_upstream::TurboQuantIndex {
    let mut index = turbovec_upstream::TurboQuantIndex::new(dim, 4).expect("upstream");
    let mut flat = Vec::with_capacity(vectors.len() * dim);
    for vector in vectors {
        flat.extend_from_slice(vector);
    }
    index.add_2d(&flat, dim).expect("add");
    index.prepare();
    index
}

pub(crate) fn percentile(samples: &mut [Duration], pct: usize) -> Duration {
    if samples.is_empty() {
        return Duration::ZERO;
    }
    samples.sort_unstable();
    let rank = ((samples.len() * pct).div_ceil(100)).saturating_sub(1);
    samples[rank.min(samples.len() - 1)]
}

pub(crate) fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

pub(crate) fn recall_ids(found: &[u64], truth: &[Hit]) -> f64 {
    let expected: HashSet<u64> = truth.iter().map(|hit| hit.id).collect();
    found.iter().filter(|id| expected.contains(id)).count() as f64 / K as f64
}

pub(crate) fn survival_ids(ids: &[usize], truth: &[Hit]) -> f64 {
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

pub(crate) fn ranked_prefix(ids: &[usize], scores: &[f32], size: usize) -> Vec<usize> {
    if scores.len() == ids.len() {
        let pairs: Vec<(usize, f32)> = ids.iter().copied().zip(scores.iter().copied()).collect();
        top_from_pairs(pairs, size.min(ids.len()))
    } else {
        ids.iter().copied().take(size.min(ids.len())).collect()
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

pub(crate) fn rss_field(prefix: &str) -> String {
    match status_kb(prefix) {
        Some(value) => value.to_string(),
        None => "unavailable".to_owned(),
    }
}

pub(crate) fn cpu_line() {
    println!(
        "cpu kernel={:?} avx2={} avx512f={} avx2_f64={} planes_env={} threads={}",
        detect_kernel(),
        simd::avx2_available(),
        simd::avx512_available(),
        avx2_f64_available(),
        env::var("TURBOVEC_4BIT_PLANES").unwrap_or_else(|_| "unset".to_owned()),
        env::var("RAYON_NUM_THREADS")
            .ok()
            .or_else(|| env::var("PHASE7G_THREADS").ok())
            .unwrap_or_else(|| "unset".to_owned())
    );
}

pub(crate) fn print_latency(label: &str, times: &mut [Duration], recall: f64, nq: usize) {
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

pub(crate) fn shortlist_of(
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

fn ordered(scores: &[f32], ids: &[i64]) -> bool {
    scores
        .windows(2)
        .zip(ids.windows(2))
        .all(|(score, id)| score[0] > score[1] || (score[0] == score[1] && id[0] <= id[1]))
}

fn same_set(left: &[i64], right: &[i64]) -> bool {
    let mut a = left.to_vec();
    let mut b = right.to_vec();
    a.sort_unstable();
    b.sort_unstable();
    a == b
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
    let production = tv4.search(&query, 10);
    assert_eq!(production.k, 10);
    let (ids, scores, _) = shortlist_of(&tv4, &query, None);
    println!(
        "shortlist_kernel len={} first={} last={}",
        ids.len(),
        ids.first().copied().unwrap_or(usize::MAX),
        ids.last().copied().unwrap_or(usize::MAX)
    );
    assert_eq!(ids.len(), rows);
    let short = tv4
        .try_shortlist_with_mask(&query, SHORTLIST_K, None)
        .expect("shortlist");
    println!(
        "shortlist_deterministic_order={}",
        ordered(&short.scores, &short.indices)
    );
    assert!(ordered(&short.scores, &short.indices));

    for budget in [1usize, 10, 64, rows] {
        let heap = tv4.search(&query, budget);
        let buffered = tv4
            .try_compressed_topk_with_mask(&query, budget, None)
            .expect("buffered");
        println!(
            "collector_parity_k{budget} set={} order={} scores={} ordered={}",
            same_set(&heap.indices, &buffered.indices),
            heap.indices == buffered.indices,
            heap.scores == buffered.scores,
            ordered(&buffered.scores, &buffered.indices)
        );
        assert_eq!(heap.indices, buffered.indices);
        assert_eq!(heap.scores, buffered.scores);
        assert!(ordered(&buffered.scores, &buffered.indices));
        let full = tv4.search(&query, rows);
        let mut pairs: Vec<(f32, i64)> = full
            .scores
            .iter()
            .copied()
            .zip(full.indices.iter().copied())
            .collect();
        pairs.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        let oracle_ids: Vec<i64> = pairs.iter().take(budget).map(|p| p.1).collect();
        println!(
            "collector_oracle_k{budget} heap={} buffered={}",
            heap.indices == oracle_ids,
            buffered.indices == oracle_ids
        );
        assert_eq!(heap.indices, oracle_ids);
        assert_eq!(buffered.indices, oracle_ids);
    }

    let mut mask = vec![true; rows];
    mask[0] = false;
    let masked_heap = tv4
        .try_search_with_mask(&query, 64, Some(&mask))
        .expect("masked heap");
    let masked_buf = tv4
        .try_compressed_topk_with_mask(&query, 64, Some(&mask))
        .expect("masked buffered");
    println!(
        "collector_mask_parity={} excludes_slot0={}",
        masked_heap.indices == masked_buf.indices,
        !masked_buf.indices.contains(&0)
    );
    assert_eq!(masked_heap.indices, masked_buf.indices);
    assert!(!masked_buf.indices.contains(&0));

    let dup = fixture(
        rows,
        dim,
        0x24_8b_u64 + rows as u64 + dim as u64,
        "duplicates",
    );
    let dup_index = add_index(dim, &dup);
    let dup_heap = dup_index.search(&query, 32);
    let dup_buf = dup_index
        .try_compressed_topk_with_mask(&query, 32, None)
        .expect("dup buffered");
    println!(
        "collector_duplicate_parity={} order={}",
        same_set(&dup_heap.indices, &dup_buf.indices),
        ordered(&dup_buf.scores, &dup_buf.indices)
    );
    assert!(same_set(&dup_heap.indices, &dup_buf.indices));
    assert!(ordered(&dup_buf.scores, &dup_buf.indices));

    let mut workspace = ExactWorkspace::new();
    let sequential = refine_collection(&collection, &query, &ids, &mut workspace, true, false);
    let simd_hits = refine_collection(&collection, &query, &ids, &mut workspace, true, true);
    println!(
        "exact_refine simd_ids_match={} simd_max_abs={:.3e}",
        same_ids(&sequential, &simd_hits),
        max_abs_diff(&sequential, &simd_hits)
    );
    let row = collection.row_at(1).expect("row");
    let seq = sequential_dot(&query, row);
    let simd = avx2_dot(&query, row);
    let public = vectorforge::dot(&query, row).expect("dot");
    println!(
        "canonical_dot seq={seq:.12} public={public:.12} simd={simd:.12} seq_public_abs={:.3e} simd_seq_abs={:.3e}",
        (seq - public).abs(),
        (simd - seq).abs()
    );
    assert_eq!(seq, public);
    let abs_sum = abs_product_sum(&query, row).expect("finite products");
    let bound = accumulation_bound(query.len(), abs_sum);
    println!(
        "simd_bound abs_sum={abs_sum:.6e} bound={bound:.6e} simd_seq_abs={:.3e} within={}",
        (simd - seq).abs(),
        (simd - seq).abs() <= bound
    );
    assert!((simd - seq).abs() <= bound);
    let keep: Vec<usize> = ids.iter().copied().take(64).collect();
    let canonical = refine_collection(&collection, &query, &keep, &mut workspace, true, false);
    let verified = conservative_verify(&collection, &query, &keep, K, &mut workspace);
    println!(
        "simd_verify_parity ids={} score_bits={}",
        same_ids(&canonical, &verified),
        same_id_score_bits(&canonical, &verified)
    );
    assert!(same_id_score_bits(&canonical, &verified));
    let _ = scores;
    println!("check complete");
}

fn classic_blocked_bytes(rows: usize, dim: usize) -> usize {
    rows.div_ceil(32) * (dim / 2) * 32
}

fn planes_runtime_bytes(rows: usize, dim: usize) -> usize {
    let n_blocks = rows.div_ceil(32);
    n_blocks * (dim / 8) * 32 + rows * 3 * (dim / 8)
}

fn write_classic_ref(path: &Path, result: &turbovec::SearchResults) {
    let mut out = String::new();
    for (id, score) in result.indices.iter().zip(result.scores.iter()) {
        out.push_str(&format!("{id} {score}\n"));
    }
    fs::write(path, out).expect("classic ref");
}

fn read_classic_ref(path: &Path) -> (Vec<i64>, Vec<f32>) {
    let text = fs::read_to_string(path).expect("classic ref");
    let mut ids = Vec::new();
    let mut scores = Vec::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        ids.push(parts.next().expect("id").parse().expect("id"));
        scores.push(parts.next().expect("score").parse().expect("score"));
    }
    (ids, scores)
}

fn preflight_classic_ref(rows: usize, dim: usize, out_dir: &Path) {
    cpu_line();
    let vectors = fixture(
        rows,
        dim,
        0x24_8b_u64 + rows as u64 + dim as u64,
        "clustered",
    );
    let query = fixture(1, dim, 0x51_9d, "clustered").remove(0);
    let index = add_index(dim, &vectors);
    println!(
        "classic_ref_layout rows={rows} layout={}",
        index.cache_layout()
    );
    assert_eq!(index.cache_layout(), "classic");
    for budget in [10usize, 8_000] {
        let result = index
            .try_compressed_topk_with_mask(&query, budget.min(rows), None)
            .expect("classic ref");
        write_classic_ref(
            &out_dir.join(format!("classic_ref_{rows}_k{budget}.txt")),
            &result,
        );
        println!("classic_ref rows={rows} budget={budget} k={}", result.k);
    }
}

fn spawn_classic_ref(rows: usize, dim: usize, out_dir: &Path) {
    let exe = env::current_exe().expect("exe");
    let status = Command::new(&exe)
        .env("PHASE7G_MODE", "preflight_classic_ref")
        .env("PHASE7G_ROWS", rows.to_string())
        .env("PHASE7G_DIM", dim.to_string())
        .env("PHASE7G_OUT", out_dir)
        .env("TURBOVEC_4BIT_PLANES", "0")
        .status()
        .expect("classic ref");
    if !status.success() {
        panic!("classic reference process failed for rows={rows}");
    }
}

fn assert_match_classic_ref(
    rows: usize,
    budget: usize,
    result: &turbovec::SearchResults,
    out_dir: &Path,
) {
    let (ids, scores) =
        read_classic_ref(&out_dir.join(format!("classic_ref_{rows}_k{budget}.txt")));
    let set = same_set(&ids, &result.indices);
    let order = ids == result.indices;
    let score_match = scores == result.scores;
    println!(
        "preflight_parity rows={rows} budget={budget} set={set} order={order} scores={score_match}"
    );
    assert!(set && order && score_match, "classic reference mismatch");
}

fn preflight_shape(rows: usize, dim: usize, out_dir: &Path, require_planes: bool) {
    let vectors = fixture(
        rows,
        dim,
        0x24_8b_u64 + rows as u64 + dim as u64,
        "clustered",
    );
    let query = fixture(1, dim, 0x51_9d, "clustered").remove(0);
    let extra = fixture(1, dim, 0x77_01, "clustered").remove(0);
    println!("preflight_setup rows={rows} dim={dim} planes_min=32768");

    spawn_classic_ref(rows, dim, out_dir);

    let rss_before = rss_field("VmRSS:");
    let mut index = TurboQuantIndex::new(dim, 4).expect("index");
    let mut flat = Vec::with_capacity(vectors.len() * dim);
    for vector in &vectors {
        flat.extend_from_slice(vector);
    }
    index.add_2d(&flat, dim).expect("add");
    index.prepare();
    let layout = index.cache_layout();
    println!(
        "preflight_layout rows={rows} layout={layout} packed_ready={} classic_derived_bytes={}",
        index.packed_ready(),
        index.classic_derived_bytes()
    );
    if require_planes {
        assert_eq!(
            layout, "planes",
            "AVX-512 preflight requires the planes cache"
        );
        assert!(!index.packed_ready(), "add must drop packed rows");
        println!("arch_check name=native_planes_cache rows={rows} status=passed");
    } else {
        println!(
            "arch_check name=native_planes_cache rows={rows} status=not_executed reason=avx512f_absent layout={layout}"
        );
    }

    let packed_started = Instant::now();
    let packed_len = index.packed_codes().len();
    let packed_ms = packed_started.elapsed().as_secs_f64() * 1_000.0;
    println!(
        "preflight_packed_rebuild rows={rows} packed_ready={} packed_bytes={packed_len} packed_rebuild_ms={packed_ms:.3}",
        index.packed_ready()
    );
    assert!(index.packed_ready());
    assert_eq!(packed_len, rows * dim / 2);
    index.drop_packed_rows_for_research();
    assert!(!index.packed_ready());

    let production = index.search(&query, 10);
    println!(
        "preflight_production rows={rows} k={} first={}",
        production.k,
        production.indices.first().copied().unwrap_or(-1)
    );
    if layout == "planes" {
        println!("preflight_native_planes rows={rows} exercised=true");
        println!("arch_check name=production_planes_search rows={rows} status=passed");
    } else {
        println!("preflight_native_planes rows={rows} exercised=false layout={layout}");
        println!(
            "arch_check name=production_planes_search rows={rows} status=not_executed reason=avx512f_absent"
        );
        if require_planes {
            panic!("native planes search was required");
        }
    }

    let cold_started = Instant::now();
    let cold = index
        .try_compressed_topk_with_mask(&query, 10, None)
        .unwrap_or_else(|err| {
            println!("preflight_classic_topk_error={err}");
            panic!("classic compressed top-k failed: {err}");
        });
    let cold_ms = cold_started.elapsed().as_secs_f64() * 1_000.0;
    let derived = index.classic_derived_bytes();
    println!(
        "preflight_cold rows={rows} budget=10 cold_ms={cold_ms:.3} classic_derived_bytes={derived} packed_ready={}",
        index.packed_ready()
    );
    if layout == "planes" {
        assert_eq!(derived, classic_blocked_bytes(rows, dim));
        println!(
            "preflight_classic_rebuild rows={rows} classic_derived_bytes={derived} expected={}",
            classic_blocked_bytes(rows, dim)
        );
        println!("arch_check name=derived_classic_cache rows={rows} status=passed");
        println!("arch_check name=packed_rebuild_from_planes rows={rows} status=passed");
        println!("arch_check name=compressed_topk_planes rows={rows} status=passed");
    } else {
        assert_eq!(derived, 0);
        println!(
            "arch_check name=derived_classic_cache rows={rows} status=not_executed reason=classic_layout"
        );
        println!(
            "arch_check name=packed_rebuild_from_planes rows={rows} status=not_executed reason=classic_layout"
        );
        println!(
            "arch_check name=compressed_topk_planes rows={rows} status=not_executed reason=classic_layout"
        );
        println!("preflight_classic_rebuild rows={rows} classic_derived_bytes=0 layout=classic");
    }
    assert_match_classic_ref(rows, 10, &cold, out_dir);

    let warm_started = Instant::now();
    let warm = index
        .try_compressed_topk_with_mask(&query, 10, None)
        .expect("warm topk");
    let warm_ms = warm_started.elapsed().as_secs_f64() * 1_000.0;
    println!("preflight_warm rows={rows} budget=10 warm_ms={warm_ms:.3}");
    assert_eq!(warm.indices, cold.indices);
    assert_eq!(warm.scores, cold.scores);

    let wide = index
        .try_compressed_topk_with_mask(&query, 8_000.min(rows), None)
        .expect("budget 8000");
    println!(
        "preflight_classic_topk rows={rows} budget=8000 k={} ordered={}",
        wide.k,
        ordered(&wide.scores, &wide.indices)
    );
    assert_eq!(wide.k, 8_000.min(rows));
    assert_match_classic_ref(rows, 8_000, &wide, out_dir);

    println!(
        "preflight_memory rows={rows} packed_bytes={packed_len} planes_runtime_bytes={} classic_derived_bytes={} rss_before_kb={rss_before} rss_kb={} peak_rss_kb={}",
        if layout == "planes" {
            planes_runtime_bytes(rows, dim)
        } else {
            classic_blocked_bytes(rows, dim)
        },
        index.classic_derived_bytes(),
        rss_field("VmRSS:"),
        rss_field("VmHWM:")
    );

    index.add_2d(&extra, dim).expect("invalidate add");
    index.prepare();
    println!(
        "preflight_invalidate rows={rows} op=add classic_derived_bytes={} layout={}",
        index.classic_derived_bytes(),
        index.cache_layout()
    );
    assert_eq!(index.classic_derived_bytes(), 0);
    let after_add = index
        .try_compressed_topk_with_mask(&query, 10, None)
        .expect("after add");
    assert_eq!(after_add.k, 10);
    if index.cache_layout() == "planes" {
        assert!(index.classic_derived_bytes() > 0);
    }

    index.swap_remove(0);
    println!(
        "preflight_invalidate rows={rows} op=remove classic_derived_bytes={}",
        index.classic_derived_bytes()
    );
    assert_eq!(index.classic_derived_bytes(), 0);

    let sample: Vec<f32> = vectors.iter().take(256).flatten().copied().collect();
    index.calibrate(&sample).expect("calibrate");
    index.prepare();
    println!(
        "preflight_invalidate rows={rows} op=calibrate classic_derived_bytes={} layout={}",
        index.classic_derived_bytes(),
        index.cache_layout()
    );
    assert_eq!(index.classic_derived_bytes(), 0);

    let path = out_dir.join(format!("preflight_{rows}.tv"));
    index.write(&path).expect("write");
    let mut loaded = TurboQuantIndex::load(&path).expect("load");
    loaded.prepare();
    loaded.add_2d(&extra, dim).expect("lazy append");
    loaded.prepare();
    println!(
        "preflight_invalidate rows={rows} op=lazy_append classic_derived_bytes={} layout={} packed_ready={}",
        loaded.classic_derived_bytes(),
        loaded.cache_layout(),
        loaded.packed_ready()
    );
    assert_eq!(loaded.classic_derived_bytes(), 0);
    let after_lazy = loaded
        .try_compressed_topk_with_mask(&query, 10, None)
        .expect("after lazy append");
    assert_eq!(after_lazy.k, 10);
    let _ = fs::remove_file(&path);
    if layout == "planes" {
        println!("arch_check name=cache_invalidation_planes rows={rows} status=passed");
    } else {
        println!(
            "arch_check name=cache_invalidation_planes rows={rows} status=not_executed reason=classic_layout"
        );
    }
    println!("preflight_shape rows={rows} complete");
}

fn preflight(dim: usize, out_dir: &Path) {
    cpu_line();
    let require_planes = simd::avx512_available();
    println!("preflight_require_planes={require_planes}");
    preflight_shape(32_768, dim, out_dir, require_planes);
    preflight_shape(50_000, dim, out_dir, require_planes);
    println!("preflight complete");
}

fn record_avx512_features() {
    #[cfg(target_arch = "x86_64")]
    {
        println!(
            "arch_feature name=avx2 present={}",
            std::arch::is_x86_feature_detected!("avx2")
        );
        println!(
            "arch_feature name=fma present={}",
            std::arch::is_x86_feature_detected!("fma")
        );
        println!(
            "arch_feature name=avx512f present={}",
            std::arch::is_x86_feature_detected!("avx512f")
        );
        println!(
            "arch_feature name=avx512bw present={}",
            std::arch::is_x86_feature_detected!("avx512bw")
        );
        println!(
            "arch_feature name=avx512vl present={}",
            std::arch::is_x86_feature_detected!("avx512vl")
        );
        println!(
            "arch_feature name=avx512vnni present={}",
            std::arch::is_x86_feature_detected!("avx512vnni")
        );
        println!(
            "arch_feature name=avx512vpopcntdq present={}",
            std::arch::is_x86_feature_detected!("avx512vpopcntdq")
        );
    }
}

fn avx512_preflight(dim: usize, out_dir: &Path) {
    cpu_line();
    record_avx512_features();
    if !simd::avx512_available() {
        println!("arch_check name=avx512f status=not_executed");
        println!("arch_check name=avx512bw status=not_executed");
        println!("stop,reason=avx512_unavailable");
        return;
    }
    println!("preflight_require_planes=true");
    preflight_shape(32_768, dim, out_dir, true);
    preflight_shape(50_000, dim, out_dir, true);
    oracle_preflight(dim);
    println!("avx512_preflight complete");
}

fn oracle_preflight(dim: usize) {
    let rows = 256;
    let vectors = fixture(rows, dim, 0x24_8b, "duplicates");
    let query = fixture(1, dim, 0x51_9d, "duplicates").remove(0);
    let index = add_index(dim, &vectors);
    let full = index.search(&query, rows);
    let mut pairs: Vec<(f32, i64)> = full.scores.iter().copied().zip(full.indices.iter().copied()).collect();
    pairs.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    let heap = index.search(&query, 16);
    let buffered = index
        .try_compressed_topk_with_mask(&query, 16, None)
        .expect("buffered");
    let adaptive = index
        .try_adaptive_topk_with_mask(&query, 16, None)
        .expect("adaptive");
    let adaptive_wide = index
        .try_adaptive_topk_with_mask(&query, 200.min(rows), None)
        .expect("adaptive wide");
    let oracle_ids: Vec<i64> = pairs.iter().take(16).map(|p| p.1).collect();
    let oracle_wide: Vec<i64> = pairs.iter().take(200.min(rows)).map(|p| p.1).collect();
    println!(
        "oracle_preflight heap={} buffered={} adaptive={} adaptive_k200={}",
        heap.indices == oracle_ids,
        buffered.indices == oracle_ids,
        adaptive.indices == oracle_ids,
        adaptive_wide.indices == oracle_wide
    );
    assert_eq!(heap.indices, oracle_ids);
    assert_eq!(buffered.indices, oracle_ids);
    assert_eq!(adaptive.indices, oracle_ids);
    assert_eq!(adaptive_wide.indices, oracle_wide);
}

fn collector(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str) {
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
    let index = add_index(dim, &vectors);
    println!(
        "collector_setup fixture={fixture_mode} rows={rows} queries={queries_n} heap_slot_bytes=12 buffered_capacity=2k"
    );
    for &budget in &COLLECTOR_BUDGETS {
        let k = budget.min(rows);
        let mut heap_times = Vec::new();
        let mut buf_times = Vec::new();
        let mut adaptive_times = Vec::new();
        let mut set_match = 0usize;
        let mut order_match = 0usize;
        let mut score_match = 0usize;
        let mut ordered_ok = 0usize;
        for query in &queries {
            let started = Instant::now();
            let heap = index.search(query, k);
            heap_times.push(started.elapsed());
            let started = Instant::now();
            let buffered = index
                .try_compressed_topk_with_mask(query, k, None)
                .expect("buffered");
            buf_times.push(started.elapsed());
            let started = Instant::now();
            let adaptive = index
                .try_adaptive_topk_with_mask(query, k, None)
                .expect("adaptive");
            adaptive_times.push(started.elapsed());
            assert_eq!(adaptive.indices.len(), k.min(rows));
            if same_set(&heap.indices, &buffered.indices) {
                set_match += 1;
            }
            if heap.indices == buffered.indices {
                order_match += 1;
            }
            if heap.scores == buffered.scores {
                score_match += 1;
            }
            if ordered(&buffered.scores, &buffered.indices) {
                ordered_ok += 1;
            }
            let full = index.search(query, rows);
            let mut pairs: Vec<(f32, i64)> = full
                .scores
                .iter()
                .copied()
                .zip(full.indices.iter().copied())
                .collect();
            pairs.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
            });
            let oracle_ids: Vec<i64> = pairs.iter().take(k).map(|p| p.1).collect();
            assert_eq!(heap.indices, oracle_ids, "heap oracle budget={k}");
            assert_eq!(buffered.indices, oracle_ids, "buffered oracle budget={k}");
            assert_eq!(adaptive.indices, oracle_ids, "adaptive oracle budget={k}");
        }
        let nq = queries.len();
        let heap_elapsed: Duration = heap_times.iter().copied().sum();
        let buf_elapsed: Duration = buf_times.iter().copied().sum();
        println!(
            "collector fixture={fixture_mode} budget={k} heap_p50_ms={:.3} heap_p95_ms={:.3} heap_qps={:.2} buffered_p50_ms={:.3} buffered_p95_ms={:.3} buffered_qps={:.2} adaptive_p50_ms={:.3} set_match={set_match}/{nq} order_match={order_match}/{nq} score_match={score_match}/{nq} buffered_ordered={ordered_ok}/{nq} heap_bytes={} buffered_bytes={}",
            ms(percentile(&mut heap_times, 50)),
            ms(percentile(&mut heap_times, 95)),
            nq as f64 / heap_elapsed.as_secs_f64().max(1e-12),
            ms(percentile(&mut buf_times, 50)),
            ms(percentile(&mut buf_times, 95)),
            nq as f64 / buf_elapsed.as_secs_f64().max(1e-12),
            ms(percentile(&mut adaptive_times, 50)),
            k * 12,
            k * 24
        );
    }

    let query = &queries[0];
    let mut mask = vec![true; rows];
    for slot in (0..rows).step_by(10) {
        mask[slot] = false;
    }
    let masked_heap = index
        .try_search_with_mask(query, 500.min(rows), Some(&mask))
        .expect("masked heap");
    let masked_buf = index
        .try_compressed_topk_with_mask(query, 500.min(rows), Some(&mask))
        .expect("masked buffered");
    println!(
        "collector_mask fixture={fixture_mode} set={} order={}",
        same_set(&masked_heap.indices, &masked_buf.indices),
        masked_heap.indices == masked_buf.indices
    );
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
    let mut simd_agree = 0usize;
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
        let _ = top_from_pairs(faithful_pairs, 4_000.min(ids.len()));
        faithful_ns += started.elapsed().as_nanos();
        let started = Instant::now();
        let retrieved = retrieve_rows(&collection, &keep, true, &mut workspace.order);
        retrieve_ns += started.elapsed().as_nanos();
        let started = Instant::now();
        score_rows(query, &retrieved, &mut workspace.scored, false);
        score_seq_ns += started.elapsed().as_nanos();
        let sequential_scores = workspace.scored.clone();
        let started = Instant::now();
        let local_hits = rank_scored(&mut workspace.scored);
        rank_ns += started.elapsed().as_nanos();
        let started = Instant::now();
        score_rows(query, &retrieved, &mut workspace.scored, true);
        score_simd_ns += started.elapsed().as_nanos();
        simd_score_max = simd_score_max.max(max_score_gap(&sequential_scores, &workspace.scored));
        let simd_hits = rank_scored(&mut workspace.scored);
        if same_ids(&local_hits, &simd_hits) {
            simd_agree += 1;
        }
    }
    let nq = queries.len() as f64;
    println!(
        "profile fixture={fixture_mode} rows={rows} queries={queries_n} shortlist_ms={:.3} sign_select_ms={:.3} faithful_select_ms={:.3} canonical_retrieve_ms={:.3} exact_score_seq_ms={:.3} exact_score_simd_ms={:.3} final_rank_ms={:.3} simd_id_agree={}/{} simd_score_max_abs={:.3e}",
        shortlist_ns as f64 / nq / 1_000_000.0,
        sign_ns as f64 / nq / 1_000_000.0,
        faithful_ns as f64 / nq / 1_000_000.0,
        retrieve_ns as f64 / nq / 1_000_000.0,
        score_seq_ns as f64 / nq / 1_000_000.0,
        score_simd_ns as f64 / nq / 1_000_000.0,
        rank_ns as f64 / nq / 1_000_000.0,
        simd_agree,
        queries.len(),
        simd_score_max
    );
}

fn conservative_verify(
    collection: &Collection,
    query: &[f32],
    candidates: &[usize],
    budget: usize,
    workspace: &mut ExactWorkspace,
) -> Vec<Hit> {
    let retrieved = retrieve_rows(collection, candidates, true, &mut workspace.order);
    if !avx2_f64_available() {
        return refine_collection(collection, query, candidates, workspace, true, false);
    }
    let mut ids = Vec::with_capacity(retrieved.len());
    let mut estimates = Vec::with_capacity(retrieved.len());
    let mut bounds = Vec::with_capacity(retrieved.len());
    for &(id, row) in &retrieved {
        let Some(abs_sum) = abs_product_sum(query, row) else {
            return refine_collection(collection, query, candidates, workspace, true, false);
        };
        let estimate = avx2_dot(query, row);
        let bound = accumulation_bound(query.len(), abs_sum);
        if !estimate.is_finite() || !bound.is_finite() {
            return refine_collection(collection, query, candidates, workspace, true, false);
        }
        ids.push(id);
        estimates.push(estimate);
        bounds.push(bound);
    }
    let Some(keep_idx) = overlapping_top_k(&ids, &estimates, &bounds, budget) else {
        return refine_collection(collection, query, candidates, workspace, true, false);
    };
    let keep: Vec<usize> = keep_idx.iter().map(|&i| ids[i] as usize).collect();
    refine_collection(collection, query, &keep, workspace, true, false)
}

fn bench(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str) {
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
    println!(
        "storage fixture={fixture_mode} tv4_bytes={} canonical_bytes={}",
        packed4.packed_bytes(),
        rows * dim * 4
    );

    let mut vf_times = Vec::new();
    let mut up_times = Vec::new();
    let mut vf_recall = 0.0;
    let mut up_recall = 0.0;
    let mut workspace = ExactWorkspace::new();
    let mut dsign_times: [Vec<Duration>; 5] = Default::default();
    let mut dsign_recall = [0.0f64; 5];
    let mut dfaith_times: [Vec<Duration>; 5] = Default::default();
    let mut dfaith_recall = [0.0f64; 5];
    let mut dsign_simd_times = Vec::new();
    let mut dfaith_simd_times = Vec::new();
    let mut conservative_times = Vec::new();
    let mut conservative_recall = 0.0;
    let mut dsign_simd_agree = 0usize;
    let mut dfaith_simd_agree = 0usize;
    let mut conservative_agree = 0usize;
    let mut conservative_score_bits = 0usize;
    let mut dsign_simd_max = 0.0f64;
    let mut shortlist_surv = 0.0;
    let mut shortlist_source = "shortlist_kernel";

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

        let started = Instant::now();
        let (ids, scores, _) = shortlist_of(&tv4, query, None);
        if qi == 0 {
            if rows >= 32_768 && simd::avx512_available() {
                shortlist_source = "planes_or_fallback";
            }
            println!(
                "shortlist fixture={fixture_mode} kernel_len={} source={shortlist_source}",
                ids.len()
            );
        }
        shortlist_surv += survival_ids(&ids, &truth[qi]);
        let _ = started.elapsed();

        for (i, budget) in REFINE_BUDGETS.iter().enumerate() {
            let started = Instant::now();
            let (ids_e2e, scores_e2e, _) = shortlist_of(&tv4, query, None);
            let keep = ranked_prefix(&ids_e2e, &scores_e2e, (*budget).min(ids_e2e.len()));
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

        let started = Instant::now();
        let (ids_e2e, scores_e2e, _) = shortlist_of(&tv4, query, None);
        let keep = ranked_prefix(&ids_e2e, &scores_e2e, 4_000.min(ids_e2e.len()));
        let verified = conservative_verify(&collection, query, &keep, 10, &mut workspace);
        conservative_times.push(started.elapsed());
        conservative_recall += recall_ids(
            &verified.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            &truth[qi],
        );
        let canonical_hits =
            refine_collection(&collection, query, &keep, &mut workspace, true, false);
        if same_ids(&canonical_hits, &verified) {
            conservative_agree += 1;
        }
        if same_id_score_bits(&canonical_hits, &verified) {
            conservative_score_bits += 1;
        }
        let _ = scores;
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
    for (i, budget) in REFINE_BUDGETS.iter().enumerate() {
        print_latency(
            &format!("engine fixture={fixture_mode} name=phase7g_d_sign size={budget} timing=e2e"),
            &mut dsign_times[i],
            dsign_recall[i] / nq,
            queries.len(),
        );
        print_latency(
            &format!(
                "engine fixture={fixture_mode} name=phase7g_d_faithful4 size={budget} timing=e2e"
            ),
            &mut dfaith_times[i],
            dfaith_recall[i] / nq,
            queries.len(),
        );
    }
    print_latency(
        &format!(
            "engine fixture={fixture_mode} name=phase7g_d_sign_simd size=4000 timing=e2e scoring=experimental_simd"
        ),
        &mut dsign_simd_times,
        dsign_recall[4] / nq,
        queries.len(),
    );
    print_latency(
        &format!(
            "engine fixture={fixture_mode} name=phase7g_d_faithful4_simd size=4000 timing=e2e scoring=experimental_simd"
        ),
        &mut dfaith_simd_times,
        dfaith_recall[4] / nq,
        queries.len(),
    );
    print_latency(
        &format!(
            "engine fixture={fixture_mode} name=phase7g_d_sign_simd_verify size=4000 timing=e2e scoring=canonical"
        ),
        &mut conservative_times,
        conservative_recall / nq,
        queries.len(),
    );
    println!(
        "simd_compare fixture={fixture_mode} name=phase7g_d_sign size=4000 id_agree={}/{} max_abs={:.3e} reported_recall=canonical",
        dsign_simd_agree,
        queries.len(),
        dsign_simd_max
    );
    println!(
        "simd_compare fixture={fixture_mode} name=phase7g_d_faithful4 size=4000 id_agree={}/{} reported_recall=canonical",
        dfaith_simd_agree,
        queries.len()
    );
    println!(
        "simd_verify fixture={fixture_mode} name=phase7g_d_sign size=4000 id_agree={}/{} score_bits={}/{} reported_recall=verified",
        conservative_agree,
        queries.len(),
        conservative_score_bits,
        queries.len()
    );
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
    let mut contents = Vec::new();
    let mut seen = HashMap::new();
    let mut membership = BTreeMap::new();
    for name in ["v0", "v1"] {
        let manifest = store.get_manifest(name).expect("manifest");
        for record in manifest.records() {
            let slot = if let Some(slot) = seen.get(&record.content_id) {
                *slot
            } else {
                let slot = contents.len();
                seen.insert(record.content_id, slot);
                contents.push(record.content_id);
                slot
            };
            if name == "v1" {
                membership.insert(record.id, slot);
            }
        }
    }
    let mut mask = vec![false; contents.len()];
    for slot in membership.values() {
        mask[*slot] = true;
    }
    let mut ids_by_slot: HashMap<usize, Vec<u64>> = HashMap::new();
    for (id, slot) in &membership {
        ids_by_slot.entry(*slot).or_default().push(*id);
    }
    let shared_rows: Vec<Vec<f32>> = contents
        .iter()
        .map(|id| store.objects().get_direct(id).expect("payload"))
        .collect();
    let tv4 = add_index(dim, &shared_rows);
    let truth: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| prepared.search(query, K).expect("exact"))
        .collect();
    println!(
        "hist_setup fixture={fixture_mode} rows={rows} queries={queries_n} unique={} visible={}",
        contents.len(),
        mask.iter().filter(|v| **v).count()
    );

    let mut independent_500_t = Vec::new();
    let mut independent_4000_t = Vec::new();
    let mut shared_prep_500_t = Vec::new();
    let mut shared_prep_4000_t = Vec::new();
    let mut shared_disk_500_t = Vec::new();
    let mut shared_disk_4000_t = Vec::new();
    let mut d_prep_500_t = Vec::new();
    let mut d_prep_4000_t = Vec::new();
    let mut d_disk_500_t = Vec::new();
    let mut d_disk_4000_t = Vec::new();
    let mut independent_500_r = 0.0;
    let mut independent_4000_r = 0.0;
    let mut shared_prep_500_r = 0.0;
    let mut shared_prep_4000_r = 0.0;
    let mut shared_disk_500_r = 0.0;
    let mut shared_disk_4000_r = 0.0;
    let mut d_prep_500_r = 0.0;
    let mut d_prep_4000_r = 0.0;
    let mut d_disk_500_r = 0.0;
    let mut d_disk_4000_r = 0.0;
    let mut workspace = ExactWorkspace::new();

    for (qi, query) in queries.iter().enumerate() {
        for (budget, times, recall) in [
            (500usize, &mut independent_500_t, &mut independent_500_r),
            (4_000, &mut independent_4000_t, &mut independent_4000_r),
        ] {
            let started = Instant::now();
            let hits = independent
                .search(
                    &prepared,
                    query,
                    K,
                    TurboVecConfig::new(budget).expect("budget"),
                )
                .expect("independent");
            times.push(started.elapsed());
            *recall += recall_ids(
                &hits.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
                &truth[qi],
            );
        }
        for (budget, times, recall) in [
            (500usize, &mut shared_prep_500_t, &mut shared_prep_500_r),
            (4_000, &mut shared_prep_4000_t, &mut shared_prep_4000_r),
        ] {
            let started = Instant::now();
            let hits = shared
                .search_prepared(
                    &prepared,
                    "v1",
                    query,
                    K,
                    TurboVecConfig::new(budget).expect("budget"),
                )
                .expect("shared prepared");
            times.push(started.elapsed());
            *recall += recall_ids(
                &hits.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
                &truth[qi],
            );
        }
        for (budget, times, recall) in [
            (500usize, &mut shared_disk_500_t, &mut shared_disk_500_r),
            (4_000, &mut shared_disk_4000_t, &mut shared_disk_4000_r),
        ] {
            let started = Instant::now();
            let hits = shared
                .search(
                    &store,
                    "v1",
                    query,
                    K,
                    TurboVecConfig::new(budget).expect("budget"),
                )
                .expect("shared disk");
            times.push(started.elapsed());
            *recall += recall_ids(
                &hits.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
                &truth[qi],
            );
        }

        for (budget, prep_times, prep_recall, disk_times, disk_recall) in [
            (
                500usize,
                &mut d_prep_500_t,
                &mut d_prep_500_r,
                &mut d_disk_500_t,
                &mut d_disk_500_r,
            ),
            (
                4_000,
                &mut d_prep_4000_t,
                &mut d_prep_4000_r,
                &mut d_disk_4000_t,
                &mut d_disk_4000_r,
            ),
        ] {
            let started = Instant::now();
            let (ids, scores, _) = shortlist_of(&tv4, query, Some(&mask));
            let keep = ranked_prefix(&ids, &scores, budget.min(ids.len()));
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
            prep_times.push(started.elapsed());
            *prep_recall += recall_ids(
                &expanded.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                &truth[qi],
            );

            let started = Instant::now();
            let (ids, scores, _) = shortlist_of(&tv4, query, Some(&mask));
            let mut keep = ranked_prefix(&ids, &scores, budget.min(ids.len()));
            keep.sort_unstable();
            let request: Vec<ContentId> = keep.iter().map(|slot| contents[*slot]).collect();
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
            disk_times.push(started.elapsed());
            *disk_recall += recall_ids(
                &expanded.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                &truth[qi],
            );
        }
        let _ = &mut workspace;
    }

    let mut disk_shortlist_ns = 0u128;
    let mut disk_retrieve_ns = 0u128;
    let mut disk_score_ns = 0u128;
    for query in &queries {
        let started = Instant::now();
        let (ids, scores, _) = shortlist_of(&tv4, query, Some(&mask));
        let mut keep = ranked_prefix(&ids, &scores, 4_000.min(ids.len()));
        disk_shortlist_ns += started.elapsed().as_nanos();
        keep.sort_unstable();
        let request: Vec<ContentId> = keep.iter().map(|slot| contents[*slot]).collect();
        let started = Instant::now();
        let payloads = store
            .objects()
            .read_direct_payloads(&request)
            .expect("payloads");
        disk_retrieve_ns += started.elapsed().as_nanos();
        let started = Instant::now();
        let mut score_sink = 0.0f64;
        for vector in &payloads {
            score_sink += sequential_dot(query, vector);
        }
        std::hint::black_box(score_sink);
        disk_score_ns += started.elapsed().as_nanos();
    }
    let nq_profile = queries.len() as f64;
    println!(
        "historical_profile fixture={fixture_mode} size=4000 shortlist_ms={:.3} retrieve_ms={:.3} score_ms={:.3}",
        disk_shortlist_ns as f64 / nq_profile / 1_000_000.0,
        disk_retrieve_ns as f64 / nq_profile / 1_000_000.0,
        disk_score_ns as f64 / nq_profile / 1_000_000.0
    );

    let nq = queries.len() as f64;
    print_latency(
        &format!("historical fixture={fixture_mode} name=independent budget=500"),
        &mut independent_500_t,
        independent_500_r / nq,
        queries.len(),
    );
    print_latency(
        &format!("historical fixture={fixture_mode} name=independent budget=4000"),
        &mut independent_4000_t,
        independent_4000_r / nq,
        queries.len(),
    );
    print_latency(
        &format!("historical fixture={fixture_mode} name=shared_prepared budget=500"),
        &mut shared_prep_500_t,
        shared_prep_500_r / nq,
        queries.len(),
    );
    print_latency(
        &format!("historical fixture={fixture_mode} name=shared_prepared budget=4000"),
        &mut shared_prep_4000_t,
        shared_prep_4000_r / nq,
        queries.len(),
    );
    print_latency(
        &format!("historical fixture={fixture_mode} name=shared_disk budget=500"),
        &mut shared_disk_500_t,
        shared_disk_500_r / nq,
        queries.len(),
    );
    print_latency(
        &format!("historical fixture={fixture_mode} name=shared_disk budget=4000"),
        &mut shared_disk_4000_t,
        shared_disk_4000_r / nq,
        queries.len(),
    );
    print_latency(
        &format!("historical fixture={fixture_mode} name=phase7g_d_prepared size=500"),
        &mut d_prep_500_t,
        d_prep_500_r / nq,
        queries.len(),
    );
    print_latency(
        &format!("historical fixture={fixture_mode} name=phase7g_d_prepared size=4000"),
        &mut d_prep_4000_t,
        d_prep_4000_r / nq,
        queries.len(),
    );
    print_latency(
        &format!("historical fixture={fixture_mode} name=phase7g_d_disk size=500"),
        &mut d_disk_500_t,
        d_disk_500_r / nq,
        queries.len(),
    );
    print_latency(
        &format!("historical fixture={fixture_mode} name=phase7g_d_disk size=4000"),
        &mut d_disk_4000_t,
        d_disk_4000_r / nq,
        queries.len(),
    );
    let _ = fs::remove_dir_all(&scratch);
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
        "selective fixture=selective name=phase7g_d_sign size=4000 timing=e2e",
        &mut d_times,
        d_recall / nq,
        queries.len(),
    );
    print_latency(
        "selective fixture=selective name=phase7g_d_faithful4 size=4000 timing=e2e",
        &mut f_times,
        f_recall / nq,
        queries.len(),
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
        "phase7g_heap_8000" => {
            let tv4 = add_index(dim, &vectors);
            for query in &queries {
                let _ = tv4.search(query, 8_000.min(rows));
            }
        }
        "phase7g_buffered_8000" => {
            let tv4 = add_index(dim, &vectors);
            for query in &queries {
                let _ = tv4
                    .try_compressed_topk_with_mask(query, 8_000.min(rows), None)
                    .expect("buffered");
            }
        }
        "phase7g_d_faithful4" => {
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
        "phase7g_heap_8000",
        "phase7g_buffered_8000",
        "phase7g_d_faithful4",
    ] {
        let status = Command::new(&exe)
            .env("PHASE7G_MODE", "memory_child")
            .env("PHASE7G_ENGINE", engine)
            .env("PHASE7G_ROWS", rows.to_string())
            .env("PHASE7G_DIM", dim.to_string())
            .env("PHASE7G_QUERIES", queries_n.to_string())
            .env("PHASE7G_FIXTURE", fixture_mode)
            .status()
            .expect("spawn");
        if !status.success() {
            panic!("memory child {engine} failed");
        }
    }
}

fn main() {
    let rows = env_usize("PHASE7G_ROWS", 4_096);
    let dim = env_usize("PHASE7G_DIM", 768);
    let queries = env_usize("PHASE7G_QUERIES", 8);
    let fixture_mode = env_string("PHASE7G_FIXTURE", "clustered");
    let mode = env_string("PHASE7G_MODE", "check");
    let out_dir = env::var_os("PHASE7G_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("vectorforge-phase7g"));
    fs::create_dir_all(&out_dir).expect("out");
    match mode.as_str() {
        "check" => check(),
        "preflight" => preflight(dim, &out_dir),
        "avx512_preflight" => avx512_preflight(dim, &out_dir),
        "preflight_classic_ref" => preflight_classic_ref(rows, dim, &out_dir),
        "collector" => collector(rows, dim, queries, &fixture_mode),
        "profile" => profile(rows, dim, queries, &fixture_mode),
        "bench" => bench(rows, dim, queries, &fixture_mode),
        "historical" => historical(rows, dim, queries, &fixture_mode, &out_dir),
        "glove_check" => glove::check_transform(),
        "glove" => glove::run(
            Path::new(&env_string("PHASE7J_TRAIN", "train_50000x100.f32")),
            Path::new(&env_string("PHASE7J_QUERIES", "queries_100x100.f32")),
            &out_dir,
        ),
        "selective" => selective(rows, dim, queries),
        "memory" => memory_parent(rows, dim, queries, &fixture_mode),
        "memory_child" => memory_child(
            rows,
            dim,
            queries,
            &fixture_mode,
            &env_string("PHASE7G_ENGINE", "exact_f64"),
        ),
        other => panic!("unsupported mode {other}"),
    }
}
