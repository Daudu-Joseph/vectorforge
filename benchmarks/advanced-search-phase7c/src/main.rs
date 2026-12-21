mod pack;
mod scalar;
mod simd;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use scalar::{QjlIndex, ScalarIndex};
use simd::{detect_kernel, max_abs_diff, Kernel, PackedIndex};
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
    let expected: std::collections::HashSet<u64> = truth.iter().map(|hit| hit.id).collect();
    found.iter().filter(|id| expected.contains(id)).count() as f64 / K as f64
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

fn tv4_f32_scores(index: &TurboQuantIndex, n: usize, dim: usize, query: &[f32]) -> Vec<f32> {
    let packed = index.packed_codes();
    let scales = index.scales();
    let (_, centroids) = index.codebook_for_write();
    let q_rot = rotate_query(dim, query);
    let mut scores = vec![0.0f32; n];
    for slot in 0..n {
        let row_bytes = dim / 2;
        let row = &packed[slot * row_bytes..(slot + 1) * row_bytes];
        let mut dot = 0.0f32;
        for (coord, q) in q_rot.iter().enumerate() {
            let code = unpack_tv4_code(row, dim, coord);
            dot += *q * centroids[code as usize];
        }
        scores[slot] = scales[slot] * dot;
    }
    scores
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

fn simd_engine_scores(index: &TurboQuantIndex, n: usize, query: &[f32]) -> Vec<f32> {
    let result = index.search(query, n);
    let mut scores = vec![f32::NEG_INFINITY; n];
    for (score, slot) in result.scores.iter().zip(&result.indices) {
        if *slot >= 0 {
            scores[*slot as usize] = *score;
        }
    }
    scores
}

fn quantize_i8(values: &[f32]) -> (Vec<i8>, f32) {
    let max = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = if max > 0.0 { max / 127.0 } else { 1.0 };
    let inv = if scale >= f32::MIN_POSITIVE {
        1.0 / scale
    } else {
        1.0
    };
    let quantized = values
        .iter()
        .map(|v| (v * inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (quantized, scale)
}

fn score_components(
    codes: &[u8],
    scales: &[f32],
    centroids: &[f32],
    dim: usize,
    n: usize,
    query: &[f32],
) -> Vec<(&'static str, Vec<f32>)> {
    let q_rot = rotate_query(dim, query);
    let (q_i8, qs) = quantize_i8(&q_rot);
    let (c_i8, cs) = quantize_i8(centroids);

    let mut f32_both = vec![0.0f32; n];
    let mut f32_q_i8_c = vec![0.0f32; n];
    let mut i8_q_f32_c = vec![0.0f32; n];
    let mut i8_both = vec![0.0f32; n];
    let mut f64_acc = vec![0.0f32; n];
    let mut lut_f32 = vec![0.0f32; n];
    let mut lut_u8 = vec![0.0f32; n];

    let n_groups = dim / 2;
    let mut float_lut = vec![0.0f32; n_groups * 32];
    let mut mins = vec![0.0f32; n_groups * 2];
    let mut max_span = 0.0f32;
    let mut bias = 0.0f32;
    for g in 0..n_groups {
        for nibble in 0..16u8 {
            let hi_code = nibble;
            let lo_code_placeholder = 0u8;
            let _ = lo_code_placeholder;
            let mut s_hi = 0.0f32;
            let mut s_lo = 0.0f32;
            // 4-bit: one code per nibble, so the 16-entry table is q * centroid.
            s_hi += q_rot[2 * g] * centroids[hi_code as usize];
            s_lo += q_rot[2 * g + 1] * centroids[nibble as usize];
            float_lut[g * 32 + nibble as usize] = s_hi;
            float_lut[g * 32 + 16 + nibble as usize] = s_lo;
        }
        let hi_min = float_lut[g * 32..g * 32 + 16]
            .iter()
            .copied()
            .fold(f32::MAX, f32::min);
        let hi_max = float_lut[g * 32..g * 32 + 16]
            .iter()
            .copied()
            .fold(f32::MIN, f32::max);
        let lo_min = float_lut[g * 32 + 16..g * 32 + 32]
            .iter()
            .copied()
            .fold(f32::MAX, f32::min);
        let lo_max = float_lut[g * 32 + 16..g * 32 + 32]
            .iter()
            .copied()
            .fold(f32::MIN, f32::max);
        mins[g * 2] = hi_min;
        mins[g * 2 + 1] = lo_min;
        bias += hi_min + lo_min;
        max_span = max_span.max(hi_max - hi_min).max(lo_max - lo_min);
    }
    let lut_scale = if max_span > 0.0 { max_span / 127.0 } else { 1.0 };
    let inv = if lut_scale >= f32::MIN_POSITIVE {
        1.0 / lut_scale
    } else {
        1.0
    };
    let mut uint8 = vec![0u8; n_groups * 32];
    for g in 0..n_groups {
        for i in 0..16 {
            let hi = ((float_lut[g * 32 + i] - mins[g * 2]) * inv)
                .round()
                .clamp(0.0, 127.0) as u8;
            let lo = ((float_lut[g * 32 + 16 + i] - mins[g * 2 + 1]) * inv)
                .round()
                .clamp(0.0, 127.0) as u8;
            uint8[g * 32 + i] = hi;
            uint8[g * 32 + 16 + i] = lo;
        }
    }

    for slot in 0..n {
        let scale = scales[slot];
        let row = &codes[slot * dim..(slot + 1) * dim];
        let mut d_f32 = 0.0f32;
        let mut d_f32_i8c = 0.0f32;
        let mut d_i8q = 0.0f32;
        let mut d_i8 = 0i32;
        let mut d_f64 = 0.0f64;
        let mut d_lut = 0.0f32;
        let mut d_u8 = bias;
        for coord in 0..dim {
            let code = row[coord] as usize;
            d_f32 += q_rot[coord] * centroids[code];
            d_f32_i8c += q_rot[coord] * (c_i8[code] as f32 * cs);
            d_i8q += (q_i8[coord] as f32 * qs) * centroids[code];
            d_i8 += i32::from(q_i8[coord]) * i32::from(c_i8[code]);
            d_f64 += f64::from(q_rot[coord]) * f64::from(centroids[code]);
        }
        for g in 0..n_groups {
            let hi = row[2 * g] as usize;
            let lo = row[2 * g + 1] as usize;
            d_lut += float_lut[g * 32 + hi] + float_lut[g * 32 + 16 + lo];
            d_u8 += lut_scale * f32::from(uint8[g * 32 + hi]);
            d_u8 += lut_scale * f32::from(uint8[g * 32 + 16 + lo]);
        }
        f32_both[slot] = scale * d_f32;
        f32_q_i8_c[slot] = scale * d_f32_i8c;
        i8_q_f32_c[slot] = scale * d_i8q;
        i8_both[slot] = scale * (cs * qs) * d_i8 as f32;
        f64_acc[slot] = scale * d_f64 as f32;
        lut_f32[slot] = scale * d_lut;
        lut_u8[slot] = scale * d_u8;
    }

    vec![
        ("f32_q_f32_c", f32_both),
        ("f32_q_i8_c", f32_q_i8_c),
        ("i8_q_f32_c", i8_q_f32_c),
        ("i8_q_i8_c", i8_both),
        ("f64_acc", f64_acc),
        ("lut_f32", lut_f32),
        ("lut_u8", lut_u8),
    ]
}

struct Report {
    name: String,
    compressed_top10: f64,
    mean_rank: f64,
    p50_rank: usize,
    p95_rank: usize,
    max_rank: usize,
    mean_abs_err: f64,
    survival: Vec<(usize, f64)>,
    rerank: Vec<(usize, f64)>,
    scan_p50: f64,
    scan_p95: f64,
    scan_p99: f64,
}

fn evaluate(
    name: &str,
    queries: &[Vec<f32>],
    truth: &[Vec<Hit>],
    collection: &Collection,
    mut score_query: impl FnMut(&[f32]) -> Vec<f32>,
) -> Report {
    let mut compressed_top10 = 0.0;
    let mut ranks = Vec::new();
    let mut abs_err = 0.0;
    let mut err_n = 0.0f64;
    let mut survival_hits = vec![0usize; BUDGETS.len()];
    let mut rerank_hits = vec![0.0; BUDGETS.len()];
    let mut scan_times = Vec::new();

    for (qi, query) in queries.iter().enumerate() {
        let started = Instant::now();
        let scores = score_query(query);
        scan_times.push(started.elapsed());
        let top10 = top_slots(&scores, K);
        compressed_top10 += recall_ids(
            &top10.iter().map(|slot| *slot as u64).collect::<Vec<_>>(),
            &truth[qi],
        );
        for hit in &truth[qi] {
            let slot = hit.id as usize;
            let rank = rank_of(&scores, slot);
            ranks.push(rank);
            if let Some(vector) = collection.vector(hit.id) {
                let exact = vectorforge::dot(query, vector).expect("dot");
                abs_err += (f64::from(scores[slot]) - exact).abs();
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
                .map(|slot| Hit {
                    id: *slot as u64,
                    score: vectorforge::dot(query, collection.vector(*slot as u64).expect("v"))
                        .expect("dot"),
                })
                .collect();
            reranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
            reranked.truncate(K);
            rerank_hits[bi] += recall_ids(
                &reranked.iter().map(|hit| hit.id).collect::<Vec<_>>(),
                &truth[qi],
            );
        }
    }

    ranks.sort_unstable();
    let nq = queries.len() as f64;
    Report {
        name: name.to_owned(),
        compressed_top10: compressed_top10 / nq,
        mean_rank: ranks.iter().map(|r| *r as f64).sum::<f64>() / ranks.len().max(1) as f64,
        p50_rank: ranks[ranks.len() / 2],
        p95_rank: ranks[((ranks.len() * 95).div_ceil(100)).saturating_sub(1).min(ranks.len() - 1)],
        max_rank: *ranks.last().unwrap_or(&0),
        mean_abs_err: abs_err / err_n.max(1.0),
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
        "repr fixture={fixture} name={} compressed_top10={:.4} mean_rank={:.2} p50_rank={} p95_rank={} max_rank={} abs_err={:.6} scan_p50_ms={:.3} scan_p95_ms={:.3} scan_p99_ms={:.3}",
        report.name,
        report.compressed_top10,
        report.mean_rank,
        report.p50_rank,
        report.p95_rank,
        report.max_rank,
        report.mean_abs_err,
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

fn diagnose(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str) {
    let vectors = fixture(rows, dim, 0x24_8b_u64 + rows as u64 + dim as u64, fixture_mode);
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
    let (index, _) = tv4_engine(&vectors);
    let codes = tv4_codes(&index, rows, dim);
    let scales = index.scales().to_vec();
    let (_, centroids) = index.codebook_for_write();

    println!(
        "diagnose fixture={fixture_mode} rows={rows} dim={dim} queries={queries_n} kernel={:?}",
        detect_kernel()
    );

    let simd = evaluate("tv4_simd", &queries, &truth, &collection, |query| {
        simd_engine_scores(&index, rows, query)
    });
    print_report(fixture_mode, &simd);
    let faithful = evaluate("tv4f32", &queries, &truth, &collection, |query| {
        tv4_f32_scores(&index, rows, dim, query)
    });
    print_report(fixture_mode, &faithful);

    let mut component_reports = Vec::new();
    let names = [
        "f32_q_f32_c",
        "f32_q_i8_c",
        "i8_q_f32_c",
        "i8_q_i8_c",
        "f64_acc",
        "lut_f32",
        "lut_u8",
    ];
    for name in names {
        let report = evaluate(name, &queries, &truth, &collection, |query| {
            score_components(&codes, &scales, &centroids, dim, rows, query)
                .into_iter()
                .find(|(label, _)| *label == name)
                .map(|(_, scores)| scores)
                .expect("component")
        });
        print_report(fixture_mode, &report);
        component_reports.push(report);
    }

    let query = &queries[0];
    let simd_scores = simd_engine_scores(&index, rows, query);
    let f32_scores = tv4_f32_scores(&index, rows, dim, query);
    println!(
        "score_gap fixture={fixture_mode} simd_vs_f32_max_abs={:.6} simd_vs_f32_mean_abs={:.6}",
        max_abs_diff(&simd_scores, &f32_scores),
        simd_scores
            .iter()
            .zip(&f32_scores)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / rows as f32
    );
    for (name, scores) in score_components(&codes, &scales, &centroids, dim, rows, query) {
        println!(
            "score_gap fixture={fixture_mode} {name}_vs_f32_max_abs={:.6} {name}_vs_simd_max_abs={:.6}",
            max_abs_diff(&scores, &f32_scores),
            max_abs_diff(&scores, &simd_scores)
        );
    }
}

fn parity(rows: usize, dim: usize) {
    let vectors = fixture(rows, dim, 0x24_8b_u64 + rows as u64 + dim as u64, "clustered");
    let query = fixture(1, dim, 0x51_9d_u64 + rows as u64 + dim as u64, "clustered")
        .pop()
        .expect("query");
    let (tv4, _) = tv4_engine(&vectors);
    let codes = tv4_codes(&tv4, rows, dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
    let q_rot = rotate_query(dim, &query);
    let scalar = packed4.score_all(&q_rot, Kernel::Scalar);
    let avx = packed4.score_all(&q_rot, Kernel::Avx2);
    let reference = tv4_f32_scores(&tv4, rows, dim, &query);
    println!(
        "parity4 rows={rows} dim={dim} kernel={:?} avx_vs_scalar={:.8} scalar_vs_tv4f32={:.8}",
        detect_kernel(),
        max_abs_diff(&avx, &scalar),
        max_abs_diff(&scalar, &reference)
    );

    for bits in [5usize, 8] {
        let (index, _) = ScalarIndex::encode(&vectors, bits);
        let packed = PackedIndex::from_codes(
            &index.codes,
            &index.scales,
            &index.codebook.centroids,
            dim,
            bits,
        );
        let q = index.rotate_query(&query);
        let scalar_scores = packed.score_all(&q, Kernel::Scalar);
        let avx_scores = packed.score_all(&q, Kernel::Avx2);
        let mut reference = vec![0.0f32; rows];
        for slot in 0..rows {
            reference[slot] = index.score(&q, slot);
        }
        println!(
            "parity{bits} rows={rows} dim={dim} kernel={:?} avx_vs_scalar={:.8} scalar_vs_sq={:.8} packed_bytes={}",
            detect_kernel(),
            max_abs_diff(&avx_scores, &scalar_scores),
            max_abs_diff(&scalar_scores, &reference),
            packed.packed_bytes()
        );
    }
}

fn bench(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str) {
    let vectors = fixture(rows, dim, 0x24_8b_u64 + rows as u64 + dim as u64, fixture_mode);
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
    println!(
        "setup fixture={fixture_mode} rows={rows} dim={dim} queries={queries_n} kernel={:?}",
        detect_kernel()
    );

    let (tv4, tv4_encode) = tv4_engine(&vectors);
    println!("encode fixture={fixture_mode} name=tv4 encode_ms={tv4_encode:.1}");
    print_report(
        fixture_mode,
        &evaluate("tv4_simd", &queries, &truth, &collection, |query| {
            simd_engine_scores(&tv4, rows, query)
        }),
    );
    print_report(
        fixture_mode,
        &evaluate("tv4f32", &queries, &truth, &collection, |query| {
            tv4_f32_scores(&tv4, rows, dim, query)
        }),
    );

    let codes = tv4_codes(&tv4, rows, dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
    println!(
        "storage fixture={fixture_mode} name=tv4simd_f32 packed_bytes={} retained_packed={}",
        rows * (dim / 2) + rows * 4,
        packed4.packed_bytes()
    );
    print_report(
        fixture_mode,
        &evaluate("tv4_avx_f32", &queries, &truth, &collection, |query| {
            let q_rot = rotate_query(dim, query);
            packed4.score_all(&q_rot, detect_kernel())
        }),
    );

    for bits in [5usize, 6, 8] {
        let (index, encode_ms) = ScalarIndex::encode(&vectors, bits);
        println!(
            "encode fixture={fixture_mode} name=sq{bits} encode_ms={encode_ms:.1} packed_bytes={}",
            index.packed_bytes()
        );
        print_report(
            fixture_mode,
            &evaluate(&format!("sq{bits}"), &queries, &truth, &collection, |query| {
                let q = index.rotate_query(query);
                index.score_all(&q)
            }),
        );
        if bits == 6 {
            continue;
        }
        let packed = PackedIndex::from_codes(
            &index.codes,
            &index.scales,
            &index.codebook.centroids,
            dim,
            bits,
        );
        println!(
            "storage fixture={fixture_mode} name=sq{bits}_simd packed_bytes={} retained_unpacked_codes={}",
            packed.packed_bytes(),
            index.codes.len()
        );
        print_report(
            fixture_mode,
            &evaluate(
                &format!("sq{bits}_avx"),
                &queries,
                &truth,
                &collection,
                |query| {
                    let q = index.rotate_query(query);
                    packed.score_all(&q, detect_kernel())
                },
            ),
        );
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
    let manifest = Manifest::try_from_records(rows[0].len(), Metric::Dot, records).expect("manifest");
    store.publish_version(name, &manifest).expect("publish");
}

fn historical(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str, out_dir: &PathBuf) {
    let base_rows = fixture(rows, dim, 0x24_8b_u64 + rows as u64 + dim as u64, fixture_mode);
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
    let (sq8, _) = ScalarIndex::encode(&v1, 8);
    let packed8 = PackedIndex::from_codes(
        &sq8.codes,
        &sq8.scales,
        &sq8.codebook.centroids,
        dim,
        8,
    );
    let (tv4, _) = tv4_engine(&v1);
    let codes = tv4_codes(&tv4, rows, dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);

    let mut independent_recall = 0.0;
    let mut shared_prepared_recall = 0.0;
    let mut shared_disk_recall = 0.0;
    let mut faithful_recall = 0.0;
    let mut sq8_recall = 0.0;
    let mut independent_times = Vec::new();
    let mut shared_prepared_times = Vec::new();
    let mut shared_disk_times = Vec::new();
    let mut faithful_times = Vec::new();
    let mut sq8_times = Vec::new();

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
        let q_rot = rotate_query(dim, query);
        let scores = packed4.score_all(&q_rot, detect_kernel());
        let cand = top_slots(&scores, 500.min(rows));
        let mut reranked: Vec<Hit> = cand
            .iter()
            .map(|slot| Hit {
                id: *slot as u64,
                score: vectorforge::dot(query, prepared.vector(*slot as u64).expect("v")).expect("dot"),
            })
            .collect();
        reranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        reranked.truncate(K);
        faithful_times.push(started.elapsed());
        faithful_recall += recall_ids(
            &reranked.iter().map(|h| h.id).collect::<Vec<_>>(),
            &truth[qi],
        );

        let started = Instant::now();
        let q = sq8.rotate_query(query);
        let scores = packed8.score_all(&q, detect_kernel());
        let cand = top_slots(&scores, 500.min(rows));
        let mut reranked: Vec<Hit> = cand
            .iter()
            .map(|slot| Hit {
                id: *slot as u64,
                score: vectorforge::dot(query, prepared.vector(*slot as u64).expect("v")).expect("dot"),
            })
            .collect();
        reranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        reranked.truncate(K);
        sq8_times.push(started.elapsed());
        sq8_recall += recall_ids(
            &reranked.iter().map(|h| h.id).collect::<Vec<_>>(),
            &truth[qi],
        );
    }

    let nq = queries.len() as f64;
    println!(
        "historical fixture={fixture_mode} rows={rows} independent_tv4_b500={:.4} shared_prepared_tv4_b500={:.4} shared_disk_tv4_b500={:.4} faithful4_b500={:.4} sq8_avx_b500={:.4} independent_p50_ms={:.3} shared_prepared_p50_ms={:.3} shared_disk_p50_ms={:.3} faithful4_p50_ms={:.3} sq8_avx_p50_ms={:.3}",
        independent_recall / nq,
        shared_prepared_recall / nq,
        shared_disk_recall / nq,
        faithful_recall / nq,
        sq8_recall / nq,
        ms(percentile(&mut independent_times, 50)),
        ms(percentile(&mut shared_prepared_times, 50)),
        ms(percentile(&mut shared_disk_times, 50)),
        ms(percentile(&mut faithful_times, 50)),
        ms(percentile(&mut sq8_times, 50))
    );
    let _ = fs::remove_dir_all(&scratch);
}

fn qjl_review(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str) {
    let vectors = fixture(rows, dim, 0x24_8b_u64 + rows as u64 + dim as u64, fixture_mode);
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
    let (index, encode_ms) = QjlIndex::encode(&vectors, 4);
    let query = &queries[0];
    let (q_rot, q_proj) = index.prepare_query(query);
    let slot = 0usize;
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
        "qjl_pair fixture={fixture_mode} exact={exact:.6} recon={:.6} true_residual={:.6} qjl={qjl:.6} gamma={:.6} residual_err={:.6}",
        norm * mse,
        norm * residual_true,
        index.residual_norms[slot],
        (f64::from(qjl) - exact).abs()
    );
    print_report(
        fixture_mode,
        &evaluate("qjl4", &queries, &truth, &collection, |query| {
            let (q_rot, q_proj) = index.prepare_query(query);
            index.score_all(&q_rot, &q_proj)
        }),
    );
    println!(
        "qjl_review fixture={fixture_mode} encode_ms={encode_ms:.1} packed_bytes={}",
        index.packed_bytes()
    );
}

fn main() {
    let rows = env_usize("PHASE7C_ROWS", 4_096);
    let dim = env_usize("PHASE7C_DIM", 768);
    let queries = env_usize("PHASE7C_QUERIES", 8);
    let fixture_mode = env::var("PHASE7C_FIXTURE").unwrap_or_else(|_| "clustered".to_owned());
    let mode = env::var("PHASE7C_MODE").unwrap_or_else(|_| "diagnose".to_owned());
    let out_dir = env::var_os("PHASE7C_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("vectorforge-phase7c"));
    fs::create_dir_all(&out_dir).expect("out");

    match mode.as_str() {
        "diagnose" => diagnose(rows, dim, queries, &fixture_mode),
        "parity" => parity(rows, dim),
        "bench" => bench(rows, dim, queries, &fixture_mode),
        "historical" => historical(rows, dim, queries, &fixture_mode, &out_dir),
        "qjl" => qjl_review(rows, dim, queries, &fixture_mode),
        other => panic!("unsupported mode {other}"),
    }
}
