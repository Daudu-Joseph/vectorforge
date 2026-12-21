//! GloVe-100 cloud benchmark helpers.
//!
//! The authorized transform L2-normalizes each 100-d row, then
//! zero-pads to 104 dimensions. After that transform, cosine ranking
//! matches sequential `f64` dot product.

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::exact::{refine_collection, sequential_dot, ExactWorkspace, K};
use crate::{
    add_index, add_upstream, collection, cpu_line, ms, percentile, print_latency, ranked_prefix,
    recall_ids, rss_field, survival_ids,
};
use turbovec::research_shortlist::pairs;
use turbovec::TurboQuantIndex;
use vectorforge::{Collection, Hit};

pub const RAW_DIM: usize = 100;
pub const ENGINE_DIM: usize = 104;
pub const TRAIN_ROWS: usize = 50_000;
pub const QUERY_ROWS: usize = 100;
const BUDGETS: [usize; 8] = [10, 50, 100, 200, 500, 1_000, 2_000, 4_000];
const METHOD_D_SIZES: [usize; 5] = [500, 1_000, 2_000, 3_000, 4_000];
const RECALL_TARGETS: [f64; 4] = [0.90, 0.95, 0.99, 1.00];

pub fn check_transform() {
    let raw_a = sample_row(0x11);
    let raw_b = sample_row(0x22);
    let cosine = cosine_f64(&raw_a, &raw_b).expect("cosine");
    let padded_a = normalize_pad(&raw_a).expect("pad a");
    let padded_b = normalize_pad(&raw_b).expect("pad b");
    let dot = sequential_dot(&padded_a, &padded_b);
    let norm_a = sequential_dot(&padded_a, &padded_a).sqrt();
    println!(
        "glove_transform cosine_100={cosine:.12} dot_104={dot:.12} abs_diff={:.3e} norm_104={norm_a:.12} pad_zeros={}",
        (cosine - dot).abs(),
        padded_a[100..].iter().all(|value| *value == 0.0)
    );
    assert!((cosine - dot).abs() < 1e-6);
    assert!((norm_a - 1.0).abs() < 1e-5);
    assert!(padded_a[100..].iter().all(|value| *value == 0.0));
    assert!(normalize_pad(&[0.0; RAW_DIM]).is_none());
    println!("glove_check complete");
}

pub fn run(train_path: &Path, query_path: &Path, out_dir: &Path) {
    fs::create_dir_all(out_dir).expect("out");
    cpu_line();
    check_transform();
    println!(
        "glove_slice train_rows={TRAIN_ROWS} query_rows={QUERY_ROWS} raw_dim={RAW_DIM} engine_dim={ENGINE_DIM} k={K}"
    );
    let raw_train = read_f32_matrix(train_path, TRAIN_ROWS, RAW_DIM);
    let raw_queries = read_f32_matrix(query_path, QUERY_ROWS, RAW_DIM);
    let train = transform_rows(&raw_train);
    let queries = transform_rows(&raw_queries);
    validate_against_raw(&raw_train, &raw_queries, &train, &queries);

    let collection = collection(&train);
    let mut exact_times = Vec::new();
    let mut truth = Vec::with_capacity(queries.len());
    for query in &queries {
        let started = Instant::now();
        let hits = collection.search(query, K).expect("exact");
        exact_times.push(started.elapsed());
        truth.push(hits);
    }
    write_truth(out_dir, &truth);
    let truth_100: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| collection.search(query, 100).expect("exact100"))
        .collect();
    write_truth_named(out_dir, "glove_truth_top100.txt", &truth_100);
    let exact_recall = 1.0;
    print_latency(
        "engine fixture=glove100 name=exact_f64",
        &mut exact_times,
        exact_recall,
        queries.len(),
    );

    let encode_started = Instant::now();
    let internal = add_index(ENGINE_DIM, &train);
    println!(
        "encode fixture=glove100 name=internal_turbovec encode_ms={:.1} rss_kb={}",
        encode_started.elapsed().as_secs_f64() * 1_000.0,
        rss_field("VmRSS:")
    );
    let encode_started = Instant::now();
    let upstream = add_upstream(ENGINE_DIM, &train);
    println!(
        "encode fixture=glove100 name=upstream_tv4 encode_ms={:.1} rss_kb={}",
        encode_started.elapsed().as_secs_f64() * 1_000.0,
        rss_field("VmRSS:")
    );

    let internal_path = out_dir.join("internal.tv");
    let upstream_path = out_dir.join("upstream.tv");
    internal.write(&internal_path).expect("write internal");
    upstream.write(&upstream_path).expect("write upstream");
    println!(
        "storage fixture=glove100 canonical_bytes={} internal_tv_bytes={} upstream_tv_bytes={} rss_kb={}",
        TRAIN_ROWS * ENGINE_DIM * 4,
        fs::metadata(&internal_path).map(|meta| meta.len()).unwrap_or(0),
        fs::metadata(&upstream_path).map(|meta| meta.len()).unwrap_or(0),
        rss_field("VmRSS:")
    );

    let mut workspace = ExactWorkspace::new();
    let mut matched: Vec<MatchedRow> = Vec::new();
    matched.push(MatchedRow {
        engine: "exact_f64",
        budget: TRAIN_ROWS,
        recall: exact_recall,
        p50_ms: ms(percentile(&mut exact_times, 50)),
        p95_ms: ms(percentile(&mut exact_times, 95)),
        p99_ms: ms(percentile(&mut exact_times, 99)),
        qps: queries.len() as f64
            / exact_times
                .iter()
                .copied()
                .sum::<Duration>()
                .as_secs_f64()
                .max(1e-12),
    });

    sweep_rerank(
        "upstream_tv4",
        &queries,
        &truth,
        &collection,
        &mut workspace,
        |query, budget| {
            let result = upstream.search(query, budget);
            result
                .indices
                .iter()
                .take(result.k)
                .map(|slot| *slot as usize)
                .collect()
        },
        &mut matched,
    );
    sweep_rerank(
        "internal_turbovec",
        &queries,
        &truth,
        &collection,
        &mut workspace,
        |query, budget| compressed_ids(&internal, query, budget, false),
        &mut matched,
    );
    sweep_rerank(
        "adaptive_collector",
        &queries,
        &truth,
        &collection,
        &mut workspace,
        |query, budget| compressed_ids(&internal, query, budget, true),
        &mut matched,
    );
    sweep_method_d(
        &internal,
        &queries,
        &truth,
        &collection,
        &mut workspace,
        &mut matched,
    );

    for target in RECALL_TARGETS {
        print_matched(&matched, target);
    }
    println!("glove_bench complete");
}

struct MatchedRow {
    engine: &'static str,
    budget: usize,
    recall: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    qps: f64,
}

fn sweep_rerank(
    engine: &'static str,
    queries: &[Vec<f32>],
    truth: &[Vec<Hit>],
    collection: &Collection,
    workspace: &mut ExactWorkspace,
    mut candidates: impl FnMut(&[f32], usize) -> Vec<usize>,
    matched: &mut Vec<MatchedRow>,
) {
    for budget in BUDGETS {
        let mut times = Vec::new();
        let mut recall = 0.0;
        let mut survival = 0.0;
        for (qi, query) in queries.iter().enumerate() {
            let started = Instant::now();
            let cand = candidates(query, budget.min(TRAIN_ROWS));
            let hits = refine_collection(collection, query, &cand, workspace, true, false);
            times.push(started.elapsed());
            recall += recall_ids(&hits.iter().map(|hit| hit.id).collect::<Vec<_>>(), &truth[qi]);
            survival += survival_ids(&cand, &truth[qi]);
        }
        let nq = queries.len() as f64;
        print_latency(
            &format!("engine fixture=glove100 name={engine} budget={budget}"),
            &mut times,
            recall / nq,
            queries.len(),
        );
        println!(
            "survival fixture=glove100 name={engine} budget={budget} survival={:.4}",
            survival / nq
        );
        matched.push(MatchedRow {
            engine,
            budget,
            recall: recall / nq,
            p50_ms: ms(percentile(&mut times, 50)),
            p95_ms: ms(percentile(&mut times, 95)),
            p99_ms: ms(percentile(&mut times, 99)),
            qps: queries.len() as f64 / times.iter().copied().sum::<Duration>().as_secs_f64().max(1e-12),
        });
    }
}

fn sweep_method_d(
    index: &TurboQuantIndex,
    queries: &[Vec<f32>],
    truth: &[Vec<Hit>],
    collection: &Collection,
    workspace: &mut ExactWorkspace,
    matched: &mut Vec<MatchedRow>,
) {
    for size in METHOD_D_SIZES {
        let mut times = Vec::new();
        let mut recall = 0.0;
        let mut survival = 0.0;
        for (qi, query) in queries.iter().enumerate() {
            let started = Instant::now();
            let keep = method_d_ids(index, query, size);
            let hits = refine_collection(collection, query, &keep, workspace, true, false);
            times.push(started.elapsed());
            recall += recall_ids(&hits.iter().map(|hit| hit.id).collect::<Vec<_>>(), &truth[qi]);
            survival += survival_ids(&keep, &truth[qi]);
        }
        let nq = queries.len() as f64;
        print_latency(
            &format!("engine fixture=glove100 name=canonical_method_d size={size} timing=e2e scoring=canonical"),
            &mut times,
            recall / nq,
            queries.len(),
        );
        println!(
            "survival fixture=glove100 name=canonical_method_d size={size} survival={:.4}",
            survival / nq
        );
        matched.push(MatchedRow {
            engine: "canonical_method_d",
            budget: size,
            recall: recall / nq,
            p50_ms: ms(percentile(&mut times, 50)),
            p95_ms: ms(percentile(&mut times, 95)),
            p99_ms: ms(percentile(&mut times, 99)),
            qps: queries.len() as f64 / times.iter().copied().sum::<Duration>().as_secs_f64().max(1e-12),
        });
    }
}

fn print_matched(rows: &[MatchedRow], target: f64) {
    let mut engines = Vec::new();
    for row in rows {
        if !engines.contains(&row.engine) {
            engines.push(row.engine);
        }
    }
    for engine in engines {
        let chosen = rows
            .iter()
            .filter(|row| row.engine == engine && row.recall + 1e-12 >= target)
            .min_by(|left, right| {
                left.budget
                    .cmp(&right.budget)
                    .then(left.p50_ms.total_cmp(&right.p50_ms))
            });
        match chosen {
            Some(row) => println!(
                "matched_recall fixture=glove100 name={} target={target:.2} budget={} recall={:.4} e2e_p50_ms={:.3} e2e_p95_ms={:.3} e2e_p99_ms={:.3} seq_qps={:.2}",
                row.engine, row.budget, row.recall, row.p50_ms, row.p95_ms, row.p99_ms, row.qps
            ),
            None => println!(
                "matched_recall fixture=glove100 name={engine} target={target:.2} status=unmet"
            ),
        }
    }
}

fn method_d_ids(index: &TurboQuantIndex, query: &[f32], size: usize) -> Vec<usize> {
    let result = index
        .try_shortlist_with_mask(query, size, None)
        .expect("shortlist");
    let scored = pairs(&result);
    let ids: Vec<usize> = scored.iter().map(|(slot, _)| *slot).collect();
    let scores: Vec<f32> = scored.iter().map(|(_, score)| *score).collect();
    ranked_prefix(&ids, &scores, size.min(ids.len()))
}

fn compressed_ids(index: &TurboQuantIndex, query: &[f32], budget: usize, adaptive: bool) -> Vec<usize> {
    let result = if adaptive {
        index
            .try_adaptive_topk_with_mask(query, budget, None)
            .expect("adaptive")
    } else {
        index.search(query, budget)
    };
    result
        .indices
        .iter()
        .take(result.k)
        .map(|slot| *slot as usize)
        .collect()
}

fn transform_rows(rows: &[Vec<f32>]) -> Vec<Vec<f32>> {
    rows.iter()
        .map(|row| normalize_pad(row).unwrap_or_else(|| panic!("zero or non-finite GloVe row")))
        .collect()
}

fn normalize_pad(row: &[f32]) -> Option<Vec<f32>> {
    if row.len() != RAW_DIM || row.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut norm = 0.0f64;
    for value in row {
        norm += f64::from(*value) * f64::from(*value);
    }
    let norm = norm.sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return None;
    }
    let mut out = vec![0.0f32; ENGINE_DIM];
    for (slot, value) in out.iter_mut().zip(row.iter()) {
        *slot = (*value as f64 / norm) as f32;
    }
    Some(out)
}

fn cosine_f64(left: &[f32], right: &[f32]) -> Option<f64> {
    let dot = sequential_dot(left, right);
    let left_norm = sequential_dot(left, left).sqrt();
    let right_norm = sequential_dot(right, right).sqrt();
    if left_norm == 0.0 || right_norm == 0.0 {
        return None;
    }
    Some(dot / (left_norm * right_norm))
}

fn validate_against_raw(
    raw_train: &[Vec<f32>],
    raw_queries: &[Vec<f32>],
    train: &[Vec<f32>],
    queries: &[Vec<f32>],
) {
    let mut max_abs = 0.0f64;
    for qi in 0..queries.len().min(8) {
        for row in 0..train.len().min(32) {
            let cosine = cosine_f64(&raw_queries[qi], &raw_train[row]).expect("raw cosine");
            let dot = sequential_dot(&queries[qi], &train[row]);
            max_abs = max_abs.max((cosine - dot).abs());
        }
    }
    println!("glove_transform_sample max_abs={max_abs:.3e} within={}", max_abs < 1e-5);
    assert!(max_abs < 1e-5, "normalize-and-pad changed cosine scores");
}

fn read_f32_matrix(path: &Path, rows: usize, dim: usize) -> Vec<Vec<f32>> {
    let bytes = fs::read(path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    let expected = rows
        .checked_mul(dim)
        .and_then(|count| count.checked_mul(4))
        .expect("matrix bytes");
    assert_eq!(bytes.len(), expected, "unexpected matrix size {}", path.display());
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut values = Vec::with_capacity(dim);
        for col in 0..dim {
            let start = (row * dim + col) * 4;
            values.push(f32::from_le_bytes(bytes[start..start + 4].try_into().unwrap()));
        }
        out.push(values);
    }
    out
}

fn write_truth(out_dir: &Path, truth: &[Vec<Hit>]) {
    write_truth_named(out_dir, "glove_truth.txt", truth);
}

fn write_truth_named(out_dir: &Path, name: &str, truth: &[Vec<Hit>]) {
    let mut text = String::new();
    for (qi, hits) in truth.iter().enumerate() {
        text.push_str(&format!("query={qi}"));
        for hit in hits {
            text.push_str(&format!(" {}:{}", hit.id, hit.score));
        }
        text.push('\n');
    }
    fs::write(out_dir.join(name), text).expect("truth");
}

fn sample_row(mut state: u64) -> Vec<f32> {
    (0..RAW_DIM)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f64 / (1u64 << 31) as f64 - 1.0) as f32
        })
        .collect()
}
