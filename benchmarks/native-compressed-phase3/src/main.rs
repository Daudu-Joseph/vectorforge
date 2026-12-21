use std::fs;
use std::time::{Duration, Instant};

use prototype::{CompressedSegment, HistoricalSegments};
use vectorforge::turbovec::{TurboVecConfig, TurboVecIndex};
use vectorforge::{Collection, Hit, Metric};

const QUERIES: usize = 20;
const K: usize = 10;
const DIMENSIONS: [usize; 2] = [128, 768];
const ROW_COUNTS: [usize; 3] = [1_000, 10_000, 50_000];

fn next_value(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 33) as f64 / (1u64 << 31) as f64 - 1.0) as f32
}

fn fixture(rows: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut state = seed;
    (0..rows)
        .map(|_| (0..dim).map(|_| next_value(&mut state)).collect())
        .collect()
}

fn collection(rows: &[Vec<f32>], replacement: bool) -> Collection {
    let mut output = Collection::new(rows[0].len(), Metric::Dot).expect("dimension");
    for (row, vector) in rows.iter().enumerate() {
        let mut vector = vector.clone();
        if replacement && row % 10 == 0 {
            vector[0] += 0.25;
        }
        output.insert(row as u64, &vector).expect("fixture row");
    }
    output
}

fn exact(collection: &Collection, queries: &[Vec<f32>]) -> Vec<Vec<Hit>> {
    queries
        .iter()
        .map(|q| collection.search(q, K).expect("exact search"))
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

fn percentile(values: &mut [Duration], fraction: f64) -> Duration {
    values.sort_unstable();
    values[((values.len() - 1) as f64 * fraction).round() as usize]
}

fn rss_kib() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            if let Some(line) = status.lines().find(|line| line.starts_with("VmRSS:")) {
                return line
                    .split_whitespace()
                    .nth(1)
                    .and_then(|n| n.parse().ok())
                    .unwrap_or(0);
            }
        }
    }
    0
}

fn flat(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flat_map(|row| row.iter().copied()).collect()
}

fn checksum(rows: &[Vec<f32>]) -> u64 {
    rows.iter()
        .flatten()
        .fold(0xcbf29ce484222325, |hash, value| {
            value
                .to_bits()
                .to_le_bytes()
                .iter()
                .fold(hash, |hash, byte| {
                    hash.wrapping_mul(0x100000001b3)
                        .wrapping_add(u64::from(*byte))
                })
        })
}

fn rerank(indices: &[i64], rows: &[Vec<f32>], query: &[f32]) -> Vec<Hit> {
    let mut hits: Vec<Hit> = indices
        .iter()
        .filter_map(|&index| usize::try_from(index).ok())
        .filter_map(|index| rows.get(index).map(|row| (index, row)))
        .map(|(index, row)| Hit {
            id: index as u64,
            score: query
                .iter()
                .zip(row)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum(),
        })
        .collect();
    hits.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then(left.id.cmp(&right.id))
    });
    hits.truncate(K);
    hits
}

fn same_hits(left: &[Hit], right: &[Hit]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            left.id == right.id && left.score.to_bits() == right.score.to_bits()
        })
}

fn emit_engine(
    engine: &str,
    rows: &[Vec<f32>],
    queries: &[Vec<f32>],
    truth: &[Vec<Hit>],
    budget: usize,
    search: impl Fn(&[f32], usize) -> Vec<Hit>,
    build_us: u128,
) {
    let mut trials = Vec::new();
    let mut all = Vec::new();
    for _ in 0..3 {
        let batch_start = Instant::now();
        all.clear();
        for query in queries {
            let start = Instant::now();
            all.push(search(query, budget));
            trials.push(start.elapsed());
        }
        let _batch_elapsed = batch_start.elapsed();
    }
    let p50 = percentile(&mut trials.clone(), 0.50);
    let p95 = percentile(&mut trials.clone(), 0.95);
    let p99 = percentile(&mut trials, 0.99);
    let matched: f64 = all
        .iter()
        .zip(truth)
        .map(|(a, b)| recall(a, b))
        .sum::<f64>()
        / queries.len() as f64;
    let qps = queries.len() as f64 / p50.as_secs_f64();
    println!(
        "result,engine={engine},budget={budget},build_us={build_us},query_p50_us={},query_p95_us={},query_p99_us={},qps={qps:.3},recall_at_10={matched:.5},rss_kib={}",
        p50.as_micros(),
        p95.as_micros(),
        p99.as_micros(),
        rss_kib()
    );
    let _ = rows;
}

fn run_cell(rows: usize, dim: usize) {
    let vectors = fixture(rows, dim, 0x24_8b_u64 + rows as u64 + dim as u64);
    let queries = fixture(QUERIES, dim, 0x51_9d_u64 + rows as u64 + dim as u64);
    println!(
        "cell,rows={rows},dim={dim},queries={QUERIES},k={K},data_checksum={:016x},query_checksum={:016x}",
        checksum(&vectors),
        checksum(&queries)
    );
    let base = collection(&vectors, false);
    let historical = collection(&vectors, true);
    let truth_base = exact(&base, &queries);
    let truth_historical = exact(&historical, &queries);
    let flat = flat(&vectors);
    let external_build = Instant::now();
    let external = TurboVecIndex::build(&base).expect("external build");
    let external_build_us = external_build.elapsed().as_micros();
    let historical_build = Instant::now();
    let external_historical = TurboVecIndex::build(&historical).expect("historical external build");
    let historical_build_us = historical_build.elapsed().as_micros();
    let mut vendored = turbovec::TurboQuantIndex::new(dim, 4).expect("vendored external");
    let vendored_build = Instant::now();
    vendored.add(&flat);
    vendored.prepare();
    let vendored_build_us = vendored_build.elapsed().as_micros();
    let mut vendored_replacement =
        turbovec_vendored::TurboQuantIndex::new(dim, 4).expect("vendored copy");
    let vendored_copy_build = Instant::now();
    vendored_replacement.add(&flat);
    vendored_replacement.prepare();
    let vendored_copy_build_us = vendored_copy_build.elapsed().as_micros();
    let temp = std::env::temp_dir().join(format!("vectorforge-phase3-{rows}-{dim}"));
    let _ = fs::create_dir_all(&temp);
    let persisted = temp.join("external.index");
    let save_start = Instant::now();
    external.save(&persisted).expect("save external");
    let save_us = save_start.elapsed().as_micros();
    let persisted_bytes = fs::metadata(&persisted).map(|m| m.len()).unwrap_or(0);
    let reopen_start = Instant::now();
    let reopened = TurboVecIndex::open(&persisted, &base).expect("reopen external");
    let reopen_us = reopen_start.elapsed().as_micros();
    println!(
        "persist,rows={rows},dim={dim},save_us={save_us},reopen_us={reopen_us},persisted_bytes={persisted_bytes},rss_kib={}",
        rss_kib()
    );
    let fresh_probe = external
        .search(&base, &queries[0], K, TurboVecConfig::fast())
        .expect("fresh parity probe");
    let reopened_probe = reopened
        .search(&base, &queries[0], K, TurboVecConfig::fast())
        .expect("reopened parity probe");
    println!(
        "parity,engine=external,fresh_vs_reopened_ids={},fresh_vs_reopened_score_bits={},candidate_count_equal={}",
        same_hits(&fresh_probe.hits, &reopened_probe.hits),
        same_hits(&fresh_probe.hits, &reopened_probe.hits),
        fresh_probe.candidate_count == reopened_probe.candidate_count
    );
    for budget in [200usize, 500] {
        emit_engine(
            "external-base",
            &vectors,
            &queries,
            &truth_base,
            budget,
            |q, b| {
                external
                    .search(&base, q, K, TurboVecConfig::new(b).expect("budget"))
                    .expect("search")
                    .hits
            },
            external_build_us,
        );
        emit_engine(
            "external-reopened",
            &vectors,
            &queries,
            &truth_base,
            budget,
            |q, b| {
                reopened
                    .search(&base, q, K, TurboVecConfig::new(b).expect("budget"))
                    .expect("search")
                    .hits
            },
            external_build_us,
        );
        emit_engine(
            "vendored-base",
            &vectors,
            &queries,
            &truth_base,
            budget,
            |q, b| {
                let result = vendored.search(q, b);
                rerank(&result.indices[..result.k], &vectors, q)
            },
            vendored_build_us,
        );
        emit_engine(
            "vendored-identical-copy",
            &vectors,
            &queries,
            &truth_base,
            budget,
            |q, b| {
                let result = vendored_replacement.search(q, b);
                rerank(&result.indices[..result.k], &vectors, q)
            },
            vendored_copy_build_us,
        );
        emit_engine(
            "external-historical-v2",
            &vectors,
            &queries,
            &truth_historical,
            budget,
            |q, b| {
                external_historical
                    .search(&historical, q, K, TurboVecConfig::new(b).expect("budget"))
                    .expect("search")
                    .hits
            },
            historical_build_us,
        );
    }
    if rows <= 10_000 {
        let native_build = Instant::now();
        let segment_rows: Vec<Vec<(u64, Vec<f32>)>> = vectors
            .chunks((rows / 4).max(1))
            .enumerate()
            .map(|(segment, chunk)| {
                let start = segment * (rows / 4).max(1);
                chunk
                    .iter()
                    .enumerate()
                    .map(|(offset, row)| (((start + offset) as u64), row.clone()))
                    .collect()
            })
            .collect();
        let segments: Vec<_> = segment_rows
            .iter()
            .map(|chunk| CompressedSegment::build(chunk).expect("segment"))
            .collect();
        let history = HistoricalSegments::new(segments).expect("history");
        let native_build_us = native_build.elapsed().as_micros();
        for budget in [200usize, 500] {
            emit_engine(
                "native-segmented",
                &vectors,
                &queries,
                &truth_base,
                budget,
                |q, b| {
                    history
                        .search_with_budget(q, K, b)
                        .expect("native search")
                        .hits
                },
                native_build_us,
            );
        }
    } else {
        println!("skip,engine=native-segmented,reason=prototype_memory_guard");
    }
    drop(reopened);
    let _ = fs::remove_dir_all(temp);
}

fn main() {
    println!(
        "environment,os={},arch={},rust={},simd_note=TurboVec runtime dispatch",
        std::env::consts::OS,
        std::env::consts::ARCH,
        option_env!("RUSTC_VERSION").unwrap_or("runner rustc")
    );
    let limit = std::env::var("PHASE3_CELL_LIMIT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok());
    let mut completed = 0;
    for dim in DIMENSIONS {
        for rows in ROW_COUNTS {
            if limit.is_some_and(|limit| completed >= limit) {
                return;
            }
            run_cell(rows, dim);
            completed += 1;
        }
    }
}
