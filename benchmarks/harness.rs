//! Exact-scan baseline. This is not part of the library API.
//!
//! Vectors come from SplitMix64. The seed is [`SEED`]. Each step adds
//! `0x9E3779B97F4A7C15`, then applies the SplitMix64 mixer. The low 24 bits of
//! each output become a value in `[-1, 1]`. Identifiers are `0..n`.
//! Rows are generated before queries, from the same generator.
//! Cosine rows and queries with a zero `f64` norm get `1.0` in the first
//! component so cosine search is defined. That repair is not a model of real
//! embeddings.

#[path = "rng.rs"]
mod rng;

pub use rng::{SEED, SplitMix64, percentile, repair_zero_norm};

use std::time::Instant;

use vectorforge::{Collection, Error, Hit, Metric};

pub fn fill_matrix(
    rng: &mut SplitMix64,
    rows: usize,
    dimension: usize,
    cosine_safe: bool,
) -> Vec<f32> {
    let mut values = Vec::with_capacity(rows * dimension);
    for _ in 0..rows {
        let start = values.len();
        for _ in 0..dimension {
            values.push(rng.next_unit());
        }
        if cosine_safe {
            repair_zero_norm(&mut values[start..]);
        }
    }
    values
}

#[derive(Clone, Copy)]
pub struct Plan {
    pub rows: usize,
    pub dimension: usize,
    pub k: usize,
    pub queries: usize,
    pub warmup: usize,
    pub metric: Metric,
}

impl Plan {
    pub fn new(
        rows: usize,
        dimension: usize,
        k: usize,
        queries: usize,
        warmup: usize,
        metric: Metric,
    ) -> Result<Self, String> {
        if rows == 0 {
            return Err("row count must be greater than zero".to_string());
        }
        if dimension == 0 {
            return Err("dimension must be greater than zero".to_string());
        }
        if k == 0 {
            return Err("k must be greater than zero".to_string());
        }
        if queries == 0 {
            return Err("measured query count must be greater than zero".to_string());
        }
        if rows.checked_mul(dimension).is_none() || queries.checked_mul(dimension).is_none() {
            return Err("row and dimension product does not fit in usize".to_string());
        }
        Ok(Self {
            rows,
            dimension,
            k,
            queries,
            warmup,
            metric,
        })
    }
}

pub struct Trial {
    pub name: String,
    pub plan: Plan,
    pub run: usize,
    pub insert_ns: u128,
    pub payload_bytes: u64,
    pub latencies_ns: Vec<u128>,
    pub hit_count: usize,
    pub errors: usize,
}

pub fn verify_hand_case() -> Result<(), String> {
    let mut collection = Collection::new(2, Metric::Dot).map_err(show_error)?;
    collection.insert(101, &[1.0, 2.0]).map_err(show_error)?;
    collection.insert(102, &[3.0, 4.0]).map_err(show_error)?;
    collection.insert(103, &[5.0, 6.0]).map_err(show_error)?;
    let hits = collection.search(&[1.0, 1.0], 2).map_err(show_error)?;
    let expected = [
        Hit {
            id: 103,
            score: 11.0,
        },
        Hit {
            id: 102,
            score: 7.0,
        },
    ];
    if hits.as_slice() != expected {
        return Err(format!("hand case returned {hits:?}"));
    }
    Ok(())
}

pub fn verify_synthetic_sample() -> Result<(), String> {
    let plan = Plan::new(16, 4, 3, 1, 0, Metric::Dot)?;
    let mut rng = SplitMix64::new(SEED);
    let matrix = fill_matrix(&mut rng, plan.rows, plan.dimension, false);
    let query = fill_matrix(&mut rng, 1, plan.dimension, false);
    let mut collection = Collection::new(plan.dimension, plan.metric).map_err(show_error)?;
    for (id, row) in matrix.chunks(plan.dimension).enumerate() {
        collection.insert(id as u64, row).map_err(show_error)?;
    }
    let actual = collection.search(&query, plan.k).map_err(show_error)?;
    let mut expected = Vec::new();
    for (id, row) in matrix.chunks(plan.dimension).enumerate() {
        let mut score = 0.0f64;
        for (left, right) in query.iter().zip(row) {
            score += f64::from(*left) * f64::from(*right);
        }
        expected.push(Hit {
            id: id as u64,
            score,
        });
    }
    expected.sort_by(|left, right| {
        let by_score = if left.score == right.score {
            std::cmp::Ordering::Equal
        } else {
            right
                .score
                .partial_cmp(&left.score)
                .expect("synthetic dot scores are finite")
        };
        by_score.then(left.id.cmp(&right.id))
    });
    expected.truncate(plan.k);
    if actual != expected {
        return Err(format!(
            "synthetic sample mismatch: {actual:?} vs {expected:?}"
        ));
    }
    Ok(())
}

pub fn run_trial(name: &str, run: usize, plan: Plan) -> Result<Trial, String> {
    let cosine_safe = plan.metric == Metric::Cosine;
    let mut rng = SplitMix64::new(SEED);
    let matrix = fill_matrix(&mut rng, plan.rows, plan.dimension, cosine_safe);
    let query_count = plan.warmup + plan.queries;
    let queries = fill_matrix(&mut rng, query_count, plan.dimension, cosine_safe);

    let started = Instant::now();
    let mut collection = Collection::new(plan.dimension, plan.metric).map_err(show_error)?;
    for (id, row) in matrix.chunks(plan.dimension).enumerate() {
        collection.insert(id as u64, row).map_err(show_error)?;
    }
    let insert_ns = started.elapsed().as_nanos();
    std::hint::black_box(collection.len());

    for query in queries.chunks(plan.dimension).take(plan.warmup) {
        let hits = collection.search(query, plan.k).map_err(show_error)?;
        std::hint::black_box(hits.len());
    }

    let mut latencies_ns = Vec::with_capacity(plan.queries);
    let mut errors = 0usize;
    let mut hit_count = 0usize;
    let expected_hits = plan.k.min(plan.rows);
    for query in queries.chunks(plan.dimension).skip(plan.warmup) {
        let started = Instant::now();
        let hits = collection.search(query, plan.k).map_err(show_error)?;
        let latency_ns = started.elapsed().as_nanos();
        std::hint::black_box(hits.first().map(|hit| (hit.id, hit.score)));
        if hits.len() != expected_hits {
            errors += 1;
        }
        hit_count = hits.len();
        latencies_ns.push(latency_ns);
    }

    let payload_bytes = (plan.rows as u64)
        .checked_mul(plan.dimension as u64)
        .and_then(|components| components.checked_mul(4))
        .ok_or("payload byte count overflow")?;
    Ok(Trial {
        name: name.to_string(),
        plan,
        run,
        insert_ns,
        payload_bytes,
        latencies_ns,
        hit_count,
        errors,
    })
}

pub fn csv_header() -> &'static str {
    "name,run,rows,dimension,k,metric,seed,warmup,queries,insert_ns,payload_bytes,search_ns,min_ns,p50_ns,p95_ns,p99_ns,max_ns,errors,hit_count"
}

pub fn csv_row(trial: &Trial) -> Result<String, String> {
    let samples = &trial.latencies_ns;
    let min_ns = samples.iter().copied().min().ok_or("no latencies")?;
    let max_ns = samples.iter().copied().max().ok_or("no latencies")?;
    let seed = format!("{SEED:#x}");
    let search_ns: u128 = samples.iter().sum();
    Ok(format!(
        "{name},{run},{rows},{dimension},{k},{metric},{seed},{warmup},{queries},{insert_ns},{payload},{search_ns},{min_ns},{p50},{p95},{p99},{max_ns},{errors},{hits}",
        name = trial.name,
        run = trial.run,
        rows = trial.plan.rows,
        dimension = trial.plan.dimension,
        k = trial.plan.k,
        metric = metric_name(trial.plan.metric),
        seed = seed,
        warmup = trial.plan.warmup,
        queries = trial.plan.queries,
        insert_ns = trial.insert_ns,
        payload = trial.payload_bytes,
        search_ns = search_ns,
        p50 = percentile(samples, 50)?,
        p95 = percentile(samples, 95)?,
        p99 = percentile(samples, 99)?,
        errors = trial.errors,
        hits = trial.hit_count,
    ))
}

pub fn metric_name(metric: Metric) -> &'static str {
    match metric {
        Metric::Dot => "dot",
        Metric::Cosine => "cosine",
        Metric::SquaredEuclidean => "squared_euclidean",
    }
}

fn show_error(error: Error) -> String {
    format!("{error:?}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix_is_stable_for_the_documented_seed() {
        let mut rng = SplitMix64::new(SEED);
        assert_eq!(rng.next_u64(), 0x5e6f52db5106ffdd);
        assert_eq!(rng.next_u64(), 0x08defc18be8ece55);
        let mut again = SplitMix64::new(SEED);
        assert_eq!(again.next_u64(), 0x5e6f52db5106ffdd);
    }

    #[test]
    fn the_same_plan_fills_the_same_bytes() {
        let mut first = SplitMix64::new(SEED);
        let mut second = SplitMix64::new(SEED);
        let left = fill_matrix(&mut first, 5, 4, true);
        let right = fill_matrix(&mut second, 5, 4, true);
        assert_eq!(left, right);
        assert!(left.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn a_zero_row_is_repaired_for_cosine() {
        let mut row = [0.0f32, 0.0, -0.0];
        repair_zero_norm(&mut row);
        assert_eq!(row[0], 1.0);
    }

    #[test]
    fn plan_rejects_empty_sizes_and_zero_k() {
        assert!(Plan::new(0, 4, 1, 1, 0, Metric::Dot).is_err());
        assert!(Plan::new(4, 0, 1, 1, 0, Metric::Dot).is_err());
        assert!(Plan::new(4, 4, 0, 1, 0, Metric::Dot).is_err());
        assert!(Plan::new(4, 4, 1, 0, 0, Metric::Dot).is_err());
    }

    #[test]
    fn percentile_uses_nearest_rank_on_a_known_list() {
        let samples = [10u128, 40, 20, 50, 30];
        assert_eq!(percentile(&samples, 50).unwrap(), 30);
        assert_eq!(percentile(&samples, 100).unwrap(), 50);
        assert_eq!(percentile(&samples, 1).unwrap(), 10);
        assert!(percentile(&[], 50).is_err());
        assert!(percentile(&samples, 0).is_err());
    }

    #[test]
    fn hand_case_and_synthetic_sample_match_independent_scores() {
        verify_hand_case().unwrap();
        verify_synthetic_sample().unwrap();
    }

    #[test]
    fn a_tiny_trial_counts_hits_without_a_timing_limit() {
        let plan = Plan::new(4, 2, 1, 2, 1, Metric::Dot).unwrap();
        let trial = run_trial("tiny", 1, plan).unwrap();
        assert_eq!(trial.errors, 0);
        assert_eq!(trial.hit_count, 1);
        assert_eq!(trial.latencies_ns.len(), 2);
        assert_eq!(trial.payload_bytes, 32);
    }

    #[test]
    fn csv_row_names_the_metric_and_the_seed() {
        let plan = Plan::new(2, 2, 1, 2, 0, Metric::Dot).unwrap();
        let trial = Trial {
            name: "tiny".to_string(),
            plan,
            run: 1,
            insert_ns: 10,
            payload_bytes: 16,
            latencies_ns: vec![5, 15],
            hit_count: 1,
            errors: 0,
        };
        let row = csv_row(&trial).unwrap();
        assert!(row.contains("tiny"));
        assert!(row.contains("dot"));
        assert!(row.contains("0x5646303400000001"));
        assert!(csv_header().contains("p50_ns"));
    }
}
