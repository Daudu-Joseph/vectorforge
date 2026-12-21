use std::time::{Duration, Instant};

fn fixture(rows: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut output = vec![0.0; rows * dim];
    for value in &mut output {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *value = (((state >> 33) as f64 / (1u64 << 31) as f64) - 1.0) as f32;
    }
    output
}

fn percentile(mut values: Vec<Duration>, fraction: f64) -> Duration {
    values.sort_unstable();
    let index = ((values.len().saturating_sub(1)) as f64 * fraction).round() as usize;
    values[index]
}

fn main() {
    for dim in [128usize, 768] {
        let rows = 1_000;
        let queries = fixture(64, dim, 91 + dim as u64);
        let data = fixture(rows, dim, 17 + dim as u64);

        let external_start = Instant::now();
        let mut external = turbovec_external::TurboQuantIndex::new(dim, 4).expect("external");
        external.add(&data);
        external.prepare();
        let external_build = external_start.elapsed();

        let vendored_start = Instant::now();
        let mut vendored = turbovec_vendored::TurboQuantIndex::new(dim, 4).expect("vendored");
        vendored.add(&data);
        vendored.prepare();
        let vendored_build = vendored_start.elapsed();

        let mut external_trials = Vec::new();
        let mut vendored_trials = Vec::new();
        for _ in 0..5 {
            let start = Instant::now();
            let external_result = external.search(&queries, 10);
            external_trials.push(start.elapsed());
            let start = Instant::now();
            let vendored_result = vendored.search(&queries, 10);
            vendored_trials.push(start.elapsed());
            assert_eq!(external_result.indices, vendored_result.indices);
            assert_eq!(
                external_result
                    .scores
                    .iter()
                    .map(|score| score.to_bits())
                    .collect::<Vec<_>>(),
                vendored_result
                    .scores
                    .iter()
                    .map(|score| score.to_bits())
                    .collect::<Vec<_>>()
            );
        }

        println!(
            "dim={dim} rows={rows} external_build_us={} vendored_build_us={} external_p50_us={} external_p95_us={} vendored_p50_us={} vendored_p95_us={}",
            external_build.as_micros(),
            vendored_build.as_micros(),
            percentile(external_trials.clone(), 0.50).as_micros(),
            percentile(external_trials, 0.95).as_micros(),
            percentile(vendored_trials.clone(), 0.50).as_micros(),
            percentile(vendored_trials, 0.95).as_micros(),
        );
    }
}
