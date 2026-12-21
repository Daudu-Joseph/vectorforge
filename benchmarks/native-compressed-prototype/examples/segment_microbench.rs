use std::time::{Duration, Instant};

use vectorforge_native_compressed_prototype::{CompressedSegment, HistoricalSegments};

fn fixture(rows: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut state = seed;
    (0..rows)
        .map(|_| {
            (0..dim)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    (((state >> 33) as f64 / (1u64 << 31) as f64) - 1.0) as f32
                })
                .collect()
        })
        .collect()
}

fn percentile(mut values: Vec<Duration>, fraction: f64) -> Duration {
    values.sort_unstable();
    let index = ((values.len().saturating_sub(1)) as f64 * fraction).round() as usize;
    values[index]
}

fn main() {
    let rows = fixture(1_000, 128, 71);
    let query = rows[0].clone();
    for segment_count in [1usize, 4, 10] {
        let mut segments = Vec::new();
        let per_segment = rows.len().div_ceil(segment_count);
        let build_start = Instant::now();
        for (segment_index, chunk) in rows.chunks(per_segment).enumerate() {
            let segment_rows: Vec<(u64, Vec<f32>)> = chunk
                .iter()
                .enumerate()
                .map(|(offset, row)| ((segment_index * per_segment + offset) as u64, row.clone()))
                .collect();
            segments.push(CompressedSegment::build(&segment_rows).expect("segment"));
        }
        let view = HistoricalSegments::new(segments).expect("view");
        let build = build_start.elapsed();
        let mut timings = Vec::new();
        for _ in 0..5 {
            let start = Instant::now();
            let result = view.search(&query, 10).expect("search");
            assert_eq!(result[0].id, 0);
            timings.push(start.elapsed());
        }
        println!(
            "segments={segment_count} rows={} build_ms={} p50_us={} p95_us={}",
            view.len(),
            build.as_millis(),
            percentile(timings.clone(), 0.50).as_micros(),
            percentile(timings, 0.95).as_micros(),
        );
    }
}
