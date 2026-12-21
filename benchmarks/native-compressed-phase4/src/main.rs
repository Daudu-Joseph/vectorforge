use std::time::{Duration, Instant};

use prototype::{CompressedSegment, HistoricalSegments};
use vectorforge::turbovec::{TurboVecConfig, TurboVecIndex};
use vectorforge::{Collection, Hit, Metric};

const K: usize = 10;

struct VendoredWrapper {
    index: turbovec_vendored::TurboQuantIndex,
    rows: Vec<Vec<f32>>,
}

impl VendoredWrapper {
    fn search(&self, query: &[f32], budget: usize) -> Vec<Hit> {
        let result = self.index.search(query, budget);
        rerank(&result.indices[..result.k], &self.rows, query)
    }
}

fn fixture(rows: usize, dimension: usize, mut state: u64, clustered: bool) -> Vec<Vec<f32>> {
    (0..rows)
        .map(|row| {
            (0..dimension)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let value = ((state >> 33) as f64 / (1u64 << 31) as f64 - 1.0) as f32;
                    if clustered {
                        value * 0.05 + (row % 16) as f32 * 0.1
                    } else {
                        value
                    }
                })
                .collect()
        })
        .collect()
}

fn collection(rows: &[Vec<f32>]) -> Collection {
    let mut collection = Collection::new(rows[0].len(), Metric::Dot).expect("dimension");
    for (id, row) in rows.iter().enumerate() {
        collection.insert(id as u64, row).expect("row");
    }
    collection
}

fn flat(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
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
        .filter_map(|index| usize::try_from(*index).ok())
        .filter_map(|index| rows.get(index).map(|row| (index, row)))
        .map(|(index, row)| Hit {
            id: index as u64,
            score: query
                .iter()
                .zip(row)
                .map(|(left, right)| f64::from(*left) * f64::from(*right))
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

fn percentile(values: &mut [Duration], fraction: f64) -> Duration {
    values.sort_unstable();
    values[((values.len() - 1) as f64 * fraction).round() as usize]
}

fn timed(label: &str, queries: &[Vec<f32>], mut search: impl FnMut(&[f32]) -> Vec<Hit>) {
    let mut samples = Vec::with_capacity(queries.len() * 3);
    let mut completed = 0usize;
    for _ in 0..3 {
        for query in queries {
            let start = Instant::now();
            let hits = search(query);
            assert_eq!(hits.len(), K, "{label} returned the wrong hit count");
            samples.push(start.elapsed());
            completed += 1;
        }
    }
    let total = samples.iter().sum::<Duration>();
    let p50 = percentile(&mut samples.clone(), 0.50);
    let p95 = percentile(&mut samples, 0.95);
    println!(
        "timing,mode=sequential,label={label},samples={completed},p50_us={},p95_us={},total_us={},qps={:.3}",
        p50.as_micros(),
        p95.as_micros(),
        total.as_micros(),
        completed as f64 / total.as_secs_f64()
    );
}

fn timed_stages(
    label: &str,
    queries: &[Vec<f32>],
    mut candidate_search: impl FnMut(&[f32]) -> Vec<i64>,
    rows: &[Vec<f32>],
) {
    let mut candidate_samples = Vec::with_capacity(queries.len() * 3);
    let mut rerank_samples = Vec::with_capacity(queries.len() * 3);
    for _ in 0..3 {
        for query in queries {
            let start = Instant::now();
            let indices = candidate_search(query);
            candidate_samples.push(start.elapsed());
            let start = Instant::now();
            let hits = rerank(&indices, rows, query);
            rerank_samples.push(start.elapsed());
            assert_eq!(hits.len(), K, "{label} returned the wrong hit count");
        }
    }
    let candidate_p50 = percentile(&mut candidate_samples, 0.50);
    let rerank_p50 = percentile(&mut rerank_samples, 0.50);
    println!(
        "stages,label={label},candidate_p50_us={},rerank_p50_us={},combined_p50_us={}",
        candidate_p50.as_micros(),
        rerank_p50.as_micros(),
        candidate_p50.as_micros() + rerank_p50.as_micros()
    );
}

fn main() {
    let rows = std::env::var("PHASE4_ROWS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1_000usize);
    let dimension = std::env::var("PHASE4_DIM")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(128usize);
    let query_count = std::env::var("PHASE4_QUERIES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(20usize);
    let clustered = std::env::var("PHASE4_WORKLOAD").as_deref() == Ok("clustered");
    let rows_data = fixture(
        rows,
        dimension,
        0x24_8b_u64 + rows as u64 + dimension as u64,
        clustered,
    );
    let queries = fixture(
        query_count,
        dimension,
        0x51_9d_u64 + rows as u64 + dimension as u64,
        clustered,
    );
    let collection = collection(&rows_data);
    let exact_start = Instant::now();
    let exact_results: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| collection.search(query, K).expect("exact"))
        .collect();
    println!(
        "fixture,workload={},rows={rows},dimension={dimension},queries={query_count},data_checksum={:016x},query_checksum={:016x},exact_batch_us={}",
        if clustered { "clustered" } else { "spread" },
        checksum(&rows_data),
        checksum(&queries),
        exact_start.elapsed().as_micros()
    );

    let external_direct_start = Instant::now();
    let mut external_direct = turbovec::TurboQuantIndex::new(dimension, 4).expect("external");
    external_direct.add(&flat(&rows_data));
    external_direct.prepare();
    let external_direct_build_us = external_direct_start.elapsed().as_micros();
    let vendored_start = Instant::now();
    let mut vendored_direct =
        turbovec_vendored::TurboQuantIndex::new(dimension, 4).expect("vendored");
    vendored_direct.add(&flat(&rows_data));
    vendored_direct.prepare();
    let vendored_build_us = vendored_start.elapsed().as_micros();
    let wrapper_start = Instant::now();
    let external_wrapper = TurboVecIndex::build(&collection).expect("wrapper");
    let wrapper_build_us = wrapper_start.elapsed().as_micros();
    let vendored_wrapper = VendoredWrapper {
        index: vendored_direct,
        rows: rows_data.clone(),
    };
    println!(
        "build,external_direct_us={external_direct_build_us},vendored_direct_us={vendored_build_us},external_wrapper_us={wrapper_build_us}"
    );

    let probe = &queries[0];
    for budget in [200usize, 500, 1_000] {
        let external_raw = external_direct.search(probe, budget);
        let vendored_raw = vendored_wrapper.index.search(probe, budget);
        let external_hits = rerank(&external_raw.indices[..external_raw.k], &rows_data, probe);
        let vendored_hits = rerank(&vendored_raw.indices[..vendored_raw.k], &rows_data, probe);
        let candidate_ids_equal =
            external_raw.indices[..external_raw.k] == vendored_raw.indices[..vendored_raw.k];
        let score_bits_equal = external_raw.scores[..external_raw.k]
            .iter()
            .zip(&vendored_raw.scores[..vendored_raw.k])
            .all(|(left, right)| left.to_bits() == right.to_bits());
        let exact_bits_equal = external_hits
            .iter()
            .zip(&vendored_hits)
            .all(|(left, right)| {
                left.id == right.id && left.score.to_bits() == right.score.to_bits()
            });
        println!(
            "parity,budget={budget},candidate_ids_equal={candidate_ids_equal},approx_score_bits_equal={score_bits_equal},exact_rerank_bits_equal={exact_bits_equal}"
        );
        timed(&format!("external-direct-{budget}"), &queries, |query| {
            rerank(
                &external_direct.search(query, budget).indices,
                &rows_data,
                query,
            )
        });
        timed(&format!("vendored-direct-{budget}"), &queries, |query| {
            vendored_wrapper.search(query, budget)
        });
        timed(&format!("external-wrapper-{budget}"), &queries, |query| {
            external_wrapper
                .search(
                    &collection,
                    query,
                    K,
                    TurboVecConfig::new(budget).expect("budget"),
                )
                .expect("wrapper search")
                .hits
        });
        timed(&format!("exact-{budget}"), &queries, |query| {
            collection.search(query, K).expect("exact search")
        });
        timed_stages(
            &format!("external-direct-{budget}"),
            &queries,
            |query| external_direct.search(query, budget).indices,
            &rows_data,
        );
        timed_stages(
            &format!("vendored-direct-{budget}"),
            &queries,
            |query| vendored_wrapper.index.search(query, budget).indices,
            &rows_data,
        );
        let _ = exact_results.len();
    }

    if rows <= 10_000 || std::env::var_os("PHASE4_NATIVE_50K").is_some() {
        let segment_size = (rows / 4).max(1);
        let segment_rows: Vec<Vec<(u64, Vec<f32>)>> = rows_data
            .chunks(segment_size)
            .enumerate()
            .map(|(segment, chunk)| {
                let start = segment * segment_size;
                chunk
                    .iter()
                    .enumerate()
                    .map(|(offset, row)| ((start + offset) as u64, row.clone()))
                    .collect::<Vec<_>>()
            })
            .collect();
        let segments: Vec<_> = segment_rows
            .iter()
            .map(|rows| CompressedSegment::build(rows).expect("segment"))
            .collect();
        let segmented = HistoricalSegments::new(segments.clone()).expect("segmented");
        let memberships = segment_rows
            .iter()
            .map(|rows| {
                rows.iter()
                    .filter_map(|(id, _)| (id % 2 == 0).then_some(*id))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let selective = HistoricalSegments::new_with_membership(segments, memberships)
            .expect("selective membership");
        let root = std::env::temp_dir().join(format!(
            "vectorforge-phase4-native-{}-{dimension}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("native persistence directory");
        let persist_start = Instant::now();
        let mut persisted_bytes = 0u64;
        let mut reopened_segments = Vec::with_capacity(segment_rows.len());
        for (segment, rows) in segment_rows.iter().enumerate() {
            let path = root.join(format!("segment-{segment}.vfci"));
            let fresh = segmented
                .segment_for_benchmark(segment)
                .expect("segment reference");
            persisted_bytes += fresh.persisted_bytes(&path).expect("persist segment");
            let aliases = rows.iter().map(|(id, _)| vec![*id]).collect::<Vec<_>>();
            reopened_segments
                .push(CompressedSegment::open(&path, rows, &aliases).expect("reopen segment"));
        }
        let reopen_start = Instant::now();
        let reopened = HistoricalSegments::new(reopened_segments).expect("reopened history");
        let reopen_us = reopen_start.elapsed().as_micros();
        println!(
            "native_persist,segments={},persisted_bytes={persisted_bytes},save_us={},reopen_us={reopen_us}",
            segment_rows.len(),
            persist_start.elapsed().as_micros()
        );
        assert_eq!(
            segmented
                .search(&queries[0], K)
                .expect("fresh native")
                .iter()
                .map(|hit| (hit.id, hit.score.to_bits()))
                .collect::<Vec<_>>(),
            reopened
                .search(&queries[0], K)
                .expect("reopened native")
                .iter()
                .map(|hit| (hit.id, hit.score.to_bits()))
                .collect::<Vec<_>>()
        );
        timed("native-segmented-500", &queries, |query| {
            segmented
                .search_with_budget(query, K, 500)
                .expect("segmented search")
                .hits
        });
        timed("native-selective-membership-500", &queries, |query| {
            selective
                .search_with_budget(query, K, 500)
                .expect("selective search")
                .hits
        });
        std::fs::remove_dir_all(root).expect("native persistence cleanup");
    }
}
