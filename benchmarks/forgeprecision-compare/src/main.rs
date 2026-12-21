//! Focused ForgePrecision comparison. Not a production default change.

use std::time::{Duration, Instant};

use turbovec::{SearchResults, TurboQuantIndex};
use vectorforge::turbovec::{SearchPolicy, TurboVecIndex};
use vectorforge::{dot, Collection, Hit, Metric};

const K: usize = 10;
const SIZES: [usize; 3] = [500, 2_000, 3_000];

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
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

fn add_index(dim: usize, vectors: &[Vec<f32>]) -> TurboQuantIndex {
    let mut index = TurboQuantIndex::new(dim, 4).expect("index");
    let mut flat = Vec::with_capacity(vectors.len() * dim);
    for vector in vectors {
        flat.extend_from_slice(vector);
    }
    index.add(&flat);
    index.prepare();
    index
}

fn percentile_ms(times: &mut [Duration], p: f64) -> f64 {
    times.sort_unstable();
    let idx = ((p * (times.len() - 1) as f64).round() as usize).min(times.len() - 1);
    times[idx].as_secs_f64() * 1_000.0
}

fn recall_at_k(hits: &[Hit], truth: &[Hit]) -> f64 {
    let want: std::collections::HashSet<u64> = truth.iter().map(|hit| hit.id).collect();
    let got = hits.iter().filter(|hit| want.contains(&hit.id)).count();
    got as f64 / want.len().max(1) as f64
}

fn coverage(slots: &[usize], truth: &[Hit]) -> f64 {
    let got: std::collections::HashSet<u64> = slots.iter().map(|slot| *slot as u64).collect();
    let hit = truth.iter().filter(|row| got.contains(&row.id)).count();
    hit as f64 / truth.len().max(1) as f64
}

fn slots_from(result: &SearchResults, size: usize) -> Vec<usize> {
    result
        .indices
        .iter()
        .take(result.k)
        .filter(|id| **id >= 0)
        .take(size)
        .map(|id| *id as usize)
        .collect()
}

fn cpu_features() {
    #[cfg(target_arch = "x86_64")]
    {
        println!(
            "arch=x86_64 avx2={} avx512f={} avx512bw={} avx512vnni={} avx512vbmi={}",
            std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("avx512f"),
            std::arch::is_x86_feature_detected!("avx512bw"),
            std::arch::is_x86_feature_detected!("avx512vnni"),
            std::arch::is_x86_feature_detected!("avx512vbmi")
        );
        let staged_hw = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512vbmi");
        if staged_hw {
            println!("staged_pruning_hardware=avx512_planes_capable");
        } else {
            println!(
                "staged_pruning_hardware=not_avx512_planes; do not treat this run as AVX-512 staged pruning validation"
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        println!("arch=other staged_pruning_hardware=not_avx512_planes");
    }
}

fn measure_fixture(mode: &str, rows: usize, dim: usize, queries_n: usize) {
    let vectors = fixture(rows, dim, 0x24_8b_u64 + rows as u64 + dim as u64, mode);
    let queries = fixture(
        queries_n,
        dim,
        0x51_9d_u64 + rows as u64 + dim as u64,
        mode,
    );
    println!("begin fixture={mode} rows={rows} dim={dim} queries={queries_n}");
    let collection = collection(&vectors);
    let truth: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| collection.search(query, K).expect("exact"))
        .collect();
    let index = TurboVecIndex::build(&collection).expect("build");
    let compressed = add_index(dim, &vectors);

    let q0 = &queries[0];
    let staged0 = compressed
        .try_shortlist_with_mask(q0, 10, None)
        .expect("shortlist");
    let full0 = compressed
        .try_compressed_topk_with_mask(q0, 10, None)
        .expect("compressed");
    let staged_ids: Vec<i64> = staged0.indices.iter().copied().take(staged0.k).collect();
    let full_ids: Vec<i64> = full0.indices.iter().copied().take(full0.k).collect();
    println!("index_layout_planes={}", compressed.uses_planes_layout());
    println!(
        "candidate_ids_differ_on_q0={}",
        staged_ids != full_ids
    );
    let staged_path = compressed.uses_planes_layout();
    println!("staged_pruning_path_active={staged_path}");
    if !staged_path {
        println!(
            "staged_pruning_note=planes cache absent; HighRecall is not AVX-512 staged sign-plane pruning on this host"
        );
    }

    let mut exact_times = Vec::new();
    for query in &queries {
        let started = Instant::now();
        collection.search(query, K).expect("exact");
        exact_times.push(started.elapsed());
    }
    let exact_p50 = percentile_ms(&mut exact_times.clone(), 0.50);
    let exact_p95 = percentile_ms(&mut exact_times, 0.95);
    println!(
        "engine fixture={mode} name=exact_f64 recall=1.0000 coverage=1.0000 p50_ms={exact_p50:.3} p95_ms={exact_p95:.3} qps={:.3}",
        queries_n as f64 / exact_times.iter().map(|t| t.as_secs_f64()).sum::<f64>().max(1e-9)
    );

    for size in SIZES {
        for (name, policy, compressed_path) in [
            (
                "staged",
                SearchPolicy::HighRecall { size },
                false,
            ),
            (
                "compressed",
                SearchPolicy::HighRecallCompressed { size },
                true,
            ),
        ] {
            let mut e2e = Vec::new();
            let mut cand = Vec::new();
            let mut rerank = Vec::new();
            let mut recall = 0.0;
            let mut cov = 0.0;
            for (qi, query) in queries.iter().enumerate() {
                let started = Instant::now();
                let result = index
                    .search_with_policy(&collection, query, K, policy)
                    .expect("policy");
                e2e.push(started.elapsed());
                recall += recall_at_k(&result.hits, &truth[qi]);

                let c0 = Instant::now();
                let slots = if compressed_path {
                    let raw = compressed
                        .try_compressed_topk_with_mask(query, size.max(K), None)
                        .expect("compressed candidates");
                    slots_from(&raw, size.max(K))
                } else {
                    let raw = compressed
                        .try_shortlist_with_mask(query, size.max(K), None)
                        .expect("staged candidates");
                    slots_from(&raw, size.max(K))
                };
                cand.push(c0.elapsed());
                cov += coverage(&slots, &truth[qi]);

                let r0 = Instant::now();
                let mut scored: Vec<(u64, f64)> = Vec::new();
                for slot in &slots {
                    let id = *slot as u64;
                    if let Some(vector) = collection.vector(id) {
                        scored.push((id, dot(query, vector).expect("score")));
                    }
                }
                scored.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
                scored.truncate(K);
                rerank.push(r0.elapsed());
                let _ = scored;
            }
            let nq = queries_n as f64;
            let p50 = percentile_ms(&mut e2e.clone(), 0.50);
            let p95 = percentile_ms(&mut e2e.clone(), 0.95);
            let cand_p50 = percentile_ms(&mut cand.clone(), 0.50);
            let rerank_p50 = percentile_ms(&mut rerank.clone(), 0.50);
            let e2e_sum: f64 = e2e.iter().map(|t| t.as_secs_f64()).sum();
            println!(
                "engine fixture={mode} name=forgeprecision_{name} size={size} recall={:.4} coverage={:.4} p50_ms={p50:.3} p95_ms={p95:.3} cand_p50_ms={cand_p50:.3} rerank_p50_ms={rerank_p50:.3} qps={:.3} candidate_count_note=min(max(size,k),rows)",
                recall / nq,
                cov / nq,
                nq / e2e_sum.max(1e-9)
            );
        }
    }
    println!("complete fixture={mode}");
}

fn main() {
    let rows = env_usize("FORGEPRECISION_ROWS", 50_000);
    let dim = env_usize("FORGEPRECISION_DIM", 768);
    let queries = env_usize("FORGEPRECISION_QUERIES", 100);
    cpu_features();
    println!(
        "lockfile=crates/turbovec/Cargo.lock default_policy=SearchPolicy::high_recall staged"
    );
    for mode in ["clustered", "near"] {
        measure_fixture(mode, rows, dim, queries);
    }
    println!("complete");
}
