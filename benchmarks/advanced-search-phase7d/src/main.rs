#![allow(clippy::needless_range_loop)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(clippy::neg_cmp_op_on_partial_ord)]
#![allow(clippy::ptr_arg)]

mod int16;
mod pack;
mod scalar;
mod simd;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use int16::{Int16Index, int16_dot_bound, int16_dot_fits_i64};
use scalar::ScalarIndex;
use sha2::{Digest, Sha256};
use simd::{Kernel, PackedIndex, avx2_available, avx512_available, detect_kernel, max_abs_diff};
use turbovec::TurboQuantIndex;
use vectorforge::turbovec::{TurboVecConfig, TurboVecIndex, TurboVecVersionedIndex};
use vectorforge::{Collection, ContentId, Hit, LogicalRecord, Manifest, Metric, VersionStore};

const K: usize = 10;
const BUDGETS: [usize; 5] = [50, 200, 500, 1_000, 2_000];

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

fn status_kb(prefix: &str) -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix(prefix) {
                    return rest
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                }
            }
        }
    }
    let _ = prefix;
    0
}

fn peak_rss_kb() -> u64 {
    status_kb("VmHWM:")
}

fn retained_rss_kb() -> u64 {
    status_kb("VmRSS:")
}

fn file_bytes(path: &std::path::Path) -> u64 {
    fs::metadata(path).map(|meta| meta.len()).unwrap_or(0)
}

fn cpu_line() {
    println!(
        "cpu kernel={:?} avx2={} avx512f={} planes_env={}",
        detect_kernel(),
        avx2_available(),
        avx512_available(),
        env::var("TURBOVEC_4BIT_PLANES").unwrap_or_else(|_| "unset".to_owned())
    );
}

fn rerank(collection: &Collection, query: &[f32], candidates: &[usize]) -> Vec<Hit> {
    let mut hits: Vec<Hit> = candidates
        .iter()
        .map(|slot| Hit {
            id: *slot as u64,
            score: vectorforge::dot(query, collection.vector(*slot as u64).expect("v"))
                .expect("dot"),
        })
        .collect();
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    hits.truncate(K);
    hits
}

struct EngineTimes {
    scan: Vec<Duration>,
    select: Vec<Duration>,
    rerank: Vec<Duration>,
    e2e: Vec<Duration>,
    recall: f64,
    survival: [f64; 5],
}

fn measure_score_engine(
    queries: &[Vec<f32>],
    truth: &[Vec<Hit>],
    collection: &Collection,
    budget: usize,
    mut score_query: impl FnMut(&[f32]) -> Vec<f32>,
) -> EngineTimes {
    let mut times = EngineTimes {
        scan: Vec::new(),
        select: Vec::new(),
        rerank: Vec::new(),
        e2e: Vec::new(),
        recall: 0.0,
        survival: [0.0; 5],
    };
    for (qi, query) in queries.iter().enumerate() {
        let e2e_started = Instant::now();
        let scan_started = Instant::now();
        let scores = score_query(query);
        times.scan.push(scan_started.elapsed());
        let select_started = Instant::now();
        let candidates = top_slots(&scores, budget.min(scores.len()));
        times.select.push(select_started.elapsed());
        for (bi, b) in BUDGETS.iter().enumerate() {
            let mut hits = 0usize;
            for hit in &truth[qi] {
                let rank = scores
                    .iter()
                    .enumerate()
                    .filter(|(other, score)| {
                        score.total_cmp(&scores[hit.id as usize]).is_gt()
                            || (score.total_cmp(&scores[hit.id as usize]).is_eq()
                                && *other < hit.id as usize)
                    })
                    .count();
                if rank < *b {
                    hits += 1;
                }
            }
            times.survival[bi] += hits as f64;
        }
        let rerank_started = Instant::now();
        let hits = rerank(collection, query, &candidates);
        times.rerank.push(rerank_started.elapsed());
        times.e2e.push(e2e_started.elapsed());
        times.recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);
    }
    let nq = queries.len() as f64;
    times.recall /= nq;
    for value in &mut times.survival {
        *value /= nq * K as f64;
    }
    times
}

fn print_engine(fixture: &str, name: &str, budget: usize, times: &mut EngineTimes, nq: usize) {
    let elapsed: Duration = times.e2e.iter().copied().sum();
    let qps = if elapsed.as_secs_f64() > 0.0 {
        nq as f64 / elapsed.as_secs_f64()
    } else {
        0.0
    };
    println!(
        "engine fixture={fixture} name={name} budget={budget} recall={:.4} surv50={:.4} surv200={:.4} surv500={:.4} scan_p50_ms={:.3} scan_p95_ms={:.3} scan_p99_ms={:.3} select_p50_ms={:.3} rerank_p50_ms={:.3} rerank_p95_ms={:.3} rerank_p99_ms={:.3} e2e_p50_ms={:.3} e2e_p95_ms={:.3} e2e_p99_ms={:.3} seq_qps={:.2} rss_kb={} retained_kb={}",
        times.recall,
        times.survival[0],
        times.survival[1],
        times.survival[2],
        ms(percentile(&mut times.scan, 50)),
        ms(percentile(&mut times.scan, 95)),
        ms(percentile(&mut times.scan, 99)),
        ms(percentile(&mut times.select, 50)),
        ms(percentile(&mut times.rerank, 50)),
        ms(percentile(&mut times.rerank, 95)),
        ms(percentile(&mut times.rerank, 99)),
        ms(percentile(&mut times.e2e, 50)),
        ms(percentile(&mut times.e2e, 95)),
        ms(percentile(&mut times.e2e, 99)),
        qps,
        peak_rss_kb(),
        retained_rss_kb()
    );
}

fn check() {
    cpu_line();
    assert!(int16_dot_fits_i64(768));
    assert!(int16_dot_bound(768) > i128::from(i32::MAX));
    assert!(int16_dot_fits_i64(65_536));
    assert!(!int16_dot_fits_i64(usize::MAX / 1024));
    println!(
        "bound dim=768 int16_dot_max={} fits_i64={} exceeds_i32={}",
        int16_dot_bound(768),
        int16_dot_fits_i64(768),
        int16_dot_bound(768) > i128::from(i32::MAX)
    );
    println!(
        "bound dim=65536 fits_i64={} dim_overflow_fits_i64={}",
        int16_dot_fits_i64(65_536),
        int16_dot_fits_i64(usize::MAX / 1024)
    );

    let rows = 512;
    let dim = 768;
    let vectors = fixture(
        rows,
        dim,
        0x24_8b_u64 + rows as u64 + dim as u64,
        "clustered",
    );
    let query = fixture(1, dim, 0x51_9d, "clustered").remove(0);
    let (sq8, _) = ScalarIndex::encode(&vectors, 8);
    let packed8 = PackedIndex::from_codes(&sq8.codes, &sq8.scales, &sq8.codebook.centroids, dim, 8);
    let q8 = sq8.rotate_query(&query);
    let scalar = packed8.score_all(&q8, Kernel::Scalar);
    let avx2 = packed8.score_all(&q8, Kernel::Avx2);
    let avx512 = packed8.score_all(&q8, Kernel::Avx512);
    println!(
        "parity8 avx2_vs_scalar={:.8} avx512_request_vs_scalar={:.8} avx512_executed={}",
        max_abs_diff(&avx2, &scalar),
        max_abs_diff(&avx512, &scalar),
        avx512_available()
    );
    assert!(max_abs_diff(&avx2, &scalar) < 0.01);
    assert!(max_abs_diff(&avx512, &scalar) < 0.01);
    if !avx512_available() {
        assert_eq!(avx512, avx2);
        println!("fallback avx512_request_used_avx2=true");
    } else {
        println!("avx512_executed=true");
    }
    if !avx2_available() {
        assert_eq!(avx2, scalar);
        println!("fallback avx2_request_used_scalar=true");
    }

    for dim_edge in [16usize, 32, 48] {
        let edge_rows = 32;
        let edge_vectors = fixture(edge_rows, dim_edge, 0x11_u64 + dim_edge as u64, "spread");
        let edge_query = fixture(1, dim_edge, 0x22, "spread").remove(0);
        let (edge_sq8, _) = ScalarIndex::encode(&edge_vectors, 8);
        let edge_packed = PackedIndex::from_codes(
            &edge_sq8.codes,
            &edge_sq8.scales,
            &edge_sq8.codebook.centroids,
            dim_edge,
            8,
        );
        let edge_q = edge_sq8.rotate_query(&edge_query);
        let edge_scalar = edge_packed.score_all(&edge_q, Kernel::Scalar);
        let edge_avx2 = edge_packed.score_all(&edge_q, Kernel::Avx2);
        let edge_avx512 = edge_packed.score_all(&edge_q, Kernel::Avx512);
        println!(
            "parity8_dim dim={dim_edge} avx2_vs_scalar={:.8} avx512_request_vs_scalar={:.8}",
            max_abs_diff(&edge_avx2, &edge_scalar),
            max_abs_diff(&edge_avx512, &edge_scalar)
        );
        assert!(max_abs_diff(&edge_avx2, &edge_scalar) < 0.01);
        assert!(max_abs_diff(&edge_avx512, &edge_scalar) < 0.01);
    }

    let tv4 = add_index(dim, &vectors);
    let codes = tv4_codes(&tv4, rows, dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
    let q4 = rotate_query(dim, &query);
    let f32_scores = packed4.score_all(&q4, Kernel::Scalar);
    let int16 = Int16Index::from_tv4(&codes, tv4.scales(), &centroids, dim);
    let i_scalar = int16.score_all(&q4, Kernel::Scalar);
    let i_avx2 = int16.score_all(&q4, Kernel::Avx2);
    let i_avx512 = int16.score_all(&q4, Kernel::Avx512);
    println!(
        "parity4i16 avx2_vs_scalar={:.8} avx512_request_vs_scalar={:.8} f32_vs_int16={:.8}",
        max_abs_diff(&i_avx2, &i_scalar),
        max_abs_diff(&i_avx512, &i_scalar),
        max_abs_diff(&f32_scores, &i_scalar)
    );
    assert!(max_abs_diff(&i_avx2, &i_scalar) < 0.05);
    assert!(max_abs_diff(&i_avx512, &i_scalar) < 0.05);
    if !avx512_available() {
        assert!(max_abs_diff(&i_avx512, &i_avx2) < 0.05);
    }

    let bad = std::panic::catch_unwind(|| {
        let _ = PackedIndex::from_codes(&[0u8; 4], &[1.0], &[0.0; 16], 7, 4);
    });
    println!("malformed packed_dim_mismatch_panicked={}", bad.is_err());
    let short_codes = std::panic::catch_unwind(|| {
        let _ = PackedIndex::from_codes(&[0u8; 3], &[1.0], &[0.0; 16], 4, 4);
    });
    println!(
        "malformed packed_short_codes_panicked={}",
        short_codes.is_err()
    );
    println!("check complete");
}

fn bench(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str, out_dir: &PathBuf) {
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
    let calib = fixture(8, dim, 0x71_aa_u64 + rows as u64, fixture_mode);
    println!(
        "setup fixture={fixture_mode} rows={rows} dim={dim} queries={queries_n} calib={} vectors_sha256={} queries_sha256={}",
        calib.len(),
        checksum(&vectors),
        checksum(&queries)
    );
    let collection = collection(&vectors);
    let truth: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| collection.search(query, K).expect("exact"))
        .collect();

    let exact_started = Instant::now();
    let mut exact_times = Vec::new();
    let mut exact_recall = 0.0;
    for (qi, query) in queries.iter().enumerate() {
        let started = Instant::now();
        let hits = collection.search(query, K).expect("exact");
        exact_times.push(started.elapsed());
        exact_recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);
    }
    let exact_elapsed = exact_started.elapsed();
    println!(
        "engine fixture={fixture_mode} name=exact_f64 budget=all recall={:.4} e2e_p50_ms={:.3} e2e_p95_ms={:.3} e2e_p99_ms={:.3} seq_qps={:.2} rss_kb={} retained_kb={}",
        exact_recall / queries.len() as f64,
        ms(percentile(&mut exact_times, 50)),
        ms(percentile(&mut exact_times, 95)),
        ms(percentile(&mut exact_times, 99)),
        queries.len() as f64 / exact_elapsed.as_secs_f64(),
        peak_rss_kb(),
        retained_rss_kb()
    );

    let encode_started = Instant::now();
    let tv4 = add_index(dim, &vectors);
    println!(
        "encode fixture={fixture_mode} name=internal_tv4 encode_ms={:.1}",
        encode_started.elapsed().as_secs_f64() * 1_000.0
    );
    let persist_dir = out_dir.join(format!("persist-{}-{}", fixture_mode, std::process::id()));
    let _ = fs::remove_dir_all(&persist_dir);
    fs::create_dir_all(&persist_dir).expect("persist");
    let tv4_path = persist_dir.join("internal.tv");
    tv4.write(&tv4_path).expect("persist tv4");
    let encode_started = Instant::now();
    let upstream = add_upstream(dim, &vectors);
    println!(
        "encode fixture={fixture_mode} name=upstream_tv4 encode_ms={:.1}",
        encode_started.elapsed().as_secs_f64() * 1_000.0
    );
    let encode_started = Instant::now();
    let vf = TurboVecIndex::build(&collection).expect("vf");
    println!(
        "encode fixture={fixture_mode} name=phase6_internal encode_ms={:.1}",
        encode_started.elapsed().as_secs_f64() * 1_000.0
    );
    let vf_path = persist_dir.join("phase6.vfci");
    vf.save(&vf_path).expect("persist phase6");

    let mut vf_times = EngineTimes {
        scan: Vec::new(),
        select: Vec::new(),
        rerank: Vec::new(),
        e2e: Vec::new(),
        recall: 0.0,
        survival: [0.0; 5],
    };
    for (qi, query) in queries.iter().enumerate() {
        let started = Instant::now();
        let hits = vf
            .search(
                &collection,
                query,
                K,
                TurboVecConfig::new(500).expect("budget"),
            )
            .expect("search");
        vf_times.e2e.push(started.elapsed());
        vf_times.scan.push(Duration::ZERO);
        vf_times.select.push(Duration::ZERO);
        vf_times.rerank.push(Duration::ZERO);
        vf_times.recall += recall_ids(
            &hits.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            &truth[qi],
        );
    }
    vf_times.recall /= queries.len() as f64;
    print_engine(
        fixture_mode,
        "phase6_internal",
        500,
        &mut vf_times,
        queries.len(),
    );

    let mut up_times = vf_times_blank();
    for (qi, query) in queries.iter().enumerate() {
        let started = Instant::now();
        let result = upstream.search(query, 500);
        let candidates: Vec<usize> = result
            .indices
            .iter()
            .take(result.k)
            .map(|slot| *slot as usize)
            .collect();
        let hits = rerank(&collection, query, &candidates);
        up_times.e2e.push(started.elapsed());
        up_times.recall += recall_ids(&hits.iter().map(|h| h.id).collect::<Vec<_>>(), &truth[qi]);
    }
    up_times.recall /= queries.len() as f64;
    print_engine(
        fixture_mode,
        "upstream_tv4",
        500,
        &mut up_times,
        queries.len(),
    );

    let codes = tv4_codes(&tv4, rows, dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
    let int16 = Int16Index::from_tv4(&codes, tv4.scales(), &centroids, dim);
    println!(
        "storage fixture={fixture_mode} name=tv4 packed_bytes={} persisted_bytes={} phase6_persisted_bytes={} int16_bytes={}",
        packed4.packed_bytes(),
        file_bytes(&tv4_path),
        file_bytes(&vf_path),
        int16.packed_bytes()
    );

    let mut times = measure_score_engine(&queries, &truth, &collection, 500, |query| {
        packed4.score_all(&rotate_query(dim, query), Kernel::Avx2)
    });
    print_engine(
        fixture_mode,
        "faithful4_avx2",
        500,
        &mut times,
        queries.len(),
    );
    let mut times = measure_score_engine(&queries, &truth, &collection, 500, |query| {
        packed4.score_all(&rotate_query(dim, query), Kernel::Avx512)
    });
    print_engine(
        fixture_mode,
        "faithful4_avx512_request",
        500,
        &mut times,
        queries.len(),
    );
    let mut times = measure_score_engine(&queries, &truth, &collection, 500, |query| {
        int16.score_all(&rotate_query(dim, query), detect_kernel())
    });
    print_engine(fixture_mode, "tv4_int16", 500, &mut times, queries.len());

    let (sq8, sq8_encode) = ScalarIndex::encode(&vectors, 8);
    let packed8 = PackedIndex::from_codes(&sq8.codes, &sq8.scales, &sq8.codebook.centroids, dim, 8);
    let sq8_path = persist_dir.join("sq8.codes");
    fs::write(&sq8_path, &packed8.packed).expect("persist sq8");
    println!(
        "encode fixture={fixture_mode} name=sq8 encode_ms={sq8_encode:.1} packed_bytes={} persisted_bytes={}",
        sq8.packed_bytes(),
        file_bytes(&sq8_path)
    );
    let mut times = measure_score_engine(&queries, &truth, &collection, 500, |query| {
        packed8.score_all(&sq8.rotate_query(query), Kernel::Avx2)
    });
    print_engine(fixture_mode, "sq8_avx2", 500, &mut times, queries.len());
    let mut times = measure_score_engine(&queries, &truth, &collection, 500, |query| {
        packed8.score_all(&sq8.rotate_query(query), Kernel::Avx512)
    });
    print_engine(fixture_mode, "sq8_avx512", 500, &mut times, queries.len());
    let mut times = measure_score_engine(&queries, &truth, &collection, 50, |query| {
        packed8.score_all(&sq8.rotate_query(query), Kernel::Avx512)
    });
    print_engine(fixture_mode, "sq8_avx512", 50, &mut times, queries.len());

    let threads = env_usize("PHASE7D_THREADS", 2).max(1);
    let started = Instant::now();
    thread::scope(|scope| {
        let chunk = queries.len().div_ceil(threads);
        for part in queries.chunks(chunk) {
            let packed8 = &packed8;
            let sq8 = &sq8;
            let collection = &collection;
            scope.spawn(move || {
                for query in part {
                    let scores = packed8.score_all(&sq8.rotate_query(query), detect_kernel());
                    let candidates = top_slots(&scores, 500.min(scores.len()));
                    let _ = rerank(collection, query, &candidates);
                }
            });
        }
    });
    let elapsed = started.elapsed();
    println!(
        "concurrent fixture={fixture_mode} name=sq8 threads={threads} qps={:.2} elapsed_ms={:.3} rss_kb={} retained_kb={}",
        queries.len() as f64 / elapsed.as_secs_f64(),
        ms(elapsed),
        peak_rss_kb(),
        retained_rss_kb()
    );
    let started = Instant::now();
    thread::scope(|scope| {
        let chunk = queries.len().div_ceil(threads);
        for part in queries.chunks(chunk) {
            let int16 = &int16;
            let collection = &collection;
            scope.spawn(move || {
                for query in part {
                    let scores = int16.score_all(&rotate_query(dim, query), detect_kernel());
                    let candidates = top_slots(&scores, 500.min(scores.len()));
                    let _ = rerank(collection, query, &candidates);
                }
            });
        }
    });
    let elapsed = started.elapsed();
    println!(
        "concurrent fixture={fixture_mode} name=tv4_int16 threads={threads} qps={:.2} elapsed_ms={:.3} rss_kb={} retained_kb={}",
        queries.len() as f64 / elapsed.as_secs_f64(),
        ms(elapsed),
        peak_rss_kb(),
        retained_rss_kb()
    );
    let _ = fs::remove_dir_all(&persist_dir);
}

fn vf_times_blank() -> EngineTimes {
    EngineTimes {
        scan: vec![Duration::ZERO; 0],
        select: Vec::new(),
        rerank: Vec::new(),
        e2e: Vec::new(),
        recall: 0.0,
        survival: [0.0; 5],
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

fn historical(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str, out_dir: &PathBuf) {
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
    let truth: Vec<Vec<Hit>> = queries
        .iter()
        .map(|query| prepared.search(query, K).expect("exact"))
        .collect();
    println!(
        "hist_setup fixture={fixture_mode} rows={rows} queries={queries_n} v1_sha256={}",
        checksum(&v1)
    );

    let mut independent_times = Vec::new();
    let mut shared_prepared_times = Vec::new();
    let mut shared_disk_times = Vec::new();
    let mut independent_recall = 0.0;
    let mut shared_prepared_recall = 0.0;
    let mut shared_disk_recall = 0.0;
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
    }
    let nq = queries.len() as f64;
    println!(
        "historical fixture={fixture_mode} independent_recall={:.4} shared_prepared_recall={:.4} shared_disk_recall={:.4} independent_p50_ms={:.3} independent_p95_ms={:.3} independent_p99_ms={:.3} shared_prepared_p50_ms={:.3} shared_prepared_p95_ms={:.3} shared_prepared_p99_ms={:.3} shared_disk_p50_ms={:.3} shared_disk_p95_ms={:.3} shared_disk_p99_ms={:.3} rss_kb={} retained_kb={}",
        independent_recall / nq,
        shared_prepared_recall / nq,
        shared_disk_recall / nq,
        ms(percentile(&mut independent_times, 50)),
        ms(percentile(&mut independent_times, 95)),
        ms(percentile(&mut independent_times, 99)),
        ms(percentile(&mut shared_prepared_times, 50)),
        ms(percentile(&mut shared_prepared_times, 95)),
        ms(percentile(&mut shared_prepared_times, 99)),
        ms(percentile(&mut shared_disk_times, 50)),
        ms(percentile(&mut shared_disk_times, 95)),
        ms(percentile(&mut shared_disk_times, 99)),
        peak_rss_kb(),
        retained_rss_kb()
    );
    let _ = fs::remove_dir_all(&scratch);
}

fn survival_against(ids: &std::collections::HashSet<usize>, truth: &[Hit]) -> f64 {
    truth
        .iter()
        .filter(|hit| ids.contains(&(hit.id as usize)))
        .count() as f64
}

fn planes(rows: usize, dim: usize, queries_n: usize, fixture_mode: &str, out_dir: &PathBuf) {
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
    let scratch = out_dir.join(format!("planes-{}-{}", fixture_mode, std::process::id()));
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
    let tv4 = add_index(dim, &v1);
    let codes = tv4_codes(&tv4, rows, dim);
    let (_, centroids) = tv4.codebook_for_write();
    let packed4 = PackedIndex::from_codes(&codes, tv4.scales(), &centroids, dim, 4);
    let (sq8, _) = ScalarIndex::encode(&v1, 8);
    let packed8 = PackedIndex::from_codes(&sq8.codes, &sq8.scales, &sq8.codebook.centroids, dim, 8);
    println!(
        "planes_setup fixture={fixture_mode} rows={rows} queries={queries_n} kernel={:?} avx512f={} planes_env={} v1_sha256={} queries_sha256={}",
        detect_kernel(),
        avx512_available(),
        env::var("TURBOVEC_4BIT_PLANES").unwrap_or_else(|_| "unset".to_owned()),
        checksum(&v1),
        checksum(&queries)
    );

    let mut independent_recall = 0.0;
    let mut shared_prepared_recall = 0.0;
    let mut shared_disk_recall = 0.0;
    let mut shortlist_surv = 0.0;
    let mut compressed_surv = 0.0;
    let mut exhaustive_surv = 0.0;
    let mut faithful_surv = 0.0;
    let mut sq8_surv = 0.0;
    let mut planes_seen = 0usize;
    let mut traced = 0usize;
    let mut independent_times = Vec::new();
    let mut shared_prepared_times = Vec::new();
    let mut shared_disk_times = Vec::new();
    for (qi, query) in queries.iter().enumerate() {
        turbovec::research_trace::enable_stage_trace();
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
        if let Some(trace) = turbovec::research_trace::take_stage_trace() {
            traced += 1;
            if trace.planes {
                planes_seen += 1;
            }
            let short: std::collections::HashSet<usize> = trace.shortlist.iter().copied().collect();
            let compressed: std::collections::HashSet<usize> = trace
                .compressed_topk
                .iter()
                .filter(|id| **id >= 0)
                .map(|id| *id as usize)
                .collect();
            shortlist_surv += survival_against(&short, &truth[qi]);
            compressed_surv += survival_against(&compressed, &truth[qi]);
            if qi == 0 {
                println!(
                    "trace fixture={fixture_mode} path=independent planes={} k={} n_allowed={} s_len={} mid_len={} t_len={} shortlist={} after_full={} topk={}",
                    trace.planes,
                    trace.k,
                    trace.n_allowed,
                    trace.s_len,
                    trace.mid_len,
                    trace.t_len,
                    trace.shortlist.len(),
                    trace.after_full.len(),
                    trace.compressed_topk.len()
                );
            }
        }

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

        let faithful = packed4.score_all(&rotate_query(dim, query), Kernel::Avx2);
        let sq8_scores = packed8.score_all(&sq8.rotate_query(query), detect_kernel());
        let exhaustive = tv4.search(query, rows);
        let mut ranked: Vec<(usize, f32)> = exhaustive
            .indices
            .iter()
            .zip(exhaustive.scores.iter())
            .filter(|(slot, _)| **slot >= 0)
            .map(|(slot, score)| (*slot as usize, *score))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let exhaustive_ids: std::collections::HashSet<usize> = ranked
            .iter()
            .take(500.min(rows))
            .map(|(slot, _)| *slot)
            .collect();
        let faithful_ids: std::collections::HashSet<usize> =
            top_slots(&faithful, 500.min(rows)).into_iter().collect();
        let sq8_ids: std::collections::HashSet<usize> =
            top_slots(&sq8_scores, 500.min(rows)).into_iter().collect();
        exhaustive_surv += survival_against(&exhaustive_ids, &truth[qi]);
        faithful_surv += survival_against(&faithful_ids, &truth[qi]);
        sq8_surv += survival_against(&sq8_ids, &truth[qi]);
    }
    let nq = queries.len() as f64;
    let denom = nq * K as f64;
    println!(
        "planes fixture={fixture_mode} rows={rows} queries={queries_n} kernel={:?} traced={traced} planes_seen={planes_seen} independent_recall={:.4} shared_prepared_recall={:.4} shared_disk_recall={:.4} production_shortlist_survival={:.4} production_compressed_survival={:.4} exhaustive_tv4_b500_survival={:.4} faithful4_b500_survival={:.4} sq8_b500_survival={:.4} independent_p50_ms={:.3} independent_p95_ms={:.3} independent_p99_ms={:.3} shared_prepared_p50_ms={:.3} shared_disk_p50_ms={:.3} rss_kb={} retained_kb={}",
        detect_kernel(),
        independent_recall / nq,
        shared_prepared_recall / nq,
        shared_disk_recall / nq,
        shortlist_surv / denom,
        compressed_surv / denom,
        exhaustive_surv / denom,
        faithful_surv / denom,
        sq8_surv / denom,
        ms(percentile(&mut independent_times, 50)),
        ms(percentile(&mut independent_times, 95)),
        ms(percentile(&mut independent_times, 99)),
        ms(percentile(&mut shared_prepared_times, 50)),
        ms(percentile(&mut shared_disk_times, 50)),
        peak_rss_kb(),
        retained_rss_kb()
    );
    let _ = fs::remove_dir_all(&scratch);
}

fn main() {
    let rows = env_usize("PHASE7D_ROWS", 4_096);
    let dim = env_usize("PHASE7D_DIM", 768);
    let queries = env_usize("PHASE7D_QUERIES", 8);
    let fixture_mode = env_string("PHASE7D_FIXTURE", "clustered");
    let mode = env_string("PHASE7D_MODE", "check");
    let out_dir = env::var_os("PHASE7D_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("vectorforge-phase7d"));
    fs::create_dir_all(&out_dir).expect("out");
    match mode.as_str() {
        "check" => check(),
        "bench" => bench(rows, dim, queries, &fixture_mode, &out_dir),
        "historical" => historical(rows, dim, queries, &fixture_mode, &out_dir),
        "planes" => planes(rows, dim, queries, &fixture_mode, &out_dir),
        other => panic!("unsupported mode {other}"),
    }
}
