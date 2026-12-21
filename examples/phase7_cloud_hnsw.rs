//! Matched release benchmark for VectorForge exact search and HNSW.
//! Dataset files are imported from a verified Phase 4 export.

use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;
use vectorforge::hnsw::{BuildParams, HnswIndex};
use vectorforge::{Collection, Hit, Metric};

struct Data {
    rows: usize,
    dim: usize,
    nq: usize,
    k: usize,
    vectors: Vec<f32>,
    queries: Vec<f32>,
    truth: Vec<u64>,
    collection: Collection,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("phase7 benchmark error: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 5 {
        return Err(
            "usage: phase7_cloud_hnsw <export-dir> <output-dir> <M> <run-exact:0|1>".into(),
        );
    }
    let root = PathBuf::from(&args[1]);
    let output = PathBuf::from(&args[2]);
    let m: u32 = args[3].parse().map_err(|_| "invalid M")?;
    let do_exact = args[4] == "1";
    fs::create_dir_all(&output).map_err(|e| e.to_string())?;
    let data = load(&root)?;
    println!(
        "dataset rows={} dim={} queries={} k={} metric=dot",
        data.rows, data.dim, data.nq, data.k
    );
    if do_exact {
        benchmark_exact(&data, &output)?;
    }
    if m == 0 {
        println!("hnsw_skipped,mode=exact_only");
        return Ok(());
    }
    let params = BuildParams::new(m, vectorforge::hnsw::MAX_LEVEL, 0x5646_3034_0000_0014, 128)
        .map_err(|e| format!("build params: {e:?}"))?;
    let started = Instant::now();
    let index =
        HnswIndex::build(&data.collection, params).map_err(|e| format!("HNSW build: {e:?}"))?;
    let build_ns = started.elapsed().as_nanos();
    let topology = topology_digest(&index)?;
    let footprint = index.footprint();
    let build_stats = index.stats();
    let mut degree_total = 0usize;
    let mut max_degree = 0usize;
    for node in 0..index.len() as u32 {
        let degree = index
            .neighbours(node, 0)
            .map_err(|e| format!("degree: {e:?}"))?
            .len();
        degree_total += degree;
        max_degree = max_degree.max(degree);
    }
    println!(
        "hnsw_build,m={m},build_ns={build_ns},topology_sha256={topology},graph_allocated_bytes={},adjacency_bytes={},build_scores={},build_expansions={},build_prunes={},mean_degree_layer0={:.4},max_degree_layer0={max_degree}",
        footprint.allocated_heap_bytes(),
        footprint.adjacency_allocated_bytes(),
        build_stats.score_evaluations,
        build_stats.expansions,
        build_stats.prunes,
        degree_total as f64 / index.len() as f64
    );
    append(
        &output.join("hnsw_build.csv"),
        "m,ef_construction,build_ns,topology_sha256,graph_allocated_bytes,adjacency_bytes,build_scores,build_expansions,build_prunes,mean_degree_layer0,max_degree_layer0",
        &format!(
            "{m},128,{build_ns},{topology},{},{},{},{},{},{:.4},{max_degree}",
            footprint.allocated_heap_bytes(),
            footprint.adjacency_allocated_bytes(),
            build_stats.score_evaluations,
            build_stats.expansions,
            build_stats.prunes,
            degree_total as f64 / index.len() as f64
        ),
    )?;
    let mut samples_out = String::from(
        "m,ef,trial,query,latency_ns,returned,score_evaluations,expansions,result_digest\n",
    );
    let mut summary_out = String::from(
        "m,ef,p50_ns,p95_ns,batch_qps,recall1,recall10,mean_scores,mean_expansions,mean_returned,result_digest\n",
    );
    for ef in [128u32, 256, 512, 1024, 2048, 4096] {
        if ef < data.k as u32 || ef > vectorforge::hnsw::MAX_EF_SEARCH {
            continue;
        }
        for q in data.queries.chunks_exact(data.dim).take(5) {
            black_box(
                index
                    .search(q, data.k, ef)
                    .map_err(|e| format!("warmup: {e:?}"))?,
            );
        }
        let mut all_ns = Vec::with_capacity(3 * data.nq);
        let mut recall1 = 0usize;
        let mut recall10 = 0usize;
        let mut score_sum = 0u128;
        let mut expansion_sum = 0u128;
        let mut returned_sum = 0u128;
        let mut batch_total_ns = 0u128;
        let mut reference_stats = vec![None; data.nq];
        let mut reference_query_hashes = vec![None; data.nq];
        for trial in 1..=3 {
            let batch_start = Instant::now();
            for (qi, q) in data.queries.chunks_exact(data.dim).enumerate() {
                let started = Instant::now();
                let hits = index
                    .search(q, data.k, ef)
                    .map_err(|e| format!("search: {e:?}"))?;
                let ns = started.elapsed().as_nanos();
                if hits.len() != data.k {
                    return Err(format!("short result at query {qi}: {}", hits.len()));
                }
                for hit in &hits {
                    let row = usize::try_from(hit.id).map_err(|_| "negative hit id")?;
                    if row >= data.rows {
                        return Err(format!("hit id {} is out of range", hit.id));
                    }
                    let vector = &data.vectors[row * data.dim..(row + 1) * data.dim];
                    let score = q
                        .iter()
                        .zip(vector)
                        .fold(0.0f64, |sum, (x, y)| sum + f64::from(*x) * f64::from(*y));
                    if hit.score.to_bits() != score.to_bits() {
                        return Err(format!(
                            "public score bits differ for returned id {}",
                            hit.id
                        ));
                    }
                }
                let (counted_hits, stats) = index
                    .search_with_stats(q, data.k, ef)
                    .map_err(|e| format!("counted search: {e:?}"))?;
                if hits != counted_hits {
                    return Err(format!(
                        "instrumented and public results differ at query {qi}"
                    ));
                }
                let truth = &data.truth[qi * data.k..(qi + 1) * data.k];
                if hits.first().is_some_and(|h| h.id == truth[0]) {
                    recall1 += 1;
                }
                recall10 += hits.iter().filter(|hit| truth.contains(&hit.id)).count();
                let mut query_digest = Sha256::new();
                digest_hits(&mut query_digest, &hits);
                let query_hash = hex(&query_digest.finalize());
                let counters = (stats.score_evaluations, stats.expansions, stats.returned);
                if trial == 1 {
                    reference_query_hashes[qi] = Some(query_hash.clone());
                    reference_stats[qi] = Some(counters);
                } else if reference_query_hashes[qi].as_deref() != Some(&query_hash)
                    || reference_stats[qi] != Some(counters)
                {
                    return Err(format!(
                        "result bits or traversal counters changed at query {qi}, trial {trial}"
                    ));
                }
                score_sum += stats.score_evaluations as u128;
                expansion_sum += stats.expansions as u128;
                returned_sum += stats.returned as u128;
                samples_out.push_str(&format!(
                    "{m},{ef},{trial},{qi},{ns},{},{},{},{}\n",
                    hits.len(),
                    stats.score_evaluations,
                    stats.expansions,
                    query_hash
                ));
                all_ns.push(ns);
            }
            batch_total_ns += batch_start.elapsed().as_nanos();
        }
        let mut all_query_hashes = Sha256::new();
        for query_hash in reference_query_hashes.iter().flatten() {
            all_query_hashes.update(query_hash.as_bytes());
        }
        let digest = hex(&all_query_hashes.finalize());
        let n = (3 * data.nq) as f64;
        all_ns.sort_unstable();
        let p50 = all_ns[(all_ns.len() * 50).div_ceil(100).saturating_sub(1)];
        let p95 = all_ns[(all_ns.len() * 95).div_ceil(100).saturating_sub(1)];
        let qps = (3 * data.nq) as f64 / (batch_total_ns as f64 / 1e9);
        summary_out.push_str(&format!(
            "{m},{ef},{p50},{p95},{qps:.3},{:.6},{:.6},{:.2},{:.2},{:.2},{digest}\n",
            recall1 as f64 / n,
            recall10 as f64 / (n * data.k as f64),
            score_sum as f64 / n,
            expansion_sum as f64 / n,
            returned_sum as f64 / n
        ));
        println!(
            "hnsw,m={m},ef={ef},p50_ns={p50},p95_ns={p95},batch_qps={qps:.3},recall1={:.6},recall10={:.6},mean_scores={:.2},mean_expansions={:.2},mean_returned={:.2},result_digest={digest}",
            recall1 as f64 / n,
            recall10 as f64 / (n * data.k as f64),
            score_sum as f64 / n,
            expansion_sum as f64 / n,
            returned_sum as f64 / n
        );
    }
    fs::write(output.join("hnsw_samples.csv"), samples_out).map_err(|e| e.to_string())?;
    fs::write(output.join("hnsw_summary.csv"), summary_out).map_err(|e| e.to_string())?;
    Ok(())
}

fn load(root: &Path) -> Result<Data, String> {
    let mut meta = std::collections::HashMap::new();
    for line in fs::read_to_string(root.join("export-meta.txt"))
        .map_err(|e| e.to_string())?
        .lines()
    {
        let (k, v) = line.split_once('=').ok_or("invalid metadata line")?;
        meta.insert(k.to_owned(), v.to_owned());
    }
    if meta.get("metric").map(String::as_str) != Some("dot") {
        return Err("unsupported metric; expected dot".into());
    }
    let num = |key: &str| {
        meta.get(key)
            .ok_or_else(|| format!("missing metadata {key}"))?
            .parse::<usize>()
            .map_err(|_| format!("invalid metadata {key}"))
    };
    let rows = num("rows")?;
    let dim = num("dimension")?;
    let nq = num("queries")?;
    let k = 10usize;
    let vb = fs::read(root.join("vectors.f32")).map_err(|e| e.to_string())?;
    let qb = fs::read(root.join("queries.f32")).map_err(|e| e.to_string())?;
    let tb = fs::read(root.join("exact.u64")).map_err(|e| e.to_string())?;
    if vb.len()
        != rows
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(4))
            .ok_or("vector size overflow")?
        || qb.len() != nq * dim * 4
        || tb.len() != nq * k * 8
    {
        return Err("dataset file lengths do not match metadata".into());
    }
    let actuals = [
        ("vectors.f32", hex(&Sha256::digest(&vb))),
        ("queries.f32", hex(&Sha256::digest(&qb))),
        ("exact.u64", hex(&Sha256::digest(&tb))),
    ];
    let meta_hashes = [
        ("vectors.f32", "vector_sha256"),
        ("queries.f32", "query_sha256"),
        ("exact.u64", "truth_sha256"),
    ];
    for ((name, hash), (_, field)) in actuals.iter().zip(meta_hashes) {
        if meta.get(field) != Some(hash) {
            return Err(format!("dataset checksum mismatch for {name}"));
        }
    }
    if rows == 50_000 && dim == 768 && nq == 100 {
        let expected = [
            (
                "vectors.f32",
                "0a541c92d7c29ce1cc6d04b9b9e9ca4d2f8c69652878c87c1847433e612f30f2",
                &actuals[0].1,
            ),
            (
                "queries.f32",
                "94f53fb21dc1eac3126b4da9e978e8d295f55ef5871e81eeb5b26bab02d7d588",
                &actuals[1].1,
            ),
            (
                "exact.u64",
                "901b0a7fc40bc25337bed645078db66c5b83579dbc5482d85ac8e9d082e27f99",
                &actuals[2].1,
            ),
        ];
        for (name, expected, actual) in expected {
            if actual != expected {
                return Err(format!("Phase 4 checksum mismatch for {name}: {actual}"));
            }
        }
    }
    let f32s = |bytes: &[u8]| {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect::<Vec<_>>()
    };
    let vectors = f32s(&vb);
    let queries = f32s(&qb);
    let truth = tb
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| u64::from_le_bytes(*x))
        .collect::<Vec<_>>();
    let mut collection =
        Collection::new(dim, Metric::Dot).map_err(|e| format!("collection: {e:?}"))?;
    for (row, vector) in vectors.chunks_exact(dim).enumerate() {
        collection
            .insert(row as u64, vector)
            .map_err(|e| format!("insert: {e:?}"))?;
    }
    Ok(Data {
        rows,
        dim,
        nq,
        k,
        vectors,
        queries,
        truth,
        collection,
    })
}

fn benchmark_exact(data: &Data, output: &Path) -> Result<(), String> {
    let mut samples = String::from("trial,query,latency_ns,returned,result_digest\n");
    let mut summaries =
        String::from("trial,p50_ns,p95_ns,batch_ns,qps,recall1,recall10,result_digest\n");
    for trial in 1..=3 {
        let batch = Instant::now();
        let mut latency = Vec::with_capacity(data.nq);
        let mut r1 = 0usize;
        let mut r10 = 0usize;
        let mut digest = Sha256::new();
        for (qi, q) in data.queries.chunks_exact(data.dim).enumerate() {
            let start = Instant::now();
            let hits = data
                .collection
                .search(q, data.k)
                .map_err(|e| format!("exact search: {e:?}"))?;
            let ns = start.elapsed().as_nanos();
            let gt = &data.truth[qi * data.k..(qi + 1) * data.k];
            if hits.len() != data.k || hits.iter().zip(gt).any(|(a, b)| a.id != *b) {
                return Err(format!("exact ground truth mismatch at query {qi}"));
            }
            r1 += usize::from(hits[0].id == gt[0]);
            r10 += hits.iter().filter(|h| gt.contains(&h.id)).count();
            digest_hits(&mut digest, &hits);
            latency.push(ns);
            samples.push_str(&format!(
                "{trial},{qi},{ns},{},{}\n",
                hits.len(),
                hex(&digest.clone().finalize())
            ));
        }
        let total = batch.elapsed().as_nanos();
        latency.sort_unstable();
        let p50 = latency[(latency.len() * 50).div_ceil(100) - 1];
        let p95 = latency[(latency.len() * 95).div_ceil(100) - 1];
        let hash = hex(&digest.finalize());
        summaries.push_str(&format!(
            "{trial},{p50},{p95},{total},{:.3},{:.6},{:.6},{hash}\n",
            data.nq as f64 / (total as f64 / 1e9),
            r1 as f64 / data.nq as f64,
            r10 as f64 / (data.nq * data.k) as f64
        ));
        println!(
            "exact_f64,trial={trial},p50_ns={p50},p95_ns={p95},batch_ns={total},qps={:.3},recall1={:.6},recall10={:.6},result_digest={hash}",
            data.nq as f64 / (total as f64 / 1e9),
            r1 as f64 / data.nq as f64,
            r10 as f64 / (data.nq * data.k) as f64
        );
    }
    fs::write(output.join("exact_samples.csv"), samples).map_err(|e| e.to_string())?;
    fs::write(output.join("exact_summary.csv"), summaries).map_err(|e| e.to_string())?;
    Ok(())
}

fn topology_digest(index: &HnswIndex<'_>) -> Result<String, String> {
    let mut h = Sha256::new();
    for node in 0..index.len() as u32 {
        for layer in 0..=index.highest_layer().unwrap_or(0) {
            if index.level(node).map_err(|e| format!("level: {e:?}"))? < layer {
                continue;
            }
            let ns = index
                .neighbours(node, layer)
                .map_err(|e| format!("neighbors: {e:?}"))?;
            h.update(node.to_le_bytes());
            h.update(layer.to_le_bytes());
            for n in ns {
                h.update(n.to_le_bytes());
            }
        }
    }
    Ok(hex(&h.finalize()))
}
fn digest_hits(h: &mut Sha256, hits: &[Hit]) {
    for hit in hits {
        h.update(hit.id.to_le_bytes());
        h.update(hit.score.to_bits().to_le_bytes());
    }
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn append(path: &Path, header: &str, row: &str) -> Result<(), String> {
    let content = if path.exists() {
        String::new()
    } else {
        format!("{header}\n")
    };
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    f.write_all(content.as_bytes())
        .and_then(|_| writeln!(f, "{row}"))
        .map_err(|e| e.to_string())
}
