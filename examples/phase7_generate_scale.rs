//! Generate exact-ground-truth scalability fixtures for the Phase 7 runner.
#[path = "../benchmarks/hnsw.rs"]
#[allow(dead_code)]
mod hnsw;

use hnsw::{SplitMix64, fill_clustered, fill_spread};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};
use vectorforge::{Collection, Metric};

const DIM: usize = 768;
const QUERIES: usize = 100;
const K: usize = 10;
const DATA_SEED: u64 = 0x5646_3037_0000_0001;
const QUERY_SEED: u64 = 0x5646_3037_0000_0016;

fn main() {
    if let Err(error) = run() {
        eprintln!("scale fixture generation failed: {error}");
        std::process::exit(1);
    }
}
fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 {
        return Err(
            "usage: phase7_generate_scale <rows> <spread|clustered> <clusters> <output>".into(),
        );
    }
    let rows: usize = args[1].parse().map_err(|_| "rows")?;
    let shape = args[2].as_str();
    let clusters: usize = args[3].parse().map_err(|_| "clusters")?;
    let out = PathBuf::from(&args[4]);
    if rows == 0
        || (shape == "clustered" && (clusters == 0 || clusters > rows))
        || !matches!(shape, "spread" | "clustered")
    {
        return Err("invalid rows or shape parameters".into());
    }
    fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let started = Instant::now();
    let mut data_rng = SplitMix64::new(DATA_SEED ^ rows as u64);
    let vectors = if shape == "clustered" {
        fill_clustered(&mut data_rng, rows, DIM, clusters, false)
    } else {
        fill_spread(&mut data_rng, rows, DIM, false)
    };
    let mut query_rng = SplitMix64::new(QUERY_SEED ^ rows as u64);
    let queries = fill_spread(&mut query_rng, QUERIES, DIM, false);
    let mut collection =
        Collection::new(DIM, Metric::Dot).map_err(|e| format!("collection: {e:?}"))?;
    for (id, row) in vectors.as_chunks::<DIM>().0.iter().enumerate() {
        collection
            .insert(id as u64, row)
            .map_err(|e| format!("insert: {e:?}"))?;
    }
    let mut truth = Vec::with_capacity(QUERIES * K);
    for query in queries.as_chunks::<DIM>().0 {
        truth.extend(
            collection
                .search(query, K)
                .map_err(|e| format!("exact: {e:?}"))?
                .into_iter()
                .map(|hit| hit.id),
        );
    }
    let vb = f32_bytes(&vectors);
    let qb = f32_bytes(&queries);
    let tb = u64_bytes(&truth);
    let (vh, qh, th) = (
        hex(&Sha256::digest(&vb)),
        hex(&Sha256::digest(&qb)),
        hex(&Sha256::digest(&tb)),
    );
    fs::write(out.join("vectors.f32"), &vb)
        .and_then(|_| fs::write(out.join("queries.f32"), &qb))
        .and_then(|_| fs::write(out.join("exact.u64"), &tb))
        .map_err(|e| e.to_string())?;
    fs::write(out.join("export-meta.txt"),format!("rows={rows}\ndimension={DIM}\nqueries={QUERIES}\nmetric=dot\nk={K}\nvector_bytes={}\nquery_bytes={}\ntruth_bytes={}\nvector_sha256={vh}\nquery_sha256={qh}\ntruth_sha256={th}\nshape={shape}\nclusters={clusters}\ndata_seed={:#x}\nquery_seed={:#x}\n",vb.len(),qb.len(),tb.len(),DATA_SEED ^ rows as u64,QUERY_SEED ^ rows as u64)).map_err(|e|e.to_string())?;
    println!(
        "scale_fixture,rows={rows},dim={DIM},shape={shape},clusters={clusters},vector_sha256={vh},query_sha256={qh},truth_sha256={th},generation_and_truth_ns={}",
        started.elapsed().as_nanos()
    );
    Ok(())
}
fn f32_bytes(items: &[f32]) -> Vec<u8> {
    items.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn u64_bytes(items: &[u64]) -> Vec<u8> {
    items.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
