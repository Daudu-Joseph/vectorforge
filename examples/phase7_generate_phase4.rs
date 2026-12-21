//! Reproduce the Phase 4 bytes, then require their recorded SHA-256 identity.
#[path = "../benchmarks/hnsw.rs"]
#[allow(dead_code)]
mod hnsw;

use hnsw::{SplitMix64, fill_spread};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};
use vectorforge::{Collection, Metric};

const ROWS: usize = 50_000;
const DIM: usize = 768;
const QUERIES: usize = 100;
const WARMUP: usize = 5;
const K: usize = 10;
const DATA_SEED: u64 = 0x5646_3034_0000_0001;
const QUERY_SEED: u64 = 0x5646_3034_0000_0016;

fn main() {
    if let Err(error) = run() {
        eprintln!("Phase 4 reproduction failed: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let out = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("usage: phase7_generate_phase4 <output>")?,
    );
    fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let started = Instant::now();
    let mut data_rng = SplitMix64::new(DATA_SEED);
    let vectors = fill_spread(&mut data_rng, ROWS, DIM, false);
    let mut query_rng = SplitMix64::new(QUERY_SEED);
    let generated_queries = fill_spread(&mut query_rng, WARMUP + QUERIES, DIM, false);
    let queries = &generated_queries[WARMUP * DIM..];
    let mut collection =
        Collection::new(DIM, Metric::Dot).map_err(|e| format!("collection: {e:?}"))?;
    for (id, row) in vectors.as_chunks::<DIM>().0.iter().enumerate() {
        collection
            .insert(id as u64, row)
            .map_err(|e| format!("insert: {e:?}"))?;
    }
    let mut truth = Vec::with_capacity(QUERIES * K);
    for query in queries.as_chunks::<DIM>().0 {
        let hits = collection
            .search(query, K)
            .map_err(|e| format!("exact search: {e:?}"))?;
        truth.extend(hits.into_iter().map(|hit| hit.id));
    }
    let vb = f32_bytes(&vectors);
    let qb = f32_bytes(queries);
    let tb = u64_bytes(&truth);
    for (name, bytes, expected) in [
        (
            "vectors.f32",
            &vb,
            "0a541c92d7c29ce1cc6d04b9b9e9ca4d2f8c69652878c87c1847433e612f30f2",
        ),
        (
            "queries.f32",
            &qb,
            "94f53fb21dc1eac3126b4da9e978e8d295f55ef5871e81eeb5b26bab02d7d588",
        ),
        (
            "exact.u64",
            &tb,
            "901b0a7fc40bc25337bed645078db66c5b83579dbc5482d85ac8e9d082e27f99",
        ),
    ] {
        let actual = hex(&Sha256::digest(bytes));
        if actual != expected {
            return Err(format!("Phase 4 identity mismatch for {name}: {actual}"));
        }
        fs::write(out.join(name), bytes).map_err(|e| e.to_string())?;
        println!(
            "phase4_input,file={name},bytes={},sha256={actual}",
            bytes.len()
        );
    }
    let meta = format!(
        "rows={ROWS}\ndimension={DIM}\nqueries={QUERIES}\nmetric=dot\nk={K}\nvector_bytes={}\nquery_bytes={}\ntruth_bytes={}\nvector_sha256={}\nquery_sha256={}\ntruth_sha256={}\nsource=phase4-seeds-validated-by-fixed-sha256\n",
        vb.len(),
        qb.len(),
        tb.len(),
        hex(&Sha256::digest(&vb)),
        hex(&Sha256::digest(&qb)),
        hex(&Sha256::digest(&tb))
    );
    fs::write(out.join("export-meta.txt"), meta).map_err(|e| e.to_string())?;
    println!(
        "phase4_dataset_reproduction_ns={}",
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
