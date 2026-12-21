use sha2::{Digest, Sha256};
use std::{env, fs, time::Instant};
use turbovec::TurboQuantIndex;

const TURBOVEC_REVISION: &str = "c3b043b992290ff223b903046af7f6683768241c";

fn percentile(values: &mut [u128], p: usize) -> u128 {
    values.sort_unstable();
    values[(values.len() * p).div_ceil(100).saturating_sub(1)]
}
fn read_f32(path: &str) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() % 4 != 0 {
        return Err(format!("bad f32 length: {path}"));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bits| f32::from_le_bytes(*bits))
        .collect())
}
fn read_u64(path: &str) -> Result<Vec<u64>, String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() % 8 != 0 {
        return Err(format!("bad u64 length: {path}"));
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bits| u64::from_le_bytes(*bits))
        .collect())
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0f) as usize] as char);
    }
    output
}

fn hex_digest(bytes: impl AsRef<[u8]>) -> String {
    let digest = Sha256::digest(bytes);
    hex_bytes(&digest)
}

fn hash_f32(values: &[f32]) -> String {
    let mut hash = Sha256::new();
    for value in values {
        hash.update(value.to_le_bytes());
    }
    hex_bytes(&hash.finalize())
}

fn hash_u64(values: &[u64]) -> String {
    let mut hash = Sha256::new();
    for value in values {
        hash.update(value.to_le_bytes());
    }
    hex_bytes(&hash.finalize())
}

fn runtime_features() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        let features = [
            ("sse2", std::is_x86_feature_detected!("sse2")),
            ("sse4.1", std::is_x86_feature_detected!("sse4.1")),
            ("avx", std::is_x86_feature_detected!("avx")),
            ("avx2", std::is_x86_feature_detected!("avx2")),
            ("fma", std::is_x86_feature_detected!("fma")),
            ("avx512f", std::is_x86_feature_detected!("avx512f")),
            ("avx512bw", std::is_x86_feature_detected!("avx512bw")),
        ];
        return features
            .into_iter()
            .filter_map(|(name, available)| available.then_some(name))
            .collect::<Vec<_>>()
            .join(",");
    }
    #[cfg(target_arch = "aarch64")]
    {
        return format!("neon={}", std::arch::is_aarch64_feature_detected!("neon"));
    }
    #[allow(unreachable_code)]
    "runtime-feature-probe-unavailable".to_string()
}

fn main() {
    if let Err(e) = run() {
        eprintln!("adapter error: {e}");
        std::process::exit(1);
    }
}
fn run() -> Result<(), String> {
    let a: Vec<String> = env::args().collect();
    if a.len() != 7 {
        return Err("usage: adapter <export-dir> <output-dir> <rows> <dim> <queries> <k>".into());
    }
    let (root, out) = (&a[1], &a[2]);
    let (rows, dim, nq, k) = (
        a[3].parse::<usize>().map_err(|_| "rows")?,
        a[4].parse::<usize>().map_err(|_| "dim")?,
        a[5].parse::<usize>().map_err(|_| "queries")?,
        a[6].parse::<usize>().map_err(|_| "k")?,
    );
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let vectors = read_f32(&format!("{root}/vectors.f32"))?;
    let queries = read_f32(&format!("{root}/queries.f32"))?;
    let truth = read_u64(&format!("{root}/exact.u64"))?;
    if vectors.len() != rows * dim || queries.len() != nq * dim || truth.len() != nq * k {
        return Err("input sizes mismatch".into());
    }
    let start = Instant::now();
    let mut index = TurboQuantIndex::new(dim, 4).map_err(|e| format!("new: {e:?}"))?;
    index.add(&vectors);
    index.prepare();
    let encode_ns = start.elapsed().as_nanos();
    let trace_enabled = env::var_os("VECTORFORGE_PHASE8_TRACE").is_some();
    let calibration = format!("{:?}", index.calibration_state());
    let encoded_sha256 = if trace_enabled {
        let encoded = index.to_bytes();
        let digest = hex_digest(&encoded);
        drop(encoded);
        let metadata = format!(
            "turbovec_version=1.1.2\nturbovec_revision={TURBOVEC_REVISION}\nrows={rows}\ndimension={dim}\nquery_count={nq}\nrequested_k={k}\nbit_width=4\ncalibration_state={calibration}\nrotation_identity=turbovec@{TURBOVEC_REVISION}:rotation.rs-fixed-seed-k2-block-hadamard\nvectors_sha256={}\nqueries_sha256={}\nground_truth_sha256={}\nserialized_bytes={}\nencoded_index_sha256={digest}\narchitecture={}\nruntime_cpu_features={}\ncompiled_target_sse2={}\ncompiled_target_avx2={}\ncompiled_target_avx512f={}\nrayon_num_threads={}\ntrace_enabled=true\nupstream_selected_kernel=not_exposed_by_public_api\n",
            hash_f32(&vectors),
            hash_f32(&queries),
            hash_u64(&truth),
            index.serialized_len(),
            env::consts::ARCH,
            runtime_features(),
            cfg!(target_feature = "sse2"),
            cfg!(target_feature = "avx2"),
            cfg!(target_feature = "avx512f"),
            env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "default".to_string()),
        );
        fs::write(format!("{out}/diagnostic.txt"), metadata).map_err(|e| e.to_string())?;
        digest
    } else {
        "not-recorded".to_string()
    };
    println!(
        "turbo_build,encode_prepare_ns={encode_ns},serialized_bytes={},encoded_index_sha256={encoded_sha256},calibration_state={calibration}",
        index.serialized_len(),
    );
    let mut candidate_trace =
        trace_enabled.then(|| String::from("query,candidate_k,rank,slot,approximate_score_bits\n"));
    let mut reranked_trace = trace_enabled
        .then(|| String::from("query,candidate_k,rank,logical_id,public_score_bits\n"));
    let mut order_digests = trace_enabled
        .then(|| String::from("query,candidate_k,candidate_order_sha256,reranked_order_sha256\n"));
    let mut csv = String::from(
        "candidate_k,search_p50_ns,search_p95_ns,rerank_p50_ns,rerank_p95_ns,search_rerank_p50_ns,search_rerank_p95_ns,search_batch_qps,search_rerank_batch_qps,candidate_recall,approx_recall1,approx_recall10,rerank_recall1,rerank_recall10,rerank_scores,serialized_bytes\n",
    );
    for candidate_k in [10usize, 50, 100, 200, 500, 1000] {
        let batch_start = Instant::now();
        let _ = index.search(&queries, candidate_k);
        let search_batch_ns = batch_start.elapsed().as_nanos();
        let mut search_samples = Vec::with_capacity(nq);
        let mut rerank_samples = Vec::with_capacity(nq);
        let mut combined_samples = Vec::with_capacity(nq);
        let (
            mut candidate_hits,
            mut approx_hits1,
            mut approx_hits10,
            mut rerank_hits1,
            mut rerank_hits10,
        ) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let combined_batch_start = Instant::now();
        for qi in 0..nq {
            let q = &queries[qi * dim..(qi + 1) * dim];
            let combined_start = Instant::now();
            let result_start = Instant::now();
            let result = index.search(q, candidate_k);
            let search_ns = result_start.elapsed().as_nanos();
            let ids = &result.indices[..result.k];
            let scores = &result.scores[..result.k];
            let mut candidate_hash = Sha256::new();
            if let Some(trace) = candidate_trace.as_mut() {
                for (rank, (&slot, &score)) in ids.iter().zip(scores).enumerate() {
                    trace.push_str(&format!(
                        "{qi},{candidate_k},{rank},{slot},{:08x}\n",
                        score.to_bits()
                    ));
                    candidate_hash.update(slot.to_le_bytes());
                    candidate_hash.update(score.to_bits().to_le_bytes());
                }
            }
            search_samples.push(search_ns);
            let gt = &truth[qi * k..(qi + 1) * k];
            candidate_hits += gt.iter().filter(|id| ids.contains(&(**id as i64))).count();
            if ids.first().is_some_and(|id| *id == gt[0] as i64) {
                approx_hits1 += 1;
            }
            for id in ids.iter().take(k) {
                if gt.contains(&(*id as u64)) {
                    approx_hits10 += 1;
                }
            }
            let rerank_start = Instant::now();
            let mut ranked = Vec::with_capacity(ids.len());
            for &slot in ids {
                let row = usize::try_from(slot).map_err(|_| "negative slot")?;
                if row >= rows {
                    return Err("slot out of bounds".into());
                }
                let v = &vectors[row * dim..(row + 1) * dim];
                let score = q.iter().zip(v).fold(0.0f64, |sum, (&query, &value)| {
                    sum + f64::from(query) * f64::from(value)
                });
                ranked.push((score, row as u64));
            }
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut reranked_hash = Sha256::new();
            if let (Some(trace), Some(digests)) = (reranked_trace.as_mut(), order_digests.as_mut())
            {
                for (rank, &(score, id)) in ranked.iter().enumerate() {
                    trace.push_str(&format!(
                        "{qi},{candidate_k},{rank},{id},{:016x}\n",
                        score.to_bits()
                    ));
                    reranked_hash.update(id.to_le_bytes());
                    reranked_hash.update(score.to_bits().to_le_bytes());
                }
                digests.push_str(&format!(
                    "{qi},{candidate_k},{},{}\n",
                    hex_bytes(&candidate_hash.finalize()),
                    hex_bytes(&reranked_hash.finalize())
                ));
            }
            rerank_samples.push(rerank_start.elapsed().as_nanos());
            combined_samples.push(combined_start.elapsed().as_nanos());
            if ranked.first().is_some_and(|(_, id)| *id == gt[0]) {
                rerank_hits1 += 1;
            }
            rerank_hits10 += ranked
                .iter()
                .take(k)
                .filter(|(_, id)| gt.contains(id))
                .count();
        }
        let rerank_batch_ns = combined_batch_start.elapsed().as_nanos();
        let (sp50, sp95) = (
            percentile(&mut search_samples, 50),
            percentile(&mut search_samples, 95),
        );
        let (rp50, rp95) = (
            percentile(&mut rerank_samples, 50),
            percentile(&mut rerank_samples, 95),
        );
        let (cp50, cp95) = (
            percentile(&mut combined_samples, 50),
            percentile(&mut combined_samples, 95),
        );
        let denom = (nq * k) as f64;
        let candidate = candidate_hits as f64 / denom;
        let approx1 = approx_hits1 as f64 / nq as f64;
        let approx10 = approx_hits10 as f64 / denom;
        let rerank1 = rerank_hits1 as f64 / nq as f64;
        let rerank10 = rerank_hits10 as f64 / denom;
        let search_qps = nq as f64 / (search_batch_ns as f64 / 1e9);
        let combined_qps = nq as f64 / (rerank_batch_ns as f64 / 1e9);
        csv.push_str(&format!("{candidate_k},{sp50},{sp95},{rp50},{rp95},{cp50},{cp95},{search_qps:.3},{combined_qps:.3},{candidate:.6},{approx1:.6},{approx10:.6},{rerank1:.6},{rerank10:.6},{},{}\n",candidate_k*nq,index.serialized_len()));
        println!(
            "turbo,candidates={candidate_k},search_p50_ns={sp50},search_p95_ns={sp95},rerank_only_p50_ns={rp50},rerank_only_p95_ns={rp95},search_plus_rerank_p50_ns={cp50},search_plus_rerank_p95_ns={cp95},search_batch_qps={search_qps:.3},search_plus_rerank_batch_qps={combined_qps:.3},candidate_recall={candidate:.6},approx_recall1={approx1:.6},approx_recall10={approx10:.6},rerank_recall1={rerank1:.6},rerank_recall10={rerank10:.6},serialized_bytes={}",
            index.serialized_len()
        );
    }
    fs::write(format!("{out}/turbo_summary.csv"), csv).map_err(|e| e.to_string())?;
    if let Some(trace) = candidate_trace {
        fs::write(format!("{out}/candidate_trace.csv"), trace).map_err(|e| e.to_string())?;
    }
    if let Some(trace) = reranked_trace {
        fs::write(format!("{out}/reranked_trace.csv"), trace).map_err(|e| e.to_string())?;
    }
    if let Some(digests) = order_digests {
        fs::write(format!("{out}/ordering_digests.csv"), digests).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::hex_digest;

    #[test]
    fn sha256_trace_digest_matches_the_standard_abc_vector() {
        assert_eq!(
            hex_digest(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
