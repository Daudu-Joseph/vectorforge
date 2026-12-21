use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

use sha2::{Digest, Sha256};
use vectorforge::{ContentId, Hit, LogicalRecord, Manifest, Metric, VersionStore};
use vectorforge_phase7_turbovec_adapter::segment_cache::ValidatedSegmentCache;
use vectorforge_phase7_turbovec_adapter::stored::{
    PayloadSource, PreparedSnapshot, SearchPolicy, SearchTrace, SharedIndexGeneration,
};

fn read_f32(path: &str) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|error| format!("{path}: {error}"))?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{path}: byte length is not divisible by four"));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bits| f32::from_le_bytes(*bits))
        .collect())
}

fn percentile(values: &mut [u128], percentile: usize) -> u128 {
    values.sort_unstable();
    values[(values.len() * percentile).div_ceil(100).saturating_sub(1)]
}

fn linux_rss_kib() -> Option<usize> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmRSS:")?
                .split_whitespace()
                .next()?
                .parse::<usize>()
                .ok()
        })
}

fn digest_f32(values: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_le_bytes());
    }
    let mut text = String::with_capacity(64);
    for byte in hasher.finalize() {
        use std::fmt::Write as _;
        let _ = write!(text, "{byte:02x}");
    }
    text
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

fn concurrent_worker(
    snapshot: &PreparedSnapshot<'_>,
    queries: &[f32],
    truth: &[Vec<Hit>],
    query_count: usize,
    k: usize,
    source: PayloadSource,
    parity: usize,
) -> Result<Vec<(u128, bool, usize)>, String> {
    let mut measurements = Vec::new();
    for query_index in (parity..query_count).step_by(2) {
        let query = &queries.as_chunks::<768>().0[query_index];
        let started = Instant::now();
        let result = snapshot
            .search(query, k, 100, SearchPolicy::AdaptiveMasked, source)
            .map_err(|error| format!("concurrent search: {error:?}"))?;
        let elapsed = started.elapsed().as_nanos();
        let expected = &truth[query_index];
        let exact = result.hits.len() == expected.len()
            && result.hits.iter().zip(expected).all(|(left, right)| {
                left.id == right.id && left.score.to_bits() == right.score.to_bits()
            });
        let strict_hits = result
            .hits
            .iter()
            .take(k)
            .filter(|hit| expected.iter().take(k).any(|item| item.id == hit.id))
            .count();
        measurements.push((elapsed, exact, strict_hits));
    }
    Ok(measurements)
}

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 6 {
        return Err(
            "usage: phase8c_stored <phase4-export> <output-dir> <sizes-csv> <query-count> <k>"
                .into(),
        );
    }
    let source = &args[1];
    let output = &args[2];
    let snapshot_version =
        env::var("VECTORFORGE_PHASE8C_SNAPSHOT").unwrap_or_else(|_| "v2".to_string());
    let other_version = match snapshot_version.as_str() {
        "v1" => "v2",
        "v2" => "v1",
        _ => return Err("snapshot version must be v1 or v2".into()),
    };
    let sizes: Vec<usize> = args[3]
        .split(',')
        .map(|size| size.parse().map_err(|_| format!("invalid size {size}")))
        .collect::<Result<_, _>>()?;
    let query_count: usize = args[4].parse().map_err(|_| "invalid query count")?;
    let k: usize = args[5].parse().map_err(|_| "invalid k")?;
    if query_count == 0 || k == 0 || sizes.is_empty() {
        return Err("sizes, query count and k must be positive".into());
    }
    fs::create_dir_all(output).map_err(|error| error.to_string())?;
    fs::write(
        format!("{output}/phase8c-snapshot.txt"),
        format!("snapshot_version={snapshot_version}\nother_version={other_version}\n"),
    )
    .map_err(|error| error.to_string())?;
    let vector_path = format!("{source}/vectors.f32");
    let query_path = format!("{source}/queries.f32");
    let vectors = read_f32(&vector_path)?;
    let queries = read_f32(&query_path)?;
    if vectors.len() % 768 != 0 || queries.len() % 768 != 0 {
        return Err("Phase 4 input dimensions are not 768".into());
    }
    let available_rows = vectors.len() / 768;
    let available_queries = queries.len() / 768;
    if query_count > available_queries || sizes.iter().any(|size| *size > available_rows) {
        return Err("requested rows or queries exceed the source export".into());
    }
    let vector_sha256 = digest_f32(&vectors);
    let query_sha256 = digest_f32(&queries);
    let csv_path = format!("{output}/phase8c-measurements.csv");
    let mut csv = File::create(&csv_path).map_err(|error| error.to_string())?;
    let mut metadata = File::create(format!("{output}/phase8c-dataset-metadata.csv"))
        .map_err(|error| error.to_string())?;
    let mut ground_truth = File::create(format!("{output}/phase8c-groundtruth.csv"))
        .map_err(|error| error.to_string())?;
    let mut generation_summary = File::create(format!("{output}/phase8c-generation-summary.csv"))
        .map_err(|error| error.to_string())?;
    let mut concurrency = File::create(format!("{output}/phase8c-concurrency.csv"))
        .map_err(|error| error.to_string())?;
    writeln!(metadata, "dataset_rows,store_create_and_publish_ns,exact_prepare_ns,exact_components_capacity_bytes,exact_ids_capacity_bytes,exact_map_buckets,vector_prefix_sha256,dimension,query_count,k")
        .map_err(|error| error.to_string())?;
    writeln!(
        ground_truth,
        "dataset_rows,query_index,rank,logical_id,score_bits"
    )
    .map_err(|error| error.to_string())?;
    writeln!(generation_summary, "dataset_rows,representation,build_ns,encode_operations,copied_compressed_bytes,retained_serialized_index_bytes,generation_id")
        .map_err(|error| error.to_string())?;
    writeln!(csv, "dataset_rows,trial,representation,build_ns,extension_copy_bytes,encode_operations,serialized_index_bytes,snapshot_cache_ns,mapping_bytes,cache_payload_bytes,source,policy,candidate_budget,query_count,p50_ns,p95_ns,cold_first_query_ns,warm_p50_ns,warm_p95_ns,qps,strict_recall_at_k,exact_equal_queries,unique_scores,payloads_read,payload_retrieval_ns,rerank_expand_ns,index_control_ns,completion_exact_fallbacks,segment_cache_capacity_bytes,segment_cache_warmup_ns,segment_cache_hits,segment_cache_misses,segment_cache_evictions,segment_cache_bypasses,segment_cache_verified_segments,segment_cache_verified_bytes,segment_cache_verification_ns,segment_cache_resident_bytes,segment_cache_peak_resident_bytes,segment_cache_resident_segments")
        .map_err(|error| error.to_string())?;
    writeln!(concurrency, "dataset_rows,representation,snapshot,source,trial,threads,query_count,elapsed_ns,p50_ns,p95_ns,qps,strict_recall_at_10,exact_equal_queries,segment_cache_capacity_bytes,segment_cache_warmup_ns,segment_cache_hits,segment_cache_misses,segment_cache_evictions,segment_cache_verified_bytes,segment_cache_verification_ns,segment_cache_resident_bytes,segment_cache_peak_resident_bytes")
        .map_err(|error| error.to_string())?;
    fs::write(
        format!("{output}/input-checksums.txt"),
        format!("vectors_f32_sha256={vector_sha256}\nqueries_f32_sha256={query_sha256}\nsource_rows={available_rows}\ndimension=768\nsource_queries={available_queries}\nmeasured_queries={query_count}\nk={k}\n"),
    )
    .map_err(|error| error.to_string())?;

    for rows in sizes {
        let start = Instant::now();
        let store_root =
            env::var("VECTORFORGE_PHASE8C_STORE_ROOT").unwrap_or_else(|_| output.to_string());
        fs::create_dir_all(&store_root).map_err(|error| error.to_string())?;
        let store_path = format!("{store_root}/store-{rows}");
        let mut store = VersionStore::open(&store_path, 768).map_err(|error| error.to_string())?;
        let base = &vectors[..rows * 768];
        let refs: Vec<&[f32]> = base
            .as_chunks::<768>()
            .0
            .iter()
            .map(|row| &row[..])
            .collect();
        store
            .objects_mut()
            .put_batch(&refs)
            .map_err(|error| error.to_string())?;
        let v1_records = records(base, rows)?;
        let v1 = Manifest::try_from_records(768, Metric::Dot, v1_records)
            .map_err(|error| error.to_string())?;
        store
            .publish_version("v1", &v1)
            .map_err(|error| error.to_string())?;

        let mut next = base.to_vec();
        for row in (0..rows).step_by(10) {
            let coordinate = row * 768;
            next[coordinate] += 0.013;
        }
        let v2_records = records(&next, rows)?;
        let v2 = Manifest::try_from_records(768, Metric::Dot, v2_records)
            .map_err(|error| error.to_string())?;
        let next_refs: Vec<&[f32]> = next
            .as_chunks::<768>()
            .0
            .iter()
            .map(|row| &row[..])
            .collect();
        store
            .objects_mut()
            .put_batch(&next_refs)
            .map_err(|error| error.to_string())?;
        store
            .publish_version("v2", &v2)
            .map_err(|error| error.to_string())?;
        let store_prepare_ns = start.elapsed().as_nanos();

        let exact_prepare_start = Instant::now();
        let oracle = store
            .prepare_version(&snapshot_version)
            .map_err(|error| error.to_string())?;
        let exact_prepare_ns = exact_prepare_start.elapsed().as_nanos();
        let mut truth = Vec::with_capacity(query_count);
        for query in queries.as_chunks::<768>().0.iter().take(query_count) {
            truth.push(
                oracle
                    .search(query, k)
                    .map_err(|error| format!("{error:?}"))?,
            );
        }
        let exact_storage = oracle.storage();
        writeln!(
            metadata,
            "{rows},{store_prepare_ns},{exact_prepare_ns},{},{},{},{},768,{query_count},{k}",
            exact_storage.component_bytes_capacity(),
            exact_storage.id_bytes_capacity(),
            exact_storage.id_map_buckets,
            digest_f32(base)
        )
        .map_err(|error| error.to_string())?;
        for (query_index, hits) in truth.iter().enumerate() {
            for (rank, hit) in hits.iter().enumerate() {
                writeln!(
                    ground_truth,
                    "{rows},{query_index},{rank},{},{:016x}",
                    hit.id,
                    hit.score.to_bits()
                )
                .map_err(|error| error.to_string())?;
            }
        }
        metadata.flush().map_err(|error| error.to_string())?;
        ground_truth.flush().map_err(|error| error.to_string())?;
        csv.flush().map_err(|error| error.to_string())?;

        let build_only = env::var_os("VECTORFORGE_PHASE8C_BUILD_ONLY").is_some();
        let exact_trials = if build_only { 0..0 } else { 0..3 };
        for trial in exact_trials {
            let mut samples = Vec::with_capacity(query_count);
            let mut exact_equal = 0usize;
            let batch_start = Instant::now();
            for (query_index, query) in queries
                .as_chunks::<768>()
                .0
                .iter()
                .take(query_count)
                .enumerate()
            {
                let started = Instant::now();
                let result = oracle
                    .search(query, k)
                    .map_err(|error| format!("exact query: {error:?}"))?;
                samples.push(started.elapsed().as_nanos());
                if result.len() == truth[query_index].len()
                    && result.iter().zip(&truth[query_index]).all(|(left, right)| {
                        left.id == right.id && left.score.to_bits() == right.score.to_bits()
                    })
                {
                    exact_equal += 1;
                }
            }
            let batch_ns = batch_start.elapsed().as_nanos();
            let cold_first_query_ns = samples.first().copied().unwrap_or(0);
            let mut warm_samples = samples.iter().copied().skip(1).collect::<Vec<_>>();
            let p50 = percentile(&mut samples, 50);
            let p95 = percentile(&mut samples, 95);
            let warm_p50_ns = if warm_samples.is_empty() {
                0
            } else {
                percentile(&mut warm_samples, 50)
            };
            let warm_p95_ns = if warm_samples.is_empty() {
                0
            } else {
                percentile(&mut warm_samples, 95)
            };
            let qps = query_count as f64 * 1e9 / batch_ns.max(1) as f64;
            let exact_retained_bytes =
                exact_storage.component_bytes_capacity() + exact_storage.id_bytes_capacity();
            writeln!(
                csv,
                "{rows},{trial},vectorforge-exact-prepared,{exact_prepare_ns},0,0,0,0,{exact_retained_bytes},0,prepared-exact,exact,0,{query_count},{p50},{p95},{cold_first_query_ns},{warm_p50_ns},{warm_p95_ns},{qps:.3},1.000000,{exact_equal},{},0,0,{batch_ns},0,0,0,0,0,0,0,0,0,0,0,0,0,0",
                query_count * rows,
            )
            .map_err(|error| error.to_string())?;
            csv.flush().map_err(|error| error.to_string())?;
        }
        if env::var_os("VECTORFORGE_PHASE8C_EXACT_ONLY").is_some() {
            println!("completed exact-only rows={rows} exact_prepare_ns={exact_prepare_ns}");
            continue;
        }
        if env::var_os("VECTORFORGE_PHASE8D_PERSISTENCE").is_some() {
            let build_start = Instant::now();
            let fresh = SharedIndexGeneration::build(&store, &["v1", "v2"])
                .map_err(|error| format!("build derived generation: {error:?}"))?;
            let build_ns = build_start.elapsed().as_nanos();
            let derived_path = format!("{store_path}/derived/shared-v1-v2.vfci");
            let save_start = Instant::now();
            fresh
                .save_derived(&derived_path)
                .map_err(|error| format!("save derived: {error:?}"))?;
            let save_ns = save_start.elapsed().as_nanos();
            let file_bytes = fs::metadata(&derived_path)
                .map_err(|error| error.to_string())?
                .len();
            let reopen_start = Instant::now();
            let reopened =
                SharedIndexGeneration::load_derived(&derived_path, &store, &["v1", "v2"])
                    .map_err(|error| format!("reopen derived: {error:?}"))?;
            let reopen_ns = reopen_start.elapsed().as_nanos();
            if fresh.id() != reopened.id() || reopened.encoding_operations() != 0 {
                return Err("reopened generation changed identity or re-encoded payloads".into());
            }
            let rebuild_start = Instant::now();
            let rebuilt = SharedIndexGeneration::build(&store, &["v1", "v2"])
                .map_err(|error| format!("rebuild derived: {error:?}"))?;
            let rebuild_ns = rebuild_start.elapsed().as_nanos();
            if rebuilt.id() != fresh.id() {
                return Err("rebuild identity differs".into());
            }
            let mut persisted = File::create(format!("{output}/phase8d-persistence.csv"))
                .map_err(|error| error.to_string())?;
            writeln!(persisted, "snapshot,representation,budget,trial,queries,build_ns,save_ns,reopen_ns,rebuild_ns,persisted_bytes,serialized_index_bytes,encoding_operations,p50_ns,p95_ns,qps,recall_at_10,exact_equal_queries,exact_fallbacks,process_rss_kib")
                .map_err(|error| error.to_string())?;
            for (representation, generation) in [("fresh", &fresh), ("reopened", &reopened)] {
                let snapshot = generation
                    .snapshot(&store, &snapshot_version, false)
                    .map_err(|error| format!("persisted snapshot: {error:?}"))?;
                for budget in [200usize, 500] {
                    for trial in 0..3 {
                        let mut times = Vec::with_capacity(query_count);
                        let mut strict_hits = 0usize;
                        let mut equal = 0usize;
                        let mut fallbacks = 0usize;
                        let batch_start = Instant::now();
                        for (query_index, query) in queries
                            .as_chunks::<768>()
                            .0
                            .iter()
                            .take(query_count)
                            .enumerate()
                        {
                            let started = Instant::now();
                            let result = snapshot
                                .search(
                                    query,
                                    k,
                                    budget,
                                    SearchPolicy::AdaptiveMasked,
                                    PayloadSource::DirectObjectStore,
                                )
                                .map_err(|error| format!("persisted search: {error:?}"))?;
                            times.push(started.elapsed().as_nanos());
                            strict_hits += result
                                .hits
                                .iter()
                                .take(k)
                                .filter(|hit| {
                                    truth[query_index]
                                        .iter()
                                        .take(k)
                                        .any(|expected| expected.id == hit.id)
                                })
                                .count();
                            equal += usize::from(
                                result.hits.len() == truth[query_index].len()
                                    && result.hits.iter().zip(&truth[query_index]).all(
                                        |(left, right)| {
                                            left.id == right.id
                                                && left.score.to_bits() == right.score.to_bits()
                                        },
                                    ),
                            );
                            fallbacks += usize::from(matches!(result.evidence.completion,
                                Some(vectorforge_phase7_turbovec_adapter::stored::SearchCompletion::ExactFallback)));
                        }
                        let batch_ns = batch_start.elapsed().as_nanos();
                        let p50 = percentile(&mut times, 50);
                        let p95 = percentile(&mut times, 95);
                        writeln!(persisted, "{snapshot_version},{representation},{budget},{trial},{query_count},{build_ns},{save_ns},{reopen_ns},{rebuild_ns},{file_bytes},{},{},{p50},{p95},{:.3},{:.6},{equal},{fallbacks},{}",
                            generation.serialized_bytes(), generation.encoding_operations(),
                            query_count as f64 * 1e9 / batch_ns.max(1) as f64,
                            strict_hits as f64 / (query_count * k) as f64,
                            linux_rss_kib().unwrap_or(0))
                            .map_err(|error| error.to_string())?;
                        persisted.flush().map_err(|error| error.to_string())?;
                    }
                }
            }
            let fallback_queries = query_count.min(10);
            for trial in 0..3 {
                let mut times = Vec::with_capacity(fallback_queries);
                let start = Instant::now();
                for (query_index, query) in queries
                    .as_chunks::<768>()
                    .0
                    .iter()
                    .take(fallback_queries)
                    .enumerate()
                {
                    let query_start = Instant::now();
                    let result = SharedIndexGeneration::search_or_exact(
                        None,
                        &store,
                        &snapshot_version,
                        query,
                        k,
                        0,
                    )
                    .map_err(|error| format!("exact fallback: {error:?}"))?;
                    times.push(query_start.elapsed().as_nanos());
                    if !matches!(result.evidence.completion, Some(vectorforge_phase7_turbovec_adapter::stored::SearchCompletion::ExactFallback))
                        || result.hits.len() != truth[query_index].len()
                        || result.hits.iter().zip(&truth[query_index]).any(|(left,right)|
                            left.id != right.id || left.score.to_bits() != right.score.to_bits()) {
                        return Err("exact fallback did not reproduce exact oracle".into());
                    }
                }
                let elapsed = start.elapsed().as_nanos();
                let p50 = percentile(&mut times, 50);
                let p95 = percentile(&mut times, 95);
                writeln!(persisted, "{snapshot_version},exact-fallback,0,{trial},{fallback_queries},{build_ns},{save_ns},{reopen_ns},{rebuild_ns},{file_bytes},0,0,{p50},{p95},{:.3},1.000000,{fallback_queries},{fallback_queries},{}",
                    fallback_queries as f64 * 1e9 / elapsed.max(1) as f64,
                    linux_rss_kib().unwrap_or(0))
                    .map_err(|error| error.to_string())?;
                persisted.flush().map_err(|error| error.to_string())?;
            }
            for budget in [200usize, 500] {
                let fresh_snapshot = fresh
                    .snapshot(&store, &snapshot_version, false)
                    .map_err(|error| format!("fresh parity snapshot: {error:?}"))?;
                let reopened_snapshot = reopened
                    .snapshot(&store, &snapshot_version, false)
                    .map_err(|error| format!("reopened parity snapshot: {error:?}"))?;
                for (query_index, query) in queries
                    .as_chunks::<768>()
                    .0
                    .iter()
                    .take(query_count)
                    .enumerate()
                {
                    let left = fresh_snapshot
                        .search(
                            query,
                            k,
                            budget,
                            SearchPolicy::AdaptiveMasked,
                            PayloadSource::DirectObjectStore,
                        )
                        .map_err(|error| format!("fresh parity search: {error:?}"))?;
                    let right = reopened_snapshot
                        .search(
                            query,
                            k,
                            budget,
                            SearchPolicy::AdaptiveMasked,
                            PayloadSource::DirectObjectStore,
                        )
                        .map_err(|error| format!("reopened parity search: {error:?}"))?;
                    if left.hits.len() != right.hits.len()
                        || left
                            .hits
                            .iter()
                            .zip(&right.hits)
                            .any(|(a, b)| a.id != b.id || a.score.to_bits() != b.score.to_bits())
                    {
                        return Err(format!(
                            "persisted parity mismatch version={snapshot_version} budget={budget} query={query_index}"
                        ));
                    }
                }
            }
            continue;
        }
        if env::var_os("VECTORFORGE_PHASE8C_ACCURACY").is_some() {
            if query_count < 2 || !query_count.is_multiple_of(2) {
                return Err("accuracy mode requires an even query count of at least two".into());
            }
            let shared = SharedIndexGeneration::build(&store, &["v1", "v2"])
                .map_err(|error| format!("shared accuracy index: {error:?}"))?;
            let snapshot = shared
                .snapshot(&store, &snapshot_version, false)
                .map_err(|error| format!("accuracy snapshot: {error:?}"))?;
            let mut accuracy = File::create(format!("{output}/phase8c-accuracy.csv"))
                .map_err(|error| error.to_string())?;
            let mut traces = File::create(format!("{output}/phase8c-candidate-traces.csv"))
                .map_err(|error| error.to_string())?;
            writeln!(accuracy, "snapshot,split,budget,trial,query_count,p50_ns,p95_ns,qps,recall_at_10,exact_equal_queries,exact_fallbacks,serialized_index_bytes,process_rss_kib")
                .map_err(|error| error.to_string())?;
            writeln!(traces, "snapshot,budget,query_index,split,mode,candidate_slots,logical_ids,score_bits,strict_hits,truth_candidates_present,all_candidates_visible,sequential_concurrent_equal,approximate_score_bits")
                .map_err(|error| error.to_string())?;
            let query_rows = queries.as_chunks::<768>().0;
            let midpoint = query_count / 2;
            for budget in [100usize, 200, 500, 1000] {
                for (split, range) in [
                    ("calibration", 0..midpoint),
                    ("confirmation", midpoint..query_count),
                ] {
                    for trial in 0..3 {
                        let mut times = Vec::with_capacity(range.len());
                        let mut strict_hits = 0usize;
                        let mut exact_equal = 0usize;
                        let mut fallbacks = 0usize;
                        let batch_start = Instant::now();
                        for query_index in range.clone() {
                            let started = Instant::now();
                            let result = snapshot
                                .search(
                                    &query_rows[query_index],
                                    k,
                                    budget,
                                    SearchPolicy::AdaptiveMasked,
                                    PayloadSource::DirectObjectStore,
                                )
                                .map_err(|error| format!("accuracy search: {error:?}"))?;
                            times.push(started.elapsed().as_nanos());
                            strict_hits += result
                                .hits
                                .iter()
                                .take(k)
                                .filter(|hit| {
                                    truth[query_index]
                                        .iter()
                                        .take(k)
                                        .any(|item| item.id == hit.id)
                                })
                                .count();
                            exact_equal += usize::from(
                                result.hits.len() == truth[query_index].len()
                                    && result.hits.iter().zip(&truth[query_index]).all(
                                        |(left, right)| {
                                            left.id == right.id
                                                && left.score.to_bits() == right.score.to_bits()
                                        },
                                    ),
                            );
                            fallbacks += usize::from(matches!(result.evidence.completion,
                                Some(vectorforge_phase7_turbovec_adapter::stored::SearchCompletion::ExactFallback)));
                        }
                        let batch_ns = batch_start.elapsed().as_nanos();
                        let p50 = percentile(&mut times, 50);
                        let p95 = percentile(&mut times, 95);
                        let count = range.len();
                        writeln!(accuracy, "{snapshot_version},{split},{budget},{trial},{count},{p50},{p95},{:.3},{:.6},{exact_equal},{fallbacks},{},{}",
                            count as f64 * 1e9 / batch_ns.max(1) as f64,
                            strict_hits as f64 / (count * k) as f64,
                            shared.serialized_bytes(),
                            linux_rss_kib().unwrap_or(0))
                            .map_err(|error| error.to_string())?;
                        accuracy.flush().map_err(|error| error.to_string())?;
                    }
                }
                // Trace outside timed trials, then run the identical queries in two threads.
                let mut sequential = Vec::with_capacity(query_count);
                for query in query_rows.iter().take(query_count) {
                    let mut trace = SearchTrace::default();
                    let result = snapshot
                        .search_traced(
                            query,
                            k,
                            budget,
                            SearchPolicy::AdaptiveMasked,
                            PayloadSource::DirectObjectStore,
                            &mut trace,
                        )
                        .map_err(|error| format!("sequential trace: {error:?}"))?;
                    sequential.push((trace, result));
                }
                let concurrent = std::thread::scope(|scope| {
                    let workers = (0..2)
                        .map(|parity| {
                            let snapshot = &snapshot;
                            scope.spawn(move || -> Result<Vec<_>, String> {
                                let mut output = Vec::new();
                                for query_index in (parity..query_count).step_by(2) {
                                    let mut trace = SearchTrace::default();
                                    let result = snapshot
                                        .search_traced(
                                            &query_rows[query_index],
                                            k,
                                            budget,
                                            SearchPolicy::AdaptiveMasked,
                                            PayloadSource::DirectObjectStore,
                                            &mut trace,
                                        )
                                        .map_err(|error| format!("concurrent trace: {error:?}"))?;
                                    output.push((query_index, trace, result));
                                }
                                Ok(output)
                            })
                        })
                        .collect::<Vec<_>>();
                    let mut output = Vec::new();
                    for worker in workers {
                        output.extend(
                            worker
                                .join()
                                .map_err(|_| "trace worker panicked".to_string())??,
                        );
                    }
                    Ok::<_, String>(output)
                })?;
                for (query_index, trace, result) in concurrent {
                    let (expected_trace, expected_result) = &sequential[query_index];
                    let equal = trace == *expected_trace
                        && result.hits.len() == expected_result.hits.len()
                        && result
                            .hits
                            .iter()
                            .zip(&expected_result.hits)
                            .all(|(left, right)| {
                                left.id == right.id && left.score.to_bits() == right.score.to_bits()
                            });
                    let strict_hits = result
                        .hits
                        .iter()
                        .take(k)
                        .filter(|hit| {
                            truth[query_index]
                                .iter()
                                .take(k)
                                .any(|item| item.id == hit.id)
                        })
                        .count();
                    let split = if query_index < midpoint {
                        "calibration"
                    } else {
                        "confirmation"
                    };
                    let truth_candidates_present = truth[query_index]
                        .iter()
                        .take(k)
                        .filter(|hit| {
                            snapshot
                                .diagnostic_slot_for_logical_id(hit.id)
                                .is_some_and(|slot| trace.candidate_slots.contains(&slot))
                        })
                        .count();
                    let all_candidates_visible = trace
                        .candidate_slots
                        .iter()
                        .all(|slot| snapshot.diagnostic_slot_is_visible(*slot));
                    let (seq_trace, seq_result) = &sequential[query_index];
                    let seq_slots = seq_trace
                        .candidate_slots
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(";");
                    let seq_ids = seq_result
                        .hits
                        .iter()
                        .map(|hit| hit.id.to_string())
                        .collect::<Vec<_>>()
                        .join(";");
                    let seq_bits = seq_result
                        .hits
                        .iter()
                        .map(|hit| format!("{:016x}", hit.score.to_bits()))
                        .collect::<Vec<_>>()
                        .join(";");
                    let slots = trace
                        .candidate_slots
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(";");
                    let ids = result
                        .hits
                        .iter()
                        .map(|hit| hit.id.to_string())
                        .collect::<Vec<_>>()
                        .join(";");
                    let bits = result
                        .hits
                        .iter()
                        .map(|hit| format!("{:016x}", hit.score.to_bits()))
                        .collect::<Vec<_>>()
                        .join(";");
                    let approx_bits = trace
                        .approximate_score_bits
                        .iter()
                        .map(|bits| format!("{bits:08x}"))
                        .collect::<Vec<_>>()
                        .join(";");
                    let seq_approx_bits = seq_trace
                        .approximate_score_bits
                        .iter()
                        .map(|bits| format!("{bits:08x}"))
                        .collect::<Vec<_>>()
                        .join(";");
                    writeln!(traces, "{snapshot_version},{budget},{query_index},{split},sequential,{seq_slots},{seq_ids},{seq_bits},{strict_hits},{truth_candidates_present},{all_candidates_visible},{equal},{seq_approx_bits}")
                        .map_err(|error| error.to_string())?;
                    writeln!(traces, "{snapshot_version},{budget},{query_index},{split},concurrent,{slots},{ids},{bits},{strict_hits},{truth_candidates_present},{all_candidates_visible},{equal},{approx_bits}")
                        .map_err(|error| error.to_string())?;
                    if !equal {
                        return Err(format!(
                            "candidate or score-bit mismatch for {snapshot_version} budget={budget} query={query_index}"
                        ));
                    }
                }
                traces.flush().map_err(|error| error.to_string())?;
            }
            continue;
        }

        let independent_other_start = Instant::now();
        let independent_other = SharedIndexGeneration::build(&store, &[other_version])
            .map_err(|error| format!("independent {other_version}: {error:?}"))?;
        let independent_other_ns = independent_other_start.elapsed().as_nanos();
        let independent_selected_start = Instant::now();
        let independent_selected =
            SharedIndexGeneration::build(&store, &[snapshot_version.as_str()])
                .map_err(|error| format!("independent {snapshot_version}: {error:?}"))?;
        let independent_selected_ns = independent_selected_start.elapsed().as_nanos();
        let independent_ns = independent_other_ns + independent_selected_ns;
        let independent_operations =
            independent_other.encoding_operations() + independent_selected.encoding_operations();
        let independent_serialized_bytes =
            independent_other.serialized_bytes() + independent_selected.serialized_bytes();

        let build_start = Instant::now();
        let shared = SharedIndexGeneration::build(&store, &["v1", "v2"])
            .map_err(|error| format!("shared build: {error:?}"))?;
        let shared_ns = build_start.elapsed().as_nanos();

        let build_start = Instant::now();
        let incremental_base = SharedIndexGeneration::build(&store, &["v1"])
            .map_err(|error| format!("incremental base: {error:?}"))?;
        let incremental = SharedIndexGeneration::extend(&store, &incremental_base, &["v1", "v2"])
            .map_err(|error| format!("incremental extend: {error:?}"))?;
        let incremental_ns = build_start.elapsed().as_nanos();

        if shared.id() != incremental.id()
            || shared.serialized_bytes() != incremental.serialized_bytes()
        {
            return Err("shared and incremental generation identities/sizes differ".into());
        }
        let reps = [
            (
                "independent-v1-v2",
                &independent_selected,
                independent_ns,
                0usize,
                independent_operations,
                independent_serialized_bytes,
            ),
            (
                "shared-v1-v2",
                &shared,
                shared_ns,
                0usize,
                shared.encoding_operations(),
                shared.serialized_bytes(),
            ),
            (
                "incremental-v1-to-v2",
                &incremental,
                incremental_ns,
                incremental.copied_compressed_bytes(),
                incremental.encoding_operations(),
                incremental.serialized_bytes(),
            ),
        ];
        let focused_retrieval = env::var_os("VECTORFORGE_PHASE8C_FOCUSED_RETRIEVAL").is_some();
        let cache_only_large = rows >= 50_000
            && env::var_os("VECTORFORGE_PHASE8C_CACHE_ONLY").is_some()
            && !focused_retrieval;
        let source_options = if cache_only_large {
            vec![(
                "prepared-cache",
                PayloadSource::PreparedUniqueCache,
                true,
                false,
                false,
            )]
        } else {
            vec![
                (
                    "grouped-object-store",
                    PayloadSource::GroupedObjectStore,
                    false,
                    false,
                    false,
                ),
                (
                    "direct-object-store",
                    PayloadSource::DirectObjectStore,
                    false,
                    false,
                    false,
                ),
                (
                    "prepared-cache",
                    PayloadSource::PreparedUniqueCache,
                    true,
                    false,
                    false,
                ),
                (
                    "validated-segment-cache-cold",
                    PayloadSource::ValidatedSegmentCache,
                    false,
                    true,
                    false,
                ),
                (
                    "validated-segment-cache-warm",
                    PayloadSource::ValidatedSegmentCache,
                    false,
                    false,
                    true,
                ),
            ]
        };
        let segment_cache_capacity = env::var("VECTORFORGE_PHASE8C_SEGMENT_CACHE_BYTES")
            .ok()
            .map(|value| {
                value
                    .parse::<usize>()
                    .map_err(|_| "invalid segment cache byte capacity")
            })
            .transpose()?
            .unwrap_or(192 * 1024 * 1024);
        let policy_options = if cache_only_large || focused_retrieval {
            vec![("adaptive-masked", SearchPolicy::AdaptiveMasked)]
        } else {
            vec![
                ("global-then-filter", SearchPolicy::GlobalThenFilter),
                ("masked-one-shot", SearchPolicy::MaskedOneShot),
                ("adaptive-masked", SearchPolicy::AdaptiveMasked),
            ]
        };
        for (representation, generation, build_ns, copied_bytes, operations, bytes) in reps {
            let generation_id = hex_bytes(&generation.id());
            writeln!(
                generation_summary,
                "{rows},{representation},{build_ns},{operations},{copied_bytes},{bytes},{generation_id}"
            )
            .map_err(|error| error.to_string())?;
            if build_only {
                continue;
            }
            let cache_start = Instant::now();
            let cached_snapshot = generation
                .snapshot(&store, &snapshot_version, true)
                .map_err(|error| format!("cached snapshot: {error:?}"))?;
            let snapshot_cache_ns = cache_start.elapsed().as_nanos();
            let segment_cache = Arc::new(ValidatedSegmentCache::new(
                store.objects(),
                segment_cache_capacity,
            ));
            let snapshot = generation
                .snapshot(&store, &snapshot_version, false)
                .map_err(|error| format!("snapshot: {error:?}"))?
                .with_validated_segment_cache(segment_cache.clone())
                .map_err(|error| format!("attach segment cache: {error:?}"))?;
            let mapping_bytes = snapshot.logical_mapping_bytes();
            let cache_payload_bytes = cached_snapshot.cached_payload_bytes();
            for (source_name, source, use_cache, clear_segment_cache, warm_segment_cache) in
                source_options.iter().copied()
            {
                let query_snapshot = if use_cache {
                    &cached_snapshot
                } else {
                    &snapshot
                };
                let segment_cache_warmup_ns = if warm_segment_cache {
                    segment_cache
                        .clear()
                        .map_err(|error| format!("clear segment cache before warmup: {error:?}"))?;
                    snapshot
                        .warm_validated_segments()
                        .map_err(|error| format!("warm segment cache: {error:?}"))?
                } else {
                    0
                };
                for (policy_name, policy) in policy_options.iter().copied() {
                    for trial in 0..3 {
                        if clear_segment_cache {
                            segment_cache.clear().map_err(|error| {
                                format!("clear segment cache before cold trial: {error:?}")
                            })?;
                        }
                        let cache_before = segment_cache
                            .stats()
                            .map_err(|error| format!("read cache stats before query: {error:?}"))?;
                        let mut samples = Vec::with_capacity(query_count);
                        let (
                            mut strict_hits,
                            mut exact_equal,
                            mut unique_scores,
                            mut payloads_read,
                        ) = (0usize, 0usize, 0usize, 0usize);
                        let (
                            mut retrieval_ns,
                            mut rerank_ns,
                            mut index_control_ns,
                            mut exact_fallbacks,
                        ) = (0u128, 0u128, 0u128, 0usize);
                        let query_start = Instant::now();
                        for (query_index, query) in queries
                            .as_chunks::<768>()
                            .0
                            .iter()
                            .take(query_count)
                            .enumerate()
                        {
                            let started = Instant::now();
                            let result = query_snapshot
                            .search(query, k, 100, policy, source)
                            .map_err(|error| format!("query failed ({rows}/{representation}/{source_name}): {error:?}"))?;
                            samples.push(started.elapsed().as_nanos());
                            let expected = &truth[query_index];
                            strict_hits += result
                                .hits
                                .iter()
                                .take(k)
                                .filter(|hit| expected.iter().take(k).any(|item| item.id == hit.id))
                                .count();
                            if result.hits.len() == expected.len()
                                && result.hits.iter().zip(expected).all(|(left, right)| {
                                    left.id == right.id
                                        && left.score.to_bits() == right.score.to_bits()
                                })
                            {
                                exact_equal += 1;
                            }
                            unique_scores += result.evidence.unique_scores;
                            payloads_read += result.evidence.payloads_read;
                            retrieval_ns += result.evidence.payload_retrieval_ns;
                            rerank_ns += result.evidence.exact_scoring_and_expansion_ns;
                            index_control_ns += started
                                .elapsed()
                                .as_nanos()
                                .saturating_sub(result.evidence.payload_retrieval_ns)
                                .saturating_sub(result.evidence.exact_scoring_and_expansion_ns);
                            exact_fallbacks += usize::from(matches!(result.evidence.completion, Some(vectorforge_phase7_turbovec_adapter::stored::SearchCompletion::ExactFallback)));
                        }
                        let batch_ns = query_start.elapsed().as_nanos();
                        let cold_first_query_ns = samples.first().copied().unwrap_or(0);
                        let mut warm_samples = samples.iter().copied().skip(1).collect::<Vec<_>>();
                        let p50 = percentile(&mut samples, 50);
                        let p95 = percentile(&mut samples, 95);
                        let warm_p50_ns = if warm_samples.is_empty() {
                            0
                        } else {
                            percentile(&mut warm_samples, 50)
                        };
                        let warm_p95_ns = if warm_samples.is_empty() {
                            0
                        } else {
                            percentile(&mut warm_samples, 95)
                        };
                        let recall = strict_hits as f64 / (query_count * k.min(rows)) as f64;
                        let qps = query_count as f64 * 1e9 / batch_ns.max(1) as f64;
                        let cache_after = segment_cache
                            .stats()
                            .map_err(|error| format!("read cache stats after query: {error:?}"))?;
                        writeln!(
                        csv,
                        "{rows},{trial},{representation},{build_ns},{copied_bytes},{operations},{bytes},{snapshot_cache_ns},{mapping_bytes},{cache_payload_bytes},{source_name},{policy_name},100,{query_count},{p50},{p95},{cold_first_query_ns},{warm_p50_ns},{warm_p95_ns},{qps:.3},{recall:.6},{exact_equal},{unique_scores},{payloads_read},{retrieval_ns},{rerank_ns},{index_control_ns},{exact_fallbacks},{segment_cache_capacity},{segment_cache_warmup_ns},{},{},{},{},{},{},{},{},{},{}",
                        cache_after.hits.saturating_sub(cache_before.hits),
                        cache_after.misses.saturating_sub(cache_before.misses),
                        cache_after.evictions.saturating_sub(cache_before.evictions),
                        cache_after.oversized_bypasses.saturating_sub(cache_before.oversized_bypasses),
                        cache_after.verified_segments.saturating_sub(cache_before.verified_segments),
                        cache_after.verified_bytes.saturating_sub(cache_before.verified_bytes),
                        cache_after.verification_ns.saturating_sub(cache_before.verification_ns),
                        cache_after.resident_bytes,
                        cache_after.peak_resident_bytes,
                        cache_after.resident_segments,
                    )
                    .map_err(|error| error.to_string())?;
                        csv.flush().map_err(|error| error.to_string())?;
                    }
                }
            }
            if rows == 50_000 && representation == "shared-v1-v2" {
                for (source_name, source, use_cache, clear_segment_cache, warm_segment_cache) in
                    source_options.iter().copied()
                {
                    let concurrent_snapshot = if use_cache {
                        &cached_snapshot
                    } else {
                        &snapshot
                    };
                    let warmup_ns = if warm_segment_cache {
                        segment_cache.clear().map_err(|error| error.to_string())?;
                        snapshot
                            .warm_validated_segments()
                            .map_err(|error| format!("warm segment cache: {error:?}"))?
                    } else {
                        0
                    };
                    for trial in 0..3 {
                        if clear_segment_cache {
                            segment_cache.clear().map_err(|error| error.to_string())?;
                        }
                        let cache_before =
                            segment_cache.stats().map_err(|error| error.to_string())?;
                        let query_start = Instant::now();
                        let (left, right) = std::thread::scope(|scope| {
                            let left_snapshot = concurrent_snapshot;
                            let right_snapshot = concurrent_snapshot;
                            let left_queries = &queries;
                            let right_queries = &queries;
                            let left_truth = &truth;
                            let right_truth = &truth;
                            let left = scope.spawn(move || {
                                concurrent_worker(
                                    left_snapshot,
                                    left_queries,
                                    left_truth,
                                    query_count,
                                    k,
                                    source,
                                    0,
                                )
                            });
                            let right = scope.spawn(move || {
                                concurrent_worker(
                                    right_snapshot,
                                    right_queries,
                                    right_truth,
                                    query_count,
                                    k,
                                    source,
                                    1,
                                )
                            });
                            let left = left
                                .join()
                                .map_err(|_| "left concurrent worker panicked".to_string())??;
                            let right = right
                                .join()
                                .map_err(|_| "right concurrent worker panicked".to_string())??;
                            Ok::<_, String>((left, right))
                        })?;
                        let elapsed_ns = query_start.elapsed().as_nanos();
                        let mut samples = left
                            .iter()
                            .chain(&right)
                            .map(|(elapsed, _, _)| *elapsed)
                            .collect::<Vec<_>>();
                        let exact_equal = left
                            .iter()
                            .chain(&right)
                            .filter(|(_, exact, _)| *exact)
                            .count();
                        let strict_hits = left
                            .iter()
                            .chain(&right)
                            .map(|(_, _, hits)| *hits)
                            .sum::<usize>();
                        let p50 = percentile(&mut samples, 50);
                        let p95 = percentile(&mut samples, 95);
                        let qps = query_count as f64 * 1e9 / elapsed_ns.max(1) as f64;
                        let cache_after =
                            segment_cache.stats().map_err(|error| error.to_string())?;
                        let recall = strict_hits as f64 / (query_count * k) as f64;
                        writeln!(
                            concurrency,
                            "{rows},{representation},{snapshot_version},{source_name},{trial},2,{query_count},{elapsed_ns},{p50},{p95},{qps:.3},{recall:.6},{exact_equal},{segment_cache_capacity},{warmup_ns},{},{},{},{},{},{},{}",
                            cache_after.hits.saturating_sub(cache_before.hits),
                            cache_after.misses.saturating_sub(cache_before.misses),
                            cache_after.evictions.saturating_sub(cache_before.evictions),
                            cache_after.verified_bytes.saturating_sub(cache_before.verified_bytes),
                            cache_after.verification_ns.saturating_sub(cache_before.verification_ns),
                            cache_after.resident_bytes,
                            cache_after.peak_resident_bytes,
                        )
                        .map_err(|error| error.to_string())?;
                        concurrency.flush().map_err(|error| error.to_string())?;
                    }
                }
            }
        }
        generation_summary
            .flush()
            .map_err(|error| error.to_string())?;
        if build_only {
            println!("completed generation-summary rows={rows}");
            continue;
        }
        println!(
            "completed rows={rows} store_publish_ns={store_prepare_ns} independent_ns={independent_ns} shared_ns={shared_ns} incremental_ns={incremental_ns} unique_content={} serialized_bytes={}",
            shared.unique_content_count(),
            shared.serialized_bytes()
        );
        drop(oracle);
        drop(store);
    }
    Ok(())
}

fn records(vectors: &[f32], rows: usize) -> Result<Vec<LogicalRecord>, String> {
    let mut records = Vec::with_capacity(rows);
    for (id, vector) in vectors.as_chunks::<768>().0.iter().enumerate() {
        records.push(LogicalRecord {
            id: id as u64,
            content_id: ContentId::from_components(vector).map_err(|error| error.to_string())?,
        });
    }
    Ok(records)
}

fn main() {
    if let Err(error) = run() {
        eprintln!("phase8c_stored error: {error}");
        std::process::exit(1);
    }
}
