//! Release-build HNSW recall and latency. Pass `--out` outside the source tree.
//!
//! The timed region is `HnswIndex::search` or `Collection::search`, including
//! validation, scratch allocation, and the hit list. Recall and CSV writes are
//! outside that region. One graph is reused across an efSearch list.

#[path = "../benchmarks/hnsw.rs"]
mod hnsw;

use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use hnsw::{
    BuildSpec, Corpus, DATA_SEED, GRAPH_SEED, LEVEL_CAP, Progress, QUERY_SEED, STAGE_A_EF, Shape,
    Spec, append_record, join_counts, metric_name, per_second, scratch_element_bytes, summarize,
};
use vectorforge::{ContentId, LogicalRecord, Manifest, Metric, VersionStore};

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

struct Args {
    out: PathBuf,
    stage: String,
    rows: usize,
    dimension: usize,
    metric: Metric,
    shape: Shape,
    m: u32,
    ef_construction: u32,
    ef_search: u32,
    ef_list: Vec<u32>,
    queries: usize,
    trials: usize,
    warmup: usize,
    data_seed: u64,
    query_seed: u64,
    graph_seed: u64,
    name: String,
}

fn run() -> Result<(), String> {
    let args = parse(std::env::args().skip(1))?;
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let out_abs = if args.out.is_absolute() {
        args.out.clone()
    } else {
        std::env::current_dir()
            .map_err(|error| error.to_string())?
            .join(&args.out)
    };
    if out_abs.starts_with(manifest) {
        return Err("refusing to write benchmark output into the source tree".into());
    }
    fs::create_dir_all(&args.out).map_err(|error| error.to_string())?;
    write_meta(&args.out)?;
    match args.stage.as_str() {
        "smoke" => smoke(&args),
        "pilot" => pilot(&args),
        "a" => stage_a(&args),
        "b" => stage_b(&args),
        "c" => stage_c(&args),
        "confirm" => confirm(&args),
        "historical" => historical(&args),
        "scratch" => scratch(&args),
        other => Err(format!("unknown stage {other}")),
    }
}

fn parse(args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut out = None;
    let mut stage = None;
    let mut rows = 10_000usize;
    let mut dimension = 128usize;
    let mut metric = Metric::Dot;
    let mut shape = Shape::Spread;
    let mut clusters = 32usize;
    let mut m = 16u32;
    let mut ef_construction = 128u32;
    let mut ef_search = 64u32;
    let mut ef_list = Vec::new();
    let mut queries = 100usize;
    let mut trials = 3usize;
    let mut warmup = 10usize;
    let mut data_seed = DATA_SEED;
    let mut query_seed = QUERY_SEED;
    let mut graph_seed = GRAPH_SEED;
    let mut name = String::new();
    let mut args = args;
    while let Some(arg) = args.next() {
        let value = |flag: &str, args: &mut dyn Iterator<Item = String>| {
            args.next().ok_or_else(|| format!("{flag} needs a value"))
        };
        match arg.as_str() {
            "--out" => out = Some(PathBuf::from(value("--out", &mut args)?)),
            "--stage" => stage = Some(value("--stage", &mut args)?),
            "--rows" => rows = value("--rows", &mut args)?.parse().map_err(|_| "rows")?,
            "--dim" => dimension = value("--dim", &mut args)?.parse().map_err(|_| "dim")?,
            "--metric" => {
                metric = match value("--metric", &mut args)?.as_str() {
                    "dot" => Metric::Dot,
                    "cosine" => Metric::Cosine,
                    "squared" => Metric::SquaredEuclidean,
                    other => return Err(format!("unknown metric {other}")),
                }
            }
            "--shape" => {
                shape = match value("--shape", &mut args)?.as_str() {
                    "spread" => Shape::Spread,
                    "clustered" => Shape::Clustered { clusters },
                    other => return Err(format!("unknown shape {other}")),
                }
            }
            "--clusters" => {
                clusters = value("--clusters", &mut args)?
                    .parse()
                    .map_err(|_| "clusters")?;
                if let Shape::Clustered { .. } = shape {
                    shape = Shape::Clustered { clusters };
                }
            }
            "--m" => m = value("--m", &mut args)?.parse().map_err(|_| "m")?,
            "--ef-construction" => {
                ef_construction = value("--ef-construction", &mut args)?
                    .parse()
                    .map_err(|_| "ef-construction")?
            }
            "--ef-search" => {
                ef_search = value("--ef-search", &mut args)?
                    .parse()
                    .map_err(|_| "ef-search")?
            }
            "--ef-list" => {
                let text = value("--ef-list", &mut args)?;
                ef_list = text
                    .split(',')
                    .map(|part| part.parse::<u32>().map_err(|_| "ef-list".to_string()))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--queries" => {
                queries = value("--queries", &mut args)?
                    .parse()
                    .map_err(|_| "queries")?
            }
            "--trials" => {
                trials = value("--trials", &mut args)?
                    .parse()
                    .map_err(|_| "trials")?
            }
            "--warmup" => {
                warmup = value("--warmup", &mut args)?
                    .parse()
                    .map_err(|_| "warmup")?
            }
            "--data-seed" => data_seed = parse_u64(&value("--data-seed", &mut args)?)?,
            "--query-seed" => query_seed = parse_u64(&value("--query-seed", &mut args)?)?,
            "--graph-seed" => graph_seed = parse_u64(&value("--graph-seed", &mut args)?)?,
            "--name" => name = value("--name", &mut args)?,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if matches!(shape, Shape::Clustered { .. }) {
        shape = Shape::Clustered { clusters };
    }
    Ok(Args {
        out: out.ok_or("pass --out")?,
        stage: stage.ok_or("pass --stage")?,
        rows,
        dimension,
        metric,
        shape,
        m,
        ef_construction,
        ef_search,
        ef_list,
        queries,
        trials,
        warmup,
        data_seed,
        query_seed,
        graph_seed,
        name,
    })
}

fn parse_u64(text: &str) -> Result<u64, String> {
    if let Some(hex) = text.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).map_err(|_| format!("bad seed {text}"))
    } else {
        text.parse().map_err(|_| format!("bad seed {text}"))
    }
}

fn write_meta(out: &Path) -> Result<(), String> {
    let path = out.join("meta.txt");
    if path.exists() {
        return Ok(());
    }
    let head = command_text("git", &["rev-parse", "HEAD"]);
    let status = command_text("git", &["status", "--short"]);
    let rustc = command_text("rustc", &["-V"]);
    let cargo = command_text("cargo", &["-V"]);
    let text = format!(
        "head: {head}\nstatus:\n{status}\nrustc: {rustc}\ncargo: {cargo}\nlevel_cap: {LEVEL_CAP}\ndata_seed: {DATA_SEED:#x}\nquery_seed: {QUERY_SEED:#x}\ngraph_seed: {GRAPH_SEED:#x}\npercentile: nearest rank, ceil(percent/100*len)-1\nwarm_cache: warmup queries in this process; the page cache was not dropped\ntimed_call: public search, including validation, scratch allocation, and the hit vector\nbuild_progress: {}\n",
        std::env::var_os("VECTORFORGE_BUILD_PROGRESS").is_some()
    );
    fs::write(path, text).map_err(|error| error.to_string())
}

fn command_text(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|error| format!("{program} failed: {error}"))
}

fn smoke(args: &Args) -> Result<(), String> {
    let spec = Spec {
        rows: 200,
        dimension: 32,
        k: 10,
        queries: 20,
        warmup: 2,
        metric: Metric::Dot,
        shape: Shape::Spread,
        data_seed: DATA_SEED,
        query_seed: QUERY_SEED,
    };
    run_pair(
        args,
        "smoke",
        &spec,
        &BuildSpec {
            m: 16,
            max_level: LEVEL_CAP,
            graph_seed: GRAPH_SEED,
            ef_construction: 64,
        },
        &[16, 32],
        1,
    )
}

fn pilot(args: &Args) -> Result<(), String> {
    let spec = Spec {
        rows: 1_000,
        dimension: 128,
        k: 10,
        queries: 30,
        warmup: 5,
        metric: Metric::Dot,
        shape: Shape::Spread,
        data_seed: DATA_SEED,
        query_seed: QUERY_SEED,
    };
    let name = if args.name.is_empty() {
        "pilot-1000x128".to_string()
    } else {
        args.name.clone()
    };
    run_pair(
        args,
        &name,
        &spec,
        &BuildSpec {
            m: 16,
            max_level: LEVEL_CAP,
            graph_seed: GRAPH_SEED,
            ef_construction: 128,
        },
        &STAGE_A_EF,
        1,
    )
}

fn stage_a(args: &Args) -> Result<(), String> {
    let spec = dataset(args);
    let name = if args.name.is_empty() {
        format!(
            "a-{}x{}-{}-{}",
            spec.rows,
            spec.dimension,
            metric_name(spec.metric),
            spec.shape.name()
        )
    } else {
        args.name.clone()
    };
    let efs = if args.ef_list.is_empty() {
        STAGE_A_EF.to_vec()
    } else {
        args.ef_list.clone()
    };
    run_pair(
        args,
        &name,
        &spec,
        &BuildSpec {
            m: args.m,
            max_level: LEVEL_CAP,
            graph_seed: args.graph_seed,
            ef_construction: args.ef_construction,
        },
        &efs,
        args.trials,
    )
}

fn stage_b(args: &Args) -> Result<(), String> {
    let spec = dataset(args);
    for m in [8u32, 16, 32] {
        let name = format!(
            "b-m{m}-{}x{}-{}-{}",
            spec.rows,
            spec.dimension,
            metric_name(spec.metric),
            spec.shape.name()
        );
        run_pair(
            args,
            &name,
            &spec,
            &BuildSpec {
                m,
                max_level: LEVEL_CAP,
                graph_seed: args.graph_seed,
                ef_construction: 128,
            },
            &[args.ef_search],
            args.trials,
        )?;
    }
    Ok(())
}

fn stage_c(args: &Args) -> Result<(), String> {
    let spec = dataset(args);
    for ef_construction in [64u32, 128, 256] {
        if ef_construction < args.m {
            println!("skip efConstruction {ef_construction} below M {}", args.m);
            continue;
        }
        let name = format!(
            "c-efc{ef_construction}-{}x{}-{}-{}",
            spec.rows,
            spec.dimension,
            metric_name(spec.metric),
            spec.shape.name()
        );
        run_pair(
            args,
            &name,
            &spec,
            &BuildSpec {
                m: args.m,
                max_level: LEVEL_CAP,
                graph_seed: args.graph_seed,
                ef_construction,
            },
            &[args.ef_search],
            args.trials,
        )?;
    }
    Ok(())
}

fn confirm(args: &Args) -> Result<(), String> {
    let spec = dataset(args);
    let jobs = [
        (args.query_seed, args.graph_seed, "confirm-primary"),
        (
            args.query_seed ^ 0x5A5A_5A5A_5A5A_5A5A,
            args.graph_seed,
            "confirm-query",
        ),
        (
            args.query_seed,
            args.graph_seed ^ 0xA5A5_A5A5_A5A5_A5A5,
            "confirm-graph",
        ),
    ];
    for (query_seed, graph_seed, label) in jobs {
        let mut job = spec.clone();
        job.query_seed = query_seed;
        let name = format!(
            "{label}-{}x{}-{}-{}",
            job.rows,
            job.dimension,
            metric_name(job.metric),
            job.shape.name()
        );
        run_pair(
            args,
            &name,
            &job,
            &BuildSpec {
                m: args.m,
                max_level: LEVEL_CAP,
                graph_seed,
                ef_construction: args.ef_construction,
            },
            &[args.ef_search],
            args.trials,
        )?;
    }
    Ok(())
}

fn dataset(args: &Args) -> Spec {
    Spec {
        rows: args.rows,
        dimension: args.dimension,
        k: 10,
        queries: args.queries,
        warmup: args.warmup,
        metric: args.metric,
        shape: args.shape,
        data_seed: args.data_seed,
        query_seed: args.query_seed,
    }
}

fn run_pair(
    args: &Args,
    name: &str,
    spec: &Spec,
    build: &BuildSpec,
    efs: &[u32],
    trials: usize,
) -> Result<(), String> {
    println!(
        "prepare {name}: {} rows, dim {}, {}, {}",
        spec.rows,
        spec.dimension,
        metric_name(spec.metric),
        spec.shape.name()
    );
    let corpus = Corpus::prepare(spec)?;
    export_dataset(&args.out, spec, build, &corpus)?;
    println!("exact {name}");
    let exact = corpus.time_exact(trials)?;
    let exact_path = args.out.join("exact.u64");
    let mut exact_bytes = Vec::new();
    for hits in &exact.hits {
        for hit in hits {
            exact_bytes.extend_from_slice(&hit.id.to_le_bytes());
        }
    }
    if exact_path.exists() {
        if fs::read(&exact_path).map_err(|e| e.to_string())? != exact_bytes {
            return Err("existing exact ground truth does not match this export".into());
        }
    } else {
        fs::write(exact_path, exact_bytes).map_err(|error| error.to_string())?;
    }
    for (trial, samples) in exact.trials.iter().enumerate() {
        let summary = summarize(samples)?;
        append_record(
            &args.out.join("exact.csv"),
            EXACT_HEADER,
            &csv_line(&[
                name.to_string(),
                trial.to_string(),
                spec.rows.to_string(),
                spec.dimension.to_string(),
                metric_name(spec.metric).to_string(),
                spec.shape.name(),
                format!("{:#x}", spec.data_seed),
                format!("{:#x}", spec.query_seed),
                spec.k.to_string(),
                spec.queries.to_string(),
                spec.warmup.to_string(),
                summary.p50_ns.to_string(),
                summary.p95_ns.to_string(),
                summary.mean_ns.to_string(),
                summary.min_ns.to_string(),
                summary.max_ns.to_string(),
                summary.total_ns.to_string(),
                summary.queries_per_second.to_string(),
                exact.tie_queries.to_string(),
            ]),
        )?;
        write_samples(&args.out, name, "exact", 0, trial, samples)?;
    }
    println!(
        "build {name}: M {}, efConstruction {}, level cap {LEVEL_CAP}",
        build.m, build.ef_construction
    );
    let mut write_error = None;
    corpus.time_hnsw(build, efs, trials, &exact.hits, |progress| {
        if write_error.is_some() {
            return;
        }
        if let Err(error) = on_progress(args, name, spec, build, &progress) {
            write_error = Some(error);
        }
    })?;
    if let Some(error) = write_error {
        return Err(error);
    }
    Ok(())
}

fn export_dataset(
    out: &Path,
    spec: &Spec,
    build: &BuildSpec,
    corpus: &Corpus,
) -> Result<(), String> {
    let vectors = out.join("vectors.f32");
    let mut bytes = Vec::new();
    for value in corpus.matrix() {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut queries = Vec::new();
    for value in corpus.measured_matrix() {
        queries.extend_from_slice(&value.to_le_bytes());
    }
    let query_path = out.join("queries.f32");
    let meta_path = out.join("export-meta.txt");
    if vectors.exists() || query_path.exists() || meta_path.exists() {
        let meta = fs::read_to_string(&meta_path)
            .map_err(|_| "incomplete benchmark export: missing metadata")?;
        let expected = format!(
            "rows={}\ndimension={}\nqueries={}\nmetric={}\ndata_seed={:#x}\nquery_seed={:#x}\ngraph_seed={:#x}\nm={}\nef_construction={}\nk={}\nshape={}\nvector_bytes={}\nquery_bytes={}\nvector_sha256={}\nquery_sha256={}\n",
            spec.rows,
            spec.dimension,
            spec.queries,
            metric_name(spec.metric),
            spec.data_seed,
            spec.query_seed,
            build.graph_seed,
            build.m,
            build.ef_construction,
            spec.k,
            spec.shape.name(),
            bytes.len(),
            queries.len(),
            hex_digest(&bytes),
            hex_digest(&queries)
        );
        if meta != expected
            || fs::read(&vectors).map_err(|e| e.to_string())? != bytes
            || fs::read(&query_path).map_err(|e| e.to_string())? != queries
        {
            return Err("existing benchmark export is incomplete, stale, or mismatched".into());
        }
        return Ok(());
    }
    fs::write(&vectors, &bytes).map_err(|error| error.to_string())?;
    fs::write(&query_path, &queries).map_err(|error| error.to_string())?;
    let meta = format!(
        "rows={}\ndimension={}\nqueries={}\nmetric={}\ndata_seed={:#x}\nquery_seed={:#x}\ngraph_seed={:#x}\nm={}\nef_construction={}\nk={}\nshape={}\nvector_bytes={}\nquery_bytes={}\nvector_sha256={}\nquery_sha256={}\n",
        spec.rows,
        spec.dimension,
        spec.queries,
        metric_name(spec.metric),
        spec.data_seed,
        spec.query_seed,
        build.graph_seed,
        build.m,
        build.ef_construction,
        spec.k,
        spec.shape.name(),
        bytes.len(),
        queries.len(),
        hex_digest(&bytes),
        hex_digest(&queries)
    );
    fs::write(meta_path, meta).map_err(|error| error.to_string())?;
    Ok(())
}

fn hex_digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn on_progress(
    args: &Args,
    name: &str,
    spec: &Spec,
    build: &BuildSpec,
    progress: &Progress<'_>,
) -> Result<(), String> {
    match progress {
        Progress::BeforeBuild => {
            record_ws(&args.out, name, "before_build")?;
        }
        Progress::Built(facts) => {
            record_ws(&args.out, name, "after_build")?;
            let rate = per_second(spec.rows, facts.build_ns);
            append_record(
                &args.out.join("builds.csv"),
                BUILD_HEADER,
                &csv_line(&[
                    name.to_string(),
                    spec.rows.to_string(),
                    spec.dimension.to_string(),
                    metric_name(spec.metric).to_string(),
                    spec.shape.name(),
                    format!("{:#x}", spec.data_seed),
                    format!("{:#x}", spec.query_seed),
                    format!("{:#x}", build.graph_seed),
                    build.m.to_string(),
                    build.ef_construction.to_string(),
                    build.max_level.to_string(),
                    facts.prepare_ns.to_string(),
                    facts.build_ns.to_string(),
                    rate.to_string(),
                    facts.stats.score_evaluations.to_string(),
                    facts.stats.expansions.to_string(),
                    facts.stats.prunes.to_string(),
                    facts.layers.reachable.to_string(),
                    facts.layers.unreachable.to_string(),
                    facts.layers.max_degree.to_string(),
                    facts.layers.mean_degree_layer0.to_string(),
                    join_counts(&facts.layers.edges),
                    join_counts(&facts.layers.populations),
                    facts.storage.component_bytes_len().to_string(),
                    facts.storage.component_bytes_capacity().to_string(),
                    facts.storage.id_bytes_len().to_string(),
                    facts.storage.id_bytes_capacity().to_string(),
                    facts.storage.id_map_buckets.to_string(),
                    facts.footprint.adjacency_logical_bytes().to_string(),
                    facts.footprint.adjacency_allocated_bytes().to_string(),
                    facts.footprint.allocated_heap_bytes().to_string(),
                    facts.layers.any_layer_reachable.to_string(),
                    facts
                        .layers
                        .any_layer_reachable
                        .saturating_sub(facts.layers.reachable)
                        .to_string(),
                ]),
            )?;
            println!(
                "built {name} in {} ms, layer-0 reachable {}/{}, any-layer reachable {}",
                facts.build_ns / 1_000_000,
                facts.layers.reachable,
                facts.footprint.nodes,
                facts.layers.any_layer_reachable,
            );
        }
        Progress::AfterWarmup => record_ws(&args.out, name, "after_warmup")?,
        Progress::Timed(facts, timed) => {
            for (trial, samples) in timed.trials.iter().enumerate() {
                let summary = summarize(samples)?;
                append_record(
                    &args.out.join("hnsw.csv"),
                    HNSW_HEADER,
                    &csv_line(&[
                        name.to_string(),
                        trial.to_string(),
                        spec.rows.to_string(),
                        spec.dimension.to_string(),
                        metric_name(spec.metric).to_string(),
                        spec.shape.name(),
                        format!("{:#x}", spec.data_seed),
                        format!("{:#x}", spec.query_seed),
                        format!("{:#x}", build.graph_seed),
                        build.m.to_string(),
                        build.ef_construction.to_string(),
                        timed.ef_search.to_string(),
                        spec.k.to_string(),
                        timed.queries.to_string(),
                        spec.warmup.to_string(),
                        summary.p50_ns.to_string(),
                        summary.p95_ns.to_string(),
                        summary.mean_ns.to_string(),
                        summary.min_ns.to_string(),
                        summary.max_ns.to_string(),
                        summary.total_ns.to_string(),
                        summary.queries_per_second.to_string(),
                        timed.recall_at_1.to_string(),
                        timed.recall_at_k.to_string(),
                        timed.worst_recall.to_string(),
                        timed.perfect_queries.to_string(),
                        timed.short_queries.to_string(),
                        facts.layers.reachable.to_string(),
                        facts.layers.unreachable.to_string(),
                    ]),
                )?;
                write_samples(&args.out, name, "hnsw", timed.ef_search, trial, samples)?;
            }
            println!(
                "{name} ef {} recall@10 {:.4} p50 {} ns",
                timed.ef_search,
                timed.recall_at_k,
                summarize(&timed.trials[0])?.p50_ns
            );
        }
        Progress::Counted(counted) => {
            let pct = hnsw::percent_scored(counted.mean_scores, spec.rows);
            append_record(
                &args.out.join("counts.csv"),
                COUNT_HEADER,
                &format!(
                    "{name},{},{},{},{},{},{},{},{},{},{}",
                    counted.ef_search,
                    counted.queries,
                    counted.mean_scores,
                    counted.mean_expansions,
                    counted.mean_visited,
                    counted.mean_upper,
                    counted.mean_base,
                    counted.mean_returned,
                    pct,
                    scratch_element_bytes(spec.rows).unwrap_or(0),
                ),
            )?;
        }
    }
    Ok(())
}

fn write_samples(
    out: &Path,
    name: &str,
    kind: &str,
    ef_search: u32,
    trial: usize,
    samples: &[u128],
) -> Result<(), String> {
    for (query, latency) in samples.iter().enumerate() {
        append_record(
            &out.join("samples.csv"),
            SAMPLE_HEADER,
            &format!("{name},{kind},{ef_search},{trial},{query},{latency}"),
        )?;
    }
    Ok(())
}

fn record_ws(out: &Path, name: &str, phase: &str) -> Result<(), String> {
    match resident_sample() {
        Ok((current, peak)) => append_record(
            &out.join("working-set.csv"),
            "name,phase,current_rss_bytes,peak_rss_bytes",
            &format!("{name},{phase},{current},{peak}"),
        ),
        Err(error) => {
            println!("working set sample skipped ({phase}): {error}");
            Ok(())
        }
    }
}

/// Current resident memory and the peak resident size seen so far.
///
/// On Linux those are `VmRSS` and `VmHWM`. On Windows they are one
/// `WorkingSet64` sample and `PeakWorkingSet64`. A sample is not the peak.
fn resident_sample() -> Result<(u64, u64), String> {
    if let Ok(text) = fs::read_to_string("/proc/self/status") {
        return hnsw::parse_proc_status(&text);
    }
    let output = Command::new("powershell")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            &format!(
                "$p = Get-Process -Id {}; '{{0}} {{1}}' -f $p.WorkingSet64, $p.PeakWorkingSet64",
                std::process::id()
            ),
        ])
        .output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).to_string());
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut parts = text.split_whitespace();
    let current = parts
        .next()
        .ok_or("working set sample was empty")?
        .parse::<u64>()
        .map_err(|error| error.to_string())?;
    let peak = parts
        .next()
        .ok_or("peak working set was missing")?
        .parse::<u64>()
        .map_err(|error| error.to_string())?;
    Ok((current, peak))
}

fn scratch(args: &Args) -> Result<(), String> {
    for rows in [1_000usize, 10_000, 50_000] {
        let bytes = scratch_element_bytes(rows).ok_or("scratch size overflow")?;
        let reps = 20usize;
        let started = Instant::now();
        for _ in 0..reps {
            let mut visit = Vec::<u32>::new();
            visit.try_reserve(rows).map_err(|_| "reserve")?;
            visit.resize(rows, 0);
            let mut stamp = Vec::<u32>::new();
            stamp.try_reserve(rows).map_err(|_| "reserve")?;
            stamp.resize(rows, 0);
            let mut public = Vec::<f64>::new();
            public.try_reserve(rows).map_err(|_| "reserve")?;
            public.resize(rows, 0.0);
            let mut cost = Vec::<f64>::new();
            cost.try_reserve(rows).map_err(|_| "reserve")?;
            cost.resize(rows, 0.0);
            std::hint::black_box((visit, stamp, public, cost));
        }
        let each = started.elapsed().as_nanos() / reps as u128;
        append_record(
            &args.out.join("scratch.csv"),
            "rows,element_bytes,stand_in_ns,reps,note",
            &format!("{rows},{bytes},{each},{reps},stand-in allocation is not search latency"),
        )?;
        println!("scratch stand-in {rows} rows: {each} ns, {bytes} element bytes");
    }
    Ok(())
}

fn historical(args: &Args) -> Result<(), String> {
    let rows = 1_000usize;
    let dimension = 128usize;
    let shared = 800usize;
    let mut data = hnsw::SplitMix64::new(DATA_SEED);
    let left_matrix = hnsw::fill_spread(&mut data, rows, dimension, false);
    let extra = hnsw::fill_spread(&mut data, rows - shared, dimension, false);
    let mut queries_rng = hnsw::SplitMix64::new(QUERY_SEED ^ 0x11);
    let queries = hnsw::fill_spread(&mut queries_rng, 35, dimension, false);
    let dir = args
        .out
        .join(format!("historical-store-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|error| error.to_string())?;
    let mut store = VersionStore::open(&dir, dimension).map_err(|error| format!("{error:?}"))?;
    let started = Instant::now();
    publish(&mut store, "left", &left_matrix, dimension, 0)?;
    let left_publish = started.elapsed().as_nanos();
    let mut right_matrix = left_matrix[..shared * dimension].to_vec();
    right_matrix.extend_from_slice(&extra);
    let mut right_ids = (0..shared as u64).collect::<Vec<_>>();
    right_ids.extend(1_000..1_200u64);
    let started = Instant::now();
    publish_ids(&mut store, "right", &right_ids, &right_matrix, dimension)?;
    let right_publish = started.elapsed().as_nanos();
    let started = Instant::now();
    let left = store
        .prepare_version("left")
        .map_err(|error| format!("{error:?}"))?;
    let left_prepare = started.elapsed().as_nanos();
    let started = Instant::now();
    let right = store
        .prepare_version("right")
        .map_err(|error| format!("{error:?}"))?;
    let right_prepare = started.elapsed().as_nanos();
    let spec = Spec {
        rows,
        dimension,
        k: 10,
        queries: 30,
        warmup: 5,
        metric: Metric::Dot,
        shape: Shape::Spread,
        data_seed: DATA_SEED,
        query_seed: QUERY_SEED ^ 0x11,
    };
    let left_ids: Vec<u64> = (0..rows as u64).collect();
    let left_corpus = Corpus::from_parts(
        spec.clone(),
        left,
        left_matrix,
        left_ids,
        queries.clone(),
        left_prepare,
    )?;
    let right_corpus =
        Corpus::from_parts(spec, right, right_matrix, right_ids, queries, right_prepare)?;
    let build = BuildSpec {
        m: 16,
        max_level: LEVEL_CAP,
        graph_seed: GRAPH_SEED,
        ef_construction: 64,
    };
    println!("historical left publish {left_publish} ns, right publish {right_publish} ns");
    run_prepared(args, "hist-left", &left_corpus, &build, &[32], 1)?;
    run_prepared(args, "hist-right", &right_corpus, &build, &[32], 1)?;
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

fn run_prepared(
    args: &Args,
    name: &str,
    corpus: &Corpus,
    build: &BuildSpec,
    efs: &[u32],
    trials: usize,
) -> Result<(), String> {
    let spec = corpus.spec().clone();
    let exact = corpus.time_exact(trials)?;
    for (trial, samples) in exact.trials.iter().enumerate() {
        let summary = summarize(samples)?;
        append_record(
            &args.out.join("exact.csv"),
            EXACT_HEADER,
            &csv_line(&[
                name.to_string(),
                trial.to_string(),
                spec.rows.to_string(),
                spec.dimension.to_string(),
                metric_name(spec.metric).to_string(),
                spec.shape.name(),
                format!("{:#x}", spec.data_seed),
                format!("{:#x}", spec.query_seed),
                spec.k.to_string(),
                spec.queries.to_string(),
                spec.warmup.to_string(),
                summary.p50_ns.to_string(),
                summary.p95_ns.to_string(),
                summary.mean_ns.to_string(),
                summary.min_ns.to_string(),
                summary.max_ns.to_string(),
                summary.total_ns.to_string(),
                summary.queries_per_second.to_string(),
                exact.tie_queries.to_string(),
            ]),
        )?;
        write_samples(&args.out, name, "exact", 0, trial, samples)?;
    }
    let mut write_error = None;
    corpus.time_hnsw(build, efs, trials, &exact.hits, |progress| {
        if write_error.is_some() {
            return;
        }
        if let Err(error) = on_progress(args, name, &spec, build, &progress) {
            write_error = Some(error);
        }
    })?;
    if let Some(error) = write_error {
        return Err(error);
    }
    Ok(())
}

fn publish(
    store: &mut VersionStore,
    name: &str,
    matrix: &[f32],
    dimension: usize,
    first_id: u64,
) -> Result<(), String> {
    let ids: Vec<u64> = (first_id..first_id + (matrix.len() / dimension) as u64).collect();
    publish_ids(store, name, &ids, matrix, dimension)
}

fn publish_ids(
    store: &mut VersionStore,
    name: &str,
    ids: &[u64],
    matrix: &[f32],
    dimension: usize,
) -> Result<(), String> {
    let rows: Vec<&[f32]> = matrix.chunks(dimension).collect();
    store
        .objects_mut()
        .put_batch(&rows)
        .map_err(|error| format!("{error:?}"))?;
    let records = ids
        .iter()
        .zip(rows)
        .map(|(id, row)| {
            Ok(LogicalRecord {
                id: *id,
                content_id: ContentId::from_components(row)
                    .map_err(|error| format!("{error:?}"))?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let manifest = Manifest::try_from_records(dimension, Metric::Dot, records)
        .map_err(|error| format!("{error:?}"))?;
    store
        .publish_version(name, &manifest)
        .map_err(|error| format!("{error:?}"))?;
    Ok(())
}

fn csv_line(fields: &[String]) -> String {
    fields.join(",")
}

const EXACT_HEADER: &str = "name,trial,rows,dimension,metric,shape,data_seed,query_seed,k,queries,warmup,p50_ns,p95_ns,mean_ns,min_ns,max_ns,total_ns,qps,tie_queries";
const HNSW_HEADER: &str = "name,trial,rows,dimension,metric,shape,data_seed,query_seed,graph_seed,m,ef_construction,ef_search,k,queries,warmup,p50_ns,p95_ns,mean_ns,min_ns,max_ns,total_ns,qps,recall_at_1,recall_at_10,worst_recall,perfect_queries,short_queries,reachable,unreachable";
const BUILD_HEADER: &str = "name,rows,dimension,metric,shape,data_seed,query_seed,graph_seed,m,ef_construction,level_cap,prepare_ns,build_ns,inserts_per_s,build_scores,build_expansions,build_prunes,reachable,unreachable,max_degree,mean_degree_layer0,layer_edges,populations,payload_logical_bytes,payload_capacity_bytes,id_logical_bytes,id_capacity_bytes,id_map_buckets,adjacency_logical_bytes,adjacency_allocated_bytes,graph_heap_bytes,any_layer_reachable,only_via_upper";
const COUNT_HEADER: &str = "name,ef_search,queries,mean_scores,mean_expansions,mean_visited,mean_upper,mean_base,mean_returned,percent_vectors_scored,scratch_element_bytes";
const SAMPLE_HEADER: &str = "name,kind,ef_search,trial,query,latency_ns";
