//! Cross-version storage measurement.
//!
//! The benchmark supplies the changed record indexes. VectorForge is not asked
//! to discover them. Drawing the floats is timed as `generate` and is not added
//! to a format's publication time. Shared publication of a later version hashes
//! and inserts only the new payloads, then `publish_version` resolves the whole
//! manifest. That resolve stays inside `publish_version`. Mode `full` submits
//! every payload again and rebuilds the manifest from the collection; it is a
//! different workload from `incremental`.
//!
//! For VFCL and VFPK, the storage column `segments` counts retained snapshot
//! files and `new_segment_bytes` is the new file. Those files have no manifest.
//! Pass `--out` with a directory outside the source tree. The vectors are
//! synthetic. This example does not compare VectorForge with another database.
//! Timers see a warm process. This example does not drop the filesystem cache.

#[path = "../benchmarks/rng.rs"]
#[allow(dead_code)]
mod rng;
#[path = "../benchmarks/versioned.rs"]
mod versioned;

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use sha2::{Digest, Sha256};
use vectorforge::{Collection, Hit, LogicalRecord, Manifest, Metric, VersionStore};
use versioned::{
    Advance, Cursor, STORAGE_HEADER, TIMING_HEADER, Workload, expected_objects, finished_data_rows,
    percent_reduction, primary_workload, shared_encoded_len, vfcl_encoded_len, vfpk_encoded_len,
};

const SEARCH_K: usize = 10;
const SEARCH_SAMPLES: usize = 21;

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = Args::parse(std::env::args().skip(1))?;
    fs::create_dir_all(&args.out).map_err(|error| format!("{error:?}"))?;
    write_environment(&args.out)?;
    if args.smoke {
        run_spec(&args, &smoke_spec())?;
    }
    if args.primary {
        run_spec(&args, &primary_spec(args.trials))?;
    }
    if args.secondary {
        for spec in secondary_specs() {
            run_spec(&args, &spec)?;
        }
    }
    if args.full_input {
        for spec in full_input_specs() {
            run_spec(&args, &spec)?;
        }
    }
    if !(args.smoke || args.primary || args.secondary || args.full_input) {
        return Err("pass --smoke, --primary, --secondary, or --full-input".to_string());
    }
    Ok(())
}

struct Args {
    out: PathBuf,
    smoke: bool,
    primary: bool,
    secondary: bool,
    full_input: bool,
    trials: usize,
    keep: bool,
}

struct Spec {
    stage: &'static str,
    workload: Workload,
    trials: usize,
    full_resubmit: bool,
    retain_first: bool,
    latency_versions: &'static [usize],
}

struct PublishStats {
    supplied: usize,
    new_objects: usize,
    retained_objects: usize,
    total_objects: usize,
    segments: usize,
    new_segment_bytes: u64,
    new_manifest_bytes: u64,
    total_encoded: u64,
    publish_ns: u128,
    hash_insert_ns: u128,
    manifest_ns: u128,
    publish_call_ns: u128,
    build_ns: u128,
    save_ns: u128,
}

struct Record<'a> {
    args: &'a Args,
    spec: &'a Spec,
    trial: usize,
    mode: &'a str,
}

struct FrozenFile {
    path: PathBuf,
    len: u64,
    digest: Option<String>,
}

impl Args {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut out = None;
        let mut smoke = false;
        let mut primary = false;
        let mut secondary = false;
        let mut full_input = false;
        let mut trials = 3usize;
        let mut keep = false;
        let mut values = args.peekable();
        while let Some(arg) = values.next() {
            match arg.as_str() {
                "--out" => {
                    out = Some(PathBuf::from(
                        values.next().ok_or("`--out` needs a directory")?,
                    ));
                }
                "--smoke" => smoke = true,
                "--primary" => primary = true,
                "--secondary" => secondary = true,
                "--full-input" => full_input = true,
                "--keep" => keep = true,
                "--trials" => {
                    let text = values.next().ok_or("`--trials` needs a number")?;
                    trials = text
                        .parse()
                        .map_err(|_| "`--trials` must be a positive integer")?;
                    if trials == 0 {
                        return Err("`--trials` must be a positive integer".to_string());
                    }
                }
                other => return Err(format!("unknown argument {other}")),
            }
        }
        Ok(Self {
            out: out.ok_or("pass `--out` with a directory")?,
            smoke,
            primary,
            secondary,
            full_input,
            trials,
            keep,
        })
    }
}

fn smoke_spec() -> Spec {
    Spec {
        stage: "smoke",
        workload: Workload {
            records: 32,
            dimension: 16,
            versions: 3,
            replacements: 2,
            seed: rng::SEED,
        },
        trials: 1,
        full_resubmit: false,
        retain_first: true,
        latency_versions: &[1, 3],
    }
}

fn primary_spec(trials: usize) -> Spec {
    Spec {
        stage: "primary",
        workload: primary_workload(),
        trials,
        full_resubmit: false,
        retain_first: true,
        latency_versions: &[1, 5, 10],
    }
}

fn secondary_specs() -> Vec<Spec> {
    const SHAPES: &[(usize, usize, &str)] = &[
        (768, 0, "secondary-d768-r0"),
        (768, 100, "secondary-d768-r100"),
        (768, 1_000, "secondary-d768-r1000"),
        (768, 2_500, "secondary-d768-r2500"),
        (768, 5_000, "secondary-d768-r5000"),
        (768, 10_000, "secondary-d768-r10000"),
        (384, 0, "secondary-d384-r0"),
        (384, 1_000, "secondary-d384-r1000"),
        (384, 10_000, "secondary-d384-r10000"),
        (128, 0, "secondary-d128-r0"),
        (128, 1_000, "secondary-d128-r1000"),
        (128, 10_000, "secondary-d128-r10000"),
    ];
    SHAPES
        .iter()
        .map(|(dimension, replacements, stage)| Spec {
            stage,
            workload: Workload {
                records: 10_000,
                dimension: *dimension,
                versions: 10,
                replacements: *replacements,
                seed: rng::SEED,
            },
            trials: 1,
            full_resubmit: false,
            retain_first: false,
            latency_versions: &[1, 10],
        })
        .collect()
}

fn full_input_specs() -> Vec<Spec> {
    let workload = Workload {
        records: 2_000,
        dimension: 128,
        versions: 3,
        replacements: 100,
        seed: rng::SEED,
    };
    vec![
        Spec {
            stage: "known-changes",
            workload,
            trials: 1,
            full_resubmit: false,
            retain_first: false,
            latency_versions: &[1, 3],
        },
        Spec {
            stage: "full-input",
            workload,
            trials: 1,
            full_resubmit: true,
            retain_first: false,
            latency_versions: &[1, 3],
        },
    ]
}

fn run_spec(args: &Args, spec: &Spec) -> Result<(), String> {
    spec.workload.check()?;
    eprintln!(
        "stage {} records {} dimension {} versions {} replacements {} trials {}",
        spec.stage,
        spec.workload.records,
        spec.workload.dimension,
        spec.workload.versions,
        spec.workload.replacements,
        spec.trials
    );
    for trial in 0..spec.trials {
        let started = Instant::now();
        let directory = args.out.join(spec.stage).join(format!("trial-{trial}"));
        if let Err(error) = run_trial(args, spec, trial, &directory) {
            append_line(
                &args.out.join("failures.txt"),
                &format!(
                    "stage={} trial={} error={}",
                    spec.stage,
                    trial,
                    error.replace('\n', " ")
                ),
            )?;
            return Err(error);
        }
        eprintln!(
            "stage {} trial {} finished in {:.1}s",
            spec.stage,
            trial,
            started.elapsed().as_secs_f64()
        );
        let retain = args.keep || (spec.retain_first && trial == 0);
        if !retain {
            let _ = fs::remove_dir_all(&directory);
        }
    }
    Ok(())
}

fn run_trial(args: &Args, spec: &Spec, trial: usize, directory: &Path) -> Result<(), String> {
    let _ = fs::remove_dir_all(directory);
    fs::create_dir_all(directory.join("vfcl")).map_err(|error| format!("{error:?}"))?;
    fs::create_dir_all(directory.join("vfpk")).map_err(|error| format!("{error:?}"))?;
    let mut cursor = Cursor::open(spec.workload)?;
    let mut store = VersionStore::open(directory.join("shared"), spec.workload.dimension)
        .map_err(|error| format!("{error:?}"))?;
    let mut frozen = Vec::new();
    let mut digests = Vec::new();
    let mut marker: Option<(u64, Vec<f32>)> = None;
    let order = architecture_order(trial);
    let mode = if spec.full_resubmit {
        "full"
    } else {
        "incremental"
    };
    let record = Record {
        args,
        spec,
        trial,
        mode,
    };
    for _ in 0..spec.workload.versions {
        check_frozen_lengths(&frozen)?;
        let generated = Instant::now();
        let advance = cursor.advance()?;
        let generate_ns = generated.elapsed().as_nanos();
        remember_marker(spec, &advance, &cursor, &mut marker);
        digests.push(payload_digest(cursor.payloads(), spec.workload.dimension)?);
        write_timing(
            &record,
            advance.version,
            "dataset",
            "generate",
            generate_ns,
            0,
        )?;
        let mut published = Vec::new();
        for architecture in order {
            published.push((
                architecture,
                publish_one(
                    architecture,
                    spec,
                    &advance,
                    &cursor,
                    &mut store,
                    directory,
                    &mut frozen,
                )?,
            ));
        }
        let vfcl_total = published
            .iter()
            .find(|(architecture, _)| *architecture == "vfcl")
            .map(|(_, stats)| stats.total_encoded)
            .ok_or("vfcl publication was missing")?;
        for (architecture, stats) in &published {
            write_publication(&record, advance.version, architecture, stats)?;
            write_storage(&record, advance.version, architecture, stats, vfcl_total)?;
        }
        eprintln!(
            "  {} trial {} version {} objects {}",
            spec.stage,
            trial,
            advance.version,
            cursor.objects()
        );
    }
    confirm_frozen(&frozen)?;
    check_object_count(spec, &cursor, &store)?;
    check_formulas(args, spec, trial, directory)?;
    note_layout(args, spec, trial, &store, directory)?;
    write_file_list(args, spec, trial, directory)?;
    drop(store);
    measure_reload(args, spec, trial, mode, directory, &digests, &marker)?;
    if let Some(sample) = working_set_sample() {
        append_line(
            &args.out.join("memory.txt"),
            &format!(
                "stage={} trial={} working_set_bytes={sample} note=sampled_after_the_trial_not_a_peak",
                spec.stage, trial
            ),
        )?;
    }
    append_line(
        &args.out.join("summary.txt"),
        &format!(
            "stage={} trial={} mode={mode} repairs={} objects={} order={}",
            spec.stage,
            trial,
            cursor.repairs(),
            cursor.objects(),
            order.join(",")
        ),
    )?;
    confirm_csv(args)?;
    Ok(())
}

fn publish_one(
    architecture: &str,
    spec: &Spec,
    advance: &Advance,
    cursor: &Cursor,
    store: &mut VersionStore,
    directory: &Path,
    frozen: &mut Vec<FrozenFile>,
) -> Result<PublishStats, String> {
    let mut stats = empty_stats();
    let started = Instant::now();
    match architecture {
        "vfcl" | "vfpk" => publish_snapshot(
            architecture,
            spec,
            advance,
            cursor,
            directory,
            frozen,
            &mut stats,
        )?,
        "shared" => publish_shared(spec, advance, cursor, store, directory, frozen, &mut stats)?,
        other => return Err(format!("unknown architecture {other}")),
    }
    stats.publish_ns = started.elapsed().as_nanos();
    stats.total_encoded = directory_bytes(&directory.join(architecture_dir(architecture)))?;
    Ok(stats)
}

fn publish_snapshot(
    architecture: &str,
    spec: &Spec,
    advance: &Advance,
    cursor: &Cursor,
    directory: &Path,
    frozen: &mut Vec<FrozenFile>,
    stats: &mut PublishStats,
) -> Result<(), String> {
    let built = Instant::now();
    let collection = collection_from(cursor.payloads(), spec.workload.dimension)?;
    stats.build_ns = built.elapsed().as_nanos();
    let saved = Instant::now();
    let path = if architecture == "vfcl" {
        directory.join(format!("vfcl/v{}.vfcl", advance.version))
    } else {
        directory.join(format!("vfpk/v{}.vfpk", advance.version))
    };
    if architecture == "vfcl" {
        collection
            .save(&path)
            .map_err(|error| format!("{error:?}"))?;
    } else {
        collection
            .save_packed(&path)
            .map_err(|error| format!("{error:?}"))?;
    }
    stats.save_ns = saved.elapsed().as_nanos();
    let len = remember(frozen, &path, false)?;
    stats.supplied = spec.workload.records;
    stats.new_objects = spec.workload.records;
    stats.retained_objects = 0;
    stats.total_objects = spec
        .workload
        .records
        .checked_mul(advance.version)
        .ok_or("snapshot object count overflow")?;
    stats.segments = advance.version;
    stats.new_segment_bytes = len;
    stats.new_manifest_bytes = 0;
    Ok(())
}

fn publish_shared(
    spec: &Spec,
    advance: &Advance,
    cursor: &Cursor,
    store: &mut VersionStore,
    directory: &Path,
    frozen: &mut Vec<FrozenFile>,
    stats: &mut PublishStats,
) -> Result<(), String> {
    let refs = batch_refs(spec, advance, cursor);
    stats.supplied = refs.len();
    let inserted = Instant::now();
    let put = store
        .objects_mut()
        .put_batch(&refs)
        .map_err(|error| format!("{error:?}"))?;
    stats.hash_insert_ns = inserted.elapsed().as_nanos();
    if let Some(segment) = put.segment {
        let path = directory.join("shared").join(format!("s{segment:08}.vfsg"));
        stats.new_segment_bytes = remember(frozen, &path, true)?;
    }
    let manifested = Instant::now();
    let manifest = if spec.full_resubmit {
        let collection = collection_from(cursor.payloads(), spec.workload.dimension)?;
        Manifest::from_collection(&collection).map_err(|error| error.to_string())?
    } else {
        manifest_from_ids(spec.workload.dimension, cursor)?
    };
    stats.manifest_ns = manifested.elapsed().as_nanos();
    let published = Instant::now();
    let name = format!("v{}", advance.version);
    store
        .publish_version(&name, &manifest)
        .map_err(|error| format!("{error:?}"))?;
    stats.publish_call_ns = published.elapsed().as_nanos();
    let manifest_path = directory
        .join("shared")
        .join("versions")
        .join(format!("v-{name}.vfml"));
    stats.new_manifest_bytes = remember(frozen, &manifest_path, true)?;
    let _ = remember(frozen, &directory.join("shared").join("store.vfst"), true)?;
    stats.new_objects = usize::try_from(put.new_objects).map_err(|_| "new object count")?;
    stats.total_objects = store.objects().object_count();
    stats.retained_objects = stats
        .total_objects
        .checked_sub(stats.new_objects)
        .ok_or("retained object count underflow")?;
    stats.segments = segment_files(&directory.join("shared"))?;
    Ok(())
}

fn measure_reload(
    args: &Args,
    spec: &Spec,
    trial: usize,
    mode: &str,
    directory: &Path,
    digests: &[String],
    marker: &Option<(u64, Vec<f32>)>,
) -> Result<(), String> {
    let record = Record {
        args,
        spec,
        trial,
        mode,
    };
    let discovered = Instant::now();
    let mut vfcl_names = directory_names(&directory.join("vfcl"))?;
    vfcl_names.sort();
    write_timing(
        &record,
        0,
        "vfcl",
        "discover",
        discovered.elapsed().as_nanos(),
        vfcl_names.len(),
    )?;
    let discovered = Instant::now();
    let mut vfpk_names = directory_names(&directory.join("vfpk"))?;
    vfpk_names.sort();
    write_timing(
        &record,
        0,
        "vfpk",
        "discover",
        discovered.elapsed().as_nanos(),
        vfpk_names.len(),
    )?;
    let opened = Instant::now();
    let store = VersionStore::open(directory.join("shared"), spec.workload.dimension)
        .map_err(|error| format!("{error:?}"))?;
    write_timing(
        &record,
        0,
        "shared",
        "reopen",
        opened.elapsed().as_nanos(),
        0,
    )?;
    let listed = Instant::now();
    let versions = store
        .list_versions()
        .map_err(|error| format!("{error:?}"))?;
    write_timing(
        &record,
        0,
        "shared",
        "list",
        listed.elapsed().as_nanos(),
        versions.len(),
    )?;
    let mut expected_names: Vec<String> = (1..=spec.workload.versions)
        .map(|version| format!("v{version}"))
        .collect();
    expected_names.sort();
    if versions != expected_names {
        return Err(format!("discovered versions {versions:?}"));
    }
    let mut marker_hits: Vec<Vec<Hit>> = Vec::new();
    for version in 1..=spec.workload.versions {
        compare_version(
            &record,
            directory,
            &store,
            version,
            &digests[version - 1],
            marker,
            &mut marker_hits,
        )?;
    }
    if let Some((id, payload)) = marker {
        let first = marker_hits.first().ok_or("missing version 1 marker hits")?;
        let last = marker_hits.last().ok_or("missing last marker hits")?;
        if first == last {
            append_line(
                &args.out.join("summary.txt"),
                &format!(
                    "stage={} trial={} marker_id={id} marker_hits=same_on_version_1_and_last",
                    spec.stage, trial
                ),
            )?;
        } else {
            append_line(
                &args.out.join("summary.txt"),
                &format!(
                    "stage={} trial={} marker_id={id} marker_hits=differ bytes={}",
                    spec.stage,
                    trial,
                    payload.len()
                ),
            )?;
        }
    }
    Ok(())
}

fn compare_version(
    record: &Record<'_>,
    directory: &Path,
    store: &VersionStore,
    version: usize,
    digest: &str,
    marker: &Option<(u64, Vec<f32>)>,
    marker_hits: &mut Vec<Vec<Hit>>,
) -> Result<(), String> {
    let loaded = Instant::now();
    let vfcl = Collection::load(directory.join(format!("vfcl/v{version}.vfcl")))
        .map_err(|error| format!("{error:?}"))?;
    write_timing(
        record,
        version,
        "vfcl",
        "load",
        loaded.elapsed().as_nanos(),
        0,
    )?;
    let loaded = Instant::now();
    let vfpk = Collection::load_packed(directory.join(format!("vfpk/v{version}.vfpk")))
        .map_err(|error| format!("{error:?}"))?;
    write_timing(
        record,
        version,
        "vfpk",
        "load",
        loaded.elapsed().as_nanos(),
        0,
    )?;
    let fetched = Instant::now();
    let manifest = store
        .get_manifest(&format!("v{version}"))
        .map_err(|error| format!("{error:?}"))?;
    write_timing(
        record,
        version,
        "shared",
        "get_manifest",
        fetched.elapsed().as_nanos(),
        0,
    )?;
    let resolved_at = Instant::now();
    let resolved = manifest
        .resolve(store.objects())
        .map_err(|error| format!("{error:?}"))?;
    write_timing(
        record,
        version,
        "shared",
        "resolve",
        resolved_at.elapsed().as_nanos(),
        0,
    )?;
    if vfcl.dimension() != record.spec.workload.dimension || vfcl.metric() != Metric::Dot {
        return Err(format!(
            "version {version} has the wrong dimension or metric"
        ));
    }
    let vfcl_digest = collection_digest(&vfcl)?;
    let vfpk_digest = collection_digest(&vfpk)?;
    let shared_digest = collection_digest(&resolved)?;
    if vfcl_digest != digest || vfpk_digest != digest || shared_digest != digest {
        return Err(format!(
            "version {version} bytes differ across the generator and the three files"
        ));
    }
    check_marker(version, record.spec.workload.versions, marker, &vfcl)?;
    let query = vfcl.rows().next().ok_or("empty version")?.1.to_vec();
    let left = vfcl
        .search(&query, SEARCH_K)
        .map_err(|error| format!("{error:?}"))?;
    let middle = vfpk
        .search(&query, SEARCH_K)
        .map_err(|error| format!("{error:?}"))?;
    let right = resolved
        .search(&query, SEARCH_K)
        .map_err(|error| format!("{error:?}"))?;
    if left != middle || left != right {
        return Err(format!("version {version} search hits differ"));
    }
    if let Some((_, payload)) = marker {
        let marker_query = vfcl
            .search(payload, SEARCH_K)
            .map_err(|error| format!("{error:?}"))?;
        let packed = vfpk
            .search(payload, SEARCH_K)
            .map_err(|error| format!("{error:?}"))?;
        let shared = resolved
            .search(payload, SEARCH_K)
            .map_err(|error| format!("{error:?}"))?;
        if marker_query != packed || marker_query != shared {
            return Err(format!("version {version} marker search hits differ"));
        }
        if version == 1 || version == record.spec.workload.versions {
            marker_hits.push(marker_query);
        }
    }
    if record.spec.latency_versions.contains(&version) {
        time_search(record, version, "vfcl", &vfcl, &query)?;
        time_search(record, version, "vfpk", &vfpk, &query)?;
        time_search(record, version, "shared", &resolved, &query)?;
    }
    Ok(())
}

fn time_search(
    record: &Record<'_>,
    version: usize,
    architecture: &str,
    collection: &Collection,
    query: &[f32],
) -> Result<(), String> {
    let _ = collection
        .search(query, SEARCH_K)
        .map_err(|error| format!("{error:?}"))?;
    let mut samples = Vec::with_capacity(SEARCH_SAMPLES);
    let started = Instant::now();
    for _ in 0..SEARCH_SAMPLES {
        let once = Instant::now();
        let _ = collection
            .search(query, SEARCH_K)
            .map_err(|error| format!("{error:?}"))?;
        samples.push(once.elapsed().as_nanos());
    }
    let total = started.elapsed().as_nanos();
    write_timing(
        record,
        version,
        architecture,
        "search_median",
        rng::percentile(&samples, 50)?,
        SEARCH_SAMPLES,
    )?;
    write_timing(
        record,
        version,
        architecture,
        "search_p95",
        rng::percentile(&samples, 95)?,
        SEARCH_SAMPLES,
    )?;
    write_timing(
        record,
        version,
        architecture,
        "search_total",
        total,
        SEARCH_SAMPLES,
    )?;
    Ok(())
}

fn check_marker(
    version: usize,
    versions: usize,
    marker: &Option<(u64, Vec<f32>)>,
    collection: &Collection,
) -> Result<(), String> {
    let Some((id, payload)) = marker else {
        return Ok(());
    };
    let found = collection.rows().find(|(row_id, _)| row_id == id);
    if version == versions {
        let Some((_, row)) = found else {
            return Err("the replacement record is missing from the last version".to_string());
        };
        if row != payload.as_slice() {
            return Err("the last version does not hold the replacement bits".to_string());
        }
        return Ok(());
    }
    if version == 1 && collection.rows().any(|(_, row)| row == payload.as_slice()) {
        return Err("version 1 contains a payload that was drawn for the last version".to_string());
    }
    Ok(())
}

fn check_object_count(spec: &Spec, cursor: &Cursor, store: &VersionStore) -> Result<(), String> {
    if spec.full_resubmit {
        return Ok(());
    }
    let expected = expected_objects(
        u64::try_from(spec.workload.records).map_err(|_| "records")?,
        u64::try_from(spec.workload.versions).map_err(|_| "versions")?,
        u64::try_from(spec.workload.replacements).map_err(|_| "replacements")?,
    )?;
    if cursor.objects() != usize::try_from(expected).map_err(|_| "objects")? {
        return Err(format!(
            "unique objects were {} and the no-reuse prediction is {expected}",
            cursor.objects()
        ));
    }
    if store.objects().object_count() != cursor.objects() {
        return Err(format!(
            "store objects {} did not match drawn objects {}",
            store.objects().object_count(),
            cursor.objects()
        ));
    }
    Ok(())
}

fn check_formulas(args: &Args, spec: &Spec, trial: usize, directory: &Path) -> Result<(), String> {
    let records = u64::try_from(spec.workload.records).map_err(|_| "records")?;
    let dimension = u64::try_from(spec.workload.dimension).map_err(|_| "dimension")?;
    let versions = u64::try_from(spec.workload.versions).map_err(|_| "versions")?;
    let replacements = u64::try_from(spec.workload.replacements).map_err(|_| "replacements")?;
    let vfcl = directory_bytes(&directory.join("vfcl"))?;
    let vfpk = directory_bytes(&directory.join("vfpk"))?;
    let shared = directory_bytes(&directory.join("shared"))?;
    let expect_vfcl = vfcl_encoded_len(records, dimension)?.saturating_mul(versions);
    let expect_vfpk = vfpk_encoded_len(records, records, dimension)?.saturating_mul(versions);
    let expect_shared = shared_encoded_len(records, versions, replacements, dimension)?;
    append_line(
        &args.out.join("summary.txt"),
        &format!(
            "stage={} trial={} vfcl_bytes={vfcl} vfcl_expected={expect_vfcl} vfpk_bytes={vfpk} vfpk_expected={expect_vfpk} shared_bytes={shared} shared_expected={expect_shared}",
            spec.stage, trial
        ),
    )?;
    if vfcl != expect_vfcl || vfpk != expect_vfpk || shared != expect_shared {
        return Err(format!(
            "encoded lengths vfcl {vfcl}/{expect_vfcl} vfpk {vfpk}/{expect_vfpk} shared {shared}/{expect_shared}"
        ));
    }
    Ok(())
}

fn note_layout(
    args: &Args,
    spec: &Spec,
    trial: usize,
    store: &VersionStore,
    directory: &Path,
) -> Result<(), String> {
    let objects = store.objects().object_count() as u64;
    let segments = segment_files(&directory.join("shared"))? as u64;
    let records = spec.workload.records as u64;
    let versions = spec.workload.versions as u64;
    let dimension = spec.workload.dimension as u64;
    let payload = objects * dimension * 4;
    let identifiers = objects * 32;
    let segment_overhead = segments * 52;
    let manifest_records = versions * records * 40;
    let manifest_overhead = versions * 60;
    let config = 16u64;
    let sum =
        payload + identifiers + segment_overhead + manifest_records + manifest_overhead + config;
    let encoded = directory_bytes(&directory.join("shared"))?;
    let one_vfcl = vfcl_encoded_len(records, dimension)?;
    append_line(
        &args.out.join("summary.txt"),
        &format!(
            "stage={} trial={} payload_bytes={payload} content_id_bytes={identifiers} segment_overhead={segment_overhead} manifest_record_bytes={manifest_records} manifest_overhead={manifest_overhead} config_bytes={config} breakdown_sum={sum} encoded={encoded} one_vfcl={one_vfcl} segments={segments} objects={objects}",
            spec.stage, trial
        ),
    )?;
    if sum != encoded {
        return Err(format!(
            "shared breakdown {sum} did not match encoded length {encoded}"
        ));
    }
    note_unexpected(&directory.join("shared"))?;
    Ok(())
}

fn write_file_list(args: &Args, spec: &Spec, trial: usize, directory: &Path) -> Result<(), String> {
    let mut lines = Vec::new();
    visit_files(directory, &mut lines)?;
    lines.sort();
    for (path, len) in lines {
        append_line(
            &args.out.join("files.txt"),
            &format!(
                "stage={} trial={} bytes={len} path={}",
                spec.stage,
                trial,
                path.display()
            ),
        )?;
    }
    Ok(())
}

fn remember_marker(
    spec: &Spec,
    advance: &Advance,
    cursor: &Cursor,
    marker: &mut Option<(u64, Vec<f32>)>,
) {
    if advance.version != spec.workload.versions {
        return;
    }
    let Some(&index) = advance.replaced.first() else {
        return;
    };
    let start = index * spec.workload.dimension;
    let end = start + spec.workload.dimension;
    *marker = Some(((index as u64) + 1, cursor.payloads()[start..end].to_vec()));
}

fn batch_refs<'a>(spec: &Spec, advance: &Advance, cursor: &'a Cursor) -> Vec<&'a [f32]> {
    if spec.full_resubmit || advance.version == 1 {
        return cursor.payloads().chunks(spec.workload.dimension).collect();
    }
    advance
        .replaced
        .iter()
        .map(|index| {
            let start = index * spec.workload.dimension;
            &cursor.payloads()[start..start + spec.workload.dimension]
        })
        .collect()
}

fn manifest_from_ids(dimension: usize, cursor: &Cursor) -> Result<Manifest, String> {
    let records = cursor
        .content_ids()
        .iter()
        .enumerate()
        .map(|(index, id)| LogicalRecord {
            id: (index as u64) + 1,
            content_id: *id,
        })
        .collect();
    Manifest::try_from_records(dimension, Metric::Dot, records).map_err(|error| error.to_string())
}

fn collection_from(payloads: &[f32], dimension: usize) -> Result<Collection, String> {
    let mut collection =
        Collection::new(dimension, Metric::Dot).map_err(|error| format!("{error:?}"))?;
    for (index, row) in payloads.chunks(dimension).enumerate() {
        collection
            .insert((index as u64) + 1, row)
            .map_err(|error| format!("{error:?}"))?;
    }
    Ok(collection)
}

fn architecture_order(trial: usize) -> [&'static str; 3] {
    match trial % 3 {
        0 => ["vfcl", "vfpk", "shared"],
        1 => ["shared", "vfpk", "vfcl"],
        _ => ["vfpk", "vfcl", "shared"],
    }
}

fn architecture_dir(architecture: &str) -> &str {
    match architecture {
        "vfcl" => "vfcl",
        "vfpk" => "vfpk",
        _ => "shared",
    }
}

fn empty_stats() -> PublishStats {
    PublishStats {
        supplied: 0,
        new_objects: 0,
        retained_objects: 0,
        total_objects: 0,
        segments: 0,
        new_segment_bytes: 0,
        new_manifest_bytes: 0,
        total_encoded: 0,
        publish_ns: 0,
        hash_insert_ns: 0,
        manifest_ns: 0,
        publish_call_ns: 0,
        build_ns: 0,
        save_ns: 0,
    }
}

fn write_publication(
    record: &Record<'_>,
    version: usize,
    architecture: &str,
    stats: &PublishStats,
) -> Result<(), String> {
    write_timing(
        record,
        version,
        architecture,
        "publish_total",
        stats.publish_ns,
        0,
    )?;
    if architecture == "shared" {
        write_timing(
            record,
            version,
            architecture,
            "hash_insert",
            stats.hash_insert_ns,
            0,
        )?;
        write_timing(
            record,
            version,
            architecture,
            "manifest",
            stats.manifest_ns,
            0,
        )?;
        write_timing(
            record,
            version,
            architecture,
            "publish_version",
            stats.publish_call_ns,
            0,
        )?;
    } else {
        write_timing(record, version, architecture, "build", stats.build_ns, 0)?;
        write_timing(record, version, architecture, "save", stats.save_ns, 0)?;
    }
    Ok(())
}

fn write_storage(
    record: &Record<'_>,
    version: usize,
    architecture: &str,
    stats: &PublishStats,
    vfcl_total: u64,
) -> Result<(), String> {
    let reduction = if architecture == "vfcl" {
        0.0
    } else {
        percent_reduction(vfcl_total, stats.total_encoded)?
    };
    append_csv(
        &record.args.out.join("storage.csv"),
        STORAGE_HEADER,
        &format!(
            "{},{},{},{version},{architecture},{},{},{},{},{},{},{},{},{},{reduction:.6}",
            record.spec.stage,
            record.trial,
            record.mode,
            stats.supplied,
            stats.new_objects,
            stats.retained_objects,
            stats.total_objects,
            stats.segments,
            stats.new_segment_bytes,
            stats.new_manifest_bytes,
            stats.total_encoded,
            stats.publish_ns
        ),
    )
}

fn write_timing(
    record: &Record<'_>,
    version: usize,
    architecture: &str,
    phase: &str,
    ns: u128,
    queries: usize,
) -> Result<(), String> {
    append_csv(
        &record.args.out.join("timing.csv"),
        TIMING_HEADER,
        &format!(
            "{},{},{},{version},{architecture},{phase},{ns},{queries}",
            record.spec.stage, record.trial, record.mode
        ),
    )
}

fn confirm_csv(args: &Args) -> Result<(), String> {
    for (name, header) in [
        ("storage.csv", STORAGE_HEADER),
        ("timing.csv", TIMING_HEADER),
    ] {
        let text = fs::read_to_string(args.out.join(name)).map_err(|error| format!("{error:?}"))?;
        let report = finished_data_rows(&text, header)?;
        if report.partial_tail {
            return Err(format!("{name} ended on a partial row"));
        }
    }
    Ok(())
}

fn remember(frozen: &mut Vec<FrozenFile>, path: &Path, digest: bool) -> Result<u64, String> {
    if let Some(existing) = frozen.iter().find(|item| item.path == path) {
        return Ok(existing.len);
    }
    let len = fs::metadata(path).map_err(|error| error.to_string())?.len();
    let digest = if digest {
        Some(file_digest(path)?)
    } else {
        None
    };
    frozen.push(FrozenFile {
        path: path.to_path_buf(),
        len,
        digest,
    });
    Ok(len)
}

fn check_frozen_lengths(frozen: &[FrozenFile]) -> Result<(), String> {
    for item in frozen {
        let len = fs::metadata(&item.path)
            .map_err(|error| error.to_string())?
            .len();
        if len != item.len {
            return Err(format!(
                "{} changed length from {} to {len}",
                item.path.display(),
                item.len
            ));
        }
    }
    Ok(())
}

fn confirm_frozen(frozen: &[FrozenFile]) -> Result<(), String> {
    check_frozen_lengths(frozen)?;
    for item in frozen {
        let Some(digest) = &item.digest else {
            continue;
        };
        let current = file_digest(&item.path)?;
        if current != *digest {
            return Err(format!(
                "{} bytes changed after publication",
                item.path.display()
            ));
        }
    }
    Ok(())
}

fn payload_digest(payloads: &[f32], dimension: usize) -> Result<String, String> {
    let mut hasher = Sha256::new();
    for (index, row) in payloads.chunks(dimension).enumerate() {
        let id = ((index as u64) + 1).to_le_bytes();
        hasher.update(id);
        for value in row {
            hasher.update(value.to_bits().to_le_bytes());
        }
    }
    Ok(hex(&hasher.finalize()))
}

fn collection_digest(collection: &Collection) -> Result<String, String> {
    let mut hasher = Sha256::new();
    for (id, row) in collection.rows() {
        hasher.update(id.to_le_bytes());
        for value in row {
            hasher.update(value.to_bits().to_le_bytes());
        }
    }
    Ok(hex(&hasher.finalize()))
}

fn file_digest(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|error| format!("{error:?}"))?;
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    Ok(hex(&hasher.finalize()))
}

fn directory_bytes(dir: &Path) -> Result<u64, String> {
    let mut total = 0u64;
    let mut files = Vec::new();
    visit_files(dir, &mut files)?;
    for (_, len) in files {
        total = total.checked_add(len).ok_or("directory byte overflow")?;
    }
    Ok(total)
}

fn visit_files(dir: &Path, files: &mut Vec<(PathBuf, u64)>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| format!("{error:?}"))?;
        let path = entry.path();
        if path.is_dir() {
            visit_files(&path, files)?;
        } else {
            let len = entry.metadata().map_err(|error| error.to_string())?.len();
            files.push((path, len));
        }
    }
    Ok(())
}

fn directory_names(dir: &Path) -> Result<Vec<String>, String> {
    let mut names = Vec::new();
    for entry in fs::read_dir(dir).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| format!("{error:?}"))?;
        if entry.path().is_file() {
            names.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    Ok(names)
}

fn segment_files(dir: &Path) -> Result<usize, String> {
    let mut count = 0usize;
    for entry in fs::read_dir(dir).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| format!("{error:?}"))?;
        if entry.file_name().to_string_lossy().ends_with(".vfsg") {
            count += 1;
        }
    }
    Ok(count)
}

fn note_unexpected(dir: &Path) -> Result<(), String> {
    let mut unexpected = Vec::new();
    collect_unexpected(dir, dir, &mut unexpected)?;
    if unexpected.is_empty() {
        Ok(())
    } else {
        Err(format!("unexpected store files: {}", unexpected.join(", ")))
    }
}

fn collect_unexpected(root: &Path, dir: &Path, unexpected: &mut Vec<String>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| format!("{error:?}"))?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            if name != "versions" || dir != root {
                unexpected.push(name);
            } else {
                collect_unexpected(root, &path, unexpected)?;
            }
            continue;
        }
        let allowed = name == "store.vfst"
            || is_segment_name(&name)
            || (dir.ends_with("versions") && is_version_name(&name));
        if !allowed || name.contains("vf-tmp") {
            unexpected.push(name);
        }
    }
    Ok(())
}

fn is_segment_name(name: &str) -> bool {
    let Some(body) = name
        .strip_prefix('s')
        .and_then(|text| text.strip_suffix(".vfsg"))
    else {
        return false;
    };
    body.len() == 8 && body.bytes().all(|byte| byte.is_ascii_digit())
}

fn is_version_name(name: &str) -> bool {
    name.starts_with("v-") && name.ends_with(".vfml") && !name.contains('/') && !name.contains('\\')
}

fn working_set_sample() -> Option<u64> {
    let output = Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            &format!("(Get-Process -Id {}).WorkingSet64", std::process::id()),
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()?.trim().parse().ok()
}

fn write_environment(out: &Path) -> Result<(), String> {
    let revision = command_text("git", &["rev-parse", "HEAD"]);
    let rustc = command_text("rustc", &["-V"]);
    let cargo = command_text("cargo", &["-V"]);
    append_line(
        &out.join("environment.txt"),
        &format!(
            "revision={revision} rustc={rustc} cargo={cargo} os={} arch={} seed={:#x} timing=nanoseconds cache=warm_process allocated_space=not_measured_from_safe_std",
            std::env::consts::OS,
            std::env::consts::ARCH,
            rng::SEED
        ),
    )
}

fn command_text(program: &str, args: &[&str]) -> String {
    let Ok(output) = Command::new(program).args(args).output() else {
        return "unavailable".to_string();
    };
    if !output.status.success() {
        return "unavailable".to_string();
    }
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

fn append_csv(path: &Path, header: &str, row: &str) -> Result<(), String> {
    if !path.exists() {
        append_line(path, header)?;
    }
    append_line(path, row)
}

fn append_line(path: &Path, line: &str) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| format!("{error:?}"))?;
    writeln!(file, "{line}").map_err(|error| format!("{error:?}"))?;
    file.flush().map_err(|error| format!("{error:?}"))?;
    file.sync_data().map_err(|error| format!("{error:?}"))?;
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}
