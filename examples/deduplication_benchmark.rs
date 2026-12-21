//! Release-build comparison of version 1 files and packed files.
//!
//! Pass `--out` with a directory outside the source tree. The vectors are
//! synthetic. This example does not compare VectorForge with another database.
//! Encoding time includes growth of an initially empty output buffer.
//! Save time includes a second encode plus the same flush, file sync, and
//! rename used by the library. On Windows that path does not sync the parent
//! directory.

#[path = "../benchmarks/dedup.rs"]
mod dedup;
#[path = "../benchmarks/rng.rs"]
mod rng;

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use dedup::{
    Arrangement, Dataset, bytes_added_by_packing, encoded_parts, generate_dataset, insert_dataset,
    packed_bytes, percent_storage_reduction, queries_after_dataset, same_hits, storage_break_even,
    version1_bytes,
};
use rng::percentile;
use vectorforge::{Collection, ContentId, Metric};

const SYNC_POLICY: &str =
    "temporary file, flush, sync_all, rename; Windows safe std does not sync the parent directory";

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut stage = None;
    let mut out = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--smoke" => set_stage(&mut stage, Stage::Smoke)?,
            "--primary" => set_stage(&mut stage, Stage::Primary)?,
            "--low" => set_stage(&mut stage, Stage::Low)?,
            "--large" => set_stage(&mut stage, Stage::Large)?,
            "--break-even" => set_stage(&mut stage, Stage::BreakEven)?,
            "--out" => {
                out = Some(PathBuf::from(args.next().ok_or("--out needs a directory")?));
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let stage = stage.ok_or("pass one of --smoke, --primary, --low, --large, or --break-even")?;
    let out = out.ok_or("pass --out with a directory outside the source tree")?;
    fs::create_dir_all(&out).map_err(show)?;
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let resolved = out.canonicalize().map_err(show)?;
    if resolved.starts_with(source.canonicalize().map_err(show)?) {
        return Err("output directory must be outside the source tree".to_string());
    }
    if stage == Stage::BreakEven {
        write_break_even(&out)?;
        return Ok(());
    }
    if stage == Stage::Large {
        let free_mb = free_memory_mb()?;
        if free_mb < 2_500 {
            return Err(format!(
                "skipping 50,000-record runs: only {free_mb} MB free, wanted at least 2500"
            ));
        }
        println!("free memory before the large stage: {free_mb} MB");
    }
    fs::write(out.join("environment.md"), environment_note(&resolved)?).map_err(show)?;
    let mut rows = vec![csv_header()];
    let mut notes = Vec::new();
    for work in stage.works() {
        let measured = measure(&out, &work)?;
        notes.push(measured.note);
        rows.extend(measured.rows);
        println!("{}", notes.last().expect("note"));
    }
    let file_name = match stage {
        Stage::Smoke => "smoke.csv",
        Stage::Primary => "primary.csv",
        Stage::Low => "low.csv",
        Stage::Large => "large.csv",
        Stage::BreakEven => "break-even.csv",
    };
    fs::write(out.join(file_name), rows.join("\n") + "\n").map_err(show)?;
    fs::write(
        out.join(file_name.replace(".csv", ".md")),
        notes.join("\n\n") + "\n",
    )
    .map_err(show)?;
    println!("wrote {}", out.join(file_name).display());
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Smoke,
    Primary,
    Low,
    Large,
    BreakEven,
}

impl Stage {
    fn works(self) -> Vec<Work> {
        match self {
            Stage::Smoke => vec![
                Work::new("smoke-unique", 32, 8, 0, false, Metric::Dot, 1, 8),
                Work::new("smoke-half", 32, 8, 50, false, Metric::Dot, 1, 8),
                Work::new("smoke-grouped", 32, 8, 50, true, Metric::Dot, 1, 4),
                Work::new("smoke-cosine", 32, 8, 50, false, Metric::Cosine, 1, 4),
                Work::new(
                    "smoke-squared",
                    32,
                    8,
                    50,
                    false,
                    Metric::SquaredEuclidean,
                    1,
                    4,
                ),
            ],
            Stage::Primary => matrix(10_000, &[128, 384, 768], &[0, 10, 25, 50, 90, 99], 5, 40),
            Stage::Low => {
                let mut works = matrix(10_000, &[3], &[0, 50, 90, 99], 5, 20);
                works.extend(matrix(10_000, &[32], &[0, 25, 50, 90], 5, 20));
                works
            }
            Stage::Large => matrix(50_000, &[768], &[0, 25, 50, 90, 99], 3, 10),
            Stage::BreakEven => Vec::new(),
        }
    }
}

struct Work {
    name: String,
    logical: usize,
    dimension: usize,
    percent: u8,
    grouped: bool,
    metric: Metric,
    trials: usize,
    search_queries: usize,
}

struct Measured {
    rows: Vec<String>,
    note: String,
}

impl Work {
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: &str,
        logical: usize,
        dimension: usize,
        percent: u8,
        grouped: bool,
        metric: Metric,
        trials: usize,
        search_queries: usize,
    ) -> Self {
        Self {
            name: name.to_string(),
            logical,
            dimension,
            percent,
            grouped,
            metric,
            trials,
            search_queries,
        }
    }
}

fn matrix(
    logical: usize,
    dimensions: &[usize],
    percents: &[u8],
    trials: usize,
    search_queries: usize,
) -> Vec<Work> {
    let mut works = Vec::new();
    for dimension in dimensions {
        for percent in percents {
            works.push(Work::new(
                &format!("n{logical}-d{dimension}-p{percent}"),
                logical,
                *dimension,
                *percent,
                false,
                Metric::Dot,
                trials,
                search_queries,
            ));
        }
    }
    works
}

fn measure(out: &Path, work: &Work) -> Result<Measured, String> {
    let arrangement = if work.grouped {
        Arrangement::Grouped
    } else {
        Arrangement::Interleaved
    };
    let dataset = generate_dataset(work.logical, work.dimension, work.percent, arrangement)?;
    let collection = insert_dataset(&dataset, work.metric)?;
    let queries = queries_after_dataset(&dataset, work.search_queries.max(1))?;
    let parts = encoded_parts(
        u64::try_from(dataset.logical).map_err(|_| "logical")?,
        u64::try_from(dataset.unique).map_err(|_| "unique")?,
        u64::try_from(dataset.dimension).map_err(|_| "dimension")?,
    )?;
    check_collection(&collection, &dataset, &queries, work.search_queries.max(1))?;
    let hash_ns = time_content_ids(&dataset)?;
    let mut resident = None;
    if work.dimension >= 128 && work.percent == 0 {
        let plain = version1_bytes(&collection)?;
        let packed = packed_bytes(&collection)?;
        resident = working_set_bytes().ok();
        std::hint::black_box(plain.len());
        std::hint::black_box(packed.len());
    }
    warmup(&collection)?;
    let mut rows = Vec::new();
    let mut encodes_plain = Vec::new();
    let mut encodes_packed = Vec::new();
    let mut decodes_plain = Vec::new();
    let mut decodes_packed = Vec::new();
    let mut saves_plain = Vec::new();
    let mut saves_packed = Vec::new();
    let mut loads_plain = Vec::new();
    let mut loads_packed = Vec::new();
    let mut searches_plain = Vec::new();
    let mut searches_packed = Vec::new();
    let mut plain_len = 0u64;
    let mut packed_len = 0u64;
    for trial in 1..=work.trials {
        let vfcl_first = trial % 2 == 1;
        let mut trial_plain = None;
        let mut trial_packed = None;
        let order = if vfcl_first {
            [false, true]
        } else {
            [true, false]
        };
        for packed in order {
            let encoded = time_encode(&collection, packed)?;
            if encoded.len as u64
                != if packed {
                    parts.vfpk_bytes
                } else {
                    parts.vfcl_bytes
                }
            {
                return Err(format!(
                    "{} encoded {} bytes, formula {}",
                    work.name,
                    encoded.len,
                    if packed {
                        parts.vfpk_bytes
                    } else {
                        parts.vfcl_bytes
                    }
                ));
            }
            let decoded = time_decode(&encoded.bytes, packed)?;
            if trial == 1 {
                let restored = version1_bytes(&decoded.collection)?;
                let original = version1_bytes(&collection)?;
                if restored != original {
                    return Err(format!("{} decode changed logical bytes", work.name));
                }
            }
            let directory = out
                .join("runs")
                .join(&work.name)
                .join(format!("trial-{trial}"));
            let saved = time_save_load(&collection, &directory, packed, false)?;
            if saved.bytes != encoded.len as u64 {
                return Err(format!(
                    "{} file length {} did not match encoded length {}",
                    work.name, saved.bytes, encoded.len
                ));
            }
            if trial == 1 && (work.percent == 0 || work.percent == 99) {
                let label = if packed { "vfpk" } else { "vfcl" };
                let _ = sample_allocation(
                    &saved.path,
                    &out.join(format!("{}.{label}.layout.txt", work.name)),
                );
            }
            let loaded_search = time_search(&saved.collection, &queries, work.search_queries)?;
            let expected = collection
                .search(&queries[..work.dimension], 10)
                .map_err(show)?;
            if !same_hits(&expected, &loaded_search.hits) {
                return Err(format!("{} load changed the first query", work.name));
            }
            drop(saved.collection);
            let _ = fs::remove_dir_all(&directory);
            let slot = if packed {
                &mut trial_packed
            } else {
                &mut trial_plain
            };
            *slot = Some(Times {
                encode_ns: encoded.ns,
                decode_ns: decoded.ns,
                save_ns: saved.save_ns,
                load_ns: saved.load_ns,
                search_p50: loaded_search.p50,
                search_p95: loaded_search.p95,
                search_sum: loaded_search.sum,
                bytes: saved.bytes,
            });
        }
        let plain = trial_plain.ok_or("missing version 1 trial")?;
        let packed = trial_packed.ok_or("missing packed trial")?;
        plain_len = plain.bytes;
        packed_len = packed.bytes;
        encodes_plain.push(plain.encode_ns);
        encodes_packed.push(packed.encode_ns);
        decodes_plain.push(plain.decode_ns);
        decodes_packed.push(packed.decode_ns);
        saves_plain.push(plain.save_ns);
        saves_packed.push(packed.save_ns);
        loads_plain.push(plain.load_ns);
        loads_packed.push(packed.load_ns);
        searches_plain.push(plain.search_p50);
        searches_packed.push(packed.search_p50);
        rows.push(csv_row(&RowInput {
            work,
            dataset: &dataset,
            parts: &parts,
            trial,
            vfcl_first,
            plain: &plain,
            packed: &packed,
            hash_ns,
            resident,
        })?);
    }
    let mut replacement = String::new();
    if work.name == "smoke-half" {
        let directory = out.join("runs").join("smoke-replace");
        let first = time_save_load(&collection, &directory, true, false)?;
        let second = time_save_load(&collection, &directory, true, true)?;
        replacement = format!(
            " Packed replacement save {} ns after a first save of {} ns, same length {}.",
            second.save_ns, first.save_ns, second.bytes
        );
        let _ = fs::remove_dir_all(&directory);
    }
    let reduction = percent_storage_reduction(plain_len, packed_len)?;
    let note = format!(
        "{name} logical {logical} unique {unique} dim {dimension} duplicate {percent}%: VFCL {plain_len} bytes, VFPK {packed_len} bytes, reduction {reduction:.4}%. Median encode VFCL {enc_plain} ns ({enc_plain_spread}) / VFPK {enc_packed} ns ({enc_packed_spread}). Median decode {dec_plain} / {dec_packed}. Median save {save_plain} ({save_plain_spread}) / {save_packed} ({save_packed_spread}). Median load {load_plain} / {load_packed}. Median search p50 {search_plain} / {search_packed} ns. Separate hash loop {hash_ns} ns. Resident sample {resident:?}. First save, destination absent.{replacement} {SYNC_POLICY}",
        name = work.name,
        logical = dataset.logical,
        unique = dataset.unique,
        dimension = dataset.dimension,
        percent = work.percent,
        enc_plain = median(&encodes_plain)?,
        enc_plain_spread = spread(&encodes_plain),
        enc_packed = median(&encodes_packed)?,
        enc_packed_spread = spread(&encodes_packed),
        dec_plain = median(&decodes_plain)?,
        dec_packed = median(&decodes_packed)?,
        save_plain = median(&saves_plain)?,
        save_plain_spread = spread(&saves_plain),
        save_packed = median(&saves_packed)?,
        save_packed_spread = spread(&saves_packed),
        load_plain = median(&loads_plain)?,
        load_packed = median(&loads_packed)?,
        search_plain = median(&searches_plain)?,
        search_packed = median(&searches_packed)?,
    );
    Ok(Measured { rows, note })
}

struct Times {
    encode_ns: u128,
    decode_ns: u128,
    save_ns: u128,
    load_ns: u128,
    search_p50: u128,
    search_p95: u128,
    search_sum: u128,
    bytes: u64,
}

struct Encoded {
    bytes: Vec<u8>,
    ns: u128,
    len: usize,
}

struct Decoded {
    collection: Collection,
    ns: u128,
}

struct Saved {
    collection: Collection,
    save_ns: u128,
    load_ns: u128,
    bytes: u64,
    path: PathBuf,
}

struct Searched {
    hits: Vec<vectorforge::Hit>,
    p50: u128,
    p95: u128,
    sum: u128,
}

fn check_collection(
    collection: &Collection,
    dataset: &Dataset,
    queries: &[f32],
    query_count: usize,
) -> Result<(), String> {
    if collection.len() != dataset.logical || collection.dimension() != dataset.dimension {
        return Err("collection shape does not match the dataset".to_string());
    }
    let plain = version1_bytes(collection)?;
    let packed = packed_bytes(collection)?;
    let from_plain = Collection::decode(&mut Cursor::new(plain.as_slice())).map_err(show)?;
    let from_packed =
        Collection::decode_packed(&mut Cursor::new(packed.as_slice())).map_err(show)?;
    if version1_bytes(&from_plain)? != plain || version1_bytes(&from_packed)? != plain {
        return Err("reconstructed logical bytes differ".to_string());
    }
    for index in 0..query_count {
        let start = index * dataset.dimension;
        let query = &queries[start..start + dataset.dimension];
        let original = collection.search(query, 10).map_err(show)?;
        let left = from_plain.search(query, 10).map_err(show)?;
        let right = from_packed.search(query, 10).map_err(show)?;
        if !same_hits(&original, &left) || !same_hits(&original, &right) {
            return Err("search hits differ across memory, version 1, and packed".to_string());
        }
    }
    Ok(())
}

fn warmup(collection: &Collection) -> Result<(), String> {
    let encoded = time_encode(collection, false)?;
    let _ = time_decode(&encoded.bytes, false)?;
    let encoded = time_encode(collection, true)?;
    let _ = time_decode(&encoded.bytes, true)?;
    Ok(())
}

fn time_encode(collection: &Collection, packed: bool) -> Result<Encoded, String> {
    let start = Instant::now();
    let bytes = if packed {
        packed_bytes(collection)?
    } else {
        version1_bytes(collection)?
    };
    let ns = start.elapsed().as_nanos();
    let len = bytes.len();
    std::hint::black_box(len);
    Ok(Encoded { bytes, ns, len })
}

fn time_decode(bytes: &[u8], packed: bool) -> Result<Decoded, String> {
    let start = Instant::now();
    let collection = if packed {
        Collection::decode_packed(&mut Cursor::new(bytes)).map_err(show)?
    } else {
        Collection::decode(&mut Cursor::new(bytes)).map_err(show)?
    };
    let ns = start.elapsed().as_nanos();
    std::hint::black_box(collection.len());
    Ok(Decoded { collection, ns })
}

fn time_save_load(
    collection: &Collection,
    directory: &Path,
    packed: bool,
    replacement: bool,
) -> Result<Saved, String> {
    fs::create_dir_all(directory).map_err(show)?;
    let path = directory.join(if packed {
        "collection.vfpk"
    } else {
        "collection.vf"
    });
    if replacement {
        if !path.exists() {
            return Err("replacement save had no existing destination".to_string());
        }
    } else if path.exists() {
        return Err("first save found an existing destination".to_string());
    }
    let start = Instant::now();
    if packed {
        collection.save_packed(&path).map_err(show)?;
    } else {
        collection.save(&path).map_err(show)?;
    }
    let save_ns = start.elapsed().as_nanos();
    let bytes = fs::metadata(&path).map_err(show)?.len();
    let start = Instant::now();
    let loaded = if packed {
        Collection::load_packed(&path).map_err(show)?
    } else {
        Collection::load(&path).map_err(show)?
    };
    let load_ns = start.elapsed().as_nanos();
    std::hint::black_box(loaded.len());
    Ok(Saved {
        collection: loaded,
        save_ns,
        load_ns,
        bytes,
        path,
    })
}

fn time_search(
    collection: &Collection,
    queries: &[f32],
    query_count: usize,
) -> Result<Searched, String> {
    let width = collection.dimension();
    let mut samples = Vec::with_capacity(query_count);
    let mut hits = Vec::new();
    for index in 0..query_count {
        let start_at = index * width;
        let query = &queries[start_at..start_at + width];
        let start = Instant::now();
        let found = collection.search(query, 10).map_err(show)?;
        samples.push(start.elapsed().as_nanos());
        if index == 0 {
            hits = found;
        } else {
            std::hint::black_box(found.len());
        }
    }
    Ok(Searched {
        hits,
        p50: percentile(&samples, 50)?,
        p95: percentile(&samples, 95)?,
        sum: samples.iter().sum(),
    })
}

fn time_content_ids(dataset: &Dataset) -> Result<u128, String> {
    let start = Instant::now();
    for ordinal in &dataset.ordinals {
        let row = usize::try_from(*ordinal).map_err(|_| "ordinal")?;
        let start_at = row * dataset.dimension;
        let id =
            ContentId::from_components(&dataset.payloads[start_at..start_at + dataset.dimension])
                .map_err(show)?;
        std::hint::black_box(id.as_bytes());
    }
    Ok(start.elapsed().as_nanos())
}

fn csv_header() -> String {
    "name,phase,trial,vfcl_first,logical,unique,duplicate_percent,dimension,metric,arrangement,vfcl_bytes,vfpk_bytes,expected_vfcl,expected_vfpk,bytes_added,percent_reduction,logical_payload,unique_payload,content_id_overhead,logical_id_overhead,ordinal_overhead,encode_vfcl_ns,encode_vfpk_ns,decode_vfcl_ns,decode_vfpk_ns,save_vfcl_ns,save_vfpk_ns,load_vfcl_ns,load_vfpk_ns,search_p50_vfcl_ns,search_p95_vfcl_ns,search_p50_vfpk_ns,search_p95_vfpk_ns,search_sum_vfcl_ns,search_sum_vfpk_ns,hash_logical_ns,resident_bytes,destination_existed,sync_policy".to_string()
}

struct RowInput<'a> {
    work: &'a Work,
    dataset: &'a Dataset,
    parts: &'a dedup::EncodedParts,
    trial: usize,
    vfcl_first: bool,
    plain: &'a Times,
    packed: &'a Times,
    hash_ns: u128,
    resident: Option<u64>,
}

fn csv_row(row: &RowInput<'_>) -> Result<String, String> {
    let work = row.work;
    let dataset = row.dataset;
    let parts = row.parts;
    let trial = row.trial;
    let vfcl_first = row.vfcl_first;
    let plain = row.plain;
    let packed = row.packed;
    let hash_ns = row.hash_ns;
    let resident = row.resident;
    let destination_existed = false;
    let added = bytes_added_by_packing(plain.bytes, packed.bytes);
    let reduction = percent_storage_reduction(plain.bytes, packed.bytes)?;
    let rate = duplicate_rate_label(dataset.logical, dataset.unique)?;
    Ok(format!(
        "{name},timed,{trial},{vfcl_first},{logical},{unique},{percent},{dimension},{metric},{arrangement},{vfcl},{vfpk},{expected_vfcl},{expected_vfpk},{added},{reduction:.6},{logical_payload},{unique_payload},{content_ids},{ids},{ordinals},{enc_v},{enc_p},{dec_v},{dec_p},{save_v},{save_p},{load_v},{load_p},{p50_v},{p95_v},{p50_p},{p95_p},{sum_v},{sum_p},{hash_ns},{resident},{destination_existed},{sync}",
        name = work.name,
        logical = dataset.logical,
        unique = dataset.unique,
        percent = rate,
        dimension = dataset.dimension,
        metric = metric_name(work.metric),
        arrangement = if work.grouped {
            "grouped"
        } else {
            "interleaved"
        },
        vfcl = plain.bytes,
        vfpk = packed.bytes,
        expected_vfcl = parts.vfcl_bytes,
        expected_vfpk = parts.vfpk_bytes,
        logical_payload = parts.logical_payload_bytes,
        unique_payload = parts.unique_payload_bytes,
        content_ids = parts.content_id_overhead,
        ids = parts.logical_id_overhead,
        ordinals = parts.ordinal_overhead,
        enc_v = plain.encode_ns,
        enc_p = packed.encode_ns,
        dec_v = plain.decode_ns,
        dec_p = packed.decode_ns,
        save_v = plain.save_ns,
        save_p = packed.save_ns,
        load_v = plain.load_ns,
        load_p = packed.load_ns,
        p50_v = plain.search_p50,
        p95_v = plain.search_p95,
        p50_p = packed.search_p50,
        p95_p = packed.search_p95,
        sum_v = plain.search_sum,
        sum_p = packed.search_sum,
        resident = resident.map(|value| value.to_string()).unwrap_or_default(),
        sync = "first-save-sync-all-rename",
    ))
}

fn duplicate_rate_label(logical: usize, unique: usize) -> Result<String, String> {
    let rate = dedup::duplicate_rate(
        u64::try_from(logical).map_err(|_| "logical")?,
        u64::try_from(unique).map_err(|_| "unique")?,
    )?;
    Ok(format!("{rate:.6}"))
}

fn metric_name(metric: Metric) -> &'static str {
    match metric {
        Metric::Dot => "dot",
        Metric::Cosine => "cosine",
        Metric::SquaredEuclidean => "squared_euclidean",
    }
}

fn median(samples: &[u128]) -> Result<u128, String> {
    percentile(samples, 50)
}

fn spread(samples: &[u128]) -> String {
    match (samples.iter().copied().min(), samples.iter().copied().max()) {
        (Some(low), Some(high)) => format!("{low}–{high}"),
        _ => "empty".to_string(),
    }
}

fn write_break_even(out: &Path) -> Result<(), String> {
    let mut lines = vec![
        "logical,dimension,max_unique_when_smaller,duplicate_rate,approximate_rate".to_string(),
    ];
    for logical in [10_000u64, 50_000] {
        for dimension in [3u64, 32, 128, 384, 768, 1536] {
            let found = storage_break_even(logical, dimension)?;
            let approx = dedup::approximate_break_even_rate(dimension)?;
            lines.push(format!(
                "{logical},{dimension},{},{},{approx:.6}",
                found
                    .max_unique_when_smaller
                    .map(|value| value.to_string())
                    .unwrap_or_default(),
                found
                    .duplicate_rate_at_that_unique
                    .map(|value| format!("{value:.6}"))
                    .unwrap_or_default(),
            ));
        }
    }
    fs::write(out.join("break-even.csv"), lines.join("\n") + "\n").map_err(show)?;
    println!("wrote {}", out.join("break-even.csv").display());
    Ok(())
}

fn sample_allocation(path: &Path, note: &Path) -> Result<(), String> {
    let output = Command::new("fsutil")
        .args(["file", "layout", &path.display().to_string()])
        .output()
        .map_err(show)?;
    let text = format!(
        "status {}\n{}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    fs::write(note, text).map_err(show)?;
    Ok(())
}

fn working_set_bytes() -> Result<u64, String> {
    let output = Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            &format!("(Get-Process -Id {}).WorkingSet64", std::process::id()),
        ])
        .output()
        .map_err(show)?;
    if !output.status.success() {
        return Err("working set sample failed".to_string());
    }
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse::<u64>()
        .map_err(|_| "working set sample was not an integer".to_string())
}

fn free_memory_mb() -> Result<u64, String> {
    let output = Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory",
        ])
        .output()
        .map_err(show)?;
    if !output.status.success() {
        return Err("free memory query failed".to_string());
    }
    let kilobytes: u64 = String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .map_err(|_| "free memory was not an integer")?;
    Ok(kilobytes / 1024)
}

fn environment_note(out: &Path) -> Result<String, String> {
    let head = command_text("git", &["rev-parse", "HEAD"]);
    let status = command_text("git", &["status", "--short"]);
    let rustc = command_text("rustc", &["-V"]);
    let cargo = command_text("cargo", &["-V"]);
    Ok(format!(
        "# Deduplication benchmark environment\n\nHEAD `{head}`.\n\nWorking tree:\n\n```\n{status}\n```\n\nrustc {rustc}\n\ncargo {cargo}\n\nOutput directory `{path}`.\n\nRelease profile, default flags. Four cargo jobs were requested by the caller when compiling. Encoding starts from an empty `Vec`. Save includes another encode, flush, `sync_all`, and rename. {SYNC_POLICY}. File length is `metadata.len`. Allocated extents, when `fsutil file layout` succeeds, are recorded beside the CSV and are not the same number as file length. The working-set sample is one `WorkingSet64` reading while some buffers are alive. It is not peak memory. Dataset generation is outside the timers. Warmup encode and decode are discarded. Timed trials alternate which format runs first. The file cache is warm after save. This is not a cold-cache measurement.\n",
        path = out.display()
    ))
}

fn command_text(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn set_stage(slot: &mut Option<Stage>, stage: Stage) -> Result<(), String> {
    if slot.is_some() {
        return Err("pass only one stage".to_string());
    }
    *slot = Some(stage);
    Ok(())
}

fn show(error: impl std::fmt::Debug) -> String {
    format!("{error:?}")
}
