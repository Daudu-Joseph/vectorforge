//! Lookup and historical-search timings.
//!
//! Whole-segment `get` calls are capped. `get_direct` checks one object and
//! is not the same integrity check. Logical byte columns are the specified
//! read sizes, not disk traffic. The release binary cannot see the test-only
//! read counters.

#[path = "../benchmarks/historical.rs"]
#[allow(dead_code)]
mod historical;
#[path = "../benchmarks/rng.rs"]
#[allow(dead_code)]
mod rng;
#[path = "../benchmarks/versioned.rs"]
#[allow(dead_code)]
mod versioned;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use historical::{
    direct_lookup_bytes, direct_lookup_samples, full_get_samples, full_segment_bytes,
    lookup_shapes, sample_indexes,
};
use rng::{SplitMix64, percentile};
use vectorforge::{Collection, ContentId, Metric, ObjectStore, VersionStore};
use versioned::{Cursor, Workload, primary_workload};

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

struct Args {
    out: PathBuf,
    smoke: bool,
    lookup: bool,
    search: bool,
    trials: usize,
}

fn run() -> Result<(), String> {
    let args = parse(std::env::args().skip(1))?;
    fs::create_dir_all(&args.out).map_err(|error| format!("{error:?}"))?;
    if args.lookup {
        lookup(&args)?;
    }
    if args.search {
        search(&args)?;
    }
    if !args.lookup && !args.search {
        return Err("pass --lookup and/or --search".to_string());
    }
    Ok(())
}

fn parse(mut values: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut out = None;
    let mut smoke = false;
    let mut lookup = false;
    let mut search = false;
    let mut trials = 3usize;
    while let Some(arg) = values.next() {
        match arg.as_str() {
            "--out" => {
                out = Some(PathBuf::from(
                    values.next().ok_or("`--out` needs a directory")?,
                ))
            }
            "--smoke" => smoke = true,
            "--lookup" => lookup = true,
            "--search" => search = true,
            "--trials" => {
                trials = values
                    .next()
                    .ok_or("`--trials` needs a number")?
                    .parse()
                    .map_err(|_| "`--trials` must be a positive integer")?;
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if trials == 0 {
        return Err("`--trials` must be a positive integer".to_string());
    }
    Ok(Args {
        out: out.ok_or("pass `--out`")?,
        smoke,
        lookup,
        search,
        trials: if smoke { 1 } else { trials },
    })
}

fn lookup(args: &Args) -> Result<(), String> {
    let path = args.out.join("lookup.csv");
    prepare(
        &path,
        "shape,trial,objects,dimension,op,samples,median_ns,p95_ns,logical_bytes_each,bits_match",
    )?;
    for (objects, dimension) in lookup_shapes(args.smoke) {
        for trial in 0..args.trials {
            one_lookup(&path, objects, dimension, trial)?;
            eprintln!("lookup N={objects} D={dimension} trial {trial} done");
        }
    }
    Ok(())
}

fn one_lookup(csv: &Path, objects: usize, dimension: usize, trial: usize) -> Result<(), String> {
    let dir = csv.with_file_name(format!("lookup-{objects}-{dimension}-{trial}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|error| format!("{error:?}"))?;
    let mut store = ObjectStore::open(&dir, dimension).map_err(|error| format!("{error:?}"))?;
    let mut rng = SplitMix64::new(
        rng::SEED
            .wrapping_add(objects as u64)
            .wrapping_add(dimension as u64),
    );
    let mut payloads = vec![0.0f32; objects * dimension];
    for value in &mut payloads {
        *value = rng.next_unit();
    }
    if payloads.iter().take(dimension).all(|value| *value == 0.0) {
        payloads[0] = 1.0;
    }
    let refs: Vec<&[f32]> = payloads.chunks(dimension).collect();
    let put = store
        .put_batch(&refs)
        .map_err(|error| format!("{error:?}"))?;
    if put.new_objects as usize != objects {
        return Err(format!(
            "stored {} objects, wanted {objects}",
            put.new_objects
        ));
    }
    let ids: Vec<ContentId> = refs
        .iter()
        .map(|row| ContentId::from_components(row).map_err(|error| format!("{error:?}")))
        .collect::<Result<_, _>>()?;
    let direct_n = if objects < direct_lookup_samples() {
        objects
    } else {
        direct_lookup_samples()
    };
    let full_n = full_get_samples(objects).min(objects);
    let sequential: Vec<usize> = (0..direct_n).collect();
    let random = sample_indexes(rng::SEED ^ 0xA5A5, objects, direct_n);
    let full_indexes: Vec<usize> = (0..full_n).collect();
    let _ = store
        .get_direct(&ids[0])
        .map_err(|error| format!("{error:?}"))?;
    let _ = store.get(&ids[0]).map_err(|error| format!("{error:?}"))?;
    let direct_seq = time_direct(&store, &ids, &sequential)?;
    let direct_rand = time_direct(&store, &ids, &random)?;
    let full = time_get(&store, &ids, &full_indexes)?;
    for index in full_indexes.iter().take(4) {
        let direct = store
            .get_direct(&ids[*index])
            .map_err(|error| format!("{error:?}"))?;
        let wide = store
            .get(&ids[*index])
            .map_err(|error| format!("{error:?}"))?;
        let start = *index * dimension;
        if direct != wide || direct.as_slice() != &payloads[start..start + dimension] {
            return Err(format!("bit mismatch at {index}"));
        }
    }
    let each_direct = direct_lookup_bytes(dimension as u64).ok_or("direct size overflow")?;
    let each_full =
        full_segment_bytes(objects as u64, dimension as u64).ok_or("segment size overflow")?;
    write_lookup(
        csv,
        objects,
        dimension,
        trial,
        "direct-sequential",
        &direct_seq,
        each_direct,
    )?;
    write_lookup(
        csv,
        objects,
        dimension,
        trial,
        "direct-random",
        &direct_rand,
        each_direct,
    )?;
    write_lookup(csv, objects, dimension, trial, "full-get", &full, each_full)?;
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

fn time_direct(
    store: &ObjectStore,
    ids: &[ContentId],
    indexes: &[usize],
) -> Result<Vec<u128>, String> {
    let mut samples = Vec::with_capacity(indexes.len());
    for index in indexes {
        let started = Instant::now();
        let _ = store
            .get_direct(&ids[*index])
            .map_err(|error| format!("{error:?}"))?;
        samples.push(started.elapsed().as_nanos());
    }
    Ok(samples)
}

fn time_get(
    store: &ObjectStore,
    ids: &[ContentId],
    indexes: &[usize],
) -> Result<Vec<u128>, String> {
    let mut samples = Vec::with_capacity(indexes.len());
    for index in indexes {
        let started = Instant::now();
        let _ = store
            .get(&ids[*index])
            .map_err(|error| format!("{error:?}"))?;
        samples.push(started.elapsed().as_nanos());
    }
    Ok(samples)
}

fn write_lookup(
    csv: &Path,
    objects: usize,
    dimension: usize,
    trial: usize,
    op: &str,
    samples: &[u128],
    logical_each: u64,
) -> Result<(), String> {
    append(
        csv,
        &format!(
            "{objects}x{dimension},{trial},{objects},{dimension},{op},{},{},{},{logical_each},yes",
            samples.len(),
            percentile(samples, 50)?,
            percentile(samples, 95)?,
        ),
    )
}

fn search(args: &Args) -> Result<(), String> {
    let path = args.out.join("search.csv");
    prepare(
        &path,
        "trial,version,op,samples,median_ns,p95_ns,prepare_ns,hits_match,working_set_bytes",
    )?;
    let (workload, one_shot, prepared_n, reload_n) = if args.smoke {
        (
            Workload {
                records: 16,
                dimension: 4,
                versions: 3,
                replacements: 2,
                seed: rng::SEED,
            },
            2usize,
            4usize,
            2usize,
        )
    } else {
        (primary_workload(), 10, 100, 5)
    };
    let versions: &[usize] = if args.smoke { &[1, 3] } else { &[1, 5, 10] };
    for trial in 0..args.trials {
        one_search(
            &path, workload, trial, versions, one_shot, prepared_n, reload_n,
        )?;
        eprintln!("search trial {trial} done");
    }
    Ok(())
}

fn one_search(
    csv: &Path,
    workload: Workload,
    trial: usize,
    versions: &[usize],
    one_shot: usize,
    prepared_n: usize,
    reload_n: usize,
) -> Result<(), String> {
    let dir = csv.with_file_name(format!("search-{trial}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|error| format!("{error:?}"))?;
    let mut cursor = Cursor::open(workload)?;
    let mut store = VersionStore::open(dir.join("shared"), workload.dimension)
        .map_err(|error| format!("{error:?}"))?;
    let query = query_for(workload.dimension);
    for _ in 0..workload.versions {
        let advance = cursor.advance()?;
        let refs: Vec<&[f32]> = if advance.version == 1 {
            cursor.payloads().chunks(workload.dimension).collect()
        } else {
            advance
                .replaced
                .iter()
                .map(|index| {
                    &cursor.payloads()[index * workload.dimension..(index + 1) * workload.dimension]
                })
                .collect()
        };
        store
            .objects_mut()
            .put_batch(&refs)
            .map_err(|error| format!("{error:?}"))?;
        let records = cursor
            .content_ids()
            .iter()
            .enumerate()
            .map(|(index, id)| vectorforge::LogicalRecord {
                id: (index as u64) + 1,
                content_id: *id,
            })
            .collect();
        let manifest =
            vectorforge::Manifest::try_from_records(workload.dimension, Metric::Dot, records)
                .map_err(|error| format!("{error:?}"))?;
        let name = format!("v{}", advance.version);
        store
            .publish_version(&name, &manifest)
            .map_err(|error| format!("{error:?}"))?;
        if versions.contains(&advance.version) {
            let mut collection = Collection::new(workload.dimension, Metric::Dot)
                .map_err(|error| format!("{error:?}"))?;
            for (index, row) in cursor.payloads().chunks(workload.dimension).enumerate() {
                collection
                    .insert((index as u64) + 1, row)
                    .map_err(|error| format!("{error:?}"))?;
            }
            collection
                .save(dir.join(format!("{name}.vfcl")))
                .map_err(|error| format!("{error:?}"))?;
        }
    }
    for version in versions {
        let name = format!("v{version}");
        let _ = store
            .search_version(&name, &query, 10)
            .map_err(|error| format!("{error:?}"))?;
        let mut one_shot_samples = Vec::new();
        let mut first_hits = None;
        for sample in 0..one_shot {
            let started = Instant::now();
            let hits = store
                .search_version(&name, &query, 10)
                .map_err(|error| format!("{error:?}"))?;
            one_shot_samples.push(started.elapsed().as_nanos());
            if sample == 0 {
                first_hits = Some(hits);
            }
        }
        let prepared_at = Instant::now();
        let prepared = store
            .prepare_version(&name)
            .map_err(|error| format!("{error:?}"))?;
        let prepare_ns = prepared_at.elapsed().as_nanos();
        let mut prepared_samples = Vec::new();
        let mut prepared_hits = None;
        for sample in 0..prepared_n {
            let started = Instant::now();
            let hits = prepared
                .search(&query, 10)
                .map_err(|error| format!("{error:?}"))?;
            prepared_samples.push(started.elapsed().as_nanos());
            if sample == 0 {
                prepared_hits = Some(hits);
            }
        }
        let loaded = Collection::load(dir.join(format!("{name}.vfcl")))
            .map_err(|error| format!("{error:?}"))?;
        let loaded_hits = loaded
            .search(&query, 10)
            .map_err(|error| format!("{error:?}"))?;
        let agree = first_hits.as_ref() == Some(&loaded_hits)
            && prepared_hits.as_ref() == Some(&loaded_hits);
        if !agree {
            return Err(format!("hits diverged for {name}"));
        }
        let mut kept_samples = Vec::new();
        for _ in 0..prepared_n {
            let started = Instant::now();
            let hits = loaded
                .search(&query, 10)
                .map_err(|error| format!("{error:?}"))?;
            if hits != loaded_hits {
                return Err("reused snapshot search changed hits".to_string());
            }
            kept_samples.push(started.elapsed().as_nanos());
        }
        let mut reload_samples = Vec::new();
        for _ in 0..reload_n {
            let started = Instant::now();
            let again = Collection::load(dir.join(format!("{name}.vfcl")))
                .map_err(|error| format!("{error:?}"))?;
            let hits = again
                .search(&query, 10)
                .map_err(|error| format!("{error:?}"))?;
            if hits != loaded_hits {
                return Err("reloaded snapshot hits changed".to_string());
            }
            reload_samples.push(started.elapsed().as_nanos());
        }
        let memory = working_set();
        write_search(
            csv,
            trial,
            version,
            "one-shot",
            &one_shot_samples,
            0,
            memory,
        )?;
        write_search(
            csv,
            trial,
            version,
            "prepared-query",
            &prepared_samples,
            prepare_ns,
            memory,
        )?;
        write_search(csv, trial, version, "vfcl-kept", &kept_samples, 0, memory)?;
        write_search(
            csv,
            trial,
            version,
            "vfcl-reload",
            &reload_samples,
            0,
            memory,
        )?;
        drop(prepared);
        drop(loaded);
    }
    if versions.len() >= 2 {
        let before = working_set();
        let first = store
            .prepare_version(&format!("v{}", versions[0]))
            .map_err(|error| format!("{error:?}"))?;
        let second = store
            .prepare_version(&format!("v{}", versions[1]))
            .map_err(|error| format!("{error:?}"))?;
        let both = working_set();
        let mut alternate = Vec::new();
        for step in 0..prepared_n.min(20) {
            let collection = if step % 2 == 0 { &first } else { &second };
            let started = Instant::now();
            let _ = collection
                .search(&query, 10)
                .map_err(|error| format!("{error:?}"))?;
            alternate.push(started.elapsed().as_nanos());
        }
        write_search(
            csv,
            trial,
            &versions[0],
            "alternate-two",
            &alternate,
            0,
            both,
        )?;
        drop(second);
        let one_left = working_set();
        append(
            csv,
            &format!(
                "{trial},{},memory-two-prepared,0,0,0,0,yes,{both}",
                versions[0]
            ),
        )?;
        append(
            csv,
            &format!(
                "{trial},{},memory-before-second,0,0,0,0,yes,{before}",
                versions[0]
            ),
        )?;
        append(
            csv,
            &format!(
                "{trial},{},memory-one-left,0,0,0,0,yes,{one_left}",
                versions[0]
            ),
        )?;
        drop(first);
    }
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

fn query_for(dimension: usize) -> Vec<f32> {
    let mut rng = SplitMix64::new(rng::SEED ^ 0x51);
    let mut query = Vec::with_capacity(dimension);
    for _ in 0..dimension {
        query.push(rng.next_unit());
    }
    if query.iter().all(|value| *value == 0.0) {
        query[0] = 1.0;
    }
    query
}

fn write_search(
    csv: &Path,
    trial: usize,
    version: &usize,
    op: &str,
    samples: &[u128],
    prepare_ns: u128,
    memory: u64,
) -> Result<(), String> {
    append(
        csv,
        &format!(
            "{trial},{version},{op},{},{},{},{prepare_ns},yes,{memory}",
            samples.len(),
            percentile(samples, 50)?,
            percentile(samples, 95)?,
        ),
    )
}

fn working_set() -> u64 {
    let id = std::process::id();
    let script = format!("(Get-Process -Id {id}).WorkingSet64");
    let output = Command::new("powershell")
        .args(["-NoProfile", "-Command", &script])
        .output();
    let Ok(output) = output else {
        return 0;
    };
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .unwrap_or(0)
}

fn prepare(path: &Path, header: &str) -> Result<(), String> {
    if path.exists() {
        return Ok(());
    }
    let mut file = fs::File::create(path).map_err(|error| format!("{error:?}"))?;
    writeln!(file, "{header}").map_err(|error| format!("{error:?}"))?;
    file.sync_data().map_err(|error| format!("{error:?}"))?;
    Ok(())
}

fn append(path: &Path, line: &str) -> Result<(), String> {
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(path)
        .map_err(|error| format!("{error:?}"))?;
    writeln!(file, "{line}").map_err(|error| format!("{error:?}"))?;
    file.sync_data().map_err(|error| format!("{error:?}"))?;
    Ok(())
}
