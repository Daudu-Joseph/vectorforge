//! Version-2 batch timing for one revision.
//!
//! `hash_insert` is `put_batch` only. `publish_total` includes that call, the
//! manifest, and `publish_version`. Changed-only passes the new rows. Full
//! input passes every row. The probe does not discover which rows changed.
//! This file uses only APIs that exist at revision `d5fe31b`.

#[path = "../benchmarks/rng.rs"]
#[allow(dead_code)]
mod rng;
#[path = "../benchmarks/versioned.rs"]
#[allow(dead_code)]
mod versioned;

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use vectorforge::{Collection, LogicalRecord, Manifest, Metric, VersionStore};
use versioned::{Cursor, Workload};

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut out = None;
    let mut label = None;
    let mut records = 2_000usize;
    let mut dimension = 128usize;
    let mut trials = 3usize;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => {
                out = Some(PathBuf::from(
                    args.next().ok_or("`--out` needs a directory")?,
                ))
            }
            "--label" => label = Some(args.next().ok_or("`--label` needs a name")?),
            "--records" => {
                records = args
                    .next()
                    .ok_or("`--records` needs a number")?
                    .parse()
                    .map_err(|_| "`--records` must be a positive integer")?;
            }
            "--dimension" => {
                dimension = args
                    .next()
                    .ok_or("`--dimension` needs a number")?
                    .parse()
                    .map_err(|_| "`--dimension` must be a positive integer")?;
            }
            "--trials" => {
                trials = args
                    .next()
                    .ok_or("`--trials` needs a number")?
                    .parse()
                    .map_err(|_| "`--trials` must be a positive integer")?;
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let out = out.ok_or("pass `--out`")?;
    let label = label.ok_or("pass `--label`")?;
    if records == 0 || dimension == 0 || trials == 0 {
        return Err("records, dimension, and trials must be greater than zero".to_string());
    }
    fs::create_dir_all(&out).map_err(|error| format!("{error:?}"))?;
    let path = out.join("batch.csv");
    if !path.exists() {
        let mut file = fs::File::create(&path).map_err(|error| format!("{error:?}"))?;
        writeln!(
            file,
            "label,mode,trial,version,hash_insert_ns,publish_total_ns,new_objects,total_objects"
        )
        .map_err(|error| format!("{error:?}"))?;
        file.sync_data().map_err(|error| format!("{error:?}"))?;
    }
    for mode in ["known-changes", "full-input"] {
        for trial in 0..trials {
            one_trial(&path, &label, mode, trial, records, dimension)?;
            eprintln!("batch {label} {mode} trial {trial} done");
        }
    }
    Ok(())
}

fn one_trial(
    csv: &std::path::Path,
    label: &str,
    mode: &str,
    trial: usize,
    records: usize,
    dimension: usize,
) -> Result<(), String> {
    let full = mode == "full-input";
    let workload = Workload {
        records,
        dimension,
        versions: 3,
        replacements: 100,
        seed: rng::SEED,
    };
    workload.check()?;
    let dir = csv.with_file_name(format!("batch-{label}-{mode}-{trial}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|error| format!("{error:?}"))?;
    let mut cursor = Cursor::open(workload)?;
    let mut store = VersionStore::open(&dir, dimension).map_err(|error| format!("{error:?}"))?;
    for _ in 0..3 {
        let advance = cursor.advance()?;
        let refs: Vec<&[f32]> = if full || advance.version == 1 {
            cursor.payloads().chunks(dimension).collect()
        } else {
            advance
                .replaced
                .iter()
                .map(|index| &cursor.payloads()[index * dimension..(index + 1) * dimension])
                .collect()
        };
        let started = Instant::now();
        let put = store
            .objects_mut()
            .put_batch(&refs)
            .map_err(|error| format!("{error:?}"))?;
        let hash_insert_ns = started.elapsed().as_nanos();
        let manifest = if full {
            let mut collection =
                Collection::new(dimension, Metric::Dot).map_err(|error| format!("{error:?}"))?;
            for (index, row) in cursor.payloads().chunks(dimension).enumerate() {
                collection
                    .insert((index as u64) + 1, row)
                    .map_err(|error| format!("{error:?}"))?;
            }
            Manifest::from_collection(&collection).map_err(|error| format!("{error:?}"))?
        } else {
            let records = cursor
                .content_ids()
                .iter()
                .enumerate()
                .map(|(index, id)| LogicalRecord {
                    id: (index as u64) + 1,
                    content_id: *id,
                })
                .collect();
            Manifest::try_from_records(dimension, Metric::Dot, records)
                .map_err(|error| format!("{error:?}"))?
        };
        store
            .publish_version(&format!("v{}", advance.version), &manifest)
            .map_err(|error| format!("{error:?}"))?;
        let publish_total_ns = started.elapsed().as_nanos();
        let expected = records + advance.version.saturating_sub(1) * 100;
        if store.objects().object_count() != expected {
            return Err(format!(
                "object count {} wanted {expected}",
                store.objects().object_count()
            ));
        }
        append(
            csv,
            &format!(
                "{label},{mode},{trial},{},{hash_insert_ns},{publish_total_ns},{},{expected}",
                advance.version, put.new_objects,
            ),
        )?;
    }
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

fn append(path: &std::path::Path, line: &str) -> Result<(), String> {
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(path)
        .map_err(|error| format!("{error:?}"))?;
    writeln!(file, "{line}").map_err(|error| format!("{error:?}"))?;
    file.sync_data().map_err(|error| format!("{error:?}"))?;
    Ok(())
}
