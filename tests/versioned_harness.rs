#[path = "../benchmarks/rng.rs"]
#[allow(dead_code)]
mod rng;
#[path = "../benchmarks/versioned.rs"]
mod versioned;

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use vectorforge::{Collection, ContentId, LogicalRecord, Manifest, Metric, VersionStore};
use versioned::{
    Cursor, STORAGE_HEADER, TIMING_HEADER, Workload, expected_objects, finished_data_rows,
    manifest_encoded_len, percent_reduction, primary_workload, replacement_indexes,
    segment_encoded_len, shared_encoded_len, vfcl_encoded_len, vfpk_encoded_len,
};

#[test]
fn the_primary_formulas_match_the_reference_totals() {
    let records = 50_000u64;
    let dimension = 768u64;
    let one_vfcl = vfcl_encoded_len(records, dimension).expect("vfcl");
    let one_vfpk = vfpk_encoded_len(records, records, dimension).expect("vfpk");
    assert_eq!(one_vfcl.checked_mul(10), Some(1_540_000_200));
    assert_eq!(one_vfpk.checked_mul(10), Some(1_558_000_280));
    assert_eq!(
        shared_encoded_len(records, 10, 2_500, dimension).expect("shared"),
        245_041_136
    );
    assert_eq!(
        expected_objects(records, 10, 2_500).expect("objects"),
        72_500
    );
    let reduction = percent_reduction(1_540_000_200, 245_041_136).expect("reduction");
    assert!((reduction - 84.08824).abs() < 0.001);
    let version_one = 16
        + segment_encoded_len(records, dimension).expect("segment")
        + manifest_encoded_len(records).expect("manifest");
    assert!(version_one > one_vfcl);
}

#[test]
fn generation_is_deterministic_and_counts_are_exact() {
    let workload = Workload {
        records: 12,
        dimension: 8,
        versions: 4,
        replacements: 3,
        seed: rng::SEED,
    };
    let first = collect(&workload);
    let second = collect(&workload);
    assert_eq!(first, second);
    assert_eq!(first[0].1.len(), 0);
    for version in first.iter().skip(1) {
        assert_eq!(version.1.len(), 3);
        let mut unique = version.1.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 3);
    }
    assert_eq!(first.last().expect("last").3, 12 + 3 * 3);
    for window in first.windows(2) {
        let dimension = workload.dimension;
        let previous = &window[0].0;
        let current = &window[1].0;
        let replaced = &window[1].1;
        for index in 0..workload.records {
            let start = index * dimension;
            let end = start + dimension;
            let same = previous[start..end] == current[start..end];
            assert_eq!(same, !replaced.contains(&index));
        }
        assert_eq!(distinct_rows(current, dimension), workload.records);
    }
}

#[test]
fn zero_change_and_full_replacement_have_exact_object_counts() {
    let zero = Workload {
        records: 5,
        dimension: 4,
        versions: 3,
        replacements: 0,
        seed: rng::SEED,
    };
    let full = Workload {
        records: 4,
        dimension: 4,
        versions: 3,
        replacements: 4,
        seed: rng::SEED,
    };
    assert_eq!(collect(&zero).last().expect("zero").3, 5);
    assert_eq!(collect(&full).last().expect("full").3, 12);
    assert!(collect(&zero)[1].1.is_empty());
    assert_eq!(collect(&full)[2].1.len(), 4);
}

#[test]
fn invalid_workloads_are_rejected() {
    for workload in [
        Workload {
            records: 0,
            dimension: 4,
            versions: 1,
            replacements: 0,
            seed: 1,
        },
        Workload {
            records: 4,
            dimension: 0,
            versions: 1,
            replacements: 0,
            seed: 1,
        },
        Workload {
            records: 4,
            dimension: 4,
            versions: 0,
            replacements: 0,
            seed: 1,
        },
        Workload {
            records: 4,
            dimension: 4,
            versions: 2,
            replacements: 5,
            seed: 1,
        },
    ] {
        assert!(workload.check().is_err());
    }
    assert!(replacement_indexes(1, 1, 4, 1).is_err());
}

#[test]
fn a_partial_csv_tail_is_not_a_finished_row() {
    let header = "stage,trial";
    let text = "stage,trial\nprimary,1\nprim";
    let report = finished_data_rows(text, header).expect("rows");
    assert_eq!(report.complete_rows, 1);
    assert!(report.partial_tail);
    let closed = finished_data_rows("stage,trial\nprimary,1\n", header).expect("closed");
    assert_eq!(closed.complete_rows, 1);
    assert!(!closed.partial_tail);
    assert!(finished_data_rows("other,header\n", header).is_err());
    let storage =
        finished_data_rows(&format!("{STORAGE_HEADER}\n"), STORAGE_HEADER).expect("storage");
    let timing = finished_data_rows(&format!("{TIMING_HEADER}\n"), TIMING_HEADER).expect("timing");
    assert_eq!(storage.complete_rows, 0);
    assert_eq!(timing.complete_rows, 0);
}

#[test]
fn stored_versions_match_the_formula_and_each_other() {
    let workload = Workload {
        records: 4,
        dimension: 4,
        versions: 2,
        replacements: 1,
        seed: rng::SEED,
    };
    let dir = scratch("formula");
    let written = write_three(&workload, &dir).expect("write");
    assert_eq!(
        written.shared_bytes,
        shared_encoded_len(4, 2, 1, 4).expect("shared")
    );
    assert_eq!(written.vfcl_bytes, vfcl_encoded_len(4, 4).expect("one") * 2);
    assert_eq!(
        written.vfpk_bytes,
        vfpk_encoded_len(4, 4, 4).expect("packed") * 2
    );
    assert_eq!(written.objects, 5);
    assert_eq!(written.segments, 2);
    for version in 1..=2 {
        let vfcl = Collection::load(dir.join(format!("vfcl/v{version}.vfcl"))).expect("vfcl");
        let vfpk =
            Collection::load_packed(dir.join(format!("vfpk/v{version}.vfpk"))).expect("vfpk");
        let store = VersionStore::open(dir.join("shared"), 4).expect("reopen");
        let resolved = store
            .get_manifest(&format!("v{version}"))
            .expect("manifest")
            .resolve(store.objects())
            .expect("resolve");
        assert_eq!(vfcl.dimension(), 4);
        assert_eq!(vfcl.metric(), Metric::Dot);
        assert_same(&vfcl, &vfpk);
        assert_same(&vfcl, &resolved);
        let query = vfcl.rows().next().expect("row").1.to_vec();
        let left = vfcl.search(&query, 2).expect("search");
        let middle = vfpk.search(&query, 2).expect("search");
        let right = resolved.search(&query, 2).expect("search");
        assert_eq!(left, middle);
        assert_eq!(left, right);
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn an_older_payload_is_reused_instead_of_stored_again() {
    let dir = scratch("reappear");
    let mut store = VersionStore::open(&dir, 2).expect("open");
    let first = ContentId::from_components(&[1.0, 0.0]).expect("id");
    let second = ContentId::from_components(&[0.0, 1.0]).expect("id");
    let batch = store
        .objects_mut()
        .put_batch(&[&[1.0, 0.0], &[0.0, 1.0]])
        .expect("put");
    assert_eq!(batch.new_objects, 2);
    publish(&store, "v1", vec![(1, first), (2, second)]);
    let again = store.objects_mut().put_batch(&[&[1.0, 0.0]]).expect("put");
    assert!(!again.created_segment);
    assert_eq!(again.new_objects, 0);
    assert_eq!(store.objects().object_count(), 2);
    publish(&store, "v2", vec![(1, second), (2, first)]);
    let resolved = store
        .get_manifest("v2")
        .expect("v2")
        .resolve(store.objects())
        .expect("resolve");
    let rows: Vec<_> = resolved
        .rows()
        .map(|(id, row)| (id, row.to_vec()))
        .collect();
    assert_eq!(rows, vec![(1, vec![0.0, 1.0]), (2, vec![1.0, 0.0])]);
    assert_eq!(
        resolved.search(&[1.0, 0.0], 1).expect("search"),
        vec![vectorforge::Hit { id: 2, score: 1.0 }]
    );
    assert_eq!(
        store
            .get_manifest("v1")
            .expect("v1")
            .resolve(store.objects())
            .expect("v1 resolve")
            .search(&[1.0, 0.0], 1)
            .expect("v1 search"),
        vec![vectorforge::Hit { id: 1, score: 1.0 }]
    );
    let mut segments = 0usize;
    for entry in fs::read_dir(&dir).expect("dir") {
        let name = entry.expect("entry").file_name();
        let name = name.to_string_lossy();
        if name.ends_with(".vfsg") {
            segments += 1;
        }
    }
    assert_eq!(segments, 1);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn the_primary_workload_names_the_agreed_shape() {
    let workload = primary_workload();
    assert_eq!(
        (
            workload.records,
            workload.dimension,
            workload.versions,
            workload.replacements
        ),
        (50_000, 768, 10, 2_500)
    );
    assert_eq!(workload.seed, rng::SEED);
}

fn collect(workload: &Workload) -> Vec<(Vec<f32>, Vec<usize>, u64, usize)> {
    let mut cursor = Cursor::open(*workload).expect("open");
    let mut versions = Vec::new();
    for _ in 0..workload.versions {
        let advance = cursor.advance().expect("advance");
        versions.push((
            cursor.payloads().to_vec(),
            advance.replaced,
            advance.repairs,
            advance.objects,
        ));
    }
    let _ = cursor.repairs();
    versions
}

fn distinct_rows(payloads: &[f32], dimension: usize) -> usize {
    let mut seen = HashSet::new();
    for row in payloads.chunks(dimension) {
        let bits: Vec<u32> = row.iter().map(|value| value.to_bits()).collect();
        seen.insert(bits);
    }
    seen.len()
}

struct Written {
    shared_bytes: u64,
    vfcl_bytes: u64,
    vfpk_bytes: u64,
    objects: usize,
    segments: usize,
}

fn write_three(workload: &Workload, dir: &std::path::Path) -> Result<Written, String> {
    fs::create_dir_all(dir.join("vfcl")).map_err(|error| error.to_string())?;
    fs::create_dir_all(dir.join("vfpk")).map_err(|error| error.to_string())?;
    let mut cursor = Cursor::open(*workload)?;
    let mut store = VersionStore::open(dir.join("shared"), workload.dimension)
        .map_err(|error| error.to_string())?;
    for _ in 0..workload.versions {
        let advance = cursor.advance()?;
        let collection = collection_from(cursor.payloads(), workload.dimension)?;
        let version = advance.version;
        collection
            .save(dir.join(format!("vfcl/v{version}.vfcl")))
            .map_err(|error| error.to_string())?;
        collection
            .save_packed(dir.join(format!("vfpk/v{version}.vfpk")))
            .map_err(|error| error.to_string())?;
        let refs = batch_refs(cursor.payloads(), workload.dimension, &advance.replaced);
        store
            .objects_mut()
            .put_batch(&refs)
            .map_err(|error| error.to_string())?;
        let records = cursor
            .content_ids()
            .iter()
            .enumerate()
            .map(|(index, id)| LogicalRecord {
                id: (index as u64) + 1,
                content_id: *id,
            })
            .collect();
        let manifest = Manifest::try_from_records(workload.dimension, Metric::Dot, records)
            .map_err(|error| error.to_string())?;
        store
            .publish_version(&format!("v{version}"), &manifest)
            .map_err(|error| error.to_string())?;
    }
    let objects = store.objects().object_count();
    drop(store);
    let shared_bytes = directory_bytes(&dir.join("shared"))?;
    let vfcl_bytes = directory_bytes(&dir.join("vfcl"))?;
    let vfpk_bytes = directory_bytes(&dir.join("vfpk"))?;
    let mut segments = 0usize;
    for entry in fs::read_dir(dir.join("shared")).map_err(|error| error.to_string())? {
        let name = entry.map_err(|error| error.to_string())?.file_name();
        if name.to_string_lossy().ends_with(".vfsg") {
            segments += 1;
        }
    }
    Ok(Written {
        shared_bytes,
        vfcl_bytes,
        vfpk_bytes,
        objects,
        segments,
    })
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

fn batch_refs<'a>(payloads: &'a [f32], dimension: usize, replaced: &[usize]) -> Vec<&'a [f32]> {
    if replaced.is_empty() {
        return payloads.chunks(dimension).collect();
    }
    replaced
        .iter()
        .map(|index| {
            let start = index * dimension;
            &payloads[start..start + dimension]
        })
        .collect()
}

fn publish(store: &VersionStore, name: &str, rows: Vec<(u64, ContentId)>) {
    let records = rows
        .into_iter()
        .map(|(id, content_id)| LogicalRecord { id, content_id })
        .collect();
    let manifest = Manifest::try_from_records(2, Metric::Dot, records).expect("manifest");
    store.publish_version(name, &manifest).expect("publish");
}

fn assert_same(left: &Collection, right: &Collection) {
    let left_rows: Vec<_> = left.rows().map(|(id, row)| (id, row.to_vec())).collect();
    let right_rows: Vec<_> = right.rows().map(|(id, row)| (id, row.to_vec())).collect();
    assert_eq!(left_rows, right_rows);
    assert_eq!(left.metric(), right.metric());
}

fn directory_bytes(dir: &std::path::Path) -> Result<u64, String> {
    let mut total = 0u64;
    visit(dir, &mut total)?;
    Ok(total)
}

fn visit(dir: &std::path::Path, total: &mut u64) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        let path = entry.path();
        if path.is_dir() {
            visit(&path, total)?;
        } else {
            *total += entry.metadata().map_err(|error| error.to_string())?.len();
        }
    }
    Ok(())
}

fn scratch(name: &str) -> PathBuf {
    let root = std::env::var_os("VECTORFORGE_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = root.join(format!("vf-versioned-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("scratch");
    dir
}
