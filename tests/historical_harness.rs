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
use std::path::PathBuf;

use historical::{
    direct_lookup_bytes, full_get_samples, full_segment_bytes, lookup_shapes, sample_indexes,
};
use vectorforge::{
    Collection, ContentId, Hit, LogicalRecord, Manifest, Metric, ObjectStore, VersionStore,
};
use versioned::{Cursor, Workload};

fn scratch(label: &str) -> PathBuf {
    let root = std::env::var_os("VECTORFORGE_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = root.join(format!(
        "vectorforge-historical-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("scratch");
    dir
}

#[test]
fn the_primary_segment_and_direct_sizes_match_the_stated_lengths() {
    assert_eq!(full_segment_bytes(50_000, 768), Some(155_200_052));
    assert_eq!(direct_lookup_bytes(768), Some(3_124));
    assert_eq!(full_segment_bytes(4, 2), Some(212));
    assert_eq!(direct_lookup_bytes(2), Some(60));
    assert!(full_segment_bytes(u64::MAX, 4).is_none());
}

#[test]
fn sample_indexes_repeat_for_the_same_seed() {
    let left = sample_indexes(7, 100, 16);
    let right = sample_indexes(7, 100, 16);
    assert_eq!(left, right);
    assert!(left.iter().all(|index| *index < 100));
    assert_ne!(sample_indexes(8, 100, 16), left);
}

#[test]
fn large_segments_budget_fewer_full_gets() {
    assert_eq!(full_get_samples(100), 30);
    assert_eq!(full_get_samples(1_000), 30);
    assert_eq!(full_get_samples(10_000), 8);
    assert_eq!(full_get_samples(50_000), 3);
}

#[test]
fn direct_lookup_matches_full_get_on_a_small_segment() {
    let dir = scratch("agree");
    let mut store = ObjectStore::open(&dir, 4).expect("open");
    let workload = Workload {
        records: 8,
        dimension: 4,
        versions: 1,
        replacements: 0,
        seed: rng::SEED,
    };
    let cursor = Cursor::open(workload).expect("draw");
    let refs: Vec<&[f32]> = cursor.payloads().chunks(4).collect();
    store.put_batch(&refs).expect("put");
    for row in &refs {
        let id = ContentId::from_components(row).expect("id");
        assert_eq!(store.get(&id).expect("get"), *row);
        assert_eq!(store.get_direct(&id).expect("direct"), *row);
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_complete_resubmit_does_not_store_the_same_payload_again() {
    let dir = scratch("resubmit");
    let mut store = ObjectStore::open(&dir, 4).expect("open");
    let workload = Workload {
        records: 6,
        dimension: 4,
        versions: 1,
        replacements: 0,
        seed: rng::SEED,
    };
    let cursor = Cursor::open(workload).expect("draw");
    let refs: Vec<&[f32]> = cursor.payloads().chunks(4).collect();
    let first = store.put_batch(&refs).expect("first");
    assert_eq!(first.new_objects, 6);
    let second = store.put_batch(&refs).expect("again");
    assert!(!second.created_segment);
    assert_eq!(second.new_objects, 0);
    assert_eq!(store.object_count(), 6);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_partial_csv_line_is_not_a_finished_sample() {
    let text = "a,b,c\n1,2,3\n4,5";
    let mut finished = 0usize;
    let mut partial = false;
    for (index, line) in text.lines().enumerate() {
        if index == 0 {
            continue;
        }
        if line.split(',').count() == 3 {
            finished += 1;
        } else if !line.is_empty() {
            partial = true;
        }
    }
    assert_eq!(finished, 1);
    assert!(partial);
}

#[test]
fn the_same_workload_draws_the_same_replacement_set() {
    let workload = Workload {
        records: 20,
        dimension: 4,
        versions: 3,
        replacements: 5,
        seed: rng::SEED,
    };
    let mut left = Cursor::open(workload).expect("left");
    let mut right = Cursor::open(workload).expect("right");
    assert_eq!(left.advance().expect("v1").replaced, Vec::<usize>::new());
    let once = left.advance().expect("v2");
    right.advance().expect("v1");
    let twice = right.advance().expect("v2");
    assert_eq!(once.replaced.len(), 5);
    assert_eq!(once.replaced, twice.replaced);
}

#[test]
fn historical_search_matches_the_hand_ranking_and_the_snapshot() {
    let dir = scratch("search");
    let mut versions = VersionStore::open(&dir, 2).expect("open");
    let rows = [[3.0f32, 1.0], [1.0, 4.0], [2.0, 0.0]];
    let refs: Vec<&[f32]> = rows.iter().map(|row| row.as_slice()).collect();
    versions.objects_mut().put_batch(&refs).expect("put");
    let records = rows
        .iter()
        .enumerate()
        .map(|(index, row)| LogicalRecord {
            id: (index as u64) + 1,
            content_id: ContentId::from_components(row).expect("id"),
        })
        .collect();
    let manifest = Manifest::try_from_records(2, Metric::Dot, records).expect("manifest");
    versions.publish_version("v1", &manifest).expect("publish");
    let query = [1.0f32, 0.0];
    let expected = vec![Hit { id: 1, score: 3.0 }, Hit { id: 3, score: 2.0 }];
    assert_eq!(
        versions.search_version("v1", &query, 2).expect("search"),
        expected
    );
    let prepared = versions.prepare_version("v1").expect("prepare");
    assert_eq!(prepared.search(&query, 2).expect("prepared"), expected);
    prepared.save(dir.join("v1.vfcl")).expect("save");
    let loaded = Collection::load(dir.join("v1.vfcl")).expect("load");
    assert_eq!(loaded.search(&query, 2).expect("snapshot"), expected);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn empty_and_overflow_plans_are_rejected() {
    assert!(direct_lookup_bytes(u64::MAX).is_none());
    assert!(sample_indexes(1, 0, 4).is_empty());
    assert_eq!(lookup_shapes(true), vec![(32, 4)]);
    assert_eq!(lookup_shapes(false).len(), 8);
    assert!(lookup_shapes(false).contains(&(50_000, 768)));
}
