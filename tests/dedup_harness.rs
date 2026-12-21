#[path = "../benchmarks/dedup.rs"]
mod dedup;
#[path = "../benchmarks/rng.rs"]
#[allow(dead_code)]
mod rng;

use std::io::Cursor;

use dedup::{
    Arrangement, approximate_break_even_rate, bytes_added_by_packing, count_unique_payloads,
    dataset_seed, duplicate_rate, encoded_parts, generate_dataset, insert_dataset,
    percent_storage_reduction, queries_after_dataset, same_hits, storage_break_even, unique_count,
    version1_bytes, vfcl_encoded_len, vfpk_encoded_len,
};
use vectorforge::{Collection, Metric};

#[test]
fn three_records_and_two_objects_match_the_hand_sizes() {
    let plain = vfcl_encoded_len(3, 3).expect("vfcl");
    let packed = vfpk_encoded_len(3, 2, 3).expect("vfpk");
    assert_eq!(plain, 80);
    assert_eq!(packed, 152);
    assert_eq!(bytes_added_by_packing(plain, packed), 72);
    let reduction = percent_storage_reduction(plain, packed).expect("percent");
    assert!(reduction < 0.0);
}

#[test]
fn planned_rates_divide_the_measured_logical_counts() {
    for logical in [10_000u64, 50_000] {
        for percent in [0u8, 10, 25, 50, 90, 99] {
            let unique = unique_count(logical, percent).expect("unique");
            let rate = duplicate_rate(logical, unique).expect("rate");
            assert!((rate - f64::from(percent) / 100.0).abs() < 1e-12);
        }
    }
    assert!(unique_count(10, 15).is_err());
    assert!(unique_count(10, 99).is_err());
    assert!(unique_count(0, 0).is_err());
}

#[test]
fn exact_bits_count_a_repeated_payload_once() {
    let payloads = [1.0f32, 2.0, 1.0, 2.0, 3.0, 4.0];
    assert_eq!(count_unique_payloads(&payloads, 2).expect("count"), 2);
    let mut negative_zero = payloads;
    negative_zero[2] = -0.0;
    assert_eq!(count_unique_payloads(&negative_zero, 2).expect("count"), 3);
    assert!(count_unique_payloads(&[1.0], 2).is_err());
}

#[test]
fn break_even_matches_a_hand_comparison() {
    let found = storage_break_even(10, 4).expect("break even");
    assert_eq!(found.max_unique_when_smaller, Some(2));
    let rate = found.duplicate_rate_at_that_unique.expect("rate");
    assert!((rate - 0.8).abs() < 1e-12);
    assert!(vfcl_encoded_len(10, 4).expect("plain") > vfpk_encoded_len(10, 2, 4).expect("packed"));
    assert!(vfcl_encoded_len(10, 4).expect("plain") < vfpk_encoded_len(10, 3, 4).expect("packed"));
    let tiny = storage_break_even(3, 3).expect("tiny");
    assert_eq!(tiny.max_unique_when_smaller, None);
    let approx = approximate_break_even_rate(128).expect("approx");
    assert!((approx - (1.0 - 127.0 / 136.0)).abs() < 1e-12);
    assert!((approx - (9.0 / 136.0)).abs() < 1e-12);
}

#[test]
fn parts_add_back_to_the_encoded_sizes() {
    let parts = encoded_parts(10_000, 2_500, 128).expect("parts");
    assert_eq!(
        parts.vfpk_bytes,
        28 + parts.content_id_overhead
            + parts.unique_payload_bytes
            + parts.logical_id_overhead
            + parts.ordinal_overhead
    );
    assert_eq!(
        parts.vfcl_bytes,
        20 + parts.logical_id_overhead + parts.logical_payload_bytes
    );
}

#[test]
fn the_same_seed_draws_the_same_unique_payloads() {
    let left = generate_dataset(32, 4, 50, Arrangement::Interleaved).expect("left");
    let right = generate_dataset(32, 4, 50, Arrangement::Interleaved).expect("right");
    assert_eq!(left.payloads, right.payloads);
    assert_eq!(left.ordinals, right.ordinals);
    assert_eq!(left.unique, 16);
    assert_eq!(
        count_unique_payloads(&left.payloads, 4).expect("unique"),
        16
    );
    assert_eq!(
        dataset_seed(32, 4, 50, false),
        dataset_seed(32, 4, 50, false)
    );
    assert_ne!(
        dataset_seed(32, 4, 50, false),
        dataset_seed(32, 4, 50, true)
    );
    for (index, ordinal) in left.ordinals.iter().enumerate() {
        assert_eq!(*ordinal as usize, index % 16);
    }
    let grouped = generate_dataset(32, 4, 0, Arrangement::Grouped).expect("grouped");
    let interleaved = generate_dataset(32, 4, 0, Arrangement::Interleaved).expect("flat");
    assert_eq!(grouped.ordinals, interleaved.ordinals);
}

#[test]
fn both_formats_keep_hand_scores_for_every_metric() {
    let mut collection = Collection::new(2, Metric::Dot).expect("collection");
    collection.insert(0, &[1.0, 0.0]).expect("0");
    collection.insert(1, &[0.0, 1.0]).expect("1");
    collection.insert(2, &[1.0, 0.0]).expect("2");
    let plain = version1_bytes(&collection).expect("plain");
    assert_eq!(plain.len(), 20 + 3 * (8 + 8));
    let packed = dedup::packed_bytes(&collection).expect("packed");
    assert_eq!(
        packed.len(),
        vfpk_encoded_len(3, 2, 2).expect("len") as usize
    );
    let loaded = Collection::decode_packed(&mut Cursor::new(packed.as_slice())).expect("load");
    assert_eq!(version1_bytes(&loaded).expect("round trip"), plain);
    let hits = loaded.search(&[1.0, 0.0], 3).expect("dot");
    assert_eq!(hits[0].id, 0);
    assert_eq!(hits[0].score, 1.0);
    assert_eq!(hits[1].id, 2);
    assert_eq!(hits[1].score, 1.0);
    assert_eq!(hits[2].id, 1);
    assert_eq!(hits[2].score, 0.0);

    let mut cosine = Collection::new(2, Metric::Cosine).expect("cosine");
    let mut squared = Collection::new(2, Metric::SquaredEuclidean).expect("squared");
    for (id, row) in [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]].iter().enumerate() {
        cosine.insert(id as u64, row).expect("cosine insert");
        squared.insert(id as u64, row).expect("squared insert");
    }
    let cosine_hits = Collection::decode_packed(&mut Cursor::new(
        dedup::packed_bytes(&cosine).expect("cosine bytes"),
    ))
    .expect("cosine load")
    .search(&[1.0, 0.0], 3)
    .expect("cosine search");
    assert_eq!(cosine_hits[0].id, 0);
    assert_eq!(cosine_hits[0].score, 1.0);
    assert_eq!(cosine_hits[2].id, 1);
    assert_eq!(cosine_hits[2].score, 0.0);
    let squared_hits = squared.search(&[1.0, 0.0], 3).expect("squared search");
    let packed_squared = Collection::decode_packed(&mut Cursor::new(
        dedup::packed_bytes(&squared).expect("squared bytes"),
    ))
    .expect("squared load")
    .search(&[1.0, 0.0], 3)
    .expect("packed squared");
    assert!(same_hits(&squared_hits, &packed_squared));
    assert_eq!(squared_hits[0].id, 0);
    assert_eq!(squared_hits[0].score, 0.0);
    assert_eq!(squared_hits[1].id, 2);
    assert_eq!(squared_hits[1].score, 0.0);
    assert_eq!(squared_hits[2].score, 2.0);
}

#[test]
fn a_generated_collection_round_trips_through_both_formats() {
    let dataset = generate_dataset(24, 8, 75, Arrangement::Grouped);
    assert!(dataset.is_err());
    let dataset = generate_dataset(24, 8, 50, Arrangement::Grouped).expect("dataset");
    assert_eq!(dataset.unique, 12);
    assert_eq!(
        count_unique_payloads(&dataset.payloads, 8).expect("bits"),
        12
    );
    let collection = insert_dataset(&dataset, Metric::Dot).expect("insert");
    assert_eq!(collection.len(), 24);
    let queries = queries_after_dataset(&dataset, 2).expect("queries");
    let original = collection.search(&queries[..8], 3).expect("search");
    let from_plain = Collection::decode(&mut Cursor::new(version1_bytes(&collection).expect("v1")))
        .expect("decode v1")
        .search(&queries[..8], 3)
        .expect("v1 search");
    let from_packed = Collection::decode_packed(&mut Cursor::new(
        dedup::packed_bytes(&collection).expect("pk"),
    ))
    .expect("decode packed")
    .search(&queries[..8], 3)
    .expect("packed search");
    assert!(same_hits(&original, &from_plain));
    assert!(same_hits(&original, &from_packed));
    assert_eq!(
        version1_bytes(&collection).expect("again").len(),
        vfcl_encoded_len(24, 8).expect("formula") as usize
    );
}
