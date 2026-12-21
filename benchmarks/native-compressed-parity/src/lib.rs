//! Differential parity harness for external, research-vendored, and internally
//! maintained TurboVec.
//!
//! This crate is a research fixture, not a production dependency. It keeps
//! the source revision and inputs identical, then checks encoded bytes,
//! approximate candidates and exact f64 reranking behaviour.

#[cfg(test)]
use vectorforge::{Collection, Metric, dot};

#[cfg(test)]
fn fixture(rows: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut output = vec![0.0; rows * dim];
    for value in &mut output {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *value = (((state >> 33) as f64 / (1u64 << 31) as f64) - 1.0) as f32;
    }
    output
}

#[cfg(test)]
fn exact_rerank(data: &[f32], query: &[f32], indices: &[i64], dim: usize) -> Vec<u64> {
    let mut hits: Vec<(f64, u64)> = indices
        .iter()
        .map(|&index| {
            let slot = usize::try_from(index).expect("non-negative slot");
            let row = &data[slot * dim..(slot + 1) * dim];
            (dot(query, row).expect("valid vectors"), slot as u64)
        })
        .collect();
    hits.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| left.1.cmp(&right.1))
    });
    hits.into_iter().map(|(_, id)| id).collect()
}

#[cfg(test)]
fn score_bits(scores: &[f32]) -> Vec<u32> {
    scores.iter().map(|score| score.to_bits()).collect()
}

#[cfg(test)]
fn assert_same_engine(
    label: &str,
    data: &[f32],
    queries: &[f32],
    dim: usize,
    k: usize,
    external_bytes: Vec<u8>,
    other_bytes: Vec<u8>,
    external_indices: &[i64],
    other_indices: &[i64],
    external_scores: &[f32],
    other_scores: &[f32],
) {
    assert_eq!(
        external_bytes, other_bytes,
        "{label} encoded bytes diverged"
    );
    assert_eq!(
        external_indices, other_indices,
        "{label} candidate order diverged"
    );
    assert_eq!(
        score_bits(external_scores),
        score_bits(other_scores),
        "{label} approximate score bits diverged"
    );
    for query_index in 0..5 {
        let query = &queries[query_index * dim..(query_index + 1) * dim];
        let start = query_index * k;
        let end = start + k;
        let external_ids = exact_rerank(data, query, &external_indices[start..end], dim);
        let other_ids = exact_rerank(data, query, &other_indices[start..end], dim);
        assert_eq!(external_ids, other_ids, "{label} exact rerank IDs diverged");
    }
}

#[test]
fn external_vendored_and_internal_are_byte_and_result_identical() {
    let dim = 64;
    let rows = 96;
    let k = 16;
    let data = fixture(rows, dim, 7);
    let queries = fixture(5, dim, 17);

    let mut external = turbovec_external::TurboQuantIndex::new(dim, 4).expect("external index");
    external.add(&data);
    external.prepare();
    let mut vendored = turbovec_vendored::TurboQuantIndex::new(dim, 4).expect("vendored index");
    vendored.add(&data);
    vendored.prepare();
    let mut internal = turbovec_internal::TurboQuantIndex::new(dim, 4).expect("internal index");
    internal.add(&data);
    internal.prepare();

    let external_results = external.search(&queries, k);
    let vendored_results = vendored.search(&queries, k);
    let internal_results = internal.search(&queries, k);
    assert_same_engine(
        "vendored",
        &data,
        &queries,
        dim,
        k,
        external.to_bytes(),
        vendored.to_bytes(),
        &external_results.indices,
        &vendored_results.indices,
        &external_results.scores,
        &vendored_results.scores,
    );
    assert_same_engine(
        "internal",
        &data,
        &queries,
        dim,
        k,
        external.to_bytes(),
        internal.to_bytes(),
        &external_results.indices,
        &internal_results.indices,
        &external_results.scores,
        &internal_results.scores,
    );
}

#[test]
fn scalar_f64_oracle_is_stable_for_the_same_candidate_slots() {
    let dim = 8;
    let rows = 12;
    let data = fixture(rows, dim, 99);
    let query = fixture(1, dim, 101);
    let mut collection = Collection::new(dim, Metric::Dot).expect("collection");
    for (slot, row) in data.chunks_exact(dim).enumerate() {
        collection.insert(slot as u64, row).expect("row");
    }
    let exact = collection.search(&query, rows).expect("exact search");
    let bits: Vec<u64> = exact.iter().map(|hit| hit.score.to_bits()).collect();
    let repeated = collection
        .search(&query, rows)
        .expect("repeat exact search");
    assert_eq!(
        bits,
        repeated
            .iter()
            .map(|hit| hit.score.to_bits())
            .collect::<Vec<_>>()
    );
}
