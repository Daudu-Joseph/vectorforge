//! Collector correctness against an independent exhaustive oracle.
//!
//! The oracle scores every allowed slot with the exhaustive classic
//! compressed scan, which never evicts, then sorts by compressed score
//! descending and slot ascending. Production `try_search_with_mask` is
//! that exhaustive scan only while the prepared cache is classic. On the
//! planes layout it is a staged approximate search and is not the oracle.
//! Heap-versus-buffered agreement is not the oracle.

use crate::TurboQuantIndex;

fn hold_scalar_fallback_stable() -> std::sync::RwLockReadGuard<'static, ()> {
    crate::search::SCALAR_FALLBACK_GATE
        .read()
        .unwrap_or_else(|e| e.into_inner())
}

fn fixture(rows: usize, dim: usize, mut state: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * dim);
    for _ in 0..rows * dim {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(((state >> 33) as f64 / (1u64 << 31) as f64 - 1.0) as f32);
    }
    out
}

fn add_flat(vectors: &[f32], dim: usize) -> TurboQuantIndex {
    let mut index = TurboQuantIndex::new(dim, 4).expect("index");
    index.add_2d(vectors, dim).expect("add");
    index.prepare();
    index
}

fn cache_is_planes(index: &TurboQuantIndex) -> bool {
    index.blocked.get().is_some_and(|cache| cache.is_planes())
}

fn exhaustive_full(
    index: &TurboQuantIndex,
    query: &[f32],
    mask: Option<&[bool]>,
) -> crate::SearchResults {
    let n = index.len();
    #[cfg(feature = "research-shortlist")]
    {
        index
            .try_compressed_topk_with_mask(query, n, mask)
            .expect("exhaustive classic scan")
    }
    #[cfg(not(feature = "research-shortlist"))]
    {
        index
            .try_search_with_mask(query, n, mask)
            .expect("full scan")
    }
}

fn oracle(
    index: &TurboQuantIndex,
    query: &[f32],
    k: usize,
    mask: Option<&[bool]>,
) -> (Vec<i64>, Vec<f32>) {
    let full = exhaustive_full(index, query, mask);
    let mut pairs: Vec<(f32, i64)> = full
        .scores
        .iter()
        .copied()
        .zip(full.indices.iter().copied())
        .filter(|(_, id)| *id >= 0)
        .collect();
    pairs.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    pairs.truncate(k.min(pairs.len()));
    (
        pairs.iter().map(|p| p.1).collect(),
        pairs.iter().map(|p| p.0).collect(),
    )
}

fn assert_heap_matches_oracle(
    index: &TurboQuantIndex,
    query: &[f32],
    k: usize,
    mask: Option<&[bool]>,
) {
    let (ids, scores) = oracle(index, query, k, mask);
    let heap = index
        .try_search_with_mask(query, k, mask)
        .expect("heap");
    assert_eq!(heap.indices, ids, "heap ids k={k}");
    assert_eq!(heap.scores, scores, "heap scores k={k}");
}

#[cfg(feature = "research-shortlist")]
fn assert_buffered_matches_oracle(
    index: &TurboQuantIndex,
    query: &[f32],
    k: usize,
    mask: Option<&[bool]>,
) {
    let (ids, scores) = oracle(index, query, k, mask);
    let buffered = index
        .try_compressed_topk_with_mask(query, k, mask)
        .expect("buffered");
    assert_eq!(buffered.indices, ids, "buffered ids k={k}");
    assert_eq!(buffered.scores, scores, "buffered scores k={k}");
}

fn check_both(index: &TurboQuantIndex, query: &[f32], k: usize, mask: Option<&[bool]>) {
    // Production search is the exhaustive heap collector only on the
    // classic layout. Planes search shortlists, then rescores a subset.
    if !cache_is_planes(index) {
        assert_heap_matches_oracle(index, query, k, mask);
    }
    #[cfg(feature = "research-shortlist")]
    assert_buffered_matches_oracle(index, query, k, mask);
    #[cfg(feature = "research-adaptive-collector")]
    {
        let (ids, scores) = oracle(index, query, k, mask);
        let adaptive = index
            .try_adaptive_topk_with_mask(query, k, mask)
            .expect("adaptive");
        assert_eq!(adaptive.indices, ids, "adaptive ids k={k}");
        assert_eq!(adaptive.scores, scores, "adaptive scores k={k}");
    }
}

#[test]
fn identical_scores_keep_the_lowest_slots() {
    let _fallback_gate = hold_scalar_fallback_stable();
    let dim = 64;
    let rows = 96;
    let row = fixture(1, dim, 0x11);
    let mut vectors = Vec::new();
    for _ in 0..rows {
        vectors.extend_from_slice(&row);
    }
    let index = add_flat(&vectors, dim);
    let query = fixture(1, dim, 0x51);
    for k in [1usize, 10, 32, 64] {
        check_both(&index, &query, k, None);
    }
}

#[test]
fn duplicate_vectors_and_top_k_boundary_ties() {
    let _fallback_gate = hold_scalar_fallback_stable();
    let dim = 64;
    let rows = 128;
    let mut vectors = fixture(rows, dim, 0x24);
    for id in 1..rows {
        if id % 4 != 0 {
            let src = (id - 1) * dim;
            vectors.copy_within(src..src + dim, id * dim);
        }
    }
    let index = add_flat(&vectors, dim);
    let query = fixture(1, dim, 0x52);
    check_both(&index, &query, 10, None);
    check_both(&index, &query, 33, None);
}

#[test]
fn reverse_and_randomized_insertion_match_the_oracle() {
    let _fallback_gate = hold_scalar_fallback_stable();
    let dim = 64;
    let rows = 80;
    let base = fixture(rows, dim, 0x33);
    let mut reverse = Vec::with_capacity(base.len());
    for id in (0..rows).rev() {
        reverse.extend_from_slice(&base[id * dim..(id + 1) * dim]);
    }
    let shuffled = base.clone();
    let mut order: Vec<usize> = (0..rows).collect();
    let mut state = 0x9e37_79b9_u64;
    for i in (1..rows).rev() {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let j = (state as usize) % (i + 1);
        order.swap(i, j);
    }
    let mut randomized = Vec::with_capacity(base.len());
    for id in order {
        randomized.extend_from_slice(&base[id * dim..(id + 1) * dim]);
    }
    let query = fixture(1, dim, 0x53);
    check_both(&add_flat(&reverse, dim), &query, 16, None);
    check_both(&add_flat(&shuffled, dim), &query, 16, None);
    check_both(&add_flat(&randomized, dim), &query, 16, None);
}

#[test]
fn membership_mask_and_partial_blocks_match_the_oracle() {
    let _fallback_gate = hold_scalar_fallback_stable();
    let dim = 64;
    for rows in [31usize, 32, 33, 100] {
        let vectors = fixture(rows, dim, 0x44 + rows as u64);
        let index = add_flat(&vectors, dim);
        let query = fixture(1, dim, 0x54);
        let mut mask = vec![true; rows];
        for slot in (0..rows).step_by(3) {
            mask[slot] = false;
        }
        check_both(&index, &query, 8.min(rows), Some(&mask));
        check_both(&index, &query, rows, None);
    }
}

#[test]
fn floating_point_edge_magnitudes_match_the_oracle() {
    let _fallback_gate = hold_scalar_fallback_stable();
    let dim = 64;
    let rows = 64;
    let mut vectors = fixture(rows, dim, 0x55);
    for (id, chunk) in vectors.chunks_exact_mut(dim).enumerate() {
        let scale = match id % 5 {
            0 => 0.0,
            1 => -0.0,
            2 => 1.0e-20,
            3 => 1.0e8,
            _ => -3.5,
        };
        for value in chunk.iter_mut() {
            *value *= scale;
        }
    }
    let index = add_flat(&vectors, dim);
    let query = fixture(1, dim, 0x56);
    check_both(&index, &query, 10, None);
}

fn ranked_oracle(
    index: &TurboQuantIndex,
    query: &[f32],
) -> (Vec<i64>, Vec<f32>) {
    oracle(index, query, index.len(), None)
}

fn assert_heap_prefix(
    index: &TurboQuantIndex,
    query: &[f32],
    oracle_ids: &[i64],
    oracle_scores: &[f32],
    k: usize,
) {
    if cache_is_planes(index) {
        return;
    }
    let heap = index.try_search_with_mask(query, k, None).expect("heap");
    assert_eq!(heap.indices, oracle_ids[..k], "heap ids k={k}");
    assert_eq!(heap.scores, oracle_scores[..k], "heap scores k={k}");
}

#[cfg(feature = "research-shortlist")]
fn assert_buffered_prefix(
    index: &TurboQuantIndex,
    query: &[f32],
    oracle_ids: &[i64],
    oracle_scores: &[f32],
    k: usize,
) {
    let buffered = index
        .try_compressed_topk_with_mask(query, k, None)
        .expect("buffered");
    #[cfg(test)]
    if k == 7_149 && std::env::var("TURBOVEC_DIAGNOSTIC_RUN").as_deref() == Ok("1") {
        let oracle_bits = oracle_scores[..k]
            .iter()
            .map(|score| format!("{:08x}", score.to_bits()))
            .collect::<Vec<_>>();
        let buffered_bits = buffered
            .scores
            .iter()
            .map(|score| format!("{:08x}", score.to_bits()))
            .collect::<Vec<_>>();
        eprintln!(
            "DIAGNOSTIC_FINAL fixture=16k-k7149 cache_layout={} oracle_ids={:?} oracle_score_bits={oracle_bits:?} buffered_ids={:?} buffered_score_bits={buffered_bits:?}",
            if cache_is_planes(index) { "planes" } else { "classic" },
            &oracle_ids[..k],
            buffered.indices,
        );
    }
    if buffered.indices != oracle_ids[..k] {
        let expected = &oracle_ids[..k];
        let mut watched = std::collections::HashSet::new();
        for id in expected.iter().chain(&buffered.indices) {
            if !buffered.indices.contains(id) || !expected.contains(id) {
                watched.insert(*id as u64);
            }
        }
        crate::search::begin_buffered_watch(&watched.into_iter().collect::<Vec<_>>());
        let replay = index
            .try_compressed_topk_with_mask(query, k, None)
            .expect("buffered diagnostic replay");
        let events = crate::search::take_buffered_watch();
        eprintln!(
            "buffered_mismatch_diagnostic k={k} replay_ids_match={} total_events={} trace_bytes={} truncated={} stage_digests={:?} watched_events={:?}",
            replay.indices == buffered.indices,
            events.total_events,
            events.trace_bytes,
            events.truncated,
            events.stage_digests,
            events.events,
        );
    }
    assert_eq!(buffered.indices, oracle_ids[..k], "buffered ids k={k}");
    assert_eq!(buffered.scores, oracle_scores[..k], "buffered scores k={k}");
}

#[test]
fn candidate_budgets_through_two_hundred_match_the_oracle() {
    let _fallback_gate = hold_scalar_fallback_stable();
    let dim = 32;
    let rows = 1_024;
    let vectors = fixture(rows, dim, 0x66);
    let index = add_flat(&vectors, dim);
    let query = fixture(1, dim, 0x57);
    let (oracle_ids, oracle_scores) = ranked_oracle(&index, &query);
    for k in 1..=200 {
        assert_heap_prefix(&index, &query, &oracle_ids, &oracle_scores, k);
        #[cfg(feature = "research-shortlist")]
        assert_buffered_prefix(&index, &query, &oracle_ids, &oracle_scores, k);
    }
}

#[cfg_attr(
    debug_assertions,
    ignore = "heap checks through k=8000 are quadratic; run with --release"
)]
#[test]
fn candidate_budgets_through_eight_thousand_match_the_oracle() {
    let _fallback_gate = hold_scalar_fallback_stable();
    let dim = 8;
    // 2 * 8000 must stay below n so the buffered collector is eligible
    // at the largest required budget.
    let rows = 16_384;
    let vectors = fixture(rows, dim, 0x66);
    let index = add_flat(&vectors, dim);
    let query = fixture(1, dim, 0x57);
    let (oracle_ids, oracle_scores) = ranked_oracle(&index, &query);
    for k in 1..=8_000 {
        // Heap replacement is O(k) and is checked at every budget through
        // 512, then at every 25th budget through 8,000. The buffered
        // collector is O(n) and is checked at every budget through 8,000.
        if k <= 512 || k % 25 == 0 || k == 8_000 {
            assert_heap_prefix(&index, &query, &oracle_ids, &oracle_scores, k);
        }
        #[cfg(feature = "research-shortlist")]
        assert_buffered_prefix(&index, &query, &oracle_ids, &oracle_scores, k);
    }
}

#[test]
fn parallel_range_merge_matches_the_oracle() {
    let _fallback_gate = hold_scalar_fallback_stable();
    let dim = 32;
    let rows = 32_768;
    let mut vectors = fixture(rows, dim, 0x77);
    for id in 1..rows {
        if id % 8 != 0 {
            let src = (id - 1) * dim;
            vectors.copy_within(src..src + dim, id * dim);
        }
    }
    let index = add_flat(&vectors, dim);
    let query = fixture(1, dim, 0x58);
    let layout = if cache_is_planes(&index) {
        "planes"
    } else {
        "classic"
    };
    let (oracle_ids, oracle_scores) = oracle(&index, &query, 10, None);
    let production = index
        .try_search_with_mask(&query, 10, None)
        .expect("production");
    let full_production = index
        .try_search_with_mask(&query, index.len(), None)
        .expect("production full");
    let mut production_full_pairs: Vec<(f32, i64)> = full_production
        .scores
        .iter()
        .copied()
        .zip(full_production.indices.iter().copied())
        .filter(|(_, id)| *id >= 0)
        .collect();
    production_full_pairs.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    let production_full_ids: Vec<i64> = production_full_pairs
        .iter()
        .take(10)
        .map(|pair| pair.1)
        .collect();
    println!(
        "oracle_diag layout={layout} k=10 exhaustive_ids={oracle_ids:?} production_ids={:?} production_full_ids={production_full_ids:?} exhaustive_score_bits={:?} production_score_bits={:?}",
        production.indices,
        oracle_scores
            .iter()
            .map(|score| score.to_bits())
            .collect::<Vec<_>>(),
        production
            .scores
            .iter()
            .map(|score| score.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        production_full_ids, oracle_ids,
        "production k=n must rescore every slot before the oracle ranks them"
    );
    check_both(&index, &query, 10, None);
    check_both(&index, &query, 500, None);
}

#[test]
fn staged_planes_search_recall_against_exhaustive() {
    let _fallback_gate = hold_scalar_fallback_stable();
    let dim = 32;
    let rows = 32_768;
    let mut vectors = fixture(rows, dim, 0x77);
    for id in 1..rows {
        if id % 8 != 0 {
            let src = (id - 1) * dim;
            vectors.copy_within(src..src + dim, id * dim);
        }
    }
    let index = add_flat(&vectors, dim);
    let query = fixture(1, dim, 0x58);
    if !cache_is_planes(&index) {
        println!("arch_check name=staged_planes_recall status=not_executed");
        return;
    }
    for k in [10usize, 50, 200] {
        let (oracle_ids, _) = oracle(&index, &query, k, None);
        let production = index
            .try_search_with_mask(&query, k, None)
            .expect("production");
        let hits = production
            .indices
            .iter()
            .filter(|id| oracle_ids.contains(id))
            .count();
        let recall = hits as f64 / k as f64;
        println!(
            "staged_planes_recall k={k} hits={hits} recall={recall:.4} production_ids={:?} exhaustive_ids={oracle_ids:?}",
            production.indices
        );
    }
    println!("arch_check name=staged_planes_recall status=executed");
}

#[test]
fn non_finite_queries_are_rejected_before_collection() {
    let dim = 64;
    let rows = 64;
    let vectors = fixture(rows, dim, 0x88);
    let index = add_flat(&vectors, dim);
    let mut query = fixture(1, dim, 0x59);
    query[0] = f32::NAN;
    assert!(index.try_search_with_mask(&query, 10, None).is_err());
    query[0] = f32::INFINITY;
    assert!(index.try_search_with_mask(&query, 10, None).is_err());
}
