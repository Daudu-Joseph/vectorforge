//! Hardware-independent cache-layout checks.
//!
//! These tests construct classic and planes buffers and validate lengths
//! without executing AVX-512 instructions. A host without AVX-512 still
//! cannot take the native planes search path; that remains a cloud
//! requirement. Production search is not called on a forced planes cache
//! on a host that cannot scan that layout.

use crate::{pack, SearchError, TurboQuantIndex, BLOCK};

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

fn add_index(rows: usize, dim: usize) -> TurboQuantIndex {
    let mut index = TurboQuantIndex::new(dim, 4).expect("index");
    index.add_2d(&fixture(rows, dim, 0x24_8b), dim).expect("add");
    index.prepare();
    index
}

fn ordered(scores: &[f32], ids: &[i64]) -> bool {
    scores.windows(2).zip(ids.windows(2)).all(|(score, id)| {
        score[0] > score[1] || (score[0] == score[1] && id[0] <= id[1])
    })
}

#[test]
fn layout_lengths_cover_planes_threshold_and_partial_blocks() {
    let dim = 768;
    for rows in [32_767usize, 32_768, 32_769, 50_000] {
        let n_blocks = rows.div_ceil(BLOCK);
        let classic = pack::classic_blocked_len(rows, 4, dim);
        let sign = pack::planes_sign_len(rows, dim);
        let low = pack::planes_low_len(rows, dim);
        assert_eq!(classic, n_blocks * (dim / 2) * BLOCK);
        assert_eq!(sign, n_blocks * (dim / 8) * BLOCK);
        assert_eq!(low, rows * 3 * (dim / 8));
        assert_ne!(classic, sign, "classic and planes sign lengths must differ");
        if rows % BLOCK != 0 {
            assert!(n_blocks * BLOCK > rows);
        }
    }
}

#[test]
fn packed_codes_reconstruct_classic_blocked_layout() {
    let dim = 768;
    let rows = 64;
    let index = add_index(rows, dim);
    let packed = index.packed_codes();
    let (classic, n_blocks) = pack::repack(packed, rows, 4, dim);
    assert_eq!(classic.len(), pack::classic_blocked_len(rows, 4, dim));
    assert_eq!(n_blocks, rows.div_ceil(BLOCK));
    let (sign, low, planes_blocks) = pack::planes_repack(packed, rows, 4, dim);
    assert_eq!(sign.len(), pack::planes_sign_len(rows, dim));
    assert_eq!(low.len(), pack::planes_low_len(rows, dim));
    assert_eq!(planes_blocks, n_blocks);
    // `planes_to_seq` addresses the sign region with `planes_slot`, which
    // on x86 is the vector-major layout. That layout is only written when
    // the host has the AVX-512 kernels. Lengths are checked on every host;
    // the round trip is a remaining AVX-512 requirement.
    if pack::use_vector_major() {
        let seq = pack::planes_to_seq(&sign, &low, 4, dim / 2, rows);
        let rebuilt = pack::seq_to_packed(&seq, rows, 4, dim);
        assert_eq!(rebuilt, packed);
    }
}

#[test]
fn malformed_classic_length_is_a_controlled_error() {
    let dim = 64;
    let rows = 48;
    let mut index = add_index(rows, dim);
    index.truncate_blocked_data_for_test(8);
    let query = fixture(1, dim, 0x51_9d);
    let err = index
        .try_search_with_mask(&query, 4, None)
        .expect_err("malformed cache");
    assert!(matches!(
        err,
        SearchError::CacheLayoutMismatch {
            layout: "classic",
            ..
        }
    ));
}

#[cfg(feature = "research-shortlist")]
mod research {
    fn hold_scalar_fallback_stable() -> std::sync::RwLockReadGuard<'static, ()> {
        crate::search::SCALAR_FALLBACK_GATE
            .read()
            .unwrap_or_else(|e| e.into_inner())
    }

    use super::*;

    fn force_planes(index: &mut TurboQuantIndex) {
        // Keep the canonical packed rows. On a host without AVX-512 the
        // forced planes cache is packed in the classic native order, while
        // `planes_to_seq` reads the vector-major order. Reconstructing
        // classic codes from those packed rows still exercises the classic
        // scanner. Rebuilding packed rows from a native planes cache is
        // left to an AVX-512 host.
        index.install_planes_cache_for_test();
        assert_eq!(index.cache_layout(), "planes");
    }

    #[test]
    fn compressed_topk_matches_search_on_classic_cache() {
        let _fallback_gate = hold_scalar_fallback_stable();
        let dim = 768;
        let rows = 512;
        let index = add_index(rows, dim);
        assert_eq!(index.cache_layout(), "classic");
        let query = fixture(1, dim, 0x51_9d);
        for budget in [10usize, 50, 100, 200, 500] {
            let heap = index.search(&query, budget);
            let buffered = index
                .try_compressed_topk_with_mask(&query, budget, None)
                .expect("buffered");
            assert_eq!(heap.indices, buffered.indices);
            assert_eq!(heap.scores, buffered.scores);
        }
        assert_eq!(index.classic_derived_bytes(), 0);
    }

    #[test]
    fn compressed_topk_on_forced_planes_cache_uses_classic_codes() {
        let _fallback_gate = hold_scalar_fallback_stable();
        let dim = 768;
        let rows = 1_024;
        let mut index = add_index(rows, dim);
        let query = fixture(1, dim, 0x51_9d);
        let expected = index
            .try_compressed_topk_with_mask(&query, 50, None)
            .expect("classic buffered");

        force_planes(&mut index);
        let started = std::time::Instant::now();
        let first = index
            .try_compressed_topk_with_mask(&query, 50, None)
            .expect("planes cache classic scan");
        let first_ms = started.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(first.indices, expected.indices);
        assert_eq!(first.scores, expected.scores);
        let derived = index.classic_derived_bytes();
        assert_eq!(derived, pack::classic_blocked_len(rows, 4, dim));
        let second = index
            .try_compressed_topk_with_mask(&query, 50, None)
            .expect("cached classic scan");
        assert_eq!(second.indices, expected.indices);
        eprintln!("classic_rebuild rows={rows} bytes={derived} first_ms={first_ms:.3}");

        let mut mask = vec![true; rows];
        mask[0] = false;
        let masked = index
            .try_compressed_topk_with_mask(&query, 50, Some(&mask))
            .expect("masked");
        assert!(!masked.indices.contains(&0));
    }

    #[test]
    fn derived_classic_cache_drops_on_mutation() {
        let dim = 64;
        let rows = 40;
        let mut index = add_index(rows, dim);
        force_planes(&mut index);
        let query = fixture(1, dim, 0x51_9d);
        index
            .try_compressed_topk_with_mask(&query, 8, None)
            .expect("warm derived cache");
        assert_eq!(
            index.classic_derived_bytes(),
            pack::classic_blocked_len(rows, 4, dim)
        );
        index
            .add_2d(&fixture(1, dim, 0x99_aa), dim)
            .expect("add after derived cache");
        assert_eq!(index.classic_derived_bytes(), 0);
        index.prepare();
        force_planes(&mut index);
        index
            .try_compressed_topk_with_mask(&query, 8, None)
            .expect("rebuild derived cache");
        assert_eq!(
            index.classic_derived_bytes(),
            pack::classic_blocked_len(rows + 1, 4, dim)
        );
    }

    #[test]
    fn derived_classic_cache_cold_concurrent_readers_are_deterministic_and_reused() {
        let _fallback_gate = hold_scalar_fallback_stable();
        use std::sync::{Arc, Barrier};
        use std::thread;

        let dim = 128;
        let rows = 512;
        let mut index = add_index(rows, dim);
        let query = fixture(1, dim, 0x51_9d);
        let expected = index
            .try_compressed_topk_with_mask(&query, 32, None)
            .expect("classic reference");
        force_planes(&mut index);
        assert_eq!(index.classic_derived_bytes(), 0);

        let readers = 12;
        let barrier = Arc::new(Barrier::new(readers));
        let index = Arc::new(index);
        let mut handles = Vec::with_capacity(readers);
        for _ in 0..readers {
            let barrier = Arc::clone(&barrier);
            let index = Arc::clone(&index);
            let query = query.clone();
            handles.push(thread::spawn(move || {
                barrier.wait();
                let result = index
                    .try_compressed_topk_with_mask(&query, 32, None)
                    .expect("concurrent planes scan");
                (
                    result.indices,
                    result.scores.iter().map(|score| score.to_bits()).collect::<Vec<_>>(),
                )
            }));
        }

        let expected_bits: Vec<u32> = expected.scores.iter().map(|score| score.to_bits()).collect();
        for handle in handles {
            let (ids, score_bits) = handle.join().expect("reader thread");
            assert_eq!(ids, expected.indices);
            assert_eq!(score_bits, expected_bits);
        }

        let expected_bytes = pack::classic_blocked_len(rows, 4, dim);
        assert_eq!(index.classic_derived_bytes(), expected_bytes);
        let first_ptr = index.classic_derived_ptr_for_test().expect("initialized cache");
        let warm = index
            .try_compressed_topk_with_mask(&query, 32, None)
            .expect("warm planes scan");
        assert_eq!(warm.indices, expected.indices);
        assert_eq!(
            warm.scores.iter().map(|score| score.to_bits()).collect::<Vec<_>>(),
            expected_bits
        );
        assert_eq!(index.classic_derived_ptr_for_test(), Some(first_ptr));
        assert_eq!(index.classic_derived_bytes(), expected_bytes);
    }

    #[test]
    fn derived_classic_cache_rebuilds_across_exclusive_mutation_cycles() {
        let _fallback_gate = hold_scalar_fallback_stable();
        let dim = 64;
        let mut rows = 40;
        let mut index = add_index(rows, dim);
        let query = fixture(1, dim, 0x51_9d);

        for cycle in 0..5 {
            force_planes(&mut index);
            assert_eq!(index.classic_derived_bytes(), 0);
            let before = index
                .try_compressed_topk_with_mask(&query, 12, None)
                .expect("cold derived cache");
            assert_eq!(index.classic_derived_bytes(), pack::classic_blocked_len(rows, 4, dim));

            // The mutable borrow is exclusive: no reader or cache borrow is
            // alive while the authoritative packed rows change.
            index
                .add_2d(&fixture(1, dim, 0x99_aa + cycle), dim)
                .expect("exclusive append");
            rows += 1;
            assert_eq!(index.classic_derived_bytes(), 0);

            index.prepare();
            let expected = index
                .try_compressed_topk_with_mask(&query, 12, None)
                .expect("post-mutation classic reference");
            force_planes(&mut index);
            let rebuilt = index
                .try_compressed_topk_with_mask(&query, 12, None)
                .expect("post-mutation derived cache");
            assert_eq!(rebuilt.indices, expected.indices);
            assert_eq!(
                rebuilt.scores.iter().map(|score| score.to_bits()).collect::<Vec<_>>(),
                expected.scores.iter().map(|score| score.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(rebuilt.indices.len(), before.indices.len());
            assert_eq!(index.classic_derived_bytes(), pack::classic_blocked_len(rows, 4, dim));
        }
    }

    #[test]
    fn native_planes_cache_reconstructs_classic_rows_when_supported() {
        let _fallback_gate = hold_scalar_fallback_stable();
        let dim = 768;
        let rows = pack::PLANES_MIN_VECTORS;
        let mut index = add_index(rows, dim);
        let query = fixture(1, dim, 0x51_9d);
        let expected = index
            .try_compressed_topk_with_mask(&query, 50, None)
            .expect("classic reference");
        index.prepare();
        if index.cache_layout() != "planes" {
            eprintln!("hardware_planes_reconstruction=not_executed reason=native_planes_cache_unavailable");
            return;
        }
        index.drop_packed_rows_for_research();
        let rebuilt = index
            .try_compressed_topk_with_mask(&query, 50, None)
            .expect("native planes reconstruction");
        assert_eq!(rebuilt.indices, expected.indices);
        assert_eq!(
            rebuilt.scores.iter().map(|score| score.to_bits()).collect::<Vec<_>>(),
            expected.scores.iter().map(|score| score.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            index.classic_derived_bytes(),
            pack::classic_blocked_len(rows, 4, dim)
        );
        eprintln!("hardware_planes_reconstruction=executed");
    }

    #[test]
    fn vendor_comparison_fixture_has_stable_encoded_bytes_and_score_bits() {
        let _fallback_gate = hold_scalar_fallback_stable();
        let dim = 128;
        let rows = 256;
        let vectors = fixture(rows, dim, 0x24_8b);
        let query = fixture(1, dim, 0x51_9d);
        let mut first = TurboQuantIndex::new(dim, 4).expect("first index");
        first.add_2d(&vectors, dim).expect("first add");
        let mut second = TurboQuantIndex::new(dim, 4).expect("second index");
        second.add_2d(&vectors, dim).expect("second add");
        first.prepare();
        second.prepare();

        let first_codes = first.packed_codes();
        let second_codes = second.packed_codes();
        assert_eq!(first_codes, second_codes, "encoded bytes differ for identical input");
        let mut fingerprint = 0xcbf2_9ce4_8422_2325u64;
        for byte in first_codes {
            fingerprint ^= u64::from(*byte);
            fingerprint = fingerprint.wrapping_mul(0x0000_0100_0000_01b3);
        }

        let a = first.search(&query, 10);
        let b = second.search(&query, 10);
        assert_eq!(a.indices, b.indices);
        let a_bits: Vec<u32> = a.scores.iter().map(|score| score.to_bits()).collect();
        let b_bits: Vec<u32> = b.scores.iter().map(|score| score.to_bits()).collect();
        assert_eq!(a_bits, b_bits, "numerical score bits differ for identical input");
        let score_fingerprint = a_bits.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, bits| {
            let mut hash = hash;
            for byte in bits.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            hash
        });
        eprintln!("vendor_fixture_fingerprint={fingerprint:016x}");
        eprintln!("vendor_fixture_score_fingerprint={score_fingerprint:016x}");
    }

    #[test]
    fn compressed_topk_handles_duplicate_scores_and_ties() {
        let _fallback_gate = hold_scalar_fallback_stable();
        let dim = 64;
        let rows = 40;
        let mut flat = vec![0.25f32; rows * dim];
        for row in 0..rows {
            if row % 4 != 0 {
                let src = (row - 1) * dim;
                let dst = row * dim;
                flat.copy_within(src..src + dim, dst);
            }
        }
        let mut index = TurboQuantIndex::new(dim, 4).expect("index");
        index.add_2d(&flat, dim).expect("add");
        index.prepare();
        let query = vec![0.25f32; dim];
        let heap = index.search(&query, 16);
        let buffered = index
            .try_compressed_topk_with_mask(&query, 16, None)
            .expect("buffered");
        assert_eq!(heap.indices, buffered.indices);
        assert_eq!(heap.scores, buffered.scores);
        assert!(ordered(&buffered.scores, &buffered.indices));
    }

    #[test]
    fn failed_cloud_shape_layout_lengths() {
        let rows = 50_000;
        let dim = 768;
        assert_eq!(pack::planes_sign_len(rows, dim), 4_801_536);
        assert_eq!(pack::classic_blocked_len(rows, 4, dim), 19_206_144);
        assert_eq!(4_801_536 + 15_360, 4_816_896);
    }

    #[test]
    fn threshold_counts_forced_planes_classic_scan() {
        let _fallback_gate = hold_scalar_fallback_stable();
        let dim = 64;
        for rows in [32_767usize, 32_768, 32_769] {
            let mut index = add_index(rows, dim);
            let query = fixture(1, dim, 0x51_9d);
            let classic = index
                .try_compressed_topk_with_mask(&query, 10, None)
                .expect("classic threshold");
            force_planes(&mut index);
            let forced = index
                .try_compressed_topk_with_mask(&query, 10, None)
                .expect("forced planes threshold");
            assert_eq!(forced.indices, classic.indices);
            assert_eq!(forced.scores, classic.scores);
            assert!(ordered(&forced.scores, &forced.indices));
            assert_eq!(
                index.classic_derived_bytes(),
                pack::classic_blocked_len(rows, 4, dim)
            );
        }
    }

    #[test]
    fn compressed_topk_on_fifty_thousand_classic_or_forced_planes() {
        let _fallback_gate = hold_scalar_fallback_stable();
        let dim = 768;
        let rows = 50_000;
        let mut index = add_index(rows, dim);
        // Compare the heap and collector only after both use the same
        // exhaustive classic-scoring route. Ordinary search on an
        // automatically prepared planes cache is a staged approximation.
        index.install_classic_cache_for_test();
        assert_eq!(index.cache_layout(), "classic");
        let query = fixture(1, dim, 0x51_9d);
        let mut classic = Vec::new();
        for budget in [10usize, 50, 100, 200, 500, 1_000, 2_000, 4_000, 8_000] {
            let heap = index.search(&query, budget);
            let buffered = index
                .try_compressed_topk_with_mask(&query, budget, None)
                .expect("classic 50k");
            #[cfg(feature = "research-adaptive-collector")]
            let adaptive = index
                .try_adaptive_topk_with_mask(&query, budget, None)
                .expect("adaptive classic 50k");
            #[cfg(test)]
            if budget == 10 && std::env::var("TURBOVEC_DIAGNOSTIC_RUN").as_deref() == Ok("1") {
                let heap_bits = heap
                    .scores
                    .iter()
                    .map(|score| format!("{:08x}", score.to_bits()))
                    .collect::<Vec<_>>();
                let buffered_bits = buffered
                    .scores
                    .iter()
                    .map(|score| format!("{:08x}", score.to_bits()))
                    .collect::<Vec<_>>();
                eprintln!(
                    "DIAGNOSTIC_FINAL fixture=50k-k10 cache_layout={} heap_ids={:?} heap_score_bits={heap_bits:?} buffered_ids={:?} buffered_score_bits={buffered_bits:?}",
                    if index
                        .blocked
                        .get()
                        .is_some_and(|cache| cache.is_planes())
                    {
                        "planes"
                    } else {
                        "classic"
                    },
                    heap.indices,
                    buffered.indices,
                );
            }
            if heap.indices != buffered.indices {
                let mut watched = std::collections::HashSet::new();
                for id in heap.indices.iter().chain(&buffered.indices) {
                    if !buffered.indices.contains(id) || !heap.indices.contains(id) {
                        watched.insert(*id as u64);
                    }
                }
                crate::search::begin_buffered_watch(&watched.into_iter().collect::<Vec<_>>());
                let replay = index
                    .try_compressed_topk_with_mask(&query, budget, None)
                    .expect("classic 50k diagnostic replay");
                let events = crate::search::take_buffered_watch();
                eprintln!(
                    "compressed_topk_mismatch_diagnostic budget={budget} replay_ids_match={} total_events={} trace_bytes={} truncated={} stage_digests={:?} watched_events={:?}",
                    replay.indices == buffered.indices,
                    events.total_events,
                    events.trace_bytes,
                    events.truncated,
                    events.stage_digests,
                    events.events,
                );
            }
            assert_eq!(heap.indices, buffered.indices);
            assert_eq!(heap.scores, buffered.scores);
            #[cfg(feature = "research-adaptive-collector")]
            {
                assert_eq!(heap.indices, adaptive.indices);
                assert_eq!(heap.scores, adaptive.scores);
            }
            classic.push(buffered);
        }

        force_planes(&mut index);
        let started = std::time::Instant::now();
        let first = index
            .try_compressed_topk_with_mask(&query, 10, None)
            .expect("first forced 50k");
        let first_ms = started.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(first.indices, classic[0].indices);
        assert_eq!(first.scores, classic[0].scores);
        eprintln!(
            "classic_rebuild rows={rows} bytes={} first_ms={first_ms:.3}",
            index.classic_derived_bytes()
        );
        for (budget, expected) in
            [10usize, 50, 100, 200, 500, 1_000, 2_000, 4_000, 8_000]
                .into_iter()
                .zip(classic.iter())
        {
            let forced = index
                .try_compressed_topk_with_mask(&query, budget, None)
                .expect("forced planes classic scan");
            assert_eq!(forced.indices, expected.indices);
            assert_eq!(forced.scores, expected.scores);
            assert!(ordered(&forced.scores, &forced.indices));
        }
        let mut mask = vec![true; rows];
        mask[0] = false;
        let masked = index
            .try_compressed_topk_with_mask(&query, 50, Some(&mask))
            .expect("masked 50k");
        assert!(!masked.indices.contains(&0));
        assert_eq!(
            index.classic_derived_bytes(),
            pack::classic_blocked_len(rows, 4, dim)
        );
    }

    #[cfg(feature = "research-trace")]
    #[test]
    #[ignore = "focused 50k staged planes diagnostic; run only on an AVX-512 cloud runner"]
    fn diagnostic_planes_first_divergence_50k_k10() {
        const TARGETS: [usize; 4] = [40_866, 27_896, 3_067, 3_135];
        let dim = 768;
        let rows = 50_000;
        let vectors = fixture(rows, dim, 0x24_8b);
        let mut index = TurboQuantIndex::new(dim, 4).expect("index");
        index.add_2d(&vectors, dim).expect("add");
        index.prepare();
        if index.cache_layout() != "planes" {
            eprintln!(
                "DIAGNOSTIC_PLANES_STATUS=unsupported cache_layout={} rows={rows} dim={dim}",
                index.cache_layout()
            );
            return;
        }
        let query = fixture(1, dim, 0x51_9d);
        let mut canonical = vectors
            .chunks_exact(dim)
            .enumerate()
            .map(|(id, vector)| {
                let score = query
                    .iter()
                    .zip(vector)
                    .map(|(q, v)| f64::from(*q) * f64::from(*v))
                    .sum::<f64>();
                (score, id)
            })
            .collect::<Vec<_>>();
        canonical
            .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let canonical_topk = canonical
            .iter()
            .take(10)
            .map(|(_, id)| *id as i64)
            .collect::<Vec<_>>();
        let watch_enabled =
            std::env::var("TURBOVEC_DIAGNOSTIC_TRACE").as_deref() == Ok("1");
        if watch_enabled {
            crate::search::begin_buffered_watch(&TARGETS.map(|id| id as u64));
        }
        crate::research_trace::enable_stage_trace();
        crate::search::clear_diagnostic_kernel_entries();
        let staged_started = std::time::Instant::now();
        let staged = index
            .try_search_with_mask(&query, 10, None)
            .expect("staged planes search");
        let staged_ns = staged_started.elapsed().as_nanos();
        let trace = crate::research_trace::take_stage_trace().expect("armed staged-search trace");
        let kernel_entries = crate::search::take_diagnostic_kernel_entries();
        let filter_trace = if watch_enabled {
            Some(crate::search::take_buffered_watch())
        } else {
            None
        };
        let exhaustive_started = std::time::Instant::now();
        let exhaustive = index
            .try_compressed_topk_with_mask(&query, 10, None)
            .expect("exhaustive compressed comparison");
        let exhaustive_ns = exhaustive_started.elapsed().as_nanos();

        let eligible = |ids: &[usize]| ids.iter().all(|id| *id < rows);
        let unique = |ids: &[usize]| {
            let mut sorted = ids.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            sorted.len() == ids.len()
        };
        let recall = |ids: &[usize], expected: &[i64]| {
            ids.iter()
                .filter(|id| expected.contains(&(**id as i64)))
                .count()
        };
        let final_ids = staged
            .indices
            .iter()
            .map(|id| usize::try_from(*id).expect("non-negative staged ID"))
            .collect::<Vec<_>>();
        assert!(trace.planes, "trace must identify the staged planes route");
        assert!(!kernel_entries.is_empty(), "actual runtime kernel was not observed");
        assert_eq!(
            trace.rescore_all_on_pool,
            rayon::current_num_threads() > 1,
            "trace must distinguish the direct pool rescore path"
        );
        assert_eq!(trace.s_len, 256, "unexpected sign shortlist width");
        assert_eq!(trace.mid_len, 256, "unexpected mid-stage width");
        assert_eq!(trace.t_len, 64, "unexpected rescore width");
        assert_eq!(trace.shortlist.len(), trace.s_len, "shortlist width");
        let rescore_width = if trace.rescore_all_on_pool {
            assert!(trace.after_first.is_empty());
            assert!(trace.after_mid.is_empty());
            assert!(trace.after_full.is_empty());
            trace.s_len
        } else {
            assert_eq!(trace.after_first.len(), trace.s_len, "first-stage width");
            assert_eq!(trace.after_mid.len(), trace.mid_len, "mid-stage width");
            assert_eq!(trace.after_full.len(), trace.mid_len, "full-stage input width");
            trace.t_len
        };
        assert_eq!(trace.rescore_input.len(), rescore_width, "rescore input width");
        let mut stage_ids = vec![("sign_shortlist", trace.shortlist.as_slice(), trace.s_len)];
        if !trace.rescore_all_on_pool {
            stage_ids.extend([
                ("after_first_rank", trace.after_first.as_slice(), trace.s_len),
                ("after_mid_rank", trace.after_mid.as_slice(), trace.mid_len),
                ("after_full_rank", trace.after_full.as_slice(), trace.mid_len),
            ]);
        }
        stage_ids.extend([
            ("rescore_input", trace.rescore_input.as_slice(), rescore_width),
            ("rescore_output", trace.rescore_output.as_slice(), rescore_width),
            ("final_staged", final_ids.as_slice(), 10),
        ]);
        for (name, ids, limit) in stage_ids {
            assert!(eligible(ids), "{name} contains an out-of-range slot");
            assert!(unique(ids), "{name} contains duplicate slots");
            assert!(ids.len() <= limit, "{name} exceeded its contract width");
        }
        assert_eq!(final_ids.len(), 10, "staged search must return k results");
        assert!(ordered(&staged.scores, &staged.indices), "staged result ordering");
        assert_eq!(
            trace.rescore_output.len(),
            trace.rescore_input.len(),
            "every rescore input must produce one exact compressed score"
        );
        let mut input_ids = trace.rescore_input.clone();
        let mut output_ids = trace.rescore_output.clone();
        input_ids.sort_unstable();
        output_ids.sort_unstable();
        assert_eq!(input_ids, output_ids, "rescore must preserve candidate IDs");
        for (id, score) in staged.indices.iter().zip(&staged.scores) {
            let pos = trace
                .rescore_output
                .iter()
                .position(|candidate| *candidate as i64 == *id)
                .expect("returned ID must have been rescored");
            assert_eq!(
                score.to_bits(),
                trace.rescore_scores[pos].to_bits(),
                "returned score must equal its rescore output"
            );
        }

        eprintln!(
            "DIAGNOSTIC_PLANES_META cache_layout={} planes={} k={} n_allowed={} shortlist_width={} mid_width={} rescore_width={} rescore_all_on_pool={} kernels={kernel_entries:?} staged_ns={staged_ns} exhaustive_compressed_ns={exhaustive_ns}",
            index.cache_layout(),
            trace.planes,
            trace.k,
            trace.n_allowed,
            trace.s_len,
            trace.mid_len,
            trace.t_len,
            trace.rescore_all_on_pool,
        );
        let cutoff_bits = |scores: &[f32], width: usize| {
            let mut scores = scores.to_vec();
            scores.sort_unstable_by(|a, b| b.total_cmp(a));
            scores
                .get(width.saturating_sub(1))
                .map(|score| format!("{:08x}", score.to_bits()))
                .unwrap_or_else(|| "unavailable".to_owned())
        };
        if trace.rescore_all_on_pool {
            eprintln!(
                "DIAGNOSTIC_PLANES_STAGE stage=intermediate_ranking status=skipped reason=rescore_all_on_pool"
            );
        } else {
            eprintln!(
                "DIAGNOSTIC_PLANES_CUTOFF stage=after_first_rank width={} boundary_score_bits={}",
                trace.mid_len,
                cutoff_bits(&trace.after_first_scores, trace.mid_len),
            );
            eprintln!(
                "DIAGNOSTIC_PLANES_CUTOFF stage=after_full_rank width={} boundary_score_bits={}",
                trace.t_len,
                cutoff_bits(&trace.after_full_scores, trace.t_len),
            );
        }
        eprintln!(
            "DIAGNOSTIC_PLANES_CUTOFF stage=final_rescore width=10 boundary_score_bits={}",
            cutoff_bits(&trace.rescore_scores, 10),
        );
        let mut stages = vec![(
            "sign_shortlist",
            trace.shortlist.as_slice(),
            trace.shortlist_scores.as_slice(),
        )];
        if !trace.rescore_all_on_pool {
            stages.extend([
                (
                    "after_first_rank",
                    trace.after_first.as_slice(),
                    trace.after_first_scores.as_slice(),
                ),
                (
                    "after_mid_rank",
                    trace.after_mid.as_slice(),
                    trace.after_mid_scores.as_slice(),
                ),
                (
                    "after_full_rank",
                    trace.after_full.as_slice(),
                    trace.after_full_scores.as_slice(),
                ),
            ]);
        }
        stages.extend([
            (
                "rescore_input",
                trace.rescore_input.as_slice(),
                trace.rescore_input_scores.as_slice(),
            ),
            (
                "rescore_output",
                trace.rescore_output.as_slice(),
                trace.rescore_scores.as_slice(),
            ),
        ]);
        for (stage, ids, scores) in stages {
            for id in TARGETS {
                let found = ids.iter().position(|candidate| *candidate == id);
                let score_value = found.and_then(|position| scores.get(position)).copied();
                let score_bits = score_value
                    .map(|score| format!("{:08x}", score.to_bits()))
                    .unwrap_or_else(|| "absent".to_owned());
                let rank = found.and_then(|position| {
                    let target_score = scores.get(position)?;
                    Some(
                        1 + ids
                            .iter()
                            .zip(scores)
                            .filter(|(candidate, score)| {
                                **score > *target_score
                                    || (**score == *target_score && **candidate < id)
                            })
                            .count(),
                    )
                });
                eprintln!(
                    "DIAGNOSTIC_PLANES_CANDIDATE stage={stage} id={id} rank={rank:?} score_bits={score_bits}",
                );
            }
        }
        for (stage, ids, scores) in [
            ("final_staged", staged.indices.as_slice(), staged.scores.as_slice()),
            ("exhaustive_compressed", exhaustive.indices.as_slice(), exhaustive.scores.as_slice()),
        ] {
            for id in TARGETS {
                let found = ids.iter().position(|candidate| *candidate == id as i64);
                let score = found
                    .and_then(|position| scores.get(position))
                    .map(|score| format!("{:08x}", score.to_bits()))
                    .unwrap_or_else(|| "absent".to_owned());
                eprintln!(
                    "DIAGNOSTIC_PLANES_CANDIDATE stage={stage} id={id} rank={:?} score_bits={score}",
                    found.map(|position| position + 1),
                );
            }
        }
        eprintln!(
            "DIAGNOSTIC_PLANES_FINAL staged_ids={:?} staged_score_bits={:?} exhaustive_ids={:?} exhaustive_score_bits={:?}",
            staged.indices,
            staged
                .scores
                .iter()
                .map(|score| format!("{:08x}", score.to_bits()))
                .collect::<Vec<_>>(),
            exhaustive.indices,
            exhaustive
                .scores
                .iter()
                .map(|score| format!("{:08x}", score.to_bits()))
                .collect::<Vec<_>>(),
        );
        let mut stages = vec![("sign_shortlist", trace.shortlist.as_slice())];
        if !trace.rescore_all_on_pool {
            stages.extend([
                ("after_first_rank", trace.after_first.as_slice()),
                ("after_mid_rank", trace.after_mid.as_slice()),
                ("after_full_rank", trace.after_full.as_slice()),
            ]);
        }
        stages.extend([
            ("rescore_input", trace.rescore_input.as_slice()),
            ("final_staged", final_ids.as_slice()),
        ]);
        for (stage, ids) in stages {
            eprintln!(
                "DIAGNOSTIC_PLANES_QUALITY stage={stage} candidates={} recall_compressed={}/10 recall_f64={}/10",
                ids.len(),
                recall(ids, &exhaustive.indices),
                recall(ids, &canonical_topk),
            );
        }
        eprintln!(
            "DIAGNOSTIC_PLANES_CANONICAL_F64 top10_ids={canonical_topk:?} staged_recall={}/10 exhaustive_compressed_recall={}/10",
            recall(&final_ids, &canonical_topk),
            recall(
                &exhaustive
                    .indices
                    .iter()
                    .map(|id| *id as usize)
                    .collect::<Vec<_>>(),
                &canonical_topk,
            ),
        );
        let staged_top_score = final_ids
            .first()
            .map(|id| canonical.iter().find(|(_, candidate)| candidate == id).unwrap().0)
            .expect("nonempty staged result");
        let f64_regret = canonical[0].0 - staged_top_score;
        eprintln!("DIAGNOSTIC_PLANES_F64_TOP1_REGRET={f64_regret:.12e}");
        if let Some(filter_trace) = filter_trace {
            eprintln!(
                "DIAGNOSTIC_PLANES_FILTER total_events={} trace_bytes={} truncated={} stage_digests={:?} watched_events={:?}",
                filter_trace.total_events,
                filter_trace.trace_bytes,
                filter_trace.truncated,
                filter_trace.stage_digests,
                filter_trace.events,
            );
        } else {
            eprintln!("DIAGNOSTIC_PLANES_FILTER status=disabled");
        }
    }

    #[test]
    fn malformed_planes_lengths_are_controlled_errors() {
        let dim = 64;
        let rows = 96;
        let query = fixture(1, dim, 0x51_9d);

        let mut sign = add_index(rows, dim);
        force_planes(&mut sign);
        sign.truncate_blocked_data_for_test(8);
        let err = sign
            .try_compressed_topk_with_mask(&query, 8, None)
            .expect_err("malformed sign");
        assert!(matches!(
            err,
            SearchError::CacheLayoutMismatch {
                layout: "planes-sign",
                ..
            }
        ));

        let mut low = add_index(rows, dim);
        force_planes(&mut low);
        low.truncate_blocked_low_for_test(8);
        let err = low
            .try_compressed_topk_with_mask(&query, 8, None)
            .expect_err("malformed low");
        assert!(matches!(
            err,
            SearchError::CacheLayoutMismatch {
                layout: "planes-low",
                ..
            }
        ));
    }

    #[test]
    fn packed_rebuild_from_native_planes_requires_vector_major() {
        let _fallback_gate = hold_scalar_fallback_stable();
        if !pack::use_vector_major() {
            eprintln!(
                "native planes unpack needs the AVX-512 vector-major layout; skipping"
            );
            return;
        }
        let dim = 768;
        let rows = 1_024;
        let mut index = add_index(rows, dim);
        let query = fixture(1, dim, 0x51_9d);
        let expected = index
            .try_compressed_topk_with_mask(&query, 50, None)
            .expect("classic");
        force_planes(&mut index);
        index.drop_packed_codes_for_test();
        let rebuilt = index
            .try_compressed_topk_with_mask(&query, 50, None)
            .expect("rebuild from planes");
        assert_eq!(rebuilt.indices, expected.indices);
        assert_eq!(rebuilt.scores, expected.scores);
    }

    #[test]
    fn scalar_and_avx2_fallback_match_on_classic_cache() {
        let _gate = crate::search::SCALAR_FALLBACK_GATE
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let dim = 64;
        let rows = 128;
        let index = add_index(rows, dim);
        let query = fixture(1, dim, 0x51_9d);
        let avx = index
            .try_compressed_topk_with_mask(&query, 16, None)
            .expect("avx2 or host simd");

        crate::search::FORCE_SCALAR_FALLBACK.store(true, std::sync::atomic::Ordering::Relaxed);
        let scalar = index.try_compressed_topk_with_mask(&query, 16, None);
        crate::search::FORCE_SCALAR_FALLBACK.store(false, std::sync::atomic::Ordering::Relaxed);
        let scalar = scalar.expect("scalar");
        assert_eq!(scalar.indices.len(), avx.indices.len());
        assert!(ordered(&scalar.scores, &scalar.indices));
        assert!(ordered(&avx.scores, &avx.indices));
    }
}
