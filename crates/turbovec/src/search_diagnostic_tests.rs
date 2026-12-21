//! Test-only independent score references for the x86 search investigation.
//! These tests do not change production dispatch or result handling.

use crate::{search::DiagnosticKernel, TurboQuantIndex};

#[derive(Clone)]
struct LutReference {
    tables: Vec<u8>,
    scale: f32,
    bias: f32,
}

fn canonical_f64(query: &[f32], vector: &[f32]) -> f64 {
    query
        .iter()
        .zip(vector)
        .fold(0.0f64, |sum, (&q, &v)| sum + f64::from(q) * f64::from(v))
}

/// Decode the persisted per-row bit planes without using `pack` helpers.
fn packed_code(index: &TurboQuantIndex, slot: usize, dimension: usize) -> u8 {
    let dim = index.dim.expect("diagnostic fixture has a dimension");
    let bits = index.bit_width;
    let plane_bytes = dim / 8;
    let row = &index.packed_codes()[slot * bits * plane_bytes..(slot + 1) * bits * plane_bytes];
    let bit = 7 - dimension % 8;
    (0..bits).fold(0u8, |code, plane| {
        code | (((row[plane * plane_bytes + dimension / 8] >> bit) & 1) << plane)
    })
}

fn transformed_query(index: &TurboQuantIndex, query: &[f32]) -> (Vec<f32>, f32) {
    let dim = index.dim.expect("diagnostic fixture has a dimension");
    let rotation = index
        .rotation
        .get_or_init(|| crate::rotation::Rotation::new(dim));
    let mut rotated = query.to_vec();
    rotation.apply(&mut rotated);
    if index.tqplus_shift.is_empty() {
        return (rotated, 0.0);
    }
    let mut bias = 0.0f64;
    for (d, value) in rotated.iter_mut().enumerate() {
        bias -= f64::from(*value) * f64::from(index.tqplus_shift[d]);
        *value /= index.tqplus_scale[d];
    }
    (rotated, bias as f32)
}

/// Rebuild the 4-bit sub-table quantizer in test code. Entries use the same
/// specified half-away-from-zero rounding as the stored byte contract.
fn lut_reference(q: &[f32], centroids: &[f32], tq_bias: f32) -> LutReference {
    let groups = q.len() / 2;
    let mut values = vec![0.0f32; groups * 32];
    let mut mins = vec![0.0f32; groups * 2];
    let mut max_span = 0.0f32;
    let mut bias = 0.0f32;
    for group in 0..groups {
        for code in 0..16 {
            values[group * 32 + code] = q[group * 2] * centroids[code];
            values[group * 32 + 16 + code] = q[group * 2 + 1] * centroids[code];
        }
        let low = &values[group * 32..group * 32 + 16];
        let high = &values[group * 32 + 16..group * 32 + 32];
        let low_min = low.iter().copied().fold(f32::MAX, f32::min);
        let low_max = low.iter().copied().fold(f32::MIN, f32::max);
        let high_min = high.iter().copied().fold(f32::MAX, f32::min);
        let high_max = high.iter().copied().fold(f32::MIN, f32::max);
        mins[group * 2] = low_min;
        mins[group * 2 + 1] = high_min;
        bias += low_min + high_min;
        max_span = max_span.max(low_max - low_min).max(high_max - high_min);
    }
    let scale = if max_span > 0.0 {
        max_span / 127.0
    } else {
        1.0
    };
    let (scale, inverse) = if scale >= f32::MIN_POSITIVE {
        (scale, 1.0 / scale)
    } else {
        (1.0, 1.0)
    };
    let tables = values
        .iter()
        .enumerate()
        .map(|(i, value)| {
            let min = mins[i / 16];
            (((*value - min) * inverse).round().clamp(0.0, 127.0)) as u8
        })
        .collect();
    LutReference {
        tables,
        scale,
        bias: bias + tq_bias,
    }
}

fn score_lut_scalar(codes: &[u8], row_scale: f32, lut: &LutReference) -> f32 {
    let mut score = lut.bias;
    for (group, pair) in codes.chunks_exact(2).enumerate() {
        score += lut.scale * f32::from(lut.tables[group * 32 + usize::from(pair[0])]);
        score += lut.scale * f32::from(lut.tables[group * 32 + 16 + usize::from(pair[1])]);
    }
    score * row_scale
}

/// AVX2/AVX-512BW contract: accumulate nonnegative u8 LUT values in groups
/// of FLUSH_EVERY byte-groups, convert each integer batch once, FMA it into
/// the f32 running score, then multiply the stored row scale.
fn score_lut_simd(codes: &[u8], row_scale: f32, lut: &LutReference) -> f32 {
    let mut score = lut.bias;
    for (batch_index, batch) in codes.chunks(FLUSH_EVERY * 2).enumerate() {
        let sum: u32 = batch
            .chunks_exact(2)
            .enumerate()
            .map(|(local, pair)| {
                let group = batch_index * FLUSH_EVERY + local;
                u32::from(lut.tables[group * 32 + usize::from(pair[0])])
                    + u32::from(lut.tables[group * 32 + 16 + usize::from(pair[1])])
            })
            .sum();
        score = lut.scale.mul_add(sum as f32, score);
    }
    score * row_scale
}

/// VNNI permute-dot contract: query and centroid levels are independently
/// quantized to signed i8, the unsigned +128 centroid bias is cancelled by
/// the signed accumulator seed, then one integer-to-f32 conversion and FMA
/// are followed by the per-row scale multiply.
fn score_vnni(codes: &[u8], q: &[f32], centroids: &[f32], bias: f32, row_scale: f32) -> f32 {
    let cmax = centroids.iter().fold(0.0f32, |m, c| m.max(c.abs()));
    let cs = if cmax > 0.0 { cmax / 127.0 } else { 1.0 };
    let levels: Vec<i8> = centroids
        .iter()
        .map(|c| (c / cs).round().clamp(-127.0, 127.0) as i8)
        .collect();
    let qmax = q.iter().fold(0.0f32, |m, value| m.max(value.abs()));
    let qs = qmax / 127.0;
    let (qs, inv_qs) = if qs >= f32::MIN_POSITIVE {
        (qs, 1.0 / qs)
    } else {
        (1.0, 1.0)
    };
    let weights: Vec<i8> = q
        .iter()
        .map(|value| (value * inv_qs).round().clamp(-127.0, 127.0) as i8)
        .collect();
    let mut unsigned_dot = 0i64;
    let mut weight_sum = 0i64;
    let mut signed_dot = 0i64;
    for (&code, &weight) in codes.iter().zip(&weights) {
        let level = levels[usize::from(code)];
        unsigned_dot += i64::from((i16::from(level) + 128) as u8) * i64::from(weight);
        weight_sum += i64::from(weight);
        signed_dot += i64::from(level) * i64::from(weight);
    }
    let corrected = unsigned_dot - 128 * weight_sum;
    assert_eq!(corrected, signed_dot, "VNNI unsigned-bias cancellation");
    let accumulator =
        i32::try_from(corrected).expect("supported dimension fits VNNI i32 accumulator");
    (accumulator as f32).mul_add(cs * qs, bias) * row_scale
}

fn fnv_stream_digest<I>(scores: I) -> u64
where
    I: IntoIterator<Item = (usize, u64)>,
{
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    for (slot, bits) in scores {
        for byte in (slot as u64)
            .to_le_bytes()
            .into_iter()
            .chain(bits.to_le_bytes())
        {
            digest ^= u64::from(byte);
            digest = digest.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    digest
}

const FLUSH_EVERY: usize = 256;

#[test]
fn diagnostic_kernel_capability_status() {
    let mode = crate::search::diagnostic_kernel();
    let cache_layout = if crate::pack::use_vector_major() {
        "vector-major"
    } else {
        "classic"
    };
    match crate::search::diagnostic_kernel_capability() {
        Ok(()) => eprintln!(
            "DIAGNOSTIC_KERNEL_STATUS=supported mode={mode:?} cache_layout={cache_layout}"
        ),
        Err(reason) => {
            eprintln!(
                "DIAGNOSTIC_KERNEL_STATUS=unsupported mode={mode:?} cache_layout={cache_layout} reason={reason}"
            )
        }
    }
}

#[test]
fn hand_calculated_lut_contracts_match_their_rounding_sequences() {
    let lut = LutReference {
        tables: (0..32).collect(),
        scale: 0.5,
        bias: -2.0,
    };
    let codes = [3, 4];
    let scalar = score_lut_scalar(&codes, 2.0, &lut);
    let simd = score_lut_simd(&codes, 2.0, &lut);
    assert_eq!(
        scalar.to_bits(),
        (-2.0f32 + 0.5 * 3.0 + 0.5 * 20.0)
            .mul_add(2.0, 0.0)
            .to_bits()
    );
    assert_eq!(simd.to_bits(), 19.0f32.to_bits());
}

#[test]
fn hand_calculated_vnni_bias_and_canonical_scores_match() {
    let q = [1.0f32, -1.0];
    let vector = [1.0f32, -1.0];
    let centroids: Vec<f32> = (0..16)
        .map(|code| -1.0 + 2.0 * code as f32 / 15.0)
        .collect();
    let score = score_vnni(&[15, 0], &q, &centroids, 0.0, 1.0);
    let expected = 32_258.0f32.mul_add((1.0f32 / 127.0) * (1.0f32 / 127.0), 0.0);
    assert_eq!(canonical_f64(&q, &vector), 2.0);
    assert_eq!(score.to_bits(), expected.to_bits());
}

#[test]
fn diagnostic_kernel_selection_reports_the_entered_kernel_on_small_fixture() {
    let _fallback_gate = crate::search::SCALAR_FALLBACK_GATE
        .read()
        .unwrap_or_else(|e| e.into_inner());
    let mode = crate::search::diagnostic_kernel();
    if let Err(reason) = crate::search::diagnostic_kernel_capability() {
        eprintln!("DIAGNOSTIC_KERNEL_SMOKE=unsupported mode={mode:?} reason={reason}");
        return;
    }
    let vectors = fixture(64, 8, 0x19);
    let query = fixture(1, 8, 0x29);
    let mut index = TurboQuantIndex::new(8, 4).expect("small index");
    index.add_2d(&vectors, 8).expect("small rows");
    index.prepare();
    crate::search::clear_diagnostic_kernel_entries();
    let results = index.search(&query, 8);
    let entered = crate::search::take_diagnostic_kernel_entries();
    assert_eq!(results.indices.len(), 8);
    assert!(
        !entered.is_empty(),
        "requested kernel was not observed at entry"
    );
    let matches = match mode {
        DiagnosticKernel::Scalar => entered.contains(&"scalar-lut"),
        DiagnosticKernel::Avx2 => entered.contains(&"avx2-lut"),
        DiagnosticKernel::Avx512 => entered.contains(&"avx512bw-lut"),
        DiagnosticKernel::Vnni => entered.iter().any(|name| name.starts_with("avx512-vnni")),
        DiagnosticKernel::Auto => true,
    };
    assert!(matches, "requested={mode:?} actual={entered:?}");
    eprintln!("DIAGNOSTIC_KERNEL_SMOKE=supported mode={mode:?} actual={entered:?}");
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

fn compare_full_fixture(rows: usize, dim: usize, vector_seed: u64, query_seed: u64) {
    let _fallback_gate = crate::search::SCALAR_FALLBACK_GATE
        .read()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(crate::search::diagnostic_kernel_capability(), Ok(()));
    let vectors = fixture(rows, dim, vector_seed);
    let query = fixture(1, dim, query_seed);
    let mut index = TurboQuantIndex::new(dim, 4).expect("index");
    index.add_2d(&vectors, dim).expect("fixture rows");
    index.prepare();

    let (q, tq_bias) = transformed_query(&index, &query);
    let centroids = index.centroids.get().expect("prepared centroids");
    let lut = lut_reference(&q, centroids, tq_bias);
    let mode = crate::search::diagnostic_kernel();
    let cache_layout = if crate::pack::use_vector_major() {
        "vector-major"
    } else {
        "classic"
    };
    let mut expected_by_slot = Vec::with_capacity(rows);
    for slot in 0..rows {
        let codes: Vec<u8> = (0..dim).map(|d| packed_code(&index, slot, d)).collect();
        let score = match mode {
            DiagnosticKernel::Scalar => score_lut_scalar(&codes, index.scales[slot], &lut),
            DiagnosticKernel::Avx2 | DiagnosticKernel::Avx512 => {
                score_lut_simd(&codes, index.scales[slot], &lut)
            }
            DiagnosticKernel::Vnni => {
                score_vnni(&codes, &q, centroids, tq_bias, index.scales[slot])
            }
            DiagnosticKernel::Auto => match crate::pack::use_vector_major() {
                true => score_vnni(&codes, &q, centroids, tq_bias, index.scales[slot]),
                false => score_lut_simd(&codes, index.scales[slot], &lut),
            },
        };
        expected_by_slot.push(score);
    }

    let canonical = (0..rows)
        .map(|slot| canonical_f64(&query, &vectors[slot * dim..(slot + 1) * dim]))
        .collect::<Vec<_>>();
    let result = index.search(&query, rows);
    let mut actual_by_slot = vec![f32::NAN; rows];
    for (&id, &score) in result.indices.iter().zip(&result.scores) {
        let slot = usize::try_from(id).expect("fixture IDs are nonnegative");
        actual_by_slot[slot] = score;
    }
    assert!(
        actual_by_slot.iter().all(|score| !score.is_nan()),
        "full search omitted a fixture row"
    );

    let mismatches: Vec<String> = (0..rows)
        .filter(|&slot| actual_by_slot[slot].to_bits() != expected_by_slot[slot].to_bits())
        .take(128)
        .map(|slot| {
            format!(
                "slot={slot} expected_bits={:08x} actual_bits={:08x} expected={} actual={}",
                expected_by_slot[slot].to_bits(),
                actual_by_slot[slot].to_bits(),
                expected_by_slot[slot],
                actual_by_slot[slot]
            )
        })
        .collect();
    let mismatch_count = (0..rows)
        .filter(|&slot| actual_by_slot[slot].to_bits() != expected_by_slot[slot].to_bits())
        .count();
    let max_abs_error = canonical
        .iter()
        .zip(&actual_by_slot)
        .map(|(exact, approx)| (exact - f64::from(*approx)).abs())
        .fold(0.0f64, f64::max);
    let rmse = (canonical
        .iter()
        .zip(&actual_by_slot)
        .map(|(exact, approx)| (exact - f64::from(*approx)).powi(2))
        .sum::<f64>()
        / rows as f64)
        .sqrt();
    let mut canonical_order: Vec<usize> = (0..rows).collect();
    canonical_order.sort_unstable_by(|&a, &b| {
        canonical[b]
            .total_cmp(&canonical[a])
            .then_with(|| a.cmp(&b))
    });
    let mut compressed_order: Vec<usize> = (0..rows).collect();
    compressed_order.sort_unstable_by(|&a, &b| {
        actual_by_slot[b]
            .total_cmp(&actual_by_slot[a])
            .then_with(|| a.cmp(&b))
    });
    let canonical_top10 = &canonical_order[..10.min(rows)];
    let compressed_top10 = &compressed_order[..10.min(rows)];
    let canonical_top10_hits = canonical_top10
        .iter()
        .filter(|slot| compressed_top10.contains(slot))
        .count();
    crate::search::clear_diagnostic_kernel_entries();
    let _ = index.search(&query, 10);
    let entered = crate::search::take_diagnostic_kernel_entries();
    assert!(!entered.is_empty(), "no actual kernel entry was observed");
    eprintln!(
        "diagnostic_scores rows={rows} dim={dim} mode={mode:?} cache_layout={cache_layout} rayon_threads={} canonical_f64_stream_digest={:016x} reference_compressed_stream_digest={:016x} simd_score_stream_digest={:016x} score_mismatches={mismatch_count} max_abs_error={max_abs_error:.9e} rmse={rmse:.9e} canonical_top10={canonical_top10:?} compressed_top10={compressed_top10:?} canonical_top10_hits={canonical_top10_hits} first_mismatches={mismatches:?} actual_kernels={entered:?}",
        rayon::current_num_threads(),
        fnv_stream_digest(canonical.iter().enumerate().map(|(i, score)| (i, score.to_bits()))),
        fnv_stream_digest(
            expected_by_slot
                .iter()
                .enumerate()
                .map(|(i, score)| (i, u64::from(score.to_bits())))
        ),
        fnv_stream_digest(
            actual_by_slot
                .iter()
                .enumerate()
                .map(|(i, score)| (i, u64::from(score.to_bits())))
        ),
    );
    assert!(
        mismatch_count == 0,
        "kernel score mismatch mode={mode:?}; first mismatches={mismatches:?}"
    );
}

#[test]
fn diagnostic_score_references_match_small_deterministic_fixture() {
    compare_full_fixture(64, 8, 0x31, 0x41);
}

#[test]
fn diagnostic_scores_50k_x_768_match_the_selected_kernel_contract() {
    compare_full_fixture(50_000, 768, 0x24_8b, 0x51_9d);
}

#[test]
fn diagnostic_scores_16384_x_8_match_the_selected_kernel_contract() {
    compare_full_fixture(16_384, 8, 0x66, 0x57);
}
