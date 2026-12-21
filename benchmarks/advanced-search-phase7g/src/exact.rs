//! Isolated exact-refinement helpers for Phase 7G research.
//!
//! Authoritative scores use the same sequential `f64` accumulation as
//! `vectorforge::dot`. An AVX2 `f64` scorer is experimental and is
//! never used as the reported exact score unless a caller asks for it
//! after independent validation.

use vectorforge::{Collection, Hit};

pub const K: usize = 10;

pub struct ExactWorkspace {
    pub order: Vec<usize>,
    pub scored: Vec<(u64, f64)>,
}

impl ExactWorkspace {
    pub fn new() -> Self {
        Self {
            order: Vec::new(),
            scored: Vec::new(),
        }
    }
}

pub fn sequential_dot(query: &[f32], row: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for (&left, &right) in query.iter().zip(row.iter()) {
        sum += f64::from(left) * f64::from(right);
    }
    sum
}

pub fn avx2_f64_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Widen `f32` pairs to `f64` and accumulate. This is not the
/// authoritative score. Callers must compare it with [`sequential_dot`].
pub fn avx2_dot(query: &[f32], row: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_f64_available() && query.len() == row.len() {
            return unsafe { avx2_dot_unchecked(query, row) };
        }
    }
    sequential_dot(query, row)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_dot_unchecked(query: &[f32], row: &[f32]) -> f64 {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_castpd256_pd128, _mm256_cvtps_pd, _mm256_extractf128_pd,
        _mm256_mul_pd, _mm256_setzero_pd, _mm_add_pd, _mm_cvtsd_f64, _mm_loadu_ps, _mm_shuffle_pd,
    };

    unsafe {
        let n = query.len();
        let mut i = 0usize;
        let mut acc = _mm256_setzero_pd();
        while i + 4 <= n {
            let q = _mm256_cvtps_pd(_mm_loadu_ps(query.as_ptr().add(i)));
            let r = _mm256_cvtps_pd(_mm_loadu_ps(row.as_ptr().add(i)));
            acc = _mm256_add_pd(acc, _mm256_mul_pd(q, r));
            i += 4;
        }
        let hi = _mm256_extractf128_pd(acc, 1);
        let lo = _mm256_castpd256_pd128(acc);
        let pair = _mm_add_pd(lo, hi);
        let swapped = _mm_shuffle_pd(pair, pair, 0b01);
        let mut sum = _mm_cvtsd_f64(_mm_add_pd(pair, swapped));
        while i < n {
            sum += f64::from(query[i]) * f64::from(row[i]);
            i += 1;
        }
        sum
    }
}

fn keep_top(scored: &mut Vec<(u64, f64)>, k: usize) {
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scored.truncate(k.min(scored.len()));
}

pub fn refine_collection(
    collection: &Collection,
    query: &[f32],
    candidates: &[usize],
    workspace: &mut ExactWorkspace,
    locality: bool,
    simd: bool,
) -> Vec<Hit> {
    workspace.order.clear();
    workspace.order.extend_from_slice(candidates);
    if locality {
        workspace.order.sort_unstable();
        workspace.order.dedup();
    }
    workspace.scored.clear();
    workspace.scored.reserve(workspace.order.len());
    for &slot in &workspace.order {
        let Some(row) = collection.row_at(slot) else {
            continue;
        };
        let score = if simd {
            avx2_dot(query, row)
        } else {
            sequential_dot(query, row)
        };
        workspace.scored.push((slot as u64, score));
    }
    keep_top(&mut workspace.scored, K);
    workspace
        .scored
        .iter()
        .map(|&(id, score)| Hit { id, score })
        .collect()
}

pub fn refine_vectors(
    query: &[f32],
    rows: &[(u64, &[f32])],
    workspace: &mut ExactWorkspace,
    simd: bool,
) -> Vec<Hit> {
    workspace.scored.clear();
    workspace.scored.reserve(rows.len());
    for &(id, row) in rows {
        let score = if simd {
            avx2_dot(query, row)
        } else {
            sequential_dot(query, row)
        };
        workspace.scored.push((id, score));
    }
    keep_top(&mut workspace.scored, K);
    workspace
        .scored
        .iter()
        .map(|&(id, score)| Hit { id, score })
        .collect()
}

pub fn retrieve_rows<'a>(
    collection: &'a Collection,
    candidates: &[usize],
    locality: bool,
    order: &mut Vec<usize>,
) -> Vec<(u64, &'a [f32])> {
    order.clear();
    order.extend_from_slice(candidates);
    if locality {
        order.sort_unstable();
        order.dedup();
    }
    let mut rows = Vec::with_capacity(order.len());
    for &slot in order.iter() {
        if let Some(row) = collection.row_at(slot) {
            rows.push((slot as u64, row));
        }
    }
    rows
}

pub fn score_rows(query: &[f32], rows: &[(u64, &[f32])], scored: &mut Vec<(u64, f64)>, simd: bool) {
    scored.clear();
    scored.reserve(rows.len());
    for &(id, row) in rows {
        let score = if simd {
            avx2_dot(query, row)
        } else {
            sequential_dot(query, row)
        };
        scored.push((id, score));
    }
}

pub fn rank_scored(scored: &mut Vec<(u64, f64)>) -> Vec<Hit> {
    keep_top(scored, K);
    scored
        .iter()
        .map(|&(id, score)| Hit { id, score })
        .collect()
}

pub fn max_score_gap(left: &[(u64, f64)], right: &[(u64, f64)]) -> f64 {
    let mut max = 0.0f64;
    for &(id, score) in left {
        if let Some((_, other)) = right.iter().find(|(candidate, _)| *candidate == id) {
            max = max.max((score - other).abs());
        } else {
            return f64::INFINITY;
        }
    }
    max
}

pub fn max_abs_diff(left: &[Hit], right: &[Hit]) -> f64 {
    let mut max = 0.0f64;
    for hit in left {
        if let Some(other) = right.iter().find(|candidate| candidate.id == hit.id) {
            max = max.max((hit.score - other.score).abs());
        } else {
            return f64::INFINITY;
        }
    }
    max
}

pub fn same_ids(left: &[Hit], right: &[Hit]) -> bool {
    left.len() == right.len() && left.iter().zip(right.iter()).all(|(a, b)| a.id == b.id)
}

pub fn same_id_score_bits(left: &[Hit], right: &[Hit]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right.iter())
            .all(|(a, b)| a.id == b.id && a.score.to_bits() == b.score.to_bits())
}

/// Sum of absolute widened products. `None` means a non-finite input or sum.
pub fn abs_product_sum(query: &[f32], row: &[f32]) -> Option<f64> {
    if query.len() != row.len() {
        return None;
    }
    let mut sum = 0.0f64;
    for (&left, &right) in query.iter().zip(row.iter()) {
        let product = f64::from(left) * f64::from(right);
        if !product.is_finite() {
            return None;
        }
        sum += product.abs();
        if !sum.is_finite() {
            return None;
        }
    }
    Some(sum)
}

/// Conservative absolute bound for one `f64` accumulation of `n` exact
/// `f32` products. The `4n` operation count covers sequential addition
/// and the AVX2 four-lane association used by [`avx2_dot`]. A non-finite
/// result means the bound cannot be used.
pub fn accumulation_bound(n: usize, abs_sum: f64) -> f64 {
    if n == 0 || !abs_sum.is_finite() || abs_sum < 0.0 {
        return f64::INFINITY;
    }
    let unit = f64::EPSILON / 2.0;
    let ops = 4.0 * n as f64;
    if ops * unit >= 1.0 {
        return f64::INFINITY;
    }
    let gamma = ops * unit / (1.0 - ops * unit);
    let bound = gamma * abs_sum;
    if bound.is_finite() {
        bound
    } else {
        f64::INFINITY
    }
}

/// Keep every candidate whose score interval can still reach the current
/// top-`k` boundary. `None` means the bound is unusable and the caller
/// must score every candidate with the canonical sequential sum.
pub fn overlapping_top_k(
    ids: &[u64],
    estimates: &[f64],
    bounds: &[f64],
    k: usize,
) -> Option<Vec<usize>> {
    if ids.len() != estimates.len() || ids.len() != bounds.len() || k == 0 {
        return None;
    }
    if estimates.iter().any(|score| !score.is_finite())
        || bounds
            .iter()
            .any(|bound| !bound.is_finite() || *bound < 0.0)
    {
        return None;
    }
    let n = ids.len();
    if n <= k {
        return Some((0..n).collect());
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&left, &right| {
        let left_low = estimates[left] - bounds[left];
        let right_low = estimates[right] - bounds[right];
        right_low
            .total_cmp(&left_low)
            .then(ids[left].cmp(&ids[right]))
    });
    let kth = order[k - 1];
    let threshold = estimates[kth] - bounds[kth];
    let mut keep = Vec::new();
    for i in 0..n {
        if estimates[i] + bounds[i] >= threshold {
            keep.push(i);
        }
    }
    Some(keep)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_keeps_a_near_tie_inside_the_bound() {
        let ids = [1_u64, 2, 3];
        let estimates = [1.0, 1.0 - 1e-15, 0.5];
        let bounds = [1e-12, 1e-12, 1e-12];
        let keep = overlapping_top_k(&ids, &estimates, &bounds, 1).expect("bound");
        assert!(keep.contains(&0));
        assert!(keep.contains(&1));
        assert!(!keep.contains(&2));
    }

    #[test]
    fn overlapping_rejects_a_non_finite_bound() {
        let ids = [1_u64, 2];
        let estimates = [1.0, 0.5];
        let bounds = [f64::INFINITY, 0.0];
        assert!(overlapping_top_k(&ids, &estimates, &bounds, 1).is_none());
    }

    #[test]
    fn accumulation_bound_grows_with_cancellation_mass() {
        let tight = accumulation_bound(768, 10.0);
        let loose = accumulation_bound(768, 1_000.0);
        assert!(tight.is_finite() && loose.is_finite());
        assert!(loose > tight);
    }
}
