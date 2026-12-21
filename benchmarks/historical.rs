//! Sizes and sample plans for the historical-retrieval benchmark.
//!
//! Logical byte counts are the bytes a full-segment check or a direct read
//! is specified to touch. They are not disk transactions. Direct lookup does
//! not prove the rest of the segment.

use crate::rng::SplitMix64;

/// `52 + objects * (32 + 4 * dimension)`. Header, objects, and trailer.
pub fn full_segment_bytes(objects: u64, dimension: u64) -> Option<u64> {
    let stride = dimension.checked_mul(4)?.checked_add(32)?;
    let table = objects.checked_mul(stride)?;
    table.checked_add(52)
}

/// `20 + 32 + 4 * dimension`. Header plus one object record.
pub fn direct_lookup_bytes(dimension: u64) -> Option<u64> {
    dimension.checked_mul(4)?.checked_add(52)
}

/// How many whole-segment `get` calls a timing run may make.
/// Large segments stay at a few calls so the run can finish.
pub fn full_get_samples(objects: usize) -> usize {
    if objects <= 1_000 {
        30
    } else if objects <= 10_000 {
        8
    } else {
        3
    }
}

pub fn direct_lookup_samples() -> usize {
    64
}

/// Deterministic indexes in `0..objects`. The stream is SplitMix64.
pub fn sample_indexes(seed: u64, objects: usize, count: usize) -> Vec<usize> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(count);
    if objects == 0 {
        return out;
    }
    let width = objects as u64;
    for _ in 0..count {
        let mut draw = rng.next_u64();
        let limit = u64::MAX - (u64::MAX % width);
        while draw >= limit {
            draw = rng.next_u64();
        }
        out.push((draw % width) as usize);
    }
    out
}

pub fn lookup_shapes(smoke: bool) -> Vec<(usize, usize)> {
    if smoke {
        vec![(32, 4)]
    } else {
        vec![
            (100, 128),
            (1_000, 128),
            (10_000, 128),
            (50_000, 128),
            (100, 768),
            (1_000, 768),
            (10_000, 768),
            (50_000, 768),
        ]
    }
}
