//! Shared deterministic generator for VectorForge benchmarks.
//!
//! Vectors come from SplitMix64. The seed is [`SEED`]. Each step adds
//! `0x9E3779B97F4A7C15`, then applies the SplitMix64 mixer. The low 24 bits of
//! each output become a value in `[-1, 1]`.

pub const SEED: u64 = 0x5646_3034_0000_0001;

pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D049BB133111EB);
        mixed ^ (mixed >> 31)
    }

    /// Map 24 bits onto `[-1, 1]`. This is not a full-precision uniform `f32`.
    pub fn next_unit(&mut self) -> f32 {
        let unit = (self.next_u64() >> 40) as u32;
        (unit as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

pub fn repair_zero_norm(row: &mut [f32]) {
    let mut sum_of_squares = 0.0f64;
    for component in row.iter() {
        let widened = f64::from(*component);
        sum_of_squares += widened * widened;
    }
    if sum_of_squares == 0.0 {
        row[0] = 1.0;
    }
}

/// Nearest-rank percentile. `percent` is 1..=100.
/// Index is `ceil(percent / 100 * len) - 1` after an ascending sort.
/// With fewer than 100 samples, p99 is only the upper end of that sample.
pub fn percentile(samples: &[u128], percent: u8) -> Result<u128, String> {
    if samples.is_empty() {
        return Err("percentile needs at least one sample".to_string());
    }
    if !(1..=100).contains(&percent) {
        return Err("percent must be from 1 to 100".to_string());
    }
    let mut ordered = samples.to_vec();
    ordered.sort_unstable();
    let rank = (percent as usize)
        .checked_mul(ordered.len())
        .ok_or("percentile rank overflow")?
        .div_ceil(100);
    let index = rank.saturating_sub(1).min(ordered.len() - 1);
    Ok(ordered[index])
}
