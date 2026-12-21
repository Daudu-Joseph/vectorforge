//! Isolated 4-bit int16 scorer. Production TurboVec is unchanged.
//!
//! Accumulator bound: each product of two `i16` values is at most
//! `32767 * 32767 = 1_073_676_289`. For dimension `d`,
//! `|dot| <= d * 1_073_676_289`. At `d = 768` that is
//! `824_583_389_952`, which fits in `i64` and does not fit in `i32`.
//! Two full-range products already exceed a useful `i32` budget once
//! more than two coordinates are summed, so the scalar and SIMD paths
//! accumulate in `i64`.
//!
#![allow(clippy::needless_range_loop)]
#![allow(clippy::manual_is_multiple_of)]

//! AVX2 `madd_epi16` writes the sum of two products into each `i32`
//! lane. The maximum lane value is `2_147_352_578`, which is below
//! `i32::MAX`. Those lane sums are widened to `i64` before they are
//! added across the row.

use crate::pack::{pack_4bit, unpack_4bit_byte};
use crate::simd::{Kernel, avx2_available, avx512_available, quantize_i16};

pub const INT16_PRODUCT_MAX: i64 = 32767 * 32767;

pub fn int16_dot_bound(dim: usize) -> i128 {
    dim as i128 * i128::from(INT16_PRODUCT_MAX)
}

pub fn int16_dot_fits_i64(dim: usize) -> bool {
    int16_dot_bound(dim) <= i128::from(i64::MAX)
}

pub struct Int16Index {
    pub dim: usize,
    pub n: usize,
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
    pub centroids_i16: Vec<i16>,
    pub centroids_i32: Vec<i32>,
    pub centroid_scale: f32,
    pub row_bytes: usize,
}

impl Int16Index {
    pub fn from_tv4(codes: &[u8], scales: &[f32], centroids: &[f32], dim: usize) -> Self {
        assert_eq!(centroids.len(), 16);
        assert_eq!(dim % 2, 0);
        let (centroids_i16, centroid_scale) = quantize_i16(centroids);
        let centroids_i32 = centroids_i16.iter().map(|v| i32::from(*v)).collect();
        Self {
            dim,
            n: scales.len(),
            packed: pack_4bit(codes, dim),
            scales: scales.to_vec(),
            centroids_i16,
            centroids_i32,
            centroid_scale,
            row_bytes: dim / 2,
        }
    }

    pub fn packed_bytes(&self) -> usize {
        self.packed.len() + self.scales.len() * 4 + self.centroids_i16.len() * 2
    }

    pub fn prepare_query(&self, q_rot: &[f32]) -> (Vec<i16>, f32) {
        quantize_i16(q_rot)
    }

    pub fn score_row_scalar(&self, q_i16: &[i16], q_scale: f32, slot: usize) -> f32 {
        let scale = self.scales[slot];
        if scale == 0.0 {
            return 0.0;
        }
        let row = &self.packed[slot * self.row_bytes..(slot + 1) * self.row_bytes];
        let mut acc = 0i64;
        for i in 0..self.row_bytes {
            let (hi, lo) = unpack_4bit_byte(row[i]);
            acc += i64::from(q_i16[2 * i]) * i64::from(self.centroids_i16[hi as usize]);
            acc += i64::from(q_i16[2 * i + 1]) * i64::from(self.centroids_i16[lo as usize]);
        }
        scale * (acc as f32) * q_scale * self.centroid_scale
    }

    pub fn score_all(&self, q_rot: &[f32], kernel: Kernel) -> Vec<f32> {
        let (q_i16, q_scale) = self.prepare_query(q_rot);
        let mut scores = vec![0.0f32; self.n];
        match kernel {
            Kernel::Scalar => {
                for slot in 0..self.n {
                    scores[slot] = self.score_row_scalar(&q_i16, q_scale, slot);
                }
            }
            Kernel::Avx2 | Kernel::Avx512 => {
                #[cfg(target_arch = "x86_64")]
                {
                    if kernel == Kernel::Avx512 && avx512_available() {
                        unsafe {
                            self.score_all_avx512(&q_i16, q_scale, &mut scores);
                        }
                        return scores;
                    }
                    if avx2_available() {
                        unsafe {
                            self.score_all_avx2(&q_i16, q_scale, &mut scores);
                        }
                        return scores;
                    }
                }
                for slot in 0..self.n {
                    scores[slot] = self.score_row_scalar(&q_i16, q_scale, slot);
                }
            }
        }
        scores
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn score_all_avx2(&self, q_i16: &[i16], q_scale: f32, scores: &mut [f32]) {
        for slot in 0..self.n {
            scores[slot] = unsafe { self.score_row_avx2(q_i16, q_scale, slot) };
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn score_row_avx2(&self, q_i16: &[i16], q_scale: f32, slot: usize) -> f32 {
        use std::arch::x86_64::*;
        let scale = self.scales[slot];
        if scale == 0.0 {
            return 0.0;
        }
        let row = &self.packed[slot * self.row_bytes..(slot + 1) * self.row_bytes];
        let mut acc = _mm256_setzero_si256();
        let mut i = 0;
        while i + 4 <= self.row_bytes {
            let idx = unsafe { unpack_nibbles_avx2(row.as_ptr().add(i)) };
            let cents32 = unsafe { _mm256_i32gather_epi32(self.centroids_i32.as_ptr(), idx, 4) };
            let q = unsafe { _mm_loadu_si128(q_i16.as_ptr().add(2 * i) as *const _) };
            let q32 = _mm256_cvtepi16_epi32(q);
            let prod = _mm256_mullo_epi32(q32, cents32);
            acc = _mm256_add_epi64(acc, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod)));
            acc = _mm256_add_epi64(
                acc,
                _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1)),
            );
            i += 4;
        }
        let mut tmp = [0i64; 4];
        unsafe { _mm256_storeu_si256(tmp.as_mut_ptr() as *mut _, acc) };
        let mut sum = tmp.iter().sum::<i64>();
        while i < self.row_bytes {
            let (hi, lo) = unpack_4bit_byte(row[i]);
            sum += i64::from(q_i16[2 * i]) * i64::from(self.centroids_i16[hi as usize]);
            sum += i64::from(q_i16[2 * i + 1]) * i64::from(self.centroids_i16[lo as usize]);
            i += 1;
        }
        scale * (sum as f32) * q_scale * self.centroid_scale
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2", enable = "avx512f")]
    unsafe fn score_all_avx512(&self, q_i16: &[i16], q_scale: f32, scores: &mut [f32]) {
        for slot in 0..self.n {
            scores[slot] = unsafe { self.score_row_avx512(q_i16, q_scale, slot) };
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2", enable = "avx512f")]
    unsafe fn score_row_avx512(&self, q_i16: &[i16], q_scale: f32, slot: usize) -> f32 {
        use std::arch::x86_64::*;
        let scale = self.scales[slot];
        if scale == 0.0 {
            return 0.0;
        }
        let row = &self.packed[slot * self.row_bytes..(slot + 1) * self.row_bytes];
        let mut acc = _mm512_setzero_si512();
        let mut i = 0;
        while i + 8 <= self.row_bytes {
            let idx = unsafe { unpack_nibbles_avx512(row.as_ptr().add(i)) };
            let cents32 =
                unsafe { _mm512_i32gather_epi32(idx, self.centroids_i32.as_ptr() as *const _, 4) };
            let q = unsafe { _mm256_loadu_si256(q_i16.as_ptr().add(2 * i) as *const _) };
            let q32 = _mm512_cvtepi16_epi32(q);
            let prod = _mm512_mullo_epi32(q32, cents32);
            acc = _mm512_add_epi64(acc, _mm512_cvtepi32_epi64(_mm512_castsi512_si256(prod)));
            acc = _mm512_add_epi64(
                acc,
                _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(prod, 1)),
            );
            i += 8;
        }
        let mut sum = _mm512_reduce_add_epi64(acc);
        while i < self.row_bytes {
            let (hi, lo) = unpack_4bit_byte(row[i]);
            sum += i64::from(q_i16[2 * i]) * i64::from(self.centroids_i16[hi as usize]);
            sum += i64::from(q_i16[2 * i + 1]) * i64::from(self.centroids_i16[lo as usize]);
            i += 1;
        }
        scale * (sum as f32) * q_scale * self.centroid_scale
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_nibbles_avx2(row: *const u8) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let packed = unsafe { std::ptr::read_unaligned(row as *const u32) };
    let raw = _mm_cvtsi32_si128(packed as i32);
    let bytes = _mm_cvtepu8_epi16(raw);
    let hi = _mm_srli_epi16(bytes, 4);
    let lo = _mm_and_si128(bytes, _mm_set1_epi16(0x0f));
    _mm256_cvtepu16_epi32(_mm_unpacklo_epi16(hi, lo))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "avx512f")]
unsafe fn unpack_nibbles_avx512(row: *const u8) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let packed = unsafe { _mm_loadl_epi64(row as *const _) };
    let bytes = _mm_cvtepu8_epi16(packed);
    let hi = _mm_srli_epi16(bytes, 4);
    let lo = _mm_and_si128(bytes, _mm_set1_epi16(0x0f));
    let first = _mm256_cvtepu16_epi32(_mm_unpacklo_epi16(hi, lo));
    let second = _mm256_cvtepu16_epi32(_mm_unpackhi_epi16(hi, lo));
    _mm512_inserti64x4(_mm512_castsi256_si512(first), second, 1)
}
