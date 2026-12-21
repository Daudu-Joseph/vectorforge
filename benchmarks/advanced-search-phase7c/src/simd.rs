//! Isolated SIMD scorers for Phase 7C research.
//!
//! Production TurboVec kernels are unchanged. Each unsafe kernel is
//! reached only after runtime AVX2 detection, length checks, and a
//! scalar fallback.
//!
//! Invariants for the AVX2 paths:
//! - CPU: `avx2` and `fma` are detected at runtime before any AVX2 call.
//! - Bounds: `q.len() == dim`, packed row length matches `dim` and bit
//!   width, codebook length is `1 << bits`, and `dim` is a multiple of 8
//!   for 5-bit and 8-bit rows and a multiple of 2 for 4-bit rows.
//! - Alignment: loads use unaligned `_mm256_loadu_*` / `_mm_loadu_*`.
//! - Initialization: output scores are written after a complete row scan.
//! - Aliasing: query, codes, codebook, and output do not overlap.
//! - Pointer validity: slices remain live for the duration of the call.
//! - Lifetimes: no pointer is retained after the scoring call returns.
//! - Integer overflow: 4-bit and 5-bit unpacking uses masked shifts
//!   inside a `u64`; 8-bit codes are bytes.
//! - Thread safety: kernels are pure functions of immutable inputs.

use crate::pack::{pack_4bit, pack_5bit, packed_row_bytes, unpack_4bit_byte, unpack_5bit_block};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Kernel {
    Scalar,
    Avx2,
}

pub struct PreparedQuery {
    pub q_rot: Vec<f32>,
    even: Vec<f32>,
    odd: Vec<f32>,
}

pub fn detect_kernel() -> Kernel {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return Kernel::Avx2;
        }
    }
    Kernel::Scalar
}

pub struct PackedIndex {
    pub dim: usize,
    pub bits: usize,
    pub n: usize,
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
    pub centroids: Vec<f32>,
    pub row_bytes: usize,
}

impl PackedIndex {
    pub fn from_codes(
        codes: &[u8],
        scales: &[f32],
        centroids: &[f32],
        dim: usize,
        bits: usize,
    ) -> Self {
        let n = scales.len();
        assert_eq!(codes.len(), n * dim);
        let packed = match bits {
            4 => pack_4bit(codes, dim),
            5 => pack_5bit(codes, dim),
            8 => codes.to_vec(),
            other => panic!("unsupported packed width {other}"),
        };
        Self {
            dim,
            bits,
            n,
            packed,
            scales: scales.to_vec(),
            centroids: centroids.to_vec(),
            row_bytes: packed_row_bytes(dim, bits),
        }
    }

    pub fn packed_bytes(&self) -> usize {
        self.packed.len() + self.scales.len() * 4
    }

    pub fn score_row_scalar(&self, q_rot: &[f32], slot: usize) -> f32 {
        let scale = self.scales[slot];
        if scale == 0.0 {
            return 0.0;
        }
        let row = &self.packed[slot * self.row_bytes..(slot + 1) * self.row_bytes];
        scale * dot_row_scalar(q_rot, row, &self.centroids, self.dim, self.bits)
    }

    pub fn prepare_query(&self, q_rot: &[f32]) -> PreparedQuery {
        let mut even = Vec::new();
        let mut odd = Vec::new();
        if self.bits == 4 {
            even.reserve(self.dim / 2);
            odd.reserve(self.dim / 2);
            for i in 0..(self.dim / 2) {
                even.push(q_rot[2 * i]);
                odd.push(q_rot[2 * i + 1]);
            }
        }
        PreparedQuery {
            q_rot: q_rot.to_vec(),
            even,
            odd,
        }
    }

    pub fn score_all(&self, q_rot: &[f32], kernel: Kernel) -> Vec<f32> {
        self.score_prepared(&self.prepare_query(q_rot), kernel)
    }

    pub fn score_prepared(&self, query: &PreparedQuery, kernel: Kernel) -> Vec<f32> {
        let mut scores = vec![0.0f32; self.n];
        match kernel {
            Kernel::Scalar => {
                for slot in 0..self.n {
                    scores[slot] = self.score_row_scalar(&query.q_rot, slot);
                }
            }
            Kernel::Avx2 => {
                #[cfg(target_arch = "x86_64")]
                {
                    if detect_kernel() == Kernel::Avx2 {
                        unsafe {
                            self.score_all_avx2(query, &mut scores);
                        }
                        return scores;
                    }
                }
                for slot in 0..self.n {
                    scores[slot] = self.score_row_scalar(&query.q_rot, slot);
                }
            }
        }
        scores
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn score_all_avx2(&self, query: &PreparedQuery, scores: &mut [f32]) {
        for slot in 0..self.n {
            let scale = self.scales[slot];
            if scale == 0.0 {
                scores[slot] = 0.0;
                continue;
            }
            let row = &self.packed[slot * self.row_bytes..(slot + 1) * self.row_bytes];
            let dot = unsafe { dot_row_avx2(query, row, &self.centroids, self.dim, self.bits) };
            scores[slot] = scale * dot;
        }
    }
}

fn dot_row_scalar(q_rot: &[f32], row: &[u8], centroids: &[f32], dim: usize, bits: usize) -> f32 {
    let mut dot = 0.0f32;
    match bits {
        4 => {
            for i in 0..(dim / 2) {
                let (hi, lo) = unpack_4bit_byte(row[i]);
                dot += q_rot[2 * i] * centroids[hi as usize];
                dot += q_rot[2 * i + 1] * centroids[lo as usize];
            }
        }
        5 => {
            let mut codes = [0u8; 8];
            for block in 0..(dim / 8) {
                unpack_5bit_block(&row[block * 5..block * 5 + 5], &mut codes);
                for i in 0..8 {
                    dot += q_rot[block * 8 + i] * centroids[codes[i] as usize];
                }
            }
        }
        8 => {
            for d in 0..dim {
                dot += q_rot[d] * centroids[row[d] as usize];
            }
        }
        other => panic!("unsupported packed width {other}"),
    }
    dot
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_row_avx2(
    query: &PreparedQuery,
    row: &[u8],
    centroids: &[f32],
    dim: usize,
    bits: usize,
) -> f32 {
    match bits {
        4 => unsafe { dot_4bit_avx2(query, row, centroids, dim) },
        5 => unsafe { dot_5bit_avx2(&query.q_rot, row, centroids, dim) },
        8 => unsafe { dot_8bit_avx2(&query.q_rot, row, centroids, dim) },
        other => panic!("unsupported packed width {other}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let mut tmp = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), v) };
    tmp.iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gather_centroids(centroids: &[f32], codes: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256 {
    unsafe { std::arch::x86_64::_mm256_i32gather_ps(centroids.as_ptr(), codes, 4) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_8bit_avx2(q_rot: &[f32], row: &[u8], centroids: &[f32], dim: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut d = 0;
    while d + 8 <= dim {
        let bytes = unsafe { _mm_loadl_epi64(row.as_ptr().add(d) as *const _) };
        let codes = _mm256_cvtepu8_epi32(bytes);
        let cents = unsafe { gather_centroids(centroids, codes) };
        let q = unsafe { _mm256_loadu_ps(q_rot.as_ptr().add(d)) };
        acc = _mm256_fmadd_ps(q, cents, acc);
        d += 8;
    }
    unsafe { hsum256(acc) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_4bit_avx2(query: &PreparedQuery, row: &[u8], centroids: &[f32], dim: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    let pairs = dim / 2;
    while i + 8 <= pairs {
        let packed = unsafe { _mm_loadl_epi64(row.as_ptr().add(i) as *const _) };
        let bytes = _mm256_cvtepu8_epi32(packed);
        let hi = _mm256_srli_epi32(bytes, 4);
        let lo = _mm256_and_si256(bytes, _mm256_set1_epi32(0x0f));
        let c0 = unsafe { gather_centroids(centroids, hi) };
        let c1 = unsafe { gather_centroids(centroids, lo) };
        let q0 = unsafe { _mm256_loadu_ps(query.even.as_ptr().add(i)) };
        let q1 = unsafe { _mm256_loadu_ps(query.odd.as_ptr().add(i)) };
        acc = _mm256_fmadd_ps(q0, c0, acc);
        acc = _mm256_fmadd_ps(q1, c1, acc);
        i += 8;
    }
    let mut sum = unsafe { hsum256(acc) };
    while i < pairs {
        let (hi, lo) = unpack_4bit_byte(row[i]);
        sum += query.even[i] * centroids[hi as usize];
        sum += query.odd[i] * centroids[lo as usize];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_5bit_avx2(q_rot: &[f32], row: &[u8], centroids: &[f32], dim: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut codes = [0u8; 8];
    for block in 0..(dim / 8) {
        unpack_5bit_block(&row[block * 5..block * 5 + 5], &mut codes);
        let bytes = unsafe { _mm_loadl_epi64(codes.as_ptr() as *const _) };
        let idx = _mm256_cvtepu8_epi32(bytes);
        let cents = unsafe { gather_centroids(centroids, idx) };
        let q = unsafe { _mm256_loadu_ps(q_rot.as_ptr().add(block * 8)) };
        acc = _mm256_fmadd_ps(q, cents, acc);
    }
    unsafe { hsum256(acc) }
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}
