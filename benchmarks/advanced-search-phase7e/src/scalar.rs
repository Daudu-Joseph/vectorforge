#![allow(clippy::needless_range_loop)]
#![allow(clippy::neg_cmp_op_on_partial_ord)]

//! Isolated scalar research encoder. Production TurboVec is unchanged.

use statrs::distribution::{Beta, Continuous, ContinuousCDF};
use turbovec::rotation::Rotation;

const DEGENERATE_INNER_EPS: f64 = 0.1;

#[derive(Clone)]
pub struct Codebook {
    #[allow(dead_code)]
    pub bits: usize,
    pub centroids: Vec<f32>,
    pub boundaries: Vec<f32>,
}

impl Codebook {
    pub fn solve(bits: usize, dim: usize) -> Self {
        let (boundaries, centroids) = lloyd_max(bits, dim);
        Self {
            bits,
            centroids,
            boundaries,
        }
    }

    pub fn encode_coord(&self, value: f32) -> u8 {
        let mut code = 0usize;
        while code < self.boundaries.len() && value > self.boundaries[code] {
            code += 1;
        }
        code as u8
    }
}

fn lloyd_max(bits: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
    let a = (dim as f64 - 1.0) / 2.0;
    let beta = Beta::new(a, a).expect("beta");
    let n_levels = 1usize << bits;
    let std_dev = (2.0 * a / ((2.0 * a + 1.0) * 4.0 * a)).sqrt();
    let spread = 3.0 * std_dev;
    let mut centroids: Vec<f64> = (0..n_levels)
        .map(|i| -spread + 2.0 * spread * i as f64 / (n_levels as f64 - 1.0))
        .collect();

    for _ in 0..80 {
        let boundaries: Vec<f64> = (0..n_levels - 1)
            .map(|i| (centroids[i] + centroids[i + 1]) / 2.0)
            .collect();
        let mut edges = Vec::with_capacity(n_levels + 1);
        edges.push(-1.0);
        edges.extend_from_slice(&boundaries);
        edges.push(1.0);
        let mut next = vec![0.0f64; n_levels];
        for i in 0..n_levels {
            let lo = edges[i];
            let hi = edges[i + 1];
            let prob = beta.cdf((hi + 1.0) / 2.0) - beta.cdf((lo + 1.0) / 2.0);
            if prob < 1e-15 {
                next[i] = centroids[i];
            } else {
                next[i] = integrate_mean(&beta, lo, hi) / prob;
            }
        }
        let max_change = centroids
            .iter()
            .zip(&next)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        centroids = next;
        if max_change < 1e-10 {
            break;
        }
    }

    let centroids_f32: Vec<f32> = centroids.iter().map(|c| *c as f32).collect();
    let boundaries = (0..n_levels - 1)
        .map(|i| (centroids_f32[i] + centroids_f32[i + 1]) / 2.0)
        .collect();
    (boundaries, centroids_f32)
}

fn integrate_mean(beta: &Beta, lo: f64, hi: f64) -> f64 {
    let steps = 64;
    let width = (hi - lo) / steps as f64;
    let mut sum = 0.0;
    for i in 0..steps {
        let x = lo + (i as f64 + 0.5) * width;
        let pdf = beta.pdf((x + 1.0) / 2.0) / 2.0;
        sum += x * pdf;
    }
    sum * width
}

pub struct ScalarIndex {
    pub dim: usize,
    pub bits: usize,
    pub n: usize,
    pub codebook: Codebook,
    pub rotation: Rotation,
    pub codes: Vec<u8>,
    pub scales: Vec<f32>,
    pub recon: Vec<f32>,
}

impl ScalarIndex {
    pub fn encode(vectors: &[Vec<f32>], bits: usize) -> (Self, f64) {
        let started = std::time::Instant::now();
        let dim = vectors[0].len();
        let codebook = Codebook::solve(bits, dim);
        let rotation = Rotation::new(dim);
        let n = vectors.len();
        let mut codes = vec![0u8; n * dim];
        let mut scales = vec![0.0f32; n];
        let mut recon = vec![0.0f32; n * dim];
        for (i, vector) in vectors.iter().enumerate() {
            encode_one(
                vector,
                dim,
                &rotation,
                &codebook,
                &mut codes[i * dim..(i + 1) * dim],
                &mut recon[i * dim..(i + 1) * dim],
                &mut scales[i],
            );
        }
        (
            Self {
                dim,
                bits,
                n,
                codebook,
                rotation,
                codes,
                scales,
                recon,
            },
            started.elapsed().as_secs_f64() * 1_000.0,
        )
    }

    pub fn packed_bytes(&self) -> usize {
        packed_code_bytes(self.n, self.dim, self.bits) + self.n * 4
    }

    pub fn rotate_query(&self, query: &[f32]) -> Vec<f32> {
        let mut q = query.to_vec();
        self.rotation.apply(&mut q);
        q
    }

    pub fn score(&self, q_rot: &[f32], slot: usize) -> f32 {
        let scale = self.scales[slot];
        if scale == 0.0 {
            return 0.0;
        }
        let codes = &self.codes[slot * self.dim..(slot + 1) * self.dim];
        let mut dot = 0.0f32;
        for (q, code) in q_rot.iter().zip(codes) {
            dot += *q * self.codebook.centroids[*code as usize];
        }
        scale * dot
    }

    pub fn score_all(&self, q_rot: &[f32]) -> Vec<f32> {
        (0..self.n).map(|slot| self.score(q_rot, slot)).collect()
    }
}

fn encode_one(
    vector: &[f32],
    dim: usize,
    rotation: &Rotation,
    codebook: &Codebook,
    codes: &mut [u8],
    recon: &mut [f32],
    scale: &mut f32,
) {
    let mut norm_sq = 0.0f64;
    for value in vector {
        norm_sq += f64::from(*value) * f64::from(*value);
    }
    let norm = norm_sq.sqrt() as f32;
    if !(norm > 0.0) {
        codes.fill(0);
        recon.fill(0.0);
        *scale = 0.0;
        return;
    }
    let mut unit: Vec<f32> = vector.iter().map(|v| *v / norm).collect();
    rotation.apply(&mut unit);
    let mut inner = 0.0f64;
    for d in 0..dim {
        let code = codebook.encode_coord(unit[d]);
        codes[d] = code;
        let centroid = codebook.centroids[code as usize];
        recon[d] = centroid;
        inner += f64::from(unit[d]) * f64::from(centroid);
    }
    *scale = if inner > DEGENERATE_INNER_EPS {
        (f64::from(norm) / inner) as f32
    } else {
        0.0
    };
}

pub fn packed_code_bytes(n: usize, dim: usize, bits: usize) -> usize {
    n * (dim * bits).div_ceil(8)
}

pub struct QjlIndex {
    pub base: ScalarIndex,
    pub signs: Vec<u64>,
    pub residual_norms: Vec<f32>,
    pub norms: Vec<f32>,
    pub projection: Vec<f32>,
    pub words: usize,
}

impl QjlIndex {
    pub fn encode(vectors: &[Vec<f32>], base_bits: usize) -> (Self, f64) {
        let started = std::time::Instant::now();
        let (base, _) = ScalarIndex::encode(vectors, base_bits);
        let dim = base.dim;
        let projection = gaussian_matrix(dim, 0x51_4a_4c_u64 + base_bits as u64);
        let words = dim.div_ceil(64);
        let mut signs = vec![0u64; base.n * words];
        let mut residual_norms = vec![0.0f32; base.n];
        let mut norms = vec![0.0f32; base.n];
        let mut projected = vec![0.0f32; dim];
        for slot in 0..base.n {
            let recon = &base.recon[slot * dim..(slot + 1) * dim];
            let vector = &vectors[slot];
            let mut norm_sq = 0.0f64;
            for value in vector {
                norm_sq += f64::from(*value) * f64::from(*value);
            }
            let norm = norm_sq.sqrt() as f32;
            norms[slot] = norm;
            if !(norm > 0.0) {
                continue;
            }
            let mut unit: Vec<f32> = vector.iter().map(|v| *v / norm).collect();
            base.rotation.apply(&mut unit);
            let mut residual = vec![0.0f32; dim];
            let mut r2 = 0.0f64;
            for d in 0..dim {
                residual[d] = unit[d] - recon[d];
                r2 += f64::from(residual[d]) * f64::from(residual[d]);
            }
            let rnorm = r2.sqrt() as f32;
            residual_norms[slot] = rnorm;
            if !(rnorm > 0.0) {
                continue;
            }
            for value in &mut residual {
                *value /= rnorm;
            }
            project(&projection, dim, &residual, &mut projected);
            for (d, value) in projected.iter().enumerate() {
                if *value >= 0.0 {
                    signs[slot * words + d / 64] |= 1u64 << (d % 64);
                }
            }
        }
        (
            Self {
                base,
                signs,
                residual_norms,
                norms,
                projection,
                words,
            },
            started.elapsed().as_secs_f64() * 1_000.0,
        )
    }

    pub fn packed_bytes(&self) -> usize {
        self.base.packed_bytes()
            + self.base.n * self.base.dim.div_ceil(8)
            + self.base.n * 4
            + self.projection.len() * 4
    }

    pub fn prepare_query(&self, query: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let q_rot = self.base.rotate_query(query);
        let mut q_proj = vec![0.0f32; self.base.dim];
        project(&self.projection, self.base.dim, &q_rot, &mut q_proj);
        (q_rot, q_proj)
    }

    pub fn score(&self, q_rot: &[f32], q_proj: &[f32], slot: usize) -> f32 {
        let dim = self.base.dim;
        let norm = self.norms[slot];
        if norm == 0.0 {
            return 0.0;
        }
        let codes = &self.base.codes[slot * dim..(slot + 1) * dim];
        let mut mse = 0.0f32;
        for (q, code) in q_rot.iter().zip(codes) {
            mse += *q * self.base.codebook.centroids[*code as usize];
        }
        let gamma = self.residual_norms[slot];
        let mut acc = 0.0f32;
        let row = &self.signs[slot * self.words..(slot + 1) * self.words];
        for d in 0..dim {
            let bit = (row[d / 64] >> (d % 64)) & 1;
            acc += if bit == 1 { q_proj[d] } else { -q_proj[d] };
        }
        let residual = gamma * ((std::f32::consts::PI / 2.0).sqrt() / dim as f32) * acc;
        norm * (mse + residual)
    }

    pub fn score_all(&self, q_rot: &[f32], q_proj: &[f32]) -> Vec<f32> {
        (0..self.base.n)
            .map(|slot| self.score(q_rot, q_proj, slot))
            .collect()
    }
}

fn gaussian_matrix(dim: usize, mut state: u64) -> Vec<f32> {
    let mut out = vec![0.0f32; dim * dim];
    let mut i = 0;
    while i < out.len() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let u1 = ((state >> 11) as f64 / ((1u64 << 53) as f64)).max(1e-12);
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let u2 = (state >> 11) as f64 / ((1u64 << 53) as f64);
        let mag = (-2.0 * u1.ln()).sqrt();
        let z0 = mag * (2.0 * std::f64::consts::PI * u2).cos();
        let z1 = mag * (2.0 * std::f64::consts::PI * u2).sin();
        out[i] = z0 as f32;
        if i + 1 < out.len() {
            out[i + 1] = z1 as f32;
        }
        i += 2;
    }
    out
}

fn project(matrix: &[f32], dim: usize, input: &[f32], output: &mut [f32]) {
    for row in 0..dim {
        let mut sum = 0.0f32;
        let base = row * dim;
        for col in 0..dim {
            sum += matrix[base + col] * input[col];
        }
        output[row] = sum;
    }
}
