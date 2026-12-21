//! Focused safety-hardening checks for crate-internal contracts.
//!
//! Tests whose names start with `miri_` avoid SIMD and are the Miri
//! subset. The remaining tests may enter host SIMD and must not be
//! described as Miri coverage of those instructions.

use crate::pack::{self, VM_UNIT};
use crate::BLOCK;
use crate::rotation::Rotation;
use crate::search::{exact4_sum, exact4_sum_scalar, Exact4, QueryPermuteDot};

fn unit_weights_exact4(dim: usize, level0: i8) -> Exact4 {
    let mut levels = [0i8; 16];
    levels[0] = level0;
    let pd = QueryPermuteDot {
        levels,
        levels2: [0; 16],
        weights: vec![1i8; dim],
        zero: 0,
        scale: 1.0,
        bias: 0.0,
    };
    Exact4::new(&pd, dim)
}

fn planes4_host() -> bool {
    pack::planes_for(4, 8)
}

fn host_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn eprint_exact4_dispatch(label: &str, kernel: i32, scalar: i32) {
    #[cfg(target_arch = "x86_64")]
    eprintln!(
        "{label} dispatch={} avx512f={} avx512bw={} avx512vnni={} kernel={kernel} scalar={scalar}",
        if host_vnni() { "avx512_vnni" } else { "scalar" },
        std::arch::is_x86_feature_detected!("avx512f"),
        std::arch::is_x86_feature_detected!("avx512bw"),
        std::arch::is_x86_feature_detected!("avx512vnni"),
    );
    #[cfg(not(target_arch = "x86_64"))]
    eprintln!("{label} dispatch=non_x86_64 kernel={kernel} scalar={scalar}");
}

fn asan_runtime_linked() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/self/maps")
            .map(|maps| maps.contains("asan"))
            .unwrap_or(false)
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[test]
fn exact4_sum_matches_scalar_on_this_host() {
    let dim = 64usize;
    let nsg = dim / 8;
    let n = 40;
    let row = 4 * nsg;
    let packed: Vec<u8> = (0..n * row).map(|i| (i * 17 % 251) as u8).collect();
    let (sign, low, _) = pack::planes_repack(&packed, n, 4, dim);
    let mut levels = [0i8; 16];
    for (i, level) in levels.iter_mut().enumerate() {
        *level = (i as i32 * 9 - 64) as i8;
    }
    let weights = vec![3i8; dim];
    let pd = QueryPermuteDot {
        levels,
        levels2: [0; 16],
        weights,
        zero: 0,
        scale: 1.0,
        bias: 0.0,
    };
    let exact = Exact4::new(&pd, dim);
    for v in [0usize, 1, 31, 32, 39] {
        assert_eq!(
            exact4_sum(&exact, &sign, &low, nsg, v),
            exact4_sum_scalar(&exact, &sign, &low, nsg, v),
            "v={v} planes4_host={} vnni={}",
            planes4_host(),
            host_vnni()
        );
    }
}

#[test]
fn exact4_sum_scalar_matches_a_dimension_loop() {
    let dim = 64usize;
    if !pack::planes_for(4, dim / 2) {
        return;
    }
    let nsg = dim / 8;
    let n = 8;
    let packed: Vec<u8> = (0..n * 4 * nsg).map(|i| (i * 13 % 241) as u8).collect();
    let (sign, low, _) = pack::planes_repack(&packed, n, 4, dim);
    let flat = pack::extract_codes_flat(&packed, n, 4, dim);
    let mut levels = [0i8; 16];
    for (i, level) in levels.iter_mut().enumerate() {
        *level = i as i8 - 8;
    }
    let per_dim: Vec<i8> = (0..dim).map(|d| (d as i8).wrapping_mul(3)).collect();
    let mut weights = vec![0i8; dim];
    for d in 0..dim {
        let g = d / 2;
        weights[(g / 4) * 8 + g % 4 + if d % 2 == 0 { 4 } else { 0 }] = per_dim[d];
    }
    let pd = QueryPermuteDot {
        levels,
        levels2: [0; 16],
        weights,
        zero: 0,
        scale: 1.0,
        bias: 0.0,
    };
    let exact = Exact4::new(&pd, dim);
    let v = 3usize;
    let want: i32 = (0..dim)
        .map(|d| {
            let byte = flat[v * (dim / 2) + d / 2];
            let code = if d % 2 == 0 { byte >> 4 } else { byte & 15 };
            per_dim[d] as i32 * levels[code as usize] as i32
        })
        .sum();
    assert_eq!(exact4_sum_scalar(&exact, &sign, &low, nsg, v), want);
}

#[test]
#[should_panic(expected = "BLOCK-multiple")]
fn native_transform_rejects_a_partial_block() {
    let mut buf = vec![0u8; BLOCK + 1];
    pack::apply_native_transform(&mut buf, 4, 4);
}

#[test]
fn rotation_apply_stays_finite_for_supported_dims() {
    for dim in [8usize, 16, 32] {
        let rotation = Rotation::new(dim);
        let mut row: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.01 - 0.1).collect();
        rotation.apply(&mut row);
        assert!(row.iter().all(|value| value.is_finite()), "dim={dim}");
    }
}

#[test]
#[should_panic(expected = "VM_UNIT-multiple")]
fn vector_major_rejects_a_partial_unit() {
    let mut buf = vec![0u8; VM_UNIT + BLOCK];
    pack::vector_major_chunk(&mut buf);
}

#[test]
fn miri_rotation_new_accepts_supported_dims() {
    for dim in [8usize, 16, 32] {
        let _rotation = Rotation::new(dim);
    }
}

#[test]
fn miri_exact4_sum_scalar_on_zero_planes() {
    let dim = 64usize;
    let nsg = dim / 8;
    let sign = vec![0u8; nsg * BLOCK];
    let low = vec![0u8; 3 * nsg];
    let exact = unit_weights_exact4(dim, 2);
    assert_eq!(exact4_sum_scalar(&exact, &sign, &low, nsg, 0), 128);
}

#[test]
fn miri_exact4_sum_matches_scalar_on_zero_planes() {
    let dim = 64usize;
    let nsg = dim / 8;
    let sign = vec![0u8; nsg * BLOCK];
    let low = vec![0u8; 3 * nsg];
    let exact = unit_weights_exact4(dim, 2);
    assert_eq!(
        exact4_sum(&exact, &sign, &low, nsg, 0),
        exact4_sum_scalar(&exact, &sign, &low, nsg, 0)
    );
}

#[test]
fn exact4_sum_cancels_vnni_unsigned_bias_on_zero_planes() {
    let dim = 64usize;
    let nsg = dim / 8;
    let sign = vec![0u8; nsg * BLOCK];
    let low = vec![0u8; 3 * nsg];
    let exact = unit_weights_exact4(dim, 2);
    let scalar = exact4_sum_scalar(&exact, &sign, &low, nsg, 0);
    let kernel = exact4_sum(&exact, &sign, &low, nsg, 0);
    eprint_exact4_dispatch("zero_planes", kernel, scalar);
    assert_eq!(scalar, 128);
    assert_eq!(
        kernel, 128,
        "uncorrected vpdpbusd bias is 8320 = 128 + 128*64; vnni={}",
        host_vnni()
    );
}

#[test]
fn exact4_sum_cancels_vnni_unsigned_bias_on_packed_rows() {
    let dim = 64usize;
    let nsg = dim / 8;
    let n = 40;
    let row = 4 * nsg;
    let packed: Vec<u8> = (0..n * row).map(|i| (i * 17 % 251) as u8).collect();
    let (sign, low, _) = pack::planes_repack(&packed, n, 4, dim);
    let mut levels = [0i8; 16];
    for (i, level) in levels.iter_mut().enumerate() {
        *level = (i as i32 * 9 - 64) as i8;
    }
    let weights = vec![3i8; dim];
    let pd = QueryPermuteDot {
        levels,
        levels2: [0; 16],
        weights,
        zero: 0,
        scale: 1.0,
        bias: 0.0,
    };
    let exact = Exact4::new(&pd, dim);
    let v = 0usize;
    let scalar = exact4_sum_scalar(&exact, &sign, &low, nsg, v);
    let kernel = exact4_sum(&exact, &sign, &low, nsg, v);
    eprint_exact4_dispatch("packed_v0", kernel, scalar);
    assert_eq!(kernel, scalar);
    if host_vnni() {
        assert_eq!(
            scalar, 510,
            "AVX-512 VNNI host scalar for this fixture is 510; uncorrected kernel was 25086"
        );
        assert_eq!(kernel, 510);
    }
}

#[test]
fn exact4_vnni_bias_fits_i32_for_supported_dims() {
    let dim = crate::MAX_DIM;
    let weights = vec![127i8; dim];
    let pd = QueryPermuteDot {
        levels: [0; 16],
        levels2: [0; 16],
        weights,
        zero: 0,
        scale: 1.0,
        bias: 0.0,
    };
    let exact = Exact4::new(&pd, dim);
    let want = -128i64 * 127i64 * dim as i64;
    assert!(want >= i64::from(i32::MIN) && want <= i64::from(i32::MAX));
    assert_eq!(i64::from(exact.vnni_zero()), want);
    let neg = vec![-128i8; dim];
    let pd_neg = QueryPermuteDot {
        levels: [0; 16],
        levels2: [0; 16],
        weights: neg,
        zero: 0,
        scale: 1.0,
        bias: 0.0,
    };
    let exact_neg = Exact4::new(&pd_neg, dim);
    let want_neg = -128i64 * -128i64 * dim as i64;
    assert!(want_neg >= i64::from(i32::MIN) && want_neg <= i64::from(i32::MAX));
    assert_eq!(i64::from(exact_neg.vnni_zero()), want_neg);
}

#[test]
fn exact4_complete_accumulator_and_extreme_weights_fit_i32_at_max_dim() {
    let dim = crate::MAX_DIM;
    // The zero-bias correction is only one part of the VNNI accumulator.
    // Bound the unsigned-byte dot and correction separately, then bound
    // their complete sum before the final reduction and correction add.
    let raw_unsigned_bound = 255i64 * 128 * dim as i64;
    let correction_bound = 128i64 * 128 * dim as i64;
    let complete_accumulator_bound = raw_unsigned_bound + correction_bound;
    assert!(raw_unsigned_bound < i64::from(i32::MAX));
    assert!(correction_bound < i64::from(i32::MAX));
    assert!(complete_accumulator_bound < i64::from(i32::MAX));

    let nsg = dim / 8;
    let sign = vec![0xff; nsg * crate::BLOCK];
    let low = vec![0xff; 3 * nsg];
    for (level, weight) in [
        (i8::MAX, i8::MAX),
        (i8::MIN, i8::MAX),
        (i8::MAX, i8::MIN),
        (i8::MIN, i8::MIN),
    ] {
        let mut levels = [0i8; 16];
        levels.fill(level);
        let pd = QueryPermuteDot {
            levels,
            levels2: [0; 16],
            weights: vec![weight; dim],
            zero: 0,
            scale: 1.0,
            bias: 0.0,
        };
        let exact = Exact4::new(&pd, dim);
        let got = exact4_sum(&exact, &sign, &low, nsg, 0);
        let want = i64::from(level) * i64::from(weight) * dim as i64;
        assert!((i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&want));
        assert_eq!(i64::from(got), want);
        assert_eq!(got, exact4_sum_scalar(&exact, &sign, &low, nsg, 0));
    }
}

#[test]
fn exact4_new_keeps_production_query_permute_dot_zero() {
    let dim = 64usize;
    let weights = vec![3i8; dim];
    let wsum: i32 = weights.iter().map(|w| i32::from(*w)).sum();
    let pd = QueryPermuteDot {
        levels: [1; 16],
        levels2: [0; 16],
        weights,
        zero: -128 * wsum,
        scale: 1.0,
        bias: 0.0,
    };
    let exact = Exact4::new(&pd, dim);
    assert_eq!(exact.vnni_zero(), pd.zero);
}

#[test]
fn asan_instrumentation_diagnostics() {
    let required = std::env::var_os("VECTORFORGE_REQUIRE_ASAN").is_some();
    let cargo_cfg = option_env!("CARGO_CFG_SANITIZE");
    let runtime_on = asan_runtime_linked();
    if required {
        eprintln!("asan_runtime_maps={runtime_on} asan_cargo_cfg={cargo_cfg:?}");
    }
}

#[test]
#[should_panic(expected = "BLOCK-multiple")]
fn miri_native_transform_rejects_a_partial_block() {
    let mut buf = vec![0u8; BLOCK + 1];
    pack::apply_native_transform(&mut buf, 4, 4);
}
