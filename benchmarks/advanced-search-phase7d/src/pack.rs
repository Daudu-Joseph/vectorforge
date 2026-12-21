#![allow(clippy::needless_range_loop)]

//! Isolated packed layouts for research scorers. Production TurboVec
//! packing is unchanged.

pub fn pack_4bit(codes: &[u8], dim: usize) -> Vec<u8> {
    assert_eq!(codes.len() % dim, 0);
    assert_eq!(dim % 2, 0);
    let n = codes.len() / dim;
    let row = dim / 2;
    let mut packed = vec![0u8; n * row];
    for slot in 0..n {
        for i in 0..row {
            let hi = codes[slot * dim + 2 * i] & 0x0f;
            let lo = codes[slot * dim + 2 * i + 1] & 0x0f;
            packed[slot * row + i] = (hi << 4) | lo;
        }
    }
    packed
}

pub fn unpack_4bit_byte(byte: u8) -> (u8, u8) {
    (byte >> 4, byte & 0x0f)
}

pub fn pack_5bit(codes: &[u8], dim: usize) -> Vec<u8> {
    assert_eq!(codes.len() % dim, 0);
    assert_eq!(dim % 8, 0);
    let n = codes.len() / dim;
    let row = dim * 5 / 8;
    let mut packed = vec![0u8; n * row];
    for slot in 0..n {
        for block in 0..(dim / 8) {
            let mut acc = 0u64;
            for i in 0..8 {
                acc |= u64::from(codes[slot * dim + block * 8 + i] & 0x1f) << (5 * i);
            }
            let dst = slot * row + block * 5;
            packed[dst..dst + 5].copy_from_slice(&acc.to_le_bytes()[..5]);
        }
    }
    packed
}

pub fn unpack_5bit_block(bytes: &[u8], out: &mut [u8; 8]) {
    let mut acc = 0u64;
    for (i, byte) in bytes.iter().take(5).enumerate() {
        acc |= u64::from(*byte) << (8 * i);
    }
    for i in 0..8 {
        out[i] = ((acc >> (5 * i)) & 0x1f) as u8;
    }
}

pub fn packed_row_bytes(dim: usize, bits: usize) -> usize {
    (dim * bits).div_ceil(8)
}
