//! VFCL versus VFPK measurements. This is not part of the library API.
//!
//! Duplicate-payload rate is `1 - unique_payload_count / logical_record_count`.
//! Unique payloads are drawn first. Logical records then point at those
//! payloads. The same rows are inserted into both formats. Synthetic repeats
//! are not a sample of real embeddings.

use std::cmp::Ordering;

use crate::rng::{SplitMix64, repair_zero_norm};
use vectorforge::{Collection, Hit, Metric};

pub const VFCL_HEADER: u64 = 20;
pub const VFPK_HEADER: u64 = 28;
pub const CONTENT_ID_BYTES: u64 = 32;
pub const LOGICAL_ID_BYTES: u64 = 8;
pub const ORDINAL_BYTES: u64 = 4;

const DUPLICATE_PERCENTS: [u8; 6] = [0, 10, 25, 50, 90, 99];

/// Encode size of version 1: `20 + N × (8 + 4D)`.
pub fn vfcl_encoded_len(logical: u64, dimension: u64) -> Result<u64, String> {
    let row = dimension
        .checked_mul(4)
        .and_then(|payload| payload.checked_add(LOGICAL_ID_BYTES))
        .ok_or("version 1 row size overflow")?;
    logical
        .checked_mul(row)
        .and_then(|body| body.checked_add(VFCL_HEADER))
        .ok_or("version 1 encoded size overflow".to_string())
}

/// Encode size of packed version 1: `28 + U × (32 + 4D) + N × 12`.
pub fn vfpk_encoded_len(logical: u64, unique: u64, dimension: u64) -> Result<u64, String> {
    let object = dimension
        .checked_mul(4)
        .and_then(|payload| payload.checked_add(CONTENT_ID_BYTES))
        .ok_or("packed object size overflow")?;
    let objects = unique
        .checked_mul(object)
        .ok_or("packed object table overflow")?;
    let records = logical
        .checked_mul(LOGICAL_ID_BYTES + ORDINAL_BYTES)
        .ok_or("packed record table overflow")?;
    objects
        .checked_add(records)
        .and_then(|body| body.checked_add(VFPK_HEADER))
        .ok_or("packed encoded size overflow".to_string())
}

/// Parts of the two formulas. Payload bytes are `count × dimension × 4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodedParts {
    pub vfcl_bytes: u64,
    pub vfpk_bytes: u64,
    pub logical_payload_bytes: u64,
    pub unique_payload_bytes: u64,
    pub content_id_overhead: u64,
    pub logical_id_overhead: u64,
    pub ordinal_overhead: u64,
}

pub fn encoded_parts(logical: u64, unique: u64, dimension: u64) -> Result<EncodedParts, String> {
    let component_bytes = dimension.checked_mul(4).ok_or("component bytes overflow")?;
    Ok(EncodedParts {
        vfcl_bytes: vfcl_encoded_len(logical, dimension)?,
        vfpk_bytes: vfpk_encoded_len(logical, unique, dimension)?,
        logical_payload_bytes: logical
            .checked_mul(component_bytes)
            .ok_or("logical payload overflow")?,
        unique_payload_bytes: unique
            .checked_mul(component_bytes)
            .ok_or("unique payload overflow")?,
        content_id_overhead: unique
            .checked_mul(CONTENT_ID_BYTES)
            .ok_or("content id overhead overflow")?,
        logical_id_overhead: logical
            .checked_mul(LOGICAL_ID_BYTES)
            .ok_or("logical id overhead overflow")?,
        ordinal_overhead: logical
            .checked_mul(ORDINAL_BYTES)
            .ok_or("ordinal overhead overflow")?,
    })
}

/// Packed bytes minus version 1 bytes. Negative means the packed file is smaller.
pub fn bytes_added_by_packing(vfcl_bytes: u64, vfpk_bytes: u64) -> i128 {
    i128::from(vfpk_bytes) - i128::from(vfcl_bytes)
}

/// `(vfcl - vfpk) / vfcl × 100`. Negative means the packed file is larger.
pub fn percent_storage_reduction(vfcl_bytes: u64, vfpk_bytes: u64) -> Result<f64, String> {
    if vfcl_bytes == 0 {
        return Err("version 1 size must be greater than zero".to_string());
    }
    Ok((vfcl_bytes as f64 - vfpk_bytes as f64) / vfcl_bytes as f64 * 100.0)
}

/// Largest unique count for which the packed file is strictly smaller.
///
/// The rate is `1 - unique / logical` at that count. `None` means no positive
/// unique count makes the packed file smaller for this logical count and dimension.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StorageBreakEven {
    pub max_unique_when_smaller: Option<u64>,
    pub duplicate_rate_at_that_unique: Option<f64>,
}

pub fn storage_break_even(logical: u64, dimension: u64) -> Result<StorageBreakEven, String> {
    if logical == 0 || dimension == 0 {
        return Err("logical count and dimension must be greater than zero".to_string());
    }
    let plain = vfcl_encoded_len(logical, dimension)?;
    let mut low = 1u64;
    let mut high = logical;
    let mut best = None;
    while low <= high {
        let mid = low + (high - low) / 2;
        let packed = vfpk_encoded_len(logical, mid, dimension)?;
        if packed < plain {
            best = Some(mid);
            low = mid.saturating_add(1);
        } else if mid == 1 {
            break;
        } else {
            high = mid - 1;
        }
    }
    let rate = best
        .map(|unique| duplicate_rate(logical, unique))
        .transpose()?;
    Ok(StorageBreakEven {
        max_unique_when_smaller: best,
        duplicate_rate_at_that_unique: rate,
    })
}

/// Large-N approximation of the duplicate rate above which packed storage is smaller.
///
/// This ignores the 8-byte header gap and integer rounding of the unique count.
/// It is not a timing threshold.
pub fn approximate_break_even_rate(dimension: u64) -> Result<f64, String> {
    if dimension == 0 {
        return Err("dimension must be greater than zero".to_string());
    }
    let width = dimension as f64;
    Ok(1.0 - (width - 1.0) / (width + 8.0))
}

pub fn duplicate_rate(logical: u64, unique: u64) -> Result<f64, String> {
    if logical == 0 {
        return Err("logical record count must be greater than zero".to_string());
    }
    if unique > logical {
        return Err("unique count cannot exceed the logical count".to_string());
    }
    Ok(1.0 - (unique as f64) / (logical as f64))
}

/// Unique payloads for one of the six measured rates.
///
/// `logical × (100 - percent)` must divide by 100, so the unique count is exact.
pub fn unique_count(logical: u64, duplicate_percent: u8) -> Result<u64, String> {
    if logical == 0 {
        return Err("logical record count must be greater than zero".to_string());
    }
    if !DUPLICATE_PERCENTS.contains(&duplicate_percent) {
        return Err("duplicate percent must be 0, 10, 25, 50, 90, or 99".to_string());
    }
    let kept = u64::from(100 - duplicate_percent);
    let product = logical.checked_mul(kept).ok_or("unique count overflow")?;
    if product % 100 != 0 {
        return Err("unique count is not an integer for this logical count".to_string());
    }
    let unique = product / 100;
    if unique == 0 {
        return Err("unique count would be zero".to_string());
    }
    Ok(unique)
}

pub fn dataset_seed(logical: u64, dimension: u64, duplicate_percent: u64, grouped: bool) -> u64 {
    let mut mixed = crate::rng::SEED;
    mixed ^= logical.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    mixed = mixed.wrapping_add(dimension.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    mixed ^= duplicate_percent.wrapping_mul(0x94D0_49BB_1331_11EB);
    if grouped {
        mixed = mixed.wrapping_add(0xD1B5_4A32_D192_ED03);
    }
    mixed
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arrangement {
    Interleaved,
    Grouped,
}

#[derive(Clone, Debug)]
pub struct Dataset {
    pub logical: usize,
    pub unique: usize,
    pub dimension: usize,
    pub duplicate_percent: u8,
    pub arrangement: Arrangement,
    pub payloads: Vec<f32>,
    pub ordinals: Vec<u32>,
}

pub fn generate_dataset(
    logical: usize,
    dimension: usize,
    duplicate_percent: u8,
    arrangement: Arrangement,
) -> Result<Dataset, String> {
    if dimension == 0 {
        return Err("dimension must be greater than zero".to_string());
    }
    let logical_u64 = u64::try_from(logical).map_err(|_| "logical count does not fit in u64")?;
    let unique_u64 = unique_count(logical_u64, duplicate_percent)?;
    let unique = usize::try_from(unique_u64).map_err(|_| "unique count does not fit in usize")?;
    let mut rng = SplitMix64::new(dataset_seed(
        logical_u64,
        u64::try_from(dimension).map_err(|_| "dimension does not fit in u64")?,
        u64::from(duplicate_percent),
        arrangement == Arrangement::Grouped,
    ));
    let mut payloads = Vec::new();
    payloads
        .try_reserve_exact(
            unique
                .checked_mul(dimension)
                .ok_or("payload length overflow")?,
        )
        .map_err(|_| "could not reserve unique payloads")?;
    for _ in 0..unique {
        for _ in 0..dimension {
            payloads.push(rng.next_unit());
        }
        let start = payloads.len() - dimension;
        repair_zero_norm(&mut payloads[start..]);
    }
    let counted = count_unique_payloads(&payloads, dimension)?;
    if counted != unique {
        return Err(format!(
            "generator produced {counted} distinct payloads, expected {unique}"
        ));
    }
    let ordinals = match arrangement {
        Arrangement::Interleaved => (0..logical)
            .map(|index| u32::try_from(index % unique).map_err(|_| "ordinal does not fit in u32"))
            .collect::<Result<Vec<_>, _>>()?,
        Arrangement::Grouped => grouped_ordinals(logical, unique)?,
    };
    Ok(Dataset {
        logical,
        unique,
        dimension,
        duplicate_percent,
        arrangement,
        payloads,
        ordinals,
    })
}

pub fn draw_queries(
    rng: &mut SplitMix64,
    count: usize,
    dimension: usize,
) -> Result<Vec<f32>, String> {
    if dimension == 0 || count == 0 {
        return Err("query count and dimension must be greater than zero".to_string());
    }
    let mut queries = Vec::new();
    queries
        .try_reserve_exact(
            count
                .checked_mul(dimension)
                .ok_or("query length overflow")?,
        )
        .map_err(|_| "could not reserve queries")?;
    for _ in 0..count {
        for _ in 0..dimension {
            queries.push(rng.next_unit());
        }
        let start = queries.len() - dimension;
        repair_zero_norm(&mut queries[start..]);
    }
    Ok(queries)
}

/// Continue the dataset generator so queries are fixed for that workload.
pub fn queries_after_dataset(dataset: &Dataset, count: usize) -> Result<Vec<f32>, String> {
    let mut rng = SplitMix64::new(dataset_seed(
        u64::try_from(dataset.logical).map_err(|_| "logical count does not fit")?,
        u64::try_from(dataset.dimension).map_err(|_| "dimension does not fit")?,
        u64::from(dataset.duplicate_percent),
        dataset.arrangement == Arrangement::Grouped,
    ));
    let skip = dataset
        .unique
        .checked_mul(dataset.dimension)
        .ok_or("payload length overflow")?;
    for _ in 0..skip {
        let _ = rng.next_unit();
    }
    draw_queries(&mut rng, count, dataset.dimension)
}

pub fn count_unique_payloads(payloads: &[f32], dimension: usize) -> Result<usize, String> {
    if dimension == 0 {
        return Err("dimension must be greater than zero".to_string());
    }
    if !payloads.len().is_multiple_of(dimension) {
        return Err("payload length is not a multiple of the dimension".to_string());
    }
    let rows = payloads.len() / dimension;
    if rows == 0 {
        return Ok(0);
    }
    let mut order: Vec<usize> = (0..rows).collect();
    order.sort_unstable_by(|&left, &right| compare_rows(payloads, dimension, left, right));
    let mut unique = 1usize;
    for pair in order.windows(2) {
        if compare_rows(payloads, dimension, pair[0], pair[1]) != Ordering::Equal {
            unique += 1;
        }
    }
    Ok(unique)
}

pub fn insert_dataset(dataset: &Dataset, metric: Metric) -> Result<Collection, String> {
    let mut collection = Collection::new(dataset.dimension, metric).map_err(show)?;
    for (id, ordinal) in dataset.ordinals.iter().enumerate() {
        let start = usize::try_from(*ordinal)
            .map_err(|_| "ordinal does not fit")?
            .checked_mul(dataset.dimension)
            .ok_or("row offset overflow")?;
        let end = start
            .checked_add(dataset.dimension)
            .ok_or("row end overflow")?;
        collection
            .insert(
                u64::try_from(id).map_err(|_| "id does not fit")?,
                &dataset.payloads[start..end],
            )
            .map_err(show)?;
    }
    if collection.len() != dataset.logical {
        return Err("inserted count does not match the logical count".to_string());
    }
    Ok(collection)
}

pub fn version1_bytes(collection: &Collection) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    collection.encode(&mut bytes).map_err(show)?;
    Ok(bytes)
}

pub fn packed_bytes(collection: &Collection) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    collection.encode_packed(&mut bytes).map_err(show)?;
    Ok(bytes)
}

pub fn same_hits(left: &[Hit], right: &[Hit]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left_hit, right_hit)| {
            left_hit.id == right_hit.id && left_hit.score.to_bits() == right_hit.score.to_bits()
        })
}

fn grouped_ordinals(logical: usize, unique: usize) -> Result<Vec<u32>, String> {
    if unique == 0 || unique > logical {
        return Err(
            "grouped layout needs a positive unique count no larger than logical".to_string(),
        );
    }
    let base = logical / unique;
    let extra = logical % unique;
    let mut ordinals = Vec::new();
    ordinals
        .try_reserve_exact(logical)
        .map_err(|_| "could not reserve ordinals")?;
    for object in 0..unique {
        let count = base + usize::from(object < extra);
        let ordinal = u32::try_from(object).map_err(|_| "ordinal does not fit in u32")?;
        for _ in 0..count {
            ordinals.push(ordinal);
        }
    }
    if ordinals.len() != logical {
        return Err("grouped ordinals do not cover every logical record".to_string());
    }
    Ok(ordinals)
}

fn compare_rows(payloads: &[f32], dimension: usize, left: usize, right: usize) -> Ordering {
    let left_row = &payloads[left * dimension..(left + 1) * dimension];
    let right_row = &payloads[right * dimension..(right + 1) * dimension];
    for (left_value, right_value) in left_row.iter().zip(right_row) {
        let order = left_value.to_bits().cmp(&right_value.to_bits());
        if order != Ordering::Equal {
            return order;
        }
    }
    Ordering::Equal
}

fn show(error: impl std::fmt::Debug) -> String {
    format!("{error:?}")
}
