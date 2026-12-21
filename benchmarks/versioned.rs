//! Deterministic versions for the cross-version storage benchmark.
//!
//! The generator draws finite `f32` values from [`crate::rng::SplitMix64`].
//! Payload draws and replacement selection use separate streams, so a rejected
//! duplicate draw does not change which records are replaced. Every accepted
//! payload is checked against the content ids already drawn. The expected
//! object count assumes each replacement is new; a historical payload that
//! reappears is a different workload and is not produced here.

use std::collections::HashSet;

use crate::rng::{SEED, SplitMix64};
use vectorforge::ContentId;

pub const CONFIG_BYTES: u64 = 16;

pub const STORAGE_HEADER: &str = "stage,trial,mode,version,architecture,supplied,new_objects,retained_objects,total_objects,segments,new_segment_bytes,new_manifest_bytes,total_encoded_bytes,publish_ns,reduction_vs_vfcl";
// For VFCL and VFPK, `segments` is the number of retained snapshot files and
// `new_segment_bytes` is the new snapshot. Those formats have no manifest, so
// `new_manifest_bytes` is 0. For the shared store, `segments` counts object
// segment files, `new_segment_bytes` is the new segment, and
// `new_manifest_bytes` is the new manifest.

pub const TIMING_HEADER: &str = "stage,trial,mode,version,architecture,phase,ns,queries";

/// One synthetic history. `replacements` is the count changed on every version
/// after the first. It is not a percentage the generator rounds for itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Workload {
    pub records: usize,
    pub dimension: usize,
    pub versions: usize,
    pub replacements: usize,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Advance {
    pub version: usize,
    pub replaced: Vec<usize>,
    pub repairs: u64,
    pub objects: usize,
}

pub struct Cursor {
    workload: Workload,
    payload_rng: SplitMix64,
    payloads: Vec<f32>,
    ids: Vec<ContentId>,
    seen: HashSet<ContentId>,
    next_version: usize,
    repairs: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub struct CsvReport {
    pub complete_rows: usize,
    pub partial_tail: bool,
}

impl Workload {
    pub fn check(self) -> Result<(), String> {
        if self.records == 0 {
            return Err("record count must be greater than zero".to_string());
        }
        if self.dimension == 0 {
            return Err("dimension must be greater than zero".to_string());
        }
        if self.versions == 0 {
            return Err("version count must be greater than zero".to_string());
        }
        if self.replacements > self.records {
            return Err("replacements cannot exceed the record count".to_string());
        }
        let records =
            u64::try_from(self.records).map_err(|_| "record count does not fit in u64")?;
        let dimension =
            u64::try_from(self.dimension).map_err(|_| "dimension does not fit in u64")?;
        let versions =
            u64::try_from(self.versions).map_err(|_| "version count does not fit in u64")?;
        let replacements = u64::try_from(self.replacements)
            .map_err(|_| "replacement count does not fit in u64")?;
        expected_objects(records, versions, replacements)?;
        vfcl_encoded_len(records, dimension)?;
        let _ = shared_encoded_len(records, versions, replacements, dimension)?;
        Ok(())
    }
}

impl Cursor {
    pub fn open(workload: Workload) -> Result<Self, String> {
        workload.check()?;
        let mut cursor = Self {
            workload,
            payload_rng: SplitMix64::new(workload.seed),
            payloads: vec![0.0; workload.records * workload.dimension],
            ids: Vec::with_capacity(workload.records),
            seen: HashSet::with_capacity(workload.records),
            next_version: 1,
            repairs: 0,
        };
        for index in 0..workload.records {
            let start = index * workload.dimension;
            let end = start + workload.dimension;
            cursor.repairs += draw_unique(
                &mut cursor.payload_rng,
                &mut cursor.seen,
                &mut cursor.payloads[start..end],
            )?;
            let id = ContentId::from_components(&cursor.payloads[start..end])
                .map_err(|error| error.to_string())?;
            cursor.ids.push(id);
        }
        if cursor.seen.len() != workload.records || distinct_ids(&cursor.ids) != workload.records {
            return Err("the initial version did not contain distinct payloads".to_string());
        }
        Ok(cursor)
    }

    pub fn payloads(&self) -> &[f32] {
        &self.payloads
    }

    pub fn content_ids(&self) -> &[ContentId] {
        &self.ids
    }

    pub fn objects(&self) -> usize {
        self.seen.len()
    }

    pub fn repairs(&self) -> u64 {
        self.repairs
    }

    /// Draw the next version into the same buffer. Version 1 only publishes
    /// the rows [`Self::open`] already drew.
    pub fn advance(&mut self) -> Result<Advance, String> {
        let version = self.next_version;
        if version > self.workload.versions {
            return Err("the workload has no further version".to_string());
        }
        self.next_version += 1;
        if version == 1 {
            return Ok(Advance {
                version,
                replaced: Vec::new(),
                repairs: self.repairs,
                objects: self.objects(),
            });
        }
        let mut replaced = replacement_indexes(
            self.workload.seed,
            version,
            self.workload.records,
            self.workload.replacements,
        )?;
        replaced.sort_unstable();
        let mut repairs = 0u64;
        for index in &replaced {
            let start = index * self.workload.dimension;
            let end = start + self.workload.dimension;
            repairs += draw_unique(
                &mut self.payload_rng,
                &mut self.seen,
                &mut self.payloads[start..end],
            )?;
            self.ids[*index] = ContentId::from_components(&self.payloads[start..end])
                .map_err(|error| error.to_string())?;
        }
        self.repairs += repairs;
        if distinct_ids(&self.ids) != self.workload.records {
            return Err("a version contained a repeated payload".to_string());
        }
        Ok(Advance {
            version,
            replaced,
            repairs,
            objects: self.objects(),
        })
    }
}

pub fn replacement_indexes(
    seed: u64,
    version: usize,
    records: usize,
    replacements: usize,
) -> Result<Vec<usize>, String> {
    if version < 2 {
        return Err("replacement selection starts at version 2".to_string());
    }
    if replacements > records {
        return Err("replacements cannot exceed the record count".to_string());
    }
    let mut indexes: Vec<usize> = (0..records).collect();
    let mut rng = SplitMix64::new(selection_seed(seed, version));
    for offset in 0..replacements {
        let span = records - offset;
        let pick = (rng.next_u64() as usize) % span;
        indexes.swap(offset, offset + pick);
    }
    indexes.truncate(replacements);
    Ok(indexes)
}

pub fn selection_seed(seed: u64, version: usize) -> u64 {
    seed.wrapping_add(0x5646_5631_0000_0000)
        .wrapping_add(version as u64)
}

/// `records + (versions - 1) * replacements`, when every replacement is new.
pub fn expected_objects(records: u64, versions: u64, replacements: u64) -> Result<u64, String> {
    if versions == 0 {
        return Err("version count must be greater than zero".to_string());
    }
    let later = versions
        .checked_sub(1)
        .ok_or("version subtraction overflow")?;
    let added = later
        .checked_mul(replacements)
        .ok_or("replacement object overflow")?;
    records
        .checked_add(added)
        .ok_or_else(|| "object count overflow".to_string())
}

pub fn distinct_ids(ids: &[ContentId]) -> usize {
    let mut seen = HashSet::with_capacity(ids.len());
    for id in ids {
        seen.insert(*id);
    }
    seen.len()
}

pub fn vfcl_encoded_len(records: u64, dimension: u64) -> Result<u64, String> {
    let row = 8u64
        .checked_add(dimension.checked_mul(4).ok_or("vfcl row overflow")?)
        .ok_or("vfcl row overflow")?;
    20u64
        .checked_add(records.checked_mul(row).ok_or("vfcl length overflow")?)
        .ok_or_else(|| "vfcl length overflow".to_string())
}

pub fn vfpk_encoded_len(records: u64, objects: u64, dimension: u64) -> Result<u64, String> {
    let object = 32u64
        .checked_add(dimension.checked_mul(4).ok_or("vfpk object overflow")?)
        .ok_or("vfpk object overflow")?;
    let table = objects
        .checked_mul(object)
        .ok_or("vfpk object table overflow")?;
    let references = records
        .checked_mul(12)
        .ok_or("vfpk record table overflow")?;
    28u64
        .checked_add(table)
        .and_then(|sum| sum.checked_add(references))
        .ok_or_else(|| "vfpk length overflow".to_string())
}

pub fn segment_encoded_len(objects: u64, dimension: u64) -> Result<u64, String> {
    let object = 32u64
        .checked_add(dimension.checked_mul(4).ok_or("segment object overflow")?)
        .ok_or("segment object overflow")?;
    let table = objects
        .checked_mul(object)
        .ok_or("segment table overflow")?;
    52u64
        .checked_add(table)
        .ok_or_else(|| "segment length overflow".to_string())
}

pub fn manifest_encoded_len(records: u64) -> Result<u64, String> {
    60u64
        .checked_add(records.checked_mul(40).ok_or("manifest length overflow")?)
        .ok_or_else(|| "manifest length overflow".to_string())
}

/// Config, one initial segment, one segment per later batch of new objects,
/// and one manifest per version. A zero replacement count keeps a single segment.
pub fn shared_encoded_len(
    records: u64,
    versions: u64,
    replacements: u64,
    dimension: u64,
) -> Result<u64, String> {
    if versions == 0 {
        return Err("version count must be greater than zero".to_string());
    }
    let mut total = CONFIG_BYTES
        .checked_add(segment_encoded_len(records, dimension)?)
        .ok_or("shared length overflow")?;
    if replacements > 0 {
        let later = versions
            .checked_sub(1)
            .ok_or("version subtraction overflow")?;
        let segment = segment_encoded_len(replacements, dimension)?;
        total = total
            .checked_add(
                later
                    .checked_mul(segment)
                    .ok_or("shared segment overflow")?,
            )
            .ok_or("shared length overflow")?;
    }
    let manifests = versions
        .checked_mul(manifest_encoded_len(records)?)
        .ok_or("shared manifest overflow")?;
    total
        .checked_add(manifests)
        .ok_or_else(|| "shared length overflow".to_string())
}

pub fn percent_reduction(baseline: u64, actual: u64) -> Result<f64, String> {
    if baseline == 0 {
        return Err("reduction baseline is zero".to_string());
    }
    Ok((1.0 - (actual as f64) / (baseline as f64)) * 100.0)
}

pub fn finished_data_rows(text: &str, header: &str) -> Result<CsvReport, String> {
    if text.is_empty() {
        return Ok(CsvReport {
            complete_rows: 0,
            partial_tail: false,
        });
    }
    let partial_tail = !text.ends_with('\n');
    let mut lines = text.split_inclusive('\n');
    let Some(first) = lines.next() else {
        return Ok(CsvReport {
            complete_rows: 0,
            partial_tail,
        });
    };
    if first.trim_end_matches(['\r', '\n']) != header {
        return Err("csv header does not match".to_string());
    }
    let columns = header.split(',').count();
    let mut complete_rows = 0usize;
    for line in lines {
        let body = line.trim_end_matches(['\r', '\n']);
        if body.is_empty() && line.ends_with('\n') {
            return Err("csv contains an empty row".to_string());
        }
        if !line.ends_with('\n') {
            if body.is_empty() {
                break;
            }
            return Ok(CsvReport {
                complete_rows,
                partial_tail: true,
            });
        }
        if body.split(',').count() != columns {
            return Err("csv row has the wrong column count".to_string());
        }
        complete_rows += 1;
    }
    Ok(CsvReport {
        complete_rows,
        partial_tail,
    })
}

pub fn primary_workload() -> Workload {
    Workload {
        records: 50_000,
        dimension: 768,
        versions: 10,
        replacements: 2_500,
        seed: SEED,
    }
}

fn draw_unique(
    rng: &mut SplitMix64,
    seen: &mut HashSet<ContentId>,
    row: &mut [f32],
) -> Result<u64, String> {
    for extra in 0..128 {
        for component in row.iter_mut() {
            *component = rng.next_unit();
        }
        let id = ContentId::from_components(row).map_err(|error| error.to_string())?;
        if seen.insert(id) {
            return Ok(u64::try_from(extra).map_err(|_| "repair count overflow")?);
        }
    }
    Err("a unique payload was not found in 128 draws".to_string())
}
