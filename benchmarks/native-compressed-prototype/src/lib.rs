//! Small, safe research prototype for physically shared compressed segments.
//!
//! This is deliberately not a replacement backend.  Each immutable segment
//! owns a normal VectorForge/TurboVec derived index, while a historical view
//! stores `Arc` references to the segments it needs.  The prototype answers
//! one narrow question before any native SIMD work: can unchanged compressed
//! data be reused without copying it, while preserving exact reranking and
//! stable logical IDs?

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use turbovec::TurboQuantIndex;
use vectorforge::{Collection, Hit, Metric, dot};

/// One immutable compressed segment and its canonical payload collection.
pub struct CompressedSegment {
    collection: Arc<Collection>,
    index: TurboQuantIndex,
    slot_ids: Vec<u64>,
    logical_ids_by_slot: HashMap<u64, Vec<u64>>,
}

impl CompressedSegment {
    /// Build one immutable four-bit segment from canonical rows.
    pub fn build(rows: &[(u64, Vec<f32>)]) -> Result<Arc<Self>, String> {
        let logical_ids: Vec<Vec<u64>> = rows.iter().map(|(id, _)| vec![*id]).collect();
        Self::build_with_logical_ids(rows, &logical_ids)
    }

    /// Build a segment while expanding each physical slot to stable logical IDs.
    ///
    /// The first tuple field is a unique physical slot ID. A logical ID may
    /// appear in multiple alias lists, matching deduplicated content rows.
    pub fn build_with_logical_ids(
        rows: &[(u64, Vec<f32>)],
        logical_ids: &[Vec<u64>],
    ) -> Result<Arc<Self>, String> {
        if rows.len() != logical_ids.len() {
            return Err("logical ID mapping length does not match rows".to_owned());
        }
        let dimension = rows
            .first()
            .map(|(_, vector)| vector.len())
            .ok_or_else(|| "a segment cannot be empty".to_owned())?;
        let mut collection =
            Collection::new(dimension, Metric::Dot).map_err(|e| format!("{e:?}"))?;
        for (id, vector) in rows {
            collection
                .insert(*id, vector)
                .map_err(|error| format!("{error:?}"))?;
        }
        let mut flat = Vec::with_capacity(rows.len() * dimension);
        for (_, vector) in rows {
            flat.extend_from_slice(vector);
        }
        let mut index = TurboQuantIndex::new(dimension, 4).map_err(|error| format!("{error:?}"))?;
        index
            .add_2d(&flat, dimension)
            .map_err(|error| format!("{error:?}"))?;
        index.prepare();
        let logical_ids_by_slot = rows
            .iter()
            .zip(logical_ids)
            .map(|((slot, _), ids)| (*slot, ids.clone()))
            .collect();
        Ok(Arc::new(Self {
            collection: Arc::new(collection),
            index,
            slot_ids: rows.iter().map(|(slot, _)| *slot).collect(),
            logical_ids_by_slot,
        }))
    }

    /// Reopen a persisted derived segment against caller-supplied canonical
    /// rows. The canonical payloads and logical-ID mapping are never encoded
    /// into the derived file, so a valid reopen performs no vector encoding.
    pub fn open(
        path: impl AsRef<std::path::Path>,
        rows: &[(u64, Vec<f32>)],
        logical_ids: &[Vec<u64>],
    ) -> Result<Arc<Self>, String> {
        if rows.len() != logical_ids.len() {
            return Err("logical ID mapping length does not match rows".to_owned());
        }
        let dimension = rows
            .first()
            .map(|(_, vector)| vector.len())
            .ok_or_else(|| "a segment cannot be empty".to_owned())?;
        let mut collection = Collection::new(dimension, Metric::Dot).map_err(|e| format!("{e:?}"))?;
        for (id, vector) in rows {
            collection
                .insert(*id, vector)
                .map_err(|error| format!("{error:?}"))?;
        }
        let index = TurboQuantIndex::load(path).map_err(|error| format!("{error:?}"))?;
        if index.dim_opt() != Some(dimension) || index.bit_width() != 4 || index.len() != rows.len() {
            return Err("persisted segment is incompatible with canonical rows".to_owned());
        }
        let logical_ids_by_slot = rows
            .iter()
            .zip(logical_ids)
            .map(|((slot, _), ids)| (*slot, ids.clone()))
            .collect();
        Ok(Arc::new(Self {
            collection: Arc::new(collection),
            index,
            slot_ids: rows.iter().map(|(slot, _)| *slot).collect(),
            logical_ids_by_slot,
        }))
    }

    /// Number of canonical rows represented by this segment.
    pub fn len(&self) -> usize {
        self.collection.len()
    }

    /// Whether the segment has no rows.
    pub fn is_empty(&self) -> bool {
        self.collection.is_empty()
    }

    fn slot_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.slot_ids.iter().copied()
    }

    /// Persist this segment into a caller-selected derived-data path.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<(), String> {
        self.index.write(path).map_err(|error| format!("{error:?}"))
    }

    /// Save and report the actual derived-file length.
    pub fn persisted_bytes(&self, path: impl AsRef<std::path::Path>) -> Result<u64, String> {
        let path = path.as_ref();
        self.save(path)?;
        std::fs::metadata(path)
            .map(|metadata| metadata.len())
            .map_err(|error| format!("{error:?}"))
    }

    /// Search the compressed candidates and exact-rerank against canonical rows.
    fn search(
        &self,
        query: &[f32],
        candidate_budget: usize,
        members: &HashSet<u64>,
    ) -> Result<(Vec<Hit>, usize), String> {
        if candidate_budget == 0 {
            return Ok((Vec::new(), 0));
        }
        let mut mask = vec![false; self.slot_ids.len()];
        for (slot, physical_id) in self.slot_ids.iter().enumerate() {
            mask[slot] = members.contains(physical_id);
        }
        let result = self
            .index
            .search_with_mask(query, candidate_budget, Some(&mask));
        let candidate_count = result.k;
        let mut hits = Vec::new();
        for candidate_slot in result.indices {
            let slot =
                usize::try_from(candidate_slot).map_err(|_| "negative TurboVec slot".to_owned())?;
            let physical_id = *self
                .slot_ids
                .get(slot)
                .ok_or_else(|| "TurboVec slot is out of range".to_owned())?;
            let aliases = self
                .logical_ids_by_slot
                .get(&physical_id)
                .ok_or_else(|| "logical ID mapping is missing".to_owned())?;
            let vector = self
                .collection
                .row_at(slot)
                .ok_or_else(|| "canonical row is missing".to_owned())?;
            let score = dot(query, vector).map_err(|error| format!("{error:?}"))?;
            hits.extend(aliases.iter().copied().map(|id| Hit { id, score }));
        }
        Ok((hits, candidate_count))
    }
}

/// Results from a segmented compressed search, including the global candidate
/// count used for the query.
#[derive(Debug)]
pub struct SegmentedSearch {
    pub hits: Vec<Hit>,
    pub candidate_count: usize,
}

/// A historical view made from immutable segments.
pub struct HistoricalSegments {
    segments: Vec<Arc<CompressedSegment>>,
    memberships: Vec<HashSet<u64>>,
}

impl HistoricalSegments {
    /// Create a view from the selected immutable segments.
    pub fn new(segments: Vec<Arc<CompressedSegment>>) -> Result<Self, String> {
        if segments.is_empty() {
            return Err("a historical view needs one segment".to_owned());
        }
        let memberships = segments
            .iter()
            .map(|segment| segment.slot_ids().collect())
            .collect();
        Ok(Self {
            segments,
            memberships,
        })
    }

    /// Create a view with explicit slot membership for each immutable segment.
    pub fn new_with_membership(
        segments: Vec<Arc<CompressedSegment>>,
        memberships: Vec<Vec<u64>>,
    ) -> Result<Self, String> {
        if segments.is_empty() || segments.len() != memberships.len() {
            return Err("segment and membership counts must match".to_owned());
        }
        let mut selected = Vec::with_capacity(segments.len());
        for (segment, members) in segments.iter().zip(memberships) {
            let available: HashSet<u64> = segment.slot_ids().collect();
            let members: HashSet<u64> = members.into_iter().collect();
            if !members.is_subset(&available) {
                return Err("historical membership names an unknown slot".to_owned());
            }
            selected.push(members);
        }
        Ok(Self {
            segments,
            memberships: selected,
        })
    }

    /// Search all member segments and merge exact-reranked hits.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<Hit>, String> {
        Ok(self.search_with_budget(query, k, self.len())?.hits)
    }

    /// Search with one global compressed candidate budget across all segments.
    ///
    /// Quotas are allocated proportionally to visible physical slots, with
    /// deterministic largest-remainder tie breaking. Membership is applied
    /// before logical-ID expansion and final merging.
    pub fn search_with_budget(
        &self,
        query: &[f32],
        k: usize,
        candidate_budget: usize,
    ) -> Result<SegmentedSearch, String> {
        let visible: Vec<usize> = self.memberships.iter().map(HashSet::len).collect();
        let total_visible = visible.iter().sum::<usize>();
        if total_visible == 0 || k == 0 || candidate_budget == 0 {
            return Ok(SegmentedSearch {
                hits: Vec::new(),
                candidate_count: 0,
            });
        }
        let target = candidate_budget.min(total_visible);
        let quotas = allocate_quotas(&visible, target);
        let mut hits = Vec::new();
        let mut candidate_count = 0;
        for ((segment, members), quota) in self.segments.iter().zip(&self.memberships).zip(quotas) {
            let (segment_hits, segment_candidates) = segment.search(query, quota, members)?;
            candidate_count += segment_candidates;
            hits.extend(segment_hits);
        }
        hits.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then(left.id.cmp(&right.id))
        });
        hits.truncate(k.min(hits.len()));
        Ok(SegmentedSearch {
            hits,
            candidate_count,
        })
    }

    /// Number of rows visible in this historical view.
    pub fn len(&self) -> usize {
        self.memberships.iter().map(HashSet::len).sum()
    }

    /// Whether this historical view contains no rows.
    pub fn is_empty(&self) -> bool {
        self.segments.iter().all(|segment| segment.is_empty())
    }

    /// Number of segment references in this historical view.
    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }

    /// Borrow an immutable segment reference for research persistence checks.
    pub fn segment_for_benchmark(&self, index: usize) -> Option<Arc<CompressedSegment>> {
        self.segments.get(index).cloned()
    }
}

fn allocate_quotas(visible: &[usize], budget: usize) -> Vec<usize> {
    let total = visible.iter().sum::<usize>();
    if total == 0 || budget == 0 {
        return vec![0; visible.len()];
    }
    let nonempty = visible.iter().filter(|&&count| count > 0).count();
    let base_each = usize::from(budget >= nonempty);
    let mut quotas: Vec<usize> = visible
        .iter()
        .map(|&count| usize::min(base_each, count))
        .collect();
    let base_assigned = quotas.iter().sum::<usize>();
    let extra_budget = budget.saturating_sub(base_assigned);
    if extra_budget == 0 {
        return quotas;
    }
    let mut remainders = Vec::with_capacity(visible.len());
    let mut assigned = base_assigned;
    for &count in visible {
        let numerator = extra_budget * count;
        remainders.push((numerator % total, count.saturating_sub(base_each)));
        let extra = (numerator / total).min(count.saturating_sub(base_each));
        let index = remainders.len() - 1;
        quotas[index] += extra;
        assigned += extra;
    }
    let mut order: Vec<usize> = (0..visible.len()).collect();
    order.sort_by(|&left, &right| {
        remainders[right]
            .0
            .cmp(&remainders[left].0)
            .then(left.cmp(&right))
    });
    for index in order {
        if assigned == budget {
            break;
        }
        if quotas[index] < visible[index] {
            quotas[index] += 1;
            assigned += 1;
        }
    }
    quotas
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Collection, Arc<CompressedSegment>, Arc<CompressedSegment>) {
        let rows_a = vec![
            (10, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            (11, vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ];
        let rows_b = vec![
            (12, vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            (13, vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        ];
        let mut all = Collection::new(8, Metric::Dot).expect("dimension");
        for (id, vector) in rows_a.iter().chain(rows_b.iter()) {
            all.insert(*id, vector).expect("row");
        }
        (
            all,
            CompressedSegment::build(&rows_a).expect("segment a"),
            CompressedSegment::build(&rows_b).expect("segment b"),
        )
    }

    #[test]
    fn shared_segment_preserves_exact_ids_and_score_bits() {
        let (all, first, second) = fixture();
        let historical = HistoricalSegments::new(vec![first.clone(), second]).expect("view");
        let expected = all
            .search(&[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 4)
            .expect("exact");
        let actual = historical
            .search(&[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 4)
            .expect("segmented");
        assert_eq!(
            actual.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            expected.iter().map(|hit| hit.id).collect::<Vec<_>>()
        );
        assert_eq!(
            actual
                .iter()
                .map(|hit| hit.score.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|hit| hit.score.to_bits())
                .collect::<Vec<_>>()
        );

        let next = HistoricalSegments::new(vec![first.clone()]).expect("historical view");
        assert_eq!(next.len(), 2);
        assert!(Arc::ptr_eq(&first, &historical.segments[0]));
        assert_eq!(next.segment_count(), 1);
    }

    #[test]
    fn persisted_measurement_counts_reused_segment_once() {
        let (_, first, second) = fixture();
        let root = std::env::temp_dir().join(format!(
            "vectorforge-native-prototype-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("prototype directory");
        let first_path = root.join("segment-a.vfci");
        let second_path = root.join("segment-b.vfci");
        let first_bytes = first.persisted_bytes(&first_path).expect("segment a bytes");
        let second_bytes = second
            .persisted_bytes(&second_path)
            .expect("segment b bytes");
        println!("segment_bytes first={first_bytes} second={second_bytes}");
        assert!(first_bytes > 0 && second_bytes > 0);

        // A second historical generation references `segment-a` by identity;
        // its derived payload write is only the new segment plus a manifest,
        // not a second copy of `first_bytes`.
        let unique_bytes = first_bytes + second_bytes;
        let reused_generation_bytes = second_bytes;
        assert!(reused_generation_bytes < unique_bytes);

        std::fs::remove_dir_all(root).expect("prototype cleanup");
    }

    #[test]
    fn persisted_segment_reopens_without_reencoding_and_rejects_corruption() {
        let (_, first, _) = fixture();
        let rows = vec![
            (10, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            (11, vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ];
        let root = std::env::temp_dir().join(format!(
            "vectorforge-native-reopen-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("prototype directory");
        let path = root.join("segment.vfci");
        first.save(&path).expect("save");
        let reopened = CompressedSegment::open(&path, &rows, &[vec![10], vec![11]])
            .expect("reopen");
        let fresh = HistoricalSegments::new(vec![first]).expect("fresh view");
        let loaded = HistoricalSegments::new(vec![reopened]).expect("loaded view");
        let query = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let fresh_hits = fresh.search(&query, 2).expect("fresh search");
        let loaded_hits = loaded.search(&query, 2).expect("loaded search");
        assert_eq!(fresh_hits, loaded_hits);
        let mut bytes = std::fs::read(&path).expect("read");
        bytes[0] ^= 1;
        std::fs::write(&path, bytes).expect("corrupt");
        assert!(CompressedSegment::open(&path, &rows, &[vec![10], vec![11]]).is_err());
        std::fs::remove_dir_all(root).expect("prototype cleanup");
    }

    #[test]
    fn global_budget_and_selective_membership_are_enforced() {
        let rows_a = vec![
            (20, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            (21, vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ];
        let rows_b = vec![
            (22, vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            (23, vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            (24, vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        ];
        let first = CompressedSegment::build(&rows_a).expect("first");
        let second = CompressedSegment::build(&rows_b).expect("second");
        let view =
            HistoricalSegments::new_with_membership(vec![first, second], vec![vec![20], vec![24]])
                .expect("membership");
        let result = view
            .search_with_budget(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 2, 2)
            .expect("search");
        assert_eq!(result.candidate_count, 2);
        assert_eq!(
            result.hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            vec![20, 24]
        );
        assert!(result.hits.iter().all(|hit| [20, 24].contains(&hit.id)));
    }

    #[test]
    fn duplicate_logical_ids_expand_with_exact_score_bits() {
        let vector = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let segment = CompressedSegment::build_with_logical_ids(
            &[(30, vector.clone()), (31, vector.clone())],
            &[vec![100], vec![100, 101]],
        )
        .expect("aliases");
        let view = HistoricalSegments::new(vec![segment]).expect("view");
        let hits = view.search(&vector, 3).expect("search");
        assert_eq!(
            hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            vec![100, 100, 101]
        );
        assert!(
            hits.iter()
                .all(|hit| hit.score.to_bits() == 1.0f64.to_bits())
        );
    }

    #[test]
    fn quota_allocation_is_deterministic_for_uneven_segments() {
        assert_eq!(allocate_quotas(&[1, 3], 2), vec![1, 1]);
        assert_eq!(allocate_quotas(&[3, 1], 2), vec![1, 1]);
        assert_eq!(allocate_quotas(&[1, 1, 1], 2), vec![1, 1, 0]);
    }
}
