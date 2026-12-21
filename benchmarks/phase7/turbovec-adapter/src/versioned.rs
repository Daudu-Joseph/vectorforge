//! Non-production prototype for one compressed index shared by immutable
//! logical snapshots. Payload identity and logical identity remain separate.

use std::collections::{BTreeMap, HashMap, HashSet};

use turbovec::TurboQuantIndex;
use vectorforge::{Collection, ContentId, Hit, Metric};

#[derive(Debug)]
pub enum PrototypeError {
    Invalid(String),
    Index(String),
    MissingVersion,
}

#[derive(Clone, Debug)]
pub enum Change {
    Append { id: u64, vector: Vec<f32> },
    Replace { id: u64, vector: Vec<f32> },
    Delete { id: u64 },
}

/// A prototype whose physical TurboVec slots are append-only. Each named
/// version owns a complete logical-id to ContentId membership snapshot.
pub struct VersionedCompressedIndex {
    dimension: usize,
    index: TurboQuantIndex,
    slot_by_content: HashMap<ContentId, usize>,
    content_by_slot: Vec<ContentId>,
    payload_by_content: HashMap<ContentId, Vec<f32>>,
    versions: BTreeMap<String, BTreeMap<u64, ContentId>>,
}

impl VersionedCompressedIndex {
    pub fn new(dimension: usize) -> Result<Self, PrototypeError> {
        let index = TurboQuantIndex::new(dimension, 4)
            .map_err(|error| PrototypeError::Index(format!("{error:?}")))?;
        Ok(Self {
            dimension,
            index,
            slot_by_content: HashMap::new(),
            content_by_slot: Vec::new(),
            payload_by_content: HashMap::new(),
            versions: BTreeMap::new(),
        })
    }

    /// Apply changes to a parent snapshot and publish a new in-memory name.
    /// Validation completes before compressed rows are appended. Any new
    /// compressed rows are private until the final membership is published.
    pub fn publish(
        &mut self,
        name: impl Into<String>,
        parent: Option<&str>,
        changes: &[Change],
    ) -> Result<(), PrototypeError> {
        let name = name.into();
        if name.is_empty() || self.versions.contains_key(&name) {
            return Err(PrototypeError::Invalid("version name must be new".into()));
        }
        let mut membership = match parent {
            Some(parent) => self
                .versions
                .get(parent)
                .cloned()
                .ok_or(PrototypeError::MissingVersion)?,
            None => BTreeMap::new(),
        };

        let mut new_payloads = Vec::<(ContentId, Vec<f32>)>::new();
        let mut pending = HashSet::new();
        for change in changes {
            match change {
                Change::Append { id, vector } => {
                    if membership.contains_key(id) {
                        return Err(PrototypeError::Invalid(format!("logical id {id} exists")));
                    }
                    let content = self.validate_vector(vector)?;
                    membership.insert(*id, content);
                    self.queue_payload(content, vector, &mut pending, &mut new_payloads);
                }
                Change::Replace { id, vector } => {
                    if !membership.contains_key(id) {
                        return Err(PrototypeError::Invalid(format!(
                            "logical id {id} is absent"
                        )));
                    }
                    let content = self.validate_vector(vector)?;
                    membership.insert(*id, content);
                    self.queue_payload(content, vector, &mut pending, &mut new_payloads);
                }
                Change::Delete { id } => {
                    if membership.remove(id).is_none() {
                        return Err(PrototypeError::Invalid(format!(
                            "logical id {id} is absent"
                        )));
                    }
                }
            }
        }

        for (content, vector) in new_payloads {
            self.index.add(&vector);
            self.index.prepare();
            let slot = self.content_by_slot.len();
            self.content_by_slot.push(content);
            self.slot_by_content.insert(content, slot);
            self.payload_by_content.insert(content, vector);
        }
        self.versions.insert(name, membership);
        Ok(())
    }

    /// Approximate candidate selection followed by the public exact f64 dot
    /// contract. `candidate_count == physical_len` is useful for correctness
    /// fixtures; smaller limits are approximate and can miss visible rows
    /// after snapshot filtering.
    pub fn search(
        &self,
        version: &str,
        query: &[f32],
        k: usize,
        candidate_count: usize,
    ) -> Result<Vec<Hit>, PrototypeError> {
        let membership = self
            .versions
            .get(version)
            .ok_or(PrototypeError::MissingVersion)?;
        self.validate_query(query, k)?;
        if membership.is_empty() {
            return Ok(Vec::new());
        }
        let count = candidate_count.max(k).min(self.content_by_slot.len());
        let result = self.index.search(query, count);
        let slots = result
            .indices
            .iter()
            .take(result.k)
            .map(|slot| {
                usize::try_from(*slot)
                    .map_err(|_| PrototypeError::Index("negative TurboVec slot".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.rerank_slots(membership, query, k, slots)
    }

    /// Membership-aware candidate selection. The bitmap has one bit per
    /// immutable physical slot, so nonmembers are excluded before top-N
    /// selection. The candidate budget expands until `k` logical hits are
    /// available or every visible unique payload has been considered. Only
    /// the latter exhaustive case guarantees exact top-k after reranking.
    pub fn search_masked(
        &self,
        version: &str,
        query: &[f32],
        k: usize,
        candidate_budget: usize,
    ) -> Result<Vec<Hit>, PrototypeError> {
        let membership = self
            .versions
            .get(version)
            .ok_or(PrototypeError::MissingVersion)?;
        self.validate_query(query, k)?;
        if membership.is_empty() {
            return Ok(Vec::new());
        }

        let mut mask = vec![false; self.content_by_slot.len()];
        for content in membership.values() {
            let slot = *self
                .slot_by_content
                .get(content)
                .ok_or_else(|| PrototypeError::Index("content slot is missing".into()))?;
            let Some(visible) = mask.get_mut(slot) else {
                return Err(PrototypeError::Index("content slot is out of range".into()));
            };
            *visible = true;
        }
        let visible_unique = mask.iter().filter(|visible| **visible).count();
        if visible_unique == 0 {
            return Ok(Vec::new());
        }

        let wanted = k.min(membership.len());
        let mut budget = candidate_budget.max(1).min(visible_unique);
        loop {
            let result = self
                .index
                .try_search_with_mask(query, budget, Some(&mask))
                .map_err(|error| PrototypeError::Index(format!("masked search: {error:?}")))?;
            let slots = result
                .indices
                .iter()
                .take(result.k)
                .map(|slot| {
                    usize::try_from(*slot)
                        .map_err(|_| PrototypeError::Index("negative TurboVec slot".into()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let hits = self.rerank_slots(membership, query, k, slots)?;
            if hits.len() >= wanted || budget == visible_unique {
                return Ok(hits);
            }
            budget = budget.saturating_mul(2).max(budget + 1).min(visible_unique);
        }
    }

    fn validate_query(&self, query: &[f32], k: usize) -> Result<(), PrototypeError> {
        let validation = Collection::new(self.dimension, Metric::Dot)
            .map_err(|error| PrototypeError::Invalid(format!("{error:?}")))?;
        validation
            .search(query, k)
            .map(|_| ())
            .map_err(|error| PrototypeError::Invalid(format!("{error:?}")))
    }

    fn rerank_slots(
        &self,
        membership: &BTreeMap<u64, ContentId>,
        query: &[f32],
        k: usize,
        slots: impl IntoIterator<Item = usize>,
    ) -> Result<Vec<Hit>, PrototypeError> {
        let mut hits = Vec::new();
        for slot in slots {
            let content = *self
                .content_by_slot
                .get(slot)
                .ok_or_else(|| PrototypeError::Index("slot mapping is missing".into()))?;
            let Some(vector) = self.payload_by_content.get(&content) else {
                return Err(PrototypeError::Index("content payload is missing".into()));
            };
            let score = query
                .iter()
                .zip(vector)
                .fold(0.0f64, |sum, (&q, &x)| sum + f64::from(q) * f64::from(x));
            hits.extend(
                membership
                    .iter()
                    .filter_map(|(&id, &cid)| (cid == content).then_some(Hit { id, score })),
            );
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        hits.truncate(k);
        Ok(hits)
    }

    pub fn unique_content_count(&self) -> usize {
        self.content_by_slot.len()
    }

    pub fn version_len(&self, version: &str) -> Option<usize> {
        self.versions.get(version).map(BTreeMap::len)
    }

    fn validate_vector(&self, vector: &[f32]) -> Result<ContentId, PrototypeError> {
        if vector.len() != self.dimension {
            return Err(PrototypeError::Invalid("dimension mismatch".into()));
        }
        ContentId::from_components(vector)
            .map_err(|error| PrototypeError::Invalid(error.to_string()))
    }

    fn queue_payload(
        &self,
        content: ContentId,
        vector: &[f32],
        pending: &mut HashSet<ContentId>,
        queue: &mut Vec<(ContentId, Vec<f32>)>,
    ) {
        if !self.slot_by_content.contains_key(&content) && pending.insert(content) {
            queue.push((content, vector.to_vec()));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::{Change, VersionedCompressedIndex};
    use vectorforge::{Collection, ContentId, Metric};

    fn vector(first: f32, second: f32) -> Vec<f32> {
        vec![first, second, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    fn base_changes() -> Vec<Change> {
        vec![
            Change::Append {
                id: 2,
                vector: vector(0.8, 0.6),
            },
            Change::Append {
                id: 4,
                vector: vector(0.8, 0.6),
            },
            Change::Append {
                id: 7,
                vector: vector(0.75, 0.65),
            },
            Change::Append {
                id: 9,
                vector: vector(0.7, 0.7),
            },
            Change::Append {
                id: 10,
                vector: vector(0.6, 0.8),
            },
            Change::Append {
                id: 12,
                vector: vector(0.5, 0.9),
            },
        ]
    }

    fn ranked_ids(hits: &[vectorforge::Hit]) -> Vec<(u64, u64)> {
        hits.iter()
            .map(|hit| (hit.id, hit.score.to_bits()))
            .collect()
    }

    fn recall(ids: &HashSet<u64>, truth: &[(u64, u64)]) -> f64 {
        truth.iter().filter(|(id, _)| ids.contains(id)).count() as f64 / truth.len() as f64
    }

    fn exact_rows(rows: &[(u64, Vec<f32>)], query: &[f32], k: usize) -> Vec<(u64, u64)> {
        let mut collection = Collection::new(query.len(), Metric::Dot).expect("collection");
        for (id, vector) in rows {
            collection.insert(*id, vector).expect("valid row");
        }
        collection
            .search(query, k)
            .expect("valid query")
            .into_iter()
            .map(|hit| (hit.id, hit.score.to_bits()))
            .collect()
    }

    #[test]
    fn append_delete_replace_keep_historical_membership_and_reuse_payloads() {
        let (a, b, c, d) = (
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        let mut index = VersionedCompressedIndex::new(8).expect("index");
        index
            .publish(
                "v1",
                None,
                &[
                    Change::Append {
                        id: 1,
                        vector: a.clone(),
                    },
                    Change::Append {
                        id: 2,
                        vector: b.clone(),
                    },
                ],
            )
            .expect("v1");
        assert_eq!(index.unique_content_count(), 2);

        index
            .publish(
                "v2",
                Some("v1"),
                &[
                    Change::Append {
                        id: 3,
                        vector: c.clone(),
                    },
                    Change::Delete { id: 2 },
                ],
            )
            .expect("v2");
        assert_eq!(
            index.unique_content_count(),
            2,
            "duplicate ContentId reused"
        );
        index
            .publish(
                "v3",
                Some("v2"),
                &[Change::Replace {
                    id: 1,
                    vector: d.clone(),
                }],
            )
            .expect("v3");
        assert_eq!(index.unique_content_count(), 3);
        assert_eq!(index.version_len("v1"), Some(2));
        assert_eq!(index.version_len("v2"), Some(2));
        assert_eq!(index.version_len("v3"), Some(2));

        let q = [1.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let all = index.unique_content_count();
        for (name, rows) in [
            ("v1", vec![(1, a.clone()), (2, b.clone())]),
            ("v2", vec![(1, a.clone()), (3, c.clone())]),
            ("v3", vec![(1, d.clone()), (3, c.clone())]),
        ] {
            let actual: Vec<_> = index
                .search(name, &q, 10, all)
                .expect("search")
                .into_iter()
                .map(|hit| (hit.id, hit.score.to_bits()))
                .collect();
            assert_eq!(actual, exact_rows(&rows, &q, 10), "version {name}");
        }
    }

    #[test]
    fn logical_duplicates_fan_out_and_exact_search_matches_collection() {
        let same = vec![1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0];
        let other = vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut index = VersionedCompressedIndex::new(8).expect("index");
        index
            .publish(
                "base",
                None,
                &[
                    Change::Append {
                        id: 11,
                        vector: same.clone(),
                    },
                    Change::Append {
                        id: 7,
                        vector: same.clone(),
                    },
                    Change::Append {
                        id: 19,
                        vector: other.clone(),
                    },
                ],
            )
            .expect("publish");
        assert_eq!(index.unique_content_count(), 2);
        let q = [1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0];
        let actual: Vec<_> = index
            .search("base", &q, 3, 3)
            .expect("search")
            .into_iter()
            .map(|hit| (hit.id, hit.score.to_bits()))
            .collect();
        assert_eq!(
            actual,
            exact_rows(&[(11, same.clone()), (7, same), (19, other)], &q, 3)
        );
    }

    #[test]
    fn masked_candidates_avoid_historical_starvation_and_preserve_versions() {
        let q = vector(1.0, 0.0);
        let mut index = VersionedCompressedIndex::new(8).expect("index");
        let base = base_changes();
        index.publish("v1", None, &base).expect("v1");

        let mut next = vec![
            Change::Delete { id: 2 },
            Change::Replace {
                id: 9,
                vector: vector(0.0, 1.0),
            },
        ];
        for i in 0..64 {
            // These are much nearer to q than any v1 member. Distinct tiny
            // second coordinates keep separate physical ContentId slots.
            next.push(Change::Append {
                id: 100 + i,
                vector: vector(1.0, (i as f32 + 1.0) * 0.0001),
            });
        }
        index.publish("v2", Some("v1"), &next).expect("v2");

        let old_rows = [
            (2, vector(0.8, 0.6)),
            (4, vector(0.8, 0.6)),
            (7, vector(0.75, 0.65)),
            (9, vector(0.7, 0.7)),
            (10, vector(0.6, 0.8)),
            (12, vector(0.5, 0.9)),
        ];
        let old_truth = exact_rows(&old_rows, &q, 4);
        let old_members: HashSet<_> = old_rows.iter().map(|(id, _)| *id).collect();

        // A global top-4 followed by filtering is allowed to starve v1.
        let global = index.search("v1", &q, 4, 4).expect("global candidates");
        assert!(
            global.len() < 4,
            "adversarial fixture lost its starvation pressure"
        );
        assert!(global.iter().all(|hit| old_members.contains(&hit.id)));

        // Measure the one-candidate mask separately from the adaptive final
        // search. A single unique compressed payload cannot cover the four
        // exact logical winners (the duplicate can expand to at most two).
        let mut mask = vec![false; index.content_by_slot.len()];
        for content in index.versions["v1"].values() {
            mask[index.slot_by_content[content]] = true;
        }
        let one = index
            .index
            .try_search_with_mask(&q, 1, Some(&mask))
            .expect("one masked candidate");
        let one_content = index.content_by_slot[one.indices[0] as usize];
        let candidate_ids: HashSet<_> = index.versions["v1"]
            .iter()
            .filter_map(|(&id, &content)| (content == one_content).then_some(id))
            .collect();
        let candidate_recall = recall(&candidate_ids, &old_truth);
        assert!(candidate_recall < 1.0);

        // Adaptive membership search returns enough logical rows, while its
        // finite budget remains approximate. Exhausting visible unique rows
        // reproduces exact top-k and exact score bits.
        let expanded = index
            .search_masked("v1", &q, 4, 1)
            .expect("expanded masked search");
        assert_eq!(expanded.len(), 4);
        assert!(expanded.iter().all(|hit| old_members.contains(&hit.id)));
        let expanded_recall = recall(&expanded.iter().map(|hit| hit.id).collect(), &old_truth);

        let visible_unique = index.versions["v1"]
            .values()
            .copied()
            .collect::<HashSet<ContentId>>()
            .len();
        let exhaustive = index
            .search_masked("v1", &q, 4, visible_unique)
            .expect("exhaustive mask");
        assert_eq!(ranked_ids(&exhaustive), old_truth);

        // A separate index containing only v1 is a fourth comparison point.
        let mut version_index = VersionedCompressedIndex::new(8).expect("version index");
        version_index
            .publish("v1", None, &base)
            .expect("version-only build");
        let version_specific = version_index
            .search("v1", &q, 4, version_index.unique_content_count())
            .expect("version-specific search");
        assert_eq!(ranked_ids(&version_specific), old_truth);

        // The v1 snapshot is unchanged by v2 publication. v2's deleted id is
        // absent and the replacement is visible with its new exact score.
        assert_eq!(
            ranked_ids(
                &index
                    .search_masked("v1", &q, 4, visible_unique)
                    .expect("old v1")
            ),
            old_truth
        );
        let v2_members: HashSet<_> = index.versions["v2"].keys().copied().collect();
        assert!(!v2_members.contains(&2));
        let replaced = index
            .search_masked("v2", &vector(0.0, 1.0), 1, index.version_len("v2").unwrap())
            .expect("replacement query");
        assert_eq!(replaced.first().map(|hit| hit.id), Some(9));
        assert_eq!(replaced[0].score.to_bits(), 1.0f64.to_bits());

        // The exact tie between duplicate content rows remains ordered by id.
        let all_old = index
            .search_masked("v1", &q, old_rows.len(), visible_unique)
            .expect("all old rows");
        assert!(
            all_old
                .windows(2)
                .all(|pair| { pair[0].score != pair[1].score || pair[0].id < pair[1].id })
        );
        println!(
            "membership_fixture,global_returned={},candidate_recall@4={candidate_recall:.3},expanded_returned={},expanded_recall@4={expanded_recall:.3},exhaustive_recall@4=1.000,visible_unique={visible_unique},global_rows={}",
            global.len(),
            expanded.len(),
            index.unique_content_count()
        );
    }

    #[test]
    fn invalid_change_does_not_publish_a_snapshot() {
        let mut index = VersionedCompressedIndex::new(8).expect("index");
        let error = index.publish(
            "bad",
            None,
            &[
                Change::Append {
                    id: 1,
                    vector: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                },
                Change::Append {
                    id: 1,
                    vector: vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                },
            ],
        );
        assert!(error.is_err());
        assert_eq!(index.version_len("bad"), None);
        assert_eq!(index.unique_content_count(), 0);
    }
}
