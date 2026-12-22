// Copyright 2026 Joseph Daudu
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Deterministic read-only planning for three-way manifest merges.

use std::collections::HashMap;
use std::fmt;

use crate::{
    BranchError, CommitError, CommitId, CommitStore, ContentId, LogicalRecord, Manifest, Metric,
    StorageError,
};

/// Which input heads a plan is bound to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergeInputs {
    /// Unique best common ancestor commit.
    base: CommitId,
    /// Target-side commit whose changes participate in the plan.
    target: CommitId,
    /// Source-side commit whose changes participate in the plan.
    source: CommitId,
}

impl MergeInputs {
    pub fn base(self) -> CommitId {
        self.base
    }

    pub fn target(self) -> CommitId {
        self.target
    }

    pub fn source(self) -> CommitId {
        self.source
    }
}

/// Embedding-space information available from the three input manifests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbeddingSpaceCompatibility {
    /// One or more inputs do not declare an embedding-space identifier.
    Unknown,
    /// Every input declares this same identifier.
    Compatible(String),
}

impl EmbeddingSpaceCompatibility {
    pub fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }
}

/// Structural compatibility recorded in a merge plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeCompatibility {
    dimension: usize,
    metric: Metric,
    embedding_space: EmbeddingSpaceCompatibility,
}

impl MergeCompatibility {
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    pub fn embedding_space(&self) -> &EmbeddingSpaceCompatibility {
        &self.embedding_space
    }
}

/// Why a logical ID was resolved without user input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeResolutionKind {
    /// Both heads retain the base ContentId or all three inputs omit the ID.
    Unchanged,
    /// Only the target differs from the base.
    TargetOnly,
    /// Only the source differs from the base.
    SourceOnly,
    /// Both heads made the same change from the base.
    IdenticalChange,
}

/// One deterministic result row or deletion in a merge plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergeEntry {
    id: u64,
    base: Option<ContentId>,
    result: Option<ContentId>,
    resolution: MergeResolutionKind,
}

impl MergeEntry {
    pub fn id(self) -> u64 {
        self.id
    }

    pub fn base(self) -> Option<ContentId> {
        self.base
    }

    /// `None` records an automatically resolved deletion.
    pub fn result(self) -> Option<ContentId> {
        self.result
    }

    pub fn resolution(self) -> MergeResolutionKind {
        self.resolution
    }
}

/// The explicit class of an unresolved per-ID conflict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeConflictKind {
    /// Both branches added the same logical ID with different ContentIds.
    AddAdd,
    /// Both branches modified a base ID to different ContentIds.
    ModifyModify,
    /// The target deleted an ID that the source modified.
    DeleteModify,
    /// The target modified an ID that the source deleted.
    ModifyDelete,
}

/// An unresolved logical-ID conflict. Absence is represented by `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergeConflict {
    id: u64,
    kind: MergeConflictKind,
    base: Option<ContentId>,
    target: Option<ContentId>,
    source: Option<ContentId>,
}

impl MergeConflict {
    pub fn id(self) -> u64 {
        self.id
    }

    pub fn kind(self) -> MergeConflictKind {
        self.kind
    }

    pub fn base(self) -> Option<ContentId> {
        self.base
    }

    pub fn target(self) -> Option<ContentId> {
        self.target
    }

    pub fn source(self) -> Option<ContentId> {
        self.source
    }
}

/// Counts for automatically resolved entries and unresolved conflicts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MergeStatistics {
    unchanged: usize,
    additions: usize,
    modifications: usize,
    deletions: usize,
    conflicts: usize,
}

impl MergeStatistics {
    pub fn unchanged(self) -> usize {
        self.unchanged
    }

    pub fn additions(self) -> usize {
        self.additions
    }

    pub fn modifications(self) -> usize {
        self.modifications
    }

    pub fn deletions(self) -> usize {
        self.deletions
    }

    pub fn conflicts(self) -> usize {
        self.conflicts
    }
}

/// A deterministic read-only merge plan bound to exact immutable inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergePlan {
    inputs: MergeInputs,
    compatibility: MergeCompatibility,
    entries: Vec<MergeEntry>,
    conflicts: Vec<MergeConflict>,
    statistics: MergeStatistics,
}

impl MergePlan {
    pub fn inputs(&self) -> MergeInputs {
        self.inputs
    }

    pub fn compatibility(&self) -> &MergeCompatibility {
        &self.compatibility
    }

    /// Entries, including resolved deletions, ordered by logical ID.
    pub fn entries(&self) -> &[MergeEntry] {
        &self.entries
    }

    /// Conflicts ordered by logical ID.
    pub fn conflicts(&self) -> &[MergeConflict] {
        &self.conflicts
    }

    pub fn statistics(&self) -> MergeStatistics {
        self.statistics
    }

    /// Reject a plan if a caller supplies a different base or pair of heads.
    pub fn validate_inputs(
        &self,
        base: CommitId,
        target: CommitId,
        source: CommitId,
    ) -> Result<(), MergePlanError> {
        let actual = MergeInputs {
            base,
            target,
            source,
        };
        if actual == self.inputs {
            Ok(())
        } else {
            Err(MergePlanError::StalePlanInputs)
        }
    }
}

/// A caller-selected outcome for one exact conflict in one exact merge plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeResolution {
    inputs: MergeInputs,
    conflict: MergeConflict,
    choice: MergeResolutionChoice,
}

impl MergeResolution {
    /// Bind one explicit choice to the plan's exact immutable inputs and conflict.
    pub fn new(
        inputs: MergeInputs,
        conflict: MergeConflict,
        choice: MergeResolutionChoice,
    ) -> Self {
        Self {
            inputs,
            conflict,
            choice,
        }
    }

    pub fn inputs(&self) -> MergeInputs {
        self.inputs
    }

    pub fn conflict(&self) -> MergeConflict {
        self.conflict
    }

    pub fn choice(&self) -> &MergeResolutionChoice {
        &self.choice
    }
}

/// An explicit logical-record choice for one merge conflict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MergeResolutionChoice {
    UseBase,
    UseTarget,
    UseSource,
    Delete,
    UseContentId(ContentId),
}

/// The result of publishing a verified merge plan to its target branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergePublicationOutcome {
    /// Both pinned inputs were already the same commit; nothing was published.
    AlreadySameHead { commit_id: CommitId },
    /// The merge commit was published and the target branch advanced.
    Published {
        commit_id: CommitId,
        manifest_id: crate::ManifestId,
    },
}

/// Why a resolved merge could not be safely published.
#[derive(Debug)]
pub enum MergePublicationError {
    Plan(MergePlanError),
    Commit(CommitError),
    Branch(BranchError),
    Manifest(StorageError),
    InvalidPlan,
    StaleResolutionInputs,
    MissingResolution(u64),
    DuplicateResolution(u64),
    UnexpectedResolution(u64),
    InvalidResolution(u64),
    Resource,
    ManifestPublishedUnconfirmed {
        manifest_id: crate::ManifestId,
        source: std::io::Error,
    },
    CommitPublishedUnconfirmed {
        commit_id: CommitId,
        manifest_id: crate::ManifestId,
        source: std::io::Error,
    },
}

impl fmt::Display for MergePublicationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plan(error) => write!(formatter, "merge plan failed: {error}"),
            Self::Commit(error) => write!(formatter, "merge commit failed: {error}"),
            Self::Branch(error) => write!(formatter, "merge branch update failed: {error}"),
            Self::Manifest(error) => write!(formatter, "merge manifest failed: {error}"),
            Self::InvalidPlan => formatter.write_str("supplied merge plan is not authoritative"),
            Self::StaleResolutionInputs => {
                formatter.write_str("resolution refers to different merge inputs")
            }
            Self::MissingResolution(id) => write!(formatter, "conflict {id} has no resolution"),
            Self::DuplicateResolution(id) => {
                write!(formatter, "conflict {id} has more than one resolution")
            }
            Self::UnexpectedResolution(id) => {
                write!(formatter, "resolution does not match conflict {id}")
            }
            Self::InvalidResolution(id) => {
                write!(
                    formatter,
                    "resolution for conflict {id} selects an absent value"
                )
            }
            Self::Resource => formatter.write_str("unable to reserve merge publication memory"),
            Self::ManifestPublishedUnconfirmed { manifest_id, .. } => write!(
                formatter,
                "manifest {manifest_id} is visible but directory durability is unconfirmed"
            ),
            Self::CommitPublishedUnconfirmed {
                commit_id,
                manifest_id,
                ..
            } => write!(
                formatter,
                "commit {commit_id} for manifest {manifest_id} is visible but durability is unconfirmed"
            ),
        }
    }
}

impl std::error::Error for MergePublicationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Plan(error) => Some(error),
            Self::Commit(error) => Some(error),
            Self::Branch(error) => Some(error),
            Self::Manifest(error) => Some(error),
            Self::ManifestPublishedUnconfirmed { source, .. }
            | Self::CommitPublishedUnconfirmed { source, .. } => Some(source),
            Self::InvalidPlan
            | Self::StaleResolutionInputs
            | Self::MissingResolution(_)
            | Self::DuplicateResolution(_)
            | Self::UnexpectedResolution(_)
            | Self::InvalidResolution(_)
            | Self::Resource => None,
        }
    }
}

pub(crate) fn resolved_manifest(
    plan: &MergePlan,
    resolutions: &[MergeResolution],
) -> Result<Manifest, MergePublicationError> {
    let mut conflicts_by_id = HashMap::new();
    conflicts_by_id
        .try_reserve(plan.conflicts.len())
        .map_err(|_| MergePublicationError::Resource)?;
    for conflict in &plan.conflicts {
        conflicts_by_id.insert(conflict.id, conflict);
    }
    let mut by_id = HashMap::new();
    by_id
        .try_reserve(resolutions.len())
        .map_err(|_| MergePublicationError::Resource)?;
    for resolution in resolutions {
        if resolution.inputs != plan.inputs {
            return Err(MergePublicationError::StaleResolutionInputs);
        }
        if conflicts_by_id.get(&resolution.conflict.id) != Some(&&resolution.conflict) {
            return Err(MergePublicationError::UnexpectedResolution(
                resolution.conflict.id,
            ));
        }
        if by_id.insert(resolution.conflict.id, resolution).is_some() {
            return Err(MergePublicationError::DuplicateResolution(
                resolution.conflict.id,
            ));
        }
    }

    let capacity = plan
        .entries
        .len()
        .checked_add(plan.conflicts.len())
        .ok_or(MergePublicationError::Resource)?;
    let mut records = Vec::new();
    records
        .try_reserve_exact(capacity)
        .map_err(|_| MergePublicationError::Resource)?;
    for entry in &plan.entries {
        if let Some(content_id) = entry.result {
            records.push(LogicalRecord {
                id: entry.id,
                content_id,
            });
        }
    }
    for conflict in &plan.conflicts {
        let resolution = by_id
            .remove(&conflict.id)
            .ok_or(MergePublicationError::MissingResolution(conflict.id))?;
        if resolution.conflict != *conflict {
            return Err(MergePublicationError::UnexpectedResolution(conflict.id));
        }
        let selected = match &resolution.choice {
            MergeResolutionChoice::UseBase => conflict.base,
            MergeResolutionChoice::UseTarget => conflict.target,
            MergeResolutionChoice::UseSource => conflict.source,
            MergeResolutionChoice::Delete => None,
            MergeResolutionChoice::UseContentId(content_id) => Some(*content_id),
        };
        if matches!(&resolution.choice, MergeResolutionChoice::UseBase) && conflict.base.is_none()
            || matches!(&resolution.choice, MergeResolutionChoice::UseTarget)
                && conflict.target.is_none()
            || matches!(&resolution.choice, MergeResolutionChoice::UseSource)
                && conflict.source.is_none()
        {
            return Err(MergePublicationError::InvalidResolution(conflict.id));
        }
        if let Some(content_id) = selected {
            records.push(LogicalRecord {
                id: conflict.id,
                content_id,
            });
        }
    }
    if let Some((id, _)) = by_id.into_iter().next() {
        return Err(MergePublicationError::UnexpectedResolution(id));
    }
    records.sort_unstable_by_key(|record| record.id);
    Manifest::try_from_records(
        plan.compatibility.dimension,
        plan.compatibility.metric,
        records,
    )
    .map_err(MergePublicationError::Manifest)
}

/// Why a read-only merge plan could not be produced or validated.
#[derive(Debug)]
pub enum MergePlanError {
    /// A commit, ancestor, or manifest dependency is absent or invalid.
    Dependency(CommitError),
    /// No commit is an ancestor of both heads.
    UnrelatedHistories,
    /// The heads have more than one incomparable best common ancestor.
    AmbiguousBase { candidates: Vec<CommitId> },
    /// The input manifests disagree on dimensions or distance metric.
    IncompatibleSnapshots {
        base_dimension: usize,
        target_dimension: usize,
        source_dimension: usize,
        base_metric: Metric,
        target_metric: Metric,
        source_metric: Metric,
    },
    /// The manifests contain different known embedding-space identifiers.
    IncompatibleEmbeddingSpaces,
    /// A plan was checked against a different immutable input triple.
    StalePlanInputs,
    /// The three manifests yielded an unsupported optional-value combination.
    InvalidDecision,
    /// The process could not reserve memory for plan data.
    Resource,
}

impl fmt::Display for MergePlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dependency(error) => write!(formatter, "merge dependency is invalid: {error}"),
            Self::UnrelatedHistories => {
                formatter.write_str("merge inputs have unrelated histories")
            }
            Self::AmbiguousBase { candidates } => {
                write!(formatter, "merge has multiple best bases: {candidates:?}")
            }
            Self::IncompatibleSnapshots { .. } => {
                formatter.write_str("merge manifests have incompatible dimensions or metrics")
            }
            Self::IncompatibleEmbeddingSpaces => {
                formatter.write_str("merge manifests declare incompatible embedding spaces")
            }
            Self::StalePlanInputs { .. } => {
                formatter.write_str("merge plan does not match the supplied immutable inputs")
            }
            Self::InvalidDecision => {
                formatter.write_str("manifest comparison produced an invalid merge state")
            }
            Self::Resource => formatter.write_str("unable to reserve merge-plan memory"),
        }
    }
}

impl std::error::Error for MergePlanError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Dependency(error) => Some(error),
            _ => None,
        }
    }
}

impl<'a> CommitStore<'a> {
    /// Plan a merge using the unique best common ancestor of target and source.
    ///
    /// Only commit and manifest metadata is read. Vector payloads, branch refs,
    /// and indexes are not read or changed.
    pub fn plan_merge(
        &self,
        target: CommitId,
        source: CommitId,
    ) -> Result<MergePlan, MergePlanError> {
        let base = match self.common_ancestor(target, source) {
            Ok(Some(base)) => base,
            Ok(None) => return Err(MergePlanError::UnrelatedHistories),
            Err(CommitError::AmbiguousBase { candidates }) => {
                return Err(MergePlanError::AmbiguousBase { candidates });
            }
            Err(error) => return Err(MergePlanError::Dependency(error)),
        };

        let base_manifest = self
            .manifest_for_commit(base)
            .map_err(MergePlanError::Dependency)?;
        let target_manifest = self
            .manifest_for_commit(target)
            .map_err(MergePlanError::Dependency)?;
        let source_manifest = self
            .manifest_for_commit(source)
            .map_err(MergePlanError::Dependency)?;
        let compatibility = manifest_compatibility(
            &base_manifest,
            &target_manifest,
            &source_manifest,
            [None, None, None],
        )?;

        let base_records = sorted_record_refs(&base_manifest)?;
        let target_records = sorted_record_refs(&target_manifest)?;
        let source_records = sorted_record_refs(&source_manifest)?;
        let mut base_index = 0;
        let mut target_index = 0;
        let mut source_index = 0;
        let mut entries = Vec::new();
        let mut conflicts = Vec::new();

        loop {
            let id = [
                base_records.get(base_index).map(|record| record.id),
                target_records.get(target_index).map(|record| record.id),
                source_records.get(source_index).map(|record| record.id),
            ]
            .into_iter()
            .flatten()
            .min();
            let Some(id) = id else { break };
            let base_value = take_content_id(&base_records, &mut base_index, id);
            let target_value = take_content_id(&target_records, &mut target_index, id);
            let source_value = take_content_id(&source_records, &mut source_index, id);
            match decide(id, base_value, target_value, source_value)? {
                Decision::Resolved(entry) => {
                    entries
                        .try_reserve(1)
                        .map_err(|_| MergePlanError::Resource)?;
                    entries.push(entry);
                }
                Decision::Conflict(conflict) => {
                    conflicts
                        .try_reserve(1)
                        .map_err(|_| MergePlanError::Resource)?;
                    conflicts.push(conflict);
                }
            }
        }

        let statistics = statistics(&entries, conflicts.len());
        Ok(MergePlan {
            inputs: MergeInputs {
                base,
                target,
                source,
            },
            compatibility,
            entries,
            conflicts,
            statistics,
        })
    }
}

fn manifest_compatibility(
    base: &Manifest,
    target: &Manifest,
    source: &Manifest,
    embedding_ids: [Option<&str>; 3],
) -> Result<MergeCompatibility, MergePlanError> {
    if base.dimension() != target.dimension()
        || base.dimension() != source.dimension()
        || base.metric() != target.metric()
        || base.metric() != source.metric()
    {
        return Err(MergePlanError::IncompatibleSnapshots {
            base_dimension: base.dimension(),
            target_dimension: target.dimension(),
            source_dimension: source.dimension(),
            base_metric: base.metric(),
            target_metric: target.metric(),
            source_metric: source.metric(),
        });
    }
    Ok(MergeCompatibility {
        dimension: base.dimension(),
        metric: base.metric(),
        embedding_space: classify_embedding_spaces(embedding_ids)?,
    })
}

fn sorted_record_refs(manifest: &Manifest) -> Result<Vec<&crate::LogicalRecord>, MergePlanError> {
    let mut records: Vec<&crate::LogicalRecord> = Vec::new();
    records
        .try_reserve_exact(manifest.records().len())
        .map_err(|_| MergePlanError::Resource)?;
    records.extend(manifest.records());
    records.sort_unstable_by_key(|record| record.id);
    Ok(records)
}

fn take_content_id(
    records: &[&crate::LogicalRecord],
    index: &mut usize,
    id: u64,
) -> Option<ContentId> {
    if records.get(*index).is_some_and(|record| record.id == id) {
        let content_id = records[*index].content_id;
        *index += 1;
        Some(content_id)
    } else {
        None
    }
}

enum Decision {
    Resolved(MergeEntry),
    Conflict(MergeConflict),
}

fn decide(
    id: u64,
    base: Option<ContentId>,
    target: Option<ContentId>,
    source: Option<ContentId>,
) -> Result<Decision, MergePlanError> {
    let (resolution, result) = if target == base && source == base {
        (MergeResolutionKind::Unchanged, base)
    } else if source == base {
        (MergeResolutionKind::TargetOnly, target)
    } else if target == base {
        (MergeResolutionKind::SourceOnly, source)
    } else if target == source {
        (MergeResolutionKind::IdenticalChange, target)
    } else {
        let kind = match (base, target, source) {
            (None, Some(_), Some(_)) => MergeConflictKind::AddAdd,
            (Some(_), Some(_), Some(_)) => MergeConflictKind::ModifyModify,
            (Some(_), None, Some(_)) => MergeConflictKind::DeleteModify,
            (Some(_), Some(_), None) => MergeConflictKind::ModifyDelete,
            _ => return Err(MergePlanError::InvalidDecision),
        };
        return Ok(Decision::Conflict(MergeConflict {
            id,
            kind,
            base,
            target,
            source,
        }));
    };
    Ok(Decision::Resolved(MergeEntry {
        id,
        base,
        result,
        resolution,
    }))
}

fn statistics(entries: &[MergeEntry], conflicts: usize) -> MergeStatistics {
    let mut result = MergeStatistics {
        conflicts,
        ..MergeStatistics::default()
    };
    for entry in entries {
        match (entry.base, entry.result) {
            (None, Some(_)) => result.additions += 1,
            (Some(_), Some(_)) if entry.base != entry.result => result.modifications += 1,
            (Some(_), None) => result.deletions += 1,
            (Some(_), Some(_)) => result.unchanged += 1,
            (None, None) => {}
        }
    }
    result
}

fn classify_embedding_spaces(
    identifiers: [Option<&str>; 3],
) -> Result<EmbeddingSpaceCompatibility, MergePlanError> {
    let mut known = None;
    for identifier in identifiers.into_iter().flatten() {
        if known.is_some_and(|previous| previous != identifier) {
            return Err(MergePlanError::IncompatibleEmbeddingSpaces);
        }
        known = Some(identifier);
    }
    if identifiers.iter().all(Option::is_some) {
        Ok(EmbeddingSpaceCompatibility::Compatible(
            known.unwrap_or_default().to_owned(),
        ))
    } else {
        Ok(EmbeddingSpaceCompatibility::Unknown)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cid(value: u8) -> ContentId {
        ContentId::from_digest([value; 32])
    }

    #[test]
    fn all_manifest_decision_table_rows_are_classified() {
        let a = cid(1);
        let b = cid(2);
        let c = cid(3);
        let cases = [
            (
                Some(a),
                Some(a),
                Some(a),
                Some((MergeResolutionKind::Unchanged, Some(a))),
            ),
            (
                Some(a),
                Some(b),
                Some(a),
                Some((MergeResolutionKind::TargetOnly, Some(b))),
            ),
            (
                Some(a),
                Some(a),
                Some(b),
                Some((MergeResolutionKind::SourceOnly, Some(b))),
            ),
            (
                Some(a),
                Some(b),
                Some(b),
                Some((MergeResolutionKind::IdenticalChange, Some(b))),
            ),
            (Some(a), Some(b), Some(c), None),
            (
                None,
                Some(a),
                None,
                Some((MergeResolutionKind::TargetOnly, Some(a))),
            ),
            (
                None,
                None,
                Some(a),
                Some((MergeResolutionKind::SourceOnly, Some(a))),
            ),
            (
                None,
                Some(a),
                Some(a),
                Some((MergeResolutionKind::IdenticalChange, Some(a))),
            ),
            (None, Some(a), Some(b), None),
            (
                Some(a),
                None,
                Some(a),
                Some((MergeResolutionKind::TargetOnly, None)),
            ),
            (
                Some(a),
                Some(a),
                None,
                Some((MergeResolutionKind::SourceOnly, None)),
            ),
            (
                Some(a),
                None,
                None,
                Some((MergeResolutionKind::IdenticalChange, None)),
            ),
            (Some(a), None, Some(b), None),
            (Some(a), Some(b), None, None),
        ];
        let expected_conflicts = [
            MergeConflictKind::ModifyModify,
            MergeConflictKind::AddAdd,
            MergeConflictKind::DeleteModify,
            MergeConflictKind::ModifyDelete,
        ];
        let mut next_conflict = 0;
        for (id, (base, target, source, expected)) in cases.into_iter().enumerate() {
            match (
                decide(id as u64, base, target, source).expect("valid table row"),
                expected,
            ) {
                (Decision::Resolved(entry), Some((kind, result))) => {
                    assert_eq!(entry.resolution, kind, "decision row {id}");
                    assert_eq!(entry.result, result, "decision row {id}");
                }
                (Decision::Conflict(conflict), None) => {
                    assert_eq!(conflict.kind, expected_conflicts[next_conflict]);
                    next_conflict += 1;
                }
                (Decision::Resolved(_), None) | (Decision::Conflict(_), Some(_)) => {
                    panic!("wrong classification in decision row {id}");
                }
            }
        }
        assert_eq!(next_conflict, expected_conflicts.len());
    }

    #[test]
    fn embedding_space_mismatch_rejects_while_missing_identity_stays_unknown() {
        assert_eq!(
            classify_embedding_spaces([None, None, None]).expect("unknown"),
            EmbeddingSpaceCompatibility::Unknown
        );
        assert_eq!(
            classify_embedding_spaces([Some("model-a"), Some("model-a"), None])
                .expect("partially unknown"),
            EmbeddingSpaceCompatibility::Unknown
        );
        assert!(matches!(
            classify_embedding_spaces([Some("model-a"), Some("model-b"), None]),
            Err(MergePlanError::IncompatibleEmbeddingSpaces)
        ));
    }

    #[test]
    fn snapshot_dimensions_and_metrics_must_all_match() {
        let base = Manifest::try_from_records(1, Metric::Dot, Vec::new()).expect("base");
        let wide = Manifest::try_from_records(2, Metric::Dot, Vec::new()).expect("wide");
        let same = Manifest::try_from_records(1, Metric::Dot, Vec::new()).expect("same");
        assert!(matches!(
            manifest_compatibility(&base, &wide, &same, [None; 3]),
            Err(MergePlanError::IncompatibleSnapshots {
                base_dimension: 1,
                target_dimension: 2,
                source_dimension: 1,
                ..
            })
        ));
        let cosine = Manifest::try_from_records(1, Metric::Cosine, Vec::new()).expect("cosine");
        assert!(matches!(
            manifest_compatibility(&base, &cosine, &same, [None; 3]),
            Err(MergePlanError::IncompatibleSnapshots { .. })
        ));
    }

    #[test]
    fn publication_rejects_a_tampered_plan_before_writing() {
        use crate::{BranchName, BranchStore, Commit, LogicalRecord, VersionStore};
        use std::fs;

        let root = std::env::temp_dir().join(format!(
            "vectorforge-tampered-merge-plan-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("scratch");
        let mut versions = VersionStore::open(&root, 1).expect("versions");
        let left = [1.0];
        let right = [2.0];
        versions
            .objects_mut()
            .put_batch(&[&left, &right])
            .expect("objects");
        let left_id = ContentId::from_components(&left).expect("left");
        let right_id = ContentId::from_components(&right).expect("right");
        let publish = |name: &str, rows: Vec<LogicalRecord>, parents: Vec<CommitId>| {
            let manifest = Manifest::try_from_records(1, Metric::Dot, rows).expect("manifest");
            versions.publish_version(name, &manifest).expect("version");
            let commit = Commit::new(
                manifest.id().expect("manifest ID"),
                parents,
                None,
                None,
                None,
            )
            .expect("commit");
            CommitStore::open(&versions)
                .expect("commit store")
                .publish(&commit)
                .expect("commit publication")
        };
        let base = publish("base", Vec::new(), Vec::new());
        let target = publish(
            "target",
            vec![LogicalRecord {
                id: 1,
                content_id: left_id,
            }],
            vec![base],
        );
        let source = publish(
            "source",
            vec![LogicalRecord {
                id: 2,
                content_id: right_id,
            }],
            vec![base],
        );
        let branches = BranchStore::open(&versions).expect("branches");
        let name = BranchName::new("main").expect("branch");
        branches
            .create_branch(name.clone(), target)
            .expect("create branch");
        let commits = CommitStore::open(&versions).expect("commits");
        let mut plan = commits.plan_merge(target, source).expect("plan");
        plan.statistics.additions += 1;
        assert!(matches!(
            branches.publish_merge(&name, &plan, &[]),
            Err(MergePublicationError::InvalidPlan)
        ));
        assert_eq!(branches.get_branch(&name).expect("unchanged head"), target);
        assert!(root.join("manifests").read_dir().is_err());
    }
}
