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

//! Read-only mark analysis for branch, commit, manifest, and payload reachability.

use std::collections::{HashMap, HashSet};
use std::fmt;

use sha2::{Digest, Sha256};

use crate::{
    BranchError, BranchRef, BranchStore, CommitError, CommitId, ContentId, ManifestId, StorageError,
};

const MAX_REPORT_RECORDS: usize = 1_048_576;
const MAX_PARENT_EDGES: usize = 4_194_304;
const SEGMENT_HEADER_AND_DIGEST_BYTES: u64 = 52;

/// The cross-namespace consistency contract of a reachability observation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReachabilityConsistency {
    /// Branch refs are captured under the writer lock and checked again before
    /// return. V1 versions and immutable stores have no common lock, so this is
    /// not an atomic snapshot and cannot authorize deletion.
    NonAtomicObservation,
}

/// A V1 immutable named version and the manifest identity it protects.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NamedVersionRoot {
    pub name: String,
    pub manifest_id: ManifestId,
}

/// Classification of one immutable payload segment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SegmentReachabilityClass {
    FullyProtected,
    Mixed,
    FullyUnreferenced,
}

/// Counts and encoded byte sizes for one segment, ordered by segment number.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SegmentReachability {
    pub number: u32,
    pub class: SegmentReachabilityClass,
    pub file_bytes: u64,
    pub object_count: u32,
    pub protected_objects: u32,
    pub unreferenced_objects: u32,
}

/// Encoded storage accounting. Byte totals describe files and object records;
/// they are not a promise that those bytes can currently be reclaimed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReachabilityStorage {
    /// Bytes in all canonical payload segment files.
    pub payload_segment_file_bytes: u64,
    /// Header and digest bytes across payload segments.
    pub payload_segment_overhead_bytes: u64,
    /// Payload record bytes referenced by protected manifests.
    pub protected_payload_record_bytes: u64,
    /// Payload record bytes absent from protected manifests.
    pub unreferenced_payload_record_bytes: u64,
    /// Complete file bytes in fully unreferenced segments.
    pub fully_unreferenced_segment_file_bytes: u64,
    /// Unreferenced records in mixed segments; reclamation would need compaction.
    pub mixed_segment_unreferenced_record_bytes: u64,
    /// Encoded commit metadata bytes for every commit file.
    pub commit_metadata_bytes: u64,
    /// Encoded bytes across ID-addressed and named manifest files.
    pub manifest_metadata_bytes: u64,
    /// VFCI paths are caller-selected and are not registered by the store.
    /// `None` means their external size is not inventoried here.
    pub derived_search_index_bytes: Option<u64>,
}

/// A stable digest of the observed persistent branch and named-version roots.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct RootSnapshotId([u8; 32]);

impl RootSnapshotId {
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for RootSnapshotId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// Complete deterministic, read-only reachability result for one observed store.
///
/// An unreachable record is not disposable. This report never marks bytes safe
/// to delete and has no mutation operation. Records are fully listed up to the
/// documented one-million item cap; analysis fails without a partial report if
/// an inventory exceeds a cap or an integrity check fails.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReachabilityReport {
    pub consistency: ReachabilityConsistency,
    pub root_snapshot_id: RootSnapshotId,
    pub branch_heads: Vec<BranchRef>,
    pub named_versions: Vec<NamedVersionRoot>,
    pub reachable_commits: Vec<CommitId>,
    pub unreachable_commits: Vec<CommitId>,
    pub protected_manifests: Vec<ManifestId>,
    pub unreferenced_manifests: Vec<ManifestId>,
    pub protected_payloads: Vec<ContentId>,
    pub unreferenced_payloads: Vec<ContentId>,
    pub segments: Vec<SegmentReachability>,
    pub storage: ReachabilityStorage,
}

impl ReachabilityReport {
    /// Return whether persistent branch and V1 named-version roots still match.
    ///
    /// This is an observation check only. It does not establish an atomic
    /// snapshot with V1 writers, standalone immutable publishers, or readers,
    /// and it never authorizes reclamation.
    pub fn roots_are_current(&self, branches: &BranchStore<'_>) -> Result<bool, ReachabilityError> {
        let (heads, versions) = capture_roots(branches)?;
        Ok(root_snapshot_id(&heads, &versions) == self.root_snapshot_id)
    }
}

/// A failed or incomplete reachability analysis. No partial report is returned.
#[derive(Debug)]
pub enum ReachabilityError {
    Branch(BranchError),
    Commit(CommitError),
    Storage(StorageError),
    MissingManifest(ManifestId),
    MissingPayload(ContentId),
    StaleRootSnapshot,
    Resource,
}

impl fmt::Display for ReachabilityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Branch(error) => write!(formatter, "branch root inventory failed: {error}"),
            Self::Commit(error) => write!(formatter, "commit inventory failed: {error}"),
            Self::Storage(error) => write!(formatter, "storage inventory failed: {error}"),
            Self::MissingManifest(id) => write!(formatter, "protected manifest {id} is missing"),
            Self::MissingPayload(id) => write!(formatter, "protected payload {id} is missing"),
            Self::StaleRootSnapshot => {
                formatter.write_str("retention roots changed during analysis")
            }
            Self::Resource => formatter.write_str("reachability report exceeded resource limits"),
        }
    }
}

impl std::error::Error for ReachabilityError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Branch(error) => Some(error),
            Self::Commit(error) => Some(error),
            Self::Storage(error) => Some(error),
            Self::MissingManifest(_)
            | Self::MissingPayload(_)
            | Self::StaleRootSnapshot
            | Self::Resource => None,
        }
    }
}

impl From<BranchError> for ReachabilityError {
    fn from(error: BranchError) -> Self {
        Self::Branch(error)
    }
}

impl From<CommitError> for ReachabilityError {
    fn from(error: CommitError) -> Self {
        Self::Commit(error)
    }
}

impl From<StorageError> for ReachabilityError {
    fn from(error: StorageError) -> Self {
        Self::Storage(error)
    }
}

#[derive(Clone)]
struct CommitNode {
    manifest_id: ManifestId,
    parents: Vec<CommitId>,
}

pub(crate) fn analyze(branches: &BranchStore<'_>) -> Result<ReachabilityReport, ReachabilityError> {
    let (branch_heads, named_versions) = capture_roots(branches)?;
    let expected_snapshot_id = root_snapshot_id(&branch_heads, &named_versions);
    let commits = branches.commit_store();
    let versions = commits.versions();
    let commit_ids = commits.list_commit_ids(MAX_REPORT_RECORDS)?;
    let mut nodes = HashMap::new();
    nodes
        .try_reserve(commit_ids.len())
        .map_err(|_| ReachabilityError::Resource)?;
    let mut commit_metadata_bytes = 0u64;
    let mut parent_edges = 0usize;
    for id in &commit_ids {
        let commit = commits.get(*id)?;
        parent_edges = parent_edges
            .checked_add(commit.parents().len())
            .ok_or(ReachabilityError::Resource)?;
        if parent_edges > MAX_PARENT_EDGES {
            return Err(ReachabilityError::Resource);
        }
        let mut parents = Vec::new();
        parents
            .try_reserve_exact(commit.parents().len())
            .map_err(|_| ReachabilityError::Resource)?;
        parents.extend_from_slice(commit.parents());
        commit_metadata_bytes = commit_metadata_bytes
            .checked_add(commits.record_len(*id)?)
            .ok_or(ReachabilityError::Resource)?;
        nodes.insert(
            *id,
            CommitNode {
                manifest_id: commit.manifest_id(),
                parents,
            },
        );
    }
    validate_commit_graph(&commit_ids, &nodes)?;
    let reachable_commits = reachable_from_heads(&branch_heads, &nodes)?;
    let reachable_set: HashSet<CommitId> = reachable_commits.iter().copied().collect();
    let mut unreachable_commits = Vec::new();
    unreachable_commits
        .try_reserve(commit_ids.len().saturating_sub(reachable_commits.len()))
        .map_err(|_| ReachabilityError::Resource)?;
    unreachable_commits.extend(
        commit_ids
            .iter()
            .copied()
            .filter(|id| !reachable_set.contains(id)),
    );

    let manifest_ids = versions.list_manifest_ids(MAX_REPORT_RECORDS)?;
    let mut all_manifest_ids = HashSet::new();
    all_manifest_ids
        .try_reserve(manifest_ids.len().saturating_add(named_versions.len()))
        .map_err(|_| ReachabilityError::Resource)?;
    let mut protected_manifest_ids = HashSet::new();
    protected_manifest_ids
        .try_reserve(named_versions.len().saturating_add(reachable_commits.len()))
        .map_err(|_| ReachabilityError::Resource)?;
    for root in &named_versions {
        all_manifest_ids.insert(root.manifest_id);
        protected_manifest_ids.insert(root.manifest_id);
    }
    for id in &reachable_commits {
        let node = nodes.get(id).ok_or(ReachabilityError::Resource)?;
        protected_manifest_ids.insert(node.manifest_id);
    }
    for id in &manifest_ids {
        all_manifest_ids.insert(*id);
    }
    if all_manifest_ids.len() > MAX_REPORT_RECORDS {
        return Err(ReachabilityError::Resource);
    }
    let mut protected_manifest_check = Vec::new();
    protected_manifest_check
        .try_reserve(protected_manifest_ids.len())
        .map_err(|_| ReachabilityError::Resource)?;
    protected_manifest_check.extend(protected_manifest_ids.iter().copied());
    protected_manifest_check.sort_unstable();
    if let Some(missing) = protected_manifest_check
        .iter()
        .find(|id| !all_manifest_ids.contains(id))
    {
        return Err(ReachabilityError::MissingManifest(*missing));
    }

    let mut protected_payload_set = HashSet::new();
    let mut manifest_metadata_bytes = 0u64;
    for id in &manifest_ids {
        let manifest = versions.get_id_addressed_manifest(*id)?;
        let actual_id = manifest.id()?;
        if actual_id != *id {
            return Err(ReachabilityError::Storage(StorageError::Format(
                crate::FormatError::Identity,
            )));
        }
        manifest_metadata_bytes = manifest_metadata_bytes
            .checked_add(manifest.encoded_len() as u64)
            .ok_or(ReachabilityError::Resource)?;
        if protected_manifest_ids.contains(id) {
            add_manifest_payloads(&manifest, &mut protected_payload_set)?;
        }
    }
    for root in &named_versions {
        let manifest = versions.get_manifest(&root.name)?;
        if manifest.id()? != root.manifest_id {
            return Err(ReachabilityError::StaleRootSnapshot);
        }
        manifest_metadata_bytes = manifest_metadata_bytes
            .checked_add(manifest.encoded_len() as u64)
            .ok_or(ReachabilityError::Resource)?;
        add_manifest_payloads(&manifest, &mut protected_payload_set)?;
    }
    for id in &protected_manifest_ids {
        if !all_manifest_ids.contains(id) {
            return Err(ReachabilityError::MissingManifest(*id));
        }
    }

    let objects = versions.objects();
    if objects.object_count() > MAX_REPORT_RECORDS {
        return Err(ReachabilityError::Resource);
    }
    if protected_manifest_ids.len() > MAX_REPORT_RECORDS {
        return Err(ReachabilityError::Resource);
    }
    let mut seen_payloads = HashSet::new();
    seen_payloads
        .try_reserve(objects.object_count())
        .map_err(|_| ReachabilityError::Resource)?;
    let mut protected_payloads = Vec::new();
    let mut unreferenced_payloads = Vec::new();
    protected_payloads
        .try_reserve(objects.object_count())
        .map_err(|_| ReachabilityError::Resource)?;
    unreferenced_payloads
        .try_reserve(objects.object_count())
        .map_err(|_| ReachabilityError::Resource)?;
    let mut segments = Vec::new();
    segments
        .try_reserve(objects.segment_count() as usize)
        .map_err(|_| ReachabilityError::Resource)?;
    let mut storage = ReachabilityStorage {
        commit_metadata_bytes,
        manifest_metadata_bytes,
        derived_search_index_bytes: None,
        ..ReachabilityStorage::default()
    };
    let stride = 32u64
        .checked_add(
            (objects.dimension() as u64)
                .checked_mul(4)
                .ok_or(ReachabilityError::Resource)?,
        )
        .ok_or(ReachabilityError::Resource)?;
    for number in 1..=objects.segment_count() {
        let segment = objects.read_verified_segment(number)?;
        let mut protected_count = 0u32;
        let mut unreferenced_count = 0u32;
        for id in segment.content_ids() {
            if !seen_payloads.insert(*id) {
                return Err(ReachabilityError::Storage(StorageError::Format(
                    crate::FormatError::Collision,
                )));
            }
            if protected_payload_set.contains(id) {
                protected_count = protected_count
                    .checked_add(1)
                    .ok_or(ReachabilityError::Resource)?;
                protected_payloads.push(*id);
            } else {
                unreferenced_count = unreferenced_count
                    .checked_add(1)
                    .ok_or(ReachabilityError::Resource)?;
                unreferenced_payloads.push(*id);
            }
        }
        let class = if protected_count == segment.content_ids().len() as u32 {
            SegmentReachabilityClass::FullyProtected
        } else if protected_count == 0 {
            SegmentReachabilityClass::FullyUnreferenced
        } else {
            SegmentReachabilityClass::Mixed
        };
        let file_bytes = segment.file_bytes() as u64;
        storage.payload_segment_file_bytes = storage
            .payload_segment_file_bytes
            .checked_add(file_bytes)
            .ok_or(ReachabilityError::Resource)?;
        storage.payload_segment_overhead_bytes = storage
            .payload_segment_overhead_bytes
            .checked_add(SEGMENT_HEADER_AND_DIGEST_BYTES)
            .ok_or(ReachabilityError::Resource)?;
        storage.protected_payload_record_bytes = storage
            .protected_payload_record_bytes
            .checked_add(
                u64::from(protected_count)
                    .checked_mul(stride)
                    .ok_or(ReachabilityError::Resource)?,
            )
            .ok_or(ReachabilityError::Resource)?;
        storage.unreferenced_payload_record_bytes = storage
            .unreferenced_payload_record_bytes
            .checked_add(
                u64::from(unreferenced_count)
                    .checked_mul(stride)
                    .ok_or(ReachabilityError::Resource)?,
            )
            .ok_or(ReachabilityError::Resource)?;
        if class == SegmentReachabilityClass::FullyUnreferenced {
            storage.fully_unreferenced_segment_file_bytes = storage
                .fully_unreferenced_segment_file_bytes
                .checked_add(file_bytes)
                .ok_or(ReachabilityError::Resource)?;
        } else if class == SegmentReachabilityClass::Mixed {
            storage.mixed_segment_unreferenced_record_bytes = storage
                .mixed_segment_unreferenced_record_bytes
                .checked_add(
                    u64::from(unreferenced_count)
                        .checked_mul(stride)
                        .ok_or(ReachabilityError::Resource)?,
                )
                .ok_or(ReachabilityError::Resource)?;
        }
        segments.push(SegmentReachability {
            number,
            class,
            file_bytes,
            object_count: u32::try_from(segment.content_ids().len())
                .map_err(|_| ReachabilityError::Resource)?,
            protected_objects: protected_count,
            unreferenced_objects: unreferenced_count,
        });
    }
    let mut protected_payload_check = Vec::new();
    protected_payload_check
        .try_reserve(protected_payload_set.len())
        .map_err(|_| ReachabilityError::Resource)?;
    protected_payload_check.extend(protected_payload_set.iter().copied());
    protected_payload_check.sort_unstable_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    if let Some(missing) = protected_payload_check
        .iter()
        .find(|id| !seen_payloads.contains(id))
    {
        return Err(ReachabilityError::MissingPayload(*missing));
    }
    protected_payloads.sort_unstable_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    unreferenced_payloads.sort_unstable_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    let mut protected_manifests = Vec::new();
    protected_manifests
        .try_reserve(protected_manifest_ids.len())
        .map_err(|_| ReachabilityError::Resource)?;
    protected_manifests.extend(protected_manifest_ids);
    protected_manifests.sort_unstable();
    let mut unreferenced_manifests = Vec::new();
    unreferenced_manifests
        .try_reserve(manifest_ids.len())
        .map_err(|_| ReachabilityError::Resource)?;
    unreferenced_manifests.extend(
        manifest_ids
            .into_iter()
            .filter(|id| protected_manifests.binary_search(id).is_err()),
    );
    unreferenced_manifests.sort_unstable();

    let (current_heads, current_versions) = capture_roots(branches)?;
    if root_snapshot_id(&current_heads, &current_versions) != expected_snapshot_id {
        return Err(ReachabilityError::StaleRootSnapshot);
    }
    Ok(ReachabilityReport {
        consistency: ReachabilityConsistency::NonAtomicObservation,
        root_snapshot_id: expected_snapshot_id,
        branch_heads,
        named_versions,
        reachable_commits,
        unreachable_commits,
        protected_manifests,
        unreferenced_manifests,
        protected_payloads,
        unreferenced_payloads,
        segments,
        storage,
    })
}

fn add_manifest_payloads(
    manifest: &crate::Manifest,
    protected: &mut HashSet<ContentId>,
) -> Result<(), ReachabilityError> {
    for record in manifest.records() {
        if protected.len() == MAX_REPORT_RECORDS && !protected.contains(&record.content_id) {
            return Err(ReachabilityError::Resource);
        }
        protected
            .try_reserve(1)
            .map_err(|_| ReachabilityError::Resource)?;
        protected.insert(record.content_id);
    }
    Ok(())
}

fn capture_roots(
    branches: &BranchStore<'_>,
) -> Result<(Vec<BranchRef>, Vec<NamedVersionRoot>), ReachabilityError> {
    let branch_heads = branches.snapshot_branch_refs(MAX_REPORT_RECORDS)?;
    let versions = branches.commit_store().versions();
    let names = versions.list_versions_bounded(MAX_REPORT_RECORDS)?;
    let mut named_versions = Vec::new();
    named_versions
        .try_reserve(names.len())
        .map_err(|_| ReachabilityError::Resource)?;
    for name in names {
        let manifest_id = versions.get_manifest(&name)?.id()?;
        named_versions.push(NamedVersionRoot { name, manifest_id });
    }
    Ok((branch_heads, named_versions))
}

fn root_snapshot_id(heads: &[BranchRef], versions: &[NamedVersionRoot]) -> RootSnapshotId {
    let mut hasher = Sha256::new();
    hasher.update(b"VectorForge reachability roots v1\0");
    hasher.update((heads.len() as u64).to_le_bytes());
    for branch in heads {
        let name = branch.name().as_str().as_bytes();
        hasher.update((name.len() as u32).to_le_bytes());
        hasher.update(name);
        hasher.update(branch.commit_id().as_bytes());
    }
    hasher.update((versions.len() as u64).to_le_bytes());
    for version in versions {
        let name = version.name.as_bytes();
        hasher.update((name.len() as u32).to_le_bytes());
        hasher.update(name);
        hasher.update(version.manifest_id.as_bytes());
    }
    RootSnapshotId(hasher.finalize().into())
}

fn validate_commit_graph(
    ids: &[CommitId],
    nodes: &HashMap<CommitId, CommitNode>,
) -> Result<(), ReachabilityError> {
    for id in ids {
        let node = nodes.get(id).ok_or(ReachabilityError::Resource)?;
        for parent in &node.parents {
            if !nodes.contains_key(parent) {
                return Err(ReachabilityError::Commit(CommitError::MissingParent(
                    *parent,
                )));
            }
        }
    }
    let mut states = HashMap::<CommitId, u8>::new();
    states
        .try_reserve(ids.len())
        .map_err(|_| ReachabilityError::Resource)?;
    let mut stack = Vec::new();
    for start in ids {
        if states.get(start) == Some(&2) {
            continue;
        }
        stack.clear();
        stack
            .try_reserve(1)
            .map_err(|_| ReachabilityError::Resource)?;
        stack.push((*start, false));
        while let Some((id, exiting)) = stack.pop() {
            if exiting {
                states.insert(id, 2);
                continue;
            }
            match states.get(&id).copied() {
                Some(1) => return Err(ReachabilityError::Commit(CommitError::Cycle(id))),
                Some(2) => continue,
                _ => {}
            }
            let node = nodes.get(&id).ok_or(ReachabilityError::Resource)?;
            states
                .try_reserve(1)
                .map_err(|_| ReachabilityError::Resource)?;
            stack
                .try_reserve(node.parents.len().saturating_add(1))
                .map_err(|_| ReachabilityError::Resource)?;
            states.insert(id, 1);
            stack.push((id, true));
            for parent in node.parents.iter().rev() {
                stack.push((*parent, false));
            }
        }
    }
    Ok(())
}

fn reachable_from_heads(
    heads: &[BranchRef],
    nodes: &HashMap<CommitId, CommitNode>,
) -> Result<Vec<CommitId>, ReachabilityError> {
    let mut seen = HashSet::new();
    seen.try_reserve(nodes.len())
        .map_err(|_| ReachabilityError::Resource)?;
    let mut pending = Vec::new();
    pending
        .try_reserve(heads.len())
        .map_err(|_| ReachabilityError::Resource)?;
    for branch in heads.iter().rev() {
        pending.push(branch.commit_id());
    }
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = nodes
            .get(&id)
            .ok_or(ReachabilityError::Commit(CommitError::MissingCommit(id)))?;
        pending
            .try_reserve(node.parents.len())
            .map_err(|_| ReachabilityError::Resource)?;
        pending.extend(node.parents.iter().rev().copied());
    }
    let mut ids = Vec::new();
    ids.try_reserve(seen.len())
        .map_err(|_| ReachabilityError::Resource)?;
    ids.extend(seen);
    ids.sort_unstable();
    Ok(ids)
}
