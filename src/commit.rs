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

//! Immutable V2 commit records over existing V1 manifests.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;

use sha2::{Digest, Sha256};

use crate::manifest::Manifest;
use crate::storage::{self, StorageError};
use crate::version::VersionStore;
use crate::{Collection, ContentId, Hit};

const MAGIC: &[u8; 4] = b"VFCM";
const VERSION: u16 = 1;
const ID_LEN: usize = 32;
const CHECKSUM_LEN: usize = 32;
const MAX_PARENTS: usize = 1_024;
const MAX_TEXT_BYTES: usize = 65_536;
const MAX_RECORD_BYTES: usize = 1024 * 1024;
const IDENTITY_DOMAIN: &[u8] = b"VectorForge commit identity v1\0";

/// Identity of the exact canonical bytes of a V1 manifest.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ManifestId([u8; ID_LEN]);

impl ManifestId {
    /// Construct an ID from its 32 digest bytes.
    pub const fn from_bytes(bytes: [u8; ID_LEN]) -> Self {
        Self(bytes)
    }

    /// Digest bytes in canonical order.
    pub const fn as_bytes(&self) -> &[u8; ID_LEN] {
        &self.0
    }
}

impl fmt::Display for ManifestId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_hex(&self.0, formatter)
    }
}

/// Domain-separated identity of one immutable commit record.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CommitId([u8; ID_LEN]);

impl CommitId {
    /// Construct an ID from its 32 digest bytes.
    pub const fn from_bytes(bytes: [u8; ID_LEN]) -> Self {
        Self(bytes)
    }

    /// Digest bytes in canonical order.
    pub const fn as_bytes(&self) -> &[u8; ID_LEN] {
        &self.0
    }
}

impl fmt::Display for CommitId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_hex(&self.0, formatter)
    }
}

fn write_hex(bytes: &[u8], formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    for byte in bytes {
        write!(formatter, "{byte:02x}")?;
    }
    Ok(())
}

/// Optional timestamp encoded as Unix seconds plus subsecond nanoseconds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CommitTimestamp {
    pub seconds: i64,
    pub nanoseconds: u32,
}

/// An immutable snapshot event. Optional fields are explicit and identity-bearing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Commit {
    manifest: ManifestId,
    parents: Vec<CommitId>,
    timestamp: Option<CommitTimestamp>,
    author: Option<String>,
    message: Option<String>,
}

impl Commit {
    /// Build a commit record. Parent order is significant and preserved exactly.
    pub fn new(
        manifest: ManifestId,
        parents: Vec<CommitId>,
        timestamp: Option<CommitTimestamp>,
        author: Option<String>,
        message: Option<String>,
    ) -> Result<Self, CommitError> {
        if parents.len() > MAX_PARENTS {
            return Err(CommitError::Format(CommitFormatError::Limit));
        }
        let mut unique = HashSet::with_capacity(parents.len());
        if parents.iter().any(|parent| !unique.insert(*parent)) {
            return Err(CommitError::Format(CommitFormatError::DuplicateParent));
        }
        if timestamp.is_some_and(|value| value.nanoseconds >= 1_000_000_000) {
            return Err(CommitError::Format(CommitFormatError::Timestamp));
        }
        validate_text(author.as_deref())?;
        validate_text(message.as_deref())?;
        let commit = Self {
            manifest,
            parents,
            timestamp,
            author,
            message,
        };
        if commit.encode_body()?.len() + CHECKSUM_LEN > MAX_RECORD_BYTES {
            return Err(CommitError::Format(CommitFormatError::Limit));
        }
        Ok(commit)
    }

    /// Snapshot identity referenced by this commit.
    pub fn manifest_id(&self) -> ManifestId {
        self.manifest
    }

    /// Parent identities in their semantic order.
    pub fn parents(&self) -> &[CommitId] {
        &self.parents
    }

    /// Explicit timestamp metadata, if present.
    pub fn timestamp(&self) -> Option<CommitTimestamp> {
        self.timestamp
    }

    /// Author metadata, if present.
    pub fn author(&self) -> Option<&str> {
        self.author.as_deref()
    }

    /// Descriptive message metadata, if present.
    pub fn message(&self) -> Option<&str> {
        self.message.as_deref()
    }

    /// Compute the domain-separated identity of the canonical record body.
    pub fn id(&self) -> Result<CommitId, CommitError> {
        let body = self.encode_body()?;
        let mut hasher = Sha256::new();
        hasher.update(IDENTITY_DOMAIN);
        hasher.update(body);
        Ok(CommitId(hasher.finalize().into()))
    }

    fn encode_body(&self) -> Result<Vec<u8>, CommitError> {
        let parent_bytes = self
            .parents
            .len()
            .checked_mul(ID_LEN)
            .ok_or(CommitError::Format(CommitFormatError::Limit))?;
        let mut capacity = 4usize + 2 + ID_LEN + 2 + parent_bytes + 1 + 1 + 1 + CHECKSUM_LEN;
        if self.timestamp.is_some() {
            capacity = capacity
                .checked_add(12)
                .ok_or(CommitError::Format(CommitFormatError::Limit))?;
        }
        for text in [&self.author, &self.message].into_iter().flatten() {
            capacity = capacity
                .checked_add(4 + text.len())
                .ok_or(CommitError::Format(CommitFormatError::Limit))?;
        }
        if capacity > MAX_RECORD_BYTES {
            return Err(CommitError::Format(CommitFormatError::Limit));
        }
        let mut body = Vec::new();
        body.try_reserve_exact(capacity - CHECKSUM_LEN)
            .map_err(|_| CommitError::Format(CommitFormatError::Limit))?;
        body.extend_from_slice(MAGIC);
        body.extend_from_slice(&VERSION.to_le_bytes());
        body.extend_from_slice(self.manifest.as_bytes());
        let count = u16::try_from(self.parents.len())
            .map_err(|_| CommitError::Format(CommitFormatError::Limit))?;
        body.extend_from_slice(&count.to_le_bytes());
        for parent in &self.parents {
            body.extend_from_slice(parent.as_bytes());
        }
        match self.timestamp {
            None => body.push(0),
            Some(value) => {
                body.push(1);
                body.extend_from_slice(&value.seconds.to_le_bytes());
                body.extend_from_slice(&value.nanoseconds.to_le_bytes());
            }
        }
        encode_text(&mut body, self.author.as_deref());
        encode_text(&mut body, self.message.as_deref());
        if body.len() + CHECKSUM_LEN > MAX_RECORD_BYTES {
            return Err(CommitError::Format(CommitFormatError::Limit));
        }
        Ok(body)
    }

    fn record_bytes(&self) -> Result<Vec<u8>, CommitError> {
        let mut record = self.encode_body()?;
        let checksum = Sha256::digest(&record);
        record.extend_from_slice(&checksum);
        Ok(record)
    }

    fn decode(record: &[u8], expected: CommitId) -> Result<Self, CommitError> {
        if record.len() > MAX_RECORD_BYTES {
            return Err(CommitError::Format(CommitFormatError::Limit));
        }
        if record.len() < 4 + 2 + ID_LEN + 2 + 3 + CHECKSUM_LEN {
            return Err(CommitError::Format(CommitFormatError::Truncated));
        }
        let body_end = record.len() - CHECKSUM_LEN;
        let (body, checksum) = record.split_at(body_end);
        if Sha256::digest(body).as_slice() != checksum {
            return Err(CommitError::Format(CommitFormatError::Checksum));
        }
        let mut input = Reader { bytes: body, at: 0 };
        if input.take(4)? != MAGIC {
            return Err(CommitError::Format(CommitFormatError::Magic));
        }
        let version = input.u16()?;
        if version != VERSION {
            return Err(CommitError::Format(CommitFormatError::Version {
                found: version,
            }));
        }
        let manifest = ManifestId(input.array()?);
        let count = usize::from(input.u16()?);
        if count > MAX_PARENTS {
            return Err(CommitError::Format(CommitFormatError::Limit));
        }
        let mut parents = Vec::new();
        parents
            .try_reserve_exact(count)
            .map_err(|_| CommitError::Format(CommitFormatError::Limit))?;
        let mut unique = HashSet::with_capacity(count);
        for _ in 0..count {
            let parent = CommitId(input.array()?);
            if !unique.insert(parent) {
                return Err(CommitError::Format(CommitFormatError::DuplicateParent));
            }
            parents.push(parent);
        }
        let timestamp = match input.u8()? {
            0 => None,
            1 => {
                let seconds = input.i64()?;
                let nanoseconds = input.u32()?;
                if nanoseconds >= 1_000_000_000 {
                    return Err(CommitError::Format(CommitFormatError::Timestamp));
                }
                Some(CommitTimestamp {
                    seconds,
                    nanoseconds,
                })
            }
            _ => return Err(CommitError::Format(CommitFormatError::Tag)),
        };
        let author = input.text()?;
        let message = input.text()?;
        if input.at != body.len() {
            return Err(CommitError::Format(CommitFormatError::Trailing));
        }
        let commit = Self {
            manifest,
            parents,
            timestamp,
            author,
            message,
        };
        if commit.id()? != expected {
            return Err(CommitError::Format(CommitFormatError::Identity));
        }
        Ok(commit)
    }
}

fn validate_text(value: Option<&str>) -> Result<(), CommitError> {
    if value.is_some_and(|text| text.len() > MAX_TEXT_BYTES) {
        return Err(CommitError::Format(CommitFormatError::Limit));
    }
    Ok(())
}

fn encode_text(body: &mut Vec<u8>, value: Option<&str>) {
    match value {
        None => body.push(0),
        Some(text) => {
            body.push(1);
            body.extend_from_slice(&(text.len() as u32).to_le_bytes());
            body.extend_from_slice(text.as_bytes());
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8], CommitError> {
        let end = self
            .at
            .checked_add(length)
            .ok_or(CommitError::Format(CommitFormatError::Limit))?;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or(CommitError::Format(CommitFormatError::Truncated))?;
        self.at = end;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], CommitError> {
        self.take(N)?
            .try_into()
            .map_err(|_| CommitError::Format(CommitFormatError::Truncated))
    }

    fn u8(&mut self) -> Result<u8, CommitError> {
        Ok(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16, CommitError> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    fn u32(&mut self) -> Result<u32, CommitError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn i64(&mut self) -> Result<i64, CommitError> {
        Ok(i64::from_le_bytes(self.array()?))
    }

    fn text(&mut self) -> Result<Option<String>, CommitError> {
        match self.u8()? {
            0 => Ok(None),
            1 => {
                let length = usize::try_from(self.u32()?)
                    .map_err(|_| CommitError::Format(CommitFormatError::Limit))?;
                if length > MAX_TEXT_BYTES {
                    return Err(CommitError::Format(CommitFormatError::Limit));
                }
                let bytes = self.take(length)?;
                let text = std::str::from_utf8(bytes)
                    .map_err(|_| CommitError::Format(CommitFormatError::Utf8))?;
                Ok(Some(text.to_owned()))
            }
            _ => Err(CommitError::Format(CommitFormatError::Tag)),
        }
    }
}

/// Persistent immutable commit namespace over a V1 [`VersionStore`].
pub struct CommitStore<'a> {
    versions: &'a VersionStore,
    directory: PathBuf,
}

impl<'a> CommitStore<'a> {
    /// Open or create the immutable `commits/` namespace for this store.
    pub fn open(versions: &'a VersionStore) -> Result<Self, CommitError> {
        let directory = versions.root().join("commits");
        match fs::metadata(&directory) {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => {
                return Err(CommitError::Storage(StorageError::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "commits path is not a directory",
                ))));
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => fs::create_dir(&directory)?,
            Err(error) => return Err(error.into()),
        }
        Ok(Self {
            versions,
            directory,
        })
    }

    /// Publish or reuse an immutable V1 manifest by `ManifestId`.
    pub fn publish_manifest(&self, manifest: &crate::Manifest) -> Result<ManifestId, CommitError> {
        self.resolve_manifest(manifest)?;
        self.versions
            .publish_manifest_validated(manifest)
            .map_err(CommitError::Storage)
    }

    /// Read and validate one commit file and its content-addressed path.
    pub fn get(&self, id: CommitId) -> Result<Commit, CommitError> {
        let bytes = read_record(&self.path(id))?;
        Commit::decode(&bytes, id)
    }

    pub(crate) fn list_commit_ids(&self, limit: usize) -> Result<Vec<CommitId>, CommitError> {
        let mut ids = Vec::new();
        for entry in fs::read_dir(&self.directory)? {
            let entry = entry?;
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if let Some(id) = parse_commit_file_name(&name)? {
                if ids.len() == limit {
                    return Err(CommitError::Resource);
                }
                ids.try_reserve(1).map_err(|_| CommitError::Resource)?;
                ids.push(id);
            }
        }
        ids.sort_unstable();
        Ok(ids)
    }

    pub(crate) fn record_len(&self, id: CommitId) -> Result<u64, CommitError> {
        Ok(fs::metadata(self.path(id))?.len())
    }

    pub(crate) fn versions(&self) -> &VersionStore {
        self.versions
    }
    /// Return a commit's parents in the order stored in its canonical record.
    pub fn parents(&self, id: CommitId) -> Result<Vec<CommitId>, CommitError> {
        let commit = self.get_requested_commit(id)?;
        let mut parents = Vec::new();
        parents
            .try_reserve_exact(commit.parents().len())
            .map_err(|_| CommitError::Resource)?;
        parents.extend_from_slice(commit.parents());
        Ok(parents)
    }

    /// Find the immutable V1 manifest referenced by `id` without creating a named version.
    /// This scans named manifests by identity but does not read canonical payloads.
    pub fn manifest_for_commit(&self, id: CommitId) -> Result<Manifest, CommitError> {
        let commit = self.get_requested_commit(id)?;
        self.find_manifest(commit.manifest_id())
    }

    /// Resolve and validate the complete commit ancestry and payload closure into an owned snapshot.
    /// Use the returned collection for repeated searches; no named-version file is created.
    pub fn prepare_commit(&self, id: CommitId) -> Result<Collection, CommitError> {
        let graph = self.validate_heads(&[id])?;
        let target = graph.commits.get(&id).ok_or(CommitError::Resource)?;
        let target_manifest = target.manifest_id();
        let mut seen = HashSet::new();
        seen.try_reserve(graph.commits.len())
            .map_err(|_| CommitError::Resource)?;
        let mut prepared = None;
        for commit_id in &graph.preorder {
            let commit = graph.commits.get(commit_id).ok_or(CommitError::Resource)?;
            let manifest_id = commit.manifest_id();
            if !seen.insert(manifest_id) {
                continue;
            }
            let manifest = self.find_manifest(manifest_id)?;
            let collection = self.resolve_manifest(&manifest)?;
            if manifest_id == target_manifest {
                prepared = Some(collection);
            }
        }
        prepared.ok_or(CommitError::Resource)
    }

    /// Perform exact historical search by CommitId. Use [`Self::prepare_commit`] for repeated queries.
    pub fn search_commit(
        &self,
        id: CommitId,
        query: &[f32],
        k: usize,
    ) -> Result<Vec<Hit>, CommitError> {
        self.prepare_commit(id)?
            .search(query, k)
            .map_err(|error| CommitError::Storage(StorageError::Rejected(error)))
    }

    /// Return whether `ancestor` is reachable from `descendant`. A commit is its own ancestor.
    pub fn is_ancestor(
        &self,
        ancestor: CommitId,
        descendant: CommitId,
    ) -> Result<bool, CommitError> {
        let graph = self.validate_heads(&[descendant, ancestor])?;
        Ok(reachable_ids(descendant, &graph.commits)?.contains(&ancestor))
    }

    /// Return reachable commits in deterministic depth-first preorder: head first, then parents in stored order.
    pub fn reachable_history(&self, head: CommitId) -> Result<Vec<CommitId>, CommitError> {
        Ok(self.validate_heads(&[head])?.preorder)
    }

    /// Return a unique best common ancestor, `None` for unrelated histories, or `AmbiguousBase`.
    pub fn common_ancestor(
        &self,
        left: CommitId,
        right: CommitId,
    ) -> Result<Option<CommitId>, CommitError> {
        let graph = self.validate_heads(&[left, right])?;
        let left_ancestors = reachable_ids(left, &graph.commits)?;
        let right_ancestors = reachable_ids(right, &graph.commits)?;
        let mut common = HashSet::new();
        common
            .try_reserve(left_ancestors.len().min(right_ancestors.len()))
            .map_err(|_| CommitError::Resource)?;
        for id in left_ancestors.intersection(&right_ancestors) {
            common.insert(*id);
        }
        if common.is_empty() {
            return Ok(None);
        }

        let mut pending = Vec::new();
        let mut visited = HashSet::new();
        let mut dominated = HashSet::new();
        pending
            .try_reserve(graph.commits.len())
            .map_err(|_| CommitError::Resource)?;
        visited
            .try_reserve(graph.commits.len())
            .map_err(|_| CommitError::Resource)?;
        dominated
            .try_reserve(common.len())
            .map_err(|_| CommitError::Resource)?;
        for id in &common {
            let commit = graph.commits.get(id).ok_or(CommitError::Resource)?;
            pending
                .try_reserve(commit.parents().len())
                .map_err(|_| CommitError::Resource)?;
            pending.extend_from_slice(commit.parents());
        }
        while let Some(id) = pending.pop() {
            if !visited.insert(id) {
                continue;
            }
            if common.contains(&id) {
                dominated.insert(id);
            }
            let commit = graph.commits.get(&id).ok_or(CommitError::Resource)?;
            pending
                .try_reserve(commit.parents().len())
                .map_err(|_| CommitError::Resource)?;
            pending.extend_from_slice(commit.parents());
        }
        let mut best = Vec::new();
        best.try_reserve_exact(common.len())
            .map_err(|_| CommitError::Resource)?;
        best.extend(common.into_iter().filter(|id| !dominated.contains(id)));
        best.sort_unstable();
        match best.as_slice() {
            [] => Ok(None),
            [only] => Ok(Some(*only)),
            _ => Err(CommitError::AmbiguousBase { candidates: best }),
        }
    }

    fn get_requested_commit(&self, id: CommitId) -> Result<Commit, CommitError> {
        self.get(id).map_err(|error| match error {
            CommitError::Storage(StorageError::Io(ref io))
                if io.kind() == io::ErrorKind::NotFound =>
            {
                CommitError::MissingCommit(id)
            }
            other => other,
        })
    }

    fn find_manifest(&self, id: ManifestId) -> Result<Manifest, CommitError> {
        self.versions
            .find_manifest_by_id(id)
            .map_err(|error| match error {
                StorageError::Io(ref io) if io.kind() == io::ErrorKind::NotFound => {
                    CommitError::MissingManifest(id)
                }
                other => CommitError::Storage(other),
            })
    }

    fn resolve_manifest(&self, manifest: &Manifest) -> Result<Collection, CommitError> {
        for record in manifest.records() {
            if !self.versions.objects().contains(&record.content_id) {
                return Err(CommitError::MissingPayload(record.content_id));
            }
        }
        manifest
            .resolve(self.versions.objects())
            .map_err(|error| match error {
                StorageError::Io(ref io) if io.kind() == io::ErrorKind::NotFound => {
                    CommitError::MissingPayloadSegment
                }
                other => CommitError::Storage(other),
            })
    }

    /// Publish an immutable commit after validating its manifest and ancestry.
    pub fn publish(&self, commit: &Commit) -> Result<CommitId, CommitError> {
        let id = commit.id()?;
        let manifest = self
            .versions
            .find_manifest_by_id(commit.manifest_id())
            .map_err(|error| match error {
                StorageError::Io(ref io) if io.kind() == io::ErrorKind::NotFound => {
                    CommitError::MissingManifest(commit.manifest_id())
                }
                other => CommitError::Storage(other),
            })?;
        manifest.resolve(self.versions.objects())?;
        let ancestors = self.validate_ancestry(&commit.parents)?;
        if ancestors.contains_key(&id) {
            return Err(CommitError::Cycle(id));
        }
        let path = self.path(id);
        let record = commit.record_bytes()?;
        if path.exists() {
            return self.confirm_duplicate(id, &record);
        }
        match storage::publish_immutable_file(&path, |writer| {
            writer.write_all(&record)?;
            Ok(())
        }) {
            Ok(()) => Ok(id),
            Err(StorageError::Io(error)) if error.kind() == io::ErrorKind::AlreadyExists => {
                self.confirm_duplicate(id, &record)
            }
            Err(error) => Err(CommitError::Storage(error)),
        }
    }

    /// Verify ancestry, manifest identities, and canonical payloads for `heads`.
    pub fn validate_history(&self, heads: &[CommitId]) -> Result<HistoryReport, CommitError> {
        let commits = self.validate_ancestry(heads)?;
        let mut manifests = HashSet::new();
        for commit in commits.values() {
            if manifests.insert(commit.manifest_id()) {
                let manifest = self
                    .versions
                    .find_manifest_by_id(commit.manifest_id())
                    .map_err(|error| match error {
                        StorageError::Io(ref io) if io.kind() == io::ErrorKind::NotFound => {
                            CommitError::MissingManifest(commit.manifest_id())
                        }
                        other => CommitError::Storage(other),
                    })?;
                manifest.resolve(self.versions.objects())?;
            }
        }
        Ok(HistoryReport {
            commits: commits.len(),
            manifests: manifests.len(),
        })
    }

    fn confirm_duplicate(&self, id: CommitId, expected: &[u8]) -> Result<CommitId, CommitError> {
        let existing = read_record(&self.path(id))?;
        Commit::decode(&existing, id)?;
        if existing == expected {
            Ok(id)
        } else {
            Err(CommitError::Collision(id))
        }
    }

    fn validate_ancestry(
        &self,
        roots: &[CommitId],
    ) -> Result<HashMap<CommitId, Commit>, CommitError> {
        Ok(walk_ancestry(roots, |id| {
            self.get(id).map_err(|error| match error {
                CommitError::Storage(StorageError::Io(ref io))
                    if io.kind() == io::ErrorKind::NotFound =>
                {
                    CommitError::MissingParent(id)
                }
                other => other,
            })
        })?
        .commits)
    }

    fn validate_heads(&self, roots: &[CommitId]) -> Result<AncestryGraph, CommitError> {
        walk_ancestry(roots, |id| {
            self.get(id).map_err(|error| match error {
                CommitError::Storage(StorageError::Io(ref io))
                    if io.kind() == io::ErrorKind::NotFound && roots.contains(&id) =>
                {
                    CommitError::MissingCommit(id)
                }
                CommitError::Storage(StorageError::Io(ref io))
                    if io.kind() == io::ErrorKind::NotFound =>
                {
                    CommitError::MissingParent(id)
                }
                other => other,
            })
        })
    }

    fn path(&self, id: CommitId) -> PathBuf {
        self.directory.join(format!("c-{id}.vfcm"))
    }
}

fn parse_commit_file_name(name: &str) -> Result<Option<CommitId>, CommitError> {
    let Some(hex) = name
        .strip_prefix("c-")
        .and_then(|name| name.strip_suffix(".vfcm"))
    else {
        return Ok(None);
    };
    if hex.len() != ID_LEN * 2
        || !hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(CommitError::Format(CommitFormatError::Identity));
    }
    let mut bytes = [0; ID_LEN];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[index * 2..index * 2 + 2], 16)
            .map_err(|_| CommitError::Format(CommitFormatError::Identity))?;
    }
    Ok(Some(CommitId::from_bytes(bytes)))
}

fn read_record(path: &PathBuf) -> Result<Vec<u8>, CommitError> {
    let file = fs::File::open(path)?;
    let declared = file.metadata()?.len();
    if declared > MAX_RECORD_BYTES as u64 {
        return Err(CommitError::Format(CommitFormatError::Limit));
    }
    let capacity =
        usize::try_from(declared).map_err(|_| CommitError::Format(CommitFormatError::Limit))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(capacity)
        .map_err(|_| CommitError::Format(CommitFormatError::Limit))?;
    let mut bounded = file.take(MAX_RECORD_BYTES as u64 + 1);
    bounded.read_to_end(&mut bytes)?;
    if bytes.len() > MAX_RECORD_BYTES {
        return Err(CommitError::Format(CommitFormatError::Limit));
    }
    Ok(bytes)
}

struct AncestryGraph {
    commits: HashMap<CommitId, Commit>,
    preorder: Vec<CommitId>,
}

fn walk_ancestry(
    roots: &[CommitId],
    mut load: impl FnMut(CommitId) -> Result<Commit, CommitError>,
) -> Result<AncestryGraph, CommitError> {
    let mut states = HashMap::<CommitId, u8>::new();
    let mut commits = HashMap::new();
    let mut preorder = Vec::new();
    let mut stack = Vec::new();
    stack
        .try_reserve(roots.len())
        .map_err(|_| CommitError::Resource)?;
    for root in roots.iter().rev() {
        stack.push((*root, false));
    }
    while let Some((id, exiting)) = stack.pop() {
        if exiting {
            states.insert(id, 2);
            continue;
        }
        match states.get(&id).copied() {
            Some(1) => return Err(CommitError::Cycle(id)),
            Some(2) => continue,
            _ => {}
        }
        let commit = load(id)?;
        states.try_reserve(1).map_err(|_| CommitError::Resource)?;
        commits.try_reserve(1).map_err(|_| CommitError::Resource)?;
        preorder.try_reserve(1).map_err(|_| CommitError::Resource)?;
        stack
            .try_reserve(commit.parents().len().saturating_add(1))
            .map_err(|_| CommitError::Resource)?;
        states.insert(id, 1);
        preorder.push(id);
        stack.push((id, true));
        for parent in commit.parents().iter().rev() {
            stack.push((*parent, false));
        }
        commits.insert(id, commit);
    }
    Ok(AncestryGraph { commits, preorder })
}

fn reachable_ids(
    start: CommitId,
    graph: &HashMap<CommitId, Commit>,
) -> Result<HashSet<CommitId>, CommitError> {
    let mut reachable = HashSet::new();
    let mut pending = Vec::new();
    reachable
        .try_reserve(graph.len())
        .map_err(|_| CommitError::Resource)?;
    pending
        .try_reserve(graph.len())
        .map_err(|_| CommitError::Resource)?;
    pending.push(start);
    while let Some(id) = pending.pop() {
        if !reachable.insert(id) {
            continue;
        }
        let commit = graph.get(&id).ok_or(CommitError::Resource)?;
        pending
            .try_reserve(commit.parents().len())
            .map_err(|_| CommitError::Resource)?;
        pending.extend_from_slice(commit.parents());
    }
    Ok(reachable)
}

/// Counts from a successful full closure validation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HistoryReport {
    /// Number of unique commits verified from the requested heads.
    pub commits: usize,
    /// Number of unique V1 manifest identities verified.
    pub manifests: usize,
}

/// Structural problems in a VFCM record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CommitFormatError {
    /// Magic bytes are not `VFCM`.
    Magic,
    /// The record version is not supported.
    Version { found: u16 },
    /// The SHA-256 body checksum does not match.
    Checksum,
    /// The canonical body does not hash to the requested CommitId.
    Identity,
    /// The input ended before a field or checksum was complete.
    Truncated,
    /// Bytes remain after the final canonical field.
    Trailing,
    /// An optional-field tag is not 0 or 1.
    Tag,
    /// A text field is not valid UTF-8.
    Utf8,
    /// Nanoseconds are outside the canonical range.
    Timestamp,
    /// A parent ID appears more than once.
    DuplicateParent,
    /// A declared size exceeds a format limit.
    Limit,
}

/// Failure while constructing, reading, validating, or publishing a commit.
#[derive(Debug)]
pub enum CommitError {
    Storage(StorageError),
    Format(CommitFormatError),
    MissingCommit(CommitId),
    MissingManifest(ManifestId),
    MissingPayload(ContentId),
    MissingPayloadSegment,
    MissingParent(CommitId),
    AmbiguousBase { candidates: Vec<CommitId> },
    Cycle(CommitId),
    Collision(CommitId),
    Resource,
}

impl fmt::Display for CommitError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(error) => write!(formatter, "{error}"),
            Self::Format(error) => write!(formatter, "invalid commit record: {error:?}"),
            Self::MissingCommit(id) => write!(formatter, "commit {id} is not published"),
            Self::MissingManifest(id) => write!(formatter, "manifest {id} is not published"),
            Self::MissingPayload(id) => {
                write!(formatter, "canonical payload {id} is not published")
            }
            Self::MissingPayloadSegment => {
                formatter.write_str("a canonical payload segment is missing")
            }
            Self::MissingParent(id) => write!(formatter, "parent commit {id} is not published"),
            Self::AmbiguousBase { candidates } => {
                write!(formatter, "multiple best common ancestors: {candidates:?}")
            }
            Self::Cycle(id) => write!(formatter, "commit ancestry contains a cycle at {id}"),
            Self::Collision(id) => write!(formatter, "commit identity collision at {id}"),
            Self::Resource => {
                formatter.write_str("unable to reserve memory for commit history operation")
            }
        }
    }
}

impl std::error::Error for CommitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            _ => None,
        }
    }
}

impl From<StorageError> for CommitError {
    fn from(error: StorageError) -> Self {
        Self::Storage(error)
    }
}

impl From<io::Error> for CommitError {
    fn from(error: io::Error) -> Self {
        Self::Storage(StorageError::Io(error))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::Manifest;

    fn publication_fixture(label: &str) -> (PathBuf, VersionStore, Manifest) {
        let root =
            std::env::temp_dir().join(format!("vectorforge-v2-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let mut versions = VersionStore::open(&root, 1).expect("open");
        versions.objects_mut().put_batch(&[&[1.0]]).expect("object");
        let manifest = Manifest::try_from_records(
            1,
            crate::Metric::Dot,
            vec![crate::LogicalRecord {
                id: 1,
                content_id: crate::ContentId::from_components(&[1.0]).expect("content"),
            }],
        )
        .expect("manifest");
        versions.publish_version("v1", &manifest).expect("version");
        (root, versions, manifest)
    }

    fn sample() -> Commit {
        Commit::new(
            ManifestId::from_bytes([1; ID_LEN]),
            vec![CommitId::from_bytes([2; ID_LEN])],
            Some(CommitTimestamp {
                seconds: -12,
                nanoseconds: 345,
            }),
            Some("author".into()),
            Some("message".into()),
        )
        .expect("valid fixture")
    }

    fn decode_hex(text: &str) -> Vec<u8> {
        text.as_bytes()
            .chunks(2)
            .map(|pair| {
                assert_eq!(pair.len(), 2, "golden hex must have even length");
                let pair = std::str::from_utf8(pair).expect("ascii hex");
                u8::from_str_radix(pair, 16).expect("hex byte")
            })
            .collect()
    }

    #[test]
    fn canonical_v1_golden_vectors_cover_identity_fields_and_parent_order() {
        let manifest = ManifestId::from_bytes([1; ID_LEN]);
        let first_parent = CommitId::from_bytes([2; ID_LEN]);
        let second_parent = CommitId::from_bytes([3; ID_LEN]);
        let cases = [
            (
                Commit::new(
                    ManifestId::from_bytes([4; ID_LEN]),
                    vec![],
                    None,
                    None,
                    None,
                )
                .expect("different manifest"),
                "6da09a8fc54352047b69a86c9b167b801bd9d376113d6262f79ad1d9731b3957",
                "5646434d010004040404040404040404040404040404040404040404040404040404040404040000000000734e6dfce9497b32786d8d45e873a225549e3e2a0606aadd6566f1ae6ed12f84",
            ),
            (
                Commit::new(manifest, vec![], None, None, None).expect("root"),
                "a9673a9655986f0b427c8141b7d11a12372eedbda4bf5d653c75cb14ecd25553",
                "5646434d010001010101010101010101010101010101010101010101010101010101010101010000000000990d57d01ba68991e84834d07906909cc0d33c94543d579bf7f4ca2a07ad58c1",
            ),
            (
                Commit::new(
                    manifest,
                    vec![first_parent],
                    Some(CommitTimestamp {
                        seconds: i64::MAX,
                        nanoseconds: 999_999_999,
                    }),
                    Some("a".into()),
                    None,
                )
                .expect("single parent"),
                "68180828f88f0524dc02bdd05a6c4bf20457ca960ed5d3c7888427123694e99a",
                "5646434d010001010101010101010101010101010101010101010101010101010101010101010100020202020202020202020202020202020202020202020202020202020202020201ffffffffffffff7fffc99a3b0101000000610093ff445b320ab00fef2cab48b3ce5f2e78b2684e735a56edf3a864e6ce528463",
            ),
            (
                Commit::new(
                    manifest,
                    vec![first_parent, second_parent],
                    None,
                    Some(String::new()),
                    Some("m".into()),
                )
                .expect("multi-parent"),
                "5512022cced89ec3cbcf6d44bc1ac05661ec7fcccd7bb4be5197d73312a70c7a",
                "5646434d0100010101010101010101010101010101010101010101010101010101010101010102000202020202020202020202020202020202020202020202020202020202020202030303030303030303030303030303030303030303030303030303030303030300010000000001010000006d6a5e47b3e973d43535be680c10bfa932091d6493ab1766ddda7c4f2771619570",
            ),
            (
                Commit::new(
                    manifest,
                    vec![second_parent, first_parent],
                    None,
                    Some(String::new()),
                    Some("m".into()),
                )
                .expect("reversed multi-parent"),
                "fb51098ebd7f574c003e0c20a74560448b88b17b150f07ed3d85f24faa15d307",
                "5646434d0100010101010101010101010101010101010101010101010101010101010101010102000303030303030303030303030303030303030303030303030303030303030303020202020202020202020202020202020202020202020202020202020202020200010000000001010000006da4db0f3544be2e5d8d74feb5d2c3204a7e1d41c818fffbffee0e6de4a32e1a3e",
            ),
            (
                Commit::new(
                    manifest,
                    vec![],
                    Some(CommitTimestamp {
                        seconds: i64::MIN,
                        nanoseconds: 0,
                    }),
                    None,
                    None,
                )
                .expect("minimum timestamp"),
                "d961d64bb6d9ff92ffb3df36d9f005e51095267ccb52f6bc9d58b561bbf06ea1",
                "5646434d010001010101010101010101010101010101010101010101010101010101010101010000010000000000000080000000000000e18c1fcf48aee5db6beb8fa54a6ee8e8c55cc971dc8ca572e725ac0e0185092d",
            ),
        ];

        for (commit, expected_id, expected_record) in cases {
            assert_eq!(commit.id().expect("id").to_string(), expected_id);
            let record = commit.record_bytes().expect("record");
            assert_eq!(record, decode_hex(expected_record));
            assert_eq!(
                Commit::decode(&record, commit.id().expect("id")).expect("decode"),
                commit
            );
        }
    }

    #[test]
    fn canonical_record_round_trips_and_detects_corruption_and_truncation() {
        let commit = sample();
        let id = commit.id().expect("id");
        let record = commit.record_bytes().expect("record");
        assert_eq!(Commit::decode(&record, id).expect("decode"), commit);

        let mut damaged = record.clone();
        damaged[7] ^= 1;
        assert!(matches!(
            Commit::decode(&damaged, id),
            Err(CommitError::Format(CommitFormatError::Checksum))
        ));
        assert!(matches!(
            Commit::decode(&record[..record.len() - 1], id),
            Err(CommitError::Format(
                CommitFormatError::Checksum | CommitFormatError::Truncated
            ))
        ));
        assert!(matches!(
            Commit::decode(&record[..10], id),
            Err(CommitError::Format(CommitFormatError::Truncated))
        ));

        let mut trailing = record[..record.len() - CHECKSUM_LEN].to_vec();
        trailing.push(0);
        let checksum = Sha256::digest(&trailing);
        trailing.extend_from_slice(&checksum);
        assert!(matches!(
            Commit::decode(&trailing, id),
            Err(CommitError::Format(CommitFormatError::Trailing))
        ));
    }

    #[test]
    fn manifest_identity_matches_the_existing_v1_checksum() {
        let manifest = Manifest::try_from_records(
            1,
            crate::Metric::Dot,
            vec![crate::LogicalRecord {
                id: 4,
                content_id: crate::ContentId::from_components(&[3.0]).expect("content"),
            }],
        )
        .expect("manifest");
        let mut bytes = Vec::new();
        manifest.encode(&mut bytes).expect("encode V1");
        assert_eq!(
            manifest.id().expect("id").as_bytes(),
            &bytes[bytes.len() - CHECKSUM_LEN..]
        );
    }

    #[test]
    fn unsupported_version_with_valid_checksum_is_reported_precisely() {
        let commit = sample();
        let id = commit.id().expect("id");
        let mut record = commit.record_bytes().expect("record");
        record[4..6].copy_from_slice(&2u16.to_le_bytes());
        let body_end = record.len() - CHECKSUM_LEN;
        let checksum = Sha256::digest(&record[..body_end]);
        record[body_end..].copy_from_slice(&checksum);
        assert!(matches!(
            Commit::decode(&record, id),
            Err(CommitError::Format(CommitFormatError::Version { found: 2 }))
        ));
    }

    #[test]
    fn store_rejects_oversized_files_before_unbounded_reading() {
        let (root, versions, _) = publication_fixture("oversized");
        let store = CommitStore::open(&versions).expect("commit store");
        let id = CommitId::from_bytes([12; ID_LEN]);
        fs::write(store.path(id), vec![0; MAX_RECORD_BYTES + 1]).expect("oversized record");
        assert!(matches!(
            store.get(id),
            Err(CommitError::Format(CommitFormatError::Limit))
        ));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn rejects_invalid_tags_and_enforces_parent_and_text_limits() {
        let root = Commit::new(
            ManifestId::from_bytes([1; ID_LEN]),
            vec![],
            None,
            None,
            None,
        )
        .expect("root");
        let id = root.id().expect("id");
        let mut invalid_tag = root.record_bytes().expect("record");
        invalid_tag[40] = 2;
        let body_end = invalid_tag.len() - CHECKSUM_LEN;
        let checksum = Sha256::digest(&invalid_tag[..body_end]);
        invalid_tag[body_end..].copy_from_slice(&checksum);
        assert!(matches!(
            Commit::decode(&invalid_tag, id),
            Err(CommitError::Format(CommitFormatError::Tag))
        ));

        let mut parents = Vec::new();
        for value in 0u64..MAX_PARENTS as u64 {
            let mut bytes = [0; ID_LEN];
            bytes[..8].copy_from_slice(&value.to_le_bytes());
            parents.push(CommitId::from_bytes(bytes));
        }
        let maximum = Commit::new(root.manifest_id(), parents.clone(), None, None, None)
            .expect("parent limit accepted");
        let record = maximum.record_bytes().expect("max-parent record");
        assert_eq!(
            Commit::decode(&record, maximum.id().expect("id")).expect("decode"),
            maximum
        );
        parents.push(CommitId::from_bytes([0xff; ID_LEN]));
        assert!(matches!(
            Commit::new(root.manifest_id(), parents, None, None, None),
            Err(CommitError::Format(CommitFormatError::Limit))
        ));

        let text_at_limit = Commit::new(
            root.manifest_id(),
            vec![],
            None,
            Some("a".repeat(MAX_TEXT_BYTES)),
            None,
        )
        .expect("text limit accepted");
        let record = text_at_limit.record_bytes().expect("max-text record");
        assert_eq!(
            Commit::decode(&record, text_at_limit.id().expect("id")).expect("decode"),
            text_at_limit
        );
        assert!(matches!(
            Commit::new(
                root.manifest_id(),
                vec![],
                None,
                Some("a".repeat(MAX_TEXT_BYTES + 1)),
                None,
            ),
            Err(CommitError::Format(CommitFormatError::Limit))
        ));
    }

    #[test]
    fn iterative_ancestry_walk_rejects_a_cycle() {
        let first = CommitId::from_bytes([10; ID_LEN]);
        let second = CommitId::from_bytes([11; ID_LEN]);
        let records = HashMap::from([
            (
                first,
                Commit::new(
                    ManifestId::from_bytes([1; ID_LEN]),
                    vec![second],
                    None,
                    None,
                    None,
                )
                .expect("synthetic first"),
            ),
            (
                second,
                Commit::new(
                    ManifestId::from_bytes([1; ID_LEN]),
                    vec![first],
                    None,
                    None,
                    None,
                )
                .expect("synthetic second"),
            ),
        ]);
        assert!(matches!(
            walk_ancestry(&[first], |id| records
                .get(&id)
                .cloned()
                .ok_or(CommitError::MissingParent(id))),
            Err(CommitError::Cycle(_))
        ));
    }

    #[test]
    fn interrupted_link_leaves_a_complete_reopenable_record() {
        let (root, versions, manifest) = publication_fixture("interrupt");
        let store = CommitStore::open(&versions).expect("commit store");
        let commit =
            Commit::new(manifest.id().expect("id"), vec![], None, None, None).expect("commit");
        let id = commit.id().expect("id");
        storage::arm_after_immutable_link();
        assert!(matches!(
            store.publish(&commit),
            Err(CommitError::Storage(
                StorageError::PublishedUnconfirmed { .. }
            ))
        ));
        assert_eq!(store.get(id).expect("complete visible file"), commit);
        assert_eq!(store.publish(&commit).expect("idempotent reopen"), id);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn failures_before_create_and_after_sync_leave_no_published_record() {
        for stage in ["before-create", "after-sync"] {
            let (root, versions, manifest) = publication_fixture(stage);
            let store = CommitStore::open(&versions).expect("commit store");
            let commit =
                Commit::new(manifest.id().expect("id"), vec![], None, None, None).expect("commit");
            let id = commit.id().expect("id");
            match stage {
                "before-create" => storage::fail_before_immutable_create(),
                "after-sync" => storage::fail_after_immutable_sync(),
                _ => unreachable!(),
            }
            assert!(matches!(
                store.publish(&commit),
                Err(CommitError::Storage(StorageError::Io(_)))
            ));
            assert!(matches!(
                store.get(id),
                Err(CommitError::Storage(StorageError::Io(ref error)))
                    if error.kind() == io::ErrorKind::NotFound
            ));
            assert!(
                fs::read_dir(root.join("commits"))
                    .expect("commit directory")
                    .next()
                    .is_none()
            );
            let _ = fs::remove_dir_all(root);
        }
    }
    #[test]
    fn missing_payload_identity_has_a_typed_error() {
        let (_root, versions, _published) = publication_fixture("missing-payload-id");
        let store = CommitStore::open(&versions).expect("commit store");
        let missing = crate::ContentId::from_digest([0xA7; ID_LEN]);
        let manifest = Manifest::try_from_records(
            1,
            crate::Metric::Dot,
            vec![crate::LogicalRecord {
                id: 99,
                content_id: missing,
            }],
        )
        .expect("synthetic manifest");
        assert!(matches!(
            store.resolve_manifest(&manifest),
            Err(CommitError::MissingPayload(id)) if id == missing
        ));
    }
}
