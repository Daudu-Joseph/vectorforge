//! Persistent, mutable names for immutable V2 commits.
//!
//! Writers coordinate through one persistent operating-system file lock. The
//! lock is held while a branch head is read, compared, validated, and published.
//! Readers open one checksummed reference record without taking that lock.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::PathBuf;

use sha2::{Digest, Sha256};

use crate::commit::{Commit, CommitError, CommitId, CommitStore};
use crate::merge::{
    MergePlan, MergePublicationError, MergePublicationOutcome, MergeResolution, resolved_manifest,
};
use crate::storage::{self, StorageError};
use crate::version::VersionStore;

const MAGIC: &[u8; 4] = b"VFBR";
const FORMAT_VERSION: u16 = 1;
const COMMIT_ID_LEN: usize = 32;
const CHECKSUM_LEN: usize = 32;
const MIN_NAME_LEN: usize = 1;
const MAX_NAME_LEN: usize = 63;
const MIN_RECORD_LEN: usize = 7 + MIN_NAME_LEN + COMMIT_ID_LEN + CHECKSUM_LEN;
const MAX_RECORD_LEN: usize = 7 + MAX_NAME_LEN + COMMIT_ID_LEN + CHECKSUM_LEN;
const CHECKSUM_DOMAIN: &[u8] = b"VectorForge branch reference checksum v1\0";
const LOCK_FILE: &str = ".branch-writer.lock";

/// A portable branch name with one canonical lowercase spelling.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct BranchName(String);

impl BranchName {
    /// Validate and construct a portable branch name.
    pub fn new(name: impl Into<String>) -> Result<Self, BranchFormatError> {
        let name = name.into();
        if !(MIN_NAME_LEN..=MAX_NAME_LEN).contains(&name.len())
            || !name.split('-').all(|part| {
                !part.is_empty()
                    && part
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
            })
            || is_reserved_device_name(&name)
        {
            return Err(BranchFormatError::Name);
        }
        Ok(Self(name))
    }

    /// Canonical lowercase spelling.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for BranchName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

fn is_reserved_device_name(name: &str) -> bool {
    matches!(name, "con" | "prn" | "aux" | "nul")
        || (name.len() == 4
            && (name.starts_with("com") || name.starts_with("lpt"))
            && name.as_bytes()[3].is_ascii_digit()
            && name.as_bytes()[3] != b'0')
}

/// A validated branch name and its current immutable commit identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BranchRef {
    name: BranchName,
    commit_id: CommitId,
}

impl BranchRef {
    /// Branch name.
    pub fn name(&self) -> &BranchName {
        &self.name
    }

    /// Current immutable commit identity.
    pub fn commit_id(&self) -> CommitId {
        self.commit_id
    }
}

/// Structural or integrity failure in a V1 branch-reference record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BranchFormatError {
    /// The record magic does not identify a branch reference.
    Magic,
    /// The record version is not supported.
    Version { found: u16 },
    /// The record is shorter or longer than its name length permits.
    Length,
    /// The branch name is invalid or is not the canonical name in its path.
    Name,
    /// The stored checksum does not match the canonical body.
    Checksum,
}

impl fmt::Display for BranchFormatError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Magic => formatter.write_str("invalid branch reference magic"),
            Self::Version { found } => {
                write!(formatter, "unsupported branch reference version {found}")
            }
            Self::Length => formatter.write_str("invalid branch reference length"),
            Self::Name => formatter.write_str("invalid branch name in reference"),
            Self::Checksum => formatter.write_str("branch reference checksum mismatch"),
        }
    }
}

impl std::error::Error for BranchFormatError {}

/// Failure while opening, reading, comparing, or publishing a branch reference.
#[derive(Debug)]
pub enum BranchError {
    /// The branch name is already present.
    AlreadyExists(BranchName),
    /// The branch name is absent.
    NotFound(BranchName),
    /// The expected old value did not match the current head.
    StaleReference {
        /// Branch whose head changed.
        name: BranchName,
        /// Value supplied by the caller.
        expected: CommitId,
        /// Value read while holding the writer lock.
        actual: CommitId,
    },
    /// The target commit record is absent.
    MissingCommit(CommitId),
    /// The reference bytes are malformed or fail integrity checks.
    Format(BranchFormatError),
    /// Acquiring the operating-system writer lock failed.
    LockAcquire(io::Error),
    /// Reading the reference namespace or a reference file failed.
    ReferenceIo(io::Error),
    /// Commit validation failed.
    Commit(CommitError),
    /// A branch inventory exceeded the bounded reachability report capacity.
    Resource,
    /// Publication failed before the new reference became visible.
    Publication(StorageError),
    /// The replacement is visible but the requested directory barrier failed.
    PublishedUnconfirmed {
        /// Branch whose new value is visible.
        name: BranchName,
        /// New head visible at the reference path.
        new_commit: CommitId,
        /// Directory synchronization failure.
        source: io::Error,
    },
}

impl fmt::Display for BranchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyExists(name) => write!(formatter, "branch {name} already exists"),
            Self::NotFound(name) => write!(formatter, "branch {name} was not found"),
            Self::StaleReference {
                name,
                expected,
                actual,
            } => {
                write!(
                    formatter,
                    "branch {name} is at {actual}, expected {expected}"
                )
            }
            Self::MissingCommit(id) => write!(formatter, "commit {id} is not published"),
            Self::Format(error) => write!(formatter, "invalid branch reference: {error}"),
            Self::LockAcquire(error) => {
                write!(formatter, "cannot acquire branch writer lock: {error}")
            }
            Self::ReferenceIo(error) => write!(formatter, "branch reference I/O failed: {error}"),
            Self::Commit(error) => write!(formatter, "branch target commit is invalid: {error}"),
            Self::Resource => formatter.write_str("branch inventory exceeds report limits"),
            Self::Publication(error) => {
                write!(formatter, "branch reference publication failed: {error}")
            }
            Self::PublishedUnconfirmed {
                name,
                new_commit,
                source,
            } => write!(
                formatter,
                "branch {name} now points to {new_commit}, but directory durability is unconfirmed: {source}"
            ),
        }
    }
}

impl std::error::Error for BranchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Format(error) => Some(error),
            Self::LockAcquire(error) | Self::ReferenceIo(error) => Some(error),
            Self::Commit(error) => Some(error),
            Self::Publication(error) => Some(error),
            Self::PublishedUnconfirmed { source, .. } => Some(source),
            Self::AlreadyExists(_)
            | Self::NotFound(_)
            | Self::StaleReference { .. }
            | Self::MissingCommit(_)
            | Self::Resource => None,
        }
    }
}

/// Persistent branch references over one V1 [`VersionStore`] and its V2 commits.
pub struct BranchStore<'a> {
    commits: CommitStore<'a>,
    references: PathBuf,
    lock_path: PathBuf,
}

impl<'a> BranchStore<'a> {
    /// Open or create the `refs/` namespace for an existing version store.
    pub fn open(versions: &'a VersionStore) -> Result<Self, BranchError> {
        let references = versions.root().join("refs");
        match fs::create_dir(&references) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                let metadata = fs::metadata(&references).map_err(BranchError::ReferenceIo)?;
                if !metadata.is_dir() {
                    return Err(BranchError::ReferenceIo(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "refs path is not a directory",
                    )));
                }
            }
            Err(error) => return Err(BranchError::ReferenceIo(error)),
        }
        let commits = CommitStore::open(versions).map_err(BranchError::Commit)?;
        let lock_path = references.join(LOCK_FILE);
        Ok(Self {
            commits,
            references,
            lock_path,
        })
    }

    /// Create a branch at an existing, valid immutable commit.
    pub fn create_branch(&self, name: BranchName, commit_id: CommitId) -> Result<(), BranchError> {
        let _writer = self.acquire_writer_lock()?;
        let path = self.reference_path(&name);
        match fs::symlink_metadata(&path) {
            Ok(_) => return Err(BranchError::AlreadyExists(name)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(BranchError::ReferenceIo(error)),
        }
        self.validate_target(commit_id)?;
        let record = encode_reference(&name, commit_id);
        match storage::publish_immutable_file(&path, |writer| {
            writer.write_all(&record)?;
            Ok(())
        }) {
            Ok(()) => Ok(()),
            Err(StorageError::Io(error)) if error.kind() == io::ErrorKind::AlreadyExists => {
                Err(BranchError::AlreadyExists(name))
            }
            Err(StorageError::PublishedUnconfirmed { source }) => {
                Err(BranchError::PublishedUnconfirmed {
                    name,
                    new_commit: commit_id,
                    source,
                })
            }
            Err(error) => Err(BranchError::Publication(error)),
        }
    }

    /// Return one branch head after validating both its record and target commit.
    pub fn get_branch(&self, name: &BranchName) -> Result<CommitId, BranchError> {
        let commit_id = self.read_reference(name)?;
        self.validate_target(commit_id)?;
        Ok(commit_id)
    }

    /// List valid branches in deterministic name order.
    pub fn list_branches(&self) -> Result<Vec<BranchRef>, BranchError> {
        let branches = self.read_branch_refs(usize::MAX)?;
        for branch in &branches {
            let commit_id = branch.commit_id;
            self.validate_target(commit_id)?;
        }
        Ok(branches)
    }

    pub(crate) fn snapshot_branch_refs(&self, limit: usize) -> Result<Vec<BranchRef>, BranchError> {
        // A report must not create the persistent coordination file. When a
        // lock file already exists, use it to avoid observing an in-flight
        // cooperating transaction; older stores without one are checked again
        // after the full report has been assembled.
        let file = match OpenOptions::new()
            .read(true)
            .write(true)
            .truncate(false)
            .open(&self.lock_path)
        {
            Ok(file) => Some(file),
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(BranchError::LockAcquire(error)),
        };
        if let Some(file) = file {
            file.lock().map_err(BranchError::LockAcquire)?;
            let refs = self.read_branch_refs(limit);
            drop(file);
            refs
        } else {
            self.read_branch_refs(limit)
        }
    }

    pub(crate) fn commit_store(&self) -> &CommitStore<'a> {
        &self.commits
    }

    pub fn reachability_report(
        &self,
    ) -> Result<crate::ReachabilityReport, crate::ReachabilityError> {
        crate::reachability::analyze(self)
    }

    fn read_branch_refs(&self, limit: usize) -> Result<Vec<BranchRef>, BranchError> {
        let mut branches = Vec::new();
        for entry in fs::read_dir(&self.references).map_err(BranchError::ReferenceIo)? {
            let entry = entry.map_err(BranchError::ReferenceIo)?;
            let Some(file_name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let Some(raw_name) = file_name
                .strip_prefix("branch-")
                .and_then(|value| value.strip_suffix(".vfref"))
            else {
                continue;
            };
            if branches.len() == limit {
                return Err(BranchError::Resource);
            }
            branches.try_reserve(1).map_err(|_| BranchError::Resource)?;
            let name = BranchName::new(raw_name.to_owned()).map_err(BranchError::Format)?;
            let commit_id = self.read_reference(&name)?;
            branches.push(BranchRef { name, commit_id });
        }
        branches.sort_by(|left, right| left.name.cmp(&right.name));
        Ok(branches)
    }

    /// Advance a branch if its current head equals `expected_old`.
    ///
    /// The store-wide OS lock covers current-head lookup, expected-value
    /// comparison, target-record validation, file synchronization, replacement,
    /// and the available directory barrier. Repeating an ambiguous operation
    /// with the same expected value cannot overwrite a later head: the next
    /// transaction reads and compares the current value while holding the lock.
    pub fn advance_branch(
        &self,
        name: &BranchName,
        expected_old: CommitId,
        new_commit: CommitId,
    ) -> Result<(), BranchError> {
        let _writer = self.acquire_writer_lock()?;
        self.advance_branch_locked(name, expected_old, new_commit)
    }

    /// Publish a merge plan while holding the store-wide writer lock from the
    /// authoritative target-head check through reference publication.
    ///
    /// The source is pinned by the immutable CommitId in `plan`. Caller-supplied
    /// plans and resolutions are revalidated under the lock. Payload verification
    /// and immutable writes occur while locked to preserve the transaction boundary.
    pub fn publish_merge(
        &self,
        target_branch: &BranchName,
        plan: &MergePlan,
        resolutions: &[MergeResolution],
    ) -> Result<MergePublicationOutcome, MergePublicationError> {
        let _writer = self
            .acquire_writer_lock()
            .map_err(MergePublicationError::Branch)?;
        let inputs = plan.inputs();
        let actual = self
            .read_reference(target_branch)
            .map_err(MergePublicationError::Branch)?;
        if actual != inputs.target() {
            return Err(MergePublicationError::Branch(BranchError::StaleReference {
                name: target_branch.clone(),
                expected: inputs.target(),
                actual,
            }));
        }
        self.validate_target(actual)
            .map_err(MergePublicationError::Branch)?;

        let authoritative = self
            .commits
            .plan_merge(inputs.target(), inputs.source())
            .map_err(MergePublicationError::Plan)?;
        if authoritative != *plan {
            return Err(MergePublicationError::InvalidPlan);
        }
        if inputs.target() == inputs.source() {
            if let Some(resolution) = resolutions.first() {
                return Err(MergePublicationError::UnexpectedResolution(
                    resolution.conflict().id(),
                ));
            }
            return Ok(MergePublicationOutcome::AlreadySameHead { commit_id: actual });
        }

        let manifest = resolved_manifest(&authoritative, resolutions)?;
        let manifest_id = match self.commits.publish_manifest(&manifest) {
            Ok(id) => id,
            Err(CommitError::Storage(StorageError::PublishedUnconfirmed { source })) => {
                return Err(MergePublicationError::ManifestPublishedUnconfirmed {
                    manifest_id: manifest.id().map_err(MergePublicationError::Manifest)?,
                    source,
                });
            }
            Err(CommitError::Storage(error)) => return Err(MergePublicationError::Manifest(error)),
            Err(error) => return Err(MergePublicationError::Commit(error)),
        };
        let merge_commit = Commit::new(
            manifest_id,
            vec![inputs.target(), inputs.source()],
            None,
            None,
            None,
        )
        .map_err(MergePublicationError::Commit)?;
        let commit_id = match self.commits.publish(&merge_commit) {
            Ok(id) => id,
            Err(CommitError::Storage(StorageError::PublishedUnconfirmed { source })) => {
                return Err(MergePublicationError::CommitPublishedUnconfirmed {
                    commit_id: merge_commit.id().map_err(MergePublicationError::Commit)?,
                    manifest_id,
                    source,
                });
            }
            Err(error) => return Err(MergePublicationError::Commit(error)),
        };
        #[cfg(test)]
        storage::pause_for_kill("after-merge-commit");
        self.advance_branch_locked(target_branch, inputs.target(), commit_id)
            .map_err(MergePublicationError::Branch)?;
        Ok(MergePublicationOutcome::Published {
            commit_id,
            manifest_id,
        })
    }

    fn advance_branch_locked(
        &self,
        name: &BranchName,
        expected_old: CommitId,
        new_commit: CommitId,
    ) -> Result<(), BranchError> {
        let actual = self.read_reference(name)?;
        self.validate_target(actual)?;
        if actual != expected_old {
            return Err(BranchError::StaleReference {
                name: name.clone(),
                expected: expected_old,
                actual,
            });
        }
        self.validate_target(new_commit)?;
        if new_commit == actual {
            return Ok(());
        }
        let record = encode_reference(name, new_commit);
        match storage::publish_new_file(&self.reference_path(name), |writer| {
            writer.write_all(&record)?;
            Ok(())
        }) {
            Ok(()) => Ok(()),
            Err(StorageError::PublishedUnconfirmed { source }) => {
                Err(BranchError::PublishedUnconfirmed {
                    name: name.clone(),
                    new_commit,
                    source,
                })
            }
            Err(error) => Err(BranchError::Publication(error)),
        }
    }

    fn acquire_writer_lock(&self) -> Result<WriterLock, BranchError> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&self.lock_path)
            .map_err(BranchError::LockAcquire)?;
        file.lock().map_err(BranchError::LockAcquire)?;
        Ok(WriterLock { _file: file })
    }

    fn validate_target(&self, commit_id: CommitId) -> Result<(), BranchError> {
        // A branch must not publish a pointer to a structurally valid commit
        // whose parent history, manifest, or canonical payload is unavailable.
        match self.commits.validate_history(&[commit_id]) {
            Ok(_) => Ok(()),
            Err(CommitError::MissingParent(missing)) if missing == commit_id => {
                Err(BranchError::MissingCommit(commit_id))
            }
            Err(error) => Err(BranchError::Commit(error)),
        }
    }

    fn reference_path(&self, name: &BranchName) -> PathBuf {
        self.references
            .join(format!("branch-{}.vfref", name.as_str()))
    }

    fn read_reference(&self, name: &BranchName) -> Result<CommitId, BranchError> {
        let path = self.reference_path(name);
        let file = File::open(&path).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                BranchError::NotFound(name.clone())
            } else {
                BranchError::ReferenceIo(error)
            }
        })?;
        if !file.metadata().map_err(BranchError::ReferenceIo)?.is_file() {
            return Err(BranchError::Format(BranchFormatError::Length));
        }
        let mut bytes = Vec::with_capacity(MAX_RECORD_LEN);
        file.take((MAX_RECORD_LEN + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(BranchError::ReferenceIo)?;
        decode_reference(&bytes, name).map_err(BranchError::Format)
    }
}

/// Owns the opened lock file for the transaction lifetime. Dropping the file
/// releases the kernel lock, including normal unwinding and process teardown.
struct WriterLock {
    _file: File,
}

fn encode_reference(name: &BranchName, commit_id: CommitId) -> Vec<u8> {
    let name_bytes = name.as_str().as_bytes();
    let mut body = Vec::with_capacity(39 + name_bytes.len());
    body.extend_from_slice(MAGIC);
    body.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    body.push(name_bytes.len() as u8);
    body.extend_from_slice(name_bytes);
    body.extend_from_slice(commit_id.as_bytes());
    let mut hasher = Sha256::new();
    hasher.update(CHECKSUM_DOMAIN);
    hasher.update(&body);
    body.extend_from_slice(&hasher.finalize());
    body
}

fn decode_reference(
    bytes: &[u8],
    expected_name: &BranchName,
) -> Result<CommitId, BranchFormatError> {
    if bytes.len() < MIN_RECORD_LEN {
        return Err(BranchFormatError::Length);
    }
    if bytes.len() > MAX_RECORD_LEN {
        return Err(BranchFormatError::Length);
    }
    if bytes.get(..4) != Some(MAGIC) {
        return Err(BranchFormatError::Magic);
    }
    let version = u16::from_le_bytes(
        bytes
            .get(4..6)
            .ok_or(BranchFormatError::Length)?
            .try_into()
            .map_err(|_| BranchFormatError::Length)?,
    );
    if version != FORMAT_VERSION {
        return Err(BranchFormatError::Version { found: version });
    }
    let name_len = usize::from(*bytes.get(6).ok_or(BranchFormatError::Length)?);
    if !(MIN_NAME_LEN..=MAX_NAME_LEN).contains(&name_len) {
        return Err(BranchFormatError::Length);
    }
    let expected_len = 7usize
        .checked_add(name_len)
        .and_then(|length| length.checked_add(COMMIT_ID_LEN + CHECKSUM_LEN))
        .ok_or(BranchFormatError::Length)?;
    if bytes.len() != expected_len {
        return Err(BranchFormatError::Length);
    }
    let name_end = 7 + name_len;
    let embedded_name =
        std::str::from_utf8(&bytes[7..name_end]).map_err(|_| BranchFormatError::Name)?;
    let embedded_name =
        BranchName::new(embedded_name.to_owned()).map_err(|_| BranchFormatError::Name)?;
    if &embedded_name != expected_name {
        return Err(BranchFormatError::Name);
    }
    let id_end = name_end + COMMIT_ID_LEN;
    let id: [u8; COMMIT_ID_LEN] = bytes[name_end..id_end]
        .try_into()
        .map_err(|_| BranchFormatError::Length)?;
    let body = &bytes[..id_end];
    let mut hasher = Sha256::new();
    hasher.update(CHECKSUM_DOMAIN);
    hasher.update(body);
    let checksum = hasher.finalize();
    if checksum.as_slice() != &bytes[id_end..] {
        return Err(BranchFormatError::Checksum);
    }
    Ok(CommitId::from_bytes(id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commit::Commit;
    use crate::manifest::{LogicalRecord, Manifest};
    use crate::{ContentId, Metric};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    fn scratch(label: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "vectorforge-branch-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        path
    }

    fn fixture(label: &str) -> (PathBuf, Vec<CommitId>) {
        let root = scratch(label);
        fs::create_dir_all(&root).expect("scratch");
        let mut versions = VersionStore::open(&root, 1).expect("versions");
        let content = ContentId::from_components(&[1.0]).expect("content id");
        versions
            .objects_mut()
            .put_batch(&[&[1.0]])
            .expect("put payload");
        let manifest = Manifest::try_from_records(
            1,
            Metric::Dot,
            vec![LogicalRecord {
                id: 1,
                content_id: content,
            }],
        )
        .expect("manifest");
        versions
            .publish_version("seed", &manifest)
            .expect("version");
        let commits = CommitStore::open(&versions).expect("commits");
        let manifest_id = manifest.id().expect("manifest id");
        let ids = ["base", "next", "other"]
            .into_iter()
            .map(|message| {
                let commit = Commit::new(
                    manifest_id,
                    Vec::new(),
                    None,
                    Some("branch test".to_owned()),
                    Some(message.to_owned()),
                )
                .expect("commit");
                commits.publish(&commit).expect("publish commit")
            })
            .collect();
        (root, ids)
    }

    fn wait_for_file(path: &std::path::Path, child: &mut std::process::Child) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while !path.is_file() {
            if let Some(status) = child.try_wait().expect("poll child") {
                panic!("child exited before ready marker: {status}");
            }
            assert!(
                Instant::now() < deadline,
                "child did not reach publication stage"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn branch_reference_encoding_matches_a_fixed_golden_record() {
        let name = BranchName::new("main").expect("name");
        let id = CommitId::from_bytes([0x11; 32]);
        let record = encode_reference(&name, id);
        let expected = "564642520100046d61696e111111111111111111111111111111111111111111111111111111111111111191c198a35a6f8959cc50748224355fbd0c628ddc45c3b3b90a64d036821e091f";
        let actual = record
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(actual, expected);
        assert_eq!(record.len(), 75);
        assert_eq!(decode_reference(&record, &name).expect("decode"), id);
    }

    #[test]
    fn branch_reference_decoder_checks_versions_name_checksum_and_size() {
        let name = BranchName::new("main").expect("name");
        let record = encode_reference(&name, CommitId::from_bytes([0x22; 32]));
        let other = BranchName::new("release").expect("other name");
        assert_eq!(
            decode_reference(&record, &other),
            Err(BranchFormatError::Name)
        );

        let mut version = record.clone();
        version[4] = 2;
        assert_eq!(
            decode_reference(&version, &name),
            Err(BranchFormatError::Version { found: 2 })
        );

        let mut checksum = record.clone();
        *checksum.last_mut().expect("checksum byte") ^= 1;
        assert_eq!(
            decode_reference(&checksum, &name),
            Err(BranchFormatError::Checksum)
        );
        assert_eq!(
            decode_reference(&[0; MAX_RECORD_LEN + 1], &name),
            Err(BranchFormatError::Length)
        );
    }

    #[test]
    fn publication_failure_states_and_ambiguous_retry_are_distinct() {
        let (root, ids) = fixture("publication-states");
        let versions = VersionStore::open(&root, 1).expect("reopen versions");
        let branches = BranchStore::open(&versions).expect("branches");
        let name = BranchName::new("main").expect("name");
        branches
            .create_branch(name.clone(), ids[0])
            .expect("create");

        storage::fail_before_replace();
        let failed = branches.advance_branch(&name, ids[0], ids[1]);
        storage::clear_publish_fault();
        assert!(matches!(failed, Err(BranchError::Publication(_))));
        assert_eq!(branches.get_branch(&name).expect("old head"), ids[0]);

        storage::fail_after_replace();
        let published = branches.advance_branch(&name, ids[0], ids[1]);
        storage::clear_publish_fault();
        assert!(matches!(
            published,
            Err(BranchError::PublishedUnconfirmed { new_commit, .. }) if new_commit == ids[1]
        ));
        assert_eq!(branches.get_branch(&name).expect("visible head"), ids[1]);
        assert!(matches!(
            branches.advance_branch(&name, ids[0], ids[2]),
            Err(BranchError::StaleReference { actual, .. }) if actual == ids[1]
        ));
    }

    #[test]
    fn lock_acquisition_errors_are_distinct_from_publication_errors() {
        let (root, ids) = fixture("lock-error");
        let versions = VersionStore::open(&root, 1).expect("reopen versions");
        let branches = BranchStore::open(&versions).expect("branches");
        fs::create_dir(root.join("refs").join(LOCK_FILE)).expect("plant lock path directory");
        assert!(matches!(
            branches.create_branch(BranchName::new("main").expect("name"), ids[0]),
            Err(BranchError::LockAcquire(_))
        ));
    }

    #[test]
    fn branch_publication_child_waits_at_stage() {
        let Some(root) = std::env::var_os("VECTORFORGE_BRANCH_TEST_ROOT").map(PathBuf::from) else {
            return;
        };
        let name = BranchName::new("main").expect("child name");
        let versions = VersionStore::open(&root, 1).expect("child versions");
        let branches = BranchStore::open(&versions).expect("child branches");
        let expected = parse_test_commit_id(
            &std::env::var("VECTORFORGE_BRANCH_TEST_EXPECTED").expect("expected"),
        );
        let next =
            parse_test_commit_id(&std::env::var("VECTORFORGE_BRANCH_TEST_NEXT").expect("next"));
        let _ = branches.advance_branch(&name, expected, next);
        panic!("storage crash stage did not pause publication");
    }

    #[test]
    fn killed_branch_publication_is_old_before_rename_and_new_after_rename() {
        for (stage, expected_index) in [("after-sync", 0), ("after-rename", 1)] {
            let (root, ids) = fixture(stage);
            let versions = VersionStore::open(&root, 1).expect("versions");
            let branches = BranchStore::open(&versions).expect("branches");
            let name = BranchName::new("main").expect("name");
            branches
                .create_branch(name.clone(), ids[0])
                .expect("create");
            drop(branches);
            drop(versions);

            let ready = root.join("publication.ready");
            let mut child = Command::new(std::env::current_exe().expect("unit test binary"))
                .arg("branch::tests::branch_publication_child_waits_at_stage")
                .arg("--exact")
                .arg("--nocapture")
                .env("VECTORFORGE_BRANCH_TEST_ROOT", &root)
                .env("VECTORFORGE_BRANCH_TEST_EXPECTED", ids[0].to_string())
                .env("VECTORFORGE_BRANCH_TEST_NEXT", ids[1].to_string())
                .env("VECTORFORGE_CRASH_STAGE", stage)
                .env("VECTORFORGE_CRASH_READY", &ready)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::inherit())
                .spawn()
                .expect("spawn publication child");
            wait_for_file(&ready, &mut child);
            child.kill().expect("kill child at publication boundary");
            let _ = child.wait().expect("reap publication child");

            let reopened = VersionStore::open(&root, 1).expect("reopen versions");
            let reopened_branches = BranchStore::open(&reopened).expect("reopen branches");
            assert_eq!(
                reopened_branches.get_branch(&name).expect("recovered head"),
                ids[expected_index]
            );
        }
    }

    fn parse_test_commit_id(value: &str) -> CommitId {
        let mut bytes = [0; 32];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16).expect("commit hex");
        }
        CommitId::from_bytes(bytes)
    }

    fn merge_fixture(label: &str) -> (PathBuf, VersionStore, BranchName, CommitId, CommitId) {
        let root = scratch(label);
        fs::create_dir_all(&root).expect("scratch");
        let mut versions = VersionStore::open(&root, 1).expect("versions");
        versions
            .objects_mut()
            .put_batch(&[&[1.0], &[2.0]])
            .expect("payloads");
        let a = ContentId::from_components(&[1.0]).expect("a");
        let b = ContentId::from_components(&[2.0]).expect("b");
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
                .expect("published commit")
        };
        let base = publish("base", Vec::new(), Vec::new());
        let target = publish(
            "target",
            vec![LogicalRecord {
                id: 1,
                content_id: a,
            }],
            vec![base],
        );
        let source = publish(
            "source",
            vec![LogicalRecord {
                id: 2,
                content_id: b,
            }],
            vec![base],
        );
        let name = BranchName::new("main").expect("branch name");
        BranchStore::open(&versions)
            .expect("branch store")
            .create_branch(name.clone(), target)
            .expect("target branch");
        (root, versions, name, target, source)
    }

    #[test]
    fn merge_publication_failures_leave_records_at_the_documented_boundary() {
        use crate::storage;

        // Before immutable file creation: no manifest or merge commit exists.
        let (root, versions, name, target, source) = merge_fixture("merge-before-create");
        let branches = BranchStore::open(&versions).expect("branches");
        let commits = CommitStore::open(&versions).expect("commits");
        let plan = commits.plan_merge(target, source).expect("plan");
        storage::fail_before_immutable_create();
        let result = branches.publish_merge(&name, &plan, &[]);
        storage::clear_publish_fault();
        assert!(matches!(result, Err(MergePublicationError::Manifest(_))));
        assert_eq!(
            fs::read_dir(root.join("manifests"))
                .expect("namespace")
                .count(),
            0
        );
        assert_eq!(branches.get_branch(&name).expect("old head"), target);

        // Failure after temporary-file sync but before the immutable link publishes no manifest.
        let (root, versions, name, target, source) = merge_fixture("merge-after-sync");
        let branches = BranchStore::open(&versions).expect("branches");
        let commits = CommitStore::open(&versions).expect("commits");
        let plan = commits.plan_merge(target, source).expect("plan");
        storage::fail_after_immutable_sync();
        let result = branches.publish_merge(&name, &plan, &[]);
        storage::clear_publish_fault();
        assert!(matches!(result, Err(MergePublicationError::Manifest(_))));
        assert_eq!(
            fs::read_dir(root.join("manifests"))
                .expect("namespace")
                .count(),
            0
        );
        assert_eq!(branches.get_branch(&name).expect("old head"), target);

        // After manifest hard-link publication: manifest exists, commit does not.
        let (_root, versions, name, target, source) = merge_fixture("merge-after-manifest");
        let branches = BranchStore::open(&versions).expect("branches");
        let commits = CommitStore::open(&versions).expect("commits");
        let plan = commits.plan_merge(target, source).expect("plan");
        storage::arm_after_immutable_link();
        let result = branches.publish_merge(&name, &plan, &[]);
        storage::clear_publish_fault();
        let Err(MergePublicationError::ManifestPublishedUnconfirmed { manifest_id, .. }) = result
        else {
            panic!("expected visible manifest with unconfirmed directory sync")
        };
        assert!(versions.get_manifest_by_id(manifest_id).is_ok());
        assert_eq!(branches.get_branch(&name).expect("old head"), target);

        // Failure before branch replacement leaves the new immutable commit unreachable.
        let (_root, versions, name, target, source) = merge_fixture("merge-before-ref");
        let branches = BranchStore::open(&versions).expect("branches");
        let commits = CommitStore::open(&versions).expect("commits");
        let plan = commits.plan_merge(target, source).expect("plan");
        storage::fail_before_replace();
        let result = branches.publish_merge(&name, &plan, &[]);
        storage::clear_publish_fault();
        assert!(matches!(
            result,
            Err(MergePublicationError::Branch(BranchError::Publication(_)))
        ));
        assert_eq!(branches.get_branch(&name).expect("old head"), target);
        assert_eq!(
            commits
                .reachable_history(target)
                .expect("old history")
                .len(),
            2
        );

        // After branch replacement, report durability uncertainty and leave the visible head.
        let (_root, versions, name, target, source) = merge_fixture("merge-after-ref");
        let branches = BranchStore::open(&versions).expect("branches");
        let commits = CommitStore::open(&versions).expect("commits");
        let plan = commits.plan_merge(target, source).expect("plan");
        storage::fail_after_replace();
        let result = branches.publish_merge(&name, &plan, &[]);
        storage::clear_publish_fault();
        assert!(matches!(
            result,
            Err(MergePublicationError::Branch(
                BranchError::PublishedUnconfirmed { .. }
            ))
        ));
        let visible = branches.get_branch(&name).expect("visible merge head");
        assert_ne!(visible, target);
        assert_eq!(
            commits.get(visible).expect("merge commit").parents(),
            &[target, source]
        );
    }
}
