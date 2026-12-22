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

//! Named immutable manifests.
//!
//! A version name is a file `versions/v-{name}.vfml` whose bytes are a
//! manifest. The manifest's SHA-256 trailer is the manifest content identity.
//! Two names may hold the same bytes. The name is not that digest, and the
//! digest is not a unique publication event.
//!
//! Listing names does not decode manifests and does not resolve objects.
//! [`VersionStore::get_manifest`] checks the manifest trailer.
//! [`VersionStore::publish_version`] resolves the manifest once, building one
//! collection and dropping it, before any manifest file is linked.
//! [`VersionStore::search_version`] does that resolve again for one query.
//! [`VersionStore::prepare_version`] returns the collection so later queries
//! do not read the segments again. The returned collection is a copy of the
//! verified rows at that moment. It does not watch the files afterwards.
//! Each call allocates its own matrix, even when two versions name the same
//! objects on disk. There is no cache.
//!
//! On Unix the object directory is synced after that check and before the
//! link. If that sync fails, no version file is published. On Windows the
//! standard library cannot sync a directory, so publication does not claim
//! that directory entries survived a power loss. One writer and a trusted
//! directory are assumed. A killed process is not a power cut.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::commit::ManifestId;
use crate::manifest::{MAX_ENCODED_LEN, Manifest};
use crate::storage::{self, FormatError, StorageError};
use crate::{Collection, Hit, ObjectStore};

const MAX_NAME_LEN: usize = 64;

/// An object store plus a directory of named manifest files.
pub struct VersionStore {
    root: PathBuf,
    versions: PathBuf,
    manifests: PathBuf,
    objects: ObjectStore,
}

impl VersionStore {
    /// Open `directory` at `dimension`, creating it and `versions/` if needed.
    pub fn open(directory: impl AsRef<Path>, dimension: usize) -> Result<Self, StorageError> {
        let root = directory.as_ref().to_path_buf();
        let objects = ObjectStore::open(&root, dimension)?;
        let versions = root.join("versions");
        let manifests = root.join("manifests");
        match fs::metadata(&versions) {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => {
                return Err(StorageError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "versions path is not a directory",
                )));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(&versions)?;
            }
            Err(error) => return Err(StorageError::Io(error)),
        }
        Ok(Self {
            root,
            versions,
            manifests,
            objects,
        })
    }

    pub fn objects(&self) -> &ObjectStore {
        &self.objects
    }

    pub fn objects_mut(&mut self) -> &mut ObjectStore {
        &mut self.objects
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    /// Find one immutable manifest by identity.
    ///
    /// The ID-addressed namespace is checked first with one bounded file read.
    /// If that exact path is absent, existing named V1 versions are scanned in
    /// O(V) file opens and manifest decodes. A present but invalid direct record
    /// is reported as corrupt and never concealed by a legacy named copy.
    pub fn get_manifest_by_id(&self, id: ManifestId) -> Result<Manifest, StorageError> {
        match read_id_manifest(&self.manifests, id) {
            Ok(manifest) => return Ok(manifest),
            Err(StorageError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        for name in self.list_versions()? {
            let manifest = self.get_manifest(&name)?;
            if manifest.id()? == id {
                return Ok(manifest);
            }
        }
        Err(StorageError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "manifest identity is not published",
        )))
    }

    pub(crate) fn get_id_addressed_manifest(
        &self,
        id: ManifestId,
    ) -> Result<Manifest, StorageError> {
        read_id_manifest(&self.manifests, id)
    }

    pub(crate) fn find_manifest_by_id(&self, id: ManifestId) -> Result<Manifest, StorageError> {
        self.get_manifest_by_id(id)
    }

    /// Publish or reuse an immutable manifest under its content identity.
    ///
    /// Existing V1 named manifests with identical bytes are reused. New
    /// metadata is stored at `manifests/m-{ManifestId}.vfml`; canonical vector
    /// payloads remain in the object store and are not copied. Payload closure
    /// is verified before publication. A corrupt or identity-mismatched record
    /// at the requested path is an error, not an overwrite opportunity.
    pub fn publish_manifest(&self, manifest: &Manifest) -> Result<ManifestId, StorageError> {
        manifest.resolve(&self.objects)?;
        self.publish_manifest_validated(manifest)
    }

    pub(crate) fn publish_manifest_validated(
        &self,
        manifest: &Manifest,
    ) -> Result<ManifestId, StorageError> {
        let id = manifest.id()?;
        let bytes = encode_manifest(manifest)?;

        match read_id_manifest(&self.manifests, id) {
            Ok(existing) => {
                if encode_manifest(&existing)? != bytes {
                    return Err(StorageError::Format(FormatError::Identity));
                }
                storage::sync_directory(&self.manifests)?;
                return Ok(id);
            }
            Err(StorageError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }

        match self.find_legacy_manifest_by_id(id) {
            Ok(existing) => {
                if encode_manifest(&existing)? != bytes {
                    return Err(StorageError::Format(FormatError::Identity));
                }
                return Ok(id);
            }
            Err(StorageError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }

        match fs::create_dir(&self.manifests) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                let metadata = fs::metadata(&self.manifests)?;
                if !metadata.is_dir() {
                    return Err(StorageError::Io(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "manifests path is not a directory",
                    )));
                }
            }
            Err(error) => return Err(StorageError::Io(error)),
        }
        // Another publisher may have created the directory but not yet synced
        // the store root. Every publisher confirms the parent entry before use.
        storage::sync_directory(&self.root)?;

        let destination = manifest_path(&self.manifests, id);
        match storage::publish_immutable_file(&destination, |writer| {
            writer.write_all(&bytes)?;
            Ok(())
        }) {
            Ok(()) => Ok(id),
            Err(StorageError::Io(error)) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                let existing = read_id_manifest(&self.manifests, id)?;
                if encode_manifest(&existing)? != bytes {
                    return Err(StorageError::Format(FormatError::Identity));
                }
                storage::sync_directory(&self.manifests)?;
                Ok(id)
            }
            Err(error) => Err(error),
        }
    }

    fn find_legacy_manifest_by_id(&self, id: ManifestId) -> Result<Manifest, StorageError> {
        for name in self.list_versions()? {
            let manifest = self.get_manifest(&name)?;
            if manifest.id()? == id {
                return Ok(manifest);
            }
        }
        Err(StorageError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "manifest identity is not published",
        )))
    }

    /// Publish `manifest` under `name`.
    ///
    /// The name must be new. Referenced objects are resolved first. On Unix
    /// the object directory is then synced; a failure leaves the name absent.
    /// The manifest file is linked into `versions/` and cannot replace an
    /// existing file. [`StorageError::PublishedUnconfirmed`] means the name
    /// is already visible.
    pub fn publish_version(&self, name: &str, manifest: &Manifest) -> Result<(), StorageError> {
        let destination = self.version_path(name)?;
        if destination.exists() {
            return Err(StorageError::Io(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "version name is already published",
            )));
        }
        manifest.resolve(&self.objects)?;
        storage::sync_directory(&self.root)?;
        storage::publish_immutable_file(&destination, |writer| manifest.encode(writer))
    }

    /// Decode one published manifest. This does not resolve its objects.
    /// A damaged file is an error, not a missing name.
    pub fn get_manifest(&self, name: &str) -> Result<Manifest, StorageError> {
        let path = self.version_path(name)?;
        if !path.is_file() {
            return Err(StorageError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "version is not published",
            )));
        }
        read_manifest_file(&path)
    }

    /// Published names in ascending order. Temporary files are ignored.
    /// Manifest bytes are not read.
    pub fn list_versions(&self) -> Result<Vec<String>, StorageError> {
        self.list_versions_bounded(usize::MAX)
    }

    pub(crate) fn list_versions_bounded(&self, limit: usize) -> Result<Vec<String>, StorageError> {
        let mut names = Vec::new();
        for entry in fs::read_dir(&self.versions)? {
            let entry = entry?;
            let file_name = entry.file_name();
            let Some(text) = file_name.to_str() else {
                continue;
            };
            if let Some(name) = parse_version_file(text) {
                if names.len() == limit {
                    return Err(StorageError::Format(FormatError::Limit));
                }
                names
                    .try_reserve(1)
                    .map_err(|_| StorageError::Rejected(crate::Error::Capacity))?;
                names.push(name);
            }
        }
        names.sort();
        Ok(names)
    }

    pub(crate) fn list_manifest_ids(&self, limit: usize) -> Result<Vec<ManifestId>, StorageError> {
        let entries = match fs::read_dir(&self.manifests) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(StorageError::Io(error)),
        };
        let mut ids = Vec::new();
        for entry in entries {
            let entry = entry?;
            let file_name = entry.file_name();
            let Some(text) = file_name.to_str() else {
                return Err(StorageError::Format(FormatError::Identity));
            };
            if let Some(id) = parse_manifest_file_name(text)? {
                if ids.len() == limit {
                    return Err(StorageError::Format(FormatError::Limit));
                }
                ids.try_reserve(1)
                    .map_err(|_| StorageError::Rejected(crate::Error::Capacity))?;
                ids.push(id);
            }
        }
        ids.sort_unstable();
        Ok(ids)
    }

    /// Whether a published file for `name` exists. This does not decode it.
    pub fn version_exists(&self, name: &str) -> Result<bool, StorageError> {
        Ok(self.version_path(name)?.is_file())
    }

    /// Resolve `name` into an owned collection.
    ///
    /// The collection is an independent in-memory copy of the verified
    /// membership at this call. [`Collection::insert`] can change that copy.
    /// It does not change the published manifest or the object files. Dropping
    /// the collection releases its matrix. A later publish does not change it,
    /// and it does not notice if a segment is damaged after this call returns.
    ///
    /// A bad name is [`FormatError::Name`]. A missing file is
    /// [`std::io::ErrorKind::NotFound`] with the message `version is not
    /// published`. A file that fails its trailer is a format error, and the
    /// name stays listed. A missing or damaged segment fails here and is not
    /// reported as an empty hit list.
    pub fn prepare_version(&self, name: &str) -> Result<Collection, StorageError> {
        self.get_manifest(name)?.resolve(&self.objects)
    }

    /// Search one published version and drop the resolved collection.
    ///
    /// The name is resolved with [`Self::prepare_version`]'s checks. Before
    /// any segment is read, an empty collection of that manifest's dimension
    /// and metric runs [`Collection::search`]. That reports `k = 0`, a query
    /// of the wrong length, a non-finite component, or a cosine query whose
    /// norm is zero, and it does not read objects. A missing version is
    /// reported before those query checks. `k` larger than the version
    /// returns every hit, as [`Collection::search`] does.
    ///
    /// Hits are logical ids. Two records that share one content id are both
    /// returned. Scoring is [`Collection::search`].
    pub fn search_version(
        &self,
        name: &str,
        query: &[f32],
        k: usize,
    ) -> Result<Vec<Hit>, StorageError> {
        let manifest = self.get_manifest(name)?;
        Collection::new(manifest.dimension(), manifest.metric())
            .map_err(StorageError::Rejected)?
            .search(query, k)
            .map_err(StorageError::Rejected)?;
        manifest
            .resolve(&self.objects)?
            .search(query, k)
            .map_err(StorageError::Rejected)
    }

    fn version_path(&self, name: &str) -> Result<PathBuf, StorageError> {
        Ok(self.versions.join(version_file_name(name)?))
    }
}

fn version_file_name(name: &str) -> Result<String, StorageError> {
    if !version_name_ok(name) {
        return Err(StorageError::Format(FormatError::Name));
    }
    Ok(format!("v-{name}.vfml"))
}

fn version_name_ok(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME_LEN
        && name.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-' || byte == b'_'
        })
        && !is_reserved_device(name)
}

fn is_reserved_device(name: &str) -> bool {
    matches!(name, "con" | "prn" | "aux" | "nul")
        || (name.len() == 4
            && (name.starts_with("com") || name.starts_with("lpt"))
            && name.as_bytes()[3].is_ascii_digit()
            && name.as_bytes()[3] != b'0')
}

fn parse_version_file(file_name: &str) -> Option<String> {
    let name = file_name.strip_prefix("v-")?.strip_suffix(".vfml")?;
    if version_name_ok(name) {
        Some(name.to_string())
    } else {
        None
    }
}

fn manifest_path(directory: &Path, id: ManifestId) -> PathBuf {
    directory.join(format!("m-{id}.vfml"))
}

fn parse_manifest_file_name(name: &str) -> Result<Option<ManifestId>, StorageError> {
    let Some(hex) = name
        .strip_prefix("m-")
        .and_then(|name| name.strip_suffix(".vfml"))
    else {
        return Ok(None);
    };
    if hex.len() != 64
        || !hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(StorageError::Format(FormatError::Identity));
    }
    let mut bytes = [0; 32];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[index * 2..index * 2 + 2], 16)
            .map_err(|_| StorageError::Format(FormatError::Identity))?;
    }
    Ok(Some(ManifestId::from_bytes(bytes)))
}

fn read_manifest_file(path: &Path) -> Result<Manifest, StorageError> {
    let file = File::open(path)?;
    let declared = file.metadata()?.len();
    if declared > MAX_ENCODED_LEN as u64 {
        return Err(StorageError::Format(FormatError::Limit));
    }
    let capacity =
        usize::try_from(declared).map_err(|_| StorageError::Format(FormatError::Integer))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(capacity)
        .map_err(|_| StorageError::Rejected(crate::Error::Capacity))?;
    file.take(MAX_ENCODED_LEN as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_ENCODED_LEN {
        return Err(StorageError::Format(FormatError::Limit));
    }
    Manifest::decode(&bytes)
}

fn encode_manifest(manifest: &Manifest) -> Result<Vec<u8>, StorageError> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(manifest.encoded_len())
        .map_err(|_| StorageError::Rejected(crate::Error::Capacity))?;
    manifest.encode(&mut bytes)?;
    Ok(bytes)
}

fn read_id_manifest(directory: &Path, id: ManifestId) -> Result<Manifest, StorageError> {
    let path = manifest_path(directory, id);
    let path_metadata = match fs::symlink_metadata(&path) {
        Ok(metadata) => metadata,
        Err(error) => return Err(StorageError::Io(error)),
    };
    if !path_metadata.file_type().is_file() {
        return Err(StorageError::Format(FormatError::Identity));
    }
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(StorageError::Format(FormatError::Identity));
    }
    if metadata.len() > MAX_ENCODED_LEN as u64 {
        return Err(StorageError::Format(FormatError::Limit));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(metadata.len() as usize)
        .map_err(|_| StorageError::Rejected(crate::Error::Capacity))?;
    let maximum_read = (MAX_ENCODED_LEN as u64)
        .checked_add(1)
        .ok_or(StorageError::Format(FormatError::Integer))?;
    file.take(maximum_read).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_ENCODED_LEN {
        return Err(StorageError::Format(FormatError::Limit));
    }
    let manifest = Manifest::decode(&bytes)?;
    if manifest.id()? != id {
        return Err(StorageError::Format(FormatError::Identity));
    }
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ContentId;
    use crate::manifest::LogicalRecord;
    use crate::{Error, Hit, Metric};
    use std::fs;
    use std::path::PathBuf;

    fn scratch(label: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::var_os("VECTORFORGE_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = root.join(format!(
            "vectorforge-version-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    fn content(vector: &[f32]) -> ContentId {
        ContentId::from_components(vector).expect("id")
    }

    fn one(id: u64, vector: &[f32]) -> LogicalRecord {
        LogicalRecord {
            id,
            content_id: content(vector),
        }
    }

    #[test]
    fn names_are_portable_and_a_second_publish_does_not_replace() {
        for bad in ["", "V1", "a/b", r"a\b", "..", "con", "com1", "lpt9"] {
            assert!(
                matches!(
                    version_file_name(bad),
                    Err(StorageError::Format(FormatError::Name))
                ),
                "{bad}"
            );
        }
        assert_eq!(version_file_name("v1").expect("v1"), "v-v1.vfml");
        let dir = scratch("basic");
        let mut store = VersionStore::open(&dir, 1).expect("open");
        assert!(store.list_versions().expect("list").is_empty());
        store.objects_mut().put_batch(&[&[1.0]]).expect("put");
        let manifest = Manifest::try_from_records(1, Metric::Dot, vec![one(1, &[1.0])]).expect("m");
        store.publish_version("v1", &manifest).expect("publish");
        let original = fs::read(dir.join("versions").join("v-v1.vfml")).expect("bytes");
        let again = store.publish_version("v1", &manifest).expect_err("dup");
        assert!(matches!(
            again,
            StorageError::Io(ref io) if io.kind() == std::io::ErrorKind::AlreadyExists
        ));
        assert_eq!(
            fs::read(dir.join("versions").join("v-v1.vfml")).expect("same"),
            original
        );
        store.publish_version("v1_copy", &manifest).expect("alias");
        let copy = store.get_manifest("v1_copy").expect("copy");
        assert_eq!(
            copy.records()[0].content_id,
            manifest.records()[0].content_id
        );
        assert_eq!(store.list_versions().expect("names"), vec!["v1", "v1_copy"]);
        assert!(store.version_exists("v1").expect("exists"));
        assert!(!store.version_exists("missing").expect("absent"));
        assert!(matches!(
            store.get_manifest("missing"),
            Err(StorageError::Io(ref io)) if io.kind() == std::io::ErrorKind::NotFound
        ));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_later_version_does_not_change_the_earlier_manifest_or_segment() {
        let dir = scratch("later");
        let mut store = VersionStore::open(&dir, 1).expect("open");
        store
            .objects_mut()
            .put_batch(&[&[1.0], &[2.0]])
            .expect("put");
        let first_segment = fs::read(dir.join("s00000001.vfsg")).expect("segment");
        let v1 = Manifest::try_from_records(1, Metric::Dot, vec![one(1, &[1.0])]).expect("v1");
        store.publish_version("v1", &v1).expect("pub1");
        let v1_bytes = fs::read(dir.join("versions").join("v-v1.vfml")).expect("v1 bytes");
        store.objects_mut().put_batch(&[&[3.0]]).expect("more");
        let v2 = Manifest::try_from_records(1, Metric::Dot, vec![one(1, &[1.0]), one(2, &[3.0])])
            .expect("v2");
        store.publish_version("v2", &v2).expect("pub2");
        assert_eq!(
            fs::read(dir.join("versions").join("v-v1.vfml")).expect("v1"),
            v1_bytes
        );
        assert_eq!(
            fs::read(dir.join("s00000001.vfsg")).expect("seg"),
            first_segment
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn publish_rejects_a_bad_reference_and_a_failed_directory_sync() {
        let dir = scratch("reject");
        let mut store = VersionStore::open(&dir, 1).expect("open");
        store.objects_mut().put_batch(&[&[0.0]]).expect("zero");
        let missing =
            Manifest::try_from_records(1, Metric::Dot, vec![one(1, &[9.0])]).expect("missing");
        assert!(store.publish_version("v1", &missing).is_err());
        assert!(!dir.join("versions").join("v-v1.vfml").exists());
        let cosine =
            Manifest::try_from_records(1, Metric::Cosine, vec![one(1, &[0.0])]).expect("cos");
        assert!(matches!(
            store.publish_version("v1", &cosine),
            Err(StorageError::Rejected(Error::ZeroNorm))
        ));
        assert!(!store.version_exists("v1").expect("still absent"));
        let ok = Manifest::try_from_records(1, Metric::Dot, vec![one(1, &[0.0])]).expect("ok");
        crate::storage::fail_next_directory_sync();
        assert!(store.publish_version("v1", &ok).is_err());
        assert!(!store.version_exists("v1").expect("sync"));
        store.publish_version("v1", &ok).expect("after");
        let path = dir.join("versions").join("v-v1.vfml");
        let mut damaged = fs::read(&path).expect("read");
        damaged[0] = b'X';
        fs::write(&path, damaged).expect("write");
        assert!(store.version_exists("v1").expect("listed file"));
        assert!(
            store
                .list_versions()
                .expect("list")
                .contains(&"v1".to_string())
        );
        assert!(matches!(
            store.get_manifest("v1"),
            Err(StorageError::Format(FormatError::Magic))
        ));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn three_named_versions_share_objects_and_survive_reopen() {
        let dir = scratch("three");
        let mut store = VersionStore::open(&dir, 2).expect("open");
        let rows = [
            (1u64, [5.0f32, 0.0]),
            (2, [4.0, 0.0]),
            (3, [3.0, 0.0]),
            (4, [2.0, 0.0]),
            (5, [1.0, 0.0]),
        ];
        let refs: Vec<&[f32]> = rows.iter().map(|(_, row)| row.as_slice()).collect();
        store.objects_mut().put_batch(&refs).expect("five");
        let segment = fs::read(dir.join("s00000001.vfsg")).expect("seg");
        assert_eq!(segment.len(), 252);
        let v1 = Manifest::try_from_records(
            2,
            Metric::Dot,
            rows.iter().map(|(id, row)| one(*id, row)).collect(),
        )
        .expect("v1");
        store.publish_version("v1", &v1).expect("pub v1");
        assert_eq!(
            fs::metadata(dir.join("versions").join("v-v1.vfml"))
                .expect("m1")
                .len(),
            260
        );
        store.objects_mut().put_batch(&[&[0.0, 1.0]]).expect("f");
        let mut v2_rows = vec![
            one(1, &[5.0, 0.0]),
            one(2, &[4.0, 0.0]),
            one(3, &[3.0, 0.0]),
            one(4, &[2.0, 0.0]),
        ];
        v2_rows.push(one(6, &[0.0, 1.0]));
        let v2 = Manifest::try_from_records(2, Metric::Dot, v2_rows).expect("v2");
        store.publish_version("v2", &v2).expect("pub v2");
        assert_eq!(
            fs::read(dir.join("s00000001.vfsg")).expect("unchanged"),
            segment
        );
        assert_eq!(
            fs::metadata(dir.join("s00000002.vfsg"))
                .expect("f file")
                .len(),
            92
        );
        store.objects_mut().put_batch(&[&[-1.0, 0.0]]).expect("g");
        let v3 = Manifest::try_from_records(
            2,
            Metric::Dot,
            vec![
                one(1, &[5.0, 0.0]),
                one(2, &[4.0, 0.0]),
                one(3, &[3.0, 0.0]),
                one(7, &[-1.0, 0.0]),
                one(6, &[0.0, 1.0]),
            ],
        )
        .expect("v3");
        store.publish_version("v3", &v3).expect("pub v3");
        assert_eq!(
            fs::read(dir.join("s00000001.vfsg")).expect("still"),
            segment
        );
        assert_eq!(
            fs::metadata(dir.join("s00000003.vfsg"))
                .expect("g file")
                .len(),
            92
        );
        assert_eq!(store.objects().object_count(), 7);
        drop(store);
        let store = VersionStore::open(&dir, 2).expect("reopen");
        assert_eq!(
            store.list_versions().expect("names"),
            vec!["v1", "v2", "v3"]
        );
        let resolved = store
            .get_manifest("v1")
            .expect("v1")
            .resolve(store.objects())
            .expect("r1");
        assert_eq!(
            resolved.rows().map(|(id, _)| id).collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 5]
        );
        assert_eq!(
            resolved.search(&[1.0, 0.0], 1).expect("search"),
            vec![Hit { id: 1, score: 5.0 }]
        );
        let resolved = store
            .get_manifest("v2")
            .expect("v2")
            .resolve(store.objects())
            .expect("r2");
        assert_eq!(
            resolved.search(&[0.0, 1.0], 1).expect("f"),
            vec![Hit { id: 6, score: 1.0 }]
        );
        let resolved = store
            .get_manifest("v3")
            .expect("v3")
            .resolve(store.objects())
            .expect("r3");
        let ids: Vec<u64> = resolved.rows().map(|(id, _)| id).collect();
        assert_eq!(ids, vec![1, 2, 3, 7, 6]);
        assert_eq!(resolved.rows().nth(3).expect("g").1, &[-1.0, 0.0]);
        let mut encoded = 0u64;
        for name in [
            "store.vfst",
            "s00000001.vfsg",
            "s00000002.vfsg",
            "s00000003.vfsg",
        ] {
            encoded += fs::metadata(dir.join(name)).expect(name).len();
        }
        for name in ["v-v1.vfml", "v-v2.vfml", "v-v3.vfml"] {
            encoded += fs::metadata(dir.join("versions").join(name))
                .expect(name)
                .len();
        }
        assert_eq!(encoded, 16 + 252 + 92 + 92 + 260 * 3);
        // Three VFCL files of these five-record versions are 100 bytes each.
        // The shared directory is larger: each 8-byte payload carries a 32-byte
        // content id, each segment adds 52 bytes, and each manifest stores 40
        // bytes per logical record.
        assert_eq!(vfcl_file_len(&rows), 100);
        assert_eq!(100 * 3, 300);
        assert!(encoded > 300);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn failure_after_the_link_keeps_the_version_visible() {
        let dir = scratch("unconfirmed");
        let mut store = VersionStore::open(&dir, 1).expect("open");
        store.objects_mut().put_batch(&[&[1.0]]).expect("put");
        let manifest = Manifest::try_from_records(1, Metric::Dot, vec![one(1, &[1.0])]).expect("m");
        crate::storage::arm_after_immutable_link();
        let error = store
            .publish_version("v1", &manifest)
            .expect_err("unconfirmed");
        assert!(matches!(error, StorageError::PublishedUnconfirmed { .. }));
        assert!(store.version_exists("v1").expect("visible"));
        assert_eq!(store.get_manifest("v1").expect("read").len(), 1);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn crash_child_publishes_v2() {
        let Ok(dir) = std::env::var("VECTORFORGE_CRASH_DIR") else {
            return;
        };
        let store = VersionStore::open(&dir, 1).expect("open");
        let manifest = Manifest::try_from_records(1, Metric::Dot, vec![one(2, &[1.0])]).expect("m");
        store.publish_version("v2", &manifest).expect("publish");
    }

    #[test]
    fn a_killed_publish_before_the_name_leaves_only_v1() {
        for stage in ["before-create", "after-sync"] {
            let dir = scratch("kill-before");
            prepare_v1(&dir);
            let status = kill_publish(&dir, stage);
            assert!(!status.success(), "{stage}");
            let store = VersionStore::open(&dir, 1).expect("reopen");
            assert_eq!(store.list_versions().expect("names"), vec!["v1"]);
            assert!(!store.version_exists("v2").expect("v2"));
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn a_killed_publish_after_the_link_keeps_v2() {
        let dir = scratch("kill-after");
        prepare_v1(&dir);
        let status = kill_publish(&dir, "after-link");
        assert!(!status.success());
        let store = VersionStore::open(&dir, 1).expect("reopen");
        assert_eq!(store.list_versions().expect("names"), vec!["v1", "v2"]);
        assert_eq!(store.get_manifest("v2").expect("v2").records()[0].id, 2);
        let _ = fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn a_killed_publish_after_directory_sync_keeps_v2() {
        let dir = scratch("kill-dir");
        prepare_v1(&dir);
        let status = kill_publish(&dir, "after-dir-sync");
        assert!(!status.success());
        let store = VersionStore::open(&dir, 1).expect("reopen");
        assert!(store.version_exists("v2").expect("v2"));
        let _ = fs::remove_dir_all(dir);
    }

    fn vfcl_file_len(rows: &[(u64, [f32; 2])]) -> usize {
        let mut collection = crate::Collection::new(2, Metric::Dot).expect("collection");
        for (id, row) in rows {
            collection.insert(*id, row).expect("insert");
        }
        let mut bytes = Vec::new();
        collection.encode(&mut bytes).expect("encode");
        bytes.len()
    }

    fn prepare_v1(dir: &std::path::Path) {
        let mut store = VersionStore::open(dir, 1).expect("open");
        store.objects_mut().put_batch(&[&[1.0]]).expect("put");
        let manifest = Manifest::try_from_records(1, Metric::Dot, vec![one(1, &[1.0])]).expect("m");
        store.publish_version("v1", &manifest).expect("v1");
    }

    fn kill_publish(dir: &std::path::Path, stage: &str) -> std::process::ExitStatus {
        let ready = dir.join("ready.signal");
        let child = std::process::Command::new(std::env::current_exe().expect("exe"))
            .arg("version::tests::crash_child_publishes_v2")
            .arg("--exact")
            .env("VECTORFORGE_CRASH_STAGE", stage)
            .env("VECTORFORGE_CRASH_DIR", dir)
            .env("VECTORFORGE_CRASH_READY", &ready)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .expect("spawn");
        let mut child = scopeguard(child);
        let started = std::time::Instant::now();
        loop {
            if ready.is_file() {
                break;
            }
            if let Some(status) = child.0.as_mut().expect("child").try_wait().expect("wait") {
                let _ = child.0.take().unwrap().wait();
                panic!("child exited before {stage}: {status}");
            }
            if started.elapsed() > std::time::Duration::from_secs(20) {
                if let Some(mut process) = child.0.take() {
                    let _ = process.kill();
                    let _ = process.wait();
                }
                panic!("child did not reach {stage}");
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let mut process = child.0.take().expect("child");
        process.kill().expect("kill");
        process.wait().expect("reap")
    }

    fn publish_dot(store: &mut VersionStore, name: &str, rows: &[(u64, [f32; 2])]) {
        let fresh: Vec<&[f32]> = rows.iter().map(|(_, row)| row.as_slice()).collect();
        store.objects_mut().put_batch(&fresh).expect(name);
        let manifest = Manifest::try_from_records(
            2,
            Metric::Dot,
            rows.iter().map(|(id, row)| one(*id, row)).collect(),
        )
        .expect(name);
        store.publish_version(name, &manifest).expect(name);
    }

    #[test]
    fn search_version_returns_only_that_editions_records_and_hand_scores() {
        let dir = scratch("search");
        let mut store = VersionStore::open(&dir, 2).expect("open");
        let a = [5.0, 0.0];
        let b = [4.0, 0.0];
        let c = [3.0, 0.0];
        let d = [2.0, 0.0];
        let e = [1.0, 0.0];
        let f = [0.0, 1.0];
        let g = [-1.0, 0.0];
        publish_dot(&mut store, "v1", &[(1, a), (2, b), (3, c), (4, d), (5, e)]);
        publish_dot(&mut store, "v2", &[(1, a), (2, b), (3, c), (4, d), (6, f)]);
        publish_dot(&mut store, "v3", &[(1, a), (2, b), (3, c), (7, g), (6, f)]);
        let along = [1.0, 0.0];
        assert_eq!(
            store.search_version("v1", &along, 5).expect("v1"),
            vec![
                Hit { id: 1, score: 5.0 },
                Hit { id: 2, score: 4.0 },
                Hit { id: 3, score: 3.0 },
                Hit { id: 4, score: 2.0 },
                Hit { id: 5, score: 1.0 },
            ]
        );
        let v2 = store.search_version("v2", &along, 5).expect("v2");
        assert_eq!(
            v2,
            vec![
                Hit { id: 1, score: 5.0 },
                Hit { id: 2, score: 4.0 },
                Hit { id: 3, score: 3.0 },
                Hit { id: 4, score: 2.0 },
                Hit { id: 6, score: 0.0 },
            ]
        );
        assert!(v2.iter().all(|hit| hit.id != 5));
        assert_eq!(
            store.search_version("v3", &along, 5).expect("v3"),
            vec![
                Hit { id: 1, score: 5.0 },
                Hit { id: 2, score: 4.0 },
                Hit { id: 3, score: 3.0 },
                Hit { id: 6, score: 0.0 },
                Hit { id: 7, score: -1.0 },
            ]
        );
        assert_eq!(
            store.search_version("v1", &[0.0, 1.0], 5).expect("e stays"),
            vec![
                Hit { id: 1, score: 0.0 },
                Hit { id: 2, score: 0.0 },
                Hit { id: 3, score: 0.0 },
                Hit { id: 4, score: 0.0 },
                Hit { id: 5, score: 0.0 },
            ]
        );
        assert_eq!(
            store.search_version("v2", &[0.0, 1.0], 1).expect("f"),
            vec![Hit { id: 6, score: 1.0 }]
        );
        assert_eq!(
            store.search_version("v3", &[0.0, 1.0], 1).expect("f again"),
            vec![Hit { id: 6, score: 1.0 }]
        );
        let empty = Manifest::try_from_records(2, Metric::Dot, Vec::new()).expect("empty");
        store.publish_version("empty", &empty).expect("pub empty");
        assert!(
            store
                .search_version("empty", &along, 1)
                .expect("empty hits")
                .is_empty()
        );
        store.objects_mut().put_batch(&[&[3.0, 4.0]]).expect("one");
        let one_row =
            Manifest::try_from_records(2, Metric::Dot, vec![one(8, &[3.0, 4.0])]).expect("one m");
        store.publish_version("one", &one_row).expect("pub one");
        assert_eq!(
            store
                .search_version("one", &[1.0, 1.0], 10)
                .expect("k past"),
            vec![Hit { id: 8, score: 7.0 }]
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn the_same_logical_id_uses_the_payload_named_by_that_version() {
        let dir = scratch("relabel");
        let mut store = VersionStore::open(&dir, 2).expect("open");
        publish_dot(&mut store, "v1", &[(1, [1.0, 0.0])]);
        publish_dot(&mut store, "v2", &[(1, [0.0, 1.0])]);
        assert_eq!(
            store.search_version("v1", &[1.0, 0.0], 1).expect("old"),
            vec![Hit { id: 1, score: 1.0 }]
        );
        assert_eq!(
            store.search_version("v2", &[1.0, 0.0], 1).expect("new"),
            vec![Hit { id: 1, score: 0.0 }]
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn shared_payloads_remain_separate_logical_hits() {
        let dir = scratch("shared-hit");
        let mut store = VersionStore::open(&dir, 2).expect("open");
        store.objects_mut().put_batch(&[&[1.0, 0.0]]).expect("put");
        let manifest = Manifest::try_from_records(
            2,
            Metric::Dot,
            vec![one(11, &[1.0, 0.0]), one(4, &[1.0, 0.0])],
        )
        .expect("m");
        store.publish_version("v1", &manifest).expect("pub");
        assert_eq!(store.objects().object_count(), 1);
        let _ = crate::store::take_segment_reads();
        assert_eq!(
            store.search_version("v1", &[1.0, 0.0], 2).expect("both"),
            vec![Hit { id: 4, score: 1.0 }, Hit { id: 11, score: 1.0 },]
        );
        assert_eq!(crate::store::take_segment_reads(), 1);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cosine_and_squared_distance_use_the_existing_scan() {
        let dir = scratch("metrics");
        let mut store = VersionStore::open(&dir, 2).expect("open");
        store
            .objects_mut()
            .put_batch(&[&[3.0, 4.0], &[0.0, 0.0]])
            .expect("put");
        let cosine =
            Manifest::try_from_records(2, Metric::Cosine, vec![one(1, &[3.0, 4.0])]).expect("cos");
        store.publish_version("cos", &cosine).expect("pub cos");
        assert_eq!(
            store.search_version("cos", &[6.0, 8.0], 1).expect("unit"),
            vec![Hit { id: 1, score: 1.0 }]
        );
        let distance = Manifest::try_from_records(
            2,
            Metric::SquaredEuclidean,
            vec![one(2, &[0.0, 0.0]), one(3, &[3.0, 4.0])],
        )
        .expect("l2");
        store.publish_version("l2", &distance).expect("pub l2");
        assert_eq!(
            store.search_version("l2", &[0.0, 0.0], 2).expect("nearer"),
            vec![Hit { id: 2, score: 0.0 }, Hit { id: 3, score: 25.0 },]
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn preparing_a_version_reads_each_segment_once_and_later_searches_do_not() {
        let dir = scratch("prepare");
        let mut store = VersionStore::open(&dir, 2).expect("open");
        publish_dot(
            &mut store,
            "v1",
            &[(1, [5.0, 0.0]), (2, [4.0, 0.0]), (5, [1.0, 0.0])],
        );
        store.objects_mut().put_batch(&[&[0.0, 1.0]]).expect("f");
        let v2 = Manifest::try_from_records(
            2,
            Metric::Dot,
            vec![one(1, &[5.0, 0.0]), one(6, &[0.0, 1.0])],
        )
        .expect("v2");
        store.publish_version("v2", &v2).expect("pub v2");
        let _ = crate::store::take_segment_reads();
        let prepared = store.prepare_version("v1").expect("prepare v1");
        assert_eq!(crate::store::take_segment_reads(), 1);
        let query = [1.0, 0.0];
        let first = prepared.search(&query, 3).expect("first");
        let second = prepared.search(&query, 3).expect("second");
        assert_eq!(first, second);
        assert_eq!(crate::store::take_segment_reads(), 0);
        assert_eq!(store.search_version("v1", &query, 3).expect("shot"), first);
        let _ = crate::store::take_segment_reads();
        let other = store.prepare_version("v2").expect("prepare v2");
        assert_eq!(crate::store::take_segment_reads(), 2);
        assert_eq!(
            other.search(&[0.0, 1.0], 1).expect("only f"),
            vec![Hit { id: 6, score: 1.0 }]
        );
        assert!(other.rows().all(|(id, _)| id != 5));
        let mut prepared = prepared;
        let kept = prepared.search(&query, 3).expect("still v1");
        store.objects_mut().put_batch(&[&[-1.0, 0.0]]).expect("g");
        let v3 =
            Manifest::try_from_records(2, Metric::Dot, vec![one(7, &[-1.0, 0.0])]).expect("v3");
        store.publish_version("v3", &v3).expect("pub v3");
        let _ = crate::store::take_segment_reads();
        assert_eq!(prepared.search(&query, 3).expect("unchanged"), kept);
        assert_eq!(crate::store::take_segment_reads(), 0);
        prepared.insert(99, &[0.0, 1.0]).expect("local insert");
        assert!(prepared.rows().any(|(id, _)| id == 99));
        assert_eq!(
            store.search_version("v1", &query, 3).expect("published"),
            kept
        );
        drop(store);
        let reopened = VersionStore::open(&dir, 2).expect("reopen");
        assert_eq!(
            reopened.search_version("v1", &query, 1).expect("again"),
            vec![Hit { id: 1, score: 5.0 }]
        );
        assert_eq!(
            reopened.search_version("v2", &[0.0, 1.0], 1).expect("f"),
            vec![Hit { id: 6, score: 1.0 }]
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn search_errors_keep_a_missing_name_damage_and_a_bad_query_apart() {
        let dir = scratch("search-err");
        let mut store = VersionStore::open(&dir, 2).expect("open");
        publish_dot(&mut store, "v1", &[(1, [1.0, 0.0]), (2, [0.0, 1.0])]);
        let missing = store
            .search_version("absent", &[1.0, 0.0], 1)
            .expect_err("missing");
        assert!(matches!(
            missing,
            StorageError::Io(ref io) if io.kind() == std::io::ErrorKind::NotFound
        ));
        assert!(missing.to_string().contains("version is not published"));
        assert!(matches!(
            store.search_version("V1", &[1.0, 0.0], 1),
            Err(StorageError::Format(FormatError::Name))
        ));
        let manifest_path = dir.join("versions").join("v-v1.vfml");
        let mut manifest_bytes = fs::read(&manifest_path).expect("manifest");
        let last = manifest_bytes.len() - 1;
        manifest_bytes[last] ^= 0xff;
        fs::write(&manifest_path, &manifest_bytes).expect("damage manifest");
        assert_eq!(store.list_versions().expect("still listed"), vec!["v1"]);
        assert!(store.search_version("v1", &[1.0, 0.0], 1).is_err());
        fs::write(&manifest_path, {
            let mut restored = manifest_bytes;
            restored[last] ^= 0xff;
            restored
        })
        .expect("restore");
        let segment = dir.join("s00000001.vfsg");
        let mut segment_bytes = fs::read(&segment).expect("segment");
        segment_bytes[40] ^= 0xff;
        fs::write(&segment, &segment_bytes).expect("damage segment");
        let damaged = store
            .search_version("v1", &[1.0, 0.0], 1)
            .expect_err("damaged");
        assert!(
            !matches!(damaged, StorageError::Io(ref io) if io.to_string().contains("version is not published"))
        );
        assert!(store.version_exists("v1").expect("exists"));
        fs::remove_file(&segment).expect("remove segment");
        let gone = store
            .search_version("v1", &[1.0, 0.0], 1)
            .expect_err("missing object");
        assert!(matches!(gone, StorageError::Io(_)));
        assert!(store.version_exists("v1").expect("name remains"));
        assert!(matches!(
            store.search_version("v1", &[1.0, 0.0, 0.0], 1),
            Err(StorageError::Rejected(Error::DimensionMismatch { .. }))
        ));
        assert!(matches!(
            store.search_version("v1", &[f32::NAN, 0.0], 1),
            Err(StorageError::Rejected(Error::NonFinite))
        ));
        assert!(matches!(
            store.search_version("v1", &[f32::INFINITY, 0.0], 1),
            Err(StorageError::Rejected(Error::NonFinite))
        ));
        assert!(matches!(
            store.search_version("v1", &[1.0, 0.0], 0),
            Err(StorageError::Rejected(Error::EmptyK))
        ));
        let cosine =
            Manifest::try_from_records(2, Metric::Cosine, vec![one(1, &[1.0, 0.0])]).expect("cos");
        let cos_path = dir.join("versions").join("v-cos.vfml");
        {
            let mut bytes = Vec::new();
            cosine.encode(&mut bytes).expect("encode");
            fs::write(&cos_path, bytes).expect("plant");
        }
        assert!(matches!(
            store.search_version("cos", &[0.0, 0.0], 1),
            Err(StorageError::Rejected(Error::ZeroNorm))
        ));
        let _ = fs::remove_dir_all(dir);
    }

    struct Live(Option<std::process::Child>);

    impl Drop for Live {
        fn drop(&mut self) {
            if let Some(mut child) = self.0.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    fn scopeguard(child: std::process::Child) -> Live {
        Live(Some(child))
    }
}
