//! Experimental collection bytes, version 1, and one-file save and load.
//!
//! The layout is specified in `docs/specs/collection-binary-v1.md`.
//! Saving a file is specified in `docs/specs/collection-file.md`.
//! There is no checksum. A successful save is not a power-loss proof.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::{Collection, Error, Metric};

/// Largest dimension this decoder will accept.
pub const MAX_DIMENSION: u32 = 65_536;

/// Largest declared row payload, in bytes, excluding the 20-byte header.
///
/// This is a decoder and encoder policy. The byte layout does not store the
/// cap, and a later caller may be given a different cap. It is not a claim
/// that a larger file is an invalid version 1 stream.
/// The check runs before any row is allocated. The payload length is not the
/// process's memory: the id map, buffers, and allocator overhead are extra.
pub const MAX_PAYLOAD_BYTES: u64 = 256 * 1024 * 1024;

const MAGIC: &[u8; 4] = b"VFCL";
const VERSION: u16 = 1;
const HEADER_LEN: usize = 20;

/// Why bytes were not a collection.
///
/// [`Error`] stays the math and insert error. I/O and malformed bytes do not
/// join that enum, because [`std::io::Error`] is not [`Copy`].
#[derive(Debug)]
pub enum StorageError {
    /// The reader or writer failed for a reason other than a short input.
    Io(io::Error),
    /// The bytes are not version 1 of this layout, or they declare too much data.
    Format(FormatError),
    /// A row broke a collection rule. The collection was not returned.
    Rejected(Error),
    /// The destination name already refers to the new collection.
    /// Directory synchronization then failed, so that name's durability is unconfirmed.
    PublishedUnconfirmed {
        /// The directory synchronization error.
        source: io::Error,
    },
    /// `cause` happened before the destination was replaced.
    /// Deleting this operation's temporary file also failed.
    Cleanup {
        /// The error from the save step that failed.
        cause: Box<StorageError>,
        /// The error from deleting the temporary file.
        cleanup: io::Error,
    },
}

/// A structural problem in version 1 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatError {
    /// The first four bytes were not the magic this decoder expects.
    Magic,
    /// `found` is not version 1.
    Version { found: u16 },
    /// The reserved header byte was not zero.
    Reserved,
    /// `found` is not a known metric tag.
    Metric { found: u8 },
    /// The dimension field was zero.
    Dimension,
    /// The input ended before the declared bytes were read.
    Truncated,
    /// Bytes remained after the declared rows.
    Trailing,
    /// The declared payload exceeds [`MAX_DIMENSION`] or [`MAX_PAYLOAD_BYTES`].
    Limit,
    /// A length product does not fit in `u64`.
    Overflow,
    /// A length does not fit in `usize`.
    Integer,
    /// Two different payloads produced one content identifier.
    /// The earlier payload was left unchanged.
    Collision,
    /// A stored content identifier does not match the payload beside it.
    Integrity,
    /// An ID-addressed manifest does not match the identity in its filename.
    Identity,
    /// A logical record named an object ordinal that is not in the table.
    Reference,
    /// Published segment numbers are not exactly `1..=n`.
    Sequence,
    /// An object was stored and no logical record names it.
    Unreferenced,
    /// A version name is empty, too long, or not a portable file name.
    Name,
}

impl From<io::Error> for StorageError {
    fn from(error: io::Error) -> Self {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            StorageError::Format(FormatError::Truncated)
        } else {
            StorageError::Io(error)
        }
    }
}

impl std::fmt::Display for StorageError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StorageError::Io(error) => write!(formatter, "storage io: {error}"),
            StorageError::Format(error) => write!(formatter, "storage format: {error:?}"),
            StorageError::Rejected(error) => write!(formatter, "storage rejected: {error:?}"),
            StorageError::PublishedUnconfirmed { source } => {
                write!(
                    formatter,
                    "collection name was replaced but directory sync failed: {source}"
                )
            }
            StorageError::Cleanup { cause, cleanup } => {
                write!(
                    formatter,
                    "{cause}; removing the temporary file also failed: {cleanup}"
                )
            }
        }
    }
}

impl std::error::Error for StorageError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            StorageError::Io(error) | StorageError::PublishedUnconfirmed { source: error } => {
                Some(error)
            }
            StorageError::Cleanup { cause, .. } => Some(cause),
            StorageError::Format(_) | StorageError::Rejected(_) => None,
        }
    }
}

impl StorageError {
    fn names_the_new_file(&self) -> bool {
        matches!(self, StorageError::PublishedUnconfirmed { .. })
    }
}

impl Collection {
    /// Write this collection as version 1 bytes.
    ///
    /// The collection is not changed. Components stay `f32`. The id map is not
    /// written. Time is O(n × d). Extra memory is one component at a time.
    /// Encoded size is 20 + n × (8 + 4 × d) bytes.
    ///
    /// A dimension above [`MAX_DIMENSION`], or a payload above
    /// [`MAX_PAYLOAD_BYTES`], is rejected before the first byte is written.
    /// Those are the same caps [`Collection::decode`] uses.
    pub fn encode<W: Write>(&self, writer: &mut W) -> Result<(), StorageError> {
        let dimension = u32::try_from(self.dimension)
            .map_err(|_| StorageError::Format(FormatError::Overflow))?;
        let count = u64::try_from(self.ids.len())
            .map_err(|_| StorageError::Format(FormatError::Overflow))?;
        layout_payload(dimension, count)?;
        writer.write_all(MAGIC)?;
        writer.write_all(&VERSION.to_le_bytes())?;
        writer.write_all(&[metric_tag(self.metric), 0])?;
        writer.write_all(&dimension.to_le_bytes())?;
        writer.write_all(&count.to_le_bytes())?;
        #[cfg(test)]
        pause_after_header(writer)?;
        for (row, id) in self.ids.iter().enumerate() {
            writer.write_all(&id.to_le_bytes())?;
            let start = row * self.dimension;
            for component in &self.components[start..start + self.dimension] {
                writer.write_all(&component.to_le_bytes())?;
            }
        }
        Ok(())
    }

    /// Read version 1 bytes into a new collection.
    ///
    /// Each row is inserted with [`Collection::insert`], so duplicate ids,
    /// non-finite components, and cosine zero-norms use those errors.
    /// A failure drops the local collection. Nothing partial is returned.
    ///
    /// The declared payload is rejected before the first row when it exceeds
    /// [`MAX_PAYLOAD_BYTES`] or the dimension exceeds [`MAX_DIMENSION`].
    /// A `Read` does not reveal its length, so that header check is the bound.
    /// [`Vec::try_reserve`] is not the defence against a huge declared count.
    /// An allocator abort is still not [`Error::Capacity`].
    pub fn decode<R: Read>(reader: &mut R) -> Result<Self, StorageError> {
        let mut header = [0u8; HEADER_LEN];
        reader.read_exact(&mut header)?;
        if &header[0..4] != MAGIC {
            return Err(StorageError::Format(FormatError::Magic));
        }
        let version = u16::from_le_bytes([header[4], header[5]]);
        if version != VERSION {
            return Err(StorageError::Format(FormatError::Version {
                found: version,
            }));
        }
        if header[7] != 0 {
            return Err(StorageError::Format(FormatError::Reserved));
        }
        let metric = metric_from_tag(header[6])?;
        let dimension = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        let mut count_bytes = [0u8; 8];
        count_bytes.copy_from_slice(&header[12..20]);
        let count = u64::from_le_bytes(count_bytes);
        layout_payload(dimension, count)?;
        let dimension_usize =
            usize::try_from(dimension).map_err(|_| StorageError::Format(FormatError::Integer))?;
        let count_usize =
            usize::try_from(count).map_err(|_| StorageError::Format(FormatError::Integer))?;
        let mut collection =
            Collection::new(dimension_usize, metric).map_err(StorageError::Rejected)?;
        let mut row = vec![0.0f32; dimension_usize];
        for _ in 0..count_usize {
            let mut id_bytes = [0u8; 8];
            reader.read_exact(&mut id_bytes)?;
            let id = u64::from_le_bytes(id_bytes);
            for slot in &mut row {
                let mut component = [0u8; 4];
                reader.read_exact(&mut component)?;
                *slot = f32::from_le_bytes(component);
            }
            collection
                .insert(id, &row)
                .map_err(StorageError::Rejected)?;
        }
        let mut extra = [0u8; 1];
        match reader.read(&mut extra)? {
            0 => Ok(collection),
            _ => Err(StorageError::Format(FormatError::Trailing)),
        }
    }

    /// Write this collection to `path`.
    ///
    /// [`Collection::insert`] does not call this. Nothing is saved until the
    /// caller asks. The file bytes are the same sequence as [`Collection::encode`].
    /// This does not keep older copies of the collection.
    ///
    /// The destination file is not opened for writing. A new temporary file is
    /// created in the same directory, encoded, flushed, and `sync_all`'d. Its
    /// handle is closed, then [`std::fs::rename`] publishes it. On Unix the
    /// parent directory is then `sync_all`'d. Safe standard-library code on
    /// Windows cannot open a directory that way, so success there means the
    /// file sync and the rename returned. It does not mean the directory entry
    /// was synced, and `sync_all` is not a power-loss proof.
    ///
    /// The parent directory must already exist. One writer is assumed. A
    /// failure before rename removes only this operation's temporary file and
    /// leaves an existing destination in place. If rename has succeeded and the
    /// directory sync then fails, the error is
    /// [`StorageError::PublishedUnconfirmed`]: the new name may already be
    /// visible. A killed process can leave the temporary file behind.
    ///
    /// Time is O(n × d). Extra memory is the write buffer, not a second copy
    /// of the matrix. While the new file is unpublished, disk use is the old
    /// file plus the new file.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::fs;
    /// use vectorforge::{Collection, Metric};
    ///
    /// let dir = std::env::temp_dir().join(format!("vectorforge-doc-{}", std::process::id()));
    /// fs::create_dir_all(&dir).expect("doc dir");
    /// let path = dir.join("collection.vf");
    /// let mut collection = Collection::new(2, Metric::Dot).expect("collection");
    /// collection.insert(102, &[3.0, 4.0]).expect("102");
    /// collection.insert(103, &[5.0, 6.0]).expect("103");
    /// collection.save(&path).expect("save");
    /// drop(collection);
    /// let loaded = Collection::load(&path).expect("load");
    /// let hits = loaded.search(&[1.0, 1.0], 1).expect("search");
    /// assert_eq!(hits[0].id, 103);
    /// assert_eq!(hits[0].score, 11.0);
    /// let _ = fs::remove_dir_all(dir);
    /// ```
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), StorageError> {
        let destination = path.as_ref();
        prepare_encode(self)?;
        publish_new_file(destination, |writer| self.encode(writer))
    }

    /// Read a collection file written by [`Collection::save`].
    ///
    /// The file is not loaded into a second byte array. A short length is only
    /// an early hint: the decoder still checks the header, the rows, and any
    /// trailing byte. A failed load returns no collection and does not change
    /// the file.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, StorageError> {
        let mut reader = open_collection_reader(path.as_ref(), HEADER_LEN as u64)?;
        Self::decode(&mut reader)
    }
}

/// Payload bytes for `count` rows, or the same format error decode would return.
///
/// A payload that passes this check is at most 256 MiB. With a minimum row of
/// 12 bytes, the row count then fits in `u32`, so a 32-bit and a 64-bit
/// process agree on `usize` for every accepted file. This function does not
/// allocate.
fn layout_payload(dimension: u32, count: u64) -> Result<u64, StorageError> {
    if dimension == 0 {
        return Err(StorageError::Format(FormatError::Dimension));
    }
    if dimension > MAX_DIMENSION {
        return Err(StorageError::Format(FormatError::Limit));
    }
    let row_bytes = 8u64
        .checked_add(
            u64::from(dimension)
                .checked_mul(4)
                .ok_or(StorageError::Format(FormatError::Overflow))?,
        )
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    let payload = count
        .checked_mul(row_bytes)
        .ok_or(StorageError::Format(FormatError::Overflow))?;
    if payload > MAX_PAYLOAD_BYTES {
        return Err(StorageError::Format(FormatError::Limit));
    }
    Ok(payload)
}

fn prepare_encode(collection: &Collection) -> Result<(), StorageError> {
    let dimension = u32::try_from(collection.dimension)
        .map_err(|_| StorageError::Format(FormatError::Overflow))?;
    let count = u64::try_from(collection.ids.len())
        .map_err(|_| StorageError::Format(FormatError::Overflow))?;
    layout_payload(dimension, count)?;
    Ok(())
}

fn parent_directory(destination: &Path) -> Result<&Path, StorageError> {
    // `Path::parent` of a plain file name is `Some("")`, not `None`.
    // That empty parent is the process current directory.
    let parent = match destination.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        Some(_) => Path::new("."),
        None => {
            return Err(StorageError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "destination has no parent directory",
            )));
        }
    };
    match fs::metadata(parent) {
        Ok(metadata) if metadata.is_dir() => Ok(parent),
        Ok(_) => Err(StorageError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            "parent is not a directory",
        ))),
        Err(error) => Err(StorageError::Io(error)),
    }
}

fn reject_directory_destination(destination: &Path) -> Result<(), StorageError> {
    match fs::metadata(destination) {
        Ok(metadata) if metadata.is_dir() => Err(StorageError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            "destination is a directory",
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(StorageError::Io(error)),
    }
}

/// `create_new` attempts. The suffix is `.vf-tmp-{pid}-{attempt}`.
const TEMP_ATTEMPTS: u32 = 128;

fn temporary_path(destination: &Path, attempt: u32) -> Option<PathBuf> {
    let file_name = destination.file_name()?;
    if file_name.is_empty() {
        return None;
    }
    let mut name = file_name.to_os_string();
    name.push(format!(".vf-tmp-{}-{attempt}", std::process::id()));
    Some(destination.with_file_name(name))
}

fn exclusive_temporary(destination: &Path) -> Result<(File, PathBuf), StorageError> {
    for attempt in 0..TEMP_ATTEMPTS {
        let path = temporary_path(destination, attempt).ok_or_else(|| {
            StorageError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "destination has no file name",
            ))
        })?;
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((file, path)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(StorageError::Io(error)),
        }
    }
    Err(StorageError::Io(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "temporary file names were exhausted",
    )))
}

pub(crate) fn open_collection_reader(
    path: &Path,
    minimum_len: u64,
) -> Result<BufReader<File>, StorageError> {
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(StorageError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            "collection path is not a regular file",
        )));
    }
    if metadata.len() < minimum_len {
        return Err(StorageError::Format(FormatError::Truncated));
    }
    Ok(BufReader::new(file))
}

pub(crate) fn publish_new_file(
    destination: &Path,
    encode: impl FnOnce(&mut BufWriter<File>) -> Result<(), StorageError>,
) -> Result<(), StorageError> {
    let parent = parent_directory(destination)?;
    reject_directory_destination(destination)?;
    #[cfg(test)]
    pause_for_kill("before-create");
    let (file, temporary) = exclusive_temporary(destination)?;
    match write_and_publish(file, &temporary, destination, parent, encode) {
        Ok(()) => Ok(()),
        Err(error) if error.names_the_new_file() => Err(error),
        Err(error) => Err(discard_temporary(&temporary, error)),
    }
}

fn write_and_publish(
    file: File,
    temporary: &Path,
    destination: &Path,
    parent: &Path,
    encode: impl FnOnce(&mut BufWriter<File>) -> Result<(), StorageError>,
) -> Result<(), StorageError> {
    let mut writer = BufWriter::new(file);
    encode(&mut writer)?;
    writer.flush()?;
    #[cfg(test)]
    pause_for_kill("after-flush");
    let file = writer
        .into_inner()
        .map_err(|error| StorageError::Io(error.into_error()))?;
    file.sync_all()?;
    drop(file);
    #[cfg(test)]
    pause_for_kill("after-sync");
    #[cfg(test)]
    if fault::take(fault::BEFORE_RENAME) {
        return Err(StorageError::Io(io::Error::other(
            "injected failure before rename",
        )));
    }
    fs::rename(temporary, destination)?;
    #[cfg(test)]
    pause_for_kill("after-rename");
    #[cfg(test)]
    if fault::take(fault::AFTER_RENAME) {
        return Err(StorageError::PublishedUnconfirmed {
            source: io::Error::other("injected directory sync failure"),
        });
    }
    sync_parent(parent)
}

/// Publish `destination` by hard-linking a finished temporary file.
///
/// `hard_link` fails if the name already exists, so this does not replace a
/// published segment. There is no rename fallback. The temporary file and the
/// final name are in the same directory. After the link succeeds, the
/// temporary name is removed. On Unix the parent directory is then synced.
/// A directory-sync failure returns [`StorageError::PublishedUnconfirmed`]:
/// the new name is already visible. This is one writer in a trusted directory.
/// It is not a power-loss proof and not a multi-writer protocol.
pub(crate) fn publish_immutable_file(
    destination: &Path,
    encode: impl FnOnce(&mut BufWriter<File>) -> Result<(), StorageError>,
) -> Result<(), StorageError> {
    let parent = parent_directory(destination)?;
    reject_directory_destination(destination)?;
    if destination.exists() {
        return Err(StorageError::Io(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "immutable file already exists",
        )));
    }
    #[cfg(test)]
    pause_for_kill("before-create");
    #[cfg(test)]
    if fault::take(fault::BEFORE_CREATE) {
        return Err(StorageError::Io(io::Error::other(
            "injected failure before temporary-file creation",
        )));
    }
    let (file, temporary) = exclusive_temporary(destination)?;
    match write_immutable(file, &temporary, destination, parent, encode) {
        Ok(()) => Ok(()),
        Err(error) if error.names_the_new_file() => Err(error),
        Err(error) => Err(discard_temporary(&temporary, error)),
    }
}

fn write_immutable(
    file: File,
    temporary: &Path,
    destination: &Path,
    parent: &Path,
    encode: impl FnOnce(&mut BufWriter<File>) -> Result<(), StorageError>,
) -> Result<(), StorageError> {
    let mut writer = BufWriter::new(file);
    encode(&mut writer)?;
    writer.flush()?;
    let file = writer
        .into_inner()
        .map_err(|error| StorageError::Io(error.into_error()))?;
    file.sync_all()?;
    drop(file);
    #[cfg(test)]
    pause_for_kill("after-sync");
    #[cfg(test)]
    if fault::take(fault::AFTER_SYNC) {
        return Err(StorageError::Io(io::Error::other(
            "injected failure after temporary-file sync",
        )));
    }
    fs::hard_link(temporary, destination)?;
    #[cfg(test)]
    pause_for_kill("after-link");
    #[cfg(test)]
    if fault::take(fault::AFTER_LINK) {
        return Err(StorageError::PublishedUnconfirmed {
            source: io::Error::other("injected failure after the segment link"),
        });
    }
    if let Err(error) = fs::remove_file(temporary)
        && error.kind() != io::ErrorKind::NotFound
    {
        return Err(StorageError::PublishedUnconfirmed { source: error });
    }
    sync_parent(parent)
}

/// Sync a directory when the standard library can do that.
///
/// On Unix this is `File::open` and `sync_all`. A failure is an I/O error:
/// the caller has not published a new name. On Windows the standard library
/// cannot sync a directory, so this returns success and does not claim the
/// directory entry is durable. This is not a power-loss proof.
pub(crate) fn sync_directory(path: &Path) -> Result<(), StorageError> {
    #[cfg(test)]
    if FAIL_DIRECTORY_SYNC.with(|flag| flag.replace(false)) {
        return Err(StorageError::Io(io::Error::other(
            "injected directory sync failure",
        )));
    }
    #[cfg(unix)]
    {
        let directory = File::open(path)?;
        directory.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

fn sync_parent(parent: &Path) -> Result<(), StorageError> {
    #[cfg(unix)]
    {
        let directory =
            File::open(parent).map_err(|source| StorageError::PublishedUnconfirmed { source })?;
        directory
            .sync_all()
            .map_err(|source| StorageError::PublishedUnconfirmed { source })?;
        #[cfg(test)]
        pause_for_kill("after-dir-sync");
    }
    #[cfg(not(unix))]
    {
        // shortcut: no safe std directory sync on Windows, upgrade when a
        // standard-library call can fsync a directory without unsafe.
        let _ = parent;
    }
    Ok(())
}

fn discard_temporary(temporary: &Path, cause: StorageError) -> StorageError {
    match fs::remove_file(temporary) {
        Ok(()) => cause,
        Err(error) if error.kind() == io::ErrorKind::NotFound => cause,
        Err(cleanup) => StorageError::Cleanup {
            cause: Box::new(cause),
            cleanup,
        },
    }
}

/// Test-only pause. The release library does not read these variables.
///
/// The child writes the ready file, then blocks on stdin. The parent kills
/// the process. Closing stdin would let `save` continue, so the parent keeps
/// the pipe open until `Child::kill`.
#[cfg(test)]
pub(crate) fn pause_for_kill(stage: &str) {
    if std::env::var("VECTORFORGE_CRASH_STAGE").ok().as_deref() != Some(stage) {
        return;
    }
    let Ok(ready) = std::env::var("VECTORFORGE_CRASH_READY") else {
        return;
    };
    std::fs::write(ready, b"ready").expect("crash signal");
    let mut byte = [0u8; 1];
    let _ = std::io::stdin().read(&mut byte);
}

#[cfg(test)]
pub(crate) fn pause_after_header<W: Write>(writer: &mut W) -> Result<(), StorageError> {
    if std::env::var("VECTORFORGE_CRASH_STAGE").ok().as_deref() != Some("after-header") {
        return Ok(());
    }
    writer.flush()?;
    pause_for_kill("after-header");
    Ok(())
}

#[cfg(test)]
mod fault {
    use std::cell::Cell;

    thread_local! {
        static POINT: Cell<u8> = const { Cell::new(0) };
    }

    pub const BEFORE_RENAME: u8 = 1;
    pub const AFTER_RENAME: u8 = 2;
    pub const AFTER_LINK: u8 = 3;
    pub const BEFORE_CREATE: u8 = 4;
    pub const AFTER_SYNC: u8 = 5;

    pub fn arm(point: u8) {
        POINT.set(point);
    }

    pub fn clear() {
        POINT.set(0);
    }

    pub fn take(point: u8) -> bool {
        POINT.with(|cell| {
            if cell.get() == point {
                cell.set(0);
                true
            } else {
                false
            }
        })
    }
}

#[cfg(test)]
pub(crate) fn arm_after_immutable_link() {
    fault::arm(fault::AFTER_LINK);
}

#[cfg(test)]
pub(crate) fn fail_before_immutable_create() {
    fault::arm(fault::BEFORE_CREATE);
}

#[cfg(test)]
pub(crate) fn fail_after_immutable_sync() {
    fault::arm(fault::AFTER_SYNC);
}

#[cfg(test)]
pub(crate) fn fail_before_replace() {
    fault::arm(fault::BEFORE_RENAME);
}

#[cfg(test)]
pub(crate) fn fail_after_replace() {
    fault::arm(fault::AFTER_RENAME);
}

#[cfg(test)]
pub(crate) fn clear_publish_fault() {
    fault::clear();
}

#[cfg(test)]
std::thread_local! {
    static FAIL_DIRECTORY_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn fail_next_directory_sync() {
    FAIL_DIRECTORY_SYNC.with(|flag| flag.set(true));
}

pub(crate) fn metric_tag(metric: Metric) -> u8 {
    match metric {
        Metric::Dot => 1,
        Metric::Cosine => 2,
        Metric::SquaredEuclidean => 3,
    }
}

pub(crate) fn metric_from_tag(tag: u8) -> Result<Metric, StorageError> {
    match tag {
        1 => Ok(Metric::Dot),
        2 => Ok(Metric::Cosine),
        3 => Ok(Metric::SquaredEuclidean),
        found => Err(StorageError::Format(FormatError::Metric { found })),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{self, Cursor, Read, Write};

    use super::{FormatError, MAX_PAYLOAD_BYTES, StorageError, layout_payload};
    use crate::{Collection, Error, Hit, Metric};

    fn round_trip(collection: &Collection) -> Collection {
        let mut bytes = Vec::new();
        collection.encode(&mut bytes).expect("encode");
        Collection::decode(&mut Cursor::new(bytes)).expect("decode")
    }

    #[test]
    fn empty_dot_collection_round_trips_and_matches_the_header() {
        let collection = Collection::new(2, Metric::Dot).expect("dimension");
        let mut bytes = Vec::new();
        collection.encode(&mut bytes).expect("encode");
        assert_eq!(
            bytes,
            [
                b'V', b'F', b'C', b'L', 1, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ]
        );
        let restored = Collection::decode(&mut Cursor::new(&bytes)).expect("decode");
        assert!(restored.is_empty());
        assert_eq!(restored.dimension(), 2);
        assert_eq!(restored.metric(), Metric::Dot);
        assert_eq!(restored.search(&[1.0, 1.0], 1).expect("search"), Vec::new());
    }

    #[test]
    fn one_row_keeps_id_order_and_float_bits() {
        let mut collection = Collection::new(2, Metric::SquaredEuclidean).expect("dimension");
        let negative_zero = f32::from_bits(0x8000_0000);
        collection.insert(7, &[1.0, negative_zero]).expect("insert");
        let mut bytes = Vec::new();
        collection.encode(&mut bytes).expect("encode");
        assert_eq!(&bytes[6..8], &[3, 0]);
        assert_eq!(&bytes[20..28], &7u64.to_le_bytes());
        assert_eq!(&bytes[28..32], &1.0f32.to_le_bytes());
        assert_eq!(&bytes[32..36], &negative_zero.to_le_bytes());
        let restored = Collection::decode(&mut Cursor::new(bytes)).expect("decode");
        assert_eq!(restored.ids, vec![7]);
        assert_eq!(restored.components[0].to_bits(), 1.0f32.to_bits());
        assert_eq!(restored.components[1].to_bits(), 0x8000_0000);
        assert_eq!(
            restored.search(&[0.0, 0.0], 1).expect("search"),
            vec![Hit { id: 7, score: 1.0 }]
        );
    }

    #[test]
    fn several_rows_keep_search_order_for_every_metric() {
        for metric in [Metric::Dot, Metric::Cosine, Metric::SquaredEuclidean] {
            let mut collection = Collection::new(2, metric).expect("dimension");
            collection.insert(101, &[1.0, 2.0]).expect("101");
            collection.insert(102, &[3.0, 4.0]).expect("102");
            collection.insert(103, &[5.0, 6.0]).expect("103");
            let before = collection.search(&[1.0, 1.0], 2).expect("before");
            let components = collection.components.clone();
            let restored = round_trip(&collection);
            assert_eq!(collection.components, components);
            assert_eq!(restored.components, components);
            assert_eq!(restored.ids, vec![101, 102, 103]);
            assert_eq!(restored.search(&[1.0, 1.0], 2).expect("after"), before);
        }
        let dot = Collection::new(2, Metric::Dot)
            .expect("dimension")
            .tap_insert(101, &[1.0, 2.0])
            .tap_insert(102, &[3.0, 4.0])
            .tap_insert(103, &[5.0, 6.0]);
        assert_eq!(
            round_trip(&dot).search(&[1.0, 1.0], 2).expect("scores"),
            vec![
                Hit {
                    id: 103,
                    score: 11.0
                },
                Hit {
                    id: 102,
                    score: 7.0
                },
            ]
        );
    }

    #[test]
    fn extremes_duplicate_payloads_and_max_id_round_trip() {
        let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
        collection
            .insert(0, &[f32::MAX, f32::MIN])
            .expect("extremes");
        collection
            .insert(u64::MAX, &[f32::MIN_POSITIVE, -1.0])
            .expect("max id");
        collection.insert(4, &[1.0, 2.0]).expect("first copy");
        collection.insert(9, &[1.0, 2.0]).expect("second copy");
        let restored = round_trip(&collection);
        assert_eq!(restored.components.len(), collection.components.len());
        for (left, right) in restored.components.iter().zip(&collection.components) {
            assert_eq!(left.to_bits(), right.to_bits());
        }
        assert_eq!(restored.ids, vec![0, u64::MAX, 4, 9]);
    }

    #[test]
    fn a_hand_written_fixture_decodes_to_the_named_row() {
        let mut bytes = vec![
            b'V', b'F', b'C', b'L', 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
        ];
        bytes.extend_from_slice(&5u64.to_le_bytes());
        bytes.extend_from_slice(&(-2.0f32).to_le_bytes());
        let restored = Collection::decode(&mut Cursor::new(bytes)).expect("decode");
        assert_eq!(restored.metric(), Metric::Dot);
        assert_eq!(restored.ids, vec![5]);
        assert_eq!(restored.components[0].to_bits(), (-2.0f32).to_bits());
    }

    #[test]
    fn malformed_headers_and_rows_are_rejected() {
        assert!(matches!(
            Collection::decode(&mut Cursor::new(b"NOPE".to_vec())),
            Err(StorageError::Format(FormatError::Truncated))
        ));
        let mut bad_magic = empty_header(1, 2, 0);
        bad_magic[0] = b'X';
        assert!(matches!(
            Collection::decode(&mut Cursor::new(bad_magic)),
            Err(StorageError::Format(FormatError::Magic))
        ));
        let mut bad_version = empty_header(1, 2, 0);
        bad_version[4] = 2;
        assert!(matches!(
            Collection::decode(&mut Cursor::new(bad_version)),
            Err(StorageError::Format(FormatError::Version { found: 2 }))
        ));
        let mut reserved = empty_header(1, 2, 0);
        reserved[7] = 1;
        assert!(matches!(
            Collection::decode(&mut Cursor::new(reserved)),
            Err(StorageError::Format(FormatError::Reserved))
        ));
        let mut metric = empty_header(1, 2, 0);
        metric[6] = 0;
        assert!(matches!(
            Collection::decode(&mut Cursor::new(metric)),
            Err(StorageError::Format(FormatError::Metric { found: 0 }))
        ));
        assert!(matches!(
            Collection::decode(&mut Cursor::new(empty_header(1, 0, 0))),
            Err(StorageError::Format(FormatError::Dimension))
        ));
        assert!(matches!(
            Collection::decode(&mut Cursor::new(vec![1, 2, 3, 4, 5])),
            Err(StorageError::Format(FormatError::Truncated))
        ));
    }

    #[test]
    fn truncated_rows_duplicates_and_bad_components_do_not_return_a_collection() {
        let mut short_id = empty_header(1, 2, 1);
        short_id.extend_from_slice(&[1, 0, 0]);
        assert!(matches!(
            Collection::decode(&mut Cursor::new(short_id)),
            Err(StorageError::Format(FormatError::Truncated))
        ));
        let mut short_component = empty_header(1, 1, 1);
        short_component.extend_from_slice(&3u64.to_le_bytes());
        short_component.extend_from_slice(&[0, 0]);
        assert!(matches!(
            Collection::decode(&mut Cursor::new(short_component)),
            Err(StorageError::Format(FormatError::Truncated))
        ));
        let mut duplicate = empty_header(1, 1, 2);
        for _ in 0..2 {
            duplicate.extend_from_slice(&4u64.to_le_bytes());
            duplicate.extend_from_slice(&1.0f32.to_le_bytes());
        }
        assert!(matches!(
            Collection::decode(&mut Cursor::new(duplicate)),
            Err(StorageError::Rejected(Error::DuplicateId))
        ));
        let mut nan = empty_header(1, 1, 1);
        nan.extend_from_slice(&1u64.to_le_bytes());
        nan.extend_from_slice(&f32::NAN.to_le_bytes());
        assert!(matches!(
            Collection::decode(&mut Cursor::new(nan)),
            Err(StorageError::Rejected(Error::NonFinite))
        ));
        let mut infinite = empty_header(1, 1, 1);
        infinite.extend_from_slice(&1u64.to_le_bytes());
        infinite.extend_from_slice(&f32::NEG_INFINITY.to_le_bytes());
        assert!(matches!(
            Collection::decode(&mut Cursor::new(infinite)),
            Err(StorageError::Rejected(Error::NonFinite))
        ));
        let mut positive_infinity = empty_header(1, 1, 1);
        positive_infinity.extend_from_slice(&1u64.to_le_bytes());
        positive_infinity.extend_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(matches!(
            Collection::decode(&mut Cursor::new(positive_infinity)),
            Err(StorageError::Rejected(Error::NonFinite))
        ));
        let mut cosine = empty_header(2, 2, 1);
        cosine.extend_from_slice(&1u64.to_le_bytes());
        cosine.extend_from_slice(&0.0f32.to_le_bytes());
        cosine.extend_from_slice(&0.0f32.to_le_bytes());
        assert!(matches!(
            Collection::decode(&mut Cursor::new(cosine)),
            Err(StorageError::Rejected(Error::ZeroNorm))
        ));
    }

    #[test]
    fn trailing_bytes_and_huge_declarations_are_rejected_before_a_huge_allocation() {
        let mut trailing = empty_header(1, 1, 0);
        trailing.push(9);
        assert!(matches!(
            Collection::decode(&mut Cursor::new(trailing)),
            Err(StorageError::Format(FormatError::Trailing))
        ));
        let mut huge = empty_header(1, 1, u64::MAX);
        assert!(matches!(
            Collection::decode(&mut StopAfterHeader {
                bytes: huge.clone(),
                pos: 0
            }),
            Err(StorageError::Format(FormatError::Overflow))
        ));
        let too_wide = empty_header(1, MAX_DIMENSION_PLUS, 1);
        assert!(matches!(
            Collection::decode(&mut StopAfterHeader {
                bytes: too_wide,
                pos: 0
            }),
            Err(StorageError::Format(FormatError::Limit))
        ));
        let count = MAX_PAYLOAD_BYTES / 12 + 1;
        huge = empty_header(1, 1, count);
        assert!(matches!(
            Collection::decode(&mut StopAfterHeader {
                bytes: huge,
                pos: 0
            }),
            Err(StorageError::Format(FormatError::Limit))
        ));
    }

    const MAX_DIMENSION_PLUS: u32 = 65_537;

    fn empty_header(metric: u8, dimension: u32, count: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"VFCL");
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.push(metric);
        bytes.push(0);
        bytes.extend_from_slice(&dimension.to_le_bytes());
        bytes.extend_from_slice(&count.to_le_bytes());
        bytes
    }

    struct StopAfterHeader {
        bytes: Vec<u8>,
        pos: usize,
    }

    impl Read for StopAfterHeader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.pos >= 20 {
                panic!("decoder read past the header");
            }
            let n = buf.len().min(20 - self.pos);
            buf[..n].copy_from_slice(&self.bytes[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    #[test]
    fn layout_budget_matches_decode_without_allocating_rows() {
        assert_eq!(layout_payload(2, 3).expect("small"), 3 * (8 + 8));
        let row = 12u64;
        let count = MAX_PAYLOAD_BYTES / row;
        let payload = layout_payload(1, count).expect("at the cap");
        assert!(payload <= MAX_PAYLOAD_BYTES);
        assert!(u32::try_from(count).is_ok());
        assert!(matches!(
            layout_payload(1, count + 1),
            Err(StorageError::Format(FormatError::Limit))
        ));
        assert!(matches!(
            layout_payload(65_537, 0),
            Err(StorageError::Format(FormatError::Limit))
        ));
        assert!(matches!(
            layout_payload(0, 1),
            Err(StorageError::Format(FormatError::Dimension))
        ));
        assert!(matches!(
            layout_payload(u32::MAX, 1),
            Err(StorageError::Format(FormatError::Limit))
        ));
        assert!(matches!(
            layout_payload(65_536, u64::MAX),
            Err(StorageError::Format(FormatError::Overflow))
        ));
    }

    #[test]
    fn save_and_load_round_trip_an_empty_collection() {
        let dir = scratch_dir("empty");
        let path = dir.join("collection.vf");
        let collection = Collection::new(2, Metric::Dot).expect("dimension");
        collection.save(&path).expect("save");
        let loaded = Collection::load(&path).expect("load");
        assert!(loaded.is_empty());
        assert_eq!(loaded.dimension(), 2);
        assert_eq!(loaded.metric(), Metric::Dot);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn save_and_load_keep_bits_order_and_search() {
        let negative_zero = f32::from_bits(0x8000_0000);
        let dir = scratch_dir("bits");
        for metric in [Metric::Dot, Metric::Cosine, Metric::SquaredEuclidean] {
            let mut collection = Collection::new(2, metric).expect("dimension");
            let first = if metric == Metric::SquaredEuclidean {
                [0.0, negative_zero]
            } else {
                [1.0, 2.0]
            };
            collection.insert(7, &first).expect("row");
            collection
                .insert(u64::MAX, &[f32::MAX, f32::MIN])
                .expect("extremes");
            collection.insert(4, &[1.0, -1.0]).expect("copy a");
            collection.insert(9, &[1.0, -1.0]).expect("copy b");
            let before = collection.search(&[1.0, 1.0], 4).expect("before");
            let bits: Vec<u32> = collection
                .components
                .iter()
                .map(|component| component.to_bits())
                .collect();
            let path = dir.join(format!("{metric:?}.vf"));
            collection.save(&path).expect("save");
            let mut encoded = Vec::new();
            collection.encode(&mut encoded).expect("encode");
            assert_eq!(std::fs::read(&path).expect("read"), encoded);
            drop(collection);
            let loaded = Collection::load(&path).expect("load");
            assert_eq!(loaded.ids, vec![7, u64::MAX, 4, 9]);
            let loaded_bits: Vec<u32> = loaded
                .components
                .iter()
                .map(|component| component.to_bits())
                .collect();
            assert_eq!(loaded_bits, bits);
            assert_eq!(loaded.search(&[1.0, 1.0], 4).expect("after"), before);
        }
        let mut tied = Collection::new(2, Metric::Dot).expect("dimension");
        tied.insert(7, &[1.0, 2.0]).expect("7");
        tied.insert(3, &[1.0, 2.0]).expect("3");
        let path = dir.join("ties.vf");
        tied.save(&path).expect("save ties");
        let loaded = Collection::load(&path).expect("load ties");
        assert_eq!(
            loaded.search(&[1.0, 1.0], 2).expect("ties"),
            vec![Hit { id: 3, score: 3.0 }, Hit { id: 7, score: 3.0 },]
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn replacing_a_file_publishes_the_new_collection() {
        let dir = scratch_dir("replace");
        let path = dir.join("collection.vf");
        let mut first = Collection::new(1, Metric::Dot).expect("dimension");
        first.insert(1, &[1.0]).expect("first");
        first.save(&path).expect("first save");
        let mut second = Collection::new(1, Metric::Dot).expect("dimension");
        second.insert(2, &[4.0]).expect("second");
        second.save(&path).expect("replace");
        let loaded = Collection::load(&path).expect("load");
        assert_eq!(loaded.ids, vec![2]);
        assert_eq!(
            loaded.search(&[1.0], 1).expect("search"),
            vec![Hit { id: 2, score: 4.0 }]
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_failure_before_rename_keeps_the_previous_file_and_a_sibling() {
        let dir = scratch_dir("before");
        let path = dir.join("collection.vf");
        let sibling = dir.join("notes.txt");
        std::fs::write(&sibling, b"keep").expect("sibling");
        let mut first = Collection::new(1, Metric::Dot).expect("dimension");
        first.insert(1, &[1.0]).expect("first");
        first.save(&path).expect("first save");
        let previous = std::fs::read(&path).expect("previous bytes");
        let _armed = Armed::before_rename();
        let mut second = Collection::new(1, Metric::Dot).expect("dimension");
        second.insert(2, &[4.0]).expect("second");
        let error = second.save(&path).expect_err("injected");
        assert!(matches!(error, StorageError::Io(_)));
        assert_eq!(std::fs::read(&path).expect("still previous"), previous);
        assert_eq!(std::fs::read(&sibling).expect("sibling"), b"keep");
        assert!(temp_names(&dir).is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_failure_after_rename_leaves_the_new_collection_visible() {
        let dir = scratch_dir("after");
        let path = dir.join("collection.vf");
        let mut first = Collection::new(1, Metric::Dot).expect("dimension");
        first.insert(1, &[1.0]).expect("first");
        first.save(&path).expect("first save");
        let _armed = Armed::after_rename();
        let mut second = Collection::new(1, Metric::Dot).expect("dimension");
        second.insert(2, &[4.0]).expect("second");
        let error = second.save(&path).expect_err("directory sync");
        assert!(matches!(error, StorageError::PublishedUnconfirmed { .. }));
        let loaded = Collection::load(&path).expect("new name");
        assert_eq!(loaded.ids, vec![2]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_parent_directory_and_a_directory_destination_are_rejected() {
        let dir = scratch_dir("paths");
        let collection = Collection::new(1, Metric::Dot).expect("dimension");
        let missing = dir.join("missing").join("collection.vf");
        let error = collection.save(&missing).expect_err("missing parent");
        assert_eq!(io_kind(&error), Some(std::io::ErrorKind::NotFound));
        assert!(!dir.join("missing").exists());
        let destination = dir.join("directory-dest");
        std::fs::create_dir(&destination).expect("dir dest");
        let error = collection.save(&destination).expect_err("directory");
        assert_eq!(io_kind(&error), Some(std::io::ErrorKind::InvalidInput));
        assert!(destination.is_dir());
        match Collection::load(&destination) {
            Err(error) => assert!(matches!(error, StorageError::Io(_))),
            Ok(_) => panic!("a directory was loaded"),
        }
        match Collection::load(dir.join("absent.vf")) {
            Err(error) => assert_eq!(io_kind(&error), Some(std::io::ErrorKind::NotFound)),
            Ok(_) => panic!("a missing file was loaded"),
        }
        let nested = dir.join("nested");
        std::fs::create_dir(&nested).expect("nested");
        let via_parent = nested.join("..").join("nested").join("collection.vf");
        collection.save(&via_parent).expect("path components");
        assert!(Collection::load(&via_parent).expect("load").is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn exhausted_temporary_names_leave_the_destination_and_a_sibling() {
        let dir = scratch_dir("temps");
        let path = dir.join("collection.vf");
        std::fs::write(&path, b"old").expect("dest");
        let sibling = dir.join("notes.txt");
        std::fs::write(&sibling, b"keep").expect("sibling");
        for attempt in 0..super::TEMP_ATTEMPTS {
            let temporary = super::temporary_path(&path, attempt).expect("name");
            std::fs::write(&temporary, b"taken").expect("occupy");
        }
        let collection = Collection::new(1, Metric::Dot).expect("dimension");
        let error = collection.save(&path).expect_err("names");
        assert_eq!(io_kind(&error), Some(std::io::ErrorKind::AlreadyExists));
        assert_eq!(std::fs::read(&path).expect("dest"), b"old");
        assert_eq!(std::fs::read(&sibling).expect("sibling"), b"keep");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn load_rejects_bad_bytes_without_changing_the_file() {
        let dir = scratch_dir("bad");
        let path = dir.join("collection.vf");
        std::fs::write(&path, b"short").expect("short");
        assert!(matches!(
            Collection::load(&path),
            Err(StorageError::Format(FormatError::Truncated))
        ));
        assert_eq!(std::fs::read(&path).expect("unchanged"), b"short");
        let mut bad = empty_header(1, 1, 0);
        bad[0] = b'X';
        std::fs::write(&path, &bad).expect("magic");
        assert!(matches!(
            Collection::load(&path),
            Err(StorageError::Format(FormatError::Magic))
        ));
        assert_eq!(std::fs::read(&path).expect("still bad"), bad);
        bad = empty_header(1, 1, 0);
        bad.push(9);
        std::fs::write(&path, &bad).expect("trailing");
        assert!(matches!(
            Collection::load(&path),
            Err(StorageError::Format(FormatError::Trailing))
        ));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_wide_collection_is_refused_before_any_temporary_file() {
        let dir = scratch_dir("wide");
        let path = dir.join("collection.vf");
        std::fs::write(&path, b"old").expect("dest");
        let collection = Collection::new(65_537, Metric::Dot).expect("dimension");
        let error = collection.save(&path).expect_err("limit");
        assert!(matches!(error, StorageError::Format(FormatError::Limit)));
        assert_eq!(std::fs::read(&path).expect("old"), b"old");
        assert!(temp_names(&dir).is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(windows)]
    #[test]
    fn a_non_utf8_name_round_trips() {
        use std::ffi::OsString;
        use std::os::windows::ffi::OsStringExt;

        let dir = scratch_dir("os");
        let mut units: Vec<u16> = "row".encode_utf16().collect();
        units.push(0xD800);
        units.extend(".vf".encode_utf16());
        let path = dir.join(OsString::from_wide(&units));
        let mut collection = Collection::new(1, Metric::Dot).expect("dimension");
        collection.insert(5, &[-2.0]).expect("row");
        collection.save(&path).expect("save");
        let loaded = Collection::load(&path).expect("load");
        assert_eq!(loaded.ids, vec![5]);
        assert_eq!(loaded.components[0].to_bits(), (-2.0f32).to_bits());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(windows)]
    #[test]
    fn a_held_destination_handle_fails_replacement_and_keeps_the_old_bytes() {
        use std::os::windows::fs::OpenOptionsExt;

        let dir = scratch_dir("held");
        let path = dir.join("collection.vf");
        let mut first = Collection::new(1, Metric::Dot).expect("dimension");
        first.insert(1, &[1.0]).expect("first");
        first.save(&path).expect("first save");
        let previous = std::fs::read(&path).expect("previous");
        // FILE_SHARE_READ is 1. This omits FILE_SHARE_DELETE (4), so replace
        // is refused. A default open can still allow delete sharing.
        let held = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(&path)
            .expect("hold");
        let mut second = Collection::new(1, Metric::Dot).expect("dimension");
        second.insert(2, &[4.0]).expect("second");
        let error = second.save(&path).expect_err("rename blocked");
        assert!(matches!(error, StorageError::Io(_)));
        drop(held);
        assert_eq!(std::fs::read(&path).expect("kept"), previous);
        assert!(temp_names(&dir).is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_file_name_with_an_empty_parent_uses_the_current_directory() {
        if std::env::var("VECTORFORGE_RELATIVE_CHILD").ok().as_deref() == Some("1") {
            let dir = std::env::var("VECTORFORGE_RELATIVE_DIR").expect("relative dir");
            std::env::set_current_dir(&dir).expect("chdir");
            let mut collection = Collection::new(1, Metric::Dot).expect("dimension");
            collection.insert(1, &[2.0]).expect("insert");
            collection
                .save(std::path::Path::new("collection.vf"))
                .expect("save");
            let loaded = Collection::load(std::path::Path::new("collection.vf")).expect("load");
            assert_eq!(loaded.ids, vec![1]);
            assert_eq!(
                loaded.search(&[1.0], 1).expect("search"),
                vec![Hit { id: 1, score: 2.0 }]
            );
            return;
        }
        let dir = scratch_dir("cwd");
        let mut child = std::process::Command::new(std::env::current_exe().expect("test exe"))
            .arg("storage::tests::a_file_name_with_an_empty_parent_uses_the_current_directory")
            .arg("--exact")
            .env("VECTORFORGE_RELATIVE_CHILD", "1")
            .env("VECTORFORGE_RELATIVE_DIR", &dir)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .expect("spawn");
        let status = child.wait().expect("wait");
        assert!(status.success(), "relative save failed");
        let loaded = Collection::load(dir.join("collection.vf")).expect("load");
        assert_eq!(loaded.ids, vec![1]);
        assert_eq!(
            loaded.search(&[1.0], 1).expect("search"),
            vec![Hit { id: 1, score: 2.0 }]
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn crash_child_waits_at_the_requested_stage() {
        let Ok(dir) = std::env::var("VECTORFORGE_CRASH_DIR") else {
            return;
        };
        let path = std::path::PathBuf::from(dir).join("collection.vf");
        let mut collection = Collection::new(1, Metric::Dot).expect("dimension");
        collection.insert(2, &[4.0]).expect("2");
        collection.insert(8, &[5.0]).expect("8");
        collection.save(&path).expect("save");
    }

    #[test]
    fn crash_child_saves_packed_at_the_requested_stage() {
        let Ok(dir) = std::env::var("VECTORFORGE_CRASH_DIR") else {
            return;
        };
        let path = std::path::PathBuf::from(dir).join("collection.vf");
        let mut collection = Collection::new(1, Metric::Dot).expect("dimension");
        collection.insert(2, &[4.0]).expect("2");
        collection.insert(8, &[5.0]).expect("8");
        collection.save_packed(&path).expect("save");
    }

    #[test]
    fn a_killed_packed_save_keeps_the_previous_or_the_new_collection() {
        for stage in ["before-create", "after-rename"] {
            for replace in [false, true] {
                let dir = scratch_dir("packed-crash");
                let destination = dir.join("collection.vf");
                if replace {
                    let mut old = Collection::new(1, Metric::Dot).expect("dimension");
                    old.insert(1, &[1.0]).expect("old");
                    old.save(&destination).expect("old save");
                }
                let status = kill_save_named(
                    &dir,
                    stage,
                    "storage::tests::crash_child_saves_packed_at_the_requested_stage",
                );
                assert!(!status.success(), "packed child finished at {stage}");
                if stage == "after-rename" {
                    let loaded = Collection::load_packed(&destination).expect("packed");
                    assert_eq!(loaded.ids, vec![2, 8]);
                    assert_eq!(
                        loaded.search(&[1.0], 1).expect("search"),
                        vec![Hit { id: 8, score: 5.0 }]
                    );
                    assert!(temp_names(&dir).is_empty());
                } else if replace {
                    let loaded = Collection::load(&destination).expect("old");
                    assert_eq!(loaded.ids, vec![1]);
                    assert!(temp_names(&dir).is_empty());
                } else {
                    assert!(!destination.exists());
                    assert!(temp_names(&dir).is_empty());
                }
                let _ = std::fs::remove_dir_all(dir);
            }
        }
    }

    #[test]
    fn a_killed_save_before_publication_keeps_the_old_or_absent_destination() {
        for stage in ["before-create", "after-header", "after-flush", "after-sync"] {
            prove_crash("create", stage, Published::Absent);
            prove_crash("replace", stage, Published::Old);
        }
    }

    #[test]
    fn a_killed_save_after_rename_keeps_the_new_collection() {
        prove_crash("create", "after-rename", Published::New);
        prove_crash("replace", "after-rename", Published::New);
    }

    #[cfg(unix)]
    #[test]
    fn a_killed_save_after_directory_sync_keeps_the_new_collection() {
        prove_crash("create", "after-dir-sync", Published::New);
        prove_crash("replace", "after-dir-sync", Published::New);
    }

    #[cfg(unix)]
    #[test]
    fn a_killed_packed_save_after_directory_sync_keeps_the_new_collection() {
        for replace in [false, true] {
            let dir = scratch_dir("packed-dir-sync");
            let destination = dir.join("collection.vf");
            if replace {
                let mut old = Collection::new(1, Metric::Dot).expect("dimension");
                old.insert(1, &[1.0]).expect("old");
                old.save(&destination).expect("old save");
            }
            let status = kill_save_named(
                &dir,
                "after-dir-sync",
                "storage::tests::crash_child_saves_packed_at_the_requested_stage",
            );
            assert!(
                !status.success(),
                "packed child finished after directory sync"
            );
            let loaded = Collection::load_packed(&destination).expect("packed");
            assert_eq!(loaded.ids, vec![2, 8]);
            assert_eq!(
                loaded.search(&[1.0], 1).expect("search"),
                vec![Hit { id: 8, score: 5.0 }]
            );
            assert!(temp_names(&dir).is_empty());
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[cfg(not(unix))]
    fn this_build_syncs_the_parent_directory() -> bool {
        cfg!(unix)
    }

    #[cfg(not(unix))]
    #[test]
    fn directory_sync_is_not_a_crash_stage_on_this_platform() {
        // The after-dir-sync pause lives in the Unix branch of `sync_parent`.
        // Packed saves use that same pause. This test does not kill a process
        // and does not count that stage as passed.
        assert!(!this_build_syncs_the_parent_directory());
    }

    #[test]
    fn load_ignores_orphaned_temporary_files() {
        let dir = scratch_dir("orphan");
        let path = dir.join("collection.vf");
        let notes = dir.join("notes.txt");
        std::fs::write(&notes, b"keep").expect("notes");
        let mut old = Collection::new(1, Metric::Dot).expect("dimension");
        old.insert(1, &[1.0]).expect("old");
        old.save(&path).expect("save");
        let mut other = Collection::new(1, Metric::Dot).expect("dimension");
        other.insert(2, &[4.0]).expect("other");
        other.insert(8, &[5.0]).expect("other 8");
        let mut bytes = Vec::new();
        other.encode(&mut bytes).expect("encode");
        let orphan = dir.join("collection.vf.vf-tmp-orphan-0");
        std::fs::write(&orphan, &bytes).expect("orphan");
        assert_loaded(&path, &[1], 1, 1.0);
        std::fs::write(&orphan, b"not a collection").expect("bad orphan");
        assert_loaded(&path, &[1], 1, 1.0);
        assert_eq!(std::fs::read(&notes).expect("notes"), b"keep");
        assert_eq!(
            std::fs::read(&orphan).expect("orphan remains"),
            b"not a collection"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[derive(Clone, Copy)]
    enum Published {
        Absent,
        Old,
        New,
    }

    fn prove_crash(mode: &str, stage: &str, published: Published) {
        for _ in 0..3 {
            let dir = scratch_dir("crash");
            let notes = dir.join("notes.txt");
            std::fs::write(&notes, b"keep").expect("notes");
            let destination = dir.join("collection.vf");
            if mode == "replace" {
                let mut old = Collection::new(1, Metric::Dot).expect("dimension");
                old.insert(1, &[1.0]).expect("old");
                old.save(&destination).expect("old save");
            }
            let status = kill_save_at(&dir, stage);
            assert!(!status.success(), "the child finished save at {stage}");
            assert_eq!(std::fs::read(&notes).expect("notes"), b"keep");
            match published {
                Published::Absent => assert!(!destination.exists(), "{stage} published a file"),
                Published::Old => assert_loaded(&destination, &[1], 1, 1.0),
                Published::New => assert_loaded(&destination, &[2, 8], 8, 5.0),
            }
            let temps = temp_names(&dir);
            match stage {
                "before-create" => assert!(temps.is_empty(), "{stage} left a temporary file"),
                "after-header" => {
                    assert_eq!(temps.len(), 1, "{stage}");
                    assert_eq!(std::fs::metadata(&temps[0]).expect("temp").len(), 20);
                    assert!(Collection::load(&temps[0]).is_err());
                }
                "after-flush" | "after-sync" => {
                    assert_eq!(temps.len(), 1, "{stage}");
                    let mut expected = Vec::new();
                    let mut replacement = Collection::new(1, Metric::Dot).expect("dimension");
                    replacement.insert(2, &[4.0]).expect("2");
                    replacement.insert(8, &[5.0]).expect("8");
                    replacement.encode(&mut expected).expect("encode");
                    assert_eq!(std::fs::read(&temps[0]).expect("temp"), expected);
                }
                "after-rename" | "after-dir-sync" => {
                    assert!(temps.is_empty(), "{stage} left the temporary name");
                }
                _ => panic!("unknown stage {stage}"),
            }
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    fn assert_loaded(path: &std::path::Path, ids: &[u64], hit: u64, score: f64) {
        let loaded = Collection::load(path).expect("load");
        assert_eq!(loaded.dimension(), 1);
        assert_eq!(loaded.metric(), Metric::Dot);
        assert_eq!(loaded.ids, ids);
        assert_eq!(
            loaded.search(&[1.0], 1).expect("search"),
            vec![Hit { id: hit, score }]
        );
    }

    fn kill_save_at(dir: &std::path::Path, stage: &str) -> std::process::ExitStatus {
        kill_save_named(
            dir,
            stage,
            "storage::tests::crash_child_waits_at_the_requested_stage",
        )
    }

    fn kill_save_named(
        dir: &std::path::Path,
        stage: &str,
        test_name: &str,
    ) -> std::process::ExitStatus {
        let ready = dir.join("ready.signal");
        let child = std::process::Command::new(std::env::current_exe().expect("test exe"))
            .arg(test_name)
            .arg("--exact")
            .env("VECTORFORGE_CRASH_STAGE", stage)
            .env("VECTORFORGE_CRASH_DIR", dir)
            .env("VECTORFORGE_CRASH_READY", &ready)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .expect("spawn");
        let mut guard = ChildGuard(Some(child));
        let started = std::time::Instant::now();
        loop {
            if ready.is_file() {
                break;
            }
            let finished = guard
                .0
                .as_mut()
                .expect("child")
                .try_wait()
                .expect("try_wait");
            if let Some(status) = finished {
                reap(&mut guard);
                panic!("child exited before {stage}: {status}");
            }
            if started.elapsed() > std::time::Duration::from_secs(20) {
                reap(&mut guard);
                panic!("child did not reach {stage}");
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let child = guard.0.as_mut().expect("child");
        child.kill().expect("kill");
        let status = child.wait().expect("wait");
        guard.0.take();
        status
    }

    fn reap(guard: &mut ChildGuard) {
        if let Some(child) = guard.0.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
        guard.0.take();
    }

    struct ChildGuard(Option<std::process::Child>);

    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(child) = self.0.as_mut() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    #[test]
    fn encode_rejects_a_dimension_the_decoder_would_reject_and_writes_nothing() {
        let collection = Collection::new(65_537, Metric::Dot).expect("dimension");
        let mut sink = CountWrites { written: 0 };
        let error = collection.encode(&mut sink).expect_err("wide dimension");
        assert!(matches!(error, StorageError::Format(FormatError::Limit)));
        assert_eq!(sink.written, 0);
    }

    fn scratch_dir(label: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::var_os("VECTORFORGE_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = root.join(format!(
            "vectorforge-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    fn io_kind(error: &StorageError) -> Option<std::io::ErrorKind> {
        match error {
            StorageError::Io(error) => Some(error.kind()),
            _ => None,
        }
    }

    fn temp_names(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        std::fs::read_dir(dir)
            .expect("list")
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(".vf-tmp-"))
            })
            .collect()
    }

    struct Armed;

    impl Armed {
        fn before_rename() -> Self {
            super::fault::arm(super::fault::BEFORE_RENAME);
            Self
        }

        fn after_rename() -> Self {
            super::fault::arm(super::fault::AFTER_RENAME);
            Self
        }
    }

    impl Drop for Armed {
        fn drop(&mut self) {
            super::fault::clear();
        }
    }

    struct CountWrites {
        written: usize,
    }

    impl Write for CountWrites {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.written += buf.len();
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    trait Tap {
        fn tap_insert(self, id: u64, row: &[f32]) -> Self;
    }

    impl Tap for Collection {
        fn tap_insert(mut self, id: u64, row: &[f32]) -> Self {
            self.insert(id, row).expect("insert");
            self
        }
    }
}
