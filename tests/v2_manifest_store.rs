use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Barrier};

use vectorforge::{
    ContentId, FormatError, LogicalRecord, Manifest, Metric, StorageError, VersionStore,
};

fn scratch(label: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::var_os("VECTORFORGE_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let directory = root.join(format!(
        "vectorforge-v2-manifest-store-{label}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&directory).expect("scratch directory");
    directory
}

fn fixture(label: &str) -> (PathBuf, VersionStore, Manifest) {
    let root = scratch(label);
    let mut store = VersionStore::open(&root, 2).expect("open store");
    let left = [1.0, 0.0];
    let right = [0.0, 1.0];
    store
        .objects_mut()
        .put_batch(&[&left, &right])
        .expect("insert payloads");
    let manifest = Manifest::try_from_records(
        2,
        Metric::Dot,
        vec![
            LogicalRecord {
                id: 10,
                content_id: ContentId::from_components(&left).expect("left ID"),
            },
            LogicalRecord {
                id: 20,
                content_id: ContentId::from_components(&right).expect("right ID"),
            },
        ],
    )
    .expect("manifest");
    (root, store, manifest)
}

fn encode(manifest: &Manifest) -> Vec<u8> {
    let mut bytes = Vec::new();
    manifest.encode(&mut bytes).expect("encode manifest");
    bytes
}

fn id_path(root: &std::path::Path, id: vectorforge::ManifestId) -> PathBuf {
    root.join("manifests").join(format!("m-{id}.vfml"))
}

#[test]
fn direct_manifest_lookup_reopens_without_named_version_migration() {
    let (root, store, manifest) = fixture("direct-reopen");
    let expected_id = manifest.id().expect("id");
    assert_eq!(
        store.publish_manifest(&manifest).expect("publish"),
        expected_id
    );
    assert!(id_path(&root, expected_id).is_file());
    assert!(store.list_versions().expect("versions").is_empty());
    drop(store);

    let reopened = VersionStore::open(&root, 2).expect("reopen");
    let found = reopened
        .get_manifest_by_id(expected_id)
        .expect("direct lookup");
    assert_eq!(found.id().expect("reopened id"), expected_id);
    assert_eq!(found.records().len(), manifest.records().len());
    assert!(
        found
            .records()
            .iter()
            .zip(manifest.records())
            .all(|(found, expected)| found.id == expected.id
                && found.content_id == expected.content_id)
    );
}

#[test]
fn lookup_falls_back_to_legacy_named_manifests_when_namespace_is_absent() {
    let (root, store, manifest) = fixture("legacy-fallback");
    let expected_id = manifest.id().expect("id");
    store
        .publish_version("legacy", &manifest)
        .expect("publish legacy name");
    assert!(!root.join("manifests").exists());
    assert_eq!(
        store
            .get_manifest_by_id(expected_id)
            .expect("legacy fallback")
            .id()
            .expect("found id"),
        expected_id
    );
}

#[test]
fn corrupt_direct_record_is_not_hidden_by_a_valid_legacy_copy() {
    let (root, store, manifest) = fixture("corrupt-direct");
    let expected_id = manifest.id().expect("id");
    store
        .publish_version("legacy", &manifest)
        .expect("publish legacy name");
    fs::create_dir(root.join("manifests")).expect("namespace");
    fs::write(id_path(&root, expected_id), b"corrupt direct record").expect("corrupt record");

    assert!(matches!(
        store.get_manifest_by_id(expected_id),
        Err(StorageError::Format(FormatError::Truncated))
    ));
}

#[test]
fn publication_rejects_a_corrupt_immutable_record_without_replacing_it() {
    let (root, store, manifest) = fixture("corrupt-publication");
    let expected_id = manifest.id().expect("id");
    fs::create_dir(root.join("manifests")).expect("namespace");
    let path = id_path(&root, expected_id);
    let corrupt = b"immutable corrupt manifest";
    fs::write(&path, corrupt).expect("corrupt record");

    assert!(matches!(
        store.publish_manifest(&manifest),
        Err(StorageError::Format(FormatError::Truncated))
    ));
    assert_eq!(fs::read(path).expect("preserved bytes"), corrupt);
}

#[test]
fn a_valid_record_under_the_wrong_identity_path_is_rejected() {
    let (root, store, manifest) = fixture("wrong-id-path");
    let first_id = manifest.id().expect("first id");
    let other = Manifest::try_from_records(2, Metric::Dot, Vec::new()).expect("other manifest");
    assert_ne!(first_id, other.id().expect("other id"));
    fs::create_dir(root.join("manifests")).expect("namespace");
    fs::write(id_path(&root, first_id), encode(&other)).expect("wrong identity contents");

    assert!(matches!(
        store.get_manifest_by_id(first_id),
        Err(StorageError::Format(FormatError::Identity))
    ));
}

#[test]
fn truncated_and_oversized_direct_records_are_rejected_before_decode_allocation() {
    let (root, store, manifest) = fixture("bounds");
    let id = manifest.id().expect("id");
    fs::create_dir(root.join("manifests")).expect("namespace");
    let path = id_path(&root, id);
    fs::write(&path, b"VFML").expect("truncated");
    assert!(matches!(
        store.get_manifest_by_id(id),
        Err(StorageError::Format(FormatError::Truncated))
    ));

    let file = fs::File::create(&path).expect("replace test record");
    file.set_len(41_943_101)
        .expect("make oversized sparse record");
    assert!(matches!(
        store.get_manifest_by_id(id),
        Err(StorageError::Format(FormatError::Limit))
    ));
}

#[test]
fn repeated_and_concurrent_publication_reuse_one_immutable_manifest() {
    let (root, store, manifest) = fixture("idempotent");
    let expected = manifest.id().expect("id");
    assert_eq!(store.publish_manifest(&manifest).expect("first"), expected);
    assert_eq!(store.publish_manifest(&manifest).expect("repeat"), expected);
    drop(store);

    let workers = 4;
    let barrier = Arc::new(Barrier::new(workers));
    let mut joins = Vec::new();
    for _ in 0..workers {
        let root = root.clone();
        let barrier = Arc::clone(&barrier);
        let rows = manifest.records().to_vec();
        joins.push(std::thread::spawn(move || {
            let store = VersionStore::open(&root, 2).expect("open concurrent store");
            let manifest = Manifest::try_from_records(2, Metric::Dot, rows).expect("manifest");
            barrier.wait();
            store
                .publish_manifest(&manifest)
                .expect("concurrent duplicate")
        }));
    }
    for join in joins {
        assert_eq!(join.join().expect("publisher thread"), expected);
    }
    assert_eq!(
        fs::read_dir(root.join("manifests"))
            .expect("manifest namespace")
            .count(),
        1
    );
}
