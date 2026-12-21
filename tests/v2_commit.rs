use std::fs;
use std::path::PathBuf;

use vectorforge::{
    Collection, Commit, CommitStore, CommitTimestamp, ContentId, LogicalRecord, Manifest, Metric,
    VersionStore,
};

fn scratch(label: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "vectorforge-v2-commit-{label}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&path).expect("scratch directory");
    path
}

fn publish_manifest(store: &mut VersionStore, name: &str, value: f32) -> Manifest {
    store
        .objects_mut()
        .put_batch(&[&[value]])
        .expect("store object");
    let manifest = Manifest::try_from_records(
        1,
        Metric::Dot,
        vec![LogicalRecord {
            id: 1,
            content_id: ContentId::from_components(&[value]).expect("content id"),
        }],
    )
    .expect("manifest");
    store.publish_version(name, &manifest).expect("publish V1");
    manifest
}

#[test]
fn publishes_root_single_and_multiple_parent_records_and_reopens_history() {
    let path = scratch("history");
    let versions = VersionStore::open(&path, 1).expect("open versions");
    let mut versions = versions;
    let first = publish_manifest(&mut versions, "v1", 1.0);
    let second = publish_manifest(&mut versions, "v2", 2.0);
    let commits = CommitStore::open(&versions).expect("open commits");

    let root = Commit::new(
        first.id().expect("id"),
        vec![],
        None,
        None,
        Some("root".into()),
    )
    .expect("root");
    let root_id = commits.publish(&root).expect("publish root");
    let child = Commit::new(
        second.id().expect("id"),
        vec![root_id],
        Some(CommitTimestamp {
            seconds: 1_800_000_000,
            nanoseconds: 7,
        }),
        Some("joseph".into()),
        Some("child".into()),
    )
    .expect("child");
    let child_id = commits.publish(&child).expect("publish child");
    let side = Commit::new(first.id().expect("id"), vec![root_id], None, None, None).expect("side");
    let side_id = commits.publish(&side).expect("publish side");
    let merge = Commit::new(
        second.id().expect("id"),
        vec![child_id, side_id],
        None,
        None,
        Some("two parents are representable".into()),
    )
    .expect("multi parent");
    let merge_id = commits.publish(&merge).expect("publish multi-parent");

    assert_eq!(commits.get(merge_id).expect("reopen"), merge);
    assert_eq!(
        commits
            .validate_history(&[merge_id])
            .expect("history closure"),
        vectorforge::HistoryReport {
            commits: 4,
            manifests: 2,
        }
    );
    drop(commits);
    drop(versions);

    let reopened = VersionStore::open(&path, 1).expect("reopen V1 store");
    let commits = CommitStore::open(&reopened).expect("reopen commits");
    assert_eq!(commits.get(root_id).expect("root persisted"), root);
    assert_eq!(commits.get(merge_id).expect("merge persisted"), merge);
    assert_eq!(
        reopened
            .search_version("v1", &[1.0], 1)
            .expect("V1 exact search")[0]
            .id,
        1
    );
    let _ = fs::remove_dir_all(path);
}

#[test]
fn rejects_missing_manifest_and_parent_without_publication() {
    let path = scratch("missing");
    let versions = VersionStore::open(&path, 1).expect("open versions");
    let commits = CommitStore::open(&versions).expect("open commits");
    let absent = vectorforge::ManifestId::from_bytes([9; 32]);
    let missing_manifest = Commit::new(absent, vec![], None, None, None).expect("commit");
    assert!(matches!(
        commits.publish(&missing_manifest),
        Err(vectorforge::CommitError::MissingManifest(id)) if id == absent
    ));

    let mut versions = versions;
    let manifest = publish_manifest(&mut versions, "v1", 1.0);
    let commits = CommitStore::open(&versions).expect("reopen commits");
    let missing_parent = vectorforge::CommitId::from_bytes([8; 32]);
    let child = Commit::new(
        manifest.id().expect("id"),
        vec![missing_parent],
        None,
        None,
        None,
    )
    .expect("child");
    assert!(matches!(
        commits.publish(&child),
        Err(vectorforge::CommitError::MissingParent(id)) if id == missing_parent
    ));
    assert!(
        !path
            .join("commits")
            .join(format!("c-{}.vfcm", child.id().expect("id")))
            .exists()
    );
    let _ = fs::remove_dir_all(path);
}

#[test]
fn identity_is_deterministic_and_parent_order_and_metadata_are_significant() {
    let manifest = vectorforge::ManifestId::from_bytes([1; 32]);
    let left = vectorforge::CommitId::from_bytes([2; 32]);
    let right = vectorforge::CommitId::from_bytes([3; 32]);
    let make = |parents| Commit::new(manifest, parents, None, None, Some(String::new())).unwrap();
    assert_eq!(
        make(vec![left]).id().expect("id"),
        make(vec![left]).id().expect("same")
    );
    assert_ne!(
        make(vec![left]).id().expect("left"),
        make(vec![right]).id().expect("right")
    );
    assert_ne!(
        make(vec![]).id().expect("manifest one"),
        Commit::new(
            vectorforge::ManifestId::from_bytes([4; 32]),
            vec![],
            None,
            None,
            Some(String::new()),
        )
        .expect("manifest two")
        .id()
        .expect("id")
    );
    assert_ne!(
        make(vec![left, right]).id().expect("lr"),
        make(vec![right, left]).id().expect("rl")
    );
    assert_ne!(
        make(vec![]).id().expect("empty message"),
        Commit::new(manifest, vec![], None, None, None)
            .expect("absent message")
            .id()
            .expect("id")
    );
}

#[test]
fn history_validation_detects_payload_corruption_in_an_ancestor() {
    let path = scratch("ancestor-integrity");
    let mut versions = VersionStore::open(&path, 1).expect("open");
    let first = publish_manifest(&mut versions, "v1", 1.0);
    let second = publish_manifest(&mut versions, "v2", 2.0);
    let commits = CommitStore::open(&versions).expect("commit store");
    let root = Commit::new(first.id().expect("id"), vec![], None, None, None).expect("root");
    let root_id = commits.publish(&root).expect("publish root");

    let segment = path.join("s00000001.vfsg");
    let mut bytes = fs::read(&segment).expect("segment");
    bytes[0] ^= 0xff;
    fs::write(&segment, bytes).expect("damage ancestor payload");
    let child =
        Commit::new(second.id().expect("id"), vec![root_id], None, None, None).expect("child");
    let child_id = commits
        .publish(&child)
        .expect("candidate snapshot verifies");
    assert!(commits.validate_history(&[child_id]).is_err());
    let _ = fs::remove_dir_all(path);
}

#[test]
fn rejects_duplicate_parent_and_bad_timestamp() {
    let manifest = vectorforge::ManifestId::from_bytes([1; 32]);
    let parent = vectorforge::CommitId::from_bytes([2; 32]);
    assert!(matches!(
        Commit::new(manifest, vec![parent, parent], None, None, None),
        Err(vectorforge::CommitError::Format(
            vectorforge::CommitFormatError::DuplicateParent
        ))
    ));
    assert!(
        Commit::new(
            manifest,
            vec![],
            Some(CommitTimestamp {
                seconds: 0,
                nanoseconds: 1_000_000_000
            }),
            None,
            None,
        )
        .is_err()
    );
}

#[test]
fn v1_named_version_and_exact_search_remain_unchanged() {
    let path = scratch("v1-compat");
    let mut versions = VersionStore::open(&path, 2).expect("open");
    let mut collection = Collection::new(2, Metric::Dot).expect("collection");
    collection.insert(7, &[2.0, 3.0]).expect("insert");
    versions
        .objects_mut()
        .put_batch(&[&[2.0, 3.0]])
        .expect("object");
    let manifest = Manifest::from_collection(&collection).expect("manifest");
    versions
        .publish_version("legacy", &manifest)
        .expect("V1 publish");
    let before = fs::read(path.join("versions/v-legacy.vfml")).expect("V1 bytes");
    let commit = Commit::new(manifest.id().expect("id"), vec![], None, None, None).expect("root");
    let commits = CommitStore::open(&versions).expect("commit store");
    commits.publish(&commit).expect("root publication");
    assert_eq!(
        fs::read(path.join("versions/v-legacy.vfml")).expect("same"),
        before
    );
    assert_eq!(
        versions
            .search_version("legacy", &[1.0, 1.0], 1)
            .expect("search")[0]
            .score,
        5.0
    );
    let _ = fs::remove_dir_all(path);
}
