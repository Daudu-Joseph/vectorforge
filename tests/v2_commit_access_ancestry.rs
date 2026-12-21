use std::fs;
use std::path::{Path, PathBuf};

use vectorforge::{
    BranchName, BranchStore, Commit, CommitError, CommitId, CommitStore, ContentId, Manifest,
    Metric, VersionStore,
};

const FIRST: [f32; 8] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
const SECOND: [f32; 8] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

struct Fixture {
    root: PathBuf,
    versions: VersionStore,
    manifest_id: vectorforge::ManifestId,
}

fn fixture(label: &str) -> Fixture {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "vectorforge-v2-access-{label}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&root);
    let mut versions = VersionStore::open(&root, 8).expect("open versions");
    versions
        .objects_mut()
        .put_batch(&[&FIRST, &SECOND])
        .expect("store vectors");
    let first = ContentId::from_components(&FIRST).expect("first content id");
    let second = ContentId::from_components(&SECOND).expect("second content id");
    let manifest = Manifest::try_from_records(
        8,
        Metric::Dot,
        vec![
            vectorforge::LogicalRecord {
                id: 10,
                content_id: first,
            },
            vectorforge::LogicalRecord {
                id: 20,
                content_id: second,
            },
        ],
    )
    .expect("manifest");
    versions
        .publish_version("seed", &manifest)
        .expect("publish V1 named version");
    let manifest_id = manifest.id().expect("manifest id");
    Fixture {
        root,
        versions,
        manifest_id,
    }
}

fn publish(
    store: &CommitStore<'_>,
    manifest_id: vectorforge::ManifestId,
    parents: &[CommitId],
) -> CommitId {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
    let commit = Commit::new(
        manifest_id,
        parents.to_vec(),
        None,
        Some(format!("ancestry test {sequence}")),
        None,
    )
    .expect("commit");
    store.publish(&commit).expect("publish commit")
}

fn commit_path(root: &Path, id: CommitId) -> PathBuf {
    root.join("commits").join(format!("c-{id}.vfcm"))
}

#[test]
fn ancestry_queries_include_self_and_return_parent_order_preorder() {
    let fixture = fixture("linear");
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let root = publish(&commits, fixture.manifest_id, &[]);
    let left = publish(&commits, fixture.manifest_id, &[root]);
    let head = publish(&commits, fixture.manifest_id, &[left]);

    assert_eq!(commits.parents(head).expect("parents"), [left]);
    assert!(commits.is_ancestor(head, head).expect("self ancestor"));
    assert!(commits.is_ancestor(root, head).expect("root ancestor"));
    assert!(!commits.is_ancestor(head, root).expect("reverse relation"));
    let absent = CommitId::from_bytes([0xA5; 32]);
    assert!(matches!(
        commits.is_ancestor(absent, head),
        Err(CommitError::MissingCommit(id)) if id == absent
    ));
    assert_eq!(
        commits.reachable_history(head).expect("history"),
        [head, left, root]
    );
}

#[test]
fn common_ancestor_handles_diamond_divergence_and_unrelated_roots() {
    let fixture = fixture("diamond");
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let root = publish(&commits, fixture.manifest_id, &[]);
    let left = publish(&commits, fixture.manifest_id, &[root]);
    let right = publish(&commits, fixture.manifest_id, &[root]);
    let merge = publish(&commits, fixture.manifest_id, &[left, right]);

    assert_eq!(
        commits.parents(merge).expect("ordered parents"),
        [left, right]
    );
    assert_eq!(
        commits.common_ancestor(left, right).expect("base"),
        Some(root)
    );
    assert_eq!(
        commits.common_ancestor(merge, left).expect("base"),
        Some(left)
    );

    assert_eq!(
        commits.common_ancestor(left, left).expect("self base"),
        Some(left)
    );
    let expected_history = [merge, left, root, right];
    assert_eq!(
        commits.reachable_history(merge).expect("ordered history"),
        expected_history
    );
    assert_eq!(
        commits
            .reachable_history(merge)
            .expect("repeatable history"),
        expected_history
    );
    let unrelated = publish(&commits, fixture.manifest_id, &[]);
    assert_eq!(
        commits.common_ancestor(root, unrelated).expect("unrelated"),
        None
    );
}

#[test]
fn criss_cross_returns_sorted_ambiguous_best_bases() {
    let fixture = fixture("criss-cross");
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let root = publish(&commits, fixture.manifest_id, &[]);
    let left = publish(&commits, fixture.manifest_id, &[root]);
    let right = publish(&commits, fixture.manifest_id, &[root]);
    let first = publish(&commits, fixture.manifest_id, &[left, right]);
    let second = publish(&commits, fixture.manifest_id, &[right, left]);

    let expected = if left < right {
        vec![left, right]
    } else {
        vec![right, left]
    };
    assert!(matches!(
        commits.common_ancestor(first, second),
        Err(CommitError::AmbiguousBase { candidates }) if candidates == expected
    ));
}

#[test]
fn commit_addressed_search_preparation_and_v1_named_search_agree() {
    let fixture = fixture("search");
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let head = publish(&commits, fixture.manifest_id, &[]);
    let names_before = fixture.versions.list_versions().expect("names before");
    let query = FIRST;
    let exact = commits
        .search_commit(head, &query, 2)
        .expect("commit search");
    let named = fixture
        .versions
        .search_version("seed", &query, 2)
        .expect("named V1 search");
    assert_eq!(exact, named);

    assert_eq!(
        fixture.versions.list_versions().expect("names after"),
        names_before
    );
    let prepared = commits.prepare_commit(head).expect("prepared commit");
    assert_eq!(prepared.search(&query, 2).expect("prepared search"), exact);
    assert_eq!(
        prepared
            .search(&SECOND, 1)
            .expect("repeated prepared query"),
        fixture
            .versions
            .search_version("seed", &SECOND, 1)
            .expect("named V1 second query")
    );
    assert_eq!(
        commits
            .manifest_for_commit(head)
            .expect("manifest")
            .id()
            .expect("manifest id"),
        fixture.manifest_id
    );

    #[cfg(feature = "turbovec")]
    {
        use vectorforge::turbovec::{SearchPolicy, TurboVecIndex};
        let index = TurboVecIndex::build(&prepared).expect("build per-commit index");
        let accelerated = index
            .search_with_policy(&prepared, &query, 2, SearchPolicy::Exact)
            .expect("accelerated exact policy");
        assert_eq!(accelerated.hits, exact);
        assert!(accelerated.complete);
        let standard = index
            .search_with_policy(&prepared, &query, 2, SearchPolicy::Standard)
            .expect("accelerated standard policy");
        assert_eq!(standard.hits, exact);
        assert!(standard.complete);
    }
}

#[test]
fn missing_and_corrupt_commit_closure_are_typed_separately() {
    let fixture = fixture("missing-corrupt");
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let root = publish(&commits, fixture.manifest_id, &[]);
    let child = publish(&commits, fixture.manifest_id, &[root]);
    let absent = CommitId::from_bytes([0xA5; 32]);
    assert!(matches!(
        commits.prepare_commit(absent),
        Err(CommitError::MissingCommit(id)) if id == absent
    ));

    fs::remove_file(commit_path(&fixture.root, root)).expect("remove parent");
    assert!(matches!(
        commits.reachable_history(child),
        Err(CommitError::MissingParent(id)) if id == root
    ));

    fs::write(commit_path(&fixture.root, child), b"damaged").expect("corrupt head");
    assert!(matches!(
        commits.parents(child),
        Err(CommitError::Format(_))
    ));
}

#[test]
fn missing_manifest_and_payload_have_typed_errors() {
    let manifest_fixture = fixture("missing-manifest");
    let commits = CommitStore::open(&manifest_fixture.versions).expect("commits");
    let head = publish(&commits, manifest_fixture.manifest_id, &[]);
    fs::remove_file(manifest_fixture.root.join("versions/v-seed.vfml")).expect("remove manifest");
    assert!(matches!(
        commits.manifest_for_commit(head),
        Err(CommitError::MissingManifest(id)) if id == manifest_fixture.manifest_id
    ));

    let payload_fixture = fixture("missing-payload");
    let payload_commits = CommitStore::open(&payload_fixture.versions).expect("commits");
    let payload_head = publish(&payload_commits, payload_fixture.manifest_id, &[]);
    fs::remove_file(payload_fixture.root.join("s00000001.vfsg")).expect("remove payload segment");
    assert!(matches!(
        payload_commits.prepare_commit(payload_head),
        Err(CommitError::MissingPayloadSegment)
    ));
}

#[test]
fn deep_history_is_iterative_and_branch_advancement_preserves_old_commits() {
    let fixture = fixture("deep");
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let root = publish(&commits, fixture.manifest_id, &[]);
    let branches = BranchStore::open(&fixture.versions).expect("branches");
    let branch = BranchName::new("main").expect("branch name");
    branches
        .create_branch(branch.clone(), root)
        .expect("create branch");

    let mut head = root;
    for _ in 0..128 {
        head = publish(&commits, fixture.manifest_id, &[head]);
    }
    let original = commits.get(root).expect("old root");
    assert_eq!(
        commits.reachable_history(head).expect("deep history").len(),
        129
    );
    branches
        .advance_branch(&branch, root, head)
        .expect("advance branch");
    assert_eq!(commits.get(root).expect("root unchanged"), original);
    assert_eq!(
        commits.parents(head).expect("head parent"),
        [commits.reachable_history(head).expect("history")[1]]
    );
}
