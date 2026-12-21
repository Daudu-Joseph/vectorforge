use std::fs;
use std::path::{Path, PathBuf};

use vectorforge::{
    Commit, CommitError, CommitId, CommitStore, ContentId, LogicalRecord, Manifest,
    MergeConflictKind, MergePlanError, MergeResolutionKind, Metric, VersionStore,
};

const A: [f32; 1] = [1.0];
const B: [f32; 1] = [2.0];
const C: [f32; 1] = [3.0];

struct Fixture {
    root: PathBuf,
    versions: VersionStore,
    a: ContentId,
    b: ContentId,
    c: ContentId,
}

fn fixture(label: &str) -> Fixture {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "vectorforge-v2-merge-{label}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&root);
    let mut versions = VersionStore::open(&root, 1).expect("open versions");
    versions
        .objects_mut()
        .put_batch(&[&A, &B, &C])
        .expect("store payloads");
    Fixture {
        root,
        versions,
        a: ContentId::from_components(&A).expect("A id"),
        b: ContentId::from_components(&B).expect("B id"),
        c: ContentId::from_components(&C).expect("C id"),
    }
}

fn publish_snapshot(
    versions: &VersionStore,
    name: &str,
    metric: Metric,
    pairs: &[(u64, ContentId)],
    parents: &[CommitId],
) -> CommitId {
    let manifest = Manifest::try_from_records(
        1,
        metric,
        pairs
            .iter()
            .map(|(id, content_id)| LogicalRecord {
                id: *id,
                content_id: *content_id,
            })
            .collect(),
    )
    .expect("manifest");
    versions
        .publish_version(name, &manifest)
        .expect("publish named manifest");
    let commit = Commit::new(
        manifest.id().expect("manifest id"),
        parents.to_vec(),
        None,
        Some(name.to_owned()),
        None,
    )
    .expect("commit");
    CommitStore::open(versions)
        .expect("commit store")
        .publish(&commit)
        .expect("publish commit")
}

fn commit_count(root: &Path) -> usize {
    fs::read_dir(root.join("commits"))
        .expect("commit directory")
        .count()
}

fn commit_path(root: &Path, id: CommitId) -> PathBuf {
    root.join("commits").join(format!("c-{id}.vfcm"))
}

#[test]
fn full_decision_table_is_sorted_deterministic_and_payload_free() {
    let fixture = fixture("decision-table");
    let base_rows = [
        (14, fixture.a),
        (13, fixture.a),
        (12, fixture.a),
        (11, fixture.a),
        (10, fixture.a),
        (5, fixture.a),
        (4, fixture.a),
        (3, fixture.a),
        (2, fixture.a),
        (1, fixture.a),
    ];
    let base = publish_snapshot(&fixture.versions, "base", Metric::Dot, &base_rows, &[]);
    let target_rows = [
        (14, fixture.b),
        (5, fixture.b),
        (4, fixture.b),
        (2, fixture.b),
        (3, fixture.a),
        (1, fixture.a),
        (6, fixture.a),
        (8, fixture.b),
        (9, fixture.b),
        (11, fixture.a),
    ];
    let target = publish_snapshot(
        &fixture.versions,
        "target",
        Metric::Dot,
        &target_rows,
        &[base],
    );
    let source_rows = [
        (13, fixture.b),
        (5, fixture.c),
        (4, fixture.b),
        (2, fixture.a),
        (3, fixture.b),
        (1, fixture.a),
        (7, fixture.a),
        (8, fixture.b),
        (9, fixture.c),
        (10, fixture.a),
    ];
    let source = publish_snapshot(
        &fixture.versions,
        "source",
        Metric::Dot,
        &source_rows,
        &[base],
    );

    // If planning resolves vectors, this removed segment would make it fail.
    fs::remove_file(fixture.root.join("s00000001.vfsg")).expect("remove payload segment");
    let commits_before = commit_count(&fixture.root);
    let names_before = fixture.versions.list_versions().expect("names before");
    let store = CommitStore::open(&fixture.versions).expect("commit store");
    let plan = store.plan_merge(target, source).expect("plan");
    let repeated = store.plan_merge(target, source).expect("repeat plan");

    assert_eq!(plan, repeated);
    assert_eq!(plan.inputs().base(), base);
    assert_eq!(plan.inputs().target(), target);
    assert_eq!(plan.inputs().source(), source);
    assert_eq!(plan.compatibility().dimension(), 1);
    assert_eq!(plan.compatibility().metric(), Metric::Dot);
    assert!(plan.compatibility().embedding_space().is_unknown());
    assert_eq!(
        plan.entries()
            .iter()
            .map(|entry| entry.id())
            .collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 6, 7, 8, 10, 11, 12]
    );
    assert_eq!(
        plan.entries()[0].resolution(),
        MergeResolutionKind::Unchanged
    );
    assert_eq!(
        plan.entries()[1].resolution(),
        MergeResolutionKind::TargetOnly
    );
    assert_eq!(
        plan.entries()[2].resolution(),
        MergeResolutionKind::SourceOnly
    );
    assert_eq!(
        plan.entries()[3].resolution(),
        MergeResolutionKind::IdenticalChange
    );
    assert_eq!(plan.entries()[4].result(), Some(fixture.a));
    assert_eq!(plan.entries()[7].result(), None);
    assert_eq!(
        plan.conflicts()
            .iter()
            .map(|conflict| conflict.id())
            .collect::<Vec<_>>(),
        vec![5, 9, 13, 14]
    );
    assert_eq!(plan.conflicts()[0].kind(), MergeConflictKind::ModifyModify);
    assert_eq!(plan.conflicts()[1].kind(), MergeConflictKind::AddAdd);
    assert_eq!(plan.conflicts()[2].kind(), MergeConflictKind::DeleteModify);
    assert_eq!(plan.conflicts()[3].kind(), MergeConflictKind::ModifyDelete);
    assert_eq!(plan.statistics().unchanged(), 1);
    assert_eq!(plan.statistics().additions(), 3);
    assert_eq!(plan.statistics().modifications(), 3);
    assert_eq!(plan.statistics().deletions(), 3);
    assert_eq!(plan.statistics().conflicts(), 4);
    plan.validate_inputs(base, target, source)
        .expect("same inputs");
    assert!(matches!(
        plan.validate_inputs(base, source, target),
        Err(MergePlanError::StalePlanInputs)
    ));
    assert_eq!(commit_count(&fixture.root), commits_before);
    assert_eq!(
        fixture.versions.list_versions().expect("names after"),
        names_before
    );
}

#[test]
fn unrelated_and_criss_cross_histories_return_typed_errors() {
    let fixture = fixture("ancestry-errors");
    let first = publish_snapshot(&fixture.versions, "first", Metric::Dot, &[], &[]);
    let second = publish_snapshot(&fixture.versions, "second", Metric::Dot, &[], &[]);
    let store = CommitStore::open(&fixture.versions).expect("commit store");
    assert!(matches!(
        store.plan_merge(first, second),
        Err(MergePlanError::UnrelatedHistories)
    ));

    let root = publish_snapshot(&fixture.versions, "root", Metric::Dot, &[], &[]);
    let left = publish_snapshot(&fixture.versions, "left", Metric::Dot, &[], &[root]);
    let right = publish_snapshot(&fixture.versions, "right", Metric::Dot, &[], &[root]);
    let one = publish_snapshot(&fixture.versions, "one", Metric::Dot, &[], &[left, right]);
    let two = publish_snapshot(&fixture.versions, "two", Metric::Dot, &[], &[right, left]);
    let empty_plan = store.plan_merge(left, right).expect("empty merge plan");
    assert!(empty_plan.entries().is_empty());
    assert!(empty_plan.conflicts().is_empty());
    let ancestor_plan = store.plan_merge(one, left).expect("ancestor merge plan");
    assert_eq!(ancestor_plan.inputs().base(), left);
    assert!(matches!(
        store.plan_merge(one, two),
        Err(MergePlanError::AmbiguousBase { candidates }) if candidates.len() == 2
    ));
}

#[test]
fn missing_commit_and_manifest_dependencies_remain_typed() {
    let fixture = fixture("missing-dependencies");
    let root = publish_snapshot(
        &fixture.versions,
        "root",
        Metric::Dot,
        &[(1, fixture.a)],
        &[],
    );
    let target = publish_snapshot(
        &fixture.versions,
        "target",
        Metric::Dot,
        &[(1, fixture.b)],
        &[root],
    );
    let source = publish_snapshot(
        &fixture.versions,
        "source",
        Metric::Dot,
        &[(1, fixture.c)],
        &[root],
    );
    let store = CommitStore::open(&fixture.versions).expect("commit store");
    let missing = CommitId::from_bytes([0xD1; 32]);
    assert!(matches!(
        store.plan_merge(missing, source),
        Err(MergePlanError::Dependency(CommitError::MissingCommit(id))) if id == missing
    ));

    fs::remove_file(fixture.root.join("versions/v-root.vfml")).expect("remove base manifest");
    assert!(matches!(
        store.plan_merge(target, source),
        Err(MergePlanError::Dependency(CommitError::MissingManifest(_)))
    ));
}

#[test]
fn incompatible_dimensions_and_metrics_are_rejected() {
    let metric_fixture = fixture("metric-mismatch");
    let root = publish_snapshot(
        &metric_fixture.versions,
        "root",
        Metric::Dot,
        &[(1, metric_fixture.a)],
        &[],
    );
    let target = publish_snapshot(
        &metric_fixture.versions,
        "target-cosine",
        Metric::Cosine,
        &[(1, metric_fixture.a)],
        &[root],
    );
    let source = publish_snapshot(
        &metric_fixture.versions,
        "source",
        Metric::Dot,
        &[(1, metric_fixture.a)],
        &[root],
    );
    let store = CommitStore::open(&metric_fixture.versions).expect("commit store");
    assert!(matches!(
        store.plan_merge(target, source),
        Err(MergePlanError::IncompatibleSnapshots { .. })
    ));
}

#[test]
fn corrupt_manifest_dependency_is_rejected_without_payload_reads() {
    let manifest_fixture = fixture("corrupt-manifest");
    let root = publish_snapshot(
        &manifest_fixture.versions,
        "root",
        Metric::Dot,
        &[(1, manifest_fixture.a)],
        &[],
    );
    let target = publish_snapshot(
        &manifest_fixture.versions,
        "target",
        Metric::Dot,
        &[(1, manifest_fixture.b)],
        &[root],
    );
    let source = publish_snapshot(
        &manifest_fixture.versions,
        "source",
        Metric::Dot,
        &[(1, manifest_fixture.c)],
        &[root],
    );
    fs::write(
        manifest_fixture.root.join("versions/v-root.vfml"),
        b"damaged",
    )
    .expect("corrupt base manifest");
    let store = CommitStore::open(&manifest_fixture.versions).expect("commit store");
    assert!(matches!(
        store.plan_merge(target, source),
        Err(MergePlanError::Dependency(_))
    ));

    let fixture = fixture("corrupt-commit");
    let root = publish_snapshot(&fixture.versions, "root", Metric::Dot, &[], &[]);
    let target = publish_snapshot(&fixture.versions, "target", Metric::Dot, &[], &[root]);
    let source = publish_snapshot(&fixture.versions, "source", Metric::Dot, &[], &[root]);
    fs::write(commit_path(&fixture.root, target), b"damaged").expect("corrupt target commit");
    let store = CommitStore::open(&fixture.versions).expect("commit store");
    assert!(matches!(
        store.plan_merge(target, source),
        Err(MergePlanError::Dependency(CommitError::Format(_)))
    ));
}
