use std::fs;
use std::path::{Path, PathBuf};

use vectorforge::{
    BranchName, BranchStore, Commit, CommitStore, ContentId, LogicalRecord, Manifest, Metric,
    SegmentReachabilityClass, VersionStore,
};

fn scratch(label: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "vectorforge-v2-reachability-{label}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&path).expect("scratch directory");
    path
}

fn manifest(id: u64, content_id: ContentId) -> Manifest {
    Manifest::try_from_records(1, Metric::Dot, vec![LogicalRecord { id, content_id }])
        .expect("manifest")
}

fn tree_snapshot(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    fn visit(root: &Path, directory: &Path, output: &mut Vec<(PathBuf, Vec<u8>)>) {
        let mut entries = fs::read_dir(directory)
            .expect("list fixture directory")
            .map(|entry| entry.expect("directory entry").path())
            .collect::<Vec<_>>();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                visit(root, &path, output);
            } else {
                output.push((
                    path.strip_prefix(root)
                        .expect("relative fixture path")
                        .to_path_buf(),
                    fs::read(&path).expect("read fixture file"),
                ));
            }
        }
    }
    let mut files = Vec::new();
    visit(root, root, &mut files);
    files
}

#[test]
fn empty_report_is_deterministic_and_does_not_create_persistent_state() {
    let path = scratch("empty");
    let versions = VersionStore::open(&path, 1).expect("versions");
    let branches = BranchStore::open(&versions).expect("branches");
    let before = tree_snapshot(&path);

    let first = branches.reachability_report().expect("report");
    let second = branches.reachability_report().expect("repeat report");

    assert_eq!(first, second);
    assert!(first.branch_heads.is_empty());
    assert!(first.named_versions.is_empty());
    assert!(first.reachable_commits.is_empty());
    assert!(first.unreachable_commits.is_empty());
    assert!(first.protected_payloads.is_empty());
    assert!(first.segments.is_empty());
    assert_eq!(tree_snapshot(&path), before, "report must be read-only");
    let _ = fs::remove_dir_all(path);
}

#[test]
fn reports_v1_roots_shared_history_detached_records_and_segment_classes() {
    let path = scratch("mixed");
    let mut versions = VersionStore::open(&path, 1).expect("versions");
    let first_batch = versions
        .objects_mut()
        .put_batch(&[&[1.0], &[2.0]])
        .expect("first segment");
    let first_id = ContentId::from_components(&[1.0]).expect("content id");
    let second_id = ContentId::from_components(&[2.0]).expect("content id");
    assert!(first_batch.created_segment);
    let second_batch = versions
        .objects_mut()
        .put_batch(&[&[3.0]])
        .expect("second segment");
    let third_id = ContentId::from_components(&[3.0]).expect("content id");
    assert!(second_batch.created_segment);

    let rooted_manifest = manifest(10, first_id);
    versions
        .publish_version("legacy", &rooted_manifest)
        .expect("V1 named root");
    let commits = CommitStore::open(&versions).expect("commits");
    let rooted_manifest_id = commits
        .publish_manifest(&rooted_manifest)
        .expect("ID-addressed root manifest");
    let root = Commit::new(rooted_manifest_id, vec![], None, None, None).expect("root commit");
    let root_id = commits.publish(&root).expect("publish root");
    let child =
        Commit::new(rooted_manifest_id, vec![root_id], None, None, None).expect("child commit");
    let child_id = commits.publish(&child).expect("publish child");
    let branches = BranchStore::open(&versions).expect("branches");
    branches
        .create_branch(BranchName::new("main").expect("branch name"), child_id)
        .expect("branch root");

    let orphan_manifest = manifest(20, second_id);
    let orphan_manifest_id = commits
        .publish_manifest(&orphan_manifest)
        .expect("orphan manifest");
    let detached =
        Commit::new(orphan_manifest_id, vec![], None, None, None).expect("detached commit");
    let detached_id = commits.publish(&detached).expect("detached commit publish");
    // Third object has no manifest reference. It remains present in an entirely
    // unreferenced immutable segment and must be reported, not deleted.
    assert!(versions.objects().contains(&third_id));
    drop(commits);
    drop(versions);

    let versions = VersionStore::open(&path, 1).expect("reopen versions");
    let branches = BranchStore::open(&versions).expect("reopen branches");
    let before = tree_snapshot(&path);
    let report = branches.reachability_report().expect("reachability");

    let mut expected_commits = vec![root_id, child_id];
    expected_commits.sort_unstable();
    assert_eq!(report.reachable_commits, expected_commits);
    assert_eq!(report.unreachable_commits, vec![detached_id]);
    assert_eq!(report.protected_manifests, vec![rooted_manifest_id]);
    assert_eq!(report.unreferenced_manifests, vec![orphan_manifest_id]);
    assert_eq!(report.protected_payloads, vec![first_id]);
    let mut expected_unreferenced_payloads = vec![second_id, third_id];
    expected_unreferenced_payloads
        .sort_unstable_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    assert_eq!(report.unreferenced_payloads, expected_unreferenced_payloads);
    assert_eq!(report.segments.len(), 2);
    assert_eq!(report.segments[0].class, SegmentReachabilityClass::Mixed);
    assert_eq!(report.segments[0].protected_objects, 1);
    assert_eq!(report.segments[0].unreferenced_objects, 1);
    assert_eq!(
        report.segments[1].class,
        SegmentReachabilityClass::FullyUnreferenced
    );
    assert_eq!(
        report.storage.fully_unreferenced_segment_file_bytes,
        report.segments[1].file_bytes
    );
    assert_eq!(
        report.storage.payload_segment_overhead_bytes
            + report.storage.protected_payload_record_bytes
            + report.storage.unreferenced_payload_record_bytes,
        report.storage.payload_segment_file_bytes
    );
    assert_eq!(report, branches.reachability_report().expect("repeat"));
    assert_eq!(tree_snapshot(&path), before, "report must not mutate files");

    let _ = fs::remove_dir_all(path);
}

#[test]
fn malformed_branch_root_fails_closed_and_root_change_invalidates_snapshot() {
    let path = scratch("root-errors");
    let mut versions = VersionStore::open(&path, 1).expect("versions");
    versions
        .objects_mut()
        .put_batch(&[&[4.0]])
        .expect("payload");
    let content_id = ContentId::from_components(&[4.0]).expect("content id");
    let manifest = manifest(4, content_id);
    versions
        .publish_version("base", &manifest)
        .expect("named version");
    let commits = CommitStore::open(&versions).expect("commits");
    let manifest_id = commits.publish_manifest(&manifest).expect("manifest");
    let root = Commit::new(manifest_id, vec![], None, None, None).expect("root");
    let root_id = commits.publish(&root).expect("root commit");
    let child = Commit::new(manifest_id, vec![root_id], None, None, None).expect("child");
    let child_id = commits.publish(&child).expect("child commit");
    let branches = BranchStore::open(&versions).expect("branches");
    let name = BranchName::new("main").expect("branch name");
    branches
        .create_branch(name.clone(), root_id)
        .expect("branch");
    let report = branches.reachability_report().expect("report");
    assert!(report.roots_are_current(&branches).expect("current roots"));

    branches
        .advance_branch(&name, root_id, child_id)
        .expect("advance");
    assert!(!report.roots_are_current(&branches).expect("changed roots"));

    let child_path = path.join("commits").join(format!("c-{child_id}.vfcm"));
    fs::remove_file(child_path).expect("remove branch target commit");
    assert!(branches.reachability_report().is_err());

    let reference = path.join("refs").join("branch-main.vfref");
    fs::write(&reference, b"broken reference").expect("corrupt root");
    assert!(branches.reachability_report().is_err());
    let _ = fs::remove_dir_all(path);
}

#[test]
fn v1_only_root_protects_payload_without_any_commit_history() {
    let path = scratch("v1-only");
    let mut versions = VersionStore::open(&path, 1).expect("versions");
    versions
        .objects_mut()
        .put_batch(&[&[8.0]])
        .expect("payload");
    let id = ContentId::from_components(&[8.0]).expect("content id");
    let manifest = manifest(8, id);
    versions
        .publish_version("v1", &manifest)
        .expect("named version");
    let branches = BranchStore::open(&versions).expect("branches");
    let historical_before = versions
        .search_version("v1", &[1.0], 1)
        .expect("historical search before report");
    let report = branches.reachability_report().expect("report");
    assert!(report.reachable_commits.is_empty());
    assert_eq!(report.named_versions.len(), 1);
    assert_eq!(report.protected_payloads, vec![id]);
    assert_eq!(report.unreferenced_payloads, Vec::<ContentId>::new());
    assert_eq!(
        report.segments[0].class,
        SegmentReachabilityClass::FullyProtected
    );
    assert_eq!(
        versions
            .search_version("v1", &[1.0], 1)
            .expect("historical search after report"),
        historical_before
    );
    let _ = fs::remove_dir_all(path);
}

#[test]
fn corrupted_payload_dependency_fails_without_a_partial_report() {
    let path = scratch("corrupt-payload");
    let mut versions = VersionStore::open(&path, 1).expect("versions");
    versions
        .objects_mut()
        .put_batch(&[&[9.0]])
        .expect("payload");
    let id = ContentId::from_components(&[9.0]).expect("content id");
    let manifest = manifest(9, id);
    versions
        .publish_version("v1", &manifest)
        .expect("named version");
    let branches = BranchStore::open(&versions).expect("branches");
    let segment = path.join("s00000001.vfsg");
    let mut bytes = fs::read(&segment).expect("read segment");
    bytes[20] ^= 0x40;
    fs::write(&segment, bytes).expect("corrupt segment");

    assert!(branches.reachability_report().is_err());
    let _ = fs::remove_dir_all(path);
}
