use std::fs;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

use crate::{
    BranchName, BranchStore, Commit, CommitId, CommitStore, ContentId, LogicalRecord, Manifest,
    MergePublicationOutcome, Metric, VersionStore,
};

fn scratch(label: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "vectorforge-merge-recovery-{label}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&root);
    root
}

fn wait_for_file(path: &std::path::Path, child: &mut Child) {
    for _ in 0..500 {
        if path.exists() {
            return;
        }
        if let Some(status) = child.try_wait().expect("poll child") {
            panic!("child exited before ready marker: {status}");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("child did not reach publication boundary");
}

fn parse_test_commit_id(value: &str) -> CommitId {
    let mut bytes = [0; 32];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16).expect("commit hex");
    }
    CommitId::from_bytes(bytes)
}

fn fixture(label: &str) -> (PathBuf, VersionStore, BranchName, CommitId, CommitId) {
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

mod tests {
    use super::*;
    #[test]
    fn killed_merge_reopens_with_manifest_only_then_retries_safely() {
        let (root, versions, name, target, source) = fixture("merge-killed-child");
        drop(versions);
        let ready = root.join("merge-ready");
        let mut child = Command::new(std::env::current_exe().expect("unit test binary"))
            .arg("merge_recovery_tests::tests::merge_publication_child_waits_at_manifest_link")
            .arg("--exact")
            .arg("--nocapture")
            .env("VECTORFORGE_MERGE_TEST_ROOT", &root)
            .env("VECTORFORGE_MERGE_TEST_TARGET", target.to_string())
            .env("VECTORFORGE_MERGE_TEST_SOURCE", source.to_string())
            .env("VECTORFORGE_CRASH_STAGE", "after-link")
            .env("VECTORFORGE_CRASH_READY", &ready)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn merge publisher");
        wait_for_file(&ready, &mut child);
        child.kill().expect("kill publisher after manifest link");
        let _ = child.wait().expect("reap merge publisher");

        let reopened = VersionStore::open(&root, 1).expect("reopen after process termination");
        let branches = BranchStore::open(&reopened).expect("reopen branches");
        assert_eq!(branches.get_branch(&name).expect("old branch head"), target);
        let manifest_file = fs::read_dir(root.join("manifests"))
            .expect("manifest namespace")
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .find(|name| name.starts_with("m-") && name.ends_with(".vfml"))
            .expect("published manifest filename");
        let raw_id = manifest_file
            .strip_prefix("m-")
            .and_then(|name| name.strip_suffix(".vfml"))
            .expect("manifest filename shape");
        let as_commit = parse_test_commit_id(raw_id);
        let manifest_id = crate::ManifestId::from_bytes(*as_commit.as_bytes());
        assert!(reopened.get_manifest_by_id(manifest_id).is_ok());

        let commits = CommitStore::open(&reopened).expect("commits");
        let plan = commits.plan_merge(target, source).expect("recomputed plan");
        let outcome = branches
            .publish_merge(&name, &plan, &[])
            .expect("safe retry after manifest-only interruption");
        let MergePublicationOutcome::Published { commit_id, .. } = outcome else {
            panic!("distinct heads publish a merge")
        };
        assert_eq!(
            branches.get_branch(&name).expect("advanced head"),
            commit_id
        );
    }

    #[test]
    fn merge_publication_child_waits_at_manifest_link() {
        let Some(root) = std::env::var_os("VECTORFORGE_MERGE_TEST_ROOT").map(PathBuf::from) else {
            return;
        };
        let target =
            parse_test_commit_id(&std::env::var("VECTORFORGE_MERGE_TEST_TARGET").expect("target"));
        let source =
            parse_test_commit_id(&std::env::var("VECTORFORGE_MERGE_TEST_SOURCE").expect("source"));
        let versions = VersionStore::open(root, 1).expect("versions");
        let branches = BranchStore::open(&versions).expect("branches");
        let name = BranchName::new("main").expect("branch");
        let plan = CommitStore::open(&versions)
            .expect("commits")
            .plan_merge(target, source)
            .expect("plan");
        let _ = branches.publish_merge(&name, &plan, &[]);
    }

    #[test]
    fn merge_publication_child_waits_after_commit() {
        let Some(root) = std::env::var_os("VECTORFORGE_MERGE_TEST_ROOT").map(PathBuf::from) else {
            return;
        };
        let target =
            parse_test_commit_id(&std::env::var("VECTORFORGE_MERGE_TEST_TARGET").expect("target"));
        let source =
            parse_test_commit_id(&std::env::var("VECTORFORGE_MERGE_TEST_SOURCE").expect("source"));
        let versions = VersionStore::open(root, 1).expect("versions");
        let branches = BranchStore::open(&versions).expect("branches");
        let name = BranchName::new("main").expect("branch");
        let plan = CommitStore::open(&versions)
            .expect("commits")
            .plan_merge(target, source)
            .expect("plan");
        let _ = branches.publish_merge(&name, &plan, &[]);
    }

    #[test]
    fn killed_merge_reopens_with_commit_but_old_head_then_retries() {
        let (root, versions, name, target, source) = fixture("merge-killed-commit");
        drop(versions);
        let ready = root.join("merge-ready");
        let mut child = Command::new(std::env::current_exe().expect("unit test binary"))
            .arg("merge_recovery_tests::tests::merge_publication_child_waits_after_commit")
            .arg("--exact")
            .arg("--nocapture")
            .env("VECTORFORGE_MERGE_TEST_ROOT", &root)
            .env("VECTORFORGE_MERGE_TEST_TARGET", target.to_string())
            .env("VECTORFORGE_MERGE_TEST_SOURCE", source.to_string())
            .env("VECTORFORGE_CRASH_STAGE", "after-merge-commit")
            .env("VECTORFORGE_CRASH_READY", &ready)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn merge publisher");
        wait_for_file(&ready, &mut child);
        child.kill().expect("kill publisher after commit");
        let _ = child.wait().expect("reap merge publisher");

        let reopened = VersionStore::open(&root, 1).expect("reopen after process termination");
        let branches = BranchStore::open(&reopened).expect("reopen branches");
        let commits = CommitStore::open(&reopened).expect("commits");
        assert_eq!(branches.get_branch(&name).expect("old branch head"), target);
        let manifest_file = fs::read_dir(root.join("manifests"))
            .expect("manifest namespace")
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .find(|name| name.starts_with("m-") && name.ends_with(".vfml"))
            .expect("published manifest filename");
        let raw_id = manifest_file
            .strip_prefix("m-")
            .and_then(|name| name.strip_suffix(".vfml"))
            .expect("manifest filename shape");
        let manifest_id = crate::ManifestId::from_bytes(*parse_test_commit_id(raw_id).as_bytes());
        let expected = Commit::new(manifest_id, vec![target, source], None, None, None)
            .expect("expected merge commit")
            .id()
            .expect("commit ID");
        assert_eq!(
            commits
                .get(expected)
                .expect("published merge commit")
                .parents(),
            &[target, source]
        );

        let plan = commits.plan_merge(target, source).expect("recomputed plan");
        let outcome = branches
            .publish_merge(&name, &plan, &[])
            .expect("retry after commit-only interruption");
        assert_eq!(
            outcome,
            MergePublicationOutcome::Published {
                commit_id: expected,
                manifest_id,
            }
        );
        assert_eq!(branches.get_branch(&name).expect("advanced head"), expected);
    }
}
