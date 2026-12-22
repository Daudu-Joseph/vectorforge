use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use vectorforge::{
    BranchError, BranchName, BranchStore, Commit, CommitStore, ContentId, Manifest, Metric,
    VersionStore,
};

fn scratch(label: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "vectorforge-v2-branch-{label}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("scratch directory");
    path
}

fn fixture(label: &str) -> (PathBuf, VersionStore, Vec<vectorforge::CommitId>) {
    let root = scratch(label);
    let mut versions = VersionStore::open(&root, 1).expect("version store");
    versions
        .objects_mut()
        .put_batch(&[&[1.0], &[2.0]])
        .expect("payloads");
    let content_ids = [
        ContentId::from_components(&[1.0]).expect("first content id"),
        ContentId::from_components(&[2.0]).expect("second content id"),
    ];
    let manifest = Manifest::try_from_records(
        1,
        Metric::Dot,
        vec![
            vectorforge::LogicalRecord {
                id: 1,
                content_id: content_ids[0],
            },
            vectorforge::LogicalRecord {
                id: 2,
                content_id: content_ids[1],
            },
        ],
    )
    .expect("manifest");
    versions
        .publish_version("seed", &manifest)
        .expect("publish V1 manifest");
    let manifest_id = manifest.id().expect("manifest id");
    let commits = CommitStore::open(&versions).expect("commit store");
    let ids = ["base", "left", "right"]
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
    (root, versions, ids)
}

fn wait_for_file(path: &Path, child: &mut Child) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !path.is_file() {
        if let Some(status) = child.try_wait().expect("poll child") {
            panic!("child exited before creating {}: {status}", path.display());
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {}",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn child_command() -> Command {
    let executable = std::env::current_exe().expect("test executable");
    let mut command = Command::new(executable);
    command
        .arg("branch_process_helper")
        .arg("--exact")
        .arg("--nocapture");
    command
}

fn child_advance(
    root: &Path,
    name: &str,
    expected: vectorforge::CommitId,
    next: vectorforge::CommitId,
    ready: &Path,
    start: &Path,
) -> Child {
    child_command()
        .env("VF_BRANCH_CHILD_MODE", "advance")
        .env("VF_BRANCH_ROOT", root)
        .env("VF_BRANCH_NAME", name)
        .env("VF_BRANCH_EXPECTED", expected.to_string())
        .env("VF_BRANCH_NEXT", next.to_string())
        .env("VF_BRANCH_READY", ready)
        .env("VF_BRANCH_START", start)
        .spawn()
        .expect("spawn branch writer")
}

fn parse_commit_id(value: &str) -> vectorforge::CommitId {
    assert_eq!(value.len(), 64, "commit id hex length");
    let mut bytes = [0; 32];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16).expect("commit id hex");
    }
    vectorforge::CommitId::from_bytes(bytes)
}

fn wait_for_child_path(path: &Path) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !path.is_file() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {}",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn branch_create_lookup_list_and_compare_and_swap() {
    let (root, versions, ids) = fixture("basic");
    let branches = BranchStore::open(&versions).expect("branch store");
    let name = BranchName::new("main").expect("name");
    assert!(branches.list_branches().expect("empty listing").is_empty());

    branches
        .create_branch(name.clone(), ids[0])
        .expect("create");
    assert_eq!(branches.get_branch(&name).expect("lookup"), ids[0]);
    let listing = branches.list_branches().expect("listing");
    assert_eq!(listing.len(), 1);
    assert_eq!(listing[0].name(), &name);
    assert_eq!(listing[0].commit_id(), ids[0]);
    branches
        .create_branch(BranchName::new("zeta").expect("zeta"), ids[1])
        .expect("create zeta");
    branches
        .create_branch(BranchName::new("alpha").expect("alpha"), ids[2])
        .expect("create alpha");
    let sorted_names = branches
        .list_branches()
        .expect("sorted listing")
        .into_iter()
        .map(|branch| branch.name().to_string())
        .collect::<Vec<_>>();
    assert_eq!(sorted_names, ["alpha", "main", "zeta"]);
    assert!(matches!(
        branches.create_branch(name.clone(), ids[1]),
        Err(BranchError::AlreadyExists(_))
    ));

    let reference_path = root.join("refs/branch-main.vfref");
    let mut held_reader = File::open(&reference_path).expect("reader handle");
    let original_bytes = fs::read(&reference_path).expect("original reference bytes");

    branches
        .advance_branch(&name, ids[0], ids[1])
        .expect("advance");
    let mut held_bytes = Vec::new();
    held_reader
        .read_to_end(&mut held_bytes)
        .expect("read old snapshot");
    assert_eq!(held_bytes, original_bytes);
    assert_eq!(branches.get_branch(&name).expect("advanced lookup"), ids[1]);
    assert!(matches!(
        branches.advance_branch(&name, ids[0], ids[2]),
        Err(BranchError::StaleReference { .. })
    ));
    assert_eq!(branches.get_branch(&name).expect("still advanced"), ids[1]);
}

#[test]
fn branch_names_are_portable_and_reject_path_syntax() {
    for invalid in [
        "",
        "Upper",
        "a/b",
        r"a\b",
        "..",
        "a..b",
        "-edge",
        "edge-",
        "double--dash",
        "con",
        "prn",
        "aux",
        "nul",
        "com1",
        "lpt9",
        &"a".repeat(64),
    ] {
        assert!(BranchName::new(invalid).is_err(), "accepted {invalid:?}");
    }
    for valid in ["main", "release-1", "v2", "a9-z8"] {
        assert_eq!(
            BranchName::new(valid).expect("valid branch").as_str(),
            valid
        );
    }
}

#[test]
fn missing_target_and_missing_branch_are_typed() {
    let (_root, versions, ids) = fixture("missing");
    let branches = BranchStore::open(&versions).expect("branch store");
    let name = BranchName::new("main").expect("name");
    assert!(matches!(
        branches.get_branch(&name),
        Err(BranchError::NotFound(_))
    ));
    assert!(matches!(
        branches.create_branch(name, vectorforge::CommitId::from_bytes([0x99; 32])),
        Err(BranchError::MissingCommit(_))
    ));
    branches
        .create_branch(BranchName::new("main").expect("name"), ids[0])
        .expect("create valid branch");
}

#[test]
fn malformed_oversized_and_checksum_invalid_references_are_rejected() {
    let (root, versions, ids) = fixture("corrupt");
    let branches = BranchStore::open(&versions).expect("branch store");
    let name = BranchName::new("main").expect("name");
    branches
        .create_branch(name.clone(), ids[0])
        .expect("create");
    let path = root.join("refs/branch-main.vfref");

    let valid = fs::read(&path).expect("valid reference bytes");
    fs::write(&path, b"VFBR\x01").expect("truncate");
    assert!(matches!(
        branches.get_branch(&name),
        Err(BranchError::Format(vectorforge::BranchFormatError::Length))
    ));

    let mut corrupt = valid.clone();
    *corrupt.last_mut().expect("checksum byte") ^= 1;
    fs::write(&path, corrupt).expect("bad checksum");
    assert!(matches!(
        branches.get_branch(&name),
        Err(BranchError::Format(
            vectorforge::BranchFormatError::Checksum
        ))
    ));

    let mut unsupported = valid;
    unsupported[4] = 2;
    fs::write(&path, unsupported).expect("unsupported format version");
    assert!(matches!(
        branches.get_branch(&name),
        Err(BranchError::Format(
            vectorforge::BranchFormatError::Version { found: 2 }
        ))
    ));

    fs::write(&path, vec![0; 135]).expect("oversized record");
    assert!(matches!(
        branches.get_branch(&name),
        Err(BranchError::Format(vectorforge::BranchFormatError::Length))
    ));
}

#[test]
fn two_process_writers_cannot_both_advance_the_same_old_head() {
    let (root, versions, ids) = fixture("racing-writers");
    let branches = BranchStore::open(&versions).expect("branch store");
    let name = BranchName::new("main").expect("name");
    branches
        .create_branch(name.clone(), ids[0])
        .expect("create");
    drop(branches);
    drop(versions);

    let barrier = root.join("start.writers");
    let ready_left = root.join("writer-left.ready");
    let ready_right = root.join("writer-right.ready");
    let mut left = child_advance(&root, "main", ids[0], ids[1], &ready_left, &barrier);
    let mut right = child_advance(&root, "main", ids[0], ids[2], &ready_right, &barrier);
    wait_for_file(&ready_left, &mut left);
    wait_for_file(&ready_right, &mut right);
    fs::write(&barrier, b"go").expect("release writers");
    let left_status = left.wait().expect("wait left writer");
    let right_status = right.wait().expect("wait right writer");
    let outcomes = [left_status.code(), right_status.code()];
    assert!(
        outcomes.contains(&Some(0)),
        "one writer must win: {outcomes:?}"
    );
    assert!(
        outcomes.contains(&Some(20)),
        "one writer must be stale: {outcomes:?}"
    );

    let reopened = VersionStore::open(&root, 1).expect("reopen versions");
    let reopened_branches = BranchStore::open(&reopened).expect("reopen branches");
    assert!([ids[1], ids[2]].contains(&reopened_branches.get_branch(&name).expect("head")));
}

#[test]
fn process_death_releases_writer_lock_and_another_process_can_acquire_it() {
    let (root, versions, ids) = fixture("lock-release");
    let branches = BranchStore::open(&versions).expect("branch store");
    branches
        .create_branch(BranchName::new("main").expect("name"), ids[0])
        .expect("create");
    drop(branches);
    drop(versions);

    let ready = root.join("lock-held.ready");
    let mut child = child_command()
        .env("VF_BRANCH_CHILD_MODE", "hold-lock")
        .env("VF_BRANCH_ROOT", &root)
        .env("VF_BRANCH_NAME", "main")
        .env("VF_BRANCH_READY", &ready)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn lock holder");
    wait_for_file(&ready, &mut child);
    let lock_path = root.join("refs/.branch-writer.lock");
    let probe = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock_path)
        .expect("open lock probe");
    assert!(matches!(
        probe.try_lock(),
        Err(std::fs::TryLockError::WouldBlock)
    ));
    child.kill().expect("kill lock holder");
    let _ = child.wait().expect("reap lock holder");
    assert!(
        probe.try_lock().is_ok(),
        "OS lock was not released after process termination"
    );
}

#[test]
fn shared_lock_research_allows_readers_and_releases_after_process_death() {
    let (root, versions, _) = fixture("shared-lock-research");
    drop(versions);
    let lock_path = root.join("maintenance.lock");
    File::create(&lock_path).expect("create stable maintenance lock file");
    let ready = root.join("shared-lock-held.ready");
    let mut child = child_command()
        .env("VF_BRANCH_CHILD_MODE", "hold-shared-lock")
        .env("VF_BRANCH_ROOT", &root)
        .env("VF_BRANCH_NAME", "main")
        .env("VF_BRANCH_LOCK_PATH", &lock_path)
        .env("VF_BRANCH_READY", &ready)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn shared lock holder");
    wait_for_file(&ready, &mut child);

    let shared = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock_path)
        .expect("open shared reader lock");
    shared.try_lock_shared().expect("coexisting shared lock");
    drop(shared);

    let exclusive = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock_path)
        .expect("open exclusive probe");
    assert!(matches!(
        exclusive.try_lock(),
        Err(std::fs::TryLockError::WouldBlock)
    ));

    child.kill().expect("terminate shared lock holder");
    let _ = child.wait().expect("reap shared lock holder");
    assert!(
        exclusive.try_lock().is_ok(),
        "shared OS lock was not released after process termination"
    );
}

#[test]
fn readers_observe_complete_old_and_new_records_during_replacement() {
    let (root, versions, ids) = fixture("concurrent-readers");
    let branches = BranchStore::open(&versions).expect("branch store");
    let name = BranchName::new("main").expect("name");
    branches
        .create_branch(name.clone(), ids[0])
        .expect("create");
    drop(branches);
    drop(versions);

    let reader_ready = root.join("reader.ready");
    let reader_go = root.join("reader.go");
    let reader_old = root.join("reader.saw-old");
    let reader_new = root.join("reader.saw-new");
    let mut reader = child_command()
        .env("VF_BRANCH_CHILD_MODE", "read-until-new")
        .env("VF_BRANCH_ROOT", &root)
        .env("VF_BRANCH_NAME", "main")
        .env("VF_BRANCH_OLD", ids[0].to_string())
        .env("VF_BRANCH_NEXT", ids[1].to_string())
        .env("VF_BRANCH_READY", &reader_ready)
        .env("VF_BRANCH_START", &reader_go)
        .env("VF_BRANCH_SAW_OLD", &reader_old)
        .env("VF_BRANCH_SAW_NEW", &reader_new)
        .spawn()
        .expect("spawn reader");
    wait_for_file(&reader_ready, &mut reader);
    fs::write(&reader_go, b"go").expect("start reader");
    wait_for_file(&reader_old, &mut reader);
    let updater = VersionStore::open(&root, 1).expect("updater versions");
    BranchStore::open(&updater)
        .expect("updater branches")
        .advance_branch(&name, ids[0], ids[1])
        .expect("advance while reader is polling");
    wait_for_file(&reader_new, &mut reader);
    assert!(reader.wait().expect("reader exit").success());
}

#[test]
fn branch_process_helper() {
    let Ok(mode) = std::env::var("VF_BRANCH_CHILD_MODE") else {
        return;
    };
    let root = PathBuf::from(std::env::var_os("VF_BRANCH_ROOT").expect("child root"));
    let name = BranchName::new(std::env::var("VF_BRANCH_NAME").expect("child name"))
        .expect("child branch name");
    let versions = VersionStore::open(&root, 1).expect("child versions");
    let branches = BranchStore::open(&versions).expect("child branches");
    match mode.as_str() {
        "advance" => {
            let expected = parse_commit_id(&std::env::var("VF_BRANCH_EXPECTED").expect("expected"));
            let next = parse_commit_id(&std::env::var("VF_BRANCH_NEXT").expect("next"));
            let ready = PathBuf::from(std::env::var_os("VF_BRANCH_READY").expect("ready"));
            let start = PathBuf::from(std::env::var_os("VF_BRANCH_START").expect("start"));
            fs::write(ready, b"ready").expect("writer ready");
            wait_for_child_path(&start);
            match branches.advance_branch(&name, expected, next) {
                Ok(()) => std::process::exit(0),
                Err(BranchError::StaleReference { .. }) => std::process::exit(20),
                Err(error) => {
                    eprintln!("unexpected writer error: {error}");
                    std::process::exit(30);
                }
            }
        }
        "hold-lock" => {
            let lock_path = root.join("refs/.branch-writer.lock");
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(lock_path)
                .expect("child lock file");
            file.lock().expect("child OS lock");
            let ready = PathBuf::from(std::env::var_os("VF_BRANCH_READY").expect("ready"));
            fs::write(ready, b"locked").expect("child locked marker");
            let mut byte = [0; 1];
            let _ = std::io::stdin().read(&mut byte);
        }
        "hold-shared-lock" => {
            let lock_path =
                PathBuf::from(std::env::var_os("VF_BRANCH_LOCK_PATH").expect("lock path"));
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(lock_path)
                .expect("child shared lock file");
            file.lock_shared().expect("child shared OS lock");
            let ready = PathBuf::from(std::env::var_os("VF_BRANCH_READY").expect("ready"));
            fs::write(ready, b"shared-locked").expect("child shared-lock marker");
            let mut byte = [0; 1];
            let _ = std::io::stdin().read(&mut byte);
        }
        "read-until-new" => {
            let old = parse_commit_id(&std::env::var("VF_BRANCH_OLD").expect("old"));
            let next = parse_commit_id(&std::env::var("VF_BRANCH_NEXT").expect("next"));
            let ready = PathBuf::from(std::env::var_os("VF_BRANCH_READY").expect("ready"));
            let start = PathBuf::from(std::env::var_os("VF_BRANCH_START").expect("start"));
            let saw_old = PathBuf::from(std::env::var_os("VF_BRANCH_SAW_OLD").expect("old marker"));
            let saw_new = PathBuf::from(std::env::var_os("VF_BRANCH_SAW_NEW").expect("new marker"));
            fs::write(ready, b"ready").expect("reader ready");
            wait_for_child_path(&start);
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                let head = branches.get_branch(&name).expect("valid reader snapshot");
                if head == old {
                    if !saw_old.exists() {
                        fs::write(&saw_old, b"old").expect("old observed");
                    }
                } else if head == next {
                    fs::write(&saw_new, b"new").expect("new observed");
                    break;
                } else {
                    panic!("reader observed an unpublished head {head}");
                }
                assert!(
                    Instant::now() < deadline,
                    "reader did not observe replacement"
                );
                std::thread::yield_now();
            }
        }
        _ => panic!("unknown branch child mode {mode}"),
    }
}
