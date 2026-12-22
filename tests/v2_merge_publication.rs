use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};

use vectorforge::{
    BranchName, BranchStore, Commit, CommitError, CommitId, CommitStore, ContentId, LogicalRecord,
    Manifest, MergePlanError, MergePublicationError, MergePublicationOutcome, MergeResolution,
    MergeResolutionChoice, Metric, VersionStore,
};

const A: [f32; 8] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
const B: [f32; 8] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
const C: [f32; 8] = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
const D: [f32; 8] = [2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
const E: [f32; 8] = [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

struct Fixture {
    root: PathBuf,
    versions: VersionStore,
    a: ContentId,
    b: ContentId,
    c: ContentId,
    d: ContentId,
    e: ContentId,
}

fn fixture(label: &str) -> Fixture {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "vectorforge-v2-merge-publication-{label}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&root);
    let mut versions = VersionStore::open(&root, 8).expect("open versions");
    versions
        .objects_mut()
        .put_batch(&[&A, &B, &C, &D, &E])
        .expect("store payloads");
    Fixture {
        root,
        versions,
        a: ContentId::from_components(&A).expect("A"),
        b: ContentId::from_components(&B).expect("B"),
        c: ContentId::from_components(&C).expect("C"),
        d: ContentId::from_components(&D).expect("D"),
        e: ContentId::from_components(&E).expect("E"),
    }
}

fn publish_snapshot(
    versions: &VersionStore,
    name: &str,
    rows: &[(u64, ContentId)],
    parents: &[CommitId],
) -> CommitId {
    let manifest = Manifest::try_from_records(
        8,
        Metric::Dot,
        rows.iter()
            .map(|(id, content_id)| LogicalRecord {
                id: *id,
                content_id: *content_id,
            })
            .collect(),
    )
    .expect("manifest");
    versions
        .publish_version(name, &manifest)
        .expect("named manifest");
    let commit = Commit::new(
        manifest.id().expect("manifest ID"),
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

fn graph(fixture: &Fixture) -> (CommitId, CommitId, CommitId) {
    let base = publish_snapshot(
        &fixture.versions,
        "base",
        &[
            (10, fixture.a),
            (20, fixture.a),
            (30, fixture.a),
            (40, fixture.a),
        ],
        &[],
    );
    let target = publish_snapshot(
        &fixture.versions,
        "target",
        &[
            (10, fixture.b),
            (20, fixture.a),
            (40, fixture.b),
            (50, fixture.b),
            (60, fixture.b),
        ],
        &[base],
    );
    let source = publish_snapshot(
        &fixture.versions,
        "source",
        &[
            (10, fixture.c),
            (20, fixture.c),
            (30, fixture.c),
            (50, fixture.c),
            (60, fixture.d),
            (70, fixture.c),
        ],
        &[base],
    );
    (base, target, source)
}

fn commit_count(root: &Path) -> usize {
    fs::read_dir(root.join("commits"))
        .expect("commit directory")
        .count()
}

fn full_resolutions(plan: &vectorforge::MergePlan, fixture: &Fixture) -> Vec<MergeResolution> {
    plan.conflicts()
        .iter()
        .map(|conflict| {
            let choice = match conflict.id() {
                10 => MergeResolutionChoice::UseBase,
                30 => MergeResolutionChoice::UseSource,
                40 => MergeResolutionChoice::UseTarget,
                50 => MergeResolutionChoice::Delete,
                60 => MergeResolutionChoice::UseContentId(fixture.e),
                id => panic!("unexpected conflict {id}"),
            };
            MergeResolution::new(plan.inputs(), *conflict, choice)
        })
        .collect()
}

fn publish_target_branch(fixture: &Fixture, target: CommitId) -> (BranchStore<'_>, BranchName) {
    let branches = BranchStore::open(&fixture.versions).expect("branch store");
    let name = BranchName::new("main").expect("branch name");
    branches
        .create_branch(name.clone(), target)
        .expect("branch");
    (branches, name)
}

#[test]
fn conflict_resolutions_publish_ordered_history_without_copying_payloads() {
    let fixture = fixture("resolve-all");
    let (_base, target, source) = graph(&fixture);
    let (branches, name) = publish_target_branch(&fixture, target);
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let plan = commits.plan_merge(target, source).expect("plan");
    assert_eq!(plan.conflicts().len(), 5);
    let resolutions = full_resolutions(&plan, &fixture);
    let objects_before = fixture.versions.objects().object_count();
    let segment_bytes_before = fs::metadata(fixture.root.join("s00000001.vfsg"))
        .expect("payload segment")
        .len();
    let names_before = fixture.versions.list_versions().expect("names").len();

    let outcome = branches
        .publish_merge(&name, &plan, &resolutions)
        .expect("publish merge");
    let MergePublicationOutcome::Published {
        commit_id,
        manifest_id,
    } = outcome
    else {
        panic!("distinct heads must publish explicit merge commit")
    };
    let commit = commits.get(commit_id).expect("merge commit");
    assert_eq!(commit.parents(), &[target, source]);
    assert_eq!(branches.get_branch(&name).expect("head"), commit_id);
    assert_eq!(fixture.versions.objects().object_count(), objects_before);
    assert_eq!(
        fs::metadata(fixture.root.join("s00000001.vfsg"))
            .expect("same payload segment")
            .len(),
        segment_bytes_before
    );
    assert_eq!(
        fixture.versions.list_versions().expect("names").len(),
        names_before
    );
    assert_eq!(
        fixture
            .versions
            .get_manifest_by_id(manifest_id)
            .expect("published result manifest")
            .records()
            .iter()
            .map(|record| record.id)
            .collect::<Vec<_>>(),
        [10, 20, 30, 40, 60, 70]
    );
    let hits = commits
        .search_commit(commit_id, &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 20)
        .expect("historical exact search");
    assert_eq!(hits.len(), 6);
    assert_eq!(
        commits.reachable_history(commit_id).expect("history").len(),
        4
    );
    #[cfg(feature = "turbovec")]
    {
        use vectorforge::turbovec::{TurboVecConfig, TurboVecIndex};
        let prepared = commits.prepare_commit(commit_id).expect("prepared merge");
        let index = TurboVecIndex::build(&prepared).expect("accelerated index");
        let accelerated = index
            .search(
                &prepared,
                &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                6,
                TurboVecConfig::standard(),
            )
            .expect("accelerated historical search");
        assert_eq!(accelerated.hits.len(), hits.len());
        assert!(
            accelerated
                .hits
                .iter()
                .zip(&hits)
                .all(|(actual, expected)| actual.id == expected.id
                    && actual.score.to_bits() == expected.score.to_bits())
        );
    }
}

#[test]
fn conflict_free_and_identical_head_merges_have_explicit_outcomes() {
    let fixture = fixture("no-conflicts");
    let base = publish_snapshot(
        &fixture.versions,
        "base",
        &[(1, fixture.a), (2, fixture.a)],
        &[],
    );
    let target = publish_snapshot(
        &fixture.versions,
        "target",
        &[(1, fixture.b), (2, fixture.a)],
        &[base],
    );
    let source = publish_snapshot(
        &fixture.versions,
        "source",
        &[(1, fixture.a), (2, fixture.c)],
        &[base],
    );
    let (branches, name) = publish_target_branch(&fixture, target);
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let plan = commits.plan_merge(target, source).expect("plan");
    assert!(plan.conflicts().is_empty());
    let published = branches
        .publish_merge(&name, &plan, &[])
        .expect("publish conflict-free merge");
    assert!(matches!(
        published,
        MergePublicationOutcome::Published { .. }
    ));

    let current = branches.get_branch(&name).expect("current");
    let same_plan = commits.plan_merge(current, current).expect("same plan");
    let before = commit_count(&fixture.root);
    assert_eq!(
        branches
            .publish_merge(&name, &same_plan, &[])
            .expect("same-head no-op"),
        MergePublicationOutcome::AlreadySameHead { commit_id: current }
    );
    assert_eq!(commit_count(&fixture.root), before);
}

#[test]
fn missing_duplicate_unrelated_and_invalid_resolutions_are_rejected() {
    let fixture = fixture("bad-resolutions");
    let (_base, target, source) = graph(&fixture);
    let (branches, name) = publish_target_branch(&fixture, target);
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let plan = commits.plan_merge(target, source).expect("plan");
    let all = full_resolutions(&plan, &fixture);

    assert!(matches!(
        branches.publish_merge(&name, &plan, &all[..all.len() - 1]),
        Err(MergePublicationError::MissingResolution(60))
    ));
    let mut duplicate = all.clone();
    duplicate.push(all[0].clone());
    assert!(matches!(
        branches.publish_merge(&name, &plan, &duplicate),
        Err(MergePublicationError::DuplicateResolution(10))
    ));
    let mut stale = all.clone();
    stale[0] = MergeResolution::new(
        commits
            .plan_merge(source, target)
            .expect("other inputs")
            .inputs(),
        *plan.conflicts().first().expect("conflict"),
        MergeResolutionChoice::UseBase,
    );
    assert!(matches!(
        branches.publish_merge(&name, &plan, &stale),
        Err(MergePublicationError::StaleResolutionInputs)
    ));
    let mut invalid = all.clone();
    invalid[3] = MergeResolution::new(
        plan.inputs(),
        plan.conflicts()[3],
        MergeResolutionChoice::UseBase,
    );
    assert!(matches!(
        branches.publish_merge(&name, &plan, &invalid),
        Err(MergePublicationError::InvalidResolution(50))
    ));
}

#[test]
fn explicit_missing_content_id_is_rejected_before_branch_advance() {
    let fixture = fixture("missing-content");
    let (_base, target, source) = graph(&fixture);
    let (branches, name) = publish_target_branch(&fixture, target);
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let plan = commits.plan_merge(target, source).expect("plan");
    let mut resolutions = full_resolutions(&plan, &fixture);
    resolutions[4] = MergeResolution::new(
        plan.inputs(),
        plan.conflicts()[4],
        MergeResolutionChoice::UseContentId(
            ContentId::from_components(&[6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                .expect("unpublished payload ID"),
        ),
    );
    let before = branches.get_branch(&name).expect("old head");
    assert!(matches!(
        branches.publish_merge(&name, &plan, &resolutions),
        Err(MergePublicationError::Commit(CommitError::MissingPayload(
            _
        )))
    ));
    assert_eq!(branches.get_branch(&name).expect("unchanged head"), before);
}

#[test]
fn stale_target_is_rejected_and_source_commit_remains_pinned() {
    let fixture = fixture("stale-pinned");
    let (base, target, source) = graph(&fixture);
    let (branches, name) = publish_target_branch(&fixture, target);
    let source_name = BranchName::new("source").expect("source branch");
    branches
        .create_branch(source_name.clone(), source)
        .expect("source ref");
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let plan = commits.plan_merge(target, source).expect("plan");
    let resolutions = full_resolutions(&plan, &fixture);

    let moved_source = publish_snapshot(
        &fixture.versions,
        "source-moved",
        &[(90, fixture.e)],
        &[source],
    );
    branches
        .advance_branch(&source_name, source, moved_source)
        .expect("move source ref");
    let outcome = branches
        .publish_merge(&name, &plan, &resolutions)
        .expect("pinned source merge");
    let MergePublicationOutcome::Published { commit_id, .. } = outcome else {
        panic!("expected merge")
    };
    assert_eq!(
        commits.get(commit_id).expect("merge").parents(),
        &[target, source]
    );
    assert_eq!(
        commits.common_ancestor(target, source).expect("base"),
        Some(base)
    );

    let new_target = branches.get_branch(&name).expect("new target");
    let stale_plan = commits
        .plan_merge(target, moved_source)
        .expect("stale plan");
    assert!(matches!(
        branches.publish_merge(&name, &stale_plan, &[]),
        Err(MergePublicationError::Branch(
            vectorforge::BranchError::StaleReference { .. }
        ))
    ));
    assert_eq!(
        branches.get_branch(&name).expect("still new target"),
        new_target
    );
}

#[test]
fn ancestor_descendant_inputs_keep_explicit_two_parent_semantics() {
    let fixture = fixture("ancestor-descendant");
    let base = publish_snapshot(&fixture.versions, "base", &[(1, fixture.a)], &[]);
    let descendant = publish_snapshot(&fixture.versions, "descendant", &[(1, fixture.b)], &[base]);
    let (branches, name) = publish_target_branch(&fixture, base);
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let plan = commits.plan_merge(base, descendant).expect("plan");
    let MergePublicationOutcome::Published { commit_id, .. } = branches
        .publish_merge(&name, &plan, &[])
        .expect("explicit merge")
    else {
        panic!("distinct ancestor heads publish a merge commit")
    };
    assert_eq!(
        commits.get(commit_id).expect("merge").parents(),
        &[base, descendant]
    );
}

#[test]
fn unrelated_histories_are_rejected_without_publication() {
    let fixture = fixture("unrelated");
    let target = publish_snapshot(&fixture.versions, "target", &[(1, fixture.a)], &[]);
    let source = publish_snapshot(&fixture.versions, "source", &[(2, fixture.b)], &[]);
    let (branches, name) = publish_target_branch(&fixture, target);
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let before = commit_count(&fixture.root);
    assert!(matches!(
        commits.plan_merge(target, source),
        Err(MergePlanError::UnrelatedHistories)
    ));
    assert_eq!(branches.get_branch(&name).expect("head"), target);
    assert_eq!(commit_count(&fixture.root), before);
}

#[test]
fn concurrent_merge_and_branch_advance_cannot_lose_an_update() {
    let fixture = fixture("concurrent-advance");
    let (_base, target, source) = graph(&fixture);
    let (branches, name) = publish_target_branch(&fixture, target);
    let commits = CommitStore::open(&fixture.versions).expect("commits");
    let plan = commits.plan_merge(target, source).expect("plan");
    let resolutions = full_resolutions(&plan, &fixture);
    let fallback = publish_snapshot(&fixture.versions, "fallback", &[(99, fixture.e)], &[target]);
    let barrier = Arc::new(Barrier::new(2));

    let merge_barrier = Arc::clone(&barrier);
    let merge_name = name.clone();
    let merge = std::thread::scope(|scope| {
        let branch_ref = &branches;
        let plan_ref = &plan;
        let resolutions_ref = &resolutions;
        let handle = scope.spawn(move || {
            merge_barrier.wait();
            branch_ref.publish_merge(&merge_name, plan_ref, resolutions_ref)
        });
        let advance_barrier = Arc::clone(&barrier);
        let advance_name = name.clone();
        let branch_ref = &branches;
        let advance = scope.spawn(move || {
            advance_barrier.wait();
            branch_ref.advance_branch(&advance_name, target, fallback)
        });
        (
            handle.join().expect("merge thread"),
            advance.join().expect("advance thread"),
        )
    });
    let final_head = branches.get_branch(&name).expect("final head");
    assert!(
        matches!(merge.0, Ok(MergePublicationOutcome::Published { commit_id, .. }) if commit_id == final_head)
            && matches!(
                merge.1,
                Err(vectorforge::BranchError::StaleReference { .. })
            )
            || matches!(
                merge.0,
                Err(MergePublicationError::Branch(
                    vectorforge::BranchError::StaleReference { .. }
                ))
            ) && merge.1.is_ok()
                && final_head == fallback
    );
}
