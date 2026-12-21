# Commit-addressed access and ancestry

Issue #6 adds read-only access to immutable V2 commits. It does not add a storage format or mutate branch references.

## Commit-addressed datasets

`CommitStore::manifest_for_commit` loads the requested commit record and finds its immutable V1 manifest by `ManifestId`. Manifest files remain under their existing named-version paths; no temporary version name is created. A missing commit and missing manifest have distinct typed errors.

`CommitStore::prepare_commit` validates the requested commit's complete reachable history, resolves each distinct manifest and verifies canonical payloads. It returns an owned `Collection` for the requested commit that can be reused across queries. Missing object identities and missing segment files have typed payload errors; malformed records and damaged segments remain integrity errors.

`CommitStore::search_commit` is a convenience exact-search operation and prepares the collection for that call. Repeated searches should call `prepare_commit` once and search the returned collection. Search preserves the existing `f64` scores and deterministic hit ordering. Existing V1 named-version APIs are unchanged.

Manifest lookup scans the sorted list of named V1 versions and decodes manifests until the requested identity is found. Its work is proportional to the number and encoded bytes of named manifests. Preparing a commit validates its reachable commit graph and resolves each distinct manifest/payload closure; it has no persistent cache. Repeated searches on the returned collection avoid this storage work.

A per-collection `TurboVecIndex` can be built from the prepared collection and used with existing explicit search policies, including Exact, which retains exact `f64` reranking. Shared-generation historical indexes remain keyed to named-version membership and are not silently mapped to CommitIds. No new compressed algorithm or membership format is introduced.

## Ancestry semantics

A commit is its own ancestor. `parents` returns the stored parent list in canonical record order. `is_ancestor(a, d)` returns true exactly when `a` is reachable from `d`, including `a == d`. `reachable_history(head)` returns a deterministic depth-first preorder: the head first, then parents in their stored order, with each commit emitted once.

`common_ancestor(left, right)` returns `Ok(None)` for unrelated roots and `Ok(Some(id))` for one best common ancestor. A best common ancestor is a common ancestor that is not an ancestor of another common ancestor. If multiple incomparable best bases exist, the method returns typed `CommitError::AmbiguousBase` with candidate IDs sorted by CommitId. It never selects one arbitrarily. Missing head commits, missing parents, corrupt records, and invalid ancestry return their respective errors rather than an unrelated-history result.

## Traversal and resources

Operations load the union of reachable commit records once per operation. The graph walk is iterative and uses three-state cycle detection. `reachable_history`, ancestor-set construction, and best-base filtering are O(V + E), excluding sorted candidate/output ordering; memory is O(V + E). `V` is the number of unique reachable commits and `E` the number of parent edges. Commit decoding already caps each record at 1 MiB and each commit at 1,024 parents. Traversal containers use fallible reservation and return a typed resource error on allocation failure; there is no arbitrary global history-count cap.

No ancestry index, generation cache, or extra on-disk format is introduced. Cycle checks remain defensive; valid CommitIds bind canonical parent bytes, so creating a valid cycle would require a hash fixed point or collision.

## Scope boundary

Branch advancement does not modify any commit or its parent list. Rollback mutation, three-way merge, virtual-base synthesis, forced reference updates, deletion, and garbage collection remain excluded. Criss-cross histories return `AmbiguousBase`; recursive merge planning is not attempted.
