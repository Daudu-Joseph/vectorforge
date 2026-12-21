# Read-only three-way merge planning

Issue #7 plans a merged logical snapshot from two immutable commit heads. Planning reads commit records and manifests only. It does not read vector payloads, create a manifest or commit, advance a branch, or build a search index. Issue #8 owns explicit conflict resolution and publication.

## Inputs and ancestry

`CommitStore::plan_merge(target, source)` accepts immutable commit IDs. It computes their unique best common ancestor using the Issue #6 ancestry API. Unrelated histories return a typed error. Multiple best common ancestors propagate as a typed `AmbiguousBase` outcome; no base is synthesized or selected by traversal order.

The resulting plan binds the base, target, and source IDs. `validate_inputs` rejects a different triple with `StalePlanInputs`. This checks the immutable inputs supplied by a caller; it does not observe later branch-reference changes. Issue #8 must reread and compare the target branch head under the writer lock before publication.

## Compatibility

All three manifests must have equal dimensions and metrics. Unequal values reject planning. V1 manifests contain no embedding-space identifier, so their compatibility is reported as unknown. The planner does not infer compatibility from vector values, dimensions, metrics, or `ContentId`. If future manifest formats provide identifiers, any two known unequal identifiers must reject; missing identifiers remain unknown.

## Per-ID decision table

For each logical ID, `B`, `T`, and `S` are optional ContentIds from the base, target, and source manifests. Equality is exact ContentId equality; vector similarity is not consulted.

| Base | Target | Source | Outcome |
| --- | --- | --- | --- |
| x | x | x | unchanged x |
| x | y | x | target-only change y |
| x | x | y | source-only change y |
| x | y | y | identical concurrent change y |
| x | y | z, `y != z` | conflict: modify/modify |
| absent | y | absent | target-only addition y |
| absent | absent | y | source-only addition y |
| absent | y | y | identical addition y |
| absent | y | z, `y != z` | conflict: add/add |
| x | absent | x | target-only deletion |
| x | x | absent | source-only deletion |
| x | absent | absent | identical deletion |
| x | absent | y, `y != x` | conflict: delete/modify |
| x | y, `y != x` | absent | conflict: modify/delete |

No conflict winner is inferred. Conflicts preserve the base, target, and source ContentIds, including absence, and have a stable classification. Resolved entries and conflicts are independently sorted by logical ID. Statistics count unchanged rows, additions, modifications, deletions, and conflicts.

## Algorithm and resources

V1 manifest records preserve publication row order and are not guaranteed to be sorted by logical ID. `Manifest::compare` therefore builds ordered indexes for pairwise comparisons. The three-way planner instead builds fallibly reserved vectors of references, sorts those references by unique logical ID, then performs one three-input merge scan. It avoids two intermediate pairwise change lists and does not copy vector payloads. Sorting costs O(R log R), and the scan costs O(R + U), where R is the total number of records in the three manifests and U is the number of distinct logical IDs. Memory is O(R + U) for sorted references and the returned plan. Each manifest is limited to 1,048,576 records, so U is at most 3,145,728. Planning returns a typed resource error when its fallible reservations fail. Existing manifest decoding and compatibility checks remain authoritative.

The output is an in-memory deterministic structure; this issue adds no persisted or wire encoding. Repeated planning over unchanged commit and manifest bytes yields structurally equal plans with the same sorted records and statistics.

Planning loads the unique commit ancestry once through the common-ancestor operation and reads each input manifest by identity. Manifest lookup scans existing named V1 manifests. Payload bytes are not loaded or checksum-verified during planning; publication must verify all selected ContentIds before making a branch reachable. This leaves manifest scan and planning memory costs as future measurement topics, not optimization targets in Issue #7.

## Scope and failure boundaries

Missing or corrupt commit and manifest dependencies return typed dependency errors. Payload absence or segment corruption is not discovered by this metadata-only operation; Issue #8 must validate selected payloads before publication. Planning has no persistent side effects. There is no automatic similarity merge, interpolation, averaging, virtual-base synthesis, branch update, rollback mutation, GC, or index mutation.
