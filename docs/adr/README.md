# Architecture decision records

These records preserve the decisions made as VectorForge grew from one exact in-memory scan into a versioned storage library with an optional compressed candidate-search path. They are retained in their original files; this page is an index, not a replacement history.

| ADR | Decision |
| --- | --- |
| [0001](0001-exact-oracle-f64.md) | Use widened `f64` scoring as the exact search oracle |
| [0002](0002-one-crate-until-the-scan-exists.md) | Keep the initial scan in one crate before adding structure |
| [0003](0003-versioning-is-not-in-v0.1.md) | Keep versioning outside the first exact-search milestone |
| [0004](0004-collection-binary-v1.md) | Define a checked collection binary format |
| [0005](0005-rename-publication.md) | Publish files using same-directory temporary write and rename |
| [0006](0006-content-identity.md) | Use versioned canonical bytes for content identity |
| [0007](0007-packed-objects.md) | Store one copy of identical payload bits in packed collections |
| [0008](0008-immutable-segments.md) | Use immutable object segments |
| [0009](0009-collection-manifest.md) | Make manifests the membership record for a collection version |
| [0010](0010-named-versions.md) | Publish immutable named versions |
| [0011](0011-direct-object-lookup.md) | Add direct retrieval of a named object |
| [0012](0012-navigation-cost.md) | Measure the cost of navigating historical storage |
| [0013](0013-hnsw-layout.md) | Record HNSW graph layout decisions |
| [0014](0014-hnsw-construction.md) | Record HNSW construction decisions |
| [0015](0015-hnsw-search.md) | Record HNSW query and recall decisions |
| [0016](0016-internal-turbovec-engine.md) | Integrate pinned internal TurboVec behind an optional feature |
| [0017](0017-commit-identity-and-persistence.md) | Define immutable V2 commit identity and persistence |
| [0018](0018-cross-process-locking-and-reference-publication.md) | Evaluate OS-backed writer coordination and mutable reference publication |
| [0019](0019-read-only-reachability.md) | Report reachability without authorizing reclamation |
| [0020](0020-retention-and-coordination-proposal.md) | Propose retention and coordination gates for review |
| [0021](0021-online-capable-storage-lifecycle.md) | Propose immutable physical generations and one offline/online lifecycle protocol |

The later policy and derived-index boundaries are described in [`ARCHITECTURE.md`](../../ARCHITECTURE.md) and [`EXPERIMENT_INDEX.md`](../../EXPERIMENT_INDEX.md).
