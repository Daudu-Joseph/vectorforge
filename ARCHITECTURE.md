# Architecture

VectorForge is a Rust library with canonical vector data and rebuildable search structures. The exact collection, object store, manifest/version layer, and optional compressed candidate engine have distinct roles. The object store and manifests remain authoritative; an approximate index cannot replace them.

## Component map

```mermaid
flowchart TD
    App[Embedding application] --> API[vectorforge Rust API]
    API --> Exact[Collection exact scan]
    API --> Policy[Explicit SearchPolicy]
    API --> History[VersionStore / historical search]
    Policy --> Candidates[Optional TurboVec candidate index]
    Candidates --> Rerank[Exact f64 rerank of selected candidates]
    Exact --> Rows[Canonical f32 rows]
    History --> Manifest[Immutable manifest]
    Manifest --> Objects[ContentId references]
    Objects --> Segments[Immutable object segments]
    History --> Derived[Rebuildable derived indexes]
    Derived --> Candidates
    Rerank --> Rows
```

The diagram shows ownership boundaries, not an automatic routing system. Callers choose a policy. `ForgeRouter` is reserved and not implemented. `ForgeAdaptive` remains feature-gated research. The exact API and exact historical scan remain available independently of candidate search.

## Exact scoring contract

Rows are stored as `f32`. For dot product, each operand is widened before multiplication:

```text
dot(q, x) = sum_i f64(q_i) * f64(x_i)
```

Cosine uses that `f64` dot product and `f64` norms. Squared Euclidean distance uses widened subtraction before squaring:

```text
d2(q, x) = sum_i (f64(q_i) - f64(x_i))^2
```

The score direction follows the metric. Ties use logical id ascending, including signed-zero equality. Inputs are checked for dimension and finite values; cosine rejects zero norm. This is a finite-precision reference, not real arithmetic. See [`docs/specs/vectorforge-v0.1-draft.md`](docs/specs/vectorforge-v0.1-draft.md).

For a collection of `N` rows, dimension `D`, and `K` requested hits, a full score scan is O(ND); the current exact result ordering also sorts the score list. Exactness means it evaluates every row in that collection under the stated numeric contract.

## Canonical storage

`Collection` owns a row-major matrix and id-to-row map. Version 1 `VFCL` serializes each logical record. Packed `VFPK` stores one payload per unique canonical bit pattern and maps each logical id to a `u32` object ordinal. Its size is:

```text
28 + U * (32 + 4D) + N * 12
```

where `U` is the number of unique vector bit patterns. The uncompressed format is `20 + N * (8 + 4D)`. Packing can be larger when payloads are unique or dimensions are small. Loading reconstructs ordinary logical rows; packed storage does not alter search semantics.

`ContentId` is SHA-256 over versioned canonical bytes (`VFID`, format version, dimension, and little-endian `f32` bit patterns). It is not a logical id, provenance record, signature, or whole-file integrity check. Object segments hold immutable content-addressed payloads; manifests list logical ids and content ids for a version. Named versions are immutable manifest files. `VersionStore` can resolve a version and perform exact search; prepared versions keep the resolved collection in caller-owned memory. There is no automatic historical cache or approved garbage collector.

```mermaid
sequenceDiagram
    participant C as Collection
    participant O as ObjectStore
    participant M as Manifest
    participant V as VersionStore
    C->>O: put_batch(vector bit patterns)
    O-->>C: ContentIds
    C->>M: map logical id to ContentId records
    M->>V: publish immutable named version
    V->>M: resolve version
    M->>O: read and verify referenced payloads
    O-->>V: canonical vector values
    V->>V: exact historical scan or rebuild derived index
```

`ObjectStore::get` verifies the segment. Direct reads verify the requested object at its fixed offset, so damage elsewhere in that segment may not be observed by that operation. Segment hashes and manifest checks are integrity checks, not authentication. File publication uses temporary writes and same-filesystem rename/link behavior described by the format specs. Process-kill tests do not prove power-loss durability; directory sync support differs by platform.

## Search policies and derived data

The standard build enables the optional internal TurboVec 1.1.2 crate. It builds compressed candidates and the adapter reranks selected canonical vectors with `f64`. Current explicit policies are:

| Policy | Candidate behavior | Accuracy meaning |
| --- | --- | --- |
| Fast | 200 candidates | Approximate recall depends on data and query |
| Standard | 500 candidates | Approximate recall depends on data and query |
| ForgePrecision | Exhaustive compressed shortlist with caller-selected size; 3,000 is the approved high-recall default | High measured recall on stated fixtures, not a guarantee |
| ForgeExact | Scan every eligible canonical vector | Exact under the score contract |

Reranking corrects scores and ordering among candidates that arrive. It cannot recover a true neighbour omitted by compressed selection. Derived indexes are rebuildable and can be checked against canonical identity mappings. Native immutable segmented compressed search is archived research, not the production path. HNSW remains in the tree for history and compatibility.

## Concurrency, safety, and persistence boundaries

VectorForge source uses safe Rust. The vendored TurboVec-derived crate includes upstream SIMD unsafe code and needs its own review boundary. Runtime CPU capabilities do not prove a kernel was entered; report actual kernel entry only when directly observed. The final benchmark recorded CPU feature classification, not actual runtime-kernel execution.

The architecture is an embedded library, not a service. V2.1 adds immutable commits but no mutable references. ADR 0018 proposes a persistent operating-system file lock for later cross-process writers; branch references and their compare-and-swap protocol are not implemented. The repository does not establish distributed coordination, universal workload routing, GPU execution, or an automatic storage compactor. Current persistence and derived-index correctness tests are not a power-cut experiment.

## Decisions and detailed formats

The 16 ADRs are indexed in [`docs/adr/README.md`](docs/adr/README.md). Format details live under [`docs/specs`](docs/specs/). The chronology and experiment index are in [`ENGINEERING_HISTORY.md`](ENGINEERING_HISTORY.md) and [`EXPERIMENT_INDEX.md`](EXPERIMENT_INDEX.md).
