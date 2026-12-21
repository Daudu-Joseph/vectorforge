# VectorForge

An embedded, version-controlled vector database written in Rust. VectorForge keeps
canonical vectors in content-addressed immutable storage, names historical
manifests, and optionally accelerates dot-product search with an internally
maintained TurboVec-derived index followed by exact `f64` reranking.

## Status

Version 0.1.0 provides exact in-memory search, immutable object segments and
named manifests. The default build includes an accelerated TurboVec API that
callers invoke explicitly. Exact search remains the correctness oracle, and
the canonical storage formats remain authoritative.

| Kind | What it is |
| --- | --- |
| Implemented | Dot, cosine and squared-Euclidean exact search; content-addressed object segments; immutable manifests; historical search; HNSW alternative; internally maintained TurboVec-derived candidate search with exact `f64` reranking; checksummed derived-index save/reopen/rebuild |
| Experimental limits | Accelerated search currently supports dot-product indexes whose dimension is divisible by 8. Unsupported metrics and unusable derived indexes require an explicit exact-search path. Clustered recall is workload-specific and is not a universal 99% claim |
| Canonical data | Object segments and manifests are the source of truth. Compressed indexes are rebuildable derived data and never replace canonical payloads |
| Release status | Experimental 0.1.0; final library and benchmark validation is archived on the research branch. This is not a public release or production certification |

VectorForge does not require an embedding model, a chunker, or another application. A caller supplies `f32` vectors and `u64` ids.

The exact-scan baseline is a release-build measurement on generated data. See [`exact-scan-baseline.md`](docs/research/exact-scan-baseline.md) for its runner, workload, and limitations.

## Engineering history and evidence

VectorForge addresses the anticipated growth of AI applications and the increasing role of vector retrieval in application infrastructure. It is an embeddable Rust library for application developers who need vector storage and search without maintaining an entire database engine. The project focuses on exact search, durable canonical storage, content identity, immutable versions, historical retrieval, and explicitly selected search policies.

- [Engineering history](ENGINEERING_HISTORY.md) :  project motivation, decisions, experiments, failures, and final checkpoint.
- [Architecture](ARCHITECTURE.md) :  component boundaries, score contract, formats, and search policies.
- [Benchmarks](BENCHMARKS.md) :  matched result summaries and interpretation limits.
- [Validation](docs/VALIDATION.md) :  job-level Linux, Windows, ARM64, sanitizer, Miri, and benchmark outcomes.
- [Experiment index](EXPERIMENT_INDEX.md) and [failure register](FAILURE_REGISTER.md) :  links into the complete research archive.
- The engineering history includes the branch-tip snapshot and the 123-commit inventory boundary.
- [ADRs](docs/adr/README.md), [format specifications](docs/specs/), and [licensing and attribution](docs/attribution.md).

The final benchmark data and runner evidence are preserved under [`docs/benchmarks`](docs/benchmarks/). See [`ROADMAP.md`](ROADMAP.md) for experimental-release acceptance criteria and limitations.

## Exact search example

```rust
use vectorforge::{Collection, Metric};

fn main() -> Result<(), vectorforge::Error> {
    let mut collection = Collection::new(2, Metric::Dot)?;
    collection.insert(101, &[1.0, 2.0])?;
    collection.insert(102, &[3.0, 4.0])?;
    collection.insert(103, &[5.0, 6.0])?;

    let results = collection.search(&[1.0, 1.0], 2)?;
    // 103 scores 11, then 102 scores 7.
    assert_eq!(results[0].id, 103);
    assert_eq!(results[0].score, 11.0);
    Ok(())
}
```

The same example is a documentation test on `Collection::search`. Search scores every stored row. A refused insert or a refused query returns `Result::Err` and does not change the stored rows. Insert does not write a file. `Collection::save` and `Collection::load` do. The documentation test on `save` creates a collection, saves it, drops it, loads it, and searches. A test can also kill the process during save. That is a process crash, not a power cut. See `docs/specs/collection-file.md` and `docs/specs/persistence-recovery.md`. `ContentId` hashes one vector's bits. `Collection::save_packed` stores identical bits once in a separate file format. `Collection::save` still writes version 1, one copy per record. Loading a packed file rebuilds every logical row, and search is unchanged. Measured encoded sizes for synthetic duplicates are in `docs/research/packed-storage-benchmark.md`.

## Accelerated search

The standard build enables the `turbovec` feature and the internally maintained
engine in `crates/turbovec`. It is called explicitly so approximate candidate
selection is never confused with the exact public API:

```rust,no_run
use vectorforge::{turbovec::{TurboVecConfig, TurboVecIndex}, Collection, Metric};

fn main() -> Result<(), String> {
    let mut collection = Collection::new(8, Metric::Dot).map_err(|error| format!("{error:?}"))?;
    collection
        .insert(7, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .map_err(|error| format!("{error:?}"))?;
    let index = TurboVecIndex::build(&collection)
        .map_err(|error| format!("TurboVec build failed: {error:?}"))?;
    let result = index
        .search(
            &collection,
            &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            1,
            TurboVecConfig::standard(),
        )
        .map_err(|error| format!("TurboVec search failed: {error:?}"))?;
    assert_eq!(result.hits[0].id, 7);
    Ok(())
}
```

Use `TurboVecConfig::fast()` for the measured 200-candidate setting or
`TurboVecConfig::new(n)` for another explicit budget. Call `search_exact` when
exhaustive correctness is required. `TurboVecVersionedIndex` shares compressed
content slots across the requested immutable manifests and reranks historical
hits from direct canonical payload reads. Disable the dependency with
`--no-default-features` for deployments that do not want TurboVec.

The internal engine is TurboVec 1.1.2 from revision
`c3b043b992290ff223b903046af7f6683768241c`. TurboVec is MIT-licensed upstream
work. Attribution is in `docs/attribution.md`. Search configurations and
measured recall are in `docs/search-configuration.md`. Known limitations are
in `docs/known-limitations.md`.

## License

VectorForge is licensed under Apache License 2.0. See [`LICENSE`](LICENSE).
The internally maintained TurboVec crate remains MIT-licensed and retains its
upstream copyright and revision record.

Copyright 2026 Joseph Daudu.

Project SPDX identifier: `Apache-2.0`.

## Build

Rust stable is enough. From this directory:

```text
cargo fmt -p vectorforge -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
cargo build --locked
```

`cargo test` checks the exact scan in this crate. It is not a performance result. There is no required drive letter, editor, or extra service.
