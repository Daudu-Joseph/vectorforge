# Roadmap and current status

VectorForge remains an experimental 0.1.0 library. The engineering and validation phase reached checkpoint `e6edd44a178fec19a800e55d1236e9000fbac98c` on `research/advanced-search-20261218`. That is not a merge, public repository, or public release.

## Implemented at this checkpoint

- Exact in-memory search for dot product, cosine similarity, and squared Euclidean distance, using the specified widened `f64` score contract.
- Durable single-collection files and recovery behavior described in the format specs.
- Versioned SHA-256 content identity, packed collection storage, immutable object segments, manifests, named versions, and historical exact search.
- An HNSW implementation retained for compatibility and history.
- An optional internal TurboVec-derived candidate engine, caller-selected Fast, Standard, ForgePrecision, and ForgeExact policies, exact `f64` reranking, and rebuildable derived-index persistence.
- Research harnesses for SIMD scorers, staged approximation, candidate collectors, and native planes layouts. Those experiments are not equivalent to production promotion.
- The 78-row final benchmark matrix and final library/doctest validation described in [`BENCHMARKS.md`](BENCHMARKS.md).

## Not implemented or not established

- `ForgeRouter`, automatic policy routing, a GUI, hosted database service, GPU backend, Python package, or public package publication.
- A universal recall target or performance guarantee.
- Cross-vendor consistency across a broad Intel/AMD matrix.
- Power-loss durability or a multi-writer storage protocol.
- Real-embedding coverage broad enough to represent production collections.
- A confirmed historical cause for the k=7149 parallel test failure.

## Experimental public-release acceptance criteria

An experimental public release should meet these criteria:

1. The maintainer reviews and accepts the documentation, licenses, attribution, and all archived benchmark evidence.
2. Public-facing claims stay bounded to the exact tested revisions, runners, workloads, and run modes. The k=7149 historical failure remains visible with the plausible-race explanation qualified.
3. The exact API and optional search-policy API are documented with examples taken from the validated source.
4. The final CI evidence is reproducible and historical safety/architecture runs are clearly separated from unavailable or unexecuted hardware paths.
5. The dependency and license inventory, upstream TurboVec revision, MIT license, notices, and Apache-2.0 project license remain intact.
6. The maintainer separately approves any merge, repository-visibility change, package publication, or release action.

Passing those criteria would support preparation for an experimental release. It would not certify the library as a production database.

## Possible next work after documentation review

The next actions should be chosen by the maintainer after reviewing the evidence. Likely work is documentation correction and public-release preparation, followed by explicitly scoped validation gaps if they are release blockers. There is no new algorithm or performance-research phase implied by this page. Native compressed segmentation remains retired, and HNSW is not the active optimization direction.
