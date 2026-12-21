# Experiment index

The original 55 research files remain the detailed record. This index groups them by topic and identifies the primary source for each subject. Negative results remain part of the record; inclusion does not imply that a prototype became part of the library.

## Foundations and storage

| Subject | Source notes |
| --- | --- |
| Vector mathematics and exact baseline | [`algorithms`](docs/research/algorithms.md), [`exact-scan-baseline`](docs/research/exact-scan-baseline.md), [`v0.1 specification`](docs/specs/vectorforge-v0.1-draft.md) |
| Durable collection file and recovery | [`collection-file`](docs/specs/collection-file.md), [`persistence-recovery`](docs/specs/persistence-recovery.md) |
| Content identity and packed deduplication | [`content-identity-v1`](docs/specs/content-identity-v1.md), [`packed-collection-v1`](docs/specs/packed-collection-v1.md), [`packed-storage-benchmark`](docs/research/packed-storage-benchmark.md) |
| Immutable segments, manifests, named versions | [`versioned-storage`](docs/research/versioned-storage.md), [`milestone 04`](docs/research/milestone-04-versioned-collections.md), [`object-segment-v1`](docs/specs/object-segment-v1.md), [`collection-manifest-v1`](docs/specs/collection-manifest-v1.md), [`named-versions-v1`](docs/specs/named-versions-v1.md) |
| Historical exact search and direct retrieval | [`milestone 05`](docs/research/milestone-05-historical-search.md), [`ticket 16`](docs/research/ticket-16-direct-object-retrieval.md), [`ticket 17`](docs/research/ticket-17-historical-search-benchmarks.md), [`historical results`](docs/research/historical-retrieval-benchmark-results.md) |
| Cross-version storage and manifest accounting | [`cross-version benchmark`](docs/research/cross-version-storage-benchmark.md), [`cross-version results`](docs/research/cross-version-storage-results.md), [`manifest accounting`](docs/research/manifest-storage-accounting.md) |

## HNSW and the change in search direction

| Subject | Source notes |
| --- | --- |
| HNSW distance, graph layout, and construction | [`milestone 06`](docs/research/milestone-06-hnsw.md), [`HNSW search`](docs/research/hnsw-approximate-search.md), [`graph layout`](docs/research/hnsw-graph-layout.md), [`graph construction`](docs/research/hnsw-graph-construction.md) |
| HNSW implementation tickets | [`ticket 19`](docs/research/ticket-19-hnsw-graph.md), [`ticket 20`](docs/research/ticket-20-hnsw-construction.md), [`ticket 21`](docs/research/ticket-21-hnsw-search.md), [`ticket 22`](docs/research/ticket-22-hnsw-benchmark.md), [`ticket 24 graph phase 3`](docs/research/ticket-24-hnsw-phase3.md), [`ticket 24 phase 5B`](docs/research/ticket-24-hnsw-phase5b.md) |
| HNSW performance, connectivity, and limits | [`HNSW results`](docs/research/hnsw-performance-benchmark-results.md), [`ticket 24 connectivity`](docs/research/ticket-24-hnsw-connectivity.md), [`HNSW fix branch evidence`](docs/research/ticket-24-hnsw-reference.md) |

## Compressed search research

| Phase | Source notes and result |
| --- | --- |
| TurboQuant/TurboVec investigation | [`Phase 7A`](docs/research/advanced-search-phase7a.md), [`Phase 7B`](docs/research/advanced-search-phase7b.md) |
| SIMD scorers and safety boundaries | [`Phase 7C`](docs/research/advanced-search-phase7c.md), [`Phase 7C safety`](docs/research/simd-safety-phase7c.md), [`Phase 7D`](docs/research/advanced-search-phase7d.md), [`Phase 7D safety`](docs/research/simd-safety-phase7d.md) |
| Mixed precision and selective exact search | [`Phase 7E`](docs/research/advanced-search-phase7e.md), [`Phase 7E safety`](docs/research/simd-safety-phase7e.md), [`Phase 7F`](docs/research/advanced-search-phase7f.md), [`Phase 7F safety`](docs/research/simd-safety-phase7f.md), [`embedding provenance`](docs/research/phase7f-embedding-provenance.md) |
| Candidate generation and collector experiments | [`Phase 7G`](docs/research/advanced-search-phase7g.md), [`Phase 7G-R correction`](docs/research/advanced-search-phase7g-r.md), [`Phase 7G-R cloud`](docs/research/advanced-search-phase7g-r-cloud.md), [`record-table follow-up`](docs/research/record-table-limit-follow-up.md) |
| Later architecture, dataset, and recovery checkpoints | [`Phase 7H`](docs/research/advanced-search-phase7h.md), [`Phase 7I`](docs/research/advanced-search-phase7i.md), [`Phase 7J`](docs/research/advanced-search-phase7j.md), [`Phase 7J recovery`](docs/research/advanced-search-phase7j-recovery.md), [`Phase 7 consolidation`](docs/research/advanced-search-phase7-consolidation.md) |
| Production boundary and resolution | [`public-alpha integration`](docs/research/public-alpha-integration.md), [`public-alpha resolution`](docs/research/public-alpha-resolution.md), [`SIMD safety review`](docs/simd-safety-public-alpha.md) |
| Retired native compressed search | [`native compressed-search archive`](docs/research/native-compressed-search.md) |

## Search architecture and integration tickets

| Subject | Source notes |
| --- | --- |
| Incremental indexes and performance phases | [`ticket 23`](docs/research/ticket-23-incremental-index-foundations.md), [`Phase 6`](docs/research/ticket-24-search-performance-phase6.md), [`Phase 7`](docs/research/ticket-24-search-performance-phase7.md), [`Phase 8`](docs/research/ticket-24-search-performance-phase8.md) |
| Benchmark method, landscape, and differentiation | [`benchmark methodology`](docs/research/benchmark-methodology.md), [`database landscape`](docs/research/vector-database-landscape.md), [`differentiation`](docs/research/differentiation.md) |

The repository inventory contained 55 research documents before this index was added. All 55 source notes are linked above; the ADR collection is indexed separately in [`docs/adr/README.md`](docs/adr/README.md).
