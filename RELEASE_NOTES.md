# VectorForge v0.1.0 (experimental)

This release provides an experimental Rust vector database library with exact
search, durable collection files, content-addressed storage, immutable named
versions, historical exact search, HNSW compatibility, and an optional
TurboVec-derived accelerated path with exact `f64` reranking.

## Included capabilities

- Exact vector search with deterministic logical-ID tie ordering.
- Durable collection and versioned storage APIs.
- Explicit approximate-search policies and rebuildable derived indexes.
- Research documentation, reproduction instructions, benchmark evidence, and
  known limitations.

## Experimental limitations

- The package is not a finished production database.
- Accelerated search has documented metric, dimension, candidate-recall, and
  hardware constraints; exact reranking cannot recover candidates omitted by
  the compressed search stage.
- Benchmark results are workload- and machine-specific and do not establish
  cross-vendor performance or universal recall.
- Directory-entry durability and power-loss guarantees vary by platform.
- HNSW remains available for compatibility and research; it is not the active
  optimization direction.

See `docs/known-limitations.md`, `BENCHMARKS.md`, and `docs/VALIDATION.md` for
current details and evidence.
