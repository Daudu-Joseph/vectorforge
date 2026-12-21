# VectorForge v0.1

Status: **partly implemented.** Scoring, in-memory insert, and exact in-memory search exist. Persistence and versions do not.

This file replaces the earlier proposal. Accumulation is `f64`. The spec is the acceptance document for that later work.

## Problem

Nearest neighbours must have a definition before an approximate index can be judged. The definition is a full scan with a written numeric policy.

## Functional requirements

- One in-memory collection, one fixed dimension, one metric, one thread.
- The collection owns a row-major `Vec<f32>` and a map from `u64` id to row.
- Insert copies from `&[f32]`. The caller's buffer stays theirs.
- Search returns up to k hits. A hit is an id and an `f64` score.
- Metrics, chosen at construction:
  - Dot product. Higher is nearer.
  - Cosine similarity. Higher is nearer.
  - Squared Euclidean distance. Lower is nearer.
- Top-k is a full score list, sorted by the metric's direction, then by id ascending. Ties in score, including +0 and -0, use the id.
- Failed insert changes nothing.

## Non-goals

HNSW, content hashes, deduplication, versions, files, filters, HTTP, Python, GPU, quantisation, threads, and any crate beyond the standard library.

## Precision

Storage is `f32`. Before a multiply or a subtract, both operands convert to `f64`. Sums stay in `f64`. The score is `f64`. This is the reference. It is not infinite precision. A later `f32` or SIMD path must be ranked against this scan on the same inputs.

Cosine divides the `f64` dot product by the two `f64` norms. A norm of zero is an error, not a score.

## Validation

Check in this order. Stop at the first error.

**Construct.** Dimension zero is `ZeroDimension`.

**Insert.**

1. `DimensionMismatch` if the slice length is not the collection dimension.
2. `NonFinite` if any component is NaN or an infinity.
3. `ZeroNorm` if the metric is cosine and the `f64` norm is zero.
4. `DuplicateId` if the id is already present.
5. Refuse the insert if `len * dimension` would overflow `usize`, or if the matrix cannot grow. The collection is unchanged.

**Search.**

1. `EmptyK` if k is zero.
2. `DimensionMismatch`, then `NonFinite`, then cosine `ZeroNorm`, using the same rules as insert.
3. If the collection is empty and the query passed those checks, return no hits.
4. If k is greater than the number of rows, return every row.

Negative dot products and negative cosines are valid scores. A zero vector is valid for dot product and squared L2.

+0 and -0 are equal scores. They are not a reason to reject a vector.

## Errors

Recoverable errors are the variants named above. They are `Result` values. A broken internal invariant, such as the matrix length not divisible by the dimension, may panic. That panic is a bug, not an input error. Do not add variants for delete, files, or filters.

## Complexity

Insert is O(d) arithmetic plus map and allocation work. Search is O(n d) arithmetic and O(n log n) for the sort. Extra memory for a search is one score per row. These are expectations, not measured times.

## Public API

`Collection::new`, `insert`, `search`, `len`, `is_empty`, `dimension`, and `metric` are compiled. Search scores every stored row in memory. It does not persist.

```rust
pub enum Metric { Dot, Cosine, SquaredEuclidean }
pub struct Collection { /* private */ }
pub struct Hit { pub id: u64, pub score: f64 }
pub enum Error { /* the variants above */ }

impl Collection {
    pub fn new(dimension: usize, metric: Metric) -> Result<Self, Error>;
    pub fn insert(&mut self, id: u64, vector: &[f32]) -> Result<(), Error>;
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<Hit>, Error>;
    pub fn dimension(&self) -> usize;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
}
```

`Collection` owns stored floats. `insert` borrows the caller's slice and copies. `search` borrows `self` because it does not change rows.

## Acceptance

A later phase implements this API in the `vectorforge` crate with no extra dependencies. Tests, not the implementation, compute expected scores for short vectors. Required cases are listed in the tickets under `.scratch/milestone-01/issues/`. The package is not accepted as a database until those tests exist and pass.
