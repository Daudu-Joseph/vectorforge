# Exact search is the oracle, and it accumulates in f64

The first milestone defines nearest neighbours by a full scan. Vectors are stored as `f32`, which is what typical embedding models emit. Each multiply and subtract widens its operands to `f64` before the arithmetic. Casting an `f32` result to `f64` afterwards was rejected because the rounding has already happened. A later SIMD or `f32` kernel is accepted only when its ranking is checked against this scan. The scan is still finite precision. It is not real-number arithmetic, and it is not intended to be the fastest available scan.

Squared Euclidean distance is the L2 metric in v0.1 because the square root does not change neighbour order and is extra work. The square root of a finite, nonnegative `f64` does not overflow. Dot product and cosine stay similarities: higher is nearer. A collection has one metric for its whole life so a score has one meaning.
