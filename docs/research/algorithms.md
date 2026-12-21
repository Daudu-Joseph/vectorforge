# Algorithms

Draft notes for VectorForge. Complexity is the textbook bound. It is not a measured time on this PC. “Now” means milestone 01. “Later” means a later milestone after the exact engine exists.

## Distances

**Dot product.** Sum of component products. Time O(d), extra memory O(1). It is what cosine and many ANN kernels reduce to after normalisation. Now, as a function and as a search metric.

**Cosine similarity.** Dot product divided by both lengths. Range is -1 to 1 for ordinary vectors. A zero-length vector has no direction, so the value is undefined. Pre-normalising to unit length turns cosine into a dot product. Now.

**Euclidean distance.** Square root of the sum of squared differences. The square root does not change which neighbour is nearer, and it is extra work. The square root of a finite, nonnegative value does not overflow. **Squared Euclidean** skips the root. Proposal: store and return squared L2 in v0.1, and name it that way so callers do not treat it as the geometric distance. Now.

**Normalisation.** Divide by the L2 norm. Useful before cosine search. It is a transform, not a second copy of the index unless later measurements justify caching it. The mathematics can be tested independently.

**Numeric precision.** Embeddings from typical models are `f32`. A dot product of a long vector adds many small terms. The approved v0.1 oracle stores `f32` and accumulates in `f64`: each operand is widened before multiply or subtract. Casting an `f32` result to `f64` afterwards does not recover the lost bits. This oracle is finite precision, not exact real arithmetic. A later `f32` or SIMD kernel must be compared with it. FAISS has shown that a fused multiply-add can change the last bits without changing recall on their sets. Bit-identical scores against FAISS are not a goal.

**Non-finite values.** NaN compares false with everything, so a NaN score breaks ordering. Infinity dominates a sum. Proposal: reject NaN and infinity on insert.

## Exact search

Scan every stored vector, score it, keep the best k. Time O(n d) for the scores. This is the definition of correct neighbours for a metric. Every approximate index is judged against it. PostgreSQL without an index is the same idea: read the rows. pgvector’s sequential scan is this algorithm inside Postgres. Now.

**Top-k.** After scores exist, keep the k best. A full sort is O(n log n). A bounded heap is O(n log k). For tests and for n up to a few tens of thousands, both are lost in the O(n d) scan. Proposal for v0.1: score into a list and sort by (score, id). That is the smallest code that makes ties deterministic. A heap is an optimisation to measure later, not a requirement for correctness.

**Ties.** If two vectors share a score, order by identifier ascending. That makes tests stable. Proposal.

**Empty collection.** Return no hits. **k = 0** is an error. **k larger than n** returns n hits. Proposal.

## Approximate indexes

**HNSW.** A stack of graphs. Search starts at the top layer and descends. Insert walks the same way and links the new node to nearby nodes. Parameters `M` and `ef` trade memory and recall against latency. Search is sublinear in practice on many datasets and is not a proven O(log n) for every input. Deletes are the weak point: libraries mark nodes dead and still store them until a rebuild. Later, milestone 02, and only after exact search can score recall.

**IVF.** Cluster the set, search only the nearest clusters. Build cost includes k-means. Recall depends on how many clusters you probe. FAISS and pgvector IVFFlat use this. Later, if HNSW is a poor fit. Not now.

**Product quantisation.** Split the vector into subspaces and replace each piece by a codebook id. Memory drops sharply. Distances become approximate. Training needs data. Later, only if a measured index does not fit in RAM.

**Scalar quantisation.** Store `int8` instead of `f32`, often with a scale. About 4x less vector memory, with recall loss that must be measured. Later.

**Disk ANN.** Graph on disk, a small RAM working set. Relevant around or beyond a billion vectors, or when the graph does not fit. The measured 16 GB development system can hold exact `f32` data well past one million moderate-dimension vectors. Later, if ever.

## Systems mechanisms

**Contiguous layout.** One `f32` array, row-major, dimension times index. A scan reads sequential cache lines. A `Vec` per vector scatters those reads. Proposal: one array in v0.1. Identifiers live in a parallel array or a map from id to row.

**SIMD and AVX2.** This CPU has AVX2 and FMA, from the Phase 01 inventory. That lets one instruction operate on several `f32` lanes. It does not change the algorithm. Hand-written SIMD waits until a profile shows the distance loop is the limit. Not in v0.1.

**Threads.** Eight logical processors, four cores. Exact search can split the scan. Shared mutable inserts need a rule. Concurrency is milestone 06. v0.1 stays single-threaded so tests have one order.

**Memory map, WAL, crash recovery.** A process crash in v0.1 loses the in-memory collection. That is acceptable only because v0.1 is a library with no durability claim. A WAL (the same idea as Postgres) belongs with the first persistent format, milestone 04. Write the record, flush, then apply. Recovery replays a torn tail or discards it. Do not add a file format early.

**Incremental maintenance.** HNSW can insert without a full rebuild. A high rate of replacement, which code indexes do when a file changes, may still be cheaper to rebuild below some size. That is a hypothesis to measure in milestone 03 against the exact oracle on generated data. It is not a claim that current databases cannot update.
