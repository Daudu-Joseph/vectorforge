# Ticket 24, phase 3: construction cost and the clustered components

The default build still does not run either repair. The one-edge repair stays rejected. hnswlib is still not a Cargo dependency.

## Fairness

Release builds use rustc 1.100.1, the default release profile (`opt-level` 3, no LTO). The compiled crate enables SSE2 only. `target-cpu=native` on this machine adds AVX2 and FMA and does not speed the sequential `f64` dot: about 2.17 µs versus 2.23 µs per 768-dimensional pair. Rust will not reorder `f64` additions, so that flag was not adopted. Public `dot` still rejects non-finite input.

hnswlib 0.8.0 was compiled from the official sdist with MSVC `/O2 /EHsc /openmp`. `USE_SSE` is on for x64. `USE_AVX` is compiled only when the compiler defines `__AVX__`, which those MSVC flags do not. The reference runs call `set_num_threads(1)`. Its distance is `1.0f` minus an f32 dot. VectorForge still accumulates in `f64`.

This PC is an Intel Core i7-10510U, 4 cores, Balanced power scheme. Thermal headroom was not read. VectorForge's timed build is `HnswIndex::build`, including the final structure check. The timed query is `search` after the query has been checked once. hnswlib's timed build is `add_items` and the timed query is one `knn_query`.

An independent `f64` top-10 on four queries of the 1,000 by 768 spread set matched `Collection::search`, including scores. Strict logical-id recall and tie-aware recall were the same 196/200 on that set. They differ on the identical-vector fixture.

## Where the time goes

On the 1,000 by 768 spread graph the build evaluates 2,569,442 scores. 2,077,139 of those are pairs between two stored rows (diversity and pruning). The rest are the inserting row against a candidate, and those are cached once.

A direct loop of the public 768-dimensional dot takes about 3.6 µs. The same loop without the finite-value scan takes about 2.2 µs. The finite scan alone is about 1.6 µs. Allocating a fresh 32-neighbour buffer is about 150 ns, against 8 ns if the buffer is reused. At 125,000 expansions that allocation is tens of milliseconds, not the build.

2,569,442 times 3.6 µs is about 9.2 s. The build before the scoring change, same machine, one run, was 10.2 s. After skipping the repeated scan, three release runs were 5.55 s, 5.58 s, and 5.99 s. Scores, expansions, prunes, reach, and strict recall stayed 2,569,442, 124,999, 6,658, 1,000/1,000, and 196/200. Query medians were 2.33 ms, 2.38 ms, and 2.32 ms. The phase 2 single run of 14.7 s was a slower sample on the same machine, not a second algorithm.

hnswlib on the same exported bytes, three runs after those builds: 0.591 s, 0.487 s, and 0.545 s, recall 197/200, query median about 0.70–0.75 ms. The runs were repeated, not alternated inside one loop. VectorForge remains about ten times slower to build and about three times slower to query. The remaining gap is the `f64` chain against hnswlib's f32 SSE inner product, not a second validation pass.

## Identical vectors

Eighty copies of one vector, M=4, seed 1: layer-0 reach 10/80, any-layer 15/80, 71 nodes with in-degree zero, none with positive in-degree and still unreachable. Strict top-5 recall is 5/5 because exact search breaks ties toward the smaller logical id, and those ids are the reachable clique. Tie-aware recall is also 5/5. M=16 reaches 33/80 and strict recall stays 5/5. Seed 2 is 10/80 and 17/80. Inserting the same payloads with reversed logical ids reaches 80/80. The miss follows equal-score ordering plus pruning, and it depends on id order.

Eight groups of ten, M=4: layer-0 10/80, any-layer 40/80, 27 nodes have an incoming edge and are still unreachable. Strict recall is 20/40. Tie-aware recall is 40/40. M=16 on that fixture reaches 80/80 and strict recall is 40/40.

The during-insert one-edge repair adds 71 edges here and moves layer-0 reach from 10 to 11. The end-of-build restore adds 0 edges, because every candidate replacement has equal cost and the degree cap is full.

A future graph could keep one node per content id and fan the search hit out to every logical id of that payload. That would not collapse distinct logical records. It is not implemented.

## Clustered components

The 10,000 by 768 clustered graph, same seeds as phase 2, still has layer-0 reach 6,262 and any-layer reach 6,486, and the same 21,801,422 scores. The build was 50.6 s after the scoring change, against 77.6 s in the phase 2 sample.

Layer 0 is one weak component. It has 3,735 strong components. The largest strong component is the reachable 6,262. There are 3,734 unreachable strong components, and the largest of those has 3 nodes. 3,731 nodes have in-degree zero. 7 have positive in-degree and are still unreachable. Unreachable nodes occur in all 32 clusters. The gap is already present at 2,500 rows (2,457/2,500) and 5,000 rows (4,249/5,000).

The end-of-build restore, which only rewrites an edge when the new neighbour is strictly closer, added 85 edges, all displacements, in 380 ms. Layer-0 reach went from 6,262 to 6,279. Strict recall went from 41/100 to 42/100. It is not a fix, and `build` does not call it.

## Not solved

Headline 50,000 by 768 recall was not rerun. Construction and query are faster and still well behind hnswlib. The clustered disconnect and the identical-vector disconnect remain. Incremental indexing stays paused.
