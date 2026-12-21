# Milestone 06 proposal: conventional HNSW

The lower-is-better cost is in the crate. No graph is implemented. Milestone 06 builds one in-memory HNSW index for one prepared collection and judges it with `Collection::search`. Milestone 07 is incremental maintenance. Milestone 08 is shared historical indexes. Those two are not part of the first graph.

## Sources and licensing

The algorithm is Hierarchical Navigable Small World graphs, described by Yu. A. Malkov and D. A. Yashunin in ["Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs"](https://ieeexplore.ieee.org/abstract/document/8594636/), also available as [arXiv:1603.09320](https://arxiv.org/abs/1603.09320), IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 42, no. 4, pp. 824–836, 2020 (DOI 10.1109/TPAMI.2018.2889473; the DOI year is the 2018 early-access date).

The IEEE text is copyrighted. Do not copy its figures, tables, or pseudocode into this repository. Implementations should use original code and explanatory text.

hnswlib (nmslib) is Apache-2.0. FAISS HNSW is MIT. USearch is Apache-2.0. None of that source is an input to VectorForge. Do not vendor those trees, and do not add one of them as a dependency. The first graph uses the standard library only. `unsafe` is not part of this proposal.

## What the first index is

One collection, already loaded. The graph is rebuilt from that matrix. It is not stored in a segment, it is not shared across named versions, and it is not updated when a later version is published. Dropping the collection drops the graph.

`Collection::search` remains the oracle: same metric, same `f64` scores, same smaller-id tie break. Recall is the overlap of the graph's top k with that scan. A graph that returns different scores for the same id is wrong even when the ids match. Rescoring the visited ids with the existing scorer is how the returned `Hit` values stay on the oracle's scale. Rescoring cannot invent an id the search never visited.

## Nodes and layers

A node is one stored vector. Its public identity is the logical id. The builder inserts in ascending logical-id order so the same collection produces the same graph.

Every node sits on layer 0. A node also sits on layers `1..=level`, where `level` is drawn from a geometric distribution: `floor(-ln(U) * mL)` with `mL = 1 / ln(M)` and `U` from a seeded generator in `(0, 1]`. The same seed and the same ids produce the same levels. Layer 0 is the only layer that must contain every vector.

The entry point is the node with the highest level. If several share that level, the smallest logical id wins.

## Links

`M` is the maximum number of neighbours on every layer above 0. Layer 0 uses `2M`. A neighbour list never grows past that cap. Lists are stored in a stable order: nearer under the graph distance, then smaller logical id.

While inserting a node, the builder searches from the entry point down to the node's level and collects candidates with beam width `efConstruction`. It then keeps up to the degree cap. The first policy follows the paper's diversity rule: walk candidates from nearest to farthest; keep a candidate when it is closer to the new node than to any neighbour already kept; if the list is still short, fill from the remaining nearest candidates. A later ticket can measure this rule against "keep the nearest M" on the same collection. Do not tune `M` or `efConstruction` against an external leaderboard.

`efSearch` is the layer-0 beam at query time. It must be at least `k`. Larger `efSearch` visits more nodes and can raise recall. It does not change the graph.

## Search

Start at the entry point on the top layer. On each layer above 0, walk to the neighbour that is nearer to the query until no neighbour is nearer. On layer 0, keep a candidate beam of width `efSearch`. Then score only those candidate rows, with `score_pair`, and order them with `cmp_nearer`. Calling `Collection::search` on the whole collection would scan every vector and throw away the point of the graph. `Collection::search` stays the recall oracle. It is not the rescoring step.

## Metrics

The graph stores a distance on which smaller is nearer.

| Collection metric | Graph distance | Final hit score |
| --- | --- | --- |
| `SquaredEuclidean` | the existing squared distance | that distance, in `f64` |
| `Dot` | the negation of the dot product | the dot product, in `f64` |
| `Cosine` | the negation of the cosine | the cosine, in `f64` |

Cosine does not get a second, normalised copy of the matrix in the first tickets. A zero-norm row is already rejected on insert. A later ticket can measure a unit-length cache. That cache is an optimisation, not a new metric.

## What to measure, after the code exists

Recall@k is `|exact top-k ∩ graph top-k| / k` on the logical ids. Report it beside build time, one-query latency, and the bytes in the adjacency lists. The vector matrix is already in the collection; do not count it again as graph memory. A sampled working set is not a peak. No timing and no recall threshold goes into GitHub Actions.

Synthetic sets are enough for the first recall note. Do not claim a rate on an embedding dataset that was not run. Do not compare the graph with another project's index.

## Tickets

Each ticket is one review. None of them is an invitation to start early.

1. **Distance adapter.** `navigation_cost` and `cmp_nearer` map `Metric` to the graph distance above. Hand-built rows match `Collection::search`, including an equal score broken by the smaller id. No adjacency list yet.

2. **Levels and the empty graph.** `GraphLayout` assigns seeded levels, puts every node on layer 0, and picks the planned entry by the highest level then the smallest logical id. Neighbour lists are empty. Still no search.

3. **Build.** `HnswIndex::build` inserts in row order with `M >= 2`, layer-0 capacity `2M`, upper capacity `M`, and `efConstruction >= M`. The new node selects `M` neighbours. Reciprocal links may prune back to the capacity. Two builds match. A failed build drops the private graph. Still no query.

4. **Query.** `HnswIndex::search` walks from the active entry, keeps one node on each upper layer, and keeps `efSearch` candidates on layer 0. `efSearch` must be at least `min(k, len)` and at most 4096. A short walk returns fewer hits. It does not call `Collection::search`. Returned scores are the public metric scores.

5. **Recall note.** An example, not a CI gate, reports recall@10, build time, query latency, and adjacency bytes on a seeded synthetic collection. The exact scan is the only baseline. Parameters are written down. A bad recall figure is a result, not a reason to change the scorer.

## Out of scope

Incremental insert, delete, and replace. Persisting the graph. One graph for many named versions. Filters. SIMD. Product quantisation, IVF, and LSH. A cache of prepared collections. Any change to segment bytes, manifest bytes, or the public hit list of `Collection::search`.
