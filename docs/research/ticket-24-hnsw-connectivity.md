# Ticket 24: HNSW connectivity and search quality

The default graph is unchanged. Two construction experiments stay off. This note separates what the tests measured from what is still a hypothesis.

`hnswlib` is not installed. A matched run needs an isolated environment on D: and `hnswlib` (it pulls NumPy). That install was not approved, so there is no reference-implementation number in this note.

## What the source does

Construction inserts rows in order and only follows links that already exist. The new node keeps at most `M` neighbours on every layer. After a reverse link, layer 0 may keep `2M` and every higher layer may keep `M`. Diversity keeps a candidate only when its cost to the node being linked is strictly lower than its cost to each neighbour already kept. Pruning runs that same test with the receiving node as the target, then replaces that node's list. The other end can keep a one-way edge.

Search stops a layer only when the retained set is already full and the next candidate is strictly worse. A hand chain finds the far node when the edges point toward it and `efSearch` covers the chain. The reversed chain returns the entry, not the exact nearest row, so search is not falling back to a scan. On a four-node graph, `efSearch` 2 stays on the near dead end and `efSearch` 3 accepts the worse bridge and finds the true nearest row. For that wide query, scored nodes and score evaluations are equal. A second query does not reuse the first query's cached scores.

Upper-layer descent can move the layer-0 start into a region that does not contain the true neighbour. That is the search rule, measured on a hand-built graph.

Level assignment is a discrete draw with probability `1/M` of climbing, capped at `max_level`. The paper's continuous draw has the same probabilities and different level sequences. An equal top level keeps the smaller logical id.

## Orthogonal 160-vector graph

Eight groups of 20 dot-product vectors, `M=4`, `efConstruction=8`, seed 1.

Stepping every insert: no node that was already reachable from the entry became unreachable later. No layer-0 edge that existed before an insert was the last in-edge removed by a later insert. Eleven nodes were unreachable immediately after their own insert, and each of those inserts pruned. All eleven have in-degree zero and a non-empty out-list. The first is logical id 41. Pruning rejected the new node's reverse edge 154 times. Most of those nodes kept some other reverse edge. The eleven did not.

One-hop candidate extension, bounded by `2M` extra nodes per search candidate, still reached 149/160. Recall on eight axis queries, top 5, `efSearch` 16, stayed 40/40. Construction scores rose from 8,460 to 8,835.

Restoring every rejected reverse edge, which was tried and not kept, reached 160/160 and dropped that recall from 40/40 to 35/40.

The experiment that is in the code, and off by default, adds one reverse edge only when the new node would otherwise have in-degree zero. It replaces the neighbour's furthest link if the degree cap is full. On this fixture it reached 160/160, kept recall at 40/40, and used 7,489 construction scores rather than 8,460. It is not the default, because it changes neighbour membership after the paper's prune and it has not been shown to move the 50,000-vector result.

## Small connected set

200 vectors, 32 dimensions, eight queries, top 10, `efSearch` 32, `efConstruction` 32. One run in the unit test.

| build | reached | recall@10 | construction scores | rejected back-links |
| --- | ---: | ---: | ---: | ---: |
| dot, M=8 | 200/200 | 79/80 | 74,805 | 30 |
| dot, M=16 | 200/200 | 80/80 | 185,649 | 1 |
| dot, M=32 | 200/200 | 80/80 | 455,457 | 0 |
| cosine, M=8 | 200/200 | 80/80 | 71,594 | 29 |
| squared Euclidean, M=8 | 200/200 | 80/80 | 82,878 | 106 |
| dot, M=8, one-edge repair | 200/200 | 79/80 | 74,805 | 30 |

The repair did not change the already-connected dot graph. Wider `M` spent more scores after recall was already full. This fixture does not reproduce the headline 70.3% recall. Cosine and squared Euclidean did not disconnect it.

## What remains

The 50,000 by 768 dot-product graph is fully reachable and still at 70.3% recall@10 for `efSearch` 1024. The 10,000 by 768 clustered graph still has 3,514 nodes with no directed path from the entry. Neither cloud graph was rebuilt here. The orthogonal failure is explained for that fixture: the new node loses every reverse edge during its own insert. That mechanism is a candidate for the clustered cloud graph, not a measurement of it.

A matched `hnswlib` run is the next comparison. Enabling the one-edge repair by default needs that comparison, or a local run large enough to show the recall effect, before incremental indexing depends on the graph.
