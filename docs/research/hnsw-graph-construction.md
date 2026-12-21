# HNSW construction

`HnswIndex::build(collection, BuildParams)` links one immutable collection. `GraphLayout::plan` still returns empty lists and cannot be used as this index.

## Parameters

`BuildParams::new(m, max_level, seed, ef_construction)` accepts `M` from 2 to 512, a level cap from 0 to 16, any `u64` seed, and `efConstruction` from `M` to 4096. `M = 1` returns `GraphError::DegenerateM` and does not plan a layout. A bad `efConstruction` returns `InvalidEf` and does not allocate nodes.

The selection target is `M` on every layer. The retained cap is `2M` on layer 0 and `M` above it. `efConstruction` is the width of the construction candidate set. It is not the degree cap. `efSearch` belongs to a later query.

## Insertion

Rows enter from 0 upward. Only a node that has already been inserted can be entered, visited, or linked. The first row becomes the active entry before any link exists. A later row replaces that entry after its own links are written, when its level is higher, or when the levels match and its logical id is smaller.

Above the new row's level, the walk keeps one node. On the new row's level and below, it keeps `efConstruction` nodes. Each lower layer starts from the whole set the layer above returned. Scores come from `score_pair` and `navigation_cost`. The walk follows neighbour lists. It does not call `Collection::search`.

## Neighbours

From nearest to furthest, keep a candidate when it is strictly closer to the node receiving the links than to any neighbour already kept. Closer means a smaller navigation cost. An equal cost, including `+0` and `-0`, is not closer. The smaller logical id is nearer when two costs match. If fewer than the target were kept, fill from the rejected candidates in that same order. The target is `M` for the new node. A prune target is the layer cap.

Both directions are added, then the neighbour's list is pruned when it exceeds the cap. The new node's reverse link is not removed when the neighbour drops it. Lists stay free of self-links and duplicates. Their order is the selection order.

The diversity test was written for a distance. Dot product and cosine costs can be negative and need not obey the triangle inequality. The same comparison still runs. Recall for each metric waits for Ticket 22.

## What a finished build guarantees

Every row is one node and sits on layer 0. Every neighbour index is an inserted node on that layer. Degree does not exceed the cap. The active entry is an inserted node on the highest occupied layer, and it has the smallest logical id among nodes on that layer. A directed layer-0 walk from that entry may still miss nodes. The build reports those rows and does not add edges to hide them.

The same collection order, payloads, metric, seed, `M`, level cap, and `efConstruction` rebuild the same lists and the same entry. Heaps order by cost, then logical id, then row. They do not iterate a hash map.

Scratch space is one visit stamp and one query-cost cache per row, reused for every layer, plus heaps reserved for `efConstruction`. Adjacency grows one slot at a time, up to the cap. The collection payload is not copied. A reservation failure or a non-finite score returns an error and drops the partial index.

## Twenty-point construction

Squared Euclidean distance. Seed `0x5646_3034_0000_0019`. `M = 4`. Level cap 8. `efConstruction = 8`. Logical ids 1 through 20. Four clusters of five points, centres `(0,0)`, `(20,0)`, `(0,20)`, and `(20,20)`, with a `0.1` step inside each cluster.

Levels are `[0, 0, 0, 3, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 2, 1, 0, 0, 0]`. Populations are 20, 5, 2, and 1. The first active entry is row 0, logical id 1. The final entry is row 3, logical id 4, on layer 3, whose neighbour list is empty. Row 0's layer-0 neighbours are rows `[1, 2, 3, 4, 5, 6]`. Row 3's layer-0 neighbours are `[4, 2, 8, 1, 0, 10, 11, 12]`.

The build evaluated 409 scores, expanded 188 candidates, and pruned 4 lists. Those 409 scores are more than the 380 ordered pairs in one all-pairs pass. Diversity checks and pruning score pairs the layer walk does not. This is not a claim that construction does less work than all-pairs.

Directed adjacency entries, counted separately: layer 0 has 136, layer 1 has 20, layer 2 has 2, and layer 3 has 0. The total is 158 across every layer, not layer 0 alone. The largest list holds 8, which is `2M` on layer 0. `158 / 20 = 7.9` is the mean number of directed entries per node when every layer is added together. It is not the mean layer-0 degree. Layer 0 alone is `136 / 20 = 6.8`. A directed walk from the entry reaches all 20 rows. Building the index again matches every list.

The visit stamps and the query-cost cache are one slot per row, reserved once for the build. The retained candidate list is capped at `efConstruction`, at most 4096. The frontier receives each row at most once, so it is bounded by the row count. Growing either heap uses a fallible reserve. Neighbour copies are bounded by the layer cap.

## Not in this build

No public approximate search. No `efSearch`. No proof that every node stays reachable after pruning on a larger set. No incremental edit. No shared historical graph. No recall number.
