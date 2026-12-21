# HNSW approximate search

`HnswIndex::search` returns `Vec<Hit>`. Each hit is a logical id and the public metric score. `GraphLayout` cannot be searched.

## Validation

Order: `Error::EmptyK`, `Error::DimensionMismatch`, `Error::NonFinite`, `Error::ZeroNorm`, then `Error::InvalidEf`. `efSearch` of 0 or above 4096 is `InvalidEf`. On a non-empty index, `efSearch` below `min(k, len)` is also `InvalidEf`. A collection longer than 4096 cannot request a retained set that large. The call does not raise `efSearch` and does not fall back to `Collection::search`.

An empty index returns an empty hit list when the query and `k` are valid and `efSearch` is in range.

## Walk

Start at the active entry. From the highest layer down to layer 1, retain one node. On layer 0, retain `efSearch` nodes. The frontier pops the nearest finite navigation cost. The retained set drops the furthest when it grows past the width. The layer stops when the next candidate's cost is strictly worse. `+0` and `-0` are equal, then the smaller logical id is nearer. A node is scored once per query. Upper-layer visits and layer-0 visits are counted separately, so one node can be visited on more than one layer and still have one score.

The returned list is the nearest retained layer-0 candidates, truncated to `k`. Fewer reached nodes produce a shorter list. Scores are the values `score_pair` already computed. They are not navigation costs.

## Twenty-point queries

The graph is the Ticket 20 squared-Euclidean build: seed `0x5646_3034_0000_0019`, `M = 4`, level cap 8, `efConstruction = 8`, logical ids 1 through 20.

Query `[0, 0]`, `k = 3`, `efSearch = 8` returns ids 1, 2, 3 with scores `0`, `0.010000000298023226`, and `0.040000001192092904`. That matches the exact top 3. The walk scored 17 nodes, expanded 11 candidates, marked 8 upper-layer visits and 16 layer-0 visits.

Query `[20, 20]`, `k = 3`, `efSearch = 8` returns ids 16, 17, 18 with scores `0`, `0.010000076294090832`, and `0.04000030517636333`. That matches the exact top 3. The walk scored 19 nodes, expanded 12 candidates, marked 8 upper-layer visits and 19 layer-0 visits.

Query `[20, 20]`, `k = 1`, `efSearch = 1` returns id 16 with score `0`. It scored 10 nodes, expanded 5 candidates, marked 8 upper-layer visits and 8 layer-0 visits. Ten scores are fewer than the 20 rows. That is a count for this query, not a latency or recall claim.

## Not a guarantee

A high `efSearch` matched the exact top 3 on these two queries. It does not promise that match on every graph. A six-point line with `efSearch = 1` still scored every row. Small graphs may do that. Recall and latency are Ticket 22.
