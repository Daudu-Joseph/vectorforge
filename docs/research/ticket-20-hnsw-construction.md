# Ticket 20: build the HNSW links

`HnswIndex::build` fills the lists. The specification is `docs/research/hnsw-graph-construction.md`, and the decision is ADR 0014. Approximate search is `docs/research/ticket-21-hnsw-search.md`. This note is the proposal that construction followed. It does not search for a caller, and it does not measure recall.

## Insertion

Insert in row order, which is the order the levels were drawn. The active entry starts as the first inserted node. A later node becomes the active entry only when its level is strictly higher, or the levels are equal and its logical id is smaller. Nodes that have not been inserted are not neighbours and are not walked.

For a new node at level `L`, search the already inserted nodes from the active entry down through layer `L+1`, keeping one closest node per layer. On layers `L` down to 0, keep a candidate list of width `efConstruction`. Score those candidates with `score_pair` and order them with `cmp_nearer`. Do not call `Collection::search` on the whole collection. Do not score every inserted node once the layer's neighbour walk can stop. The first nodes have an empty graph, so the first link is a direct connection, not an all-pairs pass.

## Choosing neighbours

`efConstruction` is at least 1 and at least the layer's neighbour cap. Candidates beyond that width are not kept. From the closest candidate outward, keep a neighbour when it is closer to the new node than it is to any neighbour already kept. If the list is still short, fill from the remaining closest candidates, still within the cap: `2M` on layer 0 and `M` above it. A tie uses the smaller logical id. The same rule prunes an existing node when the new link would exceed its cap.

Add the link in both directions when both nodes occupy that layer, then prune. After pruning, a pair may be linked one way. Do not require the two lists to mirror each other. Reject a self-link and a duplicate before the list grows.

## Checks

- The active entry is always an inserted node on the current highest inserted level.
- Every neighbour index is an inserted node on that layer, and the list length is at most the cap.
- Two builds of one collection, one `M`, one `efConstruction`, and one seed match link for link.
- A failed insertion leaves the previous lists unchanged.
- `efConstruction` and `M` that fail their bounds allocate nothing.

`efSearch` stays out of this ticket. Recall stays in Ticket 22.
