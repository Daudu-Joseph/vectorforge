# Ticket 19 proposal: the HNSW graph, without a search

The unconnected layout is now `GraphLayout`. The notes below are the plan that implementation followed. Neighbour selection is `docs/research/ticket-20-hnsw-construction.md`. The layout spec is `docs/research/hnsw-graph-layout.md`.

## What a node is

The graph borrows one prepared `Collection` for the collection's lifetime. It does not copy the `f32` matrix. A node index is the row position in that collection, stored as `u32` when the row count fits. The logical id stays on the collection and is recovered from the row. A content id is not a node. A segment number and an ordinal are not a node. Two rows with the same payload are two nodes, so a search can return both logical ids.

The borrow is the mismatch check: the graph cannot outlive the matrix it indexes, and it cannot be pointed at a different collection. If a `u32` cannot hold the row count, construction fails before any link is written. That bound is the resource check for this ticket. There is no second copy of the vectors to get out of date.

## Layers

Layer 0 contains every node. A node also sits on layers `1..=level`. The level is `floor(-ln(U) * mL)` with `mL = 1 / ln(M)` and `U` drawn from a seeded generator in `(0, 1]`. The same seed and the same logical-id order produce the same levels. Level is capped so a geometric draw cannot ask for an absurd tower. The cap is recorded next to `M`. An empty collection has no entry point and no layers.

The entry point is the node with the highest level. Ties use the smaller logical id, which is the smaller row when construction inserts in ascending logical-id order.

## Links

`M` is the maximum neighbours on every layer above 0. Layer 0 allows `2M`. A list never grows past its cap. Neighbours are stored in the `cmp_nearer` order: lower navigation cost, then smaller logical id. The lists name node indexes, not content ids.

This ticket can build the empty structure, assign levels, and reserve the adjacency lists. Selecting which neighbours to keep is Ticket 20. Walking them is Ticket 21. Recall is Ticket 22.

## What this ticket proves

- An empty collection builds an empty graph and names no entry point.
- Layer 0 contains every logical id, once.
- A repeated build with the same seed matches level for level.
- The entry point is the highest level, then the smallest logical id.
- Degree storage cannot exceed `M` above layer 0 or `2M` on layer 0.
- A collection that does not fit in `u32` fails with no partial graph.
- Identical payloads under two logical ids occupy two nodes.

## What it does not do

No neighbour-selection heuristic, no `efConstruction`, no query, no recall run, no file format, and no graph shared across named versions.
