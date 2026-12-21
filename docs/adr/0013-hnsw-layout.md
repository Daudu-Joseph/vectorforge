# An HNSW layout borrows one collection and starts unconnected

One graph matches one `Collection`. The layout holds `&Collection`, so the collection cannot gain or lose rows while the layout exists. Payloads stay in the collection. A node is the row index as `u32`. The logical id is read back from that row. A content id is not a node, and a segment slot is not a node. Two rows with the same bits are two nodes.

`M` is at least 1 and at most 512. Layer 0 may later hold `2M` neighbours. Every higher layer may hold `M`. The level cap is at most 16, and 0 means every node stays on layer 0. Any `u64` seed is accepted. Levels use `P(level >= l) = M^(-l)`, drawn with an unbiased integer in `0..M`, and they stop at the cap. The paper uses a continuous uniform and no cap. The cap is the difference: a run of zeros cannot allocate an unbounded tower.

The planned entry is the node on the highest assigned level. The smaller logical id wins a tie. Neighbour lists exist only for layers the node occupies, and they start empty. Empty lists are not a searchable index. Ticket 20 keeps a separate active entry and may navigate only nodes it has already inserted. `efConstruction` is that insertion's candidate width. `efSearch` is a later query's candidate width. Neither is stored or applied here.
