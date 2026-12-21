# Ticket 23: manifest changes and incremental-index foundations

Milestone 07 is ordinary incremental index maintenance. Milestone 08 remains shared historical index structures. This ticket does not build the mutable HNSW engine, a second entry point, or a shared historical graph.

`Manifest::compare` names logical changes between two manifests. It does not read vector payloads. A graph node is still a collection row, so an unchanged logical record can move to a different row. That move is reported and is not classified as a modified payload.

## What the small graphs show

These builds use the unchanged construction code. Counts are from `directed_entry_reach_can_miss_nodes_in_one_weak_component`.

Two groups of 40 opposite 4-dimensional vectors, `M=4`, `efConstruction=8`, seed 1, stay one strong component under dot product, cosine, and squared Euclidean. Directed reach from the entry is 80/80. Cross-group layer-0 edges are 28, 24, and 70. Separation by itself does not disconnect this graph. Early links to the other group survive.

Eight groups of 20 vectors on orthogonal axes, dot product, the same build parameters: the undirected layer-0 graph is one component, and 124 layer-0 edges cross groups. A directed walk from the entry reaches 149 of 160 nodes. There are 12 strong components. Eleven nodes have no directed path from the entry even though an undirected path exists. Reciprocal prune drops a link on the side that exceeds its cap and can leave the other direction in place. That is a demonstrated direction failure on this fixture. It is not a measurement of the 10,000-vector cloud graph's weak components, and it is not proof that prune is the only cause of the 3,514 nodes that cloud walk could not enter on any layer.

The 20-point squared-Euclidean collection is fully reachable. At `M` 2 and 4, and `efSearch` 2 and 8, four queries each matched 8 of 8 exact top-2 ids. This fixture does not reproduce the headline's 70.3% recall. On that headline, which is a different machine and a 50,000 by 768 dot-product graph, every node is reachable, upper-layer visits stay near 66 while `efSearch` grows, and `efSearch` 1024 still scores 38.8% of the rows for 70.3% recall@10 at 25.5 ms. The miss there is navigation quality inside a connected graph. `select` keeps a candidate when it is strictly nearer the node than it is to neighbours already kept, then fills any remaining slots from the rejected list. Query scores are cached once per node per search in `Scratch::cached_cost` and `cached_vector`. A second cache was not added.

No repair edges and no second entry point were added.

## Ownership for a later mutable index

`HnswIndex` borrows a `Collection`, and node numbers are row indexes. The borrow stops the collection from changing while the graph exists. A delete that swaps a row would still invalidate every stored node number if the graph outlived that change.

The later index should own its nodes. One slot holds the logical id, the content id, and the vector. Slots can be vacated. Edges store slot numbers, not collection rows. The exact-search collection used as an oracle is built when a measurement needs it. It is not the graph's storage, so the vectors are not kept twice for the life of the index.

An update follows a manifest diff: added ids get a free slot, modified ids replace the vector in the existing slot, removed ids vacate the slot and the edges that named it. A row move with the same content id must not be treated as a new vector. The commit of an update has to leave the previous graph usable when the update returns an error. Shared historical overlays are still Milestone 08.

A changed vector can change which neighbours an unchanged node should keep. The 47,500 unchanged records in the 50,000-record demonstration are not 95% reusable edges.

## Later Milestone 07 tickets

1. Mutable slots and stable node identities, including the error path that keeps the previous graph.
2. Insert of the added ids from a manifest diff.
3. Replace and delete, including adjacency repair after a vacated slot.
4. The directed-reach failure on a weakly connected graph, before incremental maintenance depends on it. No speculative repair in that ticket until the correction is reviewed.
5. Recall and latency after a repeated update, on a small fixture first. Another 50,000 by 768 cloud run needs a separate approval.

The headline targets, 1–10 ms and 99% recall@10 together, are still unmet.
