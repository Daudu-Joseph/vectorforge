# HNSW graph layout

This is the unconnected layout behind `GraphLayout`. It is not a search index and not a finished graph.

## Ownership

`GraphLayout` borrows one `Collection` for the layout's lifetime. Inserting into that collection requires a mutable borrow, so the row indexes cannot move or grow underneath the layout. The `f32` matrix is not copied. Dropping the layout releases the borrow. There is no graph for more than one version.

## Identities

| Name | What it is here |
| --- | --- |
| Logical id | The `u64` stored on the collection row. Search will return this. |
| Content id | The hash of the payload bits. Not a node. |
| Segment slot | Where a historical store put those bits. Not a node. |
| Node | The row index, as `u32`. |

`u32::try_from` refuses a collection longer than `u32::MAX` before any level is assigned. The conversion does not truncate.

## Parameters

`GraphParams::new(m, max_level, seed)` accepts `M` from 1 through 512 and a level cap from 0 through 16. Any seed is accepted. `neighbour_capacity` is `2M` on layer 0 and `M` above it. The product uses checked arithmetic. The lists are not reserved to that capacity.

`efConstruction` will bound the candidate list while Ticket 20 inserts a node. `efSearch` will bound the candidate list of a query. They are not fields of this layout.

## Levels

Nodes are visited in row order. Each level is the number of times an unbiased draw in `0..M` comes out zero, stopping at `max_level`. That is `P(level >= l) = M^(-l)` until the cap. The same seed, `M`, cap, and row order repeat the assignment. Levels do not depend on the vector values.

Every node has a layer-0 list. A node of level `L` has lists `0..=L` and no list above `L`. The paper's continuous sample and uncapped tower are not what this code draws.

## Entry and links

`planned_entry` is `None` when the collection is empty, and there is no highest layer. Otherwise it is one node whose level equals the highest assigned level. Equal levels pick the smaller logical id.

Each occupied layer has a neighbour list that starts empty. A list does not contain the node itself, a duplicate, or a node from outside that layer, because it contains nothing. Ticket 20 is what puts neighbours there. Until then the layout must not be described as a graph you can search.

The active entry used during construction is not stored. Ticket 20 sets it to the first inserted node and changes it only when a newly inserted node outranks the nodes already inserted.

## Memory

The layout stores one level per node and one empty list per occupied layer. It does not store another copy of the vectors, and it does not reserve `2M` slots per list. A sampled working set of the collection is still the payload cost. Holding one layout does not share RAM across versions.
