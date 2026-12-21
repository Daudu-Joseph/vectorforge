# Construction links one borrowed collection and does not search it

`HnswIndex::build` plans a `GraphLayout`, then inserts rows from first to last. The index borrows that collection and does not copy its payloads. `GraphLayout` stays the unconnected plan. A failed build drops the private graph. There is no search method.

Construction requires `M` from 2 through 512. `M = 1` still plans a layout and is rejected here because every node would sit on the level cap. `efConstruction` is at least `M` and at most 4096. The new node selects `M` neighbours on every layer it shares with an already inserted node. After the reciprocal link, layer 0 may keep `2M` and every higher layer may keep `M`.

The active entry starts as the first row. It changes only after the new row's links are written, and only when that row's level is higher, or the level is equal and its logical id is smaller. The paper moves the entry only when the level is strictly higher. The smaller-id rule is the same tie the layout uses for its planned entry. The planned entry is not read during insertion.

Search-layer keeps a nearest-first frontier and a worst-first result list of width `efConstruction`, or width 1 above the new node's level. The next lower layer receives that whole result list. A candidate whose navigation cost is strictly worse than the furthest retained cost stops the layer. Equal cost, including `+0` and `-0`, does not stop it. A full result list admits a candidate only when it is nearer, with the smaller logical id breaking an equal cost.

Neighbour selection walks that list from the nearest. It keeps a candidate when its cost to the node receiving links is strictly smaller than its cost to every neighbour already kept. Equal cost fails that test. If the list is still shorter than the target, rejected candidates fill it in the same nearest-first order. The paper can also add neighbours of the candidates. This build does not. The same rule prunes a list that exceeds its cap. Pruning can delete one direction and leave the other.

Dot product and cosine costs are not distances. The diversity test still uses them. Whether that hurts recall is a Ticket 22 measurement. `efSearch` is not stored.
