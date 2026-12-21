# Approximate search walks one constructed graph

`HnswIndex::search(query, k, ef_search)` answers from the links built for that borrowed collection. `GraphLayout` has no search method. The walk does not call `Collection::search`.

The query is checked in the same order as the exact scan: `k == 0`, then the length, then a non-finite component, then a zero-norm cosine query. `ef_search` is checked after that. It must be from 1 through 4096. On a non-empty index it must also be at least `min(k, len)`. A smaller value is an error. It is not increased, and the call does not switch to a full scan. An empty index with a valid query returns no hits.

The walk starts at the active entry. Above layer 0 it keeps one nearest node. On layer 0 it keeps `ef_search` candidates. The next layer receives that retained set. A candidate is scored once against the query and reused on later layers. The public hit score is that metric score. Dot product and cosine costs stay internal. Equal costs, including `+0` and `-0`, break toward the smaller logical id.

`ef_search` is the retained-set width, not a cap on visited nodes. The scratch vectors are one slot per row and are dropped with the call. Heaps grow by a fallible reserve and are bounded by the row count. A later query allocates its own scratch, so an earlier query's scores are not reused.

If the walk reaches fewer than `k` nodes, those hits are the result. Missing rows are not invented and are not filled by an exact scan. Two logical records with the same payload can both be returned. Reachability of this small graph is not a recall guarantee.
