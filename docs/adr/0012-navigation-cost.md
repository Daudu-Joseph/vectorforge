# Graph navigation uses a lower-is-better cost

`Collection::search` returns a public score. Dot product and cosine are higher-is-nearer. Squared Euclidean distance is lower-is-nearer. A graph needs one comparison.

`navigation_cost` negates a dot product or a cosine and leaves a squared distance alone. `cmp_nearer` orders that cost, then the smaller logical id. `+0` and `-0` stay tied because numeric equality treats them as the same value. The hit returned to a caller still carries the original score.

Inner product is not a distance. Its cost may be negative, and a stored vector need not beat a longer vector that points the same way. Squared Euclidean distance keeps neighbour order and is not required to satisfy the triangle inequality. Neither fact rejects a finite input the exact scan already accepts. Vectors are not normalised to make dot product look like cosine.

`dot`, `cosine`, and `squared_euclidean` validate both slices on every call. A future query check runs once, before any neighbour walk. Scoring a stored row still goes through those functions until a measured unchecked loop exists. `navigation_cost` and `cmp_nearer` return `Error::NonFinite` for NaN or infinity in every build. An ordered candidate list is built only from `Ok`. A debug assertion is not the check.

Rescoring a graph's candidates calls `score_pair` on those rows only. `Collection::search` remains the full-scan oracle for recall. It is not invoked to finish an approximate query.

A logical id, a content id, a segment slot, and a future node index are four different names. The in-memory graph will use a compact node index into one prepared collection. Two logical rows with the same payload bits are two nodes. The content id does not merge them.
