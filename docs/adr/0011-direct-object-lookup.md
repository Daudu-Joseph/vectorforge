# Direct lookup checks one object

`ObjectStore::get` reads a whole segment and checks its trailer and every object. `put_batch` used to call that once per existing vector, so resubmitting a segment repeated the same file read. `get_direct` seeks to `20 + ordinal × (32 + 4 × dimension)` and checks that object. `put_batch` now groups existing ids by segment and runs the whole-segment check once per segment.

Changing `get` to the narrow read was rejected. Callers of `get` would stop noticing a bad trailer or a damaged neighbour. Using `get_direct` inside `put_batch` was rejected for the same reason: a batch that names an existing object still fails when that segment is corrupt. The content id stays a hash of the payload. The segment number and ordinal stay a location. No format byte changes, so an existing directory opens as before.

The narrower check is the point of `get_direct`. It is not a claim that one object proves the segment.
