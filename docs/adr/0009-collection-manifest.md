# A manifest names content ids

A collection version needs a list of logical ids, one metric, and one dimension. That list points at content ids. It does not point at `sNNNNNNNN.vfsg` or at an ordinal. A later compaction can move the bytes. The logical id and the content id stay.

The first manifest is the full list. A delta, a tree, or a compressed dictionary would make a reader depend on earlier files. Those stay out until a measurement says the 40-byte record is the wrong cost.

`resolve` groups content ids by segment and checks each required segment once. `get` still checks a whole segment for one object. This ticket does not add a cache.

Two manifests may name the same content id. A manifest that names a missing object is structurally valid and fails when it is resolved.
