# VectorForge

The vocabulary for the VectorForge engine. Neighbouring projects keep their own names.

## Language

**Collection**:
The in-memory set of **Vectors** that share one **Dimension** and one **Metric**. Exact search scores every stored vector.
_Avoid_: Table, index, database

**Vector**:
A fixed list of finite `f32` values stored in a **Collection**.
_Avoid_: Embedding, when referring to the stored numbers rather than the model that produced them

**Dimension**:
The count of components in every **Vector** in a **Collection**.
_Avoid_: Width, size

**Identifier**:
The `u64` that names one **Vector** inside a **Collection**.
_Avoid_: Primary key, label

**Metric**:
The rule that turns two **Vectors** into a score: dot product, cosine, or squared Euclidean.
_Avoid_: Distance, when the score is a similarity

**Hit**:
One **Identifier** and its score returned by a search.
_Avoid_: Row, neighbour, when referring to the API value

**Exact search**:
A search that scores every **Vector** in the **Collection**. Implemented in memory. Not an approximate index.
_Avoid_: Brute force, as the name of the API

**Oracle**:
The **Exact search** result used later to judge an approximate index.
_Avoid_: Ground truth, in code names

**Top-k**:
The first k **Hits** under the **Metric**, with ties broken by **Identifier**.
_Avoid_: Limit, when referring to the neighbour count

**Replace**:
Putting a new **Vector** under an **Identifier** that already exists. Not part of v0.1.
_Avoid_: Update, upsert

**Content identity**:
A hash of immutable bytes, plus a collision rule. Not the **Identifier**, and not proof of equality until that rule exists.
_Avoid_: Checksum, as a silent substitute for comparing bytes

**Version**:
One immutable membership of a **Collection**. Not implemented.
_Avoid_: Commit, until a version store exists

**Manifest**:
The map from **Identifier** to stored bytes for one **Version**. Not implemented.
_Avoid_: Snapshot, when referring to the map rather than the published version
