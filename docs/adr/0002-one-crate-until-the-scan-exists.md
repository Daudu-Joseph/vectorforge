# One library crate, and no storage traits until a second store exists

Two shapes were compared. Shape A puts validation, metrics, and the collection in separate modules now, behind traits for a future content-addressed store. Shape B keeps one crate and, until the scan exists, one `lib.rs`. The collection will own the `f32` matrix and the id-to-row map. Metrics are pure functions. Callers pass `&[f32]` and the collection copies into its matrix.

Shape A was rejected for v0.1. A trait with one implementor is a seam nobody calls. Content addressing, versions, and HNSW are not types in this crate yet. When the first vertical slice adds real code, it may split `error`, `metric`, and `collection` as ordinary modules. Those modules are not created empty.

Public identity stays a `u64`. The row index is private. A later store can move bytes without changing the caller's id.
