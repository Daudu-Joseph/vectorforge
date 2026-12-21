# Interleaved rows for version 1 collection bytes

The codec has to rebuild a collection from a `Read` that may not be seekable, and it has to reject a huge declared size before allocating that size.

Two layouts were compared.

- All ids, then all components. The component section matches the in-memory matrix, but a non-seekable reader must hold every id before it can read a component.
- Each id followed by that row's components. A reader can insert one row at a time. The extra buffer is one row, not a second copy of the matrix.

Version 1 uses the second layout. The collection still stores components contiguously after decode, because `insert` appends them. The on-disk floats are not one uninterrupted slice, because each id sits in front of its row. That cost is accepted for this version. A later content-addressed store may use a different representation.

This is format version 1. It is not a commitment that version 2 will be readable as version 1.
