# 0007. Packed objects use ordinals inside one file

A content id is 32 bytes. Storing that id on every logical record costs more than a `u32` ordinal and makes each lookup indirect. Ordinals are only meaningful inside this file. A later version that shares objects across files will need the content id again. That sharing is not this format.

The packed file is magic `VFPK`, version 1, specified in `docs/specs/packed-collection-v1.md`. Version 1 collection files stay `VFCL` and keep their API. A save of the packed form rewrites the whole collection through the same temporary file, sync, and rename. It does not keep history.

Objects are ordered by first appearance. Records keep collection order. The same insertion order encodes to the same bytes. A different insertion order may assign different ordinals.

Decode inserts every logical record into the existing collection, so search is unchanged and memory is not deduplicated. The object hash is checked against the payload. It does not cover the header or the record table.
