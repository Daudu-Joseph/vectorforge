# Versioned storage

Draft research, 2026-12-13. No repository was cloned. Versioned vector search is not a new invention. Several production systems already version data, share unchanged bytes, or search a past snapshot. VectorForge has implemented none of this.

## What each system actually versions

| System | Kind | Pin or status | What is versioned | Shared unchanged data | Search an old snapshot | Vector index reused across versions |
| --- | --- | --- | --- | --- | --- | --- |
| Git | Source control | Object model in [Git internals](https://git-scm.com/book/en/v2/Git-Internals-Git-Objects), current edition of the Pro Git book | Blobs, trees, commits | Yes, by content hash | You can read an old tree. There is no vector index | No |
| Software Heritage | Archive | [SWHID spec](https://docs.softwareheritage.org/devel/swh-model/persistent-identifiers.html), Merkle DAG of source | Source objects | Yes | You can retrieve an old directory. Not a vector database | No |
| Dolt | Versioned SQL | `de78c81181526911d25f9dd9de1c8ceec344df8c` | Tables and rows, Git-style commits | Prolly trees share unchanged chunks | SQL `AS OF` a commit. Not a vector index | No vector graph is shared. A SQL index is rebuilt or maintained by the storage engine, not by a vector paper |
| LakeFS | Data-lake metadata | `9ae6d089a08a369598b11b2e150a9569ae60337c` | Object-store paths and commits | Objects that are not rewritten stay put. Metadata is versioned | You can read files on a branch. Vector search is the object's problem | No |
| Noms | Database, archived | [attic-labs/noms](https://github.com/attic-labs/noms). Development stopped; the repo is archived | Content-addressed values, prolly trees | Yes | Historical values can be read | No vector search |
| TerminusDB | Knowledge graph | `0d912731b01baae101da8f375c506c403d9582bb` | Graph documents and commits | The project documents git-like diff, branch, and time-travel queries. Its README at this pin also advertises vector search on documents | Time-travel is a documented feature. How much of the vector index is shared across commits was not measured here | Treat the README claim as product documentation, not as a result reproduced in this evaluation |
| Lance / LanceDB | Columnar table | LanceDB `fd8ccc3c1824234c169df9b2563c60d27a0ae53e`. Format notes: [Lance versioning](https://lancedb.github.io/lance/format.html) | Fragments and a manifest per version | Unchanged fragments are referenced again | You can query a table version | Indexes can be attached to fragments. A new fragment does not imply every old vector is recopied. Whether the ANN graph is rebuilt is a configuration and a measurement, not a slogan |
| Qdrant | Vector database | `9195906acdca6701c8cff9e348e3779ba7be4a9e` | Segments, WAL, snapshots of a collection | Snapshots copy a point in time. They are not a content-addressed history of every vector | A snapshot can be restored. Live search is the current collection | Not a multi-version vector index |
| FAISS | Library | `2f25f0866f350703d185e7507d97ecb9ea37149e` | An in-memory or on-disk index you control | You can keep two index objects. The library does not deduplicate them | Only if you kept the old object | No |
| pgvector | Postgres extension | `0deb5b5be26c07d5189ccf0a0246e3a2f1f002ab` | Rows in a transactional table | MVCC keeps old row versions until vacuum. That is row versioning, not a named collection snapshot | You see a transaction snapshot, not "search version 3" | The HNSW index follows the table's visibility rules. It is not a stack of named vector versions |

Git identifies a blob by hashing its bytes. Equal hashes share one object. A commit points at a tree. Branches are refs, not copies. This is the storage idea worth borrowing. Git does not score vectors.

Dolt and TerminusDB already let you query an older commit of structured data. Lance already keeps immutable fragments and a manifest. LakeFS versions the catalogue of files in object storage. Noms showed content-addressed prolly trees and then stopped. None of those facts make VectorForge's later design automatically smaller or faster.

## Papers and ideas, not a design

- Merkle, "A Digital Signature Based on a Conventional Encryption Function", CRYPTO 1987. A hash tree detects a changed leaf without rewriting the unchanged path.
- Driscoll, Sarnak, Sleator, Tarjan, "Making Data Structures Persistent", Journal of Computer and System Sciences, 1989. Path copying keeps old versions of a pointer structure. The cost is extra pointers, not a free lunch.
- Bernstein, Hadzilacos, Goodman, *Concurrency Control and Recovery in Database Systems*, 1987. MVCC and recovery are the database version of "who can see this row."
- Malkov and Yashunin, HNSW, IEEE TPAMI 2018. The graph is not a persistent structure in that paper. Making one persistent is a separate problem.

A shared vector payload does not imply a shared HNSW graph. Visibility, deletes, and branch divergence can force a new graph even when most bytes are shared.
