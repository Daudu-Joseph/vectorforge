# Vector database landscape

Draft research, 2026-12-13. Facts below come from project docs and pinned revisions. They are not measurements on this machine. No repository was cloned and no dataset was downloaded.

Three kinds of system show up:

- **Library.** You call a function in the same process. FAISS, hnswlib, and USearch are libraries. DiskANN is a library and a set of tools for graphs that spill to disk.
- **Extension.** pgvector runs inside PostgreSQL. Durability, SQL filters, and backup come from Postgres. The index is not a separate database.
- **Database.** Qdrant, Milvus, Weaviate, and LanceDB store vectors, metadata, and indexes, and they expose an API. They already insert, delete, filter, and persist.

VectorForge is planned as its own engine. Milestone 01 is closer to a library than to these databases. Wrapping any of them is out of scope.

## Systems

Pins are the default-branch commit seen on 2026-12-13.

| System | Kind | Pin | What it is built around |
| --- | --- | --- | --- |
| Qdrant | Database, Rust | `9195906acdca6701c8cff9e348e3779ba7be4a9e` | Segments, HNSW, WAL, payload filters, optional quantisation |
| FAISS | Library, C++ / Python | `2f25f0866f350703d185e7507d97ecb9ea37149e` | Exact `IndexFlat`, IVF, PQ, HNSW, SIMD distances |
| pgvector | Postgres extension, C | `0deb5b5be26c07d5189ccf0a0246e3a2f1f002ab` | `vector` columns, HNSW and IVFFlat, SQL `WHERE` |
| LanceDB | Database, Rust / Python | `fd8ccc3c1824234c169df9b2563c60d27a0ae53e` | Lance columnar files, vector indexes, versioned tables |
| Milvus | Database, Go / C++ | `be041cccf9465b559a4a3d31f15dfefaee5bd9d5` | Segments, Knowhere indexes, object storage, query nodes |
| Weaviate | Database, Go | `c80d251d38cb80317828616f97ee9d584086f7ef` | HNSW, inverted filter indexes, modules for vectors |
| USearch | Library, C++ / Rust | `6c0fe56fa225ff597a12fec719bb23ffec2643bf` | Compact HNSW, several metrics, incremental add |
| hnswlib | Library, C++ | `ca426729609b3221563047ceb269cc1213e0d376` | The common HNSW implementation, header-only |
| DiskANN | Library, C++ / Rust | `625877650c2024f32d570f1ee82a7c6d7fdd49a0` | Graph search with the graph and vectors on disk |

Qdrant’s layout, from `CLAUDE.md` at that pin: a collection holds shards, a shard holds segments, a segment holds vectors and a payload index. Writes go through a WAL. Search can scan a plain segment or walk an HNSW graph. Quantisation is optional and changes recall.

FAISS separates the distance kernel from the index. `IndexFlat` is exact search over a contiguous matrix. IVF clusters vectors and searches a few clusters. PQ replaces each vector with short codes. HNSW is another index type. A fused multiply-add change at this pin reports that recall stayed the same while the last bits of the distance could change. That is a reminder that SIMD and `f32` are not bit-identical across implementations.

pgvector stores the vector in a Postgres row. HNSW and IVFFlat are index access methods. Filtering is ordinary SQL. The trade-off is that you inherit Postgres transactions and you also inherit its page and vacuum model.

LanceDB stores columns in Lance format and can keep older table versions. That is the closest public analogue to “embedding version” as a table version, not as a custom VectorForge feature. Incremental updates exist because the format appends fragments and later compacts them.

Milvus splits ingest, query, and storage across services. That design targets large clusters. It is a poor template for a four-core laptop, and it is not a first milestone.

Weaviate combines an HNSW vector index with an inverted index for metadata. Filtering and vector search are both first-class. The roaring-set compaction on this pin is filter-index work, not ANN work.

USearch and hnswlib are the practical references for an in-process HNSW graph: add a vector, search with `ef`, delete by marking a node. They do not provide a query language, WAL, or filter planner.

DiskANN (Subramanya et al., NeurIPS 2019, “DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node”) keeps a graph on SSD and searches it with a limited amount of RAM. Vamana is the graph algorithm. It matters only after an exact baseline exists and the working set no longer fits in RAM. One million 768-dimensional `f32` vectors are about 3.1 GB of raw vectors, so they still fit in 16 GB RAM. DiskANN is a later option, not milestone 01.

## What these systems already do

Established, not a gap:

- Insert, delete, and replace vectors (databases and HNSW libraries).
- Metadata filters (Qdrant, Milvus, Weaviate, pgvector, LanceDB).
- `f32` storage, cosine, dot product, and Euclidean distance.
- HNSW, IVF, and scalar or product quantisation.
- Persistence and, for the databases, crash recovery by WAL or by a transactional table format.
- Incremental HNSW insert. Deletes are usually tombstones plus a later rebuild or repair. That cost is real and already discussed by these projects. It is not an empty research field.

## Sources

- Qdrant: https://github.com/qdrant/qdrant/blob/9195906acdca6701c8cff9e348e3779ba7be4a9e/CLAUDE.md
- FAISS paper: Johnson, Douze, Jégou, “Billion-scale similarity search with GPUs”, IEEE BigData 2017. Repo: https://github.com/facebookresearch/faiss
- pgvector: https://github.com/pgvector/pgvector
- LanceDB: https://github.com/lancedb/lancedb and https://lancedb.github.io/lance/
- Milvus: https://github.com/milvus-io/milvus and https://milvus.io/docs
- Weaviate: https://github.com/weaviate/weaviate and https://weaviate.io/developers/weaviate/concepts/vector-index
- USearch: https://github.com/unum-cloud/usearch
- hnswlib: https://github.com/nmslib/hnswlib
- Malkov, Yashunin, “Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs”, IEEE TPAMI 2018.
- Jégou, Douze, Schmid, “Product Quantization for Nearest Neighbor Search”, IEEE TPAMI 2011.
- Subramanya et al., DiskANN, NeurIPS 2019. Repo: https://github.com/microsoft/DiskANN
