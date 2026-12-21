# Differentiation

This is a research note, not a claim that VectorForge is new or faster.

## Fact

Qdrant, Milvus, Weaviate, LanceDB, and pgvector already store vectors, update them, delete them, filter on metadata, and persist. hnswlib, USearch, and FAISS already run in-process ANN, including incremental insert. LanceDB already versions tables. None of that is an open slot VectorForge can occupy by declaring it.

Other applications can call a vector index later. They do not require VectorForge to exist, and this library does not depend on them. pgvector is a working neighbour for that job today.

## Hypothesis

Any evolving set of vectors can change in small edits: a record is replaced, a near-duplicate appears, an embedding model is swapped. Code collections are one example, not the product. Rebuilding a graph is simple and, under some sizes, fast enough. Repairing a graph in place is harder and can be slower or less accurate. Published systems already choose among tombstones, rebuilds, and compaction. What is not established, on this hardware, is the size where rebuild beats in-place repair.

That question is experimentally testable on synthetic vectors:

1. Keep an exact index as the definition of the right neighbours.
2. Apply a scripted edit stream: insert, replace, delete, and a burst of near-duplicates.
3. Compare a rebuild of a small HNSW graph with an incremental update, on recall against the exact index, wall time, and bytes.
4. Stop if the exact index itself is the wrong bottleneck. Do not tune ANN first.

This remains hypothesis 2. The result may be “rebuild until n is large.” That would still be a useful finding.

## What is not the focus

- A new ANN algorithm.
- Beating Qdrant or FAISS on ann-benchmarks. Those runs use different machines, parameters, and recall targets. Copying a table from a paper would be a false comparison.
- A distributed system, a GPU index, or a query language.
- Embedding provenance in v0.1. A second vector for the same logical id can be a later scheme. LanceDB’s table versions already show one way to keep old data. The library does not wait on another project’s ingestion format.

## Fit for one developer on this PC

Milestone 01 is small enough to test by hand. The indexing hypothesis waits until HNSW exists and the exact engine can judge it. No other application is linked. The crate builds alone.

## Three hypotheses

None of these are results.

1. **Storage.** Do content-addressed payloads and shared references use less physical space across versions than systems that already share unchanged data, such as Lance fragments or a Git-style object store? Compare logical size, raw vectors, physical bytes, index bytes, and metadata. A win only against a program that recopies every vector is not evidence.
2. **Incremental indexes.** For 1%, 5%, 10%, 25%, and 50% replacements, is repair, an overlay, or a rebuild cheaper in time, recall, memory, and the latency of the next query? Recall uses the exact scan.
3. **History.** Can two versions be searched correctly while sharing bytes? Measure historical recall, latency, snapshot cost, metadata, and recovery. If latency or recall is unacceptable, storage savings are not a success.

The workload can be code, documents, images, or random vectors. The library does not know which.

## Proposal

**Build first:** the in-memory exact collection, with `f64` accumulation, as the oracle.

**Test later:** hypotheses 1–3, in the roadmap order, on synthetic data, then on public data. No claim of a new kind of database. Git, Dolt, Lance, LakeFS, and TerminusDB already version or share data.
