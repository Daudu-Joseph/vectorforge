# Ticket 21: approximate search

`HnswIndex::search` is implemented. The specification is `docs/research/hnsw-approximate-search.md`, and the decision is ADR 0015. Recall and latency are `docs/research/ticket-22-hnsw-benchmark.md`.

The walk reuses the construction layer exploration. It scores the caller’s query against stored rows. It does not call `Collection::search` to produce the hit list.
