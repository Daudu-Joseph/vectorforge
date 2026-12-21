# Ticket 22 proposal: measure HNSW recall and latency

Do not run this during Ticket 21. The exact scan remains the oracle. The previous reference point is about 155 ms for 50,000 vectors of 768 dimensions on the machine used for the historical-retrieval note. The provisional targets are 1–10 ms per query and at least 99% average recall@10. They are targets, not a claim that the current graph meets them.

## Workloads

Use deterministic synthetic sets. One set is clustered. One set is spread out. Include 128-dimensional and 768-dimensional runs where the machine can finish them. The headline comparison is 50,000 vectors of 768 dimensions, the same shape as the exact-scan reference. Match the approximate queries to the exact queries on the same vectors and the same `k`.

Recall@k is the size of the intersection of the exact logical ids and the approximate logical ids, divided by `k`. Report recall@1 and recall@10 beside latency. A high recall with a slow query, or a fast query with a low recall, are both results.

## Staged parameters

Do not cross every value with every other value.

1. Fix `M = 16` and `efConstruction = 128`. Sweep `efSearch` through 16, 32, 64, 128, and 256. Record recall@10 and latency.
2. Keep the `efSearch` that first reaches the recall target, or 128 if none does. Sweep `M` through 8, 16, and 32 with `efConstruction = 128`.
3. Keep that `M`. Sweep `efConstruction` through 64, 128, and 256.

Repeat the winning triple on the clustered set and on the spread set, at 128 and 768 dimensions if both finish. One 50,000 by 768 run is the headline. Smaller sets are for checking the harness before that run.

## What to record

For each configuration: build time, adjacency bytes, directed layer-0 reachability, query count, p50 and p95 latency, sequential throughput, mean visited nodes, mean score evaluations, recall@1, and recall@10. State the metric. Run dot product, cosine, and squared Euclidean as separate configurations, not as one pooled number. Repeat the latency measurement three times and report the middle, as the historical-retrieval note did. No timing threshold goes into GitHub Actions.

Graph memory is the index metadata and adjacency, not a second copy of the collection matrix. Construction counts stay separate from query counts.
