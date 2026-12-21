# HNSW performance measurements

Ticket 22. The library on `main` is still merge `b8b3880`. The harness and these Linux runs are `bench/hnsw-linux-pilot` commits `050f136` and `ffa9734`. They are not merged. Rustc and Cargo were 1.100.1. The direct dependency is `sha2` 0.11.3.

The provisional targets are 1–10 ms per query and at least 99% average recall@10, together. They are targets. The headline did not meet both.

Seeds are `0x5646_3034_0000_0001` for the data, `0x5646_3034_0000_0016` for the queries, and `0x5646_3034_0000_0014` for the graph. `M` is 16, `efConstruction` is 128, the level cap is 16, and `k` is 10, except where a Windows sweep says otherwise. Recall@10 is the fraction of the exact top 10 that HNSW returned. Recall@1 is whether the first id matches. Latency is the middle of the per-trial median query times. A build line is printed every 2,500 inserts when progress logging is on, and those lines sit inside the build timer.

Windows rows were measured on an Intel Core i7-10510U. Linux rows were measured on GitHub-hosted `ubuntu-24.04` runners with 2 threads and about 8 GB of RAM. The headline and the clustered sample did not share a CPU. Exact search and HNSW in one section ran in the same process. Do not divide a Windows time by a Linux time.

## Linux headline

Run `49552569837`, commit `ffa9734`. Intel Xeon 6975P-C, 1 core and 2 threads, Ubuntu 24.04.5 on KVM. 50,000 vectors, 768 dimensions, dot product, spread. One graph. Seven `efSearch` values. 100 queries, 3 trials, 10 warmup queries.

Construction took 402.4 s. It scored 365,431,839 pairs, expanded 7,638,204 candidates, and pruned 415,929 links. Every node is reachable from the entry on layer 0, and the any-layer walk reaches the same 50,000 nodes. Layer-0 edges are 1,235,799. Populations by layer are 50,000, 3,100, 184, 9, and 3. The neighbour lists hold 5,153,684 logical bytes and 6,319,120 allocated bytes. The graph heap estimate is 12,519,192 bytes. The vector matrix is 153,600,000 logical bytes. Three resident samples, including one before the build, were 393,117,696 bytes. The peak resident size was 394,477,568 bytes. Those samples are the process, not the graph.

Exact search median: 61.1 ms (trial medians 60.9, 61.1, and 61.3 ms).

| efSearch | Recall@1 | Recall@10 | Median query | Vectors scored |
|---:|---:|---:|---:|---:|
| 16 | 4% | 4.3% | 0.822 ms | 1.2% |
| 32 | 7% | 7.3% | 1.44 ms | 2.2% |
| 64 | 10% | 10.3% | 2.50 ms | 3.9% |
| 128 | 17% | 16.7% | 4.59 ms | 7.2% |
| 256 | 39% | 28.4% | 7.75 ms | 12.9% |
| 512 | 55% | 48.9% | 14.5 ms | 22.7% |
| 1024 | 77% | 70.3% | 25.5 ms | 38.8% |

`efSearch` 256 is inside 1–10 ms and returns 28.4% of the exact top 10. `efSearch` 1024 returns 70.3% and takes 25.5 ms. Upper-layer visits stay near 66 per query for the whole sweep. The extra work is on layer 0. Full reachability does not produce 99% recall.

The same shape on the Windows laptop, exact search only, had trial medians 282, 348, and 349 ms. The graph was not built there.

## Linux clustered sample

Same workflow run, a later job, a different runner: AMD EPYC 9V45, 1 core and 2 threads, Ubuntu 24.04.5 under a Microsoft hypervisor. 10,000 vectors, 768 dimensions, dot product, 32 clusters, noise 0.05. Construction took 20.4 s, with 21,801,422 scores, 1,398,547 expansions, and 139,861 prunes.

A directed layer-0 walk from the entry reaches 6,262 of 10,000 nodes (62.62%). A walk that may take a link on any layer reaches 6,486 (64.86%). That any-layer count is an upper bound on nodes a directed walk from the entry can enter. HNSW search does not follow every link. It starts at the entry's top layer, keeps a closest node, and descends. A node inside the any-layer set can still be missed by that descent. The extra 224 nodes show that a layer-0 count is not the whole upper bound. The other 3,514 nodes have no directed path from the entry on any layer, so this search cannot enter them by descending from that entry. Raising `efSearch` cannot return them. Per-layer edges are 189,227, 9,392, and 512. Populations are 10,000, 587, 32, 1, and 1. Graph heap is 2,069,656 bytes. The matrix is 30,720,000 logical bytes. After the build the resident sample was 67,989,504 bytes. The peak, already recorded before the build, was 81,473,536 bytes.

Exact search median: 10.0 ms (trial medians 9.97, 10.02, and 10.02 ms).

| efSearch | Recall@1 | Recall@10 | Median query | Vectors scored |
|---:|---:|---:|---:|---:|
| 16 | 23% | 21.0% | 0.149 ms | 1.4% |
| 32 | 29% | 27.2% | 0.203 ms | 1.8% |
| 64 | 33% | 34.0% | 0.263 ms | 2.4% |
| 128 | 40% | 40.5% | 0.348 ms | 3.0% |
| 256 | 47% | 49.8% | 0.644 ms | 5.7% |
| 512 | 54% | 57.0% | 1.08 ms | 8.8% |
| 1024 | 58% | 62.3% | 2.00 ms | 15.4% |

At `efSearch` 1024 the query is faster than the exact scan and recall@10 is 62.3%, in line with the reachable fraction. This is a disconnected graph, not a fast accurate index.

## Linux pilot

Run `49389526602`, commit `050f136`. Intel Xeon Platinum 8573C, 1 core and 2 threads. 1,000 vectors, 128 dimensions, dot product, spread, one trial. Build 586 ms. Layer-0 reachability 1,000/1,000. Exact median 0.299 ms. `efSearch` 128: recall@10 99.7% at 0.272 ms. `efSearch` 256: recall@10 100% at 0.330 ms. Recall matched the Windows pilot at every `efSearch`. Working-set samples were skipped on that run. The later runs read `/proc/self/status`.

## Windows parameter sweeps

These are the laptop only. 10,000 by 128, dot product, spread, `efSearch` 128.

`M=8` reached 9,999 of 10,000 nodes, recall@10 57.9%, median 2.20 ms. `M=16` reached every node, recall@10 84.2%, median 2.86 ms. `M=32` reached every node, recall@10 96.1%, median 3.78 ms.

`efConstruction` 64, 128, and 256, with `M=16`, gave recall@10 82.3%, 84.2%, and 83.8%. Construction time rose from 42.6 s to 75.2 s. Neighbour width moved recall. The construction-width setting barely did.

The 32-cluster 10,000 by 128 dot graph reached 6,436 of 10,000 nodes on layer 0 (64.36%). At `efSearch` 256, recall@10 was 60.4% and the median query was 1.02 ms. That run did not record an any-layer walk.

On 10,000 by 128 dot spread, `efSearch` 512 reached 99.5% at a median of 11.2 ms, and `efSearch` 1024 reached 100% at 17.7 ms. That is the closest Windows configuration to both targets. It is not the 50,000 by 768 headline, and 11.2 ms is outside the 1–10 ms band.

## What this says for a later index

No search or construction rule was changed to chase these numbers.

The spread headline scores a large share of the collection and still misses the exact top 10. More layer-0 expansion is not, by itself, a path to 99% recall at 1–10 ms. The upper layers do almost the same work at every `efSearch`. A later design can look at which candidates are scored more than once, which expansions add a new true neighbour, and which can be skipped. Those are measurements still to take.

The clustered graphs show a second, separate failure. Most of the missed nodes are not reachable from the entry even if every layer is followed. A larger `efSearch` does not fix that. The 224 nodes reached only through an upper layer show that a layer-0 count is not the whole navigation story, and they do not reconnect the rest of the graph.

Incremental inserts, a graph shared across versions, and a second entry point were not built.
