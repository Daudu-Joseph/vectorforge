# Milestone 05 proposal: historical exact search

Named versions exist. Ticket 14 measures their storage and the cost of resolving a manifest into a `Collection`. `VersionStore::search_version` and `VersionStore::prepare_version` are the search API. There is no cache and no approximate index.

The oracle stays `Collection::search`. HNSW remains Milestone 06. A historical hit is correct when it matches that scan on the collection resolved from the named manifest: the same identifiers, the same scores, and the same tie break.

## What a caller can ask

Search one immutable version by its name. The name selects one manifest file. The result contains only logical records in that manifest. A vector that exists only in another version is not a hit. Exact scores and the existing ranking rules stay as they are.

Opening the store, listing names, and resolving one manifest are separate operations. A search does not reconstruct every retained version. It does not load every collection into memory at once.

## Tickets

These are independently testable. Items 1 to 5 are the current API: search one name, or prepare that collection and search the copy. Items 6 and 7 are not implemented.

1. **Search by name.** `search_version(name, query, k)` resolves that name and calls the existing exact scan. An unknown name, a bad query, and `k = 0` fail before a hit is returned. The public error says which of those failed.

2. **Manifest selection.** The name is checked with the existing portable-name rule. The selected file is `versions/v-{name}.vfml`. A damaged manifest stays listed and returns the format error. It is not treated as an empty collection.

3. **Membership.** Hits are limited to the logical records in that manifest. A test publishes two versions with different payloads for the same logical id and shows that a query against the earlier name does not return the later payload.

4. **Ranking.** For a small hand-built version, expected scores are computed independently of the store. Identifier order on a tie matches `Collection::search`. The same query on the resolved collection and on `search_version` returns the same hits.

5. **One resolve per preparation.** A search or a `prepare_version` reads each required segment once, using the existing grouped read. It does not read a segment once per logical record. The caller keeps the returned `Collection` and searches that matrix again. The library does not cache versions. A prepared collection does not notice a file that is damaged after preparation.

6. **Direct object read.** A caller can ask for one logical id in one version and receive that payload, or a not-found error, without building the whole collection. The read still checks the object hash. This is a lookup, not a nearest-neighbour search.

7. **Batch resolution.** Resolving many content ids from one version reads each needed segment once and returns payloads in request order. Missing ids fail the batch before a partial result is returned.

8. **Errors.** Separate an unknown version name, a manifest that fails its trailer, a missing object, a dimension or metric mismatch, a non-finite query, and an empty `k`. Do not collapse those into one I/O error.

## What this milestone does not do

It does not add HNSW, IVF, LSH, or product quantization. It does not add delta manifests, shared graph structures, compaction, or garbage collection. It does not treat a faster save or a smaller file as a faster search. The loaded matrix and the exact scan are the same ones Milestone 01 already measures.
