# Native compressed search research — checkpoint 1

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](../benchmarks/run-50678640229/README.md).

Status: Phase 5 research is closed. Native immutable segmented compressed
search is retired from active production development and preserved as
evidence. Phase 6 integrates an internally maintained TurboVec-derived engine
on `integrate/internal-turbovec-20261218`. Canonical object storage and
persistent VectorForge formats are unchanged.

## Scope and preserved reference

The production integration checkpoint is `91b623a6631c2148f55f1cb95b1b8c454bf8ee0b`
on the local branches `checkpoint/production-integration-20261217` and
`research/native-compressed-20261217`. The reference dependency is TurboVec
1.1.2 at revision
`c3b043b992290ff223b903046af7f6683768241c`. The root validation already
passed the default and no-default test/build/clippy matrices, the alternate
`vectorforge_public_score` configuration, the adapter checks, and the
quickstart example. The existing Phase 8 benchmark evidence is unchanged.

The full pinned source was audited from
`[local path redacted]`.

## Execution path and findings

1. `TurboQuantIndex::add` (`src/lib.rs:777`) validates finite input, applies a
   deterministic two-round rotation, quantizes and bit-packs rows, and stores a
   per-row scale. `TurboQuantIndex::prepare` (`src/lib.rs:1620`) materializes
   the blocked search layout before the first timed query.
2. The rotation (`src/rotation.rs:69-209`) is two globally permuted,
   sign-flipped block-Hadamard rounds. It uses a frozen ChaCha8 stream and
   fixed scalar arithmetic, which is a strong cross-thread and cross-platform
   determinism boundary.
3. The codebook (`src/codebook.rs:69-161`) is a Lloyd-Max scalar codebook for
   the post-rotation Beta marginal. It is computed from `(bit_width, dim)`,
   memoized, and rounded to `f32` before boundaries are formed. That final
   `f32` midpoint step is intentional: it reduces libm/platform differences.
4. Search (`src/lib.rs:1333-1599` and `src/search.rs:3920+`) rotates each query,
   builds lookup tables, scans packed planes, performs a staged shortlist and
   exact compressed rescore, then returns slot indices and `f32` approximate
   scores. VectorForge still performs authoritative exact `f64` reranking.
5. The index supports masks, `prepare`, atomic `.tv` persistence and
   `from_bytes` validation (`src/lib.rs:2280-2432`). The pinned source accepts
   legacy v7 and v8 containers and writes its current v8 layout
   (`src/io_v7.rs:89-109,1297-1385`); VectorForge's own VFCI wrapper remains a
   separate validated derived format. Positional slots are not
   stable across `swap_remove` (`src/lib.rs:3089`); stable external identity is
   provided by `IdMapIndex` (`src/id_map.rs:278+`). VectorForge therefore keeps
   stable `ContentId` and logical-ID mappings outside the positional engine.

### Unsafe and SIMD boundary

The upstream implementation contains isolated AVX/AVX2/AVX-512, ARM NEON and
bit-packing kernels. Representative sites are `encode.rs:903-966,1220-1245`,
`rotation.rs:360-436,639-810`, `pack.rs:592-732`, and
`search.rs:460-606,750-981,3003-3134`. Dispatch is guarded by
`is_x86_feature_detected!` or target architecture checks. The search module
explicitly documents that its unsafe kernels rely on validated `n_vectors`,
`n_blocks`, dimensions and buffer lengths; violating those internal invariants
would make an otherwise safe call unsound. VectorForge does not expose those
internal kernel entry points and has added no unsafe code.

The right native boundary, if justified by later measurements, is a small
internal kernel module with a safe scalar path and checked dispatch. It must
carry explicit length/alignment invariants and differential tests before any
SIMD is introduced.

## Paper and implementation relationship

The paper is [TurboQuant: Online Vector Quantization with Near-optimal
Distortion Rate](https://arxiv.org/abs/2504.19874). Its central data-oblivious
idea is to rotate a normalized vector into a known marginal distribution and
quantize without corpus training. TurboVec adds the production search details:
length renormalization, nibble/plane packing, staged candidate selection,
architecture-specific kernels, masks, persistence and incremental mutation.
Those additions are implementation work in the MIT-licensed TurboVec project,
not original VectorForge inventions. The upstream crate and its bundled
license are MIT; VectorForge remains Apache-2.0. A full transitive license
report and patent/legal review are still required before vendoring or
redistribution.

## Three implementation approaches

| Approach | Evidence now | Engineering decision |
| --- | --- | --- |
| External pinned TurboVec | Production wrapper, persistence/recovery tests and Phase 8 measurements are complete. | Keep as the reference and alpha backend. |
| Vendored internal TurboVec | The source is self-contained but depends on Rayon, Statrs, Rand/ChaCha, Ordered-Float and their transitive graph; it also carries a substantial unsafe SIMD surface. | Do not copy yet. First complete license attribution, upstream-diff policy, and cross-CPU fingerprinting. |
| VectorForge-native | A safe segment prototype now demonstrates immutable physical reuse and exact-result parity, but it has no native quantizer or performance claim. | Continue only as a focused experiment: parity first, then a scalar native codec, then isolated SIMD if measurements justify it. |

## Structural-sharing prototype

`benchmarks/native-compressed-prototype` is intentionally separate from the
production crate. `CompressedSegment` owns one immutable canonical collection
and one TurboVec-derived index. `HistoricalSegments` stores `Arc` references to
the selected segments, so an unchanged segment is physically shared rather than
copied. Search merges segment candidates and preserves exact `f64` reranking;
the prototype uses a full segment candidate budget on its tiny fixture so that
the comparison is an exact behavioural test, not an approximate-recall claim.

The two-segment deterministic fixture produced these actual persisted sizes:

* segment A: 37,796 bytes;
* segment B: 37,796 bytes;
* a second historical view reusing A needs B plus a manifest/reference, not a
  second 37,796-byte copy of A.

Tests also verified matching logical IDs and `f64::to_bits()` for the merged
segmented result versus exhaustive `Collection::search`, and verified
`Arc::ptr_eq` for the reused segment. This is proof of the prototype's sharing
mechanism only; a production segmented format still needs a checksummed segment
manifest, atomic publication and recovery tests.

The prototype deliberately does not claim that segment-level scans are faster.
Many small segments add query dispatch and merge work, and membership masks can
reduce candidate quality if a segment is only partially visible. The next
experiment must measure segment sizes and selectivity rather than assume a
sharing win.

## Focused benchmark matrix (not launched)

Use one approved Ubuntu 24.04 runner and identical generated bytes, queries and
exact ground truth. Keep the first matrix small enough to stop before the
internal deadline:

| Cell | Values |
| --- | --- |
| engines | external pinned, isolated vendored build (if approved), native scalar prototype, exact f64 oracle |
| dimensions / rows | 128 / 1,000; 768 / 1,000; 768 / 10,000 first; 50,000 only if the first cells finish comfortably |
| bits / candidates | 4-bit; candidate budgets 200 and 500, plus 100 and 1,000 for recall bounds |
| history | one base generation; 10% replacement generation; 50% membership-selective generation |
| trials | three timed query trials after warm-up; one untimed diagnostic trace pass |
| outputs | recall@1/@10, p50/p95/p99, QPS, build/append/reopen time, compressed bytes, persisted bytes, RSS, exact-rerank time, CPU path, checksums and score/ID parity |

The workflow should generate datasets on the runner from a fixed seed, verify
checksums before each matched cell, upload compact JSON/CSV/log artifacts, and
stop before the 100-minute workload cutoff. A single standard job is sufficient
for the first pass; no cloud workflow was launched for this checkpoint.

## Risks and remaining questions

* Real text/code embeddings and the previously observed AMD/Intel discrepancy
  still need controlled encoded-byte, approximate-score-bit, candidate-order
  and exact-score-bit fingerprints.
* TurboVec's documented linear scan means segment fan-out can lose the latency
  benefit even when it saves storage. A native design must measure this at
  realistic segment sizes.
* The prototype does not yet persist a segment manifest or reopen a shared
  graph. It is an architecture probe, not a production persistence change.
* A vendored implementation would need retained MIT notices, a transitive
  license inventory, an upstream security/unsafe review and a maintenance plan.
* Exact fallback remains explicit and measurable; no hidden exact-search path
  was added.

## Recommendation for the next checkpoint

Keep external TurboVec as the alpha backend. Run the focused matched benchmark
above, then implement only a scalar, safe native codec if the segment-sharing
and dependency-control benefits justify it. Require byte/result parity on the
deterministic fixtures before considering SIMD or a production format. If the
native path cannot match recall, persistence and recovery without a material
latency regression, retain the pinned dependency and stop expanding the native
rewrite. Experimental release preparation remains after Phase 8D and initial
production integration; this research does not publish or merge anything.

## Phase 2 parity and performance update

The approved research checkpoint is now committed locally as
`582b652` (`research: checkpoint native compressed prototype`) followed by
`e72886f` (`research: add vendored parity and segmented correctness`). Generated
Cargo build outputs were removed from tracking in `87a56c1`; local target
directories remain disposable build caches.

### Vendored parity

`benchmarks/native-compressed-vendored` contains the upstream TurboVec source,
Cargo manifest and MIT license at the exact pinned revision. The source copy is
about 1.2 MB and retains the upstream unsafe SIMD/packing implementation
without modification. Its dependency graph is Rayon 1.12, Ordered-Float 4.6,
Rand 0.8.8, Rand-Chacha 0.3.1, Statrs 0.17.1 and their locked transitive
dependencies.

`benchmarks/native-compressed-parity` compares the external git dependency and
the vendored copy using the same rows, queries, dimensions and bit width. The
two implementations produced byte-identical serialized indexes, identical
candidate slot ordering, identical approximate score bits, and identical
exact-reranked IDs. The safe `f64` oracle test also produced identical score
bits on repeated runs.

The copied upstream tests passed the focused scalar/SIMD top-k test, exact
score-plane test, and generation-reuse crash-recovery test. The full 176-test
library run reached the exhaustive byte-tamper matrix but was stopped after
roughly twenty minutes of local CPU time; no failure was observed before the
stop. This is a validation-time limitation, not evidence that the full suite
passed.

Clippy with `-D warnings` was also run on the unmodified upstream copy. It
reported 77 existing lint findings (mostly `too_many_arguments`, pointer/SIMD
loop shapes, and newer `is_multiple_of`/`div_ceil` suggestions). Those findings
are intentionally not “fixed” in the vendored copy because doing so would make
the parity source diverge from upstream. The VectorForge production crate and
the safe native prototype remain warning-clean.

### Local release measurements

These are small diagnostic measurements, not release claims. They used
release-mode binaries, 1,000 deterministic vectors, 64 deterministic queries,
4-bit indexes, `k=10`, and five measured query trials per cell on the same
machine:

| dimension | implementation | build | query p50 | query p95 |
| ---: | --- | ---: | ---: | ---: |
| 128 | external pinned | 444,926 µs | 589 µs | 1,347 µs |
| 128 | vendored | 296,090 µs | 557 µs | 783 µs |
| 768 | external pinned | 271,903 µs | 4,538 µs | 5,365 µs |
| 768 | vendored | 366,514 µs | 4,705 µs | 5,296 µs |

The small differences are within the scope of a diagnostic run and do not
establish a performance advantage. Candidate IDs and approximate score bits
were asserted equal in every trial.

The first segmented measurement used a wrapper path that applied membership
after compressed candidate selection. That result is retained as historical
evidence, but it is not a valid selective-membership comparison. The prototype
now calls TurboVec's masked search kernel directly, so membership is applied
during candidate selection. It also allocates one deterministic global
candidate budget across segments (one candidate per non-empty segment when the
budget permits, then largest-remainder quotas).

The corrected release diagnostic used 1,000 × 128 vectors, one deterministic
query and five trials per segment count:

| immutable segments | build | query p50 | query p95 |
| ---: | ---: | ---: | ---: |
| 1 | 365 ms | 629 µs | 987 µs |
| 4 | 3 ms after codebook warm-up | 748 µs | 841 µs |
| 10 | 3 ms after codebook warm-up | 968 µs | 1,133 µs |

The direct masked path is materially faster than the old wrapper diagnostic, but
ten-way fan-out is still slower than four-way fan-out. These measurements do
not prove that segmentation scales well; the cloud run must vary segment size,
query batching, membership selectivity and candidate budgets. Tests now cover
global-budget accounting, uneven segment quotas, selective membership, duplicate
logical-ID expansion, deterministic ranking and exact `f64` score bits.

### Phase 2 conclusion

Vendoring is technically feasible and preserves TurboVec behavior, but it has
not yet shown an architectural or performance benefit over the external pinned
dependency. The strongest current native opportunity remains immutable
segment reuse, not rewriting the SIMD kernels. Before any native codec work,
the cloud matrix should compare the external and vendored builds against the
segmented prototype at 1K, 10K and 50K rows, with 10% historical replacement
and candidate budgets 200 and 500. No cloud job had been launched at the time
of that checkpoint.

## Phase 3 focused cloud benchmark (run 50025896732)

The single approved run completed successfully on commit
`1b538244f9230ea7fb0f6d31dd735f697e359691` using one Ubuntu 24.04 runner. The
runner exposed two vCPUs, 7.75 GiB RAM, an AMD EPYC 9V74 host and AVX2/AVX-512
flags; Rust was `1.100.1`. The raw compact artifact is retained at
`[local path redacted]` and the
run URL is <https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50025896732>.
Twenty deterministic queries were used per cell. The benchmark generated
spread vectors only, with a deterministic 10% replacement for the historical
v2 collection. Candidate budgets were 200 and 500.

### Measured query results

The values below are per-query microseconds (p50) and recall@10. `external` is
the VectorForge TurboVec wrapper with exact f64 reranking; `vendored` is the
byte-identical pinned TurboVec source copy with the benchmark's same exact
reranking helper; `native` is the safe segmented prototype. The exact engine
was used to produce the ground-truth lists, but was not timed by this workflow.

| rows × dim | budget | external p50 / recall | vendored p50 / recall | native p50 / recall |
| --- | ---: | ---: | ---: | ---: |
| 1K × 128 | 200 | 401 µs / 1.00 | 108 µs / 1.00 | 124 µs / 1.00 |
| 1K × 128 | 500 | 561 µs / 1.00 | 238 µs / 1.00 | 231 µs / 1.00 |
| 10K × 128 | 200 | 3,268 µs / 1.00 | 270 µs / 1.00 | 319 µs / 1.00 |
| 10K × 128 | 500 | 3,868 µs / 1.00 | 837 µs / 1.00 | 580 µs / 1.00 |
| 50K × 128 | 200 | 16,209 µs / 0.93 | 431 µs / 0.93 | skipped |
| 50K × 128 | 500 | 16,888 µs / 0.97 | 901 µs / 0.97 | skipped |
| 1K × 768 | 200 | 1,766 µs / 1.00 | 275 µs / 1.00 | 491 µs / 1.00 |
| 1K × 768 | 500 | 2,231 µs / 1.00 | 572 µs / 1.00 | 909 µs / 1.00 |
| 10K × 768 | 200 | 14,734 µs / 1.00 | 667 µs / 1.00 | 957 µs / 1.00 |
| 10K × 768 | 500 | 15,831 µs / 1.00 | 1,425 µs / 1.00 | 1,689 µs / 1.00 |
| 50K × 768 | 200 | 71,401 µs / 0.96 | 796 µs / 0.96 | skipped |
| 50K × 768 | 500 | 72,745 µs / 0.99 | 1,677 µs / 0.99 | skipped |

The corresponding p95 values were 16,411/17,582 µs for external 50K × 128,
754/797 µs for vendored 50K × 128, 77,972/80,075 µs for external 50K × 768,
and 998/1,837 µs for vendored 50K × 768 (budgets 200/500 respectively).
Vendored throughput at 50K × 768 was 25,107 QPS (200) and 11,926 QPS (500),
while the external wrapper measured 280 QPS and 275 QPS. This very large
difference is not explained by the pinned source or result contract: the local
parity tests established byte-identical indexes and candidate ordering. It
indicates an unresolved end-to-end harness/wrapper discrepancy that must be
explained before using these numbers as a production backend comparison.

### Build, persistence and memory

At 50K × 768, external index construction took 471,145 µs and vendored
construction 156,621 µs. The external persisted file was 21,833,324 bytes;
save took 257,175 µs and reopen 189,030 µs. Peak process RSS reached 959,084
KiB. At 50K × 128, build was 93,992 µs external and 20,405 µs vendored, with a
5,163,244-byte external file and 241,296 KiB RSS. The RSS field is a process
high-water observation, not an isolated per-engine allocation measurement, so
it must not be interpreted as a precise memory comparison.

Native segmented build times were 47,537 µs at 10K × 768 and 10,429 µs at 10K
× 128 (1K × 768: 4,287 µs; 1K × 128: 1,310 µs). Native persisted bytes,
reopen time and incremental encoding were not measured. Historical v2 rows were
rebuilt as a separate collection; this is not an incremental version-creation
benchmark.

### Correctness evidence and completed scope

Every cell emitted `fresh_vs_reopened_ids=true`,
`fresh_vs_reopened_score_bits=true` and equal candidate counts for the external
index. Recall was computed against exhaustive VectorForge f64 results, so exact
reranking was exercised for the returned candidates. The previously completed
parity tests (two passing tests) established byte-identical external/vendored
indexes, candidate ordering and approximate score bits. The five prototype tests
established selective membership, deterministic global quotas, duplicate logical
ID expansion, exact score bits and immutable segment reuse (`Arc::ptr_eq`).

The cloud workflow completed all six cells (1K, 10K and 50K at 128 and 768
dimensions), both budgets, external fresh/reopened, vendored and historical-v2
queries. The native prototype was intentionally skipped at both 50K cells by its
memory guard. There were no clustered fixtures, 100/1,000 budgets, timed exact
search results, native save/reopen results, incremental encoding timings,
version-publication timings, concurrent trials or selective historical masks in
the cloud artifact. The cloud workflow ran `cargo build --release` only; it did
not run the upstream TurboVec test suite. Earlier local validation completed the
scalar fallback, score-plane and one crash-recovery test; the full 176-test
upstream run was stopped during its exhaustive tamper matrix after about twenty
minutes, and its 77 upstream Clippy findings remain documented rather than
modified.

### Decision

The vendored source preserves upstream behavior, but the cloud result does not
yet establish that the VectorForge wrapper preserves upstream performance. The
segmented design is faster than the external wrapper on the small completed
cells, but it was not evaluated at 50K and has no persistence or incremental
version measurements. At 50K, budget 500 reaches 97% recall at 128 dimensions
and 99% at 768 dimensions for both compressed implementations; the external
path is far above the intended millisecond latency target.

Do not integrate the native engine or replace the production backend yet. The
shortest sound next step is to resolve the external-versus-vendored timing
discrepancy with a matched direct-kernel and wrapper trace, then run the missing
exact, persistence, incremental-version and selective-membership measurements.
Only after those checks should native production integration be reconsidered;
the pinned external backend remains the safer alpha choice, subject to the
upstream unsafe-code, licensing and cross-CPU reviews.

## Phase 4 discrepancy investigation (local checkpoint)

The Phase 3 discrepancy had a concrete cause. `TurboVecIndex::search` called
`validate_query`, and that helper called `Collection::search(query, k)`. Because
the collection was populated, validation performed a complete exhaustive scan
before every compressed query. The scan was discarded, but it dominated the
50K timings. Validation now performs only the same ordered checks as the public
search contract (k, dimension, finite values and metric-specific norm) without
scanning stored rows. A regression test locks the error order.

The new `benchmarks/native-compressed-phase4` harness separates raw external
and vendored kernels, equivalent exact-reranking wrappers, stage timings and
the exhaustive f64 path. On a local 10K × 768 release smoke run with eight
queries, the measured p50 values were:

| path | budget 200 | budget 500 | budget 1,000 |
| --- | ---: | ---: | ---: |
| external direct + exact rerank | 1,944 µs | 3,456 µs | 6,463 µs |
| vendored direct + exact rerank | 1,894 µs | 3,203 µs | 7,018 µs |
| VectorForge external wrapper | 2,132 µs | 4,251 µs | 9,819 µs |
| exhaustive exact f64 | 25,467 µs | 24,713 µs | 26,722 µs |
| native segmented (budget 500) | — | 4,519 µs | — |

The corrected wrapper is now within ordinary wrapper/reranking overhead of the
raw kernels; the previous 43× difference is gone. A 1K × 128 smoke run also
showed matching external/vendored candidate IDs, approximate score bits and
exact reranked score bits at budgets 200, 500 and 1,000. Stage tracing measured
the external direct 10K × 768 budget-500 p50 as approximately 3.2 ms candidate
selection plus exact-rerank work, while the equivalent wrapper measured 4.25 ms.
The exact scan remained approximately 25 ms.

The prototype now supports reopening persisted segments through the actual
`CompressedSegment::open` path. It validates dimension, bit width and row count,
does not re-encode vectors, rejects a corrupted derived file, and preserves
exact IDs and score bits after reopen. The prototype test suite now has six
passing tests. The local harness measures native save/reopen bytes and time,
selective membership, and a reused immutable segment view; it still does not
claim a production historical manifest or incremental encoder.

The focused follow-up workflow is prepared in
`.github/workflows/native-compressed-phase4.yml` but has not been launched. It
uses one Ubuntu 24.04 runner, a 120-minute job limit, a 100-minute internal
cutoff, spread and clustered fixtures, 10K/50K rows, 128/768 dimensions,
budgets 200/500/1,000, exact timing, native 50K opt-in, persistence checks,
checksums, CPU/SIMD metadata and partial artifact upload. No cloud approval or
production change has been made.

Remaining limitations before a production decision are the full 50K native
measurement, incremental version publication with real historical manifests,
per-engine memory accounting, and completion of the upstream 176-test suite.
The vendored copy still has the recorded 77 upstream Clippy findings and an
unreviewed unsafe SIMD surface. Native production integration remains deferred.

## Phase 4 cloud validation (run 50131912074)

The authorized Phase 4 run completed successfully on commit
`58bd7937eace204c90bea2e262dc35a410f00306` in about two minutes. It used one
Ubuntu runner with two vCPUs, 7.59 GiB RAM, an Intel Xeon 6975P-C host and
AVX2/AVX-512 features, with Rust `1.100.1`. The artifact is retained at
`[local path redacted]`.

### Matched latency and throughput

The harness measured sequential per-query timings over 60 completed samples
(three passes over 20 queries) and calculated QPS as completed samples divided
by the measured total elapsed time. At the priority 50K × 768 workload:

| budget | external direct p50 / p95 | vendored direct p50 / p95 | corrected wrapper p50 / p95 | native segmented p50 / p95 | exact p50 / p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 836 / 1,105 µs | 838 / 1,045 µs | 1,012 / 1,156 µs | — | 61,509 / 65,562 µs |
| 500 | 1,618 / 1,700 µs | 1,625 / 1,939 µs | 2,000 / 2,255 µs | 2,770 / 2,997 µs | 61,582 / 64,770 µs |
| 1,000 | 2,851 / 2,955 µs | 2,865 / 3,280 µs | 3,674 / 4,813 µs | — | 61,193 / 62,320 µs |

*Native was timed only at budget 500.*

At 50K × 128, budget-500 p50 was 925 µs external direct, 939 µs vendored,
1,013 µs wrapper, 1,365 µs native, and 13,977 µs exact. At 10K × 768,
budget-500 p50 was 1,411 µs external direct, 1,433 µs vendored, 1,765 µs
wrapper, 1,318 µs native, and 10,325 µs exact. Clustered workloads were
similar: 50K × 768 budget-500 was 1,540/1,561/1,873/2,643 µs for external,
vendored, wrapper and native respectively.

The wrapper correction therefore holds on the cloud runner. At 50K × 768,
wrapper overhead over the external direct path was approximately 22% at budget
500, not 43×. External and vendored direct paths differed by less than 2% in
that cell. Native segmentation was slower than the corrected wrapper at 50K,
although it remained faster than the wrapper at 10K.

### Persistence and structural sharing

Native persisted bytes were 4,051,344 at 50K × 128 and 22,726,544 at 50K ×
768. The corresponding save-plus-open loops took 24.8 ms and 111.3 ms. The
artifact's printed `reopen_us` measures only construction of the in-memory
historical view; actual segment opening occurred inside the save loop, so an
isolated native reopen time was not captured. External persisted bytes and
external save/reopen timings were not measured in this workflow.

The native harness exercised selective membership and persisted segment reopen,
and local prototype tests verified corruption rejection, exact score bits and
`Arc` structural sharing. The cloud run did not publish real historical
manifests, measure newly encoded vectors, compare duplicated versus shared
bytes, or verify a multi-version publication lifecycle.

### Correctness and missing measurements

All eight cloud cells reported matching external/vendored candidate IDs,
approximate score bits and exact reranked score bits at budgets 200, 500 and
1,000. Native membership and duplicate-ID behavior remain covered by the six
local prototype tests. The cloud harness did not emit recall values, so no
cloud recall conclusion can be drawn from this run; the earlier Phase 3 recall
results remain the only cloud recall evidence. It also did not emit native
construction time, per-engine RSS, parallel throughput, or incremental version
publication timings. Exact search was timed, but only as the exhaustive oracle
path.

The existing Phase 3 workflow also matched the shared source paths and ran
incidentally on this checkpoint (`50131911913`, 82 seconds); CI itself was
skipped. No additional benchmark was launched after the authorized Phase 4
run.

### Phase 4 conclusion

The validation confirms that the wrapper defect—not vendoring—caused the Phase
3 latency anomaly. The pinned external and vendored kernels preserve matching
performance and result bits when called through equivalent paths. Native
segmentation has measurable small/medium-workload benefits but no demonstrated
50K advantage and no completed incremental historical publication measurement.
Do not replace the production backend or adopt the native engine yet. Resolve
the missing recall/persistence/incremental metrics and complete the upstream
unsafe-code review before making a production integration decision.

## Phase 5 historical structural-sharing checkpoint

The Phase 4 documentation is committed locally as `687944b`; no new cloud run
was launched for this phase. The historical harness in
`benchmarks/native-compressed-phase5` uses real `VersionStore` manifests,
ObjectStore `put_batch` and `publish_version` calls. It compares independent
compressed indexes, one shared `TurboVecVersionedIndex`, and native immutable
segments with explicit per-version membership. Replacements are cumulative and
disjoint by deterministic slot, so ObjectStore reuse and newly encoded vectors
are observable rather than simulated.

A local 1K × 128 release smoke run with two 10%-replacement versions reported:

| architecture | representative result |
| --- | --- |
| ObjectStore publication | 1,000 new vectors initially, then 100 new vectors; 54,452 new bytes for the second version |
| independent compressed indexes | 263,788 bytes per version; 527,576 bytes total; recall@10 1.00 |
| shared versioned index | 273,516 bytes; build 19 ms; reopen 23 ms; recall@10 1.00 |
| native immutable segments | 573,100 shared bytes; 100 newly encoded vectors on v1; recall@10 1.00 |

The shared versioned API's p50 search was 24–30 ms on this small fixture because
`TurboVecVersionedIndex::search` resolves canonical payloads from ObjectStore
for each query. Independent prepared-index search was about 0.27 ms and native
prepared-segment search about 0.57 ms. This is a retrieval-path distinction,
not evidence that either architecture has worse compressed kernels. Native view
assembly was approximately 5–8 ms in the same smoke run. No evidence-supported
query-preprocessing or merge-allocation optimization has been accepted yet;
TurboVec exposes no reusable prepared-query object, and changing that boundary
would be a separate design decision.

The updated 1K x 128 smoke fixture measured shared-version p50 at 28.6-29.3 ms,
independent prepared-index p50 at 0.45-0.46 ms, and native prepared-segment
p50 at 0.61-0.91 ms (fresh versus reopened). Native derived-segment opening
took 11.8 ms for the base plus replacement files and reported
`native_reencoding=false`; fresh and reopened native searches returned
identical IDs and exact score bits. The earlier 24-30 ms and 0.27/0.57 ms
figures were from the smaller pre-reopen smoke run.

The harness now has deterministic `spread`, `clustered`, and duplicate-heavy
fixtures. A 200 x 32 duplicate-heavy smoke run stored 70 physical objects for
200 logical rows, then 20 changed rows as 20 new objects; both versions reported
recall@10 1.000 and fresh/reopened parity. A matching clustered smoke run also
reported recall@10 1.000 and exact score-bit parity. These are correctness
diagnostics, not claims about cloud-scale throughput.

### Segmented overhead investigation

The matched Phase 4 release run remains the strongest attribution evidence: at
50K x 768 and budget 500, external TurboVec was 1.618 ms p50, the corrected
wrapper was 2.000 ms, and native segmentation was 2.770 ms. At 10K x 768 the
same paths were 1.411, 1.765, and 1.318 ms, so the segmented path is not
uniformly slower. Source-level tracing and the small smoke runs identify the
additional work as a membership mask and segment traversal for each immutable
segment, a compressed-kernel call per segment, candidate collection and global
merge, followed by exact reranking. The current TurboVec API does not expose a
prepared query/rotation object, so query preprocessing cannot safely be shared
without changing that external boundary. No allocation or kernel change is
accepted on this evidence; the cloud harness will measure the complete path
with the same recall oracle rather than substituting a theoretical estimate.

The focused Phase 5 workflow is prepared in
`.github/workflows/native-compressed-phase5.yml` but has not been launched. It
prioritizes 50K × 768 with 2, 5 and 10 retained versions and 5%/10% cumulative
replacement, records per-version ObjectStore publication, independent/shared/
native persistence, reopening, average recall, exact scores, membership and
RSS, and keeps a 100-minute cutoff. Phase 3 and Phase 4 jobs now require
distinct commit-message triggers, preventing unrelated research pushes from
running them. The Phase 5 job alone accepts the Phase 5 trigger message.

The duplicate-heavy and clustered fixture coverage is now present in the local
diagnostic path and in the prepared workflow. Remaining limitations are
cloud-scale historical measurements, complete per-engine peak-memory
accounting, component-level kernel profiling, and the full upstream unsafe-code
severity review. The 77 imported Clippy findings and interrupted upstream test
matrix remain unchanged.

## Phase 5 takeover, shared-index diagnosis, and local preflight

This checkpoint was reviewed from the actual working tree on
`research/native-compressed-20261217`. `HEAD` was `687944b`. The remote
research branch remained at the Phase 4 commit `58bd793`. Uncommitted Phase 5
files were the harness, workflow, Phase 3/4 job guards, and this note. Generated
`target/` directories were present locally and were not treated as source.
`AGENTS.md` still describes an earlier crate state; the code and this research
note are the current record of search, storage and TurboVec integration.

### Shared-index latency cause

The earlier 28.6–29.3 ms shared-index figure was not a compressed-kernel
result. `TurboVecVersionedIndex::search` selected candidates from the shared
generation, then reranked each candidate with `ObjectStore::get_direct`. That
call opens the segment file, reads the header, seeks to one record, and hashes
that payload. Independent and native searches reranked from in-memory
collections, so the comparison mixed two retrieval contracts.

A local 1K × 128 diagnostic on this machine, before any correction, measured:

| path | p50 |
| --- | ---: |
| independent prepared search, budget 200 | 0.89–2.30 ms |
| shared versioned search, budget 200 | 58–88 ms |
| 200 sequential `get_direct` calls | 54–64 ms |
| 200 `File::open` calls of the same segment | 31–48 ms |
| one open plus 200 seek/read records | 5.3–5.4 ms |
| SHA-256 of 200 payloads | 3.1 ms |
| 200 in-memory dots | 0.24 ms |

The same smoke run of the uncorrected Phase 5 harness measured shared search
at 60.4 ms and 78.0 ms. Membership-map rebuild was about 0.5 ms. Exhaustive
exact scan was about 1.7–2.5 ms. The dominant unnecessary work was reopening
the same segment once per candidate. Per-object hash checks were retained.

### Correction

`ObjectStore::read_direct_payloads` now applies the `get_direct` contract to a
list of ids and opens each needed segment once. It still does not check
neighbouring objects or the segment trailer. `TurboVecVersionedIndex::search`
uses that batch for candidate reranking. `search_prepared` reranks the same
candidates from a prepared in-memory collection so the disk and RAM contracts
can be reported separately. `get` remains the whole-segment check. A regression
test checks batched payloads against `get_direct`, neighbour-damage behaviour,
truncation, and a missing id.

After the correction, a later diagnostic on a quieter machine measured shared
search at 2.645 ms and 200 sequential `get_direct` calls at 11.360 ms. Those
two runs are not a matched before/after pair; they show that batched search is
no longer dominated by one file open per candidate.

### Updated local smoke measurements

These are local diagnostic results, not cloud claims. The harness now times
budgets 200 and 500 for every architecture, emits p50, p95, recall@10 and QPS,
and fails if recall is missing. Native view-assembly time no longer includes
the later search loops.

1K × 128 spread, two versions, 10% replacement, 20 queries:

| architecture | budget 200 p50 | budget 500 p50 | recall@10 |
| --- | ---: | ---: | ---: |
| independent prepared | 0.311–0.433 ms | 0.618–0.700 ms | 1.000 |
| shared disk, batched direct reads | 2.460–3.925 ms | 6.168–8.449 ms | 1.000 |
| shared prepared, in-memory rerank | 0.427–0.504 ms | 0.678–0.869 ms | 1.000 |
| native fresh / reopened | 0.257–0.398 ms | 0.494–0.557 ms | 1.000 |

Exact score bits matched. Native reopen reported `native_reencoding=false`.
A 200 × 32 clustered smoke and a 200 × 32 duplicate-heavy smoke also reported
recall@10 1.000. The duplicate fixture stored 70 physical objects for 200
logical rows. Isolated process high-water RSS is implemented for Linux; this
Windows smoke printed `hwm_kib=0` because the host is not Linux.

The current shared production API still rebuilds one generation from the
requested manifests. The harness labels that rebuild. Native segmentation
encodes unreplaced base rows plus replacement rows. Independent indexes are
rebuilt per version.

### Workflow isolation and cloud gate

Phase 3 and Phase 4 workflows now match only their own workflow file and
harness, and their jobs still require distinct commit-message triggers. Phase 5
matches its workflow, harness, prototype, and shared crate paths, and runs only
for `research: trigger native compressed phase5 benchmark`. CI remains skipped
on pushes to this research branch. Documentation-only changes do not match the
Phase 5 path filter.

The first Phase 5 trigger push, commit `4044677`, did not start a runner.
GitHub rejected the workflow files because the job `if:` values contained an
unquoted `research:` colon. Those 0-second failures produced no artifacts.
The guards were then quoted, committed as
`49b6a6e411827ddbc8c1a0c3bffca61ceac05c67`, and pushed. The owner confirmed
included Actions allowance and spending protection. Token scopes and billing
settings were not changed.

Local checks for the pre-cloud checkpoint: `cargo fmt --all -- --check`, root
Clippy with `-D warnings`, `cargo test --locked` (207 lib tests, harness
suites and doctests), `cargo build --locked`, six prototype tests, Phase 5
Clippy, and `git diff --check`. The full upstream TurboVec suite and the 77
imported Clippy findings remain incomplete.

## Phase 5 cloud validation (run 50182806899)

The authorized Phase 5 job completed successfully on commit
`49b6a6e411827ddbc8c1a0c3bffca61ceac05c67` in 34 minutes 25 seconds. It used
one standard Ubuntu 24.04 runner with two vCPUs, 7.75 GiB RAM, an AMD EPYC
7763 host and AVX2, with Rust `1.100.1`. Phase 3, Phase 4 and CI were skipped
on that push. The internal 100-minute cutoff was not reached. Estimated
included compute at $0.006 per minute is about $0.21, below the $0.72 cap.
No second Phase 5 job was launched.

The artifact `native-compressed-phase5-50182806899-1` is retained at
`[local path redacted]`.
GitHub recorded digest
`sha256:1c4cc5fab97b28196efe8a3ee106853425bb2fece26371a8cf7ab164e2d2ba8d`.
The four uploaded files are `environment.txt`, `source-sha256.txt`,
`measurements.csv` and an empty `benchmark.log`. The recorded `Cargo.lock`
and Phase 5 harness `Cargo.toml` hashes match this tree. The recorded root
`Cargo.toml` hash matches the Git blob at `49b6a6e`; the Windows working copy
differs only by CRLF line endings.

### Artifact completeness

All eight planned 50K × 768 cells finished with `status=0`:

- spread, 5% replacement, 2 / 5 / 10 versions
- spread, 10% replacement, 2 / 5 / 10 versions
- clustered, 10% replacement, 2 versions
- duplicates, 10% replacement, 2 versions

Each cell emitted `schema=phase5-v2`, 50 queries, budgets 200 / 500 / 1,000,
recall@10, p50, p95 and QPS. There are 570 recall lines and no
`stop,reason=internal_deadline` or `schema_error` rows. Every independent and
native search reported `fresh_reopened_parity=true`. Every shared search
reported `exact_score_bits=true`. Every native version reported
`base_ptr_eq=true` and `native_reencoding=false`. Every published manifest
reported `manifest_verified=true`.

This runner is not the Phase 4 Intel host. Absolute latencies from the two
runs are therefore not a matched comparison. The architectural comparison
below uses only this Phase 5 artifact.

Independent and native searches rerank from in-memory rows. Shared
`shared_disk` reranks through batched `ObjectStore::read_direct_payloads`.
Shared `shared_prepared` uses the same candidate mask and reranks from a
prepared collection. Those two shared contracts are reported separately.

### Recall

On the six spread cells and the duplicate-heavy cell, every architecture
reported recall@10 1.000 at budgets 200, 500 and 1,000.

The clustered cell did not. Independent and shared recall matched each other:

| version | budget 200 | budget 500 | budget 1,000 |
| --- | ---: | ---: | ---: |
| v0 independent / shared | 0.728 | 0.904 | 0.970 |
| v1 independent / shared | 0.768 | 0.910 | 0.970 |
| v0 native reopened | 0.758 | 0.912 | 0.976 |
| v1 native reopened | 0.644 | 0.830 | 0.930 |

Native historical search on clustered v1 was worse than the production
TurboVec paths at every measured budget. Exact score bits still matched the
returned hits, so the loss is candidate selection across immutable segments,
not rerank arithmetic.

### Search latency on the priority spread workload

Last-version budget-200 p50, averaged over the six spread cells:

| path | mean p50 | range |
| --- | ---: | ---: |
| independent prepared | 3.519 ms | 3.461–3.555 ms |
| native reopened | 5.474 ms | 4.912–6.681 ms |
| shared prepared, in-memory rerank | 12.801 ms | 12.144–13.546 ms |
| shared disk, batched canonical reads | 14.462 ms | 13.511–15.809 ms |

Representative last-version figures:

| cell | independent p50 / p95 / QPS | native reopened p50 / p95 / QPS | shared prepared p50 / p95 / QPS | shared disk p50 / p95 / QPS |
| --- | --- | --- | --- | --- |
| 5% × 10 versions, budget 200 | 3.482 / 4.366 ms, 276.5 | 6.681 / 7.031 ms, 145.9 | 13.546 / 17.447 ms, 71.0 | 15.809 / 18.714 ms, 63.5 |
| 5% × 10 versions, budget 500 | 5.464 / 6.081 ms, 178.3 | 7.802 / 8.088 ms, 125.6 | 18.337 / 24.473 ms, 55.1 | 20.338 / 22.487 ms, 50.3 |
| 10% × 10 versions, budget 200 | 3.461 / 3.698 ms, 278.3 | 4.912 / 5.089 ms, 201.4 | 12.144 / 14.981 ms, 79.8 | 13.511 / 16.198 ms, 71.6 |
| 10% × 10 versions, budget 500 | 5.451 / 5.805 ms, 178.8 | 5.848 / 6.306 ms, 166.8 | 14.655 / 19.013 ms, 64.5 | 18.312 / 22.719 ms, 52.7 |

Independent search stayed near 3.5 ms p50 at budget 200 regardless of retained
version count. Native search was about 1.4–1.9× slower than independent.
Shared prepared search was about 3.5× slower than independent even after
removing disk retrieval. Disk retrieval added roughly 1–3 ms on top of the
prepared shared path. The earlier ~29 ms local shared-index figure is not
reproduced here; batched direct reads removed the per-candidate file open.
The remaining shared cost is the union generation plus per-query membership
mask.

On the duplicate-heavy cell, independent v1 budget-200 p50 was 1.896 ms and
shared prepared was 6.377 ms. Native remained about 5.3 ms and did not gain
from content duplication.

### Historical publication, encoding and storage

Canonical ObjectStore publication is common to every architecture. A 50K ×
768 base version wrote 155,200,052 object bytes. Each later 5% version added
7,760,052 bytes and 2,500 new objects; each 10% version added 15,520,052
bytes and 5,000 new objects. Incremental put-plus-publish was about 1.5–2.1 s.
Ten spread versions occupied 225,040,520 object bytes at 5% and 294,880,520
bytes at 10%. The duplicate fixture stored 17,500 physical objects for 50,000
logical base rows.

Derived compressed storage after the retained versions:

| cell | independent indexes | shared generation | native segments |
| --- | ---: | ---: | ---: |
| spread 5% × 2 | 43,666,648 | 22,881,772 | 22,880,428 |
| spread 5% × 10 | 218,333,240 | 31,281,772 | 37,343,180 |
| spread 10% × 10 | 218,333,240 | 40,730,220 | 46,059,212 |
| duplicates 10% × 2 | 18,466,648 | 10,287,980 | 23,848,876 |

Independent indexes re-encoded 50,000 vectors for every version and reused
none. One independent rebuild took about 0.55–0.67 s, plus about 40–58 ms to
save and 0.24–0.27 s to reopen. Ten independent 5% versions therefore spent
about 6 s of derived rebuild time and 218 MB of index files.

The shared generation reused content IDs already present in earlier
manifests, but the harness rebuilt the whole generation from the requested
versions (`rebuild=true`). That rebuild took 0.92 s for two versions and
1.32–1.71 s for ten versions. Shared reopen of the persisted generation took
45–141 ms.

Native segmentation encoded only new replacement rows after v0. A 2,500-row
replacement took about 17 ms; a 5,000-row replacement took about 31–53 ms.
The unchanged base stayed shared (`reused_vectors=47500` or `45000`,
`base_ptr_eq=true`). Native reopen of all persisted segments took 115–227 ms
and did not re-encode. Native view assembly took about 7–11 ms. Native files
were slightly larger than the shared generation on spread history, and they
did not collapse duplicate payloads: the duplicate cell kept 23.8 MB of
native segments against 10.3 MB for the shared generation.

If canonical objects and derived indexes are both retained, ten spread 5%
versions occupy about 443 MB with independent indexes, 256 MB with the shared
generation, and 262 MB with native segments.

### Memory and reopening

Isolated Linux high-water RSS, spread cells:

| retained versions | independent | shared | native |
| ---: | ---: | ---: | ---: |
| 2 | 985,256–985,308 KiB | 976,076–1,007,176 KiB | 1,274,024–1,299,620 KiB |
| 5 | 1,537,460–1,537,476 KiB | 1,518,040–1,621,996 KiB | 1,781,776–1,903,288 KiB |
| 10 | 2,428,288–2,448,084 KiB | 2,414,676–2,634,564 KiB | 2,669,528–2,947,584 KiB |

Native peak memory was the highest in every cell. The parent process also
kept prepared collections while publishing history; after ten versions that
process RSS exceeded 2.1 GiB before the isolated children ran. Complete
reopening of one independent index was about 0.25 s. Complete reopening of
the shared generation was 0.05–0.14 s. Complete reopening of the native
segment set was 0.12–0.23 s.

### Production architecture recommendation

Keep the pinned TurboVec backend, the canonical ObjectStore and VersionStore,
and exact `f64` reranking as the production search architecture. Do not
replace that backend with native immutable segmented indexes.

The measured historical benefit of sharing is real. After ten 50K × 768
versions, independent derived indexes grew to 218 MB while the shared
generation stayed at 31–41 MB. Native segments achieved a similar sharing
result, and they created a new historical version by encoding only the
changed rows. That publication advantage is not enough to adopt the
prototype.

Independent prepared TurboVec search was the fastest path on this runner and
kept recall@10 1.000 on spread and duplicate workloads. The existing shared
generation preserved the same recall as independent indexes, including on the
clustered fixture, and it reused duplicate content. Native historical search
lost recall on clustered v1, used more memory, stored duplicate rows without
content sharing, and remains a research format without the production
integrity and recovery path.

Use independent prepared TurboVec indexes when query latency is the
priority. Use the existing shared-generation index when retained historical
storage matters more than the extra shared-search milliseconds. Keep disk-
backed shared search on the batched canonical-read path, and report it
separately from prepared in-memory search. Do not adopt native segmentation
as the production backend.

This recommendation does not start Phase 6, replace the production backend
on `main`, merge, or publish the repository. A later approved task could
narrow the shared-generation mask and rebuild cost. It should not begin from
this checkpoint.

Remaining limitations: one cloud run on one AMD host; no concurrent query
load; clustered recall below 1.000 at these budgets for every architecture;
shared generation still rebuilt rather than updated in place; native
duplicate-content sharing unimplemented; full upstream TurboVec tests and
the imported Clippy findings still incomplete.

## Phase 5 closure

The owner accepted the Phase 5 research on 2026-12-18. Native immutable
segmented compressed search is retired from active production development.
The prototype, vendored TurboVec research copy, parity harnesses,
experimental workflows, unsuccessful workflow attempts, and Phase 5
artifacts are preserved as engineering evidence and for possible future
research. They are not deleted.

Rejecting native segmentation does not freeze the external TurboVec crate as
the permanent production dependency. The remaining production objective is
an internally maintained TurboVec-derived compressed-search engine,
integrated with content-addressed historical storage, subject to safety,
licensing and compatibility validation. Independent prepared indexes remain
the latency-sensitive path. Shared-generation indexes remain the
storage-efficient historical path.

## Phase 6 integration note

The production-candidate engine now lives in `crates/turbovec`. Its `src/`,
`tests/` and `LICENSE` match the audited upstream revision. The research copy
in `benchmarks/native-compressed-vendored` is unchanged. The local upstream
TurboVec suite completed on this branch: 176 library tests, the integration
binaries, and 5 doctests passed. Clustered recall on the Phase 5 fixture
remains below 1.000 at budgets 200, 500 and 1000; see
`docs/search-configuration.md`. Production promotion of the integration
branch still requires review.
