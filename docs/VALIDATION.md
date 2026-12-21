# Validation evidence

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](benchmarks/run-50678640229/README.md).

This page separates run-level success from the individual jobs inside failed workflow runs. A failed overall workflow can contain valid passing jobs; it does not make every passing job invalid. Conversely, a passing workflow status does not imply an unavailable architecture or an unexecuted branch was tested.

## Final functional and benchmark checks

| Run | Revision | Result |
| --- | --- | --- |
| [50676900267](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50676900267) | `a955eb97ea05c427e7cbaf6ddeec019b751eacba` | All-features release library: 229 passed, 0 failed, 1 ignored. Five doctests passed. Native planes reconstruction passed on Intel Xeon Platinum 8573C. Smoke executable ran, but CSV parsing failed on an unquoted comma; no full matrix was accepted. |
| [50678640229](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50678640229) | `e6edd44a178fec19a800e55d1236e9000fbac98c` | Corrected CSV smoke passed with 28 data rows; full matrix passed with 78 rows. Artifact set is preserved in [`benchmarks/run-50678640229`](benchmarks/run-50678640229/). |

The full matrix ran on a two-vCPU Azure Linux x64 VM with AMD EPYC 7763. It records CPU feature classification but not actual runtime-kernel entry. The native reconstruction observation came from the earlier Intel runner. These two runs do not show cross-vendor score consistency.

## Earlier integrated safety and architecture evidence

Run [50558249380](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50558249380) tested commit `006dfc901e67283fa20adc116ca6f642041dfc8b`. It ended as a failed workflow, with 9 jobs passing and 2 failing:

| Job | Result | Limits |
| --- | --- | --- |
| Integrated Linux | Passed: 545 combined default/no-default checks, plus fmt, Clippy, docs, examples, and release builds | Ubuntu x64 AMD EPYC 9V74, two vCPUs |
| Integrated Windows | Passed: 543 combined default/no-default checks, plus fmt, Clippy, docs, examples, and release builds | Windows 2025 x64, AMD, two vCPUs |
| TurboVec ordinary tests | 249 passed | 25 targets on Linux x64 |
| Durability/corruption tests | 91 passed | 13 targets on Linux x64; these are process and format tests, not a power cut |
| Large-memory tests | 4 passed | Peak process-tree RSS 695,552 KB |
| AddressSanitizer | 15 safety tests and 2 exact4/VNNI regressions passed | Instrumented binary was confirmed; Intel/host-specific coverage was not implied |
| Miri | 4 scalar contracts passed | Miri did not execute SIMD instructions |
| ARM64/NEON | 18 tests passed | Ubuntu ARM64, Neoverse-N2, two vCPUs |
| Vendor fingerprint | Passed on assigned x64 host | AMD-only; not a cross-vendor comparison |
| All-features TurboVec library test | Failed: 218 passed, 2 failed | Included the original 50k parity failure and k=7149 collector failure |
| Production benchmark | Failed before measurements | Harness compilation errors; produced no matrix |

Native planes reconstruction reported `not_executed` on that run because its host did not provide the required cache layout. The separate later Intel reconstruction pass is the accepted native-layout evidence.

The original failure logs and arrays remain in the workflow run artifacts and source regression tests. The original full-suite k=7149 failure is not erased by later passes. A missing lock around a test-global fallback flag was a plausible shared-state race; the historical root cause remains unconfirmed.

## Focused search-path runs

| Run | Result and meaning |
| --- | --- |
| [50615657832](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50615657832) | Reproduced the 50k k=10 mismatch in normal and forced-VNNI paths. Forced scalar, AVX2, and AVX-512 LUT passed. The independent score replay had zero mismatches but was unpruned and separate from the failing filtered execution. |
| [50622986912](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50622986912) | Established staged approximation candidate loss and exposed a two-worker diagnostic expectation mismatch. One-worker/exhaustive collector tests passed. The trace issue was instrumentation, not evidence of a second algorithm defect. |
| [50625588194](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50625588194) | Focused k=7149 and staged-path tests passed on AMD EPYC 9V74. A pass on that host does not prove the historical failure resolved on every host. |

## What remains unproven

- Broad AMD/Intel or multi-vendor byte and score consistency. The final policy matrix uses one AMD runner; the earlier Intel run validates a different path and workload.
- Runtime kernel for the final matrix. Feature classification is not a kernel-entry trace.
- Power-loss durability, filesystem-wide atomicity, and all failure timing points.
- Recall beyond the exact generated and subset embedding fixtures.
- The historical root cause of the parallel k=7149 failure.
- Comprehensive architecture coverage beyond the specific Linux, Windows, ARM64, Intel planes, Miri scalar, and instrumented sanitizer jobs listed above.

## Implementation evidence map

| Claim area | Primary records | Evidence boundary |
| --- | --- | --- |
| Exact search uses widened `f64` arithmetic and deterministic ties | [`vectorforge-v0.1-draft.md`](specs/vectorforge-v0.1-draft.md), [`0001-exact-oracle-f64.md`](adr/0001-exact-oracle-f64.md), [`src/lib.rs`](../src/lib.rs) | Exact for stored rows and implemented metrics; not infinite precision |
| Collection persistence and recovery are implemented | [`collection-file.md`](specs/collection-file.md), [`persistence-recovery.md`](specs/persistence-recovery.md), [`0004-collection-binary-v1.md`](adr/0004-collection-binary-v1.md) | Process interruption evidence does not establish power-loss durability |
| Content identity hashes canonical vector bits | [`content-identity-v1.md`](specs/content-identity-v1.md), [`0006-content-identity.md`](adr/0006-content-identity.md) | SHA-256 identifies bytes; it does not authenticate data or establish embedding provenance |
| Packed collections deduplicate identical vector bits | [`packed-collection-v1.md`](specs/packed-collection-v1.md), [`packed-storage-benchmark.md`](research/packed-storage-benchmark.md), [`0007-packed-objects.md`](adr/0007-packed-objects.md) | Measured duplicate rates are synthetic; small or all-unique records can grow |
| Immutable segments and named manifests support historical exact search | [`object-segment-v1.md`](specs/object-segment-v1.md), [`collection-manifest-v1.md`](specs/collection-manifest-v1.md), [`named-versions-v1.md`](specs/named-versions-v1.md), [`historical-retrieval-benchmark-results.md`](research/historical-retrieval-benchmark-results.md) | Benchmark modes and cache conditions differ; there is no automatic version cache |
| HNSW was implemented and evaluated, then deprioritized | [`hnsw-performance-benchmark-results.md`](research/hnsw-performance-benchmark-results.md), ADRs [0013](adr/0013-hnsw-layout.md) through [0015](adr/0015-hnsw-search.md) | Recall and connectivity results are workload-specific; implementation remains for compatibility and history |
| TurboVec integration retains upstream provenance and exact reranking uses canonical values | [`0016-internal-turbovec-engine.md`](adr/0016-internal-turbovec-engine.md), [`attribution.md`](attribution.md), [`public-alpha-integration.md`](research/public-alpha-integration.md) | Exact reranking cannot recover candidates omitted earlier |
| Final benchmark contains 78 rows, three rounds, and five policies | [Run 50678640229 archive](benchmarks/run-50678640229/README.md), [normalized CSV](benchmarks/run-50678640229/measurements.csv), [workflow source](../.github/workflows/pre-release-comprehensive.yml) | One synthetic workload family on one AMD Linux runner; no broad cross-vendor or universal-performance claim |

At checkpoint `e6edd44a178fec19a800e55d1236e9000fbac98c`, 123 commits were reachable across local refs and 116 from the accepted research branch. Seven additional commits comprised five from the alternate HNSW research line and two retained local backup commits. Before this documentation revision, the repository contained 55 research notes, 16 ADRs, and 9 specifications. Inventory counts do not imply independent experiments or decisions. See [`ENGINEERING_HISTORY.md`](../ENGINEERING_HISTORY.md), [`EXPERIMENT_INDEX.md`](../EXPERIMENT_INDEX.md), and [`docs/adr/README.md`](adr/README.md).
