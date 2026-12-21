# Public-alpha safety and ForgePrecision resolution

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](../benchmarks/run-50678640229/README.md).

This note records the diagnosis of recovery run
[50511763073](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50511763073)
on `619fd322b0bd73b2e29d5153d7281ba7ab6b8f90`. It is not a dispatch,
merge, or production default change.

Accepted from that run: scalar fallback, ARM NEON, Miri scalar, and the
native AVX-512 collector oracle. AddressSanitizer on that run is not
accepted: the test binary was not instrumented.

## exact4_sum root cause

The two mismatches were the same AVX-512 VNNI bias defect, not sanitizer
noise.

`exact4_sum` on x86_64 takes `exact4_sum_avx512` when `avx512f`,
`avx512bw`, and `avx512vnni` are present. That kernel XOR-biases levels
by +128 for `vpdpbusd` and must add `Exact4.zero = -128 * Σ weights`.

Recovery ASan ran on Intel Xeon 6975P-C with VNNI. Scalar, ARM, and Miri
hosts did not take that kernel, so they passed.

Safety tests built `QueryPermuteDot` with `zero: 0`. Production
`build_permute_dot` already sets `zero: -128 * wsum`. The kernel then
returned the uncorrected unsigned product:

- Zero planes, unit weights, `level[0]=2`: scalar 128, kernel 8320 =
  `128 + 128*64`.
- Packed fixture, weights 3, dim 64: kernel − scalar = `128*192` =
  24576, matching 25086 versus 510.

`Exact4::new` now reconstructs `zero` from the kernel weight buffer so a
caller cannot omit the correction. Expected integer sums are unchanged.

Those construction tests did not run in the AVX-512 collector oracle, so
that oracle evidence remains valid. ARM, Miri, and scalar jobs did not
execute the VNNI kernel.

## AddressSanitizer recipe

Recovery used `RUSTFLAGS=-Zsanitizer=address` without `-Zbuild-std`.
`rustc --print cfg` showed `sanitize="address"`; `CARGO_CFG_SANITIZE` on
the test binary was `None`.

Corrected command (pinned nightly matching that run):

```text
RUSTFLAGS=-Zsanitizer=address RUSTDOCFLAGS=-Zsanitizer=address VECTORFORGE_REQUIRE_ASAN=1
cargo +nightly-2026-12-18 test -Zbuild-std --locked \
  --manifest-path crates/turbovec/Cargo.toml --lib safety_hardening \
  --target x86_64-unknown-linux-gnu
```

Instrumentation is confirmed with `nm` for `__asan_init` on the test
binary discovered from Cargo `--message-format=json` `compiler-artifact`
output (`target.name=turbovec`, `profile.test`, `kind` contains `lib`).
Do not guess `debug/deps`. Run 50514424130 compiled an instrumented
binary under `debug/build/turbovec/.../out/` and never executed tests
because the path guess failed.

Expected native VNNI `exact4` results are 128 and 510. If the runner
has no AVX-512 VNNI, record `not_executed`.

## ForgePrecision comparison plan

Workflow: `.github/workflows/public-alpha-resolution.yml`.

Jobs (timeout sum **55** minutes; expected about **12–25** billed minutes
if both finish):

| Job | Timeout | Expected | Workload |
| --- | ---: | --- | --- |
| Instrumented ASan | 25 | 8–15 min | `safety_hardening` with `-Zbuild-std` |
| ForgePrecision compare | 30 | 8–18 min | 50,000 × 768 clustered and near, 100 queries, sizes 500 / 2,000 / 3,000 |

The comparison binary measures staged `SearchPolicy::HighRecall`,
exhaustive compressed `SearchPolicy::HighRecallCompressed`, and
`SearchPolicy::Exact`. It prints recall@10, candidate coverage, e2e p50
and p95, candidate p50, rerank p50, throughput, CPU features, and
whether staged and compressed candidate sets differ on query 0.

If AVX-512 VBMI+VNNI is absent, the log states that the run is not
AVX-512 staged-pruning validation.

Matched run `50514424130` approved exhaustive compressed ForgePrecision
as the production HighRecall path. Size 3,000 is the default. Size 2,000
remains configurable. Fast and Standard are unchanged.

The close workflow is `.github/workflows/public-alpha-close.yml`.
Timeout sum **40** job-minutes (ASan 25, production-policy 15). Expected
about **8–18** billed minutes. It is not dispatched in this checkpoint.
