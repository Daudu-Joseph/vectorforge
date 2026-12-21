# Public-alpha search integration

This note records the approved production integration of explicit search
policies. It is not a public release, a merge, or a completed cloud
validation. Default candidate budgets remain 200 and 500.

The approved proposal is
`f6d044860d07a7b5a03f1ac5d4393832a4235b31`. Previous research commits,
failed-run evidence, stash `phase7-tracked-backup` and worktree
`[local path redacted]` were preserved.

## Implemented policies

- Fast: existing 200-candidate ForgeSearch path, then sequential `f64` rerank.
- Standard: existing 500-candidate ForgeSearch path, then sequential `f64` rerank.
- High recall: ForgePrecision exhaustive compressed shortlist, then sequential `f64` rerank.
- Exact: ForgeExact sequential `f64` scan.

ForgePrecision size 3,000 is the approved default. The effective
shortlist is bounded by eligible unique contents. Explicit sizes remain
available, including 2,000. This is not a recall guarantee.

Existing `search(..., TurboVecConfig)` methods remain. New entry points are
`search_with_policy` and `search_prepared_with_policy`. There is no automatic
workload routing. `SearchPolicy` is the seam for a future planner.

Adaptive collection stays behind `research-adaptive-collector`. The GloVe
budget-500 recovery rows remain:

```text
internal_turbovec budget=500 recall=1.0000 e2e_p50_ms=2.748
adaptive_collector budget=500 recall=1.0000 e2e_p50_ms=0.566
```

Those figures apply to one 50,000-vector subset, 100 queries and one runner.

The bounded SIMD verifier remains experimental. Canonical storage formats
are unchanged.

## Local checks

```text
cargo fmt -p vectorforge -- --check
FMT_EXIT=0
cargo clippy --all-targets --target-dir target --jobs 4 -- -D warnings
CLIPPY_EXIT=0
cargo test --target-dir target --jobs 4
LINK : fatal error LNK1102: out of memory
TEST_EXIT=101
cargo test --target-dir target --jobs 1
211 unit, 8+8+9+12+8 integration, 3 doctests
TEST_EXIT=0
cargo build --target-dir target --jobs 1
BUILD_EXIT=0
```

The AVX-512 oracle, staged planes recall, scalar fallback suite and any
large matrix belong on the prepared cloud workflow. That workflow is not
dispatched in this checkpoint.

## Remaining release blockers

- Native AVX-512 collector oracle on a planes-capable runner.
- Staged planes-search recall against exhaustive compressed scoring.
- Cloud execution of the scalar fallback and safety-hardening tests.
- ARM NEON coverage on `ubuntu-24.04-arm`, or an honest `not_executed`
  record if that runner is unavailable.
- Cloud confirmation of persistence, historical integrity and memory
  after this API change.
- Sanitizer and Miri runs of the scalar contracts. Miri cannot validate
  SIMD instructions.
- Maintainer confirmation of included compute allowance and paid-spending
  protection, then separate authorization to dispatch.

Run `50509589079` is a **partial** validation of `355d34c`. Library,
classic collector oracle, staged-job execution, and historical/policy
tests passed. Scalar, ARM, Miri, and AddressSanitizer failed before the
tests ran: `crates/turbovec/Cargo.lock` was gitignored, so
`--manifest-path crates/turbovec/Cargo.toml --locked` could not resolve.

Job-minute accounting: GitHub bills each job rounded up to a whole
minute. Timeout sums (75, then 90, then 125) are caps, not consumption.
Run `50509589079` used about **9 Linux x64 minutes + 1 ARM minute**
(~$0.059), not 125 minutes.

The recovery workflow is `.github/workflows/public-alpha-recovery.yml`.
Timeout sum **85** job-minutes. Expected billed use is far lower if jobs
finish in a few minutes each.

Matched run `50514424130` at `1c56689` completed the 50,000-row clustered
and near-identical ForgePrecision comparison. Production
`SearchPolicy::high_recall()` is exhaustive compressed candidate
selection. `SearchPolicy::HighRecallCompressed` is an alias.
