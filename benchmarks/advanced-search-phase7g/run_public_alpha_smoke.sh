#!/usr/bin/env bash
set -euo pipefail
result_dir="${RUNNER_TEMP:-/tmp}/vectorforge-public-alpha-recovery-smoke/results"
mkdir -p "$result_dir"
log="$result_dir/measurements.log"
: > "$log"

{
  echo "begin,performance-smoke"
  echo "baseline_note=run 50509589079 oracle collector_oracle 10 tests finished in 11.40s release"
  echo "smoke_note=one release collector-oracle cell, not the full research matrix"
  echo "latency_note=process wall time is not search p50 or p95"
  cargo test --locked --release --manifest-path crates/turbovec/Cargo.toml --lib candidate_budgets_through_two_hundred -- --list
  start=$(date +%s.%N)
  python3 benchmarks/advanced-search-phase7g/run_with_memory.py performance-smoke cargo test --locked --release --manifest-path crates/turbovec/Cargo.toml --lib candidate_budgets_through_two_hundred -- --nocapture
  end=$(date +%s.%N)
  python3 - "$start" "$end" <<'PY'
import sys
start = float(sys.argv[1])
end = float(sys.argv[2])
print(f"smoke_elapsed_sec={end - start:.3f}")
PY
  echo "performance_smoke=executed"
  echo "complete"
} | tee -a "$log"
