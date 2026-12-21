#!/usr/bin/env bash
set -euo pipefail
result_dir="${RUNNER_TEMP:-/tmp}/vectorforge-phase7j-historical/results"
mkdir -p "$result_dir"
binary="benchmarks/advanced-search-phase7g/target/release/vectorforge-advanced-search-phase7g"
log="$result_dir/measurements.log"
: > "$log"

export PHASE7G_OUT="$result_dir"
export PHASE7G_DIM=768
export PHASE7G_QUERIES=100
export PHASE7G_THREADS="$(nproc)"
export RAYON_NUM_THREADS="$(nproc)"

PHASE7G_MODE=historical PHASE7G_ROWS=50000 PHASE7G_FIXTURE=near "$binary" | tee -a "$log"

need() {
  local pattern="$1"
  if ! grep -q "$pattern" "$log"; then
    echo "incomplete,missing=$pattern" | tee -a "$log"
    return 1
  fi
}

need "historical_profile fixture=near size=4000"
need "historical fixture=near name=phase7g_d_prepared size=4000"
need "historical fixture=near name=phase7g_d_disk size=4000"
echo "complete" | tee -a "$log"
