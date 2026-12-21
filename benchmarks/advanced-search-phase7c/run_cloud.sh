#!/usr/bin/env bash
set -u
result_dir="${RUNNER_TEMP:-/tmp}/vectorforge-phase7c/results"
mkdir -p "$result_dir"
binary="benchmarks/advanced-search-phase7c/target/release/vectorforge-advanced-search-phase7c"
deadline=$(( $(date +%s) + 6000 ))
log="$result_dir/measurements.log"
: > "$log"

run_step() {
  local label="$1"
  shift
  local remaining=$(( deadline - $(date +%s) ))
  if [ "$remaining" -le 0 ]; then
    echo "stop,reason=internal_deadline,next=$label" | tee -a "$log"
    return 1
  fi
  echo "begin,$label,remaining_s=$remaining" | tee -a "$log"
  "$@" | tee -a "$log"
}

export PHASE7C_OUT="$result_dir"
export PHASE7C_DIM=768
export PHASE7C_QUERIES=24

run_step "parity-4096" env PHASE7C_MODE=parity PHASE7C_ROWS=4096 "$binary" || exit 0
run_step "diagnose-clustered-4096" env PHASE7C_MODE=diagnose PHASE7C_ROWS=4096 PHASE7C_FIXTURE=clustered PHASE7C_QUERIES=8 "$binary" || exit 0

for fixture in clustered near spread duplicates magnitudes; do
  run_step "bench-50000-$fixture" env PHASE7C_MODE=bench PHASE7C_ROWS=50000 PHASE7C_FIXTURE="$fixture" "$binary" || exit 0
done

run_step "historical-clustered-50000" env PHASE7C_MODE=historical PHASE7C_ROWS=50000 PHASE7C_FIXTURE=clustered "$binary" || exit 0
run_step "historical-near-50000" env PHASE7C_MODE=historical PHASE7C_ROWS=50000 PHASE7C_FIXTURE=near "$binary" || exit 0
run_step "qjl-clustered-4096" env PHASE7C_MODE=qjl PHASE7C_ROWS=4096 PHASE7C_FIXTURE=clustered PHASE7C_QUERIES=8 "$binary" || exit 0

echo "complete" | tee -a "$log"
