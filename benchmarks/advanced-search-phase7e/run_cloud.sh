#!/usr/bin/env bash
set -euo pipefail
result_dir="${RUNNER_TEMP:-/tmp}/vectorforge-phase7e/results"
mkdir -p "$result_dir"
binary="benchmarks/advanced-search-phase7e/target/release/vectorforge-advanced-search-phase7e"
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

export PHASE7E_OUT="$result_dir"
export PHASE7E_DIM=768
export PHASE7E_QUERIES=100
export PHASE7E_THREADS=2

run_step "check" env PHASE7E_MODE=check "$binary"
run_step "bench-4096" env PHASE7E_MODE=bench PHASE7E_ROWS=4096 PHASE7E_FIXTURE=clustered PHASE7E_QUERIES=8 "$binary"

for fixture in clustered near spread duplicates magnitudes; do
  run_step "bench-50000-$fixture" env PHASE7E_MODE=bench PHASE7E_ROWS=50000 PHASE7E_FIXTURE="$fixture" "$binary"
  run_step "diagnose-50000-$fixture" env PHASE7E_MODE=diagnose PHASE7E_ROWS=50000 PHASE7E_FIXTURE="$fixture" "$binary"
  run_step "budget-on-50000-$fixture" env PHASE7E_MODE=budget PHASE7E_ROWS=50000 PHASE7E_FIXTURE="$fixture" "$binary"
  run_step "budget-off-50000-$fixture" env TURBOVEC_4BIT_PLANES=0 PHASE7E_MODE=budget PHASE7E_ROWS=50000 PHASE7E_FIXTURE="$fixture" "$binary"
  run_step "adaptive-50000-$fixture" env PHASE7E_MODE=adaptive PHASE7E_ROWS=50000 PHASE7E_FIXTURE="$fixture" "$binary"
  run_step "memory-50000-$fixture" env PHASE7E_MODE=memory PHASE7E_ROWS=50000 PHASE7E_FIXTURE="$fixture" PHASE7E_QUERIES=8 "$binary"
done

run_step "historical-clustered-50000" env PHASE7E_MODE=historical PHASE7E_ROWS=50000 PHASE7E_FIXTURE=clustered "$binary"
run_step "historical-near-50000" env PHASE7E_MODE=historical PHASE7E_ROWS=50000 PHASE7E_FIXTURE=near "$binary"
run_step "selective-50000" env PHASE7E_MODE=selective PHASE7E_ROWS=50000 PHASE7E_QUERIES=100 "$binary"

need() {
  local pattern="$1"
  if ! grep -q "$pattern" "$log"; then
    echo "incomplete,missing=$pattern" | tee -a "$log"
    return 1
  fi
}

need "check complete"
need "parity_slots"
need "hier_codebook_compat"
need "stage fixture=clustered name=shortlist"
need "stage fixture=clustered name=after_mid"
need "stage fixture=clustered name=rescore_input"
need "loss fixture=clustered"
need "name=alt_a_faithful4_shortlist"
need "name=alt_b_sq8_shortlist"
need "name=alt_c_hier_refine"
need "name=alt_d_exact_shortlist size=8000"
need "budget fixture=clustered name=planes_path budget=100"
need "budget fixture=clustered name=planes_path budget=4000"
need "adaptive_calib fixture=clustered"
need "adaptive fixture=clustered"
need "timing=optimized"
need "timing=instrumented"
need "timing=reconstructed"
need "name=exact_f64"
need "name=upstream_tv4"
need "name=phase6_internal"
need "name=faithful4"
need "name=sq8_avx2"
need "historical fixture=clustered name=independent"
need "historical fixture=near name=shared_disk"
need "selective fixture=selective"
need "memory fixture=clustered name=phase6_internal"
need "setup fixture=magnitudes rows=50000 dim=768 queries=100"
need "begin,selective-50000"
echo "complete" | tee -a "$log"
