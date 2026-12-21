#!/usr/bin/env bash
set -euo pipefail
result_dir="${RUNNER_TEMP:-/tmp}/vectorforge-phase7f/results"
mkdir -p "$result_dir"
binary="benchmarks/advanced-search-phase7f/target/release/vectorforge-advanced-search-phase7f"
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

export PHASE7F_OUT="$result_dir"
export PHASE7F_DIM=768
export PHASE7F_QUERIES=100
export PHASE7F_THREADS=2

run_step "check" env PHASE7F_MODE=check "$binary"
run_step "bench-4096" env PHASE7F_MODE=bench PHASE7F_ROWS=4096 PHASE7F_FIXTURE=clustered PHASE7F_QUERIES=8 "$binary"

for fixture in clustered near spread duplicates magnitudes; do
  run_step "profile-50000-$fixture" env PHASE7F_MODE=profile PHASE7F_ROWS=50000 PHASE7F_FIXTURE="$fixture" "$binary"
  run_step "bench-50000-$fixture" env PHASE7F_MODE=bench PHASE7F_ROWS=50000 PHASE7F_FIXTURE="$fixture" "$binary"
  run_step "memory-50000-$fixture" env PHASE7F_MODE=memory PHASE7F_ROWS=50000 PHASE7F_FIXTURE="$fixture" PHASE7F_QUERIES=8 "$binary"
done

run_step "historical-clustered-50000" env PHASE7F_MODE=historical PHASE7F_ROWS=50000 PHASE7F_FIXTURE=clustered "$binary"
run_step "historical-near-50000" env PHASE7F_MODE=historical PHASE7F_ROWS=50000 PHASE7F_FIXTURE=near "$binary"
run_step "selective-50000" env PHASE7F_MODE=selective PHASE7F_ROWS=50000 PHASE7F_QUERIES=100 "$binary"

need() {
  local pattern="$1"
  if ! grep -q "$pattern" "$log"; then
    echo "incomplete,missing=$pattern" | tee -a "$log"
    return 1
  fi
}

need "check complete"
need "shortlist_kernel"
need "parity_slots"
need "profile fixture=clustered"
need "canonical_retrieve_ms="
need "exact_score_seq_ms="
need "exact_score_simd_ms="
need "final_rank_ms="
need "name=exact_f64"
need "name=upstream_tv4"
need "name=phase6_internal"
need "name=phase7e_d_reconstructed size=4000"
need "name=phase7f_d_sign size=2000"
need "name=phase7f_d_sign size=4000"
need "name=phase7f_d_faithful4 size=2500"
need "name=phase7f_d_faithful4 size=4000"
need "name=phase7f_d_sign_simd size=4000"
need "name=phase7f_d_faithful4_simd size=4000"
need "simd_compare fixture=clustered"
need "name=phase7f_b_sq8"
need "survival fixture=clustered name=shortlist"
need "historical fixture=clustered name=phase7f_d_sign_disk"
need "historical fixture=clustered name=phase7f_d_faithful4_disk"
need "historical fixture=near name=phase7f_d_faithful4_prepared"
need "historical fixture=near name=phase7f_d_sign_prepared"
need "selective fixture=selective name=phase7f_d_sign"
need "memory fixture=clustered name=phase6_internal"
need "setup fixture=magnitudes rows=50000 dim=768 queries=100"
need "begin,selective-50000"
echo "complete" | tee -a "$log"
