#!/usr/bin/env bash
set -euo pipefail
result_dir="${RUNNER_TEMP:-/tmp}/vectorforge-phase7g/results"
mkdir -p "$result_dir"
binary="benchmarks/advanced-search-phase7g/target/release/vectorforge-advanced-search-phase7g"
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

export PHASE7G_OUT="$result_dir"
export PHASE7G_DIM=768
export PHASE7G_QUERIES=100
export PHASE7G_THREADS="$(nproc)"
export RAYON_NUM_THREADS="$(nproc)"

avx512=false
if [ -r /proc/cpuinfo ] && grep -qw avx512f /proc/cpuinfo; then
  avx512=true
fi
echo "arch_detect avx512f=$avx512 require_avx512=${PHASE7G_REQUIRE_AVX512:-0}" | tee -a "$log"

run_step "check" env PHASE7G_MODE=check "$binary"

if [ "${PHASE7G_REQUIRE_AVX512:-0}" = "1" ] && [ "$avx512" != true ]; then
  echo "arch_check name=avx512f status=not_executed" | tee -a "$log"
  echo "stop,reason=avx512_unavailable" | tee -a "$log"
  exit 1
fi

run_step "preflight" env PHASE7G_MODE=preflight PHASE7G_DIM=768 "$binary"
run_step "collector-4096" env PHASE7G_MODE=collector PHASE7G_ROWS=4096 PHASE7G_FIXTURE=clustered PHASE7G_QUERIES=8 "$binary"
run_step "bench-4096" env PHASE7G_MODE=bench PHASE7G_ROWS=4096 PHASE7G_FIXTURE=clustered PHASE7G_QUERIES=8 "$binary"

for fixture in clustered near spread duplicates magnitudes; do
  run_step "collector-50000-$fixture" env PHASE7G_MODE=collector PHASE7G_ROWS=50000 PHASE7G_FIXTURE="$fixture" "$binary"
  run_step "profile-50000-$fixture" env PHASE7G_MODE=profile PHASE7G_ROWS=50000 PHASE7G_FIXTURE="$fixture" "$binary"
  run_step "bench-50000-$fixture" env PHASE7G_MODE=bench PHASE7G_ROWS=50000 PHASE7G_FIXTURE="$fixture" "$binary"
  run_step "memory-50000-$fixture" env PHASE7G_MODE=memory PHASE7G_ROWS=50000 PHASE7G_FIXTURE="$fixture" PHASE7G_QUERIES=8 "$binary"
done

run_step "historical-clustered-50000" env PHASE7G_MODE=historical PHASE7G_ROWS=50000 PHASE7G_FIXTURE=clustered "$binary"
run_step "historical-near-50000" env PHASE7G_MODE=historical PHASE7G_ROWS=50000 PHASE7G_FIXTURE=near "$binary"
run_step "selective-50000" env PHASE7G_MODE=selective PHASE7G_ROWS=50000 PHASE7G_QUERIES=100 "$binary"

need() {
  local pattern="$1"
  if ! grep -q "$pattern" "$log"; then
    echo "incomplete,missing=$pattern" | tee -a "$log"
    return 1
  fi
}

need "check complete"
need "preflight complete"
need "preflight_shape rows=32768 complete"
need "preflight_shape rows=50000 complete"
need "preflight_packed_rebuild rows=32768"
need "preflight_packed_rebuild rows=50000"
need "preflight_classic_rebuild rows=32768"
need "preflight_classic_rebuild rows=50000"
need "preflight_parity rows=32768 budget=10"
need "preflight_parity rows=50000 budget=10"
need "preflight_parity rows=50000 budget=8000"
need "preflight_invalidate rows=50000 op=add"
need "preflight_invalidate rows=50000 op=remove"
need "preflight_invalidate rows=50000 op=calibrate"
need "preflight_invalidate rows=50000 op=lazy_append"
need "preflight_cold rows=50000"
need "preflight_warm rows=50000"
need "preflight_memory rows=50000"
need "simd_verify_parity"

if [ "$avx512" = true ]; then
  need "preflight_layout rows=32768 layout=planes"
  need "preflight_layout rows=50000 layout=planes"
  need "preflight_native_planes rows=32768 exercised=true"
  need "preflight_native_planes rows=50000 exercised=true"
  need "arch_check name=native_planes_cache rows=32768 status=passed"
  need "arch_check name=native_planes_cache rows=50000 status=passed"
  need "arch_check name=derived_classic_cache rows=50000 status=passed"
  need "arch_check name=production_planes_search rows=50000 status=passed"
  echo "arch_avx512=passed" | tee -a "$log"
else
  need "arch_check name=native_planes_cache rows=32768 status=not_executed"
  need "arch_check name=native_planes_cache rows=50000 status=not_executed"
  need "arch_check name=derived_classic_cache rows=50000 status=not_executed"
  need "arch_check name=production_planes_search rows=50000 status=not_executed"
  echo "arch_avx512=not_executed" | tee -a "$log"
fi
echo "hardware_independent=passed" | tee -a "$log"
need "collector_parity_k64"
need "collector fixture=clustered budget=8000"
need "collector fixture=duplicates budget=8000"
need "profile fixture=clustered"
need "canonical_retrieve_ms="
need "exact_score_seq_ms="
need "exact_score_simd_ms="
need "final_rank_ms="
need "name=exact_f64"
need "name=upstream_tv4"
need "name=phase6_internal"
need "name=phase7g_d_sign size=500"
need "name=phase7g_d_sign size=4000"
need "name=phase7g_d_faithful4 size=500"
need "name=phase7g_d_faithful4 size=4000"
need "name=phase7g_d_sign_simd size=4000"
need "name=phase7g_d_sign_simd_verify size=4000"
need "simd_compare fixture=clustered"
need "simd_verify fixture=clustered"
need "survival fixture=clustered name=shortlist"
need "historical fixture=near name=independent budget=500"
need "historical fixture=near name=independent budget=4000"
need "historical fixture=near name=shared_disk budget=500"
need "historical fixture=near name=shared_disk budget=4000"
need "historical fixture=near name=phase7g_d_disk size=4000"
need "historical fixture=clustered name=phase7g_d_prepared size=500"
need "selective fixture=selective name=phase7g_d_sign"
need "memory fixture=clustered name=phase7g_heap_8000"
need "memory fixture=clustered name=phase7g_buffered_8000"
need "setup fixture=magnitudes rows=50000 dim=768 queries=100"
need "begin,selective-50000"
echo "complete" | tee -a "$log"
