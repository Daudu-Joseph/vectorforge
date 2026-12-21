#!/usr/bin/env bash
set -euo pipefail
result_dir="${RUNNER_TEMP:-/tmp}/vectorforge-phase7d/results"
mkdir -p "$result_dir"
binary="benchmarks/advanced-search-phase7d/target/release/vectorforge-advanced-search-phase7d"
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

export PHASE7D_OUT="$result_dir"
export PHASE7D_DIM=768
export PHASE7D_QUERIES=100
export PHASE7D_THREADS=2

run_step "check" env PHASE7D_MODE=check "$binary"
run_step "bench-4096-parity" env PHASE7D_MODE=bench PHASE7D_ROWS=4096 PHASE7D_FIXTURE=clustered PHASE7D_QUERIES=8 "$binary"

for fixture in clustered near spread duplicates magnitudes; do
  run_step "bench-50000-$fixture" env PHASE7D_MODE=bench PHASE7D_ROWS=50000 PHASE7D_FIXTURE="$fixture" "$binary"
done

run_step "historical-clustered-50000" env PHASE7D_MODE=historical PHASE7D_ROWS=50000 PHASE7D_FIXTURE=clustered "$binary"
run_step "historical-near-50000" env PHASE7D_MODE=historical PHASE7D_ROWS=50000 PHASE7D_FIXTURE=near "$binary"
run_step "planes-clustered-on" env PHASE7D_MODE=planes PHASE7D_ROWS=50000 PHASE7D_FIXTURE=clustered PHASE7D_QUERIES=100 "$binary"
run_step "planes-clustered-off" env TURBOVEC_4BIT_PLANES=0 PHASE7D_MODE=planes PHASE7D_ROWS=50000 PHASE7D_FIXTURE=clustered PHASE7D_QUERIES=100 "$binary"
run_step "planes-near-on" env PHASE7D_MODE=planes PHASE7D_ROWS=50000 PHASE7D_FIXTURE=near PHASE7D_QUERIES=100 "$binary"
run_step "planes-near-off" env TURBOVEC_4BIT_PLANES=0 PHASE7D_MODE=planes PHASE7D_ROWS=50000 PHASE7D_FIXTURE=near PHASE7D_QUERIES=100 "$binary"

need() {
  local pattern="$1"
  if ! grep -q "$pattern" "$log"; then
    echo "incomplete,missing=$pattern" | tee -a "$log"
    return 1
  fi
}

need "check complete"
need "parity8 "
need "parity4i16 "
need "avx512_executed="
need "name=exact_f64"
need "name=upstream_tv4"
need "name=phase6_internal"
need "name=faithful4_avx2"
need "name=faithful4_avx512_request"
need "name=tv4_int16"
need "name=sq8_avx2"
need "name=sq8_avx512"
need "e2e_p95_ms="
need "e2e_p99_ms="
need "rerank_p50_ms="
need "scan_p50_ms="
need "seq_qps="
need "rss_kb="
need "retained_kb="
need "encode fixture=clustered name=internal_tv4"
need "encode fixture=clustered name=upstream_tv4"
need "encode fixture=clustered name=phase6_internal"
need "encode fixture=clustered name=sq8"
need "storage fixture=clustered name=tv4"
need "persisted_bytes="
need "concurrent fixture=clustered name=sq8"
need "concurrent fixture=clustered name=tv4_int16"
need "setup fixture=clustered rows=50000 dim=768 queries=100"
need "setup fixture=near rows=50000 dim=768 queries=100"
need "setup fixture=spread rows=50000 dim=768 queries=100"
need "setup fixture=duplicates rows=50000 dim=768 queries=100"
need "setup fixture=magnitudes rows=50000 dim=768 queries=100"
need "historical fixture=clustered"
need "historical fixture=near"
need "independent_p95_ms="
need "planes fixture=clustered"
need "planes fixture=near"
need "planes_seen="
need "kernel="
need "begin,bench-50000-magnitudes"
need "begin,planes-near-off"
echo "complete" | tee -a "$log"
