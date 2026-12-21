#!/usr/bin/env bash
set -euo pipefail
result_dir="${RUNNER_TEMP:-/tmp}/vectorforge-phase7j-avx512/results"
mkdir -p "$result_dir"
binary="benchmarks/advanced-search-phase7g/target/release/vectorforge-advanced-search-phase7g"
log="$result_dir/measurements.log"
: > "$log"

has_flag() {
  local flag="$1"
  [ -r /proc/cpuinfo ] && grep -qw "$flag" /proc/cpuinfo
}

record_flag() {
  local flag="$1"
  if has_flag "$flag"; then
    echo "arch_feature name=$flag present=true" | tee -a "$log"
  else
    echo "arch_feature name=$flag present=false" | tee -a "$log"
  fi
}

record_flag avx2
record_flag fma
record_flag avx512f
record_flag avx512bw
record_flag avx512vl
record_flag avx512vnni
record_flag avx512_vnni
record_flag avx512_vpopcntdq
record_flag avx512vpopcntdq

required=true
for flag in avx2 fma avx512f avx512bw; do
  if ! has_flag "$flag"; then
    required=false
  fi
done
echo "arch_detect required_avx2_fma_avx512f_avx512bw=$required" | tee -a "$log"

if [ "$required" != true ]; then
  echo "arch_check name=avx512f status=not_executed" | tee -a "$log"
  echo "arch_check name=avx512bw status=not_executed" | tee -a "$log"
  echo "stop,reason=avx512_unavailable" | tee -a "$log"
  exit 0
fi

export PHASE7G_OUT="$result_dir"
export PHASE7G_DIM=768
PHASE7G_MODE=avx512_preflight "$binary" | tee -a "$log"
echo "complete" | tee -a "$log"
