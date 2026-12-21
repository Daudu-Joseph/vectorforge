#!/usr/bin/env bash
set -euo pipefail
result_dir="${RUNNER_TEMP:-/tmp}/vectorforge-phase7j-oracle/results"
mkdir -p "$result_dir"
log="$result_dir/measurements.log"
: > "$log"

has_flag() {
  local flag="$1"
  [ -r /proc/cpuinfo ] && grep -qw "$flag" /proc/cpuinfo
}

{
  echo "begin,oracle-release"
  required=true
  for flag in avx2 fma avx512f avx512bw avx512vbmi avx512_vnni; do
    if has_flag "$flag"; then
      echo "arch_feature name=$flag present=true"
    else
      echo "arch_feature name=$flag present=false"
      required=false
    fi
  done
  if has_flag avx512vnni; then
    echo "arch_feature name=avx512vnni present=true"
  else
    echo "arch_feature name=avx512vnni present=false"
  fi
  echo "arch_detect planes_kernels=$required"
  cargo test --release --manifest-path crates/turbovec/Cargo.toml --features research-adaptive-collector --lib collector_oracle -- --test-threads=1 --nocapture
  echo "oracle_release=passed"
  if [ "$required" = true ]; then
    echo "avx512_oracle_regression=executed"
  else
    echo "arch_check name=avx512_oracle_regression status=not_executed"
  fi
  echo "complete"
} | tee -a "$log"
