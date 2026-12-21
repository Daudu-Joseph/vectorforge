#!/usr/bin/env bash
set -euo pipefail
result_dir="${RUNNER_TEMP:-/tmp}/vectorforge-public-alpha-recovery-oracle/results"
mkdir -p "$result_dir"
log="$result_dir/measurements.log"
: > "$log"

has_flag() {
  local flag="$1"
  [ -r /proc/cpuinfo ] && grep -qw "$flag" /proc/cpuinfo
}

{
  echo "begin,avx512-collector-oracle"
  required=true
  for flag in avx2 fma avx512f avx512bw avx512vbmi avx512_vnni; do
    if has_flag "$flag"; then
      echo "arch_feature name=$flag present=true"
    else
      echo "arch_feature name=$flag present=false"
      required=false
    fi
  done
  echo "arch_detect planes_kernels=$required"
  if [ "$required" != true ]; then
    echo "arch_check name=avx512_oracle_regression status=not_executed"
    echo "complete"
    exit 0
  fi
  cargo test --locked --release --manifest-path crates/turbovec/Cargo.toml --features research-adaptive-collector --lib collector_oracle -- --list
  python3 benchmarks/advanced-search-phase7g/run_with_memory.py avx512-oracle cargo test --locked --release --manifest-path crates/turbovec/Cargo.toml --features research-adaptive-collector --lib collector_oracle -- --test-threads=1 --nocapture
  echo "avx512_oracle_regression=executed"
  echo "complete"
} | tee -a "$log"
