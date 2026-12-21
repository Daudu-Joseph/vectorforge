#!/usr/bin/env bash
set -euo pipefail
result_dir="${RUNNER_TEMP:-/tmp}/vectorforge-public-alpha-staged/results"
mkdir -p "$result_dir"
log="$result_dir/measurements.log"
: > "$log"

has_flag() {
  local flag="$1"
  [ -r /proc/cpuinfo ] && grep -qw "$flag" /proc/cpuinfo
}

{
  echo "begin,staged-planes-recall"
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
  python3 benchmarks/advanced-search-phase7g/run_with_memory.py staged-recall cargo test --release --manifest-path crates/turbovec/Cargo.toml --features research-shortlist --lib staged_planes_search_recall_against_exhaustive -- --nocapture
  if [ "$required" = true ]; then
    echo "staged_planes_recall=executed"
  else
    echo "arch_check name=staged_planes_recall status=not_executed"
  fi
  echo "complete"
} | tee -a "$log"
