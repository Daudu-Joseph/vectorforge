#!/usr/bin/env bash
set -euo pipefail
result_dir="${RUNNER_TEMP:-/tmp}/vectorforge-public-alpha-resolution-asan/results"
mkdir -p "$result_dir"
log="$result_dir/measurements.log"
: > "$log"

toolchain="${VECTORFORGE_NIGHTLY:-nightly-2026-12-18}"
export RUSTFLAGS="-Zsanitizer=address"
export RUSTDOCFLAGS="-Zsanitizer=address"
export VECTORFORGE_REQUIRE_ASAN=1
json="$result_dir/cargo-test-no-run.json"

{
  echo "begin,address-sanitizer"
  echo "lockfile=crates/turbovec/Cargo.lock"
  echo "toolchain=$toolchain"
  echo "RUSTFLAGS=$RUSTFLAGS"
  echo "asan_recipe=cargo test -Zbuild-std --message-format=json --no-run then nm the compiler-artifact executable"
  rustc +"$toolchain" -Zsanitizer=address --print cfg --target x86_64-unknown-linux-gnu | tee "$result_dir/asan-cfg.txt"
  cargo +"$toolchain" test -Zbuild-std --locked --manifest-path crates/turbovec/Cargo.toml --lib safety_hardening --target x86_64-unknown-linux-gnu --no-run --message-format=json | tee "$json"
  bin=$(python3 benchmarks/advanced-search-phase7g/select_test_executable.py turbovec < "$json")
  echo "asan_test_binary=$bin"
  case "$bin" in
    *turbovec*) ;;
    *)
      echo "address_sanitizer=unexpected_binary"
      exit 1
      ;;
  esac
  nm -an "$bin" | grep '__asan_init' | tee "$result_dir/asan-nm.txt"
  if ! grep -q '__asan_init' "$result_dir/asan-nm.txt"; then
    echo "address_sanitizer=not_instrumented"
    exit 1
  fi
  echo "address_sanitizer_binary=instrumented"
  cargo +"$toolchain" test -Zbuild-std --locked --manifest-path crates/turbovec/Cargo.toml --lib safety_hardening --target x86_64-unknown-linux-gnu -- --list
  python3 benchmarks/advanced-search-phase7g/run_with_memory.py address-sanitizer cargo +"$toolchain" test -Zbuild-std --locked --manifest-path crates/turbovec/Cargo.toml --lib safety_hardening --target x86_64-unknown-linux-gnu -- --nocapture
  echo "address_sanitizer=executed"
  cargo +"$toolchain" test -Zbuild-std --locked --manifest-path crates/turbovec/Cargo.toml --lib exact4_sum_cancels_vnni --target x86_64-unknown-linux-gnu -- --list
  python3 benchmarks/advanced-search-phase7g/run_with_memory.py vnni-regression cargo +"$toolchain" test -Zbuild-std --locked --manifest-path crates/turbovec/Cargo.toml --lib exact4_sum_cancels_vnni --target x86_64-unknown-linux-gnu -- --nocapture
  vnni=false
  if [ -r /proc/cpuinfo ] && grep -Eqw 'avx512_vnni|avx512vnni' /proc/cpuinfo; then
    vnni=true
  fi
  echo "vnni_hardware=$vnni"
  if [ "$vnni" = true ]; then
    echo "arch_check name=vnni_regression status=executed"
  else
    echo "arch_check name=vnni_regression status=not_executed"
    echo "vnni_note=passing exact4 tests on this host are scalar dispatch, not AVX-512 VNNI validation"
  fi
  echo "complete"
} | tee -a "$log"
