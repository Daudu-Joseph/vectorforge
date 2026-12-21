#!/usr/bin/env bash
set -Eeuo pipefail

SECONDS=0
INTERNAL_LIMIT_SECONDS=6000
RUNNER_ROOT="${RUNNER_TEMP:-/tmp}/vectorforge-phase8-cloud"
RESULTS_DIR="$RUNNER_ROOT/results"
DATA_DIR="$RUNNER_ROOT/data"
STORE_DIR="$RUNNER_ROOT/stores"
TARGET_DIR="$RUNNER_ROOT/cargo-target"
TEST_DIR="$RUNNER_ROOT/test-data"
mkdir -p "$RESULTS_DIR" "$DATA_DIR" "$STORE_DIR" "$TARGET_DIR" "$TEST_DIR"

export CARGO_TARGET_DIR="$TARGET_DIR"
export VECTORFORGE_TEST_DIR="$TEST_DIR"
export TMPDIR="$RUNNER_ROOT/tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export RAYON_NUM_THREADS=1
export VECTORFORGE_PHASE8C_SEGMENT_CACHE_BYTES=167772160
if [[ "${VECTORFORGE_PHASE8D_PERSISTENCE:-}" == 1 ]]; then
  BENCHMARK_SIZES=50000
  BENCHMARK_QUERIES=200
elif [[ "${VECTORFORGE_PHASE8C_ACCURACY:-}" == 1 ]]; then
  BENCHMARK_SIZES=50000
  BENCHMARK_QUERIES=200
else
  BENCHMARK_SIZES=10000,50000
  BENCHMARK_QUERIES=100
fi
mkdir -p "$TMPDIR"

write_status() {
  local code=$?
  printf 'script_exit_code=%s\nelapsed_seconds=%s\n' "$code" "$SECONDS" \
    > "$RESULTS_DIR/execution-status.txt"
}
trap write_status EXIT

run_with_remaining_budget() {
  local remaining=$((INTERNAL_LIMIT_SECONDS - SECONDS))
  if (( remaining <= 0 )); then
    echo 'internal 100-minute cutoff reached' >&2
    return 124
  fi
  timeout --signal=INT --kill-after=30s "${remaining}s" "$@"
}

{
  echo "suite=phase8d-persistence-${VECTORFORGE_PHASE8D_PERSISTENCE:-0}"
  echo 'runner=ubuntu-24.04 standard GitHub-hosted private runner'
  echo "commit=$(git rev-parse HEAD)"
  echo "branch=${GITHUB_REF_NAME:-unknown}"
  echo "run_id=${GITHUB_RUN_ID:-unknown}"
  echo "run_attempt=${GITHUB_RUN_ATTEMPT:-unknown}"
  echo "rayon_num_threads=$RAYON_NUM_THREADS"
  echo 'query_loop_threads=1'
  echo 'concurrent_search_threads=2'
  echo "validated_segment_cache_capacity_bytes=$VECTORFORGE_PHASE8C_SEGMENT_CACHE_BYTES"
  echo 'release_profile=cargo --release (default optimization)'
  date -u '+utc_started=%Y-%m-%dT%H:%M:%SZ'
  uname -a
  rustc --version --verbose
  cargo --version
  python3 --version
  lscpu
  free -h
  cat /proc/meminfo
  df -h "$RUNNER_ROOT"
  sha256sum Cargo.lock benchmarks/phase7/turbovec-adapter/Cargo.lock
} > "$RESULTS_DIR/environment.txt" 2>&1

if ! run_with_remaining_budget cargo tree --locked -e normal > "$RESULTS_DIR/root-dependencies.txt" 2>&1; then
  echo 'root dependency-tree command failed' >&2
  exit 1
fi
if ! run_with_remaining_budget cargo tree --manifest-path benchmarks/phase7/turbovec-adapter/Cargo.toml \
  --locked -e normal > "$RESULTS_DIR/adapter-dependencies.txt" 2>&1; then
  echo 'adapter dependency-tree command failed' >&2
  exit 1
fi

if ! run_with_remaining_budget cargo test --locked --jobs 2 > "$RESULTS_DIR/root-tests.log" 2>&1; then
  tail -n 80 "$RESULTS_DIR/root-tests.log" >&2
  exit 1
fi
if ! run_with_remaining_budget cargo test --manifest-path benchmarks/phase7/turbovec-adapter/Cargo.toml \
  --locked --jobs 2 > "$RESULTS_DIR/adapter-tests.log" 2>&1; then
  tail -n 80 "$RESULTS_DIR/adapter-tests.log" >&2
  exit 1
fi
if ! run_with_remaining_budget cargo build --manifest-path benchmarks/phase7/turbovec-adapter/Cargo.toml \
  --locked --release --jobs 2 --bin phase8c_stored \
  > "$RESULTS_DIR/release-build.log" 2>&1; then
  tail -n 80 "$RESULTS_DIR/release-build.log" >&2
  exit 1
fi

run_with_remaining_budget python3 benchmarks/phase8-cloud/generate_fixture.py \
  --output "$DATA_DIR" \
  --manifest "$RESULTS_DIR/generated-dataset.txt" \
  --rows 50000 --queries "$BENCHMARK_QUERIES" --dimension 768 --seed 0x8C20261216 \
  > "$RESULTS_DIR/dataset-generation.log" 2>&1
sha256sum "$DATA_DIR/vectors.f32" "$DATA_DIR/queries.f32" \
  > "$RESULTS_DIR/generated-input-checksums.txt"

# The same 100-minute budget covers tests, build, fixture generation, and both
# snapshot passes. The job itself has a 120-minute cap, leaving at least 20
# minutes for artifact upload.
BENCHMARK_STATUS=0
for SNAPSHOT_VERSION in v1 v2; do
  VERSION_RESULTS="$RESULTS_DIR/$SNAPSHOT_VERSION"
  mkdir -p "$VERSION_RESULTS"
  REMAINING_SECONDS=$((INTERNAL_LIMIT_SECONDS - SECONDS))
  if (( REMAINING_SECONDS <= 0 )); then
    echo 'internal 100-minute cutoff reached before this snapshot' \
      > "$VERSION_RESULTS/benchmark-status.txt"
    BENCHMARK_STATUS=124
    break
  fi

  set +e
  VECTORFORGE_PHASE8C_FOCUSED_RETRIEVAL=1 \
  VECTORFORGE_PHASE8C_SNAPSHOT="$SNAPSHOT_VERSION" \
  VECTORFORGE_PHASE8C_STORE_ROOT="$STORE_DIR/$SNAPSHOT_VERSION" \
    /usr/bin/time -v -o "$VERSION_RESULTS/benchmark-resource-time.txt" \
    timeout --signal=INT --kill-after=30s "${REMAINING_SECONDS}s" \
    "$TARGET_DIR/release/phase8c_stored" \
    "$DATA_DIR" "$VERSION_RESULTS" "$BENCHMARK_SIZES" "$BENCHMARK_QUERIES" 10 \
    > "$VERSION_RESULTS/benchmark.log" 2>&1
  BENCHMARK_STATUS=$?
  set -e
  printf 'benchmark_exit_code=%s\nsnapshot_version=%s\ninternal_limit_seconds=%s\nremaining_before_benchmark=%s\n' \
    "$BENCHMARK_STATUS" "$SNAPSHOT_VERSION" "$INTERNAL_LIMIT_SECONDS" \
    "$REMAINING_SECONDS" > "$VERSION_RESULTS/benchmark-status.txt"
  tail -n 80 "$VERSION_RESULTS/benchmark.log" || true
  if (( BENCHMARK_STATUS != 0 )); then
    break
  fi
done
printf 'final_benchmark_exit_code=%s\ninternal_limit_seconds=%s\nelapsed_seconds=%s\n' \
  "$BENCHMARK_STATUS" "$INTERNAL_LIMIT_SECONDS" "$SECONDS" \
  > "$RESULTS_DIR/benchmark-status.txt"
exit "$BENCHMARK_STATUS"
