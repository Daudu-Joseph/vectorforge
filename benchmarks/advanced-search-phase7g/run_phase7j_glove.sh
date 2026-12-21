#!/usr/bin/env bash
set -euo pipefail
result_dir="${RUNNER_TEMP:-/tmp}/vectorforge-phase7j-glove/results"
mkdir -p "$result_dir"
log="$result_dir/measurements.log"
: > "$log"

url="http://ann-benchmarks.com/glove-100-angular.hdf5"
expected_bytes=485413888
dataset_dir="${VECTORFORGE_DATASET_DIR:-${RUNNER_TEMP:-/tmp}/vectorforge-datasets}"
archive="$dataset_dir/glove-100-angular.hdf5"
binary="benchmarks/advanced-search-phase7g/target/release/vectorforge-advanced-search-phase7g"
extract_dir="$result_dir/extract"

echo "dataset_url=$url" | tee -a "$log"
echo "dataset_expected_bytes=$expected_bytes" | tee -a "$log"
echo "dataset_metric=angular" | tee -a "$log"
echo "dataset_dim=100" | tee -a "$log"
echo "engine_dim=104" | tee -a "$log"
echo "transform=l2_normalize_then_zero_pad_4" | tee -a "$log"
echo "slice=first_50000_train_first_100_test" | tee -a "$log"

if [ "${PHASE7J_ALLOW_DATASET_DOWNLOAD:-0}" != "1" ]; then
  echo "download=not_authorized" | tee -a "$log"
  echo "stop,reason=dataset_download_not_authorized" | tee -a "$log"
  exit 0
fi

mkdir -p "$dataset_dir" "$extract_dir"
if [ ! -f "$archive" ]; then
  curl -L --fail --retry 0 -o "$archive" "$url"
fi
actual_bytes=$(wc -c < "$archive" | tr -d ' ')
echo "dataset_actual_bytes=$actual_bytes" | tee -a "$log"
if [ "$actual_bytes" != "$expected_bytes" ]; then
  echo "stop,reason=dataset_size_mismatch" | tee -a "$log"
  exit 1
fi
sha256sum "$archive" | tee -a "$log"
actual_sha256=$(sha256sum "$archive" | awk '{print $1}')
observed_sha256="544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4"
echo "dataset_sha256=$actual_sha256" | tee -a "$log"
echo "dataset_sha256_observed_run=50500557178" | tee -a "$log"
echo "dataset_sha256_authority=observed_not_independently_published" | tee -a "$log"
if [ "$actual_sha256" != "$observed_sha256" ]; then
  echo "stop,reason=dataset_checksum_differs_from_observed" | tee -a "$log"
  exit 1
fi
echo "download=complete" | tee -a "$log"

python3 benchmarks/advanced-search-phase7g/extract_glove100.py "$archive" "$extract_dir" | tee -a "$log"
if ! grep -q "extract=complete" "$log"; then
  echo "stop,reason=extract_failed" | tee -a "$log"
  exit 1
fi

train_bytes=$(wc -c < "$extract_dir/train_50000x100.f32" | tr -d ' ')
query_bytes=$(wc -c < "$extract_dir/queries_100x100.f32" | tr -d ' ')
echo "extract_train_file_bytes=$train_bytes" | tee -a "$log"
echo "extract_query_file_bytes=$query_bytes" | tee -a "$log"
if [ "$train_bytes" != "20000000" ] || [ "$query_bytes" != "40000" ]; then
  echo "stop,reason=extract_size_mismatch" | tee -a "$log"
  exit 1
fi

if [ ! -x "$binary" ]; then
  echo "stop,reason=release_harness_missing" | tee -a "$log"
  exit 1
fi

export PHASE7G_OUT="$result_dir"
export PHASE7J_TRAIN="$extract_dir/train_50000x100.f32"
export PHASE7J_QUERIES="$extract_dir/queries_100x100.f32"
export PHASE7G_THREADS="$(nproc)"
export RAYON_NUM_THREADS="$(nproc)"
PHASE7G_MODE=glove "$binary" | tee -a "$log"

need() {
  local pattern="$1"
  if ! grep -q "$pattern" "$log"; then
    echo "incomplete,missing=$pattern" | tee -a "$log"
    return 1
  fi
}

need "glove_check complete"
need "glove_transform_sample"
need "engine fixture=glove100 name=exact_f64"
need "engine fixture=glove100 name=upstream_tv4"
need "engine fixture=glove100 name=internal_turbovec"
need "engine fixture=glove100 name=adaptive_collector"
need "engine fixture=glove100 name=canonical_method_d"
need "matched_recall fixture=glove100"
need "glove_bench complete"

# Keep compact diagnostics. The HDF5 and extracted matrices stay off the artifact.
rm -rf "$extract_dir"
rm -f "$result_dir/internal.tv" "$result_dir/upstream.tv"
echo "complete" | tee -a "$log"
