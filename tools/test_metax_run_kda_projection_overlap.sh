#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Usage: [MACA_VISIBLE_DEVICES=0] [LEVEL=core|comprehensive] [BASE_DATA=...] \
#        bash tools/test_metax_run_kda_projection_overlap.sh
# Correctness always uses the full suite. LEVEL selects the performance cases.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
repo_dir="$PWD"
python_bin="${PYTHON:-python}"
level="${LEVEL:-comprehensive}"
if [[ "$level" != comprehensive && "$level" != core ]]; then
    printf 'Expected LEVEL=core or LEVEL=comprehensive, got %s\n' "$level" >&2
    exit 2
fi

export GEMS_VENDOR=metax
export MACA_VISIBLE_DEVICES="${MACA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}"
export CUDA_VISIBLE_DEVICES="$MACA_VISIBLE_DEVICES"
export PYTHONPATH="$repo_dir/src:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d /opt/flagtree ]]; then
    export PYTHONPATH="/opt/flagtree:$PYTHONPATH"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTEST_ADDOPTS=

run_dir="$repo_dir/logs/metax_run_kda_projection_overlap_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
mkdir -p -- "$run_dir"
printf 'Results: %s\n' "$run_dir"

"$python_bin" - <<'PY' |& tee "$run_dir/environment.log"
import flaggems_vllm as gems

assert gems.vendor_name == "metax" and gems.device == "cuda", (gems.vendor_name, gems.device)
device = gems.runtime.torch_device_fn
assert device.is_available(), "MetaX device unavailable"
print("Device:", device.get_device_name())
PY

printf 'Running full correctness suite\n'
"$python_bin" -m pytest -o addopts= -o "cache_dir=$run_dir/.pytest_cache" \
    -v -s -ra --tb=short --maxfail=0 tests/test_run_kda_projection_overlap.py \
    --record json --output "$run_dir/correctness.json" --junitxml "$run_dir/correctness.xml" \
    |& tee "$run_dir/correctness.log" || {
        status=$?
        printf 'Correctness stage failed. See %s/correctness.log\n' "$run_dir" >&2
        exit "$status"
    }

printf 'Running %s equivalent performance suite\n' "$level"
"$python_bin" - "${BASE_DATA:-}" <<'PY' |& tee "$run_dir/baseline.log"
import sys

from benchmark.conftest import check_h100_baseline

check_h100_baseline("metax", sys.argv[1], "run_kda_projection_overlap")
PY

"$python_bin" -m pytest -o addopts= -o "cache_dir=$run_dir/.pytest_cache" \
    -qq --disable-warnings -s -ra --tb=short --maxfail=0 benchmark/test_run_kda_projection_overlap.py \
    --mode kernel --level "$level" --warmup 10 --iter 50 --base-data "${BASE_DATA:-}" \
    --record json --output "$run_dir/performance.json" --junitxml "$run_dir/performance.xml" \
    --kda-case-table "$run_dir/performance_cases.tsv" \
    |& tee "$run_dir/performance.log"
