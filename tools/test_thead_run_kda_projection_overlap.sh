#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Run shared KDA correctness and NVIDIA-equivalent performance on T-Head.
# Usage: [CUDA_VISIBLE_DEVICES=0] [PYTHON=python] [LEVEL=comprehensive] \
#        [BASE_DATA=/path/to/custom_baseline.json] \
#        bash tools/test_thead_run_kda_projection_overlap.sh
# Results: logs/thead_run_kda_projection_overlap_<Shanghai timestamp>_<pid>/
# LEVEL affects performance only; correctness always uses the full matrix.
set -uo pipefail

if (( $# != 0 )); then
    printf 'Usage: CUDA_VISIBLE_DEVICES=0 bash %s\n' "$0" >&2
    exit 2
fi

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$repo_dir" || exit 1
python_bin="${PYTHON:-python}"
level="${LEVEL:-comprehensive}"
base_data="${BASE_DATA:-}"
if [[ "$level" != comprehensive && "$level" != core ]]; then
    printf 'Invalid LEVEL: %s (expected comprehensive or core)\n' "$level" >&2
    exit 2
fi
command -v "$python_bin" >/dev/null 2>&1 || {
    printf 'Python executable not found: %s\n' "$python_bin" >&2
    exit 2
}

export GEMS_VENDOR=thead
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo_dir/src:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d /opt/flagtree ]]; then
    export PYTHONPATH="/opt/flagtree:$PYTHONPATH"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
# Inherited selection, quick-mode or parallel options would change the matrix.
export PYTEST_ADDOPTS=

run_dir="$repo_dir/logs/thead_run_kda_projection_overlap_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
mkdir -p -- "$run_dir" || exit 1
summary="$run_dir/summary.tsv"
printf 'stage\texit_code\tseconds\tlog_file\n' > "$summary" || exit 1

run_step() {
    local label="$1" start="$SECONDS" rc
    local -a pipeline_status
    shift
    printf '\n===== %s | %s =====\n' "$label" "$(TZ=Asia/Shanghai date --iso-8601=seconds)"
    printf 'Command: '
    printf '%q ' "$@"
    printf '\n'
    "$@" 2>&1 | tee "$run_dir/$label.log"
    pipeline_status=("${PIPESTATUS[@]}")
    rc="${pipeline_status[0]}"
    if (( rc == 0 && pipeline_status[1] != 0 )); then
        rc="${pipeline_status[1]}"
    fi
    printf '%s\t%s\t%s\t%s\n' "$label" "$rc" "$((SECONDS - start))" \
        "$run_dir/$label.log" >> "$summary" || return 1
    printf '\n===== %s: exit_code=%s =====\n' "$label" "$rc"
    return "$rc"
}

run_all() {
    local result
    printf 'Repository: %s\nResults: %s\n' "$repo_dir" "$run_dir"
    printf 'Suite: full correctness; %s equivalent performance.\n' "$level"
    printf 'Timing: no Graph, 10 warmups, median of 50 PPU Event samples, NVIDIA baseline mean. Cases below 0.95 are listed.\n'

    if ! run_step environment "$python_bin" - <<'PY'
import importlib.metadata as metadata
import os
import sys

import torch
import triton

import flaggems_vllm as gems

print("Python:", sys.executable)
for package in ("torch", "triton", "flagtree", "vllm", "pytest"):
    try:
        print(package + ":", metadata.version(package))
    except metadata.PackageNotFoundError:
        print(package + ": distribution metadata unavailable")
print("Triton module:", triton.__file__)
print("FlagGems-vllm:", gems.__file__)
print("CUDA_VISIBLE_DEVICES:", os.environ["CUDA_VISIBLE_DEVICES"])
assert gems.vendor_name == "thead" and gems.device == "cuda", (
    gems.vendor_name, gems.device
)
device_fn = gems.runtime.torch_device_fn
assert device_fn.is_available(), "T-Head PPU is unavailable"
print("Device:", device_fn.get_device_name())
print("CUDA runtime:", torch.version.cuda)
op = gems.run_kda_projection_overlap
assert callable(op), "run_kda_projection_overlap is unavailable"
print("run_kda_projection_overlap:", op.__module__)
PY
    then
        printf 'Environment check failed; activate the PPU environment/container and retry.\n'
        return 1
    fi

    if run_step correctness_run_kda_projection_overlap "$python_bin" -m pytest \
        -o addopts= -o "cache_dir=$run_dir/.pytest_cache" \
        -v -s -ra --tb=long --maxfail=0 tests/test_run_kda_projection_overlap.py \
        --record json --output "$run_dir/correctness_run_kda_projection_overlap.json" \
        --junitxml "$run_dir/correctness_run_kda_projection_overlap.xml"; then
        result=0
    else
        result=$?
    fi

    if (( result != 0 )); then
        printf 'Performance tests NOT RUN: correctness failed.\n'
        return "$result"
    fi
    if run_step baseline "$python_bin" - "$base_data" <<'PYBASE'
import sys
from benchmark.conftest import check_h100_baseline

check_h100_baseline("thead", sys.argv[1], "run_kda_projection_overlap")
PYBASE
    then
        if run_step performance_run_kda_projection_overlap "$python_bin" -m pytest \
            -o addopts= -o "cache_dir=$run_dir/.pytest_cache" \
            -qq --disable-warnings -s -ra --tb=long --maxfail=0 benchmark/test_run_kda_projection_overlap.py \
            --mode kernel --level "$level" --warmup 10 --iter 50 --base-data "$base_data" \
            --record json --output "$run_dir/performance_run_kda_projection_overlap.json" \
            --junitxml "$run_dir/performance_run_kda_projection_overlap.xml" \
            --kda-case-table "$run_dir/performance_cases.tsv"; then
            result=0
        else
            result=$?
        fi
    else
        result=1
        printf 'Performance tests NOT RUN: NVIDIA baseline check failed.\n'
    fi

    printf '\n===== Summary (pytest counts and skip reasons are in the log/XML) =====\n'
    cat "$summary"
    printf '\nOverall exit code: %s\nResults: %s\n' "$result" "$run_dir"
    return "$result"
}

run_all 2>&1 | tee "$run_dir/run.log"
exit "$?"
