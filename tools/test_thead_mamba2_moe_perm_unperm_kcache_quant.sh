#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Run in the configured T-Head PPU Python environment/container.
# Usage: [CUDA_VISIBLE_DEVICES=0] [PYTHON=python] [LEVEL=comprehensive] \
#        [BASE_DATA=/path/to/custom_baseline.json] \
#        bash tools/test_thead_mamba2_moe_perm_unperm_kcache_quant.sh
# Results: logs/thead_four_ops_<Shanghai timestamp>_<pid>/
# Correctness always uses the full matrix; LEVEL only affects performance.
# BASE_DATA applies only to MoE. Mamba2 and K-cache require native PPU vLLM.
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
native_ops=(mamba_mixer2 quantize_and_insert_k_cache)
moe_ops=(moe_permute moe_unpermute)
ops=("${native_ops[@]}" "${moe_ops[@]}")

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
# Include the repository root for baseline/tests imports in child processes.
export PYTHONPATH="$repo_dir/src:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
# Match the existing PPU Mamba runner while preserving installed environments.
if [[ -d /opt/flagtree ]]; then
    export PYTHONPATH="/opt/flagtree:$PYTHONPATH"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
# An inherited -x, --quick, -k, or xdist option would invalidate a full serial run.
export PYTEST_ADDOPTS=

run_dir="$repo_dir/logs/thead_four_ops_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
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
    # Do not proceed to another GPU test after an explicit interruption.
    if (( rc == 130 || rc == 143 )); then
        exit "$rc"
    fi
    return "$rc"
}

run_performance() {
    local op="$1"
    shift
    run_step "performance_$op" "$python_bin" -m pytest \
        -o addopts= -o "cache_dir=$run_dir/.pytest_cache" \
        -v -s -ra --tb=long --maxfail=0 "benchmark/test_$op.py" \
        --mode kernel --level "$level" --warmup 10 --iter 50 "$@" \
        --record json --output "$run_dir/performance_$op.json" \
        --junitxml "$run_dir/performance_$op.xml"
}

run_all() {
    local result=0 op
    printf 'Repository: %s\nResults: %s\nPerformance level: %s\nMoE NVIDIA baseline: %s\n' \
        "$repo_dir" "$run_dir" "$level" "${base_data:-$repo_dir/benchmark/base_data/}"
    printf 'All four operators use 10 warmup calls and 50 device Event samples without Graph.\n'
    printf 'moe_unpermute uses the PPU median against the recorded NVIDIA mean. The other three use the mean.\n'
    printf 'Mamba2 and K-cache use native vLLM on the same PPU for accuracy and timing.\n'
    printf 'MoE uses PyTorch for accuracy and hardware-normalized NVIDIA timings.\n'
    printf 'Below-target points are reported by the benchmarks; exit codes describe test execution.\n'

    if ! run_step environment "$python_bin" - <<'PY'
import importlib.metadata as metadata
import os
import sys

import torch
import triton

import flaggems_vllm as gems

print("Python:", sys.executable)
for package in ("torch", "triton", "flagtree", "vllm", "vllm-sail", "pytest"):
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
print("Event API:", device_fn.__name__ + ".Event")
for name in ("mamba_mixer2", "moe_permute", "moe_unpermute", "quantize_and_insert_k_cache"):
    op = getattr(gems, name)
    assert callable(op), name
    print(name + ":", op.__module__)
    assert op.__module__ == "flaggems_vllm.runtime.backend._thead.ops." + name
PY
    then
        printf 'Environment check failed; activate the PPU environment/container and retry.\n'
        return 1
    fi

    # Separate pytest processes isolate reference fixtures and device failures.
    for op in "${ops[@]}"; do
        if ! run_step "correctness_$op" "$python_bin" -m pytest \
            -o addopts= -o "cache_dir=$run_dir/.pytest_cache" \
            -v -s -ra --tb=long --maxfail=0 "tests/test_$op.py" \
            --record json --output "$run_dir/correctness_$op.json" \
            --junitxml "$run_dir/correctness_$op.xml"; then
            result=1
        fi
    done

    for op in "${native_ops[@]}"; do
        run_performance "$op" || result=1
    done

    if run_step baseline "$python_bin" - "$base_data" "${moe_ops[@]}" <<'PYBASE'
import sys
from benchmark.conftest import check_h100_baseline

for op in sys.argv[2:]:
    check_h100_baseline("thead", sys.argv[1], op)
PYBASE
    then
        for op in "${moe_ops[@]}"; do
            run_performance "$op" --base-data "$base_data" || result=1
        done
    else
        result=1
        printf 'MoE performance tests NOT RUN: NVIDIA baseline check failed.\n'
        for op in "${moe_ops[@]}"; do
            printf 'performance_%s\tNOT_RUN\t0\tbaseline.log\n' "$op" >> "$summary"
        done
    fi

    printf '\n===== Summary (pytest counts and skip reasons are in each log/XML) =====\n'
    cat "$summary"
    printf '\nOverall exit code: %s\nResults: %s\n' "$result" "$run_dir"
    return "$result"
}

run_all 2>&1 | tee "$run_dir/run.log"
exit "$?"
