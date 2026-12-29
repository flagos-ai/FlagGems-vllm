#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Run in the configured Ascend 910B Python environment/container.
# Usage: [PYTHON=python3] [LEVEL=comprehensive|core] [BASE_DATA=...] \
#        bash tools/test_ascend_mamba2_moe_perm_unperm_kcache_quant.sh [operator]
# With no operator, run correctness and performance for all four operators.
# Results: logs/ascend_four_ops_<Shanghai timestamp>_<pid>/
set -uo pipefail

ops=(mamba_mixer2 moe_permute moe_unpermute quantize_and_insert_k_cache)
usage() {
    printf 'Usage: [PYTHON=python3] [LEVEL=comprehensive|core] [BASE_DATA=path] bash %s [operator]\n' "$0"
    printf '       bash %s --report-only operator performance.json\n' "$0"
}

selection=all
report_only=false
if (( $# )); then
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --report-only) report_only=true; shift ;;
        mamba_mixer2|moe_permute|moe_unpermute|quantize_and_insert_k_cache)
            selection="$1"; shift ;;
        *) usage >&2; exit 2 ;;
    esac
fi
if [[ "$report_only" == true ]]; then
    if (( $# != 2 )); then usage >&2; exit 2; fi
    case "$1" in
        mamba_mixer2|moe_permute|moe_unpermute|quantize_and_insert_k_cache) ;;
        *) usage >&2; exit 2 ;;
    esac
elif (( $# != 0 )); then
    usage >&2
    exit 2
fi

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$repo_dir" || exit 1
python_bin="${PYTHON:-python3}"
level="${LEVEL:-comprehensive}"
base_data="${BASE_DATA:-}"

render_report() {
    "$python_bin" - "$1" "$2" <<'PY'
import json
import math
import sys
from statistics import fmean

op, path = sys.argv[1:]
with open(path, encoding="utf-8") as stream:
    report = json.load(stream).get(op, {})
if report.get("result") == "failed":
    sys.exit(f"{op} 测量异常，详情见 {path}")

points = {}
for entry in report.get("details", []):
    if entry.get("status") == "UNSUPPORTED":
        continue
    if "result" not in entry:
        sys.exit(f"{op} 测量记录不完整，详情见 {path}")
    for metric in entry["result"]:
        row = metric.get("shape_detail") or {}
        key = row.get("baseline_key") or row.get("case")
        dtype = row.get("dtype") or entry.get("dtype")
        ratio = row.get("normalized_speedup")
        if (
            metric.get("error_msg")
            or row.get("backend") != "ascend"
            or not key
            or not dtype
            or type(ratio) not in (int, float)
            or not math.isfinite(ratio)
            or ratio <= 0
        ):
            sys.exit(f"{op} 缺少有效的等效加速比，详情见 {path}")
        points[key, dtype] = row
if not points:
    sys.exit(f"{op} 没有可统计的实测 case，详情见 {path}")

for (key, dtype), row in points.items():
    dims = dict(row.get("dims") or row.get("source_parameters", {}))
    for field in ("num_decodes", "sequence_lengths", "block_size"):
        if field in row:
            dims[field] = row[field]
    geometry = " ".join(f"{name}={value}" for name, value in dims.items())
    base_ms = row.get("baseline_latency_ms", row.get("h100_latency_ms"))
    factor = row.get("hardware_factor", row.get("baseline_factor"))
    columns = [key, dtype]
    if geometry:
        columns.append(geometry)
    columns.extend((
        f"{row.get('reference_chip', 'H100')}={base_ms:.6f}ms",
        f"Ascend={row['gems_latency_ms']:.6f}ms",
        f"factor={factor:.6f}",
        f"等效加速比={row['normalized_speedup']:.6f}",
    ))
    print(" | ".join(columns))
print(f"{op} 平均等效加速比：{fmean(row['normalized_speedup'] for row in points.values()):.6f}"
      f"（实测 {len(points)} 个 case）")
PY
}

if [[ "$report_only" == true ]]; then
    render_report "$1" "$2"
    exit $?
fi

if [[ "$level" != comprehensive && "$level" != core ]]; then
    printf 'Invalid LEVEL: %s (expected comprehensive or core)\n' "$level" >&2
    exit 2
fi
command -v "$python_bin" >/dev/null 2>&1 || {
    printf 'Python executable not found: %s\n' "$python_bin" >&2
    exit 2
}

export GEMS_VENDOR=ascend FLAGGEMS_VENDOR=ascend
export PYTHONPATH="$repo_dir/src:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
# Do not let inherited pytest filters shorten the full correctness matrix.
export PYTEST_ADDOPTS=
# Keep kernels built for these explicit 910B grids separate from binaries
# compiled with the vLLM plugin's automatic block mapping.
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${TRITON_HOME:-$HOME}/.triton/cache}/flaggems_vllm_910b_explicit_grid"

run_dir="$repo_dir/logs/ascend_four_ops_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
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
    if (( rc == 130 || rc == 143 )); then exit "$rc"; fi
    return "$rc"
}

check_environment() {
    "$python_bin" - "$base_data" "$selection" <<'PY'
import sys

import torch
import torch_npu
import triton
from triton.backends.ascend.testing import do_bench_npu
import flaggems_vllm as gems
from benchmark.conftest import H100_OPERATORS, check_h100_baseline
from benchmark.test_mamba_mixer2 import _equivalent_chip

assert (gems.vendor_name, gems.device) == ("ascend", "npu"), (
    gems.vendor_name, gems.device
)
device = gems.runtime.torch_device_fn
assert device.is_available(), "No usable Ascend NPU is available"
assert callable(do_bench_npu), "Benchmark requires do_bench_npu"
name = device.get_device_name()
assert "910B" in name.upper(), f"Expected Ascend 910B, found {name}"
ops = H100_OPERATORS if sys.argv[2] == "all" else (sys.argv[2],)
for op in ops:
    baseline = check_h100_baseline("ascend", sys.argv[1], op)
    _equivalent_chip(baseline["_scaling_factors"], name)
    candidate = getattr(gems, op)
    assert callable(candidate), op
    print(f"{op}: {candidate.__module__}.{op}")
assert gems.quantize_and_insert_k_cache.__module__ == (
    "flaggems_vllm.runtime.backend._ascend.ops.quantize_and_insert_k_cache"
)
torch.empty(1, device="npu")
device.synchronize()
print(f"Device: {name} | PyTorch {torch.__version__} | "
      f"torch_npu {getattr(torch_npu, '__version__', 'unknown')} | Triton {triton.__version__}")
PY
}

run_ascend_pytest() {
    "$python_bin" - "$@" <<'PY'
import os
import sys

import pytest
import flaggems_vllm  # Load the vLLM/FlagGems plugins before setting the launch mode.

# Importing flag_gems can turn on automatic block mapping process-wide.
# The four-op 910B reference run uses the kernels' own grid mapping.
os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
sys.exit(pytest.main(sys.argv[1:]))
PY
}

run_all() {
    local result=0 op
    printf 'Repository: %s\nResults: %s\nPerformance level: %s\n' \
        "$repo_dir" "$run_dir" "$level"
    printf 'Correctness: full CPU-reference matrix; performance: no Graph, do_bench_npu with 5 warmups and 30 active calls.\n'
    if ! run_step environment check_environment; then
        printf 'Environment check failed; activate the Ascend 910B environment/container and retry.\n'
        return 1
    fi

    for op in "${ops[@]}"; do
        if [[ "$selection" != all && "$selection" != "$op" ]]; then continue; fi
        local -a accuracy_args=(-o addopts= -v -ra "tests/test_$op.py" --ref cpu
            "--junitxml=$run_dir/correctness_$op.xml")
        if [[ "$op" != mamba_mixer2 ]]; then
            accuracy_args+=(--record json --output "$run_dir/correctness_$op.json")
        fi
        if ! run_step "correctness_$op" run_ascend_pytest "${accuracy_args[@]}"; then
            result=1
        fi

        if run_step "performance_$op" run_ascend_pytest \
            -o addopts= -q "benchmark/test_$op.py" \
            --mode kernel --level "$level" \
            --base-data "$base_data" --record json \
            --output "$run_dir/performance_$op.json" \
            "--junitxml=$run_dir/performance_$op.xml"; then
            if ! run_step "report_$op" render_report "$op" "$run_dir/performance_$op.json"; then
                result=1
            fi
        else
            result=1
            printf 'Performance report unavailable: performance_%s failed.\n' "$op"
        fi
    done

    printf '\n===== Exit-code summary =====\n'
    cat "$summary"
    printf '\nOverall exit code: %s\nResults: %s\n' "$result" "$run_dir"
    return "$result"
}

run_all 2>&1 | tee "$run_dir/run.log"
exit "${PIPESTATUS[0]}"
