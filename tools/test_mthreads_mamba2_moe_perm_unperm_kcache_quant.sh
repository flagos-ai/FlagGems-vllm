#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

set -uo pipefail

usage() {
    printf 'Usage: %s [all|mamba_mixer2|moe_permute|moe_unpermute|quantize_and_insert_k_cache] [log_file]\n' "$0"
    printf '%s\n' \
        'Defaults: all, LEVEL=comprehensive, MUSA_VISIBLE_DEVICES=0.' \
        'Set PYTHON and BASE_DATA to override the interpreter and NVIDIA baseline.' \
        'Set MAMBA_VLLM_MUSA_PYTHON or VLLM_MUSA_PYTHON for the vLLM-MUSA 0.32 launchers.'
}

operators=(mamba_mixer2 moe_permute moe_unpermute quantize_and_insert_k_cache)
selection=all
if (( $# )); then
    case "$1" in
        -h|--help) usage; exit 0 ;;
        all|mamba_mixer2|moe_permute|moe_unpermute|quantize_and_insert_k_cache) selection="$1" ;;
        --mamba-only) selection=mamba_mixer2 ;;
        --moe-permute-only) selection=moe_permute ;;
        --moe-unpermute-only) selection=moe_unpermute ;;
        --quantize-only) selection=quantize_and_insert_k_cache ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
fi
if (( $# > 1 )); then
    usage >&2
    exit 2
fi

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir" || exit 1

export GEMS_VENDOR=mthreads
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0}"
# PyTorch must load torch_musa in every pytest subprocess.
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo_dir/src:/opt/flagtree${PYTHONPATH:+:$PYTHONPATH}"
export MAMBA_VLLM_MUSA_PYTHON="${MAMBA_VLLM_MUSA_PYTHON:-/tmp/vllm-mamba032.ATvuLH3t/python-vllm-musa}"
export MUSA_INSTALL_PATH="${MUSA_INSTALL_PATH:-${MUSA_HOME:-/usr/local/musa}}"
export PATH="$MUSA_INSTALL_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_INSTALL_PATH/lib:$MUSA_INSTALL_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

timestamp="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
default_log="mthreads_${selection}_${timestamp}_$$.log"
log_file="${1:-$repo_dir/logs/$default_log}"
level="${LEVEL:-comprehensive}"
base_data="${BASE_DATA:-}"
python_bin="${PYTHON:-python}"
step_results=()
mkdir -p -- "$(dirname -- "$log_file")" || exit 1
report_dir="$(mktemp -d)" || exit 1
trap 'rm -rf -- "$report_dir"' EXIT

run_step() {
    local label="$1" step_rc
    shift
    printf '\n===== %s | %s =====\n' "$label" "$(TZ=Asia/Shanghai date --iso-8601=seconds)"
    printf 'Command: '
    printf '%q ' "$@"
    printf '\n'
    if "$@"; then
        step_rc=0
    else
        step_rc=$?
    fi
    step_results+=("$label: exit_code=$step_rc")
    printf '\n===== %s: exit_code=%s =====\n' "$label" "$step_rc"
    return "$step_rc"
}

run_equivalent() {
    local op="$1"
    shift
    "$python_bin" -m pytest -v -s -ra "benchmark/test_$op.py" \
        --mode kernel --level "$level" --warmup 10 --iter 50 --base-data "$base_data" "$@"
}

run_native_performance() {
    "$python_bin" -m "baseline.$1" perf --level "$level" | tee -- "$2"
}

summarize_performance() {
    "$python_bin" - "$@" <<'PY'
import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean

op, report_file, *native_logs = sys.argv[1:]


def add_measurement(points, key, ratio):
    if (
        key in points
        or type(ratio) not in (int, float)
        or not math.isfinite(ratio)
        or ratio <= 0
    ):
        raise ValueError(f"invalid or duplicate measurement: {key}")
    points[key] = ratio


def equivalent_points(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))[op]
    points = {}
    for entry in report["details"]:
        if entry.get("performance_status") == "ERROR":
            raise ValueError(entry["error_msg"])
        for metric in entry["result"]:
            row = metric["shape_detail"]
            key = (row["baseline_key"], row["dtype"])
            if metric.get("error_msg") or row["backend"] != "mthreads":
                raise ValueError(f"invalid measurement: {key}")
            add_measurement(points, key, row["normalized_speedup"])
    measured = report.get("performance_summary", {}).get("measured_points")
    if measured is not None and measured != len(points):
        raise ValueError(f"expected {measured} measurements, found {len(points)}")
    return points


def native_points(path):
    log = Path(path).read_text(encoding="utf-8")
    points = {}
    for case, ratio in re.findall(
        r"^PASSED (\S+) \| [^\n]* \| 同卡加速比=(\S+)$", log, re.MULTILINE
    ):
        add_measurement(points, case, float(ratio))
    count = re.search(
        r"^PASSED=(\d+) (?:\| SKIPPED=\d+ )?\| FAILED=\d+$", log, re.MULTILINE
    )
    if count is None or int(count[1]) != len(points):
        raise ValueError("same-card measurement count does not match")
    return points


def average(load, path):
    try:
        points = load(path)
        if not points:
            raise ValueError("no measured cases")
        return f"{fmean(points.values()):.6f}×（{len(points)} 个 case）", 0
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return f"测量数据不完整（{exc}）", 1


equivalent, result = average(equivalent_points, report_file)
summary = f"平均等效加速比：{equivalent}"
if native_logs:
    same_card, native_result = average(native_points, native_logs[0])
    summary += f" | 与 vLLM-MUSA 0.32 {op} 的平均加速比：{same_card}"
    result |= native_result
print(summary)
sys.exit(result)
PY
}

run_operator() {
    local op="$1" result=0
    local report_file="$report_dir/$op.json"
    local summary_args=("$op" "$report_file")

    if [[ "$op" == mamba_mixer2 ]]; then
        run_step "$op PyTorch 拼接算子正确性对比" env MAMBA_MUSA_NATIVE_ACCURACY=0 \
            "$python_bin" -m pytest -v -ra "tests/test_$op.py" || result=1
        run_step "$op vllm-musa0.32 正确性对比" env MAMBA_MUSA_NATIVE_ACCURACY=1 \
            "$python_bin" -m pytest -v -ra "tests/test_$op.py" || result=1
    else
        run_step "$op PyTorch 拼接算子正确性对比" \
            "$python_bin" -m pytest -v -ra "tests/test_$op.py" || result=1
    fi
    if [[ "$op" == quantize_and_insert_k_cache ]]; then
        run_step "$op vllm-musa0.32 正确性对比" \
            "$python_bin" -m "baseline.$op" accuracy --level "$level" || result=1
    fi

    run_step "$op 等效性能" run_equivalent "$op" \
        --record json --output "$report_file" || result=1
    case "$op" in
        mamba_mixer2|quantize_and_insert_k_cache)
            local native_log="$report_dir/$op.native.log"
            run_step "$op vllm-musa0.32 性能" run_native_performance "$op" "$native_log" || result=1
            summary_args+=("$native_log")
            ;;
    esac
    run_step "$op 性能汇总" summarize_performance "${summary_args[@]}" || result=1
    return "$result"
}

run_all() {
    local result=0 op
    printf 'Repository: %s\nLog: %s\nBenchmark level: %s\nNVIDIA baseline: %s\n' \
        "$repo_dir" "$log_file" "$level" "${base_data:-$repo_dir/benchmark/base_data/}"
    if [[ "$level" != core && "$level" != comprehensive ]]; then
        printf 'Invalid LEVEL: %s (expected core or comprehensive)\n' "$level"
        return 1
    fi
    if ! run_step gpu-info mthreads-gmi; then
        return 1
    fi
    if ! run_step environment "$python_bin" -c '
import importlib.metadata as m
import torch
import torch_musa
import triton
import flaggems_vllm as g
for package in ("torch", "torch_musa", "flagtree", "vllm"):
    try:
        print(package + ":", m.version(package))
    except m.PackageNotFoundError:
        print(package + ": not installed")
print("triton:", triton.__version__)
assert g.vendor_name == "mthreads" and g.device == "musa", (g.vendor_name, g.device)
assert g.runtime.torch_device_fn.is_available(), "MUSA device unavailable"
print("vendor:", g.vendor_name, "device:", g.device,
      "GPU:", g.runtime.torch_device_fn.get_device_name())
'; then
        return 1
    fi

    for op in "${operators[@]}"; do
        if [[ "$selection" == all || "$selection" == "$op" ]]; then
            run_operator "$op" || result=1
        fi
    done

    printf '\n===== Exit-code summary (see pytest reports for passed/skipped counts) =====\n'
    printf '%s\n' "${step_results[@]}"
    printf 'Overall exit code: %s\nLog: %s\n' "$result" "$log_file"
    return "$result"
}

run_all 2>&1 | tee -- "$log_file"
