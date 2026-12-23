#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

set -uo pipefail

usage() {
    printf 'Usage: %s [all|mamba_mixer2|moe_permute|moe_unpermute|quantize_and_insert_k_cache] [log_file]\n' "$0"
    printf '%s\n' \
        'Defaults: all, LEVEL=comprehensive, MUSA_VISIBLE_DEVICES=0.' \
        'Mamba2 and K-cache use vLLM 0.32.0+musa on the same GPU.' \
        'Set PYTHON to override the interpreter. BASE_DATA applies only to MoE.'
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

run_performance() {
    local op="$1"
    shift
    local target="benchmark/test_$op.py"
    if [[ "$op" == quantize_and_insert_k_cache ]]; then
        # The module also contains simulated cross-platform collector tests.
        target+="::test_$op"
    fi
    "$python_bin" -m pytest -v -s -ra "$target" \
        --mode kernel --level "$level" --warmup 10 --iter 50 "$@"
}

summarize_performance() {
    "$python_bin" - "$@" <<'PY'
import json
import math
import sys
from pathlib import Path
from statistics import fmean

op, report_file, comparison = sys.argv[1:]
native = comparison == "同卡"
ratio_key = "raw_speedup" if native else "normalized_speedup"


def add_measurement(points, key, ratio):
    if (
        key in points
        or type(ratio) not in (int, float)
        or not math.isfinite(ratio)
        or ratio <= 0
    ):
        raise ValueError(f"invalid or duplicate measurement: {key}")
    points[key] = ratio


def measured_points(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))[op]
    points = {}
    failures = []
    for entry in report["details"]:
        if entry.get("performance_status") == "ERROR":
            if not native:
                raise ValueError(entry["error_msg"])
            failures.append(entry)
            continue
        for metric in entry["result"]:
            row = metric["shape_detail"]
            key = (row["baseline_key"], row["dtype"])
            if metric.get("error_msg") or row["backend"] != "mthreads":
                raise ValueError(f"invalid measurement: {key}")
            if native:
                if row["vllm_version"] != "0.32.0+musa" or not row["accuracy"].startswith("PASS"):
                    raise ValueError(f"invalid native comparison: {key}")
                print(
                    f"{key[0]} | {key[1]} | vLLM={row['baseline_latency_ms']:.6f}ms "
                    f"FlagGems={row['gems_latency_ms']:.6f}ms 同卡加速比={row[ratio_key]:.6f}×"
                )
            add_measurement(points, key, row[ratio_key])
    measured = report.get("performance_summary", {}).get("measured_points")
    if measured is not None and measured != len(points):
        raise ValueError(f"expected {measured} measurements, found {len(points)}")
    return points, failures


try:
    points, failures = measured_points(report_file)
    for entry in failures:
        key = entry.get("baseline_key", entry.get("case", op))
        print(f"{key} | 对比失败，未计入加速比 | {entry['error_msg']}")
    if not points:
        raise ValueError("no measured cases")
    counts = f"{len(points)} 个 case"
    if failures:
        counts += f" 有效，{len(failures)} 个失败"
    print(f"平均{comparison}加速比：{fmean(points.values()):.6f}×（{counts}）")
    if failures:
        sys.exit(1)
except (OSError, KeyError, TypeError, ValueError) as exc:
    print(f"平均{comparison}加速比：测量数据不完整（{exc}）")
    sys.exit(1)
PY
}

run_operator() {
    local op="$1" result=0
    local report_file="$report_dir/$op.json"
    local reference comparison
    local -a baseline_args=()
    case "$op" in
        mamba_mixer2|quantize_and_insert_k_cache)
            reference="vLLM 0.32.0+musa 原生算子"
            comparison="同卡"
            ;;
        moe_permute|moe_unpermute)
            reference="PyTorch 拼接算子"
            comparison="等效"
            baseline_args=(--base-data "$base_data")
            printf 'NVIDIA baseline: %s\n' "${base_data:-$repo_dir/benchmark/base_data/}"
            ;;
    esac

    run_step "$op ${reference}正确性对比" \
        "$python_bin" -m pytest -v -ra "tests/test_$op.py" || result=1
    run_step "$op ${comparison}性能" run_performance "$op" \
        "${baseline_args[@]}" --record json --output "$report_file" || result=1
    run_step "$op 性能汇总" summarize_performance "$op" "$report_file" "$comparison" || result=1
    return "$result"
}

run_all() {
    local result=0 op
    printf 'Repository: %s\nLog: %s\nBenchmark level: %s\n' \
        "$repo_dir" "$log_file" "$level"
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
