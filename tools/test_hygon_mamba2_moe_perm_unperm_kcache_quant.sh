#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Run in the configured Hygon BW1000 DTK environment/container.
# Usage: [HIP_VISIBLE_DEVICES=0] [PYTHON=python3] [LEVEL=comprehensive] \
#        [BASE_DATA=/path/to/custom_baseline.json] \
#        bash tools/test_hygon_mamba2_moe_perm_unperm_kcache_quant.sh
# Results: logs/hygon_four_ops_<Shanghai timestamp>_<pid>/
# Correctness always uses the full matrix; LEVEL only affects performance.
# BASE_DATA applies to Mamba and MoE. K-cache uses installed vLLM on this DCU.
set -uo pipefail

if (( $# != 0 )); then
    printf 'Usage: [HIP_VISIBLE_DEVICES=0] [PYTHON=python3] [LEVEL=comprehensive|core]\n'
    printf '       [BASE_DATA=/path/to/custom_baseline.json] bash %s\n' "$0"
    if (( $# == 1 )) && [[ "$1" == --help || "$1" == -h ]]; then
        exit 0
    fi
    exit 2
fi

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$repo_dir" || exit 1
python_bin="${PYTHON:-python3}"
level="${LEVEL:-comprehensive}"
base_data="${BASE_DATA:-}"
equivalent_ops=(mamba_mixer2 moe_permute moe_unpermute)
cache_op=quantize_and_insert_k_cache
ops=("${equivalent_ops[@]}" "$cache_op")

if [[ "$level" != comprehensive && "$level" != core ]]; then
    printf 'Invalid LEVEL: %s (expected comprehensive or core)\n' "$level" >&2
    exit 2
fi
command -v "$python_bin" >/dev/null 2>&1 || {
    printf 'Python executable not found: %s\n' "$python_bin" >&2
    exit 2
}

export GEMS_VENDOR=hygon
export FLAGGEMS_VENDOR=hygon
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES-${CUDA_VISIBLE_DEVICES-0}}"
# DTK can report only the BW family on BW1000 boards.
export HYGON_CHIP_MODEL="${HYGON_CHIP_MODEL:-BW1000}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo_dir/src:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
# Inherited filters, fail-fast or xdist options must not reduce the full matrix.
export PYTEST_ADDOPTS=

run_dir="$repo_dir/logs/hygon_four_ops_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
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
    if (( rc == 130 || rc == 143 )); then
        exit "$rc"
    fi
    return "$rc"
}

run_all() {
    local result=0 op baseline_ok=1
    local -a ref_args baseline_args
    printf 'Repository: %s\nResults: %s\nPerformance level: %s\nNVIDIA baseline: %s\n' \
        "$repo_dir" "$run_dir" "$level" "${base_data:-$repo_dir/benchmark/base_data/}"
    printf 'K-cache: compare bytes and time installed vLLM vs FlagGems on the same Hygon DCU.\n'
    printf 'K-cache speedup = mean vLLM latency / mean FlagGems latency.\n'
    printf 'Mamba and MoE: CPU correctness reference and hardware-normalized NVIDIA performance.\n'
    printf 'moe_unpermute uses triton.testing.do_bench with default ms budgets and median latency.\n'
    printf 'The other three operators use 10 warmup calls and the mean of 50 device Event samples.\n'
    printf 'Equivalent speedup = baseline latency_ms / Hygon latency_ms / hardware factor.\n'
    printf 'Performance target: >= 0.9 (report only). Slower points are listed as BELOW_TARGET.\n'

    if ! run_step environment "$python_bin" - "${ops[@]}" <<'PY'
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
print("PyTorch HIP runtime:", torch.version.hip)
for variable in ("HIP_VISIBLE_DEVICES", "HYGON_CHIP_MODEL"):
    print(variable + ":", os.environ[variable])
assert gems.vendor_name == "hygon" and gems.device == "cuda", (
    gems.vendor_name, gems.device
)
device_fn = gems.runtime.torch_device_fn
assert device_fn.is_available(), "Hygon accelerator unavailable"
assert callable(device_fn.Event), "Hygon device Event API unavailable"
print("Device:", device_fn.get_device_name())
print("Event API:", device_fn.__name__ + ".Event")
for name in sys.argv[1:]:
    op = getattr(gems, name)
    assert callable(op), name
    print(name + ":", op.__module__)
    if name in ("moe_permute", "moe_unpermute", "quantize_and_insert_k_cache"):
        assert op.__module__ == "flaggems_vllm.runtime.backend._hygon.ops." + name
PY
    then
        printf 'Environment check failed; activate the Hygon BW1000 DTK environment/container and retry.\n'
        return 1
    fi

    # Separate processes isolate correctness reference fixtures and GPU failures.
    for op in "${ops[@]}"; do
        ref_args=(--ref cpu)
        if [[ "$op" == "$cache_op" ]]; then
            ref_args=()
        fi
        if ! run_step "correctness_$op" "$python_bin" -m pytest \
            -o addopts= -o "cache_dir=$run_dir/.pytest_cache" \
            -v -s -ra --tb=long --maxfail=0 "tests/test_$op.py" "${ref_args[@]}" \
            --record json --output "$run_dir/correctness_$op.json" \
            --junitxml "$run_dir/correctness_$op.xml"; then
            result=1
        fi
    done

    if ! run_step baseline "$python_bin" - "$base_data" "${equivalent_ops[@]}" <<'PYBASE'
import sys
from benchmark.conftest import check_h100_baseline

for op in sys.argv[2:]:
    check_h100_baseline("hygon", sys.argv[1], op)
PYBASE
    then
        baseline_ok=0
        result=1
        printf 'NVIDIA baseline check failed. Only the live K-cache benchmark will run.\n'
    fi
    for op in "${ops[@]}"; do
        if [[ "$op" == "$cache_op" ]]; then
            baseline_args=()
        elif (( ! baseline_ok )); then
            printf 'performance_%s\tNOT_RUN\t0\t%s\n' "$op" "$run_dir/baseline.log" >> "$summary"
            continue
        else
            baseline_args=(--base-data "$base_data")
        fi
        if ! run_step "performance_$op" "$python_bin" -m pytest \
            -o addopts= -o "cache_dir=$run_dir/.pytest_cache" \
            -v -s -ra --tb=long --maxfail=0 "benchmark/test_$op.py" \
            --mode kernel --level "$level" --parallel 0 "${baseline_args[@]}" \
            --record json --output "$run_dir/performance_$op.json" \
            --junitxml "$run_dir/performance_$op.xml"; then
            result=1
        fi
    done

    if ! run_step reports "$python_bin" - "$run_dir" "${ops[@]}" <<'PY'
import csv
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

directory = Path(sys.argv[1])
ops = sys.argv[2:]
incomplete = False
with (directory / "pytest_summary.tsv").open("w", newline="") as counts, (
    directory / "skip_reasons.tsv"
).open("w", newline="") as skips:
    writer = csv.writer(counts, delimiter="\t")
    skip_writer = csv.writer(skips, delimiter="\t")
    header = ("stage", "tests", "passed", "failures", "errors", "skipped", "status")
    writer.writerow(header)
    skip_writer.writerow(("stage", "test", "reason"))
    print("\t".join(header))
    for kind in ("correctness", "performance"):
        for op in ops:
            stage = f"{kind}_{op}"
            try:
                root = ET.parse(directory / f"{stage}.xml").getroot()
            except (OSError, ET.ParseError) as exc:
                row = (stage, 0, 0, 0, 0, 0, "REPORT_MISSING_OR_INVALID")
                print(f"{stage}: {exc}")
                incomplete = True
            else:
                cases = list(root.iter("testcase"))
                failures = sum(case.find("failure") is not None for case in cases)
                errors = sum(case.find("error") is not None for case in cases)
                skipped = sum(case.find("skipped") is not None for case in cases)
                passed = sum(
                    all(case.find(tag) is None for tag in ("failure", "error", "skipped"))
                    for case in cases
                )
                for case in cases:
                    skip = case.find("skipped")
                    if skip is not None:
                        skip_writer.writerow((
                            stage,
                            f"{case.get('classname', '')}::{case.get('name', '')}",
                            skip.get("message") or skip.text or "",
                        ))
                status = "FAILED" if failures or errors else (
                    "NO_PASSED_CASES" if not passed else (
                        "PASSED_WITH_SKIPS" if skipped else "PASSED"
                    )
                )
                incomplete |= bool(failures or errors or not passed)
                row = (stage, len(cases), passed, failures, errors, skipped, status)
            writer.writerow(row)
            print("\t".join(map(str, row)))

# Keep same-device vLLM ratios separate from hardware-normalized results.
# Metrics live in details[].result[].shape_detail; error records can be direct.
with (directory / "equivalent_speedup.tsv").open("w", newline="") as stream, (
    directory / "native_speedup.tsv"
).open("w", newline="") as native_stream:
    native_writer = csv.writer(native_stream, delimiter="\t")
    native_writer.writerow((
        "op", "case", "dtype", "device", "vllm_version", "vllm_latency_ms",
        "gems_latency_ms", "speedup", "threshold", "status", "error",
    ))
    writer = csv.writer(stream, delimiter="\t")
    writer.writerow((
        "op", "case", "dtype", "scratch", "h100_latency_ms", "hygon_latency_ms",
        "hardware_factor", "raw_speedup", "normalized_speedup", "threshold",
        "status", "error", "reference_chip", "baseline_latency_ms",
    ))
    for op in ops:
        native = op == "quantize_and_insert_k_cache"
        measured = below = 0
        try:
            data = json.loads((directory / f"performance_{op}.json").read_text())
            details = data[op].get("details", [])
        except (OSError, ValueError, KeyError) as exc:
            print(f"{op}: performance JSON missing or invalid: {exc}")
            incomplete = True
            continue
        for entry in details:
            metrics = entry.get("result")
            records = (
                [metric.get("shape_detail", {}) for metric in metrics]
                if isinstance(metrics, list) else [entry]
            )
            for record in records:
                if not isinstance(record, dict):
                    continue
                speedup = record.get("raw_speedup" if native else "normalized_speedup")
                error = record.get("error_msg", "")
                if speedup is None and not error:
                    continue
                valid = (
                    isinstance(speedup, (int, float))
                    and not isinstance(speedup, bool)
                    and math.isfinite(speedup)
                    and speedup > 0
                )
                threshold = record.get("performance_threshold", 0.9)
                status = "ERROR" if error or not valid else (
                    "PASS" if speedup >= threshold else "BELOW_TARGET"
                )
                measured += valid
                below += valid and speedup < threshold
                incomplete |= status == "ERROR"
                if native:
                    native_writer.writerow((
                        op, record.get("baseline_key", ""), record.get("dtype", ""),
                        record.get("gpu", ""), record.get("environment", {}).get("vllm", ""),
                        record.get("baseline_latency_ms", ""), record.get("gems_latency_ms", ""),
                        speedup, threshold, status, error,
                    ))
                    continue
                reference = record.get("reference_chip", "H100")
                base_ms = record.get("baseline_latency_ms", record.get("h100_latency_ms", ""))
                writer.writerow((
                    op, record.get("baseline_key", record.get("case", "")),
                    record.get("dtype", entry.get("dtype", "")),
                    record.get("scratch", ""),
                    base_ms if reference == "H100" else "",
                    record.get("gems_latency_ms", ""),
                    record.get("hardware_factor", record.get("baseline_factor", "")),
                    record.get("raw_speedup", ""), speedup, threshold, status, error, reference, base_ms,
                ))
        print(f"{op}: {measured} measured points, {below} below target")
        incomplete |= not measured
print("Same-device vLLM speedups:", directory / "native_speedup.tsv")
print("Equivalent speedups:", directory / "equivalent_speedup.tsv")
print("Skip details:", directory / "skip_reasons.tsv")
sys.exit(1 if incomplete else 0)
PY
    then
        result=1
    fi

    printf '\n===== Summary (pytest_summary.tsv, native_speedup.tsv, equivalent_speedup.tsv) =====\n'
    cat "$summary"
    printf '\nOverall exit code: %s\nResults: %s\n' "$result" "$run_dir"
    return "$result"
}

run_all 2>&1 | tee "$run_dir/run.log"
exit "$?"
