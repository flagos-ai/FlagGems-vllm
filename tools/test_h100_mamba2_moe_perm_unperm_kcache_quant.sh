#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Run in the configured NVIDIA H100 Python environment/container.
# Usage: [CUDA_VISIBLE_DEVICES=0] [PYTHON=python] [LEVEL=comprehensive] \
#        bash tools/test_h100_mamba2_moe_perm_unperm_kcache_quant.sh
# Results: logs/h100_four_ops_<Shanghai timestamp>_<pid>/
# Correctness always uses the full matrix; LEVEL only affects performance.
# Includes run.log, per-stage log/JSON/XML, pytest_summary.tsv and skip_reasons.tsv.
set -uo pipefail

if (( $# != 0 )); then
    printf 'Usage: CUDA_VISIBLE_DEVICES=0 bash %s\n' "$0" >&2
    exit 2
fi

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$repo_dir" || exit 1
python_bin="${PYTHON:-python}"
level="${LEVEL:-comprehensive}"
ops=(mamba_mixer2 moe_permute moe_unpermute quantize_and_insert_k_cache)

if [[ "$level" != comprehensive && "$level" != core ]]; then
    printf 'Invalid LEVEL: %s (expected comprehensive or core)\n' "$level" >&2
    exit 2
fi
command -v "$python_bin" >/dev/null 2>&1 || {
    printf 'Python executable not found: %s\n' "$python_bin" >&2
    exit 2
}

export GEMS_VENDOR=nvidia
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
# Include the repository root for baseline/tests imports in child processes.
export PYTHONPATH="$repo_dir/src:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
# Match the existing NVIDIA runner's CUDA toolkit for FlashInfer references.
cached_cuda="${XDG_CACHE_HOME:-$HOME/.cache}/flaggems-vllm/cuda-13.0-validation/nvidia/cu13"
if [[ -z "${CUDA_HOME:-}" && -x "$cached_cuda/bin/nvcc" ]]; then
    export CUDA_HOME="$cached_cuda"
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
# An inherited -x, --quick, -k, or xdist option would invalidate a full serial run.
export PYTEST_ADDOPTS=

run_dir="$repo_dir/logs/h100_four_ops_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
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

run_all() {
    local result=0 op
    printf 'Repository: %s\nResults: %s\nPerformance level: %s\n' \
        "$repo_dir" "$run_dir" "$level"
    printf 'Timing: no Graph; 10 warmup calls; mean of 50 device Event samples.\n'
    printf 'Performance compares Gems with live native vLLM references on this H100.\n'
    printf 'SpeedUp = native vLLM latency / Gems latency; see per-case logs/JSON.\n'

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
assert gems.vendor_name == "nvidia" and gems.device == "cuda", (
    gems.vendor_name, gems.device
)
device_fn = gems.runtime.torch_device_fn
assert device_fn.is_available(), "NVIDIA CUDA device is unavailable"
device_name = device_fn.get_device_name()
print("Device:", device_name)
assert "H100" in device_name.upper(), f"Expected H100, detected {device_name}"
print("CUDA runtime:", torch.version.cuda)
print("CUDA_HOME:", os.environ.get("CUDA_HOME"))
print("Event API:", device_fn.__name__ + ".Event")
for name in ("mamba_mixer2", "moe_permute", "moe_unpermute", "quantize_and_insert_k_cache"):
    op = getattr(gems, name)
    assert callable(op), name
    print(name + ":", op.__module__)
PY
    then
        printf 'Environment check failed; activate the H100 environment/container and retry.\n'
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

    for op in "${ops[@]}"; do
        if ! run_step "performance_$op" "$python_bin" -m pytest \
            -o addopts= -o "cache_dir=$run_dir/.pytest_cache" \
            -v -s -ra --tb=long --maxfail=0 "benchmark/test_$op.py" \
            --mode kernel --level "$level" --warmup 10 --iter 50 --parallel 0 \
            --record json --output "$run_dir/performance_$op.json" \
            --junitxml "$run_dir/performance_$op.xml"; then
            result=1
        fi
    done

    if ! run_step reports "$python_bin" - "$run_dir" <<'PY'
import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

directory = Path(sys.argv[1])
ops = ("mamba_mixer2", "moe_permute", "moe_unpermute", "quantize_and_insert_k_cache")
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
            path = directory / f"{stage}.xml"
            try:
                root = ET.parse(path).getroot()
            except (OSError, ET.ParseError) as exc:
                row = (stage, 0, 0, 0, 0, 0, "REPORT_MISSING_OR_INVALID")
                print(f"{path.name}: {exc}")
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
print("Skip details:", directory / "skip_reasons.tsv")
sys.exit(1 if incomplete else 0)
PY
    then
        result=1
    fi

    printf '\n===== Summary (counts: pytest_summary.tsv; skips: skip_reasons.tsv) =====\n'
    cat "$summary"
    printf '\nOverall exit code: %s\nResults: %s\n' "$result" "$run_dir"
    return "$result"
}

run_all 2>&1 | tee "$run_dir/run.log"
exit "$?"
