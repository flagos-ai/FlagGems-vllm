#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Run the full KDA correctness suite and report live native/Gems speedups on H100.
set -euo pipefail

if (( $# != 0 )); then
    printf 'Usage: [LEVEL=core|comprehensive] bash %s\n' "$0" >&2
    exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
repo_dir="$PWD"
python_bin="${PYTHON:-python}"
level="${LEVEL:-comprehensive}"
if [[ "$level" != core && "$level" != comprehensive ]]; then
    printf 'Invalid LEVEL: %s\n' "$level" >&2
    exit 2
fi

export GEMS_VENDOR=nvidia TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONUNBUFFERED=1 PYTEST_ADDOPTS=
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$repo_dir/src:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
cached_cuda="${XDG_CACHE_HOME:-$HOME/.cache}/flaggems-vllm/cuda-13.0-validation/nvidia/cu13"
if [[ -z "${CUDA_HOME:-}" && -x "$cached_cuda/bin/nvcc" ]]; then
    export CUDA_HOME="$cached_cuda"
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

op=run_kda_projection_overlap
run_dir="$repo_dir/logs/h100_${op}_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
mkdir -p -- "$run_dir"
printf 'stage\texit_code\tseconds\tlog_file\n' > "$run_dir/summary.tsv"

run_step() {
    local label="$1" start="$SECONDS" rc=0
    shift
    "$@" 2>&1 | tee "$run_dir/$label.log" || rc=$?
    printf '%s\t%s\t%s\t%s\n' "$label" "$rc" "$((SECONDS - start))" \
        "$run_dir/$label.log" >> "$run_dir/summary.tsv"
    if (( rc == 130 || rc == 143 )); then exit "$rc"; fi
    return "$rc"
}

run_all() {
    local status=0
    local -a pytest_args=(-m pytest -o addopts= -o "cache_dir=$run_dir/.pytest_cache" -s -ra --tb=long --maxfail=0)
    printf 'Results: %s\n' "$run_dir"
    run_step environment "$python_bin" - <<'PY' || return $?
import torch
import flaggems_vllm as gems

assert gems.vendor_name == "nvidia" and gems.device == "cuda" and torch.cuda.is_available()
name = torch.cuda.get_device_name()
assert "H100" in name.upper(), f"Expected H100, detected {name}"
print("Device:", name, "CUDA:", torch.version.cuda)
PY
    run_step "correctness_$op" "$python_bin" "${pytest_args[@]}" -v "tests/test_$op.py" \
        --record json --output "$run_dir/correctness_$op.json" \
        --junitxml "$run_dir/correctness_$op.xml" || status=$?

    run_step "performance_$op" "$python_bin" "${pytest_args[@]}" -qq --disable-warnings "benchmark/test_$op.py" \
        --mode kernel --level "$level" --warmup 10 --iter 50 --parallel 0 \
        --record json --output "$run_dir/performance_$op.json" \
        --junitxml "$run_dir/performance_$op.xml" --kda-case-table "$run_dir/performance_cases.tsv" || status=$?

    run_step reports "$python_bin" - "$run_dir" "$op" <<'PY' || status=$?
import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

directory, op = Path(sys.argv[1]), sys.argv[2]
with (directory / "skip_reasons.tsv").open("w", newline="") as stream:
    writer = csv.writer(stream, delimiter="\t")
    writer.writerow(("stage", "test", "reason"))
    for kind in ("correctness", "performance"):
        stage = f"{kind}_{op}"
        cases = list(ET.parse(directory / f"{stage}.xml").iter("testcase"))
        for case in cases:
            skip = case.find("skipped")
            if skip is not None:
                writer.writerow((stage, f"{case.get('classname')}::{case.get('name')}", skip.get("message") or skip.text))
        if kind == "correctness":
            failures, errors, skipped = (
                sum(c.find(tag) is not None for c in cases)
                for tag in ("failure", "error", "skipped")
            )
            passed = len(cases) - failures - errors - skipped
            if failures or errors:
                status = "FAILED"
            elif not passed:
                status = "NO_PASSED_CASES"
            else:
                status = "PASSED_WITH_SKIPS" if skipped else "PASSED"
            with (directory / "pytest_summary.tsv").open("w", newline="") as counts:
                summary = csv.writer(counts, delimiter="\t")
                summary.writerow(("stage", "tests", "passed", "failures", "errors", "skipped", "status"))
                summary.writerow((stage, len(cases), passed, failures, errors, skipped, status))
sys.exit(int(bool(failures or errors or not passed)))
PY
    return "$status"
}

run_all 2>&1 | tee "$run_dir/run.log"
