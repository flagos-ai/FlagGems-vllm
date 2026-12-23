#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Usage on BW1000: [HIP_VISIBLE_DEVICES=0] [HYGON_CHIP_MODEL=BW1000] [LEVEL=core|comprehensive] [BASE_DATA=...] \
#        bash tools/test_hygon_run_kda_projection_overlap.sh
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

export GEMS_VENDOR=hygon FLAGGEMS_VENDOR=hygon
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}"
# Some DTK versions report the BW family only. Set this to the installed board.
export HYGON_CHIP_MODEL="${HYGON_CHIP_MODEL:-BW1000}"
export PYTHONPATH="$repo_dir/src:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d /opt/flagtree ]]; then
    export PYTHONPATH="/opt/flagtree:$PYTHONPATH"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTEST_ADDOPTS=

run_dir="$repo_dir/logs/hygon_run_kda_projection_overlap_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
mkdir -p -- "$run_dir"
printf 'Results: %s\n' "$run_dir"

"$python_bin" - <<'PY' |& tee "$run_dir/environment.log"
import os
import torch

import flaggems_vllm as gems

assert gems.vendor_name == "hygon" and gems.device == "cuda", (gems.vendor_name, gems.device)
device = gems.runtime.torch_device_fn
assert device.is_available(), "Hygon accelerator unavailable"
print("Device:", device.get_device_name(), "model:", os.environ["HYGON_CHIP_MODEL"], "HIP:", torch.version.hip)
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

check_h100_baseline("hygon", sys.argv[1], "run_kda_projection_overlap")
PY

"$python_bin" -m pytest -o addopts= -o "cache_dir=$run_dir/.pytest_cache" \
    -qq --disable-warnings -s -ra --tb=short --maxfail=0 benchmark/test_run_kda_projection_overlap.py \
    --mode kernel --parallel 0 --level "$level" --warmup 10 --iter 50 --base-data "${BASE_DATA:-}" \
    --record json --output "$run_dir/performance.json" --junitxml "$run_dir/performance.xml" \
    --kda-case-table "$run_dir/performance_cases.tsv" \
    |& tee "$run_dir/performance.log"

# Evaluate the strict target after pytest writes the complete per-shape table.
"$python_bin" - "$run_dir/performance_cases.tsv" <<'PY_CHECK'
import csv
import math
import sys
from statistics import fmean

with open(sys.argv[1]) as stream:
    rows = list(csv.DictReader(stream, delimiter="\t"))
speedups = [float(row["equivalent_speedup"]) for row in rows]
if not speedups or not all(math.isfinite(s) and s > 0 for s in speedups):
    sys.exit("Expected a positive finite equivalent speedup for every measured case")
average = fmean(speedups)
below = [r["tokens"] for r, s in zip(rows, speedups) if s <= 0.95]
print(f"{len(rows) - len(below)}/{len(rows)} cases > 0.95; mean equivalent speedup = {average:.6f}")
if below:
    print(f"Equivalent speedup <= 0.95 at M={', '.join(below)}")
    if average <= 0.95:
        sys.exit(1)
PY_CHECK
