#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Run inside the configured Ascend environment. LEVEL selects performance cases.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-python3}"
level="${LEVEL:-comprehensive}"
case "$level" in
    core|comprehensive) ;;
    *) echo "Expected LEVEL=core or LEVEL=comprehensive, got $level" >&2; exit 2 ;;
esac
export GEMS_VENDOR=ascend FLAGGEMS_VENDOR=ascend
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTEST_ADDOPTS= PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
run_dir="$PWD/logs/ascend_run_kda_projection_overlap_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
mkdir -p -- "$run_dir"
echo "Results: $run_dir"

"$python_bin" - "${BASE_DATA:-}" <<'PY' |& tee "$run_dir/environment.log"
import sys
import torch
import torch_npu
import flaggems_vllm as gems
from benchmark.conftest import check_h100_baseline

device = gems.runtime.torch_device_fn
assert gems.vendor_name == "ascend" and device.is_available(), "Ascend NPU required"
print(device.get_device_properties(device.current_device()))
print("torch", torch.__version__, "torch_npu", torch_npu.__version__, "CANN", torch.version.cann)
check_h100_baseline("ascend", sys.argv[1], "run_kda_projection_overlap")
PY
pytest_args=(-m pytest -o addopts= -p no:cacheprovider --disable-warnings --tb=short)
op=run_kda_projection_overlap
"$python_bin" "${pytest_args[@]}" -q "tests/test_$op.py" \
    --record json --output "$run_dir/correctness.json" --junitxml "$run_dir/correctness.xml" \
    |& tee "$run_dir/correctness.log"
"$python_bin" "${pytest_args[@]}" -qq -s "benchmark/test_$op.py" \
    --mode kernel --parallel 0 --level "$level" --warmup 10 --iter 50 --base-data "${BASE_DATA:-}" \
    --record json --output "$run_dir/performance.json" --junitxml "$run_dir/performance.xml" \
    --kda-case-table "$run_dir/performance_cases.tsv" |& tee "$run_dir/performance.log"

"$python_bin" - "$run_dir/performance_cases.tsv" <<'PY'
import csv
import sys

with open(sys.argv[1]) as stream:
    cases = list(csv.DictReader(stream, delimiter="\t"))
misses = [row["tokens"] for row in cases if not float(row["equivalent_speedup"]) > 0.95]
if misses:
    sys.exit(f"Equivalent speedup <= 0.95 at M={', '.join(misses)}")
print(f"All {len(cases)} cases exceeded 0.95")
PY
