#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Run from a CANN shell with the repository's torch_npu / Triton environment.
# For an offline machine set FLA_NPU_WHEEL to a local flashserve wheel.
# Detect the device family or override it with FLA_NPU_TARGET=a2, a3 or a5.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export FLAGGEMS_CHUNK_KDA_BACKEND=auto FG_KDA_ASCEND_BASELINE=fla_npu
unset FGV_BASELINE_SOURCE FLAGGEMS_ASCEND_KDA_BT FLAGGEMS_ASCEND_KDA_NEUMANN_STAGES
unset FLAGGEMS_ASCEND_KDA_FUSED_STATE FLAGGEMS_ASCEND_KDA_H_BUDGET_MB

version=26.9.1
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python - "$tmp/target" <<'PY'
import os
import sys
from pathlib import Path

import torch
try:
    import torch_npu
except ImportError as exc:
    raise SystemExit(f"Load CANN and a matching torch_npu build first. {exc}")

if not torch.npu.is_available():
    raise SystemExit("No Ascend NPU available")
device = torch.npu.get_device_name(0)
print("Device", device, "torch", torch.__version__, "torch_npu", torch_npu.__version__)
families = {"910_93": "a3", "910c": "a3", "910b": "a2", "950": "a5"}
detected = next((family for chip, family in families.items() if chip in device.lower()), None)
target = os.environ.get("FLA_NPU_TARGET") or detected
if target not in {"a2", "a3", "a5"}:
    raise SystemExit(f"Set FLA_NPU_TARGET to a2, a3 or a5 for {device}")
Path(sys.argv[1]).write_text(target)
PY
package="flash-linear-attention-npu-$(cat "$tmp/target")"

# Use the pinned release without replacing torch, Triton, or any site packages.
installed=$(python -c 'import sys, importlib.metadata as m; print(m.version(sys.argv[1]))' "$package" 2>/dev/null || true)
if [[ -n "${FLA_NPU_WHEEL:-}" || "$installed" != "$version" ]]; then
    installer=(python -m pip)
    if ! python -m pip --version &>/dev/null; then
        # The testbench uses a pip-free venv and ships pip with the base interpreter.
        installer=(pip --python "$(command -v python)")
    fi
    "${installer[@]}" install --disable-pip-version-check --target "$tmp/pkg" --no-deps \
        --only-binary=:all: --index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/ \
        "${FLA_NPU_WHEEL:-$package==$version}"
    export PYTHONPATH="$tmp/pkg:$PYTHONPATH"
fi

# CANN can initialize during import of torch_npu, before the FLA wrapper loads.
vendor=$(python -c 'import importlib.metadata as m, sys; print(m.distribution(sys.argv[1]).locate_file("fla_npu/opp/vendors/fla_npu_transformer"))' "$package")
export ASCEND_CUSTOM_OPP_PATH="$vendor:$vendor/op_api/lib${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

python - "$package" "$version" <<'PY'
import importlib.metadata as metadata
import sys

import torch
import torch_npu
import flaggems_vllm
from fla_npu.ops.ascendc import chunk_kda_fwd
from flaggems_vllm.runtime.backend._ascend.FLA.chunk_kda import HAS_TLE_KDA, chunk_kda

package, version = sys.argv[1:]
if metadata.version(package) != version or not callable(chunk_kda_fwd):
    raise SystemExit(f"Expected flashserve {package}=={version}")
if flaggems_vllm.vendor_name != "ascend" or not HAS_TLE_KDA or flaggems_vllm.chunk_kda is not chunk_kda:
    raise SystemExit("The optimized Ascend chunk_kda backend is unavailable")
print(f"Reference {package}=={version} from {metadata.distribution(package).locate_file('fla_npu')}")
PY

python -m pytest -q tests/test_FLA/test_chunk_kda.py -m chunk_kda

# Compare both returned tensors on the three actual timing shapes.
python - <<'PY'
import math
import torch
from benchmark.test_FLA.test_chunk_kda import (
    ChunkKDABenchmark,
    _chunk_kda_fla_npu_fused,
    _get_baseline_op,
)

import flaggems_vllm

if _get_baseline_op() is not _chunk_kda_fla_npu_fused:
    raise SystemExit("Expected the flashserve fused forward")
torch.manual_seed(42)
bench = ChunkKDABenchmark(op_name="chunk_kda", torch_op=_chunk_kda_fla_npu_fused)
with torch.inference_mode():
    for *args, kwargs in bench.get_input_iter(torch.bfloat16):
        state = kwargs["initial_state"]
        offsets = kwargs["cu_seqlens"]
        native = dict(kwargs, initial_state=state.clone(),
                      cu_seqlens=None if offsets is None else offsets.tolist())
        expected = _chunk_kda_fla_npu_fused(*args, **native)
        if not torch.equal(native["initial_state"], state):
            raise SystemExit("The installed FLA kernel mutates its state. Repeated timing is unsafe.")
        actual = flaggems_vllm.chunk_kda(*args, **kwargs)
        for name, x, y in zip(("output", "final_state"), actual, expected):
            if x is None or y is None or x.shape != y.shape or x.dtype != y.dtype:
                raise SystemExit(f"Incompatible {name} from FLA and FlagGems")
            ref = y.float()
            error = (x.float() - ref).norm().item() / (ref.norm().item() + 1e-8)
            print(f"N={len(state)} {name} relative RMS {error:.6f}")
            if not math.isfinite(error) or error >= 0.005:
                raise SystemExit(f"{name} exceeds the native comparison tolerance")
        del expected, actual, ref, x, y
PY

# Operator mode synchronizes around whole calls, even for a multi-kernel baseline.
mkdir -p .ci
out=$(mktemp -d "$PWD/.ci/chunk-kda.XXXXXXXX")
echo "Results $out"
python -m pytest -s -q benchmark/test_FLA/test_chunk_kda.py --level core \
    --mode operator --warmup 300 --iter 1500 --record json --output "$out/result.json" \
    | tee "$out/benchmark.log"

python - "$out/result.json" <<'PY'
import json
import math
import sys

with open(sys.argv[1]) as f:
    groups = json.load(f)["chunk_kda"]["details"]
rows = [r for g in groups if g["dtype"] == "torch.bfloat16" and g["mode"] == "operator"
        for r in g["result"]]
if len(rows) != 3:
    raise SystemExit(f"Expected 3 BF16 operator measurements, got {len(rows)}")
speedups = []
for name, row in zip(("8192", "packed-6", "8x1024"), rows):
    base, kernel = row.get("latency_base"), row.get("latency")
    if not all(x and x > 0 and math.isfinite(x) for x in (base, kernel)):
        raise SystemExit(f"Missing valid FLA or FlagGems time for {name}")
    speedups.append(base / kernel)
    print(f"{name:>8}  FLA {base:.4f} ms   FlagGems {kernel:.4f} ms   {base / kernel:.3f}x")
if min(speedups) < 0.9:
    raise SystemExit("At least one chunk_kda shape is below 0.9x")
PY
