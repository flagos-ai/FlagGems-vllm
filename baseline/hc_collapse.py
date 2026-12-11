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

"""NVIDIA vLLM reference and workload for hyperconnection collapse."""

import torch

OP_NAME = "hc_collapse"
DTYPES = [torch.bfloat16]
IS_INPLACE = False
MUTATED_INPUTS = ()
NATIVE_UNAVAILABLE_REASON = None
# vLLM tests/kernels/mhc/test_mhc_kernels.py
# test_hc_collapse_preserves_weighted_residual_sum.
SHAPES = [
    [0, 4, 5120],
    [1, 4, 5120],
    [33, 4, 5137],
    [128, 4, 5120],
    [1024, 4, 5120],
    [2, 1, 513],
    [7, 8, 5137],
    [65537, 4, 65],
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton
    except (ImportError, AttributeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return hc_collapse_triton


def all_cases():
    return [{"shape": list(s), "strided": b} for s in SHAPES for b in (False, True)]


def grid():
    return [binding for binding in all_cases() if binding["shape"][0] > 0]


def build_inputs(binding, dtype, device):
    t, c, h = binding["shape"]
    step = 2 if binding.get("strided", False) else 1
    x = torch.randn(t, c, h * step, dtype=dtype, device=device)[..., ::step]
    p = torch.rand(t, c, dtype=torch.float32, device=device)
    if step == 2:
        p = p.t().contiguous().t()
    if t and c:
        p[0].zero_()
        p[0, -1] = 1
    if t > 1 and c == 4:
        p[1].fill_(1)
        x[1, 1] = -x[1, 0]
        x[1, 3] = -x[1, 2]
    return (x, p), {}


def key_shape(binding):
    return [*binding["shape"], int(binding.get("strided", False))]


def config(binding, dtype):
    t, c, h = binding["shape"]
    step = 2 if binding.get("strided", False) else 1
    return {
        "inputs": {
            "x": {
                "shape": [t, c, h],
                "dtype": str(dtype),
                "stride": [c * h * step, h * step, step],
            },
            "pre_mix": {
                "shape": [t, c],
                "dtype": "torch.float32",
                "stride": [1, t] if step == 2 else [c, 1],
            },
        },
        "outputs": {"out": {"shape": [t, h], "dtype": str(dtype)}},
        "dims": {"shape": [t, c, h], "strided": step == 2},
    }
