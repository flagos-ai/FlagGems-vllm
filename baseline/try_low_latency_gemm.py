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

"""Workloads and vLLM native resolution for try_low_latency_gemm."""

import importlib

import torch

OP_NAME = "try_low_latency_gemm"
DTYPES = [torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None
NATIVE_MODULE = "vllm.models.kimi_k3.nvidia.low_latency_gemm"
NATIVE_NAME = "try_low_latency_gemm"

# (N, K) of vLLM's SM90 table, the one H100 and H800 use.
SM90_PROJECTIONS = (
    (1536, 128),
    (3072, 128),
    (1536, 7168),
    (3072, 7168),
    (2112, 7168),
    (2304, 1536),
    (4608, 1536),
    (3584, 7168),
    (6288, 7168),
    (12448, 7168),
    (7168, 768),
    (7168, 1536),
    (7168, 3072),
    (7168, 3584),
    (7168, 4224),
    (7168, 8448),
    (7168, 14336),
    (20480, 7168),
)
# The projections of vLLM's other two tables, which the SM103 table contains.
OTHER_PROJECTIONS = (
    (8448, 7168),
    (16896, 7168),
    (40960, 7168),
    (3216, 7168),
    (768, 7168),
    (1152, 1536),
    (768, 128),
    (7168, 384),
    (4224, 7168),
    (10240, 7168),
)
ALL_PROJECTIONS = SM90_PROJECTIONS + OTHER_PROJECTIONS
TOKENS = (1, 2, 4, 8, 16)


def native():
    """Resolve vLLM's try_low_latency_gemm, or None when vLLM lacks it."""
    global NATIVE_UNAVAILABLE_REASON
    try:
        module = importlib.import_module(NATIVE_MODULE)
        op = getattr(module, NATIVE_NAME)
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}.{NATIVE_NAME}: {type(exc).__name__}: {exc}"
        )
        return None
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}.{NATIVE_NAME} is not callable ({type(op).__name__})"
        )
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op


def grid():
    """SM90 projections by five token counts: 90 bindings, all BF16."""
    return [{"n": n, "k": k, "m": m} for n, k in SM90_PROJECTIONS for m in TOKENS]


def unsupported_reason(binding, dtype):
    """Why vLLM's kernel does not serve this binding, or None when it does.

    vLLM answers this itself. Its try_low_latency_gemm returns None for a shape
    and token count that the table of the current GPU has no winner for.
    """
    op = native()
    if op is None:
        return f"vLLM native unavailable: {NATIVE_UNAVAILABLE_REASON}"
    args, kwargs = build_inputs(binding, dtype, "cuda")
    if op(*args, **kwargs) is not None:
        return None
    return (
        f"vLLM returns None for (N, K, M) = "
        f"({binding['n']}, {binding['k']}, {binding['m']}) on this device"
    )


def build_inputs(binding, dtype, device):
    n, k, m = binding["n"], binding["k"], binding["m"]
    x = torch.randn((m, k), dtype=dtype, device=device)
    weight = torch.randn((n, k), dtype=dtype, device=device)
    return (x, weight), {}


def key_shape(binding):
    return [binding["n"], binding["k"], binding["m"]]


def config(binding, dtype):
    n, k, m = binding["n"], binding["k"], binding["m"]
    return {
        "inputs": {
            "x": {"shape": [m, k], "stride": [k, 1], "dtype": str(dtype)},
            "weight": {"shape": [n, k], "stride": [k, 1], "dtype": str(dtype)},
        },
        "outputs": {
            "out": {"shape": [m, n], "dtype": str(dtype), "aliases_inputs": False}
        },
        "dims": {"N": n, "K": k, "M": m},
        "mutation": "none",
    }
