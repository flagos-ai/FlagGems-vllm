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


class _Layer:
    """What the apply of a quant method reads from the layer it is given."""

    weight = None


def model_path(n, k):
    """The call vLLM's model code makes for a weight of this (N, K), or None.

    vLLM's public ``try_low_latency_gemm`` looks the table up and rebuilds its
    plan on every call. Its docstring says production does not use that path:
    the model code calls ``apply`` of a quant method that holds the plan it was
    built with. That call is the one to time.
    """
    if native() is None:
        return None
    module = importlib.import_module(NATIVE_MODULE)
    table = module._low_latency_table()
    spec = table.get((n, k)) if table is not None else None
    if spec is None:
        return None
    method = module.KimiK3LowLatencyLinearMethod(
        module._build_plan(spec), module._build_residual_plan(spec)
    )
    layer = _Layer()

    def apply(x, weight):
        layer.weight = weight
        return method.apply(layer, x)

    return apply


def grid():
    """The bindings the vLLM table of the current GPU registers, all BF16.

    Taken from vLLM itself: every (N, K) of its table for this device, with
    the token counts it registers without a residual. The operator applies to
    the same bindings.
    """
    module = importlib.import_module(NATIVE_MODULE)
    table = module._low_latency_table()
    if table is None:
        raise RuntimeError("vLLM has no low-latency GEMM table for this device")
    return [
        {"n": n, "k": k, "m": m}
        for (n, k), spec in sorted(table.items())
        for m in sorted(set(spec.dsv3_tokens) | {t for t, _ in spec.cute_configs})
    ]


def unsupported_reason(binding, dtype):
    """Why vLLM's kernel does not serve this binding, or None when it does.

    vLLM answers this itself. Its try_low_latency_gemm returns None for a shape
    and token count that the table of the current GPU does not register, and
    so does the operator.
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
