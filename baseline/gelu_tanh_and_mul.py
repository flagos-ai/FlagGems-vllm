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
"""Pinned gelu_tanh_and_mul workloads and vLLM-native resolution.

vLLM's native path is ``torch.ops._C.gelu_tanh_and_mul`` (registered by
``vllm._custom_ops``). It takes a preallocated ``out`` of shape ``(..., d)``
and a packed contiguous ``input`` of shape ``(..., 2 * d)`` and writes
``gelu_tanh(input[..., :d]) * input[..., d:]`` in fp32 arithmetic.

``native()`` resolves the compiled CUDA op directly; no local substitute is
used when the interface is unavailable.
"""

import importlib
import math
from functools import lru_cache
from importlib import metadata

import torch

OP_NAME = "gelu_tanh_and_mul"
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
IS_INPLACE = True
# Only out (arg 0) is written; repeated calls write identical values and the
# packed input is never mutated.
IDEMPOTENT_MUTATION = True
MUTATED_INPUTS = (0,)

NATIVE_MODULE = "vllm._custom_ops"
NATIVE_OP = "gelu_tanh_and_mul"
NATIVE_QUALIFIED = "_C::gelu_tanh_and_mul"
NATIVE_HOST_LAYER = "vllm._custom_ops"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_ARTIFACT = None

# Full packed input shapes (..., 2 * d), matching the benchmark.
SHAPES = (
    (1, 512),
    (1, 1024),
    (16, 512),
    (16, 1024),
    (496, 512),
    (512, 1024),
    (16384, 512),
    (16384, 1024),
    (64, 64),
    (4096, 4096),
    (64, 512, 512),
    (1, 28672),
    (16, 28672),
    (4096, 11008),
    (496, 37888),
)


def _shape(binding):
    if isinstance(binding, dict):
        shape = binding.get("shape")
    else:
        shape = binding
    try:
        shape = tuple(int(dim) for dim in shape)
    except (TypeError, ValueError):
        raise ValueError(f"invalid gelu_tanh_and_mul shape: {binding}") from None
    if not shape or any(dim < 0 for dim in shape):
        raise ValueError(f"invalid gelu_tanh_and_mul shape: {binding}")
    if shape[-1] <= 0 or shape[-1] % 2:
        raise ValueError(
            f"gelu_tanh_and_mul packed last dimension must be even: {binding}"
        )
    return shape


def _device_type(device):
    try:
        return torch.device(device).type
    except (RuntimeError, TypeError, ValueError):
        return str(device).split(":", 1)[0]


@lru_cache(maxsize=1)
def native():
    """Resolve vLLM's compiled torch.ops._C.gelu_tanh_and_mul."""
    global NATIVE_UNAVAILABLE_REASON, NATIVE_ARTIFACT
    try:
        importlib.import_module(NATIVE_MODULE)
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{NATIVE_MODULE}: {type(exc).__name__}: {exc}"
        return None
    op = getattr(getattr(torch.ops, "_C", None), NATIVE_OP, None)
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}: torch.ops._C.{NATIVE_OP} is not callable"
        )
        return None
    try:
        has_cuda = torch._C._dispatch_has_kernel_for_dispatch_key(
            NATIVE_QUALIFIED, "CUDA"
        )
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_QUALIFIED}: dispatch check failed: "
            f"{type(exc).__name__}: {exc}"
        )
        return None
    if not has_cuda:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_QUALIFIED} has no CUDA kernel in this vLLM build"
        )
        return None

    NATIVE_UNAVAILABLE_REASON = None
    NATIVE_ARTIFACT = {
        "resolved_api": f"torch.ops._C.{NATIVE_OP}",
        "host_layer": NATIVE_HOST_LAYER,
        "callable_module": getattr(op, "__module__", None),
    }
    try:
        NATIVE_ARTIFACT["vllm_version"] = metadata.version("vllm")
    except Exception as exc:
        NATIVE_ARTIFACT["version_error"] = f"{type(exc).__name__}: {exc}"
    return op


def usable_native(device=None):
    """Return vLLM's native callable when runnable on this CUDA device."""
    global NATIVE_UNAVAILABLE_REASON
    target = "cuda" if device is None else device
    if _device_type(target) != "cuda":
        if NATIVE_UNAVAILABLE_REASON is None:
            NATIVE_UNAVAILABLE_REASON = (
                f"{NATIVE_MODULE}: native requires CUDA device, got {target}"
            )
        return None
    op = native()
    if op is None:
        return None
    try:
        args = build_inputs({"shape": (1, 512)}, DTYPES[0], target)[0]
        op(*args)
        torch.cuda.synchronize(target)
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}: native probe failed: {type(exc).__name__}: {exc}"
        )
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op


def grid():
    """One binding per pinned packed input shape."""
    return [{"shape": shape} for shape in SHAPES]


def key_shape(binding):
    return list(_shape(binding))


def build_inputs(binding, dtype, device):
    """Side-effect-free constructor for the baseline collector (out, input)."""
    if dtype not in DTYPES:
        raise ValueError(f"gelu_tanh_and_mul workloads require {DTYPES}, got {dtype}")
    shape = _shape(binding)
    d = shape[-1] // 2
    device = torch.device(device)
    input_tensor = torch.randn(shape, dtype=dtype, device=device)
    out = torch.empty(shape[:-1] + (d,), dtype=dtype, device=device)
    return (out, input_tensor), {}


def config(binding, dtype):
    """Static JSON identity for the collected row."""
    shape = _shape(binding)
    d = shape[-1] // 2
    return {
        "inputs": {
            "out": {
                "shape": list(shape[:-1]) + [d],
                "dtype": str(dtype),
                "inplace": True,
            },
            "input": {
                "shape": list(shape),
                "dtype": str(dtype),
            },
        },
        "outputs": {
            "out": {
                "shape": list(shape[:-1]) + [d],
                "dtype": str(dtype),
                "inplace": True,
                "aliases": "out",
            }
        },
        "dims": {
            "num_tokens": math.prod(shape[:-1]),
            "packed_width": shape[-1],
            "d": d,
        },
    }
