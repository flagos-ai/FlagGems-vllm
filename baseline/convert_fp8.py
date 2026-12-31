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

"""convert_fp8 workloads and exact vLLM native resolution.

``vllm._custom_ops.convert_fp8(output, input, scale=1.0, kv_dtype="fp8")`` is
a thin wrapper around ``torch.ops._C_cache_ops.convert_fp8``.  It converts
element-wise between FP16/BF16/FP32 and 1-byte E4M3 FP8 cache storage in both
directions:

* quantize: ``float(input) / scale`` -> satfinite E4M3 bytes;
* dequantize: E4M3 bytes -> ``float * scale`` in the output float dtype.

A binding therefore fixes a ``direction`` ("quant" or "dequant") and a tensor
``shape``; the collector's dtype loop supplies the float-side dtype, while the
FP8 side is always ``torch.uint8`` (vLLM's KV cache storage).  ``native()``
resolves the public vLLM wrapper, importing ``vllm._custom_ops`` lazily because
only a vLLM build with the compiled cache extension can run it.
"""

from functools import lru_cache
from importlib import metadata

import torch

OP_NAME = "convert_fp8"
# The dtype loop walks the float side; both directions use it as input or output.
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
IS_INPLACE = True
# The destination tensor at argument 0 is overwritten; the source is read-only.
MUTATED_INPUTS = (0,)
# Writing the same converted bytes over the same destination is repeatable.
IDEMPOTENT_MUTATION = True

SCALE = 1.0
KV_DTYPE = "fp8"
NATIVE_MODULE = "vllm._custom_ops"
NATIVE_NAME = "convert_fp8"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_ARTIFACT = None

# Small / medium / large, plus the flat 1-D shape used by FP8 test-data helpers.
SHAPES = (
    (1,),
    (1, 4096),
    (16, 1024),
    (128, 1024),
    (4096, 256),
    (1048576,),
    (4096, 4096),
)
DIRECTIONS = ("quant", "dequant")


@lru_cache(maxsize=1)
def native():
    """Resolve ``vllm._custom_ops.convert_fp8``, or None if unavailable."""
    global NATIVE_UNAVAILABLE_REASON, NATIVE_ARTIFACT
    try:
        import vllm._custom_ops as vllm_ops

        wrapper = getattr(vllm_ops, NATIVE_NAME)
        # Importing vllm._custom_ops loads the compiled cache extension; the
        # schema attribute only exists when that extension registered it.
        getattr(torch.ops._C_cache_ops, OP_NAME)
    except Exception as exc:  # noqa: BLE001 - reported, never raised
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}.{NATIVE_NAME}: {type(exc).__name__}: {exc}"
        )
        NATIVE_ARTIFACT = None
        return None
    if not callable(wrapper):
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}.{NATIVE_NAME} is not callable "
            f"({type(wrapper).__name__})"
        )
        NATIVE_ARTIFACT = None
        return None

    def launch(output, input, scale=1.0, kv_dtype="fp8"):
        return wrapper(output, input, scale, kv_dtype)

    NATIVE_UNAVAILABLE_REASON = None
    NATIVE_ARTIFACT = {"resolved_api": f"{NATIVE_MODULE}.{NATIVE_NAME}"}
    try:
        NATIVE_ARTIFACT["vllm_version"] = metadata.version("vllm")
    except Exception as exc:  # noqa: BLE001 - provenance is best effort
        NATIVE_ARTIFACT["version_error"] = f"{type(exc).__name__}: {exc}"
    return launch


def _device_type(device):
    try:
        return torch.device(device).type
    except (RuntimeError, TypeError, ValueError):
        return str(device).split(":", 1)[0]


def usable_native(device=None):
    """Return the vLLM native callable when runnable on this CUDA device."""
    global NATIVE_UNAVAILABLE_REASON
    target = "cuda" if device is None else device
    if _device_type(target) != "cuda":
        if NATIVE_UNAVAILABLE_REASON is None:
            NATIVE_UNAVAILABLE_REASON = (
                f"{NATIVE_MODULE}.{NATIVE_NAME}: native requires CUDA device, "
                f"got {target}"
            )
        return None
    op = native()
    if op is None:
        return None
    try:
        src = torch.ones((1,), dtype=torch.float16, device=target)
        dst = torch.empty((1,), dtype=torch.uint8, device=target)
        op(dst, src)
        torch.cuda.synchronize()
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}.{NATIVE_NAME}: native probe failed: "
            f"{type(exc).__name__}: {exc}"
        )
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op


def grid():
    """One binding per (direction, shape), fp8 side stored as uint8."""
    return [
        {"direction": direction, "shape": list(shape)}
        for direction in DIRECTIONS
        for shape in SHAPES
    ]


def key_shape(binding):
    """Semantic key shared with the benchmark baseline lookup."""
    dims = "x".join(str(dim) for dim in binding["shape"])
    return f"{binding['direction']}_{dims}"


def build_inputs(binding, dtype, device):
    if dtype not in DTYPES:
        raise ValueError(
            "convert_fp8 workloads require float16, bfloat16 or float32, "
            f"got {dtype}"
        )
    shape = tuple(binding["shape"])
    direction = binding["direction"]
    generator = torch.Generator(device=device).manual_seed(0)
    if direction == "quant":
        input = torch.randn(shape, dtype=dtype, device=device, generator=generator)
        output = torch.empty(shape, dtype=torch.uint8, device=device)
    elif direction == "dequant":
        input = torch.randint(
            0,
            256,
            shape,
            dtype=torch.int32,
            device=device,
            generator=generator,
        ).to(torch.uint8)
        output = torch.empty(shape, dtype=dtype, device=device)
    else:
        raise ValueError(f"unknown direction: {direction!r}")
    return (output, input, SCALE, KV_DTYPE), {}


def config(binding, dtype):
    shape = list(binding["shape"])
    direction = binding["direction"]
    if direction == "quant":
        src_dtype, dst_dtype = str(dtype), "torch.uint8"
    else:
        src_dtype, dst_dtype = "torch.uint8", str(dtype)
    dst = {
        "shape": shape,
        "dtype": dst_dtype,
        "note": "in-place FP8/float destination tensor",
    }
    return {
        "inputs": {
            "output": dst,
            "input": {"shape": shape, "dtype": src_dtype},
            "scale": {"scalar": SCALE},
            "kv_dtype": {"scalar": KV_DTYPE},
        },
        "outputs": {"output": {"shape": shape, "dtype": dst_dtype}},
        "dims": {
            "numel": int(torch.tensor(shape).prod().item()),
            "direction": direction,
        },
    }
