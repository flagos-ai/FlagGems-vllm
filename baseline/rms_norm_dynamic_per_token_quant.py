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

"""NVIDIA baseline definition for ``rms_norm_dynamic_per_token_quant``.

The native reference is vLLM's ``_custom_ops.rms_norm_dynamic_per_token_quant``
wrapper around the CUDA kernel ``rms_norm_dynamic_per_token_quant_kernel``. It
returns ``(output, scales)`` and updates ``residual`` in place.

When the native callable cannot be resolved (vLLM is missing or its build has
no registered CUDA kernel), ``native()`` returns ``None`` and keeps the reason
in ``NATIVE_UNAVAILABLE_REASON``. The benchmark then runs with ``torch_op=None``
and reports ``[vs Base]`` from the collected NVIDIA baseline (``--base-data``)
instead of timing a torch composition.
"""

import importlib
import os

import torch

OP_NAME = "rms_norm_dynamic_per_token_quant"
DTYPES = [torch.bfloat16]
IS_INPLACE = True
MUTATED_INPUTS = (5,)  # residual: positional index 5 of (input, ..., residual)

NATIVE_MODULE = "vllm._custom_ops"
NATIVE_NAME = "rms_norm_dynamic_per_token_quant"
NATIVE_MODULE_ENV = "FGV_NATIVE_MODULE"
NATIVE_NAME_ENV = "FGV_NATIVE_NAME"
NATIVE_UNAVAILABLE_REASON = None

EPS = 1e-6
INPUT_SEED = 20261222
FP8_SCALE_UB = 2.0

# (num_tokens, hidden_size): benchmark/core_shapes.yaml core shapes.
SHAPES = [
    (1, 2048),
    (1, 4096),
    (1, 5120),
    (16, 2048),
    (64, 4096),
    (256, 5120),
    (1024, 4096),
    (4096, 2048),
    (8192, 4096),
]


def _fp8_quant_dtype():
    """Return the FP8 e4m3 dtype usable by this backend, or None.

    FP8 is only skipped when the runtime has no FP8 dtype or the current
    device cannot host it. ROCm-family runtimes prefer float8_e4m3fnuz;
    NVIDIA needs sm89+ for Triton's in-kernel FP8 cast/store.
    """
    e4m3fn = getattr(torch, "float8_e4m3fn", None)
    e4m3fnuz = getattr(torch, "float8_e4m3fnuz", None)
    if getattr(torch.version, "hip", None) is not None:
        dtype = e4m3fnuz or e4m3fn
    else:
        dtype = e4m3fn or e4m3fnuz
    if dtype is None:
        return None
    try:
        import flaggems_vllm
        from flaggems_vllm.utils.device_info import get_device_capability
    except Exception:
        return None
    if flaggems_vllm.vendor_name == "nvidia":
        major, minor = get_device_capability()
        if major * 10 + minor < 89:
            return None
    try:
        torch.empty(1, dtype=dtype, device=flaggems_vllm.device)
    except Exception:
        return None
    return dtype


def _quant_dtype(binding):
    if binding["quant_dtype"] == "int8":
        return torch.int8
    if binding["quant_dtype"] in ("float8_e4m3fn", "float8_e4m3fnuz"):
        dtype = getattr(torch, binding["quant_dtype"], None)
        if dtype is None:
            raise RuntimeError(
                f"{binding['quant_dtype']} is unavailable in this torch build"
            )
        return dtype
    raise ValueError(f"unsupported quant dtype: {binding['quant_dtype']}")


def native(backend=None):
    """Resolve the vendor-native callable, or ``None`` with the reason kept.

    The default target is vLLM's own native op. A vendor plugin can point this
    module at its chip-specific native interface without editing the file by
    exporting ``FGV_NATIVE_MODULE`` and ``FGV_NATIVE_NAME`` (the ``backend``
    argument is informational only; it does not select the target).
    """
    global NATIVE_UNAVAILABLE_REASON
    NATIVE_UNAVAILABLE_REASON = None
    module_name = os.environ.get(NATIVE_MODULE_ENV, NATIVE_MODULE)
    op_name = os.environ.get(NATIVE_NAME_ENV, NATIVE_NAME)
    origin = f"{module_name}.{op_name}"
    try:
        module = importlib.import_module(module_name)
        op = getattr(module, op_name)
        if not callable(op):
            raise TypeError(f"{origin} is not callable")
        if module_name == NATIVE_MODULE and op_name == NATIVE_NAME:
            if getattr(op, "__module__", module.__name__) != module.__name__:
                raise TypeError(
                    f"{op_name} is re-exported from "
                    f"{getattr(op, '__module__', '?')}, refusing to use it"
                )
            if not torch._C._dispatch_has_kernel_for_dispatch_key(
                f"_C::{op_name}", "CUDA"
            ):
                raise RuntimeError(
                    f"{origin}: vLLM build has no registered CUDA kernel for "
                    f"_C::{op_name}"
                )
        return op
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{origin}: {type(exc).__name__}: {exc}"
        return None


def grid():
    """Measured variants: shape x quant dtype (FP8 only where supported)."""
    variants = [("int8", None)]
    fp8_dtype = _fp8_quant_dtype()
    if fp8_dtype is not None:
        variants.append((str(fp8_dtype).split(".")[-1], FP8_SCALE_UB))
    bindings = []
    for tokens, hidden_size in SHAPES:
        for quant_dtype, scale_ub in variants:
            bindings.append(
                {
                    "shape": [tokens, hidden_size],
                    "quant_dtype": quant_dtype,
                    "scale_ub": scale_ub,
                }
            )
    return bindings


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    hidden_size = shape[-1]
    generator = torch.Generator(device="cpu").manual_seed(INPUT_SEED)

    def randn(tensor_shape):
        return (
            torch.randn(tensor_shape, generator=generator)
            .to(device=device, dtype=dtype)
            .contiguous()
        )

    input = randn(shape)
    weight = randn((hidden_size,))
    residual = randn(shape)
    scale_ub = (
        None
        if binding["scale_ub"] is None
        else torch.tensor(
            float(binding["scale_ub"]), dtype=torch.float32, device=device
        )
    )
    quant_dtype = _quant_dtype(binding)
    return (input, weight, EPS, quant_dtype, scale_ub, residual), {}


def key_shape(binding):
    tokens, hidden_size = binding["shape"]
    suffix = binding["quant_dtype"]
    if binding["scale_ub"] is not None:
        suffix += f"_ub{binding['scale_ub']:g}"
    return f"t{tokens}_h{hidden_size}_{suffix}"


def config(binding, dtype):
    tokens, hidden_size = binding["shape"]
    quant_dtype = _quant_dtype(binding)
    dtype_name = str(dtype)
    inputs = {
        "input": {"shape": [tokens, hidden_size], "dtype": dtype_name},
        "weight": {"shape": [hidden_size], "dtype": dtype_name},
        "epsilon": {"scalar": EPS},
        "residual": {"shape": [tokens, hidden_size], "dtype": dtype_name},
    }
    if binding["scale_ub"] is not None:
        inputs["scale_ub"] = {
            "shape": [],
            "dtype": "torch.float32",
            "value": binding["scale_ub"],
        }
    return {
        "inputs": inputs,
        "outputs": {
            "output": {"shape": [tokens, hidden_size], "dtype": str(quant_dtype)},
            "scales": {"shape": [tokens, 1], "dtype": "torch.float32"},
        },
        "dims": {
            "shape": [tokens, hidden_size],
            "num_tokens": tokens,
            "hidden_size": hidden_size,
            "quant_dtype": str(quant_dtype),
            "scale_ub": binding["scale_ub"],
        },
        "input_seed": INPUT_SEED,
        "mutation": ["residual"],
    }
