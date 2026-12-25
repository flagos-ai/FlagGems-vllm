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

"""Convert between FP16/BF16/FP32 and FP8 (E4M3) cache storage.

Enflame GCU backend copy of ``flaggems_vllm.ops.convert_fp8``. Quantization
computes ``satfinite_e4m3(float(input) / scale)``; dequantization computes
``cast(float(fp8(input)) * scale)``.

On GCU both ``/`` and ``tl.div_rn`` lower to reciprocal-multiply, which
differs from IEEE round-to-nearest division by 1 ULP and flips E4M3 rounding
ties. The quantize path therefore recovers the IEEE-rounded quotient with a
Markstein two-step FMA refinement, using the exact float32 reciprocal of the
scale computed on the host and single-rounding FMAs. Inputs outside the
normal finite range (zero, subnormal, infinite, NaN, or subnormal quotient)
fall back to plain division, which matches IEEE semantics for those cases.
"""

import logging
import math
import struct
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.fp8_storage import decode_e4m3fn
from flaggems_vllm.utils import libentry, libtuner
from flaggems_vllm.utils.fp8_encode import fp8_e4m3fn_bits

__all__ = ["convert_fp8"]

logger = logging.getLogger(__name__)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_FP8_STORAGE_DTYPES = (torch.uint8, torch.float8_e4m3fn)
_SUPPORTED_KV_DTYPES = ("fp8", "fp8_e4m3")
_F32_MAX = 3.4028234663852886e38
_F32_MIN_NORMAL = 1.1754943508222875e-38


@lru_cache(maxsize=1)
def _software_fp8_encode() -> bool:
    """Whether this backend needs the bit-level E4M3FN codec."""
    from flaggems_vllm.utils.device_info import kernel_supports_fp8_e4m3

    return not kernel_supports_fp8_e4m3()


def _exact_reciprocal_f32(scale: float) -> float:
    """RNE32(1 / f32(scale)) computed in host Python without float64 losing.

    ``scale`` is rounded to float32 first (matching the kernel's scalar), and
    the reciprocal of that float32 value is rounded back to float32. float64
    has enough excess precision that rounding the quotient twice is exact for
    float32 division, so this is bit-identical to IEEE float32 ``1.0 / s``.
    Non-finite or out-of-range scales return 0.0; the kernel guard then takes
    the plain-division fallback.
    """
    try:
        s = struct.unpack("<f", struct.pack("<f", float(scale)))[0]
    except (OverflowError, ValueError):
        return 0.0
    if not math.isfinite(s) or s == 0.0:
        return 0.0
    try:
        r = struct.unpack("<f", struct.pack("<f", 1.0 / s))[0]
    except (OverflowError, ValueError):
        return 0.0
    return r


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("convert_fp8"),
    key=["n_elements"],
    warmup=5,
    rep=20,
    use_cuda_graph=False,
)
@triton.jit
def _convert_fp8_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    scale,
    inv_scale,
    IS_QUANT: tl.constexpr,
    SOFTWARE_FP8: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offsets < n_elements
    scale_f32 = scale.to(tl.float32)
    if IS_QUANT:
        values = tl.load(in_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        inv = inv_scale.to(tl.float32)
        q0 = values * inv
        rem = tl.fma(-q0, scale_f32, values)
        quotient = tl.fma(rem, inv, q0)
        finite_v = (values == values) & (tl.abs(values) != float("inf"))
        finite_s = (scale_f32 == scale_f32) & (tl.abs(scale_f32) != float("inf"))
        finite_i = (inv == inv) & (tl.abs(inv) != float("inf"))
        finite_q0 = (q0 == q0) & (tl.abs(q0) != float("inf"))
        finite_q = (quotient == quotient) & (tl.abs(quotient) != float("inf"))
        normal = (
            (tl.abs(inv) >= 1.1754943508222875e-38)
            & (tl.abs(q0) >= 1.1754943508222875e-38)
            & (tl.abs(quotient) >= 1.1754943508222875e-38)
        )
        use_fast = finite_v & finite_s & finite_i & finite_q0 & finite_q & normal
        scaled = tl.where(use_fast, quotient, values / scale_f32)
        if SOFTWARE_FP8:
            code = fp8_e4m3fn_bits(scaled).to(tl.uint32)
        else:
            code = scaled.to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.uint32)
        # CUDA's satfinite conversion canonicalizes every NaN to 0x7f.
        code = tl.where((code & 0x7F) == 0x7F, 0x7F, code).to(tl.uint8)
        tl.store(out_ptr + offsets, code, mask=mask)
    else:
        bits = tl.load(in_ptr + offsets, mask=mask, other=0)
        if SOFTWARE_FP8:
            values = decode_e4m3fn(bits)
        else:
            values = bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        values = values * scale_f32
        tl.store(out_ptr + offsets, values.to(out_ptr.dtype.element_ty), mask=mask)


def _fp8_view(tensor):
    """Return a uint8 view sharing the bytes of a 1-byte fp8 tensor."""
    if tensor.dtype == torch.uint8:
        return tensor
    return tensor.view(torch.uint8)


def convert_fp8(
    output: torch.Tensor,
    input: torch.Tensor,
    scale: float = 1.0,
    kv_dtype: str = "fp8",
) -> None:
    """Convert between FP16/BF16/FP32 and FP8 (E4M3) storage in place.

    Quantizes when ``input`` is floating point and ``output`` is 1-byte fp8
    storage (``uint8`` or ``float8_e4m3fn``); dequantizes in the opposite
    direction. ``scale`` follows vLLM's convention: quantization computes
    ``input / scale`` and dequantization computes ``fp8 * scale``. ``kv_dtype``
    selects the fp8 format and must be ``"fp8"`` or ``"fp8_e4m3"`` (E4M3 with
    satfinite rounding).

    Args:
        output: destination tensor, same shape/device as ``input``, contiguous.
        input: source tensor, contiguous.
        scale: scalar scale factor (default 1.0).
        kv_dtype: fp8 cache dtype name (default "fp8").
    """
    logger.debug("GEMS_ENFLAME CONVERT_FP8")
    if not isinstance(output, torch.Tensor) or not isinstance(input, torch.Tensor):
        raise TypeError("output and input must be torch.Tensors")
    if not isinstance(scale, (int, float)):
        raise TypeError(f"scale must be a real scalar, got {type(scale).__name__}")
    if input.device != output.device:
        raise ValueError("output and input must be on the same device")
    if input.device.type in ("cpu", "meta"):
        raise NotImplementedError("convert_fp8 requires an accelerator device")
    if input.layout != torch.strided or output.layout != torch.strided:
        raise NotImplementedError("convert_fp8 requires strided tensors")
    if input.shape != output.shape:
        raise ValueError(
            f"shape mismatch: input {tuple(input.shape)} vs "
            f"output {tuple(output.shape)}"
        )
    if not input.is_contiguous() or not output.is_contiguous():
        raise ValueError("input and output must be contiguous")
    if kv_dtype not in _SUPPORTED_KV_DTYPES:
        raise ValueError(f"Unsupported kv_dtype: {kv_dtype}")

    quantize = input.dtype in _FLOAT_DTYPES and output.dtype in _FP8_STORAGE_DTYPES
    dequantize = input.dtype in _FP8_STORAGE_DTYPES and output.dtype in _FLOAT_DTYPES
    if not (quantize or dequantize):
        raise NotImplementedError(
            "convert_fp8 supports float16/bfloat16/float32 <-> fp8 storage "
            "(uint8 or float8_e4m3fn), got "
            f"input={input.dtype}, output={output.dtype}"
        )

    n = input.numel()
    if n == 0:
        return

    in_arg = _fp8_view(input) if dequantize else input
    out_arg = _fp8_view(output) if quantize else output
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    with runtime.torch_device_fn.device(input.device):
        _convert_fp8_kernel[grid](
            in_arg,
            out_arg,
            n,
            float(scale),
            _exact_reciprocal_f32(scale),
            IS_QUANT=quantize,
            SOFTWARE_FP8=_software_fp8_encode(),
        )
