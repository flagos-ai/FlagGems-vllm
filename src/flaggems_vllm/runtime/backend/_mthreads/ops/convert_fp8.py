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

"""Convert between FP16/BF16/FP32 and FP8 (E4M3) cache storage on MUSA.

MThreads backend copy of ``flaggems_vllm.ops.convert_fp8``. Quantization
computes ``satfinite_e4m3(float(input) / scale)``; dequantization computes
``cast(float(fp8(input)) * scale)``.

On MUSA the compiler lowers both ``/`` and ``tl.div_rn`` to a reciprocal
multiply, which differs from IEEE round-to-nearest division by up to 1 ULP and
flips E4M3 rounding ties (e.g. ``25.375 / 3.5`` is exactly 7.25, but the
reciprocal product is 7.2500005 and rounds up to 0x4F instead of ties-to-even
0x4E). The quantize path therefore recovers the IEEE-rounded quotient with a
Markstein two-step FMA refinement, using the exact float32 reciprocal of the
scale computed on the host and single-rounding FMAs. Inputs outside the
normal finite range (zero, subnormal, infinite, NaN, or subnormal quotient)
fall back to plain division, which matches IEEE semantics for those cases.
"""

import logging
import math
import struct

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.convert_fp8 import _prepare_convert_fp8, _software_fp8_encode
from flaggems_vllm.ops.fp8_storage import decode_e4m3fn
from flaggems_vllm.utils import libentry, libtuner
from flaggems_vllm.utils.fp8_encode import fp8_e4m3fn_bits

__all__ = ["convert_fp8"]

logger = logging.getLogger(__name__)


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
    logger.debug("GEMS_MTHREADS CONVERT_FP8")
    prepared = _prepare_convert_fp8(output, input, scale, kv_dtype)
    if prepared is None:
        return
    quantize, in_arg, out_arg, n, scale_f32, device = prepared
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    with runtime.torch_device_fn.device(device):
        _convert_fp8_kernel[grid](
            in_arg,
            out_arg,
            n,
            scale_f32,
            _exact_reciprocal_f32(scale),
            IS_QUANT=quantize,
            SOFTWARE_FP8=_software_fp8_encode(),
        )
