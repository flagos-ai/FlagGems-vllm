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
"""Ascend FP16/BF16/FP32 <-> FP8 E4M3FN conversion.

Ascend 910B has no hardware FP8 cast, so quantization uses an exact
round-to-nearest-even satfinite E4M3FN encoder and dequantization decodes the
byte with int32 bit arithmetic to FP32. Persistent programs stride over tiles
to keep the conversion bandwidth-bound instead of launching one program per
small block.
"""

import logging
import os
from contextlib import contextmanager, nullcontext
from threading import RLock

import torch
import triton
import triton.language as tl
import triton.runtime.driver as triton_driver

from flaggems_vllm import runtime
from flaggems_vllm.ops.convert_fp8 import _prepare_convert_fp8

try:
    from triton.backends.ascend.compiler import NPUOptions
except ImportError:
    NPUOptions = None

logger = logging.getLogger(__name__)

_BLOCK_SIZE = 4096
_MAX_PROGRAMS = 65535
_VECTOR_CORES_CACHE = {}
_FALLBACK_WARNED = set()
_ALL_BLOCKS_PARALLEL_LOCK = RLock()
_AUTO_BLOCKIFY_OPTION = (
    {"enable_auto_blockify": False}
    if NPUOptions is not None and hasattr(NPUOptions, "enable_auto_blockify")
    else {}
)


@contextmanager
def _without_all_blocks_parallel():
    """Compile the manually grid-strided kernel without auto-blockify."""
    with _ALL_BLOCKS_PARALLEL_LOCK:
        previous = os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
        try:
            yield
        finally:
            if previous is not None:
                os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = previous


def _device_index(device) -> int:
    index = device.index
    if index is None:
        index = runtime.torch_device_fn.current_device()
    return int(index)


def _get_vector_core_num(device) -> int:
    index = _device_index(device)
    if index in _VECTOR_CORES_CACHE:
        return _VECTOR_CORES_CACHE[index]
    cores = 0
    try:
        import torch_npu  # noqa: F401

        with torch.npu.device(index):
            cores = int(torch.npu.get_device_limit(index)["vector_core_num"])
    except Exception:  # noqa: BLE001 - try Triton driver properties next
        cores = 0
    if cores <= 0:
        try:
            props = triton_driver.active.utils.get_device_properties(index)
            cores = int(props["num_vectorcore"])
        except Exception:  # noqa: BLE001 - try torch device properties next
            cores = 0
    if cores <= 0:
        try:
            props = runtime.torch_device_fn.get_device_properties(index)
            cores = int(getattr(props, "vector_core_num", 0) or 0)
        except Exception:  # noqa: BLE001 - fall back to a single program
            cores = 0
    cores = max(cores, 0)
    _VECTOR_CORES_CACHE[index] = cores
    return cores


@triton.jit
def _encode_e4m3fn_bits(x):
    """Bit-exact satfinite E4M3FN encoding of a finite/NaN FP32 value."""
    fp8_max_f32_bits: tl.constexpr = 0x43E00000
    normal_rounding_bias: tl.constexpr = 0x0007FFFF - 0x3C000000
    bits = x.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    is_nan = magnitude > 0x7F800000
    clamped = tl.minimum(magnitude, fp8_max_f32_bits)
    rounded = clamped + normal_rounding_bias
    rounded += (clamped >> 20) & 1
    normal = rounded >> 20
    subnormal = (clamped.to(tl.float32, bitcast=True) * 512.0 + 8388608.0).to(
        tl.int32, bitcast=True
    ) - 0x4B000000
    code = tl.maximum(normal, tl.minimum(subnormal, 8))
    signed = code | ((bits >> 24) & 0x80)
    return tl.where(is_nan, 0x7F, signed)


@triton.jit
def _decode_e4m3fn(bits):
    """Decode an E4M3FN byte to FP32 without uint32-to-float casts."""
    i = bits.to(tl.int32)
    mag = i & 0x7F
    exponent = mag >> 3
    mantissa = mag & 7
    sign = (i & 0x80) << 24
    normal = ((mag + 0x3C0) << 20).to(tl.float32, bitcast=True)
    subnormal = mantissa.to(tl.float32) * 0.001953125
    value = tl.where(exponent == 0, subnormal, normal)
    value = tl.where(mag == 0x7F, float("nan"), value)
    return (value.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["n_elements", "scale"])
def _convert_fp8_ascend_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    scale,
    IS_QUANT: tl.constexpr,
    SCALE_ONE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    n_i64 = n_elements.to(tl.int64)
    num_tiles = (n_i64 + BLOCK_SIZE - 1) // BLOCK_SIZE
    scale_f32 = scale.to(tl.float32)
    for tile in range(pid, num_tiles, num_programs):
        offsets = tile.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offsets < n_i64
        if IS_QUANT:
            values = tl.load(in_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            # Plain `/` lowers through arith.divf and is IEEE RNE on Ascend;
            # tl.div_rn aborts Triton-Ascend (flagtree 0.7.0) on a cold cache.
            scaled = values if SCALE_ONE else values / scale_f32
            code = _encode_e4m3fn_bits(scaled).to(tl.uint8)
            tl.store(out_ptr + offsets, code, mask=mask)
        else:
            bits = tl.load(in_ptr + offsets, mask=mask, other=0)
            values = _decode_e4m3fn(bits)
            if not SCALE_ONE:
                values = values * scale_f32
            tl.store(
                out_ptr + offsets,
                values.to(out_ptr.dtype.element_ty),
                mask=mask,
            )


def convert_fp8(
    output: torch.Tensor,
    input: torch.Tensor,
    scale: float = 1.0,
    kv_dtype: str = "fp8",
) -> None:
    """Ascend implementation of ``convert_fp8``."""
    logger.debug("GEMS_ASCEND CONVERT_FP8")
    prepared = _prepare_convert_fp8(output, input, scale, kv_dtype)
    if prepared is None:
        return
    quantize, in_arg, out_arg, n, scale_f32, device = prepared
    num_tiles = triton.cdiv(n, _BLOCK_SIZE)
    vector_cores = _get_vector_core_num(device)
    if vector_cores > 0:
        programs = min(num_tiles, vector_cores, _MAX_PROGRAMS)
    else:
        programs = 1
        index = _device_index(device)
        if index not in _FALLBACK_WARNED:
            logger.warning(
                "convert_fp8: unable to query Ascend vector core count for "
                "device %s; falling back to %d program",
                index,
                programs,
            )
            _FALLBACK_WARNED.add(index)

    launch_options = {
        "num_warps": 4,
        "num_stages": 2,
        **_AUTO_BLOCKIFY_OPTION,
    }
    with runtime.torch_device_fn.device(device):
        guard = (
            _without_all_blocks_parallel()
            if "TRITON_ALL_BLOCKS_PARALLEL" in os.environ
            else nullcontext()
        )
        with guard:
            _convert_fp8_ascend_kernel[(programs,)](
                in_arg,
                out_arg,
                n,
                scale_f32,
                IS_QUANT=quantize,
                SCALE_ONE=scale_f32 == 1.0,
                BLOCK_SIZE=_BLOCK_SIZE,
                **launch_options,
            )


__all__ = ["convert_fp8"]
