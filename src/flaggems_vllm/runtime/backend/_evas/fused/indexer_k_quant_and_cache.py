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

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry
from flag_gems.runtime.backend._evas.utils.fp8 import float32_to_fp8e4m3_rne

from flaggems_vllm.runtime import torch_device_fn

from .concat_and_cache_mla import _checked_cache_slots


def _get_fp8_dtype() -> torch.dtype:
    try:
        from vllm.platforms import current_platform

        return current_platform.fp8_dtype()
    except ImportError:
        pass
    if getattr(torch.version, "hip", None) is not None and hasattr(
        torch, "float8_e4m3fnuz"
    ):
        return torch.float8_e4m3fnuz
    if hasattr(torch, "float8_e4m3fn"):
        return torch.float8_e4m3fn
    raise RuntimeError("float8_e4m3fn is required for indexer_k_quant_and_cache")


def _is_fp8_fnuz(dtype: torch.dtype) -> bool:
    return hasattr(torch, "float8_e4m3fnuz") and dtype == torch.float8_e4m3fnuz


@libentry()
@triton.jit
def _indexer_k_quant_and_cache_kernel(
    k_ptr,
    kv_cache_u8_ptr,
    slot_mapping_ptr,
    k_row_stride,
    kv_cache_row_bytes,
    value_bytes,
    block_size,
    num_quant_blocks,
    HEAD_DIM: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    IS_FNUZ: tl.constexpr,
    USE_UE8M0: tl.constexpr,
):
    tid = tl.program_id(0)
    qbid = tl.program_id(1)
    slot_id = tl.load(slot_mapping_ptr + tid)
    if slot_id < 0:
        return

    block_id = slot_id // block_size
    block_offset = slot_id % block_size

    head_offsets = tl.arange(0, QUANT_BLOCK_SIZE)
    col_start = qbid * QUANT_BLOCK_SIZE
    val = tl.load(k_ptr + tid * k_row_stride + col_start + head_offsets)
    val_f32 = val.to(tl.float32)

    amax = tl.max(tl.abs(val_f32), axis=0, keep_dims=True)
    if IS_FNUZ:
        scale = tl.maximum(0.0001, amax) / 224.0
    else:
        scale = tl.maximum(0.0001, amax) / 448.0
    if USE_UE8M0:
        scale_bits = scale.to(tl.int32, bitcast=True)
        scale_exponent = (scale_bits >> 23 & 255) + (scale_bits & 8388607 != 0).to(
            tl.int32
        )
        scale = (scale_exponent << 23).to(tl.float32, bitcast=True)

    scaled = val_f32 / scale
    if IS_FNUZ:
        fp8_u8 = scaled.to(tl.float8e4b8).to(tl.uint8, bitcast=True)
    else:
        fp8_u8 = float32_to_fp8e4m3_rne(scaled).to(tl.uint8, bitcast=True)

    dst_val_base = (
        kv_cache_u8_ptr
        + block_id * kv_cache_row_bytes
        + block_offset * HEAD_DIM
        + col_start
    )
    tl.store(dst_val_base + head_offsets, fp8_u8)

    scale_u32 = scale.to(tl.uint32, bitcast=True)
    byte_idx = tl.arange(0, 4)
    scale_bytes = ((scale_u32 >> (byte_idx * 8)) & 0xFF).to(tl.uint8)
    dst_scale_base = (
        kv_cache_u8_ptr
        + block_id * kv_cache_row_bytes
        + value_bytes
        + (block_offset * num_quant_blocks + qbid) * 4
    )
    tl.store(dst_scale_base + byte_idx, scale_bytes)


def indexer_k_quant_and_cache(
    k: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    quant_block_size,
    scale_fmt,
):
    num_blocks = kv_cache.shape[0]
    block_size = kv_cache.shape[1]
    head_dim = k.shape[-1]
    if head_dim % quant_block_size != 0:
        raise ValueError("head_dim must be divisible by quant_block_size")
    num_quant_blocks = head_dim // quant_block_size

    slot_mapping = _checked_cache_slots(slot_mapping, num_blocks * block_size)
    num_tokens = slot_mapping.shape[0]
    if num_tokens == 0:
        return

    if k.stride(-1) != 1:
        k = k.contiguous()
    k_2d = k.reshape(num_tokens, head_dim)
    kv_cache_u8 = kv_cache.view(torch.uint8).reshape(num_blocks, -1)
    fp8_dtype = _get_fp8_dtype()
    value_bytes = block_size * head_dim

    with torch_device_fn.device(k.device):
        _indexer_k_quant_and_cache_kernel[(num_tokens, num_quant_blocks)](
            k_2d,
            kv_cache_u8,
            slot_mapping,
            k_2d.stride(0),
            kv_cache_u8.stride(0),
            value_bytes,
            block_size,
            num_quant_blocks,
            HEAD_DIM=head_dim,
            QUANT_BLOCK_SIZE=quant_block_size,
            IS_FNUZ=_is_fp8_fnuz(fp8_dtype),
            USE_UE8M0=scale_fmt == "ue8m0",
            num_warps=1,
            num_stages=1,
        )
