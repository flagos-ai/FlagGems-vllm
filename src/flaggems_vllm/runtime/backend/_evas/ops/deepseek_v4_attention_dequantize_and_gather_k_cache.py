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

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


def _default_scale_slots(nope_dim: int) -> int:
    return triton.cdiv(nope_dim, 64) + (1 if nope_dim % 64 == 0 else 0)


def _as_cache_2d(k_cache: torch.Tensor) -> torch.Tensor:
    if k_cache.ndim == 2:
        return k_cache
    if k_cache.ndim == 3:
        if k_cache.is_contiguous() or (
            k_cache.stride(2) == 1 and k_cache.stride(1) == k_cache.shape[2]
        ):
            return k_cache.view(k_cache.shape[0], -1)
        return k_cache.contiguous().view(k_cache.shape[0], -1)
    raise ValueError(f"k_cache must be 2D or 3D, got shape={tuple(k_cache.shape)}")


@triton.jit
def _dequantize_and_gather_k_cache_kernel(
    out_ptr,
    out_stride0,
    out_stride1,
    k_cache_ptr,
    seq_lens_ptr,
    block_table_ptr,
    offset,
    gather_lens_ptr,
    max_physical_block,
    max_blocks_per_seq: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    scale_slots: tl.constexpr,
    quant_block: tl.constexpr,
    cache_block_size: tl.constexpr,
    token_data_size: tl.constexpr,
    cache_block_stride: tl.constexpr,
    output_dim: tl.constexpr,
    num_workers: tl.constexpr,
    HAVE_GATHER_LENS: tl.constexpr,
):
    pid = tl.program_id(0)
    req_idx = pid // num_workers
    worker_idx = pid - req_idx * num_workers

    seq_len = tl.load(seq_lens_ptr + req_idx)
    if HAVE_GATHER_LENS:
        gather_len = tl.load(gather_lens_ptr + req_idx)
    else:
        gather_len = seq_len
    start_pos = seq_len - gather_len

    for local_i in range(worker_idx, gather_len, num_workers):
        pos = start_pos + local_i
        block_in_seq = pos // cache_block_size
        pos_in_block = pos - block_in_seq * cache_block_size
        physical_block = tl.load(
            block_table_ptr + req_idx * max_blocks_per_seq + block_in_seq
        )
        physical_block_mask = (physical_block >= 0) & (
            physical_block < max_physical_block
        )
        cache_block = k_cache_ptr + physical_block.to(tl.int64) * cache_block_stride
        token_data = cache_block + pos_in_block * token_data_size
        scale_base = (
            cache_block
            + cache_block_size * token_data_size
            + pos_in_block * scale_slots
        )
        out_row = out_ptr + req_idx * out_stride0 + (offset + local_i) * out_stride1

        for qblock in tl.static_range(0, scale_slots):
            qoffs = qblock * quant_block + tl.arange(0, quant_block)
            qmask = (qoffs < nope_dim) & physical_block_mask
            u = (
                tl.load(token_data + qoffs, mask=qmask, other=0)
                .to(tl.uint8)
                .to(tl.int32)
            )
            # Bit-exact IEEE-754 FP8 E4M3FN -> FP32 bit unpack (avoids slow scalar cast_m).
            sign = (u & 0x80) << 24
            abs_u = u & 0x7F
            norm_f32 = (sign | ((abs_u << 20) + (120 << 23))).to(
                tl.float32, bitcast=True
            )
            sub_mag = abs_u.to(tl.float32) * (1.0 / 512.0)
            sub_f32 = (sub_mag.to(tl.int32, bitcast=True) | sign).to(
                tl.float32, bitcast=True
            )
            x_fp8 = tl.where(abs_u >= 8, norm_f32, sub_f32)
            encoded = tl.load(scale_base + qblock, mask=physical_block_mask)
            encoded_i32 = encoded.to(tl.uint8).to(tl.int32)
            scale = (encoded_i32 << 23).to(tl.float32, bitcast=True)
            x = x_fp8 * scale
            tl.store(out_row + qoffs, x.to(tl.bfloat16), mask=qmask)

        for rblock in tl.static_range(0, rope_dim, 16):
            roffs = rblock + tl.arange(0, 16)
            rmask = (roffs < rope_dim) & physical_block_mask
            rope_bytes = token_data + nope_dim + 2 * roffs
            lo = (
                tl.load(rope_bytes, mask=rmask, other=0)
                .to(tl.int8, bitcast=True)
                .to(tl.int16)
                & 0xFF
            )
            hi = (
                tl.load(rope_bytes + 1, mask=rmask, other=0)
                .to(tl.int8, bitcast=True)
                .to(tl.int16)
                & 0xFF
            )
            vals = (lo | (hi << 8)).to(tl.uint16).to(tl.bfloat16, bitcast=True)
            tl.store(out_row + nope_dim + roffs, vals, mask=rmask)


def dequantize_and_gather_k_cache(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: Optional[torch.Tensor],
    block_table: torch.Tensor,
    block_size: int,
    offset: int = 0,
    rope_dim: int = 64,
    nope_dim: Optional[int] = None,
    scale_slots: Optional[int] = None,
) -> None:
    logger.debug("GEMS_EVAS DEQUANTIZE_AND_GATHER_K_CACHE")
    assert out.ndim == 3 and out.dtype == torch.bfloat16
    if out.device.type != "lpu":
        raise RuntimeError("dequantize_and_gather_k_cache requires LPU tensors")

    assert seq_lens.ndim == 1 and block_table.ndim == 2
    assert seq_lens.shape[0] == block_table.shape[0] == out.shape[0]
    if gather_lens is not None:
        assert gather_lens.ndim == 1 and gather_lens.shape == seq_lens.shape
    output_dim = out.shape[-1]
    if nope_dim is None:
        nope_dim = output_dim - rope_dim
    if scale_slots is None:
        scale_slots = _default_scale_slots(nope_dim)
    assert nope_dim + rope_dim <= output_dim

    k_cache_2d = _as_cache_2d(k_cache)
    max_physical_block = k_cache_2d.shape[0]
    token_data_size = nope_dim + rope_dim * 2
    num_reqs = seq_lens.shape[0]
    if num_reqs == 0:
        return
    num_workers = 128

    seq_lens_work = seq_lens.contiguous()
    block_table_work = block_table.contiguous()
    gather_lens_work = gather_lens.contiguous() if gather_lens is not None else None

    with torch_device_fn.device(out.device):
        _dequantize_and_gather_k_cache_kernel[(num_reqs * num_workers,)](
            out,
            out.stride(0),
            out.stride(1),
            k_cache_2d,
            seq_lens_work,
            block_table_work,
            offset,
            gather_lens_work,
            max_physical_block,
            block_table_work.shape[-1],
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            scale_slots=scale_slots,
            quant_block=64,
            cache_block_size=block_size,
            token_data_size=token_data_size,
            cache_block_stride=k_cache_2d.stride(0),
            output_dim=output_dim,
            num_workers=num_workers,
            HAVE_GATHER_LENS=gather_lens_work is not None,
        )


__all__ = ["dequantize_and_gather_k_cache"]
