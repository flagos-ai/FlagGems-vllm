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

# Adapted from vLLM v0.20.2:
# csrc/cache_kernels.cu::cp_gather_indexer_k_quant_cache_kernel

import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import copy_to_die
from flag_gems.runtime.backend._evas.utils.entry import libentry

logger = logging.getLogger(__name__)


def _token_block(num_tokens: int) -> int:
    if num_tokens < 32:
        return 1
    elif num_tokens < 64:
        return 2
    elif num_tokens < 128:
        return 4
    elif num_tokens < 256:
        return 8
    elif num_tokens < 512:
        return 16
    return 32


@libentry()
@triton.jit
def _cp_gather_indexer_quant_cache_kernel(
    kv_cache_ptr,
    kv_cache_scale_ptr,
    k_fp8_ptr,
    k_scale_ptr,
    block_table_ptr,
    cu_seqlen_ptr,
    block_size: tl.constexpr,
    block_table_stride: tl.constexpr,
    kv_cache_stride: tl.constexpr,
    kv_cache_scale_stride: tl.constexpr,
    k_fp8_stride: tl.constexpr,
    num_quant_blocks: tl.constexpr,
    num_blocks: tl.constexpr,
    num_tokens: tl.constexpr,
    batch_size: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    BATCH_SCAN_SIZE: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    tid = tl.program_id(0) * TOKEN_BLOCK + tl.arange(0, TOKEN_BLOCK)
    lane_mask = tid < num_tokens
    # Inactive lanes must not widen the byte-address envelope. Layout bounds
    # remain explicit; no i64 address is truncated to fit the SDK's indices.
    tid = tl.minimum(tl.maximum(tid, 0), num_tokens - 1)
    quant_block_id = tl.minimum(tl.program_id(1), num_quant_blocks - 1)

    if batch_size <= 16:
        batch_offsets = tl.arange(0, BATCH_SCAN_SIZE)
        batch_mask = batch_offsets < batch_size
        seq_starts = tl.load(cu_seqlen_ptr + batch_offsets, mask=batch_mask, other=0)
        seq_ends = tl.load(cu_seqlen_ptr + batch_offsets + 1, mask=batch_mask, other=0)
        in_batch = (
            (tid[:, None] >= seq_starts[None, :])
            & (tid[:, None] < seq_ends[None, :])
            & batch_mask[None, :]
        )
        batch_id = tl.max(tl.where(in_batch, batch_offsets[None, :], -1), axis=1)
    else:
        left = tl.full((TOKEN_BLOCK,), 0, dtype=tl.int32)
        right = tl.full((TOKEN_BLOCK,), batch_size + 1, dtype=tl.int32)
        for _ in tl.static_range(0, SEARCH_STEPS):
            mid = (left + right) // 2
            seq_start = tl.load(
                cu_seqlen_ptr + mid,
                mask=mid <= batch_size,
                other=2147483647,
            )
            seq_start_before_token = seq_start <= tid
            left = tl.where(seq_start_before_token, mid + 1, left)
            right = tl.where(seq_start_before_token, right, mid)
        batch_id = left - 1
    valid_batch = (batch_id >= 0) & (batch_id < batch_size)
    safe_batch_id = tl.minimum(tl.maximum(batch_id, 0), batch_size - 1)
    batch_start = tl.load(cu_seqlen_ptr + safe_batch_id, mask=valid_batch, other=0)
    batch_end = tl.load(cu_seqlen_ptr + safe_batch_id + 1, mask=valid_batch, other=0)
    valid_tokens = valid_batch & lane_mask & (tid >= batch_start) & (tid < batch_end)
    batch_offset = tid - batch_start
    block_table_id = batch_offset // block_size
    block_offset = batch_offset % block_size
    block_table_offset = safe_batch_id * block_table_stride + block_table_id
    block_id = tl.load(block_table_ptr + block_table_offset, mask=valid_tokens, other=0)
    valid_tokens = valid_tokens & (block_id >= 0) & (block_id < num_blocks)
    block_id = tl.minimum(tl.maximum(block_id, 0), tl.maximum(num_blocks - 1, 0))
    block_offset = tl.minimum(tl.maximum(block_offset, 0), block_size - 1)

    offsets = quant_block_id * QUANT_BLOCK_SIZE + tl.arange(0, QUANT_BLOCK_SIZE)
    mask = valid_tokens[:, None]
    src_cache_offset = (
        block_id[:, None].to(tl.int64) * kv_cache_stride
        + block_offset[:, None].to(tl.int64) * HEAD_DIM
    )
    src_scale_offset = (
        block_id * kv_cache_scale_stride
        + block_offset * num_quant_blocks
        + quant_block_id
    )
    dst_offset = tid[:, None].to(tl.int64) * k_fp8_stride

    src_cache_ptr = kv_cache_ptr + src_cache_offset
    scale_val = tl.load(
        kv_cache_scale_ptr + src_scale_offset,
        mask=valid_tokens,
        other=0.0,
    )
    tl.store(
        k_scale_ptr + tid * num_quant_blocks + quant_block_id,
        scale_val,
        mask=valid_tokens,
    )
    val = tl.load(src_cache_ptr + offsets[None, :], mask=mask)
    dst_offset_flat = tl.reshape(
        dst_offset + offsets[None, :].to(tl.int64),
        (TOKEN_BLOCK * QUANT_BLOCK_SIZE,),
    )
    mask_flat = tl.reshape(
        tl.broadcast_to(mask, (TOKEN_BLOCK, QUANT_BLOCK_SIZE)),
        (TOKEN_BLOCK * QUANT_BLOCK_SIZE,),
    )
    tl.store(
        k_fp8_ptr + dst_offset_flat,
        tl.reshape(val, (TOKEN_BLOCK * QUANT_BLOCK_SIZE,)),
        mask=mask_flat,
    )


@libentry()
@triton.jit
def _cp_gather_indexer_quant_cache_page_kernel(
    kv_cache_u8_ptr,
    k_fp8_u8_ptr,
    k_scale_u8_ptr,
    block_table_ptr,
    cu_seqlen_ptr,
    block_table_stride,
    kv_cache_stride,
    k_fp8_stride,
    k_scale_stride,
    num_blocks,
    num_tokens,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    VALUE_BYTES: tl.constexpr,
):
    pid_blk = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_qb = tl.program_id(2)

    seq_start = tl.load(cu_seqlen_ptr + pid_b)
    seq_end = tl.load(cu_seqlen_ptr + pid_b + 1)
    if seq_start < num_tokens:
        seq_end_clamped = tl.minimum(seq_end, num_tokens)
        seq_len = seq_end_clamped - seq_start
        tok_in_seq = pid_blk * BLOCK_SIZE
        if tok_in_seq < seq_len:
            block_id = tl.load(block_table_ptr + pid_b * block_table_stride + pid_blk)
            if block_id >= 0:
                if block_id < num_blocks:
                    valid_count = tl.minimum(BLOCK_SIZE, seq_len - tok_in_seq)
                    rel = tl.arange(0, BLOCK_SIZE)
                    row_mask = rel < valid_count

                    cols = tl.arange(0, QUANT_BLOCK_SIZE)
                    qb_col_off = pid_qb * QUANT_BLOCK_SIZE
                    src_val_base = block_id * kv_cache_stride + qb_col_off
                    dst_tok_start = seq_start + tok_in_seq
                    dst_val_base = dst_tok_start * k_fp8_stride + qb_col_off

                    val = tl.load(
                        kv_cache_u8_ptr
                        + (src_val_base + rel[:, None] * HEAD_DIM + cols[None, :]),
                        mask=row_mask[:, None],
                        other=0,
                    )
                    tl.store(
                        k_fp8_u8_ptr
                        + (dst_val_base + rel[:, None] * k_fp8_stride + cols[None, :]),
                        val,
                        mask=row_mask[:, None],
                    )

                    sb = tl.arange(0, 4)
                    src_scale_base = (
                        block_id * kv_cache_stride + VALUE_BYTES + pid_qb * 4
                    )
                    dst_scale_base = dst_tok_start * k_scale_stride + pid_qb * 4
                    scale_bytes = tl.load(
                        kv_cache_u8_ptr
                        + (
                            src_scale_base + rel[:, None] * k_scale_stride + sb[None, :]
                        ),
                        mask=row_mask[:, None],
                        other=0,
                    )
                    tl.store(
                        k_scale_u8_ptr
                        + (
                            dst_scale_base + rel[:, None] * k_scale_stride + sb[None, :]
                        ),
                        scale_bytes,
                        mask=row_mask[:, None],
                    )


def cp_gather_indexer_k_quant_cache(
    k_cache: torch.Tensor,
    k_fp8: torch.Tensor,
    k_fp8_scale: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlen: torch.Tensor,
):
    logger.debug("GEMS_EVAS CP_GATHER_INDEXER_K_QUANT_CACHE")
    num_tokens = k_fp8.size(0)
    if num_tokens == 0:
        return
    block_size = k_cache.size(1)
    block_table_stride = block_table.stride(0)
    head_dim = k_fp8.shape[-1]
    num_blocks = k_cache.shape[0]
    if k_fp8_scale.ndim == 1:
        if k_fp8_scale.shape[0] != num_tokens:
            raise ValueError("k_fp8_scale must have one scale per token")
        quant_block_size = head_dim
    else:
        quant_block_size = head_dim * 4 // k_fp8_scale.shape[1]
    if head_dim % quant_block_size != 0:
        raise ValueError("head_dim must be divisible by quant_block_size")
    num_quant_blocks = head_dim // quant_block_size

    k_fp8_u8 = k_fp8.view(torch.uint8)
    k_scale_u8 = k_fp8_scale.view(torch.uint8)
    batch_size = block_table.shape[0]
    value_bytes = block_size * head_dim
    k_scale_stride = num_quant_blocks * 4

    max_blocks_per_seq = min(block_table.shape[1], triton.cdiv(num_tokens, block_size))
    use_page_dma = (
        block_size >= 1
        and block_size <= 128
        and (block_size & (block_size - 1)) == 0
        and quant_block_size >= 16
        and (quant_block_size & (quant_block_size - 1)) == 0
        and max_blocks_per_seq > 0
        and batch_size * max_blocks_per_seq * num_quant_blocks <= 4096
        and k_scale_u8.is_contiguous()
    )
    if use_page_dma:
        k_cache_flat = k_cache.view(torch.uint8).reshape(num_blocks, -1)
        if not k_cache_flat.is_contiguous():
            k_cache_flat = (
                copy_to_die(k_cache, die=0).view(torch.uint8).reshape(num_blocks, -1)
                if k_cache.device.type == "lpu"
                else k_cache.contiguous().view(torch.uint8).reshape(num_blocks, -1)
            )
        if k_cache_flat.stride(0) * num_blocks < (1 << 31):
            grid = (max_blocks_per_seq, batch_size, num_quant_blocks)
            _cp_gather_indexer_quant_cache_page_kernel[grid](
                k_cache_flat,
                k_fp8_u8,
                k_scale_u8,
                block_table,
                cu_seqlen,
                block_table_stride,
                k_cache_flat.stride(0),
                k_fp8_u8.stride(0),
                k_scale_stride,
                num_blocks,
                num_tokens,
                BLOCK_SIZE=block_size,
                HEAD_DIM=head_dim,
                QUANT_BLOCK_SIZE=quant_block_size,
                VALUE_BYTES=value_bytes,
                num_warps=1,
                num_stages=1,
            )
            return

    k_fp8 = k_fp8_u8
    k_fp8_scale = k_fp8_scale.view(torch.float32)
    if batch_size <= 16:
        batch_scan_size = triton.next_power_of_2(batch_size)
    else:
        # Unused by the binary-search path; kept as a valid constexpr placeholder.
        batch_scan_size = 1
    search_steps = (batch_size + 1).bit_length()

    # Materialize a complete die-0 copy before slicing strided value/scale views,
    # so EVAS buffer staging never sees non-dense views of a split cache root.
    k_cache_local = (
        copy_to_die(k_cache, die=0)
        if k_cache.device.type == "lpu"
        else k_cache.contiguous()
    )
    k_cache_flat = k_cache_local.view(torch.uint8).view(num_blocks, -1)
    k_cache_value = k_cache_flat[:, :value_bytes]
    k_cache_scale = k_cache_flat[:, value_bytes:].view(torch.float32)
    token_block = _token_block(num_tokens)
    grid = (triton.cdiv(num_tokens, token_block), num_quant_blocks)
    _cp_gather_indexer_quant_cache_kernel[grid](
        k_cache_value,
        k_cache_scale,
        k_fp8,
        k_fp8_scale,
        block_table,
        cu_seqlen,
        block_size,
        block_table_stride,
        k_cache_value.stride(0),
        k_cache_scale.stride(0),
        k_fp8.stride(0),
        num_quant_blocks,
        num_blocks,
        num_tokens,
        batch_size,
        head_dim,
        quant_block_size,
        token_block,
        batch_scan_size,
        search_steps,
        num_warps=1,
        num_stages=1,
    )
