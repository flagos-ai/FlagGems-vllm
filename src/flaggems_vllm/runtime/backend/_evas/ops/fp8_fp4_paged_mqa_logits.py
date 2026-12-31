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

# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EVAS dual-die FP8 paged MQA Indexer logits for flaggems-vllm.

Self-contained EVAS Triton implementation (no cross-package coupling to
``flag_gems.runtime.backend._evas``).  The logical KV sequence and output
columns are sharded across the two dies while query, weights, and paged
metadata are replicated.
"""

from __future__ import annotations

import logging
import sys
from importlib import import_module as _import_module
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils.libentry import LibEntry

logger = logging.getLogger(__name__)

# Capture the pristine generic host before _install() swaps it so the identity
# guard only overrides an untouched generic binding (explicit monkeypatches win).
try:
    _canonical = _import_module("flaggems_vllm.ops.fp8_fp4_paged_mqa_logits")
    _GENERIC_HOST = getattr(_canonical, "fp8_fp4_paged_mqa_logits", None)
except Exception:
    _canonical = None
    _GENERIC_HOST = None


def _libentry():
    return LibEntry


def _is_double_die_enabled() -> bool:
    try:
        import torch_lpu

        return bool(torch_lpu.lpu.is_double_die_enabled())
    except Exception:
        return False


def _cdiv(x: int, y: int) -> int:
    return (x + y - 1) // y


@triton.jit
def _fp8_paged_mqa_logits_body(
    q_ptr,
    kv_ptr,
    weights_ptr,
    logits_ptr,
    block_tables_ptr,
    context_lens_ptr,
    stride_context_b,
    stride_context_n,
    q_is_raw_u8: tl.constexpr,
    context_is_per_query: tl.constexpr,
    stride_qb,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_kvblk: tl.constexpr,
    stride_kvone: tl.constexpr,
    stride_kvbyte: tl.constexpr,
    stride_wrow: tl.constexpr,
    stride_wh: tl.constexpr,
    stride_lrow: tl.constexpr,
    stride_lcol: tl.constexpr,
    stride_btb,
    stride_bts,
    next_n: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    block_size: tl.constexpr,
    num_blocks,
    pid_row,
    pid_kv_tile,
    kv_global_start,
    kv_local_extent,
    BLOCK_KV: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_D_TILES: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    batch_idx = pid_row // next_n
    next_n_idx = pid_row % next_n

    if context_is_per_query:
        context_len = tl.load(
            context_lens_ptr
            + batch_idx * stride_context_b
            + next_n_idx * stride_context_n
        )
        query_seq_pos = context_len - 1
    else:
        context_len = tl.load(context_lens_ptr + batch_idx * stride_context_b)
        query_seq_pos = context_len - next_n + next_n_idx

    kv_local_start = pid_kv_tile * BLOCK_KV
    offs_kv = tl.arange(0, BLOCK_KV)
    kv_local_pos = kv_local_start + offs_kv
    kv_global_pos = kv_global_start + kv_local_pos

    local_mask = kv_local_pos < kv_local_extent
    kv_limit = tl.minimum(
        kv_local_extent,
        tl.minimum(context_len, query_seq_pos + 1) - kv_global_start,
    )
    kv_limit = tl.maximum(kv_limit, 0)
    valid_mask = kv_local_pos < kv_limit

    SINGLE_BLOCK_TILE: tl.constexpr = (
        (block_size >= BLOCK_KV)
        and (block_size % BLOCK_KV == 0)
        and (stride_kvbyte == 1)
    )

    if SINGLE_BLOCK_TILE:
        tile_global_start = kv_global_start + kv_local_start
        phys_blk_idx = tile_global_start // block_size
        intra_start = tile_global_start - phys_blk_idx * block_size
        tile_valid = kv_local_start < kv_limit
        safe_blk_idx = tl.where(tile_valid, phys_blk_idx, 0)
        phys_block_id = tl.load(
            block_tables_ptr + batch_idx * stride_btb + safe_blk_idx * stride_bts
        )
        block_ok = tile_valid & (phys_block_id >= 0) & (phys_block_id < num_blocks)
        safe_block_id = tl.where(block_ok, phys_block_id, 0)
        tile_rows = tl.where(
            block_ok, tl.minimum(BLOCK_KV, kv_limit - kv_local_start), 0
        )
        row_mask = offs_kv < tile_rows
        # Each page stores all K rows followed by one FP32 scale per slot.
        page_base = safe_block_id * stride_kvblk
        slots = intra_start + offs_kv
        scale_offsets = page_base + block_size * dim + slots * 4
        key_offsets = page_base + slots * dim
        byte_lanes = tl.arange(0, 4)
        scale_u8 = tl.load(
            kv_ptr + (scale_offsets[:, None] + byte_lanes[None, :]),
            mask=row_mask[:, None],
            other=0,
        ).to(tl.int32)
        scale_bits = tl.sum(scale_u8 << (byte_lanes[None, :] * 8), axis=1)
        scale_f32 = scale_bits.to(tl.float32, bitcast=True)

        logit_accum = tl.zeros([BLOCK_KV], dtype=tl.float32)
        offs_d = tl.arange(0, BLOCK_D)
        q_base = q_ptr + batch_idx * stride_qb + next_n_idx * stride_qn
        USE_NATIVE_FP8_DOT: tl.constexpr = q_is_raw_u8 or (
            q_ptr.dtype.element_ty == tl.float8e4nv
        )

        if NUM_D_TILES == 1:
            d_mask = offs_d < dim
            kv_u8 = tl.load(
                kv_ptr + (key_offsets[:, None] + offs_d[None, :]),
                mask=row_mask[:, None] & d_mask[None, :],
                other=0,
            )
            kv_fp8 = kv_u8.to(tl.float8e4nv, bitcast=True)
            if not USE_NATIVE_FP8_DOT:
                kv_f32 = kv_fp8.to(tl.float32)

            for h_tile in tl.static_range(0, heads, BLOCK_H):
                offs_h = h_tile + tl.arange(0, BLOCK_H)
                h_mask = offs_h < heads
                q_ptrs = (
                    q_base + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd
                )
                if q_is_raw_u8:
                    q_loaded = tl.load(
                        q_ptrs,
                        mask=h_mask[:, None] & d_mask[None, :],
                        other=0,
                    ).to(tl.float8e4nv, bitcast=True)
                else:
                    q_loaded = tl.load(
                        q_ptrs,
                        mask=h_mask[:, None] & d_mask[None, :],
                        other=0.0,
                    )
                weights = tl.load(
                    weights_ptr + pid_row * stride_wrow + offs_h * stride_wh,
                    mask=h_mask,
                    other=0.0,
                )
                if USE_NATIVE_FP8_DOT:
                    partial_dot = tl.dot(
                        kv_fp8, tl.trans(q_loaded), out_dtype=tl.float32
                    )
                else:
                    partial_dot = tl.dot(
                        kv_f32,
                        tl.trans(q_loaded.to(tl.float32)),
                        out_dtype=tl.float32,
                    )
                partial_dot = partial_dot * scale_f32[:, None]
                partial_dot = tl.maximum(partial_dot, 0.0)
                logit_accum += tl.sum(partial_dot * weights[None, :], axis=1)
        else:
            d_offs0 = offs_d
            d_mask0 = d_offs0 < dim
            d_offs1 = BLOCK_D + offs_d
            d_mask1 = d_offs1 < dim
            kv_u80 = tl.load(
                kv_ptr + (key_offsets[:, None] + d_offs0[None, :]),
                mask=row_mask[:, None] & d_mask0[None, :],
                other=0,
            )
            kv_u81 = tl.load(
                kv_ptr + (key_offsets[:, None] + d_offs1[None, :]),
                mask=row_mask[:, None] & d_mask1[None, :],
                other=0,
            )
            kv_fp80 = kv_u80.to(tl.float8e4nv, bitcast=True)
            kv_fp81 = kv_u81.to(tl.float8e4nv, bitcast=True)
            if not USE_NATIVE_FP8_DOT:
                kv_f320 = kv_fp80.to(tl.float32)
                kv_f321 = kv_fp81.to(tl.float32)

            for h_tile in tl.static_range(0, heads, BLOCK_H):
                offs_h = h_tile + tl.arange(0, BLOCK_H)
                h_mask = offs_h < heads
                q_ptrs0 = (
                    q_base + offs_h[:, None] * stride_qh + d_offs0[None, :] * stride_qd
                )
                q_ptrs1 = (
                    q_base + offs_h[:, None] * stride_qh + d_offs1[None, :] * stride_qd
                )
                if q_is_raw_u8:
                    q_loaded0 = tl.load(
                        q_ptrs0,
                        mask=h_mask[:, None] & d_mask0[None, :],
                        other=0,
                    ).to(tl.float8e4nv, bitcast=True)
                    q_loaded1 = tl.load(
                        q_ptrs1,
                        mask=h_mask[:, None] & d_mask1[None, :],
                        other=0,
                    ).to(tl.float8e4nv, bitcast=True)
                else:
                    q_loaded0 = tl.load(
                        q_ptrs0,
                        mask=h_mask[:, None] & d_mask0[None, :],
                        other=0.0,
                    )
                    q_loaded1 = tl.load(
                        q_ptrs1,
                        mask=h_mask[:, None] & d_mask1[None, :],
                        other=0.0,
                    )
                weights = tl.load(
                    weights_ptr + pid_row * stride_wrow + offs_h * stride_wh,
                    mask=h_mask,
                    other=0.0,
                )
                if USE_NATIVE_FP8_DOT:
                    partial_dot = tl.dot(
                        kv_fp80, tl.trans(q_loaded0), out_dtype=tl.float32
                    )
                    partial_dot = tl.dot(
                        kv_fp81,
                        tl.trans(q_loaded1),
                        acc=partial_dot,
                        out_dtype=tl.float32,
                    )
                else:
                    partial_dot = tl.dot(
                        kv_f320,
                        tl.trans(q_loaded0.to(tl.float32)),
                        out_dtype=tl.float32,
                    )
                    partial_dot = tl.dot(
                        kv_f321,
                        tl.trans(q_loaded1.to(tl.float32)),
                        acc=partial_dot,
                        out_dtype=tl.float32,
                    )
                partial_dot = partial_dot * scale_f32[:, None]
                partial_dot = tl.maximum(partial_dot, 0.0)
                logit_accum += tl.sum(partial_dot * weights[None, :], axis=1)

        out_vals = tl.where(row_mask, logit_accum, float("-inf"))
        tl.store(
            logits_ptr + pid_row * stride_lrow + kv_local_pos * stride_lcol,
            out_vals,
            mask=local_mask,
        )
    else:
        phys_block_idx = kv_global_pos // block_size
        intra_block_pos = kv_global_pos - phys_block_idx * block_size

        # The mask depends on device metadata. Keep inactive addresses inside the
        # allocation even when the backend lowers a gather before applying its mask.
        table_offsets = batch_idx * stride_btb + phys_block_idx * stride_bts
        table_offsets = tl.where(valid_mask, table_offsets, 0)
        phys_block_ids = tl.load(
            block_tables_ptr + table_offsets,
            mask=valid_mask,
            other=0,
        )
        block_mask = (phys_block_ids >= 0) & (phys_block_ids < num_blocks)
        kv_mask = valid_mask & block_mask

        page_base = phys_block_ids * stride_kvblk
        kv_base = page_base + intra_block_pos * dim * stride_kvbyte
        scale_base = (
            page_base + (block_size * dim + intra_block_pos * 4) * stride_kvbyte
        )
        byte_lanes = tl.arange(0, 4)
        scale_offsets = scale_base[:, None] + byte_lanes[None, :] * stride_kvbyte
        scale_offsets = tl.where(kv_mask[:, None], scale_offsets, 0)
        scale_u8 = tl.load(kv_ptr + scale_offsets, mask=kv_mask[:, None], other=0).to(
            tl.int32
        )
        scale_bits = tl.sum(scale_u8 << (byte_lanes[None, :] * 8), axis=1)
        scale_f32 = scale_bits.to(tl.float32, bitcast=True)

        logit_accum = tl.zeros([BLOCK_KV], dtype=tl.float32)
        offs_d = tl.arange(0, BLOCK_D)
        q_base = q_ptr + batch_idx * stride_qb + next_n_idx * stride_qn
        USE_NATIVE_FP8_DOT: tl.constexpr = q_is_raw_u8 or (
            q_ptr.dtype.element_ty == tl.float8e4nv
        )

        if NUM_D_TILES == 1:
            d_mask = offs_d < dim
            load_mask = kv_mask[:, None] & d_mask[None, :]
            kv_offsets = kv_base[:, None] + offs_d[None, :] * stride_kvbyte
            kv_byte_ptrs = kv_ptr + tl.where(load_mask, kv_offsets, 0)
            kv_u8 = tl.load(kv_byte_ptrs, mask=load_mask, other=0)
            kv_fp8 = kv_u8.to(tl.float8e4nv, bitcast=True)
            if not USE_NATIVE_FP8_DOT:
                kv_f32 = kv_fp8.to(tl.float32)

            for h_tile in tl.static_range(0, heads, BLOCK_H):
                offs_h = h_tile + tl.arange(0, BLOCK_H)
                h_mask = offs_h < heads
                q_ptrs = (
                    q_base + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd
                )
                if q_is_raw_u8:
                    q_loaded = tl.load(
                        q_ptrs, mask=h_mask[:, None] & d_mask[None, :], other=0
                    ).to(tl.float8e4nv, bitcast=True)
                else:
                    q_loaded = tl.load(
                        q_ptrs, mask=h_mask[:, None] & d_mask[None, :], other=0.0
                    )
                weights = tl.load(
                    weights_ptr + pid_row * stride_wrow + offs_h * stride_wh,
                    mask=h_mask,
                    other=0.0,
                )
                if USE_NATIVE_FP8_DOT:
                    partial_dot = tl.dot(
                        kv_fp8, tl.trans(q_loaded), out_dtype=tl.float32
                    )
                else:
                    partial_dot = tl.dot(
                        kv_f32, tl.trans(q_loaded.to(tl.float32)), out_dtype=tl.float32
                    )
                partial_dot = partial_dot * scale_f32[:, None]
                partial_dot = tl.maximum(partial_dot, 0.0)
                logit_accum += tl.sum(partial_dot * weights[None, :], axis=1)
        else:
            d_offs0 = offs_d
            d_mask0 = d_offs0 < dim
            d_offs1 = BLOCK_D + offs_d
            d_mask1 = d_offs1 < dim
            load_mask0 = kv_mask[:, None] & d_mask0[None, :]
            load_mask1 = kv_mask[:, None] & d_mask1[None, :]
            kv_offsets0 = kv_base[:, None] + d_offs0[None, :] * stride_kvbyte
            kv_byte_ptrs0 = kv_ptr + tl.where(load_mask0, kv_offsets0, 0)
            kv_u80 = tl.load(kv_byte_ptrs0, mask=load_mask0, other=0)
            kv_offsets1 = kv_base[:, None] + d_offs1[None, :] * stride_kvbyte
            kv_byte_ptrs1 = kv_ptr + tl.where(load_mask1, kv_offsets1, 0)
            kv_u81 = tl.load(kv_byte_ptrs1, mask=load_mask1, other=0)
            kv_fp80 = kv_u80.to(tl.float8e4nv, bitcast=True)
            kv_fp81 = kv_u81.to(tl.float8e4nv, bitcast=True)
            if not USE_NATIVE_FP8_DOT:
                kv_f320 = kv_fp80.to(tl.float32)
                kv_f321 = kv_fp81.to(tl.float32)

            for h_tile in tl.static_range(0, heads, BLOCK_H):
                offs_h = h_tile + tl.arange(0, BLOCK_H)
                h_mask = offs_h < heads
                q_ptrs0 = (
                    q_base + offs_h[:, None] * stride_qh + d_offs0[None, :] * stride_qd
                )
                q_ptrs1 = (
                    q_base + offs_h[:, None] * stride_qh + d_offs1[None, :] * stride_qd
                )
                if q_is_raw_u8:
                    q_loaded0 = tl.load(
                        q_ptrs0, mask=h_mask[:, None] & d_mask0[None, :], other=0
                    ).to(tl.float8e4nv, bitcast=True)
                    q_loaded1 = tl.load(
                        q_ptrs1, mask=h_mask[:, None] & d_mask1[None, :], other=0
                    ).to(tl.float8e4nv, bitcast=True)
                else:
                    q_loaded0 = tl.load(
                        q_ptrs0, mask=h_mask[:, None] & d_mask0[None, :], other=0.0
                    )
                    q_loaded1 = tl.load(
                        q_ptrs1, mask=h_mask[:, None] & d_mask1[None, :], other=0.0
                    )
                weights = tl.load(
                    weights_ptr + pid_row * stride_wrow + offs_h * stride_wh,
                    mask=h_mask,
                    other=0.0,
                )
                if USE_NATIVE_FP8_DOT:
                    partial_dot = tl.dot(
                        kv_fp80, tl.trans(q_loaded0), out_dtype=tl.float32
                    )
                    partial_dot = tl.dot(
                        kv_fp81,
                        tl.trans(q_loaded1),
                        acc=partial_dot,
                        out_dtype=tl.float32,
                    )
                else:
                    partial_dot = tl.dot(
                        kv_f320,
                        tl.trans(q_loaded0.to(tl.float32)),
                        out_dtype=tl.float32,
                    )
                    partial_dot = tl.dot(
                        kv_f321,
                        tl.trans(q_loaded1.to(tl.float32)),
                        acc=partial_dot,
                        out_dtype=tl.float32,
                    )
                partial_dot = partial_dot * scale_f32[:, None]
                partial_dot = tl.maximum(partial_dot, 0.0)
                logit_accum += tl.sum(partial_dot * weights[None, :], axis=1)

        out_vals = tl.where(valid_mask, logit_accum, float("-inf"))
        out_ptrs = logits_ptr + pid_row * stride_lrow + kv_local_pos * stride_lcol
        tl.store(out_ptrs, out_vals, mask=local_mask)


@_libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("fp8_paged_mqa_logits"),
    key=["heads", "dim", "block_size"],
)
@triton.jit
def fp8_paged_mqa_logits_kernel(
    q_ptr,
    kv_ptr,
    weights_ptr,
    logits_ptr,
    block_tables_ptr,
    context_lens_ptr,
    stride_context_b,
    stride_context_n,
    q_is_raw_u8: tl.constexpr,
    context_is_per_query: tl.constexpr,
    stride_qb,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_kvblk: tl.constexpr,
    stride_kvone: tl.constexpr,
    stride_kvbyte: tl.constexpr,
    stride_wrow: tl.constexpr,
    stride_wh: tl.constexpr,
    stride_lrow: tl.constexpr,
    stride_lcol: tl.constexpr,
    stride_btb,
    stride_bts,
    next_n: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    block_size: tl.constexpr,
    kv_extent,
    num_blocks,
    BLOCK_KV: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_D_TILES: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    _fp8_paged_mqa_logits_body(
        q_ptr,
        kv_ptr,
        weights_ptr,
        logits_ptr,
        block_tables_ptr,
        context_lens_ptr,
        stride_context_b,
        stride_context_n,
        q_is_raw_u8,
        context_is_per_query,
        stride_qb,
        stride_qn,
        stride_qh,
        stride_qd,
        stride_kvblk,
        stride_kvone,
        stride_kvbyte,
        stride_wrow,
        stride_wh,
        stride_lrow,
        stride_lcol,
        stride_btb,
        stride_bts,
        next_n,
        heads,
        dim,
        block_size,
        num_blocks,
        tl.program_id(0),
        tl.program_id(1),
        0,
        kv_extent,
        BLOCK_KV,
        BLOCK_D,
        NUM_D_TILES,
        BLOCK_H,
    )


@_libentry()
@triton.jit
def fill_neg_inf_kernel(
    out_ptr,
    stride_row,
    num_cols,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    tl.store(
        out_ptr + row * stride_row + col,
        float("-inf"),
        mask=col < num_cols,
    )


def _evas_fp8_paged_mqa_logits(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    assert q.device.type == "lpu" and kv_cache.device.type == "lpu"
    assert weights.device.type == "lpu"
    assert context_lens.device.type == "lpu" and block_tables.device.type == "lpu"

    batch_size, next_n, heads, dim = q.size()
    num_blocks, block_size, one, dim_plus_4 = kv_cache.size()

    assert one == 1
    assert dim_plus_4 == dim + 4
    assert weights.shape == (batch_size * next_n, heads)
    assert kv_cache.dtype == torch.uint8
    assert context_lens.dtype == torch.int32
    assert block_tables.dtype == torch.int32
    assert context_lens.ndim in (1, 2)
    assert context_lens.shape[0] == batch_size
    if context_lens.ndim == 2:
        assert context_lens.shape[1] in (1, next_n)

    q_contig = q.contiguous()
    kv_contig = kv_cache.contiguous()
    weights_contig = weights.contiguous()
    context_lens_contig = context_lens.contiguous()
    block_tables_contig = block_tables.contiguous()

    total_rows = batch_size * next_n
    if _is_double_die_enabled() and max_model_len >= 2:
        logits = torch.ops.lpu.empty_with_format(
            [total_rows, max_model_len],
            dtype=torch.float32,
            device=q.device,
            split_dim=1,
        )
    else:
        logits = torch.empty(
            (total_rows, max_model_len),
            dtype=torch.float32,
            device=q.device,
        )

    if total_rows == 0 or max_model_len == 0:
        return logits

    fill_block = 1024
    fill_grid = (total_rows, _cdiv(max_model_len, fill_block))
    q_is_raw_u8 = q.dtype == torch.uint8
    context_is_per_query = context_lens.ndim == 2 and context_lens.shape[1] == next_n
    table_capacity = block_tables_contig.shape[1] * block_size
    empty_kv = num_blocks == 0 or block_tables_contig.numel() == 0

    def grid(meta):
        num_kv_tiles = _cdiv(min(max_model_len, table_capacity), meta["BLOCK_KV"])
        return (total_rows, num_kv_tiles)

    with torch_device_fn.device(q.device):
        if empty_kv or table_capacity < max_model_len:
            fill_neg_inf_kernel[fill_grid](
                logits,
                logits.stride(0),
                max_model_len,
                BLOCK=fill_block,
                num_warps=1,
                num_stages=1,
            )
        if empty_kv:
            return logits
        fp8_paged_mqa_logits_kernel[grid](
            q_contig,
            kv_contig,
            weights_contig,
            logits,
            block_tables_contig,
            context_lens_contig,
            context_lens_contig.stride(0),
            context_lens_contig.stride(1) if context_lens_contig.ndim > 1 else 0,
            q_is_raw_u8,
            context_is_per_query,
            q_contig.stride(0),
            q_contig.stride(1),
            q_contig.stride(2),
            q_contig.stride(3),
            kv_contig.stride(0),
            kv_contig.stride(2),
            kv_contig.stride(3),
            weights_contig.stride(0),
            weights_contig.stride(1),
            logits.stride(0),
            logits.stride(1),
            block_tables_contig.stride(0),
            block_tables_contig.stride(1),
            next_n,
            heads,
            dim,
            block_size,
            max_model_len,
            num_blocks,
        )
    return logits


def fp8_fp4_paged_mqa_logits(
    q: Tuple[torch.Tensor, Optional[torch.Tensor]],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: Optional[torch.Tensor],
    max_model_len: int,
    clean_logits: bool = True,
) -> torch.Tensor:
    """EVAS dual-die FP8 paged MQA logits matching the flaggems_vllm signature."""
    logger.debug("GEMS_EVAS FP8_FP4_PAGED_MQA_LOGITS")
    del schedule_metadata, clean_logits
    q_values, q_scale = q
    if q_scale is not None:
        raise NotImplementedError(
            "EVAS fp8_fp4_paged_mqa_logits does not support MXFP4 queries"
        )
    if q_values.dim() == 3:
        q_values = q_values.unsqueeze(1)
    if kv_cache.dim() == 3:
        kv_cache = kv_cache.unsqueeze(2)
    return _evas_fp8_paged_mqa_logits(
        q_values,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        max_model_len,
    )


def _install():
    """Wire the EVAS host dispatch into the canonical module and ops package.

    Follows the ``_enflame`` / ``fused_recurrent`` precedent: callers importing
    ``from flaggems_vllm.ops import fp8_fp4_paged_mqa_logits`` or
    ``flaggems_vllm.ops.fp8_fp4_paged_mqa_logits.fp8_fp4_paged_mqa_logits``
    receive the EVAS implementation, while the identity guard against
    ``_GENERIC_HOST`` preserves any explicit user or test monkeypatch.
    """
    if _canonical is not None and (
        getattr(_canonical, "fp8_fp4_paged_mqa_logits", None) is _GENERIC_HOST
    ):
        _canonical.fp8_fp4_paged_mqa_logits = fp8_fp4_paged_mqa_logits
    ops_pkg = sys.modules.get("flaggems_vllm.ops")
    if ops_pkg is not None and (
        getattr(ops_pkg, "fp8_fp4_paged_mqa_logits", None) is _GENERIC_HOST
    ):
        ops_pkg.fp8_fp4_paged_mqa_logits = fp8_fp4_paged_mqa_logits


try:
    _install()
except Exception:
    pass


__all__ = ["fp8_fp4_paged_mqa_logits"]
