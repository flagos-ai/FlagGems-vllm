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

from __future__ import annotations

import logging
from collections import OrderedDict
from functools import lru_cache
from threading import Lock
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.build_flashinfer_mixed_sparse_indices import (
    _pow2_shift,
    _remap_index_inline,
    _validate_inputs,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_C4_GATHER_TABLE_CAP = 64
_I32_MIN = -(2**31)
_I32_MAX = 2**31 - 1
SPARSE_CACHE_SIZE = 256
sparse_launch_cache: OrderedDict[tuple, object] = OrderedDict()
sparse_launch_lock = Lock()
_COMPILATION_KNOBS = getattr(getattr(triton, "knobs", None), "compilation", None)


def _musa_ptr_key(ptrs: tuple[int, ...]) -> tuple[int, tuple[int, ...] | None]:
    align = 0
    seen: dict[int, int] = {}
    has_alias = False
    for idx, p in enumerate(ptrs):
        if (p & 15) == 0:
            align |= 1 << idx
        if p:
            if p in seen:
                has_alias = True
            else:
                seen[p] = idx
    if not has_alias:
        return align, None
    first: dict[int, int] = {}
    return align, tuple(
        first.setdefault(p, idx) if p else idx for idx, p in enumerate(ptrs)
    )


def _launch_mthreads_sparse(
    kernel,
    kernel_tag: int,
    grid_3d: tuple[int, int, int],
    tensors: tuple[torch.Tensor, ...],
    int_args: tuple[int, ...],
    const_args: tuple,
    dev: torch.device,
    num_warps: int,
    num_stages: int,
) -> None:
    launch_args = (*tensors, *int_args, *const_args)
    if kernel.pre_run_hooks or (
        _COMPILATION_KNOBS is not None and _COMPILATION_KNOBS.instrumentation_mode
    ):
        with torch_device_fn.device(dev):
            kernel[grid_3d](
                *launch_args,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        return

    ptrs = tuple(t.data_ptr() for t in tensors)
    align, alias_sig = _musa_ptr_key(ptrs)
    cache_key = (
        kernel_tag,
        dev.index,
        tuple(t.dtype for t in tensors),
        tuple(_I32_MIN <= v <= _I32_MAX for v in int_args),
        const_args,
        num_warps,
        num_stages,
        align,
        alias_sig,
    )
    with sparse_launch_lock:
        compiled = sparse_launch_cache.get(cache_key)
        if compiled is not None:
            sparse_launch_cache.move_to_end(cache_key)

    if compiled is not None and torch_device_fn.current_device() == dev.index:
        compiled[grid_3d](*launch_args)
        return

    with torch_device_fn.device(dev):
        if compiled is None:
            compiled = kernel[grid_3d](
                *launch_args,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            with sparse_launch_lock:
                sparse_launch_cache.setdefault(cache_key, compiled)
                sparse_launch_cache.move_to_end(cache_key)
                if len(sparse_launch_cache) > SPARSE_CACHE_SIZE:
                    sparse_launch_cache.popitem(last=False)
        else:
            compiled[grid_3d](*launch_args)


@triton.jit(
    do_not_specialize=[
        "NUM_DECODE_TOKENS",
        "num_tokens",
        "SWA_COLS",
        "COMP_COLS",
        "NUM_PREF_GROUPS",
    ]
)
def _mthreads_c4_gather_kernel(
    sparse_indices_ptr,
    sparse_topk_lens_ptr,
    decode_swa_indices_ptr,
    decode_compressed_indices_ptr,
    decode_compressed_topk_lens_ptr,
    decode_is_valid_token_ptr,
    prefill_topk_indices_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_indices_ptr,
    swa_block_table_ptr,
    compressed_block_table_ptr,
    NUM_DECODE_TOKENS,
    num_tokens,
    SWA_COLS,
    COMP_COLS,
    NUM_PREF_GROUPS,
    C4_META: tl.constexpr,
):
    sparse_indices_stride: tl.constexpr = C4_META[0]
    decode_swa_stride: tl.constexpr = C4_META[1]
    decode_compressed_stride: tl.constexpr = C4_META[2]
    prefill_topk_stride: tl.constexpr = C4_META[3]
    swa_block_table_stride: tl.constexpr = C4_META[4]
    swa_block_size: tl.constexpr = C4_META[5]
    swa_block_span: tl.constexpr = C4_META[6]
    compressed_block_table_stride: tl.constexpr = C4_META[7]
    compressed_block_size: tl.constexpr = C4_META[8]
    compressed_block_span: tl.constexpr = C4_META[9]
    WINDOW_SIZE: tl.constexpr = C4_META[10]
    TOP_K: tl.constexpr = C4_META[11]
    PADDED_TOP_K: tl.constexpr = C4_META[12]
    PREFILL_TOPK_STRIDE: tl.constexpr = C4_META[13]
    DECODE_COMPRESSED_TOPK: tl.constexpr = C4_META[14]
    DECODE_COMPRESSED_INDICES_ARE_LOCAL: tl.constexpr = C4_META[15]
    HAS_DECODE_COMPRESSED_LENS: tl.constexpr = C4_META[16]
    MODE: tl.constexpr = C4_META[17]
    SWA_SHIFT: tl.constexpr = C4_META[18]
    COMP_SHIFT: tl.constexpr = C4_META[19]
    RATIO_SHIFT: tl.constexpr = C4_META[20]
    BLOCK_M: tl.constexpr = C4_META[21]
    BLOCK_K: tl.constexpr = C4_META[22]
    DEC_K_TILES: tl.constexpr = C4_META[23]
    PREF_GROUP_SHIFT: tl.constexpr = C4_META[24]
    SEPARATE_SWA_TILE: tl.constexpr = C4_META[25]
    TABLE_CAP: tl.constexpr = C4_META[26]
    USE_GATHER: tl.constexpr = C4_META[27]
    HAS_SWA_REMAP: tl.constexpr = swa_block_span != swa_block_size
    HAS_COMP_REMAP: tl.constexpr = compressed_block_span != compressed_block_size

    pid = tl.program_id(0)

    if MODE != 0:
        if pid < NUM_DECODE_TOKENS:
            token_idx = pid
            token_row = token_idx.to(tl.int64)
            out_row_ptr = sparse_indices_ptr + token_row * sparse_indices_stride
            decode_comp_row_ptr = (
                decode_compressed_indices_ptr + token_row * decode_compressed_stride
            )
            w_offs = tl.arange(0, 128)
            w_mask = w_offs < WINDOW_SIZE
            w_vals = tl.load(
                decode_swa_indices_ptr + token_row * decode_swa_stride + w_offs,
                mask=w_mask,
                other=-1,
            )
            if HAS_SWA_REMAP:
                w_valid = w_vals >= 0
                w_safe = tl.maximum(w_vals, 0)
                w_vals = tl.where(
                    w_valid,
                    (w_safe >> SWA_SHIFT) * swa_block_span
                    + (w_safe & (swa_block_size - 1)),
                    -1,
                )
            tl.store(
                out_row_ptr + w_offs,
                w_vals,
                mask=w_mask,
            )

            d_chunk: tl.constexpr = DEC_K_TILES * BLOCK_K
            compressed_len = tl.zeros((), dtype=tl.int32)
            if DECODE_COMPRESSED_TOPK > 0:
                if DECODE_COMPRESSED_INDICES_ARE_LOCAL:
                    token_valid = tl.load(decode_is_valid_token_ptr + token_idx)
                    req_idx = tl.load(token_to_req_indices_ptr + token_idx)
                    comp_row_ptr = (
                        compressed_block_table_ptr
                        + req_idx.to(tl.int64) * compressed_block_table_stride
                    )
                    comp_tbl = tl.zeros([TABLE_CAP], dtype=tl.int32)
                    if USE_GATHER:
                        tbl_offs = tl.arange(0, TABLE_CAP)
                        comp_tbl = tl.load(
                            comp_row_ptr + tbl_offs,
                            mask=tbl_offs < COMP_COLS,
                            other=-1,
                        )

                    for base_k in range(0, PADDED_TOP_K, d_chunk):
                        kt_offs = (
                            tl.arange(0, DEC_K_TILES)[:, None] * BLOCK_K
                            + tl.arange(0, BLOCK_K)[None, :]
                        )
                        k_offs = base_k + kt_offs
                        k_mask = k_offs < PADDED_TOP_K
                        vals = tl.load(
                            decode_comp_row_ptr + k_offs,
                            mask=k_offs < DECODE_COMPRESSED_TOPK,
                            other=-1,
                        )
                        is_valid = vals >= 0
                        safe_v = tl.maximum(vals, 0)
                        blk_idx = safe_v >> COMP_SHIFT
                        blk_off = safe_v & (compressed_block_size - 1)
                        if USE_GATHER:
                            flat_bi = tl.minimum(
                                tl.reshape(blk_idx, [d_chunk]), TABLE_CAP - 1
                            )
                            flat_bn = tl.gather(comp_tbl, flat_bi, 0)
                            blk_num = tl.reshape(flat_bn, [DEC_K_TILES, BLOCK_K])
                        else:
                            blk_num = tl.load(
                                comp_row_ptr + blk_idx,
                                mask=k_mask & is_valid & (blk_idx < COMP_COLS),
                                other=-1,
                            )
                        mapped = tl.where(
                            is_valid & (blk_idx < COMP_COLS) & (blk_num >= 0),
                            blk_num * compressed_block_span + blk_off,
                            -1,
                        )
                        compressed_len += tl.sum(
                            tl.reshape(
                                (is_valid & token_valid).to(tl.int32), [d_chunk]
                            ),
                            axis=0,
                        )
                        tl.store(
                            out_row_ptr + WINDOW_SIZE + k_offs,
                            mapped,
                            mask=k_mask,
                        )
                else:
                    for base_k in range(0, PADDED_TOP_K, d_chunk):
                        kt_offs = (
                            tl.arange(0, DEC_K_TILES)[:, None] * BLOCK_K
                            + tl.arange(0, BLOCK_K)[None, :]
                        )
                        k_offs = base_k + kt_offs
                        vals = tl.load(
                            decode_comp_row_ptr + k_offs,
                            mask=k_offs < DECODE_COMPRESSED_TOPK,
                            other=-1,
                        )
                        if HAS_COMP_REMAP:
                            g_valid = vals >= 0
                            g_safe = tl.maximum(vals, 0)
                            vals = tl.where(
                                g_valid,
                                (g_safe >> COMP_SHIFT) * compressed_block_span
                                + (g_safe & (compressed_block_size - 1)),
                                -1,
                            )
                        tl.store(
                            out_row_ptr + WINDOW_SIZE + k_offs,
                            vals,
                            mask=k_offs < PADDED_TOP_K,
                        )
                    if HAS_DECODE_COMPRESSED_LENS:
                        compressed_len = tl.load(
                            decode_compressed_topk_lens_ptr + token_idx
                        )
                    else:
                        compressed_len = tl.full(
                            (), DECODE_COMPRESSED_TOPK, dtype=tl.int32
                        )
            else:
                for base_k in range(0, PADDED_TOP_K, d_chunk):
                    kt_offs = (
                        tl.arange(0, DEC_K_TILES)[:, None] * BLOCK_K
                        + tl.arange(0, BLOCK_K)[None, :]
                    )
                    k_offs = base_k + kt_offs
                    tl.store(
                        out_row_ptr + WINDOW_SIZE + k_offs,
                        -1,
                        mask=k_offs < PADDED_TOP_K,
                    )

            tl.store(sparse_topk_lens_ptr + token_idx, WINDOW_SIZE + compressed_len)
            return
        rem = pid - NUM_DECODE_TOKENS
    else:
        rem = pid

    if PREF_GROUP_SHIFT >= 0:
        prefill_group = rem & (NUM_PREF_GROUPS - 1)
        tile_id = rem >> PREF_GROUP_SHIFT
    else:
        prefill_group = rem % NUM_PREF_GROUPS
        tile_id = rem // NUM_PREF_GROUPS

    base_token = (NUM_DECODE_TOKENS if MODE != 0 else 0) + prefill_group * BLOCK_M
    m_offs = tl.arange(0, BLOCK_M)
    tok_vec = base_token + m_offs
    tok_mask = tok_vec < num_tokens
    prefill_vec = tok_vec if MODE == 0 else (tok_vec - NUM_DECODE_TOKENS)

    last_valid_tok = tl.minimum(base_token + BLOCK_M - 1, num_tokens - 1)
    req0 = tl.load(token_to_req_indices_ptr + base_token)
    req_last = tl.load(token_to_req_indices_ptr + last_valid_tok)
    same_req = req0 == req_last

    pos0 = tl.zeros((), dtype=tl.int32)
    req_vec = tl.zeros([BLOCK_M], dtype=tl.int32)
    if same_req:
        q_start0 = tl.load(query_start_loc_ptr + req0)
        q_end0 = tl.load(query_start_loc_ptr + req0 + 1)
        seq_len0 = tl.load(seq_lens_ptr + req0)
        pos0 = seq_len0 - (q_end0 - q_start0) + base_token - q_start0
        pos_vec = pos0 + m_offs
    else:
        req_vec = tl.load(token_to_req_indices_ptr + tok_vec, mask=tok_mask, other=0)
        q_s = tl.load(query_start_loc_ptr + req_vec, mask=tok_mask, other=0)
        q_e = tl.load(query_start_loc_ptr + req_vec + 1, mask=tok_mask, other=0)
        s_l = tl.load(seq_lens_ptr + req_vec, mask=tok_mask, other=0)
        pos_vec = s_l - (q_e - q_s) + tok_vec - q_s

    topk_len_vec = tl.minimum((pos_vec + 1) >> RATIO_SHIFT, TOP_K)
    tok_rows = tok_vec.to(tl.int64)[:, None]
    req0_row = req0.to(tl.int64)
    req_rows = req_vec.to(tl.int64)[:, None]

    if tile_id == 0:
        tl.store(
            sparse_topk_lens_ptr + tok_vec, WINDOW_SIZE + topk_len_vec, mask=tok_mask
        )
        w_offs = tl.arange(0, 128)
        swa_len_vec = tl.minimum(pos_vec + 1, WINDOW_SIZE)
        swa_pos = tl.maximum((pos_vec - swa_len_vec + 1)[:, None] + w_offs[None, :], 0)
        blk_idx = swa_pos >> SWA_SHIFT
        blk_off = swa_pos & (swa_block_size - 1)
        if same_req:
            if WINDOW_SIZE == 128 and swa_block_size == 64 and BLOCK_M <= 64:
                b_base = tl.maximum(pos0 - WINDOW_SIZE + 1, 0) >> SWA_SHIFT
                swa_row = swa_block_table_ptr + req0_row * swa_block_table_stride
                sb0 = tl.load(swa_row + b_base, mask=b_base < SWA_COLS, other=-1)
                sb1 = tl.load(
                    swa_row + b_base + 1, mask=(b_base + 1) < SWA_COLS, other=-1
                )
                sb2 = tl.load(
                    swa_row + b_base + 2, mask=(b_base + 2) < SWA_COLS, other=-1
                )
                sb3 = tl.load(
                    swa_row + b_base + 3, mask=(b_base + 3) < SWA_COLS, other=-1
                )
                rel = blk_idx - b_base
                s_blk = tl.where(
                    rel == 0,
                    sb0,
                    tl.where(rel == 1, sb1, tl.where(rel == 2, sb2, sb3)),
                )
            else:
                s_blk = tl.load(
                    swa_block_table_ptr + req0_row * swa_block_table_stride + blk_idx,
                    mask=tok_mask[:, None]
                    & (w_offs[None, :] < swa_len_vec[:, None])
                    & (blk_idx < SWA_COLS),
                    other=-1,
                )
        else:
            s_blk = tl.load(
                swa_block_table_ptr + req_rows * swa_block_table_stride + blk_idx,
                mask=tok_mask[:, None]
                & (w_offs[None, :] < swa_len_vec[:, None])
                & (blk_idx < SWA_COLS),
                other=-1,
            )
        s_slot = tl.where(
            (w_offs[None, :] < swa_len_vec[:, None]) & (s_blk >= 0),
            s_blk * swa_block_span + blk_off,
            -1,
        )
        tl.store(
            sparse_indices_ptr + tok_rows * sparse_indices_stride + w_offs[None, :],
            s_slot,
            mask=tok_mask[:, None] & (w_offs[None, :] < WINDOW_SIZE),
        )
        if SEPARATE_SWA_TILE:
            return

    pid_k = (tile_id - 1) if SEPARATE_SWA_TILE else tile_id
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    in_out = tok_mask[:, None] & (k_offs[None, :] < PADDED_TOP_K)
    in_load = (
        in_out
        & (k_offs[None, :] < PREFILL_TOPK_STRIDE)
        & (k_offs[None, :] < topk_len_vec[:, None])
    )
    local = tl.load(
        prefill_topk_indices_ptr
        + prefill_vec.to(tl.int64)[:, None] * prefill_topk_stride
        + k_offs[None, :],
        mask=in_load,
        other=-1,
    )
    valid = local >= 0
    safe_l = tl.maximum(local, 0)
    c_bi = safe_l >> COMP_SHIFT
    c_bo = safe_l & (compressed_block_size - 1)

    if USE_GATHER and same_req:
        tbl_offs = tl.arange(0, TABLE_CAP)
        comp_tbl = tl.load(
            compressed_block_table_ptr
            + req0_row * compressed_block_table_stride
            + tbl_offs,
            mask=tbl_offs < COMP_COLS,
            other=-1,
        )
        flat_bi = tl.minimum(tl.reshape(c_bi, [BLOCK_M * BLOCK_K]), TABLE_CAP - 1)
        flat_blk = tl.gather(comp_tbl, flat_bi, 0)
        c_blk = tl.reshape(flat_blk, [BLOCK_M, BLOCK_K])
    elif same_req:
        c_blk = tl.load(
            compressed_block_table_ptr
            + req0_row * compressed_block_table_stride
            + c_bi,
            mask=in_out & valid & (c_bi < COMP_COLS),
            other=-1,
        )
    else:
        c_blk = tl.load(
            compressed_block_table_ptr
            + req_rows * compressed_block_table_stride
            + c_bi,
            mask=in_out & valid & (c_bi < COMP_COLS),
            other=-1,
        )

    c_slot = tl.where(
        (k_offs[None, :] < topk_len_vec[:, None])
        & valid
        & (c_bi < COMP_COLS)
        & (c_blk >= 0),
        c_blk * compressed_block_span + c_bo,
        -1,
    )
    tl.store(
        sparse_indices_ptr
        + tok_rows * sparse_indices_stride
        + WINDOW_SIZE
        + k_offs[None, :],
        c_slot,
        mask=in_out,
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "SWA_COLS",
        "COMP_COLS",
    ]
)
def _mthreads_c4_vl_prefill_kernel(
    sparse_indices_ptr,
    sparse_topk_lens_ptr,
    prefill_topk_indices_ptr,
    left_visible_ptr,
    right_visible_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_indices_ptr,
    swa_block_table_ptr,
    compressed_block_table_ptr,
    num_tokens,
    SWA_COLS,
    COMP_COLS,
    VL_META: tl.constexpr,
):
    sparse_indices_stride: tl.constexpr = VL_META[0]
    prefill_topk_stride: tl.constexpr = VL_META[1]
    swa_block_table_stride: tl.constexpr = VL_META[2]
    swa_block_size: tl.constexpr = VL_META[3]
    swa_block_span: tl.constexpr = VL_META[4]
    compressed_block_table_stride: tl.constexpr = VL_META[5]
    compressed_block_size: tl.constexpr = VL_META[6]
    compressed_block_span: tl.constexpr = VL_META[7]
    WINDOW_SIZE: tl.constexpr = VL_META[8]
    IMAGE_WIDTH: tl.constexpr = VL_META[9]
    TOP_K: tl.constexpr = VL_META[10]
    PADDED_TOP_K: tl.constexpr = VL_META[11]
    PREFILL_TOPK_STRIDE: tl.constexpr = VL_META[12]
    SWA_SHIFT: tl.constexpr = VL_META[13]
    COMP_SHIFT: tl.constexpr = VL_META[14]
    RATIO_SHIFT: tl.constexpr = VL_META[15]
    BLOCK_M: tl.constexpr = VL_META[16]
    BLOCK_K: tl.constexpr = VL_META[17]
    TABLE_CAP: tl.constexpr = VL_META[18]
    USE_GATHER: tl.constexpr = VL_META[19]
    SWA_TOTAL_WIDTH: tl.constexpr = WINDOW_SIZE + IMAGE_WIDTH

    prefill_group = tl.program_id(0)
    base_token = prefill_group * BLOCK_M
    m_offs = tl.arange(0, BLOCK_M)
    tok_vec = base_token + m_offs
    tok_mask = tok_vec < num_tokens

    last_valid_tok = tl.minimum(base_token + BLOCK_M - 1, num_tokens - 1)
    req0 = tl.load(token_to_req_indices_ptr + base_token)
    req_last = tl.load(token_to_req_indices_ptr + last_valid_tok)
    same_req = req0 == req_last

    req_vec = tl.zeros([BLOCK_M], dtype=tl.int32)
    if same_req:
        q_start0 = tl.load(query_start_loc_ptr + req0)
        q_end0 = tl.load(query_start_loc_ptr + req0 + 1)
        seq_len0 = tl.load(seq_lens_ptr + req0)
        pos0 = seq_len0 - (q_end0 - q_start0) + base_token - q_start0
        pos_vec = pos0 + m_offs
    else:
        req_vec = tl.load(token_to_req_indices_ptr + tok_vec, mask=tok_mask, other=0)
        q_s = tl.load(query_start_loc_ptr + req_vec, mask=tok_mask, other=0)
        q_e = tl.load(query_start_loc_ptr + req_vec + 1, mask=tok_mask, other=0)
        s_l = tl.load(seq_lens_ptr + req_vec, mask=tok_mask, other=0)
        pos_vec = s_l - (q_e - q_s) + tok_vec - q_s

    topk_len_vec = tl.minimum((pos_vec + 1) >> RATIO_SHIFT, TOP_K)
    tok_rows = tok_vec.to(tl.int64)[:, None]
    req0_row = req0.to(tl.int64)
    req_rows = req_vec.to(tl.int64)[:, None]
    tl.store(
        sparse_topk_lens_ptr + tok_vec, SWA_TOTAL_WIDTH + topk_len_vec, mask=tok_mask
    )

    left_vec = tl.load(left_visible_ptr + tok_vec, mask=tok_mask, other=0)
    right_vec = tl.load(right_visible_ptr + tok_vec, mask=tok_mask, other=0)
    left_add = tl.maximum(left_vec - (WINDOW_SIZE - 1), 0)
    swa_start_vec = tl.maximum(pos_vec - (WINDOW_SIZE - 1) - left_add, 0)
    swa_len_vec = tl.minimum(pos_vec + right_vec - swa_start_vec + 1, SWA_TOTAL_WIDTH)

    for w_base in range(0, SWA_TOTAL_WIDTH, 128):
        w_offs = w_base + tl.arange(0, 128)
        in_w_out = tok_mask[:, None] & (w_offs[None, :] < SWA_TOTAL_WIDTH)
        swa_pos = swa_start_vec[:, None] + w_offs[None, :]
        blk_idx = swa_pos >> SWA_SHIFT
        blk_off = swa_pos & (swa_block_size - 1)
        in_w_load = (
            in_w_out & (w_offs[None, :] < swa_len_vec[:, None]) & (blk_idx < SWA_COLS)
        )
        if same_req:
            s_blk = tl.load(
                swa_block_table_ptr + req0_row * swa_block_table_stride + blk_idx,
                mask=in_w_load,
                other=-1,
            )
        else:
            s_blk = tl.load(
                swa_block_table_ptr + req_rows * swa_block_table_stride + blk_idx,
                mask=in_w_load,
                other=-1,
            )
        s_slot = tl.where(
            (w_offs[None, :] < swa_len_vec[:, None])
            & (blk_idx < SWA_COLS)
            & (s_blk >= 0),
            s_blk * swa_block_span + blk_off,
            -1,
        )
        tl.store(
            sparse_indices_ptr + tok_rows * sparse_indices_stride + w_offs[None, :],
            s_slot,
            mask=in_w_out,
        )

    comp_tbl = tl.zeros([TABLE_CAP], dtype=tl.int32)
    if USE_GATHER and same_req:
        tbl_offs = tl.arange(0, TABLE_CAP)
        comp_tbl = tl.load(
            compressed_block_table_ptr
            + req0_row * compressed_block_table_stride
            + tbl_offs,
            mask=tbl_offs < COMP_COLS,
            other=-1,
        )

    for base_k in range(0, PADDED_TOP_K, BLOCK_K):
        k_offs = base_k + tl.arange(0, BLOCK_K)
        in_out = tok_mask[:, None] & (k_offs[None, :] < PADDED_TOP_K)
        in_load = (
            in_out
            & (k_offs[None, :] < PREFILL_TOPK_STRIDE)
            & (k_offs[None, :] < topk_len_vec[:, None])
        )
        local = tl.load(
            prefill_topk_indices_ptr + tok_rows * prefill_topk_stride + k_offs[None, :],
            mask=in_load,
            other=-1,
        )
        valid = local >= 0
        safe_l = tl.maximum(local, 0)
        c_bi = safe_l >> COMP_SHIFT
        c_bo = safe_l & (compressed_block_size - 1)
        if USE_GATHER and same_req:
            flat_bi = tl.minimum(tl.reshape(c_bi, [BLOCK_M * BLOCK_K]), TABLE_CAP - 1)
            flat_blk = tl.gather(comp_tbl, flat_bi, 0)
            c_blk = tl.reshape(flat_blk, [BLOCK_M, BLOCK_K])
        elif same_req:
            c_blk = tl.load(
                compressed_block_table_ptr
                + req0_row * compressed_block_table_stride
                + c_bi,
                mask=in_out & valid & (c_bi < COMP_COLS),
                other=-1,
            )
        else:
            c_blk = tl.load(
                compressed_block_table_ptr
                + req_rows * compressed_block_table_stride
                + c_bi,
                mask=in_out & valid & (c_bi < COMP_COLS),
                other=-1,
            )
        c_slot = tl.where(
            (k_offs[None, :] < topk_len_vec[:, None])
            & valid
            & (c_bi < COMP_COLS)
            & (c_blk >= 0),
            c_blk * compressed_block_span + c_bo,
            -1,
        )
        tl.store(
            sparse_indices_ptr
            + tok_rows * sparse_indices_stride
            + SWA_TOTAL_WIDTH
            + k_offs[None, :],
            c_slot,
            mask=in_out,
        )


@triton.jit(
    do_not_specialize=["NUM_DECODE_TOKENS", "num_tokens", "SWA_COLS", "COMP_COLS"]
)
def _mthreads_mixed_sparse_1d_kernel(
    sparse_indices_ptr,
    sparse_topk_lens_ptr,
    decode_swa_indices_ptr,
    decode_compressed_indices_ptr,
    decode_compressed_topk_lens_ptr,
    decode_is_valid_token_ptr,
    prefill_topk_indices_ptr,
    left_visible_ptr,
    right_visible_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_indices_ptr,
    swa_block_table_ptr,
    compressed_block_table_ptr,
    NUM_DECODE_TOKENS,
    num_tokens,
    SWA_COLS,
    COMP_COLS,
    META: tl.constexpr,
):
    sparse_indices_stride: tl.constexpr = META[0]
    decode_swa_stride: tl.constexpr = META[1]
    decode_compressed_stride: tl.constexpr = META[2]
    prefill_topk_stride: tl.constexpr = META[3]
    swa_block_table_stride: tl.constexpr = META[4]
    swa_block_size: tl.constexpr = META[5]
    swa_block_span: tl.constexpr = META[6]
    compressed_block_table_stride: tl.constexpr = META[7]
    compressed_block_size: tl.constexpr = META[8]
    compressed_block_span: tl.constexpr = META[9]
    WINDOW_SIZE: tl.constexpr = META[10]
    SWA_INDEX_WIDTH: tl.constexpr = META[11]
    IMAGE_WIDTH: tl.constexpr = META[12]
    COMPRESS_RATIO: tl.constexpr = META[13]
    TOP_K: tl.constexpr = META[14]
    PADDED_TOP_K: tl.constexpr = META[15]
    PREFILL_TOPK_STRIDE: tl.constexpr = META[16]
    DECODE_COMPRESSED_TOPK: tl.constexpr = META[17]
    DECODE_COMPRESSED_INDICES_ARE_LOCAL: tl.constexpr = META[18]
    HAS_DECODE_COMPRESSED_LENS: tl.constexpr = META[19]
    WINDOW_BLOCK_SIZE: tl.constexpr = META[20]
    TOPK_BLOCK_SIZE: tl.constexpr = META[21]
    MODE: tl.constexpr = META[22]
    SWA_SHIFT: tl.constexpr = META[23]
    COMP_SHIFT: tl.constexpr = META[24]
    RATIO_SHIFT: tl.constexpr = META[25]
    HAS_SWA_REMAP: tl.constexpr = swa_block_span != swa_block_size
    HAS_COMP_REMAP: tl.constexpr = compressed_block_span != compressed_block_size
    SWA_TOTAL_WIDTH: tl.constexpr = SWA_INDEX_WIDTH + IMAGE_WIDTH
    NONCAUSAL: tl.constexpr = SWA_INDEX_WIDTH > WINDOW_SIZE

    token_idx = tl.program_id(0)
    token_row = token_idx.to(tl.int64)
    out_row_ptr = sparse_indices_ptr + token_row * sparse_indices_stride

    if MODE == 1 or (MODE == 2 and token_idx < NUM_DECODE_TOKENS):
        decode_swa_row_ptr = decode_swa_indices_ptr + token_row * decode_swa_stride
        decode_comp_row_ptr = (
            decode_compressed_indices_ptr + token_row * decode_compressed_stride
        )
        compressed_start = SWA_TOTAL_WIDTH
        window_len = WINDOW_SIZE
        spill_len = 0
        if NONCAUSAL:
            req_idx = tl.load(token_to_req_indices_ptr + token_idx)
            query_start = tl.load(query_start_loc_ptr + req_idx)
            query_len = tl.load(query_start_loc_ptr + req_idx + 1) - query_start
            context_len = tl.load(seq_lens_ptr + req_idx) - query_len
            token_in_query = token_idx - query_start
            w_len = tl.minimum(context_len + token_in_query + 1, WINDOW_SIZE)
            s_len = tl.minimum(context_len, WINDOW_SIZE) + query_len - w_len
            is_block_token = (token_in_query >= 0) & (token_in_query < query_len)
            window_len = tl.where(is_block_token, w_len, 0)
            spill_len = tl.where(is_block_token, s_len, 0)
            compressed_start = WINDOW_SIZE + spill_len

        for i in range(0, SWA_TOTAL_WIDTH, WINDOW_BLOCK_SIZE):
            offset = i + tl.arange(0, WINDOW_BLOCK_SIZE)
            mask = offset < SWA_TOTAL_WIDTH
            src = offset
            src_mask = offset < SWA_INDEX_WIDTH
            if NONCAUSAL:
                mask = mask & (offset < compressed_start)
                spill = offset >= WINDOW_SIZE
                src = tl.where(spill, offset - WINDOW_SIZE + window_len, offset)
                src_mask = tl.where(
                    spill,
                    (offset < WINDOW_SIZE + spill_len) & (src < SWA_INDEX_WIDTH),
                    offset < window_len,
                )
            values = tl.load(
                decode_swa_row_ptr + src,
                mask=src_mask,
                other=-1,
            )
            if HAS_SWA_REMAP:
                values = _remap_index_inline(
                    values, swa_block_size, swa_block_span, SWA_SHIFT
                )
            tl.store(
                out_row_ptr + offset,
                values,
                mask=mask,
            )

        compressed_len = tl.zeros((), dtype=tl.int32)
        if DECODE_COMPRESSED_TOPK > 0 and DECODE_COMPRESSED_INDICES_ARE_LOCAL:
            token_valid = tl.load(decode_is_valid_token_ptr + token_idx)
            req_idx_c = tl.load(token_to_req_indices_ptr + token_idx)
            comp_row_ptr = (
                compressed_block_table_ptr
                + req_idx_c.to(tl.int64) * compressed_block_table_stride
            )
            for i in range(0, PADDED_TOP_K, TOPK_BLOCK_SIZE):
                offset = i + tl.arange(0, TOPK_BLOCK_SIZE)
                mask = offset < PADDED_TOP_K
                values = tl.load(
                    decode_comp_row_ptr + offset,
                    mask=offset < DECODE_COMPRESSED_TOPK,
                    other=-1,
                )
                is_valid = values >= 0
                safe_vals = tl.maximum(values, 0)
                if COMP_SHIFT >= 0:
                    block_indices = safe_vals >> COMP_SHIFT
                    block_offsets = safe_vals & (compressed_block_size - 1)
                else:
                    block_indices = safe_vals // compressed_block_size
                    block_offsets = safe_vals % compressed_block_size
                in_comp = is_valid & (block_indices < COMP_COLS)
                block_numbers = tl.load(
                    comp_row_ptr + block_indices,
                    mask=mask & in_comp,
                    other=-1,
                )
                mapped = tl.where(
                    in_comp & (block_numbers >= 0),
                    block_numbers * compressed_block_size + block_offsets,
                    -1,
                )
                if HAS_COMP_REMAP:
                    mapped = _remap_index_inline(
                        mapped,
                        compressed_block_size,
                        compressed_block_span,
                        COMP_SHIFT,
                    )
                compressed_len += tl.sum((is_valid & token_valid).to(tl.int32), axis=0)
                tl.store(
                    out_row_ptr + compressed_start + offset,
                    mapped,
                    mask=mask,
                )
        else:
            for i in range(0, PADDED_TOP_K, TOPK_BLOCK_SIZE):
                offset = i + tl.arange(0, TOPK_BLOCK_SIZE)
                mask = offset < PADDED_TOP_K
                values = tl.load(
                    decode_comp_row_ptr + offset,
                    mask=offset < DECODE_COMPRESSED_TOPK,
                    other=-1,
                )
                if HAS_COMP_REMAP:
                    values = _remap_index_inline(
                        values,
                        compressed_block_size,
                        compressed_block_span,
                        COMP_SHIFT,
                    )
                tl.store(
                    out_row_ptr + compressed_start + offset,
                    values,
                    mask=mask,
                )
            if DECODE_COMPRESSED_TOPK > 0:
                if HAS_DECODE_COMPRESSED_LENS:
                    compressed_len = tl.load(
                        decode_compressed_topk_lens_ptr + token_idx
                    )
                else:
                    compressed_len = tl.full((), DECODE_COMPRESSED_TOPK, dtype=tl.int32)

        if NONCAUSAL:
            for i in range(0, SWA_TOTAL_WIDTH - WINDOW_SIZE, WINDOW_BLOCK_SIZE):
                offset = i + tl.arange(0, WINDOW_BLOCK_SIZE)
                tl.store(
                    out_row_ptr + compressed_start + PADDED_TOP_K + offset,
                    tl.full((WINDOW_BLOCK_SIZE,), -1, dtype=tl.int32),
                    mask=offset < SWA_TOTAL_WIDTH - compressed_start,
                )

        tl.store(sparse_topk_lens_ptr + token_idx, compressed_start + compressed_len)
        return

    prefill_idx = token_idx if MODE == 0 else token_idx - NUM_DECODE_TOKENS
    prefill_row_ptr = (
        prefill_topk_indices_ptr + prefill_idx.to(tl.int64) * prefill_topk_stride
    )
    req_idx = tl.load(token_to_req_indices_ptr + token_idx)
    req_row = req_idx.to(tl.int64)
    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
    seq_len = tl.load(seq_lens_ptr + req_idx)
    pos = seq_len - (query_end - query_start) + token_idx - query_start

    if IMAGE_WIDTH > 0:
        left = tl.load(left_visible_ptr + token_idx)
        right = tl.load(right_visible_ptr + token_idx)
        left_add = tl.maximum(left - (WINDOW_SIZE - 1), 0)
        swa_start_pos = tl.maximum(pos - (WINDOW_SIZE - 1) - left_add, 0)
        swa_len = pos + right - swa_start_pos + 1
    else:
        swa_len = tl.minimum(pos + 1, WINDOW_SIZE)
        swa_start_pos = pos - swa_len + 1

    if RATIO_SHIFT >= 0:
        topk_len = tl.minimum((pos + 1) >> RATIO_SHIFT, TOP_K)
    else:
        topk_len = tl.minimum((pos + 1) // COMPRESS_RATIO, TOP_K)

    swa_row_ptr = swa_block_table_ptr + req_row * swa_block_table_stride
    for i in range(0, SWA_TOTAL_WIDTH, WINDOW_BLOCK_SIZE):
        offset = i + tl.arange(0, WINDOW_BLOCK_SIZE)
        mask = offset < SWA_TOTAL_WIDTH
        pos_offset = tl.maximum(swa_start_pos + offset, 0)
        if SWA_SHIFT >= 0:
            block_indices = pos_offset >> SWA_SHIFT
            block_offsets = pos_offset & (swa_block_size - 1)
        else:
            block_indices = pos_offset // swa_block_size
            block_offsets = pos_offset % swa_block_size
        in_swa = (offset < swa_len) & (block_indices < SWA_COLS)
        block_numbers = tl.load(
            swa_row_ptr + block_indices,
            mask=mask & in_swa,
            other=-1,
        )
        slot_ids = tl.where(
            in_swa & (block_numbers >= 0),
            block_numbers * swa_block_size + block_offsets,
            -1,
        )
        if HAS_SWA_REMAP:
            slot_ids = _remap_index_inline(
                slot_ids, swa_block_size, swa_block_span, SWA_SHIFT
            )
        tl.store(
            out_row_ptr + offset,
            slot_ids,
            mask=mask,
        )

    comp_row_ptr = compressed_block_table_ptr + req_row * compressed_block_table_stride
    for i in range(0, PADDED_TOP_K, TOPK_BLOCK_SIZE):
        offset = i + tl.arange(0, TOPK_BLOCK_SIZE)
        mask = offset < PADDED_TOP_K
        local_idx = tl.load(
            prefill_row_ptr + offset,
            mask=(offset < PREFILL_TOPK_STRIDE) & (offset < topk_len),
            other=-1,
        )
        is_valid = local_idx >= 0
        safe_local = tl.maximum(local_idx, 0)
        if COMP_SHIFT >= 0:
            block_indices = safe_local >> COMP_SHIFT
            block_offsets = safe_local & (compressed_block_size - 1)
        else:
            block_indices = safe_local // compressed_block_size
            block_offsets = safe_local % compressed_block_size
        in_comp_p = (offset < topk_len) & is_valid & (block_indices < COMP_COLS)
        block_numbers = tl.load(
            comp_row_ptr + block_indices,
            mask=mask & in_comp_p,
            other=-1,
        )
        slot_ids = tl.where(
            in_comp_p & (block_numbers >= 0),
            block_numbers * compressed_block_size + block_offsets,
            -1,
        )
        if HAS_COMP_REMAP:
            slot_ids = _remap_index_inline(
                slot_ids,
                compressed_block_size,
                compressed_block_span,
                COMP_SHIFT,
            )
        tl.store(
            out_row_ptr + SWA_TOTAL_WIDTH + offset,
            slot_ids,
            mask=mask,
        )

    tl.store(sparse_topk_lens_ptr + token_idx, SWA_TOTAL_WIDTH + topk_len)


@triton.jit(
    do_not_specialize=["NUM_DECODE_TOKENS", "num_tokens", "SWA_COLS", "COMP_COLS"]
)
def _mthreads_mixed_sparse_2d_kernel(
    sparse_indices_ptr,
    sparse_topk_lens_ptr,
    decode_swa_indices_ptr,
    decode_compressed_indices_ptr,
    decode_compressed_topk_lens_ptr,
    decode_is_valid_token_ptr,
    prefill_topk_indices_ptr,
    left_visible_ptr,
    right_visible_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_indices_ptr,
    swa_block_table_ptr,
    compressed_block_table_ptr,
    NUM_DECODE_TOKENS,
    num_tokens,
    SWA_COLS,
    COMP_COLS,
    META: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    sparse_indices_stride: tl.constexpr = META[0]
    decode_swa_stride: tl.constexpr = META[1]
    decode_compressed_stride: tl.constexpr = META[2]
    prefill_topk_stride: tl.constexpr = META[3]
    swa_block_table_stride: tl.constexpr = META[4]
    swa_block_size: tl.constexpr = META[5]
    swa_block_span: tl.constexpr = META[6]
    compressed_block_table_stride: tl.constexpr = META[7]
    compressed_block_size: tl.constexpr = META[8]
    compressed_block_span: tl.constexpr = META[9]
    WINDOW_SIZE: tl.constexpr = META[10]
    SWA_INDEX_WIDTH: tl.constexpr = META[11]
    IMAGE_WIDTH: tl.constexpr = META[12]
    COMPRESS_RATIO: tl.constexpr = META[13]
    TOP_K: tl.constexpr = META[14]
    PADDED_TOP_K: tl.constexpr = META[15]
    PREFILL_TOPK_STRIDE: tl.constexpr = META[16]
    DECODE_COMPRESSED_TOPK: tl.constexpr = META[17]
    HAS_DECODE_COMPRESSED_LENS: tl.constexpr = META[19]
    WINDOW_BLOCK_SIZE: tl.constexpr = META[20]
    MODE: tl.constexpr = META[22]
    SWA_SHIFT: tl.constexpr = META[23]
    COMP_SHIFT: tl.constexpr = META[24]
    RATIO_SHIFT: tl.constexpr = META[25]
    HAS_SWA_REMAP: tl.constexpr = swa_block_span != swa_block_size
    HAS_COMP_REMAP: tl.constexpr = compressed_block_span != compressed_block_size
    SWA_TOTAL_WIDTH: tl.constexpr = SWA_INDEX_WIDTH + IMAGE_WIDTH

    token_idx = tl.program_id(0)
    token_row = token_idx.to(tl.int64)
    out_row_ptr = sparse_indices_ptr + token_row * sparse_indices_stride
    tile_idx = tl.program_id(1)
    offset = tile_idx * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offset < PADDED_TOP_K

    if MODE == 1 or (MODE == 2 and token_idx < NUM_DECODE_TOKENS):
        if tile_idx == 0:
            decode_swa_row_ptr = decode_swa_indices_ptr + token_row * decode_swa_stride
            for i in range(0, SWA_TOTAL_WIDTH, WINDOW_BLOCK_SIZE):
                swa_offset = i + tl.arange(0, WINDOW_BLOCK_SIZE)
                swa = tl.load(
                    decode_swa_row_ptr + swa_offset,
                    mask=swa_offset < SWA_INDEX_WIDTH,
                    other=-1,
                )
                if HAS_SWA_REMAP:
                    swa = _remap_index_inline(
                        swa, swa_block_size, swa_block_span, SWA_SHIFT
                    )
                tl.store(
                    out_row_ptr + swa_offset,
                    swa,
                    mask=swa_offset < SWA_TOTAL_WIDTH,
                )
        values = tl.load(
            decode_compressed_indices_ptr
            + token_row * decode_compressed_stride
            + offset,
            mask=offset < DECODE_COMPRESSED_TOPK,
            other=-1,
        )
        if HAS_COMP_REMAP:
            values = _remap_index_inline(
                values,
                compressed_block_size,
                compressed_block_span,
                COMP_SHIFT,
            )
        tl.store(
            out_row_ptr + SWA_TOTAL_WIDTH + offset,
            values,
            mask=mask,
        )
        if tile_idx == 0:
            compressed_len = tl.full((), 0, tl.int32)
            if DECODE_COMPRESSED_TOPK > 0:
                if HAS_DECODE_COMPRESSED_LENS:
                    compressed_len = tl.load(
                        decode_compressed_topk_lens_ptr + token_idx
                    )
                else:
                    compressed_len = tl.full((), DECODE_COMPRESSED_TOPK, tl.int32)
            tl.store(sparse_topk_lens_ptr + token_idx, SWA_TOTAL_WIDTH + compressed_len)
    else:
        prefill_idx = token_idx if MODE == 0 else token_idx - NUM_DECODE_TOKENS
        req_idx = tl.load(token_to_req_indices_ptr + token_idx)
        req_row = req_idx.to(tl.int64)
        query_start = tl.load(query_start_loc_ptr + req_idx)
        query_end = tl.load(query_start_loc_ptr + req_idx + 1)
        seq_len = tl.load(seq_lens_ptr + req_idx)
        pos = seq_len - (query_end - query_start) + token_idx - query_start
        if RATIO_SHIFT >= 0:
            topk_len = tl.minimum((pos + 1) >> RATIO_SHIFT, TOP_K)
        else:
            topk_len = tl.minimum((pos + 1) // COMPRESS_RATIO, TOP_K)
        if tile_idx == 0:
            if IMAGE_WIDTH > 0:
                left = tl.load(left_visible_ptr + token_idx)
                right = tl.load(right_visible_ptr + token_idx)
                left_add = tl.maximum(left - (WINDOW_SIZE - 1), 0)
                swa_start_pos = tl.maximum(pos - (WINDOW_SIZE - 1) - left_add, 0)
                swa_len = pos + right - swa_start_pos + 1
            else:
                swa_len = tl.minimum(pos + 1, WINDOW_SIZE)
                swa_start_pos = pos - swa_len + 1
            swa_row_ptr = swa_block_table_ptr + req_row * swa_block_table_stride
            for i in range(0, SWA_TOTAL_WIDTH, WINDOW_BLOCK_SIZE):
                swa_offset = i + tl.arange(0, WINDOW_BLOCK_SIZE)
                swa_pos = tl.maximum(swa_start_pos + swa_offset, 0)
                if SWA_SHIFT >= 0:
                    s_bi = swa_pos >> SWA_SHIFT
                    s_bo = swa_pos & (swa_block_size - 1)
                else:
                    s_bi = swa_pos // swa_block_size
                    s_bo = swa_pos % swa_block_size
                in_swa_2d = (swa_offset < swa_len) & (s_bi < SWA_COLS)
                block = tl.load(
                    swa_row_ptr + s_bi,
                    mask=(swa_offset < SWA_TOTAL_WIDTH) & in_swa_2d,
                    other=-1,
                )
                slot = tl.where(
                    in_swa_2d & (block >= 0), block * swa_block_size + s_bo, -1
                )
                if HAS_SWA_REMAP:
                    slot = _remap_index_inline(
                        slot, swa_block_size, swa_block_span, SWA_SHIFT
                    )
                tl.store(
                    out_row_ptr + swa_offset,
                    slot,
                    mask=swa_offset < SWA_TOTAL_WIDTH,
                )
        local = tl.load(
            prefill_topk_indices_ptr
            + prefill_idx.to(tl.int64) * prefill_topk_stride
            + offset,
            mask=(offset < PREFILL_TOPK_STRIDE) & (offset < topk_len),
            other=-1,
        )
        valid = local >= 0
        safe_l = tl.maximum(local, 0)
        if COMP_SHIFT >= 0:
            c_bi = safe_l >> COMP_SHIFT
            c_bo = safe_l & (compressed_block_size - 1)
        else:
            c_bi = safe_l // compressed_block_size
            c_bo = safe_l % compressed_block_size
        in_comp_2d = (offset < topk_len) & valid & (c_bi < COMP_COLS)
        block = tl.load(
            compressed_block_table_ptr + req_row * compressed_block_table_stride + c_bi,
            mask=mask & in_comp_2d,
            other=-1,
        )
        slot = tl.where(
            in_comp_2d & (block >= 0), block * compressed_block_size + c_bo, -1
        )
        if HAS_COMP_REMAP:
            slot = _remap_index_inline(
                slot,
                compressed_block_size,
                compressed_block_span,
                COMP_SHIFT,
            )
        tl.store(
            out_row_ptr + SWA_TOTAL_WIDTH + offset,
            slot,
            mask=mask,
        )
        if tile_idx == 0:
            tl.store(sparse_topk_lens_ptr + token_idx, SWA_TOTAL_WIDTH + topk_len)


@lru_cache(maxsize=1)
def _mthreads_tuned_policies() -> Tuple[
    Dict[str, Tuple[int, int, int, bool, bool, int, int]],
    Dict[str, Tuple[int, int, int]],
    Dict[str, Tuple[int, int, int]],
]:
    c4_policies: Dict[str, Tuple[int, int, int, bool, bool, int, int]] = {
        "c4_sep_swa": (8, 256, 2, True, True, 4, 1),
        "c4_vl_prefill": (8, 256, 1, False, True, 4, 1),
    }
    tiled_policies: Dict[str, Tuple[int, int, int]] = {
        "tiled_decode_wide": (256, 2, 2),
        "tiled_prefill_wide": (256, 4, 1),
    }
    opt_policies: Dict[str, Tuple[int, int, int]] = {
        "opt_decode_swa": (256, 4, 2),
        "opt_decode_global": (256, 2, 1),
        "opt_decode_local_small_b16": (512, 8, 2),
        "opt_decode_local_small": (512, 4, 2),
        "opt_decode_noncausal": (512, 4, 1),
        "opt_decode_local_wide": (1024, 8, 1),
        "opt_prefill_swa": (256, 4, 2),
        "opt_mixed_swa": (256, 2, 1),
        "opt_prefill_1m": (512, 4, 1),
        "opt_prefill_wide": (256, 2, 1),
        "opt_prefill_local": (512, 4, 1),
        "opt_default": (256, 2, 1),
    }

    for profile in tuple(c4_policies):
        cfgs = (
            runtime.get_tuned_config(f"build_flashinfer_mixed_sparse_indices_{profile}")
            or []
        )
        if cfgs:
            cfg = cfgs[0]
            kw = cfg.kwargs or {}
            c4_policies[profile] = (
                int(kw.get("BLOCK_M", c4_policies[profile][0])),
                int(kw.get("BLOCK_K", c4_policies[profile][1])),
                int(kw.get("DEC_K_TILES", c4_policies[profile][2])),
                bool(kw.get("SEPARATE_SWA_TILE", c4_policies[profile][3])),
                bool(kw.get("USE_GATHER", c4_policies[profile][4])),
                int(cfg.num_warps),
                int(cfg.num_stages),
            )
    for profile in tuple(tiled_policies):
        cfgs = (
            runtime.get_tuned_config(f"build_flashinfer_mixed_sparse_indices_{profile}")
            or []
        )
        if cfgs:
            cfg = cfgs[0]
            kw = cfg.kwargs or {}
            tiled_policies[profile] = (
                int(kw.get("BLOCK_K", tiled_policies[profile][0])),
                int(cfg.num_warps),
                int(cfg.num_stages),
            )
    for profile in tuple(opt_policies):
        cfgs = (
            runtime.get_tuned_config(f"build_flashinfer_mixed_sparse_indices_{profile}")
            or []
        )
        if cfgs:
            cfg = cfgs[0]
            kw = cfg.kwargs or {}
            tbs = int(kw.get("TOPK_BLOCK_SIZE", opt_policies[profile][0]))
            opt_policies[profile] = (tbs, int(cfg.num_warps), int(cfg.num_stages))

    return c4_policies, tiled_policies, opt_policies


def _select_mthreads_c4_gather_launch(
    mode: int,
    num_prefill_tokens: int,
    padded_topk: int,
    window_size: int,
    noncausal: bool,
    image_width: int,
    comp_cols: int,
    swa_shift: int,
    comp_shift: int,
    ratio_shift: int,
) -> Optional[Tuple[int, int, int, bool, bool, int, int]]:
    if (
        mode not in (0, 2)
        or (mode == 0 and num_prefill_tokens >= 2048)
        or noncausal
        or image_width > 0
        or padded_topk < 256
        or padded_topk > 1024
        or window_size < 1
        or window_size > 128
        or comp_cols > _C4_GATHER_TABLE_CAP
        or swa_shift < 0
        or comp_shift < 0
        or ratio_shift < 0
    ):
        return None

    c4_policies, _, _ = _mthreads_tuned_policies()
    bm, bk, dkt, sep, ug, nw, ns = c4_policies["c4_sep_swa"]
    if bm <= 0:
        return None
    return bm, bk, dkt, sep, ug, nw, ns


def _select_mthreads_launch(
    mode: int,
    num_tokens: int,
    swa_total_width: int,
    padded_topk: int,
    decode_local: bool,
    noncausal: bool,
) -> Tuple[bool, int, int, int]:
    _, tiled_policies, opt_policies = _mthreads_tuned_policies()
    if (
        padded_topk >= 2048
        and (not decode_local or mode == 0)
        and not noncausal
        and swa_total_width <= 1024
    ):
        bk, nw, ns = (
            tiled_policies["tiled_decode_wide"]
            if mode == 1
            else tiled_policies["tiled_prefill_wide"]
        )
        return True, bk, nw, ns

    if mode == 1:
        if padded_topk == 0:
            tbs, nw, ns = opt_policies["opt_decode_swa"]
        elif not decode_local:
            tbs, nw, ns = opt_policies["opt_decode_global"]
        elif noncausal:
            tbs, nw, ns = opt_policies["opt_decode_noncausal"]
        elif padded_topk <= 512:
            tbs, nw, ns = (
                opt_policies["opt_decode_local_small_b16"]
                if num_tokens <= 16
                else opt_policies["opt_decode_local_small"]
            )
        else:
            tbs, nw, ns = opt_policies["opt_decode_local_wide"]
    elif padded_topk == 0:
        tbs, nw, ns = (
            opt_policies["opt_prefill_swa"]
            if mode == 0
            else opt_policies["opt_mixed_swa"]
        )
    elif padded_topk >= 2048:
        tbs, nw, ns = opt_policies["opt_prefill_1m"]
    elif padded_topk >= 1024:
        tbs, nw, ns = opt_policies["opt_prefill_wide"]
    elif padded_topk >= 512:
        tbs, nw, ns = opt_policies["opt_prefill_local"]
    else:
        tbs, nw, ns = opt_policies["opt_default"]

    full_tbs = max(triton.next_power_of_2(max(padded_topk, 1)), 32)
    topk_blk = min(full_tbs, tbs) if padded_topk > 0 else 32
    win_blk = triton.next_power_of_2(max(swa_total_width, 1))
    if max(win_blk, topk_blk) >= 1024 and nw < 4:
        nw = 4
    return False, topk_blk, nw, ns


def build_flashinfer_mixed_sparse_indices(
    decode_swa_indices: torch.Tensor,
    decode_compressed_indices: Optional[torch.Tensor],
    decode_compressed_topk_lens: Optional[torch.Tensor],
    prefill_topk_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    swa_block_table: torch.Tensor,
    swa_block_size: int,
    compressed_block_table: Optional[torch.Tensor],
    compressed_block_size: int,
    window_size: int,
    compress_ratio: int,
    topk: int,
    decode_compressed_indices_are_local: bool = False,
    decode_is_valid_token: Optional[torch.Tensor] = None,
    swa_block_span: Optional[int] = None,
    compressed_block_span: Optional[int] = None,
    prefill_left_visible: Optional[torch.Tensor] = None,
    prefill_right_visible: Optional[torch.Tensor] = None,
    max_image_tokens: int = 0,
    num_rows: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_MTHREADS BUILD_FLASHINFER_MIXED_SPARSE_INDICES")
    _validate_inputs(
        decode_swa_indices,
        decode_compressed_indices,
        decode_compressed_topk_lens,
        prefill_topk_indices,
        query_start_loc,
        seq_lens,
        token_to_req_indices,
        swa_block_table,
        swa_block_size,
        compressed_block_table,
        compressed_block_size,
        window_size,
        compress_ratio,
        topk,
        decode_compressed_indices_are_local,
        decode_is_valid_token,
        swa_block_span,
        compressed_block_span,
        prefill_left_visible,
        prefill_right_visible,
        max_image_tokens,
        num_rows,
    )

    dev = decode_swa_indices.device
    num_decode_tokens = decode_swa_indices.shape[0]
    num_prefill_tokens = prefill_topk_indices.shape[0]
    num_tokens = num_decode_tokens + num_prefill_tokens
    out_rows = num_tokens if num_rows is None else num_rows

    swa_index_width = decode_swa_indices.shape[1]
    has_image = prefill_left_visible is not None
    image_width = max_image_tokens if has_image else 0
    swa_total_width = swa_index_width + image_width

    decode_compressed_topk = 0
    if decode_compressed_indices is None:
        decode_compressed_indices = prefill_topk_indices
    else:
        decode_compressed_topk = decode_compressed_indices.shape[1]

    valid_is_bool = bool(
        decode_compressed_topk > 0 and decode_compressed_indices_are_local
    )
    if not valid_is_bool:
        decode_is_valid_token = token_to_req_indices

    if compressed_block_table is None:
        compressed_block_table = swa_block_table
    has_decode_compressed_lens = decode_compressed_topk_lens is not None
    if decode_compressed_topk_lens is None:
        decode_compressed_topk_lens = token_to_req_indices

    padded_topk = max(topk, decode_compressed_topk)
    padded_topk = (padded_topk + 3) // 4 * 4
    width = swa_total_width + padded_topk

    if num_tokens == 0 or width == 0:
        return (
            torch.empty((out_rows, width), dtype=torch.int32, device=dev),
            torch.empty(out_rows, dtype=torch.int32, device=dev),
        )

    aligned_si_elems = (out_rows * width + 3) & ~3
    buf = torch.empty(aligned_si_elems + out_rows, dtype=torch.int32, device=dev)
    sparse_indices = buf[: out_rows * width].view(out_rows, width)
    sparse_topk_lens = buf[aligned_si_elems:]

    swa_span = swa_block_size if swa_block_span is None else swa_block_span
    comp_span = (
        compressed_block_size
        if compressed_block_span is None
        else compressed_block_span
    )

    mode = 0 if num_decode_tokens == 0 else (1 if num_prefill_tokens == 0 else 2)
    noncausal = swa_index_width > window_size
    swa_shift = _pow2_shift(swa_block_size)
    comp_shift = _pow2_shift(compressed_block_size)
    ratio_shift = _pow2_shift(compress_ratio)
    swa_cols = swa_block_table.shape[1]
    comp_cols = compressed_block_table.shape[1]

    c4_cfg = _select_mthreads_c4_gather_launch(
        mode,
        num_prefill_tokens,
        padded_topk,
        window_size,
        noncausal,
        image_width,
        comp_cols,
        swa_shift,
        comp_shift,
        ratio_shift,
    )
    if c4_cfg is not None:
        (
            block_m,
            block_k,
            dec_k_tiles,
            sep_swa,
            use_gather,
            num_warps,
            num_stages,
        ) = c4_cfg
        num_pref_groups = (num_prefill_tokens + block_m - 1) // block_m
        num_k_tiles = max(1, (padded_topk + block_k - 1) // block_k)
        raw_dec_tiles = min(dec_k_tiles, num_k_tiles)
        eff_dec_tiles = 1 << (raw_dec_tiles.bit_length() - 1)
        num_tiles = (1 + num_k_tiles) if sep_swa else num_k_tiles
        grid_3d = (num_decode_tokens + num_pref_groups * num_tiles, 1, 1)
        pref_group_shift = _pow2_shift(num_pref_groups)
        c4_meta = (
            sparse_indices.stride(0),
            decode_swa_indices.stride(0),
            decode_compressed_indices.stride(0),
            prefill_topk_indices.stride(0),
            swa_block_table.stride(0),
            swa_block_size,
            swa_span,
            compressed_block_table.stride(0),
            compressed_block_size,
            comp_span,
            window_size,
            topk,
            padded_topk,
            prefill_topk_indices.shape[1],
            decode_compressed_topk,
            decode_compressed_indices_are_local,
            has_decode_compressed_lens,
            mode,
            swa_shift,
            comp_shift,
            ratio_shift,
            block_m,
            block_k,
            eff_dec_tiles,
            pref_group_shift,
            sep_swa,
            _C4_GATHER_TABLE_CAP,
            use_gather,
        )
        c4_tensors = (
            sparse_indices,
            sparse_topk_lens,
            decode_swa_indices,
            decode_compressed_indices,
            decode_compressed_topk_lens,
            decode_is_valid_token,
            prefill_topk_indices,
            query_start_loc,
            seq_lens,
            token_to_req_indices,
            swa_block_table,
            compressed_block_table,
        )
        _launch_mthreads_sparse(
            _mthreads_c4_gather_kernel,
            1,
            grid_3d,
            c4_tensors,
            (num_decode_tokens, num_tokens, swa_cols, comp_cols, num_pref_groups),
            (c4_meta,),
            dev,
            num_warps,
            num_stages,
        )
        return sparse_indices, sparse_topk_lens

    left_vis = prefill_left_visible if has_image else token_to_req_indices
    right_vis = prefill_right_visible if has_image else token_to_req_indices

    if (
        mode == 0
        and image_width > 0
        and not noncausal
        and 256 <= padded_topk <= 2048
        and 1 <= window_size <= 128
        and swa_total_width <= 1024
        and swa_shift >= 0
        and comp_shift >= 0
        and ratio_shift >= 0
    ):
        c4_policies, _, _ = _mthreads_tuned_policies()
        vl_bm, vl_bk, _, _, vl_ug, vl_nw, vl_ns = c4_policies["c4_vl_prefill"]
        if vl_bm > 0:
            if vl_ug and comp_cols > _C4_GATHER_TABLE_CAP:
                vl_ug = False
            vl_grid_3d = ((num_prefill_tokens + vl_bm - 1) // vl_bm, 1, 1)
            vl_meta = (
                sparse_indices.stride(0),
                prefill_topk_indices.stride(0),
                swa_block_table.stride(0),
                swa_block_size,
                swa_span,
                compressed_block_table.stride(0),
                compressed_block_size,
                comp_span,
                window_size,
                image_width,
                topk,
                padded_topk,
                prefill_topk_indices.shape[1],
                swa_shift,
                comp_shift,
                ratio_shift,
                vl_bm,
                vl_bk,
                _C4_GATHER_TABLE_CAP,
                vl_ug,
            )
            vl_tensors = (
                sparse_indices,
                sparse_topk_lens,
                prefill_topk_indices,
                left_vis,
                right_vis,
                query_start_loc,
                seq_lens,
                token_to_req_indices,
                swa_block_table,
                compressed_block_table,
            )
            _launch_mthreads_sparse(
                _mthreads_c4_vl_prefill_kernel,
                2,
                vl_grid_3d,
                vl_tensors,
                (num_tokens, swa_cols, comp_cols),
                (vl_meta,),
                dev,
                vl_nw,
                vl_ns,
            )
            return sparse_indices, sparse_topk_lens

    use_2d, block_sz, num_warps, num_stages = _select_mthreads_launch(
        mode,
        num_tokens,
        swa_total_width,
        padded_topk,
        valid_is_bool,
        noncausal,
    )
    window_block_size = triton.next_power_of_2(
        max(min(swa_total_width, 256) if use_2d else swa_total_width, 1)
    )
    topk_block_size = 256 if use_2d else block_sz

    meta = (
        sparse_indices.stride(0),
        decode_swa_indices.stride(0),
        decode_compressed_indices.stride(0),
        prefill_topk_indices.stride(0),
        swa_block_table.stride(0),
        swa_block_size,
        swa_span,
        compressed_block_table.stride(0),
        compressed_block_size,
        comp_span,
        window_size,
        swa_index_width,
        image_width,
        compress_ratio,
        topk,
        padded_topk,
        prefill_topk_indices.shape[1],
        decode_compressed_topk,
        decode_compressed_indices_are_local,
        has_decode_compressed_lens,
        window_block_size,
        topk_block_size,
        mode,
        swa_shift,
        comp_shift,
        ratio_shift,
    )
    tensors = (
        sparse_indices,
        sparse_topk_lens,
        decode_swa_indices,
        decode_compressed_indices,
        decode_compressed_topk_lens,
        decode_is_valid_token,
        prefill_topk_indices,
        left_vis,
        right_vis,
        query_start_loc,
        seq_lens,
        token_to_req_indices,
        swa_block_table,
        compressed_block_table,
    )
    int_args = (num_decode_tokens, num_tokens, swa_cols, comp_cols)
    if use_2d:
        gy = (padded_topk + block_sz - 1) // block_sz
        _launch_mthreads_sparse(
            _mthreads_mixed_sparse_2d_kernel,
            3,
            (num_tokens, gy, 1),
            tensors,
            int_args,
            (meta, block_sz),
            dev,
            num_warps,
            num_stages,
        )
    else:
        _launch_mthreads_sparse(
            _mthreads_mixed_sparse_1d_kernel,
            4,
            (num_tokens, 1, 1),
            tensors,
            int_args,
            (meta,),
            dev,
            num_warps,
            num_stages,
        )
    return sparse_indices, sparse_topk_lens


__all__ = ["build_flashinfer_mixed_sparse_indices"]
