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
from functools import lru_cache
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.build_flashinfer_mixed_sparse_indices import (
    _mixed_sparse_1d_kernel,
    _mixed_sparse_2d_kernel,
    _pow2_shift,
    _validate_inputs,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

_C4_GATHER_TABLE_CAP = 64


@libentry()
@triton.jit(
    do_not_specialize=[
        "NUM_DECODE_TOKENS",
        "num_tokens",
        "SWA_COLS",
        "COMP_COLS",
        "NUM_PREF_GROUPS",
    ]
)
def _metax_c4_gather_kernel(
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
    EXACT_PREF_M: tl.constexpr = C4_META[28]
    EXACT_PREF_TOPK: tl.constexpr = C4_META[29]
    EXACT_PREF_LOAD: tl.constexpr = C4_META[30]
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

    last_valid_tok = (
        (base_token + BLOCK_M - 1)
        if EXACT_PREF_M
        else tl.minimum(base_token + BLOCK_M - 1, num_tokens - 1)
    )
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
    elif EXACT_PREF_M:
        req_vec = tl.load(token_to_req_indices_ptr + tok_vec)
        q_s = tl.load(query_start_loc_ptr + req_vec)
        q_e = tl.load(query_start_loc_ptr + req_vec + 1)
        s_l = tl.load(seq_lens_ptr + req_vec)
        pos_vec = s_l - (q_e - q_s) + tok_vec - q_s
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
        if EXACT_PREF_M:
            tl.store(sparse_topk_lens_ptr + tok_vec, WINDOW_SIZE + topk_len_vec)
        else:
            tl.store(
                sparse_topk_lens_ptr + tok_vec,
                WINDOW_SIZE + topk_len_vec,
                mask=tok_mask,
            )
        w_offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, 128), 128), 128)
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
        swa_out_ptr = (
            sparse_indices_ptr + tok_rows * sparse_indices_stride + w_offs[None, :]
        )
        if EXACT_PREF_M and WINDOW_SIZE == 128:
            tl.store(swa_out_ptr, s_slot, eviction_policy="evict_first")
        else:
            tl.store(
                swa_out_ptr,
                s_slot,
                mask=tok_mask[:, None] & (w_offs[None, :] < WINDOW_SIZE),
            )
        if SEPARATE_SWA_TILE:
            return

    pid_k = (tile_id - 1) if SEPARATE_SWA_TILE else tile_id
    k_offs = pid_k * BLOCK_K + tl.max_contiguous(
        tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
    )
    in_out = tok_mask[:, None] & (k_offs[None, :] < PADDED_TOP_K)
    if EXACT_PREF_LOAD:
        raw_local = tl.load(
            prefill_topk_indices_ptr
            + prefill_vec.to(tl.int64)[:, None] * prefill_topk_stride
            + k_offs[None, :],
            eviction_policy="evict_first",
        )
        local = tl.where(k_offs[None, :] < topk_len_vec[:, None], raw_local, -1)
    else:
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
    comp_out_ptr = (
        sparse_indices_ptr
        + tok_rows * sparse_indices_stride
        + WINDOW_SIZE
        + k_offs[None, :]
    )
    if EXACT_PREF_M and EXACT_PREF_TOPK:
        tl.store(comp_out_ptr, c_slot, eviction_policy="evict_first")
    else:
        tl.store(
            comp_out_ptr,
            c_slot,
            mask=in_out,
        )


@libentry()
@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "COMP_COLS",
    ]
)
def _metax_c4_vl_prefill_kernel(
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
        in_w_load = in_w_out & (w_offs[None, :] < swa_len_vec[:, None])
        swa_pos = swa_start_vec[:, None] + w_offs[None, :]
        blk_idx = swa_pos >> SWA_SHIFT
        blk_off = swa_pos & (swa_block_size - 1)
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
            (w_offs[None, :] < swa_len_vec[:, None]) & (s_blk >= 0),
            s_blk * swa_block_span + blk_off,
            -1,
        )
        tl.store(
            sparse_indices_ptr + tok_rows * sparse_indices_stride + w_offs[None, :],
            s_slot,
            mask=in_w_out,
        )

    comp_tbl = tl.zeros([TABLE_CAP], dtype=tl.int32)
    if same_req:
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
        if same_req:
            flat_bi = tl.minimum(tl.reshape(c_bi, [BLOCK_M * BLOCK_K]), TABLE_CAP - 1)
            flat_blk = tl.gather(comp_tbl, flat_bi, 0)
            c_blk = tl.reshape(flat_blk, [BLOCK_M, BLOCK_K])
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


@lru_cache(maxsize=1)
def _metax_tuned_policies() -> Tuple[
    Dict[str, Tuple[int, int, int, bool, int, int]],
    Dict[str, Tuple[int, int, int]],
    Dict[str, Tuple[int, int, int]],
]:
    c4_policies: Dict[str, Tuple[int, int, int, bool, int, int]] = {
        "c4_sep_swa": (8, 128, 4, True, 2, 1),
        "c4_fused_swa": (16, 256, 2, False, 4, 1),
        "c4_vl_prefill": (2, 512, 1, False, 2, 2),
    }
    tiled_policies: Dict[str, Tuple[int, int, int]] = {
        "tiled_decode_wide": (1024, 4, 1),
        "tiled_prefill_wide": (512, 1, 1),
        "tiled_mixed_128": (128, 2, 1),
        "tiled_prefill_128": (128, 1, 1),
    }
    opt_policies: Dict[str, Tuple[int, int, int]] = {
        "opt_decode_swa": (256, 2, 1),
        "opt_decode_global": (256, 2, 2),
        "opt_decode_local_small_b16": (512, 8, 2),
        "opt_decode_local_small": (512, 8, 2),
        "opt_decode_noncausal": (512, 4, 1),
        "opt_decode_local_wide": (1024, 4, 2),
        "opt_prefill_swa": (256, 2, 2),
        "opt_mixed_swa": (256, 2, 1),
        "opt_prefill_wide": (256, 2, 1),
        "opt_prefill_local": (256, 4, 1),
        "opt_default": (256, 2, 2),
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
                int(kw.get("BLOCK_M", 8)),
                int(kw.get("BLOCK_K", 128)),
                int(kw.get("DEC_K_TILES", 4)),
                bool(kw.get("SEPARATE_SWA_TILE", profile == "c4_sep_swa")),
                max(int(cfg.num_warps), 2),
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
                int(kw.get("BLOCK_K", 128)),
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


def _select_metax_c4_gather_launch(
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
) -> Optional[Tuple[int, int, int, bool, int, int]]:
    if (
        mode == 1
        or noncausal
        or image_width > 0
        or padded_topk < 256
        or window_size < 1
        or window_size > 128
        or comp_cols > _C4_GATHER_TABLE_CAP
        or swa_shift < 0
        or comp_shift < 0
        or ratio_shift < 0
    ):
        return None

    c4_policies, _, _ = _metax_tuned_policies()
    if mode == 0 and (padded_topk >= 1024 or num_prefill_tokens >= 2048):
        return c4_policies["c4_fused_swa"]
    return c4_policies["c4_sep_swa"]


def _select_metax_1d_launch(
    mode: int,
    num_tokens: int,
    swa_total_width: int,
    padded_topk: int,
    decode_local: bool,
    noncausal: bool,
) -> Tuple[int, int, int]:
    _, _, opt_policies = _metax_tuned_policies()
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
    elif padded_topk >= 1024:
        tbs, nw, ns = opt_policies["opt_prefill_wide"]
    elif mode == 0 and decode_local:
        tbs, nw, ns = opt_policies["opt_prefill_local"]
    else:
        tbs, nw, ns = opt_policies["opt_default"]

    full_tbs = max(triton.next_power_of_2(max(padded_topk, 1)), 32)
    topk_blk = min(full_tbs, tbs) if padded_topk > 0 else 32
    win_blk = triton.next_power_of_2(max(swa_total_width, 1))
    if max(win_blk, topk_blk) >= 1024 and nw < 4:
        nw = 4
    return topk_blk, nw, ns


def _select_metax_tiled_launch(
    mode: int,
    num_tokens: int,
    padded_topk: int,
    decode_local: bool,
    noncausal: bool,
    swa_total_width: int,
) -> Optional[Tuple[int, int, int]]:
    if noncausal or swa_total_width > 1024:
        return None
    if decode_local and mode != 0:
        return None
    _, tiled_policies, _ = _metax_tuned_policies()
    if padded_topk >= 2048:
        return (
            tiled_policies["tiled_decode_wide"]
            if mode == 1
            else tiled_policies["tiled_prefill_wide"]
        )
    if mode != 0 and padded_topk >= 256 and num_tokens >= 64:
        return tiled_policies["tiled_mixed_128"]
    if mode == 0 and 512 <= padded_topk < 1024 and num_tokens >= 2048:
        return tiled_policies["tiled_prefill_128"]
    return None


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
    logger.debug("GEMS_METAX BUILD_FLASHINFER_MIXED_SPARSE_INDICES")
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

    sparse_indices = torch.empty((out_rows, width), dtype=torch.int32, device=dev)
    sparse_topk_lens = torch.empty(out_rows, dtype=torch.int32, device=dev)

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
    comp_cols = compressed_block_table.shape[1]

    c4_cfg = _select_metax_c4_gather_launch(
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
        block_m, block_k, dec_k_tiles, sep_swa, num_warps, num_stages = c4_cfg
        num_pref_groups = (num_prefill_tokens + block_m - 1) // block_m
        num_k_tiles = max(1, (padded_topk + block_k - 1) // block_k)
        raw_dec_tiles = min(dec_k_tiles, num_k_tiles)
        eff_dec_tiles = 1 << (raw_dec_tiles.bit_length() - 1)
        num_tiles = (1 + num_k_tiles) if sep_swa else num_k_tiles
        grid = (num_decode_tokens + num_pref_groups * num_tiles, 1, 1)
        pref_group_shift = _pow2_shift(num_pref_groups)
        swa_cols = swa_block_table.shape[1]
        pref_topk_cols = prefill_topk_indices.shape[1]
        pref_topk_s0 = prefill_topk_indices.stride(0)
        exact_pref_m = (
            mode == 0 and num_prefill_tokens > 0 and (num_prefill_tokens % block_m == 0)
        )
        exact_pref_topk = (padded_topk > 0) and (padded_topk % block_k == 0)
        exact_pref_load = (
            exact_pref_m
            and exact_pref_topk
            and pref_topk_cols >= padded_topk
            and pref_topk_s0 >= padded_topk
        )
        c4_meta = (
            width,
            decode_swa_indices.stride(0),
            decode_compressed_indices.stride(0),
            pref_topk_s0,
            swa_block_table.stride(0),
            swa_block_size,
            swa_span,
            compressed_block_table.stride(0),
            compressed_block_size,
            comp_span,
            window_size,
            topk,
            padded_topk,
            pref_topk_cols,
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
            True,
            exact_pref_m,
            exact_pref_topk,
            exact_pref_load,
            num_warps,
            num_stages,
        )
        with torch_device_fn.device(dev):
            _metax_c4_gather_kernel[grid](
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
                num_decode_tokens,
                num_tokens,
                swa_cols,
                comp_cols,
                num_pref_groups,
                c4_meta,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        return sparse_indices, sparse_topk_lens

    left_vis = prefill_left_visible if has_image else token_to_req_indices
    right_vis = prefill_right_visible if has_image else token_to_req_indices

    if (
        mode == 0
        and image_width > 0
        and not noncausal
        and padded_topk >= 256
        and 1 <= window_size <= 128
        and swa_total_width <= 1024
        and comp_cols <= _C4_GATHER_TABLE_CAP
        and swa_shift >= 0
        and comp_shift >= 0
        and ratio_shift >= 0
    ):
        c4_policies, _, _ = _metax_tuned_policies()
        vl_bm, vl_bk, _, _, vl_nw, vl_ns = c4_policies["c4_vl_prefill"]
        vl_grid = ((num_prefill_tokens + vl_bm - 1) // vl_bm,)
        vl_meta = (
            width,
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
            vl_nw,
            vl_ns,
        )
        with torch_device_fn.device(dev):
            _metax_c4_vl_prefill_kernel[vl_grid](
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
                num_tokens,
                comp_cols,
                vl_meta,
                num_warps=vl_nw,
                num_stages=vl_ns,
            )
        return sparse_indices, sparse_topk_lens

    tiled_cfg = _select_metax_tiled_launch(
        mode,
        num_tokens,
        padded_topk,
        valid_is_bool,
        noncausal,
        swa_total_width,
    )
    use_2d = tiled_cfg is not None
    if use_2d:
        block_sz, num_warps, num_stages = tiled_cfg
        window_block_size = triton.next_power_of_2(max(min(swa_total_width, 256), 1))
        topk_block_size = 256
    else:
        topk_block_size, num_warps, num_stages = _select_metax_1d_launch(
            mode,
            num_tokens,
            swa_total_width,
            padded_topk,
            valid_is_bool,
            noncausal,
        )
        window_block_size = triton.next_power_of_2(max(swa_total_width, 1))
        block_sz = 0

    meta = (
        width,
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
        num_warps,
        num_stages,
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
    grid = (
        (num_tokens, (padded_topk + block_sz - 1) // block_sz)
        if use_2d
        else (num_tokens,)
    )
    swa_cols = swa_block_table.shape[1]
    comp_cols = compressed_block_table.shape[1]
    with torch_device_fn.device(dev):
        if use_2d:
            _mixed_sparse_2d_kernel[grid](
                *tensors,
                num_decode_tokens,
                num_tokens,
                swa_cols,
                comp_cols,
                meta,
                block_sz,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        else:
            _mixed_sparse_1d_kernel[grid](
                *tensors,
                num_decode_tokens,
                num_tokens,
                swa_cols,
                comp_cols,
                meta,
                num_warps=num_warps,
                num_stages=num_stages,
            )
    return sparse_indices, sparse_topk_lens


__all__ = ["build_flashinfer_mixed_sparse_indices"]
