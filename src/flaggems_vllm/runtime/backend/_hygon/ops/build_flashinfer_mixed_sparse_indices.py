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
    _ACTIVE_DEV_TYPE,
    _pow2_shift,
    _remap_index_inline,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)
_TENSOR_TYPE = torch.Tensor
_INT32 = torch.int32
_BOOL = torch.bool


@libentry()
@triton.jit(
    do_not_specialize=[
        "out_ptr",
        "lens_ptr",
        "swa_ptr",
        "comp_ptr",
        "comp_lens_ptr",
    ]
)
def _hygon_decode_copy_kernel(
    out_ptr,
    lens_ptr,
    swa_ptr,
    comp_ptr,
    comp_lens_ptr,
    META: tl.constexpr,
):
    out_stride: tl.constexpr = META[0]
    swa_stride: tl.constexpr = META[1]
    comp_stride: tl.constexpr = META[2]
    swa_block_size: tl.constexpr = META[3]
    swa_block_span: tl.constexpr = META[4]
    comp_block_size: tl.constexpr = META[5]
    comp_block_span: tl.constexpr = META[6]
    SWA_WIDTH: tl.constexpr = META[7]
    PADDED_TOP_K: tl.constexpr = META[8]
    DECODE_COMP_TOPK: tl.constexpr = META[9]
    HAS_COMP_LENS: tl.constexpr = META[10]
    WIN_BLK: tl.constexpr = META[11]
    TOPK_BLK: tl.constexpr = META[12]
    SWA_SHIFT: tl.constexpr = META[13]
    COMP_SHIFT: tl.constexpr = META[14]
    USE_2D: tl.constexpr = META[15]
    HAS_SWA_REMAP: tl.constexpr = swa_block_span != swa_block_size
    HAS_COMP_REMAP: tl.constexpr = comp_block_span != comp_block_size

    token_idx = tl.program_id(0)
    token_row = token_idx.to(tl.int64)
    out_row = out_ptr + token_row * out_stride

    if USE_2D:
        tile_idx = tl.program_id(1)
        if tile_idx == 0:
            swa_row = swa_ptr + token_row * swa_stride
            for i in range(0, SWA_WIDTH, WIN_BLK):
                w_off = i + tl.arange(0, WIN_BLK)
                w_val = tl.load(swa_row + w_off, mask=w_off < SWA_WIDTH, other=-1)
                if HAS_SWA_REMAP:
                    w_val = _remap_index_inline(
                        w_val, swa_block_size, swa_block_span, SWA_SHIFT
                    )
                tl.store(out_row + w_off, w_val, mask=w_off < SWA_WIDTH)
            comp_len = tl.full((), 0, tl.int32)
            if DECODE_COMP_TOPK > 0:
                if HAS_COMP_LENS:
                    comp_len = tl.load(comp_lens_ptr + token_idx)
                else:
                    comp_len = tl.full((), DECODE_COMP_TOPK, tl.int32)
            tl.store(lens_ptr + token_idx, SWA_WIDTH + comp_len)

        k_off = tile_idx * TOPK_BLK + tl.arange(0, TOPK_BLK)
        c_val = tl.load(
            comp_ptr + token_row * comp_stride + k_off,
            mask=k_off < DECODE_COMP_TOPK,
            other=-1,
        )
        if HAS_COMP_REMAP:
            c_val = _remap_index_inline(
                c_val, comp_block_size, comp_block_span, COMP_SHIFT
            )
        tl.store(out_row + SWA_WIDTH + k_off, c_val, mask=k_off < PADDED_TOP_K)
    else:
        swa_row = swa_ptr + token_row * swa_stride
        for i in range(0, SWA_WIDTH, WIN_BLK):
            w_off = i + tl.arange(0, WIN_BLK)
            w_val = tl.load(swa_row + w_off, mask=w_off < SWA_WIDTH, other=-1)
            if HAS_SWA_REMAP:
                w_val = _remap_index_inline(
                    w_val, swa_block_size, swa_block_span, SWA_SHIFT
                )
            tl.store(out_row + w_off, w_val, mask=w_off < SWA_WIDTH)

        comp_len = tl.zeros((), dtype=tl.int32)
        if PADDED_TOP_K > 0:
            comp_row = comp_ptr + token_row * comp_stride
            for i in range(0, PADDED_TOP_K, TOPK_BLK):
                k_off = i + tl.arange(0, TOPK_BLK)
                c_val = tl.load(
                    comp_row + k_off, mask=k_off < DECODE_COMP_TOPK, other=-1
                )
                if HAS_COMP_REMAP:
                    c_val = _remap_index_inline(
                        c_val, comp_block_size, comp_block_span, COMP_SHIFT
                    )
                tl.store(out_row + SWA_WIDTH + k_off, c_val, mask=k_off < PADDED_TOP_K)
            if DECODE_COMP_TOPK > 0:
                if HAS_COMP_LENS:
                    comp_len = tl.load(comp_lens_ptr + token_idx)
                else:
                    comp_len = tl.full((), DECODE_COMP_TOPK, dtype=tl.int32)
        tl.store(lens_ptr + token_idx, SWA_WIDTH + comp_len)


@libentry()
@triton.jit(
    do_not_specialize=[
        "out_ptr",
        "lens_ptr",
        "swa_ptr",
        "comp_ptr",
        "valid_ptr",
        "req_ptr",
        "comp_tbl_ptr",
        "COMP_COLS",
    ]
)
def _hygon_decode_local_kernel(
    out_ptr,
    lens_ptr,
    swa_ptr,
    comp_ptr,
    valid_ptr,
    req_ptr,
    comp_tbl_ptr,
    COMP_COLS,
    META: tl.constexpr,
):
    out_stride: tl.constexpr = META[0]
    swa_stride: tl.constexpr = META[1]
    comp_stride: tl.constexpr = META[2]
    comp_tbl_stride: tl.constexpr = META[3]
    swa_block_size: tl.constexpr = META[4]
    swa_block_span: tl.constexpr = META[5]
    comp_block_size: tl.constexpr = META[6]
    comp_block_span: tl.constexpr = META[7]
    SWA_WIDTH: tl.constexpr = META[8]
    PADDED_TOP_K: tl.constexpr = META[9]
    DECODE_COMP_TOPK: tl.constexpr = META[10]
    WIN_BLK: tl.constexpr = META[11]
    TOPK_BLK: tl.constexpr = META[12]
    SWA_SHIFT: tl.constexpr = META[13]
    COMP_SHIFT: tl.constexpr = META[14]
    HAS_SWA_REMAP: tl.constexpr = swa_block_span != swa_block_size
    HAS_COMP_REMAP: tl.constexpr = comp_block_span != comp_block_size

    token_idx = tl.program_id(0)
    token_row = token_idx.to(tl.int64)
    out_row = out_ptr + token_row * out_stride
    swa_row = swa_ptr + token_row * swa_stride

    for i in range(0, SWA_WIDTH, WIN_BLK):
        w_off = i + tl.arange(0, WIN_BLK)
        w_val = tl.load(swa_row + w_off, mask=w_off < SWA_WIDTH, other=-1)
        if HAS_SWA_REMAP:
            w_val = _remap_index_inline(
                w_val, swa_block_size, swa_block_span, SWA_SHIFT
            )
        tl.store(out_row + w_off, w_val, mask=w_off < SWA_WIDTH)

    token_valid = tl.load(valid_ptr + token_idx)
    req_idx = tl.load(req_ptr + token_idx)
    comp_tbl_row = comp_tbl_ptr + req_idx.to(tl.int64) * comp_tbl_stride
    comp_row = comp_ptr + token_row * comp_stride

    acc_valid = tl.zeros((TOPK_BLK,), dtype=tl.int32)
    for i in range(0, PADDED_TOP_K, TOPK_BLK):
        k_off = i + tl.arange(0, TOPK_BLK)
        mask = k_off < PADDED_TOP_K
        vals = tl.load(comp_row + k_off, mask=k_off < DECODE_COMP_TOPK, other=-1)
        is_valid = vals >= 0
        safe_vals = tl.maximum(vals, 0)
        if COMP_SHIFT >= 0:
            blk_idx = safe_vals >> COMP_SHIFT
            blk_off = safe_vals & (comp_block_size - 1)
        else:
            blk_idx = safe_vals // comp_block_size
            blk_off = safe_vals % comp_block_size
        in_comp = is_valid & (blk_idx < COMP_COLS)
        blk_num = tl.load(comp_tbl_row + blk_idx, mask=mask & in_comp, other=-1)
        mapped = tl.where(
            in_comp & (blk_num >= 0),
            blk_num * comp_block_size + blk_off,
            -1,
        )
        if HAS_COMP_REMAP:
            mapped = _remap_index_inline(
                mapped, comp_block_size, comp_block_span, COMP_SHIFT
            )
        acc_valid += is_valid.to(tl.int32)
        tl.store(out_row + SWA_WIDTH + k_off, mapped, mask=mask)

    total_valid = tl.sum(acc_valid, axis=0)
    comp_len = tl.where(token_valid, total_valid, 0)
    tl.store(lens_ptr + token_idx, SWA_WIDTH + comp_len)


@libentry()
@triton.jit(
    do_not_specialize=[
        "out_ptr",
        "lens_ptr",
        "prefill_ptr",
        "q_start_ptr",
        "seq_lens_ptr",
        "req_ptr",
        "swa_tbl_ptr",
        "comp_tbl_ptr",
        "SWA_COLS",
        "COMP_COLS",
    ]
)
def _hygon_prefill_kernel(
    out_ptr,
    lens_ptr,
    prefill_ptr,
    q_start_ptr,
    seq_lens_ptr,
    req_ptr,
    swa_tbl_ptr,
    comp_tbl_ptr,
    SWA_COLS,
    COMP_COLS,
    META: tl.constexpr,
):
    out_stride: tl.constexpr = META[0]
    prefill_stride: tl.constexpr = META[1]
    swa_tbl_stride: tl.constexpr = META[2]
    swa_block_size: tl.constexpr = META[3]
    swa_block_span: tl.constexpr = META[4]
    comp_tbl_stride: tl.constexpr = META[5]
    comp_block_size: tl.constexpr = META[6]
    comp_block_span: tl.constexpr = META[7]
    WINDOW_SIZE: tl.constexpr = META[8]
    SWA_WIDTH: tl.constexpr = META[9]
    COMPRESS_RATIO: tl.constexpr = META[10]
    TOP_K: tl.constexpr = META[11]
    PADDED_TOP_K: tl.constexpr = META[12]
    PREFILL_K_COLS: tl.constexpr = META[13]
    WIN_BLK: tl.constexpr = META[14]
    TOPK_BLK: tl.constexpr = META[15]
    SWA_SHIFT: tl.constexpr = META[16]
    COMP_SHIFT: tl.constexpr = META[17]
    RATIO_SHIFT: tl.constexpr = META[18]
    USE_2D: tl.constexpr = META[19]
    HAS_SWA_REMAP: tl.constexpr = swa_block_span != swa_block_size
    HAS_COMP_REMAP: tl.constexpr = comp_block_span != comp_block_size

    token_idx = tl.program_id(0)
    token_row = token_idx.to(tl.int64)
    out_row = out_ptr + token_row * out_stride
    req_idx = tl.load(req_ptr + token_idx)
    req_row = req_idx.to(tl.int64)
    q_start = tl.load(q_start_ptr + req_idx)
    q_end = tl.load(q_start_ptr + req_idx + 1)
    seq_len = tl.load(seq_lens_ptr + req_idx)
    pos = seq_len - (q_end - q_start) + token_idx - q_start

    if RATIO_SHIFT >= 0:
        topk_len = tl.minimum((pos + 1) >> RATIO_SHIFT, TOP_K)
    else:
        topk_len = tl.minimum((pos + 1) // COMPRESS_RATIO, TOP_K)

    if USE_2D:
        tile_idx = tl.program_id(1)
        if tile_idx == 0:
            swa_len = tl.minimum(pos + 1, WINDOW_SIZE)
            swa_start = pos - swa_len + 1
            swa_row = swa_tbl_ptr + req_row * swa_tbl_stride
            for i in range(0, SWA_WIDTH, WIN_BLK):
                w_off = i + tl.arange(0, WIN_BLK)
                w_mask = w_off < SWA_WIDTH
                pos_off = tl.maximum(swa_start + w_off, 0)
                if SWA_SHIFT >= 0:
                    s_bi = pos_off >> SWA_SHIFT
                    s_bo = pos_off & (swa_block_size - 1)
                else:
                    s_bi = pos_off // swa_block_size
                    s_bo = pos_off % swa_block_size
                in_swa = (w_off < swa_len) & (s_bi < SWA_COLS)
                s_blk = tl.load(swa_row + s_bi, mask=w_mask & in_swa, other=-1)
                slot = tl.where(
                    in_swa & (s_blk >= 0), s_blk * swa_block_size + s_bo, -1
                )
                if HAS_SWA_REMAP:
                    slot = _remap_index_inline(
                        slot, swa_block_size, swa_block_span, SWA_SHIFT
                    )
                tl.store(out_row + w_off, slot, mask=w_mask)
            tl.store(lens_ptr + token_idx, SWA_WIDTH + topk_len)

        k_off = tile_idx * TOPK_BLK + tl.arange(0, TOPK_BLK)
        k_mask = k_off < PADDED_TOP_K
        local = tl.load(
            prefill_ptr + token_row * prefill_stride + k_off,
            mask=(k_off < PREFILL_K_COLS) & (k_off < topk_len),
            other=-1,
        )
        valid = local >= 0
        safe_l = tl.maximum(local, 0)
        if COMP_SHIFT >= 0:
            c_bi = safe_l >> COMP_SHIFT
            c_bo = safe_l & (comp_block_size - 1)
        else:
            c_bi = safe_l // comp_block_size
            c_bo = safe_l % comp_block_size
        in_comp = (k_off < topk_len) & valid & (c_bi < COMP_COLS)
        c_blk = tl.load(
            comp_tbl_ptr + req_row * comp_tbl_stride + c_bi,
            mask=k_mask & in_comp,
            other=-1,
        )
        c_slot = tl.where(in_comp & (c_blk >= 0), c_blk * comp_block_size + c_bo, -1)
        if HAS_COMP_REMAP:
            c_slot = _remap_index_inline(
                c_slot, comp_block_size, comp_block_span, COMP_SHIFT
            )
        tl.store(out_row + SWA_WIDTH + k_off, c_slot, mask=k_mask)
    else:
        swa_len = tl.minimum(pos + 1, WINDOW_SIZE)
        swa_start = pos - swa_len + 1
        swa_row = swa_tbl_ptr + req_row * swa_tbl_stride
        for i in range(0, SWA_WIDTH, WIN_BLK):
            w_off = i + tl.arange(0, WIN_BLK)
            w_mask = w_off < SWA_WIDTH
            pos_off = tl.maximum(swa_start + w_off, 0)
            if SWA_SHIFT >= 0:
                s_bi = pos_off >> SWA_SHIFT
                s_bo = pos_off & (swa_block_size - 1)
            else:
                s_bi = pos_off // swa_block_size
                s_bo = pos_off % swa_block_size
            in_swa = (w_off < swa_len) & (s_bi < SWA_COLS)
            s_blk = tl.load(swa_row + s_bi, mask=w_mask & in_swa, other=-1)
            slot = tl.where(in_swa & (s_blk >= 0), s_blk * swa_block_size + s_bo, -1)
            if HAS_SWA_REMAP:
                slot = _remap_index_inline(
                    slot, swa_block_size, swa_block_span, SWA_SHIFT
                )
            tl.store(out_row + w_off, slot, mask=w_mask)

        if PADDED_TOP_K > 0:
            prefill_row = prefill_ptr + token_row * prefill_stride
            comp_row = comp_tbl_ptr + req_row * comp_tbl_stride
            for i in range(0, PADDED_TOP_K, TOPK_BLK):
                k_off = i + tl.arange(0, TOPK_BLK)
                k_mask = k_off < PADDED_TOP_K
                local = tl.load(
                    prefill_row + k_off,
                    mask=(k_off < PREFILL_K_COLS) & (k_off < topk_len),
                    other=-1,
                )
                valid = local >= 0
                safe_l = tl.maximum(local, 0)
                if COMP_SHIFT >= 0:
                    c_bi = safe_l >> COMP_SHIFT
                    c_bo = safe_l & (comp_block_size - 1)
                else:
                    c_bi = safe_l // comp_block_size
                    c_bo = safe_l % comp_block_size
                in_comp = (k_off < topk_len) & valid & (c_bi < COMP_COLS)
                c_blk = tl.load(comp_row + c_bi, mask=k_mask & in_comp, other=-1)
                c_slot = tl.where(
                    in_comp & (c_blk >= 0), c_blk * comp_block_size + c_bo, -1
                )
                if HAS_COMP_REMAP:
                    c_slot = _remap_index_inline(
                        c_slot, comp_block_size, comp_block_span, COMP_SHIFT
                    )
                tl.store(out_row + SWA_WIDTH + k_off, c_slot, mask=k_mask)
        tl.store(lens_ptr + token_idx, SWA_WIDTH + topk_len)


@libentry()
@triton.jit(
    do_not_specialize=[
        "sparse_indices_ptr",
        "sparse_topk_lens_ptr",
        "decode_swa_indices_ptr",
        "decode_compressed_indices_ptr",
        "decode_compressed_topk_lens_ptr",
        "decode_is_valid_token_ptr",
        "prefill_topk_indices_ptr",
        "left_visible_ptr",
        "right_visible_ptr",
        "query_start_loc_ptr",
        "seq_lens_ptr",
        "token_to_req_indices_ptr",
        "swa_block_table_ptr",
        "compressed_block_table_ptr",
        "NUM_DECODE_TOKENS",
        "num_tokens",
        "SWA_COLS",
        "COMP_COLS",
    ]
)
def _hygon_general_1d_kernel(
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
            values = tl.load(decode_swa_row_ptr + src, mask=src_mask, other=-1)
            if HAS_SWA_REMAP:
                values = _remap_index_inline(
                    values, swa_block_size, swa_block_span, SWA_SHIFT
                )
            tl.store(out_row_ptr + offset, values, mask=mask)

        compressed_len = tl.zeros((), dtype=tl.int32)
        if DECODE_COMPRESSED_TOPK > 0 and DECODE_COMPRESSED_INDICES_ARE_LOCAL:
            token_valid = tl.load(decode_is_valid_token_ptr + token_idx)
            req_idx_c = tl.load(token_to_req_indices_ptr + token_idx)
            comp_row_ptr = (
                compressed_block_table_ptr
                + req_idx_c.to(tl.int64) * compressed_block_table_stride
            )
            acc_v = tl.zeros((TOPK_BLOCK_SIZE,), dtype=tl.int32)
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
                    comp_row_ptr + block_indices, mask=mask & in_comp, other=-1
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
                acc_v += is_valid.to(tl.int32)
                tl.store(out_row_ptr + compressed_start + offset, mapped, mask=mask)
            compressed_len = tl.where(token_valid, tl.sum(acc_v, axis=0), 0)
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
                tl.store(out_row_ptr + compressed_start + offset, values, mask=mask)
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
            swa_row_ptr + block_indices, mask=mask & in_swa, other=-1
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
        tl.store(out_row_ptr + offset, slot_ids, mask=mask)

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
            comp_row_ptr + block_indices, mask=mask & in_comp_p, other=-1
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
        tl.store(out_row_ptr + SWA_TOTAL_WIDTH + offset, slot_ids, mask=mask)

    tl.store(sparse_topk_lens_ptr + token_idx, SWA_TOTAL_WIDTH + topk_len)


@lru_cache(maxsize=1)
def _hygon_tuned_policies() -> Tuple[
    Dict[str, Tuple[int, int, int]],
    Dict[str, Tuple[int, int, int]],
]:
    opt_policies: Dict[str, Tuple[int, int, int]] = {
        "opt_decode_swa": (128, 1, 1),
        "opt_decode_global": (256, 2, 1),
        "opt_decode_local_small_b16": (512, 2, 1),
        "opt_decode_local_small": (512, 2, 1),
        "opt_decode_noncausal": (256, 2, 1),
        "opt_decode_local_wide": (1024, 4, 1),
        "opt_prefill_swa": (128, 1, 1),
        "opt_mixed_swa": (256, 2, 1),
        "opt_prefill_1m": (1024, 4, 1),
        "opt_prefill_wide": (1024, 4, 1),
        "opt_prefill_local": (512, 2, 1),
        "opt_default": (256, 2, 1),
    }
    tiled_policies: Dict[str, Tuple[int, int, int]] = {
        "tiled_decode_wide": (1024, 4, 1),
        "tiled_prefill_wide": (1024, 4, 1),
    }
    for profile in tuple(tiled_policies):
        cfgs = (
            runtime.get_tuned_config(f"build_flashinfer_mixed_sparse_indices_{profile}")
            or []
        )
        if cfgs:
            cfg = cfgs[0]
            tiled_policies[profile] = (
                int(cfg.kwargs.get("BLOCK_K", 1024)),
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
            tbs = int(cfg.kwargs.get("TOPK_BLOCK_SIZE", opt_policies[profile][0]))
            opt_policies[profile] = (tbs, int(cfg.num_warps), int(cfg.num_stages))
    return opt_policies, tiled_policies


def _check_int_slow(name: str, value, minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _validate_hygon_fast(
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
    decode_compressed_indices_are_local: bool,
    decode_is_valid_token: Optional[torch.Tensor],
    swa_block_span: Optional[int],
    compressed_block_span: Optional[int],
    prefill_left_visible: Optional[torch.Tensor],
    prefill_right_visible: Optional[torch.Tensor],
    max_image_tokens: int,
    num_rows: Optional[int],
) -> None:
    if type(window_size) is not int or window_size < 0:
        _check_int_slow("window_size", window_size, 0)
    if type(topk) is not int or topk < 0:
        _check_int_slow("topk", topk, 0)
    if type(swa_block_size) is not int or swa_block_size < 1:
        _check_int_slow("swa_block_size", swa_block_size, 1)
    if type(compressed_block_size) is not int or compressed_block_size < 1:
        _check_int_slow("compressed_block_size", compressed_block_size, 1)
    if type(compress_ratio) is not int or compress_ratio < 1:
        _check_int_slow("compress_ratio", compress_ratio, 1)
    if type(max_image_tokens) is not int or max_image_tokens < 0:
        _check_int_slow("max_image_tokens", max_image_tokens, 0)
    if swa_block_span is not None and (
        type(swa_block_span) is not int or swa_block_span < 1
    ):
        _check_int_slow("swa_block_span", swa_block_span, 1)
    if compressed_block_span is not None and (
        type(compressed_block_span) is not int or compressed_block_span < 1
    ):
        _check_int_slow("compressed_block_span", compressed_block_span, 1)

    if not isinstance(decode_swa_indices, _TENSOR_TYPE):
        raise TypeError("decode_swa_indices must be a tensor")
    dev = decode_swa_indices.device
    if dev.type == "cpu" or dev.type != _ACTIVE_DEV_TYPE:
        raise NotImplementedError("mixed sparse indices require the active accelerator")

    if (
        decode_swa_indices.dtype is not _INT32
        or not isinstance(prefill_topk_indices, _TENSOR_TYPE)
        or prefill_topk_indices.dtype is not _INT32
        or not isinstance(query_start_loc, _TENSOR_TYPE)
        or query_start_loc.dtype is not _INT32
        or not isinstance(seq_lens, _TENSOR_TYPE)
        or seq_lens.dtype is not _INT32
        or not isinstance(token_to_req_indices, _TENSOR_TYPE)
        or token_to_req_indices.dtype is not _INT32
        or not isinstance(swa_block_table, _TENSOR_TYPE)
        or swa_block_table.dtype is not _INT32
    ):
        for nm, t in (
            ("decode_swa_indices", decode_swa_indices),
            ("prefill_topk_indices", prefill_topk_indices),
            ("query_start_loc", query_start_loc),
            ("seq_lens", seq_lens),
            ("token_to_req_indices", token_to_req_indices),
            ("swa_block_table", swa_block_table),
        ):
            if not isinstance(t, _TENSOR_TYPE) or t.dtype is not _INT32:
                raise TypeError(f"{nm} must be a {_INT32} tensor")

    if (
        decode_swa_indices.ndim != 2
        or prefill_topk_indices.ndim != 2
        or query_start_loc.ndim != 1
        or seq_lens.ndim != 1
        or token_to_req_indices.ndim != 1
        or swa_block_table.ndim != 2
    ):
        for nm, t, rk in (
            ("decode_swa_indices", decode_swa_indices, 2),
            ("prefill_topk_indices", prefill_topk_indices, 2),
            ("query_start_loc", query_start_loc, 1),
            ("seq_lens", seq_lens, 1),
            ("token_to_req_indices", token_to_req_indices, 1),
            ("swa_block_table", swa_block_table, 2),
        ):
            if t.ndim != rk:
                raise ValueError(f"{nm} must have rank {rk}")

    if (
        prefill_topk_indices.device != dev
        or query_start_loc.device != dev
        or seq_lens.device != dev
        or token_to_req_indices.device != dev
        or swa_block_table.device != dev
    ):
        raise ValueError(f"all tensors must be on {dev}")

    d_rows, d_w = decode_swa_indices.shape
    p_rows, p_k = prefill_topk_indices.shape
    q_len = query_start_loc.shape[0]
    num_reqs = seq_lens.shape[0]
    t_len = token_to_req_indices.shape[0]
    s_rows, s_cols = swa_block_table.shape

    if (
        (d_w > 1 and decode_swa_indices.stride(-1) != 1)
        or (p_k > 1 and prefill_topk_indices.stride(-1) != 1)
        or (q_len > 1 and query_start_loc.stride(-1) != 1)
        or (num_reqs > 1 and seq_lens.stride(-1) != 1)
        or (t_len > 1 and token_to_req_indices.stride(-1) != 1)
        or (s_cols > 1 and swa_block_table.stride(-1) != 1)
    ):
        raise NotImplementedError("tensors must have unit stride in last dimension")

    num_tokens = d_rows + p_rows
    if d_w < window_size:
        raise ValueError("decode_swa_indices width must be >= window_size")
    if num_rows is not None and (type(num_rows) is not int or num_rows < num_tokens):
        _check_int_slow("num_rows", num_rows, num_tokens)
    if q_len != num_reqs + 1:
        raise ValueError("query_start_loc must contain num_reqs + 1 entries")
    if t_len < num_tokens or (num_tokens and not num_reqs):
        raise ValueError("request metadata does not cover every token")
    if s_rows < num_reqs:
        raise ValueError("swa_block_table must cover every request")

    if compressed_block_table is not None:
        if (
            not isinstance(compressed_block_table, _TENSOR_TYPE)
            or compressed_block_table.dtype is not _INT32
        ):
            raise TypeError(f"compressed_block_table must be a {_INT32} tensor")
        if compressed_block_table.ndim != 2 or compressed_block_table.device != dev:
            raise ValueError("compressed_block_table invalid rank or device")
        if (
            compressed_block_table.shape[1] > 1
            and compressed_block_table.stride(-1) != 1
        ):
            raise NotImplementedError("compressed_block_table must have unit stride")
        if compressed_block_table.shape[0] < num_reqs:
            raise ValueError("compressed_block_table must cover every request")

    if decode_compressed_topk_lens is not None:
        if (
            not isinstance(decode_compressed_topk_lens, _TENSOR_TYPE)
            or decode_compressed_topk_lens.dtype is not _INT32
        ):
            raise TypeError(f"decode_compressed_topk_lens must be a {_INT32} tensor")
        if (
            decode_compressed_topk_lens.ndim != 1
            or decode_compressed_topk_lens.device != dev
        ):
            raise ValueError("decode_compressed_topk_lens invalid rank or device")
        if (
            decode_compressed_topk_lens.shape[0] > 1
            and decode_compressed_topk_lens.stride(-1) != 1
        ):
            raise NotImplementedError("decode_compressed_topk_lens unit stride")
        if decode_compressed_topk_lens.shape[0] < d_rows:
            raise ValueError("decode_compressed_topk_lens must cover decode tokens")

    if decode_compressed_indices is not None:
        if (
            not isinstance(decode_compressed_indices, _TENSOR_TYPE)
            or decode_compressed_indices.dtype is not _INT32
        ):
            raise TypeError(f"decode_compressed_indices must be a {_INT32} tensor")
        if (
            decode_compressed_indices.ndim != 2
            or decode_compressed_indices.device != dev
        ):
            raise ValueError("decode_compressed_indices invalid rank or device")
        if (
            decode_compressed_indices.shape[1] > 1
            and decode_compressed_indices.stride(-1) != 1
        ):
            raise NotImplementedError("decode_compressed_indices unit stride")
        if decode_compressed_indices.shape[0] != d_rows:
            raise ValueError(
                "decode_compressed_indices must have num_decode_tokens rows"
            )
        if decode_compressed_indices.shape[1] and decode_compressed_indices_are_local:
            if (
                not isinstance(decode_is_valid_token, _TENSOR_TYPE)
                or decode_is_valid_token.dtype is not _BOOL
            ):
                raise TypeError(f"decode_is_valid_token must be a {_BOOL} tensor")
            if decode_is_valid_token.ndim != 1 or decode_is_valid_token.device != dev:
                raise ValueError("decode_is_valid_token invalid rank or device")
            if (
                decode_is_valid_token.shape[0] > 1
                and decode_is_valid_token.stride(-1) != 1
            ):
                raise NotImplementedError("decode_is_valid_token unit stride")
            if decode_is_valid_token.shape[0] < d_rows:
                raise ValueError("decode_is_valid_token must cover decode tokens")

    if (prefill_left_visible is None) != (prefill_right_visible is None):
        raise ValueError(
            "prefill_left_visible and prefill_right_visible must both be "
            "provided or both be None"
        )
    if prefill_left_visible is not None:
        for nm, t in (
            ("prefill_left_visible", prefill_left_visible),
            ("prefill_right_visible", prefill_right_visible),
        ):
            if not isinstance(t, _TENSOR_TYPE) or t.dtype is not _INT32:
                raise TypeError(f"{nm} must be a {_INT32} tensor")
            if t.ndim != 1 or t.device != dev:
                raise ValueError(f"{nm} invalid rank or device")
            if t.shape[0] > 1 and t.stride(-1) != 1:
                raise NotImplementedError(f"{nm} unit stride")
            if t.shape[0] < num_tokens:
                raise ValueError("prefill visibility tensors must cover num_tokens")


@lru_cache(maxsize=256)
def _resolve_hygon_plan(
    mode: int,
    num_tokens_bucket: int,
    swa_index_width: int,
    image_width: int,
    window_size: int,
    swa_block_size: int,
    swa_span: int,
    comp_block_size: int,
    comp_span: int,
    compress_ratio: int,
    topk: int,
    padded_topk: int,
    prefill_k_cols: int,
    decode_comp_topk: int,
    decode_local: bool,
    valid_is_bool: bool,
    has_comp_lens: bool,
    out_s0: int,
    d_swa_s0: int,
    d_comp_s0: int,
    p_topk_s0: int,
    s_tbl_s0: int,
    c_tbl_s0: int,
):
    opt_policies, tiled_policies = _hygon_tuned_policies()
    swa_total_width = swa_index_width + image_width
    noncausal = swa_index_width > window_size
    swa_shift = _pow2_shift(swa_block_size)
    comp_shift = _pow2_shift(comp_block_size)
    ratio_shift = _pow2_shift(compress_ratio)

    # Fast path 1: pure causal decode without local table remap
    if mode == 1 and not valid_is_bool and not noncausal and image_width == 0:
        if padded_topk >= 2048 and swa_total_width <= 1024:
            bk, nw, ns = tiled_policies["tiled_decode_wide"]
            win_blk = triton.next_power_of_2(max(min(swa_total_width, 256), 1))
            meta = (
                out_s0,
                d_swa_s0,
                d_comp_s0,
                swa_block_size,
                swa_span,
                comp_block_size,
                comp_span,
                swa_index_width,
                padded_topk,
                decode_comp_topk,
                has_comp_lens,
                win_blk,
                bk,
                swa_shift,
                comp_shift,
                True,
            )
            return 1, True, bk, nw, ns, meta
        if padded_topk == 0:
            tbs, nw, ns = opt_policies["opt_decode_swa"]
        elif padded_topk <= 256:
            tbs, nw, ns = opt_policies["opt_decode_global"]
        else:
            tbs, nw, ns = (512, 4, 1)
        full_tbs = max(triton.next_power_of_2(max(padded_topk, 1)), 32)
        topk_blk = min(full_tbs, max(tbs, 256)) if padded_topk > 0 else 32
        win_blk = triton.next_power_of_2(max(swa_index_width, 1))
        meta = (
            out_s0,
            d_swa_s0,
            d_comp_s0,
            swa_block_size,
            swa_span,
            comp_block_size,
            comp_span,
            swa_index_width,
            padded_topk,
            decode_comp_topk,
            has_comp_lens,
            win_blk,
            topk_blk,
            swa_shift,
            comp_shift,
            False,
        )
        return 1, False, topk_blk, nw, ns, meta

    # Fast path 2: pure causal decode WITH local table remap (c4_decode*)
    if mode == 1 and valid_is_bool and not noncausal and image_width == 0:
        if padded_topk <= 512:
            tbs, nw, ns = (
                opt_policies["opt_decode_local_small_b16"]
                if num_tokens_bucket == 0
                else opt_policies["opt_decode_local_small"]
            )
        else:
            tbs, nw, ns = opt_policies["opt_decode_local_wide"]
        full_tbs = max(triton.next_power_of_2(max(padded_topk, 1)), 32)
        topk_blk = min(full_tbs, tbs)
        win_blk = triton.next_power_of_2(max(swa_index_width, 1))
        meta = (
            out_s0,
            d_swa_s0,
            d_comp_s0,
            c_tbl_s0,
            swa_block_size,
            swa_span,
            comp_block_size,
            comp_span,
            swa_index_width,
            padded_topk,
            decode_comp_topk,
            win_blk,
            topk_blk,
            swa_shift,
            comp_shift,
        )
        return 2, False, topk_blk, nw, ns, meta

    # Fast path 3: pure prefill without vision spans
    if mode == 0 and image_width == 0:
        if padded_topk >= 2048 and swa_total_width <= 1024:
            bk, nw, ns = tiled_policies["tiled_prefill_wide"]
            win_blk = triton.next_power_of_2(max(min(swa_total_width, 256), 1))
            meta = (
                out_s0,
                p_topk_s0,
                s_tbl_s0,
                swa_block_size,
                swa_span,
                c_tbl_s0,
                comp_block_size,
                comp_span,
                window_size,
                swa_index_width,
                compress_ratio,
                topk,
                padded_topk,
                prefill_k_cols,
                win_blk,
                bk,
                swa_shift,
                comp_shift,
                ratio_shift,
                True,
            )
            return 3, True, bk, nw, ns, meta
        if padded_topk == 0:
            tbs, nw, ns = opt_policies["opt_prefill_swa"]
        elif padded_topk <= 256:
            tbs, nw, ns = opt_policies["opt_default"]
        elif padded_topk <= 512:
            tbs, nw, ns = opt_policies["opt_prefill_local"]
        else:
            tbs, nw, ns = opt_policies["opt_prefill_wide"]
        full_tbs = max(triton.next_power_of_2(max(padded_topk, 1)), 32)
        topk_blk = min(full_tbs, tbs) if padded_topk > 0 else 32
        win_blk = triton.next_power_of_2(max(swa_index_width, 1))
        meta = (
            out_s0,
            p_topk_s0,
            s_tbl_s0,
            swa_block_size,
            swa_span,
            c_tbl_s0,
            comp_block_size,
            comp_span,
            window_size,
            swa_index_width,
            compress_ratio,
            topk,
            padded_topk,
            prefill_k_cols,
            win_blk,
            topk_blk,
            swa_shift,
            comp_shift,
            ratio_shift,
            False,
        )
        return 3, False, topk_blk, nw, ns, meta

    # General fallback (mixed mode=2, noncausal decode, vision spans)
    if padded_topk == 0:
        tbs, nw, ns = opt_policies["opt_mixed_swa"]
    elif padded_topk >= 1024:
        tbs, nw, ns = (512, 4, 1)
    elif padded_topk >= 512:
        tbs, nw, ns = (512, 2, 1)
    else:
        tbs, nw, ns = (256, 2, 1)
    full_tbs = max(triton.next_power_of_2(max(padded_topk, 1)), 32)
    topk_blk = min(full_tbs, tbs) if padded_topk > 0 else 32
    win_blk = triton.next_power_of_2(max(swa_total_width, 1))
    if max(win_blk, topk_blk) >= 1024 and nw < 4:
        nw = 4
    meta = (
        out_s0,
        d_swa_s0,
        d_comp_s0,
        p_topk_s0,
        s_tbl_s0,
        swa_block_size,
        swa_span,
        c_tbl_s0,
        comp_block_size,
        comp_span,
        window_size,
        swa_index_width,
        image_width,
        compress_ratio,
        topk,
        padded_topk,
        prefill_k_cols,
        decode_comp_topk,
        decode_local,
        has_comp_lens,
        win_blk,
        topk_blk,
        mode,
        swa_shift,
        comp_shift,
        ratio_shift,
        nw,
        ns,
    )
    return 0, False, topk_blk, nw, ns, meta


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
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("GEMS_HYGON BUILD_FLASHINFER_MIXED_SPARSE_INDICES")
    _validate_hygon_fast(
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
    num_decode_tokens, swa_index_width = decode_swa_indices.shape
    num_prefill_tokens, prefill_k_cols = prefill_topk_indices.shape
    num_tokens = num_decode_tokens + num_prefill_tokens
    out_rows = num_tokens if num_rows is None else num_rows

    has_image = prefill_left_visible is not None
    image_width = max_image_tokens if has_image else 0
    swa_total_width = swa_index_width + image_width

    if decode_compressed_indices is None:
        decode_compressed_topk = 0
        decode_compressed_indices = prefill_topk_indices
    else:
        decode_compressed_topk = decode_compressed_indices.shape[1]

    decode_local = bool(decode_compressed_indices_are_local)
    valid_is_bool = bool(decode_compressed_topk > 0 and decode_local)
    if not valid_is_bool:
        decode_is_valid_token = token_to_req_indices

    if compressed_block_table is None:
        compressed_block_table = swa_block_table
    has_comp_lens = decode_compressed_topk_lens is not None
    if not has_comp_lens:
        decode_compressed_topk_lens = token_to_req_indices

    padded_topk = max(topk, decode_compressed_topk)
    padded_topk = (padded_topk + 3) // 4 * 4
    out_cols = swa_total_width + padded_topk
    sparse_indices = torch.empty((out_rows, out_cols), dtype=_INT32, device=dev)
    sparse_topk_lens = torch.empty(out_rows, dtype=_INT32, device=dev)
    if num_tokens == 0:
        return sparse_indices, sparse_topk_lens

    swa_span = swa_block_size if swa_block_span is None else swa_block_span
    comp_span = (
        compressed_block_size
        if compressed_block_span is None
        else compressed_block_span
    )
    mode = 0 if num_decode_tokens == 0 else (1 if num_prefill_tokens == 0 else 2)
    tok_bucket = 0 if num_tokens <= 16 else 1

    kind, use_2d, blk_sz, num_warps, num_stages, meta = _resolve_hygon_plan(
        mode,
        tok_bucket,
        swa_index_width,
        image_width,
        window_size,
        swa_block_size,
        swa_span,
        compressed_block_size,
        comp_span,
        compress_ratio,
        topk,
        padded_topk,
        prefill_k_cols,
        decode_compressed_topk,
        decode_local,
        valid_is_bool,
        has_comp_lens,
        sparse_indices.stride(0),
        decode_swa_indices.stride(0),
        decode_compressed_indices.stride(0),
        prefill_topk_indices.stride(0),
        swa_block_table.stride(0),
        compressed_block_table.stride(0),
    )

    grid = (
        (num_tokens, (padded_topk + blk_sz - 1) // blk_sz) if use_2d else (num_tokens,)
    )

    need_ctx = dev.index is not None and dev.index != torch_device_fn.current_device()
    if need_ctx:
        ctx = torch_device_fn.device(dev)
        ctx.__enter__()
    try:
        if kind == 1:
            _hygon_decode_copy_kernel[grid](
                sparse_indices,
                sparse_topk_lens,
                decode_swa_indices,
                decode_compressed_indices,
                decode_compressed_topk_lens,
                meta,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        elif kind == 2:
            _hygon_decode_local_kernel[grid](
                sparse_indices,
                sparse_topk_lens,
                decode_swa_indices,
                decode_compressed_indices,
                decode_is_valid_token,
                token_to_req_indices,
                compressed_block_table,
                compressed_block_table.shape[1],
                meta,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        elif kind == 3:
            _hygon_prefill_kernel[grid](
                sparse_indices,
                sparse_topk_lens,
                prefill_topk_indices,
                query_start_loc,
                seq_lens,
                token_to_req_indices,
                swa_block_table,
                compressed_block_table,
                swa_block_table.shape[1],
                compressed_block_table.shape[1],
                meta,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        else:
            left_vis = prefill_left_visible if has_image else token_to_req_indices
            right_vis = prefill_right_visible if has_image else token_to_req_indices
            _hygon_general_1d_kernel[grid](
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
                num_decode_tokens,
                num_tokens,
                swa_block_table.shape[1],
                compressed_block_table.shape[1],
                meta,
                num_warps=num_warps,
                num_stages=num_stages,
            )
    finally:
        if need_ctx:
            ctx.__exit__(None, None, None)

    return sparse_indices, sparse_topk_lens


__all__ = ["build_flashinfer_mixed_sparse_indices"]
