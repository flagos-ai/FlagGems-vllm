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
from typing import Any, Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

_MAX_INT32 = 0x7FFFFFFF
_ACTIVE_DEV_TYPE = runtime.device.name


@triton.jit
def _remap_index_inline(
    values,
    block_size: tl.constexpr,
    block_span: tl.constexpr,
    shift: tl.constexpr,
):
    is_valid = values >= 0
    safe_vals = tl.maximum(values, 0)
    if shift >= 0:
        blk = safe_vals >> shift
        off = safe_vals & (block_size - 1)
    else:
        blk = safe_vals // block_size
        off = safe_vals % block_size
    return tl.where(is_valid, blk * block_span + off, -1)


@libentry()
@triton.jit(
    do_not_specialize=["NUM_DECODE_TOKENS", "num_tokens", "SWA_COLS", "COMP_COLS"]
)
def _mixed_sparse_1d_kernel(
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


@libentry()
@triton.jit(
    do_not_specialize=["NUM_DECODE_TOKENS", "num_tokens", "SWA_COLS", "COMP_COLS"]
)
def _mixed_sparse_2d_kernel(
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


def _pow2_shift(x: int) -> int:
    return (x.bit_length() - 1) if (x > 0 and (x & (x - 1)) == 0) else -1


def _check_tensor(
    name: str,
    tensor: Any,
    ndim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if tensor.ndim != ndim:
        raise ValueError(f"{name} must have rank {ndim}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}")
    if tensor.shape[-1] > 1 and tensor.stride(-1) != 1:
        raise NotImplementedError(f"{name} must have unit stride in its last dimension")


def _check_int(name: str, value: Any, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")


def _validate_inputs(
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
    _check_int("window_size", window_size, 0)
    _check_int("topk", topk, 0)
    _check_int("swa_block_size", swa_block_size, 1)
    _check_int("compressed_block_size", compressed_block_size, 1)
    _check_int("compress_ratio", compress_ratio, 1)
    _check_int("max_image_tokens", max_image_tokens, 0)
    if swa_block_span is not None:
        _check_int("swa_block_span", swa_block_span, 1)
    if compressed_block_span is not None:
        _check_int("compressed_block_span", compressed_block_span, 1)

    if not isinstance(decode_swa_indices, torch.Tensor):
        raise TypeError("decode_swa_indices must be a tensor")
    device = decode_swa_indices.device
    if device.type == "cpu" or device.type != _ACTIVE_DEV_TYPE:
        raise NotImplementedError("mixed sparse indices require the active accelerator")

    for name, tensor, ndim in (
        ("decode_swa_indices", decode_swa_indices, 2),
        ("prefill_topk_indices", prefill_topk_indices, 2),
        ("query_start_loc", query_start_loc, 1),
        ("seq_lens", seq_lens, 1),
        ("token_to_req_indices", token_to_req_indices, 1),
        ("swa_block_table", swa_block_table, 2),
    ):
        _check_tensor(name, tensor, ndim, torch.int32, device)

    num_decode = decode_swa_indices.shape[0]
    num_tokens = num_decode + prefill_topk_indices.shape[0]
    num_reqs = seq_lens.numel()
    if decode_swa_indices.shape[1] < window_size:
        raise ValueError("decode_swa_indices width must be >= window_size")
    if num_rows is not None:
        _check_int("num_rows", num_rows, num_tokens)
    if query_start_loc.numel() != num_reqs + 1:
        raise ValueError("query_start_loc must contain num_reqs + 1 entries")
    if token_to_req_indices.numel() < num_tokens or (num_tokens and not num_reqs):
        raise ValueError("request metadata does not cover every token")
    if swa_block_table.shape[0] < num_reqs:
        raise ValueError("swa_block_table must cover every request")
    if compressed_block_table is not None:
        _check_tensor(
            "compressed_block_table", compressed_block_table, 2, torch.int32, device
        )
        if compressed_block_table.shape[0] < num_reqs:
            raise ValueError("compressed_block_table must cover every request")
    if decode_compressed_topk_lens is not None:
        _check_tensor(
            "decode_compressed_topk_lens",
            decode_compressed_topk_lens,
            1,
            torch.int32,
            device,
        )
        if decode_compressed_topk_lens.numel() < num_decode:
            raise ValueError("decode_compressed_topk_lens must cover decode tokens")
    if decode_compressed_indices is not None:
        _check_tensor(
            "decode_compressed_indices",
            decode_compressed_indices,
            2,
            torch.int32,
            device,
        )
        if decode_compressed_indices.shape[0] != num_decode:
            raise ValueError(
                "decode_compressed_indices must have num_decode_tokens rows"
            )
        if decode_compressed_indices.shape[1] and decode_compressed_indices_are_local:
            _check_tensor(
                "decode_is_valid_token", decode_is_valid_token, 1, torch.bool, device
            )
            if decode_is_valid_token.numel() < num_decode:
                raise ValueError("decode_is_valid_token must cover decode tokens")

    if (prefill_left_visible is None) != (prefill_right_visible is None):
        raise ValueError(
            "prefill_left_visible and prefill_right_visible must both be "
            "provided or both be None"
        )
    if prefill_left_visible is not None:
        _check_tensor(
            "prefill_left_visible", prefill_left_visible, 1, torch.int32, device
        )
        _check_tensor(
            "prefill_right_visible", prefill_right_visible, 1, torch.int32, device
        )
        if (
            prefill_left_visible.numel() < num_tokens
            or prefill_right_visible.numel() < num_tokens
        ):
            raise ValueError("prefill visibility tensors must cover num_tokens entries")


@lru_cache(maxsize=1)
def _nvidia_sparse_policies() -> Dict[str, Tuple[int, int, int]]:
    policies: Dict[str, Tuple[int, int, int]] = {
        "opt_decode_swa": (256, 4, 2),
        "opt_decode_global": (512, 4, 2),
        "opt_decode_local_1": (1024, 8, 2),
        "opt_decode_local_batch": (512, 4, 2),
        "opt_decode_noncausal": (256, 2, 1),
        "opt_decode_local_wide": (1024, 4, 2),
        "opt_prefill_swa": (1024, 8, 2),
        "opt_mixed_swa": (512, 4, 2),
        "opt_prefill_c4": (512, 8, 2),
        "opt_mixed_c4": (512, 8, 2),
        "opt_prefill_c128": (512, 4, 2),
        "opt_default": (512, 4, 2),
        "tiled_decode_wide": (256, 2, 2),
        "tiled_prefill_wide": (512, 4, 2),
    }
    for prof in tuple(policies):
        cfgs = (
            runtime.get_tuned_config(f"build_flashinfer_mixed_sparse_indices_{prof}")
            or []
        )
        if cfgs:
            cfg = cfgs[0]
            blk = int(
                cfg.kwargs.get("BLOCK_K") or cfg.kwargs.get("TOPK_BLOCK_SIZE") or 0
            )
            if blk > 0:
                policies[prof] = (blk, int(cfg.num_warps), int(cfg.num_stages))
    return policies


def _select_sparse_launch(
    mode: int,
    num_tokens: int,
    swa_total_width: int,
    padded_topk: int,
    decode_local: bool,
    noncausal: bool,
) -> Tuple[bool, int, int, int]:
    policies = _nvidia_sparse_policies()
    if padded_topk >= 1024 and not decode_local and not noncausal:
        key = "tiled_decode_wide" if mode == 1 else "tiled_prefill_wide"
        blk, warps, stages = policies[key]
        return True, blk, warps, stages

    max_topk_blk = max(triton.next_power_of_2(max(padded_topk, 1)), 32)
    if padded_topk == 0:
        key = (
            "opt_decode_swa"
            if mode == 1
            else ("opt_prefill_swa" if mode == 0 else "opt_mixed_swa")
        )
    elif mode == 1:
        if not decode_local:
            key = "opt_decode_global"
        elif noncausal:
            key = "opt_decode_noncausal"
        elif padded_topk >= 1024:
            key = "opt_decode_local_wide"
        elif num_tokens <= 4:
            key = "opt_decode_local_1"
        else:
            key = "opt_decode_local_batch"
    elif mode == 0:
        key = "opt_prefill_c4" if padded_topk >= 512 else "opt_prefill_c128"
    else:
        key = "opt_mixed_c4" if padded_topk >= 512 else "opt_default"

    blk, warps, stages = policies[key]
    topk_blk = min(max_topk_blk, blk) if padded_topk > 0 else 32
    win_blk = triton.next_power_of_2(max(swa_total_width, 1))
    if max(win_blk, topk_blk) >= 1024 and warps < 4:
        warps = 4
    return False, topk_blk, warps, stages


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
    logger.debug("GEMS_ENFLAME BUILD_FLASHINFER_MIXED_SPARSE_INDICES")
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

    device = decode_swa_indices.device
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

    left_vis = prefill_left_visible if has_image else token_to_req_indices
    right_vis = prefill_right_visible if has_image else token_to_req_indices

    padded_topk = max(topk, decode_compressed_topk)
    padded_topk = (padded_topk + 3) // 4 * 4
    sparse_indices = torch.empty(
        (out_rows, swa_total_width + padded_topk),
        dtype=torch.int32,
        device=device,
    )
    sparse_topk_lens = torch.empty(
        out_rows,
        dtype=torch.int32,
        device=device,
    )
    if num_tokens == 0:
        return sparse_indices, sparse_topk_lens

    swa_span = swa_block_size if swa_block_span is None else swa_block_span
    comp_span = (
        compressed_block_size
        if compressed_block_span is None
        else compressed_block_span
    )

    mode = 0 if num_decode_tokens == 0 else (1 if num_prefill_tokens == 0 else 2)
    noncausal = swa_index_width > window_size
    is_2d, topk_or_block_k, num_warps, num_stages = _select_sparse_launch(
        mode,
        num_tokens,
        swa_total_width,
        padded_topk,
        valid_is_bool,
        noncausal,
    )
    window_block_size = triton.next_power_of_2(
        max(min(swa_total_width, 256) if is_2d else swa_total_width, 1)
    )
    topk_block_size = 32 if is_2d else topk_or_block_k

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
        _pow2_shift(swa_block_size),
        _pow2_shift(compressed_block_size),
        _pow2_shift(compress_ratio),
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
    swa_cols = swa_block_table.shape[1]
    comp_cols = compressed_block_table.shape[1]
    gy = (padded_topk + topk_or_block_k - 1) // topk_or_block_k if is_2d else 1
    grid = (num_tokens, gy) if is_2d else (num_tokens,)
    with torch_device_fn.device(device):
        if is_2d:
            _mixed_sparse_2d_kernel[grid](
                *tensors,
                num_decode_tokens,
                num_tokens,
                swa_cols,
                comp_cols,
                meta,
                topk_or_block_k,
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
