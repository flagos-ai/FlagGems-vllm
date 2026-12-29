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

_ASCEND_MAX_UB_TABLE_CAP = 4096
_ASCEND_SWA_UB_CAP = 128


@lru_cache(maxsize=None)
def _vector_core_count(device_index: Optional[int]) -> int:
    try:
        return int(triton.runtime.driver.active.utils.get_aivector_core_num())
    except Exception:
        pass
    for mod_path in (
        "triton.backends.ascend.driver",
        "triton.backends.cann.driver",
    ):
        try:
            mod = __import__(mod_path, fromlist=["NPUUtils"])
            return int(mod.NPUUtils().get_aivector_core_num())
        except Exception:
            continue
    return 40


@triton.jit
def _ub_gather_i32(tbl_i32, idx_i32):
    tbl_f32 = tbl_i32.to(tl.float32, bitcast=True)
    res_f32 = tl.gather(tbl_f32, idx_i32, 0)
    return res_f32.to(tl.int32, bitcast=True)


@libentry()
@triton.jit(
    do_not_specialize=[
        "NUM_DECODE_TOKENS",
        "num_tokens",
        "SWA_COLS",
        "COMP_COLS",
        "BLOCKS",
        "EXTRA",
    ]
)
def _ascend_persistent_sparse_kernel(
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
    BLOCKS,
    EXTRA,
    ASC_META: tl.constexpr,
):
    sparse_indices_stride: tl.constexpr = ASC_META[0]
    decode_swa_stride: tl.constexpr = ASC_META[1]
    decode_compressed_stride: tl.constexpr = ASC_META[2]
    prefill_topk_stride: tl.constexpr = ASC_META[3]
    swa_block_table_stride: tl.constexpr = ASC_META[4]
    swa_block_size: tl.constexpr = ASC_META[5]
    swa_block_span: tl.constexpr = ASC_META[6]
    compressed_block_table_stride: tl.constexpr = ASC_META[7]
    compressed_block_size: tl.constexpr = ASC_META[8]
    compressed_block_span: tl.constexpr = ASC_META[9]
    WINDOW_SIZE: tl.constexpr = ASC_META[10]
    SWA_INDEX_WIDTH: tl.constexpr = ASC_META[11]
    IMAGE_WIDTH: tl.constexpr = ASC_META[12]
    TOP_K: tl.constexpr = ASC_META[13]
    PADDED_TOP_K: tl.constexpr = ASC_META[14]
    PREFILL_TOPK_STRIDE: tl.constexpr = ASC_META[15]
    DECODE_COMPRESSED_TOPK: tl.constexpr = ASC_META[16]
    DECODE_LOCAL: tl.constexpr = ASC_META[17]
    HAS_DECODE_LENS: tl.constexpr = ASC_META[18]
    MODE: tl.constexpr = ASC_META[19]
    SWA_SHIFT: tl.constexpr = ASC_META[20]
    COMP_SHIFT: tl.constexpr = ASC_META[21]
    RATIO_SHIFT: tl.constexpr = ASC_META[22]
    BLOCK_M: tl.constexpr = ASC_META[23]
    BLOCK_K: tl.constexpr = ASC_META[24]
    TABLE_CAP: tl.constexpr = ASC_META[25]
    SWA_TABLE_CAP: tl.constexpr = ASC_META[26]

    SWA_TOTAL_WIDTH: tl.constexpr = SWA_INDEX_WIDTH + IMAGE_WIDTH
    HAS_SWA_REMAP: tl.constexpr = swa_block_span != swa_block_size
    HAS_COMP_REMAP: tl.constexpr = compressed_block_span != compressed_block_size

    core = tl.program_id(0)
    first = core * BLOCKS + tl.minimum(core, EXTRA)
    last = first + BLOCKS + tl.where(core < EXTRA, 1, 0)

    dec_groups = (NUM_DECODE_TOKENS + BLOCK_M - 1) // BLOCK_M if MODE != 0 else 0
    m_offs = tl.arange(0, BLOCK_M)

    for wid in range(first, last):
        if MODE != 0 and wid < dec_groups:
            base_tok = wid * BLOCK_M
            tok_vec = base_tok + m_offs
            d_mask = tok_vec < NUM_DECODE_TOKENS
            tok_rows = tok_vec.to(tl.int64)[:, None]

            for w0 in range(0, SWA_TOTAL_WIDTH, 128):
                wo = w0 + tl.arange(0, 128)
                w_in = d_mask[:, None] & (wo[None, :] < SWA_INDEX_WIDTH)
                w_vals = tl.load(
                    decode_swa_indices_ptr + tok_rows * decode_swa_stride + wo[None, :],
                    mask=w_in,
                    other=-1,
                )
                if HAS_SWA_REMAP:
                    wv = w_vals >= 0
                    ws = tl.maximum(w_vals, 0)
                    w_vals = tl.where(
                        wv,
                        (ws >> SWA_SHIFT) * swa_block_span
                        + (ws & (swa_block_size - 1)),
                        -1,
                    )
                tl.store(
                    sparse_indices_ptr + tok_rows * sparse_indices_stride + wo[None, :],
                    w_vals,
                    mask=d_mask[:, None] & (wo[None, :] < SWA_TOTAL_WIDTH),
                )

            if DECODE_COMPRESSED_TOPK > 0 and DECODE_LOCAL:
                if TABLE_CAP <= 64:
                    t_val_vec = tl.load(
                        decode_is_valid_token_ptr + tok_vec, mask=d_mask, other=False
                    )
                    req_vec = tl.load(
                        token_to_req_indices_ptr + tok_vec, mask=d_mask, other=0
                    )
                    tbl_offs = tl.arange(0, TABLE_CAP)
                    c_tbl_2d = tl.load(
                        compressed_block_table_ptr
                        + req_vec.to(tl.int64)[:, None] * compressed_block_table_stride
                        + tbl_offs[None, :],
                        mask=d_mask[:, None] & (tbl_offs[None, :] < COMP_COLS),
                        other=-1,
                    )
                    flat_ctbl = tl.reshape(c_tbl_2d, [BLOCK_M * TABLE_CAP])
                    row_tbl_base = m_offs[:, None] * TABLE_CAP
                    comp_len_vec = tl.zeros([BLOCK_M], dtype=tl.int32)
                    for k0 in range(0, PADDED_TOP_K, BLOCK_K):
                        ko = k0 + tl.arange(0, BLOCK_K)
                        in_out = d_mask[:, None] & (ko[None, :] < PADDED_TOP_K)
                        vals = tl.load(
                            decode_compressed_indices_ptr
                            + tok_rows * decode_compressed_stride
                            + ko[None, :],
                            mask=d_mask[:, None]
                            & (ko[None, :] < DECODE_COMPRESSED_TOPK),
                            other=-1,
                        )
                        iv = vals >= 0
                        sv = tl.maximum(vals, 0)
                        raw_bi = sv >> COMP_SHIFT
                        bi = tl.minimum(raw_bi, TABLE_CAP - 1)
                        bo = sv & (compressed_block_size - 1)
                        flat_idx = tl.reshape(row_tbl_base + bi, [BLOCK_M * BLOCK_K])
                        bn = tl.reshape(
                            _ub_gather_i32(flat_ctbl, flat_idx), [BLOCK_M, BLOCK_K]
                        )
                        mapped = tl.where(
                            iv & (raw_bi < COMP_COLS) & (bn >= 0),
                            bn * compressed_block_span + bo,
                            -1,
                        )
                        comp_len_vec += tl.sum(
                            (iv & t_val_vec[:, None]).to(tl.int32), axis=1
                        )
                        tl.store(
                            sparse_indices_ptr
                            + tok_rows * sparse_indices_stride
                            + SWA_TOTAL_WIDTH
                            + ko[None, :],
                            mapped,
                            mask=in_out,
                        )
                    tl.store(
                        sparse_topk_lens_ptr + tok_vec,
                        SWA_TOTAL_WIDTH + comp_len_vec,
                        mask=d_mask,
                    )
                else:
                    for m in tl.range(0, BLOCK_M):
                        tok = base_tok + m
                        if tok < NUM_DECODE_TOKENS:
                            tok_row = tok.to(tl.int64)
                            out_row = (
                                sparse_indices_ptr + tok_row * sparse_indices_stride
                            )
                            t_val = tl.load(decode_is_valid_token_ptr + tok)
                            req_i = tl.load(token_to_req_indices_ptr + tok)
                            tbl_offs = tl.arange(0, TABLE_CAP)
                            c_tbl = tl.load(
                                compressed_block_table_ptr
                                + req_i.to(tl.int64) * compressed_block_table_stride
                                + tbl_offs,
                                mask=tbl_offs < COMP_COLS,
                                other=-1,
                            )
                            d_comp_row = (
                                decode_compressed_indices_ptr
                                + tok_row * decode_compressed_stride
                            )
                            comp_len = tl.zeros((), dtype=tl.int32)
                            for k0 in range(0, PADDED_TOP_K, BLOCK_K):
                                ko = k0 + tl.arange(0, BLOCK_K)
                                vals = tl.load(
                                    d_comp_row + ko,
                                    mask=ko < DECODE_COMPRESSED_TOPK,
                                    other=-1,
                                )
                                iv = vals >= 0
                                sv = tl.maximum(vals, 0)
                                raw_bi = sv >> COMP_SHIFT
                                bi = tl.minimum(raw_bi, TABLE_CAP - 1)
                                bo = sv & (compressed_block_size - 1)
                                bn = _ub_gather_i32(c_tbl, bi)
                                mapped = tl.where(
                                    iv & (raw_bi < COMP_COLS) & (bn >= 0),
                                    bn * compressed_block_span + bo,
                                    -1,
                                )
                                comp_len += tl.sum((iv & t_val).to(tl.int32), axis=0)
                                tl.store(
                                    out_row + SWA_TOTAL_WIDTH + ko,
                                    mapped,
                                    mask=ko < PADDED_TOP_K,
                                )
                            tl.store(
                                sparse_topk_lens_ptr + tok,
                                SWA_TOTAL_WIDTH + comp_len,
                            )
            elif DECODE_COMPRESSED_TOPK > 0:
                for k0 in range(0, PADDED_TOP_K, BLOCK_K):
                    ko = k0 + tl.arange(0, BLOCK_K)
                    vals = tl.load(
                        decode_compressed_indices_ptr
                        + tok_rows * decode_compressed_stride
                        + ko[None, :],
                        mask=d_mask[:, None] & (ko[None, :] < DECODE_COMPRESSED_TOPK),
                        other=-1,
                    )
                    if HAS_COMP_REMAP:
                        iv = vals >= 0
                        sv = tl.maximum(vals, 0)
                        vals = tl.where(
                            iv,
                            (sv >> COMP_SHIFT) * compressed_block_span
                            + (sv & (compressed_block_size - 1)),
                            -1,
                        )
                    tl.store(
                        sparse_indices_ptr
                        + tok_rows * sparse_indices_stride
                        + SWA_TOTAL_WIDTH
                        + ko[None, :],
                        vals,
                        mask=d_mask[:, None] & (ko[None, :] < PADDED_TOP_K),
                    )
                if HAS_DECODE_LENS:
                    cl = tl.load(
                        decode_compressed_topk_lens_ptr + tok_vec,
                        mask=d_mask,
                        other=0,
                    )
                else:
                    cl = tl.full([BLOCK_M], DECODE_COMPRESSED_TOPK, dtype=tl.int32)
                tl.store(
                    sparse_topk_lens_ptr + tok_vec,
                    SWA_TOTAL_WIDTH + cl,
                    mask=d_mask,
                )
            else:
                if PADDED_TOP_K > 0:
                    for k0 in range(0, PADDED_TOP_K, BLOCK_K):
                        ko = k0 + tl.arange(0, BLOCK_K)
                        tl.store(
                            sparse_indices_ptr
                            + tok_rows * sparse_indices_stride
                            + SWA_TOTAL_WIDTH
                            + ko[None, :],
                            -1,
                            mask=d_mask[:, None] & (ko[None, :] < PADDED_TOP_K),
                        )
                tl.store(sparse_topk_lens_ptr + tok_vec, SWA_TOTAL_WIDTH, mask=d_mask)
        else:
            p_grp = wid - dec_groups
            base_tok = (NUM_DECODE_TOKENS if MODE != 0 else 0) + p_grp * BLOCK_M
            tok_vec = base_tok + m_offs
            tok_mask = tok_vec < num_tokens
            full_m = (base_tok + BLOCK_M) <= num_tokens
            pref_base = base_tok if MODE == 0 else (base_tok - NUM_DECODE_TOKENS)
            pref_vec = tok_vec if MODE == 0 else (tok_vec - NUM_DECODE_TOKENS)

            req0 = tl.load(token_to_req_indices_ptr + base_tok)
            req_vec = tl.load(
                token_to_req_indices_ptr + tok_vec, mask=tok_mask, other=req0
            )
            same_req = tl.sum((req_vec != req0).to(tl.int32), axis=0) == 0

            if same_req:
                qs0 = tl.load(query_start_loc_ptr + req0)
                qe0 = tl.load(query_start_loc_ptr + req0 + 1)
                sl0 = tl.load(seq_lens_ptr + req0)
                pos0 = sl0 - (qe0 - qs0) + base_tok - qs0
                pos_vec = pos0 + m_offs
                topk_len_vec = tl.minimum((pos_vec + 1) >> RATIO_SHIFT, TOP_K)
                tl.store(
                    sparse_topk_lens_ptr + tok_vec,
                    SWA_TOTAL_WIDTH + topk_len_vec,
                    mask=tok_mask,
                )

                req0_row = req0.to(tl.int64)
                tok_rows = tok_vec.to(tl.int64)[:, None]
                CONST_SWA_FAST: tl.constexpr = (IMAGE_WIDTH == 0) and (
                    (WINDOW_SIZE + BLOCK_M) <= (SWA_TABLE_CAP - 1) * swa_block_size
                )

                if IMAGE_WIDTH > 0:
                    lv = tl.load(left_visible_ptr + tok_vec, mask=tok_mask, other=0)
                    rv = tl.load(right_visible_ptr + tok_vec, mask=tok_mask, other=0)
                    la = tl.maximum(lv - (WINDOW_SIZE - 1), 0)
                    swa_start_vec = tl.maximum(pos_vec - (WINDOW_SIZE - 1) - la, 0)
                    swa_len_vec = tl.minimum(
                        pos_vec + rv - swa_start_vec + 1, SWA_TOTAL_WIDTH
                    )
                else:
                    swa_len_vec = tl.minimum(pos_vec + 1, WINDOW_SIZE)
                    swa_start_vec = pos_vec - swa_len_vec + 1

                if CONST_SWA_FAST:
                    b_base = tl.maximum(pos0 - (WINDOW_SIZE - 1), 0) >> SWA_SHIFT
                    swa_span_ok = True
                else:
                    min_swa_pos = tl.min(
                        tl.where(tok_mask, swa_start_vec, 0x7FFFFFFF), axis=0
                    )
                    b_base = tl.maximum(min_swa_pos, 0) >> SWA_SHIFT
                    max_swa_pos = tl.max(
                        tl.where(
                            tok_mask & (swa_len_vec > 0),
                            swa_start_vec + swa_len_vec - 1,
                            min_swa_pos,
                        ),
                        axis=0,
                    )
                    swa_span_ok = (
                        (tl.maximum(max_swa_pos, 0) >> SWA_SHIFT) - b_base
                    ) < SWA_TABLE_CAP

                if swa_span_ok:
                    s_tbl_offs = tl.arange(0, SWA_TABLE_CAP)
                    s_raw = tl.load(
                        swa_block_table_ptr
                        + req0_row * swa_block_table_stride
                        + b_base
                        + s_tbl_offs,
                        mask=(b_base + s_tbl_offs) < SWA_COLS,
                        other=-1,
                    )
                    s_tbl_f32 = tl.where(s_raw >= 0, s_raw * swa_block_span, -1).to(
                        tl.float32, bitcast=True
                    )
                    for w0 in range(0, SWA_TOTAL_WIDTH, 128):
                        wo = w0 + tl.arange(0, 128)
                        s_pos = tl.maximum(swa_start_vec[:, None] + wo[None, :], 0)
                        rel_bi = tl.minimum(
                            tl.maximum((s_pos >> SWA_SHIFT) - b_base, 0),
                            SWA_TABLE_CAP - 1,
                        )
                        s_bo = s_pos & (swa_block_size - 1)
                        flat_sbi = tl.reshape(rel_bi, [BLOCK_M * 128])
                        s_base = tl.reshape(
                            tl.gather(s_tbl_f32, flat_sbi, 0).to(
                                tl.int32, bitcast=True
                            ),
                            [BLOCK_M, 128],
                        )
                        s_slot = tl.where(
                            (wo[None, :] < swa_len_vec[:, None]) & (s_base >= 0),
                            s_base + s_bo,
                            -1,
                        )
                        if full_m and (w0 + 128) <= SWA_TOTAL_WIDTH:
                            swa_bp = tl.make_block_ptr(
                                base=sparse_indices_ptr,
                                shape=(num_tokens, sparse_indices_stride),
                                strides=(sparse_indices_stride, 1),
                                offsets=(base_tok, w0),
                                block_shape=(BLOCK_M, 128),
                                order=(1, 0),
                            )
                            tl.store(swa_bp, s_slot)
                        else:
                            tl.store(
                                sparse_indices_ptr
                                + tok_rows * sparse_indices_stride
                                + wo[None, :],
                                s_slot,
                                mask=tok_mask[:, None]
                                & (wo[None, :] < SWA_TOTAL_WIDTH),
                            )
                else:
                    for m in tl.range(0, BLOCK_M):
                        tok_m = base_tok + m
                        if tok_m < num_tokens:
                            out_rm = (
                                sparse_indices_ptr
                                + tok_m.to(tl.int64) * sparse_indices_stride
                            )
                            pos_m = pos0 + m
                            if IMAGE_WIDTH > 0:
                                lv_m = tl.load(left_visible_ptr + tok_m)
                                rv_m = tl.load(right_visible_ptr + tok_m)
                                la_m = tl.maximum(lv_m - (WINDOW_SIZE - 1), 0)
                                swa_st_m = tl.maximum(
                                    pos_m - (WINDOW_SIZE - 1) - la_m, 0
                                )
                                swa_ln_m = tl.minimum(
                                    pos_m + rv_m - swa_st_m + 1, SWA_TOTAL_WIDTH
                                )
                            else:
                                swa_ln_m = tl.minimum(pos_m + 1, WINDOW_SIZE)
                                swa_st_m = pos_m - swa_ln_m + 1
                            bb_m = tl.maximum(swa_st_m, 0) >> SWA_SHIFT
                            st_offs = tl.arange(0, SWA_TABLE_CAP)
                            st_m = tl.load(
                                swa_block_table_ptr
                                + req0_row * swa_block_table_stride
                                + bb_m
                                + st_offs,
                                mask=(bb_m + st_offs) < SWA_COLS,
                                other=-1,
                            )
                            for w0 in range(0, SWA_TOTAL_WIDTH, 128):
                                wo = w0 + tl.arange(0, 128)
                                sp_m = tl.maximum(swa_st_m + wo, 0)
                                rbi_m = tl.minimum(
                                    tl.maximum((sp_m >> SWA_SHIFT) - bb_m, 0),
                                    SWA_TABLE_CAP - 1,
                                )
                                sbo_m = sp_m & (swa_block_size - 1)
                                sbn_m = _ub_gather_i32(st_m, rbi_m)
                                ssl_m = tl.where(
                                    (wo < swa_ln_m) & (sbn_m >= 0),
                                    sbn_m * swa_block_span + sbo_m,
                                    -1,
                                )
                                tl.store(out_rm + wo, ssl_m, mask=wo < SWA_TOTAL_WIDTH)

                if PADDED_TOP_K > 0:
                    c_tbl_offs = tl.arange(0, TABLE_CAP)
                    c_raw = tl.load(
                        compressed_block_table_ptr
                        + req0_row * compressed_block_table_stride
                        + c_tbl_offs,
                        mask=c_tbl_offs < COMP_COLS,
                        other=-1,
                    )
                    c_tbl_f32 = tl.where(
                        c_raw >= 0, c_raw * compressed_block_span, -1
                    ).to(tl.float32, bitcast=True)
                    pref_rows = pref_vec.to(tl.int64)[:, None]
                    pref_total = (
                        num_tokens if MODE == 0 else (num_tokens - NUM_DECODE_TOKENS)
                    )
                    for k0 in range(0, PADDED_TOP_K, BLOCK_K):
                        ko = k0 + tl.arange(0, BLOCK_K)
                        if full_m and (k0 + BLOCK_K) <= PREFILL_TOPK_STRIDE:
                            in_bp = tl.make_block_ptr(
                                base=prefill_topk_indices_ptr,
                                shape=(pref_total, PREFILL_TOPK_STRIDE),
                                strides=(prefill_topk_stride, 1),
                                offsets=(pref_base, k0),
                                block_shape=(BLOCK_M, BLOCK_K),
                                order=(1, 0),
                            )
                            loc = tl.load(in_bp)
                        else:
                            in_ld = (
                                tok_mask[:, None]
                                & (ko[None, :] < PREFILL_TOPK_STRIDE)
                                & (ko[None, :] < topk_len_vec[:, None])
                            )
                            loc = tl.load(
                                prefill_topk_indices_ptr
                                + pref_rows * prefill_topk_stride
                                + ko[None, :],
                                mask=in_ld,
                                other=-1,
                            )
                        val_m = loc >= 0
                        safe_l = tl.maximum(loc, 0)
                        raw_cbi = safe_l >> COMP_SHIFT
                        c_bi = tl.minimum(raw_cbi, TABLE_CAP - 1)
                        c_bo = safe_l & (compressed_block_size - 1)
                        flat_bi = tl.reshape(c_bi, [BLOCK_M * BLOCK_K])
                        c_base = tl.reshape(
                            tl.gather(c_tbl_f32, flat_bi, 0).to(tl.int32, bitcast=True),
                            [BLOCK_M, BLOCK_K],
                        )
                        c_slot = tl.where(
                            (ko[None, :] < topk_len_vec[:, None])
                            & val_m
                            & (raw_cbi < COMP_COLS)
                            & (c_base >= 0),
                            c_base + c_bo,
                            -1,
                        )
                        if full_m and (k0 + BLOCK_K) <= PADDED_TOP_K:
                            out_bp = tl.make_block_ptr(
                                base=sparse_indices_ptr,
                                shape=(num_tokens, sparse_indices_stride),
                                strides=(sparse_indices_stride, 1),
                                offsets=(base_tok, SWA_TOTAL_WIDTH + k0),
                                block_shape=(BLOCK_M, BLOCK_K),
                                order=(1, 0),
                            )
                            tl.store(out_bp, c_slot)
                        else:
                            tl.store(
                                sparse_indices_ptr
                                + tok_rows * sparse_indices_stride
                                + SWA_TOTAL_WIDTH
                                + ko[None, :],
                                c_slot,
                                mask=tok_mask[:, None] & (ko[None, :] < PADDED_TOP_K),
                            )
            else:
                for m in tl.range(0, BLOCK_M):
                    tok = base_tok + m
                    if tok < num_tokens:
                        pref_i = tok if MODE == 0 else (tok - NUM_DECODE_TOKENS)
                        tok_row = tok.to(tl.int64)
                        out_row = sparse_indices_ptr + tok_row * sparse_indices_stride
                        req_i = tl.load(token_to_req_indices_ptr + tok)
                        req_r = req_i.to(tl.int64)
                        qs = tl.load(query_start_loc_ptr + req_i)
                        qe = tl.load(query_start_loc_ptr + req_i + 1)
                        sl = tl.load(seq_lens_ptr + req_i)
                        pos = sl - (qe - qs) + tok - qs
                        topk_len = tl.minimum((pos + 1) >> RATIO_SHIFT, TOP_K)
                        tl.store(sparse_topk_lens_ptr + tok, SWA_TOTAL_WIDTH + topk_len)

                        if IMAGE_WIDTH > 0:
                            lv_s = tl.load(left_visible_ptr + tok)
                            rv_s = tl.load(right_visible_ptr + tok)
                            la_s = tl.maximum(lv_s - (WINDOW_SIZE - 1), 0)
                            swa_start = tl.maximum(pos - (WINDOW_SIZE - 1) - la_s, 0)
                            swa_len = tl.minimum(
                                pos + rv_s - swa_start + 1, SWA_TOTAL_WIDTH
                            )
                        else:
                            swa_len = tl.minimum(pos + 1, WINDOW_SIZE)
                            swa_start = pos - swa_len + 1

                        b_base_s = tl.maximum(swa_start, 0) >> SWA_SHIFT
                        s_tbl_offs = tl.arange(0, SWA_TABLE_CAP)
                        s_tbl_s = tl.load(
                            swa_block_table_ptr
                            + req_r * swa_block_table_stride
                            + b_base_s
                            + s_tbl_offs,
                            mask=(b_base_s + s_tbl_offs) < SWA_COLS,
                            other=-1,
                        )
                        for w0 in range(0, SWA_TOTAL_WIDTH, 128):
                            wo = w0 + tl.arange(0, 128)
                            s_pos = tl.maximum(swa_start + wo, 0)
                            rel_bi = tl.minimum(
                                tl.maximum((s_pos >> SWA_SHIFT) - b_base_s, 0),
                                SWA_TABLE_CAP - 1,
                            )
                            s_bo = s_pos & (swa_block_size - 1)
                            s_bn = _ub_gather_i32(s_tbl_s, rel_bi)
                            s_slot = tl.where(
                                (wo < swa_len) & (s_bn >= 0),
                                s_bn * swa_block_span + s_bo,
                                -1,
                            )
                            tl.store(
                                out_row + wo,
                                s_slot,
                                mask=wo < SWA_TOTAL_WIDTH,
                            )

                        if PADDED_TOP_K > 0:
                            c_tbl_offs = tl.arange(0, TABLE_CAP)
                            c_tbl_s = tl.load(
                                compressed_block_table_ptr
                                + req_r * compressed_block_table_stride
                                + c_tbl_offs,
                                mask=c_tbl_offs < COMP_COLS,
                                other=-1,
                            )
                            pref_row = (
                                prefill_topk_indices_ptr
                                + pref_i.to(tl.int64) * prefill_topk_stride
                            )
                            for k0 in range(0, PADDED_TOP_K, BLOCK_K):
                                ko = k0 + tl.arange(0, BLOCK_K)
                                loc = tl.load(
                                    pref_row + ko,
                                    mask=(ko < PREFILL_TOPK_STRIDE) & (ko < topk_len),
                                    other=-1,
                                )
                                val_m = loc >= 0
                                safe_l = tl.maximum(loc, 0)
                                raw_cbi = safe_l >> COMP_SHIFT
                                c_bi = tl.minimum(raw_cbi, TABLE_CAP - 1)
                                c_bo = safe_l & (compressed_block_size - 1)
                                c_bn = _ub_gather_i32(c_tbl_s, c_bi)
                                c_slot = tl.where(
                                    (ko < topk_len)
                                    & val_m
                                    & (raw_cbi < COMP_COLS)
                                    & (c_bn >= 0),
                                    c_bn * compressed_block_span + c_bo,
                                    -1,
                                )
                                tl.store(
                                    out_row + SWA_TOTAL_WIDTH + ko,
                                    c_slot,
                                    mask=ko < PADDED_TOP_K,
                                )


@libentry()
@triton.jit(do_not_specialize=["num_tokens", "SWA_COLS", "COMP_COLS"])
def _ascend_prefill_req_kernel(
    sparse_indices_ptr,
    sparse_topk_lens_ptr,
    prefill_topk_indices_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    swa_block_table_ptr,
    compressed_block_table_ptr,
    num_tokens,
    SWA_COLS,
    COMP_COLS,
    REQ_META: tl.constexpr,
):
    sparse_indices_stride: tl.constexpr = REQ_META[0]
    prefill_topk_stride: tl.constexpr = REQ_META[1]
    swa_block_table_stride: tl.constexpr = REQ_META[2]
    swa_block_size: tl.constexpr = REQ_META[3]
    swa_block_span: tl.constexpr = REQ_META[4]
    compressed_block_table_stride: tl.constexpr = REQ_META[5]
    compressed_block_size: tl.constexpr = REQ_META[6]
    compressed_block_span: tl.constexpr = REQ_META[7]
    WINDOW_SIZE: tl.constexpr = REQ_META[8]
    SWA_TOTAL_WIDTH: tl.constexpr = REQ_META[9]
    TOP_K: tl.constexpr = REQ_META[10]
    PADDED_TOP_K: tl.constexpr = REQ_META[11]
    PREFILL_TOPK_STRIDE: tl.constexpr = REQ_META[12]
    SWA_SHIFT: tl.constexpr = REQ_META[13]
    COMP_SHIFT: tl.constexpr = REQ_META[14]
    RATIO_SHIFT: tl.constexpr = REQ_META[15]
    BLOCK_M: tl.constexpr = REQ_META[16]
    BLOCK_K: tl.constexpr = REQ_META[17]
    TABLE_CAP: tl.constexpr = REQ_META[18]
    SWA_TABLE_CAP: tl.constexpr = REQ_META[19]

    CONST_FAST_COMPAT: tl.constexpr = (
        (SWA_TOTAL_WIDTH == 128)
        and (TOP_K == PADDED_TOP_K)
        and (PADDED_TOP_K % BLOCK_K == 0)
        and (PREFILL_TOPK_STRIDE >= PADDED_TOP_K)
    )

    req_idx = tl.program_id(0)
    worker_idx = tl.program_id(1)
    num_workers = tl.num_programs(1)

    qs = tl.load(query_start_loc_ptr + req_idx)
    qe = tl.load(query_start_loc_ptr + req_idx + 1)
    q_len = qe - qs
    if q_len <= 0:
        return

    total_tiles = (q_len + BLOCK_M - 1) // BLOCK_M
    tiles_per_w = total_tiles // num_workers
    extra_tiles = total_tiles % num_workers
    t_first = worker_idx * tiles_per_w + tl.minimum(worker_idx, extra_tiles)
    t_last = t_first + tiles_per_w + tl.where(worker_idx < extra_tiles, 1, 0)
    if t_first >= t_last:
        return

    sl = tl.load(seq_lens_ptr + req_idx)
    ctx_len = sl - q_len
    req_row = req_idx.to(tl.int64)

    # Pre-scale compressed page table once per worker. Host guarantees
    # COMP_COLS < TABLE_CAP, so entries [COMP_COLS, TABLE_CAP) equal -1.
    c_tbl_offs = tl.arange(0, TABLE_CAP)
    c_raw = tl.load(
        compressed_block_table_ptr
        + req_row * compressed_block_table_stride
        + c_tbl_offs,
        mask=c_tbl_offs < COMP_COLS,
        other=-1,
    )
    c_tbl_base_f32 = tl.where(c_raw >= 0, c_raw * compressed_block_span, -1).to(
        tl.float32, bitcast=True
    )

    first_pos = ctx_len + t_first * BLOCK_M
    last_tok_in_q = tl.minimum(t_last * BLOCK_M, q_len) - 1
    last_pos = ctx_len + last_tok_in_q
    w_b_base = tl.maximum(first_pos - (WINDOW_SIZE - 1), 0) >> SWA_SHIFT
    w_b_end = tl.maximum(last_pos, 0) >> SWA_SHIFT
    s_tbl_offs = tl.arange(0, SWA_TABLE_CAP)
    s_raw = tl.load(
        swa_block_table_ptr + req_row * swa_block_table_stride + w_b_base + s_tbl_offs,
        mask=(w_b_base + s_tbl_offs) < SWA_COLS,
        other=-1,
    )
    s_tbl_base_f32 = tl.where(s_raw >= 0, s_raw * swa_block_span, -1).to(
        tl.float32, bitcast=True
    )

    full_tiles = q_len // BLOCK_M
    main_end = tl.minimum(t_last, full_tiles)
    m_offs = tl.arange(0, BLOCK_M)
    wo = tl.arange(0, 128)
    flat_mk_offs = tl.arange(0, BLOCK_M * BLOCK_K)

    if CONST_FAST_COMPAT:
        all_full_swa_topk = (
            ((w_b_end - w_b_base) < SWA_TABLE_CAP)
            & ((first_pos + 1) >= WINDOW_SIZE)
            & (((first_pos + 1) >> RATIO_SHIFT) >= TOP_K)
        )
        if all_full_swa_topk:
            full_len_vec = tl.full([BLOCK_M], SWA_TOTAL_WIDTH + TOP_K, dtype=tl.int32)
            for tid in range(t_first, main_end):
                tok_in_q = tid * BLOCK_M
                base_tok = qs + tok_in_q
                pos_vec = (ctx_len + tok_in_q) + m_offs
                tl.store(sparse_topk_lens_ptr + base_tok + m_offs, full_len_vec)
                swa_start_vec = pos_vec - (WINDOW_SIZE - 1)
                s_pos = swa_start_vec[:, None] + wo[None, :]
                rel_bi = (s_pos >> SWA_SHIFT) - w_b_base
                s_bo = s_pos & (swa_block_size - 1)
                s_base = tl.reshape(
                    tl.gather(
                        s_tbl_base_f32, tl.reshape(rel_bi, [BLOCK_M * 128]), 0
                    ).to(tl.int32, bitcast=True),
                    [BLOCK_M, 128],
                )
                s_slot = tl.where(s_base >= 0, s_base + s_bo, -1)
                swa_bp = tl.make_block_ptr(
                    base=sparse_indices_ptr,
                    shape=(num_tokens, sparse_indices_stride),
                    strides=(sparse_indices_stride, 1),
                    offsets=(base_tok, 0),
                    block_shape=(BLOCK_M, 128),
                    order=(1, 0),
                )
                tl.store(swa_bp, s_slot)

                for k0 in range(0, PADDED_TOP_K, BLOCK_K):
                    if BLOCK_K == PADDED_TOP_K and prefill_topk_stride == PADDED_TOP_K:
                        flat_loc = tl.load(
                            prefill_topk_indices_ptr
                            + base_tok.to(tl.int64) * prefill_topk_stride
                            + flat_mk_offs
                        )
                    else:
                        in_bp = tl.make_block_ptr(
                            base=prefill_topk_indices_ptr,
                            shape=(num_tokens, PREFILL_TOPK_STRIDE),
                            strides=(prefill_topk_stride, 1),
                            offsets=(base_tok, k0),
                            block_shape=(BLOCK_M, BLOCK_K),
                            order=(1, 0),
                        )
                        flat_loc = tl.reshape(tl.load(in_bp), [BLOCK_M * BLOCK_K])
                    if COMP_SHIFT >= 1:
                        c_bi = tl.minimum(
                            (flat_loc >> COMP_SHIFT) & 0x7FFFFFFF,
                            TABLE_CAP - 1,
                        )
                    else:
                        c_bi = tl.where(
                            flat_loc < 0,
                            TABLE_CAP - 1,
                            tl.minimum(flat_loc, TABLE_CAP - 1),
                        )
                    c_base = tl.gather(c_tbl_base_f32, c_bi, 0).to(
                        tl.int32, bitcast=True
                    )
                    c_bo = flat_loc & (compressed_block_size - 1)
                    c_slot = tl.reshape(
                        tl.where(c_base >= 0, c_base + c_bo, -1),
                        [BLOCK_M, BLOCK_K],
                    )
                    out_bp = tl.make_block_ptr(
                        base=sparse_indices_ptr,
                        shape=(num_tokens, sparse_indices_stride),
                        strides=(sparse_indices_stride, 1),
                        offsets=(base_tok, SWA_TOTAL_WIDTH + k0),
                        block_shape=(BLOCK_M, BLOCK_K),
                        order=(1, 0),
                    )
                    tl.store(out_bp, c_slot)
            t_rem_start = main_end
        else:
            t_rem_start = t_first
    else:
        t_rem_start = t_first

    for tid in range(t_rem_start, t_last):
        tok_in_q = tid * BLOCK_M
        base_tok = qs + tok_in_q
        tok_vec = base_tok + m_offs
        tok_mask = tok_vec < qe
        pos0 = ctx_len + tok_in_q
        pos_vec = pos0 + m_offs
        topk_len_vec = tl.minimum((pos_vec + 1) >> RATIO_SHIFT, TOP_K)
        tl.store(
            sparse_topk_lens_ptr + tok_vec,
            SWA_TOTAL_WIDTH + topk_len_vec,
            mask=tok_mask,
        )
        swa_len_vec = tl.minimum(pos_vec + 1, WINDOW_SIZE)
        swa_start_vec = pos_vec - swa_len_vec + 1
        b_base = tl.maximum(pos0 - (WINDOW_SIZE - 1), 0) >> SWA_SHIFT
        s_tile = tl.load(
            swa_block_table_ptr
            + req_row * swa_block_table_stride
            + b_base
            + s_tbl_offs,
            mask=(b_base + s_tbl_offs) < SWA_COLS,
            other=-1,
        )
        s_tile_f32 = tl.where(s_tile >= 0, s_tile * swa_block_span, -1).to(
            tl.float32, bitcast=True
        )
        tok_rows = tok_vec.to(tl.int64)[:, None]
        for w0 in range(0, SWA_TOTAL_WIDTH, 128):
            w_offs = w0 + wo
            s_pos = tl.maximum(swa_start_vec[:, None] + w_offs[None, :], 0)
            rel_bi = tl.minimum(
                tl.maximum((s_pos >> SWA_SHIFT) - b_base, 0),
                SWA_TABLE_CAP - 1,
            )
            s_bo = s_pos & (swa_block_size - 1)
            s_base = tl.reshape(
                tl.gather(s_tile_f32, tl.reshape(rel_bi, [BLOCK_M * 128]), 0).to(
                    tl.int32, bitcast=True
                ),
                [BLOCK_M, 128],
            )
            s_slot = tl.where(
                (w_offs[None, :] < swa_len_vec[:, None]) & (s_base >= 0),
                s_base + s_bo,
                -1,
            )
            tl.store(
                sparse_indices_ptr + tok_rows * sparse_indices_stride + w_offs[None, :],
                s_slot,
                mask=tok_mask[:, None] & (w_offs[None, :] < SWA_TOTAL_WIDTH),
            )
        for k0 in range(0, PADDED_TOP_K, BLOCK_K):
            ko = k0 + tl.arange(0, BLOCK_K)
            in_ld = (
                tok_mask[:, None]
                & (ko[None, :] < PREFILL_TOPK_STRIDE)
                & (ko[None, :] < topk_len_vec[:, None])
            )
            loc = tl.load(
                prefill_topk_indices_ptr + tok_rows * prefill_topk_stride + ko[None, :],
                mask=in_ld,
                other=-1,
            )
            flat_loc = tl.reshape(loc, [BLOCK_M * BLOCK_K])
            raw_cbi = flat_loc >> COMP_SHIFT
            c_bi = tl.where(
                flat_loc < 0,
                TABLE_CAP - 1,
                tl.minimum(raw_cbi, TABLE_CAP - 1),
            )
            c_base = tl.reshape(
                tl.gather(c_tbl_base_f32, c_bi, 0).to(tl.int32, bitcast=True),
                [BLOCK_M, BLOCK_K],
            )
            c_bo = loc & (compressed_block_size - 1)
            c_slot = tl.where(
                (ko[None, :] < topk_len_vec[:, None]) & (c_base >= 0),
                c_base + c_bo,
                -1,
            )
            tl.store(
                sparse_indices_ptr
                + tok_rows * sparse_indices_stride
                + SWA_TOTAL_WIDTH
                + ko[None, :],
                c_slot,
                mask=tok_mask[:, None] & (ko[None, :] < PADDED_TOP_K),
            )


def _is_ub_overflow_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "ub overflow" in msg or "bishenghir pipeline" in msg


@lru_cache(maxsize=1)
def _ascend_sparse_policies() -> Dict[str, Tuple[int, int, int, int]]:
    policies: Dict[str, Tuple[int, int, int, int]] = {
        "persistent_1m": (4, 256, 1, 1),
        "persistent_swa": (16, 256, 1, 1),
        "persistent_large_prefill": (8, 512, 1, 1),
        "persistent_mixed_prefill": (16, 256, 1, 1),
        "persistent_default": (8, 256, 1, 1),
        "fallback_1d": (0, 256, 1, 1),
        "fallback_2d": (0, 256, 1, 1),
    }
    for prof in tuple(policies):
        cfgs = (
            runtime.get_tuned_config(f"build_flashinfer_mixed_sparse_indices_{prof}")
            or []
        )
        if cfgs:
            cfg = cfgs[0]
            kw = cfg.kwargs or {}
            bm = int(kw.get("BLOCK_M", policies[prof][0]))
            bk = int(
                kw.get("BLOCK_K") or kw.get("TOPK_BLOCK_SIZE") or policies[prof][1]
            )
            policies[prof] = (bm, bk, int(cfg.num_warps), int(cfg.num_stages))
    return policies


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
    logger.debug("GEMS_ASCEND BUILD_FLASHINFER_MIXED_SPARSE_INDICES")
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
    swa_shift = _pow2_shift(swa_block_size)
    comp_shift = _pow2_shift(compressed_block_size)
    ratio_shift = _pow2_shift(compress_ratio)
    swa_cols = swa_block_table.shape[1]
    comp_cols = compressed_block_table.shape[1]
    policies = _ascend_sparse_policies()

    # Keep ultra-low-latency direct 1D/2D launch for pure decode without HBM gather
    # (e.g., swa_decode1, c128_decode1, c128_decode64, c128_1m_decode64). Route all
    # causal pow2 block-table lookup workloads (prefill, mixed, and 1..N-token local
    # decode) through the persistent UB-gather kernel with COMP_COLS bounds checks.
    needs_ub_gather = mode != 1 or (valid_is_bool and decode_compressed_topk > 0)
    can_use_persistent = (
        needs_ub_gather
        and not noncausal
        and swa_shift >= 0
        and comp_shift >= 0
        and ratio_shift >= 0
        and swa_total_width <= 512
        and (padded_topk == 0 or comp_cols <= _ASCEND_MAX_UB_TABLE_CAP)
        and (
            mode == 1
            or swa_total_width <= (_ASCEND_SWA_UB_CAP - 1) * swa_block_size + 1
        )
    )

    if can_use_persistent:
        v_cores = _vector_core_count(device.index)
        num_reqs = seq_lens.shape[0]
        req_bm, cfg_bk, req_warps, req_stages = policies["persistent_large_prefill"]
        if (
            mode == 0
            and image_width == 0
            and 0 < padded_topk <= 1024
            and comp_cols < _ASCEND_MAX_UB_TABLE_CAP
            and 1 <= num_reqs <= v_cores
            and (window_size + req_bm) <= (_ASCEND_SWA_UB_CAP - 1) * swa_block_size
        ):
            req_bk = min(cfg_bk, max(32, triton.next_power_of_2(padded_topk)))
            req_table_cap = max(64, triton.next_power_of_2(comp_cols + 1))
            if req_table_cap <= _ASCEND_MAX_UB_TABLE_CAP:
                workers = max(1, v_cores // num_reqs)
                req_meta = (
                    sparse_indices.stride(0),
                    prefill_topk_indices.stride(0),
                    swa_block_table.stride(0),
                    swa_block_size,
                    swa_span,
                    compressed_block_table.stride(0),
                    compressed_block_size,
                    comp_span,
                    window_size,
                    swa_total_width,
                    topk,
                    padded_topk,
                    prefill_topk_indices.shape[1],
                    swa_shift,
                    comp_shift,
                    ratio_shift,
                    req_bm,
                    req_bk,
                    req_table_cap,
                    _ASCEND_SWA_UB_CAP,
                )
                try:
                    with torch_device_fn.device(device):
                        _ascend_prefill_req_kernel[(num_reqs, workers)](
                            sparse_indices,
                            sparse_topk_lens,
                            prefill_topk_indices,
                            query_start_loc,
                            seq_lens,
                            swa_block_table,
                            compressed_block_table,
                            num_tokens,
                            swa_cols,
                            comp_cols,
                            req_meta,
                            num_warps=req_warps,
                            num_stages=req_stages,
                        )
                    return sparse_indices, sparse_topk_lens
                except Exception as exc:
                    if not _is_ub_overflow_error(exc):
                        raise

        if comp_cols > 512 and mode != 0:
            block_m, block_k, num_warps, num_stages = policies["persistent_1m"]
        elif comp_cols > 1024:
            block_m, block_k, num_warps, num_stages = policies["persistent_1m"]
        elif padded_topk == 0:
            block_m, block_k, num_warps, num_stages = policies["persistent_swa"]
        elif num_prefill_tokens >= 512 and padded_topk <= 1024:
            block_m, block_k, num_warps, num_stages = policies[
                "persistent_mixed_prefill"
            ]
        else:
            block_m, block_k, num_warps, num_stages = policies["persistent_default"]

        dec_groups = (num_decode_tokens + block_m - 1) // block_m if mode != 0 else 0
        pref_groups = (num_prefill_tokens + block_m - 1) // block_m if mode != 1 else 0
        total_work = dec_groups + pref_groups
        cores = min(total_work, v_cores)
        blocks, extra = divmod(total_work, cores)
        table_cap = (
            max(64, triton.next_power_of_2(max(comp_cols, 1)))
            if padded_topk > 0
            else 64
        )
        asc_meta = (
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
            table_cap,
            _ASCEND_SWA_UB_CAP,
        )
        with torch_device_fn.device(device):
            _ascend_persistent_sparse_kernel[(cores,)](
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
                swa_cols,
                comp_cols,
                blocks,
                extra,
                asc_meta,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        return sparse_indices, sparse_topk_lens

    is_2d = padded_topk >= 1024 and not valid_is_bool and not noncausal
    if is_2d:
        _, block_k, num_warps, num_stages = policies["fallback_2d"]
        topk_block_size = 32
        window_block_size = triton.next_power_of_2(max(min(swa_total_width, 256), 1))
    else:
        _, cfg_blk, num_warps, num_stages = policies["fallback_1d"]
        max_topk_blk = max(triton.next_power_of_2(max(padded_topk, 1)), 32)
        topk_block_size = min(max_topk_blk, cfg_blk) if padded_topk > 0 else 32
        block_k = topk_block_size
        window_block_size = min(triton.next_power_of_2(max(swa_total_width, 1)), 512)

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
    gy = (padded_topk + block_k - 1) // block_k if is_2d else 1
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
                block_k,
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
