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

"""Enflame (GCU) Triton implementation of the Compressor operator.

The public interface matches the vLLM Ascend custom operator:

    torch.ops._C_ascend.compressor(
        x, wkv, wgate, state_cache, ape, norm_weight, rope_sin, rope_cos,
        state_block_table, cu_seqlens, seqused, start_pos,
        rope_head_dim, cmp_ratio, coff, norm_eps, rotary_mode, cache_mode,
    )

The pipeline runs as separate Triton kernels:
1. project x with wkv and wgate into a contiguous fp32 workspace;
2. write the projected kv/score states into state_cache;
3. read complete compression groups from state_cache and apply the
   softmax-weighted reduction;
4. apply RMSNorm and RoPE, casting to the input dtype.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable, Iterable, Sequence

import torch
import triton
import triton.language as tl

PROJECT_PROGRAMS = 48
STATE_UPDATE_PROGRAMS = 48
COMPRESS_PROGRAMS = 48
POSTPROCESS_PROGRAMS = 48

PROJECT_BLOCK_M = 64
PROJECT_BLOCK_N = 64
PROJECT_BLOCK_K = 64
STATE_UPDATE_BLOCK_K = 256
COMPRESS_INNER_G = 8
COMPRESS_MAX_BLOCK_D = 128
POSTPROCESS_MAX_BLOCK_D = 128


@triton.jit(do_not_specialize=["n_elements", "num_progs"])
def _zero_kernel(out_ptr, n_elements, num_progs, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    n_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
    zero = tl.zeros((BLOCK_SIZE,), dtype=out_ptr.dtype.element_ty)
    for block in range(pid, n_blocks, num_progs):
        offs = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        tl.store(out_ptr + offs, zero, mask=offs < n_elements)


@triton.jit(
    do_not_specialize=[
        "T",
        "H",
        "P",
        "total_tiles",
        "num_progs",
        "x_outer_period",
        "stride_x_outer",
        "stride_x_inner",
        "stride_x_h",
        "stride_wkv_o",
        "stride_wkv_h",
        "stride_wgate_o",
        "stride_wgate_h",
    ]
)
def _project_kernel(
    x_ptr,
    wkv_ptr,
    wgate_ptr,
    out_ptr,
    T,
    H,
    P,
    total_tiles,
    num_progs,
    x_outer_period,
    stride_x_outer,
    stride_x_inner,
    stride_x_h,
    stride_wkv_o,
    stride_wkv_h,
    stride_wgate_o,
    stride_wgate_h,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(P, BLOCK_N)
    for tile in range(pid, total_tiles, num_progs):
        pid_m = tile // num_n
        pid_n = tile - pid_m * num_n
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        outer = offs_m // x_outer_period
        inner = offs_m - outer * x_outer_period
        x_row_base = outer * stride_x_outer + inner * stride_x_inner
        m_mask = offs_m < T
        n_mask = offs_n < P
        acc_kv = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, H, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < H
            x = tl.load(
                x_ptr + x_row_base[:, None] + offs_k[None, :] * stride_x_h,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_kv = tl.load(
                wkv_ptr
                + offs_n[None, :] * stride_wkv_o
                + offs_k[:, None] * stride_wkv_h,
                mask=n_mask[None, :] & k_mask[:, None],
                other=0.0,
            )
            w_gate = tl.load(
                wgate_ptr
                + offs_n[None, :] * stride_wgate_o
                + offs_k[:, None] * stride_wgate_h,
                mask=n_mask[None, :] & k_mask[:, None],
                other=0.0,
            )
            acc_kv = tl.dot(x, w_kv, acc_kv, out_dtype=tl.float32)
            acc_gate = tl.dot(x, w_gate, acc_gate, out_dtype=tl.float32)
        out_mask = m_mask[:, None] & n_mask[None, :]
        row_off = offs_m[:, None] * (2 * P)
        tl.store(out_ptr + row_off + offs_n[None, :], acc_kv, mask=out_mask)
        tl.store(out_ptr + row_off + P + offs_n[None, :], acc_gate, mask=out_mask)


@triton.jit
def _lookup_cache_block(
    table_ptr,
    b_idx,
    position,
    block_size_cache,
    state_blocks,
    table_width,
    table_stride_0,
    table_stride_1,
    HAS_BLOCK_TABLE: tl.constexpr,
):
    blk = position // block_size_cache
    valid = (position >= 0) & (blk >= 0) & (blk < state_blocks)
    cache_block = blk
    if HAS_BLOCK_TABLE:
        in_tbl = (blk >= 0) & (blk < table_width)
        safe_blk = tl.where(in_tbl, blk, 0)
        page = tl.load(
            table_ptr + b_idx * table_stride_0 + safe_blk * table_stride_1,
            mask=in_tbl,
            other=0,
        )
        cache_block = page
        valid = in_tbl & (page > 0) & (page < state_blocks) & (position >= 0)
    return valid, cache_block


@triton.jit(
    do_not_specialize=[
        "B",
        "P",
        "max_s",
        "cmp_ratio",
        "block_size_cache",
        "state_blocks",
        "table_width",
        "num_progs",
        "state_stride_0",
        "state_stride_1",
        "state_stride_2",
        "table_stride_0",
        "table_stride_1",
        "ape_stride_0",
        "ape_stride_1",
    ]
)
def _update_state_kernel(
    state_proj_ptr,
    state_cache_ptr,
    table_ptr,
    start_pos_ptr,
    ape_ptr,
    token_bases_ptr,
    seq_used_ptr,
    B,
    P,
    max_s,
    cmp_ratio,
    block_size_cache,
    state_blocks,
    table_width,
    num_progs,
    state_stride_0,
    state_stride_1,
    state_stride_2,
    table_stride_0,
    table_stride_1,
    ape_stride_0,
    ape_stride_1,
    HAS_BLOCK_TABLE: tl.constexpr,
    HAS_START_POS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    s0 = state_stride_0.to(tl.int64)
    s1 = state_stride_1.to(tl.int64)
    s2 = state_stride_2.to(tl.int64)
    for b_idx in range(B):
        token_base = tl.load(token_bases_ptr + b_idx)
        seq_len = tl.load(seq_used_ptr + b_idx)
        start = tl.full((), 0, dtype=tl.int32)
        if HAS_START_POS:
            start = tl.load(start_pos_ptr + b_idx)
        for local_t in range(pid, max_s, num_progs):
            if local_t < seq_len:
                pos = start + local_t
                blk = pos // block_size_cache
                valid = (pos >= 0) & (blk >= 0) & (blk < state_blocks)
                cache_block = blk
                if HAS_BLOCK_TABLE:
                    in_tbl = (blk >= 0) & (blk < table_width)
                    safe_blk = tl.where(in_tbl, blk, 0)
                    page = tl.load(
                        table_ptr + b_idx * table_stride_0 + safe_blk * table_stride_1,
                        mask=in_tbl,
                        other=0,
                    )
                    cache_block = page
                    valid = in_tbl & (page > 0) & (page < state_blocks) & (pos >= 0)
                if valid:
                    block_off = pos - blk * block_size_cache
                    src_row = (token_base + local_t) * (2 * P)
                    dst_base = (
                        cache_block.to(tl.int64) * s0 + block_off.to(tl.int64) * s1
                    )
                    ape_row = pos - (pos // cmp_ratio) * cmp_ratio
                    for k0 in range(0, P, BLOCK_K):
                        kk = k0 + offs_k
                        k_mask = kk < P
                        kv = tl.load(
                            state_proj_ptr + src_row + kk,
                            mask=k_mask,
                            other=0.0,
                        )
                        score = tl.load(
                            state_proj_ptr + src_row + P + kk,
                            mask=k_mask,
                            other=0.0,
                        )
                        ape = tl.load(
                            ape_ptr + ape_row * ape_stride_0 + kk * ape_stride_1,
                            mask=k_mask,
                            other=0.0,
                        ).to(tl.float32)
                        kk64 = kk.to(tl.int64)
                        tl.store(
                            state_cache_ptr + dst_base + kk64 * s2,
                            kv.to(state_cache_ptr.dtype.element_ty),
                            mask=k_mask,
                        )
                        tl.store(
                            state_cache_ptr + dst_base + (P + kk).to(tl.int64) * s2,
                            (score + ape).to(state_cache_ptr.dtype.element_ty),
                            mask=k_mask,
                        )


@triton.jit(
    do_not_specialize=[
        "B",
        "max_groups",
        "D",
        "P",
        "cmp_ratio",
        "block_size_cache",
        "state_blocks",
        "table_width",
        "num_progs",
        "state_stride_0",
        "state_stride_1",
        "state_stride_2",
        "table_stride_0",
        "table_stride_1",
    ]
)
def _compress_kernel(
    state_cache_ptr,
    table_ptr,
    start_pos_ptr,
    comp_ptr,
    output_bases_ptr,
    n_groups_ptr,
    B,
    max_groups,
    D,
    P,
    cmp_ratio,
    block_size_cache,
    state_blocks,
    table_width,
    num_progs,
    state_stride_0,
    state_stride_1,
    state_stride_2,
    table_stride_0,
    table_stride_1,
    HAS_BLOCK_TABLE: tl.constexpr,
    HAS_START_POS: tl.constexpr,
    COFF: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INNER_G: tl.constexpr,
):
    pid = tl.program_id(0)
    total_tasks = B * max_groups
    NEG_INF: tl.constexpr = -3.4028234663852886e38
    s0 = state_stride_0.to(tl.int64)
    s1 = state_stride_1.to(tl.int64)
    s2 = state_stride_2.to(tl.int64)
    for task in range(pid, total_tasks, num_progs):
        b_idx = task // max_groups
        local_g = task - b_idx * max_groups
        n_groups = tl.load(n_groups_ptr + b_idx)
        if local_g < n_groups:
            output_base = tl.load(output_bases_ptr + b_idx)
            start = tl.full((), 0, dtype=tl.int32)
            if HAS_START_POS:
                start = tl.load(start_pos_ptr + b_idx)
            group_anchor = start + local_g * cmp_ratio
            group_start = (group_anchor // cmp_ratio) * cmp_ratio
            out_row = output_base + local_g
            for d_base in range(0, D, BLOCK_D):
                d = d_base + tl.arange(0, BLOCK_D)
                valid_d = d < D
                score_max = tl.full((BLOCK_D,), NEG_INF, dtype=tl.float32)
                comp = tl.zeros((BLOCK_D,), dtype=tl.float32)
                denom = tl.zeros((BLOCK_D,), dtype=tl.float32)
                if COFF == 2:
                    d64 = d.to(tl.int64)
                    left_sc_ch = (P + d).to(tl.int64)
                    right_kv_ch = (D + d).to(tl.int64)
                    right_sc_ch = (P + D + d).to(tl.int64)
                    for g_base in range(0, cmp_ratio, INNER_G):
                        rng = g_base + tl.arange(0, INNER_G)
                        valid_g = rng < cmp_ratio
                        left_pos = group_start - cmp_ratio + rng
                        right_pos = group_start + rng
                        left_ok, left_cb = _lookup_cache_block(
                            table_ptr,
                            b_idx,
                            left_pos,
                            block_size_cache,
                            state_blocks,
                            table_width,
                            table_stride_0,
                            table_stride_1,
                            HAS_BLOCK_TABLE,
                        )
                        right_ok, right_cb = _lookup_cache_block(
                            table_ptr,
                            b_idx,
                            right_pos,
                            block_size_cache,
                            state_blocks,
                            table_width,
                            table_stride_0,
                            table_stride_1,
                            HAS_BLOCK_TABLE,
                        )
                        left_ok = left_ok & valid_g
                        right_ok = right_ok & valid_g
                        left_blk = left_pos // block_size_cache
                        left_off = left_pos - left_blk * block_size_cache
                        right_blk = right_pos // block_size_cache
                        right_off = right_pos - right_blk * block_size_cache
                        left_base_off = (
                            left_cb.to(tl.int64) * s0 + left_off.to(tl.int64) * s1
                        )
                        right_base_off = (
                            right_cb.to(tl.int64) * s0 + right_off.to(tl.int64) * s1
                        )
                        left_base_off = tl.where(left_ok, left_base_off, 0)
                        right_base_off = tl.where(right_ok, right_base_off, 0)
                        left_base = left_base_off[:, None]
                        right_base = right_base_off[:, None]
                        left_mask = left_ok[:, None] & valid_d[None, :]
                        right_mask = right_ok[:, None] & valid_d[None, :]
                        kv_l = tl.load(
                            state_cache_ptr + left_base + d64[None, :] * s2,
                            mask=left_mask,
                            other=0.0,
                        ).to(tl.float32)
                        sc_l = tl.load(
                            state_cache_ptr + left_base + left_sc_ch[None, :] * s2,
                            mask=left_mask,
                            other=NEG_INF,
                        ).to(tl.float32)
                        kv_r = tl.load(
                            state_cache_ptr + right_base + right_kv_ch[None, :] * s2,
                            mask=right_mask,
                            other=0.0,
                        ).to(tl.float32)
                        sc_r = tl.load(
                            state_cache_ptr + right_base + right_sc_ch[None, :] * s2,
                            mask=right_mask,
                            other=NEG_INF,
                        ).to(tl.float32)
                        chunk_max = tl.maximum(
                            tl.max(sc_l, axis=0), tl.max(sc_r, axis=0)
                        )
                        new_max = tl.maximum(score_max, chunk_max)
                        scale = tl.exp(score_max - new_max)
                        comp = comp * scale
                        denom = denom * scale
                        score_max = new_max
                        w_l = tl.exp(sc_l - score_max[None, :])
                        w_r = tl.exp(sc_r - score_max[None, :])
                        comp += tl.sum(w_l * kv_l, axis=0) + tl.sum(w_r * kv_r, axis=0)
                        denom += tl.sum(w_l, axis=0) + tl.sum(w_r, axis=0)
                else:
                    d64 = d.to(tl.int64)
                    sc_ch = (P + d).to(tl.int64)
                    for g_base in range(0, cmp_ratio, INNER_G):
                        bg = g_base + tl.arange(0, INNER_G)
                        valid_g = bg < cmp_ratio
                        pos = group_start + bg
                        ok, cache_block = _lookup_cache_block(
                            table_ptr,
                            b_idx,
                            pos,
                            block_size_cache,
                            state_blocks,
                            table_width,
                            table_stride_0,
                            table_stride_1,
                            HAS_BLOCK_TABLE,
                        )
                        ok = ok & valid_g
                        blk = pos // block_size_cache
                        off = pos - blk * block_size_cache
                        base_off = cache_block.to(tl.int64) * s0 + off.to(tl.int64) * s1
                        base_off = tl.where(ok, base_off, 0)
                        base = base_off[:, None]
                        mask = ok[:, None] & valid_d[None, :]
                        kv = tl.load(
                            state_cache_ptr + base + d64[None, :] * s2,
                            mask=mask,
                            other=0.0,
                        ).to(tl.float32)
                        score = tl.load(
                            state_cache_ptr + base + sc_ch[None, :] * s2,
                            mask=mask,
                            other=NEG_INF,
                        ).to(tl.float32)
                        chunk_max = tl.max(score, axis=0)
                        new_max = tl.maximum(score_max, chunk_max)
                        scale = tl.exp(score_max - new_max)
                        comp = comp * scale
                        denom = denom * scale
                        score_max = new_max
                        weight = tl.exp(score - score_max[None, :])
                        comp += tl.sum(weight * kv, axis=0)
                        denom += tl.sum(weight, axis=0)
                comp_final = tl.where(denom > 0, comp / denom, 0.0)
                tl.store(
                    comp_ptr + out_row * D + d,
                    comp_final,
                    mask=valid_d,
                )


@triton.jit(
    do_not_specialize=[
        "B",
        "max_groups",
        "num_progs",
        "rope_period",
        "rs_stride_outer",
        "rs_stride_inner",
        "rs_stride_col",
        "rc_stride_outer",
        "rc_stride_inner",
        "rc_stride_col",
        "norm_w_stride",
        "inv_d",
        "norm_eps",
    ]
)
def _postprocess_kernel(
    comp_ptr,
    norm_weight_ptr,
    rope_sin_ptr,
    rope_cos_ptr,
    output_ptr,
    output_bases_ptr,
    n_groups_ptr,
    B,
    max_groups,
    num_progs,
    rope_period,
    rs_stride_outer,
    rs_stride_inner,
    rs_stride_col,
    rc_stride_outer,
    rc_stride_inner,
    rc_stride_col,
    norm_w_stride,
    inv_d,
    norm_eps,
    D: tl.constexpr,
    ROTARY_MODE: tl.constexpr,
    ROPE_HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    pid = tl.program_id(0)
    total_tasks = B * max_groups
    out_ty: tl.constexpr = output_ptr.dtype.element_ty
    prefix_len: tl.constexpr = D - ROPE_HEAD_DIM if ROPE_HEAD_DIM > 0 else D
    for task in range(pid, total_tasks, num_progs):
        b_idx = task // max_groups
        local_g = task - b_idx * max_groups
        n_groups = tl.load(n_groups_ptr + b_idx)
        if local_g < n_groups:
            row = tl.load(output_bases_ptr + b_idx) + local_g
            ss_vec = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for d_base in range(0, D, BLOCK_D):
                d = d_base + tl.arange(0, BLOCK_D)
                mask = d < D
                x = tl.load(
                    comp_ptr + row * D + d,
                    mask=mask,
                    other=0.0,
                )
                ss_vec += tl.where(mask, x * x, 0.0)
            ss = tl.sum(ss_vec, axis=0)
            rstd = 1.0 / tl.sqrt(ss * inv_d + norm_eps)
            for d_base in range(0, D, BLOCK_D):
                d = d_base + tl.arange(0, BLOCK_D)
                mask = d < D
                x = tl.load(
                    comp_ptr + row * D + d,
                    mask=mask,
                    other=0.0,
                )
                w = tl.load(
                    norm_weight_ptr + d * norm_w_stride,
                    mask=mask,
                    other=1.0,
                ).to(tl.float32)
                y = x * rstd * w
                if ROPE_HEAD_DIM > 0:
                    store_mask = mask & (d < prefix_len)
                else:
                    store_mask = mask
                tl.store(
                    output_ptr + row * D + d,
                    y.to(out_ty),
                    mask=store_mask,
                )
            if ROPE_HEAD_DIM > 0:
                half: tl.constexpr = ROPE_HEAD_DIM // 2
                i = tl.arange(0, BLOCK_HALF)
                i_mask = i < half
                outer = row // rope_period
                inner = row - outer * rope_period
                rs_base = outer * rs_stride_outer + inner * rs_stride_inner
                rc_base = outer * rc_stride_outer + inner * rc_stride_inner
                if ROTARY_MODE == 2:
                    e_col = 2 * i
                    o_col = 2 * i + 1
                    e_off = prefix_len + e_col
                    o_off = prefix_len + o_col
                    xe = tl.load(
                        comp_ptr + row * D + e_off,
                        mask=i_mask,
                        other=0.0,
                    )
                    xo = tl.load(
                        comp_ptr + row * D + o_off,
                        mask=i_mask,
                        other=0.0,
                    )
                    we = tl.load(
                        norm_weight_ptr + e_off * norm_w_stride,
                        mask=i_mask,
                        other=1.0,
                    ).to(tl.float32)
                    wo = tl.load(
                        norm_weight_ptr + o_off * norm_w_stride,
                        mask=i_mask,
                        other=1.0,
                    ).to(tl.float32)
                    xe = xe * rstd * we
                    xo = xo * rstd * wo
                    sin_e = tl.load(
                        rope_sin_ptr + rs_base + e_col * rs_stride_col,
                        mask=i_mask,
                        other=0.0,
                    ).to(tl.float32)
                    cos_e = tl.load(
                        rope_cos_ptr + rc_base + e_col * rc_stride_col,
                        mask=i_mask,
                        other=1.0,
                    ).to(tl.float32)
                    sin_o = tl.load(
                        rope_sin_ptr + rs_base + o_col * rs_stride_col,
                        mask=i_mask,
                        other=0.0,
                    ).to(tl.float32)
                    cos_o = tl.load(
                        rope_cos_ptr + rc_base + o_col * rc_stride_col,
                        mask=i_mask,
                        other=1.0,
                    ).to(tl.float32)
                    out_e = xe * cos_e - xo * sin_e
                    out_o = xo * cos_o + xe * sin_o
                    tl.store(
                        output_ptr + row * D + e_off,
                        out_e.to(out_ty),
                        mask=i_mask,
                    )
                    tl.store(
                        output_ptr + row * D + o_off,
                        out_o.to(out_ty),
                        mask=i_mask,
                    )
                else:
                    a_col = i
                    b_col = i + half
                    a_off = prefix_len + a_col
                    b_off = prefix_len + b_col
                    xa = tl.load(
                        comp_ptr + row * D + a_off,
                        mask=i_mask,
                        other=0.0,
                    )
                    xb = tl.load(
                        comp_ptr + row * D + b_off,
                        mask=i_mask,
                        other=0.0,
                    )
                    wa = tl.load(
                        norm_weight_ptr + a_off * norm_w_stride,
                        mask=i_mask,
                        other=1.0,
                    ).to(tl.float32)
                    wb = tl.load(
                        norm_weight_ptr + b_off * norm_w_stride,
                        mask=i_mask,
                        other=1.0,
                    ).to(tl.float32)
                    xa = xa * rstd * wa
                    xb = xb * rstd * wb
                    sin_a = tl.load(
                        rope_sin_ptr + rs_base + a_col * rs_stride_col,
                        mask=i_mask,
                        other=0.0,
                    ).to(tl.float32)
                    cos_a = tl.load(
                        rope_cos_ptr + rc_base + a_col * rc_stride_col,
                        mask=i_mask,
                        other=1.0,
                    ).to(tl.float32)
                    sin_b = tl.load(
                        rope_sin_ptr + rs_base + b_col * rs_stride_col,
                        mask=i_mask,
                        other=0.0,
                    ).to(tl.float32)
                    cos_b = tl.load(
                        rope_cos_ptr + rc_base + b_col * rc_stride_col,
                        mask=i_mask,
                        other=1.0,
                    ).to(tl.float32)
                    out_a = xa * cos_a - xb * sin_a
                    out_b = xb * cos_b + xa * sin_b
                    tl.store(
                        output_ptr + row * D + a_off,
                        out_a.to(out_ty),
                        mask=i_mask,
                    )
                    tl.store(
                        output_ptr + row * D + b_off,
                        out_b.to(out_ty),
                        mask=i_mask,
                    )


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b if a > 0 else 0


def _compressed_group_count(start: int, used: int, cmp_ratio: int) -> int:
    used = max(int(used), 0)
    start = int(start)
    return max((start + used) // cmp_ratio - start // cmp_ratio, 0)


def _as_int_list(value, length: int | None = None, default: int = 0) -> list[int]:
    if value is None:
        if length is None:
            return []
        return [default for _ in range(length)]
    if torch.is_tensor(value):
        vals = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        vals = list(value)
    else:
        if length is None:
            return [int(value)]
        return [int(value) for _ in range(length)]
    vals = [int(v) for v in vals]
    if length is not None:
        if len(vals) < length:
            vals.extend([default] * (length - len(vals)))
        vals = vals[:length]
    return vals


def _build_batch_meta(
    x: torch.Tensor,
    rope_sin: torch.Tensor,
    state_block_table: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    seqused: torch.Tensor | None,
    start_pos: torch.Tensor | None,
    cmp_ratio: int,
) -> tuple[list[int], list[int], list[int], list[int], tuple[int, ...], int, int]:
    if x.dim() == 3:
        batch, seq_len, _ = x.shape
        token_bases = [b * seq_len for b in range(batch)]
        seq_lens = [seq_len for _ in range(batch)]
        seq_used = (
            _as_int_list(seqused, batch, seq_len)
            if seqused is not None
            else seq_lens[:]
        )
        start_vals = _as_int_list(start_pos, batch, 0)
        out_per_batch = _ceil_div(seq_len, cmp_ratio)
        output_shape = (batch, out_per_batch, 0)
        flat_rows = batch * out_per_batch
        return (
            token_bases,
            seq_lens,
            seq_used,
            start_vals,
            output_shape,
            flat_rows,
            out_per_batch,
        )

    total_tokens = x.shape[0]
    if cu_seqlens is not None:
        cu_vals = _as_int_list(cu_seqlens)
        batch = max(len(cu_vals) - 1, 0)
        token_bases = cu_vals[:-1]
        seq_lens = [max(cu_vals[i + 1] - cu_vals[i], 0) for i in range(batch)]
    elif state_block_table is not None:
        batch = int(state_block_table.shape[0])
        if batch != 1:
            raise ValueError(
                "cu_seqlens is required for 2D x when batch size is greater than 1"
            )
        token_bases = [0]
        seq_lens = [total_tokens]
    else:
        batch = 1
        token_bases = [0]
        seq_lens = [total_tokens]

    seq_used = _as_int_list(seqused, batch, 0) if seqused is not None else seq_lens[:]
    start_vals = _as_int_list(start_pos, batch, 0)
    flat_rows = int(rope_sin.shape[0])
    output_shape = (flat_rows, 0)
    return token_bases, seq_lens, seq_used, start_vals, output_shape, flat_rows, 0


@dataclass(frozen=True)
class CompressorBatchMetadata:
    """Host-derived metadata that never requires a device-to-CPU copy."""

    token_bases: tuple[int, ...]
    seq_used: tuple[int, ...]
    start_vals: tuple[int, ...]
    output_bases: tuple[int, ...]
    max_groups: tuple[int, ...]
    flat_rows: int
    out_per_batch: int
    cursor: int


def _host_int_tuple(
    value: Sequence[int] | torch.Tensor | int | None,
    length: int | None = None,
    default: int = 0,
) -> tuple[int, ...]:
    if value is None:
        return () if length is None else (default,) * length
    if torch.is_tensor(value):
        if value.device.type != "cpu":
            raise ValueError(
                "CPU metadata must be supplied from host memory; implicit "
                "device-to-CPU copies are disabled"
            )
        values = value.reshape(-1).tolist()
    elif isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        values = list(value)
    else:
        values = [int(value)] if length is None else [int(value)] * length
    values = [int(item) for item in values]
    if length is not None:
        values = (values + [default] * max(length - len(values), 0))[:length]
    return tuple(values)


def build_compressor_metadata(
    *,
    x_shape: Sequence[int],
    rope_rows: int,
    state_block_table_batch: int | None,
    cu_seqlens: Sequence[int] | torch.Tensor | None,
    seqused: Sequence[int] | torch.Tensor | None,
    start_pos: Sequence[int] | torch.Tensor | int | None,
    cmp_ratio: int,
) -> CompressorBatchMetadata:
    """Build reusable compressor metadata entirely from CPU values."""
    x_shape = tuple(int(dim) for dim in x_shape)
    if len(x_shape) not in (2, 3):
        raise ValueError(f"x_shape must have rank 2 or 3, got {x_shape}")
    if cmp_ratio <= 0:
        raise ValueError("cmp_ratio should be greater than 0")

    if len(x_shape) == 3:
        batch, seq_len, _ = x_shape
        token_bases = tuple(batch_idx * seq_len for batch_idx in range(batch))
        seq_used = (
            _host_int_tuple(seqused, batch, seq_len)
            if seqused is not None
            else (seq_len,) * batch
        )
        start_vals = _host_int_tuple(start_pos, batch, 0)
        out_per_batch = _ceil_div(seq_len, cmp_ratio)
        flat_rows = batch * out_per_batch
        output_bases = tuple(batch_idx * out_per_batch for batch_idx in range(batch))
        max_groups = tuple(
            min(_compressed_group_count(start, used, cmp_ratio), out_per_batch)
            for start, used in zip(start_vals, seq_used)
        )
    else:
        total_tokens = x_shape[0]
        if cu_seqlens is not None:
            cu_vals = _host_int_tuple(cu_seqlens)
            batch = max(len(cu_vals) - 1, 0)
            token_bases = cu_vals[:-1]
            seq_lens = tuple(
                max(cu_vals[idx + 1] - cu_vals[idx], 0) for idx in range(batch)
            )
        elif state_block_table_batch is not None:
            batch = int(state_block_table_batch)
            if batch != 1:
                raise ValueError(
                    "cu_seqlens is required for 2D x when batch size is greater than 1"
                )
            token_bases = (0,)
            seq_lens = (total_tokens,)
        else:
            batch = 1
            token_bases = (0,)
            seq_lens = (total_tokens,)

        seq_used = (
            _host_int_tuple(seqused, batch, 0) if seqused is not None else seq_lens
        )
        start_vals = _host_int_tuple(start_pos, batch, 0)
        flat_rows = int(rope_rows)
        out_per_batch = 0
        output_bases_list = []
        max_groups_list = []
        cursor = 0
        for start, used in zip(start_vals, seq_used):
            output_bases_list.append(cursor)
            groups = _compressed_group_count(start, used, cmp_ratio)
            groups = max(min(groups, flat_rows - cursor), 0)
            max_groups_list.append(groups)
            cursor += groups
        output_bases = tuple(output_bases_list)
        max_groups = tuple(max_groups_list)

    return CompressorBatchMetadata(
        token_bases=tuple(token_bases),
        seq_used=tuple(seq_used),
        start_vals=tuple(start_vals),
        output_bases=tuple(output_bases),
        max_groups=tuple(max_groups),
        flat_rows=flat_rows,
        out_per_batch=out_per_batch,
        cursor=sum(max_groups),
    )


@dataclass
class CompressorWorkspace:
    token_bases: tuple[int, ...]
    seq_used: tuple[int, ...]
    start_vals: tuple[int, ...]
    output_bases: tuple[int, ...]
    max_groups: tuple[int, ...]
    flat_rows: int
    out_per_batch: int
    cursor: int
    output: torch.Tensor
    state_proj: torch.Tensor
    comp: torch.Tensor | None
    token_bases_t: torch.Tensor
    seq_used_t: torch.Tensor
    output_bases_t: torch.Tensor
    n_groups_t: torch.Tensor
    launches: tuple[Callable[[], None], ...] = ()


def _validate_compressor_inputs(
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    state_cache: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    *,
    rope_head_dim: int,
    cmp_ratio: int,
    coff: int,
    rotary_mode: int,
    cache_mode: int,
) -> None:
    if x.dim() not in (2, 3):
        raise ValueError(f"x dim num[{x.dim()}] should be 2 or 3")
    if rope_sin.dim() != x.dim() or rope_cos.dim() != x.dim():
        raise ValueError("rope_sin and rope_cos dim must match x dim")
    if cmp_ratio <= 0:
        raise ValueError("cmp_ratio should be greater than 0")
    if coff not in (1, 2):
        raise ValueError("coff must be 1 or 2")
    if rotary_mode not in (1, 2):
        raise ValueError("rotary_mode must be 1 or 2")
    if cache_mode != 1:
        raise ValueError("only cache_mode=1 is supported")

    hidden_size = x.shape[-1]
    head_dim = int(norm_weight.shape[0])
    if head_dim <= 0 or head_dim & (head_dim - 1):
        raise ValueError(f"head_dim[{head_dim}] must be a positive power of two")
    projection_dim = coff * head_dim
    expected_weight_shape = (projection_dim, hidden_size)
    if wkv.shape != expected_weight_shape or wgate.shape != expected_weight_shape:
        raise ValueError(
            f"wkv/wgate must be {expected_weight_shape}, got "
            f"{tuple(wkv.shape)} and {tuple(wgate.shape)}"
        )
    if state_cache.dim() != 3 or state_cache.shape[2] < 2 * projection_dim:
        raise ValueError(
            "state_cache must have shape [blocks, block_size, at least 2 * coff * head_dim]"
        )
    if ape.dim() != 2 or ape.shape[0] < cmp_ratio or ape.shape[1] < projection_dim:
        raise ValueError(
            f"ape must have at least shape ({cmp_ratio}, {projection_dim})"
        )
    if rope_head_dim < 0 or rope_head_dim > head_dim:
        raise ValueError("rope_head_dim must be between 0 and head_dim")
    if rope_sin.shape[-1] != rope_head_dim or rope_cos.shape[-1] != rope_head_dim:
        raise ValueError(
            f"rope_sin and rope_cos last dimension must equal rope_head_dim={rope_head_dim}"
        )


def prepare_compressor_workspace(
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    state_cache: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    state_block_table: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    seqused: torch.Tensor | None = None,
    start_pos: torch.Tensor | None = None,
    rope_head_dim: int = 64,
    cmp_ratio: int = 128,
    coff: int = 1,
    norm_eps: float = 1e-6,
    rotary_mode: int = 2,
    cache_mode: int = 1,
    metadata: CompressorBatchMetadata | None = None,
    out: torch.Tensor | None = None,
) -> CompressorWorkspace:
    """Prepare metadata, output, temporary storage, and bound eager launches."""
    _validate_compressor_inputs(
        x,
        wkv,
        wgate,
        state_cache,
        ape,
        norm_weight,
        rope_sin,
        rope_cos,
        rope_head_dim=rope_head_dim,
        cmp_ratio=cmp_ratio,
        coff=coff,
        rotary_mode=rotary_mode,
        cache_mode=cache_mode,
    )

    if metadata is None:
        token_bases, _, seq_used, start_vals, _, flat_rows, out_per_batch = (
            _build_batch_meta(
                x,
                rope_sin,
                state_block_table,
                cu_seqlens,
                seqused,
                start_pos,
                cmp_ratio,
            )
        )
        metadata = build_compressor_metadata(
            x_shape=tuple(x.shape),
            rope_rows=flat_rows,
            state_block_table_batch=(
                int(state_block_table.shape[0])
                if state_block_table is not None
                else None
            ),
            cu_seqlens=(
                tuple(token_bases) + (x.shape[0],)
                if x.dim() == 2 and cu_seqlens is not None
                else None
            ),
            seqused=seq_used,
            start_pos=start_vals,
            cmp_ratio=cmp_ratio,
        )

    token_bases = metadata.token_bases
    seq_used = metadata.seq_used
    start_vals = metadata.start_vals
    output_bases = metadata.output_bases
    max_groups = metadata.max_groups
    flat_rows = metadata.flat_rows
    out_per_batch = metadata.out_per_batch
    hidden_size = x.shape[-1]
    head_dim = int(norm_weight.shape[0])
    proj_dim = coff * head_dim
    total_tokens = x.numel() // hidden_size

    if x.dim() == 3:
        final_shape = (len(token_bases), out_per_batch, head_dim)
    else:
        final_shape = (flat_rows, head_dim)

    if out is None:
        output = torch.empty(final_shape, device=x.device, dtype=x.dtype)
    else:
        if (
            tuple(out.shape) != final_shape
            or out.device != x.device
            or out.dtype != x.dtype
        ):
            raise ValueError(
                f"out must have shape {final_shape}, device {x.device}, and dtype {x.dtype}"
            )
        output = out

    state_proj = torch.empty(
        (total_tokens, 2 * proj_dim), device=x.device, dtype=torch.float32
    )
    comp = (
        torch.empty((flat_rows, head_dim), device=x.device, dtype=torch.float32)
        if flat_rows > 0
        else None
    )

    def int32_tensor(values):
        return torch.tensor(values, device=x.device, dtype=torch.int32)

    workspace = CompressorWorkspace(
        token_bases=tuple(token_bases),
        seq_used=tuple(seq_used),
        start_vals=tuple(start_vals),
        output_bases=tuple(output_bases),
        max_groups=tuple(max_groups),
        flat_rows=flat_rows,
        out_per_batch=out_per_batch,
        cursor=metadata.cursor,
        output=output,
        state_proj=state_proj,
        comp=comp,
        token_bases_t=int32_tensor(token_bases),
        seq_used_t=int32_tensor(seq_used),
        output_bases_t=int32_tensor(output_bases),
        n_groups_t=int32_tensor(max_groups),
    )
    workspace.launches = _bind_compressor_launches(
        workspace,
        x=x,
        wkv=wkv,
        wgate=wgate,
        state_cache=state_cache,
        ape=ape,
        norm_weight=norm_weight,
        rope_sin=rope_sin,
        rope_cos=rope_cos,
        state_block_table=state_block_table,
        start_pos=start_pos,
        rope_head_dim=rope_head_dim,
        cmp_ratio=cmp_ratio,
        coff=coff,
        norm_eps=norm_eps,
        rotary_mode=rotary_mode,
    )
    return workspace


def _bound_zero_launch(tensor: torch.Tensor) -> Callable[[], None] | None:
    if tensor.numel() == 0:
        return None
    block = 1024
    grid_size = min(triton.cdiv(tensor.numel(), block), 65535)
    return partial(
        _zero_kernel[(grid_size,)],
        tensor,
        tensor.numel(),
        grid_size,
        BLOCK_SIZE=block,
    )


def _bind_compressor_launches(
    workspace: CompressorWorkspace,
    *,
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    state_cache: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    state_block_table: torch.Tensor | None,
    start_pos: torch.Tensor | None,
    rope_head_dim: int,
    cmp_ratio: int,
    coff: int,
    norm_eps: float,
    rotary_mode: int,
) -> tuple[Callable[[], None], ...]:
    hidden_size = x.shape[-1]
    head_dim = int(norm_weight.shape[0])
    proj_dim = coff * head_dim
    total_tokens = x.numel() // hidden_size
    batch_count = len(workspace.token_bases)
    launches: list[Callable[[], None]] = []

    if total_tokens == 0 or workspace.flat_rows == 0:
        zero_launch = _bound_zero_launch(workspace.output)
        return () if zero_launch is None else (zero_launch,)

    if x.dim() == 3:
        x_outer_period = int(x.shape[1])
        stride_x_outer = int(x.stride(0))
        stride_x_inner = int(x.stride(1))
    else:
        x_outer_period = total_tokens
        stride_x_outer = 0
        stride_x_inner = int(x.stride(0))
    stride_x_h = int(x.stride(-1))

    num_m = _ceil_div(total_tokens, PROJECT_BLOCK_M)
    num_n = _ceil_div(proj_dim, PROJECT_BLOCK_N)
    total_tiles = num_m * num_n
    if total_tiles > 0:
        grid = min(total_tiles, PROJECT_PROGRAMS)
        launches.append(
            partial(
                _project_kernel[(grid,)],
                x,
                wkv,
                wgate,
                workspace.state_proj,
                total_tokens,
                hidden_size,
                proj_dim,
                total_tiles,
                grid,
                x_outer_period,
                stride_x_outer,
                stride_x_inner,
                stride_x_h,
                int(wkv.stride(0)),
                int(wkv.stride(1)),
                int(wgate.stride(0)),
                int(wgate.stride(1)),
                BLOCK_M=PROJECT_BLOCK_M,
                BLOCK_N=PROJECT_BLOCK_N,
                BLOCK_K=PROJECT_BLOCK_K,
            )
        )

    has_block_table = state_block_table is not None
    has_start_pos = start_pos is not None
    table_width = (
        int(state_block_table.shape[1])
        if has_block_table
        else int(state_cache.shape[0])
    )
    table_stride_0 = int(state_block_table.stride(0)) if has_block_table else 0
    table_stride_1 = int(state_block_table.stride(1)) if has_block_table else 0
    table_arg = state_block_table if has_block_table else workspace.state_proj
    start_arg = start_pos if has_start_pos else workspace.state_proj

    max_s = max(workspace.seq_used) if workspace.seq_used else 0
    if max_s > 0 and batch_count > 0:
        grid_upd = min(max_s, STATE_UPDATE_PROGRAMS)
        launches.append(
            partial(
                _update_state_kernel[(grid_upd,)],
                workspace.state_proj,
                state_cache,
                table_arg,
                start_arg,
                ape,
                workspace.token_bases_t,
                workspace.seq_used_t,
                batch_count,
                proj_dim,
                max_s,
                cmp_ratio,
                int(state_cache.shape[1]),
                int(state_cache.shape[0]),
                table_width,
                grid_upd,
                int(state_cache.stride(0)),
                int(state_cache.stride(1)),
                int(state_cache.stride(2)),
                table_stride_0,
                table_stride_1,
                int(ape.stride(0)),
                int(ape.stride(1)),
                HAS_BLOCK_TABLE=has_block_table,
                HAS_START_POS=has_start_pos,
                BLOCK_K=STATE_UPDATE_BLOCK_K,
            )
        )

    zero_launch = _bound_zero_launch(workspace.output)
    if zero_launch is not None:
        launches.append(zero_launch)

    max_n_groups = max(workspace.max_groups) if workspace.max_groups else 0
    if max_n_groups > 0 and batch_count > 0:
        total_tasks = batch_count * max_n_groups
        grid_c = min(total_tasks, COMPRESS_PROGRAMS)
        block_d = min(head_dim, COMPRESS_MAX_BLOCK_D)
        launches.append(
            partial(
                _compress_kernel[(grid_c,)],
                state_cache,
                table_arg,
                start_arg,
                workspace.comp,
                workspace.output_bases_t,
                workspace.n_groups_t,
                batch_count,
                max_n_groups,
                head_dim,
                proj_dim,
                cmp_ratio,
                int(state_cache.shape[1]),
                int(state_cache.shape[0]),
                table_width,
                grid_c,
                int(state_cache.stride(0)),
                int(state_cache.stride(1)),
                int(state_cache.stride(2)),
                table_stride_0,
                table_stride_1,
                HAS_BLOCK_TABLE=has_block_table,
                HAS_START_POS=has_start_pos,
                COFF=coff,
                BLOCK_D=block_d,
                INNER_G=COMPRESS_INNER_G,
            )
        )

        if x.dim() == 3:
            rope_period = int(rope_sin.shape[1])
            rs_strides = (
                int(rope_sin.stride(0)),
                int(rope_sin.stride(1)),
                int(rope_sin.stride(2)),
            )
            rc_strides = (
                int(rope_cos.stride(0)),
                int(rope_cos.stride(1)),
                int(rope_cos.stride(2)),
            )
        else:
            rope_period = int(rope_sin.shape[0])
            rs_strides = (
                0,
                int(rope_sin.stride(0)),
                int(rope_sin.stride(1)),
            )
            rc_strides = (
                0,
                int(rope_cos.stride(0)),
                int(rope_cos.stride(1)),
            )
        half = rope_head_dim // 2
        block_half = triton.next_power_of_2(max(half, 1))
        block_d_post = min(head_dim, POSTPROCESS_MAX_BLOCK_D)
        grid_p = min(total_tasks, POSTPROCESS_PROGRAMS)
        launches.append(
            partial(
                _postprocess_kernel[(grid_p,)],
                workspace.comp,
                norm_weight,
                rope_sin,
                rope_cos,
                workspace.output,
                workspace.output_bases_t,
                workspace.n_groups_t,
                batch_count,
                max_n_groups,
                grid_p,
                rope_period,
                rs_strides[0],
                rs_strides[1],
                rs_strides[2],
                rc_strides[0],
                rc_strides[1],
                rc_strides[2],
                int(norm_weight.stride(0)),
                1.0 / head_dim,
                float(norm_eps),
                D=head_dim,
                ROTARY_MODE=rotary_mode,
                ROPE_HEAD_DIM=rope_head_dim,
                BLOCK_D=block_d_post,
                BLOCK_HALF=block_half,
            )
        )
    return tuple(launches)


def _run_compressor_launches(workspace: CompressorWorkspace) -> None:
    for launch in workspace.launches:
        launch()


def compressor_prepared(
    workspace: CompressorWorkspace,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute a prepared compressor plan without host-side rebuilding."""
    if out is not None and out is not workspace.output:
        raise ValueError("out must be the tensor bound by prepare_compressor_workspace")
    _run_compressor_launches(workspace)
    return workspace.output


def compressor(
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    state_cache: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    state_block_table: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    seqused: torch.Tensor | None = None,
    start_pos: torch.Tensor | None = None,
    rope_head_dim: int = 64,
    cmp_ratio: int = 128,
    coff: int = 1,
    norm_eps: float = 1e-6,
    rotary_mode: int = 2,
    cache_mode: int = 1,
    workspace: CompressorWorkspace | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run Compressor directly or execute an already prepared launch plan."""
    if workspace is None:
        workspace = prepare_compressor_workspace(
            x,
            wkv,
            wgate,
            state_cache,
            ape,
            norm_weight,
            rope_sin,
            rope_cos,
            state_block_table,
            cu_seqlens,
            seqused,
            start_pos,
            rope_head_dim,
            cmp_ratio,
            coff,
            norm_eps,
            rotary_mode,
            cache_mode,
            out=out,
        )
    return compressor_prepared(workspace, out=out)


__all__ = [
    "CompressorBatchMetadata",
    "CompressorWorkspace",
    "build_compressor_metadata",
    "compressor",
    "compressor_prepared",
    "prepare_compressor_workspace",
]
