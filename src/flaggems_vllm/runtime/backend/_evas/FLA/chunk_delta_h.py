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

# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501

import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry

from ._offsets import check_offsets
from .block_ptr import load_masked_block, make_masked_block_ptr, store_masked_block
from .index import prepare_chunk_metadata
from .triton_ops_helper import exp

logger = logging.getLogger(__name__)


@triton.jit
def _chunk_gated_delta_rule_fwd_h_local(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    TOTAL_T,
    B,
    N,
    TOTAL_CHUNKS,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    i_v,
    i_nh,
):
    CAPACITY = B * TOTAL_T if IS_VARLEN else TOTAL_T
    i_nh = tl.minimum(tl.maximum(i_nh, 0), N * H - 1)
    i_v = tl.minimum(tl.maximum(i_v, 0), tl.cdiv(V, BV) - 1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        bos = tl.minimum(tl.maximum(bos, 0), CAPACITY)
        eos = tl.minimum(tl.maximum(eos, bos), CAPACITY)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
        boh = tl.minimum(tl.maximum(boh, 0), TOTAL_CHUNKS - 1)
    else:
        T = TOTAL_T
        bos = i_n * T
        eos = bos + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [BK, BV]
    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    # Host checks bound both token and chunk state offsets to signed int32.
    h += (boh * H + i_h) * K * V
    v += (bos * H + i_h) * V
    k += (bos * Hg + i_h // (H // Hg)) * K
    w += (bos * H + i_h) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * H + i_h) * V
    stride_v = H * V
    stride_h = H * K * V
    stride_k = Hg * K
    stride_w = H * K
    if USE_INITIAL_STATE:
        h0 = h0 + i_nh * K * V
    if STORE_FINAL_STATE:
        ht = ht + i_nh * K * V

    # load initial state
    if USE_INITIAL_STATE:
        p_h0_1 = make_masked_block_ptr(
            h0, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
        )
        b_h1 += load_masked_block(
            p_h0_1, boundary_check=(0, 1), padding_option="zero"
        ).to(tl.float32)
        if K > 64:
            p_h0_2 = make_masked_block_ptr(
                h0, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
            )
            b_h2 += load_masked_block(
                p_h0_2, boundary_check=(0, 1), padding_option="zero"
            ).to(tl.float32)
        if K > 128:
            p_h0_3 = make_masked_block_ptr(
                h0, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
            )
            b_h3 += load_masked_block(
                p_h0_3, boundary_check=(0, 1), padding_option="zero"
            ).to(tl.float32)
        if K > 192:
            p_h0_4 = make_masked_block_ptr(
                h0, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
            )
            b_h4 += load_masked_block(
                p_h0_4, boundary_check=(0, 1), padding_option="zero"
            ).to(tl.float32)

    # main recurrence
    for chunk in range(NT):
        i_t = tl.minimum(tl.maximum(chunk, 0), tl.cdiv(CAPACITY, BT) - 1)
        p_h1 = make_masked_block_ptr(
            h + i_t * stride_h, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
        )
        store_masked_block(
            p_h1, b_h1.to(p_h1[0].dtype.element_ty), boundary_check=(0, 1)
        )
        if K > 64:
            p_h2 = make_masked_block_ptr(
                h + i_t * stride_h, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
            )
            store_masked_block(
                p_h2, b_h2.to(p_h2[0].dtype.element_ty), boundary_check=(0, 1)
            )
        if K > 128:
            p_h3 = make_masked_block_ptr(
                h + i_t * stride_h, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
            )
            store_masked_block(
                p_h3, b_h3.to(p_h3[0].dtype.element_ty), boundary_check=(0, 1)
            )
        if K > 192:
            p_h4 = make_masked_block_ptr(
                h + i_t * stride_h, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
            )
            store_masked_block(
                p_h4, b_h4.to(p_h4[0].dtype.element_ty), boundary_check=(0, 1)
            )

        p_w = make_masked_block_ptr(
            w, (T, K), (stride_w, 1), (i_t * BT, 0), (BT, 64), (1, 0)
        )
        b_w = load_masked_block(p_w, boundary_check=(0, 1), padding_option="zero")
        b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
        if K > 64:
            p_w = make_masked_block_ptr(
                w, (T, K), (stride_w, 1), (i_t * BT, 64), (BT, 64), (1, 0)
            )
            b_w = load_masked_block(p_w, boundary_check=(0, 1), padding_option="zero")
            b_v += tl.dot(b_w, b_h2.to(b_w.dtype))
        if K > 128:
            p_w = make_masked_block_ptr(
                w, (T, K), (stride_w, 1), (i_t * BT, 128), (BT, 64), (1, 0)
            )
            b_w = load_masked_block(p_w, boundary_check=(0, 1), padding_option="zero")
            b_v += tl.dot(b_w, b_h3.to(b_w.dtype))
        if K > 192:
            p_w = make_masked_block_ptr(
                w, (T, K), (stride_w, 1), (i_t * BT, 192), (BT, 64), (1, 0)
            )
            b_w = load_masked_block(p_w, boundary_check=(0, 1), padding_option="zero")
            b_v += tl.dot(b_w, b_h4.to(b_w.dtype))
        p_v = make_masked_block_ptr(
            v, (T, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        b_v = load_masked_block(p_v, boundary_check=(0, 1), padding_option="zero") - b_v

        if SAVE_NEW_VALUE:
            p_v = make_masked_block_ptr(
                v_new, (T, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
            )
            store_masked_block(
                p_v, b_v.to(p_v[0].dtype.element_ty), boundary_check=(0, 1)
            )

        last_idx = tl.minimum(
            tl.maximum(min((i_t + 1) * BT, T) - 1, 0), tl.maximum(T - 1, 0)
        )
        if USE_G:
            m_t = (i_t * BT + tl.arange(0, BT)) < T
            b_g_last = tl.load(g + bos * H + last_idx * H + i_h).to(tl.float32)
            p_g = make_masked_block_ptr(
                g + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
            )
            b_g = load_masked_block(p_g, boundary_check=(0,), padding_option="zero").to(
                tl.float32
            )
            b_v = b_v * tl.where(m_t, exp(b_g_last - b_g), 0)[:, None]
            b_g_last = exp(b_g_last)
            b_h1 *= b_g_last
            if K > 64:
                b_h2 *= b_g_last
            if K > 128:
                b_h3 *= b_g_last
            if K > 192:
                b_h4 *= b_g_last

        if USE_GK:
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(
                gk + (bos + last_idx) * H * K + i_h * K + o_k1,
                mask=(o_k1 < K),
                other=0.0,
            ).to(tl.float32)
            b_h1 *= exp(b_gk_last1)[:, None]
            if K > 64:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k2,
                    mask=(o_k2 < K),
                    other=0.0,
                ).to(tl.float32)
                b_h2 *= exp(b_gk_last2)[:, None]
            if K > 128:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k3,
                    mask=(o_k3 < K),
                    other=0.0,
                ).to(tl.float32)
                b_h3 *= exp(b_gk_last3)[:, None]
            if K > 192:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k4,
                    mask=(o_k4 < K),
                    other=0.0,
                ).to(tl.float32)
                b_h4 *= exp(b_gk_last4)[:, None]
        b_v = b_v.to(k.dtype.element_ty)

        # Load k row-major (unit innermost stride) for 2-D visa.line_copy DMA,
        # then transpose in SRAM.
        p_k = make_masked_block_ptr(
            k, (T, K), (stride_k, 1), (i_t * BT, 0), (BT, 64), (1, 0)
        )
        b_k = tl.trans(
            load_masked_block(p_k, boundary_check=(0, 1), padding_option="zero")
        )
        b_h1 += tl.dot(b_k, b_v)
        if K > 64:
            p_k = make_masked_block_ptr(
                k, (T, K), (stride_k, 1), (i_t * BT, 64), (BT, 64), (1, 0)
            )
            b_k = tl.trans(
                load_masked_block(p_k, boundary_check=(0, 1), padding_option="zero")
            )
            b_h2 += tl.dot(b_k, b_v)
        if K > 128:
            p_k = make_masked_block_ptr(
                k, (T, K), (stride_k, 1), (i_t * BT, 128), (BT, 64), (1, 0)
            )
            b_k = tl.trans(
                load_masked_block(p_k, boundary_check=(0, 1), padding_option="zero")
            )
            b_h3 += tl.dot(b_k, b_v)
        if K > 192:
            p_k = make_masked_block_ptr(
                k, (T, K), (stride_k, 1), (i_t * BT, 192), (BT, 64), (1, 0)
            )
            b_k = tl.trans(
                load_masked_block(p_k, boundary_check=(0, 1), padding_option="zero")
            )
            b_h4 += tl.dot(b_k, b_v)
    # epilogue
    if STORE_FINAL_STATE:
        p_ht = make_masked_block_ptr(
            ht, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
        )
        store_masked_block(
            p_ht, b_h1.to(p_ht[0].dtype.element_ty), boundary_check=(0, 1)
        )
        if K > 64:
            p_ht = make_masked_block_ptr(
                ht, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
            )
            store_masked_block(
                p_ht, b_h2.to(p_ht[0].dtype.element_ty), boundary_check=(0, 1)
            )
        if K > 128:
            p_ht = make_masked_block_ptr(
                ht, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
            )
            store_masked_block(
                p_ht, b_h3.to(p_ht[0].dtype.element_ty), boundary_check=(0, 1)
            )
        if K > 192:
            p_ht = make_masked_block_ptr(
                ht, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
            )
            store_masked_block(
                p_ht, b_h4.to(p_ht[0].dtype.element_ty), boundary_check=(0, 1)
            )


@libentry()
@triton.jit(do_not_specialize=["T", "B", "N", "TOTAL_CHUNKS"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    B,
    N,
    TOTAL_CHUNKS,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    _chunk_gated_delta_rule_fwd_h_local(
        k,
        v,
        w,
        v_new,
        g,
        gk,
        h,
        h0,
        ht,
        cu_seqlens,
        chunk_offsets,
        T,
        B,
        N,
        TOTAL_CHUNKS,
        H,
        Hg,
        K,
        V,
        BT,
        BV,
        USE_G,
        USE_GK,
        USE_INITIAL_STATE,
        STORE_FINAL_STATE,
        SAVE_NEW_VALUE,
        IS_VARLEN,
        i_v,
        i_nh,
    )


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,  # SY: remove this argument and force chunk size 64?
    save_new_value: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_EVAS CHUNK_GATED_DELTA_RULE_FWD_H")
    # This kernel is slightly different from fla to support Q/K with different head numbers.
    # In fla, Q/K always have the same head number, so Hg is always equal to H.
    B, T, Hg, K, V = *k.shape, u.shape[-1]
    H = u.shape[-2]
    BT = chunk_size

    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        chunk_indices, chunk_offsets = prepare_chunk_metadata(
            cu_seqlens, BT, chunk_indices, chunk_offsets
        )
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    check_offsets(
        k,
        w,
        u,
        g,
        gk,
        initial_state,
        chunk_indices,
        chunk_offsets,
        sizes=(B * NT * H * K * V, N * H * K * V),
    )
    if initial_state is None:
        # A runtime zero state avoids the SDK constant-folding bug for
        # rectangular BF16 dot products while preserving every dot operation.
        initial_state = torch.zeros((N, H, K, V), dtype=torch.float32, device=k.device)

    h = k.new_empty(B, NT, H, K, V)
    final_state = (
        k.new_empty(N, H, K, V, dtype=torch.float32) if output_final_state else None
    )

    v_new = torch.empty_like(u) if save_new_value else None

    BV = 32 if V <= 32 else 64
    grid = (triton.cdiv(V, BV), N * H)

    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        B=B,
        N=N,
        TOTAL_CHUNKS=NT,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BV=BV,
        USE_G=g is not None,
        USE_GK=gk is not None,
        USE_INITIAL_STATE=initial_state is not None,
        STORE_FINAL_STATE=final_state is not None,
        SAVE_NEW_VALUE=v_new is not None,
        IS_VARLEN=cu_seqlens is not None,
        num_warps=1,
        num_stages=1,
    )
    return h, v_new, final_state
