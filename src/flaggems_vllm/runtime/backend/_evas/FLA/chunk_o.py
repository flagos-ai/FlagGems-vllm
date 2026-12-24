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
from .index import prepare_chunk_indices
from .triton_ops_helper import exp
from .utils import FLA_GDN_FIX_BT

logger = logging.getLogger(__name__)


@triton.jit
def _chunk_fwd_o_local(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    TOTAL_T,
    B,
    TOTAL_CHUNKS,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    i_v,
    i_t,
    i_bh,
):
    CAPACITY = B * TOTAL_T if IS_VARLEN else TOTAL_T
    NH = H if IS_VARLEN else B * H
    i_bh = tl.minimum(tl.maximum(i_bh, 0), NH - 1)
    i_v = tl.minimum(tl.maximum(i_v, 0), tl.cdiv(V, BV) - 1)
    i_t = tl.minimum(tl.maximum(i_t, 0), TOTAL_CHUNKS - 1)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        bos = tl.minimum(tl.maximum(bos, 0), CAPACITY)
        eos = tl.minimum(tl.maximum(eos, bos), CAPACITY)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        T = TOTAL_T
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T
        eos = bos + T

    i_t = tl.minimum(tl.maximum(i_t, 0), tl.cdiv(CAPACITY, BT) - 1)

    # Guard keeps `eos` / `T` scalar through EVAS expand-tt-ops so
    # TritonToStructured lowers every 2-D tile load/store to visa.line_copy.
    if T > 0:
        # offset calculation
        q += (bos * Hg + i_h // (H // Hg)) * K
        k += (bos * Hg + i_h // (H // Hg)) * K
        v += (bos * H + i_h) * V
        o += (bos * H + i_h) * V
        h += (i_tg * H + i_h) * K * V

        b_o = tl.zeros([BT, BV], dtype=tl.float32)
        b_A = tl.zeros([BT, BT], dtype=tl.float32)

        for i_k in range(tl.cdiv(K, BK)):
            p_q = make_masked_block_ptr(
                q, (T, K), (Hg * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            # Load k row-major (unit innermost stride) for 2-D visa.line_copy
            # DMA, then transpose in SRAM.
            p_k = make_masked_block_ptr(
                k, (T, K), (Hg * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_h = make_masked_block_ptr(
                h, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0)
            )
            # [BT, BK]
            b_q = load_masked_block(p_q, boundary_check=(0, 1), padding_option="zero")
            # [BK, BT]
            b_k = tl.trans(
                load_masked_block(p_k, boundary_check=(0, 1), padding_option="zero")
            )
            # [BK, BV]
            b_h = load_masked_block(p_h, boundary_check=(0, 1), padding_option="zero")

            # [BT, BK] @ [BK, BV] -> [BT, BV]
            b_o += tl.dot(b_q, b_h)
            # [BT, BK] @ [BK, BT] -> [BT, BT]
            b_A += tl.dot(b_q, b_k)

        if USE_G:
            g += bos * H + i_h
            p_g = make_masked_block_ptr(g, (T,), (H,), (i_t * BT,), (BT,), (0,))
            b_g = load_masked_block(p_g, boundary_check=(0,), padding_option="zero").to(
                tl.float32
            )
            b_o = b_o * exp(b_g)[:, None]
            b_A = b_A * exp(b_g[:, None] - b_g[None, :])

        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
        b_A = tl.where(m_A, b_A, 0)

        p_v = make_masked_block_ptr(
            v, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        p_o = make_masked_block_ptr(
            o, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        b_v = load_masked_block(p_v, boundary_check=(0, 1), padding_option="zero")

        # to fix mma -> mma layout conversion
        # already solved by triton v3.2 or higher
        b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
        store_masked_block(p_o, b_o.to(p_o[0].dtype.element_ty), boundary_check=(0, 1))


@libentry()
@triton.jit(do_not_specialize=["T", "B", "TOTAL_CHUNKS"])
def chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    B,
    TOTAL_CHUNKS,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    _chunk_fwd_o_local(
        q,
        k,
        v,
        h,
        g,
        o,
        cu_seqlens,
        chunk_indices,
        scale,
        T,
        B,
        TOTAL_CHUNKS,
        H,
        Hg,
        K,
        V,
        BT,
        BK,
        BV,
        USE_G,
        IS_VARLEN,
        i_v,
        i_t,
        i_bh,
    )


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,  # cumsum of log decay
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    logger.debug("GEMS_EVAS CHUNK_FWD_O")
    B, T, Hg, K, V = *q.shape, v.shape[-1]
    H = v.shape[-2]
    BT = (
        chunk_size
        if (cu_seqlens is not None or FLA_GDN_FIX_BT)
        else min(chunk_size, max(16, triton.next_power_of_2(T)))
    )
    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    check_offsets(q, k, v, h, g, chunk_indices)
    o = torch.empty_like(v)

    BK = 32 if K <= 32 else 64
    BV = 32 if V <= 32 else 64
    # In varlen mode chunk_indices owns the sequence mapping and the batch
    # id derived from i_bh is unused; use H programs to avoid duplicate work.
    grid = (triton.cdiv(V, BV), NT, H if cu_seqlens is not None else B * H)

    chunk_fwd_kernel_o[grid](
        q,
        k,
        v,
        h,
        g,
        o,
        cu_seqlens,
        chunk_indices,
        scale,
        T=T,
        B=B,
        TOTAL_CHUNKS=NT,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        USE_G=g is not None,
        IS_VARLEN=cu_seqlens is not None,
        num_warps=1,
        num_stages=1,
    )
    return o
