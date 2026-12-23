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

logger = logging.getLogger(__name__)


@triton.jit
def _recompute_w_u_fwd_local(
    k,
    v,
    beta,
    w,
    u,
    A,
    g,
    cu_seqlens,
    chunk_indices,
    TOTAL_T,
    B,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    i_t,
    i_bh,
):
    CAPACITY = B * TOTAL_T if IS_VARLEN else TOTAL_T
    i_bh = tl.minimum(tl.maximum(i_bh, 0), B * H - 1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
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
    else:
        T = TOTAL_T
        bos = i_b * T
        eos = bos + T
    i_t = tl.minimum(tl.maximum(i_t, 0), tl.maximum(tl.cdiv(CAPACITY, BT) - 1, 0))
    # Guard keeps `eos` / `T` scalar through EVAS expand-tt-ops so
    # TritonToStructured lowers every 2-D tile load/store to visa.line_copy.
    if T > 0:
        p_beta = make_masked_block_ptr(
            beta + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
        )
        p_g = make_masked_block_ptr(
            g + (bos * H + i_h), (T,), (H,), (i_t * BT,), (BT,), (0,)
        )
        p_A = make_masked_block_ptr(
            A + (bos * H + i_h) * BT,
            (T, BT),
            (H * BT, 1),
            (i_t * BT, 0),
            (BT, BT),
            (1, 0),
        )
        b_beta = load_masked_block(p_beta, boundary_check=(0,), padding_option="zero")
        b_A = load_masked_block(p_A, boundary_check=(0, 1), padding_option="zero")
        b_g = tl.exp(
            load_masked_block(p_g, boundary_check=(0,), padding_option="zero").to(
                tl.float32
            )
        )

        for i_v in range(tl.cdiv(V, BV)):
            p_v = make_masked_block_ptr(
                v + (bos * H + i_h) * V,
                (T, V),
                (H * V, 1),
                (i_t * BT, i_v * BV),
                (BT, BV),
                (1, 0),
            )
            p_u = make_masked_block_ptr(
                u + (bos * H + i_h) * V,
                (T, V),
                (H * V, 1),
                (i_t * BT, i_v * BV),
                (BT, BV),
                (1, 0),
            )
            b_v = load_masked_block(p_v, boundary_check=(0, 1), padding_option="zero")
            b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
            b_u = tl.dot(b_A, b_vb, allow_tf32=False)
            store_masked_block(
                p_u, b_u.to(p_u[0].dtype.element_ty), boundary_check=(0, 1)
            )

        for i_k in range(tl.cdiv(K, BK)):
            p_k = make_masked_block_ptr(
                k + (bos * Hg + i_h // (H // Hg)) * K,
                (T, K),
                (Hg * K, 1),
                (i_t * BT, i_k * BK),
                (BT, BK),
                (1, 0),
            )
            p_w = make_masked_block_ptr(
                w + (bos * H + i_h) * K,
                (T, K),
                (H * K, 1),
                (i_t * BT, i_k * BK),
                (BT, BK),
                (1, 0),
            )
            b_k = load_masked_block(p_k, boundary_check=(0, 1), padding_option="zero")
            b_kb = (b_k * b_beta[:, None] * b_g[:, None]).to(b_k.dtype)
            b_w = tl.dot(b_A, b_kb)
            store_masked_block(
                p_w, b_w.to(p_w[0].dtype.element_ty), boundary_check=(0, 1)
            )


@libentry()
@triton.jit(do_not_specialize=["T", "B"])
def recompute_w_u_fwd_kernel(
    k,
    v,
    beta,
    w,
    u,
    A,
    g,
    cu_seqlens,
    chunk_indices,
    T,
    B,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    _recompute_w_u_fwd_local(
        k,
        v,
        beta,
        w,
        u,
        A,
        g,
        cu_seqlens,
        chunk_indices,
        T,
        B,
        H,
        Hg,
        K,
        V,
        BT,
        BK,
        BV,
        IS_VARLEN,
        i_t,
        i_bh,
    )


def recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    chunk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_EVAS RECOMPUTE_W_U_FWD")
    B, T, Hg, K, V = *k.shape, v.shape[-1]
    H = v.shape[-2]
    BT = A.shape[-1]

    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BK = 64
    BV = 64

    check_offsets(k, v, beta, g_cumsum, A, chunk_indices, sizes=(B * T * H * K,))
    u = torch.empty_like(v)
    w = k.new_empty(B, T, H, K)
    # Varlen kernels get the sequence from chunk_indices; i_b is unused in the
    # IS_VARLEN path, so H programs cover every chunk/head exactly once even
    # when the packed storage has B > 1.
    NH = H if cu_seqlens is not None else B * H
    recompute_w_u_fwd_kernel[(NT, NH)](
        k=k,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=A,
        g=g_cumsum,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        IS_VARLEN=cu_seqlens is not None,
        num_warps=1,
        num_stages=1,
    )
    return w, u
