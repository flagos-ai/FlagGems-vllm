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

logger = logging.getLogger(__name__)


@triton.jit
def _chunk_scaled_dot_kkt_fwd_local(
    k,
    beta,
    g,
    A,
    cu_seqlens,
    chunk_indices,
    T,
    B,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_G: tl.constexpr,
    i_t,
    i_bh,
):
    CAPACITY = B * T if IS_VARLEN else T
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
        seq_len = eos - bos
    else:
        bos = i_b * T
        seq_len = T
    i_t = tl.minimum(tl.maximum(i_t, 0), tl.maximum(tl.cdiv(CAPACITY, BT) - 1, 0))
    # Guard keeps `eos` / `seq_len` scalar through EVAS expand-tt-ops so
    # TritonToStructured lowers every 2-D tile load/store to visa.line_copy.
    if seq_len > 0:
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < seq_len

        p_beta = make_masked_block_ptr(
            beta + bos * H + i_h, (seq_len,), (H,), (i_t * BT,), (BT,), (0,)
        )
        b_beta = load_masked_block(p_beta, boundary_check=(0,), padding_option="zero")

        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            p_k = make_masked_block_ptr(
                k + (bos * Hg + i_h // (H // Hg)) * K,
                (seq_len, K),
                (Hg * K, 1),
                (i_t * BT, i_k * BK),
                (BT, BK),
                (1, 0),
            )
            b_k = load_masked_block(p_k, boundary_check=(0, 1), padding_option="zero")
            b_kb = b_k * b_beta[:, None]
            b_A += tl.dot(b_kb.to(b_k.dtype), tl.trans(b_k))

        if USE_G:
            p_g = make_masked_block_ptr(
                g + bos * H + i_h, (seq_len,), (H,), (i_t * BT,), (BT,), (0,)
            )
            b_g = load_masked_block(p_g, boundary_check=(0,), padding_option="zero")
            b_g_diff = b_g[:, None] - b_g[None, :]
            b_A = b_A * exp(b_g_diff)

        m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
        b_A = tl.where(m_A, b_A, 0)
        p_A = make_masked_block_ptr(
            A + (bos * H + i_h) * BT,
            (seq_len, BT),
            (BT * H, 1),
            (i_t * BT, 0),
            (BT, BT),
            (1, 0),
        )
        store_masked_block(p_A, b_A.to(p_A[0].dtype.element_ty), boundary_check=(0, 1))


@libentry()
@triton.jit(do_not_specialize=["T", "B"])
def chunk_scaled_dot_kkt_fwd_kernel(
    k,
    beta,
    g,
    A,
    cu_seqlens,
    chunk_indices,
    T,
    B,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_G: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    _chunk_scaled_dot_kkt_fwd_local(
        k,
        beta,
        g,
        A,
        cu_seqlens,
        chunk_indices,
        T,
        B,
        H,
        Hg,
        K,
        BT,
        BK,
        IS_VARLEN,
        USE_G,
        i_t,
        i_bh,
    )


def chunk_scaled_dot_kkt_fwd(
    k: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    output_dtype: torch.dtype = torch.float32,
    chunk_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""
    Compute beta * K * K^T.

    Args:
        k (torch.Tensor):
            The key tensor of shape `[B, T, H, K]`.
        beta (torch.Tensor):
            The beta tensor of shape `[B, T, H]`.
        g (torch.Tensor):
            The cumulative sum of the gate tensor of shape `[B, T, H]`. Default: `None`.
        cu_seqlens (torch.LongTensor):
            The cumulative sequence lengths of the input tensor.
            Default: None
        chunk_size (int):
            The chunk size. Default: 64.
        output_dtype (torch.dtype):
            The dtype of the output tensor. Default: `torch.float32`

    Returns:
        beta * K * K^T of shape `[B, T, H, BT]` where `BT` is the chunk size.
    """
    logger.debug("GEMS_EVAS CHUNK_SCALED_DOT_KKT_FWD")
    # This kernel is slightly different from fla to support Q/K with different head numbers.
    # In fla, Q/K always have the same head number, so Hg is always equal to H.
    B, T, Hg, K = k.shape
    H = beta.shape[-1]
    BT = chunk_size
    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    BK = 32 if K <= 32 else 64
    check_offsets(k, g, beta, chunk_indices, sizes=(B * T * H * BT,))
    A = torch.empty(B, T, H, BT, device=k.device, dtype=output_dtype)
    chunk_scaled_dot_kkt_fwd_kernel[(NT, B * H)](
        k=k,
        g=g,
        beta=beta,
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        Hg=Hg,
        K=K,
        BT=BT,
        BK=BK,
        IS_VARLEN=cu_seqlens is not None,
        USE_G=g is not None,
        num_warps=1,
        num_stages=1,
    )
    return A
