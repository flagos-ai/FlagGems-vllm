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
"""Hygon BW1000 (DCU gfx936) FlagTree implementation for KDA ``chunk_gla_fwd_o_gk``.

Three-path dispatch tailored to Hygon BW1000 (Wave64, 80 CUs, 8 MB L2):
  1. Short prompts (``T <= 32, BT=64, K=V=128``): ``_hygon_gla_short_kernel``
     trims the row tile to ``ROW_TILE=32`` with ``BK=64, BV=128`` on a
     head-innermost 2D grid ``(B * H, NT)`` (``num_warps=4, num_stages=1,
     kpack=1``), halving row traffic and keeping VGPRs at ~80 with zero spills.
  2. Standard KDA path (``BT=64, K=V=128, T > 32``): ``_hygon_gla_128_kernel``
     uses a head-innermost 2D grid ``(B * H, NT)`` so all heads of a chunk
     sweep HBM contiguously across ``q/g/A/v/h/o`` and avoid 8 MB L2
     power-of-two stride thrashing; loads ``h`` directly in transposed
     ``[K, V]`` order (halving LDS transpose writes) for a single-shot
     ``BK=128, BV=128`` MFMA dot; separates full-chunk unmasked vs masked-tail
     whole-body branches to prevent cross-branch SSA phi inflation; defers
     ``a_offs``/``v_offs`` until after the first ``tl.dot``; explicitly
     promotes ``q * scale`` and ``b_q * exp2(g)`` to FP32 to avoid the slow
     BF16 vector ALU; skips ``chunk_indices`` reads for single-sequence varlen
     inputs; and supports inline varlen bounds for ``N <= 8`` when
     ``chunk_indices is None`` (``num_warps=4, num_stages=1, kpack=1``).
  3. Generic fallback: shared portable ``chunk_gla_fwd_o_gk_kernel`` for
     non-standard ``BT``/``K``/``V``.
"""

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.chunk_gla_fwd_o_gk import (
    _device_context,
    _inline_packed_bounds,
    _packed_sequence_bounds,
    _prepare_indices,
    _validate_inputs,
    chunk_gla_fwd_o_gk_kernel,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

__all__ = ["chunk_gla_fwd_o_gk"]


@libentry()
@triton.jit(do_not_specialize=["T"])
def _hygon_gla_128_kernel(
    q,
    v,
    g,
    h,
    o,
    A,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    PADDED_INDICES: tl.constexpr = False,
    INLINE_N: tl.constexpr = 0,
):
    i_bh, i_t = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    valid = True
    local_t = i_t

    if IS_VARLEN and chunk_indices is None:
        if INLINE_N > 1:
            bos, eos, local_t, valid = _inline_packed_bounds(
                cu_seqlens, T, i_t, INLINE_N, BT
            )
        else:
            bos, eos, valid = _packed_sequence_bounds(cu_seqlens, T, i_t, BT)
    elif IS_VARLEN and PADDED_INDICES:
        valid = tl.load(chunk_indices + i_t * 2) >= 0

    if valid:
        if IS_VARLEN:
            i_tg = i_t
            if chunk_indices is not None:
                i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
                local_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + i_n).to(tl.int32)
                eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
            length = eos - bos
        else:
            NT = tl.cdiv(T, BT)
            i_tg = i_b * NT + i_t
            bos = i_b * T
            length = T

        rows = local_t * BT + tl.arange(0, BT)
        cv = tl.max_contiguous(tl.multiple_of(tl.arange(0, V), V), V)
        ck = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
        ca = tl.max_contiguous(tl.multiple_of(tl.arange(0, BT), BT), BT)
        base = bos * H + i_h
        h_base = h + (i_tg * H + i_h).to(tl.int64) * (V * K)
        m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]

        if (local_t + 1) * BT <= length:
            q_offs = (base + rows[:, None] * H) * K + ck[None, :]
            ht_offs = ck[:, None] + cv[None, :] * K
            b_q = (tl.load(q + q_offs).to(tl.float32) * scale).to(q.dtype.element_ty)
            b_g = tl.load(g + q_offs)
            b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
            b_ht = tl.load(h_base + ht_offs)
            b_o = tl.dot(b_qg, b_ht, input_precision="ieee")
            a_offs = (base + rows[:, None] * H) * BT + ca[None, :]
            v_offs = (base + rows[:, None] * H) * V + cv[None, :]
            b_A = tl.load(A + a_offs)
            b_v = tl.load(v + v_offs)
            b_A = tl.where(m_s, b_A, 0.0).to(b_v.dtype)
            b_o = tl.dot(b_A, b_v, acc=b_o, input_precision="ieee")
            tl.store(o + v_offs, b_o.to(o.dtype.element_ty))
        else:
            rmask = rows < length
            q_offs = (base + rows[:, None] * H) * K + ck[None, :]
            ht_offs = ck[:, None] + cv[None, :] * K
            b_q = (
                tl.load(q + q_offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                * scale
            ).to(q.dtype.element_ty)
            b_g = tl.load(g + q_offs, mask=rmask[:, None], other=0.0)
            b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
            b_ht = tl.load(h_base + ht_offs)
            b_o = tl.dot(b_qg, b_ht, input_precision="ieee")
            a_offs = (base + rows[:, None] * H) * BT + ca[None, :]
            v_offs = (base + rows[:, None] * H) * V + cv[None, :]
            b_A = tl.load(A + a_offs, mask=rmask[:, None], other=0.0)
            b_v = tl.load(v + v_offs, mask=rmask[:, None], other=0.0)
            b_A = tl.where(m_s, b_A, 0.0).to(b_v.dtype)
            b_o = tl.dot(b_A, b_v, acc=b_o, input_precision="ieee")
            tl.store(o + v_offs, b_o.to(o.dtype.element_ty), mask=rmask[:, None])


@libentry()
@triton.jit(do_not_specialize=["T"])
def _hygon_gla_short_kernel(
    q,
    v,
    g,
    h,
    o,
    A,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    ROW_TILE: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    PADDED_INDICES: tl.constexpr = False,
    INLINE_N: tl.constexpr = 0,
):
    i_bh, i_t = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    valid = True
    local_t = i_t

    if IS_VARLEN and chunk_indices is None:
        if INLINE_N > 1:
            bos, eos, local_t, valid = _inline_packed_bounds(
                cu_seqlens, T, i_t, INLINE_N, BT
            )
        else:
            bos, eos, valid = _packed_sequence_bounds(cu_seqlens, T, i_t, BT)
    elif IS_VARLEN and PADDED_INDICES:
        valid = tl.load(chunk_indices + i_t * 2) >= 0

    if valid:
        if IS_VARLEN:
            i_tg = i_t
            if chunk_indices is not None:
                i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
                local_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + i_n).to(tl.int32)
                eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
            length = eos - bos
        else:
            NT = tl.cdiv(T, BT)
            i_tg = i_b * NT + i_t
            bos = i_b * T
            length = T

        rows = local_t * BT + tl.arange(0, ROW_TILE)
        rmask = rows < length
        cv = tl.max_contiguous(tl.multiple_of(tl.arange(0, BV), BV), BV)
        ca = tl.max_contiguous(
            tl.multiple_of(tl.arange(0, ROW_TILE), ROW_TILE), ROW_TILE
        )
        base = bos * H + i_h
        h_base = h + (i_tg * H + i_h).to(tl.int64) * (V * K)
        m_s = tl.arange(0, ROW_TILE)[:, None] >= tl.arange(0, ROW_TILE)[None, :]
        b_o = tl.zeros([ROW_TILE, BV], dtype=tl.float32)

        for i_k in tl.static_range(K // BK):
            ck = tl.max_contiguous(tl.multiple_of(i_k * BK + tl.arange(0, BK), BK), BK)
            q_offs = (base + rows[:, None] * H) * K + ck[None, :]
            h_offs = cv[:, None] * K + ck[None, :]
            b_q = (
                tl.load(q + q_offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                * scale
            ).to(q.dtype.element_ty)
            b_g = tl.load(g + q_offs, mask=rmask[:, None], other=0.0)
            b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
            b_h = tl.load(h_base + h_offs)
            b_o = tl.dot(b_qg, tl.trans(b_h), acc=b_o, input_precision="ieee")

        a_offs = (base + rows[:, None] * H) * BT + ca[None, :]
        v_offs = (base + rows[:, None] * H) * V + cv[None, :]
        b_A = tl.load(A + a_offs, mask=rmask[:, None], other=0.0)
        b_v = tl.load(v + v_offs, mask=rmask[:, None], other=0.0)
        b_A = tl.where(m_s, b_A, 0.0).to(b_v.dtype)
        b_o = tl.dot(b_A, b_v, acc=b_o, input_precision="ieee")
        tl.store(o + v_offs, b_o.to(o.dtype.element_ty), mask=rmask[:, None])


def chunk_gla_fwd_o_gk(
    q: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    o: torch.Tensor,
    scale: float,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Hygon BW1000 optimized KDA ``chunk_gla_fwd_o_gk``."""
    logger.debug("GEMS_HYGON CHUNK_GLA_FWD_O_GK")
    B, T, H, K, V, BT, state_chunks, input_device, _dtype = _validate_inputs(
        q, v, g, A, h, o, scale, chunk_size
    )
    with _device_context(input_device):
        is_std = BT == 64 and K == 128 and V == 128
        NT, chunk_indices, generated = _prepare_indices(
            input_device,
            B,
            T,
            BT,
            cu_seqlens,
            chunk_indices,
            allow_inline=is_std,
            allow_skip_single_indices=True,
        )
        minimum = triton.cdiv(T, BT) if generated else NT * B
        maximum = NT if cu_seqlens is not None else NT * B
        if not minimum <= state_chunks <= maximum:
            raise ValueError("h has the wrong number of chunks")
        if not T:
            return o

        inline_n = (
            cu_seqlens.numel() - 1
            if cu_seqlens is not None and chunk_indices is None
            else 0
        )

        if is_std:
            if T <= 32:
                _hygon_gla_short_kernel[(B * H, NT)](
                    q,
                    v,
                    g,
                    h,
                    o,
                    A,
                    cu_seqlens,
                    chunk_indices,
                    float(scale),
                    T,
                    H,
                    K,
                    V,
                    BT,
                    32,
                    64,
                    128,
                    cu_seqlens is not None,
                    generated,
                    inline_n,
                    num_warps=4,
                    num_stages=1,
                    kpack=1,
                )
                return o

            _hygon_gla_128_kernel[(B * H, NT)](
                q,
                v,
                g,
                h,
                o,
                A,
                cu_seqlens,
                chunk_indices,
                float(scale),
                T,
                H,
                K,
                V,
                BT,
                cu_seqlens is not None,
                generated,
                inline_n,
                num_warps=4,
                num_stages=1,
                kpack=1,
            )
            return o

        BK = 64
        BV = 64
        chunk_gla_fwd_o_gk_kernel[(triton.cdiv(V, BV), NT, B * H)](
            q,
            v,
            g,
            h,
            o,
            A,
            cu_seqlens,
            chunk_indices,
            float(scale),
            T,
            H,
            K,
            V,
            BT,
            BK,
            BV,
            cu_seqlens is not None,
            generated,
            inline_n,
            num_warps=4,
            num_stages=1,
            kpack=1,
        )
    return o
