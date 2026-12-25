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
"""MetaX C550 FlagTree implementation for KDA ``chunk_gla_fwd_o_gk``.

Three-path dispatch tailored to MetaX C550 (MACA):
  1. Short prompts (``T <= 32, BT=64, K=V=128``): ``_gla_metax_short_kernel``
     trims the row tile to ``32``, uses single-shot ``BK=128`` with ``BV=64``
     V-splitting on a head-major 3D grid ``(V//64, B*H, NT)``, explicit FP32
     vector promotion, and ``num_warps=2, num_stages=2`` (0 spills) for ~1.4x+
     speedup over native vLLM.
  2. Standard KDA path (``BT=64, K=V in (64, 128)``): ``_gla_metax_128_kernel``
     uses single-shot ``BK=K, BV=V`` with ``tl.max_contiguous``/``tl.multiple_of``,
     explicit FP32 vector math for ``q * scale`` and ``b_q * tl.exp2(g)``
     (avoiding slow 2.78 TFLOPS BF16 vector ALU while preserving exact rounding),
     deferred ``a_offs``/``v_offs`` after the first ``tl.dot``, single-sequence
     varlen ``chunk_indices`` skip (``allow_skip_single_indices``), inline
     packed varlen lookup for ``N <= 8`` when ``chunk_indices is None``,
     unified-mask VGPR-lean specialization (``<= 130`` regs, 0 spills) on
     single-sequence FP16, and dtype/head-aware 2D grid ordering.
  3. Generic fallback: shared portable ``chunk_gla_fwd_o_gk_kernel``.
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
def _gla_metax_128_kernel(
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
    HEAD_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    PADDED_INDICES: tl.constexpr = False,
    INLINE_N: tl.constexpr = 0,
    UNIFIED_MASK: tl.constexpr = False,
    INNER_DEFS: tl.constexpr = False,
):
    if HEAD_FIRST:
        i_bh, i_t = tl.program_id(0), tl.program_id(1)
    else:
        i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H

    valid = True
    local_t = i_t
    if IS_VARLEN:
        i_tg = i_t
        if chunk_indices is None:
            if INLINE_N > 1:
                bos, eos, local_t, valid = _inline_packed_bounds(
                    cu_seqlens, T, i_t, INLINE_N, BT
                )
            else:
                bos, eos, valid = _packed_sequence_bounds(cu_seqlens, T, i_t, BT)
            length = eos - bos
        else:
            if PADDED_INDICES:
                valid = tl.load(chunk_indices + i_t * 2) >= 0
            if valid:
                i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
                local_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + i_n).to(tl.int32)
                eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
                length = eos - bos
            else:
                bos = 0
                length = 0
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T
        length = T

    if valid:
        base = bos * H + i_h
        h_base = h + (i_tg * H + i_h).to(tl.int64) * (V * K)

        if UNIFIED_MASK:
            rows = local_t * BT + tl.arange(0, BT)
            rmask = rows < length
            cv = tl.max_contiguous(tl.multiple_of(tl.arange(0, V), V), V)
            ck = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
            ca = tl.max_contiguous(tl.multiple_of(tl.arange(0, BT), BT), BT)
            m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]
            q_offs = (base + rows[:, None] * H) * K + ck[None, :]
            h_offs = cv[:, None] * K + ck[None, :]
            b_q = (
                tl.load(q + q_offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                * scale
            ).to(q.dtype.element_ty)
            b_g = tl.load(g + q_offs, mask=rmask[:, None], other=0.0)
            b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
            b_h = tl.load(h_base + h_offs)
            b_o = tl.dot(
                b_qg, tl.trans(b_h), out_dtype=tl.float32, input_precision="ieee"
            )
            a_offs = (base + rows[:, None] * H) * BT + ca[None, :]
            v_offs = (base + rows[:, None] * H) * V + cv[None, :]
            b_A = tl.load(A + a_offs, mask=rmask[:, None], other=0.0)
            b_v = tl.load(v + v_offs, mask=rmask[:, None], other=0.0)
            b_A = tl.where(m_s, b_A, 0.0).to(b_v.dtype)
            b_o = tl.dot(b_A, b_v, acc=b_o, input_precision="ieee")
            tl.store(o + v_offs, b_o.to(o.dtype.element_ty), mask=rmask[:, None])
        elif INNER_DEFS:
            if (local_t + 1) * BT <= length:
                rows = local_t * BT + tl.arange(0, BT)
                cv = tl.max_contiguous(tl.multiple_of(tl.arange(0, V), V), V)
                ck = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
                q_offs = (base + rows[:, None] * H) * K + ck[None, :]
                h_offs = cv[:, None] * K + ck[None, :]
                b_q = (tl.load(q + q_offs).to(tl.float32) * scale).to(
                    q.dtype.element_ty
                )
                b_g = tl.load(g + q_offs)
                b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
                b_h = tl.load(h_base + h_offs)
                b_o = tl.dot(
                    b_qg, tl.trans(b_h), out_dtype=tl.float32, input_precision="ieee"
                )
                ca = tl.max_contiguous(tl.multiple_of(tl.arange(0, BT), BT), BT)
                a_offs = (base + rows[:, None] * H) * BT + ca[None, :]
                v_offs = (base + rows[:, None] * H) * V + cv[None, :]
                b_A = tl.load(A + a_offs)
                b_v = tl.load(v + v_offs)
                m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]
                b_A = tl.where(m_s, b_A, 0.0).to(b_v.dtype)
                b_o = tl.dot(b_A, b_v, acc=b_o, input_precision="ieee")
                tl.store(o + v_offs, b_o.to(o.dtype.element_ty))
            else:
                rows = local_t * BT + tl.arange(0, BT)
                rmask = rows < length
                cv = tl.max_contiguous(tl.multiple_of(tl.arange(0, V), V), V)
                ck = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
                q_offs = (base + rows[:, None] * H) * K + ck[None, :]
                h_offs = cv[:, None] * K + ck[None, :]
                b_q = (
                    tl.load(q + q_offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                    * scale
                ).to(q.dtype.element_ty)
                b_g = tl.load(g + q_offs, mask=rmask[:, None], other=0.0)
                b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
                b_h = tl.load(h_base + h_offs)
                b_o = tl.dot(
                    b_qg, tl.trans(b_h), out_dtype=tl.float32, input_precision="ieee"
                )
                ca = tl.max_contiguous(tl.multiple_of(tl.arange(0, BT), BT), BT)
                a_offs = (base + rows[:, None] * H) * BT + ca[None, :]
                v_offs = (base + rows[:, None] * H) * V + cv[None, :]
                b_A = tl.load(A + a_offs, mask=rmask[:, None], other=0.0)
                b_v = tl.load(v + v_offs, mask=rmask[:, None], other=0.0)
                m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]
                b_A = tl.where(m_s, b_A, 0.0).to(b_v.dtype)
                b_o = tl.dot(b_A, b_v, acc=b_o, input_precision="ieee")
                tl.store(o + v_offs, b_o.to(o.dtype.element_ty), mask=rmask[:, None])
        else:
            rows = local_t * BT + tl.arange(0, BT)
            cv = tl.max_contiguous(tl.multiple_of(tl.arange(0, V), V), V)
            ck = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
            ca = tl.max_contiguous(tl.multiple_of(tl.arange(0, BT), BT), BT)
            m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]

            if (local_t + 1) * BT <= length:
                q_offs = (base + rows[:, None] * H) * K + ck[None, :]
                h_offs = cv[:, None] * K + ck[None, :]
                b_q = (tl.load(q + q_offs).to(tl.float32) * scale).to(
                    q.dtype.element_ty
                )
                b_g = tl.load(g + q_offs)
                b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
                b_h = tl.load(h_base + h_offs)
                b_o = tl.zeros([BT, V], dtype=tl.float32)
                b_o = tl.dot(b_qg, tl.trans(b_h), acc=b_o, input_precision="ieee")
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
                h_offs = cv[:, None] * K + ck[None, :]
                b_q = (
                    tl.load(q + q_offs, mask=rmask[:, None], other=0.0).to(tl.float32)
                    * scale
                ).to(q.dtype.element_ty)
                b_g = tl.load(g + q_offs, mask=rmask[:, None], other=0.0)
                b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
                b_h = tl.load(h_base + h_offs)
                b_o = tl.zeros([BT, V], dtype=tl.float32)
                b_o = tl.dot(b_qg, tl.trans(b_h), acc=b_o, input_precision="ieee")
                a_offs = (base + rows[:, None] * H) * BT + ca[None, :]
                v_offs = (base + rows[:, None] * H) * V + cv[None, :]
                b_A = tl.load(A + a_offs, mask=rmask[:, None], other=0.0)
                b_v = tl.load(v + v_offs, mask=rmask[:, None], other=0.0)
                b_A = tl.where(m_s, b_A, 0.0).to(b_v.dtype)
                b_o = tl.dot(b_A, b_v, acc=b_o, input_precision="ieee")
                tl.store(o + v_offs, b_o.to(o.dtype.element_ty), mask=rmask[:, None])


@libentry()
@triton.jit(do_not_specialize=["T"])
def _gla_metax_short_kernel(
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
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    PADDED_INDICES: tl.constexpr = False,
    INLINE_N: tl.constexpr = 0,
):
    i_v, i_bh, i_t = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    valid = True
    local_t = i_t
    if IS_VARLEN:
        i_tg = i_t
        if chunk_indices is None:
            if INLINE_N > 1:
                bos, eos, local_t, valid = _inline_packed_bounds(
                    cu_seqlens, T, i_t, INLINE_N, BT
                )
            else:
                bos, eos, valid = _packed_sequence_bounds(cu_seqlens, T, i_t, BT)
            length = eos - bos
        else:
            if PADDED_INDICES:
                valid = tl.load(chunk_indices + i_t * 2) >= 0
            if valid:
                i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
                local_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + i_n).to(tl.int32)
                eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
                length = eos - bos
            else:
                bos = 0
                length = 0
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T
        length = T

    if valid:
        rows = local_t * BT + tl.arange(0, ROW_TILE)
        rmask = rows < length
        cv = tl.max_contiguous(tl.multiple_of(i_v * BV + tl.arange(0, BV), BV), BV)
        ck = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
        ca = tl.arange(0, ROW_TILE)
        base = bos * H + i_h
        h_base = h + (i_tg * H + i_h).to(tl.int64) * (V * K)
        m_s = tl.arange(0, ROW_TILE)[:, None] >= tl.arange(0, ROW_TILE)[None, :]

        q_offs = (base + rows[:, None] * H) * K + ck[None, :]
        h_offs = cv[:, None] * K + ck[None, :]
        b_q = (
            tl.load(q + q_offs, mask=rmask[:, None], other=0.0).to(tl.float32) * scale
        ).to(q.dtype.element_ty)
        b_g = tl.load(g + q_offs, mask=rmask[:, None], other=0.0)
        b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
        b_h = tl.load(h_base + h_offs)
        b_o = tl.dot(b_qg, tl.trans(b_h), out_dtype=tl.float32, input_precision="ieee")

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
    """MetaX C550 optimized KDA ``chunk_gla_fwd_o_gk``."""
    logger.debug("GEMS_METAX CHUNK_GLA_FWD_O_GK")
    B, T, H, K, V, BT, state_chunks, input_device, _dtype = _validate_inputs(
        q, v, g, A, h, o, scale, chunk_size
    )
    with _device_context(input_device):
        is_std_square = BT == 64 and K == V and K in (64, 128)
        NT, chunk_indices, generated = _prepare_indices(
            input_device,
            B,
            T,
            BT,
            cu_seqlens,
            chunk_indices,
            allow_inline=is_std_square,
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

        if is_std_square:
            if K == 128 and T <= 32:
                _gla_metax_short_kernel[(V // 64, B * H, NT)](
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
                    cu_seqlens is not None,
                    generated,
                    inline_n,
                    num_warps=2,
                    num_stages=2,
                )
                return o

            is_single_or_dense = chunk_indices is None and inline_n <= 1
            unified_mask = q.dtype == torch.float16 and is_single_or_dense
            inner_defs = q.dtype == torch.float16 and not unified_mask
            head_first = A.dtype == torch.float32 or unified_mask or H >= 96
            grid = (B * H, NT) if head_first else (NT, B * H)
            _gla_metax_128_kernel[grid](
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
                head_first,
                cu_seqlens is not None,
                generated,
                inline_n,
                unified_mask,
                inner_defs,
                num_warps=2 if K == 64 else 4,
                num_stages=2,
            )
            return o

        BK = 64
        BV = 64 if (BT == 128 or V <= 96) else 128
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
            num_warps=2 if BT == 128 else 4,
            num_stages=1 if BT == 128 else 2,
        )
    return o
