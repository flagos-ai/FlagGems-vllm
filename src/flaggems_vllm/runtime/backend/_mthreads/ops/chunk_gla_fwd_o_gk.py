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
"""Moore Threads (MUSA) FlagTree implementation for KDA ``chunk_gla_fwd_o_gk``.

Three-path dispatch tailored to MUSA GPUs:
  1. Short prompts (``T <= 32, BT=64, K=V in (64, 128)``):
     ``_gla_mthreads_short_kernel`` trims the row tile to ``32`` with
     ``num_warps=8, num_stages=1`` (0 spills) to avoid wasted padded rows.
  2. Standard KDA path (``BT=64, K=V in (64, 128), T > 32``):
     ``_gla_mthreads_half32_kernel`` splits each 64-row chunk into two 32-row
     halves placed innermost on a head-major 3D grid (``(2, B*H, NT)`` for
     ``BV=V``, or ``(4, B*H, NT)`` with ``BV=64`` when ``V=128`` and
     ``NT * B * H <= 512``):
       - Adjacent halves ``i_r = 0, 1`` execute concurrently and reuse state
         ``h`` and ``v[0:32]`` in L2 cache.
       - The top half ``i_r = 0`` skips the strictly upper-triangular
         ``A[0:32, 32:64]`` quadrant completely, cutting ``A`` global reads
         by 25%.
       - ``num_warps=8, num_stages=1`` keeps register pressure low (0 spills),
         combined with full-chunk unmasked fast paths, deferred output offsets,
         single-sequence ``chunk_indices`` bypass, inline packed varlen lookup
         (``N <= 8``), and capability-guarded ``enable_llc_opt=True``.
  3. Generic fallback: shared portable ``chunk_gla_fwd_o_gk_kernel`` for
     non-standard ``BT``, ``K``, or ``V``.
"""

import logging
from dataclasses import fields
from typing import Dict, Optional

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


def _detect_musa_launch_opts() -> Dict[str, bool]:
    """Enable MUSA LLC backend optimization when supported by FlagTree."""
    try:
        from triton.backends.mthreads.compiler import MUSAOptions

        if any(f.name == "enable_llc_opt" for f in fields(MUSAOptions)):
            return {"enable_llc_opt": True}
    except Exception:
        pass
    return {}


_MUSA_LAUNCH_OPTS: Dict[str, bool] = _detect_musa_launch_opts()


@libentry()
@triton.jit(do_not_specialize=["T"])
def _gla_mthreads_half32_kernel(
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
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    PADDED_INDICES: tl.constexpr = False,
    INLINE_N: tl.constexpr = 0,
):
    NV: tl.constexpr = V // BV
    if NV == 1:
        i_r, i_bh, i_t = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        i_v = 0
    else:
        p0, i_bh, i_t = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        i_v = p0 % NV
        i_r = p0 // NV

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

        row_start = i_r * 32
        if local_t * BT + row_start < length:
            rows = local_t * BT + row_start + tl.arange(0, 32)
            cv = tl.max_contiguous(tl.multiple_of(i_v * BV + tl.arange(0, BV), BV), BV)
            ck = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
            base = bos * H + i_h
            h_base = h + (i_tg * H + i_h).to(tl.int64) * (V * K)
            q_offs = (base + rows[:, None] * H) * K + ck[None, :]
            h_offs = cv[:, None] * K + ck[None, :]

            if local_t * BT + row_start + 32 <= length:
                b_q = (tl.load(q + q_offs) * scale).to(q.dtype.element_ty)
                b_g = tl.load(g + q_offs)
                b_qg = (b_q * tl.exp2(b_g)).to(q.dtype.element_ty)
                b_h = tl.load(h_base + h_offs)
                b_o = tl.dot(
                    b_qg, tl.trans(b_h), out_dtype=tl.float32, input_precision="ieee"
                )
                o_offs = (base + rows[:, None] * H) * V + cv[None, :]
                if i_r == 0:
                    ca0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 32), 32), 32)
                    ms0 = tl.arange(0, 32)[:, None] >= tl.arange(0, 32)[None, :]
                    a0_offs = (base + rows[:, None] * H) * BT + ca0[None, :]
                    b_A0 = tl.where(ms0, tl.load(A + a0_offs), 0.0).to(
                        v.dtype.element_ty
                    )
                    b_v0 = tl.load(v + o_offs)
                    b_o = tl.dot(b_A0, b_v0, acc=b_o, input_precision="ieee")
                else:
                    ca1 = tl.max_contiguous(tl.multiple_of(tl.arange(0, BT), BT), BT)
                    v1_rows = local_t * BT + tl.arange(0, BT)
                    ms1 = (32 + tl.arange(0, 32))[:, None] >= tl.arange(0, BT)[None, :]
                    a1_offs = (base + rows[:, None] * H) * BT + ca1[None, :]
                    v1_offs = (base + v1_rows[:, None] * H) * V + cv[None, :]
                    b_A1 = tl.where(ms1, tl.load(A + a1_offs), 0.0).to(
                        v.dtype.element_ty
                    )
                    b_v1 = tl.load(v + v1_offs)
                    b_o = tl.dot(b_A1, b_v1, acc=b_o, input_precision="ieee")
                tl.store(o + o_offs, b_o.to(o.dtype.element_ty))
            else:
                rmask = rows < length
                b_q = (tl.load(q + q_offs, mask=rmask[:, None], other=0.0) * scale).to(
                    q.dtype.element_ty
                )
                b_g = tl.load(g + q_offs, mask=rmask[:, None], other=0.0)
                b_qg = (b_q * tl.exp2(b_g)).to(q.dtype.element_ty)
                b_h = tl.load(h_base + h_offs)
                b_o = tl.dot(
                    b_qg, tl.trans(b_h), out_dtype=tl.float32, input_precision="ieee"
                )
                o_offs = (base + rows[:, None] * H) * V + cv[None, :]
                if i_r == 0:
                    ca0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 32), 32), 32)
                    ms0 = tl.arange(0, 32)[:, None] >= tl.arange(0, 32)[None, :]
                    a0_offs = (base + rows[:, None] * H) * BT + ca0[None, :]
                    b_A0 = tl.where(
                        ms0,
                        tl.load(A + a0_offs, mask=rmask[:, None], other=0.0),
                        0.0,
                    ).to(v.dtype.element_ty)
                    b_v0 = tl.load(v + o_offs, mask=rmask[:, None], other=0.0)
                    b_o = tl.dot(b_A0, b_v0, acc=b_o, input_precision="ieee")
                else:
                    ca1 = tl.max_contiguous(tl.multiple_of(tl.arange(0, BT), BT), BT)
                    v1_rows = local_t * BT + tl.arange(0, BT)
                    vmask = v1_rows < length
                    ms1 = (32 + tl.arange(0, 32))[:, None] >= tl.arange(0, BT)[None, :]
                    a1_offs = (base + rows[:, None] * H) * BT + ca1[None, :]
                    v1_offs = (base + v1_rows[:, None] * H) * V + cv[None, :]
                    b_A1 = tl.where(
                        ms1,
                        tl.load(A + a1_offs, mask=rmask[:, None], other=0.0),
                        0.0,
                    ).to(v.dtype.element_ty)
                    b_v1 = tl.load(v + v1_offs, mask=vmask[:, None], other=0.0)
                    b_o = tl.dot(b_A1, b_v1, acc=b_o, input_precision="ieee")
                tl.store(o + o_offs, b_o.to(o.dtype.element_ty), mask=rmask[:, None])


@libentry()
@triton.jit(do_not_specialize=["T"])
def _gla_mthreads_short_kernel(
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

        rows = local_t * BT + tl.arange(0, 32)
        rmask = rows < length
        cv = tl.max_contiguous(tl.multiple_of(tl.arange(0, V), V), V)
        ck = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
        ca = tl.max_contiguous(tl.multiple_of(tl.arange(0, 32), 32), 32)
        base = bos * H + i_h
        h_base = h + (i_tg * H + i_h).to(tl.int64) * (V * K)
        q_offs = (base + rows[:, None] * H) * K + ck[None, :]
        h_offs = cv[:, None] * K + ck[None, :]
        b_q = (tl.load(q + q_offs, mask=rmask[:, None], other=0.0) * scale).to(
            q.dtype.element_ty
        )
        b_g = tl.load(g + q_offs, mask=rmask[:, None], other=0.0)
        b_qg = (b_q * tl.exp2(b_g)).to(q.dtype.element_ty)
        b_h = tl.load(h_base + h_offs)
        b_o = tl.dot(b_qg, tl.trans(b_h), out_dtype=tl.float32, input_precision="ieee")

        a_offs = (base + rows[:, None] * H) * BT + ca[None, :]
        v_offs = (base + rows[:, None] * H) * V + cv[None, :]
        m_s = tl.arange(0, 32)[:, None] >= tl.arange(0, 32)[None, :]
        b_A = tl.where(
            m_s, tl.load(A + a_offs, mask=rmask[:, None], other=0.0), 0.0
        ).to(v.dtype.element_ty)
        b_v = tl.load(v + v_offs, mask=rmask[:, None], other=0.0)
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
    """Moore Threads (MUSA) optimized KDA ``chunk_gla_fwd_o_gk``."""
    logger.debug("GEMS_MTHREADS CHUNK_GLA_FWD_O_GK")
    B, T, H, K, V, BT, state_chunks, input_device, _dtype = _validate_inputs(
        q, v, g, A, h, o, scale, chunk_size
    )
    with _device_context(input_device):
        is_std = BT == 64 and K == V and K in (64, 128)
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

        is_varlen = cu_seqlens is not None
        inline_n = cu_seqlens.numel() - 1 if is_varlen and chunk_indices is None else 0

        if is_std:
            if T <= 32:
                _gla_mthreads_short_kernel[(B * H, NT)](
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
                    is_varlen,
                    generated,
                    inline_n,
                    num_warps=8,
                    num_stages=1,
                    **_MUSA_LAUNCH_OPTS,
                )
                return o

            bv = 64 if (V == 64 or NT * B * H <= 512) else 128
            _gla_mthreads_half32_kernel[(2 * (V // bv), B * H, NT)](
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
                bv,
                is_varlen,
                generated,
                inline_n,
                num_warps=8,
                num_stages=1,
                **_MUSA_LAUNCH_OPTS,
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
            is_varlen,
            generated,
            inline_n,
            num_warps=4,
            num_stages=1,
            **_MUSA_LAUNCH_OPTS,
        )
    return o
