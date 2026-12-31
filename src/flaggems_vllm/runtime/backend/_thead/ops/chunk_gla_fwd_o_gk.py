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
"""T-Head PPU-ZW810E FlagTree implementation for KDA ``chunk_gla_fwd_o_gk``.

Three-path dispatch tailored to T-Head PPU-ZW810E (SM80-class, 64 SMs, 64 MB L2,
256 KB SMEM/SM, 131,072 regs/SM):
  1. Short prompts (``BT=64, K=V=128, T <= 32``): ``_thead_short_128_kernel``
     trims the row tile to ``32`` on the 2D head-innermost grid ``(B * H, NT)``
     with ``num_warps=4``, L1-bypass ``.cg`` loads, and streaming ``.cs``
     stores (spill-free, 16 KB SMEM).
  2. Standard KDA path (``BT=64, K=V=128, T > 32``):
     ``_thead_128_swizzle_kernel`` (falling back to ``_thead_128_plain_kernel``
     if TLE SMEM swizzle primitives are unavailable):
     - 2D head-innermost grid ``(B * H, NT)`` so all heads of a chunk sweep HBM
       contiguously without power-of-two L2/DRAM stride thrashing.
     - Explicit PPU shared-memory swizzling (``tle.gpu.swizzled_shared_layout``
       with ``nv_mma_shared_layout=False``): ``h_sm`` uses ``order=[0, 1]``
       (16 phases) and is loaded and stored first to free 32 regs/thread before
       ``q/g/exp2``; ``qg_sm`` uses ``order=[1, 0]`` (8 phases for ``fp32``
       ``A``, 16 phases for ``bf16``/``fp16`` ``A``); ``a_sm`` and ``v_sm`` use
       ``order=[1, 0]`` (8 phases) and reuse Dot 1's 48 KB SMEM.
     - Single-copy MMA (half I-cache footprint), deferred ``a_offs``/``v_offs``
       after Dot 1, L1-bypass ``.cg`` streaming loads on all 5 read-only
       inputs, and ``.cs`` streaming stores keep register pressure at
       ``98-100`` regs/thread (below the 102.4-reg cliff for 5 CTAs/SM at
       ``num_warps=8``, 0 spills), plus single-sequence ``chunk_indices``
       bypass.
  3. Generic fallback: shared portable ``chunk_gla_fwd_o_gk_kernel``.
"""

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.chunk_gla_fwd_o_gk import (
    _device_context,
    _packed_sequence_bounds,
    _prepare_indices,
    _validate_inputs,
    chunk_gla_fwd_o_gk_kernel,
)
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

logger = logging.getLogger(__name__)

__all__ = ["chunk_gla_fwd_o_gk"]

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle.language as tle

        _HAS_TLE_SWIZZLE = all(
            hasattr(getattr(tle, "gpu", None), attr)
            for attr in ("alloc", "local_ptr", "smem", "swizzled_shared_layout")
        )
    except Exception:
        tle = None
        _HAS_TLE_SWIZZLE = False
else:
    tle = None
    _HAS_TLE_SWIZZLE = False


if _HAS_TLE_SWIZZLE:

    @libentry()
    @triton.jit(do_not_specialize=["T"])
    def _thead_128_swizzle_kernel(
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
        PADDED_INDICES: tl.constexpr,
        HAS_MASK: tl.constexpr,
        P_QG: tl.constexpr,
    ):
        bh, ct = tl.program_id(0), tl.program_id(1)
        batch, head = bh // H, bh % H
        valid = True
        local_t = ct
        if IS_VARLEN and chunk_indices is None:
            bos, eos, valid = _packed_sequence_bounds(cu_seqlens, T, ct, BT)
        elif IS_VARLEN and PADDED_INDICES:
            valid = tl.load(chunk_indices + ct * 2) >= 0

        if valid:
            if IS_VARLEN:
                i_tg = ct
                if chunk_indices is not None:
                    seq = tl.load(chunk_indices + ct * 2).to(tl.int32)
                    local_t = tl.load(chunk_indices + ct * 2 + 1).to(tl.int32)
                    bos = tl.load(cu_seqlens + seq).to(tl.int32)
                    eos = tl.load(cu_seqlens + seq + 1).to(tl.int32)
                length = eos - bos
            else:
                NT = tl.cdiv(T, BT)
                i_tg = batch * NT + ct
                bos = batch * T
                length = T

            rows = local_t * BT + tl.arange(0, BT)
            cv = tl.max_contiguous(tl.multiple_of(tl.arange(0, V), V), V)
            ck = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
            base = bos * H + head
            h_base = h + (i_tg * H + head).to(tl.int64) * (V * K)
            q_offs = (base + rows[:, None] * H) * K + ck[None, :]
            h_offs = cv[:, None] * K + ck[None, :]

            b_h = tl.load(h_base + h_offs, cache_modifier=".cg")
            h_sm = tle.gpu.local_ptr(
                tle.gpu.alloc(
                    [K, V],
                    dtype=h.dtype.element_ty,
                    scope=tle.gpu.smem,
                    nv_mma_shared_layout=False,
                    layout=tle.gpu.swizzled_shared_layout(
                        8, 1, 16, [0, 1], [1, 1], [1, 1], [1, 1], [0, 1]
                    ),
                )
            )
            tl.store(h_sm, tl.trans(b_h))

            if not HAS_MASK:
                b_q = (
                    tl.load(q + q_offs, cache_modifier=".cg").to(tl.float32) * scale
                ).to(q.dtype.element_ty)
                b_g = tl.load(g + q_offs, cache_modifier=".cg")
                b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
            else:
                if (local_t + 1) * BT <= length:
                    b_q = (
                        tl.load(q + q_offs, cache_modifier=".cg").to(tl.float32) * scale
                    ).to(q.dtype.element_ty)
                    b_g = tl.load(g + q_offs, cache_modifier=".cg")
                    b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
                else:
                    rmask = rows < length
                    b_q = (
                        tl.load(
                            q + q_offs,
                            mask=rmask[:, None],
                            other=0.0,
                            cache_modifier=".cg",
                        ).to(tl.float32)
                        * scale
                    ).to(q.dtype.element_ty)
                    b_g = tl.load(
                        g + q_offs,
                        mask=rmask[:, None],
                        other=0.0,
                        cache_modifier=".cg",
                    )
                    b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)

            qg_sm = tle.gpu.local_ptr(
                tle.gpu.alloc(
                    [BT, K],
                    dtype=q.dtype.element_ty,
                    scope=tle.gpu.smem,
                    nv_mma_shared_layout=False,
                    layout=tle.gpu.swizzled_shared_layout(
                        8, 1, P_QG, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                    ),
                )
            )
            tl.store(qg_sm, b_qg)
            b_o = tl.dot(tl.load(qg_sm), tl.load(h_sm))

            ca = tl.max_contiguous(tl.multiple_of(tl.arange(0, BT), BT), BT)
            a_offs = (base + rows[:, None] * H) * BT + ca[None, :]
            v_offs = (base + rows[:, None] * H) * V + cv[None, :]
            m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]
            if not HAS_MASK:
                b_A = tl.where(m_s, tl.load(A + a_offs, cache_modifier=".cg"), 0.0).to(
                    v.dtype.element_ty
                )
                b_v = tl.load(v + v_offs, cache_modifier=".cg")
            else:
                if (local_t + 1) * BT <= length:
                    b_A = tl.where(
                        m_s, tl.load(A + a_offs, cache_modifier=".cg"), 0.0
                    ).to(v.dtype.element_ty)
                    b_v = tl.load(v + v_offs, cache_modifier=".cg")
                else:
                    rmask = rows < length
                    b_A = tl.where(
                        m_s,
                        tl.load(
                            A + a_offs,
                            mask=rmask[:, None],
                            other=0.0,
                            cache_modifier=".cg",
                        ),
                        0.0,
                    ).to(v.dtype.element_ty)
                    b_v = tl.load(
                        v + v_offs,
                        mask=rmask[:, None],
                        other=0.0,
                        cache_modifier=".cg",
                    )

            a_sm = tle.gpu.local_ptr(
                tle.gpu.alloc(
                    [BT, BT],
                    dtype=v.dtype.element_ty,
                    scope=tle.gpu.smem,
                    nv_mma_shared_layout=False,
                    layout=tle.gpu.swizzled_shared_layout(
                        8, 1, 8, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                    ),
                )
            )
            v_sm = tle.gpu.local_ptr(
                tle.gpu.alloc(
                    [BT, V],
                    dtype=v.dtype.element_ty,
                    scope=tle.gpu.smem,
                    nv_mma_shared_layout=False,
                    layout=tle.gpu.swizzled_shared_layout(
                        8, 1, 8, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                    ),
                )
            )
            tl.store(a_sm, b_A)
            tl.store(v_sm, b_v)
            b_o = tl.dot(tl.load(a_sm), tl.load(v_sm), acc=b_o)

            if not HAS_MASK:
                tl.store(o + v_offs, b_o.to(o.dtype.element_ty), cache_modifier=".cs")
            else:
                if (local_t + 1) * BT <= length:
                    tl.store(
                        o + v_offs, b_o.to(o.dtype.element_ty), cache_modifier=".cs"
                    )
                else:
                    rmask = rows < length
                    tl.store(
                        o + v_offs,
                        b_o.to(o.dtype.element_ty),
                        mask=rmask[:, None],
                        cache_modifier=".cs",
                    )


@libentry()
@triton.jit(do_not_specialize=["T"])
def _thead_128_plain_kernel(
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
    PADDED_INDICES: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    bh, ct = tl.program_id(0), tl.program_id(1)
    batch, head = bh // H, bh % H
    valid = True
    local_t = ct
    if IS_VARLEN and chunk_indices is None:
        bos, eos, valid = _packed_sequence_bounds(cu_seqlens, T, ct, BT)
    elif IS_VARLEN and PADDED_INDICES:
        valid = tl.load(chunk_indices + ct * 2) >= 0

    if valid:
        if IS_VARLEN:
            i_tg = ct
            if chunk_indices is not None:
                seq = tl.load(chunk_indices + ct * 2).to(tl.int32)
                local_t = tl.load(chunk_indices + ct * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + seq).to(tl.int32)
                eos = tl.load(cu_seqlens + seq + 1).to(tl.int32)
            length = eos - bos
        else:
            NT = tl.cdiv(T, BT)
            i_tg = batch * NT + ct
            bos = batch * T
            length = T

        rows = local_t * BT + tl.arange(0, BT)
        cv = tl.max_contiguous(tl.multiple_of(tl.arange(0, V), V), V)
        ck = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
        base = bos * H + head
        h_base = h + (i_tg * H + head).to(tl.int64) * (V * K)
        q_offs = (base + rows[:, None] * H) * K + ck[None, :]
        h_offs = cv[:, None] * K + ck[None, :]

        if not HAS_MASK:
            b_q = (tl.load(q + q_offs, cache_modifier=".cg").to(tl.float32) * scale).to(
                q.dtype.element_ty
            )
            b_g = tl.load(g + q_offs, cache_modifier=".cg")
            b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
        else:
            if (local_t + 1) * BT <= length:
                b_q = (
                    tl.load(q + q_offs, cache_modifier=".cg").to(tl.float32) * scale
                ).to(q.dtype.element_ty)
                b_g = tl.load(g + q_offs, cache_modifier=".cg")
                b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
            else:
                rmask = rows < length
                b_q = (
                    tl.load(
                        q + q_offs,
                        mask=rmask[:, None],
                        other=0.0,
                        cache_modifier=".cg",
                    ).to(tl.float32)
                    * scale
                ).to(q.dtype.element_ty)
                b_g = tl.load(
                    g + q_offs, mask=rmask[:, None], other=0.0, cache_modifier=".cg"
                )
                b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)

        b_h = tl.load(h_base + h_offs, cache_modifier=".cg")
        b_o = tl.dot(b_qg, tl.trans(b_h))

        ca = tl.max_contiguous(tl.multiple_of(tl.arange(0, BT), BT), BT)
        a_offs = (base + rows[:, None] * H) * BT + ca[None, :]
        v_offs = (base + rows[:, None] * H) * V + cv[None, :]
        m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]
        if not HAS_MASK:
            b_A = tl.where(m_s, tl.load(A + a_offs, cache_modifier=".cg"), 0.0).to(
                v.dtype.element_ty
            )
            b_v = tl.load(v + v_offs, cache_modifier=".cg")
        else:
            if (local_t + 1) * BT <= length:
                b_A = tl.where(m_s, tl.load(A + a_offs, cache_modifier=".cg"), 0.0).to(
                    v.dtype.element_ty
                )
                b_v = tl.load(v + v_offs, cache_modifier=".cg")
            else:
                rmask = rows < length
                b_A = tl.where(
                    m_s,
                    tl.load(
                        A + a_offs,
                        mask=rmask[:, None],
                        other=0.0,
                        cache_modifier=".cg",
                    ),
                    0.0,
                ).to(v.dtype.element_ty)
                b_v = tl.load(
                    v + v_offs, mask=rmask[:, None], other=0.0, cache_modifier=".cg"
                )

        b_o = tl.dot(b_A, b_v, acc=b_o)

        if not HAS_MASK:
            tl.store(o + v_offs, b_o.to(o.dtype.element_ty), cache_modifier=".cs")
        else:
            if (local_t + 1) * BT <= length:
                tl.store(o + v_offs, b_o.to(o.dtype.element_ty), cache_modifier=".cs")
            else:
                rmask = rows < length
                tl.store(
                    o + v_offs,
                    b_o.to(o.dtype.element_ty),
                    mask=rmask[:, None],
                    cache_modifier=".cs",
                )


@libentry()
@triton.jit(do_not_specialize=["T"])
def _thead_short_128_kernel(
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
    IS_VARLEN: tl.constexpr,
    PADDED_INDICES: tl.constexpr = False,
):
    bh, ct = tl.program_id(0), tl.program_id(1)
    batch, head = bh // H, bh % H
    valid = True
    local_t = ct
    if IS_VARLEN and chunk_indices is None:
        bos, eos, valid = _packed_sequence_bounds(cu_seqlens, T, ct, BT)
    elif IS_VARLEN and PADDED_INDICES:
        valid = tl.load(chunk_indices + ct * 2) >= 0

    if valid:
        if IS_VARLEN:
            i_tg = ct
            if chunk_indices is not None:
                seq = tl.load(chunk_indices + ct * 2).to(tl.int32)
                local_t = tl.load(chunk_indices + ct * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + seq).to(tl.int32)
                eos = tl.load(cu_seqlens + seq + 1).to(tl.int32)
            length = eos - bos
        else:
            NT = tl.cdiv(T, BT)
            i_tg = batch * NT + ct
            bos = batch * T
            length = T

        rows = local_t * BT + tl.arange(0, ROW_TILE)
        rmask = rows < length
        cv = tl.max_contiguous(tl.multiple_of(tl.arange(0, V), V), V)
        ck = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
        base = bos * H + head
        h_base = h + (i_tg * H + head).to(tl.int64) * (V * K)
        q_offs = (base + rows[:, None] * H) * K + ck[None, :]
        h_offs = cv[:, None] * K + ck[None, :]

        b_q = (
            tl.load(
                q + q_offs, mask=rmask[:, None], other=0.0, cache_modifier=".cg"
            ).to(tl.float32)
            * scale
        ).to(q.dtype.element_ty)
        b_g = tl.load(g + q_offs, mask=rmask[:, None], other=0.0, cache_modifier=".cg")
        b_qg = (b_q.to(tl.float32) * tl.exp2(b_g)).to(q.dtype.element_ty)
        b_h = tl.load(h_base + h_offs, cache_modifier=".cg")
        b_o = tl.dot(b_qg, tl.trans(b_h))

        ca = tl.arange(0, ROW_TILE)
        a_offs = (base + rows[:, None] * H) * BT + ca[None, :]
        v_offs = (base + rows[:, None] * H) * V + cv[None, :]
        b_A = tl.load(A + a_offs, mask=rmask[:, None], other=0.0, cache_modifier=".cg")
        b_v = tl.load(v + v_offs, mask=rmask[:, None], other=0.0, cache_modifier=".cg")
        m_s = tl.arange(0, ROW_TILE)[:, None] >= tl.arange(0, ROW_TILE)[None, :]
        b_A = tl.where(m_s, b_A, 0.0).to(b_v.dtype)
        b_o = tl.dot(b_A, b_v, acc=b_o)
        tl.store(
            o + v_offs,
            b_o.to(o.dtype.element_ty),
            mask=rmask[:, None],
            cache_modifier=".cs",
        )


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
    """T-Head PPU-ZW810E optimized KDA ``chunk_gla_fwd_o_gk``."""
    logger.debug("GEMS_THEAD CHUNK_GLA_FWD_O_GK")
    B, T, H, K, V, BT, state_chunks, input_device, _dtype = _validate_inputs(
        q, v, g, A, h, o, scale, chunk_size
    )
    with _device_context(input_device):
        NT, chunk_indices, generated = _prepare_indices(
            input_device,
            B,
            T,
            BT,
            cu_seqlens,
            chunk_indices,
            allow_skip_single_indices=True,
        )
        minimum = triton.cdiv(T, BT) if generated else NT * B
        maximum = NT if cu_seqlens is not None else NT * B
        if not minimum <= state_chunks <= maximum:
            raise ValueError("h has the wrong number of chunks")
        if not T:
            return o

        is_varlen = cu_seqlens is not None
        if BT == 64 and K == 128 and V == 128:
            if T <= 32:
                _thead_short_128_kernel[(B * H, NT)](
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
                    is_varlen,
                    generated,
                    num_warps=4,
                    num_stages=2,
                )
                return o

            has_mask = is_varlen or (T % 64 != 0)
            if _HAS_TLE_SWIZZLE:
                p_qg = 8 if A.dtype == torch.float32 else 16
                _thead_128_swizzle_kernel[(B * H, NT)](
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
                    has_mask,
                    p_qg,
                    num_warps=8,
                    num_stages=2,
                )
            else:
                _thead_128_plain_kernel[(B * H, NT)](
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
                    has_mask,
                    num_warps=8,
                    num_stages=2,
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
            num_warps=4,
            num_stages=2 if BT <= 64 else 1,
        )
    return o
