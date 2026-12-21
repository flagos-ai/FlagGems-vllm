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
"""Moore Threads MTT S5000 FlagTree implementation for KDA ``recompute_w_u_fwd``.

Two-path dispatch tailored to Moore Threads MTT S5000 (MUSA 3.1, 60 MPs, 60 MB L2):
  1. Main path (``_mthreads_kfirst_kernel``) for ``BT == 64`` and
     ``K == V in (64, 128)`` across all sequence lengths:
     - 3D grid ``(K // 64, B * H, NT)`` placing the 64-col tile and head axes
       innermost so sibling halves share ``A`` (8 KB) and ``beta`` in the 60 MB
       L2 cache while heads of each chunk sweep HBM contiguously.
     - K-first two-dot structure (``kg`` + ``w = A @ kb`` before loading ``v``
       and computing ``u = A @ vb``), avoiding ``tl.join``/``tl.split`` register
       inflation and runtime ``if/else`` branch overhead via compile-time
       ``HAS_MASK`` specialization. Keeps register usage at 53-59 regs/thread
       with zero spills and 16 KB SMEM at ``num_warps=8, num_stages=2``,
       achieving full MP occupancy and ~1.30 TB/s effective bandwidth.
     - Skips redundant ``chunk_indices`` reads for single-sequence varlen inputs
       and inlines packed varlen lookup for ``N <= 8``.
  2. Generic fallback: shared portable Triton kernel for non-standard ``BT``,
     ``K != V``, or other head dimensions.
"""

import logging
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.recompute_w_u_fwd import (
    _device_context,
    _inline_packed_long,
    _packed_sequence_bounds,
    _prepare_indices,
    _short_packed_bounds,
    _validate_inputs,
    recompute_w_u_fwd_kernel,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

__all__ = ["recompute_w_u_fwd"]


@libentry()
@triton.jit(do_not_specialize=["T"])
def _mthreads_kfirst_kernel(
    k,
    v,
    g,
    beta,
    a,
    w,
    u,
    kg,
    cu,
    indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    PADDED_INDICES: tl.constexpr,
    SEQUENCES: tl.constexpr = 0,
    LONG_INLINE: tl.constexpr = False,
    HAS_MASK: tl.constexpr = True,
):
    tile, bh, chunk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    batch, head = bh // H, bh % H
    valid = True
    local = 0
    if IS_VARLEN and indices is None:
        if LONG_INLINE:
            bos, eos, local, valid = _inline_packed_long(cu, T, chunk, SEQUENCES)
        elif SEQUENCES > 1:
            bos, eos, _, valid = _short_packed_bounds(cu, T, chunk, SEQUENCES, 8)
        else:
            bos, eos, valid = _packed_sequence_bounds(cu, T, chunk, 64)
    elif IS_VARLEN and PADDED_INDICES:
        valid = tl.load(indices + chunk * 2) >= 0

    if valid:
        if IS_VARLEN:
            if indices is None:
                if LONG_INLINE:
                    chunk = local
                elif SEQUENCES > 1:
                    chunk = 0
                start, length = bos, eos - bos
            else:
                seq = tl.load(indices + chunk * 2).to(tl.int32)
                chunk = tl.load(indices + chunk * 2 + 1).to(tl.int32)
                start = tl.load(cu + seq).to(tl.int32)
                length = tl.load(cu + seq + 1).to(tl.int32) - start
        else:
            start, length = batch * T, T

        rows = chunk * 64 + tl.arange(0, 64)
        ca = tl.max_contiguous(tl.multiple_of(tl.arange(0, 64), 64), 64)
        cols = tl.max_contiguous(tl.multiple_of(tile * 64 + tl.arange(0, 64), 64), 64)
        base = start * H + head
        offs = (base + rows[:, None] * H) * K + cols[None, :]
        a_offs = (base + rows[:, None] * H) * 64 + ca[None, :]

        if HAS_MASK:
            rmask = rows < length
            aa = tl.load(a + a_offs, rmask[:, None], 0.0)
            bb = tl.load(beta + base + rows * H, rmask, 0.0)
            kk = tl.load(k + offs, rmask[:, None], 0.0)
            gg = tl.load(g + offs, rmask[:, None], 0.0)
            last_row = tl.minimum((chunk + 1) * 64, length) - 1
            gn = tl.load(g + (base + last_row * H) * K + cols)
            tl.store(
                kg + offs,
                (kk * tl.exp2(gn[None, :] - gg)).to(kg.dtype.element_ty),
                rmask[:, None],
            )
            kb = (kk * bb[:, None] * tl.exp2(gg)).to(kk.dtype)
            ww = tl.dot(aa, kb).to(w.dtype.element_ty)
            tl.store(w + offs, ww, rmask[:, None])
            vv = tl.load(v + offs, rmask[:, None], 0.0)
            vb = (vv * bb[:, None]).to(vv.dtype)
            uu = tl.dot(aa, vb).to(u.dtype.element_ty)
            tl.store(u + offs, uu, rmask[:, None])
        else:
            aa = tl.load(a + a_offs)
            bb = tl.load(beta + base + rows * H)
            kk = tl.load(k + offs)
            gg = tl.load(g + offs)
            gn = tl.load(g + (base + ((chunk + 1) * 64 - 1) * H) * K + cols)
            tl.store(
                kg + offs,
                (kk * tl.exp2(gn[None, :] - gg)).to(kg.dtype.element_ty),
            )
            kb = (kk * bb[:, None] * tl.exp2(gg)).to(kk.dtype)
            ww = tl.dot(aa, kb).to(w.dtype.element_ty)
            tl.store(w + offs, ww)
            vv = tl.load(v + offs)
            vb = (vv * bb[:, None]).to(vv.dtype)
            uu = tl.dot(aa, vb).to(u.dtype.element_ty)
            tl.store(u + offs, uu)


def recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    q: Optional[torch.Tensor] = None,
    gk: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, None, torch.Tensor]:
    """Moore Threads MTT S5000 ``recompute_w_u_fwd`` returning ``(w, u, None, kg)``."""
    logger.debug("GEMS_MTHREADS RECOMPUTE_W_U_FWD")
    B, T, H, K, V, BT, input_device, _ = _validate_inputs(k, v, beta, A, q, gk)
    w = torch.empty_like(k)
    u = torch.empty_like(v)
    kg = torch.empty_like(k)
    inline_multi = BT == 64 and K == V and K in (64, 128) and T >= 256

    with _device_context(input_device):
        NT, chunk_indices, generated = _prepare_indices(
            input_device,
            B,
            T,
            BT,
            cu_seqlens,
            chunk_indices,
            allow_inline_short=True,
            allow_inline_long=inline_multi,
            allow_skip_single_indices=True,
        )
        if not T:
            return w, u, None, kg

        seqs = (
            cu_seqlens.numel() - 1
            if cu_seqlens is not None and chunk_indices is None
            else 0
        )

        if BT == 64 and K == V and K in (64, 128):
            has_mask = cu_seqlens is not None or (T % 64 != 0)
            _mthreads_kfirst_kernel[(K // 64, B * H, NT)](
                k,
                v,
                gk,
                beta,
                A,
                w,
                u,
                kg,
                cu_seqlens,
                chunk_indices,
                T,
                H,
                K,
                IS_VARLEN=cu_seqlens is not None,
                PADDED_INDICES=generated,
                SEQUENCES=seqs,
                LONG_INLINE=inline_multi and generated and chunk_indices is None,
                HAS_MASK=has_mask,
                num_warps=8,
                num_stages=2,
            )
            return w, u, None, kg

        recompute_w_u_fwd_kernel[(NT, B * H)](
            k,
            kg,
            v,
            beta,
            w,
            u,
            A,
            gk,
            cu_seqlens,
            chunk_indices,
            T,
            H,
            K,
            V,
            BT,
            64,
            64,
            cu_seqlens is not None,
            generated,
            seqs,
            num_warps=8 if BT <= 64 else 4,
            num_stages=2 if BT <= 64 else 1,
        )
    return w, u, None, kg
