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
"""MetaX C550 FlagTree implementation for KDA ``recompute_w_u_fwd``.

Three-path dispatch tailored to MetaX C550 (MACA):
  1. Main path (``_recompute_paired_kernel``): 3D grid ``(K//64, NT, B*H)``
     putting the 64-col tile axis innermost so both halves of a head share
     ``A`` (8 KB) and ``beta`` in L2 cache and coalesce 256 B row bursts;
     stores ``kg`` before ``tl.dot`` to cut VGPR usage (``num_warps=8``),
     interleaves ``vb``/``kb`` via ``tl.join`` into one ``A @ rhs`` matmul,
     uses unmasked vector loads on full 64-row chunks, and inlines packed
     varlen lookup for ``N <= 8``.
  2. Tiny prompts (``_recompute_split_kernel``): splits ``u`` and ``w/kg``
     into independent blocks for 4x concurrency; trims ``ROW_TILE=32`` for
     ``16 < T <= 32``.
  3. Generic fallback: shared portable Triton kernel.
"""

import logging
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.recompute_w_u_fwd import (
    _device_context,
    _packed_sequence_bounds,
    _prepare_indices,
    _short_packed_bounds,
    _validate_inputs,
    recompute_w_u_fwd_kernel,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

__all__ = ["recompute_w_u_fwd"]


# ---------------------------------------------------------------------------
# MetaX packed-sequence inline helper & specialized kernels
# ---------------------------------------------------------------------------


@triton.jit
def _inline_packed_long(offsets, token_count, chunk, N: tl.constexpr):
    i = tl.arange(0, 8)
    a = tl.load(offsets + i, i < N, other=0).to(tl.int32)
    b = tl.load(offsets + i + 1, i < N, other=0).to(tl.int32)
    counts = tl.cdiv(tl.maximum(b - a, 0), 64)
    end_chunks = tl.cumsum(counts)
    previous = end_chunks - counts
    belongs = (chunk >= previous) & (chunk < end_chunks) & (i < N)
    found = tl.sum(belongs.to(tl.int32), 0) == 1
    start = tl.sum(tl.where(belongs, a, 0), 0)
    end = tl.sum(tl.where(belongs, b, 0), 0)
    local = chunk - tl.sum(tl.where(belongs, previous, 0), 0)
    return (
        start,
        end,
        local,
        found & (start >= 0) & (end > start) & (end <= token_count),
    )


@libentry()
@triton.jit(do_not_specialize=["T"])
def _recompute_paired_kernel(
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
):
    tile, chunk, bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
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

        if (chunk + 1) * 64 <= length:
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
            vv = tl.load(v + offs)
            vb = (vv * bb[:, None]).to(vv.dtype)
            rhs = tl.reshape(tl.join(vb, kb), (64, 128))
            joined = tl.dot(aa, rhs, input_precision="ieee")
            uu, ww = tl.split(tl.reshape(joined, (64, 64, 2)))
            tl.store(u + offs, uu.to(u.dtype.element_ty))
            tl.store(w + offs, ww.to(w.dtype.element_ty))
        else:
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
            vv = tl.load(v + offs, rmask[:, None], 0.0)
            vb = (vv * bb[:, None]).to(vv.dtype)
            rhs = tl.reshape(tl.join(vb, kb), (64, 128))
            joined = tl.dot(aa, rhs, input_precision="ieee")
            uu, ww = tl.split(tl.reshape(joined, (64, 64, 2)))
            tl.store(u + offs, uu.to(u.dtype.element_ty), rmask[:, None])
            tl.store(w + offs, ww.to(w.dtype.element_ty), rmask[:, None])


@libentry()
@triton.jit(do_not_specialize=["T"])
def _recompute_split_kernel(
    k,
    v,
    beta,
    A,
    gk,
    w,
    u,
    kg,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    PADDED_INDICES: tl.constexpr = False,
    SEQUENCES: tl.constexpr = 0,
    ROW_TILE: tl.constexpr = None,
):
    if ROW_TILE is None:
        ROW_TILE = BT
    ct, bh, which = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    batch, head = bh // H, bh % H
    valid = True
    if IS_VARLEN and chunk_indices is None:
        if SEQUENCES > 1:
            bos, eos, _, valid = _short_packed_bounds(cu_seqlens, T, ct, SEQUENCES, 8)
            ct = 0
        else:
            bos, eos, valid = _packed_sequence_bounds(cu_seqlens, T, ct, BT)
    elif IS_VARLEN and PADDED_INDICES:
        valid = tl.load(chunk_indices + ct * 2) >= 0

    if valid:
        if IS_VARLEN:
            if chunk_indices is not None:
                seq = tl.load(chunk_indices + ct * 2).to(tl.int32)
                ct = tl.load(chunk_indices + ct * 2 + 1).to(tl.int32)
                bos = tl.load(cu_seqlens + seq).to(tl.int32)
                eos = tl.load(cu_seqlens + seq + 1).to(tl.int32)
            T = eos - bos
        else:
            bos = batch * T

        rows = ct * BT + tl.arange(0, ROW_TILE)
        cols = tl.arange(0, ROW_TILE)
        aa = tl.load(
            A + ((bos + rows[:, None]) * H + head) * BT + cols[None, :],
            rows[:, None] < T,
            0.0,
        )
        bb = tl.load(beta + (bos + rows) * H + head, rows < T, 0.0)
        if which < tl.cdiv(V, BV):
            dim = which * BV + tl.arange(0, BV)
            offs = ((bos + rows[:, None]) * H + head) * V + dim[None, :]
            mask = (rows[:, None] < T) & (dim[None, :] < V)
            val = tl.load(v + offs, mask, 0.0)
            out_u = tl.dot(
                aa, (val * bb[:, None]).to(val.dtype), input_precision="ieee"
            )
            tl.store(u + offs, out_u.to(u.dtype.element_ty), mask)
        else:
            dim = (which - tl.cdiv(V, BV)) * BK + tl.arange(0, BK)
            offs = ((bos + rows[:, None]) * H + head) * K + dim[None, :]
            mask = (rows[:, None] < T) & (dim[None, :] < K)
            val = tl.load(k + offs, mask, 0.0)
            gate = tl.load(gk + offs, mask, 0.0)
            last = tl.minimum((ct + 1) * BT, T) - 1
            gn = tl.load(gk + ((bos + last) * H + head) * K + dim, dim < K, 0.0)
            tl.store(
                kg + offs,
                (val * tl.exp2(gn[None, :] - gate)).to(kg.dtype.element_ty),
                mask,
            )
            kb = (val * bb[:, None] * tl.exp2(gate)).to(val.dtype)
            out_w = tl.dot(aa, kb, input_precision="ieee")
            tl.store(w + offs, out_w.to(w.dtype.element_ty), mask)


# ---------------------------------------------------------------------------
# Public MetaX entrypoint
# ---------------------------------------------------------------------------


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
    """MetaX C550 optimized ``recompute_w_u_fwd`` returning ``(w, u, None, kg)``."""
    logger.debug("GEMS_METAX RECOMPUTE_W_U_FWD")
    B, T, H, K, V, BT, input_device, _ = _validate_inputs(k, v, beta, A, q, gk)
    w = torch.empty_like(k)
    u = torch.empty_like(v)
    kg = torch.empty_like(k)
    inline_multi = BT == 64 and K == 128 and V == 128 and T >= 256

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
        )
        if not T:
            return w, u, None, kg

        seqs = (
            cu_seqlens.numel() - 1
            if cu_seqlens is not None and chunk_indices is None
            else 0
        )

        if (
            BT == 64
            and K == V
            and K in (64, 128)
            and (T >= 256 or (cu_seqlens is not None and NT * B * H >= 256))
        ):
            _recompute_paired_kernel[(K // 64, NT, B * H)](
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
                num_warps=8,
                num_stages=2,
            )
            return w, u, None, kg

        if BT <= 64 and T < 256:
            use_short_tile = (
                B == 1
                and H == 64
                and K == 128
                and V == 128
                and BT == 64
                and 16 < T <= 32
                and cu_seqlens is not None
            )
            _recompute_split_kernel[
                (NT, B * H, triton.cdiv(K, 64) + triton.cdiv(V, 64))
            ](
                k,
                v,
                beta,
                A,
                gk,
                w,
                u,
                kg,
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
                ROW_TILE=32 if use_short_tile else BT,
                num_warps=4,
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
            num_warps=2 if BT == 128 else 4,
            num_stages=1 if BT == 128 else 3,
        )
    return w, u, None, kg
