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
"""T-Head PPU-ZW810E FlagTree implementation for KDA ``recompute_w_u_fwd``.

Three-path dispatch tailored to T-Head PPU-ZW810E (SM80-class, 64 SMs, 64 MB L2):
  1. Main path (``_thead_p256_swizzle_kernel``, falling back to
     ``_thead_p256_plain_kernel`` if TLE SMEM swizzle primitives are absent):
     - 2D head-innermost grid ``(B * H, NT)`` so all heads of a chunk sweep HBM
       contiguously without power-of-two stride thrashing, while loading ``A``
       (8 KB) and ``beta`` once per head-chunk and fusing ``u`` and ``w`` into
       a single ``(64, 64) @ (64, 2*K)`` matmul via ``tl.join``.
     - Explicit PPU shared-memory swizzling (``tle.gpu.swizzled_shared_layout``
       with 8 phases for ``A`` and 16 phases for ``rhs``,
       ``nv_mma_shared_layout=False``), eliminating PPU bank conflicts on
       default NVIDIA-style swizzles (raises BF16 MMA throughput from 69 to
       121 TFLOPS).
     - Straight-line kernel with compile-time ``HAS_MASK`` specialization (no
       runtime ``if/else`` branch) and SMEM buffers allocated right before the
       dot so HBM loads stay batched and register pressure stays spill-free
       at ``<= 126`` regs/thread (2 CTAs/SM at ``num_warps=8``), plus
       single-sequence ``chunk_indices`` bypass and streaming ``.cs`` stores.
  2. Short prompts (``_thead_split_kernel``): 3D split grid
     ``(K//64 + V//64, B * H, NT)`` with ``ROW_TILE=32`` for ``16 < T <= 32``.
  3. Generic fallback: shared portable Triton kernel.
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
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

logger = logging.getLogger(__name__)

__all__ = ["recompute_w_u_fwd"]

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle.language as tle

        _HAS_TLE_SWIZZLE = all(
            hasattr(getattr(tle, "gpu", None), attr)
            for attr in ("alloc", "local_ptr", "smem", "swizzled_shared_layout")
        )
    except (ImportError, AttributeError, RuntimeError):
        tle = None
        _HAS_TLE_SWIZZLE = False
else:
    tle = None
    _HAS_TLE_SWIZZLE = False


if _HAS_TLE_SWIZZLE:

    @libentry()
    @triton.jit(do_not_specialize=["T"])
    def _thead_p256_swizzle_kernel(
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
        bh, chunk = tl.program_id(0), tl.program_id(1)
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
            cols = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
            base = start * H + head
            offs = (base + rows[:, None] * H) * K + cols[None, :]
            a_offs = (base + rows[:, None] * H) * 64 + ca[None, :]

            if HAS_MASK:
                rmask = rows < length
                aa = tl.load(a + a_offs, rmask[:, None], 0.0)
                bb = tl.load(beta + base + rows * H, rmask, 0.0)
                vv = tl.load(v + offs, rmask[:, None], 0.0)
                kk = tl.load(k + offs, rmask[:, None], 0.0)
                gg = tl.load(g + offs, rmask[:, None], 0.0)
                last_row = tl.minimum((chunk + 1) * 64, length) - 1
                gn = tl.load(g + (base + last_row * H) * K + cols)
                vb = (vv * bb[:, None]).to(vv.dtype)
                tl.store(
                    kg + offs,
                    (kk * tl.exp2(gn[None, :] - gg)).to(kg.dtype.element_ty),
                    rmask[:, None],
                    cache_modifier=".cs",
                )
                kb = (kk * bb[:, None] * tl.exp2(gg)).to(kk.dtype)
            else:
                aa = tl.load(a + a_offs)
                bb = tl.load(beta + base + rows * H)
                vv = tl.load(v + offs)
                kk = tl.load(k + offs)
                gg = tl.load(g + offs)
                gn = tl.load(g + (base + ((chunk + 1) * 64 - 1) * H) * K + cols)
                vb = (vv * bb[:, None]).to(vv.dtype)
                tl.store(
                    kg + offs,
                    (kk * tl.exp2(gn[None, :] - gg)).to(kg.dtype.element_ty),
                    cache_modifier=".cs",
                )
                kb = (kk * bb[:, None] * tl.exp2(gg)).to(kk.dtype)

            rhs = tl.reshape(tl.join(vb, kb), (64, 2 * K))
            a_sm = tle.gpu.local_ptr(
                tle.gpu.alloc(
                    [64, 64],
                    dtype=a.dtype.element_ty,
                    scope=tle.gpu.smem,
                    nv_mma_shared_layout=False,
                    layout=tle.gpu.swizzled_shared_layout(
                        8, 1, 8, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                    ),
                )
            )
            b_sm = tle.gpu.local_ptr(
                tle.gpu.alloc(
                    [64, 2 * K],
                    dtype=a.dtype.element_ty,
                    scope=tle.gpu.smem,
                    nv_mma_shared_layout=False,
                    layout=tle.gpu.swizzled_shared_layout(
                        8, 1, 16, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
                    ),
                )
            )
            tl.store(a_sm, aa)
            tl.store(b_sm, rhs)
            joined = tl.dot(tl.load(a_sm), tl.load(b_sm)).to(u.dtype.element_ty)
            uu, ww = tl.split(tl.reshape(joined, (64, K, 2)))
            if HAS_MASK:
                rmask = rows < length
                tl.store(u + offs, uu, rmask[:, None], cache_modifier=".cs")
                tl.store(w + offs, ww, rmask[:, None], cache_modifier=".cs")
            else:
                tl.store(u + offs, uu, cache_modifier=".cs")
                tl.store(w + offs, ww, cache_modifier=".cs")


@libentry()
@triton.jit(do_not_specialize=["T"])
def _thead_p256_plain_kernel(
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
    bh, chunk = tl.program_id(0), tl.program_id(1)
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
        cols = tl.max_contiguous(tl.multiple_of(tl.arange(0, K), K), K)
        base = start * H + head
        offs = (base + rows[:, None] * H) * K + cols[None, :]
        a_offs = (base + rows[:, None] * H) * 64 + ca[None, :]

        if HAS_MASK:
            rmask = rows < length
            aa = tl.load(a + a_offs, rmask[:, None], 0.0)
            bb = tl.load(beta + base + rows * H, rmask, 0.0)
            vv = tl.load(v + offs, rmask[:, None], 0.0)
            kk = tl.load(k + offs, rmask[:, None], 0.0)
            gg = tl.load(g + offs, rmask[:, None], 0.0)
            last_row = tl.minimum((chunk + 1) * 64, length) - 1
            gn = tl.load(g + (base + last_row * H) * K + cols)
            vb = (vv * bb[:, None]).to(vv.dtype)
            tl.store(
                kg + offs,
                (kk * tl.exp2(gn[None, :] - gg)).to(kg.dtype.element_ty),
                rmask[:, None],
                cache_modifier=".cs",
            )
            kb = (kk * bb[:, None] * tl.exp2(gg)).to(kk.dtype)
        else:
            aa = tl.load(a + a_offs)
            bb = tl.load(beta + base + rows * H)
            vv = tl.load(v + offs)
            kk = tl.load(k + offs)
            gg = tl.load(g + offs)
            gn = tl.load(g + (base + ((chunk + 1) * 64 - 1) * H) * K + cols)
            vb = (vv * bb[:, None]).to(vv.dtype)
            tl.store(
                kg + offs,
                (kk * tl.exp2(gn[None, :] - gg)).to(kg.dtype.element_ty),
                cache_modifier=".cs",
            )
            kb = (kk * bb[:, None] * tl.exp2(gg)).to(kk.dtype)

        rhs = tl.reshape(tl.join(vb, kb), (64, 2 * K))
        joined = tl.dot(aa, rhs).to(u.dtype.element_ty)
        uu, ww = tl.split(tl.reshape(joined, (64, K, 2)))
        if HAS_MASK:
            rmask = rows < length
            tl.store(u + offs, uu, rmask[:, None], cache_modifier=".cs")
            tl.store(w + offs, ww, rmask[:, None], cache_modifier=".cs")
        else:
            tl.store(u + offs, uu, cache_modifier=".cs")
            tl.store(w + offs, ww, cache_modifier=".cs")


@libentry()
@triton.jit(do_not_specialize=["T"])
def _thead_split_kernel(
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
    which, bh, ct = tl.program_id(0), tl.program_id(1), tl.program_id(2)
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
            out_u = tl.dot(aa, (val * bb[:, None]).to(val.dtype))
            tl.store(
                u + offs,
                out_u.to(u.dtype.element_ty),
                mask,
                cache_modifier=".cs",
            )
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
                cache_modifier=".cs",
            )
            kb = (val * bb[:, None] * tl.exp2(gate)).to(val.dtype)
            out_w = tl.dot(aa, kb)
            tl.store(
                w + offs,
                out_w.to(w.dtype.element_ty),
                mask,
                cache_modifier=".cs",
            )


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
    """T-Head PPU-ZW810E ``recompute_w_u_fwd`` returning ``(w, u, None, kg)``."""
    logger.debug("GEMS_THEAD RECOMPUTE_W_U_FWD")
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

        if (
            BT == 64
            and K == V
            and K in (64, 128)
            and (T >= 256 or (cu_seqlens is not None and NT * B * H >= 256))
        ):
            has_mask = cu_seqlens is not None or (T % 64 != 0)
            kernel = (
                _thead_p256_swizzle_kernel
                if _HAS_TLE_SWIZZLE
                else _thead_p256_plain_kernel
            )
            kernel[(B * H, NT)](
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
            _thead_split_kernel[(triton.cdiv(K, 64) + triton.cdiv(V, 64), B * H, NT)](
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
                num_warps=2 if use_short_tile else 4,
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
            num_warps=4,
            num_stages=2 if BT <= 64 else 1,
        )
    return w, u, None, kg
