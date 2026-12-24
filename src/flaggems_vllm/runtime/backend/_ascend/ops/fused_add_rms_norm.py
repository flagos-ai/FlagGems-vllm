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

"""Ascend 910B optimized in-place fused add + RMSNorm with TLE pipelining.

Da Vinci (910B4: 40 Vector cores, 192 KiB UB, 168 MiB L2) design:
1. Contiguous row-range partitioning across the physical Vector Cores (or 2x
   cores for massive batches), keeping per-core HBM traffic sequential and
   preloading weights once per core directly in FP32.
2. Large UB-resident 2D row tiles (up to 16384 elements for FP16/FP32, 8192 for
   BF16) with an unmasked main loop driven by ``tle.dsa.pipeline(..., num_stages=2)``
   for MTE2/VEC/MTE3 software pipelining, plus a single masked tail tile.
3. Exact 1..3 power-of-two column chunking for ``4096 < N <= 10240`` (e.g.
   5120 = 4096+1024, 7168 = 4096+2048+1024, 8192 = 4096+4096) so wide LLM
   hidden dimensions avoid power-of-two padding waste while staying single-pass
   in UB.
4. Persistent 40-core two-pass tiled kernel with ``BLOCK_N=8192`` and
   ``tle.dsa.pipeline`` for ultra-wide rows (``N > 10240``, e.g. 65536).
5. Defensive runtime TLE detection with automatic ``tl.range`` fallback when
   ``triton.experimental.tle.language.dsa.pipeline`` is unavailable.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

try:
    import triton.experimental.tle.language as tle

    _HAS_TLE_PIPELINE = hasattr(tle, "dsa") and hasattr(tle.dsa, "pipeline")
except (AttributeError, ImportError, RuntimeError):
    tle = None  # type: ignore[assignment]
    _HAS_TLE_PIPELINE = False

logger = logging.getLogger(__name__)

_DEFAULT_AIV_CORES = 40
_N1_BLOCK_SIZE = 1024
_SINGLE_CHUNK_MAX_N = 4096
_MULTI_CHUNK_MAX_N = 10240
_WIDE_BLOCK_N = 8192
_MAX_BLOCK_M = 64
_LARGE_M_FINE_GRID = 65536

_CACHED_CORE_NUM = None


def _get_core_num() -> int:
    global _CACHED_CORE_NUM
    if _CACHED_CORE_NUM is None:
        try:
            import torch_npu  # noqa: F401

            current_device = torch.npu.current_device()
            torch.npu.set_device(current_device)
            limits = torch.npu.get_device_limit(current_device)
            _CACHED_CORE_NUM = int(limits["vector_core_num"])
        except (ImportError, AttributeError, KeyError, TypeError, RuntimeError):
            _CACHED_CORE_NUM = _DEFAULT_AIV_CORES
    return _CACHED_CORE_NUM


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _prev_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n.bit_length() - 1)


def _chunk_params(n: int) -> tuple[int, int, int, bool]:
    """Select 1..3 power-of-two column chunks for single-pass rows (N <= 10240).

    For ``N <= 4096``, a single ``next_pow2(N)`` DMA tile minimizes transfer
    overhead and fits large multi-row tiles in UB. For ``4096 < N <= 10240``,
    splitting into chunks of at most 4096 (each >= 256) avoids both UB
    overflow on multi-row tiles and next-power-of-two padding waste.
    """
    p2 = _next_pow2(n)
    if n <= _SINGLE_CHUNK_MAX_N:
        return p2, 1, 1, p2 == n

    if n == 8192:
        return 4096, 4096, 1, True

    chunks: list[int] = []
    rem = n
    while rem > 0 and len(chunks) < 3:
        c = min(4096, 1 << (rem.bit_length() - 1))
        chunks.append(c)
        rem -= c
    if rem == 0 and chunks[-1] >= 256:
        while len(chunks) < 3:
            chunks.append(1)
        return chunks[0], chunks[1], chunks[2], True

    # Non-decomposable width in (4096, 10240]: fall back to wide 2-pass kernel.
    return 0, 0, 0, False


def _select_block_m(
    m: int,
    n: int,
    c0: int,
    c1: int,
    c2: int,
    dtype: torch.dtype,
    n_rows: int,
) -> tuple[int, bool]:
    """Choose (BLOCK_M, use_multibuffer) within the 192 KiB UB budget."""
    if n_rows <= 1:
        return 1, True

    eff_width = c0 + (c1 if c1 > 1 else 0) + (c2 if c2 > 1 else 0)
    if dtype == torch.bfloat16:
        max_elems = 8192
    else:
        max_elems = 16384

    bm = max_elems // eff_width
    if bm < 1:
        bm = 1
    else:
        bm = _prev_pow2(min(bm, _MAX_BLOCK_M))

    # Avoid wasting work when each core handles fewer rows than bm.
    if bm > n_rows:
        bm = _prev_pow2(n_rows)

    # Multi-chunk wide tiles near the 16K element UB boundary fit cleanly with
    # single buffering while keeping full 2-row vector utilization.
    use_mb = not (c1 > 1 and bm * eff_width >= 14336)
    return bm, use_mb


# =============================================================================
# N == 1 fast path
# =============================================================================


@libentry()
@triton.jit(do_not_specialize=["eps"])
def _fused_add_rms_norm_n1_kernel(
    input_ptr,
    residual_ptr,
    weight_ptr,
    M,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < M

    x = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    residual = tl.load(residual_ptr + offsets, mask=mask, other=0.0)
    added_native = x + residual
    tl.store(residual_ptr + offsets, added_native, mask=mask)

    added = added_native.to(tl.float32)
    weight = tl.load(weight_ptr).to(tl.float32)
    rrms = tl.rsqrt(added * added + eps)
    output = (added * rrms * weight).to(input_ptr.dtype.element_ty)
    tl.store(input_ptr + offsets, output, mask=mask)


# =============================================================================
# Single-chunk inlined 2D TLE kernel (N <= 4096, BLOCK_M > 1)
# =============================================================================


@libentry()
@triton.jit(do_not_specialize=["eps"])
def _fused_add_rms_norm_single_2d_tle_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    M,
    N,
    eps,
    N_ROWS,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EXACT: tl.constexpr,
):
    pid = tl.program_id(0)
    base_row = pid * N_ROWS
    rows = tl.minimum(base_row + N_ROWS, M) - base_row
    if rows <= 0:
        return

    x_base = x_ptr + base_row * N
    r_base = r_ptr + base_row * N

    cols = tl.arange(0, BLOCK_N)
    cm = cols < N
    if EXACT:
        w = tl.load(w_ptr + cols).to(tl.float32)
    else:
        w = tl.load(w_ptr + cols, mask=cm, other=0.0).to(tl.float32)

    inv_n = 1.0 / N
    rm_lane = tl.arange(0, BLOCK_M)
    full_tiles = rows // BLOCK_M

    for ti in tle.dsa.pipeline(0, full_tiles, 1, num_stages=2):
        r_idx = ti * BLOCK_M + rm_lane
        off = r_idx[:, None] * N + cols[None, :]
        if EXACT:
            x = tl.load(x_base + off)
            r = tl.load(r_base + off)
            a_nat = x + r
            tl.store(r_base + off, a_nat)
        else:
            cm2 = cm[None, :]
            x = tl.load(x_base + off, mask=cm2, other=0.0)
            r = tl.load(r_base + off, mask=cm2, other=0.0)
            a_nat = x + r
            tl.store(r_base + off, a_nat, mask=cm2)
        a = a_nat.to(tl.float32)
        ssq = tl.sum(a * a, axis=1)
        rrms = tl.rsqrt(ssq * inv_n + eps)[:, None]
        y = (a * rrms * w[None, :]).to(x_ptr.dtype.element_ty)
        if EXACT:
            tl.store(x_base + off, y)
        else:
            tl.store(x_base + off, y, mask=cm[None, :])

    tail_start = full_tiles * BLOCK_M
    if tail_start < rows:
        r_idx = tail_start + rm_lane
        rm = r_idx < rows
        off = r_idx[:, None] * N + cols[None, :]
        msk = rm[:, None] if EXACT else (rm[:, None] & cm[None, :])
        x = tl.load(x_base + off, mask=msk, other=0.0)
        r = tl.load(r_base + off, mask=msk, other=0.0)
        a_nat = x + r
        tl.store(r_base + off, a_nat, mask=msk)
        a = a_nat.to(tl.float32)
        ssq = tl.sum(a * a, axis=1)
        rrms = tl.rsqrt(ssq * inv_n + eps)[:, None]
        y = (a * rrms * w[None, :]).to(x_ptr.dtype.element_ty)
        tl.store(x_base + off, y, mask=msk)


# =============================================================================
# Single-pass chunked contiguous-range kernel (N <= 10240)
# =============================================================================


@triton.jit
def _row_1d_body(
    x_base,
    r_base,
    w0,
    w1,
    w2,
    row_i,
    N,
    inv_n,
    eps,
    o0,
    o1,
    o2,
    m0,
    C1: tl.constexpr,
    C2: tl.constexpr,
    EXACT0: tl.constexpr,
):
    rb = row_i * N
    if EXACT0:
        x0 = tl.load(x_base + rb + o0)
        r0 = tl.load(r_base + rb + o0)
        a0_nat = x0 + r0
        tl.store(r_base + rb + o0, a0_nat)
    else:
        x0 = tl.load(x_base + rb + o0, mask=m0, other=0.0)
        r0 = tl.load(r_base + rb + o0, mask=m0, other=0.0)
        a0_nat = x0 + r0
        tl.store(r_base + rb + o0, a0_nat, mask=m0)
    a0 = a0_nat.to(tl.float32)
    ssq = tl.sum(a0 * a0, axis=0)

    if C1 > 1:
        x1 = tl.load(x_base + rb + o1)
        r1 = tl.load(r_base + rb + o1)
        a1_nat = x1 + r1
        tl.store(r_base + rb + o1, a1_nat)
        a1 = a1_nat.to(tl.float32)
        ssq += tl.sum(a1 * a1, axis=0)
    if C2 > 1:
        x2 = tl.load(x_base + rb + o2)
        r2 = tl.load(r_base + rb + o2)
        a2_nat = x2 + r2
        tl.store(r_base + rb + o2, a2_nat)
        a2 = a2_nat.to(tl.float32)
        ssq += tl.sum(a2 * a2, axis=0)

    rrms = tl.rsqrt(ssq * inv_n + eps)
    y0 = (a0 * rrms * w0).to(x_base.dtype.element_ty)
    if EXACT0:
        tl.store(x_base + rb + o0, y0)
    else:
        tl.store(x_base + rb + o0, y0, mask=m0)
    if C1 > 1:
        tl.store(x_base + rb + o1, (a1 * rrms * w1).to(x_base.dtype.element_ty))
    if C2 > 1:
        tl.store(x_base + rb + o2, (a2 * rrms * w2).to(x_base.dtype.element_ty))


@triton.jit
def _tile_2d_full_body(
    x_base,
    r_base,
    w0,
    w1,
    w2,
    ti,
    N,
    inv_n,
    eps,
    rm_lane,
    o0,
    o1,
    o2,
    m0,
    BLOCK_M: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    EXACT0: tl.constexpr,
):
    r_idx = ti * BLOCK_M + rm_lane
    off0 = r_idx[:, None] * N + o0[None, :]
    if EXACT0:
        x0 = tl.load(x_base + off0)
        r0 = tl.load(r_base + off0)
        a0_nat = x0 + r0
        tl.store(r_base + off0, a0_nat)
    else:
        cm0 = m0[None, :]
        x0 = tl.load(x_base + off0, mask=cm0, other=0.0)
        r0 = tl.load(r_base + off0, mask=cm0, other=0.0)
        a0_nat = x0 + r0
        tl.store(r_base + off0, a0_nat, mask=cm0)
    a0 = a0_nat.to(tl.float32)
    ssq = tl.sum(a0 * a0, axis=1)

    if C1 > 1:
        off1 = r_idx[:, None] * N + o1[None, :]
        x1 = tl.load(x_base + off1)
        r1 = tl.load(r_base + off1)
        a1_nat = x1 + r1
        tl.store(r_base + off1, a1_nat)
        a1 = a1_nat.to(tl.float32)
        ssq += tl.sum(a1 * a1, axis=1)
    if C2 > 1:
        off2 = r_idx[:, None] * N + o2[None, :]
        x2 = tl.load(x_base + off2)
        r2 = tl.load(r_base + off2)
        a2_nat = x2 + r2
        tl.store(r_base + off2, a2_nat)
        a2 = a2_nat.to(tl.float32)
        ssq += tl.sum(a2 * a2, axis=1)

    rrms = tl.rsqrt(ssq * inv_n + eps)[:, None]
    y0 = (a0 * rrms * w0[None, :]).to(x_base.dtype.element_ty)
    if EXACT0:
        tl.store(x_base + off0, y0)
    else:
        tl.store(x_base + off0, y0, mask=m0[None, :])
    if C1 > 1:
        tl.store(x_base + off1, (a1 * rrms * w1[None, :]).to(x_base.dtype.element_ty))
    if C2 > 1:
        tl.store(x_base + off2, (a2 * rrms * w2[None, :]).to(x_base.dtype.element_ty))


@triton.jit
def _tile_2d_tail_body(
    x_base,
    r_base,
    w0,
    w1,
    w2,
    tail_start,
    rows,
    N,
    inv_n,
    eps,
    rm_lane,
    o0,
    o1,
    o2,
    m0,
    C1: tl.constexpr,
    C2: tl.constexpr,
    EXACT0: tl.constexpr,
):
    r_idx = tail_start + rm_lane
    rm = r_idx < rows
    off0 = r_idx[:, None] * N + o0[None, :]
    msk0 = rm[:, None] if EXACT0 else (rm[:, None] & m0[None, :])
    x0 = tl.load(x_base + off0, mask=msk0, other=0.0)
    r0 = tl.load(r_base + off0, mask=msk0, other=0.0)
    a0_nat = x0 + r0
    tl.store(r_base + off0, a0_nat, mask=msk0)
    a0 = a0_nat.to(tl.float32)
    ssq = tl.sum(a0 * a0, axis=1)

    if C1 > 1:
        off1 = r_idx[:, None] * N + o1[None, :]
        x1 = tl.load(x_base + off1, mask=rm[:, None], other=0.0)
        r1 = tl.load(r_base + off1, mask=rm[:, None], other=0.0)
        a1_nat = x1 + r1
        tl.store(r_base + off1, a1_nat, mask=rm[:, None])
        a1 = a1_nat.to(tl.float32)
        ssq += tl.sum(a1 * a1, axis=1)
    if C2 > 1:
        off2 = r_idx[:, None] * N + o2[None, :]
        x2 = tl.load(x_base + off2, mask=rm[:, None], other=0.0)
        r2 = tl.load(r_base + off2, mask=rm[:, None], other=0.0)
        a2_nat = x2 + r2
        tl.store(r_base + off2, a2_nat, mask=rm[:, None])
        a2 = a2_nat.to(tl.float32)
        ssq += tl.sum(a2 * a2, axis=1)

    rrms = tl.rsqrt(ssq * inv_n + eps)[:, None]
    tl.store(
        x_base + off0,
        (a0 * rrms * w0[None, :]).to(x_base.dtype.element_ty),
        mask=msk0,
    )
    if C1 > 1:
        tl.store(
            x_base + off1,
            (a1 * rrms * w1[None, :]).to(x_base.dtype.element_ty),
            mask=rm[:, None],
        )
    if C2 > 1:
        tl.store(
            x_base + off2,
            (a2 * rrms * w2[None, :]).to(x_base.dtype.element_ty),
            mask=rm[:, None],
        )


@libentry()
@triton.jit(do_not_specialize=["eps"])
def _fused_add_rms_norm_chunked_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    M,
    N,
    eps,
    N_ROWS,
    BLOCK_M: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    EXACT0: tl.constexpr,
    USE_TLE_PIPELINE: tl.constexpr,
):
    pid = tl.program_id(0)
    base_row = pid * N_ROWS
    rows = tl.minimum(base_row + N_ROWS, M) - base_row
    if rows <= 0:
        return

    row_off_base = base_row * N
    x_base = x_ptr + row_off_base
    r_base = r_ptr + row_off_base

    o0 = tl.arange(0, C0)
    o1 = C0 + tl.arange(0, C1)
    o2 = C0 + C1 + tl.arange(0, C2)
    m0 = o0 < N
    inv_n = 1.0 / N

    if EXACT0:
        w0 = tl.load(w_ptr + o0).to(tl.float32)
    else:
        w0 = tl.load(w_ptr + o0, mask=m0, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + o1).to(tl.float32) if C1 > 1 else w0
    w2 = tl.load(w_ptr + o2).to(tl.float32) if C2 > 1 else w0

    if BLOCK_M == 1:
        if USE_TLE_PIPELINE:
            for row_i in tle.dsa.pipeline(0, rows, 1, num_stages=2):
                _row_1d_body(
                    x_base,
                    r_base,
                    w0,
                    w1,
                    w2,
                    row_i,
                    N,
                    inv_n,
                    eps,
                    o0,
                    o1,
                    o2,
                    m0,
                    C1,
                    C2,
                    EXACT0,
                )
        else:
            for row_i in tl.range(0, rows, 1):
                _row_1d_body(
                    x_base,
                    r_base,
                    w0,
                    w1,
                    w2,
                    row_i,
                    N,
                    inv_n,
                    eps,
                    o0,
                    o1,
                    o2,
                    m0,
                    C1,
                    C2,
                    EXACT0,
                )
    else:
        rm_lane = tl.arange(0, BLOCK_M)
        full_tiles = rows // BLOCK_M
        if USE_TLE_PIPELINE:
            for ti in tle.dsa.pipeline(0, full_tiles, 1, num_stages=2):
                _tile_2d_full_body(
                    x_base,
                    r_base,
                    w0,
                    w1,
                    w2,
                    ti,
                    N,
                    inv_n,
                    eps,
                    rm_lane,
                    o0,
                    o1,
                    o2,
                    m0,
                    BLOCK_M,
                    C1,
                    C2,
                    EXACT0,
                )
        else:
            for ti in tl.range(0, full_tiles, 1):
                _tile_2d_full_body(
                    x_base,
                    r_base,
                    w0,
                    w1,
                    w2,
                    ti,
                    N,
                    inv_n,
                    eps,
                    rm_lane,
                    o0,
                    o1,
                    o2,
                    m0,
                    BLOCK_M,
                    C1,
                    C2,
                    EXACT0,
                )

        tail_start = full_tiles * BLOCK_M
        if tail_start < rows:
            _tile_2d_tail_body(
                x_base,
                r_base,
                w0,
                w1,
                w2,
                tail_start,
                rows,
                N,
                inv_n,
                eps,
                rm_lane,
                o0,
                o1,
                o2,
                m0,
                C1,
                C2,
                EXACT0,
            )


# =============================================================================
# Persistent two-pass wide-row kernel (N > 10240 or non-decomposable > 4096)
# =============================================================================


@triton.jit
def _wide_pass1_body(x_ptr, r_ptr, row_base, start, cols, N):
    offs = start + cols
    mask = offs < N
    x = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0)
    r = tl.load(r_ptr + row_base + offs, mask=mask, other=0.0)
    added_native = x + r
    tl.store(r_ptr + row_base + offs, added_native, mask=mask)
    added = added_native.to(tl.float32)
    return tl.sum(added * added, axis=0)


@triton.jit
def _wide_pass2_body(x_ptr, r_ptr, w_ptr, row_base, start, cols, N, rrms):
    offs = start + cols
    mask = offs < N
    added_native = tl.load(r_ptr + row_base + offs, mask=mask, other=0.0)
    weight = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    added = added_native.to(tl.float32)
    output = (added * rrms * weight).to(x_ptr.dtype.element_ty)
    tl.store(x_ptr + row_base + offs, output, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["eps"])
def _fused_add_rms_norm_wide_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    M,
    N,
    eps,
    N_ROWS,
    BLOCK_N: tl.constexpr,
    USE_TLE_PIPELINE: tl.constexpr,
):
    pid = tl.program_id(0)
    base_row = pid * N_ROWS
    rows = tl.minimum(base_row + N_ROWS, M) - base_row
    if rows <= 0:
        return

    cols = tl.arange(0, BLOCK_N)
    inv_n = 1.0 / N

    for row_i in tl.range(0, rows, 1):
        row_base = (base_row + row_i) * N
        sum_sq = tl.zeros([1], dtype=tl.float32)
        if USE_TLE_PIPELINE:
            for start in tle.dsa.pipeline(0, N, BLOCK_N, num_stages=2):
                sum_sq += _wide_pass1_body(x_ptr, r_ptr, row_base, start, cols, N)
            rrms = tl.rsqrt(sum_sq * inv_n + eps)
            for start in tle.dsa.pipeline(0, N, BLOCK_N, num_stages=2):
                _wide_pass2_body(x_ptr, r_ptr, w_ptr, row_base, start, cols, N, rrms)
        else:
            for start in tl.range(0, N, BLOCK_N):
                sum_sq += _wide_pass1_body(x_ptr, r_ptr, row_base, start, cols, N)
            rrms = tl.rsqrt(sum_sq * inv_n + eps)
            for start in tl.range(0, N, BLOCK_N):
                _wide_pass2_body(x_ptr, r_ptr, w_ptr, row_base, start, cols, N, rrms)


# =============================================================================
# Python entry
# =============================================================================


def fused_add_rms_norm(
    x,
    residual,
    normalized_shape,
    weight,
    eps=1e-5,
):
    logger.debug(
        "GEMS_ASCEND FUSED_ADD_RMS_NORM FORWARD, "
        "[input shape]: %s, [residual shape]: %s, [weight shape]: %s",
        x.size(),
        residual.size(),
        weight.size(),
    )

    assert x.shape == residual.shape, (
        "Input and residual shapes must match: " f"{x.shape} vs {residual.shape}"
    )

    dim = x.ndim - len(normalized_shape)
    M = math.prod(x.shape[:dim])
    N = math.prod(normalized_shape)

    if M == 0 or N == 0:
        return x, residual

    if not x.is_contiguous():
        x = x.contiguous()
    if not residual.is_contiguous():
        residual = residual.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()

    # N == 1 elementwise fast path.
    if N == 1:
        grid = ((M + _N1_BLOCK_SIZE - 1) // _N1_BLOCK_SIZE,)
        with torch_device_fn.device(x.device):
            _fused_add_rms_norm_n1_kernel[grid](
                x,
                residual,
                weight,
                M,
                eps,
                BLOCK_SIZE=_N1_BLOCK_SIZE,
            )
        return x, residual

    cores = _get_core_num()
    use_tle = _HAS_TLE_PIPELINE

    if N <= _MULTI_CHUNK_MAX_N:
        c0, c1, c2, exact = _chunk_params(N)
    else:
        c0 = 0

    if c0 > 0:
        if M <= cores:
            n_rows = 1
            grid = M
        else:
            target = (
                2 * cores
                if M >= _LARGE_M_FINE_GRID and x.dtype != torch.bfloat16
                else cores
            )
            n_rows = (M + target - 1) // target
            grid = (M + n_rows - 1) // n_rows

        block_m, use_mb = _select_block_m(M, N, c0, c1, c2, x.dtype, n_rows)
        launch_kwargs = {"multibuffer": use_mb}
        if use_mb:
            launch_kwargs["limit_auto_multi_buffer_only_for_local_buffer"] = False
            launch_kwargs["limit_auto_multi_buffer_of_local_buffer"] = "no-limit"

        with torch_device_fn.device(x.device):
            if use_tle and c1 == 1 and block_m > 1:
                _fused_add_rms_norm_single_2d_tle_kernel[(grid,)](
                    x,
                    residual,
                    weight,
                    M,
                    N,
                    eps,
                    n_rows,
                    BLOCK_M=block_m,
                    BLOCK_N=c0,
                    EXACT=exact,
                    **launch_kwargs,
                )
            else:
                _fused_add_rms_norm_chunked_kernel[(grid,)](
                    x,
                    residual,
                    weight,
                    M,
                    N,
                    eps,
                    n_rows,
                    BLOCK_M=block_m,
                    C0=c0,
                    C1=c1,
                    C2=c2,
                    EXACT0=exact,
                    USE_TLE_PIPELINE=use_tle,
                    **launch_kwargs,
                )
        return x, residual

    # Persistent two-pass wide-row kernel.
    if M <= cores:
        n_rows = 1
        grid = M
    else:
        n_rows = (M + cores - 1) // cores
        grid = (M + n_rows - 1) // n_rows

    with torch_device_fn.device(x.device):
        _fused_add_rms_norm_wide_kernel[(grid,)](
            x,
            residual,
            weight,
            M,
            N,
            eps,
            n_rows,
            BLOCK_N=_WIDE_BLOCK_N,
            USE_TLE_PIPELINE=use_tle,
            multibuffer=True,
            limit_auto_multi_buffer_only_for_local_buffer=False,
            limit_auto_multi_buffer_of_local_buffer="no-limit",
        )
    return x, residual
