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

"""MetaX specialization for first-layer mHC Pre-Broadcast (`mhc_pre_broadcast`).

- Pure-Triton narrow ``N=24`` (padded to ``32``) BF16 projection dispatch:
  - Pre-packs ``fn_broadcast: (24, H)`` FP32 into transposed ``(H, 32)`` BF16
    so the ``tl.dot`` K-loop performs zero in-loop transposes.
  - Static C550 tile, Split-K & pipeline schedule (``SPLIT_K`` partials reduced
    in-register inside the epilogue / Sinkhorn with no extra reduce launch):
    - ``T <= 64``: ``BLOCK_M=16, BLOCK_K=128, SPLIT_K=4, num_stages=2``.
    - ``64 < T <= 1024``: ``BLOCK_M=32, BLOCK_K=128, SPLIT_K=4, num_stages=2``.
    - ``1024 < T <= 2048``: ``BLOCK_M=32, BLOCK_K=64`` with ``SPLIT_K=2/1/4``
      and ``num_stages=2/3/3`` for ``H <= 1280 / <= 2560 / > 2560``.
    - ``T > 2048``: ``BLOCK_K=64, SPLIT_K=1, num_stages=3`` with
      ``BLOCK_M=64`` (``H <= 1280``) or ``BLOCK_M=32`` (``H > 1280``).
- Epilogue dispatch:
  - Small/medium exact-chunk shapes (``T * H <= 2,621,440`` and ``H <= 2560``):
    fused 3-kernel vector-store Sinkhorn epilogue.
  - Large or general shapes: 4-kernel ``pre_only`` (exact 2-chunk or general
    arbitrary-``H`` fallback) + coalesced row-major Sinkhorn
    (``BLOCK_T=32, num_warps=1``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

_HC_MULT = 4
_HC_MULT3 = 24
_PACK_BLOCK_K = 64
_GEMM_WARPS = 4
_MAX_3K_ELEMS = 2_621_440
_MAX_3K_HIDDEN = 2560
_SINKHORN_ROW_BLOCK_T = 32

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Weight Helper & Static Dispatch Policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _NarrowGemmPlan:
    block_m: int
    block_k: int
    split_k: int
    num_stages: int = 2


def derive_fn_broadcast(fn: torch.Tensor, hc_mult: int = _HC_MULT) -> torch.Tensor:
    """Fold ``fn`` of shape ``(hc_mult3, hc_mult * H)`` into ``(hc_mult3, H)``.

    Sums across the ``hc_mult`` input-stream blocks. Call once after checkpoint
    load or weight update rather than per forward pass.
    """
    hc_mult3, hc_hidden_size = fn.shape
    hidden_size = hc_hidden_size // hc_mult
    return fn.view(hc_mult3, hc_mult, hidden_size).sum(dim=1).contiguous()


def _exact_two_chunks(hidden_size: int) -> tuple[int, int] | None:
    if hidden_size == 1280:
        return (1024, 256)
    if hidden_size == 2560:
        return (2048, 512)
    if hidden_size == 4096:
        return (4096, 0)
    if (
        hidden_size >= 64
        and (hidden_size & (hidden_size - 1)) == 0
        and hidden_size <= 4096
    ):
        return (hidden_size, 0)
    return None


def _select_warps(hidden_size: int) -> int:
    if hidden_size <= 1280:
        return 1
    if hidden_size <= 2560:
        return 2
    return 4


def _use_3k_route(num_tokens: int, hidden_size: int) -> bool:
    if _exact_two_chunks(hidden_size) is None:
        return False
    return (num_tokens * hidden_size <= _MAX_3K_ELEMS) and (
        hidden_size <= _MAX_3K_HIDDEN
    )


def _select_gemm_plan(num_tokens: int, hidden_size: int) -> _NarrowGemmPlan:
    """Select static pure-Triton narrow-GEMM tile, Split-K & pipeline plan."""
    if num_tokens <= 64:
        return _NarrowGemmPlan(block_m=16, block_k=128, split_k=4, num_stages=2)
    if num_tokens <= 1024:
        return _NarrowGemmPlan(block_m=32, block_k=128, split_k=4, num_stages=2)
    if num_tokens <= 2048:
        if hidden_size <= 1280:
            return _NarrowGemmPlan(block_m=32, block_k=64, split_k=2, num_stages=2)
        if hidden_size <= 2560:
            return _NarrowGemmPlan(block_m=32, block_k=64, split_k=1, num_stages=3)
        return _NarrowGemmPlan(block_m=32, block_k=64, split_k=4, num_stages=3)
    if hidden_size <= 1280:
        return _NarrowGemmPlan(block_m=64, block_k=64, split_k=1, num_stages=3)
    return _NarrowGemmPlan(block_m=32, block_k=64, split_k=1, num_stages=3)


# ---------------------------------------------------------------------------
# 2. Inline Triton Device Helpers (MACA Triton 3.6 safe: no inline ternaries)
# ---------------------------------------------------------------------------


@triton.jit
def _load_proj_slice_1d(
    proj_ptr,
    proj_stride_s,
    go_base,
    cols,
    SPLIT_K: tl.constexpr,
):
    if SPLIT_K == 1:
        return tl.load(proj_ptr + go_base + cols).to(tl.float32)
    acc = tl.load(proj_ptr + go_base + cols).to(tl.float32)
    for s in tl.static_range(1, SPLIT_K):
        acc += tl.load(proj_ptr + s * proj_stride_s + go_base + cols).to(tl.float32)
    return acc.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _load_proj_slice_2d(
    proj_ptr,
    proj_stride_s,
    t_offs,
    cols,
    t_mask,
    SPLIT_K: tl.constexpr,
):
    base = t_offs[:, None] * 24 + cols[None, :]
    if SPLIT_K == 1:
        return tl.load(proj_ptr + base, mask=t_mask[:, None], other=0.0).to(tl.float32)
    acc = tl.load(proj_ptr + base, mask=t_mask[:, None], other=0.0).to(tl.float32)
    for s in tl.static_range(1, SPLIT_K):
        acc += tl.load(
            proj_ptr + s * proj_stride_s + base, mask=t_mask[:, None], other=0.0
        ).to(tl.float32)
    return acc.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _pre_sum_scalar_4(
    proj_ptr,
    proj_stride_s,
    hc_base_ptr,
    t,
    rms_inv,
    scale_0,
    hc_pre_eps: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    go_base = t * 24
    if SPLIT_K == 1:
        g0 = tl.load(proj_ptr + go_base + 0).to(tl.float32)
        g1 = tl.load(proj_ptr + go_base + 1).to(tl.float32)
        g2 = tl.load(proj_ptr + go_base + 2).to(tl.float32)
        g3 = tl.load(proj_ptr + go_base + 3).to(tl.float32)
    else:
        a0 = tl.load(proj_ptr + go_base + 0).to(tl.float32)
        a1 = tl.load(proj_ptr + go_base + 1).to(tl.float32)
        a2 = tl.load(proj_ptr + go_base + 2).to(tl.float32)
        a3 = tl.load(proj_ptr + go_base + 3).to(tl.float32)
        for s in tl.static_range(1, SPLIT_K):
            s_base = s * proj_stride_s + go_base
            a0 += tl.load(proj_ptr + s_base + 0).to(tl.float32)
            a1 += tl.load(proj_ptr + s_base + 1).to(tl.float32)
            a2 += tl.load(proj_ptr + s_base + 2).to(tl.float32)
            a3 += tl.load(proj_ptr + s_base + 3).to(tl.float32)
        g0 = a0.to(tl.bfloat16).to(tl.float32)
        g1 = a1.to(tl.bfloat16).to(tl.float32)
        g2 = a2.to(tl.bfloat16).to(tl.float32)
        g3 = a3.to(tl.bfloat16).to(tl.float32)
    b0 = tl.load(hc_base_ptr + 0)
    b1 = tl.load(hc_base_ptr + 1)
    b2 = tl.load(hc_base_ptr + 2)
    b3 = tl.load(hc_base_ptr + 3)
    p0 = tl.sigmoid((g0 * rms_inv) * scale_0 + b0) + hc_pre_eps
    p1 = tl.sigmoid((g1 * rms_inv) * scale_0 + b1) + hc_pre_eps
    p2 = tl.sigmoid((g2 * rms_inv) * scale_0 + b2) + hc_pre_eps
    p3 = tl.sigmoid((g3 * rms_inv) * scale_0 + b3) + hc_pre_eps
    return p0 + p1 + p2 + p3


@triton.jit
def _store_residual_broadcast(residual_out_ptr, ro_base, hidden_size, offs, val):
    for k in tl.static_range(4):
        tl.store(
            residual_out_ptr + ro_base + k * hidden_size + offs,
            val,
            eviction_policy="evict_first",
        )


@triton.jit
def _store_residual_broadcast_masked(
    residual_out_ptr, ro_base, hidden_size, offs, val, mask
):
    for k in tl.static_range(4):
        tl.store(
            residual_out_ptr + ro_base + k * hidden_size + offs,
            val,
            mask=mask,
            eviction_policy="evict_first",
        )


@triton.jit
def _load_norm_weight(
    norm_weight_ptr,
    offs,
    nw_stride_h,
    NW_CONTIG: tl.constexpr,
    NW_CAST_BF16: tl.constexpr,
):
    if NW_CONTIG:
        w_raw = tl.load(norm_weight_ptr + offs, eviction_policy="evict_last")
    else:
        w_raw = tl.load(
            norm_weight_ptr + offs * nw_stride_h, eviction_policy="evict_last"
        )
    if NW_CAST_BF16:
        return w_raw.to(tl.bfloat16).to(tl.float32)
    return w_raw.to(tl.float32)


@triton.jit
def _load_norm_weight_masked(
    norm_weight_ptr,
    offs,
    mask,
    nw_stride_h,
    NW_CONTIG: tl.constexpr,
    NW_CAST_BF16: tl.constexpr,
):
    if NW_CONTIG:
        w_raw = tl.load(
            norm_weight_ptr + offs,
            mask=mask,
            other=0.0,
            eviction_policy="evict_last",
        )
    else:
        w_raw = tl.load(
            norm_weight_ptr + offs * nw_stride_h,
            mask=mask,
            other=0.0,
            eviction_policy="evict_last",
        )
    if NW_CAST_BF16:
        return w_raw.to(tl.bfloat16).to(tl.float32)
    return w_raw.to(tl.float32)


@triton.jit
def _exact_two_chunk_pre_norm(
    proj_ptr,
    proj_stride_s,
    hc_scale_ptr,
    hc_base_ptr,
    residual_ptr,
    norm_weight_ptr,
    rms_inv_ptr,
    layer_input_ptr,
    residual_out_ptr,
    t,
    hidden_size,
    nw_stride_h,
    rms_eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    norm_eps: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    NW_CAST_BF16: tl.constexpr,
    NW_CONTIG: tl.constexpr,
    SPLIT_K: tl.constexpr,
    STORE_RMS_INV: tl.constexpr,
):
    """Shared exact 2-chunk residual broadcast + pre-mix + BF16-rounded RMSNorm."""
    res_base = t * hidden_size
    ro_base = t * 4 * hidden_size

    offs0 = tl.arange(0, C0)
    r0 = tl.load(residual_ptr + res_base + offs0)
    _store_residual_broadcast(residual_out_ptr, ro_base, hidden_size, offs0, r0)
    r0_f32 = r0.to(tl.float32)
    sq_single = tl.sum(r0_f32 * r0_f32)
    if C1 > 0:
        offs1 = tl.arange(0, C1)
        r1 = tl.load(residual_ptr + res_base + C0 + offs1)
        _store_residual_broadcast(
            residual_out_ptr, ro_base, hidden_size, C0 + offs1, r1
        )
        r1_f32 = r1.to(tl.float32)
        sq_single += tl.sum(r1_f32 * r1_f32)

    rms_inv = tl.rsqrt(sq_single / hidden_size + rms_eps)
    if STORE_RMS_INV:
        tl.store(rms_inv_ptr + t, rms_inv)
    scale_0 = tl.load(hc_scale_ptr + 0)
    pre_sum = _pre_sum_scalar_4(
        proj_ptr,
        proj_stride_s,
        hc_base_ptr,
        t,
        rms_inv,
        scale_0,
        hc_pre_eps,
        SPLIT_K,
    )

    raw0_bf16 = (pre_sum * r0_f32).to(tl.bfloat16)
    raw0_f32 = raw0_bf16.to(tl.float32)
    sumsq = tl.sum(raw0_f32 * raw0_f32)
    if C1 > 0:
        raw1_bf16 = (pre_sum * r1_f32).to(tl.bfloat16)
        raw1_f32 = raw1_bf16.to(tl.float32)
        sumsq += tl.sum(raw1_f32 * raw1_f32)
    norm_inv = tl.rsqrt(sumsq / hidden_size + norm_eps)

    w0 = _load_norm_weight(norm_weight_ptr, offs0, nw_stride_h, NW_CONTIG, NW_CAST_BF16)
    tl.store(
        layer_input_ptr + res_base + offs0,
        (raw0_bf16.to(tl.float32) * norm_inv * w0).to(tl.bfloat16),
        eviction_policy="evict_first",
    )
    if C1 > 0:
        w1 = _load_norm_weight(
            norm_weight_ptr, C0 + offs1, nw_stride_h, NW_CONTIG, NW_CAST_BF16
        )
        tl.store(
            layer_input_ptr + res_base + C0 + offs1,
            (raw1_bf16.to(tl.float32) * norm_inv * w1).to(tl.bfloat16),
            eviction_policy="evict_first",
        )
    return rms_inv


@triton.jit
def _sinkhorn_4x4_2d(
    logits_16,
    hc_sinkhorn_eps: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
):
    cm = tl.reshape(logits_16, (4, 4))
    rm = tl.max(cm, axis=1)[:, None]
    cm = tl.exp(cm - rm)
    rs = tl.sum(cm, axis=1)[:, None]
    cm = cm * (1.0 / rs) + hc_sinkhorn_eps
    cs = tl.sum(cm, axis=0)[None, :]
    cm = cm * (1.0 / (cs + hc_sinkhorn_eps))
    for _ in tl.static_range(sinkhorn_repeat - 1):
        rs = tl.sum(cm, axis=1)[:, None]
        cm = cm * (1.0 / (rs + hc_sinkhorn_eps))
        cs = tl.sum(cm, axis=0)[None, :]
        cm = cm * (1.0 / (cs + hc_sinkhorn_eps))
    return tl.reshape(cm, (16,))


# ---------------------------------------------------------------------------
# 3. Triton Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _pack_fn_bf16_t_kernel(
    fn_ptr,
    w_pad_ptr,
    hidden_size,
    fn_stride_c,
    fn_stride_h,
    BLOCK_K: tl.constexpr,
    FN_CONTIG: tl.constexpr,
):
    pid_k = tl.program_id(0)
    k_off = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
    k_mask = k_off < hidden_size
    c_off = tl.arange(0, 32).to(tl.int64)
    c_mask = c_off < 24
    if FN_CONTIG:
        src = fn_ptr + c_off[:, None] * fn_stride_c + k_off[None, :]
    else:
        src = fn_ptr + c_off[:, None] * fn_stride_c + k_off[None, :] * fn_stride_h
    w_bf16 = tl.load(src, mask=c_mask[:, None] & k_mask[None, :], other=0.0).to(
        tl.bfloat16
    )
    tl.store(
        w_pad_ptr + k_off[:, None] * 32 + c_off[None, :],
        tl.trans(w_bf16),
        mask=k_mask[:, None],
    )


@triton.jit
def _narrow_gemm_packed_kernel(
    residual_ptr,
    w_pad_ptr,
    out_ptr,
    num_tokens,
    hidden_size,
    out_stride_s,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    m_off = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    m_mask = m_off < num_tokens
    c_off = tl.arange(0, 32).to(tl.int64)
    c_mask = c_off < 24
    k_base = tl.arange(0, BLOCK_K).to(tl.int64)

    acc = tl.zeros((BLOCK_M, 32), dtype=tl.float32)

    if SPLIT_K == 1:
        k_begin = 0
        k_end = hidden_size
    else:
        cps = tl.cdiv(tl.cdiv(hidden_size, BLOCK_K), SPLIT_K)
        k_begin = pid_s * cps * BLOCK_K
        k_end = tl.minimum(hidden_size, (pid_s + 1) * cps * BLOCK_K)

    if EVEN_M and EVEN_K:
        a_ptrs = (
            residual_ptr + m_off[:, None] * hidden_size + (k_begin + k_base)[None, :]
        )
        b_ptrs = w_pad_ptr + (k_begin + k_base)[:, None] * 32 + c_off[None, :]
        for _k in range(k_begin, k_end, BLOCK_K):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs, eviction_policy="evict_last")
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K * 32
    else:
        for k_start in range(k_begin, k_end, BLOCK_K):
            k_off = k_start + k_base
            k_mask = k_off < k_end
            mk_mask = m_mask[:, None] & k_mask[None, :]
            a = tl.load(
                residual_ptr + m_off[:, None] * hidden_size + k_off[None, :],
                mask=mk_mask,
                other=0.0,
            )
            b = tl.load(
                w_pad_ptr + k_off[:, None] * 32 + c_off[None, :],
                mask=k_mask[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)

    out_base = pid_s.to(tl.int64) * out_stride_s + m_off[:, None] * 24 + c_off[None, :]
    out_mask = m_mask[:, None] & c_mask[None, :]
    if SPLIT_K == 1:
        tl.store(out_ptr + out_base, acc.to(tl.bfloat16), mask=out_mask)
    else:
        tl.store(out_ptr + out_base, acc, mask=out_mask)


@triton.jit
def _mhc_sinkhorn_rowmajor_coalesced_kernel(
    proj_ptr,
    proj_stride_s,
    rms_inv_ptr,
    hc_scale_ptr,
    hc_base_ptr,
    post_mix_ptr,
    comb_mix_ptr,
    num_tokens,
    hc_sinkhorn_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
    BLOCK_T: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid = tl.program_id(0)
    t = (pid * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    t_mask = t < num_tokens

    rms_inv = tl.load(rms_inv_ptr + t, mask=t_mask, other=0.0)
    scale_1 = tl.load(hc_scale_ptr + 1)
    scale_2 = tl.load(hc_scale_ptr + 2)

    c4 = tl.arange(0, 4).to(tl.int64)
    base_post = tl.load(hc_base_ptr + 4 + c4)
    g_post = _load_proj_slice_2d(proj_ptr, proj_stride_s, t, 4 + c4, t_mask, SPLIT_K)
    post_vals = (
        tl.sigmoid((g_post * rms_inv[:, None]) * scale_1 + base_post[None, :])
        * hc_post_mult_value
    )
    tl.store(
        post_mix_ptr + t[:, None] * 4 + c4[None, :],
        post_vals,
        mask=t_mask[:, None],
    )

    c16 = tl.arange(0, 16).to(tl.int64)
    base_cm = tl.load(hc_base_ptr + 8 + c16)
    g_cm = _load_proj_slice_2d(proj_ptr, proj_stride_s, t, 8 + c16, t_mask, SPLIT_K)
    logits = (g_cm * rms_inv[:, None]) * scale_2 + base_cm[None, :]
    cm = tl.reshape(logits, (BLOCK_T, 4, 4))
    rm = tl.max(cm, axis=2)[:, :, None]
    cm = tl.exp(cm - rm)
    rs = tl.sum(cm, axis=2)[:, :, None]
    cm = cm * (1.0 / rs) + hc_sinkhorn_eps
    cs = tl.sum(cm, axis=1)[:, None, :]
    cm = cm * (1.0 / (cs + hc_sinkhorn_eps))
    for _ in tl.static_range(sinkhorn_repeat - 1):
        rs = tl.sum(cm, axis=2)[:, :, None]
        cm = cm * (1.0 / (rs + hc_sinkhorn_eps))
        cs = tl.sum(cm, axis=1)[:, None, :]
        cm = cm * (1.0 / (cs + hc_sinkhorn_eps))
    tl.store(
        comb_mix_ptr + t[:, None] * 16 + c16[None, :],
        tl.reshape(cm, (BLOCK_T, 16)),
        mask=t_mask[:, None],
    )


@triton.jit
def _mhc_pre_only_exact_kernel(
    proj_ptr,
    proj_stride_s,
    hc_scale_ptr,
    hc_base_ptr,
    residual_ptr,
    norm_weight_ptr,
    rms_inv_ptr,
    layer_input_ptr,
    residual_out_ptr,
    num_tokens,
    hidden_size,
    nw_stride_h,
    rms_eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    norm_eps: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    NW_CAST_BF16: tl.constexpr,
    NW_CONTIG: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= num_tokens:
        return
    _exact_two_chunk_pre_norm(
        proj_ptr,
        proj_stride_s,
        hc_scale_ptr,
        hc_base_ptr,
        residual_ptr,
        norm_weight_ptr,
        rms_inv_ptr,
        layer_input_ptr,
        residual_out_ptr,
        t,
        hidden_size,
        nw_stride_h,
        rms_eps,
        hc_pre_eps,
        norm_eps,
        C0,
        C1,
        NW_CAST_BF16,
        NW_CONTIG,
        SPLIT_K,
        True,
    )


@triton.jit
def _mhc_pre_only_general_kernel(
    proj_ptr,
    proj_stride_s,
    hc_scale_ptr,
    hc_base_ptr,
    residual_ptr,
    norm_weight_ptr,
    rms_inv_ptr,
    layer_input_ptr,
    residual_out_ptr,
    num_tokens,
    hidden_size,
    nw_stride_h,
    rms_eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    norm_eps: tl.constexpr,
    BLOCK_H: tl.constexpr,
    REUSE_ROW: tl.constexpr,
    NW_CAST_BF16: tl.constexpr,
    NW_CONTIG: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= num_tokens:
        return
    res_base = t * hidden_size
    ro_base = t * 4 * hidden_size
    scale_0 = tl.load(hc_scale_ptr + 0)

    if REUSE_ROW:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < hidden_size
        r_bf16 = tl.load(residual_ptr + res_base + offs, mask=mask, other=0.0)
        _store_residual_broadcast_masked(
            residual_out_ptr, ro_base, hidden_size, offs, r_bf16, mask
        )
        r_f32 = r_bf16.to(tl.float32)
        rms_inv = tl.rsqrt(tl.sum(r_f32 * r_f32) / hidden_size + rms_eps)
        tl.store(rms_inv_ptr + t, rms_inv)
        pre_sum = _pre_sum_scalar_4(
            proj_ptr,
            proj_stride_s,
            hc_base_ptr,
            t,
            rms_inv,
            scale_0,
            hc_pre_eps,
            SPLIT_K,
        )
        raw_bf16 = (pre_sum * r_f32).to(tl.bfloat16)
        raw_f32 = raw_bf16.to(tl.float32)
        sumsq = tl.sum(tl.where(mask, raw_f32 * raw_f32, 0.0))
        norm_inv = tl.rsqrt(sumsq / hidden_size + norm_eps)
        w = _load_norm_weight_masked(
            norm_weight_ptr, offs, mask, nw_stride_h, NW_CONTIG, NW_CAST_BF16
        )
        tl.store(
            layer_input_ptr + res_base + offs,
            (raw_bf16.to(tl.float32) * norm_inv * w).to(tl.bfloat16),
            mask=mask,
            eviction_policy="evict_first",
        )
    else:
        sq_single = 0.0
        for h_start in range(0, hidden_size, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H)
            mask = offs < hidden_size
            r_bf16 = tl.load(residual_ptr + res_base + offs, mask=mask, other=0.0)
            _store_residual_broadcast_masked(
                residual_out_ptr, ro_base, hidden_size, offs, r_bf16, mask
            )
            r_f32 = r_bf16.to(tl.float32)
            sq_single += tl.sum(r_f32 * r_f32)
        rms_inv = tl.rsqrt(sq_single / hidden_size + rms_eps)
        tl.store(rms_inv_ptr + t, rms_inv)
        pre_sum = _pre_sum_scalar_4(
            proj_ptr,
            proj_stride_s,
            hc_base_ptr,
            t,
            rms_inv,
            scale_0,
            hc_pre_eps,
            SPLIT_K,
        )
        sumsq = 0.0
        for h_start in range(0, hidden_size, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H)
            mask = offs < hidden_size
            r_f32 = tl.load(residual_ptr + res_base + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            raw = (pre_sum * r_f32).to(tl.bfloat16).to(tl.float32)
            sumsq += tl.sum(tl.where(mask, raw * raw, 0.0))
        norm_inv = tl.rsqrt(sumsq / hidden_size + norm_eps)
        for h_start in range(0, hidden_size, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H)
            mask = offs < hidden_size
            r_f32 = tl.load(residual_ptr + res_base + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            raw = (pre_sum * r_f32).to(tl.bfloat16).to(tl.float32)
            w = _load_norm_weight_masked(
                norm_weight_ptr, offs, mask, nw_stride_h, NW_CONTIG, NW_CAST_BF16
            )
            tl.store(
                layer_input_ptr + res_base + offs,
                (raw * norm_inv * w).to(tl.bfloat16),
                mask=mask,
                eviction_policy="evict_first",
            )


@triton.jit
def _mhc_3k_vec_sh_exact_kernel(
    proj_ptr,
    proj_stride_s,
    hc_scale_ptr,
    hc_base_ptr,
    residual_ptr,
    norm_weight_ptr,
    post_mix_ptr,
    comb_mix_ptr,
    layer_input_ptr,
    residual_out_ptr,
    num_tokens,
    hidden_size,
    nw_stride_h,
    rms_eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
    norm_eps: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    NW_CAST_BF16: tl.constexpr,
    NW_CONTIG: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= num_tokens:
        return
    rms_inv = _exact_two_chunk_pre_norm(
        proj_ptr,
        proj_stride_s,
        hc_scale_ptr,
        hc_base_ptr,
        residual_ptr,
        norm_weight_ptr,
        post_mix_ptr,
        layer_input_ptr,
        residual_out_ptr,
        t,
        hidden_size,
        nw_stride_h,
        rms_eps,
        hc_pre_eps,
        norm_eps,
        C0,
        C1,
        NW_CAST_BF16,
        NW_CONTIG,
        SPLIT_K,
        False,
    )

    go_base = t * 24
    scale_1 = tl.load(hc_scale_ptr + 1)
    scale_2 = tl.load(hc_scale_ptr + 2)
    c4 = tl.arange(0, 4).to(tl.int64)
    g_post = _load_proj_slice_1d(proj_ptr, proj_stride_s, go_base, 4 + c4, SPLIT_K)
    base_post = tl.load(hc_base_ptr + 4 + c4)
    post_vals = (
        tl.sigmoid((g_post * rms_inv) * scale_1 + base_post) * hc_post_mult_value
    )
    tl.store(post_mix_ptr + t * 4 + c4, post_vals)

    c16 = tl.arange(0, 16).to(tl.int64)
    g_cm = _load_proj_slice_1d(proj_ptr, proj_stride_s, go_base, 8 + c16, SPLIT_K)
    base_cm = tl.load(hc_base_ptr + 8 + c16)
    cm_out = _sinkhorn_4x4_2d(
        (g_cm * rms_inv) * scale_2 + base_cm,
        hc_sinkhorn_eps,
        sinkhorn_repeat,
    )
    tl.store(comb_mix_ptr + t * 16 + c16, cm_out)


# ---------------------------------------------------------------------------
# 4. Host Launchers & Public Entry Point
# ---------------------------------------------------------------------------


def _project_narrow_gemm(
    res_in: torch.Tensor,
    fn_broadcast: torch.Tensor,
    plan: _NarrowGemmPlan,
) -> tuple[torch.Tensor, int, int]:
    """Pack ``fn_broadcast`` to ``(H, 32)`` BF16 and run pure-Triton narrow GEMM."""
    num_tokens, hidden_size = res_in.shape
    device = res_in.device

    w_pad = torch.empty((hidden_size, 32), dtype=torch.bfloat16, device=device)
    _pack_fn_bf16_t_kernel[(triton.cdiv(hidden_size, _PACK_BLOCK_K),)](
        fn_broadcast,
        w_pad,
        hidden_size,
        fn_broadcast.stride(0),
        fn_broadcast.stride(1),
        BLOCK_K=_PACK_BLOCK_K,
        FN_CONTIG=(fn_broadcast.stride(1) == 1),
        num_warps=4,
        num_stages=1,
    )

    sk_use = min(plan.split_k, max(1, hidden_size // plan.block_k))
    if sk_use == 1:
        proj = torch.empty((num_tokens, _HC_MULT3), dtype=torch.bfloat16, device=device)
        out_stride_s = 0
    else:
        proj = torch.empty(
            (sk_use, num_tokens, _HC_MULT3), dtype=torch.float32, device=device
        )
        out_stride_s = num_tokens * _HC_MULT3

    _narrow_gemm_packed_kernel[(triton.cdiv(num_tokens, plan.block_m), sk_use)](
        res_in,
        w_pad,
        proj,
        num_tokens,
        hidden_size,
        out_stride_s,
        BLOCK_M=plan.block_m,
        BLOCK_K=plan.block_k,
        SPLIT_K=sk_use,
        EVEN_M=(num_tokens % plan.block_m == 0),
        EVEN_K=(hidden_size % plan.block_k == 0),
        num_warps=_GEMM_WARPS,
        num_stages=plan.num_stages,
    )
    return proj, sk_use, out_stride_s


def _launch_epilogue(
    proj: torch.Tensor,
    split_k: int,
    proj_stride_s: int,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    res_in: torch.Tensor,
    norm_weight: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    layer_input: torch.Tensor,
    residual_out: torch.Tensor,
    num_tokens: int,
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
) -> None:
    nw_cast = norm_weight.dtype != torch.bfloat16
    nw_contig = norm_weight.is_contiguous()
    chunks = _exact_two_chunks(hidden_size)
    warps = _select_warps(hidden_size)
    common_kwargs = {
        "rms_eps": rms_eps,
        "hc_pre_eps": hc_pre_eps,
        "norm_eps": norm_eps,
        "NW_CAST_BF16": nw_cast,
        "NW_CONTIG": nw_contig,
        "SPLIT_K": split_k,
        "num_stages": 1,
    }

    if _use_3k_route(num_tokens, hidden_size) and chunks is not None:
        c0, c1 = chunks
        _mhc_3k_vec_sh_exact_kernel[(num_tokens,)](
            proj,
            proj_stride_s,
            hc_scale,
            hc_base,
            res_in,
            norm_weight,
            post_mix,
            comb_mix,
            layer_input,
            residual_out,
            num_tokens,
            hidden_size,
            norm_weight.stride(0),
            hc_sinkhorn_eps=hc_sinkhorn_eps,
            hc_post_mult_value=hc_post_mult_value,
            sinkhorn_repeat=sinkhorn_repeat,
            C0=c0,
            C1=c1,
            num_warps=warps,
            **common_kwargs,
        )
        return

    rms_inv = torch.empty((num_tokens,), dtype=torch.float32, device=res_in.device)
    if chunks is not None:
        c0, c1 = chunks
        _mhc_pre_only_exact_kernel[(num_tokens,)](
            proj,
            proj_stride_s,
            hc_scale,
            hc_base,
            res_in,
            norm_weight,
            rms_inv,
            layer_input,
            residual_out,
            num_tokens,
            hidden_size,
            norm_weight.stride(0),
            C0=c0,
            C1=c1,
            num_warps=warps,
            **common_kwargs,
        )
    else:
        reuse = hidden_size <= 4096
        block_h = max(64, triton.next_power_of_2(hidden_size)) if reuse else 1024
        w_gen = warps if reuse else 8
        _mhc_pre_only_general_kernel[(num_tokens,)](
            proj,
            proj_stride_s,
            hc_scale,
            hc_base,
            res_in,
            norm_weight,
            rms_inv,
            layer_input,
            residual_out,
            num_tokens,
            hidden_size,
            norm_weight.stride(0),
            BLOCK_H=block_h,
            REUSE_ROW=reuse,
            num_warps=w_gen,
            **common_kwargs,
        )

    grid = (triton.cdiv(num_tokens, _SINKHORN_ROW_BLOCK_T),)
    _mhc_sinkhorn_rowmajor_coalesced_kernel[grid](
        proj,
        proj_stride_s,
        rms_inv,
        hc_scale,
        hc_base,
        post_mix,
        comb_mix,
        num_tokens,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        BLOCK_T=_SINKHORN_ROW_BLOCK_T,
        SPLIT_K=split_k,
        num_warps=1,
        num_stages=1,
    )


def mhc_pre_broadcast(
    residual: torch.Tensor,
    fn_broadcast: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-6,
    hc_mult: int = _HC_MULT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """First-layer mHC pre for a residual broadcast from ``(T, H)`` on MetaX.

    Supports ``hc_mult == 4``. Returns ``(residual_out, post_mix, comb_mix,
    layer_input)`` as freshly allocated contiguous tensors.
    """
    logger.debug("GEMS_METAX MHC_PRE_BROADCAST")
    assert residual.dtype == torch.bfloat16 and residual.dim() == 2
    assert fn_broadcast.dtype == torch.float32
    assert norm_weight is not None, "broadcast mHC pre requires fused RMSNorm"
    assert hc_mult == _HC_MULT, "only hc_mult == 4 fast path implemented"
    assert sinkhorn_repeat >= 1

    num_tokens, hidden_size = residual.shape
    assert fn_broadcast.shape == (_HC_MULT3, hidden_size)
    assert norm_weight.dim() == 1 and norm_weight.shape[0] == hidden_size
    device = residual.device

    if num_tokens == 0:
        return (
            torch.empty((0, hc_mult, hidden_size), dtype=torch.bfloat16, device=device),
            torch.empty((0, hc_mult, 1), dtype=torch.float32, device=device),
            torch.empty((0, hc_mult, hc_mult), dtype=torch.float32, device=device),
            torch.empty((0, hidden_size), dtype=torch.bfloat16, device=device),
        )

    res_in = residual if residual.is_contiguous() else residual.contiguous()
    hc_scale_in = hc_scale if hc_scale.is_contiguous() else hc_scale.contiguous()
    hc_base_in = hc_base if hc_base.is_contiguous() else hc_base.contiguous()

    plan = _select_gemm_plan(num_tokens, hidden_size)
    proj, sk_use, proj_stride_s = _project_narrow_gemm(res_in, fn_broadcast, plan)

    residual_out = torch.empty(
        (num_tokens, hc_mult, hidden_size), dtype=torch.bfloat16, device=device
    )
    post_mix = torch.empty((num_tokens, hc_mult), dtype=torch.float32, device=device)
    comb_mix = torch.empty(
        (num_tokens, hc_mult * hc_mult), dtype=torch.float32, device=device
    )
    layer_input = torch.empty(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device=device
    )

    _launch_epilogue(
        proj,
        sk_use,
        proj_stride_s,
        hc_scale_in,
        hc_base_in,
        res_in,
        norm_weight,
        post_mix,
        comb_mix,
        layer_input,
        residual_out,
        num_tokens,
        hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_eps,
    )

    return (
        residual_out,
        post_mix.unsqueeze(-1),
        comb_mix.view(num_tokens, hc_mult, hc_mult),
        layer_input,
    )


__all__ = ["derive_fn_broadcast", "mhc_pre_broadcast"]
