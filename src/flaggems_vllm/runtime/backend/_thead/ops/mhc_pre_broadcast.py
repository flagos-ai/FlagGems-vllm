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

"""T-Head PPU specialization for first-layer mHC Pre-Broadcast (`mhc_pre_broadcast`).

- Static narrow ``N=24`` (padded to ``32``) BF16 Triton GEMM projection dispatch
  (zero ``torch.mm`` / ``flag_gems`` dependency):
  - ``T <= 64``: ``BLOCK_M=16, BLOCK_K=128, SPLIT_K=4`` with standard ``tl.load``.
  - ``64 < T <= 1024``: ``BLOCK_M=64, BLOCK_K=128, SPLIT_K=4`` with standard
    ``tl.load``.
  - ``1024 < T < 4096``: ``BLOCK_M=128, BLOCK_K=128, SPLIT_K=2`` with 2D
    block-pointer AIU async load (``tle.load(bp, is_async=True)``).
  - ``T >= 4096 and H <= 1536``: ``BLOCK_M=64, BLOCK_K=64, SPLIT_K=1`` with
    standard ``tl.load``.
  - ``T >= 4096 and H > 1536``: ``BLOCK_M=128, BLOCK_K=128, SPLIT_K=2`` with
    standard ``tl.load``.
- Single-pass ``12*T*H`` fast epilogue:
  - Exact 2-chunk zero-waste tiling (``1024+256``, ``2048+512``, symmetric
    ``2048+2048`` on ``H=4096``) plus ``BLOCK_H=1024`` general fallback for
    ``H > 4096``, early ``evict_first`` 4x ``residual_out`` broadcast store,
    ``(8, 4)`` vectorized Sinkhorn with zero-where ``POS_SINKHORN_EPS`` loop,
    in-register Split-K reduction, and 0-ULP BF16 rounding before RMSNorm.
  - Selective regular-pointer ``tle.load(ptr, is_async=True)`` (``cp.async``) on
    ``(H == 4096 and T >= 1024)`` and ``(H == 2560 and T == 1024)``, with
    ``num_warps=2`` on ``(H == 4096 and T >= 4096)``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

try:
    import triton.experimental.tle.language as tle
except ImportError:
    try:
        import triton.experimental.tle as tle
    except ImportError:
        tle = None

_HAS_TLE_LOAD: bool = bool(tle is not None and hasattr(tle, "load"))
_HC_MULT = 4
_HC_MULT3 = 24
_GEMM_WARPS = 4
_GEMM_STAGES = 3


# ---------------------------------------------------------------------------
# 1. Static Dispatch Policy & Geometry Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _NarrowGemmPlan:
    block_m: int
    block_k: int
    split_k: int
    use_tle_aiu: bool


@dataclass(frozen=True)
class _EpiloguePlan:
    num_warps: int
    num_stages: int
    split_4096: bool
    use_tle_load: bool


def derive_fn_broadcast(fn: torch.Tensor, hc_mult: int = _HC_MULT) -> torch.Tensor:
    """Fold ``fn`` of shape ``(hc_mult3, hc_mult * H)`` into ``(hc_mult3, H)``.

    Sums across the ``hc_mult`` input-stream blocks. Call once after checkpoint
    load or weight update rather than per forward pass.
    """
    hc_mult3, hc_hidden_size = fn.shape
    hidden_size = hc_hidden_size // hc_mult
    return fn.view(hc_mult3, hc_mult, hidden_size).sum(dim=1).contiguous()


def _prev_pow2(n: int) -> int:
    return 1 if n <= 1 else (1 << (n.bit_length() - 1))


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else (1 << (n - 1).bit_length())


def _choose_2chunk(
    hidden_size: int,
    *,
    split_4096: bool,
    num_warps_override: int | None,
) -> tuple[bool, int, int, int]:
    if hidden_size <= 0 or hidden_size > 4096:
        return False, 0, 0, 8
    if split_4096 and hidden_size == 4096:
        h0, h1 = 2048, 2048
    else:
        h0 = _prev_pow2(hidden_size)
        rem = hidden_size - h0
        h1 = _next_pow2(rem) if rem > 0 else 0
        if h0 < 64:
            h0, h1 = _next_pow2(hidden_size), 0
    if num_warps_override is not None:
        nw = num_warps_override
    else:
        nw = 4 if hidden_size <= 1536 else 8
    return True, h0, h1, nw


def _select_policy(
    num_tokens: int,
    hidden_size: int,
    *,
    enable_tle: bool,
) -> tuple[_NarrowGemmPlan, _EpiloguePlan]:
    """Select static Triton narrow-GEMM projection and epilogue plans."""
    if num_tokens <= 64:
        proj = _NarrowGemmPlan(block_m=16, block_k=128, split_k=4, use_tle_aiu=False)
    elif num_tokens <= 1024:
        proj = _NarrowGemmPlan(block_m=64, block_k=128, split_k=4, use_tle_aiu=False)
    elif num_tokens >= 4096 and hidden_size <= 1536:
        proj = _NarrowGemmPlan(block_m=64, block_k=64, split_k=1, use_tle_aiu=False)
    else:
        proj = _NarrowGemmPlan(
            block_m=128,
            block_k=128,
            split_k=2,
            use_tle_aiu=bool(enable_tle and num_tokens < 4096),
        )

    use_epi_tle = bool(
        enable_tle
        and (
            (hidden_size == 4096 and num_tokens >= 1024)
            or (hidden_size == 2560 and num_tokens == 1024)
        )
    )
    if hidden_size > 4096:
        epi = _EpiloguePlan(
            num_warps=8, num_stages=1, split_4096=False, use_tle_load=False
        )
    elif num_tokens <= 16:
        epi = _EpiloguePlan(
            num_warps=4, num_stages=1, split_4096=False, use_tle_load=False
        )
    elif num_tokens <= 1024:
        epi = _EpiloguePlan(
            num_warps=2,
            num_stages=1,
            split_4096=(hidden_size == 4096),
            use_tle_load=use_epi_tle,
        )
    else:
        nw = 2 if (use_epi_tle and hidden_size == 4096 and num_tokens >= 4096) else 1
        epi = _EpiloguePlan(
            num_warps=nw,
            num_stages=2 if hidden_size == 2560 else 1,
            split_4096=(hidden_size == 4096),
            use_tle_load=use_epi_tle,
        )
    return proj, epi


# ---------------------------------------------------------------------------
# 2. Inline Triton Device Helpers
# ---------------------------------------------------------------------------


@triton.jit
def _load_residual_masked(
    residual_ptr,
    res_base,
    off,
    mask,
    res_stride_h,
    RES_CONTIG: tl.constexpr,
):
    if RES_CONTIG:
        return tl.load(residual_ptr + res_base + off, mask=mask, other=0.0)
    return tl.load(residual_ptr + res_base + off * res_stride_h, mask=mask, other=0.0)


@triton.jit
def _load_residual_and_broadcast(
    residual_ptr,
    residual_out_ptr,
    res_base,
    ro_base,
    ro_stride_i,
    off,
    hidden_size,
    res_stride_h,
    EVEN_H: tl.constexpr,
    RES_CONTIG: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    """Load one residual chunk and emit 4x `residual_out` broadcast."""
    if EVEN_H:
        if RES_CONTIG:
            if USE_TLE_LOAD:
                r = tle.load(residual_ptr + res_base + off, is_async=True)
            else:
                r = tl.load(residual_ptr + res_base + off)
        else:
            r = tl.load(residual_ptr + res_base + off * res_stride_h)
        for k in tl.static_range(4):
            tl.store(
                residual_out_ptr + ro_base + k * ro_stride_i + off,
                r,
                eviction_policy="evict_first",
            )
    else:
        mask = off < hidden_size
        r = _load_residual_masked(
            residual_ptr, res_base, off, mask, res_stride_h, RES_CONTIG
        )
        for k in tl.static_range(4):
            tl.store(
                residual_out_ptr + ro_base + k * ro_stride_i + off,
                r,
                mask=mask,
                eviction_policy="evict_first",
            )
    return r


@triton.jit
def _load_norm_weight_f32(
    norm_weight_ptr,
    off,
    hidden_size,
    nw_stride,
    EVEN_H: tl.constexpr,
    NW_CONTIG: tl.constexpr,
    NW_BF16: tl.constexpr,
):
    """Load RMSNorm weight with `evict_last` matching BF16-rounded FP32 semantics."""
    if EVEN_H:
        if NW_CONTIG:
            w = tl.load(norm_weight_ptr + off, eviction_policy="evict_last")
        else:
            w = tl.load(norm_weight_ptr + off * nw_stride, eviction_policy="evict_last")
    else:
        mask = off < hidden_size
        if NW_CONTIG:
            w = tl.load(
                norm_weight_ptr + off,
                mask=mask,
                other=0.0,
                eviction_policy="evict_last",
            )
        else:
            w = tl.load(
                norm_weight_ptr + off * nw_stride,
                mask=mask,
                other=0.0,
                eviction_policy="evict_last",
            )
    return w.to(tl.float32) if NW_BF16 else w.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _store_layer_input(
    layer_input_ptr,
    li_base,
    off,
    raw_bf16,
    norm_inv,
    w_f32,
    hidden_size,
    EVEN_H: tl.constexpr,
):
    out = (raw_bf16.to(tl.float32) * norm_inv * w_f32).to(tl.bfloat16)
    if EVEN_H:
        tl.store(layer_input_ptr + li_base + off, out, eviction_policy="evict_first")
    else:
        tl.store(
            layer_input_ptr + li_base + off,
            out,
            mask=(off < hidden_size),
            eviction_policy="evict_first",
        )


@triton.jit
def _sinkhorn_vec_fast_and_store(
    proj_ptr,
    proj_stride_s,
    rms_inv,
    hc_scale_ptr,
    hc_base_ptr,
    post_mix_ptr,
    comb_mix_ptr,
    pid_n,
    hc_pre_eps: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
    SPLIT_K: tl.constexpr,
    POS_SINKHORN_EPS: tl.constexpr,
):
    c_off = tl.arange(0, 32)
    c_mask = c_off < 24
    if SPLIT_K == 1:
        proj_f32 = tl.load(proj_ptr + pid_n * 24 + c_off, mask=c_mask, other=0.0).to(
            tl.float32
        )
    else:
        acc = tl.load(proj_ptr + pid_n * 24 + c_off, mask=c_mask, other=0.0).to(
            tl.float32
        )
        for s in tl.static_range(1, SPLIT_K):
            acc += tl.load(
                proj_ptr + s * proj_stride_s + pid_n * 24 + c_off,
                mask=c_mask,
                other=0.0,
            ).to(tl.float32)
        proj_f32 = acc.to(tl.bfloat16).to(tl.float32)

    scale_0 = tl.load(hc_scale_ptr + 0)
    scale_1 = tl.load(hc_scale_ptr + 1)
    scale_2 = tl.load(hc_scale_ptr + 2)
    hc_b = tl.load(hc_base_ptr + c_off, mask=c_mask, other=0.0)
    s_vec = tl.where(c_off < 4, scale_0, tl.where(c_off < 8, scale_1, scale_2))
    logits = proj_f32 * (rms_inv * s_vec) + hc_b

    pre_sum = tl.sum(tl.where(c_off < 4, tl.sigmoid(logits) + hc_pre_eps, 0.0), axis=0)

    post_mask = (c_off >= 4) & (c_off < 8)
    post_idx = tl.where(post_mask, c_off - 4, 0)
    tl.store(
        post_mix_ptr + pid_n * 4 + post_idx,
        tl.sigmoid(logits) * hc_post_mult_value,
        mask=post_mask,
    )

    r8 = tl.arange(0, 8)
    is_comb = ((r8 >= 2) & (r8 < 6))[:, None]
    cm = tl.where(is_comb, tl.reshape(logits, (8, 4)), 0.0)
    cm = tl.exp(cm - tl.max(cm, axis=1)[:, None])
    cm = tl.where(is_comb, cm / tl.sum(cm, axis=1)[:, None] + hc_sinkhorn_eps, 0.0)

    if POS_SINKHORN_EPS:
        cm = cm / (tl.sum(cm, axis=0)[None, :] + hc_sinkhorn_eps)
        for _ in tl.static_range(sinkhorn_repeat - 1):
            cm = cm / (tl.sum(cm, axis=1)[:, None] + hc_sinkhorn_eps)
            cm = cm / (tl.sum(cm, axis=0)[None, :] + hc_sinkhorn_eps)
    else:
        cm = tl.where(
            is_comb, cm / (tl.sum(cm, axis=0)[None, :] + hc_sinkhorn_eps), 0.0
        )
        for _ in tl.static_range(sinkhorn_repeat - 1):
            rs = tl.sum(cm, axis=1)[:, None]
            cm = tl.where(
                is_comb, cm / tl.where(is_comb, rs + hc_sinkhorn_eps, 1.0), 0.0
            )
            cm = tl.where(
                is_comb, cm / (tl.sum(cm, axis=0)[None, :] + hc_sinkhorn_eps), 0.0
            )

    comb_mask = (c_off >= 8) & (c_off < 24)
    comb_idx = tl.where(comb_mask, c_off - 8, 0)
    tl.store(
        comb_mix_ptr + pid_n * 16 + comb_idx, tl.reshape(cm, (32,)), mask=comb_mask
    )
    return pre_sum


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
    k_off = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_off < hidden_size
    c_off = tl.arange(0, 32)
    c_mask = c_off < 24
    if FN_CONTIG:
        src = fn_ptr + c_off[:, None].to(tl.int64) * fn_stride_c + k_off[None, :]
    else:
        src = (
            fn_ptr
            + c_off[:, None].to(tl.int64) * fn_stride_c
            + k_off[None, :] * fn_stride_h
        )
    w_bf16 = tl.load(src, mask=c_mask[:, None] & k_mask[None, :], other=0.0).to(
        tl.bfloat16
    )
    tl.store(
        w_pad_ptr + k_off[:, None].to(tl.int64) * 32 + c_off[None, :],
        tl.trans(w_bf16),
        mask=k_mask[:, None],
    )


@triton.jit
def _narrow_gemm_packed_tle_kernel(
    residual_ptr,
    w_pad_ptr,
    out_ptr,
    num_tokens,
    hidden_size,
    res_stride_n,
    res_stride_h,
    out_stride_s,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    RES_CONTIG: tl.constexpr,
    USE_TLE_AIU: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_off_i64 = m_off.to(tl.int64)
    m_mask = m_off < num_tokens
    c_off = tl.arange(0, 32)
    c_mask = c_off < 24
    k_base = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, 32), dtype=tl.float32)

    if SPLIT_K == 1:
        k_begin, k_end = 0, hidden_size
    else:
        cps = tl.cdiv(tl.cdiv(hidden_size, BLOCK_K), SPLIT_K)
        k_begin = pid_s * cps * BLOCK_K
        k_end = tl.minimum(hidden_size, (pid_s + 1) * cps * BLOCK_K)

    if USE_TLE_AIU and EVEN_M and EVEN_K and RES_CONTIG:
        # 2D block-pointer `tle.load(..., is_async=True)` lowers to PPU `AIULoadOp`.
        a_bp = tl.make_block_ptr(
            base=residual_ptr,
            shape=(num_tokens, hidden_size),
            strides=(res_stride_n, 1),
            offsets=(pid_m * BLOCK_M, k_begin),
            block_shape=(BLOCK_M, BLOCK_K),
            order=(1, 0),
        )
        b_bp = tl.make_block_ptr(
            base=w_pad_ptr,
            shape=(hidden_size, 32),
            strides=(32, 1),
            offsets=(k_begin, 0),
            block_shape=(BLOCK_K, 32),
            order=(1, 0),
        )
        for _k in range(k_begin, k_end, BLOCK_K):
            a = tle.load(a_bp, is_async=True)
            b = tle.load(b_bp, is_async=True)
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
            a_bp = tl.advance(a_bp, (0, BLOCK_K))
            b_bp = tl.advance(b_bp, (BLOCK_K, 0))
    elif EVEN_M and EVEN_K and RES_CONTIG:
        a_ptrs = (
            residual_ptr
            + m_off_i64[:, None] * res_stride_n
            + (k_begin + k_base)[None, :]
        )
        b_ptrs = (
            w_pad_ptr + (k_begin + k_base)[:, None].to(tl.int64) * 32 + c_off[None, :]
        )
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
            if RES_CONTIG:
                a_ptrs = (
                    residual_ptr + m_off_i64[:, None] * res_stride_n + k_off[None, :]
                )
            else:
                a_ptrs = (
                    residual_ptr
                    + m_off_i64[:, None] * res_stride_n
                    + k_off[None, :] * res_stride_h
                )
            a = tl.load(a_ptrs, mask=mk_mask, other=0.0)
            b = tl.load(
                w_pad_ptr + k_off[:, None].to(tl.int64) * 32 + c_off[None, :],
                mask=k_mask[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)

    out_base = (
        pid_s.to(tl.int64) * out_stride_s + m_off_i64[:, None] * 24 + c_off[None, :]
    )
    out_val = acc.to(tl.bfloat16) if SPLIT_K == 1 else acc
    tl.store(out_ptr + out_base, out_val, mask=m_mask[:, None] & c_mask[None, :])


@triton.jit
def _epilogue_vec_sk_tle_kernel(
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
    res_stride_n,
    res_stride_h,
    nw_stride,
    ro_stride_n,
    ro_stride_i,
    li_stride_n,
    rms_eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
    norm_eps: tl.constexpr,
    USE_2CHUNK: tl.constexpr,
    H0: tl.constexpr,
    H1: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EVEN_H: tl.constexpr,
    RES_CONTIG: tl.constexpr,
    NW_CONTIG: tl.constexpr,
    NW_BF16: tl.constexpr,
    SPLIT_K: tl.constexpr,
    POS_SINKHORN_EPS: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    if pid_n >= num_tokens:
        return
    res_base = pid_n * res_stride_n
    ro_base = pid_n * ro_stride_n
    li_base = pid_n * li_stride_n

    if USE_2CHUNK:
        off0 = tl.arange(0, H0)
        r0 = _load_residual_and_broadcast(
            residual_ptr,
            residual_out_ptr,
            res_base,
            ro_base,
            ro_stride_i,
            off0,
            hidden_size,
            res_stride_h,
            EVEN_H,
            RES_CONTIG,
            USE_TLE_LOAD,
        )
        r0_f32 = r0.to(tl.float32)
        sq = tl.sum(r0_f32 * r0_f32)

        if H1 > 0:
            off1 = H0 + tl.arange(0, H1)
            r1 = _load_residual_and_broadcast(
                residual_ptr,
                residual_out_ptr,
                res_base,
                ro_base,
                ro_stride_i,
                off1,
                hidden_size,
                res_stride_h,
                EVEN_H,
                RES_CONTIG,
                USE_TLE_LOAD,
            )
            r1_f32 = r1.to(tl.float32)
            sq += tl.sum(r1_f32 * r1_f32)

        rms_inv = tl.rsqrt(sq / hidden_size + rms_eps)
        pre_sum = _sinkhorn_vec_fast_and_store(
            proj_ptr,
            proj_stride_s,
            rms_inv,
            hc_scale_ptr,
            hc_base_ptr,
            post_mix_ptr,
            comb_mix_ptr,
            pid_n,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            SPLIT_K,
            POS_SINKHORN_EPS,
        )

        raw0_bf16 = (pre_sum * r0.to(tl.float32)).to(tl.bfloat16)
        raw0_f32 = raw0_bf16.to(tl.float32)
        if EVEN_H:
            sumsq = tl.sum(raw0_f32 * raw0_f32)
        else:
            sumsq = tl.sum(tl.where(off0 < hidden_size, raw0_f32 * raw0_f32, 0.0))
        if H1 > 0:
            raw1_bf16 = (pre_sum * r1.to(tl.float32)).to(tl.bfloat16)
            raw1_f32 = raw1_bf16.to(tl.float32)
            if EVEN_H:
                sumsq += tl.sum(raw1_f32 * raw1_f32)
            else:
                sumsq += tl.sum(tl.where(off1 < hidden_size, raw1_f32 * raw1_f32, 0.0))

        norm_inv = tl.rsqrt(sumsq / hidden_size + norm_eps)
        w0_f32 = _load_norm_weight_f32(
            norm_weight_ptr, off0, hidden_size, nw_stride, EVEN_H, NW_CONTIG, NW_BF16
        )
        _store_layer_input(
            layer_input_ptr,
            li_base,
            off0,
            raw0_bf16,
            norm_inv,
            w0_f32,
            hidden_size,
            EVEN_H,
        )
        if H1 > 0:
            w1_f32 = _load_norm_weight_f32(
                norm_weight_ptr,
                off1,
                hidden_size,
                nw_stride,
                EVEN_H,
                NW_CONTIG,
                NW_BF16,
            )
            _store_layer_input(
                layer_input_ptr,
                li_base,
                off1,
                raw1_bf16,
                norm_inv,
                w1_f32,
                hidden_size,
                EVEN_H,
            )
    else:
        sq = 0.0
        for h_start in range(0, hidden_size, BLOCK_H):
            off = h_start + tl.arange(0, BLOCK_H)
            r = _load_residual_and_broadcast(
                residual_ptr,
                residual_out_ptr,
                res_base,
                ro_base,
                ro_stride_i,
                off,
                hidden_size,
                res_stride_h,
                False,
                RES_CONTIG,
                False,
            )
            r_f32 = r.to(tl.float32)
            sq += tl.sum(r_f32 * r_f32)

        rms_inv = tl.rsqrt(sq / hidden_size + rms_eps)
        pre_sum = _sinkhorn_vec_fast_and_store(
            proj_ptr,
            proj_stride_s,
            rms_inv,
            hc_scale_ptr,
            hc_base_ptr,
            post_mix_ptr,
            comb_mix_ptr,
            pid_n,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            SPLIT_K,
            POS_SINKHORN_EPS,
        )

        sumsq = 0.0
        for h_start in range(0, hidden_size, BLOCK_H):
            off = h_start + tl.arange(0, BLOCK_H)
            mask = off < hidden_size
            r = _load_residual_masked(
                residual_ptr, res_base, off, mask, res_stride_h, RES_CONTIG
            )
            raw = (pre_sum * r.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            sumsq += tl.sum(tl.where(mask, raw * raw, 0.0))

        norm_inv = tl.rsqrt(sumsq / hidden_size + norm_eps)
        for h_start in range(0, hidden_size, BLOCK_H):
            off = h_start + tl.arange(0, BLOCK_H)
            mask = off < hidden_size
            r = _load_residual_masked(
                residual_ptr, res_base, off, mask, res_stride_h, RES_CONTIG
            )
            raw_bf16 = (pre_sum * r.to(tl.float32)).to(tl.bfloat16)
            w_f32 = _load_norm_weight_f32(
                norm_weight_ptr, off, hidden_size, nw_stride, False, NW_CONTIG, NW_BF16
            )
            _store_layer_input(
                layer_input_ptr,
                li_base,
                off,
                raw_bf16,
                norm_inv,
                w_f32,
                hidden_size,
                False,
            )


# ---------------------------------------------------------------------------
# 4. Launchers & Public Entry Point
# ---------------------------------------------------------------------------


def _project_narrow_gemm(
    residual: torch.Tensor,
    fn_broadcast: torch.Tensor,
    plan: _NarrowGemmPlan,
) -> tuple[torch.Tensor, int, int]:
    num_tokens, hidden_size = residual.shape
    device = residual.device
    w_pad = torch.empty((hidden_size, 32), dtype=torch.bfloat16, device=device)
    _pack_fn_bf16_t_kernel[(triton.cdiv(hidden_size, 64),)](
        fn_broadcast,
        w_pad,
        hidden_size,
        fn_broadcast.stride(0),
        fn_broadcast.stride(1),
        BLOCK_K=64,
        FN_CONTIG=(fn_broadcast.stride(1) == 1),
        num_warps=4,
        num_stages=2,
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

    _narrow_gemm_packed_tle_kernel[(triton.cdiv(num_tokens, plan.block_m), sk_use)](
        residual,
        w_pad,
        proj,
        num_tokens,
        hidden_size,
        residual.stride(0),
        residual.stride(1),
        out_stride_s,
        BLOCK_M=plan.block_m,
        BLOCK_K=plan.block_k,
        SPLIT_K=sk_use,
        EVEN_M=(num_tokens % plan.block_m == 0),
        EVEN_K=(hidden_size % plan.block_k == 0),
        RES_CONTIG=(residual.stride(1) == 1),
        USE_TLE_AIU=bool(plan.use_tle_aiu and _HAS_TLE_LOAD),
        num_warps=_GEMM_WARPS,
        num_stages=_GEMM_STAGES,
    )
    return proj, sk_use, out_stride_s


def _run_epilogue(
    proj: torch.Tensor,
    split_k: int,
    out_stride_s: int,
    residual: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    plan: _EpiloguePlan,
    *,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens, hidden_size = residual.shape
    device = residual.device
    residual_out = torch.empty(
        num_tokens, _HC_MULT, hidden_size, dtype=torch.bfloat16, device=device
    )
    post_mix = torch.empty(num_tokens, _HC_MULT, dtype=torch.float32, device=device)
    comb_mix = torch.empty(
        num_tokens, _HC_MULT * _HC_MULT, dtype=torch.float32, device=device
    )
    layer_input = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=device
    )

    use_2ch, h0, h1, nw = _choose_2chunk(
        hidden_size,
        split_4096=plan.split_4096,
        num_warps_override=plan.num_warps,
    )
    _epilogue_vec_sk_tle_kernel[(num_tokens,)](
        proj,
        out_stride_s,
        hc_scale,
        hc_base,
        residual,
        norm_weight,
        post_mix,
        comb_mix,
        layer_input,
        residual_out,
        num_tokens,
        hidden_size,
        residual.stride(0),
        residual.stride(1),
        norm_weight.stride(0),
        residual_out.stride(0),
        residual_out.stride(1),
        layer_input.stride(0),
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        norm_eps=norm_eps,
        USE_2CHUNK=use_2ch,
        H0=h0,
        H1=h1,
        BLOCK_H=1024,
        EVEN_H=bool(use_2ch and (h0 + h1 == hidden_size)),
        RES_CONTIG=(residual.stride(1) == 1),
        NW_CONTIG=(norm_weight.stride(0) == 1),
        NW_BF16=(norm_weight.dtype == torch.bfloat16),
        SPLIT_K=split_k,
        POS_SINKHORN_EPS=(hc_sinkhorn_eps > 0.0),
        USE_TLE_LOAD=bool(plan.use_tle_load and _HAS_TLE_LOAD),
        num_warps=nw,
        num_stages=plan.num_stages,
    )
    return (
        residual_out,
        post_mix.unsqueeze(-1),
        comb_mix.view(num_tokens, _HC_MULT, _HC_MULT),
        layer_input,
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
    """Return residual_out, post_mix, comb_mix, and normalized layer_input."""
    logger.debug("GEMS_THEAD MHC_PRE_BROADCAST")
    assert residual.dtype == torch.bfloat16 and residual.dim() == 2
    assert fn_broadcast.dtype == torch.float32
    assert norm_weight is not None, "broadcast mHC pre requires fused RMSNorm"
    assert hc_mult == _HC_MULT, "only hc_mult == 4 fast path implemented"

    num_tokens, hidden_size = residual.shape
    assert fn_broadcast.shape == (_HC_MULT3, hidden_size)
    device = residual.device

    if num_tokens == 0:
        return (
            torch.empty(0, hc_mult, hidden_size, dtype=torch.bfloat16, device=device),
            torch.empty(0, hc_mult, 1, dtype=torch.float32, device=device),
            torch.empty(0, hc_mult, hc_mult, dtype=torch.float32, device=device),
            torch.empty(0, hidden_size, dtype=torch.bfloat16, device=device),
        )

    hc_scale_in = hc_scale if hc_scale.is_contiguous() else hc_scale.contiguous()
    hc_base_in = hc_base if hc_base.is_contiguous() else hc_base.contiguous()

    proj_plan, epi_plan = _select_policy(
        num_tokens, hidden_size, enable_tle=_HAS_TLE_LOAD
    )
    proj, sk_use, out_stride_s = _project_narrow_gemm(residual, fn_broadcast, proj_plan)

    return _run_epilogue(
        proj,
        sk_use,
        out_stride_s,
        residual,
        hc_scale_in,
        hc_base_in,
        norm_weight,
        epi_plan,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        norm_eps=norm_eps,
    )


__all__ = ["derive_fn_broadcast", "mhc_pre_broadcast"]
