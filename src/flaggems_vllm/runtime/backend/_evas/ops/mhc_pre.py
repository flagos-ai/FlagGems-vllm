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

"""
Triton implementation of mHC Pre operator (optimized v2).

Key optimizations:
- GEMM: flag_gems.mm in bf16 (cuBLAS tensor cores)
- sqrsum + norm + mix + sinkhorn + weighted sum: single fused Triton kernel
  Two passes over residual: pass 1 computes sqrsum, pass 2 does weighted sum
"""

import logging
import weakref

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.readonly_data import prepare_shared_readonly

from flaggems_vllm.utils import libentry

from .._cast import cast_tensor

logger = logging.getLogger(__name__)

_FN_BF16_CACHE: dict[int, tuple[weakref.ref, int, torch.Tensor]] = {}
_FN_BF16_T_CACHE: dict[int, tuple[weakref.ref, torch.Tensor]] = {}


def _get_fn_bf16_cached(fn: torch.Tensor) -> torch.Tensor:
    # Inference tensors have no version counter, so their mutations cannot
    # invalidate a cached conversion. Convert them afresh on every call.
    if fn.requires_grad or torch.is_grad_enabled() or torch.is_inference(fn):
        return cast_tensor(fn, torch.bfloat16).contiguous()
    version = fn._version
    key = id(fn)
    entry = _FN_BF16_CACHE.get(key)
    if entry is not None:
        fn_ref, cached_version, cached_bf16 = entry
        if fn_ref() is fn and cached_version == version:
            return cached_bf16
    fn_bf16 = cast_tensor(fn, torch.bfloat16).contiguous()

    def evict(fn_ref, cache=_FN_BF16_CACHE, cache_key=key):
        cached = cache.get(cache_key)
        if cached is not None and cached[0] is fn_ref:
            del cache[cache_key]

    _FN_BF16_CACHE[key] = (weakref.ref(fn, evict), version, fn_bf16)
    return fn_bf16


def _get_fn_bf16_pair_cached(fn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fn_bf16 = _get_fn_bf16_cached(fn)
    if fn.requires_grad or torch.is_grad_enabled() or torch.is_inference(fn):
        return fn_bf16, fn_bf16.t().contiguous()
    key = id(fn_bf16)
    entry = _FN_BF16_T_CACHE.get(key)
    if entry is not None and entry[0]() is fn_bf16:
        return fn_bf16, entry[1]
    fn_bf16_t = fn_bf16.t().contiguous()

    def evict(ref, cache=_FN_BF16_T_CACHE, cache_key=key):
        cached = cache.get(cache_key)
        if cached is not None and cached[0] is ref:
            del cache[cache_key]

    _FN_BF16_T_CACHE[key] = (weakref.ref(fn_bf16, evict), fn_bf16_t)
    return fn_bf16, fn_bf16_t


@triton.jit
def _mhc_pre_gemm_kernel(
    x_ptr,
    w_t_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    K,
    stride_xm,
    stride_xk,
    stride_wk,
    stride_wn,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROUND_TO_BF16: tl.constexpr,
):
    pid_m = tl.program_id(0)
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int32)
    rn = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int32)
    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start_k in range(0, K, BLOCK_K):
        rk = (start_k + tl.arange(0, BLOCK_K)).to(tl.int32)
        mask_k = rk < K
        a = tl.load(
            x_ptr + (rm[:, None] * stride_xm + rk[None, :] * stride_xk),
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            w_t_ptr + (rk[:, None] * stride_wk + rn[None, :] * stride_wn),
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    if ROUND_TO_BF16:
        acc = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(
        out_ptr + (rm[:, None] * stride_om + rn[None, :] * stride_on),
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _mhc_pre_hc4_epilogue(
    pre_raw,
    post_raw,
    cm_raw_16,
    residual_ptr,
    post_mix_ptr,
    comb_mix_ptr,
    layer_input_ptr,
    local_pid,
    res_base,
    res_stride_i,
    res_stride_h,
    li_stride_n,
    li_stride_h,
    hidden_size,
    hc_pre_eps: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pre_vec = tl.sigmoid(pre_raw) + hc_pre_eps
    post_vec = tl.sigmoid(post_raw) * hc_post_mult_value
    tl.store(post_mix_ptr + (local_pid * 4 + tl.arange(0, 4)), post_vec)

    cm = tl.reshape(cm_raw_16, (4, 4))
    rm = tl.max(cm, axis=1, keep_dims=True)
    cm = tl.exp(cm - rm)
    cm = cm / tl.sum(cm, axis=1, keep_dims=True) + hc_sinkhorn_eps
    cm = cm / (tl.sum(cm, axis=0, keep_dims=True) + hc_sinkhorn_eps)
    for _ in tl.static_range(sinkhorn_repeat - 1):
        cm = cm / (tl.sum(cm, axis=1, keep_dims=True) + hc_sinkhorn_eps)
        cm = cm / (tl.sum(cm, axis=0, keep_dims=True) + hc_sinkhorn_eps)
    tl.store(comb_mix_ptr + (local_pid * 16 + tl.arange(0, 16)), tl.reshape(cm, (16,)))

    i_offs = tl.arange(0, 4)
    for h_start in range(0, hidden_size, BLOCK_H):
        h_offsets = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offsets < hidden_size
        r4 = tl.load(
            residual_ptr
            + (
                res_base
                + i_offs[:, None] * res_stride_i
                + h_offsets[None, :] * res_stride_h
            ),
            mask=h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.sum(pre_vec[:, None] * r4, axis=0)
        tl.store(
            layer_input_ptr + (local_pid * li_stride_n + h_offsets * li_stride_h),
            acc.to(tl.bfloat16),
            mask=h_mask,
        )


@triton.jit
def _mhc_pre_fused_gemv_hc4_kernel(
    fn_ptr,  # (24, 4 * hidden_size), bfloat16
    hc_scale_ptr,  # (3,), float32
    hc_base_ptr,  # (24,), float32
    residual_ptr,  # (num_tokens, 4, hidden_size), bfloat16
    post_mix_ptr,  # (num_tokens, 4), float32
    comb_mix_ptr,  # (num_tokens, 16), float32
    layer_input_ptr,  # (num_tokens, hidden_size), bfloat16
    res_stride_n,
    res_stride_i,
    res_stride_h,
    li_stride_n,
    li_stride_h,
    hidden_size,
    hc_hidden_size,
    rms_eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
    BLOCK_H_GEMV: tl.constexpr,
    BLOCK_H_OUT: tl.constexpr,
):
    local_pid = tl.program_id(0)
    res_base = local_pid * res_stride_n
    o4 = tl.arange(0, 4)
    o16 = tl.arange(0, 16)

    sq = 0.0
    pre_acc = tl.zeros((4,), dtype=tl.float32)
    post_acc = tl.zeros((4,), dtype=tl.float32)
    cm_acc = tl.zeros((16,), dtype=tl.float32)
    for k in tl.static_range(4):
        head_base = res_base + k * res_stride_i
        fn_head_base = k * hidden_size
        for h_start in range(0, hidden_size, BLOCK_H_GEMV):
            h_offsets = h_start + tl.arange(0, BLOCK_H_GEMV)
            h_mask = h_offsets < hidden_size
            v = tl.load(
                residual_ptr + (head_base + h_offsets * res_stride_h),
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            sq += tl.sum(v * v)
            col_off = fn_head_base + h_offsets[None, :]
            fn_pre = tl.load(
                fn_ptr + (o4[:, None] * hc_hidden_size + col_off),
                mask=h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            pre_acc += tl.sum(fn_pre * v[None, :], axis=1)
            fn_post = tl.load(
                fn_ptr
                + ((4 * hc_hidden_size) + o4[:, None] * hc_hidden_size + col_off),
                mask=h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            post_acc += tl.sum(fn_post * v[None, :], axis=1)
            fn_cm = tl.load(
                fn_ptr
                + ((8 * hc_hidden_size) + o16[:, None] * hc_hidden_size + col_off),
                mask=h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            cm_acc += tl.sum(fn_cm * v[None, :], axis=1)

    rms_inv = tl.rsqrt(sq / hc_hidden_size + rms_eps)
    scale_0 = tl.load(hc_scale_ptr + 0)
    scale_1 = tl.load(hc_scale_ptr + 1)
    scale_2 = tl.load(hc_scale_ptr + 2)
    pre_raw = pre_acc * rms_inv * scale_0 + tl.load(hc_base_ptr + o4)
    post_raw = post_acc * rms_inv * scale_1 + tl.load(hc_base_ptr + (4 + o4))
    cm_raw_16 = cm_acc * rms_inv * scale_2 + tl.load(hc_base_ptr + (8 + o16))

    _mhc_pre_hc4_epilogue(
        pre_raw,
        post_raw,
        cm_raw_16,
        residual_ptr,
        post_mix_ptr,
        comb_mix_ptr,
        layer_input_ptr,
        local_pid,
        res_base,
        res_stride_i,
        res_stride_h,
        li_stride_n,
        li_stride_h,
        hidden_size,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        BLOCK_H_OUT,
    )


@triton.jit
def mhc_pre_fused_kernel_hc_mult_4(
    gemm_out_ptr,  # (num_tokens, hc_mult3), float32
    hc_scale_ptr,  # (3,), float32
    hc_base_ptr,  # (hc_mult3,), float32
    residual_ptr,  # (num_tokens, hc_mult, hidden_size), bfloat16
    post_mix_ptr,  # (num_tokens, hc_mult), float32
    comb_mix_ptr,  # (num_tokens, hc_mult*hc_mult), float32
    layer_input_ptr,  # (num_tokens, hidden_size), bfloat16
    num_tokens,
    num_tokens_bucket,
    res_stride_n,
    res_stride_i,
    res_stride_h,
    li_stride_n,
    li_stride_h,
    hidden_size,
    hc_hidden_size,
    rms_eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
    HC_MULT3: tl.constexpr,
    BLOCK_H: tl.constexpr,
    local_pid,
):
    """Fully vectorized: sqrsum + RMS norm + sigmoid + Sinkhorn + weighted sum."""
    res_base = local_pid * res_stride_n
    i_offs = tl.arange(0, 4)
    sq = 0.0
    for h_start in range(0, hidden_size, BLOCK_H):
        h_offsets = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offsets < hidden_size
        r4 = tl.load(
            residual_ptr
            + (
                res_base
                + i_offs[:, None] * res_stride_i
                + h_offsets[None, :] * res_stride_h
            ),
            mask=h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sq += tl.sum(r4 * r4)

    rms_inv = tl.rsqrt(sq / hc_hidden_size + rms_eps)

    o4 = tl.arange(0, 4)
    o16 = tl.arange(0, 16)
    go_base = local_pid * HC_MULT3
    scale_0 = tl.load(hc_scale_ptr + 0)
    scale_1 = tl.load(hc_scale_ptr + 1)
    scale_2 = tl.load(hc_scale_ptr + 2)
    pre_raw = tl.load(gemm_out_ptr + (go_base + o4)) * rms_inv * scale_0 + tl.load(
        hc_base_ptr + o4
    )
    post_raw = tl.load(
        gemm_out_ptr + ((go_base + 4) + o4)
    ) * rms_inv * scale_1 + tl.load(hc_base_ptr + (4 + o4))
    cm_raw_16 = tl.load(
        gemm_out_ptr + ((go_base + 8) + o16)
    ) * rms_inv * scale_2 + tl.load(hc_base_ptr + (8 + o16))

    _mhc_pre_hc4_epilogue(
        pre_raw,
        post_raw,
        cm_raw_16,
        residual_ptr,
        post_mix_ptr,
        comb_mix_ptr,
        layer_input_ptr,
        local_pid,
        res_base,
        res_stride_i,
        res_stride_h,
        li_stride_n,
        li_stride_h,
        hidden_size,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        BLOCK_H,
    )


@triton.jit
def mhc_pre_generic_kernel(
    gemm_out_ptr,  # (num_tokens, hc_mult3), float32
    hc_scale_ptr,  # (3,), float32
    hc_base_ptr,  # (hc_mult3,), float32
    residual_ptr,  # (num_tokens, HC, hidden_size), bfloat16
    post_mix_ptr,  # (num_tokens, HC), float32
    comb_mix_ptr,  # (num_tokens, HC*HC), float32
    layer_input_ptr,  # (num_tokens, hidden_size), bfloat16
    num_tokens,
    num_tokens_bucket,
    res_stride_n,
    res_stride_i,
    res_stride_h,
    li_stride_n,
    li_stride_h,
    hidden_size,
    hc_hidden_size,
    rms_eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
    local_pid,
):
    res_base = local_pid * res_stride_n
    go_base = local_pid * (HC * 2 + HC * HC)
    comb_base = local_pid * (HC * HC)

    sq = 0.0
    for k in tl.static_range(HC):
        head_base = res_base + k * res_stride_i
        for h_start in range(0, hidden_size, BLOCK_H):
            h_offsets = h_start + tl.arange(0, BLOCK_H)
            h_mask = h_offsets < hidden_size
            v = tl.load(
                residual_ptr + head_base + h_offsets * res_stride_h,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            sq += tl.sum(v * v)

    rms_inv = tl.rsqrt(sq / hc_hidden_size + rms_eps)

    scale_0 = tl.load(hc_scale_ptr + 0)
    scale_1 = tl.load(hc_scale_ptr + 1)
    scale_2 = tl.load(hc_scale_ptr + 2)

    for i in tl.static_range(HC):
        post_i = (
            tl.sigmoid(
                tl.load(gemm_out_ptr + go_base + HC + i) * rms_inv * scale_1
                + tl.load(hc_base_ptr + HC + i)
            )
            * hc_post_mult_value
        )
        tl.store(post_mix_ptr + local_pid * HC + i, post_i)

    cb = 2 * HC
    for i in tl.static_range(HC):
        for j in tl.static_range(HC):
            idx = i * HC + j
            v = tl.load(
                gemm_out_ptr + go_base + cb + idx
            ) * rms_inv * scale_2 + tl.load(hc_base_ptr + cb + idx)
            tl.store(comb_mix_ptr + comb_base + idx, v)

    for i in tl.static_range(HC):
        row_max = tl.load(comb_mix_ptr + comb_base + i * HC + 0)
        for j in tl.static_range(1, HC):
            row_max = tl.maximum(
                row_max, tl.load(comb_mix_ptr + comb_base + i * HC + j)
            )

        row_sum = 0.0
        for j in tl.static_range(HC):
            e = tl.exp(tl.load(comb_mix_ptr + comb_base + i * HC + j) - row_max)
            tl.store(comb_mix_ptr + comb_base + i * HC + j, e)
            row_sum += e

        inv_row_sum = 1.0 / row_sum
        for j in tl.static_range(HC):
            v = tl.load(comb_mix_ptr + comb_base + i * HC + j)
            tl.store(
                comb_mix_ptr + comb_base + i * HC + j, v * inv_row_sum + hc_sinkhorn_eps
            )

    for j in tl.static_range(HC):
        col_sum = 0.0
        for i in tl.static_range(HC):
            col_sum += tl.load(comb_mix_ptr + comb_base + i * HC + j)
        inv_col_sum = 1.0 / (col_sum + hc_sinkhorn_eps)
        for i in tl.static_range(HC):
            v = tl.load(comb_mix_ptr + comb_base + i * HC + j)
            tl.store(comb_mix_ptr + comb_base + i * HC + j, v * inv_col_sum)

    for _ in tl.static_range(sinkhorn_repeat - 1):
        for i in tl.static_range(HC):
            row_sum = 0.0
            for j in tl.static_range(HC):
                row_sum += tl.load(comb_mix_ptr + comb_base + i * HC + j)
            inv_row_sum = 1.0 / (row_sum + hc_sinkhorn_eps)
            for j in tl.static_range(HC):
                v = tl.load(comb_mix_ptr + comb_base + i * HC + j)
                tl.store(comb_mix_ptr + comb_base + i * HC + j, v * inv_row_sum)

        for j in tl.static_range(HC):
            col_sum = 0.0
            for i in tl.static_range(HC):
                col_sum += tl.load(comb_mix_ptr + comb_base + i * HC + j)
            inv_col_sum = 1.0 / (col_sum + hc_sinkhorn_eps)
            for i in tl.static_range(HC):
                v = tl.load(comb_mix_ptr + comb_base + i * HC + j)
                tl.store(comb_mix_ptr + comb_base + i * HC + j, v * inv_col_sum)

    for h_start in range(0, hidden_size, BLOCK_H):
        h_offsets = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offsets < hidden_size
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)

        for k in tl.static_range(HC):
            pre_k = (
                tl.sigmoid(
                    tl.load(gemm_out_ptr + go_base + k) * rms_inv * scale_0
                    + tl.load(hc_base_ptr + k)
                )
                + hc_pre_eps
            )
            rk = tl.load(
                residual_ptr + res_base + k * res_stride_i + h_offsets * res_stride_h,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            acc += pre_k * rk

        tl.store(
            layer_input_ptr + local_pid * li_stride_n + h_offsets * li_stride_h,
            acc.to(tl.bfloat16),
            mask=h_mask,
        )


@libentry()
@triton.jit
def launch_mhc_pre_generic_kernel(
    gemm_out_ptr,
    hc_scale_ptr,
    hc_base_ptr,
    residual_ptr,
    post_mix_ptr,
    comb_mix_ptr,
    layer_input_ptr,
    num_tokens,
    num_tokens_bucket,
    res_stride_n,
    res_stride_i,
    res_stride_h,
    li_stride_n,
    li_stride_h,
    hidden_size,
    hc_hidden_size,
    rms_eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    mhc_pre_generic_kernel(
        gemm_out_ptr,
        hc_scale_ptr,
        hc_base_ptr,
        residual_ptr,
        post_mix_ptr,
        comb_mix_ptr,
        layer_input_ptr,
        num_tokens,
        num_tokens_bucket,
        res_stride_n,
        res_stride_i,
        res_stride_h,
        li_stride_n,
        li_stride_h,
        hidden_size,
        hc_hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        HC,
        BLOCK_H,
        tl.program_id(0),
    )


@libentry()
@triton.jit
def launch_mhc_pre_fused_kernel_hc_mult_4(
    gemm_out_ptr,
    hc_scale_ptr,
    hc_base_ptr,
    residual_ptr,
    post_mix_ptr,
    comb_mix_ptr,
    layer_input_ptr,
    num_tokens,
    num_tokens_bucket,
    res_stride_n,
    res_stride_i,
    res_stride_h,
    li_stride_n,
    li_stride_h,
    hidden_size,
    hc_hidden_size,
    rms_eps: tl.constexpr,
    hc_pre_eps: tl.constexpr,
    hc_sinkhorn_eps: tl.constexpr,
    hc_post_mult_value: tl.constexpr,
    sinkhorn_repeat: tl.constexpr,
    HC_MULT3: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    mhc_pre_fused_kernel_hc_mult_4(
        gemm_out_ptr,
        hc_scale_ptr,
        hc_base_ptr,
        residual_ptr,
        post_mix_ptr,
        comb_mix_ptr,
        layer_input_ptr,
        num_tokens,
        num_tokens_bucket,
        res_stride_n,
        res_stride_i,
        res_stride_h,
        li_stride_n,
        li_stride_h,
        hidden_size,
        hc_hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        HC_MULT3,
        BLOCK_H,
        tl.program_id(0),
    )


def mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Optimized mHC pre block.

    - hc_mult == 4: specialized fused Triton kernel
    - hc_mult != 4: generic Triton kernel aligned to reference math
    """
    logger.debug("GEMS_EVAS MHC_PRE")
    assert residual.dtype == torch.bfloat16
    assert fn.dtype == torch.float32

    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    hc_mult3 = hc_mult * 2 + hc_mult * hc_mult
    hc_hidden_size = hc_mult * hidden_size

    assert fn.shape == (hc_mult3, hc_hidden_size)

    outer_shape = residual.shape[:-2]
    residual_flat = residual.reshape(-1, hc_mult, hidden_size).contiguous()
    num_tokens = residual_flat.shape[0]
    device = residual.device

    post_mix = torch.empty((num_tokens, hc_mult), dtype=torch.float32, device=device)
    comb_mix = torch.empty(
        (num_tokens, hc_mult * hc_mult), dtype=torch.float32, device=device
    )
    layer_input = torch.empty(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device=device
    )
    if num_tokens == 0:
        return (
            post_mix.view(*outer_shape, hc_mult, 1),
            comb_mix.view(*outer_shape, hc_mult, hc_mult),
            layer_input.view(*outer_shape, hidden_size),
        )

    if num_tokens <= 512:
        num_tokens_bucket = 1
    elif num_tokens <= 1024:
        num_tokens_bucket = 2
    elif num_tokens <= 2048:
        num_tokens_bucket = 3
    elif num_tokens <= 4096:
        num_tokens_bucket = 4
    else:
        num_tokens_bucket = 5

    # ── Step 1 + Step 2 ──
    fn_bf16, fn_bf16_t = _get_fn_bf16_pair_cached(fn)
    hc_scale = prepare_shared_readonly(hc_scale, name="hc_scale")
    hc_base = prepare_shared_readonly(hc_base, name="hc_base")
    block_h = min(1024, max(16, triton.next_power_of_2(hidden_size)))
    if hc_mult == 4 and num_tokens <= 64:
        fn_bf16 = prepare_shared_readonly(fn_bf16, name="fn_bf16")
        block_h_gemv = min(256, max(16, triton.next_power_of_2(hidden_size)))
        _mhc_pre_fused_gemv_hc4_kernel[(num_tokens,)](
            fn_bf16,
            hc_scale,
            hc_base,
            residual_flat,
            post_mix,
            comb_mix,
            layer_input,
            residual_flat.stride(0),
            residual_flat.stride(1),
            residual_flat.stride(2),
            layer_input.stride(0),
            layer_input.stride(1),
            hidden_size,
            hc_hidden_size,
            rms_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
            hc_sinkhorn_eps=hc_sinkhorn_eps,
            hc_post_mult_value=hc_post_mult_value,
            sinkhorn_repeat=sinkhorn_repeat,
            BLOCK_H_GEMV=block_h_gemv,
            BLOCK_H_OUT=block_h,
            num_warps=1,
            num_stages=1,
        )
    else:
        x_flat = residual_flat.reshape(num_tokens, hc_hidden_size)
        fn_bf16_t = prepare_shared_readonly(fn_bf16_t, name="fn_bf16_t")
        gemm_out = torch.empty(
            (num_tokens, hc_mult3), dtype=torch.float32, device=device
        )
        block_m, block_n = 16, 32
        _mhc_pre_gemm_kernel[
            (triton.cdiv(num_tokens, block_m), triton.cdiv(hc_mult3, block_n))
        ](
            x_flat,
            fn_bf16_t,
            gemm_out,
            num_tokens,
            hc_mult3,
            hc_hidden_size,
            x_flat.stride(0),
            x_flat.stride(1),
            fn_bf16_t.stride(0),
            fn_bf16_t.stride(1),
            gemm_out.stride(0),
            gemm_out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=64,
            ROUND_TO_BF16=hc_mult != 4,
            num_warps=1,
            num_stages=1,
        )
        if hc_mult == 4:
            launch_mhc_pre_fused_kernel_hc_mult_4[(num_tokens,)](
                gemm_out,
                hc_scale,
                hc_base,
                residual_flat,
                post_mix,
                comb_mix,
                layer_input,
                num_tokens,
                num_tokens_bucket,
                residual_flat.stride(0),
                residual_flat.stride(1),
                residual_flat.stride(2),
                layer_input.stride(0),
                layer_input.stride(1),
                hidden_size,
                hc_hidden_size,
                rms_eps=rms_eps,
                hc_pre_eps=hc_pre_eps,
                hc_sinkhorn_eps=hc_sinkhorn_eps,
                hc_post_mult_value=hc_post_mult_value,
                sinkhorn_repeat=sinkhorn_repeat,
                HC_MULT3=hc_mult3,
                BLOCK_H=block_h,
                num_warps=1,
                num_stages=1,
            )
        else:
            launch_mhc_pre_generic_kernel[(num_tokens,)](
                gemm_out,
                hc_scale,
                hc_base,
                residual_flat,
                post_mix,
                comb_mix,
                layer_input,
                num_tokens,
                num_tokens_bucket,
                residual_flat.stride(0),
                residual_flat.stride(1),
                residual_flat.stride(2),
                layer_input.stride(0),
                layer_input.stride(1),
                hidden_size,
                hc_hidden_size,
                rms_eps=rms_eps,
                hc_pre_eps=hc_pre_eps,
                hc_sinkhorn_eps=hc_sinkhorn_eps,
                hc_post_mult_value=hc_post_mult_value,
                sinkhorn_repeat=sinkhorn_repeat,
                HC=hc_mult,
                BLOCK_H=block_h,
                num_warps=1,
                num_stages=1,
            )

    post_mix = post_mix.view(*outer_shape, hc_mult, 1)
    comb_mix = comb_mix.view(*outer_shape, hc_mult, hc_mult)
    layer_input = layer_input.view(*outer_shape, hidden_size)

    return post_mix, comb_mix, layer_input


# ───────────────────────── Reference implementations ─────────────────────────


def sinkhorn_normalize_ref(x: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    x = x.softmax(-1) + eps
    x = x / (x.sum(-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        x = x / (x.sum(-1, keepdim=True) + eps)
        x = x / (x.sum(-2, keepdim=True) + eps)
    return x


def mhc_pre_ref(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PyTorch reference."""
    hc_mult = residual.shape[-2]
    residual_flat = residual.flatten(-2, -1).float()
    sqrsum = residual_flat.square().sum(-1)
    mixes = (
        residual_flat @ fn.T * (sqrsum.unsqueeze(-1) / fn.shape[-1] + rms_eps).rsqrt()
    )
    hc_scale_expanded = torch.cat(  # allow-torch-compute
        [
            hc_scale[0].expand(hc_mult),
            hc_scale[1].expand(hc_mult),
            hc_scale[2].expand(hc_mult * hc_mult),
        ]
    )
    mixes = mixes * hc_scale_expanded + hc_base
    pre_mix = mixes[:, :hc_mult].sigmoid().unsqueeze(-1) + hc_pre_eps
    post_mix = (
        mixes[:, hc_mult : 2 * hc_mult].sigmoid() * hc_post_mult_value
    ).unsqueeze(-1)
    res_mix = mixes[:, 2 * hc_mult :].view(-1, hc_mult, hc_mult)
    res_mix = sinkhorn_normalize_ref(
        res_mix, repeat=sinkhorn_repeat, eps=hc_sinkhorn_eps
    )
    layer_input = (residual * pre_mix).sum(-2).bfloat16()
    return post_mix, res_mix, layer_input
