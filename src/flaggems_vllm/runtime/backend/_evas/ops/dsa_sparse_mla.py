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

"""EVAS sparse MLA kernels for the direct DSA interface.

Uses a two-stage zero-GATHER_MD pipeline (pure 1D line_copy row gather into
compact dense buffers followed by dense 2D-DMA FP32-accumulated attention)
while keeping the legacy single-kernel ``triton_sparse_mla_fwd`` symbol
available for direct callers and oversized fallback shapes.
"""
import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import is_double_die_enabled
from flag_gems.runtime.backend._evas.utils.entry import libentry

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _gather_dsa_kv_kernel(
    kv_ptr,
    indices_ptr,
    kv_nope_ptr,
    kv_rope_ptr,
    stride_kvb,
    stride_kvg,
    stride_kvn,
    stride_tb,
    stride_tg,
    stride_tm,
    stride_tt,
    stride_dnb,
    stride_dnsq,
    stride_dng,
    stride_drb,
    stride_drsq,
    stride_drg,
    SKV,
    K,
    D: tl.constexpr,
    TD: tl.constexpr,
    DP: tl.constexpr,
    TDP: tl.constexpr,
    VG: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    """Gather selected KV rows with scalar indices + pure 1D line_copy DMA."""
    t_base = tl.program_id(0) * TOKENS_PER_PROG
    i_sq = tl.program_id(1)
    i_bg = tl.program_id(2)
    if VG == 1:
        i_b = i_bg
        i_g = 0
    else:
        i_b = i_bg // VG
        i_g = i_bg % VG

    kv_base = kv_ptr + i_b * stride_kvb + i_g * stride_kvg
    idx_base = indices_ptr + i_b * stride_tb + i_sq * stride_tm + i_g * stride_tg
    dn_base = kv_nope_ptr + i_b * stride_dnb + i_sq * stride_dnsq + i_g * stride_dng
    if TD > 0:
        dr_base = kv_rope_ptr + i_b * stride_drb + i_sq * stride_drsq + i_g * stride_drg

    offs_d = tl.arange(0, DP)
    mask_d = offs_d < D
    zero_d = tl.zeros((DP,), dtype=kv_ptr.dtype.element_ty)
    if TD > 0:
        offs_td = tl.arange(0, TDP)
        mask_td = offs_td < TD
        zero_td = tl.zeros((TDP,), dtype=kv_ptr.dtype.element_ty)

    max_col = i_sq if IS_CAUSAL else SKV - 1
    for k in range(TOKENS_PER_PROG):
        t = t_base + k
        if t < K:
            kv_id = tl.load(idx_base + t * stride_tt)
            is_valid = (kv_id >= 0).to(tl.int32) + (kv_id <= max_col).to(tl.int32) + (
                kv_id < SKV
            ).to(tl.int32) == 3
            dst_n = dn_base + t * DP
            if is_valid:
                src = kv_base + kv_id * stride_kvn
                vals_n = tl.load(src + offs_d, mask=mask_d, other=0.0)
                tl.store(dst_n + offs_d, vals_n)
                if TD > 0:
                    vals_r = tl.load(src + D + offs_td, mask=mask_td, other=0.0)
                    tl.store(dr_base + t * TDP + offs_td, vals_r)
            else:
                tl.store(dst_n + offs_d, zero_d)
                if TD > 0:
                    tl.store(dr_base + t * TDP + offs_td, zero_td)


@libentry()
@triton.jit
def _dense_dsa_mla_fwd_kernel(
    q,
    kv_nope,
    kv_rope,
    indices,
    sm_scale: tl.constexpr,
    output,
    lse,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_dnb,
    stride_dnsq,
    stride_dng,
    stride_drb,
    stride_drsq,
    stride_drg,
    stride_tb,
    stride_tg,
    stride_tm,
    stride_tt,
    stride_ob,
    stride_oh,
    stride_om,
    stride_lb,
    stride_lh,
    stride_lm,
    SKV,
    K,
    D: tl.constexpr,
    TD: tl.constexpr,
    DP: tl.constexpr,
    TDP: tl.constexpr,
    G: tl.constexpr,
    NH: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
    SPLIT_D: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    """Dense 2D-DMA sparse MLA forward over pre-gathered KV (GATHER_MD = 0)."""
    i_gbh = tl.program_id(0)
    i_sq = tl.program_id(1)
    i_b = tl.program_id(2)
    if NH == 1:
        i_g = i_gbh
        i_bh = 0
    else:
        i_g = i_gbh // NH
        i_bh = i_gbh % NH

    q_base = q + i_b * stride_qb + i_sq * stride_qm + i_gbh * (BH * stride_qh)
    dn_base = kv_nope + i_b * stride_dnb + i_sq * stride_dnsq + i_g * stride_dng
    if TD > 0:
        dr_base = kv_rope + i_b * stride_drb + i_sq * stride_drsq + i_g * stride_drg
    t_base = indices + i_b * stride_tb + i_sq * stride_tm + i_g * stride_tg
    o_base = output + i_b * stride_ob + i_sq * stride_om + i_gbh * (BH * stride_oh)
    l_base = lse + i_b * stride_lb + i_sq * stride_lm + i_gbh * (BH * stride_lh)

    offs_h = tl.arange(0, BH)
    mask_h = i_bh * BH + offs_h < G
    offs_t = tl.arange(0, BK)

    BDP: tl.constexpr = DP // 2 if SPLIT_D else DP
    offs_d = tl.arange(0, BDP)

    if SPLIT_D:
        q_ptr0 = q_base + offs_h[:, None] * stride_qh + offs_d[None, :]
        q_blk0 = tl.load(
            q_ptr0, mask=mask_h[:, None] & (offs_d[None, :] < D), other=0.0
        )
        q_blk1 = tl.load(
            q_ptr0 + BDP,
            mask=mask_h[:, None] & ((BDP + offs_d[None, :]) < D),
            other=0.0,
        )
        acc0 = tl.zeros([BH, BDP], dtype=tl.float32)
        acc1 = tl.zeros([BH, BDP], dtype=tl.float32)
    else:
        q_ptr = q_base + offs_h[:, None] * stride_qh + offs_d[None, :]
        q_blk = tl.load(q_ptr, mask=mask_h[:, None] & (offs_d[None, :] < D), other=0.0)
        acc = tl.zeros([BH, DP], dtype=tl.float32)

    if TD > 0:
        offs_td = tl.arange(0, TDP)
        mask_td = offs_td < TD
        tq_ptr = q_base + D + offs_h[:, None] * stride_qh + offs_td[None, :]
        tq_blk = tl.load(tq_ptr, mask=mask_h[:, None] & mask_td[None, :], other=0.0)

    max_log = tl.full([BH], float("-inf"), dtype=tl.float32)
    sum_exp = tl.full([BH], 1.0, dtype=tl.float32)
    log_scale: tl.constexpr = sm_scale * 1.44269504
    max_col = i_sq if IS_CAUSAL else SKV - 1
    q_dtype = q.dtype.element_ty

    for ck in range(0, K, BK):
        t_idx = ck + offs_t
        t_msk = t_idx < K
        kv_ids = tl.load(t_base + t_idx * stride_tt, mask=t_msk, other=-1)
        mask_ids = t_msk & (kv_ids >= 0) & (kv_ids <= max_col) & (kv_ids < SKV)
        has_keys = tl.broadcast_to(
            tl.max(mask_ids.to(tl.int32), axis=0, keep_dims=True) != 0, (BH,)
        )

        if SPLIT_D:
            kv_p0 = dn_base + t_idx[:, None] * DP + offs_d[None, :]
            kv_b0 = tl.load(kv_p0, mask=t_msk[:, None], other=0.0)
            kv_b1 = tl.load(kv_p0 + BDP, mask=t_msk[:, None], other=0.0)
            qk = tl.dot(q_blk0, tl.trans(kv_b0), out_dtype=tl.float32)
            qk = tl.dot(q_blk1, tl.trans(kv_b1), qk, out_dtype=tl.float32)
        else:
            kv_p = dn_base + t_idx[:, None] * DP + offs_d[None, :]
            kv_b = tl.load(kv_p, mask=t_msk[:, None], other=0.0)
            qk = tl.dot(q_blk, tl.trans(kv_b), out_dtype=tl.float32)

        if TD > 0:
            tkv_p = dr_base + t_idx[:, None] * TDP + offs_td[None, :]
            tkv_b = tl.load(tkv_p, mask=t_msk[:, None], other=0.0)
            qk = tl.dot(tq_blk, tl.trans(tkv_b), qk, out_dtype=tl.float32)

        qk = qk * log_scale
        qk = tl.where(mask_ids[None, :], qk, float("-inf"))
        new_max = tl.where(has_keys, tl.maximum(max_log, tl.max(qk, axis=1)), max_log)
        exp_qk = tl.where(mask_ids[None, :], tl.math.exp2(qk - new_max[:, None]), 0.0)
        sum_qk = tl.sum(exp_qk, axis=1)
        alpha = tl.where(has_keys, tl.math.exp2(max_log - new_max), 1.0)
        sum_exp = sum_exp * alpha + sum_qk
        p = exp_qk.to(q_dtype)
        if SPLIT_D:
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc0 = tl.dot(p, kv_b0, acc0, out_dtype=tl.float32)
            acc1 = tl.dot(p, kv_b1, acc1, out_dtype=tl.float32)
        else:
            acc = acc * alpha[:, None]
            acc = tl.dot(p, kv_b, acc, out_dtype=tl.float32)
        max_log = new_max

    inv_sum = 1.0 / sum_exp[:, None]
    if SPLIT_D:
        o_ptr0 = o_base + offs_h[:, None] * stride_oh + offs_d[None, :]
        tl.store(
            o_ptr0,
            (acc0 * inv_sum).to(output.dtype.element_ty),
            mask=mask_h[:, None] & (offs_d[None, :] < D),
        )
        tl.store(
            o_ptr0 + BDP,
            (acc1 * inv_sum).to(output.dtype.element_ty),
            mask=mask_h[:, None] & ((BDP + offs_d[None, :]) < D),
        )
    else:
        o_ptr = o_base + offs_h[:, None] * stride_oh + offs_d[None, :]
        tl.store(
            o_ptr,
            (acc * inv_sum).to(output.dtype.element_ty),
            mask=mask_h[:, None] & (offs_d[None, :] < D),
        )
    fin_log = max_log + tl.math.log2(sum_exp)
    tl.store(l_base + offs_h * stride_lh, fin_log.to(lse.dtype.element_ty), mask=mask_h)


def triton_sparse_mla_fwd_evas(q, kv, indices, sm_scale, d_v=512, is_causal=True):
    """EVAS two-stage zero-GATHER_MD sparse MLA forward entry."""
    logger.debug("GEMS_EVAS TRITON_SPARSE_MLA_FWD_EVAS")
    B, SQ, H, DT = q.shape
    _, SKV, VG, _ = kv.shape
    D = d_v
    TD = DT - D
    DP = triton.next_power_of_2(D)
    TDP = triton.next_power_of_2(TD) if TD > 0 else 1
    K = indices.shape[-1]
    G = H // VG
    BH = max(16, min(64, triton.next_power_of_2(G)))
    NH = triton.cdiv(G, BH)
    BK = 64 if K >= 64 else 32

    dual = q.device.type == "lpu" and is_double_die_enabled()
    split_dim = (0 if B > 1 else (1 if SQ > 1 else None)) if dual else None

    def _alloc(shape, dtype):
        if dual:
            return torch.ops.lpu.empty_with_format(
                list(shape),
                dtype=dtype,
                device=q.device,
                split_dim=split_dim,
                die_affinity=None if split_dim is not None else 0,
            )
        return torch.empty(shape, dtype=dtype, device=q.device)

    dense_bytes = B * SQ * VG * K * (DP + (TDP if TD > 0 else 0)) * kv.element_size()
    if (
        dense_bytes > 256 * 1024 * 1024
        or K == 0
        or kv.stride(-1) != 1
        or q.stride(-1) != 1
    ):
        output = torch.zeros((B, SQ, H, D), device=q.device, dtype=q.dtype)
        lse = torch.full((B, SQ, H), float("-inf"), device=q.device, dtype=q.dtype)
        if K == 0:
            return output, lse
        grid = (B, SQ, VG * NH)
        with torch_device_fn.device(q.device):
            triton_sparse_mla_fwd[grid](
                q,
                kv,
                indices,
                sm_scale,
                output,
                lse,
                q.stride(0),
                q.stride(2),
                q.stride(1),
                q.stride(3),
                kv.stride(0),
                kv.stride(2),
                kv.stride(1),
                kv.stride(3),
                indices.stride(0),
                indices.stride(2),
                indices.stride(1),
                indices.stride(3),
                output.stride(0),
                output.stride(2),
                output.stride(1),
                output.stride(3),
                lse.stride(0),
                lse.stride(2),
                lse.stride(1),
                SQ,
                K,
                D,
                TD,
                DP,
                TDP,
                G,
                32,
                BH,
                is_causal,
                num_warps=1,
                num_stages=1,
            )
        return output, lse

    kv_nope = _alloc((B, SQ, VG, K, DP), kv.dtype)
    kv_rope = _alloc((B, SQ, VG, K, TDP), kv.dtype) if TD > 0 else kv_nope
    output = _alloc((B, SQ, H, D), q.dtype)
    lse = _alloc((B, SQ, H), q.dtype)

    tokens_per_prog = 32 if K >= 128 else (16 if K >= 32 else max(1, K))
    with torch_device_fn.device(q.device):
        _gather_dsa_kv_kernel[(triton.cdiv(K, tokens_per_prog), SQ, B * VG)](
            kv,
            indices,
            kv_nope,
            kv_rope,
            kv.stride(0),
            kv.stride(2),
            kv.stride(1),
            indices.stride(0),
            indices.stride(2),
            indices.stride(1),
            indices.stride(3),
            kv_nope.stride(0),
            kv_nope.stride(1),
            kv_nope.stride(2),
            kv_rope.stride(0),
            kv_rope.stride(1),
            kv_rope.stride(2),
            SKV,
            K,
            D=D,
            TD=TD,
            DP=DP,
            TDP=TDP,
            VG=VG,
            TOKENS_PER_PROG=tokens_per_prog,
            IS_CAUSAL=is_causal,
            num_warps=1,
            num_stages=1,
        )
        _dense_dsa_mla_fwd_kernel[(VG * NH, SQ, B)](
            q,
            kv_nope,
            kv_rope,
            indices,
            sm_scale,
            output,
            lse,
            q.stride(0),
            q.stride(2),
            q.stride(1),
            kv_nope.stride(0),
            kv_nope.stride(1),
            kv_nope.stride(2),
            kv_rope.stride(0),
            kv_rope.stride(1),
            kv_rope.stride(2),
            indices.stride(0),
            indices.stride(2),
            indices.stride(1),
            indices.stride(3),
            output.stride(0),
            output.stride(2),
            output.stride(1),
            lse.stride(0),
            lse.stride(2),
            lse.stride(1),
            SKV,
            K,
            D=D,
            TD=TD,
            DP=DP,
            TDP=TDP,
            G=G,
            NH=NH,
            BK=BK,
            BH=BH,
            SPLIT_D=(DP == 512),
            IS_CAUSAL=is_causal,
            num_warps=1,
            num_stages=1,
        )
    return output, lse


@libentry()
@triton.jit
def triton_sparse_mla_fwd(
    q,
    kv,
    indices,
    sm_scale: tl.constexpr,
    output,
    lse,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kvb,
    stride_kvg,
    stride_kvn,
    stride_kvd,
    stride_tb,
    stride_tg,
    stride_tm,
    stride_tt,
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    stride_lb,
    stride_lh,
    stride_lm,
    SQ: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    DP: tl.constexpr,
    TDP: tl.constexpr,
    G: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
    is_causal: tl.constexpr,
):
    (i_b, i_sq, i_gbh) = (tl.program_id(0), tl.program_id(1), tl.program_id(2))
    NH = tl.cdiv(G, BH)
    (i_g, i_bh) = (i_gbh // NH, i_gbh % NH)
    q_base = q + i_b * stride_qb + i_sq * stride_qm + i_gbh * (BH * stride_qh)
    tq_base = q_base + D * stride_qd
    kv_base = kv + i_b * stride_kvb + i_g * stride_kvg
    tkv_base = kv_base + D * stride_kvd
    t_base = indices + i_b * stride_tb + i_sq * stride_tm + i_g * stride_tg
    o_base = output + i_b * stride_ob + i_sq * stride_om + i_gbh * (BH * stride_oh)
    l_base = lse + i_b * stride_lb + i_sq * stride_lm + i_gbh * (BH * stride_lh)
    offs_h = tl.arange(0, BH)
    offs_d = tl.arange(0, DP)
    offs_td = tl.arange(0, TDP)
    offs_od = tl.arange(0, DP)
    offs_t = tl.arange(0, BK)
    mask_h = i_bh * BH + offs_h < G
    mask_d = offs_d < D
    mask_td = offs_td < TD
    mask_od = mask_d
    q_ptr = q_base + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q_msk = mask_h[:, None] & mask_d[None, :]
    q_blk = tl.load(q_ptr, q_msk, other=0.0)
    tq_ptr = tq_base + offs_h[:, None] * stride_qh + offs_td[None, :] * stride_qd
    tq_msk = mask_h[:, None] & mask_td[None, :]
    tq_blk = tl.load(tq_ptr, tq_msk, other=0.0)
    max_log = tl.full([BH], float("-inf"), dtype=tl.float32)
    sum_exp = tl.full([BH], 1.0, dtype=tl.float32)
    acc = tl.zeros([BH, DP], dtype=tl.float32)
    log_scale: tl.constexpr = sm_scale * 1.44269504
    max_col = i_sq if is_causal else SQ - 1
    NK = tl.cdiv(K, BK)
    for ck in range(NK):
        t_idx = BK * ck + offs_t
        t_msk = t_idx < K
        t_ptr = t_base + t_idx * stride_tt
        kv_ids = tl.load(t_ptr, t_msk, other=-1)
        mask_ids = (kv_ids <= max_col) & (kv_ids >= 0)
        has_keys = tl.broadcast_to(
            tl.max(mask_ids.to(tl.int32), axis=0, keep_dims=True) != 0, (BH,)
        )
        kv_ids = tl.where(mask_ids, kv_ids, 0)
        # Row-major [BK, DP] and [BK, TDP] gathers keep head-dim contiguous for vector DMA.
        kv_ptr = kv_base + kv_ids[:, None] * stride_kvn + offs_d[None, :] * stride_kvd
        kv_msk = mask_ids[:, None] & mask_d[None, :]
        kv_blk = tl.load(kv_ptr, kv_msk, other=0.0)
        tkv_ptr = (
            tkv_base + kv_ids[:, None] * stride_kvn + offs_td[None, :] * stride_kvd
        )
        tkv_msk = mask_ids[:, None] & mask_td[None, :]
        tkv_blk = tl.load(tkv_ptr, tkv_msk, other=0.0)
        qk = tl.dot(q_blk, tl.trans(kv_blk), out_dtype=tl.float32)
        qk = tl.dot(tq_blk, tl.trans(tkv_blk), qk, out_dtype=tl.float32) * log_scale
        qk = tl.where(mask_ids[None, :], qk, float("-inf"))
        new_max = tl.where(has_keys, tl.maximum(max_log, tl.max(qk, axis=1)), max_log)
        exp_qk = tl.where(
            mask_ids[None, :],
            tl.math.exp2(qk - new_max[:, None]),
            0.0,
        )
        sum_qk = tl.sum(exp_qk, axis=1)
        alpha = tl.where(
            has_keys,
            tl.math.exp2(max_log - new_max),
            1.0,
        )
        sum_exp = sum_exp * alpha + sum_qk
        acc = acc * alpha[:, None]
        acc = tl.dot(exp_qk.to(q_blk.dtype), kv_blk, acc, out_dtype=tl.float32)
        max_log = new_max
    out_vals = acc / sum_exp[:, None]
    o_ptr = o_base + offs_h[:, None] * stride_oh + offs_od[None, :] * stride_od
    o_msk = mask_h[:, None] & mask_od[None, :]
    tl.store(o_ptr, out_vals.to(output.dtype.element_ty), o_msk)
    fin_log = max_log + tl.math.log2(sum_exp)
    l_ptr = l_base + offs_h * stride_lh
    l_msk = mask_h
    tl.store(l_ptr, fin_log.to(lse.dtype.element_ty), l_msk)


def triton_sparse_mla_fwd_interface(
    q,
    kv,
    indices,
    sm_scale=None,
    return_p_sum: bool = False,
    d_v=512,
    is_causal=True,
):
    logger.debug("GEMS_EVAS TRITON_SPARSE_MLA_FWD_INTERFACE")
    assert return_p_sum is False, "This kernel file is for fwd only"
    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5
    return triton_sparse_mla_fwd_evas(
        q, kv, indices, sm_scale=sm_scale, d_v=d_v, is_causal=is_causal
    )


def _install_dsa_sparse_mla_override():
    try:
        import importlib

        _mod = importlib.import_module("flaggems_vllm.ops.DSA.sparse_mla")
    except Exception:
        return
    if (
        getattr(_mod, "triton_sparse_mla_fwd_interface", None)
        is not triton_sparse_mla_fwd_interface
    ):
        setattr(
            _mod, "triton_sparse_mla_fwd_interface", triton_sparse_mla_fwd_interface
        )


_install_dsa_sparse_mla_override()
