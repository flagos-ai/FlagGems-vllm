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

from __future__ import annotations

import logging
from collections import OrderedDict
from functools import lru_cache
from threading import Lock

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.FLA.fused_sigmoid_gating_delta_rule_update import (
    _resolve_launch_plan,
    _tensor_meta,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_MAX_INT32 = 0x7FFFFFFF
_MAX_GRID_YZ = 65535
_I32_MIN = -(2**31)
_I32_MAX = 2**31 - 1
DECODE_CACHE_SIZE = 256
decode_launch_cache: OrderedDict[tuple, object] = OrderedDict()
decode_launch_lock = Lock()
_COMPILATION_KNOBS = getattr(getattr(triton, "knobs", None), "compilation", None)


def _musa_ptr_key(ptrs: tuple[int, ...]) -> tuple[int, tuple[int, ...] | None]:
    align = 0
    seen: dict[int, int] = {}
    has_alias = False
    for idx, p in enumerate(ptrs):
        if (p & 15) == 0:
            align |= 1 << idx
        if p:
            if p in seen:
                has_alias = True
            else:
                seen[p] = idx
    if not has_alias:
        return align, None
    first: dict[int, int] = {}
    return align, tuple(
        first.setdefault(p, idx) if p else idx for idx, p in enumerate(ptrs)
    )


@triton.jit(do_not_specialize=["N", "T", "pool", "indices_width"])
def _mthreads_gdn_update_kernel(
    A_log,
    a,
    b,
    dt_bias,
    q,
    k,
    v,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    N: tl.int64,
    T: tl.int64,
    pool: tl.int64,
    indices_width: tl.int64,
    META: tl.constexpr,
):
    H: tl.constexpr = META[0]
    HV: tl.constexpr = META[1]
    K: tl.constexpr = META[2]
    V: tl.constexpr = META[3]
    BK: tl.constexpr = META[4]
    BV: tl.constexpr = META[5]
    sq0: tl.constexpr = META[6]
    sq1: tl.constexpr = META[7]
    sq2: tl.constexpr = META[8]
    sq3: tl.constexpr = META[9]
    sk0: tl.constexpr = META[10]
    sk1: tl.constexpr = META[11]
    sk2: tl.constexpr = META[12]
    sk3: tl.constexpr = META[13]
    sv0: tl.constexpr = META[14]
    sv1: tl.constexpr = META[15]
    sv2: tl.constexpr = META[16]
    sv3: tl.constexpr = META[17]
    sa0: tl.constexpr = META[18]
    sa1: tl.constexpr = META[19]
    sa2: tl.constexpr = META[20]
    sa3: tl.constexpr = META[21]
    sb0: tl.constexpr = META[22]
    sb1: tl.constexpr = META[23]
    sb2: tl.constexpr = META[24]
    sA0: tl.constexpr = META[25]
    sdt0: tl.constexpr = META[26]
    sdt1: tl.constexpr = META[27]
    ss0: tl.constexpr = META[28]
    ss1: tl.constexpr = META[29]
    ss2: tl.constexpr = META[30]
    ss3: tl.constexpr = META[31]
    stride_cu: tl.constexpr = META[32]
    stride_indices_seq: tl.constexpr = META[33]
    stride_indices_tok: tl.constexpr = META[34]
    stride_accepted: tl.constexpr = META[35]
    beta: tl.constexpr = META[36]
    inv_beta: tl.constexpr = META[37]
    threshold: tl.constexpr = META[38]
    scale: tl.constexpr = META[39]
    USE_INITIAL_STATE: tl.constexpr = META[40]
    INPLACE_FINAL_STATE: tl.constexpr = META[41]
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr = META[42]
    IS_VARLEN: tl.constexpr = META[43]
    IS_CONTINUOUS_BATCHING: tl.constexpr = META[44]
    IS_STATE_TABLE: tl.constexpr = META[45]
    IS_SPEC_DECODING: tl.constexpr = META[46]
    IS_KDA: tl.constexpr = META[47]
    UNIT_BETA: tl.constexpr = META[48]
    TOKEN_MAJOR_UNINDEXED_H0: tl.constexpr = META[49]
    GRID_3D: tl.constexpr = META[50]
    GRID_I32: tl.constexpr = META[51]
    DENSE_KV: tl.constexpr = META[52]

    nv: tl.constexpr = (V + BV - 1) // BV
    STATE_SUB_I32: tl.constexpr = (HV * ss1 + V * ss2 + K * ss3) <= 0x7FFFFFFF
    if GRID_3D:
        i_v32 = tl.program_id(0)
        i_hv32 = tl.program_id(1)
        i_h32 = i_hv32 // (HV // H)
        i_n = tl.program_id(2).to(tl.int64)
    elif GRID_I32:
        pid32 = tl.program_id(0)
        i_v32 = pid32 % nv
        i_nh32 = pid32 // nv
        i_n = (i_nh32 // HV).to(tl.int64)
        i_hv32 = i_nh32 % HV
        i_h32 = i_hv32 // (HV // H)
    else:
        pid = tl.program_id(0).to(tl.int64)
        i_v32 = (pid % nv).to(tl.int32)
        i_nh = pid // nv
        i_n = i_nh // HV
        i_hv32 = (i_nh % HV).to(tl.int32)
        i_h32 = i_hv32 // (HV // H)
    i_hv = i_hv32.to(tl.int64)
    i_h = i_h32.to(tl.int64)

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n * stride_cu).to(tl.int64)
        eos = tl.load(cu_seqlens + (i_n + 1) * stride_cu).to(tl.int64)
        seq_len = eos - bos
        batch = tl.zeros([], dtype=tl.int64)
        tok0 = bos
        global_tok0 = bos
    else:
        seq_len = T
        batch = i_n
        tok0 = tl.zeros([], dtype=tl.int64)
        global_tok0 = i_n * T

    if seq_len <= 0:
        return

    if BK >= 8 and DENSE_KV:
        o_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    else:
        o_k = tl.arange(0, BK)
    if BV >= 8 and DENSE_KV:
        offs_v = tl.max_contiguous(tl.multiple_of(tl.arange(0, BV), BV), BV)
    else:
        offs_v = tl.arange(0, BV)
    o_v = i_v32 * BV + offs_v
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    base_o = o + (global_tok0 * HV + i_hv) * V
    final_state_stride: tl.constexpr = HV * V * K

    state_idx = i_n
    valid = True
    if IS_CONTINUOUS_BATCHING:
        if IS_SPEC_DECODING:
            init_col = (
                tl.load(num_accepted_tokens + i_n * stride_accepted).to(tl.int64) - 1
            )
            col_ok = (init_col >= 0) & (init_col < indices_width)
            state_idx = tl.load(
                ssm_state_indices
                + i_n * stride_indices_seq
                + init_col * stride_indices_tok,
                mask=col_ok,
                other=0,
            ).to(tl.int64)
            valid = col_ok & (state_idx > 0) & (state_idx < pool)
        else:
            state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(
                tl.int64
            )
            valid = (state_idx > 0) & (state_idx < pool)
    elif TOKEN_MAJOR_UNINDEXED_H0:
        state_idx = global_tok0

    if not valid:
        zero_o = tl.zeros([BV], dtype=o.dtype.element_ty)
        for i_t in range(0, seq_len):
            if DENSE_KV:
                tl.store(base_o + o_v, zero_o)
            else:
                tl.store(base_o + o_v, zero_o, mask=mask_v)
            if not INPLACE_FINAL_STATE:
                zero_h = tl.zeros([BV, BK], dtype=ht.dtype.element_ty)
                p_ht_zero = (
                    ht
                    + (global_tok0 + i_t) * final_state_stride
                    + i_hv * (V * K)
                    + (o_v[:, None] * K + o_k[None, :])
                )
                if DENSE_KV:
                    tl.store(p_ht_zero, zero_h)
                else:
                    tl.store(p_ht_zero, zero_h, mask=mask_h)
            base_o += HV * V
        return

    head_state_off = (i_hv32 * ss1) if STATE_SUB_I32 else (i_hv * ss1)
    if USE_INITIAL_STATE:
        if STATE_SUB_I32:
            tile_off0 = (
                (o_v[:, None] * ss2 + o_k[None, :])
                if ss3 == 1
                else (o_v[:, None] * ss2 + o_k[None, :] * ss3)
            )
        else:
            tile_off0 = (
                o_v.to(tl.int64)[:, None] * ss2 + o_k.to(tl.int64)[None, :] * ss3
            )
        p_h0 = h0 + state_idx * ss0 + head_state_off + tile_off0
        if DENSE_KV:
            b_h = tl.load(p_h0).to(tl.float32)
        else:
            b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)
    else:
        b_h = tl.zeros([BV, BK], dtype=tl.float32)

    neg_A = -tl.exp(tl.load(A_log + i_hv * sA0).to(tl.float32))
    if not IS_KDA:
        dt_bias_val = tl.load(dt_bias + i_hv * sdt0).to(tl.float32)
    else:
        dt_bias_val = tl.load(
            dt_bias + i_hv * sdt0 + o_k.to(tl.int64) * sdt1, mask=mask_k, other=0.0
        ).to(tl.float32)

    base_q = q + batch * sq0 + tok0 * sq1 + i_h * sq2
    base_k = k + batch * sk0 + tok0 * sk1 + i_h * sk2
    base_v = v + batch * sv0 + tok0 * sv1 + i_hv * sv2
    p_b = b + batch * sb0 + tok0 * sb1 + i_hv * sb2
    base_a = a + batch * sa0 + tok0 * sa1 + i_hv * sa2

    for i_t in range(0, seq_len):
        q_off = o_k if sq3 == 1 else o_k.to(tl.int64) * sq3
        k_off = o_k if sk3 == 1 else o_k.to(tl.int64) * sk3
        v_off = o_v if sv3 == 1 else o_v.to(tl.int64) * sv3
        if DENSE_KV:
            b_q = tl.load(base_q + q_off).to(tl.float32)
            b_k = tl.load(base_k + k_off).to(tl.float32)
            b_v = tl.load(base_v + v_off).to(tl.float32)
        else:
            b_q = tl.load(base_q + q_off, mask=mask_k, other=0.0).to(tl.float32)
            b_k = tl.load(base_k + k_off, mask=mask_k, other=0.0).to(tl.float32)
            b_v = tl.load(base_v + v_off, mask=mask_v, other=0.0).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)

        if not IS_KDA:
            a_val = tl.load(base_a).to(tl.float32)
        else:
            a_off = o_k if sa3 == 1 else o_k.to(tl.int64) * sa3
            a_val = tl.load(base_a + a_off, mask=mask_k, other=0.0).to(tl.float32)

        x = a_val + dt_bias_val
        if UNIT_BETA:
            xc = tl.minimum(x, threshold)
            m_sp = tl.maximum(xc, 0.0)
            sp_val = m_sp + tl.log(tl.exp(-m_sp) + tl.exp(xc - m_sp))
            softplus_x = tl.where(x <= threshold, sp_val, x)
        else:
            bx = beta * x
            bxc = tl.minimum(bx, threshold)
            m_sp = tl.maximum(bxc, 0.0)
            sp_val = inv_beta * (m_sp + tl.log(tl.exp(-m_sp) + tl.exp(bxc - m_sp)))
            softplus_x = tl.where(bx <= threshold, sp_val, x)
        b_g = neg_A * softplus_x
        b_beta = tl.sigmoid(b_b)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = (b_q * tl.rsqrt(tl.sum(b_q * b_q, 0) + 1e-6)) * scale
            b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, 0) + 1e-6)
        else:
            b_q = b_q * scale

        if not IS_KDA:
            b_h *= tl.exp(b_g)
        else:
            b_h *= tl.exp(b_g)[None, :]

        b_v = (b_v - tl.sum(b_h * b_k[None, :], 1)) * b_beta
        b_h = tl.fma(b_v[:, None], b_k[None, :], b_h)
        b_o = tl.sum(b_h * b_q[None, :], 1)
        if DENSE_KV:
            tl.store(base_o + o_v, b_o.to(o.dtype.element_ty))
        else:
            tl.store(base_o + o_v, b_o.to(o.dtype.element_ty), mask=mask_v)

        if INPLACE_FINAL_STATE:
            if IS_STATE_TABLE:
                col_in_bounds = i_t < indices_width
                final_state_idx = tl.load(
                    ssm_state_indices
                    + i_n * stride_indices_seq
                    + i_t * stride_indices_tok,
                    mask=col_in_bounds,
                    other=0,
                ).to(tl.int64)
                if col_in_bounds & (final_state_idx > 0) & (final_state_idx < pool):
                    if STATE_SUB_I32:
                        tile_off = (
                            (o_v[:, None] * ss2 + o_k[None, :])
                            if ss3 == 1
                            else (o_v[:, None] * ss2 + o_k[None, :] * ss3)
                        )
                    else:
                        tile_off = (
                            o_v.to(tl.int64)[:, None] * ss2
                            + o_k.to(tl.int64)[None, :] * ss3
                        )
                    p_ht = ht + final_state_idx * ss0 + head_state_off + tile_off
                    if DENSE_KV:
                        tl.store(p_ht, b_h.to(ht.dtype.element_ty))
                    else:
                        tl.store(p_ht, b_h.to(ht.dtype.element_ty), mask=mask_h)
            elif i_t == seq_len - 1:
                if STATE_SUB_I32:
                    tile_off = (
                        (o_v[:, None] * ss2 + o_k[None, :])
                        if ss3 == 1
                        else (o_v[:, None] * ss2 + o_k[None, :] * ss3)
                    )
                else:
                    tile_off = (
                        o_v.to(tl.int64)[:, None] * ss2
                        + o_k.to(tl.int64)[None, :] * ss3
                    )
                p_ht = ht + state_idx * ss0 + head_state_off + tile_off
                if DENSE_KV:
                    tl.store(p_ht, b_h.to(ht.dtype.element_ty))
                else:
                    tl.store(p_ht, b_h.to(ht.dtype.element_ty), mask=mask_h)
        else:
            p_ht = (
                ht
                + (global_tok0 + i_t) * final_state_stride
                + i_hv * (V * K)
                + (
                    (o_v[:, None] * K + o_k[None, :])
                    if (V * K) <= 0x7FFFFFFF
                    else (o_v.to(tl.int64)[:, None] * K + o_k.to(tl.int64)[None, :])
                )
            )
            if DENSE_KV:
                tl.store(p_ht, b_h.to(ht.dtype.element_ty))
            else:
                tl.store(p_ht, b_h.to(ht.dtype.element_ty), mask=mask_h)

        base_q += sq1
        base_k += sk1
        base_v += sv1
        base_a += sa1
        p_b += sb1
        base_o += HV * V


@lru_cache(maxsize=1)
def _mthreads_tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "small": (16, 4, 1),
        "medium": (32, 4, 1),
        "medium_fp32": (16, 4, 1),
        "wide": (64, 8, 1),
    }
    for prof in tuple(policies):
        cfgs = (
            runtime.get_tuned_config(f"fused_sigmoid_gating_delta_rule_update_{prof}")
            or []
        )
        if cfgs:
            cfg = cfgs[0]
            kw = cfg.kwargs or {}
            bv = int(kw.get("BV", 0))
            if bv > 0:
                policies[prof] = (bv, int(cfg.num_warps), int(cfg.num_stages))
    return policies


def _select_mthreads_launch_params(
    N: int,
    HV: int,
    V: int,
    final_dtype: torch.dtype,
    is_state_table: bool,
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    policies = _mthreads_tuned_policies()
    small = policies["small"]
    medium = policies["medium"]
    medium_fp32 = policies["medium_fp32"]
    wide = policies["wide"]
    if max_bv <= 16:
        return max_bv, small[1], small[2]
    nhv = N * HV
    if final_dtype == torch.float32:
        if nhv <= 64:
            return min(max_bv, small[0]), small[1], small[2]
        if nhv > 512 and not is_state_table:
            return min(max_bv, medium[0]), medium[1], medium[2]
        return min(max_bv, medium_fp32[0]), medium_fp32[1], medium_fp32[2]
    if nhv <= 128:
        return min(max_bv, small[0]), small[1], small[2]
    if nhv > 1536 and HV <= 16:
        return min(max_bv, wide[0]), wide[1], wide[2]
    return min(max_bv, medium[0]), medium[1], medium[2]


@lru_cache(maxsize=512, typed=True)
def _resolve_mthreads_launch_plan(
    q_meta: tuple,
    k_meta: tuple,
    v_meta: tuple,
    A_meta: tuple,
    a_meta: tuple,
    b_meta: tuple,
    dt_meta: tuple,
    h0_meta: tuple | None,
    cu_meta: tuple | None,
    idx_meta: tuple | None,
    acc_meta: tuple | None,
    beta: float,
    threshold: float,
    scale: float | None,
    inplace_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    is_kda: bool,
) -> tuple:
    plan = _resolve_launch_plan(
        q_meta,
        k_meta,
        v_meta,
        A_meta,
        a_meta,
        b_meta,
        dt_meta,
        h0_meta,
        cu_meta,
        idx_meta,
        acc_meta,
        beta,
        threshold,
        scale,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        is_kda,
    )
    (
        is_empty,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        _grid,
        meta,
        _launch_cfg,
        N,
        T,
        pool,
        indices_width,
    ) = plan
    if is_empty:
        return (
            True,
            v_shape,
            q_dtype,
            final_shape,
            final_dtype,
            None,
            None,
            (0, 0),
            N,
            T,
            pool,
            indices_width,
            None,
        )

    HV = meta[1]
    K = meta[2]
    V = meta[3]
    BK = meta[4]
    is_state_table = meta[45]
    bv, num_warps, num_stages = _select_mthreads_launch_params(
        N, HV, V, final_dtype, is_state_table
    )
    nv = (V + bv - 1) // bv
    total_programs = nv * N * HV
    grid_3d = HV <= _MAX_GRID_YZ and N <= _MAX_GRID_YZ
    grid_i32 = total_programs <= _MAX_INT32
    dense_kv = (
        K == BK
        and V % bv == 0
        and meta[9] == 1
        and meta[13] == 1
        and meta[17] == 1
        and (not meta[40] or (meta[31] == 1 and meta[30] == K))
    )
    mthreads_meta = meta[:5] + (bv,) + meta[6:50] + (grid_3d, grid_i32, dense_kv)
    mthreads_grid = (nv, HV, N) if grid_3d else (total_programs, 1, 1)
    plan_sig = (
        q_meta[3].index,
        A_meta[2],
        a_meta[2],
        b_meta[2],
        dt_meta[2],
        q_dtype,
        k_meta[2],
        v_meta[2],
        None if h0_meta is None else h0_meta[2],
        final_dtype,
        None if cu_meta is None else cu_meta[2],
        None if idx_meta is None else idx_meta[2],
        None if acc_meta is None else acc_meta[2],
        _I32_MIN <= N <= _I32_MAX,
        _I32_MIN <= T <= _I32_MAX,
        _I32_MIN <= pool <= _I32_MAX,
        _I32_MIN <= indices_width <= _I32_MAX,
        mthreads_meta,
        num_warps,
        num_stages,
    )
    return (
        False,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        mthreads_grid,
        mthreads_meta,
        (num_warps, num_stages),
        N,
        T,
        pool,
        indices_width,
        plan_sig,
    )


def fused_sigmoid_gating_delta_rule_update(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    logger.debug("GEMS_MTHREADS FUSED_SIGMOID_GATING_DELTA_RULE_UPDATE")
    if isinstance(beta, bool) or isinstance(threshold, bool) or isinstance(scale, bool):
        raise ValueError("`beta`, `threshold`, and `scale` must not be bool.")
    (
        is_empty,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        grid,
        meta,
        launch_cfg,
        N,
        T,
        pool,
        indices_width,
        plan_sig,
    ) = _resolve_mthreads_launch_plan(
        (q.shape, q.stride(), q.dtype, q.device),
        (k.shape, k.stride(), k.dtype, k.device),
        (v.shape, v.stride(), v.dtype, v.device),
        (A_log.shape, A_log.stride(), A_log.dtype, A_log.device),
        (a.shape, a.stride(), a.dtype, a.device),
        (b.shape, b.stride(), b.dtype, b.device),
        (dt_bias.shape, dt_bias.stride(), dt_bias.dtype, dt_bias.device),
        _tensor_meta(initial_state),
        _tensor_meta(cu_seqlens),
        _tensor_meta(ssm_state_indices),
        _tensor_meta(num_accepted_tokens),
        beta,
        threshold,
        scale,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        is_kda,
    )

    dev = q.device
    o = q.new_empty(v_shape)
    final_state = (
        initial_state
        if inplace_final_state
        else torch.empty(final_shape, dtype=final_dtype, device=dev)
    )
    if is_empty:
        return o, final_state

    num_warps, num_stages = launch_cfg
    tensors = (
        A_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        o,
        initial_state,
        final_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
    )
    launch_args = (
        *tensors,
        N,
        T,
        pool,
        indices_width,
        meta,
    )
    if _mthreads_gdn_update_kernel.pre_run_hooks or (
        _COMPILATION_KNOBS is not None and _COMPILATION_KNOBS.instrumentation_mode
    ):
        with torch_device_fn.device(dev):
            _mthreads_gdn_update_kernel[grid](
                *launch_args,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        return o, final_state

    ptrs = tuple(0 if t is None else t.data_ptr() for t in tensors)
    align, alias_sig = _musa_ptr_key(ptrs)
    cache_key = (plan_sig, align, alias_sig)
    with decode_launch_lock:
        compiled = decode_launch_cache.get(cache_key)
        if compiled is not None:
            decode_launch_cache.move_to_end(cache_key)

    if compiled is not None and torch_device_fn.current_device() == dev.index:
        compiled[grid](*launch_args)
        return o, final_state

    with torch_device_fn.device(dev):
        if compiled is None:
            compiled = _mthreads_gdn_update_kernel[grid](
                *launch_args,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            with decode_launch_lock:
                decode_launch_cache.setdefault(cache_key, compiled)
                decode_launch_cache.move_to_end(cache_key)
                if len(decode_launch_cache) > DECODE_CACHE_SIZE:
                    decode_launch_cache.popitem(last=False)
        else:
            compiled[grid](*launch_args)
    return o, final_state


__all__ = ["fused_sigmoid_gating_delta_rule_update"]
