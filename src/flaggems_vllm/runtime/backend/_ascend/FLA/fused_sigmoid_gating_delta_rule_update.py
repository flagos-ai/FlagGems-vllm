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
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.FLA.fused_sigmoid_gating_delta_rule_update import (
    _resolve_launch_plan,
    _tensor_meta,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _vector_core_count(device_index: int | None) -> int:
    try:
        return int(triton.runtime.driver.active.utils.get_aivector_core_num())
    except Exception:
        pass
    for mod_path in (
        "triton.backends.ascend.driver",
        "triton.backends.cann.driver",
    ):
        try:
            mod = __import__(mod_path, fromlist=["NPUUtils"])
            return int(mod.NPUUtils().get_aivector_core_num())
        except Exception:
            continue
    return 40


@triton.jit
def _gdn_token_step(
    b_h,
    p_q,
    p_k,
    p_v,
    p_a,
    p_b,
    dt_bias_val,
    neg_A,
    mask_k,
    mask_v,
    beta: tl.constexpr,
    inv_beta: tl.constexpr,
    threshold: tl.constexpr,
    scale: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_KDA: tl.constexpr,
    UNIT_BETA: tl.constexpr,
):
    b_q = tl.load(p_q, mask=mask_k, other=0.0).to(tl.float32)
    b_k = tl.load(p_k, mask=mask_k, other=0.0).to(tl.float32)
    b_v = tl.load(p_v, mask=mask_v, other=0.0).to(tl.float32)
    b_b = tl.load(p_b).to(tl.float32)

    if not IS_KDA:
        a_val = tl.load(p_a).to(tl.float32)
    else:
        a_val = tl.load(p_a, mask=mask_k, other=0.0).to(tl.float32)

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
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q, 0) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k, 0) + 1e-6)
    b_q = b_q * scale

    if not IS_KDA:
        b_h *= tl.exp(b_g)
    else:
        b_h *= tl.exp(b_g)[None, :]

    b_v -= tl.sum(b_h * b_k[None, :], 1)
    b_v *= b_beta
    b_h += b_v[:, None] * b_k[None, :]
    b_o = tl.sum(b_h * b_q[None, :], 1)
    return b_h, b_o


@libentry()
@triton.jit(do_not_specialize=["T", "pool", "indices_width"])
def _ascend_gdn_direct_3d_kernel(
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
    stride_cu: tl.constexpr = META[32]
    stride_indices_seq: tl.constexpr = META[33]
    stride_indices_tok: tl.constexpr = META[34]
    stride_accepted: tl.constexpr = META[35]
    beta: tl.constexpr = META[36]
    inv_beta: tl.constexpr = META[37]
    threshold: tl.constexpr = META[38]
    scale: tl.constexpr = META[39]
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr = META[42]
    IS_VARLEN: tl.constexpr = META[43]
    IS_CONTINUOUS_BATCHING: tl.constexpr = META[44]
    IS_STATE_TABLE: tl.constexpr = META[45]
    IS_SPEC_DECODING: tl.constexpr = META[46]
    IS_KDA: tl.constexpr = META[47]
    UNIT_BETA: tl.constexpr = META[48]
    TOKEN_MAJOR_UNINDEXED_H0: tl.constexpr = META[49]

    i_v_i32 = tl.program_id(0) * BV
    i_v = tl.program_id(0).to(tl.int64)
    i_n = tl.program_id(1).to(tl.int64)
    i_hv = tl.program_id(2).to(tl.int64)
    i_h = i_hv // (HV // H)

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

    if seq_len > 0:
        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        mask_k = o_k < K
        mask_v = o_v < V

        state_idx = i_n
        valid = True
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                init_col = (
                    tl.load(num_accepted_tokens + i_n * stride_accepted).to(tl.int64)
                    - 1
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

        p_o = o + (global_tok0 * HV + i_hv) * V + o_v
        if not valid:
            zero_o = tl.zeros([BV], dtype=o.dtype.element_ty)
            for _ in range(0, seq_len):
                tl.store(p_o, zero_o)
                p_o += HV * V
        else:
            bp_h0 = tl.make_block_ptr(
                h0 + state_idx * ss0 + i_hv * ss1,
                (V, K),
                (K, 1),
                (i_v_i32, 0),
                (BV, BK),
                (1, 0),
            )
            b_h = tl.load(bp_h0).to(tl.float32)

            neg_A = -tl.exp(tl.load(A_log + i_hv * sA0).to(tl.float32))
            if not IS_KDA:
                dt_bias_val = tl.load(dt_bias + i_hv * sdt0).to(tl.float32)
            else:
                dt_bias_val = tl.load(dt_bias + i_hv * sdt0 + o_k * sdt1).to(tl.float32)

            p_q = q + batch * sq0 + tok0 * sq1 + i_h * sq2 + o_k * sq3
            p_k = k + batch * sk0 + tok0 * sk1 + i_h * sk2 + o_k * sk3
            p_v = v + batch * sv0 + tok0 * sv1 + i_hv * sv2 + o_v * sv3
            p_b = b + batch * sb0 + tok0 * sb1 + i_hv * sb2
            if not IS_KDA:
                p_a = a + batch * sa0 + tok0 * sa1 + i_hv * sa2
            else:
                p_a = a + batch * sa0 + tok0 * sa1 + i_hv * sa2 + o_k * sa3

            for i_t in range(0, seq_len):
                b_h, b_o = _gdn_token_step(
                    b_h,
                    p_q,
                    p_k,
                    p_v,
                    p_a,
                    p_b,
                    dt_bias_val,
                    neg_A,
                    mask_k,
                    mask_v,
                    beta,
                    inv_beta,
                    threshold,
                    scale,
                    USE_QK_L2NORM_IN_KERNEL,
                    IS_KDA,
                    UNIT_BETA,
                )
                tl.store(p_o, b_o.to(o.dtype.element_ty))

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
                        bp_ht = tl.make_block_ptr(
                            ht + final_state_idx * ss0 + i_hv * ss1,
                            (V, K),
                            (K, 1),
                            (i_v_i32, 0),
                            (BV, BK),
                            (1, 0),
                        )
                        tl.store(bp_ht, b_h.to(ht.dtype.element_ty))
                elif i_t == seq_len - 1:
                    bp_ht = tl.make_block_ptr(
                        ht + state_idx * ss0 + i_hv * ss1,
                        (V, K),
                        (K, 1),
                        (i_v_i32, 0),
                        (BV, BK),
                        (1, 0),
                    )
                    tl.store(bp_ht, b_h.to(ht.dtype.element_ty))

                p_q += sq1
                p_k += sk1
                p_v += sv1
                p_a += sa1
                p_b += sb1
                p_o += HV * V


@libentry()
@triton.jit(
    do_not_specialize=[
        "N",
        "T",
        "pool",
        "indices_width",
        "BLOCKS",
        "EXTRA",
    ]
)
def _ascend_gdn_update_kernel(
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
    BLOCKS,
    EXTRA,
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
    FAST_STATE: tl.constexpr = META[50]
    STATIC_STEPS: tl.constexpr = META[51]
    CHECK_CAP: tl.constexpr = META[52]

    nv: tl.constexpr = (V + BV - 1) // BV
    final_state_stride: tl.constexpr = HV * V * K
    FULL_TILE: tl.constexpr = (K == BK) and ((V % BV) == 0)

    core = tl.program_id(0)
    first = core * BLOCKS + tl.minimum(core, EXTRA)
    last = first + BLOCKS + tl.where(core < EXTRA, 1, 0)

    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    linear = tl.arange(0, BV * BK)

    is_uniform = False
    if STATIC_STEPS > 0:
        if IS_VARLEN:
            chk_offs = tl.arange(0, CHECK_CAP)
            chk_m = chk_offs < N
            c_bos = tl.load(cu_seqlens + chk_offs * stride_cu, mask=chk_m, other=0)
            c_eos = tl.load(
                cu_seqlens + (chk_offs + 1) * stride_cu, mask=chk_m, other=0
            )
            c_zero = tl.load(cu_seqlens) == 0
            is_uniform = c_zero & (
                tl.sum(
                    tl.where(chk_m, (c_eos - c_bos != STATIC_STEPS).to(tl.int32), 0),
                    0,
                )
                == 0
            )
        else:
            is_uniform = True

    if STATIC_STEPS > 0 and is_uniform:
        for pid in range(first, last):
            pid64 = pid.to(tl.int64)
            i_v = pid64 % nv
            i_nh = pid64 // nv
            i_n = i_nh // HV
            i_hv = i_nh % HV
            i_h = i_hv // (HV // H)

            if IS_VARLEN:
                batch = tl.zeros([], dtype=tl.int64)
                tok0 = i_n * STATIC_STEPS
                global_tok0 = tok0
            else:
                batch = i_n
                tok0 = tl.zeros([], dtype=tl.int64)
                global_tok0 = i_n * STATIC_STEPS

            o_v = i_v * BV + tl.arange(0, BV)
            mask_v = o_v < V
            state_sub_offsets = i_hv * ss1 + i_v * BV * K + linear

            state_idx = i_n
            valid = True
            if IS_CONTINUOUS_BATCHING:
                if IS_SPEC_DECODING:
                    init_col = (
                        tl.load(num_accepted_tokens + i_n * stride_accepted).to(
                            tl.int64
                        )
                        - 1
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
                    state_idx = tl.load(
                        ssm_state_indices + i_n * stride_indices_seq
                    ).to(tl.int64)
                    valid = (state_idx > 0) & (state_idx < pool)
            elif TOKEN_MAJOR_UNINDEXED_H0:
                state_idx = global_tok0

            if not valid:
                zero_o = tl.zeros([BV], dtype=o.dtype.element_ty)
                for i_t in tl.static_range(0, STATIC_STEPS):
                    tl.store(
                        o + ((global_tok0 + i_t) * HV + i_hv) * V + o_v,
                        zero_o,
                        mask=mask_v,
                    )
            else:
                if USE_INITIAL_STATE:
                    b_h = (
                        tl.load(h0 + state_idx * ss0 + state_sub_offsets)
                        .to(tl.float32)
                        .reshape((BV, BK))
                    )
                else:
                    b_h = tl.zeros([BV, BK], dtype=tl.float32)

                neg_A = -tl.exp(tl.load(A_log + i_hv * sA0).to(tl.float32))
                if not IS_KDA:
                    dt_bias_val = tl.load(dt_bias + i_hv * sdt0).to(tl.float32)
                else:
                    dt_bias_val = tl.load(
                        dt_bias + i_hv * sdt0 + o_k * sdt1, mask=mask_k, other=0.0
                    ).to(tl.float32)

                base_q = q + batch * sq0 + tok0 * sq1 + i_h * sq2 + o_k * sq3
                base_k = k + batch * sk0 + tok0 * sk1 + i_h * sk2 + o_k * sk3
                base_v = v + batch * sv0 + tok0 * sv1 + i_hv * sv2 + o_v * sv3
                base_b = b + batch * sb0 + tok0 * sb1 + i_hv * sb2
                if not IS_KDA:
                    base_a = a + batch * sa0 + tok0 * sa1 + i_hv * sa2
                else:
                    base_a = a + batch * sa0 + tok0 * sa1 + i_hv * sa2 + o_k * sa3

                for i_t in tl.static_range(0, STATIC_STEPS):
                    b_h, b_o = _gdn_token_step(
                        b_h,
                        base_q + i_t * sq1,
                        base_k + i_t * sk1,
                        base_v + i_t * sv1,
                        base_a + i_t * sa1,
                        base_b + i_t * sb1,
                        dt_bias_val,
                        neg_A,
                        mask_k,
                        mask_v,
                        beta,
                        inv_beta,
                        threshold,
                        scale,
                        USE_QK_L2NORM_IN_KERNEL,
                        IS_KDA,
                        UNIT_BETA,
                    )
                    tl.store(
                        o + ((global_tok0 + i_t) * HV + i_hv) * V + o_v,
                        b_o.to(o.dtype.element_ty),
                        mask=mask_v,
                    )
                    if IS_STATE_TABLE:
                        col_in_bounds = i_t < indices_width
                        final_state_idx = tl.load(
                            ssm_state_indices
                            + i_n * stride_indices_seq
                            + i_t * stride_indices_tok,
                            mask=col_in_bounds,
                            other=0,
                        ).to(tl.int64)
                        if (
                            col_in_bounds
                            & (final_state_idx > 0)
                            & (final_state_idx < pool)
                        ):
                            tl.store(
                                ht + final_state_idx * ss0 + state_sub_offsets,
                                b_h.reshape((BV * BK,)).to(ht.dtype.element_ty),
                            )
                    elif i_t == STATIC_STEPS - 1:
                        tl.store(
                            ht + state_idx * ss0 + state_sub_offsets,
                            b_h.reshape((BV * BK,)).to(ht.dtype.element_ty),
                        )
    else:
        for pid in range(first, last):
            pid64 = pid.to(tl.int64)
            i_v = pid64 % nv
            i_nh = pid64 // nv
            i_n = i_nh // HV
            i_hv = i_nh % HV
            i_h = i_hv // (HV // H)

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

            if seq_len > 0:
                o_v = i_v * BV + tl.arange(0, BV)
                mask_v = o_v < V
                p_o = o + (global_tok0 * HV + i_hv) * V + o_v

                if FAST_STATE:
                    state_sub_offsets = i_hv * ss1 + i_v * BV * K + linear
                    if FULL_TILE:
                        state_mask = tl.full((BV * BK,), True, tl.int1)
                    else:
                        flat_v = i_v * BV + linear // BK
                        flat_k = linear % BK
                        state_mask = (flat_v < V) & (flat_k < K)
                else:
                    flat_v = i_v * BV + linear // BK
                    flat_k = linear % BK
                    state_sub_offsets = i_hv * ss1 + flat_v * ss2 + flat_k * ss3
                    state_mask = (flat_v < V) & (flat_k < K)

                if not INPLACE_FINAL_STATE:
                    if FAST_STATE and FULL_TILE:
                        out_state_sub = i_hv * (V * K) + i_v * BV * K + linear
                        out_state_mask = tl.full((BV * BK,), True, tl.int1)
                    else:
                        of_v = i_v * BV + linear // BK
                        of_k = linear % BK
                        out_state_sub = i_hv * (V * K) + of_v * K + of_k
                        out_state_mask = (of_v < V) & (of_k < K)

                state_idx = i_n
                valid = True
                if IS_CONTINUOUS_BATCHING:
                    if IS_SPEC_DECODING:
                        init_col = (
                            tl.load(num_accepted_tokens + i_n * stride_accepted).to(
                                tl.int64
                            )
                            - 1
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
                        state_idx = tl.load(
                            ssm_state_indices + i_n * stride_indices_seq
                        ).to(tl.int64)
                        valid = (state_idx > 0) & (state_idx < pool)
                elif TOKEN_MAJOR_UNINDEXED_H0:
                    state_idx = global_tok0

                if not valid:
                    zero_o = tl.zeros([BV], dtype=o.dtype.element_ty)
                    zero_h = tl.zeros([BV * BK], dtype=ht.dtype.element_ty)
                    for i_t in range(0, seq_len):
                        tl.store(p_o, zero_o, mask=mask_v)
                        if not INPLACE_FINAL_STATE:
                            p_ht_zero = (
                                ht
                                + (global_tok0 + i_t) * final_state_stride
                                + out_state_sub
                            )
                            tl.store(p_ht_zero, zero_h, mask=out_state_mask)
                        p_o += HV * V
                else:
                    if USE_INITIAL_STATE:
                        p_h0 = h0 + state_idx * ss0 + state_sub_offsets
                        if FAST_STATE and FULL_TILE:
                            b_h = tl.load(p_h0).to(tl.float32).reshape((BV, BK))
                        else:
                            b_h = (
                                tl.load(p_h0, mask=state_mask, other=0.0)
                                .to(tl.float32)
                                .reshape((BV, BK))
                            )
                    else:
                        b_h = tl.zeros([BV, BK], dtype=tl.float32)

                    neg_A = -tl.exp(tl.load(A_log + i_hv * sA0).to(tl.float32))
                    if not IS_KDA:
                        dt_bias_val = tl.load(dt_bias + i_hv * sdt0).to(tl.float32)
                    else:
                        dt_bias_val = tl.load(
                            dt_bias + i_hv * sdt0 + o_k * sdt1, mask=mask_k, other=0.0
                        ).to(tl.float32)

                    p_q = q + batch * sq0 + tok0 * sq1 + i_h * sq2 + o_k * sq3
                    p_k = k + batch * sk0 + tok0 * sk1 + i_h * sk2 + o_k * sk3
                    p_v = v + batch * sv0 + tok0 * sv1 + i_hv * sv2 + o_v * sv3
                    p_b = b + batch * sb0 + tok0 * sb1 + i_hv * sb2
                    if not IS_KDA:
                        p_a = a + batch * sa0 + tok0 * sa1 + i_hv * sa2
                    else:
                        p_a = a + batch * sa0 + tok0 * sa1 + i_hv * sa2 + o_k * sa3

                    for i_t in range(0, seq_len):
                        b_h, b_o = _gdn_token_step(
                            b_h,
                            p_q,
                            p_k,
                            p_v,
                            p_a,
                            p_b,
                            dt_bias_val,
                            neg_A,
                            mask_k,
                            mask_v,
                            beta,
                            inv_beta,
                            threshold,
                            scale,
                            USE_QK_L2NORM_IN_KERNEL,
                            IS_KDA,
                            UNIT_BETA,
                        )
                        tl.store(p_o, b_o.to(o.dtype.element_ty), mask=mask_v)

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
                                if (
                                    col_in_bounds
                                    & (final_state_idx > 0)
                                    & (final_state_idx < pool)
                                ):
                                    p_ht = (
                                        ht + final_state_idx * ss0 + state_sub_offsets
                                    )
                                    flat_h = b_h.reshape((BV * BK,)).to(
                                        ht.dtype.element_ty
                                    )
                                    if FAST_STATE and FULL_TILE:
                                        tl.store(p_ht, flat_h)
                                    else:
                                        tl.store(p_ht, flat_h, mask=state_mask)
                            elif i_t == seq_len - 1:
                                p_ht = ht + state_idx * ss0 + state_sub_offsets
                                flat_h = b_h.reshape((BV * BK,)).to(ht.dtype.element_ty)
                                if FAST_STATE and FULL_TILE:
                                    tl.store(p_ht, flat_h)
                                else:
                                    tl.store(p_ht, flat_h, mask=state_mask)
                        else:
                            p_ht = (
                                ht
                                + (global_tok0 + i_t) * final_state_stride
                                + out_state_sub
                            )
                            flat_h = b_h.reshape((BV * BK,)).to(ht.dtype.element_ty)
                            if FAST_STATE and FULL_TILE:
                                tl.store(p_ht, flat_h)
                            else:
                                tl.store(p_ht, flat_h, mask=out_state_mask)

                        p_q += sq1
                        p_k += sk1
                        p_v += sv1
                        p_a += sa1
                        p_b += sb1
                        p_o += HV * V


@lru_cache(maxsize=1)
def _ascend_tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "tiny": (64, 1, 1),
        "mid": (64, 1, 1),
        "wide": (64, 1, 1),
    }
    for prof in tuple(policies):
        cfgs = (
            runtime.get_tuned_config(f"fused_sigmoid_gating_delta_rule_update_{prof}")
            or []
        )
        if cfgs:
            cfg = cfgs[0]
            bv = int((cfg.kwargs or {}).get("BV", 0))
            if bv > 0:
                policies[prof] = (bv, int(cfg.num_warps), int(cfg.num_stages))
    return policies


def _select_ascend_launch_params(
    N: int,
    HV: int,
    BK: int,
    V: int,
    fast_state: bool,
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    if not fast_state:
        return min(max_bv, 4), 1, 1
    ub_cap_bv = 64 if BK <= 128 else 32
    max_bv = min(max_bv, ub_cap_bv)
    policies = _ascend_tuned_policies()
    nhv = N * HV
    if nhv < 40:
        bv, w, s = policies["tiny"]
    elif nhv <= 256:
        bv, w, s = policies["mid"]
    else:
        bv, w, s = policies["wide"]
    return min(max_bv, bv), w, s


@lru_cache(maxsize=512, typed=True)
def _resolve_ascend_launch_plan(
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
            is_empty,
            v_shape,
            q_dtype,
            final_shape,
            final_dtype,
            None,
            None,
            None,
            0,
            0,
            0,
            0,
            0,
            0,
        )

    HV, K, V = meta[1], meta[2], meta[3]
    BK = meta[4]
    ss0, ss1, ss2, ss3 = meta[28], meta[29], meta[30], meta[31]
    is_varlen = meta[43]
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    fast_state = (
        K == BK
        and V == max_bv
        and ss3 == 1
        and ss2 == K
        and ss1 == V * K
        and ss0 % 16 == 0
        and ss1 % 16 == 0
    )
    bv, num_warps, num_stages = _select_ascend_launch_params(N, HV, BK, V, fast_state)

    static_steps = 0
    check_cap = 16
    if fast_state and (V % bv == 0) and inplace_final_state and 0 < N <= 1024:
        if not is_varlen:
            if 1 <= T <= 2:
                static_steps = T
        else:
            if T > 0 and T % N == 0 and 1 <= T // N <= 2:
                static_steps = T // N
                check_cap = max(16, triton.next_power_of_2(N))

    nv = (V + bv - 1) // bv
    total = nv * N * HV
    dev = q_meta[3]
    vcores = _vector_core_count(dev.index)
    use_direct_3d = (
        bool(meta[40])
        and inplace_final_state
        and fast_state
        and bv >= 32
        and (V % bv == 0)
        and total <= vcores
    )
    if use_direct_3d:
        grid = (nv, N, HV)
        blocks, extra = 0, 0
        asc_meta = meta[:5] + (bv,) + meta[6:] + (num_warps, num_stages)
    else:
        cores = min(total, vcores)
        blocks, extra = divmod(total, cores)
        grid = (cores,)
        asc_meta = (
            meta[:5]
            + (bv,)
            + meta[6:]
            + (fast_state, static_steps, check_cap, num_warps, num_stages)
        )
    return (
        False,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        grid,
        asc_meta,
        (num_warps, num_stages),
        N,
        T,
        pool,
        indices_width,
        blocks,
        extra,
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
    logger.debug("GEMS_ASCEND FUSED_SIGMOID_GATING_DELTA_RULE_UPDATE")
    if isinstance(beta, bool) or isinstance(threshold, bool) or isinstance(scale, bool):
        raise ValueError("`beta`, `threshold`, and `scale` must not be bool.")
    (
        is_empty,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        grid,
        asc_meta,
        launch_cfg,
        N,
        T,
        pool,
        indices_width,
        blocks,
        extra,
    ) = _resolve_ascend_launch_plan(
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
    o = torch.empty(v_shape, dtype=q_dtype, device=dev)
    final_state = (
        initial_state
        if inplace_final_state
        else torch.empty(final_shape, dtype=final_dtype, device=dev)
    )
    if is_empty:
        return o, final_state

    num_warps, num_stages = launch_cfg
    with torch_device_fn.device(dev):
        if len(grid) == 3:
            _ascend_gdn_direct_3d_kernel[grid](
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
                T,
                pool,
                indices_width,
                asc_meta,
                num_warps=num_warps,
                num_stages=num_stages,
                enable_fp_fusion=False,
            )
        else:
            _ascend_gdn_update_kernel[grid](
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
                N,
                T,
                pool,
                indices_width,
                blocks,
                extra,
                asc_meta,
                num_warps=num_warps,
                num_stages=num_stages,
                enable_fp_fusion=False,
            )
    return o, final_state


__all__ = ["fused_sigmoid_gating_delta_rule_update"]
