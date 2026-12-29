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
from flaggems_vllm.ops.FLA.fused_recurrent_kda_fwd import (
    _resolve_kda_fwd_plan,
    _tensor_meta,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs


class _MissingTLE:
    def __getattr__(self, name):
        raise ModuleNotFoundError("triton.experimental.tle is required.")


if has_triton_tle_attrs(
    ("dsa.extract_slice", "dsa.extract_element", "dsa.insert_slice"), 3, 5, 0
):
    try:
        import triton.experimental.tle as tle

        HAS_TLE_SLICE = hasattr(tle, "dsa")
    except ImportError:
        tle = _MissingTLE()
        HAS_TLE_SLICE = False
else:
    tle = _MissingTLE()
    HAS_TLE_SLICE = False

try:
    from triton.compiler.errors import CompilationError, MLIRCompilationError

    _UB_OVERFLOW_ERRORS = (MLIRCompilationError, CompilationError, RuntimeError)
except ImportError:
    _UB_OVERFLOW_ERRORS = (RuntimeError,)

_UB_FALLBACK_UNI_META: set[tuple] = set()
_UB_FALLBACK_SEQ_META: set[tuple] = set()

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
def _kda_fwd_token_step(
    b_state,
    p_q,
    p_k,
    p_v,
    p_g,
    p_beta,
    b_a,
    b_bias,
    scale,
    lower_bound,
    m_k,
    m_v,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
):
    b_q = tl.load(p_q, mask=m_k, other=0.0).to(tl.float32)
    b_k = tl.load(p_k, mask=m_k, other=0.0).to(tl.float32)
    b_v = tl.load(p_v, mask=m_v, other=0.0).to(tl.float32)
    if USE_QK_L2NORM_IN_KERNEL:
        b_q = (b_q / tl.sqrt(tl.sum(b_q * b_q, 0) + 1e-6)) * scale
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k, 0) + 1e-6)
    else:
        b_q = b_q * scale

    b_gate = tl.load(p_g, mask=m_k, other=0.0).to(tl.float32)
    if USE_GATE_IN_KERNEL:
        x = b_gate + b_bias
        if USE_LOWER_BOUND:
            b_gate = lower_bound * tl.sigmoid(b_a * x)
        else:
            xc = tl.minimum(x, 20.0)
            m_sp = tl.maximum(xc, 0.0)
            sp_val = m_sp + tl.log(tl.exp(-m_sp) + tl.exp(xc - m_sp))
            b_softplus = tl.where(x > 20.0, x, sp_val)
            b_gate = -b_a * b_softplus

    b_state *= tl.exp(b_gate)[None, :]
    b_v -= tl.sum(b_state * b_k[None, :], 1)
    b_beta = tl.load(p_beta).to(tl.float32)
    if APPLY_BETA_SIGMOID:
        b_beta = tl.sigmoid(b_beta)
    b_v *= b_beta
    b_state += b_v[:, None] * b_k[None, :]
    b_out = tl.sum(b_state * b_q[None, :], 1)
    return b_state, b_out


@triton.jit
def _kda_fwd_is_fast_contig(
    cu_seqlens,
    state_indices,
    N,
    pool,
    stride_indices_seq: tl.constexpr,
    IS_STATE_TABLE: tl.constexpr,
    STATIC_STEPS: tl.constexpr,
    CHECK_CAP: tl.constexpr,
    FLAT_CAP: tl.constexpr,
):
    n_i32 = N.to(tl.int32)
    chk_offs = tl.arange(0, CHECK_CAP)
    chk_m = chk_offs < n_i32
    c_bos = tl.load(cu_seqlens + chk_offs, mask=chk_m, other=0)
    c_eos = tl.load(cu_seqlens + chk_offs + 1, mask=chk_m, other=0)
    c_zero = tl.load(cu_seqlens) == 0
    bad_cnt = tl.sum(
        tl.where(chk_m, (c_eos - c_bos != STATIC_STEPS).to(tl.int32), 0),
        0,
    )
    if IS_STATE_TABLE:
        p_i32 = pool.to(tl.int32)
        f_offs = tl.arange(0, FLAT_CAP)
        f_col = f_offs % stride_indices_seq
        f_m = (f_offs < n_i32 * stride_indices_seq) & (f_col < STATIC_STEPS)
        f_val = tl.load(state_indices + f_offs, mask=f_m, other=1)
        bad_cnt += tl.sum(
            tl.where(f_m, ((f_val <= 0) | (f_val >= p_i32)).to(tl.int32), 0),
            0,
        )
    return c_zero & (bad_cnt == 0)


@libentry()
@triton.jit(
    do_not_specialize=[
        "N",
        "pool",
        "indices_width",
        "scale",
        "lower_bound",
        "stride_beta_token",
        "BLOCKS",
        "EXTRA",
    ]
)
def _ascend_kda_fwd_uniform_kernel(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    out,
    state,
    cu_seqlens,
    state_indices,
    num_accepted_tokens,
    scale,
    lower_bound,
    N: tl.int64,
    pool: tl.int64,
    indices_width: tl.int64,
    stride_beta_token: tl.int64,
    BLOCKS,
    EXTRA,
    META: tl.constexpr,
):
    H: tl.constexpr = META[0]
    K: tl.constexpr = META[1]
    V: tl.constexpr = META[2]
    BK: tl.constexpr = META[3]
    BV: tl.constexpr = META[4]
    sq1: tl.constexpr = META[5]
    sk1: tl.constexpr = META[6]
    sv1: tl.constexpr = META[7]
    sg1: tl.constexpr = META[8]
    so1: tl.constexpr = META[9]
    ss0: tl.constexpr = META[10]
    stride_indices_seq: tl.constexpr = META[11]
    stride_indices_tok: tl.constexpr = META[12]
    stride_accepted: tl.constexpr = META[13]
    IS_STATE_TABLE: tl.constexpr = META[14]
    IS_SPEC_DECODING: tl.constexpr = META[15]
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr = META[16]
    USE_GATE_IN_KERNEL: tl.constexpr = META[17]
    APPLY_BETA_SIGMOID: tl.constexpr = META[18]
    HAS_DT_BIAS: tl.constexpr = META[19]
    USE_LOWER_BOUND: tl.constexpr = META[20]
    STATIC_STEPS: tl.constexpr = META[21]
    BTOK: tl.constexpr = META[22]
    CHECK_CAP: tl.constexpr = META[23]
    FLAT_CAP: tl.constexpr = META[24]
    STAGE_TOKENS: tl.constexpr = META[25]

    nv: tl.constexpr = V // BV
    core = tl.program_id(0)
    first = core * BLOCKS + tl.minimum(core, EXTRA)
    last = first + BLOCKS + tl.where(core < EXTRA, 1, 0)

    ok = _kda_fwd_is_fast_contig(
        cu_seqlens,
        state_indices,
        N,
        pool,
        stride_indices_seq,
        IS_STATE_TABLE,
        STATIC_STEPS,
        CHECK_CAP,
        FLAT_CAP,
    )
    if not ok:
        return

    o_k = tl.arange(0, BK)
    if STAGE_TOKENS:
        ot = tl.arange(0, BTOK)

    for pid in range(first, last):
        iv_i32 = (pid % nv) * BV
        nh_i32 = pid // nv
        i_n = (nh_i32 // H).to(tl.int64)
        i_h = (nh_i32 % H).to(tl.int64)
        if nv == 1 and BV == BK:
            o_v = o_k
        else:
            o_v = iv_i32 + tl.arange(0, BV)
        bos = i_n * STATIC_STEPS

        if IS_SPEC_DECODING:
            init_col = (
                tl.load(num_accepted_tokens + i_n * stride_accepted).to(tl.int64) - 1
            )
            col_ok = (init_col >= 0) & (init_col < indices_width)
            state_idx = tl.load(
                state_indices
                + i_n * stride_indices_seq
                + init_col * stride_indices_tok,
                mask=col_ok,
                other=0,
            ).to(tl.int64)
            valid = col_ok & (state_idx > 0) & (state_idx < pool)
        else:
            state_idx = tl.load(state_indices + i_n * stride_indices_seq).to(tl.int64)
            valid = (state_idx > 0) & (state_idx < pool)

        if not valid:
            zero_o = tl.zeros([BV], dtype=out.dtype.element_ty)
            for it in tl.static_range(0, STATIC_STEPS):
                tl.store(out + (bos + it) * so1 + i_h * V + o_v, zero_o)
        else:
            bp_s0 = tl.make_block_ptr(
                state + state_idx * ss0 + i_h * (V * K),
                (V, K),
                (K, 1),
                (iv_i32, 0),
                (BV, BK),
                (1, 0),
            )
            b_state = tl.load(bp_s0).to(tl.float32)
            if USE_GATE_IN_KERNEL:
                b_a = tl.exp(tl.load(A_log + i_h).to(tl.float32))
                if HAS_DT_BIAS:
                    b_bias = tl.load(dt_bias + i_h * K + o_k).to(tl.float32)

            if STAGE_TOKENS:
                toks = bos + ot
                if STATIC_STEPS == BTOK:
                    q_2d = tl.load(q + toks[:, None] * sq1 + i_h * K + o_k[None, :]).to(
                        tl.float32
                    )
                    k_2d = tl.load(k + toks[:, None] * sk1 + i_h * K + o_k[None, :]).to(
                        tl.float32
                    )
                    g_2d = tl.load(g + toks[:, None] * sg1 + i_h * K + o_k[None, :]).to(
                        tl.float32
                    )
                    b_1d = tl.load(beta + toks * stride_beta_token + i_h).to(tl.float32)
                else:
                    m_t = ot < STATIC_STEPS
                    q_2d = tl.load(
                        q + toks[:, None] * sq1 + i_h * K + o_k[None, :],
                        mask=m_t[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    k_2d = tl.load(
                        k + toks[:, None] * sk1 + i_h * K + o_k[None, :],
                        mask=m_t[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    g_2d = tl.load(
                        g + toks[:, None] * sg1 + i_h * K + o_k[None, :],
                        mask=m_t[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    b_1d = tl.load(
                        beta + toks * stride_beta_token + i_h, mask=m_t, other=0.0
                    ).to(tl.float32)

                if USE_QK_L2NORM_IN_KERNEL:
                    q_2d = (
                        q_2d / tl.sqrt(tl.sum(q_2d * q_2d, 1)[:, None] + 1e-6)
                    ) * scale
                    k_2d = k_2d / tl.sqrt(tl.sum(k_2d * k_2d, 1)[:, None] + 1e-6)
                else:
                    q_2d = q_2d * scale

                if USE_GATE_IN_KERNEL:
                    x_2d = g_2d + b_bias[None, :] if HAS_DT_BIAS else g_2d
                    if USE_LOWER_BOUND:
                        g_2d = lower_bound * tl.sigmoid(b_a * x_2d)
                    else:
                        xc_2d = tl.minimum(x_2d, 20.0)
                        ms_2d = tl.maximum(xc_2d, 0.0)
                        sp_2d = ms_2d + tl.log(tl.exp(-ms_2d) + tl.exp(xc_2d - ms_2d))
                        g_2d = -b_a * tl.where(x_2d > 20.0, x_2d, sp_2d)
                dec_2d = tl.exp(g_2d)
                if APPLY_BETA_SIGMOID:
                    b_1d = tl.sigmoid(b_1d)

                if STATIC_STEPS == BTOK:
                    v_2d = tl.load(v + toks[:, None] * sv1 + i_h * V + o_v[None, :]).to(
                        tl.float32
                    )
                else:
                    m_tv = ot < STATIC_STEPS
                    v_2d = tl.load(
                        v + toks[:, None] * sv1 + i_h * V + o_v[None, :],
                        mask=m_tv[:, None],
                        other=0.0,
                    ).to(tl.float32)

            for it in tl.static_range(0, STATIC_STEPS):
                tok = bos + it
                if STAGE_TOKENS:
                    b_q = tl.reshape(
                        tle.dsa.extract_slice(q_2d, (it, 0), (1, BK), (1, 1)), [BK]
                    )
                    b_k = tl.reshape(
                        tle.dsa.extract_slice(k_2d, (it, 0), (1, BK), (1, 1)), [BK]
                    )
                    b_v = tl.reshape(
                        tle.dsa.extract_slice(v_2d, (it, 0), (1, BV), (1, 1)), [BV]
                    )
                    b_dec = tl.reshape(
                        tle.dsa.extract_slice(dec_2d, (it, 0), (1, BK), (1, 1)), [BK]
                    )
                    b_beta = tle.dsa.extract_element(b_1d, (it,))
                else:
                    b_q = tl.load(q + tok * sq1 + i_h * K + o_k).to(tl.float32)
                    b_k = tl.load(k + tok * sk1 + i_h * K + o_k).to(tl.float32)
                    b_v = tl.load(v + tok * sv1 + i_h * V + o_v).to(tl.float32)
                    if USE_QK_L2NORM_IN_KERNEL:
                        b_q = (b_q / tl.sqrt(tl.sum(b_q * b_q, 0) + 1e-6)) * scale
                        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k, 0) + 1e-6)
                    else:
                        b_q = b_q * scale
                    b_gate = tl.load(g + tok * sg1 + i_h * K + o_k).to(tl.float32)
                    if USE_GATE_IN_KERNEL:
                        x = b_gate + b_bias if HAS_DT_BIAS else b_gate
                        if USE_LOWER_BOUND:
                            b_gate = lower_bound * tl.sigmoid(b_a * x)
                        else:
                            xc = tl.minimum(x, 20.0)
                            m_sp = tl.maximum(xc, 0.0)
                            sp_val = m_sp + tl.log(tl.exp(-m_sp) + tl.exp(xc - m_sp))
                            b_gate = -b_a * tl.where(x > 20.0, x, sp_val)
                    b_dec = tl.exp(b_gate)
                    b_beta = tl.load(beta + tok * stride_beta_token + i_h).to(
                        tl.float32
                    )
                    if APPLY_BETA_SIGMOID:
                        b_beta = tl.sigmoid(b_beta)

                b_state *= b_dec[None, :]
                b_v = (b_v - tl.sum(b_state * b_k[None, :], 1)) * b_beta
                b_state += b_v[:, None] * b_k[None, :]
                b_out = tl.sum(b_state * b_q[None, :], 1)

                tl.store(
                    out + tok * so1 + i_h * V + o_v, b_out.to(out.dtype.element_ty)
                )
                if IS_STATE_TABLE:
                    dest_idx = tl.load(
                        state_indices
                        + i_n * stride_indices_seq
                        + it * stride_indices_tok
                    ).to(tl.int64)
                    bp_st = tl.make_block_ptr(
                        state + dest_idx * ss0 + i_h * (V * K),
                        (V, K),
                        (K, 1),
                        (iv_i32, 0),
                        (BV, BK),
                        (1, 0),
                    )
                    tl.store(bp_st, b_state.to(state.dtype.element_ty))
                elif it == STATIC_STEPS - 1:
                    bp_st = tl.make_block_ptr(
                        state + state_idx * ss0 + i_h * (V * K),
                        (V, K),
                        (K, 1),
                        (iv_i32, 0),
                        (BV, BK),
                        (1, 0),
                    )
                    tl.store(bp_st, b_state.to(state.dtype.element_ty))


@libentry()
@triton.jit(
    do_not_specialize=[
        "N",
        "T",
        "pool",
        "indices_width",
        "scale",
        "lower_bound",
        "stride_beta_token",
        "TOTAL",
    ]
)
def _ascend_kda_fwd_ragged_kernel(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    out,
    state,
    cu_seqlens,
    state_indices,
    num_accepted_tokens,
    scale,
    lower_bound,
    N: tl.int64,
    T: tl.int64,
    pool: tl.int64,
    indices_width: tl.int64,
    stride_beta_token: tl.int64,
    TOTAL: tl.int64,
    META: tl.constexpr,
):
    K: tl.constexpr = META[1]
    V: tl.constexpr = META[2]
    BK: tl.constexpr = META[3]
    BV: tl.constexpr = META[4]
    sq1: tl.constexpr = META[5]
    sk1: tl.constexpr = META[6]
    sv1: tl.constexpr = META[7]
    sg1: tl.constexpr = META[8]
    so1: tl.constexpr = META[9]
    ss0: tl.constexpr = META[10]
    stride_indices_seq: tl.constexpr = META[11]
    stride_indices_tok: tl.constexpr = META[12]
    stride_accepted: tl.constexpr = META[13]
    IS_STATE_TABLE: tl.constexpr = META[14]
    IS_SPEC_DECODING: tl.constexpr = META[15]
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr = META[16]
    USE_GATE_IN_KERNEL: tl.constexpr = META[17]
    APPLY_BETA_SIGMOID: tl.constexpr = META[18]
    HAS_DT_BIAS: tl.constexpr = META[19]
    USE_LOWER_BOUND: tl.constexpr = META[20]
    STATIC_STEPS: tl.constexpr = META[21]
    CHECK_CAP: tl.constexpr = META[22]
    FLAT_CAP: tl.constexpr = META[23]
    CORES: tl.constexpr = META[24]

    if STATIC_STEPS > 0:
        ok = _kda_fwd_is_fast_contig(
            cu_seqlens,
            state_indices,
            N,
            pool,
            stride_indices_seq,
            IS_STATE_TABLE,
            STATIC_STEPS,
            CHECK_CAP,
            FLAT_CAP,
        )
        if ok:
            return

    nv: tl.constexpr = (V + BV - 1) // BV
    FULL_TILE: tl.constexpr = (K == BK) and ((V % BV) == 0)

    core = tl.program_id(0).to(tl.int64)
    o_k = tl.arange(0, BK)
    m_k = o_k < K
    linear = tl.arange(0, BV * BK)

    for pid in range(core, TOTAL, CORES):
        i_v = pid % nv
        i_nh = pid // nv
        i_n = i_nh % N
        i_h = i_nh // N

        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seq_len = eos - bos

        if seq_len > 0:
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = o_v < V

            if IS_SPEC_DECODING:
                init_col = (
                    tl.load(num_accepted_tokens + i_n * stride_accepted).to(tl.int64)
                    - 1
                )
                col_ok = (init_col >= 0) & (init_col < indices_width)
                state_idx = tl.load(
                    state_indices
                    + i_n * stride_indices_seq
                    + init_col * stride_indices_tok,
                    mask=col_ok,
                    other=0,
                ).to(tl.int64)
                valid = col_ok & (state_idx > 0) & (state_idx < pool)
            else:
                state_idx = tl.load(state_indices + i_n * stride_indices_seq).to(
                    tl.int64
                )
                valid = (state_idx > 0) & (state_idx < pool)

            p_out = out + bos * so1 + i_h * V + o_v
            if not valid:
                zero_o = tl.zeros([BV], dtype=out.dtype.element_ty)
                for _ in range(0, seq_len):
                    tl.store(p_out, zero_o, mask=m_v)
                    p_out += so1
            else:
                if FULL_TILE:
                    state_sub = i_h * (V * K) + i_v * BV * K + linear
                    b_state = (
                        tl.load(state + state_idx * ss0 + state_sub)
                        .to(tl.float32)
                        .reshape((BV, BK))
                    )
                else:
                    flat_v = i_v * BV + linear // BK
                    flat_k = linear % BK
                    state_sub = i_h * (V * K) + flat_v * K + flat_k
                    state_mask = (flat_v < V) & (flat_k < K)
                    b_state = (
                        tl.load(
                            state + state_idx * ss0 + state_sub,
                            mask=state_mask,
                            other=0.0,
                        )
                        .to(tl.float32)
                        .reshape((BV, BK))
                    )

                if USE_GATE_IN_KERNEL:
                    b_a = tl.exp(tl.load(A_log + i_h).to(tl.float32))
                    if HAS_DT_BIAS:
                        b_bias = tl.load(
                            dt_bias + i_h * K + o_k, mask=m_k, other=0.0
                        ).to(tl.float32)
                    else:
                        b_bias = tl.zeros([BK], dtype=tl.float32)
                else:
                    b_a = 0.0
                    b_bias = tl.zeros([BK], dtype=tl.float32)

                p_q = q + bos * sq1 + i_h * K + o_k
                p_k = k + bos * sk1 + i_h * K + o_k
                p_v = v + bos * sv1 + i_h * V + o_v
                p_g = g + bos * sg1 + i_h * K + o_k
                p_beta = beta + bos * stride_beta_token + i_h

                for i_t in range(0, seq_len):
                    b_state, b_out = _kda_fwd_token_step(
                        b_state,
                        p_q,
                        p_k,
                        p_v,
                        p_g,
                        p_beta,
                        b_a,
                        b_bias,
                        scale,
                        lower_bound,
                        m_k,
                        m_v,
                        USE_QK_L2NORM_IN_KERNEL,
                        USE_GATE_IN_KERNEL,
                        APPLY_BETA_SIGMOID,
                        USE_LOWER_BOUND,
                    )
                    tl.store(p_out, b_out.to(out.dtype.element_ty), mask=m_v)

                    if IS_STATE_TABLE:
                        col_ok = i_t < indices_width
                        dest_idx = tl.load(
                            state_indices
                            + i_n * stride_indices_seq
                            + i_t * stride_indices_tok,
                            mask=col_ok,
                            other=0,
                        ).to(tl.int64)
                        if col_ok & (dest_idx > 0) & (dest_idx < pool):
                            flat_s = b_state.reshape((BV * BK,)).to(
                                state.dtype.element_ty
                            )
                            if FULL_TILE:
                                tl.store(state + dest_idx * ss0 + state_sub, flat_s)
                            else:
                                tl.store(
                                    state + dest_idx * ss0 + state_sub,
                                    flat_s,
                                    mask=state_mask,
                                )
                    elif i_t == seq_len - 1:
                        flat_s = b_state.reshape((BV * BK,)).to(state.dtype.element_ty)
                        if FULL_TILE:
                            tl.store(state + state_idx * ss0 + state_sub, flat_s)
                        else:
                            tl.store(
                                state + state_idx * ss0 + state_sub,
                                flat_s,
                                mask=state_mask,
                            )

                    p_q += sq1
                    p_k += sk1
                    p_v += sv1
                    p_g += sg1
                    p_beta += stride_beta_token
                    p_out += so1


@triton.jit
def _kda_extract_tok(matrix, t: tl.constexpr, WIDTH: tl.constexpr):
    return tl.reshape(
        tle.dsa.extract_slice(matrix, (t, 0), (1, WIDTH), (1, 1)), (WIDTH,)
    )


@libentry()
@triton.jit(
    do_not_specialize=[
        "pool",
        "indices_width",
        "scale",
        "lower_bound",
    ]
)
def _ascend_kda_fwd_seq_grouped_kernel(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    out,
    state,
    cu_seqlens,
    state_indices,
    num_accepted_tokens,
    scale,
    lower_bound,
    pool: tl.int64,
    indices_width: tl.int64,
    META: tl.constexpr,
):
    H: tl.constexpr = META[0]
    N_SEQS: tl.constexpr = META[1]
    STATIC_STEPS: tl.constexpr = META[2]
    CORES_PER_SEQ: tl.constexpr = META[3]
    H_PAD: tl.constexpr = META[4]
    sq1: tl.constexpr = META[5]
    sk1: tl.constexpr = META[6]
    sv1: tl.constexpr = META[7]
    sg1: tl.constexpr = META[8]
    sb1: tl.constexpr = META[9]
    so1: tl.constexpr = META[10]
    ss0: tl.constexpr = META[11]
    stride_indices_seq: tl.constexpr = META[12]
    stride_indices_tok: tl.constexpr = META[13]
    stride_accepted: tl.constexpr = META[14]
    IS_STATE_TABLE: tl.constexpr = META[15]
    IS_SPEC_DECODING: tl.constexpr = META[16]
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr = META[17]
    USE_GATE_IN_KERNEL: tl.constexpr = META[18]
    APPLY_BETA_SIGMOID: tl.constexpr = META[19]
    HAS_DT_BIAS: tl.constexpr = META[20]
    USE_LOWER_BOUND: tl.constexpr = META[21]
    STAGE_OUTPUT: tl.constexpr = META[22]
    STORE_EARLY: tl.constexpr = META[23]
    SKEW_SEQ: tl.constexpr = META[24]

    pid = tl.program_id(0)
    seq = (pid % N_SEQS).to(tl.int64)
    rank = pid // N_SEQS

    bos = tl.load(cu_seqlens + seq).to(tl.int64)
    eos = tl.load(cu_seqlens + seq + 1).to(tl.int64)
    steps = tl.arange(0, STATIC_STEPS)

    if IS_SPEC_DECODING:
        ac = tl.load(num_accepted_tokens + seq * stride_accepted).to(tl.int64) - 1
        col_ok = (ac >= 0) & (ac < indices_width)
        source = tl.load(
            state_indices + seq * stride_indices_seq + ac * stride_indices_tok,
            mask=col_ok,
            other=0,
        ).to(tl.int64)
        src_valid = col_ok & (source > 0) & (source < pool)
    else:
        source = tl.load(state_indices + seq * stride_indices_seq).to(tl.int64)
        src_valid = (source > 0) & (source < pool)

    if IS_STATE_TABLE:
        slot_m = steps < indices_width
        slots = tl.load(
            state_indices + seq * stride_indices_seq + steps * stride_indices_tok,
            mask=slot_m,
            other=0,
        )
        slots_i64 = slots.to(tl.int64)
        slots_ok = (STATIC_STEPS <= indices_width) & (
            tl.sum(((slots_i64 <= 0) | (slots_i64 >= pool)).to(tl.int32), 0) == 0
        )
    else:
        slots_ok = True

    fast = (eos - bos == STATIC_STEPS) & src_valid & slots_ok
    keys = tl.arange(0, 128)

    if fast:
        tokens = bos + steps
        hh = tl.arange(0, H_PAD)
        hm = hh < H
        raw_beta = tl.load(
            beta + tokens[:, None] * sb1 + hh[None, :],
            mask=hm[None, :],
            other=0.0,
        ).to(tl.float32)
        all_beta = tl.sigmoid(raw_beta) if APPLY_BETA_SIGMOID else raw_beta
        if USE_GATE_IN_KERNEL:
            all_a = tl.exp(tl.load(A_log + hh, mask=hm, other=0.0).to(tl.float32))

        N_ITERS: tl.constexpr = H // CORES_PER_SEQ
        H_FULL: tl.constexpr = N_ITERS * CORES_PER_SEQ

        for k_it in range(0, N_ITERS):
            if SKEW_SEQ > 0 and N_ITERS > 1:
                head = (
                    (k_it + seq.to(tl.int32) * SKEW_SEQ) % N_ITERS
                ) * CORES_PER_SEQ + rank
            else:
                head = k_it * CORES_PER_SEQ + rank
            ix = head * 128 + keys
            flat = head * 16384 + tl.arange(0, 16384)

            qf = tl.load(q + tokens[:, None] * sq1 + ix[None, :]).to(tl.float32)
            kf = tl.load(k + tokens[:, None] * sk1 + ix[None, :]).to(tl.float32)
            gf = tl.load(g + tokens[:, None] * sg1 + ix[None, :]).to(tl.float32)

            if USE_GATE_IN_KERNEL:
                aval = tle.dsa.extract_element(all_a, (head,))
                x = (
                    gf + tl.load(dt_bias + ix).to(tl.float32)[None, :]
                    if HAS_DT_BIAS
                    else gf
                )
                if USE_LOWER_BOUND:
                    g_act = lower_bound * tl.sigmoid(aval * x)
                else:
                    xc = tl.minimum(x, 20.0)
                    ms = tl.maximum(xc, 0.0)
                    sp = ms + tl.log(tl.exp(-ms) + tl.exp(xc - ms))
                    g_act = -aval * tl.where(x > 20.0, x, sp)
                decay = tl.exp(g_act)
            else:
                decay = tl.exp(gf)

            if USE_QK_L2NORM_IN_KERNEL:
                qn = qf * tl.rsqrt(tl.sum(qf * qf, 1) + 1e-6)[:, None] * scale
                kn = kf * tl.rsqrt(tl.sum(kf * kf, 1) + 1e-6)[:, None]
            else:
                qn = qf * scale
                kn = kf

            if STAGE_OUTPUT:
                values = tl.load(v + tokens[:, None] * sv1 + ix[None, :]).to(tl.float32)
                outputs = tl.full((STATIC_STEPS, 128), 0.0, tl.float32)

            s = tl.load(state + source * ss0 + flat).to(tl.float32).reshape((128, 128))

            for it in tl.static_range(0, STATIC_STEPS):
                kt = _kda_extract_tok(kn, it, 128)
                s = s * _kda_extract_tok(decay, it, 128)[None, :]
                if STAGE_OUTPUT:
                    vt = _kda_extract_tok(values, it, 128)
                else:
                    vt = tl.load(v + (bos + it) * sv1 + ix).to(tl.float32)
                bt = tle.dsa.extract_element(all_beta, (it, head))
                delta = (vt - tl.sum(s * kt[None, :], 1)) * bt
                s = s + delta[:, None] * kt[None, :]
                if IS_STATE_TABLE:
                    dst = tle.dsa.extract_element(slots, (it,)).to(tl.int64)
                    if STORE_EARLY:
                        tl.store(
                            state + dst * ss0 + flat,
                            s.reshape((16384,)).to(state.dtype.element_ty),
                        )
                y = tl.sum(s * _kda_extract_tok(qn, it, 128)[None, :], 1)
                if IS_STATE_TABLE:
                    if not STORE_EARLY:
                        tl.store(
                            state + dst * ss0 + flat,
                            s.reshape((16384,)).to(state.dtype.element_ty),
                        )
                elif it == STATIC_STEPS - 1:
                    tl.store(
                        state + source * ss0 + flat,
                        s.reshape((16384,)).to(state.dtype.element_ty),
                    )
                if STAGE_OUTPUT:
                    outputs = tle.dsa.insert_slice(
                        outputs, y.reshape((1, 128)), (it, 0), (1, 128), (1, 1)
                    )
                else:
                    tl.store(out + (bos + it) * so1 + ix, y.to(out.dtype.element_ty))

            if STAGE_OUTPUT:
                tl.store(
                    out + tokens[:, None] * so1 + ix[None, :],
                    outputs.to(out.dtype.element_ty),
                )

        if H_FULL < H:
            if rank < 4:
                vs = rank * 32 + tl.arange(0, 32)
                for head in range(H_FULL, H):
                    ix = head * 128 + keys
                    vi = head * 128 + vs
                    flat32 = head * 16384 + rank * 4096 + tl.arange(0, 4096)

                    qf = tl.load(q + tokens[:, None] * sq1 + ix[None, :]).to(tl.float32)
                    kf = tl.load(k + tokens[:, None] * sk1 + ix[None, :]).to(tl.float32)
                    gf = tl.load(g + tokens[:, None] * sg1 + ix[None, :]).to(tl.float32)

                    if USE_GATE_IN_KERNEL:
                        aval = tle.dsa.extract_element(all_a, (head,))
                        x = (
                            gf + tl.load(dt_bias + ix).to(tl.float32)[None, :]
                            if HAS_DT_BIAS
                            else gf
                        )
                        if USE_LOWER_BOUND:
                            g_act = lower_bound * tl.sigmoid(aval * x)
                        else:
                            xc = tl.minimum(x, 20.0)
                            ms = tl.maximum(xc, 0.0)
                            sp = ms + tl.log(tl.exp(-ms) + tl.exp(xc - ms))
                            g_act = -aval * tl.where(x > 20.0, x, sp)
                        decay = tl.exp(g_act)
                    else:
                        decay = tl.exp(gf)

                    if USE_QK_L2NORM_IN_KERNEL:
                        qn = qf * tl.rsqrt(tl.sum(qf * qf, 1) + 1e-6)[:, None] * scale
                        kn = kf * tl.rsqrt(tl.sum(kf * kf, 1) + 1e-6)[:, None]
                    else:
                        qn = qf * scale
                        kn = kf

                    if STAGE_OUTPUT:
                        val32 = tl.load(v + tokens[:, None] * sv1 + vi[None, :]).to(
                            tl.float32
                        )
                        out32 = tl.full((STATIC_STEPS, 32), 0.0, tl.float32)

                    s32 = (
                        tl.load(state + source * ss0 + flat32)
                        .to(tl.float32)
                        .reshape((32, 128))
                    )

                    for it in tl.static_range(0, STATIC_STEPS):
                        kt = _kda_extract_tok(kn, it, 128)
                        s32 = s32 * _kda_extract_tok(decay, it, 128)[None, :]
                        if STAGE_OUTPUT:
                            vt32 = _kda_extract_tok(val32, it, 32)
                        else:
                            vt32 = tl.load(v + (bos + it) * sv1 + vi).to(tl.float32)
                        bt = tle.dsa.extract_element(all_beta, (it, head))
                        delta32 = (vt32 - tl.sum(s32 * kt[None, :], 1)) * bt
                        s32 = s32 + delta32[:, None] * kt[None, :]
                        if IS_STATE_TABLE:
                            dst = tle.dsa.extract_element(slots, (it,)).to(tl.int64)
                            if STORE_EARLY:
                                tl.store(
                                    state + dst * ss0 + flat32,
                                    s32.reshape((4096,)).to(state.dtype.element_ty),
                                )
                        y32 = tl.sum(s32 * _kda_extract_tok(qn, it, 128)[None, :], 1)
                        if IS_STATE_TABLE:
                            if not STORE_EARLY:
                                tl.store(
                                    state + dst * ss0 + flat32,
                                    s32.reshape((4096,)).to(state.dtype.element_ty),
                                )
                        elif it == STATIC_STEPS - 1:
                            tl.store(
                                state + source * ss0 + flat32,
                                s32.reshape((4096,)).to(state.dtype.element_ty),
                            )
                        if STAGE_OUTPUT:
                            out32 = tle.dsa.insert_slice(
                                out32, y32.reshape((1, 32)), (it, 0), (1, 32), (1, 1)
                            )
                        else:
                            tl.store(
                                out + (bos + it) * so1 + vi,
                                y32.to(out.dtype.element_ty),
                            )

                    if STAGE_OUTPUT:
                        tl.store(
                            out + tokens[:, None] * so1 + vi[None, :],
                            out32.to(out.dtype.element_ty),
                        )
    else:
        seq_len = eos - bos
        if seq_len > 0:
            for head in range(rank, H, CORES_PER_SEQ):
                ix = head * 128 + keys
                for tile in range(0, 4):
                    vi = head * 128 + tile * 32 + tl.arange(0, 32)
                    if not src_valid:
                        z32 = tl.zeros([32], dtype=out.dtype.element_ty)
                        for t in range(bos, eos):
                            tl.store(out + t * so1 + vi, z32)
                    else:
                        flat32 = head * 16384 + tile * 4096 + tl.arange(0, 4096)
                        b_state = (
                            tl.load(state + source * ss0 + flat32)
                            .to(tl.float32)
                            .reshape((32, 128))
                        )
                        if USE_GATE_IN_KERNEL:
                            b_a = tl.exp(tl.load(A_log + head).to(tl.float32))
                            if HAS_DT_BIAS:
                                b_bias = tl.load(dt_bias + ix).to(tl.float32)
                        for i_t in range(0, seq_len):
                            tok = bos + i_t
                            qt = tl.load(q + tok * sq1 + ix).to(tl.float32)
                            kt = tl.load(k + tok * sk1 + ix).to(tl.float32)
                            if USE_QK_L2NORM_IN_KERNEL:
                                qt = qt * tl.rsqrt(tl.sum(qt * qt, 0) + 1e-6) * scale
                                kt = kt * tl.rsqrt(tl.sum(kt * kt, 0) + 1e-6)
                            else:
                                qt = qt * scale
                            gt = tl.load(g + tok * sg1 + ix).to(tl.float32)
                            if USE_GATE_IN_KERNEL:
                                x = gt + b_bias if HAS_DT_BIAS else gt
                                if USE_LOWER_BOUND:
                                    gt = lower_bound * tl.sigmoid(b_a * x)
                                else:
                                    xc = tl.minimum(x, 20.0)
                                    ms = tl.maximum(xc, 0.0)
                                    sp = ms + tl.log(tl.exp(-ms) + tl.exp(xc - ms))
                                    gt = -b_a * tl.where(x > 20.0, x, sp)
                            b_state = b_state * tl.exp(gt)[None, :]
                            vt = tl.load(v + tok * sv1 + vi).to(tl.float32)
                            bt = tl.load(beta + tok * sb1 + head).to(tl.float32)
                            if APPLY_BETA_SIGMOID:
                                bt = tl.sigmoid(bt)
                            delta = (vt - tl.sum(b_state * kt[None, :], 1)) * bt
                            b_state = b_state + delta[:, None] * kt[None, :]
                            tl.store(
                                out + tok * so1 + vi,
                                tl.sum(b_state * qt[None, :], 1).to(
                                    out.dtype.element_ty
                                ),
                            )
                            if IS_STATE_TABLE:
                                col_m = i_t < indices_width
                                dst = tl.load(
                                    state_indices
                                    + seq * stride_indices_seq
                                    + i_t * stride_indices_tok,
                                    mask=col_m,
                                    other=0,
                                ).to(tl.int64)
                                if col_m & (dst > 0) & (dst < pool):
                                    tl.store(
                                        state + dst * ss0 + flat32,
                                        b_state.reshape((4096,)).to(
                                            state.dtype.element_ty
                                        ),
                                    )
                            elif i_t == seq_len - 1:
                                tl.store(
                                    state + source * ss0 + flat32,
                                    b_state.reshape((4096,)).to(state.dtype.element_ty),
                                )


@lru_cache(maxsize=1)
def _ascend_tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "tiny": (32, 1, 1),
        "mid": (64, 1, 1),
        "wide": (128, 1, 1),
    }
    for prof in tuple(policies):
        cfgs = runtime.get_tuned_config(f"fused_recurrent_kda_fwd_{prof}") or []
        if cfgs:
            cfg = cfgs[0]
            bv = int((cfg.kwargs or {}).get("BV", 0))
            if bv > 0:
                policies[prof] = (bv, int(cfg.num_warps), int(cfg.num_stages))
    return policies


def _select_ascend_launch_params(
    N: int,
    H: int,
    K: int,
    BK: int,
    V: int,
    s_strides: tuple[int, ...],
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    fast_layout = (
        K == BK and V == max_bv and s_strides[0] % 16 == 0 and s_strides[1] % 16 == 0
    )
    if not fast_layout:
        return min(max_bv, 8), 1, 1
    ub_cap_bv = 128 if BK <= 128 else 64
    max_bv = min(max_bv, ub_cap_bv)
    policies = _ascend_tuned_policies()
    nh = N * H
    if nh < 40:
        bv, w, s = policies["tiny"]
    elif nh < 160:
        bv, w, s = policies["mid"]
    else:
        bv, w, s = policies["wide"]
    return min(max_bv, bv), w, s


@lru_cache(maxsize=512, typed=True)
def _resolve_ascend_kda_fwd_plan(
    q_meta: tuple,
    k_meta: tuple,
    v_meta: tuple,
    g_meta: tuple,
    b_meta: tuple,
    h0_meta: tuple | None,
    cu_meta: tuple | None,
    idx_meta: tuple | None,
    acc_meta: tuple | None,
    A_meta: tuple | None,
    dt_meta: tuple | None,
    out_meta: tuple | None,
    scale: float | None,
    inplace_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    lower_bound: float | None,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
) -> tuple:
    plan = _resolve_kda_fwd_plan(
        q_meta,
        k_meta,
        v_meta,
        g_meta,
        b_meta,
        h0_meta,
        cu_meta,
        idx_meta,
        acc_meta,
        A_meta,
        dt_meta,
        out_meta,
        scale,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        lower_bound,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel,
    )
    (
        is_empty,
        out_shape,
        out_dtype,
        _grid,
        meta,
        _launch_cfg,
        N,
        T,
        pool,
        indices_width,
        scale_f,
        lb_f,
    ) = plan
    if is_empty:
        return (
            True,
            out_shape,
            out_dtype,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            0,
            0,
            N,
            0,
            pool,
            indices_width,
            scale_f,
            lb_f,
            0,
        )

    assert h0_meta is not None and cu_meta is not None and idx_meta is not None
    H, K, V, BK = meta[0], meta[1], meta[2], meta[3]
    stride_indices_seq, stride_indices_tok = meta[11], meta[12]
    is_state_table, is_spec_decoding = meta[14], meta[15]
    has_dt_bias = meta[19]
    bv, num_warps, uni_stages = _select_ascend_launch_params(N, H, K, BK, V, h0_meta[1])
    dev = q_meta[3]
    vcores = _vector_core_count(dev.index)

    static_steps = 0
    btok = 1
    check_cap = 16
    flat_cap = 16
    if (
        (K == BK)
        and (V % bv == 0)
        and h0_meta[1][0] % 16 == 0
        and h0_meta[1][1] % 16 == 0
        and cu_meta[2] == torch.int32
        and cu_meta[1][0] == 1
        and 0 < N <= 1024
        and T > 0
        and T % N == 0
    ):
        cand = T // N
        contig_table_ok = (not is_state_table) or (
            idx_meta[2] == torch.int32
            and cand <= indices_width
            and stride_indices_tok == 1
            and stride_indices_seq >= cand
            and N * stride_indices_seq <= 4096
            and pool < 0x7FFFFFFF
        )
        if 1 <= cand <= 4 and contig_table_ok:
            static_steps = cand
            btok = max(1, triton.next_power_of_2(cand))
            check_cap = max(16, triton.next_power_of_2(N))
            if is_state_table:
                flat_cap = max(16, triton.next_power_of_2(N * stride_indices_seq))

    seq_grid = None
    seq_meta = None
    if (
        HAS_TLE_SLICE
        and static_steps in (2, 4)
        and K == 128
        and V == 128
        and H >= 64
        and 0 < N <= vcores
        and vcores % N == 0
        and (vcores // N) >= 4
        and q_meta[1][-2:] == (128, 1)
        and k_meta[1][-2:] == (128, 1)
        and v_meta[1][-2:] == (128, 1)
        and g_meta[1][-2:] == (128, 1)
        and b_meta[1][-1] == 1
        and (out_meta is None or out_meta[1][-2:] == (128, 1))
        and h0_meta[1][1:] == (16384, 128, 1)
        and h0_meta[1][0] % 16 == 0
        and idx_meta[2] == torch.int32
        and (
            not is_spec_decoding
            or (acc_meta is not None and acc_meta[2] in (torch.int32, torch.int64))
        )
        and (
            not use_gate_in_kernel
            or (
                A_meta is not None
                and A_meta[1][0] == 1
                and (not has_dt_bias or (dt_meta is not None and dt_meta[1][-1] == 1))
            )
        )
    ):
        cores_per_seq = vcores // N
        h_pad = max(16, triton.next_power_of_2(H))
        stage_out = (out_dtype != torch.float32) and (h0_meta[2] != torch.float32)
        store_early = stage_out
        skew_seq = 3 if stage_out else 2
        seq_grid = (vcores,)
        seq_meta = (
            H,
            N,
            static_steps,
            cores_per_seq,
            h_pad,
            meta[5],
            meta[6],
            meta[7],
            meta[8],
            b_meta[1][1],
            meta[9],
            meta[10],
            stride_indices_seq,
            stride_indices_tok,
            meta[13],
            is_state_table,
            is_spec_decoding,
            meta[16],
            meta[17],
            meta[18],
            has_dt_bias,
            meta[20],
            stage_out,
            store_early,
            skew_seq,
            num_warps,
            uni_stages,
        )

    uni_grid = None
    uni_meta = None
    uni_blocks = 0
    uni_extra = 0
    if static_steps > 0:
        uni_bv = min(bv, 64) if static_steps >= 2 else bv
        nv_uni = V // uni_bv
        tot_uni = nv_uni * N * H
        stage_tokens = (
            HAS_TLE_SLICE and static_steps >= 2 and uni_bv <= 64 and BK <= 128
        )
        uni_cores = min(tot_uni, vcores)
        uni_blocks, uni_extra = divmod(tot_uni, uni_cores)
        uni_grid = (uni_cores,)
        uni_meta = (
            meta[:4]
            + (uni_bv,)
            + meta[5:21]
            + (
                static_steps,
                btok,
                check_cap,
                flat_cap,
                stage_tokens,
                num_warps,
                uni_stages,
            )
        )

    rag_bv = min(bv, 64 if BK <= 128 else 32)
    nv_rag = (V + rag_bv - 1) // rag_bv
    tot_rag = nv_rag * N * H
    rag_cap = 8 if static_steps > 0 else vcores
    rag_cores = min(tot_rag, rag_cap)
    rag_grid = (rag_cores,)
    rag_meta = (
        meta[:4]
        + (rag_bv,)
        + meta[5:21]
        + (static_steps, check_cap, flat_cap, rag_cores, num_warps, uni_stages)
    )

    return (
        False,
        out_shape,
        out_dtype,
        seq_grid,
        seq_meta,
        uni_grid,
        uni_meta,
        rag_grid,
        rag_meta,
        (num_warps, uni_stages),
        uni_blocks,
        uni_extra,
        N,
        T,
        pool,
        indices_width,
        scale_f,
        lb_f,
        tot_rag,
    )


def fused_recurrent_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_ASCEND FUSED_RECURRENT_KDA_FWD")
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v, g, beta)):
        raise ValueError("q, k, v, g, and beta must be torch.Tensor.")
    for opt_t in (
        initial_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        A_log,
        dt_bias,
        out,
    ):
        if opt_t is not None and not isinstance(opt_t, torch.Tensor):
            raise ValueError("Optional tensor arguments must be torch.Tensor or None.")
    if isinstance(scale, bool) or (
        use_gate_in_kernel and isinstance(lower_bound, bool)
    ):
        raise ValueError("`scale` and `lower_bound` must not be bool.")

    if torch.is_grad_enabled():
        grad_inputs = (
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            A_log if use_gate_in_kernel else None,
            dt_bias if use_gate_in_kernel else None,
            out,
        )
        if any(t is not None and t.requires_grad for t in grad_inputs):
            raise NotImplementedError("fused_recurrent_kda_fwd is inference-only.")

    (
        is_empty,
        out_shape,
        out_dtype,
        seq_grid,
        seq_meta,
        uni_grid,
        uni_meta,
        rag_grid,
        rag_meta,
        launch_cfg,
        uni_blocks,
        uni_extra,
        N,
        T,
        pool,
        indices_width,
        scale_f,
        lb_f,
        tot_rag,
    ) = _resolve_ascend_kda_fwd_plan(
        _tensor_meta(q),
        _tensor_meta(k),
        _tensor_meta(v),
        _tensor_meta(g),
        _tensor_meta(beta),
        _tensor_meta(initial_state),
        _tensor_meta(cu_seqlens),
        _tensor_meta(ssm_state_indices),
        _tensor_meta(num_accepted_tokens),
        _tensor_meta(A_log) if use_gate_in_kernel else None,
        _tensor_meta(dt_bias) if use_gate_in_kernel else None,
        _tensor_meta(out),
        scale,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        lower_bound if use_gate_in_kernel else None,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel,
    )

    dev = q.device
    if out is None:
        out = torch.empty(out_shape, dtype=out_dtype, device=dev)
    if is_empty:
        return out, initial_state

    A_arg = A_log if (use_gate_in_kernel and A_log is not None) else q
    dt_arg = dt_bias if (use_gate_in_kernel and dt_bias is not None) else q
    acc_arg = num_accepted_tokens if num_accepted_tokens is not None else cu_seqlens
    beta_s1 = beta.stride(1)
    num_warps, num_stages = launch_cfg
    with torch_device_fn.device(dev):
        if seq_grid is not None and seq_meta not in _UB_FALLBACK_SEQ_META:
            try:
                _ascend_kda_fwd_seq_grouped_kernel[seq_grid](
                    q,
                    k,
                    v,
                    g,
                    beta,
                    A_arg,
                    dt_arg,
                    out,
                    initial_state,
                    cu_seqlens,
                    ssm_state_indices,
                    acc_arg,
                    scale_f,
                    lb_f,
                    pool,
                    indices_width,
                    seq_meta,
                    num_warps=num_warps,
                    num_stages=num_stages,
                    multibuffer=False,
                    enable_fp_fusion=False,
                )
                return out, initial_state
            except _UB_OVERFLOW_ERRORS as exc:
                if "ub overflow" not in str(exc).lower():
                    raise
                _UB_FALLBACK_SEQ_META.add(seq_meta)

        uni_ran = False
        if uni_grid is not None and uni_meta not in _UB_FALLBACK_UNI_META:
            try:
                _ascend_kda_fwd_uniform_kernel[uni_grid](
                    q,
                    k,
                    v,
                    g,
                    beta,
                    A_arg,
                    dt_arg,
                    out,
                    initial_state,
                    cu_seqlens,
                    ssm_state_indices,
                    acc_arg,
                    scale_f,
                    lb_f,
                    N,
                    pool,
                    indices_width,
                    beta_s1,
                    uni_blocks,
                    uni_extra,
                    uni_meta,
                    num_warps=num_warps,
                    num_stages=num_stages,
                    enable_fp_fusion=False,
                )
                uni_ran = True
            except _UB_OVERFLOW_ERRORS as exc:
                if "ub overflow" not in str(exc).lower():
                    raise
                _UB_FALLBACK_UNI_META.add(uni_meta)
        if not uni_ran and rag_meta[21] > 0:
            vcores = _vector_core_count(dev.index)
            rag_cores = min(tot_rag, vcores)
            rag_grid = (rag_cores,)
            rag_meta = (
                rag_meta[:21]
                + (0,)
                + rag_meta[22:24]
                + (rag_cores, num_warps, num_stages)
            )
        _ascend_kda_fwd_ragged_kernel[rag_grid](
            q,
            k,
            v,
            g,
            beta,
            A_arg,
            dt_arg,
            out,
            initial_state,
            cu_seqlens,
            ssm_state_indices,
            acc_arg,
            scale_f,
            lb_f,
            N,
            T,
            pool,
            indices_width,
            beta_s1,
            tot_rag,
            rag_meta,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
    return out, initial_state


__all__ = ["fused_recurrent_kda_fwd"]
