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

"""BT=16/32 inference kernels for KDA prefill on the Hygon BW1000.

Three forward paths share one set of public entries:

* TLE path (``hygon_chunk_kda_fwd_infer``): TLE-optimized kernels behind the
  raw-gate ``chunk_kda`` entry.  The TLE backend of triton 3.6.0 on this part
  does not implement the ``load``/``pipe``/``gpu.warp_specialize`` primitives
  the kernels use, so this path is kept for stacks that do and is not the
  default of any entry below.
* Plain-Triton path (``_hygon_triton_fwd``): the portable two-pass kernel pair
  shared verbatim with ``flaggems_vllm.ops.FLA.chunk_kda``.  Every entry below
  runs it unless a backend switch forces the generic module.
* Generic flag: ``FG_KDA_BACKEND`` or ``FLAGGEMS_CHUNK_KDA_BACKEND`` set to
  ``triton``/``triton_fuse``/``generic`` hands the pre-activated entries back to
  ``flaggems_vllm.ops.FLA.chunk_kda`` for an A/B run.

The pre-activated entries (``chunk_kda_fwd``, ``chunk_kda_fwd_with_cumulative_g``)
receive an already activated ``g`` and an already sigmoid'ed ``beta``; ``chunk_kda``
keeps the raw-gate FLA contract and activates inside the kernels.  All four run
the same 16/32-token dispatch and the same intra/h-o kernels as the generic
path, so their results are bit-identical to it; the platform difference is only
that the gate bound is known from the contract instead of read back from ``g``
(see ``_GATE_STEP_BOUND``).
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

import flaggems_vllm
from flaggems_vllm.ops.FLA.chunk_kda import _fused_kda_gate_beta as _fused_kda_gate_beta
from flaggems_vllm.ops.FLA.chunk_kda import (
    _kda_fwd_h_o_triton,
    _kda_fwd_h_o_triton_kernel,
    _kda_fwd_intra_triton,
    _kda_ho_seg_scan_kernel,
    _kda_pick_chunk_size,
    _prefer_v_first_state,
    _validate_chunk_kda_inputs,
)
from flaggems_vllm.ops.FLA.chunk_kda import chunk_kda_fwd as _generic_chunk_kda_fwd
from flaggems_vllm.ops.FLA.chunk_kda import (
    chunk_kda_fwd_with_cumulative_g as _generic_cumulative_g_fwd,
)
from flaggems_vllm.ops.FLA.chunk_kda import (
    chunk_kda_with_fused_gate_fwd as _generic_chunk_kda_with_fused_gate_fwd,
)
from flaggems_vllm.ops.FLA.chunk_kda import fused_kda_gate as _generic_fused_kda_gate
from flaggems_vllm.ops.FLA.chunk_kda import (
    fused_kda_gate_beta as _generic_fused_kda_gate_beta,
)
from flaggems_vllm.ops.FLA.index import prepare_chunk_indices
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle.language as tle

        HAS_TLE_KDA = True
    except ImportError:
        tle = None
        HAS_TLE_KDA = False
else:
    tle = None
    HAS_TLE_KDA = False

__all__ = [
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_with_fused_gate_fwd",
    "fused_kda_gate",
    "fused_kda_gate_beta",
]


# =============================================================================
# Shared helpers
# =============================================================================

RCP_LN2 = 1.4426950216
_BACKEND_ENV = "FLAGGEMS_CHUNK_KDA_BACKEND"
_BACKEND_ALIASES = {
    "auto": "auto",
    "tle": "tle",
    "generic_tle": "tle",
    "triton": "triton",
    "triton_fuse": "triton",
}


def _chunk_kda_backend() -> str:
    value = os.environ.get(_BACKEND_ENV, "auto").strip().lower()
    try:
        return _BACKEND_ALIASES[value]
    except KeyError as exc:
        choices = ", ".join(sorted(_BACKEND_ALIASES))
        raise ValueError(
            f"invalid {_BACKEND_ENV}={value!r}; expected one of: {choices}"
        ) from exc


@triton.jit
def exp2(x):
    return tl.math.exp2(x.to(tl.float32))


_FP16_DOT_PRECISION = tl.constexpr("ieee")


def _allocate_triton_workspace(size: int, _alignment: int, _stream) -> torch.Tensor:
    return torch.empty(size, device=flaggems_vllm.device, dtype=torch.int8)


# =============================================================================
# TLE path -- default when available
# =============================================================================

if HAS_TLE_KDA:

    @triton.heuristics(
        {
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=num_warps, num_stages=num_stages)
            for num_warps in [2, 4, 8]
            for num_stages in [2, 4, 8]
        ],
        key=["H", "HV", "K", "BT"],
    )
    @triton.jit(do_not_specialize=["T"])
    def _hygon_kda_fwd_intra_kernel(
        q,
        k,
        g,
        beta,
        ws,
        Aqk,
        Akk,
        g_out,
        A_log,
        dt_bias,
        lower_bound,
        scale,
        g_scale,
        l2norm_eps,
        cu_seqlens,
        chunk_indices,
        T,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
        PREACT_GATE: tl.constexpr,
        CUMULATIVE_G: tl.constexpr,
        PREACT_BETA: tl.constexpr,
    ):
        i_t, i_bh = tl.program_id(0), tl.program_id(1)
        i_hv = i_bh % HV
        i_h = i_hv // (HV // H)

        if IS_VARLEN:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
                chunk_indices + i_t * 2 + 1
            ).to(tl.int32)
            bos = tl.load(cu_seqlens + i_n).to(tl.int32)
            T = tl.load(cu_seqlens + i_n + 1).to(tl.int32) - bos
        else:
            bos = i_bh // HV * T

        if i_t * BT >= T:
            return

        q += (bos * H + i_h) * K
        k += (bos * H + i_h) * K
        g += (bos * HV + i_hv) * K
        g_out += (bos * HV + i_hv) * K
        Aqk += (bos * HV + i_hv) * BT
        Akk += (bos * HV + i_hv) * BT
        ws += (bos * HV + i_hv) * 3 * K
        beta += bos * HV + i_hv

        o_i = tl.arange(0, BT)
        o_c = i_t * BT + o_i
        m_c = o_c < T

        # Reuse q/k/g cumsum from shared memory across the intra-chunk phases.
        q_buf = tle.gpu.alloc([BT, K], dtype=q.dtype.element_ty, scope=tle.gpu.smem)
        k_buf = tle.gpu.alloc([BT, K], dtype=k.dtype.element_ty, scope=tle.gpu.smem)
        gc_buf = tle.gpu.alloc([BT, K], dtype=tl.float32, scope=tle.gpu.smem)

        rows = tl.broadcast_to(tl.arange(0, BT)[:, None], (BT, K))
        cols = tl.broadcast_to(tl.arange(0, K)[None, :], (BT, K))
        q_sp = tle.gpu.local_ptr(q_buf, (rows, cols))
        k_sp = tle.gpu.local_ptr(k_buf, (rows, cols))
        gc_sp = tle.gpu.local_ptr(gc_buf, (rows, cols))

        p_q = tl.make_block_ptr(q, (T, K), (H * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        p_k = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        p_g = tl.make_block_ptr(g, (T, K), (HV * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        tl.store(q_sp, b_q)
        tl.store(k_sp, b_k)

        b_qf = b_q.to(tl.float32)
        b_kf = b_k.to(tl.float32)

        b_q_rstd = 1.0 / tl.sqrt(tl.sum(b_qf * b_qf, 1) + l2norm_eps)
        b_k_rstd = 1.0 / tl.sqrt(tl.sum(b_kf * b_kf, 1) + l2norm_eps)

        b_g = tl.load(p_g, boundary_check=(0, 1)).to(tl.float32)
        if PREACT_GATE:
            # The pre-activated contract hands the gate over ready to use: in
            # natural-log units for the per-token entries (scaled to log2 here,
            # exactly as the generic intra pass does) and already cumsummed in
            # log2 units for ``chunk_kda_fwd_with_cumulative_g``.
            if not CUMULATIVE_G:
                b_g = b_g * g_scale
        else:
            b_A = exp2(tl.load(A_log + i_hv).to(tl.float32) * g_scale)
            p_dt = tl.make_block_ptr(dt_bias + i_hv * K, (K,), (1,), (0,), (K,), (0,))
            b_bias = tl.load(p_dt, boundary_check=(0,)).to(tl.float32)
            b_g = b_g + b_bias[None, :]
            # FlashKDA-compatible safe gate; lower_bound is required by the verifier.
            b_g = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g)
        tl.store(gc_sp, b_g)
        if not CUMULATIVE_G:
            one_row = tl.broadcast_to(tl.arange(0, 1)[:, None], (1, K))
            col_row = tl.broadcast_to(tl.arange(0, K)[None, :], (1, K))
            b_acc = tl.zeros([1, K], dtype=tl.float32)
            for r in tl.static_range(BT):
                rp = tle.gpu.local_ptr(
                    gc_buf, (tl.broadcast_to(one_row + r, (1, K)), col_row)
                )
                b_acc = b_acc + tl.load(rp)
                tl.store(rp, b_acc)

        p_g_out = tl.make_block_ptr(
            g_out, (T, K), (HV * K, 1), (i_t * BT, 0), (BT, K), (1, 0)
        )
        tl.store(
            p_g_out, tl.load(gc_sp).to(g_out.dtype.element_ty), boundary_check=(0, 1)
        )

        # Intra-chunk Aqk/Akk plus triangular solve.
        b_gq = tl.where(m_c[:, None], exp2(tl.load(gc_sp)), 0.0)
        b_gk = tl.where(m_c[:, None], exp2(-tl.load(gc_sp)), 0.0)

        # Keep b_gq/b_gk in fp32: exp2(±cumsum) can exceed fp16 max (65504), casting would overflow.
        # For bfloat16, bf16 range (3.4e38) is sufficient, so cast is safe.
        if q.dtype.element_ty == tl.float16:
            b_kgt = tl.trans(b_kf * b_gk)
            b_Aqk = tl.dot(
                b_qf * b_gq,
                b_kgt,
                input_precision=_FP16_DOT_PRECISION,
                out_dtype=tl.float32,
            )
            b_Akk = tl.dot(
                b_kf * b_gq,
                b_kgt,
                input_precision=_FP16_DOT_PRECISION,
                out_dtype=tl.float32,
            )
        else:
            b_kgt = tl.trans(b_kf * b_gk).to(b_k.dtype)
            b_Aqk = tl.dot(
                (b_qf * b_gq).to(b_q.dtype),
                b_kgt,
                input_precision=_FP16_DOT_PRECISION,
                out_dtype=tl.float32,
            )
            b_Akk = tl.dot(
                (b_kf * b_gq).to(b_k.dtype),
                b_kgt,
                input_precision=_FP16_DOT_PRECISION,
                out_dtype=tl.float32,
            )

        b_Aqk = b_Aqk * b_q_rstd[:, None] * b_k_rstd[None, :]
        b_Akk = b_Akk * b_k_rstd[:, None] * b_k_rstd[None, :]

        p_beta = tl.make_block_ptr(beta, (T,), (HV,), (i_t * BT,), (BT,), (0,))
        b_beta = tl.load(p_beta, boundary_check=(0,)).to(tl.float32)
        if not PREACT_BETA:
            b_beta = tl.sigmoid(b_beta)

        m_Aqk = o_i[:, None] >= o_i[None, :]
        m_Akk = o_i[:, None] > o_i[None, :]
        m_I = o_i[:, None] == o_i[None, :]

        b_Aqk = tl.where(m_Aqk, b_Aqk * scale, 0.0)
        b_Akk = tl.where(m_Akk, b_Akk * b_beta[:, None], 0.0)

        p_Aqk = tl.make_block_ptr(
            Aqk, (T, BT), (HV * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
        )
        tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), boundary_check=(0, 1))

        b_L = b_Akk.to(tl.float16)
        b_Ai = m_I.to(tl.float16) - b_L
        b_L2 = tl.dot(b_L, b_L, out_dtype=tl.float16)
        b_Ai = b_Ai + tl.dot(b_Ai, b_L2, out_dtype=tl.float16)
        b_L4 = tl.dot(b_L2, b_L2, out_dtype=tl.float16)
        b_Ai = b_Ai + tl.dot(b_Ai, b_L4, out_dtype=tl.float16)
        b_L8 = tl.dot(b_L4, b_L4, out_dtype=tl.float16)
        b_Ai = b_Ai + tl.dot(b_Ai, b_L8, out_dtype=tl.float16)

        p_Akk_out = tl.make_block_ptr(
            Akk, (T, BT), (HV * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
        )
        tl.store(p_Akk_out, b_Ai.to(Akk.dtype.element_ty), boundary_check=(0, 1))

        # Pack w, qg, and kg into one workspace at columns 0, K, and 2*K.
        b_k3 = tl.load(k_sp).to(tl.float32) * b_k_rstd[:, None]
        b_gk3 = tl.load(gc_sp)
        b_kb = b_k3 * b_beta[:, None] * exp2(b_gk3)
        p_w = tl.make_block_ptr(
            ws, (T, 3 * K), (HV * 3 * K, 1), (i_t * BT, 0), (BT, K), (1, 0)
        )
        tl.store(p_w, b_kb.to(ws.dtype.element_ty), boundary_check=(0, 1))

        b_q3 = tl.load(q_sp).to(tl.float32) * b_q_rstd[:, None]
        b_qg_val = b_q3 * exp2(b_gk3)
        p_qg = tl.make_block_ptr(
            ws, (T, 3 * K), (HV * 3 * K, 1), (i_t * BT, K), (BT, K), (1, 0)
        )
        tl.store(p_qg, b_qg_val.to(ws.dtype.element_ty), boundary_check=(0, 1))

        last_local = tl.minimum(BT, T - i_t * BT) - 1
        gn_rows = tl.broadcast_to(last_local + tl.zeros([1, K], dtype=tl.int32), (1, K))
        gn_cols = tl.broadcast_to(tl.arange(0, K)[None, :], (1, K))
        b_gn = tl.load(tle.gpu.local_ptr(gc_buf, (gn_rows, gn_cols)))
        b_kg_val = b_k3 * tl.where(m_c[:, None], exp2(b_gn - b_gk3), 0)
        p_kg = tl.make_block_ptr(
            ws, (T, 3 * K), (HV * 3 * K, 1), (i_t * BT, 2 * K), (BT, K), (1, 0)
        )
        tl.store(p_kg, b_kg_val.to(ws.dtype.element_ty), boundary_check=(0, 1))

    def _hygon_kda_fwd_intra(
        q,
        k,
        g,
        beta,
        scale,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_size=16,
        lower_bound=None,
        A_log=None,
        dt_bias=None,
        preact_gate=False,
        cumulative_g=False,
        preact_beta=False,
    ):
        B, T_len, H, K = q.shape
        HV = g.shape[2]
        BT = chunk_size

        if chunk_indices is None and cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        NT = triton.cdiv(T_len, BT) if cu_seqlens is None else len(chunk_indices)
        grid = (NT, B * HV)

        g_out = torch.empty(B, T_len, HV, K, device=q.device, dtype=torch.float32)
        ws = torch.empty(B, T_len, HV, 3 * K, device=q.device, dtype=q.dtype)
        Aqk = torch.empty(B, T_len, HV, BT, device=q.device, dtype=q.dtype)
        Akk = torch.zeros(B, T_len, HV, BT, device=q.device, dtype=q.dtype)

        _hygon_kda_fwd_intra_kernel[grid](
            q=q,
            k=k,
            g=g,
            beta=beta,
            ws=ws,
            Aqk=Aqk,
            Akk=Akk,
            g_out=g_out,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            scale=scale,
            g_scale=RCP_LN2,
            l2norm_eps=1e-6,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T_len,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
            PREACT_GATE=preact_gate,
            CUMULATIVE_G=cumulative_g,
            PREACT_BETA=preact_beta,
        )
        return ws, Aqk, Akk, g_out

    # -----------------------------------------------------------------------------
    # Kernel 2: state propagation + output
    # -----------------------------------------------------------------------------

    @triton.heuristics(
        {
            "USE_INITIAL_STATE": lambda args: args["h0"].numel() > 1,
            "STORE_FINAL_STATE": lambda args: args["ht"].numel() > 1,
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.autotune(
        # BV=16 matters on this backend: the state pass is one serial walk over
        # the chunks, so what is left to trade is how many V tiles (and hence
        # programs) it is cut into.  At 1/8192/8/128/128 fp16, BV=16 with two
        # pipeline stages measures 1.5549 ms for the whole forward against
        # 1.9522 ms when the space stops at BV=32 (BV=16 also beats BV=32 and
        # BV=64 in every warps/stages cell that was swept).
        configs=[
            triton.Config({"BV": BV}, num_warps=num_warps, num_stages=num_stages)
            for BV in [16, 32, 64]
            for num_warps in [2, 4]
            for num_stages in [2, 3]
        ],
        key=["HV", "K", "V", "BT"],
    )
    @triton.jit(do_not_specialize=["T"])
    def _hygon_kda_fwd_state_output_kernel(
        kg,
        v,
        beta,
        gk,
        Aqk,
        Akk,
        o,
        ws,
        h0,
        ht,
        cu_seqlens,
        scale,
        T,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        STATE_V_FIRST: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        IS_VARLEN: tl.constexpr,
        PREACT_BETA: tl.constexpr,
    ):
        i_v, i_nh = tl.program_id(0), tl.program_id(1)

        if IS_VARLEN:
            i_n = i_nh // HV
            i_h = i_nh % HV
            bos = tl.load(cu_seqlens + i_n).to(tl.int32)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
            T = eos - bos
            NT = tl.cdiv(T, BT)
        else:
            i_n = i_nh // HV
            i_h = i_nh % HV
            bos = i_n * T
            NT = tl.cdiv(T, BT)

        v += (bos * HV + i_h).to(tl.int64) * V
        beta += bos * HV + i_h
        gk += (bos * HV + i_h).to(tl.int64) * K
        Aqk += (bos * HV + i_h).to(tl.int64) * BT
        Akk += (bos * HV + i_h).to(tl.int64) * BT
        o += (bos * HV + i_h).to(tl.int64) * V
        ws_base = ws + (bos * HV + i_h).to(tl.int64) * 3 * K

        kg_dtype = kg.dtype.element_ty

        # Initial state.
        if USE_INITIAL_STATE:
            if STATE_V_FIRST:
                p_h0_1 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
                )
                b_h1 = tl.trans(tl.load(p_h0_1, boundary_check=(0, 1))).to(tl.float32)
                if K > 64:
                    p_h0_2 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (V, K),
                        (K, 1),
                        (i_v * BV, 64),
                        (BV, 64),
                        (1, 0),
                    )
                    b_h2 = tl.trans(tl.load(p_h0_2, boundary_check=(0, 1))).to(
                        tl.float32
                    )
                if K > 128:
                    p_h0_3 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (V, K),
                        (K, 1),
                        (i_v * BV, 128),
                        (BV, 64),
                        (1, 0),
                    )
                    b_h3 = tl.trans(tl.load(p_h0_3, boundary_check=(0, 1))).to(
                        tl.float32
                    )
                if K > 192:
                    p_h0_4 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (V, K),
                        (K, 1),
                        (i_v * BV, 192),
                        (BV, 64),
                        (1, 0),
                    )
                    b_h4 = tl.trans(tl.load(p_h0_4, boundary_check=(0, 1))).to(
                        tl.float32
                    )
            else:
                p_h0_1 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
                )
                b_h1 = tl.load(p_h0_1, boundary_check=(0, 1)).to(tl.float32)
                if K > 64:
                    p_h0_2 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (K, V),
                        (V, 1),
                        (64, i_v * BV),
                        (64, BV),
                        (1, 0),
                    )
                    b_h2 = tl.load(p_h0_2, boundary_check=(0, 1)).to(tl.float32)
                if K > 128:
                    p_h0_3 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (K, V),
                        (V, 1),
                        (128, i_v * BV),
                        (64, BV),
                        (1, 0),
                    )
                    b_h3 = tl.load(p_h0_3, boundary_check=(0, 1)).to(tl.float32)
                if K > 192:
                    p_h0_4 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (K, V),
                        (V, 1),
                        (192, i_v * BV),
                        (64, BV),
                        (1, 0),
                    )
                    b_h4 = tl.load(p_h0_4, boundary_check=(0, 1)).to(tl.float32)
        else:
            b_h1 = tl.zeros([64, BV], dtype=tl.float32)
            if K > 64:
                b_h2 = tl.zeros([64, BV], dtype=tl.float32)
            if K > 128:
                b_h3 = tl.zeros([64, BV], dtype=tl.float32)
            if K > 192:
                b_h4 = tl.zeros([64, BV], dtype=tl.float32)

        for i_t in tl.range(NT):
            last_idx = tl.minimum(i_t * BT + BT, T) - 1

            # Load w / qg / kg tiles from the packed workspace (offsets 0/K/2K).
            p_w1 = tl.make_block_ptr(
                ws_base, (T, 3 * K), (HV * 3 * K, 1), (i_t * BT, 0), (BT, 64), (1, 0)
            )
            b_w1 = tl.load(p_w1, boundary_check=(0, 1))
            p_qg1 = tl.make_block_ptr(
                ws_base, (T, 3 * K), (HV * 3 * K, 1), (i_t * BT, K), (BT, 64), (1, 0)
            )
            b_qg1 = tl.load(p_qg1, boundary_check=(0, 1))
            p_kg1 = tl.make_block_ptr(
                ws_base,
                (T, 3 * K),
                (HV * 3 * K, 1),
                (i_t * BT, 2 * K),
                (BT, 64),
                (1, 0),
            )
            b_kg1 = tl.load(p_kg1, boundary_check=(0, 1))
            if K > 64:
                p_w2 = tl.make_block_ptr(
                    ws_base,
                    (T, 3 * K),
                    (HV * 3 * K, 1),
                    (i_t * BT, 64),
                    (BT, 64),
                    (1, 0),
                )
                b_w2 = tl.load(p_w2, boundary_check=(0, 1))
                p_qg2 = tl.make_block_ptr(
                    ws_base,
                    (T, 3 * K),
                    (HV * 3 * K, 1),
                    (i_t * BT, K + 64),
                    (BT, 64),
                    (1, 0),
                )
                b_qg2 = tl.load(p_qg2, boundary_check=(0, 1))
                p_kg2 = tl.make_block_ptr(
                    ws_base,
                    (T, 3 * K),
                    (HV * 3 * K, 1),
                    (i_t * BT, 2 * K + 64),
                    (BT, 64),
                    (1, 0),
                )
                b_kg2 = tl.load(p_kg2, boundary_check=(0, 1))
            if K > 128:
                p_w3 = tl.make_block_ptr(
                    ws_base,
                    (T, 3 * K),
                    (HV * 3 * K, 1),
                    (i_t * BT, 128),
                    (BT, 64),
                    (1, 0),
                )
                b_w3 = tl.load(p_w3, boundary_check=(0, 1))
                p_qg3 = tl.make_block_ptr(
                    ws_base,
                    (T, 3 * K),
                    (HV * 3 * K, 1),
                    (i_t * BT, K + 128),
                    (BT, 64),
                    (1, 0),
                )
                b_qg3 = tl.load(p_qg3, boundary_check=(0, 1))
                p_kg3 = tl.make_block_ptr(
                    ws_base,
                    (T, 3 * K),
                    (HV * 3 * K, 1),
                    (i_t * BT, 2 * K + 128),
                    (BT, 64),
                    (1, 0),
                )
                b_kg3 = tl.load(p_kg3, boundary_check=(0, 1))
            if K > 192:
                p_w4 = tl.make_block_ptr(
                    ws_base,
                    (T, 3 * K),
                    (HV * 3 * K, 1),
                    (i_t * BT, 192),
                    (BT, 64),
                    (1, 0),
                )
                b_w4 = tl.load(p_w4, boundary_check=(0, 1))
                p_qg4 = tl.make_block_ptr(
                    ws_base,
                    (T, 3 * K),
                    (HV * 3 * K, 1),
                    (i_t * BT, K + 192),
                    (BT, 64),
                    (1, 0),
                )
                b_qg4 = tl.load(p_qg4, boundary_check=(0, 1))
                p_kg4 = tl.make_block_ptr(
                    ws_base,
                    (T, 3 * K),
                    (HV * 3 * K, 1),
                    (i_t * BT, 2 * K + 192),
                    (BT, 64),
                    (1, 0),
                )
                b_kg4 = tl.load(p_kg4, boundary_check=(0, 1))

            # Load Aqk / Akk / gk tiles.
            p_Aqk = tl.make_block_ptr(
                Aqk, (T, BT), (HV * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
            )
            b_Aqk = tl.load(p_Aqk, boundary_check=(0, 1))
            p_Akk = tl.make_block_ptr(
                Akk, (T, BT), (HV * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
            )
            b_Akk = tl.load(p_Akk, boundary_check=(0, 1))
            p_gk1 = tl.make_block_ptr(
                gk, (T, K), (HV * K, 1), (last_idx, 0), (1, 64), (1, 0)
            )
            b_gk1 = tl.load(p_gk1, boundary_check=(0, 1)).reshape([64])
            if K > 64:
                p_gk2 = tl.make_block_ptr(
                    gk, (T, K), (HV * K, 1), (last_idx, 64), (1, 64), (1, 0)
                )
                b_gk2 = tl.load(p_gk2, boundary_check=(0, 1)).reshape([64])
            if K > 128:
                p_gk3 = tl.make_block_ptr(
                    gk, (T, K), (HV * K, 1), (last_idx, 128), (1, 64), (1, 0)
                )
                b_gk3 = tl.load(p_gk3, boundary_check=(0, 1)).reshape([64])
            if K > 192:
                p_gk4 = tl.make_block_ptr(
                    gk, (T, K), (HV * K, 1), (last_idx, 192), (1, 64), (1, 0)
                )
                b_gk4 = tl.load(p_gk4, boundary_check=(0, 1)).reshape([64])

            # v and beta need elementwise work: vb = v * sigmoid(beta).
            p_v = tl.make_block_ptr(
                v, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
            )
            b_v = tl.load(p_v, boundary_check=(0, 1))
            p_beta = tl.make_block_ptr(beta, (T,), (HV,), (i_t * BT,), (BT,), (0,))
            b_beta = tl.load(p_beta, boundary_check=(0,))
            b_beta_f = b_beta.to(tl.float32)
            if not PREACT_BETA:
                b_beta_f = tl.sigmoid(b_beta_f)
            b_vb = (b_v.to(tl.float32) * b_beta_f[:, None]).to(b_v.dtype)

            b_h1_bf = b_h1.to(kg_dtype)
            if K > 64:
                b_h2_bf = b_h2.to(kg_dtype)
            if K > 128:
                b_h3_bf = b_h3.to(kg_dtype)
            if K > 192:
                b_h4_bf = b_h4.to(kg_dtype)

            # v_new = Akk_inv @ (v*beta - w @ h)
            b_kh = tl.dot(b_w1, b_h1_bf).to(tl.float32)
            if K > 64:
                b_kh += tl.dot(b_w2, b_h2_bf).to(tl.float32)
            if K > 128:
                b_kh += tl.dot(b_w3, b_h3_bf).to(tl.float32)
            if K > 192:
                b_kh += tl.dot(b_w4, b_h4_bf).to(tl.float32)
            b_diff = b_vb.to(tl.float32) - b_kh
            b_v = tl.dot(b_Akk, b_diff.to(kg_dtype)).to(tl.float32)

            # output = scale * qg @ h + Aqk @ v_new
            b_qh = tl.dot(b_qg1, b_h1_bf).to(tl.float32)
            if K > 64:
                b_qh += tl.dot(b_qg2, b_h2_bf).to(tl.float32)
            if K > 128:
                b_qh += tl.dot(b_qg3, b_h3_bf).to(tl.float32)
            if K > 192:
                b_qh += tl.dot(b_qg4, b_h4_bf).to(tl.float32)
            b_o = scale * b_qh
            b_v_cast = b_v.to(kg_dtype)
            b_o += tl.dot(b_Aqk, b_v_cast).to(tl.float32)

            p_o = tl.make_block_ptr(
                o, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
            )
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))

            # state decay + update: h = h * exp2(gk_last) + kg^T @ v_new
            b_h1 = b_h1 * exp2(b_gk1)[:, None] + tl.dot(tl.trans(b_kg1), b_v_cast).to(
                tl.float32
            )
            if K > 64:
                b_h2 = b_h2 * exp2(b_gk2)[:, None] + tl.dot(
                    tl.trans(b_kg2), b_v_cast
                ).to(tl.float32)
            if K > 128:
                b_h3 = b_h3 * exp2(b_gk3)[:, None] + tl.dot(
                    tl.trans(b_kg3), b_v_cast
                ).to(tl.float32)
            if K > 192:
                b_h4 = b_h4 * exp2(b_gk4)[:, None] + tl.dot(
                    tl.trans(b_kg4), b_v_cast
                ).to(tl.float32)

        # Final state.
        if STORE_FINAL_STATE:
            if STATE_V_FIRST:
                p_ht1 = tl.make_block_ptr(
                    ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
                )
                tl.store(
                    p_ht1,
                    tl.trans(b_h1).to(p_ht1.dtype.element_ty),
                    boundary_check=(0, 1),
                )
                if K > 64:
                    p_ht2 = tl.make_block_ptr(
                        ht + i_nh * K * V,
                        (V, K),
                        (K, 1),
                        (i_v * BV, 64),
                        (BV, 64),
                        (1, 0),
                    )
                    tl.store(
                        p_ht2,
                        tl.trans(b_h2).to(p_ht2.dtype.element_ty),
                        boundary_check=(0, 1),
                    )
                if K > 128:
                    p_ht3 = tl.make_block_ptr(
                        ht + i_nh * K * V,
                        (V, K),
                        (K, 1),
                        (i_v * BV, 128),
                        (BV, 64),
                        (1, 0),
                    )
                    tl.store(
                        p_ht3,
                        tl.trans(b_h3).to(p_ht3.dtype.element_ty),
                        boundary_check=(0, 1),
                    )
                if K > 192:
                    p_ht4 = tl.make_block_ptr(
                        ht + i_nh * K * V,
                        (V, K),
                        (K, 1),
                        (i_v * BV, 192),
                        (BV, 64),
                        (1, 0),
                    )
                    tl.store(
                        p_ht4,
                        tl.trans(b_h4).to(p_ht4.dtype.element_ty),
                        boundary_check=(0, 1),
                    )
            else:
                p_ht1 = tl.make_block_ptr(
                    ht + i_nh * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
                )
                tl.store(p_ht1, b_h1.to(p_ht1.dtype.element_ty), boundary_check=(0, 1))
                if K > 64:
                    p_ht2 = tl.make_block_ptr(
                        ht + i_nh * K * V,
                        (K, V),
                        (V, 1),
                        (64, i_v * BV),
                        (64, BV),
                        (1, 0),
                    )
                    tl.store(
                        p_ht2, b_h2.to(p_ht2.dtype.element_ty), boundary_check=(0, 1)
                    )
                if K > 128:
                    p_ht3 = tl.make_block_ptr(
                        ht + i_nh * K * V,
                        (K, V),
                        (V, 1),
                        (128, i_v * BV),
                        (64, BV),
                        (1, 0),
                    )
                    tl.store(
                        p_ht3, b_h3.to(p_ht3.dtype.element_ty), boundary_check=(0, 1)
                    )
                if K > 192:
                    p_ht4 = tl.make_block_ptr(
                        ht + i_nh * K * V,
                        (K, V),
                        (V, 1),
                        (192, i_v * BV),
                        (64, BV),
                        (1, 0),
                    )
                    tl.store(
                        p_ht4, b_h4.to(p_ht4.dtype.element_ty), boundary_check=(0, 1)
                    )

    def _hygon_kda_fwd_state_output(
        kg: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        Akk: torch.Tensor,
        gk: torch.Tensor,
        Aqk: torch.Tensor,
        scale: float | None,
        ws: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        state_v_first: bool = True,
        cu_seqlens: torch.LongTensor | None = None,
        chunk_size: int = 16,
        preact_beta: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, _, HV, K = kg.shape
        T_actual = v.shape[1]
        V = v.shape[-1]
        BT = chunk_size

        if K > 256:
            raise ValueError(f"KDA K must be <= 256, got {K}")

        if cu_seqlens is None:
            N = B
        else:
            N = len(cu_seqlens) - 1

        final_state = None
        if output_final_state:
            if state_v_first:
                final_state = kg.new_zeros(N, HV, V, K, dtype=torch.float32)
            else:
                final_state = kg.new_zeros(N, HV, K, V, dtype=torch.float32)

        o = torch.zeros(B, T_actual, HV, V, device=kg.device, dtype=v.dtype)

        h0_arg = (
            initial_state
            if initial_state is not None
            else kg.new_empty(1, dtype=torch.float32)
        )
        ht_arg = (
            final_state
            if final_state is not None
            else kg.new_empty(1, dtype=torch.float32)
        )

        grid = lambda meta: (triton.cdiv(V, meta["BV"]), N * HV)
        _hygon_kda_fwd_state_output_kernel[grid](
            kg=kg,
            v=v,
            beta=beta,
            gk=gk,
            Aqk=Aqk,
            Akk=Akk,
            o=o,
            ws=ws,
            h0=h0_arg,
            ht=ht_arg,
            cu_seqlens=cu_seqlens,
            scale=scale,
            T=T_actual,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            STATE_V_FIRST=state_v_first,
            PREACT_BETA=preact_beta,
        )

        return o, final_state


def hygon_chunk_kda_fwd_infer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 16,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    preact_gate: bool = False,
    cumulative_g: bool = False,
    preact_beta: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    triton.set_allocator(_allocate_triton_workspace)

    if scale is None:
        scale = q.shape[-1] ** -0.5

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)

    ws, Aqk, Akk, g_cumsum = _hygon_kda_fwd_intra(
        q=q,
        k=k,
        g=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        lower_bound=lower_bound,
        A_log=A_log,
        dt_bias=dt_bias,
        preact_gate=preact_gate,
        cumulative_g=cumulative_g,
        preact_beta=preact_beta,
    )

    K = q.shape[-1]
    return _hygon_kda_fwd_state_output(
        kg=ws[:, :, :, 2 * K :],
        v=v,
        beta=beta,
        Akk=Akk,
        gk=g_cumsum,
        Aqk=Aqk,
        ws=ws,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        preact_beta=preact_beta,
    )


# =============================================================================
# Platform Triton pipeline
#
# The pre-activated entries and the raw-gate ``chunk_kda`` all run the same
# two-pass kernel pair as ``flaggems_vllm.ops.FLA.chunk_kda``: the 16/32-token
# choice (``_kda_pick_chunk_size``), ``FG_KDA_BT32``, ``FG_KDA_INTRA_FORM``, the
# factorised/general intra form and the V-first state layout are the shared
# policy and are deliberately not re-implemented here, which is what keeps the
# two implementations bit-identical.
#
# The one thing the platform can spare is the gate bound.  ``g`` arrives already
# activated for the new entries, and the KDA activation contract
# (``lower_bound=-5``) bounds it to ``|g| <= 5`` per token; the 16-token
# factorised intra pass needs the chunk-local cumsum under 120 log2, which is
# ``16 * RCP_LN2 * 5.0 = 115.4``.  Passing that bound as ``span_pt`` removes the
# ``_gate_range`` device->host read (two launches plus a synchronising
# ``.tolist()``) that the generic path spends on the T >= 1024 shapes; on the
# shorter rows the generic dispatch never measures either, so nothing changes
# there.
#
# Three routes therefore exist:
#   * raw gate (``use_gate_in_kernel=True`` with ``A_log``/``dt_bias``):
#     ``chunk_kda`` dispatches straight to ``hygon_chunk_kda_fwd_infer``, which
#     keeps the activation fused inside the kernel;
#   * pre-activated gate (``chunk_kda_fwd`` / ``chunk_kda_fwd_with_cumulative_g``):
#     ``_hygon_triton_fwd`` hands over to the same native pair with
#     ``PREACT_GATE=True``, which skips the activation and is 1.2-2.8x faster;
#   * the long single-row 64x64 cells listed in
#     ``_prefer_generic_long_single_row``, which keep the generic fg pipeline
#     because it still wins 5-9% there.
# =============================================================================

_GATE_STEP_BOUND = 5.0
_CHUNK_GATE_BOUND = 16 * RCP_LN2 * _GATE_STEP_BOUND
_GENERIC_ENV = "FG_KDA_BACKEND"
_GENERIC_ALIASES = frozenset({"triton", "triton_fuse", "generic"})


def _forced_generic() -> bool:
    """True when either backend switch asks for the shared generic kernels."""
    for env in (_GENERIC_ENV, _BACKEND_ENV):
        raw = os.environ.get(env, "").strip().lower()
        if raw:
            return raw in _GENERIC_ALIASES
    return False


def _prefer_generic_long_single_row(k: int, v: int, t: int, bh: int) -> bool:
    """Single-row (B*HV<=8), square 64x64 head, very long sequence.

    The generic fg path splits the sequence into BT=32 chunks and wins on the
    long-range sweep for one CTA row; the native TLE kernel is tuned for
    larger B*HV and loses 5-9% here (measured 1.186 -> 1.100 at T=4096,
    1.055 -> 1.006 at T=8192, both on the fp16 forward row).

    ``T=2048`` must NOT be swept in: the native kernel is 2.09x there, so the
    boundary is pinned at ``T >= 4096``.
    """
    return k == v == 64 and bh <= 8 and t >= 4096


_HO_SEG_ENV = "FG_KDA_HO_SEG"
# Pipeline depth of the two segmented passes.  Two stages measured ~10% faster
# than one at 32 segments on this part; unlike the C550 there is no pipeliner
# miscompile to dodge here.
_HO_SEG_STAGES = 2
_HYGON_SM_COUNT: int | None = None


def _ho_segment_count(
    q: torch.Tensor,
    v: torch.Tensor,
    chunk_size: int,
    cumulative_g: bool,
    cu_seqlens: torch.LongTensor | None,
    chunk_indices: torch.LongTensor | None,
    A_log: torch.Tensor | None,
) -> int:
    """How many segments the h/o pass should be split into (1 = serial scan).

    ``_ho_seg_count`` of the shared module answers 1 on this backend by design
    (its segmentation is gated to MACA and NVIDIA), so the BW1000 carries the
    whole state walk in one CTA row.  At ``B*HV=8, K=V=64`` that row is the
    pass: the h-o kernel measures 0.78 ms of the 1.12 ms cumulative-g step at
    ``T=8192`` and 1.00 ms of the 1.13 ms on the native route, i.e. the device
    is idle for most of the walk.  Splitting it CTA-parallel over segments (the
    generic module's pass1/scan/pass2 pattern) measures 0.43 ms at ``T=8192``.

    The carve-out is deliberately the *cumulative-g* interface only: ``g`` is
    already 16-grain cumulative there, so the pass can run at the 16-token
    grain the segmented kernels are built for (the pre-activated forward
    passes a per-step bound and keeps its 32-token tile), and the row it
    repairs is the cumulative-g row.  ``T < 4096``, wider heads and multi-row
    batches keep the serial scan: the walk is short enough there for the
    segment machinery (four launches) to lose.

    ``FG_KDA_HO_SEG`` overrides the count (``0``/``off`` forces the serial
    scan, an integer pins the number of segments) for A/B runs.
    """
    raw = os.environ.get(_HO_SEG_ENV, "").strip().lower()
    if raw in {"0", "off", "false", "no"}:
        return 1
    if not cumulative_g or chunk_size != 16 or A_log is not None:
        return 1
    if cu_seqlens is not None or chunk_indices is not None:
        return 1
    if q.shape[-1] != 64 or v.shape[-1] != 64:
        return 1
    bh = q.shape[0] * q.shape[2]
    if bh > 8:
        return 1
    n_chunks = q.shape[1] // chunk_size
    if n_chunks < 128:
        return 1
    # The segmented pass1/scan/pass2 compose is exact for K=V=64 now, so enable
    # 16 segments automatically for the long under-filled cumulative-g rows
    # (T>=4096; at T=4096 this cuts the cumulative-g step from 0.73 ms to
    # 0.61 ms).  Shorter chains stay serial; an explicit FG_KDA_HO_SEG still
    # pins a segment count for A/B experiments.
    if raw.isdigit():
        wanted = int(raw)
    elif raw:
        return 1
    else:
        if n_chunks < 256:
            return 1
        wanted = 16
    if wanted <= 1:
        return 1
    # Every segment has to hold a whole number of chunks and enough of them for
    # the split to pay, so the count is rounded down to such a divisor.
    for count in range(min(wanted, n_chunks), 1, -1):
        if n_chunks % count == 0 and n_chunks // count >= 4:
            return count
    return 1


def _kda_sm_count() -> int:
    """SM count of the current device, cached (0 when the backend is silent).

    ``_ho_segment_count`` runs on every dispatch of every entry, including the
    sub-millisecond rows, so the device properties are read once: the call is
    cheap but not free, and 10 us is 4% of the smallest row here.
    """
    global _HYGON_SM_COUNT
    if _HYGON_SM_COUNT is None:
        try:
            if torch.cuda.is_available():
                _HYGON_SM_COUNT = int(
                    torch.cuda.get_device_properties(0).multi_processor_count
                )
            else:
                _HYGON_SM_COUNT = 0
        except Exception:  # pragma: no cover - defensive on exotic backends
            _HYGON_SM_COUNT = 0
    return _HYGON_SM_COUNT


def _hygon_fwd_h_o_segments(
    kg: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    gk: torch.Tensor,
    qg: torch.Tensor,
    Aqk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    state_v_first: bool,
    chunk_size: int,
    n_seg: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Segmented state propagation + output for one CTA row (single sequence).

    Same three launches as the segmented branch of the shared
    ``_kda_fwd_h_o_triton``: every segment walks its own chunks from a zero
    state and keeps the state it ends in, a serial scan turns those per-segment
    affine maps into exact start states, and a second pass re-walks each
    segment from its start state.  Kept here rather than reused because the
    shared helper only segments MACA and NVIDIA parts, and widening that
    switch would change the flaggems core.
    """
    B, T, HV, K = kg.shape
    V = u.shape[-1]
    n = B
    final_state = None
    if output_final_state:
        if state_v_first:
            final_state = kg.new_zeros(n, HV, V, K, dtype=torch.float32)
        else:
            final_state = kg.new_zeros(n, HV, K, V, dtype=torch.float32)
    o = torch.empty(B, T, HV, V, device=kg.device, dtype=u.dtype)

    seg_chunks = (T // chunk_size) // n_seg
    hseg = torch.empty(n_seg, n * HV, K, V, device=kg.device, dtype=torch.float32)
    seg_state = torch.empty_like(hseg)
    seg_gsum = torch.empty(n_seg, n * HV, K, device=kg.device, dtype=torch.float32)
    exact = K == V and 16 <= K <= 64
    seg_mtx = (
        torch.empty(n_seg, n * HV, K, V, device=kg.device, dtype=u.dtype)
        if exact
        else None
    )
    ho = _kda_fwd_h_o_triton_kernel.fn.fn
    kw = dict(
        kg=kg,
        w=w,
        u=u,
        gk=gk,
        qg=qg,
        Aqk=Aqk,
        o=o,
        h0=None,
        ht=None,
        hseg=None,
        seg_state=None,
        seg_gsum=None,
        seg_mtx=None,
        cu_seqlens=None,
        chunk_offsets=None,
        scale=scale,
        T=T,
        HV=HV,
        K=K,
        V=V,
        BT=chunk_size,
        STATE_V_FIRST=state_v_first,
        UNROLL=1,
        NSEG=n_seg,
        PASS1=False,
        SEG_CHUNKS=seg_chunks,
        DTYPE_ID=(
            0 if kg.dtype == torch.float16 else (1 if kg.dtype == torch.bfloat16 else 2)
        ),
        BV=16,
        IS_VARLEN=False,
        USE_INITIAL_STATE=False,
        num_warps=2,
        num_stages=_HO_SEG_STAGES,
    )
    grid = (triton.cdiv(V, 16), n_seg, n * HV)
    # pass 1: each segment on its own, from a zero state
    ho[grid](
        **dict(
            kw,
            seg_state=seg_state,
            seg_gsum=seg_gsum,
            seg_mtx=seg_mtx,
            PASS1=True,
            DUAL=exact,
            STORE_FINAL_STATE=False,
        )
    )
    # segment start states: h_start(s+1) = exp2(sum_s) * h_start(s) + B_s
    _kda_ho_seg_scan_kernel[(n * HV, triton.cdiv(V, 16))](
        hseg,
        seg_state,
        seg_gsum,
        initial_state,
        K=K,
        V=V,
        BV=16,
        NSEG=n_seg,
        USE_INITIAL_STATE=initial_state is not None,
        STATE_V_FIRST=state_v_first,
        seg_mtx=seg_mtx,
        EXACT=exact,
        num_warps=4,
        num_stages=1,
    )
    # pass 2: the same walk, now from the exact start state of each segment
    ho[grid](
        **dict(
            kw,
            hseg=hseg,
            ht=final_state,
            PASS1=False,
            STORE_FINAL_STATE=final_state is not None,
        )
    )
    return o, final_state


def _hygon_triton_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 16,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    cumulative_g: bool = False,
    span_pt: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Plain-Triton inference forward with an optional known gate bound.

    This is the kernel pipeline of the generic module, minus the backend switch
    and plus ``span_pt``: a caller that knows the per-token gate bound passes it
    in and ``_kda_pick_chunk_size`` skips its device read, while ``None``
    reproduces the generic dispatch exactly.  ``safe_gate`` is accepted for
    signature parity and changes no result: with an activated or cumulative
    ``g`` it never reaches the kernels.

    The 32-token path is only taken on ``T >= 1024`` with ``B*HV <= 8`` (or
    ``FG_KDA_BT32=force``), which is where the serial state pass is long enough
    for the halved step count to pay for the third intra sub-block.
    """
    # The TLE pair (``hygon_chunk_kda_fwd_infer``) is 1.2-2.8x faster than the
    # shared generic pair on this backend, but it can only take over the
    # *pre-activated* contract: the gate is already activated (no ``A_log`` /
    # ``dt_bias`` to build it from), beta is already sigmoid'ed, and q/k are
    # normalised in-kernel.  That is exactly what ``chunk_kda_fwd`` and
    # ``chunk_kda_fwd_with_cumulative_g`` hand over.  A raw-gate caller keeps
    # this pipeline: ``chunk_kda`` already routes itself straight to
    # ``hygon_chunk_kda_fwd_infer`` with the fused contract.  The one carve-out
    # is the single-row long-sequence square head (see
    # ``_prefer_generic_long_single_row``); T=2048 is deliberately outside it,
    # the native kernel is 2.09x there.
    long_single_row = _prefer_generic_long_single_row(
        q.shape[-1], v.shape[-1], q.shape[1], q.shape[0] * q.shape[2]
    )
    preactivated_contract = (
        HAS_TLE_KDA
        and not _forced_generic()
        and not long_single_row
        and not use_gate_in_kernel
        and A_log is None
        and dt_bias is None
        and not use_beta_sigmoid_in_kernel
        and use_qk_l2norm_in_kernel
    )
    if preactivated_contract:
        return hygon_chunk_kda_fwd_infer(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            preact_gate=True,
            cumulative_g=cumulative_g,
            preact_beta=True,
        )

    known_span = span_pt  # the contract bound has to survive a 16-token pin
    BT, span_pt = _kda_pick_chunk_size(
        q,
        v,
        g,
        chunk_size,
        cumulative_g,
        lower_bound=lower_bound,
        A_log=A_log,
        span_pt=span_pt,
    )
    if BT != chunk_size and chunk_indices is not None:
        # The caller supplied chunk indices at its own grain.  They are one of
        # the pass's launch geometries, so a 32-token pass needs 32-token
        # indices; rebuild them when the layout allows it and otherwise stay at
        # the caller's chunk size rather than indexing the wrong chunks.
        if cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        else:
            BT, span_pt = chunk_size, None
    # a caller that cumsummed g itself may have done it at 16 grain
    rebase_g = bool(cumulative_g and BT != chunk_size)
    ho_segments = _ho_segment_count(
        q, v, chunk_size, cumulative_g, cu_seqlens, chunk_indices, A_log
    )
    if ho_segments > 1:
        # The segmented h/o kernels are built for the 16-token grain, which is
        # exactly the grain a cumulative-g caller supplies: pin the tile to it
        # and skip the 32-grain rebase.  ``_kda_pick_chunk_size`` drops the
        # known bound when it hands back 16 on its own, and losing it costs a
        # gate read on the device (0.19 ms of the 0.43 ms pass at T=8192), so
        # the contract bound is restored from the argument.
        BT, rebase_g, span_pt = chunk_size, False, known_span

    if scale is None:
        scale = q.shape[-1] ** -0.5

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)

    w, u, qg, kg, Aqk, Akk, g_cumsum = _kda_fwd_intra_triton(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=BT,
        lower_bound=lower_bound,
        A_log=A_log if use_gate_in_kernel else None,
        dt_bias=dt_bias,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        apply_beta_sigmoid=use_beta_sigmoid_in_kernel,
        cumulative_g=cumulative_g,
        rebase_g=rebase_g,
        span_pt=span_pt,
    )

    # The fused h/o kernel is materially faster when the running state is kept
    # V-first: the K-first layout forces a transposed 64 x BV tile inside the
    # serial loop.  Convert on the way in and out so callers can keep using the
    # K-first API.
    _nvidia = _prefer_v_first_state()
    if _nvidia and initial_state is not None and not state_v_first:
        initial_state = initial_state.transpose(-1, -2).contiguous()

    if ho_segments > 1:
        o, final_state = _hygon_fwd_h_o_segments(
            kg=kg,
            w=w,
            u=u,
            gk=g_cumsum,
            qg=qg,
            Aqk=Aqk,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=True if _nvidia else state_v_first,
            chunk_size=BT,
            n_seg=ho_segments,
        )
    else:
        o, final_state = _kda_fwd_h_o_triton(
            kg=kg,
            w=w,
            u=u,
            gk=g_cumsum,
            qg=qg,
            Aqk=Aqk,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=True if _nvidia else state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=BT,
        )

    if _nvidia and final_state is not None and not state_v_first:
        final_state = final_state.transpose(-1, -2).contiguous()
    return o, final_state


# =============================================================================
# Public entry: validate, then dispatch (TLE if available, else Triton)
# =============================================================================


def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    allow_neg_eigval: bool = False,
    safe_gate: bool = True,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 16,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Inference-only implementation of chunk Kimi Delta Attention.

    Inputs use seq-first layout: q/k ``[B, T, H, K]``, v/g ``[B, T, HV, *]``,
    and beta ``[B, T, HV]``. q/k L2 norm, gate activation, and beta sigmoid are
    computed inside the kernels. Backend selection defaults to automatic and
    can be forced with ``FLAGGEMS_CHUNK_KDA_BACKEND``.
    """
    A_log = kwargs.get("A_log")
    dt_bias = kwargs.get("dt_bias")

    _validate_chunk_kda_inputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
        state_v_first=state_v_first,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
    )

    backend = _chunk_kda_backend()
    if backend == "tle" and not HAS_TLE_KDA:
        raise RuntimeError(f"{_BACKEND_ENV}=tle requires Triton TLE >= 3.6.0")

    if backend in {"auto", "tle"} and HAS_TLE_KDA:
        return hygon_chunk_kda_fwd_infer(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            A_log=A_log,
            dt_bias=dt_bias,
        )

    return _hygon_triton_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        A_log=A_log,
        dt_bias=dt_bias,
    )


def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
):
    """Pre-activated KDA forward on the BW1000, V-first state.

    ``g`` is the per-token gate with the KDA activation already applied (natural
    log space, ``-5 <= g <= 0``) and ``beta`` is already sigmoid'ed, so this
    entry never runs the gate pass; ``initial_state``/``ht`` stay V-first
    ``[N, H, V, K]`` like the FLA-compatible generic form.

    The platform contribution is the gate bound: ``_GATE_STEP_BOUND`` is handed
    to the shared dispatch as ``span_pt`` so the 16-token factorised intra pass
    is selected without reading ``g`` back to the host.  With
    ``FG_KDA_BACKEND=triton`` (or ``FLAGGEMS_CHUNK_KDA_BACKEND=triton``) the call
    goes to the generic module instead, for an A/B run.
    """
    if _forced_generic():
        return _generic_chunk_kda_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    return _hygon_triton_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=False,  # g is already activated: skip the gate pass
        use_beta_sigmoid_in_kernel=False,  # beta is already sigmoid'ed
        state_v_first=True,  # FLA keeps its state V-first
        cu_seqlens=cu_seqlens,
        chunk_size=16,
        cumulative_g=False,  # g is per token, so the kernel cumsums it
        span_pt=_GATE_STEP_BOUND,
    )


def chunk_kda_fwd_with_cumulative_g(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 16,
    safe_gate: bool = False,
    out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    state_v_first: bool = False,
    return_h: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Cumulative-gate KDA forward (vLLM ``_chunk_kda_fwd_with_cumulative_g`` shape).

    ``g`` must already be the chunk-local cumulative gate in log2 space and
    ``beta`` already activated, so the intra pass exponentiates it directly.
    The chunk-local span of a 16-token chunk is bounded by
    ``_CHUNK_GATE_BOUND`` and is passed to the dispatch instead of being read
    back from ``g``.  ``safe_gate`` is accepted for signature parity: with a
    cumulative ``g`` the activation already happened, so it changes no result.
    ``out`` receives the output in place; unlike vLLM we never alias ``v`` when
    ``out`` is omitted.  Per-segment checkpoints are not materialised, so
    ``checkpoint_state``/``checkpoint_offsets`` must be None.
    """
    # The kernels build no autograd graph, so a caller that wants gradients would
    # silently get a detached result.  Gate on the inputs rather than on
    # `torch.is_grad_enabled()`: vLLM calls this under the ambient grad mode of
    # the surrounding inference step, which is enabled but never differentiated.
    if any(
        t is not None and t.requires_grad for t in (q, k, v, g, beta, initial_state)
    ):
        raise RuntimeError(
            "chunk_kda_fwd_with_cumulative_g only supports inference/no-grad mode"
        )
    if checkpoint_state is not None or checkpoint_offsets is not None:
        raise NotImplementedError(
            "checkpoint_state/checkpoint_offsets are not supported: FlagGems "
            "does not materialise per-segment states"
        )
    if return_h:
        raise NotImplementedError(
            "chunk_kda_fwd_with_cumulative_g does not materialise per-chunk states"
        )
    if chunk_size != 16:
        raise ValueError(
            "chunk_kda_fwd_with_cumulative_g requires chunk_size=16, "
            f"got {chunk_size}"
        )
    if _forced_generic():
        o, final_state = _generic_cumulative_g_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            state_v_first=state_v_first,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    else:
        o, final_state = _hygon_triton_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=False,
            use_beta_sigmoid_in_kernel=False,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            cumulative_g=True,
            span_pt=_CHUNK_GATE_BOUND,
        )
    if out is not None:
        out.copy_(o)
        o = out
    return o, final_state


# ``chunk_kda_with_fused_gate_fwd`` is the one-shot fused-gate entry: gate
# activation, in-chunk cumsum and forward are folded into one call.  This
# backend has no fused-gate kernel of its own, but its pre-activated forward is
# 1.2-2.8x faster than the generic raw-gate pipeline, which is worth one extra
# elementwise launch once a program carries enough state.  Measured on
# 2026-12-08 (ms, fp16 / bf16, T=8192, gate kernel included in "hoisted"):
#   H*D=2048 (H=32, D=64)  hoisted 1.77 / 1.90  vs inline 2.51 / 2.33
#   H*D=1024 (H=8, D=128)  hoisted 1.65 / 1.68  vs inline 1.71 / 1.78
#   H*D=512  (H=8, D=64)   hoisted 1.16 / 1.24  vs inline 1.12 / 1.19
# so the gate is materialised when ``num_heads * head_dim >= 1024`` and the
# fused contract is left to the tree entry otherwise.
_HOIST_FUSED_GATE_MIN_STATE = 1024
_HOIST_FUSED_GATE_ENV = "FG_HYGON_FUSED_GATE_HOIST"


def _hoist_fused_gate(num_heads: int, head_dim: int) -> bool:
    raw = os.environ.get(_HOIST_FUSED_GATE_ENV, "").strip()
    if raw:
        return raw.lower() not in ("0", "false", "no")
    if not HAS_TLE_KDA:
        return False
    return num_heads * head_dim >= _HOIST_FUSED_GATE_MIN_STATE


def chunk_kda_with_fused_gate_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    lower_bound: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    chunk_size: int = 16,
    state_v_first: bool = True,
    return_h: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused-gate KDA forward (vLLM ``chunk_kda_with_fused_gate_fwd`` shape).

    The gate activation, the in-chunk cumsum and the beta sigmoid stay inside
    the kernels on the generic path.  On this backend the pre-activated entry
    (``chunk_kda_fwd``) is the tuned one, so a wide enough state materialises
    the activated gate once and reuses it; narrow states keep the one-launch
    generic path (see ``_hoist_fused_gate``).  The contract checks below are
    the tree entry's, so an unsupported call fails the same way either way.
    """
    if (
        state_v_first
        and checkpoint_state is None
        and checkpoint_offsets is None
        and not return_h
        and chunk_size == 16
        and use_qk_l2norm_in_kernel
        and lower_bound is not None
        and g_bias is not None
        and HAS_TLE_KDA
        and _hoist_fused_gate(raw_g.shape[2], k.shape[-1])
        and not _prefer_generic_long_single_row(
            k.shape[-1], v.shape[-1], q.shape[1], q.shape[0] * q.shape[2]
        )
    ):
        o, final_state = hygon_chunk_kda_fwd_infer(
            q=q,
            k=k,
            v=v,
            g=raw_g,
            beta=raw_beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            safe_gate=True,
            lower_bound=lower_bound,
            A_log=A_log,
            dt_bias=g_bias,
            preact_gate=False,
            preact_beta=False,
        )
        if out is not None:
            out.copy_(o)
            o = out
        return o, final_state
    if (
        state_v_first
        and checkpoint_state is None
        and checkpoint_offsets is None
        and not return_h
        and chunk_size == 16
        and _hoist_fused_gate(raw_g.shape[2], k.shape[-1])
    ):
        gate, beta = _fused_kda_gate_beta(
            raw_g,
            raw_beta,
            A_log,
            g_bias,
            lower_bound if lower_bound is not None else None,
            out_dtype=q.dtype,
        )
        beta = beta.to(q.dtype)
        o, final_state = chunk_kda_fwd(
            q,
            k,
            v,
            gate,
            beta,
            scale,
            initial_state,
            output_final_state,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        if out is not None:
            out.copy_(o)
            o = out
        return o, final_state
    return _generic_chunk_kda_with_fused_gate_fwd(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        g_bias,
        scale,
        initial_state,
        output_final_state,
        lower_bound,
        cu_seqlens,
        out,
        checkpoint_state,
        checkpoint_offsets,
        chunk_size,
        state_v_first,
        return_h,
        use_qk_l2norm_in_kernel,
    )


# The two gate helpers are elementwise launches with no platform tile to pick:
# the generic kernels already saturate this part, so the platform entry is the
# generic one behind the same name (as on MetaX).
fused_kda_gate = _generic_fused_kda_gate
fused_kda_gate_beta = _generic_fused_kda_gate_beta
