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

"""BT=32 inference kernels for KDA prefill.

Three forward paths with identical semantics back the public entries
``chunk_kda``, ``chunk_kda_fwd`` and ``chunk_kda_with_fused_gate_fwd``:

* Strict TLE path (``chunk_kda_fwd_infer_strict_tle``): optimized for the
  production KDA shape and its narrower input constraints.
* Generic TLE path (``chunk_kda_fwd_infer``): fused TLE kernels for the
  wider supported input set.
* Triton fallback (``chunk_kda_fwd_infer_triton``): portable plain-Triton
  kernels used when TLE is unavailable (e.g. CI).

``chunk_kda`` validates inputs first, then dispatches: strict TLE when its
constraints are satisfied, generic TLE otherwise, and finally Triton. Set
``FLAGGEMS_CHUNK_KDA_BACKEND`` to ``strict_tle``, ``tle``, or ``triton`` to
force a backend; the default is ``auto``.

The vLLM-side adapters at the end of the file (``chunk_kda_fwd``,
``chunk_kda_fwd_with_cumulative_g``, ``fused_kda_gate``,
``fused_kda_gate_beta``) take an already-activated gate and beta instead, so
they cannot use the paths above (those activate the gate themselves) and drive
the kernel-level passes directly.
"""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime as _runtime
from flaggems_vllm.ops.FLA.chunk_kda import _HO_TUNED_CONFIGS as _FILTERED_HO_CONFIGS
from flaggems_vllm.ops.FLA.chunk_kda import _INTRA_TUNED_CONFIGS, _kda_fwd_intra_triton
from flaggems_vllm.ops.FLA.chunk_kda import (
    chunk_kda_fwd_with_cumulative_g as _generic_cumulative_g_fwd,
)
from flaggems_vllm.ops.FLA.chunk_kda import fused_kda_gate as _generic_fused_kda_gate
from flaggems_vllm.ops.FLA.chunk_kda import (
    fused_kda_gate_beta as _generic_fused_kda_gate_beta,
)
from flaggems_vllm.ops.FLA.index import prepare_chunk_indices, prepare_chunk_offsets
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

logger = logging.getLogger(__name__)


def _config_key(config):
    return (
        tuple(sorted(config.kwargs.items())),
        config.num_warps,
        config.num_stages,
        config.num_ctas,
        config.maxnreg,
    )


def _musa_wide_ho_configs():
    """Re-admit the ``chunk_kda_ho`` cells the generic narrowing drops.

    ``ops/FLA/chunk_kda.py`` slices the yaml h/o candidates through
    ``_HO_WARPS`` (``[2, 4]``) before they reach this backend, which hides the
    ``num_warps=8`` cells that win on MUSA once ``V`` reaches 128.  The yaml
    stays the single source of truth: only cells it declares are added back,
    and the environment pins keep working because a pinned run bypasses the
    yaml entirely.
    """

    configs = list(_FILTERED_HO_CONFIGS)
    seen = {_config_key(config) for config in configs}
    try:
        declared = _runtime.get_tuned_config("chunk_kda_ho")
    except Exception:
        return configs
    for config in declared:
        key = _config_key(config)
        if key in seen:
            continue
        num_warps = config.num_warps if config.num_warps is not None else 4
        num_stages = config.num_stages if config.num_stages is not None else 2
        block_v = int(config.kwargs.get("BV", 0))
        if num_warps > 8 or num_stages < 1 or block_v not in (16, 32, 64):
            continue
        seen.add(key)
        configs.append(config)
    return configs


_HO_TUNED_CONFIGS = _musa_wide_ho_configs()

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
    "strict": "strict_tle",
    "strict_tle": "strict_tle",
    "tle": "tle",
    "generic_tle": "tle",
    "triton": "triton",
    "triton_fuse": "triton",
}

# ``chunk_kda_fwd_with_cumulative_g`` hands over the chunk-local cumsum already
# scaled by RCP_LN2, so its intra span is one chunk of the reference
# ``lower_bound = -5`` activation (chunk_size * RCP_LN2 * 5 log2, just under the
# 120 that keeps the factorised intra form exact in f32).


def _musa_chunk_for(
    t_len: int,
    chunk_size: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
) -> int:
    """Chunk width for the merged KDA entries.

    The MUSA plain-Triton kernels are cheaper per token at 32 tokens than at
    16 (fewer sequential h/o steps, same autotuned intra tiles); TLE is *not*
    involved in this choice and is slower than plain Triton at the same chunk
    width.  Only use 32 when the token axis divides evenly, otherwise fall back
    to the 16-token layout the kernels were originally written for.
    Variable-length batches keep 16 because the padded token axis does not
    describe the real sequence lengths.
    """
    if chunk_size is not None:
        return chunk_size
    if cu_seqlens is None and t_len % 32 == 0:
        return 32
    return 16


# The vLLM-side adapters keep their own A/B switch, as the other backends have:
# ``FG_KDA_BACKEND=triton`` sends them to the tree implementation.  It is
# deliberately not ``FLAGGEMS_CHUNK_KDA_BACKEND``, which on MUSA selects between
# the strict-TLE, generic-TLE and plain-Triton MUSA kernels instead.
_GENERIC_ENV = "FG_KDA_BACKEND"
_GENERIC_ALIASES = frozenset({"triton", "triton_fuse", "generic"})


def _forced_generic() -> bool:
    """Whether the caller asked for the tree KDA implementation."""
    raw = os.environ.get(_GENERIC_ENV, "").strip().lower()
    return raw in _GENERIC_ALIASES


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


# ``ieee`` forces an exact fp16 multiply-accumulate, which the MUSA backend
# emulates: it costs 4.83 ms instead of 2.23 ms for ``1/8192/8/128/128`` fp16
# (same shape in bf16: 2.05 ms), i.e. a 2.2x penalty for a dot whose inputs are
# already fp16.  ``tf32`` maps to the native MMA path and leaves the result
# unchanged to the last printed digit (absmax 0.0360 vs 0.0361), so the
# accuracy of the fp16 path is carried by the fp32 accumulators that the
# kernels already keep, not by the input precision hint.
_FP16_DOT_PRECISION = tl.constexpr("tf32")


_KDA_INTRA_CONFIGS = [
    triton.Config({}, num_warps=num_warps, num_stages=num_stages)
    for num_warps in [4, 8]
    for num_stages in [2, 4, 8]
]

# =============================================================================
# Shared state+output (kernel2) config tuning
# =============================================================================
#
# @triton.autotune is deliberately not used for these kernels: it ranks
# configs by standalone kernel2 latency, which promotes the bimodal BV=64
# config on small grids. Configs are therefore tuned manually on first use,
# ranked by full kernel1+kernel2 pipeline latency, and cached per shape key.

_KDA_SO_CANDIDATES = [
    (BV, num_warps, num_stages)
    for BV in (32, 64, 128)
    for num_warps in (2, 4, 8)
    for num_stages in (2, 4)
]
_KDA_SO_BEST = {}


def _kda_so_candidates(V: int) -> list:
    max_bv = max(32, triton.next_power_of_2(V))
    return [cfg for cfg in _KDA_SO_CANDIDATES if cfg[0] <= max_bv]


def _kda_tune_state_output(launch, candidates):
    """Two-stage config tuning on the live launch callable.

    Stage 1 times every candidate for a few reps (compile failures are
    skipped); stage 2 re-times the top 3 finalists for many reps. Long-run
    means are required because some configs are bimodal in-pipeline (e.g.
    BV=64 on small grids): a short lucky run would otherwise promote a config
    that is slow half the time in production, and near-tied configs cannot be
    separated by noisy short runs either.
    """

    def time_cfg(cfg, reps):
        launch(*cfg)  # compile
        launch(*cfg)  # warm up
        torch.musa.synchronize()
        start = torch.musa.Event(enable_timing=True)
        end = torch.musa.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            launch(*cfg)
        end.record()
        torch.musa.synchronize()
        return start.elapsed_time(end)

    scored, first_err = [], None
    for cfg in candidates:
        try:
            scored.append((time_cfg(cfg, 4), cfg))
        except Exception as exc:
            if first_err is None:
                first_err = exc
    if not scored:
        raise RuntimeError(
            "no valid config for the KDA state+output kernel"
        ) from first_err
    scored.sort(key=lambda x: x[0])

    best_cfg, best_ms = None, float("inf")
    for _, cfg in scored[:3]:
        ms = time_cfg(cfg, 20)
        if ms < best_ms:
            best_cfg, best_ms = cfg, ms
    return best_cfg


# =============================================================================
# Generic TLE path (fused intra + plain state/output kernels)
# =============================================================================

if HAS_TLE_KDA:

    @triton.heuristics(
        {
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.autotune(
        configs=_KDA_INTRA_CONFIGS,
        key=["H", "HV", "K", "BT", "IS_VARLEN"],
    )
    @triton.jit(do_not_specialize=["T"])
    def _musa_kda_fwd_intra_kernel(
        q,
        k,
        g,
        beta,
        ws,
        Aqk,
        Akk,
        g_last,
        A_log,
        dt_bias,
        lower_bound,
        scale,
        g_scale,
        l2norm_eps,
        cu_seqlens,
        chunk_indices,
        T,
        NT_TOTAL,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_tg, i_bh = tl.program_id(0), tl.program_id(1)
        i_t = i_tg
        i_hv = i_bh % HV
        i_h = i_hv // (HV // H)

        if IS_VARLEN:
            i_b = 0
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
            i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
        else:
            i_b = i_bh // HV
            bos = i_b.to(tl.int64) * T
            i_tg = i_b * tl.cdiv(T, BT) + i_t

        if i_t * BT >= T:
            return

        q += (bos * H + i_h) * K
        k += (bos * H + i_h) * K
        g += (bos * HV + i_hv) * K
        g_last += (i_tg * HV + i_hv).to(tl.int64) * K
        if IS_VARLEN:
            a_chunk = i_hv * NT_TOTAL + i_tg
        else:
            a_chunk = (i_b * HV + i_hv) * NT_TOTAL + i_t
        Aqk += a_chunk.to(tl.int64) * BT * BT
        Akk += a_chunk.to(tl.int64) * BT * BT
        ws += (bos * HV + i_hv) * 3 * K
        beta += bos * HV + i_hv

        o_i = tl.arange(0, BT)
        o_k = tl.arange(0, K)
        token_start = i_t * BT
        o_c = token_start + o_i
        m_c = o_c < T

        gc_buf = tle.gpu.alloc([BT, K], dtype=tl.float32, scope=tle.gpu.smem)
        rows = tl.broadcast_to(tl.arange(0, BT)[:, None], (BT, K))
        cols = tl.broadcast_to(tl.arange(0, K)[None, :], (BT, K))
        gc_sp = tle.gpu.local_ptr(gc_buf, (rows, cols))

        qk_off = (token_start + o_i)[:, None].to(tl.int64) * (H * K) + o_k[None, :]
        g_off = (token_start + o_i)[:, None].to(tl.int64) * (HV * K) + o_k[None, :]
        b_q = tl.load(q + qk_off, mask=m_c[:, None], other=0.0)
        b_k = tl.load(k + qk_off, mask=m_c[:, None], other=0.0)

        b_qf = b_q.to(tl.float32)
        b_kf = b_k.to(tl.float32)

        b_q_rstd = 1.0 / tl.sqrt(tl.sum(b_qf * b_qf, 1) + l2norm_eps)
        b_k_rstd = 1.0 / tl.sqrt(tl.sum(b_kf * b_kf, 1) + l2norm_eps)

        b_g = tl.load(g + g_off, mask=m_c[:, None], other=0.0).to(tl.float32)
        b_A = exp2(tl.load(A_log + i_hv).to(tl.float32) * g_scale)
        b_bias = tl.load(dt_bias + i_hv * K + o_k).to(tl.float32)
        b_g = b_g + b_bias[None, :]
        # FlashKDA-compatible safe gate; lower_bound is required by the verifier.
        b_g = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g)
        tl.store(gc_sp, b_g)
        one_row = tl.broadcast_to(tl.arange(0, 1)[:, None], (1, K))
        col_row = tl.broadcast_to(tl.arange(0, K)[None, :], (1, K))
        b_acc = tl.zeros([1, K], dtype=tl.float32)
        for r in tl.static_range(BT):
            rp = tle.gpu.local_ptr(
                gc_buf, (tl.broadcast_to(one_row + r, (1, K)), col_row)
            )
            b_acc = b_acc + tl.load(rp)
            tl.store(rp, b_acc)

        b_gc_raw = tl.load(gc_sp)
        gc_lo = tl.min(tl.where(m_c[:, None], b_gc_raw, float("inf")), axis=0)
        gc_hi = tl.max(tl.where(m_c[:, None], b_gc_raw, float("-inf")), axis=0)
        b_gc_c = 0.5 * (gc_lo + gc_hi)
        b_gq = tl.where(m_c[:, None], exp2(b_gc_raw - b_gc_c[None, :]), 0.0)
        b_gk = tl.where(m_c[:, None], exp2(b_gc_c[None, :] - b_gc_raw), 0.0)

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

        b_beta = tl.sigmoid(
            tl.load(beta + (token_start + o_i) * HV, mask=m_c, other=0.0).to(tl.float32)
        )

        m_Aqk = o_i[:, None] >= o_i[None, :]
        m_Akk = o_i[:, None] > o_i[None, :]
        m_I = o_i[:, None] == o_i[None, :]

        b_Aqk = tl.where(m_Aqk, b_Aqk * scale, 0.0)
        b_Akk = tl.where(m_Akk, b_Akk * b_beta[:, None], 0.0)

        aqk_off = o_i[:, None] * BT + o_i[None, :]
        tl.store(Aqk + aqk_off, b_Aqk.to(Aqk.dtype.element_ty))

        b_L = b_Akk.to(tl.float16)
        b_Ai = m_I.to(tl.float16) - b_L
        b_L2 = tl.dot(b_L, b_L, out_dtype=tl.float16)
        b_Ai = b_Ai + tl.dot(b_Ai, b_L2, out_dtype=tl.float16)
        b_L4 = tl.dot(b_L2, b_L2, out_dtype=tl.float16)
        b_Ai = b_Ai + tl.dot(b_Ai, b_L4, out_dtype=tl.float16)
        b_L8 = tl.dot(b_L4, b_L4, out_dtype=tl.float16)
        b_Ai = b_Ai + tl.dot(b_Ai, b_L8, out_dtype=tl.float16)

        tl.store(Akk + aqk_off, b_Ai.to(Akk.dtype.element_ty))

        # Pack w, qg, and kg into one workspace at columns 0, K, and 2*K.
        b_k3 = b_kf * b_k_rstd[:, None]
        b_gk3 = tl.load(gc_sp)
        b_kb = b_k3 * b_beta[:, None] * exp2(b_gk3)
        ws_row = (token_start + o_i)[:, None].to(tl.int64) * (HV * 3 * K)
        tl.store(
            ws + ws_row + o_k[None, :],
            b_kb.to(ws.dtype.element_ty),
            mask=m_c[:, None],
        )

        b_q3 = b_qf * b_q_rstd[:, None]
        b_qg_val = b_q3 * exp2(b_gk3)
        tl.store(
            ws + ws_row + K + o_k[None, :],
            b_qg_val.to(ws.dtype.element_ty),
            mask=m_c[:, None],
        )

        last_local = (tl.minimum(BT, T - token_start) - 1).to(tl.int32)
        gn_rows = tl.broadcast_to(last_local + tl.zeros([1, K], dtype=tl.int32), (1, K))
        gn_cols = tl.broadcast_to(tl.arange(0, K)[None, :], (1, K))
        b_gn = tl.load(tle.gpu.local_ptr(gc_buf, (gn_rows, gn_cols)))
        tl.store(g_last + o_k[None, :], b_gn.to(g_last.dtype.element_ty))
        b_kg_val = b_k3 * tl.where(m_c[:, None], exp2(b_gn - b_gk3), 0)
        tl.store(
            ws + ws_row + 2 * K + o_k[None, :],
            b_kg_val.to(ws.dtype.element_ty),
            mask=m_c[:, None],
        )

    def _musa_kda_fwd_intra(
        q,
        k,
        g,
        beta,
        scale,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_size=32,
        lower_bound=None,
        A_log=None,
        dt_bias=None,
    ):
        B, T_len, H, K = q.shape
        HV = g.shape[2]
        BT = chunk_size

        if chunk_indices is None and cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        NT = triton.cdiv(T_len, BT) if cu_seqlens is None else len(chunk_indices)
        grid = (NT, B * HV)

        T_padded = NT * BT
        g_last = torch.empty(B * NT, HV, K, device=q.device, dtype=torch.float32)
        # Aqk/Akk are fully written for every tile and padded ws rows are
        # masked out by the state+output kernel, so zero-init is unneeded.
        ws = torch.empty(B, T_padded, HV, 3 * K, device=q.device, dtype=q.dtype)
        Aqk = torch.empty(B, HV, NT, BT, BT, device=q.device, dtype=q.dtype)
        Akk = torch.empty(B, HV, NT, BT, BT, device=q.device, dtype=q.dtype)

        _musa_kda_fwd_intra_kernel[grid](
            q=q,
            k=k,
            g=g,
            beta=beta,
            ws=ws,
            Aqk=Aqk,
            Akk=Akk,
            g_last=g_last,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            scale=scale,
            g_scale=RCP_LN2,
            l2norm_eps=1e-6,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T_len,
            NT_TOTAL=NT,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
        )
        return ws, Aqk, Akk, g_last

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
    @triton.jit(do_not_specialize=["T"])
    def _musa_kda_fwd_state_output_kernel(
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
        chunk_offsets,
        scale,
        T,
        NT_TOTAL,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        STATE_V_FIRST: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_v, i_nh = tl.program_id(0), tl.program_id(1)

        # The K dimension is processed in fixed 64-wide blocks below.
        tl.static_assert(K % 64 == 0 and 0 < K and K <= 256)

        if IS_VARLEN:
            i_n = i_nh // HV
            i_h = i_nh % HV
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
            NT = tl.cdiv(T, BT)
            chunk_start = tl.load(chunk_offsets + i_n).to(tl.int32)
            state_row_start = bos
            a_base = (i_h * NT_TOTAL + chunk_start).to(tl.int64) * (BT * BT)
        else:
            i_n = i_nh // HV
            i_h = i_nh % HV
            bos = i_n.to(tl.int64) * T
            NT = tl.cdiv(T, BT)
            chunk_start = i_n * NT
            state_row_start = i_n.to(tl.int64) * NT * BT
            a_base = ((i_n * HV + i_h) * NT_TOTAL).to(tl.int64) * (BT * BT)

        o_i = tl.arange(0, BT)
        o_k = tl.arange(0, 64)
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V

        kg_dtype: tl.constexpr = ws.dtype.element_ty

        # Recurrent state: one [64, BV] fp32 tile per 64-wide K block.
        if USE_INITIAL_STATE:
            if STATE_V_FIRST:
                hk_off = o_v[:, None].to(tl.int64) * K + o_k[None, :]
                b_h1 = tl.trans(
                    tl.load(
                        h0 + i_nh.to(tl.int64) * K * V + hk_off,
                        mask=m_v[:, None],
                        other=0.0,
                    )
                ).to(tl.float32)
                if K > 64:
                    b_h2 = tl.trans(
                        tl.load(
                            h0 + i_nh.to(tl.int64) * K * V + 64 + hk_off,
                            mask=m_v[:, None],
                            other=0.0,
                        )
                    ).to(tl.float32)
                if K > 128:
                    b_h3 = tl.trans(
                        tl.load(
                            h0 + i_nh.to(tl.int64) * K * V + 128 + hk_off,
                            mask=m_v[:, None],
                            other=0.0,
                        )
                    ).to(tl.float32)
                if K > 192:
                    b_h4 = tl.trans(
                        tl.load(
                            h0 + i_nh.to(tl.int64) * K * V + 192 + hk_off,
                            mask=m_v[:, None],
                            other=0.0,
                        )
                    ).to(tl.float32)
            else:
                hk_off = o_k[:, None].to(tl.int64) * V + o_v[None, :]
                b_h1 = tl.load(
                    h0 + i_nh.to(tl.int64) * K * V + hk_off,
                    mask=m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                if K > 64:
                    b_h2 = tl.load(
                        h0 + i_nh.to(tl.int64) * K * V + 64 * V + hk_off,
                        mask=m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)
                if K > 128:
                    b_h3 = tl.load(
                        h0 + i_nh.to(tl.int64) * K * V + 128 * V + hk_off,
                        mask=m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)
                if K > 192:
                    b_h4 = tl.load(
                        h0 + i_nh.to(tl.int64) * K * V + 192 * V + hk_off,
                        mask=m_v[None, :],
                        other=0.0,
                    ).to(tl.float32)
        else:
            b_h1 = tl.zeros([64, BV], dtype=tl.float32)
            if K > 64:
                b_h2 = tl.zeros([64, BV], dtype=tl.float32)
            if K > 128:
                b_h3 = tl.zeros([64, BV], dtype=tl.float32)
            if K > 192:
                b_h4 = tl.zeros([64, BV], dtype=tl.float32)

        # Sequential recurrence across chunks.
        for i_t in range(NT):
            token_start = i_t * BT
            m_rows = (token_start + o_i) < T
            m_tv = m_rows[:, None] & m_v[None, :]

            # ws rows are padded token positions; columns pack w|qg|kg.
            ws_row = (state_row_start + token_start + o_i)[:, None].to(tl.int64) * (
                HV * 3 * K
            ) + i_h * 3 * K
            b_w1 = tl.load(ws + ws_row + o_k[None, :])
            b_qg1 = tl.load(ws + ws_row + K + o_k[None, :])
            b_kg1 = tl.load(ws + ws_row + 2 * K + o_k[None, :])
            if K > 64:
                b_w2 = tl.load(ws + ws_row + 64 + o_k[None, :])
                b_qg2 = tl.load(ws + ws_row + K + 64 + o_k[None, :])
                b_kg2 = tl.load(ws + ws_row + 2 * K + 64 + o_k[None, :])
            if K > 128:
                b_w3 = tl.load(ws + ws_row + 128 + o_k[None, :])
                b_qg3 = tl.load(ws + ws_row + K + 128 + o_k[None, :])
                b_kg3 = tl.load(ws + ws_row + 2 * K + 128 + o_k[None, :])
            if K > 192:
                b_w4 = tl.load(ws + ws_row + 192 + o_k[None, :])
                b_qg4 = tl.load(ws + ws_row + K + 192 + o_k[None, :])
                b_kg4 = tl.load(ws + ws_row + 2 * K + 192 + o_k[None, :])

            a_off = a_base + i_t * (BT * BT) + o_i[:, None] * BT + o_i[None, :]
            b_Aqk = tl.load(Aqk + a_off)
            b_Akk = tl.load(Akk + a_off)

            gk_off = ((chunk_start + i_t) * HV + i_h).to(tl.int64) * K
            b_gk1 = tl.load(gk + gk_off + o_k)
            if K > 64:
                b_gk2 = tl.load(gk + gk_off + 64 + o_k)
            if K > 128:
                b_gk3 = tl.load(gk + gk_off + 128 + o_k)
            if K > 192:
                b_gk4 = tl.load(gk + gk_off + 192 + o_k)

            v_off = ((bos + token_start + o_i)[:, None] * HV + i_h).to(
                tl.int64
            ) * V + o_v[None, :]
            b_v_raw = tl.load(v + v_off, mask=m_tv, other=0.0)
            b_beta = tl.load(
                beta + ((bos + token_start + o_i) * HV + i_h).to(tl.int64),
                mask=m_rows,
                other=0.0,
            )
            # v * sigmoid(beta), rounded to the input dtype.
            b_vb = (
                b_v_raw.to(tl.float32) * tl.sigmoid(b_beta.to(tl.float32))[:, None]
            ).to(b_v_raw.dtype)

            b_w1 = tl.where(m_rows[:, None], b_w1, 0)
            b_qg1 = tl.where(m_rows[:, None], b_qg1, 0)
            b_kg1 = tl.where(m_rows[:, None], b_kg1, 0)
            if K > 64:
                b_w2 = tl.where(m_rows[:, None], b_w2, 0)
                b_qg2 = tl.where(m_rows[:, None], b_qg2, 0)
                b_kg2 = tl.where(m_rows[:, None], b_kg2, 0)
            if K > 128:
                b_w3 = tl.where(m_rows[:, None], b_w3, 0)
                b_qg3 = tl.where(m_rows[:, None], b_qg3, 0)
                b_kg3 = tl.where(m_rows[:, None], b_kg3, 0)
            if K > 192:
                b_w4 = tl.where(m_rows[:, None], b_w4, 0)
                b_qg4 = tl.where(m_rows[:, None], b_qg4, 0)
                b_kg4 = tl.where(m_rows[:, None], b_kg4, 0)

            b_h1_bf = b_h1.to(kg_dtype)
            if K > 64:
                b_h2_bf = b_h2.to(kg_dtype)
            if K > 128:
                b_h3_bf = b_h3.to(kg_dtype)
            if K > 192:
                b_h4_bf = b_h4.to(kg_dtype)

            # v_new = Akk @ (v*beta - w @ h)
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

            tl.store(o + v_off, b_o.to(o.dtype.element_ty), mask=m_tv)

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
                hk_off = o_v[:, None].to(tl.int64) * K + o_k[None, :]
                tl.store(
                    ht + i_nh.to(tl.int64) * K * V + hk_off,
                    tl.trans(b_h1).to(ht.dtype.element_ty),
                    mask=m_v[:, None],
                )
                if K > 64:
                    tl.store(
                        ht + i_nh.to(tl.int64) * K * V + 64 + hk_off,
                        tl.trans(b_h2).to(ht.dtype.element_ty),
                        mask=m_v[:, None],
                    )
                if K > 128:
                    tl.store(
                        ht + i_nh.to(tl.int64) * K * V + 128 + hk_off,
                        tl.trans(b_h3).to(ht.dtype.element_ty),
                        mask=m_v[:, None],
                    )
                if K > 192:
                    tl.store(
                        ht + i_nh.to(tl.int64) * K * V + 192 + hk_off,
                        tl.trans(b_h4).to(ht.dtype.element_ty),
                        mask=m_v[:, None],
                    )
            else:
                hk_off = o_k[:, None].to(tl.int64) * V + o_v[None, :]
                tl.store(
                    ht + i_nh.to(tl.int64) * K * V + hk_off,
                    b_h1.to(ht.dtype.element_ty),
                    mask=m_v[None, :],
                )
                if K > 64:
                    tl.store(
                        ht + i_nh.to(tl.int64) * K * V + 64 * V + hk_off,
                        b_h2.to(ht.dtype.element_ty),
                        mask=m_v[None, :],
                    )
                if K > 128:
                    tl.store(
                        ht + i_nh.to(tl.int64) * K * V + 128 * V + hk_off,
                        b_h3.to(ht.dtype.element_ty),
                        mask=m_v[None, :],
                    )
                if K > 192:
                    tl.store(
                        ht + i_nh.to(tl.int64) * K * V + 192 * V + hk_off,
                        b_h4.to(ht.dtype.element_ty),
                        mask=m_v[None, :],
                    )

    def _musa_kda_fwd_state_output(
        v: torch.Tensor,
        beta: torch.Tensor,
        Akk: torch.Tensor,
        gk: torch.Tensor,
        Aqk: torch.Tensor,
        ws: torch.Tensor,
        scale: float | None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        state_v_first: bool = True,
        cu_seqlens: torch.LongTensor | None = None,
        chunk_size: int = 32,
        _pinned_cfg: tuple | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, _, HV, packed_K = ws.shape
        K = packed_K // 3
        T_actual = v.shape[1]
        V = v.shape[-1]
        BT = chunk_size

        if K > 256:
            raise ValueError(f"KDA K must be <= 256, got {K}")

        if cu_seqlens is None:
            N = B
            chunk_offsets = None
        else:
            N = len(cu_seqlens) - 1
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)

        final_state = None
        if output_final_state:
            if state_v_first:
                final_state = ws.new_zeros(N, HV, V, K, dtype=torch.float32)
            else:
                final_state = ws.new_zeros(N, HV, K, V, dtype=torch.float32)

        o = torch.empty(B, T_actual, HV, V, device=ws.device, dtype=v.dtype)

        h0_arg = (
            initial_state
            if initial_state is not None
            else ws.new_empty(1, dtype=torch.float32)
        )
        ht_arg = (
            final_state
            if final_state is not None
            else ws.new_empty(1, dtype=torch.float32)
        )

        def _launch(BV: int, num_warps: int, num_stages: int) -> None:
            _musa_kda_fwd_state_output_kernel[(triton.cdiv(V, BV), N * HV)](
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
                chunk_offsets=chunk_offsets,
                scale=scale,
                T=T_actual,
                NT_TOTAL=ws.shape[1] // BT,
                HV=HV,
                K=K,
                V=V,
                BT=BT,
                BV=BV,
                STATE_V_FIRST=state_v_first,
                num_warps=num_warps,
                num_stages=num_stages,
            )

        if _pinned_cfg is not None:
            # Config chosen by in-pipeline tuning at the wrapper level; this
            # is the metric that matters (standalone kernel2 timing misses
            # scheduling/L2 effects that only appear after kernel1 runs).
            _launch(*_pinned_cfg)
            return o, final_state

        # Standalone fallback: reached only when kernel2 is launched without
        # the wrapper (e.g. profiling).
        tune_key = (
            "solo",
            HV,
            K,
            V,
            BT,
            v.dtype,
            state_v_first,
            cu_seqlens is not None,
            h0_arg.numel() > 1,
            ht_arg.numel() > 1,
        )
        cfg = _KDA_SO_BEST.get(tune_key)
        if cfg is None:
            cfg = _kda_tune_state_output(_launch, _kda_so_candidates(V))
            _KDA_SO_BEST[tune_key] = cfg
        _launch(*cfg)

        return o, final_state


def musa_chunk_kda_fwd_infer(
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
    chunk_size: int = 32,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if scale is None:
        scale = q.shape[-1] ** -0.5

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)

    ws, Aqk, Akk, g_last = _musa_kda_fwd_intra(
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
    )

    # In-pipeline config tuning for kernel2. Standalone kernel2 timing picks
    # configs that can be bimodal once kernel1 has just written the workspace
    # (e.g. BV=64 on small grids), so candidates are ranked by full
    # kernel1+kernel2 pipeline latency instead.
    pipe_key = (
        "pipe",
        q.shape[2],
        q.shape[3],
        v.shape[-1],
        chunk_size,
        q.dtype,
        state_v_first,
        cu_seqlens is not None,
        initial_state is not None,
        bool(output_final_state),
    )
    pinned_cfg = _KDA_SO_BEST.get(pipe_key)
    if pinned_cfg is None:
        candidates = _kda_so_candidates(v.shape[-1])

        def run_once(*cfg):
            ws_r, Aqk_r, Akk_r, g_last_r = _musa_kda_fwd_intra(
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
            )
            _musa_kda_fwd_state_output(
                v=v,
                beta=beta,
                Akk=Akk_r,
                gk=g_last_r,
                Aqk=Aqk_r,
                ws=ws_r,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                _pinned_cfg=cfg,
            )

        pinned_cfg = _kda_tune_state_output(run_once, candidates)
        _KDA_SO_BEST[pipe_key] = pinned_cfg

    return _musa_kda_fwd_state_output(
        v=v,
        beta=beta,
        Akk=Akk,
        gk=g_last,
        Aqk=Aqk,
        ws=ws,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        _pinned_cfg=pinned_cfg,
    )


# =============================================================================
# Strict TLE fast path (narrower constraints, higher performance)
# =============================================================================

HAS_STRICT_TLE_KDA = HAS_TLE_KDA


def musa_strict_tle_input_error(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    state_v_first: bool,
    cu_seqlens: torch.LongTensor | None,
    safe_gate: bool,
    lower_bound: float | None,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    chunk_size: int,
) -> str | None:
    if not HAS_STRICT_TLE_KDA:
        return "strict TLE KDA requires Triton TLE >= 3.6.0"

    inputs = {"q": q, "k": k, "v": v, "g": g, "beta": beta}
    invalid_dtypes = {
        name: tensor.dtype
        for name, tensor in inputs.items()
        if tensor.dtype != torch.bfloat16
    }
    if invalid_dtypes:
        details = ", ".join(f"{name}={dtype}" for name, dtype in invalid_dtypes.items())
        return f"strict TLE KDA requires bfloat16 inputs, got {details}"
    if any(tensor.device.type != "musa" for tensor in inputs.values()):
        return "strict TLE KDA requires MUSA inputs"
    if any(tensor.device != q.device for tensor in inputs.values()):
        return "strict TLE KDA requires all inputs on the same device"
    if any(not tensor.is_contiguous() for tensor in inputs.values()):
        return "strict TLE KDA requires contiguous inputs"
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or g.ndim != 4 or beta.ndim != 3:
        return "strict TLE KDA expects q/k/v/g with rank 4 and beta with rank 3"

    B, T, H, D = q.shape
    if T == 0:
        return "strict TLE KDA requires a non-empty sequence"
    if D != 128:
        return f"strict TLE KDA requires K=128, got {D}"
    if v.shape[-1] != 128:
        return f"strict TLE KDA requires V=128, got {v.shape[-1]}"
    if v.shape[2] != H:
        return f"strict TLE KDA does not support GVA (HV={v.shape[2]} != H={H})"
    if k.shape != q.shape or v.shape != q.shape or g.shape != q.shape:
        return "strict TLE KDA requires q, k, v, and g shape [B, T, H, 128]"
    if beta.shape != (B, T, H):
        return (
            f"strict TLE KDA requires beta shape {(B, T, H)}, "
            f"got {tuple(beta.shape)}"
        )
    if not use_qk_l2norm_in_kernel:
        return "strict TLE KDA requires use_qk_l2norm_in_kernel=True"
    if not use_gate_in_kernel:
        return "strict TLE KDA requires use_gate_in_kernel=True"
    if not use_beta_sigmoid_in_kernel:
        return "strict TLE KDA requires use_beta_sigmoid_in_kernel=True"
    if allow_neg_eigval:
        return "strict TLE KDA does not support allow_neg_eigval=True"
    if not safe_gate:
        return "strict TLE KDA requires safe_gate=True"
    if lower_bound is None or not -5 <= lower_bound < 0:
        return f"strict TLE KDA requires -5 <= lower_bound < 0, got {lower_bound}"
    if not state_v_first:
        return "strict TLE KDA requires state_v_first=True"
    if chunk_size != 32:
        return f"strict TLE KDA requires chunk_size=32, got {chunk_size}"

    if A_log is None or A_log.dtype != torch.float32 or A_log.shape != (H,):
        actual = None if A_log is None else (tuple(A_log.shape), A_log.dtype)
        return f"strict TLE KDA requires float32 A_log with shape {(H,)}, got {actual}"
    if dt_bias is None or dt_bias.dtype != torch.float32 or dt_bias.shape != (H, D):
        actual = None if dt_bias is None else (tuple(dt_bias.shape), dt_bias.dtype)
        return (
            f"strict TLE KDA requires float32 dt_bias with shape {(H, D)}, "
            f"got {actual}"
        )
    if A_log.device != q.device or dt_bias.device != q.device:
        return "strict TLE KDA requires A_log and dt_bias on the input device"
    if not A_log.is_contiguous() or not dt_bias.is_contiguous():
        return "strict TLE KDA requires contiguous A_log and dt_bias"

    N = B
    if cu_seqlens is not None:
        if B != 1:
            return "strict TLE KDA requires B=1 when cu_seqlens is provided"
        if (
            cu_seqlens.device != q.device
            or cu_seqlens.dtype != torch.long
            or cu_seqlens.ndim != 1
        ):
            return (
                "strict TLE KDA requires a 1D int64 cu_seqlens tensor on the "
                "input device"
            )
        if cu_seqlens.numel() < 2:
            return "strict TLE KDA requires cu_seqlens to contain at least two elements"
        N = cu_seqlens.numel() - 1

    if initial_state is not None:
        expected = (N, H, D, D)
        if initial_state.dtype != torch.float32 or initial_state.shape != expected:
            return (
                f"strict TLE KDA requires float32 initial_state with shape "
                f"{expected}"
            )
        if initial_state.device != q.device or not initial_state.is_contiguous():
            return (
                "strict TLE KDA requires contiguous initial_state on the input device"
            )
    return None


# =============================================================================
# Strict TLE path (K=V=128, BT=32, bf16, inference forward)
# =============================================================================


if HAS_STRICT_TLE_KDA:

    @triton.heuristics(
        {
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.autotune(
        configs=_KDA_INTRA_CONFIGS,
        key=["H", "HV", "K", "BT", "IS_VARLEN"],
    )
    @triton.jit(do_not_specialize=["T"])
    def _musa_strict_kda_fwd_intra_kernel(
        q,
        k,
        g,
        beta,
        ws,
        Aqk,
        Akk,
        g_last,
        A_log,
        dt_bias,
        lower_bound,
        scale,
        g_scale,
        l2norm_eps,
        cu_seqlens,
        chunk_indices,
        T,
        NT_TOTAL,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_tg, i_bh = tl.program_id(0), tl.program_id(1)
        i_t = i_tg
        i_hv = i_bh % HV
        i_h = i_hv // (HV // H)

        if IS_VARLEN:
            i_b = 0
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
            i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
        else:
            i_b = i_bh // HV
            bos = i_b.to(tl.int64) * T
            i_tg = i_b * tl.cdiv(T, BT) + i_t

        if i_t * BT >= T:
            return

        q += (bos * H + i_h) * K
        k += (bos * H + i_h) * K
        g += (bos * HV + i_hv) * K
        g_last += (i_tg * HV + i_hv).to(tl.int64) * K
        if IS_VARLEN:
            a_chunk = i_hv * NT_TOTAL + i_tg
        else:
            a_chunk = (i_b * HV + i_hv) * NT_TOTAL + i_t
        Aqk += a_chunk.to(tl.int64) * BT * BT
        Akk += a_chunk.to(tl.int64) * BT * BT
        ws += (bos * HV + i_hv) * 3 * K
        beta += bos * HV + i_hv

        o_i = tl.arange(0, BT)
        o_k = tl.arange(0, K)
        token_start = i_t * BT
        o_c = token_start + o_i
        m_c = o_c < T

        gc_buf = tle.gpu.alloc([BT, K], dtype=tl.float32, scope=tle.gpu.smem)

        rows = tl.broadcast_to(tl.arange(0, BT)[:, None], (BT, K))
        cols = tl.broadcast_to(tl.arange(0, K)[None, :], (BT, K))
        gc_sp = tle.gpu.local_ptr(gc_buf, (rows, cols))

        qk_off = (token_start + o_i)[:, None].to(tl.int64) * (H * K) + o_k[None, :]
        g_off = (token_start + o_i)[:, None].to(tl.int64) * (HV * K) + o_k[None, :]
        b_q = tl.load(q + qk_off, mask=m_c[:, None], other=0.0)
        b_k = tl.load(k + qk_off, mask=m_c[:, None], other=0.0)

        b_qf = b_q.to(tl.float32)
        b_kf = b_k.to(tl.float32)

        b_q_rstd = 1.0 / tl.sqrt(tl.sum(b_qf * b_qf, 1) + l2norm_eps)
        b_k_rstd = 1.0 / tl.sqrt(tl.sum(b_kf * b_kf, 1) + l2norm_eps)

        b_g = tl.load(g + g_off, mask=m_c[:, None], other=0.0).to(tl.float32)
        b_A = exp2(tl.load(A_log + i_hv).to(tl.float32) * g_scale)
        b_bias = tl.load(dt_bias + i_hv * K + o_k).to(tl.float32)
        b_g = b_g + b_bias[None, :]
        b_g = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g)
        tl.store(gc_sp, b_g)
        one_row = tl.broadcast_to(tl.arange(0, 1)[:, None], (1, K))
        col_row = tl.broadcast_to(tl.arange(0, K)[None, :], (1, K))
        b_acc = tl.zeros([1, K], dtype=tl.float32)
        for r in tl.static_range(BT):
            rp = tle.gpu.local_ptr(
                gc_buf, (tl.broadcast_to(one_row + r, (1, K)), col_row)
            )
            b_acc = b_acc + tl.load(rp)
            tl.store(rp, b_acc)

        b_gc_raw = tl.load(gc_sp)
        gc_lo = tl.min(tl.where(m_c[:, None], b_gc_raw, float("inf")), axis=0)
        gc_hi = tl.max(tl.where(m_c[:, None], b_gc_raw, float("-inf")), axis=0)
        b_gc_c = 0.5 * (gc_lo + gc_hi)
        b_gq = tl.where(m_c[:, None], exp2(b_gc_raw - b_gc_c[None, :]), 0.0)
        b_gk = tl.where(m_c[:, None], exp2(b_gc_c[None, :] - b_gc_raw), 0.0)

        b_kgt = tl.trans(b_kf * b_gk).to(b_k.dtype)
        b_Aqk = tl.dot((b_qf * b_gq).to(b_q.dtype), b_kgt, out_dtype=tl.float32)
        b_Akk = tl.dot((b_kf * b_gq).to(b_k.dtype), b_kgt, out_dtype=tl.float32)

        b_Aqk = b_Aqk * b_q_rstd[:, None] * b_k_rstd[None, :]
        b_Akk = b_Akk * b_k_rstd[:, None] * b_k_rstd[None, :]

        b_beta = tl.sigmoid(
            tl.load(beta + (token_start + o_i) * HV, mask=m_c, other=0.0).to(tl.float32)
        )

        m_Aqk = o_i[:, None] >= o_i[None, :]
        m_Akk = o_i[:, None] > o_i[None, :]
        m_I = o_i[:, None] == o_i[None, :]

        b_Aqk = tl.where(m_Aqk, b_Aqk * scale, 0.0)
        b_Akk = tl.where(m_Akk, b_Akk * b_beta[:, None], 0.0)

        aqk_off = o_i[:, None] * BT + o_i[None, :]
        tl.store(Aqk + aqk_off, b_Aqk.to(Aqk.dtype.element_ty))

        b_L = b_Akk.to(tl.float16)
        b_Ai = m_I.to(tl.float16) - b_L
        b_L2 = tl.dot(b_L, b_L, out_dtype=tl.float16)
        b_Ai = b_Ai + tl.dot(b_Ai, b_L2, out_dtype=tl.float16)
        b_L4 = tl.dot(b_L2, b_L2, out_dtype=tl.float16)
        b_Ai = b_Ai + tl.dot(b_Ai, b_L4, out_dtype=tl.float16)
        b_L8 = tl.dot(b_L4, b_L4, out_dtype=tl.float16)
        b_Ai = b_Ai + tl.dot(b_Ai, b_L8, out_dtype=tl.float16)

        tl.store(Akk + aqk_off, b_Ai.to(Akk.dtype.element_ty))

        b_k3 = b_kf * b_k_rstd[:, None]
        b_gk3 = tl.load(gc_sp)
        b_kb = b_k3 * b_beta[:, None] * exp2(b_gk3)
        ws_row = (token_start + o_i)[:, None].to(tl.int64) * (HV * 3 * K)

        tl.store(
            ws + ws_row + o_k[None, :], b_kb.to(ws.dtype.element_ty), mask=m_c[:, None]
        )

        b_q3 = b_qf * b_q_rstd[:, None]
        b_qg_val = b_q3 * exp2(b_gk3)
        tl.store(
            ws + ws_row + K + o_k[None, :],
            b_qg_val.to(ws.dtype.element_ty),
            mask=m_c[:, None],
        )

        last_local = (tl.minimum(BT, T - token_start) - 1).to(tl.int32)
        gn_rows = tl.broadcast_to(last_local + tl.zeros([1, K], dtype=tl.int32), (1, K))
        gn_cols = tl.broadcast_to(tl.arange(0, K)[None, :], (1, K))
        b_gn = tl.load(tle.gpu.local_ptr(gc_buf, (gn_rows, gn_cols)))
        tl.store(g_last + o_k[None, :], b_gn.to(g_last.dtype.element_ty))
        b_kg_val = b_k3 * tl.where(m_c[:, None], exp2(b_gn - b_gk3), 0)
        tl.store(
            ws + ws_row + 2 * K + o_k[None, :],
            b_kg_val.to(ws.dtype.element_ty),
            mask=m_c[:, None],
        )

    def _musa_strict_kda_fwd_intra(
        q,
        k,
        g,
        beta,
        scale,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_size=32,
        lower_bound=None,
        A_log=None,
        dt_bias=None,
    ):
        B, T_len, H, K = q.shape
        HV = g.shape[2]
        BT = chunk_size

        if chunk_indices is None and cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        NT = triton.cdiv(T_len, BT) if cu_seqlens is None else len(chunk_indices)
        grid = (NT, B * HV)

        T_padded = NT * BT
        g_last = torch.empty(B * NT, HV, K, device=q.device, dtype=torch.float32)

        _alloc = torch.empty
        ws = _alloc(B, T_padded, HV, 3 * K, device=q.device, dtype=q.dtype)
        Aqk = _alloc(B, HV, NT, BT, BT, device=q.device, dtype=q.dtype)
        Akk = _alloc(B, HV, NT, BT, BT, device=q.device, dtype=q.dtype)

        _musa_strict_kda_fwd_intra_kernel[grid](
            q=q,
            k=k,
            g=g,
            beta=beta,
            ws=ws,
            Aqk=Aqk,
            Akk=Akk,
            g_last=g_last,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            scale=scale,
            g_scale=RCP_LN2,
            l2norm_eps=1e-6,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T_len,
            NT_TOTAL=NT,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
        )
        return ws, Aqk, Akk, g_last

    # -------------------------------------------------------------------------
    # Kernel 2: state propagation + output
    # -------------------------------------------------------------------------

    @triton.heuristics(
        {
            "USE_INITIAL_STATE": lambda args: args["h0"].numel() > 1,
            "STORE_FINAL_STATE": lambda args: args["ht"].numel() > 1,
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.jit(do_not_specialize=["T"])
    def _musa_strict_kda_fwd_state_output_kernel(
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
        chunk_offsets,
        scale,
        T,
        NT_TOTAL,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_v, i_nh = tl.program_id(0), tl.program_id(1)

        # K is split into two fixed 64-wide halves below.
        tl.static_assert(K == 128, "plain strict state_output kernel assumes K=128")

        if IS_VARLEN:
            i_n = i_nh // HV
            i_h = i_nh % HV
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
            NT = tl.cdiv(T, BT)
            chunk_start = tl.load(chunk_offsets + i_n).to(tl.int32)
            state_row_start = bos
            a_base = (i_h * NT_TOTAL + chunk_start).to(tl.int64) * (BT * BT)
        else:
            i_n = i_nh // HV
            i_h = i_nh % HV
            bos = i_n.to(tl.int64) * T
            NT = tl.cdiv(T, BT)
            chunk_start = i_n * NT
            state_row_start = i_n.to(tl.int64) * NT * BT
            a_base = ((i_n * HV + i_h) * NT_TOTAL).to(tl.int64) * (BT * BT)

        o_i = tl.arange(0, BT)
        o_k1 = tl.arange(0, 64)
        o_k2 = 64 + tl.arange(0, 64)
        o_v = i_v * BV + tl.arange(0, BV)

        # The recurrent state is kept as two [64, BV] fp32 halves (matching the
        # block shape the Triton fallback autotunes to) instead of one
        # [K, BV] tile, to cut register pressure and shrink dot shapes.
        hk_off1 = o_v[:, None].to(tl.int64) * K + o_k1[None, :]
        hk_off2 = o_v[:, None].to(tl.int64) * K + o_k2[None, :]
        if USE_INITIAL_STATE:
            b_h1 = tl.trans(tl.load(h0 + i_nh.to(tl.int64) * K * V + hk_off1)).to(
                tl.float32
            )
            b_h2 = tl.trans(tl.load(h0 + i_nh.to(tl.int64) * K * V + hk_off2)).to(
                tl.float32
            )
        else:
            b_h1 = tl.zeros([64, BV], dtype=tl.float32)
            b_h2 = tl.zeros([64, BV], dtype=tl.float32)

        for i_t in range(NT):
            token_start = i_t * BT
            m_rows = (token_start + o_i) < T

            # ws rows are padded token positions; columns pack w|qg|kg.
            ws_row = (state_row_start + token_start + o_i)[:, None].to(tl.int64) * (
                HV * 3 * K
            ) + i_h * 3 * K
            b_w1 = tl.load(ws + ws_row + o_k1[None, :])
            b_w2 = tl.load(ws + ws_row + o_k2[None, :])
            b_qg1 = tl.load(ws + ws_row + K + o_k1[None, :])
            b_qg2 = tl.load(ws + ws_row + K + o_k2[None, :])
            b_kg1 = tl.load(ws + ws_row + 2 * K + o_k1[None, :])
            b_kg2 = tl.load(ws + ws_row + 2 * K + o_k2[None, :])

            a_off = a_base + i_t * (BT * BT) + o_i[:, None] * BT + o_i[None, :]
            b_Aqk = tl.load(Aqk + a_off)
            b_Akk = tl.load(Akk + a_off)

            gk_off = ((chunk_start + i_t) * HV + i_h).to(tl.int64) * K
            b_gk1 = tl.load(gk + gk_off + o_k1)
            b_gk2 = tl.load(gk + gk_off + o_k2)

            v_off = ((bos + token_start + o_i)[:, None] * HV + i_h).to(
                tl.int64
            ) * V + o_v[None, :]
            b_v_raw = tl.load(v + v_off, mask=m_rows[:, None], other=0.0)
            b_beta = tl.load(
                beta + ((bos + token_start + o_i) * HV + i_h).to(tl.int64),
                mask=m_rows,
                other=0.0,
            )
            # Match the ws producer: v * sigmoid(beta) rounded to input dtype.
            b_vb = (
                b_v_raw.to(tl.float32) * tl.sigmoid(b_beta.to(tl.float32))[:, None]
            ).to(b_v_raw.dtype)

            b_w1 = tl.where(m_rows[:, None], b_w1, 0)
            b_w2 = tl.where(m_rows[:, None], b_w2, 0)
            b_qg1 = tl.where(m_rows[:, None], b_qg1, 0)
            b_qg2 = tl.where(m_rows[:, None], b_qg2, 0)
            b_kg1 = tl.where(m_rows[:, None], b_kg1, 0)
            b_kg2 = tl.where(m_rows[:, None], b_kg2, 0)

            b_h1_bf = b_h1.to(tl.bfloat16)
            b_h2_bf = b_h2.to(tl.bfloat16)
            b_kh = tl.dot(b_w1, b_h1_bf) + tl.dot(b_w2, b_h2_bf)
            b_diff = b_vb.to(tl.float32) - b_kh
            b_v = tl.dot(b_Akk, b_diff.to(tl.bfloat16))
            b_qh = tl.dot(b_qg1, b_h1_bf) + tl.dot(b_qg2, b_h2_bf)
            b_o = scale * b_qh + tl.dot(b_Aqk, b_v.to(tl.bfloat16))

            tl.store(o + v_off, b_o.to(o.dtype.element_ty), mask=m_rows[:, None])

            b_v16 = b_v.to(tl.bfloat16)
            b_h1 = b_h1 * exp2(b_gk1)[:, None] + tl.dot(tl.trans(b_kg1), b_v16)
            b_h2 = b_h2 * exp2(b_gk2)[:, None] + tl.dot(tl.trans(b_kg2), b_v16)

        if STORE_FINAL_STATE:
            tl.store(
                ht + i_nh.to(tl.int64) * K * V + hk_off1,
                tl.trans(b_h1).to(ht.dtype.element_ty),
            )
            tl.store(
                ht + i_nh.to(tl.int64) * K * V + hk_off2,
                tl.trans(b_h2).to(ht.dtype.element_ty),
            )

    def _musa_strict_kda_fwd_state_output(
        v: torch.Tensor,
        beta: torch.Tensor,
        Akk: torch.Tensor,
        gk: torch.Tensor,
        Aqk: torch.Tensor,
        ws: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        chunk_size: int = 32,
        _pinned_cfg: tuple | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, _, HV, packed_K = ws.shape
        K = packed_K // 3
        T_actual = v.shape[1]
        V = v.shape[-1]
        BT = chunk_size

        if cu_seqlens is None:
            N = B
            chunk_offsets = None
        else:
            N = len(cu_seqlens) - 1
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)

        final_state = None
        if output_final_state:
            final_state = ws.new_empty(N, HV, V, K, dtype=torch.float32)

        o = torch.empty(B, T_actual, HV, V, device=ws.device, dtype=v.dtype)

        h0_arg = (
            initial_state
            if initial_state is not None
            else ws.new_empty(1, dtype=torch.float32)
        )
        ht_arg = (
            final_state
            if final_state is not None
            else ws.new_empty(1, dtype=torch.float32)
        )

        def _launch(BV: int, num_warps: int, num_stages: int) -> None:
            _musa_strict_kda_fwd_state_output_kernel[(triton.cdiv(V, BV), N * HV)](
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
                chunk_offsets=chunk_offsets,
                scale=scale,
                T=T_actual,
                NT_TOTAL=ws.shape[1] // BT,
                HV=HV,
                K=K,
                V=V,
                BT=BT,
                BV=BV,
                num_warps=num_warps,
                num_stages=num_stages,
            )

        if _pinned_cfg is not None:
            # Config chosen by in-pipeline tuning at the wrapper level; this
            # is the metric that matters (standalone kernel2 timing misses
            # scheduling/L2 effects that only appear after kernel1 runs).
            _launch(*_pinned_cfg)
            return o, final_state

        # Standalone fallback: reached only when kernel2 is launched without
        # the wrapper.
        tune_key = (
            "strict-solo",
            HV,
            K,
            V,
            BT,
            cu_seqlens is not None,
            h0_arg.numel() > 1,
            ht_arg.numel() > 1,
        )
        cfg = _KDA_SO_BEST.get(tune_key)
        if cfg is None:
            cfg = _kda_tune_state_output(_launch, _kda_so_candidates(V))
            _KDA_SO_BEST[tune_key] = cfg
        _launch(*cfg)

        return o, final_state


def musa_chunk_kda_fwd_infer_strict_tle(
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
    chunk_size: int = 32,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    reason = musa_strict_tle_input_error(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=False,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
    )
    if reason is not None:
        raise ValueError(reason)

    if scale is None:
        scale = q.shape[-1] ** -0.5

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)

    ws, Aqk, Akk, g_last = _musa_strict_kda_fwd_intra(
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
    )

    pipe_key = (
        "strict-pipe",
        q.shape[2],
        q.shape[3],
        v.shape[-1],
        chunk_size,
        cu_seqlens is not None,
        initial_state is not None,
        bool(output_final_state),
    )
    pinned_cfg = _KDA_SO_BEST.get(pipe_key)
    if pinned_cfg is None:
        candidates = _kda_so_candidates(v.shape[-1])

        def run_once(*cfg):
            ws_r, Aqk_r, Akk_r, g_last_r = _musa_strict_kda_fwd_intra(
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
            )
            _musa_strict_kda_fwd_state_output(
                v=v,
                beta=beta,
                Akk=Akk_r,
                gk=g_last_r,
                Aqk=Aqk_r,
                ws=ws_r,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                _pinned_cfg=cfg,
            )

        pinned_cfg = _kda_tune_state_output(run_once, candidates)
        _KDA_SO_BEST[pipe_key] = pinned_cfg

    return _musa_strict_kda_fwd_state_output(
        v=v,
        beta=beta,
        Akk=Akk,
        gk=g_last,
        Aqk=Aqk,
        ws=ws,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        _pinned_cfg=pinned_cfg,
    )


# =============================================================================
# Triton fallback path (portable, used when TLE is unavailable or inputs
# exceed the TLE envelope)
# =============================================================================


@triton.jit
def _softplus(x):
    return tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "STORE_QG": lambda args: args["qg"] is not None,
        "STORE_KG": lambda args: args["kg"] is not None,
        "USE_GATE_IN_KERNEL": lambda args: args["A_log"] is not None,
        "USE_QK_L2NORM": lambda args: args["use_qk_l2norm"],
        "APPLY_BETA_SIGMOID": lambda args: args["apply_beta_sigmoid"],
        "USE_LOWER_BOUND": lambda args: args["lower_bound"] is not None,
        "HAS_DT_BIAS": lambda args: args["dt_bias"] is not None,
    }
)
# The search space comes from `runtime.get_tuned_config("chunk_kda_intra")`
# (re-exported as _INTRA_TUNED_CONFIGS, which also honours the
# FG_KDA_INTRA_* env pins).  This stays on plain Triton autotune: libtuner
# issues two SQLite ConfigCache lookups on every launch (~1.8 ms on MUSA),
# which would dominate these sub-millisecond kernels.
@triton.autotune(
    configs=_INTRA_TUNED_CONFIGS,
    key=["H", "HV", "K", "V", "BT"],
)
@triton.jit(do_not_specialize=["T"])
def _musa_kda_fwd_intra_triton_kernel(
    q,
    k,
    v,
    g,
    beta,
    w,
    u,
    qg,
    kg,
    Aqk,
    Akk,
    g_out,
    A_log,
    dt_bias,
    lower_bound,
    scale,
    g_scale,
    l2norm_eps,
    use_qk_l2norm,
    apply_beta_sigmoid,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STORE_QG: tl.constexpr,
    STORE_KG: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
):
    i_t = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    if i_t * BT >= T:
        return

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    g_out += (bos * HV + i_hv) * K
    v += (bos * HV + i_hv) * V
    Aqk += (bos * HV + i_hv) * BT
    Akk += (bos * HV + i_hv) * BT
    w += (bos * HV + i_hv) * K
    u += (bos * HV + i_hv) * V
    beta += bos * HV + i_hv
    if STORE_QG:
        qg += (bos * HV + i_hv) * K
    if STORE_KG:
        kg += (bos * HV + i_hv) * K

    o_i = tl.arange(0, BT)
    token_start = i_t * BT
    o_c = token_start + o_i
    m_c = o_c < T

    # Phase 0: L2 norm on q/k (optional) + beta sigmoid (optional)。
    if USE_QK_L2NORM:
        b_q_ss = tl.zeros([BT], dtype=tl.float32)
        b_k_ss = tl.zeros([BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_kc = m_c[:, None] & m_k[None, :]
            qk_off = o_c[:, None].to(tl.int64) * (H * K) + o_k[None, :]
            b_q = tl.load(q + qk_off, mask=m_kc, other=0.0).to(tl.float32)
            b_k = tl.load(k + qk_off, mask=m_kc, other=0.0).to(tl.float32)
            b_q_ss += tl.sum(b_q * b_q, 1)
            b_k_ss += tl.sum(b_k * b_k, 1)

        b_q_rstd = 1.0 / tl.sqrt(b_q_ss + l2norm_eps)
        b_k_rstd = 1.0 / tl.sqrt(b_k_ss + l2norm_eps)

    b_beta = tl.load(beta + o_c * HV, mask=m_c, other=0.0).to(tl.float32)
    if APPLY_BETA_SIGMOID:
        b_beta = tl.sigmoid(b_beta)

    # Phase 1: cumsum(g) + intra-chunk Aqk/Akk
    b_Aqk = tl.zeros([BT, BT], dtype=tl.float32)
    b_Akk = tl.zeros([BT, BT], dtype=tl.float32)

    if USE_GATE_IN_KERNEL:
        b_A = exp2(tl.load(A_log + i_hv).to(tl.float32) * g_scale)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_kc = m_c[:, None] & m_k[None, :]
        qk_off = o_c[:, None].to(tl.int64) * (H * K) + o_k[None, :]
        g_off = o_c[:, None].to(tl.int64) * (HV * K) + o_k[None, :]

        b_q = tl.load(q + qk_off, mask=m_kc, other=0.0).to(tl.float32)
        b_k = tl.load(k + qk_off, mask=m_kc, other=0.0).to(tl.float32)
        if USE_QK_L2NORM:
            b_q = b_q * b_q_rstd[:, None]
            b_k = b_k * b_k_rstd[:, None]
        b_g = tl.load(g + g_off, mask=m_kc, other=0.0).to(tl.float32)
        if USE_GATE_IN_KERNEL:
            if HAS_DT_BIAS:
                b_bias = tl.load(dt_bias + i_hv * K + o_k, mask=m_k, other=0.0).to(
                    tl.float32
                )
                b_g = b_g + b_bias[None, :]
            if USE_LOWER_BOUND:
                b_g = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g)
            else:
                b_g = -b_A * _softplus(b_g) * g_scale
        else:
            b_g = b_g * g_scale
        b_g = tl.cumsum(b_g, axis=0)

        tl.store(g_out + g_off, b_g.to(g_out.dtype.element_ty), mask=m_kc)

        gc_lo = tl.min(tl.where(m_c[:, None], b_g, float("inf")), axis=0)
        gc_hi = tl.max(tl.where(m_c[:, None], b_g, float("-inf")), axis=0)
        b_gc_c = 0.5 * (gc_lo + gc_hi)
        b_gq = tl.where(m_c[:, None], exp2(b_g - b_gc_c[None, :]), 0.0)
        b_gk = tl.where(m_c[:, None], exp2(b_gc_c[None, :] - b_g), 0.0)

        b_kgt = tl.trans(b_k * b_gk)
        b_Aqk += tl.dot(b_q * b_gq, b_kgt)
        b_Akk += tl.dot(b_k * b_gq, b_kgt)

    # Causal mask
    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_Aqk = tl.where(m_Aqk, b_Aqk * scale, 0.0)
    b_Akk = tl.where(m_Akk, b_Akk * b_beta[:, None], 0.0)

    aqk_off = o_c[:, None].to(tl.int64) * (HV * BT) + o_i[None, :]
    tl.store(Aqk + aqk_off, b_Aqk.to(Aqk.dtype.element_ty), mask=m_c[:, None])

    # Phase 2: Solve (I + L)^{-1} via parallel prefix
    b_L = b_Akk.to(tl.float16)
    b_Ai = m_I.to(tl.float16) - b_L
    b_L2 = tl.dot(b_L, b_L, out_dtype=tl.float16)
    b_Ai = b_Ai + tl.dot(b_Ai, b_L2, out_dtype=tl.float16)
    b_L4 = tl.dot(b_L2, b_L2, out_dtype=tl.float16)
    b_Ai = b_Ai + tl.dot(b_Ai, b_L4, out_dtype=tl.float16)
    b_L8 = tl.dot(b_L4, b_L4, out_dtype=tl.float16)
    b_Ai = b_Ai + tl.dot(b_Ai, b_L8, out_dtype=tl.float16)

    tl.store(Akk + aqk_off, b_Ai.to(Akk.dtype.element_ty), mask=m_c[:, None])

    # Phase 3: w, u, qg, kg
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_cv = m_c[:, None] & m_v[None, :]
        v_off = o_c[:, None].to(tl.int64) * (HV * V) + o_v[None, :]
        b_v = tl.load(v + v_off, mask=m_cv, other=0.0)
        b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_Ai.to(b_vb.dtype), b_vb)
        tl.store(u + v_off, b_u.to(u.dtype.element_ty), mask=m_cv)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_kc = m_c[:, None] & m_k[None, :]
        qk_off = o_c[:, None].to(tl.int64) * (H * K) + o_k[None, :]
        g_off = o_c[:, None].to(tl.int64) * (HV * K) + o_k[None, :]
        b_k = (
            tl.load(k + qk_off, mask=m_kc, other=0.0).to(tl.float32) * b_k_rstd[:, None]
        )
        b_gk = tl.load(g_out + g_off, mask=m_kc, other=0.0).to(tl.float32)
        b_kb = b_k * b_beta[:, None] * exp2(b_gk)

        if STORE_QG:
            b_q = (
                tl.load(q + qk_off, mask=m_kc, other=0.0).to(tl.float32)
                * b_q_rstd[:, None]
            )
            b_qg_val = b_q * exp2(b_gk)
            tl.store(qg + g_off, b_qg_val.to(qg.dtype.element_ty), mask=m_kc)

        if STORE_KG:
            last_idx = tl.minimum(token_start + BT, T) - 1
            b_gn = tl.load(g_out + last_idx * (HV * K) + o_k, mask=m_k, other=0.0).to(
                tl.float32
            )
            b_kg_val = b_k * tl.where(m_c[:, None], exp2(b_gn[None, :] - b_gk), 0)
            tl.store(kg + g_off, b_kg_val.to(kg.dtype.element_ty), mask=m_kc)

        b_w = tl.dot(b_Ai.to(b_kb.to(b_k.dtype).dtype), b_kb.to(b_k.dtype))
        tl.store(w + g_off, b_w.to(w.dtype.element_ty), mask=m_kc)


def _musa_kda_fwd_intra_triton(
    q,
    k,
    v,
    g,
    beta,
    scale,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_size=32,
    lower_bound=None,
    A_log=None,
    dt_bias=None,
    use_qk_l2norm=True,
    apply_beta_sigmoid=True,
):
    """Fused intra-chunk computation. Returns (w, u, qg, kg, Aqk, Akk, g_cumsum)."""
    B, T_len, H, K = q.shape
    HV = g.shape[2]
    V = v.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T_len, BT) if cu_seqlens is None else len(chunk_indices)
    grid = (NT, B * HV)

    g_out = torch.empty(B, T_len, HV, K, device=q.device, dtype=torch.float32)
    w = torch.empty(B, T_len, HV, K, device=q.device, dtype=q.dtype)
    u = torch.empty(B, T_len, HV, V, device=q.device, dtype=q.dtype)
    qg = torch.empty(B, T_len, HV, K, device=q.device, dtype=q.dtype)
    kg = torch.empty(B, T_len, HV, K, device=q.device, dtype=q.dtype)
    Aqk = torch.empty(B, T_len, HV, BT, device=q.device, dtype=q.dtype)
    Akk = torch.zeros(B, T_len, HV, BT, device=q.device, dtype=q.dtype)

    _musa_kda_fwd_intra_triton_kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        w=w,
        u=u,
        qg=qg,
        kg=kg,
        Aqk=Aqk,
        Akk=Akk,
        g_out=g_out,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        scale=scale,
        g_scale=RCP_LN2,
        l2norm_eps=1e-6,
        use_qk_l2norm=use_qk_l2norm,
        apply_beta_sigmoid=apply_beta_sigmoid,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T_len,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
    )
    return w, u, qg, kg, Aqk, Akk, g_out


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
# The search space comes from `runtime.get_tuned_config("chunk_kda_ho")`
# (re-exported as _HO_TUNED_CONFIGS, which also honours the FG_KDA_HO_* env
# pins).  Plain Triton autotune for the same SQLite-cost reason as the
# intra kernel above.
@triton.autotune(
    configs=_HO_TUNED_CONFIGS,
    key=["HV", "K", "V", "BT"],
)
@triton.jit(do_not_specialize=["T"])
def _musa_kda_fwd_h_o_triton_kernel(
    kg,
    w,
    u,
    gk,
    qg,
    Aqk,
    o,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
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
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)

    if IS_VARLEN:
        i_n = i_nh // HV
        i_h = i_nh % HV
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        i_n = i_nh // HV
        i_h = i_nh % HV
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)

    kg += (bos * HV + i_h).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    u += (bos * HV + i_h).to(tl.int64) * V
    gk += (bos * HV + i_h).to(tl.int64) * K
    qg += (bos * HV + i_h).to(tl.int64) * K
    Aqk += (bos * HV + i_h).to(tl.int64) * BT
    o += (bos * HV + i_h).to(tl.int64) * V

    o_i = tl.arange(0, BT)
    o_64 = tl.arange(0, 64)
    m_v = (i_v * BV + tl.arange(0, BV)) < V

    if STATE_V_FIRST:
        b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 128:
            b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 192:
            b_h4 = tl.zeros([BV, 64], dtype=tl.float32)
    else:
        b_h1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 128:
            b_h3 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 192:
            b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            hk_off = (i_v * BV + tl.arange(0, BV))[:, None].to(tl.int64) * K + o_64[
                None, :
            ]
            b_h1 += tl.load(
                h0 + i_nh * K * V + hk_off, mask=m_v[:, None], other=0.0
            ).to(tl.float32)
            if K > 64:
                b_h2 += tl.load(
                    h0 + i_nh * K * V + 64 + hk_off,
                    mask=m_v[:, None],
                    other=0.0,
                ).to(tl.float32)
            if K > 128:
                b_h3 += tl.load(
                    h0 + i_nh * K * V + 128 + hk_off,
                    mask=m_v[:, None],
                    other=0.0,
                ).to(tl.float32)
            if K > 192:
                b_h4 += tl.load(
                    h0 + i_nh * K * V + 192 + hk_off,
                    mask=m_v[:, None],
                    other=0.0,
                ).to(tl.float32)
        else:
            hk_off = (
                o_64[:, None].to(tl.int64) * V + (i_v * BV + tl.arange(0, BV))[None, :]
            )
            b_h1 += tl.load(
                h0 + i_nh * K * V + hk_off, mask=m_v[None, :], other=0.0
            ).to(tl.float32)
            if K > 64:
                b_h2 += tl.load(
                    h0 + i_nh * K * V + 64 * V + hk_off,
                    mask=m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
            if K > 128:
                b_h3 += tl.load(
                    h0 + i_nh * K * V + 128 * V + hk_off,
                    mask=m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
            if K > 192:
                b_h4 += tl.load(
                    h0 + i_nh * K * V + 192 * V + hk_off,
                    mask=m_v[None, :],
                    other=0.0,
                ).to(tl.float32)

    for i_t in range(NT):
        token_start = i_t * BT
        o_c = token_start + o_i
        m_t = o_c < T

        # v_new = u - w @ h
        w_off = o_c[:, None].to(tl.int64) * (HV * K) + o_64[None, :]
        b_w = tl.load(w + w_off, mask=m_t[:, None], other=0.0)
        if STATE_V_FIRST:
            b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        else:
            b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
        if K > 64:
            b_w = tl.load(w + 64 + w_off, mask=m_t[:, None], other=0.0)
            if STATE_V_FIRST:
                b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
            else:
                b_v += tl.dot(b_w, b_h2.to(b_w.dtype))
        if K > 128:
            b_w = tl.load(w + 128 + w_off, mask=m_t[:, None], other=0.0)
            if STATE_V_FIRST:
                b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
            else:
                b_v += tl.dot(b_w, b_h3.to(b_w.dtype))
        if K > 192:
            b_w = tl.load(w + 192 + w_off, mask=m_t[:, None], other=0.0)
            if STATE_V_FIRST:
                b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
            else:
                b_v += tl.dot(b_w, b_h4.to(b_w.dtype))
        u_off = (
            o_c[:, None].to(tl.int64) * (HV * V)
            + (i_v * BV + tl.arange(0, BV))[None, :]
        )
        m_tv = m_t[:, None] & m_v[None, :]
        b_v = tl.load(u + u_off, mask=m_tv, other=0.0) - b_v

        # output = scale * qg @ h + Aqk @ v_new
        qg_off = w_off
        b_qg = tl.load(qg + qg_off, mask=m_t[:, None], other=0.0)
        if STATE_V_FIRST:
            b_o = tl.dot(b_qg, tl.trans(b_h1).to(b_qg.dtype))
        else:
            b_o = tl.dot(b_qg, b_h1.to(b_qg.dtype))
        if K > 64:
            b_qg = tl.load(qg + 64 + qg_off, mask=m_t[:, None], other=0.0)
            if STATE_V_FIRST:
                b_o += tl.dot(b_qg, tl.trans(b_h2).to(b_qg.dtype))
            else:
                b_o += tl.dot(b_qg, b_h2.to(b_qg.dtype))
        if K > 128:
            b_qg = tl.load(qg + 128 + qg_off, mask=m_t[:, None], other=0.0)
            if STATE_V_FIRST:
                b_o += tl.dot(b_qg, tl.trans(b_h3).to(b_qg.dtype))
            else:
                b_o += tl.dot(b_qg, b_h3.to(b_qg.dtype))
        if K > 192:
            b_qg = tl.load(qg + 192 + qg_off, mask=m_t[:, None], other=0.0)
            if STATE_V_FIRST:
                b_o += tl.dot(b_qg, tl.trans(b_h4).to(b_qg.dtype))
            else:
                b_o += tl.dot(b_qg, b_h4.to(b_qg.dtype))
        b_o *= scale

        aqk_off = o_c[:, None].to(tl.int64) * (HV * BT) + o_i[None, :]
        b_Aqk = tl.load(Aqk + aqk_off, mask=m_t[:, None], other=0.0)
        b_o += tl.dot(b_Aqk.to(b_v.dtype), b_v)

        tl.store(o + u_off, b_o.to(o.dtype.element_ty), mask=m_tv)

        # decay: h *= exp2(gk_last)
        last_idx = tl.minimum(token_start + BT, T) - 1
        b_gk_last1 = tl.load(
            gk + last_idx * (HV * K) + o_64, mask=(o_64 < K), other=0.0
        ).to(tl.float32)
        if STATE_V_FIRST:
            b_h1 *= exp2(b_gk_last1)[None, :]
        else:
            b_h1 *= exp2(b_gk_last1)[:, None]
        if K > 64:
            o_k2 = 64 + o_64
            b_gk_last2 = tl.load(
                gk + last_idx * (HV * K) + o_k2, mask=(o_k2 < K), other=0.0
            ).to(tl.float32)
            if STATE_V_FIRST:
                b_h2 *= exp2(b_gk_last2)[None, :]
            else:
                b_h2 *= exp2(b_gk_last2)[:, None]
        if K > 128:
            o_k3 = 128 + o_64
            b_gk_last3 = tl.load(
                gk + last_idx * (HV * K) + o_k3, mask=(o_k3 < K), other=0.0
            ).to(tl.float32)
            if STATE_V_FIRST:
                b_h3 *= exp2(b_gk_last3)[None, :]
            else:
                b_h3 *= exp2(b_gk_last3)[:, None]
        if K > 192:
            o_k4 = 192 + o_64
            b_gk_last4 = tl.load(
                gk + last_idx * (HV * K) + o_k4, mask=(o_k4 < K), other=0.0
            ).to(tl.float32)
            if STATE_V_FIRST:
                b_h4 *= exp2(b_gk_last4)[None, :]
            else:
                b_h4 *= exp2(b_gk_last4)[:, None]

        # state update: h += kg^T @ v_new
        b_v = b_v.to(kg.dtype.element_ty)
        kg_off = o_64[:, None] + o_c[None, :].to(tl.int64) * (HV * K)
        b_kg = tl.load(kg + kg_off, mask=m_t[None, :], other=0.0)
        if STATE_V_FIRST:
            b_h1 += tl.trans(tl.dot(b_kg, b_v))
        else:
            b_h1 += tl.dot(b_kg, b_v)
        if K > 64:
            b_kg = tl.load(kg + 64 + kg_off, mask=m_t[None, :], other=0.0)
            if STATE_V_FIRST:
                b_h2 += tl.trans(tl.dot(b_kg, b_v))
            else:
                b_h2 += tl.dot(b_kg, b_v)
        if K > 128:
            b_kg = tl.load(kg + 128 + kg_off, mask=m_t[None, :], other=0.0)
            if STATE_V_FIRST:
                b_h3 += tl.trans(tl.dot(b_kg, b_v))
            else:
                b_h3 += tl.dot(b_kg, b_v)
        if K > 192:
            b_kg = tl.load(kg + 192 + kg_off, mask=m_t[None, :], other=0.0)
            if STATE_V_FIRST:
                b_h4 += tl.trans(tl.dot(b_kg, b_v))
            else:
                b_h4 += tl.dot(b_kg, b_v)

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            hk_off = (i_v * BV + tl.arange(0, BV))[:, None].to(tl.int64) * K + o_64[
                None, :
            ]
            tl.store(
                ht + i_nh * K * V + hk_off,
                b_h1.to(ht.dtype.element_ty),
                mask=m_v[:, None],
            )
            if K > 64:
                tl.store(
                    ht + i_nh * K * V + 64 + hk_off,
                    b_h2.to(ht.dtype.element_ty),
                    mask=m_v[:, None],
                )
            if K > 128:
                tl.store(
                    ht + i_nh * K * V + 128 + hk_off,
                    b_h3.to(ht.dtype.element_ty),
                    mask=m_v[:, None],
                )
            if K > 192:
                tl.store(
                    ht + i_nh * K * V + 192 + hk_off,
                    b_h4.to(ht.dtype.element_ty),
                    mask=m_v[:, None],
                )
        else:
            hk_off = (
                o_64[:, None].to(tl.int64) * V + (i_v * BV + tl.arange(0, BV))[None, :]
            )
            tl.store(
                ht + i_nh * K * V + hk_off,
                b_h1.to(ht.dtype.element_ty),
                mask=m_v[None, :],
            )
            if K > 64:
                tl.store(
                    ht + i_nh * K * V + 64 * V + hk_off,
                    b_h2.to(ht.dtype.element_ty),
                    mask=m_v[None, :],
                )
            if K > 128:
                tl.store(
                    ht + i_nh * K * V + 128 * V + hk_off,
                    b_h3.to(ht.dtype.element_ty),
                    mask=m_v[None, :],
                )
            if K > 192:
                tl.store(
                    ht + i_nh * K * V + 192 * V + hk_off,
                    b_h4.to(ht.dtype.element_ty),
                    mask=m_v[None, :],
                )


# ---------------------------------------------------------------------------
# Single-accumulator variant of the state/output kernel
# ---------------------------------------------------------------------------
# The kernel above keeps the state as one [64, BV] tile per 64 columns of K and
# therefore issues two chained dots per operand (`v_new`, `o`, `h += kg^T v_new`)
# inside the serial loop, i.e. five dots per 32-token step.  Because every one
# of them accumulates into the same result, holding K in a single [K, BV] tile
# is free in registers (K*BV floats either way, K in {64, 128}) but turns each
# pair into a single dot: three dots per step, and one accumulator chain instead
# of two.  The recurrence at (1, 8192, 8, 128, 128) is latency bound (256 serial
# steps over 16 programs), so shortening the step matters more than bytes.
#
# Only used for the non state-v-first layout without varlen, which is what the
# cumulative-g entry drives; everything else keeps the kernel above.


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
    }
)
@triton.autotune(
    configs=_HO_TUNED_CONFIGS,
    key=["HV", "K", "V", "BT"],
)
@triton.jit(do_not_specialize=["T"])
def _musa_kda_fwd_h_o_unified_kernel(
    kg,
    w,
    u,
    gk,
    qg,
    Aqk,
    o,
    h0,
    ht,
    scale,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n = i_nh // HV
    i_h = i_nh % HV
    bos = i_n * T
    NT = tl.cdiv(T, BT)

    kg += (bos * HV + i_h).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    u += (bos * HV + i_h).to(tl.int64) * V
    gk += (bos * HV + i_h).to(tl.int64) * K
    qg += (bos * HV + i_h).to(tl.int64) * K
    Aqk += (bos * HV + i_h).to(tl.int64) * BT
    o += (bos * HV + i_h).to(tl.int64) * V

    o_i = tl.arange(0, BT)
    o_k = tl.arange(0, K)
    o_bv = i_v * BV + tl.arange(0, BV)
    m_v = o_bv < V

    hk_off = o_k[:, None].to(tl.int64) * V + o_bv[None, :]
    b_h = tl.zeros([K, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        b_h += tl.load(h0 + i_nh * K * V + hk_off, mask=m_v[None, :], other=0.0).to(
            tl.float32
        )

    for i_t in range(NT):
        token_start = i_t * BT
        o_c = token_start + o_i
        m_t = o_c < T
        m_tv = m_t[:, None] & m_v[None, :]

        # v_new = u - w @ h
        w_off = o_c[:, None].to(tl.int64) * (HV * K) + o_k[None, :]
        b_w = tl.load(w + w_off, mask=m_t[:, None], other=0.0)
        b_v = tl.dot(b_w, b_h.to(b_w.dtype))
        u_off = o_c[:, None].to(tl.int64) * (HV * V) + o_bv[None, :]
        b_v = tl.load(u + u_off, mask=m_tv, other=0.0) - b_v

        # output = scale * qg @ h + Aqk @ v_new
        b_qg = tl.load(qg + w_off, mask=m_t[:, None], other=0.0)
        b_o = tl.dot(b_qg, b_h.to(b_qg.dtype)) * scale
        aqk_off = o_c[:, None].to(tl.int64) * (HV * BT) + o_i[None, :]
        b_Aqk = tl.load(Aqk + aqk_off, mask=m_t[:, None], other=0.0)
        b_o += tl.dot(b_Aqk.to(b_v.dtype), b_v)
        tl.store(o + u_off, b_o.to(o.dtype.element_ty), mask=m_tv)

        # decay: h *= exp2(gk_last)
        last_idx = tl.minimum(token_start + BT, T) - 1
        b_gk_last = tl.load(gk + last_idx * (HV * K) + o_k).to(tl.float32)
        b_h *= exp2(b_gk_last)[:, None]

        # state update: h += kg^T @ v_new
        b_v = b_v.to(kg.dtype.element_ty)
        kg_off = o_k[:, None] + o_c[None, :].to(tl.int64) * (HV * K)
        b_kg = tl.load(kg + kg_off, mask=m_t[None, :], other=0.0)
        b_h += tl.dot(b_kg, b_v)

    if STORE_FINAL_STATE:
        tl.store(
            ht + i_nh * K * V + hk_off,
            b_h.to(ht.dtype.element_ty),
            mask=m_v[None, :],
        )


def _ho_unified_enabled(state_v_first, cu_seqlens, chunk_indices, K):
    if state_v_first or cu_seqlens is not None or chunk_indices is not None:
        return False
    if K > 128:
        return False
    raw = os.environ.get("FG_KDA_HO_UNIFIED", "1").strip().lower()
    return raw not in ("0", "off", "false")


def _musa_kda_fwd_h_o_triton(
    kg,
    w,
    u,
    gk,
    qg,
    Aqk,
    scale,
    initial_state=None,
    output_final_state=False,
    state_v_first=False,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_size=32,
):
    """Fused state propagation + output."""
    B, T, HV, K = kg.shape
    V = u.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    if cu_seqlens is None:
        N = B
        chunk_offsets = None
    else:
        N = len(cu_seqlens) - 1
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)

    final_state = None
    if output_final_state:
        if state_v_first:
            final_state = kg.new_zeros(N, HV, V, K, dtype=torch.float32)
        else:
            final_state = kg.new_zeros(N, HV, K, V, dtype=torch.float32)

    # Every element of `o` is written by the kernel below: the store is masked to
    # the live tokens and V columns, so no zero fill is needed (the memset cost
    # ~10 us of the 2.3 ms call at (1, 8192, 8, 128, 128)).
    o = torch.empty(B, T, HV, V, device=kg.device, dtype=u.dtype)

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * HV)

    if _ho_unified_enabled(state_v_first, cu_seqlens, chunk_indices, K):
        _musa_kda_fwd_h_o_unified_kernel[grid](
            kg=kg,
            w=w,
            u=u,
            gk=gk,
            qg=qg,
            Aqk=Aqk,
            o=o,
            h0=initial_state,
            ht=final_state,
            scale=scale,
            T=T,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
        )
        return o, final_state

    _musa_kda_fwd_h_o_triton_kernel[grid](
        kg=kg,
        w=w,
        u=u,
        gk=gk,
        qg=qg,
        Aqk=Aqk,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
    )
    return o, final_state


def musa_chunk_kda_fwd_infer_triton(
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
    chunk_size: int = 32,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Plain-Triton inference forward for chunk KDA (TLE-free fallback)."""
    BT = chunk_size

    if scale is None:
        scale = q.shape[-1] ** -0.5

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)

    w, u, qg, kg, Aqk, Akk, g_cumsum = _musa_kda_fwd_intra_triton(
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
    )

    return _musa_kda_fwd_h_o_triton(
        kg=kg,
        w=w,
        u=u,
        gk=g_cumsum,
        qg=qg,
        Aqk=Aqk,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=BT,
    )


# =============================================================================
# Input validation (shared by both paths)
# =============================================================================


def _musa_validate_chunk_kda_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    chunk_size: int,
    state_v_first: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    safe_gate: bool,
    lower_bound: float | None,
) -> None:
    if torch.is_grad_enabled():
        raise RuntimeError("chunk_kda TLE path only supports inference/no-grad mode")
    if chunk_size != 32:
        raise ValueError(f"chunk_kda TLE path requires chunk_size=32, got {chunk_size}")
    supported_dtypes = (torch.bfloat16, torch.float16)
    for name, tensor in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.device.type != "musa":
            raise ValueError(f"{name} must be a MUSA tensor, got {tensor.device}")
        if tensor.device != q.device:
            raise ValueError(f"{name} must be on the same device as q")
        if tensor.dtype not in supported_dtypes:
            raise ValueError(
                f"chunk_kda TLE path requires {name} dtype to be bf16 or fp16, "
                f"got {tensor.dtype}"
            )
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or g.ndim != 4:
        raise ValueError("q, k, v, and g must be 4D tensors in [B, T, H, D] layout")
    if beta.ndim != 3:
        raise ValueError("beta must be a 3D tensor in [B, T, HV] layout")

    B, T, H, K = q.shape
    Bk, Tk, Hk, Kk = k.shape
    Bv, Tv, HV, V = v.shape
    if (Bk, Tk, Hk, Kk) != (B, T, H, K):
        raise ValueError(f"k must have shape {tuple(q.shape)}, got {tuple(k.shape)}")
    if (Bv, Tv) != (B, T):
        raise ValueError("v must share B and T dimensions with q/k")
    if g.shape != (B, T, HV, K):
        raise ValueError(f"g must have shape {(B, T, HV, K)}, got {tuple(g.shape)}")
    if beta.shape != (B, T, HV):
        raise ValueError(f"beta must have shape {(B, T, HV)}, got {tuple(beta.shape)}")
    if K not in (64, 128, 256):
        raise ValueError(f"chunk_kda TLE path requires K in {{64, 128, 256}}, got {K}")
    if V <= 0:
        raise ValueError(f"chunk_kda TLE path requires V > 0, got {V}")
    if HV < H or HV % H != 0:
        raise ValueError(f"chunk_kda TLE path requires HV % H == 0, got H={H}, HV={HV}")

    if not use_qk_l2norm_in_kernel:
        raise ValueError("chunk_kda TLE path requires use_qk_l2norm_in_kernel=True")
    if not use_gate_in_kernel:
        raise ValueError("chunk_kda TLE path requires use_gate_in_kernel=True")
    if not use_beta_sigmoid_in_kernel:
        raise ValueError("chunk_kda TLE path requires use_beta_sigmoid_in_kernel=True")
    if allow_neg_eigval:
        raise ValueError("chunk_kda TLE path does not support allow_neg_eigval=True")
    if not safe_gate:
        raise ValueError("chunk_kda TLE path requires safe_gate=True")
    if lower_bound is None:
        raise ValueError("chunk_kda TLE path requires lower_bound")
    if A_log is None:
        raise ValueError("chunk_kda TLE path requires A_log")
    if A_log.device != q.device:
        raise ValueError("A_log must be on the same device as q")
    if A_log.numel() != HV:
        raise ValueError(f"A_log.numel() must be HV={HV}, got {A_log.numel()}")
    if dt_bias is None:
        raise ValueError("chunk_kda TLE path requires dt_bias")
    if dt_bias.device != q.device:
        raise ValueError("dt_bias must be on the same device as q")
    if dt_bias.numel() != HV * K:
        raise ValueError(
            f"dt_bias.numel() must be HV*K={HV * K}, got {dt_bias.numel()}"
        )

    if cu_seqlens is not None:
        if cu_seqlens.ndim != 1:
            raise ValueError("cu_seqlens must be a 1D tensor")
        if cu_seqlens.dtype != torch.long:
            raise ValueError("cu_seqlens must have dtype torch.long")
        if cu_seqlens.device != q.device:
            raise ValueError("cu_seqlens must be on the same device as q")
        if B != 1:
            raise ValueError("cu_seqlens packed varlen inputs must use B=1")

    if initial_state is not None:
        if initial_state.device != q.device:
            raise ValueError("initial_state must be on the same device as q")
        N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
        expected_shape = (N, HV, V, K) if state_v_first else (N, HV, K, V)
        if tuple(initial_state.shape) != expected_shape:
            raise ValueError(
                f"initial_state must have shape {expected_shape}, "
                f"got {tuple(initial_state.shape)}"
            )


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
    chunk_size: int = 32,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Inference-only implementation of chunk Kimi Delta Attention.

    Inputs use seq-first layout: q/k ``[B, T, H, K]``, v/g ``[B, T, HV, *]``,
    and beta ``[B, T, HV]``. q/k L2 norm, gate activation, and beta sigmoid are
    computed inside the kernels. Backend selection defaults to automatic and
    can be forced with ``FLAGGEMS_CHUNK_KDA_BACKEND``.
    """
    logger.debug("GEMS_MTHREADS CHUNK_KDA")
    A_log = kwargs.get("A_log")
    dt_bias = kwargs.get("dt_bias")

    if chunk_size != 32:
        # The TLE kernels are specialised for a 32-token chunk, but a 16-token
        # chunk is the default of the shared entry points (and of the model).
        # Keep those calls working through the portable plain-Triton forward
        # instead of rejecting them outright.
        return musa_chunk_kda_fwd_infer_triton(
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

    _musa_validate_chunk_kda_inputs(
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
    strict_tle_reason = musa_strict_tle_input_error(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
    )
    if backend == "strict_tle" and strict_tle_reason is not None:
        raise RuntimeError(
            f"{_BACKEND_ENV}=strict_tle was requested, but {strict_tle_reason}"
        )
    if backend == "tle" and not HAS_TLE_KDA:
        raise RuntimeError(f"{_BACKEND_ENV}=tle requires Triton TLE >= 3.6.0")

    if backend in {"auto", "strict_tle"} and strict_tle_reason is None:
        return musa_chunk_kda_fwd_infer_strict_tle(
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

    if backend in {"auto", "tle"} and HAS_TLE_KDA:
        return musa_chunk_kda_fwd_infer(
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

    return musa_chunk_kda_fwd_infer_triton(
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


# =============================================================================
# Public entry adapters for the shared (merged) KDA forward names
# =============================================================================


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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """FLA-compatible forward with an already-activated gate and beta.

    Same contract as ``flaggems_vllm.ops.FLA.chunk_kda.chunk_kda_fwd``: ``g``
    is a per-token natural-log gate (the kernel cumsums it and applies
    ``RCP_LN2``) and ``beta`` is already sigmoid-activated, so the intra kernel
    skips both activation passes. ``initial_state``/``ht`` stay V-first
    (``[N, H, V, K]``).

    The TLE paths cannot serve this entry: they activate the gate internally,
    which would square an already-activated gate. The MUSA plain-Triton
    kernels keep the MUSA autotune configs, so this remains faster than
    falling through to the generic backend implementation.
    """
    return musa_chunk_kda_fwd_infer_triton(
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
        state_v_first=True,
        cu_seqlens=cu_seqlens,
        chunk_size=_musa_chunk_for(q.shape[1], cu_seqlens=cu_seqlens),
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
    chunk_size: int | None = None,
    safe_gate: bool = False,
    out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    state_v_first: bool = False,
    return_h: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Cumulative-gate forward with an already-activated gate and beta.

    ``g`` is the chunk-local cumulative gate already scaled by ``RCP_LN2`` and
    ``beta`` is already sigmoid-activated, the contract of vLLM's
    ``_chunk_kda_fwd_with_cumulative_g``.  ``state_v_first=False`` keeps the
    K-first state layout that entry uses.  ``chunk_size`` defaults to the widest
    chunk the token axis allows (32 when it divides evenly, else 16) and must
    match the chunk width ``g`` was cumsummed with.

    The MUSA intra kernel applies the gate activation itself, so it cannot
    express this contract; the intra pass therefore runs the tree kernel-level
    ``_kda_fwd_intra_triton`` with ``cumulative_g=True`` and the analytic
    chunk-size span.  The state/output pass stays on the MUSA h/o kernel, which
    is where the MUSA-specific tiling lives.  No ``*_infer_*`` wrapper is
    involved.

    ``safe_gate`` is accepted for signature parity: with a cumulative ``g`` the
    activation already happened, so it cannot change the result.
    """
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
    if chunk_size is None:
        chunk_size = _musa_chunk_for(q.shape[1], cu_seqlens=cu_seqlens)
    if chunk_size not in (16, 32):
        raise ValueError(
            "chunk_kda_fwd_with_cumulative_g on MUSA requires chunk_size in "
            f"{{16, 32}}, got {chunk_size}"
        )
    if _forced_generic():
        return _generic_cumulative_g_fwd(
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
            out=out,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=checkpoint_offsets,
            state_v_first=state_v_first,
            return_h=return_h,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    if scale is None:
        scale = q.shape[-1] ** -0.5
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)

    w, u, qg, kg, Aqk, Akk, g_cumsum = _kda_fwd_intra_triton(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        lower_bound=None,
        A_log=None,
        dt_bias=None,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        apply_beta_sigmoid=False,
        cumulative_g=True,
        rebase_g=False,
        span_pt=chunk_size * RCP_LN2 * 5.0,
    )

    o, final_state = _musa_kda_fwd_h_o_triton(
        kg=kg,
        w=w,
        u=u,
        gk=g_cumsum,
        qg=qg,
        Aqk=Aqk,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    if out is not None:
        out.copy_(o)
        o = out
    return o, final_state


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
    chunk_size: int | None = None,
    state_v_first: bool = True,
    return_h: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused-gate KDA forward with the shared entry's signature/defaults.

    ``raw_beta`` holds pre-sigmoid logits and ``raw_g`` the pre-activation gate;
    the kernels apply the gate activation (bounded when ``lower_bound`` is not
    None, softplus otherwise), the in-chunk cumsum and the ``RCP_LN2`` rescale
    internally, mirroring vLLM's ``chunk_kda_with_fused_gate_fwd``.

    ``chunk_size`` defaults to the same 32-when-divisible / otherwise 16 choice
    as the other merged entries (``_musa_chunk_for``) and is forwarded to the
    MUSA plain-Triton kernels.  An explicit 32 also enables the strict TLE path
    when the bf16/K=V=128/no-GVA production constraints hold, while the auto
    default stays on plain Triton to match ``chunk_kda_fwd``; 64 is accepted
    because vLLM's ``FLA_CHUNK_SIZE`` uses it.
    """
    explicit_chunk = chunk_size is not None
    chunk_size = _musa_chunk_for(q.shape[1], chunk_size, cu_seqlens)
    if checkpoint_state is not None or checkpoint_offsets is not None:
        raise NotImplementedError(
            "checkpoint_state/checkpoint_offsets are not supported: FlagGems "
            "does not materialise per-segment states"
        )
    if return_h:
        raise NotImplementedError(
            "chunk_kda_with_fused_gate_fwd does not materialise per-chunk states"
        )
    if chunk_size not in (16, 32, 64):
        raise NotImplementedError(
            "chunk_kda_with_fused_gate_fwd on MUSA supports chunk_size 16, 32 "
            f"or 64, got {chunk_size}"
        )
    if A_log is None:
        raise ValueError(
            "chunk_kda_with_fused_gate_fwd requires A_log: the gate is "
            "activated inside the kernel"
        )

    safe_gate = lower_bound is not None
    backend = _chunk_kda_backend()
    o = None
    final_state = None
    if (
        explicit_chunk
        and chunk_size == 32
        and safe_gate
        and state_v_first
        and use_qk_l2norm_in_kernel
        and backend in {"auto", "strict_tle"}
    ):
        strict_tle_reason = musa_strict_tle_input_error(
            q=q,
            k=k,
            v=v,
            g=raw_g,
            beta=raw_beta,
            initial_state=initial_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=False,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            A_log=A_log,
            dt_bias=g_bias,
            chunk_size=chunk_size,
        )
        if strict_tle_reason is None:
            o, final_state = musa_chunk_kda_fwd_infer_strict_tle(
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
                safe_gate=safe_gate,
                lower_bound=lower_bound,
                A_log=A_log,
                dt_bias=g_bias,
            )

    if o is None:
        o, final_state = musa_chunk_kda_fwd_infer_triton(
            q=q,
            k=k,
            v=v,
            g=raw_g,
            beta=raw_beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            lower_bound=lower_bound if safe_gate else None,
            A_log=A_log,
            dt_bias=g_bias,
        )

    if out is not None:
        out.copy_(o)
        o = out
    return o, final_state


# Both gate entries are single elementwise launches with no chunking, layout or
# measurement decision to make, and MUSA has no specialised variant of those
# kernels, so there is nothing for this backend to own: keep the tree
# implementations behind the MUSA names so callers see the same entry points on
# every backend.
fused_kda_gate = _generic_fused_kda_gate
fused_kda_gate_beta = _generic_fused_kda_gate_beta
