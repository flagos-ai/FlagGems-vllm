# SPDX-License-Identifier: Apache-2.0
"""MetaX CommonIR/TLE prefill kernels for chunk KDA.

Adapted from FlagTree CommonIR/MetaX example ``15-chunk_kda_prefill.py``:
- ``_kda_fwd_intra_tle_kernel``: fused raw-gate activation, optional Q/K L2
  normalization, optional beta sigmoid, chunk cumsum, intra-chunk ``Aqk`` /
  ``Akk`` inversion, and ``w`` / ``qg`` / ``kg`` preparation.
- ``_kda_fwd_state_output_tle_kernel``: double-buffered ``cpasync`` six-tile
  recurrence and output kernel carrying the FP32 state across 16-token chunks.

Supported inputs: FP16/BF16, dense (``cu_seqlens is None``), ``chunk_size=16``,
``K == V`` in ``{64, 128}``, ``HV`` a multiple of ``H``, and bounded safe gate
(``-5.0 <= lower_bound <= 0.0``). Unsupported configurations fall back cleanly
to the existing MetaX Triton pipeline.
"""

from __future__ import annotations

import functools
import logging

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None

logger = logging.getLogger(__name__)

_LOG2E = 1.4426950408889634
_L2NORM_EPS = 1e-6


@functools.lru_cache(maxsize=1)
def _metax_tle_kda_prefill_available() -> bool:
    """Return True when MetaX CommonIR/TLE cpasync + layout_tune are available."""
    if tle is None or not hasattr(triton, "layout_tune"):
        return False
    try:
        from triton._common_ir import ENABLED
    except ImportError:
        return False
    if not ENABLED:
        return False
    gpu = getattr(tle, "gpu", None)
    metax = getattr(gpu, "metax", None) if gpu is not None else None
    return (
        gpu is not None
        and metax is not None
        and hasattr(gpu, "alloc")
        and hasattr(gpu, "copy")
        and hasattr(gpu, "async_commit_group")
        and hasattr(gpu, "async_wait_group")
        and hasattr(metax, "barrier_shared")
        and hasattr(metax, "iglp")
    )


def _layout_tune_if_available():
    if hasattr(triton, "layout_tune"):
        return triton.layout_tune()
    return lambda fn: fn


@_layout_tune_if_available()
@triton.jit
def _kda_fwd_intra_tle_kernel(
    q_ptr,
    k_ptr,
    g_ptr,
    beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    Aqk_ptr,
    Akk_ptr,
    ws_ptr,
    g_last_ptr,
    lower_bound,
    g_scale,
    scale,
    l2norm_eps,
    T_orig,
    T_pad,
    H,
    HV,
    K: tl.constexpr,
    BT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    APPLY_SIGMOID_BETA: tl.constexpr,
):
    i_t = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b = i_bh // HV
    i_hv = i_bh % HV
    i_h = i_hv // (HV // H)

    NT = T_pad // BT

    o_i = tl.arange(0, BT)
    o_k = tl.arange(0, K)

    q_base = q_ptr + ((i_b * T_pad + i_t * BT) * H + i_h) * K
    k_base = k_ptr + ((i_b * T_pad + i_t * BT) * H + i_h) * K
    g_base = g_ptr + ((i_b * T_pad + i_t * BT) * HV + i_hv) * K

    q_ptrs = q_base + o_i[:, None] * (H * K) + o_k[None, :]
    k_ptrs = k_base + o_i[:, None] * (H * K) + o_k[None, :]
    g_ptrs = g_base + o_i[:, None] * (HV * K) + o_k[None, :]

    b_q = tl.load(q_ptrs)
    b_k = tl.load(k_ptrs)
    b_g = tl.load(g_ptrs).to(tl.float32)

    beta_base = beta_ptr + (i_b * T_pad + i_t * BT) * HV + i_hv
    b_beta = tl.load(beta_base + o_i * HV).to(tl.float32)
    if APPLY_SIGMOID_BETA:
        b_beta = 1.0 / (1.0 + tl.exp(-b_beta))

    valid_t = (i_t * BT + o_i) < T_orig
    b_beta = tl.where(valid_t, b_beta, 0.0)

    b_A = tl.exp(tl.load(A_log_ptr + i_hv).to(tl.float32))
    if HAS_BIAS:
        b_dt = tl.load(dt_bias_ptr + i_hv * K + o_k).to(tl.float32)
        b_g = b_g + b_dt[None, :]
    b_g = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g)
    b_g = tl.where(valid_t[:, None], b_g, 0.0)

    b_qf = b_q.to(tl.float32)
    b_kf = b_k.to(tl.float32)

    if USE_QK_L2NORM:
        b_q_rstd = 1.0 / tl.sqrt(tl.sum(b_qf * b_qf, 1) + l2norm_eps)
        b_k_rstd = 1.0 / tl.sqrt(tl.sum(b_kf * b_kf, 1) + l2norm_eps)
        b_qgp = b_qf * b_q_rstd[:, None]
        b_kgp = b_kf * b_k_rstd[:, None]
    else:
        b_qgp = b_qf
        b_kgp = b_kf

    in_dt = q_ptr.dtype.element_ty

    lower_tri = tl.where(o_i[:, None] >= o_i[None, :], 1.0, 0.0)
    b_gc = tl.dot(lower_tri.to(in_dt), b_g.to(in_dt), input_precision="tf32")

    b_gq = tl.exp2(b_gc)
    b_gk = tl.exp2(-b_gc)

    b_qg = b_qgp * b_gq
    # Inverse decay can push weighted K outside the FP16 range. Use BF16 for both dots.
    b_qg_bf = b_qg.to(tl.bfloat16)
    b_kg_bf = (b_kgp * b_gk).to(tl.bfloat16)
    b_kk_bf = (b_kgp * b_gq).to(tl.bfloat16)

    b_Aqk_raw = tl.dot(b_qg_bf, tl.trans(b_kg_bf), input_precision="tf32")
    b_Akk_raw = tl.dot(b_kk_bf, tl.trans(b_kg_bf), input_precision="tf32")

    b_Aqk_raw = tl.where(b_Aqk_raw == b_Aqk_raw, b_Aqk_raw, 0.0)
    b_Akk_raw = tl.where(b_Akk_raw == b_Akk_raw, b_Akk_raw, 0.0)

    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_Aqk = tl.where(m_Aqk, b_Aqk_raw * scale, 0.0)
    b_Akk = tl.where(m_Akk, b_Akk_raw * b_beta[:, None], 0.0)

    Aqk_offs = ((i_b * T_pad + i_t * BT) * HV + i_hv) * BT
    Aqk_ptrs = Aqk_ptr + Aqk_offs + o_i[:, None] * (HV * BT) + o_i[None, :]
    tl.store(Aqk_ptrs, b_Aqk.to(Aqk_ptr.dtype.element_ty))

    b_I_dt = tl.where(m_I, 1.0, 0.0).to(in_dt)
    b_L = b_Akk.to(in_dt)
    b_Ai = b_I_dt - b_L
    b_L2 = tl.dot(b_L, b_L).to(in_dt)
    b_Ai = b_Ai + tl.dot(b_Ai, b_L2).to(in_dt)
    b_L4 = tl.dot(b_L2, b_L2).to(in_dt)
    b_Ai = b_Ai + tl.dot(b_Ai, b_L4).to(in_dt)
    b_L8 = tl.dot(b_L4, b_L4).to(in_dt)
    b_Ai = b_Ai + tl.dot(b_Ai, b_L8).to(in_dt)

    b_Ai_f = b_Ai.to(tl.float32)
    b_Ai_f = tl.where(b_Ai_f == b_Ai_f, b_Ai_f, 0.0)
    b_Ai = b_Ai_f.to(in_dt)

    Akk_ptrs = Akk_ptr + Aqk_offs + o_i[:, None] * (HV * BT) + o_i[None, :]
    tl.store(Akk_ptrs, b_Ai.to(Akk_ptr.dtype.element_ty))

    last_local = tl.minimum(BT, T_orig - i_t * BT) - 1
    b_g_last = tl.sum(tl.where(o_i[:, None] == last_local, b_gc, 0.0), axis=0)
    g_last_offs = ((i_b * NT + i_t) * HV + i_hv) * K
    tl.store(g_last_ptr + g_last_offs + o_k, b_g_last)

    b_kb = (b_kgp * b_beta[:, None] * b_gq).to(in_dt)
    b_w_raw = tl.dot(b_Ai, b_kb, input_precision="tf32")
    b_w = tl.where(b_w_raw == b_w_raw, b_w_raw, 0.0).to(ws_ptr.dtype.element_ty)
    b_qg_val = b_qg.to(in_dt)
    b_kg_val = (b_kgp * tl.exp2(b_g_last[None, :] - b_gc)).to(in_dt)

    ws_offs = ((i_b * T_pad + i_t * BT) * HV + i_hv) * (3 * K)
    w_ptrs = ws_ptr + ws_offs + o_i[:, None] * (HV * 3 * K) + o_k[None, :]
    qg_ptrs = ws_ptr + ws_offs + o_i[:, None] * (HV * 3 * K) + K + o_k[None, :]
    kg_ptrs = ws_ptr + ws_offs + o_i[:, None] * (HV * 3 * K) + 2 * K + o_k[None, :]
    tl.store(w_ptrs, b_w)
    tl.store(qg_ptrs, b_qg_val)
    tl.store(kg_ptrs, b_kg_val)

    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


@triton.jit
def _async_copy_chunk(
    ws_ptr,
    Aqk_ptr,
    Akk_ptr,
    v_ptr,
    i_b,
    i_hv,
    i_t,
    T,
    HV,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    ALIGNED_V: tl.constexpr,
    o_i,
    o_k,
    o_v,
    mask_v,
    w_slot,
    qg_slot,
    kg_slot,
    Aqk_slot,
    Akk_slot,
    v_slot,
):
    t_offset = i_t * BT
    ws_offs = ((i_b * T + t_offset) * HV + i_hv) * (3 * K)
    w_ptrs = ws_ptr + ws_offs + o_i[:, None] * (HV * 3 * K) + o_k[None, :]
    qg_ptrs = ws_ptr + ws_offs + o_i[:, None] * (HV * 3 * K) + K + o_k[None, :]
    kg_ptrs = ws_ptr + ws_offs + o_i[:, None] * (HV * 3 * K) + 2 * K + o_k[None, :]
    tle.gpu.copy(w_ptrs, w_slot, (BT, K), is_async=True)
    tle.gpu.copy(qg_ptrs, qg_slot, (BT, K), is_async=True)
    tle.gpu.copy(kg_ptrs, kg_slot, (BT, K), is_async=True)

    Aqk_offs = ((i_b * T + t_offset) * HV + i_hv) * BT
    Aqk_ptrs = Aqk_ptr + Aqk_offs + o_i[:, None] * (HV * BT) + o_i[None, :]
    Akk_ptrs = Akk_ptr + Aqk_offs + o_i[:, None] * (HV * BT) + o_i[None, :]
    tle.gpu.copy(Aqk_ptrs, Aqk_slot, (BT, BT), is_async=True)
    tle.gpu.copy(Akk_ptrs, Akk_slot, (BT, BT), is_async=True)

    v_offs = ((i_b * T + t_offset) * HV + i_hv) * V
    v_ptrs = v_ptr + v_offs + o_i[:, None] * (HV * V) + o_v[None, :]
    if ALIGNED_V:
        tle.gpu.copy(v_ptrs, v_slot, (BT, o_v.shape[0]), is_async=True)
    else:
        tle.gpu.copy(
            v_ptrs, v_slot, (BT, o_v.shape[0]), mask=mask_v[None, :], is_async=True
        )
    tle.gpu.async_commit_group()


@_layout_tune_if_available()
@triton.jit
def _kda_fwd_state_output_tle_kernel(
    ws_ptr,
    Aqk_ptr,
    Akk_ptr,
    g_last_ptr,
    v_ptr,
    beta_ptr,
    h0_ptr,
    ht_ptr,
    o_ptr,
    scale,
    T_pad,
    HV,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    ALIGNED_V: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    APPLY_SIGMOID_BETA: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b = i_bh // HV
    i_hv = i_bh % HV

    NT = T_pad // BT

    o_i = tl.arange(0, BT)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V

    w_smem = tle.gpu.alloc((2, BT, K), ws_ptr.dtype.element_ty)
    qg_smem = tle.gpu.alloc((2, BT, K), ws_ptr.dtype.element_ty)
    kg_smem = tle.gpu.alloc((2, BT, K), ws_ptr.dtype.element_ty)
    Aqk_smem = tle.gpu.alloc((2, BT, BT), Aqk_ptr.dtype.element_ty)
    Akk_smem = tle.gpu.alloc((2, BT, BT), Akk_ptr.dtype.element_ty)
    v_smem = tle.gpu.alloc((2, BT, BV), v_ptr.dtype.element_ty)

    if USE_INITIAL_STATE:
        h0_base = h0_ptr + i_bh * K * V
        if STATE_V_FIRST:
            h_ptrs = h0_base + o_v[None, :] * K + o_k[:, None]
        else:
            h_ptrs = h0_base + o_k[:, None] * V + o_v[None, :]
        if ALIGNED_V:
            h = tl.load(h_ptrs).to(tl.float32)
        else:
            h = tl.load(h_ptrs, mask=mask_v[None, :], other=0.0).to(tl.float32)
    else:
        h = tl.zeros((K, BV), tl.float32)

    _async_copy_chunk(
        ws_ptr,
        Aqk_ptr,
        Akk_ptr,
        v_ptr,
        i_b,
        i_hv,
        0,
        T_pad,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        ALIGNED_V=ALIGNED_V,
        o_i=o_i,
        o_k=o_k,
        o_v=o_v,
        mask_v=mask_v,
        w_slot=w_smem.slot(0),
        qg_slot=qg_smem.slot(0),
        kg_slot=kg_smem.slot(0),
        Aqk_slot=Aqk_smem.slot(0),
        Akk_slot=Akk_smem.slot(0),
        v_slot=v_smem.slot(0),
    )
    for i_t in range(NT):
        cur = i_t % 2
        nxt = (i_t + 1) % 2
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier_shared()

        if i_t + 1 < NT:
            _async_copy_chunk(
                ws_ptr,
                Aqk_ptr,
                Akk_ptr,
                v_ptr,
                i_b,
                i_hv,
                i_t + 1,
                T_pad,
                HV=HV,
                K=K,
                V=V,
                BT=BT,
                ALIGNED_V=ALIGNED_V,
                o_i=o_i,
                o_k=o_k,
                o_v=o_v,
                mask_v=mask_v,
                w_slot=w_smem.slot(nxt),
                qg_slot=qg_smem.slot(nxt),
                kg_slot=kg_smem.slot(nxt),
                Aqk_slot=Aqk_smem.slot(nxt),
                Akk_slot=Akk_smem.slot(nxt),
                v_slot=v_smem.slot(nxt),
            )

        b_w = w_smem.slot(cur).load()
        b_qg = qg_smem.slot(cur).load()
        b_kg = kg_smem.slot(cur).load()
        b_Aqk = Aqk_smem.slot(cur).load()
        b_Akk = Akk_smem.slot(cur).load()
        b_gk = tl.load(g_last_ptr + (i_b * NT + i_t) * HV * K + i_hv * K + o_k)
        b_v = v_smem.slot(cur).load()
        b_beta = tl.load(beta_ptr + (i_b * T_pad + i_t * BT) * HV + i_hv + o_i * HV).to(
            tl.float32
        )
        if APPLY_SIGMOID_BETA:
            b_beta = tl.sigmoid(b_beta)
        b_vb = (b_v.to(tl.float32) * b_beta[:, None]).to(v_ptr.dtype.element_ty)

        in_dt = ws_ptr.dtype.element_ty
        h_hi = h.to(in_dt)

        b_kh = tl.dot(b_w, h_hi).to(tl.float32)
        b_u = tl.dot(b_Akk, b_vb).to(tl.float32)
        b_v_new_f = b_u - b_kh
        b_v_new = b_v_new_f.to(in_dt)

        b_qh = tl.dot(b_qg, h_hi).to(tl.float32)
        b_o = scale * b_qh + tl.dot(b_Aqk, b_v_new).to(tl.float32)

        o_offs = ((i_b * T_pad + i_t * BT) * HV + i_hv) * V
        o_ptrs = o_ptr + o_offs + o_i[:, None] * (HV * V) + o_v[None, :]
        if ALIGNED_V:
            tl.store(o_ptrs, b_o.to(o_ptr.dtype.element_ty))
        else:
            tl.store(o_ptrs, b_o.to(o_ptr.dtype.element_ty), mask=mask_v[None, :])

        b_h_decay = h * tl.exp2(b_gk)[:, None]
        b_h_upd = tl.dot(tl.trans(b_kg), b_v_new).to(tl.float32)
        h = b_h_decay + b_h_upd

        tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)

    if STORE_FINAL_STATE:
        ht_base = ht_ptr + i_bh * K * V
        if STATE_V_FIRST:
            ht_ptrs = ht_base + o_v[None, :] * K + o_k[:, None]
        else:
            ht_ptrs = ht_base + o_k[:, None] * V + o_v[None, :]
        if ALIGNED_V:
            tl.store(ht_ptrs, h.to(ht_ptr.dtype.element_ty))
        else:
            tl.store(ht_ptrs, h.to(ht_ptr.dtype.element_ty), mask=mask_v[None, :])


def _pad_time(x: torch.Tensor, target_t: int) -> torch.Tensor:
    if x.shape[1] == target_t:
        return x
    out = torch.zeros(
        x.shape[0], target_t, *x.shape[2:], device=x.device, dtype=x.dtype
    )
    out[:, : x.shape[1]].copy_(x)
    return out


def can_use_metax_tle_kda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    lower_bound: float | None,
    cu_seqlens: torch.Tensor | None,
    chunk_size: int,
    *,
    use_gate_in_kernel: bool = True,
    safe_gate: bool = True,
    allow_neg_eigval: bool = False,
    max_t_k64: int | None = 1024,
) -> bool:
    """Return True when the MetaX CommonIR/TLE prefill path is safe and faster."""
    if not _metax_tle_kda_prefill_available():
        return False
    if cu_seqlens is not None or chunk_size != 16:
        return False
    if not use_gate_in_kernel or not safe_gate or allow_neg_eigval:
        return False
    if A_log is None or lower_bound is None:
        return False
    lb = float(lower_bound)
    if lb < -5.0 or lb > 0.0:
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or raw_g.ndim != 4 or beta.ndim != 3:
        return False
    if q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if k.dtype != q.dtype or v.dtype != q.dtype or raw_g.dtype != q.dtype:
        return False
    if beta.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    B, T, H, K = q.shape
    HV = v.shape[2]
    V = v.shape[-1]
    if B <= 0 or T < 16 or H <= 0 or HV <= 0 or HV % H != 0:
        return False
    if (
        k.shape != (B, T, H, K)
        or raw_g.shape != (B, T, HV, K)
        or beta.shape != (B, T, HV)
    ):
        return False
    if A_log.numel() != HV:
        return False
    if dt_bias is not None and dt_bias.numel() != HV * K:
        return False
    if K != V or K not in (64, 128):
        return False
    if K == 64 and max_t_k64 is not None and T > max_t_k64:
        return False
    return True


def chunk_kda_prefill_tle_metax(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    lower_bound: float = -5.0,
    state_v_first: bool = True,
    use_qk_l2norm_in_kernel: bool = True,
    apply_sigmoid_beta: bool = True,
    chunk_size: int = 16,
    bv: int = 64,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the MetaX CommonIR/TLE two-kernel KDA prefill."""
    logger.debug("GEMS_METAX CHUNK_KDA_PREFILL_TLE")
    B, T_orig, H, K = q.shape
    HV = v.shape[2]
    V = v.shape[-1]
    BT = chunk_size
    if scale is None:
        scale = K**-0.5

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    g_c = raw_g.contiguous()
    beta_c = beta.contiguous()
    a_c = A_log.contiguous().view(-1)
    has_bias = dt_bias is not None
    bias_c = dt_bias.contiguous().view(-1) if has_bias else a_c

    NT = triton.cdiv(T_orig, BT)
    T_pad = NT * BT
    q_p = _pad_time(q_c, T_pad)
    k_p = _pad_time(k_c, T_pad)
    g_p = _pad_time(g_c, T_pad)
    v_p = _pad_time(v_c, T_pad)
    beta_p = _pad_time(beta_c, T_pad)

    Aqk = torch.empty((B, T_pad, HV, BT), device=q.device, dtype=q.dtype)
    Akk = torch.empty((B, T_pad, HV, BT), device=q.device, dtype=q.dtype)
    ws = torch.empty((B, T_pad, HV, 3 * K), device=q.device, dtype=q.dtype)
    g_last = torch.empty((B * NT, HV, K), device=q.device, dtype=torch.float32)

    _kda_fwd_intra_tle_kernel[(NT, B * HV)](
        q_p,
        k_p,
        g_p,
        beta_p,
        a_c,
        bias_c,
        Aqk,
        Akk,
        ws,
        g_last,
        float(lower_bound),
        float(_LOG2E),
        float(scale),
        float(_L2NORM_EPS),
        T_orig,
        T_pad,
        H,
        HV,
        K=K,
        BT=BT,
        HAS_BIAS=has_bias,
        USE_QK_L2NORM=use_qk_l2norm_in_kernel,
        APPLY_SIGMOID_BETA=apply_sigmoid_beta,
        num_warps=num_warps,
        num_stages=2,
        pipeline="cpasync",
    )

    o_pad = torch.empty((B, T_pad, HV, V), device=q.device, dtype=v.dtype)
    NV = triton.cdiv(V, bv)
    if output_final_state:
        state_shape = (B, HV, V, K) if state_v_first else (B, HV, K, V)
        h_final = torch.empty(state_shape, device=q.device, dtype=torch.float32)
        ht_arg = h_final
    else:
        h_final = None
        ht_arg = o_pad
    h0_arg = initial_state.contiguous() if initial_state is not None else o_pad

    _kda_fwd_state_output_tle_kernel[(NV, B * HV)](
        ws,
        Aqk,
        Akk,
        g_last,
        v_p,
        beta_p,
        h0_arg,
        ht_arg,
        o_pad,
        float(scale),
        T_pad,
        HV,
        K=K,
        V=V,
        BT=BT,
        BV=bv,
        ALIGNED_V=(V % bv == 0),
        USE_INITIAL_STATE=(initial_state is not None),
        STORE_FINAL_STATE=output_final_state,
        STATE_V_FIRST=state_v_first,
        APPLY_SIGMOID_BETA=apply_sigmoid_beta,
        num_warps=num_warps,
        num_stages=2,
        pipeline="cpasync",
    )

    o = o_pad[:, :T_orig]
    if T_orig != T_pad and B > 1:
        o = o.contiguous()
    return o, h_final
