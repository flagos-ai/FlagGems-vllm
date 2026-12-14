"""MetaX-private intra pass for chunk-kda, copied from the tree operator
of PR 1773 so the shared module stays unchanged for other backends.
It carries the clamped fp16 Neumann solve (_clamp_f16/_solve_neu16),
which is what keeps C550's T>=4096 fp16 forward finite.
"""

from __future__ import annotations

import os

import torch
import triton
from triton import language as tl

from flaggems_vllm.ops.FLA.chunk_kda import (
    _KDA_BT64,
    RCP_LN2,
    _kda_fwd_intra32_triton,
    _kda_fwd_intra64_triton,
    _softplus,
    exp2,
    prepare_chunk_indices,
)

# One measured cell instead of the shared autotune product.  The shared space
# lets ``triton.autotune`` re-time nine safe pipelining cells per shape and
# keep whichever wins on load, and its cache key does not separate fp16 from
# bf16, so the second dtype reuses the first one's winner; on C550 the
# 8192/8/64 fused benchmark loses ~5% to that and lands on this cell anyway
# (measured 2026-12-13: 0.816/0.800 ms pinned vs 0.863/0.840 ms autotuned,
# fp16/bf16).  BK=64/BV=32/4 warps/2 stages is inside the MACA-safe set in
# ``flaggems_vllm.ops.FLA.chunk_kda._intra_cell_is_safe`` (BV>=32,
# num_stages>=2), so pinning it cannot reach one of the cells that
# miscompile.
_INTRA_BK = int(os.environ.get("FG_KDA_INTRA_BK", "64"))
_INTRA_BV = int(os.environ.get("FG_KDA_INTRA_BV", "32"))
_INTRA_WARPS = int(os.environ.get("FG_KDA_INTRA_WARPS", "4"))
_INTRA_STAGES = int(os.environ.get("FG_KDA_INTRA_STAGES", "2"))
_INTRA_TUNED_CONFIGS = [
    triton.Config(
        {"BK": _INTRA_BK, "BV": _INTRA_BV},
        num_warps=_INTRA_WARPS,
        num_stages=_INTRA_STAGES,
    )
]

# "main" keeps the factorised form, whose per-tile guard falls back to the
# difference form only where the gate span proves it necessary; "diff" forces
# the difference form everywhere for investigations that suspect the fast one.
_INTRA_FORM = os.environ.get("FG_KDA_INTRA_FORM", "main").strip().lower()


@triton.jit
def _clamp_f16(x):
    """Cast an fp32 accumulator into fp16 without letting it saturate to inf."""
    return tl.minimum(tl.maximum(x, -65504.0), 65504.0).to(tl.float16)


@triton.jit
def _solve_neu16(b_L, b_I):
    """(I - L)^-1 for a strictly lower-triangular fp16 tile.

    Three squarings of ``L`` in the Neumann series make the accumulator the
    largest intermediate of the whole forward: with ``beta = sigmoid(wide
    logit) = 1`` the inverse of ``k @ k.T`` sits at the fp16 ceiling and one
    rounding step past it is inf, which turned the C550 output into NaN for
    ``T >= 4096``.  Accumulate in fp32 and clamp only on the way back out to
    fp16, where the caller feeds the tile to the ``w``/``u`` dot.
    """
    b_Ai = b_I.to(tl.float32) - b_L.to(tl.float32)
    b_L2 = tl.dot(b_L, b_L)
    b_Ai = b_Ai + tl.dot(_clamp_f16(b_Ai), _clamp_f16(b_L2))
    b_L4 = tl.dot(_clamp_f16(b_L2), _clamp_f16(b_L2))
    b_Ai = b_Ai + tl.dot(_clamp_f16(b_Ai), _clamp_f16(b_L4))
    b_L8 = tl.dot(_clamp_f16(b_L4), _clamp_f16(b_L4))
    b_Ai = b_Ai + tl.dot(_clamp_f16(b_Ai), _clamp_f16(b_L8))
    return _clamp_f16(b_Ai)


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
@triton.autotune(
    configs=_INTRA_TUNED_CONFIGS,
    key=["H", "HV", "K", "V", "BT", "BOUNDED_INTRA"],
)
@triton.jit(do_not_specialize=["T"])
def _kda_fwd_intra_triton_kernel(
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
    CUMULATIVE_G: tl.constexpr,
    BOUNDED_INTRA: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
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
    o_c = i_t * BT + o_i
    m_c = o_c < T

    # Phase 0: L2 norm on q/k (optional) + beta sigmoid (optional)
    if USE_QK_L2NORM:
        b_q_ss = tl.zeros([BT], dtype=tl.float32)
        b_k_ss = tl.zeros([BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            p_q = tl.make_block_ptr(
                q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_k = tl.make_block_ptr(
                k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            b_q = tl.load(p_q, boundary_check=(0, 1)).to(tl.float32)
            b_k = tl.load(p_k, boundary_check=(0, 1)).to(tl.float32)
            b_q_ss += tl.sum(b_q * b_q, 1)
            b_k_ss += tl.sum(b_k * b_k, 1)

        b_q_rstd = 1.0 / tl.sqrt(b_q_ss + l2norm_eps)
        b_k_rstd = 1.0 / tl.sqrt(b_k_ss + l2norm_eps)

    p_beta = tl.make_block_ptr(beta, (T,), (HV,), (i_t * BT,), (BT,), (0,))
    b_beta = tl.load(p_beta, boundary_check=(0,)).to(tl.float32)
    if APPLY_BETA_SIGMOID:
        b_beta = tl.sigmoid(b_beta)

    # Phase 1: cumsum(g) + intra-chunk Aqk/Akk
    b_Aqk = tl.zeros([BT, BT], dtype=tl.float32)
    b_Akk = tl.zeros([BT, BT], dtype=tl.float32)

    if USE_GATE_IN_KERNEL:
        b_A = exp2(tl.load(A_log + i_hv).to(tl.float32) * g_scale)

    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(
            q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_g = tl.make_block_ptr(
            g, (T, K), (HV * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )

        b_q = tl.load(p_q, boundary_check=(0, 1)).to(tl.float32)
        b_k = tl.load(p_k, boundary_check=(0, 1)).to(tl.float32)
        if USE_QK_L2NORM:
            b_q = b_q * b_q_rstd[:, None]
            b_k = b_k * b_k_rstd[:, None]
        b_g = tl.load(p_g, boundary_check=(0, 1)).to(tl.float32)
        # CUMULATIVE_G=True: g already holds the chunk-local cumsum scaled by
        # RCP_LN2, so it goes straight into exp2 with no activation or cumsum.
        if not CUMULATIVE_G:
            if USE_GATE_IN_KERNEL:
                if HAS_DT_BIAS:
                    p_dt = tl.make_block_ptr(
                        dt_bias + i_hv * K, (K,), (1,), (i_k * BK,), (BK,), (0,)
                    )
                    b_bias = tl.load(p_dt, boundary_check=(0,)).to(tl.float32)
                    b_g = b_g + b_bias[None, :]
                if USE_LOWER_BOUND:
                    b_g = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g)
                else:
                    b_g = -b_A * _softplus(b_g) * g_scale
            else:
                b_g = b_g * g_scale
            b_g = tl.cumsum(b_g, axis=0)

        p_g_out = tl.make_block_ptr(
            g_out, (T, K), (HV * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        tl.store(p_g_out, b_g.to(g_out.dtype.element_ty), boundary_check=(0, 1))

        # A[t, s] = exp2(g[t] - g[s]); see _intra_span_is_bounded for why the
        # two forms exist and which one is provably safe for this launch.
        # BOUNDED_INTRA is a constexpr, so exactly one of these is compiled.
        if BOUNDED_INTRA:
            # The factorised form is only finite while both exp2 factors stay
            # in range, so each tile proves it for itself: the span of the
            # cumulative log2 gate is data, and one deep-gate chunk in an
            # otherwise tame tensor would otherwise turn the whole row into
            # NaN.  Reducing the tile costs two cheap reductions; a host round
            # trip to answer the same question once per launch costs far more
            # than that on your mid-size rows.
            b_hi = tl.max(tl.where(m_c[:, None], b_g, -1.0e30))
            b_lo = tl.min(tl.where(m_c[:, None], b_g, 1.0e30))
            if (b_hi < 120.0) & (b_lo > -120.0):
                b_gq = tl.where(m_c[:, None], exp2(b_g), tl.zeros([BT, BK], tl.float32))
                b_gk = tl.where(
                    m_c[:, None], exp2(-b_g), tl.zeros([BT, BK], tl.float32)
                )

                b_kgt = tl.trans(b_k * b_gk)
                b_Aqk += tl.dot(b_q * b_gq, b_kgt)
                b_Akk += tl.dot(b_k * b_gq, b_kgt)
            else:
                # Clamping at 0 keeps the discarded (s > t) half finite; the
                # causal mask below drops it, so it needs no mask of its own.
                b_dg = b_g[:, None, :] - b_g[None, :, :]  # [BT, BT, BK]
                b_w = exp2(tl.minimum(b_dg, 0.0))
                b_Aqk += tl.sum(b_q[:, None, :] * b_k[None, :, :] * b_w, axis=2)
                b_Akk += tl.sum(b_k[:, None, :] * b_k[None, :, :] * b_w, axis=2)

    # Causal mask
    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_Aqk = tl.where(m_Aqk, b_Aqk * scale, 0.0)
    b_Akk = tl.where(m_Akk, b_Akk * b_beta[:, None], 0.0)

    p_Aqk = tl.make_block_ptr(
        Aqk, (T, BT), (HV * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
    )
    tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), boundary_check=(0, 1))

    # Phase 2: Solve (I + L)^{-1} via parallel prefix
    b_L = b_Akk.to(tl.float16)
    b_Ai = _solve_neu16(b_L, m_I)

    p_Akk_out = tl.make_block_ptr(
        Akk, (T, BT), (HV * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
    )
    tl.store(p_Akk_out, b_Ai.to(Akk.dtype.element_ty), boundary_check=(0, 1))

    # Phase 3: w, u, qg, kg
    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(
            v, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        p_u = tl.make_block_ptr(
            u, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        b_v = tl.load(p_v, boundary_check=(0, 1))
        b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_Ai.to(b_vb.dtype), b_vb)
        tl.store(p_u, b_u.to(u.dtype.element_ty), boundary_check=(0, 1))

    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(
            k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_gk = tl.make_block_ptr(
            g_out, (T, K), (HV * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        b_k = tl.load(p_k, boundary_check=(0, 1)).to(tl.float32)
        if USE_QK_L2NORM:
            b_k = b_k * b_k_rstd[:, None]
        b_gk = tl.load(p_gk, boundary_check=(0, 1)).to(tl.float32)
        b_kb = b_k * b_beta[:, None] * exp2(b_gk)

        if STORE_QG:
            p_q = tl.make_block_ptr(
                q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_qg_out = tl.make_block_ptr(
                qg, (T, K), (HV * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            b_q = tl.load(p_q, boundary_check=(0, 1)).to(tl.float32)
            if USE_QK_L2NORM:
                b_q = b_q * b_q_rstd[:, None]
            b_qg_val = b_q * exp2(b_gk)
            tl.store(p_qg_out, b_qg_val.to(qg.dtype.element_ty), boundary_check=(0, 1))

        if STORE_KG:
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            last_idx = tl.minimum(i_t * BT + BT, T) - 1
            b_gn = tl.load(g_out + last_idx * HV * K + o_k, mask=m_k, other=0.0).to(
                tl.float32
            )
            b_kg_val = b_k * tl.where(m_c[:, None], exp2(b_gn[None, :] - b_gk), 0)
            p_kg_out = tl.make_block_ptr(
                kg, (T, K), (HV * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            tl.store(p_kg_out, b_kg_val.to(kg.dtype.element_ty), boundary_check=(0, 1))

        p_w = tl.make_block_ptr(
            w, (T, K), (HV * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        b_w = tl.dot(b_Ai.to(b_kb.to(b_k.dtype).dtype), b_kb.to(b_k.dtype))
        tl.store(p_w, b_w.to(w.dtype.element_ty), boundary_check=(0, 1))


def _kda_fwd_intra_triton_metax(
    q,
    k,
    v,
    g,
    beta,
    scale,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_size=16,
    lower_bound=None,
    A_log=None,
    dt_bias=None,
    use_qk_l2norm=True,
    apply_beta_sigmoid=True,
    cumulative_g=False,
    rebase_g=False,
    span_pt=None,
):
    """Fused intra-chunk computation. Returns (w, u, qg, kg, Aqk, Akk, g_cumsum).

    ``cumulative_g=True`` means ``g`` is the chunk-local cumsum, already scaled
    by ``RCP_LN2``: the kernel skips the gate activation and the cumsum, which
    matches FLA's ``with_cumulative_g`` entry. ``rebase_g=True`` means that
    cumsum was taken in 16-token steps, so a 32-token kernel rebases per block.
    """
    B, T_len, H, K = q.shape
    HV = g.shape[2]
    V = v.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T_len, BT) if cu_seqlens is None else len(chunk_indices)
    grid = (NT, B * HV)

    if BT == 32:
        return _kda_fwd_intra32_triton(
            q,
            k,
            v,
            g,
            beta,
            scale,
            cu_seqlens,
            chunk_indices,
            lower_bound,
            A_log,
            dt_bias,
            use_qk_l2norm,
            apply_beta_sigmoid,
            cumulative_g,
            rebase_g,
        )

    g_out = torch.empty(B, T_len, HV, K, device=q.device, dtype=torch.float32)
    w = torch.empty(B, T_len, HV, K, device=q.device, dtype=q.dtype)
    u = torch.empty(B, T_len, HV, V, device=q.device, dtype=q.dtype)
    qg = torch.empty(B, T_len, HV, K, device=q.device, dtype=q.dtype)
    kg = torch.empty(B, T_len, HV, K, device=q.device, dtype=q.dtype)
    if BT == 64 and _KDA_BT64 and use_qk_l2norm:
        return _kda_fwd_intra64_triton(
            q,
            k,
            v,
            g,
            beta,
            scale,
            cu_seqlens,
            chunk_indices,
            lower_bound,
            A_log,
            dt_bias,
            apply_beta_sigmoid,
            cumulative_g,
        )

    Aqk = torch.empty(B, T_len, HV, BT, device=q.device, dtype=q.dtype)
    Akk = torch.empty(B, T_len, HV, BT, device=q.device, dtype=q.dtype)

    _kda_fwd_intra_triton_kernel[grid](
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
        CUMULATIVE_G=cumulative_g,
        BOUNDED_INTRA=_INTRA_FORM != "diff",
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
