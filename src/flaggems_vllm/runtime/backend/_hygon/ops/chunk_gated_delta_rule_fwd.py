# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Portions derived from flash-linear-attention (MIT license).
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

"""Hygon GDR prefill with register-only Block-Schur Pre, fast WU, and adaptive-BV tail."""

import importlib
import logging
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.solve_tril import FLA_TRIL_PRECISION
from flaggems_vllm.ops.FLA.triton_ops_helper import exp


@triton.jit(do_not_specialize=["T"])
def _pre_wu_schur_kernel(
    g_in,
    g_out,
    k,
    q,
    v,
    beta,
    A_inv,
    w,
    u,
    qk_cache,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    USE_QK_CACHE: tl.constexpr,
    FUSE_WU: tl.constexpr,
):
    """Compute g_cumsum, exact 64x64 unit-tril inverse A_inv, optional W/U, and optional gated QK."""
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    i_hg = i_h // (H // Hg)
    bos = i_b * T
    r64 = tl.arange(0, 64)
    r16 = tl.arange(0, 16)
    r4 = tl.arange(0, 4)

    # 1. Gate cumsum & beta
    p_g_in = tl.make_block_ptr(
        g_in + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
    )
    p_g_out = tl.make_block_ptr(
        g_out + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
    )
    p_beta = tl.make_block_ptr(
        beta + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
    )
    b_g = tl.cumsum(tl.load(p_g_in, boundary_check=(0,)).to(tl.float32), axis=0)
    tl.store(p_g_out, b_g.to(p_g_out.dtype.element_ty), boundary_check=(0,))
    b_beta = tl.load(p_beta, boundary_check=(0,))

    # 2. Load k once as [4, 16, 64] x 2 (K=128)
    k_base = k + (bos * Hg + i_hg) * K
    t_3d = i_t * BT + r4[:, None] * 16 + r16[None, :]
    m_3d = t_3d < T
    ptr_k1 = k_base + t_3d[:, :, None] * (Hg * K) + r64[None, None, :]
    ptr_k2 = ptr_k1 + 64
    k1 = tl.load(ptr_k1, mask=m_3d[:, :, None], other=0)
    k2 = tl.load(ptr_k2, mask=m_3d[:, :, None], other=0)

    g_3d = tl.reshape(b_g, [4, 16])
    be_3d = tl.reshape(b_beta, [4, 16])
    kb1 = (k1 * be_3d[:, :, None]).to(k1.dtype)
    kb2 = (k2 * be_3d[:, :, None]).to(k2.dtype)

    # 3. Four 16x16 diagonal blocks via batched [4, 16, 16] exact Schur inversion
    L_diag = tl.dot(kb1, tl.trans(k1, 0, 2, 1)) + tl.dot(kb2, tl.trans(k2, 0, 2, 1))
    L_diag = L_diag * exp(g_3d[:, :, None] - g_3d[:, None, :])
    m_strict16 = (r16[:, None] > r16[None, :])[None, :, :] & (
        m_3d[:, :, None] & m_3d[:, None, :]
    )
    L_diag = tl.where(m_strict16, L_diag, 0.0)

    m_I = (r16[:, None] == r16[None, :]).to(tl.float32)[None, :, :]
    m1 = (((r16[:, None] ^ r16[None, :]) == 1) & (r16[:, None] > r16[None, :]))[
        None, :, :
    ]
    D = m_I - tl.where(m1, L_diag, 0.0)

    m2 = (
        ((r16[:, None] >> 1) == ((r16[None, :] >> 1) + 1))
        & ((r16[:, None] >> 2) == (r16[None, :] >> 2))
    )[None, :, :]
    D = D - tl.dot(
        tl.dot(D, tl.where(m2, L_diag, 0.0), input_precision=DOT_PRECISION),
        D,
        input_precision=DOT_PRECISION,
    )

    m4 = (
        ((r16[:, None] >> 2) == ((r16[None, :] >> 2) + 1))
        & ((r16[:, None] >> 3) == (r16[None, :] >> 3))
    )[None, :, :]
    D = D - tl.dot(
        tl.dot(D, tl.where(m4, L_diag, 0.0), input_precision=DOT_PRECISION),
        D,
        input_precision=DOT_PRECISION,
    )

    m8 = ((r16[:, None] >= 8) & (r16[None, :] < 8))[None, :, :]
    D = D - tl.dot(
        tl.dot(D, tl.where(m8, L_diag, 0.0), input_precision=DOT_PRECISION),
        D,
        input_precision=DOT_PRECISION,
    )
    # Match native forward-substitution NaN semantics on rows 0..1 of each 16x16 diagonal block
    # (finite inputs are algebraically unchanged: row 0 is e_0, row 1 is [-L_{1,0}, 1, 0, ...]).
    D01 = m_I - tl.where(m1, L_diag, 0.0)
    D = tl.where((r16[:, None] < 2)[None, :, :], D01, D)

    # 4. Merge 16->32 in batched [2, 16, 16]
    D_even, D_odd = tl.split(tl.trans(tl.reshape(D, [2, 2, 16, 16]), 0, 2, 3, 1))
    k1_even, _ = tl.split(tl.trans(tl.reshape(k1, [2, 2, 16, 64]), 0, 2, 3, 1))
    k2_even, _ = tl.split(tl.trans(tl.reshape(k2, [2, 2, 16, 64]), 0, 2, 3, 1))
    _, kb1_odd = tl.split(tl.trans(tl.reshape(kb1, [2, 2, 16, 64]), 0, 2, 3, 1))
    _, kb2_odd = tl.split(tl.trans(tl.reshape(kb2, [2, 2, 16, 64]), 0, 2, 3, 1))
    g_even, g_odd = tl.split(tl.trans(tl.reshape(g_3d, [2, 2, 16]), 0, 2, 1))
    m_even, m_odd = tl.split(
        tl.trans(tl.reshape(m_3d.to(tl.int32), [2, 2, 16]), 0, 2, 1)
    )

    L_sub = tl.dot(kb1_odd, tl.trans(k1_even, 0, 2, 1)) + tl.dot(
        kb2_odd, tl.trans(k2_even, 0, 2, 1)
    )
    L_sub = tl.where(
        (m_odd[:, :, None] != 0) & (m_even[:, None, :] != 0),
        L_sub * exp(g_odd[:, :, None] - g_even[:, None, :]),
        0.0,
    )
    Ai_sub = -tl.dot(
        tl.dot(D_odd, L_sub, input_precision=DOT_PRECISION),
        D_even,
        input_precision=DOT_PRECISION,
    )

    z16 = tl.zeros([2, 16, 16], dtype=tl.float32)
    top_row = tl.reshape(tl.trans(tl.join(D_even, z16), 0, 1, 3, 2), [2, 16, 32])
    bot_row = tl.reshape(tl.trans(tl.join(Ai_sub, D_odd), 0, 1, 3, 2), [2, 16, 32])
    B_diag = tl.reshape(tl.trans(tl.join(top_row, bot_row), 0, 3, 1, 2), [2, 32, 32])

    # 5. Merge 32->64 in [32, 32]
    B11, B22 = tl.split(tl.trans(B_diag, 1, 2, 0))
    k1_top, _ = tl.split(tl.trans(tl.reshape(k1, [2, 32, 64]), 1, 2, 0))
    k2_top, _ = tl.split(tl.trans(tl.reshape(k2, [2, 32, 64]), 1, 2, 0))
    _, kb1_bot = tl.split(tl.trans(tl.reshape(kb1, [2, 32, 64]), 1, 2, 0))
    _, kb2_bot = tl.split(tl.trans(tl.reshape(kb2, [2, 32, 64]), 1, 2, 0))
    g_top, g_bot = tl.split(tl.trans(tl.reshape(b_g, [2, 32]), 1, 0))
    m_top, m_bot = tl.split(
        tl.trans(tl.reshape((i_t * BT + r64 < T).to(tl.int32), [2, 32]), 1, 0)
    )

    L_bl = tl.dot(kb1_bot, tl.trans(k1_top)) + tl.dot(kb2_bot, tl.trans(k2_top))
    L_bl = tl.where(
        (m_bot[:, None] != 0) & (m_top[None, :] != 0),
        L_bl * exp(g_bot[:, None] - g_top[None, :]),
        0.0,
    )
    B21 = -tl.dot(
        tl.dot(B22, L_bl, input_precision=DOT_PRECISION),
        B11,
        input_precision=DOT_PRECISION,
    )

    z32 = tl.zeros([32, 32], dtype=tl.float32)
    full_top = tl.reshape(tl.trans(tl.join(B11, z32), 0, 2, 1), [32, 64])
    full_bot = tl.reshape(tl.trans(tl.join(B21, B22), 0, 2, 1), [32, 64])
    b_Ai_f32 = tl.reshape(tl.trans(tl.join(full_top, full_bot), 2, 0, 1), [64, 64])

    b_Ai = b_Ai_f32.to(A_inv.dtype.element_ty, fp_downcast_rounding="rtne")

    p_Ai = tl.make_block_ptr(
        A_inv + (bos * H + i_h) * BT,
        (T, BT),
        (H * BT, 1),
        (i_t * BT, 0),
        (BT, BT),
        (1, 0),
    )
    tl.store(p_Ai, b_Ai, boundary_check=(0, 1))

    # 6. Optional fused W/U computation: reload k from L1/L2 (16KB) to keep VGPR peak low & zero-spill!
    if FUSE_WU:
        p_k_w1 = tl.make_block_ptr(
            k_base, (T, K), (Hg * K, 1), (i_t * BT, 0), (BT, 64), (1, 0)
        )
        p_k_w2 = tl.make_block_ptr(
            k_base, (T, K), (Hg * K, 1), (i_t * BT, 64), (BT, 64), (1, 0)
        )
        b_g_exp = exp(b_g.to(g_out.dtype.element_ty).to(tl.float32))
        b_bg = b_beta.to(tl.float32) * b_g_exp
        b_w1 = tl.dot(
            b_Ai,
            (tl.load(p_k_w1, boundary_check=(0, 1)) * b_bg[:, None]).to(
                k.dtype.element_ty
            ),
            allow_tf32=False,
        )
        b_w2 = tl.dot(
            b_Ai,
            (tl.load(p_k_w2, boundary_check=(0, 1)) * b_bg[:, None]).to(
                k.dtype.element_ty
            ),
            allow_tf32=False,
        )
        p_w1 = tl.make_block_ptr(
            w + (bos * H + i_h) * K, (T, K), (H * K, 1), (i_t * BT, 0), (BT, 64), (1, 0)
        )
        p_w2 = tl.make_block_ptr(
            w + (bos * H + i_h) * K,
            (T, K),
            (H * K, 1),
            (i_t * BT, 64),
            (BT, 64),
            (1, 0),
        )
        tl.store(p_w1, b_w1.to(w.dtype.element_ty), boundary_check=(0, 1))
        tl.store(p_w2, b_w2.to(w.dtype.element_ty), boundary_check=(0, 1))

        p_v1 = tl.make_block_ptr(
            v + (bos * H + i_h) * V, (T, V), (H * V, 1), (i_t * BT, 0), (BT, 64), (1, 0)
        )
        p_v2 = tl.make_block_ptr(
            v + (bos * H + i_h) * V,
            (T, V),
            (H * V, 1),
            (i_t * BT, 64),
            (BT, 64),
            (1, 0),
        )
        b_u1 = tl.dot(
            b_Ai,
            (tl.load(p_v1, boundary_check=(0, 1)) * b_beta[:, None]).to(
                v.dtype.element_ty
            ),
            allow_tf32=False,
        )
        b_u2 = tl.dot(
            b_Ai,
            (tl.load(p_v2, boundary_check=(0, 1)) * b_beta[:, None]).to(
                v.dtype.element_ty
            ),
            allow_tf32=False,
        )
        p_u1 = tl.make_block_ptr(
            u + (bos * H + i_h) * V, (T, V), (H * V, 1), (i_t * BT, 0), (BT, 64), (1, 0)
        )
        p_u2 = tl.make_block_ptr(
            u + (bos * H + i_h) * V,
            (T, V),
            (H * V, 1),
            (i_t * BT, 64),
            (BT, 64),
            (1, 0),
        )
        tl.store(p_u1, b_u1.to(u.dtype.element_ty), boundary_check=(0, 1))
        tl.store(p_u2, b_u2.to(u.dtype.element_ty), boundary_check=(0, 1))

    # 7. Optional compact gated causal QK cache [B, T, H, BT]
    if USE_QK_CACHE:
        q_base = q + (bos * Hg + i_hg) * K
        p_q1 = tl.make_block_ptr(
            q_base, (T, K), (Hg * K, 1), (i_t * BT, 0), (BT, 64), (1, 0)
        )
        p_q2 = tl.make_block_ptr(
            q_base, (T, K), (Hg * K, 1), (i_t * BT, 64), (BT, 64), (1, 0)
        )
        p_kq1 = tl.make_block_ptr(
            k_base, (T, K), (Hg * K, 1), (i_t * BT, 0), (BT, 64), (1, 0)
        )
        p_kq2 = tl.make_block_ptr(
            k_base, (T, K), (Hg * K, 1), (i_t * BT, 64), (BT, 64), (1, 0)
        )
        qk = tl.dot(
            tl.load(p_q1, boundary_check=(0, 1)),
            tl.trans(tl.load(p_kq1, boundary_check=(0, 1))),
        ) + tl.dot(
            tl.load(p_q2, boundary_check=(0, 1)),
            tl.trans(tl.load(p_kq2, boundary_check=(0, 1))),
        )
        qg = b_g.to(g_out.dtype.element_ty).to(tl.float32)
        qk = tl.where(
            r64[:, None] >= r64[None, :], qk * exp(qg[:, None] - qg[None, :]), 0.0
        )
        p_qk = tl.make_block_ptr(
            qk_cache + (bos * H + i_h) * BT,
            (T, BT),
            (H * BT, 1),
            (i_t * BT, 0),
            (BT, BT),
            (1, 0),
        )
        tl.store(p_qk, qk.to(qk_cache.dtype.element_ty), boundary_check=(0, 1))


@triton.jit(do_not_specialize=["T"])
def _recompute_wu_fast_kernel(
    k,
    v,
    beta,
    w,
    u,
    A,
    g,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
):
    """Fast BK=128, BV=128 W/U kernel (eliminates BK=64 scalar load bloat)."""
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    i_hg = i_h // (H // Hg)
    bos = i_b * T
    p_beta = tl.make_block_ptr(
        beta + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
    )
    p_g = tl.make_block_ptr(g + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
    p_A = tl.make_block_ptr(
        A + (bos * H + i_h) * BT, (T, BT), (H * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
    )
    b_beta = tl.load(p_beta, boundary_check=(0,))
    b_A = tl.load(p_A, boundary_check=(0, 1))
    b_g = exp(tl.load(p_g, boundary_check=(0,)).to(tl.float32))

    p_v = tl.make_block_ptr(
        v + (bos * H + i_h) * V, (T, V), (H * V, 1), (i_t * BT, 0), (BT, V), (1, 0)
    )
    p_u = tl.make_block_ptr(
        u + (bos * H + i_h) * V, (T, V), (H * V, 1), (i_t * BT, 0), (BT, V), (1, 0)
    )
    b_u = tl.dot(
        b_A,
        (tl.load(p_v, boundary_check=(0, 1)) * b_beta[:, None]).to(v.dtype.element_ty),
        allow_tf32=False,
    )
    tl.store(p_u, b_u.to(u.dtype.element_ty), boundary_check=(0, 1))

    p_k = tl.make_block_ptr(
        k + (bos * Hg + i_hg) * K, (T, K), (Hg * K, 1), (i_t * BT, 0), (BT, K), (1, 0)
    )
    p_w = tl.make_block_ptr(
        w + (bos * H + i_h) * K, (T, K), (H * K, 1), (i_t * BT, 0), (BT, K), (1, 0)
    )
    b_kb = (tl.load(p_k, boundary_check=(0, 1)) * b_beta[:, None] * b_g[:, None]).to(
        k.dtype.element_ty
    )
    b_w = tl.dot(b_A, b_kb, allow_tf32=False)
    tl.store(p_w, b_w.to(w.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def _tail_split_kernel(
    q,
    k,
    qk_cache,
    w,
    u,
    g,
    h0,
    o,
    ht,
    scale: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    Hg: tl.constexpr,
    BT: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    STORE_FINAL: tl.constexpr,
    USE_QK_CACHE: tl.constexpr,
):
    """Fused K64-split state recurrence + output with deduplicated h casts and adaptive BV."""
    iv = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    hg = h // (H // Hg)
    rt = tl.arange(0, BT)
    rk = tl.arange(0, 64)
    rv = iv * BV + tl.arange(0, BV)
    sh = ((b * H + h) * 128) * V
    if HAS_INITIAL:
        h1 = tl.load(
            h0 + sh + rk[:, None] * V + rv[None, :], mask=rv[None, :] < V, other=0
        ).to(tl.float32)
        h2 = tl.load(
            h0 + sh + (rk[:, None] + 64) * V + rv[None, :],
            mask=rv[None, :] < V,
            other=0,
        ).to(tl.float32)
    else:
        h1 = tl.zeros((64, BV), tl.float32)
        h2 = tl.zeros((64, BV), tl.float32)

    for it in range(tl.cdiv(T, BT)):
        t = it * BT + rt
        mt = t < T
        # Cast FP32 state slices ONCE per chunk and reuse for both w@h and q@h
        h1_lp = h1.to(w.dtype.element_ty)
        h2_lp = h2.to(w.dtype.element_ty)

        wbase = w + ((b * T + t[:, None]) * H + h) * 128
        w1 = tl.load(wbase + rk[None, :], mask=mt[:, None], other=0)
        w2 = tl.load(wbase + rk[None, :] + 64, mask=mt[:, None], other=0)
        prediction = tl.dot(w1, h1_lp) + tl.dot(w2, h2_lp)

        ub = u + ((b * T + t[:, None]) * H + h) * V + rv[None, :]
        uv = tl.load(ub, mask=mt[:, None] & (rv[None, :] < V), other=0)
        residual = uv.to(tl.float32) - prediction

        qbase = q + ((b * T + t[:, None]) * Hg + hg) * 128
        q1 = tl.load(qbase + rk[None, :], mask=mt[:, None], other=0)
        q2 = tl.load(qbase + rk[None, :] + 64, mask=mt[:, None], other=0)
        qh = tl.dot(q1, h1_lp) + tl.dot(q2, h2_lp)

        gv = tl.load(g + (b * T + t) * H + h, mask=mt, other=0).to(tl.float32)
        if USE_QK_CACHE:
            qk = tl.load(
                qk_cache + ((b * T + t[:, None]) * H + h) * BT + rt[None, :],
                mask=mt[:, None],
                other=0,
            )
        else:
            kbase = k + ((b * T + t[:, None]) * Hg + hg) * 128
            k1 = tl.load(kbase + rk[None, :], mask=mt[:, None], other=0)
            k2 = tl.load(kbase + rk[None, :] + 64, mask=mt[:, None], other=0)
            qk = tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2))
            qk = tl.where(
                rt[:, None] >= rt[None, :], qk * exp(gv[:, None] - gv[None, :]), 0.0
            ).to(uv.dtype)

        output = (qh * exp(gv)[:, None] + tl.dot(qk, residual.to(uv.dtype))) * scale
        tl.store(
            o + ((b * T + t[:, None]) * H + h) * V + rv[None, :],
            output.to(o.dtype.element_ty),
            mask=mt[:, None] & (rv[None, :] < V),
        )

        gl = tl.load(g + (b * T + tl.minimum((it + 1) * BT, T) - 1) * H + h).to(
            tl.float32
        )
        delta = (residual * tl.where(mt, exp(gl - gv), 0.0)[:, None]).to(
            k.dtype.element_ty
        )
        ktbase = k + ((b * T + t[None, :]) * Hg + hg) * 128
        kt1 = tl.load(ktbase + rk[:, None], mask=mt[None, :], other=0)
        kt2 = tl.load(ktbase + rk[:, None] + 64, mask=mt[None, :], other=0)
        eg = exp(gl)
        h1 = h1 * eg + tl.dot(kt1, delta)
        h2 = h2 * eg + tl.dot(kt2, delta)

    if STORE_FINAL:
        tl.store(ht + sh + rk[:, None] * V + rv[None, :], h1, mask=rv[None, :] < V)
        tl.store(
            ht + sh + (rk[:, None] + 64) * V + rv[None, :], h2, mask=rv[None, :] < V
        )


logger = logging.getLogger(__name__)
_native = importlib.import_module("flaggems_vllm.ops.FLA.chunk")


@lru_cache(maxsize=None)
def _supported_arch(device_index):
    """Cache the exact architecture gate without changing device state."""
    props = torch.cuda.get_device_properties(device_index)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx936"


def select_path(q, k, v, g, beta, initial_state, cu_seqlens):
    """Metadata-only dispatch. Return the configuration name or native."""
    mode = os.environ.get("FLAGGEMS_HYGON_GDR_IMPL", "auto").lower()
    if mode not in {"auto", "native", "optimized"}:
        raise ValueError("FLAGGEMS_HYGON_GDR_IMPL must be auto, native or optimized")
    if mode == "native" or cu_seqlens is not None or _native.SUPPRESS_LEVEL >= 3:
        return "native"
    if any(x.ndim != 4 for x in (q, k, v)) or any(x.ndim != 3 for x in (g, beta)):
        return "native"
    B, T, Hg, K = q.shape
    H, V = v.shape[2:]
    is_prod_multi_batch = (
        (B == 4 and T == 2048 and Hg == H == 16 and initial_state is None)
        or (B == 2 and T == 16384 and Hg == H == 16)
        or (B == 4 and T == 4096 and Hg == H == 64)
    )
    if (
        (B != 1 and not is_prod_multi_batch)
        or (B == 1 and (H not in (4, 8, 16) or T > 4096))
        or K != 128
        or V != 128
        or T < 64
        or Hg == 0
        or H % Hg != 0
        or k.shape != q.shape
        or v.shape[:2] != (B, T)
        or g.shape != (B, T, H)
        or beta.shape != g.shape
        or q.dtype not in (torch.float16, torch.bfloat16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or g.dtype not in (q.dtype, torch.float32)
        or beta.dtype not in (q.dtype, torch.float32)
        or q.device.type != "cuda"
        or any(x.device != q.device or not x.is_contiguous() for x in (k, v, g, beta))
        or not q.is_contiguous()
        or (
            initial_state is not None
            and (
                not initial_state.is_contiguous()
                or initial_state.device != q.device
                or initial_state.dtype not in (q.dtype, torch.float32)
            )
        )
        or not _supported_arch(q.device.index)
    ):
        return "native"
    return "gated_qk_fused_bv16_w4" if T >= 128 else "split_init_bv16_w4"


def _select_tail_config(bh: int, use_qk_cache: bool):
    """Select hardware-calibrated (BV, num_warps, num_stages) for gfx936 (80 CU)."""
    if bh >= 32:
        return 32, 8, 1
    return 16, 4, (2 if use_qk_cache else 1)


def chunk_gated_delta_rule_fwd(
    q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens=None
):
    """Return (g_cumsum, o, A_inv, final_state, w, h, v_new), like native."""
    logger.debug("GEMS_HYGON CHUNK_GATED_DELTA_RULE_FWD")
    if q.ndim != 4 or v.ndim != 4:
        raise ValueError("q and v must have rank 4")
    if q.shape[1] == 0:
        raise NotImplementedError("empty GDR sequences are unsupported")
    B, T, Hg, K = q.shape
    H, V = v.shape[2:]
    n = B if cu_seqlens is None else cu_seqlens.numel() - 1
    expected = (n, H, K, V)
    if initial_state is not None and initial_state.shape != expected:
        raise ValueError(
            f"initial_state must have shape {expected}, got {tuple(initial_state.shape)}"
        )
    path = select_path(q, k, v, g, beta, initial_state, cu_seqlens)
    if path == "native":
        return _native.chunk_gated_delta_rule_fwd(
            q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens
        )

    BT = 64
    NT = triton.cdiv(T, BT)
    g_cumsum = torch.empty_like(g)
    A = torch.empty(B, T, H, BT, device=k.device, dtype=k.dtype)
    w = torch.empty(B, T, H, K, device=k.device, dtype=k.dtype)
    u = torch.empty(B, T, H, V, device=v.device, dtype=v.dtype)
    use_qk_cache = T >= 128
    qk_cache = (
        torch.empty(B, T, H, BT, device=k.device, dtype=k.dtype) if use_qk_cache else A
    )

    # Fuse WU into Pre for small total chunks (saves 1 eager launch); split for large workloads
    # where SW (VGPR=157) + WU (VGPR=84, 986 GB/s) avoids register pressure.
    fuse_mode = os.environ.get("FLAGGEMS_HYGON_GDR_FUSE_WU", "auto").lower()
    if fuse_mode == "1":
        fuse_wu = True
    elif fuse_mode == "0":
        fuse_wu = False
    else:
        fuse_wu = (NT * B * H <= 128) and (not torch.cuda.is_current_stream_capturing())

    _pre_wu_schur_kernel[(NT, B * H)](
        g,
        g_cumsum,
        k,
        q,
        v,
        beta,
        A,
        w,
        u,
        qk_cache,
        T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        DOT_PRECISION=FLA_TRIL_PRECISION,
        USE_QK_CACHE=use_qk_cache,
        FUSE_WU=fuse_wu,
        num_warps=4,
        num_stages=1,
    )

    if not fuse_wu:
        _recompute_wu_fast_kernel[(NT, B * H)](
            k,
            v,
            beta,
            w,
            u,
            A,
            g_cumsum,
            T,
            H=H,
            Hg=Hg,
            K=K,
            V=V,
            BT=BT,
            num_warps=4,
            num_stages=2,
        )

    o = torch.empty_like(v)
    final_state = (
        torch.empty(B, H, K, V, device=k.device, dtype=torch.float32)
        if output_final_state
        else None
    )
    bv, nw, ns = _select_tail_config(B * H, use_qk_cache)
    _tail_split_kernel[(triton.cdiv(V, bv), B * H)](
        q,
        k,
        qk_cache,
        w,
        u,
        g_cumsum,
        initial_state,
        o,
        final_state,
        scale=scale,
        T=T,
        H=H,
        Hg=Hg,
        BT=BT,
        K=K,
        V=V,
        BV=bv,
        HAS_INITIAL=initial_state is not None,
        STORE_FINAL=output_final_state,
        USE_QK_CACHE=use_qk_cache,
        num_warps=nw,
        num_stages=ns,
    )
    return g_cumsum, o, A, final_state, None, None, None
