"""MetaX-private segmented h/o chain for chunk-kda: the exact two-pass
segmentation (per-segment gate products and start states) that fills
the C550's 38 SMs on long rows, copied from the tree operator of PR
1773.  The shared module keeps its older scaffolding untouched and
other backends never import this file.
"""

from __future__ import annotations

import os

import torch
import triton
from triton import language as tl

from flaggems_vllm.ops.FLA.chunk_kda import (
    _HO_PINNED_FALLBACK,
    _HO_TUNED_CONFIGS,
    _is_maca_device,
    _is_nvidia_device,
    _is_sm90_nvidia,
    prepare_chunk_indices,
    prepare_chunk_offsets,
)


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
# ``UNROLL`` belongs in the key: it decides how many state slices the kernel
# keeps live, so a config tuned for a short chain (unroll 2) can need more
# shared memory than the device has once the same shape grows and the chain is
# unrolled 8 deep.  Without it the tuner reuses the short-chain winner and the
# launch fails with ``out of resource: shared memory`` (measured on H100:
# ``Required: 251392, Hardware limit: 232448`` for ``1/8192/8/64/64`` when the
# process had already run ``1/2048/8/64/64``).
@triton.autotune(
    configs=_HO_TUNED_CONFIGS,
    key=["HV", "K", "V", "BT", "UNROLL"],
)
@triton.jit(do_not_specialize=["T"])
def _kda_fwd_h_o_triton_kernel(
    kg,
    w,
    u,
    gk,
    qg,
    Aqk,
    o,
    h0,
    ht,
    hseg,
    seg_state,
    seg_gsum,
    seg_mtx,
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
    UNROLL: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    NSEG: tl.constexpr,
    PASS1: tl.constexpr,
    SEG_CHUNKS: tl.constexpr,
    SEG_H0: tl.constexpr = False,
    DUAL: tl.constexpr = False,
):
    # ``NSEG > 1`` runs the two-pass segmented scan: the program id on axis 1 is
    # the segment, so the grid is ``(V / BV, NSEG, N * HV)`` and each program only
    # walks its own ``SEG_CHUNKS`` chunks.  Pass 1 (``PASS1``) starts every segment
    # from zero and stores the state it ends in plus the segment's gate sum; pass
    # 2 recomputes the outputs from the start state the scan kernel derived from
    # those.  ``NSEG == 1`` (axis 1 of size one) is the plain serial scan.
    i_v, i_seg, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)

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

    if NSEG > 1:
        t_lo = i_seg * SEG_CHUNKS
        t_hi = t_lo + SEG_CHUNKS
    else:
        t_lo = 0
        t_hi = NT

    kg += (bos * HV + i_h).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    u += (bos * HV + i_h).to(tl.int64) * V
    gk += (bos * HV + i_h).to(tl.int64) * K
    qg += (bos * HV + i_h).to(tl.int64) * K
    Aqk += (bos * HV + i_h).to(tl.int64) * BT
    o += (bos * HV + i_h).to(tl.int64) * V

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

    if DUAL:
        # The map walk rides along in pass 1: same body with ``u = 0`` and
        # ``h0 = I``, which leaves exactly the transition the segment applies to
        # the state it inherits.  Sharing the ``w``/``kg`` loads of pass 1 is the
        # whole point -- a separate compose launch reads them again.
        o_v = i_v * BV + tl.arange(0, BV)
        o_k1 = tl.arange(0, 64)
        if STATE_V_FIRST:
            b_m1 = tl.where(o_v[:, None] == o_k1[None, :], 1.0, 0.0)
        else:
            b_m1 = tl.where(o_k1[:, None] == o_v[None, :], 1.0, 0.0)
        if K > 64:
            o_k2 = 64 + o_k1
            if STATE_V_FIRST:
                b_m2 = tl.where(o_v[:, None] == o_k2[None, :], 1.0, 0.0)
            else:
                b_m2 = tl.where(o_k2[:, None] == o_v[None, :], 1.0, 0.0)
        if K > 128:
            o_k3 = 128 + o_k1
            if STATE_V_FIRST:
                b_m3 = tl.where(o_v[:, None] == o_k3[None, :], 1.0, 0.0)
            else:
                b_m3 = tl.where(o_k3[:, None] == o_v[None, :], 1.0, 0.0)
        if K > 192:
            o_k4 = 192 + o_k1
            if STATE_V_FIRST:
                b_m4 = tl.where(o_v[:, None] == o_k4[None, :], 1.0, 0.0)
            else:
                b_m4 = tl.where(o_k4[:, None] == o_v[None, :], 1.0, 0.0)

    if PASS1:
        # the segment's end state (stored below) and the decay product it applies to
        # a state it inherited. Both are what the walk itself computes, so
        # _kda_ho_seg_scan_kernel replays the same arithmetic for the neighbours
        b_gs1 = tl.full([64], 1.0, dtype=tl.float32)
        if K > 64:
            b_gs2 = tl.full([64], 1.0, dtype=tl.float32)
        if K > 128:
            b_gs3 = tl.full([64], 1.0, dtype=tl.float32)
        if K > 192:
            b_gs4 = tl.full([64], 1.0, dtype=tl.float32)

    if NSEG > 1 and not PASS1:
        # segment start state, as the scan kernel left it: a [BV, 64] tile of a
        # (V, K) view when the state is v-first, else a [64, BV] tile of (K, V).
        # Both views address the same buffer, so neither side transposes.
        p_hs = hseg + (i_seg * tl.num_programs(2) + i_nh) * K * V
        if STATE_V_FIRST:
            p_hs_1 = tl.make_block_ptr(
                p_hs, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
            )
        else:
            p_hs_1 = tl.make_block_ptr(
                p_hs, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
            )
        b_h1 += tl.load(p_hs_1, boundary_check=(0, 1)).to(tl.float32)
        if K > 64:
            if STATE_V_FIRST:
                p_hs_2 = tl.make_block_ptr(
                    p_hs, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                )
            else:
                p_hs_2 = tl.make_block_ptr(
                    p_hs, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                )
            b_h2 += tl.load(p_hs_2, boundary_check=(0, 1)).to(tl.float32)
        if K > 128:
            if STATE_V_FIRST:
                p_hs_3 = tl.make_block_ptr(
                    p_hs, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
                )
            else:
                p_hs_3 = tl.make_block_ptr(
                    p_hs, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                )
            b_h3 += tl.load(p_hs_3, boundary_check=(0, 1)).to(tl.float32)
        if K > 192:
            if STATE_V_FIRST:
                p_hs_4 = tl.make_block_ptr(
                    p_hs, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
                )
            else:
                p_hs_4 = tl.make_block_ptr(
                    p_hs, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                )
            b_h4 += tl.load(p_hs_4, boundary_check=(0, 1)).to(tl.float32)

    if USE_INITIAL_STATE:
        # `SEG_H0` reads the per-segment instead of the tensor-wide start state
        _h0_head = i_seg * tl.num_programs(2) + i_nh if SEG_H0 else i_nh
        if STATE_V_FIRST:
            p_h0_1 = tl.make_block_ptr(
                h0 + _h0_head * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
            )
        else:
            p_h0_1 = tl.make_block_ptr(
                h0 + _h0_head * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
            )
        b_h1 += tl.load(p_h0_1, boundary_check=(0, 1)).to(tl.float32)
        if K > 64:
            if STATE_V_FIRST:
                p_h0_2 = tl.make_block_ptr(
                    h0 + _h0_head * K * V,
                    (V, K),
                    (K, 1),
                    (i_v * BV, 64),
                    (BV, 64),
                    (1, 0),
                )
            else:
                p_h0_2 = tl.make_block_ptr(
                    h0 + _h0_head * K * V,
                    (K, V),
                    (V, 1),
                    (64, i_v * BV),
                    (64, BV),
                    (1, 0),
                )
            b_h2 += tl.load(p_h0_2, boundary_check=(0, 1)).to(tl.float32)
        if K > 128:
            if STATE_V_FIRST:
                p_h0_3 = tl.make_block_ptr(
                    h0 + _h0_head * K * V,
                    (V, K),
                    (K, 1),
                    (i_v * BV, 128),
                    (BV, 64),
                    (1, 0),
                )
            else:
                p_h0_3 = tl.make_block_ptr(
                    h0 + _h0_head * K * V,
                    (K, V),
                    (V, 1),
                    (128, i_v * BV),
                    (64, BV),
                    (1, 0),
                )
            b_h3 += tl.load(p_h0_3, boundary_check=(0, 1)).to(tl.float32)
        if K > 192:
            if STATE_V_FIRST:
                p_h0_4 = tl.make_block_ptr(
                    h0 + _h0_head * K * V,
                    (V, K),
                    (K, 1),
                    (i_v * BV, 192),
                    (BV, 64),
                    (1, 0),
                )
            else:
                p_h0_4 = tl.make_block_ptr(
                    h0 + _h0_head * K * V,
                    (K, V),
                    (V, 1),
                    (192, i_v * BV),
                    (64, BV),
                    (1, 0),
                )
            b_h4 += tl.load(p_h0_4, boundary_check=(0, 1)).to(tl.float32)

    for i_t0 in range(t_lo, t_hi, UNROLL):
        for _u in tl.static_range(UNROLL):
            i_t = i_t0 + _u
            # v_new = u - w @ h
            if DUAL:
                b_v2 = tl.zeros([BT, BV], dtype=tl.float32)
            p_w = tl.make_block_ptr(
                w, (T, K), (HV * K, 1), (i_t * BT, 0), (BT, 64), (1, 0)
            )
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if STATE_V_FIRST:
                b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
                if DUAL:
                    b_v2 += tl.dot(b_w, tl.trans(b_m1).to(b_w.dtype))
            else:
                b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
                if DUAL:
                    b_v2 += tl.dot(b_w, b_m1.to(b_w.dtype))
            if K > 64:
                p_w = tl.make_block_ptr(
                    w, (T, K), (HV * K, 1), (i_t * BT, 64), (BT, 64), (1, 0)
                )
                b_w = tl.load(p_w, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
                    if DUAL:
                        b_v2 += tl.dot(b_w, tl.trans(b_m2).to(b_w.dtype))
                else:
                    b_v += tl.dot(b_w, b_h2.to(b_w.dtype))
                    if DUAL:
                        b_v2 += tl.dot(b_w, b_m2.to(b_w.dtype))
            if K > 128:
                p_w = tl.make_block_ptr(
                    w, (T, K), (HV * K, 1), (i_t * BT, 128), (BT, 64), (1, 0)
                )
                b_w = tl.load(p_w, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
                    if DUAL:
                        b_v2 += tl.dot(b_w, tl.trans(b_m3).to(b_w.dtype))
                else:
                    b_v += tl.dot(b_w, b_h3.to(b_w.dtype))
                    if DUAL:
                        b_v2 += tl.dot(b_w, b_m3.to(b_w.dtype))
            if K > 192:
                p_w = tl.make_block_ptr(
                    w, (T, K), (HV * K, 1), (i_t * BT, 192), (BT, 64), (1, 0)
                )
                b_w = tl.load(p_w, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
                    if DUAL:
                        b_v2 += tl.dot(b_w, tl.trans(b_m4).to(b_w.dtype))
                else:
                    b_v += tl.dot(b_w, b_h4.to(b_w.dtype))
                    if DUAL:
                        b_v2 += tl.dot(b_w, b_m4.to(b_w.dtype))
            p_u = tl.make_block_ptr(
                u, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
            )
            b_v = tl.load(p_u, boundary_check=(0, 1)) - b_v
            if DUAL:
                # ``u = 0`` for the map walk
                b_v2 = -b_v2

            if not PASS1:
                # output = scale * qg @ h + Aqk @ v_new
                p_qg = tl.make_block_ptr(
                    qg, (T, K), (HV * K, 1), (i_t * BT, 0), (BT, 64), (1, 0)
                )
                b_qg = tl.load(p_qg, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_o = tl.dot(b_qg, tl.trans(b_h1).to(b_qg.dtype))
                else:
                    b_o = tl.dot(b_qg, b_h1.to(b_qg.dtype))
                if K > 64:
                    p_qg = tl.make_block_ptr(
                        qg, (T, K), (HV * K, 1), (i_t * BT, 64), (BT, 64), (1, 0)
                    )
                    b_qg = tl.load(p_qg, boundary_check=(0, 1))
                    if STATE_V_FIRST:
                        b_o += tl.dot(b_qg, tl.trans(b_h2).to(b_qg.dtype))
                    else:
                        b_o += tl.dot(b_qg, b_h2.to(b_qg.dtype))
                if K > 128:
                    p_qg = tl.make_block_ptr(
                        qg, (T, K), (HV * K, 1), (i_t * BT, 128), (BT, 64), (1, 0)
                    )
                    b_qg = tl.load(p_qg, boundary_check=(0, 1))
                    if STATE_V_FIRST:
                        b_o += tl.dot(b_qg, tl.trans(b_h3).to(b_qg.dtype))
                    else:
                        b_o += tl.dot(b_qg, b_h3.to(b_qg.dtype))
                if K > 192:
                    p_qg = tl.make_block_ptr(
                        qg, (T, K), (HV * K, 1), (i_t * BT, 192), (BT, 64), (1, 0)
                    )
                    b_qg = tl.load(p_qg, boundary_check=(0, 1))
                    if STATE_V_FIRST:
                        b_o += tl.dot(b_qg, tl.trans(b_h4).to(b_qg.dtype))
                    else:
                        b_o += tl.dot(b_qg, b_h4.to(b_qg.dtype))
                b_o *= scale

                p_Aqk = tl.make_block_ptr(
                    Aqk, (T, BT), (HV * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
                )
                b_Aqk = tl.load(p_Aqk, boundary_check=(0, 1))
                b_o += tl.dot(b_Aqk.to(b_v.dtype), b_v)

                p_o = tl.make_block_ptr(
                    o, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
                )
                tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))

            # decay: h *= exp2(gk_last)
            last_idx = tl.minimum(i_t * BT + BT, T) - 1
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(
                gk + last_idx * HV * K + o_k1, mask=(o_k1 < K), other=0.0
            ).to(tl.float32)
            b_d1 = tl.math.exp2(tl.maximum(b_gk_last1, -120.0))
            if STATE_V_FIRST:
                b_h1 *= b_d1[None, :]
                if DUAL:
                    b_m1 *= b_d1[None, :]
            else:
                b_h1 *= b_d1[:, None]
                if DUAL:
                    b_m1 *= b_d1[:, None]
            if K > 64:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(
                    gk + last_idx * HV * K + o_k2, mask=(o_k2 < K), other=0.0
                ).to(tl.float32)
                b_d2 = tl.math.exp2(tl.maximum(b_gk_last2, -120.0))
                if STATE_V_FIRST:
                    b_h2 *= b_d2[None, :]
                    if DUAL:
                        b_m2 *= b_d2[None, :]
                else:
                    b_h2 *= b_d2[:, None]
                    if DUAL:
                        b_m2 *= b_d2[:, None]
            if K > 128:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(
                    gk + last_idx * HV * K + o_k3, mask=(o_k3 < K), other=0.0
                ).to(tl.float32)
                b_d3 = tl.math.exp2(tl.maximum(b_gk_last3, -120.0))
                if STATE_V_FIRST:
                    b_h3 *= b_d3[None, :]
                    if DUAL:
                        b_m3 *= b_d3[None, :]
                else:
                    b_h3 *= b_d3[:, None]
                    if DUAL:
                        b_m3 *= b_d3[:, None]
            if K > 192:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(
                    gk + last_idx * HV * K + o_k4, mask=(o_k4 < K), other=0.0
                ).to(tl.float32)
                b_d4 = tl.math.exp2(tl.maximum(b_gk_last4, -120.0))
                if STATE_V_FIRST:
                    b_h4 *= b_d4[None, :]
                    if DUAL:
                        b_m4 *= b_d4[None, :]
                else:
                    b_h4 *= b_d4[:, None]
                    if DUAL:
                        b_m4 *= b_d4[:, None]

            if PASS1:
                # the segment's decay product, i.e. exactly the factors the walk below
                # multiplies into the state it inherited
                b_gs1 *= tl.math.exp2(tl.maximum(b_gk_last1, -120.0))
                if K > 64:
                    b_gs2 *= tl.math.exp2(tl.maximum(b_gk_last2, -120.0))
                if K > 128:
                    b_gs3 *= tl.math.exp2(tl.maximum(b_gk_last3, -120.0))
                if K > 192:
                    b_gs4 *= tl.math.exp2(tl.maximum(b_gk_last4, -120.0))

            # state update: h += kg^T @ v_new
            b_v = b_v.to(kg.dtype.element_ty)
            if DUAL:
                b_v2 = b_v2.to(kg.dtype.element_ty)
            p_kg = tl.make_block_ptr(
                kg, (K, T), (1, HV * K), (0, i_t * BT), (64, BT), (0, 1)
            )
            b_kg = tl.load(p_kg, boundary_check=(0, 1))
            if STATE_V_FIRST:
                b_h1 += tl.trans(tl.dot(b_kg, b_v))
                if DUAL:
                    b_m1 += tl.trans(tl.dot(b_kg, b_v2))
            else:
                b_h1 += tl.dot(b_kg, b_v)
                if DUAL:
                    b_m1 += tl.dot(b_kg, b_v2)
            if K > 64:
                p_kg = tl.make_block_ptr(
                    kg, (K, T), (1, HV * K), (64, i_t * BT), (64, BT), (0, 1)
                )
                b_kg = tl.load(p_kg, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_h2 += tl.trans(tl.dot(b_kg, b_v))
                    if DUAL:
                        b_m2 += tl.trans(tl.dot(b_kg, b_v2))
                else:
                    b_h2 += tl.dot(b_kg, b_v)
                    if DUAL:
                        b_m2 += tl.dot(b_kg, b_v2)
            if K > 128:
                p_kg = tl.make_block_ptr(
                    kg, (K, T), (1, HV * K), (128, i_t * BT), (64, BT), (0, 1)
                )
                b_kg = tl.load(p_kg, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_h3 += tl.trans(tl.dot(b_kg, b_v))
                    if DUAL:
                        b_m3 += tl.trans(tl.dot(b_kg, b_v2))
                else:
                    b_h3 += tl.dot(b_kg, b_v)
                    if DUAL:
                        b_m3 += tl.dot(b_kg, b_v2)
            if K > 192:
                p_kg = tl.make_block_ptr(
                    kg, (K, T), (1, HV * K), (192, i_t * BT), (64, BT), (0, 1)
                )
                b_kg = tl.load(p_kg, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_h4 += tl.trans(tl.dot(b_kg, b_v))
                    if DUAL:
                        b_m4 += tl.trans(tl.dot(b_kg, b_v2))
                else:
                    b_h4 += tl.dot(b_kg, b_v)
                    if DUAL:
                        b_m4 += tl.dot(b_kg, b_v2)

    if PASS1:
        # the state the segment ends in, and the log2 decay it applies on the way;
        # _kda_ho_seg_scan_kernel turns those into the start state of each segment
        nhv = tl.num_programs(2)
        i_s = i_seg * nhv + i_nh
        p_bs = seg_state + i_s * K * V
        if STATE_V_FIRST:
            p_bs_1 = tl.make_block_ptr(
                p_bs, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
            )
        else:
            p_bs_1 = tl.make_block_ptr(
                p_bs, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
            )
        tl.store(p_bs_1, b_h1.to(seg_state.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            if STATE_V_FIRST:
                p_bs_2 = tl.make_block_ptr(
                    p_bs, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                )
            else:
                p_bs_2 = tl.make_block_ptr(
                    p_bs, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_bs_2, b_h2.to(seg_state.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            if STATE_V_FIRST:
                p_bs_3 = tl.make_block_ptr(
                    p_bs, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
                )
            else:
                p_bs_3 = tl.make_block_ptr(
                    p_bs, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_bs_3, b_h3.to(seg_state.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            if STATE_V_FIRST:
                p_bs_4 = tl.make_block_ptr(
                    p_bs, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
                )
            else:
                p_bs_4 = tl.make_block_ptr(
                    p_bs, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_bs_4, b_h4.to(seg_state.dtype.element_ty), boundary_check=(0, 1))
        if DUAL:
            # the map walk's end state, stored where the compose launch used to
            # leave it (same addressing, same rounding dtype)
            p_bm = seg_mtx + i_s * K * V
            if STATE_V_FIRST:
                p_bm_1 = tl.make_block_ptr(
                    p_bm, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
                )
            else:
                p_bm_1 = tl.make_block_ptr(
                    p_bm, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_bm_1, b_m1.to(seg_mtx.dtype.element_ty), boundary_check=(0, 1))
            if K > 64:
                if STATE_V_FIRST:
                    p_bm_2 = tl.make_block_ptr(
                        p_bm, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                    )
                else:
                    p_bm_2 = tl.make_block_ptr(
                        p_bm, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                    )
                tl.store(
                    p_bm_2, b_m2.to(seg_mtx.dtype.element_ty), boundary_check=(0, 1)
                )
            if K > 128:
                if STATE_V_FIRST:
                    p_bm_3 = tl.make_block_ptr(
                        p_bm, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
                    )
                else:
                    p_bm_3 = tl.make_block_ptr(
                        p_bm, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                    )
                tl.store(
                    p_bm_3, b_m3.to(seg_mtx.dtype.element_ty), boundary_check=(0, 1)
                )
            if K > 192:
                if STATE_V_FIRST:
                    p_bm_4 = tl.make_block_ptr(
                        p_bm, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
                    )
                else:
                    p_bm_4 = tl.make_block_ptr(
                        p_bm, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                    )
                tl.store(
                    p_bm_4, b_m4.to(seg_mtx.dtype.element_ty), boundary_check=(0, 1)
                )
        o_kg = tl.arange(0, 64)
        p_gs = seg_gsum + i_s * K
        tl.store(p_gs + o_kg, b_gs1, mask=o_kg < K)
        if K > 64:
            o_kg2 = 64 + o_kg
            tl.store(p_gs + o_kg2, b_gs2, mask=o_kg2 < K)
        if K > 128:
            o_kg3 = 128 + o_kg
            tl.store(p_gs + o_kg3, b_gs3, mask=o_kg3 < K)
        if K > 192:
            o_kg4 = 192 + o_kg
            tl.store(p_gs + o_kg4, b_gs4, mask=o_kg4 < K)

    if STORE_FINAL_STATE and (NSEG == 1 or i_seg == NSEG - 1):
        if STATE_V_FIRST:
            p_ht = tl.make_block_ptr(
                ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
            )
        else:
            p_ht = tl.make_block_ptr(
                ht + i_nh * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
            )
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            if STATE_V_FIRST:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                )
            else:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            if STATE_V_FIRST:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
                )
            else:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            if STATE_V_FIRST:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
                )
            else:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def _kda_ho_seg_scan_kernel(
    hseg,  # [NSEG, N*HV, K, V] f32: start state of each segment (written here)
    seg_state,  # [NSEG, N*HV, K, V] f32: state each segment ends in, from a zero start
    seg_gsum,  # [NSEG, N*HV, K] f32: per-K decay the segment applies to its start state
    h0,  # [N*HV, K, V] f32: the initial state, when the caller gave one
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    NSEG: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    seg_mtx=None,  # [NSEG, N*HV, K, V] f32: dense transition, only read when EXACT
    EXACT: tl.constexpr = False,
):
    """Serialise the per-segment affine maps ``h_end = A_s * h_start + B_s``.

    The main kernel already ran every segment on its own from a zero state, so the
    only work left is a scan over ``NSEG`` steps of a ``[64, BV]`` tile - the
    recurrence is the same one ``_kda_fwd_h_o_triton_kernel`` applies per chunk,
    just with the segment's total decay and end state in place of the chunk's.
    ``STATE_V_FIRST`` picks which way the ``[K, V]`` buffer is addressed, matching
    the main kernel: a ``[BV, 64]`` tile of a ``(V, K)`` view, or a ``[64, BV]``
    tile of ``(K, V)``.  The decay is a per-K vector either way, so it broadcasts
    over the other axis.

    ``A_s`` is not a decay in general: the delta rule turns the incoming state into
    ``u - w @ h`` before it decays, so the chunk map is ``diag(d) - k^T w`` and a
    segment of them is a dense ``[K, K]`` matrix.  With ``EXACT`` the caller hands
    that matrix over in ``seg_mtx`` (the same walk run with ``u = 0`` from
    ``h0 = I``) and the step is the matmul; otherwise the diagonal of the gate
    product stands in for it, which only holds when ``w`` is negligible.
    """
    i_nh, i_v = tl.program_id(0), tl.program_id(1)
    nhv = tl.num_programs(0)
    for i_k0 in tl.static_range(0, K, 64):
        o_k = i_k0 + tl.arange(0, 64)
        m_k = o_k < K
        if STATE_V_FIRST:
            b_h = tl.zeros([BV, 64], dtype=tl.float32)
        else:
            b_h = tl.zeros([64, BV], dtype=tl.float32)
        if USE_INITIAL_STATE:
            if STATE_V_FIRST:
                p_h0 = tl.make_block_ptr(
                    h0 + i_nh * K * V,
                    (V, K),
                    (K, 1),
                    (i_v * BV, i_k0),
                    (BV, 64),
                    (1, 0),
                )
            else:
                p_h0 = tl.make_block_ptr(
                    h0 + i_nh * K * V,
                    (K, V),
                    (V, 1),
                    (i_k0, i_v * BV),
                    (64, BV),
                    (1, 0),
                )
            b_h += tl.load(p_h0, boundary_check=(0, 1)).to(tl.float32)
        if STATE_V_FIRST:
            p_hs = tl.make_block_ptr(
                hseg + i_nh * K * V,
                (V, K),
                (K, 1),
                (i_v * BV, i_k0),
                (BV, 64),
                (1, 0),
            )
        else:
            p_hs = tl.make_block_ptr(
                hseg + i_nh * K * V,
                (K, V),
                (V, 1),
                (i_k0, i_v * BV),
                (64, BV),
                (1, 0),
            )
        tl.store(p_hs, b_h, boundary_check=(0, 1))
        for i_s in range(0, NSEG - 1):
            if STATE_V_FIRST:
                p_bs = tl.make_block_ptr(
                    seg_state + (i_s * nhv + i_nh) * K * V,
                    (V, K),
                    (K, 1),
                    (i_v * BV, i_k0),
                    (BV, 64),
                    (1, 0),
                )
                p_hs = tl.make_block_ptr(
                    hseg + ((i_s + 1) * nhv + i_nh) * K * V,
                    (V, K),
                    (K, 1),
                    (i_v * BV, i_k0),
                    (BV, 64),
                    (1, 0),
                )
                if EXACT:
                    # h' = h @ M^T, and the buffer holds M^T as a (V, K) state:
                    # every tile of the row block needs the whole matrix, not the
                    # matching slice, because the reduction runs over K.
                    p_mt = tl.make_block_ptr(
                        seg_mtx + (i_s * nhv + i_nh) * K * V,
                        (V, K),
                        (K, 1),
                        (0, 0),
                        (64, 64),
                        (1, 0),
                    )
                    b_mt = tl.load(p_mt, boundary_check=(0, 1))
                    b_h = tl.dot(b_h.to(b_mt.dtype), b_mt) + tl.load(
                        p_bs, boundary_check=(0, 1)
                    ).to(tl.float32)
                else:
                    b_decay = tl.load(
                        seg_gsum + (i_s * nhv + i_nh) * K + o_k,
                        mask=m_k,
                        other=1.0,
                    ).to(tl.float32)
                    b_h = b_h * b_decay[None, :] + tl.load(
                        p_bs, boundary_check=(0, 1)
                    ).to(tl.float32)
            else:
                p_bs = tl.make_block_ptr(
                    seg_state + (i_s * nhv + i_nh) * K * V,
                    (K, V),
                    (V, 1),
                    (i_k0, i_v * BV),
                    (64, BV),
                    (1, 0),
                )
                p_hs = tl.make_block_ptr(
                    hseg + ((i_s + 1) * nhv + i_nh) * K * V,
                    (K, V),
                    (V, 1),
                    (i_k0, i_v * BV),
                    (64, BV),
                    (1, 0),
                )
                if EXACT:
                    # h' = M @ h over the whole K axis of the tile, and the buffer
                    # holds M as a (K, V) state with V <= 64: the operand is the
                    # whole (K, K) block, not the matching V slice.
                    p_mt = tl.make_block_ptr(
                        seg_mtx + (i_s * nhv + i_nh) * K * V,
                        (K, V),
                        (V, 1),
                        (0, 0),
                        (64, 64),
                        (1, 0),
                    )
                    b_mt = tl.load(p_mt, boundary_check=(0, 1))
                    b_h = tl.dot(b_mt, b_h.to(b_mt.dtype)) + tl.load(
                        p_bs, boundary_check=(0, 1)
                    ).to(tl.float32)
                else:
                    b_decay = tl.load(
                        seg_gsum + (i_s * nhv + i_nh) * K + o_k,
                        mask=m_k,
                        other=1.0,
                    ).to(tl.float32)
                    b_h = b_h * b_decay[:, None] + tl.load(
                        p_bs, boundary_check=(0, 1)
                    ).to(tl.float32)
            tl.store(p_hs, b_h, boundary_check=(0, 1))


_SM_COUNT = None


def _sm_count() -> int:
    """Number of SMs on the current device, or 0 when the backend does not say.

    Used to decide whether splitting the serial h/o scan across segments can pay:
    it only does when the scan's grid leaves most of the device idle.
    """
    global _SM_COUNT
    if _SM_COUNT is None:
        try:
            if torch.cuda.is_available():
                _SM_COUNT = int(
                    torch.cuda.get_device_properties(0).multi_processor_count
                )
            else:
                _SM_COUNT = 0
        except Exception:  # pragma: no cover - defensive on exotic backends
            _SM_COUNT = 0
    return _SM_COUNT


_ZERO_U_CACHE = {}
_IDENTITY_H0_CACHE = {}


def _zero_u_like(u):
    """A cached all-zero ``u`` for the segment-transition walk.

    The transition of a segment is the state its own walk ends in with ``u = 0``
    from ``h0 = I``, so the pass reads a zero ``u`` and never writes it: one buffer
    per shape serves every call, and only the first call pays the memset.
    """
    key = (u.shape, u.dtype, u.device)
    buf = _ZERO_U_CACHE.get(key)
    if buf is None:
        buf = torch.zeros_like(u)
        _ZERO_U_CACHE[key] = buf
    return buf


def _identity_h0(n_hv, K, V, state_v_first, dtype, device):
    """A cached ``h0`` of ``n_hv`` unit maps, laid out like the caller's states.

    ``[K, V]`` per head (transposed under ``state_v_first``, which is the same
    values for an identity), so the walk above composes the segment's matrices
    instead of accumulating them on top of an arbitrary start state.
    """
    key = (n_hv, K, V, bool(state_v_first), dtype, device)
    buf = _IDENTITY_H0_CACHE.get(key)
    if buf is None:
        m = torch.zeros(K, V, dtype=dtype, device=device)
        _idx = torch.arange(min(K, V), device=device)
        m[_idx, _idx] = 1
        buf = m.unsqueeze(0).repeat(n_hv, 1, 1)
        if state_v_first:
            buf = buf.transpose(-1, -2)
        buf = buf.contiguous()
        _IDENTITY_H0_CACHE[key] = buf
    return buf


def _seg_exact_compose(K, V) -> bool:
    """Whether the h/o scan can compose segments with the full ``[K, K]`` matrix.

    The scan holds one ``[K, BV]`` tile of K rows per program, so the matmul needs
    every K row of the state in that tile: ``K == V`` and ``16 <= K <= 64``.  A
    wider K would need the K axis split across programs, which no path does.
    ``FG_KDA_HO_SEG_MTX`` overrides the dtype of the transition buffer (``f32``
    default, ``half``/``bf16`` to trade the compose's precision for bandwidth).
    """
    if os.environ.get("FG_KDA_HO_SEG_EXACT", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    return V == K and 16 <= K <= 64


def _ho_seg_count(T, BT, HV, V, N, cu_seqlens, chunk_size, K) -> int:
    """How many segments the h/o scan should be split into (1 = plain serial scan).

    On the C550 the pass costs 2.3 us per 16-token chunk of the serial chain, so
    splitting the chain shortens the walk and spreads the same chunks over more
    programs, as long as the device has room.  Measured on the pre-DUAL walk
    (three passes per segment): 1.19 ms as one chain, 0.57 at 4 segments, 0.31 at
    16, 0.34 at 32 and 0.36 at 64 (16 chunks each) for the bare state pass.

    The win is a latency win and needs a chain long enough to amortise the
    extra launch and scan, so below 128 chunks the serial walk stays.  Measured
    on the same card with the fused row and the single-pass compose: ``H=8,
    T=8192`` goes 0.80x -> 1.58x (fused), 0.97x -> 1.86x (cumulative) and 1.00x
    -> 2.02x (fwd); ``T=4096`` (256 chunks) 0.86x -> 1.97x and ``T=2048`` (128
    chunks) 0.95x -> 1.73x, with the sibling interfaces moving the same way,
    while ``T=1024`` (64 chunks, i.e. only 4 segments) is still a wash.

    The ``H=32`` rows used to regress with the old three-pass compose (fused
    1.17x -> 1.05x at ``T=8192``, 1.10x -> 0.84x at ``T=2048``), because the
    second state walk doubled the work.  Once the compose is folded into pass 1
    the full-grid rows win too: on 2026-12-13 the ``H=32, T=8192`` fused row
    went 3.775 ms as one chain -> 2.520 at 8 segments (16: 2.596, 32: 2.648),
    and ``H=8, T=8192`` 0.768 -> 0.703 at 32 segments.  Both optima sit near 16
    chunks per SM of the device, so the count is derived from the program count
    instead of a fixed target.  (Timings are the repo's do_bench harness, 5
    warm-up and 10 repetitions, the same protocol as the benchmark table.)

    The compose has to be exact to be usable: a chunk maps the state through
    ``diag(d) - k^T w``, so a segment of them is a dense ``[K, K]`` matrix and not
    the gate product the decay vector describes.  ``_kda_fwd_h_o_triton`` runs one
    extra walk per segment with ``u = 0`` from ``h0 = I`` to materialise it, and
    the scan applies it as a matmul; the diagonal-only compose is what made the
    first version fail 13/25 accuracy cases (o ratio 5e-2..1.6e-1).

    Auto is therefore on for the MACA backend only, where that matrix compose is
    verified against the serial chain, and only when ``_seg_exact_compose`` says
    one tile can hold the matrix.  ``FG_KDA_HO_SEG`` overrides on any backend:
    ``off``/``0`` disables, an integer sets the count (rounded down to a divisor
    of the chunk count).
    """
    if cu_seqlens is not None or chunk_size != 16 or T % BT:
        return 1
    n_chunks = T // BT
    # 128 chunks is the shortest chain that still reaches 8 segments, i.e. the
    # point where the two extra launches pay for themselves; below it the serial
    # walk is cheaper (``T=1024`` at 2 segments measured 0.80x/0.75x).
    if n_chunks < 128:
        return 1
    raw = os.environ.get("FG_KDA_HO_SEG", "").strip().lower()
    if raw in ("off", "0", "false"):
        return 1
    if raw:
        try:
            n_seg = int(raw)
        except ValueError:
            return 1
    else:
        # Every MACA row that can compose exactly is segmented: the state pass
        # is a serial chain per program, so the walk is worth cutting on both
        # the idle-grid (H=8: 32 CTAs over 104 SMs) and the full-grid rows
        # (H=32: 128 CTAs, still little more than one wave).  The count targets
        # ~16 chunks per SM, which is where both measured optima landed.
        if not _is_maca_device() or not _seg_exact_compose(K, V):
            return 1
        sm = _sm_count()
        grid = N * HV * triton.cdiv(V, 16)
        if sm and grid > 2 * sm:
            return 1
        if sm:
            n_seg = min(max(2, (16 * sm) // grid), 32, max(2, n_chunks // 4))
        else:
            n_seg = min(16, 32, max(2, n_chunks // 4))
        if n_seg < 2:
            return 1
    for cand in range(min(n_seg, n_chunks), 1, -1):
        if n_chunks % cand == 0 and n_chunks // cand >= 4:
            return cand
    return 1


def _seg_int(name: str, default: int) -> int:
    """Read a segmented-pass launch knob; sweeps only, the defaults are the shipped cells."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _kda_fwd_h_o_triton_metax(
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
    chunk_size=16,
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

    # The h/o pass writes every element of ``o`` (each chunk's tile is stored
    # under a full mask and the tail is masked, not skipped), so the buffer only
    # needs to exist: ``torch.zeros`` here cost 4 us of memset on the H100 and
    # 19 us on the C550 per call, and the benchmark harness measures that.
    o = torch.empty(B, T, HV, V, device=kg.device, dtype=u.dtype)

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), n_seg, N * HV)

    # How many 16-token chunks one program folds into a loop iteration.  The
    # state recurrence is sequential in the chunk index, so this is the only
    # knob that shortens the loop without touching the dependency chain, and it
    # has to divide ``NT = cdiv(T, BT)`` for the state to stay exact, so every
    # branch below only picks a depth that divides ``NT`` (an
    # ``FG_KDA_HO_UNROLL`` override has to obey the same rule).  Measured on H100
    # at ``T=8192, H=8, K=V=128``: 4 -> 8 lifts cumulative 0.83x -> 0.90x and
    # fused 0.87x -> 0.92x, while at ``T=384`` (NT=24) the deeper unroll loses
    # 1.60x -> 0.83x, hence the ``NT >= 128`` floor and the ``N * HV <= 16``
    # grid condition.
    n_chunks = T // BT if cu_seqlens is None else 0
    n_seg = _ho_seg_count(T, BT, HV, V, N, cu_seqlens, chunk_size, K)
    _unroll_env = os.environ.get("FG_KDA_HO_UNROLL", "").strip()
    if _unroll_env:
        unroll = int(_unroll_env)
    elif BT >= 64:
        # every extra in-flight chunk keeps another whole state slice alive, and
        # at BT=64 the operands are already four times wider: 4 deep needs
        # 243200 B of shared memory against the 232448 B an H100 SM has
        unroll = 2 if n_chunks % 2 == 0 else 1
    elif _is_nvidia_device() and n_chunks >= 128 and n_chunks % 8 == 0 and N * HV <= 16:
        # An 8-deep unroll keeps six extra state slices alive, which needs
        # more shared memory than the 64 KB that HCU/MACA parts have: Hygon
        # fails at K=V=128 (`OutOfResources ... Required: 104448, Hardware
        # limit: 65536`) and the C550 at K=V=64 (`Required: 108544`), so the
        # branch is NVIDIA-only (228 KB per SM).
        unroll = 8
    elif n_chunks and n_chunks % 4 == 0 and _is_nvidia_device():
        unroll = 4
    elif n_chunks and n_chunks % 2 == 0:
        unroll = 2
    else:
        unroll = 1

    ho_kwargs = dict(
        kg=kg,
        w=w,
        u=u,
        gk=gk,
        qg=qg,
        Aqk=Aqk,
        o=o,
        h0=initial_state,
        ht=final_state,
        hseg=None,
        seg_state=None,
        seg_gsum=None,
        seg_mtx=None,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        UNROLL=unroll,
        NSEG=n_seg,
        PASS1=False,
        SEG_CHUNKS=0,
        SEG_H0=False,
    )
    if BT == 64:
        # The autotune space was tuned at BT=16; several of its cells need more
        # than the 228 KB an H100 SM has once BT doubles, and the tuner raises
        # instead of skipping them, so the 64 path pins the cell that
        # tools/ho_chunk_probe.py measured best (BV=16, 2 warps, 2 stages).
        _ho = _kda_fwd_h_o_triton_kernel.fn.fn
        # the kernel reads its head index from program_id(2), so the launch has to
        # stay three-dimensional even though this path never segments
        _ho[(triton.cdiv(V, 16), 1, N * HV)](
            **ho_kwargs,
            BV=16,
            IS_VARLEN=cu_seqlens is not None,
            USE_INITIAL_STATE=initial_state is not None,
            STORE_FINAL_STATE=final_state is not None,
            num_warps=2,
            num_stages=2,
        )
    elif n_seg > 1:
        seg_chunks = n_chunks // n_seg
        hseg = torch.empty(n_seg, N * HV, K, V, device=kg.device, dtype=torch.float32)
        seg_state = torch.empty_like(hseg)
        seg_gsum = torch.ones(n_seg, N * HV, K, device=kg.device, dtype=torch.float32)
        # The exact compose needs the segment's dense [K, K] transition as well.
        # ``FG_KDA_HO_SEG_EXACT=0`` falls back to the diagonal gate product.
        exact = _seg_exact_compose(K, V)
        # The scan multiplies the transition into whole tiles, so its dtype is the
        # dot's dtype: the pipeline's own (fp16/bf16) is what the per-chunk walk
        # above already rounds to, and ``FG_KDA_HO_SEG_MTX=f32`` pays a fp32 dot
        # for experiments.
        _mtx_f32 = os.environ.get("FG_KDA_HO_SEG_MTX", "").strip().lower() in (
            "1",
            "f32",
            "fp32",
        )
        seg_mtx = (
            torch.empty(
                n_seg,
                N * HV,
                K,
                V,
                device=kg.device,
                dtype=torch.float32 if _mtx_f32 else u.dtype,
            )
            if exact
            else hseg
        )
        # Both passes below bypass the autotuner and pin (BV=16, 2 warps, 1
        # stage).  The MACA backend miscompiles this kernel once the pipeliner
        # touches the segment start-state load: at num_stages >= 2 a non
        # v-first pass 2 wrote NaN over 6-40% of ``o`` on the C550 (a finite
        # sentinel proves the store still covers every element, so the NaNs are
        # computed, and num_stages=1 is exact for both layouts).  Stages buy
        # nothing here anyway: at 32 segments the C550 measures 0.179-0.184 ms
        # for stages 2-3 against 0.187 for stage 1.  The H100 needs two: at
        # 32 segments one stage measures 0.167 ms at V=64 and 0.451 at V=128
        # against 0.288 / 0.444 serial on ``1/8192/8``, so the split would lose
        # outright on the wide row, while two stages give 0.147 and 0.326.
        _seg_stages_default = 1 if _is_maca_device() else 2
        _seg_bv = _seg_int("FG_KDA_HO_SEG_BV", 32)
        _seg_warps = _seg_int("FG_KDA_HO_SEG_WARPS", 2)
        _seg_stages = _seg_int("FG_KDA_HO_SEG_STAGES", _seg_stages_default)
        _seg_unroll = _seg_int("FG_KDA_HO_SEG_UNROLL", 1)
        _scan_bv = _seg_int("FG_KDA_HO_SEG_SCAN_BV", 16)
        _scan_warps = _seg_int("FG_KDA_HO_SEG_SCAN_WARPS", 4)
        _scan_stages = _seg_int("FG_KDA_HO_SEG_SCAN_STAGES", 1)
        # ``FG_KDA_HO_SEG_DUAL=0`` keeps the separate compose launch for A/B runs.
        _dual = exact and os.environ.get("FG_KDA_HO_SEG_DUAL", "1").strip() != "0"
        _ho = _kda_fwd_h_o_triton_kernel.fn.fn
        _ho_kw = dict(
            **ho_kwargs,
            BV=_seg_bv,
            IS_VARLEN=cu_seqlens is not None,
            USE_INITIAL_STATE=False,
            num_warps=_seg_warps,
            num_stages=_seg_stages,
        )
        _seg_grid = (triton.cdiv(V, _seg_bv), n_seg, N * HV)
        # pass 1: every segment on its own, from a zero state, keeping the state it
        # ends in and the decay it accumulated
        _ho[_seg_grid](
            **dict(
                _ho_kw,
                h0=None,
                ht=None,
                seg_state=seg_state,
                seg_gsum=seg_gsum,
                seg_mtx=seg_mtx if _dual else None,
                PASS1=True,
                SEG_CHUNKS=seg_chunks,
                UNROLL=_seg_unroll,
                STORE_FINAL_STATE=False,
                DUAL=_dual,
            )
        )
        if exact and not _dual:
            # The same walk with ``u = 0`` from ``h0 = I`` leaves exactly the map
            # the segment applies to the state it inherits -- the ``-k^T w`` term
            # included, which the decay vector alone cannot carry.  Both operands
            # are cached, so after warm-up this is one launch and no memset.
            _ho[_seg_grid](
                **dict(
                    _ho_kw,
                    u=_zero_u_like(u),
                    h0=_identity_h0(
                        N * HV, K, V, state_v_first, torch.float32, kg.device
                    ),
                    ht=None,
                    seg_state=seg_mtx,
                    seg_gsum=seg_gsum,
                    PASS1=True,
                    SEG_CHUNKS=seg_chunks,
                    UNROLL=_seg_unroll,
                    STORE_FINAL_STATE=False,
                    USE_INITIAL_STATE=True,
                )
            )
        # the per-segment affine maps, serialised
        # h_start(s+1) = A_s @ h_start(s) + B_s, with A_s the segment's transition
        _kda_ho_seg_scan_kernel[(N * HV, triton.cdiv(V, _scan_bv))](
            hseg,
            seg_state,
            seg_gsum,
            initial_state,
            seg_mtx=seg_mtx,
            EXACT=exact,
            K=K,
            V=V,
            BV=_scan_bv,
            NSEG=n_seg,
            USE_INITIAL_STATE=initial_state is not None,
            STATE_V_FIRST=state_v_first,
            num_warps=_scan_warps,
            num_stages=_scan_stages,
        )
        # pass 2: the same walk, now from the exact start state of each segment.
        # Short chains favour UNROLL=1 (measured: 0.28 ms against 0.34 at 32
        # segments), because the unrolled body only pays off across long walks.
        _ho[_seg_grid](
            **dict(
                _ho_kw,
                h0=None,
                hseg=hseg,
                seg_state=None,
                seg_gsum=None,
                PASS1=False,
                SEG_CHUNKS=seg_chunks,
                UNROLL=_seg_unroll,
                STORE_FINAL_STATE=final_state is not None,
            )
        )
    else:
        _pin_key = (kg.dtype, K, V, BT, unroll)
        # Triton 3.7.1 on Hopper cannot lower the 3-stage cells for fp16
        # ``K = V = 128`` (``make_ttgir`` raises ``PassManager::run failed``)
        # while the identical cells compile for bf16, and the autotuner raises
        # instead of skipping them.  Seed the pinned fallback before the tune
        # attempt: every fresh process would otherwise burn ~8 minutes on 12
        # failing compiles before reaching the same cell, and the number served
        # afterwards is unchanged.
        if kg.dtype == torch.float16 and K == 128 and V == 128 and _is_sm90_nvidia():
            _HO_PINNED_FALLBACK.add(_pin_key)

        def _pinned_launch():
            # The same conservative cell the segmented and BT=64 paths pin:
            # BV=16, 2 warps, 2 stages.  Three-dimensional grid because the
            # kernel reads its head index from program_id(2), and the
            # ``triton.heuristics`` defaults have to be passed explicitly when
            # the autotuner is bypassed.
            _ho = _kda_fwd_h_o_triton_kernel.fn.fn
            _ho[(triton.cdiv(V, 16), n_seg, N * HV)](
                **dict(
                    ho_kwargs,
                    BV=16,
                    IS_VARLEN=cu_seqlens is not None,
                    USE_INITIAL_STATE=initial_state is not None,
                    STORE_FINAL_STATE=final_state is not None,
                    num_warps=2,
                    num_stages=2,
                )
            )

        _cell_env = os.environ.get("FG_KDA_HO_CELL", "").strip()
        _unroll_env = _seg_int("FG_KDA_HO_UNROLL", 0)
        if _unroll_env:
            ho_kwargs["UNROLL"] = _unroll_env
        if _cell_env:
            # ``FG_KDA_HO_CELL=bv,warps,stages`` pins the serial cell so the C550
            # can be swept against the table the autotuner ships.
            try:
                _bv, _nw, _ns = (int(x) for x in _cell_env.split(","))
            except ValueError as err:
                raise ValueError("FG_KDA_HO_CELL must be 'bv,warps,stages'") from err
            _ho = _kda_fwd_h_o_triton_kernel.fn.fn
            _ho[(triton.cdiv(V, _bv), n_seg, N * HV)](
                **dict(
                    ho_kwargs,
                    BV=_bv,
                    IS_VARLEN=cu_seqlens is not None,
                    USE_INITIAL_STATE=initial_state is not None,
                    STORE_FINAL_STATE=final_state is not None,
                    num_warps=_nw,
                    num_stages=_ns,
                )
            )
        elif _pin_key in _HO_PINNED_FALLBACK:
            _pinned_launch()
        else:
            try:
                _kda_fwd_h_o_triton_kernel[grid](**ho_kwargs)
            except RuntimeError:
                # See ``_HO_PINNED_FALLBACK``: some Triton linker/pipeliner
                # failures (not resource errors) are per-specialisation, and a
                # working cell exists in the same space.
                _HO_PINNED_FALLBACK.add(_pin_key)
                _pinned_launch()
    return o, final_state
