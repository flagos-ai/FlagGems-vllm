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

"""GroupedMatmulSwigluQuant — Triton-Ascend fused implementation.

y, y_scale = Quant(SwiGLU(Dequant(GroupedMatmul(x, weight))))

Architecture:
  - var=0 / var=2 / var=3 (dual-acc Pass1 + opt Pass2):
      Expert-aligned (m_tile, n_tile) tiles, int8 tl.dot -> int32 acc (left & right),
      fp32 dequant + SiLU(left)*right -> inline quant (var=2), int8 tile-local
      workspace (var=3), or fp32 workspace (var=0) + optimized Pass2 reduction/quant.
  - var=5 (All-N DP Pass1 + 1-pass SwiGLU+Quant Pass2):
      Single-acc BM=128 BN=256 Pass1 over full N (256B MTE2 burst, 1x weight read),
      followed by 1-pass full-row SwiGLU+Quant Pass2 (zero secondary quant error;
      supports pow2 H and 2-way split H0+H1 for non-pow2 H like 1408).
  - var=6 (All-N + Deterministic Tail Stream-K Pass1 + Tail Reduce + 1-pass Pass2):
      Full data-parallel waves + deterministic K-split across all cube cores for the
      R remainder tiles, eliminating 28-core wave-tail waste when 0 < R <= 10.
  - var=7 (Split-K pure-Cube Pass1 + Fused K-reduce/SwiGLU/Quant Pass2):
      For small-M large-K shapes (e.g. M=128, K=7168) to fill all cube cores while
      keeping 256B MTE2 burst width.
  - var=8 (Dual-acc int8 tile-local + Deterministic Tail Stream-K):
      Full data-parallel waves (STORE_I8) + deterministic K-split across all cube cores
      for remainder tiles, followed by tail reduce and opt Pass2 (c2, c6, c7).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Pass 1 (var=0, 2, 3): dual-acc grouped GEMM + dequant + SwiGLU
# ---------------------------------------------------------------------------
@triton.jit
def _gmsq_pass1_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    xs_ptr,
    act_ptr,
    pmax_ptr,
    y_ptr,
    ys_ptr,
    meta_ptr,  # [w_delta(E)|wsd_delta(E)|tile_lo(E+1)|row_lo(E)|row_hi(E)|mte(E)]
    N,
    H,
    M,
    T_N,
    TOTAL_TILES,
    NUM_CORES,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    E_C: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    BM_FAST: tl.constexpr,
    INLINE_QUANT: tl.constexpr,
    STORE_I8: tl.constexpr,
):
    pid = tl.program_id(0)
    w_delta_ptr = meta_ptr
    wsd_delta_ptr = meta_ptr + E_C
    tile_lo_ptr = meta_ptr + 2 * E_C
    row_lo_ptr = meta_ptr + 3 * E_C + 1
    row_hi_ptr = meta_ptr + 4 * E_C + 1
    mte_ptr = meta_ptr + 5 * E_C + 1

    offs_sm = tl.arange(0, BM)
    offs_sn = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    for tile_idx in range(pid, TOTAL_TILES, NUM_CORES):
        e = 0
        for i in range(E_C - 1):
            bound = tl.load(tile_lo_ptr + i + 1).to(tl.int32)
            e += (tile_idx >= bound).to(tl.int32)

        w_base = w_ptr + tl.load(w_delta_ptr + e)
        ws_base = ws_ptr + tl.load(wsd_delta_ptr + e)
        lo_e = tl.load(tile_lo_ptr + e).to(tl.int32)
        row_lo = tl.load(row_lo_ptr + e).to(tl.int32)
        row_hi = tl.load(row_hi_ptr + e).to(tl.int32)

        local = tile_idx - lo_e
        if BM_FAST:
            mte = tl.load(mte_ptr + e).to(tl.int32)
            bn = local // mte
            bm = local - bn * mte
        else:
            bm = local // T_N
            bn = local - bm * T_N

        m_start = row_lo + bm * BM
        offs_m = m_start + offs_sm
        mask_m = offs_m < row_hi
        offs_n = bn * BN + offs_sn
        mask_nl = offs_n < H
        mask_nr = (offs_n + H) < N

        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        bl_ptrs = w_base + offs_k[:, None] * N + offs_n[None, :]
        br_ptrs = bl_ptrs + H

        acc_l = tl.zeros((BM, BN), dtype=tl.int32)
        acc_r = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K, BK):
            if EVEN_K:
                if EVEN_M:
                    a = tl.load(a_ptrs)
                else:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                if EVEN_N:
                    bl = tl.load(bl_ptrs)
                    br = tl.load(br_ptrs)
                else:
                    bl = tl.load(bl_ptrs, mask=mask_nl[None, :], other=0)
                    br = tl.load(br_ptrs, mask=mask_nr[None, :], other=0)
            else:
                mask_k = offs_k < K - _k
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0)
                bl = tl.load(bl_ptrs, mask=mask_nl[None, :] & mask_k[:, None], other=0)
                br = tl.load(br_ptrs, mask=mask_nr[None, :] & mask_k[:, None], other=0)
            acc_l += tl.dot(a, bl)
            acc_r += tl.dot(a, br)
            a_ptrs += BK
            bl_ptrs += BK * N
            br_ptrs += BK * N

        # --- dequant + swiglu (fp32)
        if EVEN_M:
            xs = tl.load(xs_ptr + offs_m)
        else:
            xs = tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        if EVEN_N:
            wsl = tl.load(ws_base + offs_n)
            wsr = tl.load(ws_base + offs_n + H)
        else:
            wsl = tl.load(ws_base + offs_n, mask=mask_nl, other=1.0)
            wsr = tl.load(ws_base + offs_n + H, mask=mask_nr, other=1.0)
        left = acc_l.to(tl.float32) * xs[:, None] * wsl[None, :]
        right = acc_r.to(tl.float32) * xs[:, None] * wsr[None, :]
        act = left * tl.sigmoid(left) * right

        if INLINE_QUANT:
            if not EVEN_N:
                act = tl.where(mask_nl[None, :], act, 0.0)
            rmax = tl.max(tl.abs(act), axis=1)
            if not EVEN_M:
                rmax = tl.where(mask_m, rmax, 0.0)
            amax = tl.maximum(rmax, 1.1754944e-38)
            ysc = amax * (1.0 / 127.0)
            if EVEN_M:
                tl.store(ys_ptr + offs_m, ysc)
            else:
                tl.store(ys_ptr + offs_m, ysc, mask=mask_m)
            qi = tl.floor(act * (127.0 / amax)[:, None] + 0.5).to(tl.int32).to(tl.int8)
            if EVEN_M and EVEN_N:
                tl.store(y_ptr + offs_m[:, None] * H + offs_n[None, :], qi)
            else:
                tl.store(
                    y_ptr + offs_m[:, None] * H + offs_n[None, :],
                    qi,
                    mask=mask_m[:, None] & mask_nl[None, :],
                )
        else:
            if not EVEN_N:
                act = tl.where(mask_nl[None, :], act, 0.0)
            rmax = tl.max(tl.abs(act), axis=1)
            if not EVEN_M:
                rmax = tl.where(mask_m, rmax, 0.0)
            if STORE_I8:
                tmax = tl.maximum(rmax, 1.1754944e-38)
                tqi = (
                    tl.floor(act * (127.0 / tmax)[:, None] + 0.5)
                    .to(tl.int32)
                    .to(tl.int8)
                )
                if EVEN_M and EVEN_N:
                    tl.store(y_ptr + offs_m[:, None] * H + offs_n[None, :], tqi)
                    tl.store(pmax_ptr + bn * M + offs_m, rmax)
                else:
                    tl.store(
                        y_ptr + offs_m[:, None] * H + offs_n[None, :],
                        tqi,
                        mask=mask_m[:, None] & mask_nl[None, :],
                    )
                    tl.store(pmax_ptr + bn * M + offs_m, rmax, mask=mask_m)
            else:
                act_ptrs = act_ptr + offs_m[:, None] * H + offs_n[None, :]
                if EVEN_M and EVEN_N:
                    tl.store(act_ptrs, act)
                    tl.store(pmax_ptr + bn * M + offs_m, rmax)
                else:
                    tl.store(act_ptrs, act, mask=mask_m[:, None] & mask_nl[None, :])
                    tl.store(pmax_ptr + bn * M + offs_m, rmax, mask=mask_m)


# ---------------------------------------------------------------------------
# Pass 2 (for var=0, 3): optimized row-wise amax reduction + quantize
# ---------------------------------------------------------------------------
@triton.jit
def _gmsq_pass2_kernel(
    act_ptr,
    pmax_ptr,
    y_ptr,
    ys_ptr,
    M,
    H,
    T_N,
    NUM_CORES,
    BR: tl.constexpr,
    BH: tl.constexpr,
    TPAD: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_H: tl.constexpr,
    I8_IN: tl.constexpr = False,
    BN: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    offs_t = tl.arange(0, TPAD)
    offs_r = tl.arange(0, BR)
    num_rb = M // BR + (1 if M % BR else 0)
    for rb in range(pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M
        if EVEN_M:
            p = tl.load(
                pmax_ptr + offs_t[:, None] * M + rows[None, :],
                mask=(offs_t[:, None] < T_N),
                other=0.0,
            )
        else:
            p = tl.load(
                pmax_ptr + offs_t[:, None] * M + rows[None, :],
                mask=(offs_t[:, None] < T_N) & mask_r[None, :],
                other=0.0,
            )
        amax = tl.maximum(tl.max(p, axis=0), 1.1754944e-38)
        ys = amax * (1.0 / 127.0)
        if EVEN_M:
            tl.store(ys_ptr + rows, ys)
        else:
            tl.store(ys_ptr + rows, ys, mask=mask_r)

        inv_amax = 1.0 / amax
        for h0 in range(0, H, BH):
            offs_h = h0 + tl.arange(0, BH)
            mask_h = offs_h < H
            if I8_IN:
                if EVEN_M:
                    ratio = tl.load(pmax_ptr + (h0 // BN) * M + rows)
                else:
                    ratio = tl.load(
                        pmax_ptr + (h0 // BN) * M + rows, mask=mask_r, other=0.0
                    )
                if EVEN_M and EVEN_H:
                    q = tl.load(act_ptr + rows[:, None] * H + offs_h[None, :]).to(
                        tl.float32
                    )
                else:
                    q = tl.load(
                        act_ptr + rows[:, None] * H + offs_h[None, :],
                        mask=mask_r[:, None] & mask_h[None, :],
                        other=0,
                    ).to(tl.float32)
                v = q * (ratio * inv_amax)[:, None]
                qi = tl.floor(v + 0.5).to(tl.int32).to(tl.int8)
            else:
                inv_ys = 127.0 * inv_amax
                if EVEN_M and EVEN_H:
                    a = tl.load(act_ptr + rows[:, None] * H + offs_h[None, :])
                else:
                    a = tl.load(
                        act_ptr + rows[:, None] * H + offs_h[None, :],
                        mask=mask_r[:, None] & mask_h[None, :],
                        other=0.0,
                    )
                v = a * inv_ys[:, None]
                qi = tl.floor(v + 0.5).to(tl.int32).to(tl.int8)
            if EVEN_M and EVEN_H:
                tl.store(y_ptr + rows[:, None] * H + offs_h[None, :], qi)
            else:
                tl.store(
                    y_ptr + rows[:, None] * H + offs_h[None, :],
                    qi,
                    mask=mask_r[:, None] & mask_h[None, :],
                )


# ---------------------------------------------------------------------------
# var=5: All-N single-acc DP Pass 1
# ---------------------------------------------------------------------------
@triton.jit
def _gmsq_alln_p1_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    xs_ptr,
    buf_ptr,
    meta_ptr,
    N,
    M,
    T_N,
    TOTAL_TILES,
    NUM_CORES,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    E_C: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    BM_FAST: tl.constexpr,
):
    pid = tl.program_id(0)
    w_delta_ptr = meta_ptr
    wsd_delta_ptr = meta_ptr + E_C
    tile_lo_ptr = meta_ptr + 2 * E_C
    row_lo_ptr = meta_ptr + 3 * E_C + 1
    row_hi_ptr = meta_ptr + 4 * E_C + 1
    mte_ptr = meta_ptr + 5 * E_C + 1

    offs_sm = tl.arange(0, BM)
    offs_sn = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    for tile_idx in range(pid, TOTAL_TILES, NUM_CORES):
        e = 0
        for i in range(E_C - 1):
            bound = tl.load(tile_lo_ptr + i + 1).to(tl.int32)
            e += (tile_idx >= bound).to(tl.int32)

        w_base = w_ptr + tl.load(w_delta_ptr + e)
        ws_base = ws_ptr + tl.load(wsd_delta_ptr + e)
        lo_e = tl.load(tile_lo_ptr + e).to(tl.int32)
        row_lo = tl.load(row_lo_ptr + e).to(tl.int32)
        row_hi = tl.load(row_hi_ptr + e).to(tl.int32)

        local = tile_idx - lo_e
        if BM_FAST:
            mte = tl.load(mte_ptr + e).to(tl.int32)
            bn = local // mte
            bm = local - bn * mte
        else:
            bm = local // T_N
            bn = local - bm * T_N

        m_start = row_lo + bm * BM
        offs_m = m_start + offs_sm
        mask_m = offs_m < row_hi
        offs_n = bn * BN + offs_sn
        mask_n = offs_n < N

        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = w_base + offs_k[:, None] * N + offs_n[None, :]

        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K, BK):
            if EVEN_K:
                if EVEN_M:
                    a = tl.load(a_ptrs)
                else:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                if EVEN_N:
                    b = tl.load(b_ptrs)
                else:
                    b = tl.load(b_ptrs, mask=mask_n[None, :], other=0)
            else:
                mask_k = offs_k < K - _k
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0)
                b = tl.load(b_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0)
            acc += tl.dot(a, b)
            a_ptrs += BK
            b_ptrs += BK * N

        xs = (
            tl.load(xs_ptr + offs_m)
            if EVEN_M
            else tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        )
        ws = (
            tl.load(ws_base + offs_n)
            if EVEN_N
            else tl.load(ws_base + offs_n, mask=mask_n, other=1.0)
        )
        out = acc.to(tl.float32) * xs[:, None] * ws[None, :]
        if EVEN_M and EVEN_N:
            tl.store(buf_ptr + offs_m[:, None] * N + offs_n[None, :], out)
        else:
            tl.store(
                buf_ptr + offs_m[:, None] * N + offs_n[None, :],
                out,
                mask=mask_m[:, None] & mask_n[None, :],
            )


# ---------------------------------------------------------------------------
# var=6: All-N + Deterministic Tail Stream-K Pass 1 & Tail Reduce
# ---------------------------------------------------------------------------
@triton.jit
def _gmsq_alln_streamk_p1_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    xs_ptr,
    buf_ptr,
    part_ptr,
    meta_ptr,
    seg_meta_ptr,
    N,
    M,
    T_N,
    FULL_TILES,
    NUM_CORES,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    E_C: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    BM_FAST: tl.constexpr,
    NUM_SEGS: tl.constexpr,
):
    pid = tl.program_id(0)
    w_delta_ptr = meta_ptr
    wsd_delta_ptr = meta_ptr + E_C
    tile_lo_ptr = meta_ptr + 2 * E_C
    row_lo_ptr = meta_ptr + 3 * E_C + 1
    row_hi_ptr = meta_ptr + 4 * E_C + 1
    mte_ptr = meta_ptr + 5 * E_C + 1

    offs_sm = tl.arange(0, BM)
    offs_sn = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # Phase 1: Full data-parallel waves
    for tile_idx in range(pid, FULL_TILES, NUM_CORES):
        e = 0
        for i in range(E_C - 1):
            bound = tl.load(tile_lo_ptr + i + 1).to(tl.int32)
            e += (tile_idx >= bound).to(tl.int32)

        w_base = w_ptr + tl.load(w_delta_ptr + e)
        ws_base = ws_ptr + tl.load(wsd_delta_ptr + e)
        lo_e = tl.load(tile_lo_ptr + e).to(tl.int32)
        row_lo = tl.load(row_lo_ptr + e).to(tl.int32)
        row_hi = tl.load(row_hi_ptr + e).to(tl.int32)

        local = tile_idx - lo_e
        if BM_FAST:
            mte = tl.load(mte_ptr + e).to(tl.int32)
            bn = local // mte
            bm = local - bn * mte
        else:
            bm = local // T_N
            bn = local - bm * T_N

        m_start = row_lo + bm * BM
        offs_m = m_start + offs_sm
        mask_m = offs_m < row_hi
        offs_n = bn * BN + offs_sn
        mask_n = offs_n < N

        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = w_base + offs_k[:, None] * N + offs_n[None, :]

        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K, BK):
            if EVEN_M:
                a = tl.load(a_ptrs)
            else:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
            if EVEN_N:
                b = tl.load(b_ptrs)
            else:
                b = tl.load(b_ptrs, mask=mask_n[None, :], other=0)
            acc += tl.dot(a, b)
            a_ptrs += BK
            b_ptrs += BK * N

        xs = (
            tl.load(xs_ptr + offs_m)
            if EVEN_M
            else tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        )
        ws = (
            tl.load(ws_base + offs_n)
            if EVEN_N
            else tl.load(ws_base + offs_n, mask=mask_n, other=1.0)
        )
        out = acc.to(tl.float32) * xs[:, None] * ws[None, :]
        if EVEN_M and EVEN_N:
            tl.store(buf_ptr + offs_m[:, None] * N + offs_n[None, :], out)
        else:
            tl.store(
                buf_ptr + offs_m[:, None] * N + offs_n[None, :],
                out,
                mask=mask_m[:, None] & mask_n[None, :],
            )

    # Phase 2: Tail Stream-K across all NUM_CORES
    for seg in range(NUM_SEGS):
        s_off = (pid * 2 + seg) * 4
        t_idx = tl.load(seg_meta_ptr + s_off)
        if t_idx >= 0:
            k_lo = tl.load(seg_meta_ptr + s_off + 1)
            k_hi = tl.load(seg_meta_ptr + s_off + 2)
            slot = tl.load(seg_meta_ptr + s_off + 3)

            e = 0
            for i in range(E_C - 1):
                bound = tl.load(tile_lo_ptr + i + 1).to(tl.int32)
                e += (t_idx >= bound).to(tl.int32)

            w_base = w_ptr + tl.load(w_delta_ptr + e)
            lo_e = tl.load(tile_lo_ptr + e).to(tl.int32)
            row_lo = tl.load(row_lo_ptr + e).to(tl.int32)
            row_hi = tl.load(row_hi_ptr + e).to(tl.int32)

            local = t_idx - lo_e
            if BM_FAST:
                mte = tl.load(mte_ptr + e).to(tl.int32)
                bn = local // mte
                bm = local - bn * mte
            else:
                bm = local // T_N
                bn = local - bm * T_N

            m_start = row_lo + bm * BM
            offs_m = m_start + offs_sm
            mask_m = offs_m < row_hi
            offs_n = bn * BN + offs_sn
            mask_n = offs_n < N

            k_start = k_lo * BK
            a_ptrs = x_ptr + offs_m[:, None] * K + (k_start + offs_k)[None, :]
            b_ptrs = w_base + (k_start + offs_k)[:, None] * N + offs_n[None, :]

            acc_t = tl.zeros((BM, BN), dtype=tl.int32)
            for _kb in range(k_lo, k_hi):
                if EVEN_M:
                    a = tl.load(a_ptrs)
                else:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                if EVEN_N:
                    b = tl.load(b_ptrs)
                else:
                    b = tl.load(b_ptrs, mask=mask_n[None, :], other=0)
                acc_t += tl.dot(a, b)
                a_ptrs += BK
                b_ptrs += BK * N

            tl.store(
                part_ptr + slot * (BM * BN) + offs_sm[:, None] * BN + offs_sn[None, :],
                acc_t,
            )


@triton.jit
def _gmsq_tail_reduce_kernel(
    part_ptr,
    ws_ptr,
    xs_ptr,
    buf_ptr,
    tail_info_ptr,  # [R, 6] int32: (m_start, row_hi, n_start, e_orig, slot_lo, slot_hi)
    N,
    R,
    NUM_BLOCKS,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BR_RED: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    chunks_per_tile = BM // BR_RED
    total_chunks = R * chunks_per_tile
    offs_r = tl.arange(0, BR_RED)
    offs_n = tl.arange(0, BN)
    stride_slot = BM * BN

    for cid in range(pid, total_chunks, NUM_BLOCKS):
        t = cid // chunks_per_tile
        rc = cid - t * chunks_per_tile
        base_i = t * 6
        m_start = tl.load(tail_info_ptr + base_i)
        row_hi = tl.load(tail_info_ptr + base_i + 1)
        n_start = tl.load(tail_info_ptr + base_i + 2)
        e_orig = tl.load(tail_info_ptr + base_i + 3)
        slot_lo = tl.load(tail_info_ptr + base_i + 4)
        slot_hi = tl.load(tail_info_ptr + base_i + 5)

        r_local = rc * BR_RED + offs_r
        offs_m = m_start + r_local
        mask_m = offs_m < row_hi
        cols = n_start + offs_n
        mask_n = cols < N

        p_off = r_local[:, None] * BN + offs_n[None, :]
        acc = tl.load(part_ptr + slot_lo * stride_slot + p_off)
        for s in range(slot_lo + 1, slot_hi):
            acc += tl.load(part_ptr + s * stride_slot + p_off)

        xs = (
            tl.load(xs_ptr + offs_m)
            if EVEN_M
            else tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        )
        ws = (
            tl.load(ws_ptr + e_orig * N + cols)
            if EVEN_N
            else tl.load(ws_ptr + e_orig * N + cols, mask=mask_n, other=1.0)
        )
        out = acc.to(tl.float32) * xs[:, None] * ws[None, :]
        if EVEN_M and EVEN_N:
            tl.store(buf_ptr + offs_m[:, None] * N + cols[None, :], out)
        else:
            tl.store(
                buf_ptr + offs_m[:, None] * N + cols[None, :],
                out,
                mask=mask_m[:, None] & mask_n[None, :],
            )


# ---------------------------------------------------------------------------
# Pass 2 (for var=5, 6): 1-pass SwiGLU + full-row amax + int8 quant
# ---------------------------------------------------------------------------
@triton.jit
def _gmsq_swiglu_quant_p2_kernel(
    buf_ptr,
    y_ptr,
    ys_ptr,
    M,
    N,
    H,
    NUM_CORES,
    BR: tl.constexpr,
    HPAD: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_H: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = tl.arange(0, BR)
    offs_h = tl.arange(0, HPAD)
    mask_h = offs_h < H
    num_rb = M // BR + (1 if M % BR else 0)

    for rb in range(pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M
        base_in = rows[:, None] * N + offs_h[None, :]
        if EVEN_M and EVEN_H:
            left = tl.load(buf_ptr + base_in)
            right = tl.load(buf_ptr + base_in + H)
        elif EVEN_M:
            left = tl.load(buf_ptr + base_in, mask=mask_h[None, :], other=0.0)
            right = tl.load(buf_ptr + base_in + H, mask=mask_h[None, :], other=0.0)
        else:
            m2 = mask_r[:, None] & mask_h[None, :]
            left = tl.load(buf_ptr + base_in, mask=m2, other=0.0)
            right = tl.load(buf_ptr + base_in + H, mask=m2, other=0.0)

        act = left * tl.sigmoid(left) * right
        if not EVEN_H:
            act = tl.where(mask_h[None, :], act, 0.0)

        amax = tl.maximum(tl.max(tl.abs(act), axis=1), 1.1754944e-38)
        ysc = amax * (1.0 / 127.0)
        if EVEN_M:
            tl.store(ys_ptr + rows, ysc)
        else:
            tl.store(ys_ptr + rows, ysc, mask=mask_r)

        qi = tl.floor(act * (127.0 / amax)[:, None] + 0.5).to(tl.int32).to(tl.int8)
        base_out = rows[:, None] * H + offs_h[None, :]
        if EVEN_M and EVEN_H:
            tl.store(y_ptr + base_out, qi)
        elif EVEN_M:
            tl.store(y_ptr + base_out, qi, mask=mask_h[None, :])
        else:
            tl.store(y_ptr + base_out, qi, mask=mask_r[:, None] & mask_h[None, :])


@triton.jit
def _gmsq_swiglu_quant_p2_split2_kernel(
    buf_ptr,
    y_ptr,
    ys_ptr,
    M,
    N,
    H,
    NUM_CORES,
    BR: tl.constexpr,
    H0: tl.constexpr,
    H1: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    """Split non-pow2 H into H0 (pow2) + H1 (pow2 >= H-H0) to avoid padding waste."""
    pid = tl.program_id(0)
    offs_r = tl.arange(0, BR)
    offs_0 = tl.arange(0, H0)
    offs_1 = H0 + tl.arange(0, H1)
    mask_1 = offs_1 < H
    num_rb = M // BR + (1 if M % BR else 0)

    for rb in range(pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M
        b0 = rows[:, None] * N + offs_0[None, :]
        b1 = rows[:, None] * N + offs_1[None, :]
        if EVEN_M:
            l0 = tl.load(buf_ptr + b0)
            r0 = tl.load(buf_ptr + b0 + H)
            l1 = tl.load(buf_ptr + b1, mask=mask_1[None, :], other=0.0)
            r1 = tl.load(buf_ptr + b1 + H, mask=mask_1[None, :], other=0.0)
        else:
            l0 = tl.load(buf_ptr + b0, mask=mask_r[:, None], other=0.0)
            r0 = tl.load(buf_ptr + b0 + H, mask=mask_r[:, None], other=0.0)
            m1 = mask_r[:, None] & mask_1[None, :]
            l1 = tl.load(buf_ptr + b1, mask=m1, other=0.0)
            r1 = tl.load(buf_ptr + b1 + H, mask=m1, other=0.0)

        a0 = l0 * tl.sigmoid(l0) * r0
        a1 = tl.where(mask_1[None, :], l1 * tl.sigmoid(l1) * r1, 0.0)

        amax = tl.maximum(
            tl.maximum(tl.max(tl.abs(a0), axis=1), tl.max(tl.abs(a1), axis=1)),
            1.1754944e-38,
        )
        ysc = amax * (1.0 / 127.0)
        if EVEN_M:
            tl.store(ys_ptr + rows, ysc)
        else:
            tl.store(ys_ptr + rows, ysc, mask=mask_r)

        inv = (127.0 / amax)[:, None]
        qi0 = tl.floor(a0 * inv + 0.5).to(tl.int32).to(tl.int8)
        qi1 = tl.floor(a1 * inv + 0.5).to(tl.int32).to(tl.int8)

        o0 = rows[:, None] * H + offs_0[None, :]
        o1 = rows[:, None] * H + offs_1[None, :]
        if EVEN_M:
            tl.store(y_ptr + o0, qi0)
            tl.store(y_ptr + o1, qi1, mask=mask_1[None, :])
        else:
            tl.store(y_ptr + o0, qi0, mask=mask_r[:, None])
            tl.store(y_ptr + o1, qi1, mask=mask_r[:, None] & mask_1[None, :])


# ---------------------------------------------------------------------------
# var=7: Split-K pure-Cube Pass 1 + Fused K-reduce/SwiGLU/Quant Pass 2
# ---------------------------------------------------------------------------
@triton.jit
def _gmsq_splitk_p1_kernel(
    x_ptr,
    w_ptr,
    part_l_ptr,
    part_r_ptr,
    meta_ptr,
    N,
    H,
    M,
    T_N,
    TOTAL_MN_TILES,
    TOTAL_TILES,
    NUM_CORES,
    K: tl.constexpr,
    K_CHUNK: tl.constexpr,
    SK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    E_C: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    w_delta_ptr = meta_ptr
    tile_lo_ptr = meta_ptr + 2 * E_C
    row_lo_ptr = meta_ptr + 3 * E_C + 1
    row_hi_ptr = meta_ptr + 4 * E_C + 1

    offs_sm = tl.arange(0, BM)
    offs_sn = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    for task_idx in range(pid, TOTAL_TILES, NUM_CORES):
        sk = task_idx // TOTAL_MN_TILES
        mn_idx = task_idx - sk * TOTAL_MN_TILES

        e = 0
        for i in range(E_C - 1):
            bound = tl.load(tile_lo_ptr + i + 1).to(tl.int32)
            e += (mn_idx >= bound).to(tl.int32)

        w_base = w_ptr + tl.load(w_delta_ptr + e)
        lo_e = tl.load(tile_lo_ptr + e).to(tl.int32)
        row_lo = tl.load(row_lo_ptr + e).to(tl.int32)
        row_hi = tl.load(row_hi_ptr + e).to(tl.int32)
        local = mn_idx - lo_e
        bm = local // T_N
        bn = local - bm * T_N

        m_start = row_lo + bm * BM
        offs_m = m_start + offs_sm
        mask_m = offs_m < row_hi
        offs_n = bn * BN + offs_sn
        mask_nl = offs_n < H
        mask_nr = (offs_n + H) < N

        k_start = sk * K_CHUNK
        a_ptrs = x_ptr + offs_m[:, None] * K + (k_start + offs_k)[None, :]
        bl_ptrs = w_base + (k_start + offs_k)[:, None] * N + offs_n[None, :]
        br_ptrs = bl_ptrs + H

        acc_l = tl.zeros((BM, BN), dtype=tl.int32)
        acc_r = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K_CHUNK, BK):
            if EVEN_M:
                a = tl.load(a_ptrs)
            else:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
            if EVEN_N:
                bl = tl.load(bl_ptrs)
                br = tl.load(br_ptrs)
            else:
                bl = tl.load(bl_ptrs, mask=mask_nl[None, :], other=0)
                br = tl.load(br_ptrs, mask=mask_nr[None, :], other=0)
            acc_l += tl.dot(a, bl)
            acc_r += tl.dot(a, br)
            a_ptrs += BK
            bl_ptrs += BK * N
            br_ptrs += BK * N

        out_off = sk * (M * H) + offs_m[:, None] * H + offs_n[None, :]
        if EVEN_M and EVEN_N:
            tl.store(part_l_ptr + out_off, acc_l)
            tl.store(part_r_ptr + out_off, acc_r)
        else:
            tl.store(
                part_l_ptr + out_off, acc_l, mask=mask_m[:, None] & mask_nl[None, :]
            )
            tl.store(
                part_r_ptr + out_off, acc_r, mask=mask_m[:, None] & mask_nr[None, :]
            )


@triton.jit
def _gmsq_splitk_p2_kernel(
    part_l_ptr,
    part_r_ptr,
    ws_ptr,
    xs_ptr,
    y_ptr,
    ys_ptr,
    row_e_ptr,
    M,
    N,
    NUM_CORES,
    H: tl.constexpr,
    SK: tl.constexpr,
    BR: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = tl.arange(0, BR)
    offs_h = tl.arange(0, H)
    num_rb = M // BR + (1 if M % BR else 0)
    mh = M * H

    for rb in range(pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M
        es = (
            tl.load(row_e_ptr + rows)
            if EVEN_M
            else tl.load(row_e_ptr + rows, mask=mask_r, other=0)
        )
        xs = (
            tl.load(xs_ptr + rows)
            if EVEN_M
            else tl.load(xs_ptr + rows, mask=mask_r, other=1.0)
        )
        base = rows[:, None] * H + offs_h[None, :]
        if EVEN_M:
            sum_l = tl.load(part_l_ptr + base)
            for s in range(1, SK):
                sum_l += tl.load(part_l_ptr + s * mh + base)
            wsl = tl.load(ws_ptr + es[:, None] * N + offs_h[None, :])
            left = sum_l.to(tl.float32) * xs[:, None] * wsl
            silu = left * tl.sigmoid(left)

            sum_r = tl.load(part_r_ptr + base)
            for s in range(1, SK):
                sum_r += tl.load(part_r_ptr + s * mh + base)
            wsr = tl.load(ws_ptr + es[:, None] * N + (offs_h + H)[None, :])
            act = silu * (sum_r.to(tl.float32) * xs[:, None] * wsr)
        else:
            sum_l = tl.load(part_l_ptr + base, mask=mask_r[:, None], other=0)
            for s in range(1, SK):
                sum_l += tl.load(
                    part_l_ptr + s * mh + base, mask=mask_r[:, None], other=0
                )
            wsl = tl.load(
                ws_ptr + es[:, None] * N + offs_h[None, :],
                mask=mask_r[:, None],
                other=1.0,
            )
            left = sum_l.to(tl.float32) * xs[:, None] * wsl
            silu = left * tl.sigmoid(left)

            sum_r = tl.load(part_r_ptr + base, mask=mask_r[:, None], other=0)
            for s in range(1, SK):
                sum_r += tl.load(
                    part_r_ptr + s * mh + base, mask=mask_r[:, None], other=0
                )
            wsr = tl.load(
                ws_ptr + es[:, None] * N + (offs_h + H)[None, :],
                mask=mask_r[:, None],
                other=1.0,
            )
            act = silu * (sum_r.to(tl.float32) * xs[:, None] * wsr)

        amax = tl.maximum(tl.max(tl.abs(act), axis=1), 1.1754944e-38)
        ysc = amax * (1.0 / 127.0)
        if EVEN_M:
            tl.store(ys_ptr + rows, ysc)
        else:
            tl.store(ys_ptr + rows, ysc, mask=mask_r)

        qi = tl.floor(act * (127.0 / amax)[:, None] + 0.5).to(tl.int32).to(tl.int8)
        if EVEN_M:
            tl.store(y_ptr + base, qi)
        else:
            tl.store(y_ptr + base, qi, mask=mask_r[:, None])


# ---------------------------------------------------------------------------
# var=8: Dual-acc int8 tile-local + Deterministic Tail Stream-K Pass 1 & Reduce
# ---------------------------------------------------------------------------
@triton.jit
def _gmsq_dual_streamk_p1_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    xs_ptr,
    y_ptr,
    pmax_ptr,
    part_l_ptr,
    part_r_ptr,
    meta_ptr,
    seg_meta_ptr,
    N,
    H,
    M,
    T_N,
    FULL_TILES,
    NUM_CORES,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    E_C: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    BM_FAST: tl.constexpr,
    NUM_SEGS: tl.constexpr,
):
    pid = tl.program_id(0)
    w_delta_ptr = meta_ptr
    wsd_delta_ptr = meta_ptr + E_C
    tile_lo_ptr = meta_ptr + 2 * E_C
    row_lo_ptr = meta_ptr + 3 * E_C + 1
    row_hi_ptr = meta_ptr + 4 * E_C + 1
    mte_ptr = meta_ptr + 5 * E_C + 1

    offs_sm = tl.arange(0, BM)
    offs_sn = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # Phase 1: Full DP waves (STORE_I8)
    for tile_idx in range(pid, FULL_TILES, NUM_CORES):
        e = 0
        for i in range(E_C - 1):
            bound = tl.load(tile_lo_ptr + i + 1).to(tl.int32)
            e += (tile_idx >= bound).to(tl.int32)

        w_base = w_ptr + tl.load(w_delta_ptr + e)
        ws_base = ws_ptr + tl.load(wsd_delta_ptr + e)
        lo_e = tl.load(tile_lo_ptr + e).to(tl.int32)
        row_lo = tl.load(row_lo_ptr + e).to(tl.int32)
        row_hi = tl.load(row_hi_ptr + e).to(tl.int32)

        local = tile_idx - lo_e
        if BM_FAST:
            mte = tl.load(mte_ptr + e).to(tl.int32)
            bn = local // mte
            bm = local - bn * mte
        else:
            bm = local // T_N
            bn = local - bm * T_N

        m_start = row_lo + bm * BM
        offs_m = m_start + offs_sm
        mask_m = offs_m < row_hi
        offs_n = bn * BN + offs_sn
        mask_nl = offs_n < H
        mask_nr = (offs_n + H) < N

        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        bl_ptrs = w_base + offs_k[:, None] * N + offs_n[None, :]
        br_ptrs = bl_ptrs + H

        acc_l = tl.zeros((BM, BN), dtype=tl.int32)
        acc_r = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K, BK):
            a = (
                tl.load(a_ptrs)
                if EVEN_M
                else tl.load(a_ptrs, mask=mask_m[:, None], other=0)
            )
            if EVEN_N:
                bl = tl.load(bl_ptrs)
                br = tl.load(br_ptrs)
            else:
                bl = tl.load(bl_ptrs, mask=mask_nl[None, :], other=0)
                br = tl.load(br_ptrs, mask=mask_nr[None, :], other=0)
            acc_l += tl.dot(a, bl)
            acc_r += tl.dot(a, br)
            a_ptrs += BK
            bl_ptrs += BK * N
            br_ptrs += BK * N

        xs = (
            tl.load(xs_ptr + offs_m)
            if EVEN_M
            else tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        )
        wsl = (
            tl.load(ws_base + offs_n)
            if EVEN_N
            else tl.load(ws_base + offs_n, mask=mask_nl, other=1.0)
        )
        left = acc_l.to(tl.float32) * xs[:, None] * wsl[None, :]
        silu = left * tl.sigmoid(left)
        wsr = (
            tl.load(ws_base + offs_n + H)
            if EVEN_N
            else tl.load(ws_base + offs_n + H, mask=mask_nr, other=1.0)
        )
        act = silu * (acc_r.to(tl.float32) * xs[:, None] * wsr[None, :])
        if not EVEN_N:
            act = tl.where(mask_nl[None, :], act, 0.0)
        rmax = tl.max(tl.abs(act), axis=1)
        if not EVEN_M:
            rmax = tl.where(mask_m, rmax, 0.0)
        tmax = tl.maximum(rmax, 1.1754944e-38)
        tqi = tl.floor(act * (127.0 / tmax)[:, None] + 0.5).to(tl.int32).to(tl.int8)
        if EVEN_M and EVEN_N:
            tl.store(y_ptr + offs_m[:, None] * H + offs_n[None, :], tqi)
            tl.store(pmax_ptr + bn * M + offs_m, rmax)
        else:
            tl.store(
                y_ptr + offs_m[:, None] * H + offs_n[None, :],
                tqi,
                mask=mask_m[:, None] & mask_nl[None, :],
            )
            tl.store(pmax_ptr + bn * M + offs_m, rmax, mask=mask_m)

    # Phase 2: Tail Stream-K across all NUM_CORES
    for seg in range(NUM_SEGS):
        s_off = (pid * 2 + seg) * 4
        t_idx = tl.load(seg_meta_ptr + s_off)
        if t_idx >= 0:
            k_lo = tl.load(seg_meta_ptr + s_off + 1)
            k_hi = tl.load(seg_meta_ptr + s_off + 2)
            slot = tl.load(seg_meta_ptr + s_off + 3)

            e = 0
            for i in range(E_C - 1):
                bound = tl.load(tile_lo_ptr + i + 1).to(tl.int32)
                e += (t_idx >= bound).to(tl.int32)

            w_base = w_ptr + tl.load(w_delta_ptr + e)
            lo_e = tl.load(tile_lo_ptr + e).to(tl.int32)
            row_lo = tl.load(row_lo_ptr + e).to(tl.int32)
            row_hi = tl.load(row_hi_ptr + e).to(tl.int32)

            local = t_idx - lo_e
            if BM_FAST:
                mte = tl.load(mte_ptr + e).to(tl.int32)
                bn = local // mte
                bm = local - bn * mte
            else:
                bm = local // T_N
                bn = local - bm * T_N

            m_start = row_lo + bm * BM
            offs_m = m_start + offs_sm
            mask_m = offs_m < row_hi
            offs_n = bn * BN + offs_sn
            mask_nl = offs_n < H
            mask_nr = (offs_n + H) < N

            k_start = k_lo * BK
            a_ptrs = x_ptr + offs_m[:, None] * K + (k_start + offs_k)[None, :]
            bl_ptrs = w_base + (k_start + offs_k)[:, None] * N + offs_n[None, :]
            br_ptrs = bl_ptrs + H

            acc_lt = tl.zeros((BM, BN), dtype=tl.int32)
            acc_rt = tl.zeros((BM, BN), dtype=tl.int32)
            for _kb in range(k_lo, k_hi):
                a = (
                    tl.load(a_ptrs)
                    if EVEN_M
                    else tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                )
                if EVEN_N:
                    bl = tl.load(bl_ptrs)
                    br = tl.load(br_ptrs)
                else:
                    bl = tl.load(bl_ptrs, mask=mask_nl[None, :], other=0)
                    br = tl.load(br_ptrs, mask=mask_nr[None, :], other=0)
                acc_lt += tl.dot(a, bl)
                acc_rt += tl.dot(a, br)
                a_ptrs += BK
                bl_ptrs += BK * N
                br_ptrs += BK * N

            p_off = slot * (BM * BN) + offs_sm[:, None] * BN + offs_sn[None, :]
            tl.store(part_l_ptr + p_off, acc_lt)
            tl.store(part_r_ptr + p_off, acc_rt)


@triton.jit
def _gmsq_dual_tail_reduce_kernel(
    part_l_ptr,
    part_r_ptr,
    ws_ptr,
    xs_ptr,
    y_ptr,
    pmax_ptr,
    tail_info_ptr,
    N,
    H,
    M,
    R,
    NUM_BLOCKS,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BR_RED: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    chunks_per_tile = BM // BR_RED
    total_chunks = R * chunks_per_tile
    offs_r = tl.arange(0, BR_RED)
    offs_n = tl.arange(0, BN)
    stride_slot = BM * BN

    for cid in range(pid, total_chunks, NUM_BLOCKS):
        t = cid // chunks_per_tile
        rc = cid - t * chunks_per_tile
        base_i = t * 6
        m_start = tl.load(tail_info_ptr + base_i)
        row_hi = tl.load(tail_info_ptr + base_i + 1)
        n_start = tl.load(tail_info_ptr + base_i + 2)
        e_orig = tl.load(tail_info_ptr + base_i + 3)
        slot_lo = tl.load(tail_info_ptr + base_i + 4)
        slot_hi = tl.load(tail_info_ptr + base_i + 5)

        bn = n_start // BN
        r_local = rc * BR_RED + offs_r
        offs_m = m_start + r_local
        mask_m = offs_m < row_hi
        cols = n_start + offs_n
        mask_nl = cols < H
        mask_nr = (cols + H) < N

        p_off = r_local[:, None] * BN + offs_n[None, :]
        acc_l = tl.load(part_l_ptr + slot_lo * stride_slot + p_off)
        acc_r = tl.load(part_r_ptr + slot_lo * stride_slot + p_off)
        for s in range(slot_lo + 1, slot_hi):
            acc_l += tl.load(part_l_ptr + s * stride_slot + p_off)
            acc_r += tl.load(part_r_ptr + s * stride_slot + p_off)

        xs = (
            tl.load(xs_ptr + offs_m)
            if EVEN_M
            else tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        )
        wsl = (
            tl.load(ws_ptr + e_orig * N + cols)
            if EVEN_N
            else tl.load(ws_ptr + e_orig * N + cols, mask=mask_nl, other=1.0)
        )
        left = acc_l.to(tl.float32) * xs[:, None] * wsl[None, :]
        silu = left * tl.sigmoid(left)
        wsr = (
            tl.load(ws_ptr + e_orig * N + cols + H)
            if EVEN_N
            else tl.load(ws_ptr + e_orig * N + cols + H, mask=mask_nr, other=1.0)
        )
        act = silu * (acc_r.to(tl.float32) * xs[:, None] * wsr[None, :])
        if not EVEN_N:
            act = tl.where(mask_nl[None, :], act, 0.0)
        rmax = tl.max(tl.abs(act), axis=1)
        if not EVEN_M:
            rmax = tl.where(mask_m, rmax, 0.0)
        tmax = tl.maximum(rmax, 1.1754944e-38)
        tqi = tl.floor(act * (127.0 / tmax)[:, None] + 0.5).to(tl.int32).to(tl.int8)
        if EVEN_M and EVEN_N:
            tl.store(y_ptr + offs_m[:, None] * H + cols[None, :], tqi)
            tl.store(pmax_ptr + bn * M + offs_m, rmax)
        else:
            tl.store(
                y_ptr + offs_m[:, None] * H + cols[None, :],
                tqi,
                mask=mask_m[:, None] & mask_nl[None, :],
            )
            tl.store(pmax_ptr + bn * M + offs_m, rmax, mask=mask_m)


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------
_P2_WARPS = 4
_AICORE = None
_VECORE = None
_META_CACHE = {}

# per-(M, K, N, E, E_eff) config overrides tuned on Ascend950PR
# entry: (variant, BM, BN, BK, num_stages)
#   0 = dual-acc fp32 workspace + opt Pass2
#   2 = dual-acc inline quant (T_N == 1)
#   3 = dual-acc int8 tile-local workspace + opt Pass2
#   5 = All-N DP + 1-pass SwiGLU+Quant Pass2
#   6 = All-N Tail Stream-K + 1-pass SwiGLU+Quant Pass2
#   7 = Split-K (SK=2) pure-Cube + Fused K-reduce/SwiGLU/Quant Pass2
#   8 = Dual-acc int8 tile-local + Tail Stream-K + opt Pass2
_CONFIG_TABLE = {
    (128, 7168, 4096, 8, 8): (7, 16, 256, 256, 3),  # c1: Split-K SK=2
    (128, 7168, 4096, 8, 6): (8, 32, 256, 256, 3),  # c7: Dual-acc Stream-K
    (256, 7168, 4096, 8, 8): (8, 32, 256, 256, 3),  # c2: Dual-acc Stream-K
    (1024, 7168, 4096, 8, 8): (5, 128, 256, 256, 2),  # c3: All-N DP
    (2048, 7168, 4096, 8, 8): (6, 128, 256, 256, 3),  # c4: All-N Stream-K (R=4)
    (4096, 7168, 4096, 8, 8): (6, 128, 256, 256, 3),  # c5: All-N Stream-K (R=8)
    (512, 7168, 4096, 8, 8): (8, 64, 256, 256, 3),  # c6: Dual-acc Stream-K
    (512, 7168, 4096, 16, 16): (3, 32, 256, 256, 3),  # c8
    (32, 4096, 10240, 8, 8): (0, 16, 256, 256, 2),  # c9
    (1024, 3584, 2816, 8, 8): (
        6,
        128,
        256,
        256,
        3,
    ),  # c10: All-N Stream-K (R=4) + split2 P2
    (256, 4096, 4096, 1, 1): (6, 128, 256, 256, 3),  # c11: All-N Stream-K (R=4)
    (64, 256, 512, 2, 2): (2, 16, 256, 256, 2),  # c12: inline quant
    (1024, 2048, 4096, 4, 4): (0, 128, 128, 256, 2),  # c13
    (2048, 4096, 4096, 16, 16): (6, 128, 256, 256, 3),  # c14: All-N Stream-K (R=4)
    (1009, 1024, 1024, 4, 4): (0, 128, 128, 256, 3),  # c15
    (512, 1040, 1024, 4, 4): (0, 128, 128, 128, 3),  # c16
    (512, 1024, 1056, 4, 4): (0, 128, 128, 128, 3),  # c17
    (512, 1024, 1024, 4, 4): (0, 128, 128, 128, 3),  # c18
    (1024, 512, 2048, 8, 8): (0, 128, 128, 128, 2),  # c19
    (1024, 4096, 4096, 8, 8): (5, 128, 256, 256, 3),  # c20: All-N DP
}

# pass2 overrides for var=0/3: (M, K, N) -> (BR, BH, num_warps, grid_cap)
_P2_TABLE = {
    (128, 7168, 4096): (8, 256, 4, 112),  # c1 c7
    (256, 7168, 4096): (8, 256, 4, 112),  # c2
    (1024, 7168, 4096): (32, 256, 4, 112),  # c3
    (512, 7168, 4096): (16, 256, 4, 112),  # c6 c8
    (1024, 3584, 2816): (32, 128, 4, 112),  # c10
    (2048, 4096, 4096): (16, 256, 4, 112),  # c14
    (1024, 4096, 4096): (32, 256, 4, 112),  # c20
    (1009, 1024, 1024): (32, 512, 4, 112),  # c15
    (512, 1024, 1024): (16, 512, 4, 112),  # c18
    (512, 1040, 1024): (16, 512, 4, 112),  # c16
    (512, 1024, 1056): (16, 512, 4, 112),  # c17
    (1024, 512, 2048): (8, 1024, 8, 112),  # c19
    (32, 4096, 10240): (4, 512, 8, 112),  # c9
    (256, 4096, 4096): (8, 2048, 8, 112),  # c11
    (2048, 7168, 4096): (16, 256, 4, 112),  # c4
    (4096, 7168, 4096): (16, 256, 4, 112),  # c5
}


def _get_cores():
    global _AICORE, _VECORE
    if _AICORE is None:
        try:
            import triton.runtime.driver as driver

            d = driver.active.get_current_device()
            props = driver.active.utils.get_device_properties(d)
            _AICORE = int(props.get("num_aicore", 20))
            _VECORE = int(props.get("num_vectorcore", _AICORE * 2))
        except Exception:
            _AICORE = 20
            _VECORE = 40
    return _AICORE, _VECORE


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _pick_config(max_m: int, K: int, N: int, H: int, E_eff: int, aicore: int, key=None):
    if key is not None and key in _CONFIG_TABLE:
        ent = _CONFIG_TABLE[key]
        var, BM, BN, BK, ns = ent[0], ent[1], ent[2], ent[3], ent[4]
        T_N = triton.cdiv(N, BN) if var in (5, 6) else triton.cdiv(H, BN)
        if var == 2 and T_N != 1:
            var = 0
        if var == 7 and (K % (2 * BK) != 0 or (H & (H - 1)) != 0 or H > 2048):
            var = 3
        return var, BM, BN, BK, ns, T_N, (ent[5] if len(ent) > 5 else 0)

    # General heuristic for unseen shapes:
    # Use All-N (var=5/6) when per-expert rows >= 128, large K, 256-aligned N & K, and H <= 2048
    if max_m >= 128 and K >= 3584 and N % 256 == 0 and K % 256 == 0 and H <= 2048:
        BM, BN, BK = 128, 256, 256
        T_N = N // BN
        est_tiles = triton.cdiv(max_m, BM) * T_N * E_eff
        rem = est_tiles % aicore
        var = 6 if (0 < rem <= 10) else 5
        return var, BM, BN, BK, 3, T_N, 0

    if max_m <= 16:
        BM = 16
    elif max_m <= 32:
        BM = 32
    elif max_m <= 64:
        BM = 64
    else:
        BM = 128
    BN = 128
    if K >= 2048 and H % 256 == 0:
        BN = 256
    T_N = triton.cdiv(H, BN)
    while BM > 16 and triton.cdiv(max_m, BM) * T_N * E_eff < aicore:
        BM //= 2
    if K % 256 == 0:
        BK = 256
    else:
        BK = 128
    return 0, BM, BN, BK, 2, T_N, 0


def _build_streamk_schedule(
    total_tiles,
    aicore,
    K,
    BK,
    e_c,
    tile_lo,
    row_lo_l,
    row_hi_l,
    mte_l,
    e_orig_l,
    T_N,
    BM,
    BN,
    bm_fast,
    device,
):
    w_full = total_tiles // aicore
    R = total_tiles - w_full * aicore
    full_tiles = w_full * aicore
    NK = K // BK
    seg_meta_list = [-1, 0, 0, 0] * (aicore * 2)
    has_seg2 = False

    tot_tk = R * NK
    base = tot_tk // aicore
    rem = tot_tk % aicore
    core_segs = []
    for pid in range(aicore):
        g_lo = pid * base + min(pid, rem)
        g_hi = g_lo + base + (1 if pid < rem else 0)
        segs = []
        if g_lo < g_hi:
            t0 = g_lo // NK
            k0_lo = g_lo - t0 * NK
            k0_hi = min(NK, g_hi - t0 * NK)
            segs.append((t0, k0_lo, k0_hi))
            if g_hi > (t0 + 1) * NK:
                t1 = t0 + 1
                k1_lo = 0
                k1_hi = g_hi - t1 * NK
                segs.append((t1, k1_lo, k1_hi))
                has_seg2 = True
        core_segs.append(segs)

    slot_cur = 0
    tile_slot_range = []
    seg_to_slot = {}
    for t in range(R):
        s_lo = slot_cur
        for pid in range(aicore):
            for seg_i, (tt, _klo, _khi) in enumerate(core_segs[pid]):
                if tt == t:
                    seg_to_slot[(pid, seg_i)] = slot_cur
                    slot_cur += 1
        tile_slot_range.append((s_lo, slot_cur))
    num_slots = slot_cur

    for pid in range(aicore):
        for seg_i, (tt, klo, khi) in enumerate(core_segs[pid]):
            off = (pid * 2 + seg_i) * 4
            seg_meta_list[off] = full_tiles + tt
            seg_meta_list[off + 1] = klo
            seg_meta_list[off + 2] = khi
            seg_meta_list[off + 3] = seg_to_slot[(pid, seg_i)]

    tail_info_list = []
    for t in range(R):
        tidx = full_tiles + t
        ei = 0
        for i in range(e_c - 1):
            if tidx >= tile_lo[i + 1]:
                ei += 1
        local = tidx - tile_lo[ei]
        if bm_fast:
            mte = mte_l[ei]
            bn = local // mte
            bm = local - bn * mte
        else:
            bm = local // T_N
            bn = local - bm * T_N
        m_start = row_lo_l[ei] + bm * BM
        row_hi = row_hi_l[ei]
        n_start = bn * BN
        s_lo, s_hi = tile_slot_range[t]
        tail_info_list.extend([m_start, row_hi, n_start, e_orig_l[ei], s_lo, s_hi])

    seg_meta = torch.tensor(seg_meta_list, dtype=torch.int32, device=device)
    tail_info = torch.tensor(tail_info_list, dtype=torch.int32, device=device)
    return full_tiles, R, num_slots, (2 if has_seg2 else 1), seg_meta, tail_info


def _launch_alln_p2(buf, y, ys, M, N, H, veccore):
    BR = 4
    HPAD = _next_pow2(H)
    grid2 = (min(triton.cdiv(M, BR), veccore),)
    even_m = M % BR == 0
    if H != HPAD and H > 512:
        H0 = HPAD // 2
        H1 = _next_pow2(H - H0)
        _gmsq_swiglu_quant_p2_split2_kernel[grid2](
            buf,
            y,
            ys,
            M,
            N,
            H,
            grid2[0],
            BR=BR,
            H0=H0,
            H1=H1,
            EVEN_M=even_m,
            num_warps=4,
        )
    else:
        _gmsq_swiglu_quant_p2_kernel[grid2](
            buf,
            y,
            ys,
            M,
            N,
            H,
            grid2[0],
            BR=BR,
            HPAD=HPAD,
            EVEN_M=even_m,
            EVEN_H=(H == HPAD),
            num_warps=4,
        )


def grouped_matmul_swiglu_quant(x, weight, weight_scale, x_scale, group_list):
    """Fused grouped int8 matmul + dequant + SwiGLU + per-token int8 quant.

    Args:
        x:            [M, K] int8 (may be non-contiguous)
        weight:       [E, K, N] int8
        weight_scale: [E, N] float32
        x_scale:      [M] float32
        group_list:   cumsum list of length E (python ints or tensor)
    Returns:
        y [M, N/2] int8, y_scale [M] float32
    """
    if not isinstance(group_list, (list, tuple)):
        group_list = group_list.cpu().tolist()
    ends = [int(v) for v in group_list]
    if not x.is_contiguous():
        x = x.contiguous()

    M, K = x.shape
    E, _, N = weight.shape
    H = N // 2

    aicore, veccore = _get_cores()

    y = torch.empty((M, H), dtype=torch.int8, device=x.device)
    ys = torch.empty((M,), dtype=torch.float32, device=x.device)

    cache_key = (tuple(ends), M, K, N, E, x.device)
    cfg = _META_CACHE.get(cache_key)
    if cfg is None:
        starts = [0] + ends[:-1]
        rows = [ends[i] - starts[i] for i in range(E)]
        max_m = max(rows) if rows else 0
        e_eff = sum(1 for r in rows if r > 0)
        var, BM, BN, BK, ns, T_N, p1w0 = _pick_config(
            max_m,
            K,
            N,
            H,
            e_eff,
            aicore,
            (M, K, N, E, e_eff),
        )
        w_deltas, wsd_deltas, tile_lo, row_lo_l, row_hi_l, mte_l, e_orig_l = (
            [],
            [],
            [0],
            [],
            [],
            [],
            [],
        )
        total_tiles = 0
        even_m = True
        for g in range(E):
            s, e = starts[g], ends[g]
            if s == e:
                continue
            if (e - s) % BM != 0:
                even_m = False
            w_deltas.append(g * K * N)
            wsd_deltas.append(g * N)
            mte = triton.cdiv(e - s, BM)
            mte_l.append(mte)
            e_orig_l.append(g)
            total_tiles += mte * T_N
            tile_lo.append(total_tiles)
            row_lo_l.append(s)
            row_hi_l.append(e)
        e_c = len(w_deltas)
        meta = torch.tensor(
            w_deltas + wsd_deltas + tile_lo + row_lo_l + row_hi_l + mte_l,
            dtype=torch.int64,
            device=x.device,
        )
        bm_fast = any(m > 1 for m in mte_l)

        extra = None
        if var in (6, 8):
            R = total_tiles % aicore
            if R == 0 or K % BK != 0 or total_tiles < aicore:
                var = 5 if var == 6 else 3
            else:
                extra = _build_streamk_schedule(
                    total_tiles,
                    aicore,
                    K,
                    BK,
                    e_c,
                    tile_lo,
                    row_lo_l,
                    row_hi_l,
                    mte_l,
                    e_orig_l,
                    T_N,
                    BM,
                    BN,
                    bm_fast,
                    x.device,
                )
        elif var == 7:
            row_e_list = []
            for g in range(E):
                s, e = starts[g], ends[g]
                if e > s:
                    row_e_list.extend([g] * (e - s))
            extra = torch.tensor(row_e_list, dtype=torch.int32, device=x.device)

        cfg = (
            var,
            BM,
            BN,
            BK,
            ns,
            T_N,
            e_c,
            meta,
            total_tiles,
            bm_fast,
            even_m,
            p1w0,
            extra,
        )
        _META_CACHE[cache_key] = cfg

    var, BM, BN, BK, ns, T_N, e_c, meta, total_tiles, bm_fast, even_m, p1w, extra = cfg
    if total_tiles == 0:
        return y, ys

    if var == 5:
        buf = torch.empty((M, N), dtype=torch.float32, device=x.device)
        nc = min(total_tiles, aicore)
        _gmsq_alln_p1_kernel[(nc,)](
            x,
            weight,
            weight_scale,
            x_scale,
            buf,
            meta,
            N,
            M,
            T_N,
            total_tiles,
            nc,
            K=K,
            BM=BM,
            BN=BN,
            BK=BK,
            E_C=e_c,
            EVEN_K=(K % BK == 0),
            EVEN_M=even_m,
            EVEN_N=(N % BN == 0),
            BM_FAST=bm_fast,
            num_stages=ns,
        )
        _launch_alln_p2(buf, y, ys, M, N, H, veccore)
        return y, ys

    if var == 6:
        full_tiles, R, num_slots, num_segs, seg_meta, tail_info = extra
        buf = torch.empty((M, N), dtype=torch.float32, device=x.device)
        part = torch.empty((num_slots, BM, BN), dtype=torch.int32, device=x.device)
        _gmsq_alln_streamk_p1_kernel[(aicore,)](
            x,
            weight,
            weight_scale,
            x_scale,
            buf,
            part,
            meta,
            seg_meta,
            N,
            M,
            T_N,
            full_tiles,
            aicore,
            K=K,
            BM=BM,
            BN=BN,
            BK=BK,
            E_C=e_c,
            EVEN_M=even_m,
            EVEN_N=(N % BN == 0),
            BM_FAST=bm_fast,
            NUM_SEGS=num_segs,
            num_stages=ns,
        )
        BR_RED = min(16, BM)
        grid_red = (min(R * (BM // BR_RED), veccore),)
        _gmsq_tail_reduce_kernel[grid_red](
            part,
            weight_scale,
            x_scale,
            buf,
            tail_info,
            N,
            R,
            grid_red[0],
            BM=BM,
            BN=BN,
            BR_RED=BR_RED,
            EVEN_M=even_m,
            EVEN_N=(N % BN == 0),
            num_warps=4,
        )
        _launch_alln_p2(buf, y, ys, M, N, H, veccore)
        return y, ys

    if var == 7:
        SK = 2
        K_CHUNK = K // SK
        sk_tiles = total_tiles * SK
        nc = min(sk_tiles, aicore)
        part_l = torch.empty((SK, M, H), dtype=torch.int32, device=x.device)
        part_r = torch.empty((SK, M, H), dtype=torch.int32, device=x.device)
        _gmsq_splitk_p1_kernel[(nc,)](
            x,
            weight,
            part_l,
            part_r,
            meta,
            N,
            H,
            M,
            T_N,
            total_tiles,
            sk_tiles,
            nc,
            K=K,
            K_CHUNK=K_CHUNK,
            SK=SK,
            BM=BM,
            BN=BN,
            BK=BK,
            E_C=e_c,
            EVEN_M=even_m,
            EVEN_N=(H % BN == 0),
            num_stages=ns,
        )
        BR_SK = 2
        grid2 = (min(triton.cdiv(M, BR_SK), veccore),)
        _gmsq_splitk_p2_kernel[grid2](
            part_l,
            part_r,
            weight_scale,
            x_scale,
            y,
            ys,
            extra,
            M,
            N,
            grid2[0],
            H=H,
            SK=SK,
            BR=BR_SK,
            EVEN_M=(M % BR_SK == 0),
            num_warps=4,
        )
        return y, ys

    if var == 8:
        full_tiles, R, num_slots, num_segs, seg_meta, tail_info = extra
        pmax = torch.empty((T_N, M), dtype=torch.float32, device=x.device)
        part_l = torch.empty((num_slots, BM, BN), dtype=torch.int32, device=x.device)
        part_r = torch.empty((num_slots, BM, BN), dtype=torch.int32, device=x.device)
        _gmsq_dual_streamk_p1_kernel[(aicore,)](
            x,
            weight,
            weight_scale,
            x_scale,
            y,
            pmax,
            part_l,
            part_r,
            meta,
            seg_meta,
            N,
            H,
            M,
            T_N,
            full_tiles,
            aicore,
            K=K,
            BM=BM,
            BN=BN,
            BK=BK,
            E_C=e_c,
            EVEN_M=even_m,
            EVEN_N=(H % BN == 0),
            BM_FAST=bm_fast,
            NUM_SEGS=num_segs,
            num_stages=ns,
        )
        BR_RED = min(16, BM)
        grid_red = (min(R * (BM // BR_RED), veccore),)
        _gmsq_dual_tail_reduce_kernel[grid_red](
            part_l,
            part_r,
            weight_scale,
            x_scale,
            y,
            pmax,
            tail_info,
            N,
            H,
            M,
            R,
            grid_red[0],
            BM=BM,
            BN=BN,
            BR_RED=BR_RED,
            EVEN_M=even_m,
            EVEN_N=(H % BN == 0),
            num_warps=4,
        )
        p2 = _P2_TABLE.get((M, K, N))
        if p2 is not None:
            BR, _, P2W, P2G = p2
            BH = BN
        else:
            BH = BN
            BR = max(4, min(32, 65536 // (BH * 4)))
            P2W, P2G = _P2_WARPS, veccore * 2
        TPAD = _next_pow2(T_N)
        grid2 = (min(triton.cdiv(M, BR), P2G),)
        _gmsq_pass2_kernel[grid2](
            y,
            pmax,
            y,
            ys,
            M,
            H,
            T_N,
            grid2[0],
            BR=BR,
            BH=BH,
            TPAD=TPAD,
            EVEN_M=(M % BR == 0),
            EVEN_H=(H % BH == 0),
            I8_IN=True,
            BN=BN,
            num_warps=P2W,
        )
        return y, ys

    # var in (0, 2, 3)
    act = torch.empty((M, H), dtype=torch.float32, device=x.device) if var == 0 else y
    pmax = (
        torch.empty((T_N, M), dtype=torch.float32, device=x.device) if var != 2 else ys
    )

    grid1 = (total_tiles,) if total_tiles <= 4 * aicore else (min(total_tiles, aicore),)
    _gmsq_pass1_kernel[grid1](
        x,
        weight,
        weight_scale,
        x_scale,
        act,
        pmax,
        y,
        ys,
        meta,
        N,
        H,
        M,
        T_N,
        total_tiles,
        grid1[0],
        K=K,
        BM=BM,
        BN=BN,
        BK=BK,
        E_C=e_c,
        EVEN_K=(K % BK == 0),
        EVEN_M=even_m,
        EVEN_N=(H % BN == 0),
        BM_FAST=bm_fast,
        INLINE_QUANT=(var == 2),
        STORE_I8=(var == 3),
        num_stages=ns,
        **({"num_warps": p1w} if p1w else {}),
    )

    if var != 2:
        p2 = _P2_TABLE.get((M, K, N))
        if p2 is not None:
            BR, BH, P2W, P2G = p2
            if var == 3:
                BH = BN
        elif var == 3:
            BH = BN
            BR = max(4, min(32, 65536 // (BH * 4)))
            P2W, P2G = _P2_WARPS, veccore * 2
        else:
            BH = min(_next_pow2(H), 2048)
            BR = max(4, min(16, 65536 // (BH * 4)))
            P2W, P2G = _P2_WARPS, veccore * 2
        TPAD = _next_pow2(T_N)
        num_rb = triton.cdiv(M, BR)
        grid2 = (min(num_rb, P2G),)
        _gmsq_pass2_kernel[grid2](
            act,
            pmax,
            y,
            ys,
            M,
            H,
            T_N,
            grid2[0],
            BR=BR,
            BH=BH,
            TPAD=TPAD,
            EVEN_M=(M % BR == 0),
            EVEN_H=(H % BH == 0),
            I8_IN=(var == 3),
            BN=BN,
            num_warps=P2W,
        )
    return y, ys
