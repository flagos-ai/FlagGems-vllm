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

"""Pure Triton/TLE BSND FlashAttention implementation for Ascend 910C.

100% pure Triton/TLE (zero custom C++ CANN primitives):
  - Decoupled Cube/Vector pipeline (BM=128, BN=256, BS=512, 3-slot ring buffer)
  - Tree-fold RowMax512 + V prefetch + prescaled Q BNSD pack
  - Supports bfloat16 and float16, non-causal and bottom-right causal masks,
    optional per-head learnable_sink, and optional FP32 logsumexp (lse) output.
"""

from __future__ import annotations

import math
from typing import Optional, Union

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl
from triton.experimental.tle.language.dsa.ascend import (
    PIPE,
    sub_vec_id,
    sync_block_set,
    sync_block_wait,
)

from flaggems_vllm.runtime.backend._ascend.ops.flash_attention_bsnd._utils import (
    validate_bsnd_inputs,
)


@triton.jit
def _max_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _tree_row_max_512(x, VM: tl.constexpr):
    """Tree-fold max along dim=1: 512 -> 256 -> 128 -> 64 -> 1."""
    x0 = tle.dsa.extract_slice(x, [0, 0], [VM, 256], [1, 1])
    x1 = tle.dsa.extract_slice(x, [0, 256], [VM, 256], [1, 1])
    m256 = _max_nan(x0, x1)
    y0 = tle.dsa.extract_slice(m256, [0, 0], [VM, 128], [1, 1])
    y1 = tle.dsa.extract_slice(m256, [0, 128], [VM, 128], [1, 1])
    m128 = _max_nan(y0, y1)
    z0 = tle.dsa.extract_slice(m128, [0, 0], [VM, 64], [1, 1])
    z1 = tle.dsa.extract_slice(m128, [0, 64], [VM, 64], [1, 1])
    m64 = _max_nan(z0, z1)
    return tl.reduce(m64, 1, _max_nan)


@triton.jit
def _pack_bsnd_to_bnsd_kernel(
    SRC,
    DST,
    SCALE,
    B,
    H: tl.constexpr,
    S,
    S_PAD,
    D: tl.constexpr,
    sSb,
    sSs,
    sSh,
    APPLY_SCALE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    NUM_CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    n_sb = tl.cdiv(S_PAD, BLOCK_S)
    total_tasks = B * H * n_sb
    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, D)

    for task in range(pid, total_tasks, NUM_CORES):
        sb = task % n_sb
        bh = task // n_sb
        h = bh % H
        b = bh // H

        s_idx = sb * BLOCK_S + offs_s
        mask = s_idx[:, None] < S
        src_ptrs = (
            SRC
            + b.to(tl.int64) * sSb
            + h.to(tl.int64) * sSh
            + s_idx[:, None].to(tl.int64) * sSs
            + offs_d[None, :]
        )
        x = tl.load(src_ptrs, mask=mask, other=0.0)
        if APPLY_SCALE:
            x = (x.to(tl.float32) * SCALE).to(DST.dtype.element_ty)

        dst_base = DST + (bh.to(tl.int64) * S_PAD + sb * BLOCK_S) * D
        dst_ptrs = dst_base + offs_s[:, None].to(tl.int64) * D + offs_d[None, :]
        tl.store(dst_ptrs, x, mask=s_idx[:, None] < S_PAD)


@triton.jit
def _cube_qk_stage(
    K_PACK,
    scratch,
    query_buf,
    key_buf_0,
    key_buf_1,
    bh_kv,
    begin,
    slot,
    SKV_PAD,
    BM: tl.constexpr,
    BS: tl.constexpr,
    D: tl.constexpr,
):
    q_t = tle.dsa.to_tensor(query_buf, writable=False)
    k_head_base = K_PACK + (bh_kv.to(tl.int64) * SKV_PAD + begin) * D
    for ck in tl.static_range(0, BS, 256):
        kptr_0 = tl.make_block_ptr(
            k_head_base + ck * D, (128, D), (D, 1), (0, 0), (128, D), (1, 0)
        )
        kptr_1 = tl.make_block_ptr(
            k_head_base + (ck + 128) * D, (128, D), (D, 1), (0, 0), (128, D), (1, 0)
        )
        tle.dsa.copy(kptr_0, key_buf_0, [128, D])
        tle.dsa.copy(kptr_1, key_buf_1, [128, D])
        k0 = tle.dsa.to_tensor(key_buf_0, writable=False)
        k1 = tle.dsa.to_tensor(key_buf_1, writable=False)
        qk0 = tl.dot(q_t, tl.trans(k0))
        qk1 = tl.dot(q_t, tl.trans(k1))
        soff = tl.arange(0, BM)[:, None] * BS + ck + tl.arange(0, 128)[None, :]
        tl.store(scratch + soff, qk0)
        tl.store(scratch + soff + 128, qk1)
    sync_block_set("cube", "vector", slot, PIPE.PIPE_FIX, PIPE.PIPE_S)


@triton.jit
def _cube_pv_after_prefetch(
    V_PACK,
    prob,
    pvwork,
    value_buf_0,
    value_buf_1,
    full_prob_buf,
    bh_kv,
    begin,
    prevslot,
    SKV_PAD,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BS: tl.constexpr,
    D: tl.constexpr,
):
    v_head_base = V_PACK + (bh_kv.to(tl.int64) * SKV_PAD + begin) * D
    vptr1 = tl.make_block_ptr(
        v_head_base + BN * D, (BN, D), (D, 1), (0, 0), (BN, D), (1, 0)
    )
    tle.dsa.copy(vptr1, value_buf_1, [BN, D])

    sync_block_wait("vector", "cube", 3 + prevslot, PIPE.PIPE_MTE3, PIPE.PIPE_S)

    pptr = tl.make_block_ptr(prob, (BM, BS), (BS, 1), (0, 0), (BM, BS), (1, 0))
    tle.dsa.copy(pptr, full_prob_buf, [BM, BS])
    all_p = tle.dsa.to_tensor(full_prob_buf, writable=False)

    p0 = tle.dsa.extract_slice(all_p, [0, 0], [BM, BN], [1, 1])
    v0 = tle.dsa.to_tensor(value_buf_0, writable=False)
    c_acc = tl.dot(p0, v0, tl.zeros((BM, D), tl.float32))

    p1 = tle.dsa.extract_slice(all_p, [0, BN], [BM, BN], [1, 1])
    v1 = tle.dsa.to_tensor(value_buf_1, writable=False)
    c_acc = tl.dot(p1, v1, c_acc)

    tl.store(pvwork + tl.arange(0, BM)[:, None] * D + tl.arange(0, D)[None, :], c_acc)
    sync_block_set("cube", "vector", 6 + prevslot, PIPE.PIPE_FIX, PIPE.PIPE_S)


@triton.jit
def _vec_softmax_stage(
    scratch,
    prob,
    state_buf,
    valid_cols,
    begin,
    q_base_sub,
    diag_shift,
    slot,
    vf,
    SCALE,
    BM: tl.constexpr,
    BS: tl.constexpr,
    VM: tl.constexpr,
    PRESCALED: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    sync_block_wait("cube", "vector", slot, PIPE.PIPE_FIX, PIPE.PIPE_S)
    cols = tl.arange(0, BS)[None, :]
    if IS_CAUSAL:
        all_valid = (valid_cols == BS) & (begin + BS <= q_base_sub + diag_shift + 1)
    else:
        all_valid = valid_cols == BS

    if all_valid:
        for vs in range(0, BM // 2, VM):
            offs = (vf + vs + tl.arange(0, VM))[:, None] * BS + cols
            score = tl.load(scratch + offs, volatile=True)
            if not PRESCALED:
                score = score * SCALE
            mv = tle.dsa.subview(state_buf, [0, vs], [1, VM], [1, 1])
            lv = tle.dsa.subview(state_buf, [1, vs], [1, VM], [1, 1])
            av = tle.dsa.subview(state_buf, [2 + slot, vs], [1, VM], [1, 1])
            old_m = tl.reshape(tle.dsa.to_tensor(mv, writable=False), (VM,))
            old_l = tl.reshape(tle.dsa.to_tensor(lv, writable=False), (VM,))

            row_m = _tree_row_max_512(score, VM)
            new_m = _max_nan(old_m, row_m)
            if HAS_SINK:
                safe_m = new_m
            else:
                safe_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            p = tl.exp(score - safe_m[:, None])
            alpha = tl.exp(old_m - safe_m)
            p_cast = p.to(prob.dtype.element_ty)
            local_sum = tl.sum(p, 1)
            tl.store(prob + offs, p_cast)
            new_l = old_l * alpha + local_sum

            tle.dsa.to_buffer(new_m[None, :], bind_buffer=mv)
            tle.dsa.to_buffer(new_l[None, :], bind_buffer=lv)
            tle.dsa.to_buffer(alpha[None, :], bind_buffer=av)
    else:
        col_mask = cols < valid_cols
        for vs in range(0, BM // 2, VM):
            offs = (vf + vs + tl.arange(0, VM))[:, None] * BS + cols
            score = tl.load(scratch + offs, volatile=True)
            if not PRESCALED:
                score = score * SCALE
            if IS_CAUSAL:
                q_rows = q_base_sub + vs + tl.arange(0, VM)
                row_mask = col_mask & ((begin + cols) <= (q_rows[:, None] + diag_shift))
                score = tl.where(row_mask, score, -float("inf"))
            else:
                score = tl.where(col_mask, score, -float("inf"))
            mv = tle.dsa.subview(state_buf, [0, vs], [1, VM], [1, 1])
            lv = tle.dsa.subview(state_buf, [1, vs], [1, VM], [1, 1])
            av = tle.dsa.subview(state_buf, [2 + slot, vs], [1, VM], [1, 1])
            old_m = tl.reshape(tle.dsa.to_tensor(mv, writable=False), (VM,))
            old_l = tl.reshape(tle.dsa.to_tensor(lv, writable=False), (VM,))

            row_m = _tree_row_max_512(score, VM)
            new_m = _max_nan(old_m, row_m)
            if HAS_SINK:
                safe_m = new_m
            else:
                safe_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            p = tl.exp(score - safe_m[:, None])
            alpha = tl.exp(old_m - safe_m)
            p_cast = p.to(prob.dtype.element_ty)
            local_sum = tl.sum(p, 1)
            tl.store(prob + offs, p_cast)
            new_l = old_l * alpha + local_sum

            tle.dsa.to_buffer(new_m[None, :], bind_buffer=mv)
            tle.dsa.to_buffer(new_l[None, :], bind_buffer=lv)
            tle.dsa.to_buffer(alpha[None, :], bind_buffer=av)

    sync_block_set("vector", "cube", 3 + slot, PIPE.PIPE_MTE3, PIPE.PIPE_S)


@triton.jit
def _vec_o_update_stage(
    pvwork,
    state_buf,
    acc_buf,
    prevslot,
    vf,
    BM: tl.constexpr,
    D: tl.constexpr,
    O_VM: tl.constexpr,
):
    sync_block_wait("cube", "vector", 6 + prevslot, PIPE.PIPE_FIX, PIPE.PIPE_S)
    offs_d = tl.arange(0, D)[None, :]
    for vs in range(0, BM // 2, O_VM):
        av = tle.dsa.subview(state_buf, [2 + prevslot, vs], [1, O_VM], [1, 1])
        acc_sv = tle.dsa.subview(acc_buf, [vs, 0], [O_VM, D], [1, 1])
        alpha = tl.reshape(tle.dsa.to_tensor(av, writable=False), (O_VM,))
        old_acc = tle.dsa.to_tensor(acc_sv, writable=False)
        pv = tl.load(
            pvwork + (vf + vs + tl.arange(0, O_VM))[:, None] * D + offs_d,
            volatile=True,
        )
        tle.dsa.to_buffer(old_acc * alpha[:, None] + pv, bind_buffer=acc_sv)
    sync_block_set("vector", "cube", 9 + prevslot, PIPE.PIPE_MTE2, PIPE.PIPE_S)


@triton.jit
def _vec_finish_bsnd(
    OUT,
    LSE,
    state_buf,
    acc_buf,
    b,
    h,
    qt,
    vf,
    Sq,
    sOb,
    sOs,
    sOh,
    Hq: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
    O_VM: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    offs_d = tl.arange(0, D)[None, :]
    out_bh = OUT + b.to(tl.int64) * sOb + h.to(tl.int64) * sOh
    for vs in range(0, BM // 2, O_VM):
        lv = tle.dsa.subview(state_buf, [1, vs], [1, O_VM], [1, 1])
        acc_sv = tle.dsa.subview(acc_buf, [vs, 0], [O_VM, D], [1, 1])
        l_vec = tl.reshape(tle.dsa.to_tensor(lv, writable=False), (O_VM,))
        acc = tle.dsa.to_tensor(acc_sv, writable=False)
        inv_l = tl.where(l_vec > 0.0, 1.0 / l_vec, 0.0)
        out_tile = (acc * inv_l[:, None]).to(OUT.dtype.element_ty)
        rows = qt * BM + vf + vs + tl.arange(0, O_VM)
        ptrs = out_bh + rows[:, None].to(tl.int64) * sOs + offs_d
        tl.store(ptrs, out_tile, mask=rows[:, None] < Sq)
        if WRITE_LSE:
            mv = tle.dsa.subview(state_buf, [0, vs], [1, O_VM], [1, 1])
            m_vec = tl.reshape(tle.dsa.to_tensor(mv, writable=False), (O_VM,))
            safe_l = tl.where(l_vec > 0.0, l_vec, 1.0)
            lse_vec = tl.where(l_vec > 0.0, m_vec + tl.log(safe_l), -float("inf"))
            lse_ptrs = (
                LSE + (b.to(tl.int64) * Hq + h.to(tl.int64)) * Sq + rows.to(tl.int64)
            )
            tl.store(lse_ptrs, lse_vec, mask=rows < Sq)


@triton.jit
def _fa_bsnd_pure_tle_kernel(
    Q_PACK,
    K_PACK,
    V_PACK,
    SINK,
    OUT,
    LSE,
    SCORES,
    PROBS,
    PVWORK,
    SCALE,
    B,
    Sq,
    Skv,
    SQ_PAD,
    SKV_PAD,
    sOb,
    sOs,
    sOh,
    Hq: tl.constexpr,
    Hkv: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BS: tl.constexpr,
    VM: tl.constexpr,
    O_VM: tl.constexpr,
    PRESCALED: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    GQA: tl.constexpr = Hq // Hkv
    diag_shift = Skv - Sq

    # L1 buffers: 32 + 32 + 32 + 64 + 64 + 128 = 352 KB / 512 KB
    query_buf = tle.dsa.alloc([BM, D], Q_PACK.dtype.element_ty, tle.dsa.ascend.L1)
    key_buf_0 = tle.dsa.alloc([128, D], K_PACK.dtype.element_ty, tle.dsa.ascend.L1)
    key_buf_1 = tle.dsa.alloc([128, D], K_PACK.dtype.element_ty, tle.dsa.ascend.L1)
    value_buf_0 = tle.dsa.alloc([BN, D], V_PACK.dtype.element_ty, tle.dsa.ascend.L1)
    value_buf_1 = tle.dsa.alloc([BN, D], V_PACK.dtype.element_ty, tle.dsa.ascend.L1)
    full_prob_buf = tle.dsa.alloc([BM, BS], PROBS.dtype.element_ty, tle.dsa.ascend.L1)

    state_buf = tle.dsa.alloc([5, BM // 2], tl.float32, tle.dsa.ascend.UB)
    acc_buf = tle.dsa.alloc([BM // 2, D], tl.float32, tle.dsa.ascend.UB)

    with tle.scope(core_mode="cube"):
        worker = tl.program_id(0)
        workers = tl.num_programs(0)
        n_qtiles = tl.cdiv(Sq, BM)
        total_tasks = B * Hq * n_qtiles
        full_stacks = tl.cdiv(Skv, BS)
        generation = 0

        for task in range(worker, total_tasks, workers):
            if IS_CAUSAL:
                wave = task // workers
                lane = task % workers
                k_fold = (wave // 2) * workers + lane
                t_map = tl.where((wave & 1) == 0, k_fold, total_tasks - 1 - k_fold)
                bh = t_map % (B * Hq)
                qt = t_map // (B * Hq)
            else:
                qt = task % n_qtiles
                bh = task // n_qtiles
            h = bh % Hq
            b = bh // Hq
            bh_kv = b * Hkv + (h // GQA)

            if IS_CAUSAL:
                q_max = tl.minimum((qt + 1) * BM - 1, Sq - 1)
                k_limit = tl.minimum(Skv, q_max + diag_shift + 1)
                stacks = tl.cdiv(tl.maximum(k_limit, 0), BS)
            else:
                stacks = full_stacks

            if stacks > 0:
                qptr = tl.make_block_ptr(
                    Q_PACK + (bh.to(tl.int64) * SQ_PAD + qt * BM) * D,
                    (BM, D),
                    (D, 1),
                    (0, 0),
                    (BM, D),
                    (1, 0),
                )
                tle.dsa.copy(qptr, query_buf, [BM, D])

                for step in range(0, stacks + 2):
                    if step >= 2:
                        v_pre_begin = (step - 2) * BS
                        vptr0 = tl.make_block_ptr(
                            V_PACK + (bh_kv.to(tl.int64) * SKV_PAD + v_pre_begin) * D,
                            (BN, D),
                            (D, 1),
                            (0, 0),
                            (BN, D),
                            (1, 0),
                        )
                        tle.dsa.copy(vptr0, value_buf_0, [BN, D])

                    if step < stacks:
                        slot = (generation + step) % 3
                        begin = step * BS
                        scratch = SCORES + (worker.to(tl.int64) * 3 + slot) * BM * BS
                        _cube_qk_stage(
                            K_PACK,
                            scratch,
                            query_buf,
                            key_buf_0,
                            key_buf_1,
                            bh_kv,
                            begin,
                            slot,
                            SKV_PAD,
                            BM,
                            BS,
                            D,
                        )

                    if step >= 2:
                        previous = step - 2
                        prevslot = (generation + previous) % 3
                        if generation + previous >= 3:
                            sync_block_wait(
                                "vector",
                                "cube",
                                9 + prevslot,
                                PIPE.PIPE_MTE2,
                                PIPE.PIPE_S,
                            )
                        begin = previous * BS
                        prob = PROBS + (worker.to(tl.int64) * 3 + prevslot) * BM * BS
                        pvwork = PVWORK + (worker.to(tl.int64) * 3 + prevslot) * BM * D
                        _cube_pv_after_prefetch(
                            V_PACK,
                            prob,
                            pvwork,
                            value_buf_0,
                            value_buf_1,
                            full_prob_buf,
                            bh_kv,
                            begin,
                            prevslot,
                            SKV_PAD,
                            BM,
                            BN,
                            BS,
                            D,
                        )
                generation += stacks

        drain_n = tl.minimum(generation, 3)
        for d_i in range(drain_n):
            slot = (generation - drain_n + d_i) % 3
            sync_block_wait("vector", "cube", 9 + slot, PIPE.PIPE_MTE2, PIPE.PIPE_S)

    with tle.scope(core_mode="vector"):
        worker = tl.program_id(0)
        workers = tl.num_programs(0)
        vf = sub_vec_id().to(tl.int32) * (BM // 2)
        n_qtiles = tl.cdiv(Sq, BM)
        total_tasks = B * Hq * n_qtiles
        full_stacks = tl.cdiv(Skv, BS)
        generation = 0

        for task in range(worker, total_tasks, workers):
            if IS_CAUSAL:
                wave = task // workers
                lane = task % workers
                k_fold = (wave // 2) * workers + lane
                t_map = tl.where((wave & 1) == 0, k_fold, total_tasks - 1 - k_fold)
                bh = t_map % (B * Hq)
                qt = t_map // (B * Hq)
            else:
                qt = task % n_qtiles
                bh = task // n_qtiles
            h = bh % Hq
            b = bh // Hq

            if IS_CAUSAL:
                q_max = tl.minimum((qt + 1) * BM - 1, Sq - 1)
                k_limit = tl.minimum(Skv, q_max + diag_shift + 1)
                stacks = tl.cdiv(tl.maximum(k_limit, 0), BS)
            else:
                stacks = full_stacks

            for vs in range(0, BM // 2, O_VM):
                acc_sv = tle.dsa.subview(acc_buf, [vs, 0], [O_VM, D], [1, 1])
                tle.dsa.to_buffer(tl.zeros((O_VM, D), tl.float32), bind_buffer=acc_sv)

            mv_all = tle.dsa.subview(state_buf, [0, 0], [1, BM // 2], [1, 1])
            lv_all = tle.dsa.subview(state_buf, [1, 0], [1, BM // 2], [1, 1])
            if HAS_SINK:
                s_val = tl.load(SINK + h).to(tl.float32)
                tle.dsa.to_buffer(
                    tl.full((1, BM // 2), s_val, tl.float32), bind_buffer=mv_all
                )
                tle.dsa.to_buffer(
                    tl.full((1, BM // 2), 1.0, tl.float32), bind_buffer=lv_all
                )
            else:
                tle.dsa.to_buffer(
                    tl.full((1, BM // 2), -float("inf"), tl.float32),
                    bind_buffer=mv_all,
                )
                tle.dsa.to_buffer(
                    tl.full((1, BM // 2), 0.0, tl.float32), bind_buffer=lv_all
                )

            if stacks > 0:
                q_base_sub = qt * BM + vf
                for step in range(0, stacks + 2):
                    if step < stacks:
                        slot = (generation + step) % 3
                        begin = step * BS
                        valid_cols = tl.minimum(BS, Skv - begin)
                        scratch = SCORES + (worker.to(tl.int64) * 3 + slot) * BM * BS
                        prob = PROBS + (worker.to(tl.int64) * 3 + slot) * BM * BS
                        _vec_softmax_stage(
                            scratch,
                            prob,
                            state_buf,
                            valid_cols,
                            begin,
                            q_base_sub,
                            diag_shift,
                            slot,
                            vf,
                            SCALE,
                            BM,
                            BS,
                            VM,
                            PRESCALED,
                            HAS_SINK,
                            IS_CAUSAL,
                        )
                    if step >= 2:
                        previous = step - 2
                        prevslot = (generation + previous) % 3
                        pvwork = PVWORK + (worker.to(tl.int64) * 3 + prevslot) * BM * D
                        _vec_o_update_stage(
                            pvwork, state_buf, acc_buf, prevslot, vf, BM, D, O_VM
                        )
                generation += stacks

            _vec_finish_bsnd(
                OUT,
                LSE,
                state_buf,
                acc_buf,
                b,
                h,
                qt,
                vf,
                Sq,
                sOb,
                sOs,
                sOh,
                Hq,
                BM,
                D,
                O_VM,
                WRITE_LSE,
            )


_WORKSPACE_CACHE: dict[tuple, tuple[torch.Tensor, ...]] = {}


def _get_workspaces(device, dtype, num_cores, bm, bs, d, b, hq, hkv, sq_pad, skv_pad):
    key = (str(device), dtype, num_cores, bm, bs, d)
    ws = _WORKSPACE_CACHE.get(key)
    if ws is None:
        scores = torch.empty((num_cores, 3, bm, bs), device=device, dtype=torch.float32)
        probs = torch.empty((num_cores, 3, bm, bs), device=device, dtype=dtype)
        pvwork = torch.empty((num_cores, 3, bm, d), device=device, dtype=torch.float32)
        ws = (scores, probs, pvwork)
        _WORKSPACE_CACHE[key] = ws

    pack_key = ("pack", str(device), dtype, b, hq, hkv, sq_pad, skv_pad, d)
    pk = _WORKSPACE_CACHE.get(pack_key)
    if pk is None:
        q_pack = torch.empty((b, hq, sq_pad, d), device=device, dtype=dtype)
        k_pack = torch.empty((b, hkv, skv_pad, d), device=device, dtype=dtype)
        v_pack = torch.empty((b, hkv, skv_pad, d), device=device, dtype=dtype)
        pk = (q_pack, k_pack, v_pack)
        _WORKSPACE_CACHE[pack_key] = pk
    return ws, pk


def flash_attention_bsnd_pure_tle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    learnable_sink: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    causal: bool = False,
    return_lse: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Run pure Triton/TLE BSND FlashAttention (supports bf16 & fp16)."""
    b, sq, skv, hq, hkv, d = validate_bsnd_inputs(q, k, v, learnable_sink)
    if scale is None:
        scale = 1.0 / math.sqrt(d)

    bm, bn, bs = 128, 256, 512
    num_cube, num_vec = 24, 48
    sq_pad = triton.cdiv(sq, bm) * bm
    skv_pad = triton.cdiv(skv, bs) * bs

    (scores, probs, pvwork), (q_pack, k_pack, v_pack) = _get_workspaces(
        q.device, q.dtype, num_cube, bm, bs, d, b, hq, hkv, sq_pad, skv_pad
    )
    _pack_bsnd_to_bnsd_kernel[(num_vec,)](
        q,
        q_pack,
        float(scale),
        b,
        hq,
        sq,
        sq_pad,
        d,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        APPLY_SCALE=True,
        BLOCK_S=64,
        NUM_CORES=num_vec,
    )
    _pack_bsnd_to_bnsd_kernel[(num_vec,)](
        k,
        k_pack,
        1.0,
        b,
        hkv,
        skv,
        skv_pad,
        d,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        APPLY_SCALE=False,
        BLOCK_S=64,
        NUM_CORES=num_vec,
    )
    _pack_bsnd_to_bnsd_kernel[(num_vec,)](
        v,
        v_pack,
        1.0,
        b,
        hkv,
        skv,
        skv_pad,
        d,
        v.stride(0),
        v.stride(1),
        v.stride(2),
        APPLY_SCALE=False,
        BLOCK_S=64,
        NUM_CORES=num_vec,
    )

    out = torch.empty((b, sq, hq, d), device=q.device, dtype=q.dtype)
    lse = (
        torch.empty((b, hq, sq), device=q.device, dtype=torch.float32)
        if return_lse
        else scores
    )
    has_sink = learnable_sink is not None
    sink_ptr = (
        learnable_sink.contiguous()
        if (has_sink and learnable_sink.stride(0) != 1)
        else (learnable_sink if has_sink else q)
    )

    _fa_bsnd_pure_tle_kernel[(num_cube,)](
        q_pack,
        k_pack,
        v_pack,
        sink_ptr,
        out,
        lse,
        scores,
        probs,
        pvwork,
        float(scale),
        b,
        sq,
        skv,
        sq_pad,
        skv_pad,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        Hq=hq,
        Hkv=hkv,
        D=d,
        BM=bm,
        BN=bn,
        BS=bs,
        VM=16,
        O_VM=32,
        PRESCALED=True,
        HAS_SINK=has_sink,
        IS_CAUSAL=causal,
        WRITE_LSE=return_lse,
        disable_auto_inject_block_sync=True,
        enable_fp_fusion=False,
        multibuffer=True,
        enable_reduce_sum_strength=True,
    )
    return (out, lse) if return_lse else out
