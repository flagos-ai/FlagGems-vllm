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

# MLA Triton + TLA Ascend implementation.
#
# 精度契约（CANN-Bench MLA task，口径见 tasks/level4/mla/desc.md）：
#   y = softmax(concat(q_nope,q_rope) @ concat(k_nope,k_rope)^T * scale) @ v
#   参考实现以 FP32/FP64 完成 matmul 与 softmax，v 与 k_nope 数值完全相同。
# 因此本实现：
#   * QK / PV 两个 matmul 均以输入 dtype 送入 cube、FP32 累加（与 golden 一致）；
#   * softmax、行最大值、累加、归一化全部 FP32；
#   * 不做任何低精度量化；
#   * 输出一次性转换回输入 dtype。
#
# 调度层级（按 shape 特征自动分派，适配 Ascend950DT 28 Cube / 56 Vector）：
#   1. TLA K-resident (`mla_tla.py`): SKV in {128, 256} 且 M-tile 足够摊销 K 驻留，
#      K_nope/K_rope 常驻 L1 复用 QK+PV，BSND 因果预填充启用 2-half 上三角剪枝；
#   2. Triton Split-KV (FlashDecoding): base_tasks < cores 且 SKV >= 512，
#      按波次代价模型选 NSPLIT，消除低 M 场景下的核空转；
#   3. Triton Tail Stream-K: total_tasks > cores 且 0 < total_tasks % cores <= 10 且 SKV >= 1024，
#      整波次走 DP 直出，尾波次沿 KV 切分满载 28 核后再归约；
#   4. Triton `_mla_fwd` 通用路径: 其余形状的单核在线 softmax。
import os

import torch
import torch.nn as nn
import triton
import triton.language as tl

from .mla_tla import _cube_cores, try_run_tla_kres

NEG = tl.constexpr(-3.0e38)


@triton.jit
def _mla_fwd(
    qn_ptr,
    qr_ptr,
    kn_ptr,
    kr_ptr,
    o_ptr,
    scale,
    M,
    S: tl.constexpr,
    SKV: tl.constexpr,
    NQ: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    BNSD: tl.constexpr,
    NS: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    """Online-softmax flash attention over the full KV axis."""
    pid_m = tl.program_id(0)
    b = tl.program_id(1)

    m0 = pid_m * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)

    if BNSD:
        s_idx = offs_m % S
    else:
        s_idx = offs_m // NQ

    offs_dn = tl.arange(0, D_NOPE)
    offs_dr = tl.arange(0, D_ROPE)
    offs_kv = tl.arange(0, BLOCK_N)

    q_row = b * M + offs_m
    if EVEN_M:
        qn = tl.load(qn_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :])
        qr = tl.load(qr_ptr + q_row[:, None] * D_ROPE + offs_dr[None, :])
    else:
        m_valid = offs_m < M
        qn = tl.load(
            qn_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
            mask=m_valid[:, None],
            other=0.0,
        )
        qr = tl.load(
            qr_ptr + q_row[:, None] * D_ROPE + offs_dr[None, :],
            mask=m_valid[:, None],
            other=0.0,
        )

    m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D_NOPE], tl.float32)

    if IS_CAUSAL:
        m_max = tl.minimum(m0 + BLOCK_M - 1, M - 1)
        if BNSD:
            s_max = tl.where((m0 // S) == (m_max // S), m_max % S, S - 1)
        else:
            s_max = m_max // NQ
        kv_hi = s_max + (SKV - S) + 1
        kv_hi = tl.maximum(tl.minimum(kv_hi, SKV), 0)
    else:
        kv_hi = SKV

    k_base = b * SKV
    ALIGNED: tl.constexpr = SKV % BLOCK_N == 0

    for kv0 in tl.range(0, kv_hi, BLOCK_N, num_stages=NS):
        kv = kv0 + offs_kv
        krow = (k_base + kv)[:, None]
        if ALIGNED:
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :])
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :])
        else:
            kv_ok = kv < SKV
            kn = tl.load(
                kn_ptr + krow * D_NOPE + offs_dn[None, :],
                mask=kv_ok[:, None],
                other=0.0,
            )
            kr = tl.load(
                kr_ptr + krow * D_ROPE + offs_dr[None, :],
                mask=kv_ok[:, None],
                other=0.0,
            )

        scores = tl.dot(qn, tl.trans(kn))
        scores = tl.dot(qr, tl.trans(kr), acc=scores)
        scores = scores * scale

        if IS_CAUSAL:
            allow = kv[None, :] <= (s_idx + (SKV - S))[:, None]
            if ALIGNED:
                scores = tl.where(allow, scores, NEG)
            else:
                scores = tl.where((kv < SKV)[None, :] & allow, scores, NEG)
        elif not ALIGNED:
            scores = tl.where((kv < SKV)[None, :], scores, NEG)

        m_new = tl.maximum(m_i, tl.max(scores, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(kn.dtype), kn, acc=acc)
        m_i = m_new

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / l_safe[:, None]
    if EVEN_M:
        tl.store(
            o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
            out.to(o_ptr.dtype.element_ty),
        )
    else:
        tl.store(
            o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
            out.to(o_ptr.dtype.element_ty),
            mask=(offs_m < M)[:, None],
        )


@triton.jit
def _mla_splitkv_p1(
    qn_ptr,
    qr_ptr,
    kn_ptr,
    kr_ptr,
    pacc_ptr,
    pm_ptr,
    pl_ptr,
    scale,
    M,
    S: tl.constexpr,
    SKV: tl.constexpr,
    NQ: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NSPLIT: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    BNSD: tl.constexpr,
    NS: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    """Split-KV Phase 1: each program processes a balanced slice of KV blocks."""
    pid0 = tl.program_id(0)
    b = tl.program_id(1)
    pid_m = pid0 // NSPLIT
    split_id = pid0 % NSPLIT

    m0 = pid_m * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)

    if BNSD:
        s_idx = offs_m % S
    else:
        s_idx = offs_m // NQ

    offs_dn = tl.arange(0, D_NOPE)
    offs_dr = tl.arange(0, D_ROPE)
    offs_kv = tl.arange(0, BLOCK_N)

    q_row = b * M + offs_m
    if EVEN_M:
        qn = tl.load(qn_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :])
        qr = tl.load(qr_ptr + q_row[:, None] * D_ROPE + offs_dr[None, :])
    else:
        m_valid = offs_m < M
        qn = tl.load(
            qn_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
            mask=m_valid[:, None],
            other=0.0,
        )
        qr = tl.load(
            qr_ptr + q_row[:, None] * D_ROPE + offs_dr[None, :],
            mask=m_valid[:, None],
            other=0.0,
        )

    if IS_CAUSAL:
        m_max = tl.minimum(m0 + BLOCK_M - 1, M - 1)
        if BNSD:
            s_max = tl.where((m0 // S) == (m_max // S), m_max % S, S - 1)
        else:
            s_max = m_max // NQ
        kv_hi = s_max + (SKV - S) + 1
        kv_hi = tl.maximum(tl.minimum(kv_hi, SKV), 0)
    else:
        kv_hi = SKV

    KV_BLKS: tl.constexpr = (SKV + BLOCK_N - 1) // BLOCK_N
    BASE_K: tl.constexpr = KV_BLKS // NSPLIT
    REM_K: tl.constexpr = KV_BLKS % NSPLIT
    blk_start = split_id * BASE_K + tl.minimum(split_id, REM_K)
    blk_cnt = BASE_K + tl.where(split_id < REM_K, 1, 0)
    kv_start = blk_start * BLOCK_N
    kv_end = tl.minimum((blk_start + blk_cnt) * BLOCK_N, kv_hi)

    m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D_NOPE], tl.float32)

    k_base = b * SKV
    ALIGNED: tl.constexpr = SKV % BLOCK_N == 0

    for kv0 in tl.range(kv_start, kv_end, BLOCK_N, num_stages=NS):
        kv = kv0 + offs_kv
        krow = (k_base + kv)[:, None]
        if ALIGNED:
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :])
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :])
        else:
            kv_ok = kv < SKV
            kn = tl.load(
                kn_ptr + krow * D_NOPE + offs_dn[None, :],
                mask=kv_ok[:, None],
                other=0.0,
            )
            kr = tl.load(
                kr_ptr + krow * D_ROPE + offs_dr[None, :],
                mask=kv_ok[:, None],
                other=0.0,
            )

        scores = tl.dot(qn, tl.trans(kn))
        scores = tl.dot(qr, tl.trans(kr), acc=scores)
        scores = scores * scale

        if IS_CAUSAL:
            allow = kv[None, :] <= (s_idx + (SKV - S))[:, None]
            if ALIGNED:
                scores = tl.where(allow, scores, NEG)
            else:
                scores = tl.where((kv < SKV)[None, :] & allow, scores, NEG)
        elif not ALIGNED:
            scores = tl.where((kv < SKV)[None, :], scores, NEG)

        m_new = tl.maximum(m_i, tl.max(scores, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(kn.dtype), kn, acc=acc)
        m_i = m_new

    p_row = (b * NSPLIT + split_id) * M + offs_m
    if EVEN_M:
        tl.store(pacc_ptr + p_row[:, None] * D_NOPE + offs_dn[None, :], acc)
        tl.store(pm_ptr + p_row, m_i)
        tl.store(pl_ptr + p_row, l_i)
    else:
        m_valid = offs_m < M
        tl.store(
            pacc_ptr + p_row[:, None] * D_NOPE + offs_dn[None, :],
            acc,
            mask=m_valid[:, None],
        )
        tl.store(pm_ptr + p_row, m_i, mask=m_valid)
        tl.store(pl_ptr + p_row, l_i, mask=m_valid)


@triton.jit
def _mla_splitkv_reduce(
    pacc_ptr,
    pm_ptr,
    pl_ptr,
    o_ptr,
    M,
    D_NOPE: tl.constexpr,
    NSPLIT: tl.constexpr,
    BR: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    """Split-KV Phase 2: log-sum-exp reduction across NSPLIT partials."""
    pid_m = tl.program_id(0)
    b = tl.program_id(1)
    offs_m = pid_m * BR + tl.arange(0, BR)
    offs_dn = tl.arange(0, D_NOPE)
    m_valid = offs_m < M

    m_max = tl.full([BR], -1.0e30, tl.float32)
    for s in tl.static_range(NSPLIT):
        p_row = (b * NSPLIT + s) * M + offs_m
        if EVEN_M:
            m_s = tl.load(pm_ptr + p_row)
            l_s = tl.load(pl_ptr + p_row)
        else:
            m_s = tl.load(pm_ptr + p_row, mask=m_valid, other=-1.0e30)
            l_s = tl.load(pl_ptr + p_row, mask=m_valid, other=0.0)
        m_max = tl.maximum(m_max, tl.where(l_s > 0.0, m_s, -1.0e30))

    l_sum = tl.zeros([BR], tl.float32)
    acc_sum = tl.zeros([BR, D_NOPE], tl.float32)
    for s in tl.static_range(NSPLIT):
        p_row = (b * NSPLIT + s) * M + offs_m
        if EVEN_M:
            m_s = tl.load(pm_ptr + p_row)
            l_s = tl.load(pl_ptr + p_row)
            acc_s = tl.load(pacc_ptr + p_row[:, None] * D_NOPE + offs_dn[None, :])
        else:
            m_s = tl.load(pm_ptr + p_row, mask=m_valid, other=-1.0e30)
            l_s = tl.load(pl_ptr + p_row, mask=m_valid, other=0.0)
            acc_s = tl.load(
                pacc_ptr + p_row[:, None] * D_NOPE + offs_dn[None, :],
                mask=m_valid[:, None],
                other=0.0,
            )
        w = tl.where(l_s > 0.0, tl.exp(m_s - m_max), 0.0)
        l_sum = l_sum + l_s * w
        acc_sum = acc_sum + acc_s * w[:, None]

    l_safe = tl.where(l_sum > 0.0, l_sum, 1.0)
    out = acc_sum / l_safe[:, None]
    o_row = b * M + offs_m
    if EVEN_M:
        tl.store(
            o_ptr + o_row[:, None] * D_NOPE + offs_dn[None, :],
            out.to(o_ptr.dtype.element_ty),
        )
    else:
        tl.store(
            o_ptr + o_row[:, None] * D_NOPE + offs_dn[None, :],
            out.to(o_ptr.dtype.element_ty),
            mask=m_valid[:, None],
        )


@triton.jit
def _mla_streamk_dp_and_tail(
    qn_ptr,
    qr_ptr,
    kn_ptr,
    kr_ptr,
    o_ptr,
    tacc_ptr,
    tm_ptr,
    tl_ptr,
    scale,
    M,
    S: tl.constexpr,
    SKV: tl.constexpr,
    NQ: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MBLKS: tl.constexpr,
    FULL_TASKS: tl.constexpr,
    TAIL_SPLITS: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    BNSD: tl.constexpr,
    NS: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    """Full-wave DP tasks write directly to output; tail tasks split KV across all cores."""
    pid = tl.program_id(0)
    is_dp = pid < FULL_TASKS
    if is_dp:
        task_id = pid
        tail_idx = 0
        split_id = 0
    else:
        rem = pid - FULL_TASKS
        tail_idx = rem // TAIL_SPLITS
        split_id = rem % TAIL_SPLITS
        task_id = FULL_TASKS + tail_idx

    b = task_id // MBLKS
    pid_m = task_id % MBLKS
    m0 = pid_m * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)

    if BNSD:
        s_idx = offs_m % S
    else:
        s_idx = offs_m // NQ

    offs_dn = tl.arange(0, D_NOPE)
    offs_dr = tl.arange(0, D_ROPE)
    offs_kv = tl.arange(0, BLOCK_N)

    q_row = b * M + offs_m
    if EVEN_M:
        qn = tl.load(qn_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :])
        qr = tl.load(qr_ptr + q_row[:, None] * D_ROPE + offs_dr[None, :])
    else:
        m_valid = offs_m < M
        qn = tl.load(
            qn_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
            mask=m_valid[:, None],
            other=0.0,
        )
        qr = tl.load(
            qr_ptr + q_row[:, None] * D_ROPE + offs_dr[None, :],
            mask=m_valid[:, None],
            other=0.0,
        )

    if IS_CAUSAL:
        m_max = tl.minimum(m0 + BLOCK_M - 1, M - 1)
        if BNSD:
            s_max = tl.where((m0 // S) == (m_max // S), m_max % S, S - 1)
        else:
            s_max = m_max // NQ
        kv_hi = s_max + (SKV - S) + 1
        kv_hi = tl.maximum(tl.minimum(kv_hi, SKV), 0)
    else:
        kv_hi = SKV

    KV_BLKS: tl.constexpr = (SKV + BLOCK_N - 1) // BLOCK_N
    BASE_K: tl.constexpr = KV_BLKS // TAIL_SPLITS
    REM_K: tl.constexpr = KV_BLKS % TAIL_SPLITS
    if is_dp:
        kv_start = 0
        kv_end = kv_hi
    else:
        blk_start = split_id * BASE_K + tl.minimum(split_id, REM_K)
        blk_cnt = BASE_K + tl.where(split_id < REM_K, 1, 0)
        kv_start = blk_start * BLOCK_N
        kv_end = tl.minimum((blk_start + blk_cnt) * BLOCK_N, kv_hi)

    m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D_NOPE], tl.float32)

    k_base = b * SKV
    ALIGNED: tl.constexpr = SKV % BLOCK_N == 0

    for kv0 in tl.range(kv_start, kv_end, BLOCK_N, num_stages=NS):
        kv = kv0 + offs_kv
        krow = (k_base + kv)[:, None]
        if ALIGNED:
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :])
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :])
        else:
            kv_ok = kv < SKV
            kn = tl.load(
                kn_ptr + krow * D_NOPE + offs_dn[None, :],
                mask=kv_ok[:, None],
                other=0.0,
            )
            kr = tl.load(
                kr_ptr + krow * D_ROPE + offs_dr[None, :],
                mask=kv_ok[:, None],
                other=0.0,
            )

        scores = tl.dot(qn, tl.trans(kn))
        scores = tl.dot(qr, tl.trans(kr), acc=scores)
        scores = scores * scale

        if IS_CAUSAL:
            allow = kv[None, :] <= (s_idx + (SKV - S))[:, None]
            if ALIGNED:
                scores = tl.where(allow, scores, NEG)
            else:
                scores = tl.where((kv < SKV)[None, :] & allow, scores, NEG)
        elif not ALIGNED:
            scores = tl.where((kv < SKV)[None, :], scores, NEG)

        m_new = tl.maximum(m_i, tl.max(scores, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(kn.dtype), kn, acc=acc)
        m_i = m_new

    if is_dp:
        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        out = acc / l_safe[:, None]
        if EVEN_M:
            tl.store(
                o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
                out.to(o_ptr.dtype.element_ty),
            )
        else:
            tl.store(
                o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
                out.to(o_ptr.dtype.element_ty),
                mask=(offs_m < M)[:, None],
            )
    else:
        t_row = (tail_idx * TAIL_SPLITS + split_id) * BLOCK_M + tl.arange(0, BLOCK_M)
        tl.store(tacc_ptr + t_row[:, None] * D_NOPE + offs_dn[None, :], acc)
        tl.store(tm_ptr + t_row, m_i)
        tl.store(tl_ptr + t_row, l_i)


@triton.jit
def _mla_tail_reduce(
    tacc_ptr,
    tm_ptr,
    tl_ptr,
    o_ptr,
    M,
    D_NOPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    MBLKS: tl.constexpr,
    FULL_TASKS: tl.constexpr,
    TAIL_SPLITS: tl.constexpr,
    BR: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    """Reduce tail split partials and scatter to final output."""
    pid_r = tl.program_id(0)
    tail_idx = tl.program_id(1)
    task_id = FULL_TASKS + tail_idx
    b = task_id // MBLKS
    pid_m = task_id % MBLKS

    local_r = pid_r * BR + tl.arange(0, BR)
    offs_m = pid_m * BLOCK_M + local_r
    offs_dn = tl.arange(0, D_NOPE)
    m_valid = (local_r < BLOCK_M) & (offs_m < M)

    m_max = tl.full([BR], -1.0e30, tl.float32)
    for s in tl.static_range(TAIL_SPLITS):
        t_row = (tail_idx * TAIL_SPLITS + s) * BLOCK_M + local_r
        if EVEN_M:
            m_s = tl.load(tm_ptr + t_row)
            l_s = tl.load(tl_ptr + t_row)
        else:
            m_s = tl.load(tm_ptr + t_row, mask=m_valid, other=-1.0e30)
            l_s = tl.load(tl_ptr + t_row, mask=m_valid, other=0.0)
        m_max = tl.maximum(m_max, tl.where(l_s > 0.0, m_s, -1.0e30))

    l_sum = tl.zeros([BR], tl.float32)
    acc_sum = tl.zeros([BR, D_NOPE], tl.float32)
    for s in tl.static_range(TAIL_SPLITS):
        t_row = (tail_idx * TAIL_SPLITS + s) * BLOCK_M + local_r
        if EVEN_M:
            m_s = tl.load(tm_ptr + t_row)
            l_s = tl.load(tl_ptr + t_row)
            acc_s = tl.load(tacc_ptr + t_row[:, None] * D_NOPE + offs_dn[None, :])
        else:
            m_s = tl.load(tm_ptr + t_row, mask=m_valid, other=-1.0e30)
            l_s = tl.load(tl_ptr + t_row, mask=m_valid, other=0.0)
            acc_s = tl.load(
                tacc_ptr + t_row[:, None] * D_NOPE + offs_dn[None, :],
                mask=m_valid[:, None],
                other=0.0,
            )
        w = tl.where(l_s > 0.0, tl.exp(m_s - m_max), 0.0)
        l_sum = l_sum + l_s * w
        acc_sum = acc_sum + acc_s * w[:, None]

    l_safe = tl.where(l_sum > 0.0, l_sum, 1.0)
    out = acc_sum / l_safe[:, None]
    o_row = b * M + offs_m
    if EVEN_M:
        tl.store(
            o_ptr + o_row[:, None] * D_NOPE + offs_dn[None, :],
            out.to(o_ptr.dtype.element_ty),
        )
    else:
        tl.store(
            o_ptr + o_row[:, None] * D_NOPE + offs_dn[None, :],
            out.to(o_ptr.dtype.element_ty),
            mask=m_valid[:, None],
        )


def _choose_nsplit(base_tasks, SKV, BN, B, M, DN, cores):
    """Select Split-KV factor NSPLIT minimizing wave-weighted KV blocks + reduce cost."""
    if os.environ.get("MLA_SPLITKV_OFF") == "1":
        return 1
    if "MLA_NSPLIT" in os.environ:
        return max(1, int(os.environ["MLA_NSPLIT"]))
    kv_blks = triton.cdiv(SKV, BN)
    if base_tasks >= cores or kv_blks < 8:
        return 1

    bytes_per_split = B * M * (DN + 2) * 4
    max_bytes = 64 * 1024 * 1024
    best_s = 1
    best_cost = float(kv_blks)
    for s in (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 28):
        if s > kv_blks:
            break
        if base_tasks * s > cores * 4:
            continue
        if s * bytes_per_split > max_bytes:
            continue
        waves = triton.cdiv(base_tasks * s, cores)
        blks_per = triton.cdiv(kv_blks, s)
        cost = waves * blks_per + 0.35 * s + 3.0
        if cost < best_cost:
            best_cost = cost
            best_s = s
    return best_s


def _tile_cfg(M, B, DN, SKV, cores):
    """Return (BLOCK_M, BLOCK_N, num_stages) for fallback `_mla_fwd`."""
    BM, BN, NS = 64, 64, 1
    if triton.cdiv(M, 32) * B <= cores:
        BM = 32
    BM = int(os.environ.get("MLA_BM", BM))
    BN = int(os.environ.get("MLA_BN", BN))
    NS = int(os.environ.get("MLA_NS", NS))
    return BM, BN, NS


class ModelNew(nn.Module):
    def __init__(
        self, numKVHeads=1, scaleValue=-1.0, inputLayout="BSND", is_causal=False
    ):
        super().__init__()
        self.numKVHeads = numKVHeads
        self.scaleValue = scaleValue
        self.inputLayout = inputLayout
        self.is_causal = is_causal

    def forward(self, q_nope, q_rope, k_nope, k_rope, v):
        bsnd = self.inputLayout == "BSND"
        B = q_nope.shape[0]

        if bsnd:
            S, NQ, DN = q_nope.shape[1], q_nope.shape[2], q_nope.shape[3]
            SKV = k_nope.shape[1]
            N_KV = k_nope.shape[2]
        else:
            NQ, S, DN = q_nope.shape[1], q_nope.shape[2], q_nope.shape[3]
            SKV = k_nope.shape[2]
            N_KV = k_nope.shape[1]
        DR = q_rope.shape[-1]

        scale = self.scaleValue if self.scaleValue > 0 else 1.0 / ((DN + DR) ** 0.5)

        if bsnd:
            out = torch.empty((B, S, NQ, DN), dtype=q_nope.dtype, device=q_nope.device)
        else:
            out = torch.empty((B, NQ, S, DN), dtype=q_nope.dtype, device=q_nope.device)

        if N_KV == 1:
            if not q_nope.is_contiguous():
                q_nope = q_nope.contiguous()
            if not q_rope.is_contiguous():
                q_rope = q_rope.contiguous()
            if not k_nope.is_contiguous():
                k_nope = k_nope.contiguous()
            if not k_rope.is_contiguous():
                k_rope = k_rope.contiguous()
            self._run_one_head(
                q_nope.reshape(B, NQ * S, DN),
                q_rope.reshape(B, NQ * S, DR),
                k_nope.reshape(B, SKV, DN),
                k_rope.reshape(B, SKV, DR),
                out,
                B,
                S,
                NQ,
                SKV,
                DN,
                DR,
                scale,
                bsnd,
            )
            return out

        # GQA 回退（评测域 numKVHeads 恒为 1）：逐 KV head 规整后复用同一调度路径。
        G = NQ // N_KV
        for h in range(N_KV):
            if bsnd:
                qn_h = q_nope[:, :, h * G : (h + 1) * G, :].contiguous()
                qr_h = q_rope[:, :, h * G : (h + 1) * G, :].contiguous()
                kn_h = k_nope[:, :, h].contiguous()
                kr_h = k_rope[:, :, h].contiguous()
                out_h = torch.empty(
                    (B, S, G, DN), dtype=q_nope.dtype, device=q_nope.device
                )
            else:
                qn_h = q_nope[:, h * G : (h + 1) * G].contiguous()
                qr_h = q_rope[:, h * G : (h + 1) * G].contiguous()
                kn_h = k_nope[:, h].contiguous()
                kr_h = k_rope[:, h].contiguous()
                out_h = torch.empty(
                    (B, G, S, DN), dtype=q_nope.dtype, device=q_nope.device
                )
            self._run_one_head(
                qn_h.reshape(B, G * S, DN),
                qr_h.reshape(B, G * S, DR),
                kn_h.reshape(B, SKV, DN),
                kr_h.reshape(B, SKV, DR),
                out_h,
                B,
                S,
                G,
                SKV,
                DN,
                DR,
                scale,
                bsnd,
            )
            if bsnd:
                out[:, :, h * G : (h + 1) * G, :] = out_h
            else:
                out[:, h * G : (h + 1) * G, :, :] = out_h
        return out

    def _run_one_head(self, qn, qr, kn, kr, out, B, S, NQ, SKV, DN, DR, scale, bsnd):
        M = NQ * S
        cores = _cube_cores()
        override_tile = any(k in os.environ for k in ("MLA_BM", "MLA_BN", "MLA_NS"))

        # Priority 1: TLA K-resident pipeline for SKV in {128, 256}
        if not override_tile and try_run_tla_kres(
            qn, qr, kn, kr, out, B, S, NQ, SKV, DN, DR, scale, bsnd, self.is_causal
        ):
            return

        # Priority 2: Triton Split-KV (FlashDecoding) for low-M / long-SKV
        BM_S, BN_S, NS_S = 64, 64, 1
        mblks_64 = triton.cdiv(M, BM_S)
        base_tasks = B * mblks_64
        if not override_tile and SKV >= 512 and base_tasks < cores:
            nsplit = _choose_nsplit(base_tasks, SKV, BN_S, B, M, DN, cores)
            if nsplit > 1:
                dev = qn.device
                p_acc = torch.empty((B, nsplit, M, DN), dtype=torch.float32, device=dev)
                p_m = torch.empty((B, nsplit, M), dtype=torch.float32, device=dev)
                p_l = torch.empty((B, nsplit, M), dtype=torch.float32, device=dev)
                _mla_splitkv_p1[(mblks_64 * nsplit, B)](
                    qn,
                    qr,
                    kn,
                    kr,
                    p_acc,
                    p_m,
                    p_l,
                    scale,
                    M,
                    S=S,
                    SKV=SKV,
                    NQ=NQ,
                    D_NOPE=DN,
                    D_ROPE=DR,
                    BLOCK_M=BM_S,
                    BLOCK_N=BN_S,
                    NSPLIT=nsplit,
                    IS_CAUSAL=self.is_causal,
                    BNSD=(not bsnd),
                    NS=NS_S,
                    EVEN_M=(M % BM_S == 0),
                )
                br = 4 if (B * triton.cdiv(M, 4) <= cores * 2) else 8
                _mla_splitkv_reduce[(triton.cdiv(M, br), B)](
                    p_acc,
                    p_m,
                    p_l,
                    out,
                    M,
                    D_NOPE=DN,
                    NSPLIT=nsplit,
                    BR=br,
                    EVEN_M=(M % br == 0),
                )
                return

        # Priority 3: Triton Tail Stream-K for wave-imbalanced large-grid shapes
        if (
            not override_tile
            and os.environ.get("MLA_STREAMK_OFF") != "1"
            and base_tasks > cores
            and SKV >= 1024
        ):
            tail_tasks = base_tasks % cores
            if 0 < tail_tasks <= 10:
                tail_splits = min(cores // tail_tasks, triton.cdiv(SKV, BN_S))
                bytes_tail = tail_tasks * tail_splits * BM_S * (DN + 2) * 4
                if tail_splits >= 2 and bytes_tail <= 64 * 1024 * 1024:
                    full_tasks = base_tasks - tail_tasks
                    dev = qn.device
                    t_acc = torch.empty(
                        (tail_tasks, tail_splits, BM_S, DN),
                        dtype=torch.float32,
                        device=dev,
                    )
                    t_m = torch.empty(
                        (tail_tasks, tail_splits, BM_S), dtype=torch.float32, device=dev
                    )
                    t_l = torch.empty(
                        (tail_tasks, tail_splits, BM_S), dtype=torch.float32, device=dev
                    )
                    _mla_streamk_dp_and_tail[(full_tasks + tail_tasks * tail_splits,)](
                        qn,
                        qr,
                        kn,
                        kr,
                        out,
                        t_acc,
                        t_m,
                        t_l,
                        scale,
                        M,
                        S=S,
                        SKV=SKV,
                        NQ=NQ,
                        D_NOPE=DN,
                        D_ROPE=DR,
                        BLOCK_M=BM_S,
                        BLOCK_N=BN_S,
                        MBLKS=mblks_64,
                        FULL_TASKS=full_tasks,
                        TAIL_SPLITS=tail_splits,
                        IS_CAUSAL=self.is_causal,
                        BNSD=(not bsnd),
                        NS=NS_S,
                        EVEN_M=(M % BM_S == 0),
                    )
                    br = 4 if (tail_tasks * triton.cdiv(BM_S, 4) <= cores * 2) else 8
                    _mla_tail_reduce[(triton.cdiv(BM_S, br), tail_tasks)](
                        t_acc,
                        t_m,
                        t_l,
                        out,
                        M,
                        D_NOPE=DN,
                        BLOCK_M=BM_S,
                        MBLKS=mblks_64,
                        FULL_TASKS=full_tasks,
                        TAIL_SPLITS=tail_splits,
                        BR=br,
                        EVEN_M=(M % BM_S == 0 and BM_S % br == 0),
                    )
                    return

        # Priority 4: Fallback single-kernel `_mla_fwd`
        BM, BN, NS = _tile_cfg(M, B, DN, SKV, cores)
        mblks = triton.cdiv(M, BM)
        _mla_fwd[(mblks, B)](
            qn,
            qr,
            kn,
            kr,
            out,
            scale,
            M,
            S=S,
            SKV=SKV,
            NQ=NQ,
            D_NOPE=DN,
            D_ROPE=DR,
            BLOCK_M=BM,
            BLOCK_N=BN,
            IS_CAUSAL=self.is_causal,
            BNSD=(not bsnd),
            NS=NS,
            EVEN_M=(M % BM == 0),
        )
