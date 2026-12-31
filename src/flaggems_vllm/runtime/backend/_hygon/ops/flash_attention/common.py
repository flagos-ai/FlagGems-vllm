# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl

from flaggems_vllm.runtime.flash_attention import online_softmax_step

ATTENTION_TUNING_KEY = [
    "TQ",
    "HQ",
    "HK",
    "D",
    "QS",
    "QH",
    "KP",
    "KS",
    "KH",
    "VP",
    "VS",
    "VH",
    "OS",
    "OH",
    "TS",
    "AS",
    "PAGE",
    "SCALE",
    "CAUSAL",
    "WL",
    "WR",
    "SOFTCAP",
    "PAGED",
    "HAS_ALIBI",
    "PACKED",
    "BD",
    "MAX_Q",
    "MAX_K",
    "BATCHES",
]


def kernel_arguments(
    q,
    k,
    v,
    out,
    lse,
    cuq,
    cuk,
    usedk,
    table,
    alibi,
    scale,
    causal,
    window,
    softcap,
    packed,
):
    paged = table is not None
    return (
        q,
        k,
        v,
        out,
        lse,
        cuq,
        cuk,
        usedk,
        table,
        alibi,
        q.shape[0],
        q.shape[1],
        k.shape[-2],
        q.shape[2],
        *q.stride()[:2],
        k.stride(0) if paged else 0,
        k.stride(-3),
        k.stride(-2),
        v.stride(0) if paged else 0,
        v.stride(-3),
        v.stride(-2),
        out.stride(-3),
        out.stride(-2),
        table.stride(0) if paged else 0,
        alibi.stride(0) if alibi is not None and alibi.ndim == 2 else 0,
        k.shape[1] if paged else 1,
        scale,
        causal,
        *window,
        softcap,
        paged,
        alibi is not None,
        packed,
    )


@triton.jit
def scan_attention(
    q,
    K,
    V,
    TABLE,
    ALIBI,
    dims,
    qi,
    qh,
    valid_q,
    batch,
    kh,
    kstart,
    klen,
    qlen,
    low,
    high,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
    D: tl.constexpr,
    KP: tl.constexpr,
    KS: tl.constexpr,
    KH: tl.constexpr,
    VP: tl.constexpr,
    VS: tl.constexpr,
    VH: tl.constexpr,
    TS: tl.constexpr,
    AS: tl.constexpr,
    PAGE: tl.constexpr,
    SCALE: tl.constexpr,
    SOFTCAP: tl.constexpr,
    CAUSAL: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    PAGED: tl.constexpr,
    HAS_ALIBI: tl.constexpr,
):
    m = tl.full((BM,), -float("inf"), tl.float32)
    row_sum = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, BD), tl.float32)
    if HAS_ALIBI:
        slope = tl.load(ALIBI + batch * AS + qh, valid_q, 0)
    for start in range(low, high, BN):
        cols = start + tl.arange(0, BN)
        if PAGED:
            page = tl.load(TABLE + batch * TS + cols // PAGE, cols < klen, 0)

            ko = page.to(tl.int64) * KP + (cols % PAGE) * KS
            vo = page.to(tl.int64) * VP + (cols % PAGE) * VS
        else:
            ko = (kstart + cols).to(tl.int64) * KS
            vo = (kstart + cols).to(tl.int64) * VS
        k = tl.load(
            K + ko[None, :] + kh * KH + dims[:, None],
            (cols[None, :] < klen) & (dims[:, None] < D),
            0,
        )
        scores = tl.dot(q, k) * SCALE
        if SOFTCAP > 0:
            z = scores / SOFTCAP
            scores = SOFTCAP * (2.0 / (1.0 + tl.exp(2.0 * -z)) - 1.0)
        pos = qi[:, None] + klen - qlen
        if HAS_ALIBI:
            scores -= slope[:, None] * tl.abs(pos - cols[None, :])
        mask = valid_q[:, None] & (cols[None, :] < klen)
        if CAUSAL:
            mask &= cols[None, :] <= pos
        if WL >= 0:
            mask &= cols[None, :] >= pos - WL
        if WR >= 0:
            mask &= cols[None, :] <= pos + WR
        scores = tl.where(mask, scores * 1.4426950408889634, -float("inf"))
        p, alpha, new_m, row_sum = online_softmax_step(scores, m, row_sum)
        acc *= alpha[:, None]
        v = tl.load(
            V + vo[:, None] + kh * VH + dims[None, :],
            (cols[:, None] < klen) & (dims[None, :] < D),
            0,
        )
        acc = tl.dot(p.to(v.dtype), v, acc)
        m = new_m
    result = acc / tl.where(row_sum > 0, row_sum, 1.0)[:, None]
    lse = tl.where(
        row_sum > 0, (m + tl.log2(row_sum)) * 0.6931471805599453, float("inf")
    )
    return result, lse, row_sum
