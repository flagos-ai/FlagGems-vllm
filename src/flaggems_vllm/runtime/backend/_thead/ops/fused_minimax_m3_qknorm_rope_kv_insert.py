# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 fused cache writer for T-Head PPU."""

import triton
import triton.language as tl

from flaggems_vllm.utils.fp8_encode import fp8_e4m3fn_bits


@triton.jit
def _fused_minimax_m3_kernel(
    qkv,
    q_weight,
    k_weight,
    iq_weight,
    ik_weight,
    cos_sin,
    positions,
    slot_mapping,
    index_slot_mapping,
    kv_cache,
    index_cache,
    q_out,
    iq_out,
    KV_BLOCK_STRIDE: tl.constexpr,
    KV_KIND_STRIDE: tl.constexpr,
    KV_TOKEN_STRIDE: tl.constexpr,
    KV_HEAD_STRIDE: tl.constexpr,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    NIQ: tl.constexpr,
    ROT: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_INDEX: tl.constexpr,
    INSERT_KV: tl.constexpr,
    HAS_Q_OUT: tl.constexpr,
    HAS_IQ_OUT: tl.constexpr,
    FP8_KV: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    first_head = tl.program_id(1) * BLOCK_HEAD
    head = first_head + tl.arange(0, BLOCK_HEAD)
    d = tl.arange(0, 128)
    V_END: tl.constexpr = NQ + 2 * NKV
    IQ_END: tl.constexpr = V_END + NIQ
    HEADS: tl.constexpr = IQ_END + 1 if HAS_INDEX else V_END
    valid = head < HEADS
    src_base = qkv + token * HEADS * 128 + head[:, None] * 128
    x = tl.load(src_base + d[None, :], valid[:, None], other=0).to(tl.float32)
    is_q = head < NQ
    is_k = (head >= NQ) & (head < NQ + NKV)
    is_v = (head >= NQ + NKV) & (head < V_END)
    is_iq = (head >= V_END) & (head < IQ_END)
    is_ik = head == IQ_END

    # The groups reuse one position, RoPE row and each participating weight.
    qw = tl.load(q_weight + d, first_head < NQ, other=0).to(tl.float32)
    kw = tl.load(
        k_weight + d,
        (first_head < NQ + NKV) & (first_head + BLOCK_HEAD > NQ),
        other=0,
    ).to(tl.float32)
    weights = tl.where(is_q[:, None], qw[None, :], kw[None, :])
    if HAS_INDEX:
        iqw = tl.load(
            iq_weight + d,
            (first_head < IQ_END) & (first_head + BLOCK_HEAD > V_END),
            other=0,
        ).to(tl.float32)
        ikw = tl.load(
            ik_weight + d,
            (first_head <= IQ_END) & (first_head + BLOCK_HEAD > IQ_END),
            other=0,
        ).to(tl.float32)
        weights = tl.where(is_iq[:, None], iqw[None, :], weights)
        weights = tl.where(is_ik[:, None], ikw[None, :], weights)
    rms = tl.rsqrt(tl.sum(x * x, axis=1) / 128.0 + EPS)
    norm = (x * rms[:, None]) * (1.0 + weights)
    partner_d = tl.where(d < ROT, d ^ (ROT // 2), d)
    partner = tl.gather(
        norm, tl.broadcast_to(partner_d[None, :], (BLOCK_HEAD, 128)), axis=1
    )
    pos = tl.load(positions + token)
    phase = d % (ROT // 2)
    c = tl.load(cos_sin + pos * ROT + phase, d < ROT, other=1).to(tl.float32)
    s = tl.load(cos_sin + pos * ROT + ROT // 2 + phase, d < ROT, other=0).to(tl.float32)
    first = tl.fma(norm, c[None, :], -partner * s[None, :])
    second = tl.fma(norm, c[None, :], partner * s[None, :])
    result = tl.where(
        d[None, :] < ROT, tl.where(d[None, :] < ROT // 2, first, second), norm
    )
    result = tl.where(is_v[:, None], x, result)

    store_qkv = valid & ~is_v
    if HAS_Q_OUT:
        tl.store(
            q_out + token * NQ * 128 + head[:, None] * 128 + d[None, :],
            result,
            is_q[:, None],
        )
        store_qkv &= ~is_q
    if HAS_IQ_OUT:
        tl.store(
            iq_out + token * NIQ * 128 + (head[:, None] - V_END) * 128 + d[None, :],
            result,
            is_iq[:, None],
        )
        store_qkv &= ~is_iq
    tl.store(src_base + d[None, :], result, store_qkv[:, None])

    if INSERT_KV:
        # Only groups intersecting a cache-writing head need to read slots or
        # encode E4M3 bytes. Most Q-only groups can finish at the query store.
        if (first_head < V_END) & (first_head + BLOCK_HEAD > NQ):
            slot = tl.load(slot_mapping + token).to(tl.int64)
            if slot >= 0:
                kv_head = tl.where(is_k, head - NQ, head - (NQ + NKV))
                kind = tl.where(is_k, 0, 1)
                offset = (
                    (slot // BLOCK_SIZE) * KV_BLOCK_STRIDE
                    + kind * KV_KIND_STRIDE
                    + (slot % BLOCK_SIZE) * KV_TOKEN_STRIDE
                    + kv_head * KV_HEAD_STRIDE
                )
                if FP8_KV:
                    cached = fp8_e4m3fn_bits(result).to(tl.uint8)
                else:
                    cached = result
                tl.store(
                    kv_cache + offset[:, None] + d[None, :],
                    cached,
                    (is_k | is_v)[:, None],
                )
        if HAS_INDEX:
            if (first_head <= IQ_END) & (first_head + BLOCK_HEAD > IQ_END):
                index_slot = tl.load(index_slot_mapping + token).to(tl.int64)
                if index_slot >= 0:
                    tl.store(
                        index_cache
                        + index_slot * 128
                        + tl.broadcast_to(d[None, :], (BLOCK_HEAD, 128)),
                        result,
                        is_ik[:, None],
                    )


def launch_config(tokens, heads):
    # One warp handles multiple heads when the grid is large enough to fill
    # the 64 PPU SMs. Smaller batches are limited by dispatch latency.
    return (4, 1) if tokens * heads >= 4096 else (2, 1)
