# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MetaX MACA kernel for MiniMax M3, with two Q heads per program."""

import triton
import triton.language as tl

from flaggems_vllm.utils import libentry


def use_dual_q(num_heads, fp8_kv):
    # The measured specialization uses even Q head counts and BF16 cache.
    # The single-head MACA path handles odd heads and FP8 cache.
    return num_heads >= 2 and num_heads % 2 == 0 and not fp8_kv


@triton.jit
def _apply_neox_rope(
    normalized, partner, cos_sin, positions, token, d, ROT: tl.constexpr
):
    pos = tl.load(positions + token)
    phase_d = d % (ROT // 2)
    c = tl.load(cos_sin + pos * ROT + phase_d, mask=d < ROT, other=1).to(tl.float32)
    s = tl.load(cos_sin + pos * ROT + ROT // 2 + phase_d, mask=d < ROT, other=0).to(
        tl.float32
    )
    # Explicit FMA preserves the native fused-RoPE rounding order.
    first = tl.fma(normalized, c, -partner * s)
    second = tl.fma(normalized, c, partner * s)
    result = tl.where(d < ROT, tl.where(d < ROT // 2, first, second), normalized)
    return result


@triton.jit
def _metax_q_head_pair(
    qkv,
    q_weight,
    cos_sin,
    positions,
    q_out,
    token,
    pair,
    PACKED_HEADS: tl.constexpr,
    NQ: tl.constexpr,
    ROT: tl.constexpr,
    EPS: tl.constexpr,
    HAS_Q_OUT: tl.constexpr,
):
    head = 2 * pair + tl.arange(0, 2)[:, None]
    d = tl.arange(0, 128)
    src_base = qkv + token.to(tl.int64) * PACKED_HEADS * 128 + head * 128
    x = tl.load(src_base + d).to(tl.float32)
    rms = tl.rsqrt(tl.sum(x * x, axis=1) / 128.0 + EPS)[:, None]
    weights = tl.load(q_weight + d).to(tl.float32)
    normalized = (x * rms) * (1.0 + weights)

    # Both heads use one weight vector and one RoPE row. Keep the MACA
    # pointer-load path for rotary partners to avoid indexed shuffle lowering.
    partner_d = tl.where(d < ROT, d ^ (ROT // 2), d)
    partner_x = tl.load(src_base + partner_d, d < ROT, other=0).to(tl.float32)
    partner_w = tl.load(q_weight + partner_d, d < ROT, other=0).to(tl.float32)
    partner = (partner_x * rms) * (1.0 + partner_w)
    result = _apply_neox_rope(normalized, partner, cos_sin, positions, token, d, ROT)
    if HAS_Q_OUT:
        tl.store(q_out + token.to(tl.int64) * NQ * 128 + head * 128 + d, result)
    else:
        tl.store(src_base + d, result)


@libentry()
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
    GROUP_Q: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    packed_heads: tl.constexpr = NQ + 2 * NKV + (NIQ + 1 if HAS_INDEX else 0)
    is_q_pair = head < NQ // 2 if GROUP_Q else False
    if is_q_pair:
        _metax_q_head_pair(
            qkv,
            q_weight,
            cos_sin,
            positions,
            q_out,
            token,
            head,
            packed_heads,
            NQ,
            ROT,
            EPS,
            HAS_Q_OUT,
        )
    else:
        if GROUP_Q:
            # Skip the heads already handled by the paired programs.
            head += NQ // 2
        d = tl.arange(0, 128)
        src_base = qkv + token.to(tl.int64) * packed_heads * 128 + head * 128
        src = src_base + d
        x = tl.load(src).to(tl.float32)
        is_v = (head >= NQ + NKV) & (head < NQ + 2 * NKV)

        if is_v:
            result = x
        else:
            if head < NQ:
                weight_ptr = q_weight
            elif head < NQ + NKV:
                weight_ptr = k_weight
            elif HAS_INDEX and head < NQ + 2 * NKV + NIQ:
                weight_ptr = iq_weight
            else:
                weight_ptr = ik_weight
            weights = tl.load(weight_ptr + d).to(tl.float32)
            sumsq = tl.sum(x * x, axis=0)
            rms = tl.rsqrt(sumsq / 128.0 + EPS)
            normalized = (x * rms) * (1.0 + weights)

            # NeoX pairs the two halves of the rotary prefix. The remaining
            # dimensions retain their RMSNorm values.
            partner_d = tl.where(d < ROT, d ^ (ROT // 2), d)
            # Use loads for the rotary partner on MACA, where indexed
            # gather can lower to a shuffle rejected by some SDK versions.
            partner_x = tl.load(src_base + partner_d, d < ROT, other=0).to(
                tl.float32
            )
            partner_w = tl.load(weight_ptr + partner_d, d < ROT, other=0).to(
                tl.float32
            )
            partner = (partner_x * rms) * (1.0 + partner_w)
            result = _apply_neox_rope(
                normalized, partner, cos_sin, positions, token, d, ROT
            )

            output = src
            if HAS_Q_OUT:
                if head < NQ:
                    output = q_out + token.to(tl.int64) * NQ * 128 + head * 128 + d
            if HAS_IQ_OUT:
                if head >= NQ + 2 * NKV and head < NQ + 2 * NKV + NIQ:
                    index_head = head - NQ - 2 * NKV
                    output = (
                        iq_out + token.to(tl.int64) * NIQ * 128 + index_head * 128 + d
                    )
            tl.store(output, result)

        if INSERT_KV:
            if head >= NQ and head < NQ + 2 * NKV:
                slot = tl.load(slot_mapping + token).to(tl.int64)
                if slot >= 0:
                    is_key = head < NQ + NKV
                    kv_head = tl.where(is_key, head - NQ, head - NQ - NKV)
                    kind = tl.where(is_key, 0, 1)
                    target = (
                        (slot // BLOCK_SIZE) * KV_BLOCK_STRIDE
                        + kind * KV_KIND_STRIDE
                        + (slot % BLOCK_SIZE) * KV_TOKEN_STRIDE
                        + kv_head * KV_HEAD_STRIDE
                        + d
                    )
                    if FP8_KV:
                        encoded = result.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
                        tl.store(kv_cache + target, encoded)
                    else:
                        tl.store(kv_cache + target, result)
            elif HAS_INDEX and head == NQ + 2 * NKV + NIQ:
                index_slot = tl.load(index_slot_mapping + token).to(tl.int64)
                if index_slot >= 0:
                    tl.store(index_cache + index_slot * 128 + d, result)
