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

"""Sparse decode from 656-byte V32 pages with BF16 queries."""

import torch
import triton
import triton.language as tl


@triton.jit
def load_scale(p, valid, stride, ALIGNED: tl.constexpr):
    if ALIGNED:
        return tl.load(p.to(tl.pointer_type(tl.float32)), valid, 0)
    # GCU requires byte loads. This also covers strided and unaligned cache views.
    value = tl.full(valid.shape, 0, tl.uint32)
    for i in tl.static_range(4):
        value |= tl.load(p + i * stride, valid, 0).to(tl.uint32) << (8 * i)
    return value.to(tl.float32, bitcast=True)


@triton.autotune(
    configs=[
        triton.Config({"BK": 16, "BH": 16}, num_warps=4, num_stages=1),
        triton.Config({"BK": 32, "BH": 16}, num_warps=4, num_stages=1),
        triton.Config({"BK": 64, "BH": 64}, num_warps=4, num_stages=1),
        triton.Config({"BK": 64, "BH": 64}, num_warps=4, num_stages=2),
        triton.Config({"BK": 32, "BH": 64}, num_warps=4, num_stages=1),
    ],
    key=["HQ", "TOPK", "HAVE_ATTN_SINK", "ALIGNED", "SPLITS"],
)
@triton.jit
def sparse_decode_v32_kernel(
    q,
    kv,
    indices,
    attn_sink,
    sm_scale: tl.constexpr,
    output,
    lse,
    partial,
    partial_lse,
    stride_qb,
    stride_qsq,
    stride_qh,
    stride_kv_block,
    stride_kv_byte,
    stride_qd,
    stride_sink,
    stride_ib,
    stride_isq,
    stride_ob,
    stride_osq,
    stride_oh,
    stride_lseb,
    stride_lseh,
    SQ,
    HQ: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    NUM_BLOCKS,
    TOPK: tl.constexpr,
    HAVE_ATTN_SINK: tl.constexpr,
    ALIGNED: tl.constexpr,
    SPLITS: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
):
    """
    V32 sparse decode (656-byte token rows), raw-cache addressing.

    Grid: (batch_size * seq_q * ceil(HQ / BH),)
    Each program handles BH heads for one (batch, seq_q) position.
    """
    num_head_blocks: tl.constexpr = (HQ + BH - 1) // BH
    pid = tl.program_id(0)
    i_b = pid // (SQ * num_head_blocks)
    remainder = pid % (SQ * num_head_blocks)
    i_sq = remainder // num_head_blocks
    i_sq = i_sq.to(tl.int64)
    i_gbh = remainder % num_head_blocks
    gbh_base = i_gbh * BH

    NOPE: tl.constexpr = 512
    BDP: tl.constexpr = 256
    TOKEN_BYTES: tl.constexpr = 656
    SCALE_OFF: tl.constexpr = 512
    ROPE_OFF: tl.constexpr = 528

    q_base = q + i_b * stride_qb + i_sq * stride_qsq + gbh_base * stride_qh
    t_base = indices + i_b * stride_ib + i_sq * stride_isq
    attn_sink_ptr = attn_sink + gbh_base * stride_sink if HAVE_ATTN_SINK else 0
    o_base = output + i_b * stride_ob + i_sq * stride_osq + gbh_base * stride_oh
    l_base = lse + i_b * stride_lseb + gbh_base * stride_lseh + i_sq

    offs_h = tl.arange(0, BH)
    offs_d = tl.arange(0, BDP)
    offs_t = tl.arange(0, BK)
    offs_rope = tl.arange(0, 64)

    # Load Q in two halves [BH, 256] x 2 plus the RoPE tail [BH, 64]
    q_ptr = q_base + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q_blk0 = tl.load(q_ptr, eviction_policy="evict_first")
    q_blk1 = tl.load(q_ptr + BDP * stride_qd, eviction_policy="evict_first")
    q_rope = tl.load(
        q_base + offs_h[:, None] * stride_qh + (NOPE + offs_rope[None, :]) * stride_qd,
        eviction_policy="evict_first",
    )

    # Online softmax accumulators
    max_log = tl.full([BH], float("-inf"), dtype=tl.float32)
    sum_exp = tl.full([BH], 0.0, dtype=tl.float32)
    acc0 = tl.zeros([BH, BDP], dtype=tl.float32)
    acc1 = tl.zeros([BH, BDP], dtype=tl.float32)

    NK = tl.cdiv(TOPK, BK)
    split = tl.program_id(1)
    tiles = tl.cdiv(NK, SPLITS)
    for ck in range(split * tiles, tl.minimum((split + 1) * tiles, NK)):
        # Load indices
        t_offs = BK * ck + offs_t
        t_msk = t_offs < TOPK
        kv_ids = tl.load(t_base + t_offs, t_msk, other=-1)
        block_ids = kv_ids // PAGE_SIZE
        rel_ids = kv_ids - block_ids * PAGE_SIZE
        valid_ids = t_msk & (kv_ids >= 0) & (block_ids < NUM_BLOCKS)
        block_ids = tl.where(valid_ids, block_ids, 0)
        rel_ids = tl.where(valid_ids, rel_ids, 0)

        token_base = (
            kv + block_ids.to(tl.int64) * stride_kv_block + rel_ids * TOKEN_BYTES
        )

        # NoPE FP8 bytes: [BDP, BK] for each half
        kv_fp8_0_u8 = tl.load(
            token_base[None, :] + offs_d[:, None] * stride_kv_byte,
            mask=valid_ids[None, :],
            other=0,
            cache_modifier=".cg",
        )
        kv_fp8_1_u8 = tl.load(
            token_base[None, :] + (BDP + offs_d[:, None]) * stride_kv_byte,
            mask=valid_ids[None, :],
            other=0,
            cache_modifier=".cg",
        )

        sb = token_base + SCALE_OFF * stride_kv_byte
        scale0 = load_scale(sb, valid_ids, stride_kv_byte, ALIGNED)
        scale1 = load_scale(sb + 4 * stride_kv_byte, valid_ids, stride_kv_byte, ALIGNED)
        scale2 = load_scale(sb + 8 * stride_kv_byte, valid_ids, stride_kv_byte, ALIGNED)
        scale3 = load_scale(
            sb + 12 * stride_kv_byte, valid_ids, stride_kv_byte, ALIGNED
        )

        # Dequantize: elements [0:128] of each half use the even scale,
        # [128:256] use the odd scale
        kv_fp8_0 = kv_fp8_0_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        kv_fp8_1 = kv_fp8_1_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale_0 = tl.where(offs_d[:, None] < 128, scale0[None, :], scale1[None, :])
        scale_1 = tl.where(offs_d[:, None] < 128, scale2[None, :], scale3[None, :])
        kv_blk0 = (kv_fp8_0 * scale_0).to(tl.bfloat16)
        kv_blk1 = (kv_fp8_1 * scale_1).to(tl.bfloat16)

        # RoPE part: bf16 values at byte offset 528
        rope_bytes = token_base + ROPE_OFF * stride_kv_byte
        if ALIGNED:
            rope_ptr = rope_bytes.to(tl.pointer_type(tl.bfloat16))
            rope_blk = tl.load(
                rope_ptr[None, :] + offs_rope[:, None], valid_ids[None, :], 0
            )
        else:
            p = rope_bytes[None, :] + (2 * offs_rope[:, None]) * stride_kv_byte
            lo = tl.load(p, valid_ids[None, :], 0).to(tl.uint16)
            hi = tl.load(p + stride_kv_byte, valid_ids[None, :], 0).to(tl.uint16)
            rope_blk = (lo | (hi << 8)).to(tl.bfloat16, bitcast=True)

        # Compute QK^T
        qk = tl.dot(q_blk0, kv_blk0, out_dtype=tl.float32)
        qk = tl.dot(q_blk1, kv_blk1, qk, out_dtype=tl.float32)
        qk = tl.dot(q_rope, rope_blk, qk, out_dtype=tl.float32)
        qk *= sm_scale

        # Mask invalid tokens
        qk = tl.where(valid_ids[None, :], qk, float("-inf"))

        # Online softmax
        new_max = tl.maximum(max_log, tl.max(qk, axis=1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        exp_qk = tl.math.exp(qk - safe_max[:, None])
        sum_qk = tl.sum(exp_qk, axis=1)
        alpha = tl.math.exp(max_log - safe_max)
        sum_exp = sum_exp * alpha + sum_qk

        # Accumulate P @ V (V = K NoPE for MLA)
        acc0 = tl.dot(
            exp_qk.to(tl.bfloat16),
            kv_blk0.trans(),
            acc0 * alpha[:, None],
            out_dtype=tl.float32,
        )
        acc1 = tl.dot(
            exp_qk.to(tl.bfloat16),
            kv_blk1.trans(),
            acc1 * alpha[:, None],
            out_dtype=tl.float32,
        )
        max_log = new_max

    # Finalize output
    valid_mask = max_log != float("-inf")
    orig_lse = max_log + tl.math.log(sum_exp)
    factor = 1.0 / tl.where(valid_mask, sum_exp, 1.0)
    if SPLITS > 1:
        row = ((i_b.to(tl.int64) * SQ + i_sq) * SPLITS + split) * HQ + gbh_base + offs_h
        tl.store(partial_lse + row, tl.where(valid_mask, orig_lse, -float("inf")))
        tile = partial + row[:, None] * 512 + offs_d[None, :]
        tl.store(tile, acc0 * factor[:, None])
        tl.store(tile + BDP, acc1 * factor[:, None])
    else:
        lse_out = tl.where(valid_mask, orig_lse, float("inf"))
        tl.store(l_base + offs_h * stride_lseh, lse_out)

        if HAVE_ATTN_SINK:
            sink = tl.load(attn_sink_ptr + offs_h * stride_sink)
            factor *= tl.where(
                sink == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(sink - orig_lse))
            )

        out_vals0 = tl.where(valid_mask[:, None], acc0 * factor[:, None], 0.0)
        out_vals1 = tl.where(valid_mask[:, None], acc1 * factor[:, None], 0.0)

        # Store output
        o_ptr = o_base + offs_h[:, None] * stride_oh + offs_d[None, :]
        tl.store(o_ptr, out_vals0.to(tl.bfloat16))
        tl.store(o_ptr + BDP, out_vals1.to(tl.bfloat16))


@triton.jit
def merge_v32(
    partial,
    partial_lse,
    sink,
    out,
    lse,
    stride_ob,
    stride_osq,
    stride_oh,
    stride_lb,
    stride_lh,
    stride_sink,
    SQ: tl.constexpr,
    H: tl.constexpr,
    SPLITS: tl.constexpr,
    R: tl.constexpr,
    HAVE_SINK: tl.constexpr,
):
    bq = tl.program_id(0)
    b, sq = bq // SQ, bq % SQ
    head = tl.program_id(1)
    cols = tl.program_id(2) * 128 + tl.arange(0, 128)
    splits = tl.arange(0, R)
    rows = (bq.to(tl.int64) * SPLITS + splits) * H + head
    v = tl.load(partial_lse + rows, splits < SPLITS, -float("inf"))
    m = tl.max(v, 0)
    valid = m != -float("inf")
    weight = tl.exp(v - tl.where(valid, m, 0.0))
    z = tl.sum(weight, 0)
    total = tl.where(valid, m + tl.log(z), float("inf"))
    if HAVE_SINK:
        sink_val = tl.load(sink + head * stride_sink)
        weight *= tl.where(
            sink_val == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(sink_val - total))
        )
    vals = tl.load(
        partial + rows[:, None] * 512 + cols[None, :], splits[:, None] < SPLITS, 0.0
    )
    value = tl.sum(vals * weight[:, None], 0) / tl.where(valid, z, 1.0)
    tl.store(
        out + b.to(tl.int64) * stride_ob + sq * stride_osq + head * stride_oh + cols,
        value,
    )
    if tl.program_id(2) == 0:
        tl.store(lse + b.to(tl.int64) * stride_lb + head * stride_lh + sq, total)


def sparse_decode_v32(
    q, kv, indices, out, lse, attn_sink, softmax_scale, *, bytewise=False
):
    batch, seq_q, heads, _ = q.shape
    topk = indices.shape[-1]
    splits = (
        1
        if bytewise or batch == 0
        else min(triton.cdiv(topk, 64), triton.cdiv(256, batch * seq_q))
    )
    partial, partial_lse = out, lse
    if splits > 1:
        partial_lse = torch.empty(
            (batch, seq_q, splits, heads), device=q.device, dtype=torch.float32
        )
        partial = torch.empty(
            (*partial_lse.shape, 512), device=q.device, dtype=torch.float32
        )
    grid = lambda meta: (batch * seq_q * triton.cdiv(heads, meta["BH"]), splits)
    aligned = (
        not bytewise
        and kv.stride(-1) == 1
        and kv.stride(0) % 4 == 0
        and kv.data_ptr() % 4 == 0
    )
    sparse_decode_v32_kernel[grid](
        q,
        kv.view(torch.uint8),
        indices,
        attn_sink,
        softmax_scale,
        out,
        lse,
        partial,
        partial_lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        kv.stride(0),
        kv.stride(-1),
        q.stride(-1),
        attn_sink.stride(0) if attn_sink is not None else 0,
        indices.stride(0),
        indices.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        seq_q,
        heads,
        kv.shape[1],
        kv.shape[0],
        topk,
        attn_sink is not None,
        aligned,
        splits,
    )
    if splits > 1:
        merge_v32[(batch * seq_q, heads, 4)](
            partial,
            partial_lse,
            attn_sink,
            out,
            lse,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            attn_sink.stride(0) if attn_sink is not None else 0,
            seq_q,
            heads,
            splits,
            triton.next_power_of_2(splits),
            attn_sink is not None,
        )
