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

"""Portable and FlagTree TLE SM90 sparse decode from 656-byte V32 pages."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.utils.triton_version_utils import has_triton_tle

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle.language as tle
        from triton.experimental.tle.language.gpu import (  # noqa: F401
            alloc_barriers as _tle_alloc_barriers,
        )

        _HAS_V32_TLE = True
    except ImportError:
        tle = None
        _HAS_V32_TLE = False
else:
    tle = None
    _HAS_V32_TLE = False

if _HAS_V32_TLE:
    from flaggems_vllm.ops.flash_mla_with_kvcache_model1 import (
        BLOCK_HEADS,
        BLOCK_TOKENS,
        DEFAULT_C0_REGS,
        DEFAULT_C1_REGS,
        FULL_HEAD_DIM,
        HALF_HEAD_DIM,
        LN2,
        LOG2E,
        QUARTER_HEAD_DIM,
        ROPE_DIM,
        _get_num_sms,
        _get_scratch,
        _is_hopper,
        _is_pow2,
        _launch_cached,
        _splitkv_combine_kernel,
    )

V32_QK_DIM = tl.constexpr(576)
V32_TOKEN_BYTES = tl.constexpr(656)
V32_SCALE_I64_OFF = tl.constexpr(64)  # 512 bytes / 8
V32_ROPE_BF16_OFF = tl.constexpr(264)  # 528 bytes / 2
V32_HALF_TOKENS = tl.constexpr(32)
V32_DEQUANT_GROUP = tl.constexpr(128)


@triton.jit
def load_scale(p, valid, stride, ALIGNED: tl.constexpr):
    if ALIGNED:
        return tl.load(p.to(tl.pointer_type(tl.float32)), valid, 0.0)
    value = tl.full(valid.shape, 0, tl.uint32)
    for i in tl.static_range(4):
        value |= tl.load(p + i * stride, valid, 0).to(tl.uint32) << (8 * i)
    return value.to(tl.float32, bitcast=True)


@triton.autotune(
    configs=[
        triton.Config({"BK": 16, "BH": 16}, num_warps=4, num_stages=1),
        triton.Config({"BK": 32, "BH": 16}, num_warps=4, num_stages=1),
        triton.Config({"BK": 32, "BH": 64}, num_warps=4, num_stages=1),
        triton.Config({"BK": 64, "BH": 64}, num_warps=4, num_stages=1),
        triton.Config({"BK": 64, "BH": 64}, num_warps=8, num_stages=2),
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
    stride_kv_tok,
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
    """V32 sparse decode (656-byte token rows) with coalesced per-token loads."""
    num_head_blocks: tl.constexpr = (HQ + BH - 1) // BH
    pid = tl.program_id(0)
    i_b = pid // (SQ * num_head_blocks)
    remainder = pid % (SQ * num_head_blocks)
    i_sq = (remainder // num_head_blocks).to(tl.int64)
    gbh_base = (remainder % num_head_blocks) * BH

    NOPE: tl.constexpr = 512
    BDP: tl.constexpr = 256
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

    q_ptr = q_base + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q_blk0 = tl.load(q_ptr, eviction_policy="evict_first")
    q_blk1 = tl.load(q_ptr + BDP * stride_qd, eviction_policy="evict_first")
    q_rope = tl.load(
        q_base + offs_h[:, None] * stride_qh + (NOPE + offs_rope[None, :]) * stride_qd,
        eviction_policy="evict_first",
    )

    max_log = tl.full([BH], float("-inf"), dtype=tl.float32)
    sum_exp = tl.full([BH], 0.0, dtype=tl.float32)
    acc0 = tl.zeros([BH, BDP], dtype=tl.float32)
    acc1 = tl.zeros([BH, BDP], dtype=tl.float32)

    nk = tl.cdiv(TOPK, BK)
    split = tl.program_id(1)
    tiles = tl.cdiv(nk, SPLITS)
    for ck in range(split * tiles, tl.minimum((split + 1) * tiles, nk)):
        t_offs = BK * ck + offs_t
        t_msk = t_offs < TOPK
        kv_ids = tl.load(t_base + t_offs, t_msk, other=-1)
        block_ids = kv_ids // PAGE_SIZE
        rel_ids = kv_ids - block_ids * PAGE_SIZE
        valid_ids = t_msk & (kv_ids >= 0) & (block_ids < NUM_BLOCKS)
        block_ids = tl.where(valid_ids, block_ids, 0)
        rel_ids = tl.where(valid_ids, rel_ids, 0)

        token_base = (
            kv + block_ids.to(tl.int64) * stride_kv_block + rel_ids * stride_kv_tok
        )

        # Load [BK, BDP] so channel bytes stay contiguous across threads.
        kv_fp8_0_u8 = tl.load(
            token_base[:, None] + offs_d[None, :] * stride_kv_byte,
            mask=valid_ids[:, None],
            other=0,
            cache_modifier=".cg",
        )
        kv_fp8_1_u8 = tl.load(
            token_base[:, None] + (BDP + offs_d[None, :]) * stride_kv_byte,
            mask=valid_ids[:, None],
            other=0,
            cache_modifier=".cg",
        )

        sb = token_base + SCALE_OFF * stride_kv_byte
        s0 = load_scale(sb, valid_ids, stride_kv_byte, ALIGNED)
        s1 = load_scale(sb + 4 * stride_kv_byte, valid_ids, stride_kv_byte, ALIGNED)
        s2 = load_scale(sb + 8 * stride_kv_byte, valid_ids, stride_kv_byte, ALIGNED)
        s3 = load_scale(sb + 12 * stride_kv_byte, valid_ids, stride_kv_byte, ALIGNED)
        s_lo = tl.where(offs_d[None, :] < 128, s0[:, None], s1[:, None])
        s_hi = tl.where(offs_d[None, :] < 128, s2[:, None], s3[:, None])
        v_blk0 = (kv_fp8_0_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32) * s_lo).to(
            tl.bfloat16
        )
        v_blk1 = (kv_fp8_1_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32) * s_hi).to(
            tl.bfloat16
        )

        rope_bytes = token_base + ROPE_OFF * stride_kv_byte
        if ALIGNED:
            rope_ptr = rope_bytes.to(tl.pointer_type(tl.bfloat16))
            rope_row = tl.load(
                rope_ptr[:, None] + offs_rope[None, :],
                mask=valid_ids[:, None],
                other=0.0,
            )
        else:
            p = rope_bytes[:, None] + (2 * offs_rope[None, :]) * stride_kv_byte
            lo = tl.load(p, valid_ids[:, None], 0).to(tl.uint16)
            hi = tl.load(p + stride_kv_byte, valid_ids[:, None], 0).to(tl.uint16)
            rope_row = (lo | (hi << 8)).to(tl.bfloat16, bitcast=True)

        qk = tl.dot(q_blk0, v_blk0.trans(), out_dtype=tl.float32)
        qk = tl.dot(q_blk1, v_blk1.trans(), qk, out_dtype=tl.float32)
        qk = tl.dot(q_rope, rope_row.trans(), qk, out_dtype=tl.float32)
        qk *= sm_scale
        qk = tl.where(valid_ids[None, :], qk, float("-inf"))

        new_max = tl.maximum(max_log, tl.max(qk, axis=1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        exp_qk = tl.math.exp(qk - safe_max[:, None])
        sum_qk = tl.sum(exp_qk, axis=1)
        alpha = tl.math.exp(max_log - safe_max)
        sum_exp = sum_exp * alpha + sum_qk

        p_bf16 = exp_qk.to(tl.bfloat16)
        acc0 = tl.dot(p_bf16, v_blk0, acc0 * alpha[:, None], out_dtype=tl.float32)
        acc1 = tl.dot(p_bf16, v_blk1, acc1 * alpha[:, None], out_dtype=tl.float32)
        max_log = new_max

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
        value.to(tl.bfloat16),
    )
    if tl.program_id(2) == 0:
        tl.store(lse + b.to(tl.int64) * stride_lb + head * stride_lh + sq, total)


# ============================================================================
# FlagTree TLE SM90 warp-specialized V32 fast path (zero inline asm)
# ============================================================================

if _HAS_V32_TLE:

    @triton.jit
    def _v32_walk_init(
        NUM_BLOCKS,
        BLOCKS_PER_CTA,
        NUM_LONG_CTAS,
        SCHED_MODE: tl.constexpr,
    ):
        """Per-CTA segment start across 3 regimes (0: whole, 1: uniform, 2: flat)."""
        pid = tl.program_id(0)
        if SCHED_MODE == 0:
            bh_start = pid * BLOCKS_PER_CTA + min(pid, NUM_LONG_CTAS)
            bh_cnt = BLOCKS_PER_CTA + tl.where(pid < NUM_LONG_CTAS, 1, 0)
            return bh_start, bh_start + bh_cnt, bh_start, 0
        if SCHED_MODE == 1:
            splits = BLOCKS_PER_CTA
            bh_idx = pid // splits
            sp = pid % splits
            b_per_sp = NUM_BLOCKS // splits
            rem = NUM_BLOCKS - b_per_sp * splits
            blk_in_bh = sp * b_per_sp + min(sp, rem)
            seg_len = b_per_sp + tl.where(sp < rem, 1, 0)
            return 0, seg_len, bh_idx, blk_in_bh
        blk = pid * BLOCKS_PER_CTA + min(pid, NUM_LONG_CTAS)
        blk_end = blk + BLOCKS_PER_CTA + tl.where(pid < NUM_LONG_CTAS, 1, 0)
        bh_idx = blk // NUM_BLOCKS
        blk_in_bh = blk - bh_idx * NUM_BLOCKS
        return blk, blk_end, bh_idx, blk_in_bh

    @triton.jit
    def _unpack_f32_pair(u64):
        lo = (u64 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
        hi = ((u64 >> 32) & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
        return lo, hi

    @triton.jit
    def _v32_half_addrs(
        token_base,
        pool_offs,
        topk,
        stride_page,
        page_arg,
        num_tokens,
        IS_POW2_PAGE: tl.constexpr,
    ):
        ids = tl.load(token_base + pool_offs)
        valid = (pool_offs < topk) & (ids >= 0) & (ids < num_tokens)
        ids = tl.where(valid, ids, 0)
        if IS_POW2_PAGE:
            page = ids >> page_arg
            tok_in_page = ids & ((1 << page_arg) - 1)
        else:
            page = ids // page_arg
            tok_in_page = ids - page * page_arg
        token_byte = tl.multiple_of(
            page.to(tl.int64) * stride_page + tok_in_page * V32_TOKEN_BYTES, 16
        )
        return token_byte, valid

    @triton.jit
    def _dequant_store_v32(
        kvn_slot,
        kvr_slot,
        mask_slot,
        token_base,
        blk_in_bh,
        topk,
        kv_u8_base,
        stride_page,
        page_arg,
        num_tokens,
        IS_POW2_PAGE: tl.constexpr,
    ):
        """Gather + dequantize one 64-token V32 block via a 4-slot 128B pure-TLE ring."""
        kv_fp8 = kv_u8_base.to(tl.pointer_type(tl.float8e4nv))
        kv_i64 = kv_u8_base.to(tl.pointer_type(tl.int64))
        kv_bf16 = kv_u8_base.to(tl.pointer_type(tl.bfloat16))

        half_offs = tl.arange(0, V32_HALF_TOKENS)
        pool0 = blk_in_bh * BLOCK_TOKENS + half_offs
        pool1 = pool0 + V32_HALF_TOKENS
        tb0, valid0 = _v32_half_addrs(
            token_base, pool0, topk, stride_page, page_arg, num_tokens, IS_POW2_PAGE
        )
        tb1, valid1 = _v32_half_addrs(
            token_base, pool1, topk, stride_page, page_arg, num_tokens, IS_POW2_PAGE
        )
        mask_slot.subslice(0, V32_HALF_TOKENS, dim=0).store(
            tl.where(valid0, 0.0, float("-inf"))
        )
        mask_slot.subslice(V32_HALF_TOKENS, V32_HALF_TOKENS, dim=0).store(
            tl.where(valid1, 0.0, float("-inf"))
        )

        valid0_col = valid0[:, None]
        valid1_col = valid1[:, None]
        rope_cols = tl.arange(0, ROPE_DIM)[None, :]
        tle.gpu.copy(
            kv_bf16 + (tb0 >> 1)[:, None] + (V32_ROPE_BF16_OFF + rope_cols),
            kvr_slot.subslice(0, V32_HALF_TOKENS, dim=0),
            [V32_HALF_TOKENS, ROPE_DIM],
            mask=valid0_col,
            other=0.0,
            is_async=True,
        )
        tle.gpu.copy(
            kv_bf16 + (tb1 >> 1)[:, None] + (V32_ROPE_BF16_OFF + rope_cols),
            kvr_slot.subslice(V32_HALF_TOKENS, V32_HALF_TOKENS, dim=0),
            [V32_HALF_TOKENS, ROPE_DIM],
            mask=valid1_col,
            other=0.0,
            is_async=True,
        )
        tle.gpu.async_commit_group()

        # Issue packed scale loads + 4 full 128B cache-line FP8 loads upfront.
        cols = tl.arange(0, V32_DEQUANT_GROUP)[None, :]
        sc0_base = kv_i64 + (tb0 >> 3) + V32_SCALE_I64_OFF
        sc1_base = kv_i64 + (tb1 >> 3) + V32_SCALE_I64_OFF
        u0_01 = tl.load(sc0_base + 0, mask=valid0, other=0)
        u0_23 = tl.load(sc0_base + 1, mask=valid0, other=0)
        u1_01 = tl.load(sc1_base + 0, mask=valid1, other=0)
        u1_23 = tl.load(sc1_base + 1, mask=valid1, other=0)

        a = tl.load(kv_fp8 + tb0[:, None] + cols, mask=valid0_col, other=0.0)
        b = tl.load(kv_fp8 + tb1[:, None] + cols, mask=valid1_col, other=0.0)
        c = tl.load(
            kv_fp8 + tb0[:, None] + (V32_DEQUANT_GROUP + cols),
            mask=valid0_col,
            other=0.0,
        )
        d = tl.load(
            kv_fp8 + tb1[:, None] + (V32_DEQUANT_GROUP + cols),
            mask=valid1_col,
            other=0.0,
        )

        s00, s01 = _unpack_f32_pair(u0_01)
        s02, s03 = _unpack_f32_pair(u0_23)
        s10, s11 = _unpack_f32_pair(u1_01)
        s12, s13 = _unpack_f32_pair(u1_23)

        kvn_slot.subslice(0, V32_HALF_TOKENS, dim=0).subslice(
            0, V32_DEQUANT_GROUP, dim=1
        ).store(
            tle.gpu.set_layout(
                (a.to(tl.float32) * s00[:, None]).to(tl.bfloat16),
                tle.gpu.BlockEncoding([1, 16], [4, 8], [8, 1], [1, 0]),
            )
        )
        a = tl.load(
            kv_fp8 + tb0[:, None] + (2 * V32_DEQUANT_GROUP + cols),
            mask=valid0_col,
            other=0.0,
        )
        kvn_slot.subslice(V32_HALF_TOKENS, V32_HALF_TOKENS, dim=0).subslice(
            0, V32_DEQUANT_GROUP, dim=1
        ).store(
            tle.gpu.set_layout(
                (b.to(tl.float32) * s10[:, None]).to(tl.bfloat16),
                tle.gpu.BlockEncoding([1, 16], [4, 8], [8, 1], [1, 0]),
            )
        )
        b = tl.load(
            kv_fp8 + tb1[:, None] + (2 * V32_DEQUANT_GROUP + cols),
            mask=valid1_col,
            other=0.0,
        )
        kvn_slot.subslice(0, V32_HALF_TOKENS, dim=0).subslice(
            V32_DEQUANT_GROUP, V32_DEQUANT_GROUP, dim=1
        ).store(
            tle.gpu.set_layout(
                (c.to(tl.float32) * s01[:, None]).to(tl.bfloat16),
                tle.gpu.BlockEncoding([1, 16], [4, 8], [8, 1], [1, 0]),
            )
        )
        c = tl.load(
            kv_fp8 + tb0[:, None] + (3 * V32_DEQUANT_GROUP + cols),
            mask=valid0_col,
            other=0.0,
        )
        kvn_slot.subslice(V32_HALF_TOKENS, V32_HALF_TOKENS, dim=0).subslice(
            V32_DEQUANT_GROUP, V32_DEQUANT_GROUP, dim=1
        ).store(
            tle.gpu.set_layout(
                (d.to(tl.float32) * s11[:, None]).to(tl.bfloat16),
                tle.gpu.BlockEncoding([1, 16], [4, 8], [8, 1], [1, 0]),
            )
        )
        d = tl.load(
            kv_fp8 + tb1[:, None] + (3 * V32_DEQUANT_GROUP + cols),
            mask=valid1_col,
            other=0.0,
        )
        kvn_slot.subslice(0, V32_HALF_TOKENS, dim=0).subslice(
            2 * V32_DEQUANT_GROUP, V32_DEQUANT_GROUP, dim=1
        ).store(
            tle.gpu.set_layout(
                (a.to(tl.float32) * s02[:, None]).to(tl.bfloat16),
                tle.gpu.BlockEncoding([1, 16], [4, 8], [8, 1], [1, 0]),
            )
        )
        kvn_slot.subslice(V32_HALF_TOKENS, V32_HALF_TOKENS, dim=0).subslice(
            2 * V32_DEQUANT_GROUP, V32_DEQUANT_GROUP, dim=1
        ).store(
            tle.gpu.set_layout(
                (b.to(tl.float32) * s12[:, None]).to(tl.bfloat16),
                tle.gpu.BlockEncoding([1, 16], [4, 8], [8, 1], [1, 0]),
            )
        )
        kvn_slot.subslice(0, V32_HALF_TOKENS, dim=0).subslice(
            3 * V32_DEQUANT_GROUP, V32_DEQUANT_GROUP, dim=1
        ).store(
            tle.gpu.set_layout(
                (c.to(tl.float32) * s03[:, None]).to(tl.bfloat16),
                tle.gpu.BlockEncoding([1, 16], [4, 8], [8, 1], [1, 0]),
            )
        )
        kvn_slot.subslice(V32_HALF_TOKENS, V32_HALF_TOKENS, dim=0).subslice(
            3 * V32_DEQUANT_GROUP, V32_DEQUANT_GROUP, dim=1
        ).store(
            tle.gpu.set_layout(
                (d.to(tl.float32) * s13[:, None]).to(tl.bfloat16),
                tle.gpu.BlockEncoding([1, 16], [4, 8], [8, 1], [1, 0]),
            )
        )

        tle.gpu.async_wait_group(0)

    @triton.jit
    def _v32_producer(
        q_ptr,
        kv_u8,
        indices_ptr,
        TOPK,
        NUM_BLOCKS,
        BLOCKS_PER_CTA,
        NUM_LONG_CTAS,
        stride_page,
        page_arg,
        num_tokens,
        stride_ib,
        stride_isq,
        qn,
        qr,
        kvn,
        kvr,
        mask_smem,
        q_empty,
        kv_full,
        kv_empty,
        NUM_Q_HEADS: tl.constexpr,
        SEQ_Q: tl.constexpr,
        NUM_KV_BUFS: tl.constexpr,
        SCHED_MODE: tl.constexpr,
        IS_POW2_PAGE: tl.constexpr,
    ):
        NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
        WHOLE_BH: tl.constexpr = SCHED_MODE == 0
        q_rows = tl.arange(0, BLOCK_HEADS)[:, None]
        q_nope_cols = tl.arange(0, FULL_HEAD_DIM)[None, :]
        q_rope_cols = tl.arange(0, ROPE_DIM)[None, :]

        blk, blk_end, bh_idx, blk_in_bh = _v32_walk_init(
            NUM_BLOCKS, BLOCKS_PER_CTA, NUM_LONG_CTAS, SCHED_MODE
        )
        seg_idx = 0
        kv_cnt = 0
        while blk < blk_end:
            batch_idx = bh_idx // (SEQ_Q * NUM_HEAD_BLOCKS)
            rest = bh_idx % (SEQ_Q * NUM_HEAD_BLOCKS)
            seq_q_idx = rest // NUM_HEAD_BLOCKS
            head_block_idx = rest % NUM_HEAD_BLOCKS
            seg_len = (
                NUM_BLOCKS if WHOLE_BH else min(NUM_BLOCKS - blk_in_bh, blk_end - blk)
            )

            q_row0 = (batch_idx * SEQ_Q + seq_q_idx) * NUM_Q_HEADS + (
                head_block_idx * BLOCK_HEADS
            )
            tle.gpu.barrier_wait(q_empty[0], phaseIdx=seg_idx)
            q_base = q_ptr + tl.multiple_of(
                q_row0.to(tl.int64) * V32_QK_DIM, V32_QK_DIM
            )
            # Overlap Q NoPE + RoPE cp.async with block 0's _dequant_store_v32.
            tle.gpu.copy(
                q_base + q_rows * V32_QK_DIM + q_nope_cols,
                qn.slot(0),
                [BLOCK_HEADS, FULL_HEAD_DIM],
                is_async=True,
            )
            tle.gpu.copy(
                q_base + q_rows * V32_QK_DIM + (FULL_HEAD_DIM + q_rope_cols),
                qr.slot(0),
                [BLOCK_HEADS, ROPE_DIM],
                is_async=True,
            )
            tle.gpu.async_commit_group()

            token_base = (
                indices_ptr
                + batch_idx.to(tl.int64) * stride_ib
                + seq_q_idx.to(tl.int64) * stride_isq
            )
            for i in range(seg_len):
                buf = kv_cnt % NUM_KV_BUFS
                cycle = kv_cnt // NUM_KV_BUFS
                tle.gpu.barrier_wait(kv_empty[buf], phaseIdx=cycle)
                _dequant_store_v32(
                    kvn.slot(buf),
                    kvr.slot(buf),
                    mask_smem.slot(buf),
                    token_base,
                    blk_in_bh + i,
                    TOPK,
                    kv_u8,
                    stride_page,
                    page_arg,
                    num_tokens,
                    IS_POW2_PAGE,
                )
                tle.gpu.barrier_arrive(kv_full[buf], phaseIdx=cycle)
                kv_cnt += 1

            if WHOLE_BH:
                blk += 1
                bh_idx += 1
            else:
                blk += seg_len
                bh_idx += 1
                blk_in_bh = 0
            seg_idx += 1

    @triton.jit
    def _v32_consumer0(
        o_ptr,
        attn_sink_ptr,
        lse_ptr,
        o_part_ptr,
        lse_part_ptr,
        sm_scale,
        NUM_BLOCKS,
        BLOCKS_PER_CTA,
        NUM_LONG_CTAS,
        stride_lse_batch,
        stride_lse_head,
        qn,
        qr,
        kvn,
        kvr,
        mask_smem,
        p_smem,
        alpha_smem,
        o_scale_smem,
        q_empty,
        kv_full,
        kv_empty,
        p_full,
        p_empty,
        o_scale_full,
        o_scale_empty,
        NUM_Q_HEADS: tl.constexpr,
        SEQ_Q: tl.constexpr,
        HAVE_SINK: tl.constexpr,
        NUM_KV_BUFS: tl.constexpr,
        SCHED_MODE: tl.constexpr,
        PARTITION_ID: tl.constexpr,
    ):
        NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
        WHOLE_BH: tl.constexpr = SCHED_MODE == 0
        pid = tl.program_id(0)
        head_offs = tl.arange(0, BLOCK_HEADS)
        dim_offs = tl.arange(0, QUARTER_HEAD_DIM)

        blk, blk_end, bh_idx, blk_in_bh = _v32_walk_init(
            NUM_BLOCKS, BLOCKS_PER_CTA, NUM_LONG_CTAS, SCHED_MODE
        )
        seg_idx = 0
        kv_cnt = 0
        p_cnt = 0
        while blk < blk_end:
            batch_idx = bh_idx // (SEQ_Q * NUM_HEAD_BLOCKS)
            rest = bh_idx % (SEQ_Q * NUM_HEAD_BLOCKS)
            seq_q_idx = rest // NUM_HEAD_BLOCKS
            head_block_idx = rest % NUM_HEAD_BLOCKS
            seg_len = (
                NUM_BLOCKS if WHOLE_BH else min(NUM_BLOCKS - blk_in_bh, blk_end - blk)
            )

            m_i = tl.full([BLOCK_HEADS], -1e30, tl.float32)
            l_i = tl.zeros([BLOCK_HEADS], tl.float32)
            acc0 = tl.zeros([BLOCK_HEADS, QUARTER_HEAD_DIM], tl.float32)
            acc1 = tl.zeros([BLOCK_HEADS, QUARTER_HEAD_DIM], tl.float32)

            for i in range(seg_len):
                buf = kv_cnt % NUM_KV_BUFS
                cycle = kv_cnt // NUM_KV_BUFS
                tle.gpu.barrier_wait(kv_full[buf], phaseIdx=cycle)
                qk = tle.gpu.wgmma(
                    qn.slot(0), kvn.slot(buf), out_dtype=tl.float32, trans_b=True
                )
                qk = tle.gpu.wgmma(
                    qr.slot(0), kvr.slot(buf), qk, out_dtype=tl.float32, trans_b=True
                )
                qk = tle.gpu.wgmma_wait(0, qk)

                addmask = mask_smem.slot(buf).load()
                qk = qk * (sm_scale * LOG2E) + addmask[None, :]

                m_new = tl.maximum(m_i, tl.max(qk, 1))
                p = tl.math.exp2(qk - m_new[:, None])
                alpha = tl.math.exp2(m_i - m_new)
                l_i = l_i * alpha + tl.sum(p, 1)
                m_i = m_new
                p_bf16 = p.to(tl.bfloat16)

                acc0 = acc0 * alpha[:, None]
                acc1 = acc1 * alpha[:, None]
                acc0 = tle.gpu.wgmma(
                    p_bf16, kvn.slot(buf).subslice(0, QUARTER_HEAD_DIM, dim=1), acc0
                )
                acc1 = tle.gpu.wgmma(
                    p_bf16,
                    kvn.slot(buf).subslice(QUARTER_HEAD_DIM, QUARTER_HEAD_DIM, dim=1),
                    acc1,
                )

                tle.gpu.barrier_wait(p_empty[0], phaseIdx=p_cnt)
                alpha_smem.slot(0).store(alpha)
                p_smem.slot(0).store(p_bf16)
                tle.gpu.barrier_arrive(p_full[0], phaseIdx=p_cnt)
                p_cnt += 1

                acc0 = tle.gpu.wgmma_wait(0, acc0)
                acc1 = tle.gpu.wgmma_wait(0, acc1)
                tle.gpu.barrier_arrive(kv_empty[buf], phaseIdx=cycle)
                kv_cnt += 1

            tle.gpu.barrier_arrive(q_empty[0], phaseIdx=seg_idx)

            empty = l_i == 0.0
            l_safe = tl.where(empty, 1.0, l_i)
            lse_val = m_i * LN2 + tl.log(l_safe)
            full_bh = True if WHOLE_BH else (seg_len == NUM_BLOCKS)
            if full_bh:
                tl.store(
                    lse_ptr
                    + batch_idx * stride_lse_batch
                    + (head_block_idx * BLOCK_HEADS + head_offs) * stride_lse_head
                    + seq_q_idx,
                    tl.where(empty, float("inf"), lse_val),
                )
                if HAVE_SINK:
                    sink = tl.load(
                        attn_sink_ptr + head_block_idx * BLOCK_HEADS + head_offs
                    )
                    sink_scale = tl.where(
                        sink == float("inf"),
                        0.0,
                        1.0 / (1.0 + tl.exp(sink - lse_val)),
                    )
                    factor = sink_scale / l_safe
                else:
                    factor = 1.0 / l_safe
                factor = tl.where(empty, 0.0, factor)
            else:
                part_row = (pid * 2 + tl.where(seg_idx == 0, 0, 1)) * BLOCK_HEADS
                tl.store(
                    lse_part_ptr + part_row + head_offs,
                    tl.where(empty, float("-inf"), lse_val),
                )
                factor = tl.where(empty, 0.0, 1.0 / l_safe)

            tle.gpu.barrier_wait(o_scale_empty[0], phaseIdx=seg_idx)
            o_scale_smem.slot(0).store(factor)
            tle.gpu.barrier_arrive(o_scale_full[0], phaseIdx=seg_idx)

            out0 = acc0 * factor[:, None]
            out1 = acc1 * factor[:, None]
            if full_bh:
                q_row0 = (batch_idx * SEQ_Q + seq_q_idx) * NUM_Q_HEADS + (
                    head_block_idx * BLOCK_HEADS
                )
                o_out_base = (
                    o_ptr
                    + tl.multiple_of(q_row0.to(tl.int64) * FULL_HEAD_DIM, FULL_HEAD_DIM)
                    + head_offs[:, None] * FULL_HEAD_DIM
                )
                tl.store(
                    o_out_base + dim_offs[None, :],
                    out0.to(tl.bfloat16),
                    cache_modifier=".cs",
                )
                tl.store(
                    o_out_base + QUARTER_HEAD_DIM + dim_offs[None, :],
                    out1.to(tl.bfloat16),
                    cache_modifier=".cs",
                )
            else:
                part_row = (pid * 2 + tl.where(seg_idx == 0, 0, 1)) * BLOCK_HEADS
                o_part_base = (
                    o_part_ptr
                    + (part_row + head_offs[:, None]).to(tl.int64) * FULL_HEAD_DIM
                )
                tl.store(o_part_base + dim_offs[None, :], out0)
                tl.store(o_part_base + QUARTER_HEAD_DIM + dim_offs[None, :], out1)

            if WHOLE_BH:
                blk += 1
                bh_idx += 1
            else:
                blk += seg_len
                bh_idx += 1
                blk_in_bh = 0
            seg_idx += 1

    @triton.jit
    def _v32_consumer1(
        o_ptr,
        o_part_ptr,
        NUM_BLOCKS,
        BLOCKS_PER_CTA,
        NUM_LONG_CTAS,
        kvn,
        p_smem,
        alpha_smem,
        o_scale_smem,
        kv_full,
        kv_empty,
        p_full,
        p_empty,
        o_scale_full,
        o_scale_empty,
        NUM_Q_HEADS: tl.constexpr,
        SEQ_Q: tl.constexpr,
        NUM_KV_BUFS: tl.constexpr,
        SCHED_MODE: tl.constexpr,
        PARTITION_ID: tl.constexpr,
    ):
        NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
        WHOLE_BH: tl.constexpr = SCHED_MODE == 0
        pid = tl.program_id(0)
        head_offs = tl.arange(0, BLOCK_HEADS)
        dim_offs = tl.arange(0, QUARTER_HEAD_DIM)

        blk, blk_end, bh_idx, blk_in_bh = _v32_walk_init(
            NUM_BLOCKS, BLOCKS_PER_CTA, NUM_LONG_CTAS, SCHED_MODE
        )
        seg_idx = 0
        kv_cnt = 0
        p_cnt = 0
        while blk < blk_end:
            batch_idx = bh_idx // (SEQ_Q * NUM_HEAD_BLOCKS)
            rest = bh_idx % (SEQ_Q * NUM_HEAD_BLOCKS)
            seq_q_idx = rest // NUM_HEAD_BLOCKS
            head_block_idx = rest % NUM_HEAD_BLOCKS
            seg_len = (
                NUM_BLOCKS if WHOLE_BH else min(NUM_BLOCKS - blk_in_bh, blk_end - blk)
            )

            acc0 = tl.zeros([BLOCK_HEADS, QUARTER_HEAD_DIM], tl.float32)
            acc1 = tl.zeros([BLOCK_HEADS, QUARTER_HEAD_DIM], tl.float32)

            for i in range(seg_len):
                buf = kv_cnt % NUM_KV_BUFS
                cycle = kv_cnt // NUM_KV_BUFS
                tle.gpu.barrier_wait(kv_full[buf], phaseIdx=cycle)
                tle.gpu.barrier_wait(p_full[0], phaseIdx=p_cnt)
                alpha = alpha_smem.slot(0).load()
                acc0 = acc0 * alpha[:, None]
                acc1 = acc1 * alpha[:, None]
                acc0 = tle.gpu.wgmma(
                    p_smem.slot(0),
                    kvn.slot(buf).subslice(HALF_HEAD_DIM, QUARTER_HEAD_DIM, dim=1),
                    acc0,
                )
                acc1 = tle.gpu.wgmma(
                    p_smem.slot(0),
                    kvn.slot(buf).subslice(
                        HALF_HEAD_DIM + QUARTER_HEAD_DIM, QUARTER_HEAD_DIM, dim=1
                    ),
                    acc1,
                )
                acc0 = tle.gpu.wgmma_wait(0, acc0)
                acc1 = tle.gpu.wgmma_wait(0, acc1)
                tle.gpu.barrier_arrive(p_empty[0], phaseIdx=p_cnt)
                p_cnt += 1
                tle.gpu.barrier_arrive(kv_empty[buf], phaseIdx=cycle)
                kv_cnt += 1

            tle.gpu.barrier_wait(o_scale_full[0], phaseIdx=seg_idx)
            factor = o_scale_smem.slot(0).load()
            tle.gpu.barrier_arrive(o_scale_empty[0], phaseIdx=seg_idx)

            out0 = acc0 * factor[:, None]
            out1 = acc1 * factor[:, None]
            full_bh = True if WHOLE_BH else (seg_len == NUM_BLOCKS)
            if full_bh:
                q_row0 = (batch_idx * SEQ_Q + seq_q_idx) * NUM_Q_HEADS + (
                    head_block_idx * BLOCK_HEADS
                )
                o_out_base = (
                    o_ptr
                    + tl.multiple_of(q_row0.to(tl.int64) * FULL_HEAD_DIM, FULL_HEAD_DIM)
                    + head_offs[:, None] * FULL_HEAD_DIM
                )
                tl.store(
                    o_out_base + HALF_HEAD_DIM + dim_offs[None, :],
                    out0.to(tl.bfloat16),
                    cache_modifier=".cs",
                )
                tl.store(
                    o_out_base + (HALF_HEAD_DIM + QUARTER_HEAD_DIM) + dim_offs[None, :],
                    out1.to(tl.bfloat16),
                    cache_modifier=".cs",
                )
            else:
                part_row = (pid * 2 + tl.where(seg_idx == 0, 0, 1)) * BLOCK_HEADS
                o_part_base = (
                    o_part_ptr
                    + (part_row + head_offs[:, None]).to(tl.int64) * FULL_HEAD_DIM
                )
                tl.store(o_part_base + HALF_HEAD_DIM + dim_offs[None, :], out0)
                tl.store(
                    o_part_base
                    + (HALF_HEAD_DIM + QUARTER_HEAD_DIM)
                    + dim_offs[None, :],
                    out1,
                )

            if WHOLE_BH:
                blk += 1
                bh_idx += 1
            else:
                blk += seg_len
                bh_idx += 1
                blk_in_bh = 0
            seg_idx += 1

    @triton.jit(
        do_not_specialize=[
            "TOPK",
            "NUM_BLOCKS",
            "BLOCKS_PER_CTA",
            "NUM_LONG_CTAS",
            "stride_page",
            "page_arg",
            "num_tokens",
            "stride_ib",
            "stride_isq",
            "stride_lse_batch",
            "stride_lse_head",
        ]
    )
    def _sparse_decode_v32_tle_kernel(
        q_ptr,
        o_ptr,
        kv_u8,
        indices_ptr,
        attn_sink_ptr,
        lse_ptr,
        o_part_ptr,
        lse_part_ptr,
        sm_scale,
        TOPK,
        NUM_BLOCKS,
        BLOCKS_PER_CTA,
        NUM_LONG_CTAS,
        stride_page,
        page_arg,
        num_tokens,
        stride_ib,
        stride_isq,
        stride_lse_batch,
        stride_lse_head,
        NUM_Q_HEADS: tl.constexpr,
        SEQ_Q: tl.constexpr,
        HAVE_SINK: tl.constexpr,
        NUM_KV_BUFS: tl.constexpr,
        SCHED_MODE: tl.constexpr,
        IS_POW2_PAGE: tl.constexpr,
        C0_REGS: tl.constexpr,
        C1_REGS: tl.constexpr,
    ):
        qn = tle.gpu.alloc(
            [1, BLOCK_HEADS, FULL_HEAD_DIM],
            dtype=tl.bfloat16,
            layout=None,
            scope=tle.gpu.smem,
        )
        qr = tle.gpu.alloc(
            [1, BLOCK_HEADS, ROPE_DIM],
            dtype=tl.bfloat16,
            layout=None,
            scope=tle.gpu.smem,
        )
        kvn = tle.gpu.alloc(
            [NUM_KV_BUFS, BLOCK_TOKENS, FULL_HEAD_DIM],
            dtype=tl.bfloat16,
            layout=None,
            scope=tle.gpu.smem,
        )
        kvr = tle.gpu.alloc(
            [NUM_KV_BUFS, BLOCK_TOKENS, ROPE_DIM],
            dtype=tl.bfloat16,
            layout=None,
            scope=tle.gpu.smem,
        )
        p_smem = tle.gpu.alloc(
            [1, BLOCK_HEADS, BLOCK_TOKENS],
            dtype=tl.bfloat16,
            layout=None,
            scope=tle.gpu.smem,
        )
        alpha_smem = tle.gpu.alloc(
            [1, BLOCK_HEADS],
            dtype=tl.float32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        o_scale_smem = tle.gpu.alloc(
            [1, BLOCK_HEADS],
            dtype=tl.float32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        mask_smem = tle.gpu.alloc(
            [NUM_KV_BUFS, BLOCK_TOKENS],
            dtype=tl.float32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )

        q_empty = tle.gpu.alloc_barriers(
            num_barriers=1, arrive_count=1, init=tle.gpu.READY
        )
        kv_full = tle.gpu.alloc_barriers(num_barriers=NUM_KV_BUFS, arrive_count=1)
        kv_empty = tle.gpu.alloc_barriers(
            num_barriers=NUM_KV_BUFS, arrive_count=2, init=tle.gpu.READY
        )
        p_full = tle.gpu.alloc_barriers(num_barriers=1, arrive_count=1)
        p_empty = tle.gpu.alloc_barriers(
            num_barriers=1, arrive_count=1, init=tle.gpu.READY
        )
        o_scale_full = tle.gpu.alloc_barriers(num_barriers=1, arrive_count=1)
        o_scale_empty = tle.gpu.alloc_barriers(
            num_barriers=1, arrive_count=1, init=tle.gpu.READY
        )

        tle.gpu.warp_specialize(
            [
                (
                    _v32_producer,
                    (
                        q_ptr,
                        kv_u8,
                        indices_ptr,
                        TOPK,
                        NUM_BLOCKS,
                        BLOCKS_PER_CTA,
                        NUM_LONG_CTAS,
                        stride_page,
                        page_arg,
                        num_tokens,
                        stride_ib,
                        stride_isq,
                        qn,
                        qr,
                        kvn,
                        kvr,
                        mask_smem,
                        q_empty,
                        kv_full,
                        kv_empty,
                        NUM_Q_HEADS,
                        SEQ_Q,
                        NUM_KV_BUFS,
                        SCHED_MODE,
                        IS_POW2_PAGE,
                    ),
                ),
                (
                    _v32_consumer0,
                    (
                        o_ptr,
                        attn_sink_ptr,
                        lse_ptr,
                        o_part_ptr,
                        lse_part_ptr,
                        sm_scale,
                        NUM_BLOCKS,
                        BLOCKS_PER_CTA,
                        NUM_LONG_CTAS,
                        stride_lse_batch,
                        stride_lse_head,
                        qn,
                        qr,
                        kvn,
                        kvr,
                        mask_smem,
                        p_smem,
                        alpha_smem,
                        o_scale_smem,
                        q_empty,
                        kv_full,
                        kv_empty,
                        p_full,
                        p_empty,
                        o_scale_full,
                        o_scale_empty,
                        NUM_Q_HEADS,
                        SEQ_Q,
                        HAVE_SINK,
                        NUM_KV_BUFS,
                        SCHED_MODE,
                        1,
                    ),
                ),
                (
                    _v32_consumer1,
                    (
                        o_ptr,
                        o_part_ptr,
                        NUM_BLOCKS,
                        BLOCKS_PER_CTA,
                        NUM_LONG_CTAS,
                        kvn,
                        p_smem,
                        alpha_smem,
                        o_scale_smem,
                        kv_full,
                        kv_empty,
                        p_full,
                        p_empty,
                        o_scale_full,
                        o_scale_empty,
                        NUM_Q_HEADS,
                        SEQ_Q,
                        NUM_KV_BUFS,
                        SCHED_MODE,
                        2,
                    ),
                ),
            ],
            [4, 4],
            [C0_REGS, C1_REGS],
        )


def can_use_v32_tle(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
) -> bool:
    """Whether the warp-specialized V32 TLE kernel can serve this call."""
    if not _HAS_V32_TLE or not _is_hopper():
        return False
    if q.dtype != torch.bfloat16 or q.shape[-1] != V32_QK_DIM.value:
        return False
    if q.shape[0] <= 0 or q.shape[2] % BLOCK_HEADS.value != 0:
        return False
    if indices.shape[-1] <= 0 or indices.shape[-1] % BLOCK_TOKENS.value != 0:
        return False
    if not (out.is_contiguous() and lse.is_contiguous()):
        return False
    if kv.dtype not in (torch.uint8, torch.float8_e4m3fn):
        return False
    if kv.shape[-1] != V32_TOKEN_BYTES.value:
        return False
    return (
        kv.stride(-1) == 1
        and kv.stride(1) == V32_TOKEN_BYTES.value
        and kv.stride(0) % 16 == 0
        and kv.data_ptr() % 16 == 0
    )


def _plan_v32_schedule(num_bh: int, num_blocks: int, num_sms: int):
    total_blocks = num_bh * num_blocks
    cdiv_bh_sms = (num_bh + num_sms - 1) // num_sms
    cdiv_tot_sms = (total_blocks + num_sms - 1) // num_sms
    whole_ok = num_blocks <= 2 or cdiv_bh_sms * num_blocks <= cdiv_tot_sms + 4
    splits_per_bh = min(num_blocks, num_sms // num_bh) if num_bh * 2 <= num_sms else 1
    uniform_ok = (
        splits_per_bh >= 2
        and (num_blocks + splits_per_bh - 1) // splits_per_bh <= cdiv_tot_sms + 3
    )
    if whole_ok:
        grid_ctas = min(num_sms, num_bh)
        return 0, grid_ctas, num_bh // grid_ctas, num_bh % grid_ctas, True
    if uniform_ok:
        return 1, num_bh * splits_per_bh, splits_per_bh, 0, False
    grid_ctas = min(num_sms, total_blocks)
    blocks_per_cta = total_blocks // grid_ctas
    num_long_ctas = total_blocks % grid_ctas
    all_direct = num_blocks == 1 or (
        num_long_ctas == 0 and blocks_per_cta % num_blocks == 0
    )
    return 2, grid_ctas, blocks_per_cta, num_long_ctas, all_direct


def sparse_decode_v32_tle(q, kv, indices, out, lse, attn_sink, softmax_scale):
    batch, seq_q, num_q_heads, _ = q.shape
    if not q.is_contiguous():
        q = q.contiguous()
    if indices.stride(-1) != 1:
        indices = indices.contiguous()

    topk = indices.shape[-1]
    num_pages, page_size = kv.shape[0], kv.shape[1]
    stride_page = kv.stride(0)
    num_tokens = num_pages * page_size
    kv_u8 = kv if kv.dtype is torch.uint8 else kv.view(torch.uint8)

    dev_idx = q.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()

    is_pow2_page = _is_pow2(page_size)
    page_arg = page_size.bit_length() - 1 if is_pow2_page else page_size

    num_head_blocks = num_q_heads >> 6
    num_blocks = topk >> 6
    num_bh = batch * seq_q * num_head_blocks
    num_sms = _get_num_sms(dev_idx)

    sched_mode, grid_ctas, blocks_per_cta, num_long_ctas, all_direct = (
        _plan_v32_schedule(num_bh, num_blocks, num_sms)
    )
    if all_direct:
        o_part, lse_part = lse, lse
    else:
        o_part, lse_part = _get_scratch(q.device, dev_idx, grid_ctas)

    has_sink = attn_sink is not None
    sink_t = attn_sink if has_sink else lse
    ptrs_aligned = (
        (
            q.data_ptr()
            | out.data_ptr()
            | kv_u8.data_ptr()
            | indices.data_ptr()
            | sink_t.data_ptr()
            | lse.data_ptr()
            | o_part.data_ptr()
            | lse_part.data_ptr()
        )
        & 15
    ) == 0

    main_args = (
        q,
        out,
        kv_u8,
        indices,
        sink_t,
        lse,
        o_part,
        lse_part,
        float(softmax_scale),
        topk,
        num_blocks,
        blocks_per_cta,
        num_long_ctas,
        stride_page,
        page_arg,
        num_tokens,
        indices.stride(0),
        indices.stride(1),
        lse.stride(0),
        lse.stride(1),
    )
    main_constexprs = {
        "NUM_Q_HEADS": num_q_heads,
        "SEQ_Q": seq_q,
        "HAVE_SINK": has_sink,
        "NUM_KV_BUFS": 2,
        "SCHED_MODE": sched_mode,
        "IS_POW2_PAGE": is_pow2_page,
        "C0_REGS": DEFAULT_C0_REGS,
        "C1_REGS": DEFAULT_C1_REGS,
    }
    _launch_cached(
        "v32_main",
        _sparse_decode_v32_tle_kernel,
        grid_ctas,
        dev_idx,
        ptrs_aligned,
        main_args,
        main_constexprs,
        tuple(main_constexprs.values()),
        num_warps=8,
    )

    if not all_direct:
        total_heads = batch * seq_q * num_q_heads
        if total_heads >= num_sms * 4:
            heads_per_cta = 4
        elif total_heads >= num_sms * 2:
            heads_per_cta = 2
        else:
            heads_per_cta = 1
        combine_grid = total_heads // heads_per_cta
        max_splits = blocks_per_cta if sched_mode == 1 else min(grid_ctas, num_blocks)
        block_splits = triton.next_power_of_2(max(max_splits, 2))
        combine_args = (
            o_part,
            lse_part,
            sink_t,
            out,
            lse,
            indices,
            indices,
            indices,
            num_q_heads,
            seq_q,
            num_head_blocks,
            num_blocks,
            num_blocks,
            blocks_per_cta,
            num_long_ctas,
            num_bh,
        )
        combine_constexprs = {
            "HEADS_PER_CTA": heads_per_cta,
            "BLOCK_SPLITS": block_splits,
            "HAVE_SINK": has_sink,
            "HAVE_TOPK_LEN": False,
            "HAVE_EXTRA": False,
            "HAVE_EXTRA_TOPK_LEN": False,
            "UNIFORM_SPLIT": sched_mode == 1,
            "DYNAMIC_SCHED": False,
        }
        _launch_cached(
            "v32_combine",
            _splitkv_combine_kernel,
            combine_grid,
            dev_idx,
            ptrs_aligned,
            combine_args,
            combine_constexprs,
            tuple(combine_constexprs.values()),
            num_warps=4,
        )


def sparse_decode_v32(q, kv, indices, out, lse, attn_sink, softmax_scale):
    batch, seq_q, heads, _ = q.shape
    if batch == 0 or seq_q == 0:
        return
    if (
        _HAS_V32_TLE
        and triton.runtime.driver.active.get_current_target().backend == "cuda"
        and can_use_v32_tle(q, kv, indices, out, lse)
    ):
        sparse_decode_v32_tle(q, kv, indices, out, lse, attn_sink, softmax_scale)
        return
    topk = indices.shape[-1]
    splits = min(triton.cdiv(topk, 64), triton.cdiv(256, batch * seq_q))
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
        kv.stride(-1) == 1
        and kv.stride(1) % 4 == 0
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
        kv.stride(1),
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
