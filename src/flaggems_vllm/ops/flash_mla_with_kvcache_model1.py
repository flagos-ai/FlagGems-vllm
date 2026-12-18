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

"""FlagTree TLE warp-specialized SM90 kernel for MODEL1 FP8 sparse MLA decode."""

import logging

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
import triton.language.core as tlc

from flaggems_vllm.utils.device_info import get_device_capability

logger = logging.getLogger(__name__)

# MODEL1 geometry (tl.constexpr so device code can reference directly).
FULL_HEAD_DIM = tl.constexpr(512)  # d_qk == d_v
HALF_HEAD_DIM = tl.constexpr(256)  # consumer0 owns [0:256), consumer1 [256:512)
QUARTER_HEAD_DIM = tl.constexpr(128)  # split PV tile width per wgmma
NOPE_DIM = tl.constexpr(448)  # fp8 NoPE dims; [448:512) is the bf16 RoPE part
ROPE_DIM = tl.constexpr(64)  # FULL_HEAD_DIM - NOPE_DIM
DEQUANT_GROUP = tl.constexpr(64)  # columns the producer dequantizes per step
BLOCK_HEADS = tl.constexpr(64)  # Q/O rows per head-block tile
BLOCK_TOKENS = tl.constexpr(64)  # KV tokens per block (FlashMLA TOPK_BLOCK_SIZE)
TOKEN_BYTES = tl.constexpr(576)  # fp8 NoPE (448 B) + bf16 RoPE (128 B) per token
PAGE_TOKEN_BYTES = 584  # per-token page footprint incl. the 8 scale bytes
LOG2E = tl.constexpr(1.4426950408889634)
LN2 = tl.constexpr(0.6931471805599453)

MIN_BLOCKS_FOR_DYNAMIC_SCHED = 8

# 16-warp CTA (8 producer, 4 consumer0, 4 consumer1):
# 240*4 + 160*4 + 56*8 = 2048 warp-regs = 65536 regs/SM.
DEFAULT_C0_REGS = 240
DEFAULT_C1_REGS = 160

_NUM_SMS_CACHE: dict[int, int] = {}
_SCRATCH_POOL: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_COMPILED_CACHE: dict[tuple, object] = {}
_RUNNER_CACHE: dict[tuple, object] = {}
_IS_HOPPER_CACHE: bool | None = None


@tlc.builtin
def tle_subslice(buf, offsets, shape, _semantic=None):
    """Preserve the sparse MLA 2-D view ABI using TLE's native shared views."""
    rows = buf.subslice(offsets[0], shape[0], dim=0, _semantic=_semantic)
    return rows.subslice(offsets[1], shape[1], dim=1, _semantic=_semantic)


def _is_hopper() -> bool:
    global _IS_HOPPER_CACHE
    if _IS_HOPPER_CACHE is None:
        major, _ = get_device_capability()
        _IS_HOPPER_CACHE = major == 9
    return _IS_HOPPER_CACHE


def _get_num_sms(dev_idx: int) -> int:
    num_sms = _NUM_SMS_CACHE.get(dev_idx)
    if num_sms is None:
        num_sms = torch.cuda.get_device_properties(dev_idx).multi_processor_count
        _NUM_SMS_CACHE[dev_idx] = num_sms
    return num_sms


def _get_scratch(
    device: torch.device, dev_idx: int, grid_ctas: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.cuda.is_current_stream_capturing():
        o_part = torch.empty(
            grid_ctas,
            2,
            BLOCK_HEADS.value,
            FULL_HEAD_DIM.value,
            dtype=torch.float32,
            device=device,
        )
        lse_part = torch.empty(
            grid_ctas, 2, BLOCK_HEADS.value, dtype=torch.float32, device=device
        )
        return o_part, lse_part
    entry = _SCRATCH_POOL.get(dev_idx)
    if entry is None or entry[0].shape[0] < grid_ctas:
        cap = max(grid_ctas, _get_num_sms(dev_idx))
        o_part = torch.empty(
            cap,
            2,
            BLOCK_HEADS.value,
            FULL_HEAD_DIM.value,
            dtype=torch.float32,
            device=device,
        )
        lse_part = torch.empty(
            cap, 2, BLOCK_HEADS.value, dtype=torch.float32, device=device
        )
        entry = (o_part, lse_part)
        _SCRATCH_POOL[dev_idx] = entry
    return entry


# ============================================================================
# Schedule walk (shared by all partitions)
# ============================================================================


@triton.jit
def _cta_of_block(block_idx, blocks_per_cta, num_long_ctas):
    threshold = num_long_ctas * (blocks_per_cta + 1)
    return tl.where(
        block_idx < threshold,
        block_idx // (blocks_per_cta + 1),
        num_long_ctas + (block_idx - threshold) // blocks_per_cta,
    )


@triton.jit
def _seg_valid_blocks(
    batch_idx,
    topk_len_ptr,
    extra_topk_len_ptr,
    NUM_MAIN_BLOCKS,
    NUM_EXTRA_BLOCKS,
    HAVE_TOPK_LEN: tl.constexpr,
    HAVE_EXTRA: tl.constexpr,
    HAVE_EXTRA_TOPK_LEN: tl.constexpr,
):
    """Per-batch-head valid block counts (main, extra)."""
    if HAVE_TOPK_LEN:
        main_len = tl.load(topk_len_ptr + batch_idx)
        n_main = tl.minimum(
            tl.maximum((main_len + BLOCK_TOKENS - 1) // BLOCK_TOKENS, 1),
            NUM_MAIN_BLOCKS,
        )
    else:
        n_main = NUM_MAIN_BLOCKS
    if HAVE_EXTRA:
        if HAVE_EXTRA_TOPK_LEN:
            extra_len = tl.load(extra_topk_len_ptr + batch_idx)
            n_extra = tl.minimum(
                tl.maximum((extra_len + BLOCK_TOKENS - 1) // BLOCK_TOKENS, 0),
                NUM_EXTRA_BLOCKS,
            )
        else:
            n_extra = NUM_EXTRA_BLOCKS
    else:
        n_extra = 0
    return n_main, n_extra


@triton.jit
def _valid_blocks_tile(
    topk_len_ptr,
    extra_topk_len_ptr,
    bh_offs,
    bh_mask,
    BH_PER_BATCH,
    NUM_MAIN_BLOCKS,
    NUM_EXTRA_BLOCKS,
    HAVE_TOPK_LEN: tl.constexpr,
    HAVE_EXTRA_TOPK_LEN: tl.constexpr,
):
    """Vectorized per-bh valid block count for device schedulers."""
    batch_idx = bh_offs // BH_PER_BATCH
    if HAVE_TOPK_LEN:
        main_len = tl.load(topk_len_ptr + batch_idx, mask=bh_mask, other=BLOCK_TOKENS)
        n_main = tl.minimum(
            tl.maximum((main_len + BLOCK_TOKENS - 1) // BLOCK_TOKENS, 1),
            NUM_MAIN_BLOCKS,
        )
    else:
        n_main = tl.zeros_like(bh_offs) + NUM_MAIN_BLOCKS
    if HAVE_EXTRA_TOPK_LEN:
        extra_len = tl.load(extra_topk_len_ptr + batch_idx, mask=bh_mask, other=0)
        n_extra = tl.minimum(
            tl.maximum((extra_len + BLOCK_TOKENS - 1) // BLOCK_TOKENS, 0),
            NUM_EXTRA_BLOCKS,
        )
    else:
        n_extra = tl.zeros_like(bh_offs) + NUM_EXTRA_BLOCKS
    return tl.where(bh_mask, n_main + n_extra, 0)


@triton.jit
def _walk_init(
    sched_ptr,
    topk_len_ptr,
    extra_topk_len_ptr,
    NUM_MAIN_BLOCKS,
    NUM_BLOCKS,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    NUM_BH,
    SEQ_Q: tl.constexpr,
    NUM_HEAD_BLOCKS: tl.constexpr,
    HAVE_TOPK_LEN: tl.constexpr,
    HAVE_EXTRA: tl.constexpr,
    HAVE_EXTRA_TOPK_LEN: tl.constexpr,
    SCHED_MODE: tl.constexpr,
):
    """Per-CTA start state across the five scheduling regimes."""
    pid = tl.program_id(0)
    if SCHED_MODE == 4:
        nctas = tl.num_programs(0)
        extra = tl.where(
            (BLOCKS_PER_CTA & 1) == 0,
            pid < NUM_LONG_CTAS,
            pid >= nctas - NUM_LONG_CTAS,
        )
        return 0, BLOCKS_PER_CTA + tl.where(extra, 1, 0), 0, 0
    if SCHED_MODE == 0:
        bh_start = pid * BLOCKS_PER_CTA + min(pid, NUM_LONG_CTAS)
        bh_cnt = BLOCKS_PER_CTA + tl.where(pid < NUM_LONG_CTAS, 1, 0)
        return bh_start, bh_start + bh_cnt, bh_start, 0
    if SCHED_MODE == 1:
        splits = BLOCKS_PER_CTA
        bh_idx = pid // splits
        sp = pid % splits
        batch_idx = bh_idx // (SEQ_Q * NUM_HEAD_BLOCKS)
        n_main, n_extra = _seg_valid_blocks(
            batch_idx,
            topk_len_ptr,
            extra_topk_len_ptr,
            NUM_MAIN_BLOCKS,
            NUM_BLOCKS - NUM_MAIN_BLOCKS,
            HAVE_TOPK_LEN,
            HAVE_EXTRA,
            HAVE_EXTRA_TOPK_LEN,
        )
        n_valid = n_main + n_extra
        b_per_sp = n_valid // splits
        rem = n_valid - b_per_sp * splits
        blk_in_bh = sp * b_per_sp + min(sp, rem)
        seg_len = b_per_sp + tl.where(sp < rem, 1, 0)
        return 0, seg_len, bh_idx, blk_in_bh
    if SCHED_MODE == 3:
        blocks_per_cta = tl.load(sched_ptr + NUM_BH + 1)
        num_long_ctas = tl.load(sched_ptr + NUM_BH + 2)
    else:
        blocks_per_cta = BLOCKS_PER_CTA
        num_long_ctas = NUM_LONG_CTAS
    blk = pid * blocks_per_cta + min(pid, num_long_ctas)
    blk_end = blk + blocks_per_cta + tl.where(pid < num_long_ctas, 1, 0)
    if SCHED_MODE == 3:
        bh_idx = 0
        blk_in_bh = 0
        if blk < blk_end:
            lo = 0
            hi = NUM_BH
            while lo + 1 < hi:
                mid = (lo + hi) >> 1
                if tl.load(sched_ptr + mid) <= blk:
                    lo = mid
                else:
                    hi = mid
            bh_idx = lo
            blk_in_bh = blk - tl.load(sched_ptr + lo)
    else:
        bh_idx = blk // NUM_BLOCKS
        blk_in_bh = blk - bh_idx * NUM_BLOCKS
    return blk, blk_end, bh_idx, blk_in_bh


# ============================================================================
# Producer (default partition, 8 warps, pure FlagTree TLE)
# ============================================================================


@triton.jit
def _scale_from_u64_f32(scales_u64, i: tl.constexpr):
    """Decode E8M0 scale byte i to FP32 2^(e - 127), including subnormal e == 0."""
    e = (scales_u64 >> (8 * i)).to(tl.int32) & 0xFF
    bits = tl.where(e == 0, 0x00400000, e << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _m1_half_addrs(
    token_base,
    pool_offs,
    kv_len,
    stride_page,
    page_arg,
    num_tokens,
    IS_POW2_PAGE: tl.constexpr,
):
    ids = tl.load(token_base + pool_offs)
    valid = (pool_offs < kv_len) & (ids >= 0) & (ids < num_tokens)
    ids = tl.where(valid, ids, 0)
    if IS_POW2_PAGE:
        page = ids >> page_arg
        page_size = 1 << page_arg
        tok_in_page = ids & (page_size - 1)
    else:
        page_size = page_arg
        page = ids // page_size
        tok_in_page = ids - page * page_size
    tb = tl.multiple_of(page.to(tl.int64) * stride_page + tok_in_page * TOKEN_BYTES, 16)
    sc = (
        page.to(tl.int64) * (stride_page >> 3)
        + page_size * (TOKEN_BYTES // 8)
        + tok_in_page
    )
    return tb, sc, valid


@triton.jit
def _store_m1_128(
    kv_slot,
    row_off: tl.constexpr,
    col_off: tl.constexpr,
    fp8,
    scales_u64,
    c128,
    g0: tl.constexpr,
    g1: tl.constexpr,
):
    sc = tl.where(
        c128 < 64,
        _scale_from_u64_f32(scales_u64, g0)[:, None],
        _scale_from_u64_f32(scales_u64, g1)[:, None],
    )
    dq = tle.gpu.set_layout(
        (fp8.to(tl.float32) * sc).to(tl.bfloat16),
        tle.gpu.BlockEncoding([1, 16], [4, 8], [8, 1], [1, 0]),
    )
    kv_slot.subslice(row_off, 32, dim=0).subslice(col_off, 128, dim=1).store(dq)


@triton.jit
def _dequant_store(
    kv_slot,
    mask_slot,
    token_base,
    blk_in_pool,
    kv_len,
    kv_u8_base,
    stride_page,
    page_arg,
    num_tokens,
    IS_POW2_PAGE: tl.constexpr,
):
    """Gather + dequantize one 64-token MODEL1 block via a 4-slot 128B pure-TLE ring."""
    fp8_base = kv_u8_base.to(tl.pointer_type(tl.float8e4nv))
    scale_i64_base = kv_u8_base.to(tl.pointer_type(tl.int64))
    bf16_base = kv_u8_base.to(tl.pointer_type(tl.bfloat16))

    half_offs = tl.arange(0, 32)
    pool0 = blk_in_pool * BLOCK_TOKENS + half_offs
    pool1 = pool0 + 32
    tb0, sc0, valid0 = _m1_half_addrs(
        token_base, pool0, kv_len, stride_page, page_arg, num_tokens, IS_POW2_PAGE
    )
    tb1, sc1, valid1 = _m1_half_addrs(
        token_base, pool1, kv_len, stride_page, page_arg, num_tokens, IS_POW2_PAGE
    )
    mask_slot.subslice(0, 32, dim=0).store(tl.where(valid0, 0.0, float("-inf")))
    mask_slot.subslice(32, 32, dim=0).store(tl.where(valid1, 0.0, float("-inf")))

    v0 = valid0[:, None]
    v1 = valid1[:, None]
    c64 = tl.arange(0, 64)[None, :]
    c128 = tl.arange(0, 128)[None, :]

    # Async copy BF16 RoPE [32, 64] x 2 so it overlaps FP8 dequantization.
    tle.gpu.copy(
        bf16_base + (tb0 >> 1)[:, None] + (NOPE_DIM // 2 + c64),
        kv_slot.subslice(0, 32, dim=0).subslice(NOPE_DIM, ROPE_DIM, dim=1),
        [32, ROPE_DIM],
        mask=v0,
        other=0.0,
        is_async=True,
    )
    tle.gpu.copy(
        bf16_base + (tb1 >> 1)[:, None] + (NOPE_DIM // 2 + c64),
        kv_slot.subslice(32, 32, dim=0).subslice(NOPE_DIM, ROPE_DIM, dim=1),
        [32, ROPE_DIM],
        mask=v1,
        other=0.0,
        is_async=True,
    )
    tle.gpu.async_commit_group()

    u0 = tl.load(scale_i64_base + sc0, mask=valid0, other=0)
    u1 = tl.load(scale_i64_base + sc1, mask=valid1, other=0)
    a = tl.load(fp8_base + tb0[:, None] + c128, mask=v0, other=0.0)
    b = tl.load(fp8_base + tb1[:, None] + c128, mask=v1, other=0.0)
    c = tl.load(fp8_base + tb0[:, None] + (128 + c128), mask=v0, other=0.0)
    d = tl.load(fp8_base + tb1[:, None] + (128 + c128), mask=v1, other=0.0)

    _store_m1_128(kv_slot, 0, 0, a, u0, c128, 0, 1)
    a = tl.load(fp8_base + tb0[:, None] + (256 + c128), mask=v0, other=0.0)
    _store_m1_128(kv_slot, 32, 0, b, u1, c128, 0, 1)
    b = tl.load(fp8_base + tb1[:, None] + (256 + c128), mask=v1, other=0.0)
    _store_m1_128(kv_slot, 0, 128, c, u0, c128, 2, 3)
    e = tl.load(fp8_base + tb0[:, None] + (384 + c64), mask=v0, other=0.0)
    _store_m1_128(kv_slot, 32, 128, d, u1, c128, 2, 3)
    f = tl.load(fp8_base + tb1[:, None] + (384 + c64), mask=v1, other=0.0)

    _store_m1_128(kv_slot, 0, 256, a, u0, c128, 4, 5)
    _store_m1_128(kv_slot, 32, 256, b, u1, c128, 4, 5)
    s6_0 = _scale_from_u64_f32(u0, 6)[:, None]
    s6_1 = _scale_from_u64_f32(u1, 6)[:, None]
    kv_slot.subslice(0, 32, dim=0).subslice(384, 64, dim=1).store(
        tle.gpu.set_layout(
            (e.to(tl.float32) * s6_0).to(tl.bfloat16),
            tle.gpu.BlockEncoding([1, 8], [4, 8], [8, 1], [1, 0]),
        )
    )
    kv_slot.subslice(32, 32, dim=0).subslice(384, 64, dim=1).store(
        tle.gpu.set_layout(
            (f.to(tl.float32) * s6_1).to(tl.bfloat16),
            tle.gpu.BlockEncoding([1, 8], [4, 8], [8, 1], [1, 0]),
        )
    )
    tle.gpu.async_wait_group(0)


@triton.jit
def _model1_producer(
    q_ptr,
    main_kv_u8,
    indices_ptr,
    extra_kv_u8,
    extra_indices_ptr,
    topk_len_ptr,
    extra_topk_len_ptr,
    sched_ptr,
    TOPK,
    EXTRA_TOPK,
    NUM_MAIN_BLOCKS,
    NUM_BLOCKS,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    NUM_BH,
    main_stride_page,
    main_page_arg,
    main_num_tokens,
    extra_stride_page,
    extra_page_arg,
    extra_num_tokens,
    stride_ib,
    stride_isq,
    stride_eib,
    stride_eisq,
    q,
    kv,
    mask_smem,
    q_empty,
    kv_full,
    kv_empty,
    NUM_Q_HEADS: tl.constexpr,
    SEQ_Q: tl.constexpr,
    HAVE_TOPK_LEN: tl.constexpr,
    HAVE_EXTRA: tl.constexpr,
    HAVE_EXTRA_TOPK_LEN: tl.constexpr,
    NUM_KV_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    IS_POW2_PAGE: tl.constexpr,
):
    NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
    WHOLE_BH: tl.constexpr = SCHED_MODE == 0 or SCHED_MODE == 4
    pid = tl.program_id(0)
    q_rows = tl.arange(0, BLOCK_HEADS)[:, None]
    q_cols = tl.arange(0, FULL_HEAD_DIM)[None, :]
    blk, blk_end, bh_idx, blk_in_bh = _walk_init(
        sched_ptr,
        topk_len_ptr,
        extra_topk_len_ptr,
        NUM_MAIN_BLOCKS,
        NUM_BLOCKS,
        BLOCKS_PER_CTA,
        NUM_LONG_CTAS,
        NUM_BH,
        SEQ_Q,
        NUM_HEAD_BLOCKS,
        HAVE_TOPK_LEN,
        HAVE_EXTRA,
        HAVE_EXTRA_TOPK_LEN,
        SCHED_MODE,
    )
    seg_idx = 0
    kv_cnt = 0
    while blk < blk_end:
        cur_bh = (
            tl.load(sched_ptr + blk * tl.num_programs(0) + pid)
            if SCHED_MODE == 4
            else bh_idx
        )
        batch_idx = cur_bh // (SEQ_Q * NUM_HEAD_BLOCKS)
        rest = cur_bh % (SEQ_Q * NUM_HEAD_BLOCKS)
        seq_q_idx = rest // NUM_HEAD_BLOCKS
        head_block_idx = rest % NUM_HEAD_BLOCKS
        if SCHED_MODE != 2:
            n_main, n_extra = _seg_valid_blocks(
                batch_idx,
                topk_len_ptr,
                extra_topk_len_ptr,
                NUM_MAIN_BLOCKS,
                NUM_BLOCKS - NUM_MAIN_BLOCKS,
                HAVE_TOPK_LEN,
                HAVE_EXTRA,
                HAVE_EXTRA_TOPK_LEN,
            )
            n_seg = n_main + n_extra
        else:
            n_main = NUM_MAIN_BLOCKS
            n_seg = NUM_BLOCKS
        seg_len = n_seg if WHOLE_BH else min(n_seg - blk_in_bh, blk_end - blk)

        q_row0 = (batch_idx * SEQ_Q + seq_q_idx) * NUM_Q_HEADS + (
            head_block_idx * BLOCK_HEADS
        )
        tle.gpu.barrier_wait(q_empty[0], phaseIdx=seg_idx)
        q_base = q_ptr + q_row0.to(tl.int64) * FULL_HEAD_DIM
        # Overlap Q cp.async with block 0's _dequant_store (drains both).
        tle.gpu.copy(
            q_base + q_rows * FULL_HEAD_DIM + q_cols,
            q.slot(0),
            [BLOCK_HEADS, FULL_HEAD_DIM],
            is_async=True,
        )
        tle.gpu.async_commit_group()

        main_tokens = (
            indices_ptr
            + batch_idx.to(tl.int64) * stride_ib
            + seq_q_idx.to(tl.int64) * stride_isq
        )
        main_kv_len = tl.load(topk_len_ptr + batch_idx) if HAVE_TOPK_LEN else TOPK
        extra_tokens = (
            extra_indices_ptr
            + batch_idx.to(tl.int64) * stride_eib
            + seq_q_idx.to(tl.int64) * stride_eisq
        )
        extra_kv_len = (
            tl.load(extra_topk_len_ptr + batch_idx)
            if (HAVE_EXTRA and HAVE_EXTRA_TOPK_LEN)
            else EXTRA_TOPK
        )

        for i in range(seg_len):
            cur_blk = blk_in_bh + i
            buf = kv_cnt % NUM_KV_BUFS
            cycle = kv_cnt // NUM_KV_BUFS
            tle.gpu.barrier_wait(kv_empty[buf], phaseIdx=cycle)
            if HAVE_EXTRA:
                use_main = cur_blk < n_main
                blk_in_pool = tl.where(use_main, cur_blk, cur_blk - n_main)
                tok_base = tl.where(use_main, main_tokens, extra_tokens)
                kv_len = tl.where(use_main, main_kv_len, extra_kv_len)
                kv_u8 = tl.where(use_main, main_kv_u8, extra_kv_u8)
                stride_pg = tl.where(use_main, main_stride_page, extra_stride_page)
                page_arg = tl.where(use_main, main_page_arg, extra_page_arg)
                num_tok = tl.where(use_main, main_num_tokens, extra_num_tokens)
            else:
                blk_in_pool = cur_blk
                tok_base = main_tokens
                kv_len = main_kv_len
                kv_u8 = main_kv_u8
                stride_pg = main_stride_page
                page_arg = main_page_arg
                num_tok = main_num_tokens
            _dequant_store(
                kv.slot(buf),
                mask_smem.slot(buf),
                tok_base,
                blk_in_pool,
                kv_len,
                kv_u8,
                stride_pg,
                page_arg,
                num_tok,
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


# ============================================================================
# Consumers (worker partitions, 4 warps each, flat capture list)
# ============================================================================


@triton.jit
def _store128_v4(o_row, head_offs, col_base, x_f32):
    """Store [64, 128] output tile as two 128-bit streaming [64, 64] stores."""
    c64 = tl.arange(0, 64)[None, :]
    xb = x_f32.to(tl.bfloat16)
    x_lo, x_hi = tl.split(tl.permute(tl.reshape(xb, [64, 2, 64]), [0, 2, 1]))
    x_lo = tle.gpu.set_layout(
        x_lo, tle.gpu.BlockEncoding([2, 8], [4, 8], [4, 1], [1, 0])
    )
    x_hi = tle.gpu.set_layout(
        x_hi, tle.gpu.BlockEncoding([2, 8], [4, 8], [4, 1], [1, 0])
    )
    o_base = o_row + head_offs[:, None] * FULL_HEAD_DIM
    tl.store(o_base + col_base + c64, x_lo, cache_modifier=".cs")
    tl.store(o_base + (col_base + 64) + c64, x_hi, cache_modifier=".cs")


@triton.jit
def _model1_consumer0(
    o_ptr,
    attn_sink_ptr,
    topk_len_ptr,
    extra_topk_len_ptr,
    sched_ptr,
    lse_ptr,
    o_part_ptr,
    lse_part_ptr,
    sm_scale,
    NUM_MAIN_BLOCKS,
    NUM_BLOCKS,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    NUM_BH,
    stride_lse_batch,
    stride_lse_head,
    q,
    kv,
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
    HAVE_TOPK_LEN: tl.constexpr,
    HAVE_EXTRA: tl.constexpr,
    HAVE_EXTRA_TOPK_LEN: tl.constexpr,
    NUM_KV_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    PARTITION_ID: tl.constexpr,
):
    NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
    WHOLE_BH: tl.constexpr = SCHED_MODE == 0 or SCHED_MODE == 4
    pid = tl.program_id(0)
    head_offs = tl.arange(0, BLOCK_HEADS)
    dim_offs = tl.arange(0, QUARTER_HEAD_DIM)

    blk, blk_end, bh_idx, blk_in_bh = _walk_init(
        sched_ptr,
        topk_len_ptr,
        extra_topk_len_ptr,
        NUM_MAIN_BLOCKS,
        NUM_BLOCKS,
        BLOCKS_PER_CTA,
        NUM_LONG_CTAS,
        NUM_BH,
        SEQ_Q,
        NUM_HEAD_BLOCKS,
        HAVE_TOPK_LEN,
        HAVE_EXTRA,
        HAVE_EXTRA_TOPK_LEN,
        SCHED_MODE,
    )
    seg_idx = 0
    kv_cnt = 0
    p_cnt = 0
    while blk < blk_end:
        cur_bh = (
            tl.load(sched_ptr + blk * tl.num_programs(0) + pid)
            if SCHED_MODE == 4
            else bh_idx
        )
        batch_idx = cur_bh // (SEQ_Q * NUM_HEAD_BLOCKS)
        rest = cur_bh % (SEQ_Q * NUM_HEAD_BLOCKS)
        seq_q_idx = rest // NUM_HEAD_BLOCKS
        head_block_idx = rest % NUM_HEAD_BLOCKS
        if SCHED_MODE != 2:
            n_main, n_extra = _seg_valid_blocks(
                batch_idx,
                topk_len_ptr,
                extra_topk_len_ptr,
                NUM_MAIN_BLOCKS,
                NUM_BLOCKS - NUM_MAIN_BLOCKS,
                HAVE_TOPK_LEN,
                HAVE_EXTRA,
                HAVE_EXTRA_TOPK_LEN,
            )
            n_valid = n_main + n_extra
        else:
            n_valid = NUM_BLOCKS
        seg_len = n_valid if WHOLE_BH else min(n_valid - blk_in_bh, blk_end - blk)

        m_i = tl.full([BLOCK_HEADS], -1e30, tl.float32)
        l_i = tl.zeros([BLOCK_HEADS], tl.float32)
        acc0 = tl.zeros([BLOCK_HEADS, QUARTER_HEAD_DIM], tl.float32)
        acc1 = tl.zeros([BLOCK_HEADS, QUARTER_HEAD_DIM], tl.float32)

        for i in range(seg_len):
            buf = kv_cnt % NUM_KV_BUFS
            cycle = kv_cnt // NUM_KV_BUFS
            tle.gpu.barrier_wait(kv_full[buf], phaseIdx=cycle)
            qk = tle.gpu.wgmma(
                q.slot(0), kv.slot(buf), out_dtype=tl.float32, trans_b=True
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

            # Issue PV_lo WGMMAs first so P/alpha SMEM stores overlap latency.
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc0 = tle.gpu.wgmma(
                p_bf16, kv.slot(buf).subslice(0, QUARTER_HEAD_DIM, dim=1), acc0
            )
            acc1 = tle.gpu.wgmma(
                p_bf16,
                kv.slot(buf).subslice(QUARTER_HEAD_DIM, QUARTER_HEAD_DIM, dim=1),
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
        full_bh = True if WHOLE_BH else (seg_len == n_valid)
        if full_bh:
            tl.store(
                lse_ptr
                + batch_idx * stride_lse_batch
                + (head_block_idx * BLOCK_HEADS + head_offs) * stride_lse_head
                + seq_q_idx,
                tl.where(empty, float("inf"), lse_val),
            )
            if HAVE_SINK:
                sink = tl.load(attn_sink_ptr + head_block_idx * BLOCK_HEADS + head_offs)
                sink_scale = tl.where(
                    sink == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(sink - lse_val))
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
            o_row_ptr = o_ptr + tl.multiple_of(
                q_row0.to(tl.int64) * FULL_HEAD_DIM, FULL_HEAD_DIM
            )
            _store128_v4(o_row_ptr, head_offs, 0, out0)
            _store128_v4(o_row_ptr, head_offs, QUARTER_HEAD_DIM, out1)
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
def _model1_consumer1(
    o_ptr,
    topk_len_ptr,
    extra_topk_len_ptr,
    sched_ptr,
    o_part_ptr,
    NUM_MAIN_BLOCKS,
    NUM_BLOCKS,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    NUM_BH,
    kv,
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
    HAVE_TOPK_LEN: tl.constexpr,
    HAVE_EXTRA: tl.constexpr,
    HAVE_EXTRA_TOPK_LEN: tl.constexpr,
    NUM_KV_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    PARTITION_ID: tl.constexpr,
):
    NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
    WHOLE_BH: tl.constexpr = SCHED_MODE == 0 or SCHED_MODE == 4
    pid = tl.program_id(0)
    head_offs = tl.arange(0, BLOCK_HEADS)
    dim_offs = tl.arange(0, QUARTER_HEAD_DIM)

    blk, blk_end, bh_idx, blk_in_bh = _walk_init(
        sched_ptr,
        topk_len_ptr,
        extra_topk_len_ptr,
        NUM_MAIN_BLOCKS,
        NUM_BLOCKS,
        BLOCKS_PER_CTA,
        NUM_LONG_CTAS,
        NUM_BH,
        SEQ_Q,
        NUM_HEAD_BLOCKS,
        HAVE_TOPK_LEN,
        HAVE_EXTRA,
        HAVE_EXTRA_TOPK_LEN,
        SCHED_MODE,
    )
    seg_idx = 0
    kv_cnt = 0
    p_cnt = 0
    while blk < blk_end:
        cur_bh = (
            tl.load(sched_ptr + blk * tl.num_programs(0) + pid)
            if SCHED_MODE == 4
            else bh_idx
        )
        batch_idx = cur_bh // (SEQ_Q * NUM_HEAD_BLOCKS)
        rest = cur_bh % (SEQ_Q * NUM_HEAD_BLOCKS)
        seq_q_idx = rest // NUM_HEAD_BLOCKS
        head_block_idx = rest % NUM_HEAD_BLOCKS
        if SCHED_MODE != 2:
            n_main, n_extra = _seg_valid_blocks(
                batch_idx,
                topk_len_ptr,
                extra_topk_len_ptr,
                NUM_MAIN_BLOCKS,
                NUM_BLOCKS - NUM_MAIN_BLOCKS,
                HAVE_TOPK_LEN,
                HAVE_EXTRA,
                HAVE_EXTRA_TOPK_LEN,
            )
            n_valid = n_main + n_extra
        else:
            n_valid = NUM_BLOCKS
        seg_len = n_valid if WHOLE_BH else min(n_valid - blk_in_bh, blk_end - blk)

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
                kv.slot(buf).subslice(HALF_HEAD_DIM, QUARTER_HEAD_DIM, dim=1),
                acc0,
            )
            acc1 = tle.gpu.wgmma(
                p_smem.slot(0),
                kv.slot(buf).subslice(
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
        full_bh = True if WHOLE_BH else (seg_len == n_valid)
        if full_bh:
            q_row0 = (batch_idx * SEQ_Q + seq_q_idx) * NUM_Q_HEADS + (
                head_block_idx * BLOCK_HEADS
            )
            o_row_ptr = o_ptr + tl.multiple_of(
                q_row0.to(tl.int64) * FULL_HEAD_DIM, FULL_HEAD_DIM
            )
            _store128_v4(o_row_ptr, head_offs, HALF_HEAD_DIM, out0)
            _store128_v4(o_row_ptr, head_offs, HALF_HEAD_DIM + QUARTER_HEAD_DIM, out1)
        else:
            part_row = (pid * 2 + tl.where(seg_idx == 0, 0, 1)) * BLOCK_HEADS
            o_part_base = (
                o_part_ptr
                + (part_row + head_offs[:, None]).to(tl.int64) * FULL_HEAD_DIM
            )
            tl.store(o_part_base + HALF_HEAD_DIM + dim_offs[None, :], out0)
            tl.store(
                o_part_base + (HALF_HEAD_DIM + QUARTER_HEAD_DIM) + dim_offs[None, :],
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


# ============================================================================
# Top-level kernels
# ============================================================================


@triton.jit(
    do_not_specialize=[
        "TOPK",
        "EXTRA_TOPK",
        "NUM_MAIN_BLOCKS",
        "NUM_BLOCKS",
        "BLOCKS_PER_CTA",
        "NUM_LONG_CTAS",
        "NUM_BH",
        "main_stride_page",
        "main_page_arg",
        "main_num_tokens",
        "extra_stride_page",
        "extra_page_arg",
        "extra_num_tokens",
        "stride_indices_batch",
        "stride_indices_seq",
        "stride_extra_indices_batch",
        "stride_extra_indices_seq",
        "stride_lse_batch",
        "stride_lse_head",
    ]
)
def _sparse_decode_model1_tle_kernel(
    q_ptr,
    o_ptr,
    main_kv_u8,
    indices_ptr,
    extra_kv_u8,
    extra_indices_ptr,
    attn_sink_ptr,
    topk_len_ptr,
    extra_topk_len_ptr,
    sched_ptr,
    lse_ptr,
    o_part_ptr,
    lse_part_ptr,
    sm_scale,
    TOPK,
    EXTRA_TOPK,
    NUM_MAIN_BLOCKS,
    NUM_BLOCKS,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    NUM_BH,
    main_stride_page,
    main_page_arg,
    main_num_tokens,
    extra_stride_page,
    extra_page_arg,
    extra_num_tokens,
    stride_indices_batch,
    stride_indices_seq,
    stride_extra_indices_batch,
    stride_extra_indices_seq,
    stride_lse_batch,
    stride_lse_head,
    NUM_Q_HEADS: tl.constexpr,
    SEQ_Q: tl.constexpr,
    HAVE_SINK: tl.constexpr,
    HAVE_TOPK_LEN: tl.constexpr,
    HAVE_EXTRA: tl.constexpr,
    HAVE_EXTRA_TOPK_LEN: tl.constexpr,
    NUM_KV_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    IS_POW2_PAGE: tl.constexpr,
    C0_REGS: tl.constexpr,
    C1_REGS: tl.constexpr,
):
    q = tle.gpu.alloc(
        [1, BLOCK_HEADS, FULL_HEAD_DIM],
        dtype=tl.bfloat16,
        layout=None,
        scope=tle.gpu.smem,
    )
    kv = tle.gpu.alloc(
        [NUM_KV_BUFS, BLOCK_TOKENS, FULL_HEAD_DIM],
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

    q_empty = tle.gpu.alloc_barriers(num_barriers=1, arrive_count=1, init=tle.gpu.READY)
    kv_full = tle.gpu.alloc_barriers(num_barriers=NUM_KV_BUFS, arrive_count=1)
    kv_empty = tle.gpu.alloc_barriers(
        num_barriers=NUM_KV_BUFS, arrive_count=2, init=tle.gpu.READY
    )
    p_full = tle.gpu.alloc_barriers(num_barriers=1, arrive_count=1)
    p_empty = tle.gpu.alloc_barriers(num_barriers=1, arrive_count=1, init=tle.gpu.READY)
    o_scale_full = tle.gpu.alloc_barriers(num_barriers=1, arrive_count=1)
    o_scale_empty = tle.gpu.alloc_barriers(
        num_barriers=1, arrive_count=1, init=tle.gpu.READY
    )

    tle.gpu.warp_specialize(
        [
            (
                _model1_producer,
                (
                    q_ptr,
                    main_kv_u8,
                    indices_ptr,
                    extra_kv_u8,
                    extra_indices_ptr,
                    topk_len_ptr,
                    extra_topk_len_ptr,
                    sched_ptr,
                    TOPK,
                    EXTRA_TOPK,
                    NUM_MAIN_BLOCKS,
                    NUM_BLOCKS,
                    BLOCKS_PER_CTA,
                    NUM_LONG_CTAS,
                    NUM_BH,
                    main_stride_page,
                    main_page_arg,
                    main_num_tokens,
                    extra_stride_page,
                    extra_page_arg,
                    extra_num_tokens,
                    stride_indices_batch,
                    stride_indices_seq,
                    stride_extra_indices_batch,
                    stride_extra_indices_seq,
                    q,
                    kv,
                    mask_smem,
                    q_empty,
                    kv_full,
                    kv_empty,
                    NUM_Q_HEADS,
                    SEQ_Q,
                    HAVE_TOPK_LEN,
                    HAVE_EXTRA,
                    HAVE_EXTRA_TOPK_LEN,
                    NUM_KV_BUFS,
                    SCHED_MODE,
                    IS_POW2_PAGE,
                ),
            ),
            (
                _model1_consumer0,
                (
                    o_ptr,
                    attn_sink_ptr,
                    topk_len_ptr,
                    extra_topk_len_ptr,
                    sched_ptr,
                    lse_ptr,
                    o_part_ptr,
                    lse_part_ptr,
                    sm_scale,
                    NUM_MAIN_BLOCKS,
                    NUM_BLOCKS,
                    BLOCKS_PER_CTA,
                    NUM_LONG_CTAS,
                    NUM_BH,
                    stride_lse_batch,
                    stride_lse_head,
                    q,
                    kv,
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
                    HAVE_TOPK_LEN,
                    HAVE_EXTRA,
                    HAVE_EXTRA_TOPK_LEN,
                    NUM_KV_BUFS,
                    SCHED_MODE,
                    1,
                ),
            ),
            (
                _model1_consumer1,
                (
                    o_ptr,
                    topk_len_ptr,
                    extra_topk_len_ptr,
                    sched_ptr,
                    o_part_ptr,
                    NUM_MAIN_BLOCKS,
                    NUM_BLOCKS,
                    BLOCKS_PER_CTA,
                    NUM_LONG_CTAS,
                    NUM_BH,
                    kv,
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
                    HAVE_TOPK_LEN,
                    HAVE_EXTRA,
                    HAVE_EXTRA_TOPK_LEN,
                    NUM_KV_BUFS,
                    SCHED_MODE,
                    2,
                ),
            ),
        ],
        [4, 4],
        [C0_REGS, C1_REGS],
    )


@triton.jit(
    do_not_specialize=[
        "NUM_MAIN_BLOCKS",
        "NUM_EXTRA_BLOCKS",
        "NUM_BH",
        "NUM_CTAS",
        "BH_PER_BATCH",
    ]
)
def _model1_sched_kernel(
    topk_len_ptr,
    extra_topk_len_ptr,
    sched_ptr,
    NUM_MAIN_BLOCKS,
    NUM_EXTRA_BLOCKS,
    NUM_BH,
    NUM_CTAS,
    BH_PER_BATCH,
    CHUNK: tl.constexpr,
    HAVE_TOPK_LEN: tl.constexpr,
    HAVE_EXTRA_TOPK_LEN: tl.constexpr,
):
    """Single-pass prefix-sum scheduler for variable-length split-KV."""
    running = 0
    num_chunks = (NUM_BH + CHUNK - 1) // CHUNK
    offs = tl.arange(0, CHUNK)
    for c in range(num_chunks):
        bh_offs = c * CHUNK + offs
        bh_mask = bh_offs < NUM_BH
        valid_counts = _valid_blocks_tile(
            topk_len_ptr,
            extra_topk_len_ptr,
            bh_offs,
            bh_mask,
            BH_PER_BATCH,
            NUM_MAIN_BLOCKS,
            NUM_EXTRA_BLOCKS,
            HAVE_TOPK_LEN,
            HAVE_EXTRA_TOPK_LEN,
        )
        prefix_incl = tl.cumsum(valid_counts, 0) + running
        tl.store(sched_ptr + bh_offs, prefix_incl - valid_counts, mask=bh_mask)
        running += tl.sum(valid_counts, 0)

    blocks_per_cta = running // NUM_CTAS
    num_long_ctas = running - blocks_per_cta * NUM_CTAS
    tl.store(sched_ptr + NUM_BH, running)
    tl.store(sched_ptr + NUM_BH + 1, blocks_per_cta)
    tl.store(sched_ptr + NUM_BH + 2, num_long_ctas)


@triton.jit(
    do_not_specialize=[
        "NUM_MAIN_BLOCKS",
        "NUM_EXTRA_BLOCKS",
        "NUM_BH",
        "NUM_CTAS",
        "BH_PER_BATCH",
    ]
)
def _model1_lpt_sched_kernel(
    topk_len_ptr,
    extra_topk_len_ptr,
    sched_ptr,
    NUM_MAIN_BLOCKS,
    NUM_EXTRA_BLOCKS,
    NUM_BH,
    NUM_CTAS,
    BH_PER_BATCH,
    MAX_BH: tl.constexpr,
    HAVE_TOPK_LEN: tl.constexpr,
    HAVE_EXTRA_TOPK_LEN: tl.constexpr,
):
    """Single-CTA Snake-LPT whole-bh scheduler for variable-length decode."""
    offs = tl.arange(0, MAX_BH)
    bh_mask = offs < NUM_BH
    n_valid = _valid_blocks_tile(
        topk_len_ptr,
        extra_topk_len_ptr,
        offs,
        bh_mask,
        BH_PER_BATCH,
        NUM_MAIN_BLOCKS,
        NUM_EXTRA_BLOCKS,
        HAVE_TOPK_LEN,
        HAVE_EXTRA_TOPK_LEN,
    )
    max_blk = NUM_MAIN_BLOCKS + NUM_EXTRA_BLOCKS
    keys = tl.where(bh_mask, ((max_blk - n_valid) << 16) | offs, 0x7FFFFFFF)
    sorted_bh = tl.sort(keys) & 0xFFFF
    wave = offs // NUM_CTAS
    pos = offs - wave * NUM_CTAS
    cta = tl.where((wave & 1) == 0, pos, (NUM_CTAS - 1) - pos)
    tl.store(sched_ptr + wave * NUM_CTAS + cta, sorted_bh, mask=bh_mask)


@triton.jit
def _part_row_idx(
    cta, prefix0, blocks_per_cta, num_long_ctas, h_offs, UNIFORM_SPLIT: tl.constexpr
):
    if UNIFORM_SPLIT:
        return (cta * 2) * BLOCK_HEADS + h_offs
    cta_s = cta * blocks_per_cta + tl.minimum(cta, num_long_ctas)
    return (cta * 2 + tl.where(cta_s >= prefix0, 0, 1)) * BLOCK_HEADS + h_offs


@triton.jit
def _load_o_part(o_part_ptr, row, dim_offs):
    return tl.load(
        o_part_ptr + row[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :]
    )


@triton.jit(
    do_not_specialize=[
        "NUM_Q_HEADS",
        "SEQ_Q",
        "NUM_HEAD_BLOCKS",
        "NUM_MAIN_BLOCKS",
        "NUM_BLOCKS",
        "BLOCKS_PER_CTA",
        "NUM_LONG_CTAS",
        "NUM_BH",
    ]
)
def _splitkv_combine_kernel(
    o_part_ptr,
    lse_part_ptr,
    attn_sink_ptr,
    o_ptr,
    lse_ptr,
    sched_ptr,
    topk_len_ptr,
    extra_topk_len_ptr,
    NUM_Q_HEADS,
    SEQ_Q,
    NUM_HEAD_BLOCKS,
    NUM_MAIN_BLOCKS,
    NUM_BLOCKS,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    NUM_BH,
    HEADS_PER_CTA: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    HAVE_SINK: tl.constexpr,
    HAVE_TOPK_LEN: tl.constexpr,
    HAVE_EXTRA: tl.constexpr,
    HAVE_EXTRA_TOPK_LEN: tl.constexpr,
    UNIFORM_SPLIT: tl.constexpr,
    DYNAMIC_SCHED: tl.constexpr,
):
    """Merge split-KV partial outputs for HEADS_PER_CTA contiguous heads per CTA."""
    GROUPS_PER_BH: tl.constexpr = BLOCK_HEADS // HEADS_PER_CTA
    pid = tl.program_id(0)
    bh_idx = pid // GROUPS_PER_BH
    grp_in_bh = pid % GROUPS_PER_BH

    batch_idx = bh_idx // (SEQ_Q * NUM_HEAD_BLOCKS)
    rest = bh_idx % (SEQ_Q * NUM_HEAD_BLOCKS)
    seq_q_idx = rest // NUM_HEAD_BLOCKS
    head_block_idx = rest % NUM_HEAD_BLOCKS

    if UNIFORM_SPLIT:
        n_main, n_extra = _seg_valid_blocks(
            batch_idx,
            topk_len_ptr,
            extra_topk_len_ptr,
            NUM_MAIN_BLOCKS,
            NUM_BLOCKS - NUM_MAIN_BLOCKS,
            HAVE_TOPK_LEN,
            HAVE_EXTRA,
            HAVE_EXTRA_TOPK_LEN,
        )
        cta_first = bh_idx * BLOCKS_PER_CTA
        num_splits = min(n_main + n_extra, BLOCKS_PER_CTA)
        prefix0 = 0
        blocks_per_cta = BLOCKS_PER_CTA
        num_long_ctas = 0
    elif DYNAMIC_SCHED:
        prefix0 = tl.load(sched_ptr + bh_idx)
        prefix1 = tl.load(sched_ptr + bh_idx + 1)
        blocks_per_cta = tl.load(sched_ptr + NUM_BH + 1)
        num_long_ctas = tl.load(sched_ptr + NUM_BH + 2)
        cta_first = _cta_of_block(prefix0, blocks_per_cta, num_long_ctas)
        cta_last = _cta_of_block(prefix1 - 1, blocks_per_cta, num_long_ctas)
        num_splits = cta_last - cta_first + 1
    else:
        prefix0 = bh_idx * NUM_BLOCKS
        prefix1 = prefix0 + NUM_BLOCKS
        blocks_per_cta = BLOCKS_PER_CTA
        num_long_ctas = NUM_LONG_CTAS
        cta_first = _cta_of_block(prefix0, blocks_per_cta, num_long_ctas)
        cta_last = _cta_of_block(prefix1 - 1, blocks_per_cta, num_long_ctas)
        num_splits = cta_last - cta_first + 1

    if num_splits <= 1:
        return

    h_offs = grp_in_bh * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)
    head_ids = head_block_idx * BLOCK_HEADS + h_offs
    dim_offs = tl.arange(0, FULL_HEAD_DIM)
    if HAVE_SINK:
        sink = tl.load(attn_sink_ptr + head_ids)

    if num_splits == 2:
        r0 = _part_row_idx(
            cta_first, prefix0, blocks_per_cta, num_long_ctas, h_offs, UNIFORM_SPLIT
        )
        r1 = _part_row_idx(
            cta_first + 1, prefix0, blocks_per_cta, num_long_ctas, h_offs, UNIFORM_SPLIT
        )
        l0, l1 = tl.load(lse_part_ptr + r0), tl.load(lse_part_ptr + r1)
        max_lse = tl.maximum(l0, l1)
        max_safe = tl.where(max_lse == float("-inf"), 0.0, max_lse)
        e0, e1 = tl.exp(l0 - max_safe), tl.exp(l1 - max_safe)
        sum_w = e0 + e1
        empty = sum_w == 0.0
        lse_global = max_safe + tl.log(tl.where(empty, 1.0, sum_w))
        lse_safe = tl.where(empty, 0.0, lse_global)
        inv_w = tl.where(empty, 0.0, 1.0 / tl.where(empty, 1.0, sum_w))
        acc = (e0 * inv_w)[:, None] * _load_o_part(o_part_ptr, r0, dim_offs) + (
            e1 * inv_w
        )[:, None] * _load_o_part(o_part_ptr, r1, dim_offs)
    else:
        split_offs = tl.arange(0, BLOCK_SPLITS)
        cta_ids = cta_first + split_offs
        split_mask = split_offs < num_splits
        part_rows = _part_row_idx(
            cta_ids, prefix0, blocks_per_cta, num_long_ctas, 0, UNIFORM_SPLIT
        )
        lse_parts = tl.load(
            lse_part_ptr + part_rows[None, :] + h_offs[:, None],
            mask=split_mask[None, :],
            other=float("-inf"),
        )
        max_lse = tl.max(lse_parts, 1)
        max_safe = tl.where(max_lse == float("-inf"), 0.0, max_lse)
        sum_weights = tl.sum(
            tl.where(split_mask[None, :], tl.exp(lse_parts - max_safe[:, None]), 0.0), 1
        )
        empty = sum_weights == 0.0
        lse_global = max_safe + tl.log(tl.where(empty, 1.0, sum_weights))
        lse_safe = tl.where(empty, 0.0, lse_global)
        acc = tl.zeros([HEADS_PER_CTA, FULL_HEAD_DIM], tl.float32)
        for s in range(num_splits):
            row_base = _part_row_idx(
                cta_first + s,
                prefix0,
                blocks_per_cta,
                num_long_ctas,
                h_offs,
                UNIFORM_SPLIT,
            )
            weight = tl.exp(tl.load(lse_part_ptr + row_base) - lse_safe)
            acc += weight[:, None] * _load_o_part(o_part_ptr, row_base, dim_offs)

    tl.store(
        lse_ptr
        + batch_idx.to(tl.int64) * NUM_Q_HEADS * SEQ_Q
        + head_ids.to(tl.int64) * SEQ_Q
        + seq_q_idx,
        tl.where(empty, float("inf"), lse_global),
    )

    if HAVE_SINK:
        acc = (
            acc
            * tl.where(
                sink == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(sink - lse_safe))
            )[:, None]
        )
    acc = tl.where(empty[:, None], 0.0, acc)

    o_row = ((batch_idx * SEQ_Q + seq_q_idx) * NUM_Q_HEADS + head_ids[:, None]).to(
        tl.int64
    ) * FULL_HEAD_DIM
    tl.store(o_ptr + o_row + dim_offs[None, :], acc.to(tl.bfloat16))


# ============================================================================
# Host entry points
# ============================================================================


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _cache_is_supported(cache: torch.Tensor) -> bool:
    """128-bit gathers require 16B-aligned pages, matching FlashMLA CUDA."""
    if cache.dtype not in (torch.uint8, torch.float8_e4m3fn):
        return False
    if cache.shape[-1] != PAGE_TOKEN_BYTES:
        return False
    return (
        cache.stride(-1) == 1
        and cache.stride(1) == PAGE_TOKEN_BYTES
        and cache.stride(0) % 16 == 0
        and cache.data_ptr() % 16 == 0
    )


def can_use_model1_tle(
    q: torch.Tensor,
    kv_584: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    extra_kv: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
) -> bool:
    """Whether the warp-specialized MODEL1 TLE kernel can serve this call."""
    if not _is_hopper():
        return False
    if q.dtype != torch.bfloat16 or q.shape[-1] != FULL_HEAD_DIM.value:
        return False
    if q.shape[0] <= 0 or q.shape[2] % BLOCK_HEADS.value != 0:
        return False
    if indices.shape[-1] % BLOCK_TOKENS.value != 0:
        return False
    if not (out.is_contiguous() and lse.is_contiguous()):
        return False
    if not _cache_is_supported(kv_584):
        return False
    if extra_kv is not None:
        if not _cache_is_supported(extra_kv):
            return False
        if extra_indices is None or extra_indices.shape[-1] % BLOCK_TOKENS.value != 0:
            return False
    return True


def _plan_model1_schedule(
    num_bh: int,
    num_blocks: int,
    num_sms: int,
    has_length: bool,
    num_ctas: int | None,
):
    """Select the scheduling regime (0..4) and launch geometry."""
    total_blocks = num_bh * num_blocks
    target_sms = num_ctas or num_sms
    cdiv_bh_sms = (num_bh + target_sms - 1) // target_sms
    cdiv_tot_sms = (total_blocks + target_sms - 1) // target_sms
    lpt_max_bh = 0

    lpt_ok = has_length and num_bh > target_sms and num_bh <= 2048 and num_blocks <= 16
    whole_static_ok = (
        num_blocks <= 2
        or ((not has_length) and cdiv_bh_sms * num_blocks <= cdiv_tot_sms + 4)
        or (
            has_length
            and num_blocks < 16
            and num_bh * 2 > target_sms
            and num_bh <= target_sms
            and cdiv_bh_sms * num_blocks <= cdiv_tot_sms + 4
        )
    )
    splits_per_bh = (
        min(num_blocks, target_sms // num_bh) if num_bh * 2 <= target_sms else 1
    )
    uniform_ok = (
        splits_per_bh >= 2
        and (
            (not has_length)
            or num_bh == 1
            or (num_blocks <= 16 and num_bh <= 8)
            or num_blocks < MIN_BLOCKS_FOR_DYNAMIC_SCHED
        )
        and (
            has_length
            or (num_blocks + splits_per_bh - 1) // splits_per_bh <= cdiv_tot_sms + 3
        )
    )
    dyn_split_ok = has_length and (
        num_blocks >= 16
        or (
            num_blocks >= MIN_BLOCKS_FOR_DYNAMIC_SCHED
            and (num_bh > target_sms or num_bh * 2 <= target_sms)
        )
    )

    if lpt_ok:
        sched_mode = 4
        lpt_max_bh = max(256, 1 << (num_bh - 1).bit_length())
        grid_ctas = target_sms
        blocks_per_cta = num_bh // grid_ctas
        num_long_ctas = num_bh % grid_ctas
        all_direct = True
    elif whole_static_ok:
        sched_mode = 0
        grid_ctas = min(target_sms, num_bh)
        blocks_per_cta = num_bh // grid_ctas
        num_long_ctas = num_bh % grid_ctas
        all_direct = True
    elif uniform_ok:
        sched_mode = 1
        grid_ctas = num_bh * splits_per_bh
        blocks_per_cta = splits_per_bh
        num_long_ctas = 0
        all_direct = False
    elif dyn_split_ok:
        sched_mode = 3
        grid_ctas = min(target_sms, total_blocks)
        blocks_per_cta = total_blocks // grid_ctas
        num_long_ctas = total_blocks % grid_ctas
        all_direct = False
    else:
        sched_mode = 2
        grid_ctas = min(target_sms, total_blocks)
        blocks_per_cta = total_blocks // grid_ctas
        num_long_ctas = total_blocks % grid_ctas
        all_direct = num_blocks == 1 or (
            num_long_ctas == 0 and blocks_per_cta % num_blocks == 0
        )
    return sched_mode, grid_ctas, blocks_per_cta, num_long_ctas, all_direct, lpt_max_bh


def _launch_cached(
    tag: str,
    kernel,
    grid_x: int,
    dev_idx: int,
    ptrs_aligned: bool,
    args: tuple,
    constexprs: dict,
    cvals: tuple,
    num_warps: int,
):
    """Launch via cached public CompiledKernel runner when 16B-aligned."""
    if ptrs_aligned:
        ckey = (tag, dev_idx, num_warps, cvals)
        rkey = (ckey, grid_x)
        runner = _RUNNER_CACHE.get(rkey)
        if runner is not None:
            runner(*args, *cvals)
            return
        compiled = _COMPILED_CACHE.get(ckey)
        if compiled is None:
            compiled = kernel[(grid_x,)](*args, **constexprs, num_warps=num_warps)
            _COMPILED_CACHE[ckey] = compiled
            _RUNNER_CACHE[rkey] = compiled[(grid_x, 1, 1)]
            return
        runner = compiled[(grid_x, 1, 1)]
        _RUNNER_CACHE[rkey] = runner
        runner(*args, *cvals)
        return
    kernel[(grid_x,)](*args, **constexprs, num_warps=num_warps)


def sparse_decode_model1_tle(
    q: torch.Tensor,
    kv_584: torch.Tensor,
    indices: torch.Tensor,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    extra_kv: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    sm_scale: float | None = None,
    sched_meta=None,
    num_ctas: int | None = None,
    num_bufs: int = 2,
    c0_regs: int = DEFAULT_C0_REGS,
    c1_regs: int = DEFAULT_C1_REGS,
):
    batch, seq_q, num_q_heads, d_qk = q.shape
    assert d_qk == FULL_HEAD_DIM.value and num_q_heads % BLOCK_HEADS.value == 0
    if not q.is_contiguous():
        q = q.contiguous()
    topk = indices.shape[-1]
    assert topk % BLOCK_TOKENS.value == 0
    if indices.stride(-1) != 1:
        indices = indices.contiguous()

    main_num_pages, main_page_size = kv_584.shape[0], kv_584.shape[1]
    main_stride_page = kv_584.stride(0)
    main_num_tokens = main_num_pages * main_page_size
    main_kv_u8 = kv_584 if kv_584.dtype is torch.uint8 else kv_584.view(torch.uint8)

    have_extra = extra_kv is not None
    if have_extra:
        assert extra_indices is not None
        extra_topk = extra_indices.shape[-1]
        assert extra_topk % BLOCK_TOKENS.value == 0
        if extra_indices.stride(-1) != 1:
            extra_indices = extra_indices.contiguous()
        extra_num_pages, extra_page_size = extra_kv.shape[0], extra_kv.shape[1]
        extra_stride_page = extra_kv.stride(0)
        extra_num_tokens = extra_num_pages * extra_page_size
        extra_kv_u8 = (
            extra_kv if extra_kv.dtype is torch.uint8 else extra_kv.view(torch.uint8)
        )
    else:
        assert extra_indices is None and extra_topk_length is None
        extra_topk = 0
        extra_kv_u8 = main_kv_u8
        extra_stride_page = main_stride_page
        extra_page_size = main_page_size
        extra_num_tokens = 0
        extra_indices = indices

    if out is None:
        out = torch.empty(
            batch,
            seq_q,
            num_q_heads,
            FULL_HEAD_DIM.value,
            dtype=q.dtype,
            device=q.device,
        )
    if lse is None:
        lse = torch.empty(
            batch, num_q_heads, seq_q, dtype=torch.float32, device=q.device
        )
    if sm_scale is None:
        sm_scale = d_qk**-0.5
    assert out.is_contiguous() and lse.is_contiguous()

    if batch == 0 or seq_q == 0:
        return out, lse

    dev_idx = q.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()

    is_pow2_page = _is_pow2(main_page_size) and _is_pow2(extra_page_size)
    main_page_arg = main_page_size.bit_length() - 1 if is_pow2_page else main_page_size
    extra_page_arg = (
        extra_page_size.bit_length() - 1 if is_pow2_page else extra_page_size
    )

    num_head_blocks = num_q_heads >> 6
    num_main_blocks = topk >> 6
    num_extra_blocks = extra_topk >> 6
    num_blocks = num_main_blocks + num_extra_blocks
    num_bh = batch * seq_q * num_head_blocks
    num_sms = _get_num_sms(dev_idx)

    has_tlen = topk_length is not None
    has_etlen = extra_topk_length is not None
    has_sink = attn_sink is not None
    (
        sched_mode,
        grid_ctas,
        blocks_per_cta,
        num_long_ctas,
        all_direct,
        lpt_max_bh,
    ) = _plan_model1_schedule(
        num_bh, num_blocks, num_sms, has_tlen or has_etlen, num_ctas
    )

    if all_direct:
        o_part, lse_part = lse, lse
    else:
        o_part, lse_part = _get_scratch(q.device, dev_idx, grid_ctas)

    tlen_t = topk_length if has_tlen else indices
    etlen_t = extra_topk_length if has_etlen else indices
    sink_t = attn_sink if has_sink else lse

    if sched_mode in (3, 4):
        sched_len = (
            ((num_bh + grid_ctas - 1) // grid_ctas) * grid_ctas
            if sched_mode == 4
            else num_bh + 3
        )
        is_capturing = torch.cuda.is_current_stream_capturing()
        cached = (
            sched_meta.tile_scheduler_metadata
            if (sched_meta is not None and not is_capturing)
            else None
        )
        if (
            cached is not None
            and cached.device == q.device
            and cached.dtype == torch.int32
            and cached.numel() == sched_len
        ):
            sched = cached
        else:
            sched = torch.empty(sched_len, dtype=torch.int32, device=q.device)
            sched_aligned = (
                (tlen_t.data_ptr() | etlen_t.data_ptr() | sched.data_ptr()) & 15
            ) == 0
            sched_args = (
                tlen_t,
                etlen_t,
                sched,
                num_main_blocks,
                num_extra_blocks,
                num_bh,
                grid_ctas,
                seq_q * num_head_blocks,
            )
            if sched_mode == 4:
                s_cfg = {
                    "MAX_BH": lpt_max_bh,
                    "HAVE_TOPK_LEN": has_tlen,
                    "HAVE_EXTRA_TOPK_LEN": has_etlen,
                }
                _launch_cached(
                    "m1_lpt",
                    _model1_lpt_sched_kernel,
                    1,
                    dev_idx,
                    sched_aligned,
                    sched_args,
                    s_cfg,
                    tuple(s_cfg.values()),
                    num_warps=4,
                )
            else:
                s_cfg = {
                    "CHUNK": 256,
                    "HAVE_TOPK_LEN": has_tlen,
                    "HAVE_EXTRA_TOPK_LEN": has_etlen,
                }
                _launch_cached(
                    "m1_sched",
                    _model1_sched_kernel,
                    1,
                    dev_idx,
                    sched_aligned,
                    sched_args,
                    s_cfg,
                    tuple(s_cfg.values()),
                    num_warps=4,
                )
            if sched_meta is not None and not is_capturing:
                sched_meta.tile_scheduler_metadata = sched
    else:
        sched = indices

    ptrs_aligned = (
        (
            q.data_ptr()
            | out.data_ptr()
            | main_kv_u8.data_ptr()
            | indices.data_ptr()
            | extra_kv_u8.data_ptr()
            | extra_indices.data_ptr()
            | sink_t.data_ptr()
            | tlen_t.data_ptr()
            | etlen_t.data_ptr()
            | sched.data_ptr()
            | lse.data_ptr()
            | o_part.data_ptr()
            | lse_part.data_ptr()
        )
        & 15
    ) == 0

    main_args = (
        q,
        out,
        main_kv_u8,
        indices,
        extra_kv_u8,
        extra_indices,
        sink_t,
        tlen_t,
        etlen_t,
        sched,
        lse,
        o_part,
        lse_part,
        float(sm_scale),
        topk,
        extra_topk,
        num_main_blocks,
        num_blocks,
        blocks_per_cta,
        num_long_ctas,
        num_bh,
        main_stride_page,
        main_page_arg,
        main_num_tokens,
        extra_stride_page,
        extra_page_arg,
        extra_num_tokens,
        indices.stride(0),
        indices.stride(1),
        extra_indices.stride(0),
        extra_indices.stride(1),
        lse.stride(0),
        lse.stride(1),
    )
    main_cfg = {
        "NUM_Q_HEADS": num_q_heads,
        "SEQ_Q": seq_q,
        "HAVE_SINK": has_sink,
        "HAVE_TOPK_LEN": has_tlen,
        "HAVE_EXTRA": have_extra,
        "HAVE_EXTRA_TOPK_LEN": has_etlen,
        "NUM_KV_BUFS": num_bufs,
        "SCHED_MODE": sched_mode,
        "IS_POW2_PAGE": is_pow2_page,
        "C0_REGS": c0_regs,
        "C1_REGS": c1_regs,
    }
    _launch_cached(
        "m1_main",
        _sparse_decode_model1_tle_kernel,
        grid_ctas,
        dev_idx,
        ptrs_aligned,
        main_args,
        main_cfg,
        tuple(main_cfg.values()),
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
        combine_args = (
            o_part,
            lse_part,
            sink_t,
            out,
            lse,
            sched,
            tlen_t,
            etlen_t,
            num_q_heads,
            seq_q,
            num_head_blocks,
            num_main_blocks,
            num_blocks,
            blocks_per_cta,
            num_long_ctas,
            num_bh,
        )
        combine_cfg = {
            "HEADS_PER_CTA": heads_per_cta,
            "BLOCK_SPLITS": triton.next_power_of_2(max(max_splits, 2)),
            "HAVE_SINK": has_sink,
            "HAVE_TOPK_LEN": has_tlen,
            "HAVE_EXTRA": have_extra,
            "HAVE_EXTRA_TOPK_LEN": has_etlen,
            "UNIFORM_SPLIT": sched_mode == 1,
            "DYNAMIC_SCHED": sched_mode == 3,
        }
        _launch_cached(
            "m1_combine",
            _splitkv_combine_kernel,
            combine_grid,
            dev_idx,
            ptrs_aligned,
            combine_args,
            combine_cfg,
            tuple(combine_cfg.values()),
            num_warps=4,
        )

    return out, lse
