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

"""NVIDIA Hopper (SM90) TLE warp-specialized Dense BF16 MLA decode.

Layout (d_qk == 576 = 512 NoPE + 64 RoPE, d_v == 512, page_size == 64):
  k_cache: [num_pages, 64, 1, 576] bfloat16 (72 KB per 64-token page).

Architecture (16 warps/CTA = 512 threads, 0 spills, ~225 KB smem):
  - Producer (8 warps = 256 threads):
      * Loads Q directly via 128B-swizzled cp.async.cg.shared.global.L2::128B
        (64x512 into q_nope + 64x64 into q_rope).
      * Streams each 64-token BF16 page via 18 coalesced cp.async.cg instructions
        per thread into 128B-swizzled kv_nope/kv_rope SMEM, zero-filling tail
        slots past cache_seqlens[b] and populating mask_smem with 0/-inf.
  - Consumer 0 (4 warps, 240 or 256 regs/thread):
      576-dim QK WGMMA (512 NoPE + 64 RoPE), online softmax, publishes P/alpha
      to Consumer 1, and computes PV[0:256) with two wgmma.m64n128k16 calls.
  - Consumer 1 (4 warps, 160 regs/thread):
      Computes PV[256:512) in parallel with Consumer 0.
  - Multi-wave dense batches (num_bh > num_sms, e.g. b=128 h=128) use Snake-LPT
    whole-bh scheduling, keeping head blocks (b, 0) and (b, 1) adjacent in the
    same wave for 2x L2 cache hit rate with zero split-KV combine overhead.
"""

import threading
from collections import OrderedDict

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.runtime import driver

from flaggems_vllm.ops.flash_mla_with_kvcache_model1 import (
    BLOCK_HEADS,
    BLOCK_TOKENS,
    FULL_HEAD_DIM,
    HALF_HEAD_DIM,
    LN2,
    LOG2E,
    tle_subslice,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops._flash_mla_hopper_common import (
    GDC_LAUNCH_DEPENDENTS_ASM,
    GDC_WAIT_ASM,
    LOAD_Q_576_ASM_8W,
    STORE_O_C0_ASM_4W,
    STORE_O_C1_ASM_4W,
    get_num_sms,
    get_scratch,
    hooks_empty,
    is_hopper,
    make_direct_prefix,
)

DENSE_Q_DIM = tl.constexpr(576)
DENSE_ROPE_DIM = tl.constexpr(64)
QUARTER_HEAD_DIM = tl.constexpr(128)

HOPPER_DENSE_C0_REGS = 240
HOPPER_DENSE_C0_EP_REGS = 256
HOPPER_DENSE_C1_REGS = 160

_PLAN_CACHE_LIMIT = 128
_plan_lock = threading.Lock()
_plans: OrderedDict = OrderedDict()
_last_plan = None
_last_dispatch_key = None
_last_dispatch_val = None


# 8-warp (256 threads) 128B-swizzled 64x576 BF16 page loader with tail zero-fill
# and mask_smem fill: 18 cp.async.cg instructions per thread + 1 producer sync.
LOAD_DENSE_KV_ASM_8W = tl.constexpr(
    """{
    .reg .u32 t, r0, r1, lane8, r7, sw, sn0, sn1, sr0, sr1, goff, st32;
    .reg .u32 cpy0, cpy1, moff;
    .reg .b32 mval;
    .reg .u64 gsrc0, gsrc1, loff64, st32_64;
    .reg .pred p0, p1, pm, pv;
    mov.u32 t, %tid.x;
    shr.u32 r0, t, 3;
    add.u32 r1, r0, 32;
    and.b32 lane8, t, 7;
    and.b32 r7, r0, 7;
    xor.b32 sw, lane8, r7;
    shl.b32 sw, sw, 4;
    shl.b32 sn0, r0, 7;
    add.u32 sn0, sn0, sw;
    add.u32 sr0, sn0, $3;
    add.u32 sr1, sr0, 4096;
    add.u32 sn0, sn0, $2;
    add.u32 sn1, sn0, 4096;
    mul.wide.u32 gsrc0, r0, $6;
    add.u64 gsrc0, gsrc0, $1;
    shl.b32 goff, lane8, 4;
    cvt.u64.u32 loff64, goff;
    add.u64 gsrc0, gsrc0, loff64;
    shl.b32 st32, $6, 5;
    cvt.u64.u32 st32_64, st32;
    add.u64 gsrc1, gsrc0, st32_64;
    setp.lt.s32 p0, r0, $5;
    setp.lt.s32 p1, r1, $5;
    selp.u32 cpy0, 16, 0, p0;
    selp.u32 cpy1, 16, 0, p1;
    cp.async.cg.shared.global.L2::128B [sn0 + 0],     [gsrc0 + 0],    16, cpy0;
    cp.async.cg.shared.global.L2::128B [sn0 + 8192],  [gsrc0 + 128],  16, cpy0;
    cp.async.cg.shared.global.L2::128B [sn0 + 16384], [gsrc0 + 256],  16, cpy0;
    cp.async.cg.shared.global.L2::128B [sn0 + 24576], [gsrc0 + 384],  16, cpy0;
    cp.async.cg.shared.global.L2::128B [sn0 + 32768], [gsrc0 + 512],  16, cpy0;
    cp.async.cg.shared.global.L2::128B [sn0 + 40960], [gsrc0 + 640],  16, cpy0;
    cp.async.cg.shared.global.L2::128B [sn0 + 49152], [gsrc0 + 768],  16, cpy0;
    cp.async.cg.shared.global.L2::128B [sn0 + 57344], [gsrc0 + 896],  16, cpy0;
    cp.async.cg.shared.global.L2::128B [sr0 + 0],     [gsrc0 + 1024], 16, cpy0;
    cp.async.cg.shared.global.L2::128B [sn1 + 0],     [gsrc1 + 0],    16, cpy1;
    cp.async.cg.shared.global.L2::128B [sn1 + 8192],  [gsrc1 + 128],  16, cpy1;
    cp.async.cg.shared.global.L2::128B [sn1 + 16384], [gsrc1 + 256],  16, cpy1;
    cp.async.cg.shared.global.L2::128B [sn1 + 24576], [gsrc1 + 384],  16, cpy1;
    cp.async.cg.shared.global.L2::128B [sn1 + 32768], [gsrc1 + 512],  16, cpy1;
    cp.async.cg.shared.global.L2::128B [sn1 + 40960], [gsrc1 + 640],  16, cpy1;
    cp.async.cg.shared.global.L2::128B [sn1 + 49152], [gsrc1 + 768],  16, cpy1;
    cp.async.cg.shared.global.L2::128B [sn1 + 57344], [gsrc1 + 896],  16, cpy1;
    cp.async.cg.shared.global.L2::128B [sr1 + 0],     [gsrc1 + 1024], 16, cpy1;
    setp.lt.u32 pm, t, 64;
    setp.lt.s32 pv, t, $5;
    selp.b32 mval, 0x00000000, 0xFF800000, pv;
    shl.b32 moff, t, 2;
    add.u32 moff, moff, $4;
    @pm st.shared.b32 [moff], mval;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 15, 256;
    mov.u32 $0, 0;
}"""
)


# ============================================================================
# Schedule helpers
# ============================================================================


@triton.jit
def _dense_cta_of_block(block_idx, blocks_per_cta, num_long_ctas):
    threshold = num_long_ctas * (blocks_per_cta + 1)
    return tl.where(
        block_idx < threshold,
        block_idx // (blocks_per_cta + 1),
        num_long_ctas + (block_idx - threshold) // blocks_per_cta,
    )


@triton.jit
def _dense_walk_init(
    sched_ptr,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    NUM_BH,
    SCHED_MODE: tl.constexpr,
):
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
    blocks_per_cta = tl.load(sched_ptr + NUM_BH + 1)
    num_long_ctas = tl.load(sched_ptr + NUM_BH + 2)
    blk = pid * blocks_per_cta + min(pid, num_long_ctas)
    blk_end = blk + blocks_per_cta + tl.where(pid < num_long_ctas, 1, 0)
    bh_idx = 0
    blk_in_bh = 0
    if blk < blk_end:
        lo = 0
        hi = NUM_BH
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            p_mid = tl.load(sched_ptr + mid)
            if p_mid <= blk:
                lo = mid
            else:
                hi = mid
        bh_idx = lo
        blk_in_bh = blk - tl.load(sched_ptr + lo)
    return blk, blk_end, bh_idx, blk_in_bh


# ============================================================================
# Producer & Consumer partitions
# ============================================================================


@triton.jit
def _hopper_dense_producer(
    q_ptr,
    kv_bytes_ptr,
    block_table_ptr,
    cache_seqlens_ptr,
    sched_ptr,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    NUM_BH,
    stride_kv_page_bytes,
    stride_kv_tok_bytes,
    stride_bt_batch,
    q_nope_smem,
    q_rope_smem,
    kv_nope_smem,
    kv_rope_smem,
    mask_smem,
    q_empty,
    kv_full,
    kv_empty,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    USE_SMEM_EP: tl.constexpr,
):
    NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
    WHOLE_BH: tl.constexpr = (SCHED_MODE == 0) or (SCHED_MODE == 4)
    blk, blk_end, bh_idx, blk_in_bh = _dense_walk_init(
        sched_ptr, BLOCKS_PER_CTA, NUM_LONG_CTAS, NUM_BH, SCHED_MODE
    )
    seg_idx = 0
    q_cnt = 0
    kv_cnt = 0
    dummy = tl.arange(0, 256)
    qn_base = tle.gpu.local_ptr(q_nope_smem.slot(0), (0, 0)).to(tl.uint64).to(tl.uint32)
    qr_base = tle.gpu.local_ptr(q_rope_smem.slot(0), (0, 0)).to(tl.uint64).to(tl.uint32)
    kv_u64 = kv_bytes_ptr.to(tl.uint64)

    while blk < blk_end:
        cur_bh = (
            tl.load(sched_ptr + blk * tl.num_programs(0) + tl.program_id(0))
            if SCHED_MODE == 4
            else bh_idx
        )
        batch_idx = cur_bh // NUM_HEAD_BLOCKS
        head_block_idx = cur_bh % NUM_HEAD_BLOCKS
        seqlen = tl.maximum(tl.load(cache_seqlens_ptr + batch_idx), 0)
        n_valid = (seqlen + BLOCK_TOKENS - 1) // BLOCK_TOKENS
        seg_len = n_valid if WHOLE_BH else min(n_valid - blk_in_bh, blk_end - blk)

        q_row0 = batch_idx * NUM_Q_HEADS + head_block_idx * BLOCK_HEADS
        q_src = q_ptr + q_row0.to(tl.int64) * DENSE_Q_DIM
        if USE_SMEM_EP:
            tle.gpu.barrier_wait(q_empty[0], phaseIdx=seg_idx)
            if seg_len > 0:
                tl.inline_asm_elementwise(
                    LOAD_Q_576_ASM_8W,
                    "=r,l,r,r,r",
                    [q_src.to(tl.uint64), qn_base, qr_base, dummy],
                    dtype=tl.uint32,
                    is_pure=False,
                    pack=1,
                )
        else:
            if seg_len > 0:
                tle.gpu.barrier_wait(q_empty[0], phaseIdx=q_cnt)
                tl.inline_asm_elementwise(
                    LOAD_Q_576_ASM_8W,
                    "=r,l,r,r,r",
                    [q_src.to(tl.uint64), qn_base, qr_base, dummy],
                    dtype=tl.uint32,
                    is_pure=False,
                    pack=1,
                )
                q_cnt += 1

        bt_row = block_table_ptr + batch_idx.to(tl.int64) * stride_bt_batch
        for i in range(seg_len):
            blk_idx = blk_in_bh + i
            buf = kv_cnt % NUM_KV_BUFS
            cycle = kv_cnt // NUM_KV_BUFS
            tle.gpu.barrier_wait(kv_empty[buf], phaseIdx=cycle)
            page_id = tl.load(bt_row + blk_idx)
            page_u64 = kv_u64 + page_id.to(tl.int64) * stride_kv_page_bytes
            rem_tok = seqlen - blk_idx * BLOCK_TOKENS
            kvn_base = (
                tle.gpu.local_ptr(kv_nope_smem.slot(buf), (0, 0))
                .to(tl.uint64)
                .to(tl.uint32)
            )
            kvr_base = (
                tle.gpu.local_ptr(kv_rope_smem.slot(buf), (0, 0))
                .to(tl.uint64)
                .to(tl.uint32)
            )
            mask_base = (
                tle.gpu.local_ptr(mask_smem.slot(buf), (0,)).to(tl.uint64).to(tl.uint32)
            )
            tl.inline_asm_elementwise(
                LOAD_DENSE_KV_ASM_8W,
                "=r,l,r,r,r,r,r,r",
                [
                    page_u64,
                    kvn_base,
                    kvr_base,
                    mask_base,
                    rem_tok,
                    stride_kv_tok_bytes,
                    dummy,
                ],
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )
            tle.gpu.barrier_arrive(kv_full[buf], phaseIdx=cycle)
            kv_cnt += 1

        blk += 1 if WHOLE_BH else seg_len
        bh_idx += 1
        blk_in_bh = 0
        seg_idx += 1


@triton.jit
def _hopper_dense_consumer0(
    o_ptr,
    cache_seqlens_ptr,
    sched_ptr,
    lse_ptr,
    o_part_ptr,
    lse_part_ptr,
    sm_scale,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    NUM_BH,
    stride_lse_batch,
    stride_lse_head,
    q_nope,
    q_rope,
    kv_nope,
    kv_rope,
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
    NUM_KV_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    USE_SMEM_EP: tl.constexpr,
    PARTITION_ID: tl.constexpr,
):
    NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
    WHOLE_BH: tl.constexpr = (SCHED_MODE == 0) or (SCHED_MODE == 4)
    pid = tl.program_id(0)
    head_offs = tl.arange(0, BLOCK_HEADS)
    dim_offs = tl.arange(0, QUARTER_HEAD_DIM)
    sm_scale_log2 = sm_scale * LOG2E

    blk, blk_end, bh_idx, blk_in_bh = _dense_walk_init(
        sched_ptr, BLOCKS_PER_CTA, NUM_LONG_CTAS, NUM_BH, SCHED_MODE
    )
    if not WHOLE_BH:
        tl.inline_asm_elementwise(
            GDC_LAUNCH_DEPENDENTS_ASM,
            "=r",
            [],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    seg_idx = 0
    q_cnt = 0
    kv_cnt = 0
    p_cnt = 0
    while blk < blk_end:
        cur_bh = (
            tl.load(sched_ptr + blk * tl.num_programs(0) + pid)
            if SCHED_MODE == 4
            else bh_idx
        )
        batch_idx = cur_bh // NUM_HEAD_BLOCKS
        head_block_idx = cur_bh % NUM_HEAD_BLOCKS
        seqlen = tl.maximum(tl.load(cache_seqlens_ptr + batch_idx), 0)
        n_valid = (seqlen + BLOCK_TOKENS - 1) // BLOCK_TOKENS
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
                q_nope.slot(0), kv_nope.slot(buf), out_dtype=tl.float32, trans_b=True
            )
            qk = tle.gpu.wgmma(
                q_rope.slot(0),
                kv_rope.slot(buf),
                qk,
                out_dtype=tl.float32,
                trans_b=True,
            )
            qk = tle.gpu.wgmma_wait(0, qk)
            if (not USE_SMEM_EP) and (i == seg_len - 1):
                tle.gpu.barrier_arrive(q_empty[0], phaseIdx=q_cnt)

            addmask = tl.load(tle.gpu.local_ptr(mask_smem.slot(buf)))
            qk = qk * sm_scale_log2 + addmask[None, :]

            m_new = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_new[:, None])
            alpha = tl.math.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_new
            p_bf16 = p.to(tl.bfloat16)

            tle.gpu.barrier_wait(p_empty[0], phaseIdx=p_cnt)
            tl.store(tle.gpu.local_ptr(alpha_smem.slot(0)), alpha)
            tl.store(tle.gpu.local_ptr(p_smem.slot(0)), p_bf16)
            tle.gpu.barrier_arrive(p_full[0], phaseIdx=p_cnt)
            p_cnt += 1

            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc0 = tle.gpu.wgmma(
                p_bf16,
                tle_subslice(
                    kv_nope.slot(buf), [0, 0], [BLOCK_TOKENS, QUARTER_HEAD_DIM]
                ),
                acc0,
            )
            acc1 = tle.gpu.wgmma(
                p_bf16,
                tle_subslice(
                    kv_nope.slot(buf),
                    [0, QUARTER_HEAD_DIM],
                    [BLOCK_TOKENS, QUARTER_HEAD_DIM],
                ),
                acc1,
            )
            acc0 = tle.gpu.wgmma_wait(0, acc0)
            acc1 = tle.gpu.wgmma_wait(0, acc1)
            tle.gpu.barrier_arrive(kv_empty[buf], phaseIdx=cycle)
            kv_cnt += 1

        if (not USE_SMEM_EP) and (seg_len > 0):
            q_cnt += 1

        empty = l_i == 0.0
        l_safe = tl.where(empty, 1.0, l_i)
        full_bh = True if WHOLE_BH else (seg_len == n_valid)
        lse_val = m_i * LN2 + tl.log(l_safe)

        if full_bh:
            lse_out = tl.where(empty, float("inf"), lse_val)
            tl.store(
                lse_ptr
                + batch_idx.to(tl.int64) * stride_lse_batch
                + (head_block_idx * BLOCK_HEADS + head_offs).to(tl.int64)
                * stride_lse_head,
                lse_out,
            )
            factor = tl.where(empty, 0.0, 1.0 / l_safe)
        else:
            lse_part = tl.where(empty, float("-inf"), lse_val)
            part_row = (pid * 2 + tl.where(seg_idx == 0, 0, 1)) * BLOCK_HEADS
            tl.store(lse_part_ptr + part_row + head_offs, lse_part)
            factor = tl.where(empty, 0.0, 1.0 / l_safe)

        tle.gpu.barrier_wait(o_scale_empty[0], phaseIdx=seg_idx)
        tl.store(tle.gpu.local_ptr(o_scale_smem.slot(0)), factor)
        tle.gpu.barrier_arrive(o_scale_full[0], phaseIdx=seg_idx)

        if full_bh:
            q_row0 = batch_idx * NUM_Q_HEADS + head_block_idx * BLOCK_HEADS
            if USE_SMEM_EP:
                o_row_ptr = o_ptr + q_row0.to(tl.int64) * FULL_HEAD_DIM
                tl.store(
                    tle.gpu.local_ptr(
                        tle_subslice(
                            q_nope.slot(0), [0, 0], [BLOCK_HEADS, QUARTER_HEAD_DIM]
                        )
                    ),
                    (acc0 * factor[:, None]).to(tl.bfloat16),
                )
                tl.store(
                    tle.gpu.local_ptr(
                        tle_subslice(
                            q_nope.slot(0),
                            [0, QUARTER_HEAD_DIM],
                            [BLOCK_HEADS, QUARTER_HEAD_DIM],
                        )
                    ),
                    (acc1 * factor[:, None]).to(tl.bfloat16),
                )
                qn_base = (
                    tle.gpu.local_ptr(q_nope.slot(0), (0, 0))
                    .to(tl.uint64)
                    .to(tl.uint32)
                )
                tl.inline_asm_elementwise(
                    STORE_O_C0_ASM_4W,
                    "=r,l,r,r",
                    [o_row_ptr.to(tl.uint64), qn_base, tl.arange(0, 128)],
                    dtype=tl.uint32,
                    is_pure=False,
                    pack=1,
                )
                tle.gpu.barrier_arrive(q_empty[0], phaseIdx=seg_idx)
            else:
                o_out_base = (
                    o_ptr + (q_row0 + head_offs[:, None]).to(tl.int64) * FULL_HEAD_DIM
                )
                tl.store(
                    o_out_base + dim_offs[None, :],
                    (acc0 * factor[:, None]).to(tl.bfloat16),
                )
                tl.store(
                    o_out_base + QUARTER_HEAD_DIM + dim_offs[None, :],
                    (acc1 * factor[:, None]).to(tl.bfloat16),
                )
        else:
            part_row = (pid * 2 + tl.where(seg_idx == 0, 0, 1)) * BLOCK_HEADS
            o_part_base = (
                o_part_ptr
                + (part_row + head_offs[:, None]).to(tl.int64) * FULL_HEAD_DIM
            )
            tl.store(o_part_base + dim_offs[None, :], acc0 * factor[:, None])
            tl.store(
                o_part_base + QUARTER_HEAD_DIM + dim_offs[None, :],
                acc1 * factor[:, None],
            )

        blk += 1 if WHOLE_BH else seg_len
        bh_idx += 1
        blk_in_bh = 0
        seg_idx += 1


@triton.jit
def _hopper_dense_consumer1(
    o_ptr,
    cache_seqlens_ptr,
    sched_ptr,
    o_part_ptr,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    NUM_BH,
    q_nope,
    kv_nope,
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
    NUM_KV_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    USE_SMEM_EP: tl.constexpr,
    PARTITION_ID: tl.constexpr,
):
    NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
    WHOLE_BH: tl.constexpr = (SCHED_MODE == 0) or (SCHED_MODE == 4)
    pid = tl.program_id(0)
    head_offs = tl.arange(0, BLOCK_HEADS)
    dim_offs = tl.arange(0, QUARTER_HEAD_DIM)

    blk, blk_end, bh_idx, blk_in_bh = _dense_walk_init(
        sched_ptr, BLOCKS_PER_CTA, NUM_LONG_CTAS, NUM_BH, SCHED_MODE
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
        batch_idx = cur_bh // NUM_HEAD_BLOCKS
        head_block_idx = cur_bh % NUM_HEAD_BLOCKS
        seqlen = tl.maximum(tl.load(cache_seqlens_ptr + batch_idx), 0)
        n_valid = (seqlen + BLOCK_TOKENS - 1) // BLOCK_TOKENS
        seg_len = n_valid if WHOLE_BH else min(n_valid - blk_in_bh, blk_end - blk)

        acc0 = tl.zeros([BLOCK_HEADS, QUARTER_HEAD_DIM], tl.float32)
        acc1 = tl.zeros([BLOCK_HEADS, QUARTER_HEAD_DIM], tl.float32)

        for i in range(seg_len):
            buf = kv_cnt % NUM_KV_BUFS
            cycle = kv_cnt // NUM_KV_BUFS
            tle.gpu.barrier_wait(kv_full[buf], phaseIdx=cycle)
            tle.gpu.barrier_wait(p_full[0], phaseIdx=p_cnt)
            alpha = tl.load(tle.gpu.local_ptr(alpha_smem.slot(0)))
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc0 = tle.gpu.wgmma(
                p_smem.slot(0),
                tle_subslice(
                    kv_nope.slot(buf),
                    [0, HALF_HEAD_DIM],
                    [BLOCK_TOKENS, QUARTER_HEAD_DIM],
                ),
                acc0,
            )
            acc1 = tle.gpu.wgmma(
                p_smem.slot(0),
                tle_subslice(
                    kv_nope.slot(buf),
                    [0, HALF_HEAD_DIM + QUARTER_HEAD_DIM],
                    [BLOCK_TOKENS, QUARTER_HEAD_DIM],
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
        factor = tl.load(tle.gpu.local_ptr(o_scale_smem.slot(0)))
        tle.gpu.barrier_arrive(o_scale_empty[0], phaseIdx=seg_idx)

        full_bh = True if WHOLE_BH else (seg_len == n_valid)
        if full_bh:
            q_row0 = batch_idx * NUM_Q_HEADS + head_block_idx * BLOCK_HEADS
            if USE_SMEM_EP:
                o_row_ptr = o_ptr + q_row0.to(tl.int64) * FULL_HEAD_DIM
                tl.store(
                    tle.gpu.local_ptr(
                        tle_subslice(
                            q_nope.slot(0),
                            [0, HALF_HEAD_DIM],
                            [BLOCK_HEADS, QUARTER_HEAD_DIM],
                        )
                    ),
                    (acc0 * factor[:, None]).to(tl.bfloat16),
                )
                tl.store(
                    tle.gpu.local_ptr(
                        tle_subslice(
                            q_nope.slot(0),
                            [0, HALF_HEAD_DIM + QUARTER_HEAD_DIM],
                            [BLOCK_HEADS, QUARTER_HEAD_DIM],
                        )
                    ),
                    (acc1 * factor[:, None]).to(tl.bfloat16),
                )
                qn_base = (
                    tle.gpu.local_ptr(q_nope.slot(0), (0, 0))
                    .to(tl.uint64)
                    .to(tl.uint32)
                )
                tl.inline_asm_elementwise(
                    STORE_O_C1_ASM_4W,
                    "=r,l,r,r",
                    [o_row_ptr.to(tl.uint64), qn_base, tl.arange(0, 128)],
                    dtype=tl.uint32,
                    is_pure=False,
                    pack=1,
                )
                tle.gpu.barrier_arrive(q_empty[0], phaseIdx=seg_idx)
            else:
                o_out_base = (
                    o_ptr + (q_row0 + head_offs[:, None]).to(tl.int64) * FULL_HEAD_DIM
                )
                tl.store(
                    o_out_base + HALF_HEAD_DIM + dim_offs[None, :],
                    (acc0 * factor[:, None]).to(tl.bfloat16),
                )
                tl.store(
                    o_out_base + HALF_HEAD_DIM + QUARTER_HEAD_DIM + dim_offs[None, :],
                    (acc1 * factor[:, None]).to(tl.bfloat16),
                )
        else:
            part_row = (pid * 2 + tl.where(seg_idx == 0, 0, 1)) * BLOCK_HEADS
            o_part_base = (
                o_part_ptr
                + (part_row + head_offs[:, None]).to(tl.int64) * FULL_HEAD_DIM
            )
            tl.store(
                o_part_base + HALF_HEAD_DIM + dim_offs[None, :],
                acc0 * factor[:, None],
            )
            tl.store(
                o_part_base + HALF_HEAD_DIM + QUARTER_HEAD_DIM + dim_offs[None, :],
                acc1 * factor[:, None],
            )

        blk += 1 if WHOLE_BH else seg_len
        bh_idx += 1
        blk_in_bh = 0
        seg_idx += 1


# ============================================================================
# Top-level kernels
# ============================================================================


@triton.jit(
    do_not_specialize=[
        "sm_scale",
        "BLOCKS_PER_CTA",
        "NUM_LONG_CTAS",
        "NUM_BH",
        "stride_kv_page_bytes",
        "stride_kv_tok_bytes",
        "stride_bt_batch",
        "stride_lse_batch",
        "stride_lse_head",
    ]
)
def _hopper_dense_tle_kernel(
    q_ptr,
    o_ptr,
    kv_bytes_ptr,
    block_table_ptr,
    cache_seqlens_ptr,
    sched_ptr,
    lse_ptr,
    o_part_ptr,
    lse_part_ptr,
    sm_scale,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    NUM_BH,
    stride_kv_page_bytes,
    stride_kv_tok_bytes,
    stride_bt_batch,
    stride_lse_batch,
    stride_lse_head,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    USE_SMEM_EP: tl.constexpr,
    C0_REGS: tl.constexpr,
    C1_REGS: tl.constexpr,
):
    q_nope = tle.gpu.alloc(
        [1, BLOCK_HEADS, FULL_HEAD_DIM],
        dtype=tl.bfloat16,
        layout=None,
        scope=tle.gpu.smem,
    )
    q_rope = tle.gpu.alloc(
        [1, BLOCK_HEADS, DENSE_ROPE_DIM],
        dtype=tl.bfloat16,
        layout=None,
        scope=tle.gpu.smem,
    )
    kv_nope = tle.gpu.alloc(
        [NUM_KV_BUFS, BLOCK_TOKENS, FULL_HEAD_DIM],
        dtype=tl.bfloat16,
        layout=None,
        scope=tle.gpu.smem,
    )
    kv_rope = tle.gpu.alloc(
        [NUM_KV_BUFS, BLOCK_TOKENS, DENSE_ROPE_DIM],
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
        num_barriers=1, arrive_count=2 if USE_SMEM_EP else 1, init=tle.gpu.READY
    )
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
                _hopper_dense_producer,
                (
                    q_ptr,
                    kv_bytes_ptr,
                    block_table_ptr,
                    cache_seqlens_ptr,
                    sched_ptr,
                    BLOCKS_PER_CTA,
                    NUM_LONG_CTAS,
                    NUM_BH,
                    stride_kv_page_bytes,
                    stride_kv_tok_bytes,
                    stride_bt_batch,
                    q_nope,
                    q_rope,
                    kv_nope,
                    kv_rope,
                    mask_smem,
                    q_empty,
                    kv_full,
                    kv_empty,
                    NUM_Q_HEADS,
                    NUM_KV_BUFS,
                    SCHED_MODE,
                    USE_SMEM_EP,
                ),
            ),
            (
                _hopper_dense_consumer0,
                (
                    o_ptr,
                    cache_seqlens_ptr,
                    sched_ptr,
                    lse_ptr,
                    o_part_ptr,
                    lse_part_ptr,
                    sm_scale,
                    BLOCKS_PER_CTA,
                    NUM_LONG_CTAS,
                    NUM_BH,
                    stride_lse_batch,
                    stride_lse_head,
                    q_nope,
                    q_rope,
                    kv_nope,
                    kv_rope,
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
                    NUM_KV_BUFS,
                    SCHED_MODE,
                    USE_SMEM_EP,
                    1,
                ),
            ),
            (
                _hopper_dense_consumer1,
                (
                    o_ptr,
                    cache_seqlens_ptr,
                    sched_ptr,
                    o_part_ptr,
                    BLOCKS_PER_CTA,
                    NUM_LONG_CTAS,
                    NUM_BH,
                    q_nope,
                    kv_nope,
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
                    NUM_KV_BUFS,
                    SCHED_MODE,
                    USE_SMEM_EP,
                    2,
                ),
            ),
        ],
        [4, 4],
        [C0_REGS, C1_REGS],
    )


@triton.jit(do_not_specialize=["NUM_BH", "NUM_CTAS", "BH_PER_BATCH"])
def _hopper_dense_sched_kernel(
    cache_seqlens_ptr,
    sched_ptr,
    NUM_BH,
    NUM_CTAS,
    BH_PER_BATCH,
    CHUNK: tl.constexpr,
):
    """Single-pass prefix-sum scheduler for dense split-KV."""
    running = 0
    num_chunks = (NUM_BH + CHUNK - 1) // CHUNK
    offs = tl.arange(0, CHUNK)
    for c in range(num_chunks):
        bh_offs = c * CHUNK + offs
        bh_mask = bh_offs < NUM_BH
        batch_idx = bh_offs // BH_PER_BATCH
        seqlen = tl.maximum(
            tl.load(cache_seqlens_ptr + batch_idx, mask=bh_mask, other=0), 0
        )
        n_valid = tl.where(bh_mask, (seqlen + BLOCK_TOKENS - 1) // BLOCK_TOKENS, 0)
        prefix_incl = tl.cumsum(n_valid, 0) + running
        tl.store(sched_ptr + bh_offs, prefix_incl - n_valid, mask=bh_mask)
        running += tl.sum(n_valid, 0)

    blocks_per_cta = running // NUM_CTAS
    num_long_ctas = running - blocks_per_cta * NUM_CTAS
    tl.store(sched_ptr + NUM_BH, running)
    tl.store(sched_ptr + NUM_BH + 1, blocks_per_cta)
    tl.store(sched_ptr + NUM_BH + 2, num_long_ctas)


@triton.jit(do_not_specialize=["NUM_BH", "NUM_CTAS", "BH_PER_BATCH"])
def _hopper_dense_lpt_sched_kernel(
    cache_seqlens_ptr,
    sched_ptr,
    NUM_BH,
    NUM_CTAS,
    BH_PER_BATCH,
    MAX_BH: tl.constexpr,
):
    """Single-CTA Snake-LPT whole-bh scheduler keeping head blocks adjacent."""
    offs = tl.arange(0, MAX_BH)
    bh_mask = offs < NUM_BH
    batch_idx = offs // BH_PER_BATCH
    seqlen = tl.maximum(
        tl.load(cache_seqlens_ptr + batch_idx, mask=bh_mask, other=0), 0
    )
    n_valid = tl.where(bh_mask, (seqlen + BLOCK_TOKENS - 1) // BLOCK_TOKENS, 0)
    max_blk = tl.max(n_valid, 0)
    keys = tl.where(bh_mask, ((max_blk - n_valid) << 16) | offs, 0x7FFFFFFF)
    sorted_keys = tl.sort(keys)
    sorted_bh = sorted_keys & 0xFFFF
    wave = offs // NUM_CTAS
    pos = offs - wave * NUM_CTAS
    cta = tl.where((wave & 1) == 0, pos, (NUM_CTAS - 1) - pos)
    tl.store(sched_ptr + wave * NUM_CTAS + cta, sorted_bh, mask=bh_mask)


@triton.jit(do_not_specialize=["NUM_Q_HEADS", "NUM_HEAD_BLOCKS", "NUM_BH"])
def _hopper_dense_combine_kernel(
    o_part_ptr,
    lse_part_ptr,
    o_ptr,
    lse_ptr,
    sched_ptr,
    NUM_Q_HEADS,
    NUM_HEAD_BLOCKS,
    NUM_BH,
    HEADS_PER_CTA: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Merge split-KV partial outputs for HEADS_PER_CTA contiguous heads."""
    GROUPS_PER_BH: tl.constexpr = BLOCK_HEADS // HEADS_PER_CTA
    pid = tl.program_id(0)
    bh_idx = pid // GROUPS_PER_BH
    grp_in_bh = pid % GROUPS_PER_BH

    batch_idx = bh_idx // NUM_HEAD_BLOCKS
    head_block_idx = bh_idx % NUM_HEAD_BLOCKS
    h_offs = grp_in_bh * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)
    head_ids = head_block_idx * BLOCK_HEADS + h_offs
    dim_offs = tl.arange(0, FULL_HEAD_DIM)

    prefix0 = tl.load(sched_ptr + bh_idx)
    prefix1 = tl.load(sched_ptr + bh_idx + 1)
    if prefix1 <= prefix0:
        tl.store(
            lse_ptr + batch_idx.to(tl.int64) * NUM_Q_HEADS + head_ids.to(tl.int64),
            float("inf"),
        )
        o_row = (batch_idx * NUM_Q_HEADS + head_ids[:, None]).to(
            tl.int64
        ) * FULL_HEAD_DIM
        tl.store(
            o_ptr + o_row + dim_offs[None, :],
            tl.zeros([HEADS_PER_CTA, FULL_HEAD_DIM], tl.bfloat16),
        )
        return

    blocks_per_cta = tl.load(sched_ptr + NUM_BH + 1)
    num_long_ctas = tl.load(sched_ptr + NUM_BH + 2)
    cta_first = _dense_cta_of_block(prefix0, blocks_per_cta, num_long_ctas)
    cta_last = _dense_cta_of_block(prefix1 - 1, blocks_per_cta, num_long_ctas)
    num_splits = cta_last - cta_first + 1
    if num_splits <= 1:
        return

    if USE_PDL:
        tl.inline_asm_elementwise(
            GDC_WAIT_ASM,
            "=r",
            [],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )

    if num_splits == 2:
        cta0 = cta_first
        cta1 = cta_first + 1
        s0 = cta0 * blocks_per_cta + min(cta0, num_long_ctas)
        s1 = cta1 * blocks_per_cta + min(cta1, num_long_ctas)
        row0 = (cta0 * 2 + tl.where(s0 >= prefix0, 0, 1)) * BLOCK_HEADS + h_offs
        row1 = (cta1 * 2 + tl.where(s1 >= prefix0, 0, 1)) * BLOCK_HEADS + h_offs
        l0 = tl.load(lse_part_ptr + row0)
        l1 = tl.load(lse_part_ptr + row1)
        max_lse = tl.maximum(l0, l1)
        max_safe = tl.where(max_lse == float("-inf"), 0.0, max_lse)
        e0 = tl.exp(l0 - max_safe)
        e1 = tl.exp(l1 - max_safe)
        sum_w = e0 + e1
        empty = sum_w == 0.0
        lse_global = max_safe + tl.log(tl.where(empty, 1.0, sum_w))
        inv_w = tl.where(empty, 0.0, 1.0 / tl.where(empty, 1.0, sum_w))
        o0 = tl.load(
            o_part_ptr + row0[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :]
        )
        o1 = tl.load(
            o_part_ptr + row1[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :]
        )
        acc = (e0 * inv_w)[:, None] * o0 + (e1 * inv_w)[:, None] * o1
    elif num_splits == 3:
        cta0 = cta_first
        cta1 = cta_first + 1
        cta2 = cta_first + 2
        s0 = cta0 * blocks_per_cta + min(cta0, num_long_ctas)
        s1 = cta1 * blocks_per_cta + min(cta1, num_long_ctas)
        s2 = cta2 * blocks_per_cta + min(cta2, num_long_ctas)
        row0 = (cta0 * 2 + tl.where(s0 >= prefix0, 0, 1)) * BLOCK_HEADS + h_offs
        row1 = (cta1 * 2 + tl.where(s1 >= prefix0, 0, 1)) * BLOCK_HEADS + h_offs
        row2 = (cta2 * 2 + tl.where(s2 >= prefix0, 0, 1)) * BLOCK_HEADS + h_offs
        l0 = tl.load(lse_part_ptr + row0)
        l1 = tl.load(lse_part_ptr + row1)
        l2 = tl.load(lse_part_ptr + row2)
        max_lse = tl.maximum(tl.maximum(l0, l1), l2)
        max_safe = tl.where(max_lse == float("-inf"), 0.0, max_lse)
        e0 = tl.exp(l0 - max_safe)
        e1 = tl.exp(l1 - max_safe)
        e2 = tl.exp(l2 - max_safe)
        sum_w = e0 + e1 + e2
        empty = sum_w == 0.0
        lse_global = max_safe + tl.log(tl.where(empty, 1.0, sum_w))
        inv_w = tl.where(empty, 0.0, 1.0 / tl.where(empty, 1.0, sum_w))
        o0 = tl.load(
            o_part_ptr + row0[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :]
        )
        acc = (e0 * inv_w)[:, None] * o0
        o1 = tl.load(
            o_part_ptr + row1[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :]
        )
        acc += (e1 * inv_w)[:, None] * o1
        o2 = tl.load(
            o_part_ptr + row2[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :]
        )
        acc += (e2 * inv_w)[:, None] * o2
    elif num_splits == 4:
        cta0 = cta_first
        cta1 = cta_first + 1
        cta2 = cta_first + 2
        cta3 = cta_first + 3
        s0 = cta0 * blocks_per_cta + min(cta0, num_long_ctas)
        s1 = cta1 * blocks_per_cta + min(cta1, num_long_ctas)
        s2 = cta2 * blocks_per_cta + min(cta2, num_long_ctas)
        s3 = cta3 * blocks_per_cta + min(cta3, num_long_ctas)
        row0 = (cta0 * 2 + tl.where(s0 >= prefix0, 0, 1)) * BLOCK_HEADS + h_offs
        row1 = (cta1 * 2 + tl.where(s1 >= prefix0, 0, 1)) * BLOCK_HEADS + h_offs
        row2 = (cta2 * 2 + tl.where(s2 >= prefix0, 0, 1)) * BLOCK_HEADS + h_offs
        row3 = (cta3 * 2 + tl.where(s3 >= prefix0, 0, 1)) * BLOCK_HEADS + h_offs
        l0 = tl.load(lse_part_ptr + row0)
        l1 = tl.load(lse_part_ptr + row1)
        l2 = tl.load(lse_part_ptr + row2)
        l3 = tl.load(lse_part_ptr + row3)
        max_lse = tl.maximum(tl.maximum(l0, l1), tl.maximum(l2, l3))
        max_safe = tl.where(max_lse == float("-inf"), 0.0, max_lse)
        e0 = tl.exp(l0 - max_safe)
        e1 = tl.exp(l1 - max_safe)
        e2 = tl.exp(l2 - max_safe)
        e3 = tl.exp(l3 - max_safe)
        sum_w = e0 + e1 + e2 + e3
        empty = sum_w == 0.0
        lse_global = max_safe + tl.log(tl.where(empty, 1.0, sum_w))
        inv_w = tl.where(empty, 0.0, 1.0 / tl.where(empty, 1.0, sum_w))
        o0 = tl.load(
            o_part_ptr + row0[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :]
        )
        acc = (e0 * inv_w)[:, None] * o0
        o1 = tl.load(
            o_part_ptr + row1[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :]
        )
        acc += (e1 * inv_w)[:, None] * o1
        o2 = tl.load(
            o_part_ptr + row2[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :]
        )
        acc += (e2 * inv_w)[:, None] * o2
        o3 = tl.load(
            o_part_ptr + row3[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :]
        )
        acc += (e3 * inv_w)[:, None] * o3
    else:
        split_offs = tl.arange(0, BLOCK_SPLITS)
        cta_ids = cta_first + split_offs
        split_mask = split_offs < num_splits
        cta_start = cta_ids * blocks_per_cta + tl.minimum(cta_ids, num_long_ctas)
        part_rows = (cta_ids * 2 + tl.where(cta_start >= prefix0, 0, 1)) * BLOCK_HEADS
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
            cta = cta_first + s
            cta_s = cta * blocks_per_cta + tl.minimum(cta, num_long_ctas)
            row_base = (
                cta * 2 + tl.where(cta_s >= prefix0, 0, 1)
            ) * BLOCK_HEADS + h_offs
            weight = tl.exp(tl.load(lse_part_ptr + row_base) - lse_safe)
            o_partial = tl.load(
                o_part_ptr
                + row_base[:, None].to(tl.int64) * FULL_HEAD_DIM
                + dim_offs[None, :]
            )
            acc += weight[:, None] * o_partial

    tl.store(
        lse_ptr + batch_idx.to(tl.int64) * NUM_Q_HEADS + head_ids.to(tl.int64),
        tl.where(empty, float("inf"), lse_global),
    )
    acc = tl.where(empty[:, None], 0.0, acc)
    o_row = (batch_idx * NUM_Q_HEADS + head_ids[:, None]).to(tl.int64) * FULL_HEAD_DIM
    tl.store(o_ptr + o_row + dim_offs[None, :], acc.to(tl.bfloat16))


# ============================================================================
# Host launch planning & direct Triton 3.6 C launcher
# ============================================================================


def can_use_dense_hopper(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
) -> bool:
    if not is_hopper():
        return False
    if (
        q.dtype != torch.bfloat16
        or k_cache.dtype != torch.bfloat16
        or q.ndim != 4
        or k_cache.ndim != 4
        or block_table.ndim != 2
        or cache_seqlens.ndim != 1
    ):
        return False
    if (
        q.shape[0] <= 0
        or q.shape[1] != 1
        or q.shape[2] % BLOCK_HEADS.value != 0
        or q.shape[3] != DENSE_Q_DIM.value
    ):
        return False
    if (
        k_cache.shape[1] != BLOCK_TOKENS.value
        or k_cache.shape[2] != 1
        or k_cache.shape[3] != DENSE_Q_DIM.value
    ):
        return False
    if (
        block_table.dtype != torch.int32
        or cache_seqlens.dtype != torch.int32
        or block_table.stride(-1) != 1
        or not cache_seqlens.is_contiguous()
        or not out.is_contiguous()
        or not lse.is_contiguous()
    ):
        return False
    stride_tok_bytes = k_cache.stride(1) * 2
    stride_page_bytes = k_cache.stride(0) * 2
    return (
        k_cache.stride(-1) == 1
        and stride_tok_bytes % 16 == 0
        and stride_tok_bytes < (1 << 26)
        and stride_page_bytes % 16 == 0
        and k_cache.data_ptr() % 16 == 0
    )


class _DensePlan:
    def __init__(self, key):
        (
            device_idx,
            num_q_heads,
            sched_mode,
            use_smem_ep,
            use_pdl,
            lpt_max_bh,
            heads_per_cta,
            block_splits,
            num_bufs,
        ) = key
        self.key = key
        self.device_idx = device_idx
        self.stream = driver.active.get_current_stream
        self.use_pdl = use_pdl
        whole_bh = sched_mode in (0, 4)
        needs_sched = sched_mode in (3, 4)
        c0_regs = HOPPER_DENSE_C0_EP_REGS if use_smem_ep else HOPPER_DENSE_C0_REGS
        self.main_constexprs = {
            "NUM_Q_HEADS": num_q_heads,
            "NUM_KV_BUFS": num_bufs,
            "SCHED_MODE": sched_mode,
            "USE_SMEM_EP": use_smem_ep,
            "C0_REGS": c0_regs,
            "C1_REGS": HOPPER_DENSE_C1_REGS,
        }
        if sched_mode == 4:
            self.sched_constexprs = {"MAX_BH": lpt_max_bh}
        else:
            self.sched_constexprs = {"CHUNK": 256}
        self.combine_constexprs = {
            "HEADS_PER_CTA": heads_per_cta,
            "BLOCK_SPLITS": block_splits,
            "USE_PDL": use_pdl,
        }
        self.main_constexpr_vals = tuple(self.main_constexprs.values())
        self.sched_constexpr_vals = tuple(self.sched_constexprs.values())
        self.combine_constexpr_vals = tuple(self.combine_constexprs.values())

        with torch.cuda.device(device_idx):
            main_compiled = _hopper_dense_tle_kernel.warmup(
                torch.bfloat16,
                torch.bfloat16,
                torch.uint8,
                torch.int32,
                torch.int32,
                torch.int32,
                torch.float32,
                torch.float32,
                torch.float32,
                0.05,
                2,
                0,
                1,
                73728,
                1152,
                16,
                128,
                1,
                **self.main_constexprs,
                grid=(1,),
                num_warps=8,
            )
            self.main_compiled = main_compiled
            self.main_launch_fn, self.main_prefix = make_direct_prefix(main_compiled)

            if needs_sched:
                sched_kernel = (
                    _hopper_dense_lpt_sched_kernel
                    if sched_mode == 4
                    else _hopper_dense_sched_kernel
                )
                sched_compiled = sched_kernel.warmup(
                    torch.int32,
                    torch.int32,
                    1,
                    1,
                    1,
                    **self.sched_constexprs,
                    grid=(1,),
                    num_warps=4,
                )
                self.sched_kernel = sched_kernel
                self.sched_compiled = sched_compiled
                self.sched_launch_fn, self.sched_prefix = make_direct_prefix(
                    sched_compiled
                )
            else:
                self.sched_kernel = None
                self.sched_compiled = None
                self.sched_launch_fn = None
                self.sched_prefix = None

            if not whole_bh:
                combine_compiled = _hopper_dense_combine_kernel.warmup(
                    torch.float32,
                    torch.float32,
                    torch.bfloat16,
                    torch.float32,
                    torch.int32,
                    num_q_heads,
                    num_q_heads // BLOCK_HEADS.value,
                    1,
                    **self.combine_constexprs,
                    grid=(1,),
                    num_warps=4,
                    launch_pdl=use_pdl,
                )
                self.combine_compiled = combine_compiled
                self.combine_launch_fn, self.combine_prefix = make_direct_prefix(
                    combine_compiled
                )
            else:
                self.combine_compiled = None
                self.combine_launch_fn = None
                self.combine_prefix = None


def _get_plan(key) -> _DensePlan:
    global _last_plan
    p = _last_plan
    if p is not None and p.key == key:
        return p
    with _plan_lock:
        p = _plans.get(key)
        if p is None:
            p = _DensePlan(key)
            _plans[key] = p
            if len(_plans) > _PLAN_CACHE_LIMIT:
                _plans.popitem(last=False)
        else:
            _plans.move_to_end(key)
        _last_plan = p
        return p


def dense_decode_hopper(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float | None = None,
    sched_meta=None,
    num_bufs: int = 2,
):
    global _last_dispatch_key, _last_dispatch_val
    batch, _, num_q_heads, d_qk = q.shape
    if not q.is_contiguous():
        q = q.contiguous()
    if sm_scale is None:
        sm_scale = d_qk**-0.5

    max_blocks = block_table.shape[1]
    stride_bt_batch = block_table.stride(0)
    stride_kv_page_bytes = k_cache.stride(0) * 2
    stride_kv_tok_bytes = k_cache.stride(1) * 2

    dev_idx = q.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    dkey = (dev_idx, batch, num_q_heads, max_blocks, num_bufs)
    if _last_dispatch_key == dkey:
        (
            plan,
            num_head_blocks,
            num_bh,
            sched_mode,
            grid_ctas,
            blocks_per_cta,
            num_long_ctas,
            all_direct,
            combine_grid,
        ) = _last_dispatch_val
    else:
        num_head_blocks = num_q_heads >> 6
        num_bh = batch * num_head_blocks
        num_sms = get_num_sms(dev_idx)
        lpt_max_bh = 0

        if num_bh > num_sms and num_bh <= 2048 and max_blocks <= 128:
            sched_mode = 4
            lpt_max_bh = max(256, 1 << (num_bh - 1).bit_length())
            grid_ctas = num_sms
            blocks_per_cta = num_bh // grid_ctas
            num_long_ctas = num_bh % grid_ctas
            all_direct = True
            est_splits = 1
        elif max_blocks <= 8 or (num_bh * 2 > num_sms and num_bh <= num_sms):
            sched_mode = 0
            grid_ctas = num_sms if num_sms < num_bh else num_bh
            blocks_per_cta = num_bh // grid_ctas
            num_long_ctas = num_bh % grid_ctas
            all_direct = True
            est_splits = 1
        else:
            sched_mode = 3
            total_max = num_bh * max_blocks
            grid_ctas = num_sms if num_sms < total_max else total_max
            blocks_per_cta = total_max // grid_ctas
            num_long_ctas = total_max % grid_ctas
            all_direct = False
            est_splits = min(
                grid_ctas,
                max_blocks,
                (max(max_blocks - 2, 0) // max(blocks_per_cta, 1)) + 2,
            )

        if num_bh <= 4:
            heads_per_cta = 1
        elif num_bh <= 64:
            heads_per_cta = 2
        else:
            heads_per_cta = 4
        whole_bh = sched_mode in (0, 4)
        if whole_bh:
            block_splits = 2
        else:
            max_splits = grid_ctas if grid_ctas < max_blocks else max_blocks
            n_sp = max_splits if max_splits > 2 else 2
            block_splits = 1 << (n_sp - 1).bit_length()

        use_smem_ep = whole_bh and max_blocks <= 12
        combine_grid = num_bh * (64 // heads_per_cta)
        use_pdl = (not all_direct) and (est_splits <= 10 or num_bh <= 2)
        plan_key = (
            dev_idx,
            num_q_heads,
            sched_mode,
            use_smem_ep,
            use_pdl,
            lpt_max_bh,
            heads_per_cta,
            block_splits,
            num_bufs,
        )
        plan = _get_plan(plan_key)
        _last_dispatch_key = dkey
        _last_dispatch_val = (
            plan,
            num_head_blocks,
            num_bh,
            sched_mode,
            grid_ctas,
            blocks_per_cta,
            num_long_ctas,
            all_direct,
            combine_grid,
        )

    stream = plan.stream(dev_idx)
    direct_ok = hooks_empty()

    if all_direct:
        o_part, lse_part = lse, lse
    else:
        o_part, lse_part = get_scratch(q.device, dev_idx, grid_ctas)

    if sched_mode in (3, 4):
        if sched_mode == 4:
            max_waves = (num_bh + grid_ctas - 1) // grid_ctas
            sched_len = max_waves * grid_ctas
        else:
            sched_len = num_bh + 3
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
            cs_p = cache_seqlens.data_ptr()
            sched_p = sched.data_ptr()
            if (
                direct_ok
                and plan.sched_launch_fn is not None
                and ((cs_p | sched_p) & 15) == 0
            ):
                plan.sched_launch_fn(
                    1,
                    1,
                    1,
                    stream,
                    *plan.sched_prefix,
                    cs_p,
                    sched_p,
                    num_bh,
                    grid_ctas,
                    num_head_blocks,
                    *plan.sched_constexpr_vals,
                )
            else:
                plan.sched_kernel[(1,)](
                    cache_seqlens,
                    sched,
                    num_bh,
                    grid_ctas,
                    num_head_blocks,
                    **plan.sched_constexprs,
                    num_warps=4,
                )
            if sched_meta is not None and not is_capturing:
                sched_meta.tile_scheduler_metadata = sched
    else:
        sched = cache_seqlens

    q_ptr = q.data_ptr()
    o_ptr = out.data_ptr()
    kv_ptr = k_cache.data_ptr()
    bt_ptr = block_table.data_ptr()
    cs_ptr = cache_seqlens.data_ptr()
    sched_ptr = sched.data_ptr()
    lse_ptr = lse.data_ptr()
    op_ptr = o_part.data_ptr()
    lp_ptr = lse_part.data_ptr()

    ptrs_aligned = (
        (
            q_ptr
            | o_ptr
            | kv_ptr
            | bt_ptr
            | cs_ptr
            | sched_ptr
            | lse_ptr
            | op_ptr
            | lp_ptr
        )
        & 15
    ) == 0

    lse_s0, lse_s1, _ = lse.stride()
    main_scalars = (
        float(sm_scale),
        blocks_per_cta,
        num_long_ctas,
        num_bh,
        stride_kv_page_bytes,
        stride_kv_tok_bytes,
        stride_bt_batch,
        lse_s0,
        lse_s1,
    )

    if direct_ok and ptrs_aligned and plan.main_launch_fn is not None:
        plan.main_launch_fn(
            grid_ctas,
            1,
            1,
            stream,
            *plan.main_prefix,
            q_ptr,
            o_ptr,
            kv_ptr,
            bt_ptr,
            cs_ptr,
            sched_ptr,
            lse_ptr,
            op_ptr,
            lp_ptr,
            *main_scalars,
            *plan.main_constexpr_vals,
        )
    else:
        _hopper_dense_tle_kernel[(grid_ctas,)](
            q,
            out,
            k_cache.view(torch.uint8),
            block_table,
            cache_seqlens,
            sched,
            lse,
            o_part,
            lse_part,
            *main_scalars,
            **plan.main_constexprs,
            num_warps=8,
        )

    if not all_direct:
        combine_scalars = (num_q_heads, num_head_blocks, num_bh)
        if direct_ok and ptrs_aligned and plan.combine_launch_fn is not None:
            plan.combine_launch_fn(
                combine_grid,
                1,
                1,
                stream,
                *plan.combine_prefix,
                op_ptr,
                lp_ptr,
                o_ptr,
                lse_ptr,
                sched_ptr,
                *combine_scalars,
                *plan.combine_constexpr_vals,
            )
        else:
            _hopper_dense_combine_kernel[(combine_grid,)](
                o_part,
                lse_part,
                out,
                lse,
                sched,
                *combine_scalars,
                **plan.combine_constexprs,
                num_warps=4,
                launch_pdl=plan.use_pdl,
            )

    return out, lse
