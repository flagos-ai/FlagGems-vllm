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

"""NVIDIA Hopper (SM90) TLE warp-specialized MODEL1 sparse FP8 MLA decode.

Layout (584 bytes/token, d_qk == d_v == 512):
  Per page of `page_size` tokens:
    [0 : page_size * 576)                token data (448B FP8 NoPE + 128B BF16 RoPE)
    [page_size * 576 : page_size * 584)  8 uint8 E8M0 scale bytes per token

Architecture (16 warps/CTA = 512 threads, 0 spills, ~214 KB smem):
  - Producer (8 warps = 256 threads, 48 regs/thread, 2 warps/SMSP):
      * Loads Q directly via 128B-swizzled `cp.async.cg.shared.global.L2::128B`
        (eliminating TensorDescriptor/TMA scratch so Triton 3.6's direct C
        launcher dispatches with minimal host overhead).
      * Gathers each 64-token KV block with 8 coalesced lanes per token
        (full 128B L2 cache-line reads via `ld.global.nc.L1::evict_first.L2::128B.v4`,
        register double-buffered across group pairs) while RoPE streams
        asynchronously via `cp.async.cg` directly into swizzled strip 7.
      * Dequantizes E4M3 -> BF16 with pure bitwise `prmt + shr + and + lop3`
        and a single fused `mul.rn.bf16x2` (exact for all 254 finite E4M3 values
        including subnormals, with a rare `e > 134` exact guard), then writes
        128B-swizzled `st.shared.v4.b32` directly to KV smem with zero staging
        smem and zero producer barriers.
  - Consumer 0 (4 warps, 240 regs/thread):
      Full 512-dim QK WGMMA, online softmax, publishes P/alpha to consumer 1,
      and runs two `wgmma.m64n128k16` for PV[0:256) (keeping each MMA under the
      128-reg entry target required by 16-warp ptxas while retaining 240 regs
      via `setmaxnreg.inc`).
  - Consumer 1 (4 warps, 176 regs/thread):
      Runs two `wgmma.m64n128k16` for PV[256:512) in parallel with consumer 0.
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
    PAGE_TOKEN_BYTES,
    tle_subslice,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops._flash_mla_hopper_common import (
    GDC_LAUNCH_DEPENDENTS_ASM,
    STORE_O_C0_ASM_4W,
    STORE_O_C1_ASM_4W,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops._flash_mla_hopper_common import (
    get_num_sms as _get_num_sms,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops._flash_mla_hopper_common import (
    get_scratch as _get_scratch,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops._flash_mla_hopper_common import (
    hooks_empty as _hooks_empty,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops._flash_mla_hopper_common import (
    is_hopper as _is_hopper,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops._flash_mla_hopper_common import (
    is_pow2 as _is_pow2,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops._flash_mla_hopper_common import (
    make_direct_prefix as _make_direct_prefix,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops._flash_mla_hopper_model1_aux import (
    DEQUANT_ASM_GEN,
    DEQUANT_ASM_GEN_4S,
    DEQUANT_ASM_POW2,
    DEQUANT_ASM_POW2_4S,
    LOAD_Q_ASM_8W,
    STORE_POOL_DESC_ASM,
    STORE_POOL_DESC_SYNC_ASM,
    _hopper_model1_combine_kernel,
    _hopper_model1_lpt_sched_kernel,
    _hopper_model1_sched_kernel,
    _seg_valid_blocks,
)

QUARTER_HEAD_DIM = tl.constexpr(128)

# Dynamic length-aware scheduling only pays off once a batch-head holds enough
# blocks for per-request length skew to outweigh metadata + combine cost.
MIN_BLOCKS_FOR_DYNAMIC_SCHED = 8

# Register budgets (total = 2048 warp-regs = 65536 regs/SM):
#   - P=56, C0=240, C1=160 across both direct/split and stmatrix->Q epilogue
#     so the 4-slot load ring runs with minimal/zero producer spills everywhere.
HOPPER_C0_REGS = 240
HOPPER_C0_EP_REGS = 256
HOPPER_C1_REGS = 160

_PLAN_CACHE_LIMIT = 256
_plan_lock = threading.Lock()
_plans: OrderedDict = OrderedDict()
_last_plan = None
_last_dispatch_key = None
_last_dispatch_val = None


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
                p_mid = tl.load(sched_ptr + mid)
                if p_mid <= blk:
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
# Producer & Consumer partitions
# ============================================================================


@triton.jit
def _dequant_store_hopper(
    kv_slot,
    mask_slot,
    desc_saddr,
    blk_in_pool,
    IS_POW2_PAGE: tl.constexpr,
    USE_4SLOT: tl.constexpr,
):
    kv_base = tle.gpu.local_ptr(kv_slot, (0, 0)).to(tl.uint64).to(tl.uint32)
    mask_base = tle.gpu.local_ptr(mask_slot, (0,)).to(tl.uint64).to(tl.uint32)
    dummy = tl.arange(0, 256)
    args = [
        desc_saddr,
        kv_base,
        blk_in_pool,
        dummy,
        mask_base,
    ]
    if IS_POW2_PAGE:
        if USE_4SLOT:
            tl.inline_asm_elementwise(
                DEQUANT_ASM_POW2_4S,
                "=r,r,r,r,r,r",
                args,
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )
        else:
            tl.inline_asm_elementwise(
                DEQUANT_ASM_POW2,
                "=r,r,r,r,r,r",
                args,
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )
    else:
        if USE_4SLOT:
            tl.inline_asm_elementwise(
                DEQUANT_ASM_GEN_4S,
                "=r,r,r,r,r,r",
                args,
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )
        else:
            tl.inline_asm_elementwise(
                DEQUANT_ASM_GEN,
                "=r,r,r,r,r,r",
                args,
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )


@triton.jit
def _hopper_model1_producer(
    q_ptr,
    main_kv_ptr,
    indices_ptr,
    extra_kv_ptr,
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
    q_smem,
    kv_smem,
    mask_smem,
    pool_smem,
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
    USE_4SLOT: tl.constexpr,
):
    NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
    WHOLE_BH: tl.constexpr = (SCHED_MODE == 0) or (SCHED_MODE == 4)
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
    dummy = tl.arange(0, 256)
    q_smem_base = tle.gpu.local_ptr(q_smem.slot(0), (0, 0)).to(tl.uint64).to(tl.uint32)
    pool_smem_base = tle.gpu.local_ptr(pool_smem, (0,)).to(tl.uint64).to(tl.uint32)

    while blk < blk_end:
        cur_bh = (
            tl.load(sched_ptr + blk * tl.num_programs(0) + tl.program_id(0))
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
        q_src = q_ptr + q_row0.to(tl.int64) * FULL_HEAD_DIM
        tle.gpu.barrier_wait(q_empty[0], phaseIdx=seg_idx)
        tl.inline_asm_elementwise(
            LOAD_Q_ASM_8W,
            "=r,l,r,r",
            [q_src.to(tl.uint64), q_smem_base, dummy],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )

        main_tokens = (
            indices_ptr
            + batch_idx.to(tl.int64) * stride_indices_batch
            + (0 if SEQ_Q == 1 else seq_q_idx.to(tl.int64) * stride_indices_seq)
        ).to(tl.uint64)
        main_kv_len = tl.load(topk_len_ptr + batch_idx) if HAVE_TOPK_LEN else TOPK
        if HAVE_EXTRA:
            tl.inline_asm_elementwise(
                STORE_POOL_DESC_ASM,
                "=r,r,l,l,r,r,r,r,r",
                [
                    pool_smem_base,
                    main_kv_ptr.to(tl.uint64),
                    main_tokens,
                    main_kv_len,
                    main_stride_page,
                    main_page_arg,
                    main_num_tokens,
                    dummy,
                ],
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )
            extra_tokens = (
                extra_indices_ptr
                + batch_idx.to(tl.int64) * stride_extra_indices_batch
                + (
                    0
                    if SEQ_Q == 1
                    else seq_q_idx.to(tl.int64) * stride_extra_indices_seq
                )
            ).to(tl.uint64)
            extra_kv_len = (
                tl.load(extra_topk_len_ptr + batch_idx)
                if HAVE_EXTRA_TOPK_LEN
                else EXTRA_TOPK
            )
            tl.inline_asm_elementwise(
                STORE_POOL_DESC_SYNC_ASM,
                "=r,r,l,l,r,r,r,r,r",
                [
                    pool_smem_base + 32,
                    extra_kv_ptr.to(tl.uint64),
                    extra_tokens,
                    extra_kv_len,
                    extra_stride_page,
                    extra_page_arg,
                    extra_num_tokens,
                    dummy,
                ],
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )
        else:
            tl.inline_asm_elementwise(
                STORE_POOL_DESC_SYNC_ASM,
                "=r,r,l,l,r,r,r,r,r",
                [
                    pool_smem_base,
                    main_kv_ptr.to(tl.uint64),
                    main_tokens,
                    main_kv_len,
                    main_stride_page,
                    main_page_arg,
                    main_num_tokens,
                    dummy,
                ],
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )

        # Single unified loop with SMEM pool descriptors keeps zero pool
        # pointers/strides/lengths live in producer registers across DEQUANT.
        for i in range(seg_len):
            cur = blk_in_bh + i
            buf = kv_cnt % NUM_KV_BUFS
            cycle = kv_cnt // NUM_KV_BUFS
            tle.gpu.barrier_wait(kv_empty[buf], phaseIdx=cycle)
            if HAVE_EXTRA:
                is_extra = cur >= n_main
                desc_addr = pool_smem_base + tl.where(is_extra, 32, 0)
                pool_blk = tl.where(is_extra, cur - n_main, cur)
            else:
                desc_addr = pool_smem_base
                pool_blk = cur
            _dequant_store_hopper(
                kv_smem.slot(buf),
                mask_smem.slot(buf),
                desc_addr,
                pool_blk,
                IS_POW2_PAGE,
                USE_4SLOT,
            )
            tle.gpu.barrier_arrive(kv_full[buf], phaseIdx=cycle)
            kv_cnt += 1

        blk += 1 if WHOLE_BH else seg_len
        bh_idx += 1
        blk_in_bh = 0
        seg_idx += 1


@triton.jit
def _hopper_model1_consumer0(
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
    NUM_P_BUFS: tl.constexpr,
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
            if (not USE_SMEM_EP) and (i == seg_len - 1):
                tle.gpu.barrier_arrive(q_empty[0], phaseIdx=seg_idx)

            addmask = tl.load(tle.gpu.local_ptr(mask_smem.slot(buf)))
            qk = qk * sm_scale_log2 + addmask[None, :]

            m_new = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_new[:, None])
            alpha = tl.math.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_new
            p_bf16 = p.to(tl.bfloat16)

            p_slot = p_cnt % NUM_P_BUFS
            p_cycle = p_cnt // NUM_P_BUFS
            tle.gpu.barrier_wait(p_empty[p_slot], phaseIdx=p_cycle)
            tl.store(tle.gpu.local_ptr(alpha_smem.slot(p_slot)), alpha)
            tl.store(tle.gpu.local_ptr(p_smem.slot(p_slot)), p_bf16)
            tle.gpu.barrier_arrive(p_full[p_slot], phaseIdx=p_cycle)
            p_cnt += 1

            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc0 = tle.gpu.wgmma(
                p_bf16,
                tle_subslice(kv.slot(buf), [0, 0], [BLOCK_TOKENS, QUARTER_HEAD_DIM]),
                acc0,
            )
            acc1 = tle.gpu.wgmma(
                p_bf16,
                tle_subslice(
                    kv.slot(buf),
                    [0, QUARTER_HEAD_DIM],
                    [BLOCK_TOKENS, QUARTER_HEAD_DIM],
                ),
                acc1,
            )
            acc0 = tle.gpu.wgmma_wait(0, acc0)
            acc1 = tle.gpu.wgmma_wait(0, acc1)
            tle.gpu.barrier_arrive(kv_empty[buf], phaseIdx=cycle)
            kv_cnt += 1

        if (not USE_SMEM_EP) and (seg_len == 0):
            tle.gpu.barrier_arrive(q_empty[0], phaseIdx=seg_idx)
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
                * stride_lse_head
                + seq_q_idx,
                lse_out,
            )
            factor = 1.0 / l_safe
            if HAVE_SINK:
                sink = tl.load(attn_sink_ptr + head_block_idx * BLOCK_HEADS + head_offs)
                factor = factor * tl.where(
                    sink == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(sink - lse_val))
                )
            factor = tl.where(empty, 0.0, factor)
        else:
            lse_part = tl.where(empty, float("-inf"), lse_val)
            part_row = (pid * 2 + tl.where(seg_idx == 0, 0, 1)) * BLOCK_HEADS
            tl.store(lse_part_ptr + part_row + head_offs, lse_part)
            factor = tl.where(empty, 0.0, 1.0 / l_safe)

        tle.gpu.barrier_wait(o_scale_empty[0], phaseIdx=seg_idx)
        tl.store(tle.gpu.local_ptr(o_scale_smem.slot(0)), factor)
        tle.gpu.barrier_arrive(o_scale_full[0], phaseIdx=seg_idx)

        if full_bh:
            q_row0 = (batch_idx * SEQ_Q + seq_q_idx) * NUM_Q_HEADS + (
                head_block_idx * BLOCK_HEADS
            )
            if USE_SMEM_EP:
                o_row_ptr = o_ptr + q_row0.to(tl.int64) * FULL_HEAD_DIM
                tl.store(
                    tle.gpu.local_ptr(
                        tle_subslice(q.slot(0), [0, 0], [BLOCK_HEADS, QUARTER_HEAD_DIM])
                    ),
                    (acc0 * factor[:, None]).to(tl.bfloat16),
                )
                tl.store(
                    tle.gpu.local_ptr(
                        tle_subslice(
                            q.slot(0),
                            [0, QUARTER_HEAD_DIM],
                            [BLOCK_HEADS, QUARTER_HEAD_DIM],
                        )
                    ),
                    (acc1 * factor[:, None]).to(tl.bfloat16),
                )
                q_base = (
                    tle.gpu.local_ptr(q.slot(0), (0, 0)).to(tl.uint64).to(tl.uint32)
                )
                tl.inline_asm_elementwise(
                    STORE_O_C0_ASM_4W,
                    "=r,l,r,r",
                    [o_row_ptr.to(tl.uint64), q_base, tl.arange(0, 128)],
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
def _hopper_model1_consumer1(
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
    q,
    kv,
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
    HAVE_TOPK_LEN: tl.constexpr,
    HAVE_EXTRA: tl.constexpr,
    HAVE_EXTRA_TOPK_LEN: tl.constexpr,
    NUM_KV_BUFS: tl.constexpr,
    NUM_P_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    USE_SMEM_EP: tl.constexpr,
    PARTITION_ID: tl.constexpr,
):
    NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
    WHOLE_BH: tl.constexpr = (SCHED_MODE == 0) or (SCHED_MODE == 4)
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
            p_slot = p_cnt % NUM_P_BUFS
            p_cycle = p_cnt // NUM_P_BUFS
            tle.gpu.barrier_wait(p_full[p_slot], phaseIdx=p_cycle)
            alpha = tl.load(tle.gpu.local_ptr(alpha_smem.slot(p_slot)))
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc0 = tle.gpu.wgmma(
                p_smem.slot(p_slot),
                tle_subslice(
                    kv.slot(buf), [0, HALF_HEAD_DIM], [BLOCK_TOKENS, QUARTER_HEAD_DIM]
                ),
                acc0,
            )
            acc1 = tle.gpu.wgmma(
                p_smem.slot(p_slot),
                tle_subslice(
                    kv.slot(buf),
                    [0, HALF_HEAD_DIM + QUARTER_HEAD_DIM],
                    [BLOCK_TOKENS, QUARTER_HEAD_DIM],
                ),
                acc1,
            )
            acc0 = tle.gpu.wgmma_wait(0, acc0)
            acc1 = tle.gpu.wgmma_wait(0, acc1)
            tle.gpu.barrier_arrive(p_empty[p_slot], phaseIdx=p_cycle)
            p_cnt += 1
            tle.gpu.barrier_arrive(kv_empty[buf], phaseIdx=cycle)
            kv_cnt += 1

        tle.gpu.barrier_wait(o_scale_full[0], phaseIdx=seg_idx)
        factor = tl.load(tle.gpu.local_ptr(o_scale_smem.slot(0)))
        tle.gpu.barrier_arrive(o_scale_empty[0], phaseIdx=seg_idx)

        full_bh = True if WHOLE_BH else (seg_len == n_valid)
        if full_bh:
            q_row0 = (batch_idx * SEQ_Q + seq_q_idx) * NUM_Q_HEADS + (
                head_block_idx * BLOCK_HEADS
            )
            if USE_SMEM_EP:
                o_row_ptr = o_ptr + q_row0.to(tl.int64) * FULL_HEAD_DIM
                tl.store(
                    tle.gpu.local_ptr(
                        tle_subslice(
                            q.slot(0),
                            [0, HALF_HEAD_DIM],
                            [BLOCK_HEADS, QUARTER_HEAD_DIM],
                        )
                    ),
                    (acc0 * factor[:, None]).to(tl.bfloat16),
                )
                tl.store(
                    tle.gpu.local_ptr(
                        tle_subslice(
                            q.slot(0),
                            [0, HALF_HEAD_DIM + QUARTER_HEAD_DIM],
                            [BLOCK_HEADS, QUARTER_HEAD_DIM],
                        )
                    ),
                    (acc1 * factor[:, None]).to(tl.bfloat16),
                )
                q_base = (
                    tle.gpu.local_ptr(q.slot(0), (0, 0)).to(tl.uint64).to(tl.uint32)
                )
                tl.inline_asm_elementwise(
                    STORE_O_C1_ASM_4W,
                    "=r,l,r,r",
                    [o_row_ptr.to(tl.uint64), q_base, tl.arange(0, 128)],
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
        "TOPK",
        "EXTRA_TOPK",
        "NUM_MAIN_BLOCKS",
        "NUM_BLOCKS",
        "BLOCKS_PER_CTA",
        "NUM_LONG_CTAS",
        "NUM_BH",
        "main_stride_page",
        "main_page_size",
        "main_num_tokens",
        "extra_stride_page",
        "extra_page_size",
        "extra_num_tokens",
        "stride_indices_batch",
        "stride_indices_seq",
        "stride_extra_indices_batch",
        "stride_extra_indices_seq",
        "stride_lse_batch",
        "stride_lse_head",
    ]
)
def _hopper_model1_tle_kernel(
    q_ptr,
    o_ptr,
    main_kv_ptr,
    indices_ptr,
    extra_kv_ptr,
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
    main_page_size,
    main_num_tokens,
    extra_stride_page,
    extra_page_size,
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
    NUM_P_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    IS_POW2_PAGE: tl.constexpr,
    USE_SMEM_EP: tl.constexpr,
    USE_4SLOT: tl.constexpr,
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
        [NUM_P_BUFS, BLOCK_HEADS, BLOCK_TOKENS],
        dtype=tl.bfloat16,
        layout=None,
        scope=tle.gpu.smem,
    )
    alpha_smem = tle.gpu.alloc(
        [NUM_P_BUFS, BLOCK_HEADS],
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
    pool_smem = tle.gpu.alloc(
        [8],
        dtype=tl.int64,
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
    p_full = tle.gpu.alloc_barriers(num_barriers=NUM_P_BUFS, arrive_count=1)
    p_empty = tle.gpu.alloc_barriers(
        num_barriers=NUM_P_BUFS, arrive_count=1, init=tle.gpu.READY
    )
    o_scale_full = tle.gpu.alloc_barriers(num_barriers=1, arrive_count=1)
    o_scale_empty = tle.gpu.alloc_barriers(
        num_barriers=1, arrive_count=1, init=tle.gpu.READY
    )

    tle.gpu.warp_specialize(
        [
            (
                _hopper_model1_producer,
                (
                    q_ptr,
                    main_kv_ptr,
                    indices_ptr,
                    extra_kv_ptr,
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
                    main_page_size,
                    main_num_tokens,
                    extra_stride_page,
                    extra_page_size,
                    extra_num_tokens,
                    stride_indices_batch,
                    stride_indices_seq,
                    stride_extra_indices_batch,
                    stride_extra_indices_seq,
                    q,
                    kv,
                    mask_smem,
                    pool_smem,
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
                    USE_4SLOT,
                ),
            ),
            (
                _hopper_model1_consumer0,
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
                    NUM_P_BUFS,
                    SCHED_MODE,
                    USE_SMEM_EP,
                    1,
                ),
            ),
            (
                _hopper_model1_consumer1,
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
                    q,
                    kv,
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
                    HAVE_TOPK_LEN,
                    HAVE_EXTRA,
                    HAVE_EXTRA_TOPK_LEN,
                    NUM_KV_BUFS,
                    NUM_P_BUFS,
                    SCHED_MODE,
                    USE_SMEM_EP,
                    2,
                ),
            ),
        ],
        [4, 4],
        [C0_REGS, C1_REGS],
    )


# ============================================================================
# Host launch planning & direct Triton 3.6 C launcher
# ============================================================================


def _cache_is_supported(cache: torch.Tensor) -> bool:
    if cache.dtype not in (torch.uint8, torch.float8_e4m3fn, torch.int8):
        return False
    if cache.shape[-1] != PAGE_TOKEN_BYTES:
        return False
    stride_page = cache.stride(0)
    return (
        cache.stride(-1) == 1
        and cache.stride(1) == PAGE_TOKEN_BYTES
        and stride_page % 16 == 0
        and stride_page < (1 << 31)
        and cache.data_ptr() % 16 == 0
    )


def can_use_model1_hopper(
    q: torch.Tensor,
    kv_584: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    extra_kv: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
) -> bool:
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
    if attn_sink is not None and not attn_sink.is_contiguous():
        return False
    if not _cache_is_supported(kv_584):
        return False
    if extra_kv is not None:
        if not _cache_is_supported(extra_kv):
            return False
        if extra_indices is None or extra_indices.shape[-1] % BLOCK_TOKENS.value != 0:
            return False
    return True


class _Model1Plan:
    def __init__(self, key):
        (
            device_idx,
            num_q_heads,
            seq_q,
            have_sink,
            have_topk_len,
            have_extra,
            have_extra_topk_len,
            sched_mode,
            is_pow2_page,
            use_smem_ep,
            use_4slot,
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
        c0_regs = HOPPER_C0_EP_REGS if use_smem_ep else HOPPER_C0_REGS
        self.main_constexprs = {
            "NUM_Q_HEADS": num_q_heads,
            "SEQ_Q": seq_q,
            "HAVE_SINK": have_sink,
            "HAVE_TOPK_LEN": have_topk_len,
            "HAVE_EXTRA": have_extra,
            "HAVE_EXTRA_TOPK_LEN": have_extra_topk_len,
            "NUM_KV_BUFS": num_bufs,
            "NUM_P_BUFS": 1,
            "SCHED_MODE": sched_mode,
            "IS_POW2_PAGE": is_pow2_page,
            "USE_SMEM_EP": use_smem_ep,
            "USE_4SLOT": use_4slot,
            "C0_REGS": c0_regs,
            "C1_REGS": HOPPER_C1_REGS,
        }
        if sched_mode == 4:
            self.sched_constexprs = {
                "MAX_BH": lpt_max_bh,
                "HAVE_TOPK_LEN": have_topk_len,
                "HAVE_EXTRA_TOPK_LEN": have_extra_topk_len,
            }
        else:
            self.sched_constexprs = {
                "CHUNK": 256,
                "HAVE_TOPK_LEN": have_topk_len,
                "HAVE_EXTRA_TOPK_LEN": have_extra_topk_len,
            }
        self.combine_constexprs = {
            "HEADS_PER_CTA": heads_per_cta,
            "BLOCK_SPLITS": block_splits,
            "HAVE_SINK": have_sink,
            "HAVE_TOPK_LEN": have_topk_len,
            "HAVE_EXTRA": have_extra,
            "HAVE_EXTRA_TOPK_LEN": have_extra_topk_len,
            "UNIFORM_SPLIT": sched_mode == 1,
            "DYNAMIC_SCHED": sched_mode == 3,
            "USE_PDL": use_pdl,
        }
        self.main_constexpr_vals = tuple(self.main_constexprs.values())
        self.sched_constexpr_vals = tuple(self.sched_constexprs.values())
        self.combine_constexpr_vals = tuple(self.combine_constexprs.values())

        with torch.cuda.device(device_idx):
            main_compiled = _hopper_model1_tle_kernel.warmup(
                torch.bfloat16,
                torch.bfloat16,
                torch.uint8,
                torch.int32,
                torch.uint8,
                torch.int32,
                torch.float32,
                torch.int32,
                torch.int32,
                torch.int32,
                torch.float32,
                torch.float32,
                torch.float32,
                0.05,
                128,
                0,
                2,
                2,
                2,
                0,
                1,
                37376,
                64,
                64,
                37376,
                64,
                0,
                128,
                128,
                128,
                128,
                64,
                1,
                **self.main_constexprs,
                grid=(1,),
                num_warps=8,
            )
            self.main_compiled = main_compiled
            self.main_launch_fn, self.main_prefix = _make_direct_prefix(main_compiled)

            if needs_sched:
                sched_kernel = (
                    _hopper_model1_lpt_sched_kernel
                    if sched_mode == 4
                    else _hopper_model1_sched_kernel
                )
                sched_compiled = sched_kernel.warmup(
                    torch.int32,
                    torch.int32,
                    torch.int32,
                    2,
                    0,
                    1,
                    1,
                    1,
                    **self.sched_constexprs,
                    grid=(1,),
                    num_warps=4,
                )
                self.sched_kernel = sched_kernel
                self.sched_compiled = sched_compiled
                self.sched_launch_fn, self.sched_prefix = _make_direct_prefix(
                    sched_compiled
                )
            else:
                self.sched_kernel = None
                self.sched_compiled = None
                self.sched_launch_fn = None
                self.sched_prefix = None

            if not whole_bh:
                combine_compiled = _hopper_model1_combine_kernel.warmup(
                    torch.float32,
                    torch.float32,
                    torch.float32,
                    torch.bfloat16,
                    torch.float32,
                    torch.int32,
                    torch.int32,
                    torch.int32,
                    num_q_heads,
                    seq_q,
                    num_q_heads // BLOCK_HEADS.value,
                    2,
                    2,
                    2,
                    0,
                    1,
                    **self.combine_constexprs,
                    grid=(1,),
                    num_warps=4,
                    launch_pdl=use_pdl,
                )
                self.combine_compiled = combine_compiled
                self.combine_launch_fn, self.combine_prefix = _make_direct_prefix(
                    combine_compiled
                )
            else:
                self.combine_compiled = None
                self.combine_launch_fn = None
                self.combine_prefix = None


def _get_plan(key) -> _Model1Plan:
    global _last_plan
    p = _last_plan
    if p is not None and p.key == key:
        return p
    with _plan_lock:
        p = _plans.get(key)
        if p is None:
            p = _Model1Plan(key)
            _plans[key] = p
            if len(_plans) > _PLAN_CACHE_LIMIT:
                _plans.popitem(last=False)
        else:
            _plans.move_to_end(key)
        _last_plan = p
        return p


def sparse_decode_model1_hopper(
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
    num_bufs: int = 2,
):
    global _last_dispatch_key, _last_dispatch_val
    batch, seq_q, num_q_heads, d_qk = q.shape
    if not q.is_contiguous():
        q = q.contiguous()
    idx_s0, idx_s1, idx_s2 = indices.stride()
    if idx_s2 != 1:
        indices = indices.contiguous()
        idx_s0, idx_s1, _ = indices.stride()

    topk = indices.shape[-1]
    kv_pages, main_page_size, _, _ = kv_584.shape
    main_stride_page = kv_584.stride(0)
    main_num_tokens = kv_pages * main_page_size

    have_extra = extra_kv is not None
    if have_extra:
        eidx_s0, eidx_s1, eidx_s2 = extra_indices.stride()
        if eidx_s2 != 1:
            extra_indices = extra_indices.contiguous()
            eidx_s0, eidx_s1, _ = extra_indices.stride()
        extra_topk = extra_indices.shape[-1]
        ekv_pages, extra_page_size, _, _ = extra_kv.shape
        extra_stride_page = extra_kv.stride(0)
        extra_num_tokens = ekv_pages * extra_page_size
        extra_kv_t = extra_kv
        extra_idx_t = extra_indices
    else:
        extra_topk = 0
        extra_page_size = main_page_size
        extra_stride_page = main_stride_page
        extra_num_tokens = 0
        extra_kv_t = kv_584
        extra_idx_t = indices
        eidx_s0, eidx_s1 = idx_s0, idx_s1

    if out is None:
        out = torch.empty(
            batch,
            seq_q,
            num_q_heads,
            512,
            dtype=q.dtype,
            device=q.device,
        )
    if lse is None:
        lse = torch.empty(
            batch, num_q_heads, seq_q, dtype=torch.float32, device=q.device
        )
    if sm_scale is None:
        sm_scale = d_qk**-0.5

    dev_idx = q.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    has_sink = attn_sink is not None
    has_tlen = topk_length is not None
    has_etlen = extra_topk_length is not None
    dkey = (
        dev_idx,
        batch,
        seq_q,
        num_q_heads,
        topk,
        extra_topk,
        main_page_size,
        extra_page_size,
        has_sink,
        has_tlen,
        have_extra,
        has_etlen,
        num_bufs,
    )
    if _last_dispatch_key == dkey:
        (
            plan,
            num_head_blocks,
            num_main_blocks,
            num_extra_blocks,
            num_blocks,
            num_bh,
            sched_mode,
            grid_ctas,
            blocks_per_cta,
            num_long_ctas,
            all_direct,
            combine_grid,
            main_page_arg,
            extra_page_arg,
        ) = _last_dispatch_val
    else:
        is_pow2_page = _is_pow2(main_page_size) and _is_pow2(extra_page_size)
        if is_pow2_page:
            main_page_arg = main_page_size.bit_length() - 1
            extra_page_arg = extra_page_size.bit_length() - 1
        else:
            main_page_arg = main_page_size
            extra_page_arg = extra_page_size

        num_head_blocks = num_q_heads >> 6
        num_main_blocks = topk >> 6
        num_extra_blocks = extra_topk >> 6
        num_blocks = num_main_blocks + num_extra_blocks
        num_bh = batch * seq_q * num_head_blocks
        total_blocks = num_bh * num_blocks
        num_sms = _get_num_sms(dev_idx)

        has_length = has_tlen or has_etlen
        cdiv_bh_sms = (num_bh + num_sms - 1) // num_sms
        cdiv_tot_sms = (total_blocks + num_sms - 1) // num_sms
        lpt_max_bh = 0

        # Five-regime Hopper schedule:
        #   4 (lpt_whole_bh):  >1 wave of short variable-length seqs -> Snake-LPT
        #                      whole-bh (<=1 blk skew, zero split/combine).
        #   0 (whole_bh):      each CTA owns whole bh(s); zero combine kernel.
        #   1 (uniform_split): each bh evenly split across splits_per_bh CTAs
        #                      with zero sched kernel and zero bh crossings.
        #   3 (dynamic_split): prefix-sum balanced split for long variable seqs.
        #   2 (general_split): static persistent split across num_sms CTAs.
        lpt_ok = has_length and num_bh > num_sms and num_bh <= 2048 and num_blocks <= 16
        whole_static_ok = (
            num_blocks <= 2
            or ((not has_length) and cdiv_bh_sms * num_blocks <= cdiv_tot_sms + 4)
            or (
                has_length
                and num_blocks < 16
                and num_bh * 2 > num_sms
                and num_bh <= num_sms
                and cdiv_bh_sms * num_blocks <= cdiv_tot_sms + 4
            )
        )
        splits_per_bh = (
            min(num_blocks, num_sms // num_bh) if num_bh * 2 <= num_sms else 1
        )
        uniform_ok = (
            splits_per_bh >= 2
            and ((not has_length) or num_blocks <= 16 or num_bh == 1)
            and (
                has_length
                or (num_blocks + splits_per_bh - 1) // splits_per_bh <= cdiv_tot_sms + 3
            )
        )
        dyn_split_ok = has_length and (
            num_blocks >= 16
            or (
                num_blocks >= MIN_BLOCKS_FOR_DYNAMIC_SCHED
                and (num_bh > num_sms or num_bh * 2 <= num_sms)
            )
        )

        if lpt_ok:
            sched_mode = 4
            lpt_max_bh = max(256, 1 << (num_bh - 1).bit_length())
            grid_ctas = num_sms
            blocks_per_cta = num_bh // grid_ctas
            num_long_ctas = num_bh % grid_ctas
            all_direct = True
            est_splits = 1
        elif whole_static_ok:
            sched_mode = 0
            grid_ctas = num_sms if num_sms < num_bh else num_bh
            blocks_per_cta = num_bh // grid_ctas
            num_long_ctas = num_bh % grid_ctas
            all_direct = True
            est_splits = 1
        elif uniform_ok:
            sched_mode = 1
            grid_ctas = num_bh * splits_per_bh
            blocks_per_cta = splits_per_bh
            num_long_ctas = 0
            all_direct = False
            est_splits = splits_per_bh
        elif dyn_split_ok:
            sched_mode = 3
            grid_ctas = num_sms if num_sms < total_blocks else total_blocks
            blocks_per_cta = total_blocks // grid_ctas
            num_long_ctas = total_blocks % grid_ctas
            all_direct = False
            est_splits = min(
                grid_ctas,
                num_blocks,
                (max(num_blocks - 2, 0) // max(blocks_per_cta, 1)) + 2,
            )
        else:
            sched_mode = 2
            grid_ctas = num_sms if num_sms < total_blocks else total_blocks
            blocks_per_cta = total_blocks // grid_ctas
            num_long_ctas = total_blocks % grid_ctas
            all_direct = num_blocks == 1 or (
                num_long_ctas == 0 and blocks_per_cta % num_blocks == 0
            )
            est_splits = min(
                grid_ctas,
                num_blocks,
                (max(num_blocks - 2, 0) // max(blocks_per_cta, 1)) + 2,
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
        elif sched_mode == 1:
            n_sp = splits_per_bh if splits_per_bh > 2 else 2
            block_splits = 1 << (n_sp - 1).bit_length()
        else:
            max_splits = grid_ctas if grid_ctas < num_blocks else num_blocks
            n_sp = max_splits if max_splits > 2 else 2
            block_splits = 1 << (n_sp - 1).bit_length()

        use_smem_ep = whole_bh and num_blocks <= 10
        use_4slot = True
        combine_grid = num_bh * (64 // heads_per_cta)
        use_pdl = (not all_direct) and (est_splits <= 10 or num_bh <= 2)
        plan_key = (
            dev_idx,
            num_q_heads,
            seq_q,
            has_sink,
            has_tlen,
            have_extra,
            has_etlen,
            sched_mode,
            is_pow2_page,
            use_smem_ep,
            use_4slot,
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
            num_main_blocks,
            num_extra_blocks,
            num_blocks,
            num_bh,
            sched_mode,
            grid_ctas,
            blocks_per_cta,
            num_long_ctas,
            all_direct,
            combine_grid,
            main_page_arg,
            extra_page_arg,
        )

    stream = plan.stream(dev_idx)
    direct_ok = _hooks_empty()

    sink_t = attn_sink if has_sink else lse
    tlen_t = topk_length if has_tlen else indices
    etlen_t = extra_topk_length if has_etlen else indices

    if all_direct:
        o_part, lse_part = lse, lse
    else:
        o_part, lse_part = _get_scratch(q.device, dev_idx, grid_ctas)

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
            tlen_p = tlen_t.data_ptr()
            etlen_p = etlen_t.data_ptr()
            sched_p = sched.data_ptr()
            bh_per_batch = seq_q * num_head_blocks
            if (
                direct_ok
                and plan.sched_launch_fn is not None
                and ((tlen_p | etlen_p | sched_p) & 15) == 0
            ):
                plan.sched_launch_fn(
                    1,
                    1,
                    1,
                    stream,
                    *plan.sched_prefix,
                    tlen_p,
                    etlen_p,
                    sched_p,
                    num_main_blocks,
                    num_extra_blocks,
                    num_bh,
                    grid_ctas,
                    bh_per_batch,
                    *plan.sched_constexpr_vals,
                )
            else:
                plan.sched_kernel[(1,)](
                    tlen_t,
                    etlen_t,
                    sched,
                    num_main_blocks,
                    num_extra_blocks,
                    num_bh,
                    grid_ctas,
                    bh_per_batch,
                    **plan.sched_constexprs,
                    num_warps=4,
                )
            if sched_meta is not None and not is_capturing:
                sched_meta.tile_scheduler_metadata = sched
    else:
        sched = indices

    q_ptr = q.data_ptr()
    o_ptr = out.data_ptr()
    mkv_ptr = kv_584.data_ptr()
    idx_ptr = indices.data_ptr()
    ekv_ptr = extra_kv_t.data_ptr()
    eidx_ptr = extra_idx_t.data_ptr()
    sink_ptr = sink_t.data_ptr()
    tlen_ptr = tlen_t.data_ptr()
    etlen_ptr = etlen_t.data_ptr()
    sched_ptr = sched.data_ptr()
    lse_ptr = lse.data_ptr()
    op_ptr = o_part.data_ptr()
    lp_ptr = lse_part.data_ptr()

    ptrs_aligned = (
        (
            q_ptr
            | o_ptr
            | mkv_ptr
            | idx_ptr
            | ekv_ptr
            | eidx_ptr
            | sink_ptr
            | tlen_ptr
            | etlen_ptr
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
        idx_s0,
        idx_s1,
        eidx_s0,
        eidx_s1,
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
            mkv_ptr,
            idx_ptr,
            ekv_ptr,
            eidx_ptr,
            sink_ptr,
            tlen_ptr,
            etlen_ptr,
            sched_ptr,
            lse_ptr,
            op_ptr,
            lp_ptr,
            *main_scalars,
            *plan.main_constexpr_vals,
        )
    else:
        _hopper_model1_tle_kernel[(grid_ctas,)](
            q,
            out,
            kv_584.view(torch.uint8),
            indices,
            extra_kv_t.view(torch.uint8),
            extra_idx_t,
            sink_t,
            tlen_t,
            etlen_t,
            sched,
            lse,
            o_part,
            lse_part,
            *main_scalars,
            **plan.main_constexprs,
            num_warps=8,
        )

    if not all_direct:
        combine_scalars = (
            num_q_heads,
            seq_q,
            num_head_blocks,
            num_main_blocks,
            num_blocks,
            blocks_per_cta,
            num_long_ctas,
            num_bh,
        )
        if direct_ok and ptrs_aligned and plan.combine_launch_fn is not None:
            plan.combine_launch_fn(
                combine_grid,
                1,
                1,
                stream,
                *plan.combine_prefix,
                op_ptr,
                lp_ptr,
                sink_ptr,
                o_ptr,
                lse_ptr,
                sched_ptr,
                tlen_ptr,
                etlen_ptr,
                *combine_scalars,
                *plan.combine_constexpr_vals,
            )
        else:
            _hopper_model1_combine_kernel[(combine_grid,)](
                o_part,
                lse_part,
                sink_t,
                out,
                lse,
                sched,
                tlen_t,
                etlen_t,
                *combine_scalars,
                **plan.combine_constexprs,
                num_warps=4,
                launch_pdl=plan.use_pdl,
            )

    return out, lse
