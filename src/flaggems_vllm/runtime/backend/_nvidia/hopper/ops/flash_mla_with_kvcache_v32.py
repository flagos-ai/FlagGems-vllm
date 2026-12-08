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

"""NVIDIA Hopper (SM90) TLE warp-specialized V32 sparse FP8 MLA decode.

Layout (656 bytes/token, d_qk == 576, d_v == 512):
  Per token in a page of `page_size` tokens:
    [0   : 512)  512 FP8 E4M3 NoPE bytes (4 groups of 128 dims)
    [512 : 528)  4 FP32 scales (1 per 128 dims)
    [528 : 656)  64 BF16 RoPE elements (128 bytes)

Architecture (16 warps/CTA = 512 threads, 0 spills, ~231 KB smem):
  - Producer (8 warps = 256 threads, 56 regs/thread, 2 warps/SMSP):
      * Loads Q[64, 576] directly into 128B-swizzled q_nope (64 KB) + q_rope (8 KB)
        via `cp.async.cg.shared.global.L2::128B`.
      * Gathers each 64-token KV block with 8 coalesced lanes per token
        (4 full 128B cache-line reads via `ld.global.nc.L1::evict_first.L2::128B.v4`,
        zero half-warp tail) while RoPE streams via `cp.async.cg` directly into
        swizzled kv_rope (16 KB double-buffered).
      * Loads all 4 FP32 scales in one `ld.global.nc.v4.b32`, folds 2^120 into
        packed BF16x2 scales (with exact >128 overflow guard), dequantizes
        E4M3 -> BF16 with pure bitwise `prmt + shr + and + lop3 + mul.rn.bf16x2`,
        and writes 128B-swizzled `st.shared.v4.b32` directly into kv_nope.
  - Consumer 0 (4 warps, 240 regs/thread):
      Chained `wgmma(q_nope, kv_nope) + wgmma(q_rope, kv_rope)` QK, online softmax,
      publishes P/alpha (single-buffered to keep smem under 232 KB), and computes
      PV[0:256) with two `wgmma.m64n128k16`.
  - Consumer 1 (4 warps, 160 regs/thread):
      Computes PV[256:512) with two `wgmma.m64n128k16` in parallel.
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
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops._flash_mla_hopper_common import (
    LOAD_Q_576_ASM_8W as LOAD_Q_V32_ASM_8W,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops._flash_mla_hopper_common import (
    STORE_O_C0_ASM_4W,
    STORE_O_C1_ASM_4W,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops._flash_mla_hopper_common import (
    build_cvt4_prmt_store as _cvt4_v32_store,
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

QUARTER_HEAD_DIM = tl.constexpr(128)
ROPE_DIM = tl.constexpr(64)
V32_Q_DIM = tl.constexpr(576)
V32_TOKEN_BYTES = 656

# Register budgets (total = 2048 warp-regs = 65536 regs/SM):
#   - P=56, C0=240, C1=160 across both direct/split and stmatrix->Q epilogue
#     so the 4-slot load ring runs with 0 producer spills everywhere.
HOPPER_V32_C0_REGS = 240
HOPPER_V32_C0_EP_REGS = 256
HOPPER_V32_C1_REGS = 160

_PLAN_CACHE_LIMIT = 256
_plan_lock = threading.Lock()
_plans: OrderedDict = OrderedDict()
_last_plan = None
_last_dispatch_key = None
_last_dispatch_val = None


def _prep_f32_scale(freg: str, bit_pos: int) -> str:
    # Fold 2^120 into normal scales (|s| <= 128) so dequant needs only 1 mul.
    # For |s| > 128, leave s unscaled and record bit bit_pos in big_mask for
    # the cold post-pass after the hot loop.
    return (
        f"    abs.f32 sf_abs, {freg};\n"
        "    setp.gt.f32 p_big, sf_abs, 0f43000000;\n"
        f"    mul.rn.f32 sf_sc, {freg}, 0f7B800000;\n"
        f"    selp.f32 {freg}, {freg}, sf_sc, p_big;\n"
        f"    selp.u32 utmp, {1 << bit_pos}, 0, p_big;\n"
        "    or.b32 big_mask, big_mask, utmp;"
    )


def _v32_cold_big_fix() -> str:
    # Cold post-pass entered only when big_mask != 0 (|scale| > 128).
    # Multiplies affected 16B pairs in SMEM by 2^120 (0x7B807B80).
    parts = ["    mov.b32 t1, 0x7B807B80;"]
    for k in range(2):
        for p in range(4):
            bit_pos = k * 4 + p
            dst_off = p * 16384 + k * 4096
            lbl = f"L_VBF_{k}_{p}"
            parts.append(
                f"""    and.b32 t0, big_mask, {1 << bit_pos};
    setp.eq.u32 p_big, t0, 0;
    @p_big bra {lbl};
    ld.shared.v4.b32 {{f0, f1, f2, f3}}, [s1 + {dst_off}];
    mul.rn.bf16x2 f0, f0, t1; mul.rn.bf16x2 f1, f1, t1;
    mul.rn.bf16x2 f2, f2, t1; mul.rn.bf16x2 f3, f3, t1;
    st.shared.v4.b32 [s1 + {dst_off}], {{f0, f1, f2, f3}};
    xor.b32 t0, s1, 16;
    ld.shared.v4.b32 {{f0, f1, f2, f3}}, [t0 + {dst_off}];
    mul.rn.bf16x2 f0, f0, t1; mul.rn.bf16x2 f1, f1, t1;
    mul.rn.bf16x2 f2, f2, t1; mul.rn.bf16x2 f3, f3, t1;
    st.shared.v4.b32 [t0 + {dst_off}], {{f0, f1, f2, f3}};
{lbl}:"""
            )
    return "\n".join(parts)


def _build_v32_dequant_asm_8w(is_pow2: bool, four_slot: bool = True) -> str:
    ld_qual = "ld.global.nc.L1::evict_first.L2::128B.v4.b32"
    if is_pow2:
        page_init = (
            "    mov.u32 utmp, 1;\n"
            "    shl.b32 utmp, utmp, $7;\n"
            "    sub.u32 pmask, utmp, 1;"
        )
        div_ptx = "    shr.u32 page, tid, $7;\n    and.b32 tip, tid, pmask;"
    else:
        page_init = ""
        div_ptx = (
            "    div.u32 page, tid, $7;\n"
            "    mul.lo.u32 utmp, page, $7;\n"
            "    sub.u32 tip, tid, utmp;"
        )

    setup = []
    for k in range(2):
        b0 = k * 4
        setup.append(
            f"""    add.u32 po, pool_base, {k * 32};
    mul.wide.u32 tb, po, 4;
    add.u64 tb, tb, $3;
    ld.global.nc.s32 tid, [tb];
    {{
        .reg .pred p1, p2, p3;
        setp.lt.s32 p1, po, $5;
        setp.ge.s32 p2, tid, 0;
        setp.lt.s32 p3, tid, $8;
        and.pred pv{k}, p1, p2;
        and.pred pv{k}, pv{k}, p3;
    }}
    selp.u32 mval, 0, 0xFF800000, pv{k};
    @pc0 st.shared.u32 [maddr + {k * 128}], mval;
    selp.u32 tid, tid, 0, pv{k};
    selp.u32 cpy, 16, 0, pv{k};
"""
            + div_ptx
            + f"""
    mul.wide.u32 tb, page, $6;
    mul.wide.u32 tmp64, tip, 656;
    add.u64 tb, tb, tmp64;
    add.u64 tb, tb, $1;
    add.u64 gsrc{k}, tb, lane_off64;
    cp.async.cg.shared.global.L2::128B [sRope + {k * 4096}], [gsrc{k} + 528], 16, cpy;
    mov.f32 sf0, 0f00000000; mov.f32 sf1, 0f00000000;
    mov.f32 sf2, 0f00000000; mov.f32 sf3, 0f00000000;
    @pv{k} ld.global.nc.v4.f32 {{sf0, sf1, sf2, sf3}}, [tb + 512];
"""
            + _prep_f32_scale("sf0", b0 + 0)
            + "\n"
            + _prep_f32_scale("sf1", b0 + 1)
            + "\n"
            + _prep_f32_scale("sf2", b0 + 2)
            + "\n"
            + _prep_f32_scale("sf3", b0 + 3)
            + f"""
    cvt.rn.bf16x2.f32 sc01_{k}, sf1, sf0;
    cvt.rn.bf16x2.f32 sc23_{k}, sf3, sf2;"""
        )

    if four_slot:
        # 4-slot v4 load ring (a, b, c, d) fits in P=56 regs with 0 spills and
        # hides 4x L2/DRAM gather latency in steady state.
        ring_decl = "    .reg .b32 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;"
        body = "\n".join(
            [
                f"    @pv0 {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 0];",
                f"    @pv1 {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 0];",
                f"    @pv0 {ld_qual} {{c0, c1, c2, c3}}, [gsrc0 + 128];",
                f"    @pv1 {ld_qual} {{d0, d1, d2, d3}}, [gsrc1 + 128];",
                "    prmt.b32 sc_bf16, sc01_0, 0, 0x1010;",
                _cvt4_v32_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 0),
                f"    @pv0 {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 256];",
                "    prmt.b32 sc_bf16, sc01_1, 0, 0x1010;",
                _cvt4_v32_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 4096),
                f"    @pv1 {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 256];",
                "    prmt.b32 sc_bf16, sc01_0, 0, 0x3232;",
                _cvt4_v32_store("c0", "c1", "c2", "c3", "sc_bf16", "s1", 16384),
                f"    @pv0 {ld_qual} {{c0, c1, c2, c3}}, [gsrc0 + 384];",
                "    prmt.b32 sc_bf16, sc01_1, 0, 0x3232;",
                _cvt4_v32_store("d0", "d1", "d2", "d3", "sc_bf16", "s1", 20480),
                f"    @pv1 {ld_qual} {{d0, d1, d2, d3}}, [gsrc1 + 384];",
                "    prmt.b32 sc_bf16, sc23_0, 0, 0x1010;",
                _cvt4_v32_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 32768),
                "    prmt.b32 sc_bf16, sc23_1, 0, 0x1010;",
                _cvt4_v32_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 36864),
                "    prmt.b32 sc_bf16, sc23_0, 0, 0x3232;",
                _cvt4_v32_store("c0", "c1", "c2", "c3", "sc_bf16", "s1", 49152),
                "    prmt.b32 sc_bf16, sc23_1, 0, 0x3232;",
                _cvt4_v32_store("d0", "d1", "d2", "d3", "sc_bf16", "s1", 53248),
            ]
        )
    else:
        ring_decl = "    .reg .b32 a0, a1, a2, a3, b0, b1, b2, b3;"
        body = "\n".join(
            [
                f"    @pv0 {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 0];",
                f"    @pv1 {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 0];",
                "    prmt.b32 sc_bf16, sc01_0, 0, 0x1010;",
                _cvt4_v32_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 0),
                f"    @pv0 {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 128];",
                "    prmt.b32 sc_bf16, sc01_1, 0, 0x1010;",
                _cvt4_v32_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 4096),
                f"    @pv1 {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 128];",
                "    prmt.b32 sc_bf16, sc01_0, 0, 0x3232;",
                _cvt4_v32_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 16384),
                f"    @pv0 {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 256];",
                "    prmt.b32 sc_bf16, sc01_1, 0, 0x3232;",
                _cvt4_v32_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 20480),
                f"    @pv1 {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 256];",
                "    prmt.b32 sc_bf16, sc23_0, 0, 0x1010;",
                _cvt4_v32_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 32768),
                f"    @pv0 {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 384];",
                "    prmt.b32 sc_bf16, sc23_1, 0, 0x1010;",
                _cvt4_v32_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 36864),
                f"    @pv1 {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 384];",
                "    prmt.b32 sc_bf16, sc23_0, 0, 0x3232;",
                _cvt4_v32_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 49152),
                "    prmt.b32 sc_bf16, sc23_1, 0, 0x3232;",
                _cvt4_v32_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 53248),
            ]
        )

    return (
        """{
    .reg .pred pv0, pv1, pc0, p_hi4, p_big;
    .reg .u32 t, tok_grp, lane8, c4, rc0, r7, s1, sRope, row_off, strip_hi;
    .reg .u32 pool_base, po, tid, page, tip, pmask, utmp, mval, maddr, cpy, big_mask;
    .reg .f32 sf0, sf1, sf2, sf3, sf_abs, sf_sc;
    .reg .b32 sc01_0, sc23_0, sc01_1, sc23_1, sc_bf16, f0, f1, f2, f3, t0, t1;
"""
        + ring_decl
        + """
    .reg .u64 tb, gsrc0, gsrc1, tmp64, lane_off64;
    mov.u32 t, %tid.x;
    shr.u32 tok_grp, t, 3;
    and.b32 lane8, t, 7;
    setp.eq.u32 pc0, lane8, 0;
    setp.ge.u32 p_hi4, lane8, 4;
    selp.u32 strip_hi, 8192, 0, p_hi4;
    shl.b32 utmp, lane8, 4;
    cvt.u64.u32 lane_off64, utmp;
    mov.u32 big_mask, 0;
"""
        + page_init
        + """

    and.b32 r7, tok_grp, 7;
    and.b32 c4, lane8, 3;
    shl.b32 rc0, c4, 1;
    xor.b32 s1, rc0, r7;
    shl.b32 s1, s1, 4;
    shl.b32 row_off, tok_grp, 7;
    add.u32 s1, s1, row_off;
    add.u32 s1, s1, $2;
    add.u32 s1, s1, strip_hi;
    selp.u32 utmp, 16, 0, p_hi4;
    xor.b32 s1, s1, utmp;
    xor.b32 sRope, lane8, r7;
    shl.b32 sRope, sRope, 4;
    add.u32 sRope, sRope, row_off;
    add.u32 sRope, sRope, $11;

    shl.b32 pool_base, $4, 6;
    add.u32 pool_base, pool_base, tok_grp;
    shl.b32 maddr, tok_grp, 2;
    add.u32 maddr, maddr, $10;
"""
        + "\n".join(setup)
        + "\n    cp.async.commit_group;\n"
        + body
        + """
    setp.eq.u32 p_big, big_mask, 0;
    @p_big bra L_V32_DONE;
"""
        + _v32_cold_big_fix()
        + """
L_V32_DONE:
    cp.async.wait_group 0;
    fence.proxy.async.shared::cta;
    bar.sync 15, 256;
    mov.u32 $0, 0;
}"""
    )


DEQUANT_V32_ASM_POW2 = tl.constexpr(_build_v32_dequant_asm_8w(True, True))
DEQUANT_V32_ASM_GEN = tl.constexpr(_build_v32_dequant_asm_8w(False, True))
DEQUANT_V32_ASM_POW2_2S = tl.constexpr(_build_v32_dequant_asm_8w(True, False))
DEQUANT_V32_ASM_GEN_2S = tl.constexpr(_build_v32_dequant_asm_8w(False, False))


# ============================================================================
# Static persistent schedule helpers (V32 has fixed topk per call)
# ============================================================================


@triton.jit
def _v32_cta_of_block(block_idx, blocks_per_cta, num_long_ctas):
    threshold = num_long_ctas * (blocks_per_cta + 1)
    return tl.where(
        block_idx < threshold,
        block_idx // (blocks_per_cta + 1),
        num_long_ctas + (block_idx - threshold) // blocks_per_cta,
    )


@triton.jit
def _v32_walk_init(
    NUM_BLOCKS,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    SCHED_MODE: tl.constexpr,
):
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
        rem = NUM_BLOCKS % splits
        blk_in_bh = sp * b_per_sp + min(sp, rem)
        seg_len = b_per_sp + tl.where(sp < rem, 1, 0)
        return blk_in_bh, blk_in_bh + seg_len, bh_idx, blk_in_bh
    blk = pid * BLOCKS_PER_CTA + min(pid, NUM_LONG_CTAS)
    blk_end = blk + BLOCKS_PER_CTA + tl.where(pid < NUM_LONG_CTAS, 1, 0)
    bh_idx = blk // NUM_BLOCKS
    blk_in_bh = blk - bh_idx * NUM_BLOCKS
    return blk, blk_end, bh_idx, blk_in_bh


# ============================================================================
# Producer & Consumer partitions
# ============================================================================


@triton.jit
def _hopper_v32_producer(
    q_ptr,
    kv_ptr,
    indices_ptr,
    TOPK,
    NUM_BLOCKS,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    stride_page,
    page_arg,
    num_tokens,
    stride_indices_batch,
    stride_indices_seq,
    q_nope_smem,
    q_rope_smem,
    kv_nope_smem,
    kv_rope_smem,
    mask_smem,
    q_empty,
    kv_full,
    kv_empty,
    NUM_Q_HEADS: tl.constexpr,
    SEQ_Q: tl.constexpr,
    NUM_KV_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    IS_POW2_PAGE: tl.constexpr,
    USE_SMEM_EP: tl.constexpr,
):
    NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
    blk, blk_end, bh_idx, blk_in_bh = _v32_walk_init(
        NUM_BLOCKS, BLOCKS_PER_CTA, NUM_LONG_CTAS, SCHED_MODE
    )
    seg_idx = 0
    kv_cnt = 0
    dummy = tl.arange(0, 256)
    qn_base = tle.gpu.local_ptr(q_nope_smem.slot(0), (0, 0)).to(tl.uint64).to(tl.uint32)
    qr_base = tle.gpu.local_ptr(q_rope_smem.slot(0), (0, 0)).to(tl.uint64).to(tl.uint32)
    kv_u64 = kv_ptr.to(tl.uint64)

    while blk < blk_end:
        batch_idx = bh_idx // (SEQ_Q * NUM_HEAD_BLOCKS)
        rest = bh_idx % (SEQ_Q * NUM_HEAD_BLOCKS)
        seq_q_idx = rest // NUM_HEAD_BLOCKS
        head_block_idx = rest % NUM_HEAD_BLOCKS
        seg_len = (
            NUM_BLOCKS
            if SCHED_MODE == 0
            else min(NUM_BLOCKS - blk_in_bh, blk_end - blk)
        )

        q_row0 = (batch_idx * SEQ_Q + seq_q_idx) * NUM_Q_HEADS + (
            head_block_idx * BLOCK_HEADS
        )
        q_src = q_ptr + q_row0.to(tl.int64) * V32_Q_DIM
        tle.gpu.barrier_wait(q_empty[0], phaseIdx=seg_idx)
        tl.inline_asm_elementwise(
            LOAD_Q_V32_ASM_8W,
            "=r,l,r,r,r",
            [q_src.to(tl.uint64), qn_base, qr_base, dummy],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )

        tok_base = (
            indices_ptr
            + batch_idx.to(tl.int64) * stride_indices_batch
            + (0 if SEQ_Q == 1 else seq_q_idx.to(tl.int64) * stride_indices_seq)
        ).to(tl.uint64)

        for i in range(seg_len):
            cur = blk_in_bh + i
            buf = kv_cnt % NUM_KV_BUFS
            cycle = kv_cnt // NUM_KV_BUFS
            tle.gpu.barrier_wait(kv_empty[buf], phaseIdx=cycle)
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
            args = [
                kv_u64,
                kvn_base,
                tok_base,
                cur,
                TOPK,
                stride_page,
                page_arg,
                num_tokens,
                dummy,
                mask_base,
                kvr_base,
            ]
            if IS_POW2_PAGE:
                tl.inline_asm_elementwise(
                    DEQUANT_V32_ASM_POW2,
                    "=r,l,r,l,r,r,r,r,r,r,r,r",
                    args,
                    dtype=tl.uint32,
                    is_pure=False,
                    pack=1,
                )
            else:
                tl.inline_asm_elementwise(
                    DEQUANT_V32_ASM_GEN,
                    "=r,l,r,l,r,r,r,r,r,r,r,r",
                    args,
                    dtype=tl.uint32,
                    is_pure=False,
                    pack=1,
                )
            tle.gpu.barrier_arrive(kv_full[buf], phaseIdx=cycle)
            kv_cnt += 1

        blk += 1 if SCHED_MODE == 0 else seg_len
        bh_idx += 1
        blk_in_bh = 0
        seg_idx += 1


@triton.jit
def _hopper_v32_consumer0(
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
    SEQ_Q: tl.constexpr,
    HAVE_SINK: tl.constexpr,
    NUM_KV_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    USE_SMEM_EP: tl.constexpr,
    PARTITION_ID: tl.constexpr,
):
    NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
    pid = tl.program_id(0)
    head_offs = tl.arange(0, BLOCK_HEADS)
    dim_offs = tl.arange(0, QUARTER_HEAD_DIM)
    sm_scale_log2 = sm_scale * LOG2E

    blk, blk_end, bh_idx, blk_in_bh = _v32_walk_init(
        NUM_BLOCKS, BLOCKS_PER_CTA, NUM_LONG_CTAS, SCHED_MODE
    )
    if SCHED_MODE != 0:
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
        batch_idx = bh_idx // (SEQ_Q * NUM_HEAD_BLOCKS)
        rest = bh_idx % (SEQ_Q * NUM_HEAD_BLOCKS)
        seq_q_idx = rest // NUM_HEAD_BLOCKS
        head_block_idx = rest % NUM_HEAD_BLOCKS
        seg_len = (
            NUM_BLOCKS
            if SCHED_MODE == 0
            else min(NUM_BLOCKS - blk_in_bh, blk_end - blk)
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
                tle.gpu.barrier_arrive(q_empty[0], phaseIdx=seg_idx)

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

        empty = l_i == 0.0
        l_safe = tl.where(empty, 1.0, l_i)
        full_bh = (
            True
            if SCHED_MODE == 0
            else (False if SCHED_MODE == 1 else (seg_len == NUM_BLOCKS))
        )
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

        blk += 1 if SCHED_MODE == 0 else seg_len
        bh_idx += 1
        blk_in_bh = 0
        seg_idx += 1


@triton.jit
def _hopper_v32_consumer1(
    o_ptr,
    o_part_ptr,
    NUM_BLOCKS,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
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
    SEQ_Q: tl.constexpr,
    NUM_KV_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    USE_SMEM_EP: tl.constexpr,
    PARTITION_ID: tl.constexpr,
):
    NUM_HEAD_BLOCKS: tl.constexpr = NUM_Q_HEADS // BLOCK_HEADS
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
            NUM_BLOCKS
            if SCHED_MODE == 0
            else min(NUM_BLOCKS - blk_in_bh, blk_end - blk)
        )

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

        full_bh = (
            True
            if SCHED_MODE == 0
            else (False if SCHED_MODE == 1 else (seg_len == NUM_BLOCKS))
        )
        if full_bh:
            q_row0 = (batch_idx * SEQ_Q + seq_q_idx) * NUM_Q_HEADS + (
                head_block_idx * BLOCK_HEADS
            )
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

        blk += 1 if SCHED_MODE == 0 else seg_len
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
        "NUM_BLOCKS",
        "BLOCKS_PER_CTA",
        "NUM_LONG_CTAS",
        "stride_page",
        "page_arg",
        "num_tokens",
        "stride_indices_batch",
        "stride_indices_seq",
        "stride_lse_batch",
        "stride_lse_head",
    ]
)
def _hopper_v32_tle_kernel(
    q_ptr,
    o_ptr,
    kv_ptr,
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
    stride_indices_batch,
    stride_indices_seq,
    stride_lse_batch,
    stride_lse_head,
    NUM_Q_HEADS: tl.constexpr,
    SEQ_Q: tl.constexpr,
    HAVE_SINK: tl.constexpr,
    NUM_KV_BUFS: tl.constexpr,
    SCHED_MODE: tl.constexpr,
    IS_POW2_PAGE: tl.constexpr,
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
        [1, BLOCK_HEADS, ROPE_DIM],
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
                _hopper_v32_producer,
                (
                    q_ptr,
                    kv_ptr,
                    indices_ptr,
                    TOPK,
                    NUM_BLOCKS,
                    BLOCKS_PER_CTA,
                    NUM_LONG_CTAS,
                    stride_page,
                    page_arg,
                    num_tokens,
                    stride_indices_batch,
                    stride_indices_seq,
                    q_nope,
                    q_rope,
                    kv_nope,
                    kv_rope,
                    mask_smem,
                    q_empty,
                    kv_full,
                    kv_empty,
                    NUM_Q_HEADS,
                    SEQ_Q,
                    NUM_KV_BUFS,
                    SCHED_MODE,
                    IS_POW2_PAGE,
                    USE_SMEM_EP,
                ),
            ),
            (
                _hopper_v32_consumer0,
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
                    SEQ_Q,
                    HAVE_SINK,
                    NUM_KV_BUFS,
                    SCHED_MODE,
                    USE_SMEM_EP,
                    1,
                ),
            ),
            (
                _hopper_v32_consumer1,
                (
                    o_ptr,
                    o_part_ptr,
                    NUM_BLOCKS,
                    BLOCKS_PER_CTA,
                    NUM_LONG_CTAS,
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
                    SEQ_Q,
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


@triton.jit(
    do_not_specialize=[
        "NUM_Q_HEADS",
        "SEQ_Q",
        "NUM_HEAD_BLOCKS",
        "NUM_BLOCKS",
        "BLOCKS_PER_CTA",
        "NUM_LONG_CTAS",
    ]
)
def _hopper_v32_combine_kernel(
    o_part_ptr,
    lse_part_ptr,
    attn_sink_ptr,
    o_ptr,
    lse_ptr,
    NUM_Q_HEADS,
    SEQ_Q,
    NUM_HEAD_BLOCKS,
    NUM_BLOCKS,
    BLOCKS_PER_CTA,
    NUM_LONG_CTAS,
    HEADS_PER_CTA: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    HAVE_SINK: tl.constexpr,
    UNIFORM_SPLIT: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Merge split-KV partial outputs for HEADS_PER_CTA contiguous heads per CTA."""
    GROUPS_PER_BH: tl.constexpr = BLOCK_HEADS // HEADS_PER_CTA
    pid = tl.program_id(0)
    bh_idx = pid // GROUPS_PER_BH
    grp_in_bh = pid % GROUPS_PER_BH

    if UNIFORM_SPLIT:
        cta_first = bh_idx * BLOCKS_PER_CTA
        num_splits = BLOCKS_PER_CTA
        prefix0 = 0
    else:
        prefix0 = bh_idx * NUM_BLOCKS
        prefix1 = prefix0 + NUM_BLOCKS
        cta_first = _v32_cta_of_block(prefix0, BLOCKS_PER_CTA, NUM_LONG_CTAS)
        cta_last = _v32_cta_of_block(prefix1 - 1, BLOCKS_PER_CTA, NUM_LONG_CTAS)
        num_splits = cta_last - cta_first + 1
        if num_splits <= 1:
            return

    batch_idx = bh_idx // (SEQ_Q * NUM_HEAD_BLOCKS)
    rest = bh_idx % (SEQ_Q * NUM_HEAD_BLOCKS)
    seq_q_idx = rest // NUM_HEAD_BLOCKS
    head_block_idx = rest % NUM_HEAD_BLOCKS

    h_offs = grp_in_bh * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)
    head_ids = head_block_idx * BLOCK_HEADS + h_offs
    dim_offs = tl.arange(0, FULL_HEAD_DIM)
    if HAVE_SINK:
        sink = tl.load(attn_sink_ptr + head_ids)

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
        if UNIFORM_SPLIT:
            row0 = (cta0 * 2) * BLOCK_HEADS + h_offs
            row1 = (cta1 * 2) * BLOCK_HEADS + h_offs
        else:
            s0 = cta0 * BLOCKS_PER_CTA + min(cta0, NUM_LONG_CTAS)
            s1 = cta1 * BLOCKS_PER_CTA + min(cta1, NUM_LONG_CTAS)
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
        lse_safe = tl.where(empty, 0.0, lse_global)
        inv_w = tl.where(empty, 0.0, 1.0 / tl.where(empty, 1.0, sum_w))
        o0 = tl.load(
            o_part_ptr + row0[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :],
        )
        o1 = tl.load(
            o_part_ptr + row1[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :],
        )
        acc = (e0 * inv_w)[:, None] * o0 + (e1 * inv_w)[:, None] * o1
    elif num_splits == 3:
        cta0 = cta_first
        cta1 = cta_first + 1
        cta2 = cta_first + 2
        if UNIFORM_SPLIT:
            row0 = (cta0 * 2) * BLOCK_HEADS + h_offs
            row1 = (cta1 * 2) * BLOCK_HEADS + h_offs
            row2 = (cta2 * 2) * BLOCK_HEADS + h_offs
        else:
            s0 = cta0 * BLOCKS_PER_CTA + min(cta0, NUM_LONG_CTAS)
            s1 = cta1 * BLOCKS_PER_CTA + min(cta1, NUM_LONG_CTAS)
            s2 = cta2 * BLOCKS_PER_CTA + min(cta2, NUM_LONG_CTAS)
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
        lse_safe = tl.where(empty, 0.0, lse_global)
        inv_w = tl.where(empty, 0.0, 1.0 / tl.where(empty, 1.0, sum_w))
        o0 = tl.load(
            o_part_ptr + row0[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :],
        )
        acc = (e0 * inv_w)[:, None] * o0
        o1 = tl.load(
            o_part_ptr + row1[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :],
        )
        acc += (e1 * inv_w)[:, None] * o1
        o2 = tl.load(
            o_part_ptr + row2[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :],
        )
        acc += (e2 * inv_w)[:, None] * o2
    elif num_splits == 4:
        cta0 = cta_first
        cta1 = cta_first + 1
        cta2 = cta_first + 2
        cta3 = cta_first + 3
        if UNIFORM_SPLIT:
            row0 = (cta0 * 2) * BLOCK_HEADS + h_offs
            row1 = (cta1 * 2) * BLOCK_HEADS + h_offs
            row2 = (cta2 * 2) * BLOCK_HEADS + h_offs
            row3 = (cta3 * 2) * BLOCK_HEADS + h_offs
        else:
            s0 = cta0 * BLOCKS_PER_CTA + min(cta0, NUM_LONG_CTAS)
            s1 = cta1 * BLOCKS_PER_CTA + min(cta1, NUM_LONG_CTAS)
            s2 = cta2 * BLOCKS_PER_CTA + min(cta2, NUM_LONG_CTAS)
            s3 = cta3 * BLOCKS_PER_CTA + min(cta3, NUM_LONG_CTAS)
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
        lse_safe = tl.where(empty, 0.0, lse_global)
        inv_w = tl.where(empty, 0.0, 1.0 / tl.where(empty, 1.0, sum_w))
        o0 = tl.load(
            o_part_ptr + row0[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :],
        )
        acc = (e0 * inv_w)[:, None] * o0
        o1 = tl.load(
            o_part_ptr + row1[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :],
        )
        acc += (e1 * inv_w)[:, None] * o1
        o2 = tl.load(
            o_part_ptr + row2[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :],
        )
        acc += (e2 * inv_w)[:, None] * o2
        o3 = tl.load(
            o_part_ptr + row3[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :],
        )
        acc += (e3 * inv_w)[:, None] * o3
    else:
        split_offs = tl.arange(0, BLOCK_SPLITS)
        cta_ids = cta_first + split_offs
        split_mask = split_offs < num_splits
        if UNIFORM_SPLIT:
            part_rows = (cta_ids * 2) * BLOCK_HEADS
        else:
            cta_start = cta_ids * BLOCKS_PER_CTA + tl.minimum(cta_ids, NUM_LONG_CTAS)
            part_rows = (
                cta_ids * 2 + tl.where(cta_start >= prefix0, 0, 1)
            ) * BLOCK_HEADS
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
            if UNIFORM_SPLIT:
                row_base = (cta * 2) * BLOCK_HEADS + h_offs
            else:
                cta_s = cta * BLOCKS_PER_CTA + tl.minimum(cta, NUM_LONG_CTAS)
                row_base = (
                    cta * 2 + tl.where(cta_s >= prefix0, 0, 1)
                ) * BLOCK_HEADS + h_offs
            weight = tl.exp(tl.load(lse_part_ptr + row_base) - lse_safe)
            o_partial = tl.load(
                o_part_ptr
                + row_base[:, None].to(tl.int64) * FULL_HEAD_DIM
                + dim_offs[None, :],
            )
            acc += weight[:, None] * o_partial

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
# Host launch planning & direct Triton 3.6 C launcher
# ============================================================================


def can_use_v32_hopper(
    q: torch.Tensor,
    kv_656: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    attn_sink: torch.Tensor | None = None,
) -> bool:
    if not _is_hopper():
        return False
    if q.dtype != torch.bfloat16 or q.shape[-1] != V32_Q_DIM.value:
        return False
    if q.shape[0] <= 0 or q.shape[2] % BLOCK_HEADS.value != 0:
        return False
    if indices.shape[-1] <= 0:
        return False
    if not (out.is_contiguous() and lse.is_contiguous()):
        return False
    if attn_sink is not None and not attn_sink.is_contiguous():
        return False
    if kv_656.dtype not in (torch.uint8, torch.float8_e4m3fn, torch.int8):
        return False
    if kv_656.shape[-1] != V32_TOKEN_BYTES or kv_656.shape[2] != 1:
        return False
    stride_page = kv_656.stride(0)
    return (
        kv_656.stride(-1) == 1
        and kv_656.stride(1) == V32_TOKEN_BYTES
        and stride_page % 16 == 0
        and stride_page < (1 << 31)
        and kv_656.data_ptr() % 16 == 0
    )


class _V32Plan:
    def __init__(self, key):
        (
            device_idx,
            num_q_heads,
            seq_q,
            have_sink,
            sched_mode,
            is_pow2_page,
            use_smem_ep,
            use_pdl,
            heads_per_cta,
            block_splits,
            num_bufs,
        ) = key
        self.key = key
        self.device_idx = device_idx
        self.stream = driver.active.get_current_stream
        c0_regs = HOPPER_V32_C0_EP_REGS if use_smem_ep else HOPPER_V32_C0_REGS
        self.main_constexprs = {
            "NUM_Q_HEADS": num_q_heads,
            "SEQ_Q": seq_q,
            "HAVE_SINK": have_sink,
            "NUM_KV_BUFS": num_bufs,
            "SCHED_MODE": sched_mode,
            "IS_POW2_PAGE": is_pow2_page,
            "USE_SMEM_EP": use_smem_ep,
            "C0_REGS": c0_regs,
            "C1_REGS": HOPPER_V32_C1_REGS,
        }
        self.combine_constexprs = {
            "HEADS_PER_CTA": heads_per_cta,
            "BLOCK_SPLITS": block_splits,
            "HAVE_SINK": have_sink,
            "UNIFORM_SPLIT": sched_mode == 1,
            "USE_PDL": use_pdl,
        }
        self.main_constexpr_vals = tuple(self.main_constexprs.values())
        self.combine_constexpr_vals = tuple(self.combine_constexprs.values())

        with torch.cuda.device(device_idx):
            main_compiled = _hopper_v32_tle_kernel.warmup(
                torch.bfloat16,
                torch.bfloat16,
                torch.uint8,
                torch.int32,
                torch.float32,
                torch.float32,
                torch.float32,
                torch.float32,
                0.05,
                2048,
                32,
                32,
                0,
                41984,
                6,
                2048,
                2048,
                2048,
                64,
                1,
                **self.main_constexprs,
                grid=(1,),
                num_warps=8,
            )
            self.main_compiled = main_compiled
            self.main_launch_fn, self.main_prefix = _make_direct_prefix(main_compiled)

            if sched_mode != 0:
                combine_compiled = _hopper_v32_combine_kernel.warmup(
                    torch.float32,
                    torch.float32,
                    torch.float32,
                    torch.bfloat16,
                    torch.float32,
                    num_q_heads,
                    seq_q,
                    num_q_heads // BLOCK_HEADS.value,
                    32,
                    16,
                    0,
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


def _get_plan(key) -> _V32Plan:
    global _last_plan
    p = _last_plan
    if p is not None and p.key == key:
        return p
    with _plan_lock:
        p = _plans.get(key)
        if p is None:
            p = _V32Plan(key)
            _plans[key] = p
            if len(_plans) > _PLAN_CACHE_LIMIT:
                _plans.popitem(last=False)
        else:
            _plans.move_to_end(key)
        _last_plan = p
        return p


def sparse_decode_v32_hopper(
    q: torch.Tensor,
    kv_656: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    attn_sink: torch.Tensor | None = None,
    sm_scale: float | None = None,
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
    kv_pages, page_size, _, _ = kv_656.shape
    stride_page = kv_656.stride(0)
    num_tokens = kv_pages * page_size
    if sm_scale is None:
        sm_scale = d_qk**-0.5

    dev_idx = q.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    has_sink = attn_sink is not None
    dkey = (dev_idx, batch, seq_q, num_q_heads, topk, page_size, has_sink, num_bufs)
    if _last_dispatch_key == dkey:
        (
            plan,
            num_blocks,
            grid_ctas,
            blocks_per_cta,
            num_long_ctas,
            all_direct,
            combine_grid,
            page_arg,
            num_head_blocks,
        ) = _last_dispatch_val
    else:
        is_pow2_page = _is_pow2(page_size)
        page_arg = (page_size.bit_length() - 1) if is_pow2_page else page_size
        num_head_blocks = num_q_heads >> 6
        num_blocks = (topk + 63) >> 6
        num_bh = batch * seq_q * num_head_blocks
        total_blocks = num_bh * num_blocks
        num_sms = _get_num_sms(dev_idx)

        # Three-regime static persistent schedule:
        #   0 (whole_bh):      each CTA owns whole bh(s); zero combine kernel.
        #   1 (uniform_split): each bh split evenly across splits_per_bh CTAs
        #                      so no CTA crosses a bh boundary.
        #   2 (general_split): arbitrary split across num_sms CTAs (e.g. b=80).
        cdiv_bh_sms = (num_bh + num_sms - 1) // num_sms
        cdiv_tot_sms = (total_blocks + num_sms - 1) // num_sms
        whole_bh = num_blocks <= 2 or (cdiv_bh_sms * num_blocks <= cdiv_tot_sms + 4)

        if whole_bh:
            sched_mode = 0
            grid_ctas = num_sms if num_sms < num_bh else num_bh
            blocks_per_cta = num_bh // grid_ctas
            num_long_ctas = num_bh % grid_ctas
            all_direct = True
            max_splits = 1
        else:
            splits_per_bh = (
                min(num_blocks, num_sms // num_bh) if num_bh * 2 <= num_sms else 1
            )
            if splits_per_bh >= 2 and (
                (num_blocks + splits_per_bh - 1) // splits_per_bh <= cdiv_tot_sms + 3
            ):
                sched_mode = 1
                grid_ctas = num_bh * splits_per_bh
                blocks_per_cta = splits_per_bh
                num_long_ctas = 0
                all_direct = False
                max_splits = splits_per_bh
            else:
                sched_mode = 2
                grid_ctas = num_sms if num_sms < total_blocks else total_blocks
                blocks_per_cta = total_blocks // grid_ctas
                num_long_ctas = total_blocks % grid_ctas
                all_direct = num_blocks == 1 or (
                    num_long_ctas == 0 and blocks_per_cta % num_blocks == 0
                )
                max_splits = min(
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
        if sched_mode == 0:
            block_splits = 2
        else:
            n_sp = max_splits if max_splits > 2 else 2
            block_splits = 1 << (n_sp - 1).bit_length()

        # Short whole-bh shapes (<=10 blocks/bh) are epilogue-heavy and win big
        # with swizzled stmatrix->Q STG.E.128 ([256, 160]); longer/split shapes
        # win with the 0-spill 4-slot load ring ([240, 160], P=56).
        use_smem_ep = sched_mode == 0 and num_blocks <= 10
        combine_grid = num_bh * (64 // heads_per_cta)
        use_pdl = (not all_direct) and (max_splits <= 8 or num_bh <= 2)
        plan_key = (
            dev_idx,
            num_q_heads,
            seq_q,
            has_sink,
            sched_mode,
            is_pow2_page,
            use_smem_ep,
            use_pdl,
            heads_per_cta,
            block_splits,
            num_bufs,
        )
        plan = _get_plan(plan_key)
        _last_dispatch_key = dkey
        _last_dispatch_val = (
            plan,
            num_blocks,
            grid_ctas,
            blocks_per_cta,
            num_long_ctas,
            all_direct,
            combine_grid,
            page_arg,
            num_head_blocks,
        )

    stream = plan.stream(dev_idx)
    direct_ok = _hooks_empty()

    sink_t = attn_sink if has_sink else lse
    if all_direct:
        o_part, lse_part = lse, lse
    else:
        o_part, lse_part = _get_scratch(q.device, dev_idx, grid_ctas)

    q_ptr = q.data_ptr()
    o_ptr = out.data_ptr()
    kv_ptr = kv_656.data_ptr()
    idx_ptr = indices.data_ptr()
    sink_ptr = sink_t.data_ptr()
    lse_ptr = lse.data_ptr()
    op_ptr = o_part.data_ptr()
    lp_ptr = lse_part.data_ptr()

    ptrs_aligned = (
        (q_ptr | o_ptr | kv_ptr | idx_ptr | sink_ptr | lse_ptr | op_ptr | lp_ptr) & 15
    ) == 0

    lse_s0, lse_s1, _ = lse.stride()
    main_scalars = (
        float(sm_scale),
        topk,
        num_blocks,
        blocks_per_cta,
        num_long_ctas,
        stride_page,
        page_arg,
        num_tokens,
        idx_s0,
        idx_s1,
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
            idx_ptr,
            sink_ptr,
            lse_ptr,
            op_ptr,
            lp_ptr,
            *main_scalars,
            *plan.main_constexpr_vals,
        )
    else:
        _hopper_v32_tle_kernel[(grid_ctas,)](
            q,
            out,
            kv_656.view(torch.uint8),
            indices,
            sink_t,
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
            num_blocks,
            blocks_per_cta,
            num_long_ctas,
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
                *combine_scalars,
                *plan.combine_constexpr_vals,
            )
        else:
            _hopper_v32_combine_kernel[(combine_grid,)](
                o_part,
                lse_part,
                sink_t,
                out,
                lse,
                *combine_scalars,
                **plan.combine_constexprs,
                num_warps=4,
                launch_pdl=plan.combine_constexprs["USE_PDL"],
            )

    return out, lse
