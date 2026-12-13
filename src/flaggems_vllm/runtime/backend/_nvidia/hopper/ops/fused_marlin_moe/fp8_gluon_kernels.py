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

"""Hopper SM90 persistent warp-specialized Gluon SS kernels for compute-bound W8A16 FP8 MoE."""

from __future__ import annotations

from typing import Dict

import torch

try:
    import triton.experimental.gluon as gluon
    import triton.experimental.gluon.language as gl
    from triton.experimental.gluon.language.nvidia import hopper
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

    HAS_GLUON = True
except ImportError:
    HAS_GLUON = False

_SM_COUNT_CACHE: Dict[int, int] = {}

if HAS_GLUON:
    _SMEM_BF16_LAYOUT = gl.NVMMASharedLayout(
        swizzle_byte_width=128, element_bitwidth=16, rank=2
    )
    _SMEM_W32_LAYOUT = gl.NVMMASharedLayout(
        swizzle_byte_width=64, element_bitwidth=32, rank=2
    )

    @gluon.jit
    def _dq_u32_pack2(w_u32, sc_u32):
        """Bit-exact 4x E4M3FN -> 2x bf16x2 u32 via pure-ALU bit-shift and folded 2^120 scale."""
        return gl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 r0, p01, p23, t01, t23, b01, b23;
            mov.b32 r0, $2;
            prmt.b32 p01, r0, 0, 0x1404;
            prmt.b32 p23, r0, 0, 0x3424;
            shr.u32 t01, p01, 4;
            shr.u32 t23, p23, 4;
            and.b32 t01, t01, 133171184;
            and.b32 t23, t23, 133171184;
            lop3.b32 b01, p01, -2147450880, t01, 234;
            lop3.b32 b23, p23, -2147450880, t23, 234;
            mul.rn.bf16x2 $0, b01, $3;
            mul.rn.bf16x2 $1, b23, $3;
            }
            """,
            constraints="=r,=r,r,r",
            args=[w_u32, sc_u32],
            dtype=(gl.uint32, gl.uint32),
            is_pure=True,
            pack=1,
        )

    @gluon.jit
    def _prod_g1_g8u8_pers(
        a0_desc,
        a1_desc,
        w1_desc,
        sc32_ptr,
        sorted_token_ids_ptr,
        expert_ids_ptr,
        num_tokens_post_padded_ptr,
        a0_smem,
        a1_smem,
        w_u32_smem,
        w_fp8_smem,
        a_full_bar,
        w_full_bar,
        cons_empty_bar,
        wfp8_bar,
        num_valid_tokens,
        I: gl.constexpr,
        K: gl.constexpr,
        stride_se,
        stride_sg,
        BM_MAIN: gl.constexpr,
        BM_TAIL: gl.constexpr,
        BK: gl.constexpr,
        NUM_STAGES: gl.constexpr,
        NUM_SMS: gl.constexpr,
    ):
        BM_SUP: gl.constexpr = BM_MAIN + BM_TAIL
        num_pid_n: gl.constexpr = I // 64
        num_blocks = gl.load(num_tokens_post_padded_ptr) // BM_SUP
        total_tiles = num_blocks * num_pid_n

        w32_layout: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 4],
            threads_per_warp=[8, 4],
            warps_per_cta=[4, 1],
            order=[1, 0],
        )
        n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=w32_layout)
        row_idx = gl.arange(0, 128, layout=n_layout)

        a0_bytes: gl.constexpr = BM_MAIN * BK * 2
        a1_bytes: gl.constexpr = BM_TAIL * BK * 2
        a_both_bytes: gl.constexpr = a0_bytes + a1_bytes
        w_bytes: gl.constexpr = 128 * BK
        num_k: gl.constexpr = K // BK
        bk4: gl.constexpr = BK // 4
        bk2: gl.constexpr = BK // 2

        # Monotonic counters keep mbarrier phases aligned across persistent tiles
        # even when num_k is not divisible by NUM_STAGES.
        step = 0
        wstep = 0
        for pid in range(gl.program_id(0), total_tiles, NUM_SMS):
            pid_m = pid // num_pid_n
            pid_n = pid % num_pid_n
            off_expert = gl.load(expert_ids_ptr + pid_m).to(gl.int32)
            if off_expert >= 0:
                base_tid = pid_m * BM_SUP
                base_n128 = pid_n * 128
                has_tail = (
                    gl.load(sorted_token_ids_ptr + base_tid + BM_MAIN).to(gl.int32)
                    < num_valid_tokens
                )
                s_base = sc32_ptr + off_expert * stride_se + base_n128 + row_idx
                w_row = off_expert * (2 * I) + base_n128

                ws0 = wstep & 1
                hopper.mbarrier.expect(wfp8_bar.index(ws0), w_bytes)
                hopper.tma.async_copy_global_to_shared(
                    w1_desc, [w_row, 0], wfp8_bar.index(ws0), w_fp8_smem.index(ws0)
                )
                sc_cur = gl.load(s_base)[:, None]

                for ki in range(0, num_k):
                    s = step % NUM_STAGES
                    if step >= NUM_STAGES:
                        pe = ((step - NUM_STAGES) // NUM_STAGES) & 1
                        hopper.mbarrier.wait(cons_empty_bar.index(s), pe)

                    hopper.mbarrier.expect(
                        a_full_bar.index(s), a_both_bytes, pred=has_tail
                    )
                    hopper.mbarrier.expect(
                        a_full_bar.index(s), a0_bytes, pred=not has_tail
                    )
                    hopper.tma.async_copy_global_to_shared(
                        a0_desc,
                        [base_tid, ki * BK],
                        a_full_bar.index(s),
                        a0_smem.index(s),
                    )
                    hopper.tma.async_copy_global_to_shared(
                        a1_desc,
                        [base_tid + BM_MAIN, ki * BK],
                        a_full_bar.index(s),
                        a1_smem.index(s),
                        pred=has_tail,
                    )

                    if ki + 1 < num_k:
                        nws = (wstep + 1) & 1
                        hopper.mbarrier.expect(wfp8_bar.index(nws), w_bytes)
                        hopper.tma.async_copy_global_to_shared(
                            w1_desc,
                            [w_row, (ki + 1) * bk4],
                            wfp8_bar.index(nws),
                            w_fp8_smem.index(nws),
                        )

                    if (ki > 0) & ((ki % 2) == 0):
                        sc_cur = gl.load(s_base + ((ki * BK) // 128) * stride_sg)[
                            :, None
                        ]

                    ws = wstep & 1
                    wp = (wstep >> 1) & 1
                    hopper.mbarrier.wait(wfp8_bar.index(ws), wp)
                    wu = w_fp8_smem.index(ws).load(w32_layout)
                    u0, u1 = _dq_u32_pack2(wu, sc_cur)
                    wb32 = gl.join(u0, u1).reshape([128, bk2])
                    w_u32_smem.index(s).store(wb32)
                    hopper.fence_async_shared()
                    hopper.mbarrier.arrive(w_full_bar.index(s), count=1)

                    step += 1
                    wstep += 1

    @gluon.jit
    def _cons_g1_tma_store(
        a0_smem,
        a1_smem,
        w_smem,
        c0_desc,
        c1_desc,
        sorted_token_ids_ptr,
        expert_ids_ptr,
        num_tokens_post_padded_ptr,
        a_full_bar,
        w_full_bar,
        cons_empty_bar,
        num_valid_tokens,
        I: gl.constexpr,
        K: gl.constexpr,
        BM_MAIN: gl.constexpr,
        BM_TAIL: gl.constexpr,
        BK: gl.constexpr,
        NUM_STAGES: gl.constexpr,
        NUM_SMS: gl.constexpr,
    ):
        BM_SUP: gl.constexpr = BM_MAIN + BM_TAIL
        num_pid_n: gl.constexpr = I // 64
        num_blocks = gl.load(num_tokens_post_padded_ptr) // BM_SUP
        total_tiles = num_blocks * num_pid_n
        num_k: gl.constexpr = K // BK

        acc0_layout: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[8, 1], instr_shape=[16, BM_MAIN, 16]
        )
        acc1_layout: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[8, 1], instr_shape=[16, BM_TAIL, 16]
        )
        c_layout: gl.constexpr = gl.NVMMASharedLayout(
            swizzle_byte_width=128, element_bitwidth=16, rank=2
        )
        c_smem = gl.allocate_shared_memory(gl.bfloat16, [BM_MAIN, 64], c_layout)

        step = 0
        for pid in range(gl.program_id(0), total_tiles, NUM_SMS):
            pid_m = pid // num_pid_n
            pid_n = pid % num_pid_n
            off_expert = gl.load(expert_ids_ptr + pid_m).to(gl.int32)
            if off_expert >= 0:
                base_tid = pid_m * BM_SUP
                base_n = pid_n * 64
                has_tail = (
                    gl.load(sorted_token_ids_ptr + base_tid + BM_MAIN).to(gl.int32)
                    < num_valid_tokens
                )

                acc0 = gl.full([128, BM_MAIN], 0.0, gl.float32, layout=acc0_layout)
                if has_tail:
                    acc1 = gl.full([128, BM_TAIL], 0.0, gl.float32, layout=acc1_layout)
                    s0 = step % NUM_STAGES
                    p0 = (step // NUM_STAGES) & 1
                    hopper.mbarrier.wait(a_full_bar.index(s0), p0)
                    hopper.mbarrier.wait(w_full_bar.index(s0), p0)
                    acc0_a = hopper.warpgroup_mma(
                        w_smem.index(s0),
                        a0_smem.index(s0).permute((1, 0)),
                        acc0,
                        use_acc=False,
                        is_async=True,
                    )
                    acc1_a = hopper.warpgroup_mma(
                        w_smem.index(s0),
                        a1_smem.index(s0).permute((1, 0)),
                        acc1,
                        use_acc=False,
                        is_async=True,
                    )
                    step += 1
                    for ki in range(1, num_k):
                        s = step % NUM_STAGES
                        p = (step // NUM_STAGES) & 1
                        ps = (step - 1) % NUM_STAGES
                        hopper.mbarrier.wait(a_full_bar.index(s), p)
                        hopper.mbarrier.wait(w_full_bar.index(s), p)
                        acc0_a = hopper.warpgroup_mma(
                            w_smem.index(s),
                            a0_smem.index(s).permute((1, 0)),
                            acc0_a,
                            is_async=True,
                        )
                        acc1_a = hopper.warpgroup_mma(
                            w_smem.index(s),
                            a1_smem.index(s).permute((1, 0)),
                            acc1_a,
                            is_async=True,
                        )
                        hopper.warpgroup_mma_wait(
                            num_outstanding=2,
                            deps=(
                                a0_smem.index(ps),
                                a1_smem.index(ps),
                                w_smem.index(ps),
                            ),
                        )
                        hopper.mbarrier.arrive(cons_empty_bar.index(ps), count=1)
                        step += 1
                    acc0_out, acc1_out = hopper.warpgroup_mma_wait(
                        num_outstanding=0, deps=(acc0_a, acc1_a)
                    )
                    hopper.mbarrier.arrive(
                        cons_empty_bar.index((step - 1) % NUM_STAGES), count=1
                    )
                else:
                    s0 = step % NUM_STAGES
                    p0 = (step // NUM_STAGES) & 1
                    hopper.mbarrier.wait(a_full_bar.index(s0), p0)
                    hopper.mbarrier.wait(w_full_bar.index(s0), p0)
                    acc0_a = hopper.warpgroup_mma(
                        w_smem.index(s0),
                        a0_smem.index(s0).permute((1, 0)),
                        acc0,
                        use_acc=False,
                        is_async=True,
                    )
                    step += 1
                    for ki in range(1, num_k):
                        s = step % NUM_STAGES
                        p = (step // NUM_STAGES) & 1
                        ps = (step - 1) % NUM_STAGES
                        hopper.mbarrier.wait(a_full_bar.index(s), p)
                        hopper.mbarrier.wait(w_full_bar.index(s), p)
                        acc0_a = hopper.warpgroup_mma(
                            w_smem.index(s),
                            a0_smem.index(s).permute((1, 0)),
                            acc0_a,
                            is_async=True,
                        )
                        hopper.warpgroup_mma_wait(
                            num_outstanding=1,
                            deps=(a0_smem.index(ps), w_smem.index(ps)),
                        )
                        hopper.mbarrier.arrive(cons_empty_bar.index(ps), count=1)
                        step += 1
                    acc0_out = hopper.warpgroup_mma_wait(
                        num_outstanding=0, deps=(acc0_a,)
                    )
                    hopper.mbarrier.arrive(
                        cons_empty_bar.index((step - 1) % NUM_STAGES), count=1
                    )
                    acc1_out = gl.full(
                        [128, BM_TAIL], 0.0, gl.float32, layout=acc1_layout
                    )

                # [g0..g7, u0..u7] row interleaving pairs gate and up in each thread's
                # WGMMA registers so SwiGLU executes with zero shared-memory round-trips.
                g0, u0 = gl.split(
                    acc0_out.reshape([8, 2, 8, BM_MAIN]).permute((0, 2, 3, 1))
                )
                g0 = g0.reshape([64, BM_MAIN])
                u0 = u0.reshape([64, BM_MAIN])
                y0 = (g0 / (1.0 + gl.exp(-g0)) * u0).to(gl.bfloat16)
                hopper.tma.store_wait(0)
                c_smem.store(gl.permute(y0, (1, 0)))
                hopper.fence_async_shared()
                hopper.tma.async_copy_shared_to_global(
                    c0_desc, [base_tid, base_n], c_smem
                )

                if has_tail:
                    g1, u1 = gl.split(
                        acc1_out.reshape([8, 2, 8, BM_TAIL]).permute((0, 2, 3, 1))
                    )
                    g1 = g1.reshape([64, BM_TAIL])
                    u1 = u1.reshape([64, BM_TAIL])
                    y1 = (g1 / (1.0 + gl.exp(-g1)) * u1).to(gl.bfloat16)
                    hopper.tma.store_wait(0)
                    c_smem.slice(0, BM_TAIL, dim=0).store(gl.permute(y1, (1, 0)))
                    hopper.fence_async_shared()
                    hopper.tma.async_copy_shared_to_global(
                        c1_desc,
                        [base_tid + BM_MAIN, base_n],
                        c_smem.slice(0, BM_TAIL, dim=0),
                    )
        hopper.tma.store_wait(0)

    @gluon.jit
    def _gluon_fp8_g1_pers_kernel(
        a0_desc,
        a1_desc,
        w1_desc,
        c0_desc,
        c1_desc,
        sc32_ptr,
        sorted_token_ids_ptr,
        expert_ids_ptr,
        num_tokens_post_padded_ptr,
        num_valid_tokens,
        I: gl.constexpr,
        K: gl.constexpr,
        stride_se,
        stride_sg,
        BM_MAIN: gl.constexpr,
        BM_TAIL: gl.constexpr,
        BK: gl.constexpr,
        NUM_STAGES: gl.constexpr,
        WORKER_REGS: gl.constexpr,
        NUM_SMS: gl.constexpr,
    ):
        """Persistent 8C+4P Gluon SS FP8 Gate/Up + register SwiGLU + TMA store."""
        smem_layout: gl.constexpr = gl.NVMMASharedLayout(
            swizzle_byte_width=128, element_bitwidth=16, rank=2
        )
        w_smem_u32_layout: gl.constexpr = gl.NVMMASharedLayout(
            swizzle_byte_width=128, element_bitwidth=32, rank=2
        )
        w32_layout: gl.constexpr = gl.NVMMASharedLayout(
            swizzle_byte_width=64, element_bitwidth=32, rank=2
        )

        a0_smem = gl.allocate_shared_memory(
            gl.bfloat16, [NUM_STAGES, BM_MAIN, BK], smem_layout
        )
        a1_smem = gl.allocate_shared_memory(
            gl.bfloat16, [NUM_STAGES, BM_TAIL, BK], smem_layout
        )
        w_smem = gl.allocate_shared_memory(
            gl.bfloat16, [NUM_STAGES, 128, BK], smem_layout
        )
        w_u32_smem = w_smem._reinterpret(
            gl.uint32, [NUM_STAGES, 128, BK // 2], w_smem_u32_layout
        )
        w_fp8_smem = gl.allocate_shared_memory(gl.uint32, [2, 128, BK // 4], w32_layout)

        bar_layout: gl.constexpr = hopper.mbarrier.MBarrierLayout()
        a_full_bar = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], bar_layout)
        w_full_bar = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], bar_layout)
        cons_empty_bar = gl.allocate_shared_memory(
            gl.int64, [NUM_STAGES, 1], bar_layout
        )
        wfp8_bar = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
        for i in gl.static_range(NUM_STAGES):
            hopper.mbarrier.init(a_full_bar.index(i), count=1)
            hopper.mbarrier.init(w_full_bar.index(i), count=1)
            hopper.mbarrier.init(cons_empty_bar.index(i), count=1)
        for i in gl.static_range(2):
            hopper.mbarrier.init(wfp8_bar.index(i), count=1)

        gl.warp_specialize(
            [
                (
                    _cons_g1_tma_store,
                    (
                        a0_smem,
                        a1_smem,
                        w_smem,
                        c0_desc,
                        c1_desc,
                        sorted_token_ids_ptr,
                        expert_ids_ptr,
                        num_tokens_post_padded_ptr,
                        a_full_bar,
                        w_full_bar,
                        cons_empty_bar,
                        num_valid_tokens,
                        I,
                        K,
                        BM_MAIN,
                        BM_TAIL,
                        BK,
                        NUM_STAGES,
                        NUM_SMS,
                    ),
                ),
                (
                    _prod_g1_g8u8_pers,
                    (
                        a0_desc,
                        a1_desc,
                        w1_desc,
                        sc32_ptr,
                        sorted_token_ids_ptr,
                        expert_ids_ptr,
                        num_tokens_post_padded_ptr,
                        a0_smem,
                        a1_smem,
                        w_u32_smem,
                        w_fp8_smem,
                        a_full_bar,
                        w_full_bar,
                        cons_empty_bar,
                        wfp8_bar,
                        num_valid_tokens,
                        I,
                        K,
                        stride_se,
                        stride_sg,
                        BM_MAIN,
                        BM_TAIL,
                        BK,
                        NUM_STAGES,
                        NUM_SMS,
                    ),
                ),
            ],
            worker_num_warps=[4],
            worker_num_regs=[WORKER_REGS],
        )
        for i in gl.static_range(NUM_STAGES):
            hopper.mbarrier.invalidate(a_full_bar.index(i))
            hopper.mbarrier.invalidate(w_full_bar.index(i))
            hopper.mbarrier.invalidate(cons_empty_bar.index(i))
        for i in gl.static_range(2):
            hopper.mbarrier.invalidate(wfp8_bar.index(i))

    @gluon.jit
    def _prod_g2_pers(
        a0_desc,
        a1_desc,
        w2_desc,
        sc32_ptr,
        sorted_token_ids_ptr,
        expert_ids_ptr,
        num_tokens_post_padded_ptr,
        a0_smem,
        a1_smem,
        w_u32_smem,
        w_fp8_smem,
        a_full_bar,
        w_full_bar,
        cons_empty_bar,
        wfp8_bar,
        num_valid_tokens,
        N: gl.constexpr,
        K: gl.constexpr,
        stride_se,
        stride_sg,
        BM_MAIN: gl.constexpr,
        BM_TAIL: gl.constexpr,
        BK: gl.constexpr,
        NUM_STAGES: gl.constexpr,
        NUM_SMS: gl.constexpr,
    ):
        BM_SUP: gl.constexpr = BM_MAIN + BM_TAIL
        num_pid_n: gl.constexpr = N // 128
        num_blocks = gl.load(num_tokens_post_padded_ptr) // BM_SUP
        total_tiles = num_blocks * num_pid_n

        w32_layout: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 4],
            threads_per_warp=[8, 4],
            warps_per_cta=[4, 1],
            order=[1, 0],
        )
        n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=w32_layout)
        row_idx = gl.arange(0, 128, layout=n_layout)

        a0_bytes: gl.constexpr = BM_MAIN * BK * 2
        a1_bytes: gl.constexpr = BM_TAIL * BK * 2
        a_both_bytes: gl.constexpr = a0_bytes + a1_bytes
        w_bytes: gl.constexpr = 128 * BK
        num_k: gl.constexpr = K // BK
        bk4: gl.constexpr = BK // 4
        bk2: gl.constexpr = BK // 2

        step = 0
        wstep = 0
        for pid in range(gl.program_id(0), total_tiles, NUM_SMS):
            pid_m = pid // num_pid_n
            pid_n = pid % num_pid_n
            off_expert = gl.load(expert_ids_ptr + pid_m).to(gl.int32)
            if off_expert >= 0:
                base_tid = pid_m * BM_SUP
                base_n = pid_n * 128
                has_tail = (
                    gl.load(sorted_token_ids_ptr + base_tid + BM_MAIN).to(gl.int32)
                    < num_valid_tokens
                )
                s_base = sc32_ptr + off_expert * stride_se + base_n + row_idx
                w_row = off_expert * N + base_n

                ws0 = wstep & 1
                hopper.mbarrier.expect(wfp8_bar.index(ws0), w_bytes)
                hopper.tma.async_copy_global_to_shared(
                    w2_desc, [w_row, 0], wfp8_bar.index(ws0), w_fp8_smem.index(ws0)
                )
                sc_cur = gl.load(s_base)[:, None]

                for ki in range(0, num_k):
                    s = step % NUM_STAGES
                    if step >= NUM_STAGES:
                        pe = ((step - NUM_STAGES) // NUM_STAGES) & 1
                        hopper.mbarrier.wait(cons_empty_bar.index(s), pe)

                    hopper.mbarrier.expect(
                        a_full_bar.index(s), a_both_bytes, pred=has_tail
                    )
                    hopper.mbarrier.expect(
                        a_full_bar.index(s), a0_bytes, pred=not has_tail
                    )
                    hopper.tma.async_copy_global_to_shared(
                        a0_desc,
                        [base_tid, ki * BK],
                        a_full_bar.index(s),
                        a0_smem.index(s),
                    )
                    hopper.tma.async_copy_global_to_shared(
                        a1_desc,
                        [base_tid + BM_MAIN, ki * BK],
                        a_full_bar.index(s),
                        a1_smem.index(s),
                        pred=has_tail,
                    )

                    if ki + 1 < num_k:
                        nws = (wstep + 1) & 1
                        hopper.mbarrier.expect(wfp8_bar.index(nws), w_bytes)
                        hopper.tma.async_copy_global_to_shared(
                            w2_desc,
                            [w_row, (ki + 1) * bk4],
                            wfp8_bar.index(nws),
                            w_fp8_smem.index(nws),
                        )

                    if (ki > 0) & ((ki % 2) == 0):
                        sc_cur = gl.load(s_base + ((ki * BK) // 128) * stride_sg)[
                            :, None
                        ]

                    ws = wstep & 1
                    wp = (wstep >> 1) & 1
                    hopper.mbarrier.wait(wfp8_bar.index(ws), wp)
                    wu = w_fp8_smem.index(ws).load(w32_layout)
                    u0, u1 = _dq_u32_pack2(wu, sc_cur)
                    wb32 = gl.join(u0, u1).reshape([128, bk2])
                    w_u32_smem.index(s).store(wb32)
                    hopper.fence_async_shared()
                    hopper.mbarrier.arrive(w_full_bar.index(s), count=1)

                    step += 1
                    wstep += 1

    @gluon.jit
    def _cons_g2_half_coalesced(
        a0_smem,
        a1_smem,
        w_smem,
        c_ptr,
        topk_weights_ptr,
        sorted_token_ids_ptr,
        expert_ids_ptr,
        num_tokens_post_padded_ptr,
        a_full_bar,
        w_full_bar,
        cons_empty_bar,
        num_valid_tokens,
        N: gl.constexpr,
        K: gl.constexpr,
        stride_cm,
        BM_MAIN: gl.constexpr,
        BM_TAIL: gl.constexpr,
        BK: gl.constexpr,
        NUM_STAGES: gl.constexpr,
        NUM_SMS: gl.constexpr,
    ):
        BM_SUP: gl.constexpr = BM_MAIN + BM_TAIL
        num_pid_n: gl.constexpr = N // 128
        num_blocks = gl.load(num_tokens_post_padded_ptr) // BM_SUP
        total_tiles = num_blocks * num_pid_n
        num_k: gl.constexpr = K // BK

        acc0_layout: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[8, 1], instr_shape=[16, BM_MAIN, 16]
        )
        acc1_layout: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[8, 1], instr_shape=[16, BM_TAIL, 16]
        )
        # Half-tile [128, 128] (32 KiB) keeps total SMEM <= 209 KiB at NUM_STAGES=3
        # while enabling 128-bit coalesced row-scattered stores along N with 0 spills.
        c_smem_l: gl.constexpr = gl.NVMMASharedLayout(
            swizzle_byte_width=128, element_bitwidth=16, rank=2
        )
        c_smem = gl.allocate_shared_memory(gl.bfloat16, [128, 128], c_smem_l)
        out_l: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8],
            threads_per_warp=[2, 16],
            warps_per_cta=[8, 1],
            order=[1, 0],
        )
        m_l: gl.constexpr = gl.SliceLayout(dim=1, parent=out_l)
        n_l: gl.constexpr = gl.SliceLayout(dim=0, parent=out_l)

        step = 0
        for pid in range(gl.program_id(0), total_tiles, NUM_SMS):
            pid_m = pid // num_pid_n
            pid_n = pid % num_pid_n
            off_expert = gl.load(expert_ids_ptr + pid_m).to(gl.int32)
            if off_expert >= 0:
                base_tid = pid_m * BM_SUP
                base_n = pid_n * 128
                has_tail = (
                    gl.load(sorted_token_ids_ptr + base_tid + BM_MAIN).to(gl.int32)
                    < num_valid_tokens
                )

                acc0 = gl.full([128, BM_MAIN], 0.0, gl.float32, layout=acc0_layout)
                if has_tail:
                    acc1 = gl.full([128, BM_TAIL], 0.0, gl.float32, layout=acc1_layout)
                    s0 = step % NUM_STAGES
                    p0 = (step // NUM_STAGES) & 1
                    hopper.mbarrier.wait(a_full_bar.index(s0), p0)
                    hopper.mbarrier.wait(w_full_bar.index(s0), p0)
                    acc0_a = hopper.warpgroup_mma(
                        w_smem.index(s0),
                        a0_smem.index(s0).permute((1, 0)),
                        acc0,
                        use_acc=False,
                        is_async=True,
                    )
                    acc1_a = hopper.warpgroup_mma(
                        w_smem.index(s0),
                        a1_smem.index(s0).permute((1, 0)),
                        acc1,
                        use_acc=False,
                        is_async=True,
                    )
                    step += 1
                    for ki in range(1, num_k):
                        s = step % NUM_STAGES
                        p = (step // NUM_STAGES) & 1
                        ps = (step - 1) % NUM_STAGES
                        hopper.mbarrier.wait(a_full_bar.index(s), p)
                        hopper.mbarrier.wait(w_full_bar.index(s), p)
                        acc0_a = hopper.warpgroup_mma(
                            w_smem.index(s),
                            a0_smem.index(s).permute((1, 0)),
                            acc0_a,
                            is_async=True,
                        )
                        acc1_a = hopper.warpgroup_mma(
                            w_smem.index(s),
                            a1_smem.index(s).permute((1, 0)),
                            acc1_a,
                            is_async=True,
                        )
                        hopper.warpgroup_mma_wait(
                            num_outstanding=2,
                            deps=(
                                a0_smem.index(ps),
                                a1_smem.index(ps),
                                w_smem.index(ps),
                            ),
                        )
                        hopper.mbarrier.arrive(cons_empty_bar.index(ps), count=1)
                        step += 1
                    acc0_out, acc1_out = hopper.warpgroup_mma_wait(
                        num_outstanding=0, deps=(acc0_a, acc1_a)
                    )
                    hopper.mbarrier.arrive(
                        cons_empty_bar.index((step - 1) % NUM_STAGES), count=1
                    )
                else:
                    s0 = step % NUM_STAGES
                    p0 = (step // NUM_STAGES) & 1
                    hopper.mbarrier.wait(a_full_bar.index(s0), p0)
                    hopper.mbarrier.wait(w_full_bar.index(s0), p0)
                    acc0_a = hopper.warpgroup_mma(
                        w_smem.index(s0),
                        a0_smem.index(s0).permute((1, 0)),
                        acc0,
                        use_acc=False,
                        is_async=True,
                    )
                    step += 1
                    for ki in range(1, num_k):
                        s = step % NUM_STAGES
                        p = (step // NUM_STAGES) & 1
                        ps = (step - 1) % NUM_STAGES
                        hopper.mbarrier.wait(a_full_bar.index(s), p)
                        hopper.mbarrier.wait(w_full_bar.index(s), p)
                        acc0_a = hopper.warpgroup_mma(
                            w_smem.index(s),
                            a0_smem.index(s).permute((1, 0)),
                            acc0_a,
                            is_async=True,
                        )
                        hopper.warpgroup_mma_wait(
                            num_outstanding=1,
                            deps=(a0_smem.index(ps), w_smem.index(ps)),
                        )
                        hopper.mbarrier.arrive(cons_empty_bar.index(ps), count=1)
                        step += 1
                    acc0_out = hopper.warpgroup_mma_wait(
                        num_outstanding=0, deps=(acc0_a,)
                    )
                    hopper.mbarrier.arrive(
                        cons_empty_bar.index((step - 1) % NUM_STAGES), count=1
                    )
                    acc1_out = gl.full(
                        [128, BM_TAIL], 0.0, gl.float32, layout=acc1_layout
                    )

                a0_lo, a0_hi = gl.split(
                    acc0_out.to(gl.bfloat16).reshape([128, 2, 128]).permute((0, 2, 1))
                )
                offs_n = base_n + gl.arange(0, 128, layout=n_l).to(gl.int64)

                c_smem.store(gl.permute(a0_lo, (1, 0)))
                y_lo = c_smem.load(out_l).to(gl.float32)
                tids_lo = base_tid + gl.arange(0, 128, layout=m_l).to(gl.int64)
                toks_lo = gl.load(sorted_token_ids_ptr + tids_lo).to(gl.int64)
                msk_lo = toks_lo < num_valid_tokens
                tw_lo = gl.load(topk_weights_ptr + toks_lo, mask=msk_lo, other=0.0).to(
                    gl.float32
                )
                gl.store(
                    c_ptr + toks_lo[:, None] * stride_cm + offs_n[None, :],
                    (y_lo * tw_lo[:, None]).to(gl.bfloat16),
                    mask=msk_lo[:, None],
                )

                c_smem.store(gl.permute(a0_hi, (1, 0)))
                y_hi = c_smem.load(out_l).to(gl.float32)
                tids_hi = base_tid + 128 + gl.arange(0, 128, layout=m_l).to(gl.int64)
                toks_hi = gl.load(sorted_token_ids_ptr + tids_hi).to(gl.int64)
                msk_hi = toks_hi < num_valid_tokens
                tw_hi = gl.load(topk_weights_ptr + toks_hi, mask=msk_hi, other=0.0).to(
                    gl.float32
                )
                gl.store(
                    c_ptr + toks_hi[:, None] * stride_cm + offs_n[None, :],
                    (y_hi * tw_hi[:, None]).to(gl.bfloat16),
                    mask=msk_hi[:, None],
                )

                if has_tail:
                    c_smem.slice(0, BM_TAIL, dim=0).store(
                        gl.permute(acc1_out.to(gl.bfloat16), (1, 0))
                    )
                    y1 = c_smem.slice(0, BM_TAIL, dim=0).load(out_l).to(gl.float32)
                    tids_1 = (
                        base_tid
                        + BM_MAIN
                        + gl.arange(0, BM_TAIL, layout=m_l).to(gl.int64)
                    )
                    toks_1 = gl.load(sorted_token_ids_ptr + tids_1).to(gl.int64)
                    msk_1 = toks_1 < num_valid_tokens
                    tw_1 = gl.load(topk_weights_ptr + toks_1, mask=msk_1, other=0.0).to(
                        gl.float32
                    )
                    gl.store(
                        c_ptr + toks_1[:, None] * stride_cm + offs_n[None, :],
                        (y1 * tw_1[:, None]).to(gl.bfloat16),
                        mask=msk_1[:, None],
                    )

    @gluon.jit
    def _gluon_fp8_g2_pers_kernel(
        a0_desc,
        a1_desc,
        w2_desc,
        c_ptr,
        sc32_ptr,
        topk_weights_ptr,
        sorted_token_ids_ptr,
        expert_ids_ptr,
        num_tokens_post_padded_ptr,
        num_valid_tokens,
        N: gl.constexpr,
        K: gl.constexpr,
        stride_cm,
        stride_se,
        stride_sg,
        BM_MAIN: gl.constexpr,
        BM_TAIL: gl.constexpr,
        BK: gl.constexpr,
        NUM_STAGES: gl.constexpr,
        WORKER_REGS: gl.constexpr,
        NUM_SMS: gl.constexpr,
    ):
        """Persistent 8C+4P Gluon SS FP8 Down GEMM with coalesced half-tile SMEM store."""
        smem_layout: gl.constexpr = gl.NVMMASharedLayout(
            swizzle_byte_width=128, element_bitwidth=16, rank=2
        )
        w_smem_u32_layout: gl.constexpr = gl.NVMMASharedLayout(
            swizzle_byte_width=128, element_bitwidth=32, rank=2
        )
        w32_layout: gl.constexpr = gl.NVMMASharedLayout(
            swizzle_byte_width=64, element_bitwidth=32, rank=2
        )

        a0_smem = gl.allocate_shared_memory(
            gl.bfloat16, [NUM_STAGES, BM_MAIN, BK], smem_layout
        )
        a1_smem = gl.allocate_shared_memory(
            gl.bfloat16, [NUM_STAGES, BM_TAIL, BK], smem_layout
        )
        w_smem = gl.allocate_shared_memory(
            gl.bfloat16, [NUM_STAGES, 128, BK], smem_layout
        )
        w_u32_smem = w_smem._reinterpret(
            gl.uint32, [NUM_STAGES, 128, BK // 2], w_smem_u32_layout
        )
        w_fp8_smem = gl.allocate_shared_memory(gl.uint32, [2, 128, BK // 4], w32_layout)

        bar_layout: gl.constexpr = hopper.mbarrier.MBarrierLayout()
        a_full_bar = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], bar_layout)
        w_full_bar = gl.allocate_shared_memory(gl.int64, [NUM_STAGES, 1], bar_layout)
        cons_empty_bar = gl.allocate_shared_memory(
            gl.int64, [NUM_STAGES, 1], bar_layout
        )
        wfp8_bar = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
        for i in gl.static_range(NUM_STAGES):
            hopper.mbarrier.init(a_full_bar.index(i), count=1)
            hopper.mbarrier.init(w_full_bar.index(i), count=1)
            hopper.mbarrier.init(cons_empty_bar.index(i), count=1)
        for i in gl.static_range(2):
            hopper.mbarrier.init(wfp8_bar.index(i), count=1)

        gl.warp_specialize(
            [
                (
                    _cons_g2_half_coalesced,
                    (
                        a0_smem,
                        a1_smem,
                        w_smem,
                        c_ptr,
                        topk_weights_ptr,
                        sorted_token_ids_ptr,
                        expert_ids_ptr,
                        num_tokens_post_padded_ptr,
                        a_full_bar,
                        w_full_bar,
                        cons_empty_bar,
                        num_valid_tokens,
                        N,
                        K,
                        stride_cm,
                        BM_MAIN,
                        BM_TAIL,
                        BK,
                        NUM_STAGES,
                        NUM_SMS,
                    ),
                ),
                (
                    _prod_g2_pers,
                    (
                        a0_desc,
                        a1_desc,
                        w2_desc,
                        sc32_ptr,
                        sorted_token_ids_ptr,
                        expert_ids_ptr,
                        num_tokens_post_padded_ptr,
                        a0_smem,
                        a1_smem,
                        w_u32_smem,
                        w_fp8_smem,
                        a_full_bar,
                        w_full_bar,
                        cons_empty_bar,
                        wfp8_bar,
                        num_valid_tokens,
                        N,
                        K,
                        stride_se,
                        stride_sg,
                        BM_MAIN,
                        BM_TAIL,
                        BK,
                        NUM_STAGES,
                        NUM_SMS,
                    ),
                ),
            ],
            worker_num_warps=[4],
            worker_num_regs=[WORKER_REGS],
        )
        for i in gl.static_range(NUM_STAGES):
            hopper.mbarrier.invalidate(a_full_bar.index(i))
            hopper.mbarrier.invalidate(w_full_bar.index(i))
            hopper.mbarrier.invalidate(cons_empty_bar.index(i))
        for i in gl.static_range(2):
            hopper.mbarrier.invalidate(wfp8_bar.index(i))


def _get_num_sms(dev_idx: int) -> int:
    num_sms = _SM_COUNT_CACHE.get(dev_idx)
    if num_sms is None:
        num_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        _SM_COUNT_CACHE[dev_idx] = num_sms
    return num_sms


def launch_gluon_fp8_g1(
    a_sorted: torch.Tensor,
    w1_g8u8_u32: torch.Tensor,
    sc1_32: torch.Tensor,
    inter: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    em: int,
    num_routes: int,
    E: int,
    I: int,
    K: int,
    dev_idx: int,
) -> None:
    """Launch persistent Gluon SS FP8 Gate/Up + register SwiGLU kernel (256+32)."""
    num_sms = _get_num_sms(dev_idx)
    a0_d = TensorDescriptor(
        a_sorted,
        shape=[em, K],
        strides=[K, 1],
        block_shape=[256, 64],
        layout=_SMEM_BF16_LAYOUT,
    )
    a1_d = TensorDescriptor(
        a_sorted,
        shape=[em, K],
        strides=[K, 1],
        block_shape=[32, 64],
        layout=_SMEM_BF16_LAYOUT,
    )
    w1_d = TensorDescriptor(
        w1_g8u8_u32,
        shape=[E * 2 * I, K // 4],
        strides=[K // 4, 1],
        block_shape=[128, 16],
        layout=_SMEM_W32_LAYOUT,
    )
    c0_d = TensorDescriptor(
        inter,
        shape=[em, I],
        strides=[I, 1],
        block_shape=[256, 64],
        layout=_SMEM_BF16_LAYOUT,
    )
    c1_d = TensorDescriptor(
        inter,
        shape=[em, I],
        strides=[I, 1],
        block_shape=[32, 64],
        layout=_SMEM_BF16_LAYOUT,
    )
    _gluon_fp8_g1_pers_kernel[(num_sms,)](
        a0_d,
        a1_d,
        w1_d,
        c0_d,
        c1_d,
        sc1_32,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_routes,
        I,
        K,
        sc1_32.stride(0),
        sc1_32.stride(1),
        256,
        32,
        64,
        3,
        128,
        num_sms,
        num_warps=8,
    )


def launch_gluon_fp8_g2(
    inter: torch.Tensor,
    w2_u32: torch.Tensor,
    sc2_32: torch.Tensor,
    cache3: torch.Tensor,
    topk_weights_flat: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    em: int,
    num_routes: int,
    E: int,
    K: int,
    I: int,
    dev_idx: int,
) -> None:
    """Launch persistent Gluon SS FP8 Down GEMM kernel (256+32)."""
    num_sms = _get_num_sms(dev_idx)
    a0_d = TensorDescriptor(
        inter,
        shape=[em, I],
        strides=[I, 1],
        block_shape=[256, 64],
        layout=_SMEM_BF16_LAYOUT,
    )
    a1_d = TensorDescriptor(
        inter,
        shape=[em, I],
        strides=[I, 1],
        block_shape=[32, 64],
        layout=_SMEM_BF16_LAYOUT,
    )
    w2_d = TensorDescriptor(
        w2_u32,
        shape=[E * K, I // 4],
        strides=[I // 4, 1],
        block_shape=[128, 16],
        layout=_SMEM_W32_LAYOUT,
    )
    _gluon_fp8_g2_pers_kernel[(num_sms,)](
        a0_d,
        a1_d,
        w2_d,
        cache3,
        sc2_32,
        topk_weights_flat,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_routes,
        K,
        I,
        K,
        sc2_32.stride(0),
        sc2_32.stride(1),
        256,
        32,
        64,
        3,
        128,
        num_sms,
        num_warps=8,
    )
