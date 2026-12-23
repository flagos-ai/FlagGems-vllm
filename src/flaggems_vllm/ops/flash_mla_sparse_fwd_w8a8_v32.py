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

from __future__ import annotations

import threading
from typing import Callable, Optional, Tuple

import torch

from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import HAS_TLE

if not HAS_TLE:
    v32_sparse_attention = None
else:
    import triton
    import triton.experimental.tle.language as tle
    import triton.language as tl
    import triton.language.core as tlc

    from flaggems_vllm.ops.flash_mla import _get_num_sms as get_num_sms
    from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import (
        cp_async_cg_16,
        cp_async_cg_16_pred,
        cp_async_wait_all,
        fence_proxy_async_shared,
        publish_p_fp8_sw64_asm,
        publish_p_fp8_sw64_constraints,
        vtranspose_fp8_64x128_coupled_asm,
    )
    from flaggems_vllm.utils import libentry, libtuner
    from flaggems_vllm.utils.libentry import LibEntry

    try:
        V32_ACC_LAYOUT = tl.constexpr(
            tle.gpu.MmaEncoding([3, 0], [4, 1], [16, 128, 32])
        )
    except (AttributeError, ValueError):
        # Older TLE does not support explicitly selecting a Hopper accumulator layout.
        V32_ACC_LAYOUT = tl.constexpr(None)

    ACCUMULATOR_SCALE_FLOOR = tl.constexpr(2.0**-32)

    QK_RECOMPUTE_THRESHOLD = tl.constexpr(2.0**-14)

    @tlc.builtin
    def tle_subslice(buf, offsets, shape, _semantic=None):
        """Row/column subslice view of a shared buffered_tensor."""
        out = buf
        for dim, (off, size) in enumerate(zip(offsets, shape)):
            off = int(tlc._unwrap_if_constexpr(off))
            size = int(tlc._unwrap_if_constexpr(size))
            cur = int(tlc._unwrap_if_constexpr(out.shape[dim]))
            if off != 0 or size != cur:
                out = out.subslice(off, size, dim=dim, _semantic=_semantic)
        return out

    @tlc.builtin
    def sparse_named_barriers(count, threads, base, _semantic=None):
        barriers = tle.gpu.alloc_barriers(
            count, arrive_count=threads, _semantic=_semantic
        )
        # Lazy IDs are not unique across JIT helpers; reserve them before capture.
        base = int(tlc._unwrap_if_constexpr(base))
        barriers.named_base_id = base
        barriers.type.named_base_id = base
        return barriers

    @triton.jit
    def sink_normalization(inverse, sink, logsum):
        return inverse * tl.where(
            sink == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(sink - logsum))
        )

    @triton.jit
    def sparse_fp8_accumulate(logits, contribution):
        # Keep FP32 additions separate from tensor-core accumulation.
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [logits, contribution],
            dtype=tl.float32,
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def sparse_fp8_sub(lhs, rhs):
        return tl.inline_asm_elementwise(
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [lhs, rhs],
            dtype=tl.float32,
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def sparse_fp8_transpose_values(
        s_src,
        s_dst,
        dst_row: tl.constexpr,
        warp_offset: tl.constexpr,
    ):
        """Transpose with coupled K permutation and bank-distributed output rows."""
        carrier = tl.arange(0, 128).to(tl.uint32)
        src_base = tle.gpu.local_ptr(s_src, (0, 0))
        dst_base = tle.gpu.local_ptr(s_dst, (dst_row, 0))
        return tl.inline_asm_elementwise(
            asm=vtranspose_fp8_64x128_coupled_asm(),
            constraints="=r,r,r,r,r",
            args=[carrier, src_base, dst_base, tl.full((), warp_offset, tl.uint32)],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def sparse_fp8_split_blocks(length, SPLITS: tl.constexpr):
        blocks = tl.cdiv(length, 64)
        if SPLITS == 1:
            first_block = 0
            split_blocks = blocks
        else:
            blocks_per_split = tl.cdiv(blocks, SPLITS)
            first_block = tl.program_id(2) * blocks_per_split
            split_blocks = tl.maximum(
                0, tl.minimum(blocks_per_split, blocks - first_block)
            )
        return first_block, split_blocks

    @triton.constexpr_function
    def sparse_fp8_publish_output_asm(streaming: bool) -> str:
        st_op = "st.global.cs.v2.b32" if streaming else "st.global.v2.b32"
        lines = [
            "{",
            ".reg .b32 tid, row, col, offset, a, b, c, d;",
            ".reg .b64 addr;",
            "mov.u32 tid, %tid.x;",
            "and.b32 tid, tid, 127;",
            "shr.u32 row, tid, 5;",
            "shl.b32 row, row, 4;",
            "and.b32 col, tid, 31;",
            "shr.u32 col, col, 2;",
            "add.u32 row, row, col;",
            "and.b32 col, tid, 3;",
            "shl.b32 col, col, 3;",
            "shl.b32 row, row, 10;",
            "add.u32 offset, row, col;",
            "cvt.u64.u32 addr, offset;",
            "add.u64 addr, addr, $128;",
        ]
        for group in range(8):
            k = 64 + group * 8
            for j, reg in enumerate(("a", "b", "c", "d")):
                lines.append(f"cvt.rn.bf16x2.f32 {reg}, ${k + 4 + j}, ${k + j};")
            lines.append(f"{st_op} [addr+{group * 32}], {{a, b}};")
            lines.append(f"{st_op} [addr+{8192 + group * 32}], {{c, d}};")
        lines.extend(["mov.u32 $0, 0;", "}"])
        return "\n".join(lines) + "\n"

    SPARSE_FP8_PUBLISH_CONSTRAINTS = tl.constexpr(
        ",".join(["=r"] * 64 + ["f"] * 64 + ["l"] * 64)
    )

    @triton.jit
    def sparse_fp8_publish_output(
        acc,
        inverse,
        Output,
        batch,
        head_block,
        H: tl.constexpr,
        OFFSET: tl.constexpr,
        STREAMING: tl.constexpr = False,
    ):
        # Pair permuted accumulator columns into adjacent BF16 output elements.
        base_u64 = (
            Output + (batch.to(tl.int64) * H + head_block * 64) * 512 + OFFSET
        ).to(tl.uint64)
        tl.inline_asm_elementwise(
            asm=sparse_fp8_publish_output_asm(STREAMING),
            constraints=SPARSE_FP8_PUBLISH_CONSTRAINTS,
            args=[acc * inverse[:, None], base_u64],
            dtype=tl.uint32,
            is_pure=False,
            pack=64,
        )

    @triton.constexpr_function
    def p128_publication_asm(asm, prequantized):
        input_registers = 8 if prequantized else 32
        first_base = 64 + input_registers * 2
        halves = []
        for half in range(2):
            block = asm.replace(
                f"${32 + input_registers}", f"${first_base + half * 64}"
            )
            for operand in range(31 + input_registers, 31, -1):
                block = block.replace(
                    f"${operand}", f"${operand + 32 + half * input_registers}"
                )
            halves.append(block)
        return "".join(halves)

    @triton.jit
    def publish_sparse_p128_fp8(s_p, p, s_p1, PREQUANTIZED: tl.constexpr = False):
        base = tle.gpu.local_ptr(s_p, (0, 0))
        base_u32 = tl.inline_asm_elementwise(
            "mov.u32 $0, $1;", "=r,r", [base], dtype=tl.uint32, is_pure=True, pack=1
        )
        base1 = tle.gpu.local_ptr(s_p1, (0, 0))
        return tl.inline_asm_elementwise(
            p128_publication_asm(publish_p_fp8_sw64_asm(PREQUANTIZED), PREQUANTIZED),
            publish_p_fp8_sw64_constraints(2, PREQUANTIZED),
            [p, base_u32, base1.to(tl.uint64).to(tl.uint32)],
            dtype=tl.uint32,
            is_pure=False,
            pack=64,
        )

    @triton.jit
    def quantize_p_fp8_before_ready(p):
        return tl.inline_asm_elementwise(
            "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1; "
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3; mov.b32 $0, {lo, hi}; }",
            "=r,f,f,f,f",
            [p],
            dtype=tl.float8e4nv,
            is_pure=False,
            pack=4,
        )

    @triton.jit
    def sparse_v32_copy_half(
        indices,
        KV,
        KR,
        sk,
        skr,
        start,
        split_end,
        ik: tl.constexpr,
        kp: tl.constexpr,
        kt: tl.constexpr,
        krp: tl.constexpr,
        krt: tl.constexpr,
        N: tl.constexpr,
        HALF: tl.constexpr,
        PRODUCER_WARPS: tl.constexpr,
    ):
        # Eight adjacent lanes copy one 128-byte FP8 stripe or a 64-element BF16 row.
        lane = tl.arange(0, PRODUCER_WARPS * 32)
        segment = lane % 8
        for stripe in tl.static_range(64 // (PRODUCER_WARPS * 4)):
            row = HALF * 64 + stripe * (PRODUCER_WARPS * 4) + lane // 8
            pos = start + row
            key = tl.load(indices + pos * ik, pos < split_end, -1)
            good = (pos < split_end) & (key >= 0) & (key < N)
            key = tl.where(good, key, 0).to(tl.uint64)
            k_addr = KV + (key // 64) * kp + (key % 64) * kt + segment * 16
            size = tl.where(good, 16, 0).to(tl.uint32)
            for group in tl.static_range(4):
                tile = tle_subslice(sk, [0, group * 128], [128, 128])
                dest = tle.gpu.local_ptr(tile, (row, segment * 16))
                cp_async_cg_16(dest, k_addr + group * 128, size)
            dest_r = tle.gpu.local_ptr(skr, (row, segment * 8))
            addr_r = KR + (key // 64) * krp + (key % 64) * krt + segment * 8
            cp_async_cg_16(dest_r, addr_r, size)

    @triton.jit
    def sparse_fp8_producer(
        Q,
        QR,
        KV,
        KR,
        KS,
        Indices,
        Length,
        qb,
        qh,
        qrb,
        qrh,
        kp,
        kt,
        krp,
        krt,
        ksp,
        kst,
        ib,
        ik,
        sq,
        sr,
        sk,
        skr,
        scales,
        mask,
        cached_indices,
        qfull,
        kfull,
        kfree,
        H: tl.constexpr,
        N: tl.constexpr,
        TOPK: tl.constexpr,
        HAS_LENGTH: tl.constexpr,
        SPLITS: tl.constexpr,
        HAS_ROPE: tl.constexpr = True,
        PRODUCER_WARPS: tl.constexpr = 4,
        CAN_ASYNC_NOPE: tl.constexpr = False,
        CAN_ASYNC_ROPE: tl.constexpr = False,
        ALIGNED_Q: tl.constexpr = False,
    ):
        batch = (tl.program_id(0) // (H // 64)).to(tl.int64)
        heads = (tl.program_id(0) % (H // 64)) * 64 + tl.arange(0, 64)
        dims = tl.arange(0, 512)
        ropes = tl.arange(0, 64)
        CACHE_INDICES: tl.constexpr = not HAS_ROPE and SPLITS == 1 and TOPK <= 1024
        ASYNC_KR: tl.constexpr = (
            HAS_ROPE and CAN_ASYNC_ROPE and CAN_ASYNC_NOPE and PRODUCER_WARPS == 8
        )
        if CACHE_INDICES:
            CACHE_SLOTS: tl.constexpr = triton.next_power_of_2(max(TOPK, 128)) // 128
            cache_length = (
                tl.minimum(tl.maximum(tl.load(Length + batch), 0), TOPK)
                if HAS_LENGTH
                else TOPK
            )
            cache_positions = (
                tl.arange(0, CACHE_SLOTS)[:, None] * 128 + tl.arange(0, 128)[None, :]
            )
            index_data = tl.load(
                Indices + batch * ib + cache_positions * ik,
                cache_positions < cache_length,
                -1,
            )
            tl.store(tle.gpu.local_ptr(cached_indices), index_data)
        else:
            pass
        q_ptr = Q + batch * qb + heads[:, None] * qh + dims[None, :]
        if V32_ACC_LAYOUT is not None:
            q_ptr = tle.gpu.set_layout(
                q_ptr,
                tle.gpu.BlockEncoding([1, 16], [1, 32], [PRODUCER_WARPS, 1], [1, 0]),
            )
        # Unaligned tensors still have a contiguous last dimension, but a row
        # can start between cp.async segments. Keep these loads synchronous.
        sync_q: tl.constexpr = not ALIGNED_Q
        query = tl.load(
            q_ptr, eviction_policy="" if sync_q else "evict_first", volatile=sync_q
        )
        tl.store(tle.gpu.local_ptr(sq), query)
        if HAS_ROPE:
            query_rope = tl.load(
                QR + batch * qrb + heads[:, None] * qrh + ropes[None, :],
                eviction_policy="" if sync_q else "evict_first",
                volatile=sync_q,
            )
            tl.store(tle.gpu.local_ptr(sr), query_rope)
        else:
            pass
        tle.gpu.barrier_arrive(qfull[0])
        length = (
            cache_length
            if CACHE_INDICES
            else (
                tl.minimum(tl.maximum(tl.load(Length + batch), 0), TOPK)
                if HAS_LENGTH
                else TOPK
            )
        )
        first_block, key_blocks = sparse_fp8_split_blocks(length, SPLITS)
        split_blocks = tl.cdiv(key_blocks, 2)
        split_end = tl.minimum(length, (first_block + key_blocks) * 64)
        for step in range(split_blocks):
            buf = 0
            meta_buf = step % 2
            positions = first_block * 64 + step * 128 + tl.arange(0, 128)
            if CACHE_INDICES:
                ids = tl.load(tle.gpu.local_ptr(cached_indices.slot(step)))
            else:
                ids = tl.load(
                    Indices + batch * ib + positions * ik,
                    positions < split_end,
                    -1,
                    eviction_policy="evict_first",
                )
            valid = (positions < split_end) & (ids >= 0) & (ids < N)
            ids = tl.where(valid, ids, 0).to(tl.uint64)
            pages, slots = (ids // 64, ids % 64)
            if CAN_ASYNC_NOPE:
                copy_rows = tl.broadcast_to(tl.arange(0, 128)[:, None], (128, 8))
                copy_columns = tl.broadcast_to(
                    (tl.arange(0, 8) * 16)[None, :], (128, 8)
                )
                for key_half in tl.static_range(2):
                    if step >= 1:
                        tle.gpu.barrier_wait(kfree[key_half])
                    else:
                        pass
                    if ASYNC_KR and V32_ACC_LAYOUT is not None:
                        sparse_v32_copy_half(
                            Indices + batch * ib,
                            KV,
                            KR,
                            sk.slot(buf),
                            skr.slot(buf),
                            first_block * 64 + step * 128,
                            split_end,
                            ik,
                            kp,
                            kt,
                            krp,
                            krt,
                            N,
                            key_half,
                            PRODUCER_WARPS,
                        )
                    else:
                        for group in tl.static_range(4):
                            dst = tle.gpu.local_ptr(
                                tle_subslice(
                                    sk.slot(buf), [0, group * 128], [128, 128]
                                ),
                                (copy_rows, copy_columns),
                            )
                            src = (
                                KV
                                + pages[:, None] * kp
                                + slots[:, None] * kt
                                + group * 128
                                + copy_columns
                            )
                            # Keep the first K64 copies pending across the second free wait.
                            cp_async_cg_16_pred(
                                dst,
                                src,
                                tl.where(valid[:, None], 16, 0),
                                ((copy_rows // 64) == key_half).to(tl.uint32),
                            )
                        # Consumer 0 releases all RoPE rows with kfree[0].
                        if key_half == 0 and ASYNC_KR:
                            rope_columns = tl.broadcast_to(
                                (tl.arange(0, 8) * 8)[None, :], (128, 8)
                            )
                            dst_r = tle.gpu.local_ptr(
                                skr.slot(buf), (copy_rows, rope_columns)
                            )
                            src_r = (
                                KR
                                + pages[:, None] * krp
                                + slots[:, None] * krt
                                + rope_columns
                            )
                            cp_async_cg_16(
                                dst_r,
                                src_r,
                                tl.where(valid[:, None], 16, 0).to(tl.uint32),
                            )
                        else:
                            pass
            else:
                if step >= 1:
                    tle.gpu.barrier_wait(kfree[0])
                    tle.gpu.barrier_wait(kfree[1])
                else:
                    pass
                columns = tl.arange(0, 128)
                for group in tl.static_range(4):
                    content = tl.load(
                        KV
                        + pages[:, None] * kp
                        + slots[:, None] * kt
                        + group * 128
                        + columns[None, :],
                        valid[:, None],
                        0.0,
                        volatile=True,
                    )
                    tl.store(
                        tle.gpu.local_ptr(
                            tle_subslice(sk.slot(buf), [0, group * 128], [128, 128])
                        ),
                        content,
                    )
            if HAS_ROPE and not ASYNC_KR:
                rope_ptr = (
                    KR + pages[:, None] * krp + slots[:, None] * krt + ropes[None, :]
                )
                if V32_ACC_LAYOUT is not None:
                    rope_ptr = tle.gpu.set_layout(
                        rope_ptr,
                        tle.gpu.BlockEncoding(
                            [1, 8], [4, 8], [PRODUCER_WARPS, 1], [1, 0]
                        ),
                    )
                rope = tl.load(
                    rope_ptr,
                    valid[:, None],
                    0.0,
                    volatile=not (CAN_ASYNC_ROPE and CAN_ASYNC_NOPE),
                )
                tl.store(tle.gpu.local_ptr(skr.slot(buf)), rope)
            else:
                pass
            kv_scale = tl.load(KS + pages * ksp + slots * kst, valid, 0.0)
            tl.store(tle.gpu.local_ptr(scales.slot(meta_buf)), kv_scale)
            if HAS_ROPE or TOPK > 512:
                tl.store(
                    tle.gpu.local_ptr(mask.slot(meta_buf)),
                    tl.where(valid, 0.0, -float("inf")),
                )
            else:
                pass
            if CAN_ASYNC_NOPE:
                cp_async_wait_all(tl.arange(0, PRODUCER_WARPS * 32).to(tl.uint32))
            else:
                pass
            # Matrix transpose avoids byte stores and their shared-memory bank conflicts.
            tl.debug_barrier()
            fence_proxy_async_shared(tl.arange(0, 128))
            tle.gpu.barrier_arrive(kfull[0])
            tle.gpu.barrier_arrive(kfull[1])

    @triton.constexpr_function
    def sparse_v32_qk_asm(has_rope):
        # Hopper WGMMA descriptors use 16-byte units. The 128-byte swizzle
        # spans four FP8 K32 instructions; the next Q/K slab has 64/128 rows.
        acc = "{" + ",".join(f"${i}" for i in range(64)) + "}"
        lines = ["{", ".reg .b64 q,k,rq,rk,a,b;", ".reg .b32 tmp;"]
        for name, operand in (("q", 128), ("k", 192), ("rq", 256), ("rk", 320)):
            lines += [f"bfe.u32 tmp, ${operand}, 4, 14;", f"cvt.u64.u32 {name}, tmp;"]
        lines.append("wgmma.fence.sync.aligned;")
        for rope in (False, True) if has_rope else (False,):
            op = "m64n128k16.f32.bf16.bf16" if rope else "m64n128k32.f32.e4m3.e4m3"
            for tile in range(4 if rope else 16):
                base = (1 << 62) | (64 << 32)
                q_off = base + (tile // 4) * 512 + (tile % 4) * 2
                k_off = base + (tile // 4) * 1024 + (tile % 4) * 2
                lines += [
                    f"add.u64 a, {'rq' if rope else 'q'}, {q_off};",
                    f"add.u64 b, {'rk' if rope else 'k'}, {k_off};",
                    f"wgmma.mma_async.sync.aligned.{op} {acc}, a, b, {int(rope or tile != 0)}, 1, 1"
                    + (", 0, 0;" if rope else ";"),
                ]
        lines += [
            "wgmma.commit_group.sync.aligned;",
            "wgmma.wait_group.sync.aligned 0;",
            "}",
        ]
        return "\n".join(lines)

    V32_QK_CONSTRAINTS = tl.constexpr(",".join(["=f"] * 64 + ["r"] * 320))

    @triton.jit
    def sparse_v32_qk(sq, sk, sr, skr, HAS_ROPE: tl.constexpr):
        carrier = tle.gpu.set_layout(tl.full((64, 128), 0, tl.uint32), V32_ACC_LAYOUT)
        return tl.inline_asm_elementwise(
            sparse_v32_qk_asm(HAS_ROPE),
            V32_QK_CONSTRAINTS,
            [
                carrier,
                tle.gpu.local_ptr(sq, (0, 0)),
                tle.gpu.local_ptr(sk, (0, 0)),
                tle.gpu.local_ptr(sr, (0, 0)),
                tle.gpu.local_ptr(skr, (0, 0)),
            ],
            dtype=tl.float32,
            is_pure=False,
            pack=64,
        )

    @triton.constexpr_function
    def sparse_v32_pv_asm():
        # Each 64-key probability/value panel uses a 64-byte shared-memory
        # swizzle and two K32 instructions. Keep descriptor lifetimes local
        # to this operation and wait before the register outputs become visible.
        regs = "{" + ",".join(f"${i}" for i in range(64)) + "}"
        lines = ["{", ".reg .b64 a,b,p,v;", ".reg .b32 t;"]
        lines.append("wgmma.fence.sync.aligned;")
        for half in range(2):
            for name, operand in (("p", 128 + 128 * half), ("v", 192 + 128 * half)):
                lines += [f"bfe.u32 t, ${operand}, 4, 14;", f"cvt.u64.u32 {name}, t;"]
            for offset in [0, 2]:
                imm = (2 << 62) | (32 << 32) | offset
                lines += [
                    f"add.u64 a, p, {imm};",
                    f"add.u64 b, v, {imm};",
                    f"wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {regs}, a, b, 1, 1, 1;",
                ]
        lines += [
            "wgmma.commit_group.sync.aligned;",
            "wgmma.wait_group.sync.aligned 0;",
            "}",
        ]
        return "\n".join(lines)

    @triton.jit
    def v32_shared_address(ptr):
        return tl.inline_asm_elementwise(
            "mov.b32 $0, $1;", "=r,r", [ptr], tl.uint32, True, 1
        )

    V32_PV_CONSTRAINTS = tl.constexpr(
        ",".join(["=f"] * 64 + [str(i) for i in range(64)] + ["r"] * 256)
    )

    @triton.jit
    def sparse_v32_pv(sp, sv, acc, ROW: tl.constexpr):
        acc = tle.gpu.set_layout(acc, V32_ACC_LAYOUT)
        return tl.inline_asm_elementwise(
            sparse_v32_pv_asm(),
            V32_PV_CONSTRAINTS,
            [
                acc,
                v32_shared_address(tle.gpu.local_ptr(sp.slot(0), (0, 0))),
                v32_shared_address(tle.gpu.local_ptr(sv.slot(0), (ROW, 0))),
                v32_shared_address(tle.gpu.local_ptr(sp.slot(1), (0, 0))),
                v32_shared_address(tle.gpu.local_ptr(sv.slot(1), (ROW, 0))),
            ],
            dtype=tl.float32,
            is_pure=False,
            pack=64,
        )

    @triton.jit
    def sparse_fp8_consumer0(
        QS,
        Length,
        Sink,
        Output,
        LSE,
        qsb,
        qsh,
        sq,
        sr,
        sk,
        skr,
        sv0,
        sp,
        alpha,
        scales,
        mask,
        factor,
        qfull,
        kfull,
        kfree,
        vfull,
        vfree,
        pfull,
        ofull,
        H: tl.constexpr,
        TOPK: tl.constexpr,
        SCALE: tl.constexpr,
        HAS_LENGTH: tl.constexpr,
        SPLITS: tl.constexpr,
        HAS_SINK: tl.constexpr,
        RepairFlags,
        HAS_ROPE: tl.constexpr = True,
        PREQUANTIZE_P: tl.constexpr = False,
    ):
        batch = (tl.program_id(0) // (H // 64)).to(tl.int64)
        heads = (tl.program_id(0) % (H // 64)) * 64 + tl.arange(0, 64)
        # Keep online softmax in base-2 units and fold row-constant scaling once.
        query_scale = tl.load(
            QS + batch * qsb + heads * qsh, eviction_policy="evict_first"
        ) * (SCALE * 1.4426950408889634)
        amplification = tl.max(tl.abs(query_scale), 0)
        key_repair = tl.full((128,), False, tl.int1)
        head_repair = tl.full((64,), False, tl.int1)
        maximum_weight_scale = tl.zeros((64,), tl.float32)
        length = (
            tl.minimum(tl.maximum(tl.load(Length + batch), 0), TOPK)
            if HAS_LENGTH
            else TOPK
        )
        maximum = tl.full((64,), -float("inf"), tl.float32)
        denominator = tl.zeros((64,), tl.float32)
        acc0 = tl.zeros((64, 128), tl.float32)
        previous_scale = tl.full((64,), 1.0, tl.float32)
        tle.gpu.barrier_wait(qfull[0])
        first_block, key_blocks = sparse_fp8_split_blocks(length, SPLITS)
        split_blocks = tl.cdiv(key_blocks, 2)
        for step in range(split_blocks):
            meta_buf = step % 2
            tle.gpu.barrier_wait(kfull[0])
            if V32_ACC_LAYOUT is not None:
                logits = sparse_v32_qk(sq, sk.slot(0), sr, skr.slot(0), HAS_ROPE)
            else:
                content_logits = tle.gpu.wgmma(
                    sq, sk.slot(0), out_dtype=tl.float32, trans_b=True
                )
                if HAS_ROPE:
                    logits = tle.gpu.wgmma(
                        sr, skr.slot(0), content_logits, trans_b=True
                    )
                else:
                    logits = content_logits
                logits = tle.gpu.wgmma_wait(0, logits)
            tle.gpu.barrier_arrive(kfree[0])
            tle.gpu.barrier_arrive(kfree[1])
            kv_scale = tl.load(tle.gpu.local_ptr(scales.slot(meta_buf)))
            if HAS_ROPE or TOPK > 512:
                add_mask = tl.load(tle.gpu.local_ptr(mask.slot(meta_buf)))
            else:
                add_mask = tl.where(
                    kv_scale.to(tl.uint32, bitcast=True) != 0,
                    0.0,
                    -float("inf"),
                )
            key_repair |= amplification * kv_scale > QK_RECOMPUTE_THRESHOLD
            scores = (
                logits * query_scale[:, None] * kv_scale[None, :] + add_mask[None, :]
            )
            next_maximum = tl.maximum(maximum, tl.max(scores, 1))
            safe_maximum = tl.where(next_maximum == -float("inf"), 0.0, next_maximum)
            correction = tl.exp2(maximum - safe_maximum)
            probabilities = tl.exp2(scores - safe_maximum[:, None])
            denominator = denominator * correction + tl.sum(probabilities, 1)
            weighted = probabilities * kv_scale[None, :]
            probability_scale = tl.max(weighted, 1) / 448.0
            next_weight_scale = tl.maximum(
                maximum_weight_scale * correction, probability_scale
            )
            probability_scale = tl.where(probability_scale > 0, probability_scale, 1.0)
            head_repair |= (
                next_weight_scale * ACCUMULATOR_SCALE_FLOOR > probability_scale
            )
            if PREQUANTIZE_P:
                p = quantize_p_fp8_before_ready(weighted / probability_scale[:, None])
            else:
                p = weighted / probability_scale[:, None]
            beta = correction * previous_scale / probability_scale
            tle.gpu.barrier_wait(vfull[0])
            tle.gpu.barrier_wait(vfull[1])
            publish_sparse_p128_fp8(
                sp.slot(0), p, sp.slot(1), PREQUANTIZED=PREQUANTIZE_P
            )
            tl.store(tle.gpu.local_ptr(alpha.slot(0)), beta)
            tl.debug_barrier()
            tle.gpu.barrier_arrive(pfull[0])
            tle.gpu.barrier_arrive(pfull[1])
            acc0 *= beta[:, None]
            if V32_ACC_LAYOUT is not None:
                acc0 = sparse_v32_pv(sp, sv0, acc0, 0)
            else:
                for half in tl.static_range(2):
                    acc0 = tle.gpu.wgmma(
                        sp.slot(half),
                        tle_subslice(sv0.slot(half), [0, 0], [128, 64]),
                        acc0,
                        trans_b=True,
                    )
                acc0 = tle.gpu.wgmma_wait(0, acc0)
            maximum = next_maximum
            maximum_weight_scale = next_weight_scale
            previous_scale = probability_scale
            tle.gpu.barrier_arrive(vfree[0])
        if SPLITS == 1:
            logsum = tl.where(
                denominator > 0,
                (maximum + tl.log2(denominator)) * 0.6931471805599453,
                float("inf"),
            )
            denominator_inverse = tl.where(denominator > 0, 1.0 / denominator, 0.0)
            if HAS_SINK:
                sink = tl.load(Sink + heads)
                inverse = sink_normalization(denominator_inverse, sink, logsum)
            else:
                inverse = denominator_inverse
            inverse *= previous_scale
        else:
            # Keep partial values in physical units; merge applies the sink only once.
            inverse = previous_scale
        output_batch = batch if SPLITS == 1 else batch * SPLITS + tl.program_id(2)
        tl.store(tle.gpu.local_ptr(factor), inverse)
        tle.gpu.barrier_arrive(ofull[0], phaseIdx=0)
        sparse_fp8_publish_output(
            acc0,
            inverse,
            Output,
            output_batch,
            (tl.program_id(0) % (H // 64)),
            H,
            0,
            STREAMING=SPLITS == 1,
        )
        if SPLITS == 1:
            tl.store(LSE + batch * H + heads, logsum, eviction_policy="evict_first")
        else:
            stats = LSE + ((batch * SPLITS + tl.program_id(2)) * H + heads) * 2
            tl.store(stats, maximum * 0.6931471805599453)
            tl.store(stats + 1, denominator)
        needs_repair = (tl.max(key_repair.to(tl.int32), 0) != 0) | (
            tl.max(head_repair.to(tl.int32), 0) != 0
        )
        tl.store(
            RepairFlags
            + (batch * (H // 64) + (tl.program_id(0) % (H // 64))) * SPLITS
            + tl.program_id(2),
            needs_repair.to(tl.int32),
        )

    @triton.jit
    def sparse_fp8_consumer1(
        Length,
        Output,
        sk,
        sv0,
        sv1,
        sv_tail,
        sp,
        alpha,
        factor,
        kfull,
        kfree,
        vfull,
        vfree,
        pfull,
        ofull,
        H: tl.constexpr,
        TOPK: tl.constexpr,
        HAS_LENGTH: tl.constexpr,
        SPLITS: tl.constexpr,
        HAS_ROPE: tl.constexpr,
    ):
        batch = (tl.program_id(0) // (H // 64)).to(tl.int64)
        length = (
            tl.minimum(tl.maximum(tl.load(Length + batch), 0), TOPK)
            if HAS_LENGTH
            else TOPK
        )
        acc0 = tl.zeros((64, 128), tl.float32)
        acc1 = tl.zeros((64, 128), tl.float32)
        acc2 = tl.zeros((64, 128), tl.float32)
        first_block, key_blocks = sparse_fp8_split_blocks(length, SPLITS)
        split_blocks = tl.cdiv(key_blocks, 2)
        for step in range(split_blocks):
            buf = 0
            tle.gpu.barrier_wait(kfull[1])
            # Complete K64 transposes permit the next half-copy to start early.
            for outer in tl.static_range(2):
                for inner in tl.static_range(2):
                    if inner == 0:
                        source = tle_subslice(
                            sk.slot(buf),
                            [outer * 64, 0],
                            [64, 128],
                        )
                        for warp_half in tl.static_range(2):
                            sparse_fp8_transpose_values(
                                source,
                                sv0.slot(outer),
                                0,
                                warp_half * 4,
                            )
                    else:
                        for group in tl.static_range(1, 4):
                            source = tle_subslice(
                                sk.slot(buf),
                                [outer * 64, group * 128],
                                [64, 128],
                            )
                            for warp_half in tl.static_range(2):
                                if group == 3:
                                    sparse_fp8_transpose_values(
                                        source,
                                        sv_tail.slot(outer),
                                        0,
                                        warp_half * 4,
                                    )
                                else:
                                    sparse_fp8_transpose_values(
                                        source,
                                        sv1.slot(outer),
                                        (group - 1) * 128,
                                        warp_half * 4,
                                    )
                    fence_proxy_async_shared(tl.arange(0, 128))
                    if inner == 0:
                        tle.gpu.barrier_arrive(vfull[outer])
                    else:
                        tle.gpu.barrier_arrive(kfree[outer])
            if V32_ACC_LAYOUT is not None:
                tle.gpu.barrier_wait(pfull[0])
                correction = tl.load(tle.gpu.local_ptr(alpha.slot(0)))
                tle.gpu.barrier_wait(pfull[1])
                acc0 = sparse_v32_pv(sp, sv1, acc0 * correction[:, None], 0)
                acc1 = sparse_v32_pv(sp, sv1, acc1 * correction[:, None], 128)
                acc2 = sparse_v32_pv(sp, sv_tail, acc2 * correction[:, None], 0)
            else:
                for half in tl.static_range(2):
                    tle.gpu.barrier_wait(pfull[half])
                    if half == 0:
                        correction = tl.load(tle.gpu.local_ptr(alpha.slot(half)))
                        acc0 *= correction[:, None]
                        acc1 *= correction[:, None]
                        acc2 *= correction[:, None]
                    else:
                        pass
                    acc0 = tle.gpu.wgmma(
                        sp.slot(half),
                        tle_subslice(sv1.slot(half), [0, 0], [128, 64]),
                        acc0,
                        trans_b=True,
                    )
                    acc1 = tle.gpu.wgmma(
                        sp.slot(half),
                        tle_subslice(sv1.slot(half), [128, 0], [128, 64]),
                        acc1,
                        trans_b=True,
                    )
                    acc2 = tle.gpu.wgmma(
                        sp.slot(half),
                        sv_tail.slot(half),
                        acc2,
                        trans_b=True,
                    )
                    if half == 1:
                        acc0 = tle.gpu.wgmma_wait(0, acc0)
                        acc1 = tle.gpu.wgmma_wait(0, acc1)
                        acc2 = tle.gpu.wgmma_wait(0, acc2)
                    else:
                        pass
            tle.gpu.barrier_wait(vfree[0])
        tle.gpu.barrier_wait(ofull[0], phaseIdx=0)
        inverse = tl.load(tle.gpu.local_ptr(factor))
        output_batch = batch if SPLITS == 1 else batch * SPLITS + tl.program_id(2)
        sparse_fp8_publish_output(
            acc0,
            inverse,
            Output,
            output_batch,
            (tl.program_id(0) % (H // 64)),
            H,
            128,
            STREAMING=SPLITS == 1,
        )
        sparse_fp8_publish_output(
            acc1,
            inverse,
            Output,
            output_batch,
            (tl.program_id(0) % (H // 64)),
            H,
            256,
            STREAMING=SPLITS == 1,
        )

        sparse_fp8_publish_output(
            acc2,
            inverse,
            Output,
            output_batch,
            (tl.program_id(0) % (H // 64)),
            H,
            384,
            STREAMING=SPLITS == 1,
        )

    @libentry()
    @libtuner(
        configs=[
            triton.Config(
                {
                    "SMALL_REGS": 56,
                    "SMALL_WARPS": 4,
                    "LARGE_REGS": 32,
                    "LARGE_WARPS": 8,
                },
                num_warps=4,
                num_stages=1,
            )
        ],
        key=[
            "B_BUCKET",
            "H",
            "TOPK",
            "SPLITS",
            "HAS_ROPE",
            "N",
            "CAN_ASYNC_NOPE",
            "CAN_ASYNC_ROPE",
            "ALIGNED_Q",
        ],
    )
    @triton.jit
    def sparse_fp8_warp_specialized(
        Q,
        QR,
        KV,
        KR,
        QS,
        KS,
        Indices,
        Length,
        Sink,
        Output,
        LSE,
        qb: tl.constexpr,
        qh: tl.constexpr,
        qrb: tl.constexpr,
        qrh: tl.constexpr,
        kp: tl.constexpr,
        kt: tl.constexpr,
        krp: tl.constexpr,
        krt: tl.constexpr,
        qsb: tl.constexpr,
        qsh: tl.constexpr,
        ksp: tl.constexpr,
        kst: tl.constexpr,
        ib: tl.constexpr,
        ik: tl.constexpr,
        B_BUCKET: tl.constexpr,
        H: tl.constexpr,
        N: tl.constexpr,
        TOPK: tl.constexpr,
        SCALE: tl.constexpr,
        HAS_LENGTH: tl.constexpr,
        SPLITS: tl.constexpr,
        HAS_SINK: tl.constexpr,
        RepairFlags,
        SMALL_REGS: tl.constexpr,
        SMALL_WARPS: tl.constexpr,
        LARGE_REGS: tl.constexpr,
        LARGE_WARPS: tl.constexpr,
        HAS_ROPE: tl.constexpr = True,
        CAN_ASYNC_NOPE: tl.constexpr = False,
        CAN_ASYNC_ROPE: tl.constexpr = False,
        ALIGNED_Q: tl.constexpr = False,
    ):
        small_producer: tl.constexpr = B_BUCKET == 0 and not (
            HAS_ROPE and V32_ACC_LAYOUT is not None
        )
        PRODUCER_WARPS: tl.constexpr = SMALL_WARPS if small_producer else LARGE_WARPS
        PRODUCER_REGS: tl.constexpr = SMALL_REGS if small_producer else LARGE_REGS
        # H800 has 50 MiB L2; large RoPE KV sets benefit from prepacking P.
        PREQUANTIZE_P: tl.constexpr = (
            HAS_ROPE and N * (512 + 64 * 2 + 4) > 50 * 1024 * 1024
        )
        COPY_REGS: tl.constexpr = (
            40
            if PREQUANTIZE_P and PRODUCER_WARPS == 8 and PRODUCER_REGS == 32
            else PRODUCER_REGS
        )
        sq = tle.gpu.alloc([64, 512], tl.float8e4nv, scope=tle.gpu.smem)
        sr = tle.gpu.alloc([64, 64], tl.bfloat16, scope=tle.gpu.smem)
        # Paired copies overlap NoPE buffer reuse with consumer compute.
        sk = tle.gpu.alloc([1, 128, 512], tl.float8e4nv, scope=tle.gpu.smem)
        skr = tle.gpu.alloc([1, 128, 64], tl.bfloat16, scope=tle.gpu.smem)
        sv0 = tle.gpu.alloc([2, 128, 64], tl.float8e4nv, scope=tle.gpu.smem)
        sv1 = tle.gpu.alloc([2, 256, 64], tl.float8e4nv, scope=tle.gpu.smem)
        sv_tail = tle.gpu.alloc([2, 128, 64], tl.float8e4nv, scope=tle.gpu.smem)
        sp = tle.gpu.alloc([2, 64, 64], tl.float8e4nv, scope=tle.gpu.smem)
        alpha = tle.gpu.alloc(
            [2, 64], tl.float32, scope=tle.gpu.smem, nv_mma_shared_layout=False
        )
        # Metadata survives early K reuse, including compiler-rematerialized loads.
        scales = tle.gpu.alloc(
            [2, 128], tl.float32, scope=tle.gpu.smem, nv_mma_shared_layout=False
        )
        if HAS_ROPE or TOPK > 512:
            mask = tle.gpu.alloc(
                [2, 128], tl.float32, scope=tle.gpu.smem, nv_mma_shared_layout=False
            )
        else:
            # Preserve private helper arguments without unused mask storage.
            mask = scales
        CACHE_INDICES: tl.constexpr = not HAS_ROPE and SPLITS == 1 and TOPK <= 1024
        if CACHE_INDICES:
            CACHE_SLOTS: tl.constexpr = triton.next_power_of_2(max(TOPK, 128)) // 128
            cached_indices = tle.gpu.alloc(
                [CACHE_SLOTS, 128],
                tl.int32,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
            )
        else:
            cached_indices = mask
        factor = tle.gpu.alloc(
            [64], tl.float32, scope=tle.gpu.smem, nv_mma_shared_layout=False
        )
        # TLE maps these virtual IDs to physical IDs outside the WS reserved set.
        qfull = sparse_named_barriers(1, PRODUCER_WARPS * 32 + 128, 16)
        kfull = sparse_named_barriers(2, PRODUCER_WARPS * 32 + 128, 17)
        kfree = sparse_named_barriers(2, PRODUCER_WARPS * 32 + 256, 19)
        vfull = sparse_named_barriers(2, 256, 24)
        vfree = sparse_named_barriers(1, 256, 23)
        pfull = sparse_named_barriers(2, 256, 21)
        ofull = tle.gpu.alloc_barriers(1, arrive_count=1)
        tle.gpu.warp_specialize(
            [
                (
                    sparse_fp8_consumer0,
                    (
                        QS,
                        Length,
                        Sink,
                        Output,
                        LSE,
                        qsb,
                        qsh,
                        sq,
                        sr,
                        sk,
                        skr,
                        sv0,
                        sp,
                        alpha,
                        scales,
                        mask,
                        factor,
                        qfull,
                        kfull,
                        kfree,
                        vfull,
                        vfree,
                        pfull,
                        ofull,
                        H,
                        TOPK,
                        SCALE,
                        HAS_LENGTH,
                        SPLITS,
                        HAS_SINK,
                        RepairFlags,
                        HAS_ROPE,
                        PREQUANTIZE_P,
                    ),
                ),
                (
                    sparse_fp8_producer,
                    (
                        Q,
                        QR,
                        KV,
                        KR,
                        KS,
                        Indices,
                        Length,
                        qb,
                        qh,
                        qrb,
                        qrh,
                        kp,
                        kt,
                        krp,
                        krt,
                        ksp,
                        kst,
                        ib,
                        ik,
                        sq,
                        sr,
                        sk,
                        skr,
                        scales,
                        mask,
                        cached_indices,
                        qfull,
                        kfull,
                        kfree,
                        H,
                        N,
                        TOPK,
                        HAS_LENGTH,
                        SPLITS,
                        HAS_ROPE,
                        PRODUCER_WARPS,
                        CAN_ASYNC_NOPE,
                        CAN_ASYNC_ROPE,
                        ALIGNED_Q,
                    ),
                ),
                (
                    sparse_fp8_consumer1,
                    (
                        Length,
                        Output,
                        sk,
                        sv0,
                        sv1,
                        sv_tail,
                        sp,
                        alpha,
                        factor,
                        kfull,
                        kfree,
                        vfull,
                        vfree,
                        pfull,
                        ofull,
                        H,
                        TOPK,
                        HAS_LENGTH,
                        SPLITS,
                        HAS_ROPE,
                    ),
                ),
            ],
            [PRODUCER_WARPS, 4],
            [
                COPY_REGS,
                (240),
            ],
        )

    @libentry()
    @triton.jit
    def sparse_fp8_empty(Output, LSE, ROWS):
        # Fixed write-only geometry; no attention tiling or reduction is performed.
        offsets = tl.program_id(0).to(tl.int64) * 1024 + tl.arange(0, 1024)
        tl.store(Output + offsets, 0.0, offsets < ROWS.to(tl.int64) * 512)
        tl.store(LSE + offsets, float("inf"), offsets < ROWS)

    @libentry()
    @libtuner(
        configs=[
            triton.Config(
                {"BLOCK_H": 64, "BLOCK_K": 64, "REPAIR_GROUP": 256},
                num_warps=8,
                num_stages=1,
            )
        ],
        key=["H", "TOPK", "HAS_ROPE"],
    )
    @triton.jit
    def sparse_fp8_repair(
        Q,
        QRope,
        KV,
        KVRope,
        Indices,
        QScale,
        KVScale,
        Sink,
        Length,
        Output,
        LSE,
        stride_qb,
        stride_qh,
        stride_qrb,
        stride_qrh,
        stride_kvp,
        stride_kvt,
        stride_krp,
        stride_krt,
        stride_ib,
        stride_ik,
        stride_qsb,
        stride_qsh,
        stride_ksp,
        stride_kst,
        B,
        H: tl.constexpr,
        N: tl.constexpr,
        TOPK: tl.constexpr,
        SM_SCALE: tl.constexpr,
        HAS_SINK: tl.constexpr,
        HAS_LENGTH: tl.constexpr,
        RepairFlags,
        BLOCK_H: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_ROPE: tl.constexpr = True,
        REPAIR_GROUP: tl.constexpr = 256,
    ):
        # Coarsen single-split flag scan to keep empty repair <= 1 wave.
        base_batch = tl.program_id(0).to(tl.int64) * REPAIR_GROUP
        head_group = tl.program_id(1)
        batches = base_batch + tl.arange(0, REPAIR_GROUP)
        group_flags = tl.load(
            RepairFlags + batches * (H // 64) + head_group,
            batches < B,
            0,
        )
        if tl.max((group_flags != 0).to(tl.int32), 0) == 0:
            return
        for offset in range(REPAIR_GROUP):
            batch = base_batch + offset
            flag = tl.load(
                RepairFlags + batch * (H // 64) + head_group,
                batch < B,
                0,
            )
            active = (batch < B) & (flag != 0)
            if active:
                heads = head_group * BLOCK_H + tl.arange(0, BLOCK_H)
                dims = tl.arange(0, 256)
                keys = tl.arange(0, BLOCK_K)
                q_ptr = (
                    Q + batch * stride_qb + heads[:, None] * stride_qh + dims[None, :]
                )
                query0 = tl.load(q_ptr, heads[:, None] < H, 0.0)
                query1 = tl.load(q_ptr + 256, heads[:, None] < H, 0.0)
                rope_dims = tl.arange(0, 64)
                if HAS_ROPE:
                    query_rope = tl.load(
                        QRope
                        + batch * stride_qrb
                        + heads[:, None] * stride_qrh
                        + rope_dims[None, :],
                        heads[:, None] < H,
                        0,
                    )
                else:
                    pass
                query_scale = tl.load(
                    QScale + batch * stride_qsb + heads * stride_qsh, heads < H, 0
                )
                amplification = tl.max(
                    tl.abs(query_scale * (SM_SCALE * 1.4426950408889634)), 0
                )
                maximum = tl.full((BLOCK_H,), -float("inf"), tl.float32)
                denominator = tl.full((BLOCK_H,), 0, tl.float32)
                value0 = tl.full((BLOCK_H, 256), 0, tl.float32)
                value1 = tl.full((BLOCK_H, 256), 0, tl.float32)
                length = (
                    tl.minimum(tl.maximum(tl.load(Length + batch), 0), TOPK)
                    if HAS_LENGTH
                    else TOPK
                )
                for base in range(0, length, BLOCK_K):
                    positions = base + keys
                    ids = tl.load(
                        Indices + batch * stride_ib + positions * stride_ik,
                        positions < length,
                        -1,
                    )
                    valid = (positions < length) & (ids >= 0) & (ids < N)
                    ids = tl.where(valid, ids, 0).to(tl.int64)
                    pages = ids // 64
                    tokens = ids % 64
                    kv_ptr = (
                        KV
                        + pages[None, :] * stride_kvp
                        + tokens[None, :] * stride_kvt
                        + dims[:, None]
                    )
                    key0 = tl.load(kv_ptr, valid[None, :], 0.0)
                    key1 = tl.load(kv_ptr + 256, valid[None, :], 0.0)
                    kv_scale = tl.load(
                        KVScale + pages * stride_ksp + tokens * stride_kst, valid, 0
                    )
                    if amplification * tl.max(kv_scale, 0) > QK_RECOMPUTE_THRESHOLD:
                        logits = tl.zeros((BLOCK_H, BLOCK_K), tl.float32)
                        pad = tl.arange(0, 32)
                        for feature in range(512):
                            query_column = tl.load(
                                Q + batch * stride_qb + heads * stride_qh + feature,
                                heads < H,
                                0.0,
                            )
                            key_column = tl.load(
                                KV + pages * stride_kvp + tokens * stride_kvt + feature,
                                valid,
                                0.0,
                            )
                            query_feature = tl.where(
                                pad[None, :] == 0, query_column[:, None], 0.0
                            ).to(tl.float8e4nv)
                            key_feature = tl.where(
                                pad[:, None] == 0, key_column[None, :], 0.0
                            ).to(tl.float8e4nv)
                            contribution = tl.dot(
                                query_feature, key_feature, out_dtype=tl.float32
                            )
                            logits = sparse_fp8_accumulate(logits, contribution)
                    else:
                        logits = tl.dot(query0, key0, out_dtype=tl.float32)
                        logits = tl.dot(query1, key1, logits)
                    if HAS_ROPE:
                        key_rope = tl.load(
                            KVRope
                            + pages[None, :] * stride_krp
                            + tokens[None, :] * stride_krt
                            + rope_dims[:, None],
                            valid[None, :],
                            0,
                        )
                        rope_logits = tl.dot(query_rope, key_rope, out_dtype=tl.float32)
                        logits += rope_logits
                    else:
                        pass
                    logits = (
                        logits * query_scale[:, None] * kv_scale[None, :] * SM_SCALE
                    )
                    logits = tl.where(valid[None, :], logits, -float("inf"))
                    next_maximum = tl.maximum(maximum, tl.max(logits, 1))
                    safe_maximum = tl.where(
                        next_maximum == -float("inf"), 0.0, next_maximum
                    )
                    correction = tl.exp(maximum - safe_maximum)
                    probabilities = tl.exp(logits - safe_maximum[:, None])
                    denominator = denominator * correction + tl.sum(probabilities, 1)
                    # Fold token-dependent V scales into P so PV still uses FP8 operands.
                    weighted = probabilities * kv_scale[None, :]
                    probability_scale = tl.max(weighted, 1) / 448.0
                    probability_scale = tl.where(
                        probability_scale > 0, probability_scale, 1.0
                    )
                    probability_fp8 = (weighted / probability_scale[:, None]).to(
                        tl.float8e4nv
                    )
                    contribution0 = tl.dot(
                        probability_fp8, tl.trans(key0), out_dtype=tl.float32
                    )
                    contribution1 = tl.dot(
                        probability_fp8, tl.trans(key1), out_dtype=tl.float32
                    )
                    value0 = (
                        value0 * correction[:, None]
                        + contribution0 * probability_scale[:, None]
                    )
                    value1 = (
                        value1 * correction[:, None]
                        + contribution1 * probability_scale[:, None]
                    )
                    maximum = next_maximum
                logsum = tl.where(
                    denominator > 0, maximum + tl.log(denominator), float("inf")
                )
                denominator_inverse = tl.where(denominator > 0, 1.0 / denominator, 0.0)
                if HAS_SINK:
                    sink = tl.load(Sink + heads, heads < H, 0)
                    inverse = sink_normalization(denominator_inverse, sink, logsum)
                else:
                    inverse = denominator_inverse
                output_ptr = Output + (batch * H + heads[:, None]) * 512 + dims[None, :]
                tl.store(output_ptr, value0 * inverse[:, None], heads[:, None] < H)
                tl.store(
                    output_ptr + 256, value1 * inverse[:, None], heads[:, None] < H
                )
                tl.store(LSE + batch * H + heads, logsum, heads < H)

    @triton.jit
    def sparse_fp8_fast_merge(
        Q,
        QR,
        KV,
        KR,
        QS,
        KS,
        Indices,
        Length,
        Sink,
        Flags,
        Partial,
        Stats,
        Output,
        LSE,
        qb: tl.constexpr,
        qh: tl.constexpr,
        qrb: tl.constexpr,
        qrh: tl.constexpr,
        kp: tl.constexpr,
        kt: tl.constexpr,
        krp: tl.constexpr,
        krt: tl.constexpr,
        qsb: tl.constexpr,
        qsh: tl.constexpr,
        ksp: tl.constexpr,
        kst: tl.constexpr,
        ib: tl.constexpr,
        ik: tl.constexpr,
        H: tl.constexpr,
        N: tl.constexpr,
        TOPK: tl.constexpr,
        SCALE: tl.constexpr,
        SPLITS: tl.constexpr,
        HAS_LENGTH: tl.constexpr,
        HAS_SINK: tl.constexpr,
        HEAD_TILE: tl.constexpr = 4,
        HAS_ROPE: tl.constexpr = True,
    ):
        batch = tl.program_id(0).to(tl.int64)
        head_base = tl.program_id(1) * HEAD_TILE
        dims = tl.arange(0, 512)
        head_group = head_base // 64
        flag_base = Flags + (batch * (H // 64) + head_group) * SPLITS
        flag_acc = tl.full((), 0, tl.int32)
        for s in tl.static_range(SPLITS):
            flag_acc = flag_acc | tl.load(flag_base + s)
        need_repair = flag_acc != 0
        if need_repair:
            ropes = tl.arange(0, 64)
            length = (
                tl.minimum(tl.maximum(tl.load(Length + batch), 0), TOPK)
                if HAS_LENGTH
                else TOPK
            )
            for h_off in range(HEAD_TILE):
                head = head_base + h_off
                row = batch * H + head
                query = tl.load(Q + batch * qb + head * qh + dims).to(tl.float32)
                if HAS_ROPE:
                    query_rope = tl.load(QR + batch * qrb + head * qrh + ropes).to(
                        tl.float32
                    )
                else:
                    pass
                query_scale = tl.load(QS + batch * qsb + head * qsh)
                maximum = -float("inf")
                denominator = 0.0
                values = tl.zeros((512,), tl.float32)
                for position in range(length):
                    token = tl.load(Indices + batch * ib + position * ik)
                    if (token >= 0) & (token < N):
                        physical_token = token.to(tl.uint64)
                        page, slot = physical_token // 64, physical_token % 64
                        key = tl.load(KV + page * kp + slot * kt + dims).to(tl.float32)
                        if HAS_ROPE:
                            key_rope = tl.load(KR + page * krp + slot * krt + ropes).to(
                                tl.float32
                            )
                        else:
                            pass
                        key_scale = tl.load(KS + page * ksp + slot * kst)
                        if HAS_ROPE:
                            rope_score = tl.sum(query_rope * key_rope, 0)
                        else:
                            rope_score = 0.0
                        score = (
                            (tl.sum(query * key, 0) + rope_score)
                            * query_scale
                            * key_scale
                            * (SCALE * 1.4426950408889634)
                        )
                        new_maximum = tl.maximum(maximum, score)
                        safe_maximum = tl.where(
                            new_maximum == -float("inf"), 0.0, new_maximum
                        )
                        old_delta = sparse_fp8_sub(maximum, safe_maximum)
                        score_delta = sparse_fp8_sub(score, safe_maximum)
                        correction = tl.exp2(old_delta)
                        probability = tl.exp2(score_delta)
                        denominator = denominator * correction + probability
                        values = values * correction + probability * (key * key_scale)
                        maximum = new_maximum
                logsum = tl.where(
                    denominator > 0,
                    (maximum + tl.log2(denominator)) * 0.6931471805599453,
                    float("inf"),
                )
                inverse = tl.where(denominator > 0, 1.0 / denominator, 0.0)
                if HAS_SINK:
                    sink = tl.load(Sink + head)
                    inverse = sink_normalization(inverse, sink, logsum)
                tl.store(Output + row * 512 + dims, (values * inverse).to(tl.bfloat16))
                tl.store(LSE + row, logsum)
        else:
            if SPLITS == 2 and HEAD_TILE % 2 == 0:
                base_s0 = (batch * 2) * H
                base_s1 = (batch * 2 + 1) * H
                for pair in tl.static_range(HEAD_TILE // 2):
                    h0 = head_base + pair * 2
                    h1 = h0 + 1
                    st0_a = Stats + (base_s0 + h0) * 2
                    st1_a = Stats + (base_s1 + h0) * 2
                    st0_b = Stats + (base_s0 + h1) * 2
                    st1_b = Stats + (base_s1 + h1) * 2
                    m0_a = tl.load(st0_a)
                    d0_a = tl.load(st0_a + 1)
                    m1_a = tl.load(st1_a)
                    d1_a = tl.load(st1_a + 1)
                    m0_b = tl.load(st0_b)
                    d0_b = tl.load(st0_b + 1)
                    m1_b = tl.load(st1_b)
                    d1_b = tl.load(st1_b + 1)

                    p0_a = tl.load(
                        Partial + (base_s0 + h0) * 512 + dims,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    p1_a = tl.load(
                        Partial + (base_s1 + h0) * 512 + dims,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    p0_b = tl.load(
                        Partial + (base_s0 + h1) * 512 + dims,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    p1_b = tl.load(
                        Partial + (base_s1 + h1) * 512 + dims,
                        eviction_policy="evict_first",
                    ).to(tl.float32)

                    gm_a = tl.maximum(m0_a, m1_a)
                    sm_a = tl.where(gm_a == -float("inf"), 0.0, gm_a)
                    w0_a = tl.exp(m0_a - sm_a)
                    w1_a = tl.exp(m1_a - sm_a)
                    tot_a = d0_a * w0_a + d1_a * w1_a
                    lse_a = tl.where(tot_a > 0.0, gm_a + tl.log(tot_a), float("inf"))
                    denominator_inverse = tl.where(tot_a > 0.0, 1.0 / tot_a, 0.0)
                    if HAS_SINK:
                        sk_a = tl.load(Sink + h0)
                        inv_a = sink_normalization(denominator_inverse, sk_a, lse_a)
                    else:
                        inv_a = denominator_inverse
                    s0_a = w0_a * inv_a
                    s1_a = w1_a * inv_a

                    gm_b = tl.maximum(m0_b, m1_b)
                    sm_b = tl.where(gm_b == -float("inf"), 0.0, gm_b)
                    w0_b = tl.exp(m0_b - sm_b)
                    w1_b = tl.exp(m1_b - sm_b)
                    tot_b = d0_b * w0_b + d1_b * w1_b
                    lse_b = tl.where(tot_b > 0.0, gm_b + tl.log(tot_b), float("inf"))
                    denominator_inverse = tl.where(tot_b > 0.0, 1.0 / tot_b, 0.0)
                    if HAS_SINK:
                        sk_b = tl.load(Sink + h1)
                        inv_b = sink_normalization(denominator_inverse, sk_b, lse_b)
                    else:
                        inv_b = denominator_inverse
                    s0_b = w0_b * inv_b
                    s1_b = w1_b * inv_b

                    out_a = (p0_a * s0_a + p1_a * s1_a).to(tl.bfloat16)
                    out_b = (p0_b * s0_b + p1_b * s1_b).to(tl.bfloat16)
                    row_a = batch * H + h0
                    row_b = batch * H + h1
                    tl.store(
                        Output + row_a * 512 + dims,
                        out_a,
                        eviction_policy="evict_first",
                    )
                    tl.store(
                        Output + row_b * 512 + dims,
                        out_b,
                        eviction_policy="evict_first",
                    )
                    tl.store(LSE + row_a, lse_a)
                    tl.store(LSE + row_b, lse_b)
            else:
                for h_off in tl.static_range(HEAD_TILE):
                    head = head_base + h_off
                    row = batch * H + head
                    gmax = tl.full((), -float("inf"), tl.float32)
                    for s in tl.static_range(SPLITS):
                        m_s = tl.load(Stats + ((batch * SPLITS + s) * H + head) * 2)
                        gmax = tl.maximum(gmax, m_s)
                    safe_max = tl.where(gmax == -float("inf"), 0.0, gmax)
                    total = tl.full((), 0.0, tl.float32)
                    for s in tl.static_range(SPLITS):
                        st_ptr = Stats + ((batch * SPLITS + s) * H + head) * 2
                        m_s = tl.load(st_ptr)
                        d_s = tl.load(st_ptr + 1)
                        total += d_s * tl.exp(m_s - safe_max)
                    logsum = tl.where(total > 0.0, gmax + tl.log(total), float("inf"))
                    denominator_inverse = tl.where(total > 0.0, 1.0 / total, 0.0)
                    if HAS_SINK:
                        sink = tl.load(Sink + head)
                        inv = sink_normalization(denominator_inverse, sink, logsum)
                    else:
                        inv = denominator_inverse
                    acc = tl.zeros((512,), tl.float32)
                    for s in tl.static_range(SPLITS):
                        m_s = tl.load(Stats + ((batch * SPLITS + s) * H + head) * 2)
                        w_s = tl.exp(m_s - safe_max) * inv
                        p_s = tl.load(
                            Partial + ((batch * SPLITS + s) * H + head) * 512 + dims,
                            eviction_policy="evict_first",
                        ).to(tl.float32)
                        acc += p_s * w_s
                    tl.store(
                        Output + row * 512 + dims,
                        acc.to(tl.bfloat16),
                        eviction_policy="evict_first",
                    )
                    tl.store(LSE + row, logsum)

    SPARSE_LAUNCH_CACHE_LIMIT = 128
    SPARSE_LAUNCH_CACHE_LOCK = threading.Lock()

    SPARSE_LAUNCH_CACHE: dict[
        tuple, tuple[Callable[..., None], tuple[int | bool, ...]]
    ] = {}

    def launch_sparse_entry(
        entry: LibEntry,
        grid: tuple[int, ...] | Callable[[dict[str, object]], tuple[int, ...]],
        *arguments: torch.Tensor | int | float | bool | None,
        **launch_kwargs: int | bool,
    ) -> None:
        # Retain dynamic FlagTune hooks; ordinary entries tune once per exact ABI.
        if entry._has_flagtune_tuner:
            entry[grid](*arguments, **launch_kwargs)
            return
        signature = tuple(
            (
                (argument.dtype, argument.data_ptr() % entry.divisibility == 0)
                if isinstance(argument, torch.Tensor)
                else (type(argument), argument)
            )
            for argument in arguments
        )
        static_grid = None if callable(grid) else grid
        key = (
            entry,
            torch.cuda.current_device(),
            static_grid,
            signature,
            tuple(launch_kwargs.items()),
        )
        with SPARSE_LAUNCH_CACHE_LOCK:
            prepared = SPARSE_LAUNCH_CACHE.get(key)
        if prepared is None:
            kernel, constants = entry[grid](*arguments, **launch_kwargs)
            trailing = tuple(
                (
                    launch_kwargs[param.name]
                    if param.name in launch_kwargs
                    else constants[param.name]
                )
                for param in entry.jit_function.params[len(arguments) :]
            )
            if callable(grid):
                resolved_grid = grid(
                    {
                        **dict(zip(entry.arg_names, arguments)),
                        **launch_kwargs,
                        **constants,
                    }
                )
            else:
                resolved_grid = grid
            with SPARSE_LAUNCH_CACHE_LOCK:
                if len(SPARSE_LAUNCH_CACHE) >= SPARSE_LAUNCH_CACHE_LIMIT:
                    SPARSE_LAUNCH_CACHE.clear()
                # Retain launch metadata without holding input or output Tensor storage.
                SPARSE_LAUNCH_CACHE[key] = (kernel[resolved_grid], trailing)
            return
        runner, trailing = prepared
        runner(*arguments, *trailing)

    def v32_sparse_attention(
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        k_cache_lora: torch.Tensor,
        k_cache_rope: Optional[torch.Tensor],
        q_scale: torch.Tensor,
        k_scale: Optional[torch.Tensor],
        indices: torch.Tensor,
        softmax_scale: Optional[float] = None,
        attn_sink: Optional[torch.Tensor] = None,
        topk_length: Optional[torch.Tensor] = None,
        *,
        cache_tokens: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if cache_tokens is not None or k_cache_rope is None or k_scale is None:
            raise ValueError("Separate V32 pages require explicit RoPE and scales")
        if (
            q_nope.dtype != torch.float8_e4m3fn
            or k_cache_lora.dtype != torch.float8_e4m3fn
        ):
            raise TypeError("NoPE tensors must have dtype float8_e4m3fn")
        if q_rope.dtype != torch.bfloat16 or k_cache_rope.dtype != torch.bfloat16:
            raise TypeError("RoPE tensors must have dtype bfloat16")
        if q_nope.ndim != 4 or k_cache_lora.ndim != 3 or indices.ndim != 3:
            raise ValueError("q_nope, cache and indices must have ranks 4, 3 and 3")
        batch, query_length, heads, dim = q_nope.shape
        pages = k_cache_lora.shape[0]
        topk = indices.shape[-1]
        if query_length != 1 or heads not in (64, 128) or dim != 512:
            raise NotImplementedError(
                "Requires one query, 64/128 heads and 512 NoPE dimensions"
            )
        if (
            q_rope.ndim != 4
            or q_rope.shape[:3] != (batch, 1, heads)
            or q_rope.shape[-1] not in (0, 64)
        ):
            raise ValueError("q_rope must have shape [batch, 1, heads, 0 or 64]")
        rope_dim = q_rope.shape[-1]
        has_rope = rope_dim != 0
        if k_cache_lora.shape != (pages, 64, 512) or k_cache_rope.shape != (
            pages,
            64,
            rope_dim,
        ):
            raise ValueError(
                "Caches require page size 64 and the matching query RoPE dimension"
            )
        if indices.shape != (batch, 1, topk) or indices.dtype != torch.int32:
            raise ValueError("indices must be int32 [batch, 1, topk]")
        if q_scale.dtype != torch.float32 or k_scale.dtype != torch.float32:
            raise TypeError("q_scale and k_scale must have dtype float32")
        if q_scale.shape != (batch, 1, heads, 1) or k_scale.shape != (pages, 64, 1):
            raise ValueError(
                "Scale shapes must be [batch, 1, heads, 1] and [pages, 64, 1]"
            )
        for tensor in (q_nope, q_rope, k_cache_lora, k_cache_rope):
            if tensor.stride(-1) != 1:
                raise ValueError(
                    "NoPE and RoPE must be contiguous in the last dimension"
                )
        for tensor in (
            q_rope,
            k_cache_lora,
            k_cache_rope,
            indices,
            q_scale,
            k_scale,
            attn_sink,
            topk_length,
        ):
            if tensor is not None and tensor.device != q_nope.device:
                raise ValueError("All tensors must be on the same CUDA device")
        if attn_sink is not None and (
            attn_sink.shape != (heads,)
            or attn_sink.dtype != torch.float32
            or not attn_sink.is_contiguous()
        ):
            raise ValueError("attn_sink must be contiguous float32 [heads]")
        if topk_length is not None and (
            topk_length.shape != (batch,)
            or topk_length.dtype != torch.int32
            or not topk_length.is_contiguous()
        ):
            raise ValueError("topk_length must be contiguous int32 [batch]")
        output = torch.empty(
            (batch, 1, heads, 512), device=q_nope.device, dtype=torch.bfloat16
        )
        lse = torch.empty((batch, heads, 1), device=q_nope.device, dtype=torch.float32)
        if batch == 0:
            return output, lse
        if pages == 0 or topk == 0:
            rows = batch * heads
            sparse_fp8_empty[(triton.cdiv(rows * 512, 1024),)](
                output, lse, rows, num_warps=4
            )
            return output, lse
        softmax_scale = (
            (512 + rope_dim) ** -0.5 if softmax_scale is None else float(softmax_scale)
        )
        num_sms = get_num_sms(q_nope.device)
        head_groups = batch * (heads // 64)
        desired_splits = max(1, num_sms // head_groups)
        keys_per_split = 64 if batch <= 16 else 256
        max_splits = min(desired_splits, 32, max(1, topk // keys_per_split))
        splits = 1 << (max_splits.bit_length() - 1)
        # Bound FP8 tensor-core accumulation; split outputs are merged in FP32.
        max_accumulation_keys = 4096
        splits = max(
            splits, triton.next_power_of_2(triton.cdiv(topk, max_accumulation_keys))
        )
        flag_heads = heads // 64
        repair_flags = torch.empty(
            (batch, flag_heads, splits), device=q_nope.device, dtype=torch.int32
        )
        if splits > 1:
            partial = torch.empty(
                (batch, splits, heads, 512),
                device=q_nope.device,
                dtype=torch.bfloat16,
            )
            stats = torch.empty(
                (batch, splits, heads, 2), device=q_nope.device, dtype=torch.float32
            )
        else:
            partial, stats = output, lse
        common_tensors = (
            q_nope,
            q_rope,
            k_cache_lora,
            k_cache_rope,
            q_scale,
            k_scale,
            indices,
            indices if topk_length is None else topk_length,
            q_scale if attn_sink is None else attn_sink,
        )
        common_strides = (
            q_nope.stride(0),
            q_nope.stride(2),
            q_rope.stride(0),
            q_rope.stride(2),
            k_cache_lora.stride(0),
            k_cache_lora.stride(1),
            k_cache_rope.stride(0),
            k_cache_rope.stride(1),
            q_scale.stride(0),
            q_scale.stride(2),
            k_scale.stride(0),
            k_scale.stride(1),
            indices.stride(0),
            indices.stride(2),
        )
        b_bucket = 0 if head_groups * splits <= 128 else 1
        launch_sparse_entry(
            sparse_fp8_warp_specialized,
            (batch * (heads // 64), 1, splits),
            *common_tensors,
            partial,
            stats,
            *common_strides,
            b_bucket,
            heads,
            pages * 64,
            topk,
            softmax_scale,
            topk_length is not None,
            splits,
            attn_sink is not None,
            repair_flags,
            HAS_ROPE=has_rope,
            ALIGNED_Q=(
                q_nope.data_ptr() % 16 == 0
                and q_nope.stride(0) % 16 == 0
                and q_nope.stride(2) % 16 == 0
                and (
                    not has_rope
                    or (
                        q_rope.data_ptr() % 16 == 0
                        and q_rope.stride(0) % 8 == 0
                        and q_rope.stride(2) % 8 == 0
                    )
                )
            ),
            CAN_ASYNC_ROPE=(
                has_rope
                and k_cache_rope.data_ptr() % 16 == 0
                and (k_cache_rope.stride(0) * 2) % 16 == 0
                and (k_cache_rope.stride(1) * 2) % 16 == 0
            ),
            CAN_ASYNC_NOPE=(
                k_cache_lora.data_ptr() % 16 == 0
                and k_cache_lora.stride(0) % 16 == 0
                and k_cache_lora.stride(1) % 16 == 0
            ),
        )
        if splits == 1:
            launch_sparse_entry(
                sparse_fp8_repair,
                lambda meta: (
                    triton.cdiv(batch, meta["REPAIR_GROUP"]),
                    triton.cdiv(heads, meta["BLOCK_H"]),
                    1,
                ),
                q_nope,
                q_rope,
                k_cache_lora,
                k_cache_rope,
                indices,
                q_scale,
                k_scale,
                attn_sink,
                topk_length,
                output,
                lse,
                *common_strides[:8],
                *common_strides[12:],
                *common_strides[8:12],
                batch,
                heads,
                pages * 64,
                topk,
                softmax_scale,
                attn_sink is not None,
                topk_length is not None,
                repair_flags,
                HAS_ROPE=has_rope,
            )
        else:
            head_tile = 2 if splits == 2 else 4
            sparse_fp8_fast_merge[(batch, heads // head_tile)](
                *common_tensors,
                repair_flags,
                partial,
                stats,
                output,
                lse,
                *common_strides,
                heads,
                pages * 64,
                topk,
                softmax_scale,
                splits,
                topk_length is not None,
                attn_sink is not None,
                HEAD_TILE=head_tile,
                HAS_ROPE=has_rope,
                num_warps=2,
            )
        return output, lse
