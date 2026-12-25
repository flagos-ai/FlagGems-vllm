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

import torch

from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import HAS_TLE

if not HAS_TLE:
    model1_attention = None
else:
    import triton
    import triton.experimental.tle.language as tle
    import triton.language as tl

    from flaggems_vllm.ops.flash_mla import _get_num_sms as get_num_sms
    from flaggems_vllm.ops.flash_mla_sparse_fwd_w8a8_model1_pair import (
        model1_key_pair,
        ptx_encode_e8m0_scale,
        ptx_exponent_minmax,
        ptx_rescale_factor,
        repair_heads,
        rescale_fp8_registers,
    )
    from flaggems_vllm.ops.flash_mla_sparse_fwd_w8a8_v32 import (
        ACCUMULATOR_SCALE_FLOOR,
        QK_RECOMPUTE_THRESHOLD,
        sparse_fp8_publish_output,
        sparse_fp8_transpose_values,
        sparse_named_barriers,
        tle_subslice,
        v32_sparse_attention,
    )
    from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import (
        fence_proxy_async_shared,
        publish_p_fp8_sw64_coupled_stmatrix,
    )

    @triton.jit
    def split_block_range(split, NUM_BLOCKS, SPLITS: tl.constexpr):
        if SPLITS == 1:
            return 0, NUM_BLOCKS
        base = NUM_BLOCKS // SPLITS
        rem = NUM_BLOCKS - base * SPLITS
        first = split * base + tl.minimum(split, rem)
        count = base + tl.where(split < rem, 1, 0)
        return first, count

    @triton.jit
    def model1_block_info(
        block,
        split,
        BLOCKS: tl.constexpr,
        S: tl.constexpr,
        PREFIX: tl.constexpr,
        TAIL: tl.constexpr,
        TAIL_SPLITS: tl.constexpr,
    ):
        if TAIL_SPLITS:
            # Only the final, underfilled SM wave shares each query across CTAs.
            index = tl.maximum(block - PREFIX, 0)
            start, count = split_block_range(index % TAIL_SPLITS, BLOCKS, TAIL_SPLITS)
            tail = block >= PREFIX
            return (
                tl.where(tail, PREFIX + index // TAIL_SPLITS, block),
                tl.where(tail, block + TAIL, block),
                tl.where(tail, start, 0),
                tl.where(tail, count, BLOCKS),
            )
        else:
            start, count = split_block_range(split, BLOCKS, S)
            return block, block * S + split, start, count

    @triton.jit
    def scaled_bytes(quantized, ratios, R: tl.constexpr):
        factors = tl.broadcast_to(ratios[:, :, None], (R, 8, 64)).reshape(R, 512)
        return (quantized.to(tl.float32) * factors).to(tl.float8e4nv)

    @triton.jit
    def normalize_query(Q, QS, Norm, Magnitude, H: tl.constexpr):
        b, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
        rows = b * H + tile * 4 + tl.arange(0, 4)
        g, d = tl.arange(0, 8), tl.arange(0, 512)
        scales = tl.load(QS + rows[:, None] * 7 + g[None, :], g[None, :] < 7, 0.0)
        mx = tl.max(scales, 1)
        mn = tl.min(tl.where(scales > 0.0, scales, float("inf")), 1)
        q = tl.load(Q + rows[:, None] * 448 + d[None, :], d[None, :] < 448, 0.0)
        qnorm = scaled_bytes(q, scales / tl.where(mx > 0.0, mx, 1.0)[:, None], 4)
        tl.store(Norm + rows[:, None] * 448 + d[None, :], qnorm, d[None, :] < 448)
        tl.store(Magnitude + rows, tl.where(mx > 4.0 * mn, -mx, mx))

    @triton.constexpr_function
    def gather_asm(block, page_stride, panel_rows, warps, prefetched):
        # A subgroup of two or four lanes owns one selected row. Every lane keeps
        # that row's address and exponent word through both copying and rescaling.
        rows = block // warps
        lanes = 32 // rows
        asm = f"""
    {{
    .reg .pred ok, first, diff, any_diff, more, lower, wide, skip;
    .reg .b32 tid,lane,warp,row,chunk,pos,id,page,slot,e0,e1,hi,lo,ex,sz,flag;
    .reg .b32 off,sw,kbase,rbase,kdst,rdst,sdst,tmp,u,group,word,shift,delta,fac;
    .reg .b32 a,b,c,d;
    .reg .b16 xlo,xhi;
    .reg .b64 address,ptr,src,pg;
    mov.u32 tid,%tid.x;
    and.b32 tid,tid,{warps * 32 - 1};
    shr.u32 warp,tid,5;
    and.b32 lane,tid,31;
    shr.u32 row,lane,{lanes.bit_length() - 1};
    mad.lo.u32 row,warp,{rows},row;
    and.b32 chunk,lane,{lanes - 1};
    add.u32 pos,$8,row;
    setp.lt.u32 ok,pos,$9;
    mov.u32 id,-1;
    """
        if prefetched:
            asm += "mad.lo.u32 tmp,pos,4,$10; @ok ld.shared.s32 id,[tmp];\n"
        else:
            asm += "mul.wide.u32 address,pos,4; add.u64 ptr,$3,address; @ok ld.global.L1::evict_first.s32 id,[ptr];\n"
        asm += f"""
    setp.lt.u32 ok,id,$7;
    @!ok mov.u32 id,0;
    shr.u32 page,id,6;
    and.b32 slot,id,63;
    mul.wide.u32 address,page,{page_stride};
    add.u64 pg,$2,address;
    """
        if prefetched:
            asm += "mad.lo.u32 tmp,pos,8,$11; mov.b32 e0,0; mov.b32 e1,0; @ok ld.shared.v2.b32 {e0,e1},[tmp];\n"
        else:
            asm += "mul.wide.u32 address,slot,8; add.u64 ptr,pg,address; ld.global.v2.b32 {e0,e1},[ptr+36864];\n"
        asm += """
    mul.wide.u32 address,slot,576;
    add.u64 src,pg,address;
    shl.b32 off,chunk,4;
    cvt.u64.u32 address,off;
    add.u64 src,src,address;
    selp.u32 sz,16,0,ok;
    and.b32 sw,row,7;
    shl.b32 sw,sw,4;
    xor.b32 off,off,sw;
    mad.lo.u32 tmp,row,128,$4;
    add.u32 kbase,tmp,off;
    mad.lo.u32 tmp,row,128,$5;
    add.u32 rbase,tmp,off;
    """
        copies = []
        for g in range(9):
            group_copy = ""
            for seg in range(4 // lanes):
                column_offset = (g % 2) * 64 + seg * lanes * 16
                adr = g * 64 + seg * lanes * 16
                if g < 7:
                    group_copy += f"xor.b32 kdst,kbase,{column_offset};\n"
                    group_copy += f"cp.async.cg.shared.global [kdst+{(g // 2) * panel_rows * 128}],[src+{adr}],16,sz;\n"
                else:
                    column_offset = (g - 7) * 64 + seg * lanes * 16
                    group_copy += (
                        f"xor.b32 rdst,rbase,{column_offset};\n"
                        f"cp.async.cg.shared.global [rdst],[src+{adr}],16,sz;\n"
                    )
            copies.append(group_copy)
        metadata = ""
        if prefetched:
            metadata += "shr.u32 hi,e1,24;\n"
        else:
            metadata += ptx_exponent_minmax("e0", "e1", "lo", "hi", "ex")
        metadata += ptx_encode_e8m0_scale("hi", "ok", "tmp")
        metadata += """
    setp.eq.u32 first,chunk,0;
    mad.lo.u32 sdst,row,4,$6;
    @first st.shared.b32 [sdst],tmp;
    """
        if prefetched:
            metadata += (
                "mov.u32 flag,0; mul.lo.u32 word,hi,0x01010101; setp.ne.u32 diff,e0,word; "
                "setp.ne.or.u32 diff,e1,word,diff; and.pred diff,diff,ok;\n"
            )
        else:
            metadata += (
                "sub.u32 delta,hi,lo; setp.gt.and.u32 wide,delta,2,ok; "
                "selp.u32 flag,1,0,wide; setp.ne.and.u32 diff,delta,0,ok;\n"
            )
        asm += "".join(copies) + "cp.async.commit_group;\n" + metadata
        asm += """
    vote.sync.any.pred any_diff,diff,0xffffffff;
    cp.async.wait_group 0;
    @!any_diff bra DONE;
    mov.u32 group,0;
    RESCALE:
    setp.lt.u32 lower,group,4;
    selp.u32 word,e0,e1,lower;
    and.b32 shift,group,3;
    shl.b32 shift,shift,3;
    bfe.u32 ex,word,shift,8;
    setp.eq.u32 skip,hi,ex;
    @skip bra NEXT;
    sub.u32 delta,hi,ex;
    """
        asm += ptx_rescale_factor("delta", "fac")
        asm += """
    and.b32 tmp,group,1;
    shl.b32 tmp,tmp,6;
    xor.b32 kdst,kbase,tmp;
    shr.u32 tmp,group,1;
    """
        asm += f"mad.lo.u32 kdst,tmp,{panel_rows * 128},kdst;\n"
        for seg in range(4 // lanes):
            asm += f"xor.b32 rdst,kdst,{seg * lanes * 16};\nld.shared.v4.b32 {{a,b,c,d}},[rdst];\n"
            asm += rescale_fp8_registers()
            asm += "st.shared.v4.b32 [rdst],{a,b,c,d};\n"
        return (
            asm
            + """
    NEXT:
    add.u32 group,group,1;
    setp.lt.u32 more,group,7;
    @more bra RESCALE;
    DONE:
    mov.b32 $0,flag;
    }
    """
        )

    @triton.jit
    def gather_tile(
        K,
        Idx,
        sk,
        skr,
        ks,
        b,
        first_pos,
        N,
        T: tl.constexpr,
        BK: tl.constexpr,
        STRIDE: tl.constexpr,
        id_address,
        exponent_address,
        PREFETCHED: tl.constexpr,
    ):
        return tl.inline_asm_elementwise(
            gather_asm(BK, STRIDE, BK, 8, PREFETCHED),
            "=r,r,l,l,r,r,r,r,r,r,r,r",
            [
                tl.arange(0, 256),
                K.to(tl.uint64),
                (Idx + b.to(tl.int64) * T).to(tl.uint64),
                tle.gpu.local_ptr(sk, (0, 0)).to(tl.uint64).to(tl.uint32),
                tle.gpu.local_ptr(skr, (0, 0)).to(tl.uint64).to(tl.uint32),
                tle.gpu.local_ptr(ks, (0,)).to(tl.uint64).to(tl.uint32),
                N,
                first_pos,
                tl.full((), T, tl.uint32),
                id_address,
                exponent_address,
            ],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def producer(
        K,
        Idx,
        Flags,
        RepairState,
        sk,
        skr,
        ks,
        kfull,
        kfree,
        N,
        T: tl.constexpr,
        STRIDE: tl.constexpr,
        S: tl.constexpr,
        BK: tl.constexpr,
        BUFS: tl.constexpr,
        RING: tl.constexpr,
        PREFIX: tl.constexpr,
        TAIL: tl.constexpr,
        TAIL_SPLITS: tl.constexpr,
    ):
        b, _, first, count = model1_block_info(
            tl.program_id(0).to(tl.int64),
            tl.program_id(2),
            tl.cdiv(T, BK),
            S,
            PREFIX,
            TAIL,
            TAIL_SPLITS,
        )
        # Resolve the two dependent global reads for all short-list tiles up front.
        PREFETCHED: tl.constexpr = T > 128 and T <= 640 and BK == 64 and S == 1
        if PREFETCHED:
            width: tl.constexpr = triton.next_power_of_2(T)
            saved_ids = tle.gpu.alloc(
                [width], tl.int32, scope=tle.gpu.smem, nv_mma_shared_layout=False
            )
            saved_words = tle.gpu.alloc(
                [width], tl.int64, scope=tle.gpu.smem, nv_mma_shared_layout=False
            )
            pos = tl.arange(0, width)
            token = tl.load(
                Idx + b.to(tl.int64) * T + pos,
                (pos < T) & (pos >= first * BK) & (pos < (first + count) * BK),
                -1,
            )
            valid_token = (token >= 0) & (token < N)
            selected = tl.where(valid_token, token, 0)
            page = (selected // 64).to(tl.int64) * STRIDE
            word = tl.load(
                K.to(tl.pointer_type(tl.int64)) + page // 8 + 4608 + selected % 64,
                valid_token,
                0,
            )
            maximum = (word & 255).to(tl.uint32)
            minimum = maximum
            for group in tl.static_range(1, 7):
                exponent = ((word >> (8 * group)) & 255).to(tl.uint32)
                maximum = tl.maximum(maximum, exponent)
                minimum = tl.minimum(minimum, exponent)
            repair = tl.max((valid_token & (maximum - minimum > 2)).to(tl.int32), 0)
            packed_word = (word.to(tl.uint64) & 0x00FFFFFFFFFFFFFF) | (
                maximum.to(tl.uint64) << 56
            )
            tl.store(tle.gpu.local_ptr(saved_ids), token)
            tl.store(
                tle.gpu.local_ptr(saved_words), packed_word.to(tl.int64, bitcast=True)
            )
            tl.debug_barrier()
            id_address = tle.gpu.local_ptr(saved_ids, (0,)).to(tl.uint64).to(tl.uint32)
            exponent_address = (
                tle.gpu.local_ptr(saved_words, (0,)).to(tl.uint64).to(tl.uint32)
            )
        else:
            repair = tl.full((), 0, tl.int32)
            id_address = 0
            exponent_address = 0
        tl.static_assert(BUFS == 2)
        for step in range(count):
            buf, cycle = step % BUFS, step // BUFS
            tle.gpu.barrier_wait(kfree[buf], phaseIdx=cycle)
            flag = gather_tile(
                K,
                Idx,
                sk.slot(buf),
                skr.slot(step % RING),
                ks.slot(step % RING),
                b,
                (first + step) * BK,
                N,
                T,
                BK,
                STRIDE,
                id_address,
                exponent_address,
                PREFETCHED,
            )
            if not PREFETCHED:
                # When PREFETCHED is true, repair is already reduced up front and
                # gather_tile always returns 0; skipping avoids redundant barriers
                # and prevents reduction scratch from aliasing saved_words.
                repair |= tl.max(flag, 0).to(tl.int32)
            fence_proxy_async_shared(tl.arange(0, 256))
            tl.debug_barrier()
            tle.gpu.barrier_arrive(kfull[buf], phaseIdx=cycle)
        tl.atomic_or(Flags + b, 1, mask=repair != 0, sem="relaxed")
        tl.atomic_or(RepairState, 1, mask=repair != 0, sem="relaxed")

    @triton.jit
    def leader(
        Output,
        L,
        Flags,
        RepairState,
        sq,
        sr,
        qs,
        sk,
        skr,
        ks,
        sv64,
        sp,
        alpha,
        factor,
        qfull,
        kfull,
        kfree,
        pfull,
        vfull,
        ofull,
        SCALE: tl.constexpr,
        T: tl.constexpr,
        H: tl.constexpr,
        S: tl.constexpr,
        BK: tl.constexpr,
        BUFS: tl.constexpr,
        RING: tl.constexpr,
        PREFIX: tl.constexpr,
        TAIL: tl.constexpr,
        TAIL_SPLITS: tl.constexpr,
    ):
        tl.static_assert(BUFS == 2)
        tl.static_assert(BK == 64)
        hb = tl.program_id(1)
        b, output_row, _, count = model1_block_info(
            tl.program_id(0).to(tl.int64),
            tl.program_id(2),
            tl.cdiv(T, BK),
            S,
            PREFIX,
            TAIL,
            TAIL_SPLITS,
        )
        rows = (output_row) * H + hb * 64 + tl.arange(0, 64)
        maximum = tl.full((64,), -float("inf"), tl.float32)
        denom = tl.full((64,), 0.0, tl.float32)
        prev = tl.full((64,), 1.0, tl.float32)
        max_weight_scale = tl.full((64,), 0.0, tl.float32)
        head_repair = tl.full((64,), False, tl.int1)
        key_repair = tl.full((), False, tl.int1)
        acc = tl.full((64, 64), 0.0, tl.float32)
        tail = tl.full((64, 64), 0.0, tl.float32)
        tle.gpu.barrier_wait(qfull[0])
        qscale = tl.load(tle.gpu.local_ptr(qs))
        amplification = tl.max(qscale, 0) * tl.abs(SCALE * 1.4426950408889634)
        for step in range(count):
            buf, cycle = step % BUFS, step // BUFS
            tle.gpu.barrier_wait(kfull[buf], phaseIdx=cycle)
            logits = tle.gpu.wgmma(
                tle_subslice(sq, [0, 0], [64, 256]),
                tle_subslice(sk.slot(buf), [0, 0], [BK, 256]),
                out_dtype=tl.float32,
                trans_b=True,
            )
            logits = tle.gpu.wgmma(
                tle_subslice(sq, [0, 256], [64, 128]),
                tle_subslice(sk.slot(buf), [0, 256], [BK, 128]),
                logits,
                trans_b=True,
            )
            logits = tle.gpu.wgmma(
                tle_subslice(sq, [0, 384], [64, 64]),
                tle_subslice(sk.slot(buf), [0, 384], [BK, 64]),
                logits,
                trans_b=True,
            )
            rope = tle.gpu.wgmma(
                sr, skr.slot(step % RING), out_dtype=tl.float32, trans_b=True
            )
            logits = tle.gpu.wgmma_wait(0, logits)
            rope = tle.gpu.wgmma_wait(0, rope)
            sc = tl.load(tle.gpu.local_ptr(ks.slot(step % RING)))
            tle.gpu.barrier_arrive(kfree[buf], phaseIdx=cycle)
            key_repair |= (
                amplification * tl.max(tl.maximum(sc, 0.0), 0) > QK_RECOMPUTE_THRESHOLD
            )
            scores = tl.where(
                sc[None, :] >= 0.0,
                (logits * qscale[:, None] * sc[None, :] + rope)
                * (SCALE * 1.4426950408889634),
                -float("inf"),
            )
            maximum_new = tl.maximum(maximum, tl.max(scores, 1))
            safe = tl.where(maximum_new == -float("inf"), 0.0, maximum_new)
            corr = tl.exp2(maximum - safe)
            p = tl.exp2(scores - safe[:, None])
            denom = denom * corr + tl.sum(p, 1)
            maximum = maximum_new
            weighted = p * tl.maximum(sc, 0.0)[None, :]
            w_raw = tl.max(weighted, 1) / 448.0
            max_weight_scale = tl.maximum(max_weight_scale * corr, w_raw)
            w = tl.where(w_raw > 0.0, w_raw, 1.0)
            head_repair |= max_weight_scale * ACCUMULATOR_SCALE_FLOOR > w
            normalized = weighted / w[:, None]
            beta = prev * corr / w
            prev = w
            publish_p_fp8_sw64_coupled_stmatrix(sp.slot(buf), normalized)
            tl.store(tle.gpu.local_ptr(alpha.slot(buf)), beta)
            tle.gpu.barrier_arrive(pfull[0])
            tail = tle.gpu.wgmma(
                p.to(tl.bfloat16), skr.slot(step % RING), tail * corr[:, None]
            )
            tle.gpu.barrier_wait(vfull[0])
            acc *= beta[:, None]
            acc = tle.gpu.wgmma(
                sp.slot(buf),
                sv64.slot(buf),
                acc,
                trans_b=True,
            )
            acc = tle.gpu.wgmma_wait(0, acc)
            tail = tle.gpu.wgmma_wait(0, tail)
        leader_repair = key_repair.to(tl.int32) | tl.max(head_repair.to(tl.int32), 0)
        tl.atomic_or(Flags + b, 1, mask=leader_repair != 0, sem="relaxed")
        tl.atomic_or(RepairState, 1, mask=leader_repair != 0, sem="relaxed")
        inv = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        f = inv * prev
        tl.store(tle.gpu.local_ptr(factor), f)
        tle.gpu.barrier_arrive(ofull[0])
        d = tl.arange(0, 64)
        cols = (d // 16) * 16 + (d % 8) * 2 + (d % 16) // 8
        tl.store(
            Output + rows[:, None] * 512 + 384 + cols[None, :],
            acc * f[:, None],
            cache_modifier=".cs" if S == 1 else "",
        )
        tl.store(
            Output + rows[:, None] * 512 + 448 + tl.arange(0, 64)[None, :],
            tail * inv[:, None],
            cache_modifier=".cs" if S == 1 else "",
        )
        tl.store(
            L + rows,
            tl.where(
                denom > 0.0,
                maximum * 0.6931471805599453 + tl.log(denom),
                float("inf") if S == 1 else -float("inf"),
            ),
        )

    @triton.jit
    def follower(
        Q,
        QR,
        QS,
        Flags,
        RepairState,
        sq,
        sr,
        qs,
        qfull,
        Output,
        sk,
        sv,
        sv128,
        sv64,
        sp,
        alpha,
        factor,
        kfull,
        kfree,
        pfull,
        vfull,
        ofull,
        T: tl.constexpr,
        H: tl.constexpr,
        S: tl.constexpr,
        BK: tl.constexpr,
        BUFS: tl.constexpr,
        PREFIX: tl.constexpr,
        TAIL: tl.constexpr,
        TAIL_SPLITS: tl.constexpr,
    ):
        tl.static_assert(BUFS == 2)
        tl.static_assert(BK == 64)
        hb = tl.program_id(1)
        b, output_row, _, count = model1_block_info(
            tl.program_id(0).to(tl.int64),
            tl.program_id(2),
            tl.cdiv(T, BK),
            S,
            PREFIX,
            TAIL,
            TAIL_SPLITS,
        )
        h = (b * H + tl.program_id(1) * 64) + tl.arange(0, 64)
        d = tl.arange(0, 512)
        if S > 1 and T > 640:
            signed_scale = tl.load(QS + h)
            mx = tl.abs(signed_scale)
            qrepair = tl.max((signed_scale < 0.0).to(tl.int32), 0)
            tl.store(
                tle.gpu.local_ptr(sq),
                tl.load(
                    Q + h[:, None] * 448 + d[None, :],
                    d[None, :] < 448,
                    0.0,
                    eviction_policy="evict_first",
                ),
            )
        else:
            g = tl.arange(0, 8)
            scales = tl.load(QS + h[:, None] * 7 + g[None, :], g[None, :] < 7, 0.0)
            mx = tl.max(scales, 1)
            mn = tl.min(tl.where(scales > 0.0, scales, float("inf")), 1)
            qrepair = tl.max((mx > 4.0 * mn).to(tl.int32), 0)
            cols128 = tl.arange(0, 128)
            inv = 1.0 / tl.where(mx > 0.0, mx, 1.0)
            for pair in tl.static_range(4):
                dims = pair * 128 + cols128
                qpart = tl.load(
                    Q + h[:, None] * 448 + dims[None, :],
                    dims[None, :] < 448,
                    0.0,
                    eviction_policy="evict_first",
                )
                qleft = tl.load(QS + h * 7 + 2 * pair) * inv
                if pair < 3:
                    qright = tl.load(QS + h * 7 + 2 * pair + 1) * inv
                else:
                    qright = 0.0
                ratio = tl.where(cols128[None, :] < 64, qleft[:, None], qright[:, None])
                qnorm = (qpart.to(tl.float32) * ratio).to(tl.float8e4nv)
                tl.store(
                    tle.gpu.local_ptr(tle_subslice(sq, [0, pair * 128], [64, 128])),
                    qnorm,
                )
        tl.store(tle.gpu.local_ptr(qs), mx)
        tl.store(
            tle.gpu.local_ptr(sr),
            tl.load(
                QR + h[:, None] * 64 + tl.arange(0, 64)[None, :],
                eviction_policy="evict_first",
            ),
        )
        tle.gpu.barrier_arrive(qfull[0])
        tl.atomic_or(Flags + b, 1, mask=qrepair != 0, sem="relaxed")
        tl.atomic_or(RepairState, 1, mask=qrepair != 0, sem="relaxed")
        a1 = tl.full((64, 128), 0.0, tl.float32)
        a = tl.full((64, 128), 0.0, tl.float32)
        c = tl.full((64, 128), 0.0, tl.float32)
        for step in range(count):
            buf, cycle = step % BUFS, step // BUFS
            tle.gpu.barrier_wait(kfull[buf], phaseIdx=cycle)
            for group in tl.static_range(4):
                src = tle_subslice(sk.slot(buf), [0, group * 128], [64, 128])
                for warp_half in tl.static_range(1 if group == 3 else 2):
                    sparse_fp8_transpose_values(
                        src,
                        (sv if group < 2 else sv128 if group == 2 else sv64).slot(buf),
                        group * 128 if group < 2 else 0,
                        warp_half * 4,
                    )
            fence_proxy_async_shared(tl.arange(0, 128))
            # Synchronize all follower warps' inline-PTX ldmatrix reads before thread 0 arrives on kfree.
            tl.debug_barrier()
            tle.gpu.barrier_arrive(vfull[0])
            tle.gpu.barrier_arrive(kfree[buf], phaseIdx=cycle)
            tle.gpu.barrier_wait(pfull[0])
            beta = tl.load(tle.gpu.local_ptr(alpha.slot(buf)))
            a *= beta[:, None]
            a1 *= beta[:, None]
            c *= beta[:, None]
            a = tle.gpu.wgmma(
                sp.slot(buf),
                tle_subslice(sv.slot(buf), [0, 0], [128, 64]),
                a,
                trans_b=True,
            )
            a1 = tle.gpu.wgmma(
                sp.slot(buf),
                tle_subslice(sv.slot(buf), [128, 0], [128, 64]),
                a1,
                trans_b=True,
            )
            c = tle.gpu.wgmma(
                sp.slot(buf),
                sv128.slot(buf),
                c,
                trans_b=True,
            )
            a1 = tle.gpu.wgmma_wait(0, a1)
            a = tle.gpu.wgmma_wait(0, a)
            c = tle.gpu.wgmma_wait(0, c)
        tle.gpu.barrier_wait(ofull[0])
        f = tl.load(tle.gpu.local_ptr(factor))
        sparse_fp8_publish_output(a, f, Output, output_row, hb, H, 0, S == 1)
        sparse_fp8_publish_output(a1, f, Output, output_row, hb, H, 128, S == 1)
        sparse_fp8_publish_output(c, f, Output, output_row, hb, H, 256, S == 1)

    @triton.jit
    def model1_fp8(
        Q,
        QR,
        QS,
        E,
        Idx,
        Output,
        L,
        Flags,
        RepairState,
        N,
        T: tl.constexpr,
        H: tl.constexpr,
        STRIDE: tl.constexpr,
        SCALE: tl.constexpr,
        S: tl.constexpr,
        BK: tl.constexpr,
        BUFS: tl.constexpr,
        PREFIX: tl.constexpr,
        TAIL: tl.constexpr,
        TAIL_SPLITS: tl.constexpr,
    ):
        K = E.to(tl.pointer_type(tl.float8e4nv))
        sq = tle.gpu.alloc([64, 512], tl.float8e4nv, scope=tle.gpu.smem)
        sr = tle.gpu.alloc([64, 64], tl.bfloat16, scope=tle.gpu.smem)
        qs = tle.gpu.alloc(
            [64], tl.float32, scope=tle.gpu.smem, nv_mma_shared_layout=False
        )
        sk = tle.gpu.alloc([BUFS, BK, 512], tl.float8e4nv, scope=tle.gpu.smem)
        RING: tl.constexpr = 4 if BUFS == 2 else BUFS
        skr = tle.gpu.alloc([RING, BK, 64], tl.bfloat16, scope=tle.gpu.smem)
        # Keep RING scale slots (matching skr) because LLVM/Triton can
        # rematerialize ks loads in leader after kfree[buf] is released.
        ks = tle.gpu.alloc(
            [RING, BK], tl.float32, scope=tle.gpu.smem, nv_mma_shared_layout=False
        )
        sv = tle.gpu.alloc(
            [BUFS * (BK // 64), 256, 64], tl.float8e4nv, scope=tle.gpu.smem
        )
        sv128 = tle.gpu.alloc(
            [BUFS * (BK // 64), 128, 64], tl.float8e4nv, scope=tle.gpu.smem
        )
        sv64 = tle.gpu.alloc(
            [BUFS * (BK // 64), 64, 64], tl.float8e4nv, scope=tle.gpu.smem
        )
        sp = tle.gpu.alloc(
            [BUFS * (BK // 64), 64, 64], tl.float8e4nv, scope=tle.gpu.smem
        )
        alpha = tle.gpu.alloc(
            [BUFS, 64], tl.float32, scope=tle.gpu.smem, nv_mma_shared_layout=False
        )
        factor = tle.gpu.alloc(
            [64], tl.float32, scope=tle.gpu.smem, nv_mma_shared_layout=False
        )
        qfull = sparse_named_barriers(1, 256, 16)
        kfull = tle.gpu.alloc_barriers(BUFS, arrive_count=1)
        kfree = tle.gpu.alloc_barriers(BUFS, arrive_count=2, init=tle.gpu.READY)
        vfull = sparse_named_barriers(1, 256, 20)
        pfull = sparse_named_barriers(1, 256, 21)
        ofull = sparse_named_barriers(1, 256, 17)
        tle.gpu.warp_specialize(
            [
                (
                    leader,
                    (
                        Output,
                        L,
                        Flags,
                        RepairState,
                        sq,
                        sr,
                        qs,
                        sk,
                        skr,
                        ks,
                        sv64,
                        sp,
                        alpha,
                        factor,
                        qfull,
                        kfull,
                        kfree,
                        pfull,
                        vfull,
                        ofull,
                        SCALE,
                        T,
                        H,
                        S,
                        BK,
                        BUFS,
                        RING,
                        PREFIX,
                        TAIL,
                        TAIL_SPLITS,
                    ),
                ),
                (
                    producer,
                    (
                        K,
                        Idx,
                        Flags,
                        RepairState,
                        sk,
                        skr,
                        ks,
                        kfull,
                        kfree,
                        N,
                        T,
                        STRIDE,
                        S,
                        BK,
                        BUFS,
                        RING,
                        PREFIX,
                        TAIL,
                        TAIL_SPLITS,
                    ),
                ),
                (
                    follower,
                    (
                        Q,
                        QR,
                        QS,
                        Flags,
                        RepairState,
                        sq,
                        sr,
                        qs,
                        qfull,
                        Output,
                        sk,
                        sv,
                        sv128,
                        sv64,
                        sp,
                        alpha,
                        factor,
                        kfull,
                        kfree,
                        pfull,
                        vfull,
                        ofull,
                        T,
                        H,
                        S,
                        BK,
                        BUFS,
                        PREFIX,
                        TAIL,
                        TAIL_SPLITS,
                    ),
                ),
            ],
            [8, 4],
            [40 if S > 1 else 48, 248],
        )

    @triton.jit
    def model1_repair(
        Q,
        QR,
        QS,
        K,
        E,
        KR,
        Idx,
        Output,
        L,
        Meta0,
        Meta1,
        Meta2,
        B,
        N,
        T: tl.constexpr,
        H: tl.constexpr,
        STRIDE: tl.constexpr,
        SCALE: tl.constexpr,
        PACKED: tl.constexpr = False,
    ):
        if PACKED:
            kmax = tl.load(Meta2).to(tl.float32, bitcast=True)
            wide_cache = tl.load(Meta2 + 1)
        elif tl.load(Meta1) == 0:
            return
        for b in range(tl.program_id(0), B, tl.num_programs(0)):
            if PACKED:
                qs = tl.load(Meta0 + b * (H // 16) + tl.arange(0, H // 16))
                amplification = tl.max(tl.abs(qs), 0) * tl.abs(
                    SCALE * 1.4426950408889634
                )
                unsafe = tl.min(qs, 0) < 0.0
                if wide_cache != 0 or amplification * kmax > QK_RECOMPUTE_THRESHOLD:
                    for step in range(tl.cdiv(T, 256)):
                        pos = step * 256 + tl.arange(0, 256)
                        idx = tl.load(Idx + b.to(tl.int64) * T + pos, pos < T, -1)
                        valid = (idx >= 0) & (idx < N)
                        ks = tl.load(Meta1 + tl.where(valid, idx, 0), valid, 0.0)
                        unsafe |= (tl.min(ks, 0) < 0.0) | (
                            amplification * tl.max(tl.abs(ks), 0)
                            > QK_RECOMPUTE_THRESHOLD
                        )
            else:
                unsafe = tl.load(Meta0 + b) != 0
            if unsafe:
                for group in range(H // 16):
                    repair_heads(
                        Q,
                        QR,
                        QS,
                        K,
                        E,
                        KR,
                        Idx,
                        Output,
                        L,
                        b,
                        group,
                        N,
                        T,
                        H,
                        STRIDE,
                        SCALE,
                    )

    @triton.jit
    def merge(
        o_part,
        lse_part,
        out,
        lse,
        H: tl.constexpr,
        SPLITS: tl.constexpr,
        D: tl.constexpr,
    ):
        ss = tl.arange(0, triton.next_power_of_2(SPLITS))
        d = tl.program_id(2) * D + tl.arange(0, D)
        batch = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1)
        rows = (batch * SPLITS + ss) * H + h
        stats = tl.load(lse_part + rows, ss < SPLITS, -float("inf"))
        stats = tl.where(stats == float("inf"), -float("inf"), stats)
        m = tl.max(stats, 0)
        empty = m == -float("inf")
        w = tl.exp(stats - tl.where(empty, 0.0, m))
        denom = tl.sum(w, 0)
        v = tl.load(
            o_part + rows[:, None] * 512 + d[None, :],
            ss[:, None] < SPLITS,
            0.0,
            eviction_policy="evict_first",
        )
        merged_value = tl.sum(v.to(tl.float32) * w[:, None], 0) / tl.where(
            empty, 1.0, denom
        )
        tl.store(out + (batch * H + h) * 512 + d, merged_value.to(tl.bfloat16))
        tl.store(
            lse + batch * H + h,
            tl.where(empty, float("inf"), m + tl.log(denom)),
            mask=tl.program_id(2) == 0,
        )

    @triton.jit
    def model1_pack_rows(
        Content,
        Rope,
        Scales,
        Unified,
        Magnitude,
        Bounds,
        Global,
        N: tl.constexpr,
        STRIDE: tl.constexpr,
        CACHE: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        d = tl.arange(0, 512)
        groups = tl.arange(0, 8)
        rd = tl.arange(0, 64)
        if CACHE:
            base = (row // 64).to(tl.int64) * STRIDE
            payload = base + row % 64 * 576
            half = payload // 2 + 224
            exponent = tl.load(
                Scales + (base + 36864 + (row % 64) * 8)[:, None] + groups[None, :],
                row[:, None] < N,
                0,
            ).to(tl.int32)
            scales = tl.where(
                groups[None, :] < 7,
                tl.maximum(exponent << 23, 0x00400000).to(tl.float32, bitcast=True),
                0.0,
            )
        else:
            payload = row.to(tl.int64) * 448
            half = row.to(tl.int64) * 64
            scales = tl.load(
                Scales + row[:, None] * 7 + groups[None, :], groups[None, :] < 7, 0.0
            )
        valid = row < N
        data = tl.load(
            Content + payload[:, None] + d[None, :],
            valid[:, None] & (d[None, :] < 448),
            0.0,
        )
        rope = tl.load(Rope + half[:, None] + rd[None, :], valid[:, None], 0.0).to(
            tl.float32
        )
        largest = tl.max(scales, 1)
        smallest = tl.min(tl.where(groups[None, :] < 7, scales, float("inf")), 1)
        rope_scale = tl.max(tl.abs(rope), 1) * (1.0 / 448.0)
        # Rounding the tail scale up to a power of two preserves the original
        # FP8 content when the seven E8M0 groups share a scale.
        bits = rope_scale.to(tl.uint32, bitcast=True)
        rope_unit = ((bits + 0x007FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
        unit = tl.maximum(largest, rope_unit)
        inv = 1.0 / tl.where(unit > 0.0, unit, 1.0)
        ratio = tl.broadcast_to(
            (scales * inv[:, None])[:, :, None], (ROWS, 8, 64)
        ).reshape(ROWS, 512)
        tail = tl.broadcast_to(
            (rope * inv[:, None])[:, None, :], (ROWS, 8, 64)
        ).reshape(ROWS, 512)
        norm = tl.where(d[None, :] < 448, data.to(tl.float32) * ratio, tail)
        tl.store(
            Unified + row.to(tl.int64)[:, None] * 512 + d[None, :],
            norm.to(tl.float8e4nv),
            valid[:, None],
        )
        tl.store(Magnitude + row, unit, valid)
        wide = (
            (largest > 4.0 * smallest)
            | (rope_scale > 4.0 * smallest)
            | ((rope_scale > 0.0) & (rope_scale * 8.0 < unit))
        )
        if CACHE:
            tl.store(Bounds + row, tl.where(wide, -unit, unit), valid)
            tl.atomic_max(
                Global,
                tl.max(tl.where(valid, unit, 0.0), 0).to(tl.int32, bitcast=True),
                sem="relaxed",
            )
            if tl.max((valid & wide).to(tl.int32), 0):
                tl.atomic_or(Global + 1, 1, sem="relaxed")
        else:
            maximum = tl.max(unit, 0)
            tl.store(
                Bounds + tl.program_id(0),
                tl.where(tl.max(wide.to(tl.int32), 0) != 0, -maximum, maximum),
            )

    def model1_attention(
        q: torch.Tensor,
        q_rope: torch.Tensor,
        q_scale: torch.Tensor,
        packed_cache: torch.Tensor,
        indices: torch.Tensor,
        *,
        tokens: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, heads, width = q.shape
        pages = packed_cache.shape[0]
        topk = indices.shape[-1]
        if batch == 0 or heads not in (64, 128) or width != 448 or topk == 0:
            raise ValueError(
                "Model1 requires nonempty queries, 64/128 heads and 448 FP8 dims"
            )
        if q.dtype != torch.float8_e4m3fn or not q.is_contiguous():
            raise ValueError("Query content must be contiguous E4M3")
        if (
            q_rope.shape != (batch, 1, heads, 64)
            or q_rope.dtype != torch.bfloat16
            or not q_rope.is_contiguous()
        ):
            raise ValueError("Query RoPE must be contiguous BF16 [batch, heads, 64]")
        if (
            q_scale.shape != (batch, 1, heads, 7)
            or q_scale.dtype != torch.float32
            or not q_scale.is_contiguous()
        ):
            raise ValueError("Query scales must be contiguous FP32 [batch, heads, 7]")
        if (
            packed_cache.shape != (pages, 64, 1, 584)
            or packed_cache.dtype != torch.uint8
        ):
            raise ValueError("Expected native V4 cache pages [pages, 64, 1, 584]")
        if (
            packed_cache.stride()[1:] != (584, 584, 1)
            or packed_cache.stride(0) % 16 != 0
            or packed_cache.data_ptr() % 16 != 0
            or packed_cache.stride(0) < 64 * 584
        ):
            raise ValueError(
                "V4 cache page data must be 16B-aligned and contiguous within a page"
            )
        if (
            indices.shape != (batch, 1, topk)
            or indices.dtype != torch.int32
            or not indices.is_contiguous()
        ):
            raise ValueError("Expected contiguous int32 indices [batch, 1, topk]")
        if not 0 < tokens <= pages * 64:
            raise ValueError("Token count is outside the allocated cache")
        if q.device.type != "cuda" or any(
            quantized_values.device != q.device
            for quantized_values in (q_rope, q_scale, packed_cache, indices)
        ):
            raise ValueError("Model1 tensors must share a CUDA device")

        # Each CTA handles 128 keys. Split long lists when the batch alone
        # would leave most SMs idle, and merge their partials by output band.
        use_key_pairs = (
            topk == 128
            or (topk == 640 and batch <= 16)
            or (heads == 64 and topk == 640 and batch <= 64)
            or (heads == 64 and topk == 8320 and batch <= 16)
        )
        if use_key_pairs:
            out = q_rope.new_empty((batch, 1, heads, 512))
            lse = q_scale.new_empty((batch, heads, 1))
            key_splits = topk // 128
            output_tiles = 4 if batch <= 16 and key_splits == 1 else 1
            part = (
                out
                if key_splits == 1
                else out.new_empty((batch, key_splits, heads, 512))
            )
            stats = (
                lse if key_splits == 1 else lse.new_empty((batch, key_splits, heads))
            )
            model1_key_pair[(batch, heads // 64, output_tiles * key_splits)](
                q,
                q_rope,
                q_scale,
                packed_cache,
                indices,
                part,
                stats,
                heads,
                tokens,
                packed_cache.stride(0),
                scale,
                output_tiles,
                key_splits,
                num_warps=4,
                ptx_options="--register-usage-level=6",
                num_stages=1,
            )
            if key_splits > 1:
                merge_width = 64 if key_splits > 8 else 512
                merge[(batch, heads, 512 // merge_width)](
                    part, stats, out, lse, heads, key_splits, merge_width, num_warps=2
                )
            return out, lse

        work = batch * (heads // 64)
        q, q_rope, q_scale = q[:, 0], q_rope[:, 0], q_scale[:, 0]
        page_stride = packed_cache.stride(0)
        fp8_keys = packed_cache.view(torch.float8_e4m3fn)
        bf16_keys = packed_cache.view(torch.bfloat16)
        if topk >= 512 and tokens == pages * 64 and batch * topk >= 8 * tokens:
            # Amortize the conversion over repeated cache visits in this call.
            query = q.new_empty((batch, 1, heads, 512))
            cache = q.new_empty((pages, 64, 512))
            qs = q_scale.new_empty((batch, 1, heads, 1))
            ks = q_scale.new_empty((pages, 64, 1))
            query_bounds = q_scale.new_empty((batch, heads // 16))
            key_bounds = q_scale.new_empty((tokens,))
            key_range = indices.new_zeros((2,))
            model1_pack_rows[(batch * heads // 16,)](
                q,
                q_rope,
                q_scale,
                query,
                qs,
                query_bounds,
                key_range,
                batch * heads,
                0,
                False,
                16,
                num_warps=8,
            )
            model1_pack_rows[(triton.cdiv(tokens, 32),)](
                fp8_keys,
                bf16_keys,
                packed_cache,
                cache,
                ks,
                key_bounds,
                key_range,
                tokens,
                page_stride,
                True,
                32,
                num_warps=8,
            )
            out, lse = v32_sparse_attention(
                query,
                q_rope[:, None, :, :0],
                cache,
                q_rope.new_empty((pages, 64, 0)),
                qs,
                ks,
                indices,
                scale,
            )
            model1_repair[(min(batch, 256),)](
                q,
                q_rope,
                q_scale,
                fp8_keys,
                packed_cache,
                bf16_keys,
                indices,
                out,
                lse,
                query_bounds,
                key_bounds,
                key_range,
                batch,
                tokens,
                topk,
                heads,
                page_stride,
                scale,
                PACKED=True,
                num_warps=8,
                num_stages=1,
            )
            return out, lse
        sm = get_num_sms(q.device)
        sm_limit = sm // work
        block = 64
        num_blocks = triton.cdiv(topk, block)
        target = max(1, sm_limit)
        if num_blocks >= 32 and sm < work < 4 * sm and 0 < work % sm <= sm // 4:
            splits = 2
        else:
            splits = (
                1
                if topk <= 128
                else triton.cdiv(num_blocks, triton.cdiv(num_blocks, target))
            )
        # Bound FP8 MMA accumulation before the FP32 split reduction.
        splits = max(splits, triton.cdiv(topk, 4096))
        wave = sm // (heads // 64)
        remainder = batch % wave
        tail_splits = 0
        if (
            128 < topk <= 640
            and splits == 1
            and wave < batch <= 8 * wave
            and 0 < remainder < wave // 2
        ):
            tail_splits = min(5, wave // remainder, num_blocks)
        if tail_splits > 1:
            prefix = batch - remainder
            grid_batch = prefix + remainder * tail_splits
            part = q_rope.new_empty((batch + remainder * tail_splits, heads, 512))
            stats = q_scale.new_empty((batch + remainder * tail_splits, heads))
            out, lse = part[:batch], stats[:batch]
        else:
            prefix, remainder, tail_splits = 0, 0, 0
            grid_batch = batch
            out = torch.empty(
                (batch, heads, 512), dtype=torch.bfloat16, device=q.device
            )
            lse = torch.empty((batch, heads), dtype=torch.float32, device=q.device)
            part = out if splits == 1 else out.new_empty((batch, splits, heads, 512))
            stats = lse if splits == 1 else lse.new_empty((batch, splits, heads))
        repair_flags = torch.zeros(batch + 1, dtype=torch.int32, device=q.device)
        flags, repair_state = repair_flags[1:], repair_flags[:1]
        if splits > 1 and topk > 640:
            query = torch.empty_like(q)
            query_magnitude = q_scale.new_empty((batch, heads))
            normalize_query[(batch, heads // 4)](
                q, q_scale, query, query_magnitude, heads, num_warps=4
            )
        else:
            query, query_magnitude = q, q_scale
        model1_fp8[(grid_batch, heads // 64, splits)](
            query,
            q_rope,
            query_magnitude,
            packed_cache,
            indices,
            part,
            stats,
            flags,
            repair_state,
            tokens,
            topk,
            heads,
            page_stride,
            scale,
            splits,
            block,
            2,
            prefix,
            remainder,
            tail_splits,
            ptx_options="--register-usage-level=2",
            num_warps=4,
            num_stages=1,
        )
        if tail_splits:
            merge[(remainder, heads, 1)](
                part[batch:],
                stats[batch:],
                out[prefix:],
                lse[prefix:],
                heads,
                tail_splits,
                512,
                num_warps=2,
            )
        elif splits > 1:
            d = 64 if splits > 8 else (128 if batch <= 4 else 512)
            merge[(batch, heads, 512 // d)](
                part,
                stats,
                out,
                lse,
                heads,
                splits,
                d,
                num_warps=2,
            )
        model1_repair[(min(batch, 64),)](
            q,
            q_rope,
            q_scale,
            fp8_keys,
            packed_cache,
            bf16_keys,
            indices,
            out,
            lse,
            flags,
            repair_state,
            repair_state,
            batch,
            tokens,
            topk,
            heads,
            page_stride,
            scale,
            num_warps=8,
            num_stages=1,
        )
        return out[:, None], lse[:, :, None]
