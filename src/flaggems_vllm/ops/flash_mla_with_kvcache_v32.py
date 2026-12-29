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

try:
    import triton.experimental.tle as tle_api
    import triton.experimental.tle.language as tle
    from triton.experimental.tle.language.gpu import (
        async_commit_group as _tle_async_commit_group,
    )

    _ = _tle_async_commit_group
    _HAS_V32_TLE = tle_api.is_tle_supported(
        (
            "gpu.alloc",
            "gpu.alloc_barriers",
            "gpu.barrier_arrive",
            "gpu.barrier_wait",
            "gpu.copy",
            "gpu.local_ptr",
            "gpu.warp_specialize",
            "gpu.wgmma",
            "gpu.wgmma_wait",
        )
    )
except (ImportError, AttributeError, OSError, RuntimeError, TypeError):
    tle = None
    _HAS_V32_TLE = False

if not _HAS_V32_TLE:
    tle = None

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
    )

V32_QK_DIM = tl.constexpr(576)
V32_TOKEN_BYTES = tl.constexpr(656)
ROPE_DIM = tl.constexpr(64) if not _HAS_V32_TLE else ROPE_DIM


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

    def _build_v32_cvt4_store(
        v0: str, v1: str, v2: str, v3: str, sc_reg: str, s1: str, dst_off: int
    ) -> str:
        # Branchless bit-exact E4M3 -> BF16*2^-120 via prmt+shr+and+lop3 followed
        # by mul.rn.bf16x2 and 0-way bank-conflict 128B-swizzled st.shared.v4.
        return f"""    selp.b32 f0, {v2}, {v0}, p_hi4; selp.b32 f2, {v3}, {v1}, p_hi4;
    prmt.b32 f1, f0, 0, 0x3424; prmt.b32 f0, f0, 0, 0x1404;
    prmt.b32 f3, f2, 0, 0x3424; prmt.b32 f2, f2, 0, 0x1404;
    shr.b32 t0, f0, 4; shr.b32 t1, f1, 4;
    and.b32 t0, t0, 0x07F007F0; and.b32 t1, t1, 0x07F007F0;
    lop3.b32 f0, f0, t0, 0x80008000, 0xEC; lop3.b32 f1, f1, t1, 0x80008000, 0xEC;
    shr.b32 t0, f2, 4; shr.b32 t1, f3, 4;
    and.b32 t0, t0, 0x07F007F0; and.b32 t1, t1, 0x07F007F0;
    lop3.b32 f2, f2, t0, 0x80008000, 0xEC; lop3.b32 f3, f3, t1, 0x80008000, 0xEC;
    mul.rn.bf16x2 f0, f0, {sc_reg}; mul.rn.bf16x2 f1, f1, {sc_reg};
    mul.rn.bf16x2 f2, f2, {sc_reg}; mul.rn.bf16x2 f3, f3, {sc_reg};
    st.shared.v4.b32 [{s1} + {dst_off}], {{f0, f1, f2, f3}};
    selp.b32 f0, {v0}, {v2}, p_hi4; selp.b32 f2, {v1}, {v3}, p_hi4;
    prmt.b32 f1, f0, 0, 0x3424; prmt.b32 f0, f0, 0, 0x1404;
    prmt.b32 f3, f2, 0, 0x3424; prmt.b32 f2, f2, 0, 0x1404;
    shr.b32 t0, f0, 4; shr.b32 t1, f1, 4;
    and.b32 t0, t0, 0x07F007F0; and.b32 t1, t1, 0x07F007F0;
    lop3.b32 f0, f0, t0, 0x80008000, 0xEC; lop3.b32 f1, f1, t1, 0x80008000, 0xEC;
    shr.b32 t0, f2, 4; shr.b32 t1, f3, 4;
    and.b32 t0, t0, 0x07F007F0; and.b32 t1, t1, 0x07F007F0;
    lop3.b32 f2, f2, t0, 0x80008000, 0xEC; lop3.b32 f3, f3, t1, 0x80008000, 0xEC;
    mul.rn.bf16x2 f0, f0, {sc_reg}; mul.rn.bf16x2 f1, f1, {sc_reg};
    mul.rn.bf16x2 f2, f2, {sc_reg}; mul.rn.bf16x2 f3, f3, {sc_reg};
    xor.b32 t0, {s1}, 16;
    st.shared.v4.b32 [t0 + {dst_off}], {{f0, f1, f2, f3}};"""

    def _prep_f32_scale(freg: str, bit_pos: int) -> str:
        return (
            f"    abs.f32 sf_abs, {freg};\n"
            "    setp.gt.f32 p_big, sf_abs, 0f43000000;\n"
            f"    mul.rn.f32 sf_sc, {freg}, 0f7B800000;\n"
            f"    selp.f32 {freg}, {freg}, sf_sc, p_big;\n"
            f"    selp.u32 utmp, {1 << bit_pos}, 0, p_big;\n"
            "    or.b32 big_mask, big_mask, utmp;"
        )

    def _v32_cold_big_fix() -> str:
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

    def _build_v32_dequant_asm_8w(is_pow2: bool) -> str:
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

        body = "\n".join(
            [
                f"    @pv0 {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 0];",
                f"    @pv1 {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 0];",
                f"    @pv0 {ld_qual} {{c0, c1, c2, c3}}, [gsrc0 + 128];",
                f"    @pv1 {ld_qual} {{d0, d1, d2, d3}}, [gsrc1 + 128];",
                "    prmt.b32 sc_bf16, sc01_0, 0, 0x1010;",
                _build_v32_cvt4_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 0),
                f"    @pv0 {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 256];",
                "    prmt.b32 sc_bf16, sc01_1, 0, 0x1010;",
                _build_v32_cvt4_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 4096),
                f"    @pv1 {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 256];",
                "    prmt.b32 sc_bf16, sc01_0, 0, 0x3232;",
                _build_v32_cvt4_store("c0", "c1", "c2", "c3", "sc_bf16", "s1", 16384),
                f"    @pv0 {ld_qual} {{c0, c1, c2, c3}}, [gsrc0 + 384];",
                "    prmt.b32 sc_bf16, sc01_1, 0, 0x3232;",
                _build_v32_cvt4_store("d0", "d1", "d2", "d3", "sc_bf16", "s1", 20480),
                f"    @pv1 {ld_qual} {{d0, d1, d2, d3}}, [gsrc1 + 384];",
                "    prmt.b32 sc_bf16, sc23_0, 0, 0x1010;",
                _build_v32_cvt4_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 32768),
                "    prmt.b32 sc_bf16, sc23_1, 0, 0x1010;",
                _build_v32_cvt4_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 36864),
                "    prmt.b32 sc_bf16, sc23_0, 0, 0x3232;",
                _build_v32_cvt4_store("c0", "c1", "c2", "c3", "sc_bf16", "s1", 49152),
                "    prmt.b32 sc_bf16, sc23_1, 0, 0x3232;",
                _build_v32_cvt4_store("d0", "d1", "d2", "d3", "sc_bf16", "s1", 53248),
            ]
        )

        return (
            """{
    .reg .pred pv0, pv1, pc0, p_hi4, p_big;
    .reg .u32 t, tok_grp, lane8, c4, rc0, r7, s1, sRope, row_off, strip_hi;
    .reg .u32 pool_base, po, tid, page, tip, pmask, utmp, mval, maddr, cpy, big_mask;
    .reg .f32 sf0, sf1, sf2, sf3, sf_abs, sf_sc;
    .reg .b32 sc01_0, sc23_0, sc01_1, sc23_1, sc_bf16, f0, f1, f2, f3, t0, t1;
    .reg .b32 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;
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

    DEQUANT_V32_ASM_POW2 = tl.constexpr(_build_v32_dequant_asm_8w(True))
    DEQUANT_V32_ASM_GEN = tl.constexpr(_build_v32_dequant_asm_8w(False))
    GDC_LAUNCH_DEPENDENTS_ASM = tl.constexpr(
        "{\n    griddepcontrol.launch_dependents;\n    mov.u32 $0, 0;\n}"
    )
    GDC_WAIT_ASM = tl.constexpr("{\n    griddepcontrol.wait;\n    mov.u32 $0, 0;\n}")
    _V32_COMBINE_COMPILED: dict = {}
    _V32_COMBINE_RUNNERS: dict = {}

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
        dummy,
        IS_POW2_PAGE: tl.constexpr,
    ):
        """Gather + dequantize one 64-token V32 block (L2::128B + prmt/bf16x2 PTX)."""
        kvn_base = tle.gpu.local_ptr(kvn_slot, (0, 0)).to(tl.uint64).to(tl.uint32)
        kvr_base = tle.gpu.local_ptr(kvr_slot, (0, 0)).to(tl.uint64).to(tl.uint32)
        mask_base = tle.gpu.local_ptr(mask_slot, (0,)).to(tl.uint64).to(tl.uint32)
        args = [
            kv_u8_base.to(tl.uint64),
            kvn_base,
            token_base.to(tl.uint64),
            blk_in_bh,
            topk,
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
        dummy = tl.arange(0, 256)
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
                    dummy,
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

    @triton.jit
    def _v32_cta_of_block(block_idx, blocks_per_cta, num_long_ctas):
        threshold = num_long_ctas * (blocks_per_cta + 1)
        return tl.where(
            block_idx < threshold,
            block_idx // (blocks_per_cta + 1),
            num_long_ctas + (block_idx - threshold) // blocks_per_cta,
        )

    @triton.jit
    def _v32_part_row(
        cta, prefix0, blocks_per_cta, num_long_ctas, h_offs, UNIFORM_SPLIT: tl.constexpr
    ):
        if UNIFORM_SPLIT:
            return (cta * 2) * BLOCK_HEADS + h_offs
        s = cta * blocks_per_cta + min(cta, num_long_ctas)
        return (cta * 2 + tl.where(s >= prefix0, 0, 1)) * BLOCK_HEADS + h_offs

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
    def _v32_combine_kernel(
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
        """Merge V32 split-KV partial outputs with Hopper PDL overlap."""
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
            r0 = _v32_part_row(
                cta_first, prefix0, BLOCKS_PER_CTA, NUM_LONG_CTAS, h_offs, UNIFORM_SPLIT
            )
            r1 = _v32_part_row(
                cta_first + 1,
                prefix0,
                BLOCKS_PER_CTA,
                NUM_LONG_CTAS,
                h_offs,
                UNIFORM_SPLIT,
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
            o0 = tl.load(
                o_part_ptr
                + r0[:, None].to(tl.int64) * FULL_HEAD_DIM
                + dim_offs[None, :]
            )
            o1 = tl.load(
                o_part_ptr
                + r1[:, None].to(tl.int64) * FULL_HEAD_DIM
                + dim_offs[None, :]
            )
            acc = (e0 * inv_w)[:, None] * o0 + (e1 * inv_w)[:, None] * o1
        elif num_splits == 3:
            r0 = _v32_part_row(
                cta_first, prefix0, BLOCKS_PER_CTA, NUM_LONG_CTAS, h_offs, UNIFORM_SPLIT
            )
            r1 = _v32_part_row(
                cta_first + 1,
                prefix0,
                BLOCKS_PER_CTA,
                NUM_LONG_CTAS,
                h_offs,
                UNIFORM_SPLIT,
            )
            r2 = _v32_part_row(
                cta_first + 2,
                prefix0,
                BLOCKS_PER_CTA,
                NUM_LONG_CTAS,
                h_offs,
                UNIFORM_SPLIT,
            )
            l0 = tl.load(lse_part_ptr + r0)
            l1 = tl.load(lse_part_ptr + r1)
            l2 = tl.load(lse_part_ptr + r2)
            max_lse = tl.maximum(tl.maximum(l0, l1), l2)
            max_safe = tl.where(max_lse == float("-inf"), 0.0, max_lse)
            e0, e1, e2 = (
                tl.exp(l0 - max_safe),
                tl.exp(l1 - max_safe),
                tl.exp(l2 - max_safe),
            )
            sum_w = e0 + e1 + e2
            empty = sum_w == 0.0
            lse_global = max_safe + tl.log(tl.where(empty, 1.0, sum_w))
            lse_safe = tl.where(empty, 0.0, lse_global)
            inv_w = tl.where(empty, 0.0, 1.0 / tl.where(empty, 1.0, sum_w))
            o0 = tl.load(
                o_part_ptr
                + r0[:, None].to(tl.int64) * FULL_HEAD_DIM
                + dim_offs[None, :]
            )
            o1 = tl.load(
                o_part_ptr
                + r1[:, None].to(tl.int64) * FULL_HEAD_DIM
                + dim_offs[None, :]
            )
            o2 = tl.load(
                o_part_ptr
                + r2[:, None].to(tl.int64) * FULL_HEAD_DIM
                + dim_offs[None, :]
            )
            acc = (
                (e0 * inv_w)[:, None] * o0
                + (e1 * inv_w)[:, None] * o1
                + (e2 * inv_w)[:, None] * o2
            )
        elif num_splits == 4:
            r0 = _v32_part_row(
                cta_first, prefix0, BLOCKS_PER_CTA, NUM_LONG_CTAS, h_offs, UNIFORM_SPLIT
            )
            r1 = _v32_part_row(
                cta_first + 1,
                prefix0,
                BLOCKS_PER_CTA,
                NUM_LONG_CTAS,
                h_offs,
                UNIFORM_SPLIT,
            )
            r2 = _v32_part_row(
                cta_first + 2,
                prefix0,
                BLOCKS_PER_CTA,
                NUM_LONG_CTAS,
                h_offs,
                UNIFORM_SPLIT,
            )
            r3 = _v32_part_row(
                cta_first + 3,
                prefix0,
                BLOCKS_PER_CTA,
                NUM_LONG_CTAS,
                h_offs,
                UNIFORM_SPLIT,
            )
            l0 = tl.load(lse_part_ptr + r0)
            l1 = tl.load(lse_part_ptr + r1)
            l2 = tl.load(lse_part_ptr + r2)
            l3 = tl.load(lse_part_ptr + r3)
            max_lse = tl.maximum(tl.maximum(l0, l1), tl.maximum(l2, l3))
            max_safe = tl.where(max_lse == float("-inf"), 0.0, max_lse)
            e0, e1 = tl.exp(l0 - max_safe), tl.exp(l1 - max_safe)
            e2, e3 = tl.exp(l2 - max_safe), tl.exp(l3 - max_safe)
            sum_w = e0 + e1 + e2 + e3
            empty = sum_w == 0.0
            lse_global = max_safe + tl.log(tl.where(empty, 1.0, sum_w))
            lse_safe = tl.where(empty, 0.0, lse_global)
            inv_w = tl.where(empty, 0.0, 1.0 / tl.where(empty, 1.0, sum_w))
            o0 = tl.load(
                o_part_ptr
                + r0[:, None].to(tl.int64) * FULL_HEAD_DIM
                + dim_offs[None, :]
            )
            o1 = tl.load(
                o_part_ptr
                + r1[:, None].to(tl.int64) * FULL_HEAD_DIM
                + dim_offs[None, :]
            )
            o2 = tl.load(
                o_part_ptr
                + r2[:, None].to(tl.int64) * FULL_HEAD_DIM
                + dim_offs[None, :]
            )
            o3 = tl.load(
                o_part_ptr
                + r3[:, None].to(tl.int64) * FULL_HEAD_DIM
                + dim_offs[None, :]
            )
            acc = (
                (e0 * inv_w)[:, None] * o0
                + (e1 * inv_w)[:, None] * o1
                + (e2 * inv_w)[:, None] * o2
                + (e3 * inv_w)[:, None] * o3
            )
        else:
            s_offs = tl.arange(0, BLOCK_SPLITS)
            s_mask = s_offs < num_splits
            ctas = cta_first + s_offs
            if UNIFORM_SPLIT:
                part_slots = tl.zeros([BLOCK_SPLITS], dtype=tl.int32)
            else:
                cta_starts = ctas * BLOCKS_PER_CTA + tl.minimum(ctas, NUM_LONG_CTAS)
                part_slots = tl.where(cta_starts >= prefix0, 0, 1)
            rows = (ctas * 2 + part_slots)[:, None] * BLOCK_HEADS + h_offs[None, :]
            lse_vals = tl.load(
                lse_part_ptr + rows, mask=s_mask[:, None], other=float("-inf")
            )
            max_lse = tl.max(lse_vals, axis=0)
            max_safe = tl.where(max_lse == float("-inf"), 0.0, max_lse)
            weights = tl.where(
                s_mask[:, None], tl.exp(lse_vals - max_safe[None, :]), 0.0
            )
            sum_w = tl.sum(weights, axis=0)
            empty = sum_w == 0.0
            lse_global = max_safe + tl.log(tl.where(empty, 1.0, sum_w))
            lse_safe = tl.where(empty, 0.0, lse_global)
            inv_w = tl.where(empty, 0.0, 1.0 / tl.where(empty, 1.0, sum_w))
            acc = tl.zeros([HEADS_PER_CTA, FULL_HEAD_DIM], dtype=tl.float32)
            for s in range(num_splits):
                row = _v32_part_row(
                    cta_first + s,
                    prefix0,
                    BLOCKS_PER_CTA,
                    NUM_LONG_CTAS,
                    h_offs,
                    UNIFORM_SPLIT,
                )
                lse_s = tl.load(lse_part_ptr + row)
                w_s = tl.where(
                    lse_s == float("-inf"), 0.0, tl.exp(lse_s - max_safe) * inv_w
                )
                o_s = tl.load(
                    o_part_ptr
                    + row[:, None].to(tl.int64) * FULL_HEAD_DIM
                    + dim_offs[None, :]
                )
                acc += w_s[:, None] * o_s

        if HAVE_SINK:
            sink_scale = tl.where(
                sink == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(sink - lse_safe))
            )
            acc = acc * tl.where(empty, 0.0, sink_scale)[:, None]

        q_row = (batch_idx * SEQ_Q + seq_q_idx) * NUM_Q_HEADS + head_ids
        tl.store(
            o_ptr + q_row[:, None].to(tl.int64) * FULL_HEAD_DIM + dim_offs[None, :],
            acc.to(tl.bfloat16),
            cache_modifier=".cs",
        )
        tl.store(
            lse_ptr + (batch_idx * NUM_Q_HEADS + head_ids) * SEQ_Q + seq_q_idx,
            tl.where(empty, float("inf"), lse_global),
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
        and kv.stride(0) < (1 << 31)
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
        if num_bh <= 4:
            heads_per_cta = 1
        elif num_bh <= 64:
            heads_per_cta = 2
        else:
            heads_per_cta = 4
        combine_grid = num_bh * (BLOCK_HEADS.value // heads_per_cta)
        if sched_mode == 1:
            max_splits = blocks_per_cta
        else:
            max_splits = min(
                grid_ctas,
                num_blocks,
                (max(num_blocks - 2, 0) // max(blocks_per_cta, 1)) + 2,
            )
        block_splits = triton.next_power_of_2(max(max_splits, 2))
        use_pdl = max_splits <= 8 or num_bh <= 2
        combine_args = (
            o_part,
            lse_part,
            sink_t,
            out,
            lse,
            num_q_heads,
            seq_q,
            num_head_blocks,
            num_blocks,
            blocks_per_cta,
            num_long_ctas,
        )
        combine_constexprs = {
            "HEADS_PER_CTA": heads_per_cta,
            "BLOCK_SPLITS": block_splits,
            "HAVE_SINK": has_sink,
            "UNIFORM_SPLIT": sched_mode == 1,
            "USE_PDL": use_pdl,
        }
        cvals = tuple(combine_constexprs.values())
        if ptrs_aligned:
            ckey = (dev_idx, cvals)
            rkey = (ckey, combine_grid)
            runner = _V32_COMBINE_RUNNERS.get(rkey)
            if runner is not None:
                runner(*combine_args, *cvals)
                return
            compiled = _V32_COMBINE_COMPILED.get(ckey)
            if compiled is None:
                compiled = _v32_combine_kernel[(combine_grid,)](
                    *combine_args,
                    **combine_constexprs,
                    num_warps=4,
                    launch_pdl=use_pdl,
                )
                _V32_COMBINE_COMPILED[ckey] = compiled
                _V32_COMBINE_RUNNERS[rkey] = compiled[(combine_grid, 1, 1)]
                return
            runner = compiled[(combine_grid, 1, 1)]
            _V32_COMBINE_RUNNERS[rkey] = runner
            runner(*combine_args, *cvals)
            return
        _v32_combine_kernel[(combine_grid,)](
            *combine_args,
            **combine_constexprs,
            num_warps=4,
            launch_pdl=use_pdl,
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
