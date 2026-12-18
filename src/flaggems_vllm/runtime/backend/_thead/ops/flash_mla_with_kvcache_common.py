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

"""What the two FP8 sparse decode layouts on T-Head PPU have in common.

Shared attention constants, the split-request ``combine`` kernel, and the
shared BN=128 16-warp sparse FP8 fast path (FlagTree TLE +
``tl.inline_asm_elementwise``, zero external C++ compiler or ``extern_libs``)
serving both V32 (d_qk=576, 656 B/token) and MODEL1 (d_qk=512, 584 B/token,
optional extra KV cache). Layout-specific pure-TLE BN=64 fallbacks remain in
``flash_mla_with_kvcache_model1.py`` and ``flash_mla_with_kvcache_v32.py`` for
non-16B-aligned caches (e.g., MODEL1 ``page_size=1``).
"""

from functools import lru_cache

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_vllm.runtime.backend._thead.ops._flash_mla_w8a8_common import (
    has_ppu_sparse_fast_path_hw,
)

HEADS = tl.constexpr(64)
HEAD_DIM = tl.constexpr(512)
# KV tokens per tile for the pure-TLE fallback kernels.
BLOCK_N = tl.constexpr(64)
LN2 = tl.constexpr(0.6931471805599453)
LOG2E = 1.4426950408889634
# Partitions (one program each) matching the 20 MMA-capable SMs on PPU-ZW810E.
PARTS = 20
# combine: heads per program and warps; one head per program parallelizes best
# when a few long requests are spread over all partitions.
COMBINE_HEADS = 1
COMBINE_WARPS = 4

INLINE_BLOCK_N = 128
INLINE_NUM_WARPS = 16
INLINE_SMEM_I32 = 65536
_SMEM_I32 = tl.constexpr(INLINE_SMEM_I32)
INLINE_SCHEDULE_OVERHEAD = 1
_SM_PARM_BYTES = 245760
_SM_PARM = tl.constexpr(_SM_PARM_BYTES)
_MAX_INT32 = 0x7FFFFFFF
_MAX_UINT32 = 0xFFFFFFFF

# Per-device reusable scratch buffers for split-request partial outputs/LSE.
# Bypassed during CUDA graph capture so each captured graph owns private buffers.
_SCRATCH_POOL: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


@triton.jit
def sink_factor(sink, h, lse):
    """exp(lse) / (exp(lse) + exp(sink)), including sink = +-inf and lse = +inf."""
    sink_value = tl.load(sink + h)
    return tl.where(
        sink_value == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(sink_value - lse))
    )


@triton.jit
def combine(
    partial,
    partial_lse,
    split_table,
    sink,
    out,
    lse,
    TOTAL_HEADS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    GROUP: tl.constexpr,
):
    """Merge each split request recorded in split_table (PARTS x 3), then apply sink."""
    split_idx = tl.program_id(0)
    b = tl.load(split_table + split_idx * 3)
    if b < 0:
        return
    first = tl.load(split_table + split_idx * 3 + 1)
    end = tl.load(split_table + split_idx * 3 + 2)
    h = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    rows = h[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
    maximum = tl.full((GROUP,), float("-inf"), tl.float32)
    denominator = tl.zeros((GROUP,), tl.float32)
    result = tl.zeros((GROUP, HEAD_DIM), tl.float32)
    for split in range(first, end):
        value = tl.load(partial_lse + split * TOTAL_HEADS + h)
        new_maximum = tl.maximum(maximum, value)
        safe = tl.where(new_maximum == float("-inf"), 0.0, new_maximum)
        alpha = tl.exp2(maximum - safe)
        weight = tl.exp2(value - safe)
        result = (
            result * alpha[:, None]
            + tl.load(partial + split * TOTAL_HEADS * HEAD_DIM + rows) * weight[:, None]
        )
        denominator = denominator * alpha + weight
        maximum = new_maximum
    valid = denominator > 0
    natural = tl.where(valid, (tl.log2(denominator) + maximum) * LN2, float("inf"))
    factor = tl.where(valid, 1.0 / denominator, 0.0)
    if HAS_SINK:
        factor *= sink_factor(sink, h, natural)
    tl.store(
        out + b * TOTAL_HEADS * HEAD_DIM + rows,
        (result * factor[:, None]).to(tl.bfloat16),
    )
    tl.store(lse + b * TOTAL_HEADS + h, natural)


def _emit_fetch_ids(
    lines: list[str], tile_reg: str, out_tid_reg: str, lbl: str
) -> None:
    """Fetch 8 token IDs per warp (lanes 0..7) with unsigned cache-capacity check."""
    lines.append(
        f"  shl.b32 %t0, {tile_reg}, 7;\n"
        "  add.u32 %t0, %t0, %r_tbase_l7;\n"
        f"  setp.lt.s32 %p0, {tile_reg}, %r_rhi;\n"
        "  setp.lt.s32 %p1, %t0, %r_lim_topk;\n"
        "  and.pred %p0, %p0, %p1;\n"
        "  setp.lt.s32 %p1, %t0, %r_lim_len;\n"
        "  and.pred %p0, %p0, %p1;\n"
        f"  mov.s32 {out_tid_reg}, -1;\n"
        f"  @!%p0 bra {lbl}_END;\n"
        "  mad.wide.u32 %rd0, %t0, 4, %rd_ids;\n"
        "  ld.global.s32 %t1, [%rd0];\n"
        "  setp.lt.u32 %p1, %t1, %r_lim_cache;\n"
        f"  selp.s32 {out_tid_reg}, %t1, -1, %p1;\n"
        f"{lbl}_END:"
    )


def _emit_fetch_tile_chunked(lines: list[str], mode_m1: bool, tid_reg: str) -> None:
    """Emit chunked 32-lane coalesced global loads for 8 tokens per warp."""
    row_b = 576 if mode_m1 else 656
    for ch in range(2):
        for jj in range(4):
            j = ch * 4 + jj
            raw = f"%raw{j * 4},%raw{j * 4 + 1},%raw{j * 4 + 2},%raw{j * 4 + 3}"
            lines.append(
                f"  shfl.sync.idx.b32 %t0, {tid_reg}, {j}, 31, 0xffffffff;\n"
                "  max.s32 %t0, %t0, 0;\n"
                "  shr.u32 %t1, %t0, %r_pshift;\n"
                "  and.b32 %t2, %t0, %r_pmask;\n"
                "  mad.wide.u32 %rd0, %t1, %r_pstride32, %rd_cptr_nope;\n"
                f"  mad.wide.u32 %rd0, %t2, {row_b}, %rd0;\n"
                f"  ld.global.v4.u32 {{{raw}}}, [%rd0];"
            )
        rp = f"%rope{ch * 4},%rope{ch * 4 + 1},%rope{ch * 4 + 2},%rope{ch * 4 + 3}"
        lines.append(
            f"  add.u32 %t3, %r_lshr3, {ch * 4};\n"
            f"  shfl.sync.idx.b32 %t0, {tid_reg}, %t3, 31, 0xffffffff;\n"
            "  max.s32 %t0, %t0, 0;\n"
            "  shr.u32 %t1, %t0, %r_pshift;\n"
            "  and.b32 %t2, %t0, %r_pmask;\n"
            "  mad.wide.u32 %rd0, %t1, %r_pstride32, %rd_cptr_rope;\n"
            f"  mad.wide.u32 %rd1, %t2, {row_b}, %rd0;\n"
            f"  ld.global.v4.u32 {{{rp}}}, [%rd1];"
        )
        if mode_m1:
            lines.append(
                "  mad.wide.u32 %rd0, %t1, %r_pstride32, %rd_cptr_sc;\n"
                "  mad.wide.u32 %rd0, %t2, 8, %rd0;\n"
                f"  ld.global.u8 %sc{ch}, [%rd0];"
            )
        else:
            lines.append(
                f"  add.u32 %t3, %r_lshr2_m3, {ch * 4};\n"
                f"  shfl.sync.idx.b32 %t0, {tid_reg}, %t3, 31, 0xffffffff;\n"
                "  max.s32 %t0, %t0, 0;\n"
                "  shr.u32 %t1, %t0, %r_pshift;\n"
                "  and.b32 %t2, %t0, %r_pmask;\n"
                "  mad.wide.u32 %rd0, %t1, %r_pstride32, %rd_cptr_sc;\n"
                "  mad.wide.u32 %rd0, %t2, 656, %rd0;\n"
                f"  ld.global.u32 %sc{ch}, [%rd0];"
            )


def _emit_dequant4(
    lines: list[str], raw_reg: str, sc_bf2_reg: str, o0: str, o1: str
) -> None:
    """Dequantize 4 packed E4M3 bytes into 4 BF16 values scaled by sc_bf2_reg."""
    lines.append(
        f"  ppu.and.b32 %dq_t0, {raw_reg}, 0x007F007F;\n"
        f"  ppu.and.b32 %dq_t1, {raw_reg}, 0x7F007F00;\n"
        "  ppu.shl.b32 %dq_x, %dq_t0, 4;\n"
        "  ppu.shr.b32 %dq_y, %dq_t1, 4;\n"
        "  ppu.add.u32 %dq_x, %dq_x, 0x3C003C00;\n"
        "  ppu.add.u32 %dq_y, %dq_y, 0x3C003C00;\n"
        "  ppu.fma.rn.bf16x2 %dq_t, %dq_x, %dq_two, %dq_eps;\n"
        "  ppu.min.bf16x2 %dq_x, %dq_t, %dq_x;\n"
        "  ppu.fma.rn.bf16x2 %dq_t, %dq_y, %dq_two, %dq_eps;\n"
        "  ppu.min.bf16x2 %dq_y, %dq_t, %dq_y;\n"
        f"  ppu.mul.rn.bf16x2 %dq_x, %dq_x, {sc_bf2_reg};\n"
        f"  ppu.mul.rn.bf16x2 %dq_y, %dq_y, {sc_bf2_reg};\n"
        f"  ppu.and.b32 %dq_s0, {raw_reg}, 0x00800080;\n"
        f"  ppu.and.b32 %dq_s1, {raw_reg}, 0x80008000;\n"
        "  ppu.shl.b32 %dq_s0, %dq_s0, 8;\n"
        "  ppu.xor.b32 %dq_x, %dq_x, %dq_s0;\n"
        "  ppu.xor.b32 %dq_y, %dq_y, %dq_s1;\n"
        f"  ppu.prmt.b32 {o0}, %dq_x, %dq_y, 0x5410;\n"
        f"  ppu.prmt.b32 {o1}, %dq_x, %dq_y, 0x7632;"
    )


def _emit_dequant_tile(lines: list[str], mode_m1: bool, sm_kr: int) -> None:
    """Dequantize 8 tokens per warp into swizzled SMEM (chunk 0 then chunk 1)."""
    for ch in range(2):
        if not mode_m1:
            lines.append(
                f"  mov.b32 %f0, %sc{ch};\n"
                "  ppu.cvt.rn.bf16.f32 %h0, %f0;\n"
                "  cvt.u32.u16 %t0, %h0;\n"
                "  shl.b32 %t1, %t0, 16;\n"
                f"  or.b32 %sc{ch}, %t0, %t1;"
            )
        else:
            lines.append(
                f"  and.b32 %t0, %sc{ch}, 255;\n"
                "  setp.eq.u32 %p1, %t0, 0;\n"
                "  shl.b32 %t1, %t0, 7;\n"
                "  selp.u32 %t0, 64, %t1, %p1;\n"
                "  shl.b32 %t1, %t0, 16;\n"
                f"  or.b32 %sc{ch}, %t0, %t1;"
            )
        for jj in range(4):
            j = ch * 4 + jj
            lines.append(
                f"  shfl.sync.idx.b32 %t0, %r_cur_tid, {j}, 31, 0xffffffff;\n"
                "  setp.ge.s32 %p0, %t0, 0;\n"
                f"  add.u32 %t3, %r_dq_ph0, {j * 16};\n"
                "  xor.b32 %t5, %r_lane32, %t3;\n"
                f"  add.u32 %r_addr2, %r_dq_row0, {j * 1024};\n"
                "  add.u32 %r_addr, %r_addr2, %t5;\n"
                "  xor.b32 %t5, %t5, 16;\n"
                "  add.u32 %r_addr2, %r_addr2, %t5;"
            )
            if not mode_m1:
                lines.append(
                    f"  add.u32 %t2, %r_lshr3, {jj * 4};\n"
                    f"  shfl.sync.idx.b32 %t0, %sc{ch}, %t2, 31, 0xffffffff;\n"
                    "  selp.u32 %t0, %t0, 0, %p0;"
                )
            else:
                lines.append(
                    "  selp.u32 %t2, %lane, 0, %p_m1_l28;\n"
                    "  shr.u32 %t2, %t2, 2;\n"
                    f"  add.u32 %t2, %t2, {jj * 8};\n"
                    f"  shfl.sync.idx.b32 %t0, %sc{ch}, %t2, 31, 0xffffffff;\n"
                    f"  @!%p_m1_l28 bra L_M1DQ_SKIP_{j};\n"
                    "  selp.u32 %t0, %t0, 0, %p0;"
                )
            _emit_dequant4(lines, f"%raw{j * 4}", "%t0", "%o0", "%o1")
            _emit_dequant4(lines, f"%raw{j * 4 + 1}", "%t0", "%o2", "%o3")
            lines.append("  st.shared.v4.u32 [%r_addr], {%o0,%o1,%o2,%o3};")
            _emit_dequant4(lines, f"%raw{j * 4 + 2}", "%t0", "%o0", "%o1")
            _emit_dequant4(lines, f"%raw{j * 4 + 3}", "%t0", "%o2", "%o3")
            lines.append("  st.shared.v4.u32 [%r_addr2], {%o0,%o1,%o2,%o3};")
            if mode_m1:
                lines.append(f"L_M1DQ_SKIP_{j}:")
        lines.append(
            f"  add.u32 %t0, %r_lshr3, {ch * 4};\n"
            "  shfl.sync.idx.b32 %t1, %r_cur_tid, %t0, 31, 0xffffffff;\n"
            "  setp.ge.s32 %p0, %t1, 0;\n"
            "  selp.u32 %t2, 0xFFFFFFFF, 0, %p0;\n"
            f"  and.b32 %o0, %rope{ch * 4}, %t2;\n"
            f"  and.b32 %o1, %rope{ch * 4 + 1}, %t2;\n"
            f"  and.b32 %o2, %rope{ch * 4 + 2}, %t2;\n"
            f"  and.b32 %o3, %rope{ch * 4 + 3}, %t2;"
        )
        if not mode_m1:
            lines.append(
                "  add.u32 %t0, %r_tbase, %t0;\n"
                "  shl.b32 %t1, %t0, 7;\n"
                "  and.b32 %t2, %t0, 7;\n"
                "  shl.b32 %t2, %t2, 4;\n"
                "  shl.b32 %t3, %r_crope, 4;\n"
                "  xor.b32 %t3, %t3, %t2;\n"
                f"  add.u32 %r_addr, %sm, {sm_kr};\n"
                "  add.u32 %r_addr, %r_addr, %t1;\n"
                "  add.u32 %r_addr, %r_addr, %t3;\n"
                "  st.shared.v4.u32 [%r_addr], {%o0,%o1,%o2,%o3};"
            )
        else:
            lines.append(
                "  shl.b32 %t1, %t0, 10;\n"
                "  shl.b32 %t2, %t0, 4;\n"
                "  add.u32 %t2, %r_dq_ph0, %t2;\n"
                "  shl.b32 %t3, %r_crope, 4;\n"
                "  add.u32 %t3, %t3, 896;\n"
                "  xor.b32 %t3, %t3, %t2;\n"
                "  add.u32 %r_addr, %r_dq_row0, %t1;\n"
                "  add.u32 %r_addr, %r_addr, %t3;\n"
                "  st.shared.v4.u32 [%r_addr], {%o0,%o1,%o2,%o3};"
            )


def _emit_qk_gemm(lines: list[str], mode_m1: bool) -> None:
    """Emit ping-pong double-buffered QK^T GEMM (NoPE + optional V32 RoPE)."""
    mma_op = "ppu.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32"
    ldm_op = "ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16"
    s0_r = "%s00,%s01,%s02,%s03,%s04,%s05,%s06,%s07"
    s1_r = "%s10,%s11,%s12,%s13,%s14,%s15,%s16,%s17"
    for i in range(8):
        lines.append(f"  mov.f32 %s0{i}, 0f00000000; mov.f32 %s1{i}, 0f00000000;")
    lines.append(
        "  add.u32 %r_addr, %r_qrow_sm, %r_qdc0;\n"
        f"  {ldm_op} {{%qa_a0,%qa_a1,%qa_a2,%qa_a3}}, [%r_addr];\n"
        "  add.u32 %r_addr, %r_krow0_sm, %r_kdc0;\n"
        f"  {ldm_op} {{%kb0_a0,%kb0_a1,%kb0_a2,%kb0_a3}}, [%r_addr];\n"
        "  add.u32 %r_addr, %r_krow1_sm, %r_kdc1;\n"
        f"  {ldm_op} {{%kb1_a0,%kb1_a1,%kb1_a2,%kb1_a3}}, [%r_addr];\n"
        "  mov.u32 %r_k, 0;\n"
        "L_QK_LOOP:"
    )
    for u in range(8):
        cur, nxt = ("a", "b") if (u % 2 == 0) else ("b", "a")
        qa_c = f"%qa_{cur}0,%qa_{cur}1,%qa_{cur}2,%qa_{cur}3"
        qa_n = f"%qa_{nxt}0,%qa_{nxt}1,%qa_{nxt}2,%qa_{nxt}3"
        kb0_c = f"%kb0_{cur}0,%kb0_{cur}1,%kb0_{cur}2,%kb0_{cur}3"
        kb0_n = f"%kb0_{nxt}0,%kb0_{nxt}1,%kb0_{nxt}2,%kb0_{nxt}3"
        kb1_c = f"%kb1_{cur}0,%kb1_{cur}1,%kb1_{cur}2,%kb1_{cur}3"
        kb1_n = f"%kb1_{nxt}0,%kb1_{nxt}1,%kb1_{nxt}2,%kb1_{nxt}3"
        if u < 7:
            lines.append(
                f"  add.u32 %t0, %r_k, {(u + 1) * 32};\n"
                "  xor.b32 %t1, %t0, %r_qdc0; add.u32 %r_addr, %r_qrow_sm, %t1;\n"
                f"  {ldm_op} {{{qa_n}}}, [%r_addr];\n"
                "  xor.b32 %t1, %t0, %r_kdc0; add.u32 %r_addr, %r_krow0_sm, %t1;\n"
                f"  {ldm_op} {{{kb0_n}}}, [%r_addr];\n"
                "  xor.b32 %t1, %t0, %r_kdc1; add.u32 %r_addr, %r_krow1_sm, %t1;\n"
                f"  {ldm_op} {{{kb1_n}}}, [%r_addr];\n"
                f"  {mma_op} {{{s0_r}}}, {{{qa_c}}}, {{{kb0_c}}}, {{{s0_r}}};\n"
                f"  {mma_op} {{{s1_r}}}, {{{qa_c}}}, {{{kb1_c}}}, {{{s1_r}}};"
            )
        else:
            lines.append(
                "  add.u32 %r_k, %r_k, 256; setp.lt.u32 %p0, %r_k, 1024; @!%p0 bra L_QK_LAST;\n"
                "  xor.b32 %t1, %r_k, %r_qdc0; add.u32 %r_addr, %r_qrow_sm, %t1;\n"
                f"  {ldm_op} {{{qa_n}}}, [%r_addr];\n"
                "  xor.b32 %t1, %r_k, %r_kdc0; add.u32 %r_addr, %r_krow0_sm, %t1;\n"
                f"  {ldm_op} {{{kb0_n}}}, [%r_addr];\n"
                "  xor.b32 %t1, %r_k, %r_kdc1; add.u32 %r_addr, %r_krow1_sm, %t1;\n"
                f"  {ldm_op} {{{kb1_n}}}, [%r_addr];\n"
                f"  {mma_op} {{{s0_r}}}, {{{qa_c}}}, {{{kb0_c}}}, {{{s0_r}}};\n"
                f"  {mma_op} {{{s1_r}}}, {{{qa_c}}}, {{{kb1_c}}}, {{{s1_r}}};\n"
                "  bra L_QK_LOOP;\n"
                "L_QK_LAST:\n"
                f"  {mma_op} {{{s0_r}}}, {{{qa_c}}}, {{{kb0_c}}}, {{{s0_r}}};\n"
                f"  {mma_op} {{{s1_r}}}, {{{qa_c}}}, {{{kb1_c}}}, {{{s1_r}}};"
            )

    if mode_m1:
        return

    lines.append(
        "  add.u32 %r_addr, %r_qrrow_sm, %r_qrdc0;\n"
        f"  {ldm_op} {{%qa_a0,%qa_a1,%qa_a2,%qa_a3}}, [%r_addr];\n"
        "  add.u32 %r_addr, %r_krrow0_sm, %r_krdc0;\n"
        f"  {ldm_op} {{%kb0_a0,%kb0_a1,%kb0_a2,%kb0_a3}}, [%r_addr];\n"
        "  add.u32 %r_addr, %r_krrow1_sm, %r_krdc0;\n"
        f"  {ldm_op} {{%kb1_a0,%kb1_a1,%kb1_a2,%kb1_a3}}, [%r_addr];"
    )
    for rk in range(4):
        cur, nxt = ("a", "b") if (rk % 2 == 0) else ("b", "a")
        qa_c = f"%qa_{cur}0,%qa_{cur}1,%qa_{cur}2,%qa_{cur}3"
        qa_n = f"%qa_{nxt}0,%qa_{nxt}1,%qa_{nxt}2,%qa_{nxt}3"
        kb0_c = f"%kb0_{cur}0,%kb0_{cur}1,%kb0_{cur}2,%kb0_{cur}3"
        kb0_n = f"%kb0_{nxt}0,%kb0_{nxt}1,%kb0_{nxt}2,%kb0_{nxt}3"
        kb1_c = f"%kb1_{cur}0,%kb1_{cur}1,%kb1_{cur}2,%kb1_{cur}3"
        kb1_n = f"%kb1_{nxt}0,%kb1_{nxt}1,%kb1_{nxt}2,%kb1_{nxt}3"
        if rk < 3:
            cb = (rk + 1) * 32
            lines.append(
                f"  xor.b32 %t1, %r_qrdc0, {cb}; add.u32 %r_addr, %r_qrrow_sm, %t1;\n"
                f"  {ldm_op} {{{qa_n}}}, [%r_addr];\n"
                f"  xor.b32 %t1, %r_krdc0, {cb}; add.u32 %r_addr, %r_krrow0_sm, %t1;\n"
                f"  {ldm_op} {{{kb0_n}}}, [%r_addr];\n"
                "  add.u32 %r_addr, %r_krrow1_sm, %t1;\n"
                f"  {ldm_op} {{{kb1_n}}}, [%r_addr];"
            )
        lines.append(
            f"  {mma_op} {{{s0_r}}}, {{{qa_c}}}, {{{kb0_c}}}, {{{s0_r}}};\n"
            f"  {mma_op} {{{s1_r}}}, {{{qa_c}}}, {{{kb1_c}}}, {{{s1_r}}};"
        )


def _emit_softmax_and_rescale(lines: list[str]) -> None:
    """Emit online softmax reduction, batched SFU ex2, step+2 ID fetch, and acc rescale."""
    lines.append("  mov.f32 %f0, 0fFF800000; mov.f32 %f1, 0fFF800000;")
    for nt in range(2):
        sp = f"%s{nt}"
        for i in range(4):
            lines.append(
                f"  setp.ne.u32 %p0, %mv{nt * 4 + i}, 0;\n"
                f"  mul.f32 {sp}{i}, {sp}{i}, %f_scale;\n"
                f"  mul.f32 {sp}{4 + i}, {sp}{4 + i}, %f_scale;\n"
                f"  selp.f32 {sp}{i}, {sp}{i}, 0fFF800000, %p0;\n"
                f"  selp.f32 {sp}{4 + i}, {sp}{4 + i}, 0fFF800000, %p0;\n"
                f"  max.f32 %f0, %f0, {sp}{i};\n"
                f"  max.f32 %f1, %f1, {sp}{4 + i};"
            )
    for mr in ("%f0", "%f1"):
        lines.append(
            f"  xor.b32 %t0, %lane, 1; shfl.sync.idx.b32 %f2, {mr}, %t0, 31, 0xffffffff; max.f32 {mr}, {mr}, %f2;\n"
            f"  xor.b32 %t0, %lane, 2; shfl.sync.idx.b32 %f2, {mr}, %t0, 31, 0xffffffff; max.f32 {mr}, {mr}, %f2;"
        )
    lines.append(
        "  setp.eq.u32 %p0, %quad, 0; @!%p0 bra L_REDM_SKIP;\n"
        "  st.shared.f32 [%r_redm_st], %f0; st.shared.f32 [%r_redm_st+128], %f1;\n"
        "L_REDM_SKIP:\n"
        "  bar.sync 0;"
    )
    for mi, ms, al, off in [("%m0", "%fms0", "%fa0", 0), ("%m1", "%fms1", "%fa1", 128)]:
        lines.append(
            f"  mov.f32 %f0, {mi};\n"
            f"  ld.shared.f32 %f1, [%r_redm_ld+{off + 0}]; max.f32 %f0, %f0, %f1;\n"
            f"  ld.shared.f32 %f1, [%r_redm_ld+{off + 4}]; max.f32 %f0, %f0, %f1;\n"
            f"  ld.shared.f32 %f1, [%r_redm_ld+{off + 8}]; max.f32 %f0, %f0, %f1;\n"
            f"  ld.shared.f32 %f1, [%r_redm_ld+{off + 12}]; max.f32 %f0, %f0, %f1;\n"
            f"  setp.eq.f32 %p0, %f0, 0fFF800000; selp.f32 {ms}, 0f00000000, %f0, %p0;\n"
            f"  setp.eq.f32 %p1, {mi}, 0fFF800000; sub.f32 %f2, {mi}, {ms};\n"
            f"  ex2.approx.ftz.f32 %f2, %f2; selp.f32 {al}, 0f00000000, %f2, %p1; mov.f32 {mi}, %f0;"
        )

    lines.append("  mov.f32 %fps0, 0f00000000; mov.f32 %fps1, 0f00000000;")
    for nt in range(2):
        sp = f"%s{nt}"
        for i in range(4):
            lines.append(
                f"  setp.eq.f32 %p_e{i}, {sp}{i}, 0fFF800000; sub.f32 %f{i}, {sp}{i}, %fms0;"
            )
        for i in range(4):
            lines.append(
                f"  setp.eq.f32 %p_e{4 + i}, {sp}{4 + i}, 0fFF800000; sub.f32 %f{4 + i}, {sp}{4 + i}, %fms1;"
            )
        for i in range(8):
            lines.append(f"  ex2.approx.ftz.f32 %f{i}, %f{i};")
        for i in range(8):
            lines.append(f"  selp.f32 %f{i}, 0f00000000, %f{i}, %p_e{i};")
        lines.append(
            "  ppu.cvt.rn.bf16x2.f32 %o0, %f1, %f0; ppu.cvt.rn.bf16x2.f32 %o1, %f3, %f2;\n"
            "  ppu.cvt.rn.bf16x2.f32 %o2, %f5, %f4; ppu.cvt.rn.bf16x2.f32 %o3, %f7, %f6;\n"
            f"  st.shared.v4.u32 [%r_p_st_base+{nt * 512}], {{%o0,%o1,%o2,%o3}};\n"
            "  add.f32 %f0, %f0, %f1; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2; add.f32 %fps0, %fps0, %f0;\n"
            "  add.f32 %f4, %f4, %f5; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6; add.f32 %fps1, %fps1, %f4;"
        )
    for ps in ("%fps0", "%fps1"):
        lines.append(
            f"  xor.b32 %t0, %lane, 1; shfl.sync.idx.b32 %f0, {ps}, %t0, 31, 0xffffffff; add.f32 {ps}, {ps}, %f0;\n"
            f"  xor.b32 %t0, %lane, 2; shfl.sync.idx.b32 %f0, {ps}, %t0, 31, 0xffffffff; add.f32 {ps}, {ps}, %f0;"
        )
    lines.append(
        "  setp.eq.u32 %p0, %quad, 0; @!%p0 bra L_REDL_SKIP;\n"
        "  st.shared.f32 [%r_redl_st], %fps0; st.shared.f32 [%r_redl_st+128], %fps1;\n"
        "L_REDL_SKIP:\n"
        "  add.u32 %t4, %r_rlo, %r_step; add.u32 %t4, %t4, 2;"
    )
    # Fetch step+2 token IDs BEFORE Barrier #3 so zero vldcnt waits precede PV.
    _emit_fetch_ids(lines, "%t4", "%r_after_tid", "L_FID2")
    for k in range(8):
        for i in range(4):
            lines.append(
                f"  mul.f32 %acc{k * 8 + i}, %acc{k * 8 + i}, %fa0;"
                f" mul.f32 %acc{k * 8 + 4 + i}, %acc{k * 8 + 4 + i}, %fa1;"
            )


def _emit_pv_gemm(lines: list[str]) -> None:
    """Emit ping-pong double-buffered PV GEMM overlapped with next-tile prefetch."""
    mma_op = "ppu.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32"
    ldm_tr = "ppu.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
    for li, al, off in [("%l0", "%fa0", 0), ("%l1", "%fa1", 128)]:
        lines.append(
            f"  ld.shared.f32 %f0, [%r_redl_ld+{off + 0}];\n"
            f"  ld.shared.f32 %f1, [%r_redl_ld+{off + 4}]; add.f32 %f0, %f0, %f1;\n"
            f"  ld.shared.f32 %f1, [%r_redl_ld+{off + 8}]; add.f32 %f0, %f0, %f1;\n"
            f"  ld.shared.f32 %f1, [%r_redl_ld+{off + 12}]; add.f32 %f0, %f0, %f1;\n"
            f"  fma.rn.f32 {li}, {li}, {al}, %f0;"
        )
    lines.append(
        "  add.u32 %r_addr, %r_pv_row_base, %r_pv_base_xor;\n"
        f"  {ldm_tr} {{%vb_a0,%vb_a1,%vb_a2,%vb_a3}}, [%r_addr];\n"
        "  mov.u32 %r_j, 0;\n"
        "L_PV_LOOP:"
    )
    for u in range(2):
        lines.append(
            f"  add.u32 %t1, %r_j, {u}; shl.b32 %t0, %t1, 9; add.u32 %r_addr, %r_p_ld_base, %t0;\n"
            "  ld.shared.v4.u32 {%paj0,%paj1,%paj2,%paj3}, [%r_addr];\n"
            "  shl.b32 %t2, %t1, 14; add.u32 %r_addr2, %r_pv_row_base, %t2;\n"
            "  and.b32 %t3, %t1, 3; shl.b32 %t3, %t3, 8; xor.b32 %t3, %r_pv_base_xor, %t3;"
        )
        for k in range(8):
            cur, nxt = ("a", "b") if (k % 2 == 0) else ("b", "a")
            vb_c = f"%vb_{cur}0,%vb_{cur}1,%vb_{cur}2,%vb_{cur}3"
            vb_n = f"%vb_{nxt}0,%vb_{nxt}1,%vb_{nxt}2,%vb_{nxt}3"
            a_r = ",".join(f"%acc{k * 8 + i}" for i in range(8))
            paj = "%paj0,%paj1,%paj2,%paj3"
            if k < 7:
                lines.append(
                    f"  xor.b32 %t4, %t3, {(k + 1) * 32}; add.u32 %r_addr, %r_addr2, %t4;\n"
                    f"  {ldm_tr} {{{vb_n}}}, [%r_addr];\n"
                    f"  {mma_op} {{{a_r}}}, {{{paj}}}, {{{vb_c}}}, {{{a_r}}};"
                )
            elif u == 0:
                lines.append(
                    "  add.u32 %t1, %r_j, 1; shl.b32 %t2, %t1, 14; add.u32 %r_addr, %r_pv_row_base, %t2;\n"
                    "  and.b32 %t4, %t1, 3; shl.b32 %t4, %t4, 8;\n"
                    "  xor.b32 %t4, %r_pv_base_xor, %t4; add.u32 %r_addr, %r_addr, %t4;\n"
                    f"  {ldm_tr} {{{vb_n}}}, [%r_addr];\n"
                    f"  {mma_op} {{{a_r}}}, {{{paj}}}, {{{vb_c}}}, {{{a_r}}};"
                )
            else:
                lines.append(
                    "  add.u32 %r_j, %r_j, 2; setp.lt.u32 %p0, %r_j, 8; @!%p0 bra L_PV_LAST;\n"
                    "  shl.b32 %t2, %r_j, 14; add.u32 %r_addr, %r_pv_row_base, %t2;\n"
                    "  and.b32 %t4, %r_j, 3; shl.b32 %t4, %t4, 8;\n"
                    "  xor.b32 %t4, %r_pv_base_xor, %t4; add.u32 %r_addr, %r_addr, %t4;\n"
                    f"  {ldm_tr} {{{vb_n}}}, [%r_addr];\n"
                    f"  {mma_op} {{{a_r}}}, {{{paj}}}, {{{vb_c}}}, {{{a_r}}};\n"
                    "  bra L_PV_LOOP;\n"
                    "L_PV_LAST:\n"
                    f"  {mma_op} {{{a_r}}}, {{{paj}}}, {{{vb_c}}}, {{{a_r}}};"
                )


def _emit_epilogue(lines: list[str], has_sink: bool, whole_req: bool) -> None:
    """Write normalized BF16 output (+ LSE + optional sink) or FP32 partial buffers."""
    if not whole_req:
        lines.append(
            "  setp.eq.s32 %p0, %r_lo, 0; setp.eq.s32 %p1, %r_hi, %r_tot_tiles;"
            " and.pred %p0, %p0, %p1; @!%p0 bra L_EPI_PART;"
        )
    lines.append(
        "  ld.shared.u64 %rd_cptr, [%sm_parm+72];\n"
        "  ld.shared.u64 %rd_cptr_nope, [%sm_parm+80]; ld.shared.u64 %rd_ids, [%sm_parm+88];\n"
        "  mul.lo.u32 %t5, %r_b, %r_th; mad.wide.u32 %rd_cptr, %t5, 1024, %rd_cptr;\n"
        "  mad.wide.u32 %rd_cptr_nope, %t5, 4, %rd_cptr_nope;"
    )
    for rr, (mi, li, h_off) in enumerate([("%m0", "%l0", 0), ("%m1", "%l1", 8)]):
        lines.append(
            f"  shl.b32 %t0, %hm, 4; add.u32 %t0, %t0, %lr; add.u32 %t0, %t0, {h_off};\n"
            f"  setp.gt.f32 %p_nonempty, {li}, 0f00000000; div.rn.f32 %f_inv, 0f3f800000, {li};\n"
            "  selp.f32 %f_inv, %f_inv, 0f00000000, %p_nonempty;\n"
            f"  lg2.approx.ftz.f32 %f0, {li}; add.f32 %f0, {mi}, %f0;\n"
            "  mul.f32 %f_nat, %f0, 0f3F317218; selp.f32 %f_nat, %f_nat, 0f7F800000, %p_nonempty;"
        )
        if has_sink:
            lines.append(
                f"  @!%p_nonempty bra L_SINK_SKIP_{rr};\n"
                "  mad.wide.u32 %rd0, %t0, 4, %rd_ids; ld.global.f32 %f1, [%rd0];\n"
                "  setp.eq.f32 %p0, %f1, 0f7F800000; setp.eq.f32 %p1, %f1, 0fFF800000;\n"
                "  sub.f32 %f2, %f1, %f_nat; mul.f32 %f2, %f2, 0f3FB8AA3B; ex2.approx.ftz.f32 %f2, %f2;\n"
                "  add.f32 %f2, %f2, 0f3F800000; div.rn.f32 %f2, 0f3F800000, %f2;\n"
                "  selp.f32 %f2, 0f3F800000, %f2, %p1; selp.f32 %f2, 0f00000000, %f2, %p0;\n"
                "  mul.f32 %f_inv, %f_inv, %f2;\n"
                f"L_SINK_SKIP_{rr}:"
            )
        lines.append(
            f"  or.b32 %t1, %wn, %quad; setp.eq.u32 %p0, %t1, 0; @!%p0 bra L_WLSE_SKIP_{rr};\n"
            "  mad.wide.u32 %rd0, %t0, 4, %rd_cptr_nope; st.global.f32 [%rd0], %f_nat;\n"
            f"L_WLSE_SKIP_{rr}:\n"
            "  mad.wide.u32 %rd0, %t0, 1024, %rd_cptr; shl.b32 %t1, %wn, 8; shl.b32 %t2, %quad, 1;\n"
            "  add.u32 %t1, %t1, %t2; cvt.u64.u32 %rd1, %t1; add.u64 %rd0, %rd0, %rd1;"
        )
        for k in range(8):
            for i in range(4):
                off_b = (k * 16 + i * 4) * 2
                lines.append(
                    f"  mul.f32 %f0, %acc{k * 8 + rr * 4 + i}, %f_inv;"
                    f" ppu.cvt.rn.bf16.f32 %h0, %f0; st.global.u16 [%rd0+{off_b}], %h0;"
                )
    if whole_req:
        return
    lines.append(
        "  bra L_EPI_DONE;\n"
        "L_EPI_PART:\n"
        "  setp.eq.s32 %p0, %r_b, %r_first; selp.s32 %t5, %r_fslot, %r_lslot, %p0; mul.lo.u32 %t5, %t5, %r_th;\n"
        "  ld.shared.u64 %rd_cptr, [%sm_parm+56]; ld.shared.u64 %rd_cptr_nope, [%sm_parm+64];\n"
        "  mad.wide.u32 %rd_cptr, %t5, 2048, %rd_cptr; mad.wide.u32 %rd_cptr_nope, %t5, 4, %rd_cptr_nope;"
    )
    for rr, (mi, li, h_off) in enumerate([("%m0", "%l0", 0), ("%m1", "%l1", 8)]):
        lines.append(
            f"  shl.b32 %t0, %hm, 4; add.u32 %t0, %t0, %lr; add.u32 %t0, %t0, {h_off};\n"
            f"  setp.gt.f32 %p_nonempty, {li}, 0f00000000; div.rn.f32 %f_inv, 0f3f800000, {li};\n"
            "  selp.f32 %f_inv, %f_inv, 0f00000000, %p_nonempty;\n"
            f"  lg2.approx.ftz.f32 %f0, {li}; add.f32 %f0, {mi}, %f0;\n"
            "  selp.f32 %f_nat, %f0, 0fFF800000, %p_nonempty;\n"
            f"  or.b32 %t1, %wn, %quad; setp.eq.u32 %p0, %t1, 0; @!%p0 bra L_PLSE_SKIP_{rr};\n"
            "  mad.wide.u32 %rd0, %t0, 4, %rd_cptr_nope; st.global.f32 [%rd0], %f_nat;\n"
            f"L_PLSE_SKIP_{rr}:\n"
            "  mad.wide.u32 %rd0, %t0, 2048, %rd_cptr; shl.b32 %t1, %wn, 9; shl.b32 %t2, %quad, 2;\n"
            "  add.u32 %t1, %t1, %t2; cvt.u64.u32 %rd1, %t1; add.u64 %rd0, %rd0, %rd1;"
        )
        for k in range(8):
            for i in range(4):
                off_b = (k * 16 + i * 4) * 4
                lines.append(
                    f"  mul.f32 %f0, %acc{k * 8 + rr * 4 + i}, %f_inv;"
                    f" st.global.f32 [%rd0+{off_b}], %f0;"
                )
    lines.append("L_EPI_DONE:")


@lru_cache(maxsize=16)
def _build_fp8_cta_ptx(
    mode_m1: bool, has_extra: bool, has_sink: bool, whole_req: bool
) -> str:
    """Build PPU PTX for one CTA's BN=128 request loop (zero external compiler)."""
    q_rope_b = 0 if mode_m1 else 8192
    kr_b = 0 if mode_m1 else 16384
    sm_qr = 65536
    sm_kv = sm_qr + q_rope_b
    sm_kr = sm_kv + 131072
    sm_p = sm_kr + kr_b
    sm_redm = sm_p + 16384
    sm_redl = sm_redm + 1024
    sm_val = sm_redl + 1024
    dqk_b = 1024 if mode_m1 else 1152

    lines = [
        "{\n"
        "  .reg .u32 %tid, %warp, %lane, %lr, %quad, %hm, %wn, %sm, %sm_parm;\n"
        "  .reg .u32 %r_ldm_r, %r_ldm_c16, %r_tr_r, %r_tr_c16;\n"
        "  .reg .u32 %r_tbase, %r_tbase_l7, %r_lshr3, %r_lshr2_m3, %r_crope;\n"
        "  .reg .u32 %r_dq_row0, %r_dq_ph0, %r_lane32, %r_p_st_base, %r_p_ld_base;\n"
        "  .reg .u32 %r_redm_st, %r_redl_st, %r_redm_ld, %r_redl_ld, %r_val_ld0;\n"
        "  .reg .u32 %r_qrow_sm, %r_qdc0, %r_krow0_sm, %r_kdc0, %r_krow1_sm, %r_kdc1;\n"
        "  .reg .u32 %r_qrrow_sm, %r_qrdc0, %r_krrow0_sm, %r_krdc0, %r_krrow1_sm;\n"
        "  .reg .u32 %r_pv_base_xor, %r_pv_row_base;\n"
        "  .reg .u32 %r_b, %r_first, %r_last, %r_ftile, %r_ltile, %r_fslot, %r_lslot, %r_th;\n"
        "  .reg .u32 %r_lo, %r_hi, %r_main_tiles, %r_tot_tiles, %r_mlen, %r_elen, %r_pass;\n"
        "  .reg .u32 %r_rlo, %r_rhi, %r_nsteps, %r_step, %r_vslot;\n"
        "  .reg .u32 %r_lim_topk, %r_lim_len, %r_lim_cache, %r_pshift, %r_pmask, %r_pstride32;\n"
        "  .reg .u32 %r_cur_tid, %r_next_tid, %r_after_tid;\n"
        "  .reg .u32 %t0, %t1, %t2, %t3, %t4, %t5, %r_addr, %r_addr2, %r_k, %r_j;\n"
        "  .reg .u32 %dq_t0, %dq_t1, %dq_x, %dq_y, %dq_s0, %dq_s1, %dq_two, %dq_eps, %dq_t;\n"
        "  .reg .u32 %raw<32>, %rope<8>, %sc<2>;\n"
        "  .reg .u32 %qa_a<4>, %qa_b<4>, %kb0_a<4>, %kb0_b<4>, %kb1_a<4>, %kb1_b<4>;\n"
        "  .reg .u32 %paj<4>, %vb_a<4>, %vb_b<4>, %o<4>, %mv<8>;\n"
        "  .reg .u16 %h0;\n"
        "  .reg .u64 %rd0, %rd1, %rd_cptr, %rd_cptr_nope, %rd_cptr_rope, %rd_cptr_sc, %rd_ids, %rd_qreq;\n"
        "  .reg .u64 %rd_nope_loff, %rd_rope_loff, %rd_sc_loff;\n"
        "  .reg .f32 %acc<64>, %s0<8>, %s1<8>, %m0, %m1, %l0, %l1;\n"
        "  .reg .f32 %f_scale, %f0, %f1, %f2, %f3, %f4, %f5, %f6, %f7;\n"
        "  .reg .f32 %fa0, %fa1, %fms0, %fms1, %fps0, %fps1, %f_inv, %f_nat;\n"
        "  .reg .pred %p0, %p1, %p_m1_l28, %p_nonempty, %p_e<8>;\n"
        "  mov.u32 %tid, $1; mov.u32 %sm, $2;\n"
        f"  add.u32 %sm_parm, %sm, {_SM_PARM_BYTES};\n"
        "  shr.u32 %warp, %tid, 5; and.b32 %lane, %tid, 31;\n"
        "  shr.u32 %lr, %lane, 2; and.b32 %quad, %lane, 3;\n"
        "  shr.u32 %hm, %warp, 2; and.b32 %wn, %warp, 3;\n"
        "  shl.b32 %r_tbase, %warp, 3; and.b32 %r_crope, %lane, 7;\n"
        "  add.u32 %r_tbase_l7, %r_tbase, %r_crope; shr.u32 %r_lshr3, %lane, 3;\n"
        "  shr.u32 %t0, %lane, 2; and.b32 %r_lshr2_m3, %t0, 3;\n"
        "  ppu.mov.b32 %dq_two, 0x40004000; ppu.mov.b32 %dq_eps, 0xBC80BC80;\n"
        "  setp.lt.u32 %p_m1_l28, %lane, 28;\n"
        "  shl.b32 %r_lane32, %lane, 5; shl.b32 %t0, %r_tbase, 10;\n"
        f"  add.u32 %r_dq_row0, %sm, {sm_kv}; add.u32 %r_dq_row0, %r_dq_row0, %t0;\n"
        "  and.b32 %t0, %r_tbase, 63; shl.b32 %r_dq_ph0, %t0, 4;\n"
        "  shl.b32 %t0, %hm, 3; shl.b32 %t1, %t0, 5; add.u32 %t1, %t1, %lane; shl.b32 %t1, %t1, 4;\n"
        f"  add.u32 %r_p_ld_base, %sm, {sm_p}; add.u32 %r_p_ld_base, %r_p_ld_base, %t1;\n"
        "  shl.b32 %t2, %wn, 10; add.u32 %r_p_st_base, %r_p_ld_base, %t2;\n"
        "  shl.b32 %t0, %hm, 4; add.u32 %t0, %t0, %lr; shl.b32 %t1, %t0, 4;\n"
        f"  add.u32 %r_redm_ld, %sm, {sm_redm}; add.u32 %r_redm_ld, %r_redm_ld, %t1;\n"
        f"  add.u32 %r_redl_ld, %sm, {sm_redl}; add.u32 %r_redl_ld, %r_redl_ld, %t1;\n"
        "  shl.b32 %t2, %wn, 2; add.u32 %r_redm_st, %r_redm_ld, %t2; add.u32 %r_redl_st, %r_redl_ld, %t2;\n"
        "  shl.b32 %t0, %wn, 5; add.u32 %t0, %t0, %quad; shl.b32 %t0, %t0, 2;\n"
        f"  add.u32 %r_val_ld0, %sm, {sm_val}; add.u32 %r_val_ld0, %r_val_ld0, %t0;"
    ]
    if mode_m1:
        lines.append(
            "  selp.u32 %t0, %lane, 0, %p_m1_l28; shl.b32 %t0, %t0, 4; cvt.u64.u32 %rd_nope_loff, %t0;\n"
            "  shl.b32 %t0, %r_crope, 4; add.u32 %t0, %t0, 448; cvt.u64.u32 %rd_rope_loff, %t0;\n"
            "  cvt.u64.u32 %rd_sc_loff, %r_crope;"
        )
    else:
        lines.append(
            "  shl.b32 %t0, %lane, 4; cvt.u64.u32 %rd_nope_loff, %t0;\n"
            "  shl.b32 %t0, %r_crope, 4; add.u32 %t0, %t0, 528; cvt.u64.u32 %rd_rope_loff, %t0;\n"
            "  shl.b32 %t0, %quad, 2; add.u32 %t0, %t0, 512; cvt.u64.u32 %rd_sc_loff, %t0;"
        )
    lines.append(
        "  and.b32 %t1, %lane, 16; shr.u32 %t1, %t1, 1; add.u32 %r_ldm_r, %r_crope, %t1;\n"
        "  and.b32 %r_ldm_c16, %lane, 8;\n"
        "  shr.u32 %t1, %r_crope, 1; and.b32 %t2, %r_crope, 1; shl.b32 %t2, %t2, 2; add.u32 %t1, %t1, %t2;\n"
        "  add.u32 %r_tr_r, %r_ldm_c16, %t1;\n"
        "  shr.u32 %t0, %lane, 4; shl.b32 %r_tr_c16, %t0, 3;\n"
        "  shl.b32 %t0, %hm, 4; add.u32 %t0, %t0, %r_ldm_r;\n"
        "  shl.b32 %t1, %t0, 10; add.u32 %r_qrow_sm, %sm, %t1;\n"
        "  and.b32 %t2, %t0, 15; shl.b32 %t2, %t2, 4; shl.b32 %t3, %r_ldm_c16, 1; xor.b32 %r_qdc0, %t3, %t2;"
    )
    if not mode_m1:
        lines.append(
            "  shl.b32 %t1, %t0, 7;\n"
            f"  add.u32 %r_qrrow_sm, %sm, {sm_qr}; add.u32 %r_qrrow_sm, %r_qrrow_sm, %t1;\n"
            "  and.b32 %t2, %t0, 7; shl.b32 %t2, %t2, 4; xor.b32 %r_qrdc0, %t3, %t2;"
        )
    lines.append(
        "  shl.b32 %t0, %wn, 5; add.u32 %t0, %t0, %r_ldm_r; shl.b32 %t1, %t0, 10;\n"
        f"  add.u32 %r_krow0_sm, %sm, {sm_kv}; add.u32 %r_krow0_sm, %r_krow0_sm, %t1;\n"
        "  and.b32 %t2, %t0, 63; shl.b32 %t2, %t2, 4; xor.b32 %r_kdc0, %t3, %t2;\n"
        "  add.u32 %r_krow1_sm, %r_krow0_sm, 16384;\n"
        "  add.u32 %t4, %t0, 16; and.b32 %t2, %t4, 63; shl.b32 %t2, %t2, 4; xor.b32 %r_kdc1, %t3, %t2;"
    )
    if not mode_m1:
        lines.append(
            "  shl.b32 %t1, %t0, 7;\n"
            f"  add.u32 %r_krrow0_sm, %sm, {sm_kr}; add.u32 %r_krrow0_sm, %r_krrow0_sm, %t1;\n"
            "  and.b32 %t2, %t0, 7; shl.b32 %t2, %t2, 4; xor.b32 %r_krdc0, %t3, %t2;\n"
            "  add.u32 %r_krrow1_sm, %r_krrow0_sm, 2048;"
        )
    lines.append(
        "  shl.b32 %t0, %wn, 8; shl.b32 %t1, %r_tr_c16, 1; xor.b32 %t0, %t0, %t1;\n"
        "  shl.b32 %t1, %r_tr_r, 4; xor.b32 %r_pv_base_xor, %t0, %t1;\n"
        "  shl.b32 %t0, %r_tr_r, 10;\n"
        f"  add.u32 %r_pv_row_base, %sm, {sm_kv}; add.u32 %r_pv_row_base, %r_pv_row_base, %t0;\n"
        "  bar.sync 0;\n"
        "  ld.shared.u32 %r_first, [%sm_parm+96];\n"
        "  ld.shared.u32 %r_ftile, [%sm_parm+100];\n"
        "  ld.shared.u32 %r_last, [%sm_parm+104];\n"
        "  ld.shared.u32 %r_ltile, [%sm_parm+108];\n"
        "  ld.shared.u32 %r_fslot, [%sm_parm+112];\n"
        "  ld.shared.u32 %r_lslot, [%sm_parm+116];\n"
        "  ld.shared.u32 %r_th, [%sm_parm+120];\n"
        "  ld.shared.f32 %f_scale, [%sm_parm+156];\n"
        "  mov.s32 %r_b, %r_first;\n"
        "L_REQ_LOOP:\n"
        "  setp.gt.s32 %p0, %r_b, %r_last;\n"
        "  @%p0 bra L_REQ_DONE;"
    )
    if mode_m1:
        lines.append(
            "  ld.shared.u64 %rd0, [%sm_parm+24]; mad.wide.u32 %rd0, %r_b, 4, %rd0; ld.global.s32 %r_mlen, [%rd0];\n"
            "  ld.shared.u32 %t0, [%sm_parm+128]; min.s32 %r_mlen, %r_mlen, %t0;\n"
            "  max.s32 %t1, %r_mlen, 1; add.s32 %t1, %t1, 127; shr.s32 %r_main_tiles, %t1, 7;\n"
            "  mov.s32 %r_tot_tiles, %r_main_tiles;"
        )
        if has_extra:
            lines.append(
                "  ld.shared.u64 %rd0, [%sm_parm+48];\n"
                "  mad.wide.u32 %rd0, %r_b, 4, %rd0; ld.global.s32 %r_elen, [%rd0];\n"
                "  ld.shared.u32 %t0, [%sm_parm+144]; min.s32 %r_elen, %r_elen, %t0;\n"
                "  max.s32 %t1, %r_elen, 0; add.s32 %t1, %t1, 127; shr.s32 %t1, %t1, 7;\n"
                "  add.s32 %r_tot_tiles, %r_tot_tiles, %t1;"
            )
    else:
        lines.append(
            "  ld.shared.u32 %r_mlen, [%sm_parm+128]; add.s32 %t1, %r_mlen, 127; shr.s32 %r_main_tiles, %t1, 7;\n"
            "  mov.s32 %r_tot_tiles, %r_main_tiles;"
        )
    lines.append(
        "  setp.eq.s32 %p0, %r_b, %r_first; selp.s32 %r_lo, %r_ftile, 0, %p0;\n"
        "  setp.eq.s32 %p0, %r_b, %r_last; selp.s32 %r_hi, %r_ltile, %r_tot_tiles, %p0;\n"
        "  ld.shared.u64 %rd_qreq, [%sm_parm+0]; mul.lo.u32 %t0, %r_b, %r_th;\n"
        f"  mad.wide.u32 %rd_qreq, %t0, {dqk_b}, %rd_qreq;"
    )
    for r in range(4):
        lines.append(
            f"  shl.b32 %t0, %warp, 2; add.u32 %t0, %t0, {r}; mad.wide.u32 %rd0, %t0, {dqk_b}, %rd_qreq;\n"
            "  shl.b32 %t1, %t0, 10; and.b32 %t2, %t0, 15; shl.b32 %t2, %t2, 4;\n"
            "  shl.b32 %t3, %lane, 4; xor.b32 %t4, %t3, %t2;\n"
            "  add.u32 %r_addr, %sm, %t1; add.u32 %r_addr, %r_addr, %t4;\n"
            "  cvt.u64.u32 %rd1, %t3; add.u64 %rd1, %rd0, %rd1;\n"
            "  cp.async.cg.shared.global [%r_addr], [%rd1], 16, 16;\n"
            "  xor.b32 %t4, %t4, 512; add.u32 %r_addr, %sm, %t1; add.u32 %r_addr, %r_addr, %t4;\n"
            "  add.u64 %rd1, %rd1, 512; cp.async.cg.shared.global [%r_addr], [%rd1], 16, 16;"
        )
        if not mode_m1:
            lines.append(
                f"  setp.lt.u32 %p0, %lane, 8; @!%p0 bra L_QR_SKIP_{r};\n"
                "  shl.b32 %t1, %t0, 7; and.b32 %t2, %t0, 7; shl.b32 %t2, %t2, 4; xor.b32 %t4, %t3, %t2;\n"
                f"  add.u32 %r_addr, %sm, {sm_qr}; add.u32 %r_addr, %r_addr, %t1; add.u32 %r_addr, %r_addr, %t4;\n"
                "  add.u64 %rd1, %rd1, 512; cp.async.cg.shared.global [%r_addr], [%rd1], 16, 16;\n"
                f"L_QR_SKIP_{r}:"
            )
    lines.append(
        "  cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;\n"
        "  mov.f32 %m0, 0fFF800000; mov.f32 %m1, 0fFF800000; mov.f32 %l0, 0f00000000; mov.f32 %l1, 0f00000000;"
    )
    for i in range(64):
        lines.append(f"  mov.f32 %acc{i}, 0f00000000;")

    n_passes = 2 if (mode_m1 and has_extra) else 1
    lines.append(
        "  mov.u32 %r_pass, 0;\n"
        "L_PASS_LOOP:\n"
        f"  setp.ge.u32 %p0, %r_pass, {n_passes};\n"
        "  @%p0 bra L_PASS_DONE;"
    )
    if n_passes == 2:
        lines.append("  setp.eq.u32 %p0, %r_pass, 0;\n  @!%p0 bra L_SETUP_P1;")
    lines.append("  mov.u32 %r_rlo, %r_lo;\n  mov.u32 %r_rhi, %r_hi;")
    if mode_m1:
        lines.append("  min.s32 %r_rhi, %r_rhi, %r_main_tiles;")
    lines.append(
        "  ld.shared.u64 %rd_cptr, [%sm_parm+8]; ld.shared.u32 %r_pstride32, [%sm_parm+124];\n"
        "  ld.shared.u64 %rd_ids, [%sm_parm+16]; ld.shared.u32 %r_lim_topk, [%sm_parm+128];\n"
        "  mul.lo.u32 %t0, %r_b, %r_lim_topk; mad.wide.u32 %rd_ids, %t0, 4, %rd_ids;\n"
        "  mov.s32 %r_lim_len, %r_mlen; ld.shared.u32 %r_pshift, [%sm_parm+132];\n"
        "  ld.shared.u32 %r_lim_cache, [%sm_parm+136];"
    )
    if n_passes == 2:
        lines.append(
            "  bra L_SETUP_DONE;\n"
            "L_SETUP_P1:\n"
            "  sub.s32 %r_rlo, %r_lo, %r_main_tiles; max.s32 %r_rlo, %r_rlo, 0;\n"
            "  sub.s32 %r_rhi, %r_hi, %r_main_tiles; max.s32 %r_rhi, %r_rhi, 0;\n"
            "  ld.shared.u64 %rd_cptr, [%sm_parm+32]; ld.shared.u32 %r_pstride32, [%sm_parm+140];\n"
            "  ld.shared.u64 %rd_ids, [%sm_parm+40]; ld.shared.u32 %r_lim_topk, [%sm_parm+144];\n"
            "  mul.lo.u32 %t0, %r_b, %r_lim_topk; mad.wide.u32 %rd_ids, %t0, 4, %rd_ids;\n"
            "  mov.s32 %r_lim_len, %r_elen; ld.shared.u32 %r_pshift, [%sm_parm+148];\n"
            "  ld.shared.u32 %r_lim_cache, [%sm_parm+152];\n"
            "L_SETUP_DONE:"
        )
    lines.append(
        "  sub.s32 %r_nsteps, %r_rhi, %r_rlo; setp.le.s32 %p0, %r_nsteps, 0; @%p0 bra L_PASS_NEXT;\n"
        "  mov.u32 %t0, 1; shl.b32 %t0, %t0, %r_pshift; sub.u32 %r_pmask, %t0, 1;\n"
        "  add.u64 %rd_cptr_nope, %rd_cptr, %rd_nope_loff; add.u64 %rd_cptr_rope, %rd_cptr, %rd_rope_loff;"
    )
    if mode_m1:
        lines.append(
            "  mad.wide.u32 %rd_cptr_sc, %t0, 576, %rd_cptr; add.u64 %rd_cptr_sc, %rd_cptr_sc, %rd_sc_loff;"
        )
    else:
        lines.append("  add.u64 %rd_cptr_sc, %rd_cptr, %rd_sc_loff;")

    _emit_fetch_ids(lines, "%r_rlo", "%r_cur_tid", "L_FID0")
    lines.append("  add.u32 %t4, %r_rlo, 1;")
    _emit_fetch_ids(lines, "%t4", "%r_next_tid", "L_FID1")
    _emit_fetch_tile_chunked(lines, mode_m1, "%r_cur_tid")

    lines.append(
        "  mov.u32 %r_step, 0;\n"
        "L_STEP_LOOP:\n"
        "  setp.ge.s32 %p0, %r_step, %r_nsteps; @%p0 bra L_STEP_DONE;\n"
        "  and.b32 %r_vslot, %r_step, 1;\n"
        "  setp.gt.s32 %p0, %r_step, 0; @!%p0 bra L_NO_STEP_BAR; bar.sync 0;\n"
        "L_NO_STEP_BAR:\n"
        "  setp.lt.u32 %p0, %lane, 8; @!%p0 bra L_VAL_SKIP;\n"
        "  shl.b32 %t0, %r_vslot, 7; add.u32 %t0, %t0, %r_tbase_l7; shl.b32 %t0, %t0, 2;\n"
        f"  add.u32 %r_addr, %sm, {sm_val}; add.u32 %r_addr, %r_addr, %t0;\n"
        "  setp.ge.s32 %p1, %r_cur_tid, 0; selp.u32 %t1, 1, 0, %p1; st.shared.u32 [%r_addr], %t1;\n"
        "L_VAL_SKIP:"
    )
    _emit_dequant_tile(lines, mode_m1, sm_kr)
    lines.append(
        "  bar.sync 0;\n"
        "  shl.b32 %t0, %r_vslot, 9; add.u32 %r_addr, %r_val_ld0, %t0;"
    )
    for nt in range(2):
        for i in range(4):
            lines.append(
                f"  ld.shared.u32 %mv{nt * 4 + i}, [%r_addr+{(nt * 16 + i * 4) * 4}];"
            )
    _emit_qk_gemm(lines, mode_m1)
    _emit_softmax_and_rescale(lines)
    lines.append("  bar.sync 0;")
    _emit_fetch_tile_chunked(lines, mode_m1, "%r_next_tid")
    _emit_pv_gemm(lines)

    lines.append(
        "  mov.s32 %r_cur_tid, %r_next_tid; mov.s32 %r_next_tid, %r_after_tid;\n"
        "  add.u32 %r_step, %r_step, 1; bra L_STEP_LOOP;\n"
        "L_STEP_DONE: bar.sync 0;\n"
        "L_PASS_NEXT: add.u32 %r_pass, %r_pass, 1; bra L_PASS_LOOP;\n"
        "L_PASS_DONE:"
    )
    _emit_epilogue(lines, has_sink, whole_req)
    lines.append(
        "  add.s32 %r_b, %r_b, 1; bra L_REQ_LOOP;\n"
        "L_REQ_DONE: mov.u32 $0, %tid;\n"
        "}"
    )
    return "\n".join(lines)


_PTX_V32_S0_W0 = tl.constexpr(_build_fp8_cta_ptx(False, False, False, False))
_PTX_V32_S0_W1 = tl.constexpr(_build_fp8_cta_ptx(False, False, False, True))
_PTX_V32_S1_W0 = tl.constexpr(_build_fp8_cta_ptx(False, False, True, False))
_PTX_V32_S1_W1 = tl.constexpr(_build_fp8_cta_ptx(False, False, True, True))
_PTX_M1_E0_S0 = tl.constexpr(_build_fp8_cta_ptx(True, False, False, False))
_PTX_M1_E0_S1 = tl.constexpr(_build_fp8_cta_ptx(True, False, True, False))
_PTX_M1_E1_S0 = tl.constexpr(_build_fp8_cta_ptx(True, True, False, False))
_PTX_M1_E1_S1 = tl.constexpr(_build_fp8_cta_ptx(True, True, True, False))


@triton.jit
def _stage_4u64(tid_v, addr_v, v0, v1, v2, v3):
    _ = tl.inline_asm_elementwise(
        "{ .reg .pred %p; setp.eq.u32 %p, $1, 0; @!%p bra L_S64;"
        " st.shared.u64 [$2], $3; st.shared.u64 [$2+8], $4;"
        " st.shared.u64 [$2+16], $5; st.shared.u64 [$2+24], $6;"
        " L_S64: mov.u32 $0, $1; }",
        "=r,r,r,l,l,l,l",
        [tid_v, addr_v, v0, v1, v2, v3],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _stage_4u32(tid_v, addr_v, v0, v1, v2, v3):
    _ = tl.inline_asm_elementwise(
        "{ .reg .pred %p; setp.eq.u32 %p, $1, 0; @!%p bra L_S32;"
        " st.shared.u32 [$2], $3; st.shared.u32 [$2+4], $4;"
        " st.shared.u32 [$2+8], $5; st.shared.u32 [$2+12], $6;"
        " L_S32: mov.u32 $0, $1; }",
        "=r,r,r,r,r,r,r",
        [tid_v, addr_v, v0, v1, v2, v3],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _exec_ptx(tid_v, sm_v, PTX: tl.constexpr):
    _ = tl.inline_asm_elementwise(
        PTX, "=r,r,r", [tid_v, sm_v], dtype=tl.uint32, is_pure=False, pack=1
    )


@triton.jit(
    do_not_specialize=[
        "page_stride",
        "epage_stride",
        "batch",
        "total_heads",
        "head_groups",
        "topk",
        "page_shift",
        "max_tokens",
        "etopk",
        "epage_shift",
        "emax_tokens",
        "scale_log2",
    ]
)
def _inline_fp8_mla_kernel(
    Q,
    Cache,
    page_stride,
    Idx,
    Len,
    ECache,
    epage_stride,
    EIdx,
    ELen,
    Meta,
    Part,
    PartLSE,
    Out,
    LSE,
    Sink,
    batch,
    total_heads,
    head_groups,
    topk,
    page_shift,
    max_tokens,
    etopk,
    epage_shift,
    emax_tokens,
    scale_log2,
    MODE_M1: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WHOLE_REQ: tl.constexpr,
):
    pid = tl.program_id(0)
    part = pid // head_groups
    hg = pid % head_groups
    first = tl.load(Meta + part * 8)
    if first >= batch:
        return
    first_tile = tl.load(Meta + part * 8 + 1)
    last = tl.load(Meta + part * 8 + 2)
    last_tile = tl.load(Meta + part * 8 + 3)
    first_slot = tl.load(Meta + part * 8 + 4)
    last_slot = tl.load(Meta + part * 8 + 5)

    shared = tle.gpu.alloc(
        (_SMEM_I32,), tl.int32, scope=tle.gpu.smem, nv_mma_shared_layout=False
    )
    sm = (
        tle.gpu.local_ptr(shared, (tl.full((), 0, tl.int32),))
        .to(tl.uint64)
        .to(tl.uint32)
    )
    tid = tl.arange(0, 512).to(tl.uint32)
    sm_v = tl.full((512,), sm, tl.uint32)
    smp = sm + _SM_PARM
    dqk: tl.constexpr = 512 if MODE_M1 else 576

    _stage_4u64(
        tid,
        tl.full((512,), smp + 0, tl.uint32),
        tl.full((512,), (Q + hg * 64 * dqk).to(tl.uint64), tl.uint64),
        tl.full((512,), Cache.to(tl.uint64), tl.uint64),
        tl.full((512,), Idx.to(tl.uint64), tl.uint64),
        tl.full((512,), Len.to(tl.uint64), tl.uint64),
    )
    _stage_4u64(
        tid,
        tl.full((512,), smp + 32, tl.uint32),
        tl.full((512,), ECache.to(tl.uint64), tl.uint64),
        tl.full((512,), EIdx.to(tl.uint64), tl.uint64),
        tl.full((512,), ELen.to(tl.uint64), tl.uint64),
        tl.full((512,), (Part + hg * 64 * 512).to(tl.uint64), tl.uint64),
    )
    _stage_4u64(
        tid,
        tl.full((512,), smp + 64, tl.uint32),
        tl.full((512,), (PartLSE + hg * 64).to(tl.uint64), tl.uint64),
        tl.full((512,), (Out + hg * 64 * 512).to(tl.uint64), tl.uint64),
        tl.full((512,), (LSE + hg * 64).to(tl.uint64), tl.uint64),
        tl.full((512,), (Sink + hg * 64).to(tl.uint64), tl.uint64),
    )
    _stage_4u32(
        tid,
        tl.full((512,), smp + 96, tl.uint32),
        tl.full((512,), first.to(tl.uint32), tl.uint32),
        tl.full((512,), first_tile.to(tl.uint32), tl.uint32),
        tl.full((512,), last.to(tl.uint32), tl.uint32),
        tl.full((512,), last_tile.to(tl.uint32), tl.uint32),
    )
    _stage_4u32(
        tid,
        tl.full((512,), smp + 112, tl.uint32),
        tl.full((512,), first_slot.to(tl.uint32), tl.uint32),
        tl.full((512,), last_slot.to(tl.uint32), tl.uint32),
        tl.full((512,), total_heads.to(tl.uint32), tl.uint32),
        tl.full((512,), page_stride.to(tl.uint32), tl.uint32),
    )
    _stage_4u32(
        tid,
        tl.full((512,), smp + 128, tl.uint32),
        tl.full((512,), topk.to(tl.uint32), tl.uint32),
        tl.full((512,), page_shift.to(tl.uint32), tl.uint32),
        tl.full((512,), max_tokens.to(tl.uint32), tl.uint32),
        tl.full((512,), epage_stride.to(tl.uint32), tl.uint32),
    )
    _stage_4u32(
        tid,
        tl.full((512,), smp + 144, tl.uint32),
        tl.full((512,), etopk.to(tl.uint32), tl.uint32),
        tl.full((512,), epage_shift.to(tl.uint32), tl.uint32),
        tl.full((512,), emax_tokens.to(tl.uint32), tl.uint32),
        tl.full(
            (512,),
            scale_log2.to(tl.float32).to(tl.uint32, bitcast=True),
            tl.uint32,
        ),
    )

    if (not MODE_M1) and (not HAS_SINK) and WHOLE_REQ:
        _exec_ptx(tid, sm_v, _PTX_V32_S0_W1)
    elif (not MODE_M1) and (not HAS_SINK) and (not WHOLE_REQ):
        _exec_ptx(tid, sm_v, _PTX_V32_S0_W0)
    elif (not MODE_M1) and HAS_SINK and WHOLE_REQ:
        _exec_ptx(tid, sm_v, _PTX_V32_S1_W1)
    elif (not MODE_M1) and HAS_SINK and (not WHOLE_REQ):
        _exec_ptx(tid, sm_v, _PTX_V32_S1_W0)
    elif MODE_M1 and (not HAS_EXTRA) and (not HAS_SINK):
        _exec_ptx(tid, sm_v, _PTX_M1_E0_S0)
    elif MODE_M1 and (not HAS_EXTRA) and HAS_SINK:
        _exec_ptx(tid, sm_v, _PTX_M1_E0_S1)
    elif MODE_M1 and HAS_EXTRA and (not HAS_SINK):
        _exec_ptx(tid, sm_v, _PTX_M1_E1_S0)
    else:
        _exec_ptx(tid, sm_v, _PTX_M1_E1_S1)


@triton.jit
def _req_tiles_inline(
    lengths,
    extra_lengths,
    b,
    topk,
    etopk,
    BN: tl.constexpr,
    MODE_M1: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
):
    if not MODE_M1:
        return (topk + BN - 1) // BN
    main_len = tl.minimum(tl.load(lengths + b), topk)
    tiles = (tl.maximum(main_len, 1) + BN - 1) // BN
    if HAS_EXTRA:
        extra_len = tl.minimum(tl.load(extra_lengths + b), etopk)
        tiles += (tl.maximum(extra_len, 0) + BN - 1) // BN
    return tiles


@triton.jit
def _schedule_fp8_inline(
    lengths,
    extra_lengths,
    metadata,
    split_table,
    batch,
    topk,
    etopk,
    PARTS_N: tl.constexpr,
    BN: tl.constexpr,
    MODE_M1: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    OVERHEAD: tl.constexpr,
):
    """Balance V32 or MODEL1 BN=128 tiles evenly across PARTS_N partitions."""
    if not MODE_M1:
        fixed_tiles = (topk + BN - 1) // BN
        total = batch * (fixed_tiles + OVERHEAD)
    else:
        total = 0
        for b in range(batch):
            total += (
                _req_tiles_inline(
                    lengths, extra_lengths, b, topk, etopk, BN, MODE_M1, HAS_EXTRA
                )
                + OVERHEAD
            )
    payload = (total + PARTS_N - 1) // PARTS_N + OVERHEAD
    for s in range(PARTS_N):
        tl.store(split_table + s * 3, -1)
    now_idx = 0
    now_block = 0
    now_split = 0
    req_slot_start = 0
    next_slot = 0
    num_split_reqs = 0
    for part in range(PARTS_N):
        base = metadata + part * 8
        tl.store(base, now_idx)
        tl.store(base + 1, now_block)
        first_idx = now_idx
        first_slot = -1
        last_slot = -1
        remain = payload
        going = now_idx < batch
        while going:
            rt = _req_tiles_inline(
                lengths, extra_lengths, now_idx, topk, etopk, BN, MODE_M1, HAS_EXTRA
            )
            rest = rt - now_block
            if remain >= rest + OVERHEAD:
                if now_split > 0:
                    first_slot = next_slot
                    next_slot += 1
                    st = split_table + num_split_reqs * 3
                    tl.store(st, now_idx)
                    tl.store(st + 1, req_slot_start)
                    tl.store(st + 2, next_slot)
                    num_split_reqs += 1
                remain -= rest + OVERHEAD
                now_idx += 1
                now_block = 0
                now_split = 0
                going = now_idx < batch
            else:
                if remain > OVERHEAD:
                    if now_split == 0:
                        req_slot_start = next_slot
                    if now_idx == first_idx:
                        first_slot = next_slot
                    else:
                        last_slot = next_slot
                    next_slot += 1
                    now_block += remain - OVERHEAD
                    now_split += 1
                going = False
        if now_block > 0:
            tl.store(base + 2, now_idx)
            tl.store(base + 3, now_block)
        else:
            last_b = tl.maximum(now_idx - 1, 0)
            rt_last = _req_tiles_inline(
                lengths, extra_lengths, last_b, topk, etopk, BN, MODE_M1, HAS_EXTRA
            )
            tl.store(base + 2, now_idx - 1)
            tl.store(base + 3, rt_last)
        tl.store(base + 4, first_slot)
        tl.store(base + 5, last_slot)


def has_ppu_fp8_inline(device: torch.device) -> bool:
    """Return True when the PPU device has 256 KiB MMA SMEM for the BN=128 kernel."""
    if tle is None:
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return has_ppu_sparse_fast_path_hw(dev_idx, min_smem_bytes=INLINE_SMEM_I32 * 4)


def _get_partial_scratch(
    device: torch.device, slots: int, total_heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return reusable (partial, partial_lse) buffers (fresh during graph capture)."""
    if torch.cuda.is_current_stream_capturing():
        partial = torch.empty(
            (slots, total_heads, HEAD_DIM.value), dtype=torch.float32, device=device
        )
        partial_lse = torch.empty(
            (slots, total_heads), dtype=torch.float32, device=device
        )
        return partial, partial_lse
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    need_lse = slots * total_heads
    entry = _SCRATCH_POOL.get(dev_idx)
    if entry is None or entry[1].numel() < need_lse:
        cap = max(need_lse, 2 * PARTS * 128)
        partial_buf = torch.empty(
            (cap * HEAD_DIM.value,), dtype=torch.float32, device=device
        )
        lse_buf = torch.empty((cap,), dtype=torch.float32, device=device)
        entry = (partial_buf, lse_buf)
        _SCRATCH_POOL[dev_idx] = entry
    partial_buf, lse_buf = entry
    return (
        partial_buf[: need_lse * HEAD_DIM.value].view(
            slots, total_heads, HEAD_DIM.value
        ),
        lse_buf[:need_lse].view(slots, total_heads),
    )


def _inline_parts(head_groups: int) -> int:
    # Keep total CTAs = parts * head_groups == 20 (1 exact wave on 20 MMA SMs).
    return max(1, PARTS // head_groups)


def _cache_aligned(cache: torch.Tensor, row_bytes: int) -> bool:
    page = cache.shape[1]
    return (
        cache.ndim == 4
        and cache.shape[0] > 0
        and cache.shape[2] == 1
        and cache.shape[3] == row_bytes
        and page > 0
        and (page & (page - 1)) == 0
        and cache.shape[0] * page <= _MAX_INT32
        and cache.element_size() == 1
        and cache.stride(1) == row_bytes
        and cache.data_ptr() % 16 == 0
        and cache.stride(0) % 16 == 0
        and cache.stride(0) <= _MAX_UINT32
    )


def _common_inline_supported(q, indices, out, lse, attn_sink, head_dim_k: int) -> bool:
    if (
        q.dtype != torch.bfloat16
        or q.ndim != 4
        or q.shape[0] <= 0
        or q.shape[1] != 1
        or q.shape[2] < HEADS.value
        or q.shape[2] % HEADS.value != 0
        or q.shape[3] != head_dim_k
        or q.shape[0] * q.shape[2] > _MAX_INT32
        or not q.is_contiguous()
        or q.data_ptr() % 16 != 0
    ):
        return False
    if (
        indices is None
        or indices.dtype != torch.int32
        or not indices.is_contiguous()
        or indices.shape[-1] <= 0
        or q.shape[0] * indices.shape[-1] > _MAX_INT32
    ):
        return False
    if (
        out is None
        or out.shape != q.shape[:-1] + (HEAD_DIM.value,)
        or out.dtype != q.dtype
        or not out.is_contiguous()
    ):
        return False
    if lse is None or lse.dtype != torch.float32 or not lse.is_contiguous():
        return False
    if attn_sink is not None and (
        attn_sink.dtype != torch.float32 or not attn_sink.is_contiguous()
    ):
        return False
    return has_ppu_fp8_inline(q.device)


def can_use_v32_inline_thead(
    q, kv, indices, out, lse, attn_sink=None, topk_length=None
) -> bool:
    """Return True if the PPU BN=128 inline-asm V32 FP8 kernel can run."""
    if topk_length is not None:
        return False
    if not _common_inline_supported(q, indices, out, lse, attn_sink, 576):
        return False
    return _cache_aligned(kv, 656)


def can_use_model1_inline_thead(
    q,
    kv,
    indices,
    out,
    lse,
    attn_sink=None,
    extra_kv=None,
    extra_indices=None,
    topk_length=None,
    extra_topk_length=None,
) -> bool:
    """Return True if the PPU BN=128 inline-asm MODEL1 FP8 kernel can run."""
    if not _common_inline_supported(q, indices, out, lse, attn_sink, 512):
        return False
    if (
        topk_length is None
        or topk_length.dtype != torch.int32
        or not topk_length.is_contiguous()
    ):
        return False
    if not _cache_aligned(kv, 584):
        return False
    if extra_kv is not None:
        if (
            extra_indices is None
            or extra_indices.dtype != torch.int32
            or not extra_indices.is_contiguous()
            or extra_indices.shape[-1] <= 0
            or q.shape[0] * extra_indices.shape[-1] > _MAX_INT32
        ):
            return False
        if (
            extra_topk_length is None
            or extra_topk_length.dtype != torch.int32
            or not extra_topk_length.is_contiguous()
        ):
            return False
        if not _cache_aligned(extra_kv, 584):
            return False
    return True


def _get_or_build_schedule(
    sched_meta,
    device: torch.device,
    parts: int,
    batch: int,
    topk: int,
    etopk: int,
    lengths,
    extra_lengths,
    *,
    mode_m1: bool,
    has_extra: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        sched_meta is not None
        and sched_meta.tile_scheduler_metadata is not None
        and sched_meta.num_splits is not None
        and sched_meta.tile_scheduler_metadata.shape == (parts, 1, 8)
        and sched_meta.tile_scheduler_metadata.dtype == torch.int32
        and sched_meta.num_splits.shape == (parts, 3)
        and sched_meta.num_splits.dtype == torch.int32
        and sched_meta.tile_scheduler_metadata.device == device
        and sched_meta.num_splits.device == device
    ):
        return sched_meta.tile_scheduler_metadata, sched_meta.num_splits
    metadata = torch.empty((parts, 1, 8), dtype=torch.int32, device=device)
    split_table = torch.empty((parts, 3), dtype=torch.int32, device=device)
    _schedule_fp8_inline[(1,)](
        lengths,
        extra_lengths,
        metadata,
        split_table,
        batch,
        topk,
        etopk,
        parts,
        INLINE_BLOCK_N,
        mode_m1,
        has_extra,
        INLINE_SCHEDULE_OVERHEAD,
        num_warps=1,
    )
    if sched_meta is not None:
        sched_meta.tile_scheduler_metadata = metadata
        sched_meta.num_splits = split_table
    return metadata, split_table


def sparse_decode_v32_inline_thead(
    q,
    kv,
    indices,
    *,
    attn_sink,
    out,
    lse,
    sm_scale,
    sched_meta=None,
):
    """Run PPU BN=128 inline-asm V32 sparse FP8 decode into out and lse."""
    batch = q.shape[0]
    total_heads = q.shape[2]
    head_groups = total_heads // HEADS.value
    parts = _inline_parts(head_groups)
    topk = indices.shape[-1]
    kv_u8 = kv.view(torch.uint8)
    page_shift = kv_u8.shape[1].bit_length() - 1
    max_tokens = min(kv_u8.shape[0] * kv_u8.shape[1], _MAX_INT32)
    metadata, split_table = _get_or_build_schedule(
        sched_meta,
        q.device,
        parts,
        batch,
        topk,
        topk,
        indices,
        indices,
        mode_m1=False,
        has_extra=False,
    )
    whole_requests = batch % parts == 0
    if whole_requests:
        partial = partial_lse = lse
    else:
        partial, partial_lse = _get_partial_scratch(q.device, 2 * parts, total_heads)
    has_sink = attn_sink is not None
    sink = attn_sink if has_sink else lse

    _inline_fp8_mla_kernel[(parts * head_groups,)](
        q,
        kv_u8,
        kv_u8.stride(0),
        indices,
        indices,
        kv_u8,
        kv_u8.stride(0),
        indices,
        indices,
        metadata,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        batch,
        total_heads,
        head_groups,
        topk,
        page_shift,
        max_tokens,
        topk,
        page_shift,
        max_tokens,
        float(sm_scale * LOG2E),
        False,
        False,
        has_sink,
        whole_requests,
        num_warps=INLINE_NUM_WARPS,
        num_stages=1,
    )
    if not whole_requests:
        combine[(parts, total_heads // COMBINE_HEADS)](
            partial,
            partial_lse,
            split_table,
            sink,
            out,
            lse,
            total_heads,
            has_sink,
            COMBINE_HEADS,
            num_warps=COMBINE_WARPS,
        )


def sparse_decode_model1_inline_thead(
    q,
    kv,
    indices,
    *,
    attn_sink,
    topk_length,
    extra_kv,
    extra_indices,
    extra_topk_length,
    out,
    lse,
    sm_scale,
    sched_meta=None,
):
    """Run PPU BN=128 inline-asm MODEL1 sparse FP8 decode into out and lse."""
    batch = q.shape[0]
    total_heads = q.shape[2]
    head_groups = total_heads // HEADS.value
    parts = _inline_parts(head_groups)
    has_extra = extra_kv is not None
    kv_u8 = kv.view(torch.uint8)
    extra_cache = extra_kv.view(torch.uint8) if has_extra else kv_u8
    extra_idx = extra_indices if has_extra else indices
    extra_len = extra_topk_length if has_extra else topk_length

    topk = indices.shape[-1]
    etopk = extra_idx.shape[-1]
    page_shift = kv_u8.shape[1].bit_length() - 1
    epage_shift = extra_cache.shape[1].bit_length() - 1
    max_tokens = min(kv_u8.shape[0] * kv_u8.shape[1], _MAX_INT32)
    emax_tokens = min(extra_cache.shape[0] * extra_cache.shape[1], _MAX_INT32)

    metadata, split_table = _get_or_build_schedule(
        sched_meta,
        q.device,
        parts,
        batch,
        topk,
        etopk,
        topk_length,
        extra_len,
        mode_m1=True,
        has_extra=has_extra,
    )
    partial, partial_lse = _get_partial_scratch(q.device, 2 * parts, total_heads)
    has_sink = attn_sink is not None
    sink = attn_sink if has_sink else lse

    _inline_fp8_mla_kernel[(parts * head_groups,)](
        q,
        kv_u8,
        kv_u8.stride(0),
        indices,
        topk_length,
        extra_cache,
        extra_cache.stride(0),
        extra_idx,
        extra_len,
        metadata,
        partial,
        partial_lse,
        out,
        lse,
        sink,
        batch,
        total_heads,
        head_groups,
        topk,
        page_shift,
        max_tokens,
        etopk,
        epage_shift,
        emax_tokens,
        float(sm_scale * LOG2E),
        True,
        has_extra,
        has_sink,
        False,
        num_warps=INLINE_NUM_WARPS,
        num_stages=1,
    )
    combine[(parts, total_heads // COMBINE_HEADS)](
        partial,
        partial_lse,
        split_table,
        sink,
        out,
        lse,
        total_heads,
        has_sink,
        COMBINE_HEADS,
        num_warps=COMBINE_WARPS,
    )
