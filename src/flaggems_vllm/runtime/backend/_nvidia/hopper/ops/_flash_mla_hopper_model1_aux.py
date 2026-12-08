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

"""Auxiliary PTX builders, schedulers, and combine kernel for Hopper MODEL1 MLA."""

import triton
import triton.language as tl

from flaggems_vllm.ops.flash_mla_with_kvcache_model1 import (
    BLOCK_HEADS,
    BLOCK_TOKENS,
    FULL_HEAD_DIM,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops._flash_mla_hopper_common import (
    GDC_WAIT_ASM,
    build_cvt4_prmt_store,
)


def _extract_e8m0_bf16(src: str, sh: str, add16: bool = False) -> str:
    # Fast single-mul path folds 2^120 into the E8M0 scale when 1 <= e <= 134
    # (scale <= 128). For e == 0 -> 0.0; for e > 134, keep unshifted e here and
    # let the zero-register SWAR check at L_SKIP_P3 enter the cold post-pass.
    if add16:
        bfe = f"    add.u32 t1, {sh}, 16;\n    bfe.u32 t0, {src}, t1, 8;\n"
    else:
        bfe = f"    bfe.u32 t0, {src}, {sh}, 8;\n"
    return (
        bfe + "    setp.ne.u32 p_nz, t0, 0;\n"
        "    setp.gt.u32 p_big, t0, 134;\n"
        "    add.u32 t1, t0, 120;\n"
        "    selp.u32 t1, t0, t1, p_big;\n"
        "    selp.u32 t0, t1, 0, p_nz;\n"
        "    shl.b32 t0, t0, 7;\n"
        "    shl.b32 t1, t0, 16;\n"
        "    or.b32 sc_bf16, t0, t1;"
    )


def _model1_cold_big_fix() -> str:
    # Cold post-pass entered only when SWAR detects any scale byte > 134 across
    # scl0/sch0/scl1/sch1 (zero extra live registers in the hot loop).
    parts = ["    mov.b32 sc_bf16, 0x7B807B80;"]
    spec = [
        (0, "scl", "sc_sh0", False, 0, False),
        (1, "scl", "sc_sh0", True, 16384, False),
        (2, "sch", "sc_sh0", False, 32768, False),
        (3, "sch", "16", False, 49152, True),
    ]
    for k in range(2):
        for p, sname, sh, add16, base_off, need_lo4 in spec:
            dst_off = base_off + k * 4096
            lbl = f"L_MBF_{k}_{p}"
            src = f"{sname}{k}"
            if add16:
                bfe = f"    add.u32 t1, {sh}, 16;\n    bfe.u32 t0, {src}, t1, 8;"
            else:
                bfe = f"    bfe.u32 t0, {src}, {sh}, 8;"
            guard = "    @!p_lo4 bra " + lbl + ";\n" if need_lo4 else ""
            parts.append(
                f"""{guard}{bfe}
    setp.le.u32 p_big, t0, 134;
    @p_big bra {lbl};
    ld.shared.v4.b32 {{f0, f1, f2, f3}}, [s1 + {dst_off}];
    mul.rn.bf16x2 f0, f0, sc_bf16; mul.rn.bf16x2 f1, f1, sc_bf16;
    mul.rn.bf16x2 f2, f2, sc_bf16; mul.rn.bf16x2 f3, f3, sc_bf16;
    st.shared.v4.b32 [s1 + {dst_off}], {{f0, f1, f2, f3}};
    xor.b32 t0, s1, 16;
    ld.shared.v4.b32 {{f0, f1, f2, f3}}, [t0 + {dst_off}];
    mul.rn.bf16x2 f0, f0, sc_bf16; mul.rn.bf16x2 f1, f1, sc_bf16;
    mul.rn.bf16x2 f2, f2, sc_bf16; mul.rn.bf16x2 f3, f3, sc_bf16;
    st.shared.v4.b32 [t0 + {dst_off}], {{f0, f1, f2, f3}};
{lbl}:"""
            )
    return "\n".join(parts)


def _build_dequant_asm_8w(is_pow2: bool, four_slot: bool = False) -> str:
    ld_qual = "ld.global.nc.L1::evict_first.L2::128B.v4.b32"
    if is_pow2:
        page_init = (
            "    mov.u32 utmp, 1;\n"
            "    shl.b32 utmp, utmp, parg;\n"
            "    mul.wide.u32 page_data_bytes, utmp, 576;\n"
            "    sub.u32 pmask, utmp, 1;"
        )
        div_ptx = "    shr.u32 page, tid, parg;\n    and.b32 tip, tid, pmask;"
    else:
        page_init = "    mul.wide.u32 page_data_bytes, parg, 576;"
        div_ptx = (
            "    div.u32 page, tid, parg;\n"
            "    mul.lo.u32 utmp, page, parg;\n"
            "    sub.u32 tip, tid, utmp;"
        )

    setup = []
    for k in range(2):
        setup.append(
            f"""    add.u32 po, pool_base, {k * 32};
    mul.wide.u32 tb, po, 4;
    add.u64 tb, tb, tok_base64;
    ld.global.nc.s32 tid, [tb];
    {{
        .reg .pred p1, p2, p3;
        setp.lt.s32 p1, po, kv_len;
        setp.ge.s32 p2, tid, 0;
        setp.lt.s32 p3, tid, ntok;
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
    mul.wide.u32 tb, page, spage;
    mul.wide.u32 tmp64, tip, 576;
    add.u64 gsrc{k}, tb, tmp64;
    add.u64 gsrc{k}, gsrc{k}, kv_base64;
    add.u64 gsrc{k}, gsrc{k}, lane_off64;
    cp.async.cg.shared.global.L2::128B [sRope + {57344 + k * 4096}], [gsrc{k} + 448], 16, cpy;
    add.u64 tb, tb, page_data_bytes;
    mul.wide.u32 tmp64, tip, 8;
    add.u64 tb, tb, tmp64;
    add.u64 tb, tb, kv_base64;
    mov.u64 tmp64, 0;
    @pv{k} ld.global.nc.u64 tmp64, [tb];
    mov.b64 {{scl{k}, sch{k}}}, tmp64;"""
        )

    if four_slot:
        ring_decl = (
            "    .reg .b32 a0, a1, a2, a3, b0, b1, b2, b3, "
            "c0, c1, c2, c3, d0, d1, d2, d3;"
        )
        body = "\n".join(
            [
                f"    @pv0 {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 0];",
                f"    @pv1 {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 0];",
                f"    @pv0 {ld_qual} {{c0, c1, c2, c3}}, [gsrc0 + 128];",
                f"    @pv1 {ld_qual} {{d0, d1, d2, d3}}, [gsrc1 + 128];",
                _extract_e8m0_bf16("scl0", "sc_sh0"),
                build_cvt4_prmt_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 0),
                f"    @pv0 {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 256];",
                _extract_e8m0_bf16("scl1", "sc_sh0"),
                build_cvt4_prmt_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 4096),
                f"    @pv1 {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 256];",
                _extract_e8m0_bf16("scl0", "sc_sh0", add16=True),
                build_cvt4_prmt_store("c0", "c1", "c2", "c3", "sc_bf16", "s1", 16384),
                "    and.pred pv_lo, pv0, p_lo4;",
                f"    @pv_lo {ld_qual} {{c0, c1, c2, c3}}, [gsrc0 + 384];",
                _extract_e8m0_bf16("scl1", "sc_sh0", add16=True),
                build_cvt4_prmt_store("d0", "d1", "d2", "d3", "sc_bf16", "s1", 20480),
                "    and.pred pv_lo, pv1, p_lo4;",
                f"    @pv_lo {ld_qual} {{d0, d1, d2, d3}}, [gsrc1 + 384];",
                _extract_e8m0_bf16("sch0", "sc_sh0"),
                build_cvt4_prmt_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 32768),
                _extract_e8m0_bf16("sch1", "sc_sh0"),
                build_cvt4_prmt_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 36864),
                "    @!p_lo4 bra L_SKIP_P3;",
                _extract_e8m0_bf16("sch0", "16"),
                build_cvt4_prmt_store("c0", "c1", "c2", "c3", "sc_bf16", "s1", 49152),
                _extract_e8m0_bf16("sch1", "16"),
                build_cvt4_prmt_store("d0", "d1", "d2", "d3", "sc_bf16", "s1", 53248),
            ]
        )
    else:
        ring_decl = "    .reg .b32 a0, a1, a2, a3, b0, b1, b2, b3;"
        body = "\n".join(
            [
                f"    @pv0 {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 0];",
                f"    @pv1 {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 0];",
                _extract_e8m0_bf16("scl0", "sc_sh0"),
                build_cvt4_prmt_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 0),
                f"    @pv0 {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 128];",
                _extract_e8m0_bf16("scl1", "sc_sh0"),
                build_cvt4_prmt_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 4096),
                f"    @pv1 {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 128];",
                _extract_e8m0_bf16("scl0", "sc_sh0", add16=True),
                build_cvt4_prmt_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 16384),
                f"    @pv0 {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 256];",
                _extract_e8m0_bf16("scl1", "sc_sh0", add16=True),
                build_cvt4_prmt_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 20480),
                f"    @pv1 {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 256];",
                _extract_e8m0_bf16("sch0", "sc_sh0"),
                build_cvt4_prmt_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 32768),
                "    and.pred pv_lo, pv0, p_lo4;",
                f"    @pv_lo {ld_qual} {{a0, a1, a2, a3}}, [gsrc0 + 384];",
                _extract_e8m0_bf16("sch1", "sc_sh0"),
                build_cvt4_prmt_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 36864),
                "    and.pred pv_lo, pv1, p_lo4;",
                f"    @pv_lo {ld_qual} {{b0, b1, b2, b3}}, [gsrc1 + 384];",
                "    @!p_lo4 bra L_SKIP_P3;",
                _extract_e8m0_bf16("sch0", "16"),
                build_cvt4_prmt_store("a0", "a1", "a2", "a3", "sc_bf16", "s1", 49152),
                _extract_e8m0_bf16("sch1", "16"),
                build_cvt4_prmt_store("b0", "b1", "b2", "b3", "sc_bf16", "s1", 53248),
            ]
        )

    return (
        """{
    .reg .pred pv0, pv1, pv_lo, pc0, p_lo4, p_hi4, p_nz, p_big;
    .reg .u32 t, tok_grp, lane8, c4, rc0, r7, s1, sRope, row_off, strip_hi;
    .reg .u32 pool_base, po, tid, page, tip, pmask, utmp, mval, maddr, cpy;
    .reg .u32 kv_len, spage, parg, ntok;
    .reg .u32 scl0, sch0, scl1, sch1, sc_sh0;
    .reg .b32 sc_bf16, f0, f1, f2, f3, t0, t1;
"""
        + ring_decl
        + """
    .reg .u64 kv_base64, tok_base64, tb, gsrc0, gsrc1, tmp64, lane_off64, page_data_bytes;
    ld.shared.u64 kv_base64, [$1 + 0];
    ld.shared.u64 tok_base64, [$1 + 8];
    ld.shared.u32 kv_len, [$1 + 16];
    ld.shared.u32 spage, [$1 + 20];
    ld.shared.u32 parg, [$1 + 24];
    ld.shared.u32 ntok, [$1 + 28];
    mov.u32 t, %tid.x;
    shr.u32 tok_grp, t, 3;
    and.b32 lane8, t, 7;
    setp.eq.u32 pc0, lane8, 0;
    setp.lt.u32 p_lo4, lane8, 4;
    setp.ge.u32 p_hi4, lane8, 4;
    selp.u32 sc_sh0, 8, 0, p_hi4;
    selp.u32 strip_hi, 8192, 0, p_hi4;
    shl.b32 utmp, lane8, 4;
    cvt.u64.u32 lane_off64, utmp;
"""
        + page_init
        + """

    // r7 = tok_grp & 7 is invariant across k=0,1 since row stride is +32 (0 mod 8).
    and.b32 r7, tok_grp, 7;
    and.b32 c4, lane8, 3;
    shl.b32 rc0, c4, 1;
    xor.b32 s1, rc0, r7;
    shl.b32 s1, s1, 4;
    shl.b32 row_off, tok_grp, 7;
    add.u32 row_off, row_off, $2;
    add.u32 s1, s1, row_off;
    add.u32 s1, s1, strip_hi;
    selp.u32 utmp, 16, 0, p_hi4;
    xor.b32 s1, s1, utmp;
    xor.b32 sRope, lane8, r7;
    shl.b32 sRope, sRope, 4;
    add.u32 sRope, sRope, row_off;

    shl.b32 pool_base, $3, 6;
    add.u32 pool_base, pool_base, tok_grp;
    shl.b32 maddr, tok_grp, 2;
    add.u32 maddr, maddr, $5;
"""
        + "\n".join(setup)
        + "\n    cp.async.commit_group;\n"
        + body
        + """
L_SKIP_P3:
    // Zero-register SWAR test: any byte in scl0/sch0/scl1/sch1 > 134 (0x86)?
    and.b32 t0, scl0, 0x7F7F7F7F; add.u32 t0, t0, 0x79797979; and.b32 t0, t0, scl0;
    and.b32 t1, sch0, 0x7F7F7F7F; add.u32 t1, t1, 0x79797979; and.b32 t1, t1, sch0;
    or.b32  t0, t0, t1;
    and.b32 t1, scl1, 0x7F7F7F7F; add.u32 t1, t1, 0x79797979; and.b32 t1, t1, scl1;
    or.b32  t0, t0, t1;
    and.b32 t1, sch1, 0x7F7F7F7F; add.u32 t1, t1, 0x79797979; and.b32 t1, t1, sch1;
    or.b32  t0, t0, t1;
    and.b32 t0, t0, 0x80808080;
    setp.eq.u32 p_big, t0, 0;
    @p_big bra L_DONE;
"""
        + _model1_cold_big_fix()
        + """
L_DONE:
    cp.async.wait_group 0;
    fence.proxy.async.shared::cta;
    bar.sync 15, 256;
    mov.u32 $0, 0;
}"""
    )


# 8-warp (256 threads) 128B-swizzled Q loader: 64x512 BF16 = 64 KB.
LOAD_Q_ASM_8W = tl.constexpr(
    """{
    .reg .u32 t, r, lane8, r7, sw, s_k0, s_k1, goff;
    .reg .u64 gsrc0, gsrc1, loff64;
    mov.u32 t, %tid.x;
    shr.u32 r, t, 3;
    and.b32 lane8, t, 7;
    and.b32 r7, r, 7;
    xor.b32 sw, lane8, r7;
    shl.b32 sw, sw, 4;
    shl.b32 s_k0, r, 7;
    add.u32 s_k0, s_k0, sw;
    add.u32 s_k0, s_k0, $2;
    add.u32 s_k1, s_k0, 4096;
    mul.wide.u32 gsrc0, r, 1024;
    add.u64 gsrc0, gsrc0, $1;
    shl.b32 goff, lane8, 4;
    cvt.u64.u32 loff64, goff;
    add.u64 gsrc0, gsrc0, loff64;
    add.u64 gsrc1, gsrc0, 32768;
    cp.async.cg.shared.global.L2::128B [s_k0 + 0],     [gsrc0 + 0],   16;
    cp.async.cg.shared.global.L2::128B [s_k0 + 8192],  [gsrc0 + 128], 16;
    cp.async.cg.shared.global.L2::128B [s_k0 + 16384], [gsrc0 + 256], 16;
    cp.async.cg.shared.global.L2::128B [s_k0 + 24576], [gsrc0 + 384], 16;
    cp.async.cg.shared.global.L2::128B [s_k0 + 32768], [gsrc0 + 512], 16;
    cp.async.cg.shared.global.L2::128B [s_k0 + 40960], [gsrc0 + 640], 16;
    cp.async.cg.shared.global.L2::128B [s_k0 + 49152], [gsrc0 + 768], 16;
    cp.async.cg.shared.global.L2::128B [s_k0 + 57344], [gsrc0 + 896], 16;
    cp.async.cg.shared.global.L2::128B [s_k1 + 0],     [gsrc1 + 0],   16;
    cp.async.cg.shared.global.L2::128B [s_k1 + 8192],  [gsrc1 + 128], 16;
    cp.async.cg.shared.global.L2::128B [s_k1 + 16384], [gsrc1 + 256], 16;
    cp.async.cg.shared.global.L2::128B [s_k1 + 24576], [gsrc1 + 384], 16;
    cp.async.cg.shared.global.L2::128B [s_k1 + 32768], [gsrc1 + 512], 16;
    cp.async.cg.shared.global.L2::128B [s_k1 + 40960], [gsrc1 + 640], 16;
    cp.async.cg.shared.global.L2::128B [s_k1 + 49152], [gsrc1 + 768], 16;
    cp.async.cg.shared.global.L2::128B [s_k1 + 57344], [gsrc1 + 896], 16;
    cp.async.commit_group;
    mov.u32 $0, 0;
}"""
)

STORE_POOL_DESC_ASM = tl.constexpr(
    """{
    .reg .pred pt0;
    .reg .u32 tidx;
    mov.u32 tidx, %tid.x;
    setp.eq.u32 pt0, tidx, 0;
    @pt0 st.shared.u64 [$1 + 0], $2;
    @pt0 st.shared.u64 [$1 + 8], $3;
    @pt0 st.shared.u32 [$1 + 16], $4;
    @pt0 st.shared.u32 [$1 + 20], $5;
    @pt0 st.shared.u32 [$1 + 24], $6;
    @pt0 st.shared.u32 [$1 + 28], $7;
    mov.u32 $0, 0;
}"""
)

STORE_POOL_DESC_SYNC_ASM = tl.constexpr(
    """{
    .reg .pred pt0;
    .reg .u32 tidx;
    mov.u32 tidx, %tid.x;
    setp.eq.u32 pt0, tidx, 0;
    @pt0 st.shared.u64 [$1 + 0], $2;
    @pt0 st.shared.u64 [$1 + 8], $3;
    @pt0 st.shared.u32 [$1 + 16], $4;
    @pt0 st.shared.u32 [$1 + 20], $5;
    @pt0 st.shared.u32 [$1 + 24], $6;
    @pt0 st.shared.u32 [$1 + 28], $7;
    bar.sync 15, 256;
    mov.u32 $0, 0;
}"""
)

DEQUANT_ASM_POW2 = tl.constexpr(_build_dequant_asm_8w(True, False))
DEQUANT_ASM_GEN = tl.constexpr(_build_dequant_asm_8w(False, False))
DEQUANT_ASM_POW2_4S = tl.constexpr(_build_dequant_asm_8w(True, True))
DEQUANT_ASM_GEN_4S = tl.constexpr(_build_dequant_asm_8w(False, True))


# ============================================================================
# Shared schedule helpers & auxiliary kernels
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


@triton.jit(
    do_not_specialize=[
        "NUM_MAIN_BLOCKS",
        "NUM_EXTRA_BLOCKS",
        "NUM_BH",
        "NUM_CTAS",
        "BH_PER_BATCH",
    ]
)
def _hopper_model1_sched_kernel(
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
    """Single-pass prefix-sum scheduler (0 register spills, ~1.5 us on H800)."""
    running = 0
    num_chunks = (NUM_BH + CHUNK - 1) // CHUNK
    offs = tl.arange(0, CHUNK)
    for c in range(num_chunks):
        bh_offs = c * CHUNK + offs
        bh_mask = bh_offs < NUM_BH
        batch_idx = bh_offs // BH_PER_BATCH
        if HAVE_TOPK_LEN:
            main_len = tl.load(
                topk_len_ptr + batch_idx, mask=bh_mask, other=BLOCK_TOKENS
            )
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
        valid_counts = tl.where(bh_mask, n_main + n_extra, 0)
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
def _hopper_model1_lpt_sched_kernel(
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
    batch_idx = offs // BH_PER_BATCH
    if HAVE_TOPK_LEN:
        main_len = tl.load(topk_len_ptr + batch_idx, mask=bh_mask, other=BLOCK_TOKENS)
        n_main = tl.minimum(
            tl.maximum((main_len + BLOCK_TOKENS - 1) // BLOCK_TOKENS, 1),
            NUM_MAIN_BLOCKS,
        )
    else:
        n_main = tl.zeros_like(offs) + NUM_MAIN_BLOCKS
    if HAVE_EXTRA_TOPK_LEN:
        extra_len = tl.load(extra_topk_len_ptr + batch_idx, mask=bh_mask, other=0)
        n_extra = tl.minimum(
            tl.maximum((extra_len + BLOCK_TOKENS - 1) // BLOCK_TOKENS, 0),
            NUM_EXTRA_BLOCKS,
        )
    else:
        n_extra = tl.zeros_like(offs) + NUM_EXTRA_BLOCKS
    n_valid = n_main + n_extra
    max_blk = NUM_MAIN_BLOCKS + NUM_EXTRA_BLOCKS
    keys = tl.where(bh_mask, ((max_blk - n_valid) << 16) | offs, 0x7FFFFFFF)
    sorted_keys = tl.sort(keys)
    sorted_bh = sorted_keys & 0xFFFF
    wave = offs // NUM_CTAS
    pos = offs - wave * NUM_CTAS
    cta = tl.where((wave & 1) == 0, pos, (NUM_CTAS - 1) - pos)
    tl.store(sched_ptr + wave * NUM_CTAS + cta, sorted_bh, mask=bh_mask)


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
def _hopper_model1_combine_kernel(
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
    USE_PDL: tl.constexpr,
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
        n_valid = n_main + n_extra
        cta_first = bh_idx * BLOCKS_PER_CTA
        num_splits = min(n_valid, BLOCKS_PER_CTA)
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
        lse_safe = tl.where(empty, 0.0, lse_global)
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
        if UNIFORM_SPLIT:
            row0 = (cta0 * 2) * BLOCK_HEADS + h_offs
            row1 = (cta1 * 2) * BLOCK_HEADS + h_offs
            row2 = (cta2 * 2) * BLOCK_HEADS + h_offs
        else:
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
        lse_safe = tl.where(empty, 0.0, lse_global)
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
        if UNIFORM_SPLIT:
            row0 = (cta0 * 2) * BLOCK_HEADS + h_offs
            row1 = (cta1 * 2) * BLOCK_HEADS + h_offs
            row2 = (cta2 * 2) * BLOCK_HEADS + h_offs
            row3 = (cta3 * 2) * BLOCK_HEADS + h_offs
        else:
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
        lse_safe = tl.where(empty, 0.0, lse_global)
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
        if UNIFORM_SPLIT:
            part_rows = (cta_ids * 2) * BLOCK_HEADS
        else:
            cta_start = cta_ids * blocks_per_cta + tl.minimum(cta_ids, num_long_ctas)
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
