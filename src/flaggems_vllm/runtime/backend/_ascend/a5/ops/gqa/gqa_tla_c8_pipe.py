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

"""c8 GQA on ``tla.pipeline`` -- 4-quarter causal-pruned exact-balanced 28-core kernel.

    c8: B=2 S=S_kv=512 Nq=32 Nkv=8 D=128  G=4  fp16/bf16  causal  scale=1/sqrt(128)

Uses BM=32 (VM=16, MKB=2) so all 4 pipeline stages double-buffer cleanly inside
L1 (336/512 KiB), L0C (160/256 KiB), and UB (122/192 KiB) even at SKV=512.

Each of the 16 (b, kh) groups has 4 position quarters (ST=128 = 4 pos-tiles x 4 heads = 16 m-tiles):
  qt=0 (s=  0..127): SKV=128 (weight 0.25 ->  4.0 units)
  qt=1 (s=128..255): SKV=256 (weight 0.50 ->  8.0 units)
  qt=2 (s=256..383): SKV=384 (weight 0.75 -> 12.0 units)
  qt=3 (s=384..511): SKV=512 (weight 1.00 -> 16.0 units)

28-core exact balance (23.0 vs 23.0 units):
  - Cores  0..15 (16 cores): own qt=3 (16t @ 512) + own qt=0 (16t @ 128) + rem qt=2 (4t @ 384)
  - Cores 16..27 (12 cores): own qt=2 (16t @ 384) + own qt=1 (16t @ 256) + rem qt=1 (5-6t @ 256)
"""
import os as _os

import torch
import triton.language as tl

try:
    import triton.language.extra.tla as tla

    from ._tla_env import cube_cores

    _TLA_OK = True
except Exception:
    _TLA_OK = False

C8_SHAPES = ((2, 512, 32, 8, 128, 512),)  # c8

BM = 32
_OPTIONS = dict(
    sanitize_overflow=False, enable_auto_bind_sub_block=False, enable_preload=False
)
_WARNED = False


if _TLA_OK:

    @tla.jit
    def gqa_c8_pipe_q4(
        Q,
        K,
        V,
        OUT,
        BND: tl.constexpr,
        SQ: tl.constexpr,
        NQ_: tl.constexpr,
        NKV_: tl.constexpr,
        DD: tl.constexpr,
        SKV_: tl.constexpr,
        SCALE_: tl.constexpr,
        DT: tl.constexpr,
        BM_: tl.constexpr,
        GRID_: tl.constexpr,
        HALF_P_: tl.constexpr,
        SPLIT_A_: tl.constexpr,
        SPLIT_B_: tl.constexpr,
        BASE_B_: tl.constexpr,
        EXTRA_B_: tl.constexpr,
        MAX_B_: tl.constexpr,
    ):
        G_: tl.constexpr = NQ_ // NKV_  # 4
        MT_: tl.constexpr = BM_  # 32
        VM_: tl.constexpr = BM_ // 2  # 16
        NTP: tl.constexpr = 128 // MT_  # 4 position tiles per 128-pos quarter
        NTQ: tl.constexpr = G_ * NTP  # 16 m-tiles per quarter
        MKB: tl.constexpr = BM_ // 16  # 2
        DKB: tl.constexpr = DD // 16  # 8
        QB: tl.constexpr = NQ_ * DD
        KB: tl.constexpr = NKV_ * DD
        PSTRIDE: tl.constexpr = VM_ * 16 + 16  # 272
        PSUB: tl.constexpr = VM_ * 16  # 256

        SKV1: tl.constexpr = 128
        SKV2: tl.constexpr = 256
        SKV3: tl.constexpr = 384
        SKV4: tl.constexpr = 512
        NKB1: tl.constexpr = 8
        NKB2: tl.constexpr = 16
        NKB3: tl.constexpr = 24
        NKB4: tl.constexpr = 32
        TILES_A3: tl.constexpr = NTQ // SPLIT_A_  # 4

        tl.static_assert(SQ == 512 and SKV_ == 512 and BM_ == 32 and DD == 128)
        tl.static_assert(HALF_P_ == BND * NKV_ and GRID_ > HALF_P_)
        tl.static_assert(NTQ % SPLIT_A_ == 0)

        pid = tl.program_id(0)

        if pid < HALF_P_:
            # ================================================================
            # Cores 0..15: qt=3 (SKV=512) + qt=0 (SKV=128) + rem qt=2 (SKV=384)
            # ================================================================
            bi = pid // NKV_
            kh = pid % NKV_
            kv_base = bi * SQ * KB + kh * DD
            h0 = kh * G_

            # ---- Phase 1: qt=3 (s=384..511), SKV=512, 16 tiles ----
            kg4 = tla.alloc((DKB, NKB4, 16, 16), DT, space="l1")
            vg4 = tla.alloc((DKB, NKB4, 16, 16), DT, space="l1")
            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base, (SKV4, DD), strides=(KB, 1)), kg4
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base, (SKV4, DD), strides=(KB, 1)), vg4
                )

            for t in tla.pipeline(NTQ):
                sg = t // NTP
                pt = t % NTP
                s_tile = 384 + pt * MT_
                q_off = (bi * SQ + s_tile) * QB + (h0 + sg) * DD

                qt = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                p_l1 = tla.alloc((NKB4, MKB, 16, 16), DT, space="l1")
                qk_a = tla.alloc((NKB4, MKB, 16, 16), tl.float32, space="l0c")
                pv_a = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc = tla.alloc((VM_, SKV4), tl.float32, space="ub")
                prob = tla.alloc((NKB4, PSTRIDE), DT, space="ub")
                pvub = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb = tla.alloc((VM_, DD), DT, space="ub")

                with tla.scope.cube().task("a1_qk", stage=0):
                    tla.load_gm_to_l1(
                        tla.view(Q + q_off, (MT_, DD), strides=(QB, 1)),
                        tla.subview(qt, (0, 0, 0, 0), (DKB, MKB, 16, 16)),
                    )
                    tla.cube.mmad(qt, kg4, qk_a, transpose_b=True, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        qk_a,
                        sc,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("a1_sm", stage=1):
                    sub = tla.sub_block_id()
                    with tla.scope.simd():
                        scale = tla.simd.vdup(SCALE_, tl.float32)
                        one = tla.simd.vdup(1.0, tl.float32)
                        neg = tla.simd.vdup(float("-inf"), tl.float32)
                        lane = tla.simd.vci(0)
                        for row in tl.range(VM_):
                            pos_rel = pt * MT_ + sub.to(tl.int32) * VM_ + row + 1
                            p0 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale)
                            )
                            p1 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale)
                            )
                            p2 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc[row, 128]), scale)
                            )
                            p3 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc[row, 192]), scale)
                            )
                            p4 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc[row, 256]), scale)
                            )
                            p5 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc[row, 320]), scale)
                            )
                            m6 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            m7 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel - 64, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            p6 = tla.simd.vexp(
                                tla.simd.vsel(
                                    m6,
                                    tla.simd.vmul(tla.simd.vlds(sc[row, 384]), scale),
                                    neg,
                                )
                            )
                            p7 = tla.simd.vexp(
                                tla.simd.vsel(
                                    m7,
                                    tla.simd.vmul(tla.simd.vlds(sc[row, 448]), scale),
                                    neg,
                                )
                            )
                            s01 = tla.simd.vadd(p0, p1)
                            s23 = tla.simd.vadd(p2, p3)
                            s45 = tla.simd.vadd(p4, p5)
                            s67 = tla.simd.vadd(p6, p7)
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(
                                    tla.simd.vadd(
                                        tla.simd.vadd(s01, s23), tla.simd.vadd(s45, s67)
                                    )
                                )
                            )
                            inv = tla.simd.vdiv(one, total)
                            pk01, _u0 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p0, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p1, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            pk23, _u1 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p2, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p3, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            pk45, _u2 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p4, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p5, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            pk67, _u3 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p6, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p7, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk23, prob[8, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk45, prob[16, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk67, prob[24, row * 16], PSTRIDE)
                    p_flat = tla.reshape(p_l1, (NKB4, BM_ * 16))
                    tla.copy_ub_to_l1(
                        tla.subview(prob, (0, 0), (NKB4, PSUB)),
                        tla.subview(p_flat, (0, sub * PSUB), (NKB4, PSUB)),
                    )

                with tla.scope.cube().task("a1_pv", stage=2):
                    tla.cube.mmad(p_l1, vg4, pv_a, transpose_b=False, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        pv_a,
                        pvub,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("a1_out", stage=3):
                    sub_o = tla.sub_block_id()
                    with tla.scope.simd():
                        for row in tl.range(VM_):
                            lo = tla.simd.vcvt(
                                tla.simd.vlds(pvub[row, 0]), DT, round=tla.simd.ROUND.A
                            )
                            hi = tla.simd.vcvt(
                                tla.simd.vlds(pvub[row, 64]), DT, round=tla.simd.ROUND.A
                            )
                            pk, _u = tla.simd.vdintlv(lo, hi)
                            tla.simd.vsts(outb[row, 0], pk, dist="NORM_B16")
                    o_off = (bi * SQ + s_tile + sub_o.to(tl.int32) * VM_) * QB + (
                        h0 + sg
                    ) * DD
                    tla.store_ub_to_gm(
                        outb, tla.view(OUT + o_off, (VM_, DD), strides=(QB, 1))
                    )

            # ---- Phase 2: qt=0 (s=0..127), SKV=128, 16 tiles ----
            kg1 = tla.alloc((DKB, NKB1, 16, 16), DT, space="l1")
            vg1 = tla.alloc((DKB, NKB1, 16, 16), DT, space="l1")
            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base, (SKV1, DD), strides=(KB, 1)), kg1
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base, (SKV1, DD), strides=(KB, 1)), vg1
                )

            for t in tla.pipeline(NTQ):
                sg = t // NTP
                pt = t % NTP
                s_tile = pt * MT_
                q_off = (bi * SQ + s_tile) * QB + (h0 + sg) * DD

                qt1 = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                p_l11 = tla.alloc((NKB1, MKB, 16, 16), DT, space="l1")
                qk_a1 = tla.alloc((NKB1, MKB, 16, 16), tl.float32, space="l0c")
                pv_a1 = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc1 = tla.alloc((VM_, SKV1), tl.float32, space="ub")
                prob1 = tla.alloc((NKB1, PSTRIDE), DT, space="ub")
                pvub1 = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb1 = tla.alloc((VM_, DD), DT, space="ub")

                with tla.scope.cube().task("a2_qk", stage=0):
                    tla.load_gm_to_l1(
                        tla.view(Q + q_off, (MT_, DD), strides=(QB, 1)),
                        tla.subview(qt1, (0, 0, 0, 0), (DKB, MKB, 16, 16)),
                    )
                    tla.cube.mmad(qt1, kg1, qk_a1, transpose_b=True, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        qk_a1,
                        sc1,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("a2_sm", stage=1):
                    sub = tla.sub_block_id()
                    with tla.scope.simd():
                        scale = tla.simd.vdup(SCALE_, tl.float32)
                        one = tla.simd.vdup(1.0, tl.float32)
                        neg = tla.simd.vdup(float("-inf"), tl.float32)
                        lane = tla.simd.vci(0)
                        for row in tl.range(VM_):
                            pos_rel = pt * MT_ + sub.to(tl.int32) * VM_ + row + 1
                            m0 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            m1 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel - 64, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            p0 = tla.simd.vexp(
                                tla.simd.vsel(
                                    m0,
                                    tla.simd.vmul(tla.simd.vlds(sc1[row, 0]), scale),
                                    neg,
                                )
                            )
                            p1 = tla.simd.vexp(
                                tla.simd.vsel(
                                    m1,
                                    tla.simd.vmul(tla.simd.vlds(sc1[row, 64]), scale),
                                    neg,
                                )
                            )
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(tla.simd.vadd(p0, p1))
                            )
                            inv = tla.simd.vdiv(one, total)
                            pk01, _u0 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p0, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p1, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            tla.simd.vsstb(pk01, prob1[0, row * 16], PSTRIDE)
                    p_flat1 = tla.reshape(p_l11, (NKB1, BM_ * 16))
                    tla.copy_ub_to_l1(
                        tla.subview(prob1, (0, 0), (NKB1, PSUB)),
                        tla.subview(p_flat1, (0, sub * PSUB), (NKB1, PSUB)),
                    )

                with tla.scope.cube().task("a2_pv", stage=2):
                    tla.cube.mmad(
                        p_l11, vg1, pv_a1, transpose_b=False, clear_accum=True
                    )
                    tla.copy_l0c_to_ub(
                        pv_a1,
                        pvub1,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("a2_out", stage=3):
                    sub_o = tla.sub_block_id()
                    with tla.scope.simd():
                        for row in tl.range(VM_):
                            lo = tla.simd.vcvt(
                                tla.simd.vlds(pvub1[row, 0]), DT, round=tla.simd.ROUND.A
                            )
                            hi = tla.simd.vcvt(
                                tla.simd.vlds(pvub1[row, 64]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            pk, _u = tla.simd.vdintlv(lo, hi)
                            tla.simd.vsts(outb1[row, 0], pk, dist="NORM_B16")
                    o_off = (bi * SQ + s_tile + sub_o.to(tl.int32) * VM_) * QB + (
                        h0 + sg
                    ) * DD
                    tla.store_ub_to_gm(
                        outb1, tla.view(OUT + o_off, (VM_, DD), strides=(QB, 1))
                    )

            # ---- Phase 3: remaining 4 groups' qt=2 (s=256..383), SKV=384, 4 tiles ----
            prog3 = (GRID_ - HALF_P_) + (pid // SPLIT_A_)
            lane3 = pid % SPLIT_A_
            bi3 = prog3 // NKV_
            kh3 = prog3 % NKV_
            kv_base3 = bi3 * SQ * KB + kh3 * DD
            h03 = kh3 * G_

            kg3a = tla.alloc((DKB, NKB3, 16, 16), DT, space="l1")
            vg3a = tla.alloc((DKB, NKB3, 16, 16), DT, space="l1")
            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base3, (SKV3, DD), strides=(KB, 1)), kg3a
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base3, (SKV3, DD), strides=(KB, 1)), vg3a
                )

            for t_rel in tla.pipeline(TILES_A3):
                t3 = lane3 * TILES_A3 + t_rel
                sg3 = t3 // NTP
                pt3 = t3 % NTP
                s_tile3 = 256 + pt3 * MT_
                q_off3 = (bi3 * SQ + s_tile3) * QB + (h03 + sg3) * DD

                qt3 = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                p_l13 = tla.alloc((NKB3, MKB, 16, 16), DT, space="l1")
                qk_a3 = tla.alloc((NKB3, MKB, 16, 16), tl.float32, space="l0c")
                pv_a3 = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc3 = tla.alloc((VM_, SKV3), tl.float32, space="ub")
                prob3 = tla.alloc((NKB3, PSTRIDE), DT, space="ub")
                pvub3 = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb3 = tla.alloc((VM_, DD), DT, space="ub")

                with tla.scope.cube().task("a3_qk", stage=0):
                    tla.load_gm_to_l1(
                        tla.view(Q + q_off3, (MT_, DD), strides=(QB, 1)),
                        tla.subview(qt3, (0, 0, 0, 0), (DKB, MKB, 16, 16)),
                    )
                    tla.cube.mmad(qt3, kg3a, qk_a3, transpose_b=True, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        qk_a3,
                        sc3,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("a3_sm", stage=1):
                    sub = tla.sub_block_id()
                    with tla.scope.simd():
                        scale = tla.simd.vdup(SCALE_, tl.float32)
                        one = tla.simd.vdup(1.0, tl.float32)
                        neg = tla.simd.vdup(float("-inf"), tl.float32)
                        lane = tla.simd.vci(0)
                        for row in tl.range(VM_):
                            pos_rel = pt3 * MT_ + sub.to(tl.int32) * VM_ + row + 1
                            p0 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc3[row, 0]), scale)
                            )
                            p1 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc3[row, 64]), scale)
                            )
                            p2 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc3[row, 128]), scale)
                            )
                            p3 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc3[row, 192]), scale)
                            )
                            m4 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            m5 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel - 64, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            p4 = tla.simd.vexp(
                                tla.simd.vsel(
                                    m4,
                                    tla.simd.vmul(tla.simd.vlds(sc3[row, 256]), scale),
                                    neg,
                                )
                            )
                            p5 = tla.simd.vexp(
                                tla.simd.vsel(
                                    m5,
                                    tla.simd.vmul(tla.simd.vlds(sc3[row, 320]), scale),
                                    neg,
                                )
                            )
                            s01 = tla.simd.vadd(p0, p1)
                            s23 = tla.simd.vadd(p2, p3)
                            s45 = tla.simd.vadd(p4, p5)
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(
                                    tla.simd.vadd(tla.simd.vadd(s01, s23), s45)
                                )
                            )
                            inv = tla.simd.vdiv(one, total)
                            pk01, _u0 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p0, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p1, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            pk23, _u1 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p2, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p3, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            pk45, _u2 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p4, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p5, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            tla.simd.vsstb(pk01, prob3[0, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk23, prob3[8, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk45, prob3[16, row * 16], PSTRIDE)
                    p_flat3 = tla.reshape(p_l13, (NKB3, BM_ * 16))
                    tla.copy_ub_to_l1(
                        tla.subview(prob3, (0, 0), (NKB3, PSUB)),
                        tla.subview(p_flat3, (0, sub * PSUB), (NKB3, PSUB)),
                    )

                with tla.scope.cube().task("a3_pv", stage=2):
                    tla.cube.mmad(
                        p_l13, vg3a, pv_a3, transpose_b=False, clear_accum=True
                    )
                    tla.copy_l0c_to_ub(
                        pv_a3,
                        pvub3,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("a3_out", stage=3):
                    sub_o = tla.sub_block_id()
                    with tla.scope.simd():
                        for row in tl.range(VM_):
                            lo = tla.simd.vcvt(
                                tla.simd.vlds(pvub3[row, 0]), DT, round=tla.simd.ROUND.A
                            )
                            hi = tla.simd.vcvt(
                                tla.simd.vlds(pvub3[row, 64]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            pk, _u = tla.simd.vdintlv(lo, hi)
                            tla.simd.vsts(outb3[row, 0], pk, dist="NORM_B16")
                    o_off3 = (bi3 * SQ + s_tile3 + sub_o.to(tl.int32) * VM_) * QB + (
                        h03 + sg3
                    ) * DD
                    tla.store_ub_to_gm(
                        outb3, tla.view(OUT + o_off3, (VM_, DD), strides=(QB, 1))
                    )
        else:
            # ================================================================
            # Cores 16..27: qt=2 (SKV=384) + qt=1 (SKV=256) + rem qt=1 (SKV=256)
            # ================================================================
            pid2 = pid - HALF_P_
            bi1 = pid2 // NKV_
            kh1 = pid2 % NKV_
            kv_base1 = bi1 * SQ * KB + kh1 * DD
            h01 = kh1 * G_

            # ---- Phase 1: qt=2 (s=256..383), SKV=384, 16 tiles ----
            kg3b = tla.alloc((DKB, NKB3, 16, 16), DT, space="l1")
            vg3b = tla.alloc((DKB, NKB3, 16, 16), DT, space="l1")
            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base1, (SKV3, DD), strides=(KB, 1)), kg3b
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base1, (SKV3, DD), strides=(KB, 1)), vg3b
                )

            for t in tla.pipeline(NTQ):
                sg = t // NTP
                pt = t % NTP
                s_tile = 256 + pt * MT_
                q_off = (bi1 * SQ + s_tile) * QB + (h01 + sg) * DD

                qt = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                p_l1 = tla.alloc((NKB3, MKB, 16, 16), DT, space="l1")
                qk_a = tla.alloc((NKB3, MKB, 16, 16), tl.float32, space="l0c")
                pv_a = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc = tla.alloc((VM_, SKV3), tl.float32, space="ub")
                prob = tla.alloc((NKB3, PSTRIDE), DT, space="ub")
                pvub = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb = tla.alloc((VM_, DD), DT, space="ub")

                with tla.scope.cube().task("b1_qk", stage=0):
                    tla.load_gm_to_l1(
                        tla.view(Q + q_off, (MT_, DD), strides=(QB, 1)),
                        tla.subview(qt, (0, 0, 0, 0), (DKB, MKB, 16, 16)),
                    )
                    tla.cube.mmad(qt, kg3b, qk_a, transpose_b=True, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        qk_a,
                        sc,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("b1_sm", stage=1):
                    sub = tla.sub_block_id()
                    with tla.scope.simd():
                        scale = tla.simd.vdup(SCALE_, tl.float32)
                        one = tla.simd.vdup(1.0, tl.float32)
                        neg = tla.simd.vdup(float("-inf"), tl.float32)
                        lane = tla.simd.vci(0)
                        for row in tl.range(VM_):
                            pos_rel = pt * MT_ + sub.to(tl.int32) * VM_ + row + 1
                            p0 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale)
                            )
                            p1 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale)
                            )
                            p2 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc[row, 128]), scale)
                            )
                            p3 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc[row, 192]), scale)
                            )
                            m4 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            m5 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel - 64, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            p4 = tla.simd.vexp(
                                tla.simd.vsel(
                                    m4,
                                    tla.simd.vmul(tla.simd.vlds(sc[row, 256]), scale),
                                    neg,
                                )
                            )
                            p5 = tla.simd.vexp(
                                tla.simd.vsel(
                                    m5,
                                    tla.simd.vmul(tla.simd.vlds(sc[row, 320]), scale),
                                    neg,
                                )
                            )
                            s01 = tla.simd.vadd(p0, p1)
                            s23 = tla.simd.vadd(p2, p3)
                            s45 = tla.simd.vadd(p4, p5)
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(
                                    tla.simd.vadd(tla.simd.vadd(s01, s23), s45)
                                )
                            )
                            inv = tla.simd.vdiv(one, total)
                            pk01, _u0 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p0, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p1, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            pk23, _u1 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p2, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p3, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            pk45, _u2 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p4, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p5, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk23, prob[8, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk45, prob[16, row * 16], PSTRIDE)
                    p_flat = tla.reshape(p_l1, (NKB3, BM_ * 16))
                    tla.copy_ub_to_l1(
                        tla.subview(prob, (0, 0), (NKB3, PSUB)),
                        tla.subview(p_flat, (0, sub * PSUB), (NKB3, PSUB)),
                    )

                with tla.scope.cube().task("b1_pv", stage=2):
                    tla.cube.mmad(p_l1, vg3b, pv_a, transpose_b=False, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        pv_a,
                        pvub,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("b1_out", stage=3):
                    sub_o = tla.sub_block_id()
                    with tla.scope.simd():
                        for row in tl.range(VM_):
                            lo = tla.simd.vcvt(
                                tla.simd.vlds(pvub[row, 0]), DT, round=tla.simd.ROUND.A
                            )
                            hi = tla.simd.vcvt(
                                tla.simd.vlds(pvub[row, 64]), DT, round=tla.simd.ROUND.A
                            )
                            pk, _u = tla.simd.vdintlv(lo, hi)
                            tla.simd.vsts(outb[row, 0], pk, dist="NORM_B16")
                    o_off = (bi1 * SQ + s_tile + sub_o.to(tl.int32) * VM_) * QB + (
                        h01 + sg
                    ) * DD
                    tla.store_ub_to_gm(
                        outb, tla.view(OUT + o_off, (VM_, DD), strides=(QB, 1))
                    )

            # ---- Phase 2: qt=1 (s=128..255), SKV=256, 16 tiles ----
            kg2 = tla.alloc((DKB, NKB2, 16, 16), DT, space="l1")
            vg2 = tla.alloc((DKB, NKB2, 16, 16), DT, space="l1")
            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base1, (SKV2, DD), strides=(KB, 1)), kg2
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base1, (SKV2, DD), strides=(KB, 1)), vg2
                )

            for t in tla.pipeline(NTQ):
                sg = t // NTP
                pt = t % NTP
                s_tile = 128 + pt * MT_
                q_off = (bi1 * SQ + s_tile) * QB + (h01 + sg) * DD

                qt2 = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                p_l12 = tla.alloc((NKB2, MKB, 16, 16), DT, space="l1")
                qk_a2 = tla.alloc((NKB2, MKB, 16, 16), tl.float32, space="l0c")
                pv_a2 = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc2 = tla.alloc((VM_, SKV2), tl.float32, space="ub")
                prob2 = tla.alloc((NKB2, PSTRIDE), DT, space="ub")
                pvub2 = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb2 = tla.alloc((VM_, DD), DT, space="ub")

                with tla.scope.cube().task("b2_qk", stage=0):
                    tla.load_gm_to_l1(
                        tla.view(Q + q_off, (MT_, DD), strides=(QB, 1)),
                        tla.subview(qt2, (0, 0, 0, 0), (DKB, MKB, 16, 16)),
                    )
                    tla.cube.mmad(qt2, kg2, qk_a2, transpose_b=True, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        qk_a2,
                        sc2,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("b2_sm", stage=1):
                    sub = tla.sub_block_id()
                    with tla.scope.simd():
                        scale = tla.simd.vdup(SCALE_, tl.float32)
                        one = tla.simd.vdup(1.0, tl.float32)
                        neg = tla.simd.vdup(float("-inf"), tl.float32)
                        lane = tla.simd.vci(0)
                        for row in tl.range(VM_):
                            pos_rel = pt * MT_ + sub.to(tl.int32) * VM_ + row + 1
                            p0 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc2[row, 0]), scale)
                            )
                            p1 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc2[row, 64]), scale)
                            )
                            m2 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            m3 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel - 64, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            p2 = tla.simd.vexp(
                                tla.simd.vsel(
                                    m2,
                                    tla.simd.vmul(tla.simd.vlds(sc2[row, 128]), scale),
                                    neg,
                                )
                            )
                            p3 = tla.simd.vexp(
                                tla.simd.vsel(
                                    m3,
                                    tla.simd.vmul(tla.simd.vlds(sc2[row, 192]), scale),
                                    neg,
                                )
                            )
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(
                                    tla.simd.vadd(
                                        tla.simd.vadd(p0, p1), tla.simd.vadd(p2, p3)
                                    )
                                )
                            )
                            inv = tla.simd.vdiv(one, total)
                            pk01, _u0 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p0, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p1, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            pk23, _u1 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p2, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p3, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            tla.simd.vsstb(pk01, prob2[0, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk23, prob2[8, row * 16], PSTRIDE)
                    p_flat2 = tla.reshape(p_l12, (NKB2, BM_ * 16))
                    tla.copy_ub_to_l1(
                        tla.subview(prob2, (0, 0), (NKB2, PSUB)),
                        tla.subview(p_flat2, (0, sub * PSUB), (NKB2, PSUB)),
                    )

                with tla.scope.cube().task("b2_pv", stage=2):
                    tla.cube.mmad(
                        p_l12, vg2, pv_a2, transpose_b=False, clear_accum=True
                    )
                    tla.copy_l0c_to_ub(
                        pv_a2,
                        pvub2,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("b2_out", stage=3):
                    sub_o = tla.sub_block_id()
                    with tla.scope.simd():
                        for row in tl.range(VM_):
                            lo = tla.simd.vcvt(
                                tla.simd.vlds(pvub2[row, 0]), DT, round=tla.simd.ROUND.A
                            )
                            hi = tla.simd.vcvt(
                                tla.simd.vlds(pvub2[row, 64]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            pk, _u = tla.simd.vdintlv(lo, hi)
                            tla.simd.vsts(outb2[row, 0], pk, dist="NORM_B16")
                    o_off = (bi1 * SQ + s_tile + sub_o.to(tl.int32) * VM_) * QB + (
                        h01 + sg
                    ) * DD
                    tla.store_ub_to_gm(
                        outb2, tla.view(OUT + o_off, (VM_, DD), strides=(QB, 1))
                    )

            # ---- Phase 3: remaining 4 groups' qt=1 (s=128..255), SKV=256 ----
            prog2 = (GRID_ - HALF_P_) + (pid2 // SPLIT_B_)
            lane2 = pid2 % SPLIT_B_
            bi2 = prog2 // NKV_
            kh2 = prog2 % NKV_
            kv_base2 = bi2 * SQ * KB + kh2 * DD
            h02 = kh2 * G_
            t_start = tl.where(
                lane2 < EXTRA_B_,
                lane2 * (BASE_B_ + 1),
                EXTRA_B_ * (BASE_B_ + 1) + (lane2 - EXTRA_B_) * BASE_B_,
            )
            my_nt = tl.where(lane2 < EXTRA_B_, BASE_B_ + 1, BASE_B_)

            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base2, (SKV2, DD), strides=(KB, 1)), kg2
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base2, (SKV2, DD), strides=(KB, 1)), vg2
                )

            for t_rel in tla.pipeline(MAX_B_):
                t2 = t_start + tl.minimum(t_rel, my_nt - 1)
                sg2 = t2 // NTP
                pt2 = t2 % NTP
                s_tile2 = 128 + pt2 * MT_
                q_off2 = (bi2 * SQ + s_tile2) * QB + (h02 + sg2) * DD

                qt2b = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                p_l12b = tla.alloc((NKB2, MKB, 16, 16), DT, space="l1")
                qk_a2b = tla.alloc((NKB2, MKB, 16, 16), tl.float32, space="l0c")
                pv_a2b = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc2b = tla.alloc((VM_, SKV2), tl.float32, space="ub")
                prob2b = tla.alloc((NKB2, PSTRIDE), DT, space="ub")
                pvub2b = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb2b = tla.alloc((VM_, DD), DT, space="ub")

                with tla.scope.cube().task("b3_qk", stage=0):
                    tla.load_gm_to_l1(
                        tla.view(Q + q_off2, (MT_, DD), strides=(QB, 1)),
                        tla.subview(qt2b, (0, 0, 0, 0), (DKB, MKB, 16, 16)),
                    )
                    tla.cube.mmad(qt2b, kg2, qk_a2b, transpose_b=True, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        qk_a2b,
                        sc2b,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("b3_sm", stage=1):
                    sub2 = tla.sub_block_id()
                    with tla.scope.simd():
                        scale2 = tla.simd.vdup(SCALE_, tl.float32)
                        one2 = tla.simd.vdup(1.0, tl.float32)
                        neg2 = tla.simd.vdup(float("-inf"), tl.float32)
                        lane_v2 = tla.simd.vci(0)
                        for row in tl.range(VM_):
                            pos_rel = pt2 * MT_ + sub2.to(tl.int32) * VM_ + row + 1
                            p0 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc2b[row, 0]), scale2)
                            )
                            p1 = tla.simd.vexp(
                                tla.simd.vmul(tla.simd.vlds(sc2b[row, 64]), scale2)
                            )
                            m2 = tla.simd.vcmp(
                                lane_v2,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            m3 = tla.simd.vcmp(
                                lane_v2,
                                tla.simd.vdup(pos_rel - 64, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            p2 = tla.simd.vexp(
                                tla.simd.vsel(
                                    m2,
                                    tla.simd.vmul(
                                        tla.simd.vlds(sc2b[row, 128]), scale2
                                    ),
                                    neg2,
                                )
                            )
                            p3 = tla.simd.vexp(
                                tla.simd.vsel(
                                    m3,
                                    tla.simd.vmul(
                                        tla.simd.vlds(sc2b[row, 192]), scale2
                                    ),
                                    neg2,
                                )
                            )
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(
                                    tla.simd.vadd(
                                        tla.simd.vadd(p0, p1), tla.simd.vadd(p2, p3)
                                    )
                                )
                            )
                            inv = tla.simd.vdiv(one2, total)
                            pk01, _u0 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p0, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p1, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            pk23, _u1 = tla.simd.vdintlv(
                                tla.simd.vcvt(
                                    tla.simd.vmul(p2, inv), DT, round=tla.simd.ROUND.A
                                ),
                                tla.simd.vcvt(
                                    tla.simd.vmul(p3, inv), DT, round=tla.simd.ROUND.A
                                ),
                            )
                            tla.simd.vsstb(pk01, prob2b[0, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk23, prob2b[8, row * 16], PSTRIDE)
                    p_flat2b = tla.reshape(p_l12b, (NKB2, BM_ * 16))
                    tla.copy_ub_to_l1(
                        tla.subview(prob2b, (0, 0), (NKB2, PSUB)),
                        tla.subview(p_flat2b, (0, sub2 * PSUB), (NKB2, PSUB)),
                    )

                with tla.scope.cube().task("b3_pv", stage=2):
                    tla.cube.mmad(
                        p_l12b, vg2, pv_a2b, transpose_b=False, clear_accum=True
                    )
                    tla.copy_l0c_to_ub(
                        pv_a2b,
                        pvub2b,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("b3_out", stage=3):
                    sub_o2 = tla.sub_block_id()
                    with tla.scope.simd():
                        for row in tl.range(VM_):
                            lo = tla.simd.vcvt(
                                tla.simd.vlds(pvub2b[row, 0]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            hi = tla.simd.vcvt(
                                tla.simd.vlds(pvub2b[row, 64]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            pk, _u = tla.simd.vdintlv(lo, hi)
                            tla.simd.vsts(outb2b[row, 0], pk, dist="NORM_B16")
                    o_off2 = (bi2 * SQ + s_tile2 + sub_o2.to(tl.int32) * VM_) * QB + (
                        h02 + sg2
                    ) * DD
                    tla.store_ub_to_gm(
                        outb2b, tla.view(OUT + o_off2, (VM_, DD), strides=(QB, 1))
                    )


# --------------------------------------------------------------------------- #
# dispatch guard
# --------------------------------------------------------------------------- #
_ENABLE = _os.environ.get("GQA_TLA_C8_PIPE_OFF") != "1"
_AVAILABLE = _TLA_OK and hasattr(tla, "pipeline") if _TLA_OK else False


def try_forward(query, key, value, scale, is_causal):
    """Run the pipelined TLA c8 kernel, or return None so the caller keeps the al path."""
    if not _ENABLE or not _AVAILABLE:
        return None
    try:
        if not is_causal:
            return None
        if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
            return None
        if (
            key.shape != value.shape
            or query.shape[0] != key.shape[0]
            or query.shape[3] != key.shape[3]
        ):
            return None
        B, S, NQ, D = query.shape
        SKV, NKV = key.shape[1], key.shape[2]
        if S != 512 or SKV != 512 or D != 128 or NQ % NKV != 0:
            return None
        if (
            query.dtype not in (torch.float16, torch.bfloat16)
            or key.dtype != query.dtype
            or value.dtype != query.dtype
        ):
            return None
        if not (
            query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
        ):
            return None
        dt_tl = tl.float16 if query.dtype == torch.float16 else tl.bfloat16
        half_p = B * NKV
        cores = cube_cores()
        rem_c = cores - half_p
        rem_g = half_p - rem_c
        ntq = (NQ // NKV) * (128 // BM)
        if not (
            rem_c > 0
            and rem_g > 0
            and half_p % rem_g == 0
            and rem_c % rem_g == 0
            and ntq % (half_p // rem_g) == 0
        ):
            return None
        split_a = half_p // rem_g
        split_b = rem_c // rem_g
        base_b = ntq // split_b
        extra_b = ntq % split_b
        if base_b < 1:
            return None
        max_b = base_b + (1 if extra_b > 0 else 0)
        out = torch.empty_like(query)
        gqa_c8_pipe_q4[(cores,)](
            query,
            key,
            value,
            out,
            BND=B,
            SQ=S,
            NQ_=NQ,
            NKV_=NKV,
            DD=D,
            SKV_=SKV,
            SCALE_=float(scale),
            DT=dt_tl,
            BM_=BM,
            GRID_=cores,
            HALF_P_=half_p,
            SPLIT_A_=split_a,
            SPLIT_B_=split_b,
            BASE_B_=base_b,
            EXTRA_B_=extra_b,
            MAX_B_=max_b,
            **_OPTIONS,
        )
        return out
    except Exception as _exc:
        global _WARNED
        if not _WARNED:
            _WARNED = True
            import traceback

            print(
                "[gqa_tla_c8_pipe] TLA path failed, falling back to al:",
                type(_exc).__name__,
                _exc,
            )
            traceback.print_exc()
        return None
