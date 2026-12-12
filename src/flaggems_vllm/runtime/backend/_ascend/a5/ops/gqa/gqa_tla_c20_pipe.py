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

"""c20 GQA on ``tla.pipeline`` -- the compiler-scheduled rewrite of ``gqa_tla_c1``.

    c20: B=2 S=S_kv=128 Nq=32 Nkv=8 D=128  bf16  causal  scale=0.08838
    G = Nq/Nkv = 4

Only the bf16/0.08838 specialisation is dispatched, as in the handwritten kernel: c1 is
the same shape in fp16 but measured no gain over ``al`` there, so c1 keeps ``al``.  The
``DT`` constexpr is still carried so the fp16 form can be re-measured by passing it.

Same transformation as ``gqa_tla_c4_pipe`` / ``gqa_tla_c6_pipe``: four ``tla.pipeline``
stages replace the handwritten ``tl.static_range(NT_+1)`` loop, its ``tla.sync`` flags
and its even/odd buffer pairs.  See ``cann_bench/_tla_env.py`` for why the handwritten
form can no longer run.

Two things are specific to this shape:

  * ``S_kv = 128`` -> **two** 64-lane quarters per score row, where c4/c6 have four;
  * ``G*D = 1 KiB`` = only 8 rows' worth, so a 16-row fractal block cannot be one
    contiguous position-major chunk -> rows are **head-major** (``m = g*MT_ + s_local``)
    and a tile's Q is a strided ``(MT_, D)`` read, like c8.

``NT_`` is only 4 here (4 head slices x 1 position tile), so the pipeline spends most of
its time in prologue and drain; the win is correspondingly smaller than on c4/c6.
"""
import os as _os

import torch
import triton.language as tl

try:
    import triton.language.extra.tla as tla

    from ._tla_env import cube_cores, split_programs

    _TLA_OK = True
except Exception:  # a wheel without tla
    _TLA_OK = False

# the shape this kernel is validated for
B, S, NQ, NKV, D = 2, 128, 32, 8, 128
SKV = 128
C20_SCALE = 0.08838

GROUPM = 1  # heads per m-tile
MT = 64  # positions per m-tile (== BM, since GROUPM == 1)
SB = 2  # s-halves: splits the 128 positions into 2 programs per (b, kh)
_OPTIONS = dict(
    sanitize_overflow=False, enable_auto_bind_sub_block=False, enable_preload=False
)
_WARNED = False


if _TLA_OK:

    @tla.jit
    def gqa_c20_pipe(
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
        GROUPM_: tl.constexpr,
        MT_: tl.constexpr,
        SB_: tl.constexpr,
        GRID_: tl.constexpr,
        JOBS_: tl.constexpr,
    ):
        """Q/K/V/OUT are flat GM buffers (BSND, contiguous) of dtype ``DT``; OUT in place.

        Q,OUT : [B, S, Nq,  D]  -> offset ((b*S+s)*Nq + h)*D + d
        K,V   : [B, S, Nkv, D]  -> offset ((b*S+s)*Nkv + kh)*D + d

        Row order is head-major (``m = g*MT_ + s_local``): one 16-row fractal block is
        one head's 16 consecutive positions = a strided ``(16, D)`` read of pitch
        ``Nq*D``.
        """
        G_: tl.constexpr = NQ_ // NKV_  # 4
        SGM: tl.constexpr = G_ // GROUPM_  # head slices per program (4)
        BM_: tl.constexpr = GROUPM_ * MT_  # 64 rows per m-tile
        VM_: tl.constexpr = BM_ // 2  # 32 rows per vector sub-block
        ST_: tl.constexpr = SQ // SB_  # positions per program (64)
        NTP: tl.constexpr = ST_ // MT_  # position tiles per program (1)
        NT_: tl.constexpr = SGM * NTP  # m-tiles per program (4)
        GL_: tl.constexpr = VM_ // 16
        MKB: tl.constexpr = BM_ // 16
        NKB: tl.constexpr = SKV_ // 16  # 8
        DKB: tl.constexpr = DD // 16
        GRP: tl.constexpr = NKV_ * SB_
        QB: tl.constexpr = NQ_ * DD
        KB: tl.constexpr = NKV_ * DD
        PSTRIDE: tl.constexpr = VM_ * 16 + 16
        PSUB: tl.constexpr = VM_ * 16

        tl.static_assert(BM_ == GROUPM_ * MT_)
        tl.static_assert(NT_ * MT_ == SGM * ST_)
        tl.static_assert(DD % 128 == 0 and SKV_ == 128)  # two quarters per score row
        tl.static_assert(VM_ % 16 == 0 and DD % 16 == 0)
        tl.static_assert(GRID_ * JOBS_ == BND * GRP)  # every (b, kh, sb) covered once
        # L0C holds one QK and one PV accumulator per live version; budget two versions.
        tl.static_assert(2 * (NKB + DKB) * MKB * 256 * 4 <= 256 * 1024)

        # K/V live in L1 for a whole job and outlive every pipeline stage, so they are
        # allocated outside the pipeline loop and keep a single version.
        kg = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")  # B of QK: [N=kv, K=d]
        vg = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")  # B of PV: [K=kv, N=d]

        # Persistent programs: a @tla.jit mix kernel runs at most cube_core_num blocks
        # and gets no AutoBlockify block loop, so the kernel walks its own logical jobs.
        pid = tl.program_id(0)
        for job in tl.static_range(JOBS_):
            prog = job * GRID_ + pid
            bi = prog // GRP
            rr = prog % GRP
            kh = rr // SB_
            sb = rr % SB_
            s0 = sb * ST_
            kv_base = bi * SQ * KB + kh * DD
            h0 = kh * G_

            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base, (SKV_, DD), strides=(KB, 1)), kg
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base, (SKV_, DD), strides=(KB, 1)), vg
                )

            for t in tla.pipeline(NT_):
                # Scalars derived from the induction variable: each stage sees the value
                # of its own logical iteration, which is what replaces the handwritten
                # t / t-1 / t-2 index arithmetic.
                sg = t // NTP  # head slice
                pt = t % NTP  # position tile
                s_tile = s0 + pt * MT_
                q_off = (bi * SQ + s_tile) * QB + (h0 + sg * GROUPM_) * DD

                # Scratch allocated in the loop: the compiler versions all of it, so
                # these single allocations replace the handwritten even/odd buffer pairs.
                qt = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                p_l1 = tla.alloc((NKB, MKB, 16, 16), DT, space="l1")
                qk_a = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
                pv_a = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc = tla.alloc((VM_, SKV_), tl.float32, space="ub")
                prob = tla.alloc((NKB, PSTRIDE), DT, space="ub")
                pvub = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb = tla.alloc((VM_, DD), DT, space="ub")

                # ---- stage 0 (cube): Q(t) -> L1, QK(t) -> L0C -> UB score(t) ----
                with tla.scope.cube().task("qk", stage=0):
                    for g in tl.static_range(GROUPM_):
                        tla.load_gm_to_l1(
                            tla.view(Q + q_off + g * DD, (MT_, DD), strides=(QB, 1)),
                            tla.subview(
                                qt, (0, g * (MT_ // 16), 0, 0), (DKB, MT_ // 16, 16, 16)
                            ),
                        )
                    tla.cube.mmad(qt, kg, qk_a, transpose_b=True, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        qk_a,
                        sc,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                # ---- stage 1 (vector): causal softmax(t) -> P pack -> L1 -------
                with tla.scope.vector().task("softmax", stage=1):
                    sub = tla.sub_block_id()
                    with tla.scope.simd():
                        scale = tla.simd.vdup(SCALE_, tl.float32)
                        one = tla.simd.vdup(1.0, tl.float32)
                        neg = tla.simd.vdup(float("-inf"), tl.float32)
                        lane = tla.simd.vci(0)
                        for row in tl.range(VM_):
                            # rows are head-major (m = g*MT_ + s_local), so the position
                            # is the global row index modulo the per-head tile height
                            pos = s_tile + (sub.to(tl.int32) * VM_ + row) % MT_
                            # signed compares: the upper quarter's limit goes negative
                            # by design, which masks it out entirely
                            m0 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos + 1, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            m1 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos + 1 - 64, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            x0 = tla.simd.vsel(
                                m0, tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale), neg
                            )
                            x1 = tla.simd.vsel(
                                m1,
                                tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale),
                                neg,
                            )
                            # no max subtraction: fp32 throughout, P <= 1 before the cast
                            p0 = tla.simd.vexp(x0)
                            p1 = tla.simd.vexp(x1)
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(tla.simd.vadd(p0, p1))
                            )
                            inv = tla.simd.vdiv(one, total)
                            p0 = tla.simd.vmul(p0, inv)
                            p1 = tla.simd.vmul(p1, inv)
                            pk01, unused0 = tla.simd.vdintlv(
                                tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.A),
                            )
                            tla.simd.vsstb(
                                pk01, prob[0, row * 16], PSTRIDE
                            )  # kv 0..127
                    # Flatten inside the task that writes it, so the view is taken on
                    # this stage's own version of p_l1.
                    p_flat = tla.reshape(p_l1, (NKB, BM_ * 16))
                    tla.copy_ub_to_l1(
                        tla.subview(prob, (0, 0), (NKB, PSUB)),
                        tla.subview(p_flat, (0, sub * PSUB), (NKB, PSUB)),
                    )

                # ---- stage 2 (cube): PV -> L0C -> UB ---------------------------
                with tla.scope.cube().task("pv", stage=2):
                    tla.cube.mmad(p_l1, vg, pv_a, transpose_b=False, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        pv_a,
                        pvub,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                # ---- stage 3 (vector): DT pack -> GM ---------------------------
                with tla.scope.vector().task("out", stage=3):
                    sub_o = tla.sub_block_id()
                    with tla.scope.simd():
                        for row in tl.range(VM_):
                            # D=128 -> exactly one 128-column pack per row
                            for col in tl.static_range(DD // 128):
                                lo = tla.simd.vcvt(
                                    tla.simd.vlds(pvub[row, col * 128]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                hi = tla.simd.vcvt(
                                    tla.simd.vlds(pvub[row, col * 128 + 64]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                pk, unused = tla.simd.vdintlv(lo, hi)
                                tla.simd.vsts(outb[row, col * 128], pk, dist="NORM_B16")
                    for gl in tl.static_range(GL_):
                        # 16-row group -> (head, 16-position block inside that head)
                        grp = sub_o.to(tl.int32) * GL_ + gl
                        blk = grp % (MT_ // 16)
                        hh = h0 + sg * GROUPM_ + grp // (MT_ // 16)
                        o_off = (bi * SQ + s_tile + blk * 16) * QB + hh * DD
                        tla.store_ub_to_gm(
                            tla.subview(outb, (gl * 16, 0), (16, DD)),
                            tla.view(OUT + o_off, (16, DD), strides=(QB, 1)),
                        )

    @tla.jit
    def gqa_c20_pipe_balanced(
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
        MT_: tl.constexpr,
        SB_: tl.constexpr,
        GRID_: tl.constexpr,
        HALF_P_: tl.constexpr,
        SPLIT2_: tl.constexpr,
        BASE_T2_: tl.constexpr,
        EXTRA_T2_: tl.constexpr,
        MAX_T2_: tl.constexpr,
    ):
        """28-core causal-pruned schedule for S=SKV=128, B*NKV=16 (c1 fp16 & c20 bf16).

        - Cores 0..15 (16 cores): each owns one full sb=1 half (s=64..127, SKV=128).
          1 K/V load, 1 pipeline of NT_ tiles; kv 0..63 unconditionally valid.
        - Cores 16..27 (12 cores): share the 16 sb=0 halves (s=0..63, SKV_H=64).
          Round 1: 12 cores cover 12 groups; Round 2: split remaining 4 groups 3-way.
        """
        G_: tl.constexpr = NQ_ // NKV_
        BM_: tl.constexpr = MT_
        VM_: tl.constexpr = BM_ // 2
        ST_: tl.constexpr = SQ // SB_
        NTP: tl.constexpr = ST_ // MT_
        NT_: tl.constexpr = G_ * NTP
        MKB: tl.constexpr = BM_ // 16
        NKB: tl.constexpr = SKV_ // 16
        SKV_H: tl.constexpr = SKV_ // 2
        NKB_H: tl.constexpr = SKV_H // 16
        DKB: tl.constexpr = DD // 16
        QB: tl.constexpr = NQ_ * DD
        KB: tl.constexpr = NKV_ * DD
        PSTRIDE: tl.constexpr = VM_ * 16 + 16
        PSUB: tl.constexpr = VM_ * 16

        tl.static_assert(SB_ == 2 and SKV_ == 128 and DD == 128)
        tl.static_assert(HALF_P_ == BND * NKV_ and GRID_ > HALF_P_)
        tl.static_assert((GRID_ - HALF_P_) % SPLIT2_ == 0)

        pid = tl.program_id(0)

        if pid < HALF_P_:
            # ---- Cores 0..15: sb=1 (s=64..127), SKV=128, 1 K/V load ----
            bi = pid // NKV_
            kh = pid % NKV_
            kv_base = bi * SQ * KB + kh * DD
            h0 = kh * G_

            kg = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")
            vg = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")
            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base, (SKV_, DD), strides=(KB, 1)), kg
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base, (SKV_, DD), strides=(KB, 1)), vg
                )

            for t in tla.pipeline(NT_):
                sg = t // NTP
                pt = t % NTP
                s_tile = ST_ + pt * MT_
                q_off = (bi * SQ + s_tile) * QB + (h0 + sg) * DD

                qt = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                p_l1 = tla.alloc((NKB, MKB, 16, 16), DT, space="l1")
                qk_a = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
                pv_a = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc = tla.alloc((VM_, SKV_), tl.float32, space="ub")
                prob = tla.alloc((NKB, PSTRIDE), DT, space="ub")
                pvub = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb = tla.alloc((VM_, DD), DT, space="ub")

                with tla.scope.cube().task("qk", stage=0):
                    tla.load_gm_to_l1(
                        tla.view(Q + q_off, (MT_, DD), strides=(QB, 1)),
                        tla.subview(qt, (0, 0, 0, 0), (DKB, MKB, 16, 16)),
                    )
                    tla.cube.mmad(qt, kg, qk_a, transpose_b=True, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        qk_a,
                        sc,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("softmax", stage=1):
                    sub = tla.sub_block_id()
                    with tla.scope.simd():
                        scale = tla.simd.vdup(SCALE_, tl.float32)
                        one = tla.simd.vdup(1.0, tl.float32)
                        neg = tla.simd.vdup(float("-inf"), tl.float32)
                        lane = tla.simd.vci(0)
                        for row in tl.range(VM_):
                            pos_rel = pt * MT_ + sub.to(tl.int32) * VM_ + row + 1
                            # kv 0..63 unconditionally valid
                            x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale)
                            m1 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            x1 = tla.simd.vsel(
                                m1,
                                tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale),
                                neg,
                            )
                            p0 = tla.simd.vexp(x0)
                            p1 = tla.simd.vexp(x1)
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
                            tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)
                    p_flat = tla.reshape(p_l1, (NKB, BM_ * 16))
                    tla.copy_ub_to_l1(
                        tla.subview(prob, (0, 0), (NKB, PSUB)),
                        tla.subview(p_flat, (0, sub * PSUB), (NKB, PSUB)),
                    )

                with tla.scope.cube().task("pv", stage=2):
                    tla.cube.mmad(p_l1, vg, pv_a, transpose_b=False, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        pv_a,
                        pvub,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("out", stage=3):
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
        else:
            # ---- Cores 16..27: sb=0 (s=0..63), SKV_H=64 ----
            pid2 = pid - HALF_P_
            kg_h = tla.alloc((DKB, NKB_H, 16, 16), DT, space="l1")
            vg_h = tla.alloc((DKB, NKB_H, 16, 16), DT, space="l1")

            # Round 1: full sb=0 group pid2 (0..11)
            bi1 = pid2 // NKV_
            kh1 = pid2 % NKV_
            kv_base1 = bi1 * SQ * KB + kh1 * DD
            h01 = kh1 * G_

            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base1, (SKV_H, DD), strides=(KB, 1)), kg_h
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base1, (SKV_H, DD), strides=(KB, 1)), vg_h
                )

            for t in tla.pipeline(NT_):
                sg = t // NTP
                pt = t % NTP
                s_tile = pt * MT_
                q_off = (bi1 * SQ + s_tile) * QB + (h01 + sg) * DD

                qt_h = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                p_l1_h = tla.alloc((NKB_H, MKB, 16, 16), DT, space="l1")
                qk_h = tla.alloc((NKB_H, MKB, 16, 16), tl.float32, space="l0c")
                pv_h = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc_h = tla.alloc((VM_, SKV_H), tl.float32, space="ub")
                prob_h = tla.alloc((8, PSTRIDE), DT, space="ub")
                pvub_h = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb_h = tla.alloc((VM_, DD), DT, space="ub")

                with tla.scope.cube().task("qk_h1", stage=0):
                    tla.load_gm_to_l1(
                        tla.view(Q + q_off, (MT_, DD), strides=(QB, 1)),
                        tla.subview(qt_h, (0, 0, 0, 0), (DKB, MKB, 16, 16)),
                    )
                    tla.cube.mmad(qt_h, kg_h, qk_h, transpose_b=True, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        qk_h,
                        sc_h,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("sm_h1", stage=1):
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
                            x0 = tla.simd.vsel(
                                m0,
                                tla.simd.vmul(tla.simd.vlds(sc_h[row, 0]), scale),
                                neg,
                            )
                            p0 = tla.simd.vexp(x0)
                            total = tla.simd.vdupv(tla.simd.vcadd(p0))
                            inv = tla.simd.vdiv(one, total)
                            bf0 = tla.simd.vcvt(
                                tla.simd.vmul(p0, inv), DT, round=tla.simd.ROUND.A
                            )
                            pk0, _u0 = tla.simd.vdintlv(bf0, bf0)
                            tla.simd.vsstb(pk0, prob_h[0, row * 16], PSTRIDE)
                    p_flat_h = tla.reshape(p_l1_h, (NKB_H, BM_ * 16))
                    tla.copy_ub_to_l1(
                        tla.subview(prob_h, (0, 0), (NKB_H, PSUB)),
                        tla.subview(p_flat_h, (0, sub * PSUB), (NKB_H, PSUB)),
                    )

                with tla.scope.cube().task("pv_h1", stage=2):
                    tla.cube.mmad(
                        p_l1_h, vg_h, pv_h, transpose_b=False, clear_accum=True
                    )
                    tla.copy_l0c_to_ub(
                        pv_h,
                        pvub_h,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("out_h1", stage=3):
                    sub_o = tla.sub_block_id()
                    with tla.scope.simd():
                        for row in tl.range(VM_):
                            lo = tla.simd.vcvt(
                                tla.simd.vlds(pvub_h[row, 0]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            hi = tla.simd.vcvt(
                                tla.simd.vlds(pvub_h[row, 64]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            pk, _u = tla.simd.vdintlv(lo, hi)
                            tla.simd.vsts(outb_h[row, 0], pk, dist="NORM_B16")
                    o_off = (bi1 * SQ + s_tile + sub_o.to(tl.int32) * VM_) * QB + (
                        h01 + sg
                    ) * DD
                    tla.store_ub_to_gm(
                        outb_h, tla.view(OUT + o_off, (VM_, DD), strides=(QB, 1))
                    )

            # Round 2: remaining 4 sb=0 groups (12..15) split 3-way across 12 cores
            prog2 = (GRID_ - HALF_P_) + (pid2 // SPLIT2_)
            lane2 = pid2 % SPLIT2_
            bi2 = prog2 // NKV_
            kh2 = prog2 % NKV_
            kv_base2 = bi2 * SQ * KB + kh2 * DD
            h02 = kh2 * G_
            t_start = tl.where(
                lane2 < EXTRA_T2_,
                lane2 * (BASE_T2_ + 1),
                EXTRA_T2_ * (BASE_T2_ + 1) + (lane2 - EXTRA_T2_) * BASE_T2_,
            )
            my_nt = tl.where(lane2 < EXTRA_T2_, BASE_T2_ + 1, BASE_T2_)

            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base2, (SKV_H, DD), strides=(KB, 1)), kg_h
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base2, (SKV_H, DD), strides=(KB, 1)), vg_h
                )

            for t_rel in tla.pipeline(MAX_T2_):
                t2 = t_start + tl.minimum(t_rel, my_nt - 1)
                sg2 = t2 // NTP
                pt2 = t2 % NTP
                s_tile2 = pt2 * MT_
                q_off2 = (bi2 * SQ + s_tile2) * QB + (h02 + sg2) * DD

                qt_h2 = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                p_l1_h2 = tla.alloc((NKB_H, MKB, 16, 16), DT, space="l1")
                qk_h2 = tla.alloc((NKB_H, MKB, 16, 16), tl.float32, space="l0c")
                pv_h2 = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc_h2 = tla.alloc((VM_, SKV_H), tl.float32, space="ub")
                prob_h2 = tla.alloc((8, PSTRIDE), DT, space="ub")
                pvub_h2 = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb_h2 = tla.alloc((VM_, DD), DT, space="ub")

                with tla.scope.cube().task("qk_h2", stage=0):
                    tla.load_gm_to_l1(
                        tla.view(Q + q_off2, (MT_, DD), strides=(QB, 1)),
                        tla.subview(qt_h2, (0, 0, 0, 0), (DKB, MKB, 16, 16)),
                    )
                    tla.cube.mmad(
                        qt_h2, kg_h, qk_h2, transpose_b=True, clear_accum=True
                    )
                    tla.copy_l0c_to_ub(
                        qk_h2,
                        sc_h2,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("sm_h2", stage=1):
                    sub2 = tla.sub_block_id()
                    with tla.scope.simd():
                        scale2 = tla.simd.vdup(SCALE_, tl.float32)
                        one2 = tla.simd.vdup(1.0, tl.float32)
                        neg2 = tla.simd.vdup(float("-inf"), tl.float32)
                        lane_v2 = tla.simd.vci(0)
                        for row in tl.range(VM_):
                            pos_rel = pt2 * MT_ + sub2.to(tl.int32) * VM_ + row + 1
                            m0 = tla.simd.vcmp(
                                lane_v2,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            x0 = tla.simd.vsel(
                                m0,
                                tla.simd.vmul(tla.simd.vlds(sc_h2[row, 0]), scale2),
                                neg2,
                            )
                            p0 = tla.simd.vexp(x0)
                            total = tla.simd.vdupv(tla.simd.vcadd(p0))
                            inv = tla.simd.vdiv(one2, total)
                            bf0 = tla.simd.vcvt(
                                tla.simd.vmul(p0, inv), DT, round=tla.simd.ROUND.A
                            )
                            pk0, _u0 = tla.simd.vdintlv(bf0, bf0)
                            tla.simd.vsstb(pk0, prob_h2[0, row * 16], PSTRIDE)
                    p_flat_h2 = tla.reshape(p_l1_h2, (NKB_H, BM_ * 16))
                    tla.copy_ub_to_l1(
                        tla.subview(prob_h2, (0, 0), (NKB_H, PSUB)),
                        tla.subview(p_flat_h2, (0, sub2 * PSUB), (NKB_H, PSUB)),
                    )

                with tla.scope.cube().task("pv_h2", stage=2):
                    tla.cube.mmad(
                        p_l1_h2, vg_h, pv_h2, transpose_b=False, clear_accum=True
                    )
                    tla.copy_l0c_to_ub(
                        pv_h2,
                        pvub_h2,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("out_h2", stage=3):
                    sub_o2 = tla.sub_block_id()
                    with tla.scope.simd():
                        for row in tl.range(VM_):
                            lo = tla.simd.vcvt(
                                tla.simd.vlds(pvub_h2[row, 0]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            hi = tla.simd.vcvt(
                                tla.simd.vlds(pvub_h2[row, 64]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            pk, _u = tla.simd.vdintlv(lo, hi)
                            tla.simd.vsts(outb_h2[row, 0], pk, dist="NORM_B16")
                    o_off2 = (bi2 * SQ + s_tile2 + sub_o2.to(tl.int32) * VM_) * QB + (
                        h02 + sg2
                    ) * DD
                    tla.store_ub_to_gm(
                        outb_h2, tla.view(OUT + o_off2, (VM_, DD), strides=(QB, 1))
                    )


# --------------------------------------------------------------------------- #
# dispatch guard
# --------------------------------------------------------------------------- #
_ENABLE = _os.environ.get("GQA_TLA_C20_PIPE_OFF") != "1"
_AVAILABLE = _TLA_OK and hasattr(tla, "pipeline") if _TLA_OK else False


def try_forward(query, key, value, scale, is_causal):
    """Run the pipelined c20 kernel, or return None so the caller keeps the al path."""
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
        bq, sq, nq, dd = query.shape
        skv, nkv = key.shape[1], key.shape[2]
        if sq != 128 or skv != 128 or dd != 128 or nq % nkv != 0:
            return None
        if not (
            query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
        ):
            return None
        if query.dtype not in (torch.bfloat16, torch.float16):
            return None
        if key.dtype != query.dtype or value.dtype != query.dtype:
            return None
        dt_tl = tl.bfloat16 if query.dtype == torch.bfloat16 else tl.float16
        half_p = bq * nkv
        cores = cube_cores()
        rem_c = cores - half_p
        rem_g = half_p - rem_c
        out = torch.empty_like(query)
        bm = int(_os.environ.get("GQA_C20_BM", "32"))
        if (
            _os.environ.get("GQA_C20_OLD_GRID") != "1"
            and SB == 2
            and rem_c > 0
            and rem_g > 0
            and rem_c % rem_g == 0
        ):
            split2 = rem_c // rem_g
            nt = (nq // nkv) * ((sq // SB) // bm)
            base_t2 = nt // split2
            extra_t2 = nt % split2
            if base_t2 >= 1:
                max_t2 = base_t2 + (1 if extra_t2 > 0 else 0)
                gqa_c20_pipe_balanced[(cores,)](
                    query,
                    key,
                    value,
                    out,
                    BND=bq,
                    SQ=sq,
                    NQ_=nq,
                    NKV_=nkv,
                    DD=dd,
                    SKV_=skv,
                    SCALE_=float(scale),
                    DT=dt_tl,
                    MT_=bm,
                    SB_=SB,
                    GRID_=cores,
                    HALF_P_=half_p,
                    SPLIT2_=split2,
                    BASE_T2_=base_t2,
                    EXTRA_T2_=extra_t2,
                    MAX_T2_=max_t2,
                    **_OPTIONS,
                )
                return out
        if (bq, sq, nq, dd) != (B, S, NQ, D) or (skv, nkv) != (SKV, NKV):
            return None
        grid, jobs = split_programs(bq * nkv * SB)
        if grid is None:
            return None
        gqa_c20_pipe[(grid,)](
            query,
            key,
            value,
            out,
            BND=bq,
            SQ=sq,
            NQ_=nq,
            NKV_=nkv,
            DD=dd,
            SKV_=skv,
            SCALE_=float(scale),
            DT=dt_tl,
            GROUPM_=GROUPM,
            MT_=MT,
            SB_=SB,
            GRID_=grid,
            JOBS_=jobs,
            **_OPTIONS,
        )
        return out
    except Exception as _exc:  # never break the operator: fall back, but say so once
        global _WARNED
        if not _WARNED:
            _WARNED = True
            import traceback

            print(
                "[gqa_tla_c20_pipe] TLA path failed, falling back to al:",
                type(_exc).__name__,
                _exc,
            )
            traceback.print_exc()
        return None
