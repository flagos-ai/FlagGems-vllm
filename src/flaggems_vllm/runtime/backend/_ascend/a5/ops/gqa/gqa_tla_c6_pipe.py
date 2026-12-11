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

"""c6 GQA on ``tla.pipeline`` -- the compiler-scheduled rewrite of ``gqa_tla_c6``.

    c6: B=2 S=S_kv=256 Nq=128 Nkv=8 D=256  bf16  causal  scale=1/sqrt(256)
    G = Nq/Nkv = 16

Same transformation as ``gqa_tla_c4_pipe``: the handwritten ``tl.static_range(NT_+1)``
software pipeline with its ``tla.sync`` flags and even/odd buffer pairs becomes four
``tla.pipeline`` stages, and the compiler owns synchronization and buffer rotation.  See
that module's docstring and ``cann_bench/_tla_env.py`` for why the handwritten form can
no longer run.

What c6 keeps from the handwritten kernel, because it is what made it fast:

  * K and V are pulled GM->L1 once per job (2 ND2NZ) and reused by all ``NT_`` m-tiles,
    so K/V GM traffic is 8 MiB instead of the ~268 MB the ``al`` path reads at D=256
    (D=256 disables al's single_kv path);
  * an m-tile is **one head x MT_ positions**, so a tile's Q is one strided ``(MT_, D)``
    ND2NZ rather than ``G_`` separate transfers -- the 130 -> 34 nd2nz win;
  * no-max softmax, fp32 scores, bf16 P.

What differs from c4: the mask.  c6 is causal, so each row applies ``vcmp``/``vsel``
against its own position before ``vexp``; the row's position is
``s0 + pt*MT_ + sub*VM_ + row`` because rows inside an m-tile are one head's consecutive
positions.  D=256 also makes the output pack loop run twice instead of once.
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

# the causal shapes this kernel is validated for (B, S, N_q, N_kv, D, S_kv)
C6_SHAPES = (
    (2, 256, 128, 8, 256, 256),  # c6
    (2, 256, 128, 8, 128, 256),  # c10
)

BM = 64  # one head x 64 positions per m-tile
SB = 2  # s-halves: splits the 256 positions into 2 programs per (b, kh)
_OPTIONS = dict(
    sanitize_overflow=False, enable_auto_bind_sub_block=False, enable_preload=False
)
_WARNED = False


if _TLA_OK:

    @tla.jit
    def gqa_c6_pipe(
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
        BM_: tl.constexpr,
        SB_: tl.constexpr,
        GRID_: tl.constexpr,
        JOBS_: tl.constexpr,
    ):
        """Q/K/V/OUT are flat bf16 GM buffers (BSND, contiguous); OUT is written in place.

        Q,OUT : [B, S, Nq,  D]  -> offset ((b*S+s)*Nq + h)*D + d
        K,V   : [B, S, Nkv, D]  -> offset ((b*S+s)*Nkv + kh)*D + d

        One m-tile is one head's ``MT_`` consecutive positions, so a 16-row fractal block
        is a strided ``(16, D)`` read of pitch ``Nq*D`` and the output store is the same
        shape.
        """
        G_: tl.constexpr = NQ_ // NKV_  # q heads per kv head (16)
        MT_: tl.constexpr = BM_  # positions per m-tile (64)
        VM_: tl.constexpr = BM_ // 2  # rows per vector sub-block (Fixpipe ROW_SPLIT)
        ST_: tl.constexpr = SQ // SB_  # positions per program (128)
        NTP: tl.constexpr = ST_ // MT_  # position tiles per program (2)
        NT_: tl.constexpr = G_ * NTP  # m-tiles per program (16 heads x 2 = 32)
        GL_: tl.constexpr = VM_ // 16  # 16-row groups per sub-block
        MKB: tl.constexpr = BM_ // 16
        NKB: tl.constexpr = SKV_ // 16
        DKB: tl.constexpr = DD // 16
        GRP: tl.constexpr = NKV_ * SB_
        QB: tl.constexpr = NQ_ * DD  # Q/OUT row stride (one position)
        KB: tl.constexpr = NKV_ * DD  # K/V row stride (one kv position)
        PSTRIDE: tl.constexpr = VM_ * 16 + 16
        PSUB: tl.constexpr = VM_ * 16

        tl.static_assert(BM_ % 16 == 0 and VM_ % 16 == 0)
        tl.static_assert(NT_ * MT_ == G_ * ST_)  # heads x position tiles
        tl.static_assert(DD % 128 == 0 and SKV_ == 256)  # 4 quarters per score row
        tl.static_assert(GRID_ * JOBS_ == BND * GRP)  # every (b, kh, sb) covered once
        tl.static_assert(NKB * DKB * 256 * 2 <= 128 * 1024 + 1)  # K tile 128 KiB
        # L0C holds one QK and one PV accumulator per live version; budget two versions.
        tl.static_assert(2 * (NKB + DKB) * MKB * 256 * 4 <= 256 * 1024)

        # K/V live in L1 for a whole job and outlive every pipeline stage, so they are
        # allocated outside the pipeline loop and keep a single version.
        kg = tla.alloc(
            (DKB, NKB, 16, 16), tl.bfloat16, space="l1"
        )  # B of QK: [N=kv, K=d]
        vg = tla.alloc(
            (DKB, NKB, 16, 16), tl.bfloat16, space="l1"
        )  # B of PV: [K=kv, N=d]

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
            kv_base = bi * SQ * KB + kh * DD  # K/V[b, 0, kh, 0]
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
                sg = t // NTP  # head slice inside this kv head
                pt = t % NTP  # position tile inside this program's s-half
                s_tile = s0 + pt * MT_
                q_off = (bi * SQ + s_tile) * QB + (h0 + sg) * DD

                # Scratch allocated in the loop: the compiler versions all of it, so
                # these single allocations replace the handwritten even/odd buffer pairs.
                qt = tla.alloc((DKB, MKB, 16, 16), tl.bfloat16, space="l1")
                p_l1 = tla.alloc((NKB, MKB, 16, 16), tl.bfloat16, space="l1")
                qk_a = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
                pv_a = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc = tla.alloc((VM_, SKV_), tl.float32, space="ub")
                prob = tla.alloc((NKB, PSTRIDE), tl.bfloat16, space="ub")
                pvub = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb = tla.alloc((VM_, DD), tl.bfloat16, space="ub")

                # ---- stage 0 (cube): Q(t) -> L1, QK(t) -> L0C -> UB score(t) ----
                with tla.scope.cube().task("qk", stage=0):
                    tla.load_gm_to_l1(
                        tla.view(Q + q_off, (MT_, DD), strides=(QB, 1)),
                        tla.subview(qt, (0, 0, 0, 0), (DKB, MT_ // 16, 16, 16)),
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
                            # rows of an m-tile are one head's consecutive positions, so
                            # the causal limit is just the row's own position
                            pos = s_tile + sub.to(tl.int32) * VM_ + row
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
                            m2 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos + 1 - 128, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            m3 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos + 1 - 192, tl.int32),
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
                            x2 = tla.simd.vsel(
                                m2,
                                tla.simd.vmul(tla.simd.vlds(sc[row, 128]), scale),
                                neg,
                            )
                            x3 = tla.simd.vsel(
                                m3,
                                tla.simd.vmul(tla.simd.vlds(sc[row, 192]), scale),
                                neg,
                            )
                            p0 = tla.simd.vexp(x0)
                            p1 = tla.simd.vexp(x1)
                            p2 = tla.simd.vexp(x2)
                            p3 = tla.simd.vexp(x3)
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(
                                    tla.simd.vadd(
                                        tla.simd.vadd(p0, p1), tla.simd.vadd(p2, p3)
                                    )
                                )
                            )
                            inv = tla.simd.vdiv(one, total)
                            p0 = tla.simd.vmul(p0, inv)
                            p1 = tla.simd.vmul(p1, inv)
                            p2 = tla.simd.vmul(p2, inv)
                            p3 = tla.simd.vmul(p3, inv)
                            pk01, unused0 = tla.simd.vdintlv(
                                tla.simd.vcvt(p0, tl.bfloat16, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p1, tl.bfloat16, round=tla.simd.ROUND.A),
                            )
                            pk23, unused1 = tla.simd.vdintlv(
                                tla.simd.vcvt(p2, tl.bfloat16, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p3, tl.bfloat16, round=tla.simd.ROUND.A),
                            )
                            tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk23, prob[8, row * 16], PSTRIDE)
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

                # ---- stage 3 (vector): bf16 pack -> GM -------------------------
                with tla.scope.vector().task("out", stage=3):
                    sub_o = tla.sub_block_id()
                    with tla.scope.simd():
                        for row in tl.range(VM_):
                            for col in tl.static_range(DD // 128):
                                bf_lo = tla.simd.vcvt(
                                    tla.simd.vlds(pvub[row, col * 128]),
                                    tl.bfloat16,
                                    round=tla.simd.ROUND.A,
                                )
                                bf_hi = tla.simd.vcvt(
                                    tla.simd.vlds(pvub[row, col * 128 + 64]),
                                    tl.bfloat16,
                                    round=tla.simd.ROUND.A,
                                )
                                pk, unused = tla.simd.vdintlv(bf_lo, bf_hi)
                                tla.simd.vsts(outb[row, col * 128], pk, dist="NORM_B16")
                    for gl in tl.static_range(GL_):
                        grp = sub_o.to(tl.int32) * GL_ + gl
                        blk = grp % (MT_ // 16)
                        s_ = s_tile + blk * 16
                        tla.store_ub_to_gm(
                            tla.subview(outb, (gl * 16, 0), (16, DD)),
                            tla.view(
                                OUT + (bi * SQ + s_) * QB + (h0 + sg) * DD,
                                (16, DD),
                                strides=(QB, 1),
                            ),
                        )

    @tla.jit
    def gqa_c6_pipe_balanced(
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
        BM_: tl.constexpr,
        SB_: tl.constexpr,
        GRID_: tl.constexpr,
        HALF_P_: tl.constexpr,
        SPLIT2_: tl.constexpr,
        BASE_T2_: tl.constexpr,
        EXTRA_T2_: tl.constexpr,
        MAX_T2_: tl.constexpr,
    ):
        """28-core causal-pruned schedule for c6 (16 KV groups, SB=2).

        - Cores 0..15 (16 cores): each owns one full sb=1 half (s=128..255, 32 tiles,
          SKV=256). Quarters 0..1 (kv=0..127) are unconditionally valid -> no mask ops.
        - Cores 16..27 (12 cores): share the 16 sb=0 halves (s=0..127), where kv=128..255
          are 100% masked out -> SKV_H=128 (half K/V, half QK/PV MACs, half softmax).
          Round 1: 12 cores cover 12 groups (32 half-tiles).
          Round 2: 12 cores split remaining 4 groups 3-way (at most 11 half-tiles).
        """
        G_: tl.constexpr = NQ_ // NKV_
        MT_: tl.constexpr = BM_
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

        tl.static_assert(SB_ == 2 and SKV_ == 256 and DD % 128 == 0)
        tl.static_assert(HALF_P_ == BND * NKV_)
        tl.static_assert(GRID_ > HALF_P_)
        tl.static_assert((GRID_ - HALF_P_) % SPLIT2_ == 0)

        pid = tl.program_id(0)

        if pid < HALF_P_:
            # ---- Cores 0..15: sb=1 (s=128..255), full SKV=256, 1 K/V load ----
            bi = pid // NKV_
            kh = pid % NKV_
            kv_base = bi * SQ * KB + kh * DD
            h0 = kh * G_

            kg = tla.alloc((DKB, NKB, 16, 16), tl.bfloat16, space="l1")
            vg = tla.alloc((DKB, NKB, 16, 16), tl.bfloat16, space="l1")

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

                qt = tla.alloc((DKB, MKB, 16, 16), tl.bfloat16, space="l1")
                p_l1 = tla.alloc((NKB, MKB, 16, 16), tl.bfloat16, space="l1")
                qk_a = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
                pv_a = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc = tla.alloc((VM_, SKV_), tl.float32, space="ub")
                prob = tla.alloc((NKB, PSTRIDE), tl.bfloat16, space="ub")
                pvub = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb = tla.alloc((VM_, DD), tl.bfloat16, space="ub")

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
                            pos = s_tile + sub.to(tl.int32) * VM_ + row
                            # s_tile >= 128 => kv 0..127 are unconditionally valid
                            x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale)
                            x1 = tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale)
                            m2 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos + 1 - 128, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            m3 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos + 1 - 192, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            x2 = tla.simd.vsel(
                                m2,
                                tla.simd.vmul(tla.simd.vlds(sc[row, 128]), scale),
                                neg,
                            )
                            x3 = tla.simd.vsel(
                                m3,
                                tla.simd.vmul(tla.simd.vlds(sc[row, 192]), scale),
                                neg,
                            )
                            p0 = tla.simd.vexp(x0)
                            p1 = tla.simd.vexp(x1)
                            p2 = tla.simd.vexp(x2)
                            p3 = tla.simd.vexp(x3)
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(
                                    tla.simd.vadd(
                                        tla.simd.vadd(p0, p1), tla.simd.vadd(p2, p3)
                                    )
                                )
                            )
                            inv = tla.simd.vdiv(one, total)
                            p0 = tla.simd.vmul(p0, inv)
                            p1 = tla.simd.vmul(p1, inv)
                            p2 = tla.simd.vmul(p2, inv)
                            p3 = tla.simd.vmul(p3, inv)
                            pk01, unused0 = tla.simd.vdintlv(
                                tla.simd.vcvt(p0, tl.bfloat16, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p1, tl.bfloat16, round=tla.simd.ROUND.A),
                            )
                            pk23, unused1 = tla.simd.vdintlv(
                                tla.simd.vcvt(p2, tl.bfloat16, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p3, tl.bfloat16, round=tla.simd.ROUND.A),
                            )
                            tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk23, prob[8, row * 16], PSTRIDE)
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
                            for col in tl.static_range(DD // 128):
                                bf_lo = tla.simd.vcvt(
                                    tla.simd.vlds(pvub[row, col * 128]),
                                    tl.bfloat16,
                                    round=tla.simd.ROUND.A,
                                )
                                bf_hi = tla.simd.vcvt(
                                    tla.simd.vlds(pvub[row, col * 128 + 64]),
                                    tl.bfloat16,
                                    round=tla.simd.ROUND.A,
                                )
                                pk, unused = tla.simd.vdintlv(bf_lo, bf_hi)
                                tla.simd.vsts(outb[row, col * 128], pk, dist="NORM_B16")
                    o_off = (bi * SQ + s_tile + sub_o.to(tl.int32) * VM_) * QB + (
                        h0 + sg
                    ) * DD
                    tla.store_ub_to_gm(
                        outb, tla.view(OUT + o_off, (VM_, DD), strides=(QB, 1))
                    )
        else:
            # ---- Cores 16..27: sb=0 (s=0..127), causal-pruned SKV_H=128 ----
            pid2 = pid - HALF_P_
            kg_h = tla.alloc((DKB, NKB_H, 16, 16), tl.bfloat16, space="l1")
            vg_h = tla.alloc((DKB, NKB_H, 16, 16), tl.bfloat16, space="l1")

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

                qt_h = tla.alloc((DKB, MKB, 16, 16), tl.bfloat16, space="l1")
                p_l1_h = tla.alloc((NKB_H, MKB, 16, 16), tl.bfloat16, space="l1")
                qk_h = tla.alloc((NKB_H, MKB, 16, 16), tl.float32, space="l0c")
                pv_h = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc_h = tla.alloc((VM_, SKV_H), tl.float32, space="ub")
                prob_h = tla.alloc((NKB_H, PSTRIDE), tl.bfloat16, space="ub")
                pvub_h = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb_h = tla.alloc((VM_, DD), tl.bfloat16, space="ub")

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

                with tla.scope.vector().task("softmax_h1", stage=1):
                    sub = tla.sub_block_id()
                    with tla.scope.simd():
                        scale = tla.simd.vdup(SCALE_, tl.float32)
                        one = tla.simd.vdup(1.0, tl.float32)
                        neg = tla.simd.vdup(float("-inf"), tl.float32)
                        lane = tla.simd.vci(0)
                        for row in tl.range(VM_):
                            pos = s_tile + sub.to(tl.int32) * VM_ + row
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
                                m0,
                                tla.simd.vmul(tla.simd.vlds(sc_h[row, 0]), scale),
                                neg,
                            )
                            x1 = tla.simd.vsel(
                                m1,
                                tla.simd.vmul(tla.simd.vlds(sc_h[row, 64]), scale),
                                neg,
                            )
                            p0 = tla.simd.vexp(x0)
                            p1 = tla.simd.vexp(x1)
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(tla.simd.vadd(p0, p1))
                            )
                            inv = tla.simd.vdiv(one, total)
                            p0 = tla.simd.vmul(p0, inv)
                            p1 = tla.simd.vmul(p1, inv)
                            pk01, unused0 = tla.simd.vdintlv(
                                tla.simd.vcvt(p0, tl.bfloat16, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p1, tl.bfloat16, round=tla.simd.ROUND.A),
                            )
                            tla.simd.vsstb(pk01, prob_h[0, row * 16], PSTRIDE)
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
                            for col in tl.static_range(DD // 128):
                                bf_lo = tla.simd.vcvt(
                                    tla.simd.vlds(pvub_h[row, col * 128]),
                                    tl.bfloat16,
                                    round=tla.simd.ROUND.A,
                                )
                                bf_hi = tla.simd.vcvt(
                                    tla.simd.vlds(pvub_h[row, col * 128 + 64]),
                                    tl.bfloat16,
                                    round=tla.simd.ROUND.A,
                                )
                                pk, unused = tla.simd.vdintlv(bf_lo, bf_hi)
                                tla.simd.vsts(
                                    outb_h[row, col * 128], pk, dist="NORM_B16"
                                )
                    o_off = (bi1 * SQ + s_tile + sub_o.to(tl.int32) * VM_) * QB + (
                        h01 + sg
                    ) * DD
                    tla.store_ub_to_gm(
                        outb_h, tla.view(OUT + o_off, (VM_, DD), strides=(QB, 1))
                    )

            # Round 2: remaining 4 sb=0 groups (12..15) split SPLIT2_-way across 12 cores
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

                qt_h2 = tla.alloc((DKB, MKB, 16, 16), tl.bfloat16, space="l1")
                p_l1_h2 = tla.alloc((NKB_H, MKB, 16, 16), tl.bfloat16, space="l1")
                qk_h2 = tla.alloc((NKB_H, MKB, 16, 16), tl.float32, space="l0c")
                pv_h2 = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc_h2 = tla.alloc((VM_, SKV_H), tl.float32, space="ub")
                prob_h2 = tla.alloc((NKB_H, PSTRIDE), tl.bfloat16, space="ub")
                pvub_h2 = tla.alloc((VM_, DD), tl.float32, space="ub")
                outb_h2 = tla.alloc((VM_, DD), tl.bfloat16, space="ub")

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

                with tla.scope.vector().task("softmax_h2", stage=1):
                    sub2 = tla.sub_block_id()
                    with tla.scope.simd():
                        scale2 = tla.simd.vdup(SCALE_, tl.float32)
                        one2 = tla.simd.vdup(1.0, tl.float32)
                        neg2 = tla.simd.vdup(float("-inf"), tl.float32)
                        lane_v2 = tla.simd.vci(0)
                        for row in tl.range(VM_):
                            pos = s_tile2 + sub2.to(tl.int32) * VM_ + row
                            m0 = tla.simd.vcmp(
                                lane_v2,
                                tla.simd.vdup(pos + 1, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            m1 = tla.simd.vcmp(
                                lane_v2,
                                tla.simd.vdup(pos + 1 - 64, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            x0 = tla.simd.vsel(
                                m0,
                                tla.simd.vmul(tla.simd.vlds(sc_h2[row, 0]), scale2),
                                neg2,
                            )
                            x1 = tla.simd.vsel(
                                m1,
                                tla.simd.vmul(tla.simd.vlds(sc_h2[row, 64]), scale2),
                                neg2,
                            )
                            p0 = tla.simd.vexp(x0)
                            p1 = tla.simd.vexp(x1)
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(tla.simd.vadd(p0, p1))
                            )
                            inv = tla.simd.vdiv(one2, total)
                            p0 = tla.simd.vmul(p0, inv)
                            p1 = tla.simd.vmul(p1, inv)
                            pk01, unused0 = tla.simd.vdintlv(
                                tla.simd.vcvt(p0, tl.bfloat16, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p1, tl.bfloat16, round=tla.simd.ROUND.A),
                            )
                            tla.simd.vsstb(pk01, prob_h2[0, row * 16], PSTRIDE)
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
                            for col in tl.static_range(DD // 128):
                                bf_lo = tla.simd.vcvt(
                                    tla.simd.vlds(pvub_h2[row, col * 128]),
                                    tl.bfloat16,
                                    round=tla.simd.ROUND.A,
                                )
                                bf_hi = tla.simd.vcvt(
                                    tla.simd.vlds(pvub_h2[row, col * 128 + 64]),
                                    tl.bfloat16,
                                    round=tla.simd.ROUND.A,
                                )
                                pk, unused = tla.simd.vdintlv(bf_lo, bf_hi)
                                tla.simd.vsts(
                                    outb_h2[row, col * 128], pk, dist="NORM_B16"
                                )
                    o_off2 = (bi2 * SQ + s_tile2 + sub_o2.to(tl.int32) * VM_) * QB + (
                        h02 + sg2
                    ) * DD
                    tla.store_ub_to_gm(
                        outb_h2, tla.view(OUT + o_off2, (VM_, DD), strides=(QB, 1))
                    )

    @tla.jit
    def gqa_c6_pipe_q4(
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
        """4-quarter causal-pruned exact-balanced 28-core schedule for S=SKV=256.

        Each of the 16 (b, kh) groups has 4 position quarters (MT=64, G=16 heads each):
          pt=0 (s=  0.. 63): SKV= 64 (weight 0.25 ->  4.0 units)
          pt=1 (s= 64..127): SKV=128 (weight 0.50 ->  8.0 units)
          pt=2 (s=128..191): SKV=192 (weight 0.75 -> 12.0 units)
          pt=3 (s=192..255): SKV=256 (weight 1.00 -> 16.0 units)

        Exact 28-core balance (23.0 vs 23.0 units, 99.4% of theoretical 22.86):
          - Cores  0..15 (16 cores):
              Phase 1: own group pid   pt=3 (16 tiles @ SKV=256, 16.0 units)
              Phase 2: own group pid   pt=0 (16 tiles @ SKV= 64,  4.0 units)
              Phase 3: rem groups 12..15 pt=2 (4 tiles @ SKV=192, 3.0 units)
          - Cores 16..27 (12 cores):
              Phase 1: own group pid2  pt=2 (16 tiles @ SKV=192, 12.0 units)
              Phase 2: own group pid2  pt=1 (16 tiles @ SKV=128,  8.0 units)
              Phase 3: rem groups 12..15 pt=1 (5-6 tiles @ SKV=128, 3.0 units)
        """
        G_: tl.constexpr = NQ_ // NKV_
        MT_: tl.constexpr = BM_
        VM_: tl.constexpr = BM_ // 2
        MKB: tl.constexpr = BM_ // 16
        DKB: tl.constexpr = DD // 16
        QB: tl.constexpr = NQ_ * DD
        KB: tl.constexpr = NKV_ * DD
        PSTRIDE: tl.constexpr = VM_ * 16 + 16
        PSUB: tl.constexpr = VM_ * 16

        SKV1: tl.constexpr = 64
        SKV2: tl.constexpr = 128
        SKV3: tl.constexpr = 192
        SKV4: tl.constexpr = 256
        NKB1: tl.constexpr = 4
        NKB2: tl.constexpr = 8
        NKB3: tl.constexpr = 12
        NKB4: tl.constexpr = 16
        HEADS_A3: tl.constexpr = G_ // SPLIT_A_

        tl.static_assert(SQ == 256 and SKV_ == 256 and BM_ == 64 and DD % 128 == 0)
        tl.static_assert(HALF_P_ == BND * NKV_ and GRID_ > HALF_P_)
        tl.static_assert(G_ % SPLIT_A_ == 0)

        pid = tl.program_id(0)

        if pid < HALF_P_:
            # ================================================================
            # Cores 0..15: pt=3 (SKV=256) + pt=0 (SKV=64) + rem pt=2 (SKV=192)
            # ================================================================
            bi = pid // NKV_
            kh = pid % NKV_
            kv_base = bi * SQ * KB + kh * DD
            h0 = kh * G_

            # ---- Phase 1: pt=3 (s=192..255), SKV=256, G_ tiles ----
            kg4 = tla.alloc((DKB, NKB4, 16, 16), DT, space="l1")
            vg4 = tla.alloc((DKB, NKB4, 16, 16), DT, space="l1")
            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base, (SKV4, DD), strides=(KB, 1)), kg4
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base, (SKV4, DD), strides=(KB, 1)), vg4
                )

            for sg in tla.pipeline(G_):
                q_off = (bi * SQ + 192) * QB + (h0 + sg) * DD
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
                            # s in 192..255 => kv 0..191 unconditionally valid
                            pos_rel = sub.to(tl.int32) * VM_ + row + 1
                            x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale)
                            x1 = tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale)
                            x2 = tla.simd.vmul(tla.simd.vlds(sc[row, 128]), scale)
                            m3 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            x3 = tla.simd.vsel(
                                m3,
                                tla.simd.vmul(tla.simd.vlds(sc[row, 192]), scale),
                                neg,
                            )
                            p0 = tla.simd.vexp(x0)
                            p1 = tla.simd.vexp(x1)
                            p2 = tla.simd.vexp(x2)
                            p3 = tla.simd.vexp(x3)
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(
                                    tla.simd.vadd(
                                        tla.simd.vadd(p0, p1), tla.simd.vadd(p2, p3)
                                    )
                                )
                            )
                            inv = tla.simd.vdiv(one, total)
                            p0 = tla.simd.vmul(p0, inv)
                            p1 = tla.simd.vmul(p1, inv)
                            p2 = tla.simd.vmul(p2, inv)
                            p3 = tla.simd.vmul(p3, inv)
                            pk01, _u0 = tla.simd.vdintlv(
                                tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.A),
                            )
                            pk23, _u1 = tla.simd.vdintlv(
                                tla.simd.vcvt(p2, DT, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p3, DT, round=tla.simd.ROUND.A),
                            )
                            tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk23, prob[8, row * 16], PSTRIDE)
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
                            for col in tl.static_range(DD // 128):
                                bf_lo = tla.simd.vcvt(
                                    tla.simd.vlds(pvub[row, col * 128]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                bf_hi = tla.simd.vcvt(
                                    tla.simd.vlds(pvub[row, col * 128 + 64]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                tla.simd.vsts(outb[row, col * 128], pk, dist="NORM_B16")
                    o_off = (bi * SQ + 192 + sub_o.to(tl.int32) * VM_) * QB + (
                        h0 + sg
                    ) * DD
                    tla.store_ub_to_gm(
                        outb, tla.view(OUT + o_off, (VM_, DD), strides=(QB, 1))
                    )

            # ---- Phase 2: pt=0 (s=0..63), SKV=64, G_ tiles ----
            kg1 = tla.alloc((DKB, NKB1, 16, 16), DT, space="l1")
            vg1 = tla.alloc((DKB, NKB1, 16, 16), DT, space="l1")
            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base, (SKV1, DD), strides=(KB, 1)), kg1
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base, (SKV1, DD), strides=(KB, 1)), vg1
                )

            for sg in tla.pipeline(G_):
                q_off = (bi * SQ) * QB + (h0 + sg) * DD
                qt1 = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                p_l11 = tla.alloc((NKB1, MKB, 16, 16), DT, space="l1")
                qk_a1 = tla.alloc((NKB1, MKB, 16, 16), tl.float32, space="l0c")
                pv_a1 = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc1 = tla.alloc((VM_, SKV1), tl.float32, space="ub")
                prob1 = tla.alloc((8, PSTRIDE), DT, space="ub")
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
                            pos_rel = sub.to(tl.int32) * VM_ + row + 1
                            m0 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            x0 = tla.simd.vsel(
                                m0,
                                tla.simd.vmul(tla.simd.vlds(sc1[row, 0]), scale),
                                neg,
                            )
                            p0 = tla.simd.vexp(x0)
                            total = tla.simd.vdupv(tla.simd.vcadd(p0))
                            inv = tla.simd.vdiv(one, total)
                            p0 = tla.simd.vmul(p0, inv)
                            bf0 = tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.A)
                            pk0, _u0 = tla.simd.vdintlv(bf0, bf0)
                            tla.simd.vsstb(pk0, prob1[0, row * 16], PSTRIDE)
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
                            for col in tl.static_range(DD // 128):
                                bf_lo = tla.simd.vcvt(
                                    tla.simd.vlds(pvub1[row, col * 128]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                bf_hi = tla.simd.vcvt(
                                    tla.simd.vlds(pvub1[row, col * 128 + 64]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                tla.simd.vsts(
                                    outb1[row, col * 128], pk, dist="NORM_B16"
                                )
                    o_off = (bi * SQ + sub_o.to(tl.int32) * VM_) * QB + (h0 + sg) * DD
                    tla.store_ub_to_gm(
                        outb1, tla.view(OUT + o_off, (VM_, DD), strides=(QB, 1))
                    )

            # ---- Phase 3: remaining 4 groups' pt=2 (s=128..191), SKV=192 ----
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

            for t_rel in tla.pipeline(HEADS_A3):
                sg3 = lane3 * HEADS_A3 + t_rel
                q_off3 = (bi3 * SQ + 128) * QB + (h03 + sg3) * DD
                qt3 = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                p_l13 = tla.alloc((NKB3, MKB, 16, 16), DT, space="l1")
                qk_a3 = tla.alloc((NKB3, MKB, 16, 16), tl.float32, space="l0c")
                pv_a3 = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc3 = tla.alloc((VM_, SKV3), tl.float32, space="ub")
                prob3 = tla.alloc((16, PSTRIDE), DT, space="ub")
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
                            pos_rel = sub.to(tl.int32) * VM_ + row + 1
                            x0 = tla.simd.vmul(tla.simd.vlds(sc3[row, 0]), scale)
                            x1 = tla.simd.vmul(tla.simd.vlds(sc3[row, 64]), scale)
                            m2 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            x2 = tla.simd.vsel(
                                m2,
                                tla.simd.vmul(tla.simd.vlds(sc3[row, 128]), scale),
                                neg,
                            )
                            p0 = tla.simd.vexp(x0)
                            p1 = tla.simd.vexp(x1)
                            p2 = tla.simd.vexp(x2)
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(tla.simd.vadd(tla.simd.vadd(p0, p1), p2))
                            )
                            inv = tla.simd.vdiv(one, total)
                            p0 = tla.simd.vmul(p0, inv)
                            p1 = tla.simd.vmul(p1, inv)
                            p2 = tla.simd.vmul(p2, inv)
                            pk01, _u0 = tla.simd.vdintlv(
                                tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.A),
                            )
                            bf2 = tla.simd.vcvt(p2, DT, round=tla.simd.ROUND.A)
                            pk2z, _u1 = tla.simd.vdintlv(bf2, bf2)
                            tla.simd.vsstb(pk01, prob3[0, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk2z, prob3[8, row * 16], PSTRIDE)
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
                            for col in tl.static_range(DD // 128):
                                bf_lo = tla.simd.vcvt(
                                    tla.simd.vlds(pvub3[row, col * 128]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                bf_hi = tla.simd.vcvt(
                                    tla.simd.vlds(pvub3[row, col * 128 + 64]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                tla.simd.vsts(
                                    outb3[row, col * 128], pk, dist="NORM_B16"
                                )
                    o_off3 = (bi3 * SQ + 128 + sub_o.to(tl.int32) * VM_) * QB + (
                        h03 + sg3
                    ) * DD
                    tla.store_ub_to_gm(
                        outb3, tla.view(OUT + o_off3, (VM_, DD), strides=(QB, 1))
                    )
        else:
            # ================================================================
            # Cores 16..27: pt=2 (SKV=192) + pt=1 (SKV=128) + rem pt=1 (SKV=128)
            # ================================================================
            pid2 = pid - HALF_P_
            bi1 = pid2 // NKV_
            kh1 = pid2 % NKV_
            kv_base1 = bi1 * SQ * KB + kh1 * DD
            h01 = kh1 * G_

            # ---- Phase 1: pt=2 (s=128..191), SKV=192, G_ tiles ----
            kg3b = tla.alloc((DKB, NKB3, 16, 16), DT, space="l1")
            vg3b = tla.alloc((DKB, NKB3, 16, 16), DT, space="l1")
            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base1, (SKV3, DD), strides=(KB, 1)), kg3b
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base1, (SKV3, DD), strides=(KB, 1)), vg3b
                )

            for sg in tla.pipeline(G_):
                q_off = (bi1 * SQ + 128) * QB + (h01 + sg) * DD
                qt = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                p_l1 = tla.alloc((NKB3, MKB, 16, 16), DT, space="l1")
                qk_a = tla.alloc((NKB3, MKB, 16, 16), tl.float32, space="l0c")
                pv_a = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc = tla.alloc((VM_, SKV3), tl.float32, space="ub")
                prob = tla.alloc((16, PSTRIDE), DT, space="ub")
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
                            pos_rel = sub.to(tl.int32) * VM_ + row + 1
                            x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale)
                            x1 = tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale)
                            m2 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            x2 = tla.simd.vsel(
                                m2,
                                tla.simd.vmul(tla.simd.vlds(sc[row, 128]), scale),
                                neg,
                            )
                            p0 = tla.simd.vexp(x0)
                            p1 = tla.simd.vexp(x1)
                            p2 = tla.simd.vexp(x2)
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(tla.simd.vadd(tla.simd.vadd(p0, p1), p2))
                            )
                            inv = tla.simd.vdiv(one, total)
                            p0 = tla.simd.vmul(p0, inv)
                            p1 = tla.simd.vmul(p1, inv)
                            p2 = tla.simd.vmul(p2, inv)
                            pk01, _u0 = tla.simd.vdintlv(
                                tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.A),
                            )
                            bf2 = tla.simd.vcvt(p2, DT, round=tla.simd.ROUND.A)
                            pk2z, _u1 = tla.simd.vdintlv(bf2, bf2)
                            tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)
                            tla.simd.vsstb(pk2z, prob[8, row * 16], PSTRIDE)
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
                            for col in tl.static_range(DD // 128):
                                bf_lo = tla.simd.vcvt(
                                    tla.simd.vlds(pvub[row, col * 128]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                bf_hi = tla.simd.vcvt(
                                    tla.simd.vlds(pvub[row, col * 128 + 64]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                tla.simd.vsts(outb[row, col * 128], pk, dist="NORM_B16")
                    o_off = (bi1 * SQ + 128 + sub_o.to(tl.int32) * VM_) * QB + (
                        h01 + sg
                    ) * DD
                    tla.store_ub_to_gm(
                        outb, tla.view(OUT + o_off, (VM_, DD), strides=(QB, 1))
                    )

            # ---- Phase 2: pt=1 (s=64..127), SKV=128, G_ tiles ----
            kg2 = tla.alloc((DKB, NKB2, 16, 16), DT, space="l1")
            vg2 = tla.alloc((DKB, NKB2, 16, 16), DT, space="l1")
            with tla.scope.cube():
                tla.load_gm_to_l1(
                    tla.view(K + kv_base1, (SKV2, DD), strides=(KB, 1)), kg2
                )
                tla.load_gm_to_l1(
                    tla.view(V + kv_base1, (SKV2, DD), strides=(KB, 1)), vg2
                )

            for sg in tla.pipeline(G_):
                q_off = (bi1 * SQ + 64) * QB + (h01 + sg) * DD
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
                            pos_rel = sub.to(tl.int32) * VM_ + row + 1
                            x0 = tla.simd.vmul(tla.simd.vlds(sc2[row, 0]), scale)
                            m1 = tla.simd.vcmp(
                                lane,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            x1 = tla.simd.vsel(
                                m1,
                                tla.simd.vmul(tla.simd.vlds(sc2[row, 64]), scale),
                                neg,
                            )
                            p0 = tla.simd.vexp(x0)
                            p1 = tla.simd.vexp(x1)
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(tla.simd.vadd(p0, p1))
                            )
                            inv = tla.simd.vdiv(one, total)
                            p0 = tla.simd.vmul(p0, inv)
                            p1 = tla.simd.vmul(p1, inv)
                            pk01, _u0 = tla.simd.vdintlv(
                                tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.A),
                            )
                            tla.simd.vsstb(pk01, prob2[0, row * 16], PSTRIDE)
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
                            for col in tl.static_range(DD // 128):
                                bf_lo = tla.simd.vcvt(
                                    tla.simd.vlds(pvub2[row, col * 128]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                bf_hi = tla.simd.vcvt(
                                    tla.simd.vlds(pvub2[row, col * 128 + 64]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                tla.simd.vsts(
                                    outb2[row, col * 128], pk, dist="NORM_B16"
                                )
                    o_off = (bi1 * SQ + 64 + sub_o.to(tl.int32) * VM_) * QB + (
                        h01 + sg
                    ) * DD
                    tla.store_ub_to_gm(
                        outb2, tla.view(OUT + o_off, (VM_, DD), strides=(QB, 1))
                    )

            # ---- Phase 3: remaining 4 groups' pt=1 (s=64..127), SKV=128 ----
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
                sg2 = t_start + tl.minimum(t_rel, my_nt - 1)
                q_off2 = (bi2 * SQ + 64) * QB + (h02 + sg2) * DD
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
                            pos_rel = sub2.to(tl.int32) * VM_ + row + 1
                            x0 = tla.simd.vmul(tla.simd.vlds(sc2b[row, 0]), scale2)
                            m1 = tla.simd.vcmp(
                                lane_v2,
                                tla.simd.vdup(pos_rel, tl.int32),
                                op=tla.simd.CMP.LT,
                            )
                            x1 = tla.simd.vsel(
                                m1,
                                tla.simd.vmul(tla.simd.vlds(sc2b[row, 64]), scale2),
                                neg2,
                            )
                            p0 = tla.simd.vexp(x0)
                            p1 = tla.simd.vexp(x1)
                            total = tla.simd.vdupv(
                                tla.simd.vcadd(tla.simd.vadd(p0, p1))
                            )
                            inv = tla.simd.vdiv(one2, total)
                            p0 = tla.simd.vmul(p0, inv)
                            p1 = tla.simd.vmul(p1, inv)
                            pk01, _u0 = tla.simd.vdintlv(
                                tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.A),
                            )
                            tla.simd.vsstb(pk01, prob2b[0, row * 16], PSTRIDE)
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
                            for col in tl.static_range(DD // 128):
                                bf_lo = tla.simd.vcvt(
                                    tla.simd.vlds(pvub2b[row, col * 128]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                bf_hi = tla.simd.vcvt(
                                    tla.simd.vlds(pvub2b[row, col * 128 + 64]),
                                    DT,
                                    round=tla.simd.ROUND.A,
                                )
                                pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                tla.simd.vsts(
                                    outb2b[row, col * 128], pk, dist="NORM_B16"
                                )
                    o_off2 = (bi2 * SQ + 64 + sub_o2.to(tl.int32) * VM_) * QB + (
                        h02 + sg2
                    ) * DD
                    tla.store_ub_to_gm(
                        outb2b, tla.view(OUT + o_off2, (VM_, DD), strides=(QB, 1))
                    )


# --------------------------------------------------------------------------- #
# dispatch guard
# --------------------------------------------------------------------------- #
_ENABLE = _os.environ.get("GQA_TLA_C6_PIPE_OFF") != "1"
_AVAILABLE = _TLA_OK and hasattr(tla, "pipeline") if _TLA_OK else False


def try_forward(query, key, value, scale, is_causal):
    """Run the pipelined TLA c6 kernel, or return None so the caller keeps the al path."""
    if not _ENABLE or not _AVAILABLE:
        return None
    try:
        if not is_causal:
            return None  # this kernel is the causal form only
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
        if S != 256 or SKV != 256 or D not in (128, 256) or NQ % NKV != 0:
            return None
        if (
            query.dtype not in (torch.bfloat16, torch.float16)
            or key.dtype != query.dtype
            or value.dtype != query.dtype
        ):
            return None
        if not (
            query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
        ):
            return None
        dt_tl = tl.bfloat16 if query.dtype == torch.bfloat16 else tl.float16
        half_p = B * NKV
        cores = cube_cores()
        rem_c = cores - half_p
        rem_g = half_p - rem_c
        out = torch.empty_like(query)
        mode = _os.environ.get("GQA_C6_MODE") or (
            "balanced" if (D >= 256 and query.dtype == torch.bfloat16) else "q4"
        )
        if _os.environ.get("GQA_C6_OLD_GRID") == "1":
            mode = "old"
        if (
            mode == "q4"
            and S == 256
            and SKV == 256
            and BM == 64
            and rem_c > 0
            and rem_g > 0
            and half_p % rem_g == 0
            and rem_c % rem_g == 0
            and (NQ // NKV) % (half_p // rem_g) == 0
        ):
            split_a = half_p // rem_g
            split_b = rem_c // rem_g
            g_cnt = NQ // NKV
            base_b = g_cnt // split_b
            extra_b = g_cnt % split_b
            if base_b >= 1:
                max_b = base_b + (1 if extra_b > 0 else 0)
                gqa_c6_pipe_q4[(cores,)](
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
        if query.dtype != torch.bfloat16:
            return None
        if mode != "old" and SB == 2 and rem_c > 0 and rem_g > 0 and rem_c % rem_g == 0:
            split2 = rem_c // rem_g
            nt = (NQ // NKV) * ((S // SB) // BM)
            base_t2 = nt // split2
            extra_t2 = nt % split2
            if base_t2 >= 1:
                max_t2 = base_t2 + (1 if extra_t2 > 0 else 0)
                gqa_c6_pipe_balanced[(cores,)](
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
                    BM_=BM,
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
        if (B, S, NQ, NKV, D, SKV) not in C6_SHAPES:
            return None
        grid, jobs = split_programs(B * NKV * SB)
        if grid is None:
            return None
        gqa_c6_pipe[(grid,)](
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
            BM_=BM,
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
                "[gqa_tla_c6_pipe] TLA path failed, falling back to al:",
                type(_exc).__name__,
                _exc,
            )
            traceback.print_exc()
        return None
