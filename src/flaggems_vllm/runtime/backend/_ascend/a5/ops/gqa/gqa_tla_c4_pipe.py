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

"""c4 GQA on ``tla.pipeline`` -- the compiler-scheduled rewrite of ``gqa_tla_c4``.

    c4: B=4 S=S_kv=256 Nq=64 Nkv=8 D=128  bf16  non-causal  scale=1/sqrt(128)
    G = Nq/Nkv = 8

Why this file exists
--------------------
The handwritten version expressed its software pipeline with explicit flags:
``for t in tl.static_range(NT_+1)`` plus ``if t < NT_`` / ``if t >= 2`` guards, manual
even/odd buffer selection, and ``tla.sync.set_flag`` / ``wait_flag`` / ``block_*_flag``
chains.  That worked while the compiler still injected intra-core synchronization on top
of the handwritten flags.  Since ``531e954c8`` ("Infer sync options", 2026-11-19) any
handwritten intra-core flag sets ``--disable-hivm-auto-inject-sync=true``, so the kernel
must then carry *every* intra-core dependency itself; the partial handwritten set
deadlocks (``aicore timeout``).  ``infer_sync_options`` also rejects mixing the two.

``tla.pipeline`` is the sanctioned replacement: it owns synchronization and buffer
rotation.  The mapping from the handwritten phases is one-to-one:

    phase1(t): QK(t)          -> stage 0 (cube)    Q load + QK mmad + fixpipe to UB
    phase2(t): softmax(t)     -> stage 1 (vector)  softmax + P pack + UB->L1
    phase2(t): PV(t-1)        -> stage 2 (cube)    PV mmad + fixpipe to UB
    phase1(t): out(t-2)       -> stage 3 (vector)  bf16 pack + UB->GM

``Stage s executes logical iteration n-s at tick n``, which is exactly the skew the
handwritten guards encoded, and the compiler generates the prologue and the drain, so all
``NT_`` logical iterations complete without the manual epilogue.

What the pipeline now owns (and this file therefore must not do):
  * no ``tla.sync.*`` of any kind -- ``infer_sync_options`` raises on it under a pipeline;
  * no manual double buffering -- scratch allocated *inside* the loop is versioned by the
    compiler, so ``qa``/``qb``, ``p0_l1``/``p1_l1``, ``qk0``/``qk1``, ``pv0``/``pv1``,
    ``score0``/``score1`` and ``pvub0``/``pvub1`` each collapse to a single ``tla.alloc``;
  * no ``versions=`` hints (the argument is gone) and no auto-sync disable flags.

K and V stay resident: they are allocated and loaded *outside* the loop, so they keep one
version for the whole program, which is what made c6/c4 fast in the first place.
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

# --------------------------------------------------------------------------- #
# shape this kernel claims
# --------------------------------------------------------------------------- #
C4_SHAPES = (
    (4, 256, 64, 8, 128, 256),  # c4
    (2, 256, 64, 8, 128, 256),  # c9
)

GROUPM = 1  # heads per m-tile
MT = 64  # positions per m-tile
# tla.pipeline owns synchronization and buffer rotation, so the only launch options left
# are the ones unrelated to sync. enable_preload stays off: the pipeline's own
# cv-pipelining is controlled by --enable-tla-cv-pipelining, not by this flag.
_OPTIONS = dict(
    sanitize_overflow=False, enable_auto_bind_sub_block=False, enable_preload=False
)
_WARNED = False


if _TLA_OK:

    @tla.jit
    def gqa_c4_pipe(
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
        GROUPM_: tl.constexpr,
        MT_: tl.constexpr,
        GRID_: tl.constexpr,
        JOBS_: tl.constexpr,
    ):
        """Q/K/V/OUT are flat bf16 GM buffers (BSND, contiguous); OUT is written in place.

        Q,OUT : [B, S, Nq,  D]  -> offset ((b*S+s)*Nq + h)*D + d
        K,V   : [B, S, Nkv, D]  -> offset ((b*S+s)*Nkv + kh)*D + d

        Row order is head-major (``m = g*MT_ + s_local``) with ``GROUPM_`` heads per
        m-tile: one 16-row fractal block is one head's 16 consecutive positions, i.e. a
        strided ``(16, D)`` read of pitch ``Nq*D``.

        Softmax is the no-max form and c4 is non-causal, so there is no mask code at all.
        """
        G_: tl.constexpr = NQ_ // NKV_  # 8 q heads per kv head
        SGM: tl.constexpr = G_ // GROUPM_  # head slices per program (8)
        BM_: tl.constexpr = GROUPM_ * MT_  # 64 rows per m-tile
        VM_: tl.constexpr = BM_ // 2  # 32 rows per vector sub-block
        NTP: tl.constexpr = SQ // MT_  # position tiles (4)
        NT_: tl.constexpr = SGM * NTP  # m-tiles per program (32)
        GL_: tl.constexpr = VM_ // 16  # 16-position groups per sub-block
        MKB: tl.constexpr = BM_ // 16
        NKB: tl.constexpr = SKV_ // 16
        DKB: tl.constexpr = DD // 16
        QB: tl.constexpr = NQ_ * DD
        KB: tl.constexpr = NKV_ * DD
        PSTRIDE: tl.constexpr = VM_ * 16 + 16
        PSUB: tl.constexpr = VM_ * 16

        tl.static_assert(BM_ == GROUPM_ * MT_)
        tl.static_assert(NT_ * MT_ == SGM * SQ)
        tl.static_assert(GRID_ * JOBS_ == BND * NKV_)  # every (b, kh) is covered once
        tl.static_assert(DD % 16 == 0 and SKV_ % 64 == 0 and VM_ % 16 == 0)
        # L0C holds one QK and one PV accumulator per live version; the pipeline decides
        # the version count, so budget for the two deepest stages (2 versions each).
        tl.static_assert(2 * (NKB + DKB) * MKB * 256 * 4 <= 256 * 1024)

        # K/V live in L1 for a whole job and outlive every pipeline stage, so they are
        # allocated outside the pipeline loop and keep a single version.
        kg = tla.alloc(
            (DKB, NKB, 16, 16), tl.bfloat16, space="l1"
        )  # B of QK: [N=kv, K=d]
        vg = tla.alloc(
            (DKB, NKB, 16, 16), tl.bfloat16, space="l1"
        )  # B of PV: [K=kv, N=d]

        # Persistent programs: a @tla.jit mix kernel is launched with block_dim clamped
        # to cube_core_num and the AutoBlockify block loop is not generated for it, so a
        # grid above the core count silently drops the tail blocks. The kernel therefore
        # walks its own logical jobs; the host picks GRID_ * JOBS_ == B * NKV with
        # GRID_ <= cube_core_num.
        pid = tl.program_id(0)
        for job in tl.static_range(JOBS_):
            prog = job * GRID_ + pid
            bi = prog // NKV_
            kh = prog % NKV_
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
                sg = t // NTP
                pt = t % NTP
                q_off = (bi * SQ + pt * MT_) * QB + (h0 + sg * GROUPM_) * DD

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

                # ---- stage 1 (vector): softmax(t) -> P pack -> L1 --------------
                with tla.scope.vector().task("softmax", stage=1):
                    sub = tla.sub_block_id()
                    with tla.scope.simd():
                        scale = tla.simd.vdup(SCALE_, tl.float32)
                        one = tla.simd.vdup(1.0, tl.float32)
                        for row in tl.range(VM_):
                            # non-causal: every column is valid, no mask at all
                            x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale)
                            x1 = tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale)
                            x2 = tla.simd.vmul(tla.simd.vlds(sc[row, 128]), scale)
                            x3 = tla.simd.vmul(tla.simd.vlds(sc[row, 192]), scale)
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
                    # this stage's own version of p_l1 rather than at loop level where
                    # the pipeline has not yet bound a version.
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
                            # c4 has D=128, so exactly ONE 128-column pack per row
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
                    if GROUPM_ == 1:
                        o_off = (bi * SQ + pt * MT_ + sub_o.to(tl.int32) * VM_) * QB + (
                            h0 + sg
                        ) * DD
                        tla.store_ub_to_gm(
                            outb, tla.view(OUT + o_off, (VM_, DD), strides=(QB, 1))
                        )
                    else:
                        for gl in tl.static_range(GL_):
                            grp = sub_o.to(tl.int32) * GL_ + gl
                            blk = grp % (MT_ // 16)
                            hh = h0 + sg * GROUPM_ + grp // (MT_ // 16)
                            o_off = (bi * SQ + pt * MT_ + blk * 16) * QB + hh * DD
                            tla.store_ub_to_gm(
                                tla.subview(outb, (gl * 16, 0), (16, DD)),
                                tla.view(OUT + o_off, (16, DD), strides=(QB, 1)),
                            )

    @tla.jit
    def gqa_c4_pipe_balanced(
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
        SPLIT_: tl.constexpr,
        BASE_T_: tl.constexpr,
        EXTRA_T_: tl.constexpr,
        MAX_T2_: tl.constexpr,
    ):
        """2-round full-core schedule for B*NKV*SB_ > GRID_ (e.g. 32 programs on 28 cores).

        Round 1: all GRID_ cores each process 1 full (b, kh, sb) program (NT_ m-tiles).
        Round 2: the remaining (B*NKV*SB_ - GRID_) programs are split SPLIT_-way across
                 all GRID_ cores, so each core processes at most MAX_T2_ m-tiles.
        """
        G_: tl.constexpr = NQ_ // NKV_
        SGM: tl.constexpr = G_ // GROUPM_
        BM_: tl.constexpr = GROUPM_ * MT_
        VM_: tl.constexpr = BM_ // 2
        ST_: tl.constexpr = SQ // SB_
        NTP: tl.constexpr = ST_ // MT_
        NT_: tl.constexpr = SGM * NTP
        GRP: tl.constexpr = NKV_ * SB_
        MKB: tl.constexpr = BM_ // 16
        NKB: tl.constexpr = SKV_ // 16
        DKB: tl.constexpr = DD // 16
        QB: tl.constexpr = NQ_ * DD
        KB: tl.constexpr = NKV_ * DD
        PSTRIDE: tl.constexpr = VM_ * 16 + 16
        PSUB: tl.constexpr = VM_ * 16

        tl.static_assert(GROUPM_ == 1 and BM_ == MT_)
        tl.static_assert(NT_ * MT_ == SGM * ST_)
        tl.static_assert(GRID_ + (GRID_ // SPLIT_) == BND * GRP)
        tl.static_assert(GRID_ % SPLIT_ == 0)
        tl.static_assert(DD % 16 == 0 and SKV_ % 64 == 0 and VM_ % 16 == 0)
        tl.static_assert(2 * (NKB + DKB) * MKB * 256 * 4 <= 256 * 1024)

        kg = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")
        vg = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")

        pid = tl.program_id(0)

        # ---- Round 1: full (b, kh, sb) = pid, all NT_ m-tiles -----------------
        bi = pid // GRP
        rr = pid % GRP
        kh = rr // SB_
        sb = rr % SB_
        s0 = sb * ST_
        kv_base = bi * SQ * KB + kh * DD
        h0 = kh * G_

        with tla.scope.cube():
            tla.load_gm_to_l1(tla.view(K + kv_base, (SKV_, DD), strides=(KB, 1)), kg)
            tla.load_gm_to_l1(tla.view(V + kv_base, (SKV_, DD), strides=(KB, 1)), vg)

        for t in tla.pipeline(NT_):
            sg = t // NTP
            pt = t % NTP
            s_tile = s0 + pt * MT_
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
                    for r2 in tl.range(VM_ // 2):
                        r0 = r2 * 2
                        r1 = r0 + 1
                        a0 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc[r0, 0]), scale)
                        )
                        a1 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc[r0, 64]), scale)
                        )
                        a2 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc[r0, 128]), scale)
                        )
                        a3 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc[r0, 192]), scale)
                        )
                        b0 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc[r1, 0]), scale)
                        )
                        b1 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc[r1, 64]), scale)
                        )
                        b2 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc[r1, 128]), scale)
                        )
                        b3 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc[r1, 192]), scale)
                        )
                        ta = tla.simd.vdupv(
                            tla.simd.vcadd(
                                tla.simd.vadd(
                                    tla.simd.vadd(a0, a1), tla.simd.vadd(a2, a3)
                                )
                            )
                        )
                        tb = tla.simd.vdupv(
                            tla.simd.vcadd(
                                tla.simd.vadd(
                                    tla.simd.vadd(b0, b1), tla.simd.vadd(b2, b3)
                                )
                            )
                        )
                        inva = tla.simd.vdiv(one, ta)
                        invb = tla.simd.vdiv(one, tb)
                        pka01, _ua0 = tla.simd.vdintlv(
                            tla.simd.vcvt(
                                tla.simd.vmul(a0, inva), DT, round=tla.simd.ROUND.A
                            ),
                            tla.simd.vcvt(
                                tla.simd.vmul(a1, inva), DT, round=tla.simd.ROUND.A
                            ),
                        )
                        pka23, _ua1 = tla.simd.vdintlv(
                            tla.simd.vcvt(
                                tla.simd.vmul(a2, inva), DT, round=tla.simd.ROUND.A
                            ),
                            tla.simd.vcvt(
                                tla.simd.vmul(a3, inva), DT, round=tla.simd.ROUND.A
                            ),
                        )
                        pkb01, _ub0 = tla.simd.vdintlv(
                            tla.simd.vcvt(
                                tla.simd.vmul(b0, invb), DT, round=tla.simd.ROUND.A
                            ),
                            tla.simd.vcvt(
                                tla.simd.vmul(b1, invb), DT, round=tla.simd.ROUND.A
                            ),
                        )
                        pkb23, _ub1 = tla.simd.vdintlv(
                            tla.simd.vcvt(
                                tla.simd.vmul(b2, invb), DT, round=tla.simd.ROUND.A
                            ),
                            tla.simd.vcvt(
                                tla.simd.vmul(b3, invb), DT, round=tla.simd.ROUND.A
                            ),
                        )
                        tla.simd.vsstb(pka01, prob[0, r0 * 16], PSTRIDE)
                        tla.simd.vsstb(pka23, prob[8, r0 * 16], PSTRIDE)
                        tla.simd.vsstb(pkb01, prob[0, r1 * 16], PSTRIDE)
                        tla.simd.vsstb(pkb23, prob[8, r1 * 16], PSTRIDE)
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
                    for r2 in tl.range(VM_ // 2):
                        r0 = r2 * 2
                        r1 = r0 + 1
                        for col in tl.static_range(DD // 128):
                            a_lo = tla.simd.vcvt(
                                tla.simd.vlds(pvub[r0, col * 128]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            a_hi = tla.simd.vcvt(
                                tla.simd.vlds(pvub[r0, col * 128 + 64]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            b_lo = tla.simd.vcvt(
                                tla.simd.vlds(pvub[r1, col * 128]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            b_hi = tla.simd.vcvt(
                                tla.simd.vlds(pvub[r1, col * 128 + 64]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            pka, _ua = tla.simd.vdintlv(a_lo, a_hi)
                            pkb, _ub = tla.simd.vdintlv(b_lo, b_hi)
                            tla.simd.vsts(outb[r0, col * 128], pka, dist="NORM_B16")
                            tla.simd.vsts(outb[r1, col * 128], pkb, dist="NORM_B16")
                o_off = (bi * SQ + s_tile + sub_o.to(tl.int32) * VM_) * QB + (
                    h0 + sg
                ) * DD
                tla.store_ub_to_gm(
                    outb, tla.view(OUT + o_off, (VM_, DD), strides=(QB, 1))
                )

        # ---- Round 2: remaining (B*NKV*SB_ - GRID_) programs split SPLIT_-way -
        prog2 = GRID_ + (pid // SPLIT_)
        lane = pid % SPLIT_
        bi2 = prog2 // GRP
        rr2 = prog2 % GRP
        kh2 = rr2 // SB_
        sb2 = rr2 % SB_
        s02 = sb2 * ST_
        kv_base2 = bi2 * SQ * KB + kh2 * DD
        h02 = kh2 * G_
        t_start = tl.where(
            lane < EXTRA_T_,
            lane * (BASE_T_ + 1),
            EXTRA_T_ * (BASE_T_ + 1) + (lane - EXTRA_T_) * BASE_T_,
        )
        my_nt = tl.where(lane < EXTRA_T_, BASE_T_ + 1, BASE_T_)

        with tla.scope.cube():
            tla.load_gm_to_l1(tla.view(K + kv_base2, (SKV_, DD), strides=(KB, 1)), kg)
            tla.load_gm_to_l1(tla.view(V + kv_base2, (SKV_, DD), strides=(KB, 1)), vg)

        for t_rel in tla.pipeline(MAX_T2_):
            # Clamp to my_nt - 1: cores with BASE_T_ tiles harmlessly redo their last
            # tile (owned exclusively by this core, so the second store is idempotent).
            t2 = t_start + tl.minimum(t_rel, my_nt - 1)
            sg2 = t2 // NTP
            pt2 = t2 % NTP
            s_tile2 = s02 + pt2 * MT_
            q_off2 = (bi2 * SQ + s_tile2) * QB + (h02 + sg2) * DD

            qt2 = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
            p_l12 = tla.alloc((NKB, MKB, 16, 16), DT, space="l1")
            qk_a2 = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
            pv_a2 = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
            sc2 = tla.alloc((VM_, SKV_), tl.float32, space="ub")
            prob2 = tla.alloc((NKB, PSTRIDE), DT, space="ub")
            pvub2 = tla.alloc((VM_, DD), tl.float32, space="ub")
            outb2 = tla.alloc((VM_, DD), DT, space="ub")

            with tla.scope.cube().task("qk2", stage=0):
                tla.load_gm_to_l1(
                    tla.view(Q + q_off2, (MT_, DD), strides=(QB, 1)),
                    tla.subview(qt2, (0, 0, 0, 0), (DKB, MKB, 16, 16)),
                )
                tla.cube.mmad(qt2, kg, qk_a2, transpose_b=True, clear_accum=True)
                tla.copy_l0c_to_ub(
                    qk_a2,
                    sc2,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                        sub_block_idx=None,
                    ),
                )

            with tla.scope.vector().task("softmax2", stage=1):
                sub2 = tla.sub_block_id()
                with tla.scope.simd():
                    scale2 = tla.simd.vdup(SCALE_, tl.float32)
                    one2 = tla.simd.vdup(1.0, tl.float32)
                    for r2 in tl.range(VM_ // 2):
                        r0 = r2 * 2
                        r1 = r0 + 1
                        a0 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc2[r0, 0]), scale2)
                        )
                        a1 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc2[r0, 64]), scale2)
                        )
                        a2 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc2[r0, 128]), scale2)
                        )
                        a3 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc2[r0, 192]), scale2)
                        )
                        b0 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc2[r1, 0]), scale2)
                        )
                        b1 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc2[r1, 64]), scale2)
                        )
                        b2 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc2[r1, 128]), scale2)
                        )
                        b3 = tla.simd.vexp(
                            tla.simd.vmul(tla.simd.vlds(sc2[r1, 192]), scale2)
                        )
                        ta = tla.simd.vdupv(
                            tla.simd.vcadd(
                                tla.simd.vadd(
                                    tla.simd.vadd(a0, a1), tla.simd.vadd(a2, a3)
                                )
                            )
                        )
                        tb = tla.simd.vdupv(
                            tla.simd.vcadd(
                                tla.simd.vadd(
                                    tla.simd.vadd(b0, b1), tla.simd.vadd(b2, b3)
                                )
                            )
                        )
                        inva = tla.simd.vdiv(one2, ta)
                        invb = tla.simd.vdiv(one2, tb)
                        pka01, _ua0 = tla.simd.vdintlv(
                            tla.simd.vcvt(
                                tla.simd.vmul(a0, inva), DT, round=tla.simd.ROUND.A
                            ),
                            tla.simd.vcvt(
                                tla.simd.vmul(a1, inva), DT, round=tla.simd.ROUND.A
                            ),
                        )
                        pka23, _ua1 = tla.simd.vdintlv(
                            tla.simd.vcvt(
                                tla.simd.vmul(a2, inva), DT, round=tla.simd.ROUND.A
                            ),
                            tla.simd.vcvt(
                                tla.simd.vmul(a3, inva), DT, round=tla.simd.ROUND.A
                            ),
                        )
                        pkb01, _ub0 = tla.simd.vdintlv(
                            tla.simd.vcvt(
                                tla.simd.vmul(b0, invb), DT, round=tla.simd.ROUND.A
                            ),
                            tla.simd.vcvt(
                                tla.simd.vmul(b1, invb), DT, round=tla.simd.ROUND.A
                            ),
                        )
                        pkb23, _ub1 = tla.simd.vdintlv(
                            tla.simd.vcvt(
                                tla.simd.vmul(b2, invb), DT, round=tla.simd.ROUND.A
                            ),
                            tla.simd.vcvt(
                                tla.simd.vmul(b3, invb), DT, round=tla.simd.ROUND.A
                            ),
                        )
                        tla.simd.vsstb(pka01, prob2[0, r0 * 16], PSTRIDE)
                        tla.simd.vsstb(pka23, prob2[8, r0 * 16], PSTRIDE)
                        tla.simd.vsstb(pkb01, prob2[0, r1 * 16], PSTRIDE)
                        tla.simd.vsstb(pkb23, prob2[8, r1 * 16], PSTRIDE)
                p_flat2 = tla.reshape(p_l12, (NKB, BM_ * 16))
                tla.copy_ub_to_l1(
                    tla.subview(prob2, (0, 0), (NKB, PSUB)),
                    tla.subview(p_flat2, (0, sub2 * PSUB), (NKB, PSUB)),
                )

            with tla.scope.cube().task("pv2", stage=2):
                tla.cube.mmad(p_l12, vg, pv_a2, transpose_b=False, clear_accum=True)
                tla.copy_l0c_to_ub(
                    pv_a2,
                    pvub2,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                        sub_block_idx=None,
                    ),
                )

            with tla.scope.vector().task("out2", stage=3):
                sub_o2 = tla.sub_block_id()
                with tla.scope.simd():
                    for r2 in tl.range(VM_ // 2):
                        r0 = r2 * 2
                        r1 = r0 + 1
                        for col in tl.static_range(DD // 128):
                            a_lo = tla.simd.vcvt(
                                tla.simd.vlds(pvub2[r0, col * 128]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            a_hi = tla.simd.vcvt(
                                tla.simd.vlds(pvub2[r0, col * 128 + 64]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            b_lo = tla.simd.vcvt(
                                tla.simd.vlds(pvub2[r1, col * 128]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            b_hi = tla.simd.vcvt(
                                tla.simd.vlds(pvub2[r1, col * 128 + 64]),
                                DT,
                                round=tla.simd.ROUND.A,
                            )
                            pka, _ua = tla.simd.vdintlv(a_lo, a_hi)
                            pkb, _ub = tla.simd.vdintlv(b_lo, b_hi)
                            tla.simd.vsts(outb2[r0, col * 128], pka, dist="NORM_B16")
                            tla.simd.vsts(outb2[r1, col * 128], pkb, dist="NORM_B16")
                o_off2 = (bi2 * SQ + s_tile2 + sub_o2.to(tl.int32) * VM_) * QB + (
                    h02 + sg2
                ) * DD
                tla.store_ub_to_gm(
                    outb2, tla.view(OUT + o_off2, (VM_, DD), strides=(QB, 1))
                )


# --------------------------------------------------------------------------- #
# dispatch guard
# --------------------------------------------------------------------------- #
_ENABLE = _os.environ.get("GQA_TLA_C4_PIPE_OFF") != "1"
_AVAILABLE = _TLA_OK and hasattr(tla, "pipeline") if _TLA_OK else False


def try_forward(query, key, value, scale, is_causal):
    """Run the pipelined TLA c4 kernel, or return None so the caller keeps the al path."""
    if not _ENABLE or not _AVAILABLE:
        return None
    try:
        if is_causal:
            return None  # this kernel is the non-causal form only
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
        if SKV != 256 or D not in (128, 256) or S < MT or S % MT != 0 or NQ % NKV != 0:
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
        total_kv = B * NKV
        cores = cube_cores()
        sb = None
        for cand_sb in (1, 2, 4):
            if S % (cand_sb * MT) != 0:
                continue
            rem_prog = total_kv * cand_sb - cores
            if 0 < rem_prog < cores and cores % rem_prog == 0:
                sb = cand_sb
                break
        out = torch.empty_like(query)
        if _os.environ.get("GQA_C4_OLD_GRID") != "1" and GROUPM == 1 and sb is not None:
            rem_prog = total_kv * sb - cores
            split = cores // rem_prog
            nt = (NQ // NKV) * ((S // sb) // MT)
            base_t = nt // split
            extra_t = nt % split
            if base_t >= 1:
                max_t2 = base_t + (1 if extra_t > 0 else 0)
                gqa_c4_pipe_balanced[(cores,)](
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
                    GROUPM_=GROUPM,
                    MT_=MT,
                    SB_=sb,
                    GRID_=cores,
                    SPLIT_=split,
                    BASE_T_=base_t,
                    EXTRA_T_=extra_t,
                    MAX_T2_=max_t2,
                    **_OPTIONS,
                )
                return out
        if (B, S, NQ, NKV, D, SKV) not in C4_SHAPES or query.dtype != torch.bfloat16:
            return None
        grid, jobs = split_programs(total_kv)
        if grid is None:
            return None
        gqa_c4_pipe[(grid,)](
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
            GROUPM_=GROUPM,
            MT_=MT,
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
                "[gqa_tla_c4_pipe] TLA path failed, falling back to al:",
                type(_exc).__name__,
                _exc,
            )
            traceback.print_exc()
        return None
