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

"""TLA K-resident pipeline kernels for MLA (SKV in {128, 256}).

When SKV <= 256, K_nope [SKV, D_NOPE] and K_rope [SKV, D_ROPE] stay resident in L1
for the entire batch (<= 288 KB for SKV=256, D_NOPE=512, D_ROPE=64), eliminating
repeated GM loads and reusing the exact same L1 buffer K_nope for both QK and PV.

Two variants:
1. `_mla_tla_kres_pruned`: 2-half causal upper-triangle pruning for BSND causal
   shapes with S == SKV in {128, 256} and D_NOPE >= 256. Splits 28 cores into
   FULL_CORES (second half, full SKV, zero mask on first half of KV) and
   HALF_CORES (first half, SKV/2 only -> half K, half MAC, half softmax).
2. `_mla_tla_kres`: general K-resident single-pass pipeline for BSND/BNSD,
   causal/non-causal, and D_NOPE % 128 == 0.
"""
import os as _os

import torch
import triton.language as tl

try:
    import triton.language.extra.tla as tla

    _TLA_OK = True
except Exception:
    _TLA_OK = False

_OPTS = dict(
    sanitize_overflow=False,
    enable_auto_bind_sub_block=False,
    enable_preload=False,
)

_CUBE_CORES = None


def _cube_cores():
    global _CUBE_CORES
    if _CUBE_CORES is None:
        try:
            import triton.runtime.driver as driver

            dev = driver.active.get_current_device()
            props = driver.active.utils.get_device_properties(dev)
            val = props.get("num_aicore") or props.get("cube_core_num")
            _CUBE_CORES = int(val) if val else 28
        except Exception:
            _CUBE_CORES = 28
        if _CUBE_CORES <= 0:
            _CUBE_CORES = 28
    return _CUBE_CORES


if _TLA_OK:

    @tla.jit
    def _mla_tla_kres(
        QN,
        QR,
        KN,
        KR,
        OUT,
        B_: tl.constexpr,
        S_: tl.constexpr,
        NQ_: tl.constexpr,
        SKV_: tl.constexpr,
        DN_: tl.constexpr,
        DR_: tl.constexpr,
        SCALE_: tl.constexpr,
        DT: tl.constexpr,
        BM_: tl.constexpr,
        GRID_: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        BNSD: tl.constexpr,
    ):
        M_: tl.constexpr = NQ_ * S_
        VM_: tl.constexpr = BM_ // 2
        MKB: tl.constexpr = BM_ // 16
        NKB: tl.constexpr = SKV_ // 16
        DKB: tl.constexpr = DN_ // 16
        RKB: tl.constexpr = DR_ // 16
        PSTRIDE: tl.constexpr = VM_ * 16 + 16
        PSUB: tl.constexpr = VM_ * 16
        MBLKS: tl.constexpr = M_ // BM_
        TOTAL_M: tl.constexpr = B_ * MBLKS

        tl.static_assert(SKV_ == 128 or SKV_ == 256)
        tl.static_assert(
            M_ % BM_ == 0 and BM_ % 32 == 0 and DN_ % 128 == 0 and DR_ % 16 == 0
        )

        pid = tl.program_id(0)
        base_t: tl.constexpr = TOTAL_M // GRID_
        extra_t: tl.constexpr = TOTAL_M % GRID_
        t_start = pid * base_t + tl.minimum(pid, extra_t)
        t_count = base_t + tl.where(pid < extra_t, 1, 0)
        t_end = t_start + t_count

        kn_l1 = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")
        kr_l1 = tla.alloc((RKB, NKB, 16, 16), DT, space="l1")

        for bi in tl.static_range(B_):
            b_lo = bi * MBLKS
            b_hi = b_lo + MBLKS
            lo = tl.maximum(t_start, b_lo)
            hi = tl.minimum(t_end, b_hi)
            cnt = hi - lo
            if cnt > 0:
                kv_row = bi * SKV_
                with tla.scope.cube():
                    tla.load_gm_to_l1(
                        tla.view(KN + kv_row * DN_, (SKV_, DN_), strides=(DN_, 1)),
                        kn_l1,
                    )
                    tla.load_gm_to_l1(
                        tla.view(KR + kv_row * DR_, (SKV_, DR_), strides=(DR_, 1)),
                        kr_l1,
                    )

                for it in tla.pipeline(cnt):
                    m_blk = (lo - b_lo) + it
                    m0 = m_blk * BM_
                    q_row = bi * M_ + m0

                    qn_l1 = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                    qr_l1 = tla.alloc((RKB, MKB, 16, 16), DT, space="l1")
                    p_l1 = tla.alloc((NKB, MKB, 16, 16), DT, space="l1")
                    qk_a = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
                    pv_a = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                    sc = tla.alloc((VM_, SKV_), tl.float32, space="ub")
                    prob = tla.alloc((NKB, PSTRIDE), DT, space="ub")
                    pvub = tla.alloc((VM_, DN_), tl.float32, space="ub")
                    outb = tla.alloc((VM_, DN_), DT, space="ub")

                    with tla.scope.cube().task("qk", stage=0):
                        tla.load_gm_to_l1(
                            tla.view(QN + q_row * DN_, (BM_, DN_), strides=(DN_, 1)),
                            qn_l1,
                        )
                        tla.load_gm_to_l1(
                            tla.view(QR + q_row * DR_, (BM_, DR_), strides=(DR_, 1)),
                            qr_l1,
                        )
                        tla.cube.mmad(
                            qn_l1, kn_l1, qk_a, transpose_b=True, clear_accum=True
                        )
                        tla.cube.mmad(
                            qr_l1, kr_l1, qk_a, transpose_b=True, clear_accum=False
                        )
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
                            scale_v = tla.simd.vdup(SCALE_, tl.float32)
                            one = tla.simd.vdup(1.0, tl.float32)
                            neg = tla.simd.vdup(-3.0e38, tl.float32)
                            lane = tla.simd.vci(0)
                            for row in tl.range(VM_):
                                r_idx = m0 + sub.to(tl.int32) * VM_ + row
                                if IS_CAUSAL:
                                    s_pos = (r_idx % S_) if BNSD else (r_idx // NQ_)
                                    limit = s_pos + (SKV_ - S_) + 1
                                if SKV_ == 128:
                                    x0 = tla.simd.vmul(
                                        tla.simd.vlds(sc[row, 0]), scale_v
                                    )
                                    x1 = tla.simd.vmul(
                                        tla.simd.vlds(sc[row, 64]), scale_v
                                    )
                                    if IS_CAUSAL:
                                        m0p = tla.simd.vcmp(
                                            lane,
                                            tla.simd.vdup(limit, tl.int32),
                                            op=tla.simd.CMP.LT,
                                        )
                                        m1p = tla.simd.vcmp(
                                            lane,
                                            tla.simd.vdup(limit - 64, tl.int32),
                                            op=tla.simd.CMP.LT,
                                        )
                                        x0 = tla.simd.vsel(m0p, x0, neg)
                                        x1 = tla.simd.vsel(m1p, x1, neg)
                                    rmax = tla.simd.vdupv(
                                        tla.simd.vcmax(tla.simd.vmax(x0, x1))
                                    )
                                    p0 = tla.simd.vexp(tla.simd.vsub(x0, rmax))
                                    p1 = tla.simd.vexp(tla.simd.vsub(x1, rmax))
                                    total = tla.simd.vdupv(
                                        tla.simd.vcadd(tla.simd.vadd(p0, p1))
                                    )
                                    inv = tla.simd.vdiv(one, total)
                                    p0 = tla.simd.vmul(p0, inv)
                                    p1 = tla.simd.vmul(p1, inv)
                                    pk01, _u = tla.simd.vdintlv(
                                        tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.R),
                                        tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.R),
                                    )
                                    tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)
                                else:
                                    x0 = tla.simd.vmul(
                                        tla.simd.vlds(sc[row, 0]), scale_v
                                    )
                                    x1 = tla.simd.vmul(
                                        tla.simd.vlds(sc[row, 64]), scale_v
                                    )
                                    x2 = tla.simd.vmul(
                                        tla.simd.vlds(sc[row, 128]), scale_v
                                    )
                                    x3 = tla.simd.vmul(
                                        tla.simd.vlds(sc[row, 192]), scale_v
                                    )
                                    if IS_CAUSAL:
                                        m0p = tla.simd.vcmp(
                                            lane,
                                            tla.simd.vdup(limit, tl.int32),
                                            op=tla.simd.CMP.LT,
                                        )
                                        m1p = tla.simd.vcmp(
                                            lane,
                                            tla.simd.vdup(limit - 64, tl.int32),
                                            op=tla.simd.CMP.LT,
                                        )
                                        m2p = tla.simd.vcmp(
                                            lane,
                                            tla.simd.vdup(limit - 128, tl.int32),
                                            op=tla.simd.CMP.LT,
                                        )
                                        m3p = tla.simd.vcmp(
                                            lane,
                                            tla.simd.vdup(limit - 192, tl.int32),
                                            op=tla.simd.CMP.LT,
                                        )
                                        x0 = tla.simd.vsel(m0p, x0, neg)
                                        x1 = tla.simd.vsel(m1p, x1, neg)
                                        x2 = tla.simd.vsel(m2p, x2, neg)
                                        x3 = tla.simd.vsel(m3p, x3, neg)
                                    rmax = tla.simd.vdupv(
                                        tla.simd.vcmax(
                                            tla.simd.vmax(
                                                tla.simd.vmax(x0, x1),
                                                tla.simd.vmax(x2, x3),
                                            )
                                        )
                                    )
                                    p0 = tla.simd.vexp(tla.simd.vsub(x0, rmax))
                                    p1 = tla.simd.vexp(tla.simd.vsub(x1, rmax))
                                    p2 = tla.simd.vexp(tla.simd.vsub(x2, rmax))
                                    p3 = tla.simd.vexp(tla.simd.vsub(x3, rmax))
                                    total = tla.simd.vdupv(
                                        tla.simd.vcadd(
                                            tla.simd.vadd(
                                                tla.simd.vadd(p0, p1),
                                                tla.simd.vadd(p2, p3),
                                            )
                                        )
                                    )
                                    inv = tla.simd.vdiv(one, total)
                                    p0 = tla.simd.vmul(p0, inv)
                                    p1 = tla.simd.vmul(p1, inv)
                                    p2 = tla.simd.vmul(p2, inv)
                                    p3 = tla.simd.vmul(p3, inv)
                                    pk01, _u0 = tla.simd.vdintlv(
                                        tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.R),
                                        tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.R),
                                    )
                                    pk23, _u1 = tla.simd.vdintlv(
                                        tla.simd.vcvt(p2, DT, round=tla.simd.ROUND.R),
                                        tla.simd.vcvt(p3, DT, round=tla.simd.ROUND.R),
                                    )
                                    tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)
                                    tla.simd.vsstb(pk23, prob[8, row * 16], PSTRIDE)

                        p_flat = tla.reshape(p_l1, (NKB, BM_ * 16))
                        tla.copy_ub_to_l1(
                            tla.subview(prob, (0, 0), (NKB, PSUB)),
                            tla.subview(p_flat, (0, sub * PSUB), (NKB, PSUB)),
                        )

                    with tla.scope.cube().task("pv", stage=2):
                        tla.cube.mmad(
                            p_l1, kn_l1, pv_a, transpose_b=False, clear_accum=True
                        )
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
                                for col in tl.static_range(DN_ // 128):
                                    bf_lo = tla.simd.vcvt(
                                        tla.simd.vlds(pvub[row, col * 128]),
                                        DT,
                                        round=tla.simd.ROUND.R,
                                    )
                                    bf_hi = tla.simd.vcvt(
                                        tla.simd.vlds(pvub[row, col * 128 + 64]),
                                        DT,
                                        round=tla.simd.ROUND.R,
                                    )
                                    pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                    tla.simd.vsts(
                                        outb[row, col * 128], pk, dist="NORM_B16"
                                    )
                        o_off = (q_row + sub_o.to(tl.int32) * VM_) * DN_
                        tla.store_ub_to_gm(
                            outb, tla.view(OUT + o_off, (VM_, DN_), strides=(DN_, 1))
                        )

    @tla.jit
    def _mla_tla_kres_pruned(
        QN,
        QR,
        KN,
        KR,
        OUT,
        B_: tl.constexpr,
        S_: tl.constexpr,
        NQ_: tl.constexpr,
        SKV_: tl.constexpr,
        DN_: tl.constexpr,
        DR_: tl.constexpr,
        SCALE_: tl.constexpr,
        DT: tl.constexpr,
        BM_: tl.constexpr,
        GRID_: tl.constexpr,
        FULL_CORES_: tl.constexpr,
    ):
        """Causal 2-half pruned K-resident TLA pipeline (BSND, S == SKV in {128, 256})."""
        M_: tl.constexpr = NQ_ * S_
        VM_: tl.constexpr = BM_ // 2
        MKB: tl.constexpr = BM_ // 16
        NKB: tl.constexpr = SKV_ // 16
        SKV_H: tl.constexpr = SKV_ // 2
        NKB_H: tl.constexpr = SKV_H // 16
        DKB: tl.constexpr = DN_ // 16
        RKB: tl.constexpr = DR_ // 16
        PSTRIDE: tl.constexpr = VM_ * 16 + 16
        PSUB: tl.constexpr = VM_ * 16
        MBLKS: tl.constexpr = M_ // BM_
        HALF_MBLKS: tl.constexpr = MBLKS // 2
        HALF_CORES_: tl.constexpr = GRID_ - FULL_CORES_
        TOTAL_HALF: tl.constexpr = B_ * HALF_MBLKS

        pid = tl.program_id(0)

        if pid < FULL_CORES_:
            base_f: tl.constexpr = TOTAL_HALF // FULL_CORES_
            extra_f: tl.constexpr = TOTAL_HALF % FULL_CORES_
            ts_f = pid * base_f + tl.minimum(pid, extra_f)
            tc_f = base_f + tl.where(pid < extra_f, 1, 0)
            te_f = ts_f + tc_f

            kn_f = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")
            kr_f = tla.alloc((RKB, NKB, 16, 16), DT, space="l1")

            for bi in tl.static_range(B_):
                blo_f = bi * HALF_MBLKS
                bhi_f = blo_f + HALF_MBLKS
                lo_f = tl.maximum(ts_f, blo_f)
                hi_f = tl.minimum(te_f, bhi_f)
                cnt_f = hi_f - lo_f
                if cnt_f > 0:
                    kv_f = bi * SKV_
                    with tla.scope.cube():
                        tla.load_gm_to_l1(
                            tla.view(KN + kv_f * DN_, (SKV_, DN_), strides=(DN_, 1)),
                            kn_f,
                        )
                        tla.load_gm_to_l1(
                            tla.view(KR + kv_f * DR_, (SKV_, DR_), strides=(DR_, 1)),
                            kr_f,
                        )

                    for it in tla.pipeline(cnt_f):
                        mb_f = HALF_MBLKS + (lo_f - blo_f) + it
                        m0_f = mb_f * BM_
                        qr_off_f = bi * M_ + m0_f

                        qn_f = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                        qro_f = tla.alloc((RKB, MKB, 16, 16), DT, space="l1")
                        pl_f = tla.alloc((NKB, MKB, 16, 16), DT, space="l1")
                        qka_f = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
                        pva_f = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                        sc_f = tla.alloc((VM_, SKV_), tl.float32, space="ub")
                        pr_f = tla.alloc((NKB, PSTRIDE), DT, space="ub")
                        pvu_f = tla.alloc((VM_, DN_), tl.float32, space="ub")
                        out_f = tla.alloc((VM_, DN_), DT, space="ub")

                        with tla.scope.cube().task("qk_f", stage=0):
                            tla.load_gm_to_l1(
                                tla.view(
                                    QN + qr_off_f * DN_, (BM_, DN_), strides=(DN_, 1)
                                ),
                                qn_f,
                            )
                            tla.load_gm_to_l1(
                                tla.view(
                                    QR + qr_off_f * DR_, (BM_, DR_), strides=(DR_, 1)
                                ),
                                qro_f,
                            )
                            tla.cube.mmad(
                                qn_f, kn_f, qka_f, transpose_b=True, clear_accum=True
                            )
                            tla.cube.mmad(
                                qro_f, kr_f, qka_f, transpose_b=True, clear_accum=False
                            )
                            tla.copy_l0c_to_ub(
                                qka_f,
                                sc_f,
                                tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                    sub_block_idx=None,
                                ),
                            )

                        with tla.scope.vector().task("sm_f", stage=1):
                            sub_f = tla.sub_block_id()
                            with tla.scope.simd():
                                scale_v = tla.simd.vdup(SCALE_, tl.float32)
                                one = tla.simd.vdup(1.0, tl.float32)
                                neg = tla.simd.vdup(-3.0e38, tl.float32)
                                lane = tla.simd.vci(0)
                                for row in tl.range(VM_):
                                    r_idx = m0_f + sub_f.to(tl.int32) * VM_ + row
                                    limit = (r_idx // NQ_) + 1
                                    if SKV_ == 128:
                                        x0 = tla.simd.vmul(
                                            tla.simd.vlds(sc_f[row, 0]), scale_v
                                        )
                                        x1 = tla.simd.vmul(
                                            tla.simd.vlds(sc_f[row, 64]), scale_v
                                        )
                                        m1p = tla.simd.vcmp(
                                            lane,
                                            tla.simd.vdup(limit - 64, tl.int32),
                                            op=tla.simd.CMP.LT,
                                        )
                                        x1 = tla.simd.vsel(m1p, x1, neg)
                                        rmax = tla.simd.vdupv(
                                            tla.simd.vcmax(tla.simd.vmax(x0, x1))
                                        )
                                        p0 = tla.simd.vexp(tla.simd.vsub(x0, rmax))
                                        p1 = tla.simd.vexp(tla.simd.vsub(x1, rmax))
                                        total = tla.simd.vdupv(
                                            tla.simd.vcadd(tla.simd.vadd(p0, p1))
                                        )
                                        inv = tla.simd.vdiv(one, total)
                                        p0 = tla.simd.vmul(p0, inv)
                                        p1 = tla.simd.vmul(p1, inv)
                                        pk01, _u = tla.simd.vdintlv(
                                            tla.simd.vcvt(
                                                p0, DT, round=tla.simd.ROUND.R
                                            ),
                                            tla.simd.vcvt(
                                                p1, DT, round=tla.simd.ROUND.R
                                            ),
                                        )
                                        tla.simd.vsstb(pk01, pr_f[0, row * 16], PSTRIDE)
                                    else:
                                        x0 = tla.simd.vmul(
                                            tla.simd.vlds(sc_f[row, 0]), scale_v
                                        )
                                        x1 = tla.simd.vmul(
                                            tla.simd.vlds(sc_f[row, 64]), scale_v
                                        )
                                        x2 = tla.simd.vmul(
                                            tla.simd.vlds(sc_f[row, 128]), scale_v
                                        )
                                        x3 = tla.simd.vmul(
                                            tla.simd.vlds(sc_f[row, 192]), scale_v
                                        )
                                        m2p = tla.simd.vcmp(
                                            lane,
                                            tla.simd.vdup(limit - 128, tl.int32),
                                            op=tla.simd.CMP.LT,
                                        )
                                        m3p = tla.simd.vcmp(
                                            lane,
                                            tla.simd.vdup(limit - 192, tl.int32),
                                            op=tla.simd.CMP.LT,
                                        )
                                        x2 = tla.simd.vsel(m2p, x2, neg)
                                        x3 = tla.simd.vsel(m3p, x3, neg)
                                        rmax = tla.simd.vdupv(
                                            tla.simd.vcmax(
                                                tla.simd.vmax(
                                                    tla.simd.vmax(x0, x1),
                                                    tla.simd.vmax(x2, x3),
                                                )
                                            )
                                        )
                                        p0 = tla.simd.vexp(tla.simd.vsub(x0, rmax))
                                        p1 = tla.simd.vexp(tla.simd.vsub(x1, rmax))
                                        p2 = tla.simd.vexp(tla.simd.vsub(x2, rmax))
                                        p3 = tla.simd.vexp(tla.simd.vsub(x3, rmax))
                                        total = tla.simd.vdupv(
                                            tla.simd.vcadd(
                                                tla.simd.vadd(
                                                    tla.simd.vadd(p0, p1),
                                                    tla.simd.vadd(p2, p3),
                                                )
                                            )
                                        )
                                        inv = tla.simd.vdiv(one, total)
                                        p0 = tla.simd.vmul(p0, inv)
                                        p1 = tla.simd.vmul(p1, inv)
                                        p2 = tla.simd.vmul(p2, inv)
                                        p3 = tla.simd.vmul(p3, inv)
                                        pk01, _u0 = tla.simd.vdintlv(
                                            tla.simd.vcvt(
                                                p0, DT, round=tla.simd.ROUND.R
                                            ),
                                            tla.simd.vcvt(
                                                p1, DT, round=tla.simd.ROUND.R
                                            ),
                                        )
                                        pk23, _u1 = tla.simd.vdintlv(
                                            tla.simd.vcvt(
                                                p2, DT, round=tla.simd.ROUND.R
                                            ),
                                            tla.simd.vcvt(
                                                p3, DT, round=tla.simd.ROUND.R
                                            ),
                                        )
                                        tla.simd.vsstb(pk01, pr_f[0, row * 16], PSTRIDE)
                                        tla.simd.vsstb(pk23, pr_f[8, row * 16], PSTRIDE)

                            p_flat_f = tla.reshape(pl_f, (NKB, BM_ * 16))
                            tla.copy_ub_to_l1(
                                tla.subview(pr_f, (0, 0), (NKB, PSUB)),
                                tla.subview(p_flat_f, (0, sub_f * PSUB), (NKB, PSUB)),
                            )

                        with tla.scope.cube().task("pv_f", stage=2):
                            tla.cube.mmad(
                                pl_f, kn_f, pva_f, transpose_b=False, clear_accum=True
                            )
                            tla.copy_l0c_to_ub(
                                pva_f,
                                pvu_f,
                                tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                    sub_block_idx=None,
                                ),
                            )

                        with tla.scope.vector().task("out_f", stage=3):
                            sub_of = tla.sub_block_id()
                            with tla.scope.simd():
                                for row in tl.range(VM_):
                                    for col in tl.static_range(DN_ // 128):
                                        bf_lo = tla.simd.vcvt(
                                            tla.simd.vlds(pvu_f[row, col * 128]),
                                            DT,
                                            round=tla.simd.ROUND.R,
                                        )
                                        bf_hi = tla.simd.vcvt(
                                            tla.simd.vlds(pvu_f[row, col * 128 + 64]),
                                            DT,
                                            round=tla.simd.ROUND.R,
                                        )
                                        pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                        tla.simd.vsts(
                                            out_f[row, col * 128], pk, dist="NORM_B16"
                                        )
                            o_off_f = (qr_off_f + sub_of.to(tl.int32) * VM_) * DN_
                            tla.store_ub_to_gm(
                                out_f,
                                tla.view(OUT + o_off_f, (VM_, DN_), strides=(DN_, 1)),
                            )
        else:
            hpid = pid - FULL_CORES_
            base_h: tl.constexpr = TOTAL_HALF // HALF_CORES_
            extra_h: tl.constexpr = TOTAL_HALF % HALF_CORES_
            ts_h = hpid * base_h + tl.minimum(hpid, extra_h)
            tc_h = base_h + tl.where(hpid < extra_h, 1, 0)
            te_h = ts_h + tc_h

            kn_h = tla.alloc((DKB, NKB_H, 16, 16), DT, space="l1")
            kr_h = tla.alloc((RKB, NKB_H, 16, 16), DT, space="l1")

            for bi in tl.static_range(B_):
                blo_h = bi * HALF_MBLKS
                bhi_h = blo_h + HALF_MBLKS
                lo_h = tl.maximum(ts_h, blo_h)
                hi_h = tl.minimum(te_h, bhi_h)
                cnt_h = hi_h - lo_h
                if cnt_h > 0:
                    kv_h = bi * SKV_
                    with tla.scope.cube():
                        tla.load_gm_to_l1(
                            tla.view(KN + kv_h * DN_, (SKV_H, DN_), strides=(DN_, 1)),
                            kn_h,
                        )
                        tla.load_gm_to_l1(
                            tla.view(KR + kv_h * DR_, (SKV_H, DR_), strides=(DR_, 1)),
                            kr_h,
                        )

                    for it in tla.pipeline(cnt_h):
                        mb_h = (lo_h - blo_h) + it
                        m0_h = mb_h * BM_
                        qr_off_h = bi * M_ + m0_h

                        qn_h = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                        qro_h = tla.alloc((RKB, MKB, 16, 16), DT, space="l1")
                        pl_h = tla.alloc((NKB_H, MKB, 16, 16), DT, space="l1")
                        qka_h = tla.alloc((NKB_H, MKB, 16, 16), tl.float32, space="l0c")
                        pva_h = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                        sc_h = tla.alloc((VM_, SKV_H), tl.float32, space="ub")
                        pr_h = tla.alloc((NKB_H, PSTRIDE), DT, space="ub")
                        pvu_h = tla.alloc((VM_, DN_), tl.float32, space="ub")
                        out_h = tla.alloc((VM_, DN_), DT, space="ub")

                        with tla.scope.cube().task("qk_h", stage=0):
                            tla.load_gm_to_l1(
                                tla.view(
                                    QN + qr_off_h * DN_, (BM_, DN_), strides=(DN_, 1)
                                ),
                                qn_h,
                            )
                            tla.load_gm_to_l1(
                                tla.view(
                                    QR + qr_off_h * DR_, (BM_, DR_), strides=(DR_, 1)
                                ),
                                qro_h,
                            )
                            tla.cube.mmad(
                                qn_h, kn_h, qka_h, transpose_b=True, clear_accum=True
                            )
                            tla.cube.mmad(
                                qro_h, kr_h, qka_h, transpose_b=True, clear_accum=False
                            )
                            tla.copy_l0c_to_ub(
                                qka_h,
                                sc_h,
                                tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                    sub_block_idx=None,
                                ),
                            )

                        with tla.scope.vector().task("sm_h", stage=1):
                            sub_h = tla.sub_block_id()
                            with tla.scope.simd():
                                scale_v = tla.simd.vdup(SCALE_, tl.float32)
                                one = tla.simd.vdup(1.0, tl.float32)
                                neg = tla.simd.vdup(-3.0e38, tl.float32)
                                lane = tla.simd.vci(0)
                                if SKV_H == 64:
                                    p_all = tla.simd.vcmp(
                                        lane,
                                        tla.simd.vdup(64, tl.int32),
                                        op=tla.simd.CMP.LT,
                                    )
                                    p64 = tla.simd.ppack(p_all)
                                for row in tl.range(VM_):
                                    r_idx = m0_h + sub_h.to(tl.int32) * VM_ + row
                                    limit = (r_idx // NQ_) + 1
                                    if SKV_H == 64:
                                        x0 = tla.simd.vmul(
                                            tla.simd.vlds(sc_h[row, 0]), scale_v
                                        )
                                        m0p = tla.simd.vcmp(
                                            lane,
                                            tla.simd.vdup(limit, tl.int32),
                                            op=tla.simd.CMP.LT,
                                        )
                                        x0 = tla.simd.vsel(m0p, x0, neg)
                                        rmax = tla.simd.vdupv(tla.simd.vcmax(x0))
                                        p0 = tla.simd.vexp(tla.simd.vsub(x0, rmax))
                                        total = tla.simd.vdupv(tla.simd.vcadd(p0))
                                        inv = tla.simd.vdiv(one, total)
                                        p0 = tla.simd.vmul(p0, inv)
                                        p0_dt = tla.simd.vcvt(
                                            p0, DT, round=tla.simd.ROUND.R
                                        )
                                        pk0, _u = tla.simd.vdintlv(p0_dt, p0_dt)
                                        tla.simd.vsstb(
                                            pk0, pr_h[0, row * 16], PSTRIDE, mask=p64
                                        )
                                    else:
                                        x0 = tla.simd.vmul(
                                            tla.simd.vlds(sc_h[row, 0]), scale_v
                                        )
                                        x1 = tla.simd.vmul(
                                            tla.simd.vlds(sc_h[row, 64]), scale_v
                                        )
                                        m0p = tla.simd.vcmp(
                                            lane,
                                            tla.simd.vdup(limit, tl.int32),
                                            op=tla.simd.CMP.LT,
                                        )
                                        m1p = tla.simd.vcmp(
                                            lane,
                                            tla.simd.vdup(limit - 64, tl.int32),
                                            op=tla.simd.CMP.LT,
                                        )
                                        x0 = tla.simd.vsel(m0p, x0, neg)
                                        x1 = tla.simd.vsel(m1p, x1, neg)
                                        rmax = tla.simd.vdupv(
                                            tla.simd.vcmax(tla.simd.vmax(x0, x1))
                                        )
                                        p0 = tla.simd.vexp(tla.simd.vsub(x0, rmax))
                                        p1 = tla.simd.vexp(tla.simd.vsub(x1, rmax))
                                        total = tla.simd.vdupv(
                                            tla.simd.vcadd(tla.simd.vadd(p0, p1))
                                        )
                                        inv = tla.simd.vdiv(one, total)
                                        p0 = tla.simd.vmul(p0, inv)
                                        p1 = tla.simd.vmul(p1, inv)
                                        pk01, _u = tla.simd.vdintlv(
                                            tla.simd.vcvt(
                                                p0, DT, round=tla.simd.ROUND.R
                                            ),
                                            tla.simd.vcvt(
                                                p1, DT, round=tla.simd.ROUND.R
                                            ),
                                        )
                                        tla.simd.vsstb(pk01, pr_h[0, row * 16], PSTRIDE)

                            p_flat_h = tla.reshape(pl_h, (NKB_H, BM_ * 16))
                            tla.copy_ub_to_l1(
                                tla.subview(pr_h, (0, 0), (NKB_H, PSUB)),
                                tla.subview(p_flat_h, (0, sub_h * PSUB), (NKB_H, PSUB)),
                            )

                        with tla.scope.cube().task("pv_h", stage=2):
                            tla.cube.mmad(
                                pl_h, kn_h, pva_h, transpose_b=False, clear_accum=True
                            )
                            tla.copy_l0c_to_ub(
                                pva_h,
                                pvu_h,
                                tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                    sub_block_idx=None,
                                ),
                            )

                        with tla.scope.vector().task("out_h", stage=3):
                            sub_oh = tla.sub_block_id()
                            with tla.scope.simd():
                                for row in tl.range(VM_):
                                    for col in tl.static_range(DN_ // 128):
                                        bf_lo = tla.simd.vcvt(
                                            tla.simd.vlds(pvu_h[row, col * 128]),
                                            DT,
                                            round=tla.simd.ROUND.R,
                                        )
                                        bf_hi = tla.simd.vcvt(
                                            tla.simd.vlds(pvu_h[row, col * 128 + 64]),
                                            DT,
                                            round=tla.simd.ROUND.R,
                                        )
                                        pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                        tla.simd.vsts(
                                            out_h[row, col * 128], pk, dist="NORM_B16"
                                        )
                            o_off_h = (qr_off_h + sub_oh.to(tl.int32) * VM_) * DN_
                            tla.store_ub_to_gm(
                                out_h,
                                tla.view(OUT + o_off_h, (VM_, DN_), strides=(DN_, 1)),
                            )


def try_run_tla_kres(
    qn, qr, kn, kr, out, B, S, NQ, SKV, DN, DR, scale, bsnd, is_causal
):
    """Dispatch to K-resident TLA pipeline when eligible; return True if executed."""
    if not _TLA_OK or _os.environ.get("MLA_TLA_OFF") == "1":
        return False
    if SKV not in (128, 256):
        return False
    if is_causal and S > SKV:
        return False
    if qn.dtype not in (torch.bfloat16, torch.float16):
        return False
    if DN % 128 != 0 or DN > 512 or DR % 16 != 0 or DR > 128:
        return False
    if B > 16:
        return False

    M = NQ * S
    if M < 128 or M % 64 != 0:
        return False
    # Need enough M-tiles per batch so K residency amortizes K load.
    if B * (M // 64) < 16:
        return False

    cores = _cube_cores()
    dt = tl.bfloat16 if qn.dtype == torch.bfloat16 else tl.float16

    qn_c = qn.contiguous()
    qr_c = qr.contiguous()
    kn_c = kn.contiguous()
    kr_c = kr.contiguous()

    # 2-half causal pruned path for BSND S == SKV with DN >= 256
    if is_causal and bsnd and S == SKV and DN >= 256:
        BM = 32 if (B * (M // 64) <= 32 and M % 32 == 0) else 64
        mblks = M // BM
        if mblks % 2 == 0 and B * (mblks // 2) >= cores:
            fc = (cores * 2) // 3
            if cores == 28:
                fc = 19 if BM == 32 else 18
            _mla_tla_kres_pruned[(cores,)](
                qn_c,
                qr_c,
                kn_c,
                kr_c,
                out,
                B,
                S,
                NQ,
                SKV,
                DN,
                DR,
                scale,
                dt,
                BM,
                cores,
                fc,
                **_OPTS,
            )
            return True

    BM = 64
    if B * (M // 64) <= cores and M % 32 == 0 and DN >= 256 and SKV == 128:
        BM = 32
    grid = min(cores, B * (M // BM))
    _mla_tla_kres[(grid,)](
        qn_c,
        qr_c,
        kn_c,
        kr_c,
        out,
        B,
        S,
        NQ,
        SKV,
        DN,
        DR,
        scale,
        dt,
        BM,
        grid,
        is_causal,
        (not bsnd),
        **_OPTS,
    )
    return True
