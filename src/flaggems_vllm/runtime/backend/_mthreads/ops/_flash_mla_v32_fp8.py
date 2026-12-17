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

"""Native FP8 4x4w+4w SQMMA kernel for V32 sparse MLA decode on MThreads PH1."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_vllm.ops.flash_mla_with_kvcache_common import HEADS, LN2, sink_factor
from flaggems_vllm.runtime.backend._mthreads.ops._flash_mla_musa_common import (
    _PC,
    _SC4,
    _SC4_COL,
    KV_TOKEN_BYTES_V32,
    ROPE_OFF_V32,
    SCALE_OFF_V32,
    TOKEN_TILE_FP8,
    _inline,
    copy_sixteen,
    copy_wait,
    lma_wait,
)
from flaggems_vllm.utils import libentry


@triton.jit
def _produce_v32_fp8(
    cache,
    indices,
    stride_i64,
    pages,
    k0,
    k1,
    k2,
    k3,
    kr,
    sc_f32,
    sc_raw,
    smeta,
    mk_buf,
    b_k_f,
    b_k_e,
    b_k3_f,
    b_k3_e,
    b_kr_f,
    b_kr_e,
    TOPK: tl.constexpr,
    TILES: tl.constexpr,
    PAGE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    req = tl.program_id(0)
    r128 = tl.arange(0, TOKEN_TILE_FP8)
    c8 = tl.arange(0, 8)
    rr = tle.gpu.set_layout(tl.broadcast_to(r128[:, None], (TOKEN_TILE_FP8, 8)), _PC)
    cc = tle.gpu.set_layout(tl.broadcast_to(c8[None, :], (TOKEN_TILE_FP8, 8)), _PC)
    srr = tle.gpu.set_layout(
        tl.broadcast_to(tl.arange(0, TOKEN_TILE_FP8)[:, None], (TOKEN_TILE_FP8, 4)),
        _SC4,
    )
    scc = tle.gpu.set_layout(
        tl.broadcast_to(tl.arange(0, 4)[None, :], (TOKEN_TILE_FP8, 4)), _SC4
    )
    c4s = tle.gpu.set_layout(tl.arange(0, 4), _SC4_COL)
    cap = pages * PAGE
    bound = tl.maximum(pages - 1, 0).to(tl.uint64) * stride_i64.to(tl.uint64) + tl.full(
        (), PAGE * KV_TOKEN_BYTES_V32, tl.uint64
    )
    c_u64 = cache.to(tl.uint64)
    ind_base = indices + req * TOPK
    kr_s = kr.slot(0)
    k3_s = k3.slot(0)
    sc_r0 = sc_raw.slot(0)
    mk0 = mk_buf.slot(0)
    z128 = tl.full((TOKEN_TILE_FP8,), 0, tl.int32)
    for step in tl.range(0, TILES, num_stages=1):
        slot = step & 1
        phase = (step >> 1) & 1
        p1 = step & 1
        pos = step * TOKEN_TILE_FP8 + r128
        raw = tl.load(ind_base + pos, mask=pos < TOPK, other=-1, volatile=True)
        gd = (pos < TOPK) & (raw >= 0) & (raw < cap)
        tok = tl.where(gd, raw, cap)
        if IS_CONTIG:
            base = cache + tok.to(tl.int64) * KV_TOKEN_BYTES_V32
        else:
            base = (
                cache
                + (tok >> PAGE_LOG2).to(tl.int64) * stride_i64
                + (tok & (PAGE - 1)) * KV_TOKEN_BYTES_V32
            )
        tle.gpu.barrier_wait(b_k_e[slot], phaseIdx=phase)
        copy_sixteen(
            tle.gpu.local_ptr(sc_r0, (r128, z128)).to(tl.uint64).to(tl.uint32),
            (base + SCALE_OFF_V32).to(tl.uint64),
            c_u64,
            bound,
        )
        copy_sixteen(
            tle.gpu.local_ptr(k0.slot(slot), (rr, cc * 16)).to(tl.uint64).to(tl.uint32),
            (base[:, None] + cc * 16).to(tl.uint64),
            c_u64,
            bound,
        )
        copy_sixteen(
            tle.gpu.local_ptr(k1.slot(slot), (rr, cc * 16)).to(tl.uint64).to(tl.uint32),
            (base[:, None] + 128 + cc * 16).to(tl.uint64),
            c_u64,
            bound,
        )
        copy_sixteen(
            tle.gpu.local_ptr(k2.slot(slot), (rr, cc * 16)).to(tl.uint64).to(tl.uint32),
            (base[:, None] + 256 + cc * 16).to(tl.uint64),
            c_u64,
            bound,
        )
        tle.gpu.barrier_wait(b_kr_e, phaseIdx=p1)
        copy_sixteen(
            tle.gpu.local_ptr(kr_s, (rr, cc * 8)).to(tl.uint64).to(tl.uint32),
            (base[:, None] + ROPE_OFF_V32 + cc * 16).to(tl.uint64),
            c_u64,
            bound,
        )
        tl.store(tle.gpu.local_ptr(mk0, (r128,)), tl.where(gd, 0.0, -float("inf")))
        copy_wait(tl.full((), 0, tl.int32))
        lma_wait(tl.full((), 0, tl.int32))
        tle.gpu.barrier_arrive(b_kr_f, phaseIdx=p1)
        sv = tl.load(tle.gpu.local_ptr(sc_r0, (srr, scc)))
        mx_g = tl.max(tl.abs(sv), axis=0)
        inv_g = tl.where(mx_g > 0.0, 256.0 / tl.where(mx_g > 0.0, mx_g, 1.0), 0.0)
        tl.store(tle.gpu.local_ptr(sc_f32.slot(slot), (scc, srr)), sv * inv_g[None, :])
        tl.store(tle.gpu.local_ptr(smeta.slot(slot), (c4s,)), mx_g * (1.0 / 256.0))
        tl.store(tle.gpu.local_ptr(smeta.slot(slot), (4 + c4s,)), inv_g)
        lma_wait(tl.full((), 0, tl.int32))
        tle.gpu.barrier_arrive(b_k_f[slot], phaseIdx=phase)
        tle.gpu.barrier_wait(b_k3_e, phaseIdx=p1)
        copy_sixteen(
            tle.gpu.local_ptr(k3_s, (rr, cc * 16)).to(tl.uint64).to(tl.uint32),
            (base[:, None] + 384 + cc * 16).to(tl.uint64),
            c_u64,
            bound,
        )
        copy_wait(tl.full((), 0, tl.int32))
        tle.gpu.barrier_arrive(b_k3_f, phaseIdx=p1)


@triton.jit
def _consume_v32_fp8(
    q,
    out,
    lse,
    sink,
    score_to_log2,
    sq0,
    sq1,
    sq2,
    sq3,
    sqr,
    sp0,
    sp1,
    k0,
    k1,
    k2,
    k3,
    kr,
    sc_f32,
    smeta,
    mk_buf,
    b_k_f,
    b_k_e,
    b_k3_f,
    b_k3_e,
    b_kr_f,
    b_kr_e,
    SUBG: tl.constexpr,
    TILES: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
):
    req = tl.program_id(0)
    hg = tl.program_id(1) if HEAD_GROUPS > 1 else 0
    req_hg = req * HEAD_GROUPS + hg
    gh = SUBG * 16 + tl.arange(0, 16)
    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    q0_s, q1_s = sq0.slot(SUBG), sq1.slot(SUBG)
    q2_s, q3_s = sq2.slot(SUBG), sq3.slot(SUBG)
    qr_s, p0_s, p1_s = sqr.slot(SUBG), sp0.slot(SUBG), sp1.slot(SUBG)
    k3_s, kr_s, mk0 = k3.slot(0), kr.slot(0), mk_buf.slot(0)
    qb = q + req_hg * (64 * 576) + gh[:, None] * 576
    mx = tl.max(tl.abs(tl.load(qb + c128[None, :]).to(tl.float32)))
    mx = tl.maximum(
        mx, tl.max(tl.abs(tl.load(qb + 128 + c128[None, :]).to(tl.float32)))
    )
    mx = tl.maximum(
        mx, tl.max(tl.abs(tl.load(qb + 256 + c128[None, :]).to(tl.float32)))
    )
    mx = tl.maximum(
        mx, tl.max(tl.abs(tl.load(qb + 384 + c128[None, :]).to(tl.float32)))
    )
    qs = tl.maximum(mx * (1.0 / 256.0), 1.0e-12)
    iqs = 1.0 / qs
    tl.store(
        tle.gpu.local_ptr(q0_s),
        (tl.load(qb + c128[None, :]).to(tl.float32) * iqs).to(tl.float8e4nv),
    )
    tl.store(
        tle.gpu.local_ptr(q1_s),
        (tl.load(qb + 128 + c128[None, :]).to(tl.float32) * iqs).to(tl.float8e4nv),
    )
    tl.store(
        tle.gpu.local_ptr(q2_s),
        (tl.load(qb + 256 + c128[None, :]).to(tl.float32) * iqs).to(tl.float8e4nv),
    )
    tl.store(
        tle.gpu.local_ptr(q3_s),
        (tl.load(qb + 384 + c128[None, :]).to(tl.float32) * iqs).to(tl.float8e4nv),
    )
    tl.store(
        tle.gpu.local_ptr(qr_s),
        (tl.load(qb + 512 + c64[None, :]).to(tl.float32) * score_to_log2).to(
            tl.bfloat16
        ),
    )
    qs_l2 = qs * score_to_log2
    lma_wait(tl.full((), 0, tl.int32))
    o0 = tl.zeros((16, 128), tl.float32)
    o1 = tl.zeros((16, 128), tl.float32)
    o2 = tl.zeros((16, 128), tl.float32)
    o3 = tl.zeros((16, 128), tl.float32)
    maximum = tl.full((16,), -float("inf"), tl.float32)
    denominator = tl.zeros((16,), tl.float32)
    rs0 = tl.full((), 0.0, tl.float32)
    rs1 = tl.full((), 0.0, tl.float32)
    rs2 = tl.full((), 0.0, tl.float32)
    rs3 = tl.full((), 0.0, tl.float32)
    for step in tl.range(0, TILES, num_stages=1):
        slot = step & 1
        phase = (step >> 1) & 1
        p1 = step & 1
        tle.gpu.barrier_wait(b_kr_f, phaseIdx=p1)
        init_s = tl.broadcast_to(tl.load(tle.gpu.local_ptr(mk0))[None, :], (16, 128))
        sc = tle.gpu.wgmma_wait(0, tle.gpu.wgmma(qr_s, kr_s, init_s, trans_b=True))
        tle.gpu.barrier_arrive(b_kr_e, phaseIdx=p1)
        tle.gpu.barrier_wait(b_k_f[slot], phaseIdx=phase)
        sc_slot = sc_f32.slot(slot)
        sm_slot = smeta.slot(slot)
        k0_s, k1_s, k2_s = k0.slot(slot), k1.slot(slot), k2.slot(slot)
        sm0 = tl.load(tle.gpu.local_ptr(sm_slot, (tl.full((), 0, tl.int32),)))
        sm1 = tl.load(tle.gpu.local_ptr(sm_slot, (tl.full((), 1, tl.int32),)))
        sm2 = tl.load(tle.gpu.local_ptr(sm_slot, (tl.full((), 2, tl.int32),)))
        sm3 = tl.load(tle.gpu.local_ptr(sm_slot, (tl.full((), 3, tl.int32),)))
        t = tle.gpu.wgmma(q0_s, k0_s, trans_b=True)
        sv0 = tl.load(tle.gpu.local_ptr(sc_slot.slot(0))) * (sm0 * qs_l2)
        t = tle.gpu.wgmma_wait(0, t)
        t_next = tle.gpu.wgmma(q1_s, k1_s, trans_b=True)
        sc += t * sv0[None, :]
        sv1 = tl.load(tle.gpu.local_ptr(sc_slot.slot(1))) * (sm1 * qs_l2)
        t_next = tle.gpu.wgmma_wait(0, t_next)
        t = tle.gpu.wgmma(q2_s, k2_s, trans_b=True)
        sc += t_next * sv1[None, :]
        sv2 = tl.load(tle.gpu.local_ptr(sc_slot.slot(2))) * (sm2 * qs_l2)
        t = tle.gpu.wgmma_wait(0, t)
        tle.gpu.barrier_wait(b_k3_f, phaseIdx=p1)
        t_next = tle.gpu.wgmma(q3_s, k3_s, trans_b=True)
        sc += t * sv2[None, :]
        sv3 = tl.load(tle.gpu.local_ptr(sc_slot.slot(3))) * (sm3 * qs_l2)
        t_next = tle.gpu.wgmma_wait(0, t_next)
        sc += t_next * sv3[None, :]
        tm = tl.max(sc, axis=1)
        nm = tl.maximum(maximum, tm)
        snm = tl.where(nm != -float("inf"), nm, 0.0)
        alpha = tl.where(maximum != -float("inf"), tl.exp2(maximum - snm), 0.0)
        p = tl.exp2(sc - snm[:, None])
        denominator = denominator * alpha + tl.sum(p, axis=1)
        maximum = nm
        inv2 = tl.load(tle.gpu.local_ptr(sm_slot, (tl.full((), 6, tl.int32),)))
        inv3 = tl.load(tle.gpu.local_ptr(sm_slot, (tl.full((), 7, tl.int32),)))
        r2 = alpha * tl.where(sm2 > 0.0, rs2 * inv2, 1.0)
        rs2 = tl.where(sm2 > 0.0, sm2, rs2)
        r3 = alpha * tl.where(sm3 > 0.0, rs3 * inv3, 1.0)
        rs3 = tl.where(sm3 > 0.0, sm3, rs3)
        inv0 = tl.load(tle.gpu.local_ptr(sm_slot, (tl.full((), 4, tl.int32),)))
        inv1 = tl.load(tle.gpu.local_ptr(sm_slot, (tl.full((), 5, tl.int32),)))
        r0 = alpha * tl.where(sm0 > 0.0, rs0 * inv0, 1.0)
        rs0 = tl.where(sm0 > 0.0, sm0, rs0)
        r1 = alpha * tl.where(sm1 > 0.0, rs1 * inv1, 1.0)
        rs1 = tl.where(sm1 > 0.0, sm1, rs1)
        tl.store(
            tle.gpu.local_ptr(p0_s),
            (p * tl.load(tle.gpu.local_ptr(sc_slot.slot(3)))[None, :]).to(
                tl.float8e4nv
            ),
        )
        tl.store(
            tle.gpu.local_ptr(p1_s),
            (p * tl.load(tle.gpu.local_ptr(sc_slot.slot(2)))[None, :]).to(
                tl.float8e4nv
            ),
        )
        o3 = tle.gpu.wgmma(p0_s, k3_s, o3 * r3[:, None])
        o2 = tle.gpu.wgmma(p1_s, k2_s, o2 * r2[:, None])
        o3 = tle.gpu.wgmma_wait(0, o3)
        o2 = tle.gpu.wgmma_wait(0, o2)
        tle.gpu.barrier_arrive(b_k3_e, phaseIdx=p1)
        tl.store(
            tle.gpu.local_ptr(p0_s),
            (p * tl.load(tle.gpu.local_ptr(sc_slot.slot(0)))[None, :]).to(
                tl.float8e4nv
            ),
        )
        tl.store(
            tle.gpu.local_ptr(p1_s),
            (p * tl.load(tle.gpu.local_ptr(sc_slot.slot(1)))[None, :]).to(
                tl.float8e4nv
            ),
        )
        o0 = tle.gpu.wgmma(p0_s, k0_s, o0 * r0[:, None])
        o1 = tle.gpu.wgmma(p1_s, k1_s, o1 * r1[:, None])
        o0 = tle.gpu.wgmma_wait(0, o0)
        o1 = tle.gpu.wgmma_wait(0, o1)
        tle.gpu.barrier_arrive(b_k_e[slot], phaseIdx=phase)
    inv = tl.where(denominator > 0.0, 1.0 / denominator, 0.0)
    nat = tl.where(
        denominator > 0.0, (tl.log2(denominator) + maximum) * LN2, float("inf")
    )
    if HAS_SINK:
        inv *= _inline(sink_factor, (sink + hg * HEADS, gh, nat))
    ob = out + req_hg * (64 * 512) + gh[:, None] * 512
    tl.store(ob + c128[None, :], (o0 * (inv * rs0)[:, None]).to(tl.bfloat16))
    tl.store(ob + 128 + c128[None, :], (o1 * (inv * rs1)[:, None]).to(tl.bfloat16))
    tl.store(ob + 256 + c128[None, :], (o2 * (inv * rs2)[:, None]).to(tl.bfloat16))
    tl.store(ob + 384 + c128[None, :], (o3 * (inv * rs3)[:, None]).to(tl.bfloat16))
    tl.store(lse + req_hg * 64 + gh, nat)


@libentry()
@triton.jit
def _attention_v32_fp8_ws(
    q,
    cache,
    indices,
    out,
    lse,
    sink,
    stride_i64,
    pages,
    score_to_log2,
    TOPK: tl.constexpr,
    TILES: tl.constexpr,
    PAGE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    IS_CONTIG: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
):
    sq0 = tle.gpu.alloc((4, 16, 128), tl.float8e4nv)
    sq1 = tle.gpu.alloc((4, 16, 128), tl.float8e4nv)
    sq2 = tle.gpu.alloc((4, 16, 128), tl.float8e4nv)
    sq3 = tle.gpu.alloc((4, 16, 128), tl.float8e4nv)
    sqr = tle.gpu.alloc((4, 16, 64), tl.bfloat16)
    sp0 = tle.gpu.alloc((4, 16, 128), tl.float8e4nv)
    sp1 = tle.gpu.alloc((4, 16, 128), tl.float8e4nv)
    k0 = tle.gpu.alloc((2, 128, 128), tl.float8e4nv)
    k1 = tle.gpu.alloc((2, 128, 128), tl.float8e4nv)
    k2 = tle.gpu.alloc((2, 128, 128), tl.float8e4nv)
    k3 = tle.gpu.alloc((1, 128, 128), tl.float8e4nv)
    kr = tle.gpu.alloc((1, 128, 64), tl.bfloat16)
    sc_f32 = tle.gpu.alloc((2, 4, 128), tl.float32, nv_mma_shared_layout=False)
    sc_raw = tle.gpu.alloc((1, 128, 4), tl.float32, nv_mma_shared_layout=False)
    smeta = tle.gpu.alloc((2, 8), tl.float32, nv_mma_shared_layout=False)
    mk_buf = tle.gpu.alloc((1, 128), tl.float32, nv_mma_shared_layout=False)
    b_k_f = tle.gpu.alloc_barriers(2, arrive_count=4)
    b_k_e = tle.gpu.alloc_barriers(2, arrive_count=16, init=tle.gpu.READY)
    b_k3_f = tle.gpu.alloc_barrier(arrive_count=4)
    b_k3_e = tle.gpu.alloc_barrier(arrive_count=16, init=tle.gpu.READY)
    b_kr_f = tle.gpu.alloc_barrier(arrive_count=4)
    b_kr_e = tle.gpu.alloc_barrier(arrive_count=16, init=tle.gpu.READY)
    tl.debug_barrier()
    cc = (
        q,
        out,
        lse,
        sink,
        score_to_log2,
        sq0,
        sq1,
        sq2,
        sq3,
        sqr,
        sp0,
        sp1,
        k0,
        k1,
        k2,
        k3,
        kr,
        sc_f32,
        smeta,
        mk_buf,
        b_k_f,
        b_k_e,
        b_k3_f,
        b_k3_e,
        b_kr_f,
        b_kr_e,
    )
    pc = (
        cache,
        indices,
        stride_i64,
        pages,
        k0,
        k1,
        k2,
        k3,
        kr,
        sc_f32,
        sc_raw,
        smeta,
        mk_buf,
        b_k_f,
        b_k_e,
        b_k3_f,
        b_k3_e,
        b_kr_f,
        b_kr_e,
        TOPK,
        TILES,
        PAGE,
        PAGE_LOG2,
        IS_CONTIG,
    )
    tle.gpu.warp_specialize(
        [
            (_consume_v32_fp8, cc + (0, TILES, HAS_SINK, HEAD_GROUPS)),
            (_consume_v32_fp8, cc + (1, TILES, HAS_SINK, HEAD_GROUPS)),
            (_consume_v32_fp8, cc + (2, TILES, HAS_SINK, HEAD_GROUPS)),
            (_consume_v32_fp8, cc + (3, TILES, HAS_SINK, HEAD_GROUPS)),
            (_produce_v32_fp8, pc),
        ],
        worker_num_warps=[4, 4, 4, 4],
        worker_num_regs=[192, 192, 192, 96],
    )
