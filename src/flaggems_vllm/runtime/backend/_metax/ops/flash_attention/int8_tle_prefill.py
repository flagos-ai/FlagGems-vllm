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

"""MetaX C550 pure FlagTree CommonIR TLE INT8 Prefill and Mixed Attention kernels.

Paths: (1) Pre-transposed VT-pi gvmcnt(0)-optimal BN=128 (2x64) kernel for D=128
(2-barrier) and D=256 (5-barrier, 0 spills) with zero-SMEM P^T bit-swap, algebraic
softmax fusion, and selective mixed-batch planner; (2) Direct-paged V_LDS Hybrid
QK/PV kernel for D=64, short-Q, mixed decode, split-KV, softcap, ALiBi, or
oversized KV. CUDA Graph safe with 1x fast path + device-predicated 2x 14-bit repair.
"""

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - non-FlagTree Triton builds
    tle = None

from flaggems_vllm.runtime.backend._metax.ops.flash_attention.int8_tle_common import (
    LOG2E,
    MAX_WORKSPACE_BYTES,
    SAFE_1X_PV_VSCALE_LIMIT,
    alloc_workspace_views,
    device_index_of,
    fast_launch_allowed,
    get_num_sms,
    has_metax_commonir_tle,
    has_metax_iglp,
    is_supported_metax_device,
    make_mma_out_lin,
    make_swizzled_shared_layout,
)
from flaggems_vllm.utils import libentry

try:
    _GET_RAW_STREAM = torch._C._cuda_getCurrentRawStream
except AttributeError:
    _GET_RAW_STREAM = None

_FOUR_GIB = 1 << 32
_LOG2E = tl.constexpr(LOG2E)
_INV_127 = tl.constexpr(1.0 / 127.0)
_LOG2_127 = tl.constexpr(6.98868465423584)
_LN2 = tl.constexpr(0.6931471805599453)
_SAFE_1X_LIMIT = tl.constexpr(SAFE_1X_PV_VSCALE_LIMIT)
_PACK_MIN_Q = 256
_FAST_CACHE_MAX = 512
_PLAN_DNS = "B vt_qt dir_qt pack_min_q max_pack_blks use_vt".split()
_PK_DNS = "B b_steps pg_sz tbl_st num_blks kt kh kp vt vh vp".split()
_VT_DNS = (
    "B b_steps gqa is_paged wl wr total_q num_blks qs0 qs1 os0 os1 "
    "qd0 qd1 qd2 kd0 kd1 kd2 vd0 vd1 vd2"
).split()
_DIR_DNS = (
    "B b_steps gqa pg_sz splits write_lse has_al wl wr tbl_st total_q o_sp_st "
    "l_sp_st qs0 qs1 kt kh kp vt vh vp os0 os1 qd0 qd1 qd2 kd0 kd1 kd2 vd0 "
    "vd1 vd2 al0"
).split()
_MRG_DNS = "H B b_steps splits q_tile write_lse total_q dir_slots so ho".split()

_FAST_KERNEL_CACHE: dict[tuple[object, ...], tuple[object, object, object]] = {}
_DEV_CAPS: dict[int, tuple[bool, int, bool]] = {}
_PLAN_KW = {1: {"num_warps": 1, "num_stages": 1}, 4: {"num_warps": 4, "num_stages": 1}}
_PK_KW = {
    s: {"num_warps": 4, "num_stages": 1, "scenario": s} for s in ("", "noaddropt")
}
_CP_KW = {
    s: {"num_warps": 4, "num_stages": 1, "pipeline": "cpasync", "scenario": s}
    for s in ("", "noaddropt")
}
_MRG_KW = {"num_warps": 1, "num_stages": 1}


# Cached MetaX CommonIR TLE Layout Builders & Fast Launch Cache


@functools.lru_cache(maxsize=None)
def _make_prefill_qt_copy_layout(k_dim: int, bm: int, wn: int) -> object:
    """Coalesced 16-byte global-to-register Q^T [k_dim, bm] load for 1xWN warps."""
    regs = [[1, 0], [2, 0], [4, 0], [8, 0]]
    regs += [[64 << i, 0] for i in range((k_dim // 64).bit_length() - 1)]
    regs += [[0, (16 * wn) << i] for i in range((bm // (16 * wn)).bit_length() - 1)]
    lanes = [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [32, 0]]
    warps = [[0, 16 << i] for i in range(wn.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(regs, lanes, warps, [], [k_dim, bm])


@functools.lru_cache(maxsize=None)
def _make_prefill_v_lds_layout(bn: int, vdim: int, pv_wm: int, pv_wn: int) -> object:
    """Packed v4i8 LDS transpose layout for V[bn, vdim] -> V^T[vdim, bn]."""
    regs = [[0, 1], [0, 2], [1, 0], [2, 0], [4, 0], [8, 0]]
    regs += [[64 << i, 0] for i in range((bn // 64).bit_length() - 1)]
    regs += [
        [0, (64 * pv_wm) << i] for i in range((vdim // (64 * pv_wm)).bit_length() - 1)
    ]
    lanes = [[0, 4], [0, 8], [0, 16], [0, 32], [16, 0], [32, 0]]
    nw = [[0, 0] for _ in range(pv_wn.bit_length() - 1)]
    mw = [[0, 64 << i] for i in range(pv_wm.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(regs, lanes, nw + mw, [], [bn, vdim])


@functools.lru_cache(maxsize=None)
def _make_pv_scale_layout(bm: int, pv_wm: int, pv_wn: int) -> object:
    """Build [1, bm] linear layout matching PV_MMA dim-1 for scale broadcast."""
    regs = [
        [0, (16 * pv_wn) << i] for i in range((bm // (16 * pv_wn)).bit_length() - 1)
    ]
    lanes = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 0], [0, 0]]
    nw = [[0, 16 << i] for i in range(pv_wn.bit_length() - 1)]
    mw = [[0, 0] for _ in range(pv_wm.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(regs, lanes, nw + mw, [], [1, bm])


@functools.lru_cache(maxsize=None)
def _get_vt_layouts(bm: int, num_warps: int) -> tuple[object, ...]:
    """Return cached (MMA, QK_LIN, QT_COPY, K_SH, VT_SH, OUT_SH) for VT-pi."""
    return (
        tle.gpu.metax.MmaEncoding((2, 0), (1, num_warps), (1, 1, 16)),
        make_mma_out_lin(64, bm, 1, num_warps),
        _make_prefill_qt_copy_layout(128, bm, num_warps),
        make_swizzled_shared_layout(16, 2, 8),
        make_swizzled_shared_layout(16, 2, 4),
        make_swizzled_shared_layout(8, 1, 8),
    )


@functools.lru_cache(maxsize=None)
def _get_direct_layouts(d_chunk: int, bm: int, pv_wm: int) -> tuple[object, ...]:
    """Return cached layouts for direct-paged 4-warp BN=64 pure-TLE kernel."""
    pv_wn = 4 // pv_wm
    return (
        tle.gpu.metax.MmaEncoding((2, 0), (1, 4), (1, 1, 16)),
        tle.gpu.metax.MmaEncoding((2, 0), (pv_wm, pv_wn), (1, 1, 16)),
        _make_prefill_qt_copy_layout(d_chunk, bm, 4),
        make_swizzled_shared_layout(16, 2, 4 if d_chunk == 64 else 8),
        _make_prefill_v_lds_layout(64, d_chunk, pv_wm, pv_wn),
        make_swizzled_shared_layout(16, 2, 4),
        make_swizzled_shared_layout(1, 1, 1),
        _make_pv_scale_layout(bm, pv_wm, pv_wn),
        make_swizzled_shared_layout(8, 1, 8),
    )


def _stream_ptr(dev_idx: int) -> int:
    if _GET_RAW_STREAM is not None:
        return int(_GET_RAW_STREAM(dev_idx))
    return int(torch.cuda.current_stream(dev_idx).cuda_stream)


def _dev_caps(dev_idx: int) -> tuple[bool, int, bool]:
    caps = _DEV_CAPS.get(dev_idx)
    if caps is None:
        ok = has_metax_commonir_tle() and is_supported_metax_device(dev_idx)
        caps = (
            ok,
            get_num_sms(dev_idx) if ok else 0,
            has_metax_iglp() if ok else False,
        )
        _DEV_CAPS[dev_idx] = caps
    return caps


def _aligned_byte_span(t: torch.Tensor, es: int) -> int:
    """Return byte span if 16B base/stride aligned, else -1."""
    if t.stride(-1) != 1 or (t.data_ptr() & 15) != 0:
        return -1
    sh, st = t.shape, t.stride()
    last = sh[-1] - 1
    for i in range(len(sh) - 1):
        sz = sh[i]
        if sz > 1:
            s = st[i]
            if ((s * es) & 15) != 0:
                return -1
            last += (sz - 1) * s
    return (last + 1) * es if t.numel() > 0 else 0


def _ds3(t: torch.Tensor) -> tuple[int, int, int]:
    sh, st = t.shape, t.stride()
    return (
        0 if sh[0] == 1 else st[0],
        0 if sh[1] == 1 else st[1],
        0 if sh[2] == 1 else st[2],
    )


def _align_bits(tensors: tuple[torch.Tensor, ...]) -> int:
    m = 0
    for i, t in enumerate(tensors):
        if (t.data_ptr() & 15) == 0:
            m |= 1 << i
    return m


def _i64_bits(vals: tuple[object, ...]) -> int:
    m = 0
    for i, a in enumerate(vals):
        if isinstance(a, int) and not isinstance(a, bool) and abs(a) >= 2147483648:
            m |= 1 << i
    return m


def _fast_launch(
    kernel: object,
    key: tuple[object, ...],
    gx: int,
    gy: int,
    gz: int,
    stream_ptr: int,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    allow_fast: bool,
) -> None:
    """Invoke a Triton kernel via cached CompiledKernel.run when hooks are idle."""
    if allow_fast:
        cached = _FAST_KERNEL_CACHE.get(key)
        if cached is not None:
            run_fn, func, meta = cached
            run_fn(gx, gy, gz, stream_ptr, func, meta, None, None, None, *args)
            return
    grid = (gx, gy, gz)
    if not allow_fast:
        kernel[grid](*args, **kwargs)
        return
    try:
        ck = kernel.fn[grid](*args, **kwargs)
        entry = (ck.run, ck.function, ck.packed_metadata)
    except AttributeError:
        kernel[grid](*args, **kwargs)
        return
    if len(_FAST_KERNEL_CACHE) >= _FAST_CACHE_MAX:
        _FAST_KERNEL_CACHE.clear()
    _FAST_KERNEL_CACHE[key] = entry


# GPU Batch Planner (Selective VT-pi + Direct Worklists, Zero Host Sync)


@libentry()
@triton.jit(do_not_specialize=_PLAN_DNS)
def build_prefill_plan_kernel(
    CUQ,
    CUK,
    USED,
    SortedBid,
    VtTileEnd,
    VtReqTiles,
    VtKvStart,
    VtKvEnd,
    DirTileEnd,
    DirReqTiles,
    B,
    vt_qt,
    dir_qt,
    pack_min_q,
    max_pack_blks,
    use_vt,
    PCFG: tl.constexpr,
):
    """Sort requests by workload and emit disjoint VT-pi and direct worklists.

    PCFG = (B_PAD, PAGED).
    """
    B_PAD: tl.constexpr = PCFG[0]
    PAGED: tl.constexpr = PCFG[1]

    b = tl.arange(0, B_PAD)
    valid = b < B
    nq = tl.where(valid, tl.load(CUQ + b + 1, valid, 0) - tl.load(CUQ + b, valid, 0), 0)
    if PAGED:
        nk = tl.load(USED + b, valid, 0)
    else:
        nk = tl.where(
            valid, tl.load(CUK + b + 1, valid, 0) - tl.load(CUK + b, valid, 0), 0
        )

    elig = valid & (nq >= pack_min_q) & (use_vt != 0)
    w_hi = tl.full((B_PAD,), 1 << 48, tl.int64) + nq.to(tl.int64) * nk.to(tl.int64)
    work = tl.where(elig, w_hi, tl.where(valid & (nq > 0), nk.to(tl.int64) + 1, 0))
    sorted_keys = tl.sort(work * B_PAD + b.to(tl.int64), descending=True)
    sb = (sorted_keys % B_PAD).to(tl.int32)
    sb_ok = (sorted_keys // B_PAD) > 0
    sb_s = tl.where(sb_ok, sb, 0)

    s_nq = tl.where(
        sb_ok, tl.load(CUQ + sb_s + 1, sb_ok, 0) - tl.load(CUQ + sb_s, sb_ok, 0), 0
    )
    if PAGED:
        s_nk = tl.load(USED + sb_s, sb_ok, 0)
    else:
        s_nk = tl.where(
            sb_ok, tl.load(CUK + sb_s + 1, sb_ok, 0) - tl.load(CUK + sb_s, sb_ok, 0), 0
        )

    s_elig = sb_ok & (s_nq >= pack_min_q) & (use_vt != 0)
    s_blks = tl.where(s_elig, tl.cdiv(s_nk, 64), 0)
    in_vt = s_elig & (tl.cumsum(s_blks, axis=0) <= max_pack_blks)

    vt_blks = tl.where(in_vt, s_blks, 0)
    vt_kv_end = tl.cumsum(vt_blks, axis=0)
    vt_rt = tl.where(in_vt, tl.cdiv(s_nq, vt_qt), 0)
    dir_rt = tl.where(sb_ok & (~in_vt), tl.cdiv(s_nq, dir_qt), 0)

    tl.store(SortedBid + b, sb, mask=valid)
    tl.store(VtTileEnd + b, tl.cumsum(vt_rt, axis=0), mask=valid)
    tl.store(VtReqTiles + b, vt_rt, mask=valid)
    tl.store(VtKvStart + b, vt_kv_end - vt_blks, mask=valid)
    tl.store(VtKvEnd + b, vt_kv_end, mask=valid)
    tl.store(DirTileEnd + b, tl.cumsum(dir_rt, axis=0), mask=valid)
    tl.store(DirReqTiles + b, dir_rt, mask=valid)


# Shared Device Helpers (Async Copy, MMA, Task/KV Indexing, Softmax, Epilogue)


@triton.jit
def _cp(src, sm, R: tl.constexpr, C: tl.constexpr):
    tle.gpu.copy(src, sm, (R, C), is_async=True)


@triton.jit
def _cp_m(src, sm, R: tl.constexpr, C: tl.constexpr, msk, DO_MASK: tl.constexpr):
    if DO_MASK:
        tle.gpu.copy(src, sm, (R, C), mask=msk, is_async=True)
    else:
        tle.gpu.copy(src, sm, (R, C), is_async=True)


@triton.jit
def _mma_i8(a, b, acc, MMA: tl.constexpr):
    return tle.gpu.set_layout(tl.dot(a, b, acc, out_dtype=tl.int32), MMA)


@triton.jit
def _mma_sm(sm, b, acc, OP_A: tl.constexpr, MMA: tl.constexpr):
    return _mma_i8(tle.gpu.set_layout(sm.load(), OP_A), b, acc, MMA)


@triton.jit
def _load_qt(Q, q_row, d_off, valid, QT_COPY: tl.constexpr, QK_OP_B: tl.constexpr):
    ptr = tle.gpu.set_layout(Q + q_row[None, :] + d_off[:, None], QT_COPY)
    return tle.gpu.set_layout(tl.load(ptr, mask=valid[None, :], other=0), QK_OP_B)


@triton.jit
def _ld_pg(tbl, idx, cond, BND: tl.constexpr):
    return tl.load(tbl + idx, mask=cond, other=0) if BND else tl.load(tbl + idx)


@triton.jit
def _bsearch_prefix(target, PrefixEnd, B, b_steps):
    lo, hi = 0, B - 1
    for _ in tl.range(0, b_steps, loop_unroll_factor=1):
        mid = (lo + hi) >> 1
        go_r = tl.load(PrefixEnd + mid) <= target
        lo = tl.where(go_r, mid + 1, lo)
        hi = tl.where(go_r, hi, mid)
    return tl.minimum(lo, B - 1)


@triton.jit
def _resolve_task(
    task_pid, ptrs, b_info, q_tile, USE_PLAN: tl.constexpr, REV: tl.constexpr
):
    """Map linear task_pid to (pos, bid, m_block, valid) without host sync."""
    SortedBid, PrefixEnd, ReqTiles, CUQ = ptrs
    B, b_steps = b_info
    if not USE_PLAN:
        rt = tl.cdiv(tl.load(CUQ + 1) - tl.load(CUQ), q_tile)
        mb = (rt - 1 - task_pid) if REV else task_pid
        return 0, 0, tl.maximum(mb, 0), task_pid < rt
    valid = task_pid < tl.load(PrefixEnd + B - 1)
    pos = _bsearch_prefix(task_pid, PrefixEnd, B, b_steps)
    bid = tl.load(SortedBid + pos)
    rt = tl.load(ReqTiles + pos)
    lt = task_pid - (tl.load(PrefixEnd + pos) - rt)
    mb = (rt - 1 - lt) if REV else lt
    return pos, bid, tl.maximum(mb, 0), valid


@triton.jit
def _load_bc_sc(ptr, stride, nk, PER_BLK: tl.constexpr):
    m = ((stride == 0) & (nk > 0)) if PER_BLK else (nk > 0)
    return tl.load(ptr, mask=m, other=1.0 if PER_BLK else 0.0)


@triton.jit
def _load_blk_sc(base_sc, ptr, blk_i, stride, PER_BLK: tl.constexpr, fallback):
    if not PER_BLK:
        return fallback
    res = fallback
    if stride != 0:
        res = base_sc * tl.load(ptr + blk_i.to(tl.int64) * stride)
    return res


@triton.jit
def _resolve_kv_rows(
    kv_in,
    KV_MODE: tl.constexpr,
    BND: tl.constexpr,
    I32_KV: tl.constexpr,
    SAME_KV: tl.constexpr,
):
    """Resolve K and V row offsets (int32 fast or int64 safe) for a 64-token tile.

    KV_MODE: -1=contiguous, 16=paged(16), 32=paged(32), 0=generic paged.
    """
    tbl, k_start, start_n, nk, tok, kv_st, pg_sz = kv_in
    pk, sk, pv, sv = kv_st
    col = start_n + tok
    if KV_MODE < 0:
        pos = tl.where(col < nk, k_start + col, 0) if BND else (k_start + col)
        pi = pos if I32_KV else pos.to(tl.int64)
        ko = tl.multiple_of(pi * sk, 16)
        return ko, (ko if SAME_KV else tl.multiple_of(pi * sv, 16))
    if KV_MODE == 32:
        vp = start_n // 32
        pg0, pg1 = _ld_pg(tbl, vp, start_n < nk, BND), _ld_pg(
            tbl, vp + 1, start_n + 32 < nk, BND
        )
        pg, off = tl.where(tok < 32, pg0, pg1), tok & 31
    elif KV_MODE == 16:
        vp = start_n // 16
        pg0 = _ld_pg(tbl, vp, start_n < nk, BND)
        pg1 = _ld_pg(tbl, vp + 1, start_n + 16 < nk, BND)
        pg2 = _ld_pg(tbl, vp + 2, start_n + 32 < nk, BND)
        pg3 = _ld_pg(tbl, vp + 3, start_n + 48 < nk, BND)
        sl = tok >> 4
        pg = tl.where(sl < 2, tl.where(sl == 0, pg0, pg1), tl.where(sl == 2, pg2, pg3))
        off = tok & 15
    else:
        pg, off = _ld_pg(tbl, col // pg_sz, col < nk, BND), col % pg_sz
    pg_i = pg if I32_KV else pg.to(tl.int64)
    off_i = off if I32_KV else off.to(tl.int64)
    ko = tl.multiple_of(pg_i * pk + off_i * sk, 16)
    return ko, (ko if SAME_KV else tl.multiple_of(pg_i * pv + off_i * sv, 16))


@triton.jit
def _need_2x_vscale(vs_ptr, PER_BLK: tl.constexpr, vs2, nk, k_lo, k_hi):
    """Return True if any active v_descale in [k_lo, k_hi) exceeds 1x safe bound."""
    if not PER_BLK:
        v = tl.load(vs_ptr, mask=nk > 0, other=0.0)
        return (tl.abs(v) > _SAFE_1X_LIMIT) | (v != v)
    if vs2 == 0:
        v = tl.load(vs_ptr, mask=nk > 0, other=0.0)
        return (tl.abs(v) > _SAFE_1X_LIMIT) | (v != v)
    big = 0
    if nk > 0 and k_hi > k_lo:
        for db in tl.range(
            k_lo // 128, tl.cdiv(tl.minimum(nk, k_hi), 128), loop_unroll_factor=1
        ):
            v = tl.load(vs_ptr + db.to(tl.int64) * vs2)
            big = tl.where((tl.abs(v) > _SAFE_1X_LIMIT) | (v != v), 1, big)
    return big != 0


@triton.jit
def _pi_pt(q_i8, QK_LIN: tl.constexpr, PV_OP_B: tl.constexpr, BM: tl.constexpr):
    """Zero-SMEM register bit-swap mapping QK_MMA (64, BM) to pi-ordered PV_OP_B."""
    t = (
        tle.gpu.set_layout(q_i8, QK_LIN)
        .reshape(4, 4, 4, BM)
        .permute(1, 0, 2, 3)
        .reshape(64, BM)
    )
    return tle.gpu.set_layout(t, PV_OP_B)


@triton.jit
def _store_epi_clean(
    acc,
    out_sc,
    O,
    o_rows,
    valid,
    d_base,
    d_off,
    BM: tl.constexpr,
    DC: tl.constexpr,
    OUT_SH: tl.constexpr,
):
    """Transpose (DC, BM) via SMEM and write coalesced 16B output rows."""
    o_sm = tle.gpu.alloc((BM, DC), O.dtype.element_ty, layout=OUT_SH)
    o_sm.store(tl.trans((acc * out_sc).to(O.dtype.element_ty)))
    tle.gpu.metax.barrier_shared()
    tl.store(
        O + o_rows[:, None] + (d_base + d_off[None, :]),
        o_sm.load(),
        mask=valid[:, None],
    )
    tle.gpu.metax.barrier_shared()


@triton.jit
def _softmax_quant_64(
    s_in,
    DO_MASK: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_MODS: tl.constexpr,
    PV_MODE: tl.constexpr,
):
    """Algebraic online softmax (PV_MODE=0) or 14-bit (PV_MODE=1) for a 64-key tile."""
    qk, eff_sc, rmax, rden, col, pos, nk, slope, w_mods = s_in
    wl, wr, scap, has_al = w_mods
    if not DO_MASK and not HAS_MODS and PV_MODE == 0:
        pmax = tl.max(qk, axis=0).to(tl.float32) * eff_sc
        nmax = tl.maximum(rmax, pmax)
        alpha, tile_sc = tl.exp2(rmax - nmax), tl.exp2(pmax - nmax) * _INV_127
        qf = tl.exp2(
            tl.fma(qk.to(tl.float32), eff_sc[None, :], (_LOG2_127 - pmax)[None, :])
        )
        rden = tl.fma(rden, alpha, tl.sum(qf, axis=0) * tile_sc)
        q_hi = tl.fma(qf, 1.0, 0.499).to(tl.int32).to(tl.int8)
        return nmax, rden, alpha, tile_sc, q_hi, q_hi

    scores = qk.to(tl.float32) * eff_sc[None, :]
    if HAS_MODS:
        if scap > 0.0:
            scores = scap * (2.0 / (1.0 + tl.exp(2.0 * (-scores / scap))) - 1.0)
        if has_al != 0:
            scores = scores - slope[None, :] * tl.abs(pos[None, :] - col[:, None]).to(
                tl.float32
            )
        if (scap > 0.0) or (has_al != 0):
            scores = scores * _LOG2E
    if DO_MASK:
        valid = col[:, None] < nk
        if CAUSAL:
            valid = valid & (col[:, None] <= pos[None, :])
        if HAS_MODS:
            valid = valid & ((wl < 0) | (col[:, None] >= pos[None, :] - wl))
            valid = valid & ((wr < 0) | (col[:, None] <= pos[None, :] + wr))
        scores = tl.where(valid, scores, -float("inf"))

    pmax = tl.max(scores, axis=0)
    nmax = tl.maximum(rmax, pmax)
    safe_n = tl.where(nmax == -float("inf"), 0.0, nmax)
    safe_p = tl.where(pmax == -float("inf"), 0.0, pmax)
    alpha = tl.exp2(rmax - safe_n)
    if PV_MODE == 0:
        tile_sc = tl.exp2(pmax - safe_n) * _INV_127
        qf = tl.exp2(scores + (_LOG2_127 - safe_p)[None, :])
        rden = tl.fma(rden, alpha, tl.sum(qf, axis=0) * tile_sc)
        q_hi = tl.fma(qf, 1.0, 0.499).to(tl.int32).to(tl.int8)
        return nmax, rden, alpha, tile_sc, q_hi, q_hi

    probs = tl.exp2(scores - safe_n[None, :])
    rden = tl.fma(rden, alpha, tl.sum(probs, axis=0))
    pscale = tl.maximum(tl.exp2(pmax - safe_n) * _INV_127, 1e-30)
    sp = probs * (1.0 / pscale)[None, :]
    q_hi_i = tl.minimum(sp + 0.5, 127.0).to(tl.int32)
    rf = tl.floor((sp - q_hi_i.to(tl.float32)) * 127.0 + 0.5)
    q_lo = tl.maximum(tl.minimum(rf, 127.0), -127.0).to(tl.int32).to(tl.int8)
    return nmax, rden, alpha, pscale, q_hi_i.to(tl.int8), q_lo


@triton.jit
def _vt_softmax_pair(
    qk0,
    qk1,
    pmax0_i,
    eff_sc,
    rmax,
    rden,
    BM: tl.constexpr,
    QK_LIN: tl.constexpr,
    PV_OP_B: tl.constexpr,
):
    """Algebraic online softmax + 1x INT8 pi-P for a fused 128-token (2x64) pair."""
    pmax = tl.maximum(pmax0_i, tl.max(qk1, axis=0)).to(tl.float32) * eff_sc
    nmax = tl.maximum(rmax, pmax)
    alpha = tl.exp2(rmax - nmax)
    tile_sc = tl.exp2(pmax - nmax) * _INV_127
    q_bias = _LOG2_127 - pmax
    qf0 = tl.exp2(tl.fma(qk0.to(tl.float32), eff_sc[None, :], q_bias[None, :]))
    s0 = tl.sum(qf0, axis=0)
    pt0 = _pi_pt(tl.fma(qf0, 1.0, 0.499).to(tl.int32).to(tl.int8), QK_LIN, PV_OP_B, BM)
    qf1 = tl.exp2(tl.fma(qk1.to(tl.float32), eff_sc[None, :], q_bias[None, :]))
    rden = tl.fma(rden, alpha, (s0 + tl.sum(qf1, axis=0)) * tile_sc)
    pt1 = _pi_pt(tl.fma(qf1, 1.0, 0.499).to(tl.int32).to(tl.int8), QK_LIN, PV_OP_B, BM)
    return nmax, rden, alpha, tile_sc, pt0, pt1


@triton.jit
def _clamp_kv(lo_p, hi_p, nk, wl, wr, CAUSAL: tl.constexpr, HAS_WIN: tl.constexpr):
    hi = tl.minimum(nk, hi_p + 1) if CAUSAL else nk
    if HAS_WIN:
        hi = tl.where(wr >= 0, tl.minimum(hi, hi_p + wr + 1), hi)
    hi = tl.maximum(hi, 0)
    lo = tl.where(wl >= 0, tl.maximum(lo_p - wl, 0), 0) if HAS_WIN else 0
    return tl.minimum(lo, hi), hi


@triton.jit
def _vt_bounds(
    min_q, max_q, nk, nq, wl, wr, CAUSAL: tl.constexpr, HAS_WIN: tl.constexpr
):
    """Compute [k_lo, k_hi), [blk_s, blk_e), and unmasked BN=128 range."""
    min_p, max_p = min_q + nk - nq, max_q + nk - nq
    k_lo, k_hi = _clamp_kv(min_p, max_p, nk, wl, wr, CAUSAL, HAS_WIN)
    blk_s = k_lo // 64
    blk_e = tl.where(k_hi > k_lo, tl.cdiv(k_hi, 64), blk_s)
    f_lo, f_hi = _clamp_kv(max_p, min_p, nk, wl, wr, CAUSAL, HAS_WIN)
    fs, fe = tl.cdiv(f_lo, 128), f_hi // 128
    ok = fe > fs
    return k_lo, k_hi, blk_s, blk_e, tl.where(ok, fs, 0), tl.where(ok, fe, 0)


@triton.jit
def _vt_pv_64(
    vt_sm,
    p_arg,
    ROWS: tl.constexpr,
    BM: tl.constexpr,
    PV_MODE: tl.constexpr,
    PV_OP_A: tl.constexpr,
    MMA: tl.constexpr,
):
    """Single-chunk (ROWS, BM) INT8 PV accumulation for masked/2x-PV blocks."""
    pt_hi, pt_lo, acc, alpha, pv_sc = p_arg
    vt = tle.gpu.set_layout(vt_sm.load(), PV_OP_A)
    pv = _mma_i8(vt, pt_hi, tl.zeros((ROWS, BM), tl.int32), MMA).to(tl.float32)
    if PV_MODE == 1:
        pv_lo = _mma_i8(vt, pt_lo, tl.zeros((ROWS, BM), tl.int32), MMA).to(tl.float32)
        pv = tl.fma(pv_lo, _INV_127, pv)
    return tl.fma(pv, pv_sc[None, :], acc * alpha[None, :])


@triton.jit
def _vt_pv2(
    v0,
    v1,
    pt0,
    pt1,
    R: tl.constexpr,
    BM: tl.constexpr,
    OP_A: tl.constexpr,
    MMA: tl.constexpr,
):
    pvi = _mma_sm(v0, pt0, tl.zeros((R, BM), tl.int32), OP_A, MMA)
    return _mma_sm(v1, pt1, pvi, OP_A, MMA).to(tl.float32)


@triton.jit
def _cp_k2_128(kc_h, blk0, n64, d128, k_sm0, k_sm1):
    off = n64[:, None] * 128 + d128[None, :]
    _cp(kc_h + blk0.to(tl.int64) * 8192 + off, k_sm0, 64, 128)
    _cp(kc_h + (blk0 + 1).to(tl.int64) * 8192 + off, k_sm1, 64, 128)


@triton.jit
def _cp_k_256(kc_h, blk, n64, d128, k_sm0, k_sm1):
    kp = kc_h + blk.to(tl.int64) * 16384 + n64[:, None] * 256 + d128[None, :]
    _cp(kp, k_sm0, 64, 128)
    _cp(kp + 128, k_sm1, 64, 128)


# Fast 3D-Grid Coalesced INT8 K + pi(64)-Transposed V Packer


@libentry()
@triton.jit(do_not_specialize=_PK_DNS)
def pack_kv_t_kernel(
    K,
    V,
    KC,
    VT,
    CUK,
    USED,
    TABLE,
    SortedBid,
    VtKvStart,
    VtKvEnd,
    B,
    b_steps,
    pg_sz,
    tbl_st,
    num_blks,
    kt,
    kh,
    kp,
    vt,
    vh,
    vp,
    KCFG: tl.constexpr,
):
    """Pack paged/contiguous INT8 K -> [Hkv, N, 64, D] and V -> [Hkv, N, D, pi(64)].

    KCFG = (HEAD_DIM, KV_MODE, USE_PLAN).
    """
    HEAD_DIM: tl.constexpr = KCFG[0]
    KV_MODE: tl.constexpr = KCFG[1]
    blk, kv_head, d_blk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if KCFG[2]:
        if blk >= tl.load(VtKvEnd + B - 1):
            return
        pos = _bsearch_prefix(blk, VtKvEnd, B, b_steps)
        bid = tl.load(SortedBid + pos)
        local_blk = blk - tl.load(VtKvStart + pos)
    else:
        bid, local_blk = 0, blk

    if KV_MODE >= 0:
        k_start, nk = 0, tl.load(USED + bid)
    else:
        k_start = tl.load(CUK + bid)
        nk = tl.load(CUK + bid + 1) - k_start
    start_n = local_blk * 64
    if start_n >= nk:
        return

    n = tl.arange(0, 64)
    valid = (start_n + n) < nk
    kv_in = (
        TABLE + bid.to(tl.int64) * tbl_st,
        k_start,
        start_n,
        nk,
        n,
        (kp, kt, vp, vt),
        pg_sz,
    )
    k_row, v_row = _resolve_kv_rows(kv_in, KV_MODE, True, False, False)
    d_off = d_blk * 64 + tl.arange(0, 64)
    kh_o = tl.multiple_of(kv_head.to(tl.int64) * kh, 16)
    vh_o = tl.multiple_of(kv_head.to(tl.int64) * vh, 16)
    kt_v = tl.load(K + kh_o + k_row[:, None] + d_off[None, :], valid[:, None], 0)
    kc_base = KC + (kv_head.to(tl.int64) * num_blks + blk) * (64 * HEAD_DIM)
    tl.store(kc_base + n[:, None] * HEAD_DIM + d_off[None, :], kt_v)

    vt_v = tl.load(V + vh_o + v_row[:, None] + d_off[None, :], valid[:, None], 0)
    vt_p = vt_v.reshape(4, 4, 4, 64).permute(1, 0, 2, 3).reshape(64, 64)
    vt_base = VT + (kv_head.to(tl.int64) * num_blks + blk) * (HEAD_DIM * 64)
    tl.store(vt_base + d_off[:, None] * 64 + n[None, :], tl.trans(vt_p))


# Unified Pure-TLE VT-pi gvmcnt(0)-Optimal Kernel (D=128 2-Bar & D=256 5-Bar)


@triton.jit
def _vt_masked_loop(
    rng,
    ctx,
    k_sm0,
    k_sm1,
    vt_sm00,
    vt_sm01,
    vt_sm0,
    vt_sm1,
    state,
    CFG: tl.constexpr,
    MMA: tl.constexpr,
    QK_LIN: tl.constexpr,
    PV_MODE: tl.constexpr,
):
    """Masked or 2x-PV BN=64 loop for both D=128 and D=256 VT-pi."""
    BM: tl.constexpr = CFG[1]
    SPLIT_D64: tl.constexpr = CFG[4]
    HEAD_DIM: tl.constexpr = CFG[5]
    CAUSAL: tl.constexpr = CFG[6]
    HAS_WIN: tl.constexpr = CFG[7]
    PER_BLK_SC: tl.constexpr = CFG[8]
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, MMA)

    blk_lo, blk_hi = rng
    ctx1, ctx2, ctx3 = ctx
    kc_h, vt_h, qt0, qt1, qs_sc, eff_c = ctx1
    ks_p, vs_p, nk, pos, n64, d64, d128 = ctx2
    kd2, vd2, w_mods = ctx3
    rmax, rden, acc0, acc1 = state
    z_slope = tl.zeros((BM,), tl.float32)

    for blk in tl.range(blk_lo, blk_hi, loop_unroll_factor=1):
        kb = kc_h + blk.to(tl.int64) * (64 * HEAD_DIM)
        vb = vt_h + blk.to(tl.int64) * (HEAD_DIM * 64)
        _cp(kb + n64[:, None] * HEAD_DIM + d128[None, :], k_sm0, 64, 128)
        if HEAD_DIM == 256:
            _cp(kb + n64[:, None] * 256 + 128 + d128[None, :], k_sm1, 64, 128)
            _cp(vb + d128[:, None] * 64 + n64[None, :], vt_sm0, 128, 64)
            _cp(vb + (128 + d128[:, None]) * 64 + n64[None, :], vt_sm1, 128, 64)
        elif SPLIT_D64:
            _cp(vb + d64[:, None] * 64 + n64[None, :], vt_sm00, 64, 64)
            _cp(vb + (64 + d64[:, None]) * 64 + n64[None, :], vt_sm01, 64, 64)
        else:
            _cp(vb + d128[:, None] * 64 + n64[None, :], vt_sm0, 128, 64)
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()

        db = blk // 2
        eff_sc = _load_blk_sc(qs_sc, ks_p, db, kd2, PER_BLK_SC, eff_c)
        qk = _mma_sm(k_sm0, qt0, tl.zeros((64, BM), tl.int32), QK_OP_A, MMA)
        if HEAD_DIM == 256:
            qk = _mma_sm(k_sm1, qt1, qk, QK_OP_A, MMA)

        s_in = (qk, eff_sc, rmax, rden, blk * 64 + n64, pos, nk, z_slope, w_mods)
        rmax, rden, alpha, tile_sc, q_hi, q_lo = _softmax_quant_64(
            s_in, True, CAUSAL, HAS_WIN, PV_MODE
        )
        pt_hi = _pi_pt(q_hi, QK_LIN, PV_OP_B, BM)
        pt_lo = _pi_pt(q_lo, QK_LIN, PV_OP_B, BM) if PV_MODE == 1 else pt_hi
        pv_sc = _load_blk_sc(tile_sc, vs_p, db, vd2, PER_BLK_SC, tile_sc)
        p0 = (pt_hi, pt_lo, acc0, alpha, pv_sc)
        p1 = (pt_hi, pt_lo, acc1, alpha, pv_sc)
        if HEAD_DIM == 256:
            acc0 = _vt_pv_64(vt_sm0, p0, 128, BM, PV_MODE, PV_OP_A, MMA)
            acc1 = _vt_pv_64(vt_sm1, p1, 128, BM, PV_MODE, PV_OP_A, MMA)
        elif SPLIT_D64:
            acc0 = _vt_pv_64(vt_sm00, p0, 64, BM, PV_MODE, PV_OP_A, MMA)
            acc1 = _vt_pv_64(vt_sm01, p1, 64, BM, PV_MODE, PV_OP_A, MMA)
        else:
            acc0 = _vt_pv_64(vt_sm0, p0, 128, BM, PV_MODE, PV_OP_A, MMA)
        tle.gpu.metax.barrier_shared()
    return rmax, rden, acc0, acc1


@libentry()
@triton.jit(do_not_specialize=_VT_DNS)
def int8_vt_prefill_kernel(
    Q,
    KC,
    VT,
    O,
    LSE,
    CUQ,
    CUK,
    USED,
    QS,
    KS,
    VS,
    SortedBid,
    VtTileEnd,
    VtReqTiles,
    VtKvStart,
    B,
    b_steps,
    gqa,
    is_paged,
    sm_sc,
    wl,
    wr,
    total_q,
    num_blks,
    qs0,
    qs1,
    os0,
    os1,
    qd0,
    qd1,
    qd2,
    kd0,
    kd1,
    kd2,
    vd0,
    vd1,
    vd2,
    CFG: tl.constexpr,
    MMA: tl.constexpr,
    QK_LIN: tl.constexpr,
    QT_COPY: tl.constexpr,
    K_SH: tl.constexpr,
    VT_SH: tl.constexpr,
    OUT_SH: tl.constexpr,
):
    """Unified VT-pi gvmcnt(0)-optimal kernel (D=128 2-bar, D=256 5-bar).

    CFG = (PG, BM, USE_PLAN, USE_IGLP, SPLIT_D64, D, CAUSAL, WIN, PER_BLK, PV, LSE).
    """
    PG: tl.constexpr = CFG[0]
    BM: tl.constexpr = CFG[1]
    USE_PLAN: tl.constexpr = CFG[2]
    USE_IGLP: tl.constexpr = CFG[3]
    SPLIT_D64: tl.constexpr = CFG[4]
    HEAD_DIM: tl.constexpr = CFG[5]
    CAUSAL: tl.constexpr = CFG[6]
    HAS_WIN: tl.constexpr = CFG[7]
    PER_BLK_SC: tl.constexpr = CFG[8]
    PV_MODE: tl.constexpr = CFG[9]
    Q_TILE: tl.constexpr = BM // PG
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, MMA)

    head_pid, task_pid = tl.program_id(0), tl.program_id(1)
    kv_head = (head_pid * PG) // gqa
    if PV_MODE == 1 and not PER_BLK_SC:
        v0 = tl.load(VS + kv_head.to(tl.int64) * vd1, mask=vd0 == 0, other=0.0)
        if (vd0 == 0) & (tl.abs(v0) <= _SAFE_1X_LIMIT) & (v0 == v0):
            return
    if USE_PLAN and task_pid >= tl.load(VtTileEnd + B - 1):
        return
    vp_t = (SortedBid, VtTileEnd, VtReqTiles, CUQ)
    pos, bid, m_blk, ok = _resolve_task(
        task_pid, vp_t, (B, b_steps), Q_TILE, USE_PLAN, CAUSAL
    )
    if not ok:
        return

    ks_p = KS + bid.to(tl.int64) * kd0 + kv_head.to(tl.int64) * kd1
    vs_p = VS + bid.to(tl.int64) * vd0 + kv_head.to(tl.int64) * vd1
    if PV_MODE == 1 and not PER_BLK_SC and USE_PLAN:
        v0 = tl.load(vs_p)
        if (tl.abs(v0) <= _SAFE_1X_LIMIT) & (v0 == v0):
            return
    q_start = tl.load(CUQ + bid)
    nq = tl.load(CUQ + bid + 1) - q_start
    if is_paged != 0:
        nk = tl.load(USED + bid)
    else:
        nk = tl.load(CUK + bid + 1) - tl.load(CUK + bid)

    min_q = m_blk * Q_TILE
    k_lo, k_hi, blk_s, blk_e, fast_s, fast_e = _vt_bounds(
        min_q, tl.minimum(min_q + Q_TILE - 1, nq - 1), nk, nq, wl, wr, CAUSAL, HAS_WIN
    )
    need_2x = _need_2x_vscale(vs_p, PER_BLK_SC, vd2, nk, k_lo, k_hi)
    if (PV_MODE == 0 and need_2x) or (PV_MODE == 1 and not need_2x):
        return

    packed_m = m_blk * BM + tl.arange(0, BM)
    row_idx = packed_m // PG
    q_head = head_pid * PG + packed_m % PG
    row_valid = row_idx < nq
    d128, d64, n64 = tl.arange(0, 128), tl.arange(0, 64), tl.arange(0, 64)

    q_row = tl.multiple_of(
        (q_start + row_idx).to(tl.int64) * qs0 + q_head.to(tl.int64) * qs1, 16
    )
    qt0 = _load_qt(Q, q_row, d128, row_valid, QT_COPY, QK_OP_B)
    qt1 = (
        _load_qt(Q, q_row, 128 + d128, row_valid, QT_COPY, QK_OP_B)
        if HEAD_DIM == 256
        else qt0
    )
    qs_o = bid.to(tl.int64) * qd0 + q_head.to(tl.int64) * qd1
    qs_o = qs_o + (row_idx // 128).to(tl.int64) * qd2
    qs = tl.load(QS + qs_o, mask=row_valid, other=0.0)
    qs_sc = qs * (sm_sc * _LOG2E)
    ks_c = _load_bc_sc(ks_p, kd2, nk, PER_BLK_SC)
    vs_c = _load_bc_sc(vs_p, vd2, nk, PER_BLK_SC)
    eff_c = qs_sc * ks_c
    position = row_idx + nk - nq
    kvo = tl.load(VtKvStart + pos) if USE_PLAN else 0
    kv_slot = kv_head.to(tl.int64) * num_blks + kvo
    kc_h = KC + kv_slot * (64 * HEAD_DIM)
    vt_h = VT + kv_slot * (HEAD_DIM * 64)

    rmax = tl.full((BM,), -float("inf"), tl.float32)
    rden = tl.zeros((BM,), tl.float32)
    k_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SH)
    k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SH)
    if HEAD_DIM == 256:
        acc0 = tle.gpu.set_layout(tl.zeros((128, BM), tl.float32), MMA)
        acc1 = tle.gpu.set_layout(tl.zeros((128, BM), tl.float32), MMA)
        vt_sm0 = tle.gpu.alloc((128, 64), tl.int8, layout=VT_SH)
        vt_sm1 = tle.gpu.alloc((128, 64), tl.int8, layout=VT_SH)
        vt_sm00, vt_sm01, vt_sm10, vt_sm11 = vt_sm0, vt_sm0, vt_sm0, vt_sm0
    elif SPLIT_D64:
        acc0 = tle.gpu.set_layout(tl.zeros((64, BM), tl.float32), MMA)
        acc1 = tle.gpu.set_layout(tl.zeros((64, BM), tl.float32), MMA)
        vt_sm00 = tle.gpu.alloc((64, 64), tl.int8, layout=VT_SH)
        vt_sm01 = tle.gpu.alloc((64, 64), tl.int8, layout=VT_SH)
        vt_sm10 = tle.gpu.alloc((64, 64), tl.int8, layout=VT_SH)
        vt_sm11 = tle.gpu.alloc((64, 64), tl.int8, layout=VT_SH)
        vt_sm0, vt_sm1 = vt_sm00, vt_sm10
    else:
        acc0 = tle.gpu.set_layout(tl.zeros((128, BM), tl.float32), MMA)
        acc1 = acc0
        vt_sm0 = tle.gpu.alloc((128, 64), tl.int8, layout=VT_SH)
        vt_sm1 = tle.gpu.alloc((128, 64), tl.int8, layout=VT_SH)
        vt_sm00, vt_sm01, vt_sm10, vt_sm11 = vt_sm0, vt_sm0, vt_sm1, vt_sm1

    m_ctx = (
        (kc_h, vt_h, qt0, qt1, qs_sc, eff_c),
        (ks_p, vs_p, nk, position, n64, d64, d128),
        (kd2, vd2, (wl, wr, 0.0, 0)),
    )

    if PV_MODE == 0 and fast_e > fast_s:
        if HAS_WIN:
            rmax, rden, acc0, acc1 = _vt_masked_loop(
                (blk_s, fast_s * 2),
                m_ctx,
                k_sm0,
                k_sm1,
                vt_sm00,
                vt_sm01,
                vt_sm0,
                vt_sm1,
                (rmax, rden, acc0, acc1),
                CFG,
                MMA,
                QK_LIN,
                0,
            )
        b_i = fast_s * 2
        if HEAD_DIM == 128:
            _cp_k2_128(kc_h, b_i, n64, d128, k_sm0, k_sm1)
            tle.gpu.async_commit_group()
            for blk2 in tl.range(fast_s, fast_e, loop_unroll_factor=1):
                b0 = blk2 * 2
                v0_p = vt_h + b0.to(tl.int64) * 8192
                v1_p = vt_h + (b0 + 1).to(tl.int64) * 8192
                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
                if SPLIT_D64:
                    _cp(v0_p + d64[:, None] * 64 + n64[None, :], vt_sm00, 64, 64)
                    _cp(v0_p + (64 + d64[:, None]) * 64 + n64[None, :], vt_sm01, 64, 64)
                    _cp(v1_p + d64[:, None] * 64 + n64[None, :], vt_sm10, 64, 64)
                    _cp(v1_p + (64 + d64[:, None]) * 64 + n64[None, :], vt_sm11, 64, 64)
                else:
                    _cp(v0_p + d128[:, None] * 64 + n64[None, :], vt_sm0, 128, 64)
                    _cp(v1_p + d128[:, None] * 64 + n64[None, :], vt_sm1, 128, 64)
                tle.gpu.async_commit_group()

                if USE_IGLP:
                    tle.gpu.metax.iglp(1)
                qk0 = _mma_sm(k_sm0, qt0, tl.zeros((64, BM), tl.int32), QK_OP_A, MMA)
                qk1 = _mma_sm(k_sm1, qt0, tl.zeros((64, BM), tl.int32), QK_OP_A, MMA)
                eff_sc = _load_blk_sc(qs_sc, ks_p, blk2, kd2, PER_BLK_SC, eff_c)
                p0_i = tl.max(qk0, axis=0)
                rmax, rden, alpha, tile_sc, pt0, pt1 = _vt_softmax_pair(
                    qk0, qk1, p0_i, eff_sc, rmax, rden, BM, QK_LIN, PV_OP_B
                )
                pv_sc = _load_blk_sc(tile_sc, vs_p, blk2, vd2, PER_BLK_SC, tile_sc)

                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
                nxt = tl.minimum((blk2 + 1) * 2, (fast_e - 1) * 2)
                _cp_k2_128(kc_h, nxt, n64, d128, k_sm0, k_sm1)
                tle.gpu.async_commit_group()

                if USE_IGLP:
                    tle.gpu.metax.iglp(1)
                if SPLIT_D64:
                    p0 = _vt_pv2(vt_sm00, vt_sm10, pt0, pt1, 64, BM, PV_OP_A, MMA)
                    acc0 = tl.fma(p0, pv_sc[None, :], acc0 * alpha[None, :])
                    p1 = _vt_pv2(vt_sm01, vt_sm11, pt0, pt1, 64, BM, PV_OP_A, MMA)
                    acc1 = tl.fma(p1, pv_sc[None, :], acc1 * alpha[None, :])
                else:
                    p0 = _vt_pv2(vt_sm0, vt_sm1, pt0, pt1, 128, BM, PV_OP_A, MMA)
                    acc0 = tl.fma(p0, pv_sc[None, :], acc0 * alpha[None, :])
        else:
            _cp_k_256(kc_h, b_i, n64, d128, k_sm0, k_sm1)
            tle.gpu.async_commit_group()
            for blk2 in tl.range(fast_s, fast_e, loop_unroll_factor=1):
                b0 = blk2 * 2
                v0_p = vt_h + b0.to(tl.int64) * 16384
                v1_p = vt_h + (b0 + 1).to(tl.int64) * 16384
                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
                _cp(v0_p + d128[:, None] * 64 + n64[None, :], vt_sm0, 128, 64)
                _cp(v1_p + d128[:, None] * 64 + n64[None, :], vt_sm1, 128, 64)
                tle.gpu.async_commit_group()

                if USE_IGLP:
                    tle.gpu.metax.iglp(1)
                qk0 = _mma_sm(k_sm0, qt0, tl.zeros((64, BM), tl.int32), QK_OP_A, MMA)
                qk0 = _mma_sm(k_sm1, qt1, qk0, QK_OP_A, MMA)
                tle.gpu.metax.barrier_shared()
                _cp_k_256(kc_h, b0 + 1, n64, d128, k_sm0, k_sm1)
                tle.gpu.async_commit_group()
                pmax0_i = tl.max(qk0, axis=0)

                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
                if USE_IGLP:
                    tle.gpu.metax.iglp(1)
                qk1 = _mma_sm(k_sm0, qt0, tl.zeros((64, BM), tl.int32), QK_OP_A, MMA)
                qk1 = _mma_sm(k_sm1, qt1, qk1, QK_OP_A, MMA)
                eff_sc = _load_blk_sc(qs_sc, ks_p, blk2, kd2, PER_BLK_SC, eff_c)
                rmax, rden, alpha, tile_sc, pt0, pt1 = _vt_softmax_pair(
                    qk0, qk1, pmax0_i, eff_sc, rmax, rden, BM, QK_LIN, PV_OP_B
                )
                pv_sc = _load_blk_sc(tile_sc, vs_p, blk2, vd2, PER_BLK_SC, tile_sc)

                if USE_IGLP:
                    tle.gpu.metax.iglp(1)
                p0 = _vt_pv2(vt_sm0, vt_sm1, pt0, pt1, 128, BM, PV_OP_A, MMA)
                tle.gpu.metax.barrier_shared()
                _cp(v0_p + (128 + d128[:, None]) * 64 + n64[None, :], vt_sm0, 128, 64)
                _cp(v1_p + (128 + d128[:, None]) * 64 + n64[None, :], vt_sm1, 128, 64)
                tle.gpu.async_commit_group()
                acc0 = tl.fma(p0, pv_sc[None, :], acc0 * alpha[None, :])

                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
                nxt = tl.minimum((blk2 + 1) * 2, (fast_e - 1) * 2)
                _cp_k_256(kc_h, nxt, n64, d128, k_sm0, k_sm1)
                tle.gpu.async_commit_group()
                if USE_IGLP:
                    tle.gpu.metax.iglp(1)
                p1 = _vt_pv2(vt_sm0, vt_sm1, pt0, pt1, 128, BM, PV_OP_A, MMA)
                acc1 = tl.fma(p1, pv_sc[None, :], acc1 * alpha[None, :])

        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        rem_lo = fast_e * 2
    else:
        rem_lo = blk_s

    rmax, rden, acc0, acc1 = _vt_masked_loop(
        (rem_lo, blk_e),
        m_ctx,
        k_sm0,
        k_sm1,
        vt_sm00,
        vt_sm01,
        vt_sm0,
        vt_sm1,
        (rmax, rden, acc0, acc1),
        CFG,
        MMA,
        QK_LIN,
        PV_MODE,
    )

    inv_den = 1.0 / tl.where(rden > 0.0, rden, 1.0)
    out_sc = (inv_den * vs_c)[None, :]
    o_rows = tl.multiple_of(
        (q_start + row_idx).to(tl.int64) * os0 + q_head.to(tl.int64) * os1, 8
    )
    if HEAD_DIM == 256:
        _store_epi_clean(acc0, out_sc, O, o_rows, row_valid, 0, d128, BM, 128, OUT_SH)
        _store_epi_clean(acc1, out_sc, O, o_rows, row_valid, 128, d128, BM, 128, OUT_SH)
    elif SPLIT_D64:
        _store_epi_clean(acc0, out_sc, O, o_rows, row_valid, 0, d64, BM, 64, OUT_SH)
        _store_epi_clean(acc1, out_sc, O, o_rows, row_valid, 64, d64, BM, 64, OUT_SH)
    else:
        _store_epi_clean(acc0, out_sc, O, o_rows, row_valid, 0, d128, BM, 128, OUT_SH)
    if CFG[10]:
        lse = tl.where(rden > 0.0, rmax * _LN2 + tl.log(rden), float("inf"))
        tl.store(
            LSE + q_head.to(tl.int64) * total_q + q_start + row_idx, lse, mask=row_valid
        )


# Direct-Paged V_LDS Pure-TLE Kernel (D=64, Short-Q, Mixed Decode, Split-KV)


@triton.jit
def _dir_pv_dot(
    v_sm,
    pt_hi,
    q_lo,
    p_sm,
    DC: tl.constexpr,
    PV_MODE: tl.constexpr,
    DCFG: tl.constexpr,
    PV_MMA: tl.constexpr,
    V_LDS: tl.constexpr,
):
    """Load V via v4i8 LDS transpose and execute 1x or 2x INT8 PV dot."""
    BM: tl.constexpr = DCFG[2]
    PV_WM: tl.constexpr = DCFG[9]
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    vt = tle.gpu.set_layout(
        tle.gpu.set_layout(v_sm.load(), V_LDS)
        .reshape(64, PV_WM, 16, 4)
        .permute(3, 1, 2, 0)
        .reshape(DC, 64),
        PV_OP_A,
    )
    pv = _mma_i8(vt, pt_hi, tl.zeros((DC, BM), tl.int32), PV_MMA).to(tl.float32)
    if PV_MODE == 1:
        tle.gpu.metax.barrier_shared()
        p_sm.store(tl.trans(q_lo))
        tle.gpu.metax.barrier_shared()
        pt_lo = tle.gpu.set_layout(tl.trans(p_sm.load()), PV_OP_B)
        pv_lo = _mma_i8(vt, pt_lo, tl.zeros((DC, BM), tl.int32), PV_MMA).to(tl.float32)
        pv = tl.fma(pv_lo, _INV_127, pv)
    return pv


@triton.jit
def _dir_store_acc(
    acc,
    s_arg,
    d_base,
    d_off,
    BM: tl.constexpr,
    DC: tl.constexpr,
    PV_WM: tl.constexpr,
    OUT_SH: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    """Unpermute v4i8 V_LDS D-order and store (DC, BM) to Output or Partial."""
    sc_2d, O, o_rows, valid = s_arg
    vals = (acc * sc_2d) if IS_SPLIT else (acc * sc_2d).to(O.dtype.element_ty)
    out_dm = vals.reshape(4, PV_WM, 16, BM).permute(1, 2, 0, 3).reshape(DC, BM)
    if IS_SPLIT:
        tl.store(
            O + o_rows[None, :] + (d_base + d_off[:, None]), out_dm, mask=valid[None, :]
        )
    else:
        o_sm = tle.gpu.alloc((BM, DC), O.dtype.element_ty, layout=OUT_SH)
        o_sm.store(tl.trans(out_dm))
        tle.gpu.metax.barrier_shared()
        tl.store(
            O + o_rows[:, None] + (d_base + d_off[None, :]),
            o_sm.load(),
            mask=valid[:, None],
        )
        tle.gpu.metax.barrier_shared()


@triton.jit
def _dir_block_loop(
    rng,
    DO_MASK: tl.constexpr,
    PV_MODE: tl.constexpr,
    ctx,
    k_sm0,
    k_sm1,
    v_sm0,
    p_sm,
    a_sm,
    s_sm,
    state,
    DCFG: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    V_LDS: tl.constexpr,
    PV_SC_LIN: tl.constexpr,
):
    """Execute a contiguous range of 64-token direct-paged blocks."""
    HEAD_DIM: tl.constexpr = DCFG[1]
    BM: tl.constexpr = DCFG[2]
    KV_MODE: tl.constexpr = DCFG[3]
    CAUSAL: tl.constexpr = DCFG[6]
    HAS_MODS: tl.constexpr = DCFG[7]
    USE_IGLP: tl.constexpr = DCFG[8]
    USE_SC_SM: tl.constexpr = DCFG[9] > 1
    I32_KV: tl.constexpr = DCFG[10]
    SAME_KV: tl.constexpr = DCFG[11]
    PER_BLK_SC: tl.constexpr = DCFG[12]
    DC: tl.constexpr = 128 if HEAD_DIM == 256 else HEAD_DIM
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)

    blk_lo, blk_hi = rng
    ctx1, ctx2, ctx3, ctx4 = ctx
    k_base, v_base = ctx1
    tbl_p, k_s, nk, tok, d_off, pg_sz = ctx2
    qt0, qt1, qs_sc, ks_p, vs_p, pos, slope = ctx3
    kv_st, kd2, vd2, w_mods = ctx4
    rmax, rden, acc0, acc1 = state

    for blk in tl.range(blk_lo, blk_hi, loop_unroll_factor=1):
        start_n = blk * 64
        col = start_n + tok
        kv_in = (tbl_p, k_s, start_n, nk, tok, kv_st, pg_sz)
        k_row, v_row = _resolve_kv_rows(kv_in, KV_MODE, DO_MASK, I32_KV, SAME_KV)
        km = (col < nk)[:, None]
        kp = k_base + k_row[:, None] + d_off[None, :]
        vp = v_base + v_row[:, None] + d_off[None, :]
        _cp_m(kp, k_sm0, 64, DC, km, DO_MASK)
        if HEAD_DIM == 256:
            _cp_m(kp + 128, k_sm1, 64, 128, km, DO_MASK)
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()

        if HEAD_DIM != 256:
            _cp_m(vp, v_sm0, 64, DC, km, DO_MASK)
            tle.gpu.async_commit_group()

        if USE_IGLP:
            tle.gpu.metax.iglp(1)
        qk = _mma_sm(k_sm0, qt0, tl.zeros((64, BM), tl.int32), QK_OP_A, QK_MMA)
        if HEAD_DIM == 256:
            qk = _mma_sm(k_sm1, qt1, qk, QK_OP_A, QK_MMA)
            tle.gpu.metax.barrier_shared()
            _cp_m(vp, v_sm0, 64, 128, km, DO_MASK)
            _cp_m(vp + 128, k_sm1, 64, 128, km, DO_MASK)
            tle.gpu.async_commit_group()

        db = blk // 2
        eff_sc = _load_blk_sc(qs_sc, ks_p, db, kd2, PER_BLK_SC, qs_sc)
        s_in = (qk, eff_sc, rmax, rden, col, pos, nk, slope, w_mods)
        rmax, rden, alpha, tile_sc, q_hi, q_lo = _softmax_quant_64(
            s_in, DO_MASK, CAUSAL, HAS_MODS, PV_MODE
        )
        pv_sc = _load_blk_sc(tile_sc, vs_p, db, vd2, PER_BLK_SC, tile_sc)

        tle.gpu.metax.barrier_shared()
        p_sm.store(tl.trans(q_hi))
        if USE_SC_SM:
            a_sm.store(alpha[None, :])
            s_sm.store(pv_sc[None, :])
        tle.gpu.metax.barrier_shared()
        pt_hi = tle.gpu.set_layout(tl.trans(p_sm.load()), PV_OP_B)
        a_pv = (
            tle.gpu.set_layout(a_sm.load(), PV_SC_LIN) if USE_SC_SM else alpha[None, :]
        )
        s_pv = (
            tle.gpu.set_layout(s_sm.load(), PV_SC_LIN) if USE_SC_SM else pv_sc[None, :]
        )
        acc0 = acc0 * a_pv
        if HEAD_DIM == 256:
            acc1 = acc1 * a_pv

        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        if USE_IGLP:
            tle.gpu.metax.iglp(1)
        pv0 = _dir_pv_dot(v_sm0, pt_hi, q_lo, p_sm, DC, PV_MODE, DCFG, PV_MMA, V_LDS)
        acc0 = tl.fma(pv0, s_pv, acc0)
        if HEAD_DIM == 256:
            pv1 = _dir_pv_dot(
                k_sm1, pt_hi, q_lo, p_sm, 128, PV_MODE, DCFG, PV_MMA, V_LDS
            )
            acc1 = tl.fma(pv1, s_pv, acc1)
        tle.gpu.metax.barrier_shared()
    return rmax, rden, acc0, acc1


@libentry()
@triton.jit(do_not_specialize=_DIR_DNS)
def int8_direct_prefill_kernel(
    Q,
    K,
    V,
    O,
    LSE,
    SplitDen,
    CUQ,
    CUK,
    USED,
    TABLE,
    QS,
    KS,
    VS,
    ALIBI,
    SortedBid,
    DirTileEnd,
    DirReqTiles,
    B,
    b_steps,
    gqa,
    pg_sz,
    splits,
    write_lse,
    has_al,
    sm_sc,
    wl,
    wr,
    scap,
    tbl_st,
    total_q,
    o_sp_st,
    l_sp_st,
    qs0,
    qs1,
    kt,
    kh,
    kp,
    vt,
    vh,
    vp,
    os0,
    os1,
    qd0,
    qd1,
    qd2,
    kd0,
    kd1,
    kd2,
    vd0,
    vd1,
    vd2,
    al0,
    DCFG: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    QT_COPY: tl.constexpr,
    K_SH: tl.constexpr,
    V_LDS: tl.constexpr,
    P_SH: tl.constexpr,
    SC_SH: tl.constexpr,
    PV_SC_LIN: tl.constexpr,
    OUT_SH: tl.constexpr,
):
    """4-warp BN=64 direct-paged kernel (D=64/128/256, splits, mods, inline or 2-pass).

    DCFG = (PG, D, BM, KV_MODE, SPLIT, PLAN, CAUSAL, MODS, IGLP, PV_WM,
            I32_KV, SAME_KV, PER_BLK_SC, PV_MODE).
    """
    PG: tl.constexpr = DCFG[0]
    HEAD_DIM: tl.constexpr = DCFG[1]
    BM: tl.constexpr = DCFG[2]
    KV_MODE: tl.constexpr = DCFG[3]
    IS_SPLIT: tl.constexpr = DCFG[4]
    USE_PLAN: tl.constexpr = DCFG[5]
    CAUSAL: tl.constexpr = DCFG[6]
    HAS_MODS: tl.constexpr = DCFG[7]
    PV_WM: tl.constexpr = DCFG[9]
    PER_BLK_SC: tl.constexpr = DCFG[12]
    PV_MODE: tl.constexpr = DCFG[13]
    USE_SC_SM: tl.constexpr = PV_WM > 1
    DC: tl.constexpr = 128 if HEAD_DIM == 256 else HEAD_DIM
    Q_TILE: tl.constexpr = BM // PG
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)

    if IS_SPLIT:
        task_pid, split_id = tl.program_id(0), tl.program_id(1)
        head_pid = tl.program_id(2)
    else:
        head_pid, task_pid, split_id = tl.program_id(0), tl.program_id(1), 0

    kv_head = (head_pid * PG) // gqa
    if PV_MODE == 1 and not PER_BLK_SC:
        v0 = tl.load(VS + kv_head.to(tl.int64) * vd1, mask=vd0 == 0, other=0.0)
        if (vd0 == 0) & (tl.abs(v0) <= _SAFE_1X_LIMIT) & (v0 == v0):
            return
    if USE_PLAN and task_pid >= tl.load(DirTileEnd + B - 1):
        return
    dp_t = (SortedBid, DirTileEnd, DirReqTiles, CUQ)
    _, bid, m_blk, ok = _resolve_task(
        task_pid, dp_t, (B, b_steps), Q_TILE, USE_PLAN, CAUSAL
    )
    if not ok:
        return

    ks_p = KS + bid.to(tl.int64) * kd0 + kv_head.to(tl.int64) * kd1
    vs_p = VS + bid.to(tl.int64) * vd0 + kv_head.to(tl.int64) * vd1
    if PV_MODE == 1 and not PER_BLK_SC:
        v0 = tl.load(vs_p)
        if (tl.abs(v0) <= _SAFE_1X_LIMIT) & (v0 == v0):
            return
    q_start = tl.load(CUQ + bid)
    nq = tl.load(CUQ + bid + 1) - q_start
    if KV_MODE >= 0:
        k_start, nk = 0, tl.load(USED + bid)
    else:
        k_start = tl.load(CUK + bid)
        nk = tl.load(CUK + bid + 1) - k_start

    min_q = m_blk * Q_TILE
    max_q = tl.minimum(min_q + Q_TILE - 1, nq - 1)
    min_p, max_p = min_q + nk - nq, max_q + nk - nq
    k_lo, k_hi = _clamp_kv(min_p, max_p, nk, wl, wr, CAUSAL, HAS_MODS)

    tot_lo = k_lo // 64
    tot_hi = tl.where(k_hi > k_lo, tl.cdiv(k_hi, 64), tot_lo)
    if IS_SPLIT:
        per = tl.cdiv(tl.maximum(tot_hi - tot_lo, 0), splits)
        n_min = tl.minimum(tot_lo + split_id * per, tot_hi)
        n_max = tl.minimum(n_min + per, tot_hi)
    else:
        n_min, n_max = tot_lo, tot_hi

    need_2x = _need_2x_vscale(
        vs_p, PER_BLK_SC, vd2, nk, n_min * 64, tl.minimum(nk, n_max * 64)
    )
    if (PV_MODE == 0 and need_2x) or (PV_MODE == 1 and not need_2x):
        return

    packed_m = m_blk * BM + tl.arange(0, BM)
    row_idx = packed_m // PG
    q_head = head_pid * PG + packed_m % PG
    row_valid = row_idx < nq
    d_off, tok = tl.arange(0, DC), tl.arange(0, 64)

    q_row = tl.multiple_of(
        (q_start + row_idx).to(tl.int64) * qs0 + q_head.to(tl.int64) * qs1, 16
    )
    qt0 = _load_qt(Q, q_row, d_off, row_valid, QT_COPY, QK_OP_B)
    qt1 = (
        _load_qt(Q, q_row, 128 + d_off, row_valid, QT_COPY, QK_OP_B)
        if HEAD_DIM == 256
        else qt0
    )
    qs_o = bid.to(tl.int64) * qd0 + q_head.to(tl.int64) * qd1
    qs_o = qs_o + (row_idx // 128).to(tl.int64) * qd2
    qs = tl.load(QS + qs_o, mask=row_valid, other=0.0)
    ks_c = _load_bc_sc(ks_p, kd2, nk, PER_BLK_SC)
    vs_c = _load_bc_sc(vs_p, vd2, nk, PER_BLK_SC)
    if HAS_MODS:
        need_nat = (scap > 0.0) | (has_al != 0)
        qs_sc = qs * (ks_c * sm_sc * tl.where(need_nat, 1.0, _LOG2E))
        al_p = ALIBI + bid.to(tl.int64) * al0 + q_head
        slope = tl.load(al_p, mask=row_valid & (has_al != 0), other=0.0)
    else:
        qs_sc = qs * (ks_c * sm_sc * _LOG2E)
        slope = tl.zeros((BM,), tl.float32)
    pos = row_idx + nk - nq

    full_lo, full_hi = _clamp_kv(max_p, min_p, nk, wl, wr, CAUSAL, HAS_MODS)
    f_lo = tl.maximum(n_min, tl.cdiv(full_lo, 64))
    f_hi = tl.minimum(n_max, full_hi // 64)
    if f_hi < f_lo:
        f_lo, f_hi = n_min, n_min

    rmax = tl.full((BM,), -float("inf"), tl.float32)
    rden = tl.zeros((BM,), tl.float32)
    acc0 = tle.gpu.set_layout(tl.zeros((DC, BM), tl.float32), PV_MMA)
    z128 = tl.zeros((128, BM), tl.float32)
    acc1 = tle.gpu.set_layout(z128, PV_MMA) if HEAD_DIM == 256 else acc0
    k_sm0 = tle.gpu.alloc((64, DC), tl.int8, layout=K_SH)
    k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SH) if HEAD_DIM == 256 else k_sm0
    v_sm0 = k_sm0 if HEAD_DIM == 256 else tle.gpu.alloc((64, DC), tl.int8, layout=K_SH)
    p_sm = tle.gpu.alloc((BM, 64), tl.int8, layout=P_SH)
    a_sm = tle.gpu.alloc((1, BM), tl.float32, layout=SC_SH) if USE_SC_SM else p_sm
    s_sm = tle.gpu.alloc((1, BM), tl.float32, layout=SC_SH) if USE_SC_SM else p_sm

    k_base = K + tl.multiple_of(kv_head.to(tl.int64) * kh, 16)
    v_base = V + tl.multiple_of(kv_head.to(tl.int64) * vh, 16)
    ctx = (
        (k_base, v_base),
        (TABLE + bid.to(tl.int64) * tbl_st, k_start, nk, tok, d_off, pg_sz),
        (qt0, qt1, qs_sc, ks_p, vs_p, pos, slope),
        ((kp, kt, vp, vt), kd2, vd2, (wl, wr, scap, has_al)),
    )
    if PV_MODE == 1 or (PV_MODE < 0 and need_2x):
        rmax, rden, acc0, acc1 = _dir_block_loop(
            (n_min, n_max),
            True,
            1,
            ctx,
            k_sm0,
            k_sm1,
            v_sm0,
            p_sm,
            a_sm,
            s_sm,
            (rmax, rden, acc0, acc1),
            DCFG,
            QK_MMA,
            PV_MMA,
            V_LDS,
            PV_SC_LIN,
        )
    if PV_MODE == 0 or (PV_MODE < 0 and not need_2x):
        for ph in tl.static_range(3):
            if ph != 0 or HAS_MODS:
                r0 = n_min if ph == 0 else (f_lo if ph == 1 else f_hi)
                r1 = f_lo if ph == 0 else (f_hi if ph == 1 else n_max)
                rmax, rden, acc0, acc1 = _dir_block_loop(
                    (r0, r1),
                    ph != 1,
                    0,
                    ctx,
                    k_sm0,
                    k_sm1,
                    v_sm0,
                    p_sm,
                    a_sm,
                    s_sm,
                    (rmax, rden, acc0, acc1),
                    DCFG,
                    QK_MMA,
                    PV_MMA,
                    V_LDS,
                    PV_SC_LIN,
                )

    if IS_SPLIT:
        out_sc = tl.full((BM,), vs_c, tl.float32)
        out_base = O + split_id.to(tl.int64) * o_sp_st
    else:
        inv_den = 1.0 / tl.where(rden > 0.0, rden, 1.0)
        out_sc = inv_den * vs_c
        out_base = O

    if USE_SC_SM:
        tle.gpu.metax.barrier_shared()
        s_sm.store(out_sc[None, :])
        tle.gpu.metax.barrier_shared()
        out_sc_pv = tle.gpu.set_layout(s_sm.load(), PV_SC_LIN)
        tle.gpu.metax.barrier_shared()
    else:
        out_sc_pv = out_sc[None, :]

    slot_idx = task_pid * Q_TILE + (tl.arange(0, BM) // PG)
    row_out = slot_idx if IS_SPLIT else (q_start + row_idx)
    o_rows = tl.multiple_of(row_out.to(tl.int64) * os0 + q_head.to(tl.int64) * os1, 8)
    s_arg = (out_sc_pv, out_base, o_rows, row_valid)
    _dir_store_acc(acc0, s_arg, 0, d_off, BM, DC, PV_WM, OUT_SH, IS_SPLIT)
    if HEAD_DIM == 256:
        _dir_store_acc(acc1, s_arg, 128, d_off, BM, 128, PV_WM, OUT_SH, IS_SPLIT)

    if IS_SPLIT:
        l_off = split_id.to(tl.int64) * l_sp_st + q_head.to(tl.int64) * total_q
        tl.store(LSE + l_off + slot_idx, rmax, mask=row_valid)
        tl.store(SplitDen + l_off + slot_idx, rden, mask=row_valid)
    elif write_lse != 0:
        lse = tl.where(rden > 0.0, rmax * _LN2 + tl.log(rden), float("inf"))
        lp = LSE + q_head.to(tl.int64) * total_q + q_start + row_idx
        tl.store(lp, lse, mask=row_valid)


# Split-KV Merge Kernel


@libentry()
@triton.jit(do_not_specialize=_MRG_DNS)
def merge_prefill_splits_kernel(
    Partial,
    SplitMax,
    SplitDen,
    Out,
    LSE,
    CUQ,
    SortedBid,
    DirTileEnd,
    DirReqTiles,
    H,
    B,
    b_steps,
    splits,
    q_tile,
    write_lse,
    total_q,
    dir_slots,
    so,
    ho,
    MCFG: tl.constexpr,
):
    """Merge split-KV partials indexed by direct slot into Out and optional LSE.

    MCFG = (D, SP_PAD, USE_PLAN, CAUSAL).
    """
    D: tl.constexpr = MCFG[0]
    slot = tl.program_id(0)
    head = tl.program_id(1).to(tl.int64)
    task_pid, local_q = slot // q_tile, slot % q_tile
    if MCFG[2] and task_pid >= tl.load(DirTileEnd + B - 1):
        return
    mp_t = (SortedBid, DirTileEnd, DirReqTiles, CUQ)
    _, bid, m_blk, ok = _resolve_task(
        task_pid, mp_t, (B, b_steps), q_tile, MCFG[2], MCFG[3]
    )
    if not ok:
        return
    q_start = tl.load(CUQ + bid)
    nq = tl.load(CUQ + bid + 1) - q_start
    row_idx = m_blk * q_tile + local_q
    if row_idx >= nq:
        return

    slot_i = slot.to(tl.int64)
    out_row = (q_start + row_idx).to(tl.int64)
    sp = tl.arange(0, MCFG[1])
    sp_ok = sp < splits
    stat_st = H.to(tl.int64) * dir_slots.to(tl.int64)
    stat_off = sp.to(tl.int64) * stat_st + head * dir_slots + slot_i
    mx = tl.load(SplitMax + stat_off, mask=sp_ok, other=-float("inf"))
    dn = tl.load(SplitDen + stat_off, mask=sp_ok, other=0.0)
    gmax = tl.max(mx, axis=0)
    safe = tl.where(gmax == -float("inf"), 0.0, gmax)
    gden = tl.sum(dn * tl.where(sp_ok & (dn > 0.0), tl.exp2(mx - safe), 0.0), axis=0)
    inv = 1.0 / tl.where(gden > 0.0, gden, 1.0)

    d = tl.arange(0, D)
    p_st = dir_slots.to(tl.int64) * H * D
    p_base = (slot_i * H + head) * D + d
    acc = tl.zeros((D,), tl.float32)
    for s in tl.range(0, splits, loop_unroll_factor=1):
        s_off = s.to(tl.int64) * stat_st + head * dir_slots + slot_i
        if tl.load(SplitDen + s_off) > 0.0:
            acc += tl.load(Partial + s.to(tl.int64) * p_st + p_base) * tl.exp2(
                tl.load(SplitMax + s_off) - safe
            )
    tl.store(Out + out_row * so + head * ho + d, (acc * inv).to(Out.dtype.element_ty))
    if write_lse != 0:
        tl.store(
            LSE + head * total_q + out_row,
            tl.where(gden > 0.0, gmax * _LN2 + tl.log(gden), float("inf")),
        )


# Policy Selection & Public 27-Argument Entrypoint


def _select_pack_group(gqa: int, bm: int) -> int:
    pg = 1
    while pg * 2 <= min(gqa, 8) and bm % (pg * 2) == 0 and gqa % (pg * 2) == 0:
        pg *= 2
    return pg


def _select_splits(
    ns: int, max_k: int, dslots: int, hq: int, d: int, ctas: int, sms: int, ws_lim: int
) -> int:
    if ns == 1 or dslots <= 0 or ws_lim <= 0:
        return 1
    mblks = max(1, triton.cdiv(max_k, 64))
    cap = max(1, ws_lim // max(dslots * hq * (d + 2) * 4, 1))
    if ns > 1:
        return min(ns, mblks, cap)
    if ctas >= sms or max_k < 2048 or cap < 2:
        return 1
    ma = 32 if (ctas <= 16 and max_k >= 8192) else 16
    return min(max(1, triton.cdiv(sms * 2, max(ctas, 1))), ma, mblks, cap)


def _compute_vt_blks(
    d: int,
    hkv: int,
    b: int,
    tq: int,
    mq: int,
    mk: int,
    cap: float,
    al: bool,
    ns: int,
    hq: int,
) -> tuple[int, int]:
    ok_d = d in (128, 256) and tq >= _PACK_MIN_Q and mq >= _PACK_MIN_Q
    if not ok_d or cap > 0.0 or al or ns > 1:
        return 0, 0
    if b == 1 and d == 128 and tq < 1024:
        return 0, 0
    if b > 1 and d == 256 and mq <= 1536 and mk <= 2048 and hq <= 8:
        return 0, 0
    cblks = (MAX_WORKSPACE_BYTES - 1024 * 1024) // (hkv * d * 128)
    oblks = max(1, triton.cdiv(mk, 64))
    if cblks < oblks:
        return 0, 0
    max_reqs = 1 if b == 1 else min(b, tq // _PACK_MIN_Q)
    return min(max_reqs * oblks, cblks), max_reqs


def _alloc_ws(
    dev: torch.device, cfg: tuple[bool, int, int, int, int, int, int, int]
) -> tuple[int, int, Optional[tuple[torch.Tensor, ...]]]:
    use_plan, batch, vt_blks, hkv, dim, splits, dslots, hq = cfg
    p_sp = [((batch,), torch.int32)] * 7 if use_plan else []
    v_sp = (
        [((hkv, vt_blks, 64, dim), torch.int8), ((hkv, vt_blks, dim, 64), torch.int8)]
        if vt_blks > 0
        else []
    )
    s0 = ((splits, dslots, hq, dim), torch.float32)
    s1 = ((splits, hq, dslots), torch.float32)
    s_sp = [s0, s1, s1] if splits > 1 else []
    specs = tuple(p_sp + v_sp + s_sp)
    if not specs:
        return vt_blks, splits, ()
    views = alloc_workspace_views(dev, specs)
    if views is not None:
        return vt_blks, splits, views
    if vt_blks > 0 and splits > 1:
        views = alloc_workspace_views(dev, tuple(p_sp + v_sp))
        if views is not None:
            return vt_blks, 1, views
    return (0, 1, alloc_workspace_views(dev, tuple(p_sp))) if p_sp else (0, 1, ())


def launch_int8_tle_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: Optional[torch.Tensor],
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: Optional[torch.Tensor],
    seqused_k: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    q_descale: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    alibi_slopes: Optional[torch.Tensor],
    batch: int,
    total_q: int,
    num_heads: int,
    num_heads_k: int,
    head_dim: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    window_left: int,
    window_right: int,
    softcap: float,
    return_softmax_lse: bool,
    num_splits: int,
) -> bool:
    """Launch pure FlagTree CommonIR TLE INT8 prefill/mixed attention on MetaX C550."""
    d, b, tq, hq, hkv = head_dim, batch, total_q, num_heads, num_heads_k
    mq, mk, al = max_seqlen_q, max_seqlen_k, alibi_slopes is not None
    if d not in (64, 128, 256) or b > 1024:
        return False
    dev_idx = device_index_of(q)
    ok_dev, num_sms, use_iglp = _dev_caps(dev_idx)
    if not ok_dev:
        return False
    q_sp, k_sp = _aligned_byte_span(q, 1), _aligned_byte_span(k, 1)
    v_sp, o_sp_b = _aligned_byte_span(v, 1), _aligned_byte_span(out, out.element_size())
    if (q_sp | k_sp | v_sp | o_sp_b) < 0:
        return False

    paged = block_table is not None
    page_size = k.shape[1] if paged else 0
    kv_mode = (page_size if page_size in (16, 32) else 0) if paged else -1
    gqa = hq // hkv

    est_128 = triton.cdiv(tq * gqa, 128) * (hq // gqa)
    vt_bm = 128 if (d == 128 and est_128 >= 2 * num_sms) else 64
    vt_pg = _select_pack_group(gqa, vt_bm)
    dir_bm, dir_pg = 64, _select_pack_group(gqa, 64)
    use_plan, dir_qt = b > 1, 64 // dir_pg
    vt_blks, max_vt_reqs = _compute_vt_blks(
        d, hkv, b, tq, mq, mk, softcap, al, num_splits, hq
    )
    oblks = max(1, triton.cdiv(mk, 64))
    vt_all_fit = vt_blks > 0 and vt_blks >= max_vt_reqs * oblks
    if vt_all_fit:
        k_dir = min(b, max(0, (b * mq - tq) // (mq - (_PACK_MIN_Q - 1))))
        dmq = min(tq, k_dir * (_PACK_MIN_Q - 1))
        dir_tasks = (dmq // dir_qt) + k_dir if dmq > 0 else 0
    else:
        dir_tasks = (tq // dir_qt) + b if use_plan else triton.cdiv(tq, dir_qt)

    dir_slots = dir_tasks * dir_qt
    rem_ws = MAX_WORKSPACE_BYTES - vt_blks * hkv * d * 128 - 256 * 1024
    dir_ctas = dir_tasks * (hq // dir_pg)
    splits = _select_splits(num_splits, mk, dir_slots, hq, d, dir_ctas, num_sms, rem_ws)
    vt_blks, splits, ws = _alloc_ws(
        q.device, (use_plan, b, vt_blks, hkv, d, splits, dir_slots, hq)
    )
    if ws is None:
        return False
    if vt_blks == 0 and dir_tasks == 0:
        dir_tasks = (tq // dir_qt) + b if use_plan else triton.cdiv(tq, dir_qt)
        dir_slots = dir_tasks * dir_qt

    stream = _stream_ptr(dev_idx)
    allow_fast = fast_launch_allowed()

    def _go(kern, k, gx, gy, gz, a, kw):
        _fast_launch(kern, k, gx, gy, gz, stream, a, kw, allow_fast)

    cuk = cu_seqlens_k if cu_seqlens_k is not None else cu_seqlens_q
    used = seqused_k if seqused_k is not None else cu_seqlens_q
    tbl = block_table if block_table is not None else cu_seqlens_q
    qs, ks, vs = q_descale, k_descale, v_descale
    s_t = (cu_seqlens_q, cuk, used, tbl, qs, ks, vs)
    tbl_st = tbl.stride(0) if paged else 0
    sm_sc, wl, wr = float(softmax_scale), int(window_left), int(window_right)
    scap = float(softcap)
    has_win, has_mods = (wl >= 0 or wr >= 0), (wl >= 0 or wr >= 0 or scap > 0.0 or al)
    w_lse, i_paged, i_al = int(return_softmax_lse), int(paged), int(al)
    lse_arg = lse if lse is not None else qs
    alibi_arg = alibi_slopes if alibi_slopes is not None else qs

    p_or = cu_seqlens_q.data_ptr() | cuk.data_ptr() | used.data_ptr() | tbl.data_ptr()
    p_or |= qs.data_ptr() | ks.data_ptr() | vs.data_ptr()
    p_or |= lse_arg.data_ptr() | alibi_arg.data_ptr()
    all_al16 = (p_or & 15) == 0
    dt0 = (q.dtype, k.dtype, v.dtype, out.dtype, cu_seqlens_q.dtype, cuk.dtype)
    dt_k = (*dt0, used.dtype, tbl.dtype, qs.dtype, ks.dtype, vs.dtype)
    q_s0, q_s1 = q.stride(0), q.stride(1)
    kt, kh, kp = k.stride(-3), k.stride(-2), (k.stride(0) if paged else 0)
    vt_s, vh, vp = v.stride(-3), v.stride(-2), (v.stride(0) if paged else 0)
    os0, os1 = out.stride(-3), out.stride(-2)
    qd0, qd1, qd2 = _ds3(qs)
    kd0, kd1, kd2 = _ds3(ks)
    vd0, vd1, vd2 = _ds3(vs)
    al0 = alibi_slopes.stride(0) if (al and alibi_slopes.ndim == 2) else 0
    per_blk = kd2 != 0 or vd2 != 0
    same_kv = kt == vt_s and kh == vh and (not paged or kp == vp)
    i32_kv = k_sp < 0x80000000 and v_sp < 0x80000000
    tbl_big = paged and tbl.numel() * 4 > _FOUR_GIB
    pk_sc = "noaddropt" if (k_sp > _FOUR_GIB or v_sp > _FOUR_GIB or tbl_big) else ""
    vt_sc = "noaddropt" if (q_sp > _FOUR_GIB or o_sp_b > _FOUR_GIB) else ""
    dir_sc = "noaddropt" if (pk_sc or vt_sc) else ""
    st_or = b | tq | page_size | tbl_st | vt_blks | dir_slots | q_s0 | q_s1 | os0 | os1
    st_or |= kt | kh | kp | vt_s | vh | vp | qd0 | qd1 | qd2
    st_or |= kd0 | kd1 | kd2 | vd0 | vd1 | vd2 | al0
    all_i32 = 0 <= st_or <= 0x7FFFFFFF and abs(wl) < 0x80000000 and abs(wr) < 0x80000000

    idx = 0
    if use_plan:
        plan_t, idx = ws[0:7], 7
        b_pad = 32 if b <= 32 else (128 if b <= 128 else 1024)
        pcfg = (b_pad, paged)
        p_rt = (b, vt_bm // vt_pg, dir_qt, _PACK_MIN_Q, max(vt_blks, 1))
        p_a = (*s_t[:3], *plan_t, *p_rt, int(vt_blks > 0), pcfg)
        p_am = -1 if all_al16 else _align_bits(s_t[:3])
        p_k = ("plan", dev_idx, dt_k[4:7], p_am, pcfg)
        p_kw = _PLAN_KW[4 if b_pad >= 128 else 1]
        _go(build_prefill_plan_kernel, p_k, 1, 1, 1, p_a, p_kw)
    else:
        plan_t = (cu_seqlens_q,) * 7
    s_bid, vt_te, vt_rt, vt_ks, vt_ke, dir_te, dir_rt = plan_t
    b_steps = max(1, (b - 1).bit_length())

    if vt_blks > 0:
        kc, vt, idx = ws[idx], ws[idx + 1], idx + 2
        kcfg = (d, kv_mode, use_plan)
        pk_t = (k, v, kc, vt, *s_t[1:4])
        pk_r = (s_bid, vt_ks, vt_ke, b, b_steps, page_size, tbl_st, vt_blks)
        pk_a = (*pk_t, *pk_r, kt, kh, kp, vt_s, vh, vp, kcfg)
        pk_am = -1 if all_al16 else _align_bits(pk_t)
        pk_i64 = 0 if all_i32 else _i64_bits(pk_a)
        pk_k = ("pk", dev_idx, dt_k[1:3], dt_k[5:8], pk_am, pk_i64, kcfg, pk_sc)
        _go(pack_kv_t_kernel, pk_k, vt_blks, hkv, d // 64, pk_a, _PK_KW[pk_sc])
        vt_qt = vt_bm // vt_pg
        vt_tasks = (tq // vt_qt) + max_vt_reqs if use_plan else triton.cdiv(tq, vt_qt)
        vt_lays = _get_vt_layouts(vt_bm, 4)
        vt_ten = (q, kc, vt, out, lse_arg, *s_t[:3], *s_t[4:])
        vr0 = (s_bid, vt_te, vt_rt, vt_ks, b, b_steps, gqa, i_paged, sm_sc, wl, wr)
        vr1 = (tq, vt_blks, q_s0, q_s1, os0, os1, qd0, qd1, qd2, kd0, kd1, kd2)
        vt_rt_a = (*vr0, *vr1, vd0, vd1, vd2)
        vt_am = -1 if all_al16 else _align_bits(vt_ten)
        vt_i64 = 0 if all_i32 else _i64_bits(vt_rt_a)
        v0 = (vt_pg, vt_bm, use_plan, use_iglp, vt_bm == 128)
        vc0 = (*v0, d, causal, has_win, per_blk)
        gx_v = hq // vt_pg
        for pv_m in (0, 1):
            vcfg = (*vc0, pv_m, return_softmax_lse)
            vk = ("vt", dev_idx, dt_k, lse_arg.dtype, vt_am, vt_i64, vcfg, vt_sc)
            va = (*vt_ten, *vt_rt_a, vcfg, *vt_lays)
            _go(int8_vt_prefill_kernel, vk, gx_v, vt_tasks, 1, va, _CP_KW[vt_sc])
        if dir_tasks == 0:
            return True

    if splits > 1:
        part_o, sp_max, sp_den = ws[idx], ws[idx + 1], ws[idx + 2]
        k_out, k_lse, stat_q = part_o, sp_max, dir_slots
        o_sp, l_sp = part_o.stride(0), sp_max.stride(0)
        dos0, dos1 = part_o.stride(-3), part_o.stride(-2)
    else:
        part_o, sp_max, sp_den = None, None, lse_arg
        k_out, k_lse, o_sp, l_sp, stat_q = out, lse_arg, 0, 0, tq
        dos0, dos1 = os0, os1

    d_chunk = 128 if d == 256 else d
    pv_wm = 2 if d_chunk == 128 else 1
    dlays = _get_direct_layouts(d_chunk, dir_bm, pv_wm)
    d_ten = (q, k, v, k_out, k_lse, sp_den, *s_t, alibi_arg)
    dr0 = (s_bid, dir_te, dir_rt, b, b_steps, gqa, page_size, splits, w_lse, i_al)
    dr1 = (sm_sc, wl, wr, scap, tbl_st, stat_q, o_sp, l_sp, q_s0, q_s1, kt, kh, kp)
    dr2 = (vt_s, vh, vp, dos0, dos1, qd0, qd1, qd2, kd0, kd1, kd2, vd0, vd1, vd2, al0)
    d_rt_a = (*dr0, *dr1, *dr2)
    g_dir = (
        (dir_tasks, splits, hq // dir_pg)
        if splits > 1
        else (hq // dir_pg, dir_tasks, 1)
    )
    dgx, dgy, dgz = g_dir
    d_am = -1 if all_al16 else _align_bits(d_ten)
    d_i32 = all_i32 and (0 <= (o_sp | l_sp | dos0 | dos1) <= 0x7FFFFFFF)
    d_i64 = 0 if d_i32 else _i64_bits(d_rt_a)
    d0 = (dir_pg, d, dir_bm, kv_mode, splits > 1, use_plan, causal, has_mods)
    d1 = (use_iglp, pv_wm, i32_kv, same_kv, per_blk)
    dk0 = ("dir", dev_idx, dt_k, k_lse.dtype, alibi_arg.dtype, d_am, d_i64)
    for pv_m in (0, 1) if (d == 256 and mk > 2048) else (-1,):
        dcfg = (*d0, *d1, pv_m)
        dk = (*dk0, dcfg, dir_sc)
        da = (*d_ten, *d_rt_a, dcfg, *dlays)
        _go(int8_direct_prefill_kernel, dk, dgx, dgy, dgz, da, _CP_KW[dir_sc])

    if splits > 1:
        sp_pad = triton.next_power_of_2(splits)
        mcfg = (d, sp_pad, use_plan, causal)
        m_lse = lse if lse is not None else sp_max
        m_t = (part_o, sp_max, sp_den, out, m_lse, cu_seqlens_q, s_bid, dir_te, dir_rt)
        mr = (hq, b, b_steps, splits, dir_qt, w_lse, tq, dir_slots, os0, os1)
        m_a = (*m_t, *mr, mcfg)
        m_am = -1 if all_al16 else _align_bits(m_t)
        m_i64 = 0 if all_i32 else _i64_bits(mr)
        mk_k = ("mrg", dev_idx, out.dtype, m_lse.dtype, dt_k[4], m_am, m_i64, mcfg)
        _go(merge_prefill_splits_kernel, mk_k, dir_slots, hq, 1, m_a, _MRG_KW)
    return True
