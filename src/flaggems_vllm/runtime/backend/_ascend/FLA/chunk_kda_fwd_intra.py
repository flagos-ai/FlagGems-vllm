# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Ascend 910B MIX KDA intra: explicit AIC/AIV score and inverse pipeline."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.index import prepare_chunk_indices
from flaggems_vllm.ops.FLA.triton_ops_helper import exp2
from flaggems_vllm.runtime.backend._ascend import IS_ASCEND_910_TRITON_35
from flaggems_vllm.utils.kda_intra import portable_kda_intra, validate_kda_intra

try:
    import triton.language.extra.cann.extension as al
except ImportError:
    al = None

logger = logging.getLogger(__name__)

# MIX uses the CANN extension directly, not triton.experimental.tle.
_HAS_MIX = (
    al is not None
    and all(
        hasattr(al, name)
        for name in (
            "scope",
            "sub_vec_id",
            "sub_vec_num",
            "extract_slice",
            "sync_block_set",
            "sync_block_wait",
            "PIPE",
        )
    )
    and all(hasattr(al.PIPE, pipe) for pipe in ("PIPE_MTE2", "PIPE_MTE3", "PIPE_FIX"))
)
_MAX_PROGRAMS = 4096
_PACK_BUDGET = 512 * 1024**2


@triton.jit
def _check_gate_range(G, Bad, START, WIDTH: tl.constexpr, COLS: tl.constexpr):
    """Contiguous per-row bursts with a broadcast chunk anchor."""
    group = START + tl.program_id(0).to(tl.int64)
    panels = tl.cdiv(WIDTH, COLS)
    chunk = group // (panels * 4)
    row_tile = group // panels % 4
    col = group % panels * COLS + tl.arange(0, COLS)
    row = row_tile * 16 + tl.arange(0, 16)
    base = chunk * 64 * WIDTH
    anchor = tl.load(G + base + col, col < WIDTH, 0.0)
    g = tl.load(
        G + base + row[:, None] * WIDTH + col[None, :], col[None, :] < WIDTH, 0.0
    )
    invalid = (col[None, :] < WIDTH) & ~(tl.abs(g - anchor[None, :]) <= 32.0)
    tl.store(Bad + group, tl.max(tl.reshape(invalid.to(tl.int32), (16 * COLS,)), 0))


@triton.jit
def _check_qk_range(Q, K, Bad, START, BLOCK: tl.constexpr):
    i = (START + tl.program_id(0).to(tl.int64)) * BLOCK + tl.arange(0, BLOCK)
    q = tl.load(Q + i).to(tl.float32)
    k = tl.load(K + i).to(tl.float32)
    invalid = ~((tl.abs(q) <= 2.0) & (tl.abs(k) <= 2.0))
    tl.store(Bad + START + tl.program_id(0), tl.max(invalid.to(tl.int32), 0))


@triton.jit
def _check_beta_range(Beta, Bad, N, START, BLOCK: tl.constexpr):
    i = (START + tl.program_id(0).to(tl.int64)) * BLOCK + tl.arange(0, BLOCK)
    beta = tl.load(Beta + i, i < N, 0.0)
    invalid = (i < N) & ~(tl.abs(beta) <= 1.0)
    tl.store(Bad + START + tl.program_id(0), tl.max(invalid.to(tl.int32), 0))


@triton.jit
def _chunk_bounds(CU, CI, chunk, T, BT: tl.constexpr, VARLEN: tl.constexpr):
    if VARLEN:
        seq = tl.load(CI + chunk * 2).to(tl.int64)
        part = tl.load(CI + chunk * 2 + 1).to(tl.int64)
        begin = tl.load(CU + seq).to(tl.int64) + part * BT
        end = tl.load(CU + seq + 1).to(tl.int64)
    else:
        nt = tl.cdiv(T, BT)
        batch = chunk // nt
        begin = batch * T + (chunk % nt) * BT
        end = (batch + 1) * T
    return begin, tl.minimum(BT, end - begin)


@triton.jit
def _pack_intra(
    Q,
    K,
    G,
    Beta,
    PQ,
    PK,
    PG,
    PB,
    CU,
    CI,
    T,
    START,
    H: tl.constexpr,
    HV: tl.constexpr,
    DK: tl.constexpr,
    KD: tl.constexpr,
    BT: tl.constexpr,
    VARLEN: tl.constexpr,
):
    pid = START + tl.program_id(0).to(tl.int64)
    group = pid // 2
    chunk = group // HV
    head = group % HV
    begin, size = _chunk_bounds(CU, CI, chunk, T, BT, VARLEN)
    row = pid % 2 * 32 + tl.arange(0, 32)
    d = tl.arange(0, KD)
    active = (row[:, None] < size) & (d[None, :] < DK)
    qoff = ((begin + row[:, None]) * H + head // (HV // H)) * DK + d[None, :]
    goff = ((begin + row[:, None]) * HV + head) * DK + d[None, :]
    q = tl.load(Q + qoff, active, 0.0)
    k = tl.load(K + qoff, active, 0.0)
    g = tl.load(G + goff, active, 0.0)
    # Padding follows the last cumulative gate, avoiding a spurious exponent
    # jump across the padded half. Padded Q/K and beta are exactly zero.
    tail = tl.load(
        G + ((begin + size - 1) * HV + head) * DK + d, (size > 0) & (d < DK), 0.0
    )
    g = tl.where(row[:, None] < size, g, tail[None, :])
    beta = tl.load(Beta + (begin + row) * HV + head, row < size, 0.0)
    packed = ((chunk * 64 + row[:, None]) * HV + head) * KD + d[None, :]
    tl.store(PQ + packed, q)
    tl.store(PK + packed, k)
    tl.store(PG + packed, g)
    tl.store(PB + (chunk * 64 + row) * HV + head, beta)


@triton.jit
def _unpack_intra(
    PA,
    PI,
    Aqk,
    Inv,
    CU,
    CI,
    T,
    START,
    HV: tl.constexpr,
    BT: tl.constexpr,
    VARLEN: tl.constexpr,
):
    group = START + tl.program_id(0).to(tl.int64)
    chunk = group // HV
    head = group % HV
    begin, size = _chunk_bounds(CU, CI, chunk, T, BT, VARLEN)
    row = tl.arange(0, BT)
    col = tl.arange(0, BT)
    packed = ((chunk * 64 + row[:, None]) * HV + head) * 64 + col[None, :]
    out = ((begin + row[:, None]) * HV + head) * BT + col[None, :]
    tl.store(Aqk + out, tl.load(PA + packed), row[:, None] < size)
    tl.store(Inv + out, tl.load(PI + packed), row[:, None] < size)


@triton.jit
def _prepare_diag(
    Q,
    K,
    G,
    dst,
    qbase,
    gbase,
    sub,
    H: tl.constexpr,
    HV: tl.constexpr,
    KD: tl.constexpr,
    BK: tl.constexpr,
):
    local = tl.arange(0, 32)
    row = sub * 32 + local
    lane = tl.arange(0, BK)
    for feature in range(0, KD, BK):
        d = feature + lane
        qoff = row[:, None] * (H * KD) + d[None, :]
        goff = row[:, None] * (HV * KD) + d[None, :]
        g = tl.load(G + gbase + goff)
        anchor = tl.load(G + gbase + (sub * 32 + 16) * (HV * KD) + d)
        delta = g - anchor[None, :]
        gain = exp2(delta)
        q = tl.load(Q + qbase + qoff).to(tl.float32)
        k = tl.load(K + qbase + qoff).to(tl.float32)
        panel = dst + feature * (3 * 32)
        addr = local[:, None] * BK + lane[None, :]
        tl.store(panel + addr, (q * gain).to(tl.bfloat16))
        tl.store(panel + 32 * BK + addr, (k * gain).to(tl.bfloat16))
        tl.store(panel + 64 * BK + addr, (k * exp2(-delta)).to(tl.bfloat16))


@triton.jit
def _prepare_inter(
    Q,
    K,
    G,
    dst,
    qbase,
    gbase,
    sub,
    H: tl.constexpr,
    HV: tl.constexpr,
    KD: tl.constexpr,
    BK: tl.constexpr,
):
    row = sub * 16 + tl.arange(0, 16)
    lane = tl.arange(0, BK)
    for feature in range(0, KD, BK):
        d = feature + lane
        qoff0 = row[:, None] * (H * KD) + d[None, :]
        qoff1 = qoff0 + 32 * H * KD
        goff0 = row[:, None] * (HV * KD) + d[None, :]
        goff1 = goff0 + 32 * HV * KD
        anchor = tl.load(G + gbase + 32 * HV * KD + d)
        g0 = tl.load(G + gbase + goff0)
        g1 = tl.load(G + gbase + goff1)
        gain = exp2(g1 - anchor[None, :])
        q1 = tl.load(Q + qbase + qoff1).to(tl.float32)
        k1 = tl.load(K + qbase + qoff1).to(tl.float32)
        k0 = tl.load(K + qbase + qoff0).to(tl.float32)
        panel = dst + feature * (3 * 32)
        addr = row[:, None] * BK + lane[None, :]
        tl.store(panel + addr, q1 * gain)
        tl.store(panel + 32 * BK + addr, k1 * gain)
        tl.store(panel + 64 * BK + addr, k0 * exp2(anchor[None, :] - g0))


@triton.jit
def _score_dot(src, dst, BK: tl.constexpr, KD: tl.constexpr):
    lane = tl.arange(0, BK)
    lhs_off = tl.arange(0, 64)[:, None] * BK + lane[None, :]
    rhs_off = tl.arange(0, 32)[:, None] * BK + lane[None, :]
    acc = tl.zeros((64, 32), tl.float32)
    for feature in range(0, KD, BK):
        panel = src + feature * (3 * 32)
        lhs = tl.load(panel + lhs_off)
        rhs = tl.load(panel + 64 * BK + rhs_off)
        acc = tl.dot(lhs, tl.trans(rhs), acc, allow_tf32=False)
    out = tl.arange(0, 64)[:, None] * 32 + tl.arange(0, 32)[None, :]
    tl.store(dst + out, acc)


@triton.jit
def _solve32(raw, lane):
    row = lane[:, None]
    col = lane[None, :]
    raw_t = tl.where(row < col, tl.trans(raw), 0.0)
    eye = (row == col).to(tl.float32)
    inv = eye
    for pivot_id in range(0, 31):
        coeff = al.extract_slice(raw_t, (pivot_id, 0), (1, 32), (1, 1))
        pivot = al.extract_slice(inv, (pivot_id, 0), (1, 32), (1, 1))
        if IS_ASCEND_910_TRITON_35:
            tl.compile_hint(coeff, "disable_bubble_up")
            tl.compile_hint(pivot, "disable_bubble_up")
        inv = inv - tl.reshape(coeff, (32, 1)) * pivot
    return tl.where(row > col, inv, eye)


@triton.jit
def _run_vector(
    Q,
    K,
    G,
    Beta,
    Aqk,
    Inv,
    scale,
    diag,
    cross,
    result,
    chunk,
    head,
    H: tl.constexpr,
    HV: tl.constexpr,
    KD: tl.constexpr,
    DIAG_BK: tl.constexpr,
    CROSS_BK: tl.constexpr,
):
    tl.static_assert(al.sub_vec_num() == 2)
    sub = al.sub_vec_id()
    token = chunk.to(tl.int64) * 64 * HV + head
    qbase = (chunk.to(tl.int64) * 64 * H + head // (HV // H)) * KD
    gbase = token * KD
    _prepare_diag(
        Q, K, G, diag + sub * 3 * 32 * KD, qbase, gbase, sub, H, HV, KD, DIAG_BK
    )
    al.sync_block_set("vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)
    _prepare_inter(Q, K, G, cross, qbase, gbase, sub, H, HV, KD, CROSS_BK)
    al.sync_block_set("vector", "cube", 2, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)
    al.sync_block_wait("cube", "vector", 1, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)

    lane = tl.arange(0, 32)
    off = lane[:, None] * 32 + lane[None, :]
    scores = result + sub * 2 * 1024 + off
    row_head = token + (sub * 32 + lane) * HV
    diag_dst = row_head[:, None] * 64 + sub * 32 + lane[None, :]
    beta = tl.load(Beta + row_head)
    kk = tl.load(scores + 1024)
    raw = tl.where(lane[:, None] > lane[None, :], kk * beta[:, None], 0.0)
    d = _solve32(raw, lane)
    merge_dst = result + (6 + sub) * 1024 + off
    if sub == 1:
        tl.store(merge_dst, d * beta[None, :])
    else:
        tl.store(merge_dst, d)
    # F4 guards the diagonal tiles alone. Score slots remain live for stores.
    al.sync_block_set("vector", "cube", 4, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)
    aq = tl.load(scores)
    aq = tl.where(lane[:, None] >= lane[None, :], aq * scale, 0.0)
    tl.store(Aqk + diag_dst, aq.to(tl.bfloat16))
    tl.store(Inv + diag_dst, tl.where(sub == 0, d, d + 0.0).to(tl.bfloat16))

    al.sync_block_wait("cube", "vector", 3, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
    row = sub * 16 + tl.arange(0, 16)
    col = tl.arange(0, 32)
    off10 = row[:, None] * 32 + col[None, :]
    bottom = token + (32 + row) * HV
    dst10 = bottom[:, None] * 64 + col[None, :]
    aq10 = tl.load(result + 4 * 1024 + off10)
    tl.store(Aqk + dst10, (aq10 * scale).to(tl.bfloat16))
    upper_right = (token + row[:, None] * HV) * 64 + 32 + col[None, :]
    zero = tl.zeros((16, 32), tl.bfloat16)
    tl.store(Aqk + upper_right, zero)
    tl.store(Inv + upper_right, zero)
    al.sync_block_wait("cube", "vector", 5, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
    product = tl.load(result + 9 * 1024 + off10)
    tl.store(Inv + dst10, (0.0 - product).to(tl.bfloat16))


@triton.jit
def _run_cube(
    diag, cross, result, DIAG_BK: tl.constexpr, CROSS_BK: tl.constexpr, KD: tl.constexpr
):
    al.sync_block_wait("vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)
    _score_dot(diag, result, DIAG_BK, KD)
    _score_dot(diag + 3 * 32 * KD, result + 2 * 1024, DIAG_BK, KD)
    al.sync_block_set("cube", "vector", 1, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
    al.sync_block_wait("vector", "cube", 2, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)
    _score_dot(cross, result + 4 * 1024, CROSS_BK, KD)
    al.sync_block_set("cube", "vector", 3, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
    lane = tl.arange(0, 32)
    off = lane[:, None] * 32 + lane[None, :]
    al.sync_block_wait("vector", "cube", 4, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)
    d1 = tl.load(result + 7 * 1024 + off)
    r10 = tl.load(result + 5 * 1024 + off)
    tmp = result + 8 * 1024 + off
    tl.store(tmp, tl.dot(d1, r10, allow_tf32=False))
    # Explicit GM relay retains same-core FIX -> MTE2 dependency.
    t_gm = tl.load(tmp)
    d0 = tl.load(result + 6 * 1024 + off)
    tl.store(result + 9 * 1024 + off, tl.dot(t_gm, d0, allow_tf32=False))
    al.sync_block_set("cube", "vector", 5, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)


@triton.jit(do_not_specialize=["start"])
def _kda_f4_mix(
    Q,
    K,
    G,
    Beta,
    Aqk,
    Inv,
    scale,
    DiagWS,
    CrossWS,
    ResultWS,
    start,
    H: tl.constexpr,
    HV: tl.constexpr,
    KD: tl.constexpr,
    DIAG_BK: tl.constexpr,
    CROSS_BK: tl.constexpr,
):
    pid = tl.program_id(0)
    group = start + pid
    chunk = group // HV
    head = group % HV
    diag = DiagWS + pid.to(tl.int64) * 6 * 32 * KD
    cross = CrossWS + pid.to(tl.int64) * 3 * 32 * KD
    result = ResultWS + pid.to(tl.int64) * 10 * 1024
    with al.scope(core_mode="vector"):
        _run_vector(
            Q,
            K,
            G,
            Beta,
            Aqk,
            Inv,
            scale,
            diag,
            cross,
            result,
            chunk,
            head,
            H,
            HV,
            KD,
            DIAG_BK,
            CROSS_BK,
        )
    with al.scope(core_mode="cube"):
        _run_cube(diag, cross, result, DIAG_BK, CROSS_BK, KD)


def _can_mix(q, gk, beta, cu_seqlens, chunk_indices, chunk_size):
    _, t, _, kd = q.shape
    if not (
        _HAS_MIX
        and q.device.type == "npu"
        and t > 0
        and torch.npu.get_device_name(q.device).startswith("Ascend910B")
        and chunk_size in (32, 64)
        and 0 < kd <= 256
        and q.dtype == torch.bfloat16
        and gk.dtype == beta.dtype == torch.float32
    ):
        return False
    # The numerical range guard reads one scalar on the host. Graph capture
    # uses the regular Triton composition, which needs no such guard.
    if getattr(torch.npu, "is_current_stream_capturing", lambda: True)():
        return False
    return True


def _can_use_direct(q, cu_seqlens, chunk_indices, chunk_size):
    _, t, _, kd = q.shape
    if chunk_size != 64 or t % 64 or kd not in (64, 128, 256):
        return False
    if cu_seqlens is not None:
        offsets = cu_seqlens.tolist()
        if (
            offsets[0] != 0
            or offsets[-1] != t
            or any(a > z or a % 64 or z % 64 for a, z in zip(offsets, offsets[1:]))
        ):
            return False
        if chunk_indices is not None:
            expected = [
                [i, c]
                for i, (a, z) in enumerate(zip(offsets, offsets[1:]))
                for c in range((z - a) // 64)
            ]
            if chunk_indices.tolist() != expected:
                return False
    return True


def _range_ok(q, k, gk, beta):
    b, t, _, kd = q.shape
    hv = gk.shape[2]
    width = hv * kd
    cols = min(triton.next_power_of_2(width), 256)
    tiles = b * (t // 64) * 4 * triton.cdiv(width, cols)
    gate_flags = torch.empty((tiles,), device=q.device, dtype=torch.int32)
    for start in range(0, tiles, 32768):
        _check_gate_range[(min(32768, tiles - start),)](
            gk,
            gate_flags,
            start,
            width,
            cols,
            num_warps=4,
            num_stages=1,
            multibuffer=False,
        )
    # Q/K passed here are complete 64-row chunks and padded feature dimensions.
    # All 1024-element blocks therefore have a fully valid, contiguous load.
    block = 1024
    assert q.numel() % block == 0
    tiles = q.numel() // block
    qk_flags = torch.empty((tiles,), device=q.device, dtype=torch.int32)
    for start in range(0, tiles, 32768):
        _check_qk_range[(min(32768, tiles - start),)](
            q,
            k,
            qk_flags,
            start,
            block,
            num_warps=4,
            num_stages=1,
            multibuffer=False,
        )
    block = 256
    tiles = triton.cdiv(beta.numel(), block)
    beta_flags = torch.empty((tiles,), device=q.device, dtype=torch.int32)
    for start in range(0, tiles, 32768):
        _check_beta_range[(min(32768, tiles - start),)](
            beta,
            beta_flags,
            beta.numel(),
            start,
            block,
            num_warps=4,
            num_stages=1,
            multibuffer=False,
        )
    # Each tile owns a distinct flag. Avoid global atomics and read only the
    # compact validity metadata after the guard launches complete.
    torch.npu.current_stream(q.device).synchronize()
    return not any(
        any(flags.cpu().tolist()) for flags in (gate_flags, qk_flags, beta_flags)
    )


def _mix_intra(q, k, gk, beta, scale):
    b, t, h, kd = q.shape
    hv = gk.shape[2]
    groups = b * (t // 64) * hv
    # Measured specialization on 910B: diagonal BK256 for K256; cross BK128.
    diag_bk, cross_bk = kd, min(kd, 128)
    aqk = torch.empty((b, t, hv, 64), device=q.device, dtype=q.dtype)
    inv = torch.empty_like(aqk)
    n = min(groups, _MAX_PROGRAMS)
    diag = torch.empty((n, 6 * 32 * kd), device=q.device, dtype=q.dtype)
    cross = torch.empty((n, 3 * 32 * kd), device=q.device, dtype=torch.float32)
    result = torch.empty((n, 10 * 1024), device=q.device, dtype=torch.float32)
    for start in range(0, groups, n):
        _kda_f4_mix[(min(n, groups - start),)](
            q,
            k,
            gk,
            beta,
            aqk,
            inv,
            scale,
            diag,
            cross,
            result,
            start,
            h,
            hv,
            kd,
            diag_bk,
            cross_bk,
            num_warps=4,
            num_stages=1,
            multibuffer=False,
            enable_auto_bind_sub_block=False,
            enable_hivm_auto_cv_balance=False,
            disable_auto_inject_block_sync=True,
            disable_auto_cv_work_space_manage=True,
        )
    return aqk, inv


def _packed_mix_intra(q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices):
    b, t, h, dk = q.shape
    hv = gk.shape[2]
    kd = max(64, triton.next_power_of_2(dk))
    if cu_seqlens is None:
        chunks = b * triton.cdiv(t, chunk_size)
    else:
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        chunks = chunk_indices.shape[0]
    if chunks == 0 or chunks * 64 * hv * (kd * 8 + 4 + 256) > _PACK_BUDGET:
        return None
    shape = (1, chunks * 64, hv, kd)
    pq = torch.empty(shape, dtype=q.dtype, device=q.device)
    pk = torch.empty_like(pq)
    pg = torch.empty(shape, dtype=gk.dtype, device=q.device)
    pb = torch.empty(shape[:-1], dtype=beta.dtype, device=q.device)
    groups = chunks * hv
    for start in range(0, groups * 2, _MAX_PROGRAMS):
        _pack_intra[(min(_MAX_PROGRAMS, groups * 2 - start),)](
            q,
            k,
            gk,
            beta,
            pq,
            pk,
            pg,
            pb,
            cu_seqlens,
            chunk_indices,
            t,
            start,
            h,
            hv,
            dk,
            kd,
            chunk_size,
            cu_seqlens is not None,
            num_warps=4,
            num_stages=1,
            multibuffer=False,
        )
    if not _range_ok(pq, pk, pg, pb):
        return None
    pa, pi = _mix_intra(pq, pk, pg, pb, scale)
    aqk = torch.empty((b, t, hv, chunk_size), dtype=q.dtype, device=q.device)
    inv = torch.empty_like(aqk)
    for start in range(0, groups, _MAX_PROGRAMS):
        _unpack_intra[(min(_MAX_PROGRAMS, groups - start),)](
            pa,
            pi,
            aqk,
            inv,
            cu_seqlens,
            chunk_indices,
            t,
            start,
            hv,
            chunk_size,
            cu_seqlens is not None,
            num_warps=4,
            num_stages=1,
            multibuffer=False,
        )
    return aqk, inv


def launch_kda_intra(
    q,
    k,
    gk=None,
    beta=None,
    scale=None,
    cu_seqlens=None,
    chunk_size=64,
    chunk_indices=None,
    safe_gate=False,
):
    """910B fast path for the public pre-WY KDA intra operation."""
    validate_kda_intra(q, k, gk, beta, scale, cu_seqlens, chunk_indices, chunk_size)
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    with torch.npu.device(q.device):
        if _can_mix(q, gk, beta, cu_seqlens, chunk_indices, chunk_size):
            if _can_use_direct(q, cu_seqlens, chunk_indices, chunk_size):
                if _range_ok(q, k, gk, beta):
                    logger.debug("GEMS_ASCEND KDA INTRA MIX")
                    return _mix_intra(q, k, gk, beta, scale)
            else:
                result = _packed_mix_intra(
                    q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices
                )
                if result is not None:
                    logger.debug("GEMS_ASCEND KDA INTRA MIX PACKED")
                    return result
        return portable_kda_intra(
            q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices
        )
