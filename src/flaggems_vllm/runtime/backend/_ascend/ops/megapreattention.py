# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-launch BF16 pre-attention for an intra-node Ascend TP group.

Requires a CANN device compiler linked against the SHMEM mixed-core bitcode.
"""

import math
import socket

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.language.core import builtin
from triton.runtime import driver

try:
    import triton.experimental.tle as tle_api
    import triton.language.extra.cann.extension as al
    from triton.experimental.tle.language.dsa.ascend.distributed import _extern_call
except (ImportError, OSError):
    tle_api = None


def _require_tle():
    # Ascend-specific core synchronization is outside the TLE registry.
    ascend = getattr(getattr(tle_api, "dsa", None), "ascend", None)
    if not (
        callable(getattr(tle_api, "is_tle_supported", None))
        and tle_api.is_tle_supported(("remote", "distributed_barrier"))
        and callable(getattr(tle_api, "scope", None))
        and callable(getattr(ascend, "sub_vec_id", None))
        and callable(getattr(ascend, "sync_block_all", None))
        and callable(getattr(ascend, "sync_block_set", None))
        and callable(getattr(ascend, "sync_block_wait", None))
    ):
        raise NotImplementedError("MegaPreAttention requires Ascend TLE and SHMEM")


@builtin
def publish_signal(signal, peer, _semantic=None):
    return _extern_call(
        "libshmem_device",
        "",
        [signal, 1, 0, peer],
        {(tl.int32, tl.int32, tl.int32, tl.int32): ("aclshmemx_signal_op", ())},
        is_pure=False,
        _semantic=_semantic,
    )


@builtin
def wait_ready(signal, _semantic=None):
    return _extern_call(
        "libshmem_device",
        "",
        [signal, 0, 1],
        {(tl.int32, tl.int32, tl.int32): ("aclshmem_wait_until_int32", ())},
        is_pure=False,
        _semantic=_semantic,
    )


@builtin
def shmem_quiet(_semantic=None):
    return _extern_call(
        "libshmem_device",
        "",
        [],
        {(): ("aclshmem_quiet", ())},
        is_pure=False,
        _semantic=_semantic,
    )


@triton.jit
def _norm_rope_block(
    x,
    gamma,
    cosine,
    sine,
    EPS: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
    D: tl.constexpr,
    HALF_ROPE: tl.constexpr,
):
    inv = tl.rsqrt(tl.sum(x * x, 2) / D + EPS)
    # Ascend's fused RMSNorm/MRoPE keeps normalization in FP32 until RoPE.
    norm = x * inv[:, :, None] * gamma[None, None, :]
    a = al.extract_slice(norm, [0, 0, 0], [BT, BH, HALF_ROPE], [1, 1, 1])
    b = al.extract_slice(norm, [0, 0, HALF_ROPE], [BT, BH, HALF_ROPE], [1, 1, 1])
    first = a * cosine[:, None, :] - b * sine[:, None, :]
    second = b * cosine[:, None, :] + a * sine[:, None, :]
    out = al.insert_slice(norm, first, [0, 0, 0], [BT, BH, HALF_ROPE], [1, 1, 1])
    return al.insert_slice(
        out, second, [0, 0, HALF_ROPE], [BT, BH, HALF_ROPE], [1, 1, 1]
    )


@triton.jit
def _prepare_rope_tile(
    Rope,
    Pos,
    Prepared,
    row_tile,
    token_offset,
    T,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    BT: tl.constexpr,
    R: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    ROPE_ROWS: tl.constexpr,
):
    t = row_tile * BT + tl.arange(0, BT)
    pos = Pos + token_offset * PS1
    pos0 = tl.load(pos + t * PS1, t < T, other=0)
    pos1 = tl.load(pos + PS0 + t * PS1, t < T, other=0)
    pos2 = tl.load(pos + 2 * PS0 + t * PS1, t < T, other=0)
    pos0 = pos0.to(tl.int64)
    pos1 = pos1.to(tl.int64)
    pos2 = pos2.to(tl.int64)
    f = tl.arange(0, R)
    freq = f % (R // 2)
    rope = tl.full((BT, R), 0, tl.bfloat16)
    for row in tl.static_range(BT):
        p0 = al.get_element(pos0, (row,))
        p1 = al.get_element(pos1, (row,))
        p2 = al.get_element(pos2, (row,))
        r0 = tl.load(Rope + p0 * ROPE_STRIDE + f, (p0 >= 0) & (p0 < ROPE_ROWS), other=0)
        if p1 == p0:
            r1 = r0
        else:
            r1 = tl.load(
                Rope + p1 * ROPE_STRIDE + f, (p1 >= 0) & (p1 < ROPE_ROWS), other=0
            )
        if p2 == p0:
            r2 = r0
        else:
            r2 = tl.load(
                Rope + p2 * ROPE_STRIDE + f, (p2 >= 0) & (p2 < ROPE_ROWS), other=0
            )
        mixed = tl.where(
            (freq % 3 == 1) & (freq < 3 * S1),
            r1,
            tl.where((freq % 3 == 2) & (freq < 3 * S2), r2, r0),
        )
        rope = al.insert_slice(rope, mixed[None, :], [row, 0], [1, R], [1, 1])
    tl.store(Prepared + t[:, None] * R + f[None, :], rope, t[:, None] < T)


@triton.jit
def _finish_tile(
    Y,
    QW,
    KW,
    Rope,
    Slots,
    Q,
    K,
    V,
    Gate,
    Cache,
    row_tile,
    head_group,
    token_offset,
    T,
    QH: tl.constexpr,
    KH: tl.constexpr,
    SS: tl.constexpr,
    CACHE_PLANE: tl.constexpr,
    CACHE_SLOTS: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    EPS: tl.constexpr,
    BT: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
):
    t = row_tile * BT + tl.arange(0, BT)
    d = tl.arange(0, D)
    hq = head_group * BQ + tl.arange(0, BQ)
    hk = head_group * BK + tl.arange(0, BK)
    width: tl.constexpr = 2 * (QH + KH) * D
    token = token_offset + t
    slots = tl.load(Slots + token * SS, t < T, other=-1).to(tl.int64)
    f = tl.arange(0, R)
    rope = tl.load(Rope + t[:, None] * R + f[None, :], t[:, None] < T, other=0)
    cosine = al.extract_slice(rope, [0, 0], [BT, R // 2], [1, 1]).to(tl.float32)
    sine = al.extract_slice(rope, [0, R // 2], [BT, R // 2], [1, 1]).to(tl.float32)
    qmask = (t[:, None, None] < T) & (hq[None, :, None] < QH)
    kmask = (t[:, None, None] < T) & (hk[None, :, None] < KH)
    qaddr = t[:, None, None] * width + hq[None, :, None] * (2 * D) + d[None, None, :]
    xq = tl.load(Y + qaddr, qmask, other=0, volatile=True).to(tl.float32)
    gate = tl.load(Y + qaddr + D, qmask, other=0, volatile=True)
    qout = (token[:, None, None] * QH + hq[None, :, None]) * D + d[None, None, :]
    tl.store(Gate + qout, gate, qmask)
    qgamma = (tl.load(QW + d).to(tl.float32) + 1).to(tl.bfloat16).to(tl.float32)
    qvalue = _norm_rope_block(xq, qgamma, cosine, sine, EPS, BT, BQ, D, R // 2)
    tl.store(Q + qout, qvalue, qmask)
    if head_group * BK < KH:
        kaddr = (
            t[:, None, None] * width
            + QH * (2 * D)
            + hk[None, :, None] * D
            + d[None, None, :]
        )
        xk = tl.load(Y + kaddr, kmask, other=0, volatile=True).to(tl.float32)
        value = tl.load(Y + kaddr + KH * D, kmask, other=0, volatile=True)
        kgamma = (tl.load(KW + d).to(tl.float32) + 1).to(tl.bfloat16).to(tl.float32)
        key = _norm_rope_block(xk, kgamma, cosine, sine, EPS, BT, BK, D, R // 2)
        kout = (token[:, None, None] * KH + hk[None, :, None]) * D + d[None, None, :]
        tl.store(K + kout, key, kmask)
        tl.store(V + kout, value, kmask)
        cd = head_group * BK * D + tl.arange(0, BK * D)
        for row in tl.static_range(BT):
            scratch_row = row_tile * BT + row
            slot = al.get_element(slots, (row,))
            kr = al.extract_slice(key, [row, 0, 0], [1, BK, D], [1, 1, 1]).reshape(
                (BK * D,)
            )
            vr = al.extract_slice(value, [row, 0, 0], [1, BK, D], [1, 1, 1]).reshape(
                (BK * D,)
            )
            mask = (
                (scratch_row < T) & (slot >= 0) & (slot < CACHE_SLOTS) & (cd < KH * D)
            )
            tl.store(Cache + slot * KH * D + cd, kr, mask)
            tl.store(Cache + CACHE_PLANE + slot * KH * D + cd, vr, mask)


@triton.jit
def _window_tile(
    task,
    start,
    rows,
    LOCAL_T: tl.constexpr,
    WINDOW: tl.constexpr,
    TP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Scratch is rank-major with WINDOW rows per rank. Global positions,
    # slots and outputs retain their original LOCAL_T stride.
    if WINDOW == LOCAL_T:
        return task, 0, LOCAL_T * TP
    else:
        tiles = tl.cdiv(rows, BLOCK)
        source = task // tiles
        tile = source * (WINDOW // BLOCK) + task % tiles
        return tile, start + source * (LOCAL_T - WINDOW), source * WINDOW + rows


@triton.jit
def _megapreattention_kernel(
    X,
    W,
    Gathered,
    Projected,
    Pos,
    Rope,
    Prepared,
    QNorm,
    KNorm,
    Slots,
    Cache,
    Q,
    K,
    V,
    Gate,
    Signals,
    Rank,
    LOCAL_T: tl.constexpr,
    WINDOW: tl.constexpr,
    TP: tl.constexpr,
    H: tl.constexpr,
    QH: tl.constexpr,
    KH: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    SS: tl.constexpr,
    PLANE: tl.constexpr,
    CACHE_SLOTS: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    ROPE_ROWS: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    EPS: tl.constexpr,
    CORES: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    COPY: tl.constexpr,
    BT: tl.constexpr,
    BQ: tl.constexpr,
    BKV: tl.constexpr,
    GROUPS: tl.constexpr,
    PIPELINED: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    pid = tl.program_id(0)
    HEADS: tl.constexpr = 2 * (QH + KH)
    WIDTH: tl.constexpr = HEADS * D
    TILE_STRIDE: tl.constexpr = TP * SIGNAL_STRIDE
    ROPE_BLOCK: tl.constexpr = 16
    INDEX: tl.constexpr = tl.int64 if WIDE_OFFSETS else tl.int32
    rank_row = tl.cast(Rank, INDEX) * WINDOW

    # Unaligned single-window shards can share a post tile across ranks.
    PAIRED: tl.constexpr = PIPELINED and WINDOW % BM == 0
    SUB_JOBS: tl.constexpr = (BM // BT // 2) * GROUPS
    WAVE_JOBS: tl.constexpr = CORES * 2 * SUB_JOBS
    T: tl.constexpr = LOCAL_T * TP
    for window in range(tl.cdiv(LOCAL_T, WINDOW)):
        if WINDOW == LOCAL_T:
            start = 0
            rows = LOCAL_T
            rope_tiles = tl.cdiv(T, ROPE_BLOCK)
            post_tiles = tl.cdiv(T, BT)
        else:
            start = window.to(INDEX) * WINDOW
            rows = tl.minimum(LOCAL_T - start, WINDOW).to(tl.int32)
            rope_tiles = tl.cdiv(rows, ROPE_BLOCK) * TP
            post_tiles = tl.cdiv(rows, BT) * TP
        tiles = tl.cdiv(rows, BM)

        if PIPELINED:
            # Producers and consumers progress independently within this window.
            with tle_api.scope(core_mode="vector"):
                if tle_api.dsa.ascend.sub_vec_id() == 0:
                    # Local projection reads X directly. Only publish to peers
                    # that will wait for this tile before resetting its signal.
                    peers = ()
                    for distance in tl.static_range(1, TP):
                        peers += (tle_api.remote(Gathered, (Rank + distance) % TP),)
                    for copy_tile in range(pid, tiles, CORES):
                        tile_row = copy_tile.to(INDEX) * BM
                        base = tile_row * H
                        ready = copy_tile * TILE_STRIDE + Rank * SIGNAL_STRIDE
                        COPY_TILE: tl.constexpr = 8192
                        for copy_block in range(tl.cdiv(BM * H, COPY_TILE)):
                            offset = copy_block * COPY_TILE + tl.arange(0, COPY_TILE)
                            valid = (offset < BM * H) & (
                                base + offset < tl.cast(rows, INDEX) * H
                            )
                            data = tl.load(
                                X + start * H + base + offset, valid, other=0
                            )
                            for peer in tl.static_range(TP - 1):
                                tl.store(
                                    peers[peer] + rank_row * H + base + offset,
                                    data,
                                    valid,
                                )
                        # All destinations must see the payload before tile readiness.
                        shmem_quiet()
                        for distance in tl.static_range(1, TP):
                            publish_signal(Signals + ready, (Rank + distance) % TP)
                else:
                    for rope_task in range(pid, rope_tiles, CORES):
                        tile, delta, limit = _window_tile(
                            rope_task.to(INDEX),
                            start,
                            rows,
                            LOCAL_T,
                            WINDOW,
                            TP,
                            ROPE_BLOCK,
                        )
                        _prepare_rope_tile(
                            Rope,
                            Pos,
                            Prepared,
                            tile,
                            delta,
                            limit,
                            PS0,
                            PS1,
                            S1,
                            S2,
                            ROPE_BLOCK,
                            R,
                            ROPE_STRIDE,
                            ROPE_ROWS,
                        )

        else:
            with tle_api.scope(core_mode="vector"):
                if tle_api.dsa.ascend.sub_vec_id() == 0:
                    for copy_task in range(pid, tl.cdiv(LOCAL_T * H, COPY), CORES):
                        offsets = copy_task.to(INDEX) * COPY + tl.arange(0, COPY)
                        valid = offsets < LOCAL_T * H
                        data = tl.load(X + offsets, valid, other=0)
                        for peer in tl.static_range(TP):
                            peer_input = tle_api.remote(Gathered, peer)
                            tl.store(peer_input + rank_row * H + offsets, data, valid)

        # Project the local shard while Vector workers send it. Keep this dot
        # in the kernel: FlagTree 3.6 infers mixed-core SHMEM calls from dots
        # already present in the enclosing function, before JIT helpers inline.
        for phase in tl.static_range(2):
            if phase == 1 and not PIPELINED:
                tle_api.dsa.ascend.sync_block_all("all", 8)
                # Both core roles participate in the SHMEM mixed barrier.
                with tle_api.scope(core_mode="cube"):
                    tle_api.distributed_barrier()
                with tle_api.scope(core_mode="vector"):
                    tle_api.distributed_barrier()
                tle_api.dsa.ascend.sync_block_all("all", 9)

                with tle_api.scope(core_mode="vector"):
                    rope_worker = pid * 2 + tle_api.dsa.ascend.sub_vec_id().to(tl.int32)
                    for rope_task in range(
                        rope_worker, tl.cdiv(T, ROPE_BLOCK), CORES * 2
                    ):
                        _prepare_rope_tile(
                            Rope,
                            Pos,
                            Prepared,
                            rope_task.to(INDEX),
                            0,
                            T,
                            PS0,
                            PS1,
                            S1,
                            S2,
                            ROPE_BLOCK,
                            R,
                            ROPE_STRIDE,
                            ROPE_ROWS,
                        )

            jobs_per_tile = HEADS if phase == 0 else (TP - 1) * HEADS
            with tle_api.scope(core_mode="cube"):
                if phase == 1 and PIPELINED:
                    last_source_tile = tl.full((), -1, tl.int32)

                m = tl.arange(0, BM)
                d = tl.arange(0, D)
                kk = tl.arange(0, BK)
                for job in range(pid, tiles * jobs_per_tile, CORES):
                    # Keep each full wave's row on one Cube. Distribute the
                    # remaining heads across all Cubes, including short inputs.
                    tile = job // jobs_per_tile
                    task = job % jobs_per_tile
                    if PIPELINED:
                        wave = job // CORES
                        full = tile < tiles // CORES * CORES
                        tile = tl.where(full, wave // jobs_per_tile * CORES + pid, tile)
                        task = tl.where(full, wave % jobs_per_tile, task)
                    head = task % HEADS
                    local_rows = tile.to(INDEX) * BM + m
                    valid = local_rows < rows
                    if phase == 0:
                        input_rows = start + local_rows
                        t = rank_row + local_rows
                    else:
                        source = (Rank + 1 + task // HEADS) % TP
                        if PIPELINED:
                            source_tile = tile * TP + source
                            if source_tile != last_source_tile:
                                wait_ready(Signals + source_tile * SIGNAL_STRIDE)
                                last_source_tile = source_tile
                        t = source.to(INDEX) * WINDOW + local_rows
                        input_rows = t

                    acc = tl.full((BM, D), 0, tl.float32)
                    for step in range(tl.cdiv(H, BK)):
                        k = step * BK + kk
                        a = tl.load(
                            (X if phase == 0 else Gathered)
                            + input_rows[:, None] * H
                            + k[None, :],
                            valid[:, None] & (k[None, :] < H),
                            other=0,
                        )
                        b = tl.load(
                            W + (head.to(INDEX) * D + d[None, :]) * H + k[:, None],
                            k[:, None] < H,
                            other=0,
                        )
                        acc += tl.dot(a, b)
                    tl.store(
                        Projected + t[:, None] * WIDTH + head * D + d[None, :],
                        acc,
                        valid[:, None],
                    )
                    if phase == 1 and PAIRED:
                        # The first HEADS jobs on this Cube write the next
                        # rank's block in wave zero. Never signal a split tail.
                        if (rows >= BM * CORES) & (job == pid + (HEADS - 1) * CORES):
                            tle_api.dsa.ascend.sync_block_set("cube", "vector", 5)
                if phase == 0 and PAIRED:
                    # One local event per pair, consumed before ALL 10.
                    tle_api.dsa.ascend.sync_block_set("cube", "vector", 4)

            if phase == 1:
                # Join remote projections and tail rows shared by several Cubes.
                tle_api.dsa.ascend.sync_block_all("all", 10)

            if phase == 1 or PAIRED:
                with tle_api.scope(core_mode="vector"):
                    sub = tle_api.dsa.ascend.sub_vec_id().to(tl.int32)
                    post_worker = pid * 2 + sub
                    if PAIRED:
                        # Only whole waves of BM valid rows have one owner per block.
                        rank_jobs = tl.cdiv(rows, BT) * GROUPS
                        local_begin = Rank * rank_jobs
                        peer_begin = ((Rank + 1) % TP) * rank_jobs
                        local_jobs = rows // (BM * CORES) * WAVE_JOBS
                        peer_jobs = tl.minimum(local_jobs, WAVE_JOBS)
                        early_jobs = local_jobs + peer_jobs
                    if phase == 0:
                        # All sends and independent RoPE writes precede either wait.
                        tle_api.dsa.ascend.sync_block_all("all_vector", 6)
                        tle_api.dsa.ascend.sync_block_wait("cube", "vector", 4)
                        post_count = early_jobs
                    else:
                        if PIPELINED:
                            # ALL 10 joins every signal reader, including tail Cubes.
                            for received in range(post_worker, tiles, CORES * 2):
                                offsets = received * TILE_STRIDE + tl.arange(
                                    0, TILE_STRIDE
                                )
                                tl.store(Signals + offsets, 0)
                        post_count = post_tiles * GROUPS
                        if PAIRED:
                            post_count -= early_jobs
                            # Peer prefix in the list with the local prefix removed.
                            peer_start = tl.where(
                                peer_begin > local_begin,
                                peer_begin - local_jobs,
                                peer_begin,
                            )

                    for post_job in range(post_worker, post_count, CORES * 2):
                        if phase == 0:
                            # Each subcore encounters the peer boundary once
                            # iff the Cube issued event 5 for a complete wave.
                            if post_job == local_jobs + post_worker:
                                tle_api.dsa.ascend.sync_block_wait("cube", "vector", 5)
                            base_job = tl.where(
                                post_job < local_jobs,
                                local_begin,
                                peer_begin - local_jobs,
                            )
                            # Each subcore owns half of its Cube's rows per wave.
                            stripe = post_job // (CORES * 2)
                            block = stripe // SUB_JOBS * CORES + pid
                            post_task = (
                                base_job
                                + (block * 2 + sub) * SUB_JOBS
                                + stripe % SUB_JOBS
                            )
                        elif PAIRED:
                            # Undo compaction in reverse order, including peer wraparound.
                            rest = tl.where(
                                post_job < peer_start, post_job, post_job + peer_jobs
                            )
                            post_task = tl.where(
                                rest < local_begin, rest, rest + local_jobs
                            )
                        else:
                            post_task = post_job
                        tile, delta, limit = _window_tile(
                            (post_task // GROUPS).to(INDEX),
                            start,
                            rows,
                            LOCAL_T,
                            WINDOW,
                            TP,
                            BT,
                        )
                        _finish_tile(
                            Projected,
                            QNorm,
                            KNorm,
                            Prepared,
                            Slots,
                            Q,
                            K,
                            V,
                            Gate,
                            Cache,
                            tile,
                            post_task % GROUPS,
                            delta,
                            limit,
                            QH,
                            KH,
                            SS,
                            PLANE,
                            CACHE_SLOTS,
                            D,
                            R,
                            EPS,
                            BT,
                            BQ,
                            BKV,
                        )

        # Complete local resets before the group barrier lets any sender
        # reuse the same slots in the next window, layer or graph replay.
        tle_api.dsa.ascend.sync_block_all("all", 11)
        with tle_api.scope(core_mode="cube"):
            tle_api.distributed_barrier()
        with tle_api.scope(core_mode="vector"):
            tle_api.distributed_barrier()
        tle_api.dsa.ascend.sync_block_all("all", 12)


class MegaPreAttentionRuntime:
    """Worker-owned SHMEM transport for one intra-node TP group per process.

    Initialize collectively on the worker's execution stream, before capture.
    Disjoint DP/PP workers can use independent TP groups. SHMEM barriers span
    the entire initialized group, so concurrent streams, overlapping groups
    and another SHMEM owner in this process are unsupported.
    """

    _active = None
    block_rows = 128
    signal_stride = 32  # Keep rank signals 128 bytes apart.

    def __init__(self, hidden, group, *, capacity=None):
        _require_tle()
        import shmem

        if MegaPreAttentionRuntime._active is not None:
            raise RuntimeError("share the worker's existing SHMEM runtime")
        assert hidden.ndim == 2 and min(hidden.shape) > 0
        if hidden.device.type != "npu" or hidden.dtype != torch.bfloat16:
            raise NotImplementedError("MegaPreAttention requires Ascend BF16 inputs")
        if not hidden.is_contiguous():
            raise NotImplementedError("the hidden shard must be contiguous")
        rank, tp = group.rank(), group.size()
        if tp not in (2, 4) or not 0 <= rank < tp:
            raise NotImplementedError("MegaPreAttention requires a local TP2/4 group")
        if torch.npu.current_device() != hidden.device.index:
            raise ValueError("select the worker NPU before initializing SHMEM")
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("initialize SHMEM before graph capture")
        self.group = group
        self.rank, self.tp = rank, tp
        local_tokens, self.hidden_width = hidden.shape
        self.capacity = local_tokens if capacity is None else capacity
        if self.capacity < local_tokens:
            raise ValueError("workspace capacity is smaller than the input shard")
        self.device = hidden.device
        self.shmem = shmem
        self.stream = torch.npu.current_stream(self.device)
        self._workspaces = 0
        self.cores = int(
            driver.active.utils.get_device_properties(self.device.index)["num_aicore"]
        )
        # Two Cube waves bound memory independently of maximum sequence length.
        self.window = min(self.capacity, 2 * self.cores * self.block_rows)
        gathered_elements = self.window * tp * self.hidden_width
        tiles = triton.cdiv(self.window, self.block_rows)
        signal_elements = tiles * tp * self.signal_stride

        # MTE and the loopback bootstrap require a common host. SHMEM PEs
        # use group-local rank order, including groups without global rank 0.
        peers = [None] * tp
        layout = (socket.gethostname(), self.capacity, self.hidden_width, self.cores)
        dist.all_gather_object(peers, layout, group=group)
        if any(peer != layout for peer in peers):
            raise ValueError("TP ranks must share a host and SHMEM layout")
        port = [None]
        if rank == 0:
            with socket.socket() as server:
                server.bind(("127.0.0.1", 0))
                port[0] = server.getsockname()[1]
        dist.broadcast_object_list(port, group=group, group_src=0, device=self.device)
        shmem.set_conf_store_tls(False, "")
        attr = shmem.InitAttr()
        attr.my_rank, attr.n_ranks = rank, tp
        heap_bytes = (
            gathered_elements * hidden.element_size() + signal_elements * 4 + (32 << 20)
        )
        heap_alignment = 2 << 20
        attr.local_mem_size = triton.cdiv(heap_bytes, heap_alignment) * heap_alignment
        attr.ip_port = f"tcp://127.0.0.1:{port[0]}"
        attr.option_attr.data_op_engine_type = shmem.OpEngineType.MTE
        status = shmem.aclshmem_init(attr)
        if status != 0:
            raise RuntimeError(
                f"SHMEM initialization failed: {status}, heap={attr.local_mem_size}"
            )
        self.gathered = self.signals = None
        try:
            self.gathered = shmem.aclshmem_create_tensor(
                [gathered_elements], dtype=hidden.dtype, device_id=self.device.index
            )
            self.signals = shmem.aclshmem_create_tensor(
                [signal_elements], dtype=torch.int32, device_id=self.device.index
            )
            self.signals.zero_()
            self.stream.synchronize()
            dist.barrier(group=group)
        except Exception:
            self._release()
            raise
        MegaPreAttentionRuntime._active = self

    def _release(self):
        for tensor in (self.signals, self.gathered):
            if tensor is not None:
                self.shmem.aclshmem_free_tensor(tensor)
        self.signals = self.gathered = None
        self.shmem.aclshmem_finalize()

    def close(self):
        if self.gathered is None:
            return
        if self._workspaces:
            raise RuntimeError("close all workspaces before finalizing SHMEM")
        torch.npu.synchronize(self.device)
        dist.barrier(group=self.group)
        self._release()
        MegaPreAttentionRuntime._active = None


class MegaPreAttentionWorkspace:
    """Reusable layer scratch backed by the worker's shared transport.

    Share one workspace across compatible layers. The framework must submit
    calls and graph replays serially on the runtime stream in the same order
    and with the same row counts on all ranks. Cache slots must be unique
    when nonnegative. Replay bypasses Python checks. Drain the stream and
    reset all referencing graphs before closing workspaces, then collectively
    close the runtime before destroying its process group.
    """

    def __init__(self, runtime, projected_width, *, rotary_dim=64):
        if runtime.gathered is None:
            raise RuntimeError("MegaPreAttention runtime is closed")
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("allocate workspace before graph capture")
        self.runtime = runtime
        self.device = runtime.device
        self.tp = runtime.tp
        rows = runtime.window * self.tp
        self.prepared = runtime.gathered.new_empty((rows, rotary_dim))
        self.projected = runtime.gathered.new_empty((rows, projected_width))
        runtime._workspaces += 1

    def close(self):
        if self.projected is None:
            return
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("cannot close a workspace during graph capture")
        self.runtime.stream.synchronize()
        self.prepared = self.projected = None
        self.runtime._workspaces -= 1

    def __call__(
        self,
        hidden,
        weight,
        positions,
        q_norm,
        k_norm,
        rope,
        cache,
        slots,
        group,
        *,
        num_heads,
        num_kv_heads,
        head_dim=256,
        rotary_dim=64,
        mrope_section=(11, 11, 10),
        eps=1e-6,
    ):
        runtime = self.runtime
        if self.projected is None:
            raise RuntimeError("MegaPreAttention workspace is closed")
        if group is not runtime.group:
            raise ValueError("workspace belongs to another TP group")
        if torch.npu.current_stream(self.device) != runtime.stream:
            raise RuntimeError("use the worker's bound SHMEM stream")
        # Cube projection and vector reductions use power-of-two lanes.
        max_head_dim = 256
        if not (
            16 <= head_dim <= max_head_dim
            and head_dim & (head_dim - 1) == 0
            and 2 <= rotary_dim <= head_dim
            and rotary_dim & (rotary_dim - 1) == 0
        ):
            raise NotImplementedError(
                f"head_dim must be a power of two in [16, {max_head_dim}] and rotary_dim "
                "a power of two in [2, head_dim]"
            )
        assert rotary_dim <= self.prepared.shape[1]
        assert hidden.ndim == 2
        local_t, width = hidden.shape
        assert 0 < local_t <= runtime.capacity and width == runtime.hidden_width
        if not hidden.is_contiguous() or not weight.is_contiguous():
            raise NotImplementedError("hidden and projection weight must be contiguous")
        assert num_heads > 0 and num_kv_heads > 0
        assert num_heads % self.tp == 0
        assert num_kv_heads % self.tp == 0 or self.tp % num_kv_heads == 0
        qh, kh = num_heads // self.tp, max(1, num_kv_heads // self.tp)
        tokens = local_t * self.tp
        assert weight.shape == (self.projected.shape[1], width)
        assert self.projected.shape[1] == 2 * (qh + kh) * head_dim
        assert positions.shape == (3, tokens) and slots.shape == (tokens,)
        assert positions.dtype in (torch.int32, torch.int64)
        assert slots.dtype in (torch.int32, torch.int64)
        assert positions.device == slots.device == self.device
        assert q_norm.shape == k_norm.shape == (head_dim,)
        assert q_norm.is_contiguous() and k_norm.is_contiguous()
        assert rope.ndim == 2 and rope.shape[0] > 0 and rope.shape[1] == rotary_dim
        assert rope.stride(1) == 1
        assert cache.ndim == 5 and cache.shape[0] == 2
        assert cache.is_contiguous() and cache.shape[-2:] == (kh, head_dim)
        assert len(mrope_section) == 3 and sum(mrope_section) == rotary_dim // 2
        assert all(isinstance(part, int) and part >= 0 for part in mrope_section)
        assert math.isfinite(eps) and eps >= 0
        tensors = (hidden, weight, q_norm, k_norm, rope, cache)
        if any(x.dtype != torch.bfloat16 or x.device != self.device for x in tensors):
            raise NotImplementedError(
                "all floating inputs must be BF16 on the workspace device"
            )
        if torch.is_grad_enabled() and any(x.requires_grad for x in tensors):
            raise NotImplementedError("MegaPreAttention is inference-only")
        q = torch.empty((tokens, qh * head_dim), dtype=hidden.dtype, device=self.device)
        k = torch.empty((tokens, kh * head_dim), dtype=hidden.dtype, device=self.device)
        v = torch.empty_like(k)
        gate = torch.empty(
            (tokens, qh, head_dim), dtype=hidden.dtype, device=self.device
        )
        bq = min(4, triton.next_power_of_2(qh))
        bkv = min(4, triton.next_power_of_2(kh))
        bt = min(8, 1 << ((48 // (bq + bkv)).bit_length() - 1))
        groups = max(triton.cdiv(qh, bq), triton.cdiv(kh, bkv))
        # A second row tile per Cube makes rank-striped GEMM worthwhile.
        pipelined = triton.cdiv(local_t, runtime.block_rows) > runtime.cores
        # Keep paired events and loop barriers under explicit C/V control.
        window = min(local_t, runtime.window)
        manual_sync = True if pipelined and window % runtime.block_rows == 0 else None
        # Widen before multiplying the row index when any linear offset needs it.
        wide_offsets = (
            max(
                tokens * width,
                tokens * weight.shape[0],
                weight.numel(),
                tokens * rotary_dim,
                2 * positions.stride(0) + (tokens - 1) * positions.stride(1),
                (tokens - 1) * slots.stride(0),
            )
            > 2**31 - 1
        )
        with torch.npu.device(self.device):
            _megapreattention_kernel[(runtime.cores, 1, 1)](
                hidden,
                weight,
                runtime.gathered,
                self.projected,
                positions,
                rope,
                self.prepared,
                q_norm,
                k_norm,
                slots,
                cache,
                q,
                k,
                v,
                gate,
                runtime.signals,
                runtime.rank,
                local_t,
                window,
                self.tp,
                width,
                qh,
                kh,
                positions.stride(0),
                positions.stride(1),
                slots.stride(0),
                cache.stride(0),
                cache.shape[1] * cache.shape[2],
                head_dim,
                rotary_dim,
                rope.stride(0),
                rope.shape[0],
                mrope_section[1],
                mrope_section[2],
                eps,
                CORES=runtime.cores,
                BM=runtime.block_rows,
                BK=256,
                COPY=1024,
                BT=bt,
                BQ=bq,
                BKV=bkv,
                GROUPS=groups,
                PIPELINED=pipelined,
                SIGNAL_STRIDE=runtime.signal_stride,
                WIDE_OFFSETS=wide_offsets,
                disable_auto_cv_work_space_manage=manual_sync,
                disable_auto_inject_block_sync=manual_sync,
                num_warps=4,
                num_stages=2 if pipelined else 1,
            )
        return q, k, v, gate
