# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Directed persistent MegaMoE device stages.

Cube/Vector rings use flags 0/1 for GEMM1, 2/3 for GEMM2, 4 for activation
ready and 5 for activation reuse. Progress is published only after output
DMA completion. The output dispatcher uses single-writer mailboxes: on the
tested 910B toolchain a contended fetch-add returned duplicate tickets
(the lowering loaded the old value separately from the atomic store).
Input DMA and slot clearing share one UB arena with explicit MTE events.
Separate input and zero-fill temporaries overflowed the 192 KiB UB.
"""

import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as raw
import triton.language as tl
from triton.language.extra.cann.extension import scope

from .prepare import (
    _begin_counted,
    _prepare_routes,
    _prepare_strided_input,
    _reset_progress,
)


@triton.jit
def _read_epoch(Epoch):
    token = tl.zeros((1,), tl.int64)
    token = raw.call("ascend_megamoe_read_epoch", Epoch, out=token)
    return tle.dsa.extract_element(token, [tl.full((), 0, tl.int32)])


pipe = tle.dsa.ascend.PIPE


@triton.jit
def _queue_cube_worker(
    TaskFlags,
    TaskMeta,
    Packed,
    Ring,
    Activation,
    Errors,
    Control,
    W1,
    W2,
    Epoch,
    worker,
    H: tl.constexpr,
    I: tl.constexpr,
    COMPUTE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    POOL_ROWS: tl.constexpr,
    ERROR_BASE: tl.constexpr,
    FUSED_G1: tl.constexpr = False,
):
    ctl = Control + worker * 48
    raw.call("ascend_megamoe_cube_read_epoch", Epoch, ctl)
    epoch = tl.load(ctl, volatile=True)
    m = tl.arange(0, BM)
    n0 = tl.arange(0, BN)
    k0 = tl.arange(0, BK)
    offset = m[:, None] * BN + n0[None, :]
    tle.dsa.ascend.sync_block_set("cube", "vector", 5, pipe.PIPE_MTE2, pipe.PIPE_MTE3)
    raw.call("ascend_megamoe_ready_wait_cube", TaskMeta, epoch)
    task_count = tl.load(TaskMeta + 1, volatile=True).to(tl.int32)
    for job in range(worker, task_count, COMPUTE):
        raw.call("ascend_megamoe_queue_acquire_cube", TaskFlags, epoch, job, ctl)
        expert = tl.load(ctl + 2, volatile=True).to(tl.int32)
        start = tl.load(ctl + 3, volatile=True).to(tl.int32)
        valid = tl.load(ctl, volatile=True).to(tl.int32)
        if valid < 0:
            tl.store(Errors + (ERROR_BASE + worker) * 16, 41)
        if valid > 0:
            acquired_start = tl.load(ctl + 1, volatile=True) + start
            input_ok = (acquired_start >= 0) & (acquired_start + BM <= POOL_ROWS)
            if not input_ok:
                tl.store(Errors + (ERROR_BASE + worker) * 16, 42)
            safe_start = tl.minimum(tl.maximum(acquired_start, 0), POOL_ROWS - BM)
            for column in range(I // BN):
                if FUSED_G1:
                    nn = tl.arange(0, 2 * BN)
                    both = tl.full((BM, 2 * BN), 0, tl.float32)
                    for block in range(H // BK):
                        h = block * BK + k0
                        x = tl.load(Packed + (safe_start + m[:, None]) * H + h[None, :])
                        w = tl.load(
                            W1
                            + expert.to(tl.int64) * H * 2 * I
                            + h[:, None].to(tl.int64) * (2 * I)
                            + column * (2 * BN)
                            + nn[None, :]
                        )
                        both += tl.dot(x, w)
                else:
                    first = tl.full((BM, BN), 0, tl.float32)
                    second = tl.full((BM, BN), 0, tl.float32)
                    for block in range(H // BK):
                        h = block * BK + k0
                        x = tl.load(Packed + (safe_start + m[:, None]) * H + h[None, :])
                        weight_ptr = (
                            W1
                            + expert.to(tl.int64) * H * 2 * I
                            + h[:, None].to(tl.int64) * (2 * I)
                            + column * (2 * BN)
                            + n0[None, :]
                        )
                        first += tl.dot(x, tl.load(weight_ptr))
                        second += tl.dot(x, tl.load(weight_ptr + BN))
                slot = column % 2
                address = Ring + (worker * 6 + slot * 2) * BM * BN
                tle.dsa.ascend.sync_block_wait(
                    "vector", "cube", slot, pipe.PIPE_MTE2, pipe.PIPE_FIX
                )
                if FUSED_G1:
                    tl.store(
                        address + m[:, None] * (2 * BN) + tl.arange(0, 2 * BN)[None, :],
                        both,
                    )
                else:
                    tl.store(address + offset, first)
                    tl.store(address + BM * BN + offset, second)
                tle.dsa.ascend.sync_block_set(
                    "cube", "vector", slot, pipe.PIPE_FIX, pipe.PIPE_MTE2
                )
            tle.dsa.ascend.sync_block_wait(
                "vector", "cube", 4, pipe.PIPE_MTE3, pipe.PIPE_MTE2
            )
            for column in range(H // BN):
                n = column * BN + n0
                acc = tl.full((BM, BN), 0, tl.float32)
                for block in range(I // BK):
                    i = block * BK + k0
                    a = tl.load(
                        Activation
                        + worker.to(tl.int64) * BM * I
                        + m[:, None].to(tl.int64) * I
                        + i[None, :]
                    )
                    weight2 = tl.load(
                        W2
                        + expert.to(tl.int64) * I * H
                        + i[:, None].to(tl.int64) * H
                        + n[None, :]
                    )
                    acc += tl.dot(a, weight2)
                slot = column % 2
                address = Ring + (worker * 6 + 4 + slot) * BM * BN
                tle.dsa.ascend.sync_block_wait(
                    "vector", "cube", 2 + slot, pipe.PIPE_MTE2, pipe.PIPE_FIX
                )
                tl.store(address + offset, acc)
                tle.dsa.ascend.sync_block_set(
                    "cube", "vector", 2 + slot, pipe.PIPE_FIX, pipe.PIPE_MTE2
                )
            tle.dsa.ascend.sync_block_set(
                "cube", "vector", 5, pipe.PIPE_MTE2, pipe.PIPE_MTE3
            )
    for event_id in tl.static_range(4):
        tle.dsa.ascend.sync_block_wait(
            "vector", "cube", event_id, pipe.PIPE_MTE2, pipe.PIPE_FIX
        )


@triton.jit
def _split_queue_vector_worker(
    TaskFlags,
    TaskMeta,
    Headers,
    Ring,
    Activation,
    Errors,
    Control,
    Return0,
    epoch,
    worker,
    H: tl.constexpr,
    I: tl.constexpr,
    WORLD: tl.constexpr,
    COMPUTE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    POOL_ROWS: tl.constexpr,
    ROUTES: tl.constexpr,
    FUSED_G1: tl.constexpr = False,
    Progress=None,
    SOURCE_ROUTES: tl.constexpr = 0,
    ATOMIC_PARTIAL: tl.constexpr = False,
    TOPK: tl.constexpr = 1,
    RETURN_BLOCK: tl.constexpr = 0,
    RETURN_CHUNKS: tl.constexpr = 0,
):
    sub = tle.dsa.ascend.sub_vec_id().to(tl.int32)
    ctl = Control + worker * 48 + 16 + sub * 16
    m = tl.arange(0, BM)
    VN: tl.constexpr = BN // 2
    lane = sub * VN
    n0 = tl.arange(0, VN)
    offset = m[:, None] * BN + lane + n0[None, :]
    for event_id in tl.static_range(4):
        tle.dsa.ascend.sync_block_set(
            "vector", "cube", event_id, pipe.PIPE_MTE2, pipe.PIPE_FIX
        )
    meta_token = tl.zeros((1,), tl.int64)
    meta_token = raw.call("ascend_megamoe_wait", TaskMeta, epoch, out=meta_token)
    task_count = tl.load(TaskMeta + 1, volatile=True).to(tl.int32)
    for job in range(worker, task_count, COMPUTE):
        raw.call("ascend_megamoe_queue_acquire_vector", TaskFlags, epoch, job, ctl)
        start = tl.load(ctl + 3, volatile=True).to(tl.int32)
        valid = tl.load(ctl, volatile=True).to(tl.int32)
        base = tl.load(ctl + 1, volatile=True)
        if valid < 0:
            tl.store(Errors + (WORLD + worker) * 16, 41)
        if valid > 0:
            tle.dsa.ascend.sync_block_wait(
                "cube", "vector", 5, pipe.PIPE_MTE2, pipe.PIPE_MTE3
            )
            for column in range(I // BN):
                slot = column % 2
                address = Ring + (worker * 6 + slot * 2) * BM * BN
                tle.dsa.ascend.sync_block_wait(
                    "cube", "vector", slot, pipe.PIPE_FIX, pipe.PIPE_MTE2
                )
                if FUSED_G1:
                    gate = tl.load(address + m[:, None] * (2 * BN) + lane + n0[None, :])
                    up = tl.load(
                        address + BN + m[:, None] * (2 * BN) + lane + n0[None, :]
                    )
                elif BN == 128:
                    gate = tl.load(address + offset)
                    up = tl.load(address + BM * BN + offset)
                else:
                    # Each AIV owns one contiguous half of the interleaved
                    # projection. Read complete pairs, then restore [BM, VN].
                    pairs = address + sub * BM * BN
                    pair_offset = (
                        tl.arange(0, BM * BN // 256)[:, None] * 256
                        + tl.arange(0, 128)[None, :]
                    )
                    gate = tl.load(pairs + pair_offset)
                    up = tl.load(pairs + pair_offset + 128)
                value = gate / (1 + tl.exp(-gate)) * up
                if not FUSED_G1 and BN > 128:
                    value = tl.reshape(value, (BM, VN))
                n = column * BN + lane + n0
                tl.store(
                    Activation
                    + worker.to(tl.int64) * BM * I
                    + m[:, None].to(tl.int64) * I
                    + n[None, :],
                    value,
                )
                tle.dsa.ascend.sync_block_set(
                    "vector", "cube", slot, pipe.PIPE_MTE2, pipe.PIPE_FIX
                )
            tle.dsa.ascend.sync_block_set(
                "vector", "cube", 4, pipe.PIPE_MTE3, pipe.PIPE_MTE2
            )
            row_begin = base + start
            base_ok = (base >= 0) & (row_begin >= 0) & (row_begin + valid <= POOL_ROWS)
            safe_begin = tl.minimum(tl.maximum(row_begin, 0), POOL_ROWS - BM)
            row_mask = (m < valid) & base_ok
            route = tl.load(Headers + (safe_begin + m) * 8, row_mask, 0)
            bits = tl.load(Headers + (safe_begin + m) * 8 + 1, row_mask, 0)
            route_ok = (route >= 0) & (route < ROUTES)
            if ~base_ok | (tl.sum(((m < valid) & ~route_ok).to(tl.int32), 0) != 0):
                tl.store(Errors + (WORLD + worker) * 16, tl.where(base_ok, 23, 22))
            # Convert route ids once per tile, before the per-column DMA loop.
            output_row = route // TOPK if ATOMIC_PARTIAL else route
            output_row = tl.where(route_ok, output_row, -1)
            prob = bits.to(tl.float32, bitcast=True)
            for column in range(H // BN):
                slot = column % 2
                address = Ring + (worker * 6 + 4 + slot) * BM * BN
                tle.dsa.ascend.sync_block_wait(
                    "cube", "vector", 2 + slot, pipe.PIPE_FIX, pipe.PIPE_MTE2
                )
                acc = tl.load(address + offset)
                weighted = acc * prob[:, None]
                raw.call(
                    "ascend_megamoe_scatter_rows",
                    weighted,
                    output_row,
                    Return0,
                    ctl,
                    tl.where(base_ok, valid, 0),
                    H,
                    column * BN + lane,
                    BM,
                    VN,
                    1 if ATOMIC_PARTIAL else 0,
                )
                scatter_error = tl.load(ctl + 2, volatile=True)
                if scatter_error != 0:
                    tl.store(Errors + (WORLD + worker) * 16, scatter_error)
                tle.dsa.ascend.sync_block_set(
                    "vector", "cube", 2 + slot, pipe.PIPE_MTE2, pipe.PIPE_FIX
                )
            if RETURN_BLOCK:
                raw.call(
                    "ascend_megamoe_stream_advance_chunk",
                    route,
                    Progress,
                    valid,
                    SOURCE_ROUTES,
                    TOPK,
                    RETURN_BLOCK,
                    RETURN_CHUNKS,
                    worker * 2 + sub,
                    COMPUTE * 2,
                    WORLD,
                )
    tle.dsa.ascend.sync_block_wait("cube", "vector", 5, pipe.PIPE_MTE2, pipe.PIPE_MTE3)


@triton.jit
def _combine_slots(
    Slots, source, row, col, T: tl.constexpr, H: tl.constexpr, SLOTS: tl.constexpr
):
    # Atomic scatter has already folded the top-k contributions into one slot.
    offset = (source * T + row[:, None].to(tl.int64)) * SLOTS * H + col[None, :]
    value = tl.load(Slots + offset, (row < T)[:, None], 0)
    for slot in tl.static_range(1, SLOTS):
        value += tl.load(Slots + offset + slot * H, (row < T)[:, None], 0)
    return value


# A compiled profile accepts new views with the same strides but different offsets.
@triton.jit(do_not_specialize_on_alignment=["X", "Ids", "Probs"])
def _queue_pack(
    TaskMeta,
    MergedPacked,
    MergedHeaders,
    Plan,
    LocalSlots,
    SendControl,
    PeerX,
    PeerExperts,
    PeerWeights,
    PeerCounts,
    PeerReturns,
    PeerFlags,
    LocalFlags,
    Epoch,
    Ready,
    Ring,
    Activation,
    Errors,
    Control,
    W1,
    W2,
    Return,
    Output,
    Counts,
    X,
    Ids,
    Probs,
    PublishStatus,
    X0: tl.constexpr,
    X1: tl.constexpr,
    I0: tl.constexpr,
    I1: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
    ERROR_WORDS: tl.constexpr,
    AIVS: tl.constexpr,
    PROBS_BF16: tl.constexpr,
    T: tl.constexpr,
    OUTPUT_T: tl.constexpr,
    LOGICAL_H: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    E: tl.constexpr,
    C: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    COMPUTE: tl.constexpr,
    DISPATCH_AIVS: tl.constexpr,
    SCRATCH_WORDS: tl.constexpr,
    NATIVE_REV: tl.constexpr,
    POOL_ROWS: tl.constexpr,
    QueueFlags,
    Progress,
    OutputRequests,
    OutputAssignments,
    PeerExpertCounts,
    PeerChunkCounts,
    RETURN_BLOCK: tl.constexpr,
    RETURN_CHUNKS: tl.constexpr,
    BM: tl.constexpr = 32,
    BN: tl.constexpr = 128,
    BK: tl.constexpr = 64,
    FUSED_G1: tl.constexpr = False,
    ATOMIC_PARTIAL: tl.constexpr = False,
    NO_INPUT_PADDING: tl.constexpr = False,
    RM: tl.constexpr = 32,
    RN: tl.constexpr = 512,
    BATCH_ROWS: tl.constexpr = 8,
):
    pid = tl.program_id(0)
    SLOT_TOPK: tl.constexpr = 1 if ATOMIC_PARTIAL else K
    LINEAR_INPUT: tl.constexpr = (
        LOGICAL_H == H and X1 == 1 and (OUTPUT_T <= 1 or X0 == H)
    )
    COUNT_STRIDE: tl.constexpr = triton.cdiv(E, 8) * 8
    ROUTE_LIMIT: tl.constexpr = 128 // KP if KP <= 128 else 1
    ROUTE_ROWS: tl.constexpr = (
        triton.next_power_of_2(OUTPUT_T)
        if OUTPUT_T > 0 and OUTPUT_T < ROUTE_LIMIT
        else ROUTE_LIMIT
    )
    with scope(core_mode="vector"):
        if pid == 0 and tle.dsa.ascend.sub_vec_id() == 0:
            _begin_counted(
                Epoch,
                LocalFlags,
                Errors,
                PeerExpertCounts[RANK],
                WORLD,
                ERROR_WORDS,
                WORLD * COUNT_STRIDE,
            )
            if RETURN_BLOCK:
                i = tl.arange(0, triton.next_power_of_2(WORLD * RETURN_CHUNKS))
                tl.store(PeerChunkCounts[RANK] + i, 0, i < WORLD * RETURN_CHUNKS)
    # A previous consumer can still be reading the symmetric input.
    tle.dsa.ascend.sync_block_all("all", 9)
    with scope(core_mode="vector"):
        # sub_vec_id is int64. Raw actor and shard arguments are int32.
        prep_actor = pid * 2 + tle.dsa.ascend.sub_vec_id().to(tl.int32)
        if RETURN_BLOCK:
            _reset_progress(
                Progress,
                OutputRequests,
                OutputAssignments,
                prep_actor,
                AIVS,
                WORLD * RETURN_CHUNKS * COMPUTE * 2 * 16,
            )
        if not LINEAR_INPUT:
            _prepare_strided_input(
                X, PeerX[RANK], prep_actor, AIVS, OUTPUT_T, LOGICAL_H, H, X0, X1
            )
        _prepare_routes(
            Ids,
            Probs,
            PeerExperts[RANK],
            PeerWeights[RANK],
            PeerCounts[RANK],
            PeerExpertCounts[RANK],
            PeerChunkCounts[RANK],
            prep_actor,
            AIVS,
            OUTPUT_T,
            K,
            KP,
            E,
            C,
            WORLD,
            I0,
            I1,
            P0,
            P1,
            ROUTE_ROWS,
            RETURN_BLOCK,
            RETURN_CHUNKS,
        )
        # The native copy uses at most 4096 words, then drains its DMA before
        # barrier 10. No UB contents are needed by the dispatch stage.
        PREP_WORDS: tl.constexpr = SCRATCH_WORDS if SCRATCH_WORDS < 4096 else 4096
        tl.static_assert(ROUTE_ROWS * KP <= PREP_WORDS)
        prep_scratch = tl.zeros((PREP_WORDS,), tl.int32)
        if OUTPUT_T > 0 and Probs.dtype.element_ty == tl.int16:
            prep_scratch = raw.call(
                "ascend_megamoe_prepare_weights16",
                Probs,
                PeerExperts[RANK],
                PeerWeights[RANK],
                prep_actor,
                AIVS,
                WORLD,
                OUTPUT_T,
                C,
                KP,
                ROUTE_ROWS,
                tl.full((), P0, tl.int64),
                tl.full((), P1, tl.int64),
                1 if PROBS_BF16 else 0,
                out=prep_scratch,
            )
        raw.call(
            "ascend_megamoe_prepare_memory",
            X,
            PeerX[RANK],
            LocalSlots,
            prep_actor,
            AIVS,
            WORLD,
            tl.full((), OUTPUT_T * H if LINEAR_INPUT else 0, tl.int64),
            tl.full((), T * SLOT_TOPK * H, tl.int64),
            out=prep_scratch,
        )
    # Finish source and private-state stores before any consumer starts.
    tle.dsa.ascend.sync_block_all("all", 10)
    dispatch_groups: tl.constexpr = DISPATCH_AIVS // 2
    source_shards: tl.constexpr = DISPATCH_AIVS // WORLD
    worker_base: tl.constexpr = dispatch_groups + 1
    worker = (pid + COMPUTE - worker_base) % COMPUTE
    is_worker = pid != 0
    with scope(core_mode="cube"):
        if is_worker:
            _queue_cube_worker(
                QueueFlags,
                TaskMeta,
                MergedPacked,
                Ring,
                Activation,
                Errors,
                Control,
                W1,
                W2,
                Epoch,
                worker,
                H,
                I,
                COMPUTE,
                BM,
                BN,
                BK,
                POOL_ROWS,
                WORLD,
                FUSED_G1,
            )
    # Keep epoch inside its Vector scope across dispatch, scheduling and return.
    with scope(core_mode="vector"):
        actor = pid * 2 + tle.dsa.ascend.sub_vec_id().to(tl.int32)
        epoch = _read_epoch(Epoch)
        for peer in tl.static_range(WORLD):
            if actor == peer:
                token = tl.zeros((1,), tl.int64)
                token = raw.call(
                    "ascend_megamoe_signal",
                    epoch,
                    PeerFlags[peer] + RANK * 16,
                    out=token,
                )
                # Consume the raw signal's completion token.
                tl.store(PublishStatus + peer, tl.sum(token, 0))
        if pid < dispatch_groups:
            source_rank = actor % WORLD
            for source in tl.static_range(WORLD):
                if source_rank == source:
                    dispatch_scratch = tl.zeros((SCRATCH_WORDS,), tl.int32)
                    token = tl.zeros((1,), tl.int64)
                    _, token = raw.call(
                        "ascend_megamoe_direct_dispatch",
                        PeerX[source],
                        PeerExperts[source] + RANK * C * KP,
                        PeerWeights[source] + RANK * C * KP,
                        PeerCounts[source] + RANK * 16,
                        MergedPacked,
                        MergedHeaders,
                        Ready,
                        epoch,
                        source,
                        WORLD,
                        T,
                        H,
                        E,
                        K,
                        KP,
                        BM,
                        Plan,
                        TaskMeta,
                        BATCH_ROWS,
                        1 if NO_INPUT_PADDING else 0,
                        actor // WORLD,
                        source_shards,
                        out=[dispatch_scratch, token],
                    )
                    if tl.sum(token, 0) != epoch:
                        tl.store(Errors + source * 16, 1)
        if pid == dispatch_groups:
            if tle.dsa.ascend.sub_vec_id() == 0:
                # Plan rows hold expert bases, totals, then counts per source.
                done = tl.zeros((1,), tl.int64)
                done = raw.call(
                    "ascend_megamoe_wait_many", LocalFlags, epoch, WORLD, out=done
                )
                BLOCK: tl.constexpr = triton.next_power_of_2(COUNT_STRIDE)
                expert = tl.arange(0, BLOCK)
                totals = tl.zeros((BLOCK,), tl.int32)
                ready = tl.sum(done, 0) == epoch
                for source in tl.static_range(WORLD):
                    counts = tl.load(
                        PeerExpertCounts[source] + RANK * COUNT_STRIDE + expert,
                        (expert < E) & ready,
                        0,
                    )
                    tl.store(
                        Plan + (source + 2) * COUNT_STRIDE + expert, counts, expert < E
                    )
                    totals += counts
                blocks = (totals + BM - 1) // BM
                bases = (tl.cumsum(blocks, axis=0) - blocks) * BM
                tl.store(Plan + expert, bases, expert < E)
                tl.store(Plan + COUNT_STRIDE + expert, totals, expert < E)
                tl.store(Counts + expert, totals, expert < E)
                raw.call(
                    "ascend_megamoe_publish_plan", TaskMeta, epoch, tl.sum(blocks, 0)
                )
            if tle.dsa.ascend.sub_vec_id() == 1:
                queue_scratch = tl.zeros(
                    (
                        triton.next_power_of_2(
                            (WORLD + 4) * COUNT_STRIDE + 32 * E * WORLD
                        ),
                    ),
                    tl.int32,
                )
                raw.call(
                    "ascend_megamoe_queue_schedule",
                    Ready,
                    Plan,
                    TaskMeta,
                    QueueFlags,
                    epoch,
                    WORLD,
                    E,
                    BM,
                    out=queue_scratch,
                )
        if RETURN_BLOCK:
            if actor == 1:
                out_scratch = tl.zeros((64,), tl.int32)
                raw.call(
                    "ascend_megamoe_stream_dispatch_output",
                    OutputRequests,
                    OutputAssignments,
                    epoch,
                    AIVS,
                    1,
                    WORLD * triton.cdiv(T, RM) * (H // RN),
                    16,
                    out=out_scratch,
                )
        if is_worker:
            _split_queue_vector_worker(
                QueueFlags,
                TaskMeta,
                MergedHeaders,
                Ring,
                Activation,
                Errors,
                Control,
                LocalSlots,
                epoch,
                worker,
                H,
                I,
                WORLD,
                COMPUTE,
                BM,
                BN,
                POOL_ROWS,
                WORLD * T * K,
                FUSED_G1,
                Progress,
                T * K,
                ATOMIC_PARTIAL,
                K,
                RETURN_BLOCK,
                RETURN_CHUNKS,
            )
        if RETURN_BLOCK:
            sm = tl.arange(0, RM)
            sn = tl.arange(0, RN)
            nrows: tl.constexpr = triton.cdiv(T, RM)
            ncols: tl.constexpr = H // RN
            if actor != 1:
                previous = tl.full((), -1, tl.int32)
                sequence = tl.full((), 1, tl.int64)
                active = tl.full((), True, tl.int1)
                while active:
                    ticket = epoch << 32 | sequence
                    ack = tl.zeros((1,), tl.int64)
                    ack = raw.call(
                        "ascend_megamoe_signal",
                        ticket,
                        OutputRequests + actor * 16,
                        out=ack,
                    )
                    out_ctl = SendControl + actor * 16
                    raw.call(
                        "ascend_megamoe_stream_wait_assignment",
                        OutputAssignments + actor * 16,
                        ticket,
                        out_ctl,
                    )
                    first_task = tl.load(out_ctl, volatile=True).to(tl.int32)
                    end_task = tl.load(out_ctl + 1, volatile=True).to(tl.int32)
                    active = first_task < end_task
                    for assigned_task in range(first_task, end_task):
                        source = (assigned_task // (nrows * ncols)).to(tl.int32)
                        row_tile = assigned_task // ncols % nrows
                        chunk = row_tile * RM // RETURN_BLOCK
                        bucket = source * RETURN_CHUNKS + chunk
                        if bucket != previous:
                            for peer in tl.static_range(WORLD):
                                if source == peer:
                                    raw.call(
                                        "ascend_megamoe_stream_wait_chunk",
                                        PeerChunkCounts[peer]
                                        + RANK * RETURN_CHUNKS
                                        + chunk,
                                        LocalFlags + peer * 16,
                                        Progress + bucket * COMPUTE * 2 * 16,
                                        Errors,
                                        epoch,
                                        WORLD,
                                        COMPUTE,
                                    )
                            previous = bucket
                        row = row_tile * RM + sm
                        col = assigned_task % ncols * RN + sn
                        acc = _combine_slots(
                            LocalSlots, source, row, col, T, H, SLOT_TOPK
                        )
                        for peer in tl.static_range(WORLD):
                            if source == peer:
                                tl.store(
                                    PeerReturns[peer]
                                    + (RANK * C + row[:, None].to(tl.int64)) * H
                                    + col[None, :],
                                    acc,
                                    (row < T)[:, None],
                                )
                    sequence += 1
    if not RETURN_BLOCK:
        tle.dsa.ascend.sync_block_all("all", 13)
        with scope(core_mode="vector"):
            tile_actor = pid * 2 + tle.dsa.ascend.sub_vec_id()
            sm = tl.arange(0, RM)
            sn = tl.arange(0, RN)
            nrows: tl.constexpr = triton.cdiv(T, RM)
            ncols: tl.constexpr = H // RN
            for return_tile in range(tile_actor, WORLD * nrows * ncols, AIVS):
                source = return_tile // (nrows * ncols)
                row = return_tile // ncols % nrows * RM + sm
                col = return_tile % ncols * RN + sn
                acc = _combine_slots(LocalSlots, source, row, col, T, H, SLOT_TOPK)
                for peer in tl.static_range(WORLD):
                    if source == peer:
                        tl.store(
                            PeerReturns[peer]
                            + (RANK * C + row[:, None].to(tl.int64)) * H
                            + col[None, :],
                            acc,
                            (row < T)[:, None],
                        )
    tle.dsa.ascend.sync_block_all("all", 12)
    with scope(core_mode="vector"):
        combine_epoch = _read_epoch(Epoch)
        if pid == 0:
            if tle.dsa.ascend.sub_vec_id() == 0:
                for peer in tl.static_range(WORLD):
                    combine_token = tl.zeros((1,), tl.int64)
                    combine_token = raw.call(
                        "ascend_megamoe_signal",
                        combine_epoch,
                        PeerFlags[peer] + (WORLD + RANK) * 16,
                        out=combine_token,
                    )
                    tl.store(
                        Errors + (WORLD + COMPUTE + peer) * 16,
                        (tl.sum(combine_token, 0) != combine_epoch).to(tl.int64),
                    )
        completed = tl.zeros((1,), tl.int64)
        completed = raw.call(
            "ascend_megamoe_wait_many",
            LocalFlags + WORLD * 16,
            combine_epoch,
            WORLD,
            out=completed,
        )
        fault_idx = tl.arange(0, triton.next_power_of_2(WORLD + COMPUTE))
        faults = tl.load(Errors + fault_idx * 16, fault_idx < WORLD + COMPUTE, 0)
        failed = (tl.sum(completed, 0) != combine_epoch) | (
            tl.sum(faults.to(tl.int32), 0) != 0
        )
        out_actor = pid * 2 + tle.dsa.ascend.sub_vec_id()
        if LOGICAL_H == H:
            out_row = tl.arange(0, 16)
            out_col = tl.arange(0, 256)
            for tile in range(out_actor, triton.cdiv(OUTPUT_T, 16) * (H // 256), AIVS):
                row = tile // (H // 256) * 16 + out_row
                h = tile % (H // 256) * 256 + out_col
                acc = tl.full((16, 256), 0, tl.float32)
                for slot in tl.static_range(WORLD):
                    ptr = Return + (slot * C + row[:, None].to(tl.int64)) * H
                    acc += tl.load(
                        ptr + h[None, :], ((row < OUTPUT_T) & ~failed)[:, None], 0
                    )
                tl.store(
                    Output + row[:, None].to(tl.int64) * H + h[None, :],
                    tl.where(failed, float("nan"), acc),
                    (row < OUTPUT_T)[:, None],
                )
        else:
            offset = tl.arange(0, 1024)
            for tile in range(out_actor, triton.cdiv(OUTPUT_T * LOGICAL_H, 1024), AIVS):
                pos = tile.to(tl.int64) * 1024 + offset
                flat_row, flat_col = pos // LOGICAL_H, pos % LOGICAL_H
                flat_acc = tl.full((1024,), 0, tl.float32)
                for slot in tl.static_range(WORLD):
                    ptr = Return + (slot * C + flat_row) * H + flat_col
                    flat_acc += tl.load(ptr, (pos < OUTPUT_T * LOGICAL_H) & ~failed, 0)
                tl.store(
                    Output + pos,
                    tl.where(failed, float("nan"), flat_acc),
                    pos < OUTPUT_T * LOGICAL_H,
                )
    tle.dsa.ascend.sync_block_all("all", 14)
    with scope(core_mode="vector"):
        if pid == 0:
            if tle.dsa.ascend.sub_vec_id() == 0:
                release_epoch = _read_epoch(Epoch)
                for peer in tl.static_range(WORLD):
                    release_token = tl.zeros((1,), tl.int64)
                    release_token = raw.call(
                        "ascend_megamoe_signal",
                        release_epoch,
                        PeerFlags[peer] + (2 * WORLD + RANK) * 16,
                        out=release_token,
                    )
                    tl.store(
                        Errors + (WORLD + COMPUTE + peer) * 16,
                        (tl.sum(release_token, 0) != release_epoch).to(tl.int64),
                    )
