# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""gfx938 peer addressing, epoch barriers and W6 tile reads."""

import triton
import triton.language as tl


@triton.jit
def _peer_i32(table, pe):
    return tl.load(table + pe).to(tl.pointer_type(tl.int32))


@triton.jit
def _peer_bf16(table, pe):
    return tl.load(table + pe).to(tl.pointer_type(tl.bfloat16))


@triton.jit
def _publish_epoch(released, epoch, proposed):
    """Publish one immutable success/abort decision for an epoch."""

    observed = tl.atomic_add(
        released,
        0,
        sem="acquire",
        scope="sys",
    )
    if tl.abs(observed) < epoch:
        previous = tl.atomic_cas(
            released,
            observed,
            proposed,
            sem="acq_rel",
            scope="sys",
        )
        observed = tl.where(previous == observed, proposed, previous)
    return observed


@triton.jit
def _local_epoch_barrier(
    done,
    released,
    sync_status,
    epoch,
    PHASE: tl.constexpr,
    NCTA: tl.constexpr,
    NCTA_POW2: tl.constexpr,
    MAX_SPINS: tl.constexpr,
):
    """Fail-closed grid barrier for a cooperative HIP launch.

    Cooperative launch guarantees that every CTA is resident.  Both leader
    and follower waits remain bounded because gfx936 HCU can stall on an
    unbounded dynamic loop.  The release slot is a one-way epoch state:
    ``+epoch`` means success and ``-epoch`` means abort.  CAS prevents a late
    publisher from replacing the decision made by an earlier timeout.
    """

    pid = tl.program_id(0)
    # A release atomic only orders writes performed by the executing lane.
    # Converge every warp in this CTA before publishing its grid arrival so
    # that consumers cannot observe ``done`` before peer-warp stores finish.
    tl.debug_barrier()
    tl.atomic_xchg(
        done + PHASE * NCTA + pid,
        epoch,
        sem="release",
        scope="sys",
    )
    if pid == 0:
        ctas = tl.arange(0, NCTA_POW2)
        live = ctas < NCTA
        observed = tl.atomic_add(
            done + PHASE * NCTA + ctas,
            0,
            mask=live,
            sem="acquire",
            scope="sys",
        )
        minimum = tl.min(tl.where(live, observed, epoch), axis=0)
        spins = 0
        while (minimum < epoch) & (spins < MAX_SPINS):
            observed = tl.atomic_add(
                done + PHASE * NCTA + ctas,
                0,
                mask=live,
                sem="acquire",
                scope="sys",
            )
            minimum = tl.min(tl.where(live, observed, epoch), axis=0)
            spins += 1
        arrived = minimum >= epoch
        if not arrived:
            tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
        decision = _publish_epoch(
            released + PHASE,
            epoch,
            tl.where(arrived, epoch, -epoch),
        )
    else:
        decision = tl.atomic_add(
            released + PHASE,
            0,
            sem="acquire",
            scope="sys",
        )
        spins = 0
        while (tl.abs(decision) < epoch) & (spins < MAX_SPINS):
            decision = tl.atomic_add(
                released + PHASE,
                0,
                sem="acquire",
                scope="sys",
            )
            spins += 1
        if tl.abs(decision) < epoch:
            decision = _publish_epoch(released + PHASE, epoch, -epoch)
    success = decision == epoch
    if not success:
        tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
    # The acquire decision is observed by one scalar control path.  Converge
    # the CTA again before any warp consumes the next phase or exits on abort.
    tl.debug_barrier()
    return success


@triton.jit
def _rank_epoch_barrier(
    flag_table,
    done,
    released,
    rank_released,
    sync_status,
    epoch,
    LOCAL_PHASE: tl.constexpr,
    RANK_PHASE: tl.constexpr,
    MY_PE: tl.constexpr,
    NPES: tl.constexpr,
    NPES_POW2: tl.constexpr,
    NCTA: tl.constexpr,
    NCTA_POW2: tl.constexpr,
    MAX_SPINS: tl.constexpr,
):
    """Publish all preceding peer traffic and wait for every rank."""

    if NCTA == 1:
        # There is no grid rendezvous for a single CTA, but every warp must
        # still finish its preceding stores before CTA 0 publishes rank-ready.
        tl.debug_barrier()
        local_ready = True
    else:
        local_ready = _local_epoch_barrier(
            done,
            released,
            sync_status,
            epoch,
            LOCAL_PHASE,
            NCTA,
            NCTA_POW2,
            MAX_SPINS,
        )
    if not local_ready:
        return False
    pid = tl.program_id(0)
    if pid == 0:
        for peer in tl.static_range(0, NPES):
            # The HCU/DUSHMEM probe for this environment established the
            # release/acquire protocol with 32-bit system-scope atomics.  Keep
            # the production barrier on that proven representation instead of
            # relying on unverified gfx936 i64 atomic lowering.
            remote_flags = _peer_i32(flag_table, peer)
            tl.atomic_xchg(
                remote_flags + RANK_PHASE * NPES + MY_PE,
                epoch,
                sem="release",
                scope="sys",
            )
        local_flags = _peer_i32(flag_table, MY_PE)
        peers = tl.arange(0, NPES_POW2)
        live = peers < NPES
        observed = tl.atomic_add(
            local_flags + RANK_PHASE * NPES + peers,
            0,
            mask=live,
            sem="acquire",
            scope="sys",
        )
        minimum = tl.min(tl.where(live, observed, epoch), axis=0)
        aborted = tl.max(
            tl.where(live & (observed == -epoch), 1, 0),
            axis=0,
        )
        spins = 0
        while (minimum < epoch) & (aborted == 0) & (spins < MAX_SPINS):
            observed = tl.atomic_add(
                local_flags + RANK_PHASE * NPES + peers,
                0,
                mask=live,
                sem="acquire",
                scope="sys",
            )
            minimum = tl.min(tl.where(live, observed, epoch), axis=0)
            aborted = tl.max(
                tl.where(live & (observed == -epoch), 1, 0),
                axis=0,
            )
            spins += 1
        peers_ready = (minimum >= epoch) & (aborted == 0)
        if not peers_ready:
            tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
            for peer in tl.static_range(0, NPES):
                remote_flags = _peer_i32(flag_table, peer)
                tl.atomic_xchg(
                    remote_flags + RANK_PHASE * NPES + MY_PE,
                    -epoch,
                    sem="release",
                    scope="sys",
                )
        decision = _publish_epoch(
            rank_released + RANK_PHASE,
            epoch,
            tl.where(peers_ready, epoch, -epoch),
        )
        success = decision == epoch
        if not success:
            tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
            for peer in tl.static_range(0, NPES):
                remote_flags = _peer_i32(flag_table, peer)
                tl.atomic_xchg(
                    remote_flags + RANK_PHASE * NPES + MY_PE,
                    -epoch,
                    sem="release",
                    scope="sys",
                )
    else:
        decision = tl.atomic_add(
            rank_released + RANK_PHASE,
            0,
            sem="acquire",
            scope="sys",
        )
        spins = 0
        while (tl.abs(decision) < epoch) & (spins < MAX_SPINS):
            decision = tl.atomic_add(
                rank_released + RANK_PHASE,
                0,
                sem="acquire",
                scope="sys",
            )
            spins += 1
        if tl.abs(decision) < epoch:
            decision = _publish_epoch(
                rank_released + RANK_PHASE,
                epoch,
                -epoch,
            )
        success = decision == epoch
        if not success:
            tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
    # Release all warps together after the rank decision becomes visible.
    tl.debug_barrier()
    return success


@triton.jit
def _w6_tile(
    base,
    expert,
    k0,
    nblock,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
):
    # A contiguous strip of w6 covers one 64-channel K group.
    volume: tl.constexpr = 64 * WIDTH
    offset = expert.to(tl.int64) * (N * K) + (k0 // 64) * (64 * N) + nblock * volume
    flat = tl.load(base + offset + tl.arange(0, volume))
    return flat.reshape(WIDTH // 16, 4, 16, 16).permute(1, 3, 0, 2).reshape(64, WIDTH)
