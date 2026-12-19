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

from pathlib import Path

import triton
import triton.language as tl
from triton.language import core

TRANSPORT_EXTERN_LIBS = {
    "megapreattention_fences": str(
        Path(__file__).with_name("_megapreattention_fences.ll")
    )
}


@core.extern
def _release_system(lane, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [lane],
        {(tl.int32,): ("megapreattention_release_system", tl.int32)},
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def _acquire_system(lane, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [lane],
        {(tl.int32,): ("megapreattention_acquire_system", tl.int32)},
        is_pure=False,
        _semantic=_semantic,
    )


@triton.jit
def _observe_epoch(address, epoch):
    # A compare-and-swap with identical expected and desired values is a
    # coherent read on the peer mapping. A plain load can be cached or hoisted.
    seen = tl.atomic_cas(address, epoch, epoch, sem="relaxed", scope="sys")
    # The entry handshake keeps peers within one launch of each other.
    # Compare modulo 2**32 so crossing INT_MAX cannot expose stale data.
    while (seen.to(tl.uint32) - epoch.to(tl.uint32)).to(tl.int32) < 0:
        seen = tl.atomic_cas(address, epoch, epoch, sem="relaxed", scope="sys")


@triton.jit
def _wait_chunk(
    signals, owner, chunk, epoch, CHUNKS: tl.constexpr, WARPS: tl.constexpr
):
    _observe_epoch(signals + owner * CHUNKS + chunk, epoch)
    _acquire_system(tl.arange(0, WARPS * 32))
    tl.debug_barrier()


@triton.jit
def _enter_transport_epoch(signal_ptrs, rank, lane, epoch, threads, TP: tl.constexpr):
    # Arrival at a new invocation proves that the previous invocation on
    # this rank finished reading its inbox. Publish before waiting on peers.
    local_signals = tl.load(signal_ptrs + rank).to(tl.pointer_type(tl.int32))
    _release_system(threads)
    tl.debug_barrier()
    previous = (epoch.to(tl.uint32) - 1).to(tl.int32)
    tl.atomic_cas(local_signals + lane, previous, epoch, sem="release", scope="sys")
    for step in tl.static_range(1, TP):
        peer = (rank + step) % TP
        remote_signals = tl.load(signal_ptrs + peer).to(tl.pointer_type(tl.int32))
        _observe_epoch(remote_signals + lane, epoch)
    _acquire_system(threads)
    tl.debug_barrier()


@triton.jit
def _publish_chunk(
    signal_ptrs,
    rank,
    chunk,
    epoch,
    threads,
    TP: tl.constexpr,
    COMM: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    _release_system(threads)
    tl.debug_barrier()
    for step in tl.static_range(1, TP):
        peer = (rank + step) % TP
        remote_signals = tl.load(signal_ptrs + peer).to(tl.pointer_type(tl.int32))
        ready = remote_signals + COMM + rank * CHUNKS + chunk
        previous = (epoch.to(tl.uint32) - 1).to(tl.int32)
        tl.atomic_cas(ready, previous, epoch, sem="release", scope="sys")


@triton.jit
def _send_shards(
    hidden,
    inbox_ptrs,
    signal_ptrs,
    rank,
    lane,
    epoch,
    TP: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    PADDED_L: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    COMM: tl.constexpr,
    WARPS: tl.constexpr,
):
    CHUNKS: tl.constexpr = tl.cdiv(PADDED_L, CHUNK_ROWS)
    CHUNK_ELEMENTS: tl.constexpr = CHUNK_ROWS * H
    # Smaller copy blocks reduce contention with projection on the TP4
    # path that fans each 2048-wide shard out to three peers.
    SMALL_COPY: tl.constexpr = TP == 4 and H == 2048 and WARPS == 8
    COPY_BLOCK: tl.constexpr = (
        2048 if SMALL_COPY else (32 if WARPS == 8 else 8) * WARPS * 32
    )
    threads = tl.arange(0, WARPS * 32)

    _enter_transport_epoch(signal_ptrs, rank, lane, epoch, threads, TP)

    indices = tl.arange(0, COPY_BLOCK)
    for chunk in range(lane, CHUNKS, COMM):
        for block in range(tl.cdiv(CHUNK_ELEMENTS, COPY_BLOCK)):
            within_chunk = block * COPY_BLOCK + indices
            local_elements = chunk.to(tl.int64) * CHUNK_ELEMENTS + within_chunk
            in_chunk = within_chunk < CHUNK_ELEMENTS
            payload = tl.load(
                hidden + local_elements,
                mask=in_chunk & (local_elements < L * H),
                other=0,
            )
            dst_elements = rank.to(tl.int64) * PADDED_L * H + local_elements
            for step in tl.static_range(1, TP):
                peer = (rank + step) % TP
                inbox_address = tl.load(inbox_ptrs + peer)
                # Annotate the pointer after the integer cast to keep vector
                # stores. Peer pages, shard and block offsets are 8-aligned.
                inbox = tl.multiple_of(
                    inbox_address.to(tl.pointer_type(tl.bfloat16)), 16
                )
                tl.store(
                    tl.max_contiguous(tl.multiple_of(inbox + dst_elements, 8), 8),
                    payload,
                    mask=in_chunk & (local_elements < PADDED_L * H),
                )

        # Fence every writing lane and join the CTA before publishing the
        # chunk. The ready CAS is issued by one lane per destination.
        _publish_chunk(signal_ptrs, rank, chunk, epoch, threads, TP, COMM, CHUNKS)
