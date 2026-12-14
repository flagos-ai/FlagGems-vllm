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

import math
from dataclasses import dataclass
from threading import Lock
from weakref import WeakKeyDictionary, ref

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._mthreads.ops._megapreattention_transport import (
    TRANSPORT_EXTERN_LIBS,
    _send_shards,
    _wait_chunk,
)

# Older FlagTree builds resolve language symbols while scanning even
# constexpr-disabled branches, before checking whether TME will be used.
try:
    from triton.experimental.tle import language as tle
except ImportError:
    tle = None

try:
    from triton.experimental.tle import is_tle_supported
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    is_tle_supported = TensorDescriptor = None


_TLE_PRIMITIVES = (
    "pipe",
    "pipe.reader",
    "pipe.reader.wait",
    "pipe.reader.release",
    "pipe.writer",
    "pipe.writer.acquire",
    "pipe.writer.commit",
    "gpu.alloc",
    "gpu.copy",
    "gpu.wgmma",
    "gpu.wgmma_wait",
)


def _supports_tle():
    return (
        tle is not None
        and is_tle_supported is not None
        and is_tle_supported(_TLE_PRIMITIVES)
    )


@triton.jit
def _store_output(
    acc,
    rows,
    valid,
    packed_head,
    positions,
    q_norm,
    k_norm,
    rope,
    cache,
    slots,
    query,
    key,
    value,
    gate,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    POS_AXIS,
    POS_TOKEN,
    ROPE_ROW,
    SLOT_TOKEN,
    CACHE_BLOCK,
    CACHE_HEAD,
    CACHE_TOKEN,
    CACHE_DIM,
    CACHE_BLOCK_SIZE: tl.constexpr,
    SECTION_Y: tl.constexpr,
    SECTION_Z: tl.constexpr,
    EPS: tl.constexpr,
    BM: tl.constexpr,
):
    dims = tl.arange(0, 256)
    raw = acc.to(tl.bfloat16)

    if packed_head < 2 * Q_HEADS and packed_head % 2 == 1:
        tl.store(
            gate
            + rows[:, None] * (Q_HEADS * 256)
            + packed_head // 2 * 256
            + dims[None, :],
            raw,
            mask=valid[:, None],
        )
    else:
        is_key = (packed_head >= 2 * Q_HEADS) & (packed_head < 2 * Q_HEADS + KV_HEADS)
        is_value = packed_head >= 2 * Q_HEADS + KV_HEADS
        if is_value:
            result = raw
        else:
            # Match the BF16 projection and RMSNorm rounding boundaries.
            x = raw.to(tl.float32)
            # Accumulate lane-local squares before the 32-lane reduction.
            squares = (x * x).reshape(BM, 8, 32)
            scale = tl.rsqrt(tl.sum(tl.sum(squares, 1), 1) / 256.0 + EPS)
            norm = tl.load(tl.where(is_key, k_norm, q_norm) + dims).to(tl.float32)
            normalized = (x * scale[:, None] * (norm[None, :] + 1)).to(tl.bfloat16)

            frequency = tl.arange(0, 32)
            axis = tl.where(
                (frequency % 3 == 1) & (frequency < 3 * SECTION_Y),
                1,
                tl.where((frequency % 3 == 2) & (frequency < 3 * SECTION_Z), 2, 0),
            )
            pos = tl.load(
                positions + axis[None, :] * POS_AXIS + rows[:, None] * POS_TOKEN,
                mask=valid[:, None],
                other=0,
            )
            rope_offset = pos * ROPE_ROW + frequency[None, :]
            cos = tl.load(rope + rope_offset).to(tl.float32)
            sin = tl.load(rope + rope_offset + 32).to(tl.float32)
            low128, high128 = tl.split(normalized.reshape(BM, 2, 128).permute(0, 2, 1))
            low64, high64 = tl.split(low128.reshape(BM, 2, 64).permute(0, 2, 1))
            first, second = tl.split(low64.reshape(BM, 2, 32).permute(0, 2, 1))
            first = first.to(tl.float32)
            second = second.to(tl.float32)
            out_first = (first * cos - second * sin).to(tl.bfloat16)
            out_second = (second * cos + first * sin).to(tl.bfloat16)
            rotated = tl.join(out_first, out_second).permute(0, 2, 1).reshape(BM, 64)
            low = tl.join(rotated, high64).permute(0, 2, 1).reshape(BM, 128)
            result = tl.join(low, high128).permute(0, 2, 1).reshape(BM, 256)

        if is_key or is_value:
            head = packed_head - 2 * Q_HEADS - tl.where(is_value, KV_HEADS, 0)
            dst = tl.where(is_value, value, key)
            tl.store(
                dst + rows[:, None] * (KV_HEADS * 256) + head * 256 + dims[None, :],
                result,
                mask=valid[:, None],
            )
            slot = tl.load(slots + rows * SLOT_TOKEN, mask=valid, other=-1)
            cache_offset = (
                (slot // CACHE_BLOCK_SIZE)[:, None] * CACHE_BLOCK
                + head * CACHE_HEAD
                + (slot % CACHE_BLOCK_SIZE)[:, None] * CACHE_TOKEN
                + (dims[None, :] + tl.where(is_value, 256, 0)) * CACHE_DIM
            )
            tl.store(
                cache + cache_offset, result, mask=((valid) & (slot >= 0))[:, None]
            )
        else:
            tl.store(
                query
                + rows[:, None] * (Q_HEADS * 256)
                + packed_head // 2 * 256
                + dims[None, :],
                result,
                mask=valid[:, None],
            )


@triton.jit
def _claim_compute(counter, stop, STEP: tl.constexpr):
    """Claim STEP single-head units, leaving the counter unchanged at stop."""
    next_task = tl.atomic_cas(counter, stop, stop, sem="relaxed", scope="gpu")
    assigned = stop
    while next_task < stop:
        seen = tl.atomic_cas(
            counter, next_task, next_task + STEP, sem="relaxed", scope="gpu"
        )
        if seen == next_task:
            assigned = next_task
            next_task = stop
        else:
            next_task = seen
    return assigned


@triton.jit(do_not_specialize=["rank"])
def _single_kernel(
    hidden,
    weight,
    inbox,
    hidden_desc,
    weight_desc,
    inbox_desc,
    inbox_ptrs,
    signal_ptrs,
    signals,
    ticket,
    compute_queues,
    positions,
    q_norm,
    k_norm,
    rope,
    cache,
    slots,
    query,
    key,
    value,
    gate,
    rank,
    TP: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    POS_AXIS,
    POS_TOKEN,
    ROPE_ROW,
    SLOT_TOKEN,
    CACHE_BLOCK,
    CACHE_HEAD,
    CACHE_TOKEN,
    CACHE_DIM,
    CACHE_BLOCK_SIZE: tl.constexpr,
    SECTION_Y: tl.constexpr,
    SECTION_Z: tl.constexpr,
    EPS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    COMM: tl.constexpr,
    COMPUTE: tl.constexpr,
    WARPS: tl.constexpr,
    USE_TME: tl.constexpr,
    LOCAL_TME: tl.constexpr,
    HEADS_PER_TILE: tl.constexpr,
    DYNAMIC_COMPUTE: tl.constexpr,
):
    tl.static_assert(
        HEADS_PER_TILE == 1
        or (DYNAMIC_COMPUTE and USE_TME and LOCAL_TME and L % BM == 0)
    )
    if USE_TME:
        a_slots = tle.gpu.alloc(
            (1, BM, BK),
            tl.bfloat16,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=True,
        )
        b_slots = tle.gpu.alloc(
            (1, 256, BK),
            tl.bfloat16,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=True,
        )
        if HEADS_PER_TILE == 2:
            b_next = tle.gpu.alloc(
                (1, 256, BK),
                tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=True,
            )
            pipe = tle.pipe(
                capacity=1,
                scope="cta",
                a=a_slots,
                b=b_slots,
                next_b=b_next,
            )
        else:
            pipe = tle.pipe(capacity=1, scope="cta", a=a_slots, b=b_slots)
        writer = pipe.writer()
        reader = pipe.reader()
    GRID: tl.constexpr = COMM + COMPUTE
    # Assign the first admitted CTAs to communication, regardless of launch
    # order. The monotonically increasing ticket also sequences Graph replays.
    claim = tl.atomic_add(ticket, 1, sem="relaxed", scope="gpu")
    lane = (claim % GRID).to(tl.int32)
    generation = claim // GRID
    epoch = (generation + 1).to(tl.int32)
    M_TILES: tl.constexpr = tl.cdiv(L, BM)
    PADDED_L: tl.constexpr = M_TILES * BM
    CHUNKS: tl.constexpr = tl.cdiv(PADDED_L, CHUNK_ROWS)
    PACKED_HEADS: tl.constexpr = 2 * (Q_HEADS + KV_HEADS)
    if lane < COMM:
        _send_shards(
            hidden,
            inbox_ptrs,
            signal_ptrs,
            rank,
            lane,
            epoch,
            TP,
            L,
            H,
            PADDED_L,
            CHUNK_ROWS,
            COMM,
            WARPS,
        )
    if DYNAMIC_COMPUTE or lane >= COMM:
        k_tiles: tl.constexpr = tl.cdiv(H, BK)
        # The workspace counters are independent of rank-local alignment.
        # Both paired and unpaired CTAs reserve work in single-head units.
        local_work: tl.constexpr = M_TILES * PACKED_HEADS
        phase = 0
        # Give local projection priority. On the long-sequence path the transport
        # CTAs join the same queues when their sends finish, reclaiming MPs
        # without a second wave of preassigned computation CTAs.
        for stage in range(2 if DYNAMIC_COMPUTE else TP):
            if DYNAMIC_COMPUTE:
                work = tl.where(stage == 0, local_work, local_work * (TP - 1))
                begin = generation * work
                stop = begin + work
                counter = compute_queues + stage
                position = _claim_compute(counter, stop, HEADS_PER_TILE)
            else:
                stop = local_work
                position = lane - COMM
            while position < stop:
                if DYNAMIC_COMPUTE:
                    task = (position - begin).to(tl.int32) // HEADS_PER_TILE
                    owner = tl.where(
                        stage == 0, rank, (rank + 1 + task % (TP - 1)) % TP
                    )
                    task = tl.where(stage == 0, task, task // (TP - 1))
                else:
                    owner = (rank + stage) % TP
                    task = position
                # Adjacent CTAs share a weight tile across rows.
                shard_row = (task % M_TILES) * BM
                packed_head = task // M_TILES * HEADS_PER_TILE
                shard_rows = shard_row + tl.arange(0, BM)
                rows = owner.to(tl.int64) * L + shard_rows
                valid = shard_rows < L
                if owner != rank:
                    _wait_chunk(
                        signals + COMM,
                        owner,
                        shard_row // CHUNK_ROWS,
                        epoch,
                        CHUNKS,
                        WARPS,
                    )

                acc = tl.full((BM, 256), 0, tl.float32)
                if HEADS_PER_TILE == 2:
                    next_acc = tl.full((BM, 256), 0, tl.float32)
                use_tme = (owner != rank) | (
                    LOCAL_TME & ((L % BM == 0) | (shard_row + BM <= L))
                )
                if USE_TME and use_tme:
                    # Keep a single live shared slot per persistent CTA. MP31
                    # must retire SQMMA reads before reusing this tile.
                    for step in tl.range(0, k_tiles, num_stages=1):
                        slot = writer.acquire(phase + step)
                        if LOCAL_TME and owner == rank:
                            tle.gpu.copy(
                                hidden_desc,
                                slot.a,
                                (BM, BK),
                                (shard_row, step * BK),
                            )
                        else:
                            tle.gpu.copy(
                                inbox_desc,
                                slot.a,
                                (BM, BK),
                                (owner * PADDED_L + shard_row, step * BK),
                            )
                        tle.gpu.copy(
                            weight_desc,
                            slot.b,
                            (256, BK),
                            (packed_head * 256, step * BK),
                        )
                        if HEADS_PER_TILE == 2:
                            tle.gpu.copy(
                                weight_desc,
                                slot.next_b,
                                (256, BK),
                                ((packed_head + 1) * 256, step * BK),
                            )
                        writer.commit(phase + step)
                        read_step = phase + step
                        ready = reader.wait(read_step)
                        acc = tle.gpu.wgmma(
                            ready.slot.a, ready.slot.b, acc, trans_b=True
                        )
                        if HEADS_PER_TILE == 2:
                            next_acc = tle.gpu.wgmma(
                                ready.slot.a,
                                ready.slot.next_b,
                                next_acc,
                                trans_b=True,
                            )
                        acc = tle.gpu.wgmma_wait(0, acc)
                        if HEADS_PER_TILE == 2:
                            next_acc = tle.gpu.wgmma_wait(0, next_acc)
                        reader.release(read_step)
                    phase += k_tiles
                else:
                    source = tl.where(
                        owner == rank, hidden, inbox + owner.to(tl.int64) * PADDED_L * H
                    )
                    cols = (packed_head * 256 + tl.arange(0, 256)).to(tl.int64)
                    for k_tile in range(k_tiles):
                        inner = k_tile * BK + tl.arange(0, BK)
                        a = tl.load(
                            source
                            + shard_rows.to(tl.int64)[:, None] * H
                            + inner[None, :],
                            mask=valid[:, None] & (inner[None, :] < H),
                            other=0,
                        )
                        b = tl.load(
                            weight + cols[None, :] * H + inner[:, None],
                            mask=inner[:, None] < H,
                            other=0,
                        )
                        acc = tl.dot(a, b, acc)
                if HEADS_PER_TILE == 2:
                    head_tiles = (acc, next_acc)
                else:
                    head_tiles = (acc,)
                for index in tl.static_range(0, HEADS_PER_TILE):
                    _store_output(
                        head_tiles[index],
                        rows,
                        valid,
                        packed_head + index,
                        positions,
                        q_norm,
                        k_norm,
                        rope,
                        cache,
                        slots,
                        query,
                        key,
                        value,
                        gate,
                        Q_HEADS,
                        KV_HEADS,
                        POS_AXIS,
                        POS_TOKEN,
                        ROPE_ROW,
                        SLOT_TOKEN,
                        CACHE_BLOCK,
                        CACHE_HEAD,
                        CACHE_TOKEN,
                        CACHE_DIM,
                        CACHE_BLOCK_SIZE,
                        SECTION_Y,
                        SECTION_Z,
                        EPS,
                        BM,
                    )
                if DYNAMIC_COMPUTE:
                    position = _claim_compute(counter, stop, HEADS_PER_TILE)
                else:
                    position += COMPUTE


@dataclass(frozen=True)
class _Plan:
    block_m: int
    block_k: int
    warps: int
    use_tme: bool
    local_tme: bool
    heads_per_tile: int
    chunk_rows: int
    padded_rows: int
    comm: int
    compute: int
    dynamic_compute: bool
    local_work: int

    @property
    def geometry(self):
        chunks = triton.cdiv(self.padded_rows, self.chunk_rows)
        return self.comm, chunks, self.compute, self.local_work, self.dynamic_compute


def _plan(hidden, weight, tp, num_heads, num_kv_heads, packed_heads):
    local_tokens, hidden_size = hidden.shape
    tokens = local_tokens * tp
    has_tle = _supports_tle()

    # Fix the workspace geometry from group-wide shapes. Rank-local
    # alignment only selects the load implementation inside the launch.
    large_tile = tokens >= 4096 and local_tokens % 64 == 0 and hidden_size % 128 == 0
    dynamic_compute = (
        has_tle and large_tile and tp in (2, 4) and local_tokens % 128 == 0
    )
    long_tp4_35b = (
        dynamic_compute
        and tp == 4
        and hidden_size == 2048
        and tokens in (16384, 32768)
        and num_heads == 16
        and num_kv_heads == 2
    )
    tuned_27b = (
        dynamic_compute
        and tp == 4
        and hidden_size == 5120
        and num_heads == 24
        and num_kv_heads == 4
        and tokens == 8192
    )
    if dynamic_compute:
        block_m, block_k, warps = 128, 64, 8
        chunk_rows, comm_limit = 128, 8 if tp == 2 else 16
        if long_tp4_35b:
            comm_limit = 24
        if (
            tp == 2
            and hidden_size == 5120
            and tokens == 4096
            and num_heads == 24
            and num_kv_heads == 4
        ):
            # Use the narrower row tile for the wide BF16 projection.
            block_m = 64
        # Avoid the MP31 BF16 mismatch observed with BM128/BK64 on
        # long TP2 queues. Narrow K for smaller projections and narrow M
        # for wider projections, where the narrower K tile costs more.
        if tp == 2 and (local_tokens // block_m) * packed_heads > 576:
            if hidden_size <= 2048:
                block_k = 32
                if hidden_size == 2048 and tokens >= 16384:
                    # Four send CTAs leave more MPs for local projection.
                    comm_limit = 4
            else:
                block_m = 64
    elif large_tile:
        block_m, block_k, warps = 64, 128, 8
        chunk_rows, comm_limit, compute_limit = 128, 16, 104
    else:
        block_m, block_k, warps = 32 if tokens >= 512 else 16, 64, 4
        chunk_rows, comm_limit, compute_limit = 4 * block_m, 24, 96
    aligned_hidden = hidden.data_ptr() % 16 == 0
    use_tme = (
        has_tle
        and tokens >= 512
        and weight.data_ptr() % 16 == 0
        and (not large_tile or aligned_hidden)
    )
    local_tme = use_tme and aligned_hidden
    pair_heads = tuned_27b and local_tme
    heads_per_tile = 2 if pair_heads else 1
    if pair_heads:
        # SQMMA reuses A for two B tiles. The ordinary projection and
        # transport remain valid on ranks without aligned TME inputs.
        warps = 16
    if (
        use_tme
        and dynamic_compute
        and tp == 2
        and hidden_size == 2048
        and block_k == 32
    ):
        # Keep the same shared-memory footprint while halving the number
        # of K steps. Reuse the tile only after its SQMMA has completed.
        block_k, warps = 64, 16
    m_tiles = triton.cdiv(local_tokens, block_m)
    padded_rows = m_tiles * block_m
    chunks = triton.cdiv(padded_rows, chunk_rows)
    comm = min(chunks, comm_limit)
    # Keep more projection tiles in flight on the tuned long sequences.
    programs = (
        80
        if long_tp4_35b
        or (tp == 2 and hidden_size == 5120 and tokens >= 16384 and block_m == 64)
        else 60
    )
    compute = (
        programs - comm
        if dynamic_compute
        else min(m_tiles * packed_heads, compute_limit)
    )
    return _Plan(
        block_m,
        block_k,
        warps,
        use_tme,
        local_tme,
        heads_per_tile,
        chunk_rows,
        padded_rows,
        comm,
        compute,
        dynamic_compute,
        m_tiles * packed_heads,
    )


class _Counters:
    """Each launch geometry has its own epoch, ready flags and task queues."""

    def __init__(self, group, device, flags):
        self.signals = symm.empty(flags, dtype=torch.int32, device=device)
        self.signals.zero_()
        self.ticket = torch.zeros((), dtype=torch.int64, device=device)
        self.compute_queues = torch.zeros(2, dtype=torch.int64, device=device)
        torch_device_fn.synchronize(device)
        self.handle = symm.rendezvous(self.signals, group=group)
        self.signal_ptrs = torch.tensor(
            self.handle.buffer_ptrs, dtype=torch.int64, device=device
        )


def _device_with_index(device):
    device = torch.device(device)
    if device.index is None:
        return torch.device(device.type, torch_device_fn.current_device())
    return device


class MegaPreAttentionWorkspace:
    """One ordered execution lane on one TP group and device.

    Warm all shapes on the execution stream, largest first, before capture.
    Capture may use a separate, ordered stream. Replay on the execution stream
    in the same order across ranks. If a worker runs eager warmup on a
    separate capture stream, give it its own workspace and synchronize that
    stream before replay. For dual batch overlap, isolate the microbatches
    and order launches across ranks. Separate buffers alone cannot guarantee
    forward progress when persistent kernels compete for the same MPs.
    Keep this owner alive until all dependent graphs have been destroyed, then
    call close() collectively before destroying the process group.
    """

    def __init__(self, group, device, *, max_bytes=384 << 20):
        self._group = ref(group)
        self.device = _device_with_index(device)
        self._lock = Lock()
        self.max_bytes = max_bytes
        self._stream = None
        self._captured = False
        self._closed = False
        self._counters = {}
        self._counter_bytes = 0
        self._inbox = self._handle = self.inbox_ptrs = None

    @property
    def allocated_bytes(self):
        """Tensor payloads retained by this lane, excluding allocator rounding."""
        if self._inbox is None:
            return 0
        return self._inbox.nbytes + self.inbox_ptrs.nbytes + self._counter_bytes

    def _prepare(self, group, device, rows, width, config):
        # Serialize first-use allocation and stream ownership across host threads.
        with self._lock:
            return self._prepare_locked(group, device, rows, width, config)

    def _prepare_locked(self, group, device, rows, width, config):
        if self._closed or self._group() is not group or self.device != device:
            raise RuntimeError(
                "MegaPreAttention workspace is closed or belongs to another group/device"
            )
        capturing = torch_device_fn.is_current_stream_capturing()
        stream = torch_device_fn.current_stream(device)
        if not capturing and self._stream is not None and self._stream != stream:
            raise RuntimeError(
                "use a separate MegaPreAttention workspace for each execution stream"
            )
        counters = self._counters.get(config)
        elements = group.size() * rows * width
        grow = self._inbox is None or self._inbox.numel() < elements
        if capturing and (grow or counters is None):
            raise RuntimeError(
                "warm up this MegaPreAttention shape before MUSA Graph capture"
            )
        if grow and self._captured:
            raise RuntimeError(
                "warm up the largest shape before capture or use a separate workspace"
            )
        if counters is None or grow:
            comm, chunks = config[:2]
            flags = comm + group.size() * chunks
            extra = 4 * flags + 8 * (group.size() + 3) if counters is None else 0
            inbox_bytes = 2 * elements if grow else self._inbox.nbytes
            required = inbox_bytes + 8 * group.size() + self._counter_bytes + extra
            if required > self.max_bytes or (
                counters is None and len(self._counters) >= 64
            ):
                raise RuntimeError("MegaPreAttention workspace capacity exceeded")
            if grow:
                if self._inbox is not None:
                    # Every peer must have finished using the old mapping.
                    torch_device_fn.synchronize(device)
                    dist.barrier(group=group)
                    self._inbox = self._handle = self.inbox_ptrs = None
                inbox = symm.empty(elements, dtype=torch.bfloat16, device=device)
                handle = symm.rendezvous(inbox, group=group)
                self.inbox_ptrs = torch.tensor(
                    handle.buffer_ptrs, dtype=torch.int64, device=device
                )
                self._inbox, self._handle = inbox, handle
            if counters is None:
                counters = _Counters(group, device, flags)
                self._counters[config] = counters
                self._counter_bytes += extra
            self._stream = stream
        if capturing:
            self._captured = True
        # Each sender waits for peer entry into this invocation before its
        # first store. Ordered streams retire all reads of the previous shape.
        return self._inbox[:elements].view(-1, width), counters

    def close(self):
        """Collectively release this lane after its last replay and graph reset."""
        if self._inbox is None:
            self._closed = True
            return
        group = self._group()
        with torch_device_fn.device(self.device):
            if torch_device_fn.is_current_stream_capturing():
                raise RuntimeError("cannot close a workspace during capture")
            torch_device_fn.synchronize(self.device)
            if group is not None:
                dist.barrier(group=group)
        self._counters.clear()
        self._inbox = self._handle = self.inbox_ptrs = None
        self._counter_bytes = 0
        self._closed = True


_default_workspaces = WeakKeyDictionary()


def release_workspace(group, device):
    """Call on all ranks after resetting the graphs using the default lane."""
    lanes = _default_workspaces.get(group)
    device = _device_with_index(device)
    if lanes and device in lanes:
        lanes[device].close()
        del lanes[device]


def megapreattention(
    hidden,
    weight,
    positions,
    q_norm,
    k_norm,
    cos_sin_cache,
    kv_cache,
    slot_mapping,
    group,
    *,
    num_heads,
    num_kv_heads,
    head_dim,
    rotary_dim,
    mrope_section,
    eps=1e-6,
    workspace=None,
):
    """Run BF16 gated QKV projection, Gemma RMSNorm/MRoPE and KV-cache update.

    TP2/4/8 ranks supply equal [local_tokens, hidden_size] shards. Head counts
    are global; the local weight packs interleaved Q/gate heads, then K and V.
    Each rank receives Q, K, V and the pre-activation gate for all tokens.
    K and V are also written in place to the last dimension of kv_cache.
    Negative slots are skipped. Other slots must be unique and in bounds,
    positions must index cos_sin_cache, and inputs may not alias kv_cache.
    Warm up all shapes before Graph capture. The default workspace is
    bounded to 384 MiB per group/device. Serialize its calls and Graph
    replays on the warmup stream in the same order across ranks. Pass a
    distinct MegaPreAttentionWorkspace for each concurrent execution lane.
    Reset graphs before collective release_workspace(group, device).
    """
    device = hidden.device
    if device.type != "musa" or head_dim != 256 or rotary_dim != 64:
        raise NotImplementedError(
            "MegaPreAttention requires MUSA, head_dim=256 and rotary_dim=64"
        )
    tp = group.size()
    if tp not in (2, 4, 8):
        raise NotImplementedError("MegaPreAttention requires TP2, TP4 or TP8")
    if hidden.ndim != 2:
        raise ValueError("hidden must be two-dimensional")
    local_tokens, hidden_size = hidden.shape
    if local_tokens <= 0 or hidden_size < 256 or hidden_size % 64:
        raise ValueError(
            "hidden requires positive local tokens and a width of at least 256 divisible by 64"
        )
    if (
        num_heads <= 0
        or num_heads % tp
        or num_kv_heads <= 0
        or max(num_kv_heads, tp) % min(num_kv_heads, tp)
    ):
        raise ValueError(
            "Q heads must shard evenly; KV heads must shard or replicate evenly"
        )
    sections = tuple(mrope_section)
    if (
        len(sections) != 3
        or any(not isinstance(x, int) or x < 0 for x in sections)
        or sum(sections) != 32
    ):
        raise ValueError(
            "mrope_section must contain three nonnegative integers summing to 32"
        )
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")

    tokens = local_tokens * tp
    q_heads = num_heads // tp
    kv_heads = max(1, num_kv_heads // tp)
    packed_heads = 2 * (q_heads + kv_heads)
    if any(
        x.dtype != torch.bfloat16 or x.device != device or x.requires_grad
        for x in (hidden, weight, q_norm, k_norm, cos_sin_cache, kv_cache)
    ):
        raise ValueError(
            "activation, weights and caches must be BF16 on the same MUSA device without gradients"
        )
    if (
        not hidden.is_contiguous()
        or not weight.is_contiguous()
        or weight.shape != (packed_heads * head_dim, hidden_size)
    ):
        raise ValueError(
            "hidden and packed weight must be contiguous with matching hidden widths"
        )
    if any(w.shape != (head_dim,) or not w.is_contiguous() for w in (q_norm, k_norm)):
        raise ValueError("norm weights must be contiguous vectors of length head_dim")
    if (
        positions.shape != (3, tokens)
        or slot_mapping.shape != (tokens,)
        or any(
            x.dtype != torch.int64 or x.device != device
            for x in (positions, slot_mapping)
        )
    ):
        raise ValueError(
            "positions and slot_mapping must be int64 tensors for all tokens on the input device"
        )
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[0] == 0
        or cos_sin_cache.shape[1] != rotary_dim
        or cos_sin_cache.stride(1) != 1
    ):
        raise ValueError(
            "cos_sin_cache must have shape [max_position, rotary_dim] with a contiguous last dimension"
        )
    if (
        kv_cache.ndim != 4
        or kv_cache.shape[0] == 0
        or kv_cache.shape[2] == 0
        or kv_cache.shape[1] != kv_heads
        or kv_cache.shape[3] != 2 * head_dim
    ):
        raise ValueError(
            "kv_cache must have shape [blocks, local_kv_heads, block_size, 2 * head_dim]"
        )

    with torch_device_fn.device(device):
        if (
            torch_device_fn.get_device_capability(device) < (3, 1)
            or symm.get_backend(device) != "MUSA"
        ):
            raise NotImplementedError(
                "single-kernel MegaPreAttention requires MUSA SymmetricMemory on MP31"
            )
        plan = _plan(hidden, weight, tp, num_heads, num_kv_heads, packed_heads)
        block_m, block_k, warps = plan.block_m, plan.block_k, plan.warps
        use_tme, local_tme = plan.use_tme, plan.local_tme
        if workspace is None:
            lanes = _default_workspaces.setdefault(group, {})
            if device not in lanes:
                lanes.setdefault(device, MegaPreAttentionWorkspace(group, device))
            workspace = lanes[device]
        inbox, counters = workspace._prepare(
            group,
            device,
            plan.padded_rows,
            hidden_size,
            plan.geometry,
        )

        query = hidden.new_empty((tokens, q_heads * head_dim))
        key = hidden.new_empty((tokens, kv_heads * head_dim))
        value = torch.empty_like(key)
        gate = hidden.new_empty((tokens, q_heads, head_dim))
        hidden_desc, weight_desc, inbox_desc = hidden, weight, inbox
        if use_tme:
            weight_desc = TensorDescriptor.from_tensor(weight, [head_dim, block_k])
            inbox_desc = TensorDescriptor.from_tensor(inbox, [block_m, block_k])
            if local_tme:
                hidden_desc = TensorDescriptor.from_tensor(hidden, [block_m, block_k])
        _single_kernel[(plan.comm + plan.compute,)](
            hidden,
            weight,
            inbox,
            hidden_desc,
            weight_desc,
            inbox_desc,
            workspace.inbox_ptrs,
            counters.signal_ptrs,
            counters.signals,
            counters.ticket,
            counters.compute_queues,
            positions,
            q_norm,
            k_norm,
            cos_sin_cache,
            kv_cache,
            slot_mapping,
            query,
            key,
            value,
            gate,
            group.rank(),
            tp,
            local_tokens,
            hidden_size,
            q_heads,
            kv_heads,
            *positions.stride(),
            cos_sin_cache.stride(0),
            slot_mapping.stride(0),
            *kv_cache.stride(),
            kv_cache.shape[2],
            sections[1],
            sections[2],
            eps,
            block_m,
            block_k,
            plan.chunk_rows,
            plan.comm,
            plan.compute,
            warps,
            use_tme,
            local_tme,
            plan.heads_per_tile,
            plan.dynamic_compute,
            num_warps=warps,
            num_stages=1,
            extern_libs=TRANSPORT_EXTERN_LIBS,
        )
    return query, key, value, gate
