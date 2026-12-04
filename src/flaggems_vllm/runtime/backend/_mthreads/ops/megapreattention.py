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

import torch
import torch.distributed._symmetric_memory as symm
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._mthreads.ops._megapreattention_transport import (
    TRANSPORT_EXTERN_LIBS,
    _enter_transport_epoch,
    _publish_chunk,
    _send_shards,
    _wait_chunk,
)
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

_HAS_TME = has_triton_tle_attrs(
    ("gpu.alloc", "gpu.copy", "gpu.wgmma", "gpu.wgmma_wait", "pipe"), 3, 6, 0
)
if _HAS_TME:
    try:
        import triton.experimental.tle.language as tle
        from triton._C.libtriton import mthreads as _mthreads_native
        from triton.tools.tensor_descriptor import TensorDescriptor

        _HAS_TME = hasattr(TensorDescriptor, "from_tensor") and all(
            hasattr(_mthreads_native.passes.ttgpuir, name)
            for name in (
                "add_tle_lower_pipe",
                "add_tle_lower_barrier_allocations",
                "add_tle_lower_tme_transactions",
                "add_tle_lower_barrier_operations",
            )
        )
    except (ImportError, AttributeError):
        _HAS_TME = False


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
            scale = tl.rsqrt(tl.sum(x * x, 1) / 256.0 + EPS)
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
def _send_shards_tme(
    source,
    destinations,
    signal_ptrs,
    rank,
    lane,
    epoch,
    TP: tl.constexpr,
    H: tl.constexpr,
    PADDED_L: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    COMM: tl.constexpr,
    WARPS: tl.constexpr,
):
    COPY_M: tl.constexpr = 32
    COPY_N: tl.constexpr = 128
    CHUNKS: tl.constexpr = PADDED_L // CHUNK_ROWS
    SHARD_ROWS: tl.constexpr = PADDED_L * H // COPY_N
    ROWS_PER_CHUNK: tl.constexpr = CHUNK_ROWS * H // COPY_N
    tl.static_assert(PADDED_L % CHUNK_ROWS == 0)
    tl.static_assert(ROWS_PER_CHUNK % COPY_M == 0)
    layout: tl.constexpr = tle.gpu.swizzled_shared_layout(
        1, 1, 1, [2, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, 1], [2, 1, 0]
    )
    storage = tle.gpu.alloc((1, COPY_M, COPY_N), dtype=tl.bfloat16, layout=layout)
    scratch = storage.slot(0)
    threads = tl.arange(0, WARPS * 32)
    _enter_transport_epoch(signal_ptrs, rank, lane, epoch, threads, TP)
    for chunk in range(lane, CHUNKS, COMM):
        for part in tl.range(ROWS_PER_CHUNK // COPY_M, num_stages=1):
            row = chunk * ROWS_PER_CHUNK + part * COPY_M
            tle.gpu.copy(source, scratch, (COPY_M, COPY_N), (row, 0))
            for step in tl.static_range(1, TP):
                tle.gpu.copy(
                    scratch,
                    destinations[step - 1],
                    (COPY_M, COPY_N),
                    (rank * SHARD_ROWS + row, 0),
                )
        # TLE waits for the TME stores before releasing the shared tile.
        _publish_chunk(signal_ptrs, rank, chunk, epoch, threads, TP, COMM, CHUNKS)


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
    transport_source,
    transport_destinations,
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
    PIPE_STAGES: tl.constexpr,
    HEADS_PER_TILE: tl.constexpr,
    DYNAMIC_COMPUTE: tl.constexpr,
    TME_SEND: tl.constexpr,
):
    tl.static_assert(
        HEADS_PER_TILE == 1
        or (DYNAMIC_COMPUTE and USE_TME and LOCAL_TME and L % BM == 0)
    )
    if USE_TME:
        a_slots = tle.gpu.alloc(
            (PIPE_STAGES, BM, BK),
            tl.bfloat16,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=True,
        )
        b_slots = tle.gpu.alloc(
            (PIPE_STAGES, 256, BK),
            tl.bfloat16,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=True,
        )
        if HEADS_PER_TILE == 2:
            b_next = tle.gpu.alloc(
                (PIPE_STAGES, 256, BK),
                tl.bfloat16,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=True,
            )
            pipe = tle.pipe(
                capacity=PIPE_STAGES,
                scope="cta",
                a=a_slots,
                b=b_slots,
                next_b=b_next,
            )
        else:
            pipe = tle.pipe(capacity=PIPE_STAGES, scope="cta", a=a_slots, b=b_slots)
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
        if TME_SEND:
            _send_shards_tme(
                transport_source,
                transport_destinations,
                signal_ptrs,
                rank,
                lane,
                epoch,
                TP,
                H,
                PADDED_L,
                CHUNK_ROWS,
                COMM,
                WARPS,
            )
        else:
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
                    prefetch: tl.constexpr = PIPE_STAGES - 1
                    for step in tl.range(0, k_tiles + prefetch, num_stages=1):
                        if PIPE_STAGES == 1 or step < k_tiles:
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
                        if PIPE_STAGES == 1 or step >= prefetch:
                            read_step = phase + step - prefetch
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


class _Workspace:
    def __init__(
        self, group, device, rows, width, comm, chunks, dynamic_compute, tme_send
    ):
        self.inbox = symm.empty(
            group.size() * rows, width, dtype=torch.bfloat16, device=device
        )
        self.signals = symm.empty(
            comm + group.size() * chunks, dtype=torch.int32, device=device
        )
        self.signals.zero_()
        self.ticket = torch.zeros((), dtype=torch.int64, device=device)
        self.compute_queues = (
            torch.zeros(2, dtype=torch.int64, device=device)
            if dynamic_compute
            else self.ticket
        )
        torch_device_fn.synchronize(device)
        self.inbox_handle = symm.rendezvous(self.inbox, group=group)
        self.signal_handle = symm.rendezvous(self.signals, group=group)
        self.transport_destinations = None
        if tme_send:
            shape = (group.size() * rows * width // 128, 128)
            self.transport_destinations = tuple(
                TensorDescriptor.from_tensor(
                    self.inbox_handle.get_buffer(
                        (group.rank() + step) % group.size(), shape, torch.bfloat16
                    ),
                    [32, 128],
                )
                for step in range(1, group.size())
            )
        self.inbox_ptrs = torch.tensor(
            self.inbox_handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.signal_ptrs = torch.tensor(
            self.signal_handle.buffer_ptrs, dtype=torch.int64, device=device
        )


_workspaces = {}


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
):
    """Run BF16 gated QKV projection, Gemma RMSNorm/MRoPE and KV-cache update.

    TP2/4/8 ranks supply equal [local_tokens, hidden_size] shards. Head counts
    are global; the local weight packs interleaved Q/gate heads, then K and V.
    Each rank receives Q, K, V and the pre-activation gate for all tokens.
    K and V are also written in place to the last dimension of kv_cache.
    Negative slots are skipped. Other slots must be unique and in bounds,
    positions must index cos_sin_cache, and inputs may not alias kv_cache.
    The first call for each shape establishes a MUSA symmetric workspace.
    Warm up outside Graph capture. For a given process group, serialize
    all calls and graph replays on one stream per rank and use identical
    invocation order across ranks, including calls for different shapes.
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
        from ._mp31_megapreattention import get_native_plan, launch_native

        native = get_native_plan(group, device, tokens, hidden_size, q_heads, kv_heads)
        if native is not None:
            libraries, preset, comm, programs = native
            native_key = (
                "mp31",
                group,
                device,
                local_tokens,
                hidden_size,
                packed_heads,
                programs,
                preset,
            )
            workspace = _workspaces.get(native_key)
            if workspace is None:
                if torch_device_fn.is_current_stream_capturing():
                    raise RuntimeError(
                        "warm up MegaPreAttention before MUSA Graph capture"
                    )
                workspace = _Workspace(
                    group,
                    device,
                    local_tokens,
                    hidden_size,
                    comm,
                    local_tokens // 128,
                    False,
                    False,
                )
                workspace.weight_ready = torch.zeros(
                    libraries[1].mp31_mega_weight_pack_ctas(),
                    dtype=torch.int32,
                    device=device,
                )
                workspace.packed_weight = None
                _workspaces[native_key] = workspace
            outputs = (
                hidden.new_empty((tokens, q_heads * head_dim)),
                hidden.new_empty((tokens, kv_heads * head_dim)),
                hidden.new_empty((tokens, kv_heads * head_dim)),
                hidden.new_empty((tokens, q_heads, head_dim)),
            )
            return launch_native(
                libraries,
                workspace,
                comm,
                programs,
                group,
                hidden,
                weight,
                positions,
                q_norm,
                k_norm,
                cos_sin_cache,
                kv_cache,
                slot_mapping,
                outputs,
                q_heads,
                kv_heads,
                sections,
                eps,
            )

        # Fix the workspace geometry from group-wide shapes. Rank-local
        # alignment only selects the load implementation inside the launch.
        large_tile = (
            tokens >= 4096 and local_tokens % 64 == 0 and hidden_size % 128 == 0
        )
        dynamic_compute = (
            _HAS_TME and large_tile and tp in (2, 4) and local_tokens % 128 == 0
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
        # Both transports use the same inbox and epoch, so alignment can vary by rank.
        tme_send = _HAS_TME and tp == 4 and tokens == 4096 and hidden_size == 2048
        use_tme = (
            _HAS_TME
            and tokens >= 512
            and weight.data_ptr() % 16 == 0
            and (not large_tile or aligned_hidden)
        )
        local_tme = use_tme and aligned_hidden
        pair_heads = tuned_27b and local_tme
        heads_per_tile = 2 if pair_heads else 1
        pipe_stages = 2
        if pair_heads:
            # SQMMA reuses A for two B tiles. The ordinary projection and
            # transport remain valid on ranks without aligned TME inputs.
            warps, pipe_stages = 16, 1
        if (
            use_tme
            and dynamic_compute
            and tp == 2
            and hidden_size == 2048
            and block_k == 32
        ):
            # Keep the same shared-memory footprint while halving the number
            # of K steps. Reuse the tile only after its SQMMA has completed.
            block_k, warps, pipe_stages = 64, 16, 1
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
        workspace_key = (
            group,
            device,
            local_tokens,
            hidden_size,
            padded_rows,
            comm,
            compute,
            chunks,
            packed_heads,
            dynamic_compute,
        )
        workspace = _workspaces.get(workspace_key)
        if workspace is None:
            if torch_device_fn.is_current_stream_capturing():
                raise RuntimeError("warm up MegaPreAttention before MUSA Graph capture")
            workspace = _Workspace(
                group,
                device,
                padded_rows,
                hidden_size,
                comm,
                chunks,
                dynamic_compute,
                tme_send,
            )
            _workspaces[workspace_key] = workspace

        query = hidden.new_empty((tokens, q_heads * head_dim))
        key = hidden.new_empty((tokens, kv_heads * head_dim))
        value = torch.empty_like(key)
        gate = hidden.new_empty((tokens, q_heads, head_dim))
        hidden_desc, weight_desc, inbox_desc = hidden, weight, workspace.inbox
        if use_tme:
            weight_desc = TensorDescriptor.from_tensor(weight, [head_dim, block_k])
            inbox_desc = TensorDescriptor.from_tensor(
                workspace.inbox, [block_m, block_k]
            )
            if local_tme:
                hidden_desc = TensorDescriptor.from_tensor(hidden, [block_m, block_k])
        transport_source = None
        if tme_send and aligned_hidden:
            transport_source = TensorDescriptor.from_tensor(
                hidden.view(-1, 128), [32, 128]
            )
        _single_kernel[(comm + compute,)](
            hidden,
            weight,
            workspace.inbox,
            hidden_desc,
            weight_desc,
            inbox_desc,
            workspace.inbox_ptrs,
            transport_source,
            workspace.transport_destinations if transport_source is not None else None,
            workspace.signal_ptrs,
            workspace.signals,
            workspace.ticket,
            workspace.compute_queues,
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
            chunk_rows,
            comm,
            compute,
            warps,
            use_tme,
            local_tme,
            pipe_stages,
            heads_per_tile,
            dynamic_compute,
            transport_source is not None,
            num_warps=warps,
            num_stages=1,
            extern_libs=TRANSPORT_EXTERN_LIBS,
        )
    return query, key, value, gate
