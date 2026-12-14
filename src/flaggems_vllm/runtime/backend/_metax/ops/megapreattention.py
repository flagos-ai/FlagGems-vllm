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
"""MegaPreAttention for the MetaX C550."""

import math
from functools import lru_cache

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
import triton
import triton.language as tl


@triton.jit
def _split_halves(x):
    rows: tl.constexpr = x.shape[0]
    half: tl.constexpr = x.shape[1] // 2
    return tl.split(tl.permute(tl.reshape(x, (rows, 2, half)), (0, 2, 1)))


@triton.jit
def _join_halves(left, right):
    rows: tl.constexpr = left.shape[0]
    half: tl.constexpr = left.shape[1]
    return tl.reshape(tl.permute(tl.join(left, right), (0, 2, 1)), (rows, 2 * half))


@triton.jit
def _normalize_and_rotate(
    x,
    weight,
    positions,
    rope,
    rows,
    valid_rows,
    d,
    POS_AXIS_STRIDE: tl.constexpr,
    POS_TOKEN_STRIDE: tl.constexpr,
    ROPE_ROWS: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    MROPE_H: tl.constexpr,
    MROPE_W: tl.constexpr,
    EPS: tl.constexpr,
):
    gamma = tl.load(weight + d).to(tl.float32) + 1.0
    dtype: tl.constexpr = x.dtype
    x = x.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
    # The model-dtype projection and norm boundaries match the unfused Qwen path.
    normalized = (x * inv_rms[:, None] * gamma[None, :]).to(dtype)
    half: tl.constexpr = R // 2
    freq = tl.arange(0, half)
    axis = tl.where(
        (freq % 3 == 1) & (freq < 3 * MROPE_H),
        1,
        tl.where((freq % 3 == 2) & (freq < 3 * MROPE_W), 2, 0),
    )
    # Each token has three axis positions shared by all its rotary frequencies.
    pos = positions + rows * POS_TOKEN_STRIDE
    temporal = tl.load(pos, valid_rows, other=0)
    height = tl.load(pos + POS_AXIS_STRIDE, valid_rows, other=0)
    width = tl.load(pos + 2 * POS_AXIS_STRIDE, valid_rows, other=0)
    position = tl.where(
        axis[None, :] == 0,
        temporal[:, None],
        tl.where(axis[None, :] == 1, height[:, None], width[:, None]),
    )
    rope_mask = valid_rows[:, None] & (position >= 0)
    rope_mask &= position < ROPE_ROWS
    offset = position * ROPE_STRIDE + freq[None, :]
    cosine = tl.load(rope + offset, rope_mask, other=1).to(tl.float32)
    sine = tl.load(rope + offset + half, rope_mask, other=0).to(tl.float32)
    # Rotate the first 64 columns of the 256-column head. A general gather
    # lowers to a shuffle opcode unsupported by the MACA optimizer.
    low, high = _split_halves(normalized)
    rope_columns, middle = _split_halves(low)
    first, second = _split_halves(rope_columns)
    a, b = first.to(tl.float32), second.to(tl.float32)
    # vLLM-MetaX materializes each rotary product in the input dtype before the sum.
    first_cos = (a * cosine).to(dtype).to(tl.float32)
    second_sin = (b * sine).to(dtype).to(tl.float32)
    second_cos = (b * cosine).to(dtype).to(tl.float32)
    first_sin = (a * sine).to(dtype).to(tl.float32)
    rotated = _join_halves(
        (first_cos - second_sin).to(dtype),
        (second_cos + first_sin).to(dtype),
    )
    return _join_halves(_join_halves(rotated, middle), high)


@triton.jit
def _project_tile(
    Hidden,
    Weight,
    Positions,
    QNorm,
    KNorm,
    Rope,
    Slots,
    Cache,
    Q,
    K,
    V,
    Gate,
    tile,
    packed_head,
    owner,
    LOCAL_T: tl.constexpr,
    H: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    EPS: tl.constexpr,
    MROPE_H: tl.constexpr,
    MROPE_W: tl.constexpr,
    POS_AXIS_STRIDE: tl.constexpr,
    POS_TOKEN_STRIDE: tl.constexpr,
    ROPE_ROWS: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    CACHE_BLOCKS: tl.constexpr,
    CACHE_PAGE: tl.constexpr,
    CACHE_BLOCK_STRIDE: tl.constexpr,
    CACHE_HEAD_STRIDE: tl.constexpr,
    CACHE_TOKEN_STRIDE: tl.constexpr,
    CACHE_DIM_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    source_rows = tile.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = owner.to(tl.int64) * LOCAL_T + source_rows
    d = tl.arange(0, D)
    if 2 * (QH + KVH) * D * H >= 2**31:
        packed_head = packed_head.to(tl.int64)
    cols = packed_head * D + d
    inner = tl.arange(0, BLOCK_K)
    valid_rows = source_rows < LOCAL_T
    precision: tl.constexpr = "ieee" if Weight.dtype.element_ty == tl.float32 else None
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for block in range(tl.cdiv(H, BLOCK_K)):
        reduction = block * BLOCK_K + inner
        a = tl.load(
            Hidden + source_rows[:, None] * H + reduction[None, :],
            valid_rows[:, None] & (reduction[None, :] < H),
            other=0,
            cache_modifier=".cg",
        )
        b = tl.load(
            Weight + cols[:, None] * H + reduction[None, :],
            reduction[None, :] < H,
            other=0,
        )
        acc = tl.dot(a, tl.trans(b), acc, input_precision=precision)

    value = acc.to(Weight.dtype.element_ty)
    is_query = packed_head < 2 * QH
    is_key = (packed_head >= 2 * QH) & (packed_head < 2 * QH + KVH)
    if (is_query & (packed_head % 2 == 0)) | is_key:
        gamma = QNorm if is_query else KNorm
        value = _normalize_and_rotate(
            value,
            gamma,
            Positions,
            Rope,
            rows,
            valid_rows,
            d,
            POS_AXIS_STRIDE,
            POS_TOKEN_STRIDE,
            ROPE_ROWS,
            ROPE_STRIDE,
            D,
            R,
            MROPE_H,
            MROPE_W,
            EPS,
        )
    if is_query:
        offset = ((rows * QH + packed_head // 2) * D)[:, None] + d[None, :]
        out = Q if packed_head % 2 == 0 else Gate
        tl.store(out + offset, value, valid_rows[:, None])
    else:
        head = (packed_head - 2 * QH) % KVH
        offset = ((rows * KVH + head) * D)[:, None] + d[None, :]
        out = K if is_key else V
        tl.store(out + offset, value, valid_rows[:, None])
        _store_cache_panel(
            Cache,
            Slots,
            value,
            rows,
            d + tl.where(is_key, 0, D),
            head,
            SLOT_STRIDE,
            CACHE_BLOCKS,
            CACHE_PAGE,
            CACHE_BLOCK_STRIDE,
            CACHE_HEAD_STRIDE,
            CACHE_TOKEN_STRIDE,
            CACHE_DIM_STRIDE,
            valid_rows,
        )


@triton.jit
def _wait_for_epoch(signal, epoch):
    while tl.atomic_cas(signal, -1, -1, sem="acquire", scope="sys") != epoch:
        pass
    # All waves read the corresponding payload after the scalar acquire.
    tl.debug_barrier()


@triton.jit
def _panel_job(
    job,
    tiles: tl.constexpr,
    columns: tl.constexpr,
    group_m: tl.constexpr,
    world: tl.constexpr,
):
    jobs_per_rank: tl.constexpr = tiles * columns
    source = job // jobs_per_rank
    local = job % jobs_per_rank
    first = local // (group_m * columns) * group_m
    offset = local % (group_m * columns)
    group = tl.minimum(group_m, tiles - first)
    if world > 2 and source != 0:
        # The senders publish the same row tile to every peer before moving on.
        # Consume each band across the remote ranks in that same order.
        remote = job - jobs_per_rank
        first = remote // ((world - 1) * group_m * columns) * group_m
        group = tl.minimum(group_m, tiles - first)
        within = remote - first * (world - 1) * columns
        source = 1 + within // (group * columns)
        offset = within % (group * columns)
    return source, first + offset % group, offset // group


@triton.jit
def _store_cache_panel(
    Cache,
    Slots,
    value,
    rows,
    columns,
    head,
    SLOT_STRIDE: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAGE: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    CS2: tl.constexpr,
    CS3: tl.constexpr,
    valid_rows=None,
):
    if valid_rows is None:
        slot = tl.load(Slots + rows.to(tl.int64) * SLOT_STRIDE)
    else:
        slot = tl.load(Slots + rows.to(tl.int64) * SLOT_STRIDE, valid_rows, other=-1)
    offset = slot // PAGE * CS0 + slot % PAGE * CS2 + head.to(tl.int64) * CS1
    valid = (slot >= 0) & (slot < BLOCKS * PAGE)
    tl.store(
        Cache + offset[:, None] + columns[None, :].to(tl.int64) * CS3,
        value,
        valid[:, None],
    )


@triton.jit
def _project_panel(
    X,
    W,
    Q,
    K,
    V,
    Gate,
    PanelFlags,
    Cache,
    Slots,
    SS: tl.constexpr,
    CACHE_BLOCKS: tl.constexpr,
    PAGE: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    CS2: tl.constexpr,
    CS3: tl.constexpr,
    tile,
    remote_input,
    logical_head,
    panel,
    owner,
    epoch,
    LOCAL_T: tl.constexpr,
    H: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    TILES: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HALF_PAD: tl.constexpr,
):
    # Repeat the last valid input row in dead MMA lanes; mask their writes.
    m = tile * BM + tl.arange(0, BM)
    n = panel * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    input_rows = tl.minimum(m, LOCAL_T - 1) if LOCAL_T % BM else m
    if HALF_PAD:
        gap = tl.where(remote_input & (input_rows % BM >= BM // 2), HALF_PAD, 0)
        row_offset = input_rows * H + gap
        a = X + k[None, :] + row_offset[:, None]
    else:
        a = X + k[None, :] + input_rows[:, None] * H
    b = W + k[:, None] + n[None, :] * H
    precision: tl.constexpr = "ieee" if W.dtype.element_ty == tl.float32 else None
    acc = tl.full((BM, BN), 0, tl.float32)
    for _ in range(H // BK):
        acc = tl.dot(tl.load(a), tl.load(b), acc, input_precision=precision)
        a += BK
        b += BK

    parts: tl.constexpr = D // BN
    head = panel // parts
    if head < 2 * QH:
        out = Q if head % 2 == 0 else Gate
        heads = QH
        out_head = head // 2
    else:
        out = K if head < 2 * QH + KVH else V
        heads = KVH
        out_head = (head - 2 * QH) % KVH
    rows = owner * LOCAL_T + m
    d = panel % parts * BN + tl.arange(0, BN)
    value = acc.to(W.dtype.element_ty)
    valid_rows = m < LOCAL_T if LOCAL_T % BM else None
    row_mask = valid_rows[:, None] if LOCAL_T % BM else None
    tl.store(
        out + ((rows * heads + out_head) * D)[:, None] + d[None, :], value, row_mask
    )
    if H // BK <= 16 and TILES >= 64:
        is_v = (logical_head >= QH + KVH) & (logical_head < QH + 2 * KVH)
        needs_norm = logical_head < QH + KVH
        post_head = logical_head
    else:
        is_v = head >= 2 * QH + KVH
        needs_norm = (head >= 2 * QH) | (head % 2 == 0)
        post_head = tl.where(head < 2 * QH, head // 2, head - QH)
    if is_v:
        _store_cache_panel(
            Cache,
            Slots,
            value,
            rows,
            D + d,
            out_head,
            SS,
            CACHE_BLOCKS,
            PAGE,
            CS0,
            CS1,
            CS2,
            CS3,
            valid_rows,
        )
    elif needs_norm:
        # Publish Q and K for the normalization workers.
        flag = ((owner * TILES + tile) * (QH + KVH) + post_head) * parts
        tl.debug_barrier()
        tl.atomic_xchg(
            PanelFlags + flag + panel % parts, epoch, sem="release", scope="gpu"
        )


@triton.jit
def _finish_panel(
    PanelFlags,
    Positions,
    QNorm,
    KNorm,
    Rope,
    Slots,
    Cache,
    Q,
    K,
    tile,
    head,
    owner,
    epoch,
    LOCAL_T: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    EPS: tl.constexpr,
    MROPE_H: tl.constexpr,
    MROPE_W: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    ROPE_ROWS: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    SS: tl.constexpr,
    CACHE_BLOCKS: tl.constexpr,
    PAGE: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    CS2: tl.constexpr,
    CS3: tl.constexpr,
    TILES: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    POST_M: tl.constexpr,
):
    parts: tl.constexpr = D // BN
    flag = PanelFlags + ((owner * TILES + tile) * (QH + KVH) + head) * parts
    for part in tl.static_range(parts):
        while tl.load(flag + part, volatile=True) != epoch:
            pass
        tl.atomic_cas(flag + part, -1, -1, sem="acquire", scope="gpu")
    tl.debug_barrier()
    for block in range(BM // POST_M):
        m = tile * BM + block * POST_M + tl.arange(0, POST_M)
        row = owner.to(tl.int64) * LOCAL_T + m
        d = tl.arange(0, D)
        is_q = head < QH
        out_head = tl.where(is_q, head, head - QH)
        heads = tl.where(is_q, QH, KVH)
        out = Q if is_q else K
        ptr = out + ((row * heads + out_head) * D)[:, None] + d[None, :]
        valid_rows = m < LOCAL_T if LOCAL_T % BM else None
        row_mask = valid_rows[:, None] if LOCAL_T % BM else None
        value = tl.load(ptr, row_mask, other=0 if LOCAL_T % BM else None)
        gamma = QNorm if is_q else KNorm
        value = _normalize_and_rotate(
            value,
            gamma,
            Positions,
            Rope,
            row,
            m < LOCAL_T,
            d,
            PS0,
            PS1,
            ROPE_ROWS,
            ROPE_STRIDE,
            D,
            R,
            MROPE_H,
            MROPE_W,
            EPS,
        )
        tl.store(ptr, value, row_mask)
        if not is_q:
            _store_cache_panel(
                Cache,
                Slots,
                value,
                row,
                d,
                out_head,
                SS,
                CACHE_BLOCKS,
                PAGE,
                CS0,
                CS1,
                CS2,
                CS3,
                valid_rows,
            )


@triton.jit
def _persistent(
    Hidden,
    Weight,
    Positions,
    QNorm,
    KNorm,
    Rope,
    Slots,
    Cache,
    Q,
    K,
    V,
    Gate,
    Local,
    Peers,
    Epochs,
    PanelState,
    Received,
    ReceivedReady,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    WORKERS: tl.constexpr,
    PRODUCERS: tl.constexpr,
    DATA_WORDS: tl.constexpr,
    READY_STRIDE: tl.constexpr,
    LOCAL_T: tl.constexpr,
    H: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    EPS: tl.constexpr,
    MROPE_H: tl.constexpr,
    MROPE_W: tl.constexpr,
    POS_AXIS_STRIDE: tl.constexpr,
    POS_TOKEN_STRIDE: tl.constexpr,
    ROPE_ROWS: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    CACHE_BLOCKS: tl.constexpr,
    CACHE_PAGE: tl.constexpr,
    CACHE_BLOCK_STRIDE: tl.constexpr,
    CACHE_HEAD_STRIDE: tl.constexpr,
    CACHE_TOKEN_STRIDE: tl.constexpr,
    CACHE_DIM_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PANEL_GROUP: tl.constexpr,
    RECV_ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    epoch = tl.atomic_add(Epochs + pid, 1, sem="relaxed") + 1
    TILES: tl.constexpr = (LOCAL_T + BLOCK_M - 1) // BLOCK_M
    RECV_PAD: tl.constexpr = 256 if PANEL_GROUP else 0
    COPY: tl.constexpr = 8192 if PANEL_GROUP else 1024
    # Reuse the inter-tile padding to change the address phase halfway through
    # a long projection tile. The midpoint must fall between whole copies.
    HALF_ELEMS: tl.constexpr = (BLOCK_M // 2) * H
    HALF_PAD: tl.constexpr = (
        RECV_PAD // 2 if H >= 32 * BLOCK_K and HALF_ELEMS % COPY == 0 else 0
    )
    HEADS: tl.constexpr = 2 * (QH + KVH)
    ready = Local + DATA_WORDS
    entered = ready + WORLD * READY_STRIDE
    if pid < PRODUCERS:
        peers = ()
        for peer in tl.static_range(WORLD):
            peers += (tl.load(Peers + peer).to(tl.pointer_type(tl.int32)),)
        # A rank joins this epoch only after its previous use of the receive
        # buffer has finished. Each producer owns its own rendezvous slots.
        for peer in tl.static_range(WORLD):
            target = peers[peer] + DATA_WORDS + WORLD * READY_STRIDE
            tl.atomic_xchg(
                target + pid * WORLD + RANK, epoch, sem="release", scope="sys"
            )
        for peer in tl.static_range(WORLD):
            _wait_for_epoch(entered + pid * WORLD + peer, epoch)

        # Stagger the first link across producers while preserving each
        # destination's cyclic receive-slot layout.
        destinations = ()
        for channel in tl.static_range(WORLD - 1):
            send_slot = (pid + channel) % (WORLD - 1)
            dest = (RANK + WORLD - 1 - send_slot) % WORLD
            peer_ptr = tl.load(Peers + dest).to(Hidden.dtype)
            destinations += (peer_ptr + send_slot.to(tl.int64) * RECV_ROWS * H,)
        for tile in range(pid, TILES, PRODUCERS):
            first = tile.to(tl.int64) * BLOCK_M * H
            recv_offset = first
            if PANEL_GROUP and LOCAL_T > RECV_ROWS:
                # Each producer sends before staging all peers. Receiving round i
                # confirms that every peer finished reading round i-1, so round
                # i+1 can reuse its slot. Ready signals stay distinct per tile.
                recv_offset = (tile % (2 * PRODUCERS)).to(tl.int64) * BLOCK_M * H
            for block in range(tl.cdiv(BLOCK_M * H, COPY)):
                offset = block * COPY + tl.arange(0, COPY)
                mask = (offset < BLOCK_M * H) & (first + offset < LOCAL_T * H)
                values = tl.load(Hidden + first + offset, mask, other=0)
                for channel in tl.static_range(WORLD - 1):
                    tl.store(destinations[channel] + recv_offset + offset, values, mask)
            # The complete tile is visible before its sole producer releases it.
            tl.debug_barrier()
            for peer in tl.static_range(WORLD):
                if peer != RANK:
                    tl.atomic_xchg(
                        peers[peer] + DATA_WORDS + RANK * READY_STRIDE + tile,
                        epoch,
                        sem="release",
                        scope="sys",
                    )
            if PANEL_GROUP:
                # Stage each incoming tile once for all its projection workers.
                for slot in tl.static_range(WORLD - 1):
                    sender = (RANK + 1 + slot) % WORLD
                    _wait_for_epoch(ready + sender * READY_STRIDE + tile, epoch)
                    recv_tile = slot * TILES + tile
                    start = slot * LOCAL_T * H + first
                    inbound = (
                        Local.to(Hidden.dtype) + slot * RECV_ROWS * H + recv_offset
                    )
                    staged = Received + start + recv_tile.to(tl.int64) * RECV_PAD
                    for block in range(BLOCK_M * H // COPY):
                        offset = block * COPY + tl.arange(0, COPY)
                        valid = (
                            first + offset < LOCAL_T * H if LOCAL_T % BLOCK_M else None
                        )
                        payload = tl.load(
                            inbound + offset,
                            valid,
                            other=0 if LOCAL_T % BLOCK_M else None,
                        )
                        if HALF_PAD:
                            offset += (offset // HALF_ELEMS) * HALF_PAD
                        tl.store(staged + offset, payload, valid)
                    tl.debug_barrier()
                    tl.atomic_xchg(
                        ReceivedReady + recv_tile, epoch, sem="release", scope="gpu"
                    )
    elif PANEL_GROUP:
        # Partial-width GEMMs use MACA's asynchronous pipeline.
        # Q/K normalization starts once both halves of a head arrive.
        BN: tl.constexpr = 128
        panels: tl.constexpr = HEADS * D // BN
        post_heads: tl.constexpr = QH + KVH
        # Shorter reductions leave more work for the norm/RoPE consumers.
        available: tl.constexpr = WORKERS - PRODUCERS
        post_workers: tl.constexpr = max(
            available // 8, available * 4 // (H // BLOCK_K + 4)
        )
        gemm_workers: tl.constexpr = available - post_workers
        worker = pid - PRODUCERS
        if worker < gemm_workers:
            for job in range(worker, WORLD * TILES * panels, gemm_workers):
                source, tile, panel = _panel_job(job, TILES, panels, PANEL_GROUP, WORLD)
                # Start Q and K early so normalization overlaps the gate GEMMs.
                logical_head = panel // 2
                packed_head = tl.where(
                    logical_head < QH,
                    2 * logical_head,
                    tl.where(
                        logical_head < QH + 2 * KVH,
                        logical_head + QH,
                        2 * (logical_head - QH - 2 * KVH) + 1,
                    ),
                )
                panel = 2 * packed_head + panel % 2
                owner = (RANK + source) % WORLD
                ptr = Hidden
                if source != 0:
                    slot = source - 1
                    recv_tile = slot * TILES + tile
                    while tl.load(ReceivedReady + recv_tile, volatile=True) != epoch:
                        pass
                    tl.atomic_cas(
                        ReceivedReady + recv_tile, -1, -1, sem="acquire", scope="gpu"
                    )
                    tl.debug_barrier()
                    ptr = (
                        Received
                        + slot * LOCAL_T * H
                        + recv_tile.to(tl.int64) * RECV_PAD
                    )
                _project_panel(
                    ptr,
                    Weight,
                    Q,
                    K,
                    V,
                    Gate,
                    PanelState,
                    Cache,
                    Slots,
                    SLOT_STRIDE,
                    CACHE_BLOCKS,
                    CACHE_PAGE,
                    CACHE_BLOCK_STRIDE,
                    CACHE_HEAD_STRIDE,
                    CACHE_TOKEN_STRIDE,
                    CACHE_DIM_STRIDE,
                    tile,
                    source != 0,
                    logical_head,
                    panel,
                    owner,
                    epoch,
                    LOCAL_T,
                    H,
                    QH,
                    KVH,
                    D,
                    TILES,
                    BLOCK_M,
                    BN,
                    BLOCK_K,
                    HALF_PAD,
                )
        else:
            for job in range(
                worker - gemm_workers, WORLD * TILES * post_heads, post_workers
            ):
                source, tile, head = _panel_job(
                    job, TILES, post_heads, PANEL_GROUP, WORLD
                )
                owner = (RANK + source) % WORLD
                _finish_panel(
                    PanelState,
                    Positions,
                    QNorm,
                    KNorm,
                    Rope,
                    Slots,
                    Cache,
                    Q,
                    K,
                    tile,
                    head,
                    owner,
                    epoch,
                    LOCAL_T,
                    QH,
                    KVH,
                    D,
                    R,
                    EPS,
                    MROPE_H,
                    MROPE_W,
                    POS_AXIS_STRIDE,
                    POS_TOKEN_STRIDE,
                    ROPE_ROWS,
                    ROPE_STRIDE,
                    SLOT_STRIDE,
                    CACHE_BLOCKS,
                    CACHE_PAGE,
                    CACHE_BLOCK_STRIDE,
                    CACHE_HEAD_STRIDE,
                    CACHE_TOKEN_STRIDE,
                    CACHE_DIM_STRIDE,
                    TILES,
                    BLOCK_M,
                    BN,
                    16,
                )
    else:
        jobs_per_rank: tl.constexpr = TILES * HEADS
        compute_workers: tl.constexpr = WORKERS - PRODUCERS
        for job in range(pid - PRODUCERS, WORLD * jobs_per_rank, compute_workers):
            source = job // jobs_per_rank
            owner = (RANK + source) % WORLD
            tile = job % TILES
            packed_head = job % jobs_per_rank // TILES
            # The local jobs start immediately while producers send tiles.
            # Each remote job waits only for its own row tile.
            ptr = Hidden
            if source != 0:
                _wait_for_epoch(ready + owner * READY_STRIDE + tile, epoch)
                ptr = Local.to(Hidden.dtype) + (source - 1).to(tl.int64) * LOCAL_T * H
            _project_tile(
                ptr,
                Weight,
                Positions,
                QNorm,
                KNorm,
                Rope,
                Slots,
                Cache,
                Q,
                K,
                V,
                Gate,
                tile,
                packed_head,
                owner,
                LOCAL_T,
                H,
                QH,
                KVH,
                D,
                R,
                EPS,
                MROPE_H,
                MROPE_W,
                POS_AXIS_STRIDE,
                POS_TOKEN_STRIDE,
                ROPE_ROWS,
                ROPE_STRIDE,
                SLOT_STRIDE,
                CACHE_BLOCKS,
                CACHE_PAGE,
                CACHE_BLOCK_STRIDE,
                CACHE_HEAD_STRIDE,
                CACHE_TOKEN_STRIDE,
                CACHE_DIM_STRIDE,
                BLOCK_M,
                BLOCK_K,
            )


_MAX_PRODUCERS = 8
_MIN_TILE_ROWS = 32
_SIGNAL_ALIGNMENT_WORDS = 32
_workspaces = {}
_graph_workspaces = {}


@lru_cache(maxsize=None)
def _device_workers(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


class _Workspace:
    def __init__(
        self, group, device, capacity, hidden_size, post_heads, dtype, recv_rows
    ):
        self.capacity = capacity
        # Keep different ranks' polled flags and the rendezvous area on
        # separate 128-byte boundaries, including single-tile shards.
        tiles = triton.cdiv(capacity, _MIN_TILE_ROWS)
        self.ready_stride = (
            triton.cdiv(tiles, _SIGNAL_ALIGNMENT_WORDS) * _SIGNAL_ALIGNMENT_WORDS
        )
        self.rank = dist.get_rank(group)
        world = group.size()
        remote_ranks = world - 1
        payload_words = triton.cdiv(
            remote_ranks * recv_rows * hidden_size * dtype.itemsize, 4
        )
        self.data_words = (
            triton.cdiv(payload_words, _SIGNAL_ALIGNMENT_WORDS)
            * _SIGNAL_ALIGNMENT_WORDS
        )
        flags = world * (self.ready_stride + _MAX_PRODUCERS)
        self.allocation = symm.empty(
            self.data_words + flags, dtype=torch.int32, device=device
        )
        self.allocation[self.data_words :].zero_()
        self.mapping = symm.rendezvous(self.allocation, group)
        if self.mapping is None or not all(self.mapping.buffer_ptrs):
            raise RuntimeError("MetaX MegaPreAttention requires mapped peer memory")
        self.peers = torch.tensor(
            self.mapping.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.epochs = torch.zeros(
            _device_workers(device), dtype=torch.int32, device=device
        )
        self.panel_state = self.received = self.received_ready = None
        if post_heads:
            tiles = triton.cdiv(capacity, 128)
            self.panel_state = torch.zeros(
                world * tiles * post_heads * 2, dtype=torch.int32, device=device
            )
            # Separate the starts of neighboring receive tiles by
            # an additional 256 elements. The GEMM still reads contiguous rows.
            padding = tiles * 256
            self.received = torch.empty(
                remote_ranks * (capacity * hidden_size + padding),
                dtype=dtype,
                device=device,
            )
            self.received_ready = torch.zeros(
                remote_ranks * tiles, dtype=torch.int32, device=device
            )
        torch.cuda.synchronize(device)
        dist.barrier(group=group)


def _get_workspace(
    group, device, local_tokens, hidden_size, post_heads, dtype, recv_rows, graph
):
    key = (group, device, hidden_size, post_heads, dtype)
    current = _workspaces.get(key)
    if torch.cuda.is_current_stream_capturing():
        if current is None or current.capacity < local_tokens:
            raise RuntimeError("warm up MetaX MegaPreAttention before Graph capture")
        # A replay bypasses Python. Pin the entire mapping, including its peer
        # pointers and epoch state, until all ranks release this graph.
        pinned = _graph_workspaces.setdefault(graph, {}).setdefault(key, current)
        if pinned.capacity < local_tokens:
            raise RuntimeError(
                "warm up the largest shape first or pass a distinct graph= for "
                "each capture across workspace growth"
            )
        return pinned
    if current is None or current.capacity < local_tokens:
        # Construction synchronizes all peers before dropping the worker's
        # previous reference. Only captured graphs can keep that mapping alive.
        current = _Workspace(
            group, device, local_tokens, hidden_size, post_heads, dtype, recv_rows
        )
        _workspaces[key] = current
    return current


def clear_megapreattention_cache(graph=None):
    """Collectively unpin a reset Graph, or clear the worker after all Graphs reset.

    Call on all ranks in the same order before destroying the process group.
    The worker retains the current allocation for reuse until growth or teardown.
    """
    keys = _workspaces if graph is None else _graph_workspaces.get(graph, {})
    for group, device, *_ in keys:
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
    if graph is None:
        _graph_workspaces.clear()
        _workspaces.clear()
    else:
        _graph_workspaces.pop(graph, None)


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
    graph=None,
):
    """Overlap peer tile transport and fused pre-attention in one kernel.

    Head counts are global. Each rank supplies an equal positive token shard
    and a contiguous local weight packed as per-head Q/gate, then K and V.
    The cache has layout [blocks, local KV heads, page size, 2 * head_dim]
    and may be non-overlapping strided storage. Nonnegative slots must be unique and in bounds.
    Negative slots skip cache writes while their K/V outputs are still
    returned. Positions index the supplied cos/sin table. Cache writes must
    not alias any other input.

    Return contiguous Q, K, V and [tokens, local Q heads, head_dim] raw gate.
    Use uniform FP16, BF16 or FP32 inference with head_dim=256 and rotary_dim=64. Warm up before
    Graph capture. Calls sharing a workspace must be stream-ordered, with
    every rank invoking the operator in the same order.

    Pass graph=g during capture. After g.reset() on all ranks, collectively
    call clear_megapreattention_cache(g) to release the graph and superseded
    mappings. Without graph=, warm up the largest shape first. Anonymous captures
    share one capacity per configuration until clear_megapreattention_cache().
    """
    assert hidden.ndim == 2 and hidden.is_cuda and hidden.is_contiguous()
    local_tokens, hidden_size = hidden.shape
    tp = group.size()
    assert tp in (2, 4, 8) and local_tokens > 0 and hidden_size > 0
    assert head_dim == 256 and rotary_dim == 64
    assert num_heads > 0 and num_heads % tp == 0
    assert num_kv_heads > 0 and (max(tp, num_kv_heads) % min(tp, num_kv_heads) == 0)
    sections = tuple(mrope_section)
    assert len(sections) == 3 and all(type(s) is int and s >= 0 for s in sections)
    assert sum(sections) == rotary_dim // 2 and math.isfinite(eps) and eps >= 0

    tokens = local_tokens * tp
    q_heads = num_heads // tp
    kv_heads = max(1, num_kv_heads // tp)
    device = hidden.device
    packed_heads = 2 * (q_heads + kv_heads)
    assert weight.shape == (packed_heads * head_dim, hidden_size)
    assert weight.is_contiguous()
    assert positions.shape == (3, tokens) and slot_mapping.shape == (tokens,)
    assert positions.dtype == slot_mapping.dtype == torch.int64
    assert positions.device == slot_mapping.device == device
    assert all(w.shape == (head_dim,) and w.is_contiguous() for w in (q_norm, k_norm))
    assert cos_sin_cache.ndim == 2 and cos_sin_cache.shape[1] == rotary_dim
    assert cos_sin_cache.shape[0] > 0 and cos_sin_cache.stride(1) == 1
    assert kv_cache.ndim == 4 and kv_cache.shape[0] > 0 and kv_cache.shape[2] > 0
    assert kv_cache.shape[1] == kv_heads and kv_cache.shape[3] == 2 * head_dim
    assert all(stride > 0 for stride in kv_cache.stride())
    assert hidden.dtype in (torch.bfloat16, torch.float16, torch.float32)
    assert all(
        tensor.dtype == hidden.dtype
        and tensor.device == device
        and not tensor.requires_grad
        for tensor in (hidden, weight, q_norm, k_norm, cos_sin_cache, kv_cache)
    )

    q = hidden.new_empty((tokens, q_heads * head_dim))
    k = hidden.new_empty((tokens, kv_heads * head_dim))
    v = torch.empty_like(k)
    gate = hidden.new_empty((tokens, q_heads, head_dim))
    # Select the panel pipeline by reduction alignment and the number of full
    # output tiles. The last partial row tile does not count towards occupancy.
    panel_k = 128 if hidden_size % 128 == 0 else 64
    if hidden.dtype == torch.float32:
        panel_k = 32
    full_jobs = tp * (local_tokens // 128) * (weight.shape[0] // 128)
    panel_group = 0
    workers = _device_workers(device)
    producer_limit = _MAX_PRODUCERS
    if (
        # Each 128-row panel must contain whole 8192-element receive chunks.
        hidden_size % 64 == 0
        and hidden_size >= 4 * panel_k
        and weight.numel() < 2**31
        and tokens * max(packed_heads * head_dim, hidden_size) < 2**31
        and 2 * full_jobs >= workers
        and workers > 32
    ):
        panel_group = 8
        producer_limit = min(_MAX_PRODUCERS, 4 * (tp - 1))
        block_m, block_k, warps = 128, panel_k, 4
        # FP32 operand tiles need twice the shared memory per pipeline stage.
        stages = 2 if hidden.dtype == torch.float32 else 4
    elif tokens >= 4096 and hidden_size == 2048 and tp == 2:
        block_m, block_k, warps, stages = 128, 32, 8, 1
    elif tokens >= 4096:
        block_m, block_k, warps, stages = 64, 64, 4, 1
    else:
        block_m, block_k, warps, stages = _MIN_TILE_ROWS, 32, 4, 2
    with torch.cuda.device(device):
        producers = min(
            producer_limit,
            triton.cdiv(local_tokens, block_m),
            workers - 1,
        )
        # Pack peer payloads for this launch. Signals always follow the full
        # allocation, even when a shorter input reuses a larger workspace.
        recv_rows = local_tokens
        if panel_group:
            recv_rows = min(local_tokens, 2 * producers * block_m)
        workspace = _get_workspace(
            group,
            device,
            local_tokens,
            hidden_size,
            q_heads + kv_heads if panel_group else 0,
            hidden.dtype,
            recv_rows,
            graph,
        )
        _persistent[(workers,)](
            hidden,
            weight,
            positions,
            q_norm,
            k_norm,
            cos_sin_cache,
            slot_mapping,
            kv_cache,
            q,
            k,
            v,
            gate,
            workspace.allocation,
            workspace.peers,
            workspace.epochs,
            workspace.panel_state,
            workspace.received,
            workspace.received_ready,
            workspace.rank,
            tp,
            workers,
            producers,
            workspace.data_words,
            workspace.ready_stride,
            local_tokens,
            hidden_size,
            q_heads,
            kv_heads,
            head_dim,
            rotary_dim,
            eps,
            sections[1],
            sections[2],
            *positions.stride(),
            cos_sin_cache.shape[0],
            cos_sin_cache.stride(0),
            slot_mapping.stride(0),
            kv_cache.shape[0],
            kv_cache.shape[2],
            *kv_cache.stride(),
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            PANEL_GROUP=panel_group,
            RECV_ROWS=recv_rows,
            num_warps=warps,
            num_stages=stages,
            pipeline="cpasync" if panel_group else "basic",
            scenario="storeCoalesce" if panel_group else "",
            launch_cooperative_grid=True,
        )
    return q, k, v, gate
