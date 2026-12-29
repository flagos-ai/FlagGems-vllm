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

"""TLE/SQMMA dense BF16 paged MLA decode for MThreads PH1 (MTT S5000).

This is the hardware-matched fast path for ``flash_mla`` with the dense
``block_size == 64`` layout.  It follows the MThreads V32 BF16 MLA pipeline:

* one producer warpgroup gathers each 64-token page straight into shared memory
  with the MUSA robust G2S copy intrinsic (``llvm.musa.memcpy.g2s.robust.v4``),
  which is issued through the ``_flash_mla_musa_common`` extern library;
* two consumer warpgroups (one per 256-dim half of the 576-dim Q/K layout)
  drive SQMMA ``wgmma`` for QK and PV, exchange the shared K tile, and run
  the online softmax through the MUSA vector intrinsics (``exp2.f.bst2``,
  ``max.f.bst4``, ``add.f.bst2``) with two-value exp2 packing;
* the K/V copy uses a single shared staging buffer handed off between the
  two halves (consumer0 frees it for half1, consumer1 frees it for the next
  tile) so the 512-byte BF16 token rows fit under the 192 KiB shared-memory
  limit while still overlapping copy and compute across tiles; full tiles skip
  the per-tile mask path and the rope copy shares the half-0 copy group;
* the grid is ordered ``(head_group, part, request)`` so the two 64-head
  groups of a request are scheduled next to each other and share KV pages in
  L2, and long sequences adaptively split their tile range into two or three
  parts to fill the SMs before merging the normalized partial outputs in FP32;
* the SQMMA kernel enables the MUSA vector-math options plus the FlagTree LLC
  SQMMA scheduling/fusion option set.
"""

import functools
import math

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_vllm.runtime.backend._mthreads.ops._flash_mla_musa_common import (
    _BF16_VEC_OPTS,
    _C2,
    _CV4,
    _PC,
    BOTH_CONSUMER_WARPS,
    CONSUMER_WARPS,
    COPY16_BYTES,
    COPY16_ELEMENTS,
    EMPTY_SCORE,
    HALF_DIM,
    HEADS,
    PACKED_LANES_16,
    PRODUCER_WARPS,
    PV_TILE,
    ROPE_DIM,
    ROPE_LANES,
    TOKEN_TILE,
    _extern_libs,
    _inline,
    _online_softmax,
    _pack_kv,
    _pv_accum,
    _unpack_bf16_quads,
    copy_sixteen,
    copy_wait,
    lma_wait,
)
from flaggems_vllm.utils import libentry

_QK_DIM = tl.constexpr(576)
_OUT_DIM = tl.constexpr(512)
_TOKEN_BYTES = tl.constexpr(1152)
_PAGE_BYTES = tl.constexpr(64 * 1152)
_ROPE_BYTE_OFF = tl.constexpr(1024)
_LOG2E = 1.4426950408889634
_LLC_OPTIONS = (
    "-mtgpu-opt-level=2 -mtgpu-combine-instr-with-burst=0 "
    "-mtgpu-combine-fop-instr=1 -misched=mtgpu-max-ilp"
)
_DENSE_TLE_OPTS = {**_BF16_VEC_OPTS, "llc_options": _LLC_OPTIONS}


@functools.cache
def _mp_count(device_index: int) -> int:
    try:
        return int(torch.musa.get_device_properties(device_index).multi_processor_count)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return 0


def _choose_parts(
    batch: int, head_groups: int, max_seqlen_pad: int, device_index: int
) -> int:
    """Pick 1/2/3/4 sequence parts to fill SMs when the split pays for combine."""
    mp_count = _mp_count(device_index)
    if mp_count <= 0 or batch <= 0 or max_seqlen_pad <= 0:
        return 1
    base_ctas = batch * head_groups
    max_tiles = (max_seqlen_pad + 63) // 64
    # Combine/pipeline overhead in units of one wave-tile, calibrated on PH1
    # from 4-part splits: partial write, extra Q load and combine kernel time.
    overhead_by_parts = (0.0, 0.0, 21.0, 37.0, 45.0)

    def cost(parts: int) -> float:
        waves = (base_ctas * parts + mp_count - 1) // mp_count
        tiles_part = (max_tiles + parts - 1) // parts
        return waves * tiles_part + overhead_by_parts[parts]

    best_parts, best_cost = 1, cost(1)
    for parts in (2, 3, 4):
        if parts > max_tiles:
            continue
        candidate = cost(parts)
        if candidate < best_cost:
            best_parts, best_cost = parts, candidate
    return best_parts


TLE_DENSE_PRIMITIVES = (
    "load",
    "gpu.alloc",
    "gpu.alloc_barrier",
    "gpu.alloc_barriers",
    "gpu.barrier_arrive",
    "gpu.barrier_wait",
    "gpu.local_ptr",
    "gpu.set_layout",
    "gpu.warp_specialize",
    "gpu.wgmma",
    "gpu.wgmma_wait",
)


@triton.jit
def _load_dense_raw(raw_buf):
    """Load a linear (64 x 256) BF16 shared tile as packed uint64 registers."""
    pr = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(256, 320) - 256)[:, None], (TOKEN_TILE, HALF_DIM // 4)
        ),
        _CV4,
    )
    pc = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(512, 576) - 512)[None, :], (TOKEN_TILE, HALF_DIM // 4)
        ),
        _CV4,
    )
    return tl.load(
        tle.gpu.local_ptr(raw_buf, (pr, pc * 4)).to(tl.pointer_type(tl.uint64, 3)),
        volatile=False,
    )


@triton.jit
def _produce_dense(
    cache,
    block_table,
    lengths,
    raw,
    krope,
    mask_shared,
    raw_empty0,
    raw_empty1,
    rope_empty,
    raw_full0,
    raw_full1,
    stride_btb,
    stride_page,
    pages,
    PARTS: tl.constexpr,
):
    req = tl.program_id(2)
    part = tl.program_id(1)
    length = tl.load(lengths + req)
    tiles = (length + TOKEN_TILE - 1) // TOKEN_TILE
    base_t = tiles // PARTS
    rem_t = tiles % PARTS
    begin_t = part * base_t + tl.minimum(part, rem_t)
    end_t = begin_t + base_t + tl.where(part < rem_t, 1, 0)
    row = tle.gpu.set_layout(tl.arange(0, TOKEN_TILE), tle.gpu.SlicedEncoding(1, _PC))
    source_row = row % 8 * 8 + row // 8
    rr = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(64, 128) - 64)[:, None], (TOKEN_TILE, PACKED_LANES_16)
        ),
        _PC,
    )
    cc = tle.gpu.set_layout(
        tl.broadcast_to(
            (tl.arange(256, 272) - 256)[None, :], (TOKEN_TILE, PACKED_LANES_16)
        ),
        _PC,
    )
    rrope = tle.gpu.set_layout(
        tl.broadcast_to((tl.arange(128, 192) - 128)[:, None], (TOKEN_TILE, ROPE_LANES)),
        _PC,
    )
    crope = tle.gpu.set_layout(
        tl.broadcast_to((tl.arange(384, 392) - 384)[None, :], (TOKEN_TILE, ROPE_LANES)),
        _PC,
    )
    bound = tl.maximum(pages - 1, 0).to(tl.uint64) * stride_page.to(
        tl.uint64
    ) + tl.full((), _PAGE_BYTES, tl.uint64)
    c_u64 = cache.to(tl.uint64)
    bt = block_table + req * stride_btb
    step = 0
    for block in tl.range(begin_t, end_t, num_stages=1):
        sp = step & 1
        page = tl.load(bt + block)
        base = (
            cache
            + page.to(tl.int64) * stride_page
            + source_row.to(tl.int64) * _TOKEN_BYTES
        )
        pos = block * TOKEN_TILE + source_row
        good = pos < length
        # Half 0 (dims 0..255, 512 bytes/token).  Issuing these copies before
        # waiting on rope_empty lets half 0 move while consumer0 finishes the
        # previous tile's rope wgmma; the rope copy joins the same copy group
        # before copy_wait, so krope is ready when raw_full0 is signalled.
        tle.gpu.barrier_wait(raw_empty0, phaseIdx=sp)
        if block >= length // TOKEN_TILE:
            tl.store(tle.gpu.local_ptr(mask_shared, (row,)), good.to(tl.int32))
        copy_sixteen(
            tle.gpu.local_ptr(raw, (rr, cc * COPY16_ELEMENTS))
            .to(tl.uint64)
            .to(tl.uint32),
            (base[:, None] + cc * COPY16_BYTES).to(tl.uint64),
            c_u64,
            bound,
        )
        copy_sixteen(
            tle.gpu.local_ptr(raw, (rr, 128 + cc * COPY16_ELEMENTS))
            .to(tl.uint64)
            .to(tl.uint32),
            (base[:, None] + 256 + cc * COPY16_BYTES).to(tl.uint64),
            c_u64,
            bound,
        )
        # Rope (64 bf16) goes straight into the wgmma operand buffer.
        tle.gpu.barrier_wait(rope_empty, phaseIdx=sp)
        copy_sixteen(
            tle.gpu.local_ptr(krope, (rrope, crope * COPY16_ELEMENTS))
            .to(tl.uint64)
            .to(tl.uint32),
            (base[:, None] + _ROPE_BYTE_OFF + crope * COPY16_BYTES).to(tl.uint64),
            c_u64,
            bound,
        )
        copy_wait(tl.full((), 0, tl.int32))
        tle.gpu.barrier_arrive(raw_full0, phaseIdx=sp)
        # Half 1 (dims 256..511, 512 bytes/token) reuses the raw buffer once
        # consumer0 has moved half 0 into registers.
        tle.gpu.barrier_wait(raw_empty1, phaseIdx=sp)
        copy_sixteen(
            tle.gpu.local_ptr(raw, (rr, cc * COPY16_ELEMENTS))
            .to(tl.uint64)
            .to(tl.uint32),
            (base[:, None] + 512 + cc * COPY16_BYTES).to(tl.uint64),
            c_u64,
            bound,
        )
        copy_sixteen(
            tle.gpu.local_ptr(raw, (rr, 128 + cc * COPY16_ELEMENTS))
            .to(tl.uint64)
            .to(tl.uint32),
            (base[:, None] + 768 + cc * COPY16_BYTES).to(tl.uint64),
            c_u64,
            bound,
        )
        copy_wait(tl.full((), 0, tl.int32))
        tle.gpu.barrier_arrive(raw_full1, phaseIdx=sp)
        step += 1


@triton.jit
def _consume_dense(
    q,
    qa,
    qb,
    qrope,
    lengths,
    raw,
    k_bf16,
    krope,
    mask_shared,
    ps,
    v0,
    v1,
    v_free,
    alpha_shared,
    inverse_shared,
    qready,
    raw_empty0,
    raw_empty1,
    raw_full0,
    raw_full1,
    rope_empty,
    ka_free,
    kb_ready,
    pfull,
    pempty,
    final,
    done,
    out,
    partial,
    partial_lse,
    score_to_log2,
    HALF: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
    PARTS: tl.constexpr,
):
    req = tl.program_id(2)
    part = tl.program_id(1)
    hg = tl.program_id(0) if HEAD_GROUPS > 1 else 0
    req_hg = req * HEAD_GROUPS + hg
    h = tl.arange(0, HEADS)
    vcol = tl.arange(0, PV_TILE)
    q_base = q + req_hg * HEADS * _QK_DIM
    qt = tle.load(
        q_base
        + h[:, None] * _QK_DIM
        + HALF * HALF_DIM
        + tl.arange(0, HALF_DIM)[None, :],
        is_async=True,
    )
    if HALF == 0:
        tl.store(tle.gpu.local_ptr(qa), qt)
    else:
        tl.store(tle.gpu.local_ptr(qb), qt)
        qr = tle.load(
            q_base + h[:, None] * _QK_DIM + 512 + tl.arange(0, ROPE_DIM)[None, :],
            is_async=True,
        )
        tl.store(tle.gpu.local_ptr(qrope), qr)
    lma_wait(tl.full((), 0, tl.int32))
    phase = 0
    tle.gpu.barrier_arrive(qready, phaseIdx=phase)
    tle.gpu.barrier_wait(qready, phaseIdx=phase)

    length = tl.load(lengths + req)
    tiles = (length + TOKEN_TILE - 1) // TOKEN_TILE
    base_t = tiles // PARTS
    rem_t = tiles % PARTS
    begin_t = part * base_t + tl.minimum(part, rem_t)
    end_t = begin_t + base_t + tl.where(part < rem_t, 1, 0)
    maximum = tl.full((HEADS,), EMPTY_SCORE, tl.float32)
    denominator = tl.zeros((HEADS,), tl.float32)
    o0 = tl.zeros((HEADS, PV_TILE), tl.float32)
    o1 = tl.zeros((HEADS, PV_TILE), tl.float32)
    step = 0
    for block in tl.range(begin_t, end_t, num_stages=1):
        sp = step & 1
        if HALF == 0:
            tle.gpu.barrier_wait(raw_full0, phaseIdx=sp)
            raw_reg = _inline(_load_dense_raw, (raw,))
            if block < length // TOKEN_TILE:
                valid = tl.full((TOKEN_TILE,), True, tl.int1)
            else:
                valid = (
                    tl.load(tle.gpu.local_ptr(mask_shared, (h,)), volatile=False) != 0
                )
            lma_wait(tl.full((), 0, tl.int32))
            tle.gpu.barrier_arrive(raw_empty1, phaseIdx=sp)
            kv = _inline(_unpack_bf16_quads, (raw_reg,))
            tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(k_bf16), _C2), kv)
            init_s = tl.broadcast_to(
                tl.where(valid[None, :], 0.0, float("-inf")),
                (HEADS, TOKEN_TILE),
            )
            score = tle.gpu.wgmma_wait(
                0, tle.gpu.wgmma(qa, k_bf16, init_s, trans_b=True)
            )
            tle.gpu.barrier_arrive(ka_free, phaseIdx=sp)
            tle.gpu.barrier_wait(kb_ready, phaseIdx=sp)
            score = tle.gpu.wgmma(qb, k_bf16, score, trans_b=True)
            score = tle.gpu.wgmma(qrope, krope, score, trans_b=True)
            score = tle.gpu.wgmma_wait(0, score)
            tle.gpu.barrier_arrive(rope_empty, phaseIdx=sp)
            maximum, denominator, alpha = _inline(
                _online_softmax,
                (
                    score,
                    maximum,
                    denominator,
                    score_to_log2,
                    ps,
                    alpha_shared,
                    h,
                    pempty,
                    pfull,
                    sp,
                ),
            )
        else:
            tle.gpu.barrier_wait(raw_full1, phaseIdx=sp)
            raw_reg = _inline(_load_dense_raw, (raw,))
            lma_wait(tl.full((), 0, tl.int32))
            tle.gpu.barrier_arrive(raw_empty0, phaseIdx=sp)
            kv = _inline(_unpack_bf16_quads, (raw_reg,))
            tle.gpu.barrier_wait(ka_free, phaseIdx=sp)
            tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(k_bf16), _C2), kv)
            # Pack the PV operand while the shared store drains, then keep the
            # LMA fence before signalling kb_ready to consumer0.
            packed_kv = _inline(_pack_kv, (kv,))
            lma_wait(tl.full((), 0, tl.int32))
            tle.gpu.barrier_arrive(kb_ready, phaseIdx=sp)
            tle.gpu.barrier_wait(pfull, phaseIdx=sp)
            alpha = tl.load(tle.gpu.local_ptr(alpha_shared, (h,)))
            tle.gpu.barrier_wait(v_free, phaseIdx=sp)
        if HALF == 0:
            packed_kv = _inline(_pack_kv, (kv,))
        o0, o1 = _inline(
            _pv_accum,
            (
                packed_kv,
                o0,
                o1,
                alpha,
                ps,
                v0,
                v1,
                v_free,
                pempty,
                sp,
                HALF,
            ),
        )
        step += 1

    if HALF == 0:
        inverse = tl.where(denominator > 0.0, 1.0 / denominator, 0.0)
        tl.store(tle.gpu.local_ptr(inverse_shared, (h,)), inverse)
        if PARTS > 1:
            lse2 = tl.where(
                denominator > 0.0,
                tl.log2(tl.where(denominator > 0.0, denominator, 1.0))
                + maximum * score_to_log2,
                float("-inf"),
            )
            slot_l = (req_hg * PARTS + part) * HEADS + h
            tl.store(partial_lse + slot_l, lse2)
        lma_wait(tl.full((), 0, tl.int32))
        tle.gpu.barrier_arrive(final, phaseIdx=phase)
    else:
        tle.gpu.barrier_wait(final, phaseIdx=phase)
        inverse = tl.load(tle.gpu.local_ptr(inverse_shared, (h,)))
    offset = h[:, None] * _OUT_DIM + HALF * HALF_DIM + vcol[None, :]
    if PARTS == 1:
        out_addr = out + req_hg * (HEADS * _OUT_DIM) + offset
    else:
        slot = req_hg * PARTS + part
        out_addr = partial + slot * (HEADS * _OUT_DIM) + offset
    tl.store(out_addr, (o0 * inverse[:, None]).to(tl.bfloat16))
    tl.store(out_addr + PV_TILE, (o1 * inverse[:, None]).to(tl.bfloat16))
    tle.gpu.barrier_arrive(done, phaseIdx=phase)
    tle.gpu.barrier_wait(done, phaseIdx=phase)


@libentry()
@triton.jit
def _attention_dense_ws(
    q,
    cache,
    block_table,
    lengths,
    out,
    partial,
    partial_lse,
    score_to_log2,
    stride_btb,
    stride_page,
    pages,
    HEAD_GROUPS: tl.constexpr,
    PARTS: tl.constexpr,
):
    qa = tle.gpu.alloc((HEADS, HALF_DIM), tl.bfloat16)
    qb = tle.gpu.alloc((HEADS, HALF_DIM), tl.bfloat16)
    qrope = tle.gpu.alloc((HEADS, ROPE_DIM), tl.bfloat16)
    raw = tle.gpu.alloc((TOKEN_TILE, HALF_DIM), tl.bfloat16, nv_mma_shared_layout=False)
    k_bf16 = tle.gpu.alloc((TOKEN_TILE, HALF_DIM), tl.bfloat16)
    krope = tle.gpu.alloc((TOKEN_TILE, ROPE_DIM), tl.bfloat16)
    ps = tle.gpu.alloc((HEADS, TOKEN_TILE), tl.bfloat16)
    v0 = tle.gpu.alloc((TOKEN_TILE, PV_TILE), tl.bfloat16)
    v1 = tle.gpu.alloc((TOKEN_TILE, PV_TILE), tl.bfloat16)
    mask_shared = tle.gpu.alloc((TOKEN_TILE,), tl.int32, nv_mma_shared_layout=False)
    alpha = tle.gpu.alloc((HEADS,), tl.float32, nv_mma_shared_layout=False)
    inverse = tle.gpu.alloc((HEADS,), tl.float32, nv_mma_shared_layout=False)
    raw_empty0 = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS, init=tle.gpu.READY)
    raw_empty1 = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    raw_full0 = tle.gpu.alloc_barrier(arrive_count=PRODUCER_WARPS)
    raw_full1 = tle.gpu.alloc_barrier(arrive_count=PRODUCER_WARPS)
    rope_empty = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS, init=tle.gpu.READY)
    qready = tle.gpu.alloc_barrier(arrive_count=BOTH_CONSUMER_WARPS)
    v_free = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    ka_free = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    kb_ready = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    pfull = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    pempty = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS, init=tle.gpu.READY)
    final = tle.gpu.alloc_barrier(arrive_count=CONSUMER_WARPS)
    done = tle.gpu.alloc_barrier(arrive_count=BOTH_CONSUMER_WARPS)
    common = (
        q,
        qa,
        qb,
        qrope,
        lengths,
        raw,
        k_bf16,
        krope,
        mask_shared,
        ps,
        v0,
        v1,
        v_free,
        alpha,
        inverse,
        qready,
        raw_empty0,
        raw_empty1,
        raw_full0,
        raw_full1,
        rope_empty,
        ka_free,
        kb_ready,
        pfull,
        pempty,
        final,
        done,
        out,
        partial,
        partial_lse,
        score_to_log2,
    )
    prod = (
        cache,
        block_table,
        lengths,
        raw,
        krope,
        mask_shared,
        raw_empty0,
        raw_empty1,
        rope_empty,
        raw_full0,
        raw_full1,
        stride_btb,
        stride_page,
        pages,
    )
    tle.gpu.warp_specialize(
        [
            (_consume_dense, common + (0, HEAD_GROUPS, PARTS)),
            (_consume_dense, common + (1, HEAD_GROUPS, PARTS)),
            (_produce_dense, prod + (PARTS,)),
        ],
        worker_num_warps=[8, 4],
        worker_num_regs=[232, 48],
    )


@libentry()
@triton.jit
def _combine_dense(
    partial,
    partial_lse,
    out,
    PARTS: tl.constexpr,
    GROUP: tl.constexpr,
):
    """Merge normalized split outputs using their log2 log-sum-exp values."""
    bhg = tl.program_id(0)
    h = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    d = tl.arange(0, _OUT_DIM)
    rows = h[:, None] * _OUT_DIM + d[None, :]
    maximum = tl.full((GROUP,), float("-inf"), tl.float32)
    denominator = tl.zeros((GROUP,), tl.float32)
    result = tl.zeros((GROUP, _OUT_DIM), tl.float32)
    for part in range(PARTS):
        idx = bhg * PARTS + part
        value = tl.load(partial_lse + idx * HEADS + h)
        new_max = tl.maximum(maximum, value)
        safe = tl.where(new_max == float("-inf"), 0.0, new_max)
        alpha = tl.exp2(maximum - safe)
        weight = tl.exp2(value - safe)
        piece = tl.load(partial + idx * HEADS * _OUT_DIM + rows).to(tl.float32)
        result = result * alpha[:, None] + piece * weight[:, None]
        denominator = denominator * alpha + weight
        maximum = new_max
    factor = tl.where(denominator > 0.0, 1.0 / denominator, 0.0)
    tl.store(
        out + bhg * HEADS * _OUT_DIM + rows,
        (result * factor[:, None]).to(tl.bfloat16),
    )


def flash_mla_dense_tle(
    q: torch.Tensor,
    block_table: torch.Tensor,
    blocked_k: torch.Tensor,
    cache_seqlens: torch.Tensor,
    b: int,
    h_q: int,
    d: int,
    dv: int,
    max_seqlen_pad: int = 0,
) -> torch.Tensor:
    """Run the PH1 dense BF16 TLE pipeline and return ``(b, 1, h_q, dv)``."""
    head_groups = h_q // HEADS
    parts = _choose_parts(b, head_groups, max_seqlen_pad, q.device.index or 0)
    q_c = q.contiguous().view(-1, d)
    block_table_c = block_table.contiguous()
    cache_seqlens_c = cache_seqlens.contiguous()
    kv_u8 = blocked_k.contiguous().view(torch.uint8)
    out = torch.empty((b * h_q, dv), dtype=q.dtype, device=q.device)
    if parts > 1:
        partial = torch.empty(
            (b * head_groups * parts, HEADS, dv),
            dtype=q.dtype,
            device=q.device,
        )
        partial_lse = torch.empty(
            (b * head_groups * parts, HEADS),
            dtype=torch.float32,
            device=q.device,
        )
    else:
        partial = out
        partial_lse = out
    score_to_log2 = (1.0 / math.sqrt(d)) * _LOG2E
    grid = (max(head_groups, 1), parts, b)
    _attention_dense_ws[grid](
        q_c,
        kv_u8,
        block_table_c,
        cache_seqlens_c,
        out,
        partial,
        partial_lse,
        score_to_log2,
        block_table_c.stride(0),
        kv_u8.stride(0),
        kv_u8.shape[0],
        HEAD_GROUPS=head_groups,
        PARTS=parts,
        extern_libs=_extern_libs(),
        **_DENSE_TLE_OPTS,
    )
    if parts > 1:
        group = 2
        _combine_dense[(b * head_groups, HEADS // group)](
            partial,
            partial_lse,
            out,
            PARTS=parts,
            GROUP=group,
            num_warps=4,
            num_stages=1,
        )
    return out.view(b, 1, h_q, dv)
