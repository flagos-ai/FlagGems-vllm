# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""MUSA stable MoE routing with block-local sorting and dense/sparse row gathering.

The specialization handles contiguous BF16 routing tables without scales, plus
small dense FP8 tables. Other layouts and dtypes use the shared Triton implementation.
"""

from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.moe_permute import (
    _int32_ids,
    _raw_pointer,
    _reserve_native_fields,
    _route,
    _scan,
    _sparse_copy,
)
from flaggems_vllm.ops.moe_permute import moe_permute as _generic_moe_permute
from flaggems_vllm.utils import libentry, libtuner

# Algorithmic partition shared by block sorting and map reconstruction.
_PARTITION = 512


@libentry()
@triton.jit
def _compact_plan(
    IDS,
    MAP,
    INV,
    PERM,
    OFF,
    R: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    B: tl.constexpr,
):
    expert = tl.program_id(0)
    row = tl.arange(0, B)
    if EP:
        key = _route(IDS, MAP, row, R, E, EP)
        key = tl.where(row < R, key, 2 * E + 1)
    else:
        key = tl.load(IDS + row, row < R, other=E + 1).to(tl.int32)
    match = key == expert
    rank = tl.cumsum(match.to(tl.int32)) - 1
    base = tl.sum((key < expert).to(tl.int32))
    dst = base + rank
    tl.store(INV + row, dst, match)
    tl.store(PERM + dst, tl.where((not EP) | (expert < L), row, R), match)
    if expert <= L:
        tl.store(OFF + expert, base.to(tl.int64))


@triton.jit
def _copy_no_scale_kernel(
    X, PERM, Y, R: tl.constexpr, H: tl.constexpr, K: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    src = tl.load(PERM + row)
    mask = (src < R) & (col < H)
    val = tl.load(X + (src // K) * H + col, mask, other=0)
    tl.store(Y + row * H + col, val, mask)


# Keep the compact path's fixed BF16/FP8 tiles. For other unscaled gathers,
# tune a kernel with no scale loads: FlagTree AABS otherwise ties B to the
# unused scale width S=0 and reduces every candidate to one element.
_compact_copy = libentry()(_copy_no_scale_kernel)
_tuned_copy_no_scale = libentry()(
    libtuner(configs=runtime.get_tuned_config("moe_permute_copy"), key=["R", "H", "K"])(
        _copy_no_scale_kernel
    )
)


def _copy_no_scale(x, perm, output, rows, hidden, topk):
    _tuned_copy_no_scale[lambda meta: (rows, triton.cdiv(hidden, meta["B"]))](
        x, perm, output, rows, hidden, topk
    )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mthreads_moe_permute_block_sort"),
    key=["R", "E", "EP", "PARTITION_PREFIX"],
)
@triton.jit
def _block_sort(
    IDS,
    MAP,
    COUNTS,
    RANK,
    R: tl.constexpr,
    E: tl.constexpr,
    EP: tl.constexpr,
    NB: tl.constexpr,
    BINS: tl.constexpr,
    PART: tl.constexpr,
    PARTITION_PREFIX: tl.constexpr,
):
    block = tl.program_id(0)
    lane = tl.arange(0, PART)
    row = block * PART + lane
    key = _route(IDS, MAP, row, R, E, EP)
    histogram = tl.histogram(key, BINS, mask=row < R)
    expert = tl.arange(0, BINS)
    base = tl.cumsum(histogram) - histogram
    tl.store(COUNTS + expert * NB + block, base if PARTITION_PREFIX else histogram)
    # Including the original lane in the sort key makes equal-key order exact.
    packed = tl.where(row < R, key, BINS - 1) * PART + lane
    ordered = tl.sort(packed, descending=False)
    sorted_key = ordered // PART
    source = block * PART + ordered % PART
    rank = lane - tl.gather(base, sorted_key, axis=0)
    tl.store(RANK + source, rank, source < R)


@libentry()
@triton.jit
def _scatter_maps(
    IDS,
    MAP,
    RANK,
    PREFIX,
    CHUNK_PREFIX,
    INV,
    PERM,
    OFF,
    SORTED_KEYS,
    SORTED_ROWS,
    SORT_KEYS,
    R: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    NB: tl.constexpr,
    PART: tl.constexpr,
    SCAN: tl.constexpr,
    HIER: tl.constexpr,
    B: tl.constexpr,
    PARTITION_PREFIX: tl.constexpr,
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    key = _route(IDS, MAP, row, R, E, EP)
    if PARTITION_PREFIX:
        part = tl.arange(0, triton.next_power_of_2(NB))
        # Earlier partitions contribute keys <= key. The current and later
        # partitions contribute keys < key. RANK handles ties in this partition.
        earlier = part[None, :] < (row // PART)[:, None]
        bins = key[:, None] + earlier.to(tl.int32)
        prefix = tl.load(
            PREFIX + bins * NB + part[None, :],
            (row[:, None] < R) & (part[None, :] < NB),
            other=0,
        )
        base = tl.sum(prefix, axis=1)
    else:
        pos = key * NB + row // PART
        base = tl.load(PREFIX + pos, row < R, other=0)
        if HIER:
            base += tl.load(CHUNK_PREFIX + pos // SCAN, row < R, other=0)
    dst = base + tl.load(RANK + row, row < R, other=0)
    tl.store(INV + row, dst, row < R)
    tl.store(PERM + dst, tl.where((not EP) | (key < L), row, R), row < R)
    if SORTED_KEYS is not None:
        tl.store(SORTED_KEYS + dst, key, row < R)
        tl.store(SORTED_ROWS + dst, row, row < R)
        if EP:
            tl.store(SORT_KEYS + row, key, row < R)
    if PARTITION_PREFIX:
        if tl.program_id(0) * B <= L:
            offsets = tl.load(
                PREFIX + row[:, None] * NB + part[None, :],
                (row[:, None] <= L) & (part[None, :] < NB),
                other=0,
            )
            tl.store(OFF + row, tl.sum(offsets, axis=1).to(tl.int64), row <= L)
    else:
        offset_pos = row * NB
        offset = tl.load(PREFIX + offset_pos, row <= L, other=0)
        if HIER:
            offset += tl.load(CHUNK_PREFIX + offset_pos // SCAN, row <= L, other=0)
        tl.store(OFF + row, offset.to(tl.int64), row <= L)


class _RoutingWorkspace:
    """Private capacity owned by an individual caller scratch, never global."""

    def __init__(self, capacity, experts, local, device, scratch, partition_prefix):
        self.capacity = capacity
        self.nb = triton.cdiv(capacity, _PARTITION)
        self.bins = triton.next_power_of_2(2 * experts + 1)
        size = self.nb * self.bins

        def empty(n, dtype=torch.int32):
            return torch.empty(n, dtype=dtype, device=device)

        self.rank = empty(capacity)
        self.counts = empty(size)
        # A reused workspace can see both algorithms as its route count changes.
        if scratch is not None or not partition_prefix:
            self.prefix = empty(size)
            self.sums = empty(triton.cdiv(size, 4096))
            self.chunk_prefix = empty(triton.cdiv(size, 4096))
            self.total = empty(1)
        if scratch is None:
            self.inverse = empty(capacity)
            self.forward = empty(capacity)
            self.offsets = empty(local + 1, torch.int64)


def moe_permute(
    hidden_states,
    a1q_scale,
    topk_ids,
    n_expert,
    n_local_expert=-1,
    expert_map=None,
    permuted_hidden_states=None,
    scratch=None,
):
    """Use the MUSA routing paths under the shared MoE permute contract."""
    x = hidden_states
    local = n_expert if n_local_expert == -1 else n_local_expert
    ep = expert_map is not None
    rows = topk_ids.numel()
    topk = topk_ids.size(1) if topk_ids.ndim == 2 else 0
    hidden = x.size(1) if x.ndim == 2 else 0
    medium_routes = topk >= 6 and 4096 < rows <= 8192
    large_top2 = topk == 2 and 8192 < rows <= 16384
    compact_dense = (
        not ep
        and local == n_expert
        and (
            (
                n_expert <= 8
                and topk == 2
                and hidden >= 4096
                and 2048 < rows <= 8192
                and (
                    x.dtype == torch.bfloat16
                    or (x.dtype == torch.float8_e4m3fn and rows <= 4096)
                )
            )
            or (
                n_expert <= 64
                and large_top2
                and hidden == 2048
                and x.dtype == torch.bfloat16
            )
        )
    )
    compact_ep = (
        ep
        and x.dtype == torch.bfloat16
        and hidden >= 2048
        and (
            (
                n_expert <= 64
                and medium_routes
                and (hidden >= 4096 or local * 4 >= n_expert)
            )
            or (n_expert <= 16 and large_top2)
        )
    )
    compact = scratch is None and (compact_dense or compact_ep)
    # Medium/large tables can sum their per-partition prefixes while emitting
    # maps. Cap the route count to keep the per-row reduction small.
    partition_prefix = hidden >= 2048 and (
        (large_top2 and (ep or scratch is None or hidden <= 4096 or n_expert < 128))
        or (topk >= 6 and 4096 < rows <= 40960 and (ep or hidden == 2048))
    )
    # Dense, medium-sized tables can already produce complete maps in one
    # launch using the shared Triton planner.
    shared_dense = not ep and medium_routes and (hidden >= 4096 or topk >= 8)
    if not (
        x.device.type == "musa"
        and x.ndim == 2
        and topk_ids.ndim == 2
        and (x.dtype == torch.bfloat16 or compact)
        and a1q_scale is None
        and 0 < n_expert <= 256
        and 0 <= local <= n_expert
        and 2048 < rows <= 65536
        and x.is_contiguous()
        and topk_ids.is_contiguous()
        and topk_ids.dtype in (torch.int32, torch.int64)
        and x.device == topk_ids.device
        and x.size(0) == topk_ids.size(0)
        and hidden > 0
        and not shared_dense
        and (
            compact
            or partition_prefix
            or ep
            or topk != 2
            or (scratch is None and n_expert < 128)
        )
        and (expert_map is None or expert_map.device == x.device)
        and (
            permuted_hidden_states is None
            or (
                permuted_hidden_states.dtype == x.dtype
                and permuted_hidden_states.device == x.device
                and permuted_hidden_states.is_contiguous()
            )
        )
    ):
        return _generic_moe_permute(
            x,
            a1q_scale,
            topk_ids,
            n_expert,
            n_local_expert,
            expert_map,
            permuted_hidden_states,
            scratch,
        )
    assert (
        hidden * x.element_size() % 16 == 0
    ), "permue kernel need hidden dim align to 16B"
    output = permuted_hidden_states
    if output is None:
        output = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
    assert output.size() == (
        rows,
        hidden,
    ), f"Expected permuted hidden states to be {(rows, hidden)} but got {output.size()}"
    device_fn = runtime.torch_device_fn
    context = (
        nullcontext()
        if x.device.index == device_fn.current_device()
        else device_fn.device(x.device)
    )
    with context:
        if compact:
            # With few experts, one scan per routing bin avoids private workspace.
            inverse = torch.empty(rows, dtype=torch.int32, device=x.device)
            forward = torch.empty_like(inverse)
            offsets = torch.empty(local + 1, dtype=torch.int64, device=x.device)
            mapping = _raw_pointer(expert_map, tl.int32, n_expert * 4) if ep else None
            bins = 2 * n_expert + 1 if ep else n_expert + 1
            _compact_plan[(bins,)](
                topk_ids,
                mapping,
                inverse,
                forward,
                offsets,
                rows,
                n_expert,
                local,
                ep,
                triton.next_power_of_2(rows),
                num_warps=8,
                num_stages=1,
            )
            if ep:
                _sparse_copy[lambda meta: (meta["CTAS"],)](
                    x, forward, offsets, output, rows, hidden, topk, local
                )
                return output, None, offsets, inverse, forward
            source, target = x, output
            block = 1024
            if x.element_size() == 1:
                # Copy FP8 as bytes to preserve all payload bits.
                source = triton.reinterpret(x, tl.uint8)
                target = triton.reinterpret(output, tl.uint8)
                block = 2048
            _compact_copy[(rows, triton.cdiv(hidden, block))](
                source,
                forward,
                target,
                rows,
                hidden,
                topk,
                block,
                num_warps=4,
                num_stages=1,
            )
            return output, None, offsets, inverse, forward
        if scratch is not None:
            assert x.device == scratch.device
            assert n_expert == scratch.num_experts
            assert local == scratch.num_local_experts
            _reserve_native_fields(scratch, rows)
            scratch.token_expert_indices
            workspace = getattr(scratch, "_mthreads_moe_permute", None)
            if workspace is None or workspace.capacity < scratch.max_expanded_rows:
                workspace = _RoutingWorkspace(
                    scratch.max_expanded_rows,
                    n_expert,
                    local,
                    x.device,
                    scratch,
                    partition_prefix,
                )
                scratch._mthreads_moe_permute = workspace
            inverse = scratch.inv_permuted_idx[:rows]
            forward = scratch.permuted_idx[:rows]
            offsets = scratch.expert_first_token_offset
            sorted_keys, sorted_rows = (
                scratch.permuted_experts_id,
                scratch.sorted_row_idx,
            )
            sort_keys = scratch.topk_ids_for_sort
        else:
            workspace = _RoutingWorkspace(
                rows, n_expert, local, x.device, None, partition_prefix
            )
            inverse, forward, offsets = (
                workspace.inverse,
                workspace.forward,
                workspace.offsets,
            )
            sorted_keys = sorted_rows = sort_keys = None
        ids = _int32_ids(topk_ids, scratch, expert_map is not None)
        mapping = (
            None
            if expert_map is None
            else _raw_pointer(expert_map, tl.int32, n_expert * 4)
        )
        nb = triton.cdiv(rows, _PARTITION)
        bins = triton.next_power_of_2(2 * n_expert + 1 if ep else n_expert + 1)
        _block_sort[(nb,)](
            ids,
            mapping,
            workspace.counts,
            workspace.rank,
            rows,
            n_expert,
            ep,
            nb,
            bins,
            _PARTITION,
            partition_prefix,
        )
        if partition_prefix:
            prefix, chunk_prefix, scan, hierarchical = workspace.counts, None, 0, False
            map_rows = 32
        else:
            prefix, chunk_prefix = workspace.prefix, workspace.chunk_prefix
            count = bins * nb
            scan = min(4096, triton.next_power_of_2(count))
            chunks = triton.cdiv(count, scan)
            hierarchical = chunks > 1
            _scan[(chunks,)](workspace.counts, prefix, workspace.sums, count, scan)
            if hierarchical:
                _scan[(1,)](
                    workspace.sums,
                    chunk_prefix,
                    workspace.total,
                    chunks,
                    triton.next_power_of_2(chunks),
                )
            map_rows = 256
        _scatter_maps[(triton.cdiv(max(rows, local + 1), map_rows),)](
            ids,
            mapping,
            workspace.rank,
            prefix,
            chunk_prefix,
            inverse,
            forward,
            offsets,
            sorted_keys,
            sorted_rows,
            sort_keys,
            rows,
            n_expert,
            local,
            ep,
            nb,
            _PARTITION,
            scan,
            hierarchical,
            map_rows,
            partition_prefix,
            num_warps=4,
        )
        if ep:
            # Schedule only local rows, including for the medium-size tables
            # that otherwise launch mostly masked dense-copy thread blocks.
            _sparse_copy[lambda meta: (meta["CTAS"],)](
                x, forward, offsets, output, rows, hidden, topk, local
            )
        else:
            _copy_no_scale(x, forward, output, rows, hidden, topk)
    return output, None, offsets, inverse, forward
