# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""MetaX stable MoE permutation with a block-sort routing planner.

Count and sort each 512-route partition once, then scan expert-major counts to
recover stable global ranks. EP gathering visits only local activation rows.
Other layouts, route dtypes and scale formats retain the shared Triton entry;
there is no PyTorch compute fallback and no host read of routing tensors.
"""

from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.moe_permute import (
    _copy,
    _copy_narrow,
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
@libtuner(
    configs=runtime.get_tuned_config("metax_moe_permute_block_sort"),
    key=["R", "E", "EP"],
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
):
    block = tl.program_id(0)
    lane = tl.arange(0, PART)
    row = block * PART + lane
    key = _route(IDS, MAP, row, R, E, EP)
    histogram = tl.histogram(key, BINS, mask=row < R)
    expert = tl.arange(0, BINS)
    tl.store(COUNTS + expert * NB + block, histogram)
    base = tl.cumsum(histogram) - histogram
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
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    key = _route(IDS, MAP, row, R, E, EP)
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
    offset_pos = row * NB
    offset = tl.load(PREFIX + offset_pos, row <= L, other=0)
    if HIER:
        offset += tl.load(CHUNK_PREFIX + offset_pos // SCAN, row <= L, other=0)
    tl.store(OFF + row, offset.to(tl.int64), row <= L)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("metax_moe_permute_direct_plan"),
    key=["R", "E"],
)
@triton.jit
def _direct_plan(
    IDS,
    MAP,
    INV,
    PERM,
    OFF,
    R: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    BR: tl.constexpr,
):
    # Small EP tables benefit from one bounded scan per key: two launches
    # (plan + local copy), without histogram/prefix workspace allocations.
    expert = tl.program_id(0)
    row = tl.arange(0, BR)
    key = _route(IDS, MAP, row, R, E, True)
    match = (row < R) & (key == expert)
    rank = tl.cumsum(match.to(tl.int32)) - 1
    base = tl.sum(((row < R) & (key < expert)).to(tl.int32))
    destination = base + rank
    tl.store(INV + row, destination, match)
    tl.store(PERM + destination, tl.where(expert < L, row, R), match)
    if expert <= L:
        tl.store(OFF + expert, base.to(tl.int64))


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("metax_moe_permute_scatter_copy"),
    key=["R", "H", "E"],
)
@triton.jit
def _scatter_copy(
    X,
    IDS,
    RANK,
    PREFIX,
    CHUNK_PREFIX,
    INV,
    PERM,
    OFF,
    Y,
    R: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    NB: tl.constexpr,
    PART: tl.constexpr,
    SCAN: tl.constexpr,
    HIER: tl.constexpr,
    B: tl.constexpr,
):
    # Read source rows in token order to reuse top-k duplicates in cache.
    # Mapping and scatter share a launch; activation storage stays opaque.
    row = tl.program_id(0)
    column = tl.program_id(1) * B + tl.arange(0, B)
    value = tl.load(X + (row // K) * H + column, column < H, other=0)
    key = tl.load(IDS + row).to(tl.int32)
    position = key * NB + row // PART
    base = tl.load(PREFIX + position)
    if HIER:
        base += tl.load(CHUNK_PREFIX + position // SCAN)
    destination = base + tl.load(RANK + row)
    if tl.program_id(1) == 0:
        tl.store(INV + row, destination)
        tl.store(PERM + destination, row)
        offset_position = row * NB
        offset = tl.load(PREFIX + offset_position, row <= L, other=0)
        if HIER:
            offset += tl.load(CHUNK_PREFIX + offset_position // SCAN, row <= L, other=0)
        tl.store(OFF + row, offset.to(tl.int64), row <= L)
    tl.store(Y + destination * H + column, value, column < H)


class _RoutingWorkspace:
    """Private capacity owned by an individual caller scratch, never global."""

    def __init__(self, capacity, experts, local, device, scratch):
        self.capacity = capacity
        self.nb = triton.cdiv(capacity, _PARTITION)
        self.bins = triton.next_power_of_2(2 * experts + 1)
        size = self.nb * self.bins

        def empty(n, dtype=torch.int32):
            return torch.empty(n, dtype=dtype, device=device)

        self.rank = empty(capacity)
        self.counts = empty(size)
        self.prefix = empty(size)
        self.sums = empty(triton.cdiv(size, 4096))
        self.chunk_prefix = empty(triton.cdiv(size, 4096))
        self.total = empty(1)
        if scratch is None:
            self.inverse = empty(capacity)
            self.forward = empty(capacity)
            self.offsets = empty(local + 1, torch.int64)


def _simple_scale(scale, x):
    return (
        scale is None
        or scale.ndim <= 1
        or (
            scale.ndim == 2
            and scale.dtype == torch.float32
            and scale.device == x.device
            and scale.is_contiguous()
            and not scale.is_neg()
            and scale.size(0) >= x.size(0)
        )
    )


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
    """Preserve native storage semantics with bounded per-block routing work."""
    x = hidden_states
    local = n_expert if n_local_expert == -1 else n_local_expert
    if not (
        # Small dense expert tables already have a cheaper shared plan. The
        # block-sort pipeline targets EP or large, many-expert dense routing.
        (expert_map is not None or (n_expert >= 128 and topk_ids.numel() > 8192))
        and x.device.type == "cuda"
        and runtime.device.vendor_name == "metax"
        and x.ndim == 2
        and topk_ids.ndim == 2
        and x.dtype
        in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
            torch.uint8,
        )
        and _simple_scale(a1q_scale, x)
        and 0 < n_expert <= 256
        and 0 <= local <= n_expert
        and 2048 <= topk_ids.numel() <= 65536
        and x.is_contiguous()
        and topk_ids.is_contiguous()
        and topk_ids.dtype in (torch.int32, torch.int64)
        and x.device == topk_ids.device
        and x.size(0) == topk_ids.size(0)
        and x.size(1) > 0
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
    tokens, hidden = x.shape
    topk = topk_ids.size(1)
    rows = tokens * topk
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
    permuted_scale = a1q_scale
    scale_bytes = 0
    if a1q_scale is not None and a1q_scale.ndim > 1:
        scale_bytes = a1q_scale.size(1) * a1q_scale.element_size()
        permuted_scale = torch.empty(
            (rows, a1q_scale.size(1)), dtype=a1q_scale.dtype, device=x.device
        )
    scale_input = triton.reinterpret(a1q_scale, tl.uint8) if scale_bytes else None
    scale_output = triton.reinterpret(permuted_scale, tl.uint8) if scale_bytes else None
    # Copy opaque activation payloads without FP8 conversions or NaN changes.
    bits = {1: tl.uint8, 2: tl.uint16, 4: tl.uint32}[x.element_size()]
    xp, yp = triton.reinterpret(x, bits), triton.reinterpret(output, bits)
    device_fn = runtime.torch_device_fn
    context = (
        nullcontext()
        if x.device.index == device_fn.current_device()
        else device_fn.device(x.device)
    )
    direct = (
        scratch is None
        and expert_map is not None
        and scale_bytes == 0
        and (rows <= 2048 or (rows <= 16384 and n_expert <= 64 and topk == 2))
    )
    with context:
        if direct:
            workspace = None
            inverse = torch.empty(rows, dtype=torch.int32, device=x.device)
            forward = torch.empty(rows, dtype=torch.int32, device=x.device)
            offsets = torch.empty(local + 1, dtype=torch.int64, device=x.device)
        elif scratch is not None:
            assert x.device == scratch.device
            assert n_expert == scratch.num_experts
            assert local == scratch.num_local_experts
            _reserve_native_fields(scratch, rows)
            scratch.token_expert_indices
            workspace = getattr(scratch, "_metax_moe_permute", None)
            if workspace is None or workspace.capacity < scratch.max_expanded_rows:
                workspace = _RoutingWorkspace(
                    scratch.max_expanded_rows, n_expert, local, x.device, scratch
                )
                scratch._metax_moe_permute = workspace
            inverse = scratch.inv_permuted_idx[:rows]
            forward = scratch.permuted_idx[:rows]
            offsets = scratch.expert_first_token_offset
            sorted_keys, sorted_rows = (
                scratch.permuted_experts_id,
                scratch.sorted_row_idx,
            )
            sort_keys = scratch.topk_ids_for_sort
        else:
            workspace = _RoutingWorkspace(rows, n_expert, local, x.device, None)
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
        ep = expert_map is not None
        if direct:
            _direct_plan[(2 * n_expert + 1,)](
                ids,
                mapping,
                inverse,
                forward,
                offsets,
                rows,
                n_expert,
                local,
                triton.next_power_of_2(rows),
            )
        else:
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
            )
            count = bins * nb
            scan = min(4096, triton.next_power_of_2(count))
            chunks = triton.cdiv(count, scan)
            _scan[(chunks,)](
                workspace.counts, workspace.prefix, workspace.sums, count, scan
            )
            if chunks > 1:
                _scan[(1,)](
                    workspace.sums,
                    workspace.chunk_prefix,
                    workspace.total,
                    chunks,
                    triton.next_power_of_2(chunks),
                )
            if not ep and scratch is None and scale_bytes == 0 and hidden >= 512:
                _scatter_copy[lambda meta: (rows, triton.cdiv(hidden, meta["B"]))](
                    xp,
                    ids,
                    workspace.rank,
                    workspace.prefix,
                    workspace.chunk_prefix,
                    inverse,
                    forward,
                    offsets,
                    yp,
                    rows,
                    hidden,
                    topk,
                    n_expert,
                    local,
                    nb,
                    _PARTITION,
                    scan,
                    chunks > 1,
                )
                return output, permuted_scale, offsets, inverse, forward
            _scatter_maps[(triton.cdiv(max(rows, local + 1), 256),)](
                ids,
                mapping,
                workspace.rank,
                workspace.prefix,
                workspace.chunk_prefix,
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
                chunks > 1,
                256,
                num_warps=4,
            )
        if hidden <= 256 and scale_bytes <= 128:
            _copy_narrow[
                lambda meta: (
                    triton.cdiv(rows, meta["B"] // triton.next_power_of_2(hidden)),
                )
            ](
                xp,
                scale_input,
                forward,
                yp,
                scale_output,
                rows,
                hidden,
                topk,
                scale_bytes,
            )
        elif ep and scale_bytes == 0:
            _sparse_copy[lambda meta: (meta["CTAS"],)](
                xp, forward, offsets, yp, rows, hidden, topk, local
            )
        else:
            _copy[lambda meta: (rows, triton.cdiv(hidden, meta["B"]))](
                xp,
                scale_input,
                forward,
                yp,
                scale_output,
                rows,
                hidden,
                topk,
                scale_bytes,
            )
    return output, permuted_scale, offsets, inverse, forward
