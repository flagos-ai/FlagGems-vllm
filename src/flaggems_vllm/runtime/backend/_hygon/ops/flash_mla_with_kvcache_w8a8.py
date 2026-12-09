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

"""W8A8 INT8 FlashMLA decode for Hygon.

Path selection for a single call:

* ``staged`` with native PV (batch-chunked to bound staged workspace):
  ``_staged_int8_mla_qk`` -> ``_staged_int8_mla_normalize`` ->
  ``native_int8_mla_pv`` / ``small_head_int8_mla_pv`` /
  ``native_int8_mla_pv_wide`` (2-4 CTAs per split group) ->
  optional ``merge_mla_pv_integer``.
* ``staged`` without native PV: ``_staged_int8_mla_qk`` ->
  ``_staged_int8_mla_normalize`` -> ``_staged_int8_mla_requant`` ->
  ``_staged_int8_mla_pv``.
* otherwise: ``dense_int8_mla_kernel`` (plus ``dense_int8_mla_merge`` when
  ``splits > 1``).

Memory & cache architecture:

* ``_LAUNCH_PLANS`` caches lightweight kernel/layout launch plans with zero
  GPU tensor ownership.
* ``_WORKSPACE_POOL`` maintains at most one flat 256B-aligned ``uint8``
  workspace buffer per ``(device, stream)``, sliced via views across shapes on
  that stream, bounded globally by ``_MAX_CACHED_WORKSPACE_BYTES``, with
  pre-allocation eviction and private allocation during CUDA Graph capture.
* Explicit ``prepare_flash_mla_with_kvcache_w8a8`` handles own a dedicated
  chunked workspace for zero-allocation CUDA Graph replay.
"""

import logging
import math
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import triton

from flaggems_vllm.ops.flash_mla import _get_num_sms
from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import (
    validate_dense_int8_inputs,
    validate_dense_outputs,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_dense_int8_kernels import (
    HAS_TLE,
    TLE_DISABLED_REASON,
    _staged_int8_mla_normalize,
    _staged_int8_mla_pv,
    _staged_int8_mla_qk,
    _staged_int8_mla_requant,
    dense_int8_mla_kernel,
    dense_int8_mla_merge,
    merge_mla_pv_integer,
    native_int8_mla_pv,
    native_int8_mla_pv_wide,
    small_head_int8_mla_pv,
)

logger = logging.getLogger(__name__)

_WORKSPACE_ALIGN_BYTES = 256
# Bound each staged batch chunk to ~1400 MiB so high-occupancy H=128 varlen
# shapes (<= 1.3 GiB) keep native_int8_mla_pv_wide while long contexts chunk
# (e.g., B=128 H=128 64K runs as 2x64 chunks of 1152 MiB instead of 2.25 GiB,
# and SQ=2 64K runs as 4x32 chunks of 1152 MiB instead of 4.5 GiB). Cap the
# global cached workspace pool to 1.5 GiB (10.7x below 4 handles x 4 GiB).
_STAGED_CHUNK_WORKSPACE_BYTES = 1400 * 1024**2
_MAX_CACHED_WORKSPACE_BYTES = 1536 * 1024**2
_LAUNCH_PLANS_MAX = 64


def _aligned16(*values: int) -> bool:
    """16B alignment check for row strides and pointers."""
    return all(value % 16 == 0 for value in values)


def _align_up(size: int, alignment: int = _WORKSPACE_ALIGN_BYTES) -> int:
    return (size + alignment - 1) & ~(alignment - 1)


def _as_split_count(num_splits) -> Optional[int]:
    """Normalize num_splits at prepare time (int, scalar tensor, or None)."""
    if num_splits is None or isinstance(num_splits, bool):
        return num_splits
    if isinstance(num_splits, torch.Tensor):
        if num_splits.numel() != 1:
            raise ValueError("num_splits must be a scalar tensor")
        num_splits = int(num_splits.item())
    if not isinstance(num_splits, int):
        raise TypeError("num_splits must be an int, a 0-dim tensor or None")
    return num_splits


def _checked_buffer(
    name: str,
    tensor: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    *,
    require_aligned16: bool = False,
) -> torch.Tensor:
    """Validate a caller-provided output buffer and return it unchanged."""
    if tuple(tensor.shape) != shape or tensor.dtype != dtype:
        raise ValueError(f"{name} must have shape {shape} and dtype {dtype}")
    if tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous on the query device")
    if require_aligned16 and not _aligned16(tensor.data_ptr()):
        raise ValueError(f"{name} must be 16B aligned for the INT8 PV kernels")
    return tensor


@dataclass(frozen=True)
class _HygonLaunchPlan:
    """Lightweight, tensor-free launch schedule cached across calls."""

    tensor_specs: tuple[
        tuple[tuple[int, ...], tuple[int, ...], torch.dtype, torch.device, int], ...
    ]
    device: torch.device
    output_dtype: torch.dtype
    batch: int
    queries: int
    heads: int
    capacity: int
    scale: float
    causal: bool
    staged: bool
    splits: int
    chunk_batch: int
    has_native_pv: bool
    native_pv_kernel: object
    pv_splits: int
    pv_head_tile: int
    pv_warps: int
    use_pv_order: bool
    workspace_spec: tuple[tuple[str, tuple[int, ...], torch.dtype], ...]
    workspace_bytes: int


def _workspace_spec_and_bytes(
    *,
    staged: bool,
    batch: int,
    chunk_batch: int,
    capacity: int,
    merged_heads: int,
    splits: int,
    pv_splits: int,
    pv_head_tile: int,
    use_pv_order: bool,
) -> tuple[tuple[tuple[str, tuple[int, ...], torch.dtype], ...], int]:
    entries: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    if staged:
        entries.extend(
            (
                ("packed", (chunk_batch, capacity, merged_heads, 64), torch.int16),
                (
                    "staged_stats",
                    (chunk_batch, capacity, merged_heads, 3),
                    torch.float32,
                ),
                ("weight", (chunk_batch, capacity, merged_heads), torch.float32),
                ("rowfactor", (chunk_batch, merged_heads), torch.float32),
            )
        )
        if pv_splits > 1:
            pv_heads = 32 if merged_heads == 32 else 64
            tiles = 2 * chunk_batch * triton.cdiv(merged_heads, pv_heads)
            partial_shape = (
                (tiles, pv_splits, 2, 2, 64, 32)
                if merged_heads == 32
                else (tiles, pv_splits, 2, 128, 64)
            )
            entries.append(("pv_partials", partial_shape, torch.int64))
        if use_pv_order:
            entries.append(("pv_order", (chunk_batch,), torch.int32))
    else:
        workspace_splits = splits if splits > 1 else 0
        entries.extend(
            (
                (
                    "partial",
                    (workspace_splits, batch, merged_heads, 512),
                    torch.float32,
                ),
                ("stats", (workspace_splits, 2, batch, merged_heads), torch.float32),
            )
        )
    total_bytes = 0
    for _, shape, dtype in entries:
        numel = math.prod(shape)
        if numel > 0:
            total_bytes = _align_up(total_bytes + numel * dtype.itemsize)
    return tuple(entries), total_bytes


def _bind_workspace_views(
    storage: torch.Tensor,
    spec: tuple[tuple[str, tuple[int, ...], torch.dtype], ...],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    views: dict[str, torch.Tensor] = {}
    offset = 0
    for name, shape, dtype in spec:
        numel = math.prod(shape)
        if numel == 0:
            views[name] = torch.empty(shape, dtype=dtype, device=device)
            continue
        nbytes = numel * dtype.itemsize
        views[name] = storage[offset : offset + nbytes].view(dtype).view(shape)
        offset = _align_up(offset + nbytes)
    return views


def _native_pv_layout_reason(
    *,
    staged: bool,
    chunk_batch: int,
    merged_heads: int,
    rope: torch.Tensor,
    kv: torch.Tensor,
    output_aligned16: bool,
) -> Optional[str]:
    if not staged:
        return "not using the staged pipeline"
    if not (merged_heads == 32 or merged_heads >= 64):
        return f"merged heads {merged_heads} has no native PV tile"
    if rope.dtype != torch.bfloat16:
        return f"native PV emits bf16 only, got {rope.dtype}"
    if not output_aligned16:
        return "output pointer is not 16B aligned"
    if chunk_batch * triton.cdiv(merged_heads, 64) * 2 < _get_num_sms(rope.device):
        return "grid too small to cover the device SMs"
    if 63 * kv.stride(1) + 512 >= 2**31:
        return "KV page stride exceeds INT32 addressing"
    if kv.stride(-1) != 1 or not _aligned16(kv.data_ptr(), kv.stride(0), kv.stride(1)):
        return "KV cache is not 16B aligned"
    return None


def _probe_native_pv_plan(
    *,
    staged: bool,
    chunk_batch: int,
    merged_heads: int,
    capacity: int,
    heads: int,
    queries: int,
    sm_count: int,
    chunk_staged_bytes: int,
    rope: torch.Tensor,
    kv: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    output_aligned16: bool,
) -> tuple[bool, object, int, int, int, bool]:
    native_pv_kernel = (
        small_head_int8_mla_pv if merged_heads == 32 else native_int8_mla_pv
    )
    pv_heads = 32 if merged_heads == 32 else 64
    native_pv_skip = _native_pv_layout_reason(
        staged=staged,
        chunk_batch=chunk_batch,
        merged_heads=merged_heads,
        rope=rope,
        kv=kv,
        output_aligned16=output_aligned16,
    )
    if native_pv_skip is not None:
        logger.debug("flash_mla INT8: native PV skipped (%s)", native_pv_skip)
        return False, native_pv_kernel, 1, pv_heads, 4, False

    # Warmup inspects pointer types/alignment and compiled metadata only;
    # tiny 256B-aligned dummy buffers avoid allocating full workspaces here.
    device = rope.device
    native_kv = kv.view(kv.shape[0], 64, 512).view(torch.int32)
    dummy_i64 = torch.empty((32,), dtype=torch.int64, device=device)
    dummy_f32 = torch.empty((64,), dtype=torch.float32, device=device)
    dummy_i32 = torch.empty((64,), dtype=torch.int32, device=device)
    dummy_out = torch.empty((128,), dtype=rope.dtype, device=device)
    with torch_device_fn.device(device):
        binary = native_pv_kernel.warmup(
            native_kv,
            table,
            lengths,
            dummy_i64,
            dummy_f32,
            dummy_f32,
            dummy_out,
            kv.stride(),
            table.stride(0),
            capacity,
            lengths.stride(0),
            heads,
            queries,
            grid=(2, triton.cdiv(merged_heads, 64), chunk_batch),
            num_warps=4,
            num_stages=1,
            waves_per_eu=4,
        )
    # A full-span allocation of exactly 16 KiB fixes the native LDS base.
    has_native_pv = binary.metadata.shared == 16384 and binary.metadata.warp_size == 64
    if not has_native_pv:
        logger.debug(
            "flash_mla INT8: native PV disabled by compiler layout "
            "(shared=%d, warp_size=%d)",
            binary.metadata.shared,
            binary.metadata.warp_size,
        )
        return False, native_pv_kernel, 1, pv_heads, 4, False

    pv_splits = 1
    partial_workspace_bytes = 0
    minimum_pages = 64 if merged_heads == 32 else 256
    if capacity >= minimum_pages:
        candidate_splits = 3
        cta_count = chunk_batch * triton.cdiv(merged_heads, pv_heads) * 2
        # Require enough partitioning benefit to cover the merge overhead.
        group_size = (6 if merged_heads == 32 else 3) * sm_count
        groups = triton.cdiv(cta_count, group_size)
        split_groups = triton.cdiv(cta_count * candidate_splits, group_size)
        partial_bytes = (
            8
            * candidate_splits
            * chunk_batch
            * (pv_heads * triton.cdiv(merged_heads, pv_heads))
            * 512
        )
        if (
            groups * candidate_splits * 100 >= split_groups * 135
            and chunk_staged_bytes + partial_bytes <= _MAX_CACHED_WORKSPACE_BYTES
        ):
            with torch_device_fn.device(device):
                binary = native_pv_kernel.warmup(
                    native_kv,
                    table,
                    lengths,
                    dummy_i64,
                    dummy_f32,
                    dummy_f32,
                    dummy_i64,
                    kv.stride(),
                    table.stride(0),
                    capacity,
                    lengths.stride(0),
                    heads,
                    queries,
                    candidate_splits,
                    grid=(
                        2 * candidate_splits,
                        triton.cdiv(merged_heads, 64),
                        chunk_batch,
                    ),
                    num_warps=4,
                    num_stages=1,
                    waves_per_eu=4,
                )
                binary._init_handles()
            if (
                binary.metadata.shared == 16384
                and binary.metadata.warp_size == 64
                and binary.n_spills <= 4
            ):
                pv_splits = candidate_splits
                partial_workspace_bytes = partial_bytes

    use_pv_order = False
    if (
        32 <= chunk_batch <= 1024
        and chunk_staged_bytes + partial_workspace_bytes + chunk_batch * 4
        <= _MAX_CACHED_WORKSPACE_BYTES
    ):
        native_output = dummy_i64 if pv_splits > 1 else dummy_out
        with torch_device_fn.device(device):
            binary = native_pv_kernel.warmup(
                native_kv,
                table,
                lengths,
                dummy_i64,
                dummy_f32,
                dummy_f32,
                native_output,
                kv.stride(),
                table.stride(0),
                capacity,
                lengths.stride(0),
                heads,
                queries,
                pv_splits,
                Order=dummy_i32,
                grid=(
                    2 * pv_splits,
                    triton.cdiv(merged_heads, pv_heads),
                    chunk_batch,
                ),
                num_warps=4,
                num_stages=1,
                waves_per_eu=4,
            )
        if binary.metadata.shared == 16384 and binary.metadata.warp_size == 64:
            use_pv_order = True

    pv_head_tile = pv_heads
    pv_warps = 4
    if (
        pv_splits == 1
        and merged_heads >= 128
        and merged_heads % 128 == 0
        and 2 * chunk_batch * triton.cdiv(merged_heads, 128) >= 2 * sm_count
    ):
        with torch_device_fn.device(device):
            # Target 4 waves/EU (192-VGPR cliff on gfx936); clang-18 uses ~200
            # VGPRs by default, dropping occupancy by 2x unless constrained.
            binary = native_int8_mla_pv_wide.warmup(
                native_kv,
                table,
                lengths,
                dummy_i64,
                dummy_f32,
                dummy_f32,
                dummy_out,
                kv.stride(),
                table.stride(0),
                capacity,
                lengths.stride(0),
                heads,
                queries,
                1,
                Order=dummy_i32 if use_pv_order else None,
                NORMALIZED=True,
                grid=(2, triton.cdiv(merged_heads, 128), chunk_batch),
                num_warps=8,
                num_stages=1,
                waves_per_eu=4,
            )
            binary._init_handles()
        if (
            binary.metadata.shared == 32768
            and binary.metadata.warp_size == 64
            and binary.n_spills <= 4
            and binary.n_regs <= 192
        ):
            native_pv_kernel = native_int8_mla_pv_wide
            pv_head_tile = 128
            pv_warps = 8

    return (
        True,
        native_pv_kernel,
        pv_splits,
        pv_head_tile,
        pv_warps,
        use_pv_order,
    )


def _build_launch_plan(
    tensors: tuple[torch.Tensor, ...],
    splits: int,
    scale: float,
    causal: bool,
    *,
    automatic_splits: bool = False,
    output_aligned16: bool = True,
) -> _HygonLaunchPlan:
    tensor_specs = tuple(
        (
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.device,
            tensor.data_ptr() % 16,
        )
        for tensor in tensors
    )
    query, rope, kv = tensors[0], tensors[1], tensors[2]
    table, lengths = tensors[6], tensors[7]
    device = query.device
    batch, queries, heads, _ = query.shape
    capacity = table.shape[1]
    merged_heads = queries * heads
    sm_count = _get_num_sms(device)

    per_batch_staged = merged_heads * ((64 * 2 + 4 * 4) * capacity + 4)
    base_staged = (
        (
            (splits == 1 and merged_heads >= 64)
            or (automatic_splits and merged_heads == 32 and batch >= 128)
        )
        and 64 <= capacity <= 2048
        and per_batch_staged <= _STAGED_CHUNK_WORKSPACE_BYTES
    )
    chunk_batch = batch
    staged = False
    if base_staged and batch > 0:
        total_staged = batch * per_batch_staged
        if total_staged <= _STAGED_CHUNK_WORKSPACE_BYTES:
            chunk_batch = batch
        else:
            num_chunks = triton.cdiv(total_staged, _STAGED_CHUNK_WORKSPACE_BYTES)
            chunk_batch = max(1, triton.cdiv(batch, num_chunks))
        # Fall back to online FlashMLA if chunking would under-occupy SMs.
        if (
            chunk_batch == batch
            or chunk_batch * triton.cdiv(merged_heads, 64) * 2 * 3 >= sm_count
        ):
            staged = True
    plan_splits = 1 if staged else splits
    chunk_staged_bytes = chunk_batch * per_batch_staged if staged else 0

    (
        has_native_pv,
        native_pv_kernel,
        pv_splits,
        pv_head_tile,
        pv_warps,
        use_pv_order,
    ) = _probe_native_pv_plan(
        staged=staged,
        chunk_batch=chunk_batch,
        merged_heads=merged_heads,
        capacity=capacity,
        heads=heads,
        queries=queries,
        sm_count=sm_count,
        chunk_staged_bytes=chunk_staged_bytes,
        rope=rope,
        kv=kv,
        table=table,
        lengths=lengths,
        output_aligned16=output_aligned16,
    )

    workspace_spec, workspace_bytes = _workspace_spec_and_bytes(
        staged=staged,
        batch=batch,
        chunk_batch=chunk_batch,
        capacity=capacity,
        merged_heads=merged_heads,
        splits=plan_splits,
        pv_splits=pv_splits,
        pv_head_tile=pv_head_tile,
        use_pv_order=use_pv_order,
    )
    return _HygonLaunchPlan(
        tensor_specs=tensor_specs,
        device=device,
        output_dtype=rope.dtype,
        batch=batch,
        queries=queries,
        heads=heads,
        capacity=capacity,
        scale=scale,
        causal=causal,
        staged=staged,
        splits=plan_splits,
        chunk_batch=chunk_batch,
        has_native_pv=has_native_pv,
        native_pv_kernel=native_pv_kernel,
        pv_splits=pv_splits,
        pv_head_tile=pv_head_tile,
        pv_warps=pv_warps,
        use_pv_order=use_pv_order,
        workspace_spec=workspace_spec,
        workspace_bytes=workspace_bytes,
    )


def _execute_plan(
    plan: _HygonLaunchPlan,
    tensors: tuple[torch.Tensor, ...],
    ws: dict[str, torch.Tensor],
    output: torch.Tensor,
    logsumexp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if plan.batch == 0 or plan.heads == 0:
        return output, logsumexp
    query, rope, kv, kv_rope, qs, ks, table, lengths = tensors
    merged_heads = plan.queries * plan.heads
    with torch_device_fn.device(query.device):
        if plan.staged:
            packed = ws["packed"]
            staged_stats = ws["staged_stats"]
            weight = ws["weight"]
            rowfactor = ws["rowfactor"]
            pv_partials = ws.get("pv_partials")
            pv_order = ws.get("pv_order")
            qk_rebase_kv = (
                math.gcd(16, kv.data_ptr(), kv.stride(0), kv.stride(1)) == 16
                and kv.untyped_storage().nbytes() >= 2**31
            )
            qk_rebase_packed = (
                packed.data_ptr() % 16 == 0
                and packed.untyped_storage().nbytes() >= 2**31
            )
            native_kv = (
                kv.view(kv.shape[0], 64, 512).view(torch.int32)
                if plan.has_native_pv
                else None
            )
            native_packed = packed.view(torch.int64) if plan.has_native_pv else None

            page_group = 4 if merged_heads >= 128 else 2 if merged_heads == 64 else 1
            qk_heads = min(128, triton.next_power_of_2(merged_heads))
            qk_block = 256 if merged_heads in (32, 64) else 128
            pv_heads = plan.pv_head_tile
            normalize_pages = triton.next_power_of_2(plan.capacity)
            if normalize_pages <= 1024:
                # Coalesce head rows while bounding live page statistics.
                normalize_heads = min(
                    64,
                    triton.next_power_of_2(merged_heads),
                    max(16, 8192 // normalize_pages),
                )
            else:
                normalize_heads = 1

            for b0 in range(0, plan.batch, plan.chunk_batch):
                b1 = min(plan.batch, b0 + plan.chunk_batch)
                bc = b1 - b0
                if b0 == 0 and b1 == plan.batch:
                    c_q, c_rope, c_qs = query, rope, qs
                    c_table, c_lengths = table, lengths
                    c_out, c_lse = output, logsumexp
                else:
                    c_q, c_rope, c_qs = query[b0:b1], rope[b0:b1], qs[b0:b1]
                    c_table, c_lengths = table[b0:b1], lengths[b0:b1]
                    c_out, c_lse = output[b0:b1], logsumexp[b0:b1]
                chunk_order = pv_order if (pv_order is not None and bc >= 2) else None

                _staged_int8_mla_qk[
                    (
                        triton.cdiv(merged_heads, qk_heads),
                        triton.cdiv(plan.capacity, page_group),
                        bc,
                    )
                ](
                    c_q,
                    c_rope,
                    kv,
                    kv_rope,
                    c_qs,
                    ks,
                    c_table,
                    c_lengths,
                    packed,
                    staged_stats,
                    c_q.stride(),
                    c_rope.stride(),
                    kv.stride(),
                    kv_rope.stride(),
                    c_qs.stride(),
                    ks.stride(),
                    c_table.stride(0),
                    plan.capacity,
                    c_lengths.stride(0),
                    plan.heads,
                    plan.queries,
                    plan.scale,
                    plan.causal,
                    qk_heads,
                    qk_block,
                    page_group,
                    REBASE_KV=qk_rebase_kv,
                    REBASE_PACKED=qk_rebase_packed,
                    KV_ALIGNMENT=16,
                    PACKED_ALIGNMENT=16,
                    num_warps=4,
                    num_stages=1,
                )
                _staged_int8_mla_normalize[
                    (triton.cdiv(merged_heads, normalize_heads), bc)
                ](
                    staged_stats,
                    weight,
                    rowfactor,
                    c_lse,
                    c_lengths,
                    plan.capacity,
                    c_lengths.stride(0),
                    plan.heads,
                    plan.queries,
                    normalize_pages,
                    BH=normalize_heads,
                    B=bc,
                    Order=chunk_order,
                    ORDER_BLOCK=triton.next_power_of_2(bc),
                    num_warps=4,
                )
                if plan.has_native_pv:
                    if plan.pv_splits > 1:
                        plan.native_pv_kernel[
                            (
                                2 * plan.pv_splits,
                                triton.cdiv(merged_heads, 64),
                                bc,
                            )
                        ](
                            native_kv,
                            c_table,
                            c_lengths,
                            native_packed,
                            weight,
                            rowfactor,
                            pv_partials,
                            kv.stride(),
                            c_table.stride(0),
                            plan.capacity,
                            c_lengths.stride(0),
                            plan.heads,
                            plan.queries,
                            plan.pv_splits,
                            Order=chunk_order,
                            num_warps=4,
                            num_stages=1,
                            waves_per_eu=4,
                        )
                        # Both native layouts merge 4096 output elements per CTA.
                        merge_cols = 64 if pv_heads == 32 else 32
                        merge_mla_pv_integer[
                            (
                                128 // merge_cols,
                                2 * bc * triton.cdiv(merged_heads, 64),
                            )
                        ](
                            pv_partials,
                            rowfactor,
                            c_out,
                            merged_heads,
                            plan.pv_splits,
                            merge_cols,
                            num_warps=4,
                        )
                    else:
                        plan.native_pv_kernel[
                            (
                                2,
                                triton.cdiv(merged_heads, plan.pv_head_tile),
                                bc,
                            )
                        ](
                            native_kv,
                            c_table,
                            c_lengths,
                            native_packed,
                            weight,
                            rowfactor,
                            c_out,
                            kv.stride(),
                            c_table.stride(0),
                            plan.capacity,
                            c_lengths.stride(0),
                            plan.heads,
                            plan.queries,
                            plan.pv_splits,
                            Order=chunk_order,
                            num_warps=plan.pv_warps,
                            num_stages=1,
                            waves_per_eu=4,
                            **({"NORMALIZED": True} if plan.pv_warps == 8 else {}),
                        )
                else:
                    _staged_int8_mla_requant[
                        (triton.cdiv(merged_heads, 32), plan.capacity, bc)
                    ](
                        packed,
                        weight,
                        c_lengths,
                        plan.capacity,
                        c_lengths.stride(0),
                        plan.heads,
                        plan.queries,
                        32,
                        REBASE_PACKED=qk_rebase_packed,
                        PACKED_ALIGNMENT=16,
                        num_warps=4,
                    )
                    _staged_int8_mla_pv[(2, triton.cdiv(merged_heads, pv_heads), bc)](
                        kv,
                        c_table,
                        c_lengths,
                        packed,
                        rowfactor,
                        c_out,
                        kv.stride(),
                        c_table.stride(0),
                        plan.capacity,
                        c_lengths.stride(0),
                        plan.heads,
                        plan.queries,
                        pv_heads,
                        256,
                        REBASE_PACKED=qk_rebase_packed,
                        PACKED_ALIGNMENT=16,
                        num_warps=4,
                        num_stages=1,
                    )
            return output, logsumexp

        partial = ws["partial"]
        stats = ws["stats"]
        dense_int8_mla_kernel[
            lambda meta: (
                triton.cdiv(merged_heads, meta["BH"]),
                plan.batch,
                plan.splits,
            )
        ](
            *tensors,
            partial,
            stats,
            output,
            logsumexp,
            query.stride(),
            rope.stride(),
            kv.stride(),
            kv_rope.stride(),
            qs.stride(),
            ks.stride(),
            table.stride(0),
            lengths.stride(0),
            plan.batch,
            plan.heads,
            plan.splits,
            plan.scale,
            plan.queries,
            plan.causal,
        )
        if plan.splits > 1:
            dense_int8_mla_merge[(plan.batch, merged_heads)](
                partial,
                stats,
                output,
                logsumexp,
                plan.batch,
                plan.heads,
                plan.queries,
                plan.splits,
                num_warps=2,
            )
    return output, logsumexp


class _WorkspacePool:
    """Byte-bounded per-(device, stream) workspace pool with pre-allocation eviction."""

    def __init__(self, max_bytes: int = _MAX_CACHED_WORKSPACE_BYTES):
        self._meta_lock = threading.Lock()
        self._stream_locks: dict[tuple[torch.device, int], threading.Lock] = {}
        self._buffers: "OrderedDict[tuple[torch.device, int], torch.Tensor]" = (
            OrderedDict()
        )
        self._in_use: set[tuple[torch.device, int]] = set()
        self._total_bytes = 0
        self.max_bytes = max_bytes

    @property
    def total_bytes(self) -> int:
        with self._meta_lock:
            return self._total_bytes

    @property
    def cached_count(self) -> int:
        with self._meta_lock:
            return len(self._buffers)

    def clear(self) -> None:
        with self._meta_lock:
            self._buffers.clear()
            self._total_bytes = 0

    def _get_stream_lock(self, key: tuple[torch.device, int]) -> threading.Lock:
        with self._meta_lock:
            lock = self._stream_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._stream_locks[key] = lock
            return lock

    @contextmanager
    def acquire(self, device: torch.device, stream_id: int, needed_bytes: int):
        if needed_bytes <= 0:
            yield torch.empty((0,), dtype=torch.uint8, device=device)
            return
        if torch.cuda.is_current_stream_capturing():
            # Captured graphs freeze buffer addresses; never alias the shared pool.
            yield torch.empty((needed_bytes,), dtype=torch.uint8, device=device)
            return
        key = (device, stream_id)
        stream_lock = self._get_stream_lock(key)
        with stream_lock:
            with self._meta_lock:
                buf = self._buffers.get(key)
                if buf is not None and buf.numel() >= needed_bytes:
                    self._buffers.move_to_end(key)
                    self._in_use.add(key)
                else:
                    # Release undersized buffer BEFORE allocating to prevent peak doubling.
                    if buf is not None:
                        self._buffers.pop(key)
                        self._total_bytes -= buf.numel()
                        del buf
                    # Evict idle LRU buffers from other streams/devices BEFORE allocating.
                    for old_key in list(self._buffers.keys()):
                        if self._total_bytes + needed_bytes <= self.max_bytes:
                            break
                        if old_key in self._in_use:
                            continue
                        evicted = self._buffers.pop(old_key)
                        self._total_bytes -= evicted.numel()
                        del evicted
                    buf = torch.empty((needed_bytes,), dtype=torch.uint8, device=device)
                    if (
                        needed_bytes <= self.max_bytes
                        and self._total_bytes + needed_bytes <= self.max_bytes
                    ):
                        self._buffers[key] = buf
                        self._total_bytes += needed_bytes
                        self._in_use.add(key)
            try:
                yield buf
            finally:
                with self._meta_lock:
                    self._in_use.discard(key)


class FlashMLAInt8PreparedHandle:
    """Explicit prepared handle owning private workspace for CUDA Graph replay."""

    def __init__(
        self,
        tensors: tuple[torch.Tensor, ...],
        splits: int,
        scale: float,
        causal: bool,
        automatic_splits: bool = False,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
    ):
        self._lock = threading.Lock()
        self.tensors: Optional[tuple[torch.Tensor, ...]] = tensors
        query, rope = tensors[:2]
        self.device = query.device
        self.output_dtype = rope.dtype
        self.batch, self.queries, self.heads, _ = query.shape
        self.output = (
            torch.empty(
                (self.batch, self.queries, self.heads, 512),
                dtype=rope.dtype,
                device=query.device,
            )
            if out is None
            else out
        )
        self.lse = (
            torch.empty(
                (self.batch, self.heads, self.queries),
                dtype=torch.float32,
                device=query.device,
            )
            if lse is None
            else lse
        )
        self.plan = _build_launch_plan(
            tensors,
            splits,
            scale,
            causal,
            automatic_splits=automatic_splits,
            output_aligned16=_aligned16(self.output.data_ptr()),
        )
        self.tensor_specs = self.plan.tensor_specs
        self.scale = self.plan.scale
        self.causal = self.plan.causal
        self.capacity = self.plan.capacity
        self.staged = self.plan.staged
        self.splits = self.plan.splits
        self.chunk_batch = self.plan.chunk_batch
        self.has_native_pv = self.plan.has_native_pv
        self.pv_splits = self.plan.pv_splits
        self.pv_head_tile = self.plan.pv_head_tile
        self.pv_warps = self.plan.pv_warps
        self._storage = (
            torch.empty(
                (self.plan.workspace_bytes,), dtype=torch.uint8, device=self.device
            )
            if self.plan.workspace_bytes > 0
            else torch.empty((0,), dtype=torch.uint8, device=self.device)
        )
        self._ws = _bind_workspace_views(
            self._storage, self.plan.workspace_spec, self.device
        )

    def unbind(self) -> None:
        """Release caller input references while keeping reusable workspace."""
        self.tensors = None

    def rebind(self, tensors: tuple[torch.Tensor, ...]) -> None:
        """Point a prepared handle at new tensors with the identical layout."""
        for index, (spec, new) in enumerate(zip(self.tensor_specs, tensors)):
            shape, stride, dtype, device, align = spec
            if (
                tuple(new.shape) != shape
                or tuple(new.stride()) != stride
                or new.dtype != dtype
                or new.device != device
                or new.data_ptr() % 16 != align
            ):
                raise ValueError(
                    f"tensor #{index} differs from the prepared layout; "
                    "prepare a new handle instead"
                )
        self.tensors = tensors

    def __call__(
        self,
        *,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = (
            self.output
            if out is None
            else _checked_buffer(
                "out",
                out,
                (self.batch, self.queries, self.heads, 512),
                self.output_dtype,
                self.device,
                require_aligned16=self.has_native_pv,
            )
        )
        logsumexp = (
            self.lse
            if lse is None
            else _checked_buffer(
                "lse",
                lse,
                (self.batch, self.heads, self.queries),
                torch.float32,
                self.device,
            )
        )
        if self.batch == 0 or self.heads == 0:
            return output, logsumexp
        if self.tensors is None:
            raise RuntimeError("prepared handle is unbound; call rebind() first")
        return _execute_plan(self.plan, self.tensors, self._ws, output, logsumexp)


def _resolve_splits(
    q_nope: torch.Tensor,
    block_table: torch.Tensor,
    batch: int,
    queries: int,
    heads: int,
    num_splits: Optional[int],
    initial_cache_seqlens: Optional[Sequence[int]] = None,
    max_cache_seqlens: Optional[Sequence[int]] = None,
) -> int:
    estimated_pages = block_table.shape[1]
    uniform_hint = False
    for label, certificate in (
        ("initial_cache_seqlens", initial_cache_seqlens),
        ("max_cache_seqlens", max_cache_seqlens),
    ):
        if certificate is None:
            continue
        values = [int(length) for length in certificate]
        if len(values) != batch:
            raise ValueError(f"{label} must hold one length per batch entry")
        if values and max(values) > block_table.shape[1] * 64:
            raise ValueError(f"{label} exceeds the block table capacity")
        if label == "initial_cache_seqlens" and values:
            # This hint sizes the grid only. Kernels read live lengths on every replay.
            estimated_pages = max(1, (sum(values) + batch * 32) // (batch * 64))
            uniform_hint = min(values) == max(values)
    if num_splits is not None and (
        isinstance(num_splits, bool)
        or not isinstance(num_splits, int)
        or num_splits not in (1, 2, 4, 8, 16)
    ):
        raise ValueError("num_splits must be one of 1, 2, 4, 8, 16")
    if num_splits is None:
        sm_count = _get_num_sms(q_nope.device)
        splits = min(
            16,
            triton.next_power_of_2(
                max(
                    1,
                    triton.cdiv(
                        (8 if queries * heads == 16 else 4) * sm_count,
                        max(1, batch * triton.cdiv(queries * heads, 16)),
                    ),
                )
            ),
        )
        if queries * heads == 16:
            # Limit page work per partition for long requests with small heads.
            length_splits = min(
                16, triton.next_power_of_2(triton.cdiv(estimated_pages, 16))
            )
            # Preserve the supported range of the original workspace check.
            if length_splits * batch * queries * heads * 512 * 4 < 2**31:
                splits = max(splits, length_splits)
            if uniform_hint and batch >= sm_count and estimated_pages <= 256:
                # Equal-length partitions need enough CTAs to occupy the CUs.
                # Rounding up to a power of two adds partials and another partial wave.
                splits = min(splits, triton.cdiv(8 * sm_count, batch))
        return min(splits, max(1, triton.next_power_of_2(block_table.shape[1])))
    return num_splits


def prepare_flash_mla_with_kvcache_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_lora: torch.Tensor,
    k_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int = 512,
    *,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    num_splits: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    initial_cache_seqlens: Optional[Sequence[int]] = None,
    max_cache_seqlens: Optional[Sequence[int]] = None,
    run_initial: bool = True,
) -> tuple[FlashMLAInt8PreparedHandle, tuple[torch.Tensor, torch.Tensor]]:
    """Decode 64-token pages; RoPE is divided by the content scale as in PR851.

    Active page IDs and lengths must be valid. ``q_scale``/``k_scale`` must be
    positive powers of two and output rows must stay 16B aligned.
    Causal queries attend the aligned suffix of the valid cache.
    """
    if not HAS_TLE:
        raise NotImplementedError(f"INT8 MLA requires Hygon TLE: {TLE_DISABLED_REASON}")
    batch, queries, heads, tensors, scale = validate_dense_int8_inputs(
        q_nope,
        q_rope,
        k_lora,
        k_rope,
        q_scale,
        k_scale,
        block_table,
        cache_seqlens,
        head_dim_v,
        softmax_scale=softmax_scale,
        causal=causal,
        device_label="Hygon",
        require_aligned_heads=True,
    )
    num_splits = _as_split_count(num_splits)
    splits = _resolve_splits(
        q_nope,
        block_table,
        batch,
        queries,
        heads,
        num_splits,
        initial_cache_seqlens=initial_cache_seqlens,
        max_cache_seqlens=max_cache_seqlens,
    )
    validate_dense_outputs(out, lse, q_nope, q_rope.dtype, head_dim_v)
    if out is not None and not _aligned16(out.data_ptr()):
        raise ValueError("out must be 16B aligned for the INT8 PV kernels")
    output_bytes = batch * queries * heads * 512 * q_rope.element_size()
    partial_bytes = (splits if splits > 1 else 0) * batch * queries * heads * 512 * 4
    if max(output_bytes, partial_bytes) > 2**31 - 1:
        raise NotImplementedError(
            "output and partial workspaces must fit signed INT32 indexing"
        )
    handle = FlashMLAInt8PreparedHandle(
        tensors,
        splits,
        scale,
        causal,
        automatic_splits=num_splits is None,
        out=out,
        lse=lse,
    )
    if not run_initial:
        return handle, (handle.output, handle.lse)
    return handle, handle()


_LAUNCH_PLANS: "OrderedDict[tuple, _HygonLaunchPlan]" = OrderedDict()
_LAUNCH_PLANS_LOCK = threading.Lock()
_WORKSPACE_POOL = _WorkspacePool(_MAX_CACHED_WORKSPACE_BYTES)


def _plan_key(
    tensors: tuple[torch.Tensor, ...],
    num_splits: Optional[int],
    causal: bool,
    scale: float,
    output_aligned16: bool,
) -> tuple:
    layout = tuple(
        (
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.device,
            tensor.data_ptr() % 16,
            tensor.untyped_storage().nbytes() >= 2**31,
        )
        for tensor in tensors
    )
    return (
        layout,
        type(num_splits),
        num_splits,
        bool(causal),
        scale,
        output_aligned16,
    )


def _clear_prepared_handles() -> None:
    """Drop cached launch plans and reusable decode workspaces."""
    with _LAUNCH_PLANS_LOCK:
        _LAUNCH_PLANS.clear()
    _WORKSPACE_POOL.clear()


def flash_mla_with_kvcache_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int,
    tile_scheduler_metadata: object | None = None,
    num_splits: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """INT8 decode entry point using decoupled launch-plan cache and workspace pool."""
    if tile_scheduler_metadata is not None:
        logger.debug("flash_mla INT8: ignoring external scheduler metadata on HCU")
    if not HAS_TLE:
        raise NotImplementedError(f"INT8 MLA requires Hygon TLE: {TLE_DISABLED_REASON}")
    if head_dim_v != 512:
        raise NotImplementedError("requires head_dim_v=512")
    if q_nope.device.type != "cuda":
        raise ValueError("requires Hygon device tensors")
    if not isinstance(causal, bool):
        raise TypeError("causal must be a bool")
    if softmax_scale is not None and (
        isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float))
    ):
        raise TypeError("softmax_scale must be a Python number")
    if isinstance(num_splits, bool):
        raise ValueError("num_splits must be one of 1, 2, 4, 8, 16")
    tensors = (
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        block_table,
        cache_seqlens,
    )
    if isinstance(num_splits, torch.Tensor):
        # Avoid per-step D2H sync; derive splits from shape on HCU.
        split_request = None
    else:
        split_request = _as_split_count(num_splits)
    scale = 576**-0.5 if softmax_scale is None else float(softmax_scale)
    output_aligned16 = True if out is None else _aligned16(out.data_ptr())
    key = _plan_key(tensors, split_request, causal, scale, output_aligned16)
    with _LAUNCH_PLANS_LOCK:
        plan = _LAUNCH_PLANS.get(key)
        if plan is not None:
            _LAUNCH_PLANS.move_to_end(key)
    if plan is None:
        batch, queries, heads, tensors, scale = validate_dense_int8_inputs(
            q_nope,
            q_rope,
            k_cache_lora,
            k_cache_rope,
            q_scale,
            k_scale,
            block_table,
            cache_seqlens,
            head_dim_v,
            softmax_scale=softmax_scale,
            causal=causal,
            device_label="Hygon",
            require_aligned_heads=True,
        )
        validate_dense_outputs(out, lse, q_nope, q_rope.dtype, head_dim_v)
        if out is not None and not output_aligned16:
            raise ValueError("out must be 16B aligned for the INT8 PV kernels")
        splits = _resolve_splits(
            q_nope, block_table, batch, queries, heads, split_request
        )
        output_bytes = batch * queries * heads * 512 * q_rope.element_size()
        partial_bytes = (
            (splits if splits > 1 else 0) * batch * queries * heads * 512 * 4
        )
        if max(output_bytes, partial_bytes) > 2**31 - 1:
            raise NotImplementedError(
                "output and partial workspaces must fit signed INT32 indexing"
            )
        plan = _build_launch_plan(
            tensors,
            splits,
            scale,
            causal,
            automatic_splits=split_request is None,
            output_aligned16=output_aligned16,
        )
        with _LAUNCH_PLANS_LOCK:
            existing = _LAUNCH_PLANS.get(key)
            if existing is not None:
                _LAUNCH_PLANS.move_to_end(key)
                plan = existing
            else:
                _LAUNCH_PLANS[key] = plan
                while len(_LAUNCH_PLANS) > _LAUNCH_PLANS_MAX:
                    _LAUNCH_PLANS.popitem(last=False)

    device = plan.device
    if out is None:
        out = torch.empty(
            (plan.batch, plan.queries, plan.heads, head_dim_v),
            dtype=plan.output_dtype,
            device=device,
        )
    else:
        out = _checked_buffer(
            "out",
            out,
            (plan.batch, plan.queries, plan.heads, head_dim_v),
            plan.output_dtype,
            device,
            require_aligned16=plan.has_native_pv,
        )
    if lse is None:
        lse = torch.empty(
            (plan.batch, plan.heads, plan.queries),
            dtype=torch.float32,
            device=device,
        )
    else:
        lse = _checked_buffer(
            "lse",
            lse,
            (plan.batch, plan.heads, plan.queries),
            torch.float32,
            device,
        )
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    with _WORKSPACE_POOL.acquire(device, stream_id, plan.workspace_bytes) as storage:
        ws = _bind_workspace_views(storage, plan.workspace_spec, device)
        return _execute_plan(plan, tensors, ws, out, lse)
