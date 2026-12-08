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

One prepared handle owns every buffer it needs, so the decode call itself is a
pure launch sequence (no allocations, no host synchronization) and can be
captured by CUDA Graph. Path selection for a single call:

* ``staged`` with native PV: ``_staged_int8_mla_qk`` ->
  ``_staged_int8_mla_normalize`` -> ``native_int8_mla_pv`` /
  ``small_head_int8_mla_pv`` / ``native_int8_mla_pv_wide`` (2-4 CTAs per split
  group) -> optional ``merge_mla_pv_integer``.
* ``staged`` without native PV: ``_staged_int8_mla_qk`` ->
  ``_staged_int8_mla_normalize`` -> ``_staged_int8_mla_requant`` ->
  ``_staged_int8_mla_pv``.
* otherwise: ``dense_int8_mla_kernel`` (plus ``dense_int8_mla_merge`` when
  ``splits > 1``).

Workspace ownership: ``packed``, ``staged_stats``, ``weight``, ``rowfactor``,
``pv_partials``, ``pv_order`` and ``partial``/``stats`` are allocated once in
``FlashMLAInt8PreparedHandle.__init__`` and bounded to 4 GiB per handle.
"""

import logging
import math
import threading
from collections import OrderedDict
from typing import Optional, Sequence

import torch
import triton

from flaggems_vllm.ops.flash_mla import _get_num_sms
from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import validate_dense_outputs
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
from flaggems_vllm.utils.shape_utils import can_use_int32_index

logger = logging.getLogger(__name__)


def _aligned16(*values: int) -> bool:
    """16B alignment check for row strides and pointers."""
    return all(value % 16 == 0 for value in values)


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


class FlashMLAInt8PreparedHandle:
    """Reuse decode workspace; callers must serialize calls on one stream."""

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
        self.tensor_specs = tuple(
            (
                tuple(tensor.shape),
                tuple(tensor.stride()),
                tensor.dtype,
                tensor.device,
                tensor.data_ptr() % 16,
            )
            for tensor in tensors
        )
        query, rope = tensors[:2]
        self.device = query.device
        self.output_dtype = rope.dtype
        self.batch, self.queries, self.heads, _ = query.shape
        self.scale, self.causal = scale, causal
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
        self.capacity = tensors[6].shape[1]
        merged_heads = self.queries * self.heads
        # Bound the staged probability and page-statistics workspace to 4 GiB.
        staged_bytes = (
            self.batch * merged_heads * ((64 * 2 + 4 * 4) * self.capacity + 4)
        )
        self.staged = (
            (
                (splits == 1 and merged_heads >= 64)
                or (automatic_splits and merged_heads == 32 and self.batch >= 128)
            )
            and 64 <= self.capacity <= 2048
            and staged_bytes <= 4 * 1024**3
        )
        self.splits = 1 if self.staged else splits
        if self.staged:
            self.packed = torch.empty(
                (self.batch, self.capacity, merged_heads, 64),
                dtype=torch.int16,
                device=query.device,
            )
            self.staged_stats = torch.empty(
                (self.batch, self.capacity, merged_heads, 3),
                dtype=torch.float32,
                device=query.device,
            )
            self.weight = torch.empty(
                (self.batch, self.capacity, merged_heads),
                dtype=torch.float32,
                device=query.device,
            )
            self.rowfactor = torch.empty(
                (self.batch, merged_heads),
                dtype=torch.float32,
                device=query.device,
            )
            kv = tensors[2]
            has_aligned_kv_rows = (
                math.gcd(16, kv.data_ptr(), kv.stride(0), kv.stride(1)) == 16
            )
            self.qk_rebase_kv = (
                has_aligned_kv_rows and kv.untyped_storage().nbytes() >= 2**31
            )
            self.qk_rebase_packed = (
                self.packed.data_ptr() % 16 == 0
                and self.packed.untyped_storage().nbytes() >= 2**31
            )
        else:
            workspace_splits = splits if splits > 1 else 0
            self.partial = torch.empty(
                (workspace_splits, self.batch, self.queries * self.heads, 512),
                dtype=torch.float32,
                device=query.device,
            )
            self.stats = torch.empty(
                (workspace_splits, 2, self.batch, self.queries * self.heads),
                dtype=torch.float32,
                device=query.device,
            )

        self.native_pv_kernel = (
            small_head_int8_mla_pv if merged_heads == 32 else native_int8_mla_pv
        )
        self.native_pv_merge_kernel = merge_mla_pv_integer
        self.has_native_pv = False
        kv, table, lengths = tensors[2], tensors[6], tensors[7]
        native_pv_skip = self._native_pv_layout_reason(rope, kv)
        if native_pv_skip is not None:
            logger.debug("flash_mla INT8: native PV skipped (%s)", native_pv_skip)
        else:
            # Typed no-copy views avoid pointer bitcasts that block buffer lowering.
            self.native_kv = kv.view(kv.shape[0], 64, 512).view(torch.int32)
            self.native_packed = self.packed.view(torch.int64)
            with torch_device_fn.device(query.device):
                binary = self.native_pv_kernel.warmup(
                    self.native_kv,
                    table,
                    lengths,
                    self.native_packed,
                    self.weight,
                    self.rowfactor,
                    self.output,
                    kv.stride(),
                    table.stride(0),
                    self.capacity,
                    lengths.stride(0),
                    self.heads,
                    self.queries,
                    grid=(2, triton.cdiv(merged_heads, 64), self.batch),
                    num_warps=4,
                    num_stages=1,
                    waves_per_eu=4,
                )
            # A full-span allocation of exactly 16 KiB fixes the native LDS base.
            self.has_native_pv = (
                binary.metadata.shared == 16384 and binary.metadata.warp_size == 64
            )
            if not self.has_native_pv:
                logger.debug(
                    "flash_mla INT8: native PV disabled by compiler layout "
                    "(shared=%d, warp_size=%d)",
                    binary.metadata.shared,
                    binary.metadata.warp_size,
                )

        # Private PV partitions preserve the public num_splits contract.
        self.pv_splits = 1
        self.pv_partials = None
        partial_workspace_bytes = 0
        pv_heads = 32 if merged_heads == 32 else 64
        minimum_pages = 64 if merged_heads == 32 else 256
        if self.has_native_pv and self.capacity >= minimum_pages:
            candidate_splits = 3
            cta_count = self.batch * triton.cdiv(merged_heads, pv_heads) * 2
            # Require enough partitioning benefit to cover the merge overhead.
            group_size = (6 if merged_heads == 32 else 3) * _get_num_sms(query.device)
            groups = triton.cdiv(cta_count, group_size)
            split_groups = triton.cdiv(cta_count * candidate_splits, group_size)
            partial_bytes = (
                8
                * candidate_splits
                * self.batch
                * (pv_heads * triton.cdiv(merged_heads, pv_heads))
                * 512
            )
            if (
                groups * candidate_splits * 100 >= split_groups * 135
                and staged_bytes + partial_bytes <= 4 * 1024**3
            ):
                tiles = 2 * self.batch * triton.cdiv(merged_heads, pv_heads)
                partial_shape = (
                    (tiles, candidate_splits, 2, 2, 64, 32)
                    if merged_heads == 32
                    else (tiles, candidate_splits, 2, 128, 64)
                )
                self.pv_partials = torch.empty(
                    partial_shape,
                    dtype=torch.int64,
                    device=query.device,
                )
                partial_workspace_bytes = partial_bytes
                with torch_device_fn.device(query.device):
                    binary = self.native_pv_kernel.warmup(
                        self.native_kv,
                        table,
                        lengths,
                        self.native_packed,
                        self.weight,
                        self.rowfactor,
                        self.pv_partials,
                        kv.stride(),
                        table.stride(0),
                        self.capacity,
                        lengths.stride(0),
                        self.heads,
                        self.queries,
                        candidate_splits,
                        grid=(
                            2 * candidate_splits,
                            triton.cdiv(merged_heads, 64),
                            self.batch,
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
                    self.pv_splits = candidate_splits
                else:
                    self.pv_partials = None
                    partial_workspace_bytes = 0

        self.pv_order = None
        if (
            self.has_native_pv
            and 32 <= self.batch <= 1024
            and staged_bytes + partial_workspace_bytes + self.batch * 4 <= 4 * 1024**3
        ):
            self.pv_order = torch.empty(
                (self.batch,), dtype=torch.int32, device=query.device
            )
            native_output = self.pv_partials if self.pv_splits > 1 else self.output
            with torch_device_fn.device(query.device):
                binary = self.native_pv_kernel.warmup(
                    self.native_kv,
                    table,
                    lengths,
                    self.native_packed,
                    self.weight,
                    self.rowfactor,
                    native_output,
                    kv.stride(),
                    table.stride(0),
                    self.capacity,
                    lengths.stride(0),
                    self.heads,
                    self.queries,
                    self.pv_splits,
                    Order=self.pv_order,
                    grid=(
                        2 * self.pv_splits,
                        triton.cdiv(merged_heads, pv_heads),
                        self.batch,
                    ),
                    num_warps=4,
                    num_stages=1,
                    waves_per_eu=4,
                )
            if binary.metadata.shared != 16384 or binary.metadata.warp_size != 64:
                self.pv_order = None

        self.pv_head_tile = pv_heads
        self.pv_warps = 4
        if (
            self.has_native_pv
            and self.pv_splits == 1
            and merged_heads >= 128
            and merged_heads % 128 == 0
            and 2 * self.batch * triton.cdiv(merged_heads, 128)
            >= 2 * _get_num_sms(query.device)
        ):
            with torch_device_fn.device(query.device):
                # Target 4 waves/EU (192-VGPR cliff on gfx936); clang-18 uses ~200
                # VGPRs by default, dropping occupancy by 2x unless constrained.
                binary = native_int8_mla_pv_wide.warmup(
                    self.native_kv,
                    table,
                    lengths,
                    self.native_packed,
                    self.weight,
                    self.rowfactor,
                    self.output,
                    kv.stride(),
                    table.stride(0),
                    self.capacity,
                    lengths.stride(0),
                    self.heads,
                    self.queries,
                    1,
                    Order=self.pv_order,
                    NORMALIZED=True,
                    grid=(2, triton.cdiv(merged_heads, 128), self.batch),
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
                self.native_pv_kernel = native_int8_mla_pv_wide
                self.pv_head_tile = 128
                self.pv_warps = 8

    def _native_pv_layout_reason(
        self, rope: torch.Tensor, kv: torch.Tensor
    ) -> Optional[str]:
        if not self.staged:
            return "not using the staged pipeline"
        merged_heads = self.queries * self.heads
        if not (merged_heads == 32 or merged_heads >= 64):
            return f"merged heads {merged_heads} has no native PV tile"
        if rope.dtype != torch.bfloat16:
            return f"native PV emits bf16 only, got {rope.dtype}"
        if not _aligned16(self.output.data_ptr()):
            return "output pointer is not 16B aligned"
        if self.batch * triton.cdiv(merged_heads, 64) * 2 < _get_num_sms(rope.device):
            return "grid too small to cover the device SMs"
        if 63 * kv.stride(1) + 512 >= 2**31:
            return "KV page stride exceeds INT32 addressing"
        if kv.stride(-1) != 1 or not _aligned16(
            kv.data_ptr(), kv.stride(0), kv.stride(1)
        ):
            return "KV cache is not 16B aligned"
        return None

    def unbind(self) -> None:
        """Release caller input references while keeping reusable workspace."""
        self.tensors = None
        self.native_kv = None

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
        if not self.staged:
            return
        kv = tensors[2]
        self.qk_rebase_kv = _aligned16(kv.data_ptr(), kv.stride(0), kv.stride(1)) and (
            kv.untyped_storage().nbytes() >= 2**31
        )
        if self.has_native_pv:
            self.native_kv = kv.view(kv.shape[0], 64, 512).view(torch.int32)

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
        query, rope, kv, kv_rope, qs, ks, table, lengths = self.tensors
        with torch_device_fn.device(query.device):
            if self.staged:
                merged_heads = self.queries * self.heads
                page_group = (
                    4 if merged_heads >= 128 else 2 if merged_heads == 64 else 1
                )
                qk_heads = min(128, triton.next_power_of_2(merged_heads))
                qk_block = 256 if merged_heads in (32, 64) else 128
                pv_heads = self.pv_head_tile
                _staged_int8_mla_qk[
                    (
                        triton.cdiv(merged_heads, qk_heads),
                        triton.cdiv(self.capacity, page_group),
                        self.batch,
                    )
                ](
                    *self.tensors,
                    self.packed,
                    self.staged_stats,
                    query.stride(),
                    rope.stride(),
                    kv.stride(),
                    kv_rope.stride(),
                    qs.stride(),
                    ks.stride(),
                    table.stride(0),
                    self.capacity,
                    lengths.stride(0),
                    self.heads,
                    self.queries,
                    self.scale,
                    self.causal,
                    qk_heads,
                    qk_block,
                    page_group,
                    REBASE_KV=self.qk_rebase_kv,
                    REBASE_PACKED=self.qk_rebase_packed,
                    KV_ALIGNMENT=16,
                    PACKED_ALIGNMENT=16,
                    num_warps=4,
                    num_stages=1,
                )
                normalize_pages = triton.next_power_of_2(self.capacity)
                if normalize_pages <= 1024:
                    # Coalesce head rows while bounding live page statistics.
                    normalize_heads = min(
                        64,
                        triton.next_power_of_2(merged_heads),
                        max(16, 8192 // normalize_pages),
                    )
                else:
                    normalize_heads = 1
                _staged_int8_mla_normalize[
                    (triton.cdiv(merged_heads, normalize_heads), self.batch)
                ](
                    self.staged_stats,
                    self.weight,
                    self.rowfactor,
                    logsumexp,
                    lengths,
                    self.capacity,
                    lengths.stride(0),
                    self.heads,
                    self.queries,
                    normalize_pages,
                    BH=normalize_heads,
                    B=self.batch,
                    Order=self.pv_order,
                    ORDER_BLOCK=triton.next_power_of_2(self.batch),
                    num_warps=4,
                )
                if self.has_native_pv:
                    if self.pv_splits > 1:
                        self.native_pv_kernel[
                            (
                                2 * self.pv_splits,
                                triton.cdiv(merged_heads, 64),
                                self.batch,
                            )
                        ](
                            self.native_kv,
                            table,
                            lengths,
                            self.native_packed,
                            self.weight,
                            self.rowfactor,
                            self.pv_partials,
                            kv.stride(),
                            table.stride(0),
                            self.capacity,
                            lengths.stride(0),
                            self.heads,
                            self.queries,
                            self.pv_splits,
                            Order=self.pv_order,
                            num_warps=4,
                            num_stages=1,
                            waves_per_eu=4,
                        )
                        # Both native layouts merge 4096 output elements per CTA.
                        merge_cols = 64 if pv_heads == 32 else 32
                        self.native_pv_merge_kernel[
                            (
                                128 // merge_cols,
                                2 * self.batch * triton.cdiv(merged_heads, 64),
                            )
                        ](
                            self.pv_partials,
                            self.rowfactor,
                            output,
                            merged_heads,
                            self.pv_splits,
                            merge_cols,
                            num_warps=4,
                        )
                    else:
                        self.native_pv_kernel[
                            (
                                2,
                                triton.cdiv(merged_heads, self.pv_head_tile),
                                self.batch,
                            )
                        ](
                            self.native_kv,
                            table,
                            lengths,
                            self.native_packed,
                            self.weight,
                            self.rowfactor,
                            output,
                            kv.stride(),
                            table.stride(0),
                            self.capacity,
                            lengths.stride(0),
                            self.heads,
                            self.queries,
                            self.pv_splits,
                            Order=self.pv_order,
                            num_warps=self.pv_warps,
                            num_stages=1,
                            waves_per_eu=4,
                            **({"NORMALIZED": True} if self.pv_warps == 8 else {}),
                        )
                else:
                    _staged_int8_mla_requant[
                        (triton.cdiv(merged_heads, 32), self.capacity, self.batch)
                    ](
                        self.packed,
                        self.weight,
                        lengths,
                        self.capacity,
                        lengths.stride(0),
                        self.heads,
                        self.queries,
                        32,
                        REBASE_PACKED=self.qk_rebase_packed,
                        PACKED_ALIGNMENT=16,
                        num_warps=4,
                    )
                    _staged_int8_mla_pv[
                        (2, triton.cdiv(merged_heads, pv_heads), self.batch)
                    ](
                        kv,
                        table,
                        lengths,
                        self.packed,
                        self.rowfactor,
                        output,
                        kv.stride(),
                        table.stride(0),
                        self.capacity,
                        lengths.stride(0),
                        self.heads,
                        self.queries,
                        pv_heads,
                        256,
                        REBASE_PACKED=self.qk_rebase_packed,
                        PACKED_ALIGNMENT=16,
                        num_warps=4,
                        num_stages=1,
                    )
                return output, logsumexp
            dense_int8_mla_kernel[
                lambda meta: (
                    triton.cdiv(self.queries * self.heads, meta["BH"]),
                    self.batch,
                    self.splits,
                )
            ](
                *self.tensors,
                self.partial,
                self.stats,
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
                self.batch,
                self.heads,
                self.splits,
                self.scale,
                self.queries,
                self.causal,
            )
            if self.splits > 1:
                dense_int8_mla_merge[(self.batch, self.queries * self.heads)](
                    self.partial,
                    self.stats,
                    output,
                    logsumexp,
                    self.batch,
                    self.heads,
                    self.queries,
                    self.splits,
                    num_warps=2,
                )
        return output, logsumexp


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
    if q_nope.ndim != 4 or q_nope.shape[1] not in (1, 2) or q_nope.shape[-1] != 512:
        raise NotImplementedError("requires Q [batch, 1 or 2, heads, 512]")
    if q_nope.device.type != "cuda":
        raise ValueError("requires Hygon device tensors")
    batch, queries, heads, _ = q_nope.shape
    if not (heads in (16, 32) or heads % 64 == 0):
        raise NotImplementedError("requires 16, 32 or a multiple of 64 query heads")
    if (
        k_lora.ndim not in (3, 4)
        or k_lora.shape[1] != 64
        or k_lora.shape[-1] != 512
        or (k_lora.ndim == 4 and k_lora.shape[2] != 1)
        or head_dim_v != 512
    ):
        raise NotImplementedError("requires KV [pages, 64, 512] and head_dim_v=512")
    expected_shapes = (
        (batch, queries, heads, 64),
        (*k_lora.shape[:-1], 64),
        (batch, queries, heads, 1),
        (*k_lora.shape[:-1], 1),
        (batch,),
    )
    for tensor, shape in zip(
        (q_rope, k_rope, q_scale, k_scale, cache_seqlens), expected_shapes
    ):
        if tensor.shape != shape:
            raise ValueError(f"expected shape {shape}, got {tuple(tensor.shape)}")
    if (
        block_table.ndim != 2
        or block_table.shape[0] != batch
        or block_table.shape[1] == 0
    ):
        raise ValueError("block_table must have shape [batch, positive page capacity]")
    if q_nope.dtype != torch.int8 or k_lora.dtype != torch.int8:
        raise TypeError("Q and KV content must be INT8")
    if (
        q_rope.dtype not in (torch.float16, torch.bfloat16)
        or k_rope.dtype != q_rope.dtype
    ):
        raise TypeError("RoPE tensors must have the same FP16 or BF16 dtype")
    if q_scale.dtype != torch.float32 or k_scale.dtype != torch.float32:
        raise TypeError("scales must be FP32")
    if block_table.dtype != torch.int32 or cache_seqlens.dtype != torch.int32:
        raise TypeError("block_table and cache_seqlens must be INT32")
    tensors = (
        q_nope,
        q_rope,
        k_lora,
        k_rope,
        q_scale,
        k_scale,
        block_table,
        cache_seqlens,
    )
    for tensor in tensors:
        if tensor.device != q_nope.device or (
            tensor.numel() != 0 and tensor.stride(-1) != 1
        ):
            raise ValueError(
                "all tensors must share a device and contiguous last dimension"
            )
    if not all(
        can_use_int32_index(tensor)
        for tensor in (q_nope, q_rope, q_scale, block_table, cache_seqlens)
    ):
        raise NotImplementedError("query and metadata offsets must fit signed INT32")
    if not isinstance(causal, bool):
        raise TypeError("causal must be a bool")
    if softmax_scale is not None and (
        isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float))
    ):
        raise TypeError("softmax_scale must be a Python number")
    scale = 576**-0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")
    num_splits = _as_split_count(num_splits)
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
        splits = min(splits, max(1, triton.next_power_of_2(block_table.shape[1])))
    else:
        splits = num_splits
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


_PREPARED_HANDLES: "OrderedDict[tuple, FlashMLAInt8PreparedHandle]" = OrderedDict()
_PREPARED_HANDLES_LOCK = threading.Lock()
_PREPARED_HANDLES_MAX = 4


def _handle_key(
    tensors: tuple[torch.Tensor, ...],
    num_splits: Optional[int],
    causal: bool,
    scale: float,
    stream_id: int,
) -> tuple:
    layout = tuple(
        (
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.data_ptr() % 16,
            tensor.untyped_storage().nbytes() >= 2**31,
        )
        for tensor in tensors
    )
    return (
        tensors[0].device,
        stream_id,
        layout,
        type(num_splits),
        num_splits,
        bool(causal),
        scale,
    )


def _clear_prepared_handles() -> None:
    """Drop cached decode workspaces."""
    with _PREPARED_HANDLES_LOCK:
        _PREPARED_HANDLES.clear()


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
    """INT8 decode entry point; plans once per layout and rebinds on repeat calls."""
    if tile_scheduler_metadata is not None:
        logger.debug("flash_mla INT8: ignoring external scheduler metadata on HCU")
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
    stream_id = int(torch.cuda.current_stream(q_nope.device).cuda_stream)
    key = _handle_key(tensors, split_request, causal, scale, stream_id)
    with _PREPARED_HANDLES_LOCK:
        handle = _PREPARED_HANDLES.get(key)
        if handle is not None:
            _PREPARED_HANDLES.move_to_end(key)
    if handle is None:
        handle, _ = prepare_flash_mla_with_kvcache_w8a8(
            *tensors,
            head_dim_v,
            softmax_scale=softmax_scale,
            causal=causal,
            num_splits=split_request,
            run_initial=False,
        )
        with _PREPARED_HANDLES_LOCK:
            existing = _PREPARED_HANDLES.get(key)
            if existing is not None:
                _PREPARED_HANDLES.move_to_end(key)
                handle = existing
            else:
                _PREPARED_HANDLES[key] = handle
                while len(_PREPARED_HANDLES) > _PREPARED_HANDLES_MAX:
                    _PREPARED_HANDLES.popitem(last=False)
    device = handle.device
    if out is None:
        out = torch.empty(
            (handle.batch, handle.queries, handle.heads, head_dim_v),
            dtype=handle.output_dtype,
            device=device,
        )
    if lse is None:
        lse = torch.empty(
            (handle.batch, handle.heads, handle.queries),
            dtype=torch.float32,
            device=device,
        )
    with handle._lock:
        try:
            handle.rebind(tensors)
            return handle(out=out, lse=lse)
        finally:
            handle.unbind()
