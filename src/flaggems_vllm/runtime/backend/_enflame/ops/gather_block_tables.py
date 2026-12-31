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

"""Gather paged-attention block-table rows into forward-pass tables.

Mirrors ``BlockTables.gather_block_tables`` and
``_gather_block_tables_kernel`` in ``vllm/v1/worker/gpu/block_table.py``.
The operator works on the tensor-level layout used by vLLM: per-KV-cache-group
source/destination block-table base pointers and row strides, the per-group
``num_blocks`` counts, and optional sliding-window null-block masking.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.gather_block_tables import (
    _load_ptr,
    _validate_gather_block_tables_inputs,
)
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("gather_block_tables"),
    key=["num_reqs_padded", "max_num_blocks_hint"],
    strategy=["log", "default"],
    cache_version="gather-block-tables-v1",
)
@triton.jit(do_not_specialize=["num_reqs"])
def _gather_block_tables_kernel(
    batch_idx_to_req_idx,
    src_block_table_ptrs,
    dst_block_table_ptrs,
    block_table_strides,
    num_blocks_ptr,
    num_blocks_stride,
    num_reqs,
    num_computed_tokens_ptr,
    sliding_window_reach_ptr,
    block_sizes_ptr,
    num_reqs_padded,
    max_num_blocks_hint,
    MASK_SLIDING_WINDOW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    group_id = tl.program_id(1)

    stride = tl.load(block_table_strides + group_id)
    max_num_blocks = stride  # stride equals max_num_blocks for this group.
    dst_block_table_ptr = _load_ptr(dst_block_table_ptrs + group_id, tl.int32)
    dst_row_ptr = dst_block_table_ptr + batch_idx * stride

    if batch_idx >= num_reqs:
        # Zero out padded rows.
        for i in tl.range(0, max_num_blocks, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            tl.store(dst_row_ptr + offset, 0, mask=offset < max_num_blocks)
        return

    req_idx = tl.load(batch_idx_to_req_idx + batch_idx)
    group_num_blocks_ptr = num_blocks_ptr + group_id * num_blocks_stride
    num_blocks = tl.load(group_num_blocks_ptr + req_idx)

    src_block_table_ptr = _load_ptr(src_block_table_ptrs + group_id, tl.int32)
    src_row_ptr = src_block_table_ptr + req_idx * stride

    # Leading entries no query of this step can attend are nulled for
    # sliding-window groups (see BlockTables.gather_block_tables in vLLM).
    num_null = 0
    if MASK_SLIDING_WINDOW:
        reach = tl.load(sliding_window_reach_ptr + group_id)
        first_pos = tl.load(num_computed_tokens_ptr + req_idx)
        block_size = tl.load(block_sizes_ptr + group_id)
        num_null = tl.where(
            reach > 0, tl.maximum(first_pos - reach, 0) // block_size, 0
        )

    for i in tl.range(0, num_blocks, BLOCK_SIZE):
        offset = i + tl.arange(0, BLOCK_SIZE)
        block_ids = tl.load(
            src_row_ptr + offset,
            mask=(offset >= num_null) & (offset < num_blocks),
            other=0,
        )
        tl.store(dst_row_ptr + offset, block_ids, mask=offset < num_blocks)


class _CompiledLauncher(triton.KernelInterface):
    """Reuse a tuned kernel without rebuilding LibEntry's argument dictionaries.

    Only compiled kernel and scalar metadata are cached, never input tensors.
    LibEntry still owns compilation and configuration selection on misses.
    The launch argument layout matches _gather_block_tables_kernel's fixed ABI.
    """

    def __init__(self, entry):
        self.entry = entry
        self.divisibility = entry.divisibility
        self.params = entry.jit_function.params
        self.cache = {}

    @staticmethod
    def _dns_key(arg):
        if not isinstance(arg, int):
            return type(arg)
        if -(2**31) <= arg <= 2**31 - 1:
            return "i32"
        if 2**63 <= arg <= 2**64 - 1:
            return "u64"
        return "i64"

    def run(self, *args, grid, **kwargs):
        if kwargs.get("warmup", False):
            return self.entry.run(*args, grid=grid, **kwargs)
        div = self.divisibility
        # Match LibEntry's launch-option key and keep positional constexprs
        # distinct so cached kernels are never reused across different ABIs.
        option_key = tuple(
            sorted(
                (name, repr(value))
                for name, value in kwargs.items()
                if name not in ("grid", "warmup")
            )
        )
        key = (
            args[0].device.index,
            (args[0].dtype, args[0].data_ptr() % div == 0),
            (args[1].dtype, args[1].data_ptr() % div == 0),
            (args[2].dtype, args[2].data_ptr() % div == 0),
            (args[3].dtype, args[3].data_ptr() % div == 0),
            (args[4].dtype, args[4].data_ptr() % div == 0),
            args[5],
            self._dns_key(args[6]),
            (args[7].dtype, args[7].data_ptr() % div == 0),
            (args[8].dtype, args[8].data_ptr() % div == 0),
            (args[9].dtype, args[9].data_ptr() % div == 0),
            args[10],
            args[11],
            tuple(args[12:]),
            option_key,
        )
        cached = self.cache.get(key)
        if cached is None:
            kernel, constants = self.entry.run(*args, grid=grid, **kwargs)
            tail = tuple(
                kwargs.get(p.name, constants.get(p.name, p.default))
                for p in self.params[len(args) :]
            )
            self.cache[key] = (kernel, tail, {})
            return kernel, constants
        kernel, tail, launchers = cached
        runner = launchers.get(grid)
        if runner is None:
            runner = kernel[(grid + (1, 1))[:3]]
            launchers[grid] = runner
        runner(*args, *tail)
        return kernel, None


_FAST_LAUNCH = (
    runtime.device.vendor_name == "nvidia"
    and triton.__version__.split(".")[:2] == ["3", "6"]
    and not _gather_block_tables_kernel._has_flagtune_tuner
    and getattr(_gather_block_tables_kernel.fn, "shared_config_pre_hook", None) is None
    and all(
        config.pre_hook is None for config in _gather_block_tables_kernel.fn.configs
    )
)
if _FAST_LAUNCH:
    _gather_block_tables_kernel = _CompiledLauncher(_gather_block_tables_kernel)


def gather_block_tables(
    idx_mapping: torch.Tensor,
    src_block_table_ptrs: torch.Tensor,
    dst_block_table_ptrs: torch.Tensor,
    block_table_strides: torch.Tensor,
    num_blocks: torch.Tensor,
    num_reqs_padded: int,
    sliding_window_reach: torch.Tensor,
    block_sizes: torch.Tensor,
    num_computed_tokens: torch.Tensor | None = None,
    max_num_blocks_hint: int = 0,
    has_sliding_window_groups: bool = True,
) -> None:
    """Gather block-table rows for a batch into destination tables.

    Args:
        idx_mapping: 1D int32/int64 ``[num_reqs]`` accelerator tensor mapping
            each batch row to its request-state (block-table) row.
        src_block_table_ptrs: uint64 ``[num_groups]`` device tensor holding the
            base device pointers of the source block tables (one per KV-cache
            group).
        dst_block_table_ptrs: uint64 ``[num_groups]`` device tensor holding the
            base device pointers of the destination block tables.
        block_table_strides: int64 ``[num_groups]`` device tensor of per-group
            row strides. vLLM uses the row stride as ``max_num_blocks`` for
            each group.
        num_blocks: int32 ``[num_groups, max_num_reqs]`` device tensor of
            written block counts per request slot and group.
        num_reqs_padded: non-negative number of output rows to process. Rows
            at or above ``idx_mapping.shape[0]`` are zeroed.
        sliding_window_reach: int32 ``[num_groups]`` device tensor of tokens
            below the first scheduled position that attention may read (0
            disables masking for the group).
        block_sizes: int32 ``[num_groups]`` device tensor of KV cache block
            sizes.
        num_computed_tokens: optional int32 ``[max_num_reqs]`` device tensor
            indexed by request-state slot. When provided, sliding-window
            groups null leading blocks wholly below the window.
        max_num_blocks_hint: host-side maximum row width across groups, used
            as part of the autotune key (the kernel itself reads per-group
            strides from ``block_table_strides``).
        has_sliding_window_groups: whether any group uses sliding-window
            masking. When false, ``num_computed_tokens`` is ignored and the
            masking branch is not compiled (matching vLLM's
            ``mask_sliding_window`` guard).

    Returns:
        None. Destination block-table rows are modified in place.
    """
    logger.debug("GEMS_ENFLAME GATHER_BLOCK_TABLES")
    validated = _validate_gather_block_tables_inputs(
        idx_mapping,
        src_block_table_ptrs,
        dst_block_table_ptrs,
        block_table_strides,
        num_blocks,
        num_reqs_padded,
        sliding_window_reach,
        block_sizes,
        num_computed_tokens,
        max_num_blocks_hint,
    )
    if validated is None:
        return None
    (
        num_reqs,
        num_groups,
        blocks_stride0,
        num_reqs_padded,
        max_num_blocks_hint,
        device,
    ) = validated

    mask_sliding_window = num_computed_tokens is not None and bool(
        has_sliding_window_groups
    )
    computed_ptr = num_computed_tokens if mask_sliding_window else sliding_window_reach
    kernel_args = (
        idx_mapping,
        src_block_table_ptrs,
        dst_block_table_ptrs,
        block_table_strides,
        num_blocks,
        blocks_stride0,
        num_reqs,
        computed_ptr,
        sliding_window_reach,
        block_sizes,
        num_reqs_padded,
        max_num_blocks_hint,
    )
    grid = (num_reqs_padded, num_groups)
    if device.index is None or device.index != runtime.torch_device_fn.current_device():
        with runtime.torch_device_fn.device(device):
            _gather_block_tables_kernel.run(
                *kernel_args,
                grid=grid,
                warmup=False,
                MASK_SLIDING_WINDOW=mask_sliding_window,
            )
    else:
        _gather_block_tables_kernel.run(
            *kernel_args,
            grid=grid,
            warmup=False,
            MASK_SLIDING_WINDOW=mask_sliding_window,
        )


__all__ = ["gather_block_tables"]
