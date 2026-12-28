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
import operator

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)


@triton.jit
def _load_ptr(ptr_to_ptr, elem_dtype):
    ptr = tl.load(ptr_to_ptr)
    ptr = tl.cast(ptr, tl.pointer_type(elem_dtype))
    return tl.multiple_of(ptr, 16)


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
    group_id = tl.program_id(0)
    batch_idx = tl.program_id(1)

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


def _validate_gather_block_tables_inputs(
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
):
    """Validate gather_block_tables inputs and normalize scalar arguments.

    Returns None for an empty launch, otherwise
    (num_reqs, num_groups, blocks_stride0, num_reqs_padded,
     max_num_blocks_hint, device).
    """
    if type(num_reqs_padded) is not int:
        num_reqs_padded = operator.index(num_reqs_padded)
    if num_reqs_padded < 0:
        raise ValueError(f"num_reqs_padded must be non-negative, got {num_reqs_padded}")
    if type(max_num_blocks_hint) is not int:
        max_num_blocks_hint = operator.index(max_num_blocks_hint)
    if max_num_blocks_hint < 0:
        raise ValueError(
            f"max_num_blocks_hint must be non-negative, got {max_num_blocks_hint}"
        )

    if not isinstance(idx_mapping, torch.Tensor):
        raise TypeError("idx_mapping must be a torch.Tensor")
    device = idx_mapping.device
    device_type = device.type
    if device_type == "meta":
        raise NotImplementedError("gather_block_tables requires materialized tensors")
    if device_type == "cpu":
        raise NotImplementedError("gather_block_tables requires accelerator tensors")
    idx_shape = idx_mapping.shape
    idx_dtype = idx_mapping.dtype
    if len(idx_shape) != 1 or (idx_dtype != torch.int32 and idx_dtype != torch.int64):
        raise TypeError("idx_mapping must be a 1D int32 or int64 tensor")
    if idx_shape[0] > 0 and idx_mapping.stride(0) != 1:
        raise ValueError("idx_mapping must have unit stride")
    num_reqs = idx_shape[0]

    if not isinstance(src_block_table_ptrs, torch.Tensor):
        raise TypeError("src_block_table_ptrs must be a torch.Tensor")
    if src_block_table_ptrs.ndim != 1 or src_block_table_ptrs.dtype != torch.uint64:
        raise TypeError("src_block_table_ptrs must be a 1D uint64 tensor")
    if src_block_table_ptrs.device != device:
        raise ValueError("src_block_table_ptrs must be on the idx_mapping device")
    src_shape = src_block_table_ptrs.shape
    if src_shape[0] > 0 and src_block_table_ptrs.stride(0) != 1:
        raise ValueError("src_block_table_ptrs must have unit stride")
    num_groups = src_shape[0]

    if not isinstance(dst_block_table_ptrs, torch.Tensor):
        raise TypeError("dst_block_table_ptrs must be a torch.Tensor")
    if dst_block_table_ptrs.ndim != 1 or dst_block_table_ptrs.dtype != torch.uint64:
        raise TypeError("dst_block_table_ptrs must be a 1D uint64 tensor")
    if dst_block_table_ptrs.device != device:
        raise ValueError("dst_block_table_ptrs must be on the idx_mapping device")
    dst_shape = dst_block_table_ptrs.shape
    if dst_shape[0] != num_groups:
        raise ValueError(
            f"dst_block_table_ptrs must have {num_groups} entries, "
            f"got {dst_shape[0]}"
        )
    if dst_shape[0] > 0 and dst_block_table_ptrs.stride(0) != 1:
        raise ValueError("dst_block_table_ptrs must have unit stride")

    if not isinstance(block_table_strides, torch.Tensor):
        raise TypeError("block_table_strides must be a torch.Tensor")
    if block_table_strides.ndim != 1 or block_table_strides.dtype != torch.int64:
        raise TypeError("block_table_strides must be a 1D torch.int64 tensor")
    if block_table_strides.device != device:
        raise ValueError("block_table_strides must be on the idx_mapping device")
    strides_shape = block_table_strides.shape
    if strides_shape[0] != num_groups:
        raise ValueError(
            f"block_table_strides must have {num_groups} entries, "
            f"got {strides_shape[0]}"
        )
    if strides_shape[0] > 0 and block_table_strides.stride(0) != 1:
        raise ValueError("block_table_strides must have unit stride")

    if not isinstance(sliding_window_reach, torch.Tensor):
        raise TypeError("sliding_window_reach must be a torch.Tensor")
    if sliding_window_reach.ndim != 1 or sliding_window_reach.dtype != torch.int32:
        raise TypeError("sliding_window_reach must be a 1D torch.int32 tensor")
    if sliding_window_reach.device != device:
        raise ValueError("sliding_window_reach must be on the idx_mapping device")
    reach_shape = sliding_window_reach.shape
    if reach_shape[0] != num_groups:
        raise ValueError(
            f"sliding_window_reach must have {num_groups} entries, "
            f"got {reach_shape[0]}"
        )
    if reach_shape[0] > 0 and sliding_window_reach.stride(0) != 1:
        raise ValueError("sliding_window_reach must have unit stride")

    if not isinstance(block_sizes, torch.Tensor):
        raise TypeError("block_sizes must be a torch.Tensor")
    if block_sizes.ndim != 1 or block_sizes.dtype != torch.int32:
        raise TypeError("block_sizes must be a 1D torch.int32 tensor")
    if block_sizes.device != device:
        raise ValueError("block_sizes must be on the idx_mapping device")
    sizes_shape = block_sizes.shape
    if sizes_shape[0] != num_groups:
        raise ValueError(
            f"block_sizes must have {num_groups} entries, got {sizes_shape[0]}"
        )
    if sizes_shape[0] > 0 and block_sizes.stride(0) != 1:
        raise ValueError("block_sizes must have unit stride")

    if not isinstance(num_blocks, torch.Tensor):
        raise TypeError("num_blocks must be a torch.Tensor")
    if num_blocks.ndim != 2 or num_blocks.dtype != torch.int32:
        raise TypeError("num_blocks must be a 2D int32 tensor")
    if num_blocks.device != device:
        raise ValueError("num_blocks must be on the idx_mapping device")
    blocks_shape = num_blocks.shape
    if blocks_shape[0] != num_groups:
        raise ValueError(
            f"num_blocks must have {num_groups} groups, got {blocks_shape[0]}"
        )
    if blocks_shape[1] > 0 and num_blocks.stride(1) != 1:
        raise ValueError("num_blocks must have unit column stride")
    blocks_stride0 = num_blocks.stride(0)
    if blocks_shape[0] > 1 and blocks_shape[1] > 0 and blocks_stride0 < blocks_shape[1]:
        raise ValueError("num_blocks rows must not overlap")

    max_num_reqs = blocks_shape[1]
    if num_reqs > max_num_reqs:
        raise ValueError(
            f"idx_mapping has {num_reqs} requests but num_blocks has only "
            f"{max_num_reqs} request slots"
        )
    if num_computed_tokens is not None:
        if not isinstance(num_computed_tokens, torch.Tensor):
            raise TypeError("num_computed_tokens must be a torch.Tensor")
        if num_computed_tokens.ndim != 1 or num_computed_tokens.dtype != torch.int32:
            raise TypeError("num_computed_tokens must be a 1D int32 tensor")
        if num_computed_tokens.device != device:
            raise ValueError("num_computed_tokens must be on the idx_mapping device")
        computed_shape = num_computed_tokens.shape
        if computed_shape[0] > 0 and num_computed_tokens.stride(0) != 1:
            raise ValueError("num_computed_tokens must have unit stride")
        if computed_shape[0] < max_num_reqs:
            raise ValueError(
                f"num_computed_tokens must have at least {max_num_reqs} entries, "
                f"got {computed_shape[0]}"
            )

    if num_groups == 0 or num_reqs_padded == 0:
        return None
    return (
        num_reqs,
        num_groups,
        blocks_stride0,
        num_reqs_padded,
        max_num_blocks_hint,
        device,
    )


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
    logger.debug("GEMS GATHER_BLOCK_TABLES")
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
    grid = (num_groups, num_reqs_padded)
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
