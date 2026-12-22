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

"""Ascend-specific gather_block_tables implementation.

The generic kernel launches through LibTuner, whose host dispatch dominates
these tiny table copies on Ascend 910B4. This version uses a fixed Ascend
kernel, a cached CompiledKernel runner with raw address arguments, and a
metadata guard that skips Python revalidation on repeated metadata. It also
splits sliding-window masking into a zero-prefix store and a shifted copy so
every masked load has at least one active lane. That last point works around an
Ascend vector-core fault for a fully-false ``tl.load`` mask built from
``(offset >= start) & (offset < n)`` when ``start >= n``.
"""

from __future__ import annotations

import logging
import operator

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn

try:
    import torch_npu

    _GET_RAW_STREAM = getattr(
        torch_npu._C, "_npu_getCurrentRawStreamNoWait", None
    ) or getattr(torch_npu._C, "_npu_getCurrentRawStream", None)
except (ImportError, AttributeError):
    _GET_RAW_STREAM = None

try:
    from torch._C._dynamo.guards import TensorGuards as _TensorGuards
except (ImportError, AttributeError):  # pragma: no cover - depends on torch build
    _TensorGuards = None

logger = logging.getLogger(__name__)

_TENSOR_TYPE = torch.Tensor
_COMPILED_CACHE: dict[tuple, tuple] = {}
_CACHE_LIMIT = 256
# Last validated metadata descriptor:
# (has_computed, guard_check, num_reqs, num_groups, blocks_stride0, dev_idx, device)
_LAST_VALID = None


@triton.jit
def _load_ptr(ptr_to_ptr, elem_dtype):
    ptr = tl.load(ptr_to_ptr)
    ptr = tl.cast(ptr, tl.pointer_type(elem_dtype))
    return tl.multiple_of(ptr, 16)


@triton.jit(do_not_specialize=["num_reqs", "num_blocks_stride"])
def _gather_block_tables_ascend_kernel(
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
    MASK_SLIDING_WINDOW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    group_id = tl.program_id(0)
    batch_idx = tl.program_id(1)

    stride = tl.load(block_table_strides + group_id)
    dst_block_table_ptr = _load_ptr(dst_block_table_ptrs + group_id, tl.int32)
    dst_row_ptr = dst_block_table_ptr + batch_idx.to(tl.int64) * stride

    if batch_idx >= num_reqs:
        # Zero out padded rows.
        for i in tl.range(0, stride, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            tl.store(dst_row_ptr + offset, 0, mask=offset < stride)
        return

    req_idx = tl.load(batch_idx_to_req_idx + batch_idx)
    group_num_blocks_ptr = num_blocks_ptr + group_id * num_blocks_stride
    num_blocks = tl.load(group_num_blocks_ptr + req_idx)
    if num_blocks <= 0:
        return

    src_block_table_ptr = _load_ptr(src_block_table_ptrs + group_id, tl.int32)
    src_row_ptr = src_block_table_ptr + req_idx.to(tl.int64) * stride

    num_null = 0
    if MASK_SLIDING_WINDOW:
        reach = tl.load(sliding_window_reach_ptr + group_id)
        first_pos = tl.load(num_computed_tokens_ptr + req_idx)
        block_size = tl.load(block_sizes_ptr + group_id)
        # Ignore invalid non-positive block sizes instead of dividing by zero
        # or producing a negative num_null that would shift the copy loop
        # before the row start.
        num_null = tl.where(
            (reach > 0) & (block_size > 0),
            tl.maximum(first_pos - reach, 0) // tl.maximum(block_size, 1),
            0,
        )

    # Write the nulled leading prefix with pure stores. Doing the masked load
    # from offset 0 would produce an all-false mask when num_null >= num_blocks
    # (or for the leading tiles below num_null), which faults on Ascend.
    if num_null > 0:
        null_end = tl.minimum(num_null, num_blocks)
        for i in tl.range(0, null_end, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            tl.store(dst_row_ptr + offset, 0, mask=offset < null_end)

    if num_null < num_blocks:
        # Start at num_null so the first lane is always active while
        # num_null < num_blocks; every tile has a non-empty mask.
        for i in tl.range(num_null, num_blocks, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            valid = offset < num_blocks
            block_ids = tl.load(src_row_ptr + offset, mask=valid, other=0)
            tl.store(dst_row_ptr + offset, block_ids, mask=valid)


def _select_block_size(max_num_blocks_hint: int) -> int:
    if max_num_blocks_hint <= 0:
        return 1024
    if max_num_blocks_hint <= 256:
        return 256
    if max_num_blocks_hint <= 1024:
        return 1024
    if max_num_blocks_hint <= 2048:
        return 2048
    return 4096


def _launch(kernel, grid: tuple[int, int], args: tuple, dev_idx: int) -> None:
    """Launch through a cached CompiledKernel, skipping the Triton binder."""
    knobs = getattr(triton, "knobs", None)
    enter_hook = getattr(knobs.runtime, "launch_enter_hook", None) if knobs else None
    exit_hook = getattr(knobs.runtime, "launch_exit_hook", None) if knobs else None
    if (
        bool(getattr(enter_hook, "calls", enter_hook))
        or bool(getattr(exit_hook, "calls", exit_hook))
        or torch.autograd._profiler_enabled()  # allow-torch-compute: profiler state
    ):
        kernel[grid](*args)
        return

    (
        idx_mapping,
        src_block_table_ptrs,
        dst_block_table_ptrs,
        block_table_strides,
        num_blocks,
        num_blocks_stride,
        num_reqs,
        computed_ptr,
        sliding_window_reach,
        block_sizes,
        mask_sliding_window,
        block_size,
    ) = args

    # Scalar args are do_not_specialize, but Triton still chooses their
    # signature width from the Python int range; keep the fast path to i32.
    if not (0 <= num_blocks_stride <= 0x7FFFFFFF and 0 <= num_reqs <= 0x7FFFFFFF):
        kernel[grid](*args)
        return

    p_idx = idx_mapping.data_ptr()
    p_src = src_block_table_ptrs.data_ptr()
    p_dst = dst_block_table_ptrs.data_ptr()
    p_strides = block_table_strides.data_ptr()
    p_blocks = num_blocks.data_ptr()
    p_computed = computed_ptr.data_ptr()
    p_reach = sliding_window_reach.data_ptr()
    p_sizes = block_sizes.data_ptr()

    # Validation fixes every tensor dtype except idx_mapping. Triton's Ascend
    # backend specializes each pointer only on 16-byte alignment, so encode
    # that as a bitmask instead of rebuilding the full JIT specialization.
    align_mask = (
        (int(p_idx & 15 == 0))
        | (int(p_src & 15 == 0) << 1)
        | (int(p_dst & 15 == 0) << 2)
        | (int(p_strides & 15 == 0) << 3)
        | (int(p_blocks & 15 == 0) << 4)
        | (int(p_computed & 15 == 0) << 5)
        | (int(p_reach & 15 == 0) << 6)
        | (int(p_sizes & 15 == 0) << 7)
    )
    key = (
        id(kernel),
        dev_idx,
        idx_mapping.dtype,
        mask_sliding_window,
        block_size,
        align_mask,
    )

    entry = _COMPILED_CACHE.get(key)
    if entry is None:
        compiled = kernel.warmup(*args, grid=grid)
        compiled._init_handles()
        run_fn = getattr(compiled, "run", None)
        if run_fn is None:
            run_fn = compiled._run
        metadata = getattr(compiled, "metadata", None)
        fast_ok = not (
            getattr(run_fn, "compile_only", False)
            or getattr(run_fn, "enable_msprof_register_tensor", False)
            or getattr(metadata, "debug_enabled", False)
        )
        if len(_COMPILED_CACHE) >= _CACHE_LIMIT:
            _COMPILED_CACHE.clear()
        entry = (
            compiled,
            run_fn,
            compiled.function,
            compiled.packed_metadata,
            fast_ok,
        )
        _COMPILED_CACHE[key] = entry

    _, run_fn, function, packed, fast_ok = entry
    if not fast_ok:
        kernel[grid](*args)
        return
    if _GET_RAW_STREAM is not None:
        stream = _GET_RAW_STREAM(dev_idx)
    else:
        stream = torch_device_fn.current_stream(dev_idx).npu_stream
    # Pass raw addresses: NPULauncher accepts integer pointers directly and
    # skips per-tensor extraction, matching the other Ascend fast-launch paths.
    try:
        run_fn(
            grid[0],
            grid[1],
            1,
            stream,
            function,
            packed,
            None,
            None,
            None,
            p_idx,
            p_src,
            p_dst,
            p_strides,
            p_blocks,
            num_blocks_stride,
            num_reqs,
            p_computed,
            p_reach,
            p_sizes,
            mask_sliding_window,
            block_size,
        )
    except Exception:  # noqa: BLE001 - a fast path must never break the op
        _COMPILED_CACHE.pop(key, None)
        kernel[grid](*args)


def _validate_inputs(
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
    """Validate arguments, using a cached metadata guard on repeated calls."""
    global _LAST_VALID

    if (
        _LAST_VALID is not None
        and type(num_reqs_padded) is int
        and num_reqs_padded >= 0
        and type(max_num_blocks_hint) is int
        and max_num_blocks_hint >= 0
    ):
        record = _LAST_VALID
        has_computed = num_computed_tokens is not None
        if has_computed == record[0]:
            if has_computed:
                tensors = (
                    idx_mapping,
                    src_block_table_ptrs,
                    dst_block_table_ptrs,
                    block_table_strides,
                    num_blocks,
                    sliding_window_reach,
                    block_sizes,
                    num_computed_tokens,
                )
                types_ok = (
                    type(idx_mapping) is _TENSOR_TYPE
                    and type(src_block_table_ptrs) is _TENSOR_TYPE
                    and type(dst_block_table_ptrs) is _TENSOR_TYPE
                    and type(block_table_strides) is _TENSOR_TYPE
                    and type(num_blocks) is _TENSOR_TYPE
                    and type(sliding_window_reach) is _TENSOR_TYPE
                    and type(block_sizes) is _TENSOR_TYPE
                    and type(num_computed_tokens) is _TENSOR_TYPE
                )
            else:
                tensors = (
                    idx_mapping,
                    src_block_table_ptrs,
                    dst_block_table_ptrs,
                    block_table_strides,
                    num_blocks,
                    sliding_window_reach,
                    block_sizes,
                )
                types_ok = (
                    type(idx_mapping) is _TENSOR_TYPE
                    and type(src_block_table_ptrs) is _TENSOR_TYPE
                    and type(dst_block_table_ptrs) is _TENSOR_TYPE
                    and type(block_table_strides) is _TENSOR_TYPE
                    and type(num_blocks) is _TENSOR_TYPE
                    and type(sliding_window_reach) is _TENSOR_TYPE
                    and type(block_sizes) is _TENSOR_TYPE
                )
            if types_ok and record[1](*tensors):
                return (
                    record[2],
                    record[3],
                    record[4],
                    record[5],
                    record[6],
                    num_reqs_padded,
                    max_num_blocks_hint,
                )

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
        raise TypeError("block_table_strides must be a 1D int64 tensor")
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

    dev_idx = device.index
    if dev_idx is None:
        dev_idx = torch_device_fn.current_device()
    if _TensorGuards is not None and device.index is not None:
        has_computed = num_computed_tokens is not None
        if has_computed:
            guard_tensors = (
                idx_mapping,
                src_block_table_ptrs,
                dst_block_table_ptrs,
                block_table_strides,
                num_blocks,
                sliding_window_reach,
                block_sizes,
                num_computed_tokens,
            )
        else:
            guard_tensors = (
                idx_mapping,
                src_block_table_ptrs,
                dst_block_table_ptrs,
                block_table_strides,
                num_blocks,
                sliding_window_reach,
                block_sizes,
            )
        try:
            check = _TensorGuards(
                *guard_tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None
            ).check
            _LAST_VALID = (
                has_computed,
                check,
                num_reqs,
                num_groups,
                blocks_stride0,
                dev_idx,
                device,
            )
        except (AttributeError, TypeError, RuntimeError):  # pragma: no cover
            pass
    return (
        num_reqs,
        num_groups,
        blocks_stride0,
        dev_idx,
        device,
        num_reqs_padded,
        max_num_blocks_hint,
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
    """Ascend implementation of gather_block_tables; see the generic op."""
    logger.debug("GEMS_ASCEND GATHER_BLOCK_TABLES")
    validated = _validate_inputs(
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
        dev_idx,
        device,
        num_reqs_padded,
        max_num_blocks_hint,
    ) = validated
    if num_reqs_padded == 0:
        return None

    mask_sliding_window = num_computed_tokens is not None and bool(
        has_sliding_window_groups
    )
    computed_ptr = num_computed_tokens if mask_sliding_window else sliding_window_reach
    block_size = _select_block_size(max_num_blocks_hint)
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
        mask_sliding_window,
        block_size,
    )
    grid = (num_groups, num_reqs_padded)
    if device.index is None or dev_idx != torch_device_fn.current_device():
        with torch_device_fn.device(device):
            _launch(_gather_block_tables_ascend_kernel, grid, kernel_args, dev_idx)
    else:
        _launch(_gather_block_tables_ascend_kernel, grid, kernel_args, dev_idx)


__all__ = ["gather_block_tables"]
