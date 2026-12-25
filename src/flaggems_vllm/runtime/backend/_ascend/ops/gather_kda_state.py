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

"""Fused Triton gather for KDA / Mamba recurrent state caches on Ascend NPU.

Matches vllm-ascend v0.32.0rc1 ``gather_initial_states(state, indices, has_initial_state)``:

    output[r, e] = state[indices[r], e]  if has_initial_state[r] else 0

Preserves the trailing state layout ``state.shape[1:]`` without transposing,
supports padded cache row strides and non-zero storage offsets as well as
strided 1-D ``indices`` and ``has_initial_state`` views, and skips both index
and state reads for fresh sequences (avoiding stale NaN/Inf or sentinel OOB).

Optimizations over the 16 KiB per-tile kernel on Ascend 910B (40 vector cores,
192 KiB UB):
- Wave-aware 64 KiB / 32 KiB DMA tile sizing: uses 64 KiB tiles whenever the
  workload fits in a single vector-core wave (``total_bytes <= cores * 64 KiB``)
  to eliminate second-wave scheduling, and 32 KiB tiles otherwise for balanced
  multi-wave utilization across all vector cores.
- Scalar ``if has_state`` branch skips both index load and MTE2 cache reads on
  fresh sequences, emitting zeros directly to UB -> MTE3.
- Compile-time ``IS_DIVISIBLE`` specialization removes vector mask generation on
  aligned shapes while preserving full masked support for arbitrary shapes.
"""

import logging
import math

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_DEFAULT_NUM_VECTOR_CORES = 40
_TILE_BYTES_MEDIUM = 32768
_TILE_BYTES_SINGLE_WAVE = 65536
_CACHED_VECTOR_CORES: dict[int, int] = {}


def _get_num_vector_cores(device: torch.device) -> int:
    idx = 0 if device.index is None else int(device.index)
    cached = _CACHED_VECTOR_CORES.get(idx)
    if cached is not None:
        return cached
    cores = _DEFAULT_NUM_VECTOR_CORES
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(idx)
        val = int(props.get("num_vectorcore", 0) or 0)
        if val > 0:
            cores = val
    except Exception:
        pass
    _CACHED_VECTOR_CORES[idx] = cores
    return cores


@triton.jit
def _kda_state_gather_ascend_kernel(
    state,
    output,
    indices,
    has_initial_state,
    stride_state_batch,
    stride_indices,
    stride_has_initial_state,
    ROW_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_DIVISIBLE: tl.constexpr,
):
    row = tl.program_id(1)
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    has_state = tl.load(has_initial_state + row * stride_has_initial_state) != 0
    out_ptr = output + row.to(tl.int64) * ROW_SIZE + offsets

    if IS_DIVISIBLE:
        if has_state:
            src_idx = tl.load(indices + row * stride_indices).to(tl.int64)
            vals = tl.load(state + src_idx * stride_state_batch + offsets)
            tl.store(out_ptr, vals)
        else:
            zeros = tl.zeros((BLOCK_SIZE,), dtype=output.dtype.element_ty)
            tl.store(out_ptr, zeros)
    else:
        mask = offsets < ROW_SIZE
        if has_state:
            src_idx = tl.load(indices + row * stride_indices).to(tl.int64)
            vals = tl.load(
                state + src_idx * stride_state_batch + offsets, mask=mask, other=0
            )
            tl.store(out_ptr, vals, mask=mask)
        else:
            zeros = tl.zeros((BLOCK_SIZE,), dtype=output.dtype.element_ty)
            tl.store(out_ptr, zeros, mask=mask)


def gather_kda_state(
    state: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
) -> torch.Tensor:
    """Gather selected recurrent-state rows into ``[B, *S]``, zeroing fresh rows.

    Args:
        state: ``[N, *S]`` recurrent-state pool with contiguous individual rows.
        indices: ``[B]`` 1-D slot indices (``int32`` or ``int64``), strided OK.
        has_initial_state: ``[B]`` 1-D flag (``bool``, ``int32``, or ``int64``).

    Returns:
        Contiguous ``[B, *S]`` tensor with the same dtype and device as ``state``.
    """
    logger.debug("GEMS_ASCEND GATHER_KDA_STATE")
    if state.ndim < 2:
        raise ValueError("state must have at least 2 dimensions [N, *S]")
    if indices.ndim != 1 or has_initial_state.ndim != 1:
        raise ValueError("indices and has_initial_state must be 1-D tensors")
    if indices.shape != has_initial_state.shape:
        raise ValueError("indices and has_initial_state must have the same shape")
    if indices.device != state.device or has_initial_state.device != state.device:
        raise ValueError("state, indices, and has_initial_state must share a device")

    num_rows = indices.numel()
    output = torch.empty(
        (num_rows, *state.shape[1:]), dtype=state.dtype, device=state.device
    )
    row_elements = math.prod(state.shape[1:])
    if num_rows == 0 or row_elements == 0:
        return output
    if not state[0].is_contiguous():
        raise NotImplementedError("gather_kda_state requires contiguous state rows")

    elem_size = state.element_size()
    row_bytes = row_elements * elem_size
    total_bytes = num_rows * row_bytes
    num_cores = _get_num_vector_cores(state.device)
    if (
        row_bytes >= _TILE_BYTES_SINGLE_WAVE
        and total_bytes <= num_cores * _TILE_BYTES_SINGLE_WAVE
    ):
        block_bytes = _TILE_BYTES_SINGLE_WAVE
    else:
        block_bytes = _TILE_BYTES_MEDIUM

    max_elems = max(1, block_bytes // elem_size)
    max_pow2 = 1 << (max_elems.bit_length() - 1)
    block_size = min(triton.next_power_of_2(row_elements), max_pow2)
    grid = (triton.cdiv(row_elements, block_size), num_rows)

    _kda_state_gather_ascend_kernel[grid](
        state,
        output,
        indices,
        has_initial_state,
        state.stride(0),
        indices.stride(0),
        has_initial_state.stride(0),
        ROW_SIZE=row_elements,
        BLOCK_SIZE=block_size,
        IS_DIVISIBLE=(row_elements % block_size == 0),
    )
    return output
