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

"""Fused Triton scatter for KDA / Mamba recurrent state caches on Ascend NPU.

Matches vllm-ascend ``vllm_ascend/models/glm5next/ops/state_ops.py::scatter_states``
(backed by ``torch_npu.npu_scatter_nd_update_``):

    state[indices[r], e] = src[r, e]   (for 0 <= indices[r] < state.shape[0])

Preserves the trailing state layout ``state.shape[1:]`` without transposing,
supports padded ``state.stride(0)`` / ``src.stride(0)`` and non-zero storage
offsets as well as strided 1-D ``indices``, skips invalid/negative slot indices,
and updates ``state`` in place without copying the full pool.

Optimizations over ``torch_npu.npu_scatter_nd_update_`` on Ascend 910B:
- Direct vector-core persistent 1D scheduling with wave-aware 64 KiB / 32 KiB
  DMA bursts and ``multibuffer=True`` double buffering.
- Hoisted per-row index loads across contiguous tiles of the same row.
- Compile-time ``IS_DIVISIBLE`` specialization eliminating vector masks on
  aligned shapes while keeping full masked support for arbitrary shapes.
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
def _kda_state_scatter_ascend_kernel(
    state,
    indices,
    src,
    stride_state_batch,
    stride_indices,
    stride_src_batch,
    num_slots,
    num_rows,
    num_programs,
    ROW_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILES_PER_ROW: tl.constexpr,
    IS_DIVISIBLE: tl.constexpr,
):
    pid = tl.program_id(0)
    total_tiles = num_rows * TILES_PER_ROW
    base_tiles = total_tiles // num_programs
    rem = total_tiles % num_programs
    cur_tile = pid * base_tiles + tl.minimum(pid, rem)
    end_tile = cur_tile + base_tiles + (1 if pid < rem else 0)
    base_offs = tl.arange(0, BLOCK_SIZE)

    while cur_tile < end_tile:
        row = cur_tile // TILES_PER_ROW
        tile_in_row = cur_tile - row * TILES_PER_ROW
        row_end = tl.minimum(end_tile, (row + 1) * TILES_PER_ROW)
        n_tiles = row_end - cur_tile

        dst_idx = tl.load(indices + row * stride_indices).to(tl.int64)
        if (dst_idx >= 0) & (dst_idx < num_slots):
            src_row = src + row.to(tl.int64) * stride_src_batch
            dst_row = state + dst_idx * stride_state_batch
            for t in range(n_tiles):
                offs = (tile_in_row + t) * BLOCK_SIZE + base_offs
                if IS_DIVISIBLE:
                    vals = tl.load(src_row + offs).to(state.dtype.element_ty)
                    tl.store(dst_row + offs, vals)
                else:
                    mask = offs < ROW_SIZE
                    vals = tl.load(src_row + offs, mask=mask, other=0).to(
                        state.dtype.element_ty
                    )
                    tl.store(dst_row + offs, vals, mask=mask)
        cur_tile = row_end


def scatter_kda_state(
    state: torch.Tensor,
    indices: torch.Tensor,
    src: torch.Tensor,
) -> None:
    """Scatter ``[B, *S]`` rows in place into ``[N, *S]`` state pool.

    Args:
        state: ``[N, *S]`` recurrent-state pool with contiguous individual rows.
        indices: ``[B]`` 1-D unique destination slot indices (``int32``/``int64``).
        src: ``[B, *S]`` source states with contiguous individual rows.
    """
    logger.debug("GEMS_ASCEND SCATTER_KDA_STATE")
    if state.ndim < 2 or src.ndim != state.ndim:
        raise ValueError("state and src must have matching ndim >= 2")
    if indices.ndim != 1:
        raise ValueError("indices must be a 1-D tensor")
    num_rows = indices.numel()
    if src.shape != (num_rows, *state.shape[1:]):
        raise ValueError(
            f"src shape {tuple(src.shape)} incompatible with "
            f"state {tuple(state.shape)} and indices {tuple(indices.shape)}"
        )
    if indices.device != state.device or src.device != state.device:
        raise ValueError("state, indices, and src must share a device")
    if indices.dtype not in (torch.int32, torch.int64):
        raise NotImplementedError("indices must be int32 or int64")

    row_elements = math.prod(state.shape[1:])
    if num_rows == 0 or row_elements == 0:
        return
    if not state[0].is_contiguous() or not src[0].is_contiguous():
        raise NotImplementedError("scatter_kda_state requires contiguous rows")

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
    tiles_per_row = triton.cdiv(row_elements, block_size)
    num_programs = min(num_cores, num_rows * tiles_per_row)

    _kda_state_scatter_ascend_kernel[(num_programs,)](
        state,
        indices,
        src,
        state.stride(0),
        indices.stride(0),
        src.stride(0),
        state.shape[0],
        num_rows,
        num_programs,
        ROW_SIZE=row_elements,
        BLOCK_SIZE=block_size,
        TILES_PER_ROW=tiles_per_row,
        IS_DIVISIBLE=(row_elements % block_size == 0),
        multibuffer=True,
    )
