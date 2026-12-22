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

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils.triton_version_utils import has_tle_range_reorder

_HAS_REORDER_LOOP_LOADS = has_tle_range_reorder(3, 6, 0)
_USE_TLE_RANGE = runtime.device.vendor_name == "thead" and _HAS_REORDER_LOOP_LOADS
if _HAS_REORDER_LOOP_LOADS:
    import triton.experimental.tle.language as tle
else:
    tle = None

logger = logging.getLogger(__name__)


@triton.jit
def _rwkv_mm_sparsity_step(
    k_ptr,
    v_ptr,
    i,
    col_idx,
    col_mask,
    v_cols: tl.constexpr,
    blk_size: tl.constexpr,
    k_size: tl.constexpr,
    acc,
):
    k_offset = i * blk_size + tl.arange(0, blk_size)
    k_mask = k_offset < k_size
    k = tl.load(k_ptr + k_offset, mask=k_mask, other=0.0)
    k_nonzero_mask = k != 0

    v_ptr_block = v_ptr + k_offset[:, None] * v_cols + col_idx[None, :]
    v = tl.load(
        v_ptr_block,
        mask=k_mask[:, None] & col_mask[None, :] & k_nonzero_mask[:, None],
        other=0.0,
    )
    return acc + tl.sum(k[:, None].to(tl.float32) * v.to(tl.float32), axis=0)


@triton.jit
def rwkv_mm_sparsity_kernel(
    k_ptr,
    v_ptr,
    output_ptr,
    v_cols: tl.constexpr,
    blk_size: tl.constexpr,
    k_size: tl.constexpr,
    block_size: tl.constexpr,
    TLE_RANGE: tl.constexpr,
    LOOP_UNROLL: tl.constexpr,
    REORDER: tl.constexpr,
):
    pid = tl.program_id(0)
    col_idx = pid * block_size + tl.arange(0, block_size)
    col_mask = col_idx < v_cols

    acc = tl.zeros((block_size,), dtype=tl.float32)

    num_tiles = tl.cdiv(k_size, blk_size)
    if TLE_RANGE:
        for i in tle.range(
            0,
            num_tiles,
            loop_unroll_factor=LOOP_UNROLL,
            reorder=REORDER,
        ):
            acc = _rwkv_mm_sparsity_step(
                k_ptr,
                v_ptr,
                i,
                col_idx,
                col_mask,
                v_cols,
                blk_size,
                k_size,
                acc,
            )
    else:
        for i in range(0, num_tiles):
            acc = _rwkv_mm_sparsity_step(
                k_ptr,
                v_ptr,
                i,
                col_idx,
                col_mask,
                v_cols,
                blk_size,
                k_size,
                acc,
            )

    out_ptr = output_ptr + col_idx
    tl.store(out_ptr, acc, mask=col_mask)


def _select_loop_config(k_size):
    if _USE_TLE_RANGE and k_size >= 4096:
        return 6, 1
    return 1, 0


def rwkv_mm_sparsity(k: torch.Tensor, v: torch.Tensor):
    logger.debug("GEMS RWKV MM SPARSITY")
    assert k.dim() == 1 and v.dim() == 2
    assert k.size(0) == v.size(0)

    v_cols = v.size(1)
    output = torch.empty(v_cols, device=k.device, dtype=k.dtype)

    blk_size = triton.next_power_of_2(512)
    block_size = triton.next_power_of_2(16)
    k_size = triton.next_power_of_2(k.size(0))
    grid = (triton.cdiv(v_cols, block_size),)
    loop_unroll, reorder = _select_loop_config(k_size)
    use_tle_range = _USE_TLE_RANGE and reorder > 0

    rwkv_mm_sparsity_kernel[grid](
        k,
        v,
        output,
        v_cols,
        blk_size,
        k_size,
        block_size,
        TLE_RANGE=use_tle_range,
        LOOP_UNROLL=loop_unroll,
        REORDER=reorder,
    )
    return output
