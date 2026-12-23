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

"""Masked FLA tiles with component bounds independent of pointer width."""

import triton
import triton.language as tl


@triton.jit
def make_masked_block_ptr(
    base,
    shape,
    strides,
    offsets,
    block_shape: tl.constexpr,
    order: tl.constexpr,
):
    # Pure affine INT32 pointers + single-sided upper-bound masks so EVAS
    # TritonToStructured lowers 2-D tile loads/stores to hardware 2-D
    # visa.line_copy DMA without generating unsupported vector INT64 selects.
    # FLA callers check tensor spans before launch. All block offsets are non-negative (`i_t * BT`, `i_k * BK`, etc.).
    tl.static_assert(len(block_shape) == 1 or len(block_shape) == 2)
    off0 = tl.full((), offsets[0], tl.int32)
    rows = off0 + tl.arange(0, block_shape[0])
    valid_rows = rows < shape[0]
    row_base = base + off0 * strides[0]
    row_offsets = tl.arange(0, block_shape[0]) * strides[0]
    if len(block_shape) == 1:
        return row_base + row_offsets, valid_rows
    else:
        off1 = tl.full((), offsets[1], tl.int32)
        cols = off1 + tl.arange(0, block_shape[1])
        valid_cols = cols < shape[1]
        col_offsets = tl.arange(0, block_shape[1]) * strides[1]
        tile_base = row_base + off1 * strides[1]
        pointers = tile_base + row_offsets[:, None] + col_offsets[None, :]
        return pointers, valid_rows[:, None] & valid_cols[None, :]


@triton.jit
def load_masked_block(
    pointer, boundary_check: tl.constexpr, padding_option: tl.constexpr
):
    tl.static_assert(padding_option == "zero")
    return tl.load(pointer[0], mask=pointer[1], other=0)


@triton.jit
def store_masked_block(pointer, value, boundary_check: tl.constexpr):
    tl.store(pointer[0], value, mask=pointer[1])
