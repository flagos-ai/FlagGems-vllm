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
    # Dynamic make_block_ptr shapes introduce vector INT64 boundary compares
    # unsupported by the EVAS SDK. Compare the original component indices
    # before widening the address products, and mask every padded lane.
    tl.static_assert(len(block_shape) == 1 or len(block_shape) == 2)
    rows = offsets[0] + tl.arange(0, block_shape[0])
    valid_rows = (rows >= 0) & (rows < shape[0])
    safe_rows = tl.minimum(tl.maximum(rows, 0), tl.maximum(shape[0] - 1, 0))
    row_offsets = safe_rows.to(tl.int64) * strides[0]
    if len(block_shape) == 1:
        return base + row_offsets, valid_rows
    else:
        cols = offsets[1] + tl.arange(0, block_shape[1])
        valid_cols = (cols >= 0) & (cols < shape[1])
        safe_cols = tl.minimum(tl.maximum(cols, 0), tl.maximum(shape[1] - 1, 0))
        pointers = (
            base + row_offsets[:, None] + safe_cols.to(tl.int64)[None, :] * strides[1]
        )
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
