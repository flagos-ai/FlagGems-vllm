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


"""Split-preserving projection and squared norms for the MetaX mHC reader."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


# (rows, hidden, splits) -> (row tile, warps, stages, weight on the left).
# The reduction order within each split is fixed. Only vary the row layout.
_TILES = {
    (16, 7168, 16): (32, 4, 2, True),
    (272, 28672, 64): (32, 2, 1, False),
    (512, 28672, 16): (32, 4, 2, True),
    (528, 28672, 16): (64, 4, 2, True),
    (1024, 7168, 16): (64, 4, 1, False),
}


@triton.jit
def _mhc_prenorm_kernel(
    X,
    FN,
    OUT,
    SQUARES,
    rows,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TRANSPOSE: tl.constexpr,
):
    span: tl.constexpr = WIDTH // SPLITS
    tl.static_assert(WIDTH % SPLITS == 0 and span % 64 == 0)
    part = tl.program_id(1)
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.arange(0, 32)
    # Redirect padded rows and the last eight weight lanes to valid addresses.
    x_row = tl.where(row < rows, row, 0)
    w_row = tl.where(col < 24, col, 0)
    start = part * span + tl.arange(0, 64)
    if TRANSPOSE:
        acc = tl.zeros((32, BLOCK_M), tl.float32)
    else:
        acc = tl.zeros((BLOCK_M, 32), tl.float32)
    squares = tl.zeros((BLOCK_M, 64), tl.float32)
    for i in range(span // 64):
        k = start + i * 64
        x = tl.load(X + x_row[:, None] * WIDTH + k[None, :]).to(tl.float32)
        w = tl.load(FN + w_row[:, None] * WIDTH + k[None, :])
        squares += x * x
        if TRANSPOSE:
            acc = tl.dot(w, tl.trans(x), acc, input_precision="ieee")
        else:
            acc = tl.dot(x, tl.trans(w), acc, input_precision="ieee")
    if TRANSPOSE:
        result = tl.trans(acc)
    else:
        result = acc
    dst = part * rows + row
    tl.store(
        OUT + dst[:, None] * 24 + col[None, :],
        result,
        (row[:, None] < rows) & (col[None, :] < 24),
    )
    tl.store(SQUARES + dst, tl.sum(squares, axis=1), row < rows)


def _check_tensors(x, fn, out, sqrsum, num_split):
    tensors = (x, fn, out, sqrsum)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError("expected four tensors")
    if type(num_split) is not int or x.ndim != 2:
        raise ValueError("expected integer num_split and rank-two x")
    m, k = x.shape
    if m > 1024 or (k, num_split) not in ((7168, 16), (28672, 16), (28672, 64)):
        raise NotImplementedError("unsupported mHC dimensions or split count")
    if (
        fn.shape != (24, k)
        or out.shape != (num_split, m, 24)
        or sqrsum.shape != (num_split, m)
    ):
        raise ValueError("invalid weight or split output shapes")
    if x.dtype != torch.bfloat16 or any(t.dtype != torch.float32 for t in tensors[1:]):
        raise TypeError("expected BF16 x and FP32 fn, out and sqrsum")
    if not x.is_cuda or any(t.device != x.device for t in tensors):
        raise ValueError("all tensors must be on the same accelerator")
    if any(
        t.layout != torch.strided
        or not t.is_contiguous()
        or t.is_neg()
        or t.requires_grad
        for t in tensors
    ):
        raise NotImplementedError(
            "expected contiguous inference tensors without lazy negation"
        )
    if m:
        # Compare byte intervals so disjoint views of one workspace are allowed.
        ranges = [
            (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in tensors
        ]
        for i in (2, 3):
            lo, hi = ranges[i]
            if any(lo < end and start < hi for start, end in ranges[:i]):
                raise ValueError("mHC outputs must not overlap any other argument")
    return m, k


def mhc_prenorm_gemm(x, fn, out, sqrsum, num_split):
    """Write 24 FP32 projections and one squared norm per row and K split.

    The MetaX vLLM pre-norm reader consumes the individual split results.
    For x [M,K] in BF16 and fn [24,K] in FP32, write out [S,M,24]
    and sqrsum [S,M] in FP32, with no final reduction. Return None.
    Supports M in [0,1024], K=7168 with S=16 and K=28672 with S=16 or
    64. Inputs and non-overlapping outputs must be contiguous on one
    MetaX device. This inference-only API accumulates in IEEE FP32.
    """
    logger.debug("GEMS MHC_PRENORM_GEMM")
    if runtime.device.vendor_name != "metax":
        raise NotImplementedError("mhc_prenorm_gemm requires MetaX")
    m, k = _check_tensors(x, fn, out, sqrsum, num_split)
    if not m:
        return
    block, warps, stages, transpose = _TILES.get(
        (m, k, num_split), (32 if m < 64 else 64, 4, 2, False)
    )
    with torch_device_fn.device(x.device):
        _mhc_prenorm_kernel[(triton.cdiv(m, block), num_split)](
            x,
            fn,
            out,
            sqrsum,
            m,
            k,
            num_split,
            block,
            transpose,
            num_warps=warps,
            num_stages=stages,
        )
