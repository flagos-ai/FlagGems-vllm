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

import os
from contextlib import contextmanager
from threading import RLock

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.silu_and_mul_with_clamp import (
    SiluAndMulWithClamp as _GenericSiluAndMulWithClamp,
)
from flaggems_vllm.ops.silu_and_mul_with_clamp import (
    _normalize_limit,
    _overlaps,
    _packed_row_shape,
)
from flaggems_vllm.ops.silu_and_mul_with_clamp import (
    silu_and_mul_with_clamp as _generic_silu_and_mul_with_clamp,
)
from flaggems_vllm.ops.silu_and_mul_with_clamp import (
    silu_and_mul_with_clamp_out as _generic_silu_and_mul_with_clamp_out,
)

_LAUNCH_LOCK = RLock()


@triton.jit
def _silu_clamp_packed_kernel(
    X,
    Y,
    Out,
    limit,
    rows,
    D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    EVEN: tl.constexpr,
):
    # Keep rows and columns separate so Ascend can issue strided block copies.
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, D)
    src = row[:, None] * (2 * D) + col[None, :]
    dst = row[:, None] * D + col[None, :]
    if EVEN:
        x = tl.load(X + src).to(tl.float32)
        y = tl.load(Y + src).to(tl.float32)
    else:
        valid = row[:, None] < rows
        x = tl.load(X + src, mask=valid).to(tl.float32)
        y = tl.load(Y + src, mask=valid).to(tl.float32)
    gate = tl.minimum(x, limit, propagate_nan=tl.PropagateNan.ALL)
    up = tl.maximum(y, -limit, propagate_nan=tl.PropagateNan.ALL)
    up = tl.minimum(up, limit, propagate_nan=tl.PropagateNan.ALL)
    result = tl.fdiv(gate, 1.0 + tl.exp(-gate)) * up
    if EVEN:
        tl.store(Out + dst, result)
    else:
        tl.store(Out + dst, result, mask=valid)


def _packed_forward(x, y, limit, out=None):
    if (
        x.shape != y.shape
        or x.device != y.device
        or x.dtype != y.dtype
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not 0 < x.numel() <= 2**30
        or out is not None
        and (
            out.shape != x.shape
            or out.device != x.device
            or out.dtype != x.dtype
            or not out.is_contiguous()
        )
    ):
        return None
    shape = _packed_row_shape(x, y)
    if shape is None:
        return None
    rows, d = shape
    if not 32 <= d <= 2048 or d & (d - 1):
        return None
    limit = _normalize_limit(x, limit)
    if out is None:
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
    elif _overlaps(out, x) or _overlaps(out, y):
        raise NotImplementedError("out must not overlap x or y")
    # Use smaller tiles for decode and amortize block overhead for prefill.
    tile = 1024 if x.numel() <= 40960 else 4096
    block_rows = min(max(1, tile // d), triton.next_power_of_2(rows))
    with torch.npu.device(x.device):
        _silu_clamp_packed_kernel[(triton.cdiv(rows, block_rows),)](
            x, y, out, limit, rows, d, block_rows, rows % block_rows == 0
        )
    return out


@contextmanager
def _blockified():
    # This compiler option is process-wide; only SiLU scopes share this lock.
    with _LAUNCH_LOCK:
        previous = os.environ.get("TRITON_ALL_BLOCKS_PARALLEL")
        os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = "1"
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
            else:
                os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = previous


class _AscendSiluAndMulWithClamp(_GenericSiluAndMulWithClamp):
    @staticmethod
    def forward(ctx, x, y, limit):
        with _blockified():
            return _GenericSiluAndMulWithClamp.forward(ctx, x, y, limit)

    @staticmethod
    def backward(ctx, dgrad):
        with _blockified():
            return _GenericSiluAndMulWithClamp.backward(ctx, dgrad)


def silu_and_mul_with_clamp(x, y, limit):
    if torch.is_grad_enabled() and (x.requires_grad or y.requires_grad):
        return _AscendSiluAndMulWithClamp.apply(x, y, limit)
    with _blockified():
        result = _packed_forward(x, y, limit)
        if result is not None:
            return result
        return _generic_silu_and_mul_with_clamp(x, y, limit)


def silu_and_mul_with_clamp_out(x, y, out, limit):
    with _blockified():
        result = _packed_forward(x, y, limit, out)
        if result is not None:
            return result
        return _generic_silu_and_mul_with_clamp_out(x, y, out, limit)
