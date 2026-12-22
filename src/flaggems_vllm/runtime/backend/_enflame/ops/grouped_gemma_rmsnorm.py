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

"""Enflame (GCU) implementation of grouped Gemma RMSNorm."""

import logging
import sys

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.qwen4.grouped_gemma_rmsnorm import (
    _validate_grouped_gemma_rmsnorm_inputs,
)
from flaggems_vllm.ops.qwen4.grouped_gemma_rmsnorm import (
    grouped_gemma_rmsnorm as _generic_grouped_gemma_rmsnorm,
)
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

_CONFIGS = (triton.Config({}, num_warps=4, num_stages=1),)
# Groups larger than 8192 elements are split across programs: the GCU compiler
# miscompiles multi-chunk load/reduce/store loops inside a single program.
_MAX_BLOCK_SIZE = 8192
_MAX_GRID_X = 65535


@libentry()
@libtuner(
    configs=_CONFIGS,
    key=["DIM", "NUM_GROUPS"],
    strategy=[repr, repr],
    warmup=5,
    rep=20,
    use_cuda_graph=False,
)
@triton.jit(do_not_specialize=["line_offset", "stride_x"])
def _grouped_gemma_rmsnorm_kernel(
    X,
    W,
    Y,
    line_offset,
    stride_x,
    DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    group_dim: tl.constexpr = DIM // NUM_GROUPS
    pid = tl.program_id(0).to(tl.int64)
    line = pid + line_offset
    row = line // NUM_GROUPS
    group = line % NUM_GROUPS
    group_offset = group * group_dim
    weight_offset = 0 if W_SHARED else group_offset
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < group_dim
    values = tl.load(
        X + row * stride_x + group_offset + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    weight = tl.load(W + weight_offset + offsets, mask=mask, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(values * values, axis=0) / group_dim + EPS)
    normalized = values * rrms
    # Preserve the native z + z * float(w) FMA, including w near -1.
    result = tl.fma(normalized, weight, normalized)
    tl.store(Y + row * DIM + group_offset + offsets, result, mask=mask)


@libentry()
@libtuner(
    configs=_CONFIGS,
    key=["DIM", "NUM_GROUPS"],
    strategy=[repr, repr],
    warmup=5,
    rep=20,
    use_cuda_graph=False,
)
@triton.jit(do_not_specialize=["line_offset", "stride_x"])
def _grouped_gemma_rmsnorm_partial_kernel(
    X,
    PARTIAL,
    line_offset,
    stride_x,
    DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
):
    group_dim: tl.constexpr = DIM // NUM_GROUPS
    pid = tl.program_id(0).to(tl.int64)
    chunk = pid % NUM_CHUNKS
    line = (pid // NUM_CHUNKS) + line_offset
    row = line // NUM_GROUPS
    group = line % NUM_GROUPS
    group_offset = group * group_dim
    offsets = tl.arange(0, BLOCK_SIZE)
    columns = chunk * BLOCK_SIZE + offsets
    mask = columns < group_dim
    values = tl.load(
        X + row * stride_x + group_offset + columns, mask=mask, other=0.0
    ).to(tl.float32)
    tl.store(PARTIAL + line * NUM_CHUNKS + chunk, tl.sum(values * values, axis=0))


@libentry()
@libtuner(
    configs=_CONFIGS,
    key=["DIM", "NUM_GROUPS"],
    strategy=[repr, repr],
    warmup=5,
    rep=20,
    use_cuda_graph=False,
)
@triton.jit(do_not_specialize=["line_offset", "stride_x"])
def _grouped_gemma_rmsnorm_apply_kernel(
    X,
    W,
    PARTIAL,
    Y,
    line_offset,
    stride_x,
    DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    NUM_CHUNKS_PAD: tl.constexpr,
):
    group_dim: tl.constexpr = DIM // NUM_GROUPS
    pid = tl.program_id(0).to(tl.int64)
    chunk = pid % NUM_CHUNKS
    line = (pid // NUM_CHUNKS) + line_offset
    row = line // NUM_GROUPS
    group = line % NUM_GROUPS
    group_offset = group * group_dim
    weight_offset = 0 if W_SHARED else group_offset
    chunk_offsets = tl.arange(0, NUM_CHUNKS_PAD)
    partial = tl.load(
        PARTIAL + line * NUM_CHUNKS + chunk_offsets,
        mask=chunk_offsets < NUM_CHUNKS,
        other=0.0,
    )
    sum_sq = tl.sum(partial, axis=0)
    rrms = tl.rsqrt(sum_sq / group_dim + EPS)
    offsets = tl.arange(0, BLOCK_SIZE)
    columns = chunk * BLOCK_SIZE + offsets
    mask = columns < group_dim
    values = tl.load(
        X + row * stride_x + group_offset + columns, mask=mask, other=0.0
    ).to(tl.float32)
    weight = tl.load(W + weight_offset + columns, mask=mask, other=0.0).to(tl.float32)
    normalized = values * rrms
    result = tl.fma(normalized, weight, normalized)
    tl.store(Y + row * DIM + group_offset + columns, result, mask=mask)


def _launch_grouped_gemma_rmsnorm(
    x,
    weight,
    output,
    eps,
    num_groups,
    group_dim,
    block_size,
    num_chunks,
):
    n, dim = x.shape
    row_stride = x.stride(0)
    w_shared = weight.numel() == group_dim
    total_lines = n * num_groups
    if num_chunks == 1:
        for line_base in range(0, total_lines, _MAX_GRID_X):
            count = min(_MAX_GRID_X, total_lines - line_base)
            _grouped_gemma_rmsnorm_kernel.run(
                X=x,
                W=weight,
                Y=output,
                line_offset=line_base,
                stride_x=row_stride,
                DIM=dim,
                NUM_GROUPS=num_groups,
                W_SHARED=w_shared,
                EPS=eps,
                BLOCK_SIZE=block_size,
                grid=(count,),
                warmup=False,
            )
        return
    partial = torch.empty(
        (total_lines * num_chunks,), dtype=torch.float32, device=x.device
    )
    chunks_pad = triton.next_power_of_2(num_chunks)
    lines_per_launch = max(1, _MAX_GRID_X // num_chunks)
    for line_base in range(0, total_lines, lines_per_launch):
        count = min(lines_per_launch, total_lines - line_base)
        grid = (count * num_chunks,)
        _grouped_gemma_rmsnorm_partial_kernel.run(
            X=x,
            PARTIAL=partial,
            line_offset=line_base,
            stride_x=row_stride,
            DIM=dim,
            NUM_GROUPS=num_groups,
            BLOCK_SIZE=block_size,
            NUM_CHUNKS=num_chunks,
            grid=grid,
            warmup=False,
        )
        _grouped_gemma_rmsnorm_apply_kernel.run(
            X=x,
            W=weight,
            PARTIAL=partial,
            Y=output,
            line_offset=line_base,
            stride_x=row_stride,
            DIM=dim,
            NUM_GROUPS=num_groups,
            W_SHARED=w_shared,
            EPS=eps,
            BLOCK_SIZE=block_size,
            NUM_CHUNKS=num_chunks,
            NUM_CHUNKS_PAD=chunks_pad,
            grid=grid,
            warmup=False,
        )


def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    """Normalize each group and apply Gemma's ``z + z * weight`` affine."""
    logger.debug("GEMS_ENFLAME GROUPED_GEMMA_RMSNORM")
    eps, num_groups = _validate_grouped_gemma_rmsnorm_inputs(x, weight, eps, num_groups)
    n, dim = x.shape
    output = x.new_empty((n, dim))
    if n == 0:
        return output
    group_dim = dim // num_groups
    block_size = min(triton.next_power_of_2(group_dim), _MAX_BLOCK_SIZE)
    num_chunks = triton.cdiv(group_dim, block_size)
    if runtime.torch_device_fn.current_device() == x.device.index:
        _launch_grouped_gemma_rmsnorm(
            x, weight, output, eps, num_groups, group_dim, block_size, num_chunks
        )
    else:
        with runtime.torch_device_fn.device(x.device.index):
            _launch_grouped_gemma_rmsnorm(
                x, weight, output, eps, num_groups, group_dim, block_size, num_chunks
            )
    return output


def _install():
    for module_name in (
        "flaggems_vllm.ops.qwen4.grouped_gemma_rmsnorm",
        "flaggems_vllm.ops.qwen4",
        "flaggems_vllm.ops",
    ):
        mod = sys.modules.get(module_name)
        if mod is None:
            continue
        current = getattr(mod, "grouped_gemma_rmsnorm", None)
        if current is _generic_grouped_gemma_rmsnorm:
            mod.grouped_gemma_rmsnorm = grouped_gemma_rmsnorm


try:
    _install()
except Exception:
    pass
