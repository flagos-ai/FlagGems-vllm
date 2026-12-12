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

"""Block-scaled FP8 GEMM shared by MUSA output projections and einsum."""

import triton
import triton.language as tl


@triton.jit
def _o_proj_bmm_kernel(
    x_ptr,
    xs_ptr,
    y_ptr,
    ys_ptr,
    z_ptr,
    num_tokens,
    x_stride_b,
    x_stride_m,
    x_stride_k,
    xs_stride_b,
    xs_stride_m,
    xs_stride_k,
    y_stride_b,
    y_stride_n,
    y_stride_k,
    ys_stride_b,
    ys_stride_n,
    ys_stride_k,
    z_stride_b,
    z_stride_m,
    z_stride_n,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """``z[g, m, n] = x[g, m, :] @ y[g, n, :]^T`` with 128x128 block scales.

    One program computes a ``BLOCK_M x BLOCK_N`` tile of one group; the tile
    walk covers ``GROUP_M`` m-tiles before moving on so consecutive programs
    reuse the weight tile in L2. ``BLOCK_N`` divides 128, so each tile
    uses a single weight scale per K block.
    """
    pid = tl.program_id(0)
    group = tl.program_id(1).to(tl.int64)

    num_m = tl.cdiv(num_tokens, BLOCK_M)
    num_n: tl.constexpr = N // BLOCK_N
    tiles_per_group: tl.constexpr = GROUP_M * num_n
    group_id = pid // tiles_per_group
    first_m = group_id * GROUP_M
    rows_in_group = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % rows_in_group)
    pid_n = (pid % tiles_per_group) // rows_in_group

    # Interleaved activations can exceed 2**31 elements before the last
    # row. Widen the tile origins before multiplying offsets by strides.
    offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < num_tokens

    x_base = x_ptr + group * x_stride_b + offs_m[:, None] * x_stride_m
    y_base = y_ptr + group * y_stride_b + offs_n[:, None] * y_stride_n
    ys_base = ys_ptr + group * ys_stride_b + (offs_n // BLOCK_K) * ys_stride_n

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_block in range(K // BLOCK_K):
        k_offs = k_block * BLOCK_K + offs_k
        x = tl.load(
            x_base + k_offs[None, :] * x_stride_k, mask=mask_m[:, None], other=0.0
        )
        y = tl.load(y_base + k_offs[None, :] * y_stride_k)
        product = tl.dot(x, tl.trans(y), out_dtype=tl.float32)
        row_scale = tl.load(
            xs_ptr + group * xs_stride_b + offs_m * xs_stride_m + k_block * xs_stride_k,
            mask=mask_m,
            other=0.0,
        )
        col_scale = tl.load(ys_base + k_block * ys_stride_k)
        acc += product * (row_scale[:, None] * col_scale[None, :])

    z_offs = (
        group * z_stride_b + offs_m[:, None] * z_stride_m + offs_n[None, :] * z_stride_n
    )
    tl.store(z_ptr + z_offs, acc, mask_m[:, None])


def _tile_config(num_tokens: int, n: int):
    """Per-shape tile chosen from S5000 sweeps of the decode/prefill points.
    Decode is weight-bandwidth bound: 64-wide n tiles (and 32-row m tiles) keep
    enough CTAs resident to cover the DRAM latency of the 34-68 MB weight
    stream. The 128-token bucket is the first one whose GEMM is tensor bound,
    so it keeps 64-wide tiles (more CTAs than 128) but eight warps. From 256
    up, 128-wide n tiles halve the activation re-reads; the prefill bucket
    moves to 128x128 with 16 warps, where one CTA per MP is the fastest.
    """
    if num_tokens <= 16:
        block_m, block_n, group_m, num_warps, num_stages = 16, 64, 1, 4, 3
    elif num_tokens <= 64:
        block_m, block_n, group_m, num_warps, num_stages = 32, 64, 8, 8, 2
    elif num_tokens <= 128:
        block_m, block_n, group_m, num_warps, num_stages = 64, 64, 8, 8, 2
    elif num_tokens <= 512:
        block_m, block_n, group_m, num_warps, num_stages = 64, 128, 8, 8, 2
    else:
        block_m, block_n, group_m, num_warps, num_stages = 128, 128, 8, 16, 2
    if n % block_n:
        block_n = 128
    return block_m, block_n, group_m, num_warps, num_stages
