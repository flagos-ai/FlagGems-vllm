# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Single-launch kernels for dense BF16 down projections on Hopper."""

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from flaggems_vllm.ops.qwen4.hc_down_silu import (
    _hc_down_silu_epilogue,
    _hc_down_silu_gemv,
)


@triton.jit
def _row_pair_gemv(
    X,
    W,
    O,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.program_id(1)
    offsets = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_K), 0, tl.float32)
    # Share each contiguous weight vector between short decode rows.
    for block in tl.static_range((K + BLOCK_K - 1) // BLOCK_K):
        k = block * BLOCK_K + offsets
        x = tl.load(
            X + rows[:, None] * K + k[None, :],
            (rows[:, None] < M) & (k[None, :] < K),
            other=0,
        ).to(tl.float32)
        w = tl.load(W + col * K + k, k < K, other=0).to(tl.float32)
        acc += x * w[None, :]
    value = _hc_down_silu_epilogue(tl.sum(acc, 1), col, RANK, HC)
    tl.store(O + rows * N + col, value, rows < M)


@triton.jit
def _batched_dot(
    X,
    W,
    O,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUPS: tl.constexpr,
):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    # The short projection has just 324 live columns. Eight-column MMA tiles
    # give each token block 41 independent CTAs.
    cols = tl.program_id(1) * 8 + tl.arange(0, 8)
    offsets = tl.arange(0, GROUPS)[:, None] * BLOCK_K + tl.arange(0, BLOCK_K)[None, :]
    # Each batch computes a disjoint part of the dot product. Its reduction
    # stays in the CTA, so there is no global workspace or second dispatch.
    acc = tl.full((GROUPS, 16, 8), 0, tl.float32)
    for block in range(tl.cdiv(K, GROUPS * BLOCK_K)):
        k = block * (GROUPS * BLOCK_K) + offsets
        x = tl.load(
            X + rows[None, :, None] * K + k[:, None, :],
            (rows[None, :, None] < M) & (k[:, None, :] < K),
            other=0,
        )
        w = tl.load(
            W + cols[None, :, None] * K + k[:, None, :],
            (cols[None, :, None] < RANK + HC) & (k[:, None, :] < K),
            other=0,
        )
        acc = tl.dot(x, tl.permute(w, (0, 2, 1)), acc)
    value = _hc_down_silu_epilogue(tl.sum(acc, 0), cols[None, :], RANK, HC)
    tl.store(
        O + rows[:, None] * N + cols[None, :],
        value,
        (rows[:, None] < M) & (cols[None, :] < RANK + HC),
    )


def make_dense_launcher(device, m, k, n, rank, hc):
    # The caller guarantees aligned BF16 pointers and dense row strides.
    # Only the device, shape and scalars specialize this kernel. The returned
    # Triton launcher resolves the current stream anew on every invocation.
    if k <= 4096:
        kernel = _hc_down_silu_gemv.jit_function
        shape = (m, k, n, rank, hc, k, k, 1)
        params = (shape, 1, 1024)
        grid = (m, rank + hc, 1)
        warps, stages = 4, 1
    elif m <= 7:
        kernel = _row_pair_gemv
        block_m, block_k, warps = (1, 4096, 8) if m == 1 else (2, 2048, 4)
        params = (m, k, n, rank, hc, block_m, block_k)
        grid = (triton.cdiv(m, block_m), rank + hc, 1)
        stages = 1
    else:
        kernel = _batched_dot
        params = (m, k, n, rank, hc, 256, 8)
        grid = (triton.cdiv(m, 16), triton.cdiv(rank + hc, 8), 1)
        warps, stages = 8, 2
    bf16 = torch.bfloat16
    compiled = kernel.warmup(
        bf16, bf16, bf16, *params, grid=grid, num_warps=warps, num_stages=stages
    )
    run = compiled[grid]
    get_stream = driver.active.get_current_stream

    def launch(x, weight, output):
        run(x, weight, output, *params, stream=get_stream(device))

    return launch
