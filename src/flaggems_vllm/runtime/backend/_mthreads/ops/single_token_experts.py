# SPDX-License-Identifier: Apache-2.0
"""Single-token, four-route BF16 experts on MTT S5000."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn


@triton.jit
def _route_gemv(
    X,
    W,
    Ids,
    Score,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    FIRST: tl.constexpr,
    B: tl.constexpr,
    D: tl.constexpr,
):
    route = tl.program_id(1)
    expert = tl.load(Ids + route)
    valid = (expert >= 0) & (expert < 64)
    expert = tl.where(valid, expert, 0)
    rows = tl.program_id(0) * B + tl.arange(0, B)
    k = tl.arange(0, D)
    if FIRST:
        base = W + (expert * 2 * N + rows[:, None]) * K + k[None, :]
    else:
        base = W + (expert * N + rows[:, None]) * K + k[None, :]
        X = X + route * K
    acc = tl.zeros((B, D), tl.float32)
    if FIRST:
        up = tl.zeros((B, D), tl.float32)
    for z in range(0, K // D):
        x = tl.load(X + z * D + k).to(tl.float32)
        acc += tl.load(base + z * D).to(tl.float32) * x[None, :]
        if FIRST:
            up += tl.load(base + N * K + z * D).to(tl.float32) * x[None, :]
    value = tl.sum(acc, 1)
    if FIRST:
        value = value * tl.sigmoid(value) * tl.sum(up, 1)
    else:
        value *= tl.load(Score + route)
    tl.store(Y + route * N + rows, tl.where(valid, value, 0.0))


@triton.jit
def _sum_four(X, Y, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.load(X + i).to(tl.float32)
    for route in tl.static_range(1, 4):
        acc += tl.load(X + route * 3584 + i).to(tl.float32)
    tl.store(Y + i, acc)


def supports_single_token(x, w1, w2, weights, ids):
    return (
        x.shape == (1, 3584)
        and x.device.type == "musa"
        and w1.shape == (64, 1024, 3584)
        and w2.shape == (64, 3584, 512)
        and weights.shape == ids.shape == (1, 4)
        and ids.dtype == torch.int32
        and weights.dtype == torch.float32
        and x.dtype == w1.dtype == w2.dtype == torch.bfloat16
        and all(
            t.is_contiguous() and t.device == x.device
            for t in (x, w1, w2, weights, ids)
        )
        and "S5000"
        in torch_device_fn.get_device_name(x.device.index)
        .upper()
        .replace("_", " ")
        .split()
    )


def single_token_experts(x, w1, w2, weights, ids):
    # One program per four output channels and route. Read the expert IDs
    # on device so replay can change the selected experts without recapture.
    with torch_device_fn.device(x.device):
        act = x.new_empty((4, 512))
        partial = x.new_empty((4, 3584))
        out = torch.empty_like(x)
        _route_gemv[(128, 4)](
            x, w1, ids, weights, act, 512, 3584, True, 4, 128, num_warps=2, num_stages=1
        )
        _route_gemv[(896, 4)](
            act,
            w2,
            ids,
            weights,
            partial,
            3584,
            512,
            False,
            4,
            128,
            num_warps=2,
            num_stages=1,
        )
        _sum_four[(14,)](partial, out, 256, num_warps=2)
        return out
