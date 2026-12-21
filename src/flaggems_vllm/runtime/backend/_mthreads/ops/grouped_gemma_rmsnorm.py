# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-pass grouped Gemma RMSNorm for dense MUSA inputs."""

import logging
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["EPS"])
def _dense_grouped_gemma_rmsnorm_kernel(
    X,
    W,
    Y,
    EPS,
    GROUP_DIM: tl.constexpr,
    GROUPS: tl.constexpr,
    SHARED: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    offsets = pid * GROUP_DIM + cols
    w_offsets = cols if SHARED else (pid % GROUPS) * GROUP_DIM + cols
    mask = cols < GROUP_DIM
    values = tl.load(X + offsets, mask, other=0.0).to(tl.float32)
    weight = tl.load(W + w_offsets, mask, other=0.0)
    rrms = tl.rsqrt(tl.sum(values * values, axis=0) / GROUP_DIM + EPS)
    z = values * rrms
    tl.store(Y + offsets, tl.fma(z, weight.to(tl.float32), z), mask)


def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    """Keep each dense group in registers through normalization and affine."""
    logger.debug("GEMS_MTHREADS GROUPED_GEMMA_RMSNORM")
    # Loading Qwen4 during backend registration would re-enter this module.
    from flaggems_vllm.ops.qwen4.grouped_gemma_rmsnorm import (
        _validate_grouped_gemma_rmsnorm_inputs,
    )

    eps, num_groups = _validate_grouped_gemma_rmsnorm_inputs(x, weight, eps, num_groups)
    n, dim = x.shape
    group_dim = dim // num_groups
    block_size = triton.next_power_of_2(group_dim)
    # A single row is dense even with an unused padded row stride. Bound
    # every lane's offset, including the masked tail, before using int32.
    if (
        not x.is_contiguous()
        or block_size > 8192
        or x.numel() - group_dim + block_size > 2**31
    ):
        from flaggems_vllm.ops.qwen4.grouped_gemma_rmsnorm import (
            grouped_gemma_rmsnorm as _generic,
        )

        return _generic(x, weight, eps, num_groups)

    output = x.new_empty((n, dim))
    if not n:
        return output

    programs = n * num_groups
    # Wide reductions with little grid parallelism benefit from more warps.
    # For throughput-bound batches, keep more programs resident.
    num_warps = 16 if programs <= 128 and block_size > 4096 else 4
    device = runtime.torch_device_fn
    with (
        nullcontext()
        if device.current_device() == x.device.index
        else device.device(x.device.index)
    ):
        _dense_grouped_gemma_rmsnorm_kernel.run(
            x,
            weight,
            output,
            eps,
            group_dim,
            num_groups,
            weight.numel() == group_dim,
            block_size,
            grid=(programs,),
            warmup=False,
            num_warps=num_warps,
            num_stages=1,
        )
    return output
