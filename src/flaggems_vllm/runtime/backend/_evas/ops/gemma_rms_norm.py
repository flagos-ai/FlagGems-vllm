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

"""EVAS LPU implementation of ``gemma_rms_norm`` (zero-centered weight: 1 + w)."""

import logging
import math

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry
from flag_gems.runtime.backend._evas.utils.readonly_data import (
    prepare_shared_readonly,
    preserve_readonly_contiguous,
)

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_SINGLE_PASS_MAX_N = 16384
_LOOP_TILE_N = 1024


@libentry()
@triton.jit(do_not_specialize=["M", "N", "eps"])
def _evas_gemma_rms_norm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    row_base = row * N
    x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rrms = 1.0 / tl.sqrt(var + eps)
    y = x * rrms * (1.0 + w)
    tl.store(out_ptr + row_base + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


@libentry()
@triton.jit(do_not_specialize=["M", "N", "eps"])
def _evas_gemma_rms_norm_loop_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    eps,
    TILE_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    row_base = row * N
    acc = tl.zeros((TILE_N,), dtype=tl.float32)
    num_steps = tl.cdiv(N, TILE_N)
    for step in range(0, num_steps):
        cols = step * TILE_N + tl.arange(0, TILE_N)
        mask = cols < N
        x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        acc += x * x
    var = tl.sum(acc, axis=0) / N
    rrms = 1.0 / tl.sqrt(var + eps)

    for step in range(0, num_steps):
        cols = step * TILE_N + tl.arange(0, TILE_N)
        mask = cols < N
        x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * rrms * (1.0 + w)
        tl.store(out_ptr + row_base + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def gemma_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute Gemma/Qwen3.5 RMSNorm: ``x * rsqrt(mean(x^2) + eps) * (1 + w)``."""
    logger.debug("GEMS_EVAS GEMMA_RMS_NORM")
    if x.ndim == 0:
        raise ValueError("gemma_rms_norm expects an input with at least one dimension")
    orig_shape = x.shape
    N = orig_shape[-1]
    if w.ndim != 1 or w.shape[0] != N:
        raise ValueError(f"weight must have shape ({N},), got {tuple(w.shape)}")
    if any(dim == 0 for dim in orig_shape):
        return torch.empty_like(x)

    x_in = x if x.is_contiguous() else x.contiguous()
    M = math.prod(orig_shape[:-1])
    out = torch.empty_like(x_in)

    with torch_device_fn.device(x_in.device):
        if N <= _SINGLE_PASS_MAX_N:
            w_in = preserve_readonly_contiguous(w)
            if not w_in.is_contiguous():
                w_in = w_in.contiguous()
            block_n = max(16, triton.next_power_of_2(N))
            _evas_gemma_rms_norm_kernel[(M,)](
                x_in,
                w_in,
                out,
                M,
                N,
                eps,
                BLOCK_N=block_n,
                num_warps=1,
                num_stages=1,
            )
        else:
            w_in = prepare_shared_readonly(w, name="weight")
            if not w_in.is_contiguous():
                w_in = w_in.contiguous()
            _evas_gemma_rms_norm_loop_kernel[(M,)](
                x_in,
                w_in,
                out,
                M,
                N,
                eps,
                TILE_N=_LOOP_TILE_N,
                num_warps=1,
                num_stages=1,
            )
    return out.view(orig_shape)
