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

import logging

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

_NUM_SPC = 48


def _get_quant_configs():
    configs = runtime.get_tuned_config("per_token_quant_int8")
    if configs:
        return configs
    return [
        triton.Config(
            {
                "BLOCK_M": block_m,
                "VEC_SIZE": 8,
                "ROW_TILES": 1,
                "CONTIGUOUS_ROWS": False,
                "REDUCE_GROUP": 0,
                "QUANT_PARTS": 1,
            },
            num_warps=2,
            num_stages=1,
        )
        for block_m in (1, 2, 4, 8, 16)
    ]


def _prune_quant_configs(configs, named_args, **kwargs):
    M = named_args["M"]
    block_n = named_args["BLOCK_N"]
    pruned = []
    for config in configs:
        block_m = config.kwargs["BLOCK_M"]
        # Row-batch tiles above 64K lanes exceed the GCU DSM budget for the fp32 quant intermediates.
        if block_m * block_n > 65536:
            continue
        if block_m > 1 and block_m > M:
            continue
        pruned.append(config)
    return pruned


@libentry()
@libtuner(
    configs=_get_quant_configs(),
    key=["M", "N", "stride_xm", "stride_xn"],
    prune_configs_by={"early_config_prune": _prune_quant_configs},
    rep=20,
)
@triton.jit
def _per_token_quant_int8_kernel(
    x_ptr,
    xq_ptr,
    scale_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_xn: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    VEC_SIZE: tl.constexpr,
    ROW_TILES: tl.constexpr,
    CONTIGUOUS_ROWS: tl.constexpr,
    REDUCE_GROUP: tl.constexpr,
    QUANT_PARTS: tl.constexpr = 1,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    if BLOCK_M == 1:
        for row_block in range(pid, M, num_progs):
            row = row_block.to(tl.int64)
            cols = tl.max_contiguous(tl.arange(0, BLOCK_N), VEC_SIZE)
            if stride_xn == 1:
                col_offsets = cols
            else:
                col_offsets = cols.to(tl.int64) * stride_xn
            x_ptrs = x_ptr + row * stride_xm + col_offsets
            if N == BLOCK_N:
                x = tl.load(x_ptrs)
            else:
                x = tl.load(x_ptrs, mask=cols < N, other=0.0)
            if REDUCE_GROUP:
                local_max = tl.max(
                    tl.reshape(tl.abs(x), (BLOCK_N // REDUCE_GROUP, REDUCE_GROUP)),
                    axis=1,
                ).to(tl.float32)
                bits = local_max.to(tl.uint32, bitcast=True)
                bits = tl.where(bits > 0x7F800000, 0, bits)
                absmax = tl.max(bits, axis=0).to(tl.float32, bitcast=True)
            else:
                absmax = tl.max(tl.abs(x.to(tl.float32)), axis=0)
            absmax = tl.maximum(absmax, 1e-10)
            scale = absmax / 127.0
            inv = 127.0 / absmax
            if QUANT_PARTS > 1:
                cols = tl.program_id(1) * (BLOCK_N // QUANT_PARTS) + (
                    tl.max_contiguous(tl.arange(0, BLOCK_N // QUANT_PARTS), VEC_SIZE)
                )
                if stride_xn == 1:
                    col_offsets = cols
                else:
                    col_offsets = cols.to(tl.int64) * stride_xn
                x_ptrs = x_ptr + row * stride_xm + col_offsets
                if N == BLOCK_N:
                    x = tl.load(x_ptrs)
                else:
                    x = tl.load(x_ptrs, mask=cols < N, other=0.0)
            xq = libdevice.round(x.to(tl.float32) * inv).to(tl.int8)
            xq_ptrs = xq_ptr + row * N + cols
            if N == BLOCK_N:
                tl.store(xq_ptrs, xq)
            else:
                tl.store(xq_ptrs, xq, mask=cols < N)
            if QUANT_PARTS == 1:
                tl.store(scale_ptr + row, scale)
            elif tl.program_id(1) == 0:
                tl.store(scale_ptr + row, scale)
    else:
        num_blocks = (M + BLOCK_M - 1) // BLOCK_M
        for row_block in range(pid, num_blocks, num_progs):
            rows = row_block.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
            cols = tl.max_contiguous(tl.arange(0, BLOCK_N), VEC_SIZE)
            if stride_xn == 1:
                col_offsets = cols[None, :]
            else:
                col_offsets = cols[None, :].to(tl.int64) * stride_xn
            x_ptrs = x_ptr + rows[:, None] * stride_xm + col_offsets
            if N == BLOCK_N:
                if M % BLOCK_M == 0:
                    x = tl.load(x_ptrs)
                else:
                    x = tl.load(x_ptrs, mask=(rows < M)[:, None], other=0.0)
            else:
                cmask = (cols < N)[None, :]
                if M % BLOCK_M == 0:
                    x = tl.load(x_ptrs, mask=cmask, other=0.0)
                else:
                    x = tl.load(x_ptrs, mask=(rows < M)[:, None] & cmask, other=0.0)
            if BLOCK_N <= 128:
                x = x.to(tl.float32)
            if REDUCE_GROUP:
                local_max = tl.max(
                    tl.reshape(
                        tl.abs(x),
                        (BLOCK_M, BLOCK_N // REDUCE_GROUP, REDUCE_GROUP),
                    ),
                    axis=2,
                ).to(tl.float32)
                bits = local_max.to(tl.uint32, bitcast=True)
                bits = tl.where(bits > 0x7F800000, 0, bits)
                absmax = tl.max(bits, axis=1).to(tl.float32, bitcast=True)
            else:
                if x_ptr.dtype.element_ty == tl.float32:
                    absmax = tl.max(tl.abs(x), axis=1)
                else:
                    x_clean = tl.where(x != x, 0.0, x)
                    absmax = tl.max(tl.abs(x_clean), axis=1).to(tl.float32)
            absmax = tl.maximum(absmax, 1e-10)
            scale = absmax / 127.0
            inv = 127.0 / absmax[:, None]
            if QUANT_PARTS > 1:
                cols = tl.program_id(1) * (BLOCK_N // QUANT_PARTS) + (
                    tl.max_contiguous(tl.arange(0, BLOCK_N // QUANT_PARTS), VEC_SIZE)
                )
                if stride_xn == 1:
                    col_offsets = cols[None, :]
                else:
                    col_offsets = cols[None, :].to(tl.int64) * stride_xn
                x_ptrs = x_ptr + rows[:, None] * stride_xm + col_offsets
                if N == BLOCK_N:
                    if M % BLOCK_M == 0:
                        x = tl.load(x_ptrs)
                    else:
                        x = tl.load(x_ptrs, mask=(rows < M)[:, None], other=0.0)
                else:
                    cmask = (cols < N)[None, :]
                    if M % BLOCK_M == 0:
                        x = tl.load(x_ptrs, mask=cmask, other=0.0)
                    else:
                        x = tl.load(
                            x_ptrs,
                            mask=(rows < M)[:, None] & cmask,
                            other=0.0,
                        )
            xq = libdevice.round(x.to(tl.float32) * inv).to(tl.int8)
            xq_ptrs = xq_ptr + rows[:, None] * N + cols[None, :]
            if N == BLOCK_N:
                if M % BLOCK_M == 0:
                    tl.store(xq_ptrs, xq)
                else:
                    tl.store(xq_ptrs, xq, mask=(rows < M)[:, None])
            else:
                if M % BLOCK_M == 0:
                    tl.store(xq_ptrs, xq, mask=(cols < N)[None, :])
                else:
                    tl.store(
                        xq_ptrs,
                        xq,
                        mask=(rows < M)[:, None] & (cols < N)[None, :],
                    )
            if QUANT_PARTS == 1:
                if M % BLOCK_M == 0:
                    tl.store(scale_ptr + rows, scale)
                else:
                    tl.store(scale_ptr + rows, scale, mask=rows < M)
            elif tl.program_id(1) == 0:
                if M % BLOCK_M == 0:
                    tl.store(scale_ptr + rows, scale)
                else:
                    tl.store(scale_ptr + rows, scale, mask=rows < M)


def per_token_quant_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each last-dimension row with vLLM's symmetric INT8 semantics."""
    logger.debug("GEMS_ENFLAME PER TOKEN QUANT INT8")
    shape = x.shape
    if x.ndim > 2:
        x = x.view(-1, shape[-1])
    N = x.shape[-1]
    M = x.numel() // N
    xq = torch.empty(shape, device=x.device, dtype=torch.int8)
    scales = torch.empty(shape[:-1] + (1,), device=x.device, dtype=torch.float32)
    if M == 0:
        return xq, scales

    with torch_device_fn.device(x.device):
        grid = lambda meta: (
            min(triton.cdiv(M, meta["BLOCK_M"]), _NUM_SPC),
            meta["QUANT_PARTS"],
        )
        _per_token_quant_int8_kernel[grid](
            x,
            xq,
            scales,
            M,
            N,
            x.stride(-2),
            x.stride(-1),
            triton.next_power_of_2(N),
        )
    return xq, scales
