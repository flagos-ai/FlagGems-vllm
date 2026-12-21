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

"""Inference-only BF16 weighted HC reduction."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("hc_collapse"),
    key=["SHAPE"],
    strategy=str,
    warmup=5,
    rep=20,
    use_cuda_graph=False,
)
@triton.jit
def _hc_collapse_kernel(X, P, Y, SHAPE: tl.constexpr, BLOCK_H: tl.constexpr):
    HC: tl.constexpr = SHAPE[1]
    H: tl.constexpr = SHAPE[2]
    ST: tl.constexpr = SHAPE[3]
    SC: tl.constexpr = SHAPE[4]
    SH: tl.constexpr = SHAPE[5]
    PT: tl.constexpr = SHAPE[6]
    PC: tl.constexpr = SHAPE[7]
    TILES: tl.constexpr = triton.cdiv(H, BLOCK_H)

    job = tl.program_id(0).to(tl.int64)
    row = job // TILES
    col = (job % TILES) * BLOCK_H + tl.arange(0, BLOCK_H)
    valid = col < H
    acc = tl.full((BLOCK_H,), 0, tl.float32)
    for channel in tl.range(HC, loop_unroll_factor=4):
        c = channel.to(tl.int64)
        weight = tl.load(P + row * PT + c * PC)
        offsets = row * ST + c * SC + col * SH
        values = tl.load(X + offsets, valid, other=0).to(tl.float32)
        acc += weight * values
    tl.store(Y + row * H + col, acc, valid)


@triton.jit
def _hc_collapse_tiled_kernel(
    X,
    P,
    Y,
    T: tl.constexpr,
    HC: tl.constexpr,
    H: tl.constexpr,
    ST: tl.constexpr,
    SC: tl.constexpr,
    SH: tl.constexpr,
    PT: tl.constexpr,
    PC: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    valid = (rows[:, None] < T) & (cols[None, :] < H)
    acc = tl.full((BLOCK_T, BLOCK_H), 0, tl.float32)
    for channel in tl.range(HC, loop_unroll_factor=4):
        w = tl.load(P + rows * PT + channel * PC, rows < T, other=0)
        x = tl.load(
            X + rows[:, None] * ST + channel * SC + cols[None, :] * SH,
            valid,
            other=0,
        ).to(tl.float32)
        acc += w[:, None] * x
    tl.store(Y + rows[:, None] * H + cols[None, :], acc, valid)


def _launch_tiled(x, pre_mix, out, block_t, block_h, warps):
    t, hc, h = x.shape
    _hc_collapse_tiled_kernel[(triton.cdiv(t, block_t), triton.cdiv(h, block_h))](
        x,
        pre_mix,
        out,
        t,
        hc,
        h,
        *x.stride(),
        *pre_mix.stride(),
        block_t,
        block_h,
        num_warps=warps,
        enable_fp_fusion=False,
    )


def validate_inputs(x, pre_mix):
    if x.ndim != 3 or pre_mix.ndim != 2:
        raise ValueError("expected X[T,HC,H] and pre_mix[T,HC]")
    if tuple(pre_mix.shape) != tuple(x.shape[:2]):
        raise ValueError("pre_mix shape must equal X.shape[:2]")
    if x.dtype != torch.bfloat16 or pre_mix.dtype != torch.float32:
        raise NotImplementedError("supported dtypes: X BF16, pre_mix FP32")
    if x.device != pre_mix.device:
        raise ValueError("X and pre_mix must share a device")
    if x.layout != torch.strided or pre_mix.layout != torch.strided:
        raise NotImplementedError("only strided tensors are supported")
    if any(s < 0 for s in (*x.stride(), *pre_mix.stride())):
        raise NotImplementedError("negative strides are unsupported")
    if x.requires_grad or pre_mix.requires_grad:
        raise NotImplementedError("hc_collapse is inference-only")


def hc_collapse(x, pre_mix):
    logger.debug("GEMS HC_COLLAPSE")
    if x.device.type == "npu":
        from flaggems_vllm.runtime.backend._ascend.ops.hc_collapse import (
            hc_collapse as ascend_hc_collapse,
        )

        return ascend_hc_collapse(x, pre_mix)

    if runtime.device.vendor_name == "metax":
        from flaggems_vllm.runtime.backend._metax.ops.hc_collapse import (
            hc_collapse as metax_hc_collapse,
        )

        return metax_hc_collapse(x, pre_mix)
    if runtime.device.vendor_name == "thead":
        from flaggems_vllm.runtime.backend._thead.ops.hc_collapse import (
            hc_collapse as thead_hc_collapse,
        )

        return thead_hc_collapse(x, pre_mix)
    if runtime.device.vendor_name == "hygon":
        from flaggems_vllm.runtime.backend._hygon.ops.hc_collapse import (
            hc_collapse as hygon_hc_collapse,
        )

        return hygon_hc_collapse(x, pre_mix)
    if runtime.device.vendor_name == "mthreads":
        from flaggems_vllm.runtime.backend._mthreads.ops.hc_collapse import (
            hc_collapse as mthreads_hc_collapse,
        )

        return mthreads_hc_collapse(x, pre_mix)
    validate_inputs(x, pre_mix)
    if x.device.type != "cuda" or runtime.device.vendor_name != "nvidia":
        raise NotImplementedError(
            "hc_collapse requires NVIDIA, Ascend, MetaX, T-Head, Hygon or MUSA tensors"
        )
    t, hc, h = x.shape
    if not t or not h:
        return x.new_empty((t, h))
    if not hc:
        return x.new_zeros((t, h))
    out = x.new_empty((t, h))
    with runtime.torch_device_fn.device(x.device):
        _hc_collapse_kernel[lambda meta: (t * triton.cdiv(h, meta["BLOCK_H"]),)](
            x,
            pre_mix,
            out,
            (t, hc, h, *x.stride(), *pre_mix.stride()),
            enable_fp_fusion=False,
        )
    return out
