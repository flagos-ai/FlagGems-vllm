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
"""Muse-Spark MulTanhSoftCap activation in fp32."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner, tl_extra_shim

logger = logging.getLogger(__name__)
tanh = tl_extra_shim.tanh

_MAX_GRID_X = 65535


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("muse_spark_mul_tanh_soft_cap"),
    key=["total_items"],
    strategy=["log"],
    warmup=5,
    rep=20,
    cache_version="muse-spark-softcap-v1",
)
@triton.jit(do_not_specialize=["total_items", "multiplier", "soft_cap_temp"])
def _muse_spark_mul_tanh_soft_cap_kernel(
    out_ptr,
    input_ptr,
    total_items,
    multiplier,
    soft_cap_temp,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_items_i64 = total_items.to(tl.int64)
    num_tiles = (total_items_i64 + BLOCK_SIZE - 1) // BLOCK_SIZE
    # GCU caps grid.x at 65535, so tiles are grid-strided for large tensors.
    for tile_id in range(pid, num_tiles, num_progs):
        offsets = tile_id.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < total_items_i64
        x = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        y = soft_cap_temp * tanh((x * multiplier) / soft_cap_temp)
        tl.store(out_ptr + offsets, y, mask=mask)


def _float(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float")
    return float(value)


def muse_spark_mul_tanh_soft_cap(
    out: torch.Tensor,
    input: torch.Tensor,
    multiplier: float,
    soft_cap_temp: float,
) -> None:
    """Compute ``soft_cap_temp * tanh(input * multiplier / soft_cap_temp)``.

    Args:
        out: contiguous float32 output tensor on the active accelerator.
        input: contiguous float32, float16, or bfloat16 tensor with the same
            number of elements as ``out`` and the same device.
        multiplier: input scaling factor.
        soft_cap_temp: nonzero soft-cap temperature.

    Returns:
        None. ``out`` is modified in place.
    """
    logger.debug("GEMS_ENFLAME MUSE_SPARK_MUL_TANH_SOFT_CAP")
    if not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    if not isinstance(input, torch.Tensor):
        raise TypeError("input must be a torch.Tensor")
    multiplier = _float(multiplier, "multiplier")
    soft_cap_temp = _float(soft_cap_temp, "soft_cap_temp")
    if out.device.type == "meta":
        raise NotImplementedError(
            "muse_spark_mul_tanh_soft_cap requires materialized out"
        )
    if out.device.type == "cpu":
        raise NotImplementedError(
            "muse_spark_mul_tanh_soft_cap requires accelerator out"
        )
    if input.device.type == "meta":
        raise NotImplementedError(
            "muse_spark_mul_tanh_soft_cap requires materialized input"
        )
    if input.device.type == "cpu":
        raise NotImplementedError(
            "muse_spark_mul_tanh_soft_cap requires accelerator input"
        )
    if out.device != input.device:
        raise ValueError("input must be on the out device")
    if out.dtype != torch.float32:
        raise TypeError(f"out must be float32, got {out.dtype}")
    if input.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError(
            f"input must be float32, float16 or bfloat16, got {input.dtype}"
        )
    if not out.is_contiguous():
        raise ValueError("out must be contiguous")
    if not input.is_contiguous():
        raise ValueError("input must be contiguous")
    if out.numel() != input.numel():
        raise ValueError(
            "out and input must have the same number of elements, got "
            f"{out.numel()} and {input.numel()}"
        )
    out_start = out.data_ptr()
    out_end = out_start + out.numel() * out.element_size()
    input_start = input.data_ptr()
    input_end = input_start + input.numel() * input.element_size()
    overlaps = input_start < out_end and out_start < input_end
    same_region = out_start == input_start and out_end == input_end
    if overlaps and not same_region:
        raise ValueError("out and input must not partially overlap in memory")
    if soft_cap_temp == 0.0:
        raise ValueError("soft_cap_temp must be nonzero")
    total_items = input.numel()
    if total_items == 0:
        return

    with runtime.torch_device_fn.device(out.device):

        def grid(meta):
            return (min(triton.cdiv(total_items, meta["BLOCK_SIZE"]), _MAX_GRID_X),)

        _muse_spark_mul_tanh_soft_cap_kernel[grid](
            out,
            input,
            total_items,
            multiplier,
            soft_cap_temp,
        )


__all__ = ["muse_spark_mul_tanh_soft_cap"]
