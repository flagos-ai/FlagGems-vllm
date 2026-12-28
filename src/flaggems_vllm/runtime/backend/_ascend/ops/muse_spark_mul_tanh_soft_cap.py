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
"""Ascend Muse-Spark MulTanhSoftCap activation in fp32."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.muse_spark_mul_tanh_soft_cap import (
    _validate_muse_spark_mul_tanh_soft_cap,
)
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.utils import tl_extra_shim

logger = logging.getLogger(__name__)
tanh = tl_extra_shim.tanh

_BLOCK_SIZE_SMALL = 8192
_BLOCK_SIZE_LARGE = 16384
_LARGE_ITEMS_THRESHOLD = 2_000_000
_MAX_PROGRAMS = 65535
_VECTOR_CORES_CACHE = {}


def _get_vector_core_num(device) -> int:
    index = device.index
    if index is None:
        index = runtime.torch_device_fn.current_device()
    index = int(index)
    cached = _VECTOR_CORES_CACHE.get(index)
    if cached is not None:
        return cached
    try:
        _, cores = get_device_core_counts(torch.device(device.type, index))
    except RuntimeError:
        logger.warning(
            "muse_spark_mul_tanh_soft_cap: unable to query Ascend vector core "
            "count for device %s; falling back to %d programs",
            index,
            _MAX_PROGRAMS,
        )
        return 0
    _VECTOR_CORES_CACHE[index] = cores
    return cores


@triton.jit(do_not_specialize=["total_items", "multiplier", "soft_cap_temp"])
def _muse_spark_mul_tanh_soft_cap_ascend_kernel(
    out_ptr,
    input_ptr,
    total_items,
    multiplier,
    soft_cap_temp,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    total_items_i64 = total_items.to(tl.int64)
    num_tiles = (total_items_i64 + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tile in range(pid, num_tiles, num_programs):
        offsets = tile.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < total_items_i64
        x = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        y = soft_cap_temp * tanh((x * multiplier) / soft_cap_temp)
        tl.store(out_ptr + offsets, y, mask=mask)


def _select_block_size(total_items: int) -> int:
    if total_items >= _LARGE_ITEMS_THRESHOLD:
        return _BLOCK_SIZE_LARGE
    return _BLOCK_SIZE_SMALL


def muse_spark_mul_tanh_soft_cap(
    out: torch.Tensor,
    input: torch.Tensor,
    multiplier: float,
    soft_cap_temp: float,
) -> None:
    """Ascend implementation of ``muse_spark_mul_tanh_soft_cap``."""
    logger.debug("GEMS_ASCEND MUSE_SPARK_MUL_TANH_SOFT_CAP")
    multiplier, soft_cap_temp, total_items = _validate_muse_spark_mul_tanh_soft_cap(
        out, input, multiplier, soft_cap_temp
    )
    if total_items == 0:
        return

    block_size = _select_block_size(total_items)
    num_tiles = triton.cdiv(total_items, block_size)
    vector_cores = _get_vector_core_num(out.device)
    programs = min(num_tiles, vector_cores or _MAX_PROGRAMS, _MAX_PROGRAMS)

    with runtime.torch_device_fn.device(out.device):
        _muse_spark_mul_tanh_soft_cap_ascend_kernel[(programs,)](
            out,
            input,
            total_items,
            multiplier,
            soft_cap_temp,
            BLOCK_SIZE=block_size,
            num_warps=4,
            num_stages=1,
        )


__all__ = ["muse_spark_mul_tanh_soft_cap"]
