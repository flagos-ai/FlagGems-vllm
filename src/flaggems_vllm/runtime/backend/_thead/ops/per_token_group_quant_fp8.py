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
from typing import Optional, Tuple

import torch
import triton

from flaggems_vllm.ops.per_token_group_quant_fp8 import (
    HAS_TLE_RANGE_LOOP_VECTORIZE,
    _f32_to_fp8_e4m3fn,
    _per_token_group_quant_fp8_kernel,
    ngroups_per_program,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils.device_info import get_device_capability, get_sm_count

if torch_device_fn.is_available() and get_device_capability() >= (8, 0):
    SUPPORTED_FP8_DTYPE = torch.float8_e4m3fn
else:
    SUPPORTED_FP8_DTYPE = torch.float32


logger = logging.getLogger(__name__)


def per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    dtype: Optional[torch.dtype] = None,
    column_major_scales: bool = False,
    scale_ue8m0: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS PER TOKEN GROUP QUANT FP8")
    fp8_dtype = SUPPORTED_FP8_DTYPE if dtype is None else dtype
    assert x.shape[-1] % group_size == 0, (
        f"the last dimension of `x` {x.shape[-1]} must be divisible "
        f"by `group_size` {group_size}"
    )
    assert x.stride(-1) == 1, "`x` groups must be contiguous"
    # The kernel flattens the leading dims into rows addressed by one uniform
    # row stride; reject layouts that do not collapse that way instead of
    # silently reading wrong addresses.
    assert (
        x.dim() <= 2 or x.is_contiguous()
    ), "`x` with more than 2 dims must be contiguous"
    row_stride = x.stride(-2) if x.dim() >= 2 else 0

    finfo = torch.finfo(fp8_dtype)
    fp8_min = finfo.min
    fp8_max = finfo.max
    inv_fp8_max = 1.0 / fp8_max
    # When `fp8_max` is huge (e.g. the fp32 fallback), `inv_fp8_max` is a
    # subnormal fp32 and so is `y_s = _absmax * inv_fp8_max`; some backends
    # flush subnormal fp32 divisors to zero, which turns `y / y_s` into inf.
    subnormal_scale = inv_fp8_max < torch.finfo(torch.float32).tiny
    fast_cvt = fp8_dtype == torch.float8_e4m3fn

    x_q = torch.empty_like(x, device=x.device, dtype=fp8_dtype)
    x_q_kernel = x_q.view(torch.uint8) if fast_cvt else x_q
    num_groups = x.numel() // group_size
    groups_per_row = x.shape[-1] // group_size

    if column_major_scales:
        assert x.dim() == 2, "column_major_scales only supports a 2-dim `x`"
        shape = (groups_per_row,) + x.shape[:-1]
        x_s = torch.empty(shape, device=x.device, dtype=torch.float32).permute(-1, -2)
    else:
        shape = x.shape[:-1] + (groups_per_row,)
        x_s = torch.empty(shape, device=x.device, dtype=torch.float32)

    block = triton.next_power_of_2(group_size)
    ngroups = ngroups_per_program(
        num_groups,
        groups_per_row,
        group_size,
        get_sm_count(),
    )
    num_warps = min(max((ngroups * block) // 1024, 1), 4)
    grid = (num_groups // ngroups,)
    y_s_col_stride = x_s.stride(1) if column_major_scales else 0

    _per_token_group_quant_fp8_kernel[grid](
        x,
        x_q_kernel,
        x_s,
        row_stride,
        y_s_col_stride,
        eps,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        inv_fp8_max=inv_fp8_max,
        scale_ue8m0=scale_ue8m0,
        subnormal_scale=subnormal_scale,
        fast_cvt=fast_cvt,
        GROUP_SIZE=group_size,
        BLOCK=block,
        GROUPS_PER_ROW=groups_per_row,
        NGROUPS=ngroups,
        COLUMN_MAJOR=column_major_scales,
        USE_TLE_RANGE=HAS_TLE_RANGE_LOOP_VECTORIZE,
        USE_INV_SCALE=True,
        USE_INT64_OFFSETS=True,
        num_warps=num_warps,
        num_stages=1,
    )

    return x_q, x_s


__all__ = [
    "SUPPORTED_FP8_DTYPE",
    "per_token_group_quant_fp8",
    "_f32_to_fp8_e4m3fn",
]
