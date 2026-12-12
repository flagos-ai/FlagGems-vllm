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

from functools import lru_cache
from typing import Optional, Sequence

import torch

_SUPPORTED_OUTPUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_HOPPER_BMM_BHR = None


@lru_cache(maxsize=16)
def _is_hopper_cuda_device(device: torch.device) -> bool:
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    return torch.cuda.get_device_capability(device)[0] == 9


def _get_hopper_bmm_bhr():
    global _HOPPER_BMM_BHR
    if _HOPPER_BMM_BHR is None:
        from flaggems_vllm.runtime.backend._nvidia.hopper.ops.w8a8_block_fp8_bmm import (
            _w8a8_block_fp8_bmm_bhr,
        )

        _HOPPER_BMM_BHR = _w8a8_block_fp8_bmm_bhr
    return _HOPPER_BMM_BHR


def fp8_einsum(
    equation: str,
    x: torch.Tensor,
    xs: torch.Tensor,
    y: torch.Tensor,
    ys: torch.Tensor,
    block_size: Sequence[int] = (128, 128),
    output_dtype: torch.dtype = torch.bfloat16,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute block-scaled FP8 ``bhr,hdr->bhd`` on NVIDIA Hopper or MThreads PH1.

    ``x[b,h,r]`` and ``y[h,d,r]`` contain E4M3 data. FP32 scales have shapes
    ``xs[b,h,r/128]`` and ``ys[h,d/128,r/128]``. The reduction and output
    feature dimensions must be multiples of 128. Inputs may be strided,
    provided the data tensors have a contiguous last dimension.

    Return a new tensor, or write into and return ``out``. Output supports
    BF16 (default), FP16 and FP32. This is an inference-only operator.
    """
    if equation != "bhr,hdr->bhd":
        raise NotImplementedError("fp8_einsum only supports 'bhr,hdr->bhd'")
    if len(block_size) != 2 or block_size[0] != 128 or block_size[1] != 128:
        raise NotImplementedError("fp8_einsum requires 128x128 scale blocks")
    if output_dtype not in _SUPPORTED_OUTPUT_DTYPES:
        raise NotImplementedError("output_dtype must be bfloat16, float16 or float32")
    if (
        x.layout != torch.strided
        or xs.layout != torch.strided
        or y.layout != torch.strided
        or ys.layout != torch.strided
        or x.ndim != 3
        or xs.ndim != 3
        or y.ndim != 3
        or ys.ndim != 3
    ):
        raise ValueError("inputs must be strided rank-3 tensors")
    device = x.device
    if xs.device != device or y.device != device or ys.device != device:
        raise ValueError("all inputs must be on the same device")
    on_musa = device.type == "musa"
    if not on_musa and not _is_hopper_cuda_device(device):
        raise NotImplementedError("fp8_einsum requires an NVIDIA Hopper GPU")
    if x.dtype != torch.float8_e4m3fn or y.dtype != torch.float8_e4m3fn:
        raise NotImplementedError("x and y must have dtype float8_e4m3fn")
    if xs.dtype != torch.float32 or ys.dtype != torch.float32:
        raise NotImplementedError("xs and ys must have dtype float32")
    if x.requires_grad or xs.requires_grad or y.requires_grad or ys.requires_grad:
        raise NotImplementedError("fp8_einsum does not support autograd")

    b, h, r = x.shape
    h2, d, r2 = y.shape
    if h2 != h or r2 != r:
        raise ValueError("x and y head/reduction dimensions must match")
    if r & 127 or d & 127:
        raise NotImplementedError("r and d must be multiples of 128")
    r_blocks = r >> 7
    if xs.shape != (b, h, r_blocks) or ys.shape != (h, d >> 7, r_blocks):
        raise ValueError("scale shapes do not match the 128x128 block grid")
    if x.stride(2) != 1 or y.stride(2) != 1:
        raise NotImplementedError("x and y must have a contiguous last dimension")

    if out is None:
        out = torch.empty((b, h, d), device=device, dtype=output_dtype)
    else:
        if out.shape != (b, h, d) or out.device != device or out.dtype != output_dtype:
            raise ValueError("out must match the output shape, device and dtype")
        if out.layout != torch.strided or out.requires_grad:
            raise ValueError("out must be a strided tensor without autograd")
        # Dense last dimensions and monotonically separated rows exclude
        # overlapping output views while allowing padded output buffers.
        out_s0, out_s1, out_s2 = out.stride()
        if out_s2 != 1 or out_s1 < d or out_s0 < h * out_s1:
            raise ValueError("out must have non-overlapping rows in [b,h,d] order")
        if out.numel():
            out_ptr = out.untyped_storage().data_ptr()
            if (
                out_ptr == x.untyped_storage().data_ptr()
                or out_ptr == xs.untyped_storage().data_ptr()
                or out_ptr == y.untyped_storage().data_ptr()
                or out_ptr == ys.untyped_storage().data_ptr()
            ):
                raise ValueError("out must not share storage with an input")

    if out.numel() == 0:
        return out

    if on_musa:
        from flaggems_vllm.runtime.backend._mthreads.ops.w8a8_block_fp8_bmm import (
            w8a8_block_fp8_bmm,
        )

        w8a8_block_fp8_bmm(
            x.permute(1, 0, 2),
            y,
            xs.permute(1, 0, 2),
            ys,
            block_size=block_size,
            z=out.permute(1, 0, 2),
            output_dtype=output_dtype,
        )
        return out

    _get_hopper_bmm_bhr()(x, y, xs, ys, out, output_dtype)
    return out
