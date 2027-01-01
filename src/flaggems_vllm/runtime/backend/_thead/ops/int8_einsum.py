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

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._thead.ops.w8a8_block_int8_bmm import (
    _get_int8_config,
    _int8_block_bmm_kernel,
    w8a8_block_int8_bmm,
)

logger = logging.getLogger(__name__)


def int8_einsum(
    equation: str,
    x: torch.Tensor,
    xs: torch.Tensor | None,
    y: torch.Tensor,
    ys: torch.Tensor | None,
    block_size=(128, 128),
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Map the upstream bhr,hdr->bhd contraction onto PPU W8A8 BMM.

    INT8 inputs use block scales; floating inputs use xs=ys=None.
    The head-to-batch permutations are views, without input copies.
    """
    logger.debug("GEMS_THEAD INT8_EINSUM")
    if equation != "bhr,hdr->bhd":
        raise ValueError("int8_einsum only supports 'bhr,hdr->bhd'")
    if x.ndim != 3 or y.ndim != 3:
        raise ValueError("int8_einsum inputs must have three dimensions")
    b, h, r = x.shape
    d = y.shape[1]
    if xs is not None and xs.ndim != 3:
        raise ValueError("int8_einsum activation scale must have three dimensions")
    z = torch.empty((b, h, d), device=x.device, dtype=output_dtype)
    if (
        x.dtype == y.dtype == torch.int8
        and 0 < b <= 16
        and (h, d, r) in ((8, 1024, 4096), (16, 1024, 7168))
        and y.shape == (h, d, r)
        and block_size == (128, 128)
        and output_dtype in (torch.bfloat16, torch.float16, torch.float32)
        and xs is not None
        and ys is not None
        and xs.shape == (b, h, r // 128)
        and ys.shape == (h, d // 128, r // 128)
        and xs.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and ys.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and x.device.type == "cuda"
        and all(t.device == x.device and t.is_contiguous() for t in (x, xs, y, ys))
        and x.data_ptr() % 128 == 0
        and y.data_ptr() % 128 == 0
    ):
        # Keep the small batch in M: swapping the dot operands makes these
        # contractions slower, while a 32-row tile wastes half its rows.
        cfg = _get_int8_config(h, b, d, r)
        cfg.update(BLOCK_M=16, ACC_FP32=True, SWAP_AB=False)
        a, w = x.permute(1, 0, 2), y.transpose(1, 2)
        sa, sw = xs.permute(1, 0, 2), ys.transpose(1, 2)
        out = z.permute(1, 0, 2)
        with torch_device_fn.device(x.device):
            _int8_block_bmm_kernel[(triton.cdiv(d, cfg["BLOCK_N"]), h)](
                a,
                w,
                sa,
                sw,
                out,
                b,
                d,
                r,
                r // 128,
                a.stride(),
                w.stride(),
                sa.stride(),
                sw.stride(),
                out.stride(),
                1,
                128,
                128,
                ALIGNED=b % 16 == 0,
                USE_AIU=True,
                USE_AIU_W=True,
                TILE_K=128,
                **cfg,
            )
        return z
    w8a8_block_int8_bmm(
        x.permute(1, 0, 2),
        y,
        xs.permute(1, 0, 2) if xs is not None else None,
        ys,
        block_size=block_size,
        z=z.permute(1, 0, 2),
        output_dtype=output_dtype,
    )
    return z
