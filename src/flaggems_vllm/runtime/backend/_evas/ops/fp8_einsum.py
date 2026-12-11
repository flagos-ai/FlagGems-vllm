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
from typing import List

import torch
from flag_gems.runtime.backend._evas.utils.double_die import is_double_die_enabled

from .w8a8_block_fp8_bmm import w8a8_block_fp8_bmm

logger = logging.getLogger(__name__)


def fp8_einsum(
    equation: str,
    x: torch.Tensor,
    xs: torch.Tensor,
    y: torch.Tensor,
    ys: torch.Tensor,
    block_size: List[int] = [128, 128],
    output_dtype: torch.dtype = torch.bfloat16,
    *,
    out: torch.Tensor = None,
) -> torch.Tensor:
    """Block-wise FP8 einsum, mirroring deep_gemm.fp8_einsum.

    Only the ``"bhr,hdr->bhd"`` contraction is supported: h is the batch
    dimension and the per-head op is ``out[b,h,d] = sum_r x[b,h,r] * y[h,d,r]``.

    Args:
        equation:     must be ``"bhr,hdr->bhd"``.
        x:            (b, h, r) uint8/FP8 data.
        xs:           (b, h, r // block_k) FP32 per-token scales.
        y:            (h, d, r) FP8 data.
        ys:           (h, d // block_n, r // block_k) FP32 per-block scales.
        block_size:   [block_n, block_k] of the FP8 scaling grid.
        output_dtype: dtype of the freshly allocated output.

    Returns:
        z: a newly allocated (b, h, d) tensor with the result.
    """
    logger.debug("GEMS_EVAS FP8_EINSUM")
    assert x.dtype in (torch.uint8, torch.float8_e4m3fn), "x must be uint8/FP8 data."
    assert (
        equation == "bhr,hdr->bhd"
    ), f"fp8_einsum only supports 'bhr,hdr->bhd', got {equation!r}"
    b, h, r = x.shape
    h2, d, r2 = y.shape
    assert h2 == h and r2 == r, f"x {tuple(x.shape)} / y {tuple(y.shape)} mismatch"

    x_ = x
    if x.dtype == torch.uint8:
        x_ = x.view(torch.float8_e4m3fn)

    x_bmm = x_.permute(1, 0, 2).contiguous()  # (h, b, r)
    xs_bmm = xs.permute(1, 0, 2).contiguous()  # (h, b, r // block_k)
    if is_double_die_enabled():
        z_bmm = torch.ops.lpu.empty_with_format(
            [h, b, d],
            device=x.device,
            dtype=output_dtype,
            split_dim=0 if h > 1 else None,
            die_affinity=0,
        )
    else:
        z_bmm = torch.empty((h, b, d), device=x.device, dtype=output_dtype)

    w8a8_block_fp8_bmm(
        x_bmm,  # (h, b, r)
        y,  # (h, d, r)
        xs_bmm,  # (h, b, r // block_k)
        ys,  # (h, d // block_n, r // block_k)
        block_size=block_size,
        z=z_bmm,  # (h, b, d)
        output_dtype=output_dtype,
    )

    _res = z_bmm.permute(1, 0, 2).contiguous()  # (b, h, d)
    if out is not None:
        out.copy_(_res)
        return out
    return _res
