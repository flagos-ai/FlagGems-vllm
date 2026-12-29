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
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.mhc.mhc_post import MixLayout
from flaggems_vllm.ops.mhc.mhc_post import mhc_post as _generic_mhc_post
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _is_c588(device_index):
    return "C588" in torch_device_fn.get_device_name(device_index)


@triton.jit
def _mhc_post_4(
    X, R, P, A, Y, stride_n, stride_j, stride_i, H: tl.constexpr, BLOCK: tl.constexpr
):
    # Consecutive programs share the same token and cover adjacent channels.
    h = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t = tl.program_id(1)
    x = tl.load(X + t * H + h).to(tl.float32)
    base = t * 4 * H + h
    r0 = tl.load(R + base).to(tl.float32)
    r1 = tl.load(R + base + H).to(tl.float32)
    r2 = tl.load(R + base + 2 * H).to(tl.float32)
    r3 = tl.load(R + base + 3 * H).to(tl.float32)
    for i in tl.static_range(4):
        col = A + t.to(tl.int64) * stride_n + i * stride_i
        a0 = tl.load(col)
        a1 = tl.load(col + stride_j)
        a2 = tl.load(col + 2 * stride_j)
        a3 = tl.load(col + 3 * stride_j)
        mix = tl.fma(r3, a3, tl.fma(r2, a2, tl.fma(r1, a1, r0 * a0)))
        # Round the gate product separately, as in the model's FP32 reference.
        gate = tl.fma(x, tl.load(P + t * 4 + i), 0.0)
        tl.store(Y + base + i * H, mix + gate)


def mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    *,
    mix_layout: MixLayout = MixLayout.TRANSPOSED,
) -> torch.Tensor:
    """Use seven full channel tiles for four-stream C588 inference at H=3584."""
    logger.debug("GEMS_METAX MHC_POST")
    n = x.shape[0] if x.ndim == 2 else 0
    if not (
        1 <= n <= 1024
        and x.shape[1] == 3584
        and residual.shape == (n, 4, 3584)
        and post_layer_mix.shape in ((n, 4), (n, 4, 1))
        and comb_res_mix.shape == (n, 4, 4)
        and isinstance(mix_layout, MixLayout)
        and x.dtype == residual.dtype == torch.bfloat16
        and post_layer_mix.dtype == comb_res_mix.dtype == torch.float32
        and x.is_contiguous()
        and residual.is_contiguous()
        and post_layer_mix.is_contiguous()
        and x.is_cuda
        and x.device == residual.device == post_layer_mix.device == comb_res_mix.device
        and _is_c588(x.device.index)
    ):
        return _generic_mhc_post(
            x, residual, post_layer_mix, comb_res_mix, mix_layout=mix_layout
        )

    sn, sj, si = comb_res_mix.stride()
    if mix_layout is MixLayout.NATURAL:
        sj, si = si, sj
    out = torch.empty_like(residual)
    block = 512
    _mhc_post_4[(x.shape[1] // block, n)](
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        out,
        sn,
        sj,
        si,
        H=x.shape[1],
        BLOCK=block,
        num_warps=4 if n <= 4 else 2,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out


__all__ = ["mhc_post"]
