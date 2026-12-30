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
from typing import List, Optional

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import is_double_die_enabled
from flag_gems.runtime.backend._evas.utils.entry import libentry
from flag_gems.runtime.backend._evas.utils.readonly_data import (
    _aliases_any,
    prepare_shared_readonly,
    prepared_die0,
    preserve_readonly_contiguous,
)

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def w8a8_block_fp8_bmm_kernel(
    X,
    Y,
    XS,
    Z,
    YS,
    M,
    N,
    K,
    stride_xb,
    stride_xm,
    stride_xk,
    stride_yb,
    stride_yn,
    stride_yk,
    stride_xsb,
    stride_xsm,
    stride_xsk,
    stride_zb,
    stride_zm,
    stride_zn,
    stride_ysb,
    stride_ysn,
    stride_ysk,
    SCALE_BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    batch_id = tl.program_id(2)

    batch_id64 = batch_id.to(tl.int64)
    X_batch = X + batch_id64 * stride_xb
    Y_batch = Y + batch_id64 * stride_yb
    XS_batch = XS + batch_id64 * stride_xsb
    YS_batch = YS + batch_id64 * stride_ysb
    Z_batch = Z + batch_id64 * stride_zb

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int32)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int32)
    mask_m = offs_m < M
    mask_n = offs_n < N
    SCALAR_YS: tl.constexpr = BLOCK_N <= SCALE_BLOCK_N and SCALE_BLOCK_N % BLOCK_N == 0
    if SCALAR_YS:
        ys_n_idx = (pid_n * BLOCK_N) // SCALE_BLOCK_N
    else:
        offs_yn = offs_n // SCALE_BLOCK_N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_iter in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = (k_iter * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int32)
        mask_k = offs_k < K
        x = tl.load(
            X_batch + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        y = tl.load(
            Y_batch + offs_n[None, :] * stride_yn + offs_k[:, None] * stride_yk,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        x_s = tl.load(
            XS_batch + offs_m * stride_xsm + k_iter * stride_xsk,
            mask=mask_m,
            other=0.0,
        )
        if SCALAR_YS:
            y_s = tl.load(YS_batch + ys_n_idx * stride_ysn + k_iter * stride_ysk)
            acc += tl.dot(x, y, out_dtype=tl.float32) * (x_s[:, None] * y_s)
        else:
            y_s = tl.load(
                YS_batch + offs_yn * stride_ysn + k_iter * stride_ysk,
                mask=mask_n,
                other=0.0,
            )
            acc += tl.dot(x, y, out_dtype=tl.float32) * x_s[:, None] * y_s[None, :]

    z_ptrs = Z_batch + offs_m[:, None] * stride_zm + offs_n[None, :] * stride_zn
    mask = mask_m[:, None] & mask_n[None, :]
    tl.store(z_ptrs, acc.to(Z.dtype.element_ty), mask=mask)


def w8a8_block_fp8_bmm(
    x: torch.Tensor,
    y: torch.Tensor,
    xs: torch.Tensor,
    ys: torch.Tensor,
    block_size: List[int] = [128, 128],
    z: Optional[torch.Tensor] = None,
    output_dtype: torch.dtype = torch.bfloat16,
):
    logger.debug("GEMS_EVAS W8A8_BLOCK_FP8_BMM")
    assert len(block_size) == 2
    BLOCK_N_SCALE, BLOCK_K = block_size
    assert (
        BLOCK_N_SCALE == 128 and BLOCK_K == 128
    ), "this kernel assumes 128x128 block-wise FP8 scales"

    assert x.ndim == 3 and y.ndim == 3 and xs.ndim == 3 and ys.ndim == 3
    assert x.shape[0] == y.shape[0] == xs.shape[0] == ys.shape[0]
    assert x.shape[-1] == y.shape[-1]
    assert x.shape[:-1] == xs.shape[:-1]
    assert x.stride(-1) == 1 and y.stride(-1) == 1

    device = x.device
    B, M, K = x.shape
    _, N, _ = y.shape
    assert K % BLOCK_K == 0 and N % BLOCK_N_SCALE == 0

    if z is None:
        if is_double_die_enabled():
            z = torch.ops.lpu.empty_with_format(
                [B, M, N],
                device=device,
                dtype=output_dtype,
                split_dim=0 if B > 1 else None,
                die_affinity=0,
            )
        else:
            z = torch.empty((B, M, N), device=device, dtype=output_dtype)
    else:
        assert z.shape == (B, M, N) and z.device == device and z.dtype == output_dtype
        assert z.stride(-1) == 1

    if B == 0 or M == 0 or N == 0:
        return z

    if B == 1:
        y = prepare_shared_readonly(y, out=z, name="y")
        ys = prepare_shared_readonly(ys, out=z, name="ys")
    else:
        for name, tensor in (("y", y), ("ys", ys)):
            if _aliases_any(tensor, z) and prepared_die0(tensor) is not None:
                raise ValueError(
                    f"Output buffer must not alias a prepared read-only {name}"
                )
        y = preserve_readonly_contiguous(y)
        ys = preserve_readonly_contiguous(ys)

    block_m = 16 if M <= 16 else (32 if M <= 32 else 64)
    block_n = 128 if N >= 128 else 64
    grid = (triton.cdiv(N, block_n), triton.cdiv(M, block_m), B)
    with torch_device_fn.device(device):
        w8a8_block_fp8_bmm_kernel[grid](
            x,
            y,
            xs,
            z,
            ys,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            y.stride(0),
            y.stride(1),
            y.stride(2),
            xs.stride(0),
            xs.stride(1),
            xs.stride(2),
            z.stride(0),
            z.stride(1),
            z.stride(2),
            ys.stride(0),
            ys.stride(1),
            ys.stride(2),
            SCALE_BLOCK_N=BLOCK_N_SCALE,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=BLOCK_K,
            num_warps=1,
            num_stages=1,
        )
    return z
