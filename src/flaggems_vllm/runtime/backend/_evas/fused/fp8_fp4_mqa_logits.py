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

# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EVAS FP8 MQA logits.

Computes logits[m, n] = sum_h(ReLU(sum_d(q[m,h,d]*k[n,d]) * k_scale[n])
                                * weights[m, h])
"""


import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _fp8_fp4_mqa_logits_kernel(
    Q_ptr,
    K_ptr,
    KS_ptr,
    W_ptr,
    O_ptr,
    M,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    sqm,
    sqh,
    sqd,
    skn,
    skd,
    som,
    son,
    swm,
    swh,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    d_offs = tl.arange(0, D)
    m_mask = m_offs < M
    n_mask = n_offs < N

    k = tl.load(
        K_ptr + n_offs[:, None] * skn + d_offs[None, :] * skd,
        mask=n_mask[:, None] & (d_offs[None, :] < D),
        other=0.0,
    )
    if k.dtype == tl.uint8:
        k = k.to(tl.float8e4nv, bitcast=True)
    ks = tl.load(KS_ptr + n_offs, mask=n_mask, other=0.0)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for hb in range(0, H, HEAD_BLOCK):
        hb_offs = hb + tl.arange(0, HEAD_BLOCK)
        q = tl.load(
            Q_ptr
            + m_offs[:, None, None] * sqm
            + hb_offs[None, :, None] * sqh
            + d_offs[None, None, :] * sqd,
            mask=m_mask[:, None, None]
            & (hb_offs[None, :, None] < H)
            & (d_offs[None, None, :] < D),
            other=0.0,
        )
        q2 = tl.reshape(q, [BLOCK_M * HEAD_BLOCK, D])
        dot = tl.dot(q2, tl.trans(k), out_dtype=tl.float32)
        dot = tl.maximum(dot * ks[None, :], 0.0)
        w = tl.load(
            W_ptr + m_offs[:, None] * swm + hb_offs[None, :] * swh,
            mask=m_mask[:, None] & (hb_offs[None, :] < H),
            other=0.0,
        )
        dot = dot * tl.reshape(w, [BLOCK_M * HEAD_BLOCK])[:, None]
        dot = tl.sum(tl.reshape(dot, [BLOCK_M, HEAD_BLOCK, BLOCK_N]), axis=1)
        acc += dot
    tl.store(
        O_ptr + m_offs[:, None] * som + n_offs[None, :] * son,
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


def fp8_fp4_mqa_logits(
    q, kv, weights, cu_seqlen_ks=None, cu_seqlen_ke=None, clean_logits=True
):
    """EVAS FP8 MQA logits.

    Args:
        q: (q_values [M, H, D] fp8, q_scale or None)
        kv: (k_values [N, D] fp8/uint8, k_scales [N] fp32)
        weights: [M, H] fp32 per-head weights (q_scale already folded)
        clean_logits: unused on EVAS (no masking in this kernel)

    Returns:
        logits: [M, N] fp32
    """
    logger.debug("GEMS FP8_FP4_MQA_LOGITS (EVAS)")
    q_values, _ = q
    k_values, k_scales = kv

    if q_values.dtype != torch.float8_e4m3fn:
        raise TypeError(f"unsupported Q dtype: {q_values.dtype}")
    if k_values.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise TypeError(f"unsupported K dtype: {k_values.dtype}")

    M, H, D = q_values.shape
    N = k_values.shape[0]
    logits = torch.empty((M, N), dtype=torch.float32, device=q_values.device)
    if M == 0 or N == 0:
        return logits

    block_m, block_n, head_block = 8, 64, 64
    tiles_m = triton.cdiv(M, block_m)
    tiles_n = triton.cdiv(N, block_n)
    grid = (tiles_n, tiles_m)
    with torch_device_fn.device(q_values.device):
        _fp8_fp4_mqa_logits_kernel[grid](
            q_values,
            k_values,
            k_scales,
            weights,
            logits,
            M,
            N,
            H,
            D,
            q_values.stride(0),
            q_values.stride(1),
            q_values.stride(2),
            k_values.stride(0),
            k_values.stride(1),
            logits.stride(0),
            logits.stride(1),
            weights.stride(0),
            weights.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            HEAD_BLOCK=head_block,
            num_warps=1,
            num_stages=1,
        )
    return logits
