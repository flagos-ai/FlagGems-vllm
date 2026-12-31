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

"""Ascend implementation of ``hc_split_sinkhorn``: native-3D tile kernel.

This module is re-exported as ``hc_split_sinkhorn`` from
``_ascend.ops.__init__``, so on Ascend the vendor registry replaces the public
``flaggems_vllm.hc_split_sinkhorn`` with this module's function.  The generic
implementation stays available from
``flaggems_vllm.ops.mhc.hc_split_sinkhorn`` and keeps serving every other
backend unchanged.

Deltas vs the generic implementation:

* **hc_mult == 4 runs a native-3D tile kernel.**  The comb tile is *born*
  ``[BLOCK_N, 4, 4]`` via 3D pointer arithmetic -- no ``tl.reshape`` anywhere
  (triton-ascend 3.2 rejects the collapse_shape lowering with "invalid source
  layout map or collapsing non-contiguous dims"); row/col sums use
  ``tl.max``/``tl.sum(axis)`` instead of hand-written add trees over 16
  expanded scalars (~64 vector ops -> ~18 per round); pre/post use 2D tiles
  instead of 24 scalarized loads/stores.  Math and op order are identical to
  the generic hc_mult==4 kernel (reciprocal-then-multiply, eps placement
  identical); comb differs from it by 1 ULP at most (``tl.sum`` reduction-tree
  order only).
* **BLOCK_N is capped at 32.**  The generic 128/256 tiers (num_tokens > 2048)
  fail at compile time on Ascend with "ub overflow, requires 221184B while
  196608B available" (bishengir auto-multi-buffer inflates local buffers), so
  ``num_tokens >= 16384`` could not run at all -- the Ascend skip previously
  carried by ``tests/test_mhc_ops.py`` existed for exactly this.  The tile
  kernel keeps every token count compilable by spreading the grid instead.
* **hc_mult != 4 raises ``NotImplementedError``.**  The generic kernel keeps
  comb in global memory and reloads it at every Sinkhorn step; on Ascend that
  store->load round-trip is not reliable: a few tokens get corrupted with
  errors far beyond the 1e-4 test tolerance (observed up to 0.4 on 910B,
  varying between runs on identical seeded input, while pre/post stay at
  ~1e-7).  CUDA honors per-thread same-address ordering, so the generic
  kernel stays unchanged elsewhere; here the unsupported path fails loudly
  instead of silently returning wrong numbers.
* cpu/meta tensors raise ``NotImplementedError`` like ``hc_combine``: the
  generic implementation also launches a Triton kernel, so host tensors
  cannot execute it on an Ascend machine, and a loud failure beats an
  opaque triton launch error.

Measured on 910B (the batch/seqlen shapes of ``benchmark/test_mhc.py``):
2.64x vs the generic hc_mult==4 kernel at the 8-token decode shape
(132.9 -> 50.4 us, NPUGraph loop=100); 3.00x geomean on the CANN 8.5 /
triton-ascend 3.2 stack and 3.41x on the CANN 9.1 / triton 3.5.1 stack
across the full shape set, including the 65536-token shape that the generic
implementation cannot compile on Ascend.

No ``@libtuner``/autotune entry: every candidate with BLOCK_N > 32 fails to
compile on this backend (same UB overflow), so the surviving {16, 32} pair is
exactly the fixed tier chosen below.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

__all__ = [
    "hc_split_sinkhorn",
    "mhc_split_sinkhorn_kernel_hcmult_4_tile",
]

logger = logging.getLogger(__name__)


@triton.jit
def mhc_split_sinkhorn_kernel_hcmult_4_tile(
    mixes_ptr,
    hc_scale_ptr,
    hc_base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    num_tokens,
    BLOCK_N: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
):
    """Native-3D tile variant of the HC_MULT=4 kernel (2.64x faster).

    Same math and op order as mhc_split_sinkhorn_kernel_hcmult_4
    (reciprocal-then-multiply, eps placement identical). Differences:
      * the comb tile is BORN [BN,4,4] via 3D pointer arithmetic -- no
        tl.reshape anywhere (triton-ascend 3.2 rejects the collapse_shape
        lowering with "invalid source layout map or collapsing
        non-contiguous dims");
      * row/col sums use tl.max/tl.sum(axis) instead of hand-written add
        trees over 16 expanded scalars (~64 vector ops -> ~18 per round);
      * pre/post use 2D tiles instead of 24 scalarized loads/stores.
    Measured on 910B @ nt=8 (b8 decode shape, NPUGraph loop=100):
    132.9 -> 50.4 us (2.64x), consistent across nt=8/16/64; comb vs the
    legacy kernel differs by 1 ULP (tl.sum reduction-tree order only).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < num_tokens
    row = offs[:, None]
    c4 = tl.arange(0, 4)

    s0 = tl.load(hc_scale_ptr + 0)
    s1 = tl.load(hc_scale_ptr + 1)
    s2 = tl.load(hc_scale_ptr + 2)
    b_pre = tl.load(hc_base_ptr + c4)
    b_post = tl.load(hc_base_ptr + 4 + c4)
    b3 = tl.load(hc_base_ptr + 8 + c4[:, None] * 4 + c4[None, :])  # [4,4]

    m_pre = tl.load(mixes_ptr + row * 24 + c4[None, :], mask=mask[:, None], other=0.0)
    m_post = tl.load(
        mixes_ptr + row * 24 + 4 + c4[None, :], mask=mask[:, None], other=0.0
    )
    pre = tl.sigmoid(m_pre * s0 + b_pre[None, :]) + 1e-6
    post = 2.0 * tl.sigmoid(m_post * s1 + b_post[None, :])
    tl.store(pre_ptr + row * 4 + c4[None, :], pre, mask=mask[:, None])
    tl.store(post_ptr + row * 4 + c4[None, :], post, mask=mask[:, None])

    ptrs = (
        mixes_ptr
        + offs[:, None, None] * 24
        + 8
        + c4[None, :, None] * 4
        + c4[None, None, :]
    )
    m3 = tl.load(ptrs, mask=mask[:, None, None], other=0.0)  # [BN,4,4]

    t = m3 * s2 + b3[None, :, :]
    rmax = tl.max(t, axis=2)  # [BN,4]
    t = tl.exp(t - rmax[:, :, None])
    inv_r = 1.0 / tl.sum(t, axis=2)
    t = t * inv_r[:, :, None] + 1e-6
    inv_c = 1.0 / (tl.sum(t, axis=1) + 1e-6)
    t = t * inv_c[:, None, :]

    for _ in range(SINKHORN_ITERS - 1):
        inv_r = 1.0 / (tl.sum(t, axis=2) + 1e-6)
        t = t * inv_r[:, :, None]
        inv_c = 1.0 / (tl.sum(t, axis=1) + 1e-6)
        t = t * inv_c[:, None, :]

    sptrs = (
        comb_ptr + offs[:, None, None] * 16 + c4[None, :, None] * 4 + c4[None, None, :]
    )
    tl.store(sptrs, t, mask=mask[:, None, None])


def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logger.debug(
        "GEMS_ASCEND HC_SPLIT_SINKHORN FORWARD, mixes=%s, hc_mult=%s, "
        "sinkhorn_iters=%s",
        tuple(mixes.shape),
        hc_mult,
        sinkhorn_iters,
    )
    mix_hc = (2 + hc_mult) * hc_mult
    assert mixes.shape[-1] == mix_hc
    assert hc_scale.shape == (3,)
    assert hc_base.shape == (mix_hc,)

    if mixes.device.type in ("cpu", "meta"):
        # The generic implementation also launches a Triton kernel, so host
        # tensors cannot run it on this machine; fail loudly like hc_combine
        # instead of dying in an opaque triton launch error.
        raise NotImplementedError("hc_split_sinkhorn requires accelerator tensors")

    if eps != 1e-6 or hc_mult < 1:
        raise NotImplementedError(
            "hc_split_sinkhorn requires eps == 1e-6 and hc_mult >= 1, "
            "got eps={}, hc_mult={}".format(eps, hc_mult)
        )

    if hc_mult != 4:
        # The generic (hc_mult != 4) kernel keeps comb in global memory and
        # reloads it at every sinkhorn step.  On Ascend that store->load
        # round-trip is not reliable: a few tokens get corrupted with errors
        # far beyond the 1e-4 test tolerance (observed up to 0.4 on 910B,
        # varying between runs on identical seeded input, while pre/post stay
        # at ~1e-7).  Fail loudly instead of silently returning wrong data.
        raise NotImplementedError(
            "hc_split_sinkhorn supports only hc_mult == 4 on Ascend (the "
            "generic kernel's same-address comb store->load round-trip is "
            "not reliable on this backend); got hc_mult={}".format(hc_mult)
        )

    outer_shape = mixes.shape[:-1]
    mixes_flat = mixes.reshape(-1, mix_hc).contiguous()
    num_tokens = mixes_flat.shape[0]

    pre = torch.empty(num_tokens, hc_mult, dtype=torch.float32, device=mixes.device)
    post = torch.empty(num_tokens, hc_mult, dtype=torch.float32, device=mixes.device)
    comb = torch.empty(
        num_tokens, hc_mult * hc_mult, dtype=torch.float32, device=mixes.device
    )

    if num_tokens == 0:
        # Empty batch: skip the grid=(0,) launch (triton-ascend acceptance
        # is unverified), mirroring hc_combine's empty-input early return.
        return (
            pre.view(*outer_shape, hc_mult),
            post.view(*outer_shape, hc_mult),
            comb.view(*outer_shape, hc_mult, hc_mult),
        )

    # BLOCK_N > 32 tiers fail at compile time on Ascend with "ub overflow,
    # requires 221184B while 196608B available" (bishengir auto-multi-buffer
    # inflates local buffers), so large token counts are spread over more
    # programs instead of wider ones.
    block_n = 16 if num_tokens <= 256 else 32
    grid = (num_tokens + block_n - 1) // block_n

    mhc_split_sinkhorn_kernel_hcmult_4_tile[(grid,)](
        mixes_flat,
        hc_scale,
        hc_base,
        pre,
        post,
        comb,
        num_tokens,
        BLOCK_N=block_n,
        SINKHORN_ITERS=sinkhorn_iters,
        num_warps=1,
        num_stages=1,
    )

    return (
        pre.view(*outer_shape, hc_mult),
        post.view(*outer_shape, hc_mult),
        comb.view(*outer_shape, hc_mult, hc_mult),
    )
