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

"""Alignment, TLE support and coefficient math shared by Hygon shifted mHC paths."""

import triton
import triton.language as tl
from triton.language.extra import libdevice

from flaggems_vllm.utils.triton_version_utils import supports_tle_primitives

# Probe the wide-row norm and the SGLang epilogue independently. Also check
# the symbols since is_tle_supported can ignore unregistered primitive names.
_SHARED_MEMORY_OPS = ("gpu.alloc", "gpu.local_ptr")
_EXTRACT_TILE_OPS = ("extract_tile",)
_HAS_TLE_GPU = supports_tle_primitives(
    _SHARED_MEMORY_OPS, symbols=(*_SHARED_MEMORY_OPS, "gpu.smem")
)
_HAS_TLE_EXTRACT = supports_tle_primitives(_EXTRACT_TILE_OPS, symbols=_EXTRACT_TILE_OPS)

if _HAS_TLE_GPU or _HAS_TLE_EXTRACT:
    import triton.experimental.tle.language as tle
else:
    tle = None


@triton.jit
def _normalize_mix(values, total, USE_RECIPROCAL: tl.constexpr, FAST_RCP: tl.constexpr):
    if USE_RECIPROCAL:
        if FAST_RCP:
            # The deferred V4.1 boundary guarantees strictly positive sums.
            # Reuse one HCU reciprocal across each Sinkhorn row or column.
            return values * libdevice.fast_dividef(1.0, total)
        # Sinkhorn totals are positive. Reuse a squared reciprocal square
        # root per row/column to avoid the HCU FP32 division fixup sequence.
        inv_sqrt = tl.rsqrt(total)
        return values * (inv_sqrt * inv_sqrt)
    return values / total


@triton.jit
def _store_pre_post(
    pre_proj,
    post_proj,
    rms_inv,
    token,
    scale_ptr,
    base_ptr,
    pre_out_ptr,
    post_out_ptr,
    HC: tl.constexpr,
    PRE_EPS: tl.constexpr,
    POST_MULT: tl.constexpr,
):
    idx = tl.arange(0, HC)
    scale_0 = tl.load(scale_ptr)
    scale_1 = tl.load(scale_ptr + 1)
    pre_logits = pre_proj * rms_inv * scale_0
    pre_logits += tl.load(base_ptr + idx)
    tl.store(pre_out_ptr + token * HC + idx, tl.sigmoid(pre_logits) + PRE_EPS)

    post_logits = post_proj * rms_inv
    post_logits = post_logits * scale_1 + tl.load(base_ptr + HC + idx)
    tl.store(post_out_ptr + token * HC + idx, tl.sigmoid(post_logits) * POST_MULT)


@triton.jit
def _store_comb(
    comb_proj,
    rms_inv,
    token,
    scale_ptr,
    base_ptr,
    comb_out_ptr,
    HC: tl.constexpr,
    SINK_EPS: tl.constexpr,
    SINK_REPEAT: tl.constexpr,
    USE_RECIPROCAL: tl.constexpr,
    UNROLL: tl.constexpr,
    FAST_RCP: tl.constexpr = False,
):
    idx = tl.arange(0, HC)
    comb_idx = idx[:, None] * HC + idx[None, :]
    scale_2 = tl.load(scale_ptr + 2)
    comb = comb_proj * rms_inv
    comb = comb * scale_2 + tl.load(base_ptr + 2 * HC + comb_idx)
    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = _normalize_mix(comb, tl.sum(comb, axis=1)[:, None], USE_RECIPROCAL, FAST_RCP)
    comb = comb + SINK_EPS
    comb = _normalize_mix(
        comb, tl.sum(comb, axis=0)[None, :] + SINK_EPS, USE_RECIPROCAL, FAST_RCP
    )
    # Only fixed, measured specializations opt into unrolling.
    for _ in tl.range(SINK_REPEAT - 1, loop_unroll_factor=UNROLL):
        comb = _normalize_mix(
            comb, tl.sum(comb, axis=1)[:, None] + SINK_EPS, USE_RECIPROCAL, FAST_RCP
        )
        comb = _normalize_mix(
            comb, tl.sum(comb, axis=0)[None, :] + SINK_EPS, USE_RECIPROCAL, FAST_RCP
        )
    tl.store(comb_out_ptr + token * HC * HC + comb_idx, comb)


@triton.jit
def _coeff_epilogue(
    pre_proj,
    post_proj,
    comb_proj,
    ssq,
    token,
    scale_ptr,
    base_ptr,
    pre_out_ptr,
    post_out_ptr,
    comb_out_ptr,
    K,
    RSUM_EPS: tl.constexpr,
    HC: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_MULT: tl.constexpr,
    SINK_REPEAT: tl.constexpr,
    USE_RECIPROCAL: tl.constexpr = False,
    UNROLL: tl.constexpr = None,
):
    """Produce all three mixes when the same program owns all columns."""
    rms_inv = tl.rsqrt(ssq / K + RSUM_EPS)
    _store_pre_post(
        pre_proj,
        post_proj,
        rms_inv,
        token,
        scale_ptr,
        base_ptr,
        pre_out_ptr,
        post_out_ptr,
        HC,
        PRE_EPS,
        POST_MULT,
    )
    _store_comb(
        comb_proj,
        rms_inv,
        token,
        scale_ptr,
        base_ptr,
        comb_out_ptr,
        HC,
        SINK_EPS,
        SINK_REPEAT,
        USE_RECIPROCAL,
        UNROLL,
    )


def _align_bits(tensors):
    bits = 0
    for i, tensor in enumerate(tensors):
        if tensor.data_ptr() % 16 == 0:
            bits |= 1 << i
    return bits
