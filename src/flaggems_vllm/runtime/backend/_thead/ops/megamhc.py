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

"""PPU MegaMHC host dispatch and validation."""

import functools
import math

import torch
import triton

from flaggems_vllm.runtime import device, torch_device_fn
from flaggems_vllm.runtime.backend._thead.ops.megamhc_kernel import mega_mhc_kernel
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

_PIPELINE_TLE_FEATURES = ("load",)
_ASYNC_POST_TLE_FEATURES = ("gpu.alloc", "gpu.local_ptr")


@functools.lru_cache(maxsize=3)
def _supports_tle(features):
    """Check the primitives the installed PPU compiler can actually lower."""
    try:
        import triton.experimental.tle as tle_api

        return has_triton_tle_attrs(features) and tle_api.is_tle_supported(features)
    except Exception:
        # An unavailable or incompatible TLE installation leaves the basic
        # Triton path usable.
        return False


_PROJECTION_BLOCK_K = 64
_PROJECTION_MAX_SPLITS = 8
_SHORT_SPLIT_FACTOR = 2


def _projection_splits(k):
    return min(_PROJECTION_MAX_SPLITS, triton.cdiv(k, _PROJECTION_BLOCK_K))


def _packed_weight_shape(q, k):
    splits = _projection_splits(k)
    if splits > 1 and k % (splits * _PROJECTION_BLOCK_K) == 0:
        return (3, splits, q, k // splits)
    return (3, q, k)


def pack_mega_mhc_weights(fn):
    """Prepare the three BF16 projection components before Graph capture."""
    if device.vendor_name != "thead" or fn.device.type != "cuda":
        raise NotImplementedError("MegaMHC requires T-Head PPU")
    if (
        fn.ndim != 2
        or not all(fn.shape)
        or fn.dtype != torch.float32
        or not fn.is_contiguous()
        or fn.requires_grad
    ):
        raise ValueError("expected a nonempty contiguous FP32 inference weight matrix")

    from flaggems_vllm.runtime.backend._thead.ops.megamhc_kernel import (
        pack_mega_mhc_weights_kernel,
    )

    p, k = fn.shape
    q = max(16, triton.next_power_of_2(p))
    shape = _packed_weight_shape(q, k)
    packed = torch.empty(shape, dtype=torch.bfloat16, device=fn.device)
    packed_splits = shape[1] if len(shape) == 4 else 1
    block = 2048
    with torch_device_fn.device(fn.device):
        pack_mega_mhc_weights_kernel[(triton.cdiv(q * k, block),)](
            fn,
            packed,
            k,
            p,
            q,
            block,
            packed_splits,
            num_warps=2,
            enable_fp_fusion=False,
        )
    return packed


def mega_mhc(
    x,
    residual,
    post_layer_mix,
    comb_res_mix,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    n_splits=1,
    tile_n=1,
    norm_weight=None,
    norm_eps=1e-6,
    *,
    packed_fn=None,
):
    """Fuse the normal mHC post-to-pre boundary for BF16 inference on PPU.

    Inputs may have arbitrary leading batch dimensions. Combination weights
    index [..., source stream, destination stream]. Tiling arguments are retained
    for vLLM compatibility; dispatch selects its own tiling.
    Returns the BF16 updated residual, FP32 post and combination coefficients,
    and the BF16 collapsed layer input with optional RMS normalization.

    For fixed weights, pass the result of pack_mega_mhc_weights(fn) as packed_fn
    to the AIU paths. Keep fn and its packed weights consistent and
    keep packed_fn alive for the lifetime of any graph that captures it.
    Small grids read fn directly. Omit packed_fn when updating fn between
    graph replays.
    """
    if device.vendor_name != "thead" or residual.device.type != "cuda":
        raise NotImplementedError("MegaMHC requires T-Head PPU")
    if residual.ndim < 2:
        raise ValueError("residual must have shape [..., streams, hidden]")
    outer = residual.shape[:-2]
    streams, hidden = residual.shape[-2:]
    tokens = math.prod(outer)
    if tokens >= 2**31:
        raise NotImplementedError("MegaMHC token count exceeds the PPU grid limit")
    if streams not in (1, 2, 4, 8) or not 0 < hidden <= 16384:
        raise NotImplementedError(
            "MegaMHC supports 1/2/4/8 streams and hidden sizes up to 16384"
        )
    if not isinstance(sinkhorn_repeat, int) or sinkhorn_repeat < 1:
        raise ValueError("sinkhorn_repeat must be positive")
    if not all(
        math.isfinite(v) and v >= 0
        for v in (rms_eps, hc_pre_eps, hc_sinkhorn_eps, norm_eps)
    ):
        raise ValueError("MegaMHC epsilons must be finite and nonnegative")
    if not math.isfinite(hc_post_mult_value):
        raise ValueError("hc_post_mult_value must be finite")

    mixes = streams * (streams + 2)
    specs = [
        (x, (*outer, hidden), torch.bfloat16),
        (residual, (*outer, streams, hidden), torch.bfloat16),
        (fn, (mixes, streams * hidden), torch.float32),
        (hc_scale, (3,), torch.float32),
        (hc_base, (mixes,), torch.float32),
    ]
    if post_layer_mix.shape not in ((*outer, streams), (*outer, streams, 1)):
        raise ValueError("invalid MegaMHC post weights")
    specs.append((post_layer_mix, post_layer_mix.shape, torch.float32))
    for tensor, shape, dtype in specs:
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(
                f"MegaMHC expected a contiguous {dtype} tensor of shape {shape}"
            )
        if tensor.device != residual.device or tensor.requires_grad:
            raise ValueError("MegaMHC requires inference tensors on one PPU")
    if (
        comb_res_mix.shape != (*outer, streams, streams)
        or comb_res_mix.dtype != torch.float32
        or comb_res_mix.device != residual.device
        or comb_res_mix.requires_grad
    ):
        raise ValueError("invalid MegaMHC combination weights")

    if norm_weight is not None:
        if (
            norm_weight.shape != (hidden,)
            or not norm_weight.is_floating_point()
            or norm_weight.device != residual.device
            or norm_weight.requires_grad
        ):
            raise ValueError("invalid MegaMHC normalization weight")
        # vLLM rounds normalization weights to BF16 before multiplication.
        # Triton performs the cast while loading.
        norm_weight = norm_weight.contiguous()

    k = streams * hidden
    block_p = triton.next_power_of_2(mixes)
    q = max(16, block_p)
    if packed_fn is not None and (
        packed_fn.shape not in ((3, q, k), _packed_weight_shape(q, k))
        or packed_fn.dtype != torch.bfloat16
        or packed_fn.device != x.device
        or not packed_fn.is_contiguous()
        or packed_fn.requires_grad
    ):
        raise ValueError("invalid MegaMHC packed projection weights")

    new_post = torch.empty((*outer, streams, 1), device=x.device, dtype=torch.float32)
    new_comb = torch.empty(
        (*outer, streams, streams), device=x.device, dtype=torch.float32
    )
    y = torch.empty_like(x)
    if not tokens:
        return torch.empty_like(residual), new_post, new_comb, y

    block_h = triton.next_power_of_2(hidden)
    comb_res_mix = comb_res_mix.reshape(tokens, streams, streams)
    properties = torch.cuda.get_device_properties(x.device)
    multiprocessors = properties.multi_processor_count
    norm = norm_weight if norm_weight is not None else x
    inputs = (x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, norm)
    outputs = (new_post, new_comb, y)
    scalars = (
        *comb_res_mix.stride(),
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_eps,
    )
    has_norm = norm_weight is not None
    with torch_device_fn.device(x.device):
        if (
            (properties.major, properties.minor) == (8, 0)
            and tokens > multiprocessors
            and block_p <= 32
            and k >= 256
            and _supports_tle(_PIPELINE_TLE_FEATURES)
        ):
            if tokens > 8 * multiprocessors:
                new_residual = _launch_pipeline(
                    inputs,
                    outputs,
                    scalars,
                    tokens,
                    streams,
                    hidden,
                    mixes,
                    q,
                    has_norm,
                    multiprocessors,
                    packed_fn=packed_fn,
                )
                return new_residual.view(residual.shape), *outputs

            # Smaller AIU tiles and additional K partitions expose enough
            # CTAs for mid-size grids. The input stride keeps the AIU
            # transfers aligned, including when projection needs a K tail.
            if k * block_p >= 4096 * multiprocessors and hidden % 8 == 0:
                new_residual = _launch_short_pipeline(
                    inputs,
                    outputs,
                    scalars,
                    tokens,
                    streams,
                    hidden,
                    mixes,
                    q,
                    has_norm,
                    multiprocessors,
                    packed_fn,
                )
                return new_residual.view(residual.shape), *outputs

        new_residual = torch.empty_like(residual)
        # With only one CTA per token, use a wider K tile at low occupancy.
        # More waves favor fewer registers per CTA. Bound the accumulator for
        # larger stream counts as its size is proportional to the mix width.
        if tokens <= 2 * multiprocessors and block_p <= 32:
            block_k, warps = 256, 8
        elif tokens <= 4 * multiprocessors and block_p <= 32:
            block_k, warps = 256, 4
        else:
            block_k, warps = 128, 8 if block_p > 32 else 2
        mega_mhc_kernel[(tokens,)](
            *inputs,
            new_residual,
            *outputs,
            *scalars,
            hidden,
            streams,
            mixes,
            block_p,
            min(block_k, block_h),
            block_h,
            has_norm,
            num_warps=warps,
            enable_fp_fusion=False,
        )
    return new_residual, *outputs


def _launch_short_pipeline(
    inputs,
    outputs,
    scalars,
    tokens,
    streams,
    hidden,
    mixes,
    q,
    has_norm,
    multiprocessors,
    packed,
):
    from flaggems_vllm.runtime.backend._thead.ops.megamhc_tle import (
        mega_mhc_short_epilogue,
        mega_mhc_short_post,
        mega_mhc_short_project,
    )

    x, residual, post, comb, fn, scale, base, norm = inputs
    new_post, new_comb, y = outputs
    # For up to two token waves a 16-row tile exposes more projection CTAs.
    m = 16 if tokens <= 2 * multiprocessors else 32
    rows = 2
    padded = triton.cdiv(tokens, m) * m
    k = streams * hidden
    split_packed = packed is not None and packed.ndim == 4
    split_factor = _SHORT_SPLIT_FACTOR
    splits = _PROJECTION_MAX_SPLITS * split_factor
    if split_packed and k % (splits * _PROJECTION_BLOCK_K):
        # Keep each AIU tile inside its stored weight partition.
        split_factor = 1
        splits = _PROJECTION_MAX_SPLITS
    partial = torch.empty((splits, padded, q), device=x.device, dtype=torch.float32)
    sum_sq = torch.empty((padded,), device=x.device, dtype=torch.float32)
    updated = torch.empty(
        (padded, streams, hidden), device=x.device, dtype=torch.bfloat16
    )
    pack_block = 8192
    pack_jobs = 0
    if packed is None:
        pack_jobs = triton.cdiv(q * k, pack_block)
        packed = torch.empty((3, q, k), device=x.device, dtype=torch.bfloat16)

    # Pack changing weights alongside Post. The GPU stream orders projection
    # and the epilogue without polling across CTAs or extra launches for packing.
    mega_mhc_short_post[(padded // rows + pack_jobs,)](
        x,
        residual,
        post,
        comb,
        fn,
        updated,
        sum_sq,
        packed,
        *scalars[:3],
        tokens,
        hidden,
        streams,
        mixes,
        q,
        rows,
        padded,
        pack_jobs == 0,
        512,
        pack_block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    mega_mhc_short_project[(padded // m, splits)](
        updated,
        packed,
        partial,
        padded,
        k,
        q,
        m,
        splits,
        split_factor,
        split_packed,
        num_warps=2,
        enable_fp_fusion=False,
    )
    mega_mhc_short_epilogue[(triton.cdiv(tokens, rows),)](
        partial,
        sum_sq,
        scale,
        base,
        updated,
        new_post,
        new_comb,
        norm,
        y,
        *scalars[3:],
        tokens,
        hidden,
        streams,
        q,
        padded,
        m,
        splits,
        rows,
        has_norm,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return updated[:tokens]


def _launch_pipeline(
    inputs,
    outputs,
    scalars,
    tokens,
    streams,
    hidden,
    mixes,
    q,
    has_norm,
    multiprocessors,
    *,
    packed_fn=None,
):
    from flaggems_vllm.runtime.backend._thead.ops.megamhc_tle import mega_mhc_pipeline

    device = inputs[0].device
    m, bk, pack_block = 64, _PROJECTION_BLOCK_K, 2048
    groups = triton.cdiv(tokens, m)
    padded = groups * m
    k = streams * hidden
    splits = _projection_splits(k)
    prepacked = packed_fn is not None
    split_packed = prepacked and packed_fn.ndim == 4
    aligned_prepacked = prepacked and hidden % bk == 0
    async_post = (
        streams in (2, 4)
        and hidden % 256 == 0
        and inputs[0].data_ptr() % 16 == 0
        and inputs[1].data_ptr() % 16 == 0
        and _supports_tle(_ASYNC_POST_TLE_FEATURES)
    )
    # Long queues can amortize the drain between staggered stages.
    wave, lag = (8, 2) if groups >= 4 * multiprocessors else (min(groups, 32), 0)
    short_wave = max(1, multiprocessors // 4)
    if aligned_prepacked and groups >= 2 * multiprocessors:
        # A separate packing stage no longer precedes the post and GEMM waves.
        wave, lag = max(1, multiprocessors // 8), 3
    if (
        not prepacked
        and groups <= short_wave + short_wave // 4
        and k * q >= 4096 * multiprocessors
    ):
        # A deep packing queue can dominate dispatch when there are only one
        # or two token waves. Combine packing jobs and stagger the compute.
        wave, lag = min(groups, short_wave), 1
        pack_block = 8192
    waves = triton.cdiv(groups, wave)
    compact_waves = (
        lag > 0
        and groups // wave >= 2 * lag
        and (aligned_prepacked or groups % wave == 0)
    )
    scheduled_groups = groups if compact_waves else (waves + 2 * lag) * wave
    jobs = scheduled_groups * (2 * (m // 8) + splits)
    if not prepacked:
        jobs += triton.cdiv(k * q, pack_block)
        packed_fn = torch.empty((3, q, k), dtype=torch.bfloat16, device=device)

    residual = torch.empty(
        (padded, streams, hidden), dtype=torch.bfloat16, device=device
    )
    # Long queues benefit from streaming residual stores and packing all
    # split-K partials for one token group together.
    long_queue = groups >= (1 if aligned_prepacked else 2) * multiprocessors
    partial_shape = (groups, splits, m, q) if long_queue else (splits, padded, q)
    partial = torch.empty(partial_shape, dtype=torch.float32, device=device)
    sum_sq = torch.empty((padded,), dtype=torch.float32, device=device)
    # Clear the ticket, optional packing counter and two counters per group on
    # the caller's stream, including on each graph replay.
    counters = torch.zeros(
        (1 + int(not prepacked) + 2 * groups,), dtype=torch.int64, device=device
    )
    mega_mhc_pipeline[(jobs,)](
        *inputs,
        residual,
        *outputs,
        counters,
        packed_fn,
        partial,
        sum_sq,
        *scalars,
        tokens,
        hidden,
        streams,
        mixes,
        q,
        m,
        bk,
        splits,
        pack_block,
        wave,
        lag,
        has_norm,
        long_queue,
        compact_waves,
        PREPACKED=prepacked,
        SPLIT_PACKED=split_packed,
        ASYNC_POST=async_post,
        num_warps=2,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return residual[:tokens]
