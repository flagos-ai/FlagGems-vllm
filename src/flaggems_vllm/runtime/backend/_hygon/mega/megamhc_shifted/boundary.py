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

"""Two-stage DeepSeek-V4.1 shifted mHC for the Hygon decode boundary."""

import torch
import triton

from ._mhc_shared import _HAS_TLE_EXTRACT
from .api import (
    _HIDDEN,
    _K,
    _LOGITS,
    _MMA,
    _POST_WARPS,
    _STREAMS,
    _WAVE,
    _check_device,
    _schedule,
)
from .boundary_kernel import (
    _boundary_norm_mix_kernel,
    _boundary_partials_kernel,
    _boundary_project_kernel,
)

__all__ = ["mega_mhc_shifted_norm", "mega_mhc_shifted_partials"]

_RMS_EPS = 1e-20
_HC_EPS = 1e-6
_ITERS = 20
_CHUNK = 2048


def _rows(x):
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.size(1) != _HIDDEN:
        raise ValueError("Expected a [N, 5120] tensor")
    if not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("Expected contiguous BF16 rows on a Hygon device")
    n = x.size(0)
    if n * _K >= 2**31:
        raise NotImplementedError("Deferred mHC requires int32 element offsets")
    return n


def _require(x, name, device, shape, dtype):
    if not isinstance(x, torch.Tensor) or x.shape != shape or x.dtype != dtype:
        raise ValueError(f"{name} must have shape {shape} and dtype {dtype}")
    if x.device != device or not x.is_contiguous():
        raise ValueError(f"{name} must be contiguous on {device}")


def _outputs(out, specs, inputs):
    device = inputs[0].device
    if out is None:
        return tuple(torch.empty(shape, dtype=dt, device=device) for shape, dt in specs)
    if not isinstance(out, tuple) or len(out) != len(specs):
        raise ValueError(f"Expected a tuple of {len(specs)} output tensors")
    # Caller-provided outputs can be slices. Check actual byte spans, not
    # storage identity, so disjoint views into a workspace are allowed.
    for i, (dst, (shape, dt)) in enumerate(zip(out, specs)):
        _require(dst, f"out[{i}]", device, shape, dt)
        if dst.numel():
            start = dst.data_ptr()
            end = start + dst.numel() * dst.element_size()
            for other in inputs + out[:i]:
                p = other.data_ptr()
                if start < p + other.numel() * other.element_size() and p < end:
                    raise ValueError(
                        "Boundary output overlaps an input or another output"
                    )
    return out


def _layout(n, device):
    # Select using the same work / CU model as graph decode, independently
    # of the RTNE rule of this operator. No per-row-count launch cache.
    cu = _check_device(device.index)
    if not n:
        # Empty batches return native-shaped buffers and never issue a grid.
        return _HIDDEN // _WAVE, None
    _, splits, _, gemm = _schedule(n, cu, False, _HAS_TLE_EXTRACT)
    # With one K tile per split, let one wave own the row sums and both
    # 16-column tiles. This avoids a cross-wave reduction of the squares.
    if gemm is not None and splits * gemm[1] == _K:
        gemm = (_MMA, gemm[1], 1)
    return splits, gemm


def mega_mhc_shifted_partials(
    x, residual, post_layer_mix, comb_res_mix, pre_mix, fn, *, out=None
):
    """Apply a regular pending Post, collapse with pre_mix, and project.

    x and residual are contiguous BF16 [N,5120] and [N,4,5120]. The incoming
    coefficients and the [24,20480] projection are FP32. Returns updated
    residual, unnormalized BF16 rows, and FP32 partials [S,N,24] and [S,N].
    Optional out=(updated, rows) supplies the first two destinations.
    Empty rows are allowed. The caller handles absent Post or Pre inputs.
    """
    n = _rows(x)
    d = x.device
    hc = _STREAMS
    _require(residual, "residual", d, (n, hc, _HIDDEN), torch.bfloat16)
    if isinstance(post_layer_mix, torch.Tensor) and post_layer_mix.ndim == 3:
        _require(post_layer_mix, "post_layer_mix", d, (n, hc, 1), torch.float32)
    else:
        _require(post_layer_mix, "post_layer_mix", d, (n, hc), torch.float32)
    _require(comb_res_mix, "comb_res_mix", d, (n, hc, hc), torch.float32)
    _require(pre_mix, "pre_mix", d, (n, hc), torch.float32)
    _require(fn, "fn", d, (_LOGITS, _K), torch.float32)
    splits, gemm = _layout(n, d)
    inputs = (x, residual, post_layer_mix, comb_res_mix, pre_mix, fn)
    updated, y = _outputs(
        out, ((residual.shape, residual.dtype), (x.shape, x.dtype)), inputs
    )
    mix = fn.new_empty((splits, n, _LOGITS))
    sq = fn.new_empty((splits, n))
    if n:
        direct = gemm is None
        # The separate GEMM owns K partitioning and the squared norms.
        # Post can use a wider tile independent of the projection layout.
        span = _HIDDEN // splits if direct else _WAVE * _POST_WARPS
        with torch.cuda.device(d):
            _boundary_partials_kernel[(n, _HIDDEN // span, 3 if direct else 1)](
                *inputs,
                updated,
                y,
                mix,
                sq,
                H=_HIDDEN,
                BLOCK=span,
                DIRECT=direct,
                num_warps=1 if direct else 4,
                num_stages=1,
                enable_fp_fusion=False,
            )
            if not direct:
                bm, bk, warps = gemm
                _boundary_project_kernel[(triton.cdiv(n, bm), splits, 1)](
                    updated,
                    fn,
                    mix,
                    sq,
                    n,
                    K=_K,
                    SPLITS=splits,
                    BLOCK_M=bm,
                    BLOCK_K=bk,
                    num_warps=warps,
                    num_stages=1,
                    kpack=2,
                )
    return updated, y, mix, sq


def mega_mhc_shifted_norm(
    y, norm_weight, part_mix, part_sq, hc_scale, hc_base, *, quantize=True, mix_out=None
):
    """Finish the paired partials with V4.1 RMSNorm and 20 Sinkhorn iterations.

    Returns (norm, q, scale, next_pre, post, comb). Quantization uses E4M3FN
    and an FP32 [N,1] dequantization scale from the rounded BF16 norm.
    q and scale are None when quantize=False. Optional mix_out supplies
    FP32 [N,4], [N,4] and [N,4,4] destinations in pre, post, comb order.
    The V4.1 RMS and mixing epsilons are 1e-20 and 1e-6 respectively.
    """
    if not isinstance(quantize, bool):
        raise TypeError("quantize must be a bool")
    n = _rows(y)
    d = y.device
    splits, _ = _layout(n, d)
    _require(norm_weight, "norm_weight", d, (_HIDDEN,), torch.bfloat16)
    _require(part_mix, "part_mix", d, (splits, n, _LOGITS), torch.float32)
    _require(part_sq, "part_sq", d, (splits, n), torch.float32)
    _require(hc_scale, "hc_scale", d, (3,), torch.float32)
    _require(hc_base, "hc_base", d, (_LOGITS,), torch.float32)
    inputs = (y, norm_weight, part_mix, part_sq, hc_scale, hc_base)
    coeff = ((n, _STREAMS), torch.float32)
    pre, post, comb = _outputs(
        mix_out, (coeff, coeff, ((n, _STREAMS, _STREAMS), torch.float32)), inputs
    )
    norm = torch.empty_like(y)
    q = torch.empty_like(y, dtype=torch.float8_e4m3fn) if quantize else None
    scale = hc_scale.new_empty((n, 1)) if quantize else None
    if n:
        with torch.cuda.device(d):
            _boundary_norm_mix_kernel[(n, 3)](
                *inputs,
                norm,
                q if quantize else norm,
                scale if quantize else part_sq,
                pre,
                post,
                comb,
                n,
                H=_HIDDEN,
                SPLITS=splits,
                # Use up to one 16x16 tile per four-wave program. The
                # factor of splits keeps the reduction tail-free.
                BLOCK_S=min(_MMA, splits & -splits),
                PAD=triton.next_power_of_2(splits),
                CHUNK=_CHUNK,
                RMS_EPS=_RMS_EPS,
                HC_EPS=_HC_EPS,
                ITERS=_ITERS,
                QUANT=quantize,
                USE_TLE=_HAS_TLE_EXTRACT,
                num_warps=4,
                num_stages=1,
            )
    return norm, q, scale, pre, post, comb
