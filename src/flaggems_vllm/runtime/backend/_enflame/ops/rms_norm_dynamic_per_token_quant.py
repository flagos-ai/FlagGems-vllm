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

"""Fused RMSNorm + optional residual add + dynamic per-token quantization.

This mirrors vLLM's ``_custom_ops.rms_norm_dynamic_per_token_quant`` (CUDA
kernel ``rms_norm_dynamic_per_token_quant_kernel``):

    x      = fp32(input) + fp32(residual)          (if residual is given)
    rms    = rsqrt(mean(x^2, dim=-1) + epsilon)
    x_norm = fp32(fp32(x * rms).to(input.dtype) * weight)
    amax   = max(|x_norm|, dim=-1)
    amax   = min(amax, scale_ub)                   (fp8 only)
    scale  = max(amax / qmax, min_scaling_factor)
    out    = clamp(x_norm / scale, qmin, qmax).to(quant_dtype)
    residual = x.to(residual.dtype)                (in place, if given)

``min_scaling_factor`` follows vLLM: float32 epsilon for int8 and
``1 / (qmax * 512)`` for fp8. ``scale_ub`` is only accepted for fp8 output,
also matching vLLM. The normalized value is rounded to the input dtype
*before* multiplying by ``weight``, so the numerics match the native kernel.

Layout contract: ``input`` must have a contiguous last dimension
(``stride(-1) == 1``) and be viewable as ``[num_tokens, hidden_size]``, matching
vLLM's CUDA kernel (row padding is supported and passed as a row stride).
``weight`` and ``residual`` must be contiguous. Unsupported layouts raise
``NotImplementedError`` instead of silently producing wrong results.
"""

import logging

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

# Rows up to this size are loaded whole into registers, which gives a single
# global-memory read of input/residual. Larger rows use the three-pass path.
# A 16K-wide fp32 row compiles to <=128 registers at 16 warps on SM90 with no
# spills, so 16384 stays on the single-read path.
_WHOLE_ROW_MAX_HIDDEN = 16384

# Enflame launcher rejects grid.x > 65535; larger row counts loop in-kernel.
_MAX_GRID_X = 65535

_SUPPORTED_INPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_FP8_QUANT_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
    )
    if dtype is not None
)


def _quant_params(quant_dtype):
    """Return (qmin, qmax, min_scaling_factor) for the output dtype."""
    if quant_dtype == torch.int8:
        return -128.0, 127.0, torch.finfo(torch.float32).eps
    if quant_dtype is getattr(torch, "float8_e4m3fnuz", None):
        # vLLM clamps FNUZ platforms to +/-224 even though the dtype's max is
        # 240; keep that convention so scales match the native kernel.
        qmin, qmax = -224.0, 224.0
    else:
        finfo = torch.finfo(quant_dtype)
        qmin, qmax = float(finfo.min), float(finfo.max)
    return qmin, qmax, 1.0 / (qmax * 512.0)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("rms_norm_dynamic_per_token_quant_whole_row"),
    key=["hidden_size"],
    strategy=["default"],
    # Autotuning runs every candidate on the same arguments; the kernel
    # updates the residual in place, so restore it before each trial.
    restore_value=["residual_ptr"],
)
@triton.heuristics(
    values={"BLOCK_N": lambda args: triton.next_power_of_2(args["hidden_size"])}
)
@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "eps",
        "qmin",
        "qmax",
        "min_scale",
        "in_row_stride",
    ]
)
def _rms_norm_dynamic_per_token_quant_whole_row_kernel(
    out_ptr,
    in_ptr,
    w_ptr,
    scale_ptr,
    residual_ptr,
    scale_ub_ptr,
    num_tokens,
    hidden_size,
    in_row_stride,
    eps,
    qmin,
    qmax,
    min_scale,
    HAS_RESIDUAL: tl.constexpr,
    HAS_SCALE_UB: tl.constexpr,
    IS_INT8: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PLACEHOLDER_UNUSED: tl.constexpr = 1,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < hidden_size
    in_ty = in_ptr.dtype.element_ty
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)

    for row_id in tl.range(pid, num_tokens, num_progs):
        row = row_id.to(tl.int64) * hidden_size
        row_in = row_id.to(tl.int64) * in_row_stride

        x = tl.load(in_ptr + row_in + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            x += tl.load(residual_ptr + row + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                residual_ptr + row + offs,
                x.to(residual_ptr.dtype.element_ty),
                mask=mask,
            )

        sum_sq = tl.sum(x * x, axis=0)
        rms = 1.0 / tl.sqrt(sum_sq / hidden_size + eps)

        # vLLM rounds the RMS-scaled value back to scalar_t before multiplying
        # by the weight, and PyTorch does that multiply with fp32 opmath.
        x_norm = (x * rms).to(in_ty)
        x_norm = (x_norm.to(tl.float32) * w.to(tl.float32)).to(in_ty).to(tl.float32)

        amax = tl.max(tl.abs(x_norm), axis=0)
        if HAS_SCALE_UB:
            amax = tl.minimum(amax, tl.load(scale_ub_ptr))
        scale = amax / qmax
        scale = tl.maximum(scale, min_scale)
        tl.store(scale_ptr + row_id, scale)

        if IS_INT8:
            y = x_norm * (1.0 / scale)
            y = tldevice.nearbyint(y)
        else:
            y = x_norm / scale
        y = tl.minimum(tl.maximum(y, qmin), qmax)
        tl.store(out_ptr + row + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("rms_norm_dynamic_per_token_quant_tiled"),
    key=["hidden_size"],
    strategy=["default"],
    restore_value=["residual_ptr"],
)
@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "eps",
        "qmin",
        "qmax",
        "min_scale",
        "in_row_stride",
    ]
)
def _rms_norm_dynamic_per_token_quant_tiled_kernel(
    out_ptr,
    in_ptr,
    w_ptr,
    scale_ptr,
    residual_ptr,
    scale_ub_ptr,
    num_tokens,
    hidden_size,
    in_row_stride,
    eps,
    qmin,
    qmax,
    min_scale,
    HAS_RESIDUAL: tl.constexpr,
    HAS_SCALE_UB: tl.constexpr,
    IS_INT8: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_N)
    in_ty = in_ptr.dtype.element_ty

    for row_id in tl.range(pid, num_tokens, num_progs):
        row = row_id.to(tl.int64) * hidden_size
        row_in = row_id.to(tl.int64) * in_row_stride

        # Pass 1: row sum of squares (reduction order is block-sequential).
        sum_sq = 0.0
        for start in range(0, hidden_size, BLOCK_N):
            idx = start + offs
            mask = idx < hidden_size
            x = tl.load(in_ptr + row_in + idx, mask=mask, other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                x += tl.load(residual_ptr + row + idx, mask=mask, other=0.0).to(
                    tl.float32
                )
            sum_sq += tl.sum(x * x, axis=0)

        rms = 1.0 / tl.sqrt(sum_sq / hidden_size + eps)

        # Pass 2: amax of the normalized, weighted row.
        amax = 0.0
        for start in range(0, hidden_size, BLOCK_N):
            idx = start + offs
            mask = idx < hidden_size
            x = tl.load(in_ptr + row_in + idx, mask=mask, other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                x += tl.load(residual_ptr + row + idx, mask=mask, other=0.0).to(
                    tl.float32
                )
            w = tl.load(w_ptr + idx, mask=mask, other=0.0)
            x_norm = (x * rms).to(in_ty)
            x_norm = (x_norm.to(tl.float32) * w.to(tl.float32)).to(in_ty).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x_norm), axis=0))

        if HAS_SCALE_UB:
            amax = tl.minimum(amax, tl.load(scale_ub_ptr))
        scale = amax / qmax
        scale = tl.maximum(scale, min_scale)
        tl.store(scale_ptr + row_id, scale)

        # Pass 3: quantize and write the residual back in place.
        for start in range(0, hidden_size, BLOCK_N):
            idx = start + offs
            mask = idx < hidden_size
            x = tl.load(in_ptr + row_in + idx, mask=mask, other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                x += tl.load(residual_ptr + row + idx, mask=mask, other=0.0).to(
                    tl.float32
                )
                tl.store(
                    residual_ptr + row + idx,
                    x.to(residual_ptr.dtype.element_ty),
                    mask=mask,
                )
            w = tl.load(w_ptr + idx, mask=mask, other=0.0)
            x_norm = (x * rms).to(in_ty)
            x_norm = (x_norm.to(tl.float32) * w.to(tl.float32)).to(in_ty).to(tl.float32)

            if IS_INT8:
                y = x_norm * (1.0 / scale)
                y = tldevice.nearbyint(y)
            else:
                y = x_norm / scale
            y = tl.minimum(tl.maximum(y, qmin), qmax)
            tl.store(out_ptr + row + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


def _validate_inputs(input, weight, quant_dtype, scale_ub, residual):
    """Validate the operator inputs."""
    if input.dim() == 0:
        raise ValueError("input must have at least one dimension")
    if input.dtype not in _SUPPORTED_INPUT_DTYPES:
        raise NotImplementedError(
            f"rms_norm_dynamic_per_token_quant: unsupported input dtype "
            f"{input.dtype}; expected float16, bfloat16 or float32"
        )
    if input.stride(-1) != 1:
        raise NotImplementedError(
            "rms_norm_dynamic_per_token_quant: input must be contiguous in "
            "its last dimension"
        )
    if weight.dtype != input.dtype:
        raise ValueError("weight and input must have the same dtype")
    if weight.dim() != 1 or weight.numel() != input.shape[-1]:
        raise ValueError("weight must be 1-D with length equal to input.shape[-1]")
    if weight.device != input.device:
        raise ValueError("weight and input must be on the same device")
    if not weight.is_contiguous():
        raise NotImplementedError(
            "rms_norm_dynamic_per_token_quant: weight must be contiguous"
        )

    if quant_dtype == torch.int8:
        is_int8 = True
    elif quant_dtype in _FP8_QUANT_DTYPES:
        is_int8 = False
    else:
        raise NotImplementedError(
            f"rms_norm_dynamic_per_token_quant: unsupported quant dtype "
            f"{quant_dtype}; expected torch.int8 or an FP8 e4m3 dtype"
        )

    if scale_ub is not None:
        if is_int8:
            raise ValueError("scale_ub is only supported with FP8 output")
        if scale_ub.numel() != 1 or scale_ub.dtype != torch.float32:
            raise ValueError("scale_ub must be a float32 scalar tensor")
        if scale_ub.device != input.device:
            raise ValueError("scale_ub and input must be on the same device")
        if not scale_ub.is_contiguous():
            raise NotImplementedError(
                "rms_norm_dynamic_per_token_quant: scale_ub must be contiguous"
            )

    if residual is not None:
        if residual.shape != input.shape:
            raise ValueError("residual must have the same shape as input")
        if residual.dtype != input.dtype:
            raise ValueError("residual and input must have the same dtype")
        if residual.device != input.device:
            raise ValueError("residual and input must be on the same device")
        if not residual.is_contiguous():
            raise NotImplementedError(
                "rms_norm_dynamic_per_token_quant: residual must be contiguous"
            )

    if input.shape[-1] == 0:
        raise NotImplementedError(
            "rms_norm_dynamic_per_token_quant: hidden_size must be greater than 0"
        )
    try:
        input.view(-1, input.shape[-1])
    except RuntimeError as exc:
        raise NotImplementedError(
            "rms_norm_dynamic_per_token_quant: input must be viewable as "
            "[num_tokens, hidden_size]"
        ) from exc
    return is_int8


def _launch(
    output,
    input,
    weight,
    scales,
    epsilon,
    quant_dtype,
    scale_ub,
    residual,
    is_int8,
):
    hidden_size = input.shape[-1]
    num_tokens = input.numel() // hidden_size
    if num_tokens == 0:
        return

    qmin, qmax, min_scale = _quant_params(quant_dtype)

    input_2d = input.view(-1, hidden_size)
    in_row_stride = input_2d.stride(0)
    output_2d = output.view(-1, hidden_size)
    residual_2d = residual.view(-1, hidden_size) if residual is not None else None
    # Dummy pointers for the constexpr-pruned branches.
    residual_arg = residual_2d if residual_2d is not None else scales
    scale_ub_arg = scale_ub if scale_ub is not None else scales

    if hidden_size <= _WHOLE_ROW_MAX_HIDDEN:
        kernel = _rms_norm_dynamic_per_token_quant_whole_row_kernel
    else:
        kernel = _rms_norm_dynamic_per_token_quant_tiled_kernel

    grid = (min(num_tokens, _MAX_GRID_X),)
    kernel[grid](
        output_2d,
        input_2d,
        weight,
        scales,
        residual_arg,
        scale_ub_arg,
        num_tokens,
        hidden_size,
        in_row_stride,
        epsilon,
        qmin,
        qmax,
        min_scale,
        HAS_RESIDUAL=residual is not None,
        HAS_SCALE_UB=scale_ub is not None,
        IS_INT8=is_int8,
    )


def rms_norm_dynamic_per_token_quant(
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    quant_dtype: torch.dtype,
    scale_ub: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + residual add + dynamic per-token quantization.

    Args:
        input: input activations, shape ``[..., hidden_size]``; the last
            dimension must be contiguous (rows may carry padding), dtype
            float16/bfloat16/float32.
        weight: contiguous RMSNorm weight, shape ``[hidden_size]``, same dtype
            as ``input``.
        epsilon: RMSNorm epsilon.
        quant_dtype: ``torch.int8`` or an FP8 e4m3 dtype.
        scale_ub: optional fp32 scalar upper bound applied to the per-token
            amax *before* dividing by ``qmax``. FP8 only.
        residual: optional contiguous tensor with the same shape/dtype as
            ``input``. Updated in place to ``input + residual``.

    Returns:
        ``(output, scales)`` where ``output`` has the same shape as ``input``
        and ``scales`` has shape ``[num_tokens, 1]`` in float32.
    """
    logger.debug("GEMS_ENFLAME RMS_NORM_DYNAMIC_PER_TOKEN_QUANT")

    epsilon = float(epsilon)
    is_int8 = _validate_inputs(input, weight, quant_dtype, scale_ub, residual)
    hidden_size = input.shape[-1]
    num_tokens = input.numel() // hidden_size

    output = torch.empty(input.shape, dtype=quant_dtype, device=input.device)
    scales = torch.empty((num_tokens, 1), dtype=torch.float32, device=input.device)
    _launch(
        output,
        input,
        weight,
        scales,
        epsilon,
        quant_dtype,
        scale_ub,
        residual,
        is_int8,
    )
    return output, scales
