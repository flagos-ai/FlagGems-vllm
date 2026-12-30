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

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

# Widest row handled by the single-pass whole-row kernel on Ascend. A 4096
# block fits the 192 KiB UB; 8192 already overflows it.
_WHOLE_ROW_MAX_HIDDEN = 4096

_SUPPORTED_INPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@lru_cache(maxsize=16)
def _vector_core_count(device_index: int) -> int:
    return get_device_core_counts(device_index)[1]


def _quant_params(quant_dtype):
    """Return (qmax, min_scaling_factor) for the output dtype."""
    if quant_dtype == torch.int8:
        return 127.0, torch.finfo(torch.float32).eps
    qmax = float(torch.finfo(quant_dtype).max)
    return qmax, 1.0 / (qmax * 512.0)


@triton.jit
def _f32_to_fp8_e4m3fn(y):
    """Bit-exact f32 -> e4m3fn conversion (RNE); clamps |y| to 448 by
    saturating the magnitude bits (positive f32 bit patterns are monotonic).

    The Ascend Triton compiler cannot lower a native fp8 cast, so use the
    integer sequence: normals rebias the exponent and RNE-round the mantissa,
    subnormals use the magic-number add, and int32 stands in for uint32
    because the Ascend compiler rejects ``tl.where`` on uint32.
    """
    b = y.to(tl.int32, bitcast=True)
    a = tl.minimum(b & 0x7FFFFFFF, 0x43E00000)
    r_norm = (a + ((a >> 20) & 1) - 0x3BF80001) >> 20
    r_sub = (a.to(tl.float32, bitcast=True) * 512.0 + 8388608.0).to(
        tl.int32, bitcast=True
    ) - 0x4B000000
    r = tl.where(a >= 0x3C800000, r_norm, r_sub)
    return (r | ((b >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def _whole_row_body(
    row_id,
    out_ptr,
    in_ptr,
    w_f32,
    scale_ptr,
    residual_ptr,
    scale_ub_ptr,
    hidden_size,
    in_row_stride,
    eps,
    qmax: tl.constexpr,
    min_scale: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_SCALE_UB: tl.constexpr,
    IS_INT8: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = row_id * hidden_size
    row_in = row_id * in_row_stride
    offs = tl.arange(0, BLOCK_N)
    mask = offs < hidden_size
    in_ty = in_ptr.dtype.element_ty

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

    # vLLM rounds the RMS-scaled value back to scalar_t before multiplying by
    # the weight, and PyTorch does that multiply with fp32 opmath.
    x_norm = (x * rms).to(in_ty)
    x_norm = (x_norm.to(tl.float32) * w_f32).to(in_ty).to(tl.float32)

    amax = tl.max(tl.abs(x_norm), axis=0)
    if HAS_SCALE_UB:
        amax = tl.minimum(amax, tl.load(scale_ub_ptr))
    scale = amax / qmax
    scale = tl.maximum(scale, min_scale)
    tl.store(scale_ptr + row_id, scale)

    if IS_INT8:
        y = x_norm * (1.0 / scale)
        # RNE rounding via the 1.5*2^23 magic add (ulp is 1 in the
        # mantissa for |y| < 2^22). The bias subtraction and clamp are
        # unnecessary: |y| <= qmax, and the low byte already holds the
        # signed int8 result (0x4B400000 has a zero low byte).
        out_val = (
            (y + 12582912.0).to(tl.int32, bitcast=True).to(out_ptr.dtype.element_ty)
        )
    else:
        inv_scale = 1.0 / scale
        y = x_norm * inv_scale
        out_val = _f32_to_fp8_e4m3fn(y)
    tl.store(out_ptr + row + offs, out_val, mask=mask)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config(
        "rms_norm_dynamic_per_token_quant_ascend_whole_row"
    ),
    key=["hidden_size"],
    strategy=["default"],
    # Autotuning runs every candidate on the same arguments; the kernel
    # updates the residual in place, so restore it before each trial.
    restore_value=["residual_ptr"],
)
@triton.heuristics(
    values={"BLOCK_N": lambda args: triton.next_power_of_2(args["hidden_size"])}
)
@triton.jit(do_not_specialize=["num_tokens", "eps", "in_row_stride"])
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
    qmax: tl.constexpr,
    min_scale: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_SCALE_UB: tl.constexpr,
    IS_INT8: tl.constexpr,
    SINGLE_ROW: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < hidden_size
    # Loop-invariant weight preload shared by all rows of this program.
    w_f32 = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    if SINGLE_ROW:
        _whole_row_body(
            pid,
            out_ptr,
            in_ptr,
            w_f32,
            scale_ptr,
            residual_ptr,
            scale_ub_ptr,
            hidden_size,
            in_row_stride,
            eps,
            qmax,
            min_scale,
            HAS_RESIDUAL,
            HAS_SCALE_UB,
            IS_INT8,
            BLOCK_N,
        )
    else:
        num_progs = tl.num_programs(0)
        rows_per_prog = (num_tokens + num_progs - 1) // num_progs
        row_start = pid * rows_per_prog
        row_end = tl.minimum(row_start + rows_per_prog, num_tokens)
        for row_id in tl.range(row_start, row_end):
            _whole_row_body(
                row_id,
                out_ptr,
                in_ptr,
                w_f32,
                scale_ptr,
                residual_ptr,
                scale_ub_ptr,
                hidden_size,
                in_row_stride,
                eps,
                qmax,
                min_scale,
                HAS_RESIDUAL,
                HAS_SCALE_UB,
                IS_INT8,
                BLOCK_N,
            )


@triton.jit
def _tiled_row_body(
    row_id,
    out_ptr,
    in_ptr,
    w_ptr,
    scale_ptr,
    residual_ptr,
    scale_ub_ptr,
    ws_ptr,
    hidden_size,
    in_row_stride,
    eps,
    qmax: tl.constexpr,
    min_scale: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_SCALE_UB: tl.constexpr,
    IS_INT8: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = row_id * hidden_size
    row_in = row_id * in_row_stride
    offs = tl.arange(0, BLOCK_N)
    in_ty = in_ptr.dtype.element_ty

    # Pass 1: row sum of squares (reduction order is block-sequential).
    sum_sq = 0.0
    for start in range(0, hidden_size, BLOCK_N):
        idx = start + offs
        mask = idx < hidden_size
        x = tl.load(in_ptr + row_in + idx, mask=mask, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            x += tl.load(residual_ptr + row + idx, mask=mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=0)

    rms = 1.0 / tl.sqrt(sum_sq / hidden_size + eps)

    # Pass 2: compute the normalized, weighted row once, update the residual
    # in place, materialize the normalized row to the workspace and reduce its
    # amax.
    amax = 0.0
    for start in range(0, hidden_size, BLOCK_N):
        idx = start + offs
        mask = idx < hidden_size
        x = tl.load(in_ptr + row_in + idx, mask=mask, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            x += tl.load(residual_ptr + row + idx, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                residual_ptr + row + idx,
                x.to(residual_ptr.dtype.element_ty),
                mask=mask,
            )
        w = tl.load(w_ptr + idx, mask=mask, other=0.0)
        x_norm_t = (x * rms).to(in_ty)
        x_norm_t = (x_norm_t.to(tl.float32) * w.to(tl.float32)).to(in_ty)
        tl.store(ws_ptr + row + idx, x_norm_t, mask=mask)
        x_norm = x_norm_t.to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x_norm), axis=0))

    if HAS_SCALE_UB:
        amax = tl.minimum(amax, tl.load(scale_ub_ptr))
    scale = amax / qmax
    scale = tl.maximum(scale, min_scale)
    tl.store(scale_ptr + row_id, scale)

    # Pass 3: reload the normalized row from the workspace and quantize.
    for start in range(0, hidden_size, BLOCK_N):
        idx = start + offs
        mask = idx < hidden_size
        x_norm = tl.load(ws_ptr + row + idx, mask=mask, other=0.0).to(tl.float32)

        if IS_INT8:
            y = x_norm * (1.0 / scale)
            out_val = (
                (y + 12582912.0).to(tl.int32, bitcast=True).to(out_ptr.dtype.element_ty)
            )
        else:
            inv_scale = 1.0 / scale
            y = x_norm * inv_scale
            out_val = _f32_to_fp8_e4m3fn(y)
        tl.store(out_ptr + row + idx, out_val, mask=mask)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("rms_norm_dynamic_per_token_quant_ascend_tiled"),
    key=["hidden_size"],
    strategy=["default"],
    restore_value=["residual_ptr"],
)
@triton.jit(do_not_specialize=["num_tokens", "eps", "in_row_stride"])
def _rms_norm_dynamic_per_token_quant_tiled_kernel(
    out_ptr,
    in_ptr,
    w_ptr,
    scale_ptr,
    residual_ptr,
    scale_ub_ptr,
    ws_ptr,
    num_tokens,
    hidden_size,
    in_row_stride,
    eps,
    qmax: tl.constexpr,
    min_scale: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_SCALE_UB: tl.constexpr,
    IS_INT8: tl.constexpr,
    SINGLE_ROW: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    if SINGLE_ROW:
        _tiled_row_body(
            pid,
            out_ptr,
            in_ptr,
            w_ptr,
            scale_ptr,
            residual_ptr,
            scale_ub_ptr,
            ws_ptr,
            hidden_size,
            in_row_stride,
            eps,
            qmax,
            min_scale,
            HAS_RESIDUAL,
            HAS_SCALE_UB,
            IS_INT8,
            BLOCK_N,
        )
    else:
        num_progs = tl.num_programs(0)
        rows_per_prog = (num_tokens + num_progs - 1) // num_progs
        row_start = pid * rows_per_prog
        row_end = tl.minimum(row_start + rows_per_prog, num_tokens)
        for row_id in tl.range(row_start, row_end):
            _tiled_row_body(
                row_id,
                out_ptr,
                in_ptr,
                w_ptr,
                scale_ptr,
                residual_ptr,
                scale_ub_ptr,
                ws_ptr,
                hidden_size,
                in_row_stride,
                eps,
                qmax,
                min_scale,
                HAS_RESIDUAL,
                HAS_SCALE_UB,
                IS_INT8,
                BLOCK_N,
            )


def _validate_inputs(input, weight, quant_dtype, scale_ub, residual):
    """Validate the operator inputs and return whether output is int8."""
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
    elif quant_dtype == getattr(torch, "float8_e4m3fn", None):
        is_int8 = False
    else:
        raise NotImplementedError(
            f"rms_norm_dynamic_per_token_quant: unsupported quant dtype "
            f"{quant_dtype} on Ascend; expected torch.int8 or an FP8 e4m3fn dtype"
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

    qmax, min_scale = _quant_params(quant_dtype)

    input_2d = input.view(-1, hidden_size)
    in_row_stride = input_2d.stride(0)
    output_2d = output.view(-1, hidden_size)
    # The Ascend compiler has no fp8-typed store, so the fp8 path writes raw
    # bit patterns through a uint8 view of the output tensor.
    output_arg = output_2d if is_int8 else output_2d.view(torch.uint8)
    residual_2d = residual.view(-1, hidden_size) if residual is not None else None
    # Dummy pointers for the constexpr-pruned branches.
    residual_arg = residual_2d if residual_2d is not None else scales
    scale_ub_arg = scale_ub if scale_ub is not None else scales

    device_index = input.device.index
    if device_index is None:
        device_index = runtime.torch_device_fn.current_device()
    num_cores = _vector_core_count(device_index)
    grid = (min(num_tokens, num_cores),)
    meta = {
        "HAS_RESIDUAL": residual is not None,
        "HAS_SCALE_UB": scale_ub is not None,
        "IS_INT8": is_int8,
        "SINGLE_ROW": num_tokens <= num_cores,
    }

    if hidden_size <= _WHOLE_ROW_MAX_HIDDEN:
        _rms_norm_dynamic_per_token_quant_whole_row_kernel[grid](
            output_arg,
            input_2d,
            weight,
            scales,
            residual_arg,
            scale_ub_arg,
            num_tokens,
            hidden_size,
            in_row_stride,
            epsilon,
            qmax,
            min_scale,
            **meta,
        )
    else:
        # UB cannot hold a full wide row: pass 2 materializes the normalized
        # row to this workspace so pass 3 reloads it instead of recomputing
        # input+residual, casts, RMS scale and weight multiply a second time.
        ws = torch.empty(input.shape, dtype=input.dtype, device=input.device)
        ws_2d = ws.view(-1, hidden_size)
        _rms_norm_dynamic_per_token_quant_tiled_kernel[grid](
            output_arg,
            input_2d,
            weight,
            scales,
            residual_arg,
            scale_ub_arg,
            ws_2d,
            num_tokens,
            hidden_size,
            in_row_stride,
            epsilon,
            qmax,
            min_scale,
            **meta,
        )


def rms_norm_dynamic_per_token_quant(
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    quant_dtype: torch.dtype,
    scale_ub: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + residual add + dynamic per-token quantization on Ascend.

    Args:
        input: input activations, shape ``[..., hidden_size]``; the last
            dimension must be contiguous (rows may carry padding), dtype
            float16/bfloat16/float32.
        weight: contiguous RMSNorm weight, shape ``[hidden_size]``, same dtype
            as ``input``.
        epsilon: RMSNorm epsilon.
        quant_dtype: ``torch.int8`` or ``torch.float8_e4m3fn``.
        scale_ub: optional fp32 scalar upper bound applied to the per-token
            amax *before* dividing by ``qmax``. FP8 only.
        residual: optional contiguous tensor with the same shape/dtype as
            ``input``. Updated in place to ``input + residual``.

    Returns:
        ``(output, scales)`` where ``output`` has the same shape as ``input``
        and ``scales`` has shape ``[num_tokens, 1]`` in float32.
    """
    logger.debug("GEMS_ASCEND RMS_NORM_DYNAMIC_PER_TOKEN_QUANT")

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
