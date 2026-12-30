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

import pytest
import torch

import flaggems_vllm
from baseline import rms_norm_dynamic_per_token_quant as workloads

from . import accuracy_utils as utils
from . import conftest as cfg

DEVICE = flaggems_vllm.device

_VLLM_NATIVE_OP = workloads.native()
FP8_QUANT_DTYPE = workloads._fp8_quant_dtype()
QUANT_DTYPES = [torch.int8] + ([FP8_QUANT_DTYPE] if FP8_QUANT_DTYPE else [])
# scale_ub is only valid for FP8 output. Do not generate the int8+scale_ub
# combination just to skip it; its rejection is covered by
# test_rms_norm_dynamic_per_token_quant_scale_ub_int8_raises.
QUANT_SCALE_CASES = [(quant_dtype, None) for quant_dtype in QUANT_DTYPES]
if FP8_QUANT_DTYPE is not None:
    QUANT_SCALE_CASES.append((FP8_QUANT_DTYPE, 2.0))

if cfg.QUICK_MODE:
    SHAPES = [
        (1, 2048),
        (7, 4096),
        (16, 5120),
        (2, 3, 4096),  # 3-D input: leading dims flattened to num_tokens=6
    ]
    DTYPES = [torch.bfloat16]
else:
    SHAPES = [
        (1, 2048),
        (7, 2048),
        (128, 4096),
        (83, 5120),
        (1, 7168),
        (16, 8192),
        (4, 13824),
        (2, 16384),
        (2, 16385),
        (2, 17),
        (3, 1),
        (0, 4096),
        (2, 3, 4096),
    ]
    DTYPES = utils.FLOAT_DTYPES

if cfg.QUICK_MODE:
    NATIVE_REF_SHAPES = [(1, 2048)]
else:
    NATIVE_REF_SHAPES = [(1, 2048), (7, 2048), (83, 5120), (4, 13824), (2, 16385)]


def _ref_quant_params(quant_dtype):
    if quant_dtype == torch.int8:
        return -128.0, 127.0, torch.finfo(torch.float32).eps
    if quant_dtype is getattr(torch, "float8_e4m3fnuz", None):
        qmin, qmax = -224.0, 224.0
    else:
        finfo = torch.finfo(quant_dtype)
        qmin, qmax = float(finfo.min), float(finfo.max)
    return qmin, qmax, 1.0 / (qmax * 512.0)


def _f32_to_fp8_e4m3fn(y):
    """Bit-exact f32 -> e4m3fn conversion (RNE); `y` must be finite and
    pre-clamped to [-448, 448].

    torch_npu cannot cast fp32 -> float8_e4m3fn on device, so mirror in torch
    the branchless integer sequence the Ascend Triton kernel uses and return
    the fp8 tensor via a uint8 bitcast.
    """
    b = y.view(torch.int32)
    a = b & 0x7FFFFFFF
    t = a - 0x3C000000
    t += 0x0007FFFF + ((t >> 20) & 1)
    r_norm = t >> 20
    r_sub = (a.view(torch.float32) * 512.0 + 8388608.0).view(torch.int32) - 0x4B000000
    r = torch.where(a >= 0x3C800000, r_norm, r_sub)
    return (r | ((b >> 24) & 0x80)).to(torch.uint8).view(torch.float8_e4m3fn)


def _fp8_to_float32(t):
    """Upcast fp8 for comparison; torch_npu has no on-device fp8 -> fp32 cast
    either, so route the cast through the host."""
    if t.dtype == torch.float8_e4m3fn and t.device.type == "npu":
        return t.cpu().to(torch.float32)
    return t.to(torch.float32)


def _reference(x, weight, eps, quant_dtype, scale_ub=None, residual=None):
    """Torch replica of vLLM's fused kernel, including residual mutation."""
    qmin, qmax, min_scale = _ref_quant_params(quant_dtype)
    in_dtype = x.dtype

    x = x.to(torch.float32)
    if residual is not None:
        x = x + residual
        residual.copy_(x.to(residual.dtype))

    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_norm = (x * rms).to(in_dtype) * weight
    amax = x_norm.abs().amax(dim=-1, keepdim=True).to(torch.float32)
    if scale_ub is not None:
        amax = amax.clamp(max=scale_ub)

    scale = (amax / qmax).clamp(min=min_scale)
    y = x_norm / scale
    if quant_dtype == torch.int8:
        y = y.round()
    y = y.clamp(qmin, qmax)
    if quant_dtype == torch.float8_e4m3fn and y.device.type == "npu":
        y = _f32_to_fp8_e4m3fn(y)
    else:
        y = y.to(quant_dtype)
    return y, scale.reshape(-1, 1)


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_dtype,scale_ub_value", QUANT_SCALE_CASES)
@pytest.mark.parametrize("use_residual", [False, True])
def test_rms_norm_dynamic_per_token_quant(
    shape, dtype, quant_dtype, use_residual, scale_ub_value
):
    torch.manual_seed(0)
    hidden_size = shape[-1]
    eps = 1e-6

    x = torch.randn(shape, dtype=dtype, device=DEVICE)
    weight = torch.randn(hidden_size, dtype=dtype, device=DEVICE)
    residual = torch.randn(shape, dtype=dtype, device=DEVICE) if use_residual else None
    scale_ub = (
        torch.tensor(scale_ub_value, dtype=torch.float32, device=DEVICE)
        if scale_ub_value is not None
        else None
    )

    ref_x = utils.to_reference(x)
    ref_weight = utils.to_reference(weight)
    ref_residual = (
        utils.to_reference(residual.clone()) if residual is not None else None
    )
    ref_scale_ub = utils.to_reference(scale_ub) if scale_ub is not None else None

    ref_out, ref_scale = _reference(
        ref_x, ref_weight, eps, quant_dtype, ref_scale_ub, ref_residual
    )

    out, scale = flaggems_vllm.rms_norm_dynamic_per_token_quant(
        x,
        weight,
        eps,
        quant_dtype,
        scale_ub=scale_ub,
        residual=residual,
    )

    assert out.dtype == quant_dtype

    if quant_dtype == torch.int8:
        utils.gems_assert_close(out, ref_out, torch.int8, rtol=0.0, atol=1.0)
    else:
        utils.gems_assert_close(
            _fp8_to_float32(out),
            _fp8_to_float32(ref_out),
            torch.float32,
            rtol=0.125,
            atol=2**-9,
        )

    utils.gems_assert_close(scale, ref_scale, torch.float32, rtol=5e-2, atol=1e-6)
    if residual is not None:
        utils.gems_assert_close(residual, ref_residual, dtype)


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
def test_rms_norm_dynamic_per_token_quant_empty(quant_dtype):
    x = torch.empty((0, 4096), dtype=torch.bfloat16, device=DEVICE)
    weight = torch.randn(4096, dtype=torch.bfloat16, device=DEVICE)

    out, scale = flaggems_vllm.rms_norm_dynamic_per_token_quant(
        x, weight, 1e-6, quant_dtype
    )
    assert out.shape == (0, 4096)
    assert out.dtype == quant_dtype
    assert scale.shape == (0, 1)
    assert scale.dtype == torch.float32


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize("quant_dtype,scale_ub_value", QUANT_SCALE_CASES)
def test_rms_norm_dynamic_per_token_quant_row_strided_input(
    quant_dtype, scale_ub_value
):
    torch.manual_seed(9)
    num_tokens, hidden_size = 7, 4096
    eps = 1e-6

    buf = torch.randn(
        (num_tokens, 2 * hidden_size), dtype=torch.bfloat16, device=DEVICE
    )
    x = buf[:, :hidden_size]
    assert x.stride(-1) == 1
    assert not x.is_contiguous()

    weight = torch.randn(hidden_size, dtype=torch.bfloat16, device=DEVICE)
    residual_init = torch.randn(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device=DEVICE
    )
    scale_ub = (
        torch.tensor(scale_ub_value, dtype=torch.float32, device=DEVICE)
        if scale_ub_value is not None
        else None
    )

    ref_x = utils.to_reference(x)
    ref_weight = utils.to_reference(weight)
    ref_residual = utils.to_reference(residual_init.clone())
    ref_scale_ub = utils.to_reference(scale_ub) if scale_ub is not None else None
    ref_out, ref_scale = _reference(
        ref_x, ref_weight, eps, quant_dtype, ref_scale_ub, ref_residual
    )

    residual = residual_init.clone()
    out, scale = flaggems_vllm.rms_norm_dynamic_per_token_quant(
        x, weight, eps, quant_dtype, scale_ub=scale_ub, residual=residual
    )

    if quant_dtype == torch.int8:
        utils.gems_assert_close(out, ref_out, torch.int8, rtol=0.0, atol=1.0)
    else:
        utils.gems_assert_close(
            _fp8_to_float32(out),
            _fp8_to_float32(ref_out),
            torch.float32,
            rtol=0.15,
            atol=2**-9,
        )
    utils.gems_assert_close(scale, ref_scale, torch.float32, rtol=5e-2, atol=1e-6)
    utils.gems_assert_close(residual, ref_residual, torch.bfloat16)

    # The padded-row path must produce bit-identical results to a contiguous copy.
    out_c, scale_c = flaggems_vllm.rms_norm_dynamic_per_token_quant(
        x.contiguous(),
        weight,
        eps,
        quant_dtype,
        scale_ub=scale_ub,
        residual=residual_init.clone(),
    )
    if cfg.TO_CPU:
        scale_c = scale_c.to("cpu")
        out_c = out_c.to("cpu")
    utils.gems_assert_equal(scale, scale_c)
    if quant_dtype == torch.int8:
        utils.gems_assert_equal(out, out_c)
    else:
        utils.gems_assert_equal(out.view(torch.uint8), out_c.view(torch.uint8))


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.skipif(
    _VLLM_NATIVE_OP is None,
    reason="vLLM native CUDA kernel for rms_norm_dynamic_per_token_quant is unavailable",
)
@pytest.mark.parametrize("shape", NATIVE_REF_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_dtype,scale_ub_value", QUANT_SCALE_CASES)
@pytest.mark.parametrize("use_residual", [False, True])
def test_reference_matches_vllm_native(
    shape, dtype, quant_dtype, scale_ub_value, use_residual
):
    """Validate the torch _reference itself against vLLM's native op."""
    # mcoplib 0.4.6 (MACA 3.7.2 / torch 2.8) produces saturated int8 output
    # with flipped signs for this op; newer mcoplib requires MACA 3.8+.
    if flaggems_vllm.vendor_name == "metax" and quant_dtype == torch.int8:
        pytest.skip(
            "MetaX mcoplib 0.4.6 native rms_norm_dynamic_per_token_quant "
            "int8 path returns saturated values with flipped signs"
        )
    torch.manual_seed(0)
    hidden_size = shape[-1]
    eps = 1e-6

    x = torch.randn(shape, dtype=dtype, device=DEVICE)
    weight = torch.randn(hidden_size, dtype=dtype, device=DEVICE)
    residual = torch.randn(shape, dtype=dtype, device=DEVICE) if use_residual else None
    scale_ub = (
        torch.tensor(scale_ub_value, dtype=torch.float32, device=DEVICE)
        if scale_ub_value is not None
        else None
    )

    ref_x = utils.to_reference(x)
    ref_weight = utils.to_reference(weight)
    ref_residual = (
        utils.to_reference(residual.clone()) if residual is not None else None
    )
    ref_scale_ub = utils.to_reference(scale_ub) if scale_ub is not None else None
    ref_out, ref_scale = _reference(
        ref_x, ref_weight, eps, quant_dtype, ref_scale_ub, ref_residual
    )

    native_residual = residual.clone() if residual is not None else None
    native_out, native_scale = _VLLM_NATIVE_OP(
        x, weight, eps, quant_dtype, scale_ub, native_residual
    )

    if quant_dtype == torch.int8:
        utils.gems_assert_close(native_out, ref_out, torch.int8, rtol=0.0, atol=1.0)
    else:
        utils.gems_assert_close(
            native_out.to(torch.float32),
            ref_out.to(torch.float32),
            torch.float32,
            rtol=0.15,
            atol=2**-9,
        )
    utils.gems_assert_close(
        native_scale, ref_scale, torch.float32, rtol=5e-2, atol=1e-6
    )
    if residual is not None:
        utils.gems_assert_close(native_residual, ref_residual, dtype)
