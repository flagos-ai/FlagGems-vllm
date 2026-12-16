# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import pytest
import torch

import flaggems_vllm

_METAX = flaggems_vllm.vendor_name == "metax" and torch.cuda.is_available()


def _test_input(rows, width, seed, strided=False):
    rng = torch.Generator().manual_seed(seed)
    values = torch.randn((rows, width), generator=rng).bfloat16()
    if width >= 3:
        exponents = torch.arange(rows - 1) % 17 - 8
        fractions = 1 + torch.arange(rows - 1) % 128 / 128
        peaks = torch.ldexp(fractions, exponents).bfloat16()
        values[1:] = values[1:].clamp(-peaks[:, None], peaks[:, None])
        # Exact half-peak lanes straddle INT8 ties and depend on the native
        # approximation of the FP32 inverse scale.
        values[1:, 0] = peaks
        values[1:, 1] = peaks * 0.5
        values[1:, 2] = peaks * -0.5
    values[0].zero_()
    if strided:
        base = torch.empty((rows, 2 * width + 1), device="cuda", dtype=values.dtype)
        return base[:, 1::2].copy_(values)
    return values.cuda()


def _check_native(input, codes, scales):
    from vllm._custom_ops import scaled_int8_quant

    # Zero-padding preserves the maxima and accommodates vectorized vendor
    # kernels that require an aligned row width.
    padding = (-input.shape[1]) % 256
    reference_input = torch.nn.functional.pad(input, (0, padding)).contiguous()
    native_codes, native_scales, _ = scaled_int8_quant(reference_input, symmetric=True)
    torch.testing.assert_close(codes, native_codes[:, : input.shape[1]], rtol=0, atol=0)
    assert codes.is_contiguous() and scales.is_contiguous()
    assert codes.dtype == torch.int8 and scales.dtype == torch.float32
    assert scales.shape == (input.shape[0], 1)
    # Finite nonnegative FP32 values are ordered by their integer bit patterns.
    ulp = (scales.view(torch.int32) - native_scales.view(torch.int32)).abs()
    assert (ulp <= 1).all().item()


@pytest.mark.scaled_int8_quant_dynamic_bf16
@pytest.mark.skipif(not _METAX, reason="requires a MetaX GPU")
@pytest.mark.parametrize(
    "rows,width,strided",
    [
        (3, 1, False),
        (129, 256, False),
        (137, 769, True),
        (41, 2304, False),
        (68, 6144, False),
        (3, 16384, False),
    ],
)
def test_scaled_int8_quant_dynamic_bf16(rows, width, strided):
    values = _test_input(rows, width, 42, strided)
    codes, scales = flaggems_vllm.scaled_int8_quant_dynamic_bf16(values)
    _check_native(values, codes, scales)


@pytest.mark.scaled_int8_quant_dynamic_bf16
@pytest.mark.skipif(not _METAX, reason="requires a MetaX GPU")
def test_scaled_int8_quant_dynamic_bf16_large_finite_rows():
    # Above 2**126 the reciprocal of the row maximum is subnormal in FP32.
    peaks = torch.tensor(
        [1e37, 2.0**126, 1e38, 3e38, torch.finfo(torch.bfloat16).max],
        dtype=torch.bfloat16,
    )[:, None]
    # Round each signed half-code threshold to BF16, including the exact
    # half-peak tie at +/-63.5. Divide first to avoid overflowing FP32.
    fractions = (torch.arange(127, dtype=torch.float32) + 0.5) / 127.0
    near_ties = (peaks.float() * fractions).bfloat16()
    values = torch.cat((peaks, -peaks, near_ties, -near_ties), dim=1)
    assert torch.isfinite(values).all()
    values = values.cuda()
    codes, scales = flaggems_vllm.scaled_int8_quant_dynamic_bf16(values)
    _check_native(values, codes, scales)


@pytest.mark.scaled_int8_quant_dynamic_bf16
@pytest.mark.skipif(not _METAX, reason="requires a MetaX GPU")
def test_scaled_int8_quant_dynamic_bf16_graph_replay_and_tiny_rows():
    values = _test_input(129, 256, 42)
    quantize = flaggems_vllm.scaled_int8_quant_dynamic_bf16
    quantize(values)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        codes, scales = quantize(values)

    values.copy_(_test_input(129, 256, 43))
    values[1].zero_()
    values[1, :3] = torch.tensor(
        [2.0**-125, -(2.0**-128), 2.0**-129], device=values.device, dtype=values.dtype
    )
    graph.replay()
    _check_native(values, codes, scales)
    assert codes[1, :4].cpu().tolist() == [127, -127, 127, 0]


@pytest.mark.scaled_int8_quant_dynamic_bf16
@pytest.mark.skipif(not _METAX, reason="requires a MetaX GPU")
def test_scaled_int8_quant_dynamic_bf16_empty_and_invalid():
    quantize = flaggems_vllm.scaled_int8_quant_dynamic_bf16
    empty = torch.empty((0, 256), device="cuda", dtype=torch.bfloat16)
    codes, scales = quantize(empty)
    assert codes.shape == (0, 256) and scales.shape == (0, 1)
    with pytest.raises(ValueError, match="width"):
        quantize(empty[:, :0])
    with pytest.raises(ValueError, match="width"):
        quantize(empty.new_empty((0, 16385)))
    with pytest.raises(ValueError, match="matrix"):
        quantize(empty.reshape(0))
    with pytest.raises(ValueError, match="BF16"):
        quantize(empty.float())


@pytest.mark.scaled_int8_quant_dynamic_bf16
@pytest.mark.skipif(flaggems_vllm.vendor_name == "metax", reason="requires non-MetaX")
def test_scaled_int8_quant_dynamic_bf16_unsupported_backend():
    with pytest.raises(NotImplementedError, match="MetaX"):
        flaggems_vllm.scaled_int8_quant_dynamic_bf16(torch.empty((0, 256)))
