# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import pytest
import torch
import torch.nn.functional as F

import flaggems_vllm

_METAX = flaggems_vllm.vendor_name == "metax" and torch.cuda.is_available()


def _reference(gate_up):
    from vllm._custom_ops import scaled_int8_quant

    gate, up = gate_up.chunk(2, dim=1)
    activated = flaggems_vllm.silu_and_mul(gate, up)
    # The native quantizer vectorizes. Padding independent reference inputs
    # for odd widths leaves each row's maximum absolute value unchanged.
    padding = (-activated.shape[1]) % 256
    padded = F.pad(activated, (0, padding)) if padding else activated
    codes, scales, _ = scaled_int8_quant(padded, symmetric=True)
    return codes[:, : activated.shape[1]], scales


def _assert_native_scales(actual, expected):
    # A rounded reciprocal can shift a nonnegative FP32 scale by one ULP.
    torch.testing.assert_close(
        actual.view(torch.int32).to(torch.int64),
        expected.view(torch.int32).to(torch.int64),
        rtol=0,
        atol=1,
    )


def _input(rows, width, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn((rows, 2 * width), generator=generator)
    if rows > 1:
        inputs[0].zero_()
        inputs[1::11].mul_(2.0**-28)
        inputs[1].fill_(2.0**-64)
    return inputs.to(device="cuda", dtype=torch.bfloat16)


@pytest.mark.silu_and_mul_dynamic_int8_quant
@pytest.mark.skipif(
    not _METAX and flaggems_vllm.vendor_name != "enflame",
    reason="requires a MetaX GPU",
)
@pytest.mark.parametrize(
    "rows,width",
    [(1, 1), (7, 257), (69, 256), (451, 2304), (2048, 2304), (17, 4096)],
)
def test_silu_and_mul_dynamic_int8_quant(rows, width):
    gate_up = _input(rows, width, 42)
    codes, scales = flaggems_vllm.silu_and_mul_dynamic_int8_quant(gate_up)
    expected_codes, expected_scales = _reference(gate_up)
    torch.testing.assert_close(codes, expected_codes, rtol=0, atol=0)
    _assert_native_scales(scales, expected_scales)
    assert codes.dtype == torch.int8 and codes.shape == (rows, width)
    assert scales.dtype == torch.float32 and scales.shape == (rows, 1)


@pytest.mark.silu_and_mul_dynamic_int8_quant
@pytest.mark.skipif(not _METAX, reason="requires a MetaX GPU")
def test_silu_and_mul_dynamic_int8_quant_overflow_endpoints():
    # These inputs yield unequal signed BF16 activations, including subnormals.
    gate = torch.ones((1, 4), dtype=torch.bfloat16)
    up = torch.tensor([[2.0**-125, -(2.0**-128), 2.0**-129, 0.0]], dtype=torch.bfloat16)
    gate_up = torch.cat((gate, up), dim=-1).cuda()
    codes, scales = flaggems_vllm.silu_and_mul_dynamic_int8_quant(gate_up)

    expected_codes, expected_scales = _reference(gate_up)
    assert expected_codes.cpu().tolist() == [[127, -127, 127, 0]]
    torch.testing.assert_close(codes, expected_codes, rtol=0, atol=0)
    torch.testing.assert_close(scales, expected_scales, rtol=0, atol=0)


@pytest.mark.silu_and_mul_dynamic_int8_quant
@pytest.mark.skipif(
    not _METAX and flaggems_vllm.vendor_name != "enflame",
    reason="requires a MetaX GPU",
)
def test_silu_and_mul_dynamic_int8_quant_graph():
    gate_up = _input(69, 2304, 42)
    flaggems_vllm.silu_and_mul_dynamic_int8_quant(gate_up)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        codes, scales = flaggems_vllm.silu_and_mul_dynamic_int8_quant(gate_up)

    gate_up.copy_(_input(69, 2304, 43))
    graph.replay()
    expected_codes, expected_scales = _reference(gate_up)
    torch.testing.assert_close(codes, expected_codes, rtol=0, atol=0)
    _assert_native_scales(scales, expected_scales)


@pytest.mark.silu_and_mul_dynamic_int8_quant
@pytest.mark.skipif(
    not _METAX and flaggems_vllm.vendor_name != "enflame",
    reason="requires a MetaX GPU",
)
def test_silu_and_mul_dynamic_int8_quant_empty_and_invalid():
    quantize = flaggems_vllm.silu_and_mul_dynamic_int8_quant
    gate_up = torch.empty((0, 512), dtype=torch.bfloat16, device="cuda")
    codes, scales = quantize(gate_up)
    assert codes.shape == (0, 256)
    assert scales.shape == (0, 1)

    with pytest.raises(ValueError, match="shape"):
        quantize(gate_up[:, :-1])
    with pytest.raises(ValueError, match="BF16"):
        quantize(gate_up.float())
    with pytest.raises(ValueError, match="width"):
        quantize(gate_up[:, :0])
    noncontiguous = torch.empty((512, 3), dtype=torch.bfloat16, device="cuda").T
    with pytest.raises(ValueError, match="contiguous"):
        quantize(noncontiguous)


@pytest.mark.silu_and_mul_dynamic_int8_quant
@pytest.mark.skipif(
    flaggems_vllm.vendor_name in ("metax", "enflame"),
    reason="requires non-MetaX",
)
def test_silu_and_mul_dynamic_int8_quant_unsupported_backend():
    gate_up = torch.empty((1, 512), dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="MetaX"):
        flaggems_vllm.silu_and_mul_dynamic_int8_quant(gate_up)
