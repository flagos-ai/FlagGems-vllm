# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from itertools import product

import pytest
import torch

import flaggems_vllm
from benchmark.test_bmm_w8a8 import make_channel_int8_bmm_inputs

from . import conftest as cfg
from .accuracy_utils import gems_assert_close

CONTRACT_SHAPES = [
    (1, 1, 1, 1),
    (2, 33, 65, 129),
    (4, 64, 128, 256),
    (2, 129, 17, 257),
    (1, 1, 1024, 4096),
]
BMM_CASES = list(
    product(
        CONTRACT_SHAPES,
        (torch.bfloat16, torch.float16, torch.float32),
        (2, 3),
        (False, True),
    )
)


@pytest.mark.bmm_w8a8
def test_bmm_w8a8_export():
    supported = hasattr(flaggems_vllm, "bmm_w8a8_int8")
    for module in (flaggems_vllm, flaggems_vllm.ops):
        assert ("bmm_w8a8" in module.__all__) == supported
        assert hasattr(module, "bmm_w8a8") == supported
        if supported:
            assert module.bmm_w8a8 is flaggems_vllm.bmm_w8a8_int8


requires_channel_int8_bmm = pytest.mark.skipif(
    "bmm_w8a8_int8" not in vars(flaggems_vllm),
    reason="backend does not export channel-wise INT8 BMM",
)


@pytest.mark.parametrize("shape,dtype,scale_rank,use_out", BMM_CASES)
@pytest.mark.bmm_w8a8
@requires_channel_int8_bmm
def test_channel_int8_bmm(shape, dtype, scale_rank, use_out):
    batch, rows, columns, reduction = shape
    activation, weight, activation_scale, weight_scale = make_channel_int8_bmm_inputs(
        shape, flaggems_vllm.device
    )
    if flaggems_vllm.vendor_name == "enflame" and cfg.TO_CPU:
        reference_activation = activation.cpu()
        reference_weight = weight.cpu()
        reference_activation_scale = activation_scale.cpu()
        reference_weight_scale = weight_scale.cpu()
    else:
        reference_activation = activation
        reference_weight = weight
        reference_activation_scale = activation_scale
        reference_weight_scale = weight_scale
    reference = torch.bmm(reference_activation.float(), reference_weight.float())
    reference *= reference_activation_scale[:, :, None]
    reference *= reference_weight_scale[:, None, :]
    activation_scale = (
        activation_scale[:, :, None] if scale_rank == 3 else activation_scale
    )
    weight_scale = weight_scale[:, None, :] if scale_rank == 3 else weight_scale
    output = (
        torch.empty((batch, rows, columns), device=activation.device, dtype=dtype)
        if use_out
        else None
    )
    actual = flaggems_vllm.bmm_w8a8(
        activation, weight, activation_scale, weight_scale, out_dtype=dtype, out=output
    )
    gems_assert_close(actual, reference.to(dtype), dtype, reduce_dim=reduction)


@pytest.mark.parametrize("use_out", [False, True])
@pytest.mark.parametrize(
    "shape", [(0, 5, 7, 32), (2, 0, 7, 32), (2, 5, 0, 32), (2, 5, 7, 0)]
)
@pytest.mark.bmm_w8a8
@requires_channel_int8_bmm
def test_channel_int8_bmm_empty(shape, use_out):
    batch, rows, columns, reduction = shape
    activation = torch.empty(
        shape[:2] + (reduction,), device=flaggems_vllm.device, dtype=torch.int8
    )
    weight = torch.empty(
        (batch, columns, reduction), device=activation.device, dtype=torch.int8
    ).transpose(1, 2)
    activation_scale = torch.ones((batch, rows), device=activation.device)
    weight_scale = torch.ones((batch, columns), device=activation.device)
    output = (
        torch.empty(
            (batch, rows, columns), device=activation.device, dtype=torch.bfloat16
        )
        if use_out
        else None
    )
    actual = flaggems_vllm.bmm_w8a8(
        activation, weight, activation_scale, weight_scale, out=output
    )
    reference_device = (
        "cpu"
        if flaggems_vllm.vendor_name == "enflame" and cfg.TO_CPU
        else activation.device
    )
    reference = torch.zeros(
        (batch, rows, columns), device=reference_device, dtype=torch.bfloat16
    )
    gems_assert_close(actual, reference, torch.bfloat16)


@pytest.mark.parametrize(
    "invalid_input", ["batch", "weight_layout", "scale_shape", "scale_dtype"]
)
@pytest.mark.bmm_w8a8
@requires_channel_int8_bmm
def test_channel_int8_bmm_input_contract(invalid_input):
    activation = torch.empty((2, 8, 16), device=flaggems_vllm.device, dtype=torch.int8)
    weight = torch.empty(
        (2, 32, 16), device=activation.device, dtype=torch.int8
    ).transpose(1, 2)
    activation_scale = torch.ones((2, 8), device=activation.device)
    weight_scale = torch.ones((2, 32), device=activation.device)
    error_type = ValueError
    if invalid_input == "batch":
        weight = weight[:1]
    elif invalid_input == "weight_layout":
        weight = weight.contiguous()
    elif invalid_input == "scale_shape":
        activation_scale = activation_scale[:, :7]
    else:
        weight_scale = weight_scale.to(torch.int8)
        error_type = TypeError
    with pytest.raises(error_type):
        flaggems_vllm.bmm_w8a8(activation, weight, activation_scale, weight_scale)
