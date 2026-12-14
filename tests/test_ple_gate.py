# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from benchmark.ple_gate_reference import vendor_native
from flaggems_vllm import ple_gate, runtime

from . import conftest as cfg
from .test_ple_fusion import _gate_norm_reference


@pytest.mark.ple_gate
@pytest.mark.skipif(
    runtime.device.vendor_name not in ("nvidia", "ascend", "metax"),
    reason="Requires a supported PLE accelerator",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "tokens", [129] if cfg.QUICK_MODE else [0, 1, 64, 128, 129, 512]
)
def test_ple_gate_backend(dtype, tokens, caplog):
    device = runtime.device.name
    vendor = runtime.device.vendor_name
    key = torch.randn((tokens, 4, 2560), device=device, dtype=dtype)
    query = torch.randn_like(key)
    value = torch.randn((tokens, 2560), device=device, dtype=dtype)
    weights = [torch.randn(10240, device=device, dtype=dtype) for _ in range(3)]
    # The PLE gate modulates the per-layer embedding before convolution.
    original_gate = vendor_native(vendor) if tokens else None
    if original_gate is not None:
        expected = tuple(
            output.view_as(key)
            for output in original_gate(key, query, value, *weights, 4, 1e-6)
        )
    else:
        expected = _gate_norm_reference(key, query, value, *weights, 1e-6)
    module = f"flaggems_vllm.runtime.backend._{vendor}.ops.ple_gate"
    with caplog.at_level("DEBUG", logger=module):
        gated, normalized = ple_gate(key, query, value, *weights, 4, 1e-6)
    dispatched = (vendor == "metax" and tokens > 0) or (
        vendor == "ascend" and tokens >= 128
    )
    assert (f"GEMS_{vendor.upper()} PLE_GATE" in caplog.text) == dispatched
    for actual, reference in zip((gated, normalized), expected):
        torch.testing.assert_close(actual, reference, atol=0.04, rtol=0.04)
