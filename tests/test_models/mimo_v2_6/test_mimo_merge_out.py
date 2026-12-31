# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from flaggems_vllm.models import mimo_v2_6 as fgv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="MetaX C550",
)


@pytest.mark.mimo_merge_out
@pytest.mark.parametrize("n", [8192, 16384])
def test_merge(n):
    rows = torch.randn((n * 8, 4096), device="cuda", dtype=torch.bfloat16)
    w = torch.rand((n, 8), device="cuda", dtype=torch.float32)
    out = torch.empty((n, 4096), device="cuda", dtype=rows.dtype)
    fgv.mimo_merge_out(rows, w, out)
    expected = torch.zeros_like(out, dtype=torch.float32)
    for i in range(8):
        expected += (rows[i::8].float() * w[:, i : i + 1]).bfloat16().float()
    assert torch.equal(out, expected.bfloat16())
    with pytest.raises(ValueError):
        fgv.mimo_merge_out(rows, w.bfloat16(), out)
