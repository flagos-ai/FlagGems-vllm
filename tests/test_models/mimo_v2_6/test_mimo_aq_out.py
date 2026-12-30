# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from flaggems_vllm.models import mimo_v2_6 as fgv


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="MetaX C550",
)


@pytest.mark.mimo_aq_out
@pytest.mark.parametrize("n", [65536, 131072])
def test_aq_exact_ties(n):
    x = torch.zeros((n, 512), device="cuda", dtype=torch.bfloat16)
    # gate=32 makes sigmoid exactly 1 in float32. Cover both signs and even ties.
    x[1:, :256] = 32
    x[1:, 256:262] = torch.tensor([127, -127, 0.5, -1.5, 2.5, 3.5], device="cuda")
    out = torch.empty((n, 256), device="cuda", dtype=torch.int8)
    scale = torch.empty((n, 1), device="cuda", dtype=torch.float32)
    fgv.mimo_aq_out(x, out, scale)
    assert scale[0].item() == 1 and not torch.count_nonzero(out[0])
    assert torch.all(scale[1:] == 32)
    assert torch.equal(out[1:], torch.round(x[1:, 256:].float()).to(torch.int8))
