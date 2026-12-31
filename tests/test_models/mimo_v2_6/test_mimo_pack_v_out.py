# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from flaggems_vllm.models import mimo_v2_6 as fgv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="MetaX C550",
)


@pytest.mark.mimo_pack_v_out
def test_pack_real_layout():
    data = torch.randn(1040, 64, 1, 320, dtype=torch.bfloat16, device="cuda")
    values = data[..., 192:]
    ends = torch.tensor([1, 33, 64, 65, 65536, 66560], device="cuda", dtype=torch.int32)
    table = torch.arange(1039, -1, -1, dtype=torch.int32, device="cuda").repeat(6, 1)
    out = torch.full((6, 2080, 128, 32), -11.0, dtype=values.dtype, device="cuda")
    fgv.mimo_pack_v_out(values, ends, table, out)
    ref = values.flip(0).reshape(-1, 128)
    for row, n in enumerate(ends.tolist()):
        observed = out[row].transpose(-1, -2).reshape(-1, 128)
        assert torch.equal(observed[:n], ref[:n])
        assert torch.count_nonzero(observed[n : ((n + 31) // 32) * 32]) == 0
        assert torch.all(observed[((n + 31) // 32) * 32 :] == -11)
    with pytest.raises(ValueError):
        fgv.mimo_pack_v_out(values, ends, table[:, :-1], out)
