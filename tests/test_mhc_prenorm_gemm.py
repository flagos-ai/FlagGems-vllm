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

import flaggems_vllm as gems

from .conftest import QUICK_MODE

pytestmark = pytest.mark.skipif(gems.vendor_name != "metax", reason="MetaX only")
SHAPES = [
    (16, 7168, 16),
    (272, 28672, 64),
    (512, 28672, 16),
    (528, 28672, 16),
    (1024, 7168, 16),
]
if not QUICK_MODE:
    SHAPES += [
        (0, 7168, 16),
        (1, 28672, 64),
        (63, 7168, 16),
        (511, 28672, 64),
        (513, 28672, 16),
    ]


def _inputs(m, k, s):
    x = torch.randn(m, k, dtype=torch.bfloat16, device=gems.device)
    fn = torch.randn(24, k, dtype=torch.float32, device=gems.device) * 0.01
    out = torch.full((s, m, 24), torch.nan, dtype=torch.float32, device=gems.device)
    sq = torch.full((s, m), torch.nan, dtype=torch.float32, device=gems.device)
    return x, fn, out, sq


@pytest.mark.mhc_prenorm_gemm
@pytest.mark.parametrize("m,k,s", SHAPES)
def test_mhc_prenorm_gemm(m, k, s):
    x, fn, out, sq = _inputs(m, k, s)
    assert gems.mhc_prenorm_gemm(x, fn, out, sq, s) is None
    if m == 0:
        assert out.numel() == sq.numel() == 0
        return
    # Validate every split independently, including non-multiple row tails.
    a = x.cpu().float().view(m, s, k // s).transpose(0, 1)
    b = fn.cpu().view(24, s, k // s).permute(1, 2, 0)
    torch.testing.assert_close(out.cpu(), torch.bmm(a, b), rtol=1e-5, atol=5e-6)
    torch.testing.assert_close(sq.cpu(), a.square().sum(-1), rtol=1e-5, atol=1e-5)


@pytest.mark.mhc_prenorm_gemm
def test_mhc_prenorm_gemm_split_edges():
    x, fn, out, sq = _inputs(1, 7168, 16)
    x.zero_()
    x[:, 447::448] = 2
    fn.fill_(1)
    gems.mhc_prenorm_gemm(x, fn, out, sq, 16)
    torch.testing.assert_close(out, torch.full_like(out, 2), rtol=0, atol=0)
    torch.testing.assert_close(sq, torch.full_like(sq, 4), rtol=0, atol=0)


@pytest.mark.mhc_prenorm_gemm
def test_mhc_prenorm_gemm_guards():
    x, fn, out, sq = _inputs(16, 7168, 16)
    op = gems.mhc_prenorm_gemm
    with pytest.raises(NotImplementedError):
        op(x, fn, out, sq, 8)
    with pytest.raises(ValueError):
        op(x, fn, out[:8], sq, 16)
    with pytest.raises(TypeError):
        op(x, fn.half(), out, sq, 16)
    with pytest.raises(NotImplementedError):
        op(x.t().contiguous().t(), fn, out, sq, 16)
    with pytest.raises(ValueError, match="overlap"):
        op(x, fn, out, out.flatten()[1:257].view(16, 16), 16)
    with pytest.raises(ValueError, match="overlap"):
        op(x, fn, out, fn.flatten()[:256].view(16, 16), 16)
