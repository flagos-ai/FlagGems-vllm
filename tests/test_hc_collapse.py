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
from baseline.hc_collapse import all_cases, build_inputs
from benchmark.test_hc_collapse import source_reference, vendor_native

from . import accuracy_utils, conftest

pytestmark = pytest.mark.skipif(
    (
        flaggems_vllm.device not in ("cuda", "npu", "musa")
        or flaggems_vllm.vendor_name
        not in ("nvidia", "ascend", "metax", "thead", "hygon", "mthreads")
    )
    and flaggems_vllm.vendor_name != "enflame",
    reason="Requires NVIDIA, Ascend, MetaX, T-Head, Hygon, Moore Threads or Enflame",
)


@pytest.mark.hc_collapse
@pytest.mark.parametrize("binding", all_cases())
def test_hc_collapse(binding, caplog):
    if conftest.QUICK_MODE and binding["shape"][0] > 33:
        pytest.skip("Outside the quick shape set")
    torch.manual_seed(0)
    (x, p), _ = build_inputs(binding, torch.bfloat16, flaggems_vllm.device)
    original = vendor_native(flaggems_vllm.vendor_name) if x.numel() else None
    expected = (original or source_reference)(x, p)
    old_x, old_p = x.clone(), p.clone()

    entry = flaggems_vllm.hc_collapse
    with caplog.at_level("DEBUG", logger=accuracy_utils.gems_log_logger(entry)):
        actual = entry(x, p)
    assert f"{accuracy_utils.gems_log_prefix(entry)} HC_COLLAPSE" in caplog.messages
    assert actual.shape == expected.shape and actual.dtype == x.dtype
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, atol=0.016, rtol=0.01)
    assert torch.isfinite(actual).all().item()
    assert torch.equal(x, old_x) and torch.equal(p, old_p)
    if x.shape[0]:
        torch.testing.assert_close(actual[0], x[0, -1], atol=0, rtol=0)
    if x.shape[0] > 1 and x.shape[1] == 4:
        torch.testing.assert_close(
            actual[1], torch.zeros_like(actual[1]), atol=0, rtol=0
        )


@pytest.mark.hc_collapse
@pytest.mark.parametrize("shape", [(2, 0, 65), (2, 4, 0), (1, 1, 1), (3, 3, 17)])
def test_hc_collapse_extra_edges(shape):
    x = torch.randn(shape, dtype=torch.bfloat16, device=flaggems_vllm.device)
    p = torch.rand(shape[:2], dtype=torch.float32, device=x.device)
    expected = (p[..., None] * x.float()).sum(1).to(x.dtype)
    torch.testing.assert_close(
        flaggems_vllm.hc_collapse(x, p), expected, atol=0.016, rtol=0.01
    )


@pytest.mark.hc_collapse
def test_hc_collapse_invalid_inputs():
    x = torch.empty((2, 4, 65), dtype=torch.bfloat16, device=flaggems_vllm.device)
    with pytest.raises(ValueError):
        flaggems_vllm.hc_collapse(x, torch.empty((2, 3), device=x.device))
    with pytest.raises(NotImplementedError):
        flaggems_vllm.hc_collapse(
            x, torch.empty((2, 4), dtype=torch.bfloat16, device=x.device)
        )


@pytest.mark.hc_collapse
def test_hc_collapse_special_values():
    x = torch.zeros((1, 4, 65), dtype=torch.bfloat16, device=flaggems_vllm.device)
    p = torch.ones((1, 4), dtype=torch.float32, device=x.device)
    x[0, 0, 0] = float("nan")
    x[0, 0, 1] = float("inf")
    x[0, 0, 2] = -float("inf")
    # Use an independent IEEE reference: MUSA's Torch sum can turn isolated
    # infinities into NaN, while both the vendor and FlagGems kernels preserve
    # the expected infinity signs.
    expected = (p.cpu()[..., None] * x.cpu().float()).sum(1).to(x.dtype)
    torch.testing.assert_close(
        flaggems_vllm.hc_collapse(x, p).cpu(), expected, equal_nan=True
    )


@pytest.mark.hc_collapse
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX required")
@pytest.mark.parametrize("strided", (False, True))
def test_hc_collapse_wave64(strided):
    from flaggems_vllm.runtime.backend._metax.ops.hc_collapse import _use_wave64

    (x, p), _ = build_inputs(
        {"shape": (4096, 4, 127), "strided": strided},
        torch.bfloat16,
        flaggems_vllm.device,
    )
    assert _use_wave64(x.shape)
    assert "._metax." in flaggems_vllm.hc_collapse.__module__
    torch.testing.assert_close(
        flaggems_vllm.hc_collapse(x, p),
        source_reference(x, p),
        atol=0.016,
        rtol=0.01,
    )


@pytest.mark.hc_collapse
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX required")
@pytest.mark.parametrize(
    "t,h,strided,exact",
    [
        (1, 2048, False, True),
        (33, 3584, False, True),
        (128, 5120, False, True),
        (5, 8192, False, True),
        (17, 3584, True, False),
        (17, 3585, False, False),
    ],
)
def test_hc_collapse_metax_dense(t, h, strided, exact):
    (x, p), _ = build_inputs(
        {"shape": (t, 4, h), "strided": strided},
        torch.bfloat16,
        flaggems_vllm.device,
    )
    assert "._metax." in flaggems_vllm.hc_collapse.__module__
    result = flaggems_vllm.hc_collapse(x, p)
    assert result.is_contiguous()
    if exact:
        torch.testing.assert_close(result, source_reference(x, p), atol=0, rtol=0)
        return
    torch.testing.assert_close(result, source_reference(x, p), atol=0.016, rtol=0.01)


@pytest.mark.hc_collapse
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX required")
@pytest.mark.parametrize("t", [1, 2])
def test_hc_collapse_metax_cancellation(t):
    x = torch.ones((t, 4, 3584), device=flaggems_vllm.device, dtype=torch.bfloat16)
    p = torch.tensor([1.0, 1e-8, -1.0, 1e-8], device=x.device, dtype=torch.float32)
    p = p.repeat(t, 1)
    torch.testing.assert_close(
        flaggems_vllm.hc_collapse(x, p), source_reference(x, p), atol=0, rtol=0
    )


@pytest.mark.hc_collapse
@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="Ascend required")
@pytest.mark.parametrize("shape", [(3, 3, 17), (33, 4, 5137)])
def test_hc_collapse_without_tensorview(shape, monkeypatch):
    from flaggems_vllm.runtime.backend._ascend import tensorview

    monkeypatch.setattr(tensorview, "HAS_TENSORVIEW", False)
    (x, p), _ = build_inputs(
        {"shape": shape, "strided": False}, torch.bfloat16, flaggems_vllm.device
    )
    torch.testing.assert_close(
        flaggems_vllm.hc_collapse(x, p), source_reference(x, p), atol=0.016, rtol=0.01
    )
