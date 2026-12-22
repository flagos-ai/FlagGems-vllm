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

"""Accuracy of group_list_cumsum on Ascend and Hygon.

The operator's id in conf/operators.yaml is group_list_cumsum, so that is the
marker. Shapes are imported from benchmark/test_group_list_cumsum_perf.py so
they are defined in one place. Ascend's original tests are kept intact; Hygon
verifies v0, v1, and v2 against a zero-dependency pure-PyTorch CPU golden across
official shapes, block/multi-block boundaries, empty inputs, saturating and
overflowing values, non-contiguous layouts, invalid inputs, and default version
dispatch.
"""

import importlib

import pytest
import torch

import flaggems_vllm
from benchmark.test_group_list_cumsum_perf import SHAPES as FULL_CASES

from .conftest import QUICK_MODE

OP_NAME = "group_list_cumsum"
ON_ASCEND = flaggems_vllm.vendor_name == "ascend"
ON_HYGON = flaggems_vllm.vendor_name == "hygon"
ON_ENFLAME = flaggems_vllm.vendor_name == "enflame"
torch_npu = (
    None if flaggems_vllm.vendor_name == "enflame" else pytest.importorskip("torch_npu")
)

CASES = (1, 18, 288) if QUICK_MODE else FULL_CASES

pytestmark = pytest.mark.skipif(
    not (ON_ASCEND or ON_HYGON or flaggems_vllm.vendor_name == "enflame"),
    reason="the optimized group-list cumsum targets Ascend and Hygon",
)


def _official(group_list):
    # torch.cumsum on integer dtypes dispatches to AI_CPU on Ascend (~82us
    # at the EP int64[18] shape); this is the exact replaced baseline.
    return group_list.cumsum(dim=0)


# ---------------------------------------------------------------- Ascend


@pytest.mark.group_list_cumsum
@pytest.mark.skipif(
    not (ON_ASCEND or flaggems_vllm.vendor_name == "enflame"),
    reason="the Ascend NPU test runs on Ascend devices",
)
@pytest.mark.parametrize("n", CASES)
@pytest.mark.parametrize("dtype", (torch.int64, torch.int32))
def test_group_list_cumsum_accuracy(n, dtype):
    torch.manual_seed(n)
    dev = "gcu" if flaggems_vllm.vendor_name == "enflame" else "npu"
    x = torch.randint(0, 4096, (n,), dtype=torch.int64, device=dev).to(dtype)
    expected = _official(x).to(dtype)  # torch promotes int32 -> int64
    actual = flaggems_vllm.group_list_cumsum(x)
    if flaggems_vllm.vendor_name == "enflame":
        torch.gcu.synchronize()
    else:
        torch.npu.synchronize()
    assert actual.dtype == x.dtype
    torch.testing.assert_close(actual, expected, check_dtype=True)


@pytest.mark.group_list_cumsum
@pytest.mark.skipif(
    not (ON_ASCEND or flaggems_vllm.vendor_name == "enflame"),
    reason="the Ascend NPU test runs on Ascend devices",
)
def test_group_list_cumsum_zero_and_saturating():
    dev = "gcu" if flaggems_vllm.vendor_name == "enflame" else "npu"
    x0 = torch.zeros(18, dtype=torch.int64, device=dev)
    torch.testing.assert_close(
        flaggems_vllm.group_list_cumsum(x0), _official(x0), check_dtype=True
    )
    xm = torch.full((18,), 65536 // 18 + 1, dtype=torch.int64, device=dev)
    torch.testing.assert_close(
        flaggems_vllm.group_list_cumsum(xm), _official(xm), check_dtype=True
    )


# ----------------------------------------------------------------- Hygon

VERSIONS = ("v0", "v1", "v2")
SMALL_CASE_ID = "official_18_int64"
MID_CASE_ID = "official_576_int64"
LARGE_CASE_ID = "boundary_16384_int64"


def _case(case_id, n, dtype=torch.int64, kind="random", layout="contiguous"):
    return {
        "id": case_id,
        "n": n,
        "dtype": dtype,
        "kind": kind,
        "layout": layout,
    }


def _build_hygon_cases():
    items = []
    dtype_tag = {torch.int64: "int64", torch.int32: "int32"}
    # 1. All 10 official shapes across both integer dtypes.
    for n in FULL_CASES:
        for dt in (torch.int64, torch.int32):
            items.append(_case(f"official_{n}_{dtype_tag[dt]}", n, dt))

    # 2. Empty, wave64, block, and multi-block / two-phase scan boundaries.
    extra_lengths = (
        0,
        63,
        64,
        65,
        128,
        255,
        256,
        257,
        512,
        1023,
        1024,
        1025,
        2048,
        4096,
        16384,
        65536,
    )
    for n in extra_lengths:
        for dt in (torch.int64, torch.int32):
            items.append(_case(f"boundary_{n}_{dtype_tag[dt]}", n, dt))

    # 3. Value-distribution stress: zeros, ones, large int64 beyond int32 range, signed cancellation, int32 wrap.
    items.extend(
        [
            _case("zeros_18_int64", 18, torch.int64, kind="zeros"),
            _case("zeros_2048_int32", 2048, torch.int32, kind="zeros"),
            _case("ones_65536_int32", 65536, torch.int32, kind="ones"),
            _case("saturating_18_int64", 18, torch.int64, kind="saturating"),
            _case("large64_no_int32_trunc_300", 300, torch.int64, kind="large_int64"),
            _case("large64_no_int32_trunc_4096", 4096, torch.int64, kind="large_int64"),
            _case("signed_mix_288_int64", 288, torch.int64, kind="signed"),
            _case("signed_mix_2048_int32", 2048, torch.int32, kind="signed"),
            _case("int32_wraparound_32", 32, torch.int32, kind="int32_wrap"),
        ]
    )

    # 4. Non-contiguous layouts and sliced subviews surrounded by sentinel elements.
    items.extend(
        [
            _case("stride2_1_int64", 1, torch.int64, layout="stride2"),
            _case("broadcast_stride0_1_int32", 1, torch.int32, layout="stride0"),
            _case("stride2_18_int64", 18, torch.int64, layout="stride2"),
            _case("stride2_1025_int32", 1025, torch.int32, layout="stride2"),
            _case("stride3_288_int64", 288, torch.int64, layout="stride3"),
            _case("broadcast_stride0_36_int64", 36, torch.int64, layout="stride0"),
            _case("offset_slice_96_int64", 96, torch.int64, layout="offset_slice"),
        ]
    )
    return items


ALL_HYGON_CASES = _build_hygon_cases()
HYGON_CASES = (
    [
        c
        for c in ALL_HYGON_CASES
        if c["id"]
        in {
            SMALL_CASE_ID,
            "official_288_int32",
            MID_CASE_ID,
            "boundary_0_int64",
            "boundary_1025_int64",
            LARGE_CASE_ID,
            "large64_no_int32_trunc_300",
            "stride2_18_int64",
        }
    ]
    if QUICK_MODE
    else ALL_HYGON_CASES
)


def _reference_cpu(group_list: torch.Tensor) -> torch.Tensor:
    """Independent CPU golden preserving input dtype."""
    return _official(group_list).to(group_list.dtype)


def _build_with_backing(case, device):
    """Build deterministic input on CPU first, then move storage to ``device``
    and construct the requested 1D view so strided/offset layouts and surrounding
    sentinel regions are preserved."""
    n = case["n"]
    dtype = case["dtype"]
    kind = case["kind"]
    layout = case["layout"]
    seed = sum(ord(ch) for ch in case["id"]) + 17 * n
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _raw(length):
        if length == 0:
            return torch.empty((0,), dtype=dtype)
        if kind == "zeros":
            return torch.zeros((length,), dtype=dtype)
        if kind == "ones":
            return torch.ones((length,), dtype=dtype)
        if kind == "saturating":
            return torch.full((length,), 65536 // max(1, length) + 1, dtype=dtype)
        if kind == "large_int64":
            return torch.randint(
                1 << 30, 1 << 33, (length,), generator=gen, dtype=torch.int64
            )
        if kind == "signed":
            return torch.randint(
                -2048, 2048, (length,), generator=gen, dtype=torch.int64
            ).to(dtype)
        if kind == "int32_wrap":
            return torch.full((length,), 400_000_000, dtype=torch.int32)
        return torch.randint(0, 4096, (length,), generator=gen, dtype=torch.int64).to(
            dtype
        )

    guard = 16
    sentinel_val = -77777
    if layout == "contiguous":
        backing = torch.full((n + 2 * guard,), sentinel_val, dtype=dtype)
        if n > 0:
            backing[guard : guard + n] = _raw(n)
        backing_dev = backing.to(device)
        view = (
            backing_dev[guard : guard + n].clone()
            if n > 0
            else torch.empty((0,), dtype=dtype, device=device)
        )
        return view, view
    if layout == "offset_slice":
        backing = torch.full((n + 2 * guard,), sentinel_val, dtype=dtype)
        backing[guard : guard + n] = _raw(n)
        backing_dev = backing.to(device)
        return backing_dev[guard : guard + n], backing_dev
    if layout in ("stride2", "stride3"):
        step = 2 if layout == "stride2" else 3
        backing = torch.full((n * step + 2 * guard,), sentinel_val, dtype=dtype)
        backing[guard : guard + n * step : step] = _raw(n)
        backing_dev = backing.to(device)
        return backing_dev[guard : guard + n * step : step], backing_dev
    if layout == "stride0":
        scalar = _raw(1).to(device)
        return scalar.expand(n), scalar
    raise ValueError(f"unknown layout {layout}")


def run_case(op, case):
    """Run ``op`` on Hygon and compare element-by-element against the CPU golden."""
    cpu_view, _ = _build_with_backing(case, "cpu")
    expected = _reference_cpu(cpu_view)

    dev_view, dev_backing = _build_with_backing(case, flaggems_vllm.device)
    backing_before = dev_backing.clone()

    actual = op(dev_view)
    if ON_ENFLAME:
        torch.gcu.synchronize()
    else:
        torch.cuda.synchronize()

    assert isinstance(actual, torch.Tensor)
    assert actual.device.type == dev_view.device.type
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.is_contiguous()
    if case["n"] > 0:
        assert actual.stride() == (1,)
    assert torch.equal(dev_backing.cpu(), backing_before.cpu())
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.group_list_cumsum
@pytest.mark.skipif(not ON_HYGON, reason="Hygon accuracy suite runs on Hygon devices")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case", HYGON_CASES, ids=[c["id"] for c in HYGON_CASES])
def test_group_list_cumsum_hygon(monkeypatch, version, case):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    run_case(flaggems_vllm.group_list_cumsum, case)


ENFLAME_LAYOUT_CASES = [c for c in ALL_HYGON_CASES if c["layout"] != "contiguous"]


@pytest.mark.group_list_cumsum
@pytest.mark.skipif(
    not ON_ENFLAME, reason="Enflame strided and broadcast layout coverage"
)
@pytest.mark.parametrize(
    "case", ENFLAME_LAYOUT_CASES, ids=[c["id"] for c in ENFLAME_LAYOUT_CASES]
)
def test_group_list_cumsum_enflame_strided_layouts(case):
    run_case(flaggems_vllm.group_list_cumsum, case)


UNSUPPORTED = (
    ("not_a_tensor", lambda _x: ([1, 2, 3],), "torch.Tensor"),
    ("scalar_0d", lambda x: (x[0],), "1D"),
    ("matrix_2d", lambda x: (x.view(2, -1),), "1D"),
    ("tensor_3d", lambda x: (x.view(1, 2, -1),), "1D"),
    ("dtype_float32", lambda x: (x.to(torch.float32),), "int32 and int64"),
    ("dtype_float16", lambda x: (x.to(torch.float16),), "int32 and int64"),
    ("dtype_bfloat16", lambda x: (x.to(torch.bfloat16),), "int32 and int64"),
    ("dtype_int16", lambda x: (x.to(torch.int16),), "int32 and int64"),
    ("dtype_int8", lambda x: (x.to(torch.int8),), "int32 and int64"),
    ("dtype_uint8", lambda x: (x.to(torch.uint8),), "int32 and int64"),
    ("dtype_bool", lambda x: (x.to(torch.bool),), "int32 and int64"),
    ("cpu_tensor", lambda x: (x.cpu(),), "accelerator tensor"),
    (
        "meta_tensor",
        lambda x: (torch.empty_like(x, device="meta"),),
        "accelerator tensor",
    ),
)


def _valid_tensor():
    return torch.arange(18, dtype=torch.int64, device=flaggems_vllm.device)


@pytest.mark.group_list_cumsum
@pytest.mark.skipif(
    not ON_HYGON, reason="only the Hygon backend reads GET_FLAGGEMS_VERSION"
)
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "break_input,match",
    [(fn, match) for _, fn, match in UNSUPPORTED],
    ids=[name for name, _, _ in UNSUPPORTED],
)
def test_group_list_cumsum_rejects_unsupported_inputs(
    monkeypatch, version, break_input, match
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    with pytest.raises((NotImplementedError, ValueError), match=match):
        flaggems_vllm.group_list_cumsum(*break_input(_valid_tensor()))


class _LaunchRecorder:
    """Stands in for a Triton kernel and records each launch."""

    def __init__(self, name, launches):
        self.name = name
        self.launches = launches

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append(self.name)


@pytest.mark.group_list_cumsum
@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend selects versions")
def test_group_list_cumsum_version_dispatch(monkeypatch):
    backend = importlib.import_module(
        "flaggems_vllm.runtime.backend._hygon.ops.group_list_cumsum"
    )
    op = flaggems_vllm.group_list_cumsum
    assert op is backend.group_list_cumsum

    def forbidden(*_a, **_k):
        raise AssertionError("TLE initializer was called on v0")

    small = next(c for c in ALL_HYGON_CASES if c["id"] == SMALL_CASE_ID)
    mid = next(c for c in ALL_HYGON_CASES if c["id"] == MID_CASE_ID)
    large = next(c for c in ALL_HYGON_CASES if c["id"] == LARGE_CASE_ID)
    small_x, _ = _build_with_backing(small, flaggems_vllm.device)
    mid_x, _ = _build_with_backing(mid, flaggems_vllm.device)
    large_x, _ = _build_with_backing(large, flaggems_vllm.device)

    orig_init = backend._init_hcu_tle
    monkeypatch.setattr(backend, "_tle", None)
    monkeypatch.setattr(backend, "_init_hcu_tle", forbidden)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    run_case(op, small)
    run_case(op, mid)
    run_case(op, large)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v3")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        op(small_x)

    monkeypatch.setattr(backend, "_init_hcu_tle", orig_init)
    launches = []
    monkeypatch.setattr(backend, "_init_hcu_tle", lambda *_a, **_k: None)
    for attr in dir(backend):
        if attr.startswith("_group_list_cumsum") and attr.endswith("kernel"):
            tag = "tle" if "tle" in attr else "plain"
            monkeypatch.setattr(backend, attr, _LaunchRecorder(tag, launches))

    for sample_x in (small_x, mid_x, large_x):
        for setting, expected_tag in (
            ("v0", "plain"),
            ("v1", "tle"),
            ("v2", "tle"),
            (None, "tle"),
        ):
            if setting is None:
                monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
            else:
                monkeypatch.setenv("GET_FLAGGEMS_VERSION", setting)
            launches.clear()
            op(sample_x)
            assert launches and all(t == expected_tag for t in launches), (
                setting,
                sample_x.shape[0],
                launches,
            )


@pytest.mark.group_list_cumsum
@pytest.mark.skipif(
    not ON_HYGON, reason="Hygon multi-device test runs on Hygon devices"
)
@pytest.mark.parametrize("version", VERSIONS)
def test_group_list_cumsum_hygon_non_default_device(monkeypatch, version):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 Hygon accelerator devices")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    torch.cuda.set_device(0)
    target_device = torch.device("cuda:1")
    for case_id in (SMALL_CASE_ID, MID_CASE_ID, LARGE_CASE_ID):
        case = next(c for c in ALL_HYGON_CASES if c["id"] == case_id)
        cpu_view, _ = _build_with_backing(case, "cpu")
        expected = _reference_cpu(cpu_view)
        dev_view, _ = _build_with_backing(case, target_device)
        actual = flaggems_vllm.group_list_cumsum(dev_view)
        torch.cuda.synchronize(target_device)
        assert actual.device == target_device
        assert torch.equal(actual.cpu(), expected)
