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

"""Accuracy of gather_conv_state on Ascend and Hygon.

The operator's id in conf/operators.yaml is gather_conv_state, so that is the
marker. Shapes are imported from benchmark/test_gather_conv_state_perf.py so
they live in one place. Ascend's original test is kept intact; Hygon checks
every version of the Hygon backend against the pure PyTorch CPU reference
across dense, padded-stride, scattered, boundary and invalid inputs.
"""

import importlib

import pytest
import torch

import flaggems_vllm
from benchmark.test_gather_conv_state_perf import SHAPES as FULL_CASES

from .conftest import QUICK_MODE

OP_NAME = "gather_conv_state"
PAD_SLOT_ID = -1
ON_ASCEND = flaggems_vllm.vendor_name == "ascend"
ON_HYGON = flaggems_vllm.vendor_name == "hygon"
if flaggems_vllm.vendor_name != "enflame":
    torch_npu = pytest.importorskip("torch_npu")

_DEVICE = "gcu" if flaggems_vllm.vendor_name == "enflame" else "npu"
_SYNC_MOD = getattr(torch, "npu", None)
if flaggems_vllm.vendor_name == "enflame":
    _SYNC_MOD = torch.gcu

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend"
    and flaggems_vllm.vendor_name != "hygon"
    and flaggems_vllm.vendor_name != "enflame",
    reason="gather_conv_state targets Ascend and Hygon",
)

CASES = (FULL_CASES[0], FULL_CASES[1]) if QUICK_MODE else FULL_CASES


# ---------------------------------------------------------------- Ascend


def _make_inputs(case, seed=0, dtype=torch.bfloat16, pad_ratio=0.25):
    S, N, W, C = case
    torch.manual_seed(seed)
    conv_state = torch.randn(S, W, C, dtype=torch.float32, device=_DEVICE).to(dtype)
    idx = torch.arange(N, dtype=torch.int32, device=_DEVICE)
    n_pad = max(1, int(N * pad_ratio))
    idx[torch.randperm(N, device="cpu")[:n_pad].to(_DEVICE)] = PAD_SLOT_ID
    return conv_state, idx.view(1, N)


def _ref_gather(conv_state, cache_indices):
    """Official chain, lifted verbatim from kimi_kda.py's non-triton branch:
    index_select -> contiguous -> arange -> masked_fill."""
    flat = cache_indices.flatten()
    valid = flat != PAD_SLOT_ID
    safe = flat.masked_fill(~valid, 0).to(torch.long)
    staged = conv_state.index_select(0, safe).contiguous()
    local = torch.arange(flat.numel(), dtype=cache_indices.dtype, device=flat.device)
    local = local.masked_fill(~valid, PAD_SLOT_ID)
    return staged, local.view_as(cache_indices)


@pytest.mark.gather_conv_state
@pytest.mark.skipif(
    not (ON_ASCEND or flaggems_vllm.vendor_name == "enflame"),
    reason="the Ascend NPU test runs on Ascend devices",
)
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
def test_gather_conv_state_accuracy(case, dtype):
    conv_state, idx = _make_inputs(case, dtype=dtype)
    ref_staged, ref_local = _ref_gather(conv_state, idx)
    staged, local = flaggems_vllm.gather_conv_state(conv_state, idx)
    _SYNC_MOD.synchronize()
    torch.testing.assert_close(staged, ref_staged, rtol=0, atol=0)
    assert torch.equal(local, ref_local)


# ----------------------------------------------------------------- Hygon

FP32_SHAPES = {(8256, 4, 6, 1536), (8256, 16, 6, 1536), (8256, 16, 12, 1536)}
LARGE = (8256, 256, 6, 1536)
VERSIONS = ["v0", "v1", "v2"]


def _case(kind, shape, dtype=torch.bfloat16, idx_dtype=torch.int32, **extra):
    if kind == "pattern":
        slots = extra["slots"]
        name = "slots_" + (
            "_".join("pad" if s < 0 else str(s) for s in slots) or "none"
        )
    else:
        name = f"{kind}_{'x'.join(map(str, shape))}"
    return {
        "id": f"{name}_{str(dtype).split('.')[-1]}_{str(idx_dtype).split('.')[-1]}",
        "kind": kind,
        "shape": shape,
        "dtype": dtype,
        "idx_dtype": idx_dtype,
        **extra,
    }


HYGON_CASES = []
for _shape in FULL_CASES:
    for _dtype in (torch.bfloat16, torch.float32):
        if _dtype is torch.float32 and _shape not in FP32_SHAPES:
            continue
        HYGON_CASES.append(_case("dense", _shape, _dtype))
HYGON_CASES += [
    _case("dense", (8256, 16, 6, 1536), dtype=torch.float16),
    _case("dense", (8256, 64, 6, 1536), idx_dtype=torch.int64),
    _case("scattered", (8256, 32, 6, 1536), dtype=torch.bfloat16),
    dict(_case("dense", LARGE), id="dense_256_rows"),
    dict(_case("dense", (64, 8, 6, 1536), pad="all"), id="dense_all_pad"),
    dict(_case("dense", (64, 8, 6, 1536), pad="none"), id="dense_no_pad"),
    dict(_case("dense", (16, 5, 0, 16)), id="dense_zero_width"),
    dict(_case("scalar", (16, 1, 6, 32), slot=3), id="scalar_valid_slot"),
    dict(_case("scalar", (16, 1, 6, 32), slot=-1), id="scalar_pad_slot"),
    dict(_case("empty_pool", (0, 0, 6, 32)), id="empty_pool_and_batch"),
    dict(_case("nd_idx", (64, 8, 4, 33)), id="three_dim_indices"),
    dict(_case("dense", (32, 24, 16, 4096)), id="dense_wide_pow2_chunks"),
    dict(_case("dense", (32, 32, 12, 4097)), id="dense_wide_nonpow2_tail"),
    dict(_case("dense", (32, 16, 2, 512)), id="dense_mid_short_row"),
]
for _dtype in (torch.float16, torch.bfloat16, torch.float32):
    for _idx_dtype in (torch.int32, torch.int64):
        for _shape in ((40, 8, 2, 13), (66, 16, 3, 65), LARGE):
            HYGON_CASES.append(_case("strided", _shape, _dtype, _idx_dtype))
        for _slots in ([], [-1, -1], [0], [5, -1, 2, 0, -1], [7, 7, -1, 0]):
            HYGON_CASES.append(
                _case(
                    "pattern",
                    (8, len(_slots), 2, 13),
                    _dtype,
                    _idx_dtype,
                    slots=_slots,
                )
            )
BY_ID = [case["id"] for case in HYGON_CASES]


def _cache_view(backing, shape):
    """Rows of `shape` cut out of a flat backing, with guards around each slot."""
    slots, _, width, channels = shape
    row = width * channels + 3 * width + 5
    return (
        backing[8 : 8 + slots * row]
        .view(slots, row)[:, : width * channels]
        .view(slots, width, channels)
    )


def _build(case, device):
    """Build identical seeded inputs on CPU or accelerator; take views after move."""
    shape, dtype, idx_dtype = case["shape"], case["dtype"], case["idx_dtype"]
    slots, rows, width, channels = shape
    generator = torch.Generator().manual_seed(43)

    def randn(*dims):
        return torch.randn(dims, dtype=dtype, generator=generator).to(device)

    kind = case["kind"]
    if kind == "empty_pool":
        cache = torch.empty((0, width, channels), dtype=dtype, device=device)
        indices = torch.empty((0,), dtype=idx_dtype, device=device)
        return {"backing": cache, "cache": cache, "indices": indices}

    if kind == "scalar":
        cache = randn(slots, width, channels)
        indices = torch.tensor(case["slot"], dtype=idx_dtype, device=device)
        return {"backing": cache, "cache": cache, "indices": indices}

    if kind == "nd_idx":
        cache = randn(slots, width, channels)
        raw = torch.tensor(
            [
                [[5, 99], [-1, 99]],
                [[0, 99], [12, 99]],
                [[-1, 99], [3, 99]],
                [[7, 99], [1, 99]],
            ],
            dtype=idx_dtype,
            device=device,
        )
        indices = raw[:, :, :1].transpose(0, 1)  # non-contiguous 3D (2, 4, 1)
        return {"backing": cache, "cache": cache, "indices": indices}

    if kind in ("dense", "scattered"):
        cache = randn(slots, width, channels)
        if kind == "scattered":
            indices = torch.randperm(slots, generator=generator)[:rows].to(
                dtype=idx_dtype, device=device
            )
        else:
            indices = torch.arange(rows, dtype=idx_dtype, device=device)
        pad = case.get("pad", "quarter")
        if pad == "all":
            indices[:] = PAD_SLOT_ID
        elif pad == "quarter" and rows > 1:
            padded = torch.randperm(rows, generator=generator)[: rows // 4]
            indices[padded.to(device)] = PAD_SLOT_ID
        return {
            "backing": cache,
            "cache": cache,
            "indices": indices.view(1, -1),
        }

    row = width * channels + 3 * width + 5
    backing = randn(7 + slots * row + 11)
    cache = _cache_view(backing, shape)
    if kind == "pattern":
        flat = torch.tensor(
            [case["slots"], case["slots"]], dtype=idx_dtype, device=device
        )
        indices = flat.t()[:, :1]  # non-contiguous 2D (N, 1)
    else:
        base_idx = torch.randperm(slots, generator=generator)[:rows].to(idx_dtype)
        interleaved = torch.stack([base_idx, base_idx], dim=1).to(device)
        interleaved[::4, 0] = PAD_SLOT_ID
        if rows > 1:
            interleaved[1, 0] = 0
        indices = interleaved[:, 0]  # 1D with stride 2
    return {"backing": backing, "cache": cache, "indices": indices}


def run_case(op, case):
    """Compare device outputs (staged, local_indices) element-for-element with
    CPU _ref_gather, and verify neither input storage was modified."""
    reference = _build(case, "cpu")
    expected_staged, expected_local = _ref_gather(
        reference["cache"], reference["indices"]
    )
    actual = _build(case, flaggems_vllm.device)
    backing_before = actual["backing"].clone()
    indices_before = actual["indices"].clone()

    staged, local = op(actual["cache"], actual["indices"])
    torch.cuda.synchronize()

    assert staged.shape == expected_staged.shape
    assert staged.dtype == expected_staged.dtype
    assert staged.is_contiguous()
    assert local.shape == expected_local.shape
    assert local.dtype == expected_local.dtype
    assert torch.equal(staged.cpu(), expected_staged)
    assert torch.equal(local.cpu(), expected_local)
    assert torch.equal(actual["backing"], backing_before)
    assert torch.equal(actual["indices"], indices_before)


@pytest.mark.gather_conv_state
@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend selects versions")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case", HYGON_CASES, ids=BY_ID)
def test_gather_conv_state_backend_versions(monkeypatch, version, case):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    run_case(flaggems_vllm.gather_conv_state, case)


@pytest.mark.gather_conv_state
@pytest.mark.skipif(
    not ON_HYGON, reason="out-of-range index clamp is part of the Hygon contract"
)
@pytest.mark.parametrize("version", VERSIONS)
def test_gather_conv_state_clamps_out_of_range_indices(monkeypatch, version):
    """Out-of-range device indices (< -1 or >= S) never fault: they take the
    invalid path (copy conv_state[0] and write -1 to local_indices)."""
    device = flaggems_vllm.device
    cache = torch.arange(4 * 2 * 8, dtype=torch.float32, device=device).view(4, 2, 8)
    indices = torch.tensor([[-2, 2, 99, -1]], dtype=torch.int32, device=device)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    staged, local = flaggems_vllm.gather_conv_state(cache, indices)
    torch.cuda.synchronize()
    expected_staged = torch.stack([cache[0], cache[2], cache[0], cache[0]], dim=0)
    expected_local = torch.tensor([[-1, 1, -1, -1]], dtype=torch.int32, device=device)
    assert torch.equal(staged, expected_staged)
    assert torch.equal(local, expected_local)


# (id, how to break valid inputs, expected error substring)
UNSUPPORTED = [
    ("float_indices", lambda c, i: (c, i.float()), "int32 or int64"),
    ("int16_indices", lambda c, i: (c, i.to(torch.int16)), "int32 or int64"),
    ("bool_indices", lambda c, i: (c, i >= 0), "int32 or int64"),
    ("double_cache", lambda c, i: (c.double(), i), "fp16, bf16 and fp32"),
    ("int32_cache", lambda c, i: (c.to(torch.int32), i), "fp16, bf16 and fp32"),
    ("cpu_tensors", lambda c, i: (c.cpu(), i.cpu()), "must be on one"),
    ("meta_tensors", lambda c, i: (c.to("meta"), i.to("meta")), "must be on one"),
    ("indices_on_cpu", lambda c, i: (c, i.cpu()), "must be on one"),
    ("cache_on_cpu", lambda c, i: (c.cpu(), i), "must be on one"),
    ("two_dimensional_cache", lambda c, i: (c[0], i), "expected conv_state"),
    (
        "four_dimensional_cache",
        lambda c, i: (c.unsqueeze(0), i),
        "expected conv_state",
    ),
    ("empty_cache_nonempty_batch", lambda c, i: (c[:0], i), "at least one slot"),
    ("transposed_cache_rows", lambda c, i: (c.transpose(1, 2), i), "dense"),
    ("strided_cache_cols", lambda c, i: (c[:, :, ::2], i), "dense"),
]


def _valid_tensors():
    device = flaggems_vllm.device
    return (
        torch.zeros(8, 2, 14, dtype=torch.float32, device=device),
        torch.tensor([5, -1, 2, 0, -1], dtype=torch.int32, device=device),
    )


@pytest.mark.gather_conv_state
@pytest.mark.skipif(
    not ON_HYGON, reason="only the Hygon backend reads GET_FLAGGEMS_VERSION"
)
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "break_input,match",
    [(fn, match) for _, fn, match in UNSUPPORTED],
    ids=[name for name, _, _ in UNSUPPORTED],
)
def test_gather_conv_state_rejects_unsupported_inputs(
    monkeypatch, version, break_input, match
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    with pytest.raises((NotImplementedError, ValueError), match=match):
        flaggems_vllm.gather_conv_state(*break_input(*_valid_tensors()))


class _LaunchRecorder:
    """Stands in for a Triton kernel and notes each launch."""

    def __init__(self, name, launches):
        self.name, self.launches = name, launches

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append(self.name)


@pytest.mark.gather_conv_state
@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend selects versions")
def test_gather_conv_state_version_dispatch(monkeypatch):
    backend = importlib.import_module(
        "flaggems_vllm.runtime.backend._hygon.ops.gather_conv_state"
    )
    op = flaggems_vllm.gather_conv_state
    assert op is backend.gather_conv_state

    def forbidden(*_a, **_k):
        raise AssertionError("TLE initializer was called on v0")

    small = next(case for case in HYGON_CASES if case["id"] == "dense_all_pad")
    wide = next(case for case in HYGON_CASES if case["id"] == "dense_wide_pow2_chunks")
    inputs = {
        case["id"]: tuple(
            _build(case, flaggems_vllm.device)[name] for name in ("cache", "indices")
        )
        for case in (small, wide)
    }

    monkeypatch.setattr(backend, "_init_hcu_tle", forbidden)
    monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
    run_case(op, small)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    run_case(op, small)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v3")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        op(*inputs[small["id"]])

    # Standard shapes launch the plain kernel on v0/default and the TLE kernel
    # on v1/v2; wide multi-chunk shapes (> 320 CTAs) launch the wide
    # double-pumped kernel under every version.
    launches = []
    monkeypatch.setattr(backend, "_init_hcu_tle", lambda *_a, **_k: None)
    monkeypatch.setattr(
        backend, "_gather_conv_state_tle_kernel", _LaunchRecorder("tle", launches)
    )
    monkeypatch.setattr(
        backend, "_gather_conv_state_kernel", _LaunchRecorder("plain", launches)
    )
    monkeypatch.setattr(
        backend, "_gather_wide_conv_state_kernel", _LaunchRecorder("wide", launches)
    )
    for setting in ("v0", "v1", "v2", None):
        if setting is None:
            monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
        else:
            monkeypatch.setenv("GET_FLAGGEMS_VERSION", setting)
        op(*inputs[small["id"]])
        op(*inputs[wide["id"]])
    assert launches == ["plain", "wide", "tle", "wide", "tle", "wide", "plain", "wide"]
