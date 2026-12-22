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

"""Accuracy of scatter_conv_state on Ascend and Hygon.

The operator's id in conf/operators.yaml is scatter_conv_state, so that is the
marker. The Ascend kernel is checked on the production layout it was written
for. The Hygon backend is checked version by version against a pure-PyTorch
CPU reference: padded and strided rows, guard regions around the cache, and
every input the Hygon entry rejects.
"""

import importlib

import pytest
import torch

import flaggems_vllm

from .conftest import QUICK_MODE

OP_NAME = "scatter_conv_state"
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
    reason="scatter_conv_state targets Ascend and Hygon",
)

# (S, N, state_len, conv_dim): (6, 1536) is the exact production layout
# (kimi_kda_state_shape: conv_kernel 4 - 1 + num_spec 3 = 6 rows,
# 3 * 64 heads * 128 / TP16 = 1536 cols); the last case is an edge shape.
# Production context: GLM-5.3-Flash-W8A8 serving profile (random 16k-in /
# 1k-out @ 4-way concurrency, TP16 + EP16, MTP spec=3).  Shape source:
# kernel_details.csv of the per-rank baseline profiles (aggregated in
# analysis/op_catalog.csv).
FULL_CASES = (
    # S slots, N seqs, W state_len, C conv_dim
    # ---- production shapes (kernel_details) ----
    (8256, 4, 6, 1536),  # (S,N,W,C) 4 seqs, production 6x1536 layout
    (8256, 8, 6, 1536),  # 8 seqs, recorded mid point
    (8256, 12, 6, 1536),  # 12 seqs, recorded mid point
    (8256, 16, 6, 1536),  # 16 seqs, recorded upper end
    # ---- stress shapes ----
    (8256, 32, 6, 1536),  # stress: 32 seqs, max_num_seqs boundary
    (16384, 16, 6, 1536),  # stress: doubled slot pool
    (8256, 16, 6, 3072),  # stress: conv_dim=3072 (TP8 sharding)
    (8256, 64, 6, 1536),  # stress: 64 seqs, extreme depth
    (8256, 1, 6, 1536),  # stress: single sequence
    (2048, 128, 6, 1536),  # 128 seqs (max_num_seqs boundary)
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


def _ref_scatter(conv_state, staged, flat):
    """Official sentinel chain, lifted from kimi_kda.py's non-triton restore:
    arange/masked_fill -> where/zeros_like/sum row-0 guard -> index_copy_."""
    valid = flat != PAD_SLOT_ID
    safe = flat.masked_fill(~valid, 0).to(torch.long)
    mask_shape = (valid.numel(),) + (1,) * (staged.ndim - 1)
    valid_zero = valid & (flat == 0)
    uz = torch.where(valid_zero.view(mask_shape), staged, torch.zeros_like(staged)).sum(
        dim=0
    )
    ez = torch.where(valid_zero.any(), uz, conv_state[0])
    restore = torch.where(valid.view(mask_shape), staged, ez.unsqueeze(0))
    conv_state.index_copy_(0, safe, restore)


@pytest.mark.skipif(
    not ON_ASCEND and flaggems_vllm.vendor_name != "enflame",
    reason="the optimized KDA conv scatter targets Ascend",
)
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
@pytest.mark.scatter_conv_state
def test_scatter_conv_state_accuracy(case, dtype):
    conv_state, idx = _make_inputs(case, seed=1, dtype=dtype)
    staged = torch.randn_like(conv_state[: idx.numel()]).to(dtype)

    ref_state = conv_state.clone()
    _ref_scatter(ref_state, staged, idx.flatten())

    new_state = conv_state.clone()
    flaggems_vllm.scatter_conv_state(new_state, idx.flatten(), staged)
    _SYNC_MOD.synchronize()
    assert torch.equal(new_state, ref_state)


# ----------------------------------------------------------------- Hygon
# The Hygon contract also covers padded row strides, guard elements around
# the cache, strided index vectors and both index dtypes.

FP32_SHAPES = {(8256, 4, 6, 1536), (8256, 16, 6, 1536), (2048, 128, 6, 1536)}
# 256 rows of the production layout is 4.5 MiB of staged rows: past the size at
# which the Hygon kernels stop reading PAD rows.
LARGE = (2048, 256, 6, 1536)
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
    _case("dense", (2048, 128, 6, 1536), idx_dtype=torch.int64),
    dict(_case("dense", LARGE), id="dense_256_rows"),
    dict(_case("dense", (64, 8, 6, 1536), pad="all"), id="dense_all_pad"),
    dict(_case("dense", (64, 8, 6, 1536), pad="none"), id="dense_no_pad"),
]
for _dtype in (torch.float16, torch.bfloat16, torch.float32):
    for _idx_dtype in (torch.int32, torch.int64):
        for _shape in ((40, 8, 2, 13), (66, 16, 3, 65), LARGE):
            HYGON_CASES.append(_case("strided", _shape, _dtype, _idx_dtype))
        for _slots in ([], [-1, -1], [0], [5, -1, 2, 0, -1]):
            HYGON_CASES.append(
                _case(
                    "pattern", (8, len(_slots), 2, 13), _dtype, _idx_dtype, slots=_slots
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
    """The same seeded inputs on the given device. Views are taken after the
    move so strided tensors keep their strides."""
    shape, dtype, idx_dtype = case["shape"], case["dtype"], case["idx_dtype"]
    generator = torch.Generator().manual_seed(41)

    def randn(*dims):
        return torch.randn(dims, dtype=dtype, generator=generator).to(device)

    if case["kind"] == "dense":
        slots, rows, width, channels = shape
        cache = randn(slots, width, channels)
        staged = randn(rows, width, channels)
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
            "staged": staged,
            "indices": indices.view(1, -1),
        }

    slots, rows, width, channels = shape
    row = width * channels + 3 * width + 5
    backing = randn(7 + slots * row + 11)
    cache = _cache_view(backing, shape)
    store = randn(rows, width * channels + 9)
    staged = store[:, : width * channels].view(rows, width, channels)
    if case["kind"] == "pattern":
        flat = torch.tensor(
            [case["slots"], case["slots"]], dtype=idx_dtype, device=device
        )
        indices = flat.t()[:, :1]
    else:
        flat = torch.arange(rows * 2, dtype=idx_dtype, device=device)
        flat[::10] = PAD_SLOT_ID
        flat[2] = 0
        indices = flat.view(rows, 2)[:, 0]
    return {"backing": backing, "cache": cache, "staged": staged, "indices": indices}


def run_case(op, case):
    """Run one case on the device and compare the whole cache storage with the
    sentinel chain on CPU, guards and untouched slots included."""
    reference, actual = _build(case, "cpu"), _build(case, flaggems_vllm.device)
    expected = reference["backing"].clone()
    target = (
        expected if case["kind"] == "dense" else _cache_view(expected, case["shape"])
    )
    _ref_scatter(target, reference["staged"], reference["indices"].flatten())
    assert op(actual["cache"], actual["indices"], actual["staged"]) is None
    assert torch.equal(actual["backing"].cpu(), expected)


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend selects versions")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case", HYGON_CASES, ids=BY_ID)
@pytest.mark.scatter_conv_state
def test_scatter_conv_state_backend_versions(monkeypatch, version, case):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    run_case(getattr(flaggems_vllm, "scatter_conv_state"), case)


def _aliased_indices(cache, indices, staged):
    # An int32 window on the cache's own storage.
    view = torch.empty(0, dtype=torch.int32, device=cache.device).set_(
        cache.untyped_storage(), 0, (indices.numel(),), (1,)
    )
    return cache, view, staged


def _overlapping_cache(cache, indices, staged):
    shared = torch.zeros(5 * 13 + 13, dtype=cache.dtype, device=cache.device)
    return shared.as_strided((5, 2, 13), (13, 13, 1)), indices, staged


def _strided_staged(cache, indices, staged):
    store = torch.zeros(5, 2, 26, dtype=staged.dtype, device=staged.device)
    return cache, indices, store[:, :, ::2]


# (id, how to break a valid input, expected error text)
UNSUPPORTED = [
    ("float_indices", lambda c, i, s: (c, i.float(), s), "indices"),
    ("int16_indices", lambda c, i, s: (c, i.to(torch.int16), s), "indices"),
    (
        "double_cache",
        lambda c, i, s: (c.double(), i, s.double()),
        "fp16, bf16 and fp32",
    ),
    ("cpu_tensors", lambda c, i, s: (c.cpu(), i.cpu(), s.cpu()), "must be on one"),
    ("staged_on_cpu", lambda c, i, s: (c, i, s.cpu()), "must be on one"),
    ("staged_shares_cache", lambda c, i, s: (c, i, c[: i.numel()]), "storage"),
    ("indices_share_cache", _aliased_indices, "storage"),
    (
        "transposed_cache_rows",
        lambda c, i, s: (c.transpose(1, 2), i, s.transpose(1, 2)),
        "dense",
    ),
    ("strided_staged_rows", _strided_staged, "dense"),
    ("dtype_mismatch", lambda c, i, s: (c, i, s.to(torch.bfloat16)), "dtypes"),
    ("row_count_mismatch", lambda c, i, s: (c, i[:1], s), "expected cache"),
    ("two_dimensional_cache", lambda c, i, s: (c[0], i, s[:, 0]), "expected cache"),
    ("overlapping_cache_rows", _overlapping_cache, "overlap"),
]


def _valid_tensors():
    """A valid set of inputs on the device; the tests below break one of them."""
    device = flaggems_vllm.device
    return [
        tensor.to(device)
        for tensor in (
            torch.zeros(8, 2, 13, dtype=torch.float32),
            torch.tensor([5, -1, 2, 0, -1], dtype=torch.int32),
            torch.ones(5, 2, 13, dtype=torch.float32),
        )
    ]


@pytest.mark.skipif(
    not ON_HYGON, reason="only the Hygon backend reads GET_FLAGGEMS_VERSION"
)
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "break_input,match",
    [(fn, match) for _, fn, match in UNSUPPORTED],
    ids=[name for name, _, _ in UNSUPPORTED],
)
@pytest.mark.scatter_conv_state
def test_scatter_conv_state_rejects_unsupported_inputs(
    monkeypatch, version, break_input, match
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    with pytest.raises((NotImplementedError, ValueError), match=match):
        flaggems_vllm.scatter_conv_state(*break_input(*_valid_tensors()))


class _LaunchRecorder:
    """Stands in for a Triton kernel and notes each launch."""

    def __init__(self, name, launches):
        self.name, self.launches = name, launches

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append(self.name)


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend selects versions")
@pytest.mark.scatter_conv_state
def test_scatter_conv_state_version_dispatch(monkeypatch):
    backend = importlib.import_module(
        "flaggems_vllm.runtime.backend._hygon.ops.scatter_conv_state"
    )
    op = flaggems_vllm.scatter_conv_state
    assert op is backend.scatter_conv_state

    def forbidden():
        raise AssertionError("TLE initializer was called")

    small = next(case for case in HYGON_CASES if case["id"] == "dense_all_pad")
    large = next(case for case in HYGON_CASES if case["id"] == "dense_256_rows")
    inputs = {
        case["id"]: tuple(
            _build(case, flaggems_vllm.device)[name]
            for name in ("cache", "indices", "staged")
        )
        for case in (small, large)
    }

    monkeypatch.setattr(backend, "_init_hcu_tle", forbidden)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    run_case(op, small)
    monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
    run_case(op, small)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v3")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        op(*inputs[small["id"]])

    # v1 and v2 launch the TLE kernel below the size threshold and the plain
    # gated kernel above it; v0 (the default) always launches the plain one.
    launches = []
    monkeypatch.setattr(backend, "_init_hcu_tle", lambda: None)
    monkeypatch.setattr(
        backend, "_scatter_conv_state_tle_kernel", _LaunchRecorder("tle", launches)
    )
    monkeypatch.setattr(
        backend, "_scatter_conv_state_kernel", _LaunchRecorder("plain", launches)
    )
    for version, expected in (
        ("v0", ["plain", "plain"]),
        ("v1", ["tle", "plain"]),
        ("v2", ["tle", "plain"]),
        (None, ["plain", "plain"]),
    ):
        if version:
            monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        else:
            monkeypatch.delenv("GET_FLAGGEMS_VERSION")
        launches.clear()
        for case in (small, large):
            op(*inputs[case["id"]])
        assert launches == expected, version
