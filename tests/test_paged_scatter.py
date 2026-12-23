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

import importlib

import pytest
import torch

import flaggems_vllm

from .conftest import QUICK_MODE

OP_NAME = "paged_scatter_triton"
ON_ASCEND = flaggems_vllm.vendor_name == "ascend"
ON_ENFLAME = flaggems_vllm.vendor_name == "enflame"
ON_HYGON = flaggems_vllm.vendor_name == "hygon"

if ON_ASCEND:
    torch_npu = pytest.importorskip("torch_npu")

DEVICE = "gcu" if ON_ENFLAME else ("npu" if ON_ASCEND else flaggems_vllm.device)
_SYNC_MOD = getattr(torch, "npu", None)
if ON_ENFLAME:
    _SYNC_MOD = torch.gcu

pytestmark = pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME or ON_HYGON),
    reason="the optimized paged scatter targets Ascend, Enflame, and Hygon",
)

# Production context: GLM-5.3-Flash-W8A8 serving profile (random 16k-in /
# 1k-out @ 4-way concurrency, TP16 + EP16, MTP spec=3).  Shape source:
# kernel_details.csv of the per-rank baseline profiles (aggregated in
# analysis/op_catalog.csv).
FULL_CASES = (
    # cache_shape, n rows, block_size
    # ---- production shapes (kernel_details) ----
    ((6220, 4, 256), 8192, 4),  # compressor-state prefill write (production exact)
    ((6220, 4, 256), 8180, 4),  # spec-merge tail rows (8192-12 draft)
    ((6220, 4, 256), 16, 4),  # decode step (16 rows)
    ((6220, 4, 256), 56, 4),  # chunked-prefill tail rows
    # ---- stress shapes ----
    ((12440, 4, 256), 8192, 4),  # stress: doubled slot pool
    ((18660, 128, 1, 512), 8192, 128),  # stress: full-size MLA KV layout (2.4GiB bf16)
    ((64, 4, 256), 64, 4),  # stress: small decode-shaped cache
    ((6220, 4, 256), 16384, 4),  # stress: rows beyond one block-table generation
    (
        (1166, 128, 1, 512),
        512,
        128,
    ),  # (cache,n,bs) MLA KV layout, shrunk from 18660 (9.1GiB)
    ((32, 128, 1, 512), 56, 128),  # tiny MLA table, chunk-tail rows
)
CASES = (FULL_CASES[0], FULL_CASES[2]) if QUICK_MODE else FULL_CASES

# ---------------------------------------------------------------- Ascend


def _ref_scatter(cache, slots, values, block_size):
    """Independent CPU logical reference for unique valid slots."""
    out = cache.cpu().clone()
    rows = values.cpu()
    for i, slot in enumerate(slots.cpu().tolist()):
        if 0 <= slot < out.shape[0] * block_size:
            if block_size == 1:
                out[slot].copy_(rows[i].reshape(out[slot].shape))
            else:
                dst = out[slot // block_size, slot % block_size]
                dst.copy_(rows[i].reshape(dst.shape))
    return out


def _make_inputs(cache_shape, n, block_size, dtype, seed=0):
    torch.manual_seed(seed)
    cache = torch.zeros(cache_shape, dtype=dtype, device=DEVICE)
    values = torch.randn(n, cache_shape[-1], dtype=torch.float32, device=DEVICE).to(
        dtype
    )
    # NOTE: NPU randperm over the full slot space (>2M elems) faults the vector
    # cores; build unique slots on CPU instead.
    total = cache_shape[0] * block_size
    slots = torch.randperm(total, device="cpu")[:n].to(torch.int64).to(DEVICE)
    # inject invalid slots (pad rows)
    n_pad = max(1, n // 16)
    slots[torch.randperm(n, device="cpu")[:n_pad].to(DEVICE)] = -1
    return cache, slots, values


@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized paged scatter targets Ascend and Enflame",
)
@pytest.mark.paged_scatter_triton
@pytest.mark.parametrize("cache_shape,n,block_size", CASES)
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
def test_paged_scatter_accuracy(cache_shape, n, block_size, dtype):
    cache, slots, values = _make_inputs(cache_shape, n, block_size, dtype)
    ref = _ref_scatter(cache, slots, values, block_size)
    new = cache.clone()
    assert flaggems_vllm.paged_scatter_triton(new, slots, values, block_size)
    _SYNC_MOD.synchronize()
    assert torch.equal(new.cpu(), ref)


@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized paged scatter targets Ascend and Enflame",
)
@pytest.mark.paged_scatter_triton
def test_paged_scatter_all_invalid_is_noop():
    cache = torch.randn(64, 4, 256, dtype=torch.bfloat16, device=DEVICE)
    before = cache.clone()
    slots = torch.full((128,), -1, dtype=torch.int64, device=DEVICE)
    values = torch.randn(128, 256, dtype=torch.bfloat16, device=DEVICE)
    assert flaggems_vllm.paged_scatter_triton(cache, slots, values, 4)
    _SYNC_MOD.synchronize()
    assert torch.equal(cache, before)


def _backing_case(cache_dtype, value_dtype, slot_dtype=torch.int64):
    backing = torch.full((160,), -17, dtype=cache_dtype, device=DEVICE)
    cache = backing.as_strided((3, 4, 5), (48, 12, 2), 3)
    slot_data = [-(2**63), 0, 2**32, 5, -(2**32), 11, 2**63 - 1]
    if slot_dtype == torch.int32:
        slot_data = [-1, 0, 12, 5, -2, 11, 100]
    slot_backing = torch.zeros(14, dtype=slot_dtype, device=DEVICE)
    slots = slot_backing[::2]
    slots.copy_(torch.tensor(slot_data, dtype=slot_dtype, device=DEVICE))
    values_backing = torch.zeros((7, 13), dtype=value_dtype, device=DEVICE)
    values = values_backing[:, 1:11:2]
    values.copy_(torch.arange(35, device=DEVICE).reshape(7, 5).to(value_dtype))
    return backing, cache, slots, values


def _expected_backing(backing, cache, slots, values, block_size):
    expected = backing.cpu().clone()
    expected_cache = expected.as_strided(
        cache.shape, cache.stride(), cache.storage_offset()
    )
    logical = _ref_scatter(cache, slots, values, block_size)
    expected_cache.copy_(logical)
    return expected


def _assert_bits_equal(actual, expected):
    actual = actual.cpu().contiguous()
    expected = expected.cpu().contiguous()
    if actual.dtype.is_floating_point:
        assert torch.equal(torch.isnan(actual), torch.isnan(expected))
        # NaN payload bits are not part of the API; signed zeros are.
        actual[torch.isnan(actual)] = 0
        expected[torch.isnan(expected)] = 0
    if actual.dtype == torch.float32:
        actual, expected = actual.view(torch.int32), expected.view(torch.int32)
    elif actual.dtype in (torch.float16, torch.bfloat16):
        actual, expected = actual.view(torch.int16), expected.view(torch.int16)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized paged scatter targets Ascend and Enflame",
)
@pytest.mark.paged_scatter_triton
@pytest.mark.parametrize(
    "cache_dtype,value_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.float32, torch.float32),
        (torch.int8, torch.int8),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float32),
    ],
)
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_strided_backing_and_extreme_slots(cache_dtype, value_dtype, slot_dtype):
    backing, cache, slots, values = _backing_case(cache_dtype, value_dtype, slot_dtype)
    if value_dtype != torch.int8:
        values[1].copy_(
            torch.tensor(
                [float("nan"), -0.0, 0.0, 1.003, -1.003],
                dtype=value_dtype,
                device=DEVICE,
            )
        )
    expected = _expected_backing(backing, cache, slots, values, 4)
    assert flaggems_vllm.paged_scatter_triton(cache, slots, values, 4)
    _SYNC_MOD.synchronize()
    _assert_bits_equal(backing, expected)


@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized paged scatter targets Ascend and Enflame",
)
@pytest.mark.paged_scatter_triton
def test_metadata_and_empty_never_launch(monkeypatch):
    import importlib

    module = importlib.import_module(
        "flaggems_vllm.runtime.backend._enflame.ops.paged_scatter"
        if flaggems_vllm.vendor_name == "enflame"
        else "flaggems_vllm.runtime.backend._ascend.ops.paged_scatter"
    )

    class NoLaunch:
        def __getitem__(self, grid):
            pytest.fail("metadata or empty input launched a kernel")

    monkeypatch.setattr(module, "_paged_scatter_kernel", NoLaunch())
    _, cache, slots, values = _backing_case(torch.float32, torch.float32)
    assert flaggems_vllm.paged_scatter_triton(cache, slots[:0], values[:0], 4)


@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized paged scatter targets Ascend and Enflame",
)
@pytest.mark.paged_scatter_triton
def test_reject_before_mutation():
    backing, cache, slots, values = _backing_case(torch.float32, torch.float32)
    before = backing.cpu().clone()
    cases = [
        (cache, slots, values.to(torch.int32)),
        (cache.as_strided((3, 4, 5), (1, 1, 1)), slots, values),
        (cache, slots, cache.as_strided((7, 5), (5, 1))),
    ]
    for bad_cache, bad_slots, bad_values in cases:
        assert not flaggems_vllm.paged_scatter_triton(
            bad_cache, bad_slots, bad_values, 4
        )
        _assert_bits_equal(backing, before)
    for bad_slots, bad_values in [(slots[:-1], values), (slots, values[:, :-1])]:
        with pytest.raises(ValueError):
            flaggems_vllm.paged_scatter_triton(cache, bad_slots, bad_values, 4)
        _assert_bits_equal(backing, before)
    with pytest.raises(ValueError):
        flaggems_vllm.paged_scatter_triton(cache, slots.cpu(), values, 4)
    _assert_bits_equal(backing, before)


@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized paged scatter targets Ascend and Enflame",
)
@pytest.mark.paged_scatter_triton
def test_graph_replay_updates_inputs_and_resets_backing():
    backing, cache, slots, values = _backing_case(torch.float32, torch.float32)
    assert flaggems_vllm.paged_scatter_triton(cache, slots, values, 4)
    _SYNC_MOD.synchronize()
    graph = (
        torch.gcu.GCUGraph()
        if flaggems_vllm.vendor_name == "enflame"
        else torch.npu.NPUGraph()
    )
    graph_ctx = (
        torch.gcu.graph(graph)
        if flaggems_vllm.vendor_name == "enflame"
        else torch.npu.graph(graph)
    )
    with graph_ctx:
        assert flaggems_vllm.paged_scatter_triton(cache, slots, values, 4)
    replay_slots = [
        [11, -1, 5, 0, 12, 2**32, -(2**32)],
        [-1, 12, 2**32, -(2**32), -(2**63), 2**63 - 1, -7],
        [1, 2, 3, 4, 5, 6, 7],
    ]
    for iteration, slot_data in enumerate(replay_slots):
        backing.fill_(-23 - iteration)
        slots.copy_(torch.tensor(slot_data, dtype=torch.int64, device=DEVICE))
        values.fill_(iteration + 3)
        values[0].copy_(
            torch.tensor(
                [float("nan"), -0.0, 0.0, float("inf"), -float("inf")],
                device=DEVICE,
            )
        )
        expected = _expected_backing(backing, cache, slots, values, 4)
        graph.replay()
        _SYNC_MOD.synchronize()
        _assert_bits_equal(backing, expected)


@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized paged scatter targets Ascend and Enflame",
)
@pytest.mark.paged_scatter_triton
@pytest.mark.parametrize("block_size", [1, 3])
def test_row_and_non_power_of_two_pages(block_size):
    shape = (12, 7) if block_size == 1 else (4, block_size, 7)
    cache = torch.full(shape, -1, dtype=torch.float32, device=DEVICE)
    slots = torch.tensor([0, 11, -1, 12], dtype=torch.int64, device=DEVICE)
    values = torch.arange(28, dtype=torch.float32, device=DEVICE).reshape(4, 7)
    expected = _ref_scatter(cache, slots, values, block_size)
    assert flaggems_vllm.paged_scatter_triton(cache, slots, values, block_size)
    _SYNC_MOD.synchronize()
    _assert_bits_equal(cache, expected)


@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized paged scatter targets Ascend and Enflame",
)
@pytest.mark.paged_scatter_triton
def test_launch_failure_propagates_without_retry(monkeypatch):
    import importlib

    module = importlib.import_module(
        "flaggems_vllm.runtime.backend._enflame.ops.paged_scatter"
        if flaggems_vllm.vendor_name == "enflame"
        else "flaggems_vllm.runtime.backend._ascend.ops.paged_scatter"
    )
    calls = []

    class FailingLaunch:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append(grid)
                raise RuntimeError("injected launch failure")

            return launch

    monkeypatch.setattr(module, "_paged_scatter_kernel", FailingLaunch())
    backing, cache, slots, values = _backing_case(torch.float32, torch.float32)
    before = backing.cpu().clone()
    with pytest.raises(RuntimeError, match="injected launch failure"):
        flaggems_vllm.paged_scatter_triton(cache, slots, values, 4)
    assert len(calls) == 1
    _assert_bits_equal(backing, before)


@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized paged scatter targets Ascend and Enflame",
)
@pytest.mark.paged_scatter_triton
def test_transposed_pages_preserve_backing():
    backing = torch.full((4, 33, 7), -17, dtype=torch.bfloat16, device=DEVICE)
    cache = backing.transpose(0, 1)
    slots = torch.tensor([0, 3, 4, 131, -1, 132], device=DEVICE)
    values = torch.arange(42, dtype=torch.float32, device=DEVICE).reshape(6, 7)
    expected = _expected_backing(backing, cache, slots, values, 4)
    assert flaggems_vllm.paged_scatter_triton(cache, slots, values, 4)
    _SYNC_MOD.synchronize()
    _assert_bits_equal(backing, expected)


@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized paged scatter targets Ascend and Enflame",
)
@pytest.mark.paged_scatter_triton
def test_multidimensional_values_reshape_copy():
    cache = torch.full((3, 4, 6), -17, dtype=torch.bfloat16, device=DEVICE)
    slots = torch.tensor([0, 11, -1], device=DEVICE)
    values = torch.arange(18, dtype=torch.float32, device=DEVICE).reshape(3, 2, 3)
    values = values.transpose(1, 2)
    assert not values.is_contiguous()
    expected = _ref_scatter(cache, slots, values, 4)
    assert flaggems_vllm.paged_scatter_triton(cache, slots, values, 4)
    _SYNC_MOD.synchronize()
    _assert_bits_equal(cache, expected)


# ----------------------------------------------------------------- Hygon

VERSIONS = ("v0", "v1", "v2")
MULTI_DTYPE_SHAPES = {
    ((6220, 4, 256), 16, 4),
    ((6220, 4, 256), 56, 4),
    ((64, 4, 256), 64, 4),
    ((1166, 128, 1, 512), 512, 128),
    ((32, 128, 1, 512), 56, 128),
}


def _dname(dt):
    return str(dt).split(".")[-1]


def _hygon_case(
    kind,
    cache_shape,
    n,
    block_size,
    cache_dtype=torch.bfloat16,
    value_dtype=None,
    slot_dtype=torch.int64,
    case_id=None,
    **extra,
):
    value_dtype = value_dtype or cache_dtype
    c_str = "x".join(map(str, cache_shape))
    default_id = (
        f"{kind}_{c_str}_n{n}_bs{block_size}_"
        f"{_dname(cache_dtype)}_{_dname(value_dtype)}_{_dname(slot_dtype)}"
    )
    return {
        "id": case_id or default_id,
        "kind": kind,
        "cache_shape": cache_shape,
        "n": n,
        "block_size": block_size,
        "cache_dtype": cache_dtype,
        "value_dtype": value_dtype,
        "slot_dtype": slot_dtype,
        **extra,
    }


HYGON_CASES = []
for _cshape, _n, _bs in FULL_CASES:
    HYGON_CASES.append(_hygon_case("dense", _cshape, _n, _bs, torch.bfloat16))
    if (_cshape, _n, _bs) in MULTI_DTYPE_SHAPES:
        HYGON_CASES.append(_hygon_case("dense", _cshape, _n, _bs, torch.float16))
        HYGON_CASES.append(_hygon_case("dense", _cshape, _n, _bs, torch.float32))
        HYGON_CASES.append(
            _hygon_case(
                "dense", _cshape, _n, _bs, torch.bfloat16, slot_dtype=torch.int32
            )
        )

    # Tail / non-divisible / block_size=1 / non-power-of-two pages / empty / pad modes
HYGON_CASES += [
    _hygon_case("dense", (1, 7), 3, 1, torch.float32, slot_dtype=torch.int64),
    _hygon_case("dense", (128, 7), 19, 1, torch.float32, slot_dtype=torch.int32),
    _hygon_case("dense", (2048, 128), 128, 1, torch.bfloat16),
    _hygon_case("dense", (25, 3, 13), 17, 3, torch.float32),
    _hygon_case("dense", (40, 6, 65), 33, 6, torch.float16, slot_dtype=torch.int32),
    _hygon_case("dense", (64, 4, 257), 31, 4, torch.bfloat16),
    _hygon_case("dense", (64, 4, 1025), 15, 4, torch.float16),
    _hygon_case("dense", (512, 4, 4096), 64, 4, torch.bfloat16),
    _hygon_case("dense", (512, 16, 1536), 513, 16, torch.bfloat16),
    _hygon_case(
        "dense",
        (64, 4, 256),
        128,
        4,
        torch.bfloat16,
        pad="all",
        case_id="dense_all_invalid",
    ),
    _hygon_case(
        "dense",
        (64, 4, 256),
        64,
        4,
        torch.bfloat16,
        pad="none",
        case_id="dense_no_invalid",
    ),
    _hygon_case(
        "dense", (64, 4, 256), 0, 4, torch.bfloat16, case_id="dense_empty_rows"
    ),
    _hygon_case("dense", (64, 4, 0), 8, 4, torch.bfloat16, case_id="dense_zero_inner"),
    _hygon_case(
        "dense", (64, 4, 256), 1, 4, torch.bfloat16, case_id="dense_single_row"
    ),
]

# Strided backing + extreme int64/int32 slots + NaN / signed-zero / int8 / fp32->half downcast
for _cd, _vd in (
    (torch.bfloat16, torch.bfloat16),
    (torch.float16, torch.float16),
    (torch.float32, torch.float32),
    (torch.int8, torch.int8),
    (torch.bfloat16, torch.float32),
    (torch.float16, torch.float32),
):
    for _sd in (torch.int32, torch.int64):
        HYGON_CASES.append(
            _hygon_case("strided_backing", (3, 4, 5), 7, 4, _cd, _vd, _sd)
        )

# Transposed outer pages, padded non-pow2 blocks, and non-contiguous multidimensional values
HYGON_CASES += [
    _hygon_case(
        "padded_blocks_nonpow2",
        (4, 3, 7),
        6,
        3,
        torch.float32,
        torch.float32,
        torch.int64,
        case_id="padded_blocks_bs3_fp32",
    ),
    _hygon_case(
        "transposed_pages",
        (33, 4, 7),
        6,
        4,
        torch.bfloat16,
        torch.float32,
        torch.int64,
        case_id="transposed_pages_bf16_fp32",
    ),
    _hygon_case(
        "multidim_values",
        (3, 4, 6),
        3,
        4,
        torch.bfloat16,
        torch.float32,
        torch.int64,
        case_id="multidim_transposed_values_bf16_fp32",
    ),
    _hygon_case(
        "broadcast_values",
        (3, 4, 6),
        4,
        4,
        torch.float32,
        torch.float32,
        torch.int64,
        case_id="broadcast_zero_stride_values_fp32",
    ),
]

HYGON_IDS = [c["id"] for c in HYGON_CASES]


def _rand_tensor(shape, dtype, gen):
    if 0 in shape:
        return torch.empty(shape, dtype=dtype)
    if dtype == torch.int8:
        return torch.randint(-120, 120, shape, dtype=torch.int8, generator=gen)
    return torch.randn(shape, dtype=torch.float32, generator=gen).to(dtype)


def _build_hygon_pair(case, device):
    """Build identical CPU and device input structures from a CPU RNG seed."""
    gen = torch.Generator(device="cpu").manual_seed(1701 + len(case["id"]))
    kind = case["kind"]
    cshape = case["cache_shape"]
    n = case["n"]
    bs = case["block_size"]
    cd, vd, sd = case["cache_dtype"], case["value_dtype"], case["slot_dtype"]

    if kind == "strided_backing":
        cpu_backing = torch.full((160,), -17, dtype=cd)
        dev_backing = cpu_backing.to(device)
        cpu_cache = cpu_backing.as_strided((3, 4, 5), (48, 12, 2), 3)
        dev_cache = dev_backing.as_strided((3, 4, 5), (48, 12, 2), 3)
        slot_list = (
            [-1, 0, 12, 5, -2, 11, 100]
            if sd == torch.int32
            else [-(2**63), 0, 2**32, 5, -(2**32), 11, 2**63 - 1]
        )
        cpu_slot_buf = torch.full((14,), 99, dtype=sd)
        dev_slot_buf = cpu_slot_buf.to(device)
        cpu_slots = cpu_slot_buf[::2]
        dev_slots = dev_slot_buf[::2]
        s_vals = torch.tensor(slot_list, dtype=sd)
        cpu_slots.copy_(s_vals)
        dev_slots.copy_(s_vals.to(device))

        cpu_val_buf = torch.full((7, 13), -9, dtype=vd)
        rows = torch.arange(35).reshape(7, 5).to(vd)
        if vd != torch.int8:
            rows[1] = torch.tensor([float("nan"), -0.0, 0.0, 1.003, -1.003], dtype=vd)
        cpu_val_buf[:, 1:11:2].copy_(rows)
        dev_val_buf = cpu_val_buf.to(device)
        return (
            {
                "backing": cpu_backing,
                "cache": cpu_cache,
                "slots": cpu_slots,
                "values": cpu_val_buf[:, 1:11:2],
            },
            {
                "backing": dev_backing,
                "cache": dev_cache,
                "slots": dev_slots,
                "values": dev_val_buf[:, 1:11:2],
            },
        )

    if kind == "padded_blocks_nonpow2":
        cpu_backing = torch.full((220,), -19, dtype=cd)
        dev_backing = cpu_backing.to(device)
        # stride_block = 32 != 3 * 9 = 27, non-power-of-two block_size = 3
        cpu_cache = cpu_backing.as_strided((4, 3, 7), (32, 9, 1), 5)
        dev_cache = dev_backing.as_strided((4, 3, 7), (32, 9, 1), 5)
        cpu_slots = torch.tensor([0, 2, 3, 11, -1, 12], dtype=sd)
        cpu_vals = torch.arange(42, dtype=vd).reshape(6, 7)
        return (
            {
                "backing": cpu_backing,
                "cache": cpu_cache,
                "slots": cpu_slots,
                "values": cpu_vals,
            },
            {
                "backing": dev_backing,
                "cache": dev_cache,
                "slots": cpu_slots.to(device),
                "values": cpu_vals.to(device),
            },
        )

    if kind == "transposed_pages":
        cpu_backing = torch.full((4, 33, 7), -17, dtype=cd)
        dev_backing = cpu_backing.to(device)
        cpu_cache = cpu_backing.transpose(0, 1)
        dev_cache = dev_backing.transpose(0, 1)
        cpu_slots = torch.tensor([0, 3, 4, 131, -1, 132], dtype=sd)
        cpu_vals = torch.arange(42, dtype=vd).reshape(6, 7)
        return (
            {
                "backing": cpu_backing,
                "cache": cpu_cache,
                "slots": cpu_slots,
                "values": cpu_vals,
            },
            {
                "backing": dev_backing,
                "cache": dev_cache,
                "slots": cpu_slots.to(device),
                "values": cpu_vals.to(device),
            },
        )

    if kind == "broadcast_values":
        cpu_backing = torch.full((3, 4, 6), -17.0, dtype=cd)
        dev_backing = cpu_backing.to(device)
        cpu_slots = torch.tensor([0, 5, -1, 11], dtype=sd)
        v_row_cpu = torch.arange(6, dtype=vd).reshape(1, 6)
        v_row_dev = v_row_cpu.to(device)
        return (
            {
                "backing": cpu_backing,
                "cache": cpu_backing,
                "slots": cpu_slots,
                "values": v_row_cpu.expand(4, 6),
            },
            {
                "backing": dev_backing,
                "cache": dev_backing,
                "slots": cpu_slots.to(device),
                "values": v_row_dev.expand(4, 6),
            },
        )

    if kind == "multidim_values":
        cpu_backing = torch.full((3, 4, 6), -17, dtype=cd)
        dev_backing = cpu_backing.to(device)
        cpu_slots = torch.tensor([0, 11, -1], dtype=sd)
        cpu_vals_base = torch.arange(18, dtype=vd).reshape(3, 2, 3)
        dev_vals_base = cpu_vals_base.to(device)
        return (
            {
                "backing": cpu_backing,
                "cache": cpu_backing,
                "slots": cpu_slots,
                "values": cpu_vals_base.transpose(1, 2),
            },
            {
                "backing": dev_backing,
                "cache": dev_backing,
                "slots": cpu_slots.to(device),
                "values": dev_vals_base.transpose(1, 2),
            },
        )

    # Dense cases, embedded inside a guarded 1D backing when small enough so
    # out-of-bounds writes around the cache are caught as well.
    inner_shape = cshape[1:] if bs == 1 else cshape[2:]
    inner_numel = 1
    for s in inner_shape:
        inner_numel *= s
    c_numel = 1
    for s in cshape:
        c_numel *= s
    guard = 16 if (0 < c_numel <= 2_000_000) else 0
    if guard:
        cpu_backing = _rand_tensor((guard + c_numel + guard,), cd, gen)
        dev_backing = cpu_backing.to(device)
        cpu_cache = cpu_backing[guard : guard + c_numel].view(cshape)
        dev_cache = dev_backing[guard : guard + c_numel].view(cshape)
    else:
        cpu_backing = _rand_tensor(cshape, cd, gen)
        dev_backing = cpu_backing.to(device)
        cpu_cache = cpu_backing
        dev_cache = dev_backing

    cpu_vals = _rand_tensor((n, inner_numel), vd, gen)
    total = cshape[0] if bs == 1 else cshape[0] * bs
    if n == 0:
        cpu_slots = torch.empty((0,), dtype=sd)
    else:
        pad_mode = case.get("pad", "sixteenth")
        if pad_mode == "all" or total == 0:
            cpu_slots = torch.full((n,), -1, dtype=sd)
        else:
            take = min(n, total)
            cpu_slots = torch.randperm(total, generator=gen)[:take].to(sd)
            if take < n:
                # Duplicate positions are set to -1 so valid slots stay unique.
                extra_pad = torch.full((n - take,), -1, dtype=sd)
                cpu_slots = torch.cat([cpu_slots, extra_pad])
            if pad_mode != "none":
                n_pad = max(1, n // 16)
                pad_idx = torch.randperm(n, generator=gen)[:n_pad]
                cpu_slots[pad_idx] = -1
                if n >= 2 and not (cpu_slots == 0).any():
                    cpu_slots[0] = 0

    return (
        {
            "backing": cpu_backing,
            "cache": cpu_cache,
            "slots": cpu_slots,
            "values": cpu_vals,
        },
        {
            "backing": dev_backing,
            "cache": dev_cache,
            "slots": cpu_slots.to(device),
            "values": cpu_vals.to(device),
        },
    )


def _cpu_golden_scatter_(cache, slots, values, block_size):
    """Independent CPU logical oracle: mutates the CPU cache view in place."""
    total = cache.shape[0] if block_size == 1 else cache.shape[0] * block_size
    if cache.numel() == 0 or slots.numel() == 0 or total == 0:
        return
    valid = (slots >= 0) & (slots < total)
    if not valid.any():
        return
    sel_slots = slots[valid].tolist()
    sel_vals = values[valid]
    for idx, slot in enumerate(sel_slots):
        dst = (
            cache[slot]
            if block_size == 1
            else cache[slot // block_size, slot % block_size]
        )
        dst.copy_(sel_vals[idx].reshape(dst.shape))


def _hygon_assert_bits_equal(actual, expected):
    a = actual.cpu().contiguous()
    b = expected.cpu().contiguous()
    if a.dtype.is_floating_point:
        assert torch.equal(torch.isnan(a), torch.isnan(b))
        a = a.clone()
        b = b.clone()
        a[torch.isnan(a)] = 0
        b[torch.isnan(b)] = 0
    if a.dtype == torch.float32:
        a, b = a.view(torch.int32), b.view(torch.int32)
    elif a.dtype in (torch.float16, torch.bfloat16):
        a, b = a.view(torch.int16), b.view(torch.int16)
    assert torch.equal(a, b)


def run_case(op, case, device=flaggems_vllm.device):
    """Run one case on `device` and compare the full backing against CPU golden."""
    ref, actual = _build_hygon_pair(case, device)
    _cpu_golden_scatter_(ref["cache"], ref["slots"], ref["values"], case["block_size"])
    ok = op(actual["cache"], actual["slots"], actual["values"], case["block_size"])
    torch.cuda.synchronize(device)
    assert ok is True
    _hygon_assert_bits_equal(actual["backing"], ref["backing"])


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend selects versions")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case", HYGON_CASES, ids=HYGON_IDS)
@pytest.mark.paged_scatter_triton
def test_paged_scatter_hygon_versions(monkeypatch, version, case):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    run_case(flaggems_vllm.paged_scatter_triton, case)


def _valid_base():
    device = flaggems_vllm.device
    backing = torch.full((160,), -17.0, dtype=torch.float32, device=device)
    cache = backing.as_strided((3, 4, 5), (48, 12, 2), 3)
    slots = torch.tensor([0, 5, -1, 11, 12], dtype=torch.int64, device=device)
    values = torch.arange(25, dtype=torch.float32, device=device).reshape(5, 5)
    return backing, cache, slots, values


def _aliased_slots(cache, slots, values):
    view = torch.empty(0, dtype=torch.int32, device=cache.device).set_(
        cache.untyped_storage(), 0, (slots.numel(),), (1,)
    )
    return cache, view, values, 4


# Inputs that violate argument contract and must raise ValueError without mutating backing.
INVALID_INPUTS = [
    ("slots_on_cpu", lambda c, s, v: (c, s.cpu(), v, 4), "one device"),
    ("values_on_cpu", lambda c, s, v: (c, s, v.cpu(), 4), "one device"),
    ("slots_2d", lambda c, s, v: (c, s.view(1, -1), v, 4), "1D"),
    ("slots_float", lambda c, s, v: (c, s.float(), v, 4), "int32 or int64"),
    ("slots_int16", lambda c, s, v: (c, s.to(torch.int16), v, 4), "int32 or int64"),
    ("values_1d", lambda c, s, v: (c, s[:1], v.reshape(-1)[:5], 4), "at least 2"),
    ("row_mismatch", lambda c, s, v: (c, s[:-1], v, 4), "same number of rows"),
    ("col_mismatch", lambda c, s, v: (c, s, v[:, :-1], 4), "slot size"),
    ("bool_block_size", lambda c, s, v: (c, s, v, True), "block_size"),
]

# Inputs with unsupported dtype/layout/alias/device that must return False without mutating backing.
UNSUPPORTED_FALSE_INPUTS = [
    ("zero_block_size", lambda c, s, v: (c, s, v, 0)),
    ("negative_block_size", lambda c, s, v: (c, s, v, -4)),
    ("wrong_block_size_dim", lambda c, s, v: (c, s, v, 2)),
    ("rank1_cache_bs1", lambda c, s, v: (c.reshape(-1), s, v, 1)),
    ("rank2_cache_bs4", lambda c, s, v: (c[:, :, 0], s, v[:, :1], 4)),
    ("int32_values", lambda c, s, v: (c, s, v.to(torch.int32), 4)),
    ("float64_cache_and_values", lambda c, s, v: (c.double(), s, v.double(), 4)),
    ("mismatched_bf16_fp16", lambda c, s, v: (c.bfloat16(), s, v.half(), 4)),
    (
        "overlapping_cache",
        lambda c, s, v: (c.as_strided((3, 4, 5), (1, 1, 1)), s, v, 4),
    ),
    (
        "zero_stride_cache_blocks",
        lambda c, s, v: (c.as_strided((3, 4, 5), (0, 12, 2)), s, v, 4),
    ),
    (
        "non_coalesced_2d_inner_cache",
        lambda c, s, v: (
            torch.zeros((3, 4, 2, 3), dtype=torch.float32, device=c.device).transpose(
                2, 3
            ),
            s,
            torch.ones((5, 6), dtype=torch.float32, device=c.device),
            4,
        ),
    ),
    (
        "values_alias_cache",
        lambda c, s, v: (c, s, c.as_strided((5, 5), (5, 1)), 4),
    ),
    ("slots_alias_cache", _aliased_slots),
    ("all_cpu_tensors", lambda c, s, v: (c.cpu(), s.cpu(), v.cpu(), 4)),
]


@pytest.mark.skipif(
    not ON_HYGON, reason="only the Hygon backend reads GET_FLAGGEMS_VERSION"
)
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "make_bad,match",
    [(fn, m) for _, fn, m in INVALID_INPUTS],
    ids=[name for name, _, _ in INVALID_INPUTS],
)
@pytest.mark.paged_scatter_triton
def test_paged_scatter_hygon_rejects_invalid(monkeypatch, version, make_bad, match):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    backing, cache, slots, values = _valid_base()
    before = backing.cpu().clone()
    with pytest.raises(ValueError, match=match):
        flaggems_vllm.paged_scatter_triton(*make_bad(cache, slots, values))
    _hygon_assert_bits_equal(backing, before)


@pytest.mark.skipif(
    not ON_HYGON, reason="only the Hygon backend reads GET_FLAGGEMS_VERSION"
)
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "make_unsupported",
    [fn for _, fn in UNSUPPORTED_FALSE_INPUTS],
    ids=[name for name, _ in UNSUPPORTED_FALSE_INPUTS],
)
@pytest.mark.paged_scatter_triton
def test_paged_scatter_hygon_returns_false_without_mutation(
    monkeypatch, version, make_unsupported
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    backing, cache, slots, values = _valid_base()
    before = backing.cpu().clone()
    assert (
        flaggems_vllm.paged_scatter_triton(*make_unsupported(cache, slots, values))
        is False
    )
    _hygon_assert_bits_equal(backing, before)


@pytest.mark.skipif(not ON_HYGON, reason="Hygon CUDA graph replay check")
@pytest.mark.paged_scatter_triton
def test_paged_scatter_hygon_cudagraph_replay(monkeypatch):
    for version in ("v0", "v1"):
        monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        ref_pair, dev_pair = _build_hygon_pair(
            _hygon_case(
                "strided_backing",
                (3, 4, 5),
                7,
                4,
                torch.float32,
                torch.float32,
                torch.int64,
            ),
            flaggems_vllm.device,
        )
        assert flaggems_vllm.paged_scatter_triton(
            dev_pair["cache"], dev_pair["slots"], dev_pair["values"], 4
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            assert flaggems_vllm.paged_scatter_triton(
                dev_pair["cache"], dev_pair["slots"], dev_pair["values"], 4
            )
        replay_slots = [
            [11, -1, 5, 0, 12, 2**32, -(2**32)],
            [-1, 12, 2**32, -(2**32), -(2**63), 2**63 - 1, -7],
            [1, 2, 3, 4, 5, 6, 7],
        ]
        for step, s_data in enumerate(replay_slots):
            ref_pair["backing"].fill_(-23.0 - step)
            dev_pair["backing"].fill_(-23.0 - step)
            s_cpu = torch.tensor(s_data, dtype=torch.int64)
            ref_pair["slots"].copy_(s_cpu)
            dev_pair["slots"].copy_(s_cpu.to(flaggems_vllm.device))
            ref_pair["values"].fill_(float(step + 3))
            ref_pair["values"][0].copy_(
                torch.tensor([float("nan"), -0.0, 0.0, float("inf"), -float("inf")])
            )
            dev_pair["values"].copy_(ref_pair["values"].to(flaggems_vllm.device))
            _cpu_golden_scatter_(
                ref_pair["cache"], ref_pair["slots"], ref_pair["values"], 4
            )
            graph.replay()
            torch.cuda.synchronize()
            _hygon_assert_bits_equal(dev_pair["backing"], ref_pair["backing"])


class _LaunchRecorder:
    def __init__(self, name, log):
        self.name = name
        self.log = log

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.log.append(
            (self.name, kwargs.get("PERSISTENT"))
        )


def _dense_case(n):
    """The bf16 / int64 case of the production slot pool with ``n`` rows."""
    return next(
        c
        for c in HYGON_CASES
        if c["kind"] == "dense"
        and c["cache_shape"] == (6220, 4, 256)
        and c["n"] == n
        and c["cache_dtype"] == torch.bfloat16
    )


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend selects versions")
@pytest.mark.paged_scatter_triton
def test_paged_scatter_hygon_version_dispatch(monkeypatch):
    """Runs on its own: the TLE state starts cleared whatever ran before, the
    default and `v0` have to leave it cleared and `v1` / `v2` have to load HCU
    TLE through the real initializer."""
    backend = importlib.import_module(
        "flaggems_vllm.runtime.backend._hygon.ops.paged_scatter"
    )
    op = flaggems_vllm.paged_scatter_triton
    assert op is backend.paged_scatter_triton

    small = next(c for c in HYGON_CASES if c["id"] == "dense_single_row")
    persistent = _dense_case(16384)
    strided = next(
        c
        for c in HYGON_CASES
        if c["kind"] == "strided_backing"
        and c["cache_dtype"] == torch.float32
        and c["slot_dtype"] == torch.int64
    )

    def forbidden(*_a, **_kw):
        raise AssertionError("TLE initializer must not be called in v0 or default")

    orig_init = backend._init_hcu_tle
    monkeypatch.setattr(backend, "_tle", None)
    monkeypatch.setattr(backend, "_init_hcu_tle", forbidden)
    monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
    for case in (small, persistent, strided):
        run_case(op, case)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    for case in (small, persistent, strided):
        run_case(op, case)
    assert backend._tle is None

    _, dev_small = _build_hygon_pair(small, flaggems_vllm.device)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v9")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        op(dev_small["cache"], dev_small["slots"], dev_small["values"], 4)

    # Missing TLE primitive raises NotImplementedError.
    monkeypatch.setattr(backend, "_init_hcu_tle", orig_init)
    monkeypatch.setattr(backend, "_tle", None)
    with pytest.raises(NotImplementedError, match="HCU TLE"):
        backend._init_hcu_tle(required=("nonexistent.primitive",))
    assert backend._tle is None

    # Empty input returns True without launching any kernel.
    monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
    launches = []
    monkeypatch.setattr(
        backend,
        "_paged_scatter_v0_fast_kernel",
        _LaunchRecorder("v0_fast", launches),
    )
    monkeypatch.setattr(
        backend,
        "_paged_scatter_v0_strided_kernel",
        _LaunchRecorder("v0_strided", launches),
    )
    monkeypatch.setattr(
        backend,
        "_paged_scatter_tle_fast_kernel",
        _LaunchRecorder("tle_fast", launches),
    )
    monkeypatch.setattr(
        backend,
        "_paged_scatter_tle_strided_kernel",
        _LaunchRecorder("tle_strided", launches),
    )
    assert (
        op(dev_small["cache"], dev_small["slots"][:0], dev_small["values"][:0], 4)
        is True
    )
    assert launches == []
    assert backend._tle is None

    built = {
        c["id"]: _build_hygon_pair(c, flaggems_vllm.device)[1]
        for c in (small, persistent, strided)
    }
    for ver, expected in (
        ("v0", [("v0_fast", False), ("v0_fast", True), ("v0_strided", False)]),
        ("v1", [("tle_fast", False), ("tle_fast", True), ("tle_strided", False)]),
        ("v2", [("tle_fast", False), ("tle_fast", True), ("tle_strided", False)]),
        (None, [("v0_fast", False), ("v0_fast", True), ("v0_strided", False)]),
    ):
        if ver is None:
            monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
        else:
            monkeypatch.setenv("GET_FLAGGEMS_VERSION", ver)
        # Cleared first, so a TLE version has to load HCU TLE in this very call.
        backend._tle = None
        launches.clear()
        for c in (small, persistent, strided):
            d = built[c["id"]]
            assert op(d["cache"], d["slots"], d["values"], c["block_size"]) is True
        assert launches == expected, ver
        # The unset default is `v0` here: it stays clear of HCU TLE as well.
        wants_tle = ver in ("v1", "v2")
        assert (backend._tle is not None) is wants_tle, ver


@pytest.mark.skipif(not ON_HYGON, reason="Hygon multi-device test runs on Hygon")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.paged_scatter_triton
def test_paged_scatter_hygon_non_default_device(monkeypatch, version):
    """Tensors on cuda:1 while cuda:0 is current: the backend launches on the
    tensors' card and leaves cuda:0 current afterwards."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 Hygon accelerator devices")
    op = flaggems_vllm.paged_scatter_triton
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    previous = torch.cuda.current_device()
    torch.cuda.set_device(0)
    target = torch.device("cuda:1")
    try:
        for case in (
            next(c for c in HYGON_CASES if c["id"] == "dense_single_row"),
            _dense_case(8192),  # production prefill write, contiguous fast path
            _dense_case(16384),  # persistent (capped) grid
            next(c for c in HYGON_CASES if c["id"] == "padded_blocks_bs3_fp32"),
        ):
            run_case(op, case, target)
            assert torch.cuda.current_device() == 0
    finally:
        torch.cuda.set_device(previous)
