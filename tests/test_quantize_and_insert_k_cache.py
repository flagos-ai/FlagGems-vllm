# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
"""Shared NVIDIA, MUSA, PPU, MetaX, Hygon and Ascend K-cache correctness cases.

MThreads, T-Head, Hygon and supported NVIDIA devices compare against the installed
vLLM V4 writer. Other devices use an independent CPU PyTorch composition.
"""

import math

import pytest
import torch

import flaggems_vllm as gems
from baseline import quantize_and_insert_k_cache as workload

# The vLLM Triton writer and reader use native FP8 casts unavailable on SM80.
_USE_NATIVE_REFERENCE = gems.vendor_name in workload.SAME_DEVICE_VENDORS or (
    gems.vendor_name == "nvidia"
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() >= (8, 9)
)
# Only for the supplementary mathematical checks, not the insertion baseline.
_CPU_FP8_REFERENCE = gems.vendor_name in ("metax", "hygon", "ascend")
_TEST_DEVICE = gems.device
_device_fn = gems.runtime.torch_device_fn


def _new_graph():
    if gems.vendor_name == "ascend":
        return _device_fn.NPUGraph()
    if gems.vendor_name == "enflame":
        return _device_fn.GCUGraph()
    return (
        _device_fn.MUSAGraph()
        if gems.vendor_name == "mthreads"
        else _device_fn.CUDAGraph()
    )


pytestmark = pytest.mark.usefixtures("require_quantize_and_insert_k_cache_accelerator")


# Test-only CPU PyTorch composition for the vLLM 0.32 paged K-cache contract.
# FP8 arithmetic is independent of the accelerator/FlagTree conversion. Physical
# views preserve linear reads, cache strides and offsets. Never use this
# reference in production code or as a performance baseline.
def _torch_reference_storage_bytes(tensor):
    storage = tensor.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage, 0, (storage.nbytes(),), (1,)
    )


def _torch_reference_page(cache, index, block_size):
    # Read only a touched page, including bytes hidden by a narrow logical
    # view. In particular, never copy the >2 GiB gap in the large-offset case.
    return torch.empty(0, dtype=torch.uint8, device=cache.device).set_(
        cache.untyped_storage(),
        cache.storage_offset() + index * cache.stride(0),
        (block_size * 584,),
        (1,),
    )


def _torch_reference_quantize_groups(values):
    values = values.float()
    # Triton/native fmax reductions ignore NaNs. An all-NaN group is bounded
    # by the 1e-4 floor, rather than propagating a NaN scale.
    amax = torch.where(values.isnan(), -torch.inf, values.abs()).amax(-1)
    amax = torch.fmax(amax, torch.tensor(1e-4))
    exponent = torch.ceil(torch.log2(amax / 448.0))
    scaled = values / torch.exp2(exponent)[..., None]
    # NVIDIA Triton lowers clamp to min followed by max. NaN (including
    # inf / inf) becomes +448, verified against the native CUDA writer.
    if gems.vendor_name == "nvidia":
        scaled = torch.nan_to_num(scaled, nan=448.0)
    # fmin/fmax implement the native non-propagating clamp semantics.
    quantized = torch.fmin(
        torch.fmax(scaled, torch.tensor(-448.0)), torch.tensor(448.0)
    )
    payload = quantized.to(torch.float8_e4m3fn).view(torch.uint8)
    codes = (exponent + 127).clamp(0, 255).to(torch.uint8)
    return payload, codes


def _torch_reference_shares_storage(a, b):
    return (
        a.device == b.device
        and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    )


def _torch_reference_alias(k, cache, slots, block_size):
    """Preserve group/tail load-store ordering for the single-token aliases.

    Snapshot each allocation once so CPU views retain the original alias
    topology. Cross-token read/write races are outside the native contract.
    """
    snapshots = {}

    def cpu_view(tensor):
        key = (tensor.device, tensor.untyped_storage().data_ptr())
        if key not in snapshots:
            snapshots[key] = _torch_reference_storage_bytes(tensor).cpu().clone()
        return torch.empty(0, dtype=tensor.dtype).set_(
            snapshots[key].untyped_storage(),
            tensor.storage_offset(),
            tensor.shape,
            tensor.stride(),
        )

    cpu_k, cpu_cache, cpu_slots = (cpu_view(t) for t in (k, cache, slots))
    n = slots.shape[0]
    linear_slots = cpu_slots.as_strided((n,), (1,))
    for token in range(n):
        slot = int(linear_slots[token])
        if slot == -1:
            continue
        page, position = divmod(slot, block_size)
        row = _torch_reference_page(cpu_cache, page, block_size)
        data_start, scale_start = position * 576, block_size * 576 + position * 8
        for group in range(7):
            values = cpu_k.as_strided(
                (64,), (1,), cpu_k.storage_offset() + token * 512 + group * 64
            ).clone()
            payload, code = _torch_reference_quantize_groups(values)
            row[data_start + group * 64 : data_start + (group + 1) * 64] = payload
            row[scale_start + group] = code
        row[scale_start + 7] = 0
        for first in range(0, 64, 16):
            values = cpu_k.as_strided(
                (16,), (1,), cpu_k.storage_offset() + token * 512 + 448 + first
            ).clone()
            start = data_start + 448 + first * 2
            row[start : start + 32] = values.view(torch.uint8)
    key = (cache.device, cache.untyped_storage().data_ptr())
    _torch_reference_storage_bytes(cache).copy_(snapshots[key])


def _torch_reference_quantize_and_insert_k_cache(
    k, k_cache, slot_mapping, block_size=64, is_ue8m0=True, use_fnuz=False
):
    assert k.ndim == 2 and k.shape[1] == 512
    assert k.dtype == torch.bfloat16
    assert is_ue8m0
    if use_fnuz:
        raise ValueError("use_fnuz=True requires a platform using FNUZ FP8")
    n = slot_mapping.shape[0]
    if n == 0:
        return
    if _torch_reference_shares_storage(k, k_cache) or _torch_reference_shares_storage(
        slot_mapping, k_cache
    ):
        _torch_reference_alias(k, k_cache, slot_mapping, block_size)
        return
    slots = slot_mapping.as_strided((n,), (1,)).cpu()
    valid = slots != -1
    if not valid.any():
        return  # Do not read K when every token is skipped.
    rows = k.as_strided((n, 512), (512, 1)).cpu()[valid].contiguous()
    slots = slots[valid].to(torch.int64)
    payload, codes = _torch_reference_quantize_groups(rows[:, :448].reshape(-1, 7, 64))
    data = torch.cat(
        (payload.reshape(-1, 448), rows[:, 448:].contiguous().view(torch.uint8)), -1
    )
    scales = torch.cat((codes, torch.zeros(len(rows), 1, dtype=torch.uint8)), -1)
    pages, positions = slots // block_size, slots % block_size
    order = pages.argsort()
    pages, positions, data, scales = (
        tensor[order] for tensor in (pages, positions, data, scales)
    )
    unique_pages, counts = pages.unique_consecutive(return_counts=True)
    first = 0
    for page, count in zip(unique_pages.tolist(), counts.tolist()):
        last = first + count
        selected = positions[first:last]
        physical = _torch_reference_page(k_cache, page, block_size)
        result = physical.cpu().clone()
        result[: block_size * 576].view(block_size, 576)[selected] = data[first:last]
        result[block_size * 576 :].view(block_size, 8)[selected] = scales[first:last]
        physical.copy_(result)
        first = last


def _torch_reference_dequantize_and_gather_k_cache(
    out, k_cache, seq_lens, gather_lens, block_table, block_size, offset=0
):
    """Independent CPU PyTorch decoder, preserving untouched output regions."""
    result = out.cpu().clone()
    table, lengths = block_table.cpu(), seq_lens.cpu()
    counts = gather_lens.cpu() if gather_lens is not None else lengths
    cached_pages = {}
    for request, (length, count) in enumerate(zip(lengths.tolist(), counts.tolist())):
        for i, position in enumerate(range(length - count, length)):
            page = int(table[request, position // block_size])
            if page not in cached_pages:
                cached_pages[page] = _torch_reference_page(
                    k_cache, page, block_size
                ).cpu()
            row = cached_pages[page]
            local = position % block_size
            data_start, scale_start = local * 576, block_size * 576 + local * 8
            fp8 = row[data_start : data_start + 448].view(torch.float8_e4m3fn).float()
            scale = torch.exp2(row[scale_start : scale_start + 7].float() - 127)
            tail = row[data_start + 448 : data_start + 576].view(torch.bfloat16)
            result[request, offset + i] = torch.cat(
                ((fp8 * scale.repeat_interleave(64)).to(torch.bfloat16), tail)
            )
    out.copy_(result)


@pytest.fixture(scope="module", autouse=True)
def _reference_threads():
    # Small CPU reference reductions/scatters suffer from large thread pools.
    # Scope the change to this module and restore it for unrelated tests.
    previous = torch.get_num_threads()
    if not _USE_NATIVE_REFERENCE:
        torch.set_num_threads(1)
    try:
        yield
    finally:
        if not _USE_NATIVE_REFERENCE:
            torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def native():
    op = (
        workload.native()
        if _USE_NATIVE_REFERENCE
        else _torch_reference_quantize_and_insert_k_cache
    )
    if op is None:
        pytest.fail(
            f"Native vLLM reference unavailable: {workload.NATIVE_UNAVAILABLE_REASON}"
        )
    if gems.vendor_name in workload.SAME_DEVICE_VENDORS:
        assert op.__module__ == "vllm.models.deepseek_v4.common.ops.cache_utils"
        assert op is not gems.quantize_and_insert_k_cache
    return op


# optest looks for op_timeout and the operator marker on the same function.
@pytest.mark.op_timeout(12600)
@pytest.mark.quantize_and_insert_k_cache
@pytest.mark.parametrize("binding", workload.synthetic_grid(), ids=workload.key_shape)
def test_native_bytes(binding, native):
    _, data = workload.build_inputs(binding, torch.bfloat16, _TEST_DEVICE)
    expected = data["k_cache"].clone()
    k_before, slots_before = data["k"].clone(), data["slot_mapping"].clone()
    native(**dict(data, k_cache=expected))
    assert gems.quantize_and_insert_k_cache(**data) is None
    torch.testing.assert_close(data["k_cache"], expected, rtol=0, atol=0)
    torch.testing.assert_close(data["k"], k_before, rtol=0, atol=0)
    torch.testing.assert_close(data["slot_mapping"], slots_before, rtol=0, atol=0)


@pytest.mark.quantize_and_insert_k_cache
@pytest.mark.parametrize(
    "profile", ["zero", "boundary", "special", "all_invalid", "empty", "stride"]
)
def test_edges(profile, native):
    _, data = workload.build_inputs(
        dict(n=17, block_size=64, random=True), torch.bfloat16, _TEST_DEVICE
    )
    if profile == "zero":
        data["k"].zero_()
    elif profile == "boundary":
        data["k"].copy_(
            torch.linspace(-448, 448, 512, device=_TEST_DEVICE).to(torch.bfloat16)
        )
        data["k"][:, :64] *= 2**-20
    elif profile == "special":
        data["k"][:, :5] = torch.tensor(
            [float("nan"), float("inf"), -float("inf"), -0.0, 0.0], device=_TEST_DEVICE
        )
    elif profile == "all_invalid":
        data["slot_mapping"].fill_(-1)
    elif profile == "empty":
        data["slot_mapping"] = data["slot_mapping"][:0]
    elif profile == "stride":
        old = data["k_cache"]
        storage = torch.full(
            (old.shape[0], old.shape[1] + 128),
            165,
            dtype=torch.uint8,
            device=_TEST_DEVICE,
        )
        data["k_cache"] = storage[:, : old.shape[1]]
    expected = data["k_cache"].clone()
    # Preserve row strides in both invocations.
    if profile == "stride":
        ref_storage = storage.clone()
        expected = ref_storage[:, : old.shape[1]]
    native(**dict(data, k_cache=expected))
    gems.quantize_and_insert_k_cache(**data)
    torch.testing.assert_close(data["k_cache"], expected, rtol=0, atol=0)
    if profile == "stride":
        torch.testing.assert_close(storage, ref_storage, rtol=0, atol=0)


@pytest.mark.quantize_and_insert_k_cache
@pytest.mark.parametrize("bad", ["dtype", "ue8m0", "fnuz"])
def test_reject(bad, request):
    _, data = workload.build_inputs(
        dict(n=17, block_size=64, random=False), torch.bfloat16, _TEST_DEVICE
    )
    if bad == "dtype":
        data["k"] = data["k"].float()
    elif bad == "ue8m0":
        data["is_ue8m0"] = False
    elif bad == "fnuz":
        data["use_fnuz"] = True
    error = AssertionError if bad in ("dtype", "ue8m0") else ValueError
    if gems.vendor_name in workload.SAME_DEVICE_VENDORS:
        native = request.getfixturevalue("native")
        with pytest.raises(error):
            native(**data)
    with pytest.raises(error):
        gems.quantize_and_insert_k_cache(**data)


@pytest.mark.quantize_and_insert_k_cache
def test_export():
    assert "quantize_and_insert_k_cache" in gems.__all__
    assert callable(gems.quantize_and_insert_k_cache)
    if gems.vendor_name in ("mthreads", "thead", "hygon", "ascend"):
        assert gems.quantize_and_insert_k_cache.__module__ == (
            f"flaggems_vllm.runtime.backend._{gems.vendor_name}.ops.quantize_and_insert_k_cache"
        )


@pytest.mark.quantize_and_insert_k_cache
def test_mathematical_reference_and_roundtrip(request):
    binding = dict(n=65, block_size=64, random=False)
    _, data = workload.build_inputs(binding, torch.bfloat16, _TEST_DEVICE)
    data["slot_mapping"] = torch.arange(65, device=_TEST_DEVICE, dtype=torch.int64)
    if gems.vendor_name == "mthreads":
        _check_cache_roundtrip(binding, data, request.getfixturevalue("native"))
        return
    k = data["k"][:65]
    if _CPU_FP8_REFERENCE:
        k = k.cpu()
    x = k[:, :448].float().reshape(65, 7, 64)
    exponent = torch.ceil(torch.log2(x.abs().amax(-1).clamp_min(1e-4) / 448.0))
    scales = torch.exp2(exponent)
    quant = (x / scales[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    if gems.vendor_name in ("hygon", "thead"):
        native = request.getfixturevalue("native")
        expected_cache = data["k_cache"].clone()
        native(**dict(data, k_cache=expected_cache))
    gems.quantize_and_insert_k_cache(**data)
    cache = data["k_cache"]
    if gems.vendor_name in ("hygon", "thead"):
        torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)
    for t in range(65):
        block, pos = divmod(t, 64)
        row = cache[block]
        if _CPU_FP8_REFERENCE:
            row = row.cpu()
        torch.testing.assert_close(
            row[pos * 576 : pos * 576 + 448],
            quant[t].reshape(-1).view(torch.uint8),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            row[pos * 576 + 448 : (pos + 1) * 576],
            k[t, 448:].contiguous().view(torch.uint8),
            rtol=0,
            atol=0,
        )
        start = 64 * 576 + pos * 8
        torch.testing.assert_close(
            row[start : start + 7], (exponent[t] + 127).to(torch.uint8), rtol=0, atol=0
        )
        assert row[start + 7].item() == 0
    out = torch.empty(1, 65, 512, dtype=torch.bfloat16, device=_TEST_DEVICE)
    # Decode independently when testing the insertion kernel on these devices.
    gather = (
        _torch_reference_dequantize_and_gather_k_cache
        if gems.vendor_name == "thead"
        or _CPU_FP8_REFERENCE
        or (gems.vendor_name == "nvidia" and not _USE_NATIVE_REFERENCE)
        else gems.dequantize_and_gather_k_cache
    )
    gather(
        out,
        cache,
        torch.tensor([65], dtype=torch.int32, device=_TEST_DEVICE),
        None,
        torch.tensor([[0, 1]], dtype=torch.int32, device=_TEST_DEVICE),
        64,
    )
    expected = torch.cat(
        [
            (quant.float() * scales[..., None]).reshape(65, 448).to(torch.bfloat16),
            k[:, 448:],
        ],
        dim=1,
    )
    actual = out[0].cpu() if _CPU_FP8_REFERENCE else out[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.quantize_and_insert_k_cache
@pytest.mark.parametrize("layout", ["column_step", "transpose", "expanded", "offset"])
def test_native_physical_views(layout, native):
    n = 17
    _, data = workload.build_inputs(
        dict(n=n, block_size=64, random=False), torch.bfloat16, _TEST_DEVICE
    )
    backing = torch.randn(n * 1024 + 32, dtype=torch.bfloat16, device=_TEST_DEVICE)
    if layout == "column_step":
        data["k"] = backing[8 : 8 + n * 1024].view(n, 1024)[:, ::2]
    elif layout == "transpose":
        data["k"] = backing[8 : 8 + n * 512].view(512, n).t()
    elif layout == "expanded":
        data["k"] = backing[:512].view(1, 512).expand(n, 512)
    else:
        data["k"] = backing[8 : 8 + n * 512].view(n, 512)
    # Physical slots differ from logical stride-2 values but remain valid,
    # unique IDs. Both kernels must read the first n physical entries.
    slots = torch.arange(2 * n + 4, dtype=torch.int64, device=_TEST_DEVICE)
    data["slot_mapping"] = slots[2 : 2 + 2 * n : 2]
    expected = data["k_cache"].clone()
    native(**dict(data, k_cache=expected))
    gems.quantize_and_insert_k_cache(**data)
    torch.testing.assert_close(data["k_cache"], expected, rtol=0, atol=0)


@pytest.mark.quantize_and_insert_k_cache
@pytest.mark.parametrize("cache_first", [False, True])
def test_disjoint_shared_storage(cache_first, native):
    cache_bytes = 64 * 584
    # K and slots share the cache allocation, but neither read range overlaps
    # the cache write envelope. Test adjacency in both address orders.
    storage = torch.full(
        (cache_bytes + 1024 + 8,), 165, dtype=torch.uint8, device=_TEST_DEVICE
    )
    if cache_first:
        cache = storage[:cache_bytes].view(1, -1)
        k = storage[cache_bytes : cache_bytes + 1024].view(torch.bfloat16).view(1, 512)
        slots = storage[-8:].view(torch.int64)
    else:
        k = storage[:1024].view(torch.bfloat16).view(1, 512)
        slots = storage[1024:1032].view(torch.int64)
        cache = storage[1032:].view(1, -1)
    k.normal_()
    slots.zero_()
    before = storage.clone()
    expected = cache.clone()
    native(k, expected, slots)
    gems.quantize_and_insert_k_cache(k, cache, slots)
    torch.testing.assert_close(cache, expected, rtol=0, atol=0)
    if cache_first:
        torch.testing.assert_close(
            storage[cache_bytes:], before[cache_bytes:], rtol=0, atol=0
        )
    else:
        torch.testing.assert_close(storage[:1032], before[:1032], rtol=0, atol=0)


@pytest.mark.quantize_and_insert_k_cache
@pytest.mark.parametrize("case", ["k_overlap", "slots_overlap", "unused_cache_row"])
def test_alias_native_single_launch(case, native, monkeypatch):
    import importlib

    module = importlib.import_module("flaggems_vllm.ops.quantize_and_insert_k_cache")

    class NoTuning:
        def __getitem__(self, grid):
            raise AssertionError("aliasing must not run the autotuner")

    monkeypatch.setattr(module, "_tuned_quantize_and_insert_k_kernel", NoTuning())
    monkeypatch.setattr(
        module, "_tuned_native_quantize_and_insert_k_kernel", NoTuning()
    )
    width = 64 * 584
    backing = torch.full((2 * width,), 165, device=_TEST_DEVICE, dtype=torch.uint8)
    if case == "k_overlap":
        backing[:1024].view(torch.bfloat16).normal_()
    elif case == "slots_overlap":
        backing[:8].view(torch.int64).zero_()
    else:
        backing[width : width + 1024].view(torch.bfloat16).normal_()
    expected = backing.clone()
    k_separate = torch.randn(1, 512, dtype=torch.bfloat16, device=_TEST_DEVICE)
    slot_separate = torch.zeros(1, dtype=torch.int64, device=_TEST_DEVICE)

    def inputs(storage):
        k = (
            storage[:1024].view(torch.bfloat16).view(1, 512)
            if case == "k_overlap"
            else (
                storage[width : width + 1024].view(torch.bfloat16).view(1, 512)
                if case == "unused_cache_row"
                else k_separate
            )
        )
        slots = (
            storage[:8].view(torch.int64) if case == "slots_overlap" else slot_separate
        )
        return k, storage.view(2, width), slots

    native(*inputs(expected))
    gems.quantize_and_insert_k_cache(*inputs(backing))
    torch.testing.assert_close(backing, expected, rtol=0, atol=0)


@pytest.mark.quantize_and_insert_k_cache
@pytest.mark.parametrize(
    "case",
    [
        "narrow_cache",
        "cache_rank3",
        "short_k_view",
        "slot_rank2",
        "slot_int32",
        "skipped_reads",
    ],
)
def test_native_without_extra_checks(case, native):
    width = 64 * 584
    backing = torch.full((2, width), 165, device=_TEST_DEVICE, dtype=torch.uint8)
    expected = backing.clone()
    k = torch.randn(3, 512, dtype=torch.bfloat16, device=_TEST_DEVICE)
    slots = torch.arange(3, device=_TEST_DEVICE, dtype=torch.int64)
    cache, ref_cache = backing, expected
    if case == "narrow_cache":
        cache, ref_cache = backing[:, :1], expected[:, :1]
    elif case == "cache_rank3":
        cache, ref_cache = backing.view(2, 64, 584), expected.view(2, 64, 584)
    elif case == "short_k_view":
        k = k[:1]  # Underlying storage still contains all three physical rows.
    elif case == "slot_rank2":
        slots = slots.view(3, 1)
    elif case == "slot_int32":
        slots = slots.int()
    else:
        k = k[:1].clone().expand(3, 512)  # Too short if read, but no K reads occur.
        slots.fill_(-1)
    native(k, ref_cache, slots)
    gems.quantize_and_insert_k_cache(k, cache, slots)
    torch.testing.assert_close(backing, expected, rtol=0, atol=0)


@pytest.mark.quantize_and_insert_k_cache
@pytest.mark.parametrize("binding", workload.upstream_cases(), ids=workload.key_shape)
def test_vllm032_input_matrix(binding, native):
    """Upstream V4 roundtrip, magnitude, gather and fused-reference K inputs."""
    _, data = workload.build_inputs(binding, torch.bfloat16, _TEST_DEVICE)
    _check_cache_roundtrip(binding, data, native)


def _check_cache_roundtrip(binding, data, native):
    expected = data["k_cache"].clone()
    native(**dict(data, k_cache=expected))
    gems.quantize_and_insert_k_cache(**data)
    torch.testing.assert_close(data["k_cache"], expected, rtol=0, atol=0)
    n, b = binding["n"], binding["block_size"]
    # Execute the original upstream mathematical assertions as well as the
    # stronger byte checks for the standalone V4 cache tests.
    if gems.vendor_name != "mthreads" and binding["suite"] in (
        "roundtrip",
        "paged_gather",
        "magnitude",
    ):
        if binding["suite"] == "roundtrip":
            _upstream_quant_cache_roundtrip(n, b)
        elif binding["suite"] == "paged_gather":
            _upstream_paged_gather(
                binding["seq_lens"], binding["gather_lens"], binding["offset"]
            )
        else:
            _upstream_quant_magnitude_range()
    seqs = binding.get("seq_lens", [n])
    gathers = binding.get("gather_lens") or seqs
    offset = binding.get("offset", 0)
    # Recover each request's physical block table from the actual slot map.
    table = torch.full(
        (len(seqs), max((s + b - 1) // b for s in seqs)),
        -1000000,
        dtype=torch.int32,
        device=_TEST_DEVICE,
    )
    start = 0
    for i, length in enumerate(seqs):
        pages = data["slot_mapping"][start : start + length : b] // b
        table[i, : pages.numel()] = pages.int()
        start += length
    out = torch.full(
        (len(seqs), offset + max(gathers) + 3, 512),
        -123.0,
        dtype=torch.bfloat16,
        device=_TEST_DEVICE,
    )
    gather_args = (
        torch.tensor(seqs, dtype=torch.int32, device=_TEST_DEVICE),
        (
            torch.tensor(gathers, dtype=torch.int32, device=_TEST_DEVICE)
            if binding.get("gather_lens")
            else None
        ),
        table,
        b,
        offset,
    )
    pages = data["k_cache"][:, : b * 584].view(-1, b, 584)
    _upstream_gather(out, pages, *gather_args)
    if gems.vendor_name == "mthreads":
        # Decode both pages with vLLM, including gather offsets and untouched rows.
        expected_out = torch.full_like(out, -123)
        expected_pages = expected[:, : b * 584].view(-1, b, 584)
        _upstream_gather(expected_out, expected_pages, *gather_args)
        torch.testing.assert_close(out, expected_out, rtol=0, atol=0)
        return
    start = 0
    for i, (length, count) in enumerate(zip(seqs, gathers)):
        original = data["k"][start + length - count : start + length]
        recovered = out[i, offset : offset + count]
        if gems.vendor_name == "ascend":
            # Compute the exact power-of-two error bound on the reference
            # device. NPU exp2 may round even an integral exponent down.
            original = original.cpu()
            recovered = recovered.cpu()
        torch.testing.assert_close(
            recovered[:, 448:], original[:, 448:], rtol=0, atol=0
        )
        x = original[:, :448].float().reshape(count, 7, 64)
        scale = torch.exp2(
            torch.ceil(torch.log2(x.abs().amax(-1).clamp_min(1e-4) / 448))
        )
        error = (recovered[:, :448].float() - original[:, :448].float()).abs().amax(-1)
        assert torch.all(error <= 16 * scale.amax(-1))
        if binding["suite"] == "magnitude":
            magnitude = original[:, :448].float().abs().amax(-1)
            assert torch.all(
                error[magnitude > 0.01] / magnitude[magnitude > 0.01] < 0.15
            )
        assert torch.all(out[i, :offset] == -123)
        assert torch.all(out[i, offset + count :] == -123)
        start += length


@pytest.mark.quantize_and_insert_k_cache
@pytest.mark.parametrize("block_size", [1, 2, 3, 7, 32, 128, 256])
def test_additional_block_sizes(block_size, native):
    for n in (max(1, block_size - 1), block_size, block_size + 1):
        _, data = workload.build_inputs(
            dict(n=n, block_size=block_size, random=True), torch.bfloat16, _TEST_DEVICE
        )
        expected = data["k_cache"].clone()
        native(**dict(data, k_cache=expected))
        gems.quantize_and_insert_k_cache(**data)
        torch.testing.assert_close(data["k_cache"], expected, rtol=0, atol=0)


@pytest.mark.quantize_and_insert_k_cache
def test_large_cache_offset(native):
    # First write starts beyond signed int32 range; allocate only the two
    # touched rows as reference. The 2 GiB hole is never copied or initialized.
    stride = 2**31 + 576
    width = 64 * 584
    if _device_fn.mem_get_info()[0] < stride + width + 512 * 1024**2:
        pytest.fail("Insufficient GPU memory for int64 cache-offset validation")
    backing = torch.empty(stride + width, dtype=torch.uint8, device=_TEST_DEVICE)
    cache = backing.as_strided((2, width), (stride, 1))
    cache[0].fill_(165)
    cache[1].fill_(165)
    ref = torch.full((2, width), 165, dtype=torch.uint8, device=_TEST_DEVICE)
    k = torch.randn(2, 512, dtype=torch.bfloat16, device=_TEST_DEVICE)
    slots = torch.tensor([64, 127], dtype=torch.int64, device=_TEST_DEVICE)
    native(k, ref, slots)
    gems.quantize_and_insert_k_cache(k, cache, slots)
    torch.testing.assert_close(cache, ref, rtol=0, atol=0)
    # Also run the native writer at the same >2 GiB addresses.
    cache[1].fill_(165)
    native(k, cache, slots)
    torch.testing.assert_close(cache, ref, rtol=0, atol=0)


@pytest.mark.quantize_and_insert_k_cache
@pytest.mark.parametrize("alias", [False, True])
def test_cuda_graph_warm_replay(alias, native):
    width = 64 * 584
    backing = torch.full((width + 1024,), 165, dtype=torch.uint8, device=_TEST_DEVICE)
    cache = backing[:width].view(1, -1)
    k = (
        backing[-1024:].view(torch.bfloat16).view(1, 512)
        if alias
        else torch.empty(1, 512, dtype=torch.bfloat16, device=_TEST_DEVICE)
    )
    k.normal_()
    slots = torch.zeros(1, dtype=torch.int64, device=_TEST_DEVICE)
    stream = _device_fn.Stream()
    stream.wait_stream(_device_fn.current_stream())
    with _device_fn.stream(stream):
        gems.quantize_and_insert_k_cache(k, cache, slots)
        native(k, cache, slots)
    _device_fn.current_stream().wait_stream(stream)
    graph = _new_graph()
    with _device_fn.graph(graph, stream=stream):
        gems.quantize_and_insert_k_cache(k, cache, slots)
    for value in (0.001, 1.0, 100.0):
        k.fill_(value)
        expected = torch.full_like(cache, 165)
        native(k, expected, slots)
        cache.fill_(165)
        graph.replay()
        _device_fn.synchronize()
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)


@pytest.mark.quantize_and_insert_k_cache
def test_cuda_graph_cold_dispatch(native, monkeypatch):
    import importlib

    module = importlib.import_module("flaggems_vllm.ops.quantize_and_insert_k_cache")

    class NoTuning:
        def __getitem__(self, grid):
            raise AssertionError("uncached graph capture must not run autotuning")

    monkeypatch.setattr(module, "_tuned_quantize_and_insert_k_kernel", NoTuning())
    monkeypatch.setattr(
        module, "_tuned_native_quantize_and_insert_k_kernel", NoTuning()
    )
    _, data = workload.build_inputs(
        dict(n=19, block_size=64, random=False), torch.bfloat16, _TEST_DEVICE
    )
    expected = data["k_cache"].clone()
    native(**dict(data, k_cache=expected))
    _device_fn.synchronize()
    graph = _new_graph()
    with _device_fn.graph(graph):
        gems.quantize_and_insert_k_cache(**data)
    graph.replay()
    _device_fn.synchronize()
    torch.testing.assert_close(data["k_cache"], expected, rtol=0, atol=0)


@pytest.mark.quantize_and_insert_k_cache
def test_nondefault_stream(native):
    stream = _device_fn.Stream()
    stream.wait_stream(_device_fn.current_stream())
    with _device_fn.stream(stream):
        _, data = workload.build_inputs(
            dict(n=73, block_size=64, random=True), torch.bfloat16, _TEST_DEVICE
        )
        expected = data["k_cache"].clone()
        native(**dict(data, k_cache=expected))
        gems.quantize_and_insert_k_cache(**data)
    _device_fn.current_stream().wait_stream(stream)
    torch.testing.assert_close(data["k_cache"], expected, rtol=0, atol=0)


# vLLM v0.32.0 tests/kernels/test_compressor_kv_cache.py reference inventory.
# Original mathematical assertions are invoked by test_vllm032_input_matrix;
# private names keep pytest collection and the shared case matrix unchanged.
VLLM032_REFERENCE_CASES = {
    "test_deepseek_v4_attention_quant_cache_roundtrip": {
        "helper": "_upstream_quant_cache_roundtrip",
        "cases": 8,
    },
    "test_dequantize_and_gather_k_cache": {
        "helper": "_upstream_paged_gather",
        "cases": 2,
    },
    "test_deepseek_v4_quant_magnitude_range": {
        "helper": "_upstream_quant_magnitude_range",
        "cases": 1,
    },
}


def _upstream_gather(*args, **kwargs):
    # vLLM 0.33 selects an NVIDIA-only CuTe DSL reader on PPU. Decode the
    # bytes independently after comparing both writers on the device.
    if gems.vendor_name == "thead" or not _USE_NATIVE_REFERENCE:
        return _torch_reference_dequantize_and_gather_k_cache(*args, **kwargs)
    # Keep vLLM imports lazy so accelerator availability can be checked first.
    from vllm.models.deepseek_v4.common.ops import dequantize_and_gather_k_cache

    return dequantize_and_gather_k_cache(*args, **kwargs)


def _upstream_ue8m0_reference(x: torch.Tensor, block_size: int, fp8_max: float):
    """PyTorch reference for UE8M0 FP8 quantization (per-block, power-of-2 scale).

    Returns (x_fp8, scales) where x_fp8 is float8_e4m3fn and scales are float32.
    """
    if _CPU_FP8_REFERENCE:
        x = x.cpu()
    assert x.dim() == 1
    n = x.numel()
    n_blocks = math.ceil(n / block_size)
    x_fp8 = torch.zeros(n, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.zeros(n_blocks, dtype=torch.float32, device=x.device)
    for i in range(n_blocks):
        start = i * block_size
        end = min(start + block_size, n)
        block = x[start:end].float()
        amax = block.abs().max().clamp(min=0.0001)
        raw_scale = amax / fp8_max
        exponent = math.ceil(math.log2(raw_scale.item()))
        scale = 2.0**exponent
        scales[i] = scale
        quantized = (block / scale).clamp(-fp8_max, fp8_max)
        x_fp8[start:end] = quantized.to(torch.float8_e4m3fn)
    return (x_fp8, scales)


def _upstream_quant_cache_roundtrip(num_tokens: int, block_size: int):
    """compressed_kv → quantize_and_insert_k_cache → dequantize_and_gather_k_cache
    → compare against original."""
    HEAD_DIM = 512
    NOPE_DIM = 448
    HEAD_BYTES = 584
    FP8_MAX = 448.0
    QUANT_BLOCK = 64
    num_blocks = (num_tokens + block_size - 1) // block_size + 1
    device = _TEST_DEVICE
    compressed_kv = torch.randn(
        num_tokens, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    k_cache = torch.zeros(
        num_blocks, block_size, HEAD_BYTES, dtype=torch.uint8, device=device
    )
    k_cache_2d = k_cache.view(num_blocks, -1)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    gems.quantize_and_insert_k_cache(
        compressed_kv, k_cache_2d, slot_mapping, block_size=block_size
    )
    num_reqs = 1
    max_blocks_per_seq = num_blocks
    out = torch.zeros(
        num_reqs, num_tokens, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    seq_lens = torch.tensor([num_tokens], dtype=torch.int32, device=device)
    block_table = torch.arange(
        max_blocks_per_seq, dtype=torch.int32, device=device
    ).unsqueeze(0)
    _upstream_gather(out, k_cache, seq_lens, None, block_table, block_size, offset=0)
    recovered = out[0, :num_tokens]
    nope_orig = compressed_kv[:, :NOPE_DIM].float()
    nope_recv = recovered[:, :NOPE_DIM].float()
    nope_diff = (nope_recv - nope_orig).abs()
    for t in range(num_tokens):
        _, scales = _upstream_ue8m0_reference(
            compressed_kv[t, :NOPE_DIM].float(), QUANT_BLOCK, FP8_MAX
        )
        max_allowed = 16.0 * scales.max().item()
        token_diff = nope_diff[t].max().item()
        assert (
            token_diff <= max_allowed
        ), f"Token {t} nope diff {token_diff} exceeds max_allowed {max_allowed} (scale={scales.max().item()})"
    rope_diff = (recovered[:, NOPE_DIM:] - compressed_kv[:, NOPE_DIM:]).abs()
    assert (
        rope_diff.max().item() == 0.0
    ), f"RoPE portion should be exact but got max diff {rope_diff.max().item()}"


def _upstream_dequantize_and_gather_reference(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor | None,
    block_table: torch.Tensor,
    block_size: int,
    offset: int,
) -> None:
    if _CPU_FP8_REFERENCE:
        device_out = out
        out = out.cpu().clone()
        k_cache = k_cache.cpu()
        seq_lens = seq_lens.cpu()
        gather_lens = gather_lens.cpu() if gather_lens is not None else None
        block_table = block_table.cpu()
    fp8_dim = 448
    bf16_dim = 64
    scale_dim = 8
    quant_block = 64
    token_data_size = fp8_dim + bf16_dim * 2
    for req_id in range(seq_lens.shape[0]):
        seq_len = seq_lens[req_id].item()
        gather_len = gather_lens[req_id].item() if gather_lens is not None else seq_len
        start_pos = seq_len - gather_len
        for i in range(gather_len):
            pos = start_pos + i
            pos_in_block = pos % block_size
            block_idx = block_table[req_id, pos // block_size].item()
            cache_block = k_cache[block_idx].view(-1)
            token_data_start = pos_in_block * token_data_size
            fp8_bytes = cache_block[token_data_start : token_data_start + fp8_dim]
            fp8_vals = fp8_bytes.view(torch.float8_e4m3fn).float()
            scale_start = block_size * token_data_size + pos_in_block * scale_dim
            encoded_scales = cache_block[scale_start : scale_start + scale_dim]
            scales = torch.exp2(encoded_scales[:7].float() - 127.0)
            dequant = fp8_vals * scales.repeat_interleave(quant_block)
            bf16_start = token_data_start + fp8_dim
            bf16_bytes = cache_block[bf16_start : bf16_start + bf16_dim * 2]
            bf16_tail = bf16_bytes.view(torch.bfloat16)
            out[req_id, offset + i, :fp8_dim] = dequant
            out[req_id, offset + i, fp8_dim:] = bf16_tail
    if _CPU_FP8_REFERENCE:
        device_out.copy_(out)


def _upstream_paged_gather(
    seq_lens_host: list[int], gather_lens_host: list[int] | None, offset: int
):
    block_size = 64
    head_dim = 512
    nope_dim = 448
    scale_dim = 8
    head_bytes = nope_dim + (head_dim - nope_dim) * 2 + scale_dim
    device = _TEST_DEVICE
    num_reqs = len(seq_lens_host)
    num_tokens = sum(seq_lens_host)
    max_gather_len = max(gather_lens_host or seq_lens_host)
    max_blocks_per_seq = math.ceil(max(seq_lens_host) / block_size)
    num_blocks = sum((math.ceil(seq_len / block_size) for seq_len in seq_lens_host))
    compressed_kv = torch.randn(
        num_tokens, head_dim, dtype=torch.bfloat16, device=device
    )
    physical_blocks = torch.randperm(num_blocks, device=device)
    block_table = torch.full(
        (num_reqs, max_blocks_per_seq),
        int(-1000000.0),
        dtype=torch.int32,
        device=device,
    )
    start = 0
    for req_id, seq_len in enumerate(seq_lens_host):
        num_req_blocks = math.ceil(seq_len / block_size)
        req_blocks = physical_blocks[start : start + num_req_blocks]
        block_table[req_id, :num_req_blocks] = req_blocks
        start += num_req_blocks
    slot_mapping = torch.empty(num_tokens, dtype=torch.int64, device=device)
    start = 0
    for req_id, seq_len in enumerate(seq_lens_host):
        logical_pos = torch.arange(seq_len, dtype=torch.int64, device=device)
        block_idx = block_table[req_id, logical_pos // block_size].to(torch.int64)
        token_slots = block_idx * block_size + logical_pos % block_size
        slot_mapping[start : start + seq_len] = token_slots
        start += seq_len
    k_cache = torch.empty(
        num_blocks, block_size, head_bytes, dtype=torch.uint8, device=device
    )
    k_cache_2d = k_cache.view(num_blocks, -1)
    gems.quantize_and_insert_k_cache(
        compressed_kv, k_cache_2d, slot_mapping, block_size
    )
    out_shape = (num_reqs, offset + max_gather_len + 3, head_dim)
    ref_out = torch.empty(out_shape, dtype=torch.bfloat16, device=device)
    actual_out = torch.empty_like(ref_out)
    seq_lens = torch.tensor(seq_lens_host, dtype=torch.int32, device=device)
    gather_lens = (
        torch.tensor(gather_lens_host, dtype=torch.int32, device=device)
        if gather_lens_host is not None
        else None
    )
    _upstream_dequantize_and_gather_reference(
        ref_out, k_cache, seq_lens, gather_lens, block_table, block_size, offset
    )
    _upstream_gather(
        actual_out, k_cache, seq_lens, gather_lens, block_table, block_size, offset
    )
    _device_fn.synchronize()
    for req_id, seq_len in enumerate(seq_lens_host):
        gather_len = (
            gather_lens_host[req_id] if gather_lens_host is not None else seq_len
        )
        actual = actual_out[req_id, offset : offset + gather_len]
        expected = ref_out[req_id, offset : offset + gather_len]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _upstream_quant_magnitude_range():
    """Test that quantization handles a range of magnitudes correctly."""
    HEAD_DIM = 512
    NOPE_DIM = 448
    HEAD_BYTES = 584
    block_size = 16
    num_tokens = 4
    num_blocks = 2
    device = _TEST_DEVICE
    compressed_kv = torch.zeros(
        num_tokens, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    compressed_kv[0] = 0.001
    compressed_kv[1] = 1.0
    compressed_kv[2] = 100.0
    compressed_kv[3] = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=device)
    k_cache = torch.zeros(
        num_blocks, block_size, HEAD_BYTES, dtype=torch.uint8, device=device
    )
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    gems.quantize_and_insert_k_cache(
        compressed_kv, k_cache.view(num_blocks, -1), slot_mapping, block_size
    )
    out = torch.zeros(1, num_tokens, HEAD_DIM, dtype=torch.bfloat16, device=device)
    seq_lens = torch.tensor([num_tokens], dtype=torch.int32, device=device)
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(
        0
    )
    _upstream_gather(out, k_cache, seq_lens, None, block_table, block_size, offset=0)
    recovered = out[0, :num_tokens]
    rope_diff = (recovered[:, NOPE_DIM:] - compressed_kv[:, NOPE_DIM:]).abs().max()
    assert rope_diff.item() == 0.0, f"RoPE diff {rope_diff.item()}"
    for t in range(num_tokens):
        orig = compressed_kv[t, :NOPE_DIM].float()
        recv = recovered[t, :NOPE_DIM].float()
        abs_diff = (recv - orig).abs().max().item()
        magnitude = orig.abs().max().item()
        if magnitude > 0.01:
            rel_err = abs_diff / magnitude
            assert (
                rel_err < 0.15
            ), f"Token {t}: rel_err={rel_err:.4f}, abs_diff={abs_diff:.6f}, magnitude={magnitude:.4f}"
