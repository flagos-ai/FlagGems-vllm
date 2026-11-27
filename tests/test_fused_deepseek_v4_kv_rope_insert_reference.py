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

"""CPU oracle checks; runnable with --noconftest without Triton or an accelerator."""

import math

import pytest
import torch

from baseline.fused_deepseek_v4_kv_rope_insert import (
    CACHE_FORMATS,
    build_inputs,
    encode_e4m3,
    native,
    torch_reference,
)

pytestmark = pytest.mark.fused_deepseek_v4_kv_rope_insert


@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
@pytest.mark.parametrize("num_insert", [1, 2, 17])
def test_benchmark_inputs_match_pr1083(cache_format, num_insert):
    binding = {
        "num_tokens": num_insert + 3,
        "num_tokens_insert": num_insert,
        "cache_block_size": 32,
        "cache_format": cache_format,
    }
    args, _ = build_inputs(binding, torch.bfloat16, "cpu", cache_fill=0)
    kv, cache, slots, positions, table, block_size, scale, mxfp8 = args
    assert kv.shape == (num_insert + 3, 512)
    assert kv.dtype == torch.bfloat16
    assert cache.is_contiguous()
    assert torch.count_nonzero(cache.view(torch.uint8)) == 0
    assert cache.shape[0] == (num_insert + 31) // 32 + 1
    assert slots.shape == (num_insert,)
    assert slots.dtype == torch.int64
    assert (slots < 0).sum().item() == int(num_insert > 1)
    if num_insert > 1:
        assert slots[-1].item() == -1
    live = slots[slots >= 0]
    assert live.unique().numel() == live.numel()
    assert torch.all((live >= 0) & (live < num_insert))
    assert torch.equal(positions, torch.arange(num_insert + 3))
    assert table.shape == (num_insert + 3, 64)
    assert table.dtype == torch.float32
    assert block_size == 32
    assert mxfp8 == (cache_format == "mxfp8")
    if cache_format == "fp8":
        assert scale.dtype == torch.float32
        assert scale.item() == 0.5
    else:
        assert scale is None


def test_explicit_native_namespace_is_selected(monkeypatch):
    def entrypoint(*args):
        return None

    class NativeNamespace:
        fused_deepseek_v4_kv_rope_insert = staticmethod(entrypoint)

    loaded = []
    monkeypatch.setenv("KV_ROPE_NATIVE_LIBRARY", "/explicit/native.so")
    monkeypatch.setenv("KV_ROPE_NATIVE_NAMESPACE", "_kv_rope_reference_test")
    monkeypatch.setattr(torch.ops, "load_library", loaded.append)
    monkeypatch.setattr(torch.ops, "_kv_rope_reference_test", NativeNamespace())
    assert native("cuda") is entrypoint
    assert loaded == ["/explicit/native.so"]


def test_missing_explicit_native_does_not_fall_back(monkeypatch):
    monkeypatch.delenv("KV_ROPE_NATIVE_LIBRARY", raising=False)
    monkeypatch.setenv("KV_ROPE_NATIVE_NAMESPACE", "_kv_rope_missing_test")
    with pytest.raises(RuntimeError, match="Native baseline .* missing"):
        native("cuda")


def test_hygon_baseline_rejects_unverified_library(monkeypatch, tmp_path):
    from baseline import fused_deepseek_v4_kv_rope_insert as contract

    library = tmp_path / "unverified.so"
    library.write_bytes(b"not the verified official Hygon library")
    monkeypatch.setenv("KV_ROPE_HYGON_NATIVE_LIBRARY", str(library))
    monkeypatch.setattr(contract, "_hygon_entry", None)
    args, _ = contract.build_inputs(
        dict(
            num_tokens=1,
            num_tokens_insert=1,
            cache_block_size=32,
            cache_format="packed_v4",
        ),
        torch.bfloat16,
        "cpu",
    )
    with pytest.raises(RuntimeError, match="baseline library has changed"):
        contract.hygon_baseline(*args)


@pytest.mark.parametrize("cache_format", ["bf16", "fp8", "mxfp8"])
def test_hygon_baseline_does_not_claim_other_formats(cache_format):
    from baseline import fused_deepseek_v4_kv_rope_insert as contract

    args, _ = contract.build_inputs(
        dict(
            num_tokens=1,
            num_tokens_insert=1,
            cache_block_size=32,
            cache_format=cache_format,
        ),
        torch.bfloat16,
        "cpu",
    )
    with pytest.raises(NotImplementedError, match="V4 packed only"):
        contract.hygon_baseline(*args)


def test_explicit_native_library_errors_are_not_suppressed(monkeypatch):
    monkeypatch.setenv("KV_ROPE_NATIVE_LIBRARY", "/missing/kv_rope/native.so")
    monkeypatch.delenv("KV_ROPE_NATIVE_NAMESPACE", raising=False)
    with pytest.raises(OSError):
        native("cuda")


def test_encoder_all_finite_bf16_values():
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    values = values.view(torch.bfloat16).float()
    values = values[torch.isfinite(values)]
    expected = values.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(encode_e4m3(values), expected)


def test_encoder_fp8_midpoints_and_neighbors():
    lattice = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    ties = (lattice[:-1] + lattice[1:]) * 0.5
    below = torch.nextafter(ties, torch.full_like(ties, -float("inf")))
    above = torch.nextafter(ties, torch.full_like(ties, float("inf")))
    positive = torch.cat((lattice, ties, below, above))
    values = torch.cat(
        (positive, -positive, torch.tensor([0.0, -0.0, float("inf"), -float("inf")]))
    )
    expected = values.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(encode_e4m3(values), expected)


def test_rope_pair_order_and_position_lookup():
    kv = torch.arange(1024).reshape(2, 512).to(torch.bfloat16)
    before = kv.clone()
    cache = torch.zeros(1, 2, 512, dtype=torch.bfloat16)
    table = torch.zeros(2, 64)
    table[0, :32] = 1
    table[1, 32:] = 1
    torch_reference(kv, cache, torch.tensor([1, 0]), torch.tensor([1, 0]), table, 2)
    expected = before[0].clone()
    expected[448::2] = -before[0, 449::2]
    expected[449::2] = before[0, 448::2]
    assert torch.equal(cache[0, 1], expected)
    assert torch.equal(cache[0, 0], before[1])
    assert torch.equal(kv, before)


@pytest.mark.parametrize(
    "even,odd,cosine,sine,dimension,metax_value,default_value",
    [
        (
            -0.5,
            2.015625,
            0.5443320274353027,
            0.8388698697090149,
            449,
            0.67578125,
            0.6796875,
        ),
        (
            0.671875,
            -1.359375,
            0.9095131158828735,
            -0.4156752824783325,
            448,
            0.046142578125,
            0.0458984375,
        ),
    ],
)
def test_metax_reference_fma_order_at_bf16_boundary(
    even, odd, cosine, sine, dimension, metax_value, default_value
):
    kv = torch.zeros(1, 512, dtype=torch.bfloat16)
    kv[:, 448::2] = even
    kv[:, 449::2] = odd
    table = torch.empty(1, 64)
    table[:, :32] = cosine
    table[:, 32:] = sine
    slots, positions = torch.tensor([0]), torch.tensor([0])
    cache = torch.zeros(1, 32, 512, dtype=torch.bfloat16)
    torch_reference(kv, cache, slots, positions, table, 32, _rope_fma_on_cos=True)
    assert cache[0, 0, dimension].item() == metax_value
    torch_reference(kv, cache, slots, positions, table, 32)
    assert cache[0, 0, dimension].item() == default_value


@pytest.mark.parametrize(
    "even,odd,cosine,sine,dimension,value",
    [
        (-0.5, 2.015625, 0.5443320274353027, 0.8388698697090149, 449, 0.6796875),
        (
            0.671875,
            -1.359375,
            0.9095131158828735,
            -0.4156752824783325,
            448,
            0.046142578125,
        ),
        (-0.0, 1.0, 1.0, 0.0, 448, -0.0),
    ],
)
def test_mthreads_reference_fma_and_negative_zero(
    even, odd, cosine, sine, dimension, value
):
    kv = torch.zeros(1, 512, dtype=torch.bfloat16)
    kv[:, 448::2], kv[:, 449::2] = even, odd
    table = torch.empty(1, 64)
    table[:, :32], table[:, 32:] = cosine, sine
    cache = torch.zeros(1, 32, 512, dtype=torch.bfloat16)
    torch_reference(
        kv,
        cache,
        torch.tensor([0]),
        torch.tensor([0]),
        table,
        32,
        _rope_fma_on_even=True,
    )
    expected = torch.tensor(value, dtype=torch.bfloat16).view(torch.int16)
    assert torch.equal(cache[0, 0, dimension].view(torch.int16), expected)


@pytest.mark.parametrize(
    "even,odd,cosine,sine,fma_value,unfused_value",
    [
        (
            -0.75390625,
            -1.015625,
            -0.6124577522277832,
            0.7905033230781555,
            0.0260009765625,
            0.026123046875,
        ),
        (
            -0.8046875,
            -0.28125,
            0.9440011382102966,
            -0.32994234561920166,
            1.7415732145309448e-7,
            1.7881393432617188e-7,
        ),
    ],
)
def test_ascend_unfused_cpu_oracle_keeps_fma_difference_explicit(
    even, odd, cosine, sine, fma_value, unfused_value
):
    kv = torch.zeros(1, 512, dtype=torch.bfloat16)
    kv[:, 448::2], kv[:, 449::2] = even, odd
    table = torch.empty(1, 64)
    table[:, :32], table[:, 32:] = cosine, sine
    cache = torch.zeros(1, 32, 512, dtype=torch.bfloat16)
    args = kv, cache, torch.tensor([0]), torch.tensor([0]), table, 32
    torch_reference(*args)
    assert cache[0, 0, 449].item() == fma_value
    torch_reference(*args, _rope_unfused=True)
    assert cache[0, 0, 449].item() == unfused_value


def _native_fp8_bytes(values):
    return values.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


def _identity_expected(args):
    """Build expected physical bytes using scalar offsets and CPU-native casts."""
    kv, cache, slots, _, _, block_size, scale, mxfp8 = args
    raw = cache.view(torch.uint8)
    pages = raw.as_strided((cache.shape[0], raw.stride(0)), (raw.stride(0), 1))
    expected = pages.clone()
    for row, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        block, offset = divmod(slot, block_size)
        if cache.dtype == torch.bfloat16:
            start = offset * raw.stride(1)
            expected[block, start : start + 1024] = kv[row].view(torch.uint8)
        elif cache.dtype == torch.float8_e4m3fn:
            start = offset * raw.stride(1)
            expected[block, start : start + 512] = _native_fp8_bytes(
                kv[row].float() * (1.0 / scale)
            )
        else:
            group_size, quantized_dims = (32, 512) if mxfp8 else (64, 448)
            data_bytes, scale_bytes = (512, 16) if mxfp8 else (576, 8)
            codes = []
            for column in range(0, quantized_dims, group_size):
                group = kv[row, column : column + group_size].float()
                exponent = math.ceil(
                    math.log2(max(group.abs().max().item(), 1e-4) / 448)
                )
                quantized = _native_fp8_bytes(group * (2.0**-exponent))
                start = offset * data_bytes + column
                expected[block, start : start + group_size] = quantized
                codes.append(exponent + 127)
            if not mxfp8:
                start = offset * data_bytes + 448
                expected[block, start : start + 128] = kv[row, 448:].view(torch.uint8)
                codes.append(0)
            start = block_size * data_bytes + offset * scale_bytes
            expected[block, start : start + scale_bytes] = torch.tensor(
                codes, dtype=torch.uint8
            )
    return pages, expected


@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
@pytest.mark.parametrize("padded_pages", [False, True])
def test_physical_layout_and_untouched_bytes(cache_format, padded_pages):
    binding = dict(
        num_tokens=5, num_tokens_insert=3, cache_block_size=4, cache_format=cache_format
    )
    args, _ = build_inputs(
        binding,
        torch.bfloat16,
        "cpu",
        padded_pages=padded_pages,
        slot_mapping=torch.tensor([7, -9, 0]),
        scale_value=0.7,
    )
    args[0].copy_(torch.linspace(-64, 64, 5 * 512).reshape(5, 512))
    args[4][:, :32] = 1
    args[4][:, 32:] = 0
    before = args[0].clone()
    pages, expected = _identity_expected(args)
    assert torch_reference(*args) is None
    assert torch.equal(pages, expected)
    assert torch.equal(args[0], before)


@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
@pytest.mark.parametrize("empty", [False, True])
def test_empty_and_all_negative_do_not_touch_cache(cache_format, empty):
    count = 0 if empty else 3
    args, _ = build_inputs(
        dict(
            num_tokens=count,
            num_tokens_insert=count,
            cache_block_size=4,
            cache_format=cache_format,
        ),
        torch.bfloat16,
        "cpu",
        slot_mapping=torch.full((count,), -7, dtype=torch.int64),
    )
    args[4].resize_(0, 64)
    before = args[1].view(torch.uint8).clone()
    assert torch_reference(*args) is None
    assert torch.equal(args[1].view(torch.uint8), before)
