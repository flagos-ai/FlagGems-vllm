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
from functools import partial

import pytest
import torch

import flaggems_vllm
from flaggems_vllm import testing as utils

from . import conftest as cfg

CACHE_FORMATS = ("bf16", "fp8", "packed_v4", "mxfp8")
INLINE_MXFP8_VENDORS = ("thead", "hygon")

# Functional coverage retains DP padding and upstream's 256-token page cases.
TEST_SHAPES = [
    (1, 1, 32),
    (4, 1, 32),
    (20, 17, 32),
    (128, 117, 32),
    (1027, 1024, 32),
    (8192, 8192, 32),
    (4, 1, 256),
    (20, 17, 256),
    (1026, 1023, 256),
    (1027, 1024, 256),
]
if flaggems_vllm.vendor_name == "ascend":
    TEST_SHAPES.append((16384, 16384, 32))

SHAPES = (
    [(1, 1, 32), (20, 17, 32), (20, 17, 256), (1026, 1023, 256)]
    if cfg.QUICK_MODE
    else TEST_SHAPES
)


def _cache_spec(cache_format):
    return {
        "bf16": (torch.bfloat16, 512),
        "fp8": (torch.float8_e4m3fn, 512),
        "packed_v4": (torch.uint8, 584),
        "mxfp8": (torch.uint8, 528),
    }[cache_format]


def _make_inputs(
    num_tokens,
    num_tokens_insert,
    cache_block_size,
    cache_format,
    *,
    padded_pages=False,
    slot_mapping=None,
    position_offset=0,
    scale_value=0.5,
    cache_fill=0xA5,
):
    device = flaggems_vllm.device
    cache_dtype, width = _cache_spec(cache_format)
    kv = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
    num_blocks = (num_tokens_insert + cache_block_size - 1) // cache_block_size + 1
    page_stride = cache_block_size * width
    if padded_pages:
        page_stride = ((page_stride + 575) // 576) * 576 + 576
    itemsize = 2 if cache_dtype == torch.bfloat16 else 1
    # Construct the cache from raw bytes to avoid an FP8 cast during setup.
    backing = torch.full(
        (num_blocks, page_stride * itemsize),
        cache_fill,
        dtype=torch.uint8,
        device=device,
    ).view(cache_dtype)
    cache = backing.as_strided(
        (num_blocks, cache_block_size, width), (page_stride, width, 1)
    )
    # Unique shuffled slots stress paged writes; larger cases mask one row.
    if slot_mapping is None:
        slots = torch.randperm(num_tokens_insert, dtype=torch.int64, device=device)
        if num_tokens_insert > 1:
            slots[-1] = -1
    else:
        slots = slot_mapping
    positions = torch.arange(
        position_offset,
        position_offset + num_tokens,
        dtype=torch.int64,
        device=device,
    )
    angle_positions = torch.arange(
        position_offset + num_tokens, dtype=torch.int64, device=device
    )
    angles = (
        angle_positions.float()[:, None]
        * (10000.0 ** (-torch.arange(0, 64, 2, device=device).float() / 64))[None, :]
    )
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)
    scale = (
        torch.tensor([scale_value], dtype=torch.float32, device=device)
        if cache_format == "fp8"
        else None
    )
    return {
        "kv": kv,
        "k_cache": cache,
        "slot_mapping": slots,
        "position_ids": positions,
        "cos_sin_cache": cos_sin,
        "cache_block_size": cache_block_size,
        "fp8_scale": scale,
        "kv_mxfp8": cache_format == "mxfp8",
    }


def _integer_power_of_two(exponent):
    """Exact normal FP32 powers for the finite FP8 quantization exponent range.

    NPU exp2 can differ by one ULP even for integral exponents. That shifts
    exact E4M3 midpoints, so construct the IEEE exponent instead of using exp2.
    """
    return ((exponent.to(torch.int32) + 127) << 23).view(torch.float32)


def encode_e4m3(values):
    """Independent arithmetic E4M3 encoder; no device FP8 cast is needed.

    Quantize to the exponent-dependent lattice with torch.round (ties to
    even), rather than reusing the Triton encoder's FP32 mantissa bit logic.
    """
    values = values.float()
    magnitude = values.abs().clamp(max=448.0)
    exponent = torch.floor(torch.log2(magnitude.clamp_min(2.0**-6)))
    inverse_step = _integer_power_of_two(3 - exponent)
    rounded = torch.round(magnitude * inverse_step).to(torch.int32)
    normal = (exponent.to(torch.int32) + 7) * 8 + rounded - 8
    encoded = torch.where(magnitude >= 2.0**-6, normal, rounded)
    encoded = torch.where(torch.isnan(values), 0x7F, encoded)
    # Some NPU signbit implementations drop the sign of -0.0. Read the IEEE
    # sign directly while keeping the independent arithmetic rounding above.
    sign = (values.view(torch.int32) >> 24) & 0x80
    return (sign | encoded).to(torch.uint8)


def _quantize_reference(values, group_size):
    groups = values.reshape(values.shape[0], -1, group_size)
    absmax = groups.abs().amax(dim=-1).clamp_min(1e-4)
    exponent = torch.ceil(torch.log2(absmax / 448.0))
    normalized = groups * _integer_power_of_two(-exponent).unsqueeze(-1)
    return encode_e4m3(normalized).reshape(values.shape), (exponent + 127).to(
        torch.uint8
    )


def torch_reference(
    kv,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    cache_block_size,
    fp8_scale=None,
    kv_mxfp8=False,
    *,
    inline_mxfp8_scale=False,
    _rope_fma_on_cos=False,
    _rope_fma_on_even=False,
    _rope_unfused=False,
):
    """Torch reference for RoPE, quantization, and paged cache writes."""
    if slot_mapping.numel() == 0:
        return
    rows = torch.nonzero(slot_mapping >= 0, as_tuple=True)[0]
    if rows.numel() == 0:
        return
    slots = slot_mapping[rows]
    values = kv[rows].float()
    angles = cos_sin_cache[position_ids[rows]]
    cosine, sine = angles[:, :32], angles[:, 32:]
    pairs = values[:, 448:].reshape(-1, 32, 2)
    rotated = values.clone()
    if _rope_fma_on_even:
        if kv.device.type != "cpu":
            raise RuntimeError("the RoPE FMA oracle must run on the CPU")
        even, odd = pairs[:, :, 0], pairs[:, :, 1]
        # BF16 x FP32 fits in FP64: round only once for each explicit FP32
        # FMA. The other product is rounded to FP32 before the addition.
        rotated[:, 448::2] = (
            even.double() * cosine.double() - (odd * sine).double()
        ).float()
        rotated[:, 449::2] = (
            even.double() * sine.double() + (odd * cosine).double()
        ).float()
    elif _rope_fma_on_cos:
        even, odd = pairs[:, :, 0], pairs[:, :, 1]
        # Round the sine product to FP32 before the fused cosine multiply-add.
        # Evaluate the fused expression in FP64 before its FP32 rounding.
        rotated[:, 448::2] = (
            even.double() * cosine.double() - (odd * sine).double()
        ).float()
        rotated[:, 449::2] = (
            odd.double() * cosine.double() + (even * sine).double()
        ).float()
    else:
        rotated[:, 448::2] = pairs[:, :, 0] * cosine - pairs[:, :, 1] * sine
        odd_cosine = pairs[:, :, 1] * cosine
        if _rope_unfused:
            rotated[:, 449::2] = pairs[:, :, 0] * sine + odd_cosine
        else:
            rotated[:, 449::2] = torch.addcmul(odd_cosine, pairs[:, :, 0], sine)
    block = slots // cache_block_size
    offset = slots % cache_block_size

    if k_cache.dtype == torch.bfloat16:
        k_cache[block, offset] = rotated.to(torch.bfloat16)
    elif k_cache.dtype == torch.float8_e4m3fn:
        # Reinterpret storage only: even an FP8-incomplete device can compare
        # the resulting E4M3 bytes without executing an FP8 cast kernel.
        k_cache.view(torch.uint8)[block, offset] = encode_e4m3(
            rotated * (1.0 / fp8_scale)
        )
    else:
        width = k_cache.shape[2]
        pages = k_cache.as_strided(
            (k_cache.shape[0], cache_block_size * width),
            (k_cache.stride(0), 1),
        )
        rounded = rotated.to(torch.bfloat16)
        if kv_mxfp8:
            data_bytes, scale_bytes = 512, 16
            payload, scales = _quantize_reference(rounded.float(), 32)
            if inline_mxfp8_scale:
                k_cache[block, offset] = torch.cat((payload, scales), dim=-1)
                return
        else:
            data_bytes, scale_bytes = 576, 8
            quantized, codes = _quantize_reference(rounded[:, :448].float(), 64)
            payload = torch.cat(
                (quantized, rounded[:, 448:].contiguous().view(torch.uint8)),
                dim=-1,
            )
            scales = torch.cat((codes, torch.zeros_like(codes[:, :1])), dim=-1)
        data_end = cache_block_size * data_bytes
        data_view = pages[:, :data_end].view(-1, cache_block_size, data_bytes)
        scale_view = pages[:, data_end:].view(-1, cache_block_size, scale_bytes)
        data_view[block, offset] = payload
        scale_view[block, offset] = scales


def _cpu_reference(
    kv,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    cache_block_size,
    fp8_scale=None,
    kv_mxfp8=False,
    **rope_options,
):
    """CPU-only numerical oracle, copied back solely for functional tests."""
    # Some backends cannot copy noncontiguous E4M3 tensors to the CPU.
    # Copy their storage bytes without invoking a low-precision conversion.
    device_cache = (
        k_cache.view(torch.uint8) if k_cache.dtype == torch.float8_e4m3fn else k_cache
    )
    cpu_cache = device_cache.cpu()
    torch_reference(
        kv.cpu(),
        cpu_cache.view(k_cache.dtype),
        slot_mapping.cpu(),
        position_ids.cpu(),
        cos_sin_cache.cpu(),
        cache_block_size,
        fp8_scale.cpu() if fp8_scale is not None else None,
        kv_mxfp8,
        **rope_options,
    )
    device_cache.copy_(cpu_cache)


cpu_even_fma_reference = partial(_cpu_reference, _rope_fma_on_even=True)
cpu_cos_fma_reference = partial(_cpu_reference, _rope_fma_on_cos=True)


def cpu_reference_for_vendor(vendor):
    if vendor == "ascend":
        return partial(_cpu_reference, _rope_unfused=True)
    if vendor in INLINE_MXFP8_VENDORS:
        return partial(cpu_cos_fma_reference, inline_mxfp8_scale=True)
    if vendor == "metax":
        return cpu_cos_fma_reference
    return cpu_even_fma_reference


CPU_REF = cpu_reference_for_vendor(flaggems_vllm.vendor_name)


def _assert_bytes_equal(actual, expected):
    utils.assert_close(
        actual.view(torch.uint8), expected.view(torch.uint8), torch.uint8, atol=0
    )


def _native_reference(cache_format):
    if cfg.TO_CPU or flaggems_vllm.vendor_name in ("hygon", "mthreads"):
        return None
    if torch.device(flaggems_vllm.device).type != "cuda":
        return None
    try:
        importlib.import_module("vllm._custom_ops")
    except (ImportError, AttributeError, RuntimeError, OSError):
        return None
    op = getattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert", None)
    return op if callable(op) else None


def _write_reference(cache_format, **inputs):
    reference = _native_reference(cache_format) or CPU_REF
    reference(**inputs)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
@pytest.mark.parametrize("num_tokens,num_tokens_insert,cache_block_size", SHAPES)
@torch.inference_mode()
def test_matches_reference(
    num_tokens, num_tokens_insert, cache_block_size, cache_format
):
    inputs = _make_inputs(num_tokens, num_tokens_insert, cache_block_size, cache_format)
    reference_cache = inputs["k_cache"].clone()
    kv_before = inputs["kv"].clone()

    _write_reference(cache_format, **dict(inputs, k_cache=reference_cache))
    result = flaggems_vllm.fused_deepseek_v4_kv_rope_insert(
        kv=inputs["kv"],
        k_cache=inputs["k_cache"],
        slot_mapping=inputs["slot_mapping"],
        position_ids=inputs["position_ids"],
        cos_sin_cache=inputs["cos_sin_cache"],
        cache_block_size=inputs["cache_block_size"],
        fp8_scale=inputs["fp8_scale"],
        kv_mxfp8=inputs["kv_mxfp8"],
    )

    assert result is None
    _assert_bytes_equal(inputs["kv"], kv_before)
    _assert_bytes_equal(inputs["k_cache"], reference_cache)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
@torch.inference_mode()
def test_nontrivial_positions_slots_and_scale(cache_format):
    slots = torch.tensor(
        [9, 3, 11, -7, 0], dtype=torch.int64, device=flaggems_vllm.device
    )
    inputs = _make_inputs(
        8,
        5,
        4,
        cache_format,
        slot_mapping=slots,
        position_offset=7,
        scale_value=0.7,
    )
    reference_cache = inputs["k_cache"].clone()

    _write_reference(cache_format, **dict(inputs, k_cache=reference_cache))
    inputs["position_ids"][3] = -1  # Padding positions need not be valid.
    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(
        kv=inputs["kv"],
        k_cache=inputs["k_cache"],
        slot_mapping=inputs["slot_mapping"],
        position_ids=inputs["position_ids"],
        cos_sin_cache=inputs["cos_sin_cache"],
        cache_block_size=inputs["cache_block_size"],
        fp8_scale=inputs["fp8_scale"],
        kv_mxfp8=inputs["kv_mxfp8"],
    )

    _assert_bytes_equal(inputs["k_cache"], reference_cache)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
@torch.inference_mode()
def test_matches_reference_with_padded_pages(cache_format):
    cache_block_size = 256
    num_insert = 17
    num_blocks = (num_insert + cache_block_size - 1) // cache_block_size + 1
    slots = torch.randperm(num_blocks * cache_block_size, device=flaggems_vllm.device)[
        :num_insert
    ]
    slots[::5] = -1
    inputs = _make_inputs(
        20,
        num_insert,
        cache_block_size,
        cache_format,
        padded_pages=True,
        slot_mapping=slots,
    )
    page_stride = inputs["k_cache"].stride(0)
    backing = inputs["k_cache"].as_strided((num_blocks, page_stride), (page_stride, 1))
    reference_backing = backing.clone()
    reference_cache = reference_backing.as_strided(
        inputs["k_cache"].shape, inputs["k_cache"].stride()
    )
    kv_before = inputs["kv"].clone()

    _write_reference(cache_format, **dict(inputs, k_cache=reference_cache))
    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(
        kv=inputs["kv"],
        k_cache=inputs["k_cache"],
        slot_mapping=inputs["slot_mapping"],
        position_ids=inputs["position_ids"],
        cos_sin_cache=inputs["cos_sin_cache"],
        cache_block_size=inputs["cache_block_size"],
        fp8_scale=inputs["fp8_scale"],
        kv_mxfp8=inputs["kv_mxfp8"],
    )

    _assert_bytes_equal(backing, reference_backing)
    _assert_bytes_equal(inputs["kv"], kv_before)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize("block_size", (32, 256))
def test_mxfp8_cache_layout(block_size):
    device = flaggems_vllm.device
    slots = torch.tensor(
        [0, 1, block_size - 1, block_size, -1], dtype=torch.int64, device=device
    )
    inputs = _make_inputs(
        5, 5, block_size, "mxfp8", padded_pages=True, slot_mapping=slots
    )
    values = torch.tensor([448, 896, -224, 1792, -448], dtype=torch.bfloat16)
    inputs["kv"] = values[:, None].repeat(1, 512).to(device)
    inputs["cos_sin_cache"][:, :32].fill_(1)
    inputs["cos_sin_cache"][:, 32:].zero_()
    inputs["position_ids"][-1] = -1

    cache = inputs["k_cache"]
    num_blocks, page_stride = cache.shape[0], cache.stride(0)
    backing = cache.as_strided((num_blocks, page_stride), (page_stride, 1))
    expected = torch.full((num_blocks, page_stride), 0xA5, dtype=torch.uint8)
    # Every group maps to +448 or -448 after scaling, with distinct UE8M0 codes.
    for page, slot, byte, code in (
        (0, 0, 0x7E, 127),
        (0, 1, 0x7E, 128),
        (0, block_size - 1, 0xFE, 126),
        (1, 0, 0x7E, 129),
    ):
        if flaggems_vllm.vendor_name in ("thead", "hygon"):
            payload = slot * 528
            scale = payload + 512
        else:
            payload = slot * 512
            scale = block_size * 512 + slot * 16
        expected[page, payload : payload + 512] = byte
        expected[page, scale : scale + 16] = code

    reference = backing.cpu().clone()
    CPU_REF(**dict(inputs, k_cache=reference.as_strided(cache.shape, cache.stride())))
    _assert_bytes_equal(reference, expected)

    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)
    _assert_bytes_equal(backing.cpu(), expected)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
@torch.inference_mode()
def test_empty_insert_is_noop(cache_format):
    inputs = _make_inputs(4, 0, 32, cache_format)
    cache_before = inputs["k_cache"].clone()
    kv_before = inputs["kv"].clone()

    result = flaggems_vllm.fused_deepseek_v4_kv_rope_insert(
        kv=inputs["kv"],
        k_cache=inputs["k_cache"],
        slot_mapping=inputs["slot_mapping"],
        position_ids=inputs["position_ids"],
        cos_sin_cache=inputs["cos_sin_cache"],
        cache_block_size=inputs["cache_block_size"],
        fp8_scale=inputs["fp8_scale"],
        kv_mxfp8=inputs["kv_mxfp8"],
    )

    assert result is None
    _assert_bytes_equal(inputs["kv"], kv_before)
    _assert_bytes_equal(inputs["k_cache"], cache_before)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
def test_all_negative_slots_are_noop(cache_format):
    slots = torch.tensor([-1, -7, -99], device=flaggems_vllm.device)
    inputs = _make_inputs(5, 3, 32, cache_format, slot_mapping=slots)
    inputs["position_ids"].fill_(-1)
    inputs["cos_sin_cache"] = inputs["cos_sin_cache"][:0]
    before = inputs["k_cache"].view(torch.uint8).clone()
    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)
    _assert_bytes_equal(inputs["k_cache"].view(torch.uint8), before)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize("cache_format", ("bf16", "fp8"))
def test_noncontiguous_token_stride(cache_format):
    inputs = _make_inputs(20, 17, 32, cache_format)
    cache = inputs["k_cache"]
    blocks, block_size, width = cache.shape
    token_stride = width + 16
    block_stride = block_size * token_stride + 128
    itemsize = cache.element_size()
    backing = torch.full(
        (blocks, block_stride * itemsize),
        0xA5,
        dtype=torch.uint8,
        device=cache.device,
    )
    reference_backing = backing.clone()
    inputs["k_cache"] = backing.view(cache.dtype).as_strided(
        cache.shape, (block_stride, token_stride, 1)
    )
    reference_cache = reference_backing.view(cache.dtype).as_strided(
        cache.shape, (block_stride, token_stride, 1)
    )
    _write_reference(cache_format, **dict(inputs, k_cache=reference_cache))
    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)
    _assert_bytes_equal(backing, reference_backing)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
def test_public_api_selects_backend_override():
    vendor = flaggems_vllm.vendor_name
    if vendor not in ("ascend", "metax", "thead", "mthreads", "hygon"):
        pytest.skip("Backend override dispatch check")
    assert f"._{vendor}.ops." in (
        flaggems_vllm.fused_deepseek_v4_kv_rope_insert.__module__
    )


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
def test_fp8_rounding_and_scale_boundaries(cache_format):
    # BF16 neighbors of every E4M3 midpoint, signed zero, saturation, tiny
    # groups and maxima exactly at/on either side of UE8M0 power boundaries.
    lattice = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    midpoints = ((lattice[:-1] + lattice[1:]) * 0.5).bfloat16()
    below = torch.nextafter(midpoints, torch.full_like(midpoints, -float("inf")))
    above = torch.nextafter(midpoints, torch.full_like(midpoints, float("inf")))
    positive = torch.cat((lattice.bfloat16(), midpoints, below, above))
    pattern = torch.cat((positive, -positive))
    inputs = _make_inputs(20, 17, 32, cache_format, scale_value=1.0)
    values = pattern.repeat((20 * 512 + pattern.numel() - 1) // pattern.numel())
    values = values[: 20 * 512].reshape(20, 512)
    # Set entire rows to known extrema so each scale group exercises the edge.
    values[0].zero_()
    values[1].fill_(2**-20)
    values[2].fill_(448.0)
    values[3].fill_(446.0)
    values[4].fill_(450.0)
    values[5].fill_(-448.0)
    values[6].fill_(57344.0)
    inputs["kv"] = values.to(flaggems_vllm.device)
    inputs["cos_sin_cache"][:, :32].fill_(1)
    inputs["cos_sin_cache"][:, 32:].zero_()
    cpu_inputs = {
        key: value.cpu() if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    native_ref = _native_reference(cache_format)
    CPU_REF(**cpu_inputs)
    if native_ref is not None:
        native_cache = inputs["k_cache"].clone()
        native_ref(**dict(inputs, k_cache=native_cache))
        _assert_bytes_equal(native_cache.cpu(), cpu_inputs["k_cache"])
    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)
    actual = inputs["k_cache"].cpu()
    _assert_bytes_equal(actual, cpu_inputs["k_cache"])

    if cache_format == "fp8":
        # Check midpoint bytes against the CPU's native E4M3 conversion.
        slots = cpu_inputs["slot_mapping"]
        live = slots >= 0
        block_size = cpu_inputs["cache_block_size"]
        pages, offsets = slots[live] // block_size, slots[live] % block_size
        prefix = values[: slots.numel(), :448][live].float()
        expected = prefix.clamp(-448, 448).to(torch.float8_e4m3fn)
        _assert_bytes_equal(actual.view(torch.uint8)[pages, offsets, :448], expected)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
def test_nonzero_cache_storage_offset(cache_format):
    inputs = _make_inputs(20, 17, 32, cache_format)
    cache = inputs["k_cache"]
    # Keep a prefix and suffix around the physical cache, both checked below.
    prefix_bytes = 32
    byte_count = cache.numel() * cache.element_size()
    storage = torch.full(
        (byte_count + prefix_bytes * 2,),
        0xA5,
        dtype=torch.uint8,
        device=cache.device,
    )
    expected = storage.clone()
    inputs["k_cache"] = (
        storage[prefix_bytes : prefix_bytes + byte_count]
        .view(cache.dtype)
        .view(cache.shape)
    )
    expected_cache = (
        expected[prefix_bytes : prefix_bytes + byte_count]
        .view(cache.dtype)
        .view(cache.shape)
    )
    _write_reference(cache_format, **dict(inputs, k_cache=expected_cache))
    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)
    _assert_bytes_equal(storage, expected)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
def test_per_tensor_fp8_does_not_round_rope_through_bf16():
    cache_format = "fp8"
    inputs = _make_inputs(1, 1, 32, cache_format, scale_value=1.0)
    inputs["kv"].zero_()
    inputs["kv"][:, 448::2] = 1
    # The even component lies just above the FP8 midpoint 0.53125. An
    # incorrect BF16 intermediate rounds it back onto that midpoint, changing
    # the final E4M3 byte from 0.5625 to 0.5.
    cosine = 0.5315
    inputs["cos_sin_cache"][:, :32].fill_(cosine)
    inputs["cos_sin_cache"][:, 32:].fill_((1.0 - cosine * cosine) ** 0.5)
    cpu_inputs = {
        key: value.cpu() if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    native_ref = _native_reference(cache_format)
    CPU_REF(**cpu_inputs)
    expected = cpu_inputs["k_cache"]
    assert expected[0, 0, 448].float().item() == 0.5625
    if native_ref is not None:
        native_cache = inputs["k_cache"].clone()
        native_ref(**dict(inputs, k_cache=native_cache))
        _assert_bytes_equal(native_cache.cpu(), expected)
    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)
    _assert_bytes_equal(inputs["k_cache"].cpu(), expected)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
@pytest.mark.parametrize(
    "even,odd,cosine,sine,dimension,expected_value,scale",
    [
        (-0.5, 2.015625, 0.5443320274353027, 0.8388698697090149, 449, 0.67578125, 1.0),
        (
            0.671875,
            -1.359375,
            0.9095131158828735,
            -0.4156752824783325,
            448,
            0.046142578125,
            0.04331343248486519,
        ),
    ],
)
def test_native_rope_fma_order(
    cache_format, even, odd, cosine, sine, dimension, expected_value, scale
):
    if flaggems_vllm.vendor_name not in ("metax", "thead", "hygon"):
        pytest.skip("Vendor native cosine FMA contraction order")
    inputs = _make_inputs(1, 1, 32, cache_format, scale_value=scale)
    inputs["kv"].zero_()
    inputs["kv"][:, 448::2] = even
    inputs["kv"][:, 449::2] = odd
    inputs["cos_sin_cache"][:, :32].fill_(cosine)
    inputs["cos_sin_cache"][:, 32:].fill_(sine)
    reference_cache = inputs["k_cache"].clone()
    native_ref = _native_reference(cache_format)
    CPU_REF(**dict(inputs, k_cache=reference_cache))
    expected = reference_cache.cpu()
    if cache_format == "bf16":
        assert expected[0, 0, dimension].float().item() == expected_value
    elif cache_format == "packed_v4":
        rope = expected[0, 0, 448:576].view(torch.bfloat16)
        assert rope[dimension - 448].float().item() == expected_value
    if native_ref is not None:
        native_cache = inputs["k_cache"].clone()
        native_ref(**dict(inputs, k_cache=native_cache))
        _assert_bytes_equal(native_cache.cpu(), expected)
    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)
    _assert_bytes_equal(inputs["k_cache"].cpu(), expected)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
@pytest.mark.parametrize(
    "cosine,sine", [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
)
def test_native_rope_signed_zeros(cache_format, cosine, sine):
    if flaggems_vllm.vendor_name not in ("metax", "thead", "mthreads", "hygon"):
        pytest.skip("Native RoPE signed-zero regression")
    slots = torch.arange(17, device=flaggems_vllm.device)
    inputs = _make_inputs(20, 17, 32, cache_format, scale_value=1.0, slot_mapping=slots)
    values = (
        torch.tensor([-0.0, 0.0], dtype=torch.bfloat16).repeat(20 * 256).view(20, 512)
    )
    values[:, 448:] = torch.tensor(
        [-0.0, 1.0, 0.0, -1.0, -1.0, -0.0, 1.0, 0.0], dtype=torch.bfloat16
    ).repeat(8)
    inputs["kv"] = values.to(flaggems_vllm.device)
    inputs["cos_sin_cache"][:, :32].fill_(cosine)
    inputs["cos_sin_cache"][:, 32:].fill_(sine)
    cpu_inputs = {
        key: value.cpu() if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    native_ref = _native_reference(cache_format)
    CPU_REF(**cpu_inputs)
    expected = cpu_inputs["k_cache"]
    if native_ref is not None:
        native_cache = inputs["k_cache"].clone()
        native_ref(**dict(inputs, k_cache=native_cache))
        _assert_bytes_equal(native_cache.cpu(), expected)
    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)
    _assert_bytes_equal(inputs["k_cache"].cpu(), expected)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize(
    "cache_format,invalid",
    [
        (cache_format, invalid)
        for cache_format, invalid in (
            ("bf16", "overlapping_tokens"),
            ("bf16", "overlapping_pages"),
            ("fp8", "overlapping_tokens"),
            ("fp8", "overlapping_pages"),
            ("packed_v4", "packed_token_stride"),
            ("packed_v4", "overlapping_pages"),
            ("packed_v4", "unaligned_page"),
            ("packed_v4", "unaligned_offset"),
            ("mxfp8", "packed_token_stride"),
            ("mxfp8", "overlapping_pages"),
        )
    ],
)
def test_rejects_unsupported_cache_layout(cache_format, invalid):
    inputs = _make_inputs(4, 4, 32, cache_format)
    cache = inputs["k_cache"]
    blocks, block_size, width = cache.shape
    page = block_size * width
    backing = torch.empty(
        (page + block_size) * (blocks + 1) * cache.element_size(),
        device=cache.device,
        dtype=torch.uint8,
    ).view(cache.dtype)
    strides = {
        "overlapping_tokens": (page, width - 1, 1),
        "overlapping_pages": (page - 2, width, 1),
        "packed_token_stride": (page + block_size, width + 1, 1),
        "unaligned_page": (page + 1, width, 1),
        "unaligned_offset": (page, width, 1),
    }
    inputs["k_cache"] = backing.as_strided(
        cache.shape, strides[invalid], storage_offset=int(invalid == "unaligned_offset")
    )
    with pytest.raises(NotImplementedError):
        flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize("cache_format", CACHE_FORMATS)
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
    ],
)
def test_even_rope_fma_order(cache_format, even, odd, cosine, sine, dimension, value):
    if flaggems_vllm.vendor_name not in ("nvidia", "mthreads"):
        pytest.skip("Even-cos and odd-sin FMA order")
    inputs = _make_inputs(1, 1, 32, cache_format, scale_value=1.0)
    inputs["kv"].zero_()
    inputs["kv"][:, 448::2] = even
    inputs["kv"][:, 449::2] = odd
    inputs["cos_sin_cache"][:, :32].fill_(cosine)
    inputs["cos_sin_cache"][:, 32:].fill_(sine)
    expected = inputs["k_cache"].clone()
    CPU_REF(**dict(inputs, k_cache=expected))
    if cache_format == "bf16":
        assert expected[0, 0, dimension].item() == value
    elif cache_format == "packed_v4":
        rope = expected[0, 0, 448:576].cpu().view(torch.bfloat16)
        assert rope[dimension - 448].item() == value
    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)
    _assert_bytes_equal(inputs["k_cache"], expected)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Ascend RoPE lowering"
)
def test_ascend_rope_rounds_fp32_products_before_addition():
    inputs = _make_inputs(2, 2, 32, "bf16", slot_mapping=None)
    device = flaggems_vllm.device
    inputs["slot_mapping"] = torch.arange(2, device=device)
    inputs["kv"][:, 448:] = (
        torch.tensor(
            [[-0.75390625, -1.015625], [-0.8046875, -0.28125]], dtype=torch.bfloat16
        )
        .repeat(1, 32)
        .to(device)
    )
    angles = torch.tensor(
        [
            [-0.6124577522277832, 0.7905033230781555],
            [0.9440011382102966, -0.32994234561920166],
        ]
    )
    inputs["cos_sin_cache"] = angles.repeat_interleave(32, dim=1).to(device)
    expected = inputs["k_cache"].clone()
    CPU_REF(**dict(inputs, k_cache=expected))
    assert expected[0, :2, 449].cpu().tolist() == [
        0.026123046875,
        1.7881393432617188e-07,
    ]
    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)
    _assert_bytes_equal(inputs["k_cache"], expected)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.parametrize(
    "cache_format,invalid",
    [
        ("packed_v4", "kv_dtype"),
        ("packed_v4", "cache_width"),
        ("packed_v4", "positions"),
        ("fp8", "scale"),
    ],
)
def test_invalid_metadata_is_rejected(cache_format, invalid):
    inputs = _make_inputs(4, 4, 32, cache_format)
    if invalid == "kv_dtype":
        inputs["kv"] = inputs["kv"].float()
    elif invalid == "cache_width":
        inputs["k_cache"] = inputs["k_cache"][:, :, :-1]
    elif invalid == "positions":
        inputs["position_ids"] = inputs["position_ids"][:3]
    else:
        inputs["fp8_scale"] = None
    with pytest.raises(RuntimeError):
        flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.skipif(cfg.QUICK_MODE, reason="Exhaustive E4M3 conversion sweep")
def test_thead_encoder_all_finite_fp16_values():
    cache_format = "fp8"
    if flaggems_vllm.vendor_name not in ("thead", "mthreads", "hygon"):
        pytest.skip("Backend E4M3 conversion sweep")
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.float16)
    values = values[torch.isfinite(values)].float()
    count = values.numel() // 32
    slots = torch.arange(count, device=flaggems_vllm.device)
    inputs = _make_inputs(
        count, count, 32, cache_format, scale_value=1.0, slot_mapping=slots
    )
    inputs["kv"].zero_()
    inputs["kv"][:, 448::2] = 1
    inputs["position_ids"] = slots
    table = torch.cat((values.reshape(count, 32), torch.zeros(count, 32)), dim=1)
    inputs["cos_sin_cache"] = table.to(flaggems_vllm.device)
    native_cache = inputs["k_cache"].clone()
    native_ref = _native_reference(cache_format)
    if native_ref is not None:
        native_ref(**dict(inputs, k_cache=native_cache))
    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)
    if native_ref is not None:
        _assert_bytes_equal(inputs["k_cache"], native_cache)
    actual = inputs["k_cache"].cpu().view(torch.uint8).reshape(-1, 512)
    expected = values.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(actual[:count, 448::2].reshape(-1), expected)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
@pytest.mark.skipif(cfg.QUICK_MODE, reason="Exhaustive UE8M0 exponent sweep")
def test_thead_ue8m0_all_positive_finite_bf16_maxima():
    if flaggems_vllm.vendor_name not in ("thead", "mthreads", "hygon"):
        pytest.skip("Backend integer UE8M0 exponent sweep")
    maxima = (
        torch.arange(0x7F80, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    )
    count = (maxima.numel() + 6) // 7
    padded = torch.zeros(count * 7, dtype=torch.bfloat16)
    padded[: maxima.numel()] = maxima
    slots = torch.arange(count, device=flaggems_vllm.device)
    inputs = _make_inputs(count, count, 32, "packed_v4", slot_mapping=slots)
    values = torch.zeros(count, 512, dtype=torch.bfloat16)
    values[:, :448] = (
        padded.reshape(count, 7, 1).expand(count, 7, 64).reshape(count, 448)
    )
    inputs["kv"] = values.to(flaggems_vllm.device)
    inputs["cos_sin_cache"][:, :32].fill_(1)
    inputs["cos_sin_cache"][:, 32:].zero_()
    native_cache = inputs["k_cache"].clone()
    native_ref = _native_reference("packed_v4")
    if native_ref is not None:
        native_ref(**dict(inputs, k_cache=native_cache))
    flaggems_vllm.fused_deepseek_v4_kv_rope_insert(**inputs)
    if native_ref is not None:
        _assert_bytes_equal(inputs["k_cache"], native_cache)
    pages = inputs["k_cache"].cpu().reshape(-1, 32 * 584)
    codes = pages[:, 32 * 576 :].reshape(-1, 8)[:count, :7].reshape(-1)
    exponent = torch.ceil(torch.log2(maxima.float().clamp_min(1e-4) / 448))
    assert torch.equal(codes[: maxima.numel()], (exponent + 127).to(torch.uint8))
    if flaggems_vllm.vendor_name in ("mthreads", "hygon"):
        padded_exponent = torch.ceil(torch.log2(padded.float().clamp_min(1e-4) / 448))
        expected = encode_e4m3(padded.float() * torch.exp2(-padded_exponent))
        expected = expected.reshape(count, 7, 1).expand(count, 7, 64)
        payload = pages[:, : 32 * 576].reshape(-1, 576)[:count, :448]
        assert torch.equal(payload, expected.reshape(count, 448))
