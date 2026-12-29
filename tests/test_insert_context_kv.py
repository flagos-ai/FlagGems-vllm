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

"""Four-argument DeepSeek V4 insertion, with an independent CPU oracle.

The quadrant oracle uses the math of the three fused-operator references,
without importing their tests, a candidate kernel, vLLM, or the perf baseline.
Those rotations remain byte-exact. The separate general-rotation regression
uses the shared CPU reference and vLLM's written V4 BF16-tail ULP policy.
"""

import math
from types import SimpleNamespace

import flag_gems
import pytest
import torch

import flaggems_vllm
from flaggems_vllm.utils.device_info import get_device_capability

HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
TOKEN_DATA_BYTES = 576
FORMATS = ("bf16", "fp8", "v4")
LEAVES = {
    "bf16": "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
    "fp8": "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
    "v4": "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2",
}


def _require_full_fp8_support(cache_format):
    if cache_format != "fp8" or flaggems_vllm.vendor_name != "nvidia":
        return
    major, minor = get_device_capability()
    if (major, minor) < (8, 9):
        pytest.skip(
            "The NVIDIA full-cache FP8 fused operator requires SM89+ for "
            f"fp8e4nv conversion; this device is SM{major}{minor}"
        )


def _cache_view(backing, case):
    raw = backing.as_strided(
        (case.pages, case.page_bytes), (case.page_stride, 1), case.offset
    )
    if case.cache_format == "v4":
        if case.page_layout == "model":
            return raw.view(case.pages, case.block_size, 584)
        return raw
    dtype = torch.bfloat16 if case.cache_format == "bf16" else torch.float8_e4m3fn
    cache = raw.view(dtype)
    if case.layout == "packed":
        return cache
    cache = cache.view(case.pages, case.block_size, HEAD_DIM)
    return cache.unsqueeze(2) if case.layout == "singleton" else cache


def _make_case(
    cache_format, tokens, block_size, heads, mode, layout="full", page_layout="guarded"
):
    pages = 3
    if cache_format == "v4":
        if page_layout == "model":
            page_bytes = block_size * 584
        else:
            # The page's logical record area is padded to a multiple of 576 bytes.
            page_bytes = math.ceil(block_size * 584 / 576) * 576
    else:
        page_bytes = block_size * HEAD_DIM * (2 if cache_format == "bf16" else 1)
    if page_layout == "model":
        alignment = 576 if cache_format == "v4" else 512
        page_stride = math.ceil(page_bytes / alignment) * alignment
    else:
        page_stride = page_bytes + 64
    offset = 32
    size = offset + pages * page_stride + 32
    backing = (torch.arange(size, dtype=torch.int64) % 251 + 1).to(torch.uint8)
    elements = torch.arange(tokens * HEAD_DIM).reshape(tokens, HEAD_DIM)
    kv = ((elements % 127 + 1) * 0.125 * (1 - 2 * (elements % 2))).bfloat16()
    if tokens:
        # Zero group, UE8M0 power boundary and just above it; finite saturation
        # and halfway E4M3 values also pass through the full-cache FP8 branch.
        kv[:, :64] = 0
        kv[:, 64] = 448
        kv[:, 128] = 450
        kv[:, 192:196] = torch.tensor([1.0625, 1.1875, -1.0625, -1.1875])
    positions = (torch.arange(tokens, dtype=torch.int64) * 3 + 1) % 8
    phase = (torch.arange(8)[:, None] + torch.arange(32)[None, :]) % 4
    cos = torch.tensor([1.0, 0.0, -1.0, 0.0])[phase]
    sin = torch.tensor([0.0, 1.0, 0.0, -1.0])[phase]
    table = torch.cat((cos, sin), dim=-1)
    if mode == "none":
        slots = torch.empty(0, dtype=torch.int64)
    elif mode == "negative":
        slots = -torch.arange(1, tokens + 1, dtype=torch.int64)
    elif mode == "single":
        slots = torch.tensor([block_size - 1], dtype=torch.int64)
    elif mode == "empty":
        slots = torch.empty(0, dtype=torch.int64)
    else:
        count = tokens - 2 if mode == "sparse" else tokens
        # 5 is coprime to 3*16 and 3*64: all nonnegative slots are unique.
        slots = (torch.arange(count, dtype=torch.int64) * 5 + block_size - 1) % (
            pages * block_size
        )
        slots[1::4] = -1
    return SimpleNamespace(
        cache_format=cache_format,
        pages=pages,
        page_bytes=page_bytes,
        page_stride=page_stride,
        offset=offset,
        block_size=block_size,
        heads=heads,
        layout=layout,
        page_layout=page_layout,
        backing=backing,
        kv=kv,
        positions=positions,
        slots=slots,
        table=table,
        kv_scale=torch.tensor([0.7], dtype=torch.float32),
        q_scale_inv=torch.tensor([1.3], dtype=torch.float32),
    )


def _to_device(case, device):
    actual = SimpleNamespace(**vars(case))
    for name in (
        "backing",
        "kv",
        "positions",
        "slots",
        "table",
        "kv_scale",
        "q_scale_inv",
    ):
        setattr(actual, name, getattr(case, name).to(device).clone())
    actual.cache = _cache_view(actual.backing, actual)
    actual.attn = SimpleNamespace(
        swa_cache_layer=SimpleNamespace(
            kv_cache=actual.cache, block_size=actual.block_size
        ),
        rotary_emb=SimpleNamespace(cos_sin_cache=actual.table),
        n_local_heads=actual.heads,
        head_dim=HEAD_DIM,
        padded_heads=64,
        eps=1e-6,
        _flashinfer_fp8_kv_scale=actual.kv_scale,
        _flashinfer_fp8_q_scale_inv=actual.q_scale_inv,
    )
    return actual


def _reference(case, initial=None):
    """Compute full byte storage on CPU, independently of the public wrapper."""
    expected = case.backing.clone() if initial is None else initial.clone()
    assert expected.device.type == "cpu" and case.kv.device.type == "cpu"
    for token, slot in enumerate(case.slots.tolist()):
        if slot < 0:
            continue
        row = case.kv[token].float().clone()
        cosine, sine = case.table[case.positions[token]].chunk(2)
        even, odd = row[NOPE_DIM::2].clone(), row[NOPE_DIM + 1 :: 2].clone()
        row[NOPE_DIM::2] = even * cosine - odd * sine
        row[NOPE_DIM + 1 :: 2] = even * sine + odd * cosine
        page, within = divmod(slot, case.block_size)
        base = case.offset + page * case.page_stride
        if case.cache_format == "bf16":
            start = base + within * HEAD_DIM * 2
            expected[start : start + HEAD_DIM * 2] = row.bfloat16().view(torch.uint8)
        elif case.cache_format == "fp8":
            # FP32 reciprocal followed by multiplication, not float64 division.
            scaled = (row * case.kv_scale.reciprocal()).clamp(-448.0, 448.0)
            start = base + within * HEAD_DIM
            expected[start : start + HEAD_DIM] = scaled.to(torch.float8_e4m3fn).view(
                torch.uint8
            )
        else:
            start = base + within * TOKEN_DATA_BYTES
            scales = base + case.block_size * TOKEN_DATA_BYTES + within * 8
            for group in range(7):
                values = row[group * 64 : (group + 1) * 64]
                maximum = max(values.abs().max().item(), 1e-4)
                exponent = math.ceil(math.log2(maximum / 448.0))
                scale = math.ldexp(1.0, exponent)
                encoded = (values / scale).clamp(-448.0, 448.0)
                expected[start + group * 64 : start + (group + 1) * 64] = encoded.to(
                    torch.float8_e4m3fn
                ).view(torch.uint8)
                expected[scales + group] = exponent + 127
            expected[start + NOPE_DIM : start + TOKEN_DATA_BYTES] = (
                row[NOPE_DIM:].bfloat16().view(torch.uint8)
            )
            expected[scales + 7] = 0
    return expected


def _bytes(tensor):
    # Ascend ViewCopy cannot transfer a strided FP8 cache. Preserve its raw bits.
    if tensor.dtype == torch.float8_e4m3fn:
        tensor = tensor.view(torch.uint8)
    return tensor.detach().cpu().contiguous().view(torch.uint8).clone()


def _run_and_check(actual, expected, *, op=None):
    inputs = {
        name: _bytes(getattr(actual, name))
        for name in ("kv", "positions", "slots", "table", "kv_scale", "q_scale_inv")
    }
    cache = actual.attn.swa_cache_layer.kv_cache
    alias = cache.view_as(cache)
    pointer = cache.data_ptr()
    storage_pointer = cache.untyped_storage().data_ptr()
    layout = (cache.shape, cache.stride(), cache.storage_offset())
    dtype = cache.dtype
    if op is None:
        op = flaggems_vllm.insert_context_kv
    result = op(actual.attn, actual.kv, actual.positions, actual.slots)
    assert result is None
    assert actual.attn.swa_cache_layer.kv_cache is cache
    assert cache.data_ptr() == pointer
    assert cache.untyped_storage().data_ptr() == storage_pointer
    assert (cache.shape, cache.stride(), cache.storage_offset()) == layout
    assert cache.dtype == dtype
    torch.testing.assert_close(actual.backing.cpu(), expected, rtol=0, atol=0)
    assert torch.equal(_bytes(alias), _bytes(_cache_view(expected, actual)))
    for name, before in inputs.items():
        assert torch.equal(_bytes(getattr(actual, name)), before), name


@pytest.mark.parametrize("cache_format", FORMATS)
@pytest.mark.parametrize(
    "tokens,block_size,heads,mode,layout",
    [
        pytest.param(1, 64, 8, "single", "full", id="single"),
        pytest.param(17, 16, 64, "sparse", "singleton", id="sparse-repeat"),
        pytest.param(65, 64, 8, "cross", "packed", id="cross-page"),
        pytest.param(3, 16, 8, "none", "full", id="no-insert-slots"),
        pytest.param(17, 16, 8, "negative", "full", id="all-negative-slots"),
    ],
)
@pytest.mark.insert_context_kv
def test_insert_context_kv_full_backing(
    cache_format, tokens, block_size, heads, mode, layout
):
    _require_full_fp8_support(cache_format)
    case = _make_case(cache_format, tokens, block_size, heads, mode, layout)
    expected = _reference(case)
    actual = _to_device(case, flaggems_vllm.device)
    _run_and_check(actual, expected)
    if mode == "sparse":
        # A new batch overwrites some old slots. The second expectation starts
        # from the first CPU result, never from the candidate's output.
        second = SimpleNamespace(**vars(case))
        second.kv = -case.kv
        second.positions = (case.positions + 1) % case.table.shape[0]
        second.slots = case.slots.flip(0).clone()
        expected = _reference(second, expected)
        actual.kv = second.kv.to(flaggems_vllm.device)
        actual.positions = second.positions.to(flaggems_vllm.device)
        actual.slots = second.slots.to(flaggems_vllm.device)
        _run_and_check(actual, expected)


@pytest.mark.parametrize("cache_format", FORMATS)
@pytest.mark.parametrize("block_size", (64, 256))
@pytest.mark.insert_context_kv
def test_insert_context_kv_model_layout(cache_format, block_size):
    _require_full_fp8_support(cache_format)
    # vLLM 6a80b746 sparse_swa.py uses alignment 576 for V4, 512 otherwise.
    # The V4 logical view excludes the allocator's per-page alignment padding.
    case = _make_case(
        cache_format, block_size + 1, block_size, 8, "cross", page_layout="model"
    )
    expected = _reference(case)
    actual = _to_device(case, flaggems_vllm.device)
    record_bytes = (
        584 if cache_format == "v4" else HEAD_DIM * (2 if cache_format == "bf16" else 1)
    )
    assert case.page_bytes == block_size * record_bytes
    assert actual.cache.shape == (
        case.pages,
        block_size,
        584 if cache_format == "v4" else HEAD_DIM,
    )
    assert actual.cache.stride(0) * actual.cache.element_size() == case.page_stride
    assert (case.slots < 0).any()
    assert (case.slots >= block_size).any()
    _run_and_check(actual, expected)

    # Replay overwrites earlier slots from the oracle's prior state, preserving
    # padding/guard bytes and checking every pre-existing cache alias again.
    second = SimpleNamespace(**vars(case))
    second.kv = -case.kv
    second.positions = (case.positions + 1) % case.table.shape[0]
    second.slots = case.slots.flip(0).clone()
    expected = _reference(second, expected)
    actual.kv = second.kv.to(flaggems_vllm.device)
    actual.positions = second.positions.to(flaggems_vllm.device)
    actual.slots = second.slots.to(flaggems_vllm.device)
    _run_and_check(actual, expected)


@pytest.mark.parametrize("cache_format", FORMATS)
@pytest.mark.insert_context_kv
def test_insert_context_kv_empty_is_noop(cache_format, monkeypatch):
    case = _make_case(cache_format, 0, 16, 8, "empty")
    actual = _to_device(case, "cpu")

    def unexpected(*args, **kwargs):
        pytest.fail("empty input must not allocate queries or invoke a fused operator")

    monkeypatch.setattr(flag_gems, "zeros", unexpected)
    for name in LEAVES.values():
        monkeypatch.setattr(flaggems_vllm, name, unexpected)
    _run_and_check(actual, case.backing)


@pytest.mark.parametrize("cache_format", FORMATS)
@pytest.mark.parametrize(
    "vendor", ("nvidia", "mthreads", "hygon", "metax", "thead", "ascend")
)
@pytest.mark.insert_context_kv
def test_insert_context_kv_public_dispatch(cache_format, vendor, monkeypatch):
    actual = _to_device(_make_case(cache_format, 3, 16, 8, "none"), "cpu")
    calls = []
    expected_dtype = actual.cache.dtype
    if cache_format == "fp8" and vendor in {"hygon", "metax", "thead", "ascend"}:
        expected_dtype = torch.uint8

    def zeros(*args, **kwargs):
        pytest.fail("KV insertion must not zero-fill discarded queries")

    def unexpected(*args, **kwargs):
        pytest.fail("called a fused operator for the wrong cache format")

    def leaf(*args, **kwargs):
        calls.append(args)
        assert not kwargs
        q, kv = args[:2]
        assert q.shape == (3, 0, HEAD_DIM)
        assert q.dtype == actual.kv.dtype and q.device == actual.kv.device
        assert q.untyped_storage().nbytes() == 0
        assert kv is actual.kv
        if cache_format == "fp8":
            q_fp8 = args[2]
            assert q_fp8.shape == q.shape and q_fp8.device == q.device
            assert q_fp8.dtype == expected_dtype
            assert q_fp8.untyped_storage().nbytes() == 0
            cache, slots, positions, table = args[3:7]
            assert args[7] is actual.kv_scale
            assert args[8] is actual.q_scale_inv
            assert args[9:] == (actual.attn.eps, actual.block_size)
        else:
            cache, slots, positions, table = args[2:6]
            tail = (actual.attn.eps, actual.block_size)
            if cache_format == "v4":
                tail = (0,) + tail
            assert args[6:] == tail
        assert slots is actual.slots and positions is actual.positions
        assert table is actual.table
        assert cache.data_ptr() == actual.cache.data_ptr()
        assert cache.untyped_storage().data_ptr() == actual.backing.data_ptr()
        assert cache.dtype == expected_dtype
        expected_shape = (
            (actual.pages, actual.page_bytes)
            if cache_format == "v4"
            else (actual.pages, actual.block_size, HEAD_DIM)
        )
        assert cache.shape == expected_shape
        assert cache.stride(0) * cache.element_size() == actual.page_stride
        # The wrapper must discard even a nonempty return from quant_insert_v2.
        return torch.ones((3, actual.attn.padded_heads, HEAD_DIM))

    monkeypatch.setattr(flag_gems, "zeros", zeros)
    monkeypatch.setattr(flaggems_vllm, "vendor_name", vendor)
    for name in LEAVES.values():
        monkeypatch.setattr(flaggems_vllm, name, unexpected)
    monkeypatch.setattr(flaggems_vllm, LEAVES[cache_format], leaf)
    # This CPU-only wiring test checks the generic wrapper for a simulated vendor.
    # Device cases above exercise the public, backend-dispatched entry.
    _run_and_check(
        actual, actual.backing.clone(), op=flaggems_vllm.ops.insert_context_kv
    )
    assert len(calls) == 1


@pytest.mark.insert_context_kv
def test_insert_context_kv_quantization_boundaries():
    case = _make_case("v4", 1, 64, 8, "single")
    expected = _reference(case)
    scales = case.offset + 64 * TOKEN_DATA_BYTES + 63 * 8
    assert expected[scales : scales + 3].tolist() == [105, 127, 128]
    assert expected[scales + 7].item() == 0
    _run_and_check(_to_device(case, flaggems_vllm.device), expected)


@pytest.mark.insert_context_kv
def test_insert_context_kv_rejects_unsupported_cache_dtype(monkeypatch):
    actual = _to_device(_make_case("bf16", 1, 16, 8, "single"), "cpu")
    actual.attn.swa_cache_layer.kv_cache = torch.empty(
        (3, 16, HEAD_DIM), dtype=torch.float32
    )

    def unexpected(*args, **kwargs):
        pytest.fail("unsupported cache dtype must fail before allocating queries")

    monkeypatch.setattr(flag_gems, "zeros", unexpected)
    with pytest.raises(NotImplementedError, match="BF16"):
        flaggems_vllm.insert_context_kv(
            actual.attn, actual.kv, actual.positions, actual.slots
        )


@pytest.mark.insert_context_kv
def test_insert_context_kv_v4_general_rotation():
    from baseline import insert_context_kv as workload

    args, kwargs = workload.build_inputs(
        {"format": "v4", "tokens": 1024, "block_size": 256},
        torch.bfloat16,
        flaggems_vllm.device,
        qualify_native=False,
    )
    attn, kv, positions, slots = args
    # Freeze three saved rounding-boundary inputs across Torch RNG versions.
    # Each tuple is token, position, odd KV dimension, even/odd/cos/sin FP32 bits.
    boundaries = (
        (176, 903, 483, 0x3F260000, 0xBEB00000, 0x3F621315, 0x3EF03816),
        (300, 899, 475, 0xBF1C0000, 0xBF020000, 0xBF4842AA, 0x3F1F7932),
        (297, 848, 505, 0x3F220000, 0xBE320000, 0x3F76D9BA, 0x3E87A8AD),
    )
    kv_cpu, table_cpu = kv.cpu().clone(), attn.rotary_emb.cos_sin_cache.cpu().clone()
    for token, position, dimension, *bits in boundaries:
        assert positions[token].item() == position
        values = (
            torch.tensor(bits, dtype=torch.int64).to(torch.int32).view(torch.float32)
        )
        kv_cpu[token, dimension - 1 : dimension + 1] = values[:2].bfloat16()
        pair = (dimension - NOPE_DIM) // 2
        table_cpu[position, pair] = values[2]
        table_cpu[position, pair + ROPE_DIM // 2] = values[3]
    kv.copy_(kv_cpu)
    attn.rotary_emb.cos_sin_cache.copy_(table_cpu)

    expected = workload.cpu_insert_context_kv(*args, **kwargs)
    cache = attn.swa_cache_layer.kv_cache
    alias = cache.view_as(cache)
    identity = (
        cache.dtype,
        cache.shape,
        cache.stride(),
        cache.storage_offset(),
        cache.data_ptr(),
        cache.untyped_storage().data_ptr(),
    )
    readonly_tensors = (kv, positions, slots, attn.rotary_emb.cos_sin_cache)
    readonly = tuple(_bytes(x) for x in readonly_tensors)
    assert flaggems_vllm.insert_context_kv(*args) is None
    assert attn.swa_cache_layer.kv_cache is cache
    assert identity == (
        cache.dtype,
        cache.shape,
        cache.stride(),
        cache.storage_offset(),
        cache.data_ptr(),
        cache.untyped_storage().data_ptr(),
    )
    workload.assert_cache_matches(attn, slots, kwargs["cache_backing"], expected)
    assert torch.equal(_bytes(alias), _bytes(cache))
    for tensor, initial in zip(readonly_tensors, readonly):
        assert torch.equal(_bytes(tensor), initial)


def _cache_match_policy_case():
    backing = torch.full((2, 64 * 584), 0x5A, dtype=torch.uint8)
    attn = SimpleNamespace(
        swa_cache_layer=SimpleNamespace(kv_cache=backing, block_size=64)
    )
    # Include a repeated written slot and a negative slot in the validation mask.
    return attn, torch.tensor([1, -1, 1]), backing


def _set_policy_bf16(backing, bits):
    offset = TOKEN_DATA_BYTES + NOPE_DIM
    backing[0, offset : offset + 2] = torch.tensor(
        [bits & 0xFF, bits >> 8], dtype=torch.uint8
    )


@pytest.mark.parametrize(
    "actual_bits,expected_bits",
    [(0x3A2E, 0x3A2F), (0x3C90, 0x3C91), (0x3862, 0x3861), (0x8000, 0x0000)],
)
@pytest.mark.insert_context_kv
def test_insert_context_kv_cache_policy_accepts_written_one_ulp(
    actual_bits, expected_bits
):
    from baseline import insert_context_kv as workload

    attn, slots, expected = _cache_match_policy_case()
    actual = expected.clone()
    _set_policy_bf16(actual, actual_bits)
    _set_policy_bf16(expected, expected_bits)
    workload.assert_cache_matches(attn, slots, actual, expected)


@pytest.mark.parametrize(
    "actual_bits,expected_bits",
    [(0x3F82, 0x3F80), (0x7F80, 0x7F7F), (0x7FC0, 0x7F80), (0x7FC1, 0x7FC0)],
    ids=("two-ulp", "maxfinite-to-inf", "inf-to-nan", "nan-payload"),
)
@pytest.mark.insert_context_kv
def test_insert_context_kv_cache_policy_rejects_written_error(
    actual_bits, expected_bits
):
    from baseline import insert_context_kv as workload

    attn, slots, expected = _cache_match_policy_case()
    actual = expected.clone()
    _set_policy_bf16(actual, actual_bits)
    _set_policy_bf16(expected, expected_bits)
    with pytest.raises(AssertionError):
        workload.assert_cache_matches(attn, slots, actual, expected)


@pytest.mark.parametrize(
    "region,offset",
    (
        ("unwritten-rope-tail", NOPE_DIM),
        ("written-fp8-code", TOKEN_DATA_BYTES),
        ("written-scale", 64 * TOKEN_DATA_BYTES + 8),
        ("scale-padding-byte", 64 * TOKEN_DATA_BYTES + 8 + 7),
        ("all-negative-slots", TOKEN_DATA_BYTES + NOPE_DIM),
    ),
    ids=lambda value: value if isinstance(value, str) else None,
)
@pytest.mark.insert_context_kv
def test_insert_context_kv_cache_policy_rejects_other_changed_byte(region, offset):
    from baseline import insert_context_kv as workload

    attn, slots, expected = _cache_match_policy_case()
    if region == "all-negative-slots":
        slots.fill_(-1)
    actual = expected.clone()
    actual[0, offset] ^= 1
    with pytest.raises(AssertionError):
        workload.assert_cache_matches(attn, slots, actual, expected)
