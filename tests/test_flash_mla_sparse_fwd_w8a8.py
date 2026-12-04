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
import importlib.util
import math
import os
import random
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import pytest
import torch

import flaggems_vllm
from tests.test_flash_mla_with_kvcache_w8a8 import SUPPORTED as HAS_CUDA_FP8_MLA
from tests.test_flash_mla_with_kvcache_w8a8 import quantize_dense_fp8

from . import conftest as cfg
from .accuracy_utils import gems_assert_close, gems_assert_equal, to_cpu, to_reference

MTHREADS_FP8_MLA = flaggems_vllm.vendor_name == "mthreads" and (
    "flash_mla_sparse_fwd_w8a8"
    in dict(flaggems_vllm.runtime.backend.get_customized_ops())
)
HAS_FP8_MLA = HAS_CUDA_FP8_MLA or MTHREADS_FP8_MLA

if MTHREADS_FP8_MLA:
    from flaggems_vllm.runtime.backend._mthreads.ops.flash_mla_sparse_fwd_w8a8 import (
        prepare_flash_mla_sparse_fwd_w8a8,
    )
else:
    prepare_flash_mla_sparse_fwd_w8a8 = None


PAGE_TOKENS = 64
NOPE = 448
ROPE = 64
GROUP = 64
SCALE_BYTES = 8
DATA_BYTES = NOPE + ROPE * 2
TOKEN_BYTES = DATA_BYTES + SCALE_BYTES
PAGE_PAYLOAD = PAGE_TOKENS * TOKEN_BYTES
PAGE_STRIDE = ((PAGE_PAYLOAD + DATA_BYTES - 1) // DATA_BYTES) * DATA_BYTES


def pack_v4_cache(kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return native packed pages and the corresponding BF16 reference KV."""
    tokens = kv.shape[0]
    assert tokens > 0 and kv.shape == (tokens, 1, NOPE + ROPE)
    assert kv.dtype == torch.bfloat16

    pages = (tokens + PAGE_TOKENS - 1) // PAGE_TOKENS
    padded = torch.zeros(
        (pages * PAGE_TOKENS, NOPE + ROPE), dtype=kv.dtype, device=kv.device
    )
    padded[:tokens].copy_(kv[:, 0])
    padded = padded.view(pages, PAGE_TOKENS, NOPE + ROPE)
    groups = (
        padded[..., :NOPE].float().reshape(pages, PAGE_TOKENS, NOPE // GROUP, GROUP)
    )
    exponent = (groups.abs().amax(-1) / 448.0).clamp_min(1.0e-4).log2().ceil()
    scales = torch.exp2(exponent)
    fp8 = (groups / scales[..., None]).to(torch.float8_e4m3fn)

    page_bytes = torch.zeros((pages, PAGE_STRIDE), dtype=torch.uint8, device=kv.device)
    data_end = PAGE_TOKENS * DATA_BYTES
    payload = page_bytes[:, :data_end].view(pages, PAGE_TOKENS, DATA_BYTES)
    payload[..., :NOPE] = fp8.view(torch.uint8).reshape(pages, PAGE_TOKENS, NOPE)
    payload[..., NOPE:] = padded[..., NOPE:].contiguous().view(torch.uint8)
    scale = page_bytes[:, data_end:PAGE_PAYLOAD].view(pages, PAGE_TOKENS, SCALE_BYTES)
    scale[..., : NOPE // GROUP] = (exponent + 127).to(torch.uint8)

    reference = padded.clone()
    reference[..., :NOPE] = (fp8.float() * scales[..., None]).reshape(
        pages, PAGE_TOKENS, NOPE
    )
    packed = page_bytes[:, :PAGE_PAYLOAD].view(pages, PAGE_TOKENS, 1, TOKEN_BYTES)
    return packed, reference.view(-1, 1, NOPE + ROPE)[:tokens]


def quantize_v4_query(q: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Prepare the native V4 448 FP8 Q and 64 BF16 RoPE."""
    batch, heads, width = q.shape
    assert width == NOPE + ROPE and q.dtype == torch.bfloat16
    blocks = q[..., :NOPE].float().reshape(batch, heads, NOPE // GROUP, GROUP)
    exponent = (blocks.abs().amax(-1) / 448.0).clamp_min(1.0e-4).log2().ceil()
    scales = torch.exp2(exponent)
    fp8 = (blocks / scales[..., None]).to(torch.float8_e4m3fn)
    rope = q[..., NOPE:].contiguous()
    reference = q.clone()
    reference[..., :NOPE] = (fp8.float() * scales[..., None]).reshape(
        batch, heads, NOPE
    )
    return fp8.reshape(batch, heads, NOPE), rope, scales, reference


def native_v4_inputs(inputs):
    query, kv, indices, scale, value_dim, sink, length = inputs
    if sink is not None or length is not None:
        raise ValueError("Native V4 benchmark requires fixed top-k without sinks")
    fp8, rope, scales, query_reference = quantize_v4_query(query)
    cache, kv_reference = pack_v4_cache(kv)
    baseline = query_reference, kv_reference, indices, scale, value_dim, sink, length
    packed = (
        fp8[:, None],
        rope[:, None],
        cache,
        None,
        scales[:, None],
        None,
        indices,
        scale,
    )
    return baseline, packed


@lru_cache(maxsize=1)
def flashmla_reference() -> ModuleType:
    """Load the explicitly selected, unmodified vLLM CUDA reference for tests only."""
    reference_path = os.environ.get("FLAGGEMS_FLASHMLA_REFERENCE_PATH")
    if reference_path:
        # Initialize Torch shared libraries before loading the CUDA extension.
        importlib.import_module("torch")
        source = Path(reference_path).resolve()
        package_root = source.parents[2]
        parent = sys.modules.get("vllm")
        if parent is None:
            # The approved CUDA source only imports its extension; do not initialize serving.
            parent = ModuleType("vllm")
            parent.__path__ = [str(package_root)]
            sys.modules["vllm"] = parent
            created_parent = True
        else:
            created_parent = False

        for module_name in ("_flashmla_C", "_flashmla_extension_C"):
            qualified = f"vllm.{module_name}"
            if qualified in sys.modules:
                continue
            candidates = sorted(package_root.glob(f"{module_name}*.so"))
            if not candidates:
                raise RuntimeError(
                    f"missing CUDA reference extension: {package_root}/{module_name}"
                )
            spec = importlib.util.spec_from_file_location(qualified, candidates[0])
            module = importlib.util.module_from_spec(spec)
            sys.modules[qualified] = module
            spec.loader.exec_module(module)
        name = "flaggems_vllm_test_flashmla_reference"
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        if created_parent:
            del sys.modules["vllm"]
        return module
    try:
        module = importlib.import_module("vllm.v1.attention.ops.flashmla")
    except ImportError as error:
        raise RuntimeError(
            "vLLM CUDA SparseMLA reference is unavailable; set "
            "FLAGGEMS_FLASHMLA_REFERENCE_PATH to its unmodified CUDA interface"
        ) from error
    supported, reason = module.is_flashmla_sparse_supported()
    if not supported:
        raise RuntimeError(
            f"vLLM SparseMLA reference unavailable: {reason}. "
            "Set FLAGGEMS_FLASHMLA_REFERENCE_PATH to the approved CUDA reference "
            "interface; required benchmarks must not be skipped."
        )
    return module


def make_sparse_inputs(shape, dtype=torch.bfloat16):
    s_q, h_q, d_qk, s_kv, h_kv, topk, d_v = shape[:7]
    sink, length, seed = shape[7:] if len(shape) == 10 else (False, False, 0)
    random.seed(seed)
    torch.manual_seed(seed)
    device = flaggems_vllm.device
    q = torch.randn((s_q, h_q, d_qk), dtype=dtype, device=device) / 10
    q = (q + (random.random() - 0.5) / 10).clamp_(-10, 10)
    kv = torch.randn((s_kv, h_kv, d_qk), dtype=dtype, device=device) / 10
    kv = (kv + (random.random() - 0.5) / 10).clamp_(-10, 10)

    # Coprime strides select unique tokens without allocating an SQ-by-SKV matrix.
    positions = torch.arange(min(s_kv, topk), dtype=torch.int64)
    indices = torch.full((s_q, topk), -1, dtype=torch.int32)
    for row in range(s_q if s_kv else 0):
        offset = random.randrange(s_kv)
        step = random.randrange(1, s_kv) if s_kv > 1 else 1
        while math.gcd(step, s_kv) != 1:
            step = step + 1 if step + 1 < s_kv else 1
        indices[row, : positions.numel()] = (offset + step * positions) % s_kv
    indices = indices[:, None].to(device)

    attn_sink = None
    if sink:
        attn_sink = torch.randn((h_q,), dtype=torch.float32, device=device)
        mask = torch.randn((h_q,), dtype=torch.float32, device=device)
        attn_sink[mask < -0.5] = -torch.inf
        attn_sink[mask > 0.5] = torch.inf
    else:
        pass
    topk_length = (
        torch.randint(
            0, max(topk + 1, 64), (s_q,), dtype=torch.int32, device=device
        ).clamp_max(topk)
        if length
        else None
    )
    return q, kv, indices, 0.5, d_v, attn_sink, topk_length


def _pack_sparse_qkv(q, kv, *, power_of_two=False):
    pages = math.ceil(kv.shape[0] / 64)
    if kv.shape[0] % 64:
        cache = kv.new_zeros((pages * 64, *kv.shape[1:]))
        cache[: kv.shape[0]].copy_(kv)
        kv = cache
    q_nope, q_rope, q_scale, _ = quantize_dense_fp8(
        q[:, None], dequantize=False, power_of_two=power_of_two
    )
    k_nope, k_rope, k_scale, _ = quantize_dense_fp8(
        kv.view(pages, 64, *kv.shape[1:]), dequantize=False, power_of_two=power_of_two
    )
    return q_nope, q_rope, k_nope, k_rope, q_scale, k_scale


def quantize_sparse_fp8_fixture(
    q, kv, indices, sm_scale, value_dim, attn_sink=None, topk_length=None
):
    if value_dim != 512:
        raise ValueError("FP8 sparse MLA requires value_dim=512")
    return (
        *_pack_sparse_qkv(q, kv[:, 0]),
        torch.where((indices >= 0) & (indices < kv.shape[0]), indices, -1),
        sm_scale,
        attn_sink,
        topk_length,
    )


def assert_sparse_fixture_close(output, lse, reference, reference_lse):
    reference = to_reference(reference)
    reference_lse = to_reference(reference_lse)
    output = to_cpu(output, reference)
    lse = to_cpu(lse, reference_lse)
    relative = torch.linalg.vector_norm(
        output.float() - reference.float()
    ) / torch.linalg.vector_norm(reference.float()).clamp_min(1e-12)
    gems_assert_close(relative, torch.zeros_like(relative), torch.float32, atol=0.05)
    gems_assert_equal(torch.isposinf(lse), torch.isposinf(reference_lse))
    gems_assert_equal(torch.isneginf(lse), torch.isneginf(reference_lse))
    finite = torch.isfinite(reference_lse)
    scaled_error = (lse[finite].float() - reference_lse[finite].float()) / (
        0.025 + 0.002 * reference_lse[finite].float().abs()
    )
    gems_assert_close(
        scaled_error, torch.zeros_like(scaled_error), torch.float32, atol=1.0
    )


def dequantize_sparse_rows(content, rope, scale):
    values = content.float()
    if rope.shape[-1]:
        values = torch.cat((values, rope.float()), -1)
    return values * scale


def make_mthreads_sparse_inputs(batch, heads, topk, tokens, dtype, rope_dim, seed):
    shape = (batch, heads, 576, tokens, 1, topk, 512, False, False, seed)
    query, cache, indices, *_ = make_sparse_inputs(shape)
    width = 512 + rope_dim
    q, qr, kv, kr, qs, ks = _pack_sparse_qkv(
        query[..., :width], cache[..., :width], power_of_two=True
    )
    native_q = torch.empty(
        (*q.shape[:-1], width), dtype=torch.bfloat16, device=q.device
    )
    # Keep FP8 casts within the muDNN unary datacast launch limit.
    chunk = max(1, (1 << 23) // max(1, heads * 512))
    for first in range(0, batch, chunk):
        rows = slice(first, first + chunk)
        native_q[rows] = dequantize_sparse_rows(q[rows], qr[rows], qs[rows])
    return [q, qr.to(dtype), kv, kr.to(dtype), qs, ks, indices], native_q


def mthreads_sparse_reference(
    inputs,
    *,
    attn_sink=None,
    topk_length=None,
    softmax_scale=None,
    reference_device=None,
    chunk_rows=16,
):
    if reference_device is None:
        reference_device = "cpu" if cfg.TO_CPU else inputs[0].device
    q, qr, kv, kr, qs, ks, indices = (tensor.to(reference_device) for tensor in inputs)
    attn_sink = None if attn_sink is None else attn_sink.to(reference_device)
    topk_length = (
        None if topk_length is None else topk_length.to(reference_device).flatten()
    )
    batch, queries, heads, _ = q.shape
    dims = 512 + qr.shape[-1]
    rows = batch * queries
    q = q.view(rows, heads, 512)
    qr = qr.view(rows, heads, qr.shape[-1])
    qs = qs.view(rows, heads, 1)
    tokens = kv.shape[0] * 64
    kv = kv.view(tokens, 1, 512)
    kr = kr.view(tokens, 1, kr.shape[-1])
    ks = ks.view(tokens, 1, 1)
    # Invalid indices must contribute zero even when token zero contains NaNs.
    cache = torch.empty(
        (tokens + 1, 1, dims), dtype=torch.float32, device=reference_device
    )
    cache[tokens].zero_()
    # Keep FP8 casts bounded: large unary datacast launches fail in muDNN.
    for first in range(0, tokens, 16384):
        last = min(first + 16384, tokens)
        cache[first:last] = dequantize_sparse_rows(
            kv[first:last], kr[first:last], ks[first:last]
        )
    selected = indices.view(rows, indices.shape[-1])
    scale = dims**-0.5 if softmax_scale is None else softmax_scale
    output = torch.empty(
        (rows, heads, 512), dtype=torch.float32, device=reference_device
    )
    lse = torch.empty((rows, heads), dtype=torch.float32, device=reference_device)
    if topk_length is not None:
        positions = torch.arange(selected.shape[-1], device=reference_device)
    for begin in range(0, rows, chunk_rows):
        end = min(begin + chunk_rows, rows)
        query = dequantize_sparse_rows(q[begin:end], qr[begin:end], qs[begin:end])
        ids = selected[begin:end]
        valid = (ids >= 0) & (ids < tokens)
        if topk_length is not None:
            valid &= positions < topk_length[begin:end, None]
        keys = cache.index_select(0, ids.masked_fill(~valid, tokens).flatten()).view(
            end - begin, selected.shape[-1], dims
        )
        scores = (query @ keys.transpose(1, 2)) * scale
        scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
        empty = ~valid.any(dim=-1, keepdim=True)
        # muDNN logsumexp can produce NaN on rows filled with -inf.
        logsum = torch.logsumexp(scores.masked_fill(empty[..., None], 0.0), dim=-1)
        logsum = logsum.masked_fill(empty, -torch.inf)
        normalizer = logsum
        if attn_sink is not None:
            sink = attn_sink.expand_as(logsum)
            normalizer = torch.logsumexp(torch.stack((logsum, sink)), dim=0)
            normalizer = torch.where(torch.isneginf(sink), logsum, normalizer)
            normalizer = normalizer.masked_fill(torch.isposinf(sink), torch.inf)
        normalizer = normalizer.masked_fill(empty, torch.inf)
        output[begin:end] = torch.exp(scores - normalizer[..., None]) @ keys[..., :512]
        lse[begin:end] = logsum.masked_fill(empty, torch.inf)
    return output.view(batch, queries, heads, 512), lse.view(
        batch, queries, heads
    ).transpose(1, 2)


def assert_mthreads_sparse_accuracy(actual, expected, *, output_atol=4e-3):
    ref_output, ref_lse = expected
    output, lse = actual
    assert output.shape == ref_output.shape and lse.shape == ref_lse.shape
    # Compare every row while bounding casts and copies to the same small size.
    for first in range(0, output.shape[0], 16):
        last = min(first + 16, output.shape[0])
        value = output[first:last].to(ref_output.device)
        logsum = lse[first:last].to(ref_lse.device)
        reference_value = ref_output[first:last]
        reference_logsum = ref_lse[first:last]
        gems_assert_close(value, reference_value, output.dtype, atol=output_atol)
        gems_assert_close(logsum, reference_logsum, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not HAS_FP8_MLA, reason="Sparse FP8 MLA backend is unavailable")
@pytest.mark.parametrize(
    "shape",
    [
        (4, 64, 512, 95, 1, 128, 512, False, False, 0),
        (4, 128, 512, 592, 1, 256, 512, True, True, 1),
        (4, 64, 576, 95, 1, 128, 512, False, False, 2),
        (4, 128, 576, 1592, 1, 512, 512, True, True, 3),
        (62, 64, 512, 1521, 1, 512, 512, True, False, 4),
        (62, 128, 576, 98816, 1, 256, 512, False, True, 5),
        (547, 64, 512, 98816, 1, 8320, 512, False, False, 195),
    ],
)
def test_flash_mla_sparse_flashmla(shape):
    inputs = make_sparse_inputs(shape)
    inputs[2][0].fill_(-1)
    packed = quantize_sparse_fp8_fixture(*inputs)
    if MTHREADS_FP8_MLA:
        expected = mthreads_sparse_reference(
            packed[:7],
            softmax_scale=packed[7],
            attn_sink=packed[8],
            topk_length=packed[9],
        )
        assert_mthreads_sparse_accuracy(
            flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed), expected
        )
        return
    reference, _, reference_lse = flashmla_reference().flash_mla_sparse_fwd(*inputs)
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
    assert_sparse_fixture_close(output[:, 0], lse[:, :, 0], reference, reference_lse)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not MTHREADS_FP8_MLA, reason="Requires MThreads sparse FP8 MLA")
@pytest.mark.parametrize("tokens, topk", [(0, 128), (64, 0)])
def test_mthreads_empty_attention(tokens, topk):
    packed, _ = make_mthreads_sparse_inputs(
        4, 64, topk, tokens, torch.bfloat16, 0, seed=42
    )
    run, (output, lse) = prepare_flash_mla_sparse_fwd_w8a8(*packed)
    output.fill_(1)
    lse.zero_()
    expected = mthreads_sparse_reference(packed)
    assert_mthreads_sparse_accuracy(run(), expected)
    assert torch.all(output == 0)
    assert torch.all(torch.isposinf(lse))


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not MTHREADS_FP8_MLA, reason="Requires MThreads sparse FP8 MLA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mthreads_k128_prepared_row_update(dtype):
    packed, _ = make_mthreads_sparse_inputs(129, 64, 128, 4096, dtype, 0, seed=42)
    run, _ = prepare_flash_mla_sparse_fwd_w8a8(*packed)
    # One CTA can own both rejected and accepted queries in the same call.
    packed[6][0].fill_(-1)
    packed[4][1].mul_(256)
    expected = mthreads_sparse_reference(packed)
    assert_mthreads_sparse_accuracy(run(), expected, output_atol=2e-3)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not MTHREADS_FP8_MLA, reason="Requires MThreads sparse FP8 MLA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mthreads_v32_prepared_scale_update(dtype):
    packed, _ = make_mthreads_sparse_inputs(4, 64, 2048, 4096, dtype, 64, seed=42)
    packed[6][0].fill_(-1)
    run, actual = prepare_flash_mla_sparse_fwd_w8a8(*packed)
    expected = mthreads_sparse_reference(packed)
    assert_mthreads_sparse_accuracy(actual, expected, output_atol=2e-3)

    # A larger, non-power-of-two scale exercises the IEEE FP32 recomputation.
    packed[4][1::2].mul_(4.03125)
    packed[5].mul_(4.03125)
    expected = mthreads_sparse_reference(packed)
    assert_mthreads_sparse_accuracy(run(), expected, output_atol=2e-3)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not MTHREADS_FP8_MLA, reason="Requires MThreads sparse FP8 MLA")
@pytest.mark.parametrize("rows, first_row", ((64, 0), (132, 130), (193, 191), (512, 0)))
def test_mthreads_v32_prepared_rope_update(rows, first_row):
    packed, _ = make_mthreads_sparse_inputs(
        rows, 64, 2048, 4096, torch.bfloat16, 64, seed=42
    )
    empty_row, updated_row = first_row, first_row + 1
    packed[6][empty_row].fill_(-1)
    packed[6][updated_row, 0].masked_fill_(packed[6][updated_row, 0] == 0, -1)
    packed[6][updated_row, 0, 0] = 0
    run, _ = prepare_flash_mla_sparse_fwd_w8a8(*packed)
    affected_rows = slice(first_row, first_row + 2)
    reference_inputs = [
        tensor[affected_rows] if index in (0, 1, 4, 6) else tensor
        for index, tensor in enumerate(packed)
    ]

    # The shape and address are fixed, but the error check must read the
    # current selected key. Use the softmax reference for the two touched rows.
    packed[3].view(-1, 64)[0].copy_(packed[1][updated_row, 0, 0].sign() * 32768.0)
    expected = mthreads_sparse_reference(reference_inputs)
    output, lse = run()
    assert_mthreads_sparse_accuracy(
        (output[affected_rows], lse[affected_rows]), expected, output_atol=2e-3
    )


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not MTHREADS_FP8_MLA, reason="Requires MThreads sparse FP8 MLA")
@pytest.mark.parametrize(
    "rows, cache_component",
    (
        pytest.param(576, 2, id="content"),
        pytest.param(576, 3, id="rope"),
        pytest.param(576, 5, id="scale"),
        pytest.param(64, 2, id="split-content"),
        pytest.param(64, 3, id="split-rope"),
        pytest.param(64, 5, id="split-scale"),
    ),
)
def test_mthreads_v32_nan_in_unselected_sentinel(rows, cache_component):
    packed, _ = make_mthreads_sparse_inputs(
        rows, 64, 2048, 4096, torch.bfloat16, 64, seed=42
    )
    indices = packed[-1]
    indices.masked_fill_(indices == 0, 1)
    indices[0].fill_(-1)
    indices[1, 0, 0] = -1
    indices[2].remainder_(4095).add_(1)
    reference_inputs = [
        data[:3] if i in (0, 1, 4, 6) else data for i, data in enumerate(packed)
    ]
    run, _ = prepare_flash_mla_sparse_fwd_w8a8(*packed)

    # No query selects key zero. Invalid indices must not expose it to PV.
    if cache_component == 2:
        packed[2].view(torch.uint8).flatten()[0] = 0x7F
    else:
        packed[cache_component].flatten()[0] = float("nan")
    expected = mthreads_sparse_reference(reference_inputs)
    output, lse = run()
    assert_mthreads_sparse_accuracy((output[:3], lse[:3]), expected, output_atol=2e-3)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not HAS_CUDA_FP8_MLA, reason="FP8 MLA requires NVIDIA Hopper and TLE"
)
@pytest.mark.parametrize("unaligned", [(0, 1), (2, 3)], ids=["query", "cache"])
def test_v32_unaligned_rows(unaligned):
    inputs = make_sparse_inputs((32, 64, 576, 2048, 1, 128, 512, False, False, 13))
    packed = list(quantize_sparse_fp8_fixture(*inputs))
    for index in unaligned:
        tensor = packed[index]
        storage = tensor.new_empty((*tensor.shape[:-1], tensor.shape[-1] + 1))
        packed[index] = storage[..., 1:].copy_(tensor)
    ref, _, ref_lse = flashmla_reference().flash_mla_sparse_fwd(*inputs)
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
    assert_sparse_fixture_close(out[:, 0], lse[:, :, 0], ref, ref_lse)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not HAS_CUDA_FP8_MLA, reason="FP8 MLA requires NVIDIA Hopper and TLE"
)
@pytest.mark.parametrize(
    "shape",
    [
        (4, 64, 512, 256, 1, 128, 512, False, False, 10),
        (64, 64, 512, 512, 1, 128, 512, False, False, 11),
        (16, 64, 512, 1024, 1, 640, 512, False, False, 12),
        (64, 64, 512, 1024, 1, 640, 512, False, False, 13),
        (4, 64, 512, 9216, 1, 8320, 512, False, False, 14),
    ],
)
def test_flash_mla_sparse_native_v4(shape):
    inputs = make_sparse_inputs(shape)
    inputs[2][0].fill_(-1)
    baseline, packed = native_v4_inputs(inputs)
    reference, _, reference_lse = flashmla_reference().flash_mla_sparse_fwd(*baseline)
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
    for columns in (slice(None), slice(NOPE, None)):
        assert_sparse_fixture_close(
            output[:, 0, :, columns],
            lse[:, :, 0],
            reference[..., columns],
            reference_lse,
        )
