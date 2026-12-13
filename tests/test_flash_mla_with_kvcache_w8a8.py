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
import math

import pytest
import torch
import triton
import triton.language as tl

import flaggems_vllm
from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import HAS_TLE

from . import conftest as cfg
from .accuracy_utils import gems_assert_close, gems_assert_equal, to_reference

try:
    from vllm.third_party.flashmla.flash_mla_interface import (
        flash_mla_with_kvcache as cuda_flash_mla,
    )
    from vllm.third_party.flashmla.flash_mla_interface import (
        get_mla_metadata as cuda_get_mla_metadata,
    )

    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False

OUTPUT_ATOL = 2e-3
# Adaptive error-guarded P7 with unified 15-bit P15 repair (and unconditional
# dual-limb P15 in the pure-Triton fallback) keeps output error well within 0.15
# even on adversarial low-weight tails while keeping softmax LSE within 2e-4.
INT8_OUTPUT_ATOL = 0.15
SUPPORTED = (
    HAS_TLE and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
)


def quantize_dense_fp8(x, *, dequantize=True, power_of_two=False):
    scale = x[..., :512].float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448.0
    if power_of_two:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    nope = (x[..., :512].float() / scale).to(torch.float8_e4m3fn)
    rope = (x[..., 512:].float() / scale).to(torch.bfloat16)
    if dequantize:
        native = (torch.cat((nope.float(), rope.float()), -1) * scale).to(
            torch.bfloat16
        )
    else:
        native = None
    return nope, rope, scale, native


def torch_reference(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    *,
    softmax_scale=None,
    causal=False,
):
    batch, queries, _, dim = q.shape
    scale = dim**-0.5 if softmax_scale is None else softmax_scale
    cache = k_cache[block_table.long()].reshape(batch, -1, dim).float()
    tokens = torch.arange(cache.shape[1], device=q.device)
    valid = tokens[None, :] < cache_seqlens[:, None]
    cache = cache.masked_fill(~valid[:, :, None], 0)
    scores = torch.einsum("bqhd,bnd->bqhn", q.float(), cache) * scale
    allowed = valid[:, None, :]
    if causal:
        query_positions = (
            cache_seqlens[:, None]
            - queries
            + torch.arange(queries, device=q.device)[None, :]
        )
        allowed = allowed & (tokens[None, None, :] <= query_positions[:, :, None])
    else:
        pass
    scores = scores.masked_fill(~allowed[:, :, None, :], -torch.inf)
    probabilities = torch.where(allowed[:, :, None, :], scores.softmax(-1), 0)
    output = torch.einsum("bqhn,bnd->bqhd", probabilities, cache[..., :head_dim_v]).to(
        q.dtype
    )
    return output, torch.logsumexp(scores, -1).transpose(1, 2)


def vllm_reference(q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs):
    metadata, _ = cuda_get_mla_metadata()
    return cuda_flash_mla(
        q, k_cache, block_table, cache_seqlens, head_dim_v, metadata, **kwargs
    )


def assert_dense_fp8_close(actual, reference):
    reference = tuple(to_reference(tensor) for tensor in reference)
    if reference[0].device.type == "cpu":
        actual = tuple(tensor.cpu() for tensor in actual)
    else:
        pass
    gems_assert_close(actual[0], reference[0], torch.bfloat16, atol=OUTPUT_ATOL)
    gems_assert_close(actual[1], reference[1], torch.float32, atol=2e-4)


REFERENCES = (torch_reference, vllm_reference) if VLLM_AVAILABLE else (torch_reference,)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(not SUPPORTED, reason="FP8 MLA requires NVIDIA Hopper and TLE")
@pytest.mark.parametrize("reference", REFERENCES)
@pytest.mark.parametrize(
    "batch,seqlen,varlen",
    [
        (4, 128, False),
        (4, 256, True),
        (2, 33280, False),
        (8, 33280, False),
        (16, 8192, False),
    ],
)
@pytest.mark.parametrize("seq_q", (1, 2))
@pytest.mark.parametrize("h_q", (16, 32, 64, 128))
def test_dense_decode(reference, seq_q, h_q, batch, seqlen, varlen):
    head_dim_v, page_block_size = 512, 64
    torch.manual_seed(45)
    q = torch.randn(
        batch, seq_q, h_q, 576, dtype=torch.bfloat16, device=flaggems_vllm.device
    )
    max_pages_per_seq = math.ceil(seqlen / page_block_size) + 4
    total_pages = batch * max_pages_per_seq
    cache = (
        torch.randn(
            total_pages,
            page_block_size,
            1,
            576,
            dtype=torch.bfloat16,
            device=flaggems_vllm.device,
        )
        * 0.1
    )
    table = torch.arange(
        total_pages, dtype=torch.int32, device=flaggems_vllm.device
    ).view(batch, max_pages_per_seq)
    host_lengths = [seqlen] * batch
    if varlen:
        host_lengths[0] = seqlen // 2
        host_lengths[-1] = seqlen + page_block_size
    else:
        pass
    lengths = torch.tensor(host_lengths, dtype=torch.int32, device=flaggems_vllm.device)
    q_nope, q_rope, q_scale, native_q = quantize_dense_fp8(q)
    k_nope, k_rope, k_scale, native_cache = quantize_dense_fp8(cache)
    actual = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q_nope,
        q_rope,
        k_nope,
        k_rope,
        q_scale,
        k_scale,
        table,
        lengths,
        head_dim_v,
        causal=True,
    )
    expected = reference(
        native_q, native_cache, table, lengths, head_dim_v, causal=True
    )
    assert_dense_fp8_close(actual, expected)


def quantize_mla_content(tensor, *, power_of_two=False):
    scale = (
        tensor[..., :512].float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
    )
    if power_of_two:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    content = (
        (tensor[..., :512].float() / scale).round().clamp(-127, 127).to(torch.int8)
    )
    rope = (tensor[..., 512:].float() / scale).to(tensor.dtype)
    return content, rope, scale


def make_dense_int8_inputs(
    batch,
    heads,
    length,
    dtype=torch.bfloat16,
    *,
    ragged=False,
    strided=False,
    magnitude=0.3,
    extra_pages=0,
    queries=1,
    seed=42,
    power_of_two=False,
):
    torch.manual_seed(seed)
    pages = max(1, math.ceil(length / 64)) + extra_pages
    query = (
        torch.randn(
            batch, queries, heads, 576, dtype=dtype, device=flaggems_vllm.device
        )
        * magnitude
    )
    cache = (
        torch.randn(batch * pages, 64, 576, dtype=dtype, device=query.device)
        * magnitude
    )
    q, qr, qs = quantize_mla_content(query, power_of_two=power_of_two)
    kv, kr, ks = quantize_mla_content(cache, power_of_two=power_of_two)
    table = (
        torch.arange(batch * pages, dtype=torch.int32, device=query.device)
        .reshape(batch, pages)
        .flip(1)
    )
    lengths = torch.full((batch,), length, dtype=torch.int32, device=query.device)
    if ragged:
        lengths = torch.tensor(
            [0 if i == 0 else max(1, length - i * 17) for i in range(batch)],
            device=query.device,
            dtype=torch.int32,
        )
    if strided:
        outer_views = []
        for tensor in (q, qr, kv, kr, qs, ks, table):
            storage = torch.empty(
                (tensor.shape[0] * 2, *tensor.shape[1:]),
                dtype=tensor.dtype,
                device=tensor.device,
            )
            view = storage[::2]
            view.copy_(tensor)
            outer_views.append(view)
        q, qr, kv, kr, qs, ks, table = outer_views
    return (q, qr, kv, kr, qs, ks, table, lengths)


def dense_int8_mla_reference(tensors, causal=False):
    q, qr, kv, kr, qs, ks, table, lengths = map(to_reference, tensors)
    query = torch.cat((q.float(), qr.float()), -1) * qs
    cache = torch.cat((kv.float(), kr.float()), -1) * ks
    return dense_mla_reference(query, cache, table, lengths, causal)


def dense_mla_reference(query, cache, table, lengths, causal=False):
    query, cache, table, lengths = map(to_reference, (query, cache, table, lengths))
    batch, queries, heads, _ = query.shape
    output = torch.zeros(
        (batch, queries, heads, 512), dtype=torch.float32, device=query.device
    )
    lse = torch.full(
        (batch, heads, queries), float("inf"), dtype=torch.float32, device=query.device
    )
    # Bound the FP32 reference workspace to one request for long-cache benchmarks.
    for row in range(batch):
        length = int(lengths[row].item())
        if length == 0:
            continue
        row_output, row_lse = torch_reference(
            query[row : row + 1].float(),
            cache,
            table[row : row + 1, : math.ceil(length / 64)],
            lengths[row : row + 1],
            512,
            causal=causal,
        )
        output[row] = row_output[0]
        lse[row] = torch.where(torch.isneginf(row_lse[0]), float("inf"), row_lse[0])
    return output, lse


PPU_MLA_MODULE = "flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_w8a8"
CUSTOMIZED_OPS = dict(flaggems_vllm.runtime.backend.get_customized_ops())
PPU_MLA_SUPPORTED = (
    "flash_mla_with_kvcache_w8a8" in CUSTOMIZED_OPS
    and CUSTOMIZED_OPS["flash_mla_with_kvcache_w8a8"].__module__ == PPU_MLA_MODULE
)
INT8_CASES = (
    [(1, 64, 65), (3, 17, 129)]
    if cfg.QUICK_MODE
    else [
        (2, 64, 0),
        (1, 1, 1),
        (1, 64, 63),
        (1, 64, 64),
        (1, 64, 65),
        (3, 17, 129),
        (2, 128, 640),
        (1, 64, 8192),
    ]
)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(not PPU_MLA_SUPPORTED, reason="backend has no PPU MLA path")
@pytest.mark.parametrize("cache_head_axis", [False, True])
def test_dense_decode_ppu_backend_route(cache_head_axis):
    vendor = importlib.import_module(PPU_MLA_MODULE)
    assert (
        flaggems_vllm.flash_mla_with_kvcache_w8a8 is vendor.flash_mla_with_kvcache_w8a8
    )
    assert "flash_mla_with_kvcache_fwd_w8a8_int8" not in vars(flaggems_vllm)
    tensors = make_dense_int8_inputs(3, 17, 129, queries=2, ragged=True, strided=True)
    expected, expected_lse = dense_int8_mla_reference(tensors, causal=True)
    query, query_rope, cache, cache_rope, query_scale, cache_scale, table, lengths = (
        tensors
    )
    if cache_head_axis:
        cache = cache.unsqueeze(2)
        cache_rope = cache_rope.unsqueeze(2)
        cache_scale = cache_scale.unsqueeze(2)
    else:
        pass
    output, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q_nope=query,
        q_rope=query_rope,
        k_cache_lora=cache,
        k_cache_rope=cache_rope,
        q_scale=query_scale,
        k_scale=cache_scale,
        block_table=table,
        cache_seqlens=lengths,
        head_dim_v=512,
        tile_scheduler_metadata=None,
        num_splits=1,
        softmax_scale=576**-0.5,
        causal=True,
        out=None,
        lse=None,
    )
    gems_assert_close(output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL)
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
@pytest.mark.parametrize("batch,heads,length", INT8_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("splits", [1, 4])
def test_flash_mla_with_kvcache_w8a8(batch, heads, length, dtype, splits):
    tensors = make_dense_int8_inputs(
        batch, heads, length, dtype, ragged=batch > 2, strided=True
    )
    output, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(*tensors, num_splits=splits)
    expected, expected_lse = dense_int8_mla_reference(tensors)
    gems_assert_close(output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL)
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_mla_int8_large_head_tiles(dtype):
    tensors = make_dense_int8_inputs(128, 128, 257, dtype)
    output, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(*tensors, num_splits=1)
    expected, expected_lse = dense_int8_mla_reference(tensors)
    gems_assert_close(output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL)
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
def test_flash_mla_int8_concentrated_probability():
    tensors = make_dense_int8_inputs(2, 64, 257, magnitude=2.0)
    output, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(*tensors, num_splits=4)
    expected, expected_lse = dense_int8_mla_reference(tensors)
    gems_assert_close(output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL)
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
@pytest.mark.parametrize("batch,heads", [(0, 64), (2, 0)])
@pytest.mark.parametrize("queries", [1, 2])
def test_flash_mla_int8_empty_batch(batch, heads, queries):
    tensors = make_dense_int8_inputs(batch, heads, 64, queries=queries)
    output, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(*tensors)
    assert output.shape == (batch, queries, heads, 512) and lse.shape == (
        batch,
        heads,
        queries,
    )


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
@pytest.mark.parametrize("queries", [1, 2])
def test_flash_mla_int8_prepared_length_update(queries):
    tensors = make_dense_int8_inputs(2, 64, 257, queries=queries)
    handle, _ = importlib.import_module(
        PPU_MLA_MODULE
    ).prepare_flash_mla_with_kvcache_w8a8(*tensors, causal=True)
    tensors[-1].fill_(65)
    output, lse = handle()
    expected, expected_lse = dense_int8_mla_reference(tensors, True)
    gems_assert_close(output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL)
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
def test_flash_mla_int8_large_cache_address():
    tensors = make_dense_int8_inputs(1, 64, 64)
    q, qr, kv, kr, qs, ks, table, lengths = tensors
    pages = 65538
    cache = torch.empty((pages, 64, 512), dtype=kv.dtype, device=kv.device)
    rope_cache = torch.empty((pages, 64, 64), dtype=kr.dtype, device=kr.device)
    scales = torch.empty((pages, 64, 1), dtype=ks.dtype, device=ks.device)
    cache[-1].copy_(kv[0])
    rope_cache[-1].copy_(kr[0])
    scales[-1].copy_(ks[0])
    high_page = torch.full_like(table, pages - 1)
    output, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q, qr, cache, rope_cache, qs, scales, high_page, lengths
    )
    expected, expected_lse = dense_int8_mla_reference(tensors)
    gems_assert_close(output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL)
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
def test_flash_mla_int8_prefill_is_unsupported():
    tensors = list(make_dense_int8_inputs(1, 64, 64))
    tensors[0] = tensors[0].expand(1, 3, 64, 512)
    with pytest.raises(NotImplementedError, match="requires Q"):
        flaggems_vllm.flash_mla_with_kvcache_w8a8(*tensors)


@triton.jit
def probability_quantization_kernel(
    Input,
    Quantized,
    N: tl.constexpr,
    QUANTIZER: tl.constexpr,
    USE_ASM: tl.constexpr,
):
    offsets = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    probability = tl.load(Input + offsets, offsets < N, 0.0)
    if USE_ASM:
        quantized = QUANTIZER(probability)
    else:
        quantized = tl.floor(probability + 0.5).to(tl.int8)
    tl.store(Quantized + offsets, quantized, offsets < N)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
def test_flash_mla_int8_probability_quantization():
    from flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_w8a8 import (
        quantize_mla_probabilities_p7,
    )

    torch.manual_seed(42)
    device = flaggems_vllm.device
    halves = torch.arange(127, device=device, dtype=torch.float32) + 0.5
    boundaries = torch.cat(
        (
            torch.nextafter(halves, torch.full_like(halves, -float("inf"))),
            halves,
            torch.nextafter(halves, torch.full_like(halves, float("inf"))),
        )
    )
    small = torch.tensor(
        [0, 1, 0x007FFFFF, 0x00800000], dtype=torch.int32, device=device
    ).view(torch.float32)
    probabilities = torch.cat(
        (
            torch.rand(262144, device=device) * 126.99,
            boundaries,
            small,
            torch.tensor([127.0], device=device),
        )
    )
    reference = torch.empty_like(probabilities, dtype=torch.int8)
    actual = torch.empty_like(reference)
    grid = (triton.cdiv(probabilities.numel(), 1024),)
    probability_quantization_kernel[grid](
        probabilities,
        reference,
        probabilities.numel(),
        quantize_mla_probabilities_p7,
        False,
    )
    probability_quantization_kernel[grid](
        probabilities,
        actual,
        probabilities.numel(),
        quantize_mla_probabilities_p7,
        True,
    )
    gems_assert_equal(actual, to_reference(reference))


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("causal", [False, True])
def test_flash_mla_int8_two_queries(dtype, splits, causal):
    tensors = make_dense_int8_inputs(
        3, 17, 129, dtype, queries=2, ragged=True, strided=True
    )
    output, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        *tensors, causal=causal, num_splits=splits
    )
    expected, expected_lse = dense_int8_mla_reference(tensors, causal)
    gems_assert_close(output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL)
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
@pytest.mark.parametrize("length", [0, 1, 2, 65])
def test_flash_mla_int8_causal_query_boundaries(length):
    tensors = make_dense_int8_inputs(1, 16, length, queries=2)
    output, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        *tensors, causal=True, num_splits=4
    )
    expected, expected_lse = dense_int8_mla_reference(tensors, True)
    gems_assert_close(output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL)
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
@pytest.mark.parametrize("queries", [1, 2])
def test_flash_mla_int8_nan_cache_tail(queries):
    tensors = make_dense_int8_inputs(2, 32, 65, queries=queries)
    # The page table reverses physical pages, so logical positions 65..127 are in page zero.
    for row in range(2):
        page = row * 2
        tensors[3][page, 1:].fill_(float("nan"))
        tensors[5][page, 1:].fill_(float("nan"))
    output, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        *tensors, causal=True, num_splits=4
    )
    expected, expected_lse = dense_int8_mla_reference(tensors, True)
    gems_assert_close(output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL)
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
@pytest.mark.parametrize(
    "batch,heads,queries,splits,varlen",
    [(128, 16, 1, 1, True), (65, 17, 2, 4, True), (128, 16, 1, 1, False)],
)
def test_flash_mla_int8_request_order(batch, heads, queries, splits, varlen):
    vendor = importlib.import_module(PPU_MLA_MODULE)
    tensors = make_dense_int8_inputs(
        batch, heads, 257, queries=queries, strided=True, seed=7531
    )
    if varlen:
        lengths = [(row * 73) % 258 for row in range(batch)]
    else:
        lengths = [257] * batch
    tensors[7].copy_(
        torch.tensor(
            lengths,
            dtype=torch.int32,
            device=tensors[7].device,
        )
    )
    _, (output, lse) = vendor.prepare_flash_mla_with_kvcache_w8a8(
        *tensors, num_splits=splits, causal=True, sort_requests=True
    )
    expected, expected_lse = dense_int8_mla_reference(tensors, causal=True)
    gems_assert_close(output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL)
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
@pytest.mark.parametrize("batch,varlen", [(65, False), (128, True)])
def test_flash_mla_int8_auto_splits(batch, varlen):
    tensors = make_dense_int8_inputs(
        batch, 16, 4097, ragged=varlen, strided=True, seed=9327
    )
    expected, expected_lse = dense_int8_mla_reference(tensors, causal=True)
    for splits in [None, 1, 4]:
        handle, (output, lse) = importlib.import_module(
            PPU_MLA_MODULE
        ).prepare_flash_mla_with_kvcache_w8a8(*tensors, causal=True, num_splits=splits)
        gems_assert_close(
            output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL, rtol=0.01
        )
        gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)
        assert splits is None or handle.splits == splits
        replay, replay_lse = handle()
        gems_assert_close(
            replay.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL, rtol=0.01
        )
        gems_assert_close(replay_lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
def test_flash_mla_int8_tle_capability_guard(monkeypatch):
    vendor = importlib.import_module(PPU_MLA_MODULE)
    tle_available = vendor.is_ppu_tle_supported(vendor.PPU_W8A8_DENSE_TLE_PRIMITIVES)
    assert isinstance(tle_available, bool)

    if tle_available:
        tensors_tle = make_dense_int8_inputs(2, 32, 129, queries=1)
        handle_tle, _ = vendor.prepare_flash_mla_with_kvcache_w8a8(
            *tensors_tle, causal=True
        )
        assert handle_tle.use_tle

    # Force the pure-Triton stock-FlagTree fallback regardless of compiler build.
    monkeypatch.setattr(vendor, "is_ppu_tle_supported", lambda _primitives: False)
    for batch, heads, length, queries, splits, ragged in (
        (1, 16, 64, 1, 1, False),
        (3, 17, 129, 2, 4, True),
        (2, 64, 193, 1, 1, False),
    ):
        tensors = make_dense_int8_inputs(
            batch, heads, length, queries=queries, ragged=ragged, strided=True, seed=314
        )
        handle, (output, lse) = vendor.prepare_flash_mla_with_kvcache_w8a8(
            *tensors, causal=True, num_splits=splits
        )
        assert not handle.use_tle
        assert output.is_contiguous() and lse.is_contiguous()
        expected, expected_lse = dense_int8_mla_reference(tensors, causal=True)
        gems_assert_close(
            output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL
        )
        gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
@pytest.mark.parametrize("queries", [1, 2])
@pytest.mark.parametrize("splits", [1, 4])
def test_flash_mla_int8_api_parity_and_unbind(queries, splits):
    vendor = importlib.import_module(PPU_MLA_MODULE)
    tensors = make_dense_int8_inputs(
        4, 32, 193, queries=queries, ragged=True, strided=True, seed=1707
    )
    q, qr, kv, kr, qs, ks, table, lengths = tensors
    expected, expected_lse = dense_int8_mla_reference(tensors, causal=True)
    host_lengths = [int(v) for v in lengths.tolist()]

    out = torch.empty((4, queries, 32, 512), dtype=qr.dtype, device=q.device)
    lse = torch.empty((4, 32, queries), dtype=torch.float32, device=q.device)
    actual_out, actual_lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        *tensors,
        tile_scheduler_metadata=object(),
        num_splits=torch.tensor([splits], dtype=torch.int32, device=q.device),
        causal=True,
        out=out,
        lse=lse,
    )
    assert actual_out is out and actual_lse is lse
    gems_assert_close(
        actual_out.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL
    )
    gems_assert_close(actual_lse, expected_lse, torch.float32, atol=2e-4)

    # Prepared handle supports run_initial=False, host length certificates, out/lse, and unbind().
    out2 = torch.full_like(out, 7.0)
    lse2 = torch.full_like(lse, 7.0)
    handle, (init_out, init_lse) = vendor.prepare_flash_mla_with_kvcache_w8a8(
        *tensors,
        causal=True,
        num_splits=splits,
        out=out2,
        lse=lse2,
        initial_cache_seqlens=host_lengths,
        max_cache_seqlens=[table.shape[1] * 64] * 4,
        run_initial=False,
    )
    assert init_out is out2 and init_lse is lse2
    assert torch.all(out2 == 7.0) and torch.all(lse2 == 7.0)
    replay_out, replay_lse = handle()
    assert replay_out is out2 and replay_lse is lse2
    gems_assert_close(
        replay_out.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL
    )
    gems_assert_close(replay_lse, expected_lse, torch.float32, atol=2e-4)

    out3 = torch.empty_like(out)
    lse3 = torch.empty_like(lse)
    override_out, override_lse = handle(out=out3, lse=lse3)
    assert override_out is out3 and override_lse is lse3
    gems_assert_close(
        override_out.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL
    )
    gems_assert_close(override_lse, expected_lse, torch.float32, atol=2e-4)

    handle.unbind()
    assert handle.tensors is None
    with pytest.raises(RuntimeError, match="unbound"):
        handle()

    with pytest.raises(TypeError, match="num_splits"):
        flaggems_vllm.flash_mla_with_kvcache_w8a8(*tensors, num_splits=True)
    with pytest.raises(TypeError, match="softmax_scale"):
        flaggems_vllm.flash_mla_with_kvcache_w8a8(*tensors, softmax_scale=True)
    with pytest.raises(ValueError, match="contiguous"):
        flaggems_vllm.flash_mla_with_kvcache_w8a8(
            *tensors,
            lse=torch.empty_strided(
                (4, 32, queries), (1, 4, 128), dtype=torch.float32, device=q.device
            ),
        )


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
@pytest.mark.parametrize("queries,splits", [(1, 1), (2, 1), (2, 4)])
def test_flash_mla_int8_cuda_graph(queries, splits):
    tensors = make_dense_int8_inputs(
        4, 32, 256, queries=queries, extra_pages=2, seed=1734
    )
    q, qr, kv, kr, qs, ks, table, lengths = tensors
    out = torch.empty((4, queries, 32, 512), dtype=qr.dtype, device=q.device)
    lse = torch.empty((4, 32, queries), dtype=torch.float32, device=q.device)

    # Warm up Triton compilation before graph capture.
    flaggems_vllm.flash_mla_with_kvcache_w8a8(
        *tensors, num_splits=splits, causal=True, out=out, lse=lse
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_out, captured_lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
            *tensors, num_splits=splits, causal=True, out=out, lse=lse
        )
    assert captured_out is out and captured_lse is lse

    # Mutate cache_seqlens in-place (including zero and partial pages) and replay.
    lengths.copy_(
        torch.tensor([0, 65, 193, 320], dtype=torch.int32, device=lengths.device)
    )
    graph.replay()
    torch.cuda.synchronize()
    expected, expected_lse = dense_int8_mla_reference(tensors, causal=True)
    gems_assert_close(out.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL)
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(not PPU_MLA_SUPPORTED, reason="Requires PPU INT8 MLA")
@pytest.mark.parametrize("splits", [1, 4])
def test_dense_int8_correlated_rounding(splits):
    # Odd/even keys map to 9.49 and 9.51 in P7 units. Opposite V signs
    # make the two rounding errors add instead of cancelling.
    tensors = make_dense_int8_inputs(1, 64, 128 * splits)
    q, qr, kv, kr, qs, ks, _, _ = tensors
    q.zero_()
    q[..., :4] = 127
    q[..., 4] = 1
    qr.zero_()
    kr.zero_()
    qs.fill_(1 / 32)
    ks.fill_(1 / 32)
    keys = kv.zero_().view(splits, 128, 512)
    keys[:, 0, :3] = 127
    keys[:, 0, 3:5] = 120
    keys[:, 1::2, -1] = -127
    keys[:, 2::2, -1] = 127
    keys[:, 2::2, 4] = 52
    output, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        *tensors, causal=True, num_splits=splits
    )
    expected, expected_lse = dense_int8_mla_reference(tensors, causal=True)
    gems_assert_close(
        output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL, rtol=0.01
    )
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(not PPU_MLA_SUPPORTED, reason="Requires PPU INT8 MLA")
def test_dense_int8_bf16_fixture_round_trip():
    q, qr, kv, kr, qs, ks, _, _ = make_dense_int8_inputs(
        2, 16, 65, magnitude=1.0, power_of_two=True
    )
    for content, rope, scale in ((q, qr, qs), (kv, kr, ks)):
        fp32 = torch.cat((content.float(), rope.float()), -1) * scale
        assert torch.equal(fp32, fp32.bfloat16().float())


def make_bimodal_low_weight_int8_inputs(
    batch,
    heads,
    length,
    *,
    queries=1,
    tile_size=128,
    tail_v=1.0,
    delta_logit=5.666,
    dtype=torch.bfloat16,
):
    """Build 1-spike + (tile_size-1) low-weight tail tokens per tile.

    Each tail token sits at norm_p ~= 0.44 (< 0.5), causing naive single-pass P7
    to truncate the entire tail to 0 (~0.307 max abs error at tail_v=1.0).
    """
    device = flaggems_vllm.device
    pages = max(1, math.ceil(length / 64))
    total_tokens = pages * 64
    q_nope = torch.zeros((batch, queries, heads, 512), dtype=torch.int8, device=device)
    q_rope = torch.zeros((batch, queries, heads, 64), dtype=dtype, device=device)
    q_rope[..., 0] = 24.0
    q_scale = torch.ones((batch, queries, heads, 1), dtype=torch.float32, device=device)

    kv = torch.zeros((batch * pages, 64, 512), dtype=torch.int8, device=device)
    kr = torch.zeros((batch * pages, 64, 64), dtype=dtype, device=device)
    ks = torch.full(
        (batch * pages, 64, 1),
        max(abs(tail_v), 1.0) / 127.0,
        dtype=torch.float32,
        device=device,
    )
    kv_flat = kv.view(batch, total_tokens, 512)
    kr_flat = kr.view(batch, total_tokens, 64)
    ks_flat = ks.view(batch, total_tokens, 1)

    token_idx = torch.arange(total_tokens, device=device)
    is_spike = (token_idx % tile_size) == 0
    tail_code = int(round(127.0 * tail_v / max(abs(tail_v), 1.0)))
    # Score = (q_rope * k_rope * ks) / sqrt(576) = k_rope * ks, so set k_rope / ks.
    kv_flat[:, ~is_spike, :] = tail_code
    kr_flat[:, is_spike, 0] = 0.0
    kr_flat[:, ~is_spike, 0] = (-delta_logit / ks_flat[:, ~is_spike, 0]).to(dtype)

    table = (
        torch.arange(batch * pages, dtype=torch.int32, device=device)
        .reshape(batch, pages)
        .flip(1)
    )
    lengths = torch.full((batch,), length, dtype=torch.int32, device=device)
    return (q_nope, q_rope, kv, kr, q_scale, ks, table, lengths)


def make_high_variance_kscale_int8_inputs(
    batch, heads, length, *, queries=1, outlier_factor=12.0, seed=1734
):
    """Build cache tiles with one high-scale token compressing neighbors under P7."""
    tensors = make_dense_int8_inputs(
        batch, heads, length, queries=queries, magnitude=0.5, seed=seed
    )
    q, qr, kv, kr, qs, ks, table, lengths = tensors
    pages = table.shape[1]
    ks_flat = ks.view(batch, pages * 64, 1)
    kr_flat = kr.view(batch, pages * 64, 64)
    kv_flat = kv.view(batch, pages * 64, 512)
    outlier_idx = torch.arange(0, pages * 64, 128, device=ks.device)
    ks_flat[:, outlier_idx, :] *= outlier_factor
    kr_flat[:, outlier_idx, :] /= outlier_factor
    kv_flat.fill_(96)
    return (q, qr, kv, kr, qs, ks, table, lengths)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
@pytest.mark.parametrize(
    "batch,heads,length,queries,splits,tile_size,tail_v,delta_logit",
    [
        (1, 16, 512, 1, 1, 64, 1.0, 5.666),
        (1, 32, 512, 1, 1, 128, 0.45, 5.666),
        (1, 32, 512, 1, 4, 128, 1.0, 5.666),
        (1, 32, 2048, 1, 4, 128, 3.0, 5.666),
        (1, 32, 512, 1, 1, 128, 3.0, 3.345),
        (1, 32, 512, 2, 1, 128, 1.0, 5.666),
        (1, 16, 512, 2, 4, 128, 1.0, 5.666),
        (1, 17, 512, 2, 4, 128, 1.0, 5.666),
    ],
)
def test_flash_mla_int8_low_weight_tail_accuracy(
    batch, heads, length, queries, splits, tile_size, tail_v, delta_logit
):
    tensors = make_bimodal_low_weight_int8_inputs(
        batch,
        heads,
        length,
        queries=queries,
        tile_size=tile_size,
        tail_v=tail_v,
        delta_logit=delta_logit,
    )
    output, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        *tensors, causal=True, num_splits=splits
    )
    expected, expected_lse = dense_int8_mla_reference(tensors, causal=True)
    gems_assert_close(
        output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL, rtol=0.01
    )
    max_abs = (output.float().cpu() - expected.cpu()).abs().max().item()
    assert max_abs <= 0.05 * max(abs(tail_v), 1.0), f"tail max_abs={max_abs:.5f}"
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
@pytest.mark.parametrize("splits", [1, 4])
def test_flash_mla_int8_high_variance_kscale_accuracy(splits):
    tensors = make_high_variance_kscale_int8_inputs(1, 32, 512, outlier_factor=12.0)
    output, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        *tensors, causal=True, num_splits=splits
    )
    expected, expected_lse = dense_int8_mla_reference(tensors, causal=True)
    gems_assert_close(
        output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL, rtol=0.01
    )
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
def test_flash_mla_int8_low_weight_tail_triton_fallback(monkeypatch):
    vendor = importlib.import_module(PPU_MLA_MODULE)
    monkeypatch.setattr(vendor, "is_ppu_tle_supported", lambda _primitives: False)
    for queries, splits in ((1, 1), (1, 4), (2, 4)):
        tensors = make_bimodal_low_weight_int8_inputs(
            1, 32, 512, queries=queries, tile_size=128, tail_v=1.0
        )
        handle, (output, lse) = vendor.prepare_flash_mla_with_kvcache_w8a8(
            *tensors, causal=True, num_splits=splits
        )
        assert not handle.use_tle
        expected, expected_lse = dense_int8_mla_reference(tensors, causal=True)
        gems_assert_close(
            output.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL, rtol=0.01
        )
        max_abs = (output.float().cpu() - expected.cpu()).abs().max().item()
        assert max_abs <= 0.02, f"triton fallback tail max_abs={max_abs:.5f}"
        gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not PPU_MLA_SUPPORTED, reason="backend has no matching INT8 MLA path"
)
def test_flash_mla_int8_cuda_graph_adversarial_replay():
    tensors = make_dense_int8_inputs(2, 32, 512, queries=1, seed=1734)
    q, qr, kv, kr, qs, ks, table, lengths = tensors
    out = torch.empty((2, 1, 32, 512), dtype=qr.dtype, device=q.device)
    lse = torch.empty((2, 32, 1), dtype=torch.float32, device=q.device)

    flaggems_vllm.flash_mla_with_kvcache_w8a8(
        *tensors, num_splits=4, causal=True, out=out, lse=lse
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flaggems_vllm.flash_mla_with_kvcache_w8a8(
            *tensors, num_splits=4, causal=True, out=out, lse=lse
        )

    # Mutate inputs in-place to low-weight adversarial tails and replay graph.
    adv = make_bimodal_low_weight_int8_inputs(2, 32, 512, queries=1, tail_v=1.0)
    for dst, src in zip(tensors, adv):
        dst.copy_(src)
    graph.replay()
    torch.cuda.synchronize()
    expected, expected_lse = dense_int8_mla_reference(tensors, causal=True)
    gems_assert_close(
        out.float(), expected, torch.float32, atol=INT8_OUTPUT_ATOL, rtol=0.01
    )
    max_abs = (out.float().cpu() - expected.cpu()).abs().max().item()
    assert max_abs <= 0.02, f"cuda graph adversarial replay max_abs={max_abs:.5f}"
    gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)
