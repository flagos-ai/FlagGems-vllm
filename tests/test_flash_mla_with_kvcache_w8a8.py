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

import math
from importlib import import_module

import pytest
import torch

import flaggems_vllm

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

IS_HCU = flaggems_vllm.vendor_name == "hygon"
IS_METAX = flaggems_vllm.vendor_name == "metax"
IS_MTHREADS = flaggems_vllm.vendor_name == "mthreads"
IS_PPU = flaggems_vllm.vendor_name == "thead"
IS_ASCEND = flaggems_vllm.vendor_name == "ascend"
OUTPUT_ATOL = 2e-3
WINDOW_ATOL = 1e-2
if IS_HCU:
    from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_w8a8 import (
        HAS_TLE,
    )

    SUPPORTED = HAS_TLE and torch.cuda.is_available()
elif IS_METAX:
    from flaggems_vllm.runtime.backend._metax.ops.flash_mla_with_kvcache_w8a8 import (
        FlashMLAInt8PreparedHandle,
        prepare_flash_mla_with_kvcache_fwd_w8a8_int8,
    )

    SUPPORTED = (
        "flash_mla_with_kvcache_w8a8"
        in dict(flaggems_vllm.runtime.backend.get_customized_ops())
        and flaggems_vllm.runtime.torch_device_fn.is_available()
    )
elif IS_MTHREADS:
    from flaggems_vllm.runtime.backend._mthreads.ops.flash_mla_with_kvcache_w8a8 import (
        HAS_TLE,
    )

    SUPPORTED = HAS_TLE and flaggems_vllm.runtime.torch_device_fn.is_available()
elif IS_PPU:
    PPU_MLA_MODULE = (
        "flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_w8a8"
    )
    CUSTOMIZED_OPS = dict(flaggems_vllm.runtime.backend.get_customized_ops())
    SUPPORTED = (
        "flash_mla_with_kvcache_w8a8" in CUSTOMIZED_OPS
        and CUSTOMIZED_OPS["flash_mla_with_kvcache_w8a8"].__module__ == PPU_MLA_MODULE
        and flaggems_vllm.runtime.torch_device_fn.is_available()
    )
elif IS_ASCEND:
    CUSTOMIZED_OPS = dict(flaggems_vllm.runtime.backend.get_customized_ops())
    SUPPORTED = (
        "flash_mla_with_kvcache_w8a8" in CUSTOMIZED_OPS
        and flaggems_vllm.runtime.torch_device_fn.is_available()
        and bool(flaggems_vllm.flash_mla_with_kvcache_w8a8.is_available())
    )
else:
    from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import HAS_TLE

    SUPPORTED = (
        flaggems_vllm.vendor_name == "nvidia"
        and HAS_TLE
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 9
    )


def quantize_dense_fp8(x, *, dequantize=True, power_of_two=False):
    scale = x[..., :512].float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448.0
    if power_of_two:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    nope = (x[..., :512].float() / scale).to(torch.float8_e4m3fn)
    rope = (x[..., 512:].float() / scale).to(x.dtype)
    if dequantize:
        native = (torch.cat((nope.float(), rope.float()), -1) * scale).to(x.dtype)
    else:
        native = None
    return nope, rope, scale, native


def _quantize_dense_int8_chunk(x, *, dequantize=True, power_of_two=True):
    scale = x[..., :512].float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
    if power_of_two:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    nope = (x[..., :512].float() / scale).round().clamp(-127, 127).to(torch.int8)
    rope = (x[..., 512:].float() / scale).to(x.dtype)
    if dequantize:
        native = (torch.cat((nope.float(), rope.float()), -1) * scale).to(x.dtype)
    else:
        native = None
    return nope, rope, scale, native


def quantize_dense_int8(x, *, dequantize=True, power_of_two=True):
    """Per-row INT8 quantization (power-of-two scales by default for exp2 requant)."""
    # Chunk >512 MiB caches to bound peak memory and avoid 32-bit gather limits.
    if x.nbytes <= (512 << 20):
        return _quantize_dense_int8_chunk(
            x, dequantize=dequantize, power_of_two=power_of_two
        )
    chunks = x.split(1024)
    first = _quantize_dense_int8_chunk(
        chunks[0], dequantize=dequantize, power_of_two=power_of_two
    )
    result = tuple(
        None if tensor is None else tensor.new_empty((len(x), *tensor.shape[1:]))
        for tensor in first
    )
    for index, chunk in enumerate(chunks):
        pieces = (
            first
            if index == 0
            else _quantize_dense_int8_chunk(
                chunk, dequantize=dequantize, power_of_two=power_of_two
            )
        )
        for dest, data in zip(result, pieces):
            if dest is not None:
                dest.narrow(0, index * 1024, len(chunk)).copy_(data)
    return result


quantize_dense = (
    quantize_dense_int8
    if IS_HCU or IS_METAX or IS_PPU or IS_ASCEND
    else quantize_dense_fp8
)


def dequantize_dense_fp32(nope, rope, scale):
    """Reconstruct quantized dense MLA tensors directly in FP32 without BF16 rounding."""
    return torch.cat((nope.float(), rope.float()), -1) * scale.float()


def _torch_mla_attention_fp32(
    q_fp32,
    k_fp32,
    cache_seqlens,
    head_dim_v,
    out_dtype,
    *,
    softmax_scale=None,
    causal=False,
):
    _, queries, _, dim = q_fp32.shape
    scale = dim**-0.5 if softmax_scale is None else softmax_scale
    tokens = torch.arange(k_fp32.shape[1], device=q_fp32.device)
    valid = tokens[None, :] < cache_seqlens[:, None]
    k_fp32 = k_fp32.masked_fill(~valid[:, :, None], 0)
    scores = torch.einsum("bqhd,bnd->bqhn", q_fp32, k_fp32) * scale
    allowed = valid[:, None, :]
    if causal:
        query_positions = (
            cache_seqlens[:, None]
            - queries
            + torch.arange(queries, device=q_fp32.device)[None, :]
        )
        allowed = allowed & (tokens[None, None, :] <= query_positions[:, :, None])
    else:
        pass
    scores = scores.masked_fill(~allowed[:, :, None, :], -torch.inf)
    probabilities = torch.where(allowed[:, :, None, :], scores.softmax(-1), 0)
    output = torch.einsum("bqhn,bnd->bqhd", probabilities, k_fp32[..., :head_dim_v]).to(
        out_dtype
    )
    return output, torch.logsumexp(scores, -1).transpose(1, 2)


def torch_reference(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    *,
    softmax_scale=None,
    causal=False,
    return_fp32=False,
):
    batch, queries, heads, dim = q.shape
    if return_fp32:
        scale = dim**-0.5 if softmax_scale is None else softmax_scale
        page_size = k_cache.shape[1]
        output = torch.zeros(
            (batch, queries, heads, head_dim_v), dtype=torch.float32, device=q.device
        )
        lse = torch.full(
            (batch, heads, queries), -torch.inf, dtype=torch.float32, device=q.device
        )
        q_queries = torch.arange(queries, device=q.device)
        # Process one request at a time to bound FP32 workspace on long-cache shapes.
        for row in range(batch):
            length = int(cache_seqlens[row].item())
            if length == 0:
                continue
            pages = math.ceil(length / page_size)
            cache = k_cache[block_table[row, :pages].long()].reshape(-1, dim).float()
            tokens = torch.arange(cache.shape[0], device=q.device)
            valid = tokens < length
            cache = cache.masked_fill(~valid[:, None], 0)
            scores = torch.einsum("qhd,nd->qhn", q[row].float(), cache) * scale
            allowed = valid[None, :]
            if causal:
                query_positions = length - queries + q_queries
                allowed = allowed & (tokens[None, :] <= query_positions[:, None])
            scores = scores.masked_fill(~allowed[:, None, :], -torch.inf)
            probabilities = torch.where(allowed[:, None, :], scores.softmax(-1), 0)
            output[row] = torch.einsum(
                "qhn,nd->qhd", probabilities, cache[:, :head_dim_v]
            )
            lse[row] = torch.logsumexp(scores, -1).transpose(0, 1)
        return output, lse
    cache = k_cache[block_table.long()].reshape(batch, -1, dim).float()
    return _torch_mla_attention_fp32(
        q.float(),
        cache,
        cache_seqlens,
        head_dim_v,
        q.dtype,
        softmax_scale=softmax_scale,
        causal=causal,
    )


def torch_w8a8_reference(
    q_nope,
    q_rope,
    k_nope,
    k_rope,
    q_scale,
    k_scale,
    block_table,
    cache_seqlens,
    head_dim_v,
    *,
    softmax_scale=None,
    causal=False,
    return_fp32=False,
):
    """Exact FP32 W8A8 reference dequantized directly from quantized inputs."""
    batch, _, _, dim_nope = q_nope.shape
    dim = dim_nope + q_rope.shape[-1]
    q_fp32 = dequantize_dense_fp32(q_nope, q_rope, q_scale)
    idx = block_table.long()
    k_fp32 = dequantize_dense_fp32(k_nope[idx], k_rope[idx], k_scale[idx]).reshape(
        batch, -1, dim
    )
    out_dtype = torch.float32 if return_fp32 else q_rope.dtype
    return _torch_mla_attention_fp32(
        q_fp32,
        k_fp32,
        cache_seqlens,
        head_dim_v,
        out_dtype,
        softmax_scale=softmax_scale,
        causal=causal,
    )


def vllm_reference(q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs):
    metadata, _ = cuda_get_mla_metadata()
    return cuda_flash_mla(
        q, k_cache, block_table, cache_seqlens, head_dim_v, metadata, **kwargs
    )


def assert_w8a8_output_close(output, reference, *, atol=0.15):
    # vLLM tests/v1/attention/test_mla_backends.py uses this tolerance for
    # FP8 attention output. Apply it to W8A8 outputs only, never to LSE.
    assert torch.isfinite(output).all(), "Non-finite W8A8 output"
    assert torch.isfinite(reference).all(), "Non-finite W8A8 reference"
    if reference.dtype == torch.float32:
        gems_assert_close(
            output.float(), reference, torch.float32, atol=atol, rtol=0.01
        )
    else:
        gems_assert_close(output, reference, output.dtype, atol=atol, rtol=0.01)


def assert_dense_w8a8_close(actual, reference):
    reference = tuple(to_reference(tensor) for tensor in reference)
    if reference[0].device.type == "cpu":
        actual = tuple(tensor.cpu() for tensor in actual)
    else:
        pass
    assert_w8a8_output_close(actual[0], reference[0])
    gems_assert_close(actual[1], reference[1], torch.float32, atol=2e-4)


def metax_native_reference(
    q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs
):
    native = import_module("flash_mla")
    metadata, splits = native.get_mla_metadata(
        cache_seqlens, q.shape[1] * q.shape[2], 1
    )
    return native.flash_mla_with_kvcache(
        q, k_cache, block_table, cache_seqlens, head_dim_v, metadata, splits, **kwargs
    )


def prepare_metax_benchmark(args: tuple, kwargs: dict) -> tuple[tuple, tuple]:
    native = import_module("flash_mla")
    q_nope, q_rope, k_nope, k_rope, q_scale, k_scale, table, lengths, value_dim = args
    query = (torch.cat((q_nope.float(), q_rope.float()), -1) * q_scale).to(
        torch.bfloat16
    )
    cache = (torch.cat((k_nope.float(), k_rope.float()), -1) * k_scale).to(
        torch.bfloat16
    )
    metadata, splits = native.get_mla_metadata(
        lengths, q_nope.shape[1] * q_nope.shape[2], 1
    )
    handle, _ = prepare_flash_mla_with_kvcache_fwd_w8a8_int8(*args, **kwargs)
    baseline = query, cache, table, lengths, value_dim, metadata, splits, kwargs
    return baseline, (handle,)


def run_metax_prepared(
    handle: "FlashMLAInt8PreparedHandle",
) -> tuple[torch.Tensor, torch.Tensor]:
    return handle()


def metax_benchmark_reference(inputs: tuple) -> tuple[torch.Tensor, torch.Tensor]:
    from tests.test_flash_mla import _scaled_dot_product_attention

    query, cache, table, lengths, _, _, _, _ = inputs
    batch, queries, heads, _ = query.shape
    output = torch.empty(
        (batch, queries, heads, 512), dtype=query.dtype, device=query.device
    )
    lse = torch.empty((batch, heads, queries), dtype=torch.float32, device=query.device)
    cache_rows = cache.view(batch, -1, 1, 576)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for row, length in enumerate(lengths.tolist()):
            for query_index in range(queries):
                bound = length - queries + query_index + 1
                keys = cache_rows[row, :bound].transpose(0, 1)
                result, logsum = _scaled_dot_product_attention(
                    query[row, query_index].unsqueeze(0),
                    keys,
                    keys[..., :512],
                    1,
                    1,
                    False,
                )
                output[row, query_index] = result[0]
                lse[row, :, query_index] = logsum[0]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    return output, lse


def mthreads_native_reference(
    q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs
):
    mate_flashmla = import_module("mate.flashmla")
    metadata, splits = mate_flashmla.get_mla_metadata(
        cache_seqlens,
        q.shape[1] * q.shape[2],
        1,
        num_heads_q=q.shape[2],
        q=q,
    )
    output, lse = mate_flashmla.flash_mla_with_kvcache(
        q,
        k_cache,
        block_table,
        cache_seqlens,
        head_dim_v,
        metadata,
        splits,
        **kwargs,
    )
    return output, lse.transpose(1, 2)


if IS_METAX:
    REFERENCES = (torch_reference, metax_native_reference)
elif IS_MTHREADS:
    try:
        import_module("mate.flashmla")
        REFERENCES = (torch_reference, mthreads_native_reference)
    except ImportError:
        REFERENCES = (torch_reference,)
else:
    REFERENCES = (
        (torch_reference, vllm_reference)
        if VLLM_AVAILABLE and not (IS_HCU or IS_PPU or IS_ASCEND)
        else (torch_reference,)
    )


REFERENCE_CASES = [
    pytest.param(torch.bfloat16, reference, id=reference.__name__)
    for reference in REFERENCES
]
if IS_METAX or IS_MTHREADS:
    REFERENCE_CASES.append(
        pytest.param(torch.float16, torch_reference, id="fp16-torch_reference")
    )


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not SUPPORTED and flaggems_vllm.vendor_name != "enflame",
    reason="No supported quantized dense MLA implementation",
)
@pytest.mark.parametrize("dtype,reference", REFERENCE_CASES)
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
def test_dense_decode(dtype, reference, seq_q, h_q, batch, seqlen, varlen):
    head_dim_v, page_block_size = 512, 64
    torch.manual_seed(45)
    q = torch.randn(batch, seq_q, h_q, 576, dtype=dtype, device=flaggems_vllm.device)
    max_pages_per_seq = math.ceil(seqlen / page_block_size) + 4
    total_pages = batch * max_pages_per_seq
    cache = (
        torch.randn(
            total_pages,
            page_block_size,
            1,
            576,
            dtype=dtype,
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
    need_native = reference is not torch_reference
    if IS_PPU or IS_ASCEND:
        q_nope, q_rope, q_scale, native_q = quantize_dense_int8(
            q, dequantize=need_native, power_of_two=False
        )
        k_nope, k_rope, k_scale, native_cache = quantize_dense_int8(
            cache, dequantize=need_native, power_of_two=False
        )
    else:
        q_nope, q_rope, q_scale, native_q = quantize_dense(q, dequantize=need_native)
        k_nope, k_rope, k_scale, native_cache = quantize_dense(
            cache, dequantize=need_native
        )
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
    if reference is torch_reference:
        expected = torch_w8a8_reference(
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
            return_fp32=IS_PPU or IS_ASCEND,
        )
    else:
        expected = reference(
            native_q, native_cache, table, lengths, head_dim_v, causal=True
        )
    assert_dense_w8a8_close(actual, expected)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "enflame",
    reason="Enflame dense decode with non-contiguous cache_seqlens",
)
def test_dense_decode_honors_cache_seqlens_stride():
    """A non-unit-stride cache_seqlens view must match the contiguous input."""
    head_dim_v, page_block_size = 512, 64
    batch, seq_q, h_q, seqlen = 2, 1, 16, 4
    device = flaggems_vllm.device
    max_pages_per_seq = math.ceil(seqlen / page_block_size)
    total_pages = batch * max_pages_per_seq
    q = torch.zeros((batch, seq_q, h_q, 576), dtype=torch.bfloat16, device=device)
    cache = torch.zeros(
        (total_pages, page_block_size, 1, 576), dtype=torch.bfloat16, device=device
    )
    table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
        batch, max_pages_per_seq
    )
    lengths = torch.tensor([1, 4], dtype=torch.int32, device=device)
    storage = torch.zeros((batch, 2), dtype=torch.int32, device=device)
    storage[:, 0] = lengths
    strided_lengths = storage[:, 0]
    assert strided_lengths.stride() == (2,)
    q_nope, q_rope, q_scale, _ = quantize_dense(q, dequantize=False)
    k_nope, k_rope, k_scale, _ = quantize_dense(cache, dequantize=False)
    contiguous = flaggems_vllm.flash_mla_with_kvcache_w8a8(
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
    strided = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q_nope,
        q_rope,
        k_nope,
        k_rope,
        q_scale,
        k_scale,
        table,
        strided_lengths,
        head_dim_v,
        causal=True,
    )
    expected = torch_w8a8_reference(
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
    assert_dense_w8a8_close(strided, expected)
    assert torch.equal(strided[0], contiguous[0])
    assert torch.equal(strided[1], contiguous[1])


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(not (IS_HCU and SUPPORTED), reason="Requires HCU dense INT8 MLA")
def test_hcu_staged_decode_partial_pages():
    from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_w8a8 import (
        prepare_flash_mla_with_kvcache_w8a8,
    )

    torch.manual_seed(1707)
    device = flaggems_vllm.device
    q = torch.randn((4, 1, 64, 576), device=device, dtype=torch.bfloat16)
    cache = torch.randn((256, 64, 1, 576), device=device, dtype=q.dtype) * 0.1
    table = torch.randperm(256, device=device, dtype=torch.int32).view(4, 64)
    lengths = torch.tensor([1, 63, 65, 127], device=device, dtype=torch.int32)
    q8, qr, qs, query = quantize_dense_int8(q)
    k8, kr, ks, kv = quantize_dense_int8(cache)
    # Force the staged fallback with a small CTA grid; pad the last page with NaNs.
    for row, length in enumerate(lengths.tolist()):
        page = table[row, (length - 1) // 64]
        kr[page, length % 64 :].fill_(float("nan"))
        ks[page, length % 64 :].fill_(float("nan"))
    handle, actual = prepare_flash_mla_with_kvcache_w8a8(
        q8, qr, k8, kr, qs, ks, table, lengths, num_splits=1
    )
    assert handle.staged and not handle.has_native_pv
    assert_dense_w8a8_close(actual, torch_reference(query, kv, table, lengths, 512))


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(not (IS_HCU and SUPPORTED), reason="Requires HCU dense INT8 MLA")
def test_hcu_small_head_replay_updates_lengths():
    from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_w8a8 import (
        prepare_flash_mla_with_kvcache_w8a8,
    )

    torch.manual_seed(1707)
    device = flaggems_vllm.device
    q = torch.randn((128, 1, 16, 576), device=device, dtype=torch.bfloat16)
    cache = torch.randn((8, 64, 1, 576), device=device, dtype=q.dtype) * 0.1
    table = torch.arange(8, device=device, dtype=torch.int32).repeat(128, 1)
    lengths = torch.full((128,), 65, device=device, dtype=torch.int32)
    q8, qr, qs, query = quantize_dense_int8(q)
    k8, kr, ks, kv = quantize_dense_int8(cache)
    handle, _ = prepare_flash_mla_with_kvcache_w8a8(
        q8, qr, k8, kr, qs, ks, table, lengths, initial_cache_seqlens=[65] * 128
    )
    lengths[::2] = 511
    assert_dense_w8a8_close(handle(), torch_reference(query, kv, table, lengths, 512))


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(not (IS_HCU and SUPPORTED), reason="Requires HCU dense INT8 MLA")
def test_hcu_plan_cache_and_workspace_pool_reuse(monkeypatch):
    from importlib import import_module

    hygon_mla = import_module(
        "flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_w8a8"
    )

    hygon_mla._clear_prepared_handles()
    device = flaggems_vllm.device
    for batch, pages_per_seq, seed in ((8, 64, 1708), (4, 64, 1709)):
        torch.manual_seed(seed)
        q = torch.randn((batch, 1, 64, 576), device=device, dtype=torch.bfloat16)
        cache = (
            torch.randn(
                (batch * pages_per_seq, 64, 1, 576), device=device, dtype=q.dtype
            )
            * 0.1
        )
        table = torch.arange(
            batch * pages_per_seq, device=device, dtype=torch.int32
        ).view(batch, pages_per_seq)
        lengths = torch.full((batch,), 512, device=device, dtype=torch.int32)
        lengths[0] = 64
        lengths[-1] = 127
        q8, qr, qs, query = quantize_dense_int8(q)
        k8, kr, ks, kv = quantize_dense_int8(cache)
        out = torch.empty((batch, 1, 64, 512), device=device, dtype=q.dtype)
        lse = torch.empty((batch, 64, 1), device=device, dtype=torch.float32)
        actual = flaggems_vllm.flash_mla_with_kvcache_w8a8(
            q8,
            qr,
            k_cache_lora=k8,
            k_cache_rope=kr,
            q_scale=qs,
            k_scale=ks,
            block_table=table,
            cache_seqlens=lengths,
            head_dim_v=512,
            causal=True,
            out=out,
            lse=lse,
        )
        assert actual[0] is out and actual[1] is lse
        assert_dense_w8a8_close(
            actual, torch_reference(query, kv, table, lengths, 512, causal=True)
        )
    # Two distinct shapes cached two lightweight plans, but share one stream buffer.
    assert len(hygon_mla._LAUNCH_PLANS) == 2
    assert hygon_mla._WORKSPACE_POOL.cached_count == 1
    first_plan = next(iter(hygon_mla._LAUNCH_PLANS.values()))
    assert hygon_mla._WORKSPACE_POOL.total_bytes == first_plan.workspace_bytes

    # Exercise batch-chunked staged decode by tightening the chunk workspace cap.
    hygon_mla._clear_prepared_handles()
    torch.manual_seed(1716)
    batch, pages_per_seq = 64, 64
    q = torch.randn((batch, 1, 64, 576), device=device, dtype=torch.bfloat16)
    cache = torch.randn((pages_per_seq, 64, 1, 576), device=device, dtype=q.dtype) * 0.1
    table = torch.arange(pages_per_seq, device=device, dtype=torch.int32).repeat(
        batch, 1
    )
    lengths = torch.linspace(65, 4096, batch, device=device).to(torch.int32)
    q8, qr, qs, query = quantize_dense_int8(q)
    k8, kr, ks, kv = quantize_dense_int8(cache)
    monkeypatch.setattr(hygon_mla, "_STAGED_CHUNK_WORKSPACE_BYTES", 20 * 1024**2)
    actual = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q8,
        qr,
        k_cache_lora=k8,
        k_cache_rope=kr,
        q_scale=qs,
        k_scale=ks,
        block_table=table,
        cache_seqlens=lengths,
        head_dim_v=512,
        num_splits=1,
    )
    plan = next(iter(hygon_mla._LAUNCH_PLANS.values()))
    assert plan.staged and plan.chunk_batch < batch
    assert plan.workspace_bytes <= 24 * 1024**2
    assert_dense_w8a8_close(actual, torch_reference(query, kv, table, lengths, 512))
    hygon_mla._clear_prepared_handles()


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_METAX and SUPPORTED), reason="Requires MetaX dense INT8 MLA"
)
@pytest.mark.parametrize("batch", [4, 8, 16])
def test_metax_compact_schedule_and_public_api(batch):
    torch.manual_seed(1710 + batch)
    device = flaggems_vllm.device
    pages_per_seq = 64  # capacity = 4096 hits C550_COMPACT_SCHEDULE + folded PV
    total_pages = batch * pages_per_seq
    q = torch.randn((batch, 1, 64, 576), device=device, dtype=torch.bfloat16)
    cache = torch.randn((total_pages, 64, 1, 576), device=device, dtype=q.dtype) * 0.1
    table = torch.arange(total_pages, device=device, dtype=torch.int32).view(
        batch, pages_per_seq
    )
    lengths = torch.full((batch,), 4096, device=device, dtype=torch.int32)
    lengths[0] = 2049
    q8, qr, qs, query = quantize_dense_int8(q)
    k8, kr, ks, kv = quantize_dense_int8(cache)
    out = torch.empty((batch, 1, 64, 512), device=device, dtype=q.dtype)
    lse = torch.empty((batch, 64, 1), device=device, dtype=torch.float32)
    actual = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q_nope=q8,
        q_rope=qr,
        k_cache_lora=k8,
        k_cache_rope=kr,
        q_scale=qs,
        k_scale=ks,
        block_table=table,
        cache_seqlens=lengths,
        head_dim_v=512,
        tile_scheduler_metadata=None,
        num_splits=torch.tensor([1], device=device, dtype=torch.int32),
        causal=True,
        out=out,
        lse=lse,
    )
    assert actual[0] is out and actual[1] is lse
    assert_dense_w8a8_close(
        actual, torch_reference(query, kv, table, lengths, 512, causal=True)
    )


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_METAX and SUPPORTED), reason="Requires MetaX dense INT8 MLA"
)
def test_metax_dense_cuda_graph():
    torch.manual_seed(1715)
    device = flaggems_vllm.device
    batch, pages_per_seq = 8, 64
    total_pages = batch * pages_per_seq
    q = torch.randn((batch, 1, 64, 576), device=device, dtype=torch.bfloat16)
    cache = torch.randn((total_pages, 64, 1, 576), device=device, dtype=q.dtype) * 0.1
    table = torch.arange(total_pages, device=device, dtype=torch.int32).view(
        batch, pages_per_seq
    )
    lengths = torch.full((batch,), 4096, device=device, dtype=torch.int32)
    q8, qr, qs, query = quantize_dense_int8(q)
    k8, kr, ks, kv = quantize_dense_int8(cache)
    out = torch.empty((batch, 1, 64, 512), device=device, dtype=q.dtype)
    lse = torch.empty((batch, 64, 1), device=device, dtype=torch.float32)
    # Warm up native bitcode cache before capture.
    flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True, out=out, lse=lse
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flaggems_vllm.flash_mla_with_kvcache_w8a8(
            q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True, out=out, lse=lse
        )
    lengths[0] = 1025
    graph.replay()
    torch.cuda.synchronize()
    assert_dense_w8a8_close(
        (out, lse), torch_reference(query, kv, table, lengths, 512, causal=True)
    )


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_METAX and SUPPORTED), reason="Requires MetaX dense INT8 MLA"
)
@pytest.mark.parametrize("pages_per_seq", [64, 128])
def test_metax_dense_batch_chunked_staged(monkeypatch, pages_per_seq):
    from importlib import import_module

    metax_mla = import_module(
        "flaggems_vllm.runtime.backend._metax.ops.flash_mla_with_kvcache_w8a8"
    )

    if not metax_mla.has_metax_commonir_tle():
        pytest.skip("Requires FlagTree MetaX CommonIR TLE staged path")
    torch.manual_seed(1717 + pages_per_seq)
    device = flaggems_vllm.device
    batch = 64
    q = torch.randn((batch, 1, 128, 576), device=device, dtype=torch.bfloat16)
    cache = torch.randn((pages_per_seq, 64, 1, 576), device=device, dtype=q.dtype) * 0.1
    table = torch.arange(pages_per_seq, device=device, dtype=torch.int32).repeat(
        batch, 1
    )
    lengths = torch.linspace(65, pages_per_seq * 64, batch, device=device).to(
        torch.int32
    )
    q8, qr, qs, query = quantize_dense_int8(q)
    k8, kr, ks, kv = quantize_dense_int8(cache)
    # Force batch chunking with BatchOrder + score_splits (+ value_splits at 128 pages).
    monkeypatch.setattr(metax_mla, "STAGED_CHUNK_WORKSPACE_BYTES", 32 * 1024**2)
    handle, actual = metax_mla.prepare_flash_mla_with_kvcache_fwd_w8a8_int8(
        q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=False
    )
    assert isinstance(handle, metax_mla.TLEStagedDenseHandle)
    assert handle.b_chunk < batch
    assert_dense_w8a8_close(actual, torch_reference(query, kv, table, lengths, 512))


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_MTHREADS and SUPPORTED), reason="Requires MThreads dense FP8 MLA"
)
@pytest.mark.parametrize("seq_q", (1, 2))
@pytest.mark.parametrize("causal", (False, True))
def test_mthreads_dense_partial_pages_nan_and_zero_len(seq_q, causal):
    torch.manual_seed(1707 + seq_q * 10 + int(causal))
    device = flaggems_vllm.device
    batch, heads, pages_per_seq = 6, 64, 4
    total_pages = batch * pages_per_seq
    q = torch.randn((batch, seq_q, heads, 576), device=device, dtype=torch.bfloat16)
    cache = torch.randn((total_pages, 64, 1, 576), device=device, dtype=q.dtype) * 0.1
    table = torch.randperm(total_pages, device=device, dtype=torch.int32).view(
        batch, pages_per_seq
    )
    host_lengths = [0, 1, 63, 64, 65, 127]
    lengths = torch.tensor(host_lengths, device=device, dtype=torch.int32)
    q8, qr, qs, _ = quantize_dense_fp8(q, dequantize=False, power_of_two=True)
    k8, kr, ks, _ = quantize_dense_fp8(cache, dequantize=False, power_of_two=True)
    # Pad inactive tail tokens on partial pages with NaNs to verify zeroing in SMEM.
    for row, length in enumerate(host_lengths):
        if length > 0 and length % 64 != 0:
            page = table[row, (length - 1) // 64]
            k8[page, length % 64 :].fill_(float("nan"))
            kr[page, length % 64 :].fill_(float("nan"))
            ks[page, length % 64 :].fill_(float("nan"))
    out = torch.empty((batch, seq_q, heads, 512), device=device, dtype=q.dtype)
    lse = torch.empty((batch, heads, seq_q), device=device, dtype=torch.float32)
    actual = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q8,
        qr,
        k8,
        kr,
        qs,
        ks,
        table,
        lengths,
        512,
        num_splits=torch.tensor([1], device=device, dtype=torch.int32),
        causal=causal,
        out=out,
        lse=lse,
    )
    assert actual[0] is out and actual[1] is lse
    expected = torch_w8a8_reference(
        q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=causal
    )
    assert_dense_w8a8_close(actual, expected)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_MTHREADS and SUPPORTED), reason="Requires MThreads dense FP8 MLA"
)
def test_mthreads_dense_prepared_handle_and_mutation():
    from flaggems_vllm.runtime.backend._mthreads.ops.flash_mla_with_kvcache_w8a8 import (
        prepare_flash_mla_with_kvcache_w8a8,
    )

    torch.manual_seed(1712)
    device = flaggems_vllm.device
    batch, seq_q, heads, pages_per_seq = 8, 2, 128, 16
    total_pages = batch * pages_per_seq
    q = torch.randn((batch, seq_q, heads, 576), device=device, dtype=torch.bfloat16)
    cache = torch.randn((total_pages, 64, 1, 576), device=device, dtype=q.dtype) * 0.1
    table = torch.arange(total_pages, device=device, dtype=torch.int32).view(
        batch, pages_per_seq
    )
    host_lengths = [512] * batch
    lengths = torch.tensor(host_lengths, device=device, dtype=torch.int32)
    q8, qr, qs, _ = quantize_dense_fp8(q, dequantize=False, power_of_two=True)
    k8, kr, ks, _ = quantize_dense_fp8(cache, dequantize=False, power_of_two=True)
    handle, actual = prepare_flash_mla_with_kvcache_w8a8(
        q8,
        qr,
        k8,
        kr,
        qs,
        ks,
        table,
        lengths,
        512,
        causal=True,
        initial_cache_seqlens=host_lengths,
        max_cache_seqlens=host_lengths,
    )
    assert handle.has_static_plan
    assert_dense_w8a8_close(
        actual,
        torch_w8a8_reference(q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True),
    )
    # Replay steady-state static plan, mutate lengths in-place, then unbind.
    replayed = handle()
    assert_dense_w8a8_close(
        replayed,
        torch_w8a8_reference(q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True),
    )
    lengths[0] = 129
    lengths[-1] = 1023
    mutated = handle()
    assert not handle.has_static_plan
    assert_dense_w8a8_close(
        mutated,
        torch_w8a8_reference(q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True),
    )
    handle.unbind()
    with pytest.raises(RuntimeError, match="unbound"):
        handle()


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_MTHREADS and SUPPORTED), reason="Requires MThreads dense FP8 MLA"
)
def test_mthreads_dense_workspace_pool_budget():
    from flaggems_vllm.runtime.backend._mthreads.ops.flash_mla_with_kvcache_w8a8 import (
        _StreamWorkspacePool,
    )

    device = torch.device(flaggems_vllm.device)
    pool = _StreamWorkspacePool(max_bytes=2048)
    s1, s2 = torch.musa.Stream(device), torch.musa.Stream(device)
    with torch.musa.stream(s1):
        with pool.acquire(device, 1024) as buf1:
            ptr1 = buf1.data_ptr()
            assert pool.total_bytes == 1024
        with pool.acquire(device, 512) as buf1_reused:
            assert buf1_reused.data_ptr() == ptr1
    with torch.musa.stream(s2):
        with pool.acquire(device, 1024):
            assert pool.cached_count == 2 and pool.total_bytes == 2048
        # Growing s2 past remaining budget evicts idle s1 before allocation.
        with pool.acquire(device, 1536):
            assert pool.total_bytes == 1536 and pool.cached_count == 1
        # Oversized request bypasses caching instead of exceeding max_bytes.
        with pool.acquire(device, 4096) as oversized:
            assert oversized.numel() == 4096
            assert pool.total_bytes <= pool.max_bytes
    pool.clear()
    assert pool.total_bytes == 0 and pool.cached_count == 0


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_MTHREADS and SUPPORTED), reason="Requires MThreads dense FP8 MLA"
)
def test_mthreads_dense_musa_graph():
    from flaggems_vllm.runtime.backend._mthreads.ops.flash_mla_with_kvcache_w8a8 import (
        _WORKSPACE_POOL,
    )

    torch.manual_seed(1715)
    device = flaggems_vllm.device
    batch, seq_q, heads, pages_per_seq = 8, 1, 64, 32
    total_pages = batch * pages_per_seq
    q = torch.randn((batch, seq_q, heads, 576), device=device, dtype=torch.bfloat16)
    cache = torch.randn((total_pages, 64, 1, 576), device=device, dtype=q.dtype) * 0.1
    table = torch.arange(total_pages, device=device, dtype=torch.int32).view(
        batch, pages_per_seq
    )
    lengths = torch.full((batch,), 1024, device=device, dtype=torch.int32)
    q8, qr, qs, _ = quantize_dense_fp8(q, dequantize=False, power_of_two=True)
    k8, kr, ks, _ = quantize_dense_fp8(cache, dequantize=False, power_of_two=True)
    out = torch.empty((batch, seq_q, heads, 512), device=device, dtype=q.dtype)
    lse = torch.empty((batch, heads, seq_q), device=device, dtype=torch.float32)
    # Warm up Triton compilation before graph capture.
    flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True, out=out, lse=lse
    )
    torch.musa.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        flaggems_vllm.flash_mla_with_kvcache_w8a8(
            q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True, out=out, lse=lse
        )
    # Clearing the shared pool verifies captured graph memory is isolated from pool evictions.
    _WORKSPACE_POOL.clear()
    lengths[0] = 321
    lengths[3] = 2048
    graph.replay()
    torch.musa.synchronize()
    assert_dense_w8a8_close(
        (out, lse),
        torch_w8a8_reference(q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True),
    )


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_MTHREADS and SUPPORTED), reason="Requires MThreads dense FP8 MLA"
)
def test_mthreads_dense_fallback_path():
    torch.manual_seed(1716)
    device = flaggems_vllm.device
    batch, seq_q, heads, pages_per_seq = 4, 2, 8, 4
    total_pages = batch * pages_per_seq
    q = torch.randn((batch, seq_q, heads, 576), device=device, dtype=torch.bfloat16)
    cache = torch.randn((total_pages, 64, 1, 576), device=device, dtype=q.dtype) * 0.1
    table = torch.arange(total_pages, device=device, dtype=torch.int32).view(
        batch, pages_per_seq
    )
    lengths = torch.tensor([0, 17, 128, 200], device=device, dtype=torch.int32)
    q8, qr, qs, _ = quantize_dense_fp8(q, dequantize=False, power_of_two=True)
    k8, kr, ks, _ = quantize_dense_fp8(cache, dequantize=False, power_of_two=True)
    actual = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True
    )
    assert_dense_w8a8_close(
        actual,
        torch_w8a8_reference(q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True),
    )


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_MTHREADS and SUPPORTED), reason="Requires MThreads dense FP8 MLA"
)
@pytest.mark.parametrize("varlen", (False, True))
def test_mthreads_dense_fp32_dequant_benchmark_distribution(varlen):
    """Verify benchmark-like unscaled KV and non-power-of-two FP8 scales against FP32 reference."""
    torch.manual_seed(1720 + int(varlen))
    device = flaggems_vllm.device
    batch, seq_q, heads, pages_per_seq = 8, 2, 16, 64
    total_pages = batch * pages_per_seq
    q = torch.randn((batch, seq_q, heads, 576), device=device, dtype=torch.bfloat16)
    cache = torch.randn((total_pages, 64, 1, 576), device=device, dtype=q.dtype)
    table = torch.arange(total_pages, device=device, dtype=torch.int32).view(
        batch, pages_per_seq
    )
    if varlen:
        host_lengths = [65, 191, 513, 1023, 2047, 2500, 3585, 4095]
    else:
        host_lengths = [4096] * batch
    lengths = torch.tensor(host_lengths, device=device, dtype=torch.int32)
    for row, length in enumerate(host_lengths):
        cache.view(batch, pages_per_seq * 64, 1, 576)[row, length:] = float("nan")
    q8, qr, qs, _ = quantize_dense_fp8(q, dequantize=False, power_of_two=False)
    k8, kr, ks, _ = quantize_dense_fp8(cache, dequantize=False, power_of_two=False)
    actual = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True
    )
    expected = torch_w8a8_reference(
        q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True
    )
    assert_dense_w8a8_close(actual, expected)


def assert_ascend_dense_close(out, lse, expected, expected_lse, *, atol=0.15):
    assert out.dtype == torch.bfloat16
    assert_w8a8_output_close(out.float(), to_reference(expected), atol=atol)
    # torch.logsumexp returns -inf on empty rows. FlashMLA specifies +inf.
    expected_lse = expected_lse.masked_fill(torch.isneginf(expected_lse), torch.inf)
    gems_assert_close(
        lse, to_reference(expected_lse), torch.float32, atol=2e-4, rtol=1.3e-6
    )


ASCEND_WINDOW_CASES = (
    [(16, 1, True), (64, 2, True)]
    if cfg.QUICK_MODE
    else [
        (16, 1, True),
        (16, 2, False),
        (32, 1, True),
        (64, 1, True),
        (64, 2, True),
        (128, 2, True),
    ]
)
SPLIT_COUNTS = [1, 4] if cfg.QUICK_MODE else [1, 2, 4, 8, 16]


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_ASCEND and SUPPORTED), reason="Requires Ascend910B INT8 MLA backend"
)
@pytest.mark.parametrize("seq_q,causal", [(1, True), (2, True), (2, False)])
@pytest.mark.parametrize("heads", (16, 32))
def test_dense_decode_ascend(seq_q, causal, heads):
    torch.manual_seed(45)
    device = flaggems_vllm.device
    batch = 3
    q, qr, qs, _ = quantize_dense_int8(
        torch.randn(batch, seq_q, heads, 576, dtype=torch.bfloat16, device=device),
        dequantize=False,
        power_of_two=False,
    )
    k, kr, ks, _ = quantize_dense_int8(
        torch.randn(5, 64, 1, 576, dtype=torch.bfloat16, device=device),
        dequantize=False,
        power_of_two=False,
    )
    table = torch.tensor([[3, 0], [4, 2], [1, 0]], dtype=torch.int32, device=device)
    lengths = torch.tensor([121, 65, 0], dtype=torch.int32, device=device)
    kr[2, 1:] = float("nan")
    ks[2, 1:] = float("nan")
    actual, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q, qr, k, kr, qs, ks, table, lengths, 512, causal=causal
    )
    query = torch.cat((q.float(), qr.float()), -1) * qs
    cache = torch.cat((k.float(), kr.float()), -1) * ks
    expected, expected_lse = torch_reference(
        query, cache, table, lengths, 512, causal=causal
    )
    assert_ascend_dense_close(actual, lse, expected, expected_lse, atol=OUTPUT_ATOL)

    empty_table = torch.empty((batch, 0), dtype=torch.int32, device=device)
    zero_lengths = torch.zeros((batch,), dtype=torch.int32, device=device)
    empty_out, empty_lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q, qr, k, kr, qs, ks, empty_table, zero_lengths, 512, causal=causal
    )
    gems_assert_close(
        empty_out,
        to_reference(torch.zeros_like(empty_out)),
        empty_out.dtype,
        atol=OUTPUT_ATOL,
    )
    gems_assert_equal(
        torch.isposinf(empty_lse),
        to_reference(torch.ones_like(empty_lse, dtype=torch.bool)),
    )


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_ASCEND and SUPPORTED), reason="Requires Ascend910B INT8 MLA backend"
)
@pytest.mark.parametrize("heads,seq_q,causal", ASCEND_WINDOW_CASES)
def test_dense_decode_ascend_paged_windows(heads, seq_q, causal):
    torch.manual_seed(45)
    device = flaggems_vllm.device
    batch = 4 if cfg.QUICK_MODE else 25
    q, qr, qs, _ = quantize_dense_int8(
        torch.randn(batch, seq_q, heads, 576, dtype=torch.bfloat16, device=device),
        dequantize=False,
        power_of_two=False,
    )
    k, kr, ks, _ = quantize_dense_int8(
        torch.randn(32, 64, 1, 576, dtype=torch.bfloat16, device=device),
        dequantize=False,
        power_of_two=False,
    )
    table = torch.randint(0, 32, (batch, 13), dtype=torch.int32, device=device)
    base_lengths = [0, 1, 385, 769]
    host_lengths = (base_lengths * ((batch + 3) // 4))[:batch]
    lengths = torch.tensor(host_lengths, dtype=torch.int32, device=device)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    lse = torch.empty(batch, heads, seq_q, dtype=torch.float32, device=device)
    actual, actual_lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q, qr, k, kr, qs, ks, table, lengths, 512, causal=causal, out=out, lse=lse
    )
    query = torch.cat((q.float(), qr.float()), -1) * qs
    cache = torch.cat((k.float(), kr.float()), -1) * ks
    expected, expected_lse = torch_reference(
        query, cache, table, lengths, 512, causal=causal
    )
    assert actual is out and actual_lse is lse
    assert_ascend_dense_close(out, lse, expected, expected_lse, atol=WINDOW_ATOL)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_ASCEND and SUPPORTED), reason="Requires Ascend910B INT8 MLA backend"
)
def test_dense_decode_ascend_peaked_and_outlier_scale():
    device = flaggems_vllm.device
    q = torch.zeros((1, 1, 16, 512), dtype=torch.int8, device=device)
    qr = torch.zeros((1, 1, 16, 64), dtype=torch.bfloat16, device=device)
    q[:, :, :, 0] = 100
    qs = torch.ones((1, 1, 16, 1), dtype=torch.float32, device=device)
    table = torch.arange(7, dtype=torch.int32, device=device).view(1, 7)
    lengths = torch.tensor([384], dtype=torch.int32, device=device)

    k = torch.zeros((7, 64, 1, 512), dtype=torch.int8, device=device)
    kr = torch.zeros((7, 64, 1, 64), dtype=torch.bfloat16, device=device)
    ks = torch.ones((7, 64, 1, 1), dtype=torch.float32, device=device)
    k[0, 0, 0, 0] = 100
    k[:, :, 0, 1] = 100
    k[0, 0, 0, 1] = -100
    actual, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q, qr, k, kr, qs, ks, table, lengths, 512, softmax_scale=0.00056, causal=True
    )
    expected, expected_lse = torch_reference(
        torch.cat((q.float(), qr.float()), -1) * qs,
        torch.cat((k.float(), kr.float()), -1) * ks,
        table,
        lengths,
        512,
        softmax_scale=0.00056,
        causal=True,
    )
    assert_ascend_dense_close(actual, lse, expected, expected_lse)

    k.zero_()
    k[:, :, 0, 1] = 100
    k[0, 0, 0, 1] = -100
    ks.fill_(0.05)
    ks[0, 0, 0, 0] = 20.0
    actual_s, lse_s = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q, qr, k, kr, qs, ks, table, lengths, 512, causal=True
    )
    expected_s, expected_lse_s = torch_reference(
        torch.cat((q.float(), qr.float()), -1) * qs,
        torch.cat((k.float(), kr.float()), -1) * ks,
        table,
        lengths,
        512,
        causal=True,
    )
    assert_ascend_dense_close(actual_s, lse_s, expected_s, expected_lse_s, atol=0.1)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_ASCEND and SUPPORTED), reason="Requires Ascend910B INT8 MLA backend"
)
@pytest.mark.parametrize("splits", SPLIT_COUNTS)
def test_dense_decode_ascend_split_kv(splits):
    torch.manual_seed(45)
    device = flaggems_vllm.device
    q, qr, qs, _ = quantize_dense_int8(
        torch.randn(3, 2, 16, 576, dtype=torch.bfloat16, device=device),
        dequantize=False,
        power_of_two=False,
    )
    k, kr, ks, _ = quantize_dense_int8(
        torch.randn(7, 64, 576, dtype=torch.bfloat16, device=device),
        dequantize=False,
        power_of_two=False,
    )
    table = torch.tensor(
        [[6, 1, 3, 0, 1, 5, 2]], device=device, dtype=torch.int32
    ).repeat(3, 1)
    lengths = torch.tensor([0, 1, 385], device=device, dtype=torch.int32)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    lse = torch.empty(3, 16, 2, device=device)
    result = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q,
        qr,
        k,
        kr,
        qs,
        ks,
        table,
        lengths,
        num_splits=splits,
        softmax_scale=0.03125,
        causal=True,
        out=out,
        lse=lse,
    )
    expected, logs = torch_reference(
        torch.cat((q.float(), qr.float()), -1) * qs,
        torch.cat((k.float(), kr.float()), -1) * ks,
        table,
        lengths,
        512,
        softmax_scale=0.03125,
        causal=True,
    )
    assert result[0] is out and result[1] is lse
    assert_ascend_dense_close(out, lse, expected, logs, atol=OUTPUT_ATOL)


def ascend_three_chunk_inputs(batch, heads, scale):
    # Two small exponential terms round in the same direction when accumulated
    # into 1.0 in FP16. Repeating the three chunks exposes the LSE error.
    device = flaggems_vllm.device
    q = torch.zeros((batch, 1, heads, 512), dtype=torch.int8)
    q[..., 0] = 1
    k = torch.zeros((48, 64, 1, 512), dtype=torch.int8)
    k.view(8, 384, 512)[:, 128:, 0] = -1
    tensors = (
        q.to(device),
        torch.zeros((*q.shape[:-1], 64), dtype=torch.bfloat16, device=device),
        k.to(device),
        torch.zeros((*k.shape[:-1], 64), dtype=torch.bfloat16, device=device),
        torch.ones((*q.shape[:-1], 1), dtype=torch.float32, device=device),
        torch.ones((*k.shape[:-1], 1), dtype=torch.float32, device=device),
    )
    mass = 2 * math.exp(-scale)
    output = torch.zeros(q.shape, dtype=torch.float32, device=device)
    output[..., 0] = -mass / (1 + mass)
    lse = torch.full(
        (batch, heads, 1),
        math.log(1024 * (1 + mass)),
        dtype=torch.float32,
        device=device,
    )
    return tensors, output, lse


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_ASCEND and SUPPORTED), reason="Requires Ascend INT8 dense MLA"
)
@pytest.mark.parametrize("scale", [7.6, 0.88])
def test_dense_decode_ascend_three_chunk_lse(scale):
    args, expected, expected_lse = ascend_three_chunk_inputs(1, 128, scale)
    table = torch.arange(48, dtype=torch.int32, device=flaggems_vllm.device).view(1, 48)
    lengths = torch.tensor([3072], dtype=torch.int32, device=flaggems_vllm.device)
    out, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        *args, table, lengths, softmax_scale=scale
    )
    assert_ascend_dense_close(out, lse, expected, expected_lse)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_ASCEND and SUPPORTED), reason="Requires Ascend INT8 dense MLA"
)
@pytest.mark.parametrize(
    "batch,seq_q,heads,varlen",
    [
        (8, 1, 128, False),
        (8, 1, 128, True),
        (8, 2, 64, True),
        (6, 2, 128, True),
    ],
)
def test_dense_decode_ascend_long_random_varlen(batch, seq_q, heads, varlen):
    """Randomized accuracy on n >= 3072 covering use_grp_fast, PV_DB4, S=2, varlen, and per-step Flags."""
    torch.manual_seed(2026 + heads + seq_q)
    device = flaggems_vllm.device
    max_pages = 64  # 4096 tokens >= 3072
    total_pages = batch * max_pages
    q, qr, qs, _ = quantize_dense_int8(
        torch.randn(batch, seq_q, heads, 576, dtype=torch.bfloat16, device=device),
        dequantize=False,
        power_of_two=False,
    )
    k, kr, ks, _ = quantize_dense_int8(
        torch.randn(total_pages, 64, 1, 576, dtype=torch.bfloat16, device=device),
        dequantize=False,
        power_of_two=False,
    )
    table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
        batch, max_pages
    )
    if varlen:
        base_lens = [3072, 3457, 4096, 1537, 3840, 0, 1, 3201]
        lengths = torch.tensor(base_lens[:batch], dtype=torch.int32, device=device)
    else:
        lengths = torch.full((batch,), 4096, dtype=torch.int32, device=device)
    actual, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q, qr, k, kr, qs, ks, table, lengths, 512, causal=True
    )
    query = torch.cat((q.float(), qr.float()), -1) * qs
    cache = torch.cat((k.float(), kr.float()), -1) * ks
    expected, expected_lse = torch_reference(
        query, cache, table, lengths, 512, causal=True
    )
    assert_ascend_dense_close(actual, lse, expected, expected_lse, atol=WINDOW_ATOL)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (IS_ASCEND and SUPPORTED), reason="Requires Ascend INT8 dense MLA"
)
def test_dense_decode_ascend_late_spike_and_large_kscale():
    """Verify use_grp_fast peaked fallback and FP32 step_t overflow guard (k_scale > 508)."""
    device = flaggems_vllm.device
    torch.manual_seed(77)
    pages = 54  # 3456 tokens (9 windows of 384)
    q, qr, qs, _ = quantize_dense_int8(
        torch.randn(2, 1, 128, 576, dtype=torch.bfloat16, device=device),
        dequantize=False,
        power_of_two=False,
    )
    k, kr, ks, _ = quantize_dense_int8(
        torch.randn(pages, 64, 1, 576, dtype=torch.bfloat16, device=device),
        dequantize=False,
        power_of_two=False,
    )
    # Place a sharp attention spike in window 7 (after earlier flat windows enabled use_grp_fast)
    # and scale k_scale > 600 so step_t = ks_max * 16384 / 127 exceeds FP16 max (65504).
    k[44, 5, 0] = q[0, 0, 0]
    kr[44, 5, 0] = qr[0, 0, 0]
    ks.fill_(640.0)
    k.clamp_(-2, 2)
    kr.mul_(1e-3)
    qs.fill_(0.02)
    table = (
        torch.arange(pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .repeat(2, 1)
        .contiguous()
    )
    lengths = torch.tensor([3456, 3200], dtype=torch.int32, device=device)
    actual, lse = flaggems_vllm.flash_mla_with_kvcache_w8a8(
        q, qr, k, kr, qs, ks, table, lengths, 512, causal=True
    )
    assert torch.isfinite(actual).all() and torch.isfinite(lse).all()
    query = torch.cat((q.float(), qr.float()), -1) * qs
    cache = torch.cat((k.float(), kr.float()), -1) * ks
    expected, expected_lse = torch_reference(
        query, cache, table, lengths, 512, causal=True
    )
    assert_ascend_dense_close(actual, lse, expected, expected_lse, atol=0.15)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(not (IS_PPU and SUPPORTED), reason="Requires PPU dense INT8 MLA")
def test_ppu_dense_workspace_cap_and_cuda_graph(monkeypatch):
    """Verify unified workspace cap across explicit num_splits, fallback, and CUDA Graph."""
    ppu_mla = import_module(PPU_MLA_MODULE)
    device = flaggems_vllm.device

    # 1) B=128, Q=2, H=128 with explicit num_splits=16 must stay <= MAX_DENSE_WORKSPACE_BYTES (64 MiB).
    torch.manual_seed(1734)
    batch, queries, heads, pages_per_seq = 128, 2, 128, 64
    q_big = torch.randn(
        (batch, queries, heads, 576), device=device, dtype=torch.bfloat16
    )
    cache_small = (
        torch.randn((pages_per_seq, 64, 1, 576), device=device, dtype=q_big.dtype) * 0.1
    )
    table_big = (
        torch.arange(pages_per_seq, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(batch, pages_per_seq)
        .contiguous()
    )
    lengths_big = torch.full(
        (batch,), pages_per_seq * 64, device=device, dtype=torch.int32
    )
    q8_b, qr_b, qs_b, _ = quantize_dense_int8(
        q_big, dequantize=False, power_of_two=False
    )
    k8_b, kr_b, ks_b, _ = quantize_dense_int8(
        cache_small, dequantize=False, power_of_two=False
    )
    handle_big, _ = ppu_mla.prepare_flash_mla_with_kvcache_w8a8(
        q8_b,
        qr_b,
        k8_b,
        kr_b,
        qs_b,
        ks_b,
        table_big,
        lengths_big,
        512,
        causal=True,
        num_splits=16,
        run_initial=False,
    )
    assert handle_big.workspace_bytes <= ppu_mla.MAX_DENSE_WORKSPACE_BYTES
    assert handle_big.part_acc.data_ptr() == handle_big.rep_part_o.data_ptr()
    handle_big.unbind()

    # 2) Tight workspace caps (2 MiB, 256 KiB unsplit/direct-repair, and 1 KiB -> 0-byte fallback).
    batch, queries, heads, pages_per_seq = 8, 2, 64, 16
    total_pages = batch * pages_per_seq
    q = torch.randn((batch, queries, heads, 576), device=device, dtype=torch.bfloat16)
    cache = torch.randn((total_pages, 64, 1, 576), device=device, dtype=q.dtype) * 0.1
    table = torch.arange(total_pages, device=device, dtype=torch.int32).view(
        batch, pages_per_seq
    )
    lengths = torch.tensor(
        [0, 1, 63, 129, 256, 512, 769, 1024], device=device, dtype=torch.int32
    )
    q8, qr, qs, _ = quantize_dense_int8(q, dequantize=False, power_of_two=False)
    k8, kr, ks, _ = quantize_dense_int8(cache, dequantize=False, power_of_two=False)
    expected = torch_w8a8_reference(
        q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True, return_fp32=True
    )
    for cap_bytes, expect_tle in (
        (2 * 1024 * 1024, True),
        (256 * 1024, True),
        (1024, False),
    ):
        monkeypatch.setattr(ppu_mla, "MAX_DENSE_WORKSPACE_BYTES", cap_bytes)
        handle_cap, actual_cap = ppu_mla.prepare_flash_mla_with_kvcache_w8a8(
            q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True, num_splits=16
        )
        assert handle_cap.use_tle is expect_tle
        assert handle_cap.workspace_bytes <= cap_bytes
        if not expect_tle:
            assert handle_cap.workspace_bytes == 0
        assert_dense_w8a8_close(actual_cap, expected)
        handle_cap.unbind()

    # 3) Shared workspace is safe under CUDA Graph capture and mutated-length replay.
    monkeypatch.undo()
    out = torch.empty((batch, queries, heads, 512), device=device, dtype=q.dtype)
    lse = torch.empty((batch, heads, queries), device=device, dtype=torch.float32)
    handle_g, _ = ppu_mla.prepare_flash_mla_with_kvcache_w8a8(
        q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True, out=out, lse=lse
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        handle_g(out=out, lse=lse)
    lengths[0] = 65
    lengths[1] = 0
    lengths[3] = 1024
    graph.replay()
    torch.cuda.synchronize()
    expected_g = torch_w8a8_reference(
        q8, qr, k8, kr, qs, ks, table, lengths, 512, causal=True, return_fp32=True
    )
    assert_dense_w8a8_close((out, lse), expected_g)
    handle_g.unbind()
