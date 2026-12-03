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

import pytest
import torch

import flaggems_vllm

from .accuracy_utils import gems_assert_close, to_reference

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
IS_HCU = flaggems_vllm.vendor_name == "hygon"
if IS_HCU:
    from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_w8a8 import (
        HAS_TLE,
        TLE_DISABLED_REASON,
    )
else:
    from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import HAS_TLE

    TLE_DISABLED_REASON = "Requires Hopper GPU with FlagTree TLE"

SUPPORTED = (
    torch.cuda.is_available()
    and HAS_TLE
    and (IS_HCU or torch.cuda.get_device_capability()[0] == 9)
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


def _quantize_dense_int8_chunk(x, *, dequantize=True):
    scale = x[..., :512].float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
    scale = torch.exp2(torch.ceil(torch.log2(scale)))
    nope = (x[..., :512].float() / scale).round().to(torch.int8)
    rope = (x[..., 512:].float() / scale).to(torch.bfloat16)
    if dequantize:
        native = (torch.cat((nope.float(), rope.float()), -1) * scale).to(
            torch.bfloat16
        )
    else:
        native = None
    return nope, rope, scale, native


def quantize_dense_int8(x, *, dequantize=True):
    """Per-row INT8 quantization using power-of-two scales for exp2 requant."""
    # Chunk >512 MiB caches to bound peak memory and avoid 32-bit gather limits.
    if x.nbytes <= (512 << 20):
        return _quantize_dense_int8_chunk(x, dequantize=dequantize)
    chunks = x.split(1024)
    first = _quantize_dense_int8_chunk(chunks[0], dequantize=dequantize)
    result = tuple(
        None if tensor is None else tensor.new_empty((len(x), *tensor.shape[1:]))
        for tensor in first
    )
    for index, chunk in enumerate(chunks):
        pieces = (
            first
            if index == 0
            else _quantize_dense_int8_chunk(chunk, dequantize=dequantize)
        )
        for dest, data in zip(result, pieces):
            if dest is not None:
                dest.narrow(0, index * 1024, len(chunk)).copy_(data)
    return result


quantize_dense = quantize_dense_int8 if IS_HCU else quantize_dense_fp8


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


def assert_dense_w8a8_close(actual, reference):
    reference = tuple(to_reference(tensor) for tensor in reference)
    if reference[0].device.type == "cpu":
        actual = tuple(tensor.cpu() for tensor in actual)
    else:
        pass
    gems_assert_close(actual[0], reference[0], torch.bfloat16, atol=OUTPUT_ATOL)
    gems_assert_close(actual[1], reference[1], torch.float32, atol=2e-4)


# vLLM's baseline is the NVIDIA FP8 kernel; on Hygon use the torch reference.
REFERENCES = (
    (torch_reference, vllm_reference)
    if VLLM_AVAILABLE and not IS_HCU
    else (torch_reference,)
)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not SUPPORTED, reason=f"W8A8 MLA unsupported: {TLE_DISABLED_REASON}"
)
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
    quantize_dense = quantize_dense_int8 if IS_HCU else quantize_dense_fp8
    q_nope, q_rope, q_scale, native_q = quantize_dense(q)
    k_nope, k_rope, k_scale, native_cache = quantize_dense(cache)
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
    assert_dense_w8a8_close(actual, expected)
