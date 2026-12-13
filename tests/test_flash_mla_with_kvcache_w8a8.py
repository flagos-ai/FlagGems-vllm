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
from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import HAS_TLE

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
# Adaptive error-guarded P7 with unified 15-bit P15 repair (and unconditional
# dual-limb P15 in the pure-Triton fallback) keeps output error well within 0.15
# while keeping softmax LSE within 2e-4.
INT8_OUTPUT_ATOL = 0.15
SUPPORTED = (
    HAS_TLE and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
)
PPU_MLA_MODULE = "flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_w8a8"
CUSTOMIZED_OPS = dict(flaggems_vllm.runtime.backend.get_customized_ops())
PPU_MLA_SUPPORTED = (
    "flash_mla_with_kvcache_w8a8" in CUSTOMIZED_OPS
    and CUSTOMIZED_OPS["flash_mla_with_kvcache_w8a8"].__module__ == PPU_MLA_MODULE
)


def quantize_dense_mla(
    x,
    *,
    max_val,
    dtype,
    rope_dtype,
    dequantize=True,
    power_of_two=False,
    native_dtype=torch.bfloat16,
):
    scale = x[..., :512].float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / max_val
    if power_of_two:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    scaled = x[..., :512].float() / scale
    if dtype == torch.int8:
        nope = scaled.round().clamp(-127, 127).to(torch.int8)
    else:
        nope = scaled.to(dtype)
    rope = (x[..., 512:].float() / scale).to(rope_dtype)
    if dequantize:
        native = torch.cat((nope.float(), rope.float()), -1) * scale
        if native_dtype is not None:
            native = native.to(native_dtype)
    else:
        native = None
    return nope, rope, scale, native


def quantize_dense_fp8(x, *, dequantize=True, power_of_two=False):
    return quantize_dense_mla(
        x,
        max_val=448.0,
        dtype=torch.float8_e4m3fn,
        rope_dtype=torch.bfloat16,
        dequantize=dequantize,
        power_of_two=power_of_two,
        native_dtype=torch.bfloat16,
    )


def quantize_dense_int8(
    x, *, dequantize=True, power_of_two=False, native_dtype=torch.float32
):
    return quantize_dense_mla(
        x,
        max_val=127.0,
        dtype=torch.int8,
        rope_dtype=x.dtype,
        dequantize=dequantize,
        power_of_two=power_of_two,
        native_dtype=native_dtype,
    )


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
    scale = dim**-0.5 if softmax_scale is None else softmax_scale
    page_size = k_cache.shape[1]
    out_dtype = torch.float32 if return_fp32 else q.dtype
    output = torch.zeros(
        (batch, queries, heads, head_dim_v), dtype=out_dtype, device=q.device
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
        else:
            pass
        scores = scores.masked_fill(~allowed[:, None, :], -torch.inf)
        probabilities = torch.where(allowed[:, None, :], scores.softmax(-1), 0)
        row_output = torch.einsum("qhn,nd->qhd", probabilities, cache[:, :head_dim_v])
        output[row] = row_output if return_fp32 else row_output.to(q.dtype)
        lse[row] = torch.logsumexp(scores, -1).transpose(0, 1)
    return output, lse


def vllm_reference(q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs):
    metadata, _ = cuda_get_mla_metadata()
    return cuda_flash_mla(
        q, k_cache, block_table, cache_seqlens, head_dim_v, metadata, **kwargs
    )


def assert_dense_fp8_close(
    actual, reference, *, output_atol=OUTPUT_ATOL, output_rtol=None
):
    reference = tuple(to_reference(tensor) for tensor in reference)
    if reference[0].device.type == "cpu":
        actual = tuple(tensor.cpu() for tensor in actual)
    else:
        pass
    if reference[0].dtype == torch.float32:
        gems_assert_close(
            actual[0].float(),
            reference[0],
            torch.float32,
            atol=output_atol,
            rtol=output_rtol,
        )
    else:
        gems_assert_close(
            actual[0],
            reference[0],
            torch.bfloat16,
            atol=output_atol,
            rtol=output_rtol,
        )
    gems_assert_close(actual[1], reference[1], torch.float32, atol=2e-4)


REFERENCES = (
    (torch_reference, vllm_reference)
    if VLLM_AVAILABLE and not PPU_MLA_SUPPORTED
    else (torch_reference,)
)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (SUPPORTED or PPU_MLA_SUPPORTED),
    reason="FP8/INT8 MLA requires NVIDIA Hopper with TLE or PPU backend",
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
    if PPU_MLA_SUPPORTED:
        q_nope, q_rope, q_scale, native_q = quantize_dense_int8(q)
        k_nope, k_rope, k_scale, native_cache = quantize_dense_int8(cache)
    else:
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
    if PPU_MLA_SUPPORTED:
        expected = torch_reference(
            native_q,
            native_cache,
            table,
            lengths,
            head_dim_v,
            causal=True,
            return_fp32=True,
        )
        assert_dense_fp8_close(
            actual, expected, output_atol=INT8_OUTPUT_ATOL, output_rtol=0.01
        )
    else:
        expected = reference(
            native_q, native_cache, table, lengths, head_dim_v, causal=True
        )
        assert_dense_fp8_close(actual, expected)
