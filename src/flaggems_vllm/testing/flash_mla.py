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

"""Native references and fixture preparation for FlashMLA decode comparisons."""

from functools import partial

import torch

import flaggems_vllm


def native_api():
    if flaggems_vllm.vendor_name == "mthreads":
        from mate.flashmla import flash_mla_with_kvcache, get_mla_metadata
    elif flaggems_vllm.vendor_name in ("metax", "hygon"):
        from flash_mla import flash_mla_with_kvcache, get_mla_metadata
    else:
        from vllm.plugins import load_general_plugins

        load_general_plugins()
        from vllm.v1.attention.ops.flashmla import (
            flash_mla_with_kvcache,
            get_mla_metadata,
        )
    return flash_mla_with_kvcache, get_mla_metadata


def decode_fp8_cache(cache, dim):
    """Build the equivalent BF16 input for native implementations that require it."""
    pages, tokens = cache.shape[:2]
    raw = cache.view(torch.uint8)
    if dim == 512:
        paged = raw.reshape(pages, -1)
        data = paged[:, : tokens * 576].reshape(pages, tokens, 576)
        exponents = paged[:, tokens * 576 :].reshape(pages, tokens, 8)[..., :7]
        scales = torch.exp2(exponents.float() - 127)
        nope_dim, group, rope_offset = 448, 64, 448
    else:
        data = raw[:, :, 0, :]
        scales = data[..., 512:528].contiguous().view(torch.float32)
        nope_dim, group, rope_offset = 512, 128, 528
    nope = data[..., :nope_dim].contiguous().view(torch.float8_e4m3fn)
    nope = (nope.float().reshape(pages, tokens, -1, group) * scales[..., None]).flatten(
        -2
    )
    rope = data[..., rope_offset : rope_offset + 128].contiguous().view(torch.bfloat16)
    return torch.cat((nope.to(torch.bfloat16), rope), dim=-1).unsqueeze(2)


def prepare_native(q, cache, block_table, lengths, head_dim_v, **kwargs):
    """Return the native call with equivalent inputs and metadata ready for timing."""
    native, metadata = native_api()
    vendor = flaggems_vllm.vendor_name
    indices = kwargs.get("indices")
    if vendor == "metax" and indices is not None and kwargs.get("is_fp8_kvcache"):
        # C550 native sparse decode accepts a BF16 cache. Convert before timing.
        cache = decode_fp8_cache(cache, q.shape[-1])
        if kwargs.get("extra_k_cache") is not None:
            kwargs["extra_k_cache"] = decode_fp8_cache(
                kwargs["extra_k_cache"], q.shape[-1]
            )
        kwargs["is_fp8_kvcache"] = False
    if vendor == "mthreads":
        if indices is None:
            meta, splits = metadata(lengths, q.shape[1] * q.shape[2], cache.shape[2])
        else:
            extra = kwargs.get("extra_indices_in_kvcache")
            meta, splits = metadata(
                None,
                q.shape[1] * q.shape[2] // cache.shape[2],
                cache.shape[2],
                num_heads_q=q.shape[2],
                is_fp8_kvcache=True,
                topk=indices.shape[-1],
                extra_topk=extra.shape[-1] if extra is not None else None,
                q=q,
                bs=q.shape[0],
                topk_length=kwargs.get("topk_length"),
                extra_topk_length=kwargs.get("extra_topk_length"),
            )
        kwargs.pop("out", None)
    else:
        meta, splits = metadata()
        if vendor == "hygon":
            kwargs.pop("out", None)
    return partial(
        native, q, cache, block_table, lengths, head_dim_v, meta, splits, **kwargs
    )


FP8_MAX = 448.0


def generate_v32_fp8_kv_cache(
    num_pages,
    page_block_size,
    h_k=1,
    d_nope=512,
    d_rope=64,
    device=flaggems_vllm.device,
    scale_fmt=None,
):
    """Generate V32 FP8 KV cache: 512 FP8 + 4 FP32 scales + 64 BF16.

    scale_fmt "ue8m0" rounds every scale up to a power of two, the way
    indexer_k_quant_and_cache does, so that the format the caller promises
    matches the cache.
    """
    total_tokens = num_pages * page_block_size

    nope_data = (
        torch.randn(total_tokens, h_k, d_nope, dtype=torch.bfloat16, device=device)
        * 0.1
    )
    nope_flat = nope_data.reshape(-1, d_nope)
    groups = nope_flat.reshape(-1, 4, 128)
    scales = groups.float().abs().amax(dim=-1) / FP8_MAX
    scales = scales.clamp(min=1e-12)
    if scale_fmt == "ue8m0":
        scales = torch.exp2(torch.ceil(torch.log2(scales)))
    quantized = (groups.float() / scales[:, :, None]).clamp(-FP8_MAX, FP8_MAX)
    fp8_data = quantized.reshape(-1, d_nope).to(torch.float8_e4m3fn)

    rope_data = (
        torch.randn(total_tokens, h_k, d_rope, dtype=torch.bfloat16, device=device)
        * 0.1
    )

    kv_cache = torch.zeros(
        num_pages, page_block_size, h_k, 656, dtype=torch.uint8, device=device
    )
    kv_cache[:, :, :, :512] = fp8_data.view(torch.uint8).reshape(
        num_pages, page_block_size, h_k, 512
    )
    kv_cache[:, :, :, 512:528] = (
        scales.reshape(num_pages, page_block_size, h_k, 4)
        .to(torch.float32)
        .view(torch.uint8)
        .reshape(num_pages, page_block_size, h_k, 16)
    )
    kv_cache[:, :, :, 528:656] = (
        rope_data.reshape(num_pages, page_block_size, h_k, d_rope)
        .view(torch.uint8)
        .reshape(num_pages, page_block_size, h_k, 128)
    )
    return kv_cache


def generate_model1_fp8_kv_cache(
    num_pages,
    page_block_size,
    h_k=1,
    d_nope=448,
    d_rope=64,
    device=flaggems_vllm.device,
):
    """Generate MODEL1 page-oriented cache: page data first, then E8M0 scales."""
    assert h_k == 1, "FlashMLA sparse decode currently supports h_k == 1"
    total_tokens = num_pages * page_block_size
    token_data_bytes = d_nope + d_rope * 2
    scale_bytes = 8

    nope_data = (
        torch.randn(total_tokens, d_nope, dtype=torch.bfloat16, device=device) * 0.1
    )
    groups = nope_data.reshape(total_tokens, 7, 64).float()
    block_max = torch.clamp(groups.abs().amax(dim=-1), min=1e-4)
    exponent = torch.ceil(torch.log2(block_max / FP8_MAX))
    scales = torch.exp2(exponent)
    fp8_data = (
        torch.clamp(groups / scales[:, :, None], -FP8_MAX, FP8_MAX)
        .reshape(total_tokens, d_nope)
        .to(torch.float8_e4m3fn)
    )

    rope_data = (
        torch.randn(total_tokens, d_rope, dtype=torch.bfloat16, device=device) * 0.1
    )
    data_bytes = torch.empty(
        total_tokens, token_data_bytes, dtype=torch.uint8, device=device
    )
    data_bytes[:, :d_nope] = fp8_data.view(torch.uint8).reshape(total_tokens, d_nope)
    data_bytes[:, d_nope:] = rope_data.view(torch.uint8).reshape(total_tokens, 128)

    encoded_scales = torch.zeros(
        total_tokens, scale_bytes, dtype=torch.uint8, device=device
    )
    encoded_scales[:, :7] = torch.clamp(exponent + 127.0, 0, 255).to(torch.uint8)

    kv_cache = torch.zeros(
        num_pages, page_block_size, h_k, 584, dtype=torch.uint8, device=device
    )
    page_flat = kv_cache.view(num_pages, -1)
    page_flat[:, : page_block_size * token_data_bytes] = data_bytes.reshape(
        num_pages, page_block_size * token_data_bytes
    )
    page_flat[:, page_block_size * token_data_bytes :] = encoded_scales.reshape(
        num_pages, page_block_size * scale_bytes
    )
    return kv_cache
