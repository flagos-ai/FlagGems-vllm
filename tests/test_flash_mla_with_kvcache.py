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

"""
Tests for flash_mla_with_kvcache Triton implementation.
Uses the CUDA FlashMLA implementation from vLLM as ground truth.
"""

import math
from functools import partial

import pytest
import torch

import flaggems_vllm
from benchmark.base import do_bench_cudagraph
from benchmark.test_flash_mla_with_kvcache import (
    _native_available,
    bw1101_model1_params,
    make_bw1101_model1_input,
)
from flaggems_vllm.ops.flash_mla_with_kvcache import (
    FlashMLASchedMeta,
)
from flaggems_vllm.ops.flash_mla_with_kvcache import (
    get_mla_metadata as triton_get_mla_metadata,
)

from . import conftest as cfg
from .accuracy_utils import gems_assert_close, gems_assert_equal, to_reference

# The operator as registered, so a backend that replaces it is what is tested.
triton_flash_mla = flaggems_vllm.flash_mla_with_kvcache

DEVICE = flaggems_vllm.device
CUDA_AVAILABLE = flaggems_vllm.runtime.torch_device_fn.is_available()
FP8_MAX = 448.0


def _native_api():
    if flaggems_vllm.vendor_name == "mthreads":
        from mate.flashmla import flash_mla_with_kvcache, get_mla_metadata
    elif flaggems_vllm.vendor_name in ("metax", "hygon"):
        from flash_mla import flash_mla_with_kvcache, get_mla_metadata
    else:
        from vllm.v1.attention.ops.flashmla import (
            flash_mla_with_kvcache,
            get_mla_metadata,
        )
    return flash_mla_with_kvcache, get_mla_metadata


try:
    _native_api()
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False


def _decode_fp8_cache(cache, dim):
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


def _prepare_native(q, cache, block_table, lengths, head_dim_v, **kwargs):
    """Return the native call with equivalent inputs and metadata ready."""
    native, metadata = _native_api()
    vendor = flaggems_vllm.vendor_name
    indices = kwargs.get("indices")
    if vendor == "metax" and indices is not None and kwargs.get("is_fp8_kvcache"):
        # C550 native sparse decode accepts a BF16 cache.
        cache = _decode_fp8_cache(cache, q.shape[-1])
        if kwargs.get("extra_k_cache") is not None:
            kwargs["extra_k_cache"] = _decode_fp8_cache(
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


def generate_v32_fp8_kv_cache(
    num_pages,
    page_block_size,
    h_k=1,
    d_nope=512,
    d_rope=64,
    device=DEVICE,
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
    num_pages, page_block_size, h_k=1, d_nope=448, d_rope=64, device=DEVICE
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


def check_close(triton_out, cuda_out, name, cos_threshold=0.99):
    diff = (triton_out.float() - cuda_out.float()).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    cos_sim = torch.nn.functional.cosine_similarity(
        triton_out.float().flatten(), cuda_out.float().flatten(), dim=0
    ).item()
    print(
        f"  {name}: max_diff={max_diff:.6f}, "
        f"mean_diff={mean_diff:.6f}, cos_sim={cos_sim:.8f}"
    )
    assert cos_sim > cos_threshold, f"{name} cosine similarity too low: {cos_sim}"


def _run_cuda(q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs):
    return _prepare_native(
        q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs
    )()


def _run_triton(q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs):
    triton_meta, _ = triton_get_mla_metadata()
    return triton_flash_mla(
        q, k_cache, block_table, cache_seqlens, head_dim_v, triton_meta, **kwargs
    )


NVIDIA_HOPPER_SUPPORTED = flaggems_vllm.vendor_name != "nvidia" or (
    CUDA_AVAILABLE and torch.cuda.get_device_capability()[0] == 9
)

pytestmark = pytest.mark.flash_mla_with_kvcache


def requires_cuda_reference(mode):
    return pytest.mark.skipif(
        not (CUDA_AVAILABLE and NVIDIA_HOPPER_SUPPORTED and _native_available(mode)),
        reason=f"Native {mode} FlashMLA and a supported accelerator are required",
    )


requires_error_contract_env = pytest.mark.skipif(
    not (VLLM_AVAILABLE and CUDA_AVAILABLE),
    reason="vLLM FlashMLA and CUDA are required",
)
requires_fp8_kvcache_decoder = pytest.mark.skipif(
    not (
        CUDA_AVAILABLE
        and NVIDIA_HOPPER_SUPPORTED
        and flaggems_vllm.vendor_name in ("nvidia", "mthreads", "hygon", "metax")
    ),
    reason="Requires FP8 KV-cache FlashMLA decoder (Hopper SM90 on NVIDIA)",
)


# Twenty shapes per layout, taken from decode traces: GLM-5.2 runs V32 with 64
# heads, topk 2048 and 64-token pages, DeepSeek-V4 runs MODEL1 with 64 heads,
# topk 128 and an extra cache of 512 tokens in 64-token pages or 8192 in pages
# of 2. The batch sweep covers both sides of the partition counts the backends
# schedule with; the rest vary topk, page size and head count. num_pages only
# has to hold the tokens the indices point at, so it stays small.
V32_SHAPES = [
    # (batch, h_q, topk, page_block_size, num_pages)
    (1, 64, 2048, 64, 40),
    (2, 64, 2048, 64, 40),
    (4, 64, 2048, 64, 60),
    (8, 64, 2048, 64, 60),
    (16, 64, 2048, 64, 80),
    (19, 64, 2048, 64, 80),
    (20, 64, 2048, 64, 80),
    (21, 64, 2048, 64, 80),
    (32, 64, 2048, 64, 100),
    (40, 64, 2048, 64, 100),
    (64, 64, 2048, 64, 120),
    (80, 64, 2048, 64, 120),
    (128, 64, 2048, 64, 160),
    (5, 128, 2048, 64, 80),
    (2, 64, 64, 64, 50),
    (2, 128, 128, 64, 100),
    (4, 64, 512, 16, 200),
    (8, 64, 1024, 16, 120),
    (3, 64, 4096, 64, 200),
    (12, 64, 2048, 2, 1536),
]
MODEL1_SHAPES = [
    # (batch, h_q, topk, extra_topk, extra_page_block_size)
    (1, 64, 128, 0, 0),
    (2, 64, 128, 0, 0),
    (4, 64, 128, 0, 0),
    (8, 64, 128, 0, 0),
    (16, 64, 128, 0, 0),
    (20, 64, 128, 0, 0),
    (21, 64, 128, 0, 0),
    (32, 64, 128, 0, 0),
    (64, 64, 128, 0, 0),
    (128, 64, 128, 0, 0),
    (4, 64, 512, 0, 0),
    (2, 128, 128, 0, 0),
    (1, 64, 128, 512, 64),
    (8, 64, 128, 512, 64),
    (20, 64, 128, 512, 64),
    (40, 64, 128, 512, 64),
    (128, 64, 128, 512, 64),
    (1, 64, 128, 8192, 2),
    (8, 64, 128, 8192, 2),
    (64, 64, 128, 8192, 2),
]
if cfg.QUICK_MODE:
    V32_SHAPES = V32_SHAPES[::5]
    MODEL1_SHAPES = MODEL1_SHAPES[::5]


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.parametrize("scale_fmt", [None, "ue8m0"])
@pytest.mark.parametrize("batch,h_q,topk,page_block_size,num_pages", V32_SHAPES)
@requires_cuda_reference("sparse")
def test_sparse_decode_v32_fp8(batch, h_q, topk, page_block_size, num_pages, scale_fmt):
    """V32 sparse decode uses 656-byte FP8 cache and no dynamic topk.

    Both scale formats are run: the cache is quantized the way scale_fmt says
    and scale_fmt is passed along, so a backend that dequantizes a power of two
    differently is checked against the same reference.
    """
    print("\n=== test_sparse_decode_v32_fp8 ===")
    seq_q, d_qk = 1, 576
    head_dim_v = 512

    torch.manual_seed(42)
    q = torch.randn(batch, seq_q, h_q, d_qk, dtype=torch.bfloat16, device=DEVICE)
    kv_cache = generate_v32_fp8_kv_cache(
        num_pages, page_block_size, scale_fmt=scale_fmt
    )
    total_tokens = num_pages * page_block_size
    indices = torch.randint(
        0, total_tokens, (batch, seq_q, topk), dtype=torch.int32, device=DEVICE
    )
    attn_sink = torch.randn(h_q, dtype=torch.float32, device=DEVICE)

    cuda_out_buf = torch.empty(
        batch, seq_q, h_q, head_dim_v, dtype=torch.bfloat16, device=DEVICE
    )
    triton_out_buf = torch.empty_like(cuda_out_buf)
    cuda_out, cuda_lse = _run_cuda(
        q,
        kv_cache,
        None,
        None,
        head_dim_v,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        out=cuda_out_buf,
    )
    triton_out, triton_lse = _run_triton(
        q,
        kv_cache,
        None,
        None,
        head_dim_v,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        out=triton_out_buf,
        scale_fmt=scale_fmt,
    )

    if flaggems_vllm.vendor_name not in ("hygon", "mthreads"):
        assert cuda_out.data_ptr() == cuda_out_buf.data_ptr()
    assert triton_out.data_ptr() == triton_out_buf.data_ptr()
    check_close(triton_out, cuda_out, "out")
    check_close(triton_lse, cuda_lse, "lse")


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.parametrize(
    "batch,h_q,topk,extra_topk,extra_page_block_size", MODEL1_SHAPES
)
@requires_cuda_reference("sparse")
def test_sparse_decode_model1(batch, h_q, topk, extra_topk, extra_page_block_size):
    """MODEL1: 584-byte cache, dynamic topk_length, attn_sink, out, extra cache."""
    print("\n=== test_sparse_decode_model1 ===")
    seq_q, d_qk = 1, 512
    head_dim_v = 512
    page_block_size = 64
    num_pages = math.ceil(topk / page_block_size) + 4

    torch.manual_seed(43 + batch + extra_topk)
    q = torch.randn(batch, seq_q, h_q, d_qk, dtype=torch.bfloat16, device=DEVICE)
    kv_cache = generate_model1_fp8_kv_cache(num_pages, page_block_size)
    indices = torch.randint(
        0,
        num_pages * page_block_size,
        (batch, seq_q, topk),
        dtype=torch.int32,
        device=DEVICE,
    )
    topk_length = torch.randint(1, topk + 1, (batch,), dtype=torch.int32, device=DEVICE)
    attn_sink = torch.randn(h_q, dtype=torch.float32, device=DEVICE)
    extra = {}
    if extra_topk:
        extra_num_pages = math.ceil(extra_topk / extra_page_block_size) + 4
        extra_tokens = extra_num_pages * extra_page_block_size
        extra["extra_k_cache"] = generate_model1_fp8_kv_cache(
            extra_num_pages, extra_page_block_size
        )
        extra["extra_indices_in_kvcache"] = torch.randint(
            0,
            extra_tokens,
            (batch, seq_q, extra_topk),
            dtype=torch.int32,
            device=DEVICE,
        )
        extra["extra_topk_length"] = torch.randint(
            1, extra_topk + 1, (batch,), dtype=torch.int32, device=DEVICE
        )

    cuda_out_buf = torch.empty(
        batch, seq_q, h_q, head_dim_v, dtype=torch.bfloat16, device=DEVICE
    )
    triton_out_buf = torch.empty_like(cuda_out_buf)
    cuda_out, cuda_lse = _run_cuda(
        q,
        kv_cache,
        None,
        None,
        head_dim_v,
        is_fp8_kvcache=True,
        indices=indices,
        topk_length=topk_length,
        attn_sink=attn_sink,
        out=cuda_out_buf,
        **extra,
    )
    triton_out, triton_lse = _run_triton(
        q,
        kv_cache,
        None,
        None,
        head_dim_v,
        is_fp8_kvcache=True,
        indices=indices,
        topk_length=topk_length,
        attn_sink=attn_sink,
        out=triton_out_buf,
        **extra,
    )

    if flaggems_vllm.vendor_name not in ("hygon", "mthreads"):
        assert cuda_out.data_ptr() == cuda_out_buf.data_ptr()
    assert triton_out.data_ptr() == triton_out_buf.data_ptr()
    check_close(triton_out, cuda_out, "out", cos_threshold=0.98)
    check_close(triton_lse, cuda_lse, "lse", cos_threshold=0.98)


@requires_fp8_kvcache_decoder
def test_model1_main_and_extra_cache_capacity():
    device = flaggems_vllm.device
    q = torch.zeros((1, 1, 64, 512), dtype=torch.bfloat16, device=device)
    # Reserve a spare page behind each view. Only the view's pages participate.
    main = torch.zeros((2, 64, 1, 584), dtype=torch.uint8, device=device)[:1]
    extra = torch.zeros((3, 64, 1, 584), dtype=torch.uint8, device=device)[:2]
    indices = torch.full((1, 1, 64), -1, dtype=torch.int32, device=device)
    extra_indices = torch.full_like(indices, -1)
    indices[..., 0], indices[..., 1] = 0, 64
    extra_indices[..., 0], extra_indices[..., 1] = 64, 128
    length = torch.full((1,), 2, dtype=torch.int32, device=device)
    out, lse = _run_triton(
        q,
        main,
        None,
        None,
        512,
        is_fp8_kvcache=True,
        indices=indices,
        topk_length=length,
        extra_k_cache=extra,
        extra_indices_in_kvcache=extra_indices,
        extra_topk_length=length,
    )
    gems_assert_equal(out, torch.zeros_like(to_reference(out)))
    gems_assert_close(
        lse,
        torch.full_like(to_reference(lse), math.log(2)),
        torch.float32,
        rtol=0,
        atol=2e-4,
    )


@requires_fp8_kvcache_decoder
def test_v32_padded_pages_and_empty_tiles():
    device = flaggems_vllm.device
    q = torch.zeros((2, 1, 64, 576), device=device, dtype=torch.bfloat16)
    # Sixteen bytes of padding between pages distinguish page and token strides.
    cache = torch.zeros((2, 64 * 656 + 16), device=device, dtype=torch.uint8)[
        :, : 64 * 656
    ].view(2, 64, 1, 656)
    cache[1, 0, 0, :512] = 0x38  # E4M3 encodes 1.0.
    scales = torch.tensor([0.25, 0.5, 1.0, 2.0], device=device, dtype=torch.float32)
    cache[1, 0, 0, 512:528] = scales.view(torch.uint8)
    ids = torch.full((2, 1, 128), -1, dtype=torch.int32, device=device)
    ids[0, 0, -1] = 64
    out, lse = _run_triton(q, cache, None, None, 512, is_fp8_kvcache=True, indices=ids)
    ref = torch.zeros_like(to_reference(out))
    ref[0] = scales.to(ref.device).repeat_interleave(128).to(ref.dtype)
    ref_lse = torch.zeros_like(to_reference(lse))
    ref_lse[1] = float("inf")
    gems_assert_equal(out, ref)
    gems_assert_equal(lse, ref_lse)


@requires_fp8_kvcache_decoder
def test_v32_large_and_negative_scales():
    device = flaggems_vllm.device
    q = torch.zeros((1, 1, 64, 576), device=device, dtype=torch.bfloat16)
    cache = torch.zeros((1, 64, 1, 656), device=device, dtype=torch.uint8)
    cache[0, 0, 0, :512] = 0x38  # E4M3 encodes 1.0.
    cache[0, 1, 0, :512] = 0x00  # E4M3 encodes 0.0.
    scales = torch.tensor(
        [-512.0, 256.0, 1024.0, -0.5], device=device, dtype=torch.float32
    )
    cache[0, 0, 0, 512:528] = scales.view(torch.uint8)
    cache[0, 1, 0, 512:528] = scales.view(torch.uint8)
    ids = torch.full((1, 1, 64), -1, dtype=torch.int32, device=device)
    ids[0, 0, 0], ids[0, 0, 1] = 0, 1
    out, lse = _run_triton(q, cache, None, None, 512, is_fp8_kvcache=True, indices=ids)
    ref = torch.empty_like(to_reference(out))
    ref[0] = (0.5 * scales).to(ref.device).repeat_interleave(128).to(ref.dtype)
    gems_assert_equal(out, ref)
    gems_assert_close(
        lse,
        torch.full_like(to_reference(lse), math.log(2)),
        torch.float32,
        rtol=0,
        atol=2e-4,
    )


@requires_fp8_kvcache_decoder
def test_model1_e8m0_zero_exponent():
    device = flaggems_vllm.device
    q = torch.zeros((1, 1, 64, 512), dtype=torch.bfloat16, device=device)
    main = torch.zeros((1, 64, 1, 584), dtype=torch.uint8, device=device)
    # Token 0 E4M3 NoPE is 448.0 with all UE8M0 scale exponents at 0 (2^-127).
    main[0, 0, 0, :448] = 0x7E
    indices = torch.full((1, 1, 64), -1, dtype=torch.int32, device=device)
    indices[..., 0] = 0
    length = torch.ones((1,), dtype=torch.int32, device=device)
    out, lse = _run_triton(
        q,
        main,
        None,
        None,
        512,
        is_fp8_kvcache=True,
        indices=indices,
        topk_length=length,
    )
    ref_out = to_reference(out)
    ref_nope = torch.full_like(ref_out[..., :448], 448.0 * (2.0**-127))
    gems_assert_equal(out[..., :448], ref_nope)
    gems_assert_equal(out[..., 448:], torch.zeros_like(ref_out[..., 448:]))
    gems_assert_equal(lse, torch.zeros_like(to_reference(lse)))


@requires_cuda_reference("dense")
def test_dense_decode_seq_q1():
    """Dense decode is covered only for seq_q=1 in the Triton implementation."""
    print("\n=== test_dense_decode_seq_q1 ===")
    batch, seq_q, h_q, d_qk = 4, 1, 128, 576
    h_k = 1
    head_dim_v = 512
    page_block_size = 64
    seqlen = 256

    torch.manual_seed(45)
    q = torch.randn(batch, seq_q, h_q, d_qk, dtype=torch.bfloat16, device=DEVICE)
    max_pages_per_seq = math.ceil(seqlen / page_block_size) + 4
    total_pages = batch * max_pages_per_seq
    kv_cache = (
        torch.randn(
            total_pages, page_block_size, h_k, d_qk, dtype=torch.bfloat16, device=DEVICE
        )
        * 0.1
    )
    block_table = torch.arange(total_pages, dtype=torch.int32, device=DEVICE).view(
        batch, max_pages_per_seq
    )
    cache_seqlens = torch.full((batch,), seqlen, dtype=torch.int32, device=DEVICE)
    cache_seqlens[0] = seqlen // 2
    cache_seqlens[-1] = seqlen + page_block_size

    cuda_out, cuda_lse = _run_cuda(
        q, kv_cache, block_table, cache_seqlens, head_dim_v, causal=True
    )
    triton_out, triton_lse = _run_triton(
        q, kv_cache, block_table, cache_seqlens, head_dim_v, causal=True
    )

    check_close(triton_out, cuda_out, "out")
    check_close(triton_lse, cuda_lse, "lse")


@requires_error_contract_env
def test_error_v32_rejects_topk_length():
    q = torch.randn(1, 1, 64, 576, dtype=torch.bfloat16, device=DEVICE)
    kv_cache = generate_v32_fp8_kv_cache(4, 64)
    indices = torch.randint(0, 256, (1, 1, 64), dtype=torch.int32, device=DEVICE)
    topk_length = torch.ones(1, dtype=torch.int32, device=DEVICE)
    meta, _ = triton_get_mla_metadata()

    with pytest.raises(AssertionError, match="dynamic topk length"):
        triton_flash_mla(
            q,
            kv_cache,
            None,
            None,
            512,
            meta,
            is_fp8_kvcache=True,
            indices=indices,
            topk_length=topk_length,
        )


@requires_error_contract_env
def test_error_model1_extra_cache_requires_extra_indices():
    q = torch.randn(1, 1, 64, 512, dtype=torch.bfloat16, device=DEVICE)
    kv_cache = generate_model1_fp8_kv_cache(4, 64)
    extra_k_cache = generate_model1_fp8_kv_cache(4, 64)
    indices = torch.randint(0, 256, (1, 1, 64), dtype=torch.int32, device=DEVICE)
    meta, _ = triton_get_mla_metadata()

    with pytest.raises(AssertionError, match="extra_indices_in_kvcache"):
        triton_flash_mla(
            q,
            kv_cache,
            None,
            None,
            512,
            meta,
            is_fp8_kvcache=True,
            indices=indices,
            extra_k_cache=extra_k_cache,
        )


@requires_error_contract_env
def test_error_dense_rejects_sparse_only_args():
    q = torch.randn(1, 1, 64, 576, dtype=torch.bfloat16, device=DEVICE)
    kv_cache = torch.randn(4, 64, 1, 576, dtype=torch.bfloat16, device=DEVICE)
    block_table = torch.arange(4, dtype=torch.int32, device=DEVICE).view(1, 4)
    cache_seqlens = torch.full((1,), 64, dtype=torch.int32, device=DEVICE)
    attn_sink = torch.randn(64, dtype=torch.float32, device=DEVICE)
    meta, _ = triton_get_mla_metadata()

    with pytest.raises(AssertionError, match="must be None when dense"):
        triton_flash_mla(
            q,
            kv_cache,
            block_table,
            cache_seqlens,
            512,
            meta,
            attn_sink=attn_sink,
        )


def _sched_meta(**overrides):
    config = dict(
        b=1,
        s_q=1,
        h_q=64,
        head_dim_k=512,
        page_block_size=64,
        h_k=1,
        causal=False,
        is_fp8_kvcache=True,
        topk=64,
        extra_page_block_size=None,
        extra_topk=None,
    )
    config.update(overrides)
    return FlashMLASchedMeta(
        have_initialized=True, config=FlashMLASchedMeta.Config(**config)
    )


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"b": 2}, "sched_meta.config.b"),
        # A schedule is only reusable for the layout it was built for: 512 and
        # 576 are different kernels with different tiles.
        ({"head_dim_k": 576}, "sched_meta.config.head_dim_k"),
        ({"topk": 128}, "sched_meta.config.topk"),
    ],
)
@requires_error_contract_env
def test_error_sched_meta_reuse_mismatch(overrides, message):
    q = torch.empty(1, 1, 64, 512, dtype=torch.bfloat16, device=DEVICE)
    kv_cache = torch.empty(4, 64, 1, 584, dtype=torch.uint8, device=DEVICE)
    indices = torch.zeros(1, 1, 64, dtype=torch.int32, device=DEVICE)

    with pytest.raises(AssertionError, match=message):
        triton_flash_mla(
            q,
            kv_cache,
            None,
            None,
            512,
            _sched_meta(**overrides),
            is_fp8_kvcache=True,
            indices=indices,
        )


@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon",
    reason="Requires a Hygon BW1101 device",
)
@pytest.mark.parametrize(
    "param",
    bw1101_model1_params(core=cfg.QUICK_MODE),
    ids=lambda p: f"batch{p.batch}-extra-page{p.extra_page_block_size}",
)
def test_sparse_decode_model1_bw1101(param, monkeypatch):
    """Full captured capacities, out buffers and live lengths during Graph replay."""
    import triton

    if triton.runtime.driver.active.get_current_target().arch != "gfx938":
        pytest.skip("Requires Hygon BW1101/gfx938")
    native = pytest.importorskip("flash_mla.flash_mla_interface")
    q, cache, block_table, cache_seqlens, d_v, kwargs = make_bw1101_model1_input(param)
    assert cache.shape == (param.num_pages, param.page_block_size, 1, 584)
    assert cache.stride() == (param.page_stride, 584, 584, 1)
    if param.extra_topk:
        extra = kwargs["extra_k_cache"]
        assert extra.shape == (
            param.extra_num_pages,
            param.extra_page_block_size,
            1,
            584,
        )
        assert extra.stride() == (param.extra_page_stride, 584, 584, 1)
    args = (q, cache, block_table, cache_seqlens, d_v)
    native_meta = native.get_mla_metadata()[0]
    meta = triton_get_mla_metadata()[0]
    expected, expected_lse = native.flash_mla_with_kvcache(*args, native_meta, **kwargs)
    out_buffer = torch.empty_like(q)
    allocations = []
    empty = torch.empty

    def record_empty(*args, **kwargs):
        buf = empty(*args, **kwargs)
        if buf.dtype == torch.float32 and tuple(buf.shape[1:]) in ((64, 512), (64,)):
            allocations.append(tuple(buf.shape))
        return buf

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", record_empty)
        actual, lse = triton_flash_mla(*args, meta, out=out_buffer, **kwargs)
    assert actual.data_ptr() == out_buffer.data_ptr()
    assert actual.shape == (param.batch, 1, 64, 512)
    assert actual.dtype == torch.bfloat16
    assert lse.shape == (param.batch, 64, 1)
    assert lse.dtype == torch.float32
    assert meta._bw1101_pipeline == "native_flow"
    schedule = meta.tile_scheduler_metadata
    assert all(
        buf is None or buf.dtype == torch.int32
        for state in meta._gfx938_schedules.values()
        for buf in state
    )
    if not param.extra_topk and param.batch in (16, 24, 32):
        assert meta._bw1101_combine == "single_partition"
        assert not allocations
    else:
        assert meta._bw1101_combine == "launched"
        slots = {8: 40, 16: 48, 24: 52, 32: 96}[param.batch] if param.extra_topk else 16
        assert allocations == [(slots, 64, 512), (slots, 64)]
    if param.batch == 32 and param.extra_topk:
        assert meta._bw1101_cta_order == "head_then_longest_segment"
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.002)
    torch.testing.assert_close(lse, expected_lse, rtol=5e-4, atol=5e-4)
    assert torch.count_nonzero(actual[:, :, 1]).item() == 0

    # Repeat both normal entry points with the same metadata and output storage.
    expected, expected_lse = native.flash_mla_with_kvcache(*args, native_meta, **kwargs)
    actual, lse = triton_flash_mla(*args, meta, out=out_buffer, **kwargs)
    assert meta.tile_scheduler_metadata is schedule
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.002)
    torch.testing.assert_close(lse, expected_lse, rtol=5e-4, atol=5e-4)

    query = q.clone()
    inputs = [q, kwargs["topk_length"], kwargs["indices"]]
    if param.extra_topk:
        inputs.extend([kwargs["extra_topk_length"], kwargs["extra_indices_in_kvcache"]])
    cases = []
    for scale, kind in ((1.0, "full"), (10.0, "mixed"), (0.5, "empty"), (1.25, "full")):
        q.copy_(query * scale)
        lengths = kwargs["topk_length"]
        if kind == "mixed":
            lengths.copy_(
                torch.tensor(
                    [0, 1, 63, 64, 65, 127, 128, 1] * (param.batch // 8),
                    dtype=torch.int32,
                    device=q.device,
                )
            )
            kwargs["indices"][..., 4] = -1
        else:
            lengths.fill_(0 if kind == "empty" else 128)
        if param.extra_topk:
            extra_lengths = kwargs["extra_topk_length"]
            if kind == "mixed":
                extra_lengths.copy_(
                    torch.tensor(
                        [0, 0, 1, 64, 128, 129, 511, 512] * (param.batch // 8),
                        dtype=torch.int32,
                        device=q.device,
                    )
                )
                kwargs["extra_indices_in_kvcache"][..., 4] = -1
            else:
                extra_lengths.fill_(0 if kind == "empty" else 512)
        # Native metadata is rebuilt for each changed length set, as in inference.
        reference = native.flash_mla_with_kvcache(
            *args, native.get_mla_metadata()[0], **kwargs
        )
        values = [x.clone() for x in inputs]
        cases.extend([(values, reference)] * 2)
    _check_bw1101_replays(
        lambda: triton_flash_mla(*args, meta, **kwargs), inputs, cases, calls=16
    )


@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon",
    reason="Requires a Hygon BW1101 device",
)
@pytest.mark.parametrize("batch", [41, 64] if cfg.QUICK_MODE else [41, 64, 81, 127])
@pytest.mark.parametrize("extra_page", [0, 256] if cfg.QUICK_MODE else [0, 128, 256])
def test_sparse_decode_model1_bw1101_prefill_rows(batch, extra_page):
    """Short chat prefill has more query rows than concurrent requests.

    The two 16-token groups have different score maxima and opposite values.
    Casting their probabilities to BF16 before PV makes 16-token and native
    64-token tiles observably different, despite nearly identical LSE.
    """
    import triton

    if triton.runtime.driver.active.get_current_target().arch != "gfx938":
        pytest.skip("Requires Hygon BW1101/gfx938")
    native = pytest.importorskip("flash_mla.flash_mla_interface")

    def packed_cache(page):
        stride = math.ceil(page * 584 / 576) * 576
        owner = torch.zeros((1, stride), dtype=torch.uint8, device=DEVICE)
        return owner, owner.as_strided((1, page, 1, 584), (stride, 584, 584, 1))

    owner, cache = packed_cache(256)
    payload = owner[:, : 256 * 576].reshape(256, 576)
    scales = owner[:, 256 * 576 : 256 * 584].reshape(256, 8)
    scales[:, :7] = 127
    scales[:32, 0] = 120  # A 2**-7 scale keeps both FP8 operands normal.
    nope = torch.zeros((256, 448), device=DEVICE)
    nope[:16, 1] = 384
    nope[16:32, 0] = 1.25
    nope[16:32, 1] = -384
    payload[:, :448].copy_(nope.to(torch.float8_e4m3fn).view(torch.uint8))
    q = torch.zeros((batch, 1, 64, 512), dtype=torch.bfloat16, device=DEVICE)
    q[..., 0] = 1
    indices = (
        torch.arange(128, dtype=torch.int32, device=DEVICE)[None, None]
        .expand(batch, 1, 128)
        .contiguous()
    )
    lengths = torch.full((batch,), 32, dtype=torch.int32, device=DEVICE)
    kwargs = dict(
        is_fp8_kvcache=True,
        softmax_scale=1.0,
        indices=indices,
        topk_length=lengths,
        attn_sink=torch.full((64,), -float("inf"), device=DEVICE),
    )
    if extra_page:
        _, extra = packed_cache(extra_page)
        kwargs.update(
            extra_k_cache=extra,
            extra_indices_in_kvcache=torch.full(
                (batch, 1, 512), -1, dtype=torch.int32, device=DEVICE
            ),
            extra_topk_length=torch.zeros((batch,), dtype=torch.int32, device=DEVICE),
        )
    args = (q, cache, None, None, 512)
    meta = triton_get_mla_metadata()[0]
    expected, expected_lse = native.flash_mla_with_kvcache(
        *args, native.get_mla_metadata()[0], **kwargs
    )
    out = torch.empty_like(q)
    actual, lse = triton_flash_mla(*args, meta, out=out, **kwargs)
    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.002)
    torch.testing.assert_close(lse, expected_lse, rtol=5e-4, atol=5e-4)
    assert meta._bw1101_pipeline == "native_flow"

    cases = []
    for length in (16, 64, 0, 32):
        lengths.fill_(length)
        reference = native.flash_mla_with_kvcache(
            *args, native.get_mla_metadata()[0], **kwargs
        )
        cases.append(([lengths.clone()], reference))
    _check_bw1101_replays(
        lambda: triton_flash_mla(*args, meta, **kwargs), [lengths], cases, calls=4
    )


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon", reason="Requires Hygon BW1101"
)
def test_bw1101_model1_runs_with_stock_tle(monkeypatch):
    native = pytest.importorskip("flash_mla.flash_mla_interface")
    args = _bw1101_prefill_case(8)
    import triton.experimental.tle.language as tle

    monkeypatch.delattr(tle.gpu, "HcuMmaEncoding", raising=False)
    meta = triton_get_mla_metadata()[0]
    native_meta = native.get_mla_metadata()[0]
    actual = triton_flash_mla(**args, tile_scheduler_metadata=meta)
    expected = native.flash_mla_with_kvcache(
        **args, tile_scheduler_metadata=native_meta
    )
    assert meta._bw1101_pipeline == "native_flow"
    _bw1101_prefill_compare(actual, expected)


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon", reason="Requires Hygon BW1101"
)
@pytest.mark.parametrize("batch", [8, 33], ids=["tle-decode", "triton-prefill"])
def test_bw1101_model1_tle_capability_check(batch, monkeypatch):
    from triton.experimental import tle as tle_api

    args = _bw1101_prefill_case(batch)
    meta = triton_get_mla_metadata()[0]
    checks = []

    def unsupported(primitives):
        checks.append(primitives)
        return False

    monkeypatch.setattr(tle_api, "is_tle_supported", unsupported)
    actual = triton_flash_mla(**args, tile_scheduler_metadata=meta)
    assert checks == (
        [("gpu.set_layout", "gpu.alloc", "gpu.local_ptr")] if batch == 8 else []
    )
    assert meta._bw1101_config[0] == 64
    native = pytest.importorskip("flash_mla.flash_mla_interface")
    expected = native.flash_mla_with_kvcache(
        **args, tile_scheduler_metadata=native.get_mla_metadata()[0]
    )
    _bw1101_prefill_compare(actual, expected)


def _bw1101_prefill_case(batch, empty=False):
    import triton

    if (
        not torch.cuda.is_available()
        or triton.runtime.driver.active.get_current_target().arch != "gfx938"
    ):
        pytest.skip("BW1101 required")
    torch.manual_seed(9051 + batch)
    q = torch.randn((batch, 1, 64, 512), dtype=torch.bfloat16, device="cuda") * 0.1
    indices = torch.randint(512, (batch, 1, 128), dtype=torch.int32, device="cuda")
    extra_indices = torch.randint(
        512, (batch, 1, 512), dtype=torch.int32, device="cuda"
    )
    indices[:, :, 1] = -1
    extra_indices[:, :, -1] = -1
    sink = torch.randn((64,), dtype=torch.float32, device="cuda")
    (sink[0], sink[1]) = (-float("inf"), float("inf"))
    return dict(
        q=q,
        k_cache=generate_model1_fp8_kv_cache(2, 256, device="cuda"),
        block_table=None,
        cache_seqlens=None,
        head_dim_v=512,
        is_fp8_kvcache=True,
        indices=indices,
        topk_length=torch.full(
            (batch,), 0 if empty else 128, dtype=torch.int32, device="cuda"
        ),
        extra_k_cache=generate_model1_fp8_kv_cache(4, 128, device="cuda"),
        extra_indices_in_kvcache=extra_indices,
        extra_topk_length=torch.full(
            (batch,), 0 if empty else 512, dtype=torch.int32, device="cuda"
        ),
        attn_sink=sink,
    )


def _check_bw1101_replays(run, inputs, cases, *, calls):
    """Check each (O, LSE) pair and return the last pair for case-specific checks."""
    # do_bench_cudagraph owns the graph and returns only latency. A device
    # index selects the live input values and saves each replay for comparison.
    step = torch.zeros(1, device=DEVICE, dtype=torch.long)
    values, references = zip(*cases)
    updates = [torch.stack(column) for column in zip(*values)]
    out_log, lse_log = (
        t.new_full((calls, len(cases), *t.shape), float("nan")) for t in references[0]
    )

    def run_step():
        if not torch.cuda.is_current_stream_capturing():
            return run()  # Eager warmup must not advance the replay inputs.
        for dst, src in zip(inputs, updates):
            dst.copy_(src.index_select(0, step)[0])
        outputs = [run() for _ in range(calls)]
        for i, (out, lse) in enumerate(outputs):
            out_log[i].index_copy_(0, step, out.unsqueeze(0))
            lse_log[i].index_copy_(0, step, lse.unsqueeze(0))
            # A stale buffer must fail even if the next inputs are identical.
            out.fill_(float("nan"))
            lse.fill_(float("nan"))
        step.add_(1)
        return outputs

    # Ignore the timing result because the graph includes test-only copies.
    do_bench_cudagraph(run_step, replay_count=len(cases), return_mode="mean")
    assert step.item() == len(cases)
    for out, lse in zip(out_log, lse_log):
        for i, expected in enumerate(references):
            _bw1101_prefill_compare((out[i], lse[i]), expected)
    return out_log[-1, -1], lse_log[-1, -1]


def _bw1101_prefill_compare(outputs, expected):
    torch.testing.assert_close(outputs[0], expected[0], rtol=0.02, atol=0.002)
    torch.testing.assert_close(outputs[1], expected[1], rtol=0.0005, atol=0.0005)


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon", reason="Requires Hygon BW1101"
)
@pytest.mark.parametrize(
    "batch, key, offset, padding",
    [
        pytest.param(16, "q", 1, 0, id="direct-query"),
        pytest.param(24, "q", 1, 0, id="global-query"),
        pytest.param(8, "k_cache", 2, 0, id="main-offset"),
        pytest.param(8, "k_cache", 0, 4, id="main-page-stride"),
        pytest.param(32, "extra_k_cache", 1, 0, id="extra-odd-offset"),
        pytest.param(8, "extra_k_cache", 0, 1, id="extra-odd-stride"),
        pytest.param(33, "k_cache", 1, 0, id="prefill-odd-offset"),
        pytest.param(8, "q", 4, 0, id="aligned-query-offset"),
        pytest.param(8, "extra_k_cache", 0, 8, id="aligned-padded-page"),
    ],
)
def test_bw1101_model1_packed_layout(batch, key, offset, padding):
    args = _bw1101_prefill_case(batch)
    if batch == 16:
        del (
            args["extra_k_cache"],
            args["extra_indices_in_kvcache"],
            args["extra_topk_length"],
        )
    meta = triton_get_mla_metadata()[0]
    expected = triton_flash_mla(**args, tile_scheduler_metadata=meta)
    schedule = meta.tile_scheduler_metadata
    # Keep the logical input unchanged, varying only the address or page pitch.
    original = args[key]
    stride = (original.stride(0) + padding, *original.stride()[1:])
    storage = original.new_empty(offset + original.size(0) * stride[0])
    view = storage.as_strided(original.shape, stride, offset).copy_(original)
    aligned = (offset * original.element_size()) % 8 == 0 and padding % 8 == 0
    assert view.is_contiguous() or padding
    assert view.data_ptr() % 8 == (offset * original.element_size()) % 8
    args[key] = view
    actual = triton_flash_mla(**args, tile_scheduler_metadata=meta)
    assert meta._bw1101_config[0] == (16 if aligned and batch <= 32 else 64)
    _bw1101_prefill_compare(actual, expected)
    args[key] = original
    restored = triton_flash_mla(**args, tile_scheduler_metadata=meta)
    assert meta.tile_scheduler_metadata is schedule
    assert meta._bw1101_config[0] == (64 if batch > 32 else 16)
    _bw1101_prefill_compare(restored, expected)


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon", reason="Requires Hygon BW1101"
)
@pytest.mark.parametrize(
    "key, dim",
    [
        ("q", -1),
        ("k_cache", -1),
        ("extra_k_cache", -1),
        ("k_cache", 0),
        ("extra_k_cache", 0),
    ],
)
def test_bw1101_model1_rejects_invalid_page_or_query_stride(key, dim):
    args = _bw1101_prefill_case(8)
    t = args[key]
    stride = list(t.stride())
    stride[dim] = 2 if dim == -1 else stride[0] - 8
    args[key] = t.new_empty(t.numel() + t.size(-1)).as_strided(t.shape, stride)
    with pytest.raises(NotImplementedError, match="MODEL1 requires"):
        triton_flash_mla(**args, tile_scheduler_metadata=triton_get_mla_metadata()[0])


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon", reason="Requires Hygon BW1101"
)
@pytest.mark.parametrize(
    "batch, main_topk, has_extra",
    [
        pytest.param(16, 128, False, id="tle-main-only"),
        pytest.param(8, 128, True, id="tle-main-extra"),
        pytest.param(33, 128, True, id="triton-prefill"),
        pytest.param(8, 64, True, id="triton-legacy"),
    ],
)
def test_bw1101_model1_masks_out_of_range_kv_indices(batch, main_topk, has_extra):
    args = _bw1101_prefill_case(batch)
    args["q"].zero_()
    args["indices"] = args["indices"][..., :main_topk].contiguous()
    args["topk_length"].fill_(main_topk)
    cache_indices = [("k_cache", "indices")]
    if has_extra:
        cache_indices.append(("extra_k_cache", "extra_indices_in_kvcache"))
    else:
        del (
            args["extra_k_cache"],
            args["extra_indices_in_kvcache"],
            args["extra_topk_length"],
        )

    out_of_range = {}
    for cache_key, index_key in cache_indices:
        # Poison hidden pages without making an erroneous read hit unowned memory.
        # Main and extra have different logical capacities (256 and 128).
        backing = args[cache_key]
        backing[1:].fill_(0x7F)  # E4M3 NaN
        cache = args[cache_key] = backing[:1]
        capacity = cache.shape[0] * cache.shape[1]
        ids = args[index_key]
        ids.fill_(-1)
        for start in (0, ids.shape[-1] - 3):
            ids[..., start] = capacity - 1
            ids[..., start + 1] = capacity
            ids[..., start + 2] = capacity + 1
        ids[0].fill_(capacity)
        out_of_range[index_key] = ids
        args[index_key] = ids.masked_fill(ids >= capacity, -1)

    (meta, _) = triton_get_mla_metadata()
    expected = triton_flash_mla(**args, tile_scheduler_metadata=meta)
    actual = _check_bw1101_replays(
        lambda: triton_flash_mla(**args, tile_scheduler_metadata=meta),
        [args[name] for name in out_of_range],
        [(list(out_of_range.values()), expected)],
        calls=1,
    )
    assert torch.count_nonzero(actual[0][0]).item() == 0
    assert torch.isposinf(actual[1][0]).all().item()
    torch.testing.assert_close(
        actual[1][1:],
        torch.full_like(actual[1][1:], math.log(2 * len(cache_indices))),
        rtol=5e-4,
        atol=5e-4,
    )


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon", reason="Requires Hygon BW1101"
)
@pytest.mark.parametrize(
    "batch",
    [32, 33, 257] if cfg.QUICK_MODE else [32, 33, 35, 41, 52, 133, 179, 256, 257],
)
def test_bw1101_model1_prefill_row_boundaries_match_native(batch):
    native = pytest.importorskip("flash_mla.flash_mla_interface")
    args = _bw1101_prefill_case(batch)
    pattern = torch.arange(batch, dtype=torch.int32, device="cuda") % 8
    args["topk_length"].copy_(
        torch.tensor([0, 1, 63, 64, 65, 127, 128, 1], device="cuda", dtype=torch.int32)[
            pattern
        ]
    )
    args["extra_topk_length"].copy_(
        torch.tensor(
            [0, 1, 127, 128, 129, 255, 511, 512], device="cuda", dtype=torch.int32
        )[pattern]
    )
    (cm, _) = triton_get_mla_metadata()
    (nm, _) = native.get_mla_metadata()
    actual = flaggems_vllm.flash_mla_with_kvcache(**args, tile_scheduler_metadata=cm)
    expected = native.flash_mla_with_kvcache(**args, tile_scheduler_metadata=nm)
    _bw1101_prefill_compare(actual, expected)
    assert cm._bw1101_config[0] == (16 if batch <= 32 else 64)


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon", reason="Requires Hygon BW1101"
)
@pytest.mark.parametrize("batch", [33, 257] if cfg.QUICK_MODE else [33, 256, 257])
@pytest.mark.parametrize("start_empty", [False, True])
def test_bw1101_model1_prefill_graph_dynamic_lengths_and_poisoned_outputs(
    batch, start_empty
):
    native = pytest.importorskip("flash_mla.flash_mla_interface")
    args = _bw1101_prefill_case(batch, start_empty)
    (cm, _) = triton_get_mla_metadata()
    inputs = [args["topk_length"], args["extra_topk_length"]]
    initial = [x.clone() for x in inputs]
    cases = []
    for empty, variant in ((False, 0), (False, 1), (True, 0), (False, 2)):
        if empty:
            args["topk_length"].zero_()
            args["extra_topk_length"].zero_()
        else:
            row = (torch.arange(batch, device="cuda", dtype=torch.int32) + variant) % 8
            args["topk_length"].copy_(
                torch.tensor(
                    [0, 1, 63, 64, 65, 127, 128, 1], device="cuda", dtype=torch.int32
                )[row]
            )
            args["extra_topk_length"].copy_(
                torch.tensor(
                    [0, 1, 127, 128, 129, 255, 511, 512],
                    device="cuda",
                    dtype=torch.int32,
                )[row]
            )
        (nm, _) = native.get_mla_metadata()
        expected = native.flash_mla_with_kvcache(**args, tile_scheduler_metadata=nm)
        cases.append(([x.clone() for x in inputs], expected))
    for dst, src in zip(inputs, initial):
        dst.copy_(src)
    _check_bw1101_replays(
        lambda: triton_flash_mla(**args, tile_scheduler_metadata=cm),
        inputs,
        cases,
        calls=16,
    )


@pytest.mark.skipif(flaggems_vllm.vendor_name != "hygon", reason="Requires Hygon")
@pytest.mark.parametrize(
    "arch, specialized",
    [
        ("gfx936", False),
        ("gfx938", True),
        ("gfx938:sramecc+:xnack-", True),
        ("unknown", False),
    ],
)
def test_hygon_model1_arch_dispatch(monkeypatch, arch, specialized):
    from types import SimpleNamespace

    from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache import (
        _use_gfx938_model1,
    )

    q = SimpleNamespace(device="cuda:1")

    def props(device):
        assert device == q.device
        return SimpleNamespace(gcnArchName=arch)

    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    ids = SimpleNamespace(shape=(8, 1, 128))
    extra = SimpleNamespace(shape=(8, 1, 512))
    assert _use_gfx938_model1(q, ids, None) == specialized
    assert _use_gfx938_model1(q, ids, extra) == specialized
    assert not _use_gfx938_model1(q, extra, None)
    assert not _use_gfx938_model1(q, ids, ids)


@pytest.mark.skipif(flaggems_vllm.vendor_name != "hygon", reason="Requires Hygon")
@pytest.mark.parametrize("batch", [8, 33], ids=["packed", "triton"])
@pytest.mark.parametrize("extra", [False, True], ids=["main", "extra"])
def test_gfx938_model1_e8m0_zero_exponent(batch, extra):
    # One live token, so PV must reproduce it exactly. An absolute tolerance
    # would also accept zero for every tiny nonzero result in this fixture.
    args = _bw1101_prefill_case(batch)
    args["q"].zero_()
    args.pop("attn_sink")
    args["indices"].zero_()
    args["extra_indices_in_kvcache"].zero_()
    args["topk_length"].fill_(int(not extra))
    args["extra_topk_length"].fill_(int(extra))
    cache = args["extra_k_cache" if extra else "k_cache"]
    cache.zero_()
    cache[0, 0, 0, :448] = 0x7E  # E4M3 448
    scales = cache[0].view(-1)[cache.shape[1] * 576 :]
    scales[1] = 1
    scales[2] = 127
    meta = triton_get_mla_metadata()[0]
    out, lse = triton_flash_mla(**args, tile_scheduler_metadata=meta)
    assert meta._bw1101_config[0] == (16 if batch == 8 else 64)
    ref = torch.zeros_like(to_reference(out))
    ref[..., :448] = 448.0 * 2.0**-127
    ref[..., 64:128] = 448.0 * 2.0**-126
    ref[..., 128:192] = 448.0
    gems_assert_equal(out, ref)
    gems_assert_equal(lse, torch.zeros_like(to_reference(lse)))


@pytest.mark.skipif(flaggems_vllm.vendor_name != "hygon", reason="Requires Hygon")
@pytest.mark.parametrize("batch, slots", [(8, 40), (16, 48), (24, 52)])
def test_gfx938_model1_peak_splits(batch, slots):
    # Full lengths are not the worst case: 9 tiles for B8, 7 for B16,
    # and four 9-tile plus twenty 5-tile requests for B24.
    args = _bw1101_prefill_case(batch)
    if torch.cuda.get_device_properties(args["q"].device).multi_processor_count != 64:
        pytest.skip("Requires 64-partition analytic scheduling")
    extra = args["extra_topk_length"]
    extra.fill_({8: 7, 16: 5, 24: 3}[batch] * 64)
    if batch == 24:
        extra[:4].fill_(7 * 64)
    meta = triton_get_mla_metadata()[0]
    native = pytest.importorskip("flash_mla.flash_mla_interface")
    expected = native.flash_mla_with_kvcache(
        **args, tile_scheduler_metadata=native.get_mla_metadata()[0]
    )
    actual = triton_flash_mla(**args, tile_scheduler_metadata=meta)
    assert meta.num_splits[-1].item() == slots
    _bw1101_prefill_compare(actual, expected)
    args["topk_length"].fill_(129)
    _bw1101_prefill_compare(
        triton_flash_mla(**args, tile_scheduler_metadata=meta), actual
    )


if __name__ == "__main__":
    for shape in V32_SHAPES:
        test_sparse_decode_v32_fp8(*shape)
    for shape in MODEL1_SHAPES:
        test_sparse_decode_model1(*shape)
    test_dense_decode_seq_q1()
