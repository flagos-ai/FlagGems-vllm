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

"""Accuracy tests, CPU FP64 oracle, and frozen baseline for indexer_gemm_score."""

from __future__ import annotations

import importlib
from typing import Any

import pytest
import torch
import triton
import triton.language as tl

import flaggems_vllm

from .conftest import QUICK_MODE

try:
    import torch_npu  # noqa: F401

    _NPU_AVAILABLE = torch.npu.is_available()
except (ImportError, AttributeError):
    _NPU_AVAILABLE = False

_CUDA_AVAILABLE = torch.cuda.is_available()
_IS_DUAL_VENDOR = (flaggems_vllm.vendor_name == "ascend" and _NPU_AVAILABLE) or (
    flaggems_vllm.vendor_name == "hygon" and _CUDA_AVAILABLE
)
DEVICE = "npu" if flaggems_vllm.vendor_name != "enflame" else flaggems_vllm.device

HEAD_DIM = 128
POOL_BLOCK = 96

# Frozen FlagGems-vLLM (5877f5c0) baseline constants and kernels used as the
# pre-optimization benchmark reference across Ascend and Hygon.
_BASE_POOL_CHUNK_SIZE = 2048
_BASE_POOL_SUBTILE_SIZE = 128
_BASE_GEMM_BN = 64
_BASE_GEMM_BM = 64
_BASE_GEMM_MIN_ROWS = 64


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


@triton.jit(
    do_not_specialize=[
        "token_offset",
        "max_pool_seq_len",
        "num_reqs",
        "num_cache_blocks",
    ]
)
def _baseline_glm5_next_lightning_indexer_score_kernel(
    qbar_ptr,
    indexer_cache_ptr,
    cum_query_lens_ptr,
    indexer_seq_lens_ptr,
    indexer_block_table_ptr,
    positions_ptr,
    scores_ptr,
    token_offset,
    max_pool_seq_len,
    num_reqs,
    num_cache_blocks,
    cache_stride_block: tl.constexpr,
    cache_stride_offset: tl.constexpr,
    cache_stride_d: tl.constexpr,
    block_table_stride_req: tl.constexpr,
    block_table_stride_page: tl.constexpr,
    pool_block_size: tl.constexpr,
    REQ_POW2: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    INDEX_KPOOL: tl.constexpr,
    BLOCK_POOL: tl.constexpr,
    SUB_POOL: tl.constexpr,
):
    local_token_idx = tl.program_id(0)
    token_idx = local_token_idx + token_offset
    chunk = tl.program_id(1)

    req_offsets = tl.arange(0, REQ_POW2)
    query_ends = tl.load(
        cum_query_lens_ptr + req_offsets,
        mask=req_offsets < num_reqs,
        other=2147483647,
    )
    req_id = tl.sum(tl.where(token_idx >= query_ends, 1, 0))
    req_id = tl.minimum(req_id, num_reqs - 1)

    pos = tl.load(positions_ptr + token_idx).to(tl.int32)
    request_pool_len = tl.load(indexer_seq_lens_ptr + req_id).to(tl.int32)
    causal_pool_len = (pos + 1) // INDEX_KPOOL
    visible_pool_len = tl.minimum(causal_pool_len, request_pool_len)

    dim_offsets = tl.arange(0, HEAD_DIM)
    qbar = tl.load(qbar_ptr + local_token_idx * HEAD_DIM + dim_offsets)

    chunk_start = chunk * BLOCK_POOL
    chunk_visible = tl.maximum(
        tl.minimum(visible_pool_len, chunk_start + BLOCK_POOL) - chunk_start, 0
    )
    num_subs = tl.cdiv(chunk_visible, SUB_POOL)
    for sub in tl.range(num_subs):
        pool_offsets = chunk_start + sub * SUB_POOL + tl.arange(0, SUB_POOL)
        in_range = pool_offsets < max_pool_seq_len
        valid_pool = in_range & (pool_offsets < visible_pool_len)
        logical_pages = pool_offsets // pool_block_size
        page_offsets = pool_offsets % pool_block_size
        physical_blocks = tl.load(
            indexer_block_table_ptr
            + req_id * block_table_stride_req
            + logical_pages * block_table_stride_page,
            mask=in_range,
            other=0,
        ).to(tl.int64)
        physical_blocks = tl.minimum(
            tl.maximum(physical_blocks, 0), num_cache_blocks - 1
        )
        k_addrs = (
            physical_blocks[:, None] * cache_stride_block
            + page_offsets[:, None] * cache_stride_offset
            + dim_offsets[None, :] * cache_stride_d
        )
        k_tile = tl.load(
            indexer_cache_ptr + k_addrs, mask=valid_pool[:, None], other=0.0
        ).to(tl.float32)
        scores = tl.sum(k_tile * qbar[None, :], axis=1)
        scores = tl.where(valid_pool, scores, float("-inf"))
        tl.store(
            scores_ptr + local_token_idx * max_pool_seq_len + pool_offsets,
            scores,
            mask=in_range,
        )


@triton.jit(do_not_specialize=["num_reqs", "num_tokens", "max_pool", "num_blocks"])
def _baseline_glm5_indexer_gemm_score_kernel(
    qbar_ptr,
    indexer_cache_ptr,
    cum_query_lens_ptr,
    indexer_seq_lens_ptr,
    indexer_block_table_ptr,
    positions_ptr,
    scores_ptr,
    token_start,
    max_pool_seq_len,
    num_reqs,
    num_cache_blocks,
    num_rows,
    cache_stride_block: tl.constexpr,
    cache_stride_offset: tl.constexpr,
    cache_stride_d: tl.constexpr,
    block_table_stride_req: tl.constexpr,
    block_table_stride_page: tl.constexpr,
    pool_block_size: tl.constexpr,
    REQ_POW2: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    INDEX_KPOOL: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr,
):
    req = tl.program_id(0)
    if req >= num_reqs:
        return
    sub_tile = tl.program_id(1)

    r_hi = tl.load(cum_query_lens_ptr + req)
    if req == 0:
        r_lo = r_hi * 0
    else:
        r_lo = tl.load(cum_query_lens_ptr + req - 1)
    lo = tl.maximum(r_lo - token_start, 0)
    hi = tl.minimum(r_hi - token_start, num_rows)

    pool_offsets = sub_tile * BN + tl.arange(0, BN)
    in_range = pool_offsets < max_pool_seq_len
    logical_pages = pool_offsets // pool_block_size
    page_offsets = pool_offsets % pool_block_size
    physical_blocks = tl.load(
        indexer_block_table_ptr
        + req * block_table_stride_req
        + logical_pages * block_table_stride_page,
        mask=in_range,
        other=0,
    ).to(tl.int64)
    physical_blocks = tl.minimum(tl.maximum(physical_blocks, 0), num_cache_blocks - 1)
    dim_offsets = tl.arange(0, HEAD_DIM)
    k_addrs = (
        physical_blocks[:, None] * cache_stride_block
        + page_offsets[:, None] * cache_stride_offset
        + dim_offsets[None, :] * cache_stride_d
    )
    b_tile = tl.load(indexer_cache_ptr + k_addrs, mask=in_range[:, None], other=0.0).to(
        tl.float32
    )
    b_tile_t = tl.trans(b_tile)
    b_tile_t = tl.where(in_range[None, :], b_tile_t, 0.0)

    req_pool_len = tl.load(indexer_seq_lens_ptr + req).to(tl.int32)

    for m0 in tl.range(lo, hi, BM):
        offs_m = m0 + tl.arange(0, BM)
        m_m = offs_m < hi
        a = tl.load(
            qbar_ptr + offs_m[:, None] * HEAD_DIM + dim_offsets[None, :],
            mask=m_m[:, None],
            other=0.0,
        )
        c = tl.dot(a, b_tile_t, input_precision="ieee")
        pos = tl.load(positions_ptr + token_start + offs_m, mask=m_m, other=0).to(
            tl.int32
        )
        vis = tl.minimum((pos + 1) // INDEX_KPOOL, req_pool_len)
        c = tl.where(pool_offsets[None, :] < vis[:, None], c, float("-inf"))
        tl.store(
            scores_ptr + offs_m[:, None] * max_pool_seq_len + pool_offsets[None, :],
            c,
            mask=m_m[:, None] & in_range[None, :],
        )


def flagos_baseline(
    qbar: torch.Tensor,
    cache: torch.Tensor,
    cum_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    token_start: int = 0,
    max_pool_len: int | None = None,
) -> torch.Tensor:
    """Frozen FlagGems-vLLM (5877f5c0) Triton baseline (GEMM + matvec fallback)."""
    num_tokens = qbar.shape[0]
    if max_pool_len is None:
        max_pool = int(seq_lens.max().item()) if num_tokens else 0
    else:
        max_pool = int(max_pool_len)
    num_reqs = cum_query_lens.shape[0]
    out = torch.full(
        (num_tokens, max_pool), float("-inf"), dtype=torch.float32, device=qbar.device
    )
    if num_tokens == 0 or max_pool == 0:
        return out
    req_pow2 = _next_power_of_2(max(1, num_reqs))
    head_dim = qbar.shape[-1]
    index_kpool = 4
    if num_tokens >= _BASE_GEMM_MIN_ROWS:
        grid = (num_reqs, (max_pool + _BASE_GEMM_BN - 1) // _BASE_GEMM_BN)
        _baseline_glm5_indexer_gemm_score_kernel[grid](
            qbar,
            cache,
            cum_query_lens,
            seq_lens,
            block_table,
            positions,
            out,
            token_start,
            max_pool,
            num_reqs,
            cache.shape[0],
            num_tokens,
            cache.stride(0),
            cache.stride(1),
            cache.stride(3),
            block_table.stride(0),
            block_table.stride(1),
            cache.shape[1],
            req_pow2,
            head_dim,
            index_kpool,
            _BASE_GEMM_BN,
            _BASE_GEMM_BM,
            num_warps=4,
            num_stages=1,
        )
    else:
        num_chunks = (max_pool + _BASE_POOL_CHUNK_SIZE - 1) // _BASE_POOL_CHUNK_SIZE
        _baseline_glm5_next_lightning_indexer_score_kernel[(num_tokens, num_chunks)](
            qbar,
            cache,
            cum_query_lens,
            seq_lens,
            block_table,
            positions,
            out,
            token_start,
            max_pool,
            num_reqs,
            cache.shape[0],
            cache.stride(0),
            cache.stride(1),
            cache.stride(3),
            block_table.stride(0),
            block_table.stride(1),
            cache.shape[1],
            req_pow2,
            head_dim,
            index_kpool,
            _BASE_POOL_CHUNK_SIZE,
            _BASE_POOL_SUBTILE_SIZE,
        )
    return out


# 25 production, stress, decode, and mixed-batch performance cases.
PERFORMANCE_CASES: list[dict[str, Any]] = [
    dict(name="prefill_4x2048_p6220", queries=[2048] * 4, pool=6220, pos=8192),
    dict(name="prefill_1x2048_p6220", queries=[2048], pool=6220, pos=8192),
    dict(name="prefill_8x1024_p6220", queries=[1024] * 8, pool=6220, pos=8192),
    dict(name="prefill_2x4096_p6220", queries=[4096] * 2, pool=6220, pos=16384),
    dict(name="stress_4x2048_p12440", queries=[2048] * 4, pool=12440, pos=8192),
    dict(name="tail_4x2048_p2049", queries=[2048] * 4, pool=2049, pos=8192),
    dict(name="ragged_3x300_p777", queries=[300] * 3, pool=777, pos=1024),
    dict(name="short_2x128_p2048", queries=[128] * 2, pool=2048, pos=4096),
    dict(name="causal_4x64_p1024", queries=[64] * 4, pool=1024, pos=0),
    dict(name="decode_4x4_p6220", queries=[4] * 4, pool=6220, pos=8192),
    dict(name="decode_1x1_p1024_full", queries=[1], pool=1024, pos=4095),
    dict(name="decode_1x1_p6220_full", queries=[1], pool=6220, pos=24879),
    dict(name="decode_8x1_p6220_full", queries=[1] * 8, pool=6220, pos=24879),
    dict(name="decode_16x1_p1024_full", queries=[1] * 16, pool=1024, pos=4095),
    dict(name="decode_32x1_p6220_half", queries=[1] * 32, pool=6220, pos=12439),
    dict(name="decode_64x1_p6220_full", queries=[1] * 64, pool=6220, pos=24879),
    dict(name="decode_8x4_p6220_full", queries=[4] * 8, pool=6220, pos=24879),
    dict(
        name="decode_mixed_lengths",
        queries=[1, 1, 1, 1, 0, 1, 4, 2],
        lengths=[6220, 4096, 2048, 1024, 0, 3073, 512, 6220],
        pool=6220,
        pos=24879,
    ),
    dict(
        name="mixed_small_prefill",
        queries=[1, 1, 1, 128],
        lengths=[2048, 1536, 1024, 2048],
        pool=2048,
        pos=8191,
    ),
    dict(
        name="mixed_large_prefill",
        queries=[1, 1, 64, 512],
        lengths=[4096, 3073, 2048, 4096],
        pool=4096,
        pos=16383,
    ),
    dict(
        name="prefill_mixed_lengths",
        queries=[64, 128, 256, 512],
        lengths=[512, 1024, 2048, 4096],
        pool=4096,
        pos=16383,
    ),
    dict(name="prefill_1x128_p96_start", queries=[128], pool=96, pos=0),
    dict(
        name="prefill_chunk_cross",
        queries=[256, 256],
        lengths=[2048, 3073],
        pool=3073,
        pos=8192,
        start=120,
        take=300,
    ),
    dict(name="prefill_2x127_p2048_full", queries=[127] * 2, pool=2048, pos=8191),
    dict(name="prefill_2x128_p2048_full", queries=[128] * 2, pool=2048, pos=8191),
]

BOUNDARY_CASES: list[dict[str, Any]] = [
    dict(
        name="decode_mixed_empty",
        queries=[0, 1, 0, 4, 2],
        lengths=[0, 97, 0, 193, 13],
        pool=193,
        pos=256,
    ),
    dict(
        name="prefill_mixed_empty",
        queries=[0, 257, 0, 257],
        lengths=[0, 193, 0, 95],
        pool=193,
        pos=256,
    ),
    dict(
        name="start_inside_and_cross",
        queries=[0, 35, 0, 100, 17],
        pool=197,
        pos=400,
        start=31,
        take=104,
    ),
    dict(name="start_decode", queries=[8, 0, 12], pool=99, pos=128, start=6, take=7),
    dict(name="nonpow_d93_p197", queries=[129, 137], pool=197, pos=512, dim=93),
    dict(name="nonpow_decode_d37", queries=[1, 3], pool=97, pos=256, dim=37),
    dict(name="channel_one", queries=[1, 2], pool=3, pos=0, dim=1),
    dict(name="wide_channel_d513", queries=[33], pool=97, pos=1024, dim=513),
    dict(name="strided_prefill", queries=[129, 137], pool=193, pos=512, strided=True),
    dict(name="strided_decode", queries=[2, 1], pool=97, pos=512, strided=True),
    dict(name="empty_queries", queries=[0, 0], pool=19, pos=0),
    dict(name="empty_requests", queries=[], pool=0, pos=0),
    dict(name="empty_pools", queries=[32, 4], pool=0, pos=0),
    dict(name="all_invisible", queries=[40], pool=97, pos=-1, fixed_pos=True),
    dict(name="padded_rows", queries=[4, 0], pool=97, pos=128, padding=3),
    dict(name="fp32_residual_decode", queries=[1, 2], pool=97, pos=512, residual=True),
    dict(
        name="fp32_residual_prefill",
        queries=[129, 137],
        pool=97,
        pos=512,
        residual=True,
    ),
    dict(name="gemm_crossover_minus", queries=[127], pool=97, pos=128),
    dict(name="gemm_crossover", queries=[128], pool=97, pos=128),
    dict(
        name="nonmonotonic_positions",
        queries=[129, 137],
        pool=193,
        arbitrary_positions=True,
    ),
    dict(name="gemm_d255_boundary", queries=[129], pool=97, pos=512, dim=255),
    dict(name="gemm_d256_prefill", queries=[129, 137], pool=197, pos=512, dim=256),
    dict(name="matvec_d256_decode", queries=[1, 4], pool=197, pos=512, dim=256),
    dict(name="matvec_d257_boundary", queries=[33], pool=97, pos=512, dim=257),
    dict(name="wide_channel_d1025", queries=[2, 1], pool=7, pos=32, dim=1025),
    dict(
        name="int32_metadata",
        queries=[129, 137],
        pool=101,
        pos=256,
        metadata_int32=True,
    ),
    dict(
        name="gemm_token_start_cross",
        queries=[17, 140, 0, 140, 120],
        pool=97,
        pos=256,
        start=21,
        take=390,
    ),
    dict(name="padded_gemm_rows", queries=[128, 0], pool=97, pos=256, padding=128),
    dict(name="page_nonpow_tail", queries=[128], pool=103, page=37, pos=512, dim=93),
    dict(
        name="gemm_token_start_cross_requests",
        queries=[17, 280, 0, 280, 240],
        pool=193,
        pos=256,
        start=21,
        take=790,
    ),
    dict(
        name="gemm_start_inside_single_request",
        queries=[321],
        pool=103,
        pos=256,
        start=17,
        take=256,
        dim=93,
    ),
    dict(
        name="gemm_empty_request_zero_pool",
        queries=[0, 257, 0, 257],
        lengths=[0, 0, 0, 101],
        pool=101,
        pos=256,
    ),
    dict(name="channel_one_visible", queries=[1, 2], pool=7, pos=128, dim=1),
    dict(name="gemm_all_invisible", queries=[129], pool=97, pos=-1, fixed_pos=True),
    dict(name="packed_matvec_wide_channel", queries=[33], pool=97, pos=512, dim=1024),
    dict(name="packed_matvec_strided", queries=[33], pool=97, pos=512, strided=True),
    dict(name="many_reqs_r80", queries=[1] * 80, pool=193, pos=512),
]

ALL_CASES: dict[str, dict[str, Any]] = {
    case["name"]: case for case in PERFORMANCE_CASES + BOUNDARY_CASES
}

QUICK_CASE_NAMES = {
    "prefill_4x2048_p6220",
    "ragged_3x300_p777",
    "causal_4x64_p1024",
    "decode_4x4_p6220",
    "decode_mixed_lengths",
    "mixed_small_prefill",
    "prefill_chunk_cross",
    "nonpow_d93_p197",
    "strided_prefill",
    "fp32_residual_prefill",
    "wide_channel_d1025",
    "many_reqs_r80",
    "padded_gemm_rows",
    "empty_queries",
    "all_invisible",
}


def _stride_tensor(x: torch.Tensor) -> torch.Tensor:
    shape = list(x.shape)
    shape[-1] *= 2
    storage = torch.empty(shape, dtype=x.dtype)
    view = storage[..., ::2]
    view.copy_(x)
    return view


def build_case_inputs(
    case: dict[str, Any], device: str | torch.device
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Build deterministic CPU-seeded inputs and preserve positive strides on device."""
    gen = torch.Generator().manual_seed(8817)
    queries = case["queries"]
    head_dim = case.get("dim", HEAD_DIM)
    pool = case["pool"]
    page_size = case.get("page", POOL_BLOCK)
    total_tokens = sum(queries) + case.get("padding", 0)
    num_pages = (pool + page_size - 1) // page_size
    num_blocks = max(1, num_pages * max(1, len(queries)) + 3)
    cache = (
        torch.rand((num_blocks, page_size, 1, head_dim), generator=gen) * 2 - 1
    ).bfloat16()
    query = (torch.rand((total_tokens, 4, head_dim), generator=gen) * 2 - 1).bfloat16()
    weights = torch.rand((total_tokens, 4), generator=gen)
    qbar = (query.float() * weights[..., None]).sum(1)
    if case.get("residual"):
        qbar.fill_(1)
        qbar[:, 1::2] = -1 + 2**-13
        cache.fill_(1)
    block_table = torch.arange(num_pages, dtype=torch.int32).repeat(len(queries), 1)
    for req_idx in range(len(queries)):
        block_table[req_idx] = (
            block_table[req_idx] + req_idx * max(1, num_pages) + req_idx * 7
        ) % num_blocks
    cum_query_lens = torch.tensor(queries, dtype=torch.int64).cumsum(0)
    seq_lens = torch.tensor(
        case.get("lengths", [pool] * len(queries)), dtype=torch.int64
    )
    pos_parts = []
    for req_tokens in queries:
        pos_part = (
            torch.zeros(req_tokens, dtype=torch.int64)
            if case.get("fixed_pos")
            else torch.arange(req_tokens)
        )
        pos_parts.append(pos_part + case.get("pos", 0))
    positions = torch.cat(pos_parts) if pos_parts else torch.empty(0, dtype=torch.int64)
    if case.get("padding"):
        positions = torch.cat(
            (positions, torch.full((case["padding"],), 512, dtype=torch.int64))
        )
    if case.get("arbitrary_positions"):
        positions = torch.randint(
            -1, 4 * pool + 7, (total_tokens,), generator=gen, dtype=torch.int64
        )
    token_start = case.get("start", 0)
    num_take = case.get("take", total_tokens - token_start)
    qbar = qbar[token_start : token_start + num_take].clone()
    cpu_tensors = [qbar, cache, cum_query_lens, seq_lens, block_table, positions]
    if case.get("metadata_int32"):
        cpu_tensors[2:] = [tensor.int() for tensor in cpu_tensors[2:]]
    if case.get("strided"):
        cpu_tensors = [_stride_tensor(tensor) for tensor in cpu_tensors]
    dev_tensors = []
    for cpu_tensor in cpu_tensors:
        dev_tensor = torch.empty_strided(
            cpu_tensor.size(),
            cpu_tensor.stride(),
            dtype=cpu_tensor.dtype,
            device=device,
        )
        dev_tensor.copy_(cpu_tensor)
        dev_tensors.append(dev_tensor)
    return (*dev_tensors, token_start), (*cpu_tensors, token_start)


def build_inputs(
    tokens_per_req: int,
    n_req: int,
    max_pool: int,
    pos_base: int = 0,
    seed: int = 0,
    device: str | torch.device | None = None,
):
    """Backward-compatible uniform-batch input builder."""
    dev = flaggems_vllm.device if device is None else device
    gen = torch.Generator().manual_seed(seed)
    total_q = tokens_per_req * n_req
    num_pages = (max_pool + POOL_BLOCK - 1) // POOL_BLOCK
    blocks = max(1, num_pages * max(1, n_req) + 3)
    cache = (
        (torch.rand((blocks, POOL_BLOCK, 1, HEAD_DIM), generator=gen) * 2 - 1)
        .bfloat16()
        .to(dev)
    )
    query = (
        (torch.rand((total_q, 4, HEAD_DIM), generator=gen) * 2 - 1).bfloat16().to(dev)
    )
    weights = torch.rand((total_q, 4), generator=gen).to(dev)
    bt = (
        torch.arange(num_pages, dtype=torch.int32, device=dev)
        .unsqueeze(0)
        .repeat(n_req, 1)
        .clone()
    )
    for r in range(n_req):
        bt[r] = (bt[r] + r * 7) % blocks
    cum_q = torch.arange(
        tokens_per_req,
        (n_req + 1) * tokens_per_req,
        tokens_per_req,
        dtype=torch.int64,
        device=dev,
    )
    seq_lens = torch.full((n_req,), max_pool, dtype=torch.int64, device=dev)
    positions = (
        torch.arange(tokens_per_req, dtype=torch.int64, device=dev)
        .unsqueeze(0)
        .repeat(n_req, 1)
        .reshape(-1)
        + pos_base
    )
    qbar = (query.float() * weights.unsqueeze(-1)).sum(1).contiguous()
    return qbar, cache, cum_q, seq_lens, bt, positions


def reference_cpu_fp64(args: tuple[Any, ...]) -> torch.Tensor:
    """Independent CPU FP64 oracle with request-local gathers and exact visibility masks."""
    qbar, cache, cum_query_lens, seq_lens, block_table, positions, token_start = args
    max_pool_len = int(seq_lens.max()) if seq_lens.numel() else 0
    scores = torch.full(
        (qbar.shape[0], max_pool_len), -float("inf"), dtype=torch.float32
    )
    if not qbar.numel() or not max_pool_len:
        return scores
    prev_end = 0
    for req_idx, req_end in enumerate(cum_query_lens.tolist()):
        row_start = max(prev_end - token_start, 0)
        row_end = min(req_end - token_start, qbar.shape[0])
        prev_end = req_end
        if row_end <= row_start:
            continue
        req_pool_len = int(seq_lens[req_idx])
        if not req_pool_len:
            continue
        pool_indices = torch.arange(req_pool_len)
        page_size = cache.shape[1]
        keys = cache[
            block_table[req_idx, pool_indices // page_size].long(),
            pool_indices % page_size,
            0,
        ].double()
        values = (qbar[row_start:row_end].double() @ keys.T).float()
        visible_len = torch.minimum(
            (positions[token_start + row_start : token_start + row_end] + 1) // 4,
            seq_lens[req_idx],
        )
        scores[row_start:row_end, :req_pool_len] = values.masked_fill(
            pool_indices[None, :] >= visible_len[:, None], -float("inf")
        )
    return scores


def assert_scores_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    case_name: str,
    rtol: float = 2e-5,
    atol: float = 3e-5,
) -> None:
    """Assert exact shape/dtype/-inf mask and tight IEEE FP32 error bounds."""
    actual_cpu = actual.detach().cpu()
    assert (
        actual_cpu.shape == expected.shape
    ), f"{case_name}: shape {actual_cpu.shape} != {expected.shape}"
    assert (
        actual_cpu.dtype == torch.float32
    ), f"{case_name}: dtype {actual_cpu.dtype} != float32"
    assert not torch.isnan(actual_cpu).any(), f"{case_name}: NaN in output"
    assert not torch.isposinf(actual_cpu).any(), f"{case_name}: +inf in output"
    exp_mask = expected == float("-inf")
    act_mask = actual_cpu == float("-inf")
    assert torch.equal(act_mask, exp_mask), f"{case_name}: -inf mask mismatch"
    finite = ~exp_mask
    if finite.any():
        torch.testing.assert_close(
            actual_cpu[finite],
            expected[finite],
            rtol=rtol,
            atol=atol,
            msg=lambda m: f"{case_name}: {m}",
        )


@pytest.mark.indexer_gemm_score
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("case_name", list(ALL_CASES.keys()))
@torch.inference_mode()
def test_indexer_gemm_score_accuracy(monkeypatch, case_name):
    """Verify v0, v1, v2, bitwise v2 == v1, and dynamic v0->v1->v2->v0 switching."""
    if QUICK_MODE and case_name not in QUICK_CASE_NAMES:
        pytest.skip("excluded by --quick")
    case = ALL_CASES[case_name]
    dev_inputs, cpu_inputs = build_case_inputs(case, flaggems_vllm.device)
    expected = reference_cpu_fp64(cpu_inputs)

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    out_v0 = flaggems_vllm.indexer_gemm_score(*dev_inputs)
    assert_scores_close(out_v0, expected, f"{case_name}[v0]")

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    out_v1 = flaggems_vllm.indexer_gemm_score(*dev_inputs)
    assert_scores_close(out_v1, expected, f"{case_name}[v1]")

    host_max_pool_len = int(cpu_inputs[3].max().item()) if cpu_inputs[3].numel() else 0
    out_v1_host_len = flaggems_vllm.indexer_gemm_score(
        *dev_inputs, max_pool_len=host_max_pool_len
    )
    assert torch.equal(
        out_v1_host_len.detach().cpu(), out_v1.detach().cpu()
    ), f"{case_name}: explicit max_pool_len output must match default path"

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v2")
    out_v2 = flaggems_vllm.indexer_gemm_score(*dev_inputs)
    assert torch.equal(
        out_v2.detach().cpu(), out_v1.detach().cpu()
    ), f"{case_name}: v2 output must be bitwise identical to v1"

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    out_v0_again = flaggems_vllm.indexer_gemm_score(*dev_inputs)
    assert_scores_close(out_v0_again, expected, f"{case_name}[v0-after-v1]")


@pytest.mark.indexer_gemm_score
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
@torch.inference_mode()
def test_indexer_gemm_score_rejects_invalid_inputs(monkeypatch, version):
    """Verify ABI, dtype, shape, bounds, and version validation."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    dev_inputs, _ = build_case_inputs(
        ALL_CASES["decode_4x4_p6220"], flaggems_vllm.device
    )
    qbar, cache, ends, lens, bt, positions, start = dev_inputs

    with pytest.raises(ValueError):
        monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v9")
        flaggems_vllm.indexer_gemm_score(qbar, cache, ends, lens, bt, positions, start)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)

    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(
            qbar.bfloat16(), cache, ends, lens, bt, positions, start
        )
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(
            qbar.unsqueeze(0), cache, ends, lens, bt, positions, start
        )
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(
            qbar, cache.float(), ends, lens, bt, positions, start
        )
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(
            qbar[:, :64].contiguous(), cache, ends, lens, bt, positions, start
        )
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(
            qbar, cache, ends.float(), lens, bt, positions, start
        )
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(
            qbar, cache, ends[:-1], lens, bt, positions, start
        )
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(qbar, cache, ends, lens, bt, positions, -1)
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(qbar, cache, ends, lens, bt, positions, True)
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(qbar, cache, ends, lens, bt, positions[:1], 0)
    with pytest.raises(ValueError):
        neg_lens = lens.clone()
        neg_lens[0] = -1
        flaggems_vllm.indexer_gemm_score(
            qbar, cache, ends, neg_lens, bt, positions, start
        )
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(
            qbar, cache, ends, lens, bt[:, :1].contiguous(), positions, start
        )
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(
            qbar, cache[:0], ends, lens, bt, positions, start
        )
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(
            qbar, cache.cpu(), ends, lens, bt, positions, start
        )
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(
            qbar, cache, ends, lens, bt, positions, start, max_pool_len=-1
        )
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(
            qbar, cache, ends, lens, bt, positions, start, max_pool_len=True
        )
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(
            qbar,
            cache,
            ends,
            lens,
            bt[:, :1].contiguous(),
            positions,
            start,
            max_pool_len=cache.shape[1] + 1,
        )
    with pytest.raises(ValueError):
        flaggems_vllm.indexer_gemm_score(
            qbar[:0],
            cache,
            ends[:0],
            lens[:0],
            bt[:0],
            positions[:0],
            0,
            max_pool_len=1,
        )


@pytest.mark.indexer_gemm_score
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@torch.inference_mode()
def test_indexer_gemm_score_v0_does_not_initialize_operator_extensions(monkeypatch):
    """Ensure GET_FLAGGEMS_VERSION=v0 never imports or initializes TLE/DSA extensions."""
    vendor = flaggems_vllm.vendor_name
    backend = importlib.import_module(
        f"flaggems_vllm.runtime.backend._{vendor}.ops.indexer_gemm_score"
    )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("v0 initialized an operator extension")

    initializer = "_init_ascend_tle" if vendor == "ascend" else "_init_hcu_tle"
    monkeypatch.setattr(backend, initializer, forbidden)
    for case_name in (
        "ragged_3x300_p777",
        "decode_4x4_p6220",
        "mixed_small_prefill",
        "wide_channel_d1025",
    ):
        case = ALL_CASES[case_name]
        dev_inputs, cpu_inputs = build_case_inputs(case, flaggems_vllm.device)
        expected = reference_cpu_fp64(cpu_inputs)
        actual = flaggems_vllm.indexer_gemm_score(*dev_inputs)
        assert_scores_close(actual, expected, f"v0-iso:{case_name}")


def _make_noncontiguous_cache(cache: torch.Tensor, layout_kind: str) -> torch.Tensor:
    """Create a non-contiguous view of BF16 cache [blocks, page, 1, head_dim]."""
    num_blocks, page_size, _, head_dim = cache.shape
    if layout_kind == "padded_block":
        backing = torch.empty(
            (num_blocks, page_size + 8, 1, head_dim),
            dtype=cache.dtype,
            device=cache.device,
        )
        backing.fill_(float("nan"))
        view = backing[:, :page_size, :, :]
    elif layout_kind == "padded_block_and_page":
        backing = torch.empty(
            (num_blocks, page_size + 7, 1, head_dim + 13),
            dtype=cache.dtype,
            device=cache.device,
        )
        backing.fill_(float("nan"))
        view = backing[:, :page_size, :, :head_dim]
    elif layout_kind == "strided_dim":
        backing = torch.empty(
            (num_blocks, page_size, 1, head_dim * 2),
            dtype=cache.dtype,
            device=cache.device,
        )
        backing.fill_(float("nan"))
        view = backing[..., ::2]
    else:
        raise ValueError(f"unknown layout_kind: {layout_kind}")
    view.copy_(cache)
    assert not view.is_contiguous()
    return view


@pytest.mark.indexer_gemm_score
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize(
    "layout_kind",
    ["padded_block", "padded_block_and_page", "strided_dim"],
)
@torch.inference_mode()
def test_indexer_gemm_score_noncontiguous_cache_zero_copy(monkeypatch, layout_kind):
    """Verify strided/padded cache views run without .contiguous() copies across all kernels."""
    vendor = flaggems_vllm.vendor_name
    backend = importlib.import_module(
        f"flaggems_vllm.runtime.backend._{vendor}.ops.indexer_gemm_score"
    )
    for case_name in (
        "prefill_1x2048_p6220",
        "ragged_3x300_p777",
        "decode_4x4_p6220",
        "wide_channel_d1025",
    ):
        case = ALL_CASES[case_name]
        dev_inputs, cpu_inputs = build_case_inputs(case, flaggems_vllm.device)
        qbar, cache, ends, lens, block_table, positions, token_start = dev_inputs
        strided_cache = _make_noncontiguous_cache(cache, layout_kind)
        expected = reference_cpu_fp64(cpu_inputs)

        _, norm_cache, _, _, _, _ = backend._normalize_inputs(
            qbar, strided_cache, ends, lens, block_table, positions
        )
        assert norm_cache.data_ptr() == strided_cache.data_ptr()
        assert norm_cache.stride() == strided_cache.stride()

        for version in ("v0", "v1"):
            monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
            actual = flaggems_vllm.indexer_gemm_score(
                qbar, strided_cache, ends, lens, block_table, positions, token_start
            )
            assert_scores_close(
                actual, expected, f"{layout_kind}:{case_name}[{version}]"
            )


@pytest.mark.indexer_gemm_score
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@torch.inference_mode()
def test_indexer_gemm_score_missing_tle_falls_back_to_v0(monkeypatch):
    """Ensure default v1 degrades cleanly to pure-Triton v0 when TLE modules are unavailable."""
    vendor = flaggems_vllm.vendor_name
    backend = importlib.import_module(
        f"flaggems_vllm.runtime.backend._{vendor}.ops.indexer_gemm_score"
    )
    real_import = importlib.import_module

    def missing_tle_import(name, package=None):
        if name.startswith("triton.experimental.tle"):
            raise ModuleNotFoundError(f"No module named '{name}'")
        return real_import(name, package)

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    monkeypatch.setattr(backend, "_TLE_AVAILABLE", None)
    monkeypatch.setattr(backend, "tle", None)
    if hasattr(backend, "dsa"):
        monkeypatch.setattr(backend, "dsa", None)
    monkeypatch.setattr(importlib, "import_module", missing_tle_import)

    for case_name in ("ragged_3x300_p777", "decode_4x4_p6220"):
        case = ALL_CASES[case_name]
        dev_inputs, cpu_inputs = build_case_inputs(case, flaggems_vllm.device)
        expected = reference_cpu_fp64(cpu_inputs)
        actual = flaggems_vllm.indexer_gemm_score(*dev_inputs)
        assert backend._TLE_AVAILABLE is False
        assert_scores_close(actual, expected, f"missing-tle:{case_name}")


@pytest.mark.indexer_gemm_score
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@torch.inference_mode()
def test_indexer_gemm_score_max_pool_len_avoids_host_sync(monkeypatch):
    """Ensure explicit max_pool_len executes GEMM and decode paths with zero metadata D2H syncs."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    for case_name in ("ragged_3x300_p777", "decode_4x4_p6220", "mixed_small_prefill"):
        case = ALL_CASES[case_name]
        dev_inputs, cpu_inputs = build_case_inputs(case, flaggems_vllm.device)
        expected = reference_cpu_fp64(cpu_inputs)
        host_max_pool_len = int(cpu_inputs[3].max().item())

        # Warm up compilation before guarding against host readbacks.
        warm = flaggems_vllm.indexer_gemm_score(
            *dev_inputs, max_pool_len=host_max_pool_len
        )
        assert_scores_close(warm, expected, f"no-sync-warm:{case_name}")

        def forbidden_sync(self, *_args, **_kwargs):
            if self.device.type != "cpu":
                raise AssertionError(
                    f"unexpected device-to-host sync on {self.device} tensor"
                )
            raise AssertionError("unexpected host sync")

        with monkeypatch.context() as guard:
            guard.setattr(torch.Tensor, "tolist", forbidden_sync)
            guard.setattr(torch.Tensor, "item", forbidden_sync)
            actual = flaggems_vllm.indexer_gemm_score(
                *dev_inputs, max_pool_len=host_max_pool_len
            )
        assert_scores_close(actual, expected, f"no-sync:{case_name}")


# ---------------------------------------------------------------- enflame

# The enflame implementation predates the Ascend/Hygon v0/v1/v2 operator
# contract and keeps its own accuracy harness against the matvec reference
# kernel.  These tests only run on GCU.

ENFLAME_FULL_CASES = (
    # tokens_per_req, n_req, max_pool, pos_base
    # ---- production shapes (kernel_details) ----
    (2048, 4, 6220, 8192),
    (2048, 1, 6220, 8192),
    # ---- stress shapes ----
    (1024, 8, 6220, 8192),
    (4096, 2, 6220, 16384),
    (2048, 4, 12440, 8192),
    (2048, 4, 2049, 8192),
    (300, 3, 777, 1024),
    (128, 2, 2048, 4096),
    (64, 4, 1024, 0),
    (4, 4, 6220, 8192),
)
ENFLAME_CASES = (
    (ENFLAME_FULL_CASES[0], ENFLAME_FULL_CASES[2], ENFLAME_FULL_CASES[6])
    if QUICK_MODE
    else ENFLAME_FULL_CASES
)


def _matvec_reference(qbar, cache, cum_q, seq_lens, bt, positions, kpool=4):
    """The exact replaced per-token scorer kernel (same module; doubles as
    the accuracy reference and the perf baseline).  A pure-python loop
    reference is infeasible at the production shape (8192 x 6220)."""
    import importlib

    if flaggems_vllm.vendor_name == "enflame":
        import importlib.util
        from pathlib import Path

        # The shared reference kernel issues scalar int64 loads, which are
        # unreliable on GCU; narrow its metadata (the op under test accepts the
        # original int64 tensors and does the same internally).
        cum_q = cum_q.to(torch.int32)
        seq_lens = seq_lens.to(torch.int32)
        positions = positions.to(torch.int32)
        _ref_path = (
            Path(__file__).resolve().parents[1]
            / "src/flaggems_vllm/runtime/backend/_enflame/ops/indexer_gemm_score.py"
        )
        _spec = importlib.util.spec_from_file_location(
            "_enflame_ref_indexer_gemm_score", _ref_path
        )
        m = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(m)
    else:
        m = importlib.import_module(
            "flaggems_vllm.runtime.backend._ascend.ops.indexer_gemm_score"
        )

    num_tokens, head_dim = qbar.shape
    max_pool = int(seq_lens.max().item())
    num_reqs = cum_q.shape[0]
    out = torch.full(
        (num_tokens, max_pool), float("-inf"), dtype=torch.float32, device=qbar.device
    )
    num_chunks = (max_pool + m.TRITON_POOL_CHUNK_SIZE - 1) // m.TRITON_POOL_CHUNK_SIZE
    m._glm5_next_lightning_indexer_score_kernel[(num_tokens, num_chunks)](
        qbar,
        cache,
        cum_q,
        seq_lens,
        bt,
        positions,
        out,
        0,
        max_pool,
        num_reqs,
        cache.shape[0],
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        bt.stride(0),
        bt.stride(1),
        cache.shape[1],
        m._next_power_of_2(max(1, num_reqs)),
        head_dim,
        kpool,
        m.TRITON_POOL_CHUNK_SIZE,
        m.TRITON_POOL_SUBTILE_SIZE,
    )
    return out


def _assert_single(tokens_per_req, n_req, max_pool, pos_base):
    """The actual parity assertions; executed in a fresh interpreter per case."""
    qbar, cache, cum_q, seq_lens, bt, positions = build_inputs(
        tokens_per_req, n_req, max_pool, pos_base, device=DEVICE
    )
    expected = _matvec_reference(qbar, cache, cum_q, seq_lens, bt, positions)
    actual = flaggems_vllm.indexer_gemm_score(
        qbar, cache, cum_q, seq_lens, bt, positions
    )
    if flaggems_vllm.vendor_name == "enflame":
        torch.gcu.synchronize()
    else:
        torch.npu.synchronize()
    # -inf mask must match exactly (visibility window)
    assert torch.equal(actual == float("-inf"), expected == float("-inf"))
    m = expected != float("-inf")
    if m.any():
        # finite cells are reduction-order dependent; require top-64 sets to agree
        topk = min(64, int(m.sum(dim=1).max()))
        if topk > 0:
            i1 = torch.topk(expected, topk, dim=1).indices
            i2 = torch.topk(actual, topk, dim=1).indices
            s1 = torch.sort(i1, dim=1).values
            s2 = torch.sort(i2, dim=1).values
            inter = (s1[:, :, None] == s2[:, None, :]).any(-1).sum(1)
            flips = (topk - inter).clamp_min(0)
            assert (
                int(flips.max()) <= 1
            ), f"topk set mismatch: min inter {int(inter.min())}"
        torch.testing.assert_close(actual[m], expected[m], rtol=2e-2, atol=2e-2)


@pytest.mark.indexer_gemm_score
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "enflame",
    reason="the enflame scorer harness runs on GCU",
)
@pytest.mark.parametrize("tokens_per_req,n_req,max_pool,pos_base", ENFLAME_CASES)
def test_indexer_gemm_score_enflame_accuracy(tokens_per_req, n_req, max_pool, pos_base):
    """In-process by default; set FGEMMS_SUBPROCESS=1 for per-case isolation."""
    import os

    if not os.environ.get("FGEMMS_SUBPROCESS"):
        _assert_single(tokens_per_req, n_req, max_pool, pos_base)
        return

    import subprocess
    import sys
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[1])
    code = (
        "import sys, types;"
        "import triton.experimental as _te;"
        "_m = types.ModuleType('triton.experimental.tle');"
        "_l = types.ModuleType('triton.experimental.tle.language');"
        "_m.language = _l;"
        "sys.modules['triton.experimental.tle'] = _m;"
        "sys.modules['triton.experimental.tle.language'] = _l;"
        "_te.tle = _m;"
        "from tests.test_indexer_gemm_score import _assert_single;"
        "_assert_single(*(int(x) for x in sys.argv[1:]))"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [repo_root, os.path.join(repo_root, "src")]
        + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(tokens_per_req),
            str(n_req),
            str(max_pool),
            str(pos_base),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        cwd=repo_root,
    )
    assert (
        r.returncode == 0
    ), f"case ({tokens_per_req},{n_req},{max_pool},{pos_base}) failed:\n{r.stderr[-800:]}"
