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

"""Accuracy tests, CPU reference, and frozen 5877f5c0 baseline for kpool_state_compress."""

from __future__ import annotations

import importlib
import math
import os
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
_IS_ENFLAME = flaggems_vllm.vendor_name == "enflame"
_IS_DUAL_VENDOR = (flaggems_vllm.vendor_name == "ascend" and _NPU_AVAILABLE) or (
    flaggems_vllm.vendor_name == "hygon" and _CUDA_AVAILABLE
)
_IS_SUPPORTED_VENDOR = _IS_DUAL_VENDOR or _IS_ENFLAME

CASES: tuple[dict[str, Any], ...] = (
    dict(name="prefill8192", lens=[8192]),
    dict(name="prefill8184", lens=[8184]),
    dict(name="ragged4096_4090", lens=[4096, 4090]),
    dict(name="tail56", lens=[56]),
    dict(name="stress16384", lens=[16384]),
    dict(name="four_requests", lens=[2048] * 4),
    dict(name="history_ragged", lens=[100, 37], hist=[63, 65], invalid=True),
    dict(name="small64", lens=[64]),
    dict(name="single_no_pool", lens=[1]),
    dict(name="history8188", lens=[8188], hist=[95]),
    dict(name="mixed_decode_prefill", lens=[1, 35, 2, 0, 9], hist=[3, 29, 6, 0, 7]),
    dict(
        name="nonpower_pool3_dim95",
        lens=[33, 17],
        pool=3,
        dim=95,
        state_bs=7,
        index_bs=5,
    ),
    dict(
        name="nonpower_pool7_dim257",
        lens=[31, 11],
        pool=7,
        dim=257,
        hist=[13, 9],
        state_bs=6,
    ),
    dict(
        name="stride_all",
        lens=[41, 19],
        pool=5,
        dim=73,
        hist=[9, 7],
        strided=True,
        invalid=True,
    ),
    dict(name="fp16_inputs", lens=[35, 17], dtype="float16", hist=[7, 7]),
    dict(name="bf16_inputs", lens=[37, 5], dtype="bfloat16", hist=[5, 3]),
    dict(
        name="pool1",
        lens=[73],
        pool=1,
        dim=33,
        exclude_performance={
            "ascend": "frozen 5877f5c0 Triton baseline fails to compile on Ascend when BLOCK_P=1",
        },
    ),
    dict(name="pool33", lens=[69], pool=33, dim=65, hist=[33]),
    dict(name="dense_windows", lens=[81, 9], pool=4, hist=[7, 7], dense=True),
    dict(name="invalid_all_outputs", lens=[23], invalid_all=True),
    dict(name="padding_and_empty_request", lens=[0, 13, 0, 7], padding=5, invalid=True),
    dict(name="empty_tokens", lens=[0, 0]),
    dict(name="empty_requests", lens=[]),
    dict(name="long_pool_resource", lens=[65], pool=129, dim=129, hist=[128]),
)

ENFLAME_CASE_NAMES = {
    "prefill8192",
    "prefill8184",
    "ragged4096_4090",
    "tail56",
    "stress16384",
    "four_requests",
    "history_ragged",
    "small64",
    "single_no_pool",
    "history8188",
}

ALL_CASES: dict[str, dict[str, Any]] = {case["name"]: case for case in CASES}
QUICK_CASE_NAMES = {
    "prefill8192",
    "ragged4096_4090",
    "history_ragged",
    "stride_all",
    "pool1",
    "dense_windows",
    "padding_and_empty_request",
    "empty_tokens",
    "long_pool_resource",
}


def performance_cases_for_vendor(vendor: str) -> list[dict[str, Any]]:
    """Return non-empty benchmark cases supported by the frozen baseline on ``vendor``."""
    selected = []
    for case in CASES:
        if sum(case["lens"]) == 0:
            continue
        if vendor in case.get("exclude_performance", {}):
            continue
        selected.append(case)
    return selected


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


# Frozen FlagGems-vLLM (5877f5c0b73ac221fe23419d1634783411b141e1) public Triton
# baseline used as the pre-optimization performance reference on Ascend and Hygon.
@triton.jit(do_not_specialize=["num_reqs", "num_tokens"])
def _baseline_glm5_next_kpool_state_compress_kernel(
    state_cache_ptr,
    indexer_cache_ptr,
    k_ptr,
    gate_score_ptr,
    ape_ptr,
    positions_ptr,
    cum_query_lens_ptr,
    seq_lens_ptr,
    state_slot_mapping_ptr,
    state_block_table_ptr,
    indexer_slot_mapping_ptr,
    num_reqs,
    num_tokens,
    k_stride_t: tl.constexpr,
    gate_score_stride_t: tl.constexpr,
    ape_stride_p: tl.constexpr,
    state_cache_stride_block: tl.constexpr,
    state_cache_stride_offset: tl.constexpr,
    state_cache_stride_d: tl.constexpr,
    indexer_cache_stride_block: tl.constexpr,
    indexer_cache_stride_offset: tl.constexpr,
    indexer_cache_stride_d: tl.constexpr,
    state_block_table_stride_req: tl.constexpr,
    state_block_table_stride_page: tl.constexpr,
    state_num_slots: tl.constexpr,
    indexer_num_slots: tl.constexpr,
    state_num_blocks: tl.constexpr,
    state_max_pages: tl.constexpr,
    state_block_size: tl.constexpr,
    indexer_block_size: tl.constexpr,
    REQ_POW2: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_D: tl.constexpr,
    T_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    dim_offsets = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    dim_mask = dim_offsets < HEAD_DIM

    req_offsets = tl.arange(0, REQ_POW2)
    query_ends = tl.load(
        cum_query_lens_ptr + req_offsets,
        mask=req_offsets < num_reqs,
        other=2147483647,
    )

    for i in tl.static_range(T_PER_PROG):
        token_idx = pid * T_PER_PROG + i
        if token_idx < num_tokens:
            req_id = tl.sum(tl.where(token_idx >= query_ends, 1, 0))
            req_id = tl.minimum(req_id, num_reqs - 1)

            k_row = tl.load(
                k_ptr + token_idx * k_stride_t + dim_offsets, mask=dim_mask, other=0.0
            )
            gate_row = tl.load(
                gate_score_ptr + token_idx * gate_score_stride_t + dim_offsets,
                mask=dim_mask,
                other=0.0,
            )

            state_slot = tl.load(state_slot_mapping_ptr + token_idx).to(tl.int64)
            state_valid = (state_slot >= 0) & (state_slot < state_num_slots)
            safe_state_slot = tl.where(state_valid, state_slot, 0)
            state_block = safe_state_slot // state_block_size
            state_offset = safe_state_slot % state_block_size
            state_row_ptr = (
                state_cache_ptr
                + state_block * state_cache_stride_block
                + state_offset * state_cache_stride_offset
            )
            state_write_mask = dim_mask & state_valid
            tl.store(
                state_row_ptr + dim_offsets * state_cache_stride_d,
                k_row,
                mask=state_write_mask,
            )
            tl.store(
                state_row_ptr + (HEAD_DIM + dim_offsets) * state_cache_stride_d,
                gate_row,
                mask=state_write_mask,
            )

            indexer_slot = tl.load(indexer_slot_mapping_ptr + token_idx).to(tl.int64)
            indexer_valid = (indexer_slot >= 0) & (indexer_slot < indexer_num_slots)

            pos = tl.load(positions_ptr + token_idx).to(tl.int32)
            query_end = tl.load(cum_query_lens_ptr + req_id)
            prev_query_end = tl.load(
                cum_query_lens_ptr + req_id - 1, mask=req_id > 0, other=0
            )
            seq_len = tl.load(seq_lens_ptr + req_id)
            request_query_start = seq_len - (query_end - prev_query_end)

            pool_offsets = tl.arange(0, BLOCK_P)
            pool_mask = pool_offsets < POOL_SIZE
            pool_pos = pos - (POOL_SIZE - 1 - pool_offsets)
            eff_pos = tl.maximum(pool_pos, 0)
            in_window = pool_mask & (pool_pos >= request_query_start)

            src_row = prev_query_end + eff_pos - request_query_start
            src_row = tl.minimum(tl.maximum(src_row, 0), num_tokens - 1)
            window_mask = in_window[:, None] & dim_mask[None, :]
            pool_k_in = tl.load(
                k_ptr + src_row[:, None] * k_stride_t + dim_offsets[None, :],
                mask=window_mask,
                other=0.0,
            ).to(tl.float32)
            pool_g_in = tl.load(
                gate_score_ptr
                + src_row[:, None] * gate_score_stride_t
                + dim_offsets[None, :],
                mask=window_mask,
                other=0.0,
            ).to(tl.float32)

            page = tl.minimum(eff_pos // state_block_size, state_max_pages - 1)
            page_offset = eff_pos % state_block_size
            physical = tl.load(
                state_block_table_ptr
                + req_id * state_block_table_stride_req
                + page * state_block_table_stride_page,
                mask=pool_mask,
                other=0,
            ).to(tl.int64)
            physical = tl.minimum(tl.maximum(physical, 0), state_num_blocks - 1)
            hist_addr = (
                physical[:, None] * state_cache_stride_block
                + page_offset[:, None] * state_cache_stride_offset
            )
            hist_mask = pool_mask[:, None] & (~in_window)[:, None] & dim_mask[None, :]
            pool_k_hist = tl.load(
                state_cache_ptr
                + hist_addr
                + dim_offsets[None, :] * state_cache_stride_d,
                mask=hist_mask,
                other=0.0,
            ).to(tl.float32)
            pool_g_hist = tl.load(
                state_cache_ptr
                + hist_addr
                + (HEAD_DIM + dim_offsets[None, :]) * state_cache_stride_d,
                mask=hist_mask,
                other=0.0,
            ).to(tl.float32)

            pool_k = tl.where(in_window[:, None], pool_k_in, pool_k_hist)
            pool_g = tl.where(in_window[:, None], pool_g_in, pool_g_hist)

            ape = tl.load(
                ape_ptr + pool_offsets[:, None] * ape_stride_p + dim_offsets[None, :],
                mask=pool_mask[:, None] & dim_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            scores = tl.where(pool_mask[:, None], pool_g + ape, float("-inf"))
            score_max = tl.max(scores, axis=0)
            weights = tl.exp(scores - score_max[None, :])
            weights = weights / tl.sum(weights, axis=0)[None, :]
            compressed = tl.sum(weights * pool_k, axis=0)

            safe_indexer_slot = tl.where(indexer_valid, indexer_slot, 0)
            indexer_block = safe_indexer_slot // indexer_block_size
            indexer_offset = safe_indexer_slot % indexer_block_size
            tl.store(
                indexer_cache_ptr
                + indexer_block * indexer_cache_stride_block
                + indexer_offset * indexer_cache_stride_offset
                + dim_offsets * indexer_cache_stride_d,
                compressed,
                mask=dim_mask & indexer_valid,
            )


def flagos_baseline(
    state_cache: torch.Tensor,
    indexer_cache: torch.Tensor,
    k: torch.Tensor,
    gate_score: torch.Tensor,
    ape: torch.Tensor,
    positions: torch.Tensor,
    cum_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    state_slot_mapping: torch.Tensor,
    state_block_table: torch.Tensor,
    indexer_slot_mapping: torch.Tensor,
    index_kpool: int,
) -> None:
    """Invoke the frozen 5877f5c0 FlagGems-vLLM Triton baseline with Ascend UB launch guards."""
    num_tokens, head_dim = k.shape
    num_reqs = cum_query_lens.shape[0]
    if num_tokens == 0 or num_reqs == 0:
        return None

    is_npu = k.device.type == "npu"
    orig_state, orig_indexer = state_cache, indexer_cache
    if is_npu:
        state_cache = orig_state.contiguous()
        indexer_cache = orig_indexer.contiguous()

    if not k.is_contiguous():
        k = k.contiguous()
    if not gate_score.is_contiguous():
        gate_score = gate_score.contiguous()
    if not ape.is_contiguous():
        ape = ape.contiguous()
    if not positions.is_contiguous():
        positions = positions.contiguous()
    if not cum_query_lens.is_contiguous():
        cum_query_lens = cum_query_lens.contiguous()
    if not seq_lens.is_contiguous():
        seq_lens = seq_lens.contiguous()
    if not state_slot_mapping.is_contiguous():
        state_slot_mapping = state_slot_mapping.contiguous()
    if not state_block_table.is_contiguous():
        state_block_table = state_block_table.contiguous()
    if not indexer_slot_mapping.is_contiguous():
        indexer_slot_mapping = indexer_slot_mapping.contiguous()

    block_p = _next_power_of_2(index_kpool)
    if is_npu:
        budget = 4096 if (block_p <= 4 and head_dim % 16 == 0) else 2048
        limit = max(1, budget // block_p)
        max_block_d = min(128, 1 << (limit.bit_length() - 1))
        block_d = min(_next_power_of_2(head_dim), max_block_d)
        t_per_prog = min(8, max(1, budget // (block_p * block_d)))
    else:
        block_d = min(_next_power_of_2(head_dim), 128)
        t_per_prog = int(os.environ.get("A2_T_PER_PROG", "8"))

    _baseline_glm5_next_kpool_state_compress_kernel[
        (triton.cdiv(num_tokens, t_per_prog), triton.cdiv(head_dim, block_d))
    ](
        state_cache,
        indexer_cache,
        k,
        gate_score,
        ape,
        positions,
        cum_query_lens,
        seq_lens,
        state_slot_mapping,
        state_block_table,
        indexer_slot_mapping,
        num_reqs,
        num_tokens,
        k.stride(0),
        gate_score.stride(0),
        ape.stride(0),
        state_cache.stride(0),
        state_cache.stride(1),
        state_cache.stride(2),
        indexer_cache.stride(0),
        indexer_cache.stride(1),
        indexer_cache.stride(-1),
        state_block_table.stride(0),
        state_block_table.stride(1),
        state_cache.shape[0] * state_cache.shape[1],
        indexer_cache.shape[0] * indexer_cache.shape[1],
        state_cache.shape[0],
        state_block_table.shape[1],
        state_cache.shape[1],
        indexer_cache.shape[1],
        _next_power_of_2(max(1, num_reqs)),
        head_dim,
        index_kpool,
        block_p,
        block_d,
        t_per_prog,
    )
    if is_npu:
        if orig_state is not state_cache:
            orig_state.copy_(state_cache)
        if orig_indexer is not indexer_cache:
            orig_indexer.copy_(indexer_cache)
    return None


def copy_tensor(x: torch.Tensor, device: str | None = None) -> torch.Tensor:
    result = torch.empty_strided(
        x.shape, x.stride(), dtype=x.dtype, device=device or x.device
    )
    result.copy_(x)
    return result


def clone_args(args: tuple[Any, ...], device: str | None = None) -> tuple[Any, ...]:
    return tuple(
        copy_tensor(x, device) if isinstance(x, torch.Tensor) else x for x in args
    )


def _stride(x: torch.Tensor, enabled: bool) -> torch.Tensor:
    if not enabled:
        return x
    shape = list(x.shape)
    shape[-1] = shape[-1] * 2 + 1
    backing = torch.zeros(shape, dtype=x.dtype)
    result = backing[..., 1 : 1 + 2 * x.shape[-1] : 2]
    result.copy_(x)
    return result


def make_case(spec: dict[str, Any], seed: int = 20261105) -> tuple[Any, ...]:
    gen = torch.Generator().manual_seed(seed)
    lens = spec["lens"]
    hist = spec.get("hist", [0] * len(lens))
    pool, dim = spec.get("pool", 4), spec.get("dim", 128)
    sb, ib = spec.get("state_bs", 4), spec.get("index_bs", 16)
    dtype = getattr(torch, spec.get("dtype", "float32"))
    n = sum(lens)
    pad = spec.get("padding", 0)
    pages = [max(1, math.ceil((h + length) / sb)) for h, length in zip(hist, lens)]
    total_pages = sum(pages) + 3
    max_pages = max(pages, default=1)
    physical = torch.randperm(total_pages, generator=gen).to(torch.int32)
    table = torch.zeros((len(lens), max_pages), dtype=torch.int32)
    cursor = 0
    for req, count in enumerate(pages):
        table[req, :count] = physical[cursor : cursor + count]
        table[req, count:] = physical[cursor + count - 1]
        cursor += count
    state = torch.randn(total_pages, sb, 2 * dim, generator=gen)
    indexer = torch.randn(
        max(2, math.ceil((n + pad + 19) / ib)), ib, 1, dim, generator=gen
    ).to(torch.bfloat16)
    k = torch.randn(n + pad, dim, generator=gen).to(dtype)
    gate = torch.randn(n + pad, dim, generator=gen).to(dtype)
    ape = torch.randn(pool, dim, generator=gen)
    positions = (
        torch.cat([torch.arange(h, h + length) for h, length in zip(hist, lens)])
        if lens
        else torch.empty(0, dtype=torch.int64)
    )
    positions = torch.cat((positions, torch.full((pad,), -1))).long()
    cum = torch.tensor(lens, dtype=torch.int32).cumsum(0).to(torch.int32)
    seq = torch.tensor([h + length for h, length in zip(hist, lens)], dtype=torch.int32)
    state_slots = torch.full((n + pad,), -1, dtype=torch.int64)
    idx_slots = torch.full((n + pad,), -1, dtype=torch.int64)
    start = 0
    for req, (length, h) in enumerate(zip(lens, hist)):
        pos = positions[start : start + length]
        if length:
            state_slots[start : start + length] = (
                table[req, pos // sb].long() * sb + pos % sb
            )
            completes = ((pos + 1) % pool == 0) | (
                spec.get("dense", False) & (pos >= pool - 1)
            )
            rows = torch.arange(start, start + length)
            idx_slots[rows[completes]] = rows[completes] + 7
        start += length
    if spec.get("invalid", False) and n > 4:
        state_slots[1] = -1
        state_slots[-1] = total_pages * sb + 9
        idx_slots[2] = -1
        idx_slots[3] = indexer.shape[0] * ib + 17
    if spec.get("invalid_all", False):
        idx_slots[:] = -1
    args = (
        state,
        indexer,
        k,
        gate,
        ape,
        positions,
        cum,
        seq,
        state_slots,
        table,
        idx_slots,
        pool,
    )
    return tuple(
        _stride(x, spec.get("strided", False)) if isinstance(x, torch.Tensor) else x
        for x in args
    )


def cpu_reference(
    state: torch.Tensor,
    indexer: torch.Tensor,
    k: torch.Tensor,
    gate: torch.Tensor,
    ape: torch.Tensor,
    positions: torch.Tensor,
    cum: torch.Tensor,
    seq: torch.Tensor,
    slots: torch.Tensor,
    table: torch.Tensor,
    idx_slots: torch.Tensor,
    pool: int,
) -> None:
    """Independent vectorized CPU reference: reads historical rows before state writes."""
    if state.device.type != "cpu":
        raise ValueError("reference must execute on CPU")
    t, d = k.shape
    if t == 0 or cum.numel() == 0:
        return
    last = min(t, int(cum[-1]))
    requests = torch.searchsorted(cum.long(), torch.arange(last), right=True)
    valid_idx = (
        (idx_slots[:last] >= 0)
        & (idx_slots[:last] < indexer.shape[0] * indexer.shape[1])
        & (positions[:last] >= 0)
    )
    rows = torch.arange(last)[valid_idx]
    if rows.numel():
        req = requests[rows]
        prev = torch.cat((torch.zeros(1, dtype=cum.dtype), cum))[req].long()
        begin = seq[req].long() - (cum[req].long() - prev)
        pool_pos = positions[rows, None] - (pool - 1 - torch.arange(pool))[None, :]
        effective = pool_pos.clamp_min(0)
        current = (pool_pos >= begin[:, None]) & (pool_pos < seq[req, None])
        src = (prev[:, None] + effective - begin[:, None]).clamp(0, t - 1)
        page = (effective // state.shape[1]).clamp_max(table.shape[1] - 1)
        block = table[req[:, None], page].long().clamp(0, state.shape[0] - 1)
        offset = effective % state.shape[1]
        hist = state[block, offset].float()
        pk = torch.where(current[..., None], k[src].float(), hist[..., :d])
        pg = torch.where(current[..., None], gate[src].float(), hist[..., d:])
        weight = (pg + ape[:pool].float()).softmax(dim=1)
        result = (weight * pk).sum(dim=1)
        dst = idx_slots[rows]
        indexer[dst // indexer.shape[1], dst % indexer.shape[1], 0, :] = result.to(
            indexer.dtype
        )
    valid_state = (slots[:last] >= 0) & (slots[:last] < state.shape[0] * state.shape[1])
    dst = slots[:last][valid_state]
    state[dst // state.shape[1], dst % state.shape[1], :d] = k[:last][valid_state].to(
        state.dtype
    )
    state[dst // state.shape[1], dst % state.shape[1], d:] = gate[:last][
        valid_state
    ].to(state.dtype)


def chain_case(seed: int = 20261105) -> list[tuple[Any, ...]]:
    """Two-step call sequence sharing paged state so step 2 reads step 1 writes."""
    full = make_case(
        dict(name="chain", lens=[19, 13], pool=5, dim=71, state_bs=4), seed=seed
    )
    first_rows = torch.tensor([0, 1, 19, 20, 21], dtype=torch.int64)
    second_rows = torch.tensor(
        list(range(2, 19)) + list(range(22, 32)), dtype=torch.int64
    )
    steps = []
    for rows, lengths, seq in (
        (first_rows, [2, 3], [2, 3]),
        (second_rows, [17, 10], [19, 13]),
    ):
        state, indexer, k, g, ape, pos, cum, sl, slots, bt, isl, pool = full
        steps.append(
            (
                state,
                indexer,
                k[rows],
                g[rows],
                ape,
                pos[rows],
                torch.tensor(lengths, dtype=torch.int32).cumsum(0).to(torch.int32),
                torch.tensor(seq, dtype=torch.int32),
                slots[rows],
                bt,
                isl[rows],
                pool,
            )
        )
    return steps


def _sync() -> None:
    if flaggems_vllm.vendor_name == "enflame":
        torch.gcu.synchronize()
    elif flaggems_vllm.device == "npu":
        torch.npu.synchronize()
    else:
        torch.cuda.synchronize()


def _assert_matches(
    actual: tuple[Any, ...], expected: tuple[Any, ...], label: str
) -> None:
    torch.testing.assert_close(
        actual[0].detach().cpu(),
        expected[0],
        rtol=0,
        atol=0,
        equal_nan=True,
        msg=lambda m: f"{label}[state]: {m}",
    )
    torch.testing.assert_close(
        actual[1].detach().cpu().float(),
        expected[1].float(),
        rtol=2e-2,
        atol=2e-2,
        equal_nan=True,
        msg=lambda m: f"{label}[indexer]: {m}",
    )


@pytest.mark.kpool_state_compress
@pytest.mark.skipif(
    not _IS_SUPPORTED_VENDOR, reason="requires Ascend, Hygon, or Enflame"
)
@pytest.mark.parametrize("case_name", list(ALL_CASES.keys()))
@torch.inference_mode()
def test_kpool_state_compress_accuracy(monkeypatch, case_name):
    """Verify v0, v1, v2, bitwise v2 == v1, and dynamic v0->v1->v2->v0 switching."""
    if _IS_ENFLAME and case_name not in ENFLAME_CASE_NAMES:
        pytest.skip("extended edge case targets Ascend/Hygon dual backend")
    if QUICK_MODE and case_name not in QUICK_CASE_NAMES:
        pytest.skip("excluded by --quick")
    cpu = make_case(ALL_CASES[case_name])
    expected = clone_args(cpu)
    cpu_reference(*expected)

    if _IS_ENFLAME:
        actual = clone_args(cpu, "gcu")
        ret = flaggems_vllm.kpool_state_compress(*actual)
        _sync()
        assert ret is None, f"{case_name}[enflame] must return None"
        _assert_matches(actual, expected, f"{case_name}[enflame]")
        return

    outputs = {}
    for label, version in (
        ("v0", "v0"),
        ("v1", "v1"),
        ("v2", "v2"),
        ("v0_after_v1", "v0"),
    ):
        monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        actual = clone_args(cpu, flaggems_vllm.device)
        ret = flaggems_vllm.kpool_state_compress(*actual)
        _sync()
        assert ret is None, f"{case_name}[{label}] must return None"
        _assert_matches(actual, expected, f"{case_name}[{label}]")
        outputs[label] = (actual[0].detach().cpu(), actual[1].detach().cpu())

    assert torch.equal(outputs["v2"][0], outputs["v1"][0]), f"{case_name}: v2!=v1 state"
    assert torch.equal(
        outputs["v2"][1], outputs["v1"][1]
    ), f"{case_name}: v2!=v1 indexer"


@pytest.mark.kpool_state_compress
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
@torch.inference_mode()
def test_kpool_state_compress_cross_invocation_and_repeated_history(
    monkeypatch, version
):
    """Verify multi-step paged-state handoff and idempotent repeated history reads."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    steps_cpu = chain_case()
    ref_state = copy_tensor(steps_cpu[0][0])
    ref_indexer = copy_tensor(steps_cpu[0][1])
    dev_state = copy_tensor(steps_cpu[0][0], flaggems_vllm.device)
    dev_indexer = copy_tensor(steps_cpu[0][1], flaggems_vllm.device)
    for step in steps_cpu:
        cpu_reference(ref_state, ref_indexer, *step[2:])
        dev_rest = clone_args(step[2:], flaggems_vllm.device)
        flaggems_vllm.kpool_state_compress(dev_state, dev_indexer, *dev_rest)
        _sync()
    _assert_matches(
        (dev_state, dev_indexer), (ref_state, ref_indexer), f"chain[{version}]"
    )

    # Repeated invocation over the same historical window must remain deterministic.
    hist_cpu = make_case(ALL_CASES["history_ragged"])
    hist_expected = clone_args(hist_cpu)
    cpu_reference(*hist_expected)
    hist_dev = clone_args(hist_cpu, flaggems_vllm.device)
    flaggems_vllm.kpool_state_compress(*hist_dev)
    flaggems_vllm.kpool_state_compress(*hist_dev)
    _sync()
    _assert_matches(hist_dev, hist_expected, f"repeat[{version}]")


@pytest.mark.kpool_state_compress
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
@torch.inference_mode()
def test_kpool_state_compress_rejects_invalid_inputs(monkeypatch, version):
    """Verify ABI, dtype, shape, stride, device, and GET_FLAGGEMS_VERSION checks."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    args = clone_args(make_case(ALL_CASES["small64"]), flaggems_vllm.device)
    (sc, ic, k, g, ape, pos, cq, sl, ss, bt, isl, pool) = args

    with pytest.raises(ValueError):
        monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v9")
        flaggems_vllm.kpool_state_compress(*args)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)

    with pytest.raises(ValueError):
        flaggems_vllm.kpool_state_compress(
            sc, ic, k, g, ape, pos, cq, sl, ss, bt, isl, 0
        )
    with pytest.raises(ValueError):
        flaggems_vllm.kpool_state_compress(
            sc, ic, k, g, ape, pos, cq, sl, ss, bt, isl, True
        )
    with pytest.raises(ValueError):
        flaggems_vllm.kpool_state_compress(
            sc, ic, k[:, :64].contiguous(), g, ape, pos, cq, sl, ss, bt, isl, pool
        )
    with pytest.raises(ValueError):
        flaggems_vllm.kpool_state_compress(
            sc, ic, k, g, ape[:2], pos, cq, sl, ss, bt, isl, pool
        )
    with pytest.raises(ValueError):
        flaggems_vllm.kpool_state_compress(
            sc, ic, k, g, ape, pos.float(), cq, sl, ss, bt, isl, pool
        )
    with pytest.raises(ValueError):
        flaggems_vllm.kpool_state_compress(
            sc.cpu(), ic, k, g, ape, pos, cq, sl, ss, bt, isl, pool
        )


@pytest.mark.kpool_state_compress
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@torch.inference_mode()
def test_kpool_state_compress_v0_does_not_initialize_tle(monkeypatch):
    """Ensure GET_FLAGGEMS_VERSION=v0 never imports or initializes TLE extensions."""
    vendor = flaggems_vllm.vendor_name
    wrapper = importlib.import_module(
        f"flaggems_vllm.runtime.backend._{vendor}.ops.kpool_state_compress"
    )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("v0 initialized a TLE extension")

    monkeypatch.setattr(wrapper, "_load_tle", forbidden)
    for case_name in ("prefill8192", "history_ragged", "stride_all", "pool1"):
        cpu = make_case(ALL_CASES[case_name])
        expected = clone_args(cpu)
        cpu_reference(*expected)
        actual = clone_args(cpu, flaggems_vllm.device)
        flaggems_vllm.kpool_state_compress(*actual)
        _sync()
        _assert_matches(actual, expected, f"v0-iso:{case_name}")
