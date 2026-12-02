# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Hygon implementation of vLLM logprob selection.

Reuse the common selection and scoring kernels, with Hygon-specific launch
limits for sorting and a sampled-token-only logits path.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.logprob import (
    _BATCH_CLUSTER_THRESHOLD,
    _MAX_TOPK_BLOCK,
    LogprobsTensors,
    LogprobTokenIdsState,
    _merge_four_sorted_runs_kernel,
    _merge_sorted_token_runs_kernel,
    _sort_token_chunks_kernel,
    _topk_chunk_candidates_kernel,
    _topk_merge_candidates_kernel,
    _tuned_logprob_kernel,
    _unpack_sorted_token_indices_kernel,
    compute_token_logprobs,
)
from flaggems_vllm.utils import libentry


@triton.jit
def _rank_chunks(
    logits_ptr,
    sampled_ptr,
    partial_ptr,
    logits_stride,
    vocab_size,
    NUM_CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    sampled_id = tl.load(sampled_ptr + row)
    sampled_value = tl.load(logits_ptr + row * logits_stride + sampled_id)
    positions = chunk * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(
        logits_ptr + row * logits_stride + positions,
        mask=positions < vocab_size,
        other=0,
    )
    count = tl.sum(((positions < vocab_size) & (values >= sampled_value)).to(tl.int32))
    tl.store(partial_ptr + row * NUM_CHUNKS + chunk, count)


@triton.jit
def _finish_sampled_rank(
    logits_ptr,
    sampled_ptr,
    partial_ptr,
    scores_ptr,
    ranks_ptr,
    logits_stride,
    vocab_size,
    NUM_CHUNKS: tl.constexpr,
    REDUCE_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    chunks = tl.arange(0, REDUCE_BLOCK)
    counts = tl.load(
        partial_ptr + row * NUM_CHUNKS + chunks,
        mask=chunks < NUM_CHUNKS,
        other=0,
    )
    sampled_id = tl.load(sampled_ptr + row)
    sampled_value = tl.load(logits_ptr + row * logits_stride + sampled_id)
    rank = tl.sum(counts)
    padded_tail = (8192 - vocab_size % 8192) % 8192
    rank += tl.where(sampled_value == float("-inf"), padded_tail, 0)
    tl.store(scores_ptr + row, sampled_value.to(tl.float32))
    tl.store(ranks_ptr + row, rank.to(tl.int64))


_rank_chunks_entry = libentry()(_rank_chunks)
_finish_sampled_rank_entry = libentry()(_finish_sampled_rank)


def _sampled_logits_and_rank(logits, sampled_token_ids, cu_num_logits):
    batch_size, vocab_size = logits.shape
    block = 1024
    num_chunks = triton.cdiv(vocab_size, block)
    partial = torch.empty(
        (batch_size, num_chunks), dtype=torch.int32, device=logits.device
    )
    scores = torch.empty((batch_size, 1), dtype=torch.float32, device=logits.device)
    ranks = torch.empty(batch_size, dtype=torch.int64, device=logits.device)
    with runtime.torch_device_fn.device(logits.device):
        _rank_chunks_entry[(batch_size, num_chunks)](
            logits,
            sampled_token_ids,
            partial,
            logits.stride(0),
            vocab_size,
            NUM_CHUNKS=num_chunks,
            BLOCK=block,
            num_warps=4,
            num_stages=1,
        )
        _finish_sampled_rank_entry[(batch_size,)](
            logits,
            sampled_token_ids,
            partial,
            scores,
            ranks,
            logits.stride(0),
            vocab_size,
            NUM_CHUNKS=num_chunks,
            REDUCE_BLOCK=triton.next_power_of_2(num_chunks),
            num_warps=4,
            num_stages=1,
        )
    is_tensor = isinstance(cu_num_logits, torch.Tensor)
    return LogprobsTensors(
        logprob_token_ids=sampled_token_ids.unsqueeze(-1),
        logprobs=scores,
        selected_token_ranks=ranks,
        cu_num_generated_tokens=None if is_tensor else cu_num_logits,
        cu_num_generated_tokens_tensor=cu_num_logits if is_tensor else None,
    )


@lru_cache(maxsize=None)
def _shared_memory_bytes(device: torch.device) -> int:
    index = (
        device.index
        if device.index is not None
        else runtime.torch_device_fn.current_device()
    )
    properties = runtime.torch_device_fn.get_device_properties(index)
    return getattr(properties, "shared_memory_per_block", 32 * 1024)


def _full_sort_tile(device: torch.device) -> int:
    shared_bytes = _shared_memory_bytes(device)
    # Bound the four-run merge's uint64 key working set to shared memory.
    # Reserve headroom for the rest of the kernel.
    max_keys = max(256, min(4096, shared_bytes // (4 * 8)))
    return 1 << (max_keys.bit_length() - 1)


def _hygon_topk_indices(
    logits: torch.Tensor,
    k: int,
    sampled_token_ids: torch.Tensor | None = None,
    fused_scores: torch.Tensor | None = None,
    fused_ranks: torch.Tensor | None = None,
    fused_logprobs: bool = False,
) -> torch.Tensor:
    vocab_size = logits.shape[-1]
    if k > vocab_size:
        raise RuntimeError("selected index k out of range")
    pack_sampled = sampled_token_ids is not None
    if k <= 32:
        batch_size = logits.shape[0]
        block_size = 1024
        topk_pad = triton.next_power_of_2(k)
        num_chunks = triton.cdiv(vocab_size, block_size)
        candidates = torch.empty(
            (batch_size, num_chunks * topk_pad),
            dtype=torch.uint64,
            device=logits.device,
        )
        indices = torch.empty(
            (batch_size, k + pack_sampled), dtype=torch.int64, device=logits.device
        )
        _topk_chunk_candidates_kernel[(batch_size, num_chunks)](
            logits,
            logits.stride(0),
            candidates,
            num_chunks,
            vocab_size,
            TOPK_PAD=topk_pad,
            BLOCK_SIZE=block_size,
        )
        _topk_merge_candidates_kernel[(batch_size,)](
            candidates,
            indices,
            sampled_token_ids if pack_sampled else indices,
            num_chunks,
            k,
            TOPK_PAD=topk_pad,
            MERGE_SIZE=triton.next_power_of_2(num_chunks * topk_pad),
            PACK_SAMPLED=pack_sampled,
        )
        return indices
    if k <= vocab_size:
        batch_size = logits.shape[0]
        below_vocab = 1 << max(0, (vocab_size - 1).bit_length() - 1)
        sort_chunk = min(_full_sort_tile(logits.device), below_vocab)
        num_chunks = triton.cdiv(vocab_size, sort_chunk)
        padded_chunks = triton.next_power_of_2(num_chunks)
        sorted_stride = padded_chunks * sort_chunk
        partial_lse = (
            torch.empty(
                (batch_size, 3, num_chunks),
                dtype=torch.float32,
                device=logits.device,
            )
            if fused_scores is not None
            else None
        )
        source = torch.empty(
            (batch_size, sorted_stride), dtype=torch.uint64, device=logits.device
        )
        destination = torch.empty_like(source)
        indices = torch.empty(
            (batch_size, k + pack_sampled), dtype=torch.int64, device=logits.device
        )
        _sort_token_chunks_kernel[(batch_size, padded_chunks)](
            logits,
            sampled_token_ids if pack_sampled else logits,
            logits.stride(0),
            source,
            partial_lse if fused_scores is not None else source,
            sorted_stride,
            vocab_size,
            NUM_CHUNKS=num_chunks,
            SORT_CHUNK=sort_chunk,
            COMPUTE_LSE=fused_logprobs,
            COMPUTE_RANK=fused_scores is not None,
            num_warps=8,
        )
        run_size = sort_chunk
        if sorted_stride >= 8 * sort_chunk:
            _merge_four_sorted_runs_kernel[
                (batch_size, sorted_stride // (4 * sort_chunk))
            ](source, destination, sorted_stride, RUN_SIZE=sort_chunk, num_warps=8)
            source, destination = destination, source
            run_size = 4 * sort_chunk
        while run_size < sorted_stride:
            final = run_size * 2 >= sorted_stride
            _merge_sorted_token_runs_kernel[(batch_size, triton.cdiv(vocab_size, 128))](
                source,
                destination,
                indices,
                sampled_token_ids if pack_sampled else indices,
                logits,
                logits.stride(0),
                fused_scores if fused_scores is not None else indices,
                fused_ranks if fused_ranks is not None else indices,
                partial_lse if fused_scores is not None else source,
                sorted_stride,
                vocab_size,
                k,
                RUN_SIZE=run_size,
                SEARCH_STEPS=run_size.bit_length() + 1,
                BLOCK_SIZE=128,
                PACK_SAMPLED=pack_sampled,
                FINAL=final,
                FUSED_LOGITS=fused_scores is not None and not fused_logprobs,
                FUSED_LOGPROBS=fused_logprobs,
                NUM_CHUNKS=num_chunks,
                LSE_BLOCK=triton.next_power_of_2(num_chunks),
            )
            if not final:
                source, destination = destination, source
            run_size *= 2
        if sorted_stride == sort_chunk:
            _unpack_sorted_token_indices_kernel[(batch_size, 1)](
                source,
                sorted_stride,
                indices,
                sampled_token_ids if pack_sampled else indices,
                vocab_size,
                k,
                BLOCK_SIZE=sort_chunk,
                PACK_SAMPLED=pack_sampled,
            )
        return indices


def compute_topk_scores(
    logits: torch.Tensor,
    num_logprobs: int,
    sampled_token_ids: torch.Tensor,
    cu_num_logits: list[int] | torch.Tensor | None = None,
    logprob_token_ids_state: "LogprobTokenIdsState | None" = None,
    expanded_idx_mapping: torch.Tensor | None = None,
    max_per_req_token_ids: int = 0,
    logits_mode: bool = False,
) -> LogprobsTensors:
    if logits_mode and num_logprobs == 0 and max_per_req_token_ids == 0:
        return _sampled_logits_and_rank(logits, sampled_token_ids, cu_num_logits)
    assert num_logprobs >= 0
    batch_size, vocab_size = logits.shape
    token_ranks = torch.empty(batch_size, dtype=torch.int64, device=logits.device)
    fused_full = (
        max_per_req_token_ids == 0
        and num_logprobs == vocab_size
        and vocab_size > (1024 if batch_size < _BATCH_CLUSTER_THRESHOLD else 512)
    )
    if fused_full:
        scores = logits.new_empty((batch_size, vocab_size + 1), dtype=torch.float32)

    if max_per_req_token_ids == 0:
        # Fast path: no request asked for custom logprob_token_ids.
        logprob_token_ids = sampled_token_ids.unsqueeze(-1)
        if num_logprobs > 0:
            logprob_token_ids = _hygon_topk_indices(
                logits,
                num_logprobs,
                sampled_token_ids,
                scores if fused_full else None,
                token_ranks if fused_full else None,
                fused_logprobs=fused_full and not logits_mode,
            )
        if not logits_mode and not fused_full:
            scores = compute_token_logprobs(
                logits, logprob_token_ids, sampled_token_ids, token_ranks
            )
    else:
        # Some requests specified logprob_token_ids. Build the [batch_size,
        # 1 + max_cols] token_ids matrix and validity mask on the GPU via a
        # single triton kernel, overriding the topk columns with per-request
        # tokens where applicable.
        assert logprob_token_ids_state is not None
        assert expanded_idx_mapping is not None

        if num_logprobs > 0:
            topk_token_ids = _hygon_topk_indices(logits, num_logprobs)
        else:
            # This tensor just used as an int32 pointer, data not accessed.
            topk_token_ids = logprob_token_ids_state.token_ids.gpu

        num_cols = max(num_logprobs, max_per_req_token_ids)
        logprob_token_ids = sampled_token_ids.new_empty((batch_size, 1 + num_cols))
        valid_mask = torch.empty_like(logprob_token_ids, dtype=torch.bool)
        _tuned_logprob_kernel("logprob_fill_ids", triton.next_power_of_2(num_cols))[
            (batch_size,)
        ](
            logprob_token_ids,
            logprob_token_ids.stride(0),
            valid_mask,
            valid_mask.stride(0),
            sampled_token_ids,
            topk_token_ids,
            topk_token_ids.stride(0),
            expanded_idx_mapping,
            logprob_token_ids_state.num_token_ids.gpu,
            logprob_token_ids_state.token_ids.gpu,
            logprob_token_ids_state.token_ids.gpu.stride(0),
            NUM_TOPK=num_logprobs,
            NUM_COLS=num_cols,
        )
        if not logits_mode:
            scores = compute_token_logprobs(
                logits,
                logprob_token_ids,
                sampled_token_ids,
                token_ranks,
                valid_mask,
            )
    if logits_mode and not fused_full:
        num_scores = logprob_token_ids.shape[1]
        scores = logits.new_empty((batch_size, num_scores), dtype=torch.float32)
        scores_block_size = min(triton.next_power_of_2(num_scores), _MAX_TOPK_BLOCK)
        _tuned_logprob_kernel("logprob_triton_scores_ranks", scores_block_size)[
            (batch_size,)
        ](
            scores,
            token_ranks,
            logits,
            logits.stride(0),
            logprob_token_ids,
            logprob_token_ids.stride(0),
            sampled_token_ids,
            valid_mask if max_per_req_token_ids else logprob_token_ids,
            valid_mask.stride(0) if max_per_req_token_ids else 0,
            num_scores,
            vocab_size,
            COMPUTE_RANK=True,
            COMPUTE_LOGPROBS=False,
            HAS_MASK=max_per_req_token_ids > 0,
        )
    is_tensor = isinstance(cu_num_logits, torch.Tensor)
    return LogprobsTensors(
        logprob_token_ids=logprob_token_ids,
        logprobs=scores,
        selected_token_ranks=token_ranks,
        cu_num_generated_tokens=None if is_tensor else cu_num_logits,
        cu_num_generated_tokens_tensor=cu_num_logits if is_tensor else None,
    )
