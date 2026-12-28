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
"""Batched n-gram embedding id generation for ragged prefill batches.

Drop-in replacement for ``torch.ops._C.ngram_compute_n_gram_ids`` from
``csrc/ngram_embedding_kernels.cu``: for every token and every n-gram
configuration, walk backward over the request's token table, accumulate the
weighted token terms modulo the per-embedder modulus, and offset the result
into the concatenated embedder table.
"""

import logging
import operator

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("ngram_compute_n_gram_ids"),
    key=["token_num", "num_configs"],
    strategy=["log", "log"],
    warmup=5,
    rep=20,
    cache_version="ngram-compute-n-gram-ids-v1",
)
@triton.jit(
    do_not_specialize=[
        "max_context_len",
        "table_numel",
        "batch_size",
    ]
)
def _ngram_compute_n_gram_ids_kernel(
    ne_weights_ptr,
    ne_mods_ptr,
    exclusive_ne_embedder_size_sums_ptr,
    exclusive_req_len_sums_ptr,
    ne_token_table_ptr,
    row_indices_ptr,
    column_starts_ptr,
    n_gram_ids_ptr,
    token_num,
    max_context_len,
    table_numel,
    num_configs,
    batch_size,
    NE_N: tl.constexpr,
    NE_K: tl.constexpr,
    BATCH_BITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    e = (pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
    zero_i64 = tl.zeros([], dtype=tl.int64)
    num_configs64 = zero_i64 + num_configs
    total = (zero_i64 + token_num) * num_configs64
    mask = e < total

    token = e // num_configs64
    config = (e % num_configs64).to(tl.int32)

    # Locate the request owning each token with a branchless binary search over
    # the exclusive request-length prefix sums. Starting at 0 finds the largest
    # index r with qsl[r] <= token; duplicate boundaries (empty requests) are
    # skipped to the last matching slot, which owns the token.
    req = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    max_req = batch_size - 1
    for step in tl.static_range(BATCH_BITS):
        shift = BATCH_BITS - 1 - step
        cand = req + (1 << shift)
        in_range = mask & (cand <= max_req)
        q = tl.load(
            exclusive_req_len_sums_ptr + cand, mask=in_range, other=2147483647
        ).to(tl.int64)
        take = in_range & (q <= token)
        req = tl.where(take, cand, req)

    q_first = tl.load(exclusive_req_len_sums_ptr).to(tl.int64)
    q_last = tl.load(exclusive_req_len_sums_ptr + batch_size).to(tl.int64)
    valid = mask & (token >= q_first) & (token < q_last)
    req = tl.where(valid, req, 0)

    q_start = tl.load(exclusive_req_len_sums_ptr + req, mask=valid, other=0).to(
        tl.int64
    )
    req_table_row = tl.load(row_indices_ptr + req, mask=valid, other=0).to(tl.int64)
    column_start = tl.load(column_starts_ptr + req, mask=valid, other=0).to(tl.int64)
    req_table_start = req_table_row * max_context_len
    table_idx = req_table_start + column_start + (token - q_start)

    ne_mod = tl.load(ne_mods_ptr + config, mask=valid, other=1).to(tl.int64)
    ne_mod_u64 = ne_mod.to(tl.uint64)
    exclusive_offset = tl.load(
        exclusive_ne_embedder_size_sums_ptr + config, mask=valid, other=0
    ).to(tl.int64)
    num_terms = config // NE_K + 2
    weight_base = config.to(tl.int64) * NE_N

    n_gram_id = tl.zeros([BLOCK_SIZE], dtype=tl.uint64)
    active = valid
    for j in tl.static_range(NE_N):
        step_active = active & (j < num_terms)
        pos = table_idx - j
        in_req = (pos >= req_table_start) & (pos >= 0) & (pos < table_numel)
        step_active = step_active & in_req
        safe_pos = tl.where(step_active, pos, req_table_start)
        tok = tl.load(ne_token_table_ptr + safe_pos, mask=step_active, other=-1).to(
            tl.int64
        )
        keep = step_active & (tok >= 0)
        weight = tl.load(ne_weights_ptr + weight_base + j, mask=keep, other=0).to(
            tl.int64
        )
        product = tok.to(tl.uint64) * weight.to(tl.uint64)
        term = product % ne_mod_u64
        n_gram_id += tl.where(keep, term, tl.zeros([], dtype=tl.uint64))
        active = keep

    n_gram_id = n_gram_id % ne_mod_u64
    n_gram_id += exclusive_offset.to(tl.uint64)
    tl.store(n_gram_ids_ptr + e, n_gram_id.to(tl.int32), mask=valid)


def _index(value, name):
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None


def _check_tensor(name, tensor, dtype, device, ndim, shape=None):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.device != device:
        raise ValueError(f"{name} must be on the ne_weights device")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} dtype must be {dtype}, got {tensor.dtype}")
    if tensor.dim() != ndim:
        raise ValueError(f"{name} must be {ndim}D, got {tensor.dim()}D")
    if shape is not None and tuple(tensor.shape) != tuple(shape):
        raise ValueError(
            f"{name} shape must be {tuple(shape)}, got {tuple(tensor.shape)}"
        )
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_ngram_compute_inputs(
    ne_n,
    ne_k,
    ne_weights,
    ne_mods,
    exclusive_ne_embedder_size_sums,
    exclusive_req_len_sums,
    ne_token_table,
    row_indices,
    column_starts,
    n_gram_ids,
):
    """Validate arguments and normalize scalar n-gram configuration inputs."""
    ne_n = _index(ne_n, "ne_n")
    ne_k = _index(ne_k, "ne_k")
    if ne_n < 1:
        raise ValueError(f"ne_n must be positive, got {ne_n}")
    if ne_k < 0:
        raise ValueError(f"ne_k must be non-negative, got {ne_k}")
    num_configs = (ne_n - 1) * ne_k

    if not isinstance(ne_weights, torch.Tensor):
        raise TypeError("ne_weights must be a torch.Tensor")
    if ne_weights.device.type == "meta":
        raise NotImplementedError(
            "ngram_compute_n_gram_ids requires materialized tensors"
        )
    if ne_weights.device.type == "cpu":
        raise NotImplementedError(
            "ngram_compute_n_gram_ids requires accelerator tensors"
        )
    device = ne_weights.device

    _check_tensor(
        "ne_weights",
        ne_weights,
        torch.int32,
        device,
        3,
        shape=(ne_n - 1, ne_k, ne_n),
    )
    _check_tensor("ne_mods", ne_mods, torch.int32, device, 2, shape=(ne_n - 1, ne_k))
    mods_min = 1
    mods_max = 1
    if ne_mods.numel():
        mods_values = ne_mods.detach().cpu().reshape(-1).tolist()
        mods_min = min(mods_values)
        if mods_min <= 0:
            raise ValueError("ne_mods must contain only positive values")
        mods_max = max(mods_values)
    _check_tensor(
        "exclusive_ne_embedder_size_sums",
        exclusive_ne_embedder_size_sums,
        torch.int32,
        device,
        1,
        shape=(num_configs + 1,),
    )
    _check_tensor(
        "exclusive_req_len_sums",
        exclusive_req_len_sums,
        torch.int32,
        device,
        1,
    )
    if exclusive_req_len_sums.shape[0] < 1:
        raise ValueError("exclusive_req_len_sums must have at least one element")
    batch_size = exclusive_req_len_sums.shape[0] - 1

    _check_tensor("ne_token_table", ne_token_table, torch.int32, device, 2)
    _check_tensor(
        "row_indices",
        row_indices,
        torch.int64,
        device,
        1,
        shape=(batch_size,),
    )
    _check_tensor(
        "column_starts",
        column_starts,
        torch.int32,
        device,
        1,
        shape=(batch_size,),
    )
    _check_tensor("n_gram_ids", n_gram_ids, torch.int32, device, 2)
    if n_gram_ids.shape[1] != num_configs:
        raise ValueError(
            f"n_gram_ids must have {num_configs} columns, got {n_gram_ids.shape[1]}"
        )
    token_num = n_gram_ids.shape[0]
    return ne_n, ne_k, num_configs, batch_size, token_num, device, mods_min, mods_max


def ngram_compute_n_gram_ids(
    ne_n: int,
    ne_k: int,
    ne_weights: torch.Tensor,
    ne_mods: torch.Tensor,
    exclusive_ne_embedder_size_sums: torch.Tensor,
    exclusive_req_len_sums: torch.Tensor,
    ne_token_table: torch.Tensor,
    row_indices: torch.Tensor,
    column_starts: torch.Tensor,
    n_gram_ids: torch.Tensor,
) -> None:
    """Compute concatenated (offset) n-gram embedding ids in place.

    Args:
        ne_n: number of n-gram neighbor positions (including the current
            token); matches vLLM's ``emb_neighbor_num``.
        ne_k: number of embedding splits; matches vLLM's ``emb_split_num``.
        ne_weights: contiguous int32 ``[ne_n - 1, ne_k, ne_n]`` weights.
        ne_mods: contiguous int32 ``[ne_n - 1, ne_k]`` moduli.
        exclusive_ne_embedder_size_sums: contiguous int32
            ``[(ne_n - 1) * ne_k + 1]`` exclusive prefix sums of embedder
            table sizes.
        exclusive_req_len_sums: contiguous int32 ``[batch_size + 1]`` prefix
            sums of per-request token counts.
        ne_token_table: contiguous int32 ``[num_table_rows, max_context_len]``
            token table; negative entries stop the backward n-gram walk.
        row_indices: contiguous int64 ``[batch_size]`` table row per request.
        column_starts: contiguous int32 ``[batch_size]`` starting column of
            each request's current tokens in its table row.
        n_gram_ids: contiguous int32 ``[token_num, (ne_n - 1) * ne_k]`` output
            buffer.

    Returns:
        None. ``n_gram_ids`` is modified in place.
    """
    logger.debug("GEMS NGRAM_COMPUTE_N_GRAM_IDS")
    ne_n, ne_k, num_configs, batch_size, token_num, device, _mods_min, _mods_max = (
        _validate_ngram_compute_inputs(
            ne_n,
            ne_k,
            ne_weights,
            ne_mods,
            exclusive_ne_embedder_size_sums,
            exclusive_req_len_sums,
            ne_token_table,
            row_indices,
            column_starts,
            n_gram_ids,
        )
    )
    if token_num == 0 or num_configs == 0 or batch_size == 0:
        return

    batch_bits = max(1, (batch_size - 1).bit_length())

    def grid(meta):
        return (triton.cdiv(token_num * num_configs, meta["BLOCK_SIZE"]),)

    with runtime.torch_device_fn.device(device):
        _ngram_compute_n_gram_ids_kernel[grid](
            ne_weights,
            ne_mods,
            exclusive_ne_embedder_size_sums,
            exclusive_req_len_sums,
            ne_token_table,
            row_indices,
            column_starts,
            n_gram_ids,
            token_num,
            ne_token_table.shape[1],
            ne_token_table.numel(),
            num_configs,
            batch_size,
            NE_N=ne_n,
            NE_K=ne_k,
            BATCH_BITS=batch_bits,
        )


__all__ = ["ngram_compute_n_gram_ids"]
