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

"""Device-resident single-token FP8 paged MQA for MetaX C550."""

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fp8_fp4_paged_mqa_logits import (
    fp8_fp4_paged_mqa_logits as _generic,
)
from flaggems_vllm.ops.fp8_fp4_paged_mqa_logits_graph import _fill_logits
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _is_c550(device):
    return torch_device_fn.get_device_name(device) == "MetaX C550"


@triton.jit
def _schedule(lengths, jobs, stride_length, columns, rows, slots):
    """Map each live 256-token split to its row and first column."""
    r = tl.arange(0, 32)
    length = tl.load(lengths + r * stride_length, r < rows, other=0)
    counts = tl.cdiv(tl.minimum(tl.maximum(length, 0), columns), 256)
    ends = tl.cumsum(counts, axis=0)
    ids = tl.program_id(0) * 64 + tl.arange(0, 64)
    preceding = ids[:, None] >= ends[None, :]
    owner = tl.sum(preceding.to(tl.int32), axis=1)
    before = tl.sum(tl.where(preceding, counts[None, :], 0), axis=1)
    # Inactive jobs have owner 32, including when every input row is empty.
    tl.store(jobs + 2 * ids, owner, ids < slots)
    tl.store(jobs + 2 * ids + 1, (ids - before) * 256, ids < slots)


@triton.jit
def _score(
    q,
    cache,
    scales,
    weights,
    lengths,
    tables,
    jobs,
    logits,
    rows,
    columns,
    pages,
    stride_cache,
    stride_weights,
    stride_length,
    stride_table,
):
    # Each split has two 128-token tiles. Work is compacted at the front
    # of a static grid so capture and replay use identical launch sizes.
    pid = tl.program_id(0)
    job = (pid // 2) * 2
    row = tl.load(jobs + job)
    if row >= rows:
        return
    first = tl.load(jobs + job + 1) + (pid % 2) * 128
    length = tl.minimum(tl.load(lengths + row * stride_length), columns)
    if first >= length:
        return
    pos = first + tl.arange(0, 128)
    valid = pos < length
    page = tl.load(tables + row * stride_table + pos // 64, valid, other=0)
    page = tl.minimum(tl.maximum(page, 0), pages - 1).to(tl.int64)
    # A physical page contains 64x128 FP8 bytes, 64 FP32 scales, then
    # optional padding. Physical offsets may exceed the signed 32-bit range.
    offset = page * stride_cache
    scale = tl.load(scales + offset // 4 + 2048 + pos % 64, valid, other=0.0)
    result = tl.zeros([128], dtype=tl.float32)
    for head in tl.static_range(0, 32, 16):
        h = head + tl.arange(0, 16)
        weight = tl.load(weights + row * stride_weights + h)
        partial = tl.zeros([128, 16], dtype=tl.float32)
        for start in tl.static_range(0, 128, 64):
            d = start + tl.arange(0, 64)
            k = tl.load(
                cache + (offset + (pos % 64) * 128)[:, None] + d[None, :],
                mask=valid[:, None],
                other=0,
            )
            k = k.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            query = tl.load(q + row * 4096 + h[:, None] * 128 + d[None, :])
            query = query.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            partial = tl.dot(k, tl.trans(query), acc=partial, out_dtype=tl.float32)
        weighted = tl.maximum(partial * scale[:, None], 0.0) * weight[None, :]
        result += tl.sum(weighted, axis=1)
    tl.store(logits + row * columns + pos, result, mask=valid)


def fp8_fp4_paged_mqa_logits(
    q,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    schedule_metadata,
    max_model_len,
    clean_logits=False,
):
    """Read lengths on-device and avoid materializing a flat KV cache.

    Legacy schedule_metadata is opaque. Rebuild the small split map from
    the live lengths on each call, including each graph replay.
    """
    logger.debug("GEMS_METAX FP8_FP4_PAGED_MQA_LOGITS")
    values, scale = q
    rows = values.shape[0]
    if not (
        scale is None
        and 1 <= rows <= 32
        and values.shape[1:] == (1, 32, 128)
        and values.dtype == torch.float8_e4m3fn
        and values.is_contiguous()
        and 4096 <= max_model_len <= 67584
        and kv_cache.shape[1:] == (64, 1, 132)
        and kv_cache.shape[0] > 0
        and kv_cache.dtype == torch.uint8
        and kv_cache.stride(0) >= 64 * 132
        and kv_cache.stride(0) % 4 == 0
        and kv_cache.stride(1) == 132
        and kv_cache.stride(2) % 4 == 0
        and kv_cache.stride(3) == 1
        and kv_cache.storage_offset() % 4 == 0
        and weights.shape == (rows, 32)
        and weights.stride(1) == 1
        and weights.dtype == torch.float32
        and context_lens.shape in ((rows,), (rows, 1))
        and context_lens.dtype == block_tables.dtype == torch.int32
        and block_tables.ndim == 2
        and block_tables.shape[0] == rows
        and block_tables.shape[1] * 64 >= max_model_len
        and block_tables.stride(1) == 1
        and values.is_cuda
        and all(
            t.device == values.device
            for t in (kv_cache, weights, context_lens, block_tables)
        )
        and _is_c550(values.device)
    ):
        return _generic(
            q,
            kv_cache,
            weights,
            context_lens,
            block_tables,
            schedule_metadata,
            max_model_len,
            clean_logits,
        )

    logger.debug("GEMS_METAX scheduled FP8 paged MQA")
    slots = rows * triton.cdiv(max_model_len, 256)
    jobs = torch.empty((slots, 2), device=values.device, dtype=torch.int32)
    out = torch.empty((rows, max_model_len), device=values.device, dtype=torch.float32)
    with torch_device_fn.device(values.device):
        _schedule[(triton.cdiv(slots, 64),)](
            context_lens,
            jobs,
            context_lens.stride(0),
            max_model_len,
            rows,
            slots,
            num_warps=4,
        )
        _fill_logits[(triton.cdiv(out.numel(), 1024),)](
            out,
            out.numel(),
            clean_logits,
            1024,
            num_warps=4,
        )
        _score[(slots * 2,)](
            values.view(torch.uint8),
            kv_cache,
            kv_cache.view(torch.float32),
            weights,
            context_lens,
            block_tables,
            jobs,
            out,
            rows,
            max_model_len,
            kv_cache.shape[0],
            kv_cache.stride(0),
            weights.stride(0),
            context_lens.stride(0),
            block_tables.stride(0),
            num_warps=4,
        )
    return out
