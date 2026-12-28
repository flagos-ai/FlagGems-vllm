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

from __future__ import annotations

import math

import pytest
import torch

import flaggems_vllm

from . import base


def _inputs(shape, dtype, device):
    batch, max_query_len, num_heads, num_kv_heads, head_size, kv_len, page_size = shape
    pages = math.ceil(kv_len / page_size)
    table_width = pages + 2
    num_blocks = batch * table_width + 16
    q_lens = [max_query_len] + [1] * (batch - 1)

    q = torch.randn(sum(q_lens), num_heads, head_size, dtype=dtype, device=device) * 0.1
    physical = (
        torch.randn(
            num_blocks,
            page_size,
            num_kv_heads,
            2 * head_size,
            dtype=dtype,
            device=device,
        )
        * 0.1
    )
    kv_cache = physical.permute(0, 2, 1, 3)
    block_table = torch.empty(batch, table_width, dtype=torch.int32, device=device)
    for row in range(batch):
        block_table[row] = torch.arange(
            row * table_width,
            (row + 1) * table_width,
            dtype=torch.int32,
            device=device,
        )
    seq_lens = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    q_lens_t = torch.tensor(q_lens, dtype=torch.int32, device=device)
    cu_q = torch.cat(
        (
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.cumsum(q_lens_t, 0, dtype=torch.int32),
        )
    )
    yield q, kv_cache, block_table, seq_lens, cu_q, max_query_len, kv_len


def _mate_baseline(q, kv_cache, block_table, seq_lens, cu_q, max_q, max_k):
    from flash_attn_interface import flash_attn_varlen_func

    dim = q.shape[2]
    key, value = kv_cache.transpose(1, 2).split(dim, dim=-1)
    out = torch.empty_like(q)
    flash_attn_varlen_func(
        q=q,
        k=key,
        v=value,
        out=out,
        cu_seqlens_q=cu_q,
        max_seqlen_q=max_q,
        seqused_k=seq_lens,
        max_seqlen_k=max_k,
        softmax_scale=dim**-0.5,
        causal=False,
        block_table=block_table,
        scheduler_metadata=None,
        num_splits=0,
    )
    return out


def _gems_op(q, kv_cache, block_table, seq_lens, cu_q, max_q, max_k):
    if max_q == 1:
        return flaggems_vllm.paged_cross_attention(
            q, kv_cache, block_table, seq_lens, None, max_k, decode_only=True
        )
    q_lens = cu_q[1:] - cu_q[:-1]
    q_req_idx = torch.repeat_interleave(
        torch.arange(seq_lens.shape[0], dtype=torch.int32, device=q.device),
        q_lens,
    )
    return flaggems_vllm.paged_cross_attention(
        q, kv_cache, block_table, seq_lens, q_req_idx, max_k
    )


class PagedCrossAttentionBenchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        return [
            (64, 1, 20, 20, 64, 1500, 64),
            (128, 1, 20, 20, 64, 1500, 64),
            (64, 4, 20, 20, 64, 1500, 64),
            (128, 4, 20, 20, 64, 1500, 64),
        ]

    def set_shapes(self, shape_file_path=None):
        self.shapes = self.set_more_shapes()


@pytest.mark.paged_cross_attention
@pytest.mark.skipif(
    flaggems_vllm.device != "musa",
    reason="Paged cross-attention is MUSA-specific",
)
def test_paged_cross_attention():
    bench = PagedCrossAttentionBenchmark(
        op_name="paged_cross_attention",
        input_fn=_inputs,
        torch_op=_mate_baseline,
        gems_op=_gems_op,
        dtypes=[torch.float16],
    )
    bench.run()
