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

"""Fused post-topk epilogue for the GLM lightning indexer on GCU."""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["token_start", "topk"])
def _indexer_epilogue_kernel(
    topk_vals_ptr,  # [rows, topk] fp32
    pool_ids_ptr,  # [rows, topk] int32
    positions_ptr,  # [num_tokens] int32
    output_ptr,  # [rows, 1, out_width] int32
    token_start,
    topk,
    POOL_TOPK: tl.constexpr,
    KPOOL: tl.constexpr,
    HIST_POW2: tl.constexpr,
    TOPK_POW2: tl.constexpr,
    POOL_OUT: tl.constexpr = False,
):
    t = tl.program_id(0)
    row = token_start + t
    pos = tl.load(positions_ptr + row)
    if POOL_OUT:
        jj = tl.arange(0, TOPK_POW2)
        m_out = jj < POOL_TOPK
        m_j = jj < topk
        vals = tl.load(topk_vals_ptr + row * topk + jj, mask=m_j, other=float("-inf"))
        p = tl.load(pool_ids_ptr + row * topk + jj, mask=m_j, other=0)
        p = tl.where((vals != float("-inf")) & m_j, p, -1)
        out_base = row * (POOL_TOPK + 1)
        tl.store(output_ptr + out_base + jj, p, mask=m_out)
        tail_pool = (pos + 1) // KPOOL
        tail_valid = (pos + 1) % KPOOL != 0
        tl.store(
            output_ptr + out_base + POOL_TOPK,
            tl.where(tail_valid, tail_pool, -1),
        )
    else:
        HIST: tl.constexpr = POOL_TOPK * KPOOL
        offs = tl.arange(0, HIST_POW2)
        m_out = offs < HIST
        j = offs // KPOOL
        o = offs % KPOOL
        m_j = (j < topk) & m_out
        vals = tl.load(topk_vals_ptr + row * topk + j, mask=m_j, other=float("-inf"))
        p = tl.load(pool_ids_ptr + row * topk + j, mask=m_j, other=0)
        p = tl.where((vals != float("-inf")) & m_j, p, -1)
        x = tl.where(p >= 0, p * KPOOL + o, -1)
        out_base = row * (HIST + KPOOL - 1)
        tl.store(output_ptr + out_base + offs, x, mask=m_out)
        tail_start = (pos + 1) // KPOOL * KPOOL
        tail_count = pos + 1 - tail_start
        ti = tl.arange(0, KPOOL)
        tail = tl.where(ti < tail_count, tail_start + ti, -1)
        tl.store(output_ptr + out_base + HIST + ti, tail, mask=ti < KPOOL - 1)


def indexer_epilogue(
    topk_vals: torch.Tensor,
    pool_ids: torch.Tensor,
    positions: torch.Tensor,
    token_start: int,
    pool_topk: int,
    kpool: int,
    pool_out: bool = False,
) -> torch.Tensor:
    """Expand topk pool selections (+ causal tail) into flat int32 rows."""
    logger.debug("GEMS_ENFLAME INDEXER_EPILOGUE")
    rows = topk_vals.shape[0]
    topk = topk_vals.shape[1]
    out_width = (pool_topk + 1) if pool_out else pool_topk * kpool + kpool - 1
    out = torch.empty((rows, 1, out_width), dtype=torch.int32, device=topk_vals.device)
    if rows == 0:
        return out
    # GCU miscompiles in-kernel int64 loads narrowed afterwards, so normalize
    # the index tensors on the host where the ATen cast is value-exact.
    if pool_ids.dtype == torch.int64:
        pool_ids = pool_ids.to(torch.int32)
    if positions.dtype == torch.int64:
        positions = positions.to(torch.int32)
    _indexer_epilogue_kernel[(rows,)](
        topk_vals,
        pool_ids,
        positions,
        out,
        token_start,
        topk,
        POOL_TOPK=pool_topk,
        KPOOL=kpool,
        HIST_POW2=triton.next_power_of_2(pool_topk * kpool),
        TOPK_POW2=triton.next_power_of_2(pool_topk),
        POOL_OUT=pool_out,
    )
    return out
