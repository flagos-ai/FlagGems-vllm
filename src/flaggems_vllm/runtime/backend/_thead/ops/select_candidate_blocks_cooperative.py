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

"""Candidate-block selection for DeepSeek-V4.1 decode rows (T-Head backend).

Aligned with vLLM's ``select_candidate_blocks_cooperative``
(``vllm/models/deepseek_v41/nvidia/specialized_decode/attention/candidate_topk.py``).

Three steps, same as vLLM:

1. ``_block_scores_kernel`` -- per-block max of the logits row (NaN
   propagating), pinning the block of the newest token to ``+inf``, writing
   each row's valid block count and pre-filling ``out`` with ``-1``.
2. ``cooperative_topk`` -- top-k over each row's valid prefix.
3. ``_finalize_candidates_kernel`` -- always run; drops out-of-range or
   ``-inf`` ids.

Steps 1 and 3 are identical to vLLM's kernels. Step 2 calls
``flaggems_vllm.cooperative_topk``, resolved at call time so the vendor
implementation is the one used.

Output rows are unsorted and ``-1`` padding may sit anywhere; consumers treat
each row as a set.
"""

import torch
import triton
import triton.language as tl

RADIX_TOPK_WORKSPACE_SIZE = 1024 * 1024
AUTO_COOPERATIVE_MAX_ROWS = 64
SUPPORTED_K = (512, 1024, 2048)


# ---------------------------------------------------------------------------
# Stage 1: block scores -- identical to vLLM's _block_scores_kernel.
# ---------------------------------------------------------------------------
@triton.jit
def _max_with_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit(do_not_specialize=["width", "nblocks"])
def _block_scores_kernel(
    logits,
    ends,
    scores,
    lengths,
    out,
    stride_row,
    stride_col,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blocks = tl.program_id(1) * TILE + tl.arange(0, TILE)
    end = tl.load(ends + row)
    # Blocks from cdiv(end, BLOCK_SIZE) on score -inf and are not pinned, so
    # the top-k reads only this prefix of the row, the only part stored.
    limit = tl.minimum((tl.maximum(end, 0) + BLOCK_SIZE - 1) // BLOCK_SIZE, nblocks)
    if tl.program_id(1) == 0:
        tl.store(lengths + row, limit.to(tl.int32))
        # cooperative_topk may leave slots unwritten; they must read -1,
        # never a stale block id.
        for tile in range(0, K, TILE):
            slots = tile + tl.arange(0, TILE)
            tl.store(out + row * K + slots, -1, slots < K)
    offsets = tl.arange(0, triton.next_power_of_2(BLOCK_SIZE))
    cols = blocks[:, None] * BLOCK_SIZE + offsets[None, :]
    values = tl.load(
        logits + row * stride_row + cols * stride_col,
        (blocks[:, None] < nblocks)
        & (offsets[None, :] < BLOCK_SIZE)
        & (cols < end)
        & (cols < width),
        other=-float("inf"),
    )
    reduced = tl.reduce(values, 1, _max_with_nan)
    reduced = tl.where(
        (end > 0) & (blocks == (end - 1) // BLOCK_SIZE), float("inf"), reduced
    )
    tl.store(scores + row * nblocks + blocks, reduced, blocks < limit)


# ---------------------------------------------------------------------------
# Stage 3: finalize -- identical to vLLM's _finalize_candidates_kernel.
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["nblocks"])
def _finalize_candidates_kernel(
    out,
    scores,
    lengths,
    nblocks,
    K: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    index = tl.load(out + row * K + cols, cols < K, other=-1)
    valid = (index >= 0) & (index < tl.load(lengths + row))
    value = tl.load(
        scores + row * nblocks + index, (cols < K) & valid, other=-float("inf")
    )
    # Only -inf blocks become padding, as in vLLM's select_candidate_blocks.
    tl.store(
        out + row * K + cols,
        tl.where(valid & (value != -float("inf")), index, -1),
        cols < K,
    )


def supports_cooperative_candidates(num_rows: int, num_blocks: int, k: int) -> bool:
    """Whether `select_candidate_blocks_cooperative` takes `num_rows` rows of
    `num_blocks` blocks and `k` candidates (same bounds as vLLM)."""
    return (
        0 < num_rows <= AUTO_COOPERATIVE_MAX_ROWS
        and k in SUPPORTED_K
        and num_blocks % 4 == 0
    )


def _check_inputs(logits, row_ends, block_size, out):
    if logits.dim() != 2:
        raise ValueError("select_candidate_blocks_cooperative: logits must be 2D")
    if row_ends.dim() != 1 or not row_ends.is_contiguous():
        raise ValueError(
            "select_candidate_blocks_cooperative: row_ends must be contiguous 1D"
        )
    if out.dim() != 2 or not out.is_contiguous():
        raise ValueError(
            "select_candidate_blocks_cooperative: out must be contiguous 2D"
        )
    if not (logits.device == row_ends.device == out.device):
        raise ValueError(
            "select_candidate_blocks_cooperative: tensors must share one device"
        )
    if logits.dtype != torch.float32:
        raise NotImplementedError(
            f"select_candidate_blocks_cooperative: logits must be float32, got {logits.dtype}"
        )
    if row_ends.dtype != torch.int32:
        raise NotImplementedError(
            "select_candidate_blocks_cooperative: row_ends must be int32"
        )
    if out.dtype != torch.int32:
        raise NotImplementedError(
            "select_candidate_blocks_cooperative: out must be int32"
        )
    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError(
            "select_candidate_blocks_cooperative: block_size must be a positive int"
        )
    rows = logits.shape[0]
    if row_ends.shape[0] != rows or out.shape[0] != rows:
        raise ValueError(
            "select_candidate_blocks_cooperative: row counts of logits/row_ends/out differ"
        )
    if logits.stride(0) < 0 or logits.stride(1) < 0:
        raise NotImplementedError(
            "select_candidate_blocks_cooperative: negative logits strides"
        )


def select_candidate_blocks_cooperative(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
    workspace: torch.Tensor | None = None,
) -> None:
    """vLLM-aligned `select_candidate_blocks_cooperative` for decode rows.

    Args:
        logits: [rows, width] fp32 logits; row `i` is valid below
            `row_ends[i]`. Any non-negative strides.
        row_ends: Contiguous [rows] int32 row lengths in logits columns.
        block_size: Columns per candidate block.
        out: Contiguous [rows, k] int32 candidate block ids, -1 padded,
            unsorted; see `supports_cooperative_candidates` for the shapes.
        workspace: Optional uint8 scratch buffer for `cooperative_topk`
            (at least `RADIX_TOPK_WORKSPACE_SIZE` bytes). Allocated when
            omitted.
    """
    _check_inputs(logits, row_ends, block_size, out)
    rows, width = logits.shape
    k = out.shape[1]
    nblocks = triton.cdiv(width, block_size)
    if not supports_cooperative_candidates(rows, nblocks, k):
        raise NotImplementedError(
            "select_candidate_blocks_cooperative supports 0 < rows <= "
            f"{AUTO_COOPERATIVE_MAX_ROWS}, k in {SUPPORTED_K} and nblocks % 4 == 0; "
            f"got rows={rows}, nblocks={nblocks}, k={k}"
        )

    scores = logits.new_empty((rows, nblocks))
    lengths = torch.empty(rows, dtype=torch.int32, device=logits.device)

    _block_scores_kernel[(rows, triton.cdiv(nblocks, 128))](
        logits,
        row_ends,
        scores,
        lengths,
        out,
        *logits.stride(),
        width,
        nblocks,
        block_size,
        k,
        128,
    )
    if nblocks == 0:
        return  # out is already all -1

    if workspace is None:
        workspace = torch.empty(
            RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8, device=logits.device
        )

    # Resolved at call time (not import time) so the vendor's cooperative_topk
    # is used and to avoid a circular import with the package __init__.
    import flaggems_vllm

    flaggems_vllm.cooperative_topk(scores, lengths, out, workspace, k, nblocks)

    # Always run finalize, like vLLM.
    _finalize_candidates_kernel[(rows, triton.cdiv(k, 1024))](
        out, scores, lengths, nblocks, k, 1024
    )
