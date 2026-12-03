# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Split-K QSA output reduction for BF16 Hopper attention."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_splitk_merge(
    partial,
    lse_ptr,
    output,
    gate,
    num_rows,
    O_ROW: tl.constexpr,
    O_HEAD: tl.constexpr,
    G_ROW: tl.constexpr,
    G_HEAD: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    BS: tl.constexpr,
    BD: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    d = tl.program_id(2) * BD + tl.arange(0, BD)
    s = tl.arange(0, BS)
    split_offset = (s * num_rows + row) * NUM_HEADS + head
    lse = tl.load(lse_ptr + split_offset, s < SPLITS, -float("inf"))
    max_lse = tl.max(lse, axis=0)
    weight = tl.exp2(
        tl.where((s < SPLITS) & (max_lse > -float("inf")), lse - max_lse, -float("inf"))
    )
    denominator = tl.sum(weight, axis=0)
    p = tl.load(
        partial + split_offset.to(tl.int64)[:, None] * DIM + d[None, :],
        (s[:, None] < SPLITS) & (d[None, :] < DIM),
        0,
    )
    accum = tl.sum(p * weight[:, None], axis=0)
    norm = tl.where(denominator > 0, accum / denominator, 0.0)
    norm = norm.to(output.dtype.element_ty).to(tl.float32)
    g = tl.load(gate + row * G_ROW + head * G_HEAD + d, d < DIM, 0).to(tl.float32)
    tl.store(output + row * O_ROW + head * O_HEAD + d, norm * tl.sigmoid(g), d < DIM)


def qsa_splitk_merge(partial, lse, output, gate, *, block_dim=None, num_warps=2):
    """Reduce the partial PV values and apply the gate after output rounding."""
    splits, rows, heads, dim = partial.shape
    assert lse.shape == (splits, rows, heads)
    assert output.shape == gate.shape == (rows, heads, dim)
    assert partial.is_contiguous() and lse.is_contiguous()
    assert output.stride(2) == gate.stride(2) == 1
    if not rows:
        return
    bd = triton.next_power_of_2(dim) if block_dim is None else block_dim
    _qsa_splitk_merge[(rows, heads, triton.cdiv(dim, bd))](
        partial,
        lse,
        output,
        gate,
        rows,
        *output.stride()[:2],
        *gate.stride()[:2],
        heads,
        dim,
        splits,
        triton.next_power_of_2(splits),
        bd,
        num_warps=num_warps,
        num_stages=1,
    )
