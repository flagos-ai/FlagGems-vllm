# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MetaX single-group sigmoid with a storage-dtype rounding boundary."""
import torch
import triton
import triton.language as tl

from flaggems_vllm.utils import tl_extra_shim

_materialized_sigmoid_exp2 = tl_extra_shim.exp2
_EXPERTS = 896
_TOPK = 16
_SCALE = 1.0
_MAX_ROWS = 4096


@triton.jit
def _single_group_sigmoid_topk(
    S,
    B,
    V,
    I,
    PADDING,
    TOPK: tl.constexpr,
    E: tl.constexpr,
    STRIDE: tl.constexpr,
    RENORM: tl.constexpr,
    FACTOR: tl.constexpr,
    BLOCK: tl.constexpr,
    SORT: tl.constexpr,
):
    token = tl.program_id(0)
    pos = tl.arange(0, TOPK)
    if PADDING is not None:
        if tl.load(PADDING + token):
            tl.store(V + token * TOPK + pos, 0.0)
            tl.store(I + token * TOPK + pos, -1)
            return
    e = tl.arange(0, BLOCK)
    scored = tl.load(S + token * STRIDE + e, e < E, -float("inf"))
    scored = (
        1.0
        / (
            1.0
            + _materialized_sigmoid_exp2(-scored.to(tl.float32) * 1.4426950408889634)
        )
    ).to(S.dtype.element_ty)
    bias = tl.load(B + e, e < E, 0.0).to(S.dtype.element_ty)
    native = scored + bias
    selection = tl.where(e < E, native.to(tl.float32), -float("inf"))
    max1 = tl.max(selection, 0)
    tied = (selection == max1) & (e < E)
    count = tl.sum(tied.to(tl.int32), 0)
    max2 = tl.max(tl.where(tied & (count == 1), -float("inf"), selection), 0)
    group = (max1 + max2).to(S.dtype.element_ty).to(tl.float32)
    proceed = (group == group) & (group != float("inf")) & (group != -float("inf"))
    vals = tl.full((TOPK,), 0.0, tl.float32)
    idxs = tl.full((TOPK,), 0, tl.int32)
    # When fewer than TOPK finite selections exist, preserve native repeated-max behavior.
    finite = tl.sum(
        (
            (selection == selection)
            & (selection != float("inf"))
            & (selection != -float("inf"))
            & (e < E)
        ).to(tl.int32),
        0,
    )
    no_nan = tl.sum((selection != selection).to(tl.int32), 0) == 0
    if SORT and finite >= TOPK and no_nan:
        bits = tl.where(selection == 0.0, 0, selection.to(tl.uint32, bitcast=True))
        ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000).to(
            tl.uint32
        )
        key = (ordered.to(tl.uint64) << 32) | (BLOCK - e).to(tl.uint64)
        top = tl.topk(key, TOPK)
        idxs = (BLOCK - (top & 0xFFFFFFFF)).to(tl.int32)
        raw = tl.load(S + token * STRIDE + idxs, idxs < E, -float("inf")).to(tl.float32)
        vals = (
            (1.0 / (1.0 + _materialized_sigmoid_exp2(-raw * 1.4426950408889634)))
            .to(S.dtype.element_ty)
            .to(tl.float32)
        )
    else:
        for j in range(TOPK):
            value = tl.max(selection, 0)
            idx = tl.min(tl.where(selection == value, e, E + 1), 0)
            raw = tl.load(S + token * STRIDE + idx, idx < E, -float("inf")).to(
                tl.float32
            )
            v = tl.where(
                idx < E,
                (1.0 / (1.0 + _materialized_sigmoid_exp2(-raw * 1.4426950408889634)))
                .to(S.dtype.element_ty)
                .to(tl.float32),
                -float("inf"),
            )
            vals = tl.where(pos == j, v, vals)
            idxs = tl.where(pos == j, idx, idxs)
            selection = tl.where(e == idx, -float("inf"), selection)
    if RENORM:
        scale = FACTOR / (tl.sum(vals, 0) + 1e-20)
    else:
        scale = FACTOR
    vals = vals * scale
    tl.store(V + token * TOPK + pos, tl.where(proceed, vals, 1.0 / TOPK))
    tl.store(I + token * TOPK + pos, tl.where(proceed, idxs, pos))


def materialized_topk(
    scores,
    bias,
    n_group,
    topk_group,
    topk,
    renormalize,
    factor,
    scoring_func,
    is_padding,
):
    rows, experts = scores.shape
    if not (
        scoring_func == 1
        and n_group == topk_group == 1
        and topk == _TOPK
        and renormalize
        and factor == _SCALE
        and experts == _EXPERTS
        and 1 <= rows <= _MAX_ROWS
        and scores.dtype in (torch.float32, torch.bfloat16)
        and bias.dtype in (torch.float32, torch.bfloat16)
        and scores.is_cuda
        and bias.device == scores.device
        and scores.stride(1) == 1
        and bias.numel() == experts
        and bias.is_contiguous()
    ):
        raise NotImplementedError(
            f"fp32_then_input requires group1/E{_EXPERTS}/top{_TOPK}, "
            f"renormalization with scale {_SCALE}, FP32/BF16 and 1..{_MAX_ROWS} rows"
        )
    values = torch.empty((rows, topk), dtype=torch.float32, device=scores.device)
    indices = torch.empty((rows, topk), dtype=torch.int32, device=scores.device)
    _single_group_sigmoid_topk[(rows,)](
        scores,
        bias,
        values,
        indices,
        is_padding,
        topk,
        experts,
        scores.stride(0),
        True,
        _SCALE,
        triton.next_power_of_2(experts),
        True,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return values, indices
