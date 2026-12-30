# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_EXPERTS = 256
_HIDDEN = 4096
_INTERMEDIATE = 256
_TOPK = 8
_MAX_CHUNK = 64
_MAX_TOKENS = 16384


@triton.jit
def _quantize_token(
    X,
    Packed,
    Q,
    Scale,
    R: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    INPUT: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, K)
    route = tl.load(Packed + row)
    if route < R:
        src = route // TOPK if INPUT else row
        value = tl.load(X + src * K + k).to(tl.float32)
        amax = tl.max(tl.abs(value))
        scale = tl.where(amax > 0, amax / 127.0, 1.0)
        scaled = tl.maximum(-127.0, tl.minimum(127.0, value / scale))
        low = tl.floor(scaled)
        remainder = scaled - low
        round_up = (remainder > 0.5) | (
            (remainder == 0.5) & (low.to(tl.int32) % 2 != 0)
        )
        tl.store(Q + row * K + k, (low + round_up.to(tl.float32)).to(tl.int8))
        tl.store(Scale + row, scale)
    else:
        tl.store(Q + row * K + k, 0)
        tl.store(Scale + row, 1.0)


@triton.jit
def _swiglu(
    GateUp, Y, SIZE: tl.constexpr, INTERMEDIATE: tl.constexpr, BLOCK: tl.constexpr
):
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = c // INTERMEDIATE * (2 * INTERMEDIATE) + c % INTERMEDIATE
    gate = tl.load(GateUp + pos, c < SIZE, other=0).to(tl.float32)
    up = tl.load(GateUp + pos + INTERMEDIATE, c < SIZE, other=0).to(tl.float32)
    tl.store(Y + c, gate / (1.0 + tl.exp(-gate)) * up, c < SIZE)


@triton.jit
def _merge(
    Down,
    Extra,
    Reverse,
    Weight,
    Out,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    PRIMARY_ROWS: tl.constexpr,
    OVERFLOW: tl.constexpr,
):
    token = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0.0, tl.float32)
    for i in range(TOPK):
        route = token * TOPK + i
        row = tl.load(Reverse + route)
        weight = tl.load(Weight + route)
        if OVERFLOW:
            if row >= PRIMARY_ROWS:
                value = tl.load(Extra + (row - PRIMARY_ROWS) * K + c)
            else:
                value = tl.load(Down + row * K + c)
        else:
            value = tl.load(Down + row * K + c)
        total += (value.to(tl.float32) * weight).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + token * K + c, total)


def _validate_native_moe(x, weights, topk_weights, topk_ids):
    e, k, i = _EXPERTS, _HIDDEN, _INTERMEDIATE
    expected = (
        ((e, 2 * i, k), torch.int8),
        ((e, k, i), torch.int8),
        ((e, 2 * i, 1), torch.float32),
        ((e, k, 1), torch.float32),
    )
    for tensor, (shape, dtype) in zip(weights, expected):
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(
                "Native MetaX W8A8 MoE requires TP8 MiMo expert weights and scales."
            )
    if any(t.shape[-1] % 16 or t.shape[-2] % 2 for t in weights[:2]):
        raise ValueError("Native MetaX W8A8 MoE requires K divisible by 16 and even N.")
    if (
        topk_ids.dtype not in (torch.int32, torch.int64)
        or not topk_weights.is_floating_point()
    ):
        raise ValueError(
            "Native MetaX W8A8 MoE requires integer router IDs and floating weights."
        )
    if not x.is_cuda or any(
        t.device != x.device or not t.is_contiguous()
        for t in (x, *weights, topk_weights, topk_ids)
    ):
        raise ValueError(
            "Native MetaX W8A8 MoE requires contiguous tensors on one device."
        )


def _native_moe_chunk_plan(device, tokens, weights, handles):
    routes = tokens * _TOPK
    i = _INTERMEDIATE
    w13, w2, s13, s2 = weights
    plans = []
    for handle, rows, topk, b, sb in (
        (handles[0], tokens, _TOPK, w13, s13),
        (handles[1], routes, 1, w2, s2),
    ):
        n, kk = b.shape[1:]
        a = torch.empty((rows, kk), dtype=torch.int8, device=device)
        sa = torch.empty((rows, 1), dtype=torch.float32, device=device)
        c = torch.empty((routes, n), dtype=torch.bfloat16, device=device)
        # The per-channel tile query uses the native group_size=None path.
        bm = handle.get_kernel_m(a, b, c, _EXPERTS, rows, n, kk, topk, mul_weight=False)
        if bm <= 0:
            raise NotImplementedError(
                f"Native MetaX W8A8 MoE does not support M={rows}, N={n}, K={kk}."
            )
        plans.append((handle, a, b, c, sa, sb.squeeze(-1), rows, topk, bm))

    middle = torch.empty((routes, i), dtype=torch.bfloat16, device=device)
    return plans, middle


def _native_moe_projection(plan, topk_weights, alignment):
    handle, a, b, c, sa, sb, rows, topk, _ = plan
    sorted_ids, expert_ids, post_pad = alignment
    n, k = b.shape[1:]
    # Preserve the output-side routing multiplication and rounding in _merge.
    handle(
        rows,
        n,
        k,
        _EXPERTS,
        sorted_ids.numel(),
        topk,
        a,
        b,
        c,
        sa,
        sb,
        None,
        topk_weights,
        sorted_ids,
        expert_ids,
        post_pad,
        False,
        is_blockwise=False,
        filter_expert=False,
    )


def _run_native_moe_chunk(
    x, topk_weights, topk_ids, out, plans, middle, route_ids, align
):
    tokens = x.shape[0]
    routes = tokens * _TOPK
    k, i = _HIDDEN, _INTERMEDIATE
    up, down = plans
    _, xq, _, gate_up, xs, _, _, _, bm13 = up
    _, yq, _, projected, ys, _, _, _, bm2 = down
    up_alignment = align(topk_ids, bm13, _EXPERTS, ignore_invalid_experts=True)
    down_alignment = up_alignment
    if bm2 != bm13:
        down_alignment = align(topk_ids, bm2, _EXPERTS, ignore_invalid_experts=True)

    _quantize_token[(tokens,)](x, route_ids, xq, xs, tokens, k, 1, True, num_warps=4)
    _native_moe_projection(up, topk_weights, up_alignment)
    _swiglu[(triton.cdiv(routes * i, 256),)](
        gate_up, middle, routes * i, i, 256, num_warps=4
    )
    _quantize_token[(routes,)](
        middle,
        route_ids,
        yq,
        ys,
        routes,
        i,
        1,
        False,
        num_warps=4,
    )
    _native_moe_projection(down, topk_weights.view(routes, 1), down_alignment)
    _merge[(tokens, k // 256)](
        projected,
        projected,
        route_ids,
        topk_weights,
        out,
        k,
        _TOPK,
        256,
        routes,
        False,
        num_warps=4,
    )


def _moe_native_decode(
    x, weights, topk_weights, topk_ids, out, context, moe_align_block_size
):

    _validate_native_moe(x, weights, topk_weights, topk_ids)
    handles, route_ids = context
    tokens = x.shape[0]
    chunk_tokens = min(tokens, _MAX_CHUNK)
    plan = _native_moe_chunk_plan(x.device, chunk_tokens, weights, handles)
    # Query both shapes before issuing the first MoE calculation.
    remainder = tokens % chunk_tokens
    tail = (
        _native_moe_chunk_plan(x.device, remainder, weights, handles)
        if remainder
        else plan
    )
    for start in range(0, tokens, chunk_tokens):
        end = min(start + chunk_tokens, tokens)
        rows = slice(start, end)
        plans, middle = plan if end - start == chunk_tokens else tail
        _run_native_moe_chunk(
            x[rows],
            topk_weights[rows],
            topk_ids[rows],
            out[rows],
            plans,
            middle,
            route_ids,
            moe_align_block_size,
        )


def _moe_native_prefill(x, weights, topk_weights, topk_ids, out, handles, *, prefill):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("MiMo W8A8 native prefill requires eager execution.")
    _validate_native_moe(x, weights, topk_weights, topk_ids)
    tokens = x.shape[0]
    routes = tokens * _TOPK
    w13, w2, s13, s2 = weights
    plans = []
    # Query both full-capacity shapes before issuing either projection.
    for handle, rows, topk, b, sb in (
        (handles[0], tokens, _TOPK, w13, s13),
        (handles[1], routes, 1, w2, s2),
    ):
        n, k = b.shape[1:]
        a = torch.empty((rows, k), dtype=torch.int8, device=x.device)
        sa = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
        c = torch.empty((routes, n), dtype=torch.bfloat16, device=x.device)
        # Per-channel scaling uses group_size=None and M counts valid routes.
        bm = handle._mctlass_op.mctlass_fuse_moe_get_kernel_m_basic(
            a,
            b,
            c,
            _EXPERTS,
            rows,
            n,
            k,
            routes,
            topk,
            None,
            False,
        )
        if bm <= 0:
            raise NotImplementedError(
                f"Native MetaX W8A8 prefill does not support M={routes}, N={n}, K={k}."
            )
        plans.append((handle, a, b, c, sa, sb.squeeze(-1), rows, topk, bm))

    up, down = plans
    _, xq, _, gate_up, xs, _, _, _, bm13 = up
    _, yq, _, projected, ys, _, _, _, bm2 = down
    if prefill is not None:
        arange = prefill.sequence
        moe_align_block_size = prefill.align
    route_ids = arange(routes, dtype=torch.int32, device=x.device)
    up_alignment = moe_align_block_size(
        topk_ids,
        bm13,
        _EXPERTS,
        ignore_invalid_experts=True,
    )
    down_alignment = up_alignment
    if bm2 != bm13:
        down_alignment = moe_align_block_size(
            topk_ids,
            bm2,
            _EXPERTS,
            ignore_invalid_experts=True,
        )
    middle = torch.empty((routes, _INTERMEDIATE), dtype=torch.bfloat16, device=x.device)
    _quantize_token[(tokens,)](
        x,
        route_ids,
        xq,
        xs,
        tokens,
        _HIDDEN,
        1,
        True,
        num_warps=4,
    )
    _native_moe_projection(up, topk_weights, up_alignment)
    # The caller produced all routes in physical order, with no overflow bank.
    dense = prefill is not None and 8192 <= tokens <= 16384

    def original_activation(q, scales):
        _swiglu[(routes,)](
            gate_up,
            middle,
            routes * _INTERMEDIATE,
            _INTERMEDIATE,
            256,
            num_warps=4,
        )
        _quantize_token[(routes,)](
            middle,
            route_ids,
            q,
            scales,
            routes,
            _INTERMEDIATE,
            1,
            False,
            num_warps=4,
        )

    if dense:
        prefill.aq(gate_up, yq, ys)
    else:
        original_activation(yq, ys)
    _native_moe_projection(down, topk_weights.view(routes, 1), down_alignment)

    def original_merge(result):
        _merge[(tokens, _HIDDEN // 256)](
            projected,
            projected,
            route_ids,
            topk_weights,
            result,
            _HIDDEN,
            _TOPK,
            256,
            routes,
            False,
            num_warps=4,
        )

    if dense:
        prefill.merge(projected, topk_weights, out)
    else:
        original_merge(out)


def mimo_w8a8_forward(x, w13, w2, s13, s2, topk_weights, topk_ids, handles, *, prefill):
    """Run native per-channel W8A8 MoE with worker-owned resources and per-rank scales."""
    logger.debug("GEMS_METAX MIMO_W8A8_FORWARD")
    """Run a TP8 MiMo shard with BF16 input/output and resident INT8 weights."""
    if x.ndim != 2 or x.shape[1] != _HIDDEN or x.dtype != torch.bfloat16:
        raise ValueError(
            "MiMo W8A8 expects BF16 hidden states of shape [tokens, 4096]."
        )
    tokens = x.shape[0]
    if tokens > _MAX_TOKENS or topk_ids.shape != (tokens, _TOPK):
        raise ValueError(
            f"MiMo W8A8 expects topk=8 and at most {_MAX_TOKENS} tokens per forward."
        )
    if topk_weights.shape != topk_ids.shape:
        raise ValueError("MiMo W8A8 requires identical router weight and index shapes.")
    weights = (w13, w2, s13, s2)
    out = torch.empty_like(x)
    if prefill is None or not x.is_cuda or handles[0][1].device != x.device:
        raise ValueError("missing prefill contract or wrong device")
    if tokens >= 2 * _EXPERTS:
        _moe_native_prefill(
            x, weights, topk_weights, topk_ids, out, handles[1], prefill=prefill
        )
    elif tokens:
        _moe_native_decode(
            x, weights, topk_weights, topk_ids, out, handles[0], prefill.align
        )
    return out
