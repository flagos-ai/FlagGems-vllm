# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
# Copyright (c) 2024, Tri Dao, Albert Gu.
"""T-Head Mamba2: bounded SSD workspaces and specialized convolution launches.

SSD equations share the scheduler-boundary formulation of the Ascend backend.
Scheduling here is local to PPU; no other backend implementation is imported.
The shared entry retains argument validation, rounding and unsupported checks.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.mamba_mixer2 import _conv as _shared_conv
from flaggems_vllm.ops.mamba_mixer2 import _decode as _shared_decode
from flaggems_vllm.ops.mamba_mixer2 import _decode_scan as _shared_spec_scan
from flaggems_vllm.ops.mamba_mixer2 import (
    _modern_preflight,
    _preflight,
    _profile_warmup,
    _replay_decode,
    _round_fp16,
    _rounding_options,
    _rounding_seed,
    _track,
    fast_exp,
)
from flaggems_vllm.ops.mamba_mixer2 import mamba_mixer2_forward as _shared_forward
from flaggems_vllm.ops.mamba_mixer2 import softplus
from flaggems_vllm.utils import libentry, libtuner


@triton.jit
def _load_initial_mask(ptr):
    return tl.load(ptr.to(tl.pointer_type(tl.uint8))) != 0


@triton.jit
def _time_tile(DT, A, BIAS, rows, valid, head, SD: tl.constexpr):
    raw = tl.load(DT + rows * SD + head, valid, 0).to(tl.float32)
    delta = tl.where(valid, softplus(raw + tl.load(BIAS + head).to(tl.float32)), 0.0)
    log_decay = delta * tl.load(A + head).to(tl.float32)
    return delta, tl.cumsum(log_decay, 0), tl.sum(log_decay, 0)


@libentry()
@triton.jit
def _block_state(
    X,
    DT,
    A,
    BIAS,
    CU,
    PART,
    LOG,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    SX: tl.constexpr,
    SD: tl.constexpr,
    SUB: tl.constexpr,
    BT: tl.constexpr,
    BP: tl.constexpr,
    BN: tl.constexpr,
):
    block, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    chunk = block // SUB
    start = tl.load(CU + chunk).to(tl.int64) + block % SUB * BT
    end = tl.load(CU + chunk + 1)
    if start >= end:
        return
    rows = start + tl.arange(0, BT)
    p = tile // tl.cdiv(N, BN) * BP + tl.arange(0, BP)
    n = tile % tl.cdiv(N, BN) * BN + tl.arange(0, BN)
    delta, cum, last = _time_tile(DT, A, BIAS, rows, rows < end, head, SD)
    if tile == 0:
        tl.store(LOG + block * H + head, last)
    x = tl.load(
        X + rows[:, None] * SX + head * P + p[None, :],
        (rows[:, None] < end) & (p[None, :] < P),
        0,
    )
    b = tl.load(
        X + rows[:, None] * SX + H * P + head // (H // G) * N + n[None, :],
        (rows[:, None] < end) & (n[None, :] < N),
        0,
    )
    scale = delta * fast_exp(tl.minimum(last - cum, 0.0))
    part = tl.dot(tl.trans(x), (b.to(tl.float32) * scale[:, None]).to(x.dtype))
    offset = ((block.to(tl.int64) * H + head) * P + p[:, None]) * N + n[None, :]
    tl.store(PART + offset, part, (p[:, None] < P) & (n[None, :] < N))


@libentry()
@triton.jit
def _propagate(
    PART,
    LOG,
    PREFIX,
    ORIGIN,
    CACHE,
    SLOTS,
    MASK,
    CU,
    LAST,
    A,
    CP_OFFSETS,
    CP_SLOTS,
    CP_CHUNKS,
    H: tl.constexpr,
    PN: tl.constexpr,
    STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    INIT: tl.constexpr,
    CHECKPOINT: tl.constexpr,
    SUB: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
):
    req, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    last = tl.load(LAST + req)
    first = 0
    if req > 0:
        first = tl.load(LAST + req - 1) + 1
    if last < first:
        return
    slot = tl.load(SLOTS + req * SLOT_STRIDE).to(tl.int64)
    k = tile * BK + tl.arange(0, BK)
    page = CACHE + slot * STRIDE + head * PN + k
    state = tl.full((BK,), 0, tl.float32)
    if INIT:
        if slot > 0 and tl.load(MASK.to(tl.pointer_type(tl.uint8)) + req) != 0:
            state = tl.load(page, k < PN, 0).to(tl.float32)
    growing = tl.load(A + head) > 0
    if CHECKPOINT:
        cp_chunk = tl.load(CP_CHUNKS + req)
        cp_slot = tl.load(CP_SLOTS + req).to(tl.int64)
        has_cp = tl.load(CP_OFFSETS + req) > 0
    for chunk in range(first, last + 1):
        origin = state.to(CACHE.dtype.element_ty).to(tl.float32)
        if growing:
            tl.store(ORIGIN + (chunk.to(tl.int64) * H + head) * PN + k, origin, k < PN)
        count = tl.cdiv(tl.load(CU + chunk + 1) - tl.load(CU + chunk), BT)
        prefix = 0.0
        local = tl.full((BK,), 0, tl.float32)
        for sub in range(count):
            block = chunk * SUB + sub
            offset = (block.to(tl.int64) * H + head) * PN + k
            part = tl.load(PART + offset, k < PN, 0)
            log = tl.load(LOG + block * H + head)
            if growing:
                entering = local
                if tile == 0:
                    tl.store(PREFIX + block * H + head, prefix)
            else:
                entering = origin * fast_exp(prefix) + local
            tl.store(PART + offset, entering, k < PN)
            local = local * fast_exp(tl.minimum(log, 0.0)) + part
            prefix += log
        state = state * fast_exp(prefix) + local
        if CHECKPOINT:
            if has_cp and chunk == cp_chunk:
                tl.store(CACHE + cp_slot * STRIDE + head * PN + k, state, k < PN)
    if slot > 0:
        tl.store(page, state, k < PN)


@libentry()
@triton.jit
def _block_output(
    X,
    DT,
    A,
    D,
    BIAS,
    CU,
    PART,
    ORIGIN,
    PREFIX,
    OUT,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    SX: tl.constexpr,
    SD: tl.constexpr,
    SO: tl.constexpr,
    SUB: tl.constexpr,
    BT: tl.constexpr,
    BP: tl.constexpr,
    BN: tl.constexpr,
):
    block, head, part_p = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    chunk = block // SUB
    start = tl.load(CU + chunk).to(tl.int64) + block % SUB * BT
    end = tl.load(CU + chunk + 1)
    if start >= end:
        return
    t = tl.arange(0, BT)
    rows = start + t
    p = part_p * BP + tl.arange(0, BP)
    delta, cum, _ = _time_tile(DT, A, BIAS, rows, rows < end, head, SD)
    cb = tl.full((BT, BT), 0, tl.float32)
    readout = tl.full((BT, BP), 0, tl.float32)
    initial = tl.full((BT, BP), 0, tl.float32)
    growing = tl.load(A + head) > 0
    for j in range(tl.cdiv(N, BN)):
        n = j * BN + tl.arange(0, BN)
        bp = X + rows[:, None] * SX + H * P + head // (H // G) * N + n[None, :]
        valid = (rows[:, None] < end) & (n[None, :] < N)
        b = tl.load(bp, valid, 0)
        c = tl.load(bp + G * N, valid, 0)
        cb = tl.dot(c, tl.trans(b), cb)
        offset = p[:, None] * N + n[None, :]
        mask = (p[:, None] < P) & (n[None, :] < N)
        state = tl.load(
            PART + (block.to(tl.int64) * H + head) * P * N + offset, mask, 0
        )
        readout = tl.dot(c, tl.trans(state.to(c.dtype)), readout)
        if growing:
            s = tl.load(
                ORIGIN + (chunk.to(tl.int64) * H + head) * P * N + offset, mask, 0
            )
            initial = tl.dot(c, tl.trans(s.to(c.dtype)), initial)
    if growing:
        readout += initial * fast_exp(tl.load(PREFIX + block * H + head) + cum)[:, None]
    else:
        readout *= fast_exp(cum)[:, None]
    weight = (
        cb * fast_exp(tl.minimum(cum[:, None] - cum[None, :], 0.0)) * delta[None, :]
    )
    weight = tl.where(t[:, None] >= t[None, :], weight, 0.0)
    mask = (rows[:, None] < end) & (p[None, :] < P)
    x = tl.load(X + rows[:, None] * SX + head * P + p[None, :], mask, 0)
    y = readout + tl.dot(weight.to(x.dtype), x) + x.to(tl.float32) * tl.load(D + head)
    tl.store(OUT + rows[:, None] * SO + head * P + p[None, :], y, mask)


def blocked_ssd(x, dt, a, d, bias, cache, slots, initial, meta, out, groups):
    """Split long chunks into bounded tiles while retaining scheduler state boundaries."""
    _, h, p, n = cache.shape
    cu = meta.cu_chunk_seqlen_p
    nc = cu.numel() - 1
    bt = min(64, max(16, meta.chunk_size))
    sub = triton.cdiv(meta.chunk_size, bt)
    nb = nc * sub
    bp = min(64, max(16, triton.next_power_of_2(p)))
    bn = min(64, max(16, triton.next_power_of_2(n)))
    part = torch.empty((nb, h, p, n), dtype=torch.float32, device=x.device)
    origin = torch.empty((nc, h, p, n), dtype=cache.dtype, device=x.device)
    log = torch.empty((nb, h), dtype=torch.float32, device=x.device)
    prefix = torch.empty_like(log)
    checkpoint = getattr(meta, "checkpoint_meta", None)
    _block_state[(nb, h, triton.cdiv(p, bp) * triton.cdiv(n, bn))](
        x,
        dt,
        a,
        bias,
        cu,
        part,
        log,
        h,
        p,
        n,
        groups,
        x.stride(0),
        dt.stride(0),
        sub,
        bt,
        bp,
        bn,
        num_warps=4,
        num_stages=1,
    )
    _propagate[(meta.num_prefills, h, triton.cdiv(p * n, 512))](
        part,
        log,
        prefix,
        origin,
        cache,
        slots,
        initial,
        cu,
        meta.last_chunk_indices_p,
        a,
        checkpoint.checkpoint_offsets if checkpoint is not None else None,
        checkpoint.state_indices if checkpoint is not None else None,
        getattr(meta, "checkpoint_chunk_idx", None),
        h,
        p * n,
        cache.stride(0),
        slots.stride(0),
        initial is not None and meta.prep_initial_states,
        checkpoint is not None,
        sub,
        bt,
        512,
        num_warps=4,
        num_stages=1,
    )
    _block_output[(nb, h, triton.cdiv(p, bp))](
        x,
        dt,
        a,
        d,
        bias,
        cu,
        part,
        origin,
        prefix,
        out,
        h,
        p,
        n,
        groups,
        x.stride(0),
        dt.stride(0),
        out.stride(0),
        sub,
        bt,
        bp,
        bn,
        num_warps=4,
        num_stages=1,
    )


@libentry()
@triton.jit
def _ssd_prefill(
    XBC,
    DT,
    A,
    D,
    BIAS,
    CACHE,
    SLOTS,
    INITIAL,
    CHUNKS,
    LAST,
    OUT,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    SX: tl.constexpr,
    SDT: tl.constexpr,
    SO: tl.constexpr,
    SS: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    BT: tl.constexpr,
    BP: tl.constexpr,
    BN: tl.constexpr,
):
    req, head, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    first = 0
    if req > 0:
        first = tl.load(LAST + req - 1) + 1
    last = tl.load(LAST + req)
    if last < first:
        return
    slot = tl.load(SLOTS + req * SLOT_STRIDE).to(tl.int64)
    p = part * BP + tl.arange(0, BP)
    n = tl.arange(0, BN)
    t = tl.arange(0, BT)
    page = CACHE + slot * SS + (head * P + p[:, None]) * N + n[None, :]
    valid = (p[:, None] < P) & (n[None, :] < N)
    state = tl.full((BP, BN), 0, tl.float32)
    if HAS_INITIAL:
        if slot > 0 and _load_initial_mask(INITIAL + req):
            state = tl.load(page, valid, 0).to(tl.float32)
    group = head // (H // G)
    alpha = tl.load(A + head).to(tl.float32)
    skip = tl.load(D + head).to(tl.float32)
    bias = tl.load(BIAS + head).to(tl.float32)
    for chunk in range(first, last + 1):
        begin = tl.load(CHUNKS + chunk).to(tl.int64)
        length = tl.load(CHUNKS + chunk + 1) - begin
        rows = begin + t
        in_bounds = t < length
        x = tl.load(
            XBC + rows[:, None] * SX + head * P + p[None, :],
            in_bounds[:, None] & (p[None, :] < P),
            0,
        )
        b_ptr = XBC + rows[:, None] * SX + H * P + group * N + n[None, :]
        bc_mask = in_bounds[:, None] & (n[None, :] < N)
        b = tl.load(b_ptr, bc_mask, 0)
        c = tl.load(b_ptr + G * N, bc_mask, 0)
        raw = tl.load(DT + rows * SDT + head, in_bounds, 0).to(tl.float32)
        delta = tl.where(in_bounds, softplus(raw + bias), 0.0)
        cum = tl.cumsum(delta * alpha, 0)
        end_decay = tl.sum(delta * alpha, 0)
        cb = tl.dot(c, tl.trans(b))
        scale = fast_exp(tl.minimum(cum[:, None] - cum[None, :], 0.0))
        weights = tl.where(t[:, None] >= t[None, :], cb * scale * delta[None, :], 0.0)
        initial = state.to(CACHE.dtype.element_ty).to(x.dtype)
        previous = tl.dot(c, tl.trans(initial)) * fast_exp(cum)[:, None]
        y = previous + tl.dot(weights.to(x.dtype), x) + x.to(tl.float32) * skip
        tl.store(
            OUT + rows[:, None] * SO + head * P + p[None, :],
            y,
            in_bounds[:, None] & (p[None, :] < P),
        )
        dt_tail = fast_exp(tl.minimum(end_decay - cum, 0.0)) * delta
        scaled_b = (b.to(tl.float32) * dt_tail[:, None]).to(x.dtype)
        state = state * fast_exp(end_decay) + tl.dot(tl.trans(x), scaled_b)
    if slot > 0:
        tl.store(page, state, valid)


# Reuse the arithmetic JIT while selecting PPU tile geometry before launch.
# No autotuning: this backend uses measured fixed schedules, including T=1 for
# decode, which is absent from the generic NVIDIA convolution candidate set.
_conv = libentry()(_shared_conv.jit_function)


def convolution(
    x,
    weight,
    bias,
    state,
    cu,
    slots,
    initial=None,
    chunks=None,
    seq_ids=None,
    chunk_size=1,
    activation="silu",
    *,
    write_cache=True,
    local_history=False,
    history_length=None,
):
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    count = chunks.numel() - 1 if chunks is not None else cu.numel() - 1
    if count:
        bt, bd = (16, 64) if chunks is not None else (1, 128)
        _conv[(count, triton.cdiv(chunk_size, bt), triton.cdiv(x.shape[1], bd))](
            x,
            weight,
            bias,
            state,
            cu,
            slots,
            initial,
            chunks,
            seq_ids,
            y,
            x.shape[1],
            weight.shape[1],
            chunk_size,
            x.stride(0),
            *weight.stride(),
            *state.stride(),
            slots.stride(0),
            chunks is not None,
            initial is not None,
            bias is not None,
            activation in (True, "silu", "swish"),
            state.shape[2] if history_length is None else history_length,
            write_cache,
            local_history,
            bt,
            bd,
            num_warps=4,
            num_stages=1,
        )
    return y


def prefill(
    xbc, dt, weight, conv_bias, conv, a, d, bias, cache, meta, out, groups, activation
):
    checkpoint = getattr(meta, "checkpoint_meta", None)
    x = convolution(
        xbc,
        weight,
        conv_bias,
        conv,
        meta.query_start_loc_p,
        meta.state_indices_tensor_p,
        meta.has_initial_states_p,
        meta.cu_chunk_seqlen_p,
        meta.seq_idx_p,
        meta.chunk_size,
        activation,
        write_cache=checkpoint is None,
    )
    if checkpoint is not None:
        _checkpoint_histories[(meta.num_prefills, triton.cdiv(xbc.shape[1], 128))](
            xbc,
            conv,
            meta.query_start_loc_p,
            meta.state_indices_tensor_p,
            meta.has_initial_states_p,
            checkpoint.checkpoint_offsets,
            checkpoint.state_indices,
            xbc.shape[1],
            weight.shape[1] - 1,
            xbc.stride(0),
            *conv.stride(),
            meta.state_indices_tensor_p.stride(0),
            meta.has_initial_states_p is not None,
            128,
            num_warps=4,
            num_stages=1,
        )
    h, p, n = cache.shape[1:]
    slots, initial = meta.state_indices_tensor_p, meta.has_initial_states_p
    if checkpoint is not None or meta.chunk_size > 128 or n > 256:
        return blocked_ssd(x, dt, a, d, bias, cache, slots, initial, meta, out, groups)
    bp = min(64, max(16, triton.next_power_of_2(p)))
    _ssd_prefill[(meta.num_prefills, h, triton.cdiv(p, bp))](
        x,
        dt,
        a,
        d,
        bias,
        cache,
        slots,
        initial,
        meta.cu_chunk_seqlen_p,
        meta.last_chunk_indices_p,
        out,
        h,
        p,
        n,
        groups,
        x.stride(0),
        dt.stride(0),
        out.stride(0),
        cache.stride(0),
        slots.stride(0),
        initial is not None and meta.prep_initial_states,
        max(16, meta.chunk_size),
        bp,
        max(16, triton.next_power_of_2(n)),
        num_warps=4,
        num_stages=1,
    )


@libentry()
@libtuner(
    configs=[triton.Config({"BLOCK_D": 128}, num_warps=4, num_stages=1)],
    key=["DIM", "WIDTH", "MAX_QUERY"],
    restore_value=["STATE"],
)
@triton.jit
def _conv_update_extended(
    X,
    W,
    BIAS,
    STATE,
    CU,
    TABLE,
    ACCEPTED,
    INIT_IDX,
    LAST_IDX,
    Y,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    MAX_QUERY: tl.constexpr,
    QUERY_BOUND: tl.constexpr,
    CACHE_LEN: tl.constexpr,
    SX: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    APC: tl.constexpr,
    SPEC: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    if end <= begin:
        return
    initial = tl.load(INIT_IDX + req) if APC else 0
    final = tl.load(LAST_IDX + req) if APC else 0
    slot = tl.load(TABLE + req * TS0 + initial * TS1).to(tl.int64)
    if slot <= 0:
        d = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
        for row in range(begin, end):
            value = tl.load(X + row * SX + d, d < DIM, other=0)
            tl.store(Y + row * DIM + d, value, d < DIM)
        return
    dst = tl.load(TABLE + req * TS0 + final * TS1).to(tl.int64)
    accepted_offset = tl.load(ACCEPTED + req) - 1 if SPEC else 0
    d = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
    t = tl.arange(0, triton.next_power_of_2(MAX_QUERY))
    acc = tl.full((triton.next_power_of_2(MAX_QUERY), BLOCK_D), 0, tl.float32)
    for k in tl.static_range(WIDTH):
        src = t - WIDTH + 1 + k
        new = (
            tl.load(
                X + (begin + src[:, None]) * SX + d[None, :],
                (src[:, None] >= 0) & (t[:, None] < end - begin) & (d[None, :] < DIM),
                other=0,
            )
            .to(STATE.dtype.element_ty)
            .to(tl.float32)
        )
        old = tl.load(
            STATE
            + slot * S0
            + d[None, :] * S1
            + (accepted_offset + src + WIDTH - 1)[:, None] * S2,
            (src[:, None] < 0) & (t[:, None] < end - begin) & (d[None, :] < DIM),
            other=0,
        ).to(tl.float32)
        w = tl.load(W + d * SW0 + k * SW1, d < DIM, other=0).to(tl.float32)
        acc += (new + old) * w[None, :]
    if HAS_BIAS:
        acc += tl.load(BIAS + d, d < DIM, other=0).to(tl.float32)[None, :]
    if SILU:
        acc = acc * tl.sigmoid(acc)
    tl.store(
        Y + (begin + t[:, None]) * DIM + d[None, :],
        acc.to(STATE.dtype.element_ty).to(Y.dtype.element_ty),
        (t[:, None] < end - begin) & (d[None, :] < DIM),
    )
    j = tl.arange(0, triton.next_power_of_2(CACHE_LEN))
    # Match vLLM 0.24 causal_conv1d_update's varlen state update. Its
    # non-speculative effective history uses the block-table query bound.
    length = WIDTH - 2 + end - begin if SPEC else WIDTH - 1 - QUERY_BOUND + end - begin
    src = j - (WIDTH - 2) if SPEC else j - (WIDTH - 1 - QUERY_BOUND)
    hist = j + accepted_offset + 1 if SPEC else j + end - begin
    old = tl.load(
        STATE + slot * S0 + d[None, :] * S1 + hist[:, None] * S2,
        (j[:, None] < length) & (src[:, None] < 0) & (d[None, :] < DIM),
        other=0,
    )
    new = tl.load(
        X + (begin + src[:, None]) * SX + d[None, :],
        (j[:, None] < length)
        & (src[:, None] >= 0)
        & (src[:, None] < end - begin)
        & (d[None, :] < DIM),
        other=0,
    ).to(STATE.dtype.element_ty)
    value = tl.where(src[:, None] < 0, old, new)
    tl.debug_barrier()
    tl.store(
        STATE + dst * S0 + d[None, :] * S1 + j[:, None] * S2,
        value,
        (j[:, None] < length) & (d[None, :] < DIM) & (dst > 0),
    )


@triton.jit
def _checkpoint_histories(
    X,
    STATE,
    CU,
    SLOTS,
    INITIAL,
    CP_OFFSETS,
    CP_SLOTS,
    DIM: tl.constexpr,
    L: tl.constexpr,
    SX: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    TS: tl.constexpr,
    INIT: tl.constexpr,
    BD: tl.constexpr,
):
    req = tl.program_id(0)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    begin = tl.load(CU + req).to(tl.int64)
    length = tl.load(CU + req + 1) - begin
    slot = tl.load(SLOTS + req * TS).to(tl.int64)
    if length <= 0 or slot <= 0:
        return
    page = STATE + slot * S0 + d * S1
    offset = tl.load(CP_OFFSETS + req)
    dst = tl.load(CP_SLOTS + req).to(tl.int64)
    init = _load_initial_mask(INITIAL + req) if INIT else True
    # Both histories read the original page. Increasing j keeps short-prefix
    # sources (j + positive offset) ahead of the destination being written.
    for j in tl.static_range(L):
        if length + j >= L:
            final = tl.load(X + (begin + length + j - L) * SX + d, d < DIM, 0).to(
                STATE.dtype.element_ty
            )
        else:
            final = tl.load(page + (length + j) * S2, (d < DIM) & init, 0)
        if offset > 0:
            if offset + j >= L:
                cp = tl.load(X + (begin + offset + j - L) * SX + d, d < DIM, 0).to(
                    STATE.dtype.element_ty
                )
            else:
                cp = tl.load(page + (offset + j) * S2, (d < DIM) & init, 0)
            tl.store(STATE + dst * S0 + d * S1 + j * S2, cp, d < DIM)
        tl.store(page + j * S2, final, d < DIM)


@triton.jit
def _fir_value(
    X,
    W,
    BIAS,
    CONV,
    row,
    slot,
    channel,
    valid,
    SX: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
):
    value = tl.full(channel.shape, 0, tl.float32)
    for j in tl.static_range(WIDTH):
        if j < WIDTH - 1:
            sample = tl.load(CONV + slot * C0 + channel * C1 + j * C2, valid, 0)
        else:
            sample = tl.load(X + row * SX + channel, valid, 0).to(CONV.dtype.element_ty)
        weight = tl.load(W + channel * SW0 + j * SW1, valid, 0).to(tl.float32)
        value += sample.to(tl.float32) * weight
    if HAS_BIAS:
        value += tl.load(BIAS + channel, valid, 0).to(tl.float32)
    if SILU:
        value *= tl.sigmoid(value)
    return value.to(CONV.dtype.element_ty).to(X.dtype.element_ty).to(tl.float32)


@libentry()
@triton.jit
def _fused_decode(
    X,
    DT,
    W,
    CONV_BIAS,
    CONV,
    A,
    D,
    BIAS,
    STATE,
    SLOTS,
    CU,
    OUT,
    RNG,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    SX: tl.constexpr,
    SDT: tl.constexpr,
    SO: tl.constexpr,
    SS: tl.constexpr,
    TS: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    SR: tl.constexpr,
    ROUNDS: tl.constexpr,
    BP: tl.constexpr,
    BN: tl.constexpr,
):
    req, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(SLOTS + req * TS).to(tl.int64)
    row = tl.load(CU + req).to(tl.int64)
    if slot <= 0 or row == tl.load(CU + req + 1):
        return
    p = tile * BP + tl.arange(0, BP)
    n = tl.arange(0, BN)
    group = head // (H // G)
    xp = head * P + p
    bch = H * P + group * N + n
    x = _fir_value(
        X,
        W,
        CONV_BIAS,
        CONV,
        row,
        slot,
        xp,
        p < P,
        SX,
        SW0,
        SW1,
        C0,
        C1,
        C2,
        WIDTH,
        HAS_BIAS,
        SILU,
    )
    b = _fir_value(
        X,
        W,
        CONV_BIAS,
        CONV,
        row,
        slot,
        bch,
        n < N,
        SX,
        SW0,
        SW1,
        C0,
        C1,
        C2,
        WIDTH,
        HAS_BIAS,
        SILU,
    )
    c = _fir_value(
        X,
        W,
        CONV_BIAS,
        CONV,
        row,
        slot,
        bch + G * N,
        n < N,
        SX,
        SW0,
        SW1,
        C0,
        C1,
        C2,
        WIDTH,
        HAS_BIAS,
        SILU,
    )
    delta = softplus(
        tl.load(DT + row * SDT + head).to(tl.float32)
        + tl.load(BIAS + head).to(tl.float32)
    )
    decay = fast_exp(delta * tl.load(A + head).to(tl.float32))
    ptr = STATE + slot * SS + (head * P + p[:, None]) * N + n[None, :]
    mask = (p[:, None] < P) & (n[None, :] < N)
    state = tl.load(ptr, mask, 0).to(tl.float32)
    state = state * decay + (delta * b)[None, :] * x[:, None]
    y = tl.sum(state * c[None, :], 1) + x * tl.load(D + head).to(tl.float32)
    tl.store(OUT + row * SO + head * P + p, y, p < P)
    stored = (
        _round_fp16(
            state, RNG, (ptr.to(tl.uint64) - STATE.to(tl.uint64)) // 2, ROUNDS, False
        )
        if SR
        else state
    )
    tl.store(ptr, stored, mask)
    # X channels have one owner. B/C histories are updated by the next launch,
    # after every head has finished reading the shared group history.
    for j in tl.static_range(WIDTH - 1):
        if j < WIDTH - 2:
            value = tl.load(CONV + slot * C0 + xp * C1 + (j + 1) * C2, p < P, 0)
        else:
            value = tl.load(X + row * SX + xp, p < P, 0).to(CONV.dtype.element_ty)
        tl.store(CONV + slot * C0 + xp * C1 + j * C2, value, p < P)


@libentry()
@triton.jit
def _shift_bc(
    X,
    CONV,
    SLOTS,
    CU,
    OFFSET: tl.constexpr,
    SIZE: tl.constexpr,
    SX: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    TS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    slot = tl.load(SLOTS + req * TS).to(tl.int64)
    row = tl.load(CU + req).to(tl.int64)
    if slot <= 0 or row == tl.load(CU + req + 1):
        return
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    channel = OFFSET + d
    for j in tl.static_range(WIDTH - 1):
        if j < WIDTH - 2:
            value = tl.load(CONV + slot * C0 + channel * C1 + (j + 1) * C2, d < SIZE, 0)
        else:
            value = tl.load(X + row * SX + channel, d < SIZE, 0).to(
                CONV.dtype.element_ty
            )
        tl.store(CONV + slot * C0 + channel * C1 + j * C2, value, d < SIZE)


def fused_decode(
    xbc,
    dt,
    weight,
    conv_bias,
    conv,
    a,
    d,
    bias,
    cache,
    meta,
    out,
    groups,
    activation,
    rng,
    sr,
    rounds,
):
    h, p, n = cache.shape[1:]
    if p * n > 256 * 1024:
        return _materialized_decode(
            xbc,
            dt,
            weight,
            conv_bias,
            conv,
            a,
            d,
            bias,
            cache,
            meta,
            out,
            groups,
            activation,
            rng,
            sr,
            rounds,
        )
    slots = meta.state_indices_tensor_d
    bn = triton.next_power_of_2(n)
    bp = min(32, max(1, 2048 // bn))
    _fused_decode[(meta.num_decodes, h, triton.cdiv(p, bp))](
        xbc,
        dt,
        weight,
        conv_bias,
        conv,
        a,
        d,
        bias,
        cache,
        slots,
        meta.query_start_loc_d,
        out,
        rng,
        h,
        p,
        n,
        groups,
        xbc.stride(0),
        dt.stride(0),
        out.stride(0),
        cache.stride(0),
        slots.stride(0),
        *weight.stride(),
        *conv.stride(),
        weight.shape[1],
        conv_bias is not None,
        activation in (True, "silu", "swish"),
        sr,
        rounds,
        bp,
        bn,
        num_warps=4,
        num_stages=1,
    )
    _shift_bc[(meta.num_decodes, triton.cdiv(2 * groups * n, 128))](
        xbc,
        conv,
        slots,
        meta.query_start_loc_d,
        h * p,
        2 * groups * n,
        xbc.stride(0),
        *conv.stride(),
        slots.stride(0),
        weight.shape[1],
        128,
        num_warps=4,
        num_stages=1,
    )


_spec_scan = libentry()(_shared_spec_scan.jit_function)


def mamba_mixer2_forward(
    projected_states,
    output,
    *,
    conv_weight,
    conv_bias,
    A,
    D,
    dt_bias,
    conv_state,
    ssm_state,
    metadata,
    activation="silu",
    cache_mode="none",
    num_spec=0,
    mamba_block_size=None,
    replay=None,
    rounding=None,
):
    """PPU tensor entry; preserve shared validation and rare-path semantics."""
    h, p, n, groups = _preflight(
        projected_states,
        output,
        conv_weight,
        conv_bias,
        A,
        D,
        dt_bias,
        conv_state,
        ssm_state,
        metadata,
        activation,
        cache_mode,
        num_spec,
        mamba_block_size,
        replay,
    )
    _modern_preflight(
        projected_states,
        output,
        conv_state,
        ssm_state,
        conv_weight,
        (conv_bias, A, D, dt_bias),
        metadata,
        cache_mode,
        num_spec,
        replay,
    )
    # Complex mixed ReplaySSM/speculative prefill retains the shared Triton path.
    # Dispatch reads metadata only and never depends on device tensor contents.
    if (
        (metadata.num_prefills and (num_spec or replay is not None))
        or cache_mode == "all"
        or n > 1024
    ):
        return _shared_forward(
            projected_states,
            output,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            A=A,
            D=D,
            dt_bias=dt_bias,
            conv_state=conv_state,
            ssm_state=ssm_state,
            metadata=metadata,
            activation=activation,
            cache_mode=cache_mode,
            num_spec=num_spec,
            mamba_block_size=mamba_block_size,
            replay=replay,
            rounding=rounding,
        )
    writable = (output, conv_state, ssm_state) + (
        tuple(
            replay[name]
            for name in (
                "x_cache",
                "dt_cache",
                "B_cache",
                "ring_start",
                "prev_num_accepted",
                "prev_query_len",
            )
            if replay.get(name) is not None
        )
        if replay
        else ()
    )
    options, sr, rounds, hw = _rounding_options(
        rounding, replay, ssm_state, projected_states.device, writable
    )
    td, tp = metadata.num_decode_tokens, metadata.num_prefill_tokens
    sr = sr and td > 0
    width, dim = h * p, conv_weight.shape[0]
    xbc = projected_states[:, width : width + dim]
    dt = projected_states[:, width + dim :]
    with runtime.torch_device_fn.device(projected_states.device):
        rng = _rounding_seed(options, ssm_state) if sr else None
        if metadata.num_prefills and tp:
            prefill(
                xbc[td : td + tp],
                dt[td : td + tp],
                conv_weight,
                conv_bias,
                conv_state,
                A,
                D,
                dt_bias,
                ssm_state,
                metadata,
                output[td : td + tp],
                groups,
                activation,
            )
        if not metadata.num_decodes:
            return
        if not num_spec and replay is None:
            return fused_decode(
                xbc,
                dt,
                conv_weight,
                conv_bias,
                conv_state,
                A,
                D,
                dt_bias,
                ssm_state,
                metadata,
                output,
                groups,
                activation,
                rng,
                sr,
                rounds,
            )
        if (
            num_spec
            and replay is None
            and metadata.num_accepted_tokens is not None
            and n <= 128
        ):
            return fused_spec_decode(
                xbc,
                dt,
                conv_weight,
                conv_bias,
                conv_state,
                A,
                D,
                dt_bias,
                ssm_state,
                metadata,
                output,
                groups,
                activation,
                rng,
                sr and options.get("backend", "triton") == "flashinfer",
                rounds,
            )
        table = metadata.state_indices_tensor_d
        spec = metadata.num_accepted_tokens is not None
        if (
            replay is not None
            and replay["backend"] == "flashinfer"
            and num_spec
            and replay.get("commits_trackers", True)
        ):
            _track(
                replay,
                metadata.replayssm_state_indices_d,
                1,
                metadata.num_accepted_tokens,
                metadata.query_start_loc_d,
            )
        conv_out = torch.empty((td, dim), device=xbc.device, dtype=xbc.dtype)
        _conv_update_extended[
            lambda m: (metadata.num_decodes, triton.cdiv(dim, m["BLOCK_D"]))
        ](
            xbc,
            conv_weight,
            conv_bias,
            conv_state,
            metadata.query_start_loc_d,
            table,
            metadata.num_accepted_tokens,
            None,
            None,
            conv_out,
            dim,
            conv_weight.shape[1],
            num_spec + 1,
            (
                num_spec + 1
                if spec or (replay is not None and num_spec)
                else table.shape[1]
            ),
            conv_state.shape[2],
            xbc.stride(0),
            *conv_weight.stride(),
            *conv_state.stride(),
            table.stride(0),
            table.stride(1) if table.ndim == 2 else 0,
            False,
            spec,
            conv_bias is not None,
            activation in (True, "silu", "swish"),
        )
        if replay is not None:
            return _replay_decode(
                conv_out,
                dt[:td],
                A,
                D,
                dt_bias,
                ssm_state,
                metadata,
                output[:td],
                groups,
                replay,
                rng,
                sr,
                rounds,
                hw,
            )
        bn = triton.next_power_of_2(n)
        bp = min(32, max(1, 2048 // bn))
        _spec_scan[(metadata.num_decodes, h, triton.cdiv(p, bp))](
            conv_out,
            dt,
            A,
            D,
            dt_bias,
            ssm_state,
            table,
            metadata.query_start_loc_d,
            metadata.num_accepted_tokens,
            None,
            None,
            None,
            output,
            rng,
            sr and (not spec or options.get("backend", "triton") == "flashinfer"),
            rounds,
            hw,
            h,
            p,
            n,
            groups,
            metadata.num_decodes,
            num_spec + 1,
            conv_out.stride(0),
            dt.stride(0),
            output.stride(0),
            ssm_state.stride(0),
            *table.stride(),
            False,
            spec,
            bn,
            1,
            bp,
            num_warps=4,
            num_stages=1,
        )


@lru_cache(None)
def _capture_entry():
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture

    return eager_break_during_capture(_mamba_mixer2)


def mamba_mixer2(projected_states, output, layer_name):
    """vLLM 0.32 entry, including breakable CUDA graph capture semantics."""
    return _capture_entry()(projected_states, output, layer_name)


def _mamba_mixer2(projected_states, output, layer_name):
    """vLLM custom-op compatible entry; reads context, writes output and caches.

    This function does not register/replace torch.ops.vllm. The caller/plugin
    explicitly selects the exported entry.
    """
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.utils.torch_utils import _resolve_layer_name

    name = _resolve_layer_name(layer_name)
    context = get_forward_context()
    layer = context.no_compile_layers[name]
    meta = (
        context.attn_metadata.get(name) if context.attn_metadata is not None else None
    )
    if meta is None:
        _profile_warmup(layer, projected_states)
        return
    config = getattr(layer, "mamba_config", None)
    rounding = (
        dict(
            backend=getattr(config.backend, "value", config.backend),
            enable_stochastic_rounding=config.enable_stochastic_rounding,
            stochastic_rounding_philox_rounds=config.stochastic_rounding_philox_rounds,
        )
        if config is not None
        else None
    )
    replay = None
    if getattr(layer, "use_replayssm", False):
        replay = dict(
            backend=getattr(config.backend, "value", config.backend),
            window=layer.replayssm_buffer_len,
            x_cache=layer.kv_cache[2],
            dt_cache=layer.kv_cache[3],
            B_cache=layer.kv_cache[4],
            ring_start=getattr(layer, "_replayssm_ring_start", None),
            prev_num_accepted=getattr(layer, "_replayssm_prev_num_accepted", None),
            prev_query_len=getattr(layer, "_replayssm_prev_query_len", None),
            commits_trackers=getattr(layer, "_commits_replayssm_trackers", True),
            updates_trackers=getattr(layer, "_updates_replayssm_trackers", True),
            num_spec=layer.num_spec,
        )
    conv = layer.kv_cache[0]
    if not is_conv_state_dim_first():
        conv = conv.transpose(-1, -2)
    return mamba_mixer2_forward(
        projected_states,
        output,
        conv_weight=layer.conv_weights,
        conv_bias=layer.conv1d.bias,
        A=layer.A,
        D=layer.D,
        dt_bias=layer.dt_bias,
        conv_state=conv,
        ssm_state=layer.kv_cache[1],
        metadata=meta,
        activation=layer.activation,
        cache_mode=layer.cache_config.mamba_cache_mode,
        num_spec=layer.num_spec,
        mamba_block_size=getattr(layer.cache_config, "mamba_block_size", None),
        replay=replay,
        rounding=rounding,
    )


_decode_full = libentry()(_shared_decode.jit_function)


def _materialized_decode(
    xbc,
    dt,
    weight,
    conv_bias,
    conv,
    a,
    d,
    bias,
    cache,
    meta,
    out,
    groups,
    activation,
    rng,
    sr,
    rounds,
):
    # For large P*N, materialize B/C once instead of repeating FIR work for each
    # SSM row tile. One full-state reduction also avoids the split-output kernel.
    h, p, n = cache.shape[1:]
    slots = meta.state_indices_tensor_d.view(-1)
    x = convolution(
        xbc[: meta.num_decode_tokens],
        weight,
        conv_bias,
        conv,
        meta.query_start_loc_d,
        slots,
        activation=activation,
    )
    bn = triton.next_power_of_2(n)
    bp = min(32, max(4, 4096 // bn))
    _decode_full[(meta.num_decodes, h, triton.cdiv(p, bp))](
        x,
        dt,
        a,
        d,
        bias,
        cache,
        slots,
        meta.query_start_loc_d,
        out,
        rng,
        sr,
        rounds,
        False,
        h,
        p,
        n,
        groups,
        meta.num_decodes,
        x.stride(0),
        dt.stride(0),
        out.stride(0),
        cache.stride(0),
        slots.stride(0),
        bn,
        1,
        bp,
        num_warps=4,
        num_stages=1,
    )


@triton.jit
def _fir_step(
    X,
    W,
    BIAS,
    CONV,
    begin,
    step,
    slot,
    accepted,
    channel,
    valid,
    SX: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
):
    value = tl.full(channel.shape, 0, tl.float32)
    if slot > 0:
        for j in tl.static_range(WIDTH):
            src = step - WIDTH + 1 + j
            if src < 0:
                sample = tl.load(
                    CONV + slot * C0 + channel * C1 + (accepted + src + WIDTH - 1) * C2,
                    valid,
                    0,
                )
            else:
                sample = tl.load(X + (begin + src) * SX + channel, valid, 0).to(
                    CONV.dtype.element_ty
                )
            weight = tl.load(W + channel * SW0 + j * SW1, valid, 0).to(tl.float32)
            value += sample.to(tl.float32) * weight
        if HAS_BIAS:
            value += tl.load(BIAS + channel, valid, 0).to(tl.float32)
        if SILU:
            value *= tl.sigmoid(value)
        value = value.to(CONV.dtype.element_ty).to(X.dtype.element_ty).to(tl.float32)
    else:
        value = tl.load(X + (begin + step) * SX + channel, valid, 0).to(tl.float32)
    return value


@triton.jit
def _spec_history(
    X,
    CONV,
    channel,
    valid,
    begin,
    end,
    slot,
    accepted,
    SX: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    WIDTH: tl.constexpr,
    LEN: tl.constexpr,
):
    if slot > 0:
        for j in tl.static_range(LEN):
            if j < WIDTH - 2 + end - begin:
                if j < WIDTH - 2:
                    value = tl.load(
                        CONV + slot * C0 + channel * C1 + (j + accepted + 1) * C2,
                        valid,
                        0,
                    )
                else:
                    value = tl.load(
                        X + (begin + j - WIDTH + 2) * SX + channel, valid, 0
                    ).to(CONV.dtype.element_ty)
                tl.store(CONV + slot * C0 + channel * C1 + j * C2, value, valid)


@libentry()
@triton.jit
def _fused_spec(
    X,
    DT,
    W,
    CONV_BIAS,
    CONV,
    A,
    D,
    BIAS,
    STATE,
    TABLE,
    CU,
    ACCEPTED,
    OUT,
    RNG,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    SX: tl.constexpr,
    SDT: tl.constexpr,
    SO: tl.constexpr,
    SS: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    WIDTH: tl.constexpr,
    LEN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    SR: tl.constexpr,
    ROUNDS: tl.constexpr,
    BP: tl.constexpr,
    BN: tl.constexpr,
):
    req, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    if end == begin:
        return
    accepted = tl.maximum(tl.load(ACCEPTED + req) - 1, 0)
    slot = tl.load(TABLE + req * TS0 + accepted * TS1).to(tl.int64)
    conv_slot = tl.load(TABLE + req * TS0).to(tl.int64)
    p = tile * BP + tl.arange(0, BP)
    n = tl.arange(0, BN)
    group = head // (H // G)
    xp = head * P + p
    bch = H * P + group * N + n
    mask = (p[:, None] < P) & (n[None, :] < N)
    state = tl.load(
        STATE + slot * SS + xp[:, None] * N + n[None, :], mask & (slot > 0), 0
    ).to(tl.float32)
    alpha = tl.load(A + head).to(tl.float32)
    bias = tl.load(BIAS + head).to(tl.float32)
    direct = tl.load(D + head).to(tl.float32)
    for step in range(end - begin):
        x = _fir_step(
            X,
            W,
            CONV_BIAS,
            CONV,
            begin,
            step,
            conv_slot,
            accepted,
            xp,
            p < P,
            SX,
            SW0,
            SW1,
            C0,
            C1,
            C2,
            WIDTH,
            HAS_BIAS,
            SILU,
        )
        b = _fir_step(
            X,
            W,
            CONV_BIAS,
            CONV,
            begin,
            step,
            conv_slot,
            accepted,
            bch,
            n < N,
            SX,
            SW0,
            SW1,
            C0,
            C1,
            C2,
            WIDTH,
            HAS_BIAS,
            SILU,
        )
        c = _fir_step(
            X,
            W,
            CONV_BIAS,
            CONV,
            begin,
            step,
            conv_slot,
            accepted,
            bch + G * N,
            n < N,
            SX,
            SW0,
            SW1,
            C0,
            C1,
            C2,
            WIDTH,
            HAS_BIAS,
            SILU,
        )
        delta = softplus(
            tl.load(DT + (begin + step) * SDT + head).to(tl.float32) + bias
        )
        state = state * fast_exp(delta * alpha) + (delta * b)[None, :] * x[:, None]
        value = tl.sum(state * c[None, :], 1) + x * direct
        tl.store(OUT + (begin + step) * SO + xp, value, p < P)
        dst = tl.load(TABLE + req * TS0 + step * TS1).to(tl.int64)
        ptr = STATE + dst * SS + xp[:, None] * N + n[None, :]
        stored = (
            _round_fp16(
                state,
                RNG,
                (ptr.to(tl.uint64) - STATE.to(tl.uint64)) // 2,
                ROUNDS,
                False,
            )
            if SR
            else state
        )
        tl.store(ptr, stored, mask & (dst > 0) & (slot > 0))
    _spec_history(
        X, CONV, xp, p < P, begin, end, conv_slot, accepted, SX, C0, C1, C2, WIDTH, LEN
    )


@libentry()
@triton.jit
def _shift_spec_bc(
    X,
    CONV,
    TABLE,
    CU,
    ACCEPTED,
    OFFSET: tl.constexpr,
    SIZE: tl.constexpr,
    SX: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    WIDTH: tl.constexpr,
    LEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    slot = tl.load(TABLE + req * TS0).to(tl.int64)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    accepted = tl.load(ACCEPTED + req) - 1
    if end <= begin:
        return
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    _spec_history(
        X,
        CONV,
        OFFSET + d,
        d < SIZE,
        begin,
        end,
        slot,
        accepted,
        SX,
        C0,
        C1,
        C2,
        WIDTH,
        LEN,
    )


def fused_spec_decode(
    xbc,
    dt,
    weight,
    conv_bias,
    conv,
    a,
    d,
    bias,
    cache,
    meta,
    out,
    groups,
    activation,
    rng,
    sr,
    rounds,
):
    h, p, n = cache.shape[1:]
    table = meta.state_indices_tensor_d
    bp, bn = min(32, triton.next_power_of_2(p)), triton.next_power_of_2(n)
    _fused_spec[(meta.num_decodes, h, triton.cdiv(p, bp))](
        xbc,
        dt,
        weight,
        conv_bias,
        conv,
        a,
        d,
        bias,
        cache,
        table,
        meta.query_start_loc_d,
        meta.num_accepted_tokens,
        out,
        rng,
        h,
        p,
        n,
        groups,
        xbc.stride(0),
        dt.stride(0),
        out.stride(0),
        cache.stride(0),
        *table.stride(),
        *weight.stride(),
        *conv.stride(),
        weight.shape[1],
        conv.shape[2],
        conv_bias is not None,
        activation in (True, "silu", "swish"),
        sr,
        rounds,
        bp,
        bn,
        num_warps=4,
        num_stages=1,
    )
    _shift_spec_bc[(meta.num_decodes, triton.cdiv(2 * groups * n, 128))](
        xbc,
        conv,
        table,
        meta.query_start_loc_d,
        meta.num_accepted_tokens,
        h * p,
        2 * groups * n,
        xbc.stride(0),
        *conv.stride(),
        *table.stride(),
        weight.shape[1],
        conv.shape[2],
        128,
        num_warps=4,
        num_stages=1,
    )
