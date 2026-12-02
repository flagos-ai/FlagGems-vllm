# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
# Copyright (c) 2024, Tri Dao, Albert Gu.
"""Ascend 910B Mamba2 convolution, selective state updates, SSD and ReplaySSM."""

from functools import lru_cache
from itertools import count

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.mamba_mixer2 import _bmm_chunk_fwd as _shared_bmm_chunk_fwd
from flaggems_vllm.ops.mamba_mixer2 import _decode_scan as _shared_spec_scan
from flaggems_vllm.ops.mamba_mixer2 import decode as _shared_decode
from flaggems_vllm.ops.mamba_mixer2 import fast_exp, softplus
from flaggems_vllm.utils import libentry, libtuner

# CANN limits the product of all three physical grid dimensions.
_MAX_GRID = 65535


@lru_cache(None)
def is_910b(device):
    return "910B" in runtime.torch_device_fn.get_device_name(device).upper()


@triton.jit
def _spec_rows(
    X,
    DT,
    A,
    D,
    BIAS,
    STATE,
    TABLE,
    CU,
    ACCEPTED,
    OUT,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    SX: tl.constexpr,
    SD: tl.constexpr,
    SO: tl.constexpr,
    SS: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    BP: tl.constexpr,
):
    req, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1)
    if end == start:
        return
    table = TABLE + req * TS0
    accepted = tl.maximum(tl.load(ACCEPTED + req) - 1, 0)
    slot = tl.load(table + accepted * TS1).to(tl.int64)
    q = (head * P + tile * BP) * N + tl.arange(0, BP * N)
    state = tl.full((BP, N), 0, tl.float32)
    if slot > 0:
        state = tl.reshape(tl.load(STATE + slot * SS + q), (BP, N)).to(tl.float32)
    alpha = tl.load(A + head).to(tl.float32)
    bias = tl.load(BIAS + head).to(tl.float32)
    skip = tl.load(D + head).to(tl.float32)
    p = tile * BP + tl.arange(0, BP)
    n = tl.arange(0, N)
    for step in range(end - start):
        row = start + step
        x = tl.load(X + row * SX + head * P + p).to(tl.float32)
        base = X + row * SX + H * P + head // (H // G) * N + n
        b = tl.load(base).to(tl.float32)
        c = tl.load(base + G * N).to(tl.float32)
        delta = softplus(tl.load(DT + row * SD + head).to(tl.float32) + bias)
        state = state * fast_exp(alpha * delta) + x[:, None] * (b * delta)[None, :]
        tl.store(
            OUT + row * SO + head * P + p, tl.sum(state * c[None, :], 1) + x * skip
        )
        dst = tl.load(table + step * TS1).to(tl.int64)
        if slot > 0 and dst > 0:
            tl.store(STATE + dst * SS + q, tl.reshape(state, (BP * N,)))


def spec_scan(x, dt, a, d, bias, cache, meta, out, groups, bp=4):
    _, h, p, n = cache.shape
    slots = meta.state_indices_tensor_d
    _spec_rows[(meta.num_decodes, h, p // bp)](
        x,
        dt,
        a,
        d,
        bias,
        cache,
        slots,
        meta.query_start_loc_d,
        meta.num_accepted_tokens,
        out,
        h,
        p,
        n,
        groups,
        x.stride(0),
        dt.stride(0),
        out.stride(0),
        cache.stride(0),
        *slots.stride(),
        bp,
    )


@triton.jit
def _replay(
    X,
    DT,
    A,
    D,
    BIAS,
    STATE,
    XC,
    DC,
    BC,
    SLOTS,
    CU,
    POS,
    FLUSH,
    SCRATCH,
    OUT,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    SX: tl.constexpr,
    SD: tl.constexpr,
    SO: tl.constexpr,
    SS: tl.constexpr,
    XS: tl.constexpr,
    DS: tl.constexpr,
    BS: tl.constexpr,
    TS: tl.constexpr,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    BP: tl.constexpr,
):
    req, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.load(CU + req).to(tl.int64)
    slot = tl.load(SLOTS + req * TS).to(tl.int64)
    if slot <= 0 or row == tl.load(CU + req + 1):
        return
    pos = tl.load(POS + req)
    flush = tl.load(FLUSH + req) != 0
    group = head // (H // G)
    p = tile * BP + tl.arange(0, BP)
    n = tl.arange(0, N)
    j = tl.arange(0, L)
    state_ptr = STATE + slot * SS + (head * P + tile * BP) * N
    state = tl.reshape(tl.load(state_ptr + tl.arange(0, BP * N)), (BP, N)).to(
        tl.float32
    )
    x = tl.load(X + row * SX + head * P + p)
    base = X + row * SX + H * P + group * N + n
    b = tl.load(base)
    c = tl.load(base + G * N).to(tl.float32)
    delta = softplus(
        tl.load(DT + row * SD + head).to(tl.float32)
        + tl.load(BIAS + head).to(tl.float32)
    )
    alpha = tl.load(A + head).to(tl.float32)
    direct = x.to(tl.float32) * tl.load(D + head).to(tl.float32)
    xp = XC + slot * XS + head * L * P
    dp = DC + slot * DS + head * L
    bp = BC + slot * BS + group * L * N
    # Each program owns its head and feature tile. Cache entries below pos
    # are immutable for this query; only one head writes the group's new B.
    dt = tl.load(dp + j, j < pos, 0)
    deltas = tl.where(j == pos, delta, dt)
    total = tl.sum(deltas, 0)
    if flush:
        state *= tl.exp(alpha * total)
        prefix = 0.0
        for k in range(pos + 1):
            if k == pos:
                xx, bb, step = x, b, delta
            else:
                xx = tl.load(xp + k * P + p)
                bb = tl.load(bp + k * N + n)
                step = tl.load(dp + k)
            prefix += step
            scale = step * tl.exp(alpha * (total - prefix))
            scaled = (bb.to(tl.float32) * scale).to(X.dtype.element_ty).to(tl.float32)
            state += xx.to(tl.float32)[:, None] * scaled[None, :]
        tl.store(state_ptr + tl.arange(0, BP * N), tl.reshape(state, (BP * N,)))
        y = tl.sum(state * c[None, :], 1) + direct
    else:
        weights = deltas * tl.exp(alpha * (total - tl.cumsum(deltas, 0)))
        old_x = tl.load(xp + j[:, None] * P + p[None, :], j[:, None] < pos, 0)
        xs = tl.where(j[:, None] == pos, x[None, :], old_x)
        bi = tl.arange(0, L * N)
        old_b = tl.reshape(tl.load(bp + bi, bi < pos * N, 0), (L, N))
        bs = tl.where(j[:, None] == pos, b[None, :], old_b)
        dots = tl.sum(bs.to(tl.float32) * c[None, :], 1)
        y = tl.sum(state * c[None, :], 1) * tl.exp(alpha * (tl.sum(dt, 0) + delta))
        y += tl.sum(xs.to(tl.float32) * (weights * dots)[:, None], 0) + direct
        tl.store(xp + pos * P + p, x)
        if tile == 0:
            tl.store(dp + pos, delta)
            if head % (H // G) == 0:
                tl.store(bp + pos * N + n, b)
                tl.store(SCRATCH + req * QS0 + group * QS1 + j, dots, j <= pos)
    tl.store(OUT + row * SO + head * P + p, y)


def replay_scan(x, dt, a, d, bias, state, meta, out, groups, replay, bp=64):
    """Compute the single-token readout and update the Triton replay window."""
    _, h, p, n = state.shape
    xc, dc, bc = replay["x_cache"], replay["dt_cache"], replay["B_cache"]
    slots = meta.state_indices_tensor_d
    scratch = meta.bc_pre_scratch
    _replay[(meta.num_decodes, h, p // bp)](
        x,
        dt,
        a,
        d,
        bias,
        state,
        xc,
        dc,
        bc,
        slots,
        meta.query_start_loc_d,
        meta.write_pos_d,
        meta.is_flush_d,
        scratch,
        out,
        h,
        p,
        n,
        groups,
        replay["window"],
        x.stride(0),
        dt.stride(0),
        out.stride(0),
        state.stride(0),
        xc.stride(0),
        dc.stride(0),
        bc.stride(0),
        slots.stride(0),
        *scratch.stride()[:2],
        bp,
    )


def uses_packed_decode(weight, conv, cache, meta, replay, num_spec, dtype):
    if (
        dtype != torch.bfloat16
        or conv.dtype != dtype
        or weight.shape[1] != 4
        or not weight.is_contiguous()
    ):
        return False
    _, heads, p, n = cache.shape
    if replay is not None:
        return (
            replay["backend"] == "triton"
            and replay["window"] == 16
            and not num_spec
            and p == 64
            and n == 128
            and conv.shape[2] == 3
            and meta.num_decode_tokens == meta.num_decodes
            and meta.num_decodes * heads <= _MAX_GRID
        )
    return (
        num_spec > 0
        and meta.num_accepted_tokens is not None
        and n == 1024
        and p % 4 == 0
        and meta.num_decodes * heads * (p // 4) <= _MAX_GRID
        and weight.shape[0] % 128 == 0
        and meta.num_decodes * triton.cdiv(weight.shape[0], 128) <= _MAX_GRID
    )


def packed_decode(
    x,
    dt,
    weight,
    bias,
    conv,
    a,
    d,
    dt_bias,
    state,
    meta,
    out,
    groups,
    activation,
    replay,
):
    if replay is not None:
        y = convolution(
            x,
            weight,
            bias,
            conv,
            meta.query_start_loc_d,
            meta.state_indices_tensor_d,
            activation=activation,
        )
        return replay_scan(y, dt, a, d, dt_bias, state, meta, out, groups, replay)
    y = spec_fir(x, weight, bias, conv, meta, activation)
    return spec_scan(y, dt, a, d, dt_bias, state, meta, out, groups)


def decode_spec(x, dt, a, d, bias, cache, meta, out, groups, num_spec):
    _, h, p, n = cache.shape
    bn = triton.next_power_of_2(n)
    bp = min(triton.next_power_of_2(p), 64, 8192 // bn)
    slots = meta.state_indices_tensor_d
    # Retain the shared accepted-token recurrence. Keep the whole row in UB
    # across speculative steps to avoid a partial output and reduction launch.
    _shared_spec_scan.jit_function[(meta.num_decodes, h, triton.cdiv(p, bp))](
        x,
        dt,
        a,
        d,
        bias,
        cache,
        slots,
        meta.query_start_loc_d,
        meta.num_accepted_tokens,
        None,
        None,
        None,
        out,
        None,
        False,
        10,
        False,
        h,
        p,
        n,
        groups,
        meta.num_decodes,
        num_spec + 1,
        x.stride(0),
        dt.stride(0),
        out.stride(0),
        cache.stride(0),
        *slots.stride(),
        False,
        True,
        bn,
        1,
        bp,
    )


@triton.jit
def _decode_row(
    X,
    DT,
    A,
    D,
    BIAS,
    CACHE,
    SLOTS,
    CU,
    OUT,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    SX: tl.constexpr,
    SD: tl.constexpr,
    SO: tl.constexpr,
    SS: tl.constexpr,
    TS: tl.constexpr,
    BP: tl.constexpr,
    BN: tl.constexpr,
):
    req, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.load(CU + req).to(tl.int64)
    slot = tl.load(SLOTS + req * TS).to(tl.int64)
    if slot <= 0 or row == tl.load(CU + req + 1):
        return
    p = tile * BP + tl.arange(0, BP)
    n = tl.arange(0, BN)
    ptr = CACHE + slot * SS + head * P * N
    if BN == N:
        # A flat dense transfer avoids a strided DMA for every feature row.
        i = tile * BP * N + tl.arange(0, BP * BN)
        s = tl.reshape(tl.load(ptr + i, i < P * N, 0), (BP, BN)).to(tl.float32)
    else:
        off = p[:, None] * N + n[None, :]
        mask = (p[:, None] < P) & (n[None, :] < N)
        s = tl.load(ptr + off, mask, 0).to(tl.float32)
    x = tl.load(X + row * SX + head * P + p, p < P, 0).to(tl.float32)
    bptr = X + row * SX + H * P + head // (H // G) * N + n
    b = tl.load(bptr, n < N, 0).to(tl.float32)
    c = tl.load(bptr + G * N, n < N, 0).to(tl.float32)
    delta = softplus(
        tl.load(DT + row * SD + head).to(tl.float32)
        + tl.load(BIAS + head).to(tl.float32)
    )
    s = (
        s * fast_exp(delta * tl.load(A + head).to(tl.float32))
        + x[:, None] * (delta * b)[None, :]
    )
    y = tl.sum(s * c[None, :], 1) + x * tl.load(D + head).to(tl.float32)
    if BN == N:
        tl.store(ptr + i, tl.reshape(s, (BP * BN,)), i < P * N)
    else:
        tl.store(ptr + off, s, mask)
    tl.store(OUT + row * SO + head * P + p, y, p < P)


def decode(
    xbc,
    dt,
    a,
    d,
    bias,
    state,
    slots,
    cu,
    out,
    groups,
    rng=None,
    sr=False,
    rounds=10,
    hw=False,
):
    batch = slots.numel()
    _, heads, p, n = state.shape
    if sr or n > 1024:
        return _shared_decode(
            xbc, dt, a, d, bias, state, slots, cu, out, groups, rng, sr, rounds, hw
        )
    if batch:
        # Keep the full state-vector reduction on one core. In particular,
        # 512/1024-wide rows need no partial-output workspace or second launch.
        bn = triton.next_power_of_2(n)
        bp = min(triton.next_power_of_2(p), 64, 8192 // bn)
        _decode_row[(batch, heads, triton.cdiv(p, bp))](
            xbc,
            dt,
            a,
            d,
            bias,
            state,
            slots,
            cu,
            out,
            heads,
            p,
            n,
            groups,
            xbc.stride(0),
            dt.stride(0),
            out.stride(0),
            state.stride(0),
            slots.stride(0),
            bp,
            bn,
        )


@triton.jit
def _mulhilo32(x, multiplier: tl.constexpr):
    # Four 16x16 products give both halves of the exact unsigned product.
    # Mask after arithmetic shifts so all vector operations can use signed i32.
    x0 = x & 0xFFFF
    x1 = (x >> 16) & 0xFFFF
    lo: tl.constexpr = multiplier & 0xFFFF
    hi: tl.constexpr = multiplier >> 16
    p00 = x0 * lo
    p10 = x1 * lo
    p01 = x0 * hi
    middle = ((p00 >> 16) & 0xFFFF) + (p10 & 0xFFFF) + (p01 & 0xFFFF)
    high = x1 * hi + ((p10 >> 16) & 0xFFFF) + ((p01 >> 16) & 0xFFFF) + (middle >> 16)
    return high, (middle << 16) | (p00 & 0xFFFF)


@triton.jit
def philox_randint(seed, offsets, rounds: tl.constexpr):
    # Philox4x32 with the same key, 64-bit counter and round count as tl.randint.
    c0 = offsets.to(tl.int32)
    c1 = (offsets.to(tl.int64) >> 32).to(tl.int32)
    c2 = tl.full(offsets.shape, 0, tl.int32)
    c3 = tl.full(offsets.shape, 0, tl.int32)
    k0 = seed.to(tl.int32)
    k1 = (seed.to(tl.int64) >> 32).to(tl.int32)
    for _ in range(rounds):
        hi0, lo0 = _mulhilo32(c0, 0xD2511F53)
        hi2, lo2 = _mulhilo32(c2, 0xCD9E8D57)
        c0, c1, c2, c3 = hi2 ^ c1 ^ k0, lo2, hi0 ^ c3 ^ k1, lo0
        k0 += 0x9E3779B9 - 0x100000000
        k1 += 0xBB67AE85 - 0x100000000
    return c0


@triton.jit
def _load_initial_mask(ptr):
    # CANN represents a torch.bool load as i8. Triton masks require i1.
    return tl.load(ptr.to(tl.pointer_type(tl.uint8))) != 0


@triton.jit
def _rounding_offsets(page, channels, n, N: tl.constexpr):
    # Element offsets include padding between FP16 pages, without ptr-to-int.
    return page + channels[:, None] * N + n[None, :]


@triton.jit
def _round_fp16(value, seed, offsets, ROUNDS: tl.constexpr, HARDWARE: tl.constexpr):
    random = philox_randint(tl.load(seed), offsets.to(tl.int64), ROUNDS)
    bits = value.to(tl.int32, bitcast=True)
    magnitude = (bits & 0x7FFFFFFF) + (random & 0x1FFF)
    exponent = (magnitude >> 23) & 0xFF
    mantissa = magnitude & 0x7FFFFF
    result = tl.where(
        exponent == 255,
        tl.where(mantissa != 0, 0x7E00, 0x7C00),
        tl.where(
            exponent > 142,
            0x7C00,
            tl.where(exponent < 113, 0, ((exponent - 112) << 10) | (mantissa >> 13)),
        ),
    )
    result = (result | ((bits >> 16) & 0x8000)).to(tl.uint16)
    return result.to(tl.float16, bitcast=True)


@triton.jit
def _conv_sample(
    X,
    STATE,
    src,
    d,
    begin,
    end,
    slot,
    use_initial,
    SX: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    SS2: tl.constexpr,
    DIM: tl.constexpr,
    CACHE_LEN: tl.constexpr,
):
    # Ascend's strided DMA for a partially masked tile can read before X or
    # beyond a short convolution cache. Keep every address within its row and
    # select the history in registers. The caller masks padded output lanes.
    raw_row = tl.minimum(tl.maximum(src, begin), end - 1)
    hist_row = tl.minimum(tl.maximum(src - begin + CACHE_LEN, 0), CACHE_LEN - 1)
    channel = tl.minimum(d, DIM - 1)
    raw = tl.load(X + raw_row[:, None] * SX + channel[None, :])
    hist = tl.load(
        STATE + slot * SS0 + channel[None, :] * SS1 + hist_row[:, None] * SS2
    ).to(tl.float32)
    return tl.where(
        src[:, None] >= begin,
        raw.to(STATE.dtype.element_ty).to(tl.float32),
        tl.where(use_initial, hist, 0.0),
    )


@triton.jit
def _previous_chunk_readout(
    C,
    STATES,
    INITIAL,
    t,
    p,
    chunk,
    head,
    req,
    prev_req,
    group,
    begin,
    end,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    CT: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Select values from the two allocations; CANN cannot merge base pointers.
    acc = tl.full((BLOCK_T, BLOCK_P), 0, tl.float32)
    cache = STATES + (tl.maximum(chunk - 1, 0) * H + head) * P * N
    for start in range(tl.cdiv(N, BLOCK_N)):
        n = start * BLOCK_N + tl.arange(0, BLOCK_N)
        offsets = n[:, None] + p[None, :] * N
        valid = (n[:, None] < N) & (p[None, :] < P)
        cs = tl.load(
            C + (begin + t[:, None]) * CT + group * N + n[None, :],
            (t[:, None] < end - begin) & (n[None, :] < N),
            other=0,
        )
        prev = tl.load(cache + offsets, valid, other=0)
        if HAS_INITIAL:
            first = tl.load(
                INITIAL + (req * H + head) * P * N + offsets, valid, other=0
            )
            prev = tl.where(req == prev_req, prev, first)
        else:
            prev = tl.where(req == prev_req, prev, 0.0)
        acc = tl.dot(cs, prev.to(cs.dtype), acc)
    return acc


@libentry()
@triton.jit(do_not_specialize=["root", "offset"])
def _eager_rounding_seed(GRAPH, OUT, root, offset):
    value = philox_randint(root, offset, 10).to(tl.int64) & 0xFFFFFFFF
    tl.store(OUT, value)
    tl.store(GRAPH, value)


@libentry()
@triton.jit(do_not_specialize=["subsequence"])
def _graph_seed(STATE, COUNTER, OUT, subsequence):
    # CANN lowers an atomic fetch-and-add to a host-initialized lock, which
    # cannot be captured. Each captured call owns a Philox subsequence, so two
    # streams may safely read the same ticket. 910B supports a device-only
    # non-returning i32 atomic increment, ordered before this graph's next replay.
    draw = tl.load(COUNTER).to(tl.int64) & 0xFFFFFFFF
    offset = (subsequence.to(tl.int64) << 32) | draw
    seed = philox_randint(tl.load(STATE), offset, 10)
    tl.store(OUT, seed.to(tl.int64) & 0xFFFFFFFF)
    tl.atomic_add(COUNTER, 1, sem="relaxed")


_capture_subsequences = count(1)


def graph_rounding_seed(state, output):
    counter = state[1:].view(torch.int32)
    _graph_seed[(1,)](state, counter, output, next(_capture_subsequences), num_warps=1)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_conv_cache_update"),
    key=["DIM", "WIDTH"],
    restore_value=["STATE"],
)
@triton.jit
def _update_conv_cache(
    X,
    STATE,
    CU,
    SLOTS,
    INITIAL,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    SX: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    LOCAL: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    slot = req + 1 if LOCAL else tl.load(SLOTS + req * SLOT_STRIDE).to(tl.int64)
    if end <= begin or slot <= 0:
        return
    d = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
    page = STATE + slot * S0 + d * S1
    use_initial = _load_initial_mask(INITIAL + req) if HAS_INITIAL else True
    # The read source in the old cache is always ahead of j for a nonempty
    # request. Advancing j preserves each source, for both DS and SD strides.
    for j in tl.static_range(WIDTH - 1):
        row = end - (WIDTH - 1) + j
        if row >= begin:
            value = tl.load(X + row * SX + d, d < DIM, 0).to(STATE.dtype.element_ty)
        else:
            old = tl.load(page + (end - begin + j) * S2, d < DIM, 0)
            value = tl.where(use_initial, old, 0.0).to(STATE.dtype.element_ty)
        tl.store(page + j * S2, value, d < DIM)


def update_conv_cache(x, state, cu, slots, initial, width, local):
    _update_conv_cache[
        lambda m: (cu.numel() - 1, triton.cdiv(x.shape[1], m["BLOCK_D"]))
    ](
        x,
        state,
        cu,
        slots,
        initial,
        x.shape[1],
        width,
        x.stride(0),
        *state.stride(),
        slots.stride(0),
        local,
        initial is not None,
    )


@triton.jit
def _packed_fir(
    X,
    W,
    BIAS,
    STATE,
    CU,
    SLOTS,
    INIT,
    OUT,
    TOKENS: tl.constexpr,
    DIM: tl.constexpr,
    REQS: tl.constexpr,
    SX: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    TS: tl.constexpr,
    HAS_INIT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    WRITE_CACHE: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    block, tile = tl.program_id(0), tl.program_id(1)
    # Round each request's starting block up. One spare block per request
    # accommodates a non-aligned end without padding or copying the input.
    req, first, begin = 0, 0, 0
    if REQS > 1:
        for i in tl.static_range(1, REQS):
            boundary = tl.load(CU + i)
            first_i = tl.cdiv(boundary, BT) + i
            req = tl.where(block >= first_i, i, req)
            first = tl.where(block >= first_i, first_i, first)
            begin = tl.where(block >= first_i, boundary, begin)
        end = tl.load(CU + req + 1)
    else:
        end = TOKENS + block * 0
    start = begin + (block - first) * BT
    if start >= end:
        return
    slot = tl.load(SLOTS + req * TS).to(tl.int64)
    if slot <= 0:
        return
    d = tile * BD + tl.arange(0, BD)
    q = tl.arange(0, BD * 4)
    w = tl.load(W + tile * BD * 4 + q, tile * BD * 4 + q < DIM * 4, 0)
    i = tl.arange(0, BD) * 4
    w0 = tl.gather(w, i, 0).to(tl.float32)
    w1 = tl.gather(w, i + 1, 0).to(tl.float32)
    w2 = tl.gather(w, i + 2, 0).to(tl.float32)
    w3 = tl.gather(w, i + 3, 0).to(tl.float32)
    page = STATE + slot * S0 + d * S1
    if block == first:
        init = (
            tl.load(INIT.to(tl.pointer_type(tl.uint8)) + req) != 0 if HAS_INIT else True
        )
        h0 = tl.load(page, (d < DIM) & init, 0).to(tl.float32)
        h1 = tl.load(page + S2, (d < DIM) & init, 0).to(tl.float32)
        h2 = tl.load(page + 2 * S2, (d < DIM) & init, 0).to(tl.float32)
    else:
        h0 = tl.load(X + (start - 3).to(tl.int64) * SX + d, d < DIM, 0).to(tl.float32)
        h1 = tl.load(X + (start - 2).to(tl.int64) * SX + d, d < DIM, 0).to(tl.float32)
        h2 = tl.load(X + (start - 1).to(tl.int64) * SX + d, d < DIM, 0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(BIAS + d, d < DIM, 0).to(tl.float32)
    for j in tl.static_range(BT):
        row = tl.minimum(start + j, end - 1).to(tl.int64)
        x = tl.load(X + row * SX + d, d < DIM, 0).to(tl.float32)
        acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3
        if HAS_BIAS:
            acc += bias
        if SILU:
            acc *= tl.sigmoid(acc)
        tl.store(OUT + row * DIM + d, acc, (start + j < end) & (d < DIM))
        h0, h1, h2 = h1, h2, x
    if WRITE_CACHE and block == first:
        # Only the first tile reads the old page. All other tiles seed from X.
        for k in tl.static_range(3):
            src = end - 3 + k
            if src >= begin:
                value = tl.load(X + src.to(tl.int64) * SX + d, d < DIM, 0)
            else:
                init = (
                    tl.load(INIT.to(tl.pointer_type(tl.uint8)) + req) != 0
                    if HAS_INIT
                    else True
                )
                value = tl.load(page + (end - begin + k) * S2, (d < DIM) & init, 0)
            tl.store(page + k * S2, value, d < DIM)


def use_packed_fir(x, weight, state, meta, cache, checkpoint):
    tokens, dim = x.shape
    _, heads, p, n = cache.shape
    if (
        weight.shape[1] != 4
        or not weight.is_contiguous()
        or state.shape[2] != 3
        or x.dtype != state.dtype
        or not 0 < meta.num_prefills <= 8
        or (triton.cdiv(tokens, 8) + meta.num_prefills) * triton.cdiv(dim, 512)
        > _MAX_GRID
    ):
        return False
    if x.dtype == torch.bfloat16:
        return (
            checkpoint is not None
            or meta.chunk_size >= 1024
            or p >= 512
            or (heads >= 32 and p >= 128 and n >= 128)
        )
    return (
        x.dtype == torch.float32
        and meta.num_prefills > 1
        and tokens >= 512
        and p == n == 64
        and (meta.chunk_size <= 8 or meta.chunk_size >= 256)
    )


def packed_fir(x, weight, bias, state, meta, activation, write_cache, bt=8, bd=512):
    """Convolve packed requests with one history load per time and channel tile."""
    tokens, dim = x.shape
    reqs = meta.num_prefills
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    grid = (triton.cdiv(tokens, bt) + (reqs if reqs > 1 else 0), triton.cdiv(dim, bd))
    _packed_fir[grid](
        x,
        weight,
        bias,
        state,
        meta.query_start_loc_p,
        meta.state_indices_tensor_p,
        meta.has_initial_states_p,
        out,
        tokens,
        dim,
        reqs,
        x.stride(0),
        *state.stride(),
        meta.state_indices_tensor_p.stride(0),
        meta.has_initial_states_p is not None,
        bias is not None,
        activation in (True, "silu", "swish"),
        write_cache,
        bt,
        bd,
    )
    return out


@triton.jit
def _spec_fir(
    X,
    W,
    BIAS,
    STATE,
    TABLE,
    CU,
    ACCEPTED,
    OUT,
    DIM: tl.constexpr,
    SX: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    TS: tl.constexpr,
    CACHE_LEN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    BD: tl.constexpr,
):
    req, tile = tl.program_id(0), tl.program_id(1)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1)
    if end == begin:
        return
    d = tile * BD + tl.arange(0, BD)
    slot = tl.load(TABLE + req * TS).to(tl.int64)
    if slot <= 0:
        for row in range(begin, end):
            inp = tl.load(X + row * SX + d, d < DIM, 0)
            tl.store(OUT + row * DIM + d, inp, d < DIM)
        return
    accepted = tl.load(ACCEPTED + req) - 1
    page = STATE + slot * S0 + d * S1
    h0 = tl.load(page + accepted * S2, d < DIM, 0)
    h1 = tl.load(page + (accepted + 1) * S2, d < DIM, 0)
    h2 = tl.load(page + (accepted + 2) * S2, d < DIM, 0)
    # Retain the two accepted history tokens in registers before rolling
    # the speculative window over the original cache page.
    tl.store(page, h1, d < DIM)
    tl.store(page + S2, h2, d < DIM)
    wp = W + d * 4
    w0 = tl.load(wp, d < DIM, 0).to(tl.float32)
    w1 = tl.load(wp + 1, d < DIM, 0).to(tl.float32)
    w2 = tl.load(wp + 2, d < DIM, 0).to(tl.float32)
    w3 = tl.load(wp + 3, d < DIM, 0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(BIAS + d, d < DIM, 0).to(tl.float32)
    for step in range(end - begin):
        row = begin + step
        inp = tl.load(X + row * SX + d, d < DIM, 0)
        acc = (
            h0.to(tl.float32) * w0
            + h1.to(tl.float32) * w1
            + h2.to(tl.float32) * w2
            + inp.to(tl.float32) * w3
        )
        if HAS_BIAS:
            acc += bias
        if SILU:
            acc *= tl.sigmoid(acc)
        tl.store(OUT + row * DIM + d, acc, d < DIM)
        if step + 2 < CACHE_LEN:
            tl.store(page + (step + 2) * S2, inp, d < DIM)
        h0, h1, h2 = h1, h2, inp


def spec_fir(x, weight, bias, state, meta, activation, bd=128):
    dim = x.shape[1]
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    _spec_fir[(meta.num_decodes, triton.cdiv(dim, bd))](
        x,
        weight,
        bias,
        state,
        meta.state_indices_tensor_d,
        meta.query_start_loc_d,
        meta.num_accepted_tokens,
        out,
        dim,
        x.stride(0),
        *state.stride(),
        meta.state_indices_tensor_d.stride(0),
        state.shape[2],
        bias is not None,
        activation in (True, "silu", "swish"),
        bd,
    )
    return out


@triton.jit
def _decode_conv_ds(
    X,
    W,
    BIAS,
    STATE,
    CU,
    SLOTS,
    Y,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    SX: tl.constexpr,
    SS: tl.constexpr,
    TS: tl.constexpr,
    BIASED: tl.constexpr,
    SILU: tl.constexpr,
    BD: tl.constexpr,
):
    req, tile = tl.program_id(0), tl.program_id(1)
    row = tl.load(CU + req).to(tl.int64)
    slot = tl.load(SLOTS + req * TS).to(tl.int64)
    if row == tl.load(CU + req + 1) or slot <= 0:
        return
    local = tl.arange(0, BD)
    d = tile * BD + local
    q = tl.arange(0, triton.next_power_of_2(BD * (WIDTH - 1)))
    page = STATE + slot * SS + tile * BD * (WIDTH - 1)
    live = (q < BD * (WIDTH - 1)) & (tile * BD + q // (WIDTH - 1) < DIM)
    history = tl.load(page + q, live, 0)
    w = tl.arange(0, triton.next_power_of_2(BD * WIDTH))
    weights = tl.load(
        W + tile * BD * WIDTH + w, (w < BD * WIDTH) & (tile * BD + w // WIDTH < DIM), 0
    )
    x = tl.load(X + row * SX + d, d < DIM, 0).to(STATE.dtype.element_ty)
    acc = tl.full((BD,), 0, tl.float32)
    for k in tl.static_range(WIDTH):
        if k < WIDTH - 1:
            v = tl.gather(history, local * (WIDTH - 1) + k, 0)
        else:
            v = x
        wk = tl.gather(weights, local * WIDTH + k, 0)
        acc += v.to(tl.float32) * wk.to(tl.float32)
    if BIASED:
        acc += tl.load(BIAS + d, d < DIM, 0).to(tl.float32)
    if SILU:
        acc *= tl.sigmoid(acc)
    tl.store(Y + row * DIM + d, acc.to(STATE.dtype.element_ty), d < DIM)
    # Shift in registers, then issue a single contiguous cache write per tile.
    old = tl.gather(history, tl.minimum(q + 1, BD * (WIDTH - 1) - 1), 0)
    cur = tl.gather(x, tl.minimum(q // (WIDTH - 1), BD - 1), 0)
    tl.store(page + q, tl.where(q % (WIDTH - 1) == WIDTH - 2, cur, old), live)


@triton.jit
def _conv_sequence(
    X,
    W,
    BIAS,
    CACHE,
    CU,
    SLOTS,
    MASK,
    OUT,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    SX: tl.constexpr,
    SW: tl.constexpr,
    SK: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    TS: tl.constexpr,
    INIT: tl.constexpr,
    BIASED: tl.constexpr,
    SILU: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
    WRITE_CACHE: tl.constexpr,
):
    req = tl.program_id(0)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1)
    slot = tl.load(SLOTS + req * TS).to(tl.int64)
    start = begin + tl.program_id(2) * BT
    if end <= start or slot <= 0:
        return
    page = CACHE + slot * S0 + d * S1
    initial = _load_initial_mask(MASK + req) if INIT else True
    valid = d < DIM
    if BT and DIM >= BD and X.dtype.element_ty == tl.float32:
        if start != begin and start + BT <= end:
            # A complete interior tile reads only the packed input. Load the
            # time-by-channel rectangle directly, with constant row stride.
            t = tl.arange(0, BT)
            base = X + start * SX + tl.program_id(1) * BD
            tile_acc = tl.full((BT, BD), 0, tl.float32)
            for k in tl.static_range(WIDTH):
                row_offset = t - (WIDTH - 1) + k
                tile_x = tl.load(
                    base + row_offset[:, None] * SX + tl.arange(0, BD)[None, :],
                    valid[None, :],
                    0,
                )
                wk = tl.load(W + d * SW + k * SK, valid, 0).to(tl.float32)
                tile_acc += (
                    tile_x.to(CACHE.dtype.element_ty).to(tl.float32) * wk[None, :]
                )
            if BIASED:
                tile_acc += tl.load(BIAS + d, valid, 0).to(tl.float32)[None, :]
            if SILU:
                tile_acc *= tl.sigmoid(tile_acc)
            tl.store(
                OUT + (start + t[:, None]) * DIM + d[None, :],
                tile_acc.to(CACHE.dtype.element_ty),
                valid[None, :],
            )
            return
    # Each tile owns consecutive tokens. Only tile zero needs the old cache.
    if BT and start != begin:
        h0 = tl.load(X + (start - WIDTH + 1) * SX + d, valid, 0).to(
            CACHE.dtype.element_ty
        )
        if WIDTH >= 3:
            h1 = tl.load(X + (start - WIDTH + 2) * SX + d, valid, 0).to(
                CACHE.dtype.element_ty
            )
        if WIDTH == 4:
            h2 = tl.load(X + (start - 1) * SX + d, valid, 0).to(CACHE.dtype.element_ty)
    else:
        h0 = tl.load(page, valid & initial, 0)
        if WIDTH >= 3:
            h1 = tl.load(page + S2, valid & initial, 0)
        if WIDTH == 4:
            h2 = tl.load(page + 2 * S2, valid & initial, 0)
    w0 = tl.load(W + d * SW, valid, 0).to(tl.float32)
    if WIDTH >= 3:
        w1 = tl.load(W + d * SW + SK, valid, 0).to(tl.float32)
    if WIDTH == 4:
        w2 = tl.load(W + d * SW + 2 * SK, valid, 0).to(tl.float32)
    wlast = tl.load(W + d * SW + (WIDTH - 1) * SK, valid, 0).to(tl.float32)
    if BIASED:
        bias = tl.load(BIAS + d, valid, 0).to(tl.float32)
    stop = tl.minimum(end, start + BT) if BT else end
    for row in range(start, stop):
        v = tl.load(X + row * SX + d, valid, 0).to(CACHE.dtype.element_ty)
        acc = h0.to(tl.float32) * w0
        if WIDTH >= 3:
            acc += h1.to(tl.float32) * w1
        if WIDTH == 4:
            acc += h2.to(tl.float32) * w2
        acc += v.to(tl.float32) * wlast
        if BIASED:
            acc += bias
        if SILU:
            acc *= tl.sigmoid(acc)
        tl.store(OUT + row * DIM + d, acc.to(CACHE.dtype.element_ty), valid)
        if WIDTH == 4:
            h0, h1, h2 = h1, h2, v
        elif WIDTH == 3:
            h0, h1 = h1, v
        else:
            h0 = v
    if WRITE_CACHE and start == begin:
        # The other time tiles seed from X, so updating this page cannot
        # race. For a short request the rolling registers include its history.
        if BT and stop < end:
            h0 = tl.load(X + (end - WIDTH + 1) * SX + d, valid, 0).to(
                CACHE.dtype.element_ty
            )
            if WIDTH >= 3:
                h1 = tl.load(X + (end - WIDTH + 2) * SX + d, valid, 0).to(
                    CACHE.dtype.element_ty
                )
            if WIDTH == 4:
                h2 = tl.load(X + (end - 1) * SX + d, valid, 0).to(
                    CACHE.dtype.element_ty
                )
        tl.store(page, h0, valid)
        if WIDTH >= 3:
            tl.store(page + S2, h1, valid)
        if WIDTH == 4:
            tl.store(page + 2 * S2, h2, valid)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_conv_update"),
    key=["DIM", "WIDTH", "MAX_QUERY", "APC", "SPEC"],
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
    req = tl.program_id(0)
    begin = tl.load(CU + req).to(tl.int64)
    length = tl.load(CU + req + 1) - begin
    if length <= 0:
        return
    base = TABLE + req * TS0
    slot = tl.load(base + tl.load(INIT_IDX + req) * TS1) if APC else tl.load(base)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    if slot <= 0:
        # vLLM passes the projection through for null decode rows. Copy only
        # those rows instead of launching a full-batch copy before convolution.
        for step in range(length):
            row = begin + step
            v = tl.load(X + row * SX + d, d < DIM, 0)
            tl.store(Y + row * DIM + d, v, d < DIM)
        return
    dst = tl.load(base + tl.load(LAST_IDX + req) * TS1) if APC else slot
    history = STATE + slot.to(tl.int64) * S0 + d * S1
    dest = STATE + dst.to(tl.int64) * S0 + d * S1
    if MAX_QUERY == 1 and QUERY_BOUND == 1 and not SPEC:
        acc = tl.full((BLOCK_D,), 0, tl.float32)
        for k in tl.static_range(WIDTH):
            if k < WIDTH - 1:
                v = tl.load(history + k * S2, d < DIM, 0)
            else:
                v = tl.load(X + begin * SX + d, d < DIM, 0).to(STATE.dtype.element_ty)
            w = tl.load(W + d * SW0 + k * SW1, d < DIM, 0).to(tl.float32)
            acc += v.to(tl.float32) * w
            if k > 0:
                tl.store(dest + (k - 1) * S2, v, (d < DIM) & (dst > 0))
        if HAS_BIAS:
            acc += tl.load(BIAS + d, d < DIM, 0).to(tl.float32)
        if SILU:
            acc *= tl.sigmoid(acc)
        tl.store(Y + begin * DIM + d, acc.to(STATE.dtype.element_ty), d < DIM)
    else:
        accepted = tl.load(ACCEPTED + req) - 1 if SPEC else 0
        # Branch on the token before forming the DMA address. A masked 2-D
        # gather on CANN can issue a transfer before the first packed row.
        for step in range(length):
            acc = tl.full((BLOCK_D,), 0, tl.float32)
            for k in tl.static_range(WIDTH):
                offset = step + k - WIDTH + 1
                if offset < 0:
                    v = tl.load(history + (accepted + step + k) * S2, d < DIM, 0)
                else:
                    v = tl.load(X + (begin + offset) * SX + d, d < DIM, 0).to(
                        STATE.dtype.element_ty
                    )
                w = tl.load(W + d * SW0 + k * SW1, d < DIM, 0).to(tl.float32)
                acc += v.to(tl.float32) * w
            if HAS_BIAS:
                acc += tl.load(BIAS + d, d < DIM, 0).to(tl.float32)
            if SILU:
                acc *= tl.sigmoid(acc)
            tl.store(
                Y + (begin + step) * DIM + d, acc.to(STATE.dtype.element_ty), d < DIM
            )
        prefix = WIDTH - 2 if SPEC else WIDTH - 1 - QUERY_BOUND
        if dst > 0:
            for j in range(tl.minimum(CACHE_LEN, length + prefix)):
                if j < prefix:
                    src = j + accepted + 1 if SPEC else j + length
                    v = tl.load(history + src * S2, d < DIM, 0)
                else:
                    v = tl.load(X + (begin + j - prefix) * SX + d, d < DIM, 0).to(
                        STATE.dtype.element_ty
                    )
                tl.store(dest + j * S2, v, d < DIM)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_conv"),
    key=["DIM", "WIDTH", "CHUNK_SIZE", "PREFILL"],
    warmup=2,
    rep=5,
)
@triton.jit
def _conv(
    X,
    W,
    BIAS,
    STATE,
    CU,
    SLOTS,
    INITIAL,
    CHUNKS,
    SEQ_IDS,
    Y,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    SX: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    SS2: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    PREFILL: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    CACHE_LEN: tl.constexpr,
    COUNT: tl.constexpr,
    LOCAL_HISTORY: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tiles_t: tl.constexpr = tl.cdiv(CHUNK_SIZE, BLOCK_T)
    tiles_d: tl.constexpr = tl.cdiv(DIM, BLOCK_D)
    for tile in range(
        tl.program_id(0).to(tl.int64), COUNT * tiles_t * tiles_d, tl.num_programs(0)
    ):
        chunk = tile // (tiles_t * tiles_d)
        req = tl.load(SEQ_IDS + chunk) if PREFILL else chunk
        begin = tl.load(CU + req).to(tl.int64)
        end = tl.load(CU + req + 1).to(tl.int64)
        chunk_begin = tl.load(CHUNKS + chunk).to(tl.int64) if PREFILL else begin
        chunk_end = tl.load(CHUNKS + chunk + 1).to(tl.int64) if PREFILL else end
        slot = (
            req + 1
            if LOCAL_HISTORY
            else tl.load(SLOTS + req * SLOT_STRIDE).to(tl.int64)
        )
        tile_begin = chunk_begin + (tile // tiles_d % tiles_t) * BLOCK_T
        if tile_begin < chunk_end and slot > 0:
            t = tile_begin + tl.arange(0, BLOCK_T)
            d = (tile % tiles_d) * BLOCK_D + tl.arange(0, BLOCK_D)
            use_initial = _load_initial_mask(INITIAL + req) if HAS_INITIAL else True
            acc = tl.full((BLOCK_T, BLOCK_D), 0, tl.float32)
            if tile_begin >= begin + WIDTH - 1 and tile_begin + BLOCK_T <= chunk_end:
                tile_x = X + tile_begin * SX + (tile % tiles_d) * BLOCK_D
                for k in tl.static_range(WIDTH):
                    row = tl.arange(0, BLOCK_T) - (WIDTH - 1) + k
                    raw = tl.load(
                        tile_x + row[:, None] * SX + tl.arange(0, BLOCK_D)[None, :],
                        d[None, :] < DIM,
                        0,
                    )
                    sample = raw.to(STATE.dtype.element_ty).to(tl.float32)
                    weight = tl.load(W + d * SW0 + k * SW1, d < DIM, 0).to(tl.float32)
                    acc += sample * weight[None, :]
            else:
                for k in tl.static_range(WIDTH):
                    sample = _conv_sample(
                        X,
                        STATE,
                        t - (WIDTH - 1) + k,
                        d,
                        begin,
                        end,
                        slot,
                        use_initial,
                        SX,
                        SS0,
                        SS1,
                        SS2,
                        DIM,
                        CACHE_LEN,
                    )
                    weight = tl.load(W + d * SW0 + k * SW1, d < DIM, 0).to(tl.float32)
                    acc += sample * weight[None, :]
            if HAS_BIAS:
                acc += tl.load(BIAS + d, d < DIM, other=0).to(tl.float32)[None, :]
            if SILU:
                acc = acc * tl.sigmoid(acc)
            # vLLM materializes the convolution in the cache dtype before returning x.dtype.
            result = acc.to(STATE.dtype.element_ty).to(Y.dtype.element_ty)
            tl.store(
                Y + t[:, None] * DIM + d[None, :],
                result,
                (t[:, None] < chunk_end) & (d[None, :] < DIM),
            )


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
    requests = cu.numel() - 1
    if (
        chunks is not None
        and requests > 0
        and not local_history
        and state.shape[2] == weight.shape[1] - 1
    ):
        tokens, dim = x.shape
        channel_tiles = triton.cdiv(dim, 128)
        time_tiles = triton.cdiv(tokens, 16)
        tiled = (
            tokens > 32
            and requests <= 8
            and (x.dtype == torch.float32 or (tokens <= 512 and dim <= 2048))
            and history_length in (None, state.shape[2])
            and requests * channel_tiles * time_tiles <= _MAX_GRID
        )
        short = tokens <= 64 or (tokens <= 128 and dim <= 2048)
        if tiled or (short and write_cache and requests * channel_tiles <= _MAX_GRID):
            _conv_sequence[(requests, channel_tiles, time_tiles if tiled else 1)](
                x,
                weight,
                bias,
                state,
                cu,
                slots,
                initial,
                y,
                dim,
                weight.shape[1],
                x.stride(0),
                *weight.stride(),
                *state.stride(),
                slots.stride(0),
                initial is not None,
                bias is not None,
                activation in (True, "silu", "swish"),
                128,
                16 if tiled else 0,
                write_cache,
            )
            return y
    if (
        count
        and chunks is None
        and chunk_size == 1
        and x.shape[0] == count
        and write_cache
        and not local_history
        and initial is None
        and state.shape[2] == weight.shape[1] - 1
    ):
        if (
            x.shape[1] % 128 == 0
            and state.stride(1) == state.shape[2]
            and state.stride(2) == 1
            and weight.is_contiguous()
        ):
            _decode_conv_ds[(count, triton.cdiv(x.shape[1], 128))](
                x,
                weight,
                bias,
                state,
                cu,
                slots,
                y,
                x.shape[1],
                weight.shape[1],
                x.stride(0),
                state.stride(0),
                slots.stride(0),
                bias is not None,
                activation in (True, "silu", "swish"),
                128,
            )
            return y
        _conv_update_extended[lambda m: (count, triton.cdiv(x.shape[1], m["BLOCK_D"]))](
            x,
            weight,
            bias,
            state,
            cu,
            slots,
            None,
            None,
            None,
            y,
            x.shape[1],
            weight.shape[1],
            1,
            1,
            state.shape[2],
            x.stride(0),
            *weight.stride(),
            *state.stride(),
            slots.stride(0),
            0,
            False,
            False,
            bias is not None,
            activation in (True, "silu", "swish"),
        )
        return y
    if count:
        _conv[
            lambda m: (
                min(
                    _MAX_GRID,
                    count
                    * triton.cdiv(chunk_size, m["BLOCK_T"])
                    * triton.cdiv(x.shape[1], m["BLOCK_D"]),
                ),
            )
        ](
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
            count,
            local_history,
        )
        if write_cache:
            update_conv_cache(
                x, state, cu, slots, initial, weight.shape[1], local_history
            )
    return y


@triton.jit
def _time_tile(DT, A, BIAS, rows, valid, head, SD: tl.constexpr):
    raw = tl.load(DT + rows * SD + head, valid, 0).to(tl.float32)
    delta = tl.where(valid, softplus(raw + tl.load(BIAS + head).to(tl.float32)), 0.0)
    log_decay = delta * tl.load(A + head).to(tl.float32)
    return delta, tl.cumsum(log_decay, 0), tl.sum(log_decay, 0)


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
    )


@triton.jit
def _vector_ssd(
    X,
    DT,
    A,
    D,
    BIAS,
    CACHE,
    SLOTS,
    INITIAL,
    CU,
    LAST,
    OUT,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    SX: tl.constexpr,
    SD: tl.constexpr,
    SO: tl.constexpr,
    SS: tl.constexpr,
    TS: tl.constexpr,
    INIT: tl.constexpr,
    BP: tl.constexpr,
    BN: tl.constexpr,
):
    req, h, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    first = 0
    if req > 0:
        first = tl.load(LAST + req - 1) + 1
    last = tl.load(LAST + req)
    if last < first:
        return
    p, n = tile * BP + tl.arange(0, BP), tl.arange(0, BN)
    slot = tl.load(SLOTS + req * TS).to(tl.int64)
    page = CACHE + slot * SS + (h * P + p[:, None]) * N + n[None, :]
    valid = (p[:, None] < P) & (n[None, :] < N)
    state = tl.full((BP, BN), 0, tl.float32)
    if INIT:
        if slot > 0 and _load_initial_mask(INITIAL + req):
            state = tl.load(page, valid, 0).to(tl.float32)
    alpha = tl.load(A + h).to(tl.float32)
    bias = tl.load(BIAS + h).to(tl.float32)
    direct = tl.load(D + h).to(tl.float32)
    group = h // (H // G)
    for chunk in range(first, last + 1):
        begin = tl.load(CU + chunk).to(tl.int64)
        end = tl.load(CU + chunk + 1)
        incoming = (
            state.to(CACHE.dtype.element_ty).to(X.dtype.element_ty).to(tl.float32)
        )
        local = tl.full((BP, BN), 0, tl.float32)
        log = 0.0
        for row in range(begin, end):
            x = tl.load(X + row * SX + h * P + p, p < P, 0).to(tl.float32)
            bptr = X + row * SX + H * P + group * N + n
            b = tl.load(bptr, n < N, 0).to(tl.float32)
            c = tl.load(bptr + G * N, n < N, 0).to(tl.float32)
            delta = softplus(tl.load(DT + row * SD + h).to(tl.float32) + bias)
            log += delta * alpha
            local = (
                local * fast_exp(tl.minimum(delta * alpha, 0.0))
                + x[:, None] * (delta * b)[None, :]
            )
            y = tl.sum((local + incoming * fast_exp(log)) * c[None, :], 1)
            tl.store(OUT + row * SO + h * P + p, y + x * direct, p < P)
        state = state * fast_exp(log) + local
    if slot > 0:
        tl.store(page, state, valid)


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


def supports_ssd(meta, heads, p, n):
    blocks = (meta.cu_chunk_seqlen_p.numel() - 1) * triton.cdiv(meta.chunk_size, 64)
    return (
        blocks * heads * triton.cdiv(p, 64) * triton.cdiv(n, 64) <= _MAX_GRID
        and meta.num_prefills * heads * triton.cdiv(p * n, 512) <= _MAX_GRID
        and blocks * heads * p * n * 4 <= 128 * 1024 * 1024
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


def prefill(
    x,
    dt,
    weight,
    conv_bias,
    conv_cache,
    a,
    d,
    dt_bias,
    cache,
    meta,
    out,
    groups,
    activation,
):
    slots, mask = meta.state_indices_tensor_p, meta.has_initial_states_p
    cp = getattr(meta, "checkpoint_meta", None)
    if use_packed_fir(x, weight, conv_cache, meta, cache, cp):
        y = packed_fir(x, weight, conv_bias, conv_cache, meta, activation, cp is None)
    else:
        y = convolution(
            x,
            weight,
            conv_bias,
            conv_cache,
            meta.query_start_loc_p,
            slots,
            mask,
            meta.cu_chunk_seqlen_p,
            meta.seq_idx_p,
            meta.chunk_size,
            activation,
            write_cache=cp is None,
        )
    if cp is not None:
        _checkpoint_histories[(meta.num_prefills, triton.cdiv(x.shape[1], 128))](
            x,
            conv_cache,
            meta.query_start_loc_p,
            slots,
            mask,
            cp.checkpoint_offsets,
            cp.state_indices,
            x.shape[1],
            weight.shape[1] - 1,
            x.stride(0),
            *conv_cache.stride(),
            slots.stride(0),
            mask is not None,
            128,
        )
        return blocked_ssd(y, dt, a, d, dt_bias, cache, slots, mask, meta, out, groups)
    return ssd_prefill(y, dt, a, d, dt_bias, cache, slots, mask, meta, out, groups)


def ssd_prefill(xbc, dt, a, d, bias, cache, slots, initial, meta, out, groups):
    _, heads, p, n = cache.shape
    if xbc.shape[0] <= 128 and p <= 64 and n <= 64:
        bp = min(16, triton.next_power_of_2(p))
        _vector_ssd[(meta.num_prefills, heads, triton.cdiv(p, bp))](
            xbc,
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
            heads,
            p,
            n,
            groups,
            xbc.stride(0),
            dt.stride(0),
            out.stride(0),
            cache.stride(0),
            slots.stride(0),
            initial is not None and meta.prep_initial_states,
            bp,
            triton.next_power_of_2(n),
        )
        return
    chunks = meta.cu_chunk_seqlen_p.numel() - 1
    if meta.chunk_size > 64 or n > 128 or chunks > 8 * meta.num_prefills:
        return blocked_ssd(
            xbc, dt, a, d, bias, cache, slots, initial, meta, out, groups
        )
    bp = min(64, max(16, triton.next_power_of_2(p)))
    _ssd_prefill[(meta.num_prefills, heads, triton.cdiv(p, bp))](
        xbc,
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
        heads,
        p,
        n,
        groups,
        xbc.stride(0),
        dt.stride(0),
        out.stride(0),
        cache.stride(0),
        slots.stride(0),
        initial is not None and meta.prep_initial_states,
        max(16, meta.chunk_size),
        bp,
        max(16, triton.next_power_of_2(n)),
    )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_state_copy"), key=["SIZE"], warmup=2, rep=5
)
@triton.jit
def _gather(
    STATE,
    SLOTS,
    INITIAL,
    OUT,
    SIZE: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(SLOTS + req * SLOT_STRIDE).to(tl.int64)
    valid = (slot > 0) & (_load_initial_mask(INITIAL + req) if HAS_INITIAL else False)
    value = tl.load(STATE + slot * STATE_STRIDE + k, (k < SIZE) & valid, other=0)
    tl.store(OUT + req * SIZE + k, value, k < SIZE)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_state_copy"), key=["SIZE"], warmup=2, rep=5
)
@triton.jit
def _store_conv_prefill(
    X,
    HISTORY,
    TABLE,
    INIT_SLOTS,
    INITIAL,
    CU,
    FIRST,
    LAST,
    COMPUTED,
    CACHE,
    SIZE: tl.constexpr,
    LENGTH: tl.constexpr,
    HISTORY_LENGTH: tl.constexpr,
    INIT_STRIDE: tl.constexpr,
    SX: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    APC: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req, col = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    if end <= begin:
        return
    first = tl.load(FIRST + req) if APC else 0
    last = tl.load(LAST + req) if APC else 0
    if col < first or col > last:
        return
    if APC:
        computed = tl.load(COMPUTED + req)
        position = (
            end
            if col == last
            else begin + BLOCK_SIZE - computed % BLOCK_SIZE + (col - first) * BLOCK_SIZE
        )
        slot = tl.load(TABLE + req * TS0 + col * TS1).to(tl.int64)
    else:
        position = end
        slot = tl.load(TABLE + req * TS0).to(tl.int64)
    # Native prefill's short-sequence branch updates the input history slot.
    if col == last and end - begin < LENGTH:
        slot = tl.load(INIT_SLOTS + req * INIT_STRIDE).to(tl.int64)
    if slot <= 0:
        return
    k = tl.program_id(2).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    d, j = k // LENGTH, k % LENGTH
    src = position - LENGTH + j
    use_initial = _load_initial_mask(INITIAL + req) if HAS_INITIAL else False
    old = tl.load(
        HISTORY
        + (req + 1) * (SIZE // LENGTH) * HISTORY_LENGTH
        + d * HISTORY_LENGTH
        + src
        - begin
        + LENGTH,
        (k < SIZE) & (src < begin) & (src >= begin - LENGTH) & use_initial,
        other=0,
    )
    new = tl.load(X + src * SX + d, (k < SIZE) & (src >= begin) & (src < end), other=0)
    value = tl.where(src < begin, old, new)
    tl.store(CACHE + slot * S0 + d * S1 + j * S2, value, k < SIZE)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_decode_reduce"),
    key=["FEATURES", "SPLITS"],
    warmup=2,
    rep=5,
)
@triton.jit
def _reduce_decode(
    PARTIAL,
    OUT,
    CU,
    SLOTS,
    FEATURES: tl.constexpr,
    SPLITS: tl.constexpr,
    SO: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    SKIP_NULL: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    if SKIP_NULL:
        if tl.load(SLOTS + req * SLOT_STRIDE) <= 0:
            return
    feature = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    local = tl.arange(0, BLOCK_SPLITS)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    for row in range(begin, end):
        acc = tl.full((BLOCK,), 0, tl.float32)
        for start in range(tl.cdiv(SPLITS, BLOCK_SPLITS)):
            split = start * BLOCK_SPLITS + local
            value = tl.load(
                PARTIAL + (row * FEATURES + feature[:, None]) * SPLITS + split[None, :],
                (feature[:, None] < FEATURES) & (split[None, :] < SPLITS),
                other=0,
            )
            acc += tl.sum(value, 1)
        tl.store(OUT + row * SO + feature, acc, feature < FEATURES)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_tiled_chunk_scan"),
    key=["CHUNK", "H", "P", "N", "G"],
    warmup=2,
    rep=5,
)
@triton.jit
def _tiled_chunk_scan(
    CB,
    X,
    DT,
    DACS,
    C,
    STATES,
    INITIAL,
    SEQ,
    CU,
    D,
    OUT,
    CHUNK: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    NC: tl.constexpr,
    XT: tl.constexpr,
    CT: tl.constexpr,
    OT: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    chunk = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)
    tiles_p = tl.cdiv(P, BLOCK_P)
    tile_t = tl.program_id(0) // tiles_p
    t = tile_t * BLOCK_T + tl.arange(0, BLOCK_T)
    p = (tl.program_id(0) % tiles_p) * BLOCK_P + tl.arange(0, BLOCK_P)
    begin = tl.load(CU + chunk).to(tl.int64)
    end = tl.load(CU + chunk + 1).to(tl.int64)
    if tile_t * BLOCK_T >= end - begin:
        return
    req = tl.load(SEQ + chunk).to(tl.int64)
    prev_req = tl.load(SEQ + chunk - 1, chunk > 0, other=-1)
    group = head // (H // G)
    acc = _previous_chunk_readout(
        C,
        STATES,
        INITIAL,
        t,
        p,
        chunk,
        head,
        req,
        prev_req,
        group,
        begin,
        end,
        H,
        P,
        N,
        CT,
        HAS_INITIAL,
        BLOCK_T,
        BLOCK_P,
        BLOCK_N,
    )
    am = tl.load(DACS + (head * NC + chunk) * CHUNK + t, t < CHUNK, other=0)
    acc *= fast_exp(am)[:, None]
    limit = tl.minimum((tile_t + 1) * BLOCK_T, end - begin)
    for start in range(tl.cdiv(limit, BLOCK_K)):
        k = start * BLOCK_K + tl.arange(0, BLOCK_K)
        ak = tl.load(DACS + (head * NC + chunk) * CHUNK + k, k < CHUNK, other=0)
        dt = tl.load(DT + (head * NC + chunk) * CHUNK + k, k < CHUNK, other=0)
        cb = tl.load(
            CB + ((chunk * G + group) * CHUNK + t[:, None]) * CHUNK + k[None, :],
            (t[:, None] < CHUNK) & (k[None, :] < CHUNK),
            other=0,
        )
        cb *= fast_exp(tl.minimum(am[:, None] - ak[None, :], 0.0)) * dt[None, :]
        cb = tl.where(t[:, None] >= k[None, :], cb, 0)
        xk = tl.load(
            X + (begin + k[:, None]) * XT + head * P + p[None, :],
            (k[:, None] < end - begin) & (p[None, :] < P),
            other=0,
        )
        acc = tl.dot(cb.to(xk.dtype), xk, acc)
    direct = tl.load(
        X + (begin + t[:, None]) * XT + head * P + p[None, :],
        (t[:, None] < end - begin) & (p[None, :] < P),
        other=0,
    ).to(tl.float32)
    acc += direct * tl.load(D + head).to(tl.float32)
    tl.store(
        OUT + (begin + t[:, None]) * OT + head * P + p[None, :],
        acc,
        (t[:, None] < end - begin) & (p[None, :] < P),
    )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_decode"),
    key=["H", "P", "N", "G", "BATCH", "SPLITS", "SR", "ROUNDS", "HW"],
    restore_value=["STATE"],
    warmup=2,
    rep=5,
)
@triton.jit
def _decode_rounded(
    XBC,
    DT,
    A,
    D,
    BIAS,
    STATE,
    SLOTS,
    CU,
    OUT,
    RNG,
    SR: tl.constexpr,
    ROUNDS: tl.constexpr,
    HW: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    BATCH: tl.constexpr,
    SX: tl.constexpr,
    SDT: tl.constexpr,
    SO: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    req = (tl.program_id(0) // SPLITS).to(tl.int64)
    split = tl.program_id(0) % SPLITS
    h = tl.program_id(1).to(tl.int64)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    slot = tl.load(SLOTS + req * SLOT_STRIDE).to(tl.int64)
    if slot <= 0 or begin == end:
        return
    p = tl.program_id(2).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P)
    n = split * BLOCK_N + tl.arange(0, BLOCK_N)
    g = h // (H // G)
    x = tl.load(XBC + begin * SX + h * P + p, p < P, other=0).to(tl.float32)
    b = tl.load(XBC + begin * SX + H * P + g * N + n, n < N, other=0).to(tl.float32)
    c = tl.load(XBC + begin * SX + H * P + G * N + g * N + n, n < N, other=0).to(
        tl.float32
    )
    delta = softplus(
        tl.load(DT + begin * SDT + h).to(tl.float32) + tl.load(BIAS + h).to(tl.float32)
    )
    decay = fast_exp(delta * tl.load(A + h).to(tl.float32))
    ptr = STATE + slot * CACHE_STRIDE + (h * P + p[:, None]) * N + n[None, :]
    mask = (p[:, None] < P) & (n[None, :] < N)
    s = tl.load(ptr, mask, other=0).to(tl.float32)
    s = s * decay + (delta * b)[None, :] * x[:, None]
    value = tl.sum(s * c[None, :], 1)
    if split == 0:
        value += x * tl.load(D + h).to(tl.float32)
    stored = (
        _round_fp16(
            s,
            RNG,
            _rounding_offsets(slot * CACHE_STRIDE, h * P + p, n, N),
            ROUNDS,
            HW,
        )
        if SR
        else s
    )
    tl.store(ptr, stored, mask)
    tl.store(OUT + begin * SO + (h * P + p) * SPLITS + split, value, p < P)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_decode"),
    key=[
        "H",
        "P",
        "N",
        "G",
        "BATCH",
        "MAX_QUERY",
        "APC",
        "SPEC",
        "SPLITS",
        "SR",
        "ROUNDS",
        "HW",
    ],
    restore_value=["STATE"],
    warmup=2,
    rep=5,
)
@triton.jit
def _decode_scan_rounded(
    XBC,
    DT,
    A,
    D,
    BIAS,
    STATE,
    TABLE,
    CU,
    ACCEPTED,
    INIT_IDX,
    LAST_IDX,
    PREV_IDX,
    OUT,
    RNG,
    SR: tl.constexpr,
    ROUNDS: tl.constexpr,
    HW: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    BATCH: tl.constexpr,
    MAX_QUERY: tl.constexpr,
    SX: tl.constexpr,
    SDT: tl.constexpr,
    SO: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    APC: tl.constexpr,
    SPEC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    req = (tl.program_id(0) // SPLITS).to(tl.int64)
    split = tl.program_id(0) % SPLITS
    h = tl.program_id(1).to(tl.int64)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    if begin == end:
        return
    srcbase = (
        tl.load(PREV_IDX + req)
        if APC and SPEC
        else (tl.load(INIT_IDX + req) if APC else 0)
    )
    dstbase = tl.load(LAST_IDX + req) if APC else 0
    accepted_idx = tl.maximum(tl.load(ACCEPTED + req) - 1, 0) if SPEC else 0
    slot = tl.load(TABLE + req * TS0 + (srcbase + accepted_idx) * TS1).to(tl.int64)
    p = tl.program_id(2).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P)
    n = split * BLOCK_N + tl.arange(0, BLOCK_N)
    g = h // (H // G)
    mask = (p[:, None] < P) & (n[None, :] < N)
    ptr = STATE + slot * CACHE_STRIDE + (h * P + p[:, None]) * N + n[None, :]
    state = tl.load(ptr, mask & (slot > 0), other=0).to(tl.float32)
    for step in range(end - begin):
        row = begin + step
        x = tl.load(XBC + row * SX + h * P + p, p < P, other=0).to(tl.float32)
        b = tl.load(XBC + row * SX + H * P + g * N + n, n < N, other=0).to(tl.float32)
        c = tl.load(XBC + row * SX + H * P + G * N + g * N + n, n < N, other=0).to(
            tl.float32
        )
        delta = softplus(
            tl.load(DT + row * SDT + h).to(tl.float32)
            + tl.load(BIAS + h).to(tl.float32)
        )
        state = (
            state * fast_exp(delta * tl.load(A + h).to(tl.float32))
            + (delta * b)[None, :] * x[:, None]
        )
        value = tl.sum(state * c[None, :], 1)
        if split == 0:
            value += x * tl.load(D + h).to(tl.float32)
        tl.store(OUT + row * SO + (h * P + p) * SPLITS + split, value, p < P)
        if SPEC:
            dst = tl.load(TABLE + req * TS0 + (dstbase + step) * TS1).to(tl.int64)
            target = STATE + dst * CACHE_STRIDE + (h * P + p[:, None]) * N + n[None, :]
            stored = (
                _round_fp16(
                    state,
                    RNG,
                    _rounding_offsets(dst * CACHE_STRIDE, h * P + p, n, N),
                    ROUNDS,
                    HW,
                )
                if SR
                else state
            )
            tl.store(target, stored, mask & (dst > 0) & (slot > 0))
    if not SPEC:
        dst = tl.load(TABLE + req * TS0 + dstbase * TS1).to(tl.int64)
        target = STATE + dst * CACHE_STRIDE + (h * P + p[:, None]) * N + n[None, :]
        stored = (
            _round_fp16(
                state,
                RNG,
                _rounding_offsets(dst * CACHE_STRIDE, h * P + p, n, N),
                ROUNDS,
                HW,
            )
            if SR
            else state
        )
        tl.store(target, stored, mask & (dst > 0) & (slot > 0))


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_decode"),
    key=["H", "P", "N", "G", "L", "WINDOW", "FI", "SPLITS", "SR", "ROUNDS", "HW"],
    restore_value=["STATE", "XC", "DTC", "BC"],
    warmup=2,
    rep=5,
)
@triton.jit
def _replay_scan_rounded(
    X,
    DT,
    A,
    D,
    BIAS,
    STATE,
    XC,
    DTC,
    BC,
    SLOTS,
    CU,
    POS,
    FLUSH,
    START,
    PREV,
    OUT,
    SCRATCH,
    RNG,
    SR: tl.constexpr,
    ROUNDS: tl.constexpr,
    HW: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    WINDOW: tl.constexpr,
    FI: tl.constexpr,
    SX: tl.constexpr,
    SDT: tl.constexpr,
    SO: tl.constexpr,
    SS: tl.constexpr,
    TS: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    XS2: tl.constexpr,
    DS0: tl.constexpr,
    DS1: tl.constexpr,
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    req = tl.program_id(0) // SPLITS
    split = tl.program_id(0) % SPLITS
    head = tl.program_id(1)
    slot = tl.load(SLOTS + req * TS).to(tl.int64)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    if slot <= 0 or begin == end:
        return
    pos = tl.load(PREV + slot) if FI else tl.load(POS + req)
    start = tl.load(START + slot) if FI else 0
    flush = pos + end - begin > WINDOW if FI else tl.load(FLUSH + req) != 0
    p = tl.program_id(2) * BLOCK_P + tl.arange(0, BLOCK_P)
    n = split * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (p[:, None] < P) & (n[None, :] < N)
    ptr = STATE + slot * SS + (head * P + p[:, None]) * N + n[None, :]
    initial = tl.load(ptr, mask, other=0).to(tl.float32)
    k = tl.arange(0, triton.next_power_of_2(L))
    ring = (start + k) % L
    history_dt = tl.load(DTC + slot * DS0 + head * DS1 + ring, k < pos, other=0).to(
        tl.float32
    )
    a = tl.load(A + head).to(tl.float32)
    total = tl.sum(history_dt, 0)
    prefix = tl.cumsum(history_dt, 0)
    weights = history_dt * tl.exp(a * (total - prefix))
    group = head // (H // G)
    if not FI:
        if not flush:
            row = begin
            delta = softplus(
                tl.load(DT + row * SDT + head).to(tl.float32)
                + tl.load(BIAS + head).to(tl.float32)
            )
            current_x = tl.load(X + row * SX + head * P + p, p < P, other=0)
            c = tl.load(
                X + row * SX + H * P + G * N + group * N + n, n < N, other=0
            ).to(tl.float32)
            value = tl.sum(initial * c[None, :], 1) * tl.exp(a * (total + delta))
            all_dt = tl.where(k == pos, delta, history_dt)
            all_total = tl.sum(all_dt, 0)
            scales = all_dt * tl.exp(a * (all_total - tl.cumsum(all_dt, 0)))
            if split == 0:
                history_x = tl.load(
                    XC + slot * XS0 + head * XS1 + k[None, :] * XS2 + p[:, None],
                    (p[:, None] < P) & (k[None, :] < pos),
                    other=0,
                )
                all_x = tl.where(k[None, :] == pos, current_x[:, None], history_x)
                bc = tl.load(
                    SCRATCH + req * QS0 + group * QS1 + k, (k <= pos) & (k < L), other=0
                )
                value += tl.sum(all_x.to(tl.float32) * (scales * bc)[None, :], 1)
                value += current_x.to(tl.float32) * tl.load(D + head).to(tl.float32)
                tl.store(XC + slot * XS0 + head * XS1 + pos * XS2 + p, current_x, p < P)
                if tl.program_id(2) == 0:
                    tl.store(DTC + slot * DS0 + head * DS1 + pos, delta)
            if head % (H // G) == 0 and tl.program_id(2) == 0:
                b = tl.load(X + row * SX + H * P + group * N + n, n < N, other=0)
                tl.store(BC + slot * BS0 + group * BS1 + pos * N + n, b, n < N)
            tl.store(OUT + row * SO + (head * P + p) * SPLITS + split, value, p < P)
            return
    historical = initial
    if FI:
        historical = initial * tl.exp(a * total)
        for j in range(pos):
            r = (start + j) % L
            weight = tl.sum(tl.where(k == j, weights, 0), 0)
            x = tl.load(XC + slot * XS0 + head * XS1 + r * XS2 + p, p < P, other=0).to(
                tl.float32
            )
            b = tl.load(BC + slot * BS0 + group * BS1 + r * N + n, n < N, other=0).to(
                tl.float32
            )
            scaled = b * weight
            if flush:
                scaled = scaled.to(X.dtype.element_ty).to(tl.float32)
            historical += x[:, None] * scaled[None, :]
        if flush:
            stored = (
                _round_fp16(
                    historical,
                    RNG,
                    _rounding_offsets(slot * SS, head * P + p, n, N),
                    ROUNDS,
                    HW,
                )
                if SR
                else historical
            )
            tl.store(ptr, stored, mask)
            # FlashInfer checkpoints the old accepted window before this query.
            historical = historical.to(STATE.dtype.element_ty).to(tl.float32)
    state = historical
    for row in range(begin, end):
        delta = softplus(
            tl.load(DT + row * SDT + head).to(tl.float32)
            + tl.load(BIAS + head).to(tl.float32)
        )
        x = tl.load(X + row * SX + head * P + p, p < P, other=0).to(tl.float32)
        b = tl.load(X + row * SX + H * P + group * N + n, n < N, other=0).to(tl.float32)
        c = tl.load(X + row * SX + H * P + G * N + group * N + n, n < N, other=0).to(
            tl.float32
        )
        if not FI and flush:
            # Match native flush's low-precision B-scaled matrix product.
            all_dt = tl.where(k == pos, delta, history_dt)
            all_total = tl.sum(all_dt, 0)
            all_prefix = tl.cumsum(all_dt, 0)
            all_weights = all_dt * tl.exp(a * (all_total - all_prefix))
            state = initial * tl.exp(a * all_total)
            for j in range(pos + 1):
                r = j % L
                w = tl.sum(tl.where(k == j, all_weights, 0), 0)
                xx = tl.load(
                    XC + slot * XS0 + head * XS1 + r * XS2 + p,
                    (p < P) & (j < pos),
                    other=0,
                ).to(tl.float32)
                bb = tl.load(
                    BC + slot * BS0 + group * BS1 + r * N + n,
                    (n < N) & (j < pos),
                    other=0,
                ).to(tl.float32)
                if j == pos:
                    xx, bb = x, b
                state += (
                    xx[:, None]
                    * (bb * w).to(X.dtype.element_ty).to(tl.float32)[None, :]
                )
            stored = (
                _round_fp16(
                    state,
                    RNG,
                    _rounding_offsets(slot * SS, head * P + p, n, N),
                    ROUNDS,
                    HW,
                )
                if SR
                else state
            )
            tl.store(ptr, stored, mask)
        else:
            state = state * tl.exp(a * delta) + x[:, None] * (delta * b)[None, :]
        value = tl.sum(state * c[None, :], 1)
        if split == 0:
            value += x * tl.load(D + head).to(tl.float32)
        tl.store(OUT + row * SO + (head * P + p) * SPLITS + split, value, p < P)


@libentry()
@libtuner(configs=runtime.get_tuned_config("mamba2_bmm_chunk_fwd"), key=["CHUNK", "N"])
@triton.jit
def _bounded_chunk_bmm(
    A,
    B,
    CU,
    OUT,
    CHUNK: tl.constexpr,
    GROUPS: tl.constexpr,
    N: tl.constexpr,
    NC: tl.constexpr,
    AT: tl.constexpr,
    AG: tl.constexpr,
    AN: tl.constexpr,
    BT: tl.constexpr,
    BG: tl.constexpr,
    BN: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    tm: tl.constexpr = tl.cdiv(CHUNK, BLOCK_SIZE_M)
    tn: tl.constexpr = tl.cdiv(CHUNK, BLOCK_SIZE_N)
    for tile in range(
        tl.program_id(0).to(tl.int64), NC * GROUPS * tm * tn, tl.num_programs(0)
    ):
        pair = tile // (tm * tn)
        group = pair % GROUPS
        chunk = pair // GROUPS
        m = (tile // tn % tm) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        n = (tile % tn) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        begin = tl.load(CU + chunk).to(tl.int64)
        length = tl.load(CU + chunk + 1) - begin
        acc = tl.full((BLOCK_SIZE_M, BLOCK_SIZE_N), 0, tl.float32)
        for start in range(tl.cdiv(N, BLOCK_SIZE_K)):
            k = start * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            x = tl.load(
                A + (begin + m[:, None]) * AT + group * AG + k[None, :] * AN,
                (m[:, None] < length) & (k[None, :] < N),
                other=0,
            )
            y = tl.load(
                B + (begin + n[None, :]) * BT + group * BG + k[:, None] * BN,
                (n[None, :] < length) & (k[:, None] < N),
                other=0,
            )
            acc += tl.dot(x, y)
        tl.store(
            OUT + (pair * CHUNK + m[:, None]) * CHUNK + n[None, :],
            acc,
            (m[:, None] < CHUNK) & (n[None, :] < CHUNK),
        )


def _bmm_chunk_fwd(a, b, chunk_size, cu_chunk_seqlens, causal=False, output_dtype=None):
    nc = cu_chunk_seqlens.numel() - 1
    _, groups, n = a.shape
    configs = runtime.get_tuned_config("mamba2_bmm_chunk_fwd")
    max_tiles = max(
        triton.cdiv(chunk_size, cfg.kwargs["BLOCK_SIZE_M"])
        * triton.cdiv(chunk_size, cfg.kwargs["BLOCK_SIZE_N"])
        for cfg in configs
    )
    if nc * groups * max_tiles <= _MAX_GRID:
        return _shared_bmm_chunk_fwd(
            a, b, chunk_size, cu_chunk_seqlens, causal, output_dtype
        )
    out = torch.empty(
        (nc, groups, chunk_size, chunk_size),
        device=a.device,
        dtype=output_dtype or a.dtype,
    )
    _bounded_chunk_bmm[(_MAX_GRID,)](
        a,
        b,
        cu_chunk_seqlens,
        out,
        chunk_size,
        groups,
        n,
        nc,
        *a.stride(),
        *b.stride(),
    )
    return out
