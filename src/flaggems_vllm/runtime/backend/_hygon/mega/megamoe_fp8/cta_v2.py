# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""BW1101 long-prefill CTA-specialized FP8 MegaMoE, with packed W1 K-fast."""
import triton
import triton.language as tl
from triton.experimental.tle.language.gpu import set_layout
from triton.experimental.tle.language.gpu.types import BlockEncoding
from triton.knobs import PipelineTransform
from triton.language.core import _unwrap_if_constexpr, builtin

from ._lowering import apply_pipeline, lowering_revision
from .primitives import _peer_bf16, _peer_i32, _rank_epoch_barrier, _w6_tile

_LOAD_A8 = tl.constexpr(BlockEncoding([1, 8], [16, 4], [1, 8], [0, 1]))
_LOAD_B8 = tl.constexpr(BlockEncoding([8, 1], [4, 16], [1, 8], [1, 0]))


@builtin
def _hcu_load_layout(value, layout, _semantic=None):
    """Compile-only experimental HCU lowering for the explicit load layout."""
    builder = _semantic.builder
    builder.ensure_ttg_layout_attrs(builder.options.num_warps, 64, 1)
    encoding = _unwrap_if_constexpr(layout).to_ir(builder)
    return tl.tensor(
        builder.create_tle_gpu_set_layout(value.handle, encoding), value.type
    )


@triton.jit
def _clock(pid):
    return tl.inline_asm_elementwise(
        "s_memtime $0\n\ts_waitcnt lgkmcnt(0)",
        constraints="=s,s",
        args=[pid],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_bits(ptr, expected, limit: tl.constexpr, POLL: tl.constexpr = False):
    if POLL:
        observed = tl.load(ptr, volatile=True, cache_modifier=".cg")
    else:
        observed = tl.atomic_add(ptr, 0, sem="acquire", scope="gpu")
    attempt = 0
    while (observed != expected) & (attempt < limit):
        if POLL:
            observed = tl.load(ptr, volatile=True, cache_modifier=".cg")
        else:
            observed = tl.atomic_add(ptr, 0, sem="acquire", scope="gpu")
        attempt += 1
    if POLL:
        observed = tl.atomic_add(ptr, 0, sem="acquire", scope="gpu")
    tl.debug_barrier()
    return observed == expected


@triton.jit
def _ll_sense_grid(
    done,
    released,
    status,
    ev,
    phase: tl.constexpr,
    ncta: tl.constexpr,
    padded: tl.constexpr,
    limit: tl.constexpr,
):
    # All-waves arrival; exactly one scalar atomic increment for each physical CTA.
    tl.static_assert(ncta <= 64 and phase < 8)
    word = done + 8 * 64 + phase
    tl.debug_barrier()
    previous = tl.atomic_add(word, 1, sem="acq_rel", scope="gpu").to(tl.uint32)
    ok = True
    if (previous & 65535) == ncta - 1:
        tl.atomic_add(word, 65536 - ncta, sem="acq_rel", scope="gpu")
    else:
        generation = previous >> 16
        read = tl.atomic_add(word, 0, sem="acquire", scope="gpu").to(tl.uint32)
        spin = 0
        while ((read >> 16) == generation) & (spin < limit):
            tl.inline_asm_elementwise(
                "s_sleep 1",
                constraints="=s,s,~{memory}",
                args=[ev],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
            read = tl.atomic_add(word, 0, sem="acquire", scope="gpu").to(tl.uint32)
            spin += 1
        ok = (read >> 16) != generation
        if not ok:
            tl.atomic_xchg(status, 44, sem="release", scope="sys")
    tl.debug_barrier()
    return ok


@triton.jit
def _tile_ready(
    ptr,
    expected,
    limit: tl.constexpr,
    POLL: tl.constexpr,
    SHARED: tl.constexpr,
    GENERATION: tl.constexpr = False,
):
    if SHARED:
        want = (tl.full((), 0, tl.int32) + expected).to(tl.int32)
        if GENERATION:
            return (
                tl.inline_asm_elementwise(
                    ";V2_RING_GENERATION",
                    constraints="=s,s,s,s,~{memory}",
                    args=[ptr.to(tl.uint64), want, tl.full((), limit, tl.int32)],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
                != 0
            )
        return (
            tl.inline_asm_elementwise(
                ";V2_TILE_READY",
                constraints="=s,s,s,s,~{memory}",
                args=[ptr.to(tl.uint64), want, tl.full((), limit, tl.int32)],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
            != 0
        )
    else:
        return _wait_bits(ptr, expected, limit, POLL)


@triton.jit
def _expert_block(block, ends, E: tl.constexpr, EPAD: tl.constexpr):
    experts = tl.arange(0, EPAD)
    upper = tl.load(ends + experts + 1, experts < E, 2147483647)
    return tl.sum((upper <= block).to(tl.int32), 0)


@triton.jit
def _fragment_b(
    weight,
    expert,
    k64,
    nb,
    N: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    MODE: tl.constexpr = 1,
    STRIPE: tl.constexpr = 1,
):
    # Storage order within one wave tile: K/8 group, N lane, eight FP8 values.
    stripe: tl.constexpr = K // 64 if STRIPE == 0 else STRIPE
    base = (
        expert.to(tl.int64) * K * N
        + (k64 // stripe) * (stripe * N * 64)
        + nb * (WIDTH * 64 * stripe)
        + (k64 % stripe) * (WIDTH * 64)
    )
    flat = tl.load(weight + base + tl.arange(0, WIDTH * 64))
    if MODE == 2:
        return (
            flat.reshape(WIDTH // 16, 4, 16, 2, 8)
            .permute(3, 1, 4, 0, 2)
            .reshape(64, WIDTH)
        )
    else:
        return (
            flat.reshape(WIDTH // 16, 8, 16, 8).permute(1, 3, 0, 2).reshape(64, WIDTH)
        )


@triton.jit
def _fragment_panel(
    weight,
    expert,
    k64,
    nb,
    N: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    DEPTH: tl.constexpr,
):
    lane = tl.arange(0, DEPTH * WIDTH)
    base = (expert.to(tl.int64) * (K // 64) + k64) * (N * 64) + nb * (WIDTH * 64)
    offset = (lane // (64 * WIDTH)) * (N * 64) + lane % (64 * WIDTH)
    raw = tl.load(weight + base + offset)
    return (
        raw.reshape(DEPTH // 64, WIDTH // 16, 8, 16, 8)
        .permute(0, 2, 4, 1, 3)
        .reshape(DEPTH, WIDTH)
    )


@triton.jit
def _direct_b(
    weight,
    expert,
    k64,
    nb,
    N: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    DEPTH: tl.constexpr,
    MODE: tl.constexpr,
):
    k = tl.arange(0, DEPTH)[:, None]
    n = tl.arange(0, WIDTH)[None, :]
    base = (expert.to(tl.int64) * (K // 64) + k64) * N * 64 + nb * (WIDTH * 64)
    address = (
        (k // 64) * (N * 64)
        + (n // 16) * 1024
        + ((k % 64) // 8) * 128
        + (n % 16) * 8
        + k % 8
    )
    if MODE == 2:
        address = set_layout(address, _LOAD_B8)
        return set_layout(tl.load(weight + base + address), _LOAD_B8)
    elif MODE == 3:
        address = _hcu_load_layout(address, _LOAD_B8)
        return _hcu_load_layout(tl.load(weight + base + address), _LOAD_B8)
    else:
        return tl.load(weight + base + address)


@triton.jit
def _direct_a(
    a,
    block,
    k64,
    H: tl.constexpr,
    M: tl.constexpr,
    DEPTH: tl.constexpr,
    MODE: tl.constexpr,
):
    m = tl.arange(0, M)[:, None]
    k = tl.arange(0, DEPTH)[None, :]
    address = (
        (k // 64) * M * 64
        + (m // 16) * 1024
        + ((k % 64) // 8) * 128
        + (m % 16) * 8
        + k % 8
    )
    if MODE == 2:
        address = set_layout(address, _LOAD_A8)
        return set_layout(
            tl.load(a + (block.to(tl.int64) * H + k64 * 64) * M + address), _LOAD_A8
        )
    elif MODE == 3:
        address = _hcu_load_layout(address, _LOAD_A8)
        return _hcu_load_layout(
            tl.load(a + (block.to(tl.int64) * H + k64 * 64) * M + address), _LOAD_A8
        )
    else:
        return tl.load(a + (block.to(tl.int64) * H + k64 * 64) * M + address)


@triton.jit
def _l1_panels(
    a,
    w,
    expert,
    block,
    nb,
    step,
    H: tl.constexpr,
    I: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    k64 = step * (K // 64)
    raw = tl.load(a + (block.to(tl.int64) * H + k64 * 64) * M + tl.arange(0, M * K))
    av = raw.reshape(K // 64, M // 16, 8, 16, 8).permute(1, 3, 0, 2, 4).reshape(M, K)
    bv = _fragment_panel(w, expert, k64, nb, 2 * I, H, 2 * N, K)
    return av, bv


@triton.jit
def _l1_pipelined(
    a,
    scale,
    w,
    ws,
    q2,
    sf2,
    expert,
    rows,
    live,
    nb,
    block,
    H: tl.constexpr,
    I: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    CLAMP: tl.constexpr,
):
    av, bv = _l1_panels(a, w, expert, block, nb, 0, H, I, M, N, K)
    acc = tl.full((M, 2 * N), 0, tl.float32)
    for step in tl.range(1, H // K):
        future_a, future_b = _l1_panels(a, w, expert, block, nb, step, H, I, M, N, K)
        acc = tl.dot(av, bv, acc=acc)
        av, bv = future_a, future_b
    acc = tl.dot(av, bv, acc=acc)
    _finish_l1(acc, scale, ws, q2, sf2, expert, rows, live, nb, I, M, N, CLAMP)


@triton.jit
def _cohort_scale384(value, nb, M: tl.constexpr):
    m = tl.arange(0, M)
    group = nb % 3
    partial = tl.max(tl.abs(value), 1)
    ofs = 49232 + (group * 128 + m) * 4
    tl.inline_asm_elementwise(
        "ds_wrxchg_rtn_b32 $0, $1, $2\n\ts_waitcnt lgkmcnt(0)",
        constraints="=&v,v,v,~{memory}",
        args=[ofs, partial],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.inline_asm_elementwise(
        "s_nop 0 ;PUBLIC_SCALE_JOIN",
        constraints="=s,s,~{memory}",
        args=[group],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    lane_ofs = 49232 + m * 4
    max0, max1, max2 = tl.inline_asm_elementwise(
        "ds_read_b32 $0, $3\n\tds_read_b32 $1, $3 offset:512\n\tds_read_b32 $2, $3 offset:1024\n\ts_waitcnt lgkmcnt(0)",
        constraints="=&v,=&v,=&v,v,~{memory}",
        args=[lane_ofs],
        dtype=(tl.float32, tl.float32, tl.float32),
        is_pure=False,
        pack=1,
    )
    shared_amax = tl.maximum(max0, tl.maximum(max1, max2))
    tl.inline_asm_elementwise(
        "s_nop 0 ;PUBLIC_SCALE_JOIN",
        constraints="=s,s,~{memory}",
        args=[group],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    return shared_amax


@triton.jit
def _finish_l1(
    acc,
    scale,
    ws,
    q2,
    sf2,
    expert,
    rows,
    live,
    nb,
    I: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    CLAMP: tl.constexpr,
    block=0,
    Q2_TILE: tl.constexpr = False,
    HALF: tl.constexpr = False,
    STORAGE_M: tl.constexpr = 0,
    PUBLIC: tl.constexpr = False,
):
    n = nb * N + tl.arange(0, N)
    if HALF:
        g, u = tl.split(acc.reshape(M, 2, N).permute(0, 2, 1))
    else:
        g, u = tl.split(
            acc.reshape(M, N // 8, 2, 8).permute(0, 1, 3, 2).reshape(M, N, 2)
        )
    ix = expert * (2 * I) + n // 8 * 16 + n % 8
    sx = tl.load(scale + rows, live, 0.0)
    g = tl.minimum(g * sx[:, None] * tl.load(ws + ix)[None, :], CLAMP)
    u = tl.maximum(
        -CLAMP, tl.minimum(u * sx[:, None] * tl.load(ws + ix + 8)[None, :], CLAMP)
    )
    grouped = (g * tl.sigmoid(g) * u).reshape(M, N // 128, 128)
    if PUBLIC:
        tl.static_assert(N == 128)
        # Preserve the original FP32 value for the peak, and its BF16 copy for quantization.
        # The packed word is an opaque register operand across the CTA's scale exchange.
        bits = grouped.to(tl.bfloat16).to(tl.uint16, bitcast=True).reshape(M, N // 2, 2)
        lower, upper = tl.split(bits)
        pair = lower.to(tl.uint32) | (upper.to(tl.uint32) << 16)
        saved = tl.inline_asm_elementwise(
            "v_mov_b32 $0, $1 ;V2_SAVED_BF16_PAIR",
            constraints="=v,v,~{memory}",
            args=[pair],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )
        shared = _cohort_scale384(grouped.reshape(M, N), nb, M)
        peak = tl.maximum(shared, 1.0e-4).reshape(M, 1)
        sf = tl.div_rn(peak, 448.0)
        inverse = tl.div_rn(448.0, peak)
        rounded = tl.interleave(saved.to(tl.uint16), (saved >> 16).to(tl.uint16)).to(
            tl.bfloat16, bitcast=True
        )
        normalized = (
            rounded.reshape(M, N // 128, 128).to(tl.float32) * inverse[:, :, None]
        )
    else:
        sf = tl.maximum(tl.max(tl.abs(grouped), 2), 1.0e-4) / 448.0
        normalized = grouped / sf[:, :, None]
    val = (
        tl.maximum(-448.0, tl.minimum(448.0, normalized))
        .to(tl.float8e4nv)
        .reshape(M, N)
    )
    if Q2_TILE:
        packed = (
            val.reshape(M // 16, 16, N // 64, 2, 4, 8)
            .permute(2, 0, 4, 1, 3, 5)
            .reshape(M * N)
        )
        stride: tl.constexpr = STORAGE_M if STORAGE_M else M
        panel = (block.to(tl.int64) * I + nb * N) * stride
        ix = tl.arange(0, M * N)
        physical = (ix // (M * 64)) * (stride * 64) + ix % (M * 64)
        tl.store(q2 + panel + physical, packed)
    else:
        tl.store(q2 + rows.to(tl.int64)[:, None] * I + n[None, :], val, live[:, None])
    group = nb * (N // 128) + tl.arange(0, N // 128)
    scale_stride: tl.constexpr = STORAGE_M if STORAGE_M else M
    target = (
        block.to(tl.int64) * (I // 128) + group[None, :]
    ) * scale_stride + tl.arange(0, M)[:, None]
    tl.store(sf2 + target, sf, live[:, None])


@triton.jit
def _expert_wave_tile(
    a,
    b,
    sx,
    sw,
    q2,
    sf2,
    expert,
    block,
    slot,
    nt,
    first,
    valid,
    rowoff,
    storage: tl.constexpr,
    h: tl.constexpr,
):
    tag: tl.constexpr = (
        "s_nop 0 ;EXPERT_WAVE_M16"
        if h == 16
        else (
            "s_nop 0 ;EXPERT_WAVE_M32"
            if h == 32
            else (
                "s_nop 0 ;EXPERT_WAVE_M64" if h == 64 else "s_nop 0 ;EXPERT_WAVE_M128"
            )
        )
    )
    tl.inline_asm_elementwise(
        tag,
        constraints="=s,s,s,s,s,s,s,s,s,s,s,s,s,s,s,~{memory}",
        args=[
            a.to(tl.int64),
            b.to(tl.int64),
            sx.to(tl.int64),
            sw.to(tl.int64),
            q2.to(tl.int64),
            sf2.to(tl.int64),
            expert,
            block,
            slot,
            nt,
            first,
            valid,
            rowoff,
            storage,
        ],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _l1_three(
    a,
    scale,
    w,
    ws,
    q2,
    sf2,
    expert,
    rows,
    live,
    nb,
    block,
    slot_block,
    H: tl.constexpr,
    I: tl.constexpr,
    M: tl.constexpr,
    CLAMP: tl.constexpr,
    Q2_TILE: tl.constexpr,
    HALF: tl.constexpr,
    STRIPE: tl.constexpr,
):
    # A 768-column gate/up tile comprises three 256-column MMAC accumulators.
    x = tl.full((M, 256), 0, tl.float32)
    y = tl.full((M, 256), 0, tl.float32)
    z = tl.full((M, 256), 0, tl.float32)
    for k in tl.range(0, H // 64):
        raw = tl.load(
            a + (slot_block.to(tl.int64) * H + k * 64) * M + tl.arange(0, M * 64)
        )
        av = raw.reshape(M // 16, 8, 16, 8).permute(0, 2, 1, 3).reshape(M, 64)
        x = tl.dot(
            av, _fragment_b(w, expert, k, nb * 3, 2 * I, H, 256, 1, STRIPE), acc=x
        )
        y = tl.dot(
            av, _fragment_b(w, expert, k, nb * 3 + 1, 2 * I, H, 256, 1, STRIPE), acc=y
        )
        z = tl.dot(
            av, _fragment_b(w, expert, k, nb * 3 + 2, 2 * I, H, 256, 1, STRIPE), acc=z
        )
    _finish_l1(
        x,
        scale,
        ws,
        q2,
        sf2,
        expert,
        rows,
        live,
        nb * 3,
        I,
        M,
        128,
        CLAMP,
        block,
        Q2_TILE,
        HALF,
    )
    _finish_l1(
        y,
        scale,
        ws,
        q2,
        sf2,
        expert,
        rows,
        live,
        nb * 3 + 1,
        I,
        M,
        128,
        CLAMP,
        block,
        Q2_TILE,
        HALF,
    )
    _finish_l1(
        z,
        scale,
        ws,
        q2,
        sf2,
        expert,
        rows,
        live,
        nb * 3 + 2,
        I,
        M,
        128,
        CLAMP,
        block,
        Q2_TILE,
        HALF,
    )


@triton.jit
def _l1(
    a,
    scale,
    w,
    ws,
    q2,
    sf2,
    expert,
    rows,
    live,
    nb,
    block,
    slot_block,
    H: tl.constexpr,
    I: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    CLAMP: tl.constexpr,
    TILE_A: tl.constexpr,
    FRAGMENT: tl.constexpr,
    DEPTH: tl.constexpr,
    DIRECT: tl.constexpr,
    Q2_TILE: tl.constexpr,
    STRIPE: tl.constexpr,
    UNROLL: tl.constexpr,
    HALF: tl.constexpr,
    STORAGE_M: tl.constexpr = 0,
    PUBLIC: tl.constexpr = False,
):
    stride: tl.constexpr = STORAGE_M if STORAGE_M else M
    ki = tl.arange(0, 64)
    bc = tl.arange(0, 2 * N)
    acc = tl.full((M, 2 * N), 0, tl.float32)
    for step in tl.range(0, H // DEPTH, loop_unroll_factor=UNROLL):
        k = step * (DEPTH // 64)
        if DIRECT and DIRECT != 4:
            av = _direct_a(a, slot_block, k, H, M, DEPTH, DIRECT)
        elif FRAGMENT and DEPTH > 64:
            base = (slot_block.to(tl.int64) * H + k * 64) * stride
            raw = tl.load(a + base + tl.arange(0, M * DEPTH))
            av = (
                raw.reshape(DEPTH // 64, M // 16, 8, 16, 8)
                .permute(1, 3, 0, 2, 4)
                .reshape(M, DEPTH)
            )
        elif FRAGMENT:
            # Dispatch fills inactive rows in the final block with zeros.
            base = (slot_block.to(tl.int64) * H + k * 64) * stride
            raw = tl.load(a + base + tl.arange(0, M * 64))
            if FRAGMENT == 2:
                av = (
                    raw.reshape(M // 16, 4, 16, 2, 8)
                    .permute(0, 2, 3, 1, 4)
                    .reshape(M, 64)
                )
            else:
                av = raw.reshape(M // 16, 8, 16, 8).permute(0, 2, 1, 3).reshape(M, 64)
        elif TILE_A:
            arow = (slot_block.to(tl.int64) * H + k * 64) * M + tl.arange(0, M) * 64
            av = tl.load(a + arow[:, None] + ki[None, :], live[:, None], 0.0)
        else:
            arow = rows.to(tl.int64) * H + k * 64
            av = tl.load(a + arow[:, None] + ki[None, :], live[:, None], 0.0)
        if DIRECT:
            bv = _direct_b(w, expert, k, nb, 2 * I, H, 2 * N, DEPTH, DIRECT)
        elif FRAGMENT and DEPTH > 64:
            bv = _fragment_panel(w, expert, k, nb, 2 * I, H, 2 * N, DEPTH)
        elif FRAGMENT:
            bv = _fragment_b(w, expert, k, nb, 2 * I, H, 2 * N, FRAGMENT, STRIPE)
        else:
            offset = (
                (expert.to(tl.int64) * (H // 64) + k) * (I // 128) + nb * (N // 128)
            ) * (64 * 256)
            bv = tl.load(w + offset + ki[:, None] + bc[None, :] * 64)
        acc = tl.dot(av, bv, acc=acc)
    _finish_l1(
        acc,
        scale,
        ws,
        q2,
        sf2,
        expert,
        rows,
        live,
        nb,
        I,
        M,
        N,
        CLAMP,
        block,
        Q2_TILE,
        HALF,
        STORAGE_M,
        PUBLIC,
    )


@triton.jit
def _operand_a64(
    data, block, k, channels: tl.constexpr, M: tl.constexpr, mode: tl.constexpr
):
    start = (block.to(tl.int64) * channels + k * 64) * M
    av_raw = tl.load(data + start + tl.arange(0, M * 64))
    if mode == 2:
        return (
            av_raw.reshape(M // 16, 4, 16, 2, 8).permute(0, 2, 3, 1, 4).reshape(M, 64)
        )
    return av_raw.reshape(M // 16, 8, 16, 8).permute(0, 2, 1, 3).reshape(M, 64)


@triton.jit
def _l1_register_pipeline(
    a,
    scale,
    w,
    ws,
    q2,
    sf2,
    expert,
    rows,
    live,
    nb,
    block,
    slot_block,
    H: tl.constexpr,
    I: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    clamp: tl.constexpr,
    mode: tl.constexpr,
    stripe: tl.constexpr,
    half: tl.constexpr,
):
    av = _operand_a64(a, slot_block, 0, H, M, mode)
    bv = _fragment_b(w, expert, 0, nb, 2 * I, H, 2 * N, mode, stripe)
    acc = tl.full((M, 2 * N), 0, tl.float32)
    for k in tl.range(1, H // 64):
        av_next = _operand_a64(a, slot_block, k, H, M, mode)
        bv_next = _fragment_b(w, expert, k, nb, 2 * I, H, 2 * N, mode, stripe)
        acc = tl.dot(av, bv, acc=acc)
        av, bv = av_next, bv_next
    acc = tl.dot(av, bv, acc=acc)
    _finish_l1(
        acc,
        scale,
        ws,
        q2,
        sf2,
        expert,
        rows,
        live,
        nb,
        I,
        M,
        N,
        clamp,
        block,
        True,
        half,
    )


@triton.jit
def _l2_register_acc(
    q2,
    sf2,
    w,
    expert,
    rows,
    live,
    nb,
    block,
    H: tl.constexpr,
    I: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    mode: tl.constexpr,
    stripe: tl.constexpr,
):
    av = _operand_a64(q2, block, 0, I, M, 1)
    bv = _fragment_b(w, expert, 0, nb, H, I, N, mode, stripe)
    acc = tl.full((M, N), 0, tl.float32)
    for group in tl.range(0, I // 128 - 1):
        odd = group * 2 + 1
        av_odd = _operand_a64(q2, block, odd, I, M, 1)
        bv_odd = _fragment_b(w, expert, odd, nb, H, I, N, mode, stripe)
        part = tl.dot(av, bv)
        av = _operand_a64(q2, block, odd + 1, I, M, 1)
        bv = _fragment_b(w, expert, odd + 1, nb, H, I, N, mode, stripe)
        part = tl.dot(av_odd, bv_odd, acc=part)
        sf = tl.load(sf2 + rows * (I // 128) + group, live, 0.0)
        acc += part * sf[:, None]
    av_last = _operand_a64(q2, block, I // 64 - 1, I, M, 1)
    bv_last = _fragment_b(w, expert, I // 64 - 1, nb, H, I, N, mode, stripe)
    part = tl.dot(av, bv)
    part = tl.dot(av_last, bv_last, acc=part)
    sf = tl.load(sf2 + rows * (I // 128) + I // 128 - 1, live, 0.0)
    return acc + part * sf[:, None]


@triton.jit
def _prepare_l2_ratios(
    sf2, block, valid, cohort, M: tl.constexpr, intermediate: tl.constexpr
):
    # baf3 HT: i=threadIdx.x covers [row, six groups] in row-major order.
    tl.static_assert(intermediate == 2304 and (M == 64 or M == 128))
    index = cohort * 256 + tl.arange(0, 256)
    group = index % 6
    row = index // 6
    in_table = index < 6 * M
    live = in_table & (row < valid)
    base = sf2 + block.to(tl.int64) * (intermediate // 128) * M + row
    current = tl.load(base + group * 3 * M, live, 1.0)
    previous_group = tl.where(group == 0, 5, group - 1)
    previous = tl.load(base + previous_group * 3 * M, live, 1.0)
    value = tl.where(group == 0, previous, previous / current)
    # One harmless padding word handles inactive lanes of the M64 family.
    address = 51024 + tl.minimum(index, 6 * M) * 4
    tl.inline_asm_elementwise(
        "ds_write_b32 $1, $2",
        constraints="=v,v,v,~{memory}",
        args=[address, value],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )
    tl.inline_asm_elementwise(
        "s_waitcnt lgkmcnt(0) ;V2_RATIO_HANDOFF",
        constraints="=s,s,~{memory}",
        args=[block],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _read_l2_ratios(group, M: tl.constexpr):
    addr = 51024 + (tl.arange(0, M) * 6 + group) * 4
    return tl.inline_asm_elementwise(
        "ds_read_b32 $0, $1\n\ts_waitcnt lgkmcnt(0)",
        constraints="=&v,v,~{memory}",
        args=[addr],
        dtype=tl.float32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _l2(
    q2,
    sf2,
    w,
    ws,
    gids,
    partials,
    expert,
    rows,
    live,
    nb,
    block,
    H: tl.constexpr,
    I: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    TOP: tl.constexpr,
    PACK: tl.constexpr,
    FRAGMENT: tl.constexpr,
    DEPTH: tl.constexpr,
    DIRECT: tl.constexpr,
    Q2_TILE: tl.constexpr,
    STRIPE: tl.constexpr,
    UNROLL: tl.constexpr,
    LOOK: tl.constexpr = False,
    STORAGE_M: tl.constexpr = 0,
    PUBLIC: tl.constexpr = False,
    limit_world: tl.constexpr = 0,
    peer_status=None,
    SCATTER_W12: tl.constexpr = False,
):
    stride: tl.constexpr = STORAGE_M if STORAGE_M else M
    ki = tl.arange(0, 64)
    n = nb * N + tl.arange(0, N)
    if PUBLIC:
        tl.static_assert(Q2_TILE and FRAGMENT == 1 and STRIPE == 1 and DEPTH == 64)
        acc = tl.full((M, N), 0, tl.float32)
        for group in tl.range(0, I // 384):
            if group > 0:
                ratio = _read_l2_ratios(group, M)
                acc = acc * ratio[:, None]
            for half in tl.range(0, 6, loop_unroll_factor=1):
                k = group * 6 + half
                raw = tl.load(
                    q2
                    + (block.to(tl.int64) * I + k * 64) * stride
                    + tl.arange(0, M * 64)
                )
                av = raw.reshape(M // 16, 8, 16, 8).permute(0, 2, 1, 3).reshape(M, 64)
                bv = _fragment_b(w, expert, k, nb, H, I, N, FRAGMENT, STRIPE)
                acc = tl.dot(av, bv, acc=acc)
        acc = acc * _read_l2_ratios(0, M)[:, None]
    elif LOOK:
        acc = _l2_register_acc(
            q2, sf2, w, expert, rows, live, nb, block, H, I, M, N, FRAGMENT, STRIPE
        )
    elif M <= 32 and Q2_TILE and FRAGMENT == 1 and DEPTH == 64 and not DIRECT:
        acc = tl.full((M, N), 0, tl.float32)
        scale_ptr = sf2 + block.to(tl.int64) * (I // 128) * stride + tl.arange(0, M)
        for pair in tl.range(0, I // 256):
            scale0 = tl.load(scale_ptr + (pair * 2) * stride, live, 0.0)
            scale1 = tl.load(scale_ptr + (pair * 2 + 1) * stride, live, 0.0)
            k0 = pair * 4 + 0
            raw0 = tl.load(
                q2 + (block.to(tl.int64) * I + k0 * 64) * stride + tl.arange(0, M * 64)
            )
            av0 = raw0.reshape(M // 16, 8, 16, 8).permute(0, 2, 1, 3).reshape(M, 64)
            bv0 = _fragment_b(w, expert, k0, nb, H, I, N, FRAGMENT, STRIPE)
            k1 = pair * 4 + 1
            raw1 = tl.load(
                q2 + (block.to(tl.int64) * I + k1 * 64) * stride + tl.arange(0, M * 64)
            )
            av1 = raw1.reshape(M // 16, 8, 16, 8).permute(0, 2, 1, 3).reshape(M, 64)
            bv1 = _fragment_b(w, expert, k1, nb, H, I, N, FRAGMENT, STRIPE)
            k2 = pair * 4 + 2
            raw2 = tl.load(
                q2 + (block.to(tl.int64) * I + k2 * 64) * stride + tl.arange(0, M * 64)
            )
            av2 = raw2.reshape(M // 16, 8, 16, 8).permute(0, 2, 1, 3).reshape(M, 64)
            bv2 = _fragment_b(w, expert, k2, nb, H, I, N, FRAGMENT, STRIPE)
            k3 = pair * 4 + 3
            raw3 = tl.load(
                q2 + (block.to(tl.int64) * I + k3 * 64) * stride + tl.arange(0, M * 64)
            )
            av3 = raw3.reshape(M // 16, 8, 16, 8).permute(0, 2, 1, 3).reshape(M, 64)
            bv3 = _fragment_b(w, expert, k3, nb, H, I, N, FRAGMENT, STRIPE)
            part0 = tl.dot(av0, bv0)
            part0 = tl.dot(av1, bv1, acc=part0)
            part1 = tl.dot(av2, bv2)
            part1 = tl.dot(av3, bv3, acc=part1)
            acc += part0 * scale0[:, None]
            acc += part1 * scale1[:, None]
    else:
        acc = tl.full((M, N), 0, tl.float32)
        first_scale = sf2 + block.to(tl.int64) * (I // 128) * stride + tl.arange(0, M)
        scale = tl.load(first_scale, live, 0.0)
        for group in tl.range(0, I // 128, loop_unroll_factor=UNROLL):
            upcoming = tl.load(
                first_scale + (group + 1) * stride, live & (group + 1 < I // 128), 0.0
            )
            part = tl.full((M, N), 0, tl.float32)
            if FRAGMENT and DEPTH >= 128:
                start = group * 128
                if Q2_TILE:
                    raw2 = tl.load(
                        q2
                        + (block.to(tl.int64) * I + start) * stride
                        + tl.arange(0, M * 128)
                    )
                    av = (
                        raw2.reshape(2, M // 16, 8, 16, 8)
                        .permute(1, 3, 0, 2, 4)
                        .reshape(M, 128)
                    )
                else:
                    av = tl.load(
                        q2
                        + rows.to(tl.int64)[:, None] * I
                        + start
                        + tl.arange(0, 128)[None, :],
                        live[:, None],
                        0.0,
                    )
                if DIRECT:
                    bv = _direct_b(w, expert, start // 64, nb, H, I, N, 128, DIRECT)
                else:
                    bv = _fragment_panel(w, expert, start // 64, nb, H, I, N, 128)
                part = tl.dot(av, bv, acc=part)
            else:
                for half in tl.static_range(2):
                    start = group * 128 + half * 64
                    if Q2_TILE:
                        raw2 = tl.load(
                            q2
                            + (block.to(tl.int64) * I + start) * stride
                            + tl.arange(0, M * 64)
                        )
                        av = (
                            raw2.reshape(M // 16, 8, 16, 8)
                            .permute(0, 2, 1, 3)
                            .reshape(M, 64)
                        )
                    else:
                        av = tl.load(
                            q2 + rows.to(tl.int64)[:, None] * I + start + ki[None, :],
                            live[:, None],
                            0.0,
                        )
                    if DIRECT:
                        bv = _direct_b(w, expert, start // 64, nb, H, I, N, 64, DIRECT)
                    elif FRAGMENT:
                        bv = _fragment_b(
                            w, expert, start // 64, nb, H, I, N, FRAGMENT, STRIPE
                        )
                    else:
                        bv = _w6_tile(w, expert, start, nb, N, I, H)
                    part = tl.dot(av, bv, acc=part)
            acc += part * scale[:, None]
            scale = upcoming
    result = (acc * tl.load(ws + expert * H + n)[None, :]).to(tl.bfloat16)
    gid = tl.load(gids + rows, live, 0)
    if limit_world:
        valid_gid = (gid >= 0) & (gid < limit_world * T * TOP)
        if tl.sum((live & ~valid_gid).to(tl.int32), 0) > 0:
            tl.atomic_xchg(peer_status, 31, sem="release", scope="sys")
        gid = tl.where(valid_gid, gid, 0)
        live = live & valid_gid
    dst = _peer_bf16(partials, gid // (T * TOP))
    if PACK:
        lo, hi = tl.split(result.to(tl.uint16, bitcast=True).reshape(M, N // 2, 2))
        words = lo.to(tl.uint32) | (hi.to(tl.uint32) << 16)
        low, high = tl.split(words.reshape(M, N // 4, 2))
        quad = low.to(tl.uint64) | (high.to(tl.uint64) << 32)
        dest = dst.to(tl.pointer_type(tl.uint64))
        col = nb * (N // 4) + tl.arange(0, N // 4)
        if SCATTER_W12:
            tl.static_assert(M == 16 and N == 256)
            output = (
                dest[:, None]
                + (gid % (T * TOP)).to(tl.int64)[:, None] * (H // 4)
                + col[None, :]
            )
            address = (
                32768 + (tl.arange(0, M)[:, None] * 64 + tl.arange(0, 64)[None, :]) * 16
            )
            # An explicit descriptor on this tile avoids mutable peer pointers in the wave loop.
            remote = tl.where(live[:, None], output.to(tl.uint64), 0)
            tl.inline_asm_elementwise(
                "ds_write_b64 $1, $2\n\tds_write_b64 $1, $3 offset:8",
                constraints="=v,v,v,v,~{memory}",
                args=[address, quad, remote],
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )
            tl.inline_asm_elementwise(
                "s_waitcnt lgkmcnt(0) ;V2_SCATTER_BEGIN",
                constraints="=s,s,~{memory}",
                args=[nb],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
            tl.debug_barrier()
            tl.inline_asm_elementwise(
                "s_nop 0 ;V2_CALL_WAVE_SCATTER",
                constraints="=s,s,~{memory}",
                args=[nb],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
            tl.debug_barrier()
        else:
            tl.store(
                dest[:, None]
                + (gid % (T * TOP)).to(tl.int64)[:, None] * (H // 4)
                + col[None, :],
                quad,
                live[:, None],
            )
    else:
        tl.store(
            dst[:, None] + (gid % (T * TOP)).to(tl.int64)[:, None] * H + n[None, :],
            result,
            live[:, None],
        )


@triton.jit
def _publish_epoch(released, epoch, proposed):
    """Publish one immutable success/abort decision for an epoch."""

    observed = tl.atomic_add(
        released,
        0,
        sem="acquire",
        scope="sys",
    )
    if tl.abs(observed) < epoch:
        previous = tl.atomic_cas(
            released,
            observed,
            proposed,
            sem="acq_rel",
            scope="sys",
        )
        observed = tl.where(previous == observed, proposed, previous)
    return observed


@triton.jit
def _physical_local_leader(
    done,
    released,
    sync_status,
    epoch,
    PHASE: tl.constexpr,
    NCTA: tl.constexpr,
    NCTA_POW2: tl.constexpr,
    MAX_SPINS: tl.constexpr,
):
    """Fail-closed grid barrier for a cooperative HIP launch.

    Cooperative launch guarantees that every CTA is resident.  Both leader
    and follower waits remain bounded because gfx936 HCU can stall on an
    unbounded dynamic loop.  The release slot is a one-way epoch state:
    ``+epoch`` means success and ``-epoch`` means abort.  CAS prevents a late
    publisher from replacing the decision made by an earlier timeout.
    """

    pid = tl.program_id(0) // 3
    # A release atomic only orders writes performed by the executing lane.
    # Converge every warp in this CTA before publishing its grid arrival so
    # that consumers cannot observe ``done`` before peer-warp stores finish.
    tl.debug_barrier()
    tl.atomic_xchg(
        done + PHASE * NCTA + pid,
        epoch,
        sem="release",
        scope="sys",
    )
    if pid == 0:
        ctas = tl.arange(0, NCTA_POW2)
        live = ctas < NCTA
        observed = tl.atomic_add(
            done + PHASE * NCTA + ctas,
            0,
            mask=live,
            sem="acquire",
            scope="sys",
        )
        minimum = tl.min(tl.where(live, observed, epoch), axis=0)
        spins = 0
        while (minimum < epoch) & (spins < MAX_SPINS):
            observed = tl.atomic_add(
                done + PHASE * NCTA + ctas,
                0,
                mask=live,
                sem="acquire",
                scope="sys",
            )
            minimum = tl.min(tl.where(live, observed, epoch), axis=0)
            spins += 1
        arrived = minimum >= epoch
        if not arrived:
            tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
        decision = _publish_epoch(
            released + PHASE,
            epoch,
            tl.where(arrived, epoch, -epoch),
        )
    else:
        decision = tl.atomic_add(
            released + PHASE,
            0,
            sem="acquire",
            scope="sys",
        )
        spins = 0
        while (tl.abs(decision) < epoch) & (spins < MAX_SPINS):
            decision = tl.atomic_add(
                released + PHASE,
                0,
                sem="acquire",
                scope="sys",
            )
            spins += 1
        if tl.abs(decision) < epoch:
            decision = _publish_epoch(released + PHASE, epoch, -epoch)
    success = decision == epoch
    if not success:
        tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
    # The acquire decision is observed by one scalar control path.  Converge
    # the CTA again before any warp consumes the next phase or exits on abort.
    tl.debug_barrier()
    return success


@triton.jit
def _physical_rank_leader(
    flag_table,
    done,
    released,
    rank_released,
    sync_status,
    epoch,
    LOCAL_PHASE: tl.constexpr,
    RANK_PHASE: tl.constexpr,
    MY_PE: tl.constexpr,
    NPES: tl.constexpr,
    NPES_POW2: tl.constexpr,
    NCTA: tl.constexpr,
    NCTA_POW2: tl.constexpr,
    MAX_SPINS: tl.constexpr,
):
    """Publish all preceding peer traffic and wait for every rank."""

    if NCTA == 1:
        # There is no grid rendezvous for a single CTA, but every warp must
        # still finish its preceding stores before CTA 0 publishes rank-ready.
        tl.debug_barrier()
        local_ready = True
    else:
        local_ready = _physical_local_leader(
            done,
            released,
            sync_status,
            epoch,
            LOCAL_PHASE,
            NCTA,
            NCTA_POW2,
            MAX_SPINS,
        )
    if not local_ready:
        return False
    pid = tl.program_id(0) // 3
    if pid == 0:
        for peer in tl.static_range(0, NPES):
            # The HCU/DUSHMEM probe for this environment established the
            # release/acquire protocol with 32-bit system-scope atomics.  Keep
            # the production barrier on that proven representation instead of
            # relying on unverified gfx936 i64 atomic lowering.
            remote_flags = _peer_i32(flag_table, peer)
            tl.atomic_xchg(
                remote_flags + RANK_PHASE * NPES + MY_PE,
                epoch,
                sem="release",
                scope="sys",
            )
        local_flags = _peer_i32(flag_table, MY_PE)
        peers = tl.arange(0, NPES_POW2)
        live = peers < NPES
        observed = tl.atomic_add(
            local_flags + RANK_PHASE * NPES + peers,
            0,
            mask=live,
            sem="acquire",
            scope="sys",
        )
        minimum = tl.min(tl.where(live, observed, epoch), axis=0)
        aborted = tl.max(
            tl.where(live & (observed == -epoch), 1, 0),
            axis=0,
        )
        spins = 0
        while (minimum < epoch) & (aborted == 0) & (spins < MAX_SPINS):
            observed = tl.atomic_add(
                local_flags + RANK_PHASE * NPES + peers,
                0,
                mask=live,
                sem="acquire",
                scope="sys",
            )
            minimum = tl.min(tl.where(live, observed, epoch), axis=0)
            aborted = tl.max(
                tl.where(live & (observed == -epoch), 1, 0),
                axis=0,
            )
            spins += 1
        peers_ready = (minimum >= epoch) & (aborted == 0)
        if not peers_ready:
            tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
            for peer in tl.static_range(0, NPES):
                remote_flags = _peer_i32(flag_table, peer)
                tl.atomic_xchg(
                    remote_flags + RANK_PHASE * NPES + MY_PE,
                    -epoch,
                    sem="release",
                    scope="sys",
                )
        decision = _publish_epoch(
            rank_released + RANK_PHASE,
            epoch,
            tl.where(peers_ready, epoch, -epoch),
        )
        success = decision == epoch
        if not success:
            tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
            for peer in tl.static_range(0, NPES):
                remote_flags = _peer_i32(flag_table, peer)
                tl.atomic_xchg(
                    remote_flags + RANK_PHASE * NPES + MY_PE,
                    -epoch,
                    sem="release",
                    scope="sys",
                )
    else:
        decision = tl.atomic_add(
            rank_released + RANK_PHASE,
            0,
            sem="acquire",
            scope="sys",
        )
        spins = 0
        while (tl.abs(decision) < epoch) & (spins < MAX_SPINS):
            decision = tl.atomic_add(
                rank_released + RANK_PHASE,
                0,
                sem="acquire",
                scope="sys",
            )
            spins += 1
        if tl.abs(decision) < epoch:
            decision = _publish_epoch(
                rank_released + RANK_PHASE,
                epoch,
                -epoch,
            )
        success = decision == epoch
        if not success:
            tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
    # Release all warps together after the rank decision becomes visible.
    tl.debug_barrier()
    return success


@triton.jit
def _drain_physical(pid):
    tl.inline_asm_elementwise(
        "s_nop 0 ;V2_PHYS_GATE_RELEASE",
        constraints="=s,s,~{memory}",
        args=[pid],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.inline_asm_elementwise(
        "s_nop 0 ;V2_PHYS_ALL_JOIN",
        constraints="=s,s,~{memory}",
        args=[pid],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _physical_result(pid, decision):
    if pid % 3 == 0:
        tl.inline_asm_elementwise(
            "ds_wrxchg_rtn_b32 $0, $1, $2\n\ts_waitcnt lgkmcnt(0)",
            constraints="=&v,v,v,~{memory}",
            args=[51000, decision.to(tl.int32)],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    tl.inline_asm_elementwise(
        "s_nop 0 ;V2_PHYS_ALL_JOIN",
        constraints="=s,s,~{memory}",
        args=[pid],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    success = tl.inline_asm_elementwise(
        "ds_read_b32 $0, $1\n\ts_waitcnt lgkmcnt(0)",
        constraints="=&v,v,~{memory}",
        args=[51000],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.inline_asm_elementwise(
        "s_nop 0 ;V2_PHYS_ALL_JOIN",
        constraints="=s,s,~{memory}",
        args=[pid],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    return success != 0


@triton.jit
def _physical_local(
    done,
    released,
    status,
    ev,
    PHASE: tl.constexpr,
    N: tl.constexpr,
    PAD: tl.constexpr,
    LIMIT: tl.constexpr,
):
    tl.static_assert(N % 3 == 0)
    pid = tl.program_id(0)
    _drain_physical(pid)
    choice = tl.inline_asm_elementwise(
        "s_nop 0 ;V2_GATE_WAVE",
        constraints="=s,s,s,s,s,s,s,s,~{memory}",
        args=[ev, PHASE, -1, 0, 1, N // 3, LIMIT],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    return choice != 0


@triton.jit
def _physical_rank(
    flags,
    done,
    released,
    rank_released,
    status,
    ev,
    PHASE: tl.constexpr,
    RANK_PHASE: tl.constexpr,
    PE: tl.constexpr,
    WORLD: tl.constexpr,
    WPAD: tl.constexpr,
    N: tl.constexpr,
    PAD: tl.constexpr,
    LIMIT: tl.constexpr,
):
    tl.static_assert(N % 3 == 0)
    pid = tl.program_id(0)
    _drain_physical(pid)
    choice = tl.inline_asm_elementwise(
        "s_nop 0 ;V2_GATE_WAVE",
        constraints="=s,s,s,s,s,s,s,s,~{memory}",
        args=[ev, PHASE, RANK_PHASE, PE, WORLD, N // 3, LIMIT],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    return choice != 0


@triton.jit
def _ll_ipc_barrier(
    table,
    done,
    released,
    rank_released,
    status,
    epoch,
    OFFSET: tl.constexpr,
    PHASE: tl.constexpr,
    SLOT: tl.constexpr,
    PE: tl.constexpr,
    WORLD: tl.constexpr,
    NCTA: tl.constexpr,
    LIMIT: tl.constexpr,
):
    # The 384-expert index/count region precedes two disjoint, zero-initialized
    # signed signal arrays in the same IPC allocation. The split reference uses
    # its original flags. Replays retain cancellation state across iterations.
    tl.static_assert(WORLD <= 8 and (SLOT == 0 or SLOT == 1))
    ok = True
    if NCTA > 1:
        ok = _ll_sense_grid(
            done,
            released,
            status,
            epoch,
            PHASE,
            NCTA,
            triton.next_power_of_2(NCTA),
            LIMIT,
        )
    if ok:
        if tl.program_id(0) == 0:
            lanes = tl.arange(0, WORLD)
            own = _peer_i32(table, PE) + OFFSET + SLOT * WORLD + lanes
            peer = _peer_i32(table, lanes) + OFFSET + SLOT * WORLD + PE
            # comm.cuh rank_barrier: own += 1024, peer -= 1024, then all own <= 0.
            # Acq_rel on the publication orders preceding route or partial writes.
            tl.atomic_add(own, 1024, sem="acq_rel", scope="sys")
            tl.atomic_add(peer, -1024, sem="acq_rel", scope="sys")
            value = tl.max(tl.atomic_add(own, 0, sem="acquire", scope="sys"), 0)
            spin = 0
            while (value > 0) & (spin < LIMIT):
                tl.inline_asm_elementwise(
                    "s_sleep 1",
                    constraints="=s,s,~{memory}",
                    args=[epoch],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
                value = tl.max(tl.atomic_add(own, 0, sem="acquire", scope="sys"), 0)
                spin += 1
            ok = value <= 0
            if NCTA > 1:
                _publish_epoch(rank_released + SLOT, epoch, tl.where(ok, epoch, -epoch))
        else:
            if NCTA > 1:
                gate = tl.atomic_add(
                    rank_released + SLOT, 0, sem="acquire", scope="gpu"
                )
                spin = 0
                while (tl.abs(gate) < epoch) & (spin < LIMIT):
                    gate = tl.atomic_add(
                        rank_released + SLOT, 0, sem="acquire", scope="gpu"
                    )
                    spin += 1
                ok = gate == epoch
        if not ok:
            tl.atomic_xchg(status, 51 + SLOT, sem="release", scope="sys")
    tl.debug_barrier()
    return ok


@triton.jit(pipeline_transform=PipelineTransform(lowering_revision(), apply_pipeline))
def fused(
    ids,
    weights,
    qtables,
    stables,
    partials,
    local_partial,
    out,
    index_tables,
    send_counts,
    dispatch_cursors,
    data,
    scales,
    gids,
    q2,
    sf2,
    offsets,
    blocks,
    by_source,
    input_ready,
    q2_ready,
    flags,
    done,
    released,
    rank_released,
    status,
    epoch,
    w1,
    s1,
    w2,
    s2,
    diagnostics,
    link_counts,
    block_expert,
    ring_ready,
    ring_gate,
    ring_consumed,
    PE: tl.constexpr,
    WORLD: tl.constexpr,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    TOP: tl.constexpr,
    M: tl.constexpr,
    GRID: tl.constexpr,
    DISPATCH: tl.constexpr,
    LIMIT: tl.constexpr,
    CLAMP: tl.constexpr,
    AUDIT: tl.constexpr,
    CLOCKS: tl.constexpr = False,
    L1_N: tl.constexpr = 128,
    L2_N: tl.constexpr = 128,
    COMBINE_ROWS: tl.constexpr = 1,
    PACK: tl.constexpr = False,
    TILE_A: tl.constexpr = False,
    FRAGMENT: tl.constexpr = False,
    PULL_ROWS: tl.constexpr = 0,
    RESERVE: tl.constexpr = True,
    DEPTH: tl.constexpr = 64,
    PIPE: tl.constexpr = False,
    DIRECT: tl.constexpr = False,
    LAYOUT_TAG: tl.constexpr = "default",
    Q2_TILE: tl.constexpr = False,
    STRIPE: tl.constexpr = 1,
    UNROLL: tl.constexpr = 1,
    PULL_WORDS: tl.constexpr = 64,
    HALF: tl.constexpr = False,
    META: tl.constexpr = False,
    POLL: tl.constexpr = False,
    RING: tl.constexpr = 0,
    LOOK: tl.constexpr = 0,
    OUTPUT_SCALE: tl.constexpr = 1.0,
):
    tl.static_assert(
        LOOK == 0
        or (
            Q2_TILE
            and HALF
            and FRAGMENT
            and DEPTH == 64
            and L1_N != 384
            and not PIPE
            and not DIRECT
        )
    )
    tl.static_assert(RING == 0 or (PACK and TILE_A and RESERVE and not PIPE))
    tl.static_assert(not HALF or (FRAGMENT != 0 and not PIPE))
    tl.static_assert(
        STRIPE == 1 or (FRAGMENT != 0 and not PIPE and DEPTH == 64 and not DIRECT)
    )
    tl.static_assert((H // 8) % PULL_WORDS == 0)
    tl.static_assert(not Q2_TILE or not PIPE)
    tl.static_assert(DIRECT == 0 or FRAGMENT != 0)
    tl.static_assert(
        FRAGMENT != 2 or (DEPTH == 64 and not DIRECT and not PIPE and L1_N != 384)
    )
    tl.static_assert(DEPTH == 64 or FRAGMENT != 0)
    pid = tl.program_id(0)
    if T * WORLD <= 256:
        tl.inline_asm_elementwise(
            "s_nop 0 ;V2_SHORT_SHADOW",
            constraints="=s,s,~{memory}",
            args=[pid],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    ev = tl.load(epoch)
    tl.static_assert(I % L1_N == 0 and (H % L2_N == 0 or L2_N == 768))
    groups: tl.constexpr = 3 if GRID == 192 else 1
    n1: tl.constexpr = I // (groups * L1_N)
    # baf3ecd9 LAUNCH_BN768_L2W12_KERN_K. Six full 768-column tiles and one
    # 512-column tail at H=5120; the third cohort only mirrors in the tail.
    l2_groups: tl.constexpr = (2 if M == 64 else 3) if groups == 3 else 1
    n2: tl.constexpr = tl.cdiv(H, l2_groups * L2_N)
    cap: tl.constexpr = T * TOP
    chunk: tl.constexpr = (
        triton.next_power_of_2((cap + DISPATCH - 1) // DISPATCH)
        if T * WORLD <= 256
        else 512
    )
    slab: tl.constexpr = E * WORLD * cap
    ex = tl.arange(0, EPAD)
    mr = tl.arange(0, M)
    mine = _peer_i32(index_tables, PE)
    if CLOCKS:
        tl.store(diagnostics + GRID + pid, _clock(pid))
    if pid < DISPATCH:
        if RESERVE:
            bins = tl.arange(0, 512)
            histogram = tl.full((512,), 0, tl.int32)
            for first in tl.range(pid * chunk, cap, DISPATCH * chunk):
                slot_idx = first + tl.arange(0, chunk)
                routed = tl.load(ids + slot_idx, slot_idx < cap, -1)
                histogram += tl.histogram(
                    tl.where((routed >= 0) & (routed < E * WORLD), routed, 511), 512
                )
            owned = bins < E * WORLD
            if T * WORLD <= 256:
                # Only experts routed by this CTA will read this CTA's cursor.
                owned = owned & (histogram != 0)
            reservation = tl.atomic_add(
                send_counts + bins, histogram, mask=owned, sem="relaxed", scope="gpu"
            )
            tl.store(dispatch_cursors + pid * (E * WORLD) + bins, reservation, owned)
            tl.debug_barrier()
        lane = tl.arange(0, 64)
        for pos in tl.range(pid * chunk, cap, DISPATCH * chunk):
            ix = pos + tl.arange(0, chunk)
            expert = tl.load(ids + ix, ix < cap, -1)
            valid = (ix < cap) & (expert >= 0) & (expert < WORLD * E)
            safe = tl.where(valid, expert, 0)
            # Per-source expert slots; writes go to the owning rank.
            if RESERVE:
                slot = tl.atomic_add(
                    dispatch_cursors + pid * (E * WORLD) + safe,
                    1,
                    mask=valid,
                    sem="relaxed",
                    scope="gpu",
                )
            else:
                slot = tl.atomic_add(
                    send_counts + safe, 1, mask=valid, sem="relaxed", scope="gpu"
                )
            remote = _peer_i32(index_tables, safe // E)
            tl.store(
                remote + ((safe % E) * WORLD + PE) * cap + tl.where(valid, slot, 0),
                ix,
                valid,
            )
        if groups == 3:
            ready = _physical_local(
                done,
                released,
                status,
                ev,
                1,
                DISPATCH,
                triton.next_power_of_2(DISPATCH),
                LIMIT,
            )
        else:
            ready = _ll_sense_grid(
                done,
                released,
                status,
                ev,
                1,
                DISPATCH,
                triton.next_power_of_2(DISPATCH),
                LIMIT,
            )
        if not ready:
            return
        for e0 in tl.range(pid * 64, WORLD * E, DISPATCH * 64):
            expert = e0 + lane
            counts = tl.load(send_counts + expert, expert < WORLD * E, 0)
            tl.store(mine + slab + expert, counts, expert < WORLD * E)
        if groups == 3:
            ok = _physical_rank(
                flags,
                done,
                released,
                rank_released,
                status,
                ev,
                2,
                0,
                PE,
                WORLD,
                WORLD,
                DISPATCH,
                triton.next_power_of_2(DISPATCH),
                LIMIT,
            )
        elif T * WORLD <= 256:
            ok = _ll_ipc_barrier(
                index_tables,
                done,
                released,
                rank_released,
                status,
                ev,
                slab + E * WORLD,
                2,
                0,
                PE,
                WORLD,
                DISPATCH,
                LIMIT,
            )
        else:
            ok = _rank_epoch_barrier(
                flags,
                done,
                released,
                rank_released,
                status,
                ev,
                2,
                0,
                PE,
                WORLD,
                WORLD,
                DISPATCH,
                triton.next_power_of_2(DISPATCH),
                LIMIT,
            )
        if not ok:
            return
        # Public dispatch assigns source rank s to physical CTA s % n_dispatch.
        # HT hosts three logical cohorts in one physical CTA. One cohort can cover
        # all local experts, including the 192 per owner in the physical EP2 test.
        if pid % groups == 0:
            for count_source in tl.range(pid // groups, WORLD, DISPATCH // groups):
                count_table = _peer_i32(index_tables, count_source)
                recv = tl.load(count_table + slab + PE * E + ex, ex < E, 0)
                tl.store(by_source + count_source * E + ex, recv, ex < E)
        if groups == 3:
            local_ok = _physical_local(
                done,
                released,
                status,
                ev,
                4,
                DISPATCH,
                triton.next_power_of_2(DISPATCH),
                LIMIT,
            )
        else:
            local_ok = _ll_sense_grid(
                done,
                released,
                status,
                ev,
                4,
                DISPATCH,
                triton.next_power_of_2(DISPATCH),
                LIMIT,
            )
        if not local_ok:
            return
        if pid == 0:
            total = tl.full((EPAD,), 0, tl.int32)
            for prefix_source in tl.static_range(WORLD):
                total += tl.load(by_source + prefix_source * E + ex, ex < E, 0)
                tl.store(by_source + prefix_source * E + ex, total, ex < E)
            mb = tl.cdiv(total, M)
            tl.store(offsets + ex, tl.cumsum(total, 0) - total, ex < E)
            tl.store(blocks + ex, tl.cumsum(mb, 0) - mb, ex < E)
            tl.store(offsets + E, tl.sum(total, 0))
            tl.store(blocks + E, tl.sum(mb, 0))
    if groups == 3:
        ok = _physical_local(
            done, released, status, ev, 3, GRID, triton.next_power_of_2(GRID), LIMIT
        )
    else:
        ok = _ll_sense_grid(
            done, released, status, ev, 3, GRID, triton.next_power_of_2(GRID), LIMIT
        )
    if not ok:
        return
    total_blocks = tl.load(blocks + E)
    tl.static_assert(T * TOP * WORLD < (1 << 20))
    cached_first = tl.load(offsets + ex, ex < E, 0)
    cached_rows = tl.load(offsets + ex + 1, ex < E, 0) - cached_first
    cached_start = tl.load(blocks + ex, ex < E, 0)
    cached_end = tl.where(ex < E, cached_start + tl.cdiv(cached_rows, M), 2147483647)
    expert_descriptors = (
        cached_first.to(tl.uint64)
        | (cached_rows.to(tl.uint64) << 20)
        | (cached_start.to(tl.uint64) << 40)
    )

    if META:
        for mb_idx in tl.range(pid, total_blocks, GRID):
            owner = _expert_block(mb_idx, blocks, E, EPAD)
            tl.store(block_expert + mb_idx, owner)
        if groups == 3:
            map_ready = _physical_local(
                done, released, status, ev, 5, GRID, triton.next_power_of_2(GRID), LIMIT
            )
        else:
            map_ready = _ll_sense_grid(
                done, released, status, ev, 5, GRID, triton.next_power_of_2(GRID), LIMIT
            )
        if not map_ready:
            return
    if CLOCKS:
        tl.store(diagnostics + 2 * GRID + pid, _clock(pid))
    if pid < DISPATCH:
        if T * WORLD <= 256:
            tl.static_assert(M == 16 and H == 5120 and PACK and FRAGMENT == 1)
            # One rendezvous starts all 12 independent Wave64 token loops.
            tl.inline_asm_elementwise(
                "s_nop 0 ;V2_AUX_TAIL_BEGIN",
                constraints="=s,s,s,s,s,s,s,s,s,~{memory}",
                args=[
                    pid,
                    PE,
                    WORLD,
                    T,
                    DISPATCH,
                    1 if AUDIT else 0,
                    -RING if RING >= tl.cdiv(T * WORLD * TOP, M) + E else RING,
                    LIMIT,
                ],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
            tl.debug_barrier()
            tl.inline_asm_elementwise(
                "s_nop 0 ;V2_CALL_WAVE_PULL",
                constraints="=s,s,~{memory}",
                args=[pid],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
            tl.debug_barrier()
        elif groups == 3 and RING:
            tl.static_assert(
                (M == 64 or M == 128) and FRAGMENT == 1 and PACK and H == 5120
            )
            tl.inline_asm_elementwise(
                ";V2_HT_RING_PULL",
                constraints="=s,s,s,s,s,s,s,s,s,s,~{memory}",
                args=[
                    pid,
                    PE,
                    WORLD,
                    T,
                    DISPATCH // 3,
                    1 if AUDIT else 0,
                    M,
                    RING,
                    LIMIT,
                ],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        elif groups == 3 and not RING:
            tl.static_assert(
                (M == 64 or M == 128) and FRAGMENT == 1 and PACK and H == 5120
            )
            tl.inline_asm_elementwise(
                ";V2_HT_WAVE_PULL",
                constraints="=s,s,s,s,s,s,s,s,~{memory}",
                args=[pid, PE, WORLD, T, DISPATCH // 3, 1 if AUDIT else 0, M],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        else:
            pull: tl.constexpr = M if PULL_ROWS == 0 else PULL_ROWS
            tl.static_assert(M % pull == 0)
            pull_ok = True
            for work in tl.range(pid, total_blocks * (M // pull), DISPATCH):
                block = work // (M // pull)
                slot_block = block
                if RING:
                    slot_block = block % RING
                    generation = block // RING
                    if generation > 0 and pull_ok:
                        free = _wait_bits(
                            ring_gate + slot_block, generation, LIMIT, POLL
                        )
                        if not free:
                            tl.atomic_xchg(status, 13, sem="release", scope="sys")
                            pull_ok = False
                if pull_ok:
                    rm = (work % (M // pull)) * pull + tl.arange(0, pull)
                    if META:
                        expert = tl.load(block_expert + block)
                    else:
                        expert = _expert_block(block, blocks, E, EPAD)
                    base = tl.load(offsets + expert)
                    rel = (block - tl.load(blocks + expert)) * M + rm
                    rows = base + rel
                    live = rows < tl.load(offsets + expert + 1)
                    src = tl.full((pull,), 0, tl.int32)
                    before = tl.full((pull,), 0, tl.int32)
                    for peer in tl.static_range(WORLD - 1):
                        end = tl.load(by_source + peer * E + expert)
                        passed = rel >= end
                        src += passed.to(tl.int32)
                        before = tl.where(passed, end, before)
                    ix = tl.load(
                        mine + (expert * WORLD + src) * cap + rel - before, live, 0
                    )
                    if groups == 3:
                        valid_slot = (ix >= 0) & (ix < cap)
                        if tl.sum((live & ~valid_slot).to(tl.int32), 0) > 0:
                            tl.atomic_xchg(status, 32, sem="release", scope="sys")
                        ix = tl.where(valid_slot, ix, 0)
                        live = live & valid_slot
                    token = ix // TOP
                    qp = tl.load(qtables + src).to(tl.pointer_type(tl.float8e4nv))
                    sp = tl.load(stables + src).to(tl.pointer_type(tl.float32))
                    if T * WORLD <= 256:
                        tl.static_assert(
                            M == 16
                            and pull == 16
                            and PACK
                            and FRAGMENT
                            and H == 5120
                            and 384 % PULL_WORDS == 0
                        )
                        addr = tl.where(
                            live, qp.to(tl.uint64) + token.to(tl.uint64) * H, 0
                        )
                        tl.inline_asm_elementwise(
                            "ds_wrxchg_rtn_b64 $0, $1, $2\n\ts_waitcnt lgkmcnt(0)",
                            constraints="=&v,v,v,~{memory}",
                            args=[58000 + rm * 8, addr],
                            dtype=tl.uint64,
                            is_pure=False,
                            pack=1,
                        )
                        tl.inline_asm_elementwise(
                            "ds_wrxchg_rtn_b32 $0, $1, $2\n\ts_waitcnt lgkmcnt(0)",
                            constraints="=&v,v,v,~{memory}",
                            args=[58256, slot_block],
                            dtype=tl.int32,
                            is_pure=False,
                            pack=1,
                        )
                        valid_rows = tl.minimum(
                            M,
                            tl.load(offsets + expert + 1)
                            - (base + (block - tl.load(blocks + expert)) * M),
                        )
                        tl.inline_asm_elementwise(
                            "ds_wrxchg_rtn_b32 $0, $1, $2",
                            constraints="=&v,v,v,~{memory}",
                            args=[58264, valid_rows],
                            dtype=tl.int32,
                            is_pure=False,
                            pack=1,
                        )
                        tl.inline_asm_elementwise(
                            "s_nop 0 ;V2_AUX_TAIL_BEGIN",
                            constraints="=s,s,~{memory}",
                            args=[slot_block],
                            dtype=tl.int32,
                            is_pure=False,
                            pack=1,
                        )
                        tl.debug_barrier()
                    high: tl.constexpr = 384 if T * WORLD <= 256 else H // 8
                    if PACK:
                        for col0 in tl.range(0, high, PULL_WORDS):
                            word = col0 + tl.arange(0, PULL_WORDS)
                            source = qp.to(tl.pointer_type(tl.uint64))
                            bits = tl.load(
                                source[:, None]
                                + token[:, None] * (H // 8)
                                + word[None, :],
                                live[:, None],
                                0,
                            )
                            if FRAGMENT:
                                group = word[None, :] % 8
                                dest = (
                                    slot_block.to(tl.int64) * M * (H // 8)
                                    + (word[None, :] // 8) * M * 8
                                    + (rm[:, None] // 16) * 128
                                    + (group % 4) * 32
                                    + (rm[:, None] % 16) * 2
                                    + group // 4
                                )
                            elif TILE_A:
                                dest = (
                                    slot_block.to(tl.int64) * M * (H // 8)
                                    + (word[None, :] // 8) * M * 8
                                    + rm[:, None] * 8
                                    + word[None, :] % 8
                                )
                            else:
                                dest = (
                                    rows.to(tl.int64)[:, None] * (H // 8)
                                    + word[None, :]
                                )
                            if FRAGMENT and PULL_ROWS == 0:
                                tl.store(
                                    data.to(tl.pointer_type(tl.uint64)) + dest, bits
                                )
                            else:
                                tl.store(
                                    data.to(tl.pointer_type(tl.uint64)) + dest,
                                    bits,
                                    live[:, None],
                                )
                    else:
                        for h0 in tl.range(0, H, 256):
                            nc = h0 + tl.arange(0, 256)
                            q = tl.load(
                                qp[:, None] + token[:, None] * H + nc[None, :],
                                live[:, None],
                                0.0,
                            )
                            tl.store(
                                data + rows.to(tl.int64)[:, None] * H + nc[None, :],
                                q,
                                live[:, None],
                            )
                    input_row = slot_block * M + rm if RING else rows
                    tl.store(scales + input_row, tl.load(sp + token, live, 0.0), live)
                    tl.store(gids + rows, src * cap + ix, live)
                    if AUDIT:
                        for endpoint in tl.static_range(WORLD):
                            hits = tl.sum((live & (src == endpoint)).to(tl.int32), 0)
                            tl.atomic_add(
                                link_counts + pid * WORLD + endpoint,
                                hits,
                                sem="relaxed",
                                scope="gpu",
                            )
                    tl.debug_barrier()
                    if RING:
                        if pull == M:
                            # All participating waves finished this slot's data, scale and route writes.
                            tl.atomic_xchg(
                                ring_ready + slot_block,
                                generation + 1,
                                sem="release",
                                scope="gpu",
                            )
                        else:
                            arrived = tl.sum(live.to(tl.int32), 0)
                            expected = tl.minimum(
                                M,
                                tl.load(offsets + expert + 1)
                                - base
                                - (block - tl.load(blocks + expert)) * M,
                            )
                            if arrived > 0:
                                previous = tl.atomic_add(
                                    input_ready + slot_block,
                                    arrived,
                                    sem="acq_rel",
                                    scope="gpu",
                                )
                                if previous + arrived == expected:
                                    tl.atomic_xchg(
                                        ring_ready + slot_block,
                                        generation + 1,
                                        sem="release",
                                        scope="gpu",
                                    )
                    elif PULL_ROWS == M:
                        tl.atomic_xchg(
                            input_ready + block, ev, sem="release", scope="gpu"
                        )
                    elif PULL_ROWS:
                        tl.atomic_add(
                            input_ready + block,
                            tl.sum(live.to(tl.int32), 0),
                            sem="acq_rel",
                            scope="gpu",
                        )
                    else:
                        tl.atomic_xchg(
                            input_ready + block, ev, sem="release", scope="gpu"
                        )
            if not pull_ok:
                return
    else:
        task = (pid - DISPATCH) // groups
        active = True
        while (task < total_blocks * n1) & active:
            expert = tl.sum(((task // n1) >= cached_end).to(tl.int32), 0)
            index = expert + tl.arange(0, 1)
            desc = tl.sum(tl.gather(expert_descriptors, index, axis=0), 0)
            row_first = (desc & 1048575).to(tl.int32)
            valid_count = ((desc >> 20) & 1048575).to(tl.int32)
            row_limit = row_first + valid_count
            start = (desc >> 40).to(tl.int32)
            count = tl.cdiv(valid_count, M)
            sub = task - start * n1
            block = start + sub % count
            nb = (sub // count) * groups + pid % groups
            rows = row_first + (block - start) * M + mr
            live = rows < row_limit
            needed = (
                tl.sum(live.to(tl.int32), 0)
                if T * WORLD <= 256
                or (groups == 3 and not RING)
                or (PULL_ROWS and PULL_ROWS != M)
                else ev
            )
            slot_block = block
            input_scales = scales
            if RING:
                if RING >= tl.cdiv(T * WORLD * TOP, M) + E:
                    # sum(ceil(routes_per_expert / M)) <= ceil(all_routes / M) + local_experts.
                    slot_block = block
                    generation = 0
                else:
                    slot_block = block % RING
                    generation = block // RING
                ready = _tile_ready(
                    ring_ready + slot_block,
                    generation + 1,
                    LIMIT,
                    POLL,
                    groups == 3,
                    GENERATION=True,
                )
                input_scales = scales + (
                    slot_block * M - (row_first + (block - start) * M)
                )
            else:
                ready = _tile_ready(
                    input_ready + block, needed, LIMIT, POLL, groups == 3
                )
            if groups == 3:
                vote = tl.inline_asm_elementwise(
                    ";BW1101_VOTE",
                    constraints="=s,s,s,~{memory}",
                    args=[
                        ready.to(tl.int32),
                        task // ((GRID - DISPATCH) // groups) + 1,
                    ],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
                ready = vote != 0
            if ready:
                if groups == 3:
                    tl.static_assert(
                        CLAMP == 10.0
                        and Q2_TILE
                        and FRAGMENT == 1
                        and DEPTH == 64
                        and STRIPE == 1
                    )
                    row0 = row_first + (block - start) * M
                    valid = tl.minimum(M, row_limit - row0)
                    macro = nb // 3
                    if valid <= 16:
                        _expert_wave_tile(
                            data,
                            w1,
                            input_scales,
                            s1,
                            q2,
                            sf2,
                            expert,
                            block,
                            slot_block,
                            macro,
                            row0,
                            valid,
                            0,
                            M,
                            16,
                        )
                    elif valid <= 32:
                        _expert_wave_tile(
                            data,
                            w1,
                            input_scales,
                            s1,
                            q2,
                            sf2,
                            expert,
                            block,
                            slot_block,
                            macro,
                            row0,
                            valid,
                            0,
                            M,
                            32,
                        )
                    elif M == 64:
                        _expert_wave_tile(
                            data,
                            w1,
                            input_scales,
                            s1,
                            q2,
                            sf2,
                            expert,
                            block,
                            slot_block,
                            macro,
                            row0,
                            valid,
                            0,
                            M,
                            64,
                        )
                    elif valid <= 64:
                        _expert_wave_tile(
                            data,
                            w1,
                            input_scales,
                            s1,
                            q2,
                            sf2,
                            expert,
                            block,
                            slot_block,
                            macro,
                            row0,
                            valid,
                            0,
                            M,
                            64,
                        )
                    else:
                        _expert_wave_tile(
                            data,
                            w1,
                            input_scales,
                            s1,
                            q2,
                            sf2,
                            expert,
                            block,
                            slot_block,
                            macro,
                            row0,
                            valid,
                            0,
                            M,
                            128,
                        )
                elif L1_N == 384:
                    tl.static_assert(FRAGMENT != 0)
                    _l1_three(
                        data,
                        input_scales,
                        w1,
                        s1,
                        q2,
                        sf2,
                        expert,
                        rows,
                        live,
                        nb,
                        block,
                        slot_block,
                        H,
                        I,
                        M,
                        CLAMP,
                        Q2_TILE,
                        HALF,
                        STRIPE,
                    )
                elif PIPE:
                    tl.static_assert(FRAGMENT != 0)
                    _l1_pipelined(
                        data,
                        scales,
                        w1,
                        s1,
                        q2,
                        sf2,
                        expert,
                        rows,
                        live,
                        nb,
                        block,
                        H,
                        I,
                        M,
                        L1_N,
                        DEPTH,
                        CLAMP,
                    )
                else:
                    if LOOK & 1:
                        _l1_register_pipeline(
                            data,
                            input_scales,
                            w1,
                            s1,
                            q2,
                            sf2,
                            expert,
                            rows,
                            live,
                            nb,
                            block,
                            slot_block,
                            H,
                            I,
                            M,
                            L1_N,
                            CLAMP,
                            FRAGMENT,
                            STRIPE,
                            HALF,
                        )
                    else:
                        row0 = row_first + (block - start) * M
                        row_end = row_limit
                        if M > 16 and row_end - row0 <= 16:
                            small_rows = row0 + tl.arange(0, 16)
                            small_live = small_rows < row_end
                            _l1(
                                data,
                                input_scales,
                                w1,
                                s1,
                                q2,
                                sf2,
                                expert,
                                small_rows,
                                small_live,
                                nb,
                                block,
                                slot_block,
                                H,
                                I,
                                16,
                                L1_N,
                                CLAMP,
                                TILE_A,
                                FRAGMENT,
                                DEPTH,
                                DIRECT,
                                Q2_TILE,
                                STRIPE,
                                UNROLL,
                                HALF,
                                M,
                                PUBLIC=groups == 3,
                            )
                        elif M > 32 and row_end - row0 <= 32:
                            small_rows = row0 + tl.arange(0, 32)
                            small_live = small_rows < row_end
                            _l1(
                                data,
                                input_scales,
                                w1,
                                s1,
                                q2,
                                sf2,
                                expert,
                                small_rows,
                                small_live,
                                nb,
                                block,
                                slot_block,
                                H,
                                I,
                                32,
                                L1_N,
                                CLAMP,
                                TILE_A,
                                FRAGMENT,
                                DEPTH,
                                DIRECT,
                                Q2_TILE,
                                STRIPE,
                                UNROLL,
                                HALF,
                                M,
                                PUBLIC=groups == 3,
                            )
                        elif groups == 3:
                            for row_part in tl.range(
                                0, tl.cdiv(tl.minimum(row_end - row0, M), 64)
                            ):
                                off = row_part * 64
                                part_rows = row0 + off + tl.arange(0, 64)
                                _l1(
                                    data + off * 64,
                                    input_scales,
                                    w1,
                                    s1,
                                    q2 + off * 64,
                                    sf2 + off,
                                    expert,
                                    part_rows,
                                    part_rows < row_end,
                                    nb,
                                    block,
                                    slot_block,
                                    H,
                                    I,
                                    64,
                                    L1_N,
                                    CLAMP,
                                    TILE_A,
                                    FRAGMENT,
                                    DEPTH,
                                    DIRECT,
                                    Q2_TILE,
                                    STRIPE,
                                    UNROLL,
                                    HALF,
                                    M,
                                    PUBLIC=True,
                                )
                        else:
                            _l1(
                                data,
                                input_scales,
                                w1,
                                s1,
                                q2,
                                sf2,
                                expert,
                                rows,
                                live,
                                nb,
                                block,
                                slot_block,
                                H,
                                I,
                                M,
                                L1_N,
                                CLAMP,
                                TILE_A,
                                FRAGMENT,
                                DEPTH,
                                DIRECT,
                                Q2_TILE,
                                STRIPE,
                                UNROLL,
                                HALF,
                                PUBLIC=groups == 3,
                            )
                tl.debug_barrier()
                tl.atomic_or(q2_ready + block, 1 << nb, sem="acq_rel", scope="gpu")
                if RING and groups == 3:
                    # Each full projection panel has one physical CTA. Only its first cohort retires the panel.
                    if pid % groups == 0:
                        previous = tl.atomic_add(
                            ring_consumed + slot_block, 1, sem="release", scope="gpu"
                        )
                        if previous + 1 == (generation + 1) * n1:
                            tl.atomic_xchg(
                                input_ready + slot_block, 0, sem="relaxed", scope="gpu"
                            )
                            tl.atomic_xchg(
                                ring_gate + slot_block,
                                generation + 1,
                                sem="release",
                                scope="gpu",
                            )
                elif RING and T * WORLD <= 256:
                    previous = tl.atomic_add(
                        ring_consumed + slot_block, 1, sem="acq_rel", scope="gpu"
                    )
                    if previous + 1 == (generation + 1) * n1:
                        tl.atomic_xchg(
                            input_ready + slot_block, 0, sem="relaxed", scope="gpu"
                        )
                        tl.atomic_xchg(
                            ring_gate + slot_block,
                            generation + 1,
                            sem="release",
                            scope="gpu",
                        )
                elif RING and block + RING < total_blocks:
                    previous_cons = tl.atomic_add(
                        ring_consumed + slot_block, 1, sem="acq_rel", scope="gpu"
                    )
                    if previous_cons + 1 == (generation + 1) * n1 * groups:
                        if PULL_ROWS != 0 and PULL_ROWS != M:
                            tl.atomic_xchg(
                                input_ready + slot_block, 0, sem="relaxed", scope="gpu"
                            )
                        tl.atomic_xchg(
                            ring_gate + slot_block,
                            generation + 1,
                            sem="release",
                            scope="gpu",
                        )
            else:
                tl.atomic_xchg(status, 11, sem="release", scope="sys")
                active = False
            task += (GRID - DISPATCH) // groups
        if not active:
            return
    # Read the current expert block readiness immediately before its L2 tile.
    l2_count = 0
    if CLOCKS:
        tl.store(diagnostics + 3 * GRID + pid, _clock(pid))
    task = pid // groups
    active = True
    while (task < total_blocks * n2) & active:
        expert = tl.sum(((task // n2) >= cached_end).to(tl.int32), 0)
        index = expert + tl.arange(0, 1)
        desc = tl.sum(tl.gather(expert_descriptors, index, axis=0), 0)
        row_first = (desc & 1048575).to(tl.int32)
        valid_count = ((desc >> 20) & 1048575).to(tl.int32)
        row_limit = row_first + valid_count
        start = (desc >> 40).to(tl.int32)
        count = tl.cdiv(valid_count, M)
        sub = task - start * n2
        block = start + sub % count
        rows = row_first + (block - start) * M + mr
        live = rows < row_limit
        ready = _tile_ready(
            q2_ready + block, (1 << (n1 * groups)) - 1, LIMIT, POLL, groups == 3
        )
        if groups == 3:
            approved = tl.inline_asm_elementwise(
                ";BW1101_L2_VOTE",
                constraints="=s,s,~{memory}",
                args=[ready.to(tl.int32)],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
            ready = approved != 0
        if ready:
            cohort = pid % groups
            if groups == 3:
                _prepare_l2_ratios(
                    sf2,
                    block,
                    tl.minimum(row_limit - (row_first + (block - start) * M), M),
                    cohort,
                    M,
                    I,
                )
            col_tile = (sub // count) * l2_groups + cohort
            if groups == 1 or ((cohort < l2_groups) & (col_tile * L2_N < H)):
                if L2_N == 768:
                    for subcol in tl.static_range(3):
                        n256 = col_tile * 3 + subcol
                        if n256 < H // 256:
                            _l2(
                                q2,
                                sf2,
                                w2,
                                s2,
                                gids,
                                partials,
                                expert,
                                rows,
                                live,
                                n256,
                                block,
                                H,
                                I,
                                M,
                                256,
                                T,
                                TOP,
                                PACK,
                                FRAGMENT,
                                DEPTH,
                                DIRECT,
                                Q2_TILE,
                                STRIPE,
                                UNROLL,
                            )
                elif groups == 3:
                    # Two adjacent output slices belong to the same logical owner and destination.
                    # With STRIPE=1 all N16 fragments are contiguous for each K64.
                    tl.static_assert(L2_N == 256 and STRIPE == 1)
                    panel_width: tl.constexpr = 256 if M == 64 else 128
                    for half in tl.range(0, 256 // panel_width, loop_unroll_factor=1):
                        half_col = col_tile * (256 // panel_width) + half
                        row0 = row_first + (block - start) * M
                        row_end = row_limit
                        if M > 16 and row_end - row0 <= 16:
                            small_rows = row0 + tl.arange(0, 16)
                            small_live = small_rows < row_end
                            _l2(
                                q2,
                                sf2,
                                w2,
                                s2,
                                gids,
                                partials,
                                expert,
                                small_rows,
                                small_live,
                                half_col,
                                block,
                                H,
                                I,
                                16,
                                panel_width,
                                T,
                                TOP,
                                PACK,
                                FRAGMENT,
                                DEPTH,
                                DIRECT,
                                Q2_TILE,
                                STRIPE,
                                UNROLL,
                                LOOK & 2,
                                M,
                                PUBLIC=True,
                                limit_world=WORLD,
                                peer_status=status,
                            )
                        elif M > 32 and row_end - row0 <= 32:
                            small_rows = row0 + tl.arange(0, 32)
                            small_live = small_rows < row_end
                            _l2(
                                q2,
                                sf2,
                                w2,
                                s2,
                                gids,
                                partials,
                                expert,
                                small_rows,
                                small_live,
                                half_col,
                                block,
                                H,
                                I,
                                32,
                                panel_width,
                                T,
                                TOP,
                                PACK,
                                FRAGMENT,
                                DEPTH,
                                DIRECT,
                                Q2_TILE,
                                STRIPE,
                                UNROLL,
                                LOOK & 2,
                                M,
                                PUBLIC=True,
                                limit_world=WORLD,
                                peer_status=status,
                            )
                        else:
                            _l2(
                                q2,
                                sf2,
                                w2,
                                s2,
                                gids,
                                partials,
                                expert,
                                rows,
                                live,
                                half_col,
                                block,
                                H,
                                I,
                                M,
                                panel_width,
                                T,
                                TOP,
                                PACK,
                                FRAGMENT,
                                DEPTH,
                                DIRECT,
                                Q2_TILE,
                                STRIPE,
                                UNROLL,
                                LOOK & 2,
                                PUBLIC=True,
                                limit_world=WORLD,
                                peer_status=status,
                            )
                else:
                    row0 = row_first + (block - start) * M
                    row_end = row_limit
                    if M > 16 and row_end - row0 <= 16:
                        small_rows = row0 + tl.arange(0, 16)
                        small_live = small_rows < row_end
                        _l2(
                            q2,
                            sf2,
                            w2,
                            s2,
                            gids,
                            partials,
                            expert,
                            small_rows,
                            small_live,
                            col_tile,
                            block,
                            H,
                            I,
                            16,
                            L2_N,
                            T,
                            TOP,
                            PACK,
                            FRAGMENT,
                            DEPTH,
                            DIRECT,
                            Q2_TILE,
                            STRIPE,
                            UNROLL,
                            LOOK & 2,
                            M,
                        )
                    elif M > 32 and row_end - row0 <= 32:
                        small_rows = row0 + tl.arange(0, 32)
                        small_live = small_rows < row_end
                        _l2(
                            q2,
                            sf2,
                            w2,
                            s2,
                            gids,
                            partials,
                            expert,
                            small_rows,
                            small_live,
                            col_tile,
                            block,
                            H,
                            I,
                            32,
                            L2_N,
                            T,
                            TOP,
                            PACK,
                            FRAGMENT,
                            DEPTH,
                            DIRECT,
                            Q2_TILE,
                            STRIPE,
                            UNROLL,
                            LOOK & 2,
                            M,
                        )
                    else:
                        _l2(
                            q2,
                            sf2,
                            w2,
                            s2,
                            gids,
                            partials,
                            expert,
                            rows,
                            live,
                            col_tile,
                            block,
                            H,
                            I,
                            M,
                            L2_N,
                            T,
                            TOP,
                            PACK,
                            FRAGMENT,
                            DEPTH,
                            DIRECT,
                            Q2_TILE,
                            STRIPE,
                            UNROLL,
                            LOOK & 2,
                            SCATTER_W12=T * WORLD <= 256,
                        )
                if AUDIT:
                    destination = tl.load(gids + rows, live, 0) // cap
                    for endpoint in tl.static_range(WORLD):
                        written = tl.sum(
                            (live & (destination == endpoint)).to(tl.int32), 0
                        ) * tl.minimum(L2_N, H - col_tile * L2_N)
                        tl.atomic_add(
                            link_counts + (GRID + pid) * WORLD + endpoint,
                            written,
                            sem="relaxed",
                            scope="gpu",
                        )
                l2_count += 1
                if groups == 3:
                    tl.inline_asm_elementwise(
                        ";BW1101_L2_ACTIVE",
                        constraints="=s,s,~{memory}",
                        args=[block],
                        dtype=tl.int32,
                        is_pure=False,
                        pack=1,
                    )
            elif groups == 3:
                tl.inline_asm_elementwise(
                    ";BW1101_L2_SHADOW",
                    constraints="=s,s,~{memory}",
                    args=[block],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
            if groups == 3:
                tl.inline_asm_elementwise(
                    ";BW1101_L2_JOIN",
                    constraints="=s,s,~{memory}",
                    args=[block],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
        else:
            tl.atomic_xchg(status, 12, sem="release", scope="sys")
            active = False
        task += GRID // groups
    if not active:
        return
    if AUDIT:
        tl.store(diagnostics + pid, l2_count)
    if CLOCKS:
        tl.store(diagnostics + 4 * GRID + pid, _clock(pid))
    # All local W2 writers finish before any CTA resets its input/readiness slots.
    if groups == 3:
        ok = _physical_local(
            done, released, status, ev, 6, GRID, triton.next_power_of_2(GRID), LIMIT
        )
    else:
        ok = _ll_sense_grid(
            done, released, status, ev, 6, GRID, triton.next_power_of_2(GRID), LIMIT
        )
    if not ok:
        return
    if RESERVE:
        lane = tl.arange(0, 64)
        for base in tl.range(pid * 64, total_blocks, GRID * 64):
            ix = base + lane
            tl.store(q2_ready + ix, 0, ix < total_blocks)
            if RING:
                touched = ix < tl.minimum(RING, total_blocks)
                tl.store(input_ready + ix, 0, touched)
                tl.store(ring_ready + ix, 0, touched)
                tl.store(ring_gate + ix, 0, touched)
                tl.store(ring_consumed + ix, 0, touched)
            else:
                tl.store(input_ready + ix, 0, ix < total_blocks)
    # Public source uses physical CTA zero for the single post-cleanup rank handshake.
    if pid < groups:
        if groups == 3:
            peer_ok = _physical_rank(
                flags,
                done,
                released,
                rank_released,
                status,
                ev,
                0,
                1,
                PE,
                WORLD,
                WORLD,
                3,
                4,
                LIMIT,
            )
        elif T * WORLD <= 256:
            peer_ok = _ll_ipc_barrier(
                index_tables,
                done,
                released,
                rank_released,
                status,
                ev,
                slab + E * WORLD,
                0,
                1,
                PE,
                WORLD,
                1,
                LIMIT,
            )
        else:
            peer_ok = _rank_epoch_barrier(
                flags,
                done,
                released,
                rank_released,
                status,
                ev,
                0,
                1,
                PE,
                WORLD,
                WORLD,
                1,
                1,
                LIMIT,
            )
        if not peer_ok:
            return
    if groups == 3:
        post_ok = _physical_local(
            done, released, status, ev, 7, GRID, triton.next_power_of_2(GRID), LIMIT
        )
    else:
        post_ok = _ll_sense_grid(
            done, released, status, ev, 7, GRID, triton.next_power_of_2(GRID), LIMIT
        )
    if not post_ok:
        return
    if RESERVE and pid < groups:
        for first_bin in tl.range((pid % groups) * 128, E * WORLD, groups * 128):
            bin_idx = first_bin + tl.arange(0, 128)
            tl.store(send_counts + bin_idx, 0, bin_idx < E * WORLD)
    if CLOCKS:
        tl.store(diagnostics + 5 * GRID + pid, _clock(pid))
    for first in tl.range(pid * COMBINE_ROWS, T * (H // 128), GRID * COMBINE_ROWS):
        job = first + tl.arange(0, COMBINE_ROWS)
        enabled = job < T * (H // 128)
        token = job // (H // 128)
        n = (job % (H // 128))[:, None] * 128 + tl.arange(0, 128)[None, :]
        acc = tl.full((COMBINE_ROWS, 128), 0, tl.float32)
        for slot in tl.static_range(TOP):
            ix = token * TOP + slot
            valid = tl.load(ids + ix, enabled, -1) >= 0
            partial = tl.load(
                local_partial + ix.to(tl.int64)[:, None] * H + n, valid[:, None], 0.0
            )
            acc += partial.to(tl.float32) * tl.load(weights + ix, enabled, 0.0)[:, None]
        rounded = acc.to(tl.bfloat16)
        if OUTPUT_SCALE != 1.0:
            rounded = (rounded.to(tl.float32) * OUTPUT_SCALE).to(tl.bfloat16)
        tl.store(out + token[:, None] * H + n, rounded, enabled[:, None])
    if CLOCKS:
        tl.store(diagnostics + 6 * GRID + pid, _clock(pid))
