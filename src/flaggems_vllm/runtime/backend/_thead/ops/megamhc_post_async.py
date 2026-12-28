# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""PPU post mixing with lane-local asynchronous BF16 copies."""

import triton
import triton.language as tl
from triton.experimental.tle import language as tle


@triton.jit
def _copy_16(dst, src):
    tl.inline_asm_elementwise(
        "cp.async.cg.shared.global [$1], [$2], 16, 16; mov.u32 $0, 0;",
        "=r,r,l,~{memory}",
        (dst, src.to(tl.uint64)),
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _issue(
    X, Residual, shared, lane, row_start, tile, slot, H: tl.constexpr, R: tl.constexpr
):
    row = row_start + lane // 32 + (tile // (H // 256)) * 2
    h = (lane % 32) * 8 + (tile % (H // 256)) * 256
    offset = lane * 8 + slot * (R + 1) * 512
    address = tle.gpu.local_ptr(shared, (offset,)).to(tl.uint64).to(tl.uint32)
    _copy_16(address, X + row * H + h)
    for src in tl.static_range(R):
        _copy_16(address + (src + 1) * 1024, Residual + (row * R + src) * H + h)
    tl.inline_asm_elementwise(
        "cp.async.commit_group; mov.u32 $0, 0;",
        "=r,~{memory}",
        (),
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait(lane, PENDING: tl.constexpr):
    if PENDING == 1:
        code: tl.constexpr = "cp.async.wait_group 1; mov.u32 $0, 0;"
    else:
        code: tl.constexpr = "cp.async.wait_group 0; mov.u32 $0, 0;"
    # Produce a lane-local dependency between the async wait and shared loads.
    return tl.inline_asm_elementwise(
        code,
        "=r,r,~{memory}",
        (lane,),
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _read_16(address):
    packed = tl.inline_asm_elementwise(
        "ld.shared.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        (address,),
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=False,
        pack=1,
    )
    result = ()
    for word in tl.static_range(4):
        result += (
            (packed[word] << 16).to(tl.float32, bitcast=True),
            (packed[word] & 0xFFFF0000).to(tl.float32, bitcast=True),
        )
    return result


@triton.jit
def _pack_pair(lo, hi):
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        "=r,f,f",
        (lo, hi),
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _store_16(address, words):
    tl.inline_asm_elementwise(
        "ppu.st.global.wt.v4.b32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;",
        "=r,l,r,r,r,r,~{memory}",
        (address.to(tl.uint64),) + words,
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def post_async(
    X,
    Residual,
    Post,
    Comb,
    NewResidual,
    SumSq,
    shared,
    row_start,
    stride_t,
    stride_src,
    stride_dst,
    H: tl.constexpr,
    R: tl.constexpr,
    ROWS: tl.constexpr,
):
    # One warp owns each row. Each lane reads and refills its own 16-byte slot.
    TILES: tl.constexpr = (ROWS // 2) * (H // 256)
    lane = tl.arange(0, 64)
    _issue(X, Residual, shared, lane, row_start, 0, 0, H, R)
    if TILES > 1:
        _issue(X, Residual, shared, lane, row_start, 1, 1, H, R)
    zeros = tl.full((64,), 0, tl.float32)
    post = ()
    comb = ()
    sq = ()
    for _ in tl.static_range(R):
        post += (zeros,)
        for _ in tl.static_range(R):
            comb += (zeros,)
    for _ in tl.static_range(8):
        sq += (zeros,)

    for tile in tl.range(TILES, loop_unroll_factor=1):
        row = row_start + lane // 32 + (tile // (H // 256)) * 2
        h_start = tile % (H // 256) * 256
        h = h_start + lane % 32 * 8
        if h_start == 0:
            post = ()
            comb = ()
            for dst in tl.static_range(R):
                post += (tl.load(Post + row * R + dst),)
                for src in tl.static_range(R):
                    comb += (
                        tl.load(
                            Comb + row * stride_t + src * stride_src + dst * stride_dst
                        ),
                    )
        if tile + 1 < TILES:
            waited = _wait(lane, 1)
        else:
            waited = _wait(lane, 0)
        tl.debug_barrier()
        offset = lane * 8 + (tile % 2) * (R + 1) * 512
        # Keep the TLE allocation live across the loop so compiler-generated
        # shared scratch cannot overlap either copy slot.
        address = (
            tle.gpu.local_ptr(shared, (offset,)).to(tl.uint64).to(tl.uint32) + waited
        )
        x = _read_16(address)
        residuals = ()
        for src in tl.static_range(R):
            residuals += (_read_16(address + (src + 1) * 1024),)
        # Refill the consumed slot while computing on the registers. Keep
        # the next row pair in flight across the boundary.
        tl.debug_barrier()
        if tile + 2 < TILES:
            _issue(X, Residual, shared, lane, row_start, tile + 2, tile % 2, H, R)
        for dst in tl.static_range(R):
            rounded = ()
            next_sq = ()
            for i in tl.static_range(0, 8, 2):
                lo = post[dst] * x[i]
                hi = post[dst] * x[i + 1]
                for src in tl.static_range(R):
                    weight = comb[dst * R + src]
                    lo = tl.fma(weight, residuals[src][i], lo)
                    hi = tl.fma(weight, residuals[src][i + 1], hi)
                packed = _pack_pair(lo, hi)
                rounded += (packed,)
                lo = (packed << 16).to(tl.float32, bitcast=True)
                hi = (packed & 0xFFFF0000).to(tl.float32, bitcast=True)
                next_sq += (
                    tl.fma(lo, lo, sq[i]),
                    tl.fma(hi, hi, sq[i + 1]),
                )
            sq = next_sq
            _store_16(NewResidual + (row * R + dst) * H + h, rounded)
        if h_start + 256 == H:
            total = ((sq[0] + sq[4]) + (sq[2] + sq[6])) + (
                (sq[1] + sq[5]) + (sq[3] + sq[7])
            )
            value = tl.sum(total.reshape((2, 32)), 1)
            tl.store(
                SumSq + row_start + tile // (H // 256) * 2 + tl.arange(0, 2), value
            )
            sq = ()
            for _ in tl.static_range(8):
                sq += (zeros,)
