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

"""One cooperative FlagTree kernel for route, dispatch, INT8 experts and combine.

The three queue consumers are peer-copy CTAs, first GEMM CTAs and second
GEMM CTAs. Ready[b] progresses from zero to one on dispatch, then counts
completed gate/up tiles. The last tile quantizes the block. M32 publishes
block IDs in quantization order. Other layouts use per-block progress
for GEMM2 or recycling the dispatch and SwiGLU buffers.
When the second GEMM consumes the ring too, it counts its readers as well.
GEMM2 partitions the 2048 output columns into two independent stripes.
Each stripe signals all ranks before its own CTAs consume the expert slots.
All per-invocation counters are cleared on device before the grid exits.
"""

from dataclasses import dataclass

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _wait(ptr, expected):
    v = tl.atomic_cas(ptr, -1, -1, sem="acquire")
    while v < expected:
        v = tl.atomic_cas(ptr, -1, -1, sem="acquire")
    tl.debug_barrier()
    return v


@triton.jit
def _sync(ptr, participants):
    tl.debug_barrier()
    tl.atomic_add(ptr, 1, sem="acq_rel")
    _wait(ptr, participants)


@triton.jit
def _fence(sig, rank, slot, EP: tl.constexpr, done, participants):
    tl.debug_barrier()
    # Only the last CTA in this group contacts the peers. A separate counter per
    # phase lets the next phase start while peers drain this one. Reset with
    # CAS so that a sender on the next iteration never loses its arrival.
    ticket = tl.atomic_add(done, 1, sem="acq_rel")
    if ticket == participants - 1:
        peers = tl.arange(0, EP)
        remote = tl.load(sig + peers).to(tl.pointer_type(tl.int32))
        tl.atomic_add(
            remote + slot, tl.full((EP,), 1, tl.int32), sem="release", scope="sys"
        )
        own = tl.load(sig + rank).to(tl.pointer_type(tl.int32)) + slot
        v = tl.atomic_cas(own, EP, 0, sem="acquire", scope="sys")
        while v != EP:
            v = tl.atomic_cas(own, EP, 0, sem="acquire", scope="sys")
        tl.atomic_xchg(done + 1, 1, sem="release")
    _wait(done + 1, 1)


@triton.jit
def init_mailbox(Sig, Pe):
    s = tl.load(Sig + Pe).to(tl.pointer_type(tl.int32))
    tl.store(s + tl.arange(0, 16), 0)


@triton.jit(do_not_specialize=["pe", "t"])
def _publish(
    X,
    Ids,
    TokTab,
    SfTab,
    IdTab,
    pe,
    t,
    EP: tl.constexpr,
    PARTIAL: tl.constexpr,
    WtTab,
    Weights,
    MIRROR: tl.constexpr,
    RELAY: tl.constexpr,
    QB: tl.constexpr,
    PRE_DISPATCHED: tl.constexpr,
    CTAS: tl.constexpr,
):
    pid = tl.program_id(0)
    # Use the static cooperative grid for the remaining peer transfers.
    grid = CTAS if PRE_DISPATCHED else tl.num_programs(0)
    tok = tl.load(TokTab + pe).to(tl.pointer_type(tl.int8))
    if not PRE_DISPATCHED or PARTIAL:
        for task in range(pid, EP * tl.cdiv(t * 8, 256), grid):
            d = task // EP * 256 + tl.arange(0, 256)
            if not PRE_DISPATCHED:
                ids = tl.load(Ids + d, mask=d < t * 8, other=-1).to(tl.int32)
                route = tl.load(IdTab + task % EP).to(tl.pointer_type(tl.int32))
                tl.store(route + pe * t * 8 + d, ids, mask=d < t * 8)
            if PARTIAL:
                weights = tl.load(WtTab + task % EP).to(tl.pointer_type(tl.float32))
                tl.store(
                    weights + pe * t * 8 + d,
                    tl.load(Weights + d, mask=d < t * 8, other=0),
                    mask=d < t * 8,
                )
    if RELAY:
        out = tl.load(WtTab + (pe ^ (EP // 2))).to(tl.pointer_type(tl.float32))
        for o in range(pid * 256, t * 8, grid * 256):
            ix = o + tl.arange(0, 256)
            tl.store(
                out + ix,
                tl.load(Weights + ix, mask=ix < t * 8, other=0),
                mask=ix < t * 8,
            )
    if PRE_DISPATCHED:
        if MIRROR:
            mirror = tl.load(TokTab + (pe ^ (EP // 2))).to(tl.pointer_type(tl.int8))
            for i in range(pid, t, grid):
                off = i * 2048 + tl.arange(0, 2048)
                tl.store(
                    tl.multiple_of(mirror, 16) + t * 2048 + off,
                    tl.load(tl.multiple_of(tok, 16) + off),
                )
    elif QB > 1:
        # One CTA quantizes several rows to coalesce the peer scale stores.
        for base in range(pid * QB, t, grid * QB):
            i = base + tl.arange(0, QB)
            off = i[:, None] * 2048 + tl.arange(0, 2048)[None, :]
            v = tl.load(X + off, mask=i[:, None] < t, other=0).to(tl.float32)
            mx = tl.maximum(tl.max(tl.abs(v), 1), 1e-6)
            inv = tl.div_rn(1.0, mx) * 127.0
            q = libdevice.rint(v * inv[:, None]).to(tl.int8)
            tl.store(tl.multiple_of(tok, 16) + off, q, mask=i[:, None] < t)
            sf = tl.load(SfTab + tl.arange(0, EP)).to(tl.pointer_type(tl.float32))
            tl.store(
                sf[:, None] + pe * t + i[None, :],
                mx[None, :] * (1.0 / 127.0),
                mask=i[None, :] < t,
            )
    else:
        for i in range(pid, t, grid):
            off = i * 2048 + tl.arange(0, 2048)
            v = tl.load(X + off).to(tl.float32)
            mx = tl.maximum(tl.max(tl.abs(v), 0), 1e-6)
            # Reciprocal before scaling reproduces the input quantizer at ties.
            inv = tl.div_rn(1.0, mx) * 127.0
            q = libdevice.rint(v * inv).to(tl.int8)
            tl.store(tl.multiple_of(tok, 16) + off, q)
            if MIRROR:
                mirror = tl.load(TokTab + (pe ^ (EP // 2))).to(tl.pointer_type(tl.int8))
                tl.store(tl.multiple_of(mirror, 16) + t * 2048 + off, q)
            sf = tl.load(SfTab + tl.arange(0, EP)).to(tl.pointer_type(tl.float32))
            tl.store(sf + pe * t + i, mx * (1.0 / 127.0))


@triton.jit
def _route(
    IdTab,
    Counts,
    Routes,
    Desc,
    Flags,
    pe,
    t,
    EP: tl.constexpr,
    M: tl.constexpr,
    SMALL: tl.constexpr,
    STEP: tl.constexpr,
):
    # Descriptor bits 0..7 expert, 8..15 valid rows, 16..31 M-block index.
    CHUNK: tl.constexpr = 64 if SMALL else (512 if M == 64 and EP < 8 else 256)
    MIX: tl.constexpr = 128 if M == 64 and EP < 8 else 64
    BANDS: tl.constexpr = 16 if M == 64 else 4
    E: tl.constexpr = 256 // EP
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    length = t * EP * 8
    ids = tl.load(IdTab + pe).to(tl.pointer_type(tl.int32))
    # Interleave sources so concurrent copies use different links. For
    # striped returns also mix early (direct) and late (partial) tokens.
    band = tl.cdiv(t * 8, MIX * BANDS) * MIX
    limit = band * BANDS * EP if M >= 32 else length
    for i in range(pid * CHUNK, limit, grid * CHUNK):
        rr = i + tl.arange(0, CHUNK)
        if M >= 32:
            seg = rr // (MIX * EP)
            slot = (seg % BANDS) * band + seg // BANDS * MIX + rr % MIX
            ix = (rr // MIX % EP) * (t * 8) + slot
            valid = (rr < limit) & (slot < t * 8)
        else:
            ix = rr
            valid = ix < length
        ex = tl.load(ids + ix, mask=valid, other=-1) - pe * E
        ok = (ex >= 0) & (ex < E)
        loc = tl.atomic_add(
            Counts + (ex & (E - 1)) * STEP,
            tl.full((CHUNK,), 1, tl.int32),
            mask=ok,
            sem="relaxed",
        )
        tl.store(
            Routes + (ex & (E - 1)) * length + loc,
            ix,
            mask=ok & (loc >= 0) & (loc < length),
        )
        if SMALL:
            # Allocate a descriptor immediately on the first row of each
            # block. The copy CTA fills in the final count after the barrier.
            claim = ok & ((loc % M) == 0)
            pos = tl.atomic_add(
                Flags + 3 + tl.full((CHUNK,), 0, tl.int32),
                tl.full((CHUNK,), 1, tl.int32),
                mask=claim,
                sem="relaxed",
            )
            tl.store(
                Desc + pos,
                ex + ((loc // M) << 16),
                mask=claim & (pos >= 0) & (pos < E + tl.cdiv(length, M)),
            )
    _sync(Flags + 2, grid)
    if not SMALL:
        for ex in range(pid, E, grid):
            n = tl.minimum(
                tl.maximum(tl.load(Counts + ex * STEP, cache_modifier=".cg"), 0), length
            )
            if n > 0:
                blocks = tl.cdiv(n, M)
                first = tl.atomic_add(Flags + 3, blocks, sem="relaxed")
                for i in range(0, blocks, 128):
                    j = i + tl.arange(0, 128)
                    rows = tl.minimum(n - j * M, M)
                    tl.store(
                        Desc + first + j,
                        ex + (rows << 8) + (j << 16),
                        mask=(j < blocks) & (first + j < E + tl.cdiv(length, M)),
                    )
        _sync(Flags + 4, grid)


@triton.jit
def _slot(b, CAP: tl.constexpr):
    if CAP:
        return b % CAP
    else:
        return b


@triton.jit
def _copy(
    TokTab,
    SfTab,
    CbTab,
    Counts,
    Routes,
    Desc,
    In,
    Scale,
    Dest,
    Ready,
    pe,
    t,
    blocks,
    cut,
    EP: tl.constexpr,
    M: tl.constexpr,
    NC: tl.constexpr,
    R: tl.constexpr,
    MIRROR: tl.constexpr,
    RELAY: tl.constexpr,
    CAP: tl.constexpr,
    RECYCLE: tl.constexpr,
    PARTIAL: tl.constexpr,
    SMALL: tl.constexpr,
):
    my_sf = tl.load(SfTab + pe).to(tl.pointer_type(tl.float32))
    for b in range(tl.program_id(0), blocks, NC):
        ring = _slot(b, CAP)
        if CAP:
            if b >= CAP:
                _wait(Ready + b - CAP, RECYCLE)
        desc = tl.load(Desc + b, cache_modifier=".cg")
        e = desc & ((256 // EP) - 1)
        n = tl.minimum((desc >> 8) & 255, M)
        j = tl.minimum((desc >> 16) & 65535, (EP * t * 8 - 1) // M)
        if SMALL:
            n = tl.maximum(
                0, tl.minimum(tl.load(Counts + e, cache_modifier=".cg") - j * M, M)
            )
            tl.store(Desc + b, desc + (n << 8))
        r = tl.arange(0, M)
        off = e * EP * t * 8 + j * M
        rid = tl.load(
            Routes + off + r, mask=(r < n) & (j * M + r < EP * t * 8), other=0
        )
        rid = tl.maximum(0, tl.minimum(rid, t * EP * 8 - 1))
        src = rid // (t * 8)
        slot = rid % (t * 8)
        if PARTIAL:
            # Pack only the suffix in the local scratch, skipping one
            # direct prefix for each source up to and including src.
            tmp_row = rid - (src + 1) * cut * 8
            # A direct row uses two consecutive BF16 stripes at the peer.
            # For other rows reuse the same local stripe after each reduce.
            direct = slot < cut * 8
            base = tl.where(
                direct,
                tl.load(CbTab + src) + slot * 4096,
                In.to(tl.int64) + tmp_row * 2048,
            )
            tl.store(Dest + (2 * b) * M + r, base)
            tl.store(Dest + (2 * b + 1) * M + r, base + tl.where(direct, 2048, 0))
        else:
            if RELAY:
                # A peer in the expert's group reduces the cross-group
                # suffix once before forwarding it to the source rank.
                cross = tl.where(slot < cut * 8, 0, (src ^ pe) & (EP // 2))
                src = src ^ cross
                slot += tl.where(cross != 0, t * 8, 0)
            dst = tl.load(CbTab + src) + slot * 4096
            tl.store(Dest + b * M + r, dst)
        tl.store(Scale + b * M + r, tl.load(my_sf + rid // 8))
        for start in tl.range(0, n, R, num_stages=2):
            row = start + tl.arange(0, R)
            tt = (
                tl.load(
                    Routes + off + row,
                    mask=(row < n) & (j * M + row < EP * t * 8),
                    other=0,
                )
                // 8
            )
            tt = tl.maximum(0, tl.minimum(tt, t * EP - 1))
            if MIRROR:
                src_rank = tt // t
                hi = (src_rank ^ pe) & (EP // 2)
                xptr = (
                    tl.load(TokTab + (src_rank ^ hi)).to(tl.pointer_type(tl.int8))
                    + (tt % t + tl.where(hi != 0, t, 0)) * 2048
                )
            else:
                xptr = (
                    tl.load(TokTab + tt // t).to(tl.pointer_type(tl.int8))
                    + (tt % t) * 2048
                )
            xx = tl.arange(0, 2048)
            ptr = tl.max_contiguous(
                tl.multiple_of(xptr[:, None] + xx[None, :], (1, 16)), (1, 16)
            )
            data = tl.load(ptr, mask=row[:, None] < n, other=0)
            tl.store(In + (ring * M + row[:, None]) * 2048 + xx[None, :], data)
        tl.debug_barrier()
        tl.atomic_xchg(Ready + b, 1, sem="release")


@triton.jit
def _dot(
    A,
    B,
    b,
    e,
    j,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    F: tl.constexpr,
    BK: tl.constexpr,
    ST: tl.constexpr,
):
    acc = tl.zeros((M, F), tl.int32)
    for k in tl.range(0, K // BK, num_stages=ST, loop_unroll_factor=1):
        a = tl.make_block_ptr(
            base=A + b * M * K,
            shape=(M, K),
            strides=(K, 1),
            offsets=(0, k * BK),
            block_shape=(M, BK),
            order=(1, 0),
        )
        # A fixed base and a moving column offset keep the asynchronous
        # descriptor valid across prologue, steady state and drain.
        w = tl.make_block_ptr(
            base=B + (e * N + j * F) * K,
            shape=(BK, (K // BK) * F),
            strides=(1, BK),
            offsets=(0, k * F),
            block_shape=(BK, F),
            order=(0, 1),
        )
        x = tle.load(a, is_async=True)
        y = tle.load(w, is_async=True)
        acc = tl.dot(x, y, acc=acc, out_dtype=tl.int32)
    return acc


@triton.jit
def _first(
    In,
    Scale,
    W,
    S,
    H,
    Desc,
    Ready,
    b,
    ring,
    j,
    EP: tl.constexpr,
    M: tl.constexpr,
    F: tl.constexpr,
    BK: tl.constexpr,
    ST: tl.constexpr,
):
    _wait(Ready + b, 1)
    meta = tl.load(Desc + b, cache_modifier=".cg")
    valid = (meta >> 8) & 255
    e = meta & ((256 // EP) - 1)
    if M == 32:
        if valid <= 16:
            # Double the block index to preserve the 32-row pitch.
            # Sharing the full epilogue keeps both paths within the CTA budget.
            half = _dot(In, W, ring * 2, e, j, 16, 1024, 2048, F, BK, ST)
            pair = tl.join(half, tl.zeros((16, F), tl.int32))
            acc = tl.reshape(tl.permute(pair, (2, 0, 1)), (32, F))
        else:
            acc = _dot(In, W, ring, e, j, M, 1024, 2048, F, BK, ST)
    else:
        acc = _dot(In, W, ring, e, j, M, 1024, 2048, F, BK, ST)
    r = b * M + tl.arange(0, M)
    c = e * 1024 + j * F + tl.arange(0, F)
    v = acc.to(tl.float32) * tl.load(Scale + r)[:, None] * tl.load(S + c)[None, :]
    p = tl.reshape(v, (M, F // 16, 2, 8))
    gate, up = tl.split(tl.permute(p, (0, 1, 3, 2)))
    y = tl.reshape(gate * tl.sigmoid(gate) * up, (M, F // 2))
    tl.store(
        H
        + (ring * M + tl.arange(0, M))[:, None] * 512
        + j * (F // 2)
        + tl.arange(0, F // 2)[None, :],
        y.to(tl.bfloat16),
    )


@triton.jit
def _quant(H, Q, QS, Desc, b, ring, output_block, M: tl.constexpr, QR: tl.constexpr):
    n = tl.minimum((tl.load(Desc + b, cache_modifier=".cg") >> 8) & 255, M)
    for rr in range(0, n, QR):
        rows = rr + tl.arange(0, QR)
        cols = tl.arange(0, 512)
        i = (ring * M + rows)[:, None] * 512 + cols[None, :]
        v = tl.load(H + i).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(v), 1), 1e-10)
        scale = amax / 127.0
        # The extremum can round just below 127 before truncation.
        peak = tl.div_rn(amax, scale)
        q = tl.where(
            tl.abs(v) == amax[:, None],
            tl.where(v < 0.0, -peak[:, None], peak[:, None]),
            v * tl.div_rn(1.0, scale)[:, None],
        )
        out = output_block * M + rows
        tl.store(Q + out[:, None] * 512 + cols[None, :], q.to(tl.int8))
        tl.store(QS + out, scale)


@triton.jit
def _second_tile(
    Q,
    QS,
    W,
    S,
    Dest,
    block,
    ring,
    e,
    j,
    k,
    valid,
    M: tl.constexpr,
    F: tl.constexpr,
    BK: tl.constexpr,
    ST: tl.constexpr,
):
    acc = _dot(Q, W, ring, e, j, M, 2048, 512, F, BK, ST)
    r = tl.arange(0, M)
    c = j * F + tl.arange(0, F)
    v = (
        acc.to(tl.float32)
        * tl.load(QS + ring * M + r)[:, None]
        * tl.load(S + e * 2048 + c)[None, :]
    )
    ptr = tl.load(Dest + block * M + r, cache_modifier=".cg").to(
        tl.pointer_type(tl.bfloat16)
    )
    dst = tl.max_contiguous(
        tl.multiple_of(ptr[:, None] + k * F + tl.arange(0, F)[None, :], (1, 8)), (1, 8)
    )
    tl.store(dst, v.to(tl.bfloat16), mask=r[:, None] < valid, cache_modifier=".cg")


@triton.jit
def _second(
    Q,
    QS,
    W,
    S,
    Desc,
    Dest,
    b,
    ring,
    k,
    stripe,
    PARTIAL: tl.constexpr,
    EP: tl.constexpr,
    M: tl.constexpr,
    F: tl.constexpr,
    BK: tl.constexpr,
    ST: tl.constexpr,
):
    desc = tl.load(Desc + b, cache_modifier=".cg")
    e = desc & ((256 // EP) - 1)
    valid = (desc >> 8) & 255
    j = stripe * (1024 // F) + k if PARTIAL else k
    block = (2 * b + stripe) if PARTIAL else b
    if M == 32:
        if valid <= 16:
            # Preserve the original byte offsets for Q, QS and the destination table.
            _second_tile(
                Q, QS, W, S, Dest, block * 2, ring * 2, e, j, k, valid, 16, F, BK, ST
            )
        else:
            _second_tile(Q, QS, W, S, Dest, block, ring, e, j, k, valid, M, F, BK, ST)
    else:
        _second_tile(Q, QS, W, S, Dest, block, ring, e, j, k, valid, M, F, BK, ST)


@triton.jit
def _reduce(Tmp, IdTab, WtTab, CbTab, pe, t, cut, stripe, EP: tl.constexpr, workers):
    C: tl.constexpr = 1024
    ids = tl.load(IdTab + pe).to(tl.pointer_type(tl.int32))
    weights = tl.load(WtTab + pe).to(tl.pointer_type(tl.float32))
    for token in range(tl.program_id(0) + EP * cut, EP * t, workers):
        dst = token % EP
        row = token // EP
        offset = (dst * t + row) * 8
        c = tl.arange(0, C)
        acc = tl.full((C,), 0, tl.float32)
        for s in tl.static_range(8):
            rid = offset + s
            expert = tl.load(ids + rid)
            valid = (expert >= 0) & (expert // (256 // EP) == pe)
            tmp_row = rid - (dst + 1) * cut * 8
            data = tl.load(Tmp + tmp_row * C + c, mask=valid, other=0).to(tl.float32)
            acc += data * tl.where(valid, tl.load(weights + rid), 0.0)
        cb = tl.multiple_of(tl.load(CbTab + dst).to(tl.pointer_type(tl.bfloat16)), 8)
        tl.store(
            cb + ((row - cut) * EP + cut * 8 + pe) * 2048 + stripe * C + c,
            acc.to(tl.bfloat16),
            cache_modifier=".cg",
        )


@triton.jit
def _merge(CbTab, pe, Y, t, cut, EP: tl.constexpr, first, stride):
    cb = tl.multiple_of(tl.load(CbTab + pe).to(tl.pointer_type(tl.bfloat16)), 8)
    WIDTH: tl.constexpr = 1024
    for idx in range(first + cut * 2, t * 2, stride):
        i = idx // (2048 // WIDTH)
        c = idx % (2048 // WIDTH) * WIDTH + tl.arange(0, WIDTH)
        acc = tl.full((WIDTH,), 0, tl.float32)
        for s in tl.static_range(EP):
            acc += tl.load(cb + ((i - cut) * EP + cut * 8 + s) * 2048 + c).to(
                tl.float32
            )
        tl.store(Y + i * 2048 + c, acc.to(tl.bfloat16))


@triton.jit
def _relay(
    CbTab,
    IdTab,
    WtTab,
    Weights,
    In,
    Y,
    cut,
    pe,
    t,
    EP: tl.constexpr,
    first,
    stride,
    SEND: tl.constexpr,
):
    WIDTH: tl.constexpr = 1024
    pid = tl.program_id(0)
    other = pe ^ (EP // 2)
    local = pid >= SEND
    source = tl.where(local, pe, other)
    cb = tl.multiple_of(
        tl.load(CbTab + pe).to(tl.pointer_type(tl.bfloat16)), 8
    ) + tl.where(local, 0, t * 8 * 2048)
    dst = (
        tl.multiple_of(tl.load(CbTab + other).to(tl.pointer_type(tl.bfloat16)), 8)
        + t * 16 * 2048
    )
    own = In.to(tl.pointer_type(tl.float32))
    ids = tl.load(IdTab + pe).to(tl.pointer_type(tl.int32)) + source * t * 8
    weights = tl.where(
        local, Weights, tl.load(WtTab + pe).to(tl.pointer_type(tl.float32))
    )
    # SEND is even. The first SEND CTAs alternate columns, leaving
    # stride - SEND local work slots in the same column stripe.
    start = tl.where(local, first - SEND, pid)
    step = tl.where(local, stride - SEND, SEND)
    start += tl.where(local, 0, cut * (2048 // WIDTH))
    for idx in range(start, t * (2048 // WIDTH), step):
        i = idx // (2048 // WIDTH)
        c = idx % (2048 // WIDTH) * WIDTH + tl.arange(0, WIDTH)
        acc = tl.full((WIDTH,), 0, tl.float32)
        for s in tl.static_range(8):
            r = i * 8 + s
            weight = tl.load(weights + r)
            id = tl.load(ids + r)
            ok = (id >= 0) & (((id >> 7) == (pe // (EP // 2))) | (i < cut))
            data = tl.load(cb + r * 2048 + c, mask=ok, other=0).to(tl.float32)
            acc += tl.where(ok, weight, 0.0) * data
        if local:
            if i < cut:
                tl.store(Y + i * 2048 + c, acc.to(tl.bfloat16))
            else:
                tl.store(own + i * 2048 + c, acc)
        else:
            tl.store(dst + i * 2048 + c, acc.to(tl.bfloat16), cache_modifier=".cg")


@triton.jit
def _finish(CbTab, pe, In, Y, t, cut, first, stride):
    WIDTH: tl.constexpr = 1024
    src = (
        tl.multiple_of(tl.load(CbTab + pe).to(tl.pointer_type(tl.bfloat16)), 8)
        + t * 16 * 2048
    )
    own = In.to(tl.pointer_type(tl.float32))
    for idx in range(cut * 2048 + first * WIDTH, t * 2048, stride * WIDTH):
        col = idx + tl.arange(0, WIDTH)
        v = tl.load(own + col) + tl.load(src + col).to(tl.float32)
        tl.store(Y + col, v.to(tl.bfloat16))


@triton.jit
def _combine(CbTab, pe, Ids, Weights, Y, t, first, stride):
    WIDTH: tl.constexpr = 1024
    cb = tl.multiple_of(tl.load(CbTab + pe).to(tl.pointer_type(tl.bfloat16)), 8)
    for idx in range(first, t * 2, stride):
        i = idx // (2048 // WIDTH)
        c = idx % (2048 // WIDTH) * WIDTH + tl.arange(0, WIDTH)
        acc = tl.full((WIDTH,), 0, tl.float32)
        for s in tl.static_range(8):
            r = i * 8 + s
            weight = tl.load(Weights + r)
            id = tl.load(Ids + r)
            ok = id >= 0
            data = tl.load(cb + r * 2048 + c, mask=ok, other=0).to(tl.float32)
            acc += tl.where(ok, weight, 0.0) * data
        tl.store(Y + i * 2048 + c, acc.to(tl.bfloat16))


@triton.jit(do_not_specialize=["pe", "t"])
def stream_moe(
    X,
    Ids,
    Weights,
    W1,
    S1,
    W2,
    S2,
    Y,
    TokTab,
    SfTab,
    IdTab,
    CbTab,
    Sig,
    WtTab,
    Counts,
    Routes,
    Desc,
    In,
    Scale,
    Dest,
    H,
    Q,
    QS,
    Ready,
    Flags,
    pe,
    t,
    EP: tl.constexpr,
    M: tl.constexpr,
    CTAS: tl.constexpr,
    NC: tl.constexpr,
    NG: tl.constexpr,
    R: tl.constexpr,
    SMALL: tl.constexpr,
    MIRROR: tl.constexpr,
    RELAY: tl.constexpr,
    PARTIAL: tl.constexpr,
    CAP: tl.constexpr,
    DIRECT: tl.constexpr,
    STEP: tl.constexpr,
    PRE_DISPATCHED: tl.constexpr,
):
    F1: tl.constexpr = 128
    F2: tl.constexpr = 256 if M == 16 else 128
    K1: tl.constexpr = 256 if M == 16 else 128
    ST: tl.constexpr = 2 if M == 16 else 3
    # Four rows keep the M32 completion queue and three-stage dot within
    # six resident CTAs per compute unit, even when copy groups use eight.
    QR: tl.constexpr = 4 if M == 32 else R
    # Lend one tile to each of these GEMM2 workers during pipeline fill.
    HELPERS: tl.constexpr = 0 if CAP else 24
    tl.static_assert(CAP > 0 or NC + NG + HELPERS <= CTAS - 3)
    # Completion-order consumption requires a distinct storage slot per block.
    tl.static_assert(M != 32 or CAP == 0)
    N1: tl.constexpr = 1024 // F1
    N2: tl.constexpr = 2048 // F2
    TILES: tl.constexpr = N2 // 2
    tl.static_assert(CTAS % 2 == 0 and CTAS > 4 and N2 % 2 == 0)
    tl.static_assert(0 < NC and 0 < NG and NC + NG <= CTAS)
    tl.static_assert(not CAP or CAP >= CTAS)
    tl.static_assert(not PARTIAL or (NC + NG == CTAS and CAP > 0))
    # The last two CTAs are both in stripe 0. Ring recycling needs
    # at least one initial reader in each stripe before Copy can finish.
    SEND: tl.constexpr = 40
    tl.static_assert(not RELAY or (NC + NG <= CTAS - 3 and CAP > 0))
    tl.static_assert(not RELAY or (SEND % 2 == 0 and CTAS - 2 > SEND))
    pid = tl.program_id(0)

    QB: tl.constexpr = 8 if PARTIAL else (4 if RELAY else 1)
    cut = t * DIRECT // 8
    _publish(
        X,
        Ids,
        TokTab,
        SfTab,
        IdTab,
        pe,
        t,
        EP,
        PARTIAL,
        WtTab,
        Weights,
        MIRROR,
        RELAY,
        QB,
        PRE_DISPATCHED,
        CTAS,
    )
    _fence(Sig, pe, 0, EP, Flags, CTAS)
    _route(IdTab, Counts, Routes, Desc, Flags, pe, t, EP, M, SMALL, STEP)
    blocks = tl.minimum(
        tl.load(Flags + 3, cache_modifier=".cg"), 256 // EP + tl.cdiv(t * EP * 8, M)
    )

    # Copy workers join GEMM1 after dispatch. GEMM1 workers in turn join
    # GEMM2. The earliest unfinished producer always has a resident CTA.
    if pid < NC:
        _copy(
            TokTab,
            SfTab,
            CbTab,
            Counts,
            Routes,
            Desc,
            In,
            Scale,
            Dest,
            Ready,
            pe,
            t,
            blocks,
            cut,
            EP,
            M,
            NC,
            R,
            MIRROR,
            RELAY,
            CAP,
            N1 + 2 if PARTIAL else N1 + N2 + 2,
            PARTIAL,
            SMALL,
        )
    if pid < NC + NG + HELPERS:
        tile = tl.atomic_add(Flags + 10, 1, sem="relaxed")
        while tile < blocks * N1:
            b = tile // N1
            ring = _slot(b, CAP)
            _first(
                In, Scale, W1, S1, H, Desc, Ready, b, ring, tile % N1, EP, M, F1, K1, ST
            )
            tl.debug_barrier()
            if tl.atomic_add(Ready + b, 1, sem="acq_rel") == N1:
                # PARTIAL retains Q for both stripes while recycling In and H.
                _quant(H, Q, QS, Desc, b, ring, b if PARTIAL else ring, M, QR)
                if PARTIAL:
                    if b + CAP < blocks:
                        tl.debug_barrier()
                        tl.atomic_xchg(Ready + b, N1 + 2, sem="release")
                else:
                    tl.debug_barrier()
                    if M == 32:
                        # One ticket per quantized block. Publish b+1 so zero
                        # remains empty. Both output stripes read the same list.
                        ticket = tl.atomic_add(Flags + 13, 1, sem="relaxed")
                        tl.atomic_xchg(Ready + blocks + ticket, b + 1, sem="release")
                    else:
                        tl.atomic_xchg(Ready + b, N1 + 2, sem="release")
            # Helpers return before claiming another ticket.
            if pid < NC + NG:
                tile = tl.atomic_add(Flags + 10, 1, sem="relaxed")
            else:
                tile = blocks * N1

    if PARTIAL:
        # Reuse the input allocation for one stripe at a time. After all
        # first-stripe reductions, the last EARLY CTAs can combine while
        # the others reuse the scratch for the remaining 1024 columns.
        EARLY: tl.constexpr = 8
        tl.static_assert(CTAS > EARLY)
        scratch = In.to(tl.pointer_type(tl.bfloat16))
        _sync(Flags + 5, CTAS)
        second = pid < CTAS - EARLY
        for part in range(0, tl.where(second, 2, 1)):
            workers = CTAS - part * EARLY
            for tile in range(pid, blocks * TILES, workers):
                b = tile // TILES
                _second(
                    Q,
                    QS,
                    W2,
                    S2,
                    Desc,
                    Dest,
                    b,
                    b,
                    tile % TILES,
                    part,
                    True,
                    EP,
                    M,
                    F2,
                    128,
                    ST,
                )
            _sync(Flags + 16 + part, workers)
            _reduce(scratch, IdTab, WtTab, CbTab, pe, t, cut, part, EP, workers)
            if part == 0:
                _sync(Flags + 18, CTAS)
        stripe = second.to(tl.int32)
        count = tl.where(second, CTAS - EARLY, EARLY)
        member = tl.where(second, pid, pid - (CTAS - EARLY))
    else:
        # Alternate CTAs so both queues have initial GEMM2 workers, even
        # when producers are waiting to recycle the ring. Move the final
        # CTA to stripe 0 to give it a head start on the peer fence.
        stripe = tl.where(pid == CTAS - 1, 0, pid % 2)
        count = tl.where(stripe == 0, CTAS // 2 + 1, CTAS // 2 - 1)
        member = tl.where(pid == CTAS - 1, CTAS // 2, pid // 2)
        queue = Flags + 11 + stripe
        tile = tl.atomic_add(queue, 1, sem="relaxed")
        while tile < blocks * TILES:
            b = tile // TILES
            if M == 32:
                b = _wait(Ready + blocks + b, 1) - 1
            else:
                _wait(Ready + b, N1 + 2)
            _second(
                Q,
                QS,
                W2,
                S2,
                Desc,
                Dest,
                b,
                _slot(b, CAP),
                tile % TILES + stripe * TILES,
                0,
                False,
                EP,
                M,
                F2,
                128,
                ST,
            )
            if CAP:
                if b + CAP < blocks:
                    tl.debug_barrier()
                    tl.atomic_add(Ready + b, 1, sem="acq_rel")
            tile = tl.atomic_add(queue, 1, sem="relaxed")

    # A team only reads the columns it has published. Each rank sends a
    # signal even for an empty queue. Slots 1/2 and 3/4 are stripe-local.
    _fence(Sig, pe, 1 + stripe, EP, Flags + 6 + 2 * stripe, count)
    first = member * 2 + stripe
    stride = count * 2
    if RELAY:
        # Every block has finished GEMM1 before either stripe can reach
        # this point. The other stripe's GEMM2 reads Q, never In.
        _relay(CbTab, IdTab, WtTab, Weights, In, Y, cut, pe, t, EP, first, stride, SEND)
        _fence(Sig, pe, 3 + stripe, EP, Flags + 20 + 2 * stripe, count)
        _finish(CbTab, pe, In, Y, t, cut, first, stride)
    elif PARTIAL:
        _combine(CbTab, pe, Ids, Weights, Y, cut, first, stride)
        _merge(CbTab, pe, Y, t, cut, EP, first, stride)
    else:
        _combine(CbTab, pe, Ids, Weights, Y, t, first, stride)

    # The other stripe may still need Ready after our own peer fence.
    # Reclaim shared progress counters only at the last local departure.
    if tl.atomic_add(Flags + 15, 1, sem="acq_rel") == CTAS - 1:
        tl.store(Counts + tl.arange(0, 256 // EP) * STEP, 0)
        stop = blocks * (2 if M == 32 else 1)
        for i in range(0, stop, 128):
            ix = i + tl.arange(0, 128)
            tl.store(Ready + ix, 0, mask=ix < stop)
        tl.store(Flags + tl.arange(0, 32), 0)


@dataclass(frozen=True)
class _Schedule:
    rows: int
    grid: int
    copy_workers: int
    first_workers: int
    vector_rows: int
    small_route: bool = False
    mirror: bool = False
    relay: bool = False
    rank_reduce: bool = False
    direct_eighths: int = 0

    @property
    def ring_blocks(self) -> int:
        if self.relay:
            return 2048
        return 1024 if self.rank_reduce else 0

    @property
    def count_stride(self) -> int:
        # Independent cache lines keep high-contention expert counters apart.
        return 32 if self.rows >= 32 else 1

    @property
    def weight_tiles(self) -> tuple[tuple[int, int], tuple[int, int]]:
        # Keep the MMA operand of each stage contiguous in HBM.
        return ((128, 256), (256, 128)) if self.rows == 16 else ((128, 128), (128, 128))


def schedule(config) -> _Schedule:
    ep, tokens = config.num_ranks, config.tokens
    if (
        (config.hidden_size, config.intermediate_size, config.num_experts, config.topk)
        != (2048, 512, 256, 8)
        or ep not in (2, 4, 8)
        or not 1 <= tokens <= 16384
    ):
        raise NotImplementedError(
            "Fused PPU MegaMoE requires H=2048, I=512, E=256, topk=8, "
            "EP=2/4/8 and 1..16384 tokens per rank"
        )
    # More ranks mean more routes per local expert. Trade M padding against
    # weight reuse, reserving enough CTAs for each concurrent consumer.
    if tokens <= {2: 192, 4: 88, 8: 32}[ep]:
        return _Schedule(16, 120, 20, 72, 4, small_route=tokens <= 8)
    if tokens <= 512:
        if ep == 8:
            if tokens <= 128:
                return _Schedule(32, 120, 16, 60, 4)
            return _Schedule(32, 120, 12, 56, 4, mirror=True)
        if tokens <= 256:
            return _Schedule(32, 120, 8 if ep == 2 else 12, 64, 4)
        return _Schedule(32, 120, 8, 60 if ep == 2 else 64, 8)
    if ep == 8:
        return _Schedule(64, 80, 12, 36, 8, relay=True, direct_eighths=1)
    # Send at most a quarter (EP2) or half (EP4) of rows while GEMM2
    # is running. Other rows return one partial sum per expert rank.
    return _Schedule(64, 80, 12, 68, 8, rank_reduce=True, direct_eighths=ep)


@triton.jit
def _tile_weights(Source, Packed, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # [expert, n, k] -> [expert, n//BN, k//BK, BN, BK]
    index = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    tile = index // (BN * BK)
    row = tile // (K // BK) * BN + index // BK % BN
    col = tile % (K // BK) * BK + index % BK
    tl.store(Packed + index, tl.load(Source + row * K + col))


def _weight_shape(experts, n, k, tile):
    bn, bk = tile
    return (experts, n // bn, k // bk, bn, bk)


def check_tensor(name, tensor, shape, dtype, device):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.shape != shape
        or tensor.device != device
        or tensor.dtype != dtype
        or not tensor.is_contiguous()
        or tensor.data_ptr() % 16
    ):
        raise ValueError(
            f"{name} must be a 16-byte aligned contiguous {dtype} tensor of shape {shape} on {device}"
        )
    if tensor.requires_grad:
        raise NotImplementedError("MegaMoE only supports inference")


@triton.jit
def _pack_rows(
    source,
    target,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    SIZE: tl.constexpr,
    GRANULARITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = offsets // WIDTH % ROWS
    half = ROWS // 2
    chunk = row // GRANULARITY
    original_row = chunk // 2 * GRANULARITY + row % GRANULARITY + chunk % 2 * half
    source_offset = (
        offsets // (ROWS * WIDTH) * ROWS * WIDTH
        + original_row * WIDTH
        + offsets % WIDTH
    )
    tl.store(
        target + offsets,
        tl.load(source + source_offset, mask=offsets < SIZE, other=0),
        mask=offsets < SIZE,
    )


def pack_gate_up_rows(weight: torch.Tensor) -> torch.Tensor:
    """Pack static N-major gate/up weights or channel scales with Triton."""
    if (
        weight.ndim != 3
        or any(size == 0 for size in weight.shape)
        or weight.shape[1] % 2
    ):
        raise ValueError("gate/up input must be rank 3 with an even row count")
    granularity = 8
    if weight.shape[1] // 2 % granularity:
        raise ValueError("gate/up half must be divisible by 8")
    if weight.requires_grad:
        raise NotImplementedError(
            "weight packing only supports inference without autograd"
        )
    if weight.device.type != "cuda" or not weight.is_contiguous():
        raise ValueError("gate/up input must be a contiguous CUDA/PPU tensor")
    if weight.dtype not in (torch.int8, torch.float32):
        raise TypeError("gate/up input must use INT8 weights or FP32 channel scales")
    with torch.cuda.device(weight.device):
        output = torch.empty_like(weight)
        _pack_rows[(triton.cdiv(weight.numel(), 256),)](
            weight,
            output,
            weight.shape[1],
            weight.shape[2],
            weight.numel(),
            granularity,
            256,
        )
        return output


def tile_weights(context, w1: torch.Tensor, w2: torch.Tensor):
    """Tile INT8 weights once. Apply pack_gate_up_rows to W1 and S1 first."""
    packed = []
    e = 256 // context.config.num_ranks
    with torch.cuda.device(context.device):
        for name, w, n, k, tile in (
            ("W1", w1, 1024, 2048, context.weight_tiles[0]),
            ("W2", w2, 2048, 512, context.weight_tiles[1]),
        ):
            check_tensor(name, w, (e, n, k), torch.int8, context.device)
            target = torch.empty(
                _weight_shape(e, n, k, tile), device=context.device, dtype=torch.int8
            )
            _tile_weights[(target.numel() // 1024,)](w, target, k, *tile)
            packed.append(target)
    return tuple(packed)


def _check_inputs(context, x, weights, ids):
    t = context.config.tokens
    if not isinstance(ids, torch.Tensor) or ids.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise TypeError("topk_ids must be INT32 or INT64")
    for name, tensor, shape, dtype in (
        ("hidden_states", x, (t, 2048), torch.bfloat16),
        ("topk_weights", weights, (t, 8), torch.float32),
        ("topk_ids", ids, (t, 8), ids.dtype),
    ):
        check_tensor(name, tensor, shape, dtype, context.device)


def launch_pre_dispatch(context, x, weights, ids):
    _check_inputs(context, x, weights, ids)
    plan = context.schedule
    tok, sf, routes, _, _, wt = context.tables
    rows = 8 if plan.rank_reduce else (4 if plan.relay else 1)
    with torch.cuda.device(context.device):
        # Only input publication moves outside the main kernel. Mirror and
        # combine-weight transfers remain part of dispatch on every path.
        _publish[(plan.grid,)](
            x,
            ids,
            tok,
            sf,
            routes,
            context.config.rank,
            context.config.tokens,
            EP=context.config.num_ranks,
            PARTIAL=False,
            WtTab=wt,
            Weights=weights,
            MIRROR=False,
            RELAY=False,
            QB=rows,
            PRE_DISPATCHED=False,
            CTAS=plan.grid,
            num_warps=4,
            num_stages=1,
        )


def launch_megamoe(context, x, w1, s1, w2, s2, weights, ids, pre_dispatched):
    plan = context.schedule
    t, ep = context.config.tokens, context.config.num_ranks
    e = 256 // ep
    _check_inputs(context, x, weights, ids)
    for name, tensor, shape, dtype in (
        ("W1", w1, _weight_shape(e, 1024, 2048, context.weight_tiles[0]), torch.int8),
        ("S1", s1, (e, 1024, 1), torch.float32),
        ("W2", w2, _weight_shape(e, 2048, 512, context.weight_tiles[1]), torch.int8),
        ("S2", s2, (e, 2048, 1), torch.float32),
    ):
        check_tensor(name, tensor, shape, dtype, context.device)
    with torch.cuda.device(context.device):
        stream_moe[(plan.grid,)](
            x,
            ids,
            weights,
            w1,
            s1,
            w2,
            s2,
            context.output,
            *context.tables,
            *context.scratch,
            context.config.rank,
            t,
            EP=ep,
            M=plan.rows,
            CTAS=plan.grid,
            NC=plan.copy_workers,
            NG=plan.first_workers,
            R=plan.vector_rows,
            SMALL=plan.small_route,
            MIRROR=plan.mirror,
            RELAY=plan.relay,
            PARTIAL=plan.rank_reduce,
            CAP=plan.ring_blocks,
            DIRECT=plan.direct_eighths,
            STEP=plan.count_stride,
            PRE_DISPATCHED=pre_dispatched,
            num_warps=4,
            num_stages=1,
            launch_cooperative_grid=True,
        )
    return context.output
