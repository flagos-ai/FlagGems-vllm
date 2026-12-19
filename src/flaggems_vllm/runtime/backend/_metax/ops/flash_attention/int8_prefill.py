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

"""C550 paged D128 causal attention with block-broadcast K/V descales."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._metax.ops.flash_attention.common import (
    compact_ragged_tile_coords,
    tn_compile_scenario,
)
from flaggems_vllm.runtime.backend._metax.ops.flash_attention.direct import (
    flash_varlen_int8_fwd_kernel,
)


@triton.jit
def _pack_prefill_kv(
    K,
    V,
    KP,
    VP,
    TABLE,
    USED,
    CUQ,
    N: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    PAGE: tl.constexpr,
    TS: tl.constexpr,
    PK: tl.constexpr,
    SK: tl.constexpr,
    HK: tl.constexpr,
    PV: tl.constexpr,
    SV: tl.constexpr,
    HV: tl.constexpr,
    W: tl.constexpr,
    MIXED: tl.constexpr,
):
    TB: tl.constexpr = 64
    h = tl.program_id(0)
    tile = tl.program_id(1)
    b = tl.program_id(2)
    if MIXED:
        if tl.load(CUQ + b + 1) - tl.load(CUQ + b) == 1:
            return
    nk = tl.load(USED + b)
    if tile * TB >= nk:
        return
    d = tl.arange(0, D)
    n = tile * TB + tl.arange(0, TB)
    p = tl.load(TABLE + b * TS + n // PAGE, n < nk, 0).to(tl.int64)
    k = tl.load(
        K + (p * PK + (n % PAGE) * SK + h * HK)[:, None] + d[None, :],
        n[:, None] < nk,
        0,
    )
    v = tl.load(
        V + (p * PV + (n % PAGE) * SV + h * HV)[:, None] + d[None, :],
        n[:, None] < nk,
        0,
    )
    i = ((b * H + h) * N + tile * TB) * D
    tl.store(KP + i + tl.arange(0, TB)[:, None] * D + d[None, :], k)
    # Store each lane's eight FP16 elements in one 16-byte vector.
    # A single-wave CTA consumes the two 32-token halves independently.
    # A four-wave CTA groups them by feature block instead.
    values = tl.reshape(v.to(tl.float16), (2, 2, 4, 4, 8 // W, W, 16))
    if W == 1:
        packed = tl.permute(values, (0, 4, 5, 2, 6, 1, 3))
    else:
        packed = tl.permute(values, (4, 0, 5, 2, 6, 1, 3))
    tl.store(VP + i + tl.arange(0, TB * D), tl.reshape(packed, (TB * D,)))


@triton.jit
def _prefill(
    Q,
    K,
    V,
    O,
    CUQ,
    USED,
    QS,
    KS,
    VS,
    SQ: tl.constexpr,
    HQ: tl.constexpr,
    SO: tl.constexpr,
    HO: tl.constexpr,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    Q2: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    V0: tl.constexpr,
    V1: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    MAXK: tl.constexpr,
    SCALE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    W: tl.constexpr,
    COMPACT: tl.constexpr,
):
    h = tl.program_id(0)
    b = tl.program_id(1)
    tile = tl.num_programs(2) - 1 - tl.program_id(2)
    if COMPACT:
        tile, b, active = compact_ragged_tile_coords(tile, CUQ, B, M)
        if not active:
            return
    first = tl.load(CUQ + b)
    nq = tl.load(CUQ + b + 1) - first
    if tile * M >= nq:
        return
    if COMPACT:
        if nq == 1:
            return
    nk = tl.load(USED + b)
    kh = h // 4
    m = tile * M + tl.arange(0, M)
    d = tl.arange(0, 128)
    q = tl.load(Q + (first + m[:, None]) * SQ + h * HQ + d[None, :], m[:, None] < nq, 0)
    qs = tl.load(QS + b * Q0 + h * Q1 + tile * M // 128 * Q2)
    ks = tl.load(KS + b * K0 + kh * K1, nk > 0, 0.0)
    vs = tl.load(VS + b * V0 + kh * V1, nk > 0, 0.0)
    factor = qs * (SCALE * 1.4426950408889634) * ks
    mx = tl.full((M,), -float("inf"), tl.float32)
    # Keep one denominator per position within a KV tile. This delays
    # the cross-warp sum until the last tile, retaining FP32 arithmetic.
    z = tl.full((N, M), 0.0, tl.float32)
    acc = tl.full((128, M), 0.0, tl.float32)
    base = (b * H + kh) * MAXK * 128
    end = tl.cdiv(tl.maximum(0, tl.minimum(nk, nk - nq + (tile + 1) * M)), N)
    full = tl.maximum(0, nk - nq + tile * M + 1) // N
    # Same FP16 probability error bound as the general INT8 kernel.
    extra = 128.0 * tl.abs(vs) * (2.0**-11 + nk * 2.0**-25) > 0.01
    for phase in tl.static_range(2):
        lo = 0 if phase == 0 else full
        hi = full if phase == 0 else end
        for j in range(lo, hi):
            n = tl.arange(0, N)
            k = tl.load(K + base + j * N * 128 + n[:, None] * 128 + d[None, :])
            raw = tl.dot(k, tl.trans(q), out_dtype=tl.int32)
            x = raw.to(tl.float32) * factor
            if phase == 1:
                x = tl.where(
                    ((j * N + n[:, None]) <= m[None, :] + nk - nq)
                    & ((j * N + n[:, None]) < nk),
                    x,
                    -float("inf"),
                )
            mm = tl.maximum(mx, tl.max(x, 0))
            safe = tl.where(mm == -float("inf"), 0.0, mm) if phase == 1 else mm
            p = tl.exp2(x - safe[None, :])
            a = tl.exp2(mx - safe)
            mx = mm
            z = z * a[None, :] + p
            v0 = tl.load(V + base + j * N * 128 + tl.arange(0, N * 128))
            # Undo the pack permutation directly into the [D,N] dot operand.
            packed = tl.reshape(v0, (8 // W, N // 32, W, 4, 16, 2, 4))
            v = tl.reshape(tl.permute(packed, (0, 2, 4, 1, 5, 3, 6)), (128, N))
            ph = p.to(tl.float16)
            acc = tl.dot(v, ph, acc * a[None, :])
            if extra:
                pl = (p - ph.to(tl.float32)).to(tl.float16)
                acc += tl.dot(v, pl)
    den = tl.sum(z, 0)
    result = tl.trans(acc) / tl.where(den > 0, den, 1.0)[:, None] * vs
    tl.store(
        O + (first + m[:, None]) * SO + h * HO + d[None, :], result, m[:, None] < nq
    )


@triton.jit
def _decode_single(
    Q,
    K,
    V,
    TMP,
    STATS,
    CUQ,
    USED,
    TABLE,
    QS,
    KS,
    VS,
    sq: tl.constexpr,
    hq: tl.constexpr,
    sk: tl.constexpr,
    hk: tl.constexpr,
    pk: tl.constexpr,
    sv: tl.constexpr,
    hv: tl.constexpr,
    pv: tl.constexpr,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    ks0: tl.constexpr,
    ks1: tl.constexpr,
    vs0: tl.constexpr,
    vs1: tl.constexpr,
    ts: tl.constexpr,
    batch: tl.constexpr,
    heads: tl.constexpr,
    scale: tl.constexpr,
    splits: tl.constexpr,
    BN: tl.constexpr,
):
    b = tl.program_id(1)
    first = tl.load(CUQ + b)
    if tl.load(CUQ + b + 1) - first != 1:
        return
    # The general kernel indexes partials by absolute query offset.
    # Rebase just the stores so this one live row lands at batch index b.
    shift = (b - first).to(tl.int64)
    flash_varlen_int8_fwd_kernel(
        Q,
        K,
        V,
        TMP + shift * heads * 128,
        STATS + shift,
        CUQ,
        None,
        USED,
        TABLE,
        QS,
        KS,
        VS,
        None,
        sq,
        hq,
        sk,
        hk,
        pk,
        sv,
        hv,
        pv,
        heads * 128,
        128,
        qs0,
        qs1,
        0,
        ks0,
        ks1,
        0,
        vs0,
        vs1,
        0,
        ts,
        0,
        batch,
        4,
        128,
        128,
        16,
        True,
        True,
        -1,
        -1,
        0.0,
        scale,
        False,
        True,
        splits,
        batch * heads * 128,
        2 * batch * heads,
        False,
        batch,
        False,
        True,
        16,
        BN,
        False,
        False,
    )


@triton.jit
def _merge_single(
    TMP,
    STATS,
    CUQ,
    O,
    B: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    SO: tl.constexpr,
    HO: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    token = tl.load(CUQ + b)
    if tl.load(CUQ + b + 1) - token != 1:
        return
    j = tl.arange(0, S)
    d = tl.arange(0, 128)
    idx = (j * 2 * H + h) * B + b
    m = tl.load(STATS + idx)
    den = tl.load(STATS + idx + B * H)
    mx = tl.max(m, 0)
    w = tl.exp2(m - tl.where(mx == -float("inf"), 0.0, mx))
    z = tl.sum(w * den, 0)
    v = tl.load(TMP + ((j[:, None] * B + b) * H + h) * 128 + d[None, :])
    out = tl.sum(v * w[:, None], 0) / tl.where(z > 0, z, 1.0)
    tl.store(O + token * SO + h * HO + d, out)


def launch_d128_prefill(
    q, k, v, out, cuq, used, table, qs, ks, vs, max_q, max_k, scale, compact
):
    """Launch on the current device for page-16, four-way GQA without LSE."""
    total, heads, dim = q.shape
    batch = cuq.numel() - 1
    kv_heads = k.shape[-2]
    # With enough active queries a single wave per 32x32 tile avoids
    # cross-wave softmax reductions. Small grids benefit from more waves.
    warps, tile = (1, 32) if total >= 2048 else (4, 64)
    tiles = (
        triton.cdiv(total, tile) + batch - 1 if compact else triton.cdiv(max_q, tile)
    )
    shape = (batch, kv_heads, max_k, dim)
    kp = torch.empty(shape, device=q.device, dtype=torch.int8)
    vp = torch.empty(shape, device=q.device, dtype=torch.float16)
    _pack_prefill_kv[(kv_heads, max_k // 64, batch)](
        k,
        v,
        kp,
        vp,
        table,
        used,
        cuq,
        max_k,
        dim,
        kv_heads,
        k.shape[1],
        table.stride(0),
        *k.stride()[:3],
        *v.stride()[:3],
        warps,
        compact,
        num_warps=2,
        num_stages=1,
    )
    scenario = tn_compile_scenario(q, kp, vp, out, cuq, used, qs, ks, vs)
    if max_k >= 1024:
        scenario = "flashattn-fwd"
    _prefill[(heads, 1 if compact else batch, tiles)](
        q,
        kp,
        vp,
        out,
        cuq,
        used,
        qs,
        ks,
        vs,
        *q.stride()[:2],
        *out.stride()[:2],
        *qs.stride(),
        *ks.stride()[:2],
        *vs.stride()[:2],
        batch,
        kv_heads,
        max_k,
        scale,
        tile,
        tile,
        warps,
        compact,
        num_warps=warps,
        num_stages=2,
        pipeline="cpasync",
        scenario=scenario,
    )
    if compact:
        # Single-token requests bypass packing and read the paged cache.
        # Scratch scales with batch size, independent of long query lengths.
        splits = 8 if batch * kv_heads <= 128 else 4
        tmp = torch.empty(
            (splits, batch, heads, dim), device=q.device, dtype=torch.float32
        )
        stats = torch.empty(
            (splits, 2, heads, batch), device=q.device, dtype=torch.float32
        )
        _decode_single[(splits, batch, kv_heads)](
            q,
            k,
            v,
            tmp,
            stats,
            cuq,
            used,
            table,
            qs,
            ks,
            vs,
            *q.stride()[:2],
            k.stride(1),
            k.stride(2),
            k.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(0),
            *qs.stride()[:2],
            *ks.stride()[:2],
            *vs.stride()[:2],
            table.stride(0),
            batch,
            heads,
            scale,
            splits,
            32,
            num_warps=1,
            num_stages=2,
            pipeline="cpasync",
            scenario=tn_compile_scenario(
                q, k, v, tmp, stats, cuq, used, table, qs, ks, vs
            ),
        )
        _merge_single[(batch, heads)](
            tmp, stats, cuq, out, batch, heads, splits, *out.stride()[:2], num_warps=1
        )
    return out
