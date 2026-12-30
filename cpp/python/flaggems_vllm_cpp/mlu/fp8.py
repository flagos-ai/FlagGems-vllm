# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Software E4M3FN storage for MLU targets without native FP8 conversion."""

import triton
import triton.language as tl

from flaggems_vllm.ops.fp8_storage import encode_e4m3fn


@triton.jit
def _quant(
    x, y, s, eps, groups, group: tl.constexpr, ue8: tl.constexpr, fp32: tl.constexpr
):
    # Bound grid X independently of the number of logical quantization groups.
    for pid in range(tl.program_id(0), groups, tl.num_programs(0)):
        j = pid * group + tl.arange(0, group)
        a = tl.load(x + j).to(tl.float32)
        peak = tl.maximum(tl.max(tl.abs(a), 0), eps)
        if fp32:
            # FP32 is the original API default on MLU590. Construct the
            # finite limit and its reciprocal without promoting to FP64.
            limit = tl.full((), 0x7F7FFFFF, tl.int32).to(tl.float32, bitcast=True)
            reciprocal = tl.full((), 0x00200000, tl.int32).to(tl.float32, bitcast=True)
            scale = peak * reciprocal
            if ue8:
                scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(scale, 1.0e-10))))
                result = tl.clamp(a / scale, -limit, limit)
            else:
                # Use the *stored* rounded scale. Lift the denominator into
                # the normal range before division, then restore the exponent.
                lift = tl.full((), 0x7E800000, tl.int32).to(tl.float32, bitcast=True)
                denom = scale * lift
                ratio = a / tl.where(denom == 0.0, 1.0, denom)
                result = tl.clamp(ratio * lift, -limit, limit)
                # An underflowed scale saturates nonzero entries. Keep exact
                # zeros (including their sign) instead of producing 0 / 0.
                saturated = tl.where(a == 0.0, a, tl.where(a < 0.0, -limit, limit))
                result = tl.where(denom == 0.0, saturated, result)
            tl.store(y + j, result)
        else:
            scale = peak / 448.0
            if ue8:
                scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(scale, 1.0e-10))))
            tl.store(y + j, encode_e4m3fn(a / scale))
        tl.store(s + pid, scale)


@triton.jit
def _cache(k, q, s, slots, nblocks, m, page: tl.constexpr):
    t = tl.program_id(0) + tl.program_id(1) * tl.num_programs(0)
    if t >= m:
        return
    slot = tl.load(slots + t)
    if slot < 0 or slot >= nblocks * page:
        return
    b = slot // page
    r = slot % page
    j = tl.arange(0, 128)
    a = tl.load(k + t * 128 + j).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(a), 0), 1.0e-4) / 448.0
    scale = tl.exp2(tl.ceil(tl.log2(scale)))
    tl.store(q + b * page * 132 + r * 128 + j, encode_e4m3fn(a / scale))
    tl.store(s + b * page * 33 + r, scale)


@triton.jit
def _inv(o, pos, table, q, s, m, eps, heads: tl.constexpr, per_group: tl.constexpr):
    t = tl.program_id(0) + tl.program_id(2) * tl.num_programs(0)
    h = tl.program_id(1)
    aligned = tl.cdiv(m, 4) * 4
    if t >= aligned:
        return
    group = h // per_group
    local = h % per_group
    si = (
        s
        + group * aligned * per_group * 4
        + (local * 4 + tl.arange(0, 4)) * aligned
        + t
    )
    if t >= m:
        tl.store(si, 0.0)
        return
    j = tl.arange(0, 512)
    base = o + (t * heads + h) * 512
    a = tl.load(base + j).to(tl.float32)
    other = tl.load(base + (j ^ 1)).to(tl.float32)
    cache = table + tl.load(pos + t) * 64 + tl.maximum((j - 448) // 2, 0)
    cos = tl.load(cache, j >= 448, other=1.0)
    sin = tl.load(cache + 32, j >= 448, other=0.0)
    rotated = tl.where((j & 1) == 0, a * cos + other * sin, a * cos - other * sin)
    v = tl.reshape(tl.where(j >= 448, rotated, a), (4, 128))
    scale = tl.maximum(tl.max(tl.abs(v), 1), eps) / 448.0
    tl.store(si, scale)
    dst = q + ((group * m + t) * per_group + local) * 512
    tl.store(dst + j, tl.reshape(encode_e4m3fn(v / scale[:, None]), (512,)))
