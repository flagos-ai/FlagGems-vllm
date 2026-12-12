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

"""Pure FlagTree#1834 CommonIR TLE FP8 sparse MLA decode kernels for MetaX C550."""

import functools

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - non-FlagTree Triton builds
    tle = None

from flaggems_vllm.ops.flash_mla_with_kvcache_common import (
    HEADS,
    LN2,
    sink_factor,
    uniform_tile_part,
)
from flaggems_vllm.utils import libentry


@functools.cache
def has_metax_tle() -> bool:
    """Return True when FlagTree#1834 MetaX CommonIR TLE primitives are available."""
    if tle is None:
        return False
    try:
        import triton.experimental.tle as tle_api
        from triton._common_ir import ENABLED as common_ir_enabled
        from triton.experimental.tle.language.gpu import (
            distributed_linear_layout as _dist_layout,
        )
        from triton.experimental.tle.language.gpu import (
            swizzled_shared_layout as _swizzled_shared_layout,
        )
        from triton.experimental.tle.language.gpu.metax import (
            DotOperandEncoding as _dot_op_enc,
        )
        from triton.experimental.tle.language.gpu.metax import MmaEncoding as _mma_enc
        from triton.experimental.tle.language.gpu.metax import barrier as _barrier
        from triton.experimental.tle.language.gpu.metax import (
            barrier_shared as _barrier_shared,
        )

        _ = (
            _dist_layout,
            _swizzled_shared_layout,
            _dot_op_enc,
            _mma_enc,
            _barrier,
            _barrier_shared,
        )
        if not common_ir_enabled:
            return False
        return tle_api.is_tle_supported(
            (
                "gpu.alloc",
                "gpu.set_layout",
                "gpu.metax.barrier",
                "gpu.metax.barrier_shared",
            )
        )
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError):
        return False


@functools.cache
def is_metax_c550() -> bool:
    """Return True when the active Triton target and device are MetaX C550 (maca:80)."""
    try:
        target = triton.runtime.driver.active.get_current_target()
        if target.backend != "maca" or target.arch != 80 or target.warp_size != 64:
            return False
        return torch.cuda.get_device_capability() == (8, 0)
    except (AttributeError, OSError, RuntimeError, TypeError):
        return False


@functools.cache
def _make_qt_copy_layout(k_dim: int, wm: int, wn: int):
    """Coalesced linear layout matching DotOperandEncoding(1, qk_mma) for transposed Q."""
    regs = [[1, 0], [2, 0], [4, 0]]
    k_bit = 32
    while k_bit < k_dim:
        regs.append([k_bit, 0])
        k_bit <<= 1
    lanes = [[0, 1], [0, 2], [0, 4], [0, 8], [8, 0], [16, 0]]
    n_warps = [[0, 16 << i] for i in range(wn.bit_length() - 1)]
    m_warps = [[0, 0] for _ in range(wm.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(
        regs, lanes, n_warps + m_warps, [], [k_dim, HEADS]
    )


@functools.cache
def get_metax_fp8_tle_layouts() -> dict:
    """Lazily construct and cache MetaX CommonIR TLE layouts for FP8 sparse MLA."""
    r_sh = tle.gpu.swizzled_shared_layout(
        8, 1, 8, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )
    p_col = tle.gpu.swizzled_shared_layout(
        4, 2, 4, [0, 1], [1, 1], [1, 1], [1, 1], [0, 1]
    )
    qk_mma = tle.gpu.metax.MmaEncoding((2, 0), (2, 4), (1, 1, 8))
    pv_mma = tle.gpu.metax.MmaEncoding((2, 0), (8, 1), (1, 1, 4))
    m_red = tle.gpu.distributed_linear_layout(
        [[1, 0]],
        [[0, 1], [0, 2], [0, 4], [0, 8], [0, 0], [0, 0]],
        [[0, 16], [0, 32], [0, 0]],
        [],
        [2, 64],
    )
    return {
        "r_sh": r_sh,
        "p_col": p_col,
        "qk_mma": qk_mma,
        "pv_mma": pv_mma,
        "m_red": m_red,
        "qt_copy_128": _make_qt_copy_layout(128, 2, 4),
        "qt_copy_64": _make_qt_copy_layout(64, 2, 4),
    }


@triton.jit
def _f32_to_bf16_fast(x):
    """Convert finite FP32 values to BF16 without 1/8-rate cvt.f32tobf16 on C550."""
    return (
        ((x.to(tl.uint32, bitcast=True) + 0x7FFF) >> 16)
        .to(tl.uint16)
        .to(tl.bfloat16, bitcast=True)
    )


@triton.jit
def _pack_bf16_u32(val_u32, u0, u1, u2, u3, USE_ASM_DQ: tl.constexpr):
    """Pack 4 FP32 magnitudes and 4 FP8 sign bits (from val_u32) into 4 BF16 values."""
    if USE_ASM_DQ:
        sel_mag = tl.full(val_u32.shape, 0x07060302, tl.uint32)
        sel_s01 = tl.full(val_u32.shape, 0x01000000, tl.uint32)
        sel_s23 = tl.full(val_u32.shape, 0x03020200, tl.uint32)
        m01 = tl.inline_asm_elementwise(
            "perm_b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            [u1, u0, sel_mag],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        m23 = tl.inline_asm_elementwise(
            "perm_b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            [u3, u2, sel_mag],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        s01 = (
            tl.inline_asm_elementwise(
                "perm_b32 $0, $1, $2, $3;",
                "=r,r,r,r",
                [val_u32, val_u32, sel_s01],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
            & 0x80008000
        )
        s23 = (
            tl.inline_asm_elementwise(
                "perm_b32 $0, $1, $2, $3;",
                "=r,r,r,r",
                [val_u32, val_u32, sel_s23],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
            & 0x80008000
        )
        bf01 = m01 ^ s01
        bf23 = m23 ^ s23
        return (
            tl.join(
                tl.join(bf01.to(tl.uint16), (bf01 >> 16).to(tl.uint16)),
                tl.join(bf23.to(tl.uint16), (bf23 >> 16).to(tl.uint16)),
            )
            .permute(0, 1, 3, 2)
            .reshape(val_u32.shape[0], val_u32.shape[1] * 4)
            .to(tl.bfloat16, bitcast=True)
        )
    r0 = ((u0 >> 16) ^ ((val_u32 & 0x80) << 8)).to(tl.uint16)
    r1 = ((u1 >> 16) ^ (val_u32 & 0x8000)).to(tl.uint16)
    r2 = ((u2 >> 16) ^ ((val_u32 & 0x800000) >> 8)).to(tl.uint16)
    r3 = ((u3 >> 16) ^ ((val_u32 & 0x80000000) >> 16)).to(tl.uint16)
    return (
        tl.join(tl.join(r0, r1), tl.join(r2, r3))
        .permute(0, 1, 3, 2)
        .reshape(val_u32.shape[0], val_u32.shape[1] * 4)
        .to(tl.bfloat16, bitcast=True)
    )


@triton.jit
def _dq5_u32(val_u32, scale, USE_ASM_DQ: tl.constexpr = True):
    """Dequantize 4 packed E4M3FN bytes (uint32) to BF16 using FP32 scale."""
    c120 = 1.3292279957849159e36
    u0 = ((((val_u32 & 0x7F) << 20).to(tl.float32, bitcast=True) * c120) * scale).to(
        tl.uint32, bitcast=True
    )
    u1 = ((((val_u32 & 0x7F00) << 12).to(tl.float32, bitcast=True) * c120) * scale).to(
        tl.uint32, bitcast=True
    )
    u2 = ((((val_u32 & 0x7F0000) << 4).to(tl.float32, bitcast=True) * c120) * scale).to(
        tl.uint32, bitcast=True
    )
    u3 = (
        (((val_u32 & 0x7F000000) >> 4).to(tl.float32, bitcast=True) * c120) * scale
    ).to(tl.uint32, bitcast=True)
    return _pack_bf16_u32(val_u32, u0, u1, u2, u3, USE_ASM_DQ)


@triton.jit
def _ue8m0_scales(exp_u32):
    """Decode UE8M0 exponents into (pre_scale, exp_scale) FP32 factors."""
    is_zero = exp_u32 == 0
    pre_scale = tl.where(is_zero, 6.646139978924579e35, 1.3292279957849159e36)
    exp_bits = tl.where(is_zero, 0x00800000, tl.where(exp_u32 >= 255, 0, exp_u32 << 23))
    return pre_scale, exp_bits.to(tl.float32, bitcast=True)


@triton.jit
def _pack_bf16_u32x2(val_u32, u0, u1, u2, u3, USE_ASM_DQ: tl.constexpr):
    """Pack 4 FP32 magnitudes and 4 FP8 sign bits into two packed-BF16 uint32 tensors."""
    if USE_ASM_DQ:
        sel_mag = tl.full(val_u32.shape, 0x07060302, tl.uint32)
        sel_s01 = tl.full(val_u32.shape, 0x01000000, tl.uint32)
        sel_s23 = tl.full(val_u32.shape, 0x03020200, tl.uint32)
        m01 = tl.inline_asm_elementwise(
            "perm_b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            [u1, u0, sel_mag],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        m23 = tl.inline_asm_elementwise(
            "perm_b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            [u3, u2, sel_mag],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        s01 = (
            tl.inline_asm_elementwise(
                "perm_b32 $0, $1, $2, $3;",
                "=r,r,r,r",
                [val_u32, val_u32, sel_s01],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
            & 0x80008000
        )
        s23 = (
            tl.inline_asm_elementwise(
                "perm_b32 $0, $1, $2, $3;",
                "=r,r,r,r",
                [val_u32, val_u32, sel_s23],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
            & 0x80008000
        )
        return m01 ^ s01, m23 ^ s23
    r0 = (u0 >> 16) ^ ((val_u32 & 0x80) << 8)
    r1 = (u1 >> 16) ^ (val_u32 & 0x8000)
    r2 = (u2 >> 16) ^ ((val_u32 & 0x800000) >> 8)
    r3 = (u3 >> 16) ^ ((val_u32 & 0x80000000) >> 16)
    return r0 | (r1 << 16), r2 | (r3 << 16)


@triton.jit
def _dq_2scale_u32x2(val_u32, pre_scale, exp_scale, USE_ASM_DQ: tl.constexpr = True):
    """Dequantize 4 packed E4M3FN bytes (uint32) into packed BF16 pairs (uint32)."""
    u0 = (
        (((val_u32 & 0x7F) << 20).to(tl.float32, bitcast=True) * pre_scale) * exp_scale
    ).to(tl.uint32, bitcast=True)
    u1 = (
        (((val_u32 & 0x7F00) << 12).to(tl.float32, bitcast=True) * pre_scale)
        * exp_scale
    ).to(tl.uint32, bitcast=True)
    u2 = (
        (((val_u32 & 0x7F0000) << 4).to(tl.float32, bitcast=True) * pre_scale)
        * exp_scale
    ).to(tl.uint32, bitcast=True)
    u3 = (
        (((val_u32 & 0x7F000000) >> 4).to(tl.float32, bitcast=True) * pre_scale)
        * exp_scale
    ).to(tl.uint32, bitcast=True)
    bf01, bf23 = _pack_bf16_u32x2(val_u32, u0, u1, u2, u3, USE_ASM_DQ)
    return tl.join(bf01, bf23).reshape(val_u32.shape[0], val_u32.shape[1] * 2)


@triton.jit
def _dq_2scale_u32(val_u32, pre_scale, exp_scale, USE_ASM_DQ: tl.constexpr = True):
    """Dequantize 4 packed E4M3FN bytes (uint32) using precomputed FP32 scales."""
    u32_2 = _dq_2scale_u32x2(val_u32, pre_scale, exp_scale, USE_ASM_DQ)
    return (
        tl.join(u32_2.to(tl.uint16), (u32_2 >> 16).to(tl.uint16))
        .reshape(val_u32.shape[0], val_u32.shape[1] * 4)
        .to(tl.bfloat16, bitcast=True)
    )


@triton.jit
def _dq_pow2_u32(val_u32, exp_u32, USE_ASM_DQ: tl.constexpr = True):
    """Dequantize 4 packed E4M3FN bytes (uint32) using UE8M0 power-of-2 exponent."""
    pre_scale, exp_scale = _ue8m0_scales(exp_u32)
    return _dq_2scale_u32(val_u32, pre_scale, exp_scale, USE_ASM_DQ)


@libentry()
@triton.jit
def combine_m1_uni_kernel(
    Partial,
    PartialLse,
    PrefixTiles,
    Sink,
    Out,
    Lse,
    out_stride_b,
    out_stride_h,
    lse_stride_b,
    lse_stride_h,
    batch,
    HAS_SINK: tl.constexpr,
    PARTS: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (64 // GROUP)
    if b >= batch:
        return
    hg = pid - b * (64 // GROUP)
    h_offs = hg * GROUP + tl.arange(0, GROUP)
    d_offs = tl.arange(0, 512)
    total = tl.load(PrefixTiles + batch)
    g0 = tl.load(PrefixTiles + b)
    g1 = tl.load(PrefixTiles + b + 1)
    m = tl.full((GROUP,), -float("inf"), tl.float32)
    s_acc = tl.zeros((GROUP,), tl.float32)
    acc = tl.zeros((GROUP, 512), tl.float32)
    if g1 > g0:
        p0 = uniform_tile_part(g0, total, PARTS)
        p1 = uniform_tile_part(g1 - 1, total, PARTS) + 1
        for p in range(p0, p1):
            sl = b + p
            lse_p = tl.load(PartialLse + sl.to(tl.int64) * 64 + h_offs)
            pv = tl.load(
                Partial
                + (sl.to(tl.int64) * 64 + h_offs[:, None]) * 512
                + d_offs[None, :]
            ).to(tl.float32)
            m_new = tl.maximum(m, lse_p)
            a_old = tl.where(m_new == -float("inf"), 0.0, tl.exp2(m - m_new))
            a_new = tl.where(m_new == -float("inf"), 0.0, tl.exp2(lse_p - m_new))
            acc = acc * a_old[:, None] + pv * a_new[:, None]
            s_acc = s_acc * a_old + a_new
            m = m_new
    nonempty = s_acc > 0.0
    safe_s = tl.where(nonempty, s_acc, 1.0)
    natural = tl.where(nonempty, (m + tl.log2(safe_s)) * LN2, float("inf"))
    factor = tl.where(nonempty, 1.0 / safe_s, 0.0)
    if HAS_SINK:
        factor *= sink_factor(Sink, h_offs, natural)
    tl.store(
        Out
        + b.to(tl.int64) * out_stride_b
        + h_offs[:, None] * out_stride_h
        + d_offs[None, :],
        _f32_to_bf16_fast(acc * factor[:, None]),
    )
    tl.store(Lse + b.to(tl.int64) * lse_stride_b + h_offs * lse_stride_h, natural)


@libentry()
@triton.jit
def combine_sp_many_kernel(
    Partial,
    PartialLse,
    Sink,
    Out,
    Lse,
    out_stride_b,
    out_stride_h,
    lse_stride_b,
    lse_stride_h,
    batch,
    HAS_SINK: tl.constexpr,
    SP: tl.constexpr,
    SP_PAD: tl.constexpr,
    GROUP_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    dim_chunks = 512 // GROUP_DIM
    req_head = pid // dim_chunks
    if req_head >= batch * 64:
        return
    chunk = pid - req_head * dim_chunks
    b = req_head // 64
    h = req_head - b * 64
    d_offs = chunk * GROUP_DIM + tl.arange(0, GROUP_DIM)
    sp_offs = tl.arange(0, SP_PAD)
    valid_sp = sp_offs < SP
    slots = b.to(tl.int64) * SP + sp_offs
    lses = tl.load(PartialLse + slots * 64 + h, mask=valid_sp, other=-float("inf"))
    m = tl.max(lses, axis=0)
    ws = tl.where(valid_sp & (m != -float("inf")), tl.exp2(lses - m), 0.0)
    s = tl.sum(ws, axis=0)
    pvs = tl.load(
        Partial + (slots[:, None] * 64 + h) * 512 + d_offs[None, :],
        mask=valid_sp[:, None],
        other=0.0,
    ).to(tl.float32)
    acc = tl.sum(pvs * ws[:, None], axis=0)
    nonempty = s > 0.0
    safe_s = tl.where(nonempty, s, 1.0)
    natural = tl.where(nonempty, (m + tl.log2(safe_s)) * LN2, float("inf"))
    factor = tl.where(nonempty, 1.0 / safe_s, 0.0)
    if HAS_SINK:
        factor *= sink_factor(Sink, h, natural)
    tl.store(
        Out + b.to(tl.int64) * out_stride_b + h * out_stride_h + d_offs,
        _f32_to_bf16_fast(acc * factor),
    )
    if chunk == 0:
        tl.store(Lse + b.to(tl.int64) * lse_stride_b + h * lse_stride_h, natural)


@libentry()
@triton.jit
def combine_sp_kernel(
    Partial,
    PartialLse,
    Sink,
    Out,
    Lse,
    out_stride_b,
    out_stride_h,
    lse_stride_b,
    lse_stride_h,
    batch,
    HAS_SINK: tl.constexpr,
    SP: tl.constexpr,
    SP_PAD: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (64 // GROUP)
    if b >= batch:
        return
    hg = pid - b * (64 // GROUP)
    h_offs = hg * GROUP + tl.arange(0, GROUP)
    sp_offs = tl.arange(0, SP_PAD)
    valid_sp = sp_offs < SP
    d_offs = tl.arange(0, 512)
    lses = tl.load(
        PartialLse + (b.to(tl.int64) * SP + sp_offs[:, None]) * 64 + h_offs[None, :],
        mask=valid_sp[:, None],
        other=-float("inf"),
    )
    m = tl.max(lses, axis=0)
    ws = tl.where(
        valid_sp[:, None] & (m[None, :] != -float("inf")),
        tl.exp2(lses - m[None, :]),
        0.0,
    )
    s = tl.sum(ws, axis=0)
    acc = tl.zeros((GROUP, 512), tl.float32)
    for sp in range(SP):
        pv = tl.load(
            Partial
            + ((b.to(tl.int64) * SP + sp) * 64 + h_offs[:, None]) * 512
            + d_offs[None, :]
        ).to(tl.float32)
        w = tl.sum(tl.where(sp_offs[:, None] == sp, ws, 0.0), axis=0)
        acc += pv * w[:, None]
    nonempty = s > 0.0
    safe_s = tl.where(nonempty, s, 1.0)
    natural = tl.where(nonempty, (m + tl.log2(safe_s)) * LN2, float("inf"))
    factor = tl.where(nonempty, 1.0 / safe_s, 0.0)
    if HAS_SINK:
        factor *= sink_factor(Sink, h_offs, natural)
    tl.store(
        Out
        + b.to(tl.int64) * out_stride_b
        + h_offs[:, None] * out_stride_h
        + d_offs[None, :],
        _f32_to_bf16_fast(acc * factor[:, None]),
    )
    tl.store(Lse + b.to(tl.int64) * lse_stride_b + h_offs * lse_stride_h, natural)


@libentry()
@triton.jit
def combine_uni_kernel(
    Partial,
    PartialLse,
    Sink,
    Out,
    Lse,
    out_stride_b,
    out_stride_h,
    lse_stride_b,
    lse_stride_h,
    batch,
    HAS_SINK: tl.constexpr,
    TILES: tl.constexpr,
    PARTS: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (64 // GROUP)
    if b >= batch:
        return
    hg = pid - b * (64 // GROUP)
    h_offs = hg * GROUP + tl.arange(0, GROUP)
    d_offs = tl.arange(0, 512)
    total = batch * TILES
    p0 = uniform_tile_part(b * TILES, total, PARTS)
    p1 = uniform_tile_part((b + 1) * TILES - 1, total, PARTS) + 1
    m = tl.full((GROUP,), -float("inf"), tl.float32)
    s_acc = tl.zeros((GROUP,), tl.float32)
    acc = tl.zeros((GROUP, 512), tl.float32)
    for p in range(p0, p1):
        sl = b + p
        lse_p = tl.load(PartialLse + sl.to(tl.int64) * 64 + h_offs)
        pv = tl.load(
            Partial + (sl.to(tl.int64) * 64 + h_offs[:, None]) * 512 + d_offs[None, :]
        ).to(tl.float32)
        m_new = tl.maximum(m, lse_p)
        a_old = tl.where(m_new == -float("inf"), 0.0, tl.exp2(m - m_new))
        a_new = tl.where(m_new == -float("inf"), 0.0, tl.exp2(lse_p - m_new))
        acc = acc * a_old[:, None] + pv * a_new[:, None]
        s_acc = s_acc * a_old + a_new
        m = m_new
    nonempty = s_acc > 0.0
    safe_s = tl.where(nonempty, s_acc, 1.0)
    natural = tl.where(nonempty, (m + tl.log2(safe_s)) * LN2, float("inf"))
    factor = tl.where(nonempty, 1.0 / safe_s, 0.0)
    if HAS_SINK:
        factor *= sink_factor(Sink, h_offs, natural)
    tl.store(
        Out
        + b.to(tl.int64) * out_stride_b
        + h_offs[:, None] * out_stride_h
        + d_offs[None, :],
        _f32_to_bf16_fast(acc * factor[:, None]),
    )
    tl.store(Lse + b.to(tl.int64) * lse_stride_b + h_offs * lse_stride_h, natural)
