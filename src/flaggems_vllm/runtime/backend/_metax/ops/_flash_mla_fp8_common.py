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
    uniform_part_range,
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
    qk_mma = tle.gpu.metax.MmaEncoding((2, 0), (2, 4), (1, 1, 8))
    pv_mma = tle.gpu.metax.MmaEncoding((2, 0), (4, 2), (1, 1, 4))
    return {
        "r_sh": r_sh,
        "qk_mma": qk_mma,
        "pv_mma": pv_mma,
        "qt_copy_128": _make_qt_copy_layout(128, 2, 4),
        "qt_copy_64": _make_qt_copy_layout(64, 2, 4),
    }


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
def _dq_pow2_u32(val_u32, exp_u32, USE_ASM_DQ: tl.constexpr = True):
    """Dequantize 4 packed E4M3FN bytes (uint32) using UE8M0 power-of-2 exponent."""
    is_zero = exp_u32 == 0
    pre_scale = tl.where(is_zero, 6.646139978924579e35, 1.3292279957849159e36)
    exp_bits = tl.where(is_zero, 0x00800000, tl.where(exp_u32 >= 255, 0, exp_u32 << 23))
    exp_scale = exp_bits.to(tl.float32, bitcast=True)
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
    return _pack_bf16_u32(val_u32, u0, u1, u2, u3, USE_ASM_DQ)


@triton.jit
def _v32_tok_byte(
    ids,
    valid,
    kv_stride0,
    page_shift: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    safe = tl.where(valid, ids, 0).to(tl.int64)
    if IS_CONTIG:
        return safe * 656
    page = safe >> page_shift
    slot = safe - (page << page_shift)
    return page * kv_stride0 + slot * 656


@libentry()
@triton.jit
def v32_split_tle_kernel(
    Q,
    KV_u8,
    Indices,
    TopkLength,
    Partial,
    PartialLse,
    Out,
    Lse,
    Sink,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    out_stride_b,
    out_stride_h,
    lse_stride_b,
    lse_stride_h,
    kv_stride0,
    page_shift: tl.constexpr,
    topk,
    scale_log2,
    cap_i32,
    SP: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
    IS_CONTIG: tl.constexpr,
    HAS_TOPK_LEN: tl.constexpr,
    FULL_TILES: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SH: tl.constexpr,
    P_SH: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    QT_COPY_64: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    b = tl.program_id(0)
    sp = tl.program_id(1)
    if HAS_TOPK_LEN:
        limit = tl.minimum(tl.load(TopkLength + b), topk)
    else:
        limit = topk
    tiles = (limit + BLOCK_N - 1) // BLOCK_N
    t_per = (tiles + SP - 1) // SP
    t_start = sp * t_per
    t_end = tl.minimum(t_start + t_per, tiles)
    QK_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    h_offs = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    d32 = tl.arange(0, 32)
    d64 = tl.arange(0, 64)
    t_offs = tl.arange(0, BLOCK_N)
    k_sm0 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm1 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm2 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm3 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    r_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    p_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=P_SH)
    qt3_sm = tle.gpu.alloc((64, 128), tl.bfloat16, layout=K_SH)
    q_row = Q + b.to(tl.int64) * q_stride_b + h_offs[None, :] * q_stride_h
    q_row_n = Q + b.to(tl.int64) * q_stride_b + h_offs[:, None] * q_stride_h
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 0 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt1 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 128 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt2 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 256 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt3_sm.store(tl.load(q_row_n + 384 + d128[None, :]))
    qrt = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 512 + d64[:, None], QT_COPY_64)), QK_B
    )
    m_i = tl.full((64,), -1.0e30, tl.float32)
    l_i = tl.zeros((64,), tl.float32)
    acc0 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc1 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc2 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc3 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    if t_start < t_end:
        idx0 = t_start * BLOCK_N + t_offs
        if FULL_TILES:
            ids = tl.load(Indices + b.to(tl.int64) * idx_stride_b + idx0)
            valid = (ids >= 0) & (ids < cap_i32)
        else:
            in_bounds = idx0 < limit
            ids = tl.load(
                Indices + b.to(tl.int64) * idx_stride_b + idx0,
                mask=in_bounds,
                other=-1,
            )
            valid = in_bounds & (ids >= 0) & (ids < cap_i32)
        tok_byte = _v32_tok_byte(ids, valid, kv_stride0, page_shift, IS_CONTIG)
        sc_ptr = (KV_u8 + tok_byte + 512).to(tl.pointer_type(tl.float32))
        sc0 = tl.load(sc_ptr + 0, mask=valid, other=0.0)
        sc1 = tl.load(sc_ptr + 1, mask=valid, other=0.0)
        u0 = tl.load(
            (KV_u8 + tok_byte[:, None] + 0).to(tl.pointer_type(tl.uint32))
            + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        u1 = tl.load(
            (KV_u8 + tok_byte[:, None] + 128).to(tl.pointer_type(tl.uint32))
            + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        for tile in range(t_start, t_end):
            sc2 = tl.load(sc_ptr + 2, mask=valid, other=0.0)
            sc3 = tl.load(sc_ptr + 3, mask=valid, other=0.0)
            u2 = tl.load(
                (KV_u8 + tok_byte[:, None] + 256).to(tl.pointer_type(tl.uint32))
                + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            u3 = tl.load(
                (KV_u8 + tok_byte[:, None] + 384).to(tl.pointer_type(tl.uint32))
                + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            r_raw = tl.load(
                (KV_u8 + tok_byte[:, None] + 528).to(tl.pointer_type(tl.bfloat16))
                + d64[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            k_sm0.store(_dq5_u32(u0, sc0[:, None], USE_ASM_DQ))
            k_sm1.store(_dq5_u32(u1, sc1[:, None], USE_ASM_DQ))
            tle.gpu.metax.barrier()
            qk = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(k_sm0.load(), QK_A),
                    qt0,
                    tl.zeros((BLOCK_N, 64), tl.float32),
                ),
                QK_MMA,
            )
            qk = tle.gpu.set_layout(
                tl.dot(tle.gpu.set_layout(k_sm1.load(), QK_A), qt1, qk), QK_MMA
            )
            k_sm2.store(_dq5_u32(u2, sc2[:, None], USE_ASM_DQ))
            k_sm3.store(_dq5_u32(u3, sc3[:, None], USE_ASM_DQ))
            r_sm.store(r_raw)
            tle.gpu.metax.barrier()
            qk = tle.gpu.set_layout(
                tl.dot(tle.gpu.set_layout(k_sm2.load(), QK_A), qt2, qk), QK_MMA
            )
            qk = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(k_sm3.load(), QK_A),
                    tle.gpu.set_layout(tl.trans(qt3_sm.load()), QK_B),
                    qk,
                ),
                QK_MMA,
            )
            qk = tle.gpu.set_layout(
                tl.dot(tle.gpu.set_layout(r_sm.load(), QK_A), qrt, qk), QK_MMA
            )
            scores = tl.where(valid[:, None], qk * scale_log2, -1.0e30)
            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(scores - tl.where(m_new > -1.0e29, m_new, 0.0)[None, :])
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new
            p_sm.store(p.to(tl.bfloat16))
            tle.gpu.metax.barrier()
            has_n = tile + 1 < t_end
            n_idx = tl.where(has_n, (tile + 1) * BLOCK_N + t_offs, 0)
            n_in = has_n if FULL_TILES else (has_n & (n_idx < limit))
            ids = tl.load(
                Indices + b.to(tl.int64) * idx_stride_b + n_idx,
                mask=n_in,
                other=-1,
            )
            valid = n_in & (ids >= 0) & (ids < cap_i32)
            tok_byte = _v32_tok_byte(ids, valid, kv_stride0, page_shift, IS_CONTIG)
            sc_ptr = (KV_u8 + tok_byte + 512).to(tl.pointer_type(tl.float32))
            sc0 = tl.load(sc_ptr + 0, mask=valid, other=0.0)
            sc1 = tl.load(sc_ptr + 1, mask=valid, other=0.0)
            u0 = tl.load(
                (KV_u8 + tok_byte[:, None] + 0).to(tl.pointer_type(tl.uint32))
                + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            u1 = tl.load(
                (KV_u8 + tok_byte[:, None] + 128).to(tl.pointer_type(tl.uint32))
                + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            p_op = tle.gpu.set_layout(p_sm.load(), PV_B)
            a_pv = tle.gpu.set_layout(alpha[None, :], PV_MMA)
            acc0 = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(k_sm0.load()), PV_A),
                    p_op,
                    acc0 * a_pv,
                ),
                PV_MMA,
            )
            acc1 = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(k_sm1.load()), PV_A),
                    p_op,
                    acc1 * a_pv,
                ),
                PV_MMA,
            )
            acc2 = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(k_sm2.load()), PV_A),
                    p_op,
                    acc2 * a_pv,
                ),
                PV_MMA,
            )
            acc3 = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(k_sm3.load()), PV_A),
                    p_op,
                    acc3 * a_pv,
                ),
                PV_MMA,
            )
            tle.gpu.metax.barrier_shared()
    nonempty = (l_i > 0.0) & (m_i > -1.0e29)
    safe_l = tl.where(nonempty, l_i, 1.0)
    factor = tl.where(nonempty, 1.0 / safe_l, 0.0)
    lse_val = tl.where(nonempty, m_i + tl.log2(safe_l), -float("inf"))
    if DIRECT_OUT:
        natural = tl.where(nonempty, lse_val * LN2, float("inf"))
        if HAS_SINK:
            factor *= sink_factor(Sink, h_offs, natural)
        out_base = Out + b.to(tl.int64) * out_stride_b + h_offs[None, :] * out_stride_h
        tl.store(out_base + 0 + d128[:, None], (acc0 * factor[None, :]).to(tl.bfloat16))
        tl.store(
            out_base + 128 + d128[:, None], (acc1 * factor[None, :]).to(tl.bfloat16)
        )
        tl.store(
            out_base + 256 + d128[:, None], (acc2 * factor[None, :]).to(tl.bfloat16)
        )
        tl.store(
            out_base + 384 + d128[:, None], (acc3 * factor[None, :]).to(tl.bfloat16)
        )
        tl.store(Lse + b.to(tl.int64) * lse_stride_b + h_offs * lse_stride_h, natural)
    else:
        pslot = (b.to(tl.int64) * SP + sp) * 64 + h_offs[None, :]
        tl.store(
            Partial + pslot * 512 + 0 + d128[:, None],
            (acc0 * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(
            Partial + pslot * 512 + 128 + d128[:, None],
            (acc1 * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(
            Partial + pslot * 512 + 256 + d128[:, None],
            (acc2 * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(
            Partial + pslot * 512 + 384 + d128[:, None],
            (acc3 * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(PartialLse + (b.to(tl.int64) * SP + sp) * 64 + h_offs, lse_val)


@libentry()
@triton.jit
def v32_single_tle_kernel(
    Q,
    KV_u8,
    Indices,
    Partial,
    PartialLse,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    kv_stride0,
    page_shift: tl.constexpr,
    topk,
    scale_log2,
    cap_i32,
    SP: tl.constexpr,
    IS_CONTIG: tl.constexpr,
    FULL_TILES: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SH: tl.constexpr,
    P_SH: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    QT_COPY_64: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    b = tl.program_id(0)
    sp = tl.program_id(1)
    QK_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    h_offs = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    d32 = tl.arange(0, 32)
    d64 = tl.arange(0, 64)
    t_offs = tl.arange(0, BLOCK_N)
    k_sm0 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm1 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm2 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm3 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    r_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    p_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=P_SH)
    qt3_sm = tle.gpu.alloc((64, 128), tl.bfloat16, layout=K_SH)
    idx0 = sp * BLOCK_N + t_offs
    if FULL_TILES:
        ids = tl.load(Indices + b.to(tl.int64) * idx_stride_b + idx0)
        valid = (ids >= 0) & (ids < cap_i32)
    else:
        in_b = idx0 < topk
        ids = tl.load(
            Indices + b.to(tl.int64) * idx_stride_b + idx0, mask=in_b, other=-1
        )
        valid = in_b & (ids >= 0) & (ids < cap_i32)
    tok_byte = _v32_tok_byte(ids, valid, kv_stride0, page_shift, IS_CONTIG)
    sc_ptr = (KV_u8 + tok_byte + 512).to(tl.pointer_type(tl.float32))
    sc0 = tl.load(sc_ptr + 0, mask=valid, other=0.0)
    sc1 = tl.load(sc_ptr + 1, mask=valid, other=0.0)
    u0 = tl.load(
        (KV_u8 + tok_byte[:, None] + 0).to(tl.pointer_type(tl.uint32)) + d32[None, :],
        mask=valid[:, None],
        other=0,
    )
    u1 = tl.load(
        (KV_u8 + tok_byte[:, None] + 128).to(tl.pointer_type(tl.uint32)) + d32[None, :],
        mask=valid[:, None],
        other=0,
    )
    q_row = Q + b.to(tl.int64) * q_stride_b + h_offs[None, :] * q_stride_h
    q_row_n = Q + b.to(tl.int64) * q_stride_b + h_offs[:, None] * q_stride_h
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 0 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt1 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 128 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt2 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 256 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt3_sm.store(tl.load(q_row_n + 384 + d128[None, :]))
    qrt = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 512 + d64[:, None], QT_COPY_64)), QK_B
    )
    k_sm0.store(_dq5_u32(u0, sc0[:, None], USE_ASM_DQ))
    k_sm1.store(_dq5_u32(u1, sc1[:, None], USE_ASM_DQ))
    sc2 = tl.load(sc_ptr + 2, mask=valid, other=0.0)
    sc3 = tl.load(sc_ptr + 3, mask=valid, other=0.0)
    u2 = tl.load(
        (KV_u8 + tok_byte[:, None] + 256).to(tl.pointer_type(tl.uint32)) + d32[None, :],
        mask=valid[:, None],
        other=0,
    )
    u3 = tl.load(
        (KV_u8 + tok_byte[:, None] + 384).to(tl.pointer_type(tl.uint32)) + d32[None, :],
        mask=valid[:, None],
        other=0,
    )
    r_raw = tl.load(
        (KV_u8 + tok_byte[:, None] + 528).to(tl.pointer_type(tl.bfloat16))
        + d64[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    tle.gpu.metax.barrier()
    qk = tle.gpu.set_layout(
        tl.dot(
            tle.gpu.set_layout(k_sm0.load(), QK_A),
            qt0,
            tl.zeros((BLOCK_N, 64), tl.float32),
        ),
        QK_MMA,
    )
    qk = tle.gpu.set_layout(
        tl.dot(tle.gpu.set_layout(k_sm1.load(), QK_A), qt1, qk), QK_MMA
    )
    k_sm2.store(_dq5_u32(u2, sc2[:, None], USE_ASM_DQ))
    k_sm3.store(_dq5_u32(u3, sc3[:, None], USE_ASM_DQ))
    r_sm.store(r_raw)
    tle.gpu.metax.barrier()
    qk = tle.gpu.set_layout(
        tl.dot(tle.gpu.set_layout(k_sm2.load(), QK_A), qt2, qk), QK_MMA
    )
    qk = tle.gpu.set_layout(
        tl.dot(
            tle.gpu.set_layout(k_sm3.load(), QK_A),
            tle.gpu.set_layout(tl.trans(qt3_sm.load()), QK_B),
            qk,
        ),
        QK_MMA,
    )
    qk = tle.gpu.set_layout(
        tl.dot(tle.gpu.set_layout(r_sm.load(), QK_A), qrt, qk), QK_MMA
    )
    scores = tl.where(valid[:, None], qk * scale_log2, -1.0e30)
    m_i = tl.max(scores, axis=0)
    p = tl.exp2(scores - tl.where(m_i > -1.0e29, m_i, 0.0)[None, :])
    l_i = tl.sum(p, axis=0)
    p_sm.store(p.to(tl.bfloat16))
    tle.gpu.metax.barrier()
    p_op = tle.gpu.set_layout(p_sm.load(), PV_B)
    acc0 = tle.gpu.set_layout(
        tl.dot(
            tle.gpu.set_layout(tl.trans(k_sm0.load()), PV_A),
            p_op,
            tl.zeros((128, 64), tl.float32),
        ),
        PV_MMA,
    )
    acc1 = tle.gpu.set_layout(
        tl.dot(
            tle.gpu.set_layout(tl.trans(k_sm1.load()), PV_A),
            p_op,
            tl.zeros((128, 64), tl.float32),
        ),
        PV_MMA,
    )
    acc2 = tle.gpu.set_layout(
        tl.dot(
            tle.gpu.set_layout(tl.trans(k_sm2.load()), PV_A),
            p_op,
            tl.zeros((128, 64), tl.float32),
        ),
        PV_MMA,
    )
    acc3 = tle.gpu.set_layout(
        tl.dot(
            tle.gpu.set_layout(tl.trans(k_sm3.load()), PV_A),
            p_op,
            tl.zeros((128, 64), tl.float32),
        ),
        PV_MMA,
    )
    nonempty = (l_i > 0.0) & (m_i > -1.0e29)
    safe_l = tl.where(nonempty, l_i, 1.0)
    factor = tl.where(nonempty, 1.0 / safe_l, 0.0)
    lse_val = tl.where(nonempty, m_i + tl.log2(safe_l), -float("inf"))
    pslot = (b.to(tl.int64) * SP + sp) * 64 + h_offs[None, :]
    tl.store(
        Partial + pslot * 512 + 0 + d128[:, None],
        (acc0 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 128 + d128[:, None],
        (acc1 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 256 + d128[:, None],
        (acc2 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 384 + d128[:, None],
        (acc3 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(PartialLse + (b.to(tl.int64) * SP + sp) * 64 + h_offs, lse_val)


@triton.jit
def _v32_uni_req(
    Q,
    KV_u8,
    Indices,
    Partial,
    PartialLse,
    b,
    t_start,
    t_end,
    slot,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    scale_log2,
    cap_i32,
    k_sm0,
    k_sm1,
    k_sm2,
    k_sm3,
    r_sm,
    p_sm,
    qt3_sm,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    QT_COPY_64: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    QK_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    h_offs = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    d32 = tl.arange(0, 32)
    d64 = tl.arange(0, 64)
    t_offs = tl.arange(0, BLOCK_N)
    q_row = Q + b.to(tl.int64) * q_stride_b + h_offs[None, :] * q_stride_h
    q_row_n = Q + b.to(tl.int64) * q_stride_b + h_offs[:, None] * q_stride_h
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 0 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt1 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 128 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt2 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 256 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt3_sm.store(tl.load(q_row_n + 384 + d128[None, :]))
    qrt = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 512 + d64[:, None], QT_COPY_64)), QK_B
    )
    m_i = tl.full((64,), -1.0e30, tl.float32)
    l_i = tl.zeros((64,), tl.float32)
    acc0 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc1 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc2 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc3 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    ids = tl.load(Indices + b.to(tl.int64) * idx_stride_b + t_start * BLOCK_N + t_offs)
    valid = (ids >= 0) & (ids < cap_i32)
    tok_byte = tl.where(valid, ids, 0).to(tl.int64) * 656
    sc_ptr = (KV_u8 + tok_byte + 512).to(tl.pointer_type(tl.float32))
    sc0 = tl.load(sc_ptr + 0, mask=valid, other=0.0)
    sc1 = tl.load(sc_ptr + 1, mask=valid, other=0.0)
    u0 = tl.load(
        (KV_u8 + tok_byte[:, None] + 0).to(tl.pointer_type(tl.uint32)) + d32[None, :],
        mask=valid[:, None],
        other=0,
    )
    u1 = tl.load(
        (KV_u8 + tok_byte[:, None] + 128).to(tl.pointer_type(tl.uint32)) + d32[None, :],
        mask=valid[:, None],
        other=0,
    )
    for tile in range(t_start, t_end):
        sc2 = tl.load(sc_ptr + 2, mask=valid, other=0.0)
        sc3 = tl.load(sc_ptr + 3, mask=valid, other=0.0)
        u2 = tl.load(
            (KV_u8 + tok_byte[:, None] + 256).to(tl.pointer_type(tl.uint32))
            + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        u3 = tl.load(
            (KV_u8 + tok_byte[:, None] + 384).to(tl.pointer_type(tl.uint32))
            + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        r_raw = tl.load(
            (KV_u8 + tok_byte[:, None] + 528).to(tl.pointer_type(tl.bfloat16))
            + d64[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        k_sm0.store(_dq5_u32(u0, sc0[:, None], USE_ASM_DQ))
        k_sm1.store(_dq5_u32(u1, sc1[:, None], USE_ASM_DQ))
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm0.load(), QK_A),
                qt0,
                tl.zeros((BLOCK_N, 64), tl.float32),
            ),
            QK_MMA,
        )
        qk = tle.gpu.set_layout(
            tl.dot(tle.gpu.set_layout(k_sm1.load(), QK_A), qt1, qk), QK_MMA
        )
        k_sm2.store(_dq5_u32(u2, sc2[:, None], USE_ASM_DQ))
        k_sm3.store(_dq5_u32(u3, sc3[:, None], USE_ASM_DQ))
        r_sm.store(r_raw)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(tle.gpu.set_layout(k_sm2.load(), QK_A), qt2, qk), QK_MMA
        )
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm3.load(), QK_A),
                tle.gpu.set_layout(tl.trans(qt3_sm.load()), QK_B),
                qk,
            ),
            QK_MMA,
        )
        qk = tle.gpu.set_layout(
            tl.dot(tle.gpu.set_layout(r_sm.load(), QK_A), qrt, qk), QK_MMA
        )
        scores = tl.where(valid[:, None], qk * scale_log2, -1.0e30)
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - tl.where(m_new > -1.0e29, m_new, 0.0)[None, :])
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new
        p_sm.store(p.to(tl.bfloat16))
        tle.gpu.metax.barrier()
        has_n = tile + 1 < t_end
        n_idx = tl.where(has_n, (tile + 1) * BLOCK_N + t_offs, 0)
        ids = tl.load(
            Indices + b.to(tl.int64) * idx_stride_b + n_idx, mask=has_n, other=-1
        )
        valid = has_n & (ids >= 0) & (ids < cap_i32)
        tok_byte = tl.where(valid, ids, 0).to(tl.int64) * 656
        sc_ptr = (KV_u8 + tok_byte + 512).to(tl.pointer_type(tl.float32))
        sc0 = tl.load(sc_ptr + 0, mask=valid, other=0.0)
        sc1 = tl.load(sc_ptr + 1, mask=valid, other=0.0)
        u0 = tl.load(
            (KV_u8 + tok_byte[:, None] + 0).to(tl.pointer_type(tl.uint32))
            + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        u1 = tl.load(
            (KV_u8 + tok_byte[:, None] + 128).to(tl.pointer_type(tl.uint32))
            + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        p_op = tle.gpu.set_layout(p_sm.load(), PV_B)
        a_pv = tle.gpu.set_layout(alpha[None, :], PV_MMA)
        acc0 = tle.gpu.set_layout(
            tl.dot(tle.gpu.set_layout(tl.trans(k_sm0.load()), PV_A), p_op, acc0 * a_pv),
            PV_MMA,
        )
        acc1 = tle.gpu.set_layout(
            tl.dot(tle.gpu.set_layout(tl.trans(k_sm1.load()), PV_A), p_op, acc1 * a_pv),
            PV_MMA,
        )
        acc2 = tle.gpu.set_layout(
            tl.dot(tle.gpu.set_layout(tl.trans(k_sm2.load()), PV_A), p_op, acc2 * a_pv),
            PV_MMA,
        )
        acc3 = tle.gpu.set_layout(
            tl.dot(tle.gpu.set_layout(tl.trans(k_sm3.load()), PV_A), p_op, acc3 * a_pv),
            PV_MMA,
        )
        tle.gpu.metax.barrier_shared()
    nonempty = (l_i > 0.0) & (m_i > -1.0e29)
    safe_l = tl.where(nonempty, l_i, 1.0)
    factor = tl.where(nonempty, 1.0 / safe_l, 0.0)
    lse_val = tl.where(nonempty, m_i + tl.log2(safe_l), -float("inf"))
    pslot = slot.to(tl.int64) * 64 + h_offs[None, :]
    tl.store(
        Partial + pslot * 512 + 0 + d128[:, None],
        (acc0 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 128 + d128[:, None],
        (acc1 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 256 + d128[:, None],
        (acc2 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 384 + d128[:, None],
        (acc3 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(PartialLse + slot.to(tl.int64) * 64 + h_offs, lse_val)


@libentry()
@triton.jit
def v32_uni_tle_kernel(
    Q,
    KV_u8,
    Indices,
    Partial,
    PartialLse,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    batch,
    topk,
    scale_log2,
    cap_i32,
    PARTS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SH: tl.constexpr,
    P_SH: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    QT_COPY_64: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
    MULTI_REQ: tl.constexpr = False,
    HAS_MID: tl.constexpr = False,
):
    part = tl.program_id(0)
    tiles = topk // BLOCK_N
    begin_g, end_g = uniform_part_range(part, batch * tiles, PARTS)
    if begin_g >= end_g:
        return
    first = begin_g // tiles
    first_tile = begin_g - first * tiles
    last = (end_g - 1) // tiles
    last_tile = end_g - last * tiles
    t0_end = tiles if last > first else last_tile
    k_sm0 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm1 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm2 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm3 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    r_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    p_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=P_SH)
    qt3_sm = tle.gpu.alloc((64, 128), tl.bfloat16, layout=K_SH)
    if MULTI_REQ:
        for r in range(first, last + 1):
            rs = r * tiles
            ts = tl.maximum(begin_g, rs) - rs
            te = tl.minimum(end_g, rs + tiles) - rs
            _v32_uni_req(
                Q,
                KV_u8,
                Indices,
                Partial,
                PartialLse,
                r,
                ts,
                te,
                r + part,
                q_stride_b,
                q_stride_h,
                idx_stride_b,
                scale_log2,
                cap_i32,
                k_sm0,
                k_sm1,
                k_sm2,
                k_sm3,
                r_sm,
                p_sm,
                qt3_sm,
                BLOCK_N,
                QK_MMA,
                PV_MMA,
                QT_COPY_128,
                QT_COPY_64,
                USE_ASM_DQ,
            )
            tle.gpu.metax.barrier()
    else:
        _v32_uni_req(
            Q,
            KV_u8,
            Indices,
            Partial,
            PartialLse,
            first,
            first_tile,
            t0_end,
            first + part,
            q_stride_b,
            q_stride_h,
            idx_stride_b,
            scale_log2,
            cap_i32,
            k_sm0,
            k_sm1,
            k_sm2,
            k_sm3,
            r_sm,
            p_sm,
            qt3_sm,
            BLOCK_N,
            QK_MMA,
            PV_MMA,
            QT_COPY_128,
            QT_COPY_64,
            USE_ASM_DQ,
        )
        if HAS_MID:
            if last > first + 1:
                tle.gpu.metax.barrier()
                _v32_uni_req(
                    Q,
                    KV_u8,
                    Indices,
                    Partial,
                    PartialLse,
                    first + 1,
                    0,
                    tiles,
                    first + 1 + part,
                    q_stride_b,
                    q_stride_h,
                    idx_stride_b,
                    scale_log2,
                    cap_i32,
                    k_sm0,
                    k_sm1,
                    k_sm2,
                    k_sm3,
                    r_sm,
                    p_sm,
                    qt3_sm,
                    BLOCK_N,
                    QK_MMA,
                    PV_MMA,
                    QT_COPY_128,
                    QT_COPY_64,
                    USE_ASM_DQ,
                )
        if last > first:
            tle.gpu.metax.barrier()
            _v32_uni_req(
                Q,
                KV_u8,
                Indices,
                Partial,
                PartialLse,
                last,
                0,
                last_tile,
                last + part,
                q_stride_b,
                q_stride_h,
                idx_stride_b,
                scale_log2,
                cap_i32,
                k_sm0,
                k_sm1,
                k_sm2,
                k_sm3,
                r_sm,
                p_sm,
                qt3_sm,
                BLOCK_N,
                QK_MMA,
                PV_MMA,
                QT_COPY_128,
                QT_COPY_64,
                USE_ASM_DQ,
            )


@triton.jit
def _m1_kv_loop(
    KV_page_u8,
    Indices,
    b,
    idx_stride_b,
    page_stride_bytes,
    page_shift: tl.constexpr,
    page_size,
    cap_i32,
    t_start,
    t_end,
    limit,
    scale_log2,
    qt0,
    qt1,
    qrt,
    qt2_sm,
    qt3_sm,
    k_sm0,
    k_sm1,
    k_sm2,
    k3_sm,
    r_sm,
    p_sm,
    m_i,
    l_i,
    acc0,
    acc1,
    acc2,
    acc3,
    acc_r,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    QK_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    d32 = tl.arange(0, 32)
    d16 = tl.arange(0, 16)
    d64 = tl.arange(0, 64)
    t_offs = tl.arange(0, BLOCK_N)
    if t_start < t_end:
        scale_base = page_size * 576
        idx0 = t_start * BLOCK_N + t_offs
        in_b = idx0 < limit
        ids = tl.load(
            Indices + b.to(tl.int64) * idx_stride_b + idx0,
            mask=in_b,
            other=-1,
        )
        valid = in_b & (ids >= 0) & (ids < cap_i32)
        safe_id = tl.where(valid, ids, 0).to(tl.int64)
        page = safe_id >> page_shift
        slot = safe_id - (page << page_shift)
        page_ptr = KV_page_u8 + page * page_stride_bytes
        tok_ptr = page_ptr + slot * 576
        sc_ptr = page_ptr + scale_base + slot * 8
        sc_lo = tl.load(sc_ptr.to(tl.pointer_type(tl.uint32)), mask=valid, other=0)
        sc_hi = tl.load(
            (sc_ptr + 4).to(tl.pointer_type(tl.uint32)), mask=valid, other=0
        )
        u0 = tl.load(
            (tok_ptr[:, None] + 0).to(tl.pointer_type(tl.uint32)) + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        u1 = tl.load(
            (tok_ptr[:, None] + 128).to(tl.pointer_type(tl.uint32)) + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        for tile in range(t_start, t_end):
            u2 = tl.load(
                (tok_ptr[:, None] + 256).to(tl.pointer_type(tl.uint32)) + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            u3 = tl.load(
                (tok_ptr[:, None] + 384).to(tl.pointer_type(tl.uint32)) + d16[None, :],
                mask=valid[:, None],
                other=0,
            )
            r_raw = tl.load(
                (tok_ptr[:, None] + 448).to(tl.pointer_type(tl.bfloat16))
                + d64[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            e0 = sc_lo & 0xFF
            e1 = (sc_lo >> 8) & 0xFF
            e2 = (sc_lo >> 16) & 0xFF
            e3 = (sc_lo >> 24) & 0xFF
            e4 = sc_hi & 0xFF
            e5 = (sc_hi >> 8) & 0xFF
            e6 = (sc_hi >> 16) & 0xFF
            e01 = tl.where(d32[None, :] < 16, e0[:, None], e1[:, None])
            e23 = tl.where(d32[None, :] < 16, e2[:, None], e3[:, None])
            e45 = tl.where(d32[None, :] < 16, e4[:, None], e5[:, None])
            k_sm0.store(_dq_pow2_u32(u0, e01, USE_ASM_DQ))
            k_sm1.store(_dq_pow2_u32(u1, e23, USE_ASM_DQ))
            tle.gpu.metax.barrier()
            qk = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(k_sm0.load(), QK_A),
                    qt0,
                    tl.zeros((BLOCK_N, 64), tl.float32),
                ),
                QK_MMA,
            )
            qk = tle.gpu.set_layout(
                tl.dot(tle.gpu.set_layout(k_sm1.load(), QK_A), qt1, qk), QK_MMA
            )
            k_sm2.store(_dq_pow2_u32(u2, e45, USE_ASM_DQ))
            k3_sm.store(_dq_pow2_u32(u3, e6[:, None], USE_ASM_DQ))
            r_sm.store(r_raw)
            tle.gpu.metax.barrier()
            qk = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(k_sm2.load(), QK_A),
                    tle.gpu.set_layout(tl.trans(qt2_sm.load()), QK_B),
                    qk,
                ),
                QK_MMA,
            )
            qk = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(k3_sm.load(), QK_A),
                    tle.gpu.set_layout(tl.trans(qt3_sm.load()), QK_B),
                    qk,
                ),
                QK_MMA,
            )
            qk = tle.gpu.set_layout(
                tl.dot(tle.gpu.set_layout(r_sm.load(), QK_A), qrt, qk), QK_MMA
            )
            scores = tl.where(valid[:, None], qk * scale_log2, -1.0e30)
            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(scores - tl.where(m_new > -1.0e29, m_new, 0.0)[None, :])
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new
            p_sm.store(p.to(tl.bfloat16))
            tle.gpu.metax.barrier()
            has_n = tile + 1 < t_end
            n_idx = tl.where(has_n, (tile + 1) * BLOCK_N + t_offs, 0)
            n_in = has_n & (n_idx < limit)
            ids = tl.load(
                Indices + b.to(tl.int64) * idx_stride_b + n_idx,
                mask=n_in,
                other=-1,
            )
            valid = n_in & (ids >= 0) & (ids < cap_i32)
            safe_id = tl.where(valid, ids, 0).to(tl.int64)
            page = safe_id >> page_shift
            slot = safe_id - (page << page_shift)
            page_ptr = KV_page_u8 + page * page_stride_bytes
            tok_ptr = page_ptr + slot * 576
            sc_ptr = page_ptr + scale_base + slot * 8
            sc_lo = tl.load(sc_ptr.to(tl.pointer_type(tl.uint32)), mask=valid, other=0)
            sc_hi = tl.load(
                (sc_ptr + 4).to(tl.pointer_type(tl.uint32)), mask=valid, other=0
            )
            u0 = tl.load(
                (tok_ptr[:, None] + 0).to(tl.pointer_type(tl.uint32)) + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            u1 = tl.load(
                (tok_ptr[:, None] + 128).to(tl.pointer_type(tl.uint32)) + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            p_op = tle.gpu.set_layout(p_sm.load(), PV_B)
            a_pv = tle.gpu.set_layout(alpha[None, :], PV_MMA)
            acc0 = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(k_sm0.load()), PV_A),
                    p_op,
                    acc0 * a_pv,
                ),
                PV_MMA,
            )
            acc1 = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(k_sm1.load()), PV_A),
                    p_op,
                    acc1 * a_pv,
                ),
                PV_MMA,
            )
            acc2 = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(k_sm2.load()), PV_A),
                    p_op,
                    acc2 * a_pv,
                ),
                PV_MMA,
            )
            acc3 = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(k3_sm.load()), PV_A),
                    p_op,
                    acc3 * a_pv,
                ),
                PV_MMA,
            )
            acc_r = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(r_sm.load()), PV_A),
                    p_op,
                    acc_r * a_pv,
                ),
                PV_MMA,
            )
            tle.gpu.metax.barrier_shared()
    return m_i, l_i, acc0, acc1, acc2, acc3, acc_r


@libentry()
@triton.jit
def model1_qt2sm_tle_kernel(
    Q,
    KV_page_u8,
    Indices,
    TopkLength,
    ExtraKV_u8,
    ExtraIndices,
    ExtraTopkLength,
    Partial,
    PartialLse,
    Out,
    Lse,
    Sink,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    extra_idx_stride_b,
    out_stride_b,
    out_stride_h,
    lse_stride_b,
    lse_stride_h,
    page_stride_bytes,
    extra_page_stride_bytes,
    page_shift: tl.constexpr,
    extra_page_shift: tl.constexpr,
    page_size,
    extra_page_size,
    topk,
    extra_topk,
    scale_log2,
    main_cap_i32,
    extra_cap_i32,
    SP: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SH: tl.constexpr,
    P_SH: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    QT_COPY_64: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    b = tl.program_id(0)
    sp = tl.program_id(1)
    limit = tl.minimum(tl.load(TopkLength + b), topk)
    main_tiles = (limit + BLOCK_N - 1) // BLOCK_N
    t_per = (main_tiles + SP - 1) // SP
    t_start = sp * t_per
    t_end = tl.minimum(t_start + t_per, main_tiles)
    QK_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_MMA_E: tl.constexpr = PV_MMA
    h_offs = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    k_sm0 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm1 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm2 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k3_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    r_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    p_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=P_SH)
    qt2_sm = tle.gpu.alloc((64, 128), tl.bfloat16, layout=K_SH)
    qt3_sm = tle.gpu.alloc((64, 64), tl.bfloat16, layout=K_SH)
    q_row = Q + b.to(tl.int64) * q_stride_b + h_offs[None, :] * q_stride_h
    q_row_n = Q + b.to(tl.int64) * q_stride_b + h_offs[:, None] * q_stride_h
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 0 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt1 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 128 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt2_sm.store(tl.load(q_row_n + 256 + d128[None, :]))
    qt3_sm.store(tl.load(q_row_n + 384 + d64[None, :]))
    qrt = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 448 + d64[:, None], QT_COPY_64)), QK_B
    )
    m_i = tl.full((64,), -1.0e30, tl.float32)
    l_i = tl.zeros((64,), tl.float32)
    acc0 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA_E)
    acc1 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA_E)
    acc2 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA_E)
    acc3 = tle.gpu.set_layout(tl.zeros((64, 64), tl.float32), PV_MMA_E)
    acc_r = tle.gpu.set_layout(tl.zeros((64, 64), tl.float32), PV_MMA_E)
    m_i, l_i, acc0, acc1, acc2, acc3, acc_r = _m1_kv_loop(
        KV_page_u8,
        Indices,
        b,
        idx_stride_b,
        page_stride_bytes,
        page_shift,
        page_size,
        main_cap_i32,
        t_start,
        t_end,
        limit,
        scale_log2,
        qt0,
        qt1,
        qrt,
        qt2_sm,
        qt3_sm,
        k_sm0,
        k_sm1,
        k_sm2,
        k3_sm,
        r_sm,
        p_sm,
        m_i,
        l_i,
        acc0,
        acc1,
        acc2,
        acc3,
        acc_r,
        BLOCK_N,
        QK_MMA,
        PV_MMA,
        USE_ASM_DQ,
    )
    if HAS_EXTRA:
        ex_limit = tl.minimum(tl.load(ExtraTopkLength + b), extra_topk)
        ex_tiles = (ex_limit + BLOCK_N - 1) // BLOCK_N
        ex_per = (ex_tiles + SP - 1) // SP
        ex_start = sp * ex_per
        ex_end = tl.minimum(ex_start + ex_per, ex_tiles)
        m_i, l_i, acc0, acc1, acc2, acc3, acc_r = _m1_kv_loop(
            ExtraKV_u8,
            ExtraIndices,
            b,
            extra_idx_stride_b,
            extra_page_stride_bytes,
            extra_page_shift,
            extra_page_size,
            extra_cap_i32,
            ex_start,
            ex_end,
            ex_limit,
            scale_log2,
            qt0,
            qt1,
            qrt,
            qt2_sm,
            qt3_sm,
            k_sm0,
            k_sm1,
            k_sm2,
            k3_sm,
            r_sm,
            p_sm,
            m_i,
            l_i,
            acc0,
            acc1,
            acc2,
            acc3,
            acc_r,
            BLOCK_N,
            QK_MMA,
            PV_MMA,
            USE_ASM_DQ,
        )
    nonempty = (l_i > 0.0) & (m_i > -1.0e29)
    safe_l = tl.where(nonempty, l_i, 1.0)
    factor = tl.where(nonempty, 1.0 / safe_l, 0.0)
    lse_val = tl.where(nonempty, m_i + tl.log2(safe_l), -float("inf"))
    if DIRECT_OUT:
        natural = tl.where(nonempty, lse_val * LN2, float("inf"))
        if HAS_SINK:
            factor *= sink_factor(Sink, h_offs, natural)
        out_base = Out + b.to(tl.int64) * out_stride_b + h_offs[None, :] * out_stride_h
        tl.store(out_base + 0 + d128[:, None], (acc0 * factor[None, :]).to(tl.bfloat16))
        tl.store(
            out_base + 128 + d128[:, None], (acc1 * factor[None, :]).to(tl.bfloat16)
        )
        tl.store(
            out_base + 256 + d128[:, None], (acc2 * factor[None, :]).to(tl.bfloat16)
        )
        tl.store(
            out_base + 384 + d64[:, None], (acc3 * factor[None, :]).to(tl.bfloat16)
        )
        tl.store(
            out_base + 448 + d64[:, None], (acc_r * factor[None, :]).to(tl.bfloat16)
        )
        tl.store(Lse + b.to(tl.int64) * lse_stride_b + h_offs * lse_stride_h, natural)
    else:
        pslot = (b.to(tl.int64) * SP + sp) * 64 + h_offs[None, :]
        tl.store(
            Partial + pslot * 512 + 0 + d128[:, None],
            (acc0 * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(
            Partial + pslot * 512 + 128 + d128[:, None],
            (acc1 * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(
            Partial + pslot * 512 + 256 + d128[:, None],
            (acc2 * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(
            Partial + pslot * 512 + 384 + d64[:, None],
            (acc3 * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(
            Partial + pslot * 512 + 448 + d64[:, None],
            (acc_r * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(PartialLse + (b.to(tl.int64) * SP + sp) * 64 + h_offs, lse_val)


@triton.jit
def m1_prefix_kernel(
    TopkLength,
    ExtraTopkLength,
    PrefixTiles,
    batch,
    topk,
    extra_topk,
    HAS_EXTRA: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    acc = 0
    tl.store(PrefixTiles, 0)
    for b in range(batch):
        lim = tl.minimum(tl.load(TopkLength + b), topk)
        tiles = (lim + BLOCK_N - 1) // BLOCK_N
        if HAS_EXTRA:
            ex_lim = tl.minimum(tl.load(ExtraTopkLength + b), extra_topk)
            tiles += (ex_lim + BLOCK_N - 1) // BLOCK_N
        acc += tiles
        tl.store(PrefixTiles + b + 1, acc)


@triton.jit
def _m1_uni_req(
    Q,
    KV_page_u8,
    Indices,
    TopkLength,
    ExtraKV_u8,
    ExtraIndices,
    ExtraTopkLength,
    Partial,
    PartialLse,
    r,
    t_start,
    t_end,
    slot,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    extra_idx_stride_b,
    page_stride_bytes,
    extra_page_stride_bytes,
    page_shift: tl.constexpr,
    extra_page_shift: tl.constexpr,
    page_size,
    extra_page_size,
    topk,
    extra_topk,
    scale_log2,
    main_cap_i32,
    extra_cap_i32,
    k_sm0,
    k_sm1,
    k_sm2,
    k3_sm,
    r_sm,
    p_sm,
    qt2_sm,
    qt3_sm,
    HAS_EXTRA: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    QT_COPY_64: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    QK_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_MMA_E: tl.constexpr = PV_MMA
    h_offs = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    q_row = Q + r.to(tl.int64) * q_stride_b + h_offs[None, :] * q_stride_h
    q_row_n = Q + r.to(tl.int64) * q_stride_b + h_offs[:, None] * q_stride_h
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 0 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt1 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 128 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt2_sm.store(tl.load(q_row_n + 256 + d128[None, :]))
    qt3_sm.store(tl.load(q_row_n + 384 + d64[None, :]))
    qrt = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 448 + d64[:, None], QT_COPY_64)), QK_B
    )
    m_i = tl.full((64,), -1.0e30, tl.float32)
    l_i = tl.zeros((64,), tl.float32)
    acc0 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA_E)
    acc1 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA_E)
    acc2 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA_E)
    acc3 = tle.gpu.set_layout(tl.zeros((64, 64), tl.float32), PV_MMA_E)
    acc_r = tle.gpu.set_layout(tl.zeros((64, 64), tl.float32), PV_MMA_E)
    limit = tl.minimum(tl.load(TopkLength + r), topk)
    m_tiles = (limit + BLOCK_N - 1) // BLOCK_N
    m_e = tl.minimum(t_end, m_tiles)
    m_i, l_i, acc0, acc1, acc2, acc3, acc_r = _m1_kv_loop(
        KV_page_u8,
        Indices,
        r,
        idx_stride_b,
        page_stride_bytes,
        page_shift,
        page_size,
        main_cap_i32,
        t_start,
        m_e,
        limit,
        scale_log2,
        qt0,
        qt1,
        qrt,
        qt2_sm,
        qt3_sm,
        k_sm0,
        k_sm1,
        k_sm2,
        k3_sm,
        r_sm,
        p_sm,
        m_i,
        l_i,
        acc0,
        acc1,
        acc2,
        acc3,
        acc_r,
        BLOCK_N,
        QK_MMA,
        PV_MMA,
        USE_ASM_DQ,
    )
    if HAS_EXTRA:
        ex_limit = tl.minimum(tl.load(ExtraTopkLength + r), extra_topk)
        ex_s = tl.maximum(0, t_start - m_tiles)
        ex_e = t_end - m_tiles
        m_i, l_i, acc0, acc1, acc2, acc3, acc_r = _m1_kv_loop(
            ExtraKV_u8,
            ExtraIndices,
            r,
            extra_idx_stride_b,
            extra_page_stride_bytes,
            extra_page_shift,
            extra_page_size,
            extra_cap_i32,
            ex_s,
            ex_e,
            ex_limit,
            scale_log2,
            qt0,
            qt1,
            qrt,
            qt2_sm,
            qt3_sm,
            k_sm0,
            k_sm1,
            k_sm2,
            k3_sm,
            r_sm,
            p_sm,
            m_i,
            l_i,
            acc0,
            acc1,
            acc2,
            acc3,
            acc_r,
            BLOCK_N,
            QK_MMA,
            PV_MMA,
            USE_ASM_DQ,
        )
    nonempty = (l_i > 0.0) & (m_i > -1.0e29)
    safe_l = tl.where(nonempty, l_i, 1.0)
    factor = tl.where(nonempty, 1.0 / safe_l, 0.0)
    lse_val = tl.where(nonempty, m_i + tl.log2(safe_l), -float("inf"))
    pslot = slot.to(tl.int64) * 64 + h_offs[None, :]
    tl.store(
        Partial + pslot * 512 + 0 + d128[:, None],
        (acc0 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 128 + d128[:, None],
        (acc1 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 256 + d128[:, None],
        (acc2 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 384 + d64[:, None],
        (acc3 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 448 + d64[:, None],
        (acc_r * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(PartialLse + slot.to(tl.int64) * 64 + h_offs, lse_val)


@libentry()
@triton.jit
def model1_uni_tle_kernel(
    Q,
    KV_page_u8,
    Indices,
    TopkLength,
    ExtraKV_u8,
    ExtraIndices,
    ExtraTopkLength,
    PrefixTiles,
    Partial,
    PartialLse,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    extra_idx_stride_b,
    page_stride_bytes,
    extra_page_stride_bytes,
    page_shift: tl.constexpr,
    extra_page_shift: tl.constexpr,
    page_size,
    extra_page_size,
    batch,
    topk,
    extra_topk,
    scale_log2,
    main_cap_i32,
    extra_cap_i32,
    PARTS: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SH: tl.constexpr,
    P_SH: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    QT_COPY_64: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    part = tl.program_id(0)
    total = tl.load(PrefixTiles + batch)
    begin_g, end_g = uniform_part_range(part, total, PARTS)
    if begin_g >= end_g:
        return
    k_sm0 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm1 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm2 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k3_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    r_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    p_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=P_SH)
    qt2_sm = tle.gpu.alloc((64, 128), tl.bfloat16, layout=K_SH)
    qt3_sm = tle.gpu.alloc((64, 64), tl.bfloat16, layout=K_SH)
    lo = 0
    hi = batch
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(PrefixTiles + mid) <= begin_g:
            lo = mid
        else:
            hi = mid
    r = lo
    cur_start = tl.load(PrefixTiles + r)
    while cur_start < end_g:
        cur_end = tl.load(PrefixTiles + r + 1)
        if cur_end > cur_start:
            t_start = tl.maximum(begin_g, cur_start) - cur_start
            t_end = tl.minimum(end_g, cur_end) - cur_start
            _m1_uni_req(
                Q,
                KV_page_u8,
                Indices,
                TopkLength,
                ExtraKV_u8,
                ExtraIndices,
                ExtraTopkLength,
                Partial,
                PartialLse,
                r,
                t_start,
                t_end,
                r + part,
                q_stride_b,
                q_stride_h,
                idx_stride_b,
                extra_idx_stride_b,
                page_stride_bytes,
                extra_page_stride_bytes,
                page_shift,
                extra_page_shift,
                page_size,
                extra_page_size,
                topk,
                extra_topk,
                scale_log2,
                main_cap_i32,
                extra_cap_i32,
                k_sm0,
                k_sm1,
                k_sm2,
                k3_sm,
                r_sm,
                p_sm,
                qt2_sm,
                qt3_sm,
                HAS_EXTRA,
                BLOCK_N,
                QK_MMA,
                PV_MMA,
                QT_COPY_128,
                QT_COPY_64,
                USE_ASM_DQ,
            )
            tle.gpu.metax.barrier()
        r += 1
        cur_start = cur_end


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
        (acc * factor[:, None]).to(tl.bfloat16),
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
        (acc * factor).to(tl.bfloat16),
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
        (acc * factor[:, None]).to(tl.bfloat16),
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
        (acc * factor[:, None]).to(tl.bfloat16),
    )
    tl.store(Lse + b.to(tl.int64) * lse_stride_b + h_offs * lse_stride_h, natural)
