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

"""Shared MetaX INT8 FlashMLA FlagTree TLE kernels, layouts, and helpers."""

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - non-FlagTree Triton builds
    tle = None

from flaggems_vllm.utils import libentry


@functools.lru_cache(maxsize=None)
def is_supported_metax_device(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (8, 0)


def device_index_of(tensor: torch.Tensor) -> int:
    index = tensor.device.index
    return torch.cuda.current_device() if index is None else index


@functools.lru_cache(maxsize=1)
def has_metax_commonir_tle() -> bool:
    """Return True when FlagTree MetaX CommonIR TLE (PR #1834+) is available."""
    if tle is None:
        return False
    try:
        import triton._common_ir as common_ir

        if not getattr(common_ir, "ENABLED", False):
            return False
        gpu = getattr(tle, "gpu", None)
        metax = getattr(gpu, "metax", None)
        if gpu is None or metax is None:
            return False
        required_gpu = (
            "alloc",
            "async_commit_group",
            "async_wait_group",
            "copy",
            "distributed_linear_layout",
            "set_layout",
            "swizzled_shared_layout",
        )
        required_metax = (
            "DotOperandEncoding",
            "MmaEncoding",
            "barrier",
            "barrier_shared",
        )
        ok = all(hasattr(gpu, name) for name in required_gpu) and all(
            hasattr(metax, name) for name in required_metax
        )
        return ok
    except Exception:
        return False


def _make_qt_copy_layout(k_dim: int, bh: int, wm: int, wn: int):
    regs = [[1, 0], [2, 0], [4, 0], [8, 0]]
    k_bit = 64
    while k_bit < k_dim:
        regs.append([k_bit, 0])
        k_bit <<= 1
    lanes = [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [32, 0]]
    n_warps = [[0, 16 << i] for i in range(wn.bit_length() - 1)]
    m_warps = [[0, 0] for _ in range(wm.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(
        regs, lanes, n_warps + m_warps, [], [k_dim, bh]
    )


def _make_qrt_copy_layout(bh: int, wm: int, wn: int):
    regs = [[1, 0], [2, 0], [4, 0], [32, 0]]
    lanes = [[0, 1], [0, 2], [0, 4], [0, 8], [8, 0], [16, 0]]
    n_warps = [[0, 16 << i] for i in range(wn.bit_length() - 1)]
    m_warps = [[0, 0] for _ in range(wm.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(
        regs, lanes, n_warps + m_warps, [], [64, bh]
    )


def _make_v_lds_i8(vdim: int, wm: int, wn: int):
    m_tiles = vdim // (16 * wm)
    if m_tiles == 4:
        regs = [[0, 1], [0, 2], [1, 0], [2, 0], [4, 0], [8, 0]]
        lanes = [[0, 4], [0, 8], [0, 16], [0, 32], [16, 0], [32, 0]]
        w_stride = 64
    else:
        regs = [[0, 1], [1, 0], [2, 0], [4, 0], [8, 0]]
        lanes = [[0, 2], [0, 4], [0, 8], [0, 16], [16, 0], [32, 0]]
        w_stride = 32
    n_warps = [[0, 0] for _ in range(wn.bit_length() - 1)]
    m_warps = [[0, w_stride << i] for i in range(wm.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(
        regs, lanes, n_warps + m_warps, [], [64, vdim]
    )


def _make_mma_out_lin(m_dim: int, n_dim: int, wm: int, wn: int):
    regs = [[1, 0], [2, 0]]
    n_bit = 16 * wn
    while n_bit < n_dim:
        regs.append([0, n_bit])
        n_bit <<= 1
    m_bit = 16 * wm
    while m_bit < m_dim:
        regs.append([m_bit, 0])
        m_bit <<= 1
    lanes = [[0, 1], [0, 2], [0, 4], [0, 8], [4, 0], [8, 0]]
    n_warps = [[0, 16 << i] for i in range(wn.bit_length() - 1)]
    m_warps = [[16 << i, 0] for i in range(wm.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(
        regs, lanes, n_warps + m_warps, [], [m_dim, n_dim]
    )


@functools.lru_cache(maxsize=1)
def get_metax_tle_layouts() -> dict[str, object]:
    """Lazily construct and cache MetaX CommonIR TLE shared/MMA/copy layouts."""
    k_sh = tle.gpu.swizzled_shared_layout(
        16, 2, 8, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )
    r_sh = tle.gpu.swizzled_shared_layout(
        8, 1, 8, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )
    p_sh = tle.gpu.swizzled_shared_layout(
        16, 2, 4, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )
    return {
        "k_sh": k_sh,
        "r_sh": r_sh,
        "p_sh": p_sh,
        # Staged Scores (4 warps, BH=64, 16-24 KB -> 2 CTAs/SM)
        "qk_1x4": tle.gpu.metax.MmaEncoding((2, 0), (1, 4), (1, 1, 16)),
        "rope_1x4": tle.gpu.metax.MmaEncoding((2, 0), (1, 4), (1, 1, 8)),
        "qt_128_1x4": _make_qt_copy_layout(128, 64, 1, 4),
        "qrt_1x4": _make_qrt_copy_layout(64, 1, 4),
        "mma_1x4_lin": _make_mma_out_lin(64, 64, 1, 4),
        # Staged Values (VDIM=512 8w 48KB & VDIM=256 4w 32KB -> 2 CTAs/SM)
        "pv_8x1": tle.gpu.metax.MmaEncoding((2, 0), (8, 1), (1, 1, 16)),
        "v_lds_512": _make_v_lds_i8(512, 8, 1),
        "u32_w8": tle.gpu.distributed_linear_layout(
            [[0, 1], [0, 16]],
            [[1, 0], [2, 0], [4, 0], [8, 0], [0, 2], [0, 4]],
            [[0, 8], [16, 0], [32, 0]],
            [],
            [64, 32],
        ),
        "pv_4x1": tle.gpu.metax.MmaEncoding((2, 0), (4, 1), (1, 1, 16)),
        "v_lds_256": _make_v_lds_i8(256, 4, 1),
        "u32_w4": tle.gpu.distributed_linear_layout(
            [[0, 1], [0, 8], [0, 16]],
            [[1, 0], [2, 0], [4, 0], [8, 0], [0, 2], [0, 4]],
            [[16, 0], [32, 0]],
            [],
            [64, 32],
        ),
        # Fused 32 KB auto-aliased 4-warp kernels (BH=16 & BH=32 -> 2 CTAs/SM)
        "qk_4x1": tle.gpu.metax.MmaEncoding((2, 0), (4, 1), (1, 1, 16)),
        "rope_4x1": tle.gpu.metax.MmaEncoding((2, 0), (4, 1), (1, 1, 8)),
        "qt_128_4x1": _make_qt_copy_layout(128, 16, 4, 1),
        "qrt_4x1": _make_qrt_copy_layout(16, 4, 1),
        "v_lds_128_4x1": _make_v_lds_i8(128, 4, 1),
        "qk_2x2": tle.gpu.metax.MmaEncoding((2, 0), (2, 2), (1, 1, 16)),
        "rope_2x2": tle.gpu.metax.MmaEncoding((2, 0), (2, 2), (1, 1, 8)),
        "qt_128_2x2": _make_qt_copy_layout(128, 32, 2, 2),
        "qrt_2x2": _make_qrt_copy_layout(32, 2, 2),
    }


# ---------------------------------------------------------------------------
# Pure FlagTree#1834 TLE Kernels (Shared by MetaX Dense & Sparse FlashMLA)
# ---------------------------------------------------------------------------


@libentry()
@triton.jit
def scores_tle_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    SelScales,
    Table,
    Lengths,
    BatchOrder,
    ScoresU16,
    PageExp,
    SplitStats,
    GlobalExp,
    OutputScale,
    LSE,
    RowBad,
    B_OFFSET,
    TABLE_STRIDE: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    CAP: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    IS_SPARSE: tl.constexpr,
    RAW_INDICES: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    CAUSAL: tl.constexpr,
    DIRECT_EXP: tl.constexpr,
    REPAIR_ONLY: tl.constexpr,
    HAS_BATCH_ORDER: tl.constexpr,
    QK_MMA: tl.constexpr,
    ROPE_MMA: tl.constexpr,
    QT_COPY: tl.constexpr,
    QRT_COPY: tl.constexpr,
    K_SHARED: tl.constexpr,
    R_SHARED: tl.constexpr,
    U16_STORE: tl.constexpr,
):
    split = tl.program_id(0)
    head_tile = tl.program_id(1)
    local_b = tl.program_id(2)
    if REPAIR_ONLY:
        bad_idx = (split * tl.num_programs(2) + local_b) * tl.num_programs(
            1
        ) + head_tile
        if tl.load(RowBad + bad_idx) == 0:
            return
    if HAS_BATCH_ORDER:
        batch = tl.load(BatchOrder + local_b)
        ws_b = batch
    else:
        batch = local_b + B_OFFSET
        ws_b = local_b
    merged: tl.constexpr = H * SQ
    heads = head_tile * 64 + tl.arange(0, 64)
    q_row = batch.to(tl.int64) * merged + heads
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    qt0 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row[None, :] * 512 + 0 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt1 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row[None, :] * 512 + 128 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt2 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row[None, :] * 512 + 256 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt3 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row[None, :] * 512 + 384 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    if HAS_ROPE:
        ROPE_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, ROPE_MMA)
        ROPE_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, ROPE_MMA)
        qrt = tle.gpu.set_layout(
            tl.load(
                tle.gpu.set_layout(QR + q_row[None, :] * 64 + d64[:, None], QRT_COPY)
            ),
            ROPE_OP_B,
        )
    qs = tl.load(QS + q_row) * SCALE_LOG2
    if IS_SPARSE and RAW_INDICES:
        length = CAP
        pages: tl.constexpr = CAP // 64
    else:
        length = tl.load(Lengths + batch)
        pages = tl.cdiv(length, 64)
    if CAUSAL:
        bound = tl.maximum(length - SQ + (heads // H) + 1, 0)
    begin = pages * split // SPLITS
    end = pages * (split + 1) // SPLITS
    max_pages: tl.constexpr = CAP // 64

    k_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
    k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
    if HAS_ROPE:
        r_sm = tle.gpu.alloc((64, 64), QR.dtype.element_ty, layout=R_SHARED)
    if DIRECT_EXP:
        den_acc = tle.gpu.set_layout(tl.zeros((64, 64), tl.float32), QK_MMA)
        split_tot_exp = tl.full((64,), -1000000.0, tl.float32)
    else:
        split_max = tl.full((64,), -float("inf"), tl.float32)
        split_tot_exp = tl.full((64,), -1000000.0, tl.float32)
        split_den = tl.zeros((64,), tl.float32)

    c_off = (
        ((heads[None, :] // 16) * 16 + (tokens[:, None] // 4)) * 16
        + (heads[None, :] % 16)
    ) * 4 + (tokens[:, None] % 4)
    for page_idx in range(begin, end):
        if IS_SPARSE:
            if RAW_INDICES:
                tok = tl.load(
                    Table + batch.to(tl.int64) * TABLE_STRIDE + page_idx * 64 + tokens
                )
                ks_raw = tl.load(
                    SelScales
                    + batch.to(tl.int64) * TABLE_STRIDE
                    + page_idx * 64
                    + tokens
                )
                valid = ks_raw >= 0.0
                ks = tl.where(valid, ks_raw, 0.0)
                safe = tl.where(valid, tok, 0).to(tl.int64)
            else:
                valid = page_idx * 64 + tokens < length
                tok = tl.load(
                    Table + batch.to(tl.int64) * TABLE_STRIDE + page_idx * 64 + tokens,
                    mask=valid,
                    other=0,
                )
                safe = tl.where(valid, tok, 0).to(tl.int64)
                ks = tl.load(KS + safe, mask=valid, other=0.0)
            row_off = safe * 512
        else:
            pg = tl.load(Table + batch.to(tl.int64) * TABLE_STRIDE + page_idx).to(
                tl.int64
            )
            valid = page_idx * 64 + tokens < length
            row_off = (pg * 64 + tokens) * 512
            ks = tl.load(KS + pg * 64 + tokens, mask=valid, other=0.0)
        tle.gpu.copy(
            KV + row_off[:, None] + 0 + d128[None, :],
            k_sm0,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.copy(
            KV + row_off[:, None] + 128 + d128[None, :],
            k_sm1,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        if HAS_ROPE:
            if IS_SPARSE:
                tle.gpu.copy(
                    KR + safe[:, None] * 64 + d64[None, :],
                    r_sm,
                    (64, 64),
                    mask=valid[:, None],
                    is_async=True,
                )
            else:
                tle.gpu.copy(
                    KR + (pg * 64 + tokens[:, None]) * 64 + d64[None, :],
                    r_sm,
                    (64, 64),
                    mask=valid[:, None],
                    is_async=True,
                )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm0.load(), QK_OP_A),
                qt0,
                tl.zeros((64, 64), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        tle.gpu.metax.barrier_shared()
        tle.gpu.copy(
            KV + row_off[:, None] + 256 + d128[None, :],
            k_sm0,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm1.load(), QK_OP_A),
                qt1,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        if HAS_ROPE:
            rope_s = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(r_sm.load(), ROPE_OP_A),
                    qrt,
                    tl.zeros((64, 64), tl.float32),
                ),
                ROPE_MMA,
            )
        tle.gpu.metax.barrier_shared()
        tle.gpu.copy(
            KV + row_off[:, None] + 384 + d128[None, :],
            k_sm1,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm0.load(), QK_OP_A),
                qt2,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm1.load(), QK_OP_A),
                qt3,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        tle.gpu.metax.barrier_shared()
        score_f = qk.to(tl.float32) + rope_s if HAS_ROPE else qk.to(tl.float32)
        if CAUSAL:
            attend = (page_idx * 64 + tokens[:, None]) < bound[None, :]
            scores = tl.where(
                attend, score_f * qs[None, :] * ks[:, None], -float("inf")
            )
        else:
            scores = tl.where(
                valid[:, None], score_f * qs[None, :] * ks[:, None], -float("inf")
            )
        if DIRECT_EXP:
            probs = tl.exp2(scores)
            den_acc += probs
            weighted = probs * ks[:, None]
            ppeak = tl.max(weighted, axis=0)
            bits = ppeak.to(tl.uint32, bitcast=True)
            exp_i = tl.maximum(
                ((bits >> 23).to(tl.int32) - 127 - 14)
                + (((bits & 0x7FFFFF) > 0x7E0000).to(tl.int32)),
                -100,
            )
            inv_ps = (((127 - exp_i).to(tl.uint32)) << 23).to(tl.float32, bitcast=True)
            u16 = (weighted * inv_ps[None, :] + 0.5).to(tl.uint16)
            page_base = (ws_b.to(tl.int64) * max_pages + page_idx) * merged * 64
            tl.store(tle.gpu.set_layout(ScoresU16 + page_base + c_off, U16_STORE), u16)
            tl.store(
                PageExp + (ws_b.to(tl.int64) * max_pages + page_idx) * merged + heads,
                exp_i,
            )
            split_tot_exp = tl.maximum(split_tot_exp, exp_i.to(tl.float32))
        else:
            pmax_raw = tl.max(scores, axis=0)
            has_valid = pmax_raw > -1e30
            safe_raw = tl.where(has_valid, pmax_raw, 0.0)
            xi = safe_raw.to(tl.int32)
            pmax_i = xi + (safe_raw > xi.to(tl.float32)).to(tl.int32)
            safe_pmax = pmax_i.to(tl.float32)
            pmax = tl.where(has_valid, safe_pmax, -float("inf"))
            probs = tl.exp2(scores - safe_pmax[None, :])
            psum = tl.sum(probs, axis=0)
            weighted = probs * ks[:, None]
            ppeak = tl.max(weighted, axis=0)
            bits = ppeak.to(tl.uint32, bitcast=True)
            exp_i = tl.maximum(
                ((bits >> 23).to(tl.int32) - 127 - 14)
                + (((bits & 0x7FFFFF) > 0x7E0000).to(tl.int32)),
                -100,
            )
            inv_ps = (((127 - exp_i).to(tl.uint32)) << 23).to(tl.float32, bitcast=True)
            u16 = (weighted * inv_ps[None, :] + 0.5).to(tl.uint16)
            page_base = (ws_b.to(tl.int64) * max_pages + page_idx) * merged * 64
            tl.store(tle.gpu.set_layout(ScoresU16 + page_base + c_off, U16_STORE), u16)
            tot_exp_i = tl.where(has_valid, pmax_i + exp_i, -1000000)
            tl.store(
                PageExp + (ws_b.to(tl.int64) * max_pages + page_idx) * merged + heads,
                tot_exp_i,
            )
            raised = tl.maximum(split_max, pmax)
            safe_r = tl.where(raised == -float("inf"), 0.0, raised)
            split_den = split_den * tl.exp2(split_max - safe_r) + psum * tl.exp2(
                pmax - safe_r
            )
            split_tot_exp = tl.maximum(split_tot_exp, tot_exp_i.to(tl.float32))
            split_max = raised

    if SPLITS == 1:
        if DIRECT_EXP:
            den = tl.sum(den_acc, axis=0)
            g_exp_i = tl.maximum(split_tot_exp, -100.0).to(tl.int32)
            osc = tl.exp2(g_exp_i.to(tl.float32)) / tl.where(den > 0.0, den, 1.0)
            lse = tl.where(den > 0.0, tl.log(den), float("inf"))
            bad_head = (begin < end) & (
                (den <= 1e-3)
                | (den >= 1e14)
                | (den != den)
                | (split_tot_exp > 80.0)
                | (split_tot_exp < -80.0)
            )
            bad_ptr = RowBad + local_b * tl.num_programs(1) + head_tile
            tl.store(
                bad_ptr + tl.zeros((64,), tl.int32),
                tl.full((64,), 1, tl.int32),
                mask=bad_head,
            )
        else:
            safe_g = tl.where(split_max == -float("inf"), 0.0, split_max)
            g_exp_i = tl.maximum(split_tot_exp, safe_g - 100.0).to(tl.int32)
            osc = tl.exp2(g_exp_i.to(tl.float32) - safe_g) / tl.where(
                split_den > 0.0, split_den, 1.0
            )
            lse = tl.where(
                split_den > 0.0,
                split_max * 0.6931471805599453 + tl.log(split_den),
                float("inf"),
            )
            if REPAIR_ONLY:
                tl.store(RowBad + local_b * tl.num_programs(1) + head_tile, 0)
        tl.store(GlobalExp + ws_b.to(tl.int64) * merged + heads, g_exp_i)
        tl.store(OutputScale + ws_b.to(tl.int64) * merged + heads, osc)
        tl.store(LSE + (batch.to(tl.int64) * H + heads % H) * SQ + heads // H, lse)
    else:
        st_off = (ws_b.to(tl.int64) * SPLITS + split) * 3 * merged + heads
        if DIRECT_EXP:
            den = tl.sum(den_acc, axis=0)
            smax = tl.where(den > 0.0, 0.0, -float("inf"))
            tl.store(SplitStats + st_off, smax)
            tl.store(SplitStats + st_off + merged, split_tot_exp)
            tl.store(SplitStats + st_off + 2 * merged, den)
            bad_head = (begin < end) & (
                (den <= 1e-3)
                | (den >= 1e14)
                | (den != den)
                | (split_tot_exp > 80.0)
                | (split_tot_exp < -80.0)
            )
            bad_ptr = (
                RowBad
                + (split * tl.num_programs(2) + local_b) * tl.num_programs(1)
                + head_tile
            )
            tl.store(
                bad_ptr + tl.zeros((64,), tl.int32),
                tl.full((64,), 1, tl.int32),
                mask=bad_head,
            )
        else:
            tl.store(SplitStats + st_off, split_max)
            tl.store(SplitStats + st_off + merged, split_tot_exp)
            tl.store(SplitStats + st_off + 2 * merged, split_den)
            if REPAIR_ONLY:
                bad_idx = (split * tl.num_programs(2) + local_b) * tl.num_programs(
                    1
                ) + head_tile
                tl.store(RowBad + bad_idx, 0)


@triton.jit
def _load_rebase_p32_swar(
    ScoresU32,
    PageExp,
    g_exp,
    ws_b,
    page_idx,
    max_pages,
    merged,
    heads,
    c_off_u32,
    U32_LOAD: tl.constexpr,
):
    page_base_u32 = (ws_b.to(tl.int64) * max_pages + page_idx) * merged * 32
    packed = tl.load(
        tle.gpu.set_layout(ScoresU32 + page_base_u32 + c_off_u32, U32_LOAD)
    )
    p_exp = tl.load(
        PageExp + (ws_b.to(tl.int64) * max_pages + page_idx) * merged + heads
    )
    shift = tl.minimum(tl.maximum(g_exp - p_exp, 0), 16).to(tl.uint32)
    bias = ((1 << shift) >> 1) * 0x10001
    mask = (0xFFFF >> shift) * 0x10001
    reb = (((packed + bias[:, None]) >> shift[:, None]) & mask[:, None]) + 0x00800080
    lo16 = (reb & 0xFFFF).to(tl.int32)
    hi16 = (reb >> 16).to(tl.int32)
    p_hi = tl.join((lo16 >> 8).to(tl.int8), (hi16 >> 8).to(tl.int8)).reshape(64, 64)
    p_lo = tl.join(
        ((lo16 & 255) - 128).to(tl.int8), ((hi16 & 255) - 128).to(tl.int8)
    ).reshape(64, 64)
    return p_hi, p_lo


@libentry()
@triton.jit
def values_tle_db_swar_kernel(
    KV,
    Table,
    Lengths,
    BatchOrder,
    ScoresU32,
    PageExp,
    SplitStats,
    GlobalExp,
    OutputScale,
    Output,
    LSE,
    Partial,
    B_OFFSET,
    B_CHUNK,
    TABLE_STRIDE: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    CAP: tl.constexpr,
    CACHE_TOKENS: tl.constexpr,
    SPLITS: tl.constexpr,
    VDIM: tl.constexpr,
    IS_SPARSE: tl.constexpr,
    RAW_INDICES: tl.constexpr,
    HAS_BATCH_ORDER: tl.constexpr,
    FOLD_SC_SPLITS: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
    P_SHARED: tl.constexpr,
    U32_LOAD: tl.constexpr,
):
    v_tile = tl.program_id(0)
    head_tile = tl.program_id(1)
    job = tl.program_id(2)
    if HAS_BATCH_ORDER:
        local_b = job // SPLITS
        split = job % SPLITS
        batch = tl.load(BatchOrder + local_b)
        ws_b = batch
    else:
        local_b = job % B_CHUNK
        split = job // B_CHUNK
        batch = local_b + B_OFFSET
        ws_b = local_b
    merged: tl.constexpr = H * SQ
    WM: tl.constexpr = VDIM // 64
    heads = head_tile * 64 + tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    dims = v_tile * VDIM + tl.arange(0, VDIM)
    tok_pairs = tl.arange(0, 32)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    if IS_SPARSE and RAW_INDICES:
        length = CAP
        pages: tl.constexpr = CAP // 64
    else:
        length = tl.load(Lengths + batch)
        pages = tl.cdiv(length, 64)
    begin = pages * split // SPLITS
    end = pages * (split + 1) // SPLITS
    max_pages: tl.constexpr = CAP // 64

    if FOLD_SC_SPLITS > 0:
        gmax = tl.full((64,), -float("inf"), tl.float32)
        gte = tl.full((64,), -1000000.0, tl.float32)
        for s in range(FOLD_SC_SPLITS):
            st = (ws_b.to(tl.int64) * FOLD_SC_SPLITS + s) * 3 * merged + heads
            gmax = tl.maximum(gmax, tl.load(SplitStats + st))
            gte = tl.maximum(gte, tl.load(SplitStats + st + merged))
        safe = tl.where(gmax == -float("inf"), 0.0, gmax)
        g_exp = tl.maximum(gte, safe - 100.0).to(tl.int32)
        if SPLITS == 1:
            den = tl.zeros((64,), tl.float32)
            for s in range(FOLD_SC_SPLITS):
                st = (ws_b.to(tl.int64) * FOLD_SC_SPLITS + s) * 3 * merged + heads
                den += tl.load(SplitStats + st + 2 * merged) * tl.exp2(
                    tl.load(SplitStats + st) - safe
                )
            osc_folded = tl.exp2(g_exp.to(tl.float32) - safe) / tl.where(
                den > 0.0, den, 1.0
            )
            if v_tile == 0:
                lse = tl.where(
                    den > 0.0, gmax * 0.6931471805599453 + tl.log(den), float("inf")
                )
                tl.store(
                    LSE + (batch.to(tl.int64) * H + heads % H) * SQ + heads // H, lse
                )
        elif split == 0 and v_tile == 0:
            den = tl.zeros((64,), tl.float32)
            for s in range(FOLD_SC_SPLITS):
                st = (ws_b.to(tl.int64) * FOLD_SC_SPLITS + s) * 3 * merged + heads
                den += tl.load(SplitStats + st + 2 * merged) * tl.exp2(
                    tl.load(SplitStats + st) - safe
                )
            osc_store = tl.exp2(g_exp.to(tl.float32) - safe) / tl.where(
                den > 0.0, den, 1.0
            )
            lse = tl.where(
                den > 0.0, gmax * 0.6931471805599453 + tl.log(den), float("inf")
            )
            tl.store(OutputScale + ws_b.to(tl.int64) * merged + heads, osc_store)
            tl.store(LSE + (batch.to(tl.int64) * H + heads % H) * SQ + heads // H, lse)
    else:
        g_exp = tl.load(GlobalExp + ws_b.to(tl.int64) * merged + heads)

    v_sm = tle.gpu.alloc((64, VDIM), tl.int8, layout=K_SHARED)
    p_hi0 = tle.gpu.alloc((64, 64), tl.int8, layout=P_SHARED)
    p_lo0 = tle.gpu.alloc((64, 64), tl.int8, layout=P_SHARED)
    p_hi1 = tle.gpu.alloc((64, 64), tl.int8, layout=P_SHARED)
    p_lo1 = tle.gpu.alloc((64, 64), tl.int8, layout=P_SHARED)
    acc_hi = tle.gpu.set_layout(tl.zeros((VDIM, 64), tl.int32), PV_MMA)
    acc_lo = tle.gpu.set_layout(tl.zeros((VDIM, 64), tl.int32), PV_MMA)
    c_off_u32 = (
        ((heads[:, None] // 16) * 16 + (tok_pairs[None, :] // 2)) * 16
        + (heads[:, None] % 16)
    ) * 2 + (tok_pairs[None, :] % 2)

    if begin < end:
        if IS_SPARSE:
            if RAW_INDICES:
                tok0 = tl.load(
                    Table + batch.to(tl.int64) * TABLE_STRIDE + begin * 64 + tokens
                )
                val0 = (tok0 >= 0) & (tok0 < CACHE_TOKENS)
            else:
                val0 = begin * 64 + tokens < length
                tok0 = tl.load(
                    Table + batch.to(tl.int64) * TABLE_STRIDE + begin * 64 + tokens,
                    mask=val0,
                    other=0,
                )
            row0 = tl.where(val0, tok0, 0).to(tl.int64) * 512
        else:
            pg0 = tl.load(Table + batch.to(tl.int64) * TABLE_STRIDE + begin).to(
                tl.int64
            )
            val0 = begin * 64 + tokens < length
            row0 = (pg0 * 64 + tokens) * 512
        tle.gpu.copy(
            KV + row0[:, None] + dims[None, :],
            v_sm,
            (64, VDIM),
            mask=val0[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        hi_f, lo_f = _load_rebase_p32_swar(
            ScoresU32,
            PageExp,
            g_exp,
            ws_b,
            begin,
            max_pages,
            merged,
            heads,
            c_off_u32,
            U32_LOAD,
        )
        p_hi0.store(hi_f)
        p_lo0.store(lo_f)
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()

    p_idx = begin
    while p_idx < end:
        has1 = p_idx + 1 < end
        nxt1 = tl.where(has1, p_idx + 1, p_idx)
        if has1:
            hi_n, lo_n = _load_rebase_p32_swar(
                ScoresU32,
                PageExp,
                g_exp,
                ws_b,
                nxt1,
                max_pages,
                merged,
                heads,
                c_off_u32,
                U32_LOAD,
            )
            p_hi1.store(hi_n)
            p_lo1.store(lo_n)
        vt_op = tle.gpu.set_layout(
            tle.gpu.set_layout(v_sm.load(), V_LDS)
            .reshape(64, WM, 16, 4)
            .permute(3, 1, 2, 0)
            .reshape(VDIM, 64),
            PV_OP_A,
        )
        tle.gpu.metax.barrier_shared()
        if has1:
            if IS_SPARSE:
                if RAW_INDICES:
                    tok1 = tl.load(
                        Table + batch.to(tl.int64) * TABLE_STRIDE + nxt1 * 64 + tokens
                    )
                    val1 = (tok1 >= 0) & (tok1 < CACHE_TOKENS)
                else:
                    val1 = nxt1 * 64 + tokens < length
                    tok1 = tl.load(
                        Table + batch.to(tl.int64) * TABLE_STRIDE + nxt1 * 64 + tokens,
                        mask=val1,
                        other=0,
                    )
                row1 = tl.where(val1, tok1, 0).to(tl.int64) * 512
            else:
                pg1 = tl.load(Table + batch.to(tl.int64) * TABLE_STRIDE + nxt1).to(
                    tl.int64
                )
                val1 = nxt1 * 64 + tokens < length
                row1 = (pg1 * 64 + tokens) * 512
            tle.gpu.copy(
                KV + row1[:, None] + dims[None, :],
                v_sm,
                (64, VDIM),
                mask=val1[:, None],
                is_async=True,
            )
            tle.gpu.async_commit_group()
        pt_hi = tle.gpu.set_layout(tl.trans(p_hi0.load()), PV_OP_B)
        pt_lo = tle.gpu.set_layout(tl.trans(p_lo0.load()), PV_OP_B)
        acc_hi = tle.gpu.set_layout(
            tl.dot(vt_op, pt_hi, acc_hi, out_dtype=tl.int32), PV_MMA
        )
        acc_lo = tle.gpu.set_layout(
            tl.dot(vt_op, pt_lo, acc_lo, out_dtype=tl.int32), PV_MMA
        )
        if has1:
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            has2 = p_idx + 2 < end
            nxt2 = tl.where(has2, p_idx + 2, nxt1)
            if has2:
                hi_n2, lo_n2 = _load_rebase_p32_swar(
                    ScoresU32,
                    PageExp,
                    g_exp,
                    ws_b,
                    nxt2,
                    max_pages,
                    merged,
                    heads,
                    c_off_u32,
                    U32_LOAD,
                )
                p_hi0.store(hi_n2)
                p_lo0.store(lo_n2)
            vt_op2 = tle.gpu.set_layout(
                tle.gpu.set_layout(v_sm.load(), V_LDS)
                .reshape(64, WM, 16, 4)
                .permute(3, 1, 2, 0)
                .reshape(VDIM, 64),
                PV_OP_A,
            )
            tle.gpu.metax.barrier_shared()
            if has2:
                if IS_SPARSE:
                    if RAW_INDICES:
                        tok2 = tl.load(
                            Table
                            + batch.to(tl.int64) * TABLE_STRIDE
                            + nxt2 * 64
                            + tokens
                        )
                        val2 = (tok2 >= 0) & (tok2 < CACHE_TOKENS)
                    else:
                        val2 = nxt2 * 64 + tokens < length
                        tok2 = tl.load(
                            Table
                            + batch.to(tl.int64) * TABLE_STRIDE
                            + nxt2 * 64
                            + tokens,
                            mask=val2,
                            other=0,
                        )
                    row2 = tl.where(val2, tok2, 0).to(tl.int64) * 512
                else:
                    pg2 = tl.load(Table + batch.to(tl.int64) * TABLE_STRIDE + nxt2).to(
                        tl.int64
                    )
                    val2 = nxt2 * 64 + tokens < length
                    row2 = (pg2 * 64 + tokens) * 512
                tle.gpu.copy(
                    KV + row2[:, None] + dims[None, :],
                    v_sm,
                    (64, VDIM),
                    mask=val2[:, None],
                    is_async=True,
                )
                tle.gpu.async_commit_group()
            pt_hi2 = tle.gpu.set_layout(tl.trans(p_hi1.load()), PV_OP_B)
            pt_lo2 = tle.gpu.set_layout(tl.trans(p_lo1.load()), PV_OP_B)
            acc_hi = tle.gpu.set_layout(
                tl.dot(vt_op2, pt_hi2, acc_hi, out_dtype=tl.int32), PV_MMA
            )
            acc_lo = tle.gpu.set_layout(
                tl.dot(vt_op2, pt_lo2, acc_lo, out_dtype=tl.int32), PV_MMA
            )
            if has2:
                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
        p_idx += 2

    out_f = acc_hi.to(tl.float32) * 256.0 + acc_lo.to(tl.float32)
    if SPLITS == 1:
        osc = (
            osc_folded
            if FOLD_SC_SPLITS > 0
            else tl.load(OutputScale + ws_b.to(tl.int64) * merged + heads)
        )
        out_t = (
            (out_f * osc[None, :])
            .to(Output.dtype.element_ty)
            .reshape(4, WM, 16, 64)
            .permute(1, 2, 0, 3)
            .reshape(VDIM, 64)
        )
        tl.store(
            Output
            + (batch.to(tl.int64) * merged + heads[None, :]) * 512
            + dims[:, None],
            out_t,
        )
    else:
        tl.store(
            Partial
            + ((split.to(tl.int64) * B_CHUNK + ws_b) * merged + heads[None, :]) * 512
            + dims[:, None],
            out_f,
        )


@libentry()
@triton.jit
def fused_tle_32kb_w4_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    SelScales,
    Table,
    Lengths,
    BatchOrder,
    Output,
    LSE,
    Partial,
    SplitStats,
    TABLE_STRIDE: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    CAP: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    BH: tl.constexpr,
    IS_SPARSE: tl.constexpr,
    RAW_INDICES: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_BATCH_ORDER: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    ROPE_MMA: tl.constexpr,
    QT_COPY: tl.constexpr,
    QRT_COPY: tl.constexpr,
    K_SHARED: tl.constexpr,
    R_SHARED: tl.constexpr,
    P_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
):
    head_tile = tl.program_id(0)
    split = tl.program_id(1)
    raw_b = tl.program_id(2)
    batch = tl.load(BatchOrder + raw_b) if HAS_BATCH_ORDER else raw_b
    merged: tl.constexpr = H * SQ
    heads = head_tile * BH + tl.arange(0, BH)
    q_row0 = batch.to(tl.int64) * merged + heads
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    WM_PV: tl.constexpr = 4
    MT_PV: tl.constexpr = 2
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    qt0 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row0[None, :] * 512 + 0 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt1 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row0[None, :] * 512 + 128 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt2 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row0[None, :] * 512 + 256 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt3 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row0[None, :] * 512 + 384 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    if HAS_ROPE:
        ROPE_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, ROPE_MMA)
        ROPE_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, ROPE_MMA)
        qrt = tle.gpu.set_layout(
            tl.load(
                tle.gpu.set_layout(QR + q_row0[None, :] * 64 + d64[:, None], QRT_COPY)
            ),
            ROPE_OP_B,
        )
    qs = tl.load(QS + q_row0) * SCALE_LOG2
    if IS_SPARSE and RAW_INDICES:
        length = CAP
        pages: tl.constexpr = CAP // 64
    else:
        length = tl.load(Lengths + batch)
        pages = tl.cdiv(length, 64)
    if CAUSAL:
        bound = tl.maximum(length - SQ + (heads // H) + 1, 0)
    begin = pages * split // SPLITS
    end = pages * (split + 1) // SPLITS

    acc0 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
    acc1 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
    acc2 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
    acc3 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
    rden = tl.zeros((BH,), tl.float32)
    rmax = tl.full((BH,), -float("inf"), tl.float32)

    for page_idx in range(begin, end):
        k_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        k_sm2 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        k_sm3 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        if IS_SPARSE:
            if RAW_INDICES:
                tok = tl.load(
                    Table + batch.to(tl.int64) * TABLE_STRIDE + page_idx * 64 + tokens
                )
                ks_raw = tl.load(
                    SelScales
                    + batch.to(tl.int64) * TABLE_STRIDE
                    + page_idx * 64
                    + tokens
                )
                valid = ks_raw >= 0.0
                ks = tl.where(valid, ks_raw, 0.0)
                safe_t = tl.where(valid, tok, 0).to(tl.int64)
            else:
                valid = page_idx * 64 + tokens < length
                tok = tl.load(
                    Table + batch.to(tl.int64) * TABLE_STRIDE + page_idx * 64 + tokens,
                    mask=valid,
                    other=0,
                )
                safe_t = tl.where(valid, tok, 0).to(tl.int64)
                ks = tl.load(KS + safe_t, mask=valid, other=0.0)
            row_off = safe_t * 512
        else:
            pg = tl.load(Table + batch.to(tl.int64) * TABLE_STRIDE + page_idx).to(
                tl.int64
            )
            valid = page_idx * 64 + tokens < length
            row_off = (pg * 64 + tokens) * 512
            ks = tl.load(KS + pg * 64 + tokens, mask=valid, other=0.0)
        tle.gpu.copy(
            KV + row_off[:, None] + 0 + d128[None, :],
            k_sm0,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.copy(
            KV + row_off[:, None] + 128 + d128[None, :],
            k_sm1,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.copy(
            KV + row_off[:, None] + 256 + d128[None, :],
            k_sm2,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.copy(
            KV + row_off[:, None] + 384 + d128[None, :],
            k_sm3,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm0.load(), QK_OP_A),
                qt0,
                tl.zeros((64, BH), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        vt0 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm0.load(), V_LDS)
            .reshape(64, WM_PV, 16, MT_PV)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        if HAS_ROPE:
            tle.gpu.metax.barrier_shared()
            r_sm = tle.gpu.alloc((64, 64), QR.dtype.element_ty, layout=R_SHARED)
            if IS_SPARSE:
                tle.gpu.copy(
                    KR + safe_t[:, None] * 64 + d64[None, :],
                    r_sm,
                    (64, 64),
                    mask=valid[:, None],
                    is_async=True,
                )
            else:
                tle.gpu.copy(
                    KR + (pg * 64 + tokens[:, None]) * 64 + d64[None, :],
                    r_sm,
                    (64, 64),
                    mask=valid[:, None],
                    is_async=True,
                )
            tle.gpu.async_commit_group()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm1.load(), QK_OP_A),
                qt1,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        if HAS_ROPE:
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
        else:
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm2.load(), QK_OP_A),
                qt2,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm3.load(), QK_OP_A),
                qt3,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        if HAS_ROPE:
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            rope_s = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(r_sm.load(), ROPE_OP_A),
                    qrt,
                    tl.zeros((64, BH), tl.float32),
                ),
                ROPE_MMA,
            )
            score_f = qk.to(tl.float32) + rope_s
        else:
            score_f = qk.to(tl.float32)
        if CAUSAL:
            attend = (page_idx * 64 + tokens[:, None]) < bound[None, :]
            scores = tl.where(
                attend, score_f * qs[None, :] * ks[:, None], -float("inf")
            )
        else:
            scores = tl.where(
                valid[:, None], score_f * qs[None, :] * ks[:, None], -float("inf")
            )
        pmax = tl.max(scores, axis=0)
        nmax = tl.maximum(rmax, pmax)
        safe = tl.where(nmax == -float("inf"), 0.0, nmax)
        probs = tl.exp2(scores - safe[None, :])
        alpha = tl.exp2(rmax - safe)
        rden = rden * alpha + tl.sum(probs, axis=0)
        rmax = nmax
        weighted = probs * ks[:, None]
        ppeak = tl.max(weighted, axis=0)
        bits = ppeak.to(tl.uint32, bitcast=True)
        exp_i = tl.maximum(
            ((bits >> 23).to(tl.int32) - 127 - 14)
            + (((bits & 0x7FFFFF) > 0x7E0000).to(tl.int32)),
            -100,
        )
        pscale = (((exp_i + 127).to(tl.uint32)) << 23).to(tl.float32, bitcast=True)
        inv_ps = (((127 - exp_i).to(tl.uint32)) << 23).to(tl.float32, bitcast=True)
        q_bias = (weighted * inv_ps[None, :] + 128.5).to(tl.int32)
        tle.gpu.metax.barrier_shared()
        p_hi_sm = tle.gpu.alloc((BH, 64), tl.int8, layout=P_SHARED)
        p_lo_sm = tle.gpu.alloc((BH, 64), tl.int8, layout=P_SHARED)
        p_hi_sm.store(tl.trans((q_bias >> 8).to(tl.int8)))
        p_lo_sm.store(tl.trans(((q_bias & 255) - 128).to(tl.int8)))
        tle.gpu.metax.barrier_shared()
        pt_hi = tle.gpu.set_layout(tl.trans(p_hi_sm.load()), PV_OP_B)
        pt_lo = tle.gpu.set_layout(tl.trans(p_lo_sm.load()), PV_OP_B)
        h0 = tle.gpu.set_layout(
            tl.dot(vt0, pt_hi, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32),
            PV_MMA,
        )
        acc0 = (
            acc0 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt0, pt_lo, h0 * 256, out_dtype=tl.int32), PV_MMA
            ).to(tl.float32)
            * pscale[None, :]
        )
        vt1 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm1.load(), V_LDS)
            .reshape(64, WM_PV, 16, MT_PV)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        h1 = tle.gpu.set_layout(
            tl.dot(vt1, pt_hi, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32),
            PV_MMA,
        )
        acc1 = (
            acc1 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt1, pt_lo, h1 * 256, out_dtype=tl.int32), PV_MMA
            ).to(tl.float32)
            * pscale[None, :]
        )
        vt2 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm2.load(), V_LDS)
            .reshape(64, WM_PV, 16, MT_PV)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        h2 = tle.gpu.set_layout(
            tl.dot(vt2, pt_hi, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32),
            PV_MMA,
        )
        acc2 = (
            acc2 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt2, pt_lo, h2 * 256, out_dtype=tl.int32), PV_MMA
            ).to(tl.float32)
            * pscale[None, :]
        )
        vt3 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm3.load(), V_LDS)
            .reshape(64, WM_PV, 16, MT_PV)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        h3 = tle.gpu.set_layout(
            tl.dot(vt3, pt_hi, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32),
            PV_MMA,
        )
        acc3 = (
            acc3 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt3, pt_lo, h3 * 256, out_dtype=tl.int32), PV_MMA
            ).to(tl.float32)
            * pscale[None, :]
        )
        tle.gpu.metax.barrier_shared()

    q_row = batch.to(tl.int64) * merged + heads
    if SPLITS == 1:
        inv_den = 1.0 / tl.where(rden > 0.0, rden, 1.0)
        tl.store(
            Output + q_row[None, :] * 512 + 0 + d128[:, None],
            (acc0 * inv_den[None, :])
            .to(Output.dtype.element_ty)
            .reshape(MT_PV, WM_PV, 16, BH)
            .permute(1, 2, 0, 3)
            .reshape(128, BH),
        )
        tl.store(
            Output + q_row[None, :] * 512 + 128 + d128[:, None],
            (acc1 * inv_den[None, :])
            .to(Output.dtype.element_ty)
            .reshape(MT_PV, WM_PV, 16, BH)
            .permute(1, 2, 0, 3)
            .reshape(128, BH),
        )
        tl.store(
            Output + q_row[None, :] * 512 + 256 + d128[:, None],
            (acc2 * inv_den[None, :])
            .to(Output.dtype.element_ty)
            .reshape(MT_PV, WM_PV, 16, BH)
            .permute(1, 2, 0, 3)
            .reshape(128, BH),
        )
        tl.store(
            Output + q_row[None, :] * 512 + 384 + d128[:, None],
            (acc3 * inv_den[None, :])
            .to(Output.dtype.element_ty)
            .reshape(MT_PV, WM_PV, 16, BH)
            .permute(1, 2, 0, 3)
            .reshape(128, BH),
        )
        tl.store(
            LSE + (batch.to(tl.int64) * H + heads % H) * SQ + heads // H,
            tl.where(
                rden > 0.0,
                rmax * 0.6931471805599453 + tl.log(rden),
                float("inf"),
            ),
        )
    else:
        p_base = (split.to(tl.int64) * B * merged + q_row[None, :]) * 512
        tl.store(
            Partial + p_base + 0 + d128[:, None],
            acc0.reshape(MT_PV, WM_PV, 16, BH).permute(1, 2, 0, 3).reshape(128, BH),
        )
        tl.store(
            Partial + p_base + 128 + d128[:, None],
            acc1.reshape(MT_PV, WM_PV, 16, BH).permute(1, 2, 0, 3).reshape(128, BH),
        )
        tl.store(
            Partial + p_base + 256 + d128[:, None],
            acc2.reshape(MT_PV, WM_PV, 16, BH).permute(1, 2, 0, 3).reshape(128, BH),
        )
        tl.store(
            Partial + p_base + 384 + d128[:, None],
            acc3.reshape(MT_PV, WM_PV, 16, BH).permute(1, 2, 0, 3).reshape(128, BH),
        )
        tl.store(SplitStats + (split.to(tl.int64) * 2 + 0) * B * merged + q_row, rmax)
        tl.store(SplitStats + (split.to(tl.int64) * 2 + 1) * B * merged + q_row, rden)


# ---------------------------------------------------------------------------
# Shared Merge & Scheduling Kernels (Pure Triton)
# ---------------------------------------------------------------------------


@libentry()
@triton.jit
def merge_tle_probs_kernel(
    SplitStats,
    GlobalExp,
    OutputScale,
    LSE,
    B: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    SPLITS: tl.constexpr,
):
    merged: tl.constexpr = H * SQ
    rows: tl.constexpr = B * merged
    r = tl.program_id(0) * 64 + tl.arange(0, 64)
    valid = r < rows
    b = r // merged
    h = r % merged
    sp = tl.arange(0, triton.next_power_of_2(SPLITS))
    sp_ok = (sp[None, :] < SPLITS) & valid[:, None]
    base = (b[:, None].to(tl.int64) * SPLITS + sp[None, :]) * 3 * merged + h[:, None]
    mx = tl.load(SplitStats + base, mask=sp_ok, other=-float("inf"))
    te = tl.load(SplitStats + base + merged, mask=sp_ok, other=-1000000.0)
    dn = tl.load(SplitStats + base + 2 * merged, mask=sp_ok, other=0.0)
    gmax = tl.max(mx, axis=1)
    safe = tl.where(gmax == -float("inf"), 0.0, gmax)
    den = tl.sum(dn * tl.exp2(mx - safe[:, None]), axis=1)
    g_exp_i = tl.maximum(tl.max(te, axis=1), safe - 100.0).to(tl.int32)
    osc = tl.exp2(g_exp_i.to(tl.float32) - safe) / tl.where(den > 0.0, den, 1.0)
    lse = tl.where(den > 0.0, gmax * 0.6931471805599453 + tl.log(den), float("inf"))
    tl.store(GlobalExp + r, g_exp_i, mask=valid)
    tl.store(OutputScale + r, osc, mask=valid)
    tl.store(LSE + (b.to(tl.int64) * H + h % H) * SQ + h // H, lse, mask=valid)


@libentry()
@triton.jit
def merge_tle_v_1w_unperm_kernel(
    Partial,
    Scale,
    Output,
    B: tl.constexpr,
    MERGED: tl.constexpr,
    SPLITS: tl.constexpr,
    VDIM: tl.constexpr,
):
    batch = tl.program_id(0)
    bid = tl.program_id(1)
    nt: tl.constexpr = 512 // VDIM
    h = bid // nt
    vt = bid % nt
    wm: tl.constexpr = VDIM // 64
    d = tl.arange(0, VDIM)
    off = (batch.to(tl.int64) * MERGED + h) * 512 + vt * VDIM + d
    acc = tl.zeros((VDIM,), tl.float32)
    for s in tl.static_range(SPLITS):
        acc += tl.load(Partial + (s * B * MERGED * 512) + off)
    sc = tl.load(Scale + batch.to(tl.int64) * MERGED + h)
    out_t = (
        (acc * sc)
        .to(Output.dtype.element_ty)
        .reshape(4, wm, 16)
        .permute(1, 2, 0)
        .reshape(VDIM)
    )
    tl.store(Output + off, out_t)


@libentry()
@triton.jit
def merge_tle_fused_1w_kernel(
    Partial,
    SplitStats,
    Output,
    LSE,
    B: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    SPLITS: tl.constexpr,
):
    batch = tl.program_id(0)
    h = tl.program_id(1)
    merged: tl.constexpr = H * SQ
    row = batch.to(tl.int64) * merged + h
    d = tl.arange(0, 512)
    gmax = -float("inf")
    for s in tl.static_range(SPLITS):
        mx = tl.load(SplitStats + (s * 2 + 0) * B * merged + row)
        gmax = tl.maximum(gmax, mx)
    safe = tl.where(gmax == -float("inf"), 0.0, gmax)
    gden = 0.0
    acc = tl.zeros((512,), tl.float32)
    for s in tl.static_range(SPLITS):
        mx = tl.load(SplitStats + (s * 2 + 0) * B * merged + row)
        dn = tl.load(SplitStats + (s * 2 + 1) * B * merged + row)
        w = tl.exp2(mx - safe)
        gden += dn * w
        acc += tl.load(Partial + (s * B * merged + row) * 512 + d) * w
    inv = 1.0 / tl.where(gden > 0.0, gden, 1.0)
    tl.store(Output + row * 512 + d, (acc * inv).to(Output.dtype.element_ty))
    tl.store(
        LSE + (batch.to(tl.int64) * H + h % H) * SQ + h // H,
        tl.where(gden > 0.0, gmax * 0.6931471805599453 + tl.log(gden), float("inf")),
    )


@libentry()
@triton.jit
def merge_int8_partials(
    Partial,
    Stats,
    Output,
    LSE,
    B: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    SPLITS: tl.constexpr,
    NORMALIZED: tl.constexpr = False,
):
    batch = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    splits = tl.arange(0, triton.next_power_of_2(SPLITS))
    splits_i64 = splits.to(tl.int64)
    dims = tl.arange(0, 512)
    merged_heads = H * SQ
    maxima = tl.load(
        Stats + (splits_i64 * 2 * B + batch) * merged_heads + head,
        splits < SPLITS,
        -float("inf"),
    )
    maximum = tl.max(maxima, 0)
    safe_maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = tl.exp2(maxima - safe_maximum)
    sums = tl.load(
        Stats + ((splits_i64 * 2 + 1) * B + batch) * merged_heads + head,
        splits < SPLITS,
        0,
    )
    denominator = tl.sum(sums * weights, 0)
    values = tl.load(
        Partial
        + ((splits_i64[:, None] * B + batch) * merged_heads + head) * 512
        + dims[None, :],
        splits[:, None] < SPLITS,
        0,
    )
    if NORMALIZED:
        weights = sums * weights / tl.where(denominator > 0, denominator, 1.0)
        output = tl.sum(values * weights[:, None], 0)
    else:
        output = tl.sum(values * weights[:, None], 0) / tl.where(
            denominator > 0, denominator, 1.0
        )
    tl.store(Output + (batch * merged_heads + head) * 512 + dims, output)
    logsum = tl.where(
        denominator > 0,
        maximum * 0.6931471805599453 + tl.log(denominator),
        float("inf"),
    )
    tl.store(LSE + (batch * H + head % H) * SQ + head // H, logsum)


@libentry()
@triton.jit
def sort_batches_by_length(
    Lengths, Order, LS: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr
):
    batches = tl.arange(0, BLOCK)
    lengths = tl.load(Lengths + batches * LS, batches < B, 0)
    maximum = tl.max(lengths, 0)
    minimum = tl.min(tl.where(batches < B, lengths, 2147483647), 0)
    if maximum != minimum:
        keys = tl.where(batches < B, lengths * BLOCK + batches, -1)
        ordered = tl.sort(keys, descending=True) % BLOCK
    else:
        ordered = batches
    tl.store(Order + batches, ordered, batches < B)


def launch_batch_order(
    lengths: torch.Tensor, batch_order: Optional[torch.Tensor], batch: int
) -> None:
    if batch_order is not None:
        sort_batches_by_length[(1,)](
            lengths,
            batch_order,
            lengths.stride(0),
            batch,
            triton.next_power_of_2(batch),
            num_warps=4,
            num_stages=1,
        )


class BaseFlashMLAInt8Handle:
    """Shared workspace allocation for MetaX INT8 FlashMLA handles."""

    def __init__(
        self,
        query: torch.Tensor,
        output_dtype: torch.dtype,
        splits: int,
        scale: float,
        *,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        allocate_split_workspace: bool = True,
    ):
        self.batch, self.queries, self.heads, _ = query.shape
        self.head_tile = 16
        self.splits = splits
        self.scale = scale
        self.num_warps = 4
        self.kernel_arguments = {}
        self.batch_order = None
        self.grid = (
            triton.cdiv(self.queries * self.heads, self.head_tile),
            self.batch,
            self.splits,
        )
        self.normalized_partials = False
        self.output = (
            torch.empty(
                (self.batch, self.queries, self.heads, 512),
                dtype=output_dtype,
                device=query.device,
            )
            if out is None
            else out
        )
        self.lse = (
            torch.empty(
                (self.batch, self.heads, self.queries),
                dtype=torch.float32,
                device=query.device,
            )
            if lse is None
            else lse
        )
        if allocate_split_workspace:
            workspace_splits = splits if splits > 1 else 0
            self.partial = torch.empty(
                (workspace_splits, self.batch, self.queries * self.heads, 512),
                dtype=torch.float32,
                device=query.device,
            )
            self.stats = torch.empty(
                (workspace_splits, 2, self.batch, self.queries * self.heads),
                dtype=torch.float32,
                device=query.device,
            )
        else:
            self.partial = None
            self.stats = None
