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

from flaggems_vllm.runtime.backend._metax.ops.flash_mla_int8_tle_kernels import (
    fused_tle_32kb_w4_kernel,
    scores_tle_kernel,
    values_tle_db_swar_kernel,
)
from flaggems_vllm.utils import libentry

LOG2E = 1.4426950408889634
MAX_WORKSPACE_BYTES = 8 * 1024**3
STAGED_CHUNK_WORKSPACE_BYTES = 1200 * 1024 * 1024


@functools.lru_cache(maxsize=None)
def is_supported_metax_device(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (8, 0)


def device_index_of(tensor: torch.Tensor) -> int:
    index = tensor.device.index
    return torch.cuda.current_device() if index is None else index


_METAX_TLE_PRIMITIVES = (
    "gpu.alloc",
    "gpu.async_commit_group",
    "gpu.async_wait_group",
    "gpu.copy",
    "gpu.set_layout",
    "gpu.metax.barrier",
    "gpu.metax.barrier_shared",
)


@functools.lru_cache(maxsize=1)
def has_metax_commonir_tle() -> bool:
    """Return True when FlagTree MetaX CommonIR TLE (PR #1834+) is available."""
    if tle is None:
        return False
    try:
        import triton._common_ir as common_ir
        import triton.experimental.tle as tle_api

        if not common_ir.ENABLED:
            return False
        if not tle_api.is_tle_supported(_METAX_TLE_PRIMITIVES):
            return False
        _ = (
            tle.gpu.distributed_linear_layout,
            tle.gpu.swizzled_shared_layout,
            tle.gpu.metax.DotOperandEncoding,
            tle.gpu.metax.MmaEncoding,
        )
        return True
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
        "pe_lin_1x4": tle.gpu.distributed_linear_layout(
            [], [[1], [2], [4], [8], [0], [0]], [[16], [32]], [], [64]
        ),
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
# Shared Merge & Scheduling Kernels (Pure Triton)
# ---------------------------------------------------------------------------


@triton.jit
def accumulate_int8_pv(
    KVBase, Valid, PHigh, PLow, Rescale, PScale, Accumulator, OFFSET: tl.constexpr
):
    # Reload V in small tiles to bound live registers and shared-memory usage.
    dims = OFFSET + tl.arange(0, 128)
    value = tl.load(KVBase + dims[None, :], Valid[:, None], 0)
    high = tl.dot(tl.trans(value), tl.trans(PHigh), out_dtype=tl.int32).to(tl.float32)
    low = tl.dot(tl.trans(value), tl.trans(PLow), out_dtype=tl.int32).to(tl.float32)
    return (
        Accumulator * Rescale[None, :] + (high + low * (1.0 / 127.0)) * PScale[None, :]
    )


@triton.jit
def online_int8_mla_pv_step(
    scores, ks, kv_base, valid, maximum, denominator, acc0, acc1, acc2, acc3
):
    next_maximum = tl.maximum(maximum, tl.max(scores, 1))
    safe_maximum = tl.where(next_maximum == -float("inf"), 0.0, next_maximum)
    probabilities = tl.exp2(scores - safe_maximum[:, None])
    rescale = tl.exp2(maximum - safe_maximum)
    denominator = denominator * rescale + tl.sum(probabilities, 1)
    scaled = probabilities * ks[None, :]
    probability_scale = tl.maximum(tl.max(scaled, 1) / 127.0, 1.0e-30)
    scaled /= probability_scale[:, None]
    high = tl.floor(scaled + 0.5).to(tl.int8)
    low = tl.floor((scaled - high.to(tl.float32)) * 127.0 + 0.5).to(tl.int8)
    acc0 = accumulate_int8_pv(
        kv_base, valid, high, low, rescale, probability_scale, acc0, 0
    )
    acc1 = accumulate_int8_pv(
        kv_base, valid, high, low, rescale, probability_scale, acc1, 128
    )
    acc2 = accumulate_int8_pv(
        kv_base, valid, high, low, rescale, probability_scale, acc2, 256
    )
    acc3 = accumulate_int8_pv(
        kv_base, valid, high, low, rescale, probability_scale, acc3, 384
    )
    return next_maximum, denominator, acc0, acc1, acc2, acc3


@triton.jit
def store_int8_mla_epilogue(
    acc0,
    acc1,
    acc2,
    acc3,
    maximum,
    denominator,
    Output,
    LSE,
    Partial,
    Stats,
    batch,
    heads,
    qheads,
    queries,
    head_mask,
    B: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    split,
    SPLITS: tl.constexpr,
):
    merged_heads: tl.constexpr = H * SQ
    out_dims = tl.arange(0, 128)
    if SPLITS == 1:
        inverse = 1.0 / tl.where(denominator > 0.0, denominator, 1.0)
        base = (
            Output
            + (batch.to(tl.int64) * merged_heads + heads[None, :]) * 512
            + out_dims[:, None]
        )
        tl.store(
            base,
            (acc0 * inverse[None, :]).to(Output.dtype.element_ty),
            head_mask[None, :],
        )
        tl.store(
            base + 128,
            (acc1 * inverse[None, :]).to(Output.dtype.element_ty),
            head_mask[None, :],
        )
        tl.store(
            base + 256,
            (acc2 * inverse[None, :]).to(Output.dtype.element_ty),
            head_mask[None, :],
        )
        tl.store(
            base + 384,
            (acc3 * inverse[None, :]).to(Output.dtype.element_ty),
            head_mask[None, :],
        )
        logsum = tl.where(
            denominator > 0.0,
            maximum * 0.6931471805599453 + tl.log(denominator),
            float("inf"),
        )
        tl.store(
            LSE + (batch.to(tl.int64) * H + qheads) * SQ + queries, logsum, head_mask
        )
    else:
        base = (
            Partial
            + ((split.to(tl.int64) * B + batch) * merged_heads + heads[None, :]) * 512
            + out_dims[:, None]
        )
        tl.store(base, acc0, head_mask[None, :])
        tl.store(base + 128, acc1, head_mask[None, :])
        tl.store(base + 256, acc2, head_mask[None, :])
        tl.store(base + 384, acc3, head_mask[None, :])
        tl.store(
            Stats + (split.to(tl.int64) * 2 * B + batch) * merged_heads + heads,
            maximum,
            head_mask,
        )
        tl.store(
            Stats + ((split.to(tl.int64) * 2 + 1) * B + batch) * merged_heads + heads,
            denominator,
            head_mask,
        )


@libentry()
@triton.jit
def merge_tle_probs_kernel(
    SplitStats,
    GlobalExp,
    OutputScale,
    LSE,
    BatchOrder,
    B_OFFSET,
    B,
    H: tl.constexpr,
    SQ: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_BATCH_ORDER: tl.constexpr = False,
):
    merged: tl.constexpr = H * SQ
    rows = B * merged
    r = tl.program_id(0) * 64 + tl.arange(0, 64)
    valid = r < rows
    b = r // merged
    h = r % merged
    out_b = (
        tl.load(BatchOrder + b + B_OFFSET, mask=valid, other=0)
        if HAS_BATCH_ORDER
        else b + B_OFFSET
    )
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
    tl.store(LSE + (out_b.to(tl.int64) * H + h % H) * SQ + h // H, lse, mask=valid)


@libentry()
@triton.jit
def merge_tle_v_1w_unperm_kernel(
    Partial,
    Scale,
    Output,
    BatchOrder,
    B_OFFSET,
    B,
    MERGED: tl.constexpr,
    SPLITS: tl.constexpr,
    VDIM: tl.constexpr,
    HAS_BATCH_ORDER: tl.constexpr = False,
):
    batch = tl.program_id(0)
    bid = tl.program_id(1)
    out_b = (
        tl.load(BatchOrder + batch + B_OFFSET) if HAS_BATCH_ORDER else batch + B_OFFSET
    )
    nt: tl.constexpr = 512 // VDIM
    h = bid // nt
    vt = bid % nt
    wm: tl.constexpr = VDIM // 64
    d = tl.arange(0, VDIM)
    off = (batch.to(tl.int64) * MERGED + h) * 512 + vt * VDIM + d
    acc = tl.zeros((VDIM,), tl.float32)
    for s in tl.static_range(SPLITS):
        acc += tl.load(Partial + (s * B.to(tl.int64) * MERGED * 512) + off)
    sc = tl.load(Scale + batch.to(tl.int64) * MERGED + h)
    out_t = (
        (acc * sc)
        .to(Output.dtype.element_ty)
        .reshape(4, wm, 16)
        .permute(1, 2, 0)
        .reshape(VDIM)
    )
    out_off = (out_b.to(tl.int64) * MERGED + h) * 512 + vt * VDIM + d
    tl.store(Output + out_off, out_t)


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
    DTILE: tl.constexpr = 512,
):
    batch = tl.program_id(0)
    bid = tl.program_id(1)
    nt: tl.constexpr = 512 // DTILE
    h = bid // nt
    dt = bid % nt
    merged: tl.constexpr = H * SQ
    row = batch.to(tl.int64) * merged + h
    d = dt * DTILE + tl.arange(0, DTILE)
    gmax = -float("inf")
    for s in tl.static_range(SPLITS):
        mx = tl.load(SplitStats + (s * 2 + 0) * B * merged + row)
        gmax = tl.maximum(gmax, mx)
    safe = tl.where(gmax == -float("inf"), 0.0, gmax)
    gden = 0.0
    acc = tl.zeros((DTILE,), tl.float32)
    for s in tl.static_range(SPLITS):
        mx = tl.load(SplitStats + (s * 2 + 0) * B * merged + row)
        dn = tl.load(SplitStats + (s * 2 + 1) * B * merged + row)
        w = tl.exp2(mx - safe)
        gden += dn * w
        acc += tl.load(Partial + (s * B * merged + row) * 512 + d) * w
    inv = 1.0 / tl.where(gden > 0.0, gden, 1.0)
    tl.store(Output + row * 512 + d, (acc * inv).to(Output.dtype.element_ty))
    if dt == 0:
        tl.store(
            LSE + (batch.to(tl.int64) * H + h % H) * SQ + h // H,
            tl.where(
                gden > 0.0, gmax * 0.6931471805599453 + tl.log(gden), float("inf")
            ),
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


def make_split_workspace(
    splits: int,
    rows: int,
    merged_heads: int,
    device: torch.device,
    *,
    empty_when_single: bool = False,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if splits > 1:
        partial = torch.empty(
            (splits, rows, merged_heads, 512), dtype=torch.float32, device=device
        )
        stats = torch.empty(
            (splits, 2, rows, merged_heads), dtype=torch.float32, device=device
        )
        return partial, stats
    if empty_when_single:
        return (
            torch.empty(
                (0, rows, merged_heads, 512), dtype=torch.float32, device=device
            ),
            torch.empty((0, 2, rows, merged_heads), dtype=torch.float32, device=device),
        )
    return None, None


def estimate_tle_staged_workspace_bytes(
    b_chunk: int,
    merged_heads: int,
    capacity: int,
    score_splits: int,
    value_splits: int,
    fold_sc_splits: int,
    use_direct_exp: bool,
) -> int:
    max_pages = capacity // 64
    head_tiles = merged_heads // 64
    rows = b_chunk * merged_heads
    return (
        rows * capacity * 2
        + rows * max_pages * 4
        + (rows * score_splits * 3 * 4 if score_splits > 1 else 0)
        + (rows * 4 if fold_sc_splits == 0 else 0)
        + rows * 4
        + (rows * value_splits * 512 * 4 if value_splits > 1 else 0)
        + (4 * score_splits * b_chunk * head_tiles if use_direct_exp else 0)
    )


def select_balanced_batch_chunk(
    batch: int,
    per_batch_bytes: int,
    budget_bytes: int,
) -> int:
    """Split batch into balanced chunks so staged workspace stays within budget."""
    total_bytes = batch * per_batch_bytes
    if total_bytes <= budget_bytes:
        return batch
    num_chunks = triton.cdiv(total_bytes, max(1, budget_bytes))
    return max(1, triton.cdiv(batch, num_chunks))


def _fast_launch_allowed() -> bool:
    try:
        runtime = triton.knobs.runtime
        return runtime.launch_enter_hook is None and runtime.launch_exit_hook is None
    except AttributeError:
        return True


def _capture_tle_launch(kernel, grid, args, kwargs, plan: Optional[list]) -> bool:
    """Launch a Triton kernel and append a direct CompiledKernel entry when supported."""
    if plan is not None:
        try:
            fn = kernel.fn
        except AttributeError:
            fn = None
        if fn is not None:
            ck = fn[grid](*args, **kwargs)
            try:
                run_fn = ck.run
                func = ck.function
                meta = ck.packed_metadata
            except AttributeError:
                return False
            gx = grid[0]
            gy = grid[1] if len(grid) > 1 else 1
            gz = grid[2] if len(grid) > 2 else 1
            plan.append((run_fn, gx, gy, gz, func, meta, args))
            return True
    kernel[grid](*args, **kwargs)
    return False


def replay_tle_launch_plan(plan: list, device_index: int) -> None:
    """Replay a captured CompiledKernel launch plan on the current stream."""
    stream = torch.cuda.current_stream(device_index).cuda_stream
    for run_fn, gx, gy, gz, func, meta, args in plan:
        run_fn(gx, gy, gz, stream, func, meta, None, None, None, *args)


def launch_tle_fused(
    *,
    q: torch.Tensor,
    qr: Optional[torch.Tensor],
    kv: torch.Tensor,
    kr: Optional[torch.Tensor],
    qs: torch.Tensor,
    ks: torch.Tensor,
    selected_scales: Optional[torch.Tensor],
    table: torch.Tensor,
    lengths: torch.Tensor,
    batch_order: Optional[torch.Tensor],
    output: torch.Tensor,
    lse: torch.Tensor,
    partial: Optional[torch.Tensor],
    stats: Optional[torch.Tensor],
    table_stride: int,
    batch: int,
    heads: int,
    queries: int,
    capacity: int,
    splits: int,
    scale: float,
    head_tile: int,
    is_sparse: bool,
    uses_raw_indices: bool,
    has_rope: bool,
    causal: bool,
    layouts: dict[str, object],
    num_stages: int,
    pipeline: Optional[str] = None,
    cache_tokens: int = 0,
    scenario: str = "mla",
    fast_plan: Optional[list] = None,
) -> bool:
    merged = queries * heads
    is_bh32 = head_tile == 32
    launch_kwargs = {
        "num_warps": 4,
        "num_stages": num_stages,
        "scenario": scenario,
    }
    if pipeline is not None:
        launch_kwargs["pipeline"] = pipeline
    use_sel = selected_scales is not None
    max_pages = max(1, capacity // 64)
    exact_step = (
        max_pages // splits
        if (is_sparse and uses_raw_indices and max_pages % splits == 0)
        else 0
    )
    fused_args = (
        q,
        qr,
        kv,
        kr,
        qs,
        ks,
        selected_scales,
        table,
        lengths,
        batch_order,
        output if splits == 1 else None,
        lse if splits == 1 else None,
        partial if splits > 1 else None,
        stats if splits > 1 else None,
        table_stride,
        batch,
        heads,
        queries,
        capacity,
        cache_tokens,
        splits,
        scale * LOG2E,
        head_tile,
        is_sparse,
        uses_raw_indices,
        has_rope,
        causal,
        batch_order is not None,
        use_sel,
        layouts["qk_2x2"] if is_bh32 else layouts["qk_4x1"],
        layouts["pv_4x1"],
        layouts["rope_2x2"] if is_bh32 else layouts["rope_4x1"],
        layouts["qt_128_2x2"] if is_bh32 else layouts["qt_128_4x1"],
        layouts["qrt_2x2"] if is_bh32 else layouts["qrt_4x1"],
        layouts["k_sh"],
        layouts["r_sh"],
        layouts["p_sh"],
        layouts["v_lds_128_4x1"],
        exact_step,
    )
    ok = _capture_tle_launch(
        fused_tle_32kb_w4_kernel,
        (merged // head_tile, splits, batch),
        fused_args,
        launch_kwargs,
        fast_plan,
    )
    if splits > 1:
        dtile = 256 if (batch * merged <= 256 and splits >= 16) else 512
        merge_args = (partial, stats, output, lse, batch, heads, queries, splits, dtile)
        ok = (
            _capture_tle_launch(
                merge_tle_fused_1w_kernel,
                (batch, merged * (512 // dtile)),
                merge_args,
                {"num_warps": 1, "num_stages": 1},
                fast_plan if ok else None,
            )
            and ok
        )
    return ok


class TLEStagedWorkspace:
    """Shared MetaX pure-TLE staged workspace and chunked 4-stage dispatcher."""

    def __init__(
        self,
        *,
        b_chunk: int,
        merged_heads: int,
        capacity: int,
        score_splits: int,
        value_splits: int,
        vdim: int,
        fold_sc_splits: int,
        use_direct_exp: bool,
        device: torch.device,
    ):
        self.b_chunk = b_chunk
        self.merged_heads = merged_heads
        self.head_tiles = merged_heads // 64
        self.capacity = capacity
        self.score_splits = score_splits
        self.value_splits = value_splits
        self.vdim = vdim
        self.fold_sc_splits = fold_sc_splits
        self.use_direct_exp = use_direct_exp
        self.layouts = get_metax_tle_layouts()
        max_pages = capacity // 64
        self.scores = torch.empty(
            (b_chunk, max_pages, merged_heads, 64), dtype=torch.uint16, device=device
        )
        self.scores_u32 = self.scores.view(torch.uint32)
        self.page_exp = torch.empty(
            (b_chunk, max_pages, merged_heads), dtype=torch.int32, device=device
        )
        self.split_stats = (
            torch.empty(
                (b_chunk, score_splits, 3, merged_heads),
                dtype=torch.float32,
                device=device,
            )
            if score_splits > 1
            else None
        )
        self.global_exp = (
            None
            if fold_sc_splits > 0
            else torch.empty((b_chunk, merged_heads), dtype=torch.int32, device=device)
        )
        self.output_scale = torch.empty(
            (b_chunk, merged_heads), dtype=torch.float32, device=device
        )
        self.row_bad = (
            torch.zeros(
                (score_splits * b_chunk * self.head_tiles,),
                dtype=torch.int32,
                device=device,
            )
            if use_direct_exp
            else None
        )
        self.partial = (
            torch.empty(
                (value_splits, b_chunk, merged_heads, 512),
                dtype=torch.float32,
                device=device,
            )
            if value_splits > 1
            else None
        )
        self._fast_key = None
        self._fast_plan: Optional[list] = None
        self._device_index = (
            torch.cuda.current_device() if device.index is None else device.index
        )

    def launch(
        self,
        *,
        q: torch.Tensor,
        qr: Optional[torch.Tensor],
        kv: torch.Tensor,
        kr: Optional[torch.Tensor],
        qs: torch.Tensor,
        ks: torch.Tensor,
        selected_scales: Optional[torch.Tensor],
        table: torch.Tensor,
        lengths: torch.Tensor,
        batch_order: Optional[torch.Tensor],
        output: torch.Tensor,
        lse: torch.Tensor,
        total_batch: int,
        table_stride: int,
        heads: int,
        queries: int,
        cache_tokens: int,
        scale: float,
        is_sparse: bool,
        uses_raw_indices: bool,
        has_rope: bool,
        causal: bool,
    ) -> None:
        key = (
            q.data_ptr(),
            0 if qr is None else qr.data_ptr(),
            kv.data_ptr(),
            0 if kr is None else kr.data_ptr(),
            qs.data_ptr(),
            ks.data_ptr(),
            0 if selected_scales is None else selected_scales.data_ptr(),
            table.data_ptr(),
            lengths.data_ptr(),
            0 if batch_order is None else batch_order.data_ptr(),
            output.data_ptr(),
            lse.data_ptr(),
            output.dtype,
            None if qr is None else qr.dtype,
            total_batch,
            table_stride,
            heads,
            queries,
            cache_tokens,
            scale,
            is_sparse,
            uses_raw_indices,
            has_rope,
            causal,
        )
        allow_fast = _fast_launch_allowed()
        if allow_fast and self._fast_plan is not None and self._fast_key == key:
            replay_tle_launch_plan(self._fast_plan, self._device_index)
            return

        plan: Optional[list] = [] if allow_fast else None
        ok = allow_fast
        lay = self.layouts
        use_v512 = self.vdim == 512
        has_order = batch_order is not None
        use_sel = selected_scales is not None
        scale_log2 = scale * LOG2E
        i32_addr = (
            kv.numel() < 2**31
            and (kr is None or kr.numel() < 2**31)
            and q.numel() < 2**31
            and (qr is None or qr.numel() < 2**31)
            and (cache_tokens <= 0 or cache_tokens * 512 < 2**31)
            and total_batch * table_stride < 2**31
            and self.b_chunk * self.capacity * self.merged_heads < 2**31
        )
        scores_launch_kwargs = (
            {"num_warps": 4, "num_stages": 2, "pipeline": "basic", "scenario": "mla"}
            if has_rope and not is_sparse
            else {
                "num_warps": 4,
                "num_stages": 1,
                "pipeline": "cpasync",
                "scenario": "",
            }
        )
        values_launch_kwargs = {
            "num_warps": 8 if use_v512 else 4,
            "num_stages": 1,
            "pipeline": "cpasync",
            "scenario": "",
        }
        for b0 in range(0, total_batch, self.b_chunk):
            bc = min(self.b_chunk, total_batch - b0)
            sc_args = (
                q,
                qr,
                kv,
                kr,
                qs,
                ks,
                selected_scales,
                table,
                lengths,
                batch_order,
                self.scores,
                self.page_exp,
                self.split_stats,
                self.global_exp if self.score_splits == 1 else None,
                self.output_scale if self.score_splits == 1 else None,
                lse if self.score_splits == 1 else None,
                self.row_bad,
                b0,
                table_stride,
                heads,
                queries,
                self.capacity,
                cache_tokens,
                self.score_splits,
                scale_log2,
                is_sparse,
                uses_raw_indices,
                has_rope,
                causal,
                self.use_direct_exp,
                False,
                has_order,
                use_sel,
                lay["qk_1x4"],
                lay["rope_1x4"],
                lay["qt_128_1x4"],
                lay["qrt_1x4"],
                lay["k_sh"],
                lay["r_sh"],
                lay["mma_1x4_lin"],
                lay["pe_lin_1x4"],
                i32_addr,
            )
            ok = (
                _capture_tle_launch(
                    scores_tle_kernel,
                    (self.score_splits, self.head_tiles, bc),
                    sc_args,
                    scores_launch_kwargs,
                    plan if ok else None,
                )
                and ok
            )
            if self.use_direct_exp:
                rep_args = (
                    *sc_args[:29],
                    False,
                    True,
                    *sc_args[31:],
                )
                ok = (
                    _capture_tle_launch(
                        scores_tle_kernel,
                        (self.score_splits, self.head_tiles, bc),
                        rep_args,
                        scores_launch_kwargs,
                        plan if ok else None,
                    )
                    and ok
                )
            if self.score_splits > 1 and self.fold_sc_splits == 0:
                mp_args = (
                    self.split_stats,
                    self.global_exp,
                    self.output_scale,
                    lse,
                    batch_order,
                    b0,
                    bc,
                    heads,
                    queries,
                    self.score_splits,
                    has_order,
                )
                ok = (
                    _capture_tle_launch(
                        merge_tle_probs_kernel,
                        (triton.cdiv(bc * self.merged_heads, 64),),
                        mp_args,
                        {"num_warps": 4, "num_stages": 1},
                        plan if ok else None,
                    )
                    and ok
                )
            v_args = (
                kv,
                table,
                lengths,
                batch_order,
                self.scores_u32,
                self.page_exp,
                self.split_stats if self.fold_sc_splits > 0 else None,
                self.global_exp,
                self.output_scale,
                output if self.value_splits == 1 else None,
                lse if self.fold_sc_splits > 0 else None,
                self.partial,
                b0,
                bc,
                table_stride,
                heads,
                queries,
                self.capacity,
                cache_tokens,
                self.value_splits,
                self.vdim,
                is_sparse,
                uses_raw_indices,
                has_order,
                self.fold_sc_splits,
                lay["pv_8x1"] if use_v512 else lay["pv_4x1"],
                lay["k_sh"],
                lay["v_lds_512"] if use_v512 else lay["v_lds_256"],
                lay["p_sh"],
                lay["u32_w8"] if use_v512 else lay["u32_w4"],
                i32_addr and (self.value_splits > 1 or has_rope),
            )
            ok = (
                _capture_tle_launch(
                    values_tle_db_swar_kernel,
                    (512 // self.vdim, self.head_tiles, bc * self.value_splits),
                    v_args,
                    values_launch_kwargs,
                    plan if ok else None,
                )
                and ok
            )
            if self.value_splits > 1:
                mv_args = (
                    self.partial,
                    self.output_scale,
                    output,
                    batch_order,
                    b0,
                    bc,
                    self.merged_heads,
                    self.value_splits,
                    self.vdim,
                    has_order,
                )
                ok = (
                    _capture_tle_launch(
                        merge_tle_v_1w_unperm_kernel,
                        (bc, self.merged_heads * (512 // self.vdim)),
                        mv_args,
                        {"num_warps": 1, "num_stages": 1},
                        plan if ok else None,
                    )
                    and ok
                )
        if ok and plan:
            self._fast_key = key
            self._fast_plan = plan
        else:
            self._fast_key = None
            self._fast_plan = None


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
            self.partial, self.stats = make_split_workspace(
                splits,
                self.batch,
                self.queries * self.heads,
                query.device,
                empty_when_single=True,
            )
        else:
            self.partial = None
            self.stats = None
