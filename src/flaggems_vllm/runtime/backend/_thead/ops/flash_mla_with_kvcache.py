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

"""flash_mla_with_kvcache for T-Head PPU: sparse FP8 and dense BF16 decode.

This is the backend's registered flash_mla_with_kvcache. It serves the two
sparse FP8 cache layouts and paged dense BF16 decode with FlagTree TLE kernels
and hands everything else -- a cache neither kernel handles, a build without
the TLE primitives they need -- to the generic implementation, whose argument
checks and output allocation it reuses so the operator's contract lives in one
place.

For sparse FP8 decode, ``head_dim_k`` selects the layout:
``flash_mla_with_kvcache_model1`` for 512 (584 bytes per token) and
``flash_mla_with_kvcache_v32`` for 576 (656 bytes per token, the V3.2 layout).
"""

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_vllm.ops.flash_mla_with_kvcache import (
    _sparse_decode_dispatch,
    prepare_call,
)
from flaggems_vllm.ops.flash_mla_with_kvcache_common import (
    LN2,
    LOG2E,
    dispatch_vendor_sparse,
)
from flaggems_vllm.runtime.backend._thead.ops._flash_mla_w8a8_common import (
    PPU_W8A8_SPARSE_TLE_PRIMITIVES,
    is_ppu_tle_supported,
    is_thead_vendor,
)
from flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_common import (
    COMBINE_HEADS,
    COMBINE_WARPS,
    PARTS,
    choose_tail_splits,
    combine,
    combine_bf16_flat,
    get_partial_bf16_scratch,
    get_partial_scratch,
)
from flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_model1 import (
    can_use_model1_thead,
    sparse_decode_model1_thead,
)
from flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_v32 import (
    can_use_v32_thead,
    sparse_decode_v32_thead,
)

_DENSE_BF16_TLE_PRIMITIVES = (
    "gpu.alloc",
    "gpu.copy",
    "gpu.local_ptr",
)
_DENSE_META_POOL: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}
_MAX_DENSE_META_ENTRIES = 16


def _usable() -> bool:
    """A T-Head device whose backend has the TLE primitives sparse kernels need."""
    return is_ppu_tle_supported(PPU_W8A8_SPARSE_TLE_PRIMITIVES)


def _dense_bf16_tle_usable() -> bool:
    """Whether FlagTree TLE async-copy primitives are available for dense BF16."""
    return is_ppu_tle_supported(_DENSE_BF16_TLE_PRIMITIVES)


@triton.constexpr_function
def _sw_bf16_2d(phase):
    return tle.gpu.swizzled_shared_layout(
        8, 1, phase, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )


def _get_dense_bf16_meta(
    device: torch.device, max_chunks: int, max_splits: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reusable (chunk_meta, split_table, counts) buffers (fresh in graph capture)."""
    if torch.cuda.is_current_stream_capturing():
        return (
            torch.empty((max_chunks, 5), dtype=torch.int32, device=device),
            torch.empty((max_splits, 3), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
        )
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, torch.cuda.current_stream(dev_idx).cuda_stream)
    entry = _DENSE_META_POOL.get(key)
    if (
        entry is None
        or entry[0].shape[0] < max_chunks
        or entry[1].shape[0] < max_splits
    ):
        if (
            key not in _DENSE_META_POOL
            and len(_DENSE_META_POOL) >= _MAX_DENSE_META_ENTRIES
        ):
            _DENSE_META_POOL.pop(next(iter(_DENSE_META_POOL)))
        cap_c = max(max_chunks, 256)
        cap_s = max(max_splits, 64)
        entry = (
            torch.empty((cap_c, 5), dtype=torch.int32, device=device),
            torch.empty((cap_s, 3), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
        )
        _DENSE_META_POOL[key] = entry
    return entry[0][:max_chunks], entry[1][:max_splits], entry[2]


@triton.jit
def _dense_bf16_tail_splits(rem, max_nt, CONC_SLOTS: tl.constexpr):
    """Choose tail split factor so rem * k_tail fills CONC_SLOTS waves evenly."""
    k_tail = 1
    if rem > 0 and max_nt >= 2:
        if (CONC_SLOTS % rem) == 0:
            k_tail = CONC_SLOTS // rem
        elif ((2 * CONC_SLOTS) % rem) == 0:
            k_tail = (2 * CONC_SLOTS) // rem
        elif ((3 * CONC_SLOTS) % rem) == 0:
            k_tail = (3 * CONC_SLOTS) // rem
        else:
            k_tail = (CONC_SLOTS + rem - 1) // rem
        k_tail = tl.minimum(k_tail, max_nt)
    return k_tail


@triton.jit
def _schedule_dense_bf16_flat(
    Seqlens,
    ChunkMeta,
    SplitTable,
    Counts,
    batch,
    CONC_SLOTS: tl.constexpr,
    MAX_CHUNKS: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
):
    """Balance dense BF16 wave-tail requests across CONC_SLOTS MMA slots."""
    for s in range(MAX_SPLITS):
        tl.store(SplitTable + s * 3, -1)

    n_full = (batch // CONC_SLOTS) * CONC_SLOTS
    rem = batch - n_full
    min_tail_nt = 1000000000
    for b in range(n_full, batch):
        nt = (tl.load(Seqlens + b) + 63) // 64
        min_tail_nt = tl.minimum(min_tail_nt, nt)

    k_tail = _dense_bf16_tail_splits(rem, min_tail_nt, CONC_SLOTS)
    if (n_full + rem * k_tail > MAX_CHUNKS) or (rem > MAX_SPLITS):
        k_tail = 1

    cid = 0
    for b in range(n_full):
        nt = (tl.load(Seqlens + b) + 63) // 64
        base = ChunkMeta + cid * 5
        tl.store(base + 0, b)
        tl.store(base + 1, 0)
        tl.store(base + 2, 0)
        tl.store(base + 3, nt)
        tl.store(base + 4, -1)
        cid += 1

    slot_id = 0
    sp_id = 0
    for b in range(n_full, batch):
        nt = (tl.load(Seqlens + b) + 63) // 64
        if k_tail <= 1 or nt < k_tail:
            base = ChunkMeta + cid * 5
            tl.store(base + 0, b)
            tl.store(base + 1, 0)
            tl.store(base + 2, 0)
            tl.store(base + 3, nt)
            tl.store(base + 4, -1)
            cid += 1
        else:
            s0 = slot_id
            for k in range(k_tail):
                lo = (k * nt) // k_tail
                hi = ((k + 1) * nt) // k_tail
                base = ChunkMeta + cid * 5
                tl.store(base + 0, b)
                tl.store(base + 1, 0)
                tl.store(base + 2, lo)
                tl.store(base + 3, hi)
                tl.store(base + 4, slot_id)
                cid += 1
                slot_id += 1
            st = SplitTable + sp_id * 3
            tl.store(st + 0, b)
            tl.store(st + 1, s0)
            tl.store(st + 2, slot_id)
            sp_id += 1

    tl.store(Counts + 0, cid)


@triton.jit
def _dense_bf16_tle_kernel(
    Q,
    KV,
    Table,
    Seqlens,
    ChunkMeta,
    Counts,
    PartOut,
    PartLSE,
    Out,
    LSE,
    q_s0,
    q_s2,
    kv_s0,
    kv_s1,
    bt_s0,
    o_s0,
    o_s2,
    lse_s0,
    lse_s1,
    scale_log2,
    TOTAL_HEADS: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    PHASE: tl.constexpr,
    USE_FLAT_SCHED: tl.constexpr,
):
    """Zero-spill FlagTree TLE BF16 paged dense MLA decode (Q/KV in SMEM, KR in reg)."""
    if USE_FLAT_SCHED:
        cid = tl.program_id(0)
        if cid >= tl.load(Counts + 0):
            return
        meta = ChunkMeta + cid * 5
        b = tl.load(meta + 0)
        hg = tl.load(meta + 1)
        lo = tl.load(meta + 2)
        hi = tl.load(meta + 3)
        slot = tl.load(meta + 4)
        seqlen = tl.load(Seqlens + b)
    else:
        hg = tl.program_id(0)
        b = tl.program_id(1)
        seqlen = tl.load(Seqlens + b)
        lo = 0
        hi = (seqlen + BN - 1) // BN
        slot = -1

    h = hg * BH + tl.arange(0, BH)
    d512 = tl.arange(0, 512)
    d64 = tl.arange(0, 64)
    rows = tl.arange(0, BN)

    q_base = Q + b.to(tl.int64) * q_s0 + h[:, None].to(tl.int64) * q_s2
    q_buf = tle.gpu.alloc(
        [BH, 512], dtype=tl.bfloat16, scope=tle.gpu.smem, layout=_sw_bf16_2d(PHASE)
    )
    tle.gpu.copy(q_base + d512[None, :], q_buf, [BH, 512], is_async=True)
    tle.gpu.async_commit_group()
    q_ptr = tle.gpu.local_ptr(q_buf)
    qr_reg = tl.load(q_base + 512 + d64[None, :])

    kv_buf = tle.gpu.alloc(
        [BN, 512], dtype=tl.bfloat16, scope=tle.gpu.smem, layout=_sw_bf16_2d(PHASE)
    )
    n_full = seqlen // BN
    bt_base = Table + b.to(tl.int64) * bt_s0

    m_i = tl.full([BH], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BH], dtype=tl.float32)
    acc = tl.zeros([BH, 512], dtype=tl.float32)

    for step in range(lo, hi):
        p0 = tl.load(bt_base + step).to(tl.int64)
        base0 = KV + p0 * kv_s0 + rows[:, None] * kv_s1
        if step >= n_full:
            vmask = (step * BN + rows) < seqlen
            tle.gpu.copy(
                base0 + d512[None, :],
                kv_buf,
                [BN, 512],
                mask=vmask[:, None],
                other=0.0,
                is_async=True,
            )
            tle.gpu.async_commit_group()
            kr_c = tl.load(base0 + 512 + d64[None, :], mask=vmask[:, None], other=0.0)
        else:
            tle.gpu.copy(base0 + d512[None, :], kv_buf, [BN, 512], is_async=True)
            tle.gpu.async_commit_group()
            kr_c = tl.load(base0 + 512 + d64[None, :])
        tle.gpu.async_wait_group(0)
        k_s = tl.load(tle.gpu.local_ptr(kv_buf))
        q_l = tl.load(q_ptr)
        s = tl.dot(q_l, tl.trans(k_s))
        s = tl.dot(qr_reg, tl.trans(kr_c), s) * scale_log2
        if step >= n_full:
            vmask = (step * BN + rows) < seqlen
            s = tl.where(vmask[None, :], s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), k_s)
        m_i = m_new

    nonempty = l_i > 0.0
    inv = tl.where(nonempty, 1.0 / l_i, 0.0)
    if (not USE_FLAT_SCHED) or (slot < 0):
        natural = tl.where(nonempty, (m_i + tl.log2(l_i)) * LN2, float("inf"))
        o_base = Out + b.to(tl.int64) * o_s0 + h[:, None].to(tl.int64) * o_s2
        tl.store(o_base + d512[None, :], (acc * inv[:, None]).to(tl.bfloat16))
        tl.store(LSE + b.to(tl.int64) * lse_s0 + h.to(tl.int64) * lse_s1, natural)
    else:
        log2_sum = tl.where(nonempty, m_i + tl.log2(l_i), float("-inf"))
        p_rows = h[:, None].to(tl.int64) * 512 + d512[None, :]
        tl.store(
            PartOut + slot.to(tl.int64) * TOTAL_HEADS * 512 + p_rows,
            acc * inv[:, None],
        )
        tl.store(PartLSE + slot.to(tl.int64) * TOTAL_HEADS + h, log2_sum)


@triton.jit
def _dense_bf16_bh128_flat_kernel(
    Q,
    KV,
    Table,
    Seqlens,
    PartOut,
    PartLSE,
    Out,
    LSE,
    q_s0,
    q_s2,
    kv_s0,
    kv_s1,
    bt_s0,
    o_s0,
    o_s2,
    lse_s0,
    lse_s1,
    scale_log2,
    N_FULL: tl.constexpr,
    K_TAIL: tl.constexpr,
):
    """Zero-spill BH=128 dense BF16 decode with register-prefetched KV, swizzled
    QR/KR SMEM, peeled tail page, and zero-scheduler inline wave-tail split."""
    cid = tl.program_id(0)
    if cid < N_FULL:
        b = cid
        seqlen = tl.load(Seqlens + b)
        lo = 0
        hi = (seqlen + 63) // 64
        slot = -1
    else:
        t_idx = cid - N_FULL
        b = N_FULL + t_idx // K_TAIL
        sp = t_idx % K_TAIL
        seqlen = tl.load(Seqlens + b)
        nt = (seqlen + 63) // 64
        lo = (nt * sp) // K_TAIL
        hi = (nt * (sp + 1)) // K_TAIL
        slot = t_idx

    h = tl.arange(0, 128)
    d512 = tl.arange(0, 512)
    d64 = tl.arange(0, 64)
    rows = tl.arange(0, 64)

    if lo >= hi:
        if slot < 0:
            tl.store(
                Out
                + b.to(tl.int64) * o_s0
                + h[:, None].to(tl.int64) * o_s2
                + d512[None, :],
                tl.zeros([128, 512], dtype=tl.bfloat16),
            )
            tl.store(
                LSE + b.to(tl.int64) * lse_s0 + h.to(tl.int64) * lse_s1,
                tl.full([128], float("inf"), dtype=tl.float32),
            )
        else:
            tl.store(
                PartLSE + slot.to(tl.int64) * 128 + h,
                tl.full([128], float("-inf"), dtype=tl.float32),
            )
        return

    q_base = Q + b.to(tl.int64) * q_s0 + h[:, None].to(tl.int64) * q_s2
    q_sm = tle.gpu.local_ptr(
        tle.gpu.alloc(
            [128, 512],
            dtype=tl.bfloat16,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
            layout=_sw_bf16_2d(32),
        )
    )
    kv_sm = tle.gpu.local_ptr(
        tle.gpu.alloc(
            [64, 512],
            dtype=tl.bfloat16,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
            layout=_sw_bf16_2d(32),
        )
    )
    qr_sm = tle.gpu.local_ptr(
        tle.gpu.alloc(
            [128, 64],
            dtype=tl.bfloat16,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
            layout=_sw_bf16_2d(8),
        )
    )
    kr_sm = tle.gpu.local_ptr(
        tle.gpu.alloc(
            [64, 64],
            dtype=tl.bfloat16,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
            layout=_sw_bf16_2d(8),
        )
    )
    p_sm = tle.gpu.local_ptr(
        tle.gpu.alloc([128, 64], dtype=tl.bfloat16, scope=tle.gpu.smem)
    )

    tl.store(q_sm, tl.load(q_base + d512[None, :]))
    tl.store(qr_sm, tl.load(q_base + 512 + d64[None, :]))

    n_full_pages = seqlen // 64
    full_hi = tl.minimum(hi, n_full_pages)
    bt_base = Table + b.to(tl.int64) * bt_s0

    m_i = tl.full([128], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([128], dtype=tl.float32)
    acc = tl.zeros([128, 512], dtype=tl.float32)

    if lo < full_hi:
        p0 = tl.load(bt_base + lo).to(tl.int64)
        base0 = KV + p0 * kv_s0 + rows[:, None] * kv_s1
        kv_c = tl.load(base0 + d512[None, :])
        kr_c = tl.load(base0 + 512 + d64[None, :])
        for step in range(lo, full_hi):
            if step + 1 < full_hi:
                pn = tl.load(bt_base + step + 1).to(tl.int64)
                basen = KV + pn * kv_s0 + rows[:, None] * kv_s1
                kv_n = tl.load(basen + d512[None, :])
                kr_n = tl.load(basen + 512 + d64[None, :])
            else:
                kv_n = kv_c
                kr_n = kr_c
            tl.store(kv_sm, kv_c)
            tl.store(kr_sm, kr_c)
            k_s = tl.load(kv_sm)
            s = tl.dot(tl.load(q_sm), tl.trans(k_s))
            s = tl.dot(tl.load(qr_sm), tl.trans(tl.load(kr_sm)), s) * scale_log2
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(s - m_safe[:, None])
            alpha = tl.exp2(m_i - m_safe)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            tl.store(p_sm, p.to(tl.bfloat16))
            acc = acc * alpha[:, None] + tl.dot(tl.load(p_sm), tl.load(kv_sm))
            m_i = m_new
            kv_c = kv_n
            kr_c = kr_n

    if full_hi < hi:
        pt = tl.load(bt_base + full_hi).to(tl.int64)
        baset = KV + pt * kv_s0 + rows[:, None] * kv_s1
        vmask = (full_hi * 64 + rows) < seqlen
        tl.store(kv_sm, tl.load(baset + d512[None, :], mask=vmask[:, None], other=0.0))
        tl.store(
            kr_sm, tl.load(baset + 512 + d64[None, :], mask=vmask[:, None], other=0.0)
        )
        k_s = tl.load(kv_sm)
        s = tl.dot(tl.load(q_sm), tl.trans(k_s))
        s = tl.dot(tl.load(qr_sm), tl.trans(tl.load(kr_sm)), s) * scale_log2
        s = tl.where(vmask[None, :], s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        tl.store(p_sm, p.to(tl.bfloat16))
        acc = acc * alpha[:, None] + tl.dot(tl.load(p_sm), tl.load(kv_sm))
        m_i = m_new

    nonempty = l_i > 0.0
    inv = tl.where(nonempty, 1.0 / l_i, 0.0)
    res_bf16 = (acc * inv[:, None]).to(tl.bfloat16)
    if slot < 0:
        natural = tl.where(nonempty, (m_i + tl.log2(l_i)) * LN2, float("inf"))
        tl.store(LSE + b.to(tl.int64) * lse_s0 + h.to(tl.int64) * lse_s1, natural)
        out_ptrs = (
            Out + b.to(tl.int64) * o_s0 + h[:, None].to(tl.int64) * o_s2 + d512[None, :]
        )
    else:
        log2_sum = tl.where(nonempty, m_i + tl.log2(l_i), float("-inf"))
        tl.store(PartLSE + slot.to(tl.int64) * 128 + h, log2_sum)
        out_ptrs = (
            PartOut
            + slot.to(tl.int64) * 128 * 512
            + h[:, None].to(tl.int64) * 512
            + d512[None, :]
        )
    # Unified BF16 store lets Triton reuse kv_sm for layout conversion (238 KB <= 256 KB).
    tl.store(out_ptrs, res_bf16)


def _can_use_dense_bf16_thead(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    is_fp8_kvcache,
    attn_sink,
    extra_k_cache,
    extra_indices_in_kvcache,
    topk_length,
    extra_topk_length,
):
    return (
        is_thead_vendor()
        and _dense_bf16_tle_usable()
        and not is_fp8_kvcache
        and attn_sink is None
        and extra_k_cache is None
        and extra_indices_in_kvcache is None
        and topk_length is None
        and extra_topk_length is None
        and block_table is not None
        and cache_seqlens is not None
        and q.ndim == 4
        and k_cache.ndim == 4
        and q.dtype == torch.bfloat16
        and k_cache.dtype == torch.bfloat16
        and q.shape[0] > 0
        and q.shape[1] == 1
        and q.shape[2] >= 64
        and q.shape[2] % 64 == 0
        and q.shape[3] == 576
        and head_dim_v == 512
        and k_cache.shape[1] == 64
        and k_cache.shape[2] == 1
        and k_cache.shape[3] == 576
        and block_table.ndim == 2
        and block_table.shape[0] == q.shape[0]
        and block_table.stride(-1) == 1
        and cache_seqlens.ndim == 1
        and cache_seqlens.shape[0] == q.shape[0]
        and cache_seqlens.is_contiguous()
        and q.stride(-1) == 1
        and k_cache.stride(-1) == 1
    )


def _launch_dense_bf16_thead(q, k_cache, block_table, cache_seqlens, out, lse, scale):
    batch, _, h_q, _ = q.shape
    if h_q == 128:
        rem = batch % PARTS
        max_tiles = max(1, block_table.shape[1])
        k_tail = choose_tail_splits(rem, max_tiles, PARTS) if rem != 0 else 1
        n_full = batch if k_tail == 1 else (batch - rem)
        rem_use = batch - n_full
        if rem_use > 0:
            part_out, part_lse = get_partial_bf16_scratch(
                q.device, rem_use * k_tail, 128
            )
        else:
            part_out, part_lse = out, lse
        _dense_bf16_bh128_flat_kernel[(n_full + rem_use * k_tail,)](
            q,
            k_cache,
            block_table,
            cache_seqlens,
            part_out,
            part_lse,
            out,
            lse,
            q.stride(0),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            block_table.stride(0),
            out.stride(0),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            float(scale * LOG2E),
            n_full,
            k_tail,
            num_warps=16,
            num_stages=1,
        )
        if rem_use > 0:
            combine_bf16_flat[(rem_use, 128 // 4)](
                part_out,
                part_lse,
                lse,
                out,
                lse,
                out.stride(0),
                out.stride(2),
                lse.stride(0),
                lse.stride(1),
                n_full,
                k_tail,
                128,
                False,
                4,
                num_warps=COMBINE_WARPS,
            )
        return

    bh = 128 if h_q % 128 == 0 else 64
    nw = 16 if bh == 128 else 8
    conc_slots = PARTS if bh == 128 else 2 * PARTS
    head_groups = h_q // bh
    rem = batch % conc_slots
    # BH=128 uses 192 KB of SMEM for Q+KV; BF16 Out store fits in the 256 KB
    # hardware limit whereas FP32 PartOut layout conversion would exceed it.
    use_flat_sched = (
        bh == 64
        and head_groups == 1
        and rem != 0
        and out.is_contiguous()
        and lse.is_contiguous()
    )
    if use_flat_sched:
        max_slots = min(rem * 5, 3 * conc_slots)
        max_chunks = (batch - rem) + max_slots
        chunk_meta, split_table, counts = _get_dense_bf16_meta(
            q.device, max_chunks, rem
        )
        partial, partial_lse = get_partial_scratch(q.device, max_slots, h_q)
        _schedule_dense_bf16_flat[(1,)](
            cache_seqlens,
            chunk_meta,
            split_table,
            counts,
            batch,
            conc_slots,
            max_chunks,
            rem,
            num_warps=1,
        )
        _dense_bf16_tle_kernel[(max_chunks,)](
            q,
            k_cache,
            block_table,
            cache_seqlens,
            chunk_meta,
            counts,
            partial,
            partial_lse,
            out,
            lse,
            q.stride(0),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            block_table.stride(0),
            out.stride(0),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            float(scale * LOG2E),
            h_q,
            bh,
            64,
            16,
            True,
            num_warps=nw,
            num_stages=1,
        )
        combine[(rem, h_q // COMBINE_HEADS)](
            partial,
            partial_lse,
            split_table,
            lse,
            out,
            lse,
            h_q,
            False,
            COMBINE_HEADS,
            num_warps=COMBINE_WARPS,
        )
        return

    _dense_bf16_tle_kernel[(head_groups, batch)](
        q,
        k_cache,
        block_table,
        cache_seqlens,
        cache_seqlens,
        cache_seqlens,
        lse,
        lse,
        out,
        lse,
        q.stride(0),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        block_table.stride(0),
        out.stride(0),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        float(scale * LOG2E),
        h_q,
        bh,
        64,
        16,
        False,
        num_warps=nw,
        num_stages=1,
    )


def flash_mla_with_kvcache(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    tile_scheduler_metadata,
    num_splits=None,
    softmax_scale=None,
    causal=False,
    is_fp8_kvcache=False,
    indices=None,
    attn_sink=None,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    topk_length=None,
    extra_topk_length=None,
    out=None,
    scale_fmt=None,
):
    """Sparse FP8 and dense BF16 decode on PPU, falling back to generic otherwise.

    scale_fmt is the format the cache scales were quantized in, as passed to
    indexer_k_quant_and_cache. "ue8m0" promises every scale is a power of two,
    which lets the V32 kernel fold the scale into the FP8 exponent and skip a
    multiply per tile; any other value, None included, takes the path that
    reads the scales as written. MODEL1 does not look at it: its scales are
    ue8m0 exponent bytes by layout and never anything else.
    """
    if indices is None and _can_use_dense_bf16_thead(
        q,
        k_cache,
        block_table,
        cache_seqlens,
        head_dim_v,
        is_fp8_kvcache,
        attn_sink,
        extra_k_cache,
        extra_indices_in_kvcache,
        topk_length,
        extra_topk_length,
    ):
        out, lse, resolved_scale, _ = prepare_call(
            q,
            k_cache,
            head_dim_v,
            tile_scheduler_metadata,
            num_splits,
            softmax_scale,
            causal,
            is_fp8_kvcache,
            indices,
            extra_k_cache,
            extra_indices_in_kvcache,
            out,
        )
        with torch.cuda.device(q.device):
            _launch_dense_bf16_thead(
                q, k_cache, block_table, cache_seqlens, out, lse, resolved_scale
            )
        return out, lse

    def _run_v32(q_, kv_, idx_, *, attn_sink, out, lse, sm_scale, scale_fmt):
        if can_use_v32_thead(q_, kv_, idx_, out, lse, None):
            sparse_decode_v32_thead(
                q_,
                kv_,
                idx_,
                attn_sink=attn_sink,
                out=out,
                lse=lse,
                sm_scale=sm_scale,
                sched_meta=tile_scheduler_metadata,
                pow2_kv_scales=scale_fmt == "ue8m0",
            )
        else:
            _sparse_decode_dispatch(
                q_,
                kv_,
                idx_,
                out,
                lse,
                attn_sink,
                None,
                None,
                None,
                None,
                q_.shape[0],
                q_.shape[1],
                q_.shape[2],
                q_.shape[3],
                head_dim_v,
                idx_.shape[-1],
                kv_.shape[1],
                sm_scale,
                is_fp8_kvcache,
                tile_scheduler_metadata,
            )

    return dispatch_vendor_sparse(
        q,
        k_cache,
        block_table,
        cache_seqlens,
        head_dim_v,
        tile_scheduler_metadata,
        num_splits,
        softmax_scale,
        causal,
        is_fp8_kvcache,
        indices,
        attn_sink,
        extra_k_cache,
        extra_indices_in_kvcache,
        topk_length,
        extra_topk_length,
        out,
        scale_fmt,
        usable=_usable(),
        can_use_model1=can_use_model1_thead,
        run_model1=sparse_decode_model1_thead,
        can_use_v32=can_use_v32_thead,
        run_v32=_run_v32,
    )
