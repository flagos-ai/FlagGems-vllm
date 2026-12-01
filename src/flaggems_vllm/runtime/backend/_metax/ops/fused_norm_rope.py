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

"""MetaX C550 ``fused_norm_rope`` for DeepSeek-V3.2 (DSA) layers.

Same vLLM 0.32 interface and side effects as
``flaggems_vllm.ops.fused_norm_rope``. One CTA owns a small group of tokens and
runs the four fused stages back to back for each of them:

* Q RMSNorm,
* KV RMSNorm + interleaved RoPE + MLA cache insert (bf16 or per-tensor FP8),
* indexer-K LayerNorm + RoPE + UE8M0 FP8 quant + packed-cache insert,
* top-k buffer clear.

What differs from the portable kernel, and why:

1. One program owns one token and runs all four stages back to back, instead of
   the portable ``(token, part)`` grid. Keeping the row in registers removes the
   extra program slots, and ``num_warps=1`` gives the best memory-level
   parallelism: on a C550 the single-warp per-token kernel measured 86/92 us at
   4096 tokens (q=1536/2048) against 102 us for the portable 4-program grid.
   Grouping several tokens into one CTA was also measured and is slower (the
   per-CTA stages then serialize); the decode floor is the device launch cost
   (~14.6 us for a trivial kernel), not the kernel body.
2. FP8 conversion goes through ``_f32_to_fp8_e4m3fn`` (shared with
   ``per_token_group_quant_fp8``). MACA has no native E4M3 cast and the
   compiler's software sequence is a ~30-op ladder per element; the integer
   helper is bit-exact and several times cheaper on this memory-bound pass.
3. RoPE pairs use a 2-D pair offset with ``tl.split`` / ``tl.join``. On the
   indexer-K row the rope region is recovered from the normalised register tile
   (``reshape``/``permute``/``split``) so the rotation partner costs no extra
   loads; the portable kernel re-reads three 128-wide rows per token for it.
4. The ``fp8_ds_mla`` / ``nvfp4_ds_mla`` byte-packed layouts are not on this
   backend's model path, so they are delegated to the portable implementation
   (also Triton; no torch compute).

The operator is memory-bound (the baseline's bottleneck is ``mem``), so the
launch keeps a token in one CTA and does not expose tunable tile sizes beyond
the diagnostic overrides below.
"""

import os

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fused_norm_rope import (
    _prepare_fused_norm_rope,
    fused_norm_rope as _portable_fused_norm_rope,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._metax.ops.per_token_group_quant_fp8 import (
    _f32_to_fp8_e4m3fn,
)

_FP8_MAX = 448.0

# MLA cache layouts handled here (see ``_prepare_fused_norm_rope``).
_MLA_NONE = 0
_MLA_BF16 = 1
_MLA_FP8 = 2

# Byte tile of the shuffled indexer-K layout (same constants as the portable
# kernel): BLOCK_TILE tokens x HEAD_TILE bytes.
_INDEXER_CACHE_BLOCK_TILE = 16
_INDEXER_CACHE_HEAD_TILE_BYTES = 16

# ``jit_fn[grid](...)`` rebuilds the specialization key and re-binds every
# argument on each call. That host path costs more than the decode kernel
# itself, so once a kernel exists its bound CompiledKernel is cached per
# (grid, argument specialization) tuple; the launch then only pays the driver
# call. Any capture failure falls back to the normal dispatch path.
_LEAN_LAUNCH = os.environ.get("FLAGGEMS_FNR_LEAN_LAUNCH", "1") != "0"
_RUNNERS: dict = {}
_RUNNER_LIMIT = 256
# Last-call signature for the decorator-level fast path: when a caller repeats
# the exact same tensor objects (the steady state of a serving loop), the whole
# prepare + key-building step can be skipped and the bound runner reused.
_FAST_CALL = None

# Diagnostic overrides; the defaults are the best values from a C550 sweep
# (one token per CTA, one warp, 1024-wide top-k stores).
_TOKENS_PER_CTA = int(os.environ.get("FLAGGEMS_FNR_TOKENS_PER_CTA", "1"))
_WARPS_OVERRIDE = int(os.environ.get("FLAGGEMS_FNR_WARPS", "0"))
# 1024-wide top-k stores: with the register cap the 512/1024 choice is within
# run-to-run noise (two official runs each); 1024 had the best prefill median.
_TOPK_BLOCK_CAP = int(os.environ.get("FLAGGEMS_FNR_TOPK_BLOCK", "1024"))
# Chunked two-pass Q RMSNorm: the single-pass tile keeps a whole q row in
# registers (256 B/thread at q_dim=2048 with one warp), which caps occupancy.
_Q_TWOPASS = os.environ.get("FLAGGEMS_FNR_Q_TWOPASS", "1") != "0"
# 1 = chunked two-pass, 0 = whole-row single pass.
_Q_MODE_ENV = (
    int(os.environ.get("FLAGGEMS_FNR_Q_MODE", "1") != "0") if _Q_TWOPASS else 0
)
_Q_TWOPASS_MAX = int(os.environ.get("FLAGGEMS_FNR_Q_TWOPASS_MAX", "1024"))
_Q_CHUNK = 512
# Register cap: the q row tile otherwise takes 160 regs/thread (0 spills) and
# limits resident warps; capping at 64 measured faster on every C550 shape
# (decode 22.5 -> 21.8 us, prefill 4096 82.9 -> 82.2 us).
_MAXNREG = int(os.environ.get("FLAGGEMS_FNR_MAXNREG", "64"))
# Below this token count the per-token serial stage chain, not bandwidth, sets
# the latency, so the launch splits the four stages over a (token, 4) grid and
# runs them in parallel CTAs. Above it the extra CTAs only add scheduling cost.
_SPLIT_MAX = int(os.environ.get("FLAGGEMS_FNR_SPLIT_MAX", "1024"))
# Diagnostic: run only one program of the split grid (-1 = all four). Used to
# find which stage sits on the critical path of the small-token shapes.
_ONLY_PART = int(os.environ.get("FLAGGEMS_FNR_ONLY_PART", "-1"))
_CM_TOPK = os.environ.get("FLAGGEMS_FNR_CM_TOPK", "")
_CM_Q = os.environ.get("FLAGGEMS_FNR_CM_Q", "")

# Tiny reused dummy so an unused cache argument is never allocated per call.
_DUMMY: dict = {}


def _dummy(shape, dtype, device):
    key = (shape, dtype, str(device))
    tensor = _DUMMY.get(key)
    if tensor is None:
        tensor = torch.empty(shape, dtype=dtype, device=device)
        _DUMMY[key] = tensor
    return tensor


@triton.jit
def _rms_norm(x, w, eps, HIDDEN: tl.constexpr):
    x = x.to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / HIDDEN
    return (x * tl.rsqrt(mean_sq + eps)) * w.to(tl.float32)


@triton.jit
def _store_indexer_part(
    cache_ptr,
    offs,
    vals,
    block_start,
    block_off,
    IDX_DIM: tl.constexpr,
    IDX_SHUFFLE: tl.constexpr,
    IDX_BLOCK_TILE: tl.constexpr,
    IDX_HEAD_TILE: tl.constexpr,
):
    """Store one contiguous run of indexer-K bytes at its cache offsets."""
    if IDX_SHUFFLE:
        value_off = (
            block_off // IDX_BLOCK_TILE * IDX_BLOCK_TILE * IDX_DIM
            + block_off % IDX_BLOCK_TILE * IDX_HEAD_TILE
            + offs // IDX_HEAD_TILE * IDX_BLOCK_TILE * IDX_HEAD_TILE
            + offs % IDX_HEAD_TILE
        )
    else:
        value_off = block_off * IDX_DIM + offs
    tl.store(cache_ptr + block_start + value_off, vals)


@triton.jit
def _fused_norm_rope_kernel(
    pos_ptr,
    # Q RMSNorm
    q_ptr,
    q_stride: tl.constexpr,
    q_w_ptr,
    q_eps: tl.constexpr,
    q_out_ptr,
    q_out_stride: tl.constexpr,
    Q_DIM: tl.constexpr,
    Q_BLOCK: tl.constexpr,
    Q_MODE: tl.constexpr,
    Q_CHUNK: tl.constexpr,
    Q_NCHUNK: tl.constexpr,
    # KV RMSNorm
    kv_ptr,
    kv_stride: tl.constexpr,
    kv_w_ptr,
    kv_eps: tl.constexpr,
    kv_out_ptr,
    kv_out_stride: tl.constexpr,
    KV_DIM: tl.constexpr,
    HAS_KV_OUT: tl.constexpr,
    # KV RoPE
    kpe_ptr,
    kpe_stride: tl.constexpr,
    cs_ptr,
    cs_stride: tl.constexpr,
    kpe_out_ptr,
    kpe_out_stride: tl.constexpr,
    KPE_HALF: tl.constexpr,
    HAS_KPE_OUT: tl.constexpr,
    # Indexer-K LayerNorm + RoPE
    ik_ptr,
    ik_stride: tl.constexpr,
    ik_w_ptr,
    ik_b_ptr,
    ik_eps: tl.constexpr,
    ik_cs_ptr,
    ik_cs_stride: tl.constexpr,
    ik_out_ptr,
    ik_out_stride: tl.constexpr,
    IDX_DIM: tl.constexpr,
    IDX_BLOCK: tl.constexpr,
    IDX_HALF: tl.constexpr,
    REG_ROPE: tl.constexpr,
    HAS_IK_OUT: tl.constexpr,
    # Slots and indexer cache
    slot_ptr,
    idx_slot_ptr,
    HAS_SLOT: tl.constexpr,
    idx_cache_ptr,
    idx_scale_ptr,
    idx_block_size: tl.constexpr,
    idx_block_stride: tl.constexpr,
    HAS_IDX_CACHE: tl.constexpr,
    IDX_SHUFFLE: tl.constexpr,
    IDX_BLOCK_TILE: tl.constexpr,
    IDX_HEAD_TILE: tl.constexpr,
    # MLA KV cache
    mla_ptr,
    mla_block_stride: tl.constexpr,
    mla_entry_stride: tl.constexpr,
    MLA_BLOCK_SIZE: tl.constexpr,
    MLA_MODE: tl.constexpr,
    mla_scale_ptr,
    # Top-k buffer
    topk_ptr,
    topk_stride: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    INDEX_INTERLEAVE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    TOKENS_PER_CTA: tl.constexpr,
    CM_TOPK: tl.constexpr,
    CM_Q: tl.constexpr,
    SPLIT: tl.constexpr,
    ONLY: tl.constexpr,
    num_tokens,
):
    pid = tl.program_id(0)
    part = tl.program_id(1)
    run0 = (not SPLIT) or (part == 0)
    run1 = (not SPLIT) or (part == 1)
    run2 = (not SPLIT) or (part == 2)
    run3 = (not SPLIT) or (part == 3)
    if ONLY >= 0:
        run0 = ONLY == 0
        run1 = ONLY == 1
        run2 = ONLY == 2
        run3 = ONLY == 3
    for step in range(0, TOKENS_PER_CTA):
        tok = (pid * TOKENS_PER_CTA + step).to(tl.int64)
        if tok < num_tokens:
            if MLA_MODE == 2 and not SPLIT:
                # Per-tensor FP8 scale: a scalar global load that gates every
                # quantized MLA store. In the fused program it is issued at the
                # top so its latency (~1 us) overlaps the whole Q/top-k/indexer
                # work instead of being added to the KV chain.
                mla_scale = tl.load(mla_scale_ptr)
            # Shared (no-indexer) layers reuse the previous indexer layer's
            # top-k buffer. In split mode this is its own program.
            if HAS_INDEXER and run3:
                for start in range(0, TOPK, TOPK_BLOCK):
                    offs = start + tl.arange(0, TOPK_BLOCK)
                    tl.store(
                        topk_ptr + tok * topk_stride + offs,
                        tl.full((TOPK_BLOCK,), -1, tl.int32),
                        mask=offs < TOPK,
                        cache_modifier=CM_TOPK,
                    )

            # ---- Q RMSNorm: runs for every row, including padding rows. ----
            if run2:
                if Q_MODE == 1:
                    # Two exact chunk passes: one accumulator tile, no mask, and
                    # a much smaller live register footprint than the whole row.
                    # The per-chunk weights are independent of the row, so load
                    # them during the first pass: their latency hides behind the
                    # reduction instead of stalling the second pass.
                    q_var = 0.0
                    q_wg = ()
                    for qc in tl.static_range(Q_NCHUNK):
                        q_off = qc * Q_CHUNK + tl.arange(0, Q_CHUNK)
                        q_val = tl.load(q_ptr + tok * q_stride + q_off).to(
                            tl.float32
                        )
                        q_var += tl.sum(q_val * q_val, axis=0)
                        q_wg = q_wg + (tl.load(q_w_ptr + q_off).to(tl.float32),)
                    q_rstd = tl.rsqrt(q_var / Q_DIM + q_eps)
                    for qc in tl.static_range(Q_NCHUNK):
                        q_off = qc * Q_CHUNK + tl.arange(0, Q_CHUNK)
                        q_val = tl.load(q_ptr + tok * q_stride + q_off).to(
                            tl.float32
                        )
                        tl.store(
                            q_out_ptr + tok * q_out_stride + q_off,
                            (q_val * q_rstd * q_wg[qc]).to(
                                q_out_ptr.dtype.element_ty
                            ),
                            cache_modifier=CM_Q,
                        )
                elif Q_MODE == 0:
                    q_off = tl.arange(0, Q_BLOCK)
                    q_mask = q_off < Q_DIM
                    q_val = tl.load(
                        q_ptr + tok * q_stride + q_off, mask=q_mask, other=0.0
                    )
                    q_w = tl.load(q_w_ptr + q_off, mask=q_mask, other=0.0)
                    q_norm = _rms_norm(q_val, q_w, q_eps, Q_DIM)
                    tl.store(
                        q_out_ptr + tok * q_out_stride + q_off,
                        q_norm.to(q_out_ptr.dtype.element_ty),
                        mask=q_mask,
                        cache_modifier=CM_Q,
                    )

            # int32: GPU int64 division is a long software sequence, and a
            # block index always fits comfortably in 32 bits.
            slot = tl.zeros((), tl.int32)
            slot_ok = True
            # In split mode only the KV program and the indexer program consume
            # the slot; the Q and top-k programs skip the dependent load.
            if run0 or run1:
                if HAS_SLOT:
                    slot = tl.load(slot_ptr + tok).to(tl.int32)
                    slot_ok = slot >= 0

            # ---- KV RMSNorm + interleaved RoPE + fused MLA insert. ----
            # PCP: a non-owner rank (negative slot) still materializes local
            # kv/k_pe rows when the caller asked for them; it just skips the
            # cache write.
            if HAS_SLOT:
                kv_active = slot_ok or HAS_KV_OUT or HAS_KPE_OUT
            else:
                kv_active = HAS_KV_OUT or HAS_KPE_OUT or HAS_IK_OUT
            if run1 and kv_active:
                if HAS_KV_OUT or HAS_KPE_OUT or MLA_MODE != 0:
                    # Issue the position load before the row load so the
                    # pos -> cos/sin chain overlaps with the KV transfer.
                    pos = tl.load(pos_ptr + tok)
                    if MLA_MODE == 2 and SPLIT:
                        # Split grid: only this program needs the scale, so it
                        # stays in the KV branch but is issued before the row
                        # transfer to overlap its latency.
                        mla_scale = tl.load(mla_scale_ptr)
                    kv_off = tl.arange(0, KV_DIM)
                    kv_val = tl.load(kv_ptr + tok * kv_stride + kv_off)
                    kv_w = tl.load(kv_w_ptr + kv_off)
                    kv_norm = _rms_norm(kv_val, kv_w, kv_eps, KV_DIM)

                    half = tl.arange(0, KPE_HALF)
                    pair = half[:, None] * 2 + tl.arange(0, 2)[None, :]
                    kpe = tl.load(kpe_ptr + tok * kpe_stride + pair).to(tl.float32)
                    kpe_even, kpe_odd = tl.split(kpe)
                    cs_base = cs_ptr + pos * cs_stride
                    cos = tl.load(cs_base + half)
                    sin = tl.load(cs_base + KPE_HALF + half)
                    rope = tl.join(
                        kpe_even * cos - kpe_odd * sin,
                        kpe_odd * cos + kpe_even * sin,
                    )

                    if HAS_KV_OUT:
                        tl.store(
                            kv_out_ptr + tok * kv_out_stride + kv_off,
                            kv_norm.to(kv_out_ptr.dtype.element_ty),
                        )
                    if HAS_KPE_OUT:
                        tl.store(
                            kpe_out_ptr + tok * kpe_out_stride + pair,
                            rope.to(kpe_out_ptr.dtype.element_ty),
                        )

                    if MLA_MODE != 0 and slot_ok:
                        block_idx = slot // MLA_BLOCK_SIZE
                        block_off = slot % MLA_BLOCK_SIZE
                        base = (
                            block_idx * mla_block_stride
                            + block_off * mla_entry_stride
                        )
                        if MLA_MODE == 1:
                            tl.store(
                                mla_ptr + base + kv_off,
                                kv_norm.to(mla_ptr.dtype.element_ty),
                            )
                            tl.store(
                                mla_ptr + base + KV_DIM + pair,
                                rope.to(mla_ptr.dtype.element_ty),
                            )
                        else:
                            inv = 1.0 / mla_scale
                            kv_q = tl.minimum(
                                tl.maximum(kv_norm * inv, -FP8_MAX), FP8_MAX
                            )
                            rope_q = tl.minimum(
                                tl.maximum(rope * inv, -FP8_MAX), FP8_MAX
                            )
                            tl.store(
                                mla_ptr + base + kv_off, _f32_to_fp8_e4m3fn(kv_q)
                            )
                            tl.store(
                                mla_ptr + base + KV_DIM + pair,
                                _f32_to_fp8_e4m3fn(rope_q),
                            )

            # ---- Indexer-K LayerNorm + RoPE + UE8M0 FP8 cache. ----
            # vLLM skips the indexer program when the MLA slot belongs to
            # another rank.
            if run0 and HAS_INDEXER and (
                (not HAS_SLOT) or slot_ok
            ):
                pos = tl.load(pos_ptr + tok)
                if REG_ROPE and SPLIT:
                    # pos -> cos/sin is the longest dependent load chain in this
                    # program, so it is issued before the row transfer: its
                    # latency then overlaps the row/weight loads and the
                    # LayerNorm, instead of being added on top of them. In the
                    # fused (non-split) program the same values stay live across
                    # the KV stage, which costs more than it hides, so the hoist
                    # is limited to the split grid.
                    cs_base0 = ik_cs_ptr + pos * ik_cs_stride
                    half0 = tl.arange(0, IDX_HALF)
                    cos = tl.load(cs_base0 + half0)
                    sin = tl.load(cs_base0 + IDX_HALF + half0)
                idx_off = tl.arange(0, IDX_BLOCK)
                idx_mask = idx_off < IDX_DIM
                ik_val = tl.load(
                    ik_ptr + tok * ik_stride + idx_off, mask=idx_mask, other=0.0
                )
                ik_val = ik_val.to(tl.float32)
                ik_w = tl.load(
                    ik_w_ptr + idx_off, mask=idx_mask, other=0.0
                ).to(tl.float32)
                ik_b = tl.load(
                    ik_b_ptr + idx_off, mask=idx_mask, other=0.0
                ).to(tl.float32)

                mean = tl.sum(ik_val, axis=0) / IDX_DIM
                diff = tl.where(idx_mask, ik_val - mean, 0.0)
                var = tl.sum(diff * diff, axis=0) / IDX_DIM
                rstd = tl.rsqrt(var + ik_eps)
                normed = diff * rstd * ik_w + ik_b

                cs_base = ik_cs_ptr + pos * ik_cs_stride
                half = tl.arange(0, IDX_HALF)
                if REG_ROPE:
                    # IDX_DIM == 4*IDX_HALF: the rope region is the first half
                    # and the pass-through tail the second. Recover both from
                    # the normalised register tile instead of re-loading the
                    # rotation partner (3 extra row loads per token).
                    rows2 = tl.reshape(normed, (2, 2 * IDX_HALF))
                    rot_flat, tail = tl.split(tl.permute(rows2, (1, 0)))
                    if not SPLIT:
                        cos = tl.load(cs_base + half)
                        sin = tl.load(cs_base + IDX_HALF + half)
                    if INDEX_INTERLEAVE:
                        even, odd = tl.split(tl.reshape(rot_flat, (IDX_HALF, 2)))
                        va = even * cos - odd * sin
                        vb = odd * cos + even * sin
                        off_a = half * 2
                        off_b = half * 2 + 1
                    else:
                        h1, h2 = tl.split(
                            tl.permute(tl.reshape(rot_flat, (2, IDX_HALF)), (1, 0))
                        )
                        va = h1 * cos - h2 * sin
                        vb = h2 * cos + h1 * sin
                        off_a = half
                        off_b = IDX_HALF + half
                    off_t = 2 * IDX_HALF + tl.arange(0, 2 * IDX_HALF)

                    if HAS_IK_OUT:
                        ty = ik_out_ptr.dtype.element_ty
                        tl.store(ik_out_ptr + tok * ik_out_stride + off_a, va.to(ty))
                        tl.store(ik_out_ptr + tok * ik_out_stride + off_b, vb.to(ty))
                        tl.store(
                            ik_out_ptr + tok * ik_out_stride + off_t, tail.to(ty)
                        )

                    if HAS_IDX_CACHE and slot_ok:
                        amax = tl.maximum(
                            tl.maximum(tl.max(tl.abs(va)), tl.max(tl.abs(vb))),
                            tl.max(tl.abs(tail)),
                        )
                        scale = tl.exp2(
                            tl.ceil(
                                tl.log2(tl.div_rn(tl.maximum(amax, 1e-4), FP8_MAX))
                            )
                        )
                        qa = _f32_to_fp8_e4m3fn(
                            tl.minimum(tl.maximum(va / scale, -FP8_MAX), FP8_MAX)
                        )
                        qb = _f32_to_fp8_e4m3fn(
                            tl.minimum(tl.maximum(vb / scale, -FP8_MAX), FP8_MAX)
                        )
                        qt = _f32_to_fp8_e4m3fn(
                            tl.minimum(tl.maximum(tail / scale, -FP8_MAX), FP8_MAX)
                        )
                        idx_slot = tl.load(idx_slot_ptr + tok).to(tl.int32)
                        block_idx = idx_slot // idx_block_size
                        block_off = idx_slot % idx_block_size
                        block_start = block_idx * idx_block_stride
                        _store_indexer_part(
                            idx_cache_ptr,
                            off_a,
                            qa,
                            block_start,
                            block_off,
                            IDX_DIM,
                            IDX_SHUFFLE,
                            IDX_BLOCK_TILE,
                            IDX_HEAD_TILE,
                        )
                        _store_indexer_part(
                            idx_cache_ptr,
                            off_b,
                            qb,
                            block_start,
                            block_off,
                            IDX_DIM,
                            IDX_SHUFFLE,
                            IDX_BLOCK_TILE,
                            IDX_HEAD_TILE,
                        )
                        _store_indexer_part(
                            idx_cache_ptr,
                            off_t,
                            qt,
                            block_start,
                            block_off,
                            IDX_DIM,
                            IDX_SHUFFLE,
                            IDX_BLOCK_TILE,
                            IDX_HEAD_TILE,
                        )
                        scale_byte = (
                            block_start + idx_block_size * IDX_DIM + block_off * 4
                        )
                        tl.store(idx_scale_ptr + scale_byte // 4, scale)
                else:
                    in_rope = idx_off < 2 * IDX_HALF
                    if INDEX_INTERLEAVE:
                        cos_idx = idx_off // 2
                        partner = tl.where(in_rope, idx_off ^ 1, idx_off)
                        sign = tl.where(idx_off % 2 == 0, -1.0, 1.0)
                    else:
                        cos_idx = idx_off % IDX_HALF
                        partner = tl.where(in_rope, idx_off ^ IDX_HALF, idx_off)
                        sign = tl.where(idx_off < IDX_HALF, -1.0, 1.0)
                    cos = tl.load(cs_base + cos_idx, mask=in_rope, other=1.0).to(
                        tl.float32
                    )
                    sin = tl.load(
                        cs_base + IDX_HALF + cos_idx, mask=in_rope, other=0.0
                    ).to(tl.float32)
                    # Re-normalize the rotation partner from the raw row and its
                    # affine: a gather of 4 values per lane over a 128-wide row
                    # is cheaper than slicing/rolling the register tile here.
                    raw_partner = tl.load(
                        ik_ptr + tok * ik_stride + partner, mask=idx_mask, other=0.0
                    ).to(tl.float32)
                    w_partner = tl.load(
                        ik_w_ptr + partner, mask=idx_mask, other=0.0
                    ).to(tl.float32)
                    b_partner = tl.load(
                        ik_b_ptr + partner, mask=idx_mask, other=0.0
                    ).to(tl.float32)
                    normed_partner = (
                        (raw_partner - mean) * rstd * w_partner + b_partner
                    )
                    roped = normed * cos + sign * normed_partner * sin
                    result = tl.where(in_rope, roped, normed)

                    if HAS_IK_OUT:
                        tl.store(
                            ik_out_ptr + tok * ik_out_stride + idx_off,
                            result.to(ik_out_ptr.dtype.element_ty),
                            mask=idx_mask,
                        )

                    if HAS_IDX_CACHE and slot_ok:
                        amax = tl.max(tl.abs(result), axis=0)
                        scale = tl.exp2(
                            tl.ceil(
                                tl.log2(tl.div_rn(tl.maximum(amax, 1e-4), FP8_MAX))
                            )
                        )
                        ik_q = tl.minimum(
                            tl.maximum(result / scale, -FP8_MAX), FP8_MAX
                        )
                        ik_q = _f32_to_fp8_e4m3fn(ik_q)

                        idx_slot = tl.load(idx_slot_ptr + tok).to(tl.int32)
                        block_idx = idx_slot // idx_block_size
                        block_off = idx_slot % idx_block_size
                        block_start = block_idx * idx_block_stride
                        if IDX_SHUFFLE:
                            value_off = (
                                block_off
                                // IDX_BLOCK_TILE
                                * IDX_BLOCK_TILE
                                * IDX_DIM
                                + block_off % IDX_BLOCK_TILE * IDX_HEAD_TILE
                                + idx_off
                                // IDX_HEAD_TILE
                                * IDX_BLOCK_TILE
                                * IDX_HEAD_TILE
                                + idx_off % IDX_HEAD_TILE
                            )
                        else:
                            value_off = block_off * IDX_DIM + idx_off
                        tl.store(
                            idx_cache_ptr + block_start + value_off,
                            ik_q,
                            mask=idx_mask,
                        )
                        scale_byte = (
                            block_start + idx_block_size * IDX_DIM + block_off * 4
                        )
                        tl.store(idx_scale_ptr + scale_byte // 4, scale)


def _num_warps(q_block: int) -> int:
    """One warp per CTA won every C550 shape (small tiles, more CTAs/SM)."""
    if _WARPS_OVERRIDE:
        return _WARPS_OVERRIDE
    return 1


def _arg_key(arg):
    if isinstance(arg, torch.Tensor):
        # Triton specializes on pointer alignment; keep the 16B class in the key
        # so a cached runner is never reused for a differently aligned buffer.
        return ("ptr", arg.dtype, arg.data_ptr() % 16)
    return ("val", arg)


def _launch(grid, args, launch_kwargs):
    """Launch the kernel, reusing its bound CompiledKernel when possible."""
    if not _LEAN_LAUNCH:
        _fused_norm_rope_kernel[grid](*args, **launch_kwargs)
        return None
    key = (
        grid,
        tuple(_arg_key(a) for a in args),
        tuple(sorted(launch_kwargs.items())),
    )
    runner = _RUNNERS.get(key)
    if runner is not None:
        try:
            runner(*args)
            return runner
        except Exception:  # pragma: no cover - defensive
            _RUNNERS.pop(key, None)
    compiled = _fused_norm_rope_kernel[grid](*args, **launch_kwargs)
    if isinstance(compiled, tuple):
        compiled = compiled[0]
    bound = None
    try:
        if len(_RUNNERS) >= _RUNNER_LIMIT:
            _RUNNERS.clear()
        # The bound runner is indexed by the full 3-D launch geometry; a 1-D
        # grid must keep its (token, 1, 1) shape, and the split kernel its
        # (token, part, 1) shape, or the replay would launch the wrong parts.
        grid3 = (grid[0], grid[1] if len(grid) > 1 else 1, 1)
        bound = compiled[grid3]
        _RUNNERS[key] = bound
    except Exception:  # pragma: no cover - defensive
        pass
    return bound


def _same_call(cur, prev):
    """True when every argument of `cur` matches the cached `prev` call.

    Tensors must be the *same object*: reusing a prepared launch (which holds
    pointer values and derived views) is only safe when the buffers did not
    change. Scalars compare by value.
    """
    if len(cur) != len(prev):
        return False
    for a, b in zip(cur, prev):
        if a is b:
            continue
        if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
            return False
        if a != b:
            return False
    return True


def fused_norm_rope(
    positions: torch.Tensor,
    q_c: torch.Tensor,
    q_rms_norm_w: torch.Tensor,
    q_rms_eps: float,
    kv_c: torch.Tensor,
    kv_rms_norm_w: torch.Tensor,
    kv_rms_eps: float,
    k_pe: torch.Tensor,
    k_rope_cos_sin_cache: torch.Tensor,
    index_k: torch.Tensor | None,
    index_k_layer_norm_w: torch.Tensor | None,
    index_k_layer_norm_bias: torch.Tensor | None,
    index_k_layer_norm_eps: float,
    index_k_rope_cos_sin_cache: torch.Tensor | None,
    topk_indices_buffer: torch.Tensor,
    slot_mapping: torch.Tensor | None = None,
    indexer_slot_mapping: torch.Tensor | None = None,
    indexer_k_cache: torch.Tensor | None = None,
    indexer_cache_shuffled: bool = False,
    mla_kv_cache: torch.Tensor | None = None,
    mla_kv_cache_dtype: str = "auto",
    mla_k_scale: torch.Tensor | None = None,
    has_indexer: bool = True,
    index_rope_interleave: bool = False,
    q_c_out: torch.Tensor | None = None,
    kv_c_out: torch.Tensor | None = None,
    k_pe_out: torch.Tensor | None = None,
    index_k_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """MetaX entry point; same contract as the portable implementation."""
    global _FAST_CALL
    if mla_kv_cache_dtype in ("fp8_ds_mla", "nvfp4_ds_mla"):
        # Byte-packed DS-MLA cache: keep the portable Triton path.
        return _portable_fused_norm_rope(
            positions,
            q_c,
            q_rms_norm_w,
            q_rms_eps,
            kv_c,
            kv_rms_norm_w,
            kv_rms_eps,
            k_pe,
            k_rope_cos_sin_cache,
            index_k,
            index_k_layer_norm_w,
            index_k_layer_norm_bias,
            index_k_layer_norm_eps,
            index_k_rope_cos_sin_cache,
            topk_indices_buffer,
            slot_mapping=slot_mapping,
            indexer_slot_mapping=indexer_slot_mapping,
            indexer_k_cache=indexer_k_cache,
            indexer_cache_shuffled=indexer_cache_shuffled,
            mla_kv_cache=mla_kv_cache,
            mla_kv_cache_dtype=mla_kv_cache_dtype,
            mla_k_scale=mla_k_scale,
            has_indexer=has_indexer,
            index_rope_interleave=index_rope_interleave,
            q_c_out=q_c_out,
            kv_c_out=kv_c_out,
            k_pe_out=k_pe_out,
            index_k_out=index_k_out,
        )

    sig = (
        positions,
        q_c,
        q_rms_norm_w,
        q_rms_eps,
        kv_c,
        kv_rms_norm_w,
        kv_rms_eps,
        k_pe,
        k_rope_cos_sin_cache,
        index_k,
        index_k_layer_norm_w,
        index_k_layer_norm_bias,
        index_k_layer_norm_eps,
        index_k_rope_cos_sin_cache,
        topk_indices_buffer,
        slot_mapping,
        indexer_slot_mapping,
        indexer_k_cache,
        indexer_cache_shuffled,
        mla_kv_cache,
        mla_kv_cache_dtype,
        mla_k_scale,
        has_indexer,
        index_rope_interleave,
        q_c_out,
        kv_c_out,
        k_pe_out,
        index_k_out,
    )
    fast = _FAST_CALL
    if (
        fast is not None
        and positions.shape[0] == fast[1]
        and _same_call(sig, fast[0])
    ):
        fast[2](*fast[3])
        return fast[4]

    args = _prepare_fused_norm_rope(
        positions,
        q_c,
        q_rms_norm_w,
        q_rms_eps,
        kv_c,
        kv_rms_norm_w,
        kv_rms_eps,
        k_pe,
        k_rope_cos_sin_cache,
        index_k,
        index_k_layer_norm_w,
        index_k_layer_norm_bias,
        index_k_layer_norm_eps,
        index_k_rope_cos_sin_cache,
        topk_indices_buffer,
        slot_mapping,
        indexer_slot_mapping,
        indexer_k_cache,
        indexer_cache_shuffled,
        mla_kv_cache,
        mla_kv_cache_dtype,
        mla_k_scale,
        has_indexer,
        index_rope_interleave,
        q_c_out,
        kv_c_out,
        k_pe_out,
        index_k_out,
    )
    num_tokens = args["num_tokens"]
    if num_tokens == 0:
        return args["q_c_out"]

    device = args["device"]

    # Indexer cache: byte pointer for values, f32 view for the per-token scale.
    if indexer_k_cache is not None:
        idx_cache_u8 = indexer_k_cache.view(torch.uint8)
        idx_scale_ptr = idx_cache_u8.view(torch.float32)
        idx_block_size = indexer_k_cache.shape[1]
        idx_block_stride = indexer_k_cache.stride(0)
        idx_head_tile = (
            _INDEXER_CACHE_HEAD_TILE_BYTES // indexer_k_cache.element_size()
        )
    else:
        idx_cache_u8 = _dummy((1,), torch.uint8, device)
        idx_scale_ptr = _dummy((1,), torch.float32, device)
        idx_block_size = 1
        idx_block_stride = 0
        idx_head_tile = _INDEXER_CACHE_HEAD_TILE_BYTES

    # MLA cache: bf16 pointer or byte pointer for the per-tensor FP8 layout.
    mla_mode = _MLA_NONE
    mla_block_stride = 0
    mla_entry_stride = 0
    mla_block_size = 1
    mla_ptr = _dummy((1,), torch.bfloat16, device)
    if mla_kv_cache is not None:
        mla_block_size = mla_kv_cache.shape[1]
        mla_block_stride = mla_kv_cache.stride(0)
        mla_entry_stride = mla_kv_cache.stride(1)
        if args["mla_fp8"]:
            mla_mode = _MLA_FP8
            mla_ptr = mla_kv_cache.view(torch.uint8)
        else:
            mla_mode = _MLA_BF16
            mla_ptr = mla_kv_cache

    mla_scale = args["mla_scale"]
    if mla_scale is None:
        mla_scale = _dummy((1,), torch.float32, device)

    slot_mapping = args["slot_mapping"]
    indexer_slot_mapping = args["indexer_slot_mapping"]
    q_dim = args["q_dim"]
    q_block = args["q_block"]
    idx_dim = args["index_k_dim"]
    topk = args["topk_len"]
    topk_block = min(_TOPK_BLOCK_CAP, triton.next_power_of_2(max(topk, 1)))
    # Two-pass q pays an extra read, so it only wins while the kernel is
    # latency-bound; at prefill the single-pass row is bandwidth-optimal.
    q_mode = 0
    if (
        _Q_MODE_ENV
        and num_tokens <= _Q_TWOPASS_MAX
        and q_dim >= _Q_CHUNK
        and q_dim % _Q_CHUNK == 0
    ):
        q_mode = _Q_MODE_ENV
    if q_dim == q_block:
        # The row is already a power of two, so the whole-row tile has no masked
        # lanes and the single pass wins at every token count.
        q_mode = 0
    q_chunk = _Q_CHUNK if q_mode else q_block
    q_nchunk = q_dim // q_chunk if q_mode else 1
    # The register-tile rope path needs the rope region to be exactly the first
    # half of a power-of-two indexer head (128-wide heads with 64-wide RoPE).
    reg_rope = (
        idx_dim == args["index_k_block"]
        and idx_dim == 4 * args["index_k_half_rot"]
    )
    split = (num_tokens <= _SPLIT_MAX) or _ONLY_PART >= 0
    tokens_per_cta = 1
    grid = (
        (num_tokens, 1)
        if _ONLY_PART >= 0
        else ((num_tokens, 4) if split else (num_tokens,))
    )

    kernel_args = (
        positions,
        args["q_c"],
        args["q_c_stride"],
        args["q_rms_norm_w"],
        args["q_rms_eps"],
        args["q_c_out"],
        args["q_c_out_stride"],
        q_dim,
        q_block,
        q_mode,
        q_chunk,
        q_nchunk,
        args["kv_c"],
        args["kv_stride"],
        args["kv_rms_norm_w"],
        args["kv_rms_eps"],
        args["kv_c_out"] if args["kv_c_out"] is not None else args["kv_c"],
        args["kv_out_stride"],
        args["kv_dim"],
        args["kv_c_out"] is not None,
        args["k_pe"],
        args["kpe_stride"],
        args["kpe_cos_sin"],
        args["kpe_cos_sin_stride"],
        args["k_pe_out"] if args["k_pe_out"] is not None else args["k_pe"],
        args["kpe_out_stride"],
        args["kpe_half_rot"],
        args["k_pe_out"] is not None,
        args["index_k"],
        args["index_k_stride"],
        args["index_k_w"],
        args["index_k_b"],
        args["index_k_eps"],
        args["index_k_cos_sin"],
        args["index_k_cos_sin_stride"],
        args["index_k_out"] if args["index_k_out"] is not None else args["index_k"],
        args["index_k_out_stride"],
        idx_dim,
        args["index_k_block"],
        args["index_k_half_rot"],
        reg_rope,
        args["index_k_out"] is not None,
        slot_mapping if slot_mapping is not None else idx_cache_u8,
        (
            indexer_slot_mapping
            if indexer_slot_mapping is not None
            else (slot_mapping if slot_mapping is not None else idx_cache_u8)
        ),
        slot_mapping is not None,
        idx_cache_u8,
        idx_scale_ptr,
        idx_block_size,
        idx_block_stride,
        indexer_k_cache is not None,
        args["idx_cache_shuffle"],
        _INDEXER_CACHE_BLOCK_TILE,
        idx_head_tile,
        mla_ptr,
        mla_block_stride,
        mla_entry_stride,
        mla_block_size,
        mla_mode,
        mla_scale,
        args["topk"],
        args["topk_stride"],
        topk,
        topk_block,
        args["has_indexer"],
        args["index_interleave"],
        _FP8_MAX,
        tokens_per_cta,
        _CM_TOPK,
        _CM_Q,
        split,
        _ONLY_PART,
        num_tokens,
    )

    launch_kwargs = {"num_warps": _num_warps(q_block), "num_stages": 1}
    if _MAXNREG:
        launch_kwargs["maxnreg"] = _MAXNREG

    with torch_device_fn.device(device):
        runner = _launch(
            grid,
            kernel_args,
            launch_kwargs,
        )
    out = args["q_c_out"]
    if runner is not None:
        _FAST_CALL = (sig, num_tokens, runner, kernel_args, out)
    return out


__all__ = ["fused_norm_rope"]
