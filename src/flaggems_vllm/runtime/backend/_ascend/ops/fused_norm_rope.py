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
"""Ascend 910B `fused_norm_rope` for DeepSeek-V3.2 (DSA) layers.

Same vLLM 0.32 interface and side effects as
``flaggems_vllm.ops.fused_norm_rope``. One program owns one token and runs the
four fused stages back to back:

* Q RMSNorm,
* KV RMSNorm + interleaved RoPE + MLA cache insert,
* indexer-K LayerNorm + RoPE + UE8M0 FP8 quant + packed-cache insert,
* top-k buffer clear.

What differs from the generic/Hopper kernels, and why:

1. One program handles up to ``_BLOCK_TOKENS`` tokens instead of a ``(token, part)``
   2D grid. Program-level fixed cost dominates on AICore, so a block of rows
   amortises one vector-core wave while the row tiles stay in the Unified
   Buffer across the four stages.
2. FP8 conversion goes through ``_f32_to_e4m3_bits``: BiShengIR has no
   ``float8_e4m3fn``. The UE8M0 scale uses ``exp2(ceil(log2(x)))`` on a
   ``[1, D]`` tile; AICore has no scalar float-to-integer conversion.
3. RoPE pairs are addressed with affine 2-D offsets and rotated with
   ``tl.split``/``tl.join``; a stride-2 gather of ``[D] -> [D/2, 2]`` does not
   survive this backend's shape pipeline, and a per-lane partner index
   (``j ^ 1`` / ``j ^ D/2``) lowers to one scalar load per lane.
4. FP8 cache bytes are written through a ``uint8`` pointer and bf16 views are
   passed in by the wrapper: Triton here cannot bitcast a pointer's element
   type.
5. Every launch is at most one whole number of core groups; see
   ``_launch_geometry``. A partial group makes the runtime execute program 0
   more than once, and this operator writes its outputs in place.
"""

import functools

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle as tle
except ModuleNotFoundError:
    # TLE ships with FlagTree, not stock Triton. Every `tle.*` use is inside a
    # @triton.jit body, so the stub only fails if a TLE-backed kernel runs.
    class _MissingTLE:
        def __getattr__(self, name):
            raise ModuleNotFoundError(
                "triton.experimental.tle is required to run this kernel "
                "(requires FlagTree; see tools/setup.sh)."
            )

    tle = _MissingTLE()

from flaggems_vllm.runtime.backend._ascend.fused.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (
    _f32_to_e4m3_bits,
    _ue8m0_scale,
)
from flaggems_vllm.runtime.backend._ascend.ops.indexer_k_quant_and_cache import (
    _f32_to_fp8_e4m3fn,
)

# The runtime rejects a launch whose program count exceeds this, reporting it as
# an invalid coreDim. It is a launch-API limit, not an occupancy one.
MAX_PROGRAMS_PER_LAUNCH = 65535

FP8_MAX = 448.0
INDEXER_CACHE_BLOCK_TILE = 16
INDEXER_CACHE_HEAD_TILE_BYTES = 16
_BLOCK_TOKENS = 4

# MLA cache layouts.
MLA_NONE = 0
MLA_BF16 = 1
MLA_FP8 = 2
MLA_DS_FP8 = 3

_DUMMY_CACHE: dict = {}


def _dummy(shape, dtype, device):
    key = (shape, dtype, device)
    tensor = _DUMMY_CACHE.get(key)
    if tensor is None:
        tensor = torch.empty(shape, dtype=dtype, device=device)
        _DUMMY_CACHE[key] = tensor
    return tensor


def _is_quantized_kv_cache(kv_cache_dtype: str) -> bool:
    return (
        kv_cache_dtype.startswith("fp8")
        or kv_cache_dtype.endswith("per_token_head")
        or kv_cache_dtype.startswith("nvfp4")
    )


def _pow2_divisor(value: int, cap: int) -> int:
    """Largest power of two <= ``cap`` that divides ``value``."""
    divisor = 1
    while divisor * 2 <= cap and value % (divisor * 2) == 0:
        divisor *= 2
    return divisor


@functools.lru_cache(maxsize=None)
def _launch_geometry(device_index: int) -> tuple:
    """(group size, chunk step) for this device.

    The step is the largest whole number of core groups within
    ``MAX_PROGRAMS_PER_LAUNCH`` so each chunk is issued in one launch.
    """
    import torch_npu  # noqa: F401

    with torch.npu.device(device_index):
        torch.npu.set_device(device_index)
        group = int(torch.npu.get_device_limit(device_index)["vector_core_num"])
    return group, MAX_PROGRAMS_PER_LAUNCH // group * group


@triton.jit
def _fused_norm_rope_kernel(
    pos_ptr,
    # Q RMSNorm
    q_ptr,
    q_stride,
    q_w_ptr,
    q_eps,
    q_out_ptr,
    q_out_stride,
    Q_DIM: tl.constexpr,
    Q_CHUNK: tl.constexpr,
    Q_NCHUNK: tl.constexpr,
    # KV RMSNorm
    kv_ptr,
    kv_stride,
    kv_w_ptr,
    kv_eps,
    kv_out_ptr,
    kv_out_stride,
    KV_DIM: tl.constexpr,
    HAS_KV_OUT: tl.constexpr,
    # KV RoPE
    kpe_ptr,
    kpe_stride,
    cos_sin_ptr,
    cos_sin_stride,
    kpe_out_ptr,
    kpe_out_stride,
    KPE_HALF: tl.constexpr,
    HAS_KPE_OUT: tl.constexpr,
    # Indexer K LayerNorm + RoPE
    ik_ptr,
    ik_stride,
    ik_w_ptr,
    ik_b_ptr,
    ik_eps,
    IDX_DIM: tl.constexpr,
    IDX_HALF: tl.constexpr,
    ik_cos_sin_ptr,
    ik_cos_sin_stride,
    ik_out_ptr,
    ik_out_stride,
    HAS_IK_OUT: tl.constexpr,
    # Slots and indexer cache
    slot_ptr,
    idx_slot_ptr,
    HAS_SLOT: tl.constexpr,
    idx_cache_ptr,
    idx_scale_ptr,
    idx_block_size,
    idx_block_stride,
    HAS_IDX_CACHE: tl.constexpr,
    IDX_SHUFFLE: tl.constexpr,
    IDX_BLOCK_TILE: tl.constexpr,
    IDX_HEAD_TILE: tl.constexpr,
    # MLA KV cache
    mla_ptr,
    mla_block_stride,
    mla_entry_stride,
    MLA_BLOCK_SIZE: tl.constexpr,
    MLA_MODE: tl.constexpr,
    mla_scale_ptr,
    mla_bf16_ptr,
    mla_f32_ptr,
    MLA_NUM_TILES: tl.constexpr,
    MLA_TILE_DIM: tl.constexpr,
    # Top-k buffer
    topk_ptr,
    topk_stride,
    TOPK: tl.constexpr,
    TOPK_CHUNK: tl.constexpr,
    TOPK_NCHUNK: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    IDX_INTERLEAVE: tl.constexpr,
    FP8_MAX_C: tl.constexpr,
    BT: tl.constexpr,
    pid_offset,
    num_tokens,
):
    # BT tokens per program: programs are the dominant fixed cost here,
    # so a block of rows amortises one vector-core wave.
    tok_base = (tl.program_id(0).to(tl.int64) + pid_offset) * BT
    for tok_i in tl.static_range(BT):
        tok = tok_base + tok_i
        if tok < num_tokens:
            slot = 0
            slot_ok = True
            if HAS_SLOT:
                slot = tl.load(slot_ptr + tok)
                slot_ok = slot >= 0

            # ---- Q RMSNorm: two chunked passes over the row, no masks. ----
            var = 0.0
            for chunk in tl.static_range(Q_NCHUNK):
                q_off = chunk * Q_CHUNK + tl.arange(0, Q_CHUNK)
                q_val = tl.load(q_ptr + tok * q_stride + q_off).to(tl.float32)
                var += tl.sum(q_val * q_val, axis=0)
            q_rstd = 1.0 / tl.sqrt(var / Q_DIM + q_eps)
            for chunk in tl.static_range(Q_NCHUNK):
                q_off = chunk * Q_CHUNK + tl.arange(0, Q_CHUNK)
                q_val = tl.load(q_ptr + tok * q_stride + q_off).to(tl.float32)
                q_w = tl.load(q_w_ptr + q_off).to(tl.float32)
                q_norm = q_val * q_rstd * q_w
                tl.store(
                    q_out_ptr + tok * q_out_stride + q_off,
                    q_norm.to(q_out_ptr.dtype.element_ty),
                )

            # ---- KV RMSNorm + interleaved RoPE. ----
            kv_off = tl.arange(0, KV_DIM)
            kv_val = tl.load(kv_ptr + tok * kv_stride + kv_off).to(tl.float32)
            kv_w = tl.load(kv_w_ptr + kv_off).to(tl.float32)
            kv_var = tl.sum(kv_val * kv_val, axis=0) / KV_DIM
            kv_rstd = 1.0 / tl.sqrt(kv_var + kv_eps)
            kv_norm = kv_val * kv_rstd * kv_w

            pos = tl.load(pos_ptr + tok)
            half = tl.arange(0, KPE_HALF)
            pair = half[:, None] * 2 + tl.arange(0, 2)[None, :]
            kpe_val = tl.load(kpe_ptr + tok * kpe_stride + pair).to(tl.float32)
            kpe_even, kpe_odd = tl.split(kpe_val)
            cos = tl.load(cos_sin_ptr + pos * cos_sin_stride + half).to(tl.float32)
            sin = tl.load(
                cos_sin_ptr + pos * cos_sin_stride + KPE_HALF + half
            ).to(tl.float32)
            kpe_rot = tl.join(
                kpe_even * cos - kpe_odd * sin, kpe_odd * cos + kpe_even * sin
            )
            # A 2-D [HALF, 2] store is lowered to per-byte writes on AICore; the
            # flattened view keeps the RoPE write a single contiguous vector.
            kpe_flat = tl.arange(0, 2 * KPE_HALF)
            kpe_rot_flat = tl.reshape(kpe_rot, (2 * KPE_HALF,))

            if HAS_KV_OUT:
                tl.store(
                    kv_out_ptr + tok * kv_out_stride + kv_off,
                    kv_norm.to(kv_out_ptr.dtype.element_ty),
                )
            if HAS_KPE_OUT:
                tl.store(
                    kpe_out_ptr + tok * kpe_out_stride + kpe_flat,
                    kpe_rot_flat.to(kpe_out_ptr.dtype.element_ty),
                )

            if MLA_MODE != 0:
                if slot_ok:
                    block_idx = slot // MLA_BLOCK_SIZE
                    block_off = slot % MLA_BLOCK_SIZE
                    base = block_idx * mla_block_stride + block_off * mla_entry_stride

                    if MLA_MODE == 1:
                        tl.store(
                            mla_ptr + base + kv_off,
                            kv_norm.to(mla_ptr.dtype.element_ty),
                        )
                        tl.store(
                            mla_ptr + base + KV_DIM + kpe_flat,
                            kpe_rot_flat.to(mla_ptr.dtype.element_ty),
                        )
                    elif MLA_MODE == 2:
                        mla_scale = tl.load(mla_scale_ptr)
                        tl.store(
                            mla_ptr + base + kv_off,
                            _f32_to_fp8_e4m3fn(
                                tl.minimum(
                                    tl.maximum(kv_norm / mla_scale, -FP8_MAX_C),
                                    FP8_MAX_C,
                                )
                            ),
                        )
                        tl.store(
                            mla_ptr + base + KV_DIM + kpe_flat,
                            _f32_to_fp8_e4m3fn(
                                tl.minimum(
                                    tl.maximum(kpe_rot_flat / mla_scale, -FP8_MAX_C),
                                    FP8_MAX_C,
                                )
                            ),
                        )
                    else:
                        # fp8_ds_mla: per-MLA_TILE_DIM-tile FP8 NoPE with a
                        # power-of-two float32 scale, then a bf16 RoPE tail.
                        tile_off = tl.arange(0, MLA_TILE_DIM)
                        for tile in tl.static_range(MLA_NUM_TILES):
                            t_off = tile * MLA_TILE_DIM + tile_off
                            t_val = tl.load(kv_ptr + tok * kv_stride + t_off).to(
                                tl.float32
                            )
                            t_w = tl.load(kv_w_ptr + t_off).to(tl.float32)
                            t_norm = t_val * kv_rstd * t_w
                            t_2d = tl.reshape(t_norm, (1, MLA_TILE_DIM))
                            t_amax = tl.max(tl.abs(t_2d), axis=1)
                            t_scale, _t_code = _ue8m0_scale(
                                tl.maximum(t_amax * (1.0 / FP8_MAX_C), 1e-4)
                            )
                            tl.store(
                                mla_ptr + base + t_off,
                                tl.reshape(
                                    _f32_to_e4m3_bits(
                                        tl.minimum(
                                            tl.maximum(
                                                t_2d / t_scale[:, None], -FP8_MAX_C
                                            ),
                                            FP8_MAX_C,
                                        )
                                    ),
                                    (MLA_TILE_DIM,),
                                ),
                            )
                            tl.store(
                                mla_f32_ptr
                                + base // 4
                                + KV_DIM // 4
                                + tile
                                + tl.arange(0, 1),
                                t_scale,
                            )
                        rope_dst = base // 2 + (KV_DIM // 2 + 8)
                        tl.store(
                            mla_bf16_ptr + rope_dst + kpe_flat,
                            kpe_rot_flat.to(mla_bf16_ptr.dtype.element_ty),
                        )

            # ---- Top-k clear: shared layers reuse the previous indexer's buffer. ----
            if HAS_INDEXER:
                for chunk in tl.static_range(TOPK_NCHUNK):
                    t_off = chunk * TOPK_CHUNK + tl.arange(0, TOPK_CHUNK)
                    tl.store(
                        topk_ptr + tok * topk_stride + t_off,
                        tl.full((TOPK_CHUNK,), -1, tl.int32),
                    )

            # ---- Indexer-K LayerNorm + RoPE + UE8M0 FP8 cache. ----
            if HAS_INDEXER:
                if slot_ok:
                    idx_off = tl.arange(0, IDX_DIM)
                    ik_val = tl.load(ik_ptr + tok * ik_stride + idx_off).to(tl.float32)
                    ik_w = tl.load(ik_w_ptr + idx_off).to(tl.float32)
                    ik_b = tl.load(ik_b_ptr + idx_off).to(tl.float32)

                    ik_mean = tl.sum(ik_val, axis=0) / IDX_DIM
                    ik_diff = ik_val - ik_mean
                    ik_var = tl.sum(ik_diff * ik_diff, axis=0) / IDX_DIM
                    ik_rstd = 1.0 / tl.sqrt(ik_var + ik_eps)
                    ik_norm = ik_diff * ik_rstd * ik_w + ik_b

                    cos32 = tl.load(
                        ik_cos_sin_ptr + pos * ik_cos_sin_stride + tl.arange(0, IDX_HALF)
                    ).to(tl.float32)
                    sin32 = tl.load(
                        ik_cos_sin_ptr
                        + pos * ik_cos_sin_stride
                        + IDX_HALF
                        + tl.arange(0, IDX_HALF)
                    ).to(tl.float32)
                    # Build the rotated row from affine loads and insert_slice.
                    # A per-lane partner index (j^1 / j^HALF) lowers to a scalar
                    # gather on AICore and is order-of-magnitude slower.
                    res2 = tl.reshape(ik_norm, (1, IDX_DIM))
                    if IDX_INTERLEAVE:
                        pair_off = (
                            tl.arange(0, IDX_HALF)[:, None] * 2
                            + tl.arange(0, 2)[None, :]
                        )
                        p_val = tl.load(ik_ptr + tok * ik_stride + pair_off).to(
                            tl.float32
                        )
                        p_w = tl.load(ik_w_ptr + pair_off).to(tl.float32)
                        p_b = tl.load(ik_b_ptr + pair_off).to(tl.float32)
                        p_norm = (p_val - ik_mean) * ik_rstd * p_w + p_b
                        p_even, p_odd = tl.split(p_norm)
                        rot_even = p_even * cos32 - p_odd * sin32
                        rot_odd = p_odd * cos32 + p_even * sin32
                        res2 = tle.dsa.insert_slice(
                            res2,
                            tl.reshape(tl.join(rot_even, rot_odd), (1, 2 * IDX_HALF)),
                            offsets=(0, 0),
                            sizes=(1, 2 * IDX_HALF),
                            strides=(1, 1),
                        )
                    else:
                        h_off = tl.arange(0, IDX_HALF)
                        v1 = tl.load(ik_ptr + tok * ik_stride + h_off).to(tl.float32)
                        v2 = tl.load(
                            ik_ptr + tok * ik_stride + IDX_HALF + h_off
                        ).to(tl.float32)
                        w1 = tl.load(ik_w_ptr + h_off).to(tl.float32)
                        w2 = tl.load(ik_w_ptr + IDX_HALF + h_off).to(tl.float32)
                        b1 = tl.load(ik_b_ptr + h_off).to(tl.float32)
                        b2 = tl.load(ik_b_ptr + IDX_HALF + h_off).to(tl.float32)
                        n1 = (v1 - ik_mean) * ik_rstd * w1 + b1
                        n2 = (v2 - ik_mean) * ik_rstd * w2 + b2
                        rot1 = n1 * cos32 - n2 * sin32
                        rot_2 = n2 * cos32 + n1 * sin32
                        res2 = tle.dsa.insert_slice(
                            res2,
                            tl.reshape(rot1, (1, IDX_HALF)),
                            offsets=(0, 0),
                            sizes=(1, IDX_HALF),
                            strides=(1, 1),
                        )
                        res2 = tle.dsa.insert_slice(
                            res2,
                            tl.reshape(rot_2, (1, IDX_HALF)),
                            offsets=(0, IDX_HALF),
                            sizes=(1, IDX_HALF),
                            strides=(1, 1),
                        )
                    ik_rot = tl.reshape(res2, (IDX_DIM,))

                    if HAS_IK_OUT:
                        tl.store(
                            ik_out_ptr + tok * ik_out_stride + idx_off,
                            ik_rot.to(ik_out_ptr.dtype.element_ty),
                        )

                    if HAS_IDX_CACHE:
                        idx_pos = tl.load(idx_slot_ptr + tok)
                        # 2-D [1, IDX_DIM] tile with axis=1: a 1-D axis=0 reduction
                        # lowers to a pathological (per-lane) AICore loop here.
                        rot2 = tl.reshape(ik_rot, (1, IDX_DIM))
                        amax = tl.max(tl.abs(rot2), axis=1)
                        scale, _scale_code = _ue8m0_scale(
                            tl.maximum(amax, 1e-4) * (1.0 / FP8_MAX_C)
                        )
                        k_block_idx = idx_pos // idx_block_size
                        k_block_off = idx_pos % idx_block_size
                        k_base = k_block_idx * idx_block_stride
                        if IDX_SHUFFLE:
                            # The shuffled layout is a per-16-lane permutation. A
                            # computed-offset scatter store is unreliable on this
                            # backend, so each head tile becomes one contiguous
                            # 16-byte row.
                            seg_off = tl.arange(0, IDX_HEAD_TILE)
                            row_base = (
                                k_base
                                + k_block_off
                                // IDX_BLOCK_TILE
                                * IDX_BLOCK_TILE
                                * IDX_DIM
                                + k_block_off % IDX_BLOCK_TILE * IDX_HEAD_TILE
                            )
                            for hb in tl.static_range(IDX_DIM // IDX_HEAD_TILE):
                                seg = tle.dsa.extract_slice(
                                    rot2,
                                    (0, hb * IDX_HEAD_TILE),
                                    (1, IDX_HEAD_TILE),
                                    (1, 1),
                                )
                                seg8 = tl.reshape(
                                    _f32_to_e4m3_bits(
                                        tl.minimum(
                                            tl.maximum(
                                                seg / scale[:, None], -FP8_MAX_C
                                            ),
                                            FP8_MAX_C,
                                        )
                                    ),
                                    (IDX_HEAD_TILE,),
                                )
                                tl.store(
                                    idx_cache_ptr
                                    + row_base
                                    + hb * IDX_BLOCK_TILE * IDX_HEAD_TILE
                                    + seg_off,
                                    seg8,
                                )
                        else:
                            ik_fp8 = tl.reshape(
                                _f32_to_e4m3_bits(
                                    tl.minimum(
                                        tl.maximum(
                                            rot2 / scale[:, None], -FP8_MAX_C
                                        ),
                                        FP8_MAX_C,
                                    )
                                ),
                                (IDX_DIM,),
                            )
                            val_off = k_block_off * IDX_DIM + idx_off
                            tl.store(idx_cache_ptr + k_base + val_off, ik_fp8)
                        scale_byte = k_base + idx_block_size * IDX_DIM + k_block_off * 4
                        tl.store(
                            idx_scale_ptr + scale_byte // 4 + tl.arange(0, 1), scale
                        )




@triton.jit
def _fused_norm_rope_block_kernel(
    pos_ptr,
    # Q RMSNorm
    q_ptr,
    q_stride,
    q_w_ptr,
    q_eps,
    q_out_ptr,
    q_out_stride,
    Q_DIM: tl.constexpr,
    Q_CHUNK: tl.constexpr,
    Q_NCHUNK: tl.constexpr,
    # KV RMSNorm
    kv_ptr,
    kv_stride,
    kv_w_ptr,
    kv_eps,
    KV_DIM: tl.constexpr,
    # KV RoPE
    kpe_ptr,
    kpe_stride,
    cos_sin_ptr,
    cos_sin_stride,
    KPE_HALF: tl.constexpr,
    # Indexer K LayerNorm + RoPE (NeoX)
    ik_ptr,
    ik_stride,
    ik_w_ptr,
    ik_b_ptr,
    ik_eps,
    IDX_DIM: tl.constexpr,
    IDX_HALF: tl.constexpr,
    ik_cos_sin_ptr,
    ik_cos_sin_stride,
    # Slots and caches
    slot_ptr,
    idx_slot_ptr,
    idx_cache_ptr,
    idx_scale_ptr,
    idx_block_size,
    idx_block_stride,
    mla_ptr,
    mla_block_stride,
    mla_entry_stride,
    MLA_BLOCK_SIZE: tl.constexpr,
    MLA_MODE: tl.constexpr,
    mla_scale_ptr,
    # Top-k
    topk_ptr,
    topk_stride,
    TOPK: tl.constexpr,
    TOPK_CHUNK: tl.constexpr,
    TOPK_NCHUNK: tl.constexpr,
    TOPK_CLEAR: tl.constexpr,
    FP8_MAX_C: tl.constexpr,
    BT: tl.constexpr,
    pid_offset,
    total_programs,
    tok_offset,
    num_tokens,
):
    """BT tokens per program, every stage as a [BT, D] tile.

    Only the slot-addressed cache writes loop per token; loads, norms, RoPE and
    the top-k clear are vectorised across the whole token block.
    """
    pid = tl.program_id(0).to(tl.int64) + pid_offset
    if pid < total_programs:
        tok0 = pid * BT + tok_offset
        rows = tok0 + tl.arange(0, BT)
        row_ok = rows < num_tokens

        # ---- Q RMSNorm ----
        q_cols = tl.arange(0, Q_CHUNK)
        # Accumulate the squares across chunks in the [BT, CHUNK] tile, then do
        # one 2-D reduction instead of one reduction per chunk: AICore
        # reductions are the costly part here, the elementwise adds are cheap.
        q_acc = tl.zeros((BT, Q_CHUNK), tl.float32)
        for chunk in tl.static_range(Q_NCHUNK):
            c_off = chunk * Q_CHUNK + q_cols
            q_off = rows[:, None] * q_stride + c_off[None, :]
            q_val = tl.load(
                q_ptr + q_off, mask=row_ok[:, None], other=0.0
            ).to(tl.float32)
            q_acc += q_val * q_val
        q_var = tl.sum(q_acc, axis=1)
        q_rstd = 1.0 / tl.sqrt(q_var / Q_DIM + q_eps)
        for chunk in tl.static_range(Q_NCHUNK):
            c_off = chunk * Q_CHUNK + q_cols
            q_off = rows[:, None] * q_stride + c_off[None, :]
            q_val = tl.load(
                q_ptr + q_off, mask=row_ok[:, None], other=0.0
            ).to(tl.float32)
            q_w = tl.load(q_w_ptr + c_off).to(tl.float32)
            q_norm = q_val * q_rstd[:, None] * q_w[None, :]
            tl.store(
                q_out_ptr + q_off,
                q_norm.to(q_out_ptr.dtype.element_ty),
                mask=row_ok[:, None],
            )

        # ---- KV RMSNorm ----
        kv_cols = tl.arange(0, KV_DIM)
        kv_off = rows[:, None] * kv_stride + kv_cols[None, :]
        kv_val = tl.load(
            kv_ptr + kv_off, mask=row_ok[:, None], other=0.0
        ).to(tl.float32)
        kv_w = tl.load(kv_w_ptr + kv_cols).to(tl.float32)
        kv_var = tl.sum(kv_val * kv_val, axis=1) / KV_DIM
        kv_rstd = 1.0 / tl.sqrt(kv_var + kv_eps)
        kv_norm = kv_val * kv_rstd[:, None] * kv_w[None, :]

        # ---- KV interleaved RoPE (even/odd 2-D tiles) ----
        half = tl.arange(0, KPE_HALF)
        kpe_even_off = rows[:, None] * kpe_stride + (2 * half)[None, :]
        kpe_even = tl.load(
            kpe_ptr + kpe_even_off, mask=row_ok[:, None], other=0.0
        ).to(tl.float32)
        kpe_odd = tl.load(
            kpe_ptr + kpe_even_off + 1, mask=row_ok[:, None], other=0.0
        ).to(tl.float32)
        pos = tl.load(pos_ptr + rows, mask=row_ok, other=0)
        cos_base = cos_sin_ptr + pos[:, None] * cos_sin_stride + half[None, :]
        kv_cos = tl.load(
            cos_base, mask=row_ok[:, None], other=0.0
        ).to(tl.float32)
        kv_sin = tl.load(
            cos_base + KPE_HALF, mask=row_ok[:, None], other=0.0
        ).to(tl.float32)
        kpe_new_even = kpe_even * kv_cos - kpe_odd * kv_sin
        kpe_new_odd = kpe_odd * kv_cos + kpe_even * kv_sin
        kpe_even = kpe_new_even
        kpe_odd = kpe_new_odd

        # ---- Indexer-K LayerNorm + NeoX RoPE across the block ----
        idx_cols = tl.arange(0, IDX_DIM)
        idx_off = rows[:, None] * ik_stride + idx_cols[None, :]
        ik_val = tl.load(
            ik_ptr + idx_off, mask=row_ok[:, None], other=0.0
        ).to(tl.float32)
        ik_w = tl.load(ik_w_ptr + idx_cols).to(tl.float32)
        ik_b = tl.load(ik_b_ptr + idx_cols).to(tl.float32)
        ik_mean = tl.sum(ik_val, axis=1) / IDX_DIM
        ik_diff = ik_val - ik_mean[:, None]
        ik_var = tl.sum(ik_diff * ik_diff, axis=1) / IDX_DIM
        ik_rstd = 1.0 / tl.sqrt(ik_var + ik_eps)
        ik_norm = ik_diff * ik_rstd[:, None] * ik_w[None, :] + ik_b[None, :]

        ih = tl.arange(0, IDX_HALF)
        ik_cos_base = (
            ik_cos_sin_ptr + pos[:, None] * ik_cos_sin_stride + ih[None, :]
        )
        ik_cos = tl.load(
            ik_cos_base, mask=row_ok[:, None], other=0.0
        ).to(tl.float32)
        ik_sin = tl.load(
            ik_cos_base + IDX_HALF, mask=row_ok[:, None], other=0.0
        ).to(tl.float32)
        ik_v1 = tle.dsa.extract_slice(
            ik_norm, (0, 0), (BT, IDX_HALF), (1, 1)
        )
        ik_v2 = tle.dsa.extract_slice(
            ik_norm, (0, IDX_HALF), (BT, IDX_HALF), (1, 1)
        )
        ik_rot1 = ik_v1 * ik_cos - ik_v2 * ik_sin
        ik_rot2 = ik_v2 * ik_cos + ik_v1 * ik_sin
        ik_rot = tle.dsa.insert_slice(
            ik_norm, ik_rot1, (0, 0), (BT, IDX_HALF), (1, 1)
        )
        ik_rot = tle.dsa.insert_slice(
            ik_rot, ik_rot2, (0, IDX_HALF), (BT, IDX_HALF), (1, 1)
        )

        ik_amax = tl.max(tl.abs(ik_rot), axis=1)
        ik_scale, _ik_code = _ue8m0_scale(
            tl.maximum(ik_amax, 1e-4) * (1.0 / FP8_MAX_C)
        )
        ik_fp8 = _f32_to_e4m3_bits(
            tl.minimum(
                tl.maximum(ik_rot / ik_scale[:, None], -FP8_MAX_C), FP8_MAX_C
            )
        )

        # ---- Cache writes: contiguous fast path, else per-token scatter ----
        # The slot-addressed scatter store dominates this kernel on AICore. A
        # run of consecutive slots (the common prefill / benchmark case) can be
        # written with affine 2-D strided stores instead. Detect it on the
        # device (cheap: one vector compare + reduction) so no host
        # synchronisation is needed, and fall back to the scatter loop for the
        # general scattered mapping.
        slot_vec = tl.load(slot_ptr + rows, mask=row_ok, other=-1).to(tl.int32)
        idx_vec = tl.load(idx_slot_ptr + rows, mask=row_ok, other=-1).to(tl.int32)
        seq = tl.arange(0, BT)
        slot0 = tl.load(slot_ptr + tok0)
        idx0 = tl.load(idx_slot_ptr + tok0)
        slot0c = tl.maximum(slot0, 0)
        idx0c = tl.maximum(idx0, 0)
        nbad = tle.dsa.extract_element(
            tl.sum(
                tl.reshape(
                    (
                        (
                            (slot_vec != (slot0 + seq).to(tl.int32))
                            | (idx_vec != (idx0 + seq).to(tl.int32))
                        )
                        & row_ok
                    ).to(tl.int32),
                    (1, BT),
                ),
                axis=1,
            ),
            (0,),
        )
        if (
            (nbad == 0)
            & (slot0 >= 0)
            & (idx0 >= 0)
            & (slot0c % MLA_BLOCK_SIZE + BT <= MLA_BLOCK_SIZE)
            & (idx0c % idx_block_size + BT <= idx_block_size)
        ):
            mla_base0 = (
                (slot0c // MLA_BLOCK_SIZE) * mla_block_stride
                + (slot0c % MLA_BLOCK_SIZE) * mla_entry_stride
            )
            row_off = mla_base0 + seq[:, None] * mla_entry_stride
            tl.store(
                mla_ptr + row_off + kv_cols[None, :],
                kv_norm.to(mla_ptr.dtype.element_ty),
                mask=row_ok[:, None],
            )
            rope2 = tl.reshape(tl.join(kpe_even, kpe_odd), (BT, 2 * KPE_HALF))
            tl.store(
                mla_ptr
                + row_off
                + KV_DIM
                + tl.arange(0, 2 * KPE_HALF)[None, :],
                rope2.to(mla_ptr.dtype.element_ty),
                mask=row_ok[:, None],
            )

            idx_base0 = (idx0c // idx_block_size) * idx_block_stride
            ik_off0 = idx0c % idx_block_size
            tl.store(
                idx_cache_ptr
                + idx_base0
                + (ik_off0 + seq)[:, None] * IDX_DIM
                + idx_cols[None, :],
                ik_fp8,
                mask=row_ok[:, None],
            )
            tl.store(
                idx_scale_ptr
                + (idx_base0 + idx_block_size * IDX_DIM + ik_off0 * 4) // 4
                + seq,
                ik_scale,
                mask=row_ok,
            )
        else:
            for t in tl.range(0, BT):
                if tok0 + t < num_tokens:
                    slot = tl.load(slot_ptr + tok0 + t)
                    if slot >= 0:
                        base = (
                            (slot // MLA_BLOCK_SIZE) * mla_block_stride
                            + (slot % MLA_BLOCK_SIZE) * mla_entry_stride
                        )
                        kv_row = tl.reshape(
                            tle.dsa.extract_slice(
                                kv_norm, (t, 0), (1, KV_DIM), (1, 1)
                            ),
                            (KV_DIM,),
                        )
                        ev_row = tl.reshape(
                            tle.dsa.extract_slice(
                                kpe_even, (t, 0), (1, KPE_HALF), (1, 1)
                            ),
                            (KPE_HALF,),
                        )
                        od_row = tl.reshape(
                            tle.dsa.extract_slice(
                                kpe_odd, (t, 0), (1, KPE_HALF), (1, 1)
                            ),
                            (KPE_HALF,),
                        )
                        rope_row = tl.reshape(
                            tl.join(ev_row, od_row), (2 * KPE_HALF,)
                        )
                        tl.store(
                            mla_ptr + base + kv_cols,
                            kv_row.to(mla_ptr.dtype.element_ty),
                        )
                        tl.store(
                            mla_ptr + base + KV_DIM + tl.arange(0, 2 * KPE_HALF),
                            rope_row.to(mla_ptr.dtype.element_ty),
                        )

                    idx_pos = tl.load(idx_slot_ptr + tok0 + t)
                    k_base = (idx_pos // idx_block_size) * idx_block_stride
                    k_block_off = idx_pos % idx_block_size
                    idx_row = tl.reshape(
                        tle.dsa.extract_slice(
                            ik_fp8, (t, 0), (1, IDX_DIM), (1, 1)
                        ),
                        (IDX_DIM,),
                    )
                    tl.store(
                        idx_cache_ptr
                        + k_base
                        + k_block_off * IDX_DIM
                        + idx_cols,
                        idx_row,
                    )
                    scale_byte = (
                        k_base + idx_block_size * IDX_DIM + k_block_off * 4
                    )
                    tl.store(
                        idx_scale_ptr + scale_byte // 4,
                        tle.dsa.extract_element(ik_scale, (t,)),
                    )

        # ---- Top-k clear as a [BT, CHUNK] tile ----
        if TOPK_CLEAR:
            for chunk in tl.static_range(TOPK_NCHUNK):
                t_off = chunk * TOPK_CHUNK + tl.arange(0, TOPK_CHUNK)
                tl.store(
                    topk_ptr
                    + rows[:, None] * topk_stride
                    + t_off[None, :],
                    tl.full((BT, TOPK_CHUNK), -1, tl.int32),
                    mask=row_ok[:, None],
                )
def _prepare(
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
):
    assert positions.ndim == 1
    assert q_c.ndim == 2 and kv_c.ndim == 2 and k_pe.ndim == 2
    assert topk_indices_buffer.ndim == 2

    num_tokens = positions.shape[0]
    q_dim = q_c.shape[-1]
    kv_dim = kv_c.shape[-1]
    device = positions.device

    if mla_kv_cache_dtype == "nvfp4_ds_mla":
        raise NotImplementedError(
            "fused_norm_rope: nvfp4_ds_mla caches require SM100 FP4 packing"
        )

    if not has_indexer:
        index_k = _dummy((1, 1), q_c.dtype, device)
        index_k_layer_norm_w = _dummy((1,), torch.float32, device)
        index_k_layer_norm_bias = _dummy((1,), torch.float32, device)
        index_k_rope_cos_sin_cache = k_rope_cos_sin_cache
        indexer_k_cache = None

    index_k_dim = index_k.shape[-1]
    topk = topk_indices_buffer.shape[-1]

    if indexer_k_cache is None and mla_kv_cache is None:
        slot_mapping = None
    else:
        assert slot_mapping is not None, "slot_mapping is required with a cache"
    if indexer_k_cache is not None and indexer_slot_mapping is None:
        indexer_slot_mapping = slot_mapping

    # ---- Indexer cache ----
    has_idx_cache = indexer_k_cache is not None
    if has_idx_cache:
        idx_cache_u8 = indexer_k_cache.view(torch.uint8)
        idx_scale = idx_cache_u8.view(torch.float32)
        idx_block_size = idx_cache_u8.shape[1]
        idx_block_stride = idx_cache_u8.stride(0)
        idx_head_tile = INDEXER_CACHE_HEAD_TILE_BYTES
    else:
        idx_cache_u8 = _dummy((1,), torch.uint8, device)
        idx_scale = _dummy((1,), torch.float32, device)
        idx_block_size = 1
        idx_block_stride = 0
        idx_head_tile = INDEXER_CACHE_HEAD_TILE_BYTES

    # ---- MLA cache ----
    mla_mode = MLA_NONE
    mla_block_stride = 0
    mla_entry_stride = 0
    mla_block_size = 1
    mla_ptr = _dummy((1,), torch.uint8, device)
    mla_bf16_ptr = _dummy((1,), torch.bfloat16, device)
    mla_f32_ptr = _dummy((1,), torch.float32, device)
    mla_num_tiles = 1
    mla_tile_dim = 1
    if mla_kv_cache is not None:
        mla_block_size = mla_kv_cache.shape[1]
        if mla_kv_cache_dtype == "fp8_ds_mla":
            assert kv_dim == 512, "fp8_ds_mla requires kv_lora_rank == 512"
            mla_mode = MLA_DS_FP8
            mla_num_tiles = kv_dim // 128
            mla_tile_dim = 128
            mla_ptr = mla_kv_cache.view(torch.uint8)
            mla_bf16_ptr = mla_ptr.view(torch.bfloat16)
            mla_f32_ptr = mla_ptr.view(torch.float32)
            mla_block_stride = mla_ptr.stride(0)
            mla_entry_stride = mla_ptr.stride(1)
        elif _is_quantized_kv_cache(mla_kv_cache_dtype):
            mla_mode = MLA_FP8
            mla_ptr = mla_kv_cache.view(torch.uint8)
            mla_block_stride = mla_ptr.stride(0)
            mla_entry_stride = mla_ptr.stride(1)
        else:
            mla_mode = MLA_BF16
            mla_ptr = mla_kv_cache
            mla_block_stride = mla_ptr.stride(0)
            mla_entry_stride = mla_ptr.stride(1)
    if mla_mode == MLA_FP8:
        if mla_k_scale is None:
            mla_k_scale = torch.ones(1, dtype=torch.float32, device=device)
    elif mla_mode == MLA_NONE:
        mla_k_scale = _dummy((1,), torch.float32, device)

    if q_c_out is None:
        q_c_out = torch.empty_like(q_c)
    kv_out_stride = 0
    kpe_out_stride = 0
    ik_out_stride = 0
    if kv_c_out is not None:
        assert kv_c_out.shape == kv_c.shape
        kv_out_stride = kv_c_out.stride(0)
    if k_pe_out is not None:
        assert k_pe_out.shape == k_pe.shape
        kpe_out_stride = k_pe_out.stride(0)
    if index_k_out is not None:
        assert index_k_out.shape == index_k.shape
        ik_out_stride = index_k_out.stride(0)

    q_chunk = _pow2_divisor(q_dim, 512)
    if q_chunk < 64:
        raise NotImplementedError(
            f"fused_norm_rope: q_dim={q_dim} has no power-of-two chunk >= 64"
        )
    if kv_dim & (kv_dim - 1) != 0:
        raise NotImplementedError(
            f"fused_norm_rope: kv_dim={kv_dim} must be a power of two"
        )
    if index_k_dim & (index_k_dim - 1) != 0:
        raise NotImplementedError(
            f"fused_norm_rope: indexer head dim={index_k_dim} must be a power of two"
        )
    kpe_half = k_rope_cos_sin_cache.shape[-1] // 2
    idx_half = index_k_rope_cos_sin_cache.shape[-1] // 2
    if kpe_half & (kpe_half - 1) != 0 or idx_half & (idx_half - 1) != 0:
        raise NotImplementedError("fused_norm_rope: RoPE half dims must be powers of two")

    topk_chunk = _pow2_divisor(topk, 1024)
    if topk_chunk < 8:
        raise NotImplementedError(
            f"fused_norm_rope: TOPK={topk} has no power-of-two chunk >= 8"
        )

    return dict(
        num_tokens=num_tokens,
        device=device,
        q_c_out=q_c_out,
        q_c=q_c,
        q_c_stride=q_c.stride(0),
        q_rms_norm_w=q_rms_norm_w,
        q_rms_eps=q_rms_eps,
        q_out_stride=q_c_out.stride(0),
        q_dim=q_dim,
        q_chunk=q_chunk,
        q_nchunk=q_dim // q_chunk,
        kv_c=kv_c,
        kv_stride=kv_c.stride(0),
        kv_rms_norm_w=kv_rms_norm_w,
        kv_rms_eps=kv_rms_eps,
        kv_c_out=kv_c_out,
        kv_out_stride=kv_out_stride,
        kv_dim=kv_dim,
        kv_out=kv_c_out is not None,
        k_pe=k_pe,
        kpe_stride=k_pe.stride(0),
        kpe_cos_sin=k_rope_cos_sin_cache,
        kpe_cos_sin_stride=k_rope_cos_sin_cache.stride(0),
        k_pe_out=k_pe_out,
        kpe_out_stride=kpe_out_stride,
        kpe_half=kpe_half,
        kpe_out=k_pe_out is not None,
        index_k=index_k,
        index_k_stride=index_k.stride(0),
        index_k_w=index_k_layer_norm_w,
        index_k_b=index_k_layer_norm_bias,
        index_k_eps=index_k_layer_norm_eps,
        index_k_dim=index_k_dim,
        index_k_cos_sin=index_k_rope_cos_sin_cache,
        index_k_cos_sin_stride=index_k_rope_cos_sin_cache.stride(0),
        index_k_half=idx_half,
        index_k_out=index_k_out,
        index_k_out_stride=ik_out_stride,
        index_k_out_flag=index_k_out is not None,
        slot_mapping=slot_mapping,
        has_slot=slot_mapping is not None,
        indexer_slot_mapping=indexer_slot_mapping,
        indexer_k_cache=idx_cache_u8,
        idx_scale=idx_scale,
        idx_block_size=idx_block_size,
        idx_block_stride=idx_block_stride,
        idx_shuffle=bool(indexer_cache_shuffled),
        idx_head_tile=idx_head_tile,
        has_idx_cache=has_idx_cache,
        mla_mode=mla_mode,
        mla_cache=mla_ptr,
        mla_bf16=mla_bf16_ptr,
        mla_f32=mla_f32_ptr,
        mla_block_stride=mla_block_stride,
        mla_entry_stride=mla_entry_stride,
        mla_block_size=mla_block_size,
        mla_scale=mla_k_scale,
        mla_num_tiles=mla_num_tiles,
        mla_tile_dim=mla_tile_dim,
        topk=topk_indices_buffer,
        topk_stride=topk_indices_buffer.stride(0),
        topk_len=topk,
        topk_chunk=topk_chunk,
        topk_nchunk=topk // topk_chunk,
        has_indexer=has_indexer,
        index_interleave=index_rope_interleave,
    )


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
    """Ascend entry point; same contract as the generic implementation."""
    args = _prepare(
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

    device_index = args["device"].index
    if device_index is None:
        device_index = torch.npu.current_device()
    group, step = _launch_geometry(device_index)

    # Large token counts take the block kernel: every stage runs as a
    # [BT, D] tile so the vector unit is fed wide vectors instead of one
    # token-row chain per program.
    use_block = (
        num_tokens >= 256
        and args["has_indexer"]
        and args["has_idx_cache"]
        and args["mla_mode"] == 1
        and not args["idx_shuffle"]
        and not args["index_interleave"]
        and not args["kv_out"]
        and not args["kpe_out"]
        and not args["index_k_out_flag"]
        and args["has_slot"]
    )
    if use_block:
        # BT=16 everywhere: with the affine cache-write fast path the wider
        # [16, D] tiles amortise the per-program bookkeeping and feed wider
        # vector stores, which is bandwidth-bound at large T (it previously
        # used BT=8 past 1024 tokens, tuned for the slow per-token scatter).
        bt = 16
        n_blk = (num_tokens + bt - 1) // bt
        blk_topk_chunk = _pow2_divisor(args["topk_len"], 512)
        blk_topk_nchunk = args["topk_len"] // blk_topk_chunk
        for blk_off in range(0, n_blk, step):
            blk_chunk = min(step, n_blk - blk_off)
            grid = blk_chunk
            if grid > group:
                grid = -(-grid // group) * group
            _fused_norm_rope_block_kernel[(grid,)](
                positions,
                args["q_c"],
                args["q_c_stride"],
                args["q_rms_norm_w"],
                args["q_rms_eps"],
                args["q_c_out"],
                args["q_out_stride"],
                args["q_dim"],
                args["q_chunk"],
                args["q_nchunk"],
                args["kv_c"],
                args["kv_stride"],
                args["kv_rms_norm_w"],
                args["kv_rms_eps"],
                args["kv_dim"],
                args["k_pe"],
                args["kpe_stride"],
                args["kpe_cos_sin"],
                args["kpe_cos_sin_stride"],
                args["kpe_half"],
                args["index_k"],
                args["index_k_stride"],
                args["index_k_w"],
                args["index_k_b"],
                args["index_k_eps"],
                args["index_k_dim"],
                args["index_k_half"],
                args["index_k_cos_sin"],
                args["index_k_cos_sin_stride"],
                args["slot_mapping"],
                args["indexer_slot_mapping"],
                args["indexer_k_cache"],
                args["idx_scale"],
                args["idx_block_size"],
                args["idx_block_stride"],
                args["mla_cache"],
                args["mla_block_stride"],
                args["mla_entry_stride"],
                args["mla_block_size"],
                args["mla_mode"],
                args["mla_scale"],
                args["topk"],
                args["topk_stride"],
                args["topk_len"],
                blk_topk_chunk,
                blk_topk_nchunk,
                True,
                FP8_MAX,
                bt,
                blk_off,
                blk_off + blk_chunk,
                0,
                num_tokens,
                num_warps=1,
                num_stages=1,
            )
        return args["q_c_out"]


    kernel_args = (
        positions,
        args["q_c"],
        args["q_c_stride"],
        args["q_rms_norm_w"],
        args["q_rms_eps"],
        args["q_c_out"],
        args["q_out_stride"],
        args["q_dim"],
        args["q_chunk"],
        args["q_nchunk"],
        args["kv_c"],
        args["kv_stride"],
        args["kv_rms_norm_w"],
        args["kv_rms_eps"],
        args["kv_c_out"] if args["kv_out"] else args["kv_c"],
        args["kv_out_stride"],
        args["kv_dim"],
        args["kv_out"],
        args["k_pe"],
        args["kpe_stride"],
        args["kpe_cos_sin"],
        args["kpe_cos_sin_stride"],
        args["k_pe_out"] if args["kpe_out"] else args["k_pe"],
        args["kpe_out_stride"],
        args["kpe_half"],
        args["kpe_out"],
        args["index_k"],
        args["index_k_stride"],
        args["index_k_w"],
        args["index_k_b"],
        args["index_k_eps"],
        args["index_k_dim"],
        args["index_k_half"],
        args["index_k_cos_sin"],
        args["index_k_cos_sin_stride"],
        args["index_k_out"] if args["index_k_out_flag"] else args["index_k"],
        args["index_k_out_stride"],
        args["index_k_out_flag"],
        args["slot_mapping"] if args["has_slot"] else args["indexer_k_cache"],
        (
            args["indexer_slot_mapping"]
            if args["indexer_slot_mapping"] is not None
            else (args["slot_mapping"] if args["has_slot"] else args["indexer_k_cache"])
        ),
        args["has_slot"],
        args["indexer_k_cache"],
        args["idx_scale"],
        args["idx_block_size"],
        args["idx_block_stride"],
        args["has_idx_cache"],
        args["idx_shuffle"],
        INDEXER_CACHE_BLOCK_TILE,
        args["idx_head_tile"],
        args["mla_cache"],
        args["mla_block_stride"],
        args["mla_entry_stride"],
        args["mla_block_size"],
        args["mla_mode"],
        args["mla_scale"],
        args["mla_bf16"],
        args["mla_f32"],
        args["mla_num_tiles"],
        args["mla_tile_dim"],
        args["topk"],
        args["topk_stride"],
        args["topk_len"],
        args["topk_chunk"],
        args["topk_nchunk"],
        args["has_indexer"],
        args["index_interleave"],
        FP8_MAX,
    )

    # Only batch tokens when the block grid still fills every vector core, so
    # small decode batches keep one program per token.
    block_tokens = _BLOCK_TOKENS if num_tokens >= group * _BLOCK_TOKENS else 1
    n_blocks = (num_tokens + block_tokens - 1) // block_tokens
    step_blocks = max(1, step)
    for blk_off in range(0, n_blocks, step_blocks):
        chunk = min(step_blocks, n_blocks - blk_off)
        grid = chunk
        if grid > group:
            grid = -(-grid // group) * group
        _fused_norm_rope_kernel[(grid,)](
            *kernel_args,
            block_tokens,
            blk_off,
            num_tokens,
            num_warps=1,
            num_stages=1,
        )
    return args["q_c_out"]


__all__ = ["fused_norm_rope"]
