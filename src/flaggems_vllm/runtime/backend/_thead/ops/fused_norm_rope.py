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
"""T-Head PPU `fused_norm_rope` for DeepSeek-V3.2 (DSA) layers.

Same vLLM 0.32 interface and side effects as
``flaggems_vllm.ops.fused_norm_rope``. One launch runs every fused stage:

* Q RMSNorm,
* KV RMSNorm + interleaved RoPE + MLA cache insert,
* indexer-K LayerNorm + RoPE + UE8M0 FP8 quant + packed-cache insert,
* top-k buffer clear.

What differs from the generic/Hopper kernels, and why:

1. PPU (flagtree Triton) rejects the OCP ``fp8e4nv`` element type: the backend
   only lowers ``fp8e4b15``/``fp8e5``. All FP8 caches are therefore addressed as
   ``uint8`` and quantized with the bit-exact ``_f32_to_fp8_e4m3fn`` byte
   conversion shared with ``indexer_k_quant_and_cache``. That conversion is the
   same RNE e4m3 encoding the reference uses, so results stay bit-comparable.
2. 2D grid ``(num_tokens, 3)`` (or ``(num_tokens, 2)`` without an indexer): the
   top-k clear is folded into the indexer program so no launch block is idle.
3. The interleaved ``k_pe`` RoPE is loaded, rotated and stored as one contiguous
   vector (``reshape -> tl.split -> tl.join``) instead of two stride-2 gathers.
4. The indexer-K rotation partner comes from the register-resident normalized
   row (``tl.gather``) instead of three extra global-memory reads per token.
5. The launch config is resolved once and the compiled runner is cached per
   buffer set (the same pattern as the Hopper specialization), so steady-state
   calls pay only the launch.
"""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._thead.ops.indexer_k_quant_and_cache import (
    _f32_to_fp8_e4m3fn,
)

FP8_MAX = 448.0

# Top-k clear block: 2048 int32 indices per token, cleared in whole blocks.
TOPK_BLOCK_SIZE = 1024

# Tile shape of the indexer-K cache's shuffled layout (bytes).
INDEXER_CACHE_BLOCK_TILE = 16
INDEXER_CACHE_HEAD_TILE_BYTES = 16

# MLA cache layouts.
MLA_NONE = 0
MLA_BF16 = 1
MLA_FP8 = 2
MLA_DS_FP8 = 3

# Reused dummies for the has_indexer=False path so the indexer arguments never
# allocate per call. The kernel never dereferences them there.
_DUMMY_CACHE: dict = {}

# Compiled runners keyed by every input identity, eps values and switches that
# select or feed the compiled kernel. Entries keep references to the keyed
# tensors so their ids cannot be recycled while an entry is cached.
_LAUNCH_CACHE = {}
_MAX_CACHE_ENTRIES = 8


@triton.jit
def _fp8_bytes(x, FP8_MAX_C: tl.constexpr):
    """Clamp to the FP8 range and return the OCP e4m3 byte encoding."""
    x = tl.minimum(tl.maximum(x, -FP8_MAX_C), FP8_MAX_C)
    return _f32_to_fp8_e4m3fn(x)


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


@triton.jit
def _fused_norm_rope_thead_kernel(
    pos_ptr,
    # Q RMS norm
    q_c_ptr,
    q_c_stride,
    q_rms_norm_w_ptr,
    q_rms_eps,
    q_c_out_ptr,
    q_c_out_stride,
    Q_DIM: tl.constexpr,
    Q_BLOCK_SIZE: tl.constexpr,
    # KV RMS norm
    kv_ptr,
    kv_stride,
    kv_rms_norm_w_ptr,
    kv_rms_eps,
    kv_out_ptr,
    kv_out_stride,
    KV_DIM: tl.constexpr,
    # KV RoPE
    kpe_ptr,
    kpe_stride,
    kpe_cos_sin_ptr,
    kpe_cos_sin_stride,
    kpe_out_ptr,
    kpe_out_stride,
    KPE_ROT_DIM: tl.constexpr,
    # Indexer K LayerNorm
    index_k_ptr,
    index_k_stride,
    index_k_w_ptr,
    index_k_b_ptr,
    index_k_eps,
    INDEX_K_DIM: tl.constexpr,
    INDEX_K_BLOCK_SIZE: tl.constexpr,
    # Indexer K RoPE
    index_k_cos_sin_ptr,
    index_k_cos_sin_stride,
    index_k_out_ptr,
    index_k_out_stride,
    INDEX_K_HALF_ROT_DIM: tl.constexpr,
    # Slot maps
    slot_ptr,
    indexer_slot_ptr,
    # Indexer K FP8 cache (uint8 values + float32 scales)
    idx_cache_ptr,
    idx_scale_ptr,
    idx_block_size,
    idx_block_stride,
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
    TOPK_BLOCK_SIZE: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    INDEX_ROPE_INTERLEAVE: tl.constexpr,
    FP8_MAX_C: tl.constexpr,
    num_tokens,
):
    tok = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)

    if part == 0:
        # Q RMSNorm runs for every row (padding / DCP non-owner rows included).
        q_off = tl.arange(0, Q_BLOCK_SIZE)
        q_mask = q_off < Q_DIM
        q_c = tl.load(q_c_ptr + tok * q_c_stride + q_off, mask=q_mask, other=0.0).to(
            tl.float32
        )
        q_w = tl.load(q_rms_norm_w_ptr + q_off, mask=q_mask, other=0.0).to(
            tl.float32
        )
        q_var = tl.sum(q_c * q_c, axis=0) / Q_DIM
        q_rstd = tl.rsqrt(q_var + q_rms_eps)
        tl.store(
            q_c_out_ptr + tok * q_c_out_stride + q_off,
            (q_c * q_rstd * q_w).to(q_c_out_ptr.dtype.element_ty),
            mask=q_mask,
        )
        return

    if part == 2 and HAS_INDEXER:
        # Clear the top-k buffer before the slot gate: DCP non-owner rows keep
        # their -1 buffer even though their cache slots are skipped.
        for i in range(0, TOPK, TOPK_BLOCK_SIZE):
            t_off = i + tl.arange(0, TOPK_BLOCK_SIZE)
            tl.store(
                topk_ptr + tok * topk_stride + t_off,
                -1,
                mask=t_off < TOPK,
            )

    if slot_ptr is None:
        if kv_out_ptr is None and kpe_out_ptr is None and index_k_out_ptr is None:
            return
    elif tl.load(slot_ptr + tok) < 0 and (
        part != 1 or (kv_out_ptr is None and kpe_out_ptr is None)
    ):
        # Padding, or a token whose KV slot another rank owns.
        return

    if part == 1:
        # KV RMSNorm + interleaved RoPE + MLA concat_and_cache.
        kv_off = tl.arange(0, KV_DIM)
        kv_c = tl.load(kv_ptr + tok * kv_stride + kv_off).to(tl.float32)
        kv_w = tl.load(kv_rms_norm_w_ptr + kv_off).to(tl.float32)
        kv_var = tl.sum(kv_c * kv_c, axis=0) / KV_DIM
        kv_rstd = tl.rsqrt(kv_var + kv_rms_eps)
        kv_norm = kv_c * kv_rstd * kv_w

        pos = tl.load(pos_ptr + tok)
        half_rot: tl.constexpr = KPE_ROT_DIM // 2
        rot_off = tl.arange(0, half_rot)
        cos = tl.load(
            kpe_cos_sin_ptr + pos * kpe_cos_sin_stride + rot_off
        ).to(tl.float32)
        sin = tl.load(
            kpe_cos_sin_ptr + pos * kpe_cos_sin_stride + half_rot + rot_off
        ).to(tl.float32)
        # One contiguous load, rotate adjacent pairs in registers, one store.
        kpe_off = tl.arange(0, KPE_ROT_DIM)
        x = tl.load(kpe_ptr + tok * kpe_stride + kpe_off).to(tl.float32)
        x1, x2 = tl.split(tl.reshape(x, (half_rot, 2)))
        rot1 = x1 * cos - x2 * sin
        rot2 = x2 * cos + x1 * sin
        roped = tl.reshape(tl.join(rot1, rot2), (KPE_ROT_DIM,))

        if kv_out_ptr is not None:
            tl.store(
                kv_out_ptr + tok * kv_out_stride + kv_off,
                kv_norm.to(kv_out_ptr.dtype.element_ty),
            )
        if kpe_out_ptr is not None:
            tl.store(
                kpe_out_ptr + tok * kpe_out_stride + kpe_off,
                roped.to(kpe_out_ptr.dtype.element_ty),
            )

        if slot_ptr is not None and mla_entry_stride != 0:
            slot = tl.load(slot_ptr + tok)
            if slot >= 0:
                base = (
                    (slot // MLA_BLOCK_SIZE) * mla_block_stride
                    + (slot % MLA_BLOCK_SIZE) * mla_entry_stride
                )
                if MLA_MODE == 1:
                    tl.store(
                        mla_ptr + base + kv_off,
                        kv_norm.to(mla_ptr.dtype.element_ty),
                    )
                    tl.store(
                        mla_ptr + base + KV_DIM + kpe_off,
                        roped.to(mla_ptr.dtype.element_ty),
                    )
                elif MLA_MODE == 2:
                    scale = tl.load(mla_scale_ptr)
                    tl.store(
                        mla_ptr + base + kv_off,
                        _fp8_bytes(kv_norm / scale, FP8_MAX_C),
                    )
                    tl.store(
                        mla_ptr + base + KV_DIM + kpe_off,
                        _fp8_bytes(roped / scale, FP8_MAX_C),
                    )
                else:
                    # fp8_ds_mla: per-128-tile FP8 NoPE with a power-of-two
                    # float32 scale, then an unquantized bf16 RoPE tail.
                    kv_2d = tl.reshape(kv_norm, (MLA_NUM_TILES, MLA_TILE_DIM))
                    tile_amax = tl.max(tl.abs(kv_2d), axis=1, keep_dims=True)
                    tile_scale = tl.maximum(tile_amax * (1.0 / FP8_MAX_C), 1e-4)
                    tile_scale = tl.exp2(tl.ceil(tl.log2(tile_scale)))
                    tl.store(
                        mla_ptr + base + kv_off,
                        tl.reshape(
                            _fp8_bytes(kv_2d / tile_scale, FP8_MAX_C), (KV_DIM,)
                        ),
                    )
                    tl.store(
                        mla_f32_ptr
                        + base // 4
                        + KV_DIM // 4
                        + tl.arange(0, MLA_NUM_TILES),
                        tl.reshape(tile_scale, (MLA_NUM_TILES,)),
                    )
                    rope_dst = base // 2 + (KV_DIM // 2 + 8)
                    tl.store(
                        mla_bf16_ptr + rope_dst + kpe_off,
                        roped.to(mla_bf16_ptr.dtype.element_ty),
                    )
        return

    # part == 2: indexer-K LayerNorm + RoPE + UE8M0 FP8 packed-cache insert.
    if not HAS_INDEXER:
        return

    idx_off = tl.arange(0, INDEX_K_BLOCK_SIZE)
    idx_mask = idx_off < INDEX_K_DIM
    ik = tl.load(
        index_k_ptr + tok * index_k_stride + idx_off, mask=idx_mask, other=0.0
    ).to(tl.float32)
    ik_w = tl.load(index_k_w_ptr + idx_off, mask=idx_mask, other=0.0).to(tl.float32)
    ik_b = tl.load(index_k_b_ptr + idx_off, mask=idx_mask, other=0.0).to(tl.float32)

    ik_mean = tl.sum(ik, axis=0) / INDEX_K_DIM
    ik_diff = tl.where(idx_mask, ik - ik_mean, 0.0)
    ik_var = tl.sum(ik_diff * ik_diff, axis=0) / INDEX_K_DIM
    ik_rstd = tl.rsqrt(ik_var + index_k_eps)
    normed = (ik - ik_mean) * ik_rstd * ik_w + ik_b

    pos = tl.load(pos_ptr + tok)
    in_rope = idx_off < 2 * INDEX_K_HALF_ROT_DIM
    if INDEX_ROPE_INTERLEAVE:
        cos_idx = idx_off // 2
        partner_off = tl.where(in_rope, idx_off ^ 1, idx_off)
        sign = tl.where(idx_off % 2 == 0, -1.0, 1.0)
    else:
        cos_idx = idx_off % INDEX_K_HALF_ROT_DIM
        partner_off = tl.where(in_rope, idx_off ^ INDEX_K_HALF_ROT_DIM, idx_off)
        sign = tl.where(idx_off < INDEX_K_HALF_ROT_DIM, -1.0, 1.0)
    cos_full = tl.load(
        index_k_cos_sin_ptr + pos * index_k_cos_sin_stride + cos_idx,
        mask=in_rope,
        other=1.0,
    ).to(tl.float32)
    sin_full = tl.load(
        index_k_cos_sin_ptr
        + pos * index_k_cos_sin_stride
        + INDEX_K_HALF_ROT_DIM
        + cos_idx,
        mask=in_rope,
        other=0.0,
    ).to(tl.float32)
    normed_partner = tl.gather(normed, partner_off, 0)
    roped_ik = normed * cos_full + sign * normed_partner * sin_full
    result = tl.where(in_rope, roped_ik, normed)

    if index_k_out_ptr is not None:
        tl.store(
            index_k_out_ptr + tok * index_k_out_stride + idx_off,
            result.to(index_k_out_ptr.dtype.element_ty),
            mask=idx_mask,
        )

    if idx_cache_ptr is not None and indexer_slot_ptr is not None:
        slot = tl.load(indexer_slot_ptr + tok)
        amax = tl.max(tl.where(idx_mask, tl.abs(result), 0.0), axis=0)
        scale = tl.maximum(amax, 1e-4) / FP8_MAX_C
        scale = tl.exp2(tl.ceil(tl.log2(scale)))
        ik_fp8 = _fp8_bytes(result / scale, FP8_MAX_C)

        k_block_idx = slot // idx_block_size
        k_block_off = slot % idx_block_size
        k_base = k_block_idx * idx_block_stride
        if IDX_SHUFFLE:
            value_off = (
                k_block_off // IDX_BLOCK_TILE * IDX_BLOCK_TILE * INDEX_K_DIM
                + k_block_off % IDX_BLOCK_TILE * IDX_HEAD_TILE
                + idx_off // IDX_HEAD_TILE * IDX_BLOCK_TILE * IDX_HEAD_TILE
                + idx_off % IDX_HEAD_TILE
            )
        else:
            value_off = k_block_off * INDEX_K_DIM + idx_off
        tl.store(idx_cache_ptr + k_base + value_off, ik_fp8, mask=idx_mask)
        scale_byte = k_base + idx_block_size * INDEX_K_DIM + k_block_off * 4
        tl.store(idx_scale_ptr + scale_byte // 4, scale)


def _prepare_fused_norm_rope(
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
) -> dict:
    """Validate the vLLM 0.32 arguments and normalize them for the PPU kernel.

    Unlike the generic preparation, every FP8 cache stays a ``uint8`` view:
    PPU Triton cannot lower the ``float8_e4m3fn`` element type.
    """
    assert positions.ndim == 1
    assert q_c.ndim == 2
    assert kv_c.ndim == 2
    assert k_pe.ndim == 2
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
        # Shared layers: dummies are never dereferenced (HAS_INDEXER skips them).
        indexer_k_cache = None
        index_k = _dummy((1, 1), q_c.dtype, device)
        index_k_layer_norm_w = _dummy((1,), torch.float32, device)
        index_k_layer_norm_bias = _dummy((1,), torch.float32, device)
        index_k_rope_cos_sin_cache = k_rope_cos_sin_cache
    assert index_k is not None
    assert index_k_rope_cos_sin_cache is not None
    index_k_dim = index_k.shape[-1]
    topk = topk_indices_buffer.shape[-1]

    if indexer_k_cache is not None or mla_kv_cache is not None:
        assert slot_mapping is not None, "slot_mapping is required with a cache"
    else:
        slot_mapping = None

    # --- Indexer K cache (byte-addressed) ---
    if indexer_k_cache is not None:
        if indexer_slot_mapping is None:
            indexer_slot_mapping = slot_mapping
        idx_cache_u8 = indexer_k_cache.view(torch.uint8)
        idx_scale_view = idx_cache_u8.view(torch.float32)
        idx_block_size = idx_cache_u8.shape[1]
        idx_block_stride = idx_cache_u8.stride(0)
        idx_shuffle = bool(indexer_cache_shuffled)
        if idx_shuffle:
            assert idx_block_size % INDEXER_CACHE_BLOCK_TILE == 0, (
                f"indexer K cache block size {idx_block_size} must be a "
                f"multiple of {INDEXER_CACHE_BLOCK_TILE} for the shuffled layout"
            )
    else:
        idx_cache_u8 = None
        idx_scale_view = None
        idx_block_size = 1
        idx_block_stride = 0
        idx_shuffle = False

    # --- MLA KV cache ---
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
    if mla_mode == MLA_FP8 and mla_k_scale is None:
        mla_k_scale = torch.ones(1, dtype=torch.float32, device=device)
    elif mla_mode != MLA_FP8:
        mla_k_scale = _dummy((1,), torch.float32, device)

    if q_c_out is None:
        q_c_out = torch.empty_like(q_c)
    kv_out_stride = 0
    kpe_out_stride = 0
    index_k_out_stride = 0
    if kv_c_out is not None:
        assert kv_c_out.shape == kv_c.shape
        kv_out_stride = kv_c_out.stride(0)
    if k_pe_out is not None:
        assert k_pe_out.shape == k_pe.shape
        kpe_out_stride = k_pe_out.stride(0)
    if index_k_out is not None:
        assert index_k_out.shape == index_k.shape
        index_k_out_stride = index_k_out.stride(0)

    return dict(
        num_tokens=num_tokens,
        device=device,
        q_c_out=q_c_out,
        q_c=q_c,
        q_c_stride=q_c.stride(0),
        q_rms_norm_w=q_rms_norm_w,
        q_rms_eps=q_rms_eps,
        q_c_out_stride=q_c_out.stride(0),
        q_dim=q_dim,
        q_block=triton.next_power_of_2(q_dim),
        kv_c=kv_c,
        kv_stride=kv_c.stride(0),
        kv_rms_norm_w=kv_rms_norm_w,
        kv_rms_eps=kv_rms_eps,
        kv_c_out=kv_c_out,
        kv_out_stride=kv_out_stride,
        kv_dim=kv_dim,
        k_pe=k_pe,
        kpe_stride=k_pe.stride(0),
        kpe_cos_sin=k_rope_cos_sin_cache,
        kpe_cos_sin_stride=k_rope_cos_sin_cache.stride(0),
        k_pe_out=k_pe_out,
        kpe_out_stride=kpe_out_stride,
        kpe_rot_dim=k_rope_cos_sin_cache.shape[-1],
        index_k=index_k,
        index_k_stride=index_k.stride(0),
        index_k_w=index_k_layer_norm_w,
        index_k_b=index_k_layer_norm_bias,
        index_k_eps=index_k_layer_norm_eps,
        index_k_dim=index_k_dim,
        index_k_block=triton.next_power_of_2(index_k_dim),
        index_k_cos_sin=index_k_rope_cos_sin_cache,
        index_k_cos_sin_stride=index_k_rope_cos_sin_cache.stride(0),
        index_k_out=index_k_out,
        index_k_out_stride=index_k_out_stride,
        index_k_half_rot=index_k_rope_cos_sin_cache.shape[-1] // 2,
        slot_mapping=slot_mapping,
        indexer_slot_mapping=indexer_slot_mapping,
        indexer_k_cache=idx_cache_u8,
        idx_cache_scale_view=idx_scale_view,
        idx_cache_block_size=idx_block_size,
        idx_cache_stride=idx_block_stride,
        idx_cache_shuffle=idx_shuffle,
        idx_cache_head_tile=INDEXER_CACHE_HEAD_TILE_BYTES,
        mla_cache=mla_ptr,
        mla_block_stride=mla_block_stride,
        mla_entry_stride=mla_entry_stride,
        mla_block_size=mla_block_size,
        mla_mode=mla_mode,
        mla_scale=mla_k_scale,
        mla_bf16=mla_bf16_ptr,
        mla_f32=mla_f32_ptr,
        mla_num_tiles=mla_num_tiles,
        mla_tile_dim=mla_tile_dim,
        topk=topk_indices_buffer,
        topk_stride=topk_indices_buffer.stride(0),
        topk_len=topk,
        has_indexer=has_indexer,
        index_interleave=index_rope_interleave,
    )


def _launch_config(num_tokens: int) -> tuple:
    """num_warps / num_stages per token-count band.

    Measured on PPU-ZW810E: the kernel is memory-bound and each program owns
    one token row, so the token grid already supplies parallelism. Wide CTAs
    only win while the grid is too small to fill the device (``<= 256`` tokens,
    where the extra lanes cut the per-program latency); past that a single warp
    per program is fastest because it packs more programs onto the cores.
    """
    if num_tokens <= 256:
        return 4, 1
    return 1, 1


def _build_kernel_args(args, positions, q_out):
    return [
        positions,
        args["q_c"],
        args["q_c_stride"],
        args["q_rms_norm_w"],
        args["q_rms_eps"],
        q_out,
        args["q_c_out_stride"],
        args["q_dim"],
        args["q_block"],
        args["kv_c"],
        args["kv_stride"],
        args["kv_rms_norm_w"],
        args["kv_rms_eps"],
        args["kv_c_out"],
        args["kv_out_stride"],
        args["kv_dim"],
        args["k_pe"],
        args["kpe_stride"],
        args["kpe_cos_sin"],
        args["kpe_cos_sin_stride"],
        args["k_pe_out"],
        args["kpe_out_stride"],
        args["kpe_rot_dim"],
        args["index_k"],
        args["index_k_stride"],
        args["index_k_w"],
        args["index_k_b"],
        args["index_k_eps"],
        args["index_k_dim"],
        args["index_k_block"],
        args["index_k_cos_sin"],
        args["index_k_cos_sin_stride"],
        args["index_k_out"],
        args["index_k_out_stride"],
        args["index_k_half_rot"],
        args["slot_mapping"],
        args["indexer_slot_mapping"],
        args["indexer_k_cache"],
        args["idx_cache_scale_view"],
        args["idx_cache_block_size"],
        args["idx_cache_stride"],
        args["idx_cache_shuffle"],
        INDEXER_CACHE_BLOCK_TILE,
        args["idx_cache_head_tile"],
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
        TOPK_BLOCK_SIZE,
        args["has_indexer"],
        args["index_interleave"],
        FP8_MAX,
        args["num_tokens"],
    ]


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
    """PPU entry point; same contract as the generic implementation."""
    num_tokens = positions.shape[0]
    if num_tokens == 0:
        return q_c_out if q_c_out is not None else torch.empty_like(q_c)

    # Everything that selects the compiled kernel or is baked into its argument
    # list. q_c_out is patched per call, so only its alignment matters.
    key = (
        id(positions),
        id(q_c),
        id(q_rms_norm_w),
        id(kv_c),
        id(kv_rms_norm_w),
        id(k_pe),
        id(k_rope_cos_sin_cache),
        id(index_k),
        id(index_k_layer_norm_w),
        id(index_k_layer_norm_bias),
        id(index_k_rope_cos_sin_cache),
        id(topk_indices_buffer),
        id(slot_mapping),
        id(indexer_slot_mapping),
        id(indexer_k_cache),
        id(mla_kv_cache),
        id(mla_k_scale),
        id(kv_c_out),
        id(k_pe_out),
        id(index_k_out),
        q_rms_eps,
        kv_rms_eps,
        index_k_layer_norm_eps,
        has_indexer,
        index_rope_interleave,
        indexer_cache_shuffled,
        mla_kv_cache_dtype,
        num_tokens,
        q_c_out is None or q_c_out.data_ptr() % 16 == 0,
    )
    entry = _LAUNCH_CACHE.get(key)
    if entry is None:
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
        q_out = args["q_c_out"]
        kernel_args = _build_kernel_args(args, positions, q_out)
        grid = (num_tokens, 3 if has_indexer else 2, 1)
        num_warps, num_stages = _launch_config(num_tokens)
        with torch_device_fn.device(args["device"]):
            compiled = _fused_norm_rope_thead_kernel[grid](
                *kernel_args, num_warps=num_warps, num_stages=num_stages
            )
        if len(_LAUNCH_CACHE) >= _MAX_CACHE_ENTRIES:
            _LAUNCH_CACHE.clear()
        # Keep the keyed tensors alive so their ids stay unique.
        refs = (
            positions,
            q_c,
            q_rms_norm_w,
            kv_c,
            kv_rms_norm_w,
            k_pe,
            k_rope_cos_sin_cache,
            index_k,
            index_k_layer_norm_w,
            index_k_layer_norm_bias,
            index_k_rope_cos_sin_cache,
            topk_indices_buffer,
            slot_mapping,
            indexer_slot_mapping,
            indexer_k_cache,
            mla_kv_cache,
            mla_k_scale,
            kv_c_out,
            k_pe_out,
            index_k_out,
        )
        entry = (compiled[grid], kernel_args, refs)
        _LAUNCH_CACHE[key] = entry
        return q_out

    run, kernel_args, _ = entry
    q_out = q_c_out if q_c_out is not None else torch.empty_like(q_c)
    kernel_args[5] = q_out
    run(*kernel_args)
    return q_out


__all__ = ["fused_norm_rope"]
