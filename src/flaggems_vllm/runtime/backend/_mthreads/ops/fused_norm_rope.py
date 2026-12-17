# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MUSA (MTT S5000) `fused_norm_rope` for DeepSeek-V3.2 (DSA) layers.

Same vLLM 0.32 interface and side effects as
``flaggems_vllm.ops.fused_norm_rope``. The portable implementation is correct on
MUSA but its ``@libentry``/``@libtuner`` dispatch costs tens of microseconds per
call, which dominates this op at the decode token counts vLLM runs (1-512
tokens). This specialization keeps the same math and:

* launches a plain ``@triton.jit`` kernel directly, skipping the generic
  entry/tuner wrapper (the op is host-bound below ~1k tokens), and caches the
  compiled kernel together with its bound runtime arguments so repeat calls
  skip Triton's per-call argument re-specialization;
* uses a 2D grid ``(num_tokens, 3)`` (Q / KV+MLA / indexer+top-k) instead of 4
  programs per token, folding the top-k buffer clear into the indexer program
  and using only 2 parts when there is no indexer;
* loads, rotates and stores the interleaved ``k_pe`` RoPE as one contiguous
  vector (``tl.split`` / ``tl.join``) instead of two stride-2 gathers.

``fp8_ds_mla`` is a rare byte-addressed layout; it delegates to the generic
implementation instead of duplicating that path.
"""

import torch
import triton
import triton.language as tl

try:
    from triton import knobs as _knobs
    from triton.runtime import driver as _triton_driver
except Exception:  # pragma: no cover - Triton without these internals
    _knobs = None
    _triton_driver = None

from flaggems_vllm import runtime
from flaggems_vllm.ops.fused_norm_rope import (
    _FP8_MAX,
    _INDEXER_CACHE_BLOCK_TILE,
    _fp8_quant_and_cache_write,
    _prepare_fused_norm_rope,
    _rms_norm,
)
from flaggems_vllm.ops.fused_norm_rope import (
    fused_norm_rope as _generic_fused_norm_rope,
)


@triton.jit
def _fused_norm_rope_musa_kernel(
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
    kpe_rope_cos_sin_cache_ptr,
    kpe_rope_cos_sin_cache_stride,
    kpe_out_ptr,
    kpe_out_stride,
    KPE_ROT_DIM: tl.constexpr,
    # Index K layer norm
    index_k_ptr,
    index_k_stride,
    index_k_layer_norm_w_ptr,
    index_k_layer_norm_bias_ptr,
    index_k_layer_norm_eps,
    INDEX_K_DIM: tl.constexpr,
    INDEX_K_BLOCK_SIZE: tl.constexpr,
    # Index K RoPE
    index_k_rope_cos_sin_cache_ptr,
    index_k_rope_cos_sin_cache_stride,
    index_k_out_ptr,
    index_k_out_stride,
    INDEX_K_HALF_ROT_DIM: tl.constexpr,
    # Cache params
    slot_mapping_ptr,
    indexer_slot_mapping_ptr,
    # Index K FP8 cache
    indexer_cache_ptr,
    indexer_cache_scale_ptr,
    indexer_cache_block_size,
    indexer_cache_stride,
    INDEXER_CACHE_SHUFFLE: tl.constexpr,
    INDEXER_CACHE_BLOCK_TILE: tl.constexpr,
    INDEXER_CACHE_HEAD_TILE: tl.constexpr,
    # MLA KV cache
    mla_cache_ptr,
    mla_cache_block_stride,
    mla_cache_entry_stride,
    MLA_CACHE_BLOCK_SIZE: tl.constexpr,
    MLA_CACHE_FP8: tl.constexpr,
    mla_cache_scale_ptr,
    # Top k indices
    topk_indices_ptr,
    topk_indices_stride,
    TOPK: tl.constexpr,
    TOPK_BLOCK_SIZE: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    INDEX_ROPE_INTERLEAVE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    num_tokens,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)

    if part == 0:
        # Q RMSNorm. Runs for every row, including padding / DCP non-owner rows.
        q_block = tl.arange(0, Q_BLOCK_SIZE)
        q_mask = q_block < Q_DIM
        q_c = tl.load(q_c_ptr + tok_idx * q_c_stride + q_block, mask=q_mask, other=0.0)
        q_c_rms_w = tl.load(q_rms_norm_w_ptr + q_block, mask=q_mask, other=0.0)
        q_c = _rms_norm(q_c, q_c_rms_w, q_rms_eps, Q_DIM)
        tl.store(q_c_out_ptr + tok_idx * q_c_out_stride + q_block, q_c, mask=q_mask)
        return

    if part == 2 and HAS_INDEXER:
        # Clear the top-k buffer before the slot gate: DCP non-owner rows keep
        # their -1 buffer even though their cache slots are skipped.
        for i in range(0, TOPK, TOPK_BLOCK_SIZE):
            offset = i + tl.arange(0, TOPK_BLOCK_SIZE)
            tl.store(
                topk_indices_ptr + tok_idx * topk_indices_stride + offset,
                -1,
                mask=offset < TOPK,
            )

    if slot_mapping_ptr is None:
        if kv_out_ptr is None and kpe_out_ptr is None and index_k_out_ptr is None:
            return
    elif tl.load(slot_mapping_ptr + tok_idx) < 0 and (
        part != 1 or (kv_out_ptr is None and kpe_out_ptr is None)
    ):
        # Padding, or a token whose KV slot another rank owns.
        return

    if part == 1:
        # KV RMSNorm + interleaved RoPE + MLA concat_and_cache.
        kv_block = tl.arange(0, KV_DIM)
        kv_c = tl.load(kv_ptr + tok_idx * kv_stride + kv_block)
        kv_c_rms_w = tl.load(kv_rms_norm_w_ptr + kv_block)
        kv_c = _rms_norm(kv_c, kv_c_rms_w, kv_rms_eps, KV_DIM)

        pos = tl.load(pos_ptr + tok_idx)
        half_rot: tl.constexpr = KPE_ROT_DIM // 2
        rot_off = tl.arange(0, half_rot)
        cos = tl.load(
            kpe_rope_cos_sin_cache_ptr + pos * kpe_rope_cos_sin_cache_stride + rot_off
        ).to(tl.float32)
        sin = tl.load(
            kpe_rope_cos_sin_cache_ptr
            + pos * kpe_rope_cos_sin_cache_stride
            + half_rot
            + rot_off
        ).to(tl.float32)
        # One contiguous load, rotate adjacent pairs in registers, one store.
        kpe_off = tl.arange(0, KPE_ROT_DIM)
        x = tl.load(kpe_ptr + tok_idx * kpe_stride + kpe_off).to(tl.float32)
        x1, x2 = tl.split(tl.reshape(x, (half_rot, 2)))
        r1 = x1 * cos - x2 * sin
        r2 = x2 * cos + x1 * sin
        roped = tl.reshape(tl.join(r1, r2), (KPE_ROT_DIM,))

        if kv_out_ptr is not None:
            tl.store(kv_out_ptr + tok_idx * kv_out_stride + kv_block, kv_c)
        if kpe_out_ptr is not None:
            tl.store(
                kpe_out_ptr + tok_idx * kpe_out_stride + kpe_off,
                roped.to(kpe_out_ptr.dtype.element_ty),
            )

        if slot_mapping_ptr is not None and mla_cache_entry_stride != 0:
            slot_idx = tl.load(slot_mapping_ptr + tok_idx)
            if slot_idx >= 0:
                dst = (
                    mla_cache_ptr
                    + (slot_idx // MLA_CACHE_BLOCK_SIZE) * mla_cache_block_stride
                    + (slot_idx % MLA_CACHE_BLOCK_SIZE) * mla_cache_entry_stride
                )
                if MLA_CACHE_FP8:
                    # One reciprocal per row, then multiplies: the per-element
                    # FP32 divisions dominate this path otherwise.
                    inv_scale = 1.0 / tl.load(mla_cache_scale_ptr)
                    tl.store(
                        dst + kv_block,
                        (kv_c.to(tl.float32) * inv_scale).to(tl.float8e4nv),
                    )
                    tl.store(
                        dst + KV_DIM + kpe_off,
                        (roped * inv_scale).to(tl.float8e4nv),
                    )
                else:
                    tl.store(dst + kv_block, kv_c)
                    tl.store(dst + KV_DIM + kpe_off, roped)
        return

    # part == 2: indexer K LayerNorm + RoPE + FP8 cache insert.
    if not HAS_INDEXER:
        return

    index_k_block = tl.arange(0, INDEX_K_BLOCK_SIZE)
    index_k_mask = index_k_block < INDEX_K_DIM
    index_k = tl.load(
        index_k_ptr + tok_idx * index_k_stride + index_k_block,
        mask=index_k_mask,
        other=0.0,
    ).to(tl.float32)
    index_k_w = tl.load(
        index_k_layer_norm_w_ptr + index_k_block, mask=index_k_mask, other=0.0
    ).to(tl.float32)
    index_k_b = tl.load(
        index_k_layer_norm_bias_ptr + index_k_block, mask=index_k_mask, other=0.0
    ).to(tl.float32)

    mean = tl.sum(index_k, axis=0) / INDEX_K_DIM
    diff = tl.where(index_k_mask, index_k - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / INDEX_K_DIM
    rstd = tl.rsqrt(var + index_k_layer_norm_eps)
    normed = (index_k - mean) * rstd * index_k_w + index_k_b

    pos = tl.load(pos_ptr + tok_idx)
    in_rope = index_k_block < 2 * INDEX_K_HALF_ROT_DIM
    if INDEX_ROPE_INTERLEAVE:
        cos_idx = index_k_block // 2
        partner_offs = tl.where(in_rope, index_k_block ^ 1, index_k_block)
        sign = tl.where(index_k_block % 2 == 0, -1.0, 1.0)
    else:
        cos_idx = index_k_block % INDEX_K_HALF_ROT_DIM
        partner_offs = tl.where(
            in_rope, index_k_block ^ INDEX_K_HALF_ROT_DIM, index_k_block
        )
        sign = tl.where(index_k_block < INDEX_K_HALF_ROT_DIM, -1.0, 1.0)
    cos_full = tl.load(
        index_k_rope_cos_sin_cache_ptr
        + pos * index_k_rope_cos_sin_cache_stride
        + cos_idx,
        mask=in_rope,
        other=1.0,
    ).to(tl.float32)
    sin_full = tl.load(
        index_k_rope_cos_sin_cache_ptr
        + pos * index_k_rope_cos_sin_cache_stride
        + INDEX_K_HALF_ROT_DIM
        + cos_idx,
        mask=in_rope,
        other=0.0,
    ).to(tl.float32)
    # Re-normalize the rotation partner from the raw row and its affine. Only
    # the rotated prefix needs the partner, so mask to half the row.
    raw_partner = tl.load(
        index_k_ptr + tok_idx * index_k_stride + partner_offs,
        mask=in_rope,
        other=0.0,
    ).to(tl.float32)
    w_partner = tl.load(
        index_k_layer_norm_w_ptr + partner_offs, mask=in_rope, other=0.0
    ).to(tl.float32)
    b_partner = tl.load(
        index_k_layer_norm_bias_ptr + partner_offs, mask=in_rope, other=0.0
    ).to(tl.float32)
    normed_partner = (raw_partner - mean) * rstd * w_partner + b_partner
    roped = normed * cos_full + sign * normed_partner * sin_full
    result = tl.where(in_rope, roped, normed)

    if index_k_out_ptr is not None:
        tl.store(
            index_k_out_ptr + tok_idx * index_k_out_stride + index_k_block,
            result.to(index_k_out_ptr.dtype.element_ty),
            mask=index_k_mask,
        )

    if indexer_cache_ptr is not None and indexer_slot_mapping_ptr is not None:
        slot_idx = tl.load(indexer_slot_mapping_ptr + tok_idx)
        _fp8_quant_and_cache_write(
            result,
            index_k_mask,
            slot_idx,
            indexer_cache_ptr,
            indexer_cache_scale_ptr,
            indexer_cache_block_size,
            indexer_cache_stride,
            index_k_block,
            INDEX_K_DIM,
            INDEXER_CACHE_SHUFFLE,
            INDEXER_CACHE_BLOCK_TILE,
            INDEXER_CACHE_HEAD_TILE,
            FP8_MAX,
        )


def _launch_config(num_tokens):
    """Launch resources for the MUSA kernel.

    One warp per program wins the MUSA sweep at every token count: each
    program owns a single token row, so occupancy comes from the program count
    and wide CTAs only add launch and scheduling cost.
    """
    del num_tokens
    return 1, 1


# Position of ``q_c_out_ptr`` in the kernel's *runtime* argument list (the
# constexpr parameters are not part of it): the only argument that changes
# between calls of one cached entry.
_Q_OUT_RUNTIME_INDEX = 5


# Prepared launch state keyed by the identity of every input plus the values
# baked into the kernel arguments. Serving reuses one set of KV-cache buffers,
# so repeat calls hit the cache and skip the ~40 us host-side argument
# normalization; the cap bounds the retained references.
_LAUNCH_CACHE = {}
_MAX_CACHE_ENTRIES = 8


def _cache_key(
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
    return (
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
        positions.shape[0],
        None if q_c_out is None else q_c_out.stride(0),
    )


def _build_kernel_args(args, positions, q_out):
    """Order the prepared values exactly like the kernel signature."""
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
        args["kpe_half_rot"] * 2,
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
        _INDEXER_CACHE_BLOCK_TILE,
        args["idx_cache_head_tile"],
        args["mla_cache"],
        args["mla_block_stride"],
        args["mla_entry_stride"],
        args["mla_block_size"],
        args["mla_fp8"],
        args["mla_scale"],
        args["topk"],
        args["topk_stride"],
        args["topk_len"],
        1024,
        args["has_indexer"],
        args["index_interleave"],
        _FP8_MAX,
        args["num_tokens"],
    ]


def _capture_fast_launch(kernel_args, grid, num_warps, num_stages):
    """Compile/launch once and capture the low-level launch state.

    ``JITFunction.run`` re-binds and re-specializes every argument on each
    call, which costs ~3.5 us here -- most of the remaining host time at decode
    token counts. Capturing the compiled kernel and its bound runtime arguments
    lets repeat calls go straight to ``CompiledKernel.run``. Returns ``None``
    when the Triton internals are unavailable, so the caller falls back to the
    public launch path.
    """
    if _triton_driver is None or _knobs is None:
        return None
    try:
        compiled = _fused_norm_rope_musa_kernel[grid](
            *kernel_args, num_warps=num_warps, num_stages=num_stages
        )
        device = _triton_driver.active.get_current_device()
        binder = _fused_norm_rope_musa_kernel.device_caches[device][4]
        bound, _, _ = binder(*kernel_args, num_warps=num_warps, num_stages=num_stages)
        if isinstance(bound, dict):
            values = list(bound.values())
            q_out_index = list(bound.keys()).index("q_c_out_ptr")
        else:
            values = list(bound)
            q_out_index = _Q_OUT_RUNTIME_INDEX
        aligned = kernel_args[5].data_ptr() % 16 == 0
        return (compiled, values, q_out_index, aligned)
    except Exception:
        return None


def _fast_launch(fast, grid, device, q_out):
    """Launch a captured kernel with the per-call output pointer patched in."""
    compiled, values, q_out_index, aligned = fast
    if aligned and q_out.data_ptr() % 16 != 0:
        # The kernel was specialized for a 16B-aligned output; re-specialize.
        return False
    values[q_out_index] = q_out.data_ptr()
    device_index = 0 if device.index is None else device.index
    stream = _triton_driver.active.get_current_stream(device_index)
    metadata = compiled.launch_metadata(grid, stream, *values)
    compiled.run(
        grid[0],
        grid[1],
        grid[2],
        stream,
        compiled.function,
        compiled.packed_metadata,
        metadata,
        _knobs.runtime.launch_enter_hook,
        _knobs.runtime.launch_exit_hook,
        *values,
    )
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
    """MUSA entry point; same contract as the generic implementation."""
    if mla_kv_cache_dtype == "fp8_ds_mla":
        # Rare byte-addressed layout; reuse the generic kernel unchanged.
        return _generic_fused_norm_rope(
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

    num_tokens = positions.shape[0]
    if num_tokens == 0:
        return q_c_out if q_c_out is not None else torch.empty_like(q_c)

    key = _cache_key(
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
        if args["num_tokens"] == 0:
            return args["q_c_out"]
        kernel_args = _build_kernel_args(args, positions, args["q_c_out"])
        grid = (num_tokens, 3 if has_indexer else 2, 1)
        num_warps, num_stages = _launch_config(num_tokens)
        device = args["device"]
        fast = _capture_fast_launch(kernel_args, grid, num_warps, num_stages)
        if fast is None:
            with runtime.torch_device_fn.device(device):
                _fused_norm_rope_musa_kernel[grid](
                    *kernel_args, num_warps=num_warps, num_stages=num_stages
                )
        if len(_LAUNCH_CACHE) >= _MAX_CACHE_ENTRIES:
            _LAUNCH_CACHE.clear()
        # kernel_args keeps every input tensor referenced, so a cached entry
        # also keeps the ids in `key` unique until it is evicted.
        _LAUNCH_CACHE[key] = (kernel_args, grid, num_warps, num_stages, device, fast)
        return args["q_c_out"]

    kernel_args, grid, num_warps, num_stages, device, fast = entry
    q_out = q_c_out if q_c_out is not None else torch.empty_like(q_c)
    kernel_args[5] = q_out
    if fast is not None:
        try:
            if _fast_launch(fast, grid, device, q_out):
                return q_out
        except Exception:
            # Triton internals changed under us: drop to the public launch.
            pass
    # Fallback: public launch. The device guard costs ~3 us per call, which is
    # significant for the host-bound decode sizes, so only enter it when the
    # tensors live on a device other than the current one.
    if device.index is None or device.index == runtime.torch_device_fn.current_device():
        _fused_norm_rope_musa_kernel[grid](
            *kernel_args, num_warps=num_warps, num_stages=num_stages
        )
    else:
        with runtime.torch_device_fn.device(device):
            _fused_norm_rope_musa_kernel[grid](
                *kernel_args, num_warps=num_warps, num_stages=num_stages
            )
    return q_out


__all__ = ["fused_norm_rope"]
