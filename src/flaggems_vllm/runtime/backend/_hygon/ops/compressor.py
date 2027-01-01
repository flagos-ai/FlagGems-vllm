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

"""Hygon DCU (BW1000 / gfx936 & gfx938) v0/v1 DeepSeek-V4 compressor aligned with vLLM-DAS.

Provides drop-in Hygon-optimized replacements for every DeepSeek-V4 compressor
interface in ``vllm`` / ``vllm-plugin-das``:

* ``hcu_linear_bf16_fp32``: Split-K decode projection + gfx936 direct-to-LDS
  prefill GEMM (no intermediate FP32 transpose when weight is NN-contiguous).
* ``save_partial_states``: 2D CU-fanned paged ``state_cache`` writer with 64-bit
  offsets and ``slot_id < 0`` pad skipping.
* ``compress_norm_rope_store_triton`` / ``compress_norm_rope_store_two_stage_triton`` /
  ``compress_norm_rope_store_bf16``: boundary-coalesced CTA scheduling, low-VGPR
  unrolled / 8-row blocked online softmax, fused RMSNorm + GPT-J RoPE, and
  all four vLLM-DAS paged ``kv_cache`` formats (Plain BF16, Sparse FP8 UE8M0,
  Indexer FP8, Indexer MXFP4).
* ``deepseek_v4_compressor``: end-to-end fused vLLM-DAS entry that eliminates
  the ``[T, 2 * coff * head_dim]`` FP32 projection round-trip by fusing
  direct-to-LDS projection (prefill) or Split-K reduction (decode) straight into
  the paged ``state_cache`` with in-register APE addition.

All dynamic sequence / batch / block-size / stride / cache-pointer arguments use
``do_not_specialize`` so runtime shape variations never trigger recompilation.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import torch
import triton
import triton.language as tl

OUTPUT_MODE_BF16 = 0
OUTPUT_MODE_FP8_SPARSE = 1
OUTPUT_MODE_FP8_INDEXER = 2
OUTPUT_MODE_MXFP4_INDEXER = 3

_SUPPORTED_DEVICE_TYPES = ("cuda",)
_NEG_INF = tl.constexpr(-3.4028234663852886e38)
_MXFP4_MIN_AMAX = tl.constexpr(6.0 * (2.0**-126))


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def deepseek_v4_compressor_version(default: str = "v0") -> str:
    """Read GET_FLAGGEMS_VERSION on every public call; v0 never imports TLE."""
    version = os.environ.get("GET_FLAGGEMS_VERSION", default)
    if version in ("v0", "v1"):
        return version
    if version == "v2":
        raise NotImplementedError(
            "deepseek_v4_compressor v2 is reserved for compiler optimizations"
        )
    raise ValueError(
        f"Invalid GET_FLAGGEMS_VERSION={version!r}; expected v0, v1, or v2"
    )


def extract_kv_slot_mapping(k_cache_metadata: Any) -> torch.Tensor:
    """Accept either a vLLM metadata object (.slot_mapping) or a raw Tensor."""
    if isinstance(k_cache_metadata, torch.Tensor):
        return k_cache_metadata
    slot_mapping = getattr(k_cache_metadata, "slot_mapping", None)
    if not isinstance(slot_mapping, torch.Tensor):
        raise TypeError(
            "k_cache_metadata must be a Tensor or provide a Tensor .slot_mapping"
        )
    return slot_mapping


def check_device_tensor(
    tensor: Any,
    name: str,
    *,
    ndim: int | None = None,
    dtypes: tuple[torch.dtype, ...] | None = None,
    device: torch.device | None = None,
    require_last_contiguous: bool = True,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.device.type not in _SUPPORTED_DEVICE_TYPES:
        raise NotImplementedError(
            f"{name} must be on a CUDA/HIP device, got {tensor.device}"
        )
    if device is not None and tensor.device != device:
        raise ValueError(f"{name} must be on device {device}, got {tensor.device}")
    if ndim is not None and tensor.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got {tensor.ndim}D")
    if dtypes is not None and tensor.dtype not in dtypes:
        raise TypeError(f"{name} dtype must be in {dtypes}, got {tensor.dtype}")
    if require_last_contiguous and tensor.ndim >= 1 and tensor.stride(-1) != 1:
        raise ValueError(f"{name} must be contiguous along the last dimension")
    return tensor


def resolve_output_mode(
    kv_cache: torch.Tensor,
    head_dim: int,
    rope_head_dim: int,
    use_fp4_cache: bool,
    quant_block: int,
    token_stride: int,
    scale_dim: int,
) -> int:
    """Validate kv_cache layout and return one of OUTPUT_MODE_*."""
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    if rope_head_dim < 0 or rope_head_dim > head_dim or rope_head_dim % 2 != 0:
        raise ValueError(
            f"rope_head_dim must be even and in [0, head_dim], got {rope_head_dim}"
        )
    if kv_cache.dtype == torch.bfloat16:
        if kv_cache.ndim != 3:
            raise TypeError(
                "Plain BF16 kv_cache must be 3D [blocks, block_size, head_dim]"
            )
        if kv_cache.shape[-1] != head_dim:
            raise ValueError(
                f"Expected BF16 kv_cache last dim {head_dim}, got {kv_cache.shape[-1]}"
            )
        return OUTPUT_MODE_BF16
    if kv_cache.dtype != torch.uint8:
        raise TypeError(
            f"Unsupported kv_cache dtype {kv_cache.dtype}; expected bfloat16 or uint8"
        )
    if kv_cache.ndim != 3:
        raise ValueError(
            f"Quantized uint8 kv_cache must be 3D [blocks, block_size, row_bytes], "
            f"got {kv_cache.ndim}D"
        )
    if head_dim == 512 and not use_fp4_cache:
        nope_dim = head_dim - rope_head_dim
        if quant_block <= 0 or nope_dim % quant_block != 0:
            raise ValueError(
                f"Invalid quant_block={quant_block} for nope_dim={nope_dim}"
            )
        if token_stride < nope_dim + rope_head_dim * 2:
            raise ValueError(
                f"token_stride={token_stride} too small for sparse FP8 layout"
            )
        if scale_dim < nope_dim // quant_block + 1:
            raise ValueError(f"scale_dim={scale_dim} too small for sparse FP8 layout")
        return OUTPUT_MODE_FP8_SPARSE
    if head_dim == 128 and not use_fp4_cache:
        if quant_block != head_dim:
            raise ValueError(
                f"FP8 indexer requires quant_block == head_dim ({head_dim}), "
                f"got {quant_block}"
            )
        if token_stride < head_dim or scale_dim < 4:
            raise ValueError(
                f"Invalid FP8 indexer strides: token_stride={token_stride}, "
                f"scale_dim={scale_dim}"
            )
        return OUTPUT_MODE_FP8_INDEXER
    if head_dim == 128 and use_fp4_cache:
        if quant_block <= 0 or quant_block % 2 != 0 or head_dim % quant_block != 0:
            raise ValueError(
                f"Invalid MXFP4 quant_block={quant_block} for head_dim={head_dim}"
            )
        if token_stride < head_dim // 2 or scale_dim < head_dim // quant_block:
            raise ValueError(
                f"Invalid MXFP4 strides: token_stride={token_stride}, "
                f"scale_dim={scale_dim}"
            )
        return OUTPUT_MODE_MXFP4_INDEXER
    raise ValueError(
        f"Unsupported quantized kv_cache config: head_dim={head_dim}, "
        f"use_fp4_cache={use_fp4_cache}"
    )


def validate_linear_inputs(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    allow_nn: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Validate projection inputs and detect NT [N, H] vs optional NN [H, N] layout."""
    x_in = check_device_tensor(
        hidden_states,
        "hidden_states",
        dtypes=(torch.bfloat16, torch.float16),
    )
    if x_in.ndim < 2:
        raise ValueError(
            f"hidden_states must have at least 2 dims, got shape {tuple(x_in.shape)}"
        )
    w_in = check_device_tensor(
        weight,
        "weight",
        ndim=2,
        dtypes=(x_in.dtype,),
        device=x_in.device,
    )
    hidden_size = x_in.shape[-1]
    x_2d = x_in.reshape(-1, hidden_size)
    if not x_2d.is_contiguous():
        raise ValueError("hidden_states must be contiguous")
    if w_in.shape[1] == hidden_size:
        return x_2d, w_in, False
    if allow_nn and w_in.shape[0] == hidden_size:
        return x_2d, w_in, True
    raise ValueError(
        f"Incompatible projection shapes: hidden_states={tuple(x_in.shape)}, "
        f"weight={tuple(w_in.shape)}"
    )


def validate_save_partial_states_inputs(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    positions: torch.Tensor,
    state_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    state_width: int,
    compress_ratio: int,
) -> tuple[int, int]:
    """Validate save_partial_states inputs and return (num_actual, head_size)."""
    kv_t = check_device_tensor(kv, "kv", ndim=2, dtypes=(torch.float32,))
    dev = kv_t.device
    score_t = check_device_tensor(
        score, "score", ndim=2, dtypes=(torch.float32,), device=dev
    )
    ape_t = check_device_tensor(ape, "ape", ndim=2, dtypes=(torch.float32,), device=dev)
    pos_t = check_device_tensor(
        positions, "positions", ndim=1, dtypes=(torch.int32, torch.int64), device=dev
    )
    cache_t = check_device_tensor(
        state_cache, "state_cache", ndim=3, dtypes=(torch.float32,), device=dev
    )
    slot_t = check_device_tensor(
        slot_mapping,
        "slot_mapping",
        ndim=1,
        dtypes=(torch.int32, torch.int64),
        device=dev,
    )
    if block_size <= 0 or state_width <= 0 or compress_ratio <= 0:
        raise ValueError(
            f"block_size ({block_size}), state_width ({state_width}), and "
            f"compress_ratio ({compress_ratio}) must be positive"
        )
    num_actual = int(slot_t.shape[0])
    head_size = int(kv_t.shape[1])
    if score_t.shape != kv_t.shape:
        raise ValueError(
            f"score shape {tuple(score_t.shape)} must match kv {tuple(kv_t.shape)}"
        )
    if kv_t.shape[0] < num_actual or pos_t.shape[0] < num_actual:
        raise ValueError(
            f"kv ({kv_t.shape[0]}) and positions ({pos_t.shape[0]}) must have "
            f"at least num_actual={num_actual} entries"
        )
    if ape_t.shape[0] < compress_ratio or ape_t.shape[1] < head_size:
        raise ValueError(
            f"ape shape {tuple(ape_t.shape)} too small for "
            f"compress_ratio={compress_ratio}, head_size={head_size}"
        )
    if cache_t.shape[1] != block_size or cache_t.shape[2] < state_width + head_size:
        raise ValueError(
            f"state_cache shape {tuple(cache_t.shape)} incompatible with "
            f"block_size={block_size}, state_width={state_width}, head_size={head_size}"
        )
    return num_actual, head_size


def validate_compress_store_inputs(
    state_cache: torch.Tensor,
    num_actual: int,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    state_width: int,
    cos_sin_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    k_cache_metadata: Any,
    head_dim: int,
    rope_head_dim: int,
    compress_ratio: int,
    overlap: bool,
    use_fp4_cache: bool,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    quant_block: int,
    token_stride: int,
    scale_dim: int,
) -> tuple[torch.Tensor, int]:
    """Validate compress_norm_rope_store inputs and return (kv_slot_mapping, mode)."""
    kv_slot_mapping = (
        k_cache_metadata
        if isinstance(k_cache_metadata, torch.Tensor)
        else extract_kv_slot_mapping(k_cache_metadata)
    )
    if not (
        isinstance(state_cache, torch.Tensor)
        and isinstance(token_to_req_indices, torch.Tensor)
        and isinstance(positions, torch.Tensor)
        and isinstance(slot_mapping, torch.Tensor)
        and isinstance(block_table, torch.Tensor)
        and isinstance(cos_sin_cache, torch.Tensor)
        and isinstance(kv_cache, torch.Tensor)
        and isinstance(rms_norm_weight, torch.Tensor)
    ):
        raise TypeError(
            "All tensor arguments to compress_norm_rope_store must be torch.Tensor"
        )
    dev = state_cache.device
    if dev.type not in _SUPPORTED_DEVICE_TYPES:
        raise NotImplementedError(
            f"state_cache must be on a CUDA/HIP device, got {dev}"
        )
    if (
        token_to_req_indices.device != dev
        or positions.device != dev
        or slot_mapping.device != dev
        or block_table.device != dev
        or cos_sin_cache.device != dev
        or kv_cache.device != dev
        or kv_slot_mapping.device != dev
        or rms_norm_weight.device != dev
    ):
        raise ValueError(f"All tensors must reside on device {dev}")
    if state_cache.ndim != 3 or state_cache.dtype is not torch.float32:
        raise ValueError("state_cache must be a 3D FP32 tensor")
    if (
        token_to_req_indices.ndim != 1
        or positions.ndim != 1
        or slot_mapping.ndim != 1
        or kv_slot_mapping.ndim != 1
        or block_table.ndim != 2
        or cos_sin_cache.ndim != 2
        or rms_norm_weight.ndim != 1
    ):
        raise ValueError(
            "Invalid rank for compress_norm_rope_store metadata or weight tensors"
        )
    if (
        token_to_req_indices.dtype not in (torch.int32, torch.int64)
        or positions.dtype not in (torch.int32, torch.int64)
        or slot_mapping.dtype not in (torch.int32, torch.int64)
        or kv_slot_mapping.dtype not in (torch.int32, torch.int64)
        or block_table.dtype not in (torch.int32, torch.int64)
    ):
        raise TypeError("Index metadata tensors must have dtype int32 or int64")
    if cos_sin_cache.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(f"Unsupported cos_sin_cache dtype {cos_sin_cache.dtype}")
    if rms_norm_weight.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(f"Unsupported rms_norm_weight dtype {rms_norm_weight.dtype}")
    if (
        state_cache.stride(-1) != 1
        or token_to_req_indices.stride(-1) != 1
        or positions.stride(-1) != 1
        or slot_mapping.stride(-1) != 1
        or kv_slot_mapping.stride(-1) != 1
        or block_table.stride(-1) != 1
        or cos_sin_cache.stride(-1) != 1
        or kv_cache.stride(-1) != 1
        or rms_norm_weight.stride(-1) != 1
    ):
        raise ValueError("All tensors must be contiguous along the last dimension")
    if num_actual < 0:
        raise ValueError(f"num_actual must be non-negative, got {num_actual}")
    if block_size <= 0 or state_width <= 0 or compress_ratio <= 0:
        raise ValueError(
            f"block_size ({block_size}), state_width ({state_width}), and "
            f"compress_ratio ({compress_ratio}) must be positive"
        )
    if rms_norm_eps <= 0:
        raise ValueError(f"rms_norm_eps must be positive, got {rms_norm_eps}")
    if rms_norm_weight.shape[0] != head_dim:
        raise ValueError(
            f"rms_norm_weight length {rms_norm_weight.shape[0]} != head_dim {head_dim}"
        )
    if cos_sin_cache.shape[1] < rope_head_dim:
        raise ValueError(
            f"cos_sin_cache width {cos_sin_cache.shape[1]} < rope_head_dim {rope_head_dim}"
        )
    min_width = (1 + int(bool(overlap))) * head_dim
    if (
        state_cache.shape[1] != block_size
        or state_cache.shape[2] < state_width + min_width
    ):
        raise ValueError(
            f"state_cache shape {tuple(state_cache.shape)} incompatible with "
            f"block_size={block_size}, state_width={state_width}, "
            f"head_dim={head_dim}, overlap={overlap}"
        )
    output_mode = resolve_output_mode(
        kv_cache,
        head_dim,
        rope_head_dim,
        bool(use_fp4_cache),
        quant_block,
        token_stride,
        scale_dim,
    )
    return kv_slot_mapping, output_mode


@triton.jit
def _fp32_to_e2m1_nibble(vals):
    """Quantize FP32 values to 4-bit E2M1 (sign + 3-bit magnitude, ties-to-even)."""
    bits = vals.to(tl.uint32, bitcast=True)
    sign_nibble = ((bits >> 31) & 1) << 3
    abs_vals = tl.abs(vals)
    mag = tl.zeros_like(bits)
    mag = tl.where(abs_vals > 0.25, 1, mag)
    mag = tl.where(abs_vals >= 0.75, 2, mag)
    mag = tl.where(abs_vals > 1.25, 3, mag)
    mag = tl.where(abs_vals >= 1.75, 4, mag)
    mag = tl.where(abs_vals > 2.5, 5, mag)
    mag = tl.where(abs_vals >= 3.5, 6, mag)
    mag = tl.where(abs_vals > 5.0, 7, mag)
    return (sign_nibble | mag).to(tl.uint8)


@triton.jit
def _fp32x2_to_fp4x2_portable(even_vals, odd_vals):
    """Pack two FP32 values into one uint8 E2M1x2 byte (low=even, high=odd)."""
    lo_nibble = _fp32_to_e2m1_nibble(even_vals)
    hi_nibble = _fp32_to_e2m1_nibble(odd_vals)
    return (hi_nibble << 4) | lo_nibble


@triton.jit
def _store_compressed_kv_row(
    compressed_vals,
    position,
    kv_slot_idx,
    rms_norm_weight_ptr,
    rms_norm_eps,
    cos_sin_cache_ptr,
    cos_sin_stride0,
    k_cache_ptr,
    k_cache_stride0,
    k_cache_stride1,
    kv_cache_block_size,
    HEAD_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROPE_HEAD_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    OUTPUT_MODE: tl.constexpr,
    QUANT_BLOCK: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    SCALE_DIM: tl.constexpr,
):
    """Apply RMSNorm + interleaved GPT-J RoPE + format-specific store into kv_cache."""
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_SIZE

    norm_w_vals = tl.load(rms_norm_weight_ptr + offs_d, mask=mask_d, other=0.0).to(
        tl.float32
    )
    variance = tl.sum(compressed_vals * compressed_vals, axis=0) / HEAD_SIZE
    rrms = tl.rsqrt(variance + rms_norm_eps)
    normed = compressed_vals * rrms * norm_w_vals

    kv_blk = kv_slot_idx // kv_cache_block_size
    kv_off = kv_slot_idx % kv_cache_block_size

    NOPE_HEAD_DIM: tl.constexpr = HEAD_SIZE - ROPE_HEAD_DIM
    HALF_ROPE: tl.constexpr = ROPE_HEAD_DIM // 2
    NUM_PAIRS: tl.constexpr = BLOCK_D // 2
    NOPE_PAIRS: tl.constexpr = NOPE_HEAD_DIM // 2

    even_vals, odd_vals = tl.split(tl.reshape(normed, (NUM_PAIRS, 2)))
    if ROPE_HEAD_DIM > 0:
        pair_idx = tl.arange(0, NUM_PAIRS)
        rope_pair_local = pair_idx - NOPE_PAIRS
        is_rope_pair = (rope_pair_local >= 0) & (rope_pair_local < HALF_ROPE)
        cs_idx = tl.maximum(tl.minimum(rope_pair_local, HALF_ROPE - 1), 0)

        compressed_pos = (position // COMPRESS_RATIO) * COMPRESS_RATIO
        cos_sin_row_ptr = (
            cos_sin_cache_ptr + compressed_pos.to(tl.int64) * cos_sin_stride0
        )
        cos_vals = tl.load(cos_sin_row_ptr + cs_idx, mask=is_rope_pair, other=1.0).to(
            tl.float32
        )
        sin_vals = tl.load(
            cos_sin_row_ptr + HALF_ROPE + cs_idx, mask=is_rope_pair, other=0.0
        ).to(tl.float32)

        rot_even = even_vals * cos_vals - odd_vals * sin_vals
        rot_odd = odd_vals * cos_vals + even_vals * sin_vals
    else:
        rot_even = even_vals
        rot_odd = odd_vals

    if OUTPUT_MODE == 0:
        rotated = tl.interleave(rot_even, rot_odd)
        out_row_ptr = k_cache_ptr + kv_blk * k_cache_stride0 + kv_off * k_cache_stride1
        tl.store(out_row_ptr + offs_d, rotated.to(tl.bfloat16), mask=mask_d)
    elif OUTPUT_MODE == 1:
        cache_blk_ptr = k_cache_ptr + kv_blk * k_cache_stride0
        fp8_row_ptr = cache_blk_ptr + kv_off * TOKEN_STRIDE
        scale_row_ptr = (
            cache_blk_ptr
            + kv_cache_block_size.to(tl.int64) * TOKEN_STRIDE
            + kv_off * SCALE_DIM
        )
        N_QUANT_BLOCKS: tl.constexpr = BLOCK_D // QUANT_BLOCK
        N_NOPE_BLOCKS: tl.constexpr = NOPE_HEAD_DIM // QUANT_BLOCK
        INV_FP8_MAX: tl.constexpr = 1.0 / 448.0

        quant_in = normed.to(tl.bfloat16).to(tl.float32)
        quant_2d = tl.reshape(quant_in, (N_QUANT_BLOCKS, QUANT_BLOCK))
        blk_absmax = tl.maximum(tl.max(tl.abs(quant_2d), axis=1), 1e-4)
        exponents = tl.ceil(tl.log2(blk_absmax * INV_FP8_MAX))
        inv_scales = tl.exp2(-exponents)
        x_clamped = tl.clamp(
            quant_2d * tl.reshape(inv_scales, (N_QUANT_BLOCKS, 1)), -448.0, 448.0
        )
        x_u8 = tl.reshape(
            x_clamped.to(tl.float8e4nv).to(tl.uint8, bitcast=True), (BLOCK_D,)
        )
        tl.store(fp8_row_ptr + offs_d, x_u8, mask=offs_d < NOPE_HEAD_DIM)

        scale_idx = tl.arange(0, N_QUANT_BLOCKS)
        encoded = tl.maximum(tl.minimum(exponents + 127.0, 255.0), 0.0).to(tl.uint8)
        tl.store(scale_row_ptr + scale_idx, encoded, mask=scale_idx < N_NOPE_BLOCKS)
        tl.store(scale_row_ptr + N_NOPE_BLOCKS, tl.zeros((), dtype=tl.uint8))

        rotated = tl.interleave(rot_even, rot_odd)
        bf16_row_ptr = (fp8_row_ptr + NOPE_HEAD_DIM).to(tl.pointer_type(tl.bfloat16))
        rope_local = offs_d - NOPE_HEAD_DIM
        is_rope = (offs_d >= NOPE_HEAD_DIM) & mask_d
        tl.store(bf16_row_ptr + rope_local, rotated.to(tl.bfloat16), mask=is_rope)
    elif OUTPUT_MODE == 2:
        cache_blk_ptr = k_cache_ptr + kv_blk * k_cache_stride0
        fp8_row_ptr = cache_blk_ptr + kv_off * TOKEN_STRIDE
        scale_row_ptr = (
            cache_blk_ptr
            + kv_cache_block_size.to(tl.int64) * TOKEN_STRIDE
            + kv_off * SCALE_DIM
        )
        INV_FP8_MAX: tl.constexpr = 1.0 / 448.0
        rotated = tl.interleave(rot_even, rot_odd)
        rot_bf16 = rotated.to(tl.bfloat16).to(tl.float32)
        absmax = tl.maximum(tl.max(tl.abs(rot_bf16), axis=0), 1e-4)
        exponent = tl.ceil(tl.log2(absmax * INV_FP8_MAX))
        inv_scale = tl.exp2(-exponent)
        x_clamped = tl.clamp(rot_bf16 * inv_scale, -448.0, 448.0)
        x_u8 = x_clamped.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        tl.store(fp8_row_ptr + offs_d, x_u8, mask=mask_d)
        tl.store(scale_row_ptr.to(tl.pointer_type(tl.float32)), tl.exp2(exponent))
    else:
        cache_blk_ptr = k_cache_ptr + kv_blk * k_cache_stride0
        val_row_ptr = cache_blk_ptr + kv_off * TOKEN_STRIDE
        scale_row_ptr = (
            cache_blk_ptr
            + kv_cache_block_size.to(tl.int64) * TOKEN_STRIDE
            + kv_off * SCALE_DIM
        )
        N_QUANT_BLOCKS: tl.constexpr = HEAD_SIZE // QUANT_BLOCK
        HALF_BLOCK: tl.constexpr = QUANT_BLOCK // 2

        even_bf16 = rot_even.to(tl.bfloat16).to(tl.float32)
        odd_bf16 = rot_odd.to(tl.bfloat16).to(tl.float32)
        even_2d = tl.reshape(even_bf16, (N_QUANT_BLOCKS, HALF_BLOCK))
        odd_2d = tl.reshape(odd_bf16, (N_QUANT_BLOCKS, HALF_BLOCK))
        amax = tl.maximum(
            tl.max(tl.abs(even_2d), axis=1), tl.max(tl.abs(odd_2d), axis=1)
        )
        amax = tl.maximum(amax, _MXFP4_MIN_AMAX)
        log2_ratio = tl.minimum(
            tl.maximum(tl.ceil(tl.log2(amax * (1.0 / 6.0))), -127.0), 127.0
        )
        inv_scale_col = tl.reshape(tl.exp2(-log2_ratio), (N_QUANT_BLOCKS, 1))
        packed = _fp32x2_to_fp4x2_portable(
            even_2d * inv_scale_col, odd_2d * inv_scale_col
        )
        PACKED_BYTES: tl.constexpr = HEAD_SIZE // 2
        packed_flat = tl.reshape(packed, (PACKED_BYTES,))
        tl.store(val_row_ptr + tl.arange(0, PACKED_BYTES), packed_flat)
        ue8m0 = (log2_ratio + 127.0).to(tl.uint8)
        tl.store(scale_row_ptr + tl.arange(0, N_QUANT_BLOCKS), ue8m0)


_DEVICE_PROPS: dict[int, Any] = {}
_DIRECT_COMPILED_CACHE: dict[tuple[Any, ...], Any] = {}


def _get_device_props(device: torch.device) -> Any:
    idx = int(device.index or 0)
    props = _DEVICE_PROPS.get(idx)
    if props is None:
        props = torch.cuda.get_device_properties(idx)
        _DEVICE_PROPS[idx] = props
    return props


def _device_arch(props: Any) -> str:
    return str(getattr(props, "gcnArchName", "")).split(":", 1)[0]


def _weight_pack_tile(hidden: int, channels: int, elem_bytes: int, props: Any) -> int:
    cache_bytes = int(getattr(props, "L2_cache_size", 0) or 0)
    return (
        64
        if cache_bytes > 0 and 2 * hidden * channels * elem_bytes >= cache_bytes
        else 32
    )


def _direct_eligible(
    num_tokens: int,
    hidden: int,
    channels: int,
    dtype: torch.dtype,
    props: Any,
) -> bool:
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    arch = _device_arch(props)
    if arch != "gfx936" or getattr(props, "shared_memory_per_block", 0) < 65536:
        return False
    return (
        num_tokens >= 256
        and channels >= 256
        and channels % 256 == 0
        and hidden >= 64
        and hidden % 64 == 0
    )


def _split_k_count(num_tokens: int, hidden: int, channels: int, cus: int) -> int:
    if num_tokens <= 0 or num_tokens > 128 or hidden < 512:
        return 1
    tile_m = 16 if num_tokens <= 16 else 32
    tiles_mn = ceil_div(num_tokens, tile_m) * ceil_div(channels, 64)
    if tiles_mn >= cus:
        return 1
    target = ceil_div(cus, max(tiles_mn, 1))
    splits = 1
    while splits * 2 <= target and hidden // (splits * 2) >= 256:
        splits *= 2
    return min(splits, 16)


# =============================================================================
# 1. Projection kernels (general, Split-K decode, Split-K fused state save)
# =============================================================================


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "stride_x0",
        "stride_w0",
        "stride_w1",
        "stride_out0",
        "stride_split",
    ]
)
def _split_linear_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    num_tokens,
    stride_x0,
    stride_w0,
    stride_w1,
    stride_out0,
    stride_split,
    HIDDEN: tl.constexpr,
    OUT_DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    CHUNK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Dynamic-T projection kernel supporting both SPLITS=1 and Split-K along H."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    split_id = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < num_tokens
    mask_n = offs_n < OUT_DIM

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_start = split_id * CHUNK_K
    for part in range(tl.cdiv(CHUNK_K, BLOCK_K)):
        k_idx = k_start + part * BLOCK_K + offs_k
        mask_k = (k_idx < HIDDEN) & (k_idx < k_start + CHUNK_K)
        x_vals = tl.load(
            x_ptr + offs_m[:, None].to(tl.int64) * stride_x0 + k_idx[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        w_vals = tl.load(
            w_ptr
            + offs_n[None, :].to(tl.int64) * stride_w0
            + k_idx[:, None].to(tl.int64) * stride_w1,
            mask=mask_n[None, :] & mask_k[:, None],
            other=0.0,
        )
        acc = tl.dot(x_vals, w_vals, acc)

    out_off = (
        split_id.to(tl.int64) * stride_split
        + offs_m[:, None].to(tl.int64) * stride_out0
        + offs_n[None, :]
    )
    tl.store(out_ptr + out_off, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["num_tokens", "stride_split", "stride_out0"])
def _split_linear_reduce_kernel(
    partials_ptr,
    out_ptr,
    num_tokens,
    stride_split,
    stride_out0,
    OUT_DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Reduce Split-K partial sums [SPLITS, T, OUT_DIM] into [T, OUT_DIM]."""
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_t[:, None] < num_tokens) & (offs_n[None, :] < OUT_DIM)
    base_off = offs_t[:, None].to(tl.int64) * stride_out0 + offs_n[None, :]

    acc = tl.zeros((BLOCK_T, BLOCK_N), dtype=tl.float32)
    for split_id in range(SPLITS):
        acc += tl.load(
            partials_ptr + split_id.to(tl.int64) * stride_split + base_off,
            mask=mask,
            other=0.0,
        )
    tl.store(out_ptr + base_off, acc, mask=mask)


@triton.jit(
    do_not_specialize=[
        "state_cache_ptr",
        "num_actual",
        "stride_split",
        "stride_row",
        "ape_stride0",
        "state_stride0",
        "state_stride1",
        "block_size",
        "state_width",
        "compress_ratio",
    ]
)
def _split_reduce_save_states_kernel(
    partials_ptr,
    ape_ptr,
    positions_ptr,
    state_cache_ptr,
    slot_mapping_ptr,
    num_actual,
    stride_split,
    stride_row,
    ape_stride0,
    state_stride0,
    state_stride1,
    block_size,
    state_width,
    compress_ratio,
    PROJ_DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused Split-K reduction + APE addition + paged state_cache write."""
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    half_id = tl.program_id(2)

    mask_t = offs_t < num_actual
    mask_d = offs_d < PROJ_DIM
    slot_ids = tl.load(slot_mapping_ptr + offs_t, mask=mask_t, other=-1).to(tl.int64)
    valid_t = mask_t & (slot_ids >= 0)
    mask_2d = valid_t[:, None] & mask_d[None, :]

    row_off = (
        offs_t[:, None].to(tl.int64) * stride_row
        + half_id.to(tl.int64) * PROJ_DIM
        + offs_d[None, :]
    )
    acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    for split_id in range(SPLITS):
        acc += tl.load(
            partials_ptr + split_id.to(tl.int64) * stride_split + row_off,
            mask=mask_2d,
            other=0.0,
        )

    if half_id == 1:
        pos_vals = tl.load(positions_ptr + offs_t, mask=valid_t, other=0).to(tl.int64)
        ape_rows = pos_vals % compress_ratio
        ape_vals = tl.load(
            ape_ptr + ape_rows[:, None] * ape_stride0 + offs_d[None, :],
            mask=mask_2d,
            other=0.0,
        )
        acc += ape_vals

    safe_slots = tl.maximum(slot_ids, 0)
    blk_ids = safe_slots // block_size
    pos_in_blk = safe_slots % block_size
    cache_base = (
        blk_ids * state_stride0
        + pos_in_blk * state_stride1
        + half_id.to(tl.int64) * state_width
    )
    tl.store(
        state_cache_ptr + cache_base[:, None] + offs_d[None, :],
        acc,
        mask=mask_2d,
    )


# =============================================================================
# 2. 2D CU-fanned save_partial_states kernel
# =============================================================================


@triton.jit(
    do_not_specialize=[
        "state_cache_ptr",
        "num_actual",
        "kv_stride0",
        "score_stride0",
        "ape_stride0",
        "state_stride0",
        "state_stride1",
        "block_size",
        "state_width",
        "compress_ratio",
    ]
)
def _save_partial_states_hygon_kernel(
    kv_ptr,
    kv_stride0,
    score_ptr,
    score_stride0,
    ape_ptr,
    ape_stride0,
    positions_ptr,
    state_cache_ptr,
    state_stride0,
    state_stride1,
    slot_mapping_ptr,
    num_actual,
    block_size,
    state_width,
    compress_ratio,
    HEAD_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """2D CU-fanned save_partial_states kernel with 64-bit cache addressing."""
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_t = offs_t < num_actual
    mask_d = offs_d < HEAD_SIZE

    slot_ids = tl.load(slot_mapping_ptr + offs_t, mask=mask_t, other=-1).to(tl.int64)
    valid_t = mask_t & (slot_ids >= 0)
    mask_2d = valid_t[:, None] & mask_d[None, :]

    safe_slots = tl.maximum(slot_ids, 0)
    blk_ids = safe_slots // block_size
    pos_in_blk = safe_slots % block_size
    cache_base = blk_ids * state_stride0 + pos_in_blk * state_stride1
    tok64 = offs_t.to(tl.int64)

    kv_vals = tl.load(
        kv_ptr + tok64[:, None] * kv_stride0 + offs_d[None, :],
        mask=mask_2d,
        other=0.0,
    )
    tl.store(
        state_cache_ptr + cache_base[:, None] + offs_d[None, :], kv_vals, mask=mask_2d
    )

    pos_vals = tl.load(positions_ptr + offs_t, mask=valid_t, other=0).to(tl.int64)
    ape_rows = pos_vals % compress_ratio
    ape_vals = tl.load(
        ape_ptr + ape_rows[:, None] * ape_stride0 + offs_d[None, :],
        mask=mask_2d,
        other=0.0,
    )
    score_vals = tl.load(
        score_ptr + tok64[:, None] * score_stride0 + offs_d[None, :],
        mask=mask_2d,
        other=0.0,
    )
    tl.store(
        state_cache_ptr + cache_base[:, None] + state_width + offs_d[None, :],
        score_vals + ape_vals,
        mask=mask_2d,
    )


# =============================================================================
# 3. gfx936 direct-to-LDS projection + unified 64-bit fused paged-cache write
# =============================================================================


@triton.jit(do_not_specialize=["stride_w0", "stride_w1"])
def _pack_fused_weight_kernel(
    w_ptr,
    packed_ptr,
    stride_w0,
    stride_w1,
    HIDDEN: tl.constexpr,
    CHANNELS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Repack [CHANNELS, HIDDEN] NT weight into [HIDDEN, CHANNELS] contiguous layout."""
    offs_h = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_h[:, None] < HIDDEN) & (offs_n[None, :] < CHANNELS)
    w_vals = tl.load(
        w_ptr
        + offs_n[None, :].to(tl.int64) * stride_w0
        + offs_h[:, None].to(tl.int64) * stride_w1,
        mask=mask,
        other=0,
    )
    tl.store(
        packed_ptr + offs_h[:, None].to(tl.int64) * CHANNELS + offs_n[None, :],
        w_vals,
        mask=mask,
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "block_size",
        "state_stride0",
        "state_stride1",
        "ape_stride0",
        "compress_ratio",
    ]
)
def _row_map_from_slots_kernel(
    slot_mapping_ptr,
    positions_ptr,
    row_map_ptr,
    num_tokens,
    block_size,
    state_stride0,
    state_stride1,
    ape_stride0,
    compress_ratio,
    BLOCK: tl.constexpr,
):
    """Map vLLM-DAS (slot_mapping, positions) -> 64-bit (cache_bytes, ape_bytes)."""
    offs_t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs_t < num_tokens
    slot_ids = tl.load(slot_mapping_ptr + offs_t, mask=mask, other=-1).to(tl.int64)
    pos_vals = tl.load(positions_ptr + offs_t, mask=mask, other=0).to(tl.int64)
    valid = mask & (slot_ids >= 0)
    safe_slots = tl.maximum(slot_ids, 0)
    cache_elem_off = (safe_slots // block_size) * state_stride0 + (
        safe_slots % block_size
    ) * state_stride1
    ape_elem_off = (pos_vals % compress_ratio) * ape_stride0
    tl.store(
        row_map_ptr + offs_t.to(tl.int64) * 2,
        tl.where(valid, cache_elem_off * 4, -1),
        mask=mask,
    )
    tl.store(
        row_map_ptr + offs_t.to(tl.int64) * 2 + 1,
        ape_elem_off * 4,
        mask=mask,
    )


@functools.lru_cache(maxsize=128)
def _direct_core_assembly(k: int, n: int, dtype: str, stagger: bool) -> list[str]:
    """Generate gfx936 256x256 4-slot direct-to-LDS MMAC core instructions."""
    stride = 1 << (min(k, 4096).bit_length() - 1)
    code = [f"v_mov_b32 v{i}, 0" for i in range(128)]
    code += [
        f"v_readfirstlane_b32 s{dst}, v{src}"
        for dst, src in (
            (32, 192),
            (33, 193),
            (36, 194),
            (37, 195),
            (40, 201),
            (41, 202),
            (38, 203),
        )
    ]
    code += [
        "s_mov_b32 s34, 0x7ffffffe",
        "s_mov_b32 s35, 0x20000",
        "s_mov_b32 s39, 0x20000",
        f"s_or_b32 s37, s37, {0x40000000 | (stride * 2 << 16)}",
        "v_mov_b32 v176, v209",
        "v_mov_b32 v177, v197",
    ]

    def copy(slot: int) -> list[str]:
        return [
            f"s_add_u32 m0, s40, {slot * 16384}",
            "buffer_load_dwordx4 v196, s[32:35], 0 offen lds",
            f"s_add_u32 m0, s41, {slot * 16384}",
            "buffer_load_dwordx4 v[176:177], s[36:39], 0 idxen offen lds",
            f"s_add_u32 s32, s32, {32 * n}",
            "s_addc_u32 s33, s33, 0",
            "s_add_u32 s36, s36, 32",
            "s_addc_u32 s37, s37, 0",
        ]

    def read(slot: int, frag: int) -> list[str]:
        off, a_reg, b_reg = slot * 16384, 128 + 16 * frag, 160 + 8 * frag
        return [
            f"ds_read_m32x16_b16_alt v[{a_reg + 4 * i}:{a_reg + 4 * i + 3}], "
            f"v{200 if i == 3 else 198} offset:{off + i * 64}"
            for i in range(4)
        ] + [
            f"ds_read2st64_b64 v[{b_reg + 4 * i}:{b_reg + 4 * i + 3}], "
            f"v{204 if i else 199} offset0:{off // 512} offset1:{off // 512 + 8}"
            for i in range(2)
        ]

    def mul(frag: int) -> list[str]:
        return (
            ["s_setprio 1"]
            + [
                f"v_mmac_f32_16x16x16_{dtype} "
                f"v[{(c * 8 + r) * 4}:{(c * 8 + r) * 4 + 3}], "
                f"v[{128 + frag * 16 + r * 2}:{128 + frag * 16 + r * 2 + 1}], "
                f"v[{160 + frag * 8 + c * 2}:{160 + frag * 8 + c * 2 + 1}], "
                f"v[{(c * 8 + r) * 4}:{(c * 8 + r) * 4 + 3}]"
                for c in range(4)
                for r in range(8)
            ]
            + ["s_setprio 0"]
        )

    def loop(early: bool = False) -> list[str]:
        insts = [f"s_mov_b32 s24, {k // 64 - 1}", "1:"]
        for step in range(4):
            insts += read((step + 1) % 4, (step + 1) % 2) + copy(step)
            if early:
                insts += [
                    "s_waitcnt lgkmcnt(0)",
                    "s_waitcnt vmcnt(4)",
                    "s_barrier",
                ] + mul(step % 2)
            else:
                insts += (
                    ["s_waitcnt lgkmcnt(6)"]
                    + mul(step % 2)
                    + ["s_waitcnt lgkmcnt(0)", "s_waitcnt vmcnt(4)", "s_barrier"]
                )
        return insts + [
            "s_sub_u32 s24, s24, 1",
            "s_cmp_lg_u32 s24, 0",
            "s_cbranch_scc1 1b",
        ]

    for slot in range(4):
        code += copy(slot)
    code += (
        ["s_waitcnt vmcnt(4)", "s_barrier"]
        + read(0, 0)
        + ["s_waitcnt lgkmcnt(0)", "s_barrier"]
    )
    if k > 64:
        if stagger:
            code += (
                [
                    "v_readfirstlane_b32 s44, v209",
                    f"s_cmp_lt_u32 s44, {16 * (k // stride)}",
                    "s_cbranch_scc1 50f",
                ]
                + loop()
                + ["s_branch 51f", "50:"]
                + loop(early=True)
                + ["51:"]
            )
        else:
            code += loop()
    for step in range(4):
        if step < 3:
            code += read(step + 1, (step + 1) % 2)
        code += (
            [f"s_waitcnt lgkmcnt({6 if step < 3 else 0})"]
            + mul(step % 2)
            + [f"s_waitcnt vmcnt({2 if step == 0 else 0})", "s_barrier"]
        )
    return code


@functools.lru_cache(maxsize=128)
def _build_direct_assembly(
    hidden: int, channels: int, dtype: str, stagger: bool, mode: str
) -> tuple[str, str]:
    """Assemble gfx936 direct-to-LDS core + fp32 or unified 64-bit cache epilogue."""
    code = list(_direct_core_assembly(hidden, channels, dtype, stagger))
    coords = [(c, comp) for c in range(4) for comp in range(4)]
    in_end = 210 if mode == "fp32" else 215
    constraints = ",".join(
        [f"={{v{i}}}" for i in range(128)]
        + [f"{{v{i}}}" for i in range(192, in_end)]
        + [f"~{{v{i}}}" for i in list(range(128, 192)) + [in_end]]
        + [f"~{{s{i}}}" for i in range(24, 46)]
        + ["~{vcc}", "~{scc}", "~{m0}", "~{memory}"]
    )
    ep = [
        "s_waitcnt 0",
        "s_barrier",
        "v_readfirstlane_b32 s24, v205",
        "v_readfirstlane_b32 s25, v206",
        "s_mov_b32 s26, 0x7ffffffe",
        "s_mov_b32 s27, 0x20000",
    ]

    if mode == "fp32":
        for c, comp in coords:
            row = c * 16 + comp * 4
            ep += [
                f"v_add_u32 v210, {row * channels * 4}, v207",
                f"v_cmp_gt_i32 vcc, v208, {row}",
                "s_and_saveexec_b64 s[28:29], vcc",
            ]
            for p in range(4):
                lo = 4 * (c * 8 + p * 2) + comp
                ep += [
                    f"buffer_store_dword v{lo}, v210, s[24:27], 0 offen offset:{p * 128}",
                    f"buffer_store_dword v{lo + 4}, v210, s[24:27], 0 offen offset:{p * 128 + 4}",
                ]
            ep += ["s_or_b64 exec, exec, s[28:29]"]
        return "\n".join(code + ep + ["s_waitcnt 0"]), constraints

    proj = channels // 2
    ep += [
        "v_readfirstlane_b32 s28, v210",
        "v_readfirstlane_b32 s29, v211",
        "v_mov_b32 v183, s29",
        "v_readfirstlane_b32 s32, v212",
        "v_readfirstlane_b32 s33, v213",
        "s_mov_b32 s34, 0x7ffffffe",
        "s_mov_b32 s35, 0x20000",
        "v_readfirstlane_b32 s38, v214",
        f"s_cmp_ge_u32 s38, {proj * 4}",
        "s_cbranch_scc1 90f",
    ]
    ape_bases = (160, 168, 184)

    def guard(row: int, m_reg: int) -> list[str]:
        return [
            f"v_cmp_gt_i32 vcc, v208, {row}",
            "s_and_saveexec_b64 s[36:37], vcc",
            f"v_cmp_ne_u32 vcc, v{m_reg + 1}, -1",
            "s_and_b64 exec, exec, vcc",
        ]

    def rows64(gate: bool) -> list[str]:
        insts: list[str] = []
        for st in range(0, 16, 8):
            batch = coords[st : st + 8]
            for sl, (c, comp) in enumerate(batch):
                row, m_reg = c * 16 + comp * 4, 128 + 4 * sl
                insts += [
                    f"v_cmp_gt_i32 vcc, v208, {row}",
                    "s_and_saveexec_b64 s[36:37], vcc",
                    f"buffer_load_dwordx4 v[{m_reg}:{m_reg + 3}], v207, s[24:27], 0 offen offset:{row * 16}",
                    "s_or_b64 exec, exec, s[36:37]",
                ]
            insts += ["s_waitcnt vmcnt(0)"]
            step = len(ape_bases) if gate else 1
            for gs in range(0, len(batch), step):
                grp = list(enumerate(batch))[gs : gs + step]
                if gate:
                    for gsl, (sl, (c, comp)) in enumerate(grp):
                        m_reg = 128 + 4 * sl
                        insts += guard(c * 16 + comp * 4, m_reg) + [
                            f"v_add_u32 v178, v{m_reg + 2}, v214",
                            f"v_add_u32 v178, {-proj * 4}, v178",
                        ]
                        insts += [
                            f"buffer_load_dwordx2 v[{ape_bases[gsl] + 2 * p}:{ape_bases[gsl] + 2 * p + 1}], "
                            f"v178, s[32:35], 0 offen offset:{p * 128}"
                            for p in range(4)
                        ]
                        insts += ["s_or_b64 exec, exec, s[36:37]"]
                    insts += ["s_waitcnt vmcnt(0)"]
                for gsl, (sl, (c, comp)) in enumerate(grp):
                    m_reg = 128 + 4 * sl
                    insts += guard(c * 16 + comp * 4, m_reg) + [
                        f"v_add_co_u32 v176, vcc, s28, v{m_reg}",
                        f"v_addc_co_u32 v177, vcc, v183, v{m_reg + 1}, vcc",
                        "v_add_co_u32 v176, vcc, v214, v176",
                        "v_addc_co_u32 v177, vcc, 0, v177, vcc",
                    ]
                    for p in range(4):
                        lo, src_r = 4 * (c * 8 + p * 2) + comp, ape_bases[gsl] + 2 * p
                        if gate:
                            insts += [
                                f"v_add_f32 v180, v{lo}, v{src_r}",
                                f"v_add_f32 v181, v{lo + 4}, v{src_r + 1}",
                            ]
                        else:
                            insts += [
                                f"v_mov_b32 v180, v{lo}",
                                f"v_mov_b32 v181, v{lo + 4}",
                            ]
                        insts += [
                            f"flat_store_dwordx2 v[176:177], v[180:181] offset:{p * 128}"
                        ]
                    insts += ["s_or_b64 exec, exec, s[36:37]"]
        return insts

    return (
        "\n".join(
            code
            + ep
            + rows64(False)
            + ["s_branch 91f", "90:"]
            + rows64(True)
            + ["91:", "s_waitcnt 0"]
        ),
        constraints,
    )


@triton.jit(do_not_specialize=["out_or_cache_ptr", "num_tokens"])
def _fused_direct_projection_kernel(
    x_ptr,
    w_ptr,
    out_or_cache_ptr,
    ape_ptr,
    row_map_ptr,
    num_tokens,
    CHANNELS: tl.constexpr,
    HIDDEN: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    ASM: tl.constexpr,
    CONSTRAINTS: tl.constexpr,
    FUSED_CACHE: tl.constexpr,
    ALLOC: tl.constexpr = None,
    LOCAL_PTR: tl.constexpr = None,
):
    """Dynamic-T gfx936 direct-to-LDS GEMM (FUSED_CACHE=True writes paged state_cache)."""
    if ALLOC is not None:
        shared_base = (
            LOCAL_PTR(ALLOC((65536,), tl.uint8, nv_mma_shared_layout=False), (0,))
            .to(tl.uint64)
            .to(tl.uint32)
        )
    else:
        shared_base = tl.full((), 0, tl.uint32)

    th = tl.arange(0, 512)
    lane, wm, wn, akb = th % 64, th // 64 % 2, th // 128, th // 32
    ak = (akb & 1) * 2 + ((akb >> 1) & 1) + (akb >> 2) * 4
    bm = lane // 2 % 4 + lane // 8 * 32 + th // 64 * 4
    KS: tl.constexpr = triton.next_power_of_2(min(HIDDEN, 4096) + 1) // 2
    KF: tl.constexpr = HIDDEN // KS
    off_a = (ak * CHANNELS + th % 32 * 8) * 2
    off_b = (bm * (HIDDEN % KS) + th % 2 * 8) * 2
    ac = (
        lane % 4 * 8
        + lane // 4 % 2 * 544
        + lane // 8 % 2 * 256
        + lane // 16 * 1024
        + wm * 128
    )
    ra = ac * 2 + shared_base
    ra_last = (
        ac - tl.where((wm == 1) & (lane // 4 % 4 == 3), 512, 0)
    ) * 2 + shared_base
    bc = lane % 4 * 16 + lane // 4 % 4 * 520 + lane // 16 * 4 + wn * 128
    rb = 8192 + bc * 2 + shared_base
    sec = bc * 2 + 128
    rb_sec = (
        8192
        + sec
        - tl.where(sec >= lane % 16 // 4 * 1024 + 1024, 1024, 0)
        + shared_base
    )
    da = shared_base + th // 64 * 1024 + ((th // 64 % 2) << 18)
    db = shared_base + 8192 + th // 64 * 1024 + ((th // 64 % 4) << 16)

    task = tl.program_id(0).to(tl.int64)
    total_tasks = tl.cdiv(num_tokens, 256).to(tl.int64) * (CHANNELS // 256)
    while task < total_tasks:
        row = (task // (CHANNELS // 256) * 256).to(tl.int32)
        col = (task % (CHANNELS // 256) * 256).to(tl.int32)
        ap = (w_ptr + col).to(tl.uint64)
        bp = (x_ptr + row.to(tl.int64) * HIDDEN).to(tl.uint64)
        base_args = (
            ap.to(tl.uint32),
            (ap >> 32).to(tl.uint32),
            bp.to(tl.uint32),
            (bp >> 32).to(tl.uint32),
            off_a,
            off_b,
            ra,
            rb,
            ra_last,
            da,
            db,
            tl.full((512,), 0, tl.int32) + tl.minimum(num_tokens - row, 256) * KF,
            rb_sec,
        )
        if FUSED_CACHE:
            mp = (row_map_ptr + row.to(tl.int64) * 2).to(tl.uint64)
            cp = out_or_cache_ptr.to(tl.uint64)
            ep = ape_ptr.to(tl.uint64)
            args = base_args + (
                mp.to(tl.uint32),
                (mp >> 32).to(tl.uint32),
                (wn * 64 + lane // 16) * ROW_BYTES,
                num_tokens - row - wn * 64 - lane // 16,
                bm * KF,
                cp.to(tl.uint32),
                (cp >> 32).to(tl.uint32),
                ep.to(tl.uint32),
                (ep >> 32).to(tl.uint32),
                (col + wm * 128 + lane % 16 * 2) * 4,
            )
        else:
            yp = (out_or_cache_ptr + row.to(tl.int64) * CHANNELS + col).to(tl.uint64)
            args = base_args + (
                yp.to(tl.uint32),
                (yp >> 32).to(tl.uint32),
                ((wn * 64 + lane // 16) * CHANNELS + wm * 128 + lane % 16 * 2) * 4,
                num_tokens - row - wn * 64 - lane // 16,
                bm * KF,
            )
        tl.inline_asm_elementwise(
            ASM,
            constraints=CONSTRAINTS,
            args=args,
            dtype=(tl.float32,) * 128,
            is_pure=False,
            pack=1,
        )
        task += tl.num_programs(0)


def _launch_direct_projection(
    x_2d: torch.Tensor,
    w_packed: torch.Tensor,
    target: torch.Tensor,
    ape: torch.Tensor,
    row_map: torch.Tensor,
    num_tokens: int,
    channels: int,
    hidden: int,
    fused_cache: bool,
    version: str,
    props: Any,
) -> None:
    """Compile once per structural (dtype, hidden, channels, mode, version) and run."""
    dtype_tag = "f16" if x_2d.dtype == torch.float16 else "bf16"
    cus = int(props.multi_processor_count)
    stagger = (
        True
        if fused_cache
        else (ceil_div(num_tokens, 256) * ceil_div(channels, 256) <= 4 * cus)
    )
    mode = "fused64" if fused_cache else "fp32"
    row_bytes = 16 if fused_cache else 0
    asm, cons = _build_direct_assembly(hidden, channels, dtype_tag, stagger, mode)

    alloc, local_ptr = None, None
    if version == "v1":
        from triton.experimental.tle.language import gpu

        alloc, local_ptr = gpu.alloc, gpu.local_ptr

    dev_idx = int(x_2d.device.index or 0)
    cache_key = (
        dev_idx,
        dtype_tag,
        target.dtype,
        ape.dtype,
        row_map.dtype,
        hidden,
        channels,
        stagger,
        fused_cache,
        version,
    )
    compiled = _DIRECT_COMPILED_CACHE.get(cache_key)
    if compiled is None:
        compiled = _fused_direct_projection_kernel.warmup(
            x_2d,
            w_packed,
            target,
            ape,
            row_map,
            num_tokens,
            CHANNELS=channels,
            HIDDEN=hidden,
            ROW_BYTES=row_bytes,
            ASM=asm,
            CONSTRAINTS=cons,
            FUSED_CACHE=fused_cache,
            ALLOC=alloc,
            LOCAL_PTR=local_ptr,
            num_warps=8,
            num_stages=1,
            grid=(4 * cus, 1, 1),
        )
        if getattr(compiled, "n_spills", 0) or getattr(compiled, "n_regs", 0) > 256:
            raise RuntimeError(
                f"direct-to-LDS kernel exceeded register budget: "
                f"regs={getattr(compiled, 'n_regs', '?')}, spills={getattr(compiled, 'n_spills', '?')}"
            )
        _DIRECT_COMPILED_CACHE[cache_key] = compiled

    grid_x = 4 * cus
    all_args = (
        x_2d,
        w_packed,
        target,
        ape,
        row_map,
        num_tokens,
        channels,
        hidden,
        row_bytes,
        asm,
        cons,
        fused_cache,
        alloc,
        local_ptr,
    )
    if version == "v0":
        # v0 allocates 64 KiB dynamic LDS via the compiled runner metadata.
        compiled._init_handles()
        stream = triton.runtime.driver.active.get_current_stream(dev_idx)
        compiled.run(
            grid_x,
            1,
            1,
            stream,
            compiled.function,
            (8, 1, 65536),
            None,
            triton.knobs.runtime.launch_enter_hook,
            triton.knobs.runtime.launch_exit_hook,
            *all_args,
        )
    else:
        compiled[(grid_x, 1, 1)](*all_args)


# =============================================================================
# 4. Hygon-optimized compress + RMSNorm + GPT-J RoPE + paged kv_cache store
# =============================================================================


@triton.jit(
    do_not_specialize=[
        "state_cache_ptr",
        "k_cache_ptr",
        "num_actual",
        "state_stride0",
        "state_stride1",
        "block_table_stride0",
        "block_size",
        "state_width",
        "rms_norm_eps",
        "cos_sin_stride0",
        "k_cache_stride0",
        "k_cache_stride1",
        "kv_cache_block_size",
    ]
)
def _compress_norm_rope_store_hygon_kernel(
    state_cache_ptr,
    state_stride0,
    state_stride1,
    token_to_req_ptr,
    positions_ptr,
    slot_mapping_ptr,
    block_table_ptr,
    block_table_stride0,
    block_size,
    state_width,
    rms_norm_weight_ptr,
    rms_norm_eps,
    cos_sin_cache_ptr,
    cos_sin_stride0,
    k_cache_ptr,
    k_cache_stride0,
    k_cache_stride1,
    kv_slot_mapping_ptr,
    kv_cache_block_size,
    num_actual,
    HEAD_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    OVERLAP: tl.constexpr,
    ROPE_HEAD_DIM: tl.constexpr,
    OUTPUT_MODE: tl.constexpr,
    QUANT_BLOCK: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    SCALE_DIM: tl.constexpr,
    TOKEN_GROUP: tl.constexpr,
):
    """Boundary-coalesced compress + RMSNorm + GPT-J RoPE + paged kv_cache store."""
    base_tok = tl.program_id(0) * TOKEN_GROUP
    WINDOW: tl.constexpr = (1 + OVERLAP) * COMPRESS_RATIO
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_SIZE

    if TOKEN_GROUP >= 64:
        # One coalesced 64-lane wavefront load skips empty chunks in a few cycles.
        offs_tg = base_tok + tl.arange(0, TOKEN_GROUP)
        in_range = offs_tg < num_actual
        slots_tg = tl.load(slot_mapping_ptr + offs_tg, mask=in_range, other=-1)
        pos_tg = tl.load(positions_ptr + offs_tg, mask=in_range, other=0).to(tl.int64)
        is_bnd = in_range & (slots_tg >= 0) & ((pos_tg + 1) % COMPRESS_RATIO == 0)
        bnd_count = tl.sum(is_bnd.to(tl.int32), axis=0)
        if bnd_count == 0:
            return

    for local_step in range(TOKEN_GROUP):
        tok_idx = base_tok + local_step
        if tok_idx < num_actual:
            slot_id = tl.load(slot_mapping_ptr + tok_idx)
            if slot_id >= 0:
                position = tl.load(positions_ptr + tok_idx).to(tl.int64)
                if (position + 1) % COMPRESS_RATIO == 0:
                    kv_slot_idx = tl.load(kv_slot_mapping_ptr + tok_idx).to(tl.int64)
                    if kv_slot_idx >= 0:
                        req_idx = tl.load(token_to_req_ptr + tok_idx).to(tl.int64)
                        start_pos = position - WINDOW + 1

                        if WINDOW <= 8:
                            # Single-pass vectorized softmax for small windows (half the HBM reads)
                            WINDOW_P2: tl.constexpr = (
                                1
                                if WINDOW <= 1
                                else (2 if WINDOW <= 2 else (4 if WINDOW <= 4 else 8))
                            )
                            offs_w = tl.arange(0, WINDOW_P2)
                            pos_vec = start_pos + offs_w
                            valid_pos = (pos_vec >= 0) & (offs_w < WINDOW)
                            safe_pos = tl.maximum(pos_vec, 0)
                            blk_nums = tl.load(
                                block_table_ptr
                                + req_idx * block_table_stride0
                                + safe_pos // block_size,
                                mask=valid_pos,
                                other=0,
                            ).to(tl.int64)
                            head_off = (
                                (offs_w >= COMPRESS_RATIO).to(tl.int64) * HEAD_SIZE
                                if OVERLAP
                                else tl.zeros((WINDOW_P2,), dtype=tl.int64)
                            )
                            row_base = (
                                state_cache_ptr
                                + blk_nums * state_stride0
                                + (safe_pos % block_size) * state_stride1
                                + head_off
                            )
                            load_mask = valid_pos[:, None] & mask_d[None, :]
                            sc_vals = tl.load(
                                row_base[:, None] + state_width + offs_d[None, :],
                                mask=load_mask,
                                other=_NEG_INF,
                            ).to(tl.float32)
                            kv_vals = tl.load(
                                row_base[:, None] + offs_d[None, :],
                                mask=load_mask,
                                other=0.0,
                            ).to(tl.float32)
                            max_score = tl.max(sc_vals, axis=0)
                            weights = tl.where(
                                load_mask, tl.exp(sc_vals - max_score[None, :]), 0.0
                            )
                            denom = tl.sum(weights, axis=0)
                            w_sum = tl.sum(weights * kv_vals, axis=0)
                            compressed_vals = tl.where(denom > 0.0, w_sum / denom, 0.0)
                        else:
                            # Zero-spill blocked online softmax for C128 (window=128)
                            STEP: tl.constexpr = 16 if BLOCK_D <= 128 else 8
                            running_max = tl.full(
                                (BLOCK_D,), _NEG_INF, dtype=tl.float32
                            )
                            running_sum = tl.zeros((BLOCK_D,), dtype=tl.float32)
                            running_kv = tl.zeros((BLOCK_D,), dtype=tl.float32)
                            offs_step = tl.arange(0, STEP)
                            for base_g in range(0, WINDOW, STEP):
                                offs_g = base_g + offs_step
                                pos_vec = start_pos + offs_g
                                valid_pos = (pos_vec >= 0) & (offs_g < WINDOW)
                                safe_pos = tl.maximum(pos_vec, 0)
                                blk_nums = tl.load(
                                    block_table_ptr
                                    + req_idx * block_table_stride0
                                    + safe_pos // block_size,
                                    mask=valid_pos,
                                    other=0,
                                ).to(tl.int64)
                                head_off = (
                                    (offs_g >= COMPRESS_RATIO).to(tl.int64) * HEAD_SIZE
                                    if OVERLAP
                                    else tl.zeros((STEP,), dtype=tl.int64)
                                )
                                row_base = (
                                    state_cache_ptr
                                    + blk_nums * state_stride0
                                    + (safe_pos % block_size) * state_stride1
                                    + head_off
                                )
                                load_mask = valid_pos[:, None] & mask_d[None, :]
                                sc_vals = tl.load(
                                    row_base[:, None] + state_width + offs_d[None, :],
                                    mask=load_mask,
                                    other=_NEG_INF,
                                ).to(tl.float32)
                                kv_vals = tl.load(
                                    row_base[:, None] + offs_d[None, :],
                                    mask=load_mask,
                                    other=0.0,
                                ).to(tl.float32)
                                new_max = tl.maximum(
                                    running_max, tl.max(sc_vals, axis=0)
                                )
                                rescale = tl.where(
                                    running_sum > 0.0,
                                    tl.exp(running_max - new_max),
                                    0.0,
                                )
                                weights = tl.where(
                                    load_mask, tl.exp(sc_vals - new_max[None, :]), 0.0
                                )
                                running_sum = running_sum * rescale + tl.sum(
                                    weights, axis=0
                                )
                                running_kv = running_kv * rescale + tl.sum(
                                    weights * kv_vals, axis=0
                                )
                                running_max = new_max
                            compressed_vals = tl.where(
                                running_sum > 0.0, running_kv / running_sum, 0.0
                            )

                        _store_compressed_kv_row(
                            compressed_vals,
                            position,
                            kv_slot_idx,
                            rms_norm_weight_ptr,
                            rms_norm_eps,
                            cos_sin_cache_ptr,
                            cos_sin_stride0,
                            k_cache_ptr,
                            k_cache_stride0,
                            k_cache_stride1,
                            kv_cache_block_size,
                            HEAD_SIZE,
                            BLOCK_D,
                            ROPE_HEAD_DIM,
                            COMPRESS_RATIO,
                            OUTPUT_MODE,
                            QUANT_BLOCK,
                            TOKEN_STRIDE,
                            SCALE_DIM,
                        )


# =============================================================================
# 5. Public Hygon v0/v1 entry points (100% aligned with vLLM-DAS)
# =============================================================================


def _prepare_direct_weight(
    w_2d: torch.Tensor,
    is_nn: bool,
    hidden: int,
    channels: int,
    props: Any,
) -> torch.Tensor:
    """Return [HIDDEN, CHANNELS] contiguous weight (zero-copy when already NN)."""
    if is_nn and w_2d.is_contiguous():
        return w_2d
    packed = torch.empty((hidden, channels), dtype=w_2d.dtype, device=w_2d.device)
    tile = _weight_pack_tile(hidden, channels, w_2d.element_size(), props)
    stride_w0 = int(w_2d.stride(1) if is_nn else w_2d.stride(0))
    stride_w1 = int(w_2d.stride(0) if is_nn else w_2d.stride(1))
    grid = (ceil_div(hidden, tile), ceil_div(channels, tile))
    _pack_fused_weight_kernel[grid](
        w_2d,
        packed,
        stride_w0,
        stride_w1,
        HIDDEN=hidden,
        CHANNELS=channels,
        BLOCK_H=tile,
        BLOCK_N=tile,
        num_warps=4,
    )
    return packed


def hcu_linear_bf16_fp32(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    allow_nn: bool = False,
) -> torch.Tensor:
    """Hygon v0/v1 BF16/FP16 -> FP32 projection matching torch.ops.vllm.hcu_linear_bf16_fp32."""
    version = deepseek_v4_compressor_version(default="v0")
    x_2d, w_2d, is_nn = validate_linear_inputs(hidden_states, weight, allow_nn=allow_nn)
    num_tokens, hidden_size = int(x_2d.shape[0]), int(x_2d.shape[1])
    out_dim = int(w_2d.shape[1] if is_nn else w_2d.shape[0])
    out = torch.empty((num_tokens, out_dim), dtype=torch.float32, device=x_2d.device)
    if num_tokens == 0:
        return out.reshape(*hidden_states.shape[:-1], out_dim)

    props = _get_device_props(x_2d.device)
    if _direct_eligible(num_tokens, hidden_size, out_dim, x_2d.dtype, props):
        w_packed = _prepare_direct_weight(w_2d, is_nn, hidden_size, out_dim, props)
        _launch_direct_projection(
            x_2d,
            w_packed,
            out,
            x_2d,
            x_2d,
            num_tokens,
            out_dim,
            hidden_size,
            False,
            version,
            props,
        )
        return out.reshape(*hidden_states.shape[:-1], out_dim)

    cus = int(props.multi_processor_count)
    splits = _split_k_count(num_tokens, hidden_size, out_dim, cus)
    stride_w0 = int(w_2d.stride(1) if is_nn else w_2d.stride(0))
    stride_w1 = int(w_2d.stride(0) if is_nn else w_2d.stride(1))

    if splits > 1:
        block_m = 16 if num_tokens <= 16 else 32
        block_n = 64
        block_k = 64
        chunk_k = ceil_div(hidden_size, splits)
        chunk_k = ceil_div(chunk_k, block_k) * block_k
        partials = torch.empty(
            (splits, num_tokens, out_dim), dtype=torch.float32, device=x_2d.device
        )
        grid = (ceil_div(num_tokens, block_m), ceil_div(out_dim, block_n), splits)
        _split_linear_kernel[grid](
            x_2d,
            w_2d,
            partials,
            num_tokens,
            int(x_2d.stride(0)),
            stride_w0,
            stride_w1,
            out_dim,
            num_tokens * out_dim,
            HIDDEN=hidden_size,
            OUT_DIM=out_dim,
            SPLITS=splits,
            CHUNK_K=chunk_k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
        block_t = 1 if num_tokens <= 16 else 4
        red_n = 128 if out_dim >= 128 else next_pow2(out_dim)
        _split_linear_reduce_kernel[
            (ceil_div(num_tokens, block_t), ceil_div(out_dim, red_n))
        ](
            partials,
            out,
            num_tokens,
            num_tokens * out_dim,
            out_dim,
            OUT_DIM=out_dim,
            SPLITS=splits,
            BLOCK_T=block_t,
            BLOCK_N=red_n,
            num_warps=4,
        )
    else:
        block_m = 64
        block_n = 64
        block_k = 64
        grid = (ceil_div(num_tokens, block_m), ceil_div(out_dim, block_n), 1)
        _split_linear_kernel[grid](
            x_2d,
            w_2d,
            out,
            num_tokens,
            int(x_2d.stride(0)),
            stride_w0,
            stride_w1,
            out_dim,
            0,
            HIDDEN=hidden_size,
            OUT_DIM=out_dim,
            SPLITS=1,
            CHUNK_K=hidden_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
    return out.reshape(*hidden_states.shape[:-1], out_dim)


def save_partial_states(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    positions: torch.Tensor,
    state_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    state_width: int,
    compress_ratio: int,
    pdl_kwargs: dict | None = None,
) -> None:
    """Hygon-optimized save_partial_states matching vLLM-DAS signature."""
    del pdl_kwargs
    deepseek_v4_compressor_version(default="v0")
    num_actual, head_size = validate_save_partial_states_inputs(
        kv,
        score,
        ape,
        positions,
        state_cache,
        slot_mapping,
        block_size,
        state_width,
        compress_ratio,
    )
    if num_actual == 0:
        return
    block_t = 1
    block_d = min(1024, next_pow2(head_size))
    grid = (ceil_div(num_actual, block_t), ceil_div(head_size, block_d))
    _save_partial_states_hygon_kernel[grid](
        kv,
        int(kv.stride(0)),
        score,
        int(score.stride(0)),
        ape,
        int(ape.stride(0)),
        positions,
        state_cache,
        int(state_cache.stride(0)),
        int(state_cache.stride(1)),
        slot_mapping,
        num_actual,
        int(block_size),
        int(state_width),
        int(compress_ratio),
        HEAD_SIZE=head_size,
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        num_warps=4,
    )


def _pick_token_group(num_actual: int, compress_ratio: int) -> int:
    if num_actual < 256:
        return 1
    if compress_ratio >= 64:
        return 64
    if compress_ratio >= 4:
        return 4
    return 1


def _launch_compress_norm_rope_store(
    *,
    state_cache: torch.Tensor,
    num_actual: int,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    state_width: int,
    cos_sin_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    output_mode: int,
    head_dim: int,
    rope_head_dim: int,
    compress_ratio: int,
    overlap: bool,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    quant_block: int,
    token_stride: int,
    scale_dim: int,
) -> None:
    """Launch boundary-coalesced single-stage compress + RMSNorm + RoPE + store."""
    if num_actual == 0:
        return
    block_d = next_pow2(int(head_dim))
    token_group = _pick_token_group(int(num_actual), int(compress_ratio))
    num_warps = 4 if (head_dim >= 256 or compress_ratio >= 64) else 1
    _compress_norm_rope_store_hygon_kernel[(ceil_div(int(num_actual), token_group),)](
        state_cache,
        int(state_cache.stride(0)),
        int(state_cache.stride(1)),
        token_to_req_indices,
        positions,
        slot_mapping,
        block_table,
        int(block_table.stride(0)),
        int(block_size),
        int(state_width),
        rms_norm_weight,
        float(rms_norm_eps),
        cos_sin_cache,
        int(cos_sin_cache.stride(0)),
        kv_cache,
        int(kv_cache.stride(0)),
        int(kv_cache.stride(1)),
        kv_slot_mapping,
        int(kv_cache.shape[1]),
        int(num_actual),
        HEAD_SIZE=int(head_dim),
        BLOCK_D=block_d,
        COMPRESS_RATIO=int(compress_ratio),
        OVERLAP=int(bool(overlap)),
        ROPE_HEAD_DIM=int(rope_head_dim),
        OUTPUT_MODE=output_mode,
        QUANT_BLOCK=int(quant_block),
        TOKEN_STRIDE=int(token_stride),
        SCALE_DIM=int(scale_dim),
        TOKEN_GROUP=token_group,
        num_warps=num_warps,
    )


def compress_norm_rope_store_triton(
    state_cache: torch.Tensor,
    num_actual: int,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    state_width: int,
    cos_sin_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    k_cache_metadata: Any,
    pdl_kwargs: dict | None,
    head_dim: int,
    rope_head_dim: int,
    compress_ratio: int,
    overlap: bool,
    use_fp4_cache: bool,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    quant_block: int,
    token_stride: int,
    scale_dim: int,
) -> None:
    """Hygon-optimized compress_norm_rope_store_triton matching vLLM-DAS signature."""
    del pdl_kwargs
    deepseek_v4_compressor_version(default="v0")
    kv_slot_mapping, output_mode = validate_compress_store_inputs(
        state_cache,
        num_actual,
        token_to_req_indices,
        positions,
        slot_mapping,
        block_table,
        block_size,
        state_width,
        cos_sin_cache,
        kv_cache,
        k_cache_metadata,
        head_dim,
        rope_head_dim,
        compress_ratio,
        overlap,
        use_fp4_cache,
        rms_norm_weight,
        rms_norm_eps,
        quant_block,
        token_stride,
        scale_dim,
    )
    _launch_compress_norm_rope_store(
        state_cache=state_cache,
        num_actual=int(num_actual),
        token_to_req_indices=token_to_req_indices,
        positions=positions,
        slot_mapping=slot_mapping,
        block_table=block_table,
        block_size=block_size,
        state_width=state_width,
        cos_sin_cache=cos_sin_cache,
        kv_cache=kv_cache,
        kv_slot_mapping=kv_slot_mapping,
        output_mode=output_mode,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        compress_ratio=compress_ratio,
        overlap=overlap,
        rms_norm_weight=rms_norm_weight,
        rms_norm_eps=rms_norm_eps,
        quant_block=quant_block,
        token_stride=token_stride,
        scale_dim=scale_dim,
    )


def compress_norm_rope_store_two_stage_triton(
    state_cache: torch.Tensor,
    num_actual: int,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    state_width: int,
    cos_sin_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    k_cache_metadata: Any,
    pdl_kwargs: dict | None,
    head_dim: int,
    rope_head_dim: int,
    compress_ratio: int,
    overlap: bool,
    use_fp4_cache: bool,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    quant_block: int,
    token_stride: int,
    scale_dim: int,
    num_decode_tokens: int,
    compress_scratch: torch.Tensor | None,
) -> None:
    """Hygon-optimized two-stage C128 entry matching vLLM-DAS signature."""
    del pdl_kwargs, num_decode_tokens, compress_scratch
    deepseek_v4_compressor_version(default="v0")
    kv_slot_mapping, output_mode = validate_compress_store_inputs(
        state_cache,
        num_actual,
        token_to_req_indices,
        positions,
        slot_mapping,
        block_table,
        block_size,
        state_width,
        cos_sin_cache,
        kv_cache,
        k_cache_metadata,
        head_dim,
        rope_head_dim,
        compress_ratio,
        overlap,
        use_fp4_cache,
        rms_norm_weight,
        rms_norm_eps,
        quant_block,
        token_stride,
        scale_dim,
    )
    _launch_compress_norm_rope_store(
        state_cache=state_cache,
        num_actual=int(num_actual),
        token_to_req_indices=token_to_req_indices,
        positions=positions,
        slot_mapping=slot_mapping,
        block_table=block_table,
        block_size=block_size,
        state_width=state_width,
        cos_sin_cache=cos_sin_cache,
        kv_cache=kv_cache,
        kv_slot_mapping=kv_slot_mapping,
        output_mode=output_mode,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        compress_ratio=compress_ratio,
        overlap=overlap,
        rms_norm_weight=rms_norm_weight,
        rms_norm_eps=rms_norm_eps,
        quant_block=quant_block,
        token_stride=token_stride,
        scale_dim=scale_dim,
    )


def compress_norm_rope_store_bf16(
    *,
    state_cache: torch.Tensor,
    num_actual: int,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    state_width: int,
    cos_sin_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    k_cache_metadata: Any,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    head_dim: int,
    rope_head_dim: int,
    compress_ratio: int,
    overlap: bool,
    **_: object,
) -> None:
    """Hygon-optimized Plain-BF16 store matching vllm_hcu compress_norm_rope_store_bf16."""
    if kv_cache.dtype != torch.bfloat16 or kv_cache.ndim != 3:
        raise TypeError(
            "DeepSeek V4 BF16 compressor requires "
            "[blocks, block_size, head_dim] BF16 cache storage"
        )
    compress_norm_rope_store_triton(
        state_cache=state_cache,
        num_actual=num_actual,
        token_to_req_indices=token_to_req_indices,
        positions=positions,
        slot_mapping=slot_mapping,
        block_table=block_table,
        block_size=block_size,
        state_width=state_width,
        cos_sin_cache=cos_sin_cache,
        kv_cache=kv_cache,
        k_cache_metadata=k_cache_metadata,
        pdl_kwargs=None,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        compress_ratio=compress_ratio,
        overlap=overlap,
        use_fp4_cache=False,
        rms_norm_weight=rms_norm_weight,
        rms_norm_eps=rms_norm_eps,
        quant_block=head_dim,
        token_stride=head_dim,
        scale_dim=0,
    )


def deepseek_v4_compressor(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    ape: torch.Tensor,
    positions: torch.Tensor,
    state_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    state_width: int,
    cos_sin_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    k_cache_metadata: Any,
    head_dim: int,
    rope_head_dim: int,
    compress_ratio: int,
    overlap: bool,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    use_fp4_cache: bool = False,
    quant_block: int = 64,
    token_stride: int = 576,
    scale_dim: int = 8,
    num_actual: int | None = None,
    pdl_kwargs: dict | None = None,
) -> None:
    """End-to-end fused Hygon DeepSeek-V4 compressor aligned with vLLM-DAS."""
    version = deepseek_v4_compressor_version(default="v0")
    actual_tokens = (
        int(slot_mapping.shape[0]) if num_actual is None else int(num_actual)
    )
    kv_slot_mapping, output_mode = validate_compress_store_inputs(
        state_cache,
        actual_tokens,
        token_to_req_indices,
        positions,
        slot_mapping,
        block_table,
        block_size,
        state_width,
        cos_sin_cache,
        kv_cache,
        k_cache_metadata,
        head_dim,
        rope_head_dim,
        compress_ratio,
        overlap,
        use_fp4_cache,
        rms_norm_weight,
        rms_norm_eps,
        quant_block,
        token_stride,
        scale_dim,
    )
    if actual_tokens == 0:
        return

    x_2d, w_2d, is_nn = validate_linear_inputs(hidden_states, weight, allow_nn=True)
    if x_2d.shape[0] < actual_tokens:
        raise ValueError(
            f"hidden_states rows ({x_2d.shape[0]}) < num_actual ({actual_tokens})"
        )
    if positions.shape[0] < actual_tokens or slot_mapping.shape[0] < actual_tokens:
        raise ValueError(
            "positions and slot_mapping must have at least num_actual rows"
        )

    hidden_size = int(x_2d.shape[1])
    proj_dim = (1 + int(bool(overlap))) * int(head_dim)
    channels = 2 * proj_dim
    out_dim = int(w_2d.shape[1] if is_nn else w_2d.shape[0])
    if out_dim != channels:
        raise ValueError(
            f"weight output dim {out_dim} != 2 * coff * head_dim ({channels})"
        )
    if ape.ndim != 2 or ape.dtype != torch.float32 or ape.device != x_2d.device:
        raise TypeError(
            "ape must be a 2D FP32 tensor on the same device as hidden_states"
        )
    if ape.shape[0] < compress_ratio or ape.shape[1] < proj_dim or ape.stride(-1) != 1:
        raise ValueError(
            f"ape shape {tuple(ape.shape)} incompatible with "
            f"compress_ratio={compress_ratio}, proj_dim={proj_dim}"
        )

    x_act = x_2d[:actual_tokens]
    props = _get_device_props(x_2d.device)
    cus = int(props.multi_processor_count)

    # Path A: Large Prefill on gfx936 — direct-to-LDS GEMM + 64-bit fused paged state_cache write
    if (
        _direct_eligible(actual_tokens, hidden_size, channels, x_act.dtype, props)
        and state_width == proj_dim
        and state_cache.stride(-1) == 1
        and ape.is_contiguous()
        and ape.shape[1] == proj_dim
    ):
        w_packed = _prepare_direct_weight(w_2d, is_nn, hidden_size, channels, props)
        row_map = torch.empty(
            (actual_tokens, 2), dtype=torch.int64, device=x_act.device
        )
        _row_map_from_slots_kernel[(ceil_div(actual_tokens, 256),)](
            slot_mapping,
            positions,
            row_map,
            actual_tokens,
            int(block_size),
            int(state_cache.stride(0)),
            int(state_cache.stride(1)),
            int(ape.stride(0)),
            int(compress_ratio),
            BLOCK=256,
            num_warps=4,
        )
        _launch_direct_projection(
            x_act,
            w_packed,
            state_cache,
            ape,
            row_map,
            actual_tokens,
            channels,
            hidden_size,
            True,
            version,
            props,
        )
    else:
        splits = _split_k_count(actual_tokens, hidden_size, channels, cus)
        if splits > 1:
            # Path B: Short Decode — Split-K projection + fused reduce/APE/state_cache write
            block_m = 16 if actual_tokens <= 16 else 32
            block_n = 64
            block_k = 64
            chunk_k = ceil_div(ceil_div(hidden_size, splits), block_k) * block_k
            partials = torch.empty(
                (splits, actual_tokens, channels),
                dtype=torch.float32,
                device=x_act.device,
            )
            stride_w0 = int(w_2d.stride(1) if is_nn else w_2d.stride(0))
            stride_w1 = int(w_2d.stride(0) if is_nn else w_2d.stride(1))
            _split_linear_kernel[
                (ceil_div(actual_tokens, block_m), ceil_div(channels, block_n), splits)
            ](
                x_act,
                w_2d,
                partials,
                actual_tokens,
                int(x_act.stride(0)),
                stride_w0,
                stride_w1,
                channels,
                actual_tokens * channels,
                HIDDEN=hidden_size,
                OUT_DIM=channels,
                SPLITS=splits,
                CHUNK_K=chunk_k,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
            )
            red_t = 1 if actual_tokens <= 16 else 4
            red_d = 128 if proj_dim >= 128 else next_pow2(proj_dim)
            _split_reduce_save_states_kernel[
                (ceil_div(actual_tokens, red_t), ceil_div(proj_dim, red_d), 2)
            ](
                partials,
                ape,
                positions,
                state_cache,
                slot_mapping,
                actual_tokens,
                actual_tokens * channels,
                channels,
                int(ape.stride(0)),
                int(state_cache.stride(0)),
                int(state_cache.stride(1)),
                int(block_size),
                int(state_width),
                int(compress_ratio),
                PROJ_DIM=proj_dim,
                SPLITS=splits,
                BLOCK_T=red_t,
                BLOCK_D=red_d,
                num_warps=4,
            )
        else:
            # Path C: General fallback
            kv_score = hcu_linear_bf16_fp32(x_act, w_2d, allow_nn=True)
            kv_part, score_part = kv_score.split([proj_dim, proj_dim], dim=-1)
            save_partial_states(
                kv=kv_part,
                score=score_part,
                ape=ape,
                positions=positions,
                state_cache=state_cache,
                slot_mapping=slot_mapping[:actual_tokens],
                block_size=block_size,
                state_width=state_width,
                compress_ratio=compress_ratio,
                pdl_kwargs=pdl_kwargs,
            )

    _launch_compress_norm_rope_store(
        state_cache=state_cache,
        num_actual=actual_tokens,
        token_to_req_indices=token_to_req_indices,
        positions=positions,
        slot_mapping=slot_mapping,
        block_table=block_table,
        block_size=block_size,
        state_width=state_width,
        cos_sin_cache=cos_sin_cache,
        kv_cache=kv_cache,
        kv_slot_mapping=kv_slot_mapping,
        output_mode=output_mode,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        compress_ratio=compress_ratio,
        overlap=overlap,
        rms_norm_weight=rms_norm_weight,
        rms_norm_eps=rms_norm_eps,
        quant_block=quant_block,
        token_stride=token_stride,
        scale_dim=scale_dim,
    )


__all__ = [
    "compress_norm_rope_store_bf16",
    "compress_norm_rope_store_triton",
    "compress_norm_rope_store_two_stage_triton",
    "deepseek_v4_compressor",
    "hcu_linear_bf16_fp32",
    "save_partial_states",
]
