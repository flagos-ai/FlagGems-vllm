# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
"""DeepSeek V4 BF16 to UE8M0-scaled E4M3 paged K-cache insertion.

The NVIDIA path uses native scheduling for small batches and tiled group
reductions for larger non-aliasing batches. The compatibility kernel is adapted
from vLLM v0.32.0 cache_utils.py and retains native ordering for aliasing inputs.
Valid slots must be unique and in bounds. Larger non-aliasing eager calls are
autotuned; small batches, aliasing and Graph capture use single launches.
"""

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.fp8_storage import encode_e4m3fn
from flaggems_vllm.utils import libentry, libtuner

# Older vendor compilers may not expose Triton's CUDA target helpers.
_CHECK_CUDA_FP8 = tl.constexpr(
    runtime.device.vendor_name == "nvidia" and hasattr(tl, "target_info")
)


@triton.jit
def _cache_bytes(scaled, fp8_max: tl.constexpr):
    if _CHECK_CUDA_FP8 and not tl.target_info.cuda_capability_geq(8, 9):
        # SM80 clamp maps NaN (including inf / inf) to -448. Match the
        # native NVIDIA writer's +448 before the saturating software conversion.
        scaled = tl.where(scaled != scaled, fp8_max, scaled)
        return encode_e4m3fn(scaled)
    else:
        value = tl.clamp(scaled, -fp8_max, fp8_max)
        return value.to(tl.float8e4nv).to(tl.uint8, bitcast=True)


@triton.jit
def quantize_and_insert_k_kernel(
    # Input tensors
    k_ptr,  # [num_tokens, 512] bf16
    slot_mapping_ptr,  # [num_tokens] int64
    # Output tensor
    k_cache_ptr,  # [num_blocks, block_bytes] as uint8 (flattened view)
    # Dimensions
    num_tokens,
    input_dim: tl.constexpr,  # 512
    fp8_dim: tl.constexpr,  # 448
    bf16_dim: tl.constexpr,  # 64
    scale_dim: tl.constexpr,  # 8
    quant_block: tl.constexpr,  # 64 (quantization block size)
    cache_block_size: tl.constexpr,  # 64 (paged cache block size)
    token_data_size: tl.constexpr,  # 576 bytes per token data
    block_stride: tl.constexpr,  # total bytes per block (padded)
    fp8_max: tl.constexpr,
    n_quant_blocks: tl.constexpr,  # 8 (7 real + 1 padding)
    use_fnuz: tl.constexpr = False,
):
    """Quantize K tensor and insert into paged K cache.

    K Cache block layout (block_size=64 tokens):
    - [0, 64*576): Token data, each token has 448 fp8 + 128 bf16
    - [64*576, 64*576 + 64*8): Scales, each token has 8 uint8 scales
    - [64*576 + 64*8, block_stride): Padding

    One program per token.

    ``use_fnuz=True`` selects FNUZ (``tl.float8e4b8``); default OCP
    (``tl.float8e4nv``) matches every production caller.
    """
    pid = tl.program_id(0)

    if pid >= num_tokens:
        return

    # Get slot mapping
    slot_idx = tl.load(slot_mapping_ptr + pid)
    if slot_idx == -1:
        return

    block_idx = slot_idx // cache_block_size
    pos_in_block = slot_idx % cache_block_size

    # Input pointer for this token
    input_row_ptr = k_ptr + pid * input_dim

    # int64: block_idx * block_stride can exceed 2^31 with many KV-cache blocks
    # (e.g. >= 57K at block_stride ~37K). Matches gather path below.
    cache_block_ptr = k_cache_ptr + block_idx.to(tl.int64) * block_stride

    # Token data pointer: token data is stored contiguously at start of block
    # Each token's data is at offset pos_in_block * token_data_size
    token_data_ptr = cache_block_ptr + pos_in_block * token_data_size

    # Scale pointer: scales are stored after ALL token data in the block
    # Scale for this token is at offset (64 * 576) + pos_in_block * 8
    token_scale_ptr = (
        cache_block_ptr + cache_block_size * token_data_size + pos_in_block * scale_dim
    )

    # Token data layout: [0:448] fp8, [448:576] bf16
    token_fp8_ptr = token_data_ptr
    token_bf16_ptr = token_data_ptr + fp8_dim

    # ========== Quantize and store FP8 portion (first 448 elements) ==========
    # Using UE8M0 quantization strategy (scale is power of 2, stored as uint8 exponent)
    for qblock_idx in tl.static_range(n_quant_blocks):
        qblock_start = qblock_idx * quant_block

        if qblock_start < fp8_dim:
            offsets = qblock_start + tl.arange(0, quant_block)
            mask = offsets < fp8_dim

            # Load bf16 input
            x = tl.load(input_row_ptr + offsets, mask=mask, other=0.0)

            # Compute absmax scale (same as CUDA kernel)
            abs_x = tl.abs(x)
            block_max = tl.max(abs_x, axis=0)
            block_max = tl.maximum(block_max, 1e-4)  # Match CUDA: fmaxf(amax, 1e-4)

            # UE8M0: Round scale UP to next power of 2
            # scale = 2^ceil(log2(block_max / fp8_max))
            raw_scale = block_max / fp8_max
            log_scale = tl.log2(raw_scale)
            exponent = tl.ceil(log_scale)  # Round UP to next integer exponent
            scale = tl.exp2(exponent)  # scale = 2^exponent (power of 2)

            # Quantize to fp8: fp8_value = bf16_value / scale
            x_scaled = x / scale

            # Convert to fp8 (FNUZ on gfx942, OCP elsewhere), then bitcast to uint8.
            if use_fnuz:
                x_clamped = tl.clamp(x_scaled, -fp8_max, fp8_max)
                x_uint8 = x_clamped.to(tl.float8e4b8).to(tl.uint8, bitcast=True)
            else:
                x_uint8 = _cache_bytes(x_scaled, fp8_max)

            # Store as uint8 (1 byte each)
            tl.store(token_fp8_ptr + offsets, x_uint8, mask=mask)

            # UE8M0 scale encoding: stored_value = exponent + 127 (bias)
            # During dequant: scale = 2^(stored_value - 127)
            encoded_scale = exponent + 127.0
            encoded_scale = tl.maximum(tl.minimum(encoded_scale, 255.0), 0.0)
            tl.store(token_scale_ptr + qblock_idx, encoded_scale.to(tl.uint8))

    # Padding scale at index 7
    tl.store(token_scale_ptr + 7, tl.zeros((), dtype=tl.uint8))

    # ========== Store BF16 portion (last 64 elements, no quantization) ==========
    bf16_input_offset = fp8_dim

    # Process bf16 in chunks of 16
    bf16_out_ptr = token_bf16_ptr.to(tl.pointer_type(tl.bfloat16))
    for i in tl.static_range(bf16_dim // 16):
        chunk_offsets = i * 16 + tl.arange(0, 16)
        bf16_vals = tl.load(input_row_ptr + bf16_input_offset + chunk_offsets)
        tl.store(bf16_out_ptr + chunk_offsets, bf16_vals)


@triton.jit
def _quantize_group_tile(row, data, scales, FIRST: tl.constexpr, ROWS: tl.constexpr):
    """Reduce contiguous 64-value groups, independently along each tile row."""
    group = FIRST + tl.arange(0, ROWS)
    columns = tl.arange(0, 64)
    values = tl.load(row + group[:, None] * 64 + columns[None, :])
    amax = tl.maximum(tl.max(tl.abs(values), axis=1), 1e-4)
    exponent = tl.ceil(tl.log2(amax / 448.0))
    scale = tl.exp2(exponent)
    payload = _cache_bytes(values / scale[:, None], 448.0)
    tl.store(data + group[:, None] * 64 + columns[None, :], payload)
    code = tl.clamp(exponent + 127.0, 0.0, 255.0).to(tl.uint8)
    tl.store(scales + group, code)


@triton.jit
def _grouped_quantize_and_insert_k_kernel(
    k_ptr,
    slot_mapping_ptr,
    k_cache_ptr,
    num_tokens,
    cache_block_size: tl.constexpr,
    block_stride: tl.constexpr,
):
    """One token per CTA; pair the first four groups, then handle three tails.

    Two 2x64 tiles replace four serial group reductions. The three remaining
    groups use 1x64 tiles, keeping the working set small and avoiding padding
    an eighth quantization group. BF16 storage is independent of quantization.
    This path requires no read/write aliasing; the compatibility kernel above
    retains the native statement ordering for potentially aliasing inputs.
    """
    token = tl.program_id(0)
    if token >= num_tokens:
        return
    slot = tl.load(slot_mapping_ptr + token)
    if slot == -1:
        return
    page = slot // cache_block_size
    position = slot % cache_block_size
    base = k_cache_ptr + page.to(tl.int64) * block_stride
    data = base + position * 576
    scales = base + cache_block_size * 576 + position * 8
    row = k_ptr + token * 512

    for first in tl.static_range(0, 4, 2):
        _quantize_group_tile(row, data, scales, first, 2)
    for first in tl.static_range(4, 7):
        _quantize_group_tile(row, data, scales, first, 1)
    tl.store(scales + 7, 0)

    tail = (data + 448).to(tl.pointer_type(tl.bfloat16))
    for first in tl.static_range(0, 64, 16):
        offsets = first + tl.arange(0, 16)
        values = tl.load(row + 448 + offsets)
        tl.store(tail + offsets, values)


# Keep eager autotuning in backend YAML. Graph capture uses the same grouped
# algorithm with four warps, so there is no tuning or timing during capture.
_tuned_quantize_and_insert_k_kernel = libentry()(
    libtuner(
        configs=runtime.get_tuned_config("quantize_and_insert_k_cache"),
        key=["num_tokens", "cache_block_size", "block_stride"],
        strategy=["log", "default", "default"],
    )(_grouped_quantize_and_insert_k_kernel)
)
_tuned_native_quantize_and_insert_k_kernel = libentry()(
    libtuner(
        configs=runtime.get_tuned_config("quantize_and_insert_k_cache"),
        key=["num_tokens", "cache_block_size", "block_stride"],
        strategy=["log", "default", "default"],
    )(quantize_and_insert_k_kernel)
)


# Cache only compiled code, never tensors, addresses, streams or results. The
# Grouped first calls still use libentry/libtuner and backend YAML configs.
# Subsequent calls avoid rebuilding libentry's generic argument dictionaries.
_insert_launch_cache = {}
_triton_version = tuple(int(v) for v in triton.__version__.split(".")[:2])
_launch_has_constexpr_slots = (3, 3) <= _triton_version <= (3, 7)


def _launch_grouped(k, slots, cache, n, block_size, block_stride):
    key = (
        k.device.index,
        n,
        block_size,
        block_stride,
        slots.dtype,
        cache.dtype,
        k.data_ptr() % 16 == 0,
        slots.data_ptr() % 16 == 0,
        cache.data_ptr() % 16 == 0,
        _tuned_quantize_and_insert_k_kernel,
    )
    compiled = _insert_launch_cache.get(key)
    if compiled is None:
        if runtime.torch_device_fn.is_current_stream_capturing():
            _grouped_quantize_and_insert_k_kernel[(n,)](
                k,
                slots,
                cache,
                n,
                cache_block_size=block_size,
                block_stride=block_stride,
                num_warps=4,
            )
            return
        compiled, _ = _tuned_quantize_and_insert_k_kernel[(n,)](
            k,
            slots,
            cache,
            n,
            cache_block_size=block_size,
            block_stride=block_stride,
        )
        if len(_insert_launch_cache) >= 256:
            _insert_launch_cache.clear()
        _insert_launch_cache[key] = compiled[(n, 1, 1)]
    else:
        # Match libentry's launcher ABI across supported Triton versions.
        if _launch_has_constexpr_slots:
            compiled(k, slots, cache, n, block_size, block_stride)
        else:
            compiled(k, slots, cache, n)


def _launch_small(k, slots, cache, n, block_size, block_stride):
    # Fixed native scheduling preserves arbitrary aliasing without a storage
    # scan or autotuning writes. This latency path intentionally does not tune.
    key = (
        "native",
        k.device.index,
        n,
        block_size,
        block_stride,
        slots.dtype,
        cache.dtype,
        k.data_ptr() % 16 == 0,
        slots.data_ptr() % 16 == 0,
        cache.data_ptr() % 16 == 0,
    )
    runner = _insert_launch_cache.get(key)
    if runner is None:
        compiled = quantize_and_insert_k_kernel[(n,)](
            k,
            slots,
            cache,
            n,
            input_dim=512,
            fp8_dim=448,
            bf16_dim=64,
            scale_dim=8,
            quant_block=64,
            cache_block_size=block_size,
            token_data_size=576,
            block_stride=block_stride,
            fp8_max=448.0,
            n_quant_blocks=8,
            use_fnuz=False,
            num_warps=4,
        )
        if len(_insert_launch_cache) >= 256:
            _insert_launch_cache.clear()
        _insert_launch_cache[key] = compiled[(n, 1, 1)]
    elif _launch_has_constexpr_slots:
        runner(
            k,
            slots,
            cache,
            n,
            512,
            448,
            64,
            8,
            64,
            block_size,
            576,
            block_stride,
            448.0,
            8,
            False,
        )
    else:
        runner(k, slots, cache, n)


def _storage_may_alias(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservative tuning routing only; never rejects a call or reads indices."""
    sa, sb = a.untyped_storage(), b.untyped_storage()
    pa, pb = sa.data_ptr(), sb.data_ptr()
    return pa < pb + sb.nbytes() and pb < pa + sa.nbytes() and a.device == b.device


def quantize_and_insert_k_cache(
    k: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int = 64,
    is_ue8m0: bool = True,
    use_fnuz: bool = False,
) -> None:
    """Native vLLM 0.32 physical-pointer insertion semantics (H100 validated).

    Only native K shape/dtype and UE8M0 assertions are enforced. K and slots
    are read linearly from their data pointers; cache offsets use stride(0).
    No extra capacity, device, layout or alias restrictions are imposed.
    Callers own pointer validity. Native out-of-bounds and cross-program
    read/write races remain undefined; accepting a call does not validate it.

    Potential storage aliasing bypasses autotuning and uses native's default
    four warps in a single launch, without snapshots or input restoration.
    NVIDIA batches up to 64 tokens use native scheduling without alias scans
    or tuning. Larger non-aliasing calls use autotuned paired group reductions.
    Warm CUDA Graph capture reuses compiled code; cold capture uses four warps.
    The shared OCP path rejects FNUZ with ValueError. No backward is provided.
    """
    assert (
        k.dim() == 2 and k.shape[1] == 512
    ), f"K must be [num_tokens, 512], got {k.shape}"
    assert k.dtype == torch.bfloat16, f"K must be bf16, got {k.dtype}"
    assert is_ue8m0, "Only support ue8m0 quantization."
    num_tokens = slot_mapping.shape[0]
    block_stride = k_cache.stride(0)
    if use_fnuz:
        raise ValueError("use_fnuz=True requires a platform using FNUZ FP8")
    if num_tokens == 0:
        return
    device_fn = runtime.torch_device_fn
    if device_fn.current_device() != k.device.index:
        with device_fn.device(k.device):
            return quantize_and_insert_k_cache(
                k, k_cache, slot_mapping, block_size, is_ue8m0, use_fnuz
            )
    if runtime.device.vendor_name == "nvidia" and num_tokens <= 64:
        _launch_small(k, slot_mapping, k_cache, num_tokens, block_size, block_stride)
        return
    alias = _storage_may_alias(k, k_cache) or _storage_may_alias(slot_mapping, k_cache)
    if not alias and runtime.device.vendor_name == "nvidia":
        _launch_grouped(k, slot_mapping, k_cache, num_tokens, block_size, block_stride)
    else:
        capturing = getattr(device_fn, "is_current_stream_capturing", lambda: False)()
        # Aliasing must keep native load/store ordering. Other backends
        # retain the existing compatibility path until validated there.
        kernel = (
            quantize_and_insert_k_kernel
            if alias or capturing
            else _tuned_native_quantize_and_insert_k_kernel
        )
        kernel[(num_tokens,)](
            k,
            slot_mapping,
            k_cache,
            num_tokens,
            input_dim=512,
            fp8_dim=448,
            bf16_dim=64,
            scale_dim=8,
            quant_block=64,
            cache_block_size=block_size,
            token_data_size=576,
            block_stride=block_stride,
            fp8_max=448.0,
            n_quant_blocks=8,
            use_fnuz=False,
            **({"num_warps": 4} if alias or capturing else {}),
        )
