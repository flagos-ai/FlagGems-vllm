# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""DeepSeek V4 K-cache insertion with OCP E4M3 byte encoding on Ascend."""

import logging

import torch
import torch_npu  # noqa: F401 - register torch.npu before stream handling
import triton
import triton.language as tl

from flaggems_vllm.ops.quantize_and_insert_k_cache import _storage_may_alias
from flaggems_vllm.runtime.backend._ascend import (
    DISABLE_AUTO_BLOCKIFY,
    disable_all_blocks_parallel_env,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (
    _ue8m0_scale,
)
from flaggems_vllm.runtime.backend._ascend.ops.per_token_group_quant_fp8 import (
    _f32_to_fp8_e4m3fn,
)

logger = logging.getLogger(__name__)


@triton.jit
def _insert(K, CACHE, SLOTS, N, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    for token in range(tl.program_id(0), N, tl.num_programs(0)):
        slot = tl.load(SLOTS + token)
        if slot != -1:
            page = CACHE + (slot // BLOCK).to(tl.int64) * STRIDE
            pos = slot % BLOCK
            data = page + pos * 576
            scales = page + BLOCK * 576 + pos * 8
            row = K + token * 512
            # Native group-by-group ordering also applies when K aliases CACHE.
            for group in tl.static_range(7):
                offsets = group * 64 + tl.arange(0, 64)
                x = tl.load(row + offsets).to(tl.float32)
                mag = tl.where(x == x, tl.abs(x), 0.0)
                amax = tl.maximum(tl.max(mag, 0), 1e-4)
                scale, code = _ue8m0_scale(amax / 448.0)
                y = x / scale
                y = tl.where(y == y, tl.clamp(y, -448.0, 448.0), -448.0)
                tl.store(data + offsets, _f32_to_fp8_e4m3fn(y))
                tl.store(scales + group, code.to(tl.uint8))
            tl.store(scales + 7, 0)
            # Write the original BF16 bit patterns using byte pointers. This
            # also supports narrow cache views and nonstandard page strides.
            for first in tl.static_range(0, 64, 16):
                bits = tl.load(row + 448 + first + tl.arange(0, 16)).to(
                    tl.uint16, bitcast=True
                )
                payload = tl.interleave(bits.to(tl.uint8), (bits >> 8).to(tl.uint8))
                tl.store(data + 448 + first * 2 + tl.arange(0, 32), payload)


@triton.jit
def _insert_one(K, CACHE, SLOTS, token, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    columns = tl.arange(0, 512)
    groups = tl.arange(0, 8)
    slot = tl.load(SLOTS + token)
    if slot != -1:
        page = CACHE + (slot // BLOCK).to(tl.int64) * STRIDE
        pos = slot % BLOCK
        data = page + pos * 576
        row = K + token * 512
        x = tl.reshape(tl.load(row + columns).to(tl.float32), (8, 64))
        magnitude = tl.where(x == x, tl.abs(x), 0.0)
        amax = tl.maximum(tl.max(magnitude, axis=1), 1e-4)
        scale, code = _ue8m0_scale(amax / 448.0)
        y = tl.reshape(x / scale[:, None], (512,))
        y = tl.where(y == y, tl.clamp(y, -448.0, 448.0), -448.0)
        tl.store(data + columns, _f32_to_fp8_e4m3fn(y), columns < 448)
        tl.store(
            page + BLOCK * 576 + pos * 8 + groups,
            tl.where(groups < 7, code, 0).to(tl.uint8),
        )
        bits = tl.load(row + 448 + tl.arange(0, 64)).to(tl.uint16, bitcast=True)
        payload = tl.interleave(bits.to(tl.uint8), (bits >> 8).to(tl.uint8))
        tl.store(data + 448 + tl.arange(0, 128), payload)


@triton.jit
def _insert_grouped(K, CACHE, SLOTS, N, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    for token in range(tl.program_id(0), N, tl.num_programs(0)):
        _insert_one(K, CACHE, SLOTS, token, BLOCK, STRIDE)


@triton.jit
def _insert_decode(K, CACHE, SLOTS, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    _insert_one(K, CACHE, SLOTS, tl.program_id(0), BLOCK, STRIDE)


# The FlagTree 3.5 launcher accepts constexpr slots and an explicit stream.
# Cache compiled code only. Every launch uses this call's pointers and stream.
_launchers = {}


def _launch(kernel, k, cache, slots, n, block):
    stride = cache.stride(0)
    grid = (min(n, 32), 1, 1)
    if triton.__version__ != "3.5.1":
        with disable_all_blocks_parallel_env():
            kernel[grid](k, cache, slots, n, block, stride, **DISABLE_AUTO_BLOCKIFY)
        return
    device = k.device
    addresses = (k.data_ptr(), cache.data_ptr(), slots.data_ptr())
    key = (
        kernel,
        device.index,
        n,
        block,
        stride,
        cache.dtype,
        slots.dtype,
        *(p % 16 for p in addresses),
    )
    entry = _launchers.get(key)
    if entry is None:
        with disable_all_blocks_parallel_env():
            compiled = kernel[grid](
                k, cache, slots, n, block, stride, **DISABLE_AUTO_BLOCKIFY
            )
        if compiled is not None:
            if len(_launchers) >= 256:
                _launchers.clear()
            use_addresses = not (
                getattr(compiled.run, "enable_msprof_register_tensor", False)
                or getattr(compiled.metadata, "debug_enabled", False)
            )
            _launchers[key] = compiled[grid], use_addresses
    else:
        run, use_addresses = entry
        stream = torch.npu.current_stream(device).npu_stream
        # FlagTree otherwise queries CANN for the location of every pointer.
        # PyTorch already identifies the owning device of these live tensors.
        hooks = triton.knobs.runtime
        if (
            use_addresses
            and device.type == "npu"
            and device == cache.device == slots.device
            and not getattr(hooks.launch_enter_hook, "calls", hooks.launch_enter_hook)
            and not getattr(hooks.launch_exit_hook, "calls", hooks.launch_exit_hook)
            and not torch.autograd._profiler_enabled()  # allow-torch-compute: profiler state query
        ):
            run(*addresses, n, block, stride, stream=stream)
        else:
            run(k, cache, slots, n, block, stride, stream=stream)


def quantize_and_insert_k_cache(
    k, k_cache, slot_mapping, block_size=64, is_ue8m0=True, use_fnuz=False
):
    logger.debug("GEMS_ASCEND QUANTIZE_AND_INSERT_K_CACHE")
    assert (
        k.dim() == 2 and k.shape[1] == 512
    ), f"K must be [num_tokens, 512], got {k.shape}"
    assert k.dtype == torch.bfloat16, f"K must be bf16, got {k.dtype}"
    assert is_ue8m0, "Only support ue8m0 quantization."
    if use_fnuz:
        raise ValueError("use_fnuz=True requires a platform using FNUZ FP8")
    n = slot_mapping.shape[0]
    if not n:
        return
    if torch.npu.current_device() != k.device.index:
        with torch.npu.device(k.device):
            return quantize_and_insert_k_cache(
                k, k_cache, slot_mapping, block_size, is_ue8m0, use_fnuz
            )
    # Small decode batches use the same Triton kernel as the former C++ bridge.
    # Keep overlapping inputs on the ordered group-by-group path below.
    stride = k_cache.stride(0)
    if (
        triton.__version__ == "3.5.1"
        and n <= 8
        and k.shape[0] >= n
        and k.is_contiguous()
        and k_cache.is_contiguous()
        and slot_mapping.is_contiguous()
        and k_cache.dtype == torch.uint8
        and slot_mapping.dtype == torch.int64
        and k.device == k_cache.device == slot_mapping.device
        and block_size > 0
        and block_size <= stride // 584
        and not _storage_may_alias(k, k_cache)
        and not _storage_may_alias(slot_mapping, k_cache)
    ):
        with disable_all_blocks_parallel_env():
            _insert_decode[(n,)](
                k, k_cache, slot_mapping, block_size, stride, **DISABLE_AUTO_BLOCKIFY
            )
        return
    kernel = _insert
    if n >= 64 and not (
        _storage_may_alias(k, k_cache) or _storage_may_alias(slot_mapping, k_cache)
    ):
        kernel = _insert_grouped
    _launch(kernel, k, k_cache, slot_mapping, n, block_size)
