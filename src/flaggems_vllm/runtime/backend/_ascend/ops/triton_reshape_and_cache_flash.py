# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Ascend row transfers for dense Flash and head-major KV caches."""

import logging
from functools import lru_cache

import torch
import torch_npu
import triton
import triton.language as tl

from flaggems_vllm.ops.triton_reshape_and_cache_flash import _encode_e4m3, _scale_fp8
from flaggems_vllm.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash as _generic,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _quantize_head_row(values, scale):
    x = _scale_fp8(values.to(tl.float32), tl.load(scale), False)
    bits = x.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    # E4M3FN saturates at 448. Fold the bias change into RNE's carry.
    clipped = tl.minimum(magnitude, 0x43E00000)
    normal = clipped + (0x7FFFF - ((127 - 7) << 23)) + ((clipped >> 20) & 1)
    # FP32 spacing at 2**14 is 2**-9, exactly one E4M3FN subnormal.
    # Adding the bias rounds to even and leaves the code in the low byte.
    sub = (clipped.to(tl.float32, bitcast=True) + 16384.0).to(tl.int32, bitcast=True)
    code = tl.where(magnitude < 0x3C800000, sub, normal >> 20)
    signed = code | ((bits >> 24) & 128)
    return tl.where(magnitude > 0x7F800000, 127, signed).to(tl.uint8)


@libentry()
@triton.jit(do_not_specialize=["N", "CAPACITY"])
def _ascend_cache_flash(
    K,
    V,
    KC,
    VC,
    Slots,
    KScale,
    VScale,
    N,
    CAPACITY,
    WIDTH: tl.constexpr,
    BS: tl.constexpr,
    X: tl.constexpr,
    QUANTIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    cores = tl.num_programs(0)
    tiles: tl.constexpr = WIDTH // TILE
    col = tl.arange(0, TILE)
    if X > 0 and QUANTIZE:
        # Assign one column stripe per group. Interleave tokens among its
        # cores, keeping each strided V transfer on a fixed set of columns.
        begin = 0
        end = tl.cdiv(N, cores)
    else:
        count = N * tiles
        batch = tl.cdiv(count, cores)
        begin = pid * batch
        end = tl.minimum(count, begin + batch)
    for j in range(begin, end):
        if X > 0 and QUANTIZE:
            stripe = tl.program_id(1)
            token = pid + j * cores
            i = token * tiles + stripe
            slot = tl.load(Slots + token, mask=token < N, other=-1)
        else:
            if X > 0 and tiles > 1:
                stripe = j // N
                token = j - stripe * N
                i = token * tiles + stripe
            else:
                i = j
                token = i // tiles
                stripe = i - token * tiles
            slot = tl.load(Slots + token)
        # Check the original slot before narrowing, including int64 padding.
        if (slot >= 0) & (slot < CAPACITY):
            s = slot.to(tl.int32)
            offset = stripe * TILE
            src = i * TILE + col
            if X > 0 and QUANTIZE:
                v = _quantize_head_row(tl.load(V + src), VScale)
                k = _quantize_head_row(tl.load(K + src), KScale)
            else:
                k = tl.load(K + src)
                v = tl.load(V + src)
                if QUANTIZE:
                    k = _encode_e4m3(
                        _scale_fp8(k.to(tl.float32), tl.load(KScale), False), False
                    )
                    v = _encode_e4m3(
                        _scale_fp8(v.to(tl.float32), tl.load(VScale), False), False
                    )
            if X == 0:
                # Leave the contiguous dimension explicit for block stores.
                dst = s * WIDTH + offset
                tl.store(KC + dst + col, k)
                tl.store(VC + dst + col, v)
            else:
                page = s // BS
                pos = s - page * BS
                base = page * BS * WIDTH + offset * BS
                # Dense heads coalesce into [WIDTH/X, BS, X] and [WIDTH, BS].
                chunks = tl.arange(0, TILE // X)[:, None]
                lanes = tl.arange(0, X)[None, :]
                ki = base + pos * X + chunks * (BS * X) + lanes
                vi = base + pos + col * BS
                if QUANTIZE:
                    tl.store(VC + vi, v)
                tl.store(KC + ki, tl.reshape(k, (TILE // X, X)))
                if not QUANTIZE:
                    tl.store(VC + vi, v)


@lru_cache(None)
def _cores(device):
    props = triton.runtime.driver.active.utils.get_device_properties(device)
    return props["num_vectorcore"]


def _dense_plan(key, value, kc, vc, slots, selector, ks, vs):
    if (
        key.device.type != "npu"
        or any(t.device != key.device for t in (value, kc, vc, slots, ks, vs))
        or key.ndim != 3
        or key.shape != value.shape
        or key.dtype != value.dtype
        or kc.dtype != vc.dtype
        or slots.ndim != 1
        or not slots.is_contiguous()
        or slots.dtype not in (torch.int32, torch.int64)
        or not 0 < slots.numel() <= key.shape[0]
        or any(t.dtype != torch.float32 or t.numel() != 1 for t in (ks, vs))
    ):
        return None
    fp8 = key.dtype == torch.float8_e4m3fn
    if not fp8 and key.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    quantize = selector.startswith("fp8")
    if quantize:
        if kc.dtype not in (torch.float8_e4m3fn, torch.uint8):
            return None
    elif selector != "auto" or kc.dtype != key.dtype:
        return None

    _, h, d = key.shape
    width = h * d
    # Each tile covers whole contiguous chunks, without a masked tail.
    tile = min(width & -width, 1024)
    if tile < 128 or key.stride() != (width, d, 1) or value.stride() != key.stride():
        return None
    if kc.ndim == 4:
        b, bs, ch, cd = kc.shape
        stride = (bs * width, width, d, 1)
        if (
            (ch, cd) != (h, d)
            or vc.shape != kc.shape
            or kc.stride() != stride
            or vc.stride() != stride
        ):
            return None
        x = 0
    elif kc.ndim == 5:
        b, ch, chunks, bs, x = kc.shape
        if (
            x <= 0
            or tile % x
            or (ch, chunks * x) != (h, d)
            or vc.shape != (b, h, d, bs)
            or kc.stride() != (bs * width, bs * d, bs * x, x, 1)
            or vc.stride() != (bs * width, bs * d, bs, 1)
        ):
            return None
        # Byte-wide V writes are strided by BS. Split these into narrower
        # stripes while keeping each K vector of X elements intact.
        if kc.element_size() == 1:
            tile = min(tile, max(x, 512 if quantize and not fp8 else 256))
    else:
        return None
    n = slots.numel()
    if not b or not bs or max(n, b * bs) * width >= 2**31:
        return None
    return n, b * bs, width, bs if x else 1, x, quantize and not fp8, tile


# This FlagTree launcher accepts constexpr slots and an explicit NPU stream.
_raw_stream = getattr(torch_npu._C, "_npu_getCurrentRawStreamNoWait", None)
_guards = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)
_get_device = getattr(torch_npu._C, "_npu_getDevice", torch_device_fn.current_device)
_tensor_types = (torch.Tensor,) * 7
_last_launch = None


def _remember(compiled, grid, plan, tensors, selector):
    global _last_launch
    if (
        compiled is None
        or triton.__version__ != "3.5.1"
        or _guards is None
        or _raw_stream is None
        or getattr(compiled.run, "compile_only", False)
        or getattr(compiled.run, "enable_msprof_register_tensor", False)
        or getattr(compiled.metadata, "debug_enabled", False)
        or any(t.data_ptr() % 16 for t in tensors)
    ):
        return
    # This optional PyTorch guard checks dtype, device, sizes and strides. Keep
    # a single immutable launch description, never tensors, addresses or streams.
    try:
        check = _guards(
            *tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None
        ).check
    except (AttributeError, TypeError, RuntimeError):
        return
    # No launch metadata or callbacks are needed with both hook chains empty.
    prefix = (compiled.function, compiled.packed_metadata, None, None, None)
    _last_launch = (
        selector,
        check,
        tensors[0].device.index,
        compiled,
        grid,
        prefix,
        plan,
    )


def _reuse(launch, tensors, selector):
    previous, check, device, compiled, grid, prefix, plan = launch
    if previous != selector or not check(*tensors):
        return False
    if _get_device() != device:
        return False
    pointers = tuple(map(torch.Tensor.data_ptr, tensors))
    k, v, kc, vc, slots, ks, vs = pointers
    if (k | v | kc | vc | slots | ks | vs) & 15:
        return False
    hooks = triton.knobs.runtime
    enter, leave = hooks.launch_enter_hook, hooks.launch_exit_hook
    if (
        getattr(enter, "calls", enter)
        or getattr(leave, "calls", leave)
        or torch.autograd._profiler_enabled()  # allow-torch-compute: profiler state
    ):
        return False
    # The binary already knows pointer element types, including FP8 byte views.
    # The FlagTree Triton 3.5.1 runner builds lazy launch metadata even with empty
    # hook chains. Use the same NPU launcher directly when no hook needs it.
    compiled.run(*grid, _raw_stream(device), *prefix, *pointers, *plan)
    return True


def triton_reshape_and_cache_flash(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    kv_cache_dtype: str,
    k_scale,
    v_scale,
) -> None:
    """Scatter dense rows, using the generic contract for other strides and casts."""
    logger.debug("GEMS_ASCEND TRITON_RESHAPE_AND_CACHE_FLASH")
    tensors = (key, value, key_cache, value_cache, slot_mapping, k_scale, v_scale)
    if type(kv_cache_dtype) is str and tuple(map(type, tensors)) == _tensor_types:
        launch = _last_launch
        if launch is not None and _reuse(launch, tensors, kv_cache_dtype):
            return None
        plan = _dense_plan(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )
        if plan is not None:
            n, _, width, _, x, convert, tile = plan
            with torch_device_fn.device(key.device):
                cores = _cores(key.device.index)
                tiles = width // tile
                if x and convert:
                    grid = (min(n, max(1, cores // tiles)), tiles, 1)
                else:
                    grid = (min(cores, n * tiles), 1, 1)
                args = tuple(
                    t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t
                    for t in tensors
                )
                compiled, _ = _ascend_cache_flash[grid](*args, *plan)
                _remember(compiled, grid, plan, tensors, kv_cache_dtype)
            return None
    return _generic(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale,
    )
