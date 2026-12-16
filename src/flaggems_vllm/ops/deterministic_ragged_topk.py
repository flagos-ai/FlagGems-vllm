# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic ragged index selection with the indexer's natural-order short path."""

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.grouped_topk import _pack_val_idx_fp32, _unpack_val_idx_fp32
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

logger = logging.getLogger(__name__)


@triton.jit
def _deterministic_ragged_topk_kernel(
    X, L, output, S: tl.constexpr, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    length = tl.minimum(tl.maximum(tl.load(L + row), 0), N)
    if length <= K:
        tl.store(output + row * K + j, tl.where(j < length, j, -1), mask=j < K)
    else:
        v = tl.load(X + row * S + j, mask=j < length, other=0.0)
        v = tl.where(v == 0.0, 0.0, v)
        v = tl.where(v != v, float("nan"), v)
        keys = _pack_val_idx_fp32(v, j)
        keys = tl.where(j < length, keys, tl.full((B,), 0, tl.uint64))
        keys = tl.sort(keys, descending=True)
        _, idx = _unpack_val_idx_fp32(keys)
        tl.store(output + row * K + j, idx.to(tl.int32), mask=j < K)


@triton.jit
def _partial_keys_kernel(
    X,
    L,
    T,
    S: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    j = tl.arange(0, B)
    idx = part * B + j
    length = tl.minimum(tl.maximum(tl.load(L + row), 0), N)
    v = tl.load(X + row * S + idx, mask=idx < length, other=0.0)
    v = tl.where(v == 0.0, 0.0, v)
    v = tl.where(v != v, float("nan"), v)
    keys = _pack_val_idx_fp32(v, idx)
    keys = tl.where(idx < length, keys, tl.full((B,), 0, tl.uint64))
    keys = tl.sort(keys, descending=True)
    tl.store(T + (row * P + part) * K + j, keys, mask=j < K)


@triton.jit
def _merge_keys_kernel(
    T, L, output, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr, P: tl.constexpr
):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    length = tl.minimum(tl.maximum(tl.load(L + row), 0), N)
    if length <= K:
        tl.store(output + row * K + j, tl.where(j < length, j, -1), mask=j < K)
    else:
        keys = tl.load(T + row * P * K + j, mask=j < P * K, other=0).to(tl.uint64)
        keys = tl.sort(keys, descending=True)
        _, idx = _unpack_val_idx_fp32(keys)
        tl.store(output + row * K + j, idx.to(tl.int32), mask=j < K)


@lru_cache(maxsize=None)
def _device_shared_memory_limit(device_index):
    return triton.runtime.driver.active.utils.get_device_properties(device_index)[
        "max_shared_mem"
    ]


def _supports_contract(logits, lengths, output, k, max_columns):
    if not isinstance(k, int) or isinstance(k, bool) or (not 1 <= k <= 512):
        return False
    if not all((isinstance(t, torch.Tensor) for t in [logits, lengths, output])):
        return False
    if (
        logits.device.type != "cuda"
        or lengths.device != logits.device
        or output.device != logits.device
    ):
        return False
    if torch.cuda.current_device() != logits.device.index:
        return False
    if (
        logits.dtype != torch.float32
        or lengths.dtype != torch.int32
        or output.dtype != torch.int32
    ):
        return False
    if (
        logits.ndim != 2
        or lengths.shape != (logits.shape[0],)
        or output.shape != (logits.shape[0], k)
    ):
        return False
    if (
        logits.shape[1] > max_columns
        or logits.stride(1) != 1
        or (not lengths.is_contiguous())
        or (not output.is_contiguous())
    ):
        return False
    if any(
        (
            t.numel()
            and output.numel()
            and (t.untyped_storage().data_ptr() == output.untyped_storage().data_ptr())
            for t in [logits, lengths]
        )
    ):
        return False
    width = triton.next_power_of_2(max(logits.shape[1], k))
    if _device_shared_memory_limit(logits.device.index) < 8 * min(width, 8192):
        return False
    return True


def supports_deterministic_ragged_topk(logits, lengths, output, k):
    logger.debug("GEMS SUPPORTS_DETERMINISTIC_RAGGED_TOPK")
    wide = (
        runtime.device.vendor_name == "metax"
        and has_triton_tle_attrs(("gpu.alloc", "gpu.copy", "gpu.local_ptr"))
        and isinstance(k, int)
        and k == 512
    )
    max_columns = (1 << 20) + 4096 if wide else 32768
    return _supports_contract(logits, lengths, output, k, max_columns)


def deterministic_ragged_topk(logits, lengths, output, k):
    """Write FP32 top-k indices: descending score/ascending tie ID, short rows natural.

    Lengths are clamped to [0,N]. NaNs rank above all non-NaNs; signed zero ties.
    If length<=k, preserve [0,length), then -1, as required by QSA prefix reuse.
    Supports GPU FP32 rows N<=32768, contiguous inner axis, int32 lengths/output,
    k<=512, no output/input storage alias, active input device and sufficient
    backend shared memory. Unsupported calls fail before writes.
    """
    logger.debug("GEMS DETERMINISTIC_RAGGED_TOPK")
    if not _supports_contract(logits, lengths, output, k, 32768):
        raise ValueError("unsupported deterministic ragged top-k contract")
    if output.numel() == 0:
        return None
    width = triton.next_power_of_2(max(logits.shape[1], k))
    if width <= 8192:
        _deterministic_ragged_topk_kernel[logits.shape[0],](
            logits,
            lengths,
            output,
            logits.stride(0),
            logits.shape[1],
            k,
            width,
            num_warps=8 if width >= 2048 else 4,
        )
    else:
        parts = triton.cdiv(logits.shape[1], 8192)
        temporary = torch.empty(
            (logits.shape[0], parts, k), dtype=torch.int64, device=logits.device
        )
        _partial_keys_kernel[logits.shape[0], parts](
            logits,
            lengths,
            temporary,
            logits.stride(0),
            logits.shape[1],
            k,
            8192,
            parts,
            num_warps=8,
        )
        _merge_keys_kernel[logits.shape[0],](
            temporary,
            lengths,
            output,
            logits.shape[1],
            k,
            triton.next_power_of_2(parts * k),
            parts,
            num_warps=4,
        )
    return None
