# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import device, torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _minimax_bf16_kernel(
    packed,
    index_packed,
    table,
    positions,
    qw,
    kw,
    iqw,
    ikw,
    query,
    index_query,
    key,
    value,
    index_key,
    slots,
    index_slots,
    active,
    key_capacity,
    index_capacity,
    NQ: tl.constexpr,
    PACKED_STRIDE: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    INDEX_OFFSET: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    d = tl.arange(0, 128)
    is_index = head >= NQ + 2
    # Keep distinct base pointers in their own branches for Ascend lowering.
    if is_index:
        x = tl.load(
            index_packed
            + token * INDEX_STRIDE
            + INDEX_OFFSET
            + (head - NQ - 2) * 128
            + d
        )
    else:
        x = tl.load(packed + token * PACKED_STRIDE + head * 128 + d)
    if head == NQ + 1:
        result = x
    else:
        if head < NQ:
            weight = tl.load(qw + d).to(tl.float32)
        elif head == NQ:
            weight = tl.load(kw + d).to(tl.float32)
        elif head == NQ + 2:
            weight = tl.load(iqw + d).to(tl.float32)
        else:
            weight = tl.load(ikw + d).to(tl.float32)
        z = x.to(tl.float32)
        scale = 1.0 + weight
        norm = z * tl.rsqrt(tl.sum(z * z, 0) * (1.0 / 128) + EPS) * scale
        norm = norm.to(tl.bfloat16).to(tl.float32)
        partner = tl.gather(norm, d ^ 32, axis=0)
        pos = tl.load(positions + token * POSITION_STRIDE)
        phase = table + pos * TABLE_STRIDE + d % 32
        cosine = tl.load(phase, d < 64, other=1).to(tl.float32)
        sine = tl.load(phase + 32, d < 64, other=0).to(tl.float32)
        rotated = tl.where(
            d < 32, norm * cosine - partner * sine, partner * sine + norm * cosine
        )
        result = tl.where(d < 64, rotated, norm).to(tl.bfloat16)
    if head < NQ:
        tl.store(query + (token * NQ + head) * 128 + d, result)
    elif head == NQ + 2:
        tl.store(index_query + token * 128 + d, result)
    elif token < active:
        if head == NQ + 3:
            slot = tl.load(index_slots + token)
            tl.store(
                index_key + slot * 128 + d,
                result,
                (slot >= 0) & (slot < index_capacity),
            )
        else:
            slot = tl.load(slots + token)
            if (slot >= 0) & (slot < key_capacity):
                if head == NQ:
                    tl.store(key + slot * 128 + d, result)
                else:
                    tl.store(value + slot * 128 + d, result)


def _validate_minimax_inputs(
    packed,
    cos_sin_cache,
    positions,
    q_weight,
    k_weight,
    index_q_weight,
    index_k_weight,
    key_cache,
    value_cache,
    index_cache,
    slot_mapping,
    index_slot_mapping,
    num_actual_tokens,
    num_q_heads,
    num_kv_heads,
    num_index_heads,
    index_packed,
):
    if (
        (num_q_heads not in (8, 16) or num_kv_heads != 1 or num_index_heads != 1)
        or packed.dtype != torch.bfloat16
        or any(
            t.dtype != torch.bfloat16 or not t.is_contiguous()
            for t in (key_cache, value_cache, index_cache)
        )
    ):
        raise NotImplementedError(
            "MiniMax requires BF16 input/cache and Q8 or Q16, KV1, index-Q1"
        )
    weights = (q_weight, k_weight, index_q_weight, index_k_weight)
    slots = (slot_mapping, index_slot_mapping)
    inputs = (
        *weights,
        *slots,
        positions,
        cos_sin_cache,
        key_cache,
        value_cache,
        index_cache,
    )
    if index_packed is not None:
        inputs = (*inputs, index_packed)
    if any(t.device != packed.device for t in inputs):
        raise ValueError("all inputs and caches must be on the packed input device")
    if packed.requires_grad or any(t.requires_grad for t in inputs):
        raise NotImplementedError("MiniMax cache insertion is inference-only")
    head_dim, rotary_dim = 128, 64
    if any(w.shape != (head_dim,) or not w.is_contiguous() for w in weights):
        raise ValueError("expected four contiguous D128 weight vectors")
    if any(w.dtype not in (torch.bfloat16, torch.float32) for w in weights):
        raise NotImplementedError("weights must be BF16 or FP32")
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != rotary_dim
        or cos_sin_cache.stride(1) != 1
        or cos_sin_cache.dtype != packed.dtype
    ):
        raise ValueError(
            "expected a BF16 [P,64] cos/sin table with contiguous last dimension"
        )
    if packed.ndim != 2 or packed.stride(1) != 1:
        raise ValueError("expected a packed matrix with contiguous last dimension")
    main_width = (num_q_heads + 2 * num_kv_heads) * head_dim
    index_width = (num_index_heads + 1) * head_dim
    if index_packed is None:
        if packed.shape[1] != main_width + index_width:
            raise ValueError("packed width must include the main and index projections")
        index_packed, index_offset = packed, main_width
    else:
        if (
            packed.shape[1] != main_width
            or index_packed.shape != (packed.shape[0], index_width)
            or index_packed.stride(1) != 1
            or index_packed.dtype != packed.dtype
        ):
            raise ValueError("invalid separate main/index projections")
        index_offset = 0
    if (
        key_cache.ndim != 4
        or key_cache.shape != value_cache.shape
        or key_cache.shape[2:] != (num_kv_heads, head_dim)
        or index_cache.ndim != 3
        or index_cache.shape[-1] != head_dim
        or min(key_cache.shape[:2] + index_cache.shape[:2]) < 1
    ):
        raise ValueError("expected positive-capacity paged K/V and index-K caches")
    if not 0 <= num_actual_tokens <= packed.shape[0]:
        raise ValueError(
            "num_actual_tokens must be between zero and the packed row count"
        )
    if any(
        s.ndim != 1
        or s.dtype != torch.int64
        or not s.is_contiguous()
        or s.numel() < num_actual_tokens
        for s in slots
    ):
        raise ValueError(
            "slot mappings must be contiguous int64 vectors covering all actual tokens"
        )
    if positions.shape != (packed.shape[0],) or positions.dtype != torch.int64:
        raise ValueError("positions must be an int64 vector covering all input rows")
    return index_packed, index_offset


def minimax_qknorm_rope_cache(
    packed: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    index_q_weight: torch.Tensor,
    index_k_weight: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    index_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    index_slot_mapping: torch.Tensor,
    num_actual_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    num_index_heads: int,
    eps: float,
    index_packed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Q and index-Q and update the separate paged BF16 caches."""
    logger.debug("GEMS MINIMAX_QKNORM_ROPE_CACHE")
    if packed.device.type == "npu":
        from flaggems_vllm.runtime.backend._ascend.ops.minimax_qknorm_rope_cache import (
            minimax_qknorm_rope_cache as ascend_minimax,
        )

        return ascend_minimax(
            packed,
            cos_sin_cache,
            positions,
            q_weight,
            k_weight,
            index_q_weight,
            index_k_weight,
            key_cache,
            value_cache,
            index_cache,
            slot_mapping,
            index_slot_mapping,
            num_actual_tokens,
            num_q_heads,
            num_kv_heads,
            num_index_heads,
            eps,
            index_packed,
        )
    if packed.device.type != "cuda" or device.vendor_name != "nvidia":
        raise NotImplementedError(
            "Separate-cache MiniMax requires NVIDIA or Ascend; "
            "MetaX uses fused_minimax_m3_qknorm_rope_kv_insert"
        )
    index_packed, index_offset = _validate_minimax_inputs(
        packed,
        cos_sin_cache,
        positions,
        q_weight,
        k_weight,
        index_q_weight,
        index_k_weight,
        key_cache,
        value_cache,
        index_cache,
        slot_mapping,
        index_slot_mapping,
        num_actual_tokens,
        num_q_heads,
        num_kv_heads,
        num_index_heads,
        index_packed,
    )
    tokens = packed.shape[0]
    query = torch.empty(
        (tokens, num_q_heads * 128), device=packed.device, dtype=packed.dtype
    )
    index_query = torch.empty((tokens, 128), device=packed.device, dtype=packed.dtype)
    if tokens:
        with torch_device_fn.device(packed.device):
            _minimax_bf16_kernel[(tokens, num_q_heads + 4)](
                packed,
                index_packed,
                cos_sin_cache,
                positions,
                q_weight,
                k_weight,
                index_q_weight,
                index_k_weight,
                query,
                index_query,
                key_cache,
                value_cache,
                index_cache,
                slot_mapping,
                index_slot_mapping,
                num_actual_tokens,
                key_cache.shape[0] * key_cache.shape[1],
                index_cache.shape[0] * index_cache.shape[1],
                num_q_heads,
                packed.stride(0),
                index_packed.stride(0),
                index_offset,
                cos_sin_cache.stride(0),
                positions.stride(0),
                eps,
                # A warp owns one fixed D128 head. No variable block size.
                num_warps=1,
                enable_fp_fusion=False,
            )
    return query, index_query
