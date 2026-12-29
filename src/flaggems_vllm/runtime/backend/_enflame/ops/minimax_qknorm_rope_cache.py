# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.minimax_qknorm_rope_cache import _validate_minimax_inputs
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _minimax_bf16_kernel_gcu(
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
    token = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, 128)
    is_index = head >= NQ + 2
    if is_index:
        source = (
            index_packed + token * INDEX_STRIDE + INDEX_OFFSET + (head - NQ - 2) * 128
        )
    else:
        source = packed + token * PACKED_STRIDE + head * 128
    x = tl.load(source + d)
    if head == NQ + 1:
        result = x
    else:
        if head < NQ:
            weight = qw
        elif head == NQ:
            weight = kw
        elif head == NQ + 2:
            weight = iqw
        else:
            weight = ikw
        z = x.to(tl.float32)
        rsq = tl.rsqrt(tl.sum(z * z, 0) * (1.0 / 128) + EPS)
        scale = 1.0 + tl.load(weight + d).to(tl.float32)
        norm = (z * rsq * scale).to(tl.bfloat16).to(tl.float32)
        # GCU lacks tl.gather; reload the rotary partner as masked affine slices.
        up = d < 32
        down = (d >= 32) & (d < 64)
        up_off = tl.where(up, d + 32, 0)
        down_off = tl.where(down, d - 32, 0)
        x_up = tl.load(source + up_off, mask=up, other=0.0).to(tl.float32)
        x_down = tl.load(source + down_off, mask=down, other=0.0).to(tl.float32)
        w_up = tl.load(weight + up_off, mask=up, other=0.0).to(tl.float32)
        w_down = tl.load(weight + down_off, mask=down, other=0.0).to(tl.float32)
        partner = tl.where(up, x_up, x_down) * rsq * (1.0 + tl.where(up, w_up, w_down))
        partner = partner.to(tl.bfloat16).to(tl.float32)
        pos = tl.load(positions + token * POSITION_STRIDE).to(tl.int32)
        phase = table + pos * TABLE_STRIDE + (d % 32)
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
            slot = tl.load(index_slots + token).to(tl.int32)
            tl.store(
                index_key + slot * 128 + d,
                result,
                (slot >= 0) & (slot < index_capacity),
            )
        else:
            slot = tl.load(slots + token).to(tl.int32)
            target = key if head == NQ else value
            tl.store(
                target + slot * 128 + d, result, (slot >= 0) & (slot < key_capacity)
            )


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
    logger.debug("GEMS_ENFLAME MINIMAX_QKNORM_ROPE_CACHE")
    if packed.device.type not in ("cuda", "gcu"):
        raise NotImplementedError("Separate-cache MiniMax requires a GCU device")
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
            _minimax_bf16_kernel_gcu[(tokens, num_q_heads + 4)](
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
                num_warps=1,
                enable_fp_fusion=False,
            )
    return query, index_query


__all__ = ["minimax_qknorm_rope_cache"]
