# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.moe_sum import moe_sum as generic_moe_sum

logger = logging.getLogger(__name__)

_QWEN_TOPKS = (8, 10)
_QWEN_HIDDEN_SIZES = (2048, 4096)


@triton.jit
def _qwen_moe_sum_kernel(
    input_ptr,
    output_ptr,
    router_weights_ptr,
    router_weights_stride_token,
    router_weights_stride_topk,
    router_ids_ptr,
    router_ids_stride_token,
    router_ids_stride_topk,
    num_experts,
    num_tokens,
    hidden_size: tl.constexpr,
    TOPK: tl.constexpr,
    APPLY_ROUTER_WEIGHT: tl.constexpr,
    MASKED: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    hidden_offsets = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    hidden_mask = hidden_offsets < hidden_size

    input_base = input_ptr + token_idx * TOPK * hidden_size + hidden_offsets
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for expert_idx in tl.static_range(0, TOPK):
        valid = True
        if MASKED:
            route = tl.load(
                router_ids_ptr
                + token_idx * router_ids_stride_token
                + expert_idx * router_ids_stride_topk
            ).to(tl.int64)
            valid = (route >= 0) & (route < num_experts)
        values = tl.load(
            input_base + expert_idx * hidden_size,
            mask=hidden_mask,
            other=0.0,
        )
        if APPLY_ROUTER_WEIGHT:
            router_weight = tl.load(
                router_weights_ptr
                + token_idx * router_weights_stride_token
                + expert_idx * router_weights_stride_topk
            )
            values = values.to(tl.float32) * router_weight.to(tl.float32)
        else:
            values = values.to(tl.float32)
        if MASKED:
            values = tl.where(valid, values, 0.0)
        acc += values

    output_offsets = token_idx * hidden_size + hidden_offsets
    tl.store(
        output_ptr + output_offsets,
        acc.to(output_ptr.dtype.element_ty),
        mask=hidden_mask,
    )


def _metax_moe_sum_block_size(hidden_size: int) -> int:
    if hidden_size <= 256:
        return 256
    if hidden_size <= 512:
        return 512
    return 1024


def moe_sum(
    input: torch.Tensor,
    output: torch.Tensor,
    router_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    num_experts: int | None = None,
    *,
    full_row: bool = False,
):
    """Use a statically-unrolled reduction for contiguous Qwen MoE outputs.

    ``topk_ids`` optionally masks padded/invalid routes (``route < 0`` or
    ``route >= num_experts``) so uninitialized GEMM2 slots for skipped routes
    never enter the reduction, even when they contain NaN.
    """
    logger.debug("GEMS_METAX MOE_SUM")
    num_tokens, topk, hidden_size = input.shape
    if topk_ids is not None:
        if topk_ids.shape != input.shape[:2]:
            raise ValueError("moe_sum requires one expert ID per routed slot")
        if topk_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("moe_sum expert IDs must be int32 or int64")
        if topk_ids.device != input.device:
            raise ValueError("moe_sum expert IDs must match the input device")
        if num_experts is None or num_experts <= 0:
            raise ValueError("moe_sum requires a positive num_experts with topk_ids")
    if (
        topk not in _QWEN_TOPKS
        or hidden_size not in _QWEN_HIDDEN_SIZES
        or not input.is_contiguous()
        or not output.is_contiguous()
    ):
        assert router_weights is None
        if topk_ids is None:
            return generic_moe_sum(input, output)
        # The generic kernel masks route < 0 only; an identity map also
        # rejects out-of-range positive ids.
        expert_map = torch.arange(num_experts, dtype=torch.int32, device=input.device)
        return generic_moe_sum(input, output, topk_ids, expert_map)
    if router_weights is not None:
        assert router_weights.shape == input.shape[:2]
        router_weights_strides = router_weights.stride()
    else:
        router_weights_strides = (0, 0)
    if topk_ids is not None:
        topk_ids_strides = topk_ids.stride()
    else:
        topk_ids_strides = (0, 0)

    logger.debug("GEMS_METAX QWEN MOE SUM")
    use_qwen3_5_launch = topk == 10
    block_size = 256 if use_qwen3_5_launch else _metax_moe_sum_block_size(hidden_size)
    # One full row per CTA avoids loading the same IDs and weights twice.
    if full_row:
        block_size = 2048
    grid = (num_tokens, triton.cdiv(hidden_size, block_size))
    launch_kwargs = {"num_warps": 4 if use_qwen3_5_launch or full_row else 8}
    if use_qwen3_5_launch:
        launch_kwargs["num_stages"] = 1
    _qwen_moe_sum_kernel[grid](
        input,
        output,
        input if router_weights is None else router_weights,
        router_weights_strides[0],
        router_weights_strides[1],
        input if topk_ids is None else topk_ids,
        topk_ids_strides[0],
        topk_ids_strides[1],
        0 if num_experts is None else num_experts,
        num_tokens,
        hidden_size,
        TOPK=topk,
        APPLY_ROUTER_WEIGHT=router_weights is not None,
        MASKED=topk_ids is not None,
        BLOCK_SIZE=block_size,
        **launch_kwargs,
    )
