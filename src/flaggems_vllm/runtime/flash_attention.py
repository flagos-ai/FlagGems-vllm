# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl


def validate_fa2_features(
    *,
    dropout_p,
    return_attn_probs,
    fa3_inputs,
    num_splits,
    cp_world_size,
    cp_rank,
    fa_version,
):
    if dropout_p != 0 or return_attn_probs:
        raise NotImplementedError("Dropout and attention probabilities are unsupported")
    if any(value is not None for value in fa3_inputs):
        raise NotImplementedError("FA3 auxiliary inputs are unsupported")
    if num_splits != 0 or cp_world_size != 1 or cp_rank != 0 or fa_version != 2:
        raise NotImplementedError(
            "Explicit splits, context parallel and FA3 are unsupported"
        )


def fa2_options(q, window_size, softmax_scale, softcap):
    window = (-1, -1) if window_size is None else tuple(window_size)
    if len(window) != 2 or any(not isinstance(x, int) or x < -1 for x in window):
        raise ValueError("window_size must contain two integers >= -1")
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else float(softmax_scale)
    softcap = float(softcap)
    if not math.isfinite(scale) or not math.isfinite(softcap) or softcap < 0:
        raise ValueError("Scale must be finite and softcap finite/nonnegative")
    return window, scale, softcap


def validate_inputs(
    q,
    k,
    v,
    cuq,
    cuk,
    usedk,
    table,
    out,
    alibi,
    maxq,
    maxk,
    *,
    vendor,
    device_type,
    reject_grad=False,
):
    if q.device.type != device_type:
        raise ValueError(f"{vendor} FlashAttention requires {device_type} tensors")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError(f"{vendor} FlashAttention supports FP16 and BF16")
    if q.ndim != 3 or k.ndim != (4 if table is not None else 3):
        raise ValueError("Invalid query or KV rank")
    if k.shape != v.shape or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Q/K/V must have matching dtype and K/V shape")
    for tensor in (q, k, v):
        if reject_grad and tensor.requires_grad:
            raise NotImplementedError(f"{vendor} FlashAttention is inference-only")
        if tensor.device != q.device:
            raise ValueError("Q/K/V must use the same device")
        if tensor.stride(-1) != 1:
            raise NotImplementedError("Last dimension must have stride one")
    if q.shape[-1] != k.shape[-1] or not 0 < q.shape[-1] <= 256 or q.shape[-1] % 8:
        raise ValueError("Head dimensions must match and be multiples of 8 up to 256")
    if k.shape[-2] == 0 or q.shape[1] == 0 or q.shape[1] % k.shape[-2]:
        raise ValueError("KV heads must divide query heads")
    if not isinstance(maxq, int) or not isinstance(maxk, int) or min(maxq, maxk) < 0:
        raise ValueError("Maximum sequence lengths must be nonnegative Python integers")
    if q.shape[0] and maxq == 0:
        raise ValueError("Nonempty query requires a positive maximum length")
    if cuq is None or cuq.ndim != 1 or cuq.numel() < 1:
        raise ValueError("cu_seqlens_q must contain batch_size + 1 entries")
    batch = cuq.numel() - 1
    if q.shape[0] and batch == 0:
        raise ValueError("Nonempty query requires at least one sequence")
    if table is not None:
        if cuk is not None or usedk is None:
            raise ValueError("Paged KV requires seqused_k and no cu_seqlens_k")
        if k.shape[1] == 0 or table.ndim != 2 or table.shape[0] != batch:
            raise ValueError("Invalid page table or page size")
        if table.shape[1] * k.shape[1] < maxk or usedk.shape != (batch,):
            raise ValueError("Page table capacity or seqused_k shape is invalid")
    elif cuk is None or usedk is not None or cuk.shape != (batch + 1,):
        raise ValueError("Nonpaged KV requires cu_seqlens_k and no seqused_k")
    for tensor in (cuq, cuk, usedk, table):
        if tensor is not None and (
            tensor.device != q.device
            or tensor.dtype != torch.int32
            or (tensor.ndim == 1 and not tensor.is_contiguous())
            or tensor.stride(-1) != 1
        ):
            raise ValueError("Sequence metadata must be int32 on the query device")
    if out is not None:
        if (
            out.shape != q.shape
            or out.dtype != q.dtype
            or out.device != q.device
            or out.stride(-1) != 1
            or not out.is_contiguous()
        ):
            raise ValueError("out must be contiguous with the query shape/dtype/device")

        for tensor in (q, k, v):
            if (
                out.numel()
                and tensor.numel()
                and (
                    out.untyped_storage().data_ptr()
                    == tensor.untyped_storage().data_ptr()
                )
            ):
                raise ValueError("out must not alias Q/K/V storage")
    if alibi is not None and (
        alibi.shape not in ((q.shape[1],), (batch, q.shape[1]))
        or alibi.dtype != torch.float32
        or alibi.device != q.device
        or alibi.stride(-1) != 1
    ):
        raise ValueError("ALiBi must be FP32 with shape [Hq] or [batch,Hq]")


@dataclass(frozen=True)
class AttentionPlan:
    family: str
    block_m: int = 0
    block_n: int = 0
    num_warps: int = 4
    num_stages: int = 1
    num_splits: int = 1
    head_pack: int = 1


def split_workspace_bytes(total_q, heads, dim, splits=1):
    return splits * total_q * heads * (dim + 1) * 4


@triton.jit
def packed_query_rows(row, head, PACK: tl.constexpr, GROUPS: tl.constexpr):
    return row // PACK, head * PACK + row % PACK, head * PACK // GROUPS


@triton.jit
def dot_last_dim(q, k, AXIS: tl.constexpr):
    return tl.sum(q.to(tl.float32) * k.to(tl.float32), AXIS)


@triton.jit
def norm_score_bound(qnorm, knorm, scale, SQUARED: tl.constexpr):
    if SQUARED:
        return qnorm * knorm * (scale * scale)
    return tl.sqrt(qnorm * knorm) * tl.abs(scale)


@triton.jit
def online_softmax_step(scores, maximum, denominator):
    new_maximum = tl.maximum(maximum, tl.max(scores, 1))
    safe_maximum = tl.where(new_maximum == -float("inf"), 0.0, new_maximum)
    alpha = tl.exp2(maximum - safe_maximum)
    probabilities = tl.exp2(scores - safe_maximum[:, None])
    return (
        probabilities,
        alpha,
        new_maximum,
        denominator * alpha + tl.sum(probabilities, 1),
    )


@triton.jit
def split_lse_weights(lse, active, FINITE_ONLY: tl.constexpr):
    if FINITE_ONLY:
        active = active & (lse > -float("inf")) & (lse < float("inf"))
        maximum = tl.max(tl.where(active, lse, -float("inf")), 0)
    else:
        maximum = tl.max(lse, 0)
    safe_maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    if FINITE_ONLY:
        weights = tl.exp(tl.where(active, lse - safe_maximum, -float("inf")))
    else:
        weights = tl.exp(lse - safe_maximum)
    denominator = tl.sum(weights, 0)
    return weights, denominator, safe_maximum, active
