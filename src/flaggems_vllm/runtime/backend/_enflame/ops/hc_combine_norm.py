# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical HC combine and grouped RMSNorm with a portable Triton kernel."""

from math import gcd
from numbers import Integral

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

# The numeric dtypes verified against the pinned vLLM 0.32 native operator.
# Each input has its own dtype; all arithmetic is FP32, including FP64 inputs.
_SUPPORTED_DTYPES = frozenset(
    (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.uint16,
        torch.int32,
        torch.uint32,
        torch.int64,
        torch.uint64,
        torch.bool,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    )
)


def _prepare_hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    hc_count: int,
):
    """Validate metadata and allocate outputs for generic and backend kernels.

    Return (combined, normalized, SPEC) where SPEC contains
    (N, H, HC, stride_residual, stride_block, stride_logits, weight_shared, has_logits).
    Epsilon is a separate kernel argument and has no positivity restriction.
    """
    tensors = (residual, block_output, norm_weight)
    matrices = (residual, block_output)
    if injection_logits is not None:
        tensors += (injection_logits,)
        matrices += (injection_logits,)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError(
            "hc_combine_norm requires tensors and optional injection logits"
        )
    if any(tensor.layout != torch.strided for tensor in tensors):
        raise NotImplementedError("hc_combine_norm requires strided tensors")
    if any(tensor.ndim != 2 for tensor in matrices):
        raise ValueError("residual, block_output and injection_logits must be 2-D")
    if not isinstance(hc_count, Integral):
        raise TypeError("hc_count must be an integer")
    hc_count = int(hc_count)
    if hc_count <= 0:
        raise ValueError("hc_count must be positive")
    n, width = residual.shape
    if width == 0 or width % hc_count:
        raise ValueError("residual width must be positive and divisible by hc_count")
    hidden = width // hc_count
    if block_output.shape != (n, hidden):
        raise ValueError("block_output must have shape (N, H)")
    if injection_logits is not None and injection_logits.shape != (n, hc_count):
        raise ValueError("injection_logits must have shape (N, hc_count)")
    if any(tensor.stride(1) != 1 for tensor in matrices):
        raise ValueError("residual, block_output and logits require unit inner stride")
    if not norm_weight.is_contiguous() or norm_weight.numel() not in (hidden, width):
        raise ValueError(
            "norm_weight must be contiguous with H or hc_count * H elements"
        )
    if any(tensor.dtype not in _SUPPORTED_DTYPES for tensor in tensors):
        raise NotImplementedError(
            "hc_combine_norm input dtype is unsupported by native vLLM"
        )
    device = residual.device
    if any(tensor.device != device for tensor in tensors[1:]):
        raise ValueError("hc_combine_norm inputs must be on the same device")
    if device.type in ("cpu", "meta"):
        raise NotImplementedError("hc_combine_norm requires accelerator tensors")
    output = torch.empty((n, width), dtype=residual.dtype, device=device)
    normalized = torch.empty((n, width), dtype=residual.dtype, device=device)
    spec = (
        n,
        hidden,
        hc_count,
        residual.stride(0),
        block_output.stride(0),
        injection_logits.stride(0) if injection_logits is not None else 0,
        norm_weight.numel() == hidden,
        injection_logits is not None,
    )
    return output, normalized, spec


def _prune_hc_combine_norm_configs(configs, named_args, **kwargs):
    """Preserve backend reduction order and compatible store layouts."""
    args = {**named_args, **kwargs}
    native_layout = runtime.device.vendor_name in ("metax", "ascend") or (
        args["EPS"] < 0 and runtime.device.vendor_name in ("hygon", "mthreads", "thead")
    )
    if named_args["O"].dtype.is_floating_point and not native_layout:
        return configs
    return [
        config
        for config in configs
        if config.kwargs.get("BLOCK_H") == 512 and config.num_warps == 4
    ]


def _native_reduction_vector(residual, block_output, norm_weight, hidden):
    """Match native JIT alignment: runtime strides/pointers specialize at 16 only."""
    output_alignment = 16 if residual.shape[1] % 16 == 0 else 1
    widths = [gcd(hidden, 16 // residual.element_size(), output_alignment)]
    for tensor, branch_stride, row_stride in (
        (residual, hidden, residual.stride(0)),
        (block_output, 0, block_output.stride(0)),
        (norm_weight, 0 if norm_weight.numel() == hidden else hidden, 0),
    ):
        vector = 16 // tensor.element_size() if tensor.data_ptr() % 16 == 0 else 1
        row_alignment = 16 if row_stride % 16 == 0 else 1
        widths.append(gcd(vector, branch_stride, row_alignment))
    return min(max(widths), 4 * triton.next_power_of_2(triton.cdiv(hidden, 512)))


@triton.jit
def _pick_component(
    rounded,
    j: tl.constexpr,
    TILES: tl.constexpr,
    LANES: tl.constexpr,
    LOCAL: tl.constexpr,
    VECTOR: tl.constexpr,
):
    # GCU lacks tl.gather and miscompiles layout permutations; use masked sums.
    CHUNKS: tl.constexpr = LOCAL // VECTOR
    if CHUNKS == 1:
        values = tl.reshape(rounded, (TILES, LANES, VECTOR))
        index = tl.arange(0, VECTOR)
        return tl.sum(tl.where(index[None, None, :] == j, values, 0.0), axis=2)
    values = tl.reshape(rounded, (TILES, CHUNKS, LANES, VECTOR))
    chunk: tl.constexpr = j // VECTOR
    within: tl.constexpr = j % VECTOR
    chunk_index = tl.arange(0, CHUNKS)
    within_index = tl.arange(0, VECTOR)
    selected = tl.where(
        (chunk_index[None, :, None, None] == chunk)
        & (within_index[None, None, None, :] == within),
        values,
        0.0,
    )
    return tl.sum(tl.sum(selected, axis=3), axis=1)


@triton.jit
def _native_square_sum(
    rounded, H: tl.constexpr, VECTOR: tl.constexpr, USE_SPLIT: tl.constexpr = False
):
    # Preserve native FP32 rounding when negative epsilon cancels the mean square.
    TILES: tl.constexpr = triton.next_power_of_2(triton.cdiv(H, 512))
    LANES: tl.constexpr = min(128, 512 // VECTOR)
    LOCAL: tl.constexpr = 512 // LANES
    WARPS: tl.constexpr = LANES // 32
    GROUPS: tl.constexpr = max(1, VECTOR // 4)
    x1 = _pick_component(rounded, 1, TILES, LANES, LOCAL, VECTOR)
    sums = x1 * x1
    x0 = _pick_component(rounded, 0, TILES, LANES, LOCAL, VECTOR)
    sums = tl.fma(x0, x0, sums)
    for index in tl.static_range(2, LOCAL):
        value = _pick_component(rounded, index, TILES, LANES, LOCAL, VECTOR)
        sums = tl.fma(value, value, sums)
    sums = tl.reshape(sums, (TILES, WARPS, 32))
    for step in tl.static_range(5):
        sums = tl.sum(tl.reshape(sums, (TILES, WARPS, 2, 16 >> step)), axis=2)
    sums = tl.reshape(sums, (TILES, WARPS))
    for step in tl.static_range((2 if WARPS == 4 else 1 if WARPS == 2 else 0)):
        sums = tl.sum(tl.reshape(sums, (TILES, 2, WARPS >> (step + 1))), axis=1)
    sums = tl.reshape(sums, (TILES,))
    # GCU lacks tl.gather; mask-reduce tiles in native sequential group order.
    tile_ids = tl.arange(0, TILES)
    if GROUPS == 1:
        total = tl.sum(tl.where(tile_ids == 0, sums, 0.0), axis=0)
        for tile in tl.static_range(1, TILES):
            total = total + tl.sum(tl.where(tile_ids == tile, sums, 0.0), axis=0)
        return total
    if GROUPS == 2:
        total0 = tl.sum(tl.where(tile_ids == 0, sums, 0.0), axis=0)
        total1 = tl.sum(tl.where(tile_ids == 1, sums, 0.0), axis=0)
        for tile in tl.static_range(2, TILES, 2):
            total0 = total0 + tl.sum(tl.where(tile_ids == tile, sums, 0.0), axis=0)
            total1 = total1 + tl.sum(tl.where(tile_ids == tile + 1, sums, 0.0), axis=0)
        return total0 + total1
    total0 = tl.sum(tl.where(tile_ids == 0, sums, 0.0), axis=0)
    total1 = tl.sum(tl.where(tile_ids == 1, sums, 0.0), axis=0)
    total2 = tl.sum(tl.where(tile_ids == 2, sums, 0.0), axis=0)
    total3 = tl.sum(tl.where(tile_ids == 3, sums, 0.0), axis=0)
    for tile in tl.static_range(4, TILES, 4):
        total0 = total0 + tl.sum(tl.where(tile_ids == tile, sums, 0.0), axis=0)
        total1 = total1 + tl.sum(tl.where(tile_ids == tile + 1, sums, 0.0), axis=0)
        total2 = total2 + tl.sum(tl.where(tile_ids == tile + 2, sums, 0.0), axis=0)
        total3 = total3 + tl.sum(tl.where(tile_ids == tile + 3, sums, 0.0), axis=0)
    return (total0 + total2) + (total1 + total3)


@triton.jit
def _decode_fp8_scalar(raw, E4M3: tl.constexpr):
    # Scalar fp8-to-fp32 casts lower to an invalid llvm.fpext on i8 on GCU.
    bits = raw.to(tl.int32)
    negative = (bits & 0x80) != 0
    if E4M3:
        exponent = (bits >> 3) & 0xF
        mantissa = bits & 0x7
        normal_bits = (
            ((bits & 0x80) << 24) | ((exponent + 120) << 23) | (mantissa << 20)
        )
        subnormal = mantissa.to(tl.float32) * (2.0**-9)
        value = tl.where(
            exponent == 0,
            tl.where(negative, -subnormal, subnormal),
            normal_bits.to(tl.float32, bitcast=True),
        )
        return tl.where((exponent == 15) & (mantissa == 7), float("nan"), value)
    exponent = (bits >> 2) & 0x1F
    mantissa = bits & 0x3
    normal_bits = ((bits & 0x80) << 24) | ((exponent + 112) << 23) | (mantissa << 21)
    inf_bits = ((bits & 0x80) << 24) | 0x7F800000
    subnormal = mantissa.to(tl.float32) * (2.0**-16)
    value = tl.where(
        exponent == 0,
        tl.where(negative, -subnormal, subnormal),
        normal_bits.to(tl.float32, bitcast=True),
    )
    value = tl.where(
        (exponent == 31) & (mantissa == 0),
        inf_bits.to(tl.float32, bitcast=True),
        value,
    )
    return tl.where((exponent == 31) & (mantissa != 0), float("nan"), value)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("hc_combine_norm"),
    prune_configs_by={"early_config_prune": _prune_hc_combine_norm_configs},
    key=["SPEC", "EPS", "NATIVE_VEC"],
    strategy=[repr, lambda eps: eps < 0, repr],
    rep=20,
    use_cuda_graph=False,
)
@triton.jit
def _hc_combine_norm_kernel(
    R,
    B,
    I,
    W,
    O,
    Y,
    SPEC: tl.constexpr,
    EPS: tl.constexpr,
    NATIVE_VEC: tl.constexpr,
    USE_SPLIT: tl.constexpr,
    SINGLE_ROW: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    H: tl.constexpr = SPEC[1]
    HC: tl.constexpr = SPEC[2]
    SR: tl.constexpr = SPEC[3]
    SB: tl.constexpr = SPEC[4]
    SI: tl.constexpr = SPEC[5]
    SHARED: tl.constexpr = SPEC[6]
    HAS_LOGITS: tl.constexpr = SPEC[7]
    if EPS < 0:
        TILE_H: tl.constexpr = 512
        TILES: tl.constexpr = triton.next_power_of_2(triton.cdiv(H, 512))
    elif O.dtype.element_ty.is_floating():
        # CANN can overwrite adjacent groups with fully masked 2-D store rows.
        TILE_H: tl.constexpr = triton.next_power_of_2(H) if SINGLE_ROW else BLOCK_H
        TILES: tl.constexpr = triton.next_power_of_2(triton.cdiv(H, TILE_H))
    else:
        tl.static_assert(
            BLOCK_H == 512, "Integer outputs require native reduction tile"
        )
        # NaN injection may cast masked combine lanes to nonzero integer/bool
        # values. Native includes those lanes in RMS, so preserve its padded
        # extent even when autotuning a different tile decomposition.
        NATIVE_EXTENT: tl.constexpr = 512 * triton.next_power_of_2(triton.cdiv(H, 512))
        TILE_H: tl.constexpr = min(BLOCK_H, NATIVE_EXTENT)
        TILES: tl.constexpr = NATIVE_EXTENT // TILE_H

    pid = tl.program_id(0).to(tl.int64)
    row = pid // HC
    branch = pid % HC
    columns = tl.arange(0, TILES)[:, None] * TILE_H + tl.arange(0, TILE_H)[None, :]
    mask = columns < H
    offsets = branch * H + columns
    residual = tl.load(R + row * SR + offsets, mask, other=0.0).to(tl.float32)
    block = tl.load(B + row * SB + columns, mask, other=0.0).to(tl.float32)
    if HAS_LOGITS:
        if I.dtype.element_ty.is_fp8():
            raw = tl.load(I.to(tl.pointer_type(tl.uint8)) + row * SI + branch)
            logit = _decode_fp8_scalar(raw, I.dtype.element_ty.is_fp8e4nv())
        else:
            logit = tl.load(I + row * SI + branch).to(tl.float32)
        gate = 2.0 * tl.sigmoid(logit / HC)
        block = block * gate
    combined = (residual + block).to(O.dtype.element_ty)
    weight_offsets = columns if SHARED else offsets
    if not HAS_LOGITS:
        weight = tl.load(W + weight_offsets, mask, other=0.0).to(tl.float32)
    tl.store(O + row * HC * H + offsets, combined, mask)

    # The materialized residual dtype is a mandatory rounding boundary.
    rounded = combined.to(tl.float32)
    if EPS < 0 and NATIVE_VEC:
        sum_sq = _native_square_sum(rounded, H, NATIVE_VEC, USE_SPLIT)
    else:
        sum_sq = tl.sum(tl.sum(rounded * rounded, axis=1), axis=0)
    if EPS < 0 and not NATIVE_VEC:
        # Preserve native division lowering instead of a rounded reciprocal.
        inverse_rms = tl.rsqrt(sum_sq / H + EPS)
    else:
        # Scalar tl.fma emits an unlinkable tops_fma_fp32 call on GCU.
        zero_vec = (
            tl.where(rounded == rounded, tl.minimum(tl.abs(rounded), 1.0), 0.0) * 0.0
        )
        sum_sq_vec = zero_vec + sum_sq
        inverse_rms = tl.rsqrt(tl.fma(sum_sq_vec, 1.0 / H, EPS))
    if HAS_LOGITS:
        weight = tl.load(W + weight_offsets, mask, other=0.0).to(tl.float32)
    normalized = rounded * inverse_rms
    normalized = tl.fma(normalized, weight, normalized)
    tl.store(Y + row * HC * H + offsets, normalized, mask)


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine HC branches and normalize the rounded result independently.

    Residual, block output and optional logits are 2-D with unit inner strides
    and arbitrary row strides. None logits apply the block with unit weight.
    Norm weights are contiguous, shared or per-branch, and may have any rank.
    Numeric input dtypes may differ. Both fresh outputs
    have residual's shape, dtype and device. Epsilon may be negative, zero or nonfinite.
    This is a forward inference operation; no backward is provided.
    """
    output, normalized, spec = _prepare_hc_combine_norm(
        residual, block_output, injection_logits, norm_weight, hc_count
    )
    if spec[0] == 0:
        return output, normalized
    native_vector = (
        _native_reduction_vector(residual, block_output, norm_weight, spec[1])
        if eps < 0 and runtime.device.vendor_name not in ("hygon", "mthreads", "metax")
        else 0
    )
    with runtime.torch_device_fn.device(residual.device):
        _hc_combine_norm_kernel[(spec[0] * spec[2],)](
            residual,
            block_output,
            injection_logits,
            norm_weight,
            output,
            normalized,
            SPEC=spec,
            EPS=eps,
            NATIVE_VEC=native_vector,
            USE_SPLIT=True,
            SINGLE_ROW=runtime.device.vendor_name == "ascend",
        )
    return output, normalized


__all__ = ["hc_combine_norm"]
