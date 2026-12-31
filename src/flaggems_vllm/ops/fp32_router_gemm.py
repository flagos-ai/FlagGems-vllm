# SPDX-License-Identifier: Apache-2.0
"""FP32 MiniMax-M3 router GEMM through FlagGems, without vLLM extensions.

Import before torch.compile / CUDA graph warmup. BF16 activations are converted
to FP32 on load; router weights and returned logits stay FP32. No bias is
applied here. Unsupported dimensions or larger batches are explicitly rejected.
"""

import functools

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend import register_op_wrapper
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils.triton_version_utils import has_tle_range_reorder

# FlagTree reorder-loop-loads: with few rows the grid is 128 experts x 1..2
# programs and the K loop is latency bound. The loop is unrolled and, for the
# smallest bf16 batches, `tle.range(..., reorder=k)` also issues the loads of the
# next k blocks before the current fma; the (unroll, k) pair per (M, dtype) bucket
# is in _loop_schedule. Upstream Triton compiles the plain loop as before.
if has_tle_range_reorder(3, 6, 0):
    import triton.experimental.tle.language as tle

    _HAS_REORDER_LOOP_LOADS = True
else:
    tle = None
    _HAS_REORDER_LOOP_LOADS = False


def supports_fp32_router_gemm(hidden_size, num_experts, input_dtype, weight_dtype):
    """Metadata predicate for the model dimensions validated by this adapter."""
    return (
        (hidden_size, num_experts) == (6144, 128)
        and input_dtype in (torch.bfloat16, torch.float32)
        and weight_dtype == torch.float32
    )


def _check(input, router_weight):
    if input.ndim != 2 or router_weight.ndim != 2:
        raise ValueError("FP32 router GEMM requires 2D input and router_weight")
    if input.device.type != "cuda" or router_weight.device != input.device:
        raise ValueError("FP32 router input and weight must share a CUDA device")
    if input.shape[1] != router_weight.shape[1]:
        raise ValueError("FP32 router input and weight hidden dimensions must match")
    if not supports_fp32_router_gemm(
        input.shape[1], router_weight.shape[0], input.dtype, router_weight.dtype
    ):
        raise NotImplementedError(
            "FP32 router GEMM supports MiniMax-M3 [M,6144] input in BF16/FP32 "
            "and [128,6144] FP32 weight"
        )
    if input.shape[0] > 32:
        raise NotImplementedError("FP32 router specialization supports M<=32")


@triton.jit
def _router_step(
    input_ptr,
    weight_ptr,
    rows,
    offsets_k,
    start,
    M,
    H,
    expert,
    input_stride_m,
    input_stride_k,
    weight_stride_e,
    weight_stride_k,
    accumulator,
):
    cols = start + offsets_k
    x = tl.load(
        input_ptr + rows[:, None] * input_stride_m + cols[None, :] * input_stride_k,
        mask=(rows[:, None] < M) & (cols[None, :] < H),
        other=0.0,
    ).to(tl.float32)
    weight = tl.load(
        weight_ptr + expert * weight_stride_e + cols * weight_stride_k,
        mask=cols < H,
        other=0.0,
    )
    return tl.fma(x, weight[None, :], accumulator)


@libentry()
@triton.jit
def _router_kernel(
    input_ptr,
    weight_ptr,
    output_ptr,
    M,
    E: tl.constexpr,
    H: tl.constexpr,
    input_stride_m: tl.constexpr,
    input_stride_k: tl.constexpr,
    weight_stride_e: tl.constexpr,
    weight_stride_k: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    LOOP_UNROLL: tl.constexpr,
    REORDER: tl.constexpr,
):
    # REORDER = k > 0: prefetch k blocks ahead (tle.range); 0: no hint.
    expert = tl.program_id(0)
    rows = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_k = tl.arange(0, BLOCK_K)
    accumulator = tl.full((BLOCK_M, BLOCK_K), 0.0, tl.float32)
    if REORDER > 0:
        for start in tle.range(
            0, H, BLOCK_K, loop_unroll_factor=LOOP_UNROLL, reorder=REORDER
        ):
            accumulator = _router_step(
                input_ptr,
                weight_ptr,
                rows,
                offsets_k,
                start,
                M,
                H,
                expert,
                input_stride_m,
                input_stride_k,
                weight_stride_e,
                weight_stride_k,
                accumulator,
            )
    elif LOOP_UNROLL > 1:
        for start in tl.range(0, H, BLOCK_K, loop_unroll_factor=LOOP_UNROLL):
            accumulator = _router_step(
                input_ptr,
                weight_ptr,
                rows,
                offsets_k,
                start,
                M,
                H,
                expert,
                input_stride_m,
                input_stride_k,
                weight_stride_e,
                weight_stride_k,
                accumulator,
            )
    else:
        for start in range(0, H, BLOCK_K):
            accumulator = _router_step(
                input_ptr,
                weight_ptr,
                rows,
                offsets_k,
                start,
                M,
                H,
                expert,
                input_stride_m,
                input_stride_k,
                weight_stride_e,
                weight_stride_k,
                accumulator,
            )
    logits = tl.sum(accumulator, axis=1)
    tl.store(output_ptr + rows * E + expert, logits, mask=rows < M)


def _launch(
    input, router_weight, *, block_m, block_k, num_warps, loop_unroll=1, reorder=0
):
    output = torch.empty(
        (input.shape[0], router_weight.shape[0]),
        dtype=torch.float32,
        device=input.device,
    )
    with torch_device_fn.device(input.device):
        _router_kernel[(router_weight.shape[0], triton.cdiv(input.shape[0], block_m))](
            input,
            router_weight,
            output,
            input.shape[0],
            router_weight.shape[0],
            input.shape[1],
            input.stride(0),
            input.stride(1),
            router_weight.stride(0),
            router_weight.stride(1),
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            LOOP_UNROLL=loop_unroll,
            REORDER=reorder,
            num_warps=num_warps,
            num_stages=1,
        )
    return output


def _is_nvidia_h800(device_index: int | None) -> bool:
    """Whether the active device is a non-MIG NVIDIA H800.

    H20 and H800 are both SM90, so compute capability alone cannot distinguish
    them. Cache by device index because a node can mix GPU models.
    """
    if device_index is None:
        device_index = torch_device_fn.current_device()
    return _is_nvidia_h800_by_index(device_index)


@functools.lru_cache(maxsize=None)
def _is_nvidia_h800_by_index(device_index: int) -> bool:
    props = torch.cuda.get_device_properties(device_index)
    name_tokens = props.name.replace("_", " ").replace("-", " ").upper().split()
    return (
        (props.major, props.minor) == (9, 0)
        and "H800" in name_tokens
        and "MIG" not in name_tokens
    )


def _loop_schedule(m, dtype, *, is_h800: bool = False):
    """(loop_unroll, prefetch distance) for the K loop of the (m, dtype) launch bucket.

    The K loop has 6 iterations at block_k=1024 (12 at 512), so unroll 6 is a full
    unroll, except bf16 M=16 where unroll 2 is 11% faster and 3 or 6 are slower.
    Measured with CUDA graphs on H20, M=1..32, bit-exact against the plain loop:
    unrolling gains 4-30% over the plain loop for most M; for bf16 M=2..4 the prefetch
    (reorder=1) adds up to 8 points on top. Buckets whose best gain is under 3%, or that
    the unroll slows down (fp32 M=17..18), keep the plain loop. Without the FlagTree
    hint the plain loop is used everywhere, as on upstream Triton. H800 also
    overrides the H20 schedule for bf16 M=5..12, bf16 M=16, fp32 M=1, and fp32
    M>24. In particular, unroll=3 increases register and instruction pressure
    for fp32 M>24 and is consistently slower than the original implementation.
    """
    if not _HAS_REORDER_LOOP_LOADS:
        return 1, 0
    if dtype == torch.bfloat16:
        if 2 <= m <= 4:
            return 6, 1
        if 5 <= m <= 12:
            return (6, 1) if is_h800 else (6, 0)
        if m == 16:
            return (6, 0) if is_h800 else (2, 0)
        if m >= 17:
            return 6, 0
        return 1, 0
    if m == 1:
        return (3, 0) if is_h800 else (1, 0)
    if 17 <= m <= 18:
        return 1, 0
    if is_h800 and m > 24:
        return 1, 0
    if m <= 11 or 19 <= m <= 24:
        return 6, 0
    return 3, 0


def _launch_fp32_router_gemm(
    input: torch.Tensor, router_weight: torch.Tensor
) -> torch.Tensor:
    _check(input, router_weight)
    if input.shape[0] == 0:
        return torch.empty(
            (0, router_weight.shape[0]), dtype=torch.float32, device=input.device
        )
    # Fixed launch metadata; no runtime tuning or unordered atomic reductions.
    m = input.shape[0]
    if m == 1:
        block_m, block_k = 1, 256
    elif input.dtype == torch.float32:
        block_m, block_k = min(triton.next_power_of_2(m), 4), 1024
    elif m <= 4:
        block_m, block_k = triton.next_power_of_2(m), 1024
    elif m <= 8:
        block_m, block_k = 4, 1024
    elif m <= 16:
        block_m, block_k = 8, 1024
    else:
        block_m, block_k = 16, 512
    loop_unroll, reorder = _loop_schedule(
        m, input.dtype, is_h800=_is_nvidia_h800(input.device.index)
    )
    return _launch(
        input,
        router_weight,
        block_m=block_m,
        block_k=block_k,
        num_warps=4,
        loop_unroll=loop_unroll,
        reorder=reorder,
    )


@torch.library.custom_op("flaggems_vllm::fp32_router_gemm", mutates_args=())
def _fp32_router_gemm_op(
    input: torch.Tensor, router_weight: torch.Tensor
) -> torch.Tensor:
    return _fp32_router_gemm_impl.implementation(input, router_weight)


@_fp32_router_gemm_op.register_fake
def _fp32_router_gemm_fake(input, router_weight):
    _check(input, router_weight)
    return torch.empty(
        (input.shape[0], router_weight.shape[0]),
        dtype=torch.float32,
        device=input.device,
    )


def fp32_router_gemm(input, router_weight):
    """Fresh FP32 [M,128] logits for input [M,6144], weight [128,6144]."""
    return _fp32_router_gemm_op(input, router_weight)


_fp32_router_gemm_impl = register_op_wrapper(fp32_router_gemm, _launch_fp32_router_gemm)
