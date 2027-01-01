# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Triton Marlin W4A16 GEMM for T-Head PPU."""

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

# vLLM scalar type IDs for unsigned INT4 and bias-8 UINT4.
UINT4_ID = (4 << 8) | (1 << 50)
UINT4B8_ID = (4 << 8) | (8 << 17) | (1 << 50)

_M_TILE = 16
_N_TILE = 64
_K_TILE = 16
_GROUP_SIZE = 128


@triton.jit
def _marlin_scale_column(col, SINGLE: tl.constexpr):
    if SINGLE:
        # vLLM's single-group scales and bias use a 32-column permutation.
        local = col % 32
        return col // 32 * 32 + (local % 8 // 2) * 8 + (local // 8) * 2 + local % 2
    local = col % 64
    return col // 64 * 64 + (local % 8) * 8 + local // 8


@triton.jit
def _marlin_bias_column(col, NATIVE_LAYOUT: tl.constexpr):
    if NATIVE_LAYOUT:
        return _marlin_scale_column(col, True)
    return col


@triton.jit
def _marlin_weight_shift(k, n, NATIVE_LAYOUT: tl.constexpr):
    k_half = (k // 8) % 2
    n_half = (n // 8) % 2
    if NATIVE_LAYOUT:
        return (16 * (k % 2) + 4 * k_half)[:, None] + (8 * n_half)[None, :]
    return (16 * (k % 2) + 8 * k_half)[:, None] + (4 * n_half)[None, :]


@triton.jit
def _marlin_zero_point(zp_ptr, group, column, size_n, mask):
    # AWQ always uses the 64-column permutation, followed by INT4 interleaving.
    physical = _marlin_scale_column(column, False)
    slot = physical % 8
    shift = 4 * (slot // 2 + 4 * (slot % 2))
    packed = tl.load(zp_ptr + group * (size_n // 8) + physical // 8, mask, 0)
    return ((packed.to(tl.uint32) >> shift) & 15).to(tl.int32)


@libentry()
@triton.jit(do_not_specialize=["size_m"])
def _marlin_gemm_w4a16_kernel(
    a_ptr,
    b_q_ptr,
    b_scales_ptr,
    bias_ptr,
    zp_ptr,
    g_idx_ptr,
    perm_ptr,
    c_ptr,
    size_m,
    size_n,
    size_k: tl.constexpr,
    size_g,
    num_groups,
    stride_am,
    NATIVE_LAYOUT: tl.constexpr,
    SINGLE_SCALE: tl.constexpr,
    HAS_ZP: tl.constexpr,
    ACT_ORDER: tl.constexpr,
    INDEXED_GROUPS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_UNROLL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < size_m
    kk = tl.arange(0, BLOCK_K)
    n_loc = rn % 64

    # Each 16x64 tile occupies 128 words in the input layout.
    waddr = (
        4 * (((n_loc % 8) * 4)[None, :] + ((kk % 8) // 2)[:, None])
        + (n_loc // 16)[None, :]
    )
    weight_offsets = (
        (kk // 16)[:, None] * (2 * size_n) + (rn // 64)[None, :] * 128 + waddr
    )
    shift = _marlin_weight_shift(kk, n_loc, NATIVE_LAYOUT)
    scale_columns = _marlin_scale_column(rn, SINGLE_SCALE)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in tl.range(0, size_k // BLOCK_K, loop_unroll_factor=K_UNROLL):
        packed = tl.load(b_q_ptr + kb * (BLOCK_K // 16) * (2 * size_n) + weight_offsets)
        codes = ((packed.to(tl.uint32) >> shift) & 15).to(tl.int32)
        k = kb * BLOCK_K + kk
        if ACT_ORDER:
            a_k = tl.load(perm_ptr + k)
        else:
            a_k = k
        a = tl.load(
            a_ptr + rm[:, None] * stride_am + a_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        if INDEXED_GROUPS:
            # A K shard can contain only part of a group. Read scales per K row.
            group = tl.load(g_idx_ptr + k)
            valid_group = (group >= 0) & (group < num_groups)
            scale = tl.load(
                b_scales_ptr + group[:, None] * size_n + scale_columns[None, :],
                mask=valid_group[:, None],
                other=0,
            )
            weights = ((codes - 8).to(tl.float32) * scale.to(tl.float32)).to(a.dtype)
            acc = tl.dot(a, weights, acc)
        else:
            group = (kb * BLOCK_K) // size_g
            if HAS_ZP:
                zero = _marlin_zero_point(zp_ptr, group, rn, size_n, True)
                codes -= zero[None, :]
            else:
                codes -= 8
            dot = tl.dot(a, codes.to(a.dtype))
            scale = tl.load(b_scales_ptr + group * size_n + scale_columns)
            acc += dot * scale[None, :].to(tl.float32)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + _marlin_bias_column(rn, NATIVE_LAYOUT))
        acc += bias[None, :].to(tl.float32)

    out = acc.to(c_ptr.dtype.element_ty)
    tl.store(
        c_ptr + rm[:, None] * size_n + rn[None, :],
        out,
        mask=mask_m[:, None],
    )


@libentry()
@libtuner(
    configs=[
        triton.Config({"BLOCK_N_PAIRS": pairs}, num_warps=4, num_stages=1)
        for pairs in (2, 4, 8)
    ],
    key=["size_n", "size_k", "NATIVE_LAYOUT", "HAS_ZP"],
)
@triton.jit
def _marlin_gemm_group128_gemv(
    a_ptr,
    b_q_ptr,
    b_scales_ptr,
    bias_ptr,
    zp_ptr,
    c_ptr,
    size_n: tl.constexpr,
    size_k: tl.constexpr,
    NATIVE_LAYOUT: tl.constexpr,
    SINGLE_SCALE: tl.constexpr,
    HAS_ZP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK_N_PAIRS: tl.constexpr,
):
    # One word holds four K values for each of the two columns n and n + 8.
    paired = tl.program_id(0) * BLOCK_N_PAIRS + tl.arange(0, BLOCK_N_PAIRS)
    n = paired // 8 * 16 + paired % 8
    k_word = tl.arange(0, BLOCK_GROUPS * 32)
    k = k_word // 4 * 16 + k_word % 4 * 2
    valid_k = k < size_k
    word = n // 64 * 128 + 16 * (n % 8) + (n % 64) // 16
    offsets = word[:, None] + (k_word // 4 * (2 * size_n) + 4 * (k_word % 4))[None, :]
    packed = tl.load(b_q_ptr + offsets, mask=valid_k[None, :], other=0)
    packed = packed.to(tl.uint32)

    a0 = tl.load(a_ptr + k, mask=valid_k, other=0).to(tl.float32)
    a1 = tl.load(a_ptr + k + 1, mask=valid_k, other=0).to(tl.float32)
    a8 = tl.load(a_ptr + k + 8, mask=valid_k, other=0).to(tl.float32)
    a9 = tl.load(a_ptr + k + 9, mask=valid_k, other=0).to(tl.float32)
    group = tl.arange(0, BLOCK_GROUPS)
    for half in tl.static_range(2):
        col = n + 8 * half
        if NATIVE_LAYOUT:
            shift = 8 * half
            k_high_shift = 4
        else:
            shift = 4 * half
            k_high_shift = 8
        if HAS_ZP:
            zero = _marlin_zero_point(
                zp_ptr, (k // 128)[None, :], col[:, None], size_n, valid_k[None, :]
            ).to(tl.float32)
        else:
            zero = 8.0
        q0 = ((packed >> shift) & 15).to(tl.float32) - zero
        q1 = ((packed >> (16 + shift)) & 15).to(tl.float32) - zero
        q8 = ((packed >> (k_high_shift + shift)) & 15).to(tl.float32) - zero
        q9 = ((packed >> (16 + k_high_shift + shift)) & 15).to(tl.float32) - zero
        dot = a0[None, :] * q0 + a1[None, :] * q1 + a8[None, :] * q8 + a9[None, :] * q9
        group_dot = tl.sum(dot.reshape(BLOCK_N_PAIRS, BLOCK_GROUPS, 32), 2)
        scale_col = _marlin_scale_column(col, SINGLE_SCALE)
        scale = tl.load(
            b_scales_ptr + scale_col[:, None] + (group * size_n)[None, :],
            mask=group[None, :] < size_k // 128,
            other=0,
        )
        acc = tl.sum(group_dot * scale.to(tl.float32), 1)
        if HAS_BIAS:
            bias_col = _marlin_bias_column(col, NATIVE_LAYOUT)
            acc += tl.load(bias_ptr + bias_col).to(tl.float32)
        tl.store(c_ptr + col, acc)


def _select_w4a16_tile(size_m, size_n, size_k, size_g, indexed_groups):
    # A regular K tile applies one scale, so it cannot straddle groups.
    k_extent = size_k if indexed_groups else size_g
    block_m = _M_TILE
    block_k = 16 if k_extent % 32 else 32
    if size_g == _GROUP_SIZE and not indexed_groups:
        # For smaller grids, processing a whole group reduces the number of
        # dot products and scale loads. Larger prefills reuse each packed tile
        # across more activation rows with less register pressure at K=64.
        if size_m * size_n <= 64 * 1024:
            block_k = 128
        elif size_m >= 64:
            block_m = 64 if size_m >= 128 and size_n >= 2048 else 32
            block_k = 64
    return block_m, block_k


def _b_q_type_id(b_q_type) -> int:
    return b_q_type.id if hasattr(b_q_type, "id") else int(b_q_type)


def marlin_gemm(
    a: torch.Tensor,
    c: Optional[torch.Tensor],
    b_q_weight: torch.Tensor,
    b_bias: Optional[torch.Tensor],
    b_scales: torch.Tensor,
    a_scales: Optional[torch.Tensor],
    global_scale: Optional[torch.Tensor],
    b_zeros: Optional[torch.Tensor],
    workspace: torch.Tensor,
    b_q_type,
    size_m: int,
    size_n: int,
    size_k: int,
    use_atomic_add: bool = False,
    use_fp32_reduce: bool = False,
    is_zp_float: bool = False,
) -> torch.Tensor:
    """Run W4A16 Marlin for GPTQ and AWQ on T-Head PPU.

    Pass vLLM-repacked weights, permuted scales and bias, and packed integer
    zero points for AWQ. The kernel preserves FP32 accumulation with either
    reduction flag. A supplied output buffer must have independent storage.
    """
    logger.debug("GEMS_THEAD MARLIN_GEMM")
    return _marlin_gemm(
        a,
        c,
        b_q_weight,
        b_bias,
        b_scales,
        a_scales,
        global_scale,
        b_zeros,
        None,
        None,
        workspace,
        b_q_type,
        size_m,
        size_n,
        size_k,
        use_atomic_add=use_atomic_add,
        use_fp32_reduce=use_fp32_reduce,
        is_zp_float=is_zp_float,
        weight_layout="vllm",
    )


def _marlin_gemm(
    a: torch.Tensor,
    c: Optional[torch.Tensor],
    b_q_weight: torch.Tensor,
    b_bias: Optional[torch.Tensor],
    b_scales: torch.Tensor,
    a_scales: Optional[torch.Tensor],
    global_scale: Optional[torch.Tensor],
    b_zeros: Optional[torch.Tensor],
    g_idx: Optional[torch.Tensor],
    perm: Optional[torch.Tensor],
    workspace: torch.Tensor,
    b_q_type,
    size_m: int,
    size_n: int,
    size_k: int,
    is_k_full: bool = True,
    use_atomic_add: bool = False,
    use_fp32_reduce: bool = False,
    is_zp_float: bool = False,
    *,
    weight_layout: Optional[str] = None,
) -> torch.Tensor:
    """Dispatch GPTQ uint4b8 and AWQ uint4 with FP16/BF16 activations.

    Use weight_layout="vllm" with native Marlin-repacked GPTQ tensors. AWQ
    defaults to that format. The native format includes permuted scales,
    packed AWQ zero points and, when present, permuted bias. For activation
    order, pass the sorted g_idx and the matching local K permutation.
    Reductions accumulate in FP32 regardless of vLLM's scheduling flags.
    """
    quant_type = _b_q_type_id(b_q_type)
    if quant_type not in (UINT4B8_ID, UINT4_ID):
        raise NotImplementedError(f"unsupported W4A16 quant type id {quant_type}")
    if weight_layout not in (None, "flaggems", "vllm"):
        raise ValueError("weight_layout must be 'flaggems' or 'vllm'")
    has_zp = quant_type == UINT4_ID
    native_layout = weight_layout == "vllm" or (weight_layout is None and has_zp)
    has_g_idx = g_idx is not None and (not native_layout or g_idx.numel() > 0)
    has_perm = perm is not None and (not native_layout or perm.numel() > 0)
    act_order = has_g_idx and has_perm
    if (has_g_idx or has_perm) and (not native_layout or has_zp or not act_order):
        raise NotImplementedError("act_order requires native GPTQ g_idx and perm")
    if a_scales is not None or global_scale is not None:
        raise NotImplementedError("quantized activations are not supported")
    if is_zp_float:
        raise NotImplementedError("AWQ requires packed integer zero points")
    if has_zp and not native_layout:
        raise NotImplementedError("AWQ requires the native vLLM weight layout")
    supplied_zeros = b_zeros is not None and (not native_layout or b_zeros.numel() > 0)
    if has_zp != supplied_zeros:
        raise ValueError("packed zero points are required for AWQ only")
    indexed_groups = act_order and not is_k_full
    if a.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError(f"activation dtype {a.dtype} not supported")
    if a.dtype != b_scales.dtype:
        raise NotImplementedError("b_scales dtype must match activation dtype")
    if size_k % _K_TILE or size_n % _N_TILE:
        raise NotImplementedError(
            f"size_k must be a multiple of {_K_TILE}, size_n of {_N_TILE}"
        )
    if b_q_weight.dtype != torch.int32 or tuple(b_q_weight.shape) != (
        size_k // _K_TILE,
        size_n * 2,
    ):
        raise NotImplementedError(
            "b_q_weight must be int32 marlin-repacked (K//16, N*2)"
        )
    if b_scales.ndim != 2 or b_scales.shape[1] != size_n:
        raise ValueError("b_scales must have shape (num_groups, size_n)")
    num_groups = b_scales.shape[0]
    if num_groups == 0 or (
        not indexed_groups and (size_k % num_groups or (size_k // num_groups) % _K_TILE)
    ):
        raise NotImplementedError("group size must be a multiple of 16 dividing size_k")

    if has_zp and (
        b_zeros.dtype != torch.int32
        or b_zeros.shape != (num_groups, size_n // 8)
        or b_zeros.device != a.device
        or not b_zeros.is_contiguous()
    ):
        raise ValueError("AWQ zero points must be contiguous int32 (num_groups, N//8)")
    if act_order and any(
        tensor.dtype != torch.int32
        or tensor.shape != (size_k,)
        or tensor.device != a.device
        or not tensor.is_contiguous()
        for tensor in (g_idx, perm)
    ):
        raise ValueError("g_idx and perm must be contiguous int32 tensors of length K")

    if not a.is_cuda or a.shape != (size_m, size_k) or a.stride(1) != 1:
        raise NotImplementedError(
            "a must be a PPU tensor with shape (M, K) and unit K stride"
        )
    if not (b_q_weight.is_contiguous() and b_scales.is_contiguous()):
        raise ValueError("packed weights and scales must be contiguous")
    if b_q_weight.device != a.device or b_scales.device != a.device:
        raise ValueError("packed weights and scales must be on the activation device")

    if c is None:
        c = torch.empty((size_m, size_n), dtype=a.dtype, device=a.device)
    else:
        if (
            c.shape != (size_m, size_n)
            or c.dtype != a.dtype
            or c.device != a.device
            or not c.is_contiguous()
        ):
            raise ValueError(
                "c must be contiguous (M, N) with the activation device and dtype"
            )
        if c.numel() and any(
            operand is not None
            and operand.numel()
            and c.untyped_storage().data_ptr() == operand.untyped_storage().data_ptr()
            for operand in (a, b_q_weight, b_scales, b_bias, b_zeros, g_idx, perm)
        ):
            raise ValueError("output must not share storage with inputs")

    size_g = size_k // num_groups
    single_scale = native_layout and num_groups == 1
    has_bias = b_bias is not None
    if has_bias and (
        b_bias.shape != (size_n,)
        or b_bias.dtype != a.dtype
        or b_bias.device != a.device
        or not b_bias.is_contiguous()
    ):
        raise ValueError(
            "bias must be contiguous (N,) with the activation device and dtype"
        )
    bias_ptr = b_bias if has_bias else c
    zp_ptr = b_zeros if has_zp else b_q_weight
    g_idx_ptr = g_idx if indexed_groups else b_q_weight
    perm_ptr = perm if act_order else b_q_weight

    if size_m == 0 or size_n == 0:
        return c

    if size_m == 1 and size_g == _GROUP_SIZE and size_k <= 2048 and not act_order:
        _marlin_gemm_group128_gemv[
            lambda meta: (size_n // (2 * meta["BLOCK_N_PAIRS"]),)
        ](
            a,
            b_q_weight,
            b_scales,
            bias_ptr,
            zp_ptr,
            c,
            size_n,
            size_k,
            NATIVE_LAYOUT=native_layout,
            SINGLE_SCALE=single_scale,
            HAS_ZP=has_zp,
            HAS_BIAS=has_bias,
            BLOCK_GROUPS=triton.next_power_of_2(num_groups),
        )
        return c

    block_m, block_k = _select_w4a16_tile(
        size_m, size_n, size_k, size_g, indexed_groups
    )
    # With one M tile and long K, smaller N tiles use more of the PPU.
    # Unrolling four K tiles offsets the narrower tile's loop cost.
    narrow_tile = (
        (size_m, size_n, size_k) == (16, 2048, 2048)
        and size_g == _GROUP_SIZE
        and not act_order
        and not has_zp
    )
    block_n = 16 if narrow_tile else _N_TILE
    grid = (triton.cdiv(size_m, block_m), size_n // block_n)
    _marlin_gemm_w4a16_kernel[grid](
        a,
        b_q_weight,
        b_scales,
        bias_ptr,
        zp_ptr,
        g_idx_ptr,
        perm_ptr,
        c,
        size_m,
        size_n,
        size_k,
        size_g,
        num_groups,
        a.stride(0),
        NATIVE_LAYOUT=native_layout,
        SINGLE_SCALE=single_scale,
        HAS_ZP=has_zp,
        ACT_ORDER=act_order,
        INDEXED_GROUPS=indexed_groups,
        HAS_BIAS=has_bias,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        K_UNROLL=4 if narrow_tile else 1,
        num_warps=2 if narrow_tile else 4,
        num_stages=1,
    )
    return c
