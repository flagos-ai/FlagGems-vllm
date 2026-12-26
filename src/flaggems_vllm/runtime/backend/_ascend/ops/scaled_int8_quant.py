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

import torch
import triton
import triton.language as tl

from flaggems_vllm.utils.triton_lang_helper import (
    HAS_FUSED_INT8_CAST,
    rint,
    round_to_int8,
)


@triton.jit
def _quant_static_kernel(
    input_ptr,
    output_ptr,
    scale_ptr,
    azp_ptr,
    total,
    BLOCK: tl.constexpr,
    SYMMETRIC: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(input_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(scale_ptr).to(tl.float32)
    q = x / s
    if not SYMMETRIC:
        a = tl.load(azp_ptr).to(tl.float32)
        q = rint(q) + a
    tl.store(output_ptr + offs, round_to_int8(q), mask=mask)


@triton.jit
def _quant_dynamic_kernel(
    input_ptr,
    output_ptr,
    scale_out_ptr,
    azp_out_ptr,
    N,
    BLOCK: tl.constexpr,
    SYMMETRIC: tl.constexpr,
    SINGLE: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * N

    if SINGLE:
        offs = base + tl.arange(0, BLOCK)
        mask = tl.arange(0, BLOCK) < N
        x = tl.load(input_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if SYMMETRIC:
            m = tl.max(tl.abs(x), axis=0)
            inv = tl.where(m == 0.0, 0.0, 127.0 / m)
            tl.store(scale_out_ptr + row, m / 127.0)
            q = x * inv
        else:
            # Padding must not extend a one-sided row's range to zero.
            mx = tl.max(tl.where(mask, x, -float("inf")), axis=0)
            mn = tl.min(tl.where(mask, x, float("inf")), axis=0)
            s = (mx - mn) / 255.0
            s_safe = tl.where(s > 0.0, s, 1.0)
            azp_f = rint(-128.0 - mn / s_safe)
            azp_i = tl.minimum(tl.maximum(azp_f, -2147483648.0), 2147483647.0).to(
                tl.int32
            )
            tl.store(scale_out_ptr + row, s)
            tl.store(azp_out_ptr + row, azp_i)
            q = rint(x / s_safe) + azp_i.to(tl.float32)
        tl.store(output_ptr + offs, round_to_int8(q), mask=mask)
    else:
        if SYMMETRIC:
            m = tl.zeros([], tl.float32)
            for i in range(0, N, BLOCK):
                offs = base + i + tl.arange(0, BLOCK)
                mask = (i + tl.arange(0, BLOCK)) < N
                x = tl.load(input_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                m = tl.maximum(m, tl.max(tl.abs(x), axis=0))
            inv = tl.where(m == 0.0, 0.0, 127.0 / m)
            tl.store(scale_out_ptr + row, m / 127.0)
            for i in range(0, N, BLOCK):
                offs = base + i + tl.arange(0, BLOCK)
                mask = (i + tl.arange(0, BLOCK)) < N
                x = tl.load(input_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(output_ptr + offs, round_to_int8(x * inv), mask=mask)
        else:
            mx = tl.full([], -float("inf"), tl.float32)
            mn = tl.full([], float("inf"), tl.float32)
            for i in range(0, N, BLOCK):
                offs = base + i + tl.arange(0, BLOCK)
                mask = (i + tl.arange(0, BLOCK)) < N
                x = tl.load(input_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                mx = tl.maximum(mx, tl.max(tl.where(mask, x, -float("inf")), axis=0))
                mn = tl.minimum(mn, tl.min(tl.where(mask, x, float("inf")), axis=0))
            s = (mx - mn) / 255.0
            s_safe = tl.where(s > 0.0, s, 1.0)
            azp_f = rint(-128.0 - mn / s_safe)
            azp_i = tl.minimum(tl.maximum(azp_f, -2147483648.0), 2147483647.0).to(
                tl.int32
            )
            tl.store(scale_out_ptr + row, s)
            tl.store(azp_out_ptr + row, azp_i)
            for i in range(0, N, BLOCK):
                offs = base + i + tl.arange(0, BLOCK)
                mask = (i + tl.arange(0, BLOCK)) < N
                x = tl.load(input_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                q = rint(x / s_safe) + azp_i.to(tl.float32)
                tl.store(output_ptr + offs, round_to_int8(q), mask=mask)


@triton.jit
def _quant_dynamic_sym2(
    input_ptr,
    output_ptr,
    scale_out_ptr,
    N,
    TOTAL_R,
    BLOCK: tl.constexpr,
):
    # two rows per program, sequential 1D single-pass, symmetric only
    pid = tl.program_id(0)
    row0 = pid * 2

    offs = row0 * N + tl.arange(0, BLOCK)
    mask = tl.arange(0, BLOCK) < N
    x = tl.load(input_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.max(tl.abs(x), axis=0)
    inv = tl.where(m == 0.0, 0.0, 127.0 / m)
    tl.store(scale_out_ptr + row0, m / 127.0)
    tl.store(output_ptr + offs, round_to_int8(x * inv), mask=mask)

    row1 = row0 + 1
    if row1 < TOTAL_R:
        offs = row1 * N + tl.arange(0, BLOCK)
        mask = tl.arange(0, BLOCK) < N
        x = tl.load(input_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.max(tl.abs(x), axis=0)
        inv = tl.where(m == 0.0, 0.0, 127.0 / m)
        tl.store(scale_out_ptr + row1, m / 127.0)
        tl.store(output_ptr + offs, round_to_int8(x * inv), mask=mask)


@triton.jit
def _quant_dynamic_sym4(
    input_ptr,
    output_ptr,
    scale_out_ptr,
    N,
    TOTAL_R,
    BLOCK: tl.constexpr,
):
    # four rows per program, sequential 1D single-pass, symmetric only
    pid = tl.program_id(0)
    r0 = pid * 4
    r1 = r0 + 1
    r2 = r0 + 2
    r3 = r0 + 3

    offs = r0 * N + tl.arange(0, BLOCK)
    mask = tl.arange(0, BLOCK) < N
    x = tl.load(input_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.max(tl.abs(x), axis=0)
    inv = tl.where(m == 0.0, 0.0, 127.0 / m)
    tl.store(scale_out_ptr + r0, m / 127.0)
    tl.store(output_ptr + offs, round_to_int8(x * inv), mask=mask)

    if r1 < TOTAL_R:
        offs = r1 * N + tl.arange(0, BLOCK)
        mask = tl.arange(0, BLOCK) < N
        x = tl.load(input_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.max(tl.abs(x), axis=0)
        inv = tl.where(m == 0.0, 0.0, 127.0 / m)
        tl.store(scale_out_ptr + r1, m / 127.0)
        tl.store(output_ptr + offs, round_to_int8(x * inv), mask=mask)

    if r2 < TOTAL_R:
        offs = r2 * N + tl.arange(0, BLOCK)
        mask = tl.arange(0, BLOCK) < N
        x = tl.load(input_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.max(tl.abs(x), axis=0)
        inv = tl.where(m == 0.0, 0.0, 127.0 / m)
        tl.store(scale_out_ptr + r2, m / 127.0)
        tl.store(output_ptr + offs, round_to_int8(x * inv), mask=mask)

    if r3 < TOTAL_R:
        offs = r3 * N + tl.arange(0, BLOCK)
        mask = tl.arange(0, BLOCK) < N
        x = tl.load(input_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.max(tl.abs(x), axis=0)
        inv = tl.where(m == 0.0, 0.0, 127.0 / m)
        tl.store(scale_out_ptr + r3, m / 127.0)
        tl.store(output_ptr + offs, round_to_int8(x * inv), mask=mask)


@triton.jit
def _quant_dynamic_wide_sym(
    input_ptr,
    output_ptr,
    scale_out_ptr,
    N,
):
    # single-pass for 8192 < N <= 14336: seven 2048-wide chunks per row
    row = tl.program_id(0)
    base = row * N
    o0 = base + tl.arange(0, 2048)
    k0 = tl.arange(0, 2048)
    o1 = o0 + 2048
    o2 = o0 + 4096
    o3 = o0 + 6144
    o4 = o0 + 8192
    o5 = o0 + 10240
    o6 = o0 + 12288
    k1 = k0 + 2048
    k2 = k0 + 4096
    k3 = k0 + 6144
    k4 = k0 + 8192
    k5 = k0 + 10240
    k6 = k0 + 12288
    x0 = tl.load(input_ptr + o0, mask=k0 < N, other=0.0).to(tl.float32)
    x1 = tl.load(input_ptr + o1, mask=k1 < N, other=0.0).to(tl.float32)
    x2 = tl.load(input_ptr + o2, mask=k2 < N, other=0.0).to(tl.float32)
    x3 = tl.load(input_ptr + o3, mask=k3 < N, other=0.0).to(tl.float32)
    x4 = tl.load(input_ptr + o4, mask=k4 < N, other=0.0).to(tl.float32)
    x5 = tl.load(input_ptr + o5, mask=k5 < N, other=0.0).to(tl.float32)
    x6 = tl.load(input_ptr + o6, mask=k6 < N, other=0.0).to(tl.float32)
    m = tl.max(tl.abs(x0), axis=0)
    m = tl.maximum(m, tl.max(tl.abs(x1), axis=0))
    m = tl.maximum(m, tl.max(tl.abs(x2), axis=0))
    m = tl.maximum(m, tl.max(tl.abs(x3), axis=0))
    m = tl.maximum(m, tl.max(tl.abs(x4), axis=0))
    m = tl.maximum(m, tl.max(tl.abs(x5), axis=0))
    m = tl.maximum(m, tl.max(tl.abs(x6), axis=0))
    inv = tl.where(m == 0.0, 0.0, 127.0 / m)
    tl.store(scale_out_ptr + row, m / 127.0)
    tl.store(output_ptr + o0, round_to_int8(x0 * inv), mask=k0 < N)
    tl.store(output_ptr + o1, round_to_int8(x1 * inv), mask=k1 < N)
    tl.store(output_ptr + o2, round_to_int8(x2 * inv), mask=k2 < N)
    tl.store(output_ptr + o3, round_to_int8(x3 * inv), mask=k3 < N)
    tl.store(output_ptr + o4, round_to_int8(x4 * inv), mask=k4 < N)
    tl.store(output_ptr + o5, round_to_int8(x5 * inv), mask=k5 < N)
    tl.store(output_ptr + o6, round_to_int8(x6 * inv), mask=k6 < N)


def scaled_int8_quant(input, scale=None, azp=None, symmetric=True):
    symmetric = bool(symmetric)
    if scale is not None:
        # The static kernel loads one scale and one optional zero point.
        if symmetric and azp is not None:
            raise ValueError("azp is only supported for asymmetric static quantization")
        if not symmetric and azp is None:
            raise ValueError("azp must be provided for asymmetric static quantization")
        if scale.numel() != 1 or scale.device != input.device:
            raise ValueError("scale must be a single value on the input device")
        if azp is not None and (azp.numel() != 1 or azp.device != input.device):
            raise ValueError("azp must be a single value on the input device")

    shape = input.shape
    input = input.contiguous().view(-1, shape[-1])
    M, N = input.shape
    output = torch.empty(shape, dtype=torch.int8, device=input.device)
    if scale is not None:
        if M:
            total = input.numel()
            blk = 8192 if total % 8192 == 0 else 4096
            if not HAS_FUSED_INT8_CAST:
                blk = 2048
            _quant_static_kernel[(triton.cdiv(total, blk),)](
                input,
                output,
                scale,
                azp if azp is not None else scale,
                total,
                BLOCK=blk,
                SYMMETRIC=symmetric,
            )
        return output, scale, azp

    scale_out = torch.empty((M, 1), dtype=torch.float32, device=input.device)
    azp_out = (
        None
        if symmetric
        else torch.empty((M, 1), dtype=torch.int32, device=input.device)
    )
    if not M:
        return output, scale_out, azp_out

    if HAS_FUSED_INT8_CAST and symmetric and 8192 < N <= 14336:
        _quant_dynamic_wide_sym[(M,)](input, output, scale_out, N, num_warps=1)
    elif HAS_FUSED_INT8_CAST and symmetric and N <= 8192:
        blk = triton.next_power_of_2(N)
        if M >= 1024 and N >= 4096:
            _quant_dynamic_sym4[(triton.cdiv(M, 4),)](
                input, output, scale_out, N, M, BLOCK=blk
            )
        else:
            _quant_dynamic_sym2[(triton.cdiv(M, 2),)](
                input, output, scale_out, N, M, BLOCK=blk
            )
    else:
        # Software rounding needs additional UB space on older compilers.
        limit = 4096 if HAS_FUSED_INT8_CAST else 2048
        _quant_dynamic_kernel[(M,)](
            input,
            output,
            scale_out,
            azp_out if azp_out is not None else scale_out,
            N,
            BLOCK=min(triton.next_power_of_2(N), limit),
            SYMMETRIC=symmetric,
            SINGLE=N <= limit,
        )
    return output, scale_out, azp_out
