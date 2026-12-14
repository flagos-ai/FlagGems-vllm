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

"""DeepSeek-V4.1 grouped output projection on MUSA."""

from contextlib import nullcontext
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.dsv41_o_proj import (
    _QUANT_BLOCK,
    _as_grouped_weight,
    _bf16_o_proj,
    _fp8_gemm_config,
    _fp8_grouped_gemm_kernel,
)
from flaggems_vllm.runtime.backend._mthreads.ops.deep_gemm_fp8_o_proj import (
    _current_stream,
    _dispatch,
    _launch_hooks_absent,
    _o_proj_bmm_kernel,
    _tile_config,
)
from flaggems_vllm.utils import libentry

_grouped_gemm = libentry()(_o_proj_bmm_kernel)


@triton.jit
def _quantize_per_128(values):
    # Nonnegative FP32 bit patterns sort in numeric order, with every NaN
    # above infinity. A NaN therefore propagates to the scale of its block.
    bits = tl.max(tl.abs(values).to(tl.int32, bitcast=True), axis=1)
    peak = bits.to(tl.float32, bitcast=True)
    peak = tl.where(peak < 1.0e-10, 1.0e-10, peak)
    # MUSA turns division by 448 into reciprocal multiplication. Correct its
    # rounding and the normalization quotient before the E4M3 midpoint cast.
    approx_scale = peak * (1.0 / 448.0)
    residual = tl.fma(-approx_scale, 448.0, peak)
    scale = tl.fma(residual, 1.0 / 448.0, approx_scale)
    inverse = 1.0 / scale
    approx_q = values * inverse[:, None]
    residual_q = tl.fma(-approx_q, scale[:, None], values)
    q = tl.fma(residual_q, inverse[:, None], approx_q)
    return tl.clamp(q, -448.0, 448.0).to(tl.float8e4nv), scale


@libentry()
@triton.jit
def _quantize_heads(
    o,
    positions,
    cache,
    quantized,
    scales,
    T: tl.constexpr,
    G: tl.constexpr,
    H: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
):
    # Consecutive programs read consecutive heads in the token-major input.
    # Write group-major activation and scales directly for the FP8 grouped GEMM.
    tile = tl.program_id(0)
    token = tile // (G * H // HEADS)
    first = (tile % (G * H // HEADS)) * HEADS
    head = first + tl.arange(0, HEADS)
    group = first // H
    col = tl.arange(0, 512)
    x = tl.load(
        o
        + token.to(tl.int64) * TOKEN_STRIDE
        + head[:, None].to(tl.int64) * HEAD_STRIDE
        + col[None, :]
    ).to(tl.float32)
    pos = tl.load(positions + token).to(tl.int64)
    idx = pos * CACHE_STRIDE + tl.maximum(col - 448, 0) // 2
    cosine = tl.load(cache + idx, col >= 448, other=1.0)
    sine = tl.load(cache + idx + 32, col >= 448, other=0.0)
    even, odd = tl.split(tl.reshape(x, (HEADS, 256, 2)))
    partner = tl.reshape(tl.join(odd, even), (HEADS, 512))
    rotated = tl.where(
        (col & 1)[None, :] == 0,
        x * cosine[None, :] + partner * sine[None, :],
        x * cosine[None, :] - partner * sine[None, :],
    )
    x = tl.reshape(tl.where((col >= 448)[None, :], rotated, x), (HEADS * 4, 128))
    q, scale = _quantize_per_128(x)
    base = (group.to(tl.int64) * T + token) * H
    tl.store(
        quantized + (base + head % H)[:, None] * 512 + col[None, :],
        tl.reshape(q, (HEADS, 512)),
    )
    tl.store(scales + (base + first % H) * 4 + tl.arange(0, HEADS * 4), scale)


@libentry()
@triton.jit
def _decode_gemv(
    o,
    positions,
    cache,
    weight,
    weight_scale,
    out,
    N: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
):
    # For one token and eight heads per group, the complete K reduction fits
    # in one program. Each CTA streams eight contiguous weight rows.
    block = tl.program_id(0)
    group = tl.program_id(1).to(tl.int64)
    rows = block * 8 + tl.arange(0, 8)
    k = tl.arange(0, 4096)
    col = k % 512
    xpos = tl.load(positions).to(tl.int64)
    cache_off = xpos * CACHE_STRIDE + tl.maximum(col - 448, 0) // 2
    cosine = tl.load(cache + cache_off, col >= 448, other=1.0)
    sine = tl.load(cache + cache_off + 32, col >= 448, other=0.0)
    x = tl.load(o + (group * 8 + k // 512) * HEAD_STRIDE + col).to(tl.float32)
    even, odd = tl.split(tl.reshape(x, (2048, 2)))
    partner = tl.reshape(tl.join(odd, even), (4096,))
    rotated = tl.where(
        (col & 1) == 0, x * cosine + partner * sine, x * cosine - partner * sine
    )
    x = tl.reshape(tl.where(col >= 448, rotated, x), (32, 128))
    q, scale = _quantize_per_128(x)
    w = tl.load(weight + (group * N + rows[:, None]) * 4096 + k[None, :]).to(tl.float32)
    dot = tl.sum(tl.reshape(w, (8, 32, 128)) * q.to(tl.float32)[None, :, :], axis=2)
    sw = tl.load(
        weight_scale + (group * (N // 128) + block // 16) * 32 + tl.arange(0, 32)
    )
    result = tl.sum(dot * (scale * sw)[None, :], axis=1)
    tl.store(out + group * N + rows, result)


@lru_cache(maxsize=None)
def _device_capability(device):
    return torch.musa.get_device_capability(device)


@lru_cache(maxsize=None)
def _prefill_backend(device):
    # The SQMMA layout and barriers are calibrated on the S5000 (MP31).
    if _device_capability(device) != (3, 1):
        return None
    try:
        import triton.experimental.tle.language as tle

        from flaggems_vllm.runtime.backend._mthreads.ops import _dsv41_o_proj_prefill
    except (ImportError, OSError):
        return None
    primitives = (
        "alloc",
        "alloc_barriers",
        "barrier_arrive",
        "barrier_wait",
        "copy",
        "set_layout",
        "warp_specialize",
        "wgmma",
        "wgmma_wait",
        "SlicedEncoding",
        "PENDING",
    )
    if hasattr(tle, "pipe") and all(hasattr(tle.gpu, op) for op in primitives):
        return _dsv41_o_proj_prefill
    return None


@lru_cache(maxsize=128)
def _prefill_launch(
    device_index,
    tokens,
    groups,
    rank,
    reduction,
    scales_aligned,
    output_aligned,
    quant_signature,
):
    # Only compiled launch metadata is reused. Input, output, descriptor and
    # stream arguments are supplied afresh for every call, including captures.
    return {}


def _fp8_o_proj(o, positions, cache, weight, weight_scale, output):
    tokens, groups, rank = output.shape
    heads_per_group = o.shape[1] // groups
    reduction = weight.shape[2]
    wide = groups * max(tokens * reduction, rank * reduction, tokens * rank) >= 2**31
    if tokens == 1 and heads_per_group == 8 and groups <= 8 and not wide:
        _decode_gemv[(rank // 8, groups)](
            o,
            positions,
            cache,
            weight,
            weight_scale,
            output,
            rank,
            o.stride(1),
            cache.stride(0),
            num_warps=8,
            num_stages=1,
        )
        return
    x = torch.empty(
        (groups, tokens, reduction), dtype=torch.float8_e4m3fn, device=o.device
    )
    xs = torch.empty(
        (groups, tokens, reduction // 128), dtype=torch.float32, device=o.device
    )
    use_prefill = (
        not wide
        and groups > 1
        and (tokens >= 192 or (tokens >= 96 and groups >= 16))
        and rank % 256 == 0
        and weight.data_ptr() % 16 == 0
    )
    prefill = _prefill_backend(o.device.index) if use_prefill else None
    max_heads = 8 if tokens >= 2048 else 2
    heads = min(max_heads, heads_per_group & -heads_per_group)
    quant_grid = (tokens * groups * heads_per_group // heads,)
    quant_args = (
        o,
        positions,
        cache,
        x,
        xs,
        tokens,
        groups,
        heads_per_group,
        o.stride(0),
        o.stride(1),
        cache.stride(0),
        heads,
    )
    # On S5000 the ILP scheduler overlaps independent loads and FP8 quantization.
    quant_options = {"num_warps": min(4, heads), "num_stages": 1}
    if _device_capability(o.device.index) == (3, 1):
        quant_options["llc_options"] = "-misched=mtgpu-max-ilp"
    if prefill is not None:
        # Bind both calls before the first launch. Otherwise descriptor and
        # stride processing can leave the GPU idle between quantization and GEMM.
        record = (
            _prefill_launch(
                o.device.index,
                tokens,
                groups,
                rank,
                reduction,
                weight_scale.data_ptr() % 16 == 0,
                output.data_ptr() % 16 == 0,
                (
                    o.stride(0),
                    o.stride(1),
                    cache.stride(0),
                    positions.dtype,
                    o.data_ptr() % 16,
                    positions.data_ptr() % 16,
                    cache.data_ptr() % 16,
                ),
            )
            if _launch_hooks_absent()
            else {}
        )
        stream = _current_stream()
        kernel, grid, args, options = prefill.prepare_prefill_bmm(
            x, weight, xs, weight_scale, output
        )
        _dispatch(
            _quantize_heads.fn,
            quant_grid,
            quant_args,
            quant_options,
            record,
            "quant",
            stream,
        )
        _dispatch(kernel, grid, args, options, record, "prefill_bmm", stream)
        return
    _quantize_heads[quant_grid](*quant_args, **quant_options)
    if wide:
        # The portable kernel widens row offsets before multiplying by the
        # token/weight/output strides. The input buffers have group-major storage.
        bm, warps, stages = _fp8_gemm_config(tokens)
        grid = (triton.cdiv(tokens, bm) * (rank // 128), groups)
        _fp8_grouped_gemm_kernel[grid](
            x,
            xs,
            weight,
            weight_scale,
            output,
            tokens,
            x.stride(1),
            x.stride(0),
            xs.stride(1),
            xs.stride(0),
            xs.stride(2),
            output.stride(1),
            output.stride(0),
            N=rank,
            K=reduction,
            BM=bm,
            GROUP_M=8,
            num_warps=warps,
            num_stages=stages,
        )
        return
    z = output.transpose(0, 1)
    bm, bn, gm, warps, stages = _tile_config(tokens, rank)
    grid = (triton.cdiv(tokens, bm) * (rank // bn), groups)
    _grouped_gemm[grid](
        x,
        xs,
        weight,
        weight_scale,
        z,
        tokens,
        *x.stride(),
        *xs.stride(),
        *weight.stride(),
        *weight_scale.stride(),
        *z.stride(),
        N=rank,
        K=reduction,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=128,
        GROUP_M=gm,
        num_warps=warps,
        num_stages=stages,
    )


def _prepare_inputs(
    attn_out,
    positions,
    cos_sin_cache,
    wo_a_weight,
    wo_a_weight_scale,
    n_groups,
    heads_per_group,
    o_lora_rank,
    nope_dim,
    rope_dim,
    out,
    wo_b_proj,
):
    """Validate MUSA inputs and normalize the grouped weight and output views."""
    if (nope_dim, rope_dim) != (448, 64):
        raise NotImplementedError("dsv41_o_proj requires 448 non-RoPE and 64 RoPE dims")
    if min(n_groups, heads_per_group, o_lora_rank) <= 0 or o_lora_rank % _QUANT_BLOCK:
        raise ValueError("group dimensions must be positive and the rank 128-aligned")
    if attn_out.ndim != 3 or attn_out.shape[-1] != nope_dim + rope_dim:
        raise ValueError("attn_out must have shape [tokens, padded_heads, 512]")
    if attn_out.dtype != torch.bfloat16 or attn_out.stride(-1) != 1:
        raise NotImplementedError("attn_out must be BF16 with contiguous head features")
    tokens, padded_heads, head_dim = attn_out.shape
    heads = n_groups * heads_per_group
    if padded_heads < heads:
        raise ValueError("attn_out has fewer heads than the requested groups")
    if positions.shape != (tokens,) or positions.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("positions must be an integer vector with one entry per token")
    if positions.stride(0) != 1:
        raise NotImplementedError("positions must be contiguous")
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != rope_dim
        or (tokens and cos_sin_cache.shape[0] == 0)
        or cos_sin_cache.stride(-1) != 1
        or cos_sin_cache.dtype != torch.float32
    ):
        raise ValueError(
            "cos_sin_cache must be FP32 [positions, 64] with unit last stride"
        )
    if wo_a_weight.dtype == torch.bfloat16:
        if wo_a_weight_scale is not None:
            raise ValueError("a BF16 wo_a takes no weight scale")
    elif wo_a_weight.dtype == torch.float8_e4m3fn:
        if wo_a_weight_scale is None or wo_a_weight_scale.dtype != torch.float32:
            raise NotImplementedError("an FP8 wo_a requires FP32 block scales")
    else:
        raise NotImplementedError("wo_a must use BF16 or FP8 E4M3")

    inputs = (attn_out, positions, cos_sin_cache, wo_a_weight)
    if wo_a_weight_scale is not None:
        inputs += (wo_a_weight_scale,)
    if any(t.device != attn_out.device for t in inputs):
        raise ValueError("dsv41_o_proj inputs must be on the same device")
    if any(t.requires_grad for t in inputs) or (out is not None and out.requires_grad):
        raise NotImplementedError("dsv41_o_proj does not support autograd")
    if not wo_a_weight.is_contiguous() or (
        wo_a_weight_scale is not None and not wo_a_weight_scale.is_contiguous()
    ):
        raise ValueError("wo_a weight and scale must be contiguous")
    w3, ws3 = _as_grouped_weight(
        wo_a_weight,
        wo_a_weight_scale,
        n_groups,
        o_lora_rank,
        heads_per_group * head_dim,
    )
    if wo_b_proj is not None and not callable(wo_b_proj):
        raise TypeError("wo_b_proj must be callable")
    shape = (tokens, n_groups * o_lora_rank)
    if out is None:
        out = torch.empty(shape, device=attn_out.device, dtype=torch.bfloat16)
    else:
        if (
            out.shape != shape
            or out.dtype != torch.bfloat16
            or out.device != attn_out.device
            or not out.is_contiguous()
        ):
            raise ValueError("out must be a contiguous BF16 output on the input device")
        if tokens and any(torch._C._overlaps(out, tensor) for tensor in inputs):
            raise ValueError("out must not share storage with the inputs")
    o = attn_out if heads == padded_heads else attn_out[:, :heads, :]
    return o, w3, ws3, out


def dsv41_o_proj(
    attn_out,
    positions,
    cos_sin_cache,
    wo_a_weight,
    wo_a_weight_scale,
    *,
    n_groups,
    heads_per_group,
    o_lora_rank,
    nope_dim=448,
    rope_dim=64,
    out=None,
    wo_b_proj=None,
):
    if attn_out.device.type != "musa":
        raise NotImplementedError("the MThreads projection requires a MUSA tensor")
    o, w, ws, out = _prepare_inputs(
        attn_out,
        positions,
        cos_sin_cache,
        wo_a_weight,
        wo_a_weight_scale,
        n_groups,
        heads_per_group,
        o_lora_rank,
        nope_dim,
        rope_dim,
        out,
        wo_b_proj,
    )
    if ws is not None and _device_capability(o.device.index) < (3, 1):
        raise NotImplementedError("an FP8 wo_a requires MP31 or newer")
    if o.shape[0]:
        z = out.view(o.shape[0], n_groups, o_lora_rank)
        context = (
            nullcontext()
            if torch.musa.current_device() == o.device.index
            else torch.musa.device(o.device)
        )
        with context:
            if ws is None:
                _bf16_o_proj(
                    o,
                    positions,
                    cos_sin_cache,
                    w,
                    z.transpose(0, 1),
                    nope_dim,
                    rope_dim,
                )
            else:
                _fp8_o_proj(o, positions, cos_sin_cache, w, ws, z)
    return out if wo_b_proj is None else wo_b_proj(out)
