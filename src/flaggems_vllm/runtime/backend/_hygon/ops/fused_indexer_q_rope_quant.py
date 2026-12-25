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

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.fused_indexer_q_rope_quant import (
    _fused_indexer_q_rope_quant_kernel,
)
from flaggems_vllm.ops.fused_indexer_q_rope_quant import (
    fused_indexer_q_rope_quant as _generic,
)
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

# Keep the cached FP8 launch local to Hygon without changing the shared JIT kernel.
_fp8 = libentry()(_fused_indexer_q_rope_quant_kernel)


@triton.jit
def _quant_src(f):
    # Add 2**(e+20) so FP32 round-to-nearest-even leaves 3 explicit mantissa bits.
    # For the smallest exponent (-6), the low bits also encode the subnormal range.
    mag = tl.abs(f)
    e = tl.maximum(mag, 0.015625).to(tl.uint32, bitcast=True) & 0x7F800000
    bias = (e + (20 << 23)).to(tl.float32, bitcast=True)
    rounded = (mag + bias).to(tl.uint32, bitcast=True)
    v = f.to(tl.uint32, bitcast=True)
    return (((v >> 24) & 128) | (rounded + (e >> 20) - 968)).to(tl.uint8)


@triton.jit
def _round_finite_bf16(value):
    # The IQ contract keeps the rotated values finite after BF16 rounding.
    bits = value.to(tl.uint32, bitcast=True)
    tie = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + tie) & 0xFFFF0000
    return rounded.to(tl.float32, bitcast=True)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("fused_indexer_q_rope_quant_hygon"),
    key=["SOFT"],
    strategy=["default"],
)
@triton.jit
def _block(
    Q,
    P,
    C,
    W,
    O,
    R,
    sm,
    hs,
    SOFT: tl.constexpr,
):
    B: tl.constexpr = 16
    pid = tl.program_id(0)
    tok = pid // (64 // B)
    base = pid * B
    ix = base + tl.arange(0, B)
    pos = tl.load(P + tok)
    pair = tl.arange(0, 32)
    if SOFT:
        w = tl.load(W + ix).to(tl.float32)
    segment = ix[:, None] * 128 + tl.arange(0, 64)[None, :]
    q0 = tl.load(Q + segment)
    q1 = tl.load(Q + segment + 64)
    cos = tl.load(C + pos * 64 + pair)
    sin = tl.load(C + pos * 64 + 32 + pair)
    a, b = tl.split(tl.reshape(q0, (B, 32, 2)))
    c, d = tl.split(tl.reshape(q1, (B, 32, 2)))
    a = a.to(tl.float32)
    b = b.to(tl.float32)
    x = c.to(tl.float32)
    y = d.to(tl.float32)
    r = x * cos[None, :] - y * sin[None, :]
    i = y * cos[None, :] + x * sin[None, :]
    if SOFT:
        r = _round_finite_bf16(r)
        i = _round_finite_bf16(i)
    else:
        r = r.to(tl.bfloat16).to(tl.float32)
        i = i.to(tl.bfloat16).to(tl.float32)
    peak = tl.maximum(
        tl.maximum(tl.abs(a), tl.abs(b)), tl.maximum(tl.abs(r), tl.abs(i))
    )
    val = tl.maximum(tl.max(peak, 1), 1.0e-4)
    # 448 = 1.75 * 2**8. Increment the exponent strictly above 1.75.
    sb = ((val.to(tl.int32, bitcast=True) + 0x1FFFFF) & 0x7F800000) - (8 << 23)
    scale = sb.to(tl.float32, bitcast=True)
    inv = (0x7F000000 - sb).to(tl.float32, bitcast=True)
    first = q0.to(tl.float32) * inv[:, None]
    last = tl.reshape(tl.join(r, i), (B, 64)) * inv[:, None]
    if SOFT:
        tl.store(O + segment, _quant_src(first))
        tl.store(O + segment + 64, _quant_src(last))
    else:
        tl.store(O + segment, first.to(tl.float8e4nv))
        tl.store(O + segment + 64, last.to(tl.float8e4nv))
    if not SOFT:
        w = tl.load(W + ix).to(tl.float32)
    tl.store(R + ix, ((w * scale) * sm) * hs)


def fused_indexer_q_rope_quant(
    positions: torch.Tensor,
    index_q: torch.Tensor,
    index_q_cos_sin_cache: torch.Tensor,
    index_weights: torch.Tensor,
    index_weights_softmax_scale: float,
    index_weights_head_scale: float,
    use_fp4: bool = False,
):
    """Process sixteen adjacent heads per program for long DeepSeek FP8 batches."""
    q, cache, weights = index_q, index_q_cos_sin_cache, index_weights
    tokens = positions.numel()
    if (
        not use_fp4
        and 512 <= tokens < 2**18
        and positions.ndim == 1
        and q.shape == (tokens, 64, 128)
        and weights.shape == (tokens, 64)
        and cache.ndim == 2
        and cache.shape[1] == 64
        and cache.shape[0] > 0
        and q.dtype == weights.dtype == torch.bfloat16
        and positions.dtype == torch.int64
        and cache.dtype in (torch.float32, torch.bfloat16)
        and q.is_cuda
        and q.device.index == torch.cuda.current_device()
        and all(
            t.is_contiguous() and t.device == q.device
            for t in (q, weights, cache, positions)
        )
    ):
        arch = getattr(
            torch.cuda.get_device_properties(q.device), "gcnArchName", ""
        ).split(":")[0]
        if arch in ("gfx936", "gfx938"):
            logger.debug("GEMS_HYGON FUSED_INDEXER_Q_ROPE_QUANT")
            out = torch.empty_like(q, dtype=torch.float8_e4m3fn)
            scaled = torch.empty_like(weights, dtype=torch.float32)
            soft = arch == "gfx936"
            # Match the reference's separate FP32 products before BF16 rounding.
            _block[(tokens * 4,)](
                q,
                positions,
                cache,
                weights,
                out.view(torch.uint8) if soft else out,
                scaled,
                index_weights_softmax_scale,
                index_weights_head_scale,
                soft,
                enable_fp_fusion=False,
            )
            return out, scaled
    if use_fp4:
        return _generic(
            positions,
            q,
            cache,
            weights,
            index_weights_softmax_scale,
            index_weights_head_scale,
            use_fp4,
        )

    # Match the generic FP8 launch contract, including non-contiguous strides.
    assert positions.ndim == 1
    assert q.ndim == 3
    assert cache.ndim == 2
    logger.debug("GEMS_HYGON FUSED_INDEXER_Q_ROPE_QUANT fallback")
    _, heads, dim = q.shape
    scaled = torch.empty_like(weights, dtype=torch.float32)
    out = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    _fp8[(tokens, heads)](
        positions,
        q,
        q.stride(0),
        q.stride(1),
        cache,
        cache.stride(0),
        cache.size(-1) // 2,
        out,
        out.stride(0),
        out.stride(1),
        dim,
        weights,
        weights.stride(0),
        index_weights_softmax_scale,
        index_weights_head_scale,
        scaled,
        scaled.stride(0),
        num_warps=1,
    )
    return out, scaled
