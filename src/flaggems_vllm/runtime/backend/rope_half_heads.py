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

"""Private head-dim 64 RoPE kernels for opt-in backend overrides."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.rotary_embedding import _head_loop_warps, _rope_multiply_add
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils import triton_lang_extension as ext


@triton.jit
def _rope_half_heads(
    src, dst, src_stride_h, dst_stride_h, cos, sin, HEADS: tl.constexpr
):
    # One lane owns both outputs of a pair. Tile the heads together so a
    # narrow head does not require a separate iteration of the head loop.
    heads = tl.arange(0, triton.next_power_of_2(HEADS))[:, None]
    pair = tl.arange(0, 32)[None, :]
    valid = heads < HEADS
    src_cols = heads * src_stride_h + pair
    dst_cols = heads * dst_stride_h + pair
    x = tl.load(src + src_cols, valid, other=0.0)
    y = tl.load(src + src_cols + 32, valid, other=0.0)
    first = _rope_multiply_add(x, cos, y, -sin)
    second = _rope_multiply_add(y, cos, x, sin)
    tl.store(dst + dst_cols, first, valid)
    tl.store(dst + dst_cols + 32, second, valid)


@libentry()
@triton.jit
def _paired_rope_kernel(
    Q,
    K,
    C,
    S,
    P,
    OQ,
    OK,
    qs,
    qh,
    ks,
    kh,
    cs,
    ss,
    ps,
    oqs,
    oqh,
    oks,
    okh,
    seq_len,
    limit,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
):
    row = ext.program_id(0)
    if P is None:
        pos = row % seq_len
    else:
        pos = tl.load(P + row * ps)
    tl.device_assert((pos >= 0) & (pos < limit), "position id out of bound")
    pair = tl.arange(0, 32)[None, :]
    cos = tl.load(C + pos * cs + pair).to(tl.float32)
    sin = tl.load(S + pos * ss + pair).to(tl.float32)
    _rope_half_heads(Q + row * qs, OQ + row * oqs, qh, oqh, cos, sin, Q_HEADS)
    _rope_half_heads(K + row * ks, OK + row * oks, kh, okh, cos, sin, K_HEADS)


def try_paired_rope(q, k, cos, sin, position_ids, *, max_fp32_tokens, num_warps=None):
    """Return None for inputs that need the generic checks or head loop."""
    if not (
        q.ndim in (3, 4)
        and q.shape[:-2] == k.shape[:-2]
        and q.shape[-1] == k.shape[-1] == 64
        and 0 < q.shape[-2] <= 8
        and 0 < k.shape[-2] <= 8
        and q.dtype == k.dtype
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and cos.ndim == 2
        and cos.shape == sin.shape
        and cos.shape[1] == 32
        and q.stride(-1) == k.stride(-1) == cos.stride(-1) == sin.stride(-1) == 1
    ):
        return None

    if position_ids is None:
        if q.ndim != 4 or q.size(1) > cos.size(0):
            return None
        seq_len = q.size(1)
    else:
        if position_ids.shape != q.shape[:-2] or position_ids.dtype not in (
            torch.int32,
            torch.int64,
        ):
            return None
        position_ids = position_ids.view(-1)
        seq_len = None

    q_flat = q.view(-1, q.size(-2), 64)
    k_flat = k.view(-1, k.size(-2), 64)
    tokens = q_flat.size(0)
    if not tokens or (q.dtype == torch.float32 and tokens > max_fp32_tokens):
        return None

    oq, ok = torch.empty_like(q_flat), torch.empty_like(k_flat)
    if oq.stride(-1) != 1 or ok.stride(-1) != 1:
        return None
    if num_warps is None:
        num_warps = _head_loop_warps(tokens, 64)
    options = {} if num_warps is None else {"num_warps": num_warps}
    with torch_device_fn.device(q.device):
        _paired_rope_kernel[(tokens,)](
            q_flat,
            k_flat,
            cos,
            sin,
            position_ids,
            oq,
            ok,
            q_flat.stride(0),
            q_flat.stride(1),
            k_flat.stride(0),
            k_flat.stride(1),
            cos.stride(0),
            sin.stride(0),
            position_ids.stride(0) if position_ids is not None else 0,
            oq.stride(0),
            oq.stride(1),
            ok.stride(0),
            ok.stride(1),
            seq_len,
            cos.size(0),
            q.size(-2),
            k.size(-2),
            **options,
        )
    return oq.view(q.shape), ok.view(k.shape)


@triton.jit
def _rotate_interleaved(x, cos, sin, HEADS: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (HEADS, 32, 2)))
    real = even * cos - odd * sin
    imag = odd * cos + even * sin
    return tl.reshape(tl.join(real, imag), (HEADS, 64))


@libentry()
@triton.jit
def _interleaved_bf16_kernel(Q, K, C, S, P, OQ, OK, qs, qh, ks, cs, ss, ps, limit):
    # One program owns a token. Load all 16 Q heads and K once, sharing
    # the same 32 coefficient pairs without a serial loop over heads.
    row = ext.program_id(0)
    pos = tl.load(P + row * ps)
    tl.device_assert((pos >= 0) & (pos < limit), "position id out of bound")
    pair = tl.arange(0, 32)[None, :]
    cos = tl.load(C + pos * cs + pair).to(tl.float32)
    sin = tl.load(S + pos * ss + pair).to(tl.float32)

    heads = tl.arange(0, 16)[:, None]
    cols = tl.arange(0, 64)[None, :]
    q = tl.load(Q + row * qs + heads * qh + cols)
    k = tl.load(K + row * ks + cols)
    oq = _rotate_interleaved(q, cos, sin, 16)
    ok = _rotate_interleaved(k, cos, sin, 1)
    tl.store(OQ + (row * 16 + heads) * 64 + cols, oq)
    tl.store(OK + row * 64 + cols, ok)


def try_interleaved_rope(q, k, cos, sin, position_ids, *, num_warps):
    """Handle BF16 interleaved 16Q/1K views with explicit positions."""
    if (
        q.ndim == 3
        and q.size(0) > 0
        and q.shape[1:] == (16, 64)
        and k.shape == (q.size(0), 1, 64)
        and position_ids is not None
        and position_ids.shape == (q.size(0),)
        and position_ids.dtype in (torch.int32, torch.int64)
        and cos.ndim == 2
        and cos.shape == sin.shape
        and cos.size(1) == 32
        and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
        and q.stride(-1) == k.stride(-1) == cos.stride(-1) == sin.stride(-1) == 1
    ):
        oq = torch.empty_like(q, memory_format=torch.contiguous_format)
        ok = torch.empty_like(k, memory_format=torch.contiguous_format)
        with torch_device_fn.device(q.device):
            _interleaved_bf16_kernel[(q.size(0),)](
                q,
                k,
                cos,
                sin,
                position_ids,
                oq,
                ok,
                q.stride(0),
                q.stride(1),
                k.stride(0),
                cos.stride(0),
                sin.stride(0),
                position_ids.stride(0),
                cos.size(0),
                num_warps=num_warps,
                num_stages=1,
            )
        return oq, ok
    return None
