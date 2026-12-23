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
import threading
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.rotary_embedding import _rope_multiply_add, _rope_pair_inplace
from flaggems_vllm.ops.rotary_embedding import apply_rotary_pos_emb as _generic_rope
from flaggems_vllm.runtime import device, torch_device_fn
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils import triton_lang_extension as ext

try:
    from torch_musa._MUSAC import _musa_getCurrentRawStream as _current_stream
except ImportError:
    _current_stream = None

logger = logging.getLogger(__name__)
_launch = threading.local()
_tensor_guard = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)


def _has_pair_layout():
    if device.vendor_name != "mthreads":
        return False
    try:
        from triton.experimental import tle as api
        from triton.experimental.tle import language

        if not hasattr(language.gpu, "BlockEncoding"):
            return False
        if hasattr(api, "is_tle_supported"):
            return api.is_tle_supported("gpu.set_layout")
        return api.is_primitive_supported("mthreads", "gpu.set_layout")
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError):
        return False


_HAS_PAIR_LAYOUT = tl.constexpr(_has_pair_layout())
if _HAS_PAIR_LAYOUT.value:
    from triton.experimental.tle import language as tle

    _PAIR_LAYOUT = tl.constexpr(tle.gpu.BlockEncoding([1, 2], [1, 32], [4, 1], [1, 0]))
else:
    tle = _PAIR_LAYOUT = None


@triton.jit
def _musa_rotate_pairs(src, dst, offsets, out_offsets, cos, sin, HEADS: tl.constexpr):
    x = tl.load(src + offsets)
    if _HAS_PAIR_LAYOUT and HEADS == 1 and dst is None:
        # Keep both K elements in the same lane through split, join and store.
        x = tle.gpu.set_layout(x, _PAIR_LAYOUT)
    even, odd = tl.split(tl.reshape(x, (HEADS, 32, 2)))
    a = _rope_multiply_add(even, cos, -odd, sin)
    b = _rope_multiply_add(odd, cos, even, sin)
    result = tl.reshape(tl.join(a, b), (HEADS, 64))
    # Each tile owns whole pairs. In-place outputs retain the projection strides.
    if dst is None:
        tl.store(src + offsets, result)
    else:
        tl.store(dst + out_offsets, result)


@libentry()
@triton.jit
def _musa_interleaved_kernel(
    Q, K, C, S, P, OQ, OK, qs, qh, ks, cs, ss, limit, HEADS: tl.constexpr
):
    # Split the 16 query heads across programs. Only tile zero owns K.
    if HEADS == 16:
        row = ext.program_id(0)
        tile = 0
    else:
        tile = ext.program_id(0)
        row = ext.program_id(1)
    pos = tl.load(P + row)
    tl.device_assert(pos < limit, "position id out of bound")
    idx = tl.arange(0, 32)[None, :]
    cos = tl.load(C + pos * cs + idx).to(tl.float32)
    sin = tl.load(S + pos * ss + idx).to(tl.float32)
    heads = tile * HEADS + tl.arange(0, HEADS)[:, None]
    cols = tl.arange(0, 64)[None, :]
    _musa_rotate_pairs(
        Q,
        OQ,
        row * qs + heads * qh + cols,
        (row * 16 + heads) * 64 + cols,
        cos,
        sin,
        HEADS,
    )
    if tile == 0:
        _musa_rotate_pairs(K, OK, row * ks + cols, row * 64 + cols, cos, sin, 1)


@libentry()
@triton.jit
def _musa_neox_inplace_kernel(Q, K, C, S, P, cs, ss, limit):
    # One program owns the eight dense Q heads and the shared K for this token.
    row = ext.program_id(0)
    pos = tl.load(P + row)
    tl.device_assert(pos < limit, "position id out of bound")
    pair = tl.arange(0, 32)
    cos = tl.load(C + pos * cs + pair).to(tl.float32)
    sin = tl.load(S + pos * ss + pair).to(tl.float32)
    q = Q + row * 512 + tl.arange(0, 8)[:, None] * 64 + pair[None, :]
    k = K + row * 64 + pair
    _rope_pair_inplace(q, q + 32, pair[None, :] < 32, cos[None, :], sin[None, :])
    _rope_pair_inplace(k, k + 32, pair < 32, cos, sin)


def _bind_interleaved(tensors, run, params, dev, compiled):
    # TensorGuards compares exact sizes, strides, device and dtype in C++.
    # The guard does not cover storage offsets, so recheck alignment on hits.
    if _tensor_guard is None or any(type(t) is not torch.Tensor for t in tensors):
        return
    if any(t.device != dev for t in tensors):
        return
    try:
        guard = _tensor_guard(
            *tensors,
            dynamic_dims_sizes=[list(t.shape) for t in tensors],
            dynamic_dims_strides=[list(t.stride()) for t in tensors],
        )
    except TypeError:
        return
    # FlagTree MUSA accepts addresses directly for plain tensor arguments.
    # Keep tensor arguments for instrumented launches and unknown launchers.
    use_ptrs = (
        getattr(compiled.metadata, "backend_name", None) == "musa"
        and getattr(compiled.metadata, "triton_version", None) == "3.6.0"
        and getattr(compiled.run, "_debug_enabled", None) is False
        and getattr(compiled.run, "_needs_runtime_expansion", None) is False
    )
    _launch.interleaved = (guard.check, dev.index, run, params, use_ptrs)


def _try_interleaved(q, k, cos, sin, pos):
    cached = getattr(_launch, "interleaved", None)
    if cached is None:
        return False
    matches, index, run, params, use_ptrs = cached
    if not matches(q, k, cos, sin, pos) or index != torch_device_fn.current_device():
        return False
    qp, kp, cp, sp, pp = (
        q.data_ptr(),
        k.data_ptr(),
        cos.data_ptr(),
        sin.data_ptr(),
        pos.data_ptr(),
    )
    if (qp | kp | cp | sp | pp) & 15:
        return False
    stream = _current_stream(index) if _current_stream is not None else None
    if (
        use_ptrs
        and not getattr(triton.knobs.runtime.launch_enter_hook, "calls", True)
        and not getattr(triton.knobs.runtime.launch_exit_hook, "calls", True)
    ):
        run(qp, kp, cp, sp, pp, *params, stream=stream)
    else:
        run(q, k, cos, sin, pos, *params, stream=stream)
    return True


def _launch_inplace(kernel, grid, q, k, cos, sin, pos, params):
    # Keep one aligned specialization per thread. The bound runner reads the
    # current stream on every call. It holds no tensor or device address.
    dev = q.device
    args = (q, k, cos, sin, pos, *params)
    if dev.index != torch_device_fn.current_device():
        with torch_device_fn.device(dev):
            kernel[grid](*args, num_warps=4, num_stages=1)
        return
    aligned = (
        q.data_ptr() | k.data_ptr() | cos.data_ptr() | sin.data_ptr() | pos.data_ptr()
    ) % 16 == 0
    key = (kernel, dev, grid, q.dtype, pos.dtype, params)
    cached = getattr(_launch, "last", None)
    if aligned and cached is not None and cached[0] == key:
        stream = _current_stream(dev.index) if _current_stream is not None else None
        cached[1](*args, stream=stream)
        return
    compiled, _ = kernel[grid](*args, num_warps=4, num_stages=1)
    if aligned and triton.__version__.startswith("3.6.") and compiled is not None:
        run = compiled[grid]
        _launch.last = (key, run)
        if kernel is _musa_interleaved_kernel and pos.ndim == 1:
            _bind_interleaved((q, k, cos, sin, pos), run, params, dev, compiled)


def apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids: Optional[torch.IntTensor] = None,
    rotary_interleaved: bool = False,
    inplace: bool = False,
):
    logger.debug("GEMS_MTHREADS ROTARY_POS_EMBEDDING")
    if (
        inplace
        and rotary_interleaved
        and position_ids is not None
        and _try_interleaved(q, k, cos, sin, position_ids)
    ):
        return q, k
    n_tokens = position_ids.numel() if position_ids is not None else 0
    # Avoid flattening dense NeoX inputs or specializing on batch/sequence size.
    neox = (
        inplace
        and not rotary_interleaved
        and q.shape[-2:] == (8, 64)
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and q.is_contiguous()
        and k.is_contiguous()
    )
    # Keep the existing token limit for out-of-place calls.
    interleaved = (
        rotary_interleaved
        and (inplace or n_tokens <= 256)
        and q.shape[-2:] == (16, 64)
        and q.dtype == torch.bfloat16
    )
    if (
        (neox or interleaved)
        and n_tokens > 0
        and q.shape[:-2] == k.shape[:-2] == position_ids.shape
        and k.shape[-2:] == (1, 64)
        and cos.ndim == 2
        and cos.shape == sin.shape
        and cos.shape[1] == 32
        and q.dtype == k.dtype == cos.dtype == sin.dtype
        and position_ids.dtype in (torch.int32, torch.int64)
        and position_ids.is_contiguous()
        and q.stride(-1) == k.stride(-1) == cos.stride(-1) == sin.stride(-1) == 1
    ):
        cache_args = (cos.stride(0), sin.stride(0), cos.shape[0])
        if neox:
            _launch_inplace(
                _musa_neox_inplace_kernel,
                (n_tokens, 1, 1),
                q,
                k,
                cos,
                sin,
                position_ids,
                cache_args,
            )
            return q, k

        q_flat = q if q.ndim == 3 else q.view(n_tokens, 16, 64)
        k_flat = k if k.ndim == 3 else k.view(n_tokens, 1, 64)
        strides = (q_flat.stride(0), q_flat.stride(1), k_flat.stride(0))
        if inplace:
            # Long inputs reuse the table across all heads in one program
            # per token. Axis zero accommodates more than 65535 tokens.
            heads = 4 if n_tokens <= 256 else 16
            grid = (4, n_tokens, 1) if heads == 4 else (n_tokens, 1, 1)
            _launch_inplace(
                _musa_interleaved_kernel,
                grid,
                q_flat,
                k_flat,
                cos,
                sin,
                position_ids,
                (None, None, *strides, *cache_args, heads),
            )
            return q, k

        q_embed = torch.empty_like(q_flat)
        k_embed = torch.empty_like(k_flat)
        if q_embed.is_contiguous() and k_embed.is_contiguous():
            with torch_device_fn.device(q.device):
                _musa_interleaved_kernel[(4, n_tokens)](
                    q_flat,
                    k_flat,
                    cos,
                    sin,
                    position_ids,
                    q_embed,
                    k_embed,
                    *strides,
                    *cache_args,
                    HEADS=4,
                    num_warps=4,
                    num_stages=1,
                )
            return q_embed.view(q.shape), k_embed.view(k.shape)

    return _generic_rope(q, k, cos, sin, position_ids, rotary_interleaved, inplace)
