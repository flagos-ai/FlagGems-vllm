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

"""Launch caching, TLE capabilities and coefficient math shared by Hygon shifted mHC paths."""

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from flaggems_vllm import runtime
from flaggems_vllm.utils import has_triton_tle

# The wide-row norm uses TLE shared memory. The gfx938 SGLang epilogue
# also uses extract_tile when the compiler provides it.
if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle.language as tle

        _HAS_TLE_GPU = (
            hasattr(tle, "gpu")
            and hasattr(tle.gpu, "alloc")
            and hasattr(tle.gpu, "local_ptr")
        )
    except ImportError:
        tle = None
        _HAS_TLE_GPU = False
else:
    tle = None
    _HAS_TLE_GPU = False

_HAS_TLE_EXTRACT = tle is not None and hasattr(tle, "extract_tile")


@triton.jit
def _normalize_mix(values, total, USE_RECIPROCAL: tl.constexpr):
    if USE_RECIPROCAL:
        # Sinkhorn totals are positive. Reuse a squared reciprocal square
        # root per row/column to avoid the HCU FP32 division fixup sequence.
        inv_sqrt = tl.rsqrt(total)
        return values * (inv_sqrt * inv_sqrt)
    return values / total


@triton.jit
def _store_pre_post(
    pre_proj,
    post_proj,
    rms_inv,
    token,
    scale_ptr,
    base_ptr,
    pre_out_ptr,
    post_out_ptr,
    HC: tl.constexpr,
    PRE_EPS: tl.constexpr,
    POST_MULT: tl.constexpr,
):
    idx = tl.arange(0, HC)
    scale_0 = tl.load(scale_ptr)
    scale_1 = tl.load(scale_ptr + 1)
    pre_logits = pre_proj * rms_inv * scale_0
    pre_logits += tl.load(base_ptr + idx)
    tl.store(pre_out_ptr + token * HC + idx, tl.sigmoid(pre_logits) + PRE_EPS)

    post_logits = post_proj * rms_inv
    post_logits = post_logits * scale_1 + tl.load(base_ptr + HC + idx)
    tl.store(post_out_ptr + token * HC + idx, tl.sigmoid(post_logits) * POST_MULT)


@triton.jit
def _store_comb(
    comb_proj,
    rms_inv,
    token,
    scale_ptr,
    base_ptr,
    comb_out_ptr,
    HC: tl.constexpr,
    SINK_EPS: tl.constexpr,
    SINK_REPEAT: tl.constexpr,
    USE_RECIPROCAL: tl.constexpr,
    UNROLL: tl.constexpr,
):
    idx = tl.arange(0, HC)
    comb_idx = idx[:, None] * HC + idx[None, :]
    scale_2 = tl.load(scale_ptr + 2)
    comb = comb_proj * rms_inv
    comb = comb * scale_2 + tl.load(base_ptr + 2 * HC + comb_idx)
    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = _normalize_mix(comb, tl.sum(comb, axis=1)[:, None], USE_RECIPROCAL)
    comb = comb + SINK_EPS
    comb = _normalize_mix(
        comb, tl.sum(comb, axis=0)[None, :] + SINK_EPS, USE_RECIPROCAL
    )
    # Only fixed, measured specializations opt into unrolling.
    for _ in tl.range(SINK_REPEAT - 1, loop_unroll_factor=UNROLL):
        comb = _normalize_mix(
            comb, tl.sum(comb, axis=1)[:, None] + SINK_EPS, USE_RECIPROCAL
        )
        comb = _normalize_mix(
            comb, tl.sum(comb, axis=0)[None, :] + SINK_EPS, USE_RECIPROCAL
        )
    tl.store(comb_out_ptr + token * HC * HC + comb_idx, comb)


@triton.jit
def _coeff_epilogue(
    pre_proj,
    post_proj,
    comb_proj,
    ssq,
    token,
    scale_ptr,
    base_ptr,
    pre_out_ptr,
    post_out_ptr,
    comb_out_ptr,
    K,
    RSUM_EPS: tl.constexpr,
    HC: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_MULT: tl.constexpr,
    SINK_REPEAT: tl.constexpr,
    USE_RECIPROCAL: tl.constexpr = False,
    UNROLL: tl.constexpr = None,
):
    """Produce all three mixes when the same program owns all columns."""
    rms_inv = tl.rsqrt(ssq / K + RSUM_EPS)
    _store_pre_post(
        pre_proj,
        post_proj,
        rms_inv,
        token,
        scale_ptr,
        base_ptr,
        pre_out_ptr,
        post_out_ptr,
        HC,
        PRE_EPS,
        POST_MULT,
    )
    _store_comb(
        comb_proj,
        rms_inv,
        token,
        scale_ptr,
        base_ptr,
        comb_out_ptr,
        HC,
        SINK_EPS,
        SINK_REPEAT,
        USE_RECIPROCAL,
        UNROLL,
    )


def _align_bits(tensors):
    bits = 0
    for i, tensor in enumerate(tensors):
        if tensor.data_ptr() % 16 == 0:
            bits |= 1 << i
    return bits


def _make_template(arg_names, num_args, kwargs, constexprs):
    """Map every kernel parameter to a call-time source.

    ``(0, i)`` reads positional arg ``i``, ``(1, name)`` reads ``kwargs[name]``
    and ``(2, value)`` is a constant captured at the first launch (the tuner's
    META and num_warps/num_stages are baked into the compiled kernel).
    """
    template = []
    for i, name in enumerate(arg_names):
        if i < num_args:
            template.append((0, i))
        elif name in kwargs:
            template.append((1, name))
        elif name in constexprs:
            template.append((2, constexprs[name]))
        else:
            return None
    return template


class _FastLauncher:
    """Launch the already-compiled kernel without LibEntry's per-call key work.

    LibEntry rebuilds a specialization key from every argument on each call and
    the Hygon key path additionally asks the HIP backend for a per-tensor
    specialization; for these 15-20 argument kernels that costs 80-150 us, which
    dwarfs the kernels themselves on decode shapes.  The kernels here are
    fixed-shape and their tuner config is stable per key, so after the first
    (tuning) launch the compiled kernel is invoked directly (~6 us).  The
    fallback is the normal LibEntry path whenever the template cannot be
    reconstructed.
    """

    def __init__(self, name, kernel):
        self.name = name
        self.kernel = kernel
        self.cache: dict = {}
        self.disabled = False

    def __call__(self, scalars, grid, args, kwargs, *, fixed_context=None):
        if fixed_context is not None:
            # The SGLang kernels take a validated, fixed set of dtypes.
            # Tensor arguments precede the optional run-time row count.
            device, stream = fixed_context
            tensors = args if isinstance(args[-1], torch.Tensor) else args[:-1]
            key = (device, scalars, _align_bits(tensors))
        else:
            tensors = [arg for arg in args if isinstance(arg, torch.Tensor)]
            key = (
                self.name,
                scalars,
                _align_bits(tensors),
                tuple(tensor.dtype for tensor in tensors),
                runtime.torch_device_fn.current_device(),
            )
        entry = self.cache.get(key)
        if entry is None:
            if self.disabled:
                self.kernel[grid](*args, **kwargs)
                return
            compiled, constexprs = self.kernel[grid](*args, **kwargs)
            if fixed_context is not None:
                # Fixed SGLang kernels have only constexpr kwargs after args.
                tail = self.kernel.arg_names[len(args) :]
                template = tuple(kwargs[name] for name in tail)
            else:
                template = _make_template(
                    self.kernel.arg_names, len(args), kwargs, constexprs
                )
                if template is None:
                    self.disabled = True
                    return
            if callable(grid):
                meta = {
                    **dict(zip(self.kernel.arg_names, args)),
                    **kwargs,
                    **constexprs,
                }
                resolved = grid(meta)
            else:
                resolved = grid
            full_grid = tuple(resolved) + (1, 1)
            if len(self.cache) >= 256:
                self.cache.clear()
            self.cache[key] = (
                compiled,
                template,
                full_grid,
            )
            return
        compiled, template, full_grid = entry
        if fixed_context is not None:
            all_args = args + template
        else:
            all_args = []
            for kind, value in template:
                if kind == 0:
                    all_args.append(args[value])
                elif kind == 1:
                    all_args.append(kwargs[value])
                else:
                    all_args.append(value)
            stream = driver.active.get_current_stream(
                driver.active.get_current_device()
            )
        enter = triton.knobs.runtime.launch_enter_hook
        exit_ = triton.knobs.runtime.launch_exit_hook
        launch_metadata = None
        if enter is not None:
            launch_metadata = compiled.launch_metadata(full_grid, stream, *all_args)
        compiled.run(
            full_grid[0],
            full_grid[1],
            full_grid[2],
            stream,
            compiled.function,
            compiled.packed_metadata,
            launch_metadata,
            enter,
            exit_,
            *all_args,
        )
