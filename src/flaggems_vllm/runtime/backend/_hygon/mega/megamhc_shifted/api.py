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

"""Host API for Hygon MegaMHC Shifted."""

from contextlib import nullcontext
from functools import lru_cache
from itertools import groupby
from threading import RLock
from typing import NamedTuple, Optional

import torch
import triton
from triton.runtime import driver

from flaggems_vllm.ops.mhc.mhc_shifted_post_pre import _check_common

from . import _host, kernel
from ._mhc_shared import _HAS_TLE_EXTRACT, _align_bits
from .kernel import (
    _mega_mhc_shifted_mix_kernel,
    _mega_mhc_shifted_post_norm_kernel,
    _mega_mhc_shifted_project_kernel,
)

__all__ = ["mega_mhc_shifted", "prepare_jit"]

_STANDARD = (1e-20, 1e-6, 1e-6, 2.0, 20, 1e-20)
_ENTRIES = (
    _mega_mhc_shifted_post_norm_kernel,
    _mega_mhc_shifted_project_kernel,
    _mega_mhc_shifted_mix_kernel,
)


class _Plan(NamedTuple):
    post: tuple
    project: Optional[tuple]
    mix: tuple


# Y and Z are fixed by the schedule. Supply the current X dimension,
# stream and tensor addresses on every launch, including cache hits.
_PLANS = {}
_EMPTY = nullcontext()
_KNOBS = getattr(triton, "knobs", None)
_HOOK_CHAIN = getattr(_KNOBS, "HookChain", None)
_HCU_KNOBS = getattr(_KNOBS, "hcu", None)
_MAX_PLANS = 256


def _bind(kernel, grid, args, **meta):
    """The first LibEntry invocation both compiles and launches the kernel."""
    compiled, _ = kernel[grid](*args, **meta)
    tail = tuple(meta[key] for key in kernel.arg_names[len(args) :])
    return (
        compiled,
        grid[1],
        grid[2],
        tail,
        compiled.run,
        compiled.function,
        compiled.packed_metadata,
    )


def _can_submit():
    return _host.ENABLED and _empty_hooks() and _host.hooks_clear(_ENTRIES)


def _launch(plan, grid_x, args, stream, fast):
    kernel, grid_y, grid_z, tail, run, func, meta = plan
    if fast:
        # No launch metadata or callbacks are needed for empty hook chains.
        run(
            grid_x,
            grid_y,
            grid_z,
            stream,
            func,
            meta,
            None,
            None,
            None,
            *args,
            *tail,
        )
    else:
        kernel[(grid_x, grid_y, grid_z)](*args, *tail, stream=stream)


def _specialization_key(x, r, norm, fn, outputs):
    # Only X, Residual, Weight and Fn specialize on the input
    # pointer attributes. The small gate tensors are runtime operands.
    # Empty-like outputs and per-call scratch use fresh aligned storage
    # bounded by the residual size. Offset inputs can be views of much
    # larger allocations, even for one row.
    buffers = getattr(_HCU_KNOBS, "use_buffer_ops", True)
    ptr = x.data_ptr() | r.data_ptr() | norm.data_ptr() | fn.data_ptr()
    if not (ptr & 15):
        if not buffers:
            return False
        if (
            x.untyped_storage().nbytes()
            | r.untyped_storage().nbytes()
            | norm.untyped_storage().nbytes()
            | fn.untyped_storage().nbytes()
        ) < 2**31:
            return True
    layout = (x, r, norm, fn) + outputs
    ranges = (
        tuple(t.untyped_storage().nbytes() < (1 << 31) for t in layout)
        if buffers
        else None
    )
    return ranges, _align_bits(layout)


def _empty_hooks():
    if _HOOK_CHAIN is None:
        return False
    enter = _KNOBS.runtime.launch_enter_hook
    leave = _KNOBS.runtime.launch_exit_hook
    return (
        type(enter) is _HOOK_CHAIN
        and type(leave) is _HOOK_CHAIN
        and not enter.calls
        and not leave.calls
    )


@lru_cache(maxsize=None)
def _check_device(device):
    props = torch.cuda.get_device_properties(device)
    if getattr(props, "gcnArchName", "").partition(":")[0] != "gfx938":
        raise NotImplementedError("MegaMHC Shifted requires gfx938")
    return props.multi_processor_count


# gfx938 geometry. The model ABI fixes four residual streams and 24 logits.
_HIDDEN = 5120
_STREAMS = 4
_LOGITS = _STREAMS * (_STREAMS + 2)
_K = _HIDDEN * _STREAMS
_WAVE = 64
_MMA = 16
_PANEL = 2 * _MMA
_POST_WARPS = 8
_DIRECT_GROUPS = _LOGITS // 8

# Offline gfx938 calibration, expressed as work per CU. These credits
# approximate the extra memory traffic that one saved launch can offset.
# The Mega contract comes from the Eager prefill path. The default path
# also runs inside decode graphs, where launch costs are much smaller.
_GRAPH_CREDIT = 320 * 1024
_EAGER_CREDIT = 1280 * 1024
_POST_BYTES_PER_CU = 256 * 1024
_TARGET_WAVES_PER_CU = 8
_WEIGHT_BYTES = _K * _LOGITS * 4
_POST_REREAD_BYTES = (_DIRECT_GROUPS - 1) * (_STREAMS + 1) * _HIDDEN * 2
_POST_ROW_BYTES = (2 * _STREAMS + 2) * _HIDDEN * 2


def _schedule(n, cu, mega_boundary, use_tle):
    """Return the Post tiles, projection splits, mix layout and optional GEMM tile."""
    row_tiles = (n + _PANEL - 1) // _PANEL
    # Direct programs reload all projection weights for each row and
    # repeat the Post reads. GEMM reuses the weights within an M tile.
    extra_bytes = (n - row_tiles) * _WEIGHT_BYTES + n * _POST_REREAD_BYTES
    credit = cu * (_EAGER_CREDIT if mega_boundary else _GRAPH_CREDIT)
    if use_tle and extra_bytes < credit:
        # Prefer a four-element vector unless the resulting grid
        # would leave some CUs idle.
        wide = _HIDDEN // (_WAVE * 4)
        tiles = _HIDDEN // _WAVE if n * _DIRECT_GROUPS * wide < cu else wide
        return tiles, tiles, True, None

    # Full rows save the intermediate layer write and read. Split the
    # hidden dimension when the work per CU is too low to hide latency.
    tiled = n * _POST_ROW_BYTES < cu * _POST_BYTES_PER_CU
    tiles = _HIDDEN // (_WAVE * _POST_WARPS) if tiled else 1
    split_outputs = use_tle and 2 * n <= cu
    if row_tiles == 1:
        # A single M tile has no row parallelism. Assign a wave to each
        # native matrix tile and split K at every projection tile.
        bm = (n + _MMA - 1) // _MMA * _MMA
        bk = 2 * _WAVE
        warps = (bm // _MMA) * (_PANEL // _MMA)
        return tiles, _K // bk, split_outputs, (bm, bk, warps)

    # Multi-tile GEMM uses one wave per program. Select the fewest
    # measured splits that can supply the desired wavefronts. Each
    # candidate covers a whole number of K tiles without padding.
    required = (cu * _TARGET_WAVES_PER_CU + row_tiles - 1) // row_tiles
    segments = _K // _WAVE
    splits = segments // 10
    if splits < required:
        splits = segments // 4
    # Wider rows have enough independent work. Limit their partial
    # writes and the cost of the final reduction.
    if splits < required and tiled:
        splits = segments // 2
    return tiles, splits, split_outputs, (_PANEL, _WAVE, 1)


def _reduction_block(splits):
    # For uneven reductions, select an exact power-of-two factor so
    # equivalent runtime row counts use the same reduction loop.
    if _HAS_TLE_EXTRACT and (splits & (splits - 1)):
        return min(8, splits & -splits)
    return triton.next_power_of_2(splits)


def _jit_table(cu, mega):
    # Any larger BF16 residual exceeds the HCU 32-bit storage range.
    # Keep one interval per schedule, never an exact-N dispatch table.
    last = (2**31 - 1) // (2 * _K)

    def select(n):
        return _schedule(n, cu, mega, _HAS_TLE_EXTRACT)

    rows = []
    for (tiles, splits, split, gemm), group in groupby(range(1, last + 1), select):
        rows.append(
            (
                max(group),
                tiles,
                splits,
                _reduction_block(splits),
                triton.next_power_of_2(tiles),
                *(gemm or (0, 0, 0)),
                split,
            )
        )
    return rows


_RUNNERS = {}
_INIT_LOCK = RLock()
_ACTIVE = None


def _get_runner(device):
    """Publish only fully prepared tables. Do not build anything in capture."""
    global _ACTIVE
    if device in _RUNNERS:
        runner = _RUNNERS[device]
        _ACTIVE = runner
        return runner
    ext = _host.extension()
    if (
        ext is None
        or torch.cuda.is_current_stream_capturing()
        or device != torch.cuda.current_device()
    ):
        return None
    with _INIT_LOCK:
        if device not in _RUNNERS:
            cu = _check_device(device)
            tables = tuple(_jit_table(cu, mega) for mega in (False, True))
            runner = ext._MegaMHCShifted(
                kernel.__file__, device, _HAS_TLE_EXTRACT, tables
            )
            runner.prepare()
            _RUNNERS[device] = runner
        runner = _RUNNERS[device]
        _ACTIVE = runner
    return runner


def prepare_jit():
    """Preload both regular V4.1 eager schedules on the current BW1101.

    Call after selecting the worker device, before capture. Returns the
    number of distinct signatures, or zero without the optional extension.
    """
    if not _host.ENABLED or not _HAS_TLE_EXTRACT or _host.extension() is None:
        return 0
    if not _can_submit() or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prepare mHC outside graph capture and instrumentation")
    return _get_runner(torch.cuda.current_device()).prepare()


def mega_mhc_shifted(
    x,
    residual,
    post_layer_mix,
    comb_res_mix,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    pre_mix=None,
    norm_weight=None,
    norm_eps=1e-6,
    capture_aux=False,
    *,
    stream=None,
    reduce_results=False,
    mega_boundary=False,
):
    """MegaMHC Shifted for regular DeepSeek-V4.1 boundaries on Hygon gfx938.

    Takes a reduced sublayer output, the previous mixes and the *next*
    sublayer's FP32 projection parameters. Combine uses the carried
    ``pre_mix``. Returns ``(residual_cur, post_mix, comb_mix, layer_input,
    next_pre, aux)``, with an empty ``aux``. The kernels use the current
    stream and per-call scratch. The caller handles model entry, exit
    and row selection.

    Row counts are runtime values. The Post kernel can also perform
    the FP32 projection. Larger workloads use a separate tiled GEMM.
    The optional HCU extension uses libtriton_jit for V4.1 eager calls.
    Use prepare_jit() to preload it before serving, or allow lazy JIT. Set
    FLAGGEMS_MEGAMHC_SHIFTED_CPP=0 before import to use Triton launches.

    Set mega_boundary=True for the native Mega mHC prefill boundary
    (BF16 round-to-nearest-even). The default matches AITER truncation.
    The caller must select by boundary because both paths can share N.
    """
    if not isinstance(mega_boundary, bool):
        raise TypeError("mega_boundary must be a bool")
    if reduce_results or capture_aux or stream is not None:
        raise NotImplementedError(
            "MegaMHC Shifted requires reduced inputs, no auxiliary output and the current stream"
        )
    # The C++ path checks the current stream and every input on each call.
    # Use the Python path for instrumentation, capture and other numerics.
    if (
        _host.ENABLED
        and _HAS_TLE_EXTRACT
        and _host.extension() is not None
        and (
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_eps,
        )
        == _STANDARD
        and _empty_hooks()
        and _host.hooks_clear(_ENTRIES)
    ):
        submit = _ACTIVE
        if submit is None and isinstance(x, torch.Tensor) and x.is_cuda:
            submit = _get_runner(x.device.index)
        if submit is not None:
            tensors = (
                x,
                residual,
                post_layer_mix,
                comb_res_mix,
                pre_mix,
                norm_weight,
                fn,
                hc_scale,
                hc_base,
            )
            result = submit(tensors, mega_boundary)
            if result is not None:
                return result
            if (
                isinstance(x, torch.Tensor)
                and x.is_cuda
                and x.device.index != submit.device
            ):
                other = _get_runner(x.device.index)
                if other is not None:
                    result = other(tensors, mega_boundary)
                    if result is not None:
                        return result

    n, hc, h, _ = _check_common(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        pre_mix,
        norm_weight,
        sinkhorn_repeat,
        norm_eps,
    )
    if (hc, h) != (_STREAMS, _HIDDEN) or pre_mix is None or norm_weight is None:
        raise NotImplementedError(
            "MegaMHC Shifted requires four 5120-wide streams, carried pre_mix and norm_weight"
        )
    if (
        x.dtype != torch.bfloat16
        or norm_weight.dtype != torch.bfloat16
        or not norm_weight.is_contiguous()
    ):
        raise NotImplementedError(
            "MegaMHC Shifted requires contiguous BF16 x and norm_weight"
        )
    device = residual.device
    if not (
        device
        == x.device
        == post_layer_mix.device
        == comb_res_mix.device
        == fn.device
        == hc_scale.device
        == hc_base.device
        == pre_mix.device
        == norm_weight.device
    ):
        raise ValueError("All mHC inputs must be on the same device")
    cu = _check_device(device.index)

    k = hc * h
    updated = torch.empty_like(residual)
    layer = torch.empty_like(x)
    aux = x.new_empty((0, h))
    post = pre_mix.new_empty((n, 4, 1))
    comb = torch.empty_like(comb_res_mix)
    next_pre = torch.empty_like(pre_mix)
    if n == 0:
        return updated, post, comb, layer, next_pre, aux
    schedule = _schedule(n, cu, mega_boundary, _HAS_TLE_EXTRACT)
    tiles, splits, split_outputs, gemm = schedule
    fuse_projection = gemm is None
    if not fuse_projection:
        bm, bk, warps = gemm
    norm_block = _POST_WARPS * _WAVE
    # Row-major [splits, n, 24] partials followed by n projection sums
    # or [n, 2, tiles] sums for both projection and layer normalization.
    stats_width = 1 if tiles == 1 else 2 * tiles
    scratch = pre_mix.new_empty((n * (splits * _LOGITS + stats_width),))
    settings = (
        norm_eps,
        mega_boundary,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        _HAS_TLE_EXTRACT,
    )
    context = (
        _EMPTY
        if torch.cuda.current_device() == device.index
        else torch.cuda.device(device)
    )
    with context:
        stream = driver.active.get_current_stream(device.index)
        post_args = (
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            pre_mix,
            norm_weight,
            updated,
            layer,
            scratch,
            fn,
            splits * _LOGITS,
        )
        if not fuse_projection:
            project_args = (updated, fn, scratch, n)
        mix_args = (
            scratch,
            hc_scale,
            hc_base,
            next_pre,
            post,
            comb,
            layer,
            norm_weight,
            n,
        )
        # _check_common and the checks above fix all dtypes. Preserve each
        # pointer's alignment specialization, including offset views.
        # Cache by schedule. The row count changes the launch grid.
        outputs = (updated, layer, scratch, next_pre, post, comb)
        # The flattened residual has the largest addressable index.
        # Widen only when the row-stride product can overflow int32.
        wide_offsets = n * k > 2**31 - 1
        key = (
            device.index,
            wide_offsets,
            schedule,
            *settings,
            _specialization_key(x, residual, norm_weight, fn, outputs),
        )
        plan = _PLANS.get(key)
        if plan is None:
            # Only the explicitly written FMAs can contract. The carried
            # pre_mix products and additions must round separately.
            first = _bind(
                _mega_mhc_shifted_post_norm_kernel,
                (n, tiles, 3 if fuse_projection else 1),
                post_args,
                H=h,
                WIDE_OFFSETS=wide_offsets,
                EPS=norm_eps,
                BLOCK=h // tiles if tiles > 1 else 1024,
                FUSE_PROJECTION=fuse_projection,
                MEGA=mega_boundary,
                TILES=tiles,
                num_warps=1 if tiles > 1 else _POST_WARPS,
                num_stages=1,
                enable_fp_fusion=False,
            )
            second = None
            if not fuse_projection:
                second = _bind(
                    _mega_mhc_shifted_project_kernel,
                    ((n + bm - 1) // bm, splits, 1),
                    project_args,
                    K=k,
                    WIDE_OFFSETS=wide_offsets,
                    SPLITS=splits,
                    BLOCK_M=bm,
                    BLOCK_K=bk,
                    num_warps=warps,
                    num_stages=1,
                    kpack=2,
                )
            third = _bind(
                _mega_mhc_shifted_mix_kernel,
                (
                    n,
                    (2 if split_outputs else 1) + (h // norm_block if tiles > 1 else 0),
                    1,
                ),
                mix_args,
                K=k,
                WIDE_OFFSETS=wide_offsets,
                SPLITS=splits,
                BLOCK_S=_reduction_block(splits),
                RMS_EPS=rms_eps,
                PRE_EPS=hc_pre_eps,
                SINK_EPS=hc_sinkhorn_eps,
                POST_MULT=hc_post_mult_value,
                ITERS=sinkhorn_repeat,
                USE_TLE=_HAS_TLE_EXTRACT,
                SPLIT_OUTPUTS=split_outputs,
                TILES=tiles,
                BLOCK_T=triton.next_power_of_2(tiles),
                BLOCK_H=norm_block,
                EPS=norm_eps,
                num_warps=1,
                num_stages=1,
            )
            # Evict a single old plan if the caller varies the numeric
            # constants or input layouts beyond the common set.
            if len(_PLANS) >= _MAX_PLANS:
                _PLANS.pop(next(iter(_PLANS)), None)
            _PLANS[key] = _Plan(first, second, third)
        else:
            fast = _empty_hooks()
            _launch(plan.post, n, post_args, stream, fast)
            if not fuse_projection:
                _launch(plan.project, (n + bm - 1) // bm, project_args, stream, fast)
            _launch(plan.mix, n, mix_args, stream, fast)
    return updated, post, comb, layer, next_pre, aux
