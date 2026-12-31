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

"""scatter_conv_state on Hygon.

GET_FLAGGEMS_VERSION is read on every call: `v0` (the default, fastest on
BW / gfx936) is plain Triton, `v1` reads the staged rows through shared memory
with HCU TLE (`gpu.copy` into a `gpu.alloc` buffer, back out through
`gpu.local_ptr`), and `v2` is `v1`.

The kernel only moves rows and runs within 0.05 us of the dispatch floor, so
on BW / gfx936 no TLE form beat plain Triton: the shared-memory hop costs
18-27% of the kernel's time. Against the torch restore chain over the 10
official benchmark shapes (2048 launches in one graph), v0 averages 27.7x
(roofline achievement 94.9%) and v1 averages 22.4x; v0 is the default.

Jobs above SPECULATIVE_BYTES of staged rows are bandwidth bound. Both versions
handle them with the same gated kernel, which waits for the index and does not
read PAD rows.
"""

import os

import torch
import triton
import triton.language as tl

BLOCK = 4096
NUM_WARPS = 8
# Measured crossover on BW / gfx936 with scattered slots. The official matrix
# stays below it.
SPECULATIVE_BYTES = 2560 * 1024  # 2.5 MiB

_tle = None


@triton.jit
def _scatter_conv_state_kernel(
    STATE,
    IDX,
    STAGED,
    state_row_stride,
    staged_row_stride,
    row_numel,
    num_slots,
    BLOCK: tl.constexpr,
    SPECULATIVE: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    slot = tl.load(IDX + row)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    in_row = cols < row_numel
    if SPECULATIVE:
        # The read is written first on purpose: anything that consumes the
        # index before it keeps the compiler from hoisting the load above the
        # index wait, which silently turns this into the gated path.
        values = tl.load(STAGED + row * staged_row_stride + cols, mask=in_row, other=0)
        valid = (slot >= 0) & (slot < num_slots)
        # A PAD or out-of-range slot stores nothing; clamping keeps the address
        # in the cache even for the masked-out lanes.
        tl.store(
            STATE + tl.where(valid, slot, 0).to(tl.int64) * state_row_stride + cols,
            values,
            mask=in_row & valid,
        )
    else:
        if (slot >= 0) & (slot < num_slots):
            values = tl.load(STAGED + row * staged_row_stride + cols, mask=in_row)
            tl.store(
                STATE + slot.to(tl.int64) * state_row_stride + cols, values, mask=in_row
            )


@triton.jit
def _scatter_conv_state_tle_kernel(
    STATE,
    IDX,
    STAGED,
    state_row_stride,
    staged_row_stride,
    row_numel,
    num_slots,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    slot = tl.load(IDX + row)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    in_row = cols < row_numel
    # The staged tile is parked in shared memory on its way to the cache.
    staging = _tle.gpu.alloc(
        [BLOCK],
        dtype=STAGED.dtype.element_ty,
        layout=None,
        scope=_tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    _tle.gpu.copy(
        STAGED + row * staged_row_stride + cols, staging, (BLOCK,), mask=in_row, other=0
    )
    tl.debug_barrier()
    values = tl.load(_tle.gpu.local_ptr(staging), mask=in_row, other=0)
    valid = (slot >= 0) & (slot < num_slots)
    tl.store(
        STATE + tl.where(valid, slot, 0).to(tl.int64) * state_row_stride + cols,
        values,
        mask=in_row & valid,
    )


def _init_hcu_tle():
    """Load the HCU TLE language once; fail clearly if the toolchain lacks it."""
    global _tle
    if _tle is None:
        try:
            import triton.experimental.tle as extension
            from triton.experimental.tle import language
        except ImportError as exc:
            raise NotImplementedError("scatter_conv_state v1 needs HCU TLE") from exc
        try:
            primitives = extension.get_supported_primitives("hcu")
        except TypeError:  # Older HCU compilers probe the active target.
            primitives = extension.get_supported_primitives()
        for name in ("gpu.alloc", "gpu.copy", "gpu.local_ptr"):
            if name not in primitives:
                raise NotImplementedError(f"scatter_conv_state v1 needs HCU TLE {name}")
        _tle = language


_DEFAULT_VERSION = "v0"


def scatter_conv_state(conv_state, cache_indices, staged) -> None:
    version = os.environ.get("GET_FLAGGEMS_VERSION", _DEFAULT_VERSION)
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    # A contiguous index tensor is passed as it is: the kernel reads it flat.
    indices = cache_indices
    if not indices.is_contiguous():
        indices = indices.reshape(-1)
        if not indices.is_contiguous():
            indices = indices.contiguous()
    if conv_state.ndim != 3:
        raise ValueError("expected cache [S,W,C] and staged [indices.numel(),W,C]")
    slots, width, channels = conv_state.shape
    rows = indices.numel()
    row_numel = width * channels
    if not rows or not slots or not row_numel:
        return
    dtype, index_dtype = conv_state.dtype, indices.dtype
    state_strides, staged_strides = conv_state.stride(), staged.stride()
    if staged.shape != (rows, width, channels):
        raise ValueError("expected cache [S,W,C] and staged [indices.numel(),W,C]")
    if staged.dtype != dtype:
        raise ValueError("staged and cache dtypes must match")
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError("only fp16, bf16 and fp32 caches are supported")
    if index_dtype not in (torch.int32, torch.int64):
        raise NotImplementedError("slot indices must be int32 or int64")
    device = conv_state.device
    if device.type != "cuda" or indices.device != device or staged.device != device:
        raise NotImplementedError(
            "cache, indices and staged rows must be on one Hygon device"
        )
    # Rows are dense when their last two dimensions are contiguous.
    if (
        (state_strides[2] != 1 and channels != 1)
        or (state_strides[1] != channels and width != 1)
        or (staged_strides[2] != 1 and channels != 1)
        or (staged_strides[1] != channels and width != 1)
    ):
        raise NotImplementedError("cache and staged rows must be dense")
    if (slots > 1 and state_strides[0] < row_numel) or (
        rows > 1 and staged_strides[0] < row_numel
    ):
        raise NotImplementedError("cache and staged rows must not overlap")
    # The kernels address a staged row with a 32-bit row times stride.
    if (rows - 1) * staged_strides[0] + row_numel + BLOCK > 2**31 - 1:
        raise NotImplementedError("staged rows exceed the kernel's int32 range")
    state_storage = conv_state.untyped_storage().data_ptr()
    if (
        staged.untyped_storage().data_ptr() == state_storage
        or indices.untyped_storage().data_ptr() == state_storage
    ):
        raise NotImplementedError("cache must not share storage with staged or indices")

    grid = (rows, -(-row_numel // BLOCK))
    arguments = (
        conv_state,
        indices,
        staged,
        state_strides[0],
        staged_strides[0],
        row_numel,
        slots,
    )
    speculative = rows * row_numel * staged.element_size() <= SPECULATIVE_BYTES
    if version != "v0" and speculative:
        _init_hcu_tle()
        _scatter_conv_state_tle_kernel[grid](
            *arguments, BLOCK=BLOCK, num_warps=NUM_WARPS
        )
    else:
        _scatter_conv_state_kernel[grid](
            *arguments, BLOCK=BLOCK, SPECULATIVE=speculative, num_warps=NUM_WARPS
        )
