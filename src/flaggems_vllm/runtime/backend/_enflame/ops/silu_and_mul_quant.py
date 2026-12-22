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

"""Fused SiLU-and-multiply followed by a per-tensor FP8 quantization."""

import importlib
import os

import torch
import triton
import triton.language as tl

# Only the Ascend build of Triton ships this module; everywhere else the import
# fails and the row kernel keeps the add/subtract rounding trick.
try:
    from triton.language.extra.cann import libdevice as _cann_libdevice
except Exception:
    _cann_libdevice = None

from flaggems_vllm.runtime import device as _runtime_device
from flaggems_vllm.runtime import torch_device_fn

__all__ = ["silu_and_mul_quant", "silu_and_mul_quant_out"]


@triton.jit
def _cvt_e4m3(y):
    """Exact ``float32 -> float8_e4m3fn`` conversion in integer arithmetic.

    Bit compatible with ``Tensor.to(torch.float8_e4m3fn)`` (round to nearest
    even, subnormals, signed zero) but built from a handful of integer ops,
    which matters on backends whose elementwise ``f32 -> fp8`` cast is not
    lowered to a single instruction.  ``y`` must already be saturated to +-448.
    """
    mag = tl.abs(y)
    u = y.to(tl.uint32, bitcast=True)
    # Round the twenty low mantissa bits to nearest even: adding half an ULP
    # (2**19) plus the tie bit, then shifting, is the same rounding as the
    # hardware would do for a four significant bit format, and the carry walks
    # into the exponent when the mantissa overflows (e.g. 1.9375 -> 2.0).
    r = u + 524287 + ((u >> 20) & 1)
    norm = ((r >> 20) & 0x7FF) - 960  # (exponent - 120) << 3 | mantissa
    # Below 2**-6 the grid is uniform with step 2**-9, so the code is just
    # round(|y| * 512); adding 2**23 puts that integer into the mantissa field.
    sub = (mag * 512.0 + 8388608.0).to(tl.uint32) & 0x7F
    return (tl.where(mag < 0.015625, sub, norm) | ((r >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def _cvt_e4m3_fnuz(y):
    """Exact ``float32 -> float8_e4m3fnuz`` conversion (bias 8, max 240).

    Same construction as :func:`_cvt_e4m3` with the FNUZ grid: exponent bias 8
    and a uniform 2**-10 step below 2**-7.  FNUZ has no negative zero (the byte
    ``0x80`` is NaN), so signed zero is folded onto ``0``.
    """
    mag = tl.abs(y)
    u = y.to(tl.uint32, bitcast=True)
    r = u + 524287 + ((u >> 20) & 1)
    norm = ((r >> 20) & 0x7FF) - 952
    sub = (mag * 1024.0 + 8388608.0).to(tl.uint32) & 0x7F
    bits = tl.where(mag < 0.0078125, sub, norm)
    # FNUZ has no negative zero: 0x80 is a NaN, so values that round to zero
    # must drop the sign bit (torch does the same in its fnuz cast).
    return tl.where(bits == 0, 0, bits | ((r >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def _quant_int8(y):
    """Exact ``round half to even`` then saturate to ``int8`` (fmt 7).

    Two float adds, one float to int32 convert and a pair of integer
    ``min``/``max``, so this lowers on backends without a rounding intrinsic
    (Ascend has no fp8 dtype, ``int8`` is the storage format there).  Bit
    compatible with ``torch.round(y).clamp(-128, 127).to(torch.int8)``.
    """
    # 1.5 * 2**23 has an ULP of 1, so adding it and subtracting it back rounds
    # to the nearest integer with ties to even, exactly like ``round``.  Above
    # 2**22 the value is already an integer and the pair cancels exactly, so
    # the trick needs no range guard.
    r = (y + 12582912.0) - 12582912.0
    # Saturate in the integer domain.  Float ``min``/``max`` lower to a
    # compare plus a select per rail on Ascend, while the integer pair is one
    # instruction each - measured 19% end to end (4096x14336: 1528 -> 1239 us).
    # Safe because the float to int32 convert saturates on every backend we
    # target: 910B4 turns +-1e30 into +-2**31-1/-2**31 (verified), and the
    # integer clamp then lands on the right rail, so rounding first and
    # clamping afterwards matches clamping first and rounding afterwards.
    i = tl.minimum(tl.maximum(r.to(tl.int32), -128), 127)
    return i.to(tl.int8)


@triton.jit
def _silu_and_mul_quant_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    D,
    BLOCK: tl.constexpr,
    LIMIT: tl.constexpr,
    FMT: tl.constexpr,
    I64: tl.constexpr,
    EVEN: tl.constexpr,
    ITER: tl.constexpr,
    ROWS: tl.constexpr,
):
    # GCU caps grid.y at 255; the row axis rides grid.x and column blocks ride grid.y.
    start = tl.program_id(1) * BLOCK * ITER
    row0 = tl.program_id(0) * ROWS
    inv = 1.0 / tl.load(scale_ptr)
    for r in tl.static_range(0, ROWS):
        row = row0 + r
        if I64:
            base = row.to(tl.int64) * (2 * D)
            obase = row.to(tl.int64) * D
        else:
            base = row * (2 * D)
            obase = row * D
        # One pass over ``[..., :d]`` and ``[..., d:]``: the gate values are produced
        # in registers and the fp8 result is written back, so the activation never
        # round-trips through global memory.  ``EVEN`` drops the bounds mask when the
        # row length is a multiple of the tile, which lets the back end emit plain
        # vector loads/stores on the hot shapes.
        #
        # ``ITER`` blocks per program: one program per block means tens of thousands
        # of short lived CTAs, and on the older ISAs (MetaX C550, Hygon BW) a block's
        # loads largely retire before the next block is issued, so neither the
        # resident blocks nor the in flight loads cover the arithmetic.  Walking
        # consecutive blocks in one program keeps the CTA resident and recovers the
        # overlap (about 5% on a 4096x14336 row); ``ITER == 1`` is the previous
        # kernel.
        for it in tl.range(0, ITER):
            cols = start + it * BLOCK + tl.arange(0, BLOCK)
            cols = tl.max_contiguous(tl.multiple_of(cols, BLOCK), BLOCK)
            if EVEN:
                fa = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(
                    tl.float32
                )
                fb = tl.load(x_ptr + base + D + cols, eviction_policy="evict_first").to(
                    tl.float32
                )
            else:
                mask = cols < D
                fa = tl.load(
                    x_ptr + base + cols,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                fb = tl.load(
                    x_ptr + base + D + cols,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            # exp2 lowers to one instruction, exp() adds a range reduction around it;
            # this is the hot path on backends with a fast MUFU unit.
            y = fa / (1.0 + tl.exp2(-1.4426950408889634 * fa)) * fb * inv
            if FMT < 7:
                # Saturate before the fp8 encoders below.  On Ascend a float min/max
                # pair lowers to a compare plus a select per rail, which measured
                # ~290 us on a (4096, 14336) call - a quarter of the kernel - so the
                # int8 paths (FMT 7 and 8) skip it and saturate in the integer
                # domain instead, which is exact because the float to int32
                # convert saturates too.
                y = tl.minimum(tl.maximum(y, -LIMIT), LIMIT)
            if FMT == 0:
                val = y.to(tl.float8e4nv)
            elif FMT == 1:
                val = y.to(tl.float8e4b15)
            elif FMT == 6:
                # Backends whose Triton fp8 cast does not match their torch fp8 dtype
                # (PPU: e4b15 vs float8_e4m3fnuz) store the exact bytes themselves.
                val = _cvt_e4m3_fnuz(y)
            elif FMT == 7:
                # No fp8 storage at all (Ascend): same per tensor scale, rounded and
                # saturated to int8, which every back end can store natively.
                val = _quant_int8(y)
            elif FMT == 8:
                # The vLLM-Ascend contract: round onto the fp16 grid, truncate,
                # saturate.  Two vector instructions instead of the fp32 round.
                val = _quant_int8_sat(y)
            else:
                val = _cvt_e4m3(y)
            if EVEN:
                tl.store(out_ptr + obase + cols, val)
            else:
                tl.store(out_ptr + obase + cols, val, mask=mask)


@triton.jit
def _quant_int8_round(y):
    """``round half to even`` straight from the CANN libdevice, then saturate.

    The Ascend build lowers ``libdevice.round`` to one vector round instruction.
    On a 910B4 it is 22 us cheaper than the add/subtract trick per (4096, 14336)
    call (731 -> 709 us), but the symbol only exists there, so only the row
    kernel - which just Ascend selects - ever compiles it.
    """
    i = _cann_libdevice.round(y).to(tl.int32)
    return tl.minimum(tl.maximum(i, -128), 127).to(tl.int8)


@triton.jit
def _quant_int8_sat(y):
    """``round to fp16`` then ``truncate`` and saturate to ``int8`` (fmt 8).

    This is the encoding vLLM-Ascend uses for every W8A8 activation:
    ``vllm_ascend/ops/triton/activation/swiglu_quant.py`` ends with
    ``(out / scale).to(tl.float16).cast(tl.int8, overflow_mode="saturate")``,
    i.e. round onto the fp16 grid (ties to even) and then cut toward zero,
    clamping at ``[-128, 127]`` instead of rounding to nearest.  Two vector
    instructions and no integer clamp, and - unlike the exact round in
    :func:`_quant_int8` - no fp32 pass, which matters on the 910B4: the kernel
    cannot overlap arithmetic with its one byte stores, so every pass is paid
    in full.  ``y.to(torch.float16).trunc().clamp(-128, 127)`` is the same
    tensor, and ``test_quant_int8_truncates`` pins the ties so they stay in
    step.
    """
    return y.to(tl.float16).cast(tl.int8, overflow_mode="saturate")


@triton.jit
def _silu_and_mul_rows_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    D,
    LIMIT: tl.constexpr,
    FMT: tl.constexpr,
    ROWS: tl.constexpr,
    NBLK: tl.constexpr,
    FULL: tl.constexpr,
    HALF: tl.constexpr,
    I64: tl.constexpr,
    FAST8: tl.constexpr,
):
    """Whole rows per program, every block of the row straight lined.

    This is the launch shape FlagGems picks for Ascend pointwise ops
    (``CodeGenConfig(max_tile_size=4096, max_grid_size=(num_vectorcore, 1, 1))``
    with a long sequential tile loop): a few hundred CTAs that each stream a few
    rows, instead of one CTA per tile.  On a 910B4 that cuts a (4096, 14336)
    int8 call from 814 us to 716 us; the tile size, not the grid size, sets the
    DMA granularity, so the row is covered by ``NBLK`` full blocks plus one
    ``HALF`` tail block and no mask is ever needed.
    """
    parent = tl.program_id(0) * ROWS
    inv = 1.0 / tl.load(scale_ptr)
    cols = tl.arange(0, FULL)
    for r in tl.range(0, ROWS):
        row = parent + r
        if I64:
            base = row.to(tl.int64) * (2 * D)
            dst = row.to(tl.int64) * D
        else:
            base = row * (2 * D)
            dst = row * D
        for b in tl.static_range(0, NBLK):
            offs = b * FULL + cols
            fa = tl.load(x_ptr + base + offs, eviction_policy="evict_first").to(
                tl.float32
            )
            fb = tl.load(x_ptr + base + D + offs, eviction_policy="evict_first").to(
                tl.float32
            )
            y = fa / (1.0 + tl.exp2(-1.4426950408889634 * fa)) * fb * inv
            if FMT < 7:
                y = tl.minimum(tl.maximum(y, -LIMIT), LIMIT)
            if FMT == 0:
                val = y.to(tl.float8e4nv)
            elif FMT == 1:
                val = y.to(tl.float8e4b15)
            elif FMT == 6:
                val = _cvt_e4m3_fnuz(y)
            elif FMT == 7:
                val = _quant_int8_round(y) if FAST8 else _quant_int8(y)
            elif FMT == 8:
                val = _quant_int8_sat(y)
            else:
                val = _cvt_e4m3(y)
            tl.store(out_ptr + dst + offs, val)
        if HALF > 0:
            tail = tl.arange(0, HALF)
            offs = NBLK * FULL + tail
            fa = tl.load(x_ptr + base + offs, eviction_policy="evict_first").to(
                tl.float32
            )
            fb = tl.load(x_ptr + base + D + offs, eviction_policy="evict_first").to(
                tl.float32
            )
            y = fa / (1.0 + tl.exp2(-1.4426950408889634 * fa)) * fb * inv
            if FMT < 7:
                y = tl.minimum(tl.maximum(y, -LIMIT), LIMIT)
            if FMT == 0:
                val = y.to(tl.float8e4nv)
            elif FMT == 1:
                val = y.to(tl.float8e4b15)
            elif FMT == 6:
                val = _cvt_e4m3_fnuz(y)
            elif FMT == 7:
                val = _quant_int8_round(y) if FAST8 else _quant_int8(y)
            elif FMT == 8:
                val = _quant_int8_sat(y)
            else:
                val = _cvt_e4m3(y)
            tl.store(out_ptr + dst + offs, val)


@triton.jit
def _silu_and_mul_quant_tile2d_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    D,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """One 2-D tile of rows per program, for narrow rows without a row loop.

    On the 910B the 1-D narrow row loop keeps only 256 lanes busy per step,
    while a ``[ROWS, BLOCK]`` tile compiles to one vector op over ``ROWS *
    BLOCK`` elements.  ``BLOCK`` must equal ``D`` so no column mask is needed;
    the backend selects this kernel only for matched shapes and storage format
    through :func:`set_tile2d_plan`, and the generic kernel remains the
    fallback for every other shape.
    """
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    inv = 1.0 / tl.load(scale_ptr)
    off = rows[:, None] * (2 * D) + cols[None, :]
    fa = tl.load(x_ptr + off).to(tl.float32)
    fb = tl.load(x_ptr + off + D).to(tl.float32)
    y = fa / (1.0 + tl.exp2(-1.4426950408889634 * fa)) * fb * inv
    val = _quant_int8_sat(y)
    tl.store(out_ptr + rows[:, None] * D + cols[None, :], val)


@triton.jit
def _silu_and_mul_scaled_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    D,
    BLOCK: tl.constexpr,
    LIMIT: tl.constexpr,
    I64: tl.constexpr,
    EVEN: tl.constexpr,
    ITER: tl.constexpr,
):
    """Variant for backends whose Triton cannot store fp8 directly."""
    row = tl.program_id(0)
    start = tl.program_id(1) * BLOCK * ITER
    if I64:
        base = row.to(tl.int64) * (2 * D)
        obase = row.to(tl.int64) * D
    else:
        base = row * (2 * D)
        obase = row * D
    inv = 1.0 / tl.load(scale_ptr)
    for it in tl.range(0, ITER):
        cols = start + it * BLOCK + tl.arange(0, BLOCK)
        cols = tl.max_contiguous(tl.multiple_of(cols, BLOCK), BLOCK)
        if EVEN:
            fa = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(
                tl.float32
            )
            fb = tl.load(x_ptr + base + D + cols, eviction_policy="evict_first").to(
                tl.float32
            )
        else:
            mask = cols < D
            fa = tl.load(
                x_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            fb = tl.load(
                x_ptr + base + D + cols,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
        # exp2 lowers to one instruction, exp() adds a range reduction around it;
        # this is the hot path on backends with a fast MUFU unit.
        y = fa / (1.0 + tl.exp2(-1.4426950408889634 * fa)) * fb * inv
        y = tl.minimum(tl.maximum(y, -LIMIT), LIMIT)
        if EVEN:
            tl.store(out_ptr + obase + cols, y)
        else:
            tl.store(out_ptr + obase + cols, y, mask=mask)


@triton.jit
def _fp8_probe_kernel(x_ptr, out_ptr, FMT: tl.constexpr):
    offs = tl.arange(0, 1)
    value = tl.load(x_ptr + offs).to(tl.float32)
    if FMT == 0:
        packed = value.to(tl.float8e4nv)
    else:
        packed = value.to(tl.float8e4b15)
    tl.store(out_ptr + offs, packed)


@triton.jit
def _fp8_bits_probe_kernel(x_ptr, out_ptr, FMT: tl.constexpr):
    """Store the hand written fp8 bytes of a few values, for a bit exact check."""
    offs = tl.arange(0, 8)
    value = tl.load(x_ptr + offs).to(tl.float32)
    if FMT == 6:
        bits = _cvt_e4m3_fnuz(value)
    elif FMT == 7:
        bits = _quant_int8(value).to(tl.uint8, bitcast=True)
    elif FMT == 8:
        bits = _quant_int8_sat(value).to(tl.uint8, bitcast=True)
    else:
        bits = _cvt_e4m3(value)
    tl.store(out_ptr + offs, bits)


@triton.jit
def _cvt_bulk_kernel(x_ptr, out_ptr, FMT: tl.constexpr, BLOCK: tl.constexpr):
    """Same bytes as :func:`_fp8_bits_probe_kernel`, over a whole tensor.

    Used by the encoder fuzz checks (``silu/sq_enc.py``) and by the unit test
    that pins the rounding of every code, so the conversion can be compared
    against ``Tensor.to(fp8)`` without the siLU in between.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x_ptr + offs).to(tl.float32)
    if FMT == 6:
        bits = _cvt_e4m3_fnuz(value)
    elif FMT == 7:
        bits = _quant_int8(value).to(tl.uint8, bitcast=True)
    elif FMT == 8:
        bits = _quant_int8_sat(value).to(tl.uint8, bitcast=True)
    else:
        bits = _cvt_e4m3(value)
    tl.store(out_ptr + offs, bits)


# Values that exercise ties, signed zero and subnormals on both fp8 grids.
_PROBE_BITS = (0.0, -0.0, 1.0, -1.5, 240.0, -240.0, 0.00048828125, 0.037109375)

_IN_DTYPES = (torch.float16, torch.bfloat16)
# ``(fmt, dtype, limit)``; ``fmt`` selects how the kernel produces its result:
# 0 is OCP e4m3 (``tl.float8e4nv``) through an fp8 typed store, 1 is FNUZ e4m3
# (``tl.float8e4b15``) through an fp8 typed store, 2 means the backend cannot
# store fp8 from Triton at all, so a separate kernel writes scaled fp32 into a
# scratch buffer and ``Tensor.copy_`` casts it, 5 and 6 build the e4m3fn /
# e4m3fnuz bytes by hand and store them through a byte view of ``out`` (used
# where the native cast is either slow or does not match the torch dtype), 7
# rounds and saturates the same scaled value to ``int8``, and 8 truncates and
# saturates it to ``int8`` the way vLLM-Ascend does for every W8A8 activation
# (both int8 flavours are for backends without any fp8 storage, Ascend 910B).
_FP8_CANDIDATES = (
    (0, torch.float8_e4m3fn, 448.0),
    (1, getattr(torch, "float8_e4m3fnuz", None), 240.0),
    (6, getattr(torch, "float8_e4m3fnuz", None), 240.0),
    (5, torch.float8_e4m3fn, 448.0),
    (2, torch.float8_e4m3fn, 448.0),
    (7, torch.int8, 128.0),
    (8, torch.int8, 128.0),
)
_FP8_PREF = ()
_FP8_FMT = {}
_FP8_DEFAULT = []
_LAUNCH = {}
_RUN = {}
_CALL = {}
_SINGLE_DEVICE = []
_CONFIG_PROVIDER = None
_VENDOR_PLAN = []
_ROWS_PLAN = None
_ROWS_RUN = {}
_TILE2D_PLAN = None
_TILE2D_RUN = {}


def set_fp8_mode(modes):
    """Prefer the given fp8 storage modes over the built in candidate order.

    ``modes`` is a fmt id or a sequence of them; candidates that are not listed
    stay available as a last resort, so a backend that cannot compile the
    preferred mode still gets a working kernel.
    """
    global _FP8_PREF
    if isinstance(modes, int):
        modes = (modes,)
    _FP8_PREF = tuple(modes)
    _LAUNCH.clear()
    _RUN.clear()
    _CALL.clear()


def set_config_provider(provider):
    """Install a vendor specific tile heuristic.

    ``provider`` is called as ``provider(m, d)`` and returns ``(block, warps,
    stages)`` or ``None`` to fall back to the generic heuristic.  Installing a
    provider drops the cached plans so subsequent calls pick up the new tiles.
    """
    global _CONFIG_PROVIDER
    _CONFIG_PROVIDER = provider
    _LAUNCH.clear()
    _RUN.clear()
    _CALL.clear()


def _fp8_fmt(out_dtype):
    # The dialect is picked by the caller through the ``out`` dtype, the way
    # vLLM dispatches ``act_and_mul_quant_kernel_fp8_type`` on its ``result``
    # tensor: only the dialect this device stores is compiled in, and asking for
    # the other one fails loudly (vLLM raises ``not implemented for
    # 'Float8_e4m3fnuz'`` on CUDA) instead of silently running a slower path.
    entry = _FP8_FMT.get(out_dtype)
    if entry is None:
        preferred = _FP8_DEFAULT[0] if _FP8_DEFAULT else None
        if out_dtype is None or preferred is None:
            raise TypeError(f"silu_and_mul_quant: out must be fp8, got {out_dtype}")
        raise TypeError(
            f"silu_and_mul_quant: out dtype {out_dtype} is not the fp8 dialect of "
            f"this device ({preferred}); allocate ``out`` with "
            f"``silu_and_mul_quant.fp8_dtype()`` like vLLM's "
            f"``current_platform.fp8_dtype()``"
        )
    return entry


def fp8_dtype(device=None):
    """Return the fp8 storage dtype this device writes.

    Same role as ``vllm.platforms.Platform.fp8_dtype()``: callers that want to
    allocate ``out`` themselves use this to pick the dialect.  ``out=None``
    allocates exactly this dtype.  Devices without any fp8 storage (Ascend 910B)
    return ``torch.int8``.
    """
    if device is None:
        device = _runtime_device.name
    return _setup_fp8(device)


def _ordered_candidates():
    if not _FP8_PREF:
        return _FP8_CANDIDATES
    ordered = []
    for mode in _FP8_PREF:
        for cand in _FP8_CANDIDATES:
            if cand[0] == mode and cand not in ordered:
                ordered.append(cand)
    for cand in _FP8_CANDIDATES:
        if cand not in ordered:
            ordered.append(cand)
    return tuple(ordered)


def _soft_probe_ok(device, torch_dtype, fmt):
    """Check the hand written conversion byte for byte against ``Tensor.to``."""
    values = torch.tensor(_PROBE_BITS, device=device, dtype=torch.float32)
    if fmt == 7:
        # int8 storage: the torch equivalent is a rounding cast, not a truncating
        # one, and the saturation range is -128..127 rather than +-127.
        ref = values.round().clamp(-128, 127).to(torch_dtype).view(torch.uint8)
    elif fmt == 8:
        # int8 storage with the vLLM-Ascend contract: the value is rounded onto the
        # fp16 grid, then truncated toward zero and clamped, which is what
        # ``Tensor.to(float16).trunc().clamp_()`` computes.
        ref = values.to(torch.float16).trunc().clamp(-128, 127).to(torch_dtype)
        ref = ref.view(torch.uint8)
    else:
        ref = values.to(torch_dtype).view(torch.uint8)
    got = torch.empty(len(_PROBE_BITS), dtype=torch.uint8, device=device)
    _fp8_bits_probe_kernel[(1,)](values, got, fmt)
    return bool((got == ref).all())


def _setup_fp8(device):
    """Pick the fp8 flavour this backend can actually store, once per process."""
    if _FP8_DEFAULT:
        return _FP8_DEFAULT[0]
    probe_in = torch.ones(1, device=device, dtype=torch.float32)
    for fmt, torch_dtype, limit in _ordered_candidates():
        if torch_dtype is None:
            continue
        try:
            probe_out = torch.empty(1, dtype=torch_dtype, device=device)
            if fmt == 2:
                # The fallback path needs a working fp32 -> fp8 cast as well.
                probe_out.copy_(torch.zeros(1, dtype=torch.float32, device=device))
            elif fmt >= 5:
                if not _soft_probe_ok(device, torch_dtype, fmt):
                    continue
            else:
                _fp8_probe_kernel[(1,)](probe_in, probe_out, fmt)
        except Exception:  # noqa: BLE001 - unsupported dtype on this backend
            continue
        _FP8_FMT[torch_dtype] = (fmt, limit)
        _FP8_DEFAULT.append(torch_dtype)
        return torch_dtype
    raise RuntimeError("silu_and_mul_quant: no supported fp8 dtype on this device")


def _env_int(name):
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _vendor_plan(m, d):
    """Look up a vendor launch plan that the backend package could not register.

    Vendors whose ``runtime.backend._<vendor>.ops`` package fails to import
    (MUSA builds without ``triton.experimental.tle``) keep their table in
    ``_<vendor>/silu_quant_tuning.py``; it is imported on the first call so the
    generic kernel still picks the tuned tiles.
    """
    if not _VENDOR_PLAN:
        plan = None
        try:
            import flaggems_vllm

            vendor = flaggems_vllm.vendor_name
            module = importlib.import_module(
                f"flaggems_vllm.runtime.backend._{vendor}.silu_quant_tuning"
            )
            plan = module.config
        except Exception:  # noqa: BLE001 - no vendor table for this backend
            plan = None
        _VENDOR_PLAN.append(plan)
    plan = _VENDOR_PLAN[0]
    return None if plan is None else plan(m, d)


def _config(m, d):
    """Split a row into ``BLOCK``-sized chunks.

    Small tensors are launch bound, so they keep a wide block and one row per
    program; once the tensor is large enough to saturate the device the kernel
    prefers narrow blocks, which keep the per block working set inside the
    register file and give the scheduler many waves to hide latency.

    Vendor backends can replace the heuristic wholesale with
    :func:`set_config_provider` or provide ``_<vendor>/silu_quant_tuning.py``;
    ``FGV_SILU_QUANT_BLOCK``, ``..._WARPS`` and ``..._STAGES`` pin the tile for
    tuning sweeps, and ``..._ITER`` pins the number of blocks per program.
    """
    top = triton.next_power_of_2(d)
    tuned = None
    if _CONFIG_PROVIDER is not None:
        tuned = _CONFIG_PROVIDER(m, d)
    else:
        tuned = _vendor_plan(m, d)
    iters = 1
    if tuned is not None:
        block, warps, stages = tuned[:3]
        if len(tuned) > 3 and tuned[3]:
            iters = int(tuned[3])
    else:
        elem = m * d
        if elem <= (1 << 21):
            block = min(top, max(1024, top >> 2))
            warps, stages = 8, 2
        elif elem <= (1 << 24):
            block, warps, stages = 1024, 4, 3
        else:
            block = 512 if d >= 12288 else 1024
            warps, stages = 4, 2 if block < 1024 else 3
    # The env pins win over the vendor plan so sweeps can run on every backend.
    block = _env_int("FGV_SILU_QUANT_BLOCK") or block
    warps = _env_int("FGV_SILU_QUANT_WARPS") or warps
    stages = _env_int("FGV_SILU_QUANT_STAGES") or stages
    iters = _env_int("FGV_SILU_QUANT_ITER") or iters
    block = min(block, top)
    # Narrow rows are launch bound: a 256 element row is one 1 KB load and a
    # 256 B store, so one program per row spends its time in the CTA prologue.
    # Walking several rows per program amortises that, and the loads of the next
    # row issue while the current store retires.  Measured on a C550:
    # (32768, 256) goes from 108.6 us to 53.8 us at eight rows per program, while
    # wide rows lose 30-80% because the unrolled row bodies spill.  A vendor plan
    # may pin its own value as the fifth field.
    rows = 8 if d <= 512 else (2 if d <= 1024 else 1)
    if tuned is not None and len(tuned) > 4 and tuned[4]:
        rows = int(tuned[4])
    rows = _env_int("FGV_SILU_QUANT_ROWS") or rows
    return triton.cdiv(d, block), block, warps, stages, iters, rows


def _plan(m, d, out_dtype):
    plan = _LAUNCH.get((m, d, out_dtype))
    if plan is None:
        nblk, block, warps, stages, iters, rows = _config(m, d)
        # Every program covers ``iters`` consecutive blocks, so the grid has to
        # divide, and an uneven split falls back to one block per program.
        iters = max(1, min(iters, nblk))
        while nblk % iters:
            iters -= 1
        fmt, limit = _fp8_fmt(out_dtype)
        # ``rows`` programs walk whole rows; a remainder would need a row mask,
        # which costs more than the launch it saves, and the fp32 scratch path
        # keeps its one row per program shape.
        if rows < 1 or m % rows or fmt == 2:
            rows = 1
        plan = (
            nblk,
            block,
            warps,
            stages,
            iters,
            limit,
            fmt,
            m * d > 0x7FFFFFFF,
            rows,
        )
        _LAUNCH[(m, d, out_dtype)] = plan
    return plan


def set_rows_plan(plan):
    """Install a row walking plan for this backend, ``None`` to disable it.

    ``plan`` is ``(rows, full, half, fmt)`` plus optional ``warps``, ``stages``
    and a ``ds`` tuple: each program handles ``rows`` complete rows, and every
    row is covered by ``d // full`` blocks of ``full`` elements plus one ``half``
    element tail (0 when ``d`` divides).  ``fmt`` is the storage format the tile
    was tuned for, or a tuple of accepted formats (Ascend accepts both int8
    encodings, 8 and 7), and ``ds`` restricts the plan to those hidden sizes
    (Ascend keeps the row kernel where it beats the 2-D kernel and lets the
    latter handle the rest).  The plan only applies when the shape and the
    storage format both match, so a backend can keep the generic kernel as its
    fallback.
    """
    global _ROWS_PLAN
    _ROWS_PLAN = None if plan is None else tuple(plan)
    _LAUNCH.clear()
    _RUN.clear()
    _CALL.clear()
    _ROWS_RUN.clear()


def set_tile2d_plan(plan):
    """Install a 2-D narrow-row tile plan for this backend, ``None`` to disable.

    ``plan`` is ``(rows, block, warps, fmt)``: each program handles a
    ``[rows, block]`` tile, every row is ``block`` elements wide with no tail
    (so the plan only applies when ``d == block`` and ``m`` divides by
    ``rows``), and ``fmt`` is the storage format the tile was tuned for (a fmt
    id or a tuple of accepted ids).  The plan applies only when the shape and
    the storage format both match; everything else keeps using the generic
    heuristic or the row walking plan.  Installing a plan drops the cached
    launchers so subsequent calls pick up the new tile.
    """
    global _TILE2D_PLAN
    _TILE2D_PLAN = None if plan is None else tuple(plan)
    _LAUNCH.clear()
    _RUN.clear()
    _CALL.clear()
    _ROWS_RUN.clear()
    _TILE2D_RUN.clear()


def _plan_rows(m, d, out_dtype):
    plan = _ROWS_PLAN
    if not plan:
        return None
    rows, full, half, want = plan[:4]
    warps = plan[4] if len(plan) > 4 else 4
    stages = plan[5] if len(plan) > 5 else 3
    ds = plan[6] if len(plan) > 6 else None
    if ds is not None and d not in ds:
        return None
    if full <= 0 or m % rows:
        return None
    # ``half`` is only used to size the tail block; a row length that divides
    # evenly needs no tail at all, which is why 8192 and 12288 keep the plan.
    tail = d % full
    if tail == 0:
        half = 0
    elif tail != half:
        return None
    fmt, limit = _fp8_fmt(out_dtype)
    # ``want`` is one fmt, or a tuple when the table accepts either int8 contract.
    if fmt not in (want if isinstance(want, tuple) else (want,)):
        return None
    fast8 = 1 if (_cann_libdevice is not None and fmt == 7) else 0
    return (rows, full, d // full, half, fmt, limit, warps, stages, fast8)


def _plan_tile2d(m, d, out_dtype):
    plan = _TILE2D_PLAN
    if not plan:
        return None
    rows, block, warps, want = plan[:4]
    if rows < 1 or block <= 0 or d != block or m % rows:
        return None
    fmt, _limit = _fp8_fmt(out_dtype)
    if fmt not in (want if isinstance(want, tuple) else (want,)):
        return None
    return (rows, block, warps, fmt)


def silu_and_mul_quant(x, scale, out=None):
    """Compute ``quantize(silu(x[..., :d]) * x[..., d:], scale)`` in one pass.

    Args:
        x: input tensor of shape ``(..., 2 * d)`` in ``float16`` or ``bfloat16``.
        scale: per-tensor quantization scale, a one element ``float32`` tensor.
            The stored value is ``y / scale``.
        out: optional output tensor of shape ``(..., d)``.  Its dtype picks the
            storage format, the way vLLM dispatches on its ``result`` tensor: an
            fp8 dtype (``float8_e4m3fn`` on the CUDA-like back ends,
            ``float8_e4m3fnuz`` where that is the native storage) or ``int8`` on
            backends without any fp8 storage (Ascend 910B), where the same
            scaled value is stored with ``float16`` precision and saturation to
            ``[-128, 127]``: rounded half to even, or - with the vLLM-Ascend
            contract this backend prefers - rounded onto the fp16 grid and
            truncated toward zero, both of which vLLM's W8A8 consumers accept.
            ``out=None`` allocates the dialect of
            :func:`fp8_dtype`; any other fp8 dialect is refused rather than
            served through a slower software path, mirroring vLLM's ``not
            implemented for 'Float8_e4m3fnuz'`` on CUDA.

    Returns:
        The quantized tensor ``out``.
    """
    # Warm path: the only work left is an allocation and a raw kernel launch.
    record = _CALL.get((x.dtype, x.shape, x.device.index))
    if record is not None and x.is_contiguous():
        launch, oshape, odtype, d, scaled = record
        if out is None:
            out = torch.empty(oshape, dtype=odtype, device=x.device)
        elif out.shape != oshape or out.dtype != odtype or not out.is_contiguous():
            record = None
        if record is not None:
            if scaled:
                scratch = torch.empty(oshape, dtype=torch.float32, device=x.device)
                launch(x, scratch, scale, d)
                out.copy_(scratch)
            else:
                launch(x, out, scale, d)
            return out

    x_c = x if x.is_contiguous() else x.contiguous()
    if x_c.dim() < 1 or x_c.shape[-1] % 2 != 0:
        raise ValueError(f"silu_and_mul_quant: invalid input shape {tuple(x.shape)}")
    if x.dtype not in _IN_DTYPES:
        raise TypeError(f"silu_and_mul_quant: input must be fp16/bf16, got {x.dtype}")
    if scale.numel() != 1 or scale.dim() > 1:
        raise ValueError(
            f"silu_and_mul_quant: scale must be per-tensor, got {tuple(scale.shape)}"
        )
    if scale.dtype != torch.float32:
        raise TypeError(f"silu_and_mul_quant: scale must be fp32, got {scale.dtype}")
    d = x_c.shape[-1] >> 1
    m = x_c.numel() // (2 * d)
    default_dtype = _setup_fp8(x_c.device)
    if out is None:
        out = torch.empty(x_c.shape[:-1] + (d,), dtype=default_dtype, device=x_c.device)
    elif not out.is_contiguous():
        out = out.contiguous()

    tile2d_plan = _plan_tile2d(m, d, out.dtype)
    if tile2d_plan is not None:
        return _run_tile2d(x_c, out, scale, m, d, tile2d_plan)

    rows_plan = _plan_rows(m, d, out.dtype)
    if rows_plan is not None:
        return _run_rows(x_c, out, scale, m, d, rows_plan)

    plan = _LAUNCH.get((m, d, out.dtype))
    if plan is None:
        _fp8_fmt(out.dtype)
        if scale.numel() != 1 or scale.dim() > 1:
            raise ValueError(
                f"silu_and_mul_quant: scale must be per-tensor, got {tuple(scale.shape)}"
            )
        if scale.dtype != torch.float32:
            raise TypeError(
                f"silu_and_mul_quant: scale must be fp32, got {scale.dtype}"
            )
        if tuple(out.shape) != tuple(x_c.shape[:-1]) + (d,):
            raise ValueError(
                f"silu_and_mul_quant: out shape {tuple(out.shape)} does not match "
                f"{tuple(x_c.shape)}"
            )
        plan = _plan(m, d, out.dtype)

    nblk, block, warps, stages, iters, limit, fmt, i64, rows = plan
    device = x_c.device
    scaled = fmt == 2
    key = (m, d, x_c.dtype, out.dtype, device.index)
    launch = _RUN.get(key)
    if launch is None:
        launch = _make_launcher(key, x_c, out, scale, m, d, plan, device)
    if launch:
        _CALL[(x.dtype, x.shape, device.index)] = (
            launch,
            out.shape,
            out.dtype,
            d,
            scaled,
        )
        if scaled:
            scratch = torch.empty(out.shape, dtype=torch.float32, device=device)
            launch(x_c, scratch, scale, d)
            out.copy_(scratch)
        else:
            launch(x_c, out, scale, d)
        return out
    return _run_portable(x_c, out, scale, m, d, plan, device)


def _run_rows(x, out, scale, m, d, plan):
    """Launch the row walking kernel, ``iters`` is not involved here."""
    rows, full, nblk, half, fmt, limit, warps, stages, fast8 = plan
    key = (m, d, x.dtype, out.dtype, x.device.index)
    launch = _ROWS_RUN.get(key)
    if launch is None:
        grid = (m // rows,)
        byte_view = fmt >= 5

        def launch(xs, os_, ss, dd, _grid=grid, _byte=byte_view, _p=plan):
            target = os_.view(torch.uint8) if _byte else os_
            _silu_and_mul_rows_kernel[_grid](
                xs,
                target,
                ss,
                dd,
                _p[5],
                _p[4],
                _p[0],
                _p[2],
                _p[1],
                _p[3],
                m * d > 0x7FFFFFFF,
                _p[8],
                num_warps=_p[6],
                num_stages=_p[7],
            )

        _ROWS_RUN[key] = launch
    launch(x, out, scale, d)
    return out


def _run_tile2d(x, out, scale, m, d, plan):
    """Launch the narrow-row 2-D tile kernel."""
    rows, block, warps, fmt = plan
    key = (m, d, x.dtype, out.dtype, x.device.index)
    launch = _TILE2D_RUN.get(key)
    if launch is None:
        grid = (m // rows,)

        def launch(xs, os_, ss, dd, _grid=grid, _p=plan):
            _silu_and_mul_quant_tile2d_kernel[_grid](
                xs.view(-1, 2 * dd),
                os_.view(-1, dd),
                ss,
                dd,
                _p[1],
                _p[0],
                num_warps=_p[2],
            )

        _TILE2D_RUN[key] = launch
    launch(x, out, scale, d)
    return out


def _make_launcher(key, x_c, out, scale, m, d, plan, device):
    """Compile once and cache a bare kernel launcher.

    ``JITFunction.__getitem__`` re-derives the specialization key and resolves
    the stream on every call (about 5 us of Python per launch, which dominates
    every shape below a thousand tokens).  The cached launcher only marshals the
    arguments.  Any backend where the private shortcut fails keeps using the
    regular Triton entry point, and the cache records ``False`` so the failed
    probe is not repeated.
    """
    nblk, block, warps, stages, iters, limit, fmt, i64, rows = plan
    scaled = fmt == 2
    even = 1 if d % block == 0 else 0
    # fmt 5/6 build the fp8 bytes themselves, so ``out`` is handed to Triton
    # through a ``uint8`` view (an fp8 typed store is impossible there).
    need_u8 = fmt >= 5
    grid = (m // rows, nblk // iters, 1)
    try:
        target = (
            torch.empty(out.shape, dtype=torch.float32, device=device)
            if scaled
            else out
        )
        if scaled:
            args = (x_c, target, scale, d, block, limit, i64, even, iters)
            kernel = _silu_and_mul_scaled_kernel
        else:
            args = (
                x_c,
                target.view(torch.uint8) if need_u8 else target,
                scale,
                d,
                block,
                limit,
                fmt,
                i64,
                even,
                iters,
                rows,
            )
            kernel = _silu_and_mul_quant_kernel
        compiled = kernel.warmup(*args, grid=grid, num_warps=warps, num_stages=stages)
        if device.type == "cuda":
            run = compiled.run
            func = compiled.function
            meta = compiled.packed_metadata
            stream_of = torch.cuda.current_stream
            gx, gy, _ = grid

            def launch(x, o, s, dd):
                if need_u8:
                    o = o.view(torch.uint8)
                run(
                    gx,
                    gy,
                    1,
                    stream_of().cuda_stream,
                    func,
                    meta,
                    None,
                    None,
                    None,
                    x,
                    o,
                    s,
                    dd,
                )

        else:
            kern = compiled[grid]

            def launch(x, o, s, dd):
                if need_u8:
                    o = o.view(torch.uint8)
                kern(x, o, s, dd)

        # One probe launch: a backend that accepts the shortcut but crashes on
        # it must not poison the cache.
        launch(x_c, target, scale, d)
        _RUN[key] = launch
        return launch
    except Exception:  # noqa: BLE001 - fall back to the portable path
        _RUN[key] = False
        return False


def _run_portable(x_c, out, scale, m, d, plan, device):
    nblk, block, warps, stages, iters, limit, fmt, i64, rows = plan
    even = 1 if d % block == 0 else 0
    need_u8 = fmt >= 5
    grid = (m // rows, nblk // iters)
    scratch = None
    if fmt == 2:
        scratch = torch.empty(out.shape, dtype=torch.float32, device=device)
    target = out if scratch is None else scratch
    if need_u8:
        target = target.view(torch.uint8)

    def _launch():
        if scratch is None:
            _silu_and_mul_quant_kernel[grid](
                x_c,
                target,
                scale,
                d,
                block,
                limit,
                fmt,
                i64,
                even,
                iters,
                rows,
                num_warps=warps,
                num_stages=stages,
            )
        else:
            _silu_and_mul_scaled_kernel[grid](
                x_c,
                target,
                scale,
                d,
                block,
                limit,
                i64,
                even,
                iters,
                num_warps=warps,
                num_stages=stages,
            )

    if device.type == "cuda":
        if not _SINGLE_DEVICE:
            _SINGLE_DEVICE.append(torch.cuda.device_count() == 1)
        if _SINGLE_DEVICE[0] or device.index in (None, torch.cuda.current_device()):
            _launch()
            if scratch is not None:
                out.copy_(scratch)
            return out
    with torch_device_fn.device(device):
        _launch()
    if scratch is not None:
        out.copy_(scratch)
    return out


def silu_and_mul_quant_out(x, scale, out):
    return silu_and_mul_quant(x, scale, out)
