# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""T-Head stable MoE permutation with grouped copies and cached launch code.

The shared entry helpers preserve vLLM storage, scale and public scratch semantics.
Only compiled code is cached; tensors, addresses and streams are supplied per call.
PPU tiles use fixed configurations selected by offline Event sweeps, avoiding
runtime tuning in the cached launcher. NVIDIA's autotuned paths remain shared.
"""

import logging
from contextlib import nullcontext
from math import prod
from threading import RLock

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.moe_permute import (
    _empty_offsets,
    _fused,
    _int32_ids,
    _plan,
    _raw_pointer,
    _reserve_native_fields,
    _route,
    _scale_output_strides,
    _scan,
)
from flaggems_vllm.runtime.backend._thead.ops.moe_unpermute import _run_prepared

_DEVICE_TYPES = ("cuda",)


class _Workspace:
    def __init__(self, scratch, experts, local, device, rows):
        self.max_expanded_rows = rows

        def alloc(n, dtype=torch.int32):
            return torch.empty(n, dtype=dtype, device=device)

        if scratch is None:
            self.permuted_idx = alloc(rows)
            self.inv_permuted_idx = alloc(rows)
            self.expert_first_token_offset = alloc(local + 1, torch.int64)
        if rows > 8192 or (rows > 2048 and experts >= 1024):
            self.rank = alloc(rows)
            n = (2 * experts + 1) * triton.cdiv(rows, 1024)
            self.counts = alloc(n)
            self.prefix = alloc(n)
            self.sums = alloc(triton.cdiv(n, 4096)) if n > 4096 else None
            self.chunk_prefix = alloc(triton.cdiv(n, 4096)) if n > 4096 else None


def _workspace(scratch, experts, local, device, rows):
    if scratch is None:
        return _Workspace(None, experts, local, device, rows)
    assert device == scratch.device
    assert experts == scratch.num_experts
    assert local == scratch.num_local_experts
    _reserve_native_fields(scratch, rows)
    scratch.token_expert_indices
    ws = getattr(scratch, "_thead_permute", None)
    if ws is None or ws.max_expanded_rows < scratch.max_expanded_rows:
        ws = _Workspace(scratch, experts, local, device, scratch.max_expanded_rows)
        scratch._thead_permute = ws
    ws.permuted_idx = scratch.permuted_idx
    ws.inv_permuted_idx = scratch.inv_permuted_idx
    ws.expert_first_token_offset = scratch.expert_first_token_offset
    return ws


@triton.jit
def _copy_rows(
    X,
    SCALE,
    PERM,
    Y,
    OUT_SCALE,
    OFF,
    R: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    S: tl.constexpr,
    EP: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
):
    # Several rows per CTA avoid the PPU's slow one-row wide-copy schedule.
    row = tl.program_id(0) * T + tl.arange(0, T)
    col = tl.program_id(1) * B + tl.arange(0, B)
    src = tl.load(PERM + row, row < R, other=R)
    valid = (row < R) & (src < R)
    value = tl.load(
        X + (src[:, None] // K) * H + col[None, :],
        valid[:, None] & (col[None, :] < H),
        other=0,
    )
    tl.store(
        Y + row[:, None] * H + col[None, :], value, valid[:, None] & (col[None, :] < H)
    )
    if S > 0:
        if tl.program_id(1) == 0:
            for j in range(tl.cdiv(S, B)):
                sc = j * B + tl.arange(0, B)
                token = tl.minimum(src, R - 1) // K
                v = tl.load(
                    SCALE + token[:, None] * S + sc[None, :],
                    (row[:, None] < R) & (sc[None, :] < S),
                    other=0,
                )
                tl.store(
                    OUT_SCALE + row[:, None] * S + sc[None, :],
                    v,
                    (row[:, None] < R) & (sc[None, :] < S),
                )


@triton.jit
def _scatter_rows(
    X,
    SCALE,
    IDS,
    MAP,
    RANK,
    PREFIX,
    CHUNK_PREFIX,
    INV,
    PERM,
    OFF,
    KEYS,
    ORDER,
    MAPPED,
    Y,
    OUT_SCALE,
    R: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    NB: tl.constexpr,
    S: tl.constexpr,
    SCAN: tl.constexpr,
    HIER: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
):
    row = tl.program_id(0) * T + tl.arange(0, T)
    key = _route(IDS, MAP, row, R, E, MAP is not None)
    pos = key * NB + row // 1024
    base = tl.load(PREFIX + pos, row < R, other=0)
    if HIER:
        base += tl.load(CHUNK_PREFIX + pos // SCAN, row < R, other=0)
    dst = base + tl.load(RANK + row, row < R, other=0)
    local = (MAP is None) | (key < L)
    if tl.program_id(1) == 0:
        tl.store(INV + row, dst, row < R)
        tl.store(PERM + dst, tl.where(local, row, R), row < R)
        if KEYS is not None:
            tl.store(KEYS + dst, key, row < R)
            tl.store(ORDER + dst, row, row < R)
            if MAP is not None:
                tl.store(MAPPED + row, key, row < R)
        bins: tl.constexpr = 2 * E + 1 if MAP is not None else E + 1
        offpos = tl.minimum(row, bins - 1) * NB
        offset = tl.load(PREFIX + offpos, row <= L, other=0)
        if HIER:
            offset += tl.load(CHUNK_PREFIX + offpos // SCAN, row <= L, other=0)
        tl.store(OFF + row, tl.where(row >= bins, R, offset).to(tl.int64), row <= L)
    col = tl.program_id(1) * B + tl.arange(0, B)
    mask = (row[:, None] < R) & local[:, None] & (col[None, :] < H)
    value = tl.load(X + (row[:, None] // K) * H + col[None, :], mask, other=0)
    tl.store(Y + dst[:, None] * H + col[None, :], value, mask)
    if S > 0:
        if tl.program_id(1) == 0:
            for j in range(tl.cdiv(S, B)):
                sc = j * B + tl.arange(0, B)
                token = tl.where(local, row, R - 1) // K
                mask_s = (row[:, None] < R) & (sc[None, :] < S)
                scale_value = tl.load(
                    SCALE + token[:, None] * S + sc[None, :], mask_s, other=0
                )
                tl.store(
                    OUT_SCALE + dst[:, None] * S + sc[None, :], scale_value, mask_s
                )


@triton.jit
def _rank_max(a, b):
    return tl.maximum(a, b)


@triton.jit
def _sort_plan(
    IDS,
    MAP,
    COUNTS,
    RANK,
    CAST,
    R: tl.constexpr,
    E: tl.constexpr,
    NB: tl.constexpr,
    B: tl.constexpr,
):
    # Sort (expert, original lane) together: equal experts retain token order.
    # One CTA per input tile replaces an expert-by-tile Cartesian grid.
    tile = tl.program_id(0)
    lane = tl.arange(0, B)
    row = tile * B + lane
    key = _route(IDS, MAP, row, R, E, MAP is not None)
    bins: tl.constexpr = 2 * E + 1 if MAP is not None else E + 1
    histogram = tl.histogram(key, triton.next_power_of_2(bins), mask=row < R)
    expert = tl.arange(0, triton.next_power_of_2(bins))
    tl.store(COUNTS + expert * NB + tile, histogram, expert < bins)
    packed = tl.where(row < R, key, bins).to(tl.uint32) * B + lane
    packed = tl.sort(packed, descending=False)
    sorted_key = packed // B
    original = packed % B
    previous = tl.gather(sorted_key, tl.maximum(lane - 1, 0), axis=0)
    start = tl.where((lane == 0) | (previous != sorted_key), lane, 0)
    start = tl.associative_scan(start, 0, _rank_max)
    tl.store(RANK + tile * B + original, lane - start, tile * B + original < R)
    if CAST is not None:
        value = tl.load(IDS + row, row < R, other=0).to(tl.int32)
        tl.store(CAST + row, value, row < R)


def _use_sort_plan(rows, experts):
    # Crossing tests retain the original planner for short tables and large E.
    # This gate also bounds the packed 32-bit sort key: (2*E + 1)*1024 < 2**32.
    return rows >= 32768 and 128 <= experts <= 512


_fused_impl = _fused.jit_function
_plan_impl = _plan.jit_function


@triton.jit
def _fused_with_cast(
    X,
    SCALE,
    IDS,
    MAP,
    Y,
    SCALE_OUT,
    INV,
    PERM,
    OFF,
    KEYS,
    ORDER,
    MAPPED,
    CAST,
    R: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    S: tl.constexpr,
    BR: tl.constexpr,
    BH: tl.constexpr,
    BS: tl.constexpr,
):
    _fused_impl(
        X,
        SCALE,
        IDS,
        MAP,
        Y,
        SCALE_OUT,
        INV,
        PERM,
        OFF,
        KEYS,
        ORDER,
        MAPPED,
        R,
        H,
        K,
        E,
        L,
        EP,
        S,
        BR,
        BH,
        BS,
    )
    if CAST is not None:
        row = tl.program_id(0)
        value = tl.load(IDS + row, row < R, other=0).to(tl.int32)
        tl.store(CAST + row, value, row < R)


@triton.jit
def _plan_with_cast(
    IDS,
    MAP,
    COUNTS,
    RANK,
    INV,
    PERM,
    OFF,
    KEYS,
    ORDER,
    MAPPED,
    CAST,
    R: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    NB: tl.constexpr,
    EP: tl.constexpr,
    SMALL: tl.constexpr,
    B: tl.constexpr,
):
    _plan_impl(
        IDS,
        MAP,
        COUNTS,
        RANK,
        INV,
        PERM,
        OFF,
        KEYS,
        ORDER,
        MAPPED,
        R,
        E,
        L,
        NB,
        EP,
        SMALL,
        B,
    )
    if CAST is not None:
        row = tl.program_id(1) * B + tl.arange(0, B)
        value = tl.load(IDS + row, row < R, other=0).to(tl.int32)
        tl.store(CAST + row, value, (tl.program_id(0) == 0) & (row < R))


_launchers = {}
_compile_lock = RLock()


def _cached_launch(entry, pointers, constants, grid, **meta):
    addresses = tuple(p.data_ptr() if p is not None else None for p in pointers)
    # Include sub-16-byte alignment: callers may replace scratch/output storage.
    signature = tuple(
        (p.dtype, a % 16) if p is not None else None
        for p, a in zip(pointers, addresses)
    )
    device = next(p.device.index for p in pointers if p is not None)
    key = (entry, device, signature, constants, grid, tuple(meta.items()))
    runner = _launchers.get(key)
    if runner is None:
        with _compile_lock:
            runner = _launchers.get(key)
            if runner is None:
                fn = entry
                while not isinstance(fn, triton.runtime.jit.JITFunction):
                    fn = fn.fn
                compiled = fn.run(*pointers, *constants, grid=grid, warmup=True, **meta)
                launcher = compiled.run
                direct = (
                    type(launcher).__module__ == "triton.backends.ppu.driver"
                    and getattr(launcher, "global_scratch_size", 1) == 0
                    and getattr(launcher, "profile_scratch_size", 1) == 0
                )
                runner = compiled[grid]
                runner.constants = constants
                runner.grid = grid
                runner.native_launch = launcher.launch if direct else None
                runner.native_args = (
                    compiled.function,
                    getattr(launcher, "launch_cooperative_grid", False),
                    getattr(launcher, "launch_pdl", False),
                    None,
                    None,
                    compiled.packed_metadata,
                    None,
                    None,
                    None,
                )
                if len(_launchers) >= 1024:
                    _launchers.clear()
                _launchers[key] = runner
    _run_prepared(runner, addresses, device)


def _copy_config(hidden, partitioned):
    # Event sweeps: pack up to 32 narrow rows; use wider tiles for wide rows.
    # The sparse histogram path favors a smaller tile over masked EP payloads.
    if 0 < hidden <= 256:
        block = triton.next_power_of_2(hidden)
        return block, min(32, 4096 // block)
    if hidden >= 4096:
        return 2048, 2
    return (512 if partitioned else 1024), 4


def _launch(
    x,
    scale,
    ids,
    mapping,
    y,
    scale_out,
    inv,
    perm,
    off,
    keys,
    order,
    mapped,
    ws,
    r,
    h,
    k,
    experts,
    local,
    s,
):
    ep = mapping is not None
    if r <= 2048 and h <= 8192 and s <= 8192:
        _cached_launch(
            _fused,
            (x, scale, ids, mapping, y, scale_out, inv, perm, off, keys, order, mapped),
            (
                r,
                h,
                k,
                experts,
                local,
                ep,
                s,
                triton.next_power_of_2(r),
                triton.next_power_of_2(max(h, 1)),
                triton.next_power_of_2(max(s, 1)),
            ),
            (max(r, local + 1), 1, 1),
            num_warps=4,
        )
        return
    bins = 2 * experts + 1 if ep else experts + 1
    nb = triton.cdiv(r, 1024)
    # Measured crossing point: direct scans save two launches at medium R.
    # Large route/expert tables retain bounded scans and fused scatter copies.
    if r <= 8192 and (r <= 2048 or experts < 1024):
        _cached_launch(
            _plan,
            (ids, mapping, None, None, inv, perm, off, keys, order, mapped),
            (r, experts, local, nb, ep, True, triton.next_power_of_2(r)),
            (max(bins, local + 1), 1, 1),
            num_warps=4,
        )
    else:
        if _use_sort_plan(r, experts):
            _cached_launch(
                _sort_plan,
                (ids, mapping, ws.counts, ws.rank, None),
                (r, experts, nb, 1024),
                (nb, 1, 1),
                num_warps=8,
            )
        else:
            _cached_launch(
                _plan,
                (ids, mapping, ws.counts, ws.rank, inv, perm, off, keys, order, mapped),
                (r, experts, local, nb, ep, False, 1024),
                (bins, nb, 1),
                num_warps=4,
            )
        n = bins * nb
        scan = min(4096, triton.next_power_of_2(n))
        chunks = triton.cdiv(n, scan)
        _cached_launch(
            _scan,
            (ws.counts, ws.prefix, ws.sums),
            (n, scan),
            (chunks, 1, 1),
            num_warps=4,
        )
        if chunks > 1:
            _cached_launch(
                _scan,
                (ws.sums, ws.chunk_prefix, None),
                (chunks, triton.next_power_of_2(chunks)),
                (1, 1, 1),
                num_warps=4,
            )
        b, t = _copy_config(h, True)
        _cached_launch(
            _scatter_rows,
            (
                x,
                scale,
                ids,
                mapping,
                ws.rank,
                ws.prefix,
                ws.chunk_prefix,
                inv,
                perm,
                off,
                keys,
                order,
                mapped,
                y,
                scale_out,
            ),
            (r, h, k, experts, local, nb, s, scan, chunks > 1, b, t),
            (triton.cdiv(max(r, local + 1), t), max(1, triton.cdiv(h, b)), 1),
            num_warps=4,
        )
        return
    b, t = _copy_config(h, False)
    _cached_launch(
        _copy_rows,
        (x, scale, perm, y, scale_out, off),
        (r, h, k, local, s, ep, b, t),
        (triton.cdiv(r, t), max(1, triton.cdiv(h, b)), 1),
        num_warps=4,
    )


def _moe_permute(
    hidden_states,
    a1q_scale,
    topk_ids,
    n_expert,
    n_local_expert=-1,
    expert_map=None,
    permuted_hidden_states=None,
    scratch=None,
):
    """Match vLLM 0.32's Python entry and native storage-level permutation.

    Activation/output/map strides are ignored exactly as in the CUDA kernel;
    scale indexing respects logical strides. Undefined out-of-storage native
    accesses are rejected instead of launching an unsafe GPU operation.
    """
    x = hidden_states
    t, h = x.size()
    k = topk_ids.size(1)
    assert (
        h * x.element_size()
    ) % 16 == 0, "permue kernel need hidden dim align to 16B"
    r = t * k
    local = n_expert if n_local_expert == -1 else n_local_expert
    out = permuted_hidden_states
    if out is None:
        out = torch.empty((r, h), device=x.device, dtype=x.dtype)
    assert out.size() == (
        r,
        h,
    ), f"Expected permuted hidden states to be {(r, h)} but got {out.size()}"
    if x.device.type not in _DEVICE_TYPES:
        raise NotImplementedError("T-Head moe_permute requires a PPU")
    if scratch is not None:
        assert topk_ids.device == scratch.device
        assert topk_ids.size(0) == t
    elif topk_ids.size(0) != t:
        raise NotImplementedError(
            "native mismatched-token raw-pointer access is undefined"
        )
    if x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.uint8,
    ):
        raise RuntimeError("[moe permute]data type dispatch fail!")
    if n_expert <= 0 or r >= 2**31:
        raise NotImplementedError(
            "expert counts must be positive and routes must fit native int32 indices"
        )
    if topk_ids.device != x.device or out.device != x.device:
        raise NotImplementedError("native cross-device raw-pointer access is undefined")
    device_fn = torch.cuda if x.device.type == "cuda" else runtime.torch_device_fn
    context = (
        nullcontext()
        if x.device.index == device_fn.current_device()
        else device_fn.device(x.device)
    )
    with context:
        ws = _workspace(scratch, n_expert, local, x.device, r)
        inv, perm = ws.inv_permuted_idx, ws.permuted_idx
        if inv.numel() != r:
            inv, perm = inv[:r], perm[:r]
        off = ws.expert_first_token_offset
        ids = _int32_ids(topk_ids, scratch, expert_map is not None)
        if not ids.is_contiguous() or ids.numel() < r:
            _raw_pointer(ids, tl.int32, r * ids.element_size())
        ep_map = None
        if expert_map is not None:
            if expert_map.device != x.device:
                raise NotImplementedError("native cross-device map access is undefined")
            ep_map = _raw_pointer(expert_map, tl.int32, n_expert * 4)
        if out.dtype == x.dtype and x.is_contiguous() and out.is_contiguous():
            # Contiguous inputs/outputs guarantee enough backing storage.
            # Reinterpret FP8 as bytes to preserve every payload bit without
            # repeated storage queries or floating-point conversions.
            if x.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                xp = triton.reinterpret(x, tl.uint8)
                yp = triton.reinterpret(out, tl.uint8)
            else:
                xp, yp = x, out
        else:
            bits = {1: tl.uint8, 2: tl.uint16, 4: tl.uint32}[x.element_size()]
            xp = _raw_pointer(x, bits, t * h * x.element_size())
            yp = _raw_pointer(out, bits, r * h * x.element_size())
        sorted_keys = scratch.permuted_experts_id if scratch is not None else None
        sorted_rows = scratch.sorted_row_idx if scratch is not None else None
        sort_keys = scratch.topk_ids_for_sort if scratch is not None else None
        scale = a1q_scale
        scale_result = None
        scale_input = scale_output = None
        s = 0
        if scale is not None and scale.ndim > 1:
            if scale.dtype in (torch.uint16, torch.uint32, torch.uint64):
                names = {
                    torch.uint16: "UInt16",
                    torch.uint32: "UInt32",
                    torch.uint64: "UInt64",
                }
                raise NotImplementedError(
                    f"\"index_cuda\" not implemented for '{names[scale.dtype]}'"
                )
            if scale.device != x.device:
                raise RuntimeError(
                    "indices should be either on cpu or on the same device as the indexed tensor"
                )
            s = prod(scale.shape[1:]) * scale.element_size()
            scale_copy = (
                scale.clone()
                if scale.is_conj() or scale.is_neg()
                else scale.contiguous()
            )
            scale_input = triton.reinterpret(scale_copy, tl.uint8)
            scale_shape = (r, *scale.shape[1:])
            strides = (
                _scale_output_strides(tuple(scale.shape), scale.stride(), r)
                if scale.ndim > 2
                else None
            )
            if strides is None:
                scale = torch.empty(scale_shape, device=scale.device, dtype=scale.dtype)
            else:
                result = torch.empty_strided(
                    scale_shape, strides, device=scale.device, dtype=scale.dtype
                )
                if result.is_contiguous():
                    scale = result
                else:
                    scale_result = result
                    scale = torch.empty(
                        scale_shape, device=scale.device, dtype=scale.dtype
                    )
            scale_output = triton.reinterpret(scale, tl.uint8)
            if a1q_scale.shape[0] == 0 and r:
                raise IndexError("index is out of bounds for dimension with size 0")
            if a1q_scale.shape[0] < t and r and s:
                # Every expanded token is indexed, including clamped EP tails.
                # Native indexing skips bounds checks when the tail is empty,
                # except for an empty leading dimension (checked above).
                # Report the native failure without poisoning the CUDA context.
                raise torch.AcceleratorError(
                    "CUDA error: device-side assert triggered (scale index out of bounds)"
                )
        if r == 0:
            # Preserve native results without its zero-grid launch error flag.
            _empty_offsets[(triton.cdiv(local + 1, 256),)](off, local, 256)
            return (
                out,
                (scale_result.copy_(scale) if scale_result is not None else scale),
                off,
                inv,
                perm,
            )
        _launch(
            xp,
            scale_input,
            ids,
            ep_map,
            yp,
            scale_output,
            inv,
            perm,
            off,
            sorted_keys,
            sorted_rows,
            sort_keys,
            ws,
            r,
            h,
            k,
            n_expert,
            local,
            s,
        )
        return (
            out,
            (scale_result.copy_(scale) if scale_result is not None else scale),
            off,
            inv,
            perm,
        )


# The bridge only validates metadata and allocates output/index storage. It
# never reads device values, computes tensor results, or launches device work.
_HOST_SOURCE = r"""
#include <torch/csrc/autograd/python_variable.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/slice.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <string>
namespace py = pybind11;

static bool plain(py::handle obj) {
    return THPVariable_CheckExact(obj.ptr());
}
static bool readable(const at::Tensor& t, __int128 bytes) {
    const __int128 available = static_cast<__int128>(t.storage().nbytes())
        - static_cast<__int128>(t.storage_offset()) * t.element_size();
    return bytes >= 0 && bytes <= available;
}
static py::object wrap(const at::Tensor& t) {
    return py::reinterpret_steal<py::object>(THPVariable_Wrap(t));
}
static py::object prepare(py::handle x_obj, py::handle scale_obj,
                          py::handle ids_obj, int64_t experts, int64_t local,
                          py::handle map_obj, py::handle output_obj,
                          py::handle scratch) {
    if (!plain(x_obj) || !plain(ids_obj)) return py::none();
    if (!scale_obj.is_none()) {
        if (!plain(scale_obj) || THPVariable_Unpack(scale_obj.ptr()).dim() > 2)
            return py::none();
    }
    const auto& x = THPVariable_Unpack(x_obj.ptr());
    const auto& ids = THPVariable_Unpack(ids_obj.ptr());
    if (!x.is_cuda() || x.dim() != 2 || ids.dim() != 2 || !x.is_contiguous()
        || !ids.is_contiguous() || ids.size(0) != x.size(0)
        || ids.device() != x.device() || x.is_neg() || x.is_conj()
        || ids.is_neg() || ids.is_conj()) return py::none();
    switch (x.scalar_type()) {
        case at::ScalarType::Half: case at::ScalarType::BFloat16:
        case at::ScalarType::Float: case at::ScalarType::Float8_e4m3fn:
        case at::ScalarType::Float8_e5m2: case at::ScalarType::Byte: break;
        default: return py::none();
    }
    if (ids.scalar_type() != at::kInt && ids.scalar_type() != at::kLong)
        return py::none();
    if (local == -1) local = experts;
    const int64_t t = x.size(0), h = x.size(1), k = ids.size(1);
    const __int128 expanded = static_cast<__int128>(t) * k;
    if (experts <= 0 || local < 0 || expanded <= 0 || expanded >= (static_cast<__int128>(1) << 31)
        || h <= 0 || h > 8192 || (h * x.element_size()) % 16 != 0)
        return py::none();
    const int64_t rows = static_cast<int64_t>(expanded);
    if ((rows > 2048 && experts >= 1024) || (rows > 8192 && experts > 512))
        return py::none();
    const bool ep = !map_obj.is_none(), reuse = !scratch.is_none();
    if (ep) {
        if (!plain(map_obj)) return py::none();
        const auto& map = THPVariable_Unpack(map_obj.ptr());
        if (map.device() != x.device() || map.scalar_type() != at::kInt
            || !map.is_contiguous() || map.is_neg() || map.is_conj()
            || !readable(map, static_cast<__int128>(experts) * 4)) return py::none();
    }
    int64_t scale_bytes = 0;
    py::object scale_in = py::none(), scale_out = py::reinterpret_borrow<py::object>(scale_obj);
    if (!scale_obj.is_none() && THPVariable_Unpack(scale_obj.ptr()).dim() == 2) {
        const auto& scale = THPVariable_Unpack(scale_obj.ptr());
        if (scale.device() != x.device() || !scale.is_contiguous()
            || scale.is_neg() || scale.is_conj() || scale.size(0) < t
            || scale.scalar_type() == at::ScalarType::UInt16
            || scale.scalar_type() == at::ScalarType::UInt32
            || scale.scalar_type() == at::ScalarType::UInt64) return py::none();
        const __int128 bytes = static_cast<__int128>(scale.size(1)) * scale.element_size();
        if (bytes > 8192) return py::none();
        scale_bytes = static_cast<int64_t>(bytes);
        scale_in = py::reinterpret_borrow<py::object>(scale_obj);
        scale_out = wrap(at::empty({rows, scale.size(1)}, scale.options().requires_grad(false)));
    }
    py::object out, inv, perm, off;
    py::object keys = py::none(), order = py::none(), mapped = py::none();
    py::object cast = py::none();
    if (reuse) {
        // Only the established scratch protocol; growth and exceptions stay in
        // the Python entry, so workspace ownership/locks retain their semantics.
        if (std::string(Py_TYPE(scratch.ptr())->tp_name) != "MoEPermuteScratch"
            || !py::hasattr(scratch, "token_expert_indices")
            || !py::hasattr(scratch, "max_expanded_rows")) return py::none();
        if (scratch.attr("num_experts").cast<int64_t>() != experts
            || scratch.attr("num_local_experts").cast<int64_t>() != local
            || scratch.attr("max_expanded_rows").cast<int64_t>() < rows
            || !scratch.attr("device").equal(x_obj.attr("device")))
            return py::none();
        inv = scratch.attr("inv_permuted_idx");
        perm = scratch.attr("permuted_idx");
        off = scratch.attr("expert_first_token_offset");
        keys = scratch.attr("permuted_experts_id");
        order = scratch.attr("sorted_row_idx");
        mapped = scratch.attr("topk_ids_for_sort");
        for (py::handle obj : {py::handle(inv), py::handle(perm), py::handle(keys),
                               py::handle(order), py::handle(mapped)}) {
            if (!plain(obj)) return py::none();
            const auto& tensor = THPVariable_Unpack(obj.ptr());
            if (tensor.device() != x.device() || tensor.scalar_type() != at::kInt
                || tensor.dim() != 1 || !tensor.is_contiguous()
                || tensor.numel() < rows) return py::none();
        }
        if (ids.scalar_type() == at::kLong) {
            cast = scratch.attr("topk_ids_int32");
            if (!plain(cast)) return py::none();
            const auto& buffer = THPVariable_Unpack(cast.ptr());
            if (buffer.device() != x.device() || buffer.scalar_type() != at::kInt
                || buffer.dim() != 1 || !buffer.is_contiguous()
                || buffer.numel() < rows) return py::none();
        }
        if (!plain(off)) return py::none();
        const auto& offsets = THPVariable_Unpack(off.ptr());
        if (offsets.device() != x.device() || offsets.scalar_type() != at::kLong
            || offsets.dim() != 1 || !offsets.is_contiguous()
            || offsets.numel() != local + 1) return py::none();
        if (THPVariable_Unpack(inv.ptr()).numel() != rows)
            inv = wrap(THPVariable_Unpack(inv.ptr()).slice(0, 0, rows));
        if (THPVariable_Unpack(perm.ptr()).numel() != rows)
            perm = wrap(THPVariable_Unpack(perm.ptr()).slice(0, 0, rows));
    }
    if (!output_obj.is_none()) {
        if (!plain(output_obj)) return py::none();
        const auto& y = THPVariable_Unpack(output_obj.ptr());
        if (y.device() != x.device() || y.scalar_type() != x.scalar_type()
            || y.dim() != 2 || y.size(0) != rows || y.size(1) != h
            || !y.is_contiguous() || y.is_neg() || y.is_conj()) return py::none();
        out = py::reinterpret_borrow<py::object>(output_obj);
    } else {
        out = wrap(at::empty({rows, h}, x.options().requires_grad(false)));
    }
    if (!reuse) {
        const auto options = x.options().dtype(at::kInt).requires_grad(false);
        inv = wrap(at::empty({rows}, options));
        perm = wrap(at::empty({rows}, options));
        off = wrap(at::empty({local + 1}, options.dtype(at::kLong)));
    }
    py::object rank = py::none(), counts = py::none(), prefix = py::none();
    py::object sums = py::none(), chunk_prefix = py::none();
    if (rows > 8192) {
        const int64_t capacity = reuse ? scratch.attr("max_expanded_rows").cast<int64_t>() : rows;
        py::object saved = reuse && py::hasattr(scratch, "_thead_fast_permute")
            ? scratch.attr("_thead_fast_permute") : py::object(py::none());
        bool usable = !saved.is_none() && py::isinstance<py::tuple>(saved)
            && py::len(saved) == 6 && saved[py::int_(0)].cast<int64_t>() >= capacity;
        if (usable) {
            rank = saved[py::int_(1)]; counts = saved[py::int_(2)];
            prefix = saved[py::int_(3)]; sums = saved[py::int_(4)];
            chunk_prefix = saved[py::int_(5)];
        } else {
            const int64_t n = (2 * experts + 1) * ((capacity + 1023) / 1024);
            auto options = x.options().dtype(at::kInt).requires_grad(false);
            rank = wrap(at::empty({capacity}, options));
            counts = wrap(at::empty({n}, options));
            prefix = wrap(at::empty({n}, options));
            if (n > 4096) {
                sums = wrap(at::empty({(n + 4095) / 4096}, options));
                chunk_prefix = wrap(at::empty({(n + 4095) / 4096}, options));
            }
            if (reuse) scratch.attr("_thead_fast_permute") =
                py::make_tuple(capacity, rank, counts, prefix, sums, chunk_prefix);
        }
    }
    auto pointers = py::make_tuple(x_obj, scale_in, ids_obj, map_obj, out,
                                  scale_in.is_none() ? py::object(py::none()) : scale_out,
                                  inv, perm, off, keys, order, mapped,
                                  rank, counts, prefix, sums, chunk_prefix, cast);
    py::tuple addresses(18), alignment(18);
    for (size_t i = 0; i < 18; ++i) {
        if (pointers[i].is_none()) {
            addresses[i] = py::none(); alignment[i] = py::none();
        } else {
            const auto& tensor = THPVariable_Unpack(pointers[i].ptr());
            const uintptr_t address = reinterpret_cast<uintptr_t>(tensor.const_data_ptr());
            addresses[i] = py::int_(address); alignment[i] = py::int_(address % 16);
        }
    }
    auto key = py::make_tuple(x.device().index(), static_cast<int>(x.scalar_type()),
                             static_cast<int>(ids.scalar_type()), rows, h, k,
                             experts, local, ep, reuse, scale_bytes, alignment);
    return py::make_tuple(key, addresses, pointers, out, off, inv, perm, scale_out);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("prepare", &prepare); }
"""

_host_prepare = None
_small_launchers = {}


def _python_prepare(*args):
    return None


def _initialize_host_prepare():
    global _host_prepare
    with _compile_lock:
        if _host_prepare is None:
            try:
                from torch.utils.cpp_extension import load_inline

                _host_prepare = load_inline(
                    name="_fg_thead_moe_permute_host",
                    cpp_sources=_HOST_SOURCE,
                    extra_cflags=["-O3"],
                    with_cuda=False,
                    no_implicit_headers=True,
                ).prepare
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "PPU moe_permute metadata bridge unavailable; "
                    "using Python validation: %s",
                    exc,
                )
                _host_prepare = _python_prepare


def _small_runner(key, pointers):
    pipeline = _small_launchers.get(key)
    if pipeline is not None:
        return pipeline
    device, _, _, rows, hidden, topk, experts, local, ep = key[:9]
    if torch._C._cuda_getDevice() != device:
        with torch.cuda.device(device):
            return _small_runner(key, pointers)
    with _compile_lock:
        pipeline = _small_launchers.get(key)
        if pipeline is not None:
            return pipeline
        args = list(pointers)
        if args[0].dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            args[0] = triton.reinterpret(args[0], tl.uint8)
            args[4] = triton.reinterpret(args[4], tl.uint8)
        if args[1] is not None:
            args[1] = triton.reinterpret(args[1], tl.uint8)
            args[5] = triton.reinterpret(args[5], tl.uint8)
        scale_bytes = key[10]
        pipeline = []

        def add(entry, indices, constants, grid, warps=4):
            fn = entry
            while not isinstance(fn, triton.runtime.jit.JITFunction):
                fn = fn.fn
            values = tuple(args[i] if i >= 0 else None for i in indices)
            compiled = fn.run(
                *values, *constants, grid=grid, warmup=True, num_warps=warps
            )
            launcher = compiled.run
            runner = compiled[grid]
            runner.grid, runner.constants = grid, constants
            runner.pointer_indices = indices
            direct = (
                type(launcher).__module__ == "triton.backends.ppu.driver"
                and getattr(launcher, "global_scratch_size", 1) == 0
                and getattr(launcher, "profile_scratch_size", 1) == 0
            )
            runner.native_launch = launcher.launch if direct else None
            runner.native_args = (
                compiled.function,
                getattr(launcher, "launch_cooperative_grid", False),
                getattr(launcher, "launch_pdl", False),
                None,
                None,
                compiled.packed_metadata,
                None,
                None,
                None,
            )
            pipeline.append(runner)

        if rows <= 2048:
            add(
                _fused_with_cast,
                (*range(12), 17),
                (
                    rows,
                    hidden,
                    topk,
                    experts,
                    local,
                    ep,
                    scale_bytes,
                    triton.next_power_of_2(rows),
                    triton.next_power_of_2(hidden),
                    triton.next_power_of_2(max(scale_bytes, 1)),
                ),
                (max(rows, local + 1), 1, 1),
            )
        else:
            bins = 2 * experts + 1 if ep else experts + 1
            nb = triton.cdiv(rows, 1024)
            small = rows <= 8192
            if not small and _use_sort_plan(rows, experts):
                add(
                    _sort_plan,
                    (2, 3, 13, 12, 17),
                    (rows, experts, nb, 1024),
                    (nb, 1, 1),
                    warps=8,
                )
            else:
                add(
                    _plan_with_cast,
                    (2, 3, 13, 12, 6, 7, 8, 9, 10, 11, 17),
                    (
                        rows,
                        experts,
                        local,
                        nb,
                        ep,
                        small,
                        triton.next_power_of_2(rows) if small else 1024,
                    ),
                    (max(bins, local + 1) if small else bins, 1 if small else nb, 1),
                )
            block, tile = _copy_config(hidden, not small)
            if small:
                add(
                    _copy_rows,
                    (0, 1, 7, 4, 5, 8),
                    (rows, hidden, topk, local, scale_bytes, ep, block, tile),
                    (triton.cdiv(rows, tile), triton.cdiv(hidden, block), 1),
                )
            else:
                n = bins * nb
                scan = min(4096, triton.next_power_of_2(n))
                chunks = triton.cdiv(n, scan)
                add(_scan, (13, 14, 15), (n, scan), (chunks, 1, 1))
                if chunks > 1:
                    add(
                        _scan,
                        (15, 16, -1),
                        (chunks, triton.next_power_of_2(chunks)),
                        (1, 1, 1),
                    )
                add(
                    _scatter_rows,
                    (0, 1, 2, 3, 12, 14, 16, 6, 7, 8, 9, 10, 11, 4, 5),
                    (
                        rows,
                        hidden,
                        topk,
                        experts,
                        local,
                        nb,
                        scale_bytes,
                        scan,
                        chunks > 1,
                        block,
                        tile,
                    ),
                    (
                        triton.cdiv(max(rows, local + 1), tile),
                        triton.cdiv(hidden, block),
                        1,
                    ),
                )
        pipeline = tuple(pipeline)
        if len(_small_launchers) >= 1024:
            _small_launchers.clear()
        _small_launchers[key] = pipeline
        return pipeline


def moe_permute(
    hidden_states,
    a1q_scale,
    topk_ids,
    n_expert,
    n_local_expert=-1,
    expert_map=None,
    permuted_hidden_states=None,
    scratch=None,
):
    if _host_prepare is None:
        _initialize_host_prepare()
    prepared = _host_prepare(
        hidden_states,
        a1q_scale,
        topk_ids,
        n_expert,
        n_local_expert,
        expert_map,
        permuted_hidden_states,
        scratch,
    )
    if prepared is not None:
        key, addresses, pointers, out, off, inv, perm, scale_out = prepared
        pipeline = _small_runner(key, pointers)
        for runner in pipeline:
            selected = tuple(
                addresses[i] if i >= 0 else None for i in runner.pointer_indices
            )
            _run_prepared(runner, selected, key[0])
        return out, scale_out, off, inv, perm
    return _moe_permute(
        hidden_states,
        a1q_scale,
        topk_ids,
        n_expert,
        n_local_expert,
        expert_map,
        permuted_hidden_states,
        scratch,
    )
