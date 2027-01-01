# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""T-Head stable MoE permutation using Python dispatch and Triton kernels.

The shared entry helpers preserve vLLM storage, scale and public scratch semantics.
Only compiled code is cached; tensors, addresses and streams are supplied per call.
PPU tiles use fixed configurations selected by offline Event sweeps, avoiding
runtime tuning in the Triton launcher. NVIDIA's autotuned paths remain shared.
"""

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
def _load_prefix(
    PREFIX, CHUNKS, pos, mask, N: tl.constexpr, SCAN: tl.constexpr, HIER: tl.constexpr
):
    base = tl.load(PREFIX + pos, mask, other=0)
    if HIER == 2:
        # Reduce raw chunk totals in the scatter, saving a chunk-scan launch.
        count: tl.constexpr = (N + SCAN - 1) // SCAN
        for chunk in tl.static_range(count):
            total = tl.load(CHUNKS + chunk)
            base += tl.where(chunk < pos // SCAN, total, 0)
    elif HIER:
        base += tl.load(CHUNKS + pos // SCAN, mask, other=0)
    return base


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
    bins: tl.constexpr = 2 * E + 1 if MAP is not None else E + 1
    base = _load_prefix(PREFIX, CHUNK_PREFIX, pos, row < R, bins * NB, SCAN, HIER)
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
        offpos = tl.minimum(row, bins - 1) * NB
        offset = _load_prefix(
            PREFIX, CHUNK_PREFIX, offpos, row <= L, bins * NB, SCAN, HIER
        )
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
                runner = compiled[grid]
                if len(_launchers) >= 1024:
                    _launchers.clear()
                _launchers[key] = runner
    # Use Triton's launcher with this call's tensors and current stream. Cache
    # compiled code only; scratch/output storage and streams may change.
    stream = runtime.torch_device_fn.current_stream(device).cuda_stream
    runner(*pointers, *constants, stream=stream)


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
    cast,
):
    ep = mapping is not None
    cast_arg = () if cast is None else (cast,)
    if r <= 2048 and h <= 8192 and s <= 8192:
        _cached_launch(
            _fused if cast is None else _fused_with_cast,
            (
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
            )
            + cast_arg,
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
            _plan if cast is None else _plan_with_cast,
            (ids, mapping, None, None, inv, perm, off, keys, order, mapped) + cast_arg,
            (r, experts, local, nb, ep, True, triton.next_power_of_2(r)),
            (max(bins, local + 1), 1, 1),
            num_warps=4,
        )
    else:
        if _use_sort_plan(r, experts):
            _cached_launch(
                _sort_plan,
                (ids, mapping, ws.counts, ws.rank, cast),
                (r, experts, nb, 1024),
                (nb, 1, 1),
                num_warps=8,
            )
        else:
            _cached_launch(
                _plan if cast is None else _plan_with_cast,
                (
                    ids,
                    mapping,
                    ws.counts,
                    ws.rank,
                    inv,
                    perm,
                    off,
                    keys,
                    order,
                    mapped,
                )
                + cast_arg,
                (r, experts, local, nb, ep, False, 1024),
                (bins, nb, 1),
                num_warps=4,
            )
        n = bins * nb
        scan = min(4096, triton.next_power_of_2(n))
        chunks = triton.cdiv(n, scan)
        # Bound the extra work per row. Wide rows and long chunk tables retain
        # the standalone scan; narrow rows can avoid its launch overhead.
        hierarchy = 2 if h <= 256 and 1 < chunks <= 32 else chunks > 1
        _cached_launch(
            _scan,
            (ws.counts, ws.prefix, ws.sums),
            (n, scan),
            (chunks, 1, 1),
            num_warps=4,
        )
        if chunks > 1 and hierarchy != 2:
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
                ws.sums if hierarchy == 2 else ws.chunk_prefix,
                inv,
                perm,
                off,
                keys,
                order,
                mapped,
                y,
                scale_out,
            ),
            (r, h, k, experts, local, nb, s, scan, hierarchy, b, t),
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
        cast = None
        if (
            scratch is not None
            and r > 0
            and topk_ids.dtype == torch.int64
            and topk_ids.ndim == 2
            and topk_ids.is_contiguous()
            and not topk_ids.is_neg()
        ):
            # Route loads already narrow to int32. Populate the public cast
            # buffer in the same Triton launch instead of a separate copy.
            ids, cast = topk_ids, scratch.topk_ids_int32
        else:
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
            cast,
        )
        return (
            out,
            (scale_result.copy_(scale) if scale_result is not None else scale),
            off,
            inv,
            perm,
        )
