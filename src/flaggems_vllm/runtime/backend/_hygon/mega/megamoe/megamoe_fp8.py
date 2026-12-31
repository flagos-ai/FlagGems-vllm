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

"""Single-kernel lock-free persistent FP8 MegaMoE for Hygon BW1101 (gfx938).

Supports 1..1,024 BF16 tokens per rank, H=5120, I=2304, 384 experts (48 local
experts per rank), and top-6 routing across EP8 on gfx938. Uses ordinary HIP
launches with dynamic CTA role claiming, arrival-driven combine, and even/odd
parity double buffering across both Eager (Prefill) and HIP Graph (Decode).
"""

from __future__ import annotations

import ctypes as ct
import functools
import os
import warnings
import weakref
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, dataclass
from math import isfinite, prod
from typing import Any, Callable, NamedTuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from . import _host

try:
    import triton.experimental.tle as tle_api
    import triton.experimental.tle.language as tle
except ImportError:
    tle_api = None
    tle = None


def _detect_tle_set_layout_support() -> bool:
    if tle is None:
        return False
    is_supported = getattr(tle_api, "is_tle_supported", None)
    if callable(is_supported):
        try:
            if not is_supported("gpu.set_layout"):
                return False
        except Exception:
            return False
    return (
        hasattr(tle, "gpu")
        and hasattr(tle.gpu, "set_layout")
        and hasattr(tle.gpu, "BlockEncoding")
        and hasattr(tle.gpu, "SlicedEncoding")
    )


_HAS_TLE_SET_LAYOUT_HOST = _detect_tle_set_layout_support()
_HAS_TLE_SET_LAYOUT = tl.constexpr(_HAS_TLE_SET_LAYOUT_HOST)
_WARNED_BAD_TLE_ENV: set[str] = set()


def _tle_set_layout_enabled() -> bool:
    if not _HAS_TLE_SET_LAYOUT_HOST:
        return False
    raw = os.environ.get("FLAGGEMS_MEGAMOE_ENABLE_TLE_SET_LAYOUT", "1").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    if raw not in _WARNED_BAD_TLE_ENV:
        _WARNED_BAD_TLE_ENV.add(raw)
        warnings.warn(
            f"Unrecognized FLAGGEMS_MEGAMOE_ENABLE_TLE_SET_LAYOUT={raw!r}; "
            "expected 1/true/yes/on or 0/false/no/off, defaulting to enabled",
            stacklevel=2,
        )
    return True


_WORLD = 8
_IPC_LAYOUT_VERSION = 2
_HIDDEN = 5120
_INTERMEDIATE = 2304
_EXPERTS = 384
_LOCAL_EXPERTS = _EXPERTS // _WORLD
_TOP_K = 6
_MAX_TOKENS = 1024
_SHARED_W1_BYTES = 2 * _INTERMEDIATE * _HIDDEN  # 23,592,960 B (22.50 MiB)
_SHARED_W2_BYTES = _HIDDEN * _INTERMEDIATE  # 11,796,480 B (11.25 MiB)
_SHARED_S1_BYTES = 2 * _INTERMEDIATE * 4  # 18,432 B
_SHARED_S2_BYTES = _HIDDEN * 4  # 20,480 B
_SHARED_W2_OFF = _SHARED_W1_BYTES  # 23,592,960
_SHARED_S1_OFF = _SHARED_W2_OFF + _SHARED_W2_BYTES  # 35,389,440
_SHARED_S2_OFF = _SHARED_S1_OFF + _SHARED_S1_BYTES  # 35,407,872
_SHARED_BASE_BYTES = _SHARED_S2_OFF + _SHARED_S2_BYTES  # 35,428,352 (33.79 MiB)
_SHARED_W2_OFF_TL = tl.constexpr(_SHARED_W2_OFF)
_SHARED_S1_OFF_TL = tl.constexpr(_SHARED_S1_OFF)
_SHARED_S2_OFF_TL = tl.constexpr(_SHARED_S2_OFF)
_PACKED_W1_SHAPE = (
    _LOCAL_EXPERTS,
    (2 * _INTERMEDIATE) // 256,
    _HIDDEN // 128,
    2,
    2,
    2,
    4,
    2,
    2,
    16,
    2,
    8,
)
_PACKED_W2_SHAPE = (
    _LOCAL_EXPERTS,
    _HIDDEN // 128,
    _INTERMEDIATE // 128,
    2,
    2,
    4,
    2,
    2,
    16,
    2,
    8,
)
_PACKED_S1_SHAPE = (_LOCAL_EXPERTS, 2 * _INTERMEDIATE)
_PACKED_S2_SHAPE = (_LOCAL_EXPERTS, _HIDDEN)


def _validate_packed_weights(weights, weights_cls, device):
    """Validate prepared FP8 routed and optional shared_base weight layouts."""
    if not isinstance(weights, weights_cls):
        raise ValueError("prepared FP8 weights must match the workspace weight type")
    storage = getattr(weights, "_storage", None)
    if not isinstance(storage, tuple) or len(storage) != 4:
        raise ValueError("prepared FP8 weights must contain a 4-tensor storage tuple")
    expected = (
        ("w1", _PACKED_W1_SHAPE, torch.float8_e4m3fn),
        ("w1_scale", _PACKED_S1_SHAPE, torch.float32),
        ("w2", _PACKED_W2_SHAPE, torch.float8_e4m3fn),
        ("w2_scale", _PACKED_S2_SHAPE, torch.float32),
    )
    for (name, shape, dtype), tensor in zip(expected, storage):
        if (
            not isinstance(tensor, torch.Tensor)
            or tuple(tensor.shape) != shape
            or tensor.dtype is not dtype
            or not tensor.is_contiguous()
            or tensor.device != device
        ):
            raise ValueError(
                f"prepared {name} must be contiguous {dtype} {shape} on {device}"
            )
    sb = getattr(weights, "_shared_base", None)
    if sb is not None and (
        not isinstance(sb, torch.Tensor)
        or sb.dtype is not torch.uint8
        or sb.ndim != 1
        or not sb.is_contiguous()
        or sb.device != device
        or sb.numel() < _SHARED_BASE_BYTES
    ):
        raise ValueError(
            f"prepared shared_base must be contiguous 1-D uint8 with at least "
            f"{_SHARED_BASE_BYTES} bytes on {device}"
        )
    return weights


# Measured on 8x BW1101 SGLang native multi-stream inference (C=1..32 with
# shared-expert overlap and HiCache CU contention): 64M spins tolerates >24 s
# of transient single-rank scheduling stagger without false timeouts while
# still failing closed with sticky sync_status != 0 on a true deadlock.
_MAX_SPINS = 64_000_000
_HIP_DEVICE_MALLOC_FINEGRAINED = 1
_HIP_IPC_LAZY_ENABLE_PEER_ACCESS = 1


class _HipIpcHandle(ct.Structure):
    _fields_ = [("reserved", ct.c_char * 64)]


@functools.lru_cache(maxsize=1)
def _hip_runtime():
    runtime = ct.CDLL("libamdhip64.so")
    void_ptr = ct.c_void_p
    signatures = {
        "hipExtMallocWithFlags": [ct.POINTER(void_ptr), ct.c_size_t, ct.c_uint],
        "hipMemset": [void_ptr, ct.c_int, ct.c_size_t],
        "hipIpcGetMemHandle": [ct.POINTER(_HipIpcHandle), void_ptr],
        "hipIpcOpenMemHandle": [ct.POINTER(void_ptr), _HipIpcHandle, ct.c_uint],
        "hipIpcCloseMemHandle": [void_ptr],
        "hipFree": [void_ptr],
    }
    for name, arguments in signatures.items():
        function = getattr(runtime, name)
        function.argtypes = arguments
        function.restype = ct.c_int
    return runtime


def _hip_call(name, *args):
    status = getattr(_hip_runtime(), name)(*args)
    if status:
        raise RuntimeError(f"{name} failed with HIP status {status}")


_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _current_raw_stream(device, device_index: int) -> int:
    if _GET_RAW_STREAM is not None:
        return _GET_RAW_STREAM(device_index)
    return torch.cuda.current_stream(device).cuda_stream


# Route bitfield packing: (rank << _ROUTE_SLOT_SHIFT) | slot avoids runtime
# 32-bit integer division when RANK_SLOTS = TOKENS * TOP is a runtime scalar.
_ROUTE_SLOT_SHIFT = 13
_ROUTE_SLOT_MASK = (1 << _ROUTE_SLOT_SHIFT) - 1
_ROUTE_SLOT_SHIFT_TL = tl.constexpr(_ROUTE_SLOT_SHIFT)
_ROUTE_SLOT_MASK_TL = tl.constexpr(_ROUTE_SLOT_MASK)
assert _MAX_TOKENS * (_TOP_K + 1) <= (1 << _ROUTE_SLOT_SHIFT)

# Track underlying storage ranges packed in-place so view()/detach() aliases
# cannot bypass the double-packing guard. Entries are automatically removed
# when the backing storage is garbage-collected.
_PACKED_IN_PLACE_RANGES: dict[tuple[int, int, int], list[tuple[int, int]]] = {}


def _tensor_storage_key(tensor: torch.Tensor) -> tuple[int, int, int]:
    st = tensor.untyped_storage()
    dev_idx = -1 if tensor.device.index is None else int(tensor.device.index)
    return (int(st.data_ptr()), int(st.nbytes()), dev_idx)


def _tensor_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    base = int(tensor.data_ptr())
    if tensor.numel() == 0:
        return (base, base)
    max_elem = sum(
        (size - 1) * stride
        for size, stride in zip(tensor.shape, tensor.stride())
        if size > 1 and stride > 0
    )
    min_elem = sum(
        (size - 1) * stride
        for size, stride in zip(tensor.shape, tensor.stride())
        if size > 1 and stride < 0
    )
    elem = tensor.element_size()
    return (base + min_elem * elem, base + (max_elem + 1) * elem)


def _storages_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device:
        return False
    a0, a1 = _tensor_byte_range(a)
    b0, b1 = _tensor_byte_range(b)
    return a0 < b1 and b0 < a1


def _mark_storage_packed_in_place(tensor: torch.Tensor) -> None:
    st = tensor.untyped_storage()
    key = _tensor_storage_key(tensor)
    rng = _tensor_byte_range(tensor)
    ranges = _PACKED_IN_PLACE_RANGES.get(key)
    if ranges is None:
        _PACKED_IN_PLACE_RANGES[key] = [rng]
        weakref.finalize(st, _PACKED_IN_PLACE_RANGES.pop, key, None)
    elif rng not in ranges:
        ranges.append(rng)


def _is_packed_in_place(tensor: torch.Tensor, attr: str) -> bool:
    if bool(getattr(tensor, attr, False)):
        return True
    ranges = _PACKED_IN_PLACE_RANGES.get(_tensor_storage_key(tensor))
    if not ranges:
        return False
    t0, t1 = _tensor_byte_range(tensor)
    return any(t0 < r1 and r0 < t1 for r0, r1 in ranges)


_COMPILED_PREP_CACHE: dict[tuple, Any] = {}
_COMPILED_MAIN_CACHE: dict[tuple, Any] = {}
_COMPILE_COUNTS: dict[str, int] = {"prep": 0, "main": 0}


def get_compile_counts() -> dict[str, int]:
    """Return cumulative Triton kernel compilations performed in this process."""
    return dict(_COMPILE_COUNTS)


def _select_combine_width(
    tokens: int, ncta: int, compact: bool, block_m: int, ring_slots: int
) -> int:
    # Keep 512-wide single-wave combine for small T<=26 (e.g., T=24 -> 240 jobs),
    # and widen compact M=16 high-ring regimes (T=27..42, ring_slots>=256) to 1024-wide
    # single-wave dwordx2 combine without changing the 11-regime partition.
    return (
        1024
        if (
            tokens * ((_HIDDEN + 1023) // 1024) >= ncta
            or (compact and block_m == 16 and ring_slots >= 256)
        )
        else 512
    )


def regime_representative_tokens(
    max_tokens: int = _MAX_TOKENS, ncta: int = 256
) -> tuple[int, ...]:
    """Return minimal token counts covering every compile regime in 1..max_tokens."""
    seen = set()
    reps = []
    for t in range(1, min(int(max_tokens), _MAX_TOKENS) + 1):
        sig = regime_signature(t, ncta=ncta)
        if sig not in seen:
            seen.add(sig)
            reps.append(t)
    return tuple(reps)


def _triton_hooks_clear(entries=()) -> bool:
    """Return True only when no Triton/FlagPrism debug or launch hooks are active."""
    return _host.hooks_clear(entries)


class _FastKernelHandle(NamedTuple):
    """Pre-unpacked Triton ``CompiledKernel.run`` dispatch handle.

    Relies on Triton's positional ``CompiledKernel.run`` signature:
    ``run(grid_x, grid_y, grid_z, stream, function, packed_metadata,
    launch_metadata, launch_enter_hook, launch_exit_hook, *args)``.
    """

    run: Callable[..., Any]
    grid_x: int
    grid_y: int
    grid_z: int
    function: Any
    packed_metadata: Any


class _CompiledLauncher(NamedTuple):
    runner: Callable[..., Any]
    fast: _FastKernelHandle | None
    fixed_args: tuple[Any, ...]


def _pack_compiled_launcher(compiled, grid, tail_args, constants) -> _CompiledLauncher:
    runner = compiled[grid]
    fixed_args = (*tail_args, *constants)
    run_fn = getattr(compiled, "run", None)
    fn_handle = getattr(compiled, "function", None)
    packed_metadata = getattr(compiled, "packed_metadata", None)
    if callable(run_fn) and fn_handle is not None and packed_metadata is not None:
        fast = _FastKernelHandle(
            run=run_fn,
            grid_x=grid[0],
            grid_y=grid[1],
            grid_z=grid[2],
            function=fn_handle,
            packed_metadata=packed_metadata,
        )
    else:
        fast = None
    return _CompiledLauncher(runner=runner, fast=fast, fixed_args=fixed_args)


def _resolve_ep8_group_identity(group) -> tuple[object | None, bool]:
    """Pin the concrete ProcessGroup object used to authorize EP8 IPC teardown."""
    if group is not None:
        return group, False
    c10d = getattr(dist, "distributed_c10d", None)
    get_default = (
        getattr(c10d, "_get_default_group", None) if c10d is not None else None
    )
    if callable(get_default):
        try:
            pg = get_default()
            if pg is not None:
                return pg, True
        except Exception:
            pass
    world_pg = getattr(getattr(dist, "group", None), "WORLD", None)
    if world_pg is not None:
        return world_pg, True
    return None, True


class _HipIpcSlab:
    def __init__(self, size, device, group):
        self.device = device
        self.group = group
        self._group_identity = _resolve_ep8_group_identity(group)
        self.base = ct.c_void_p()
        self.peer_bases = []
        self._mapped = []
        self.rank = dist.get_rank(group)
        handle = _HipIpcHandle()
        error = None
        try:
            _hip_call(
                "hipExtMallocWithFlags",
                ct.byref(self.base),
                size,
                _HIP_DEVICE_MALLOC_FINEGRAINED,
            )
            _hip_call("hipMemset", self.base, 0, size)
            _hip_call("hipIpcGetMemHandle", ct.byref(handle), self.base)
        except Exception as exc:
            error = str(exc)
        entries = [None] * _WORLD
        dist.all_gather_object(entries, (size, bytes(handle), error), group=group)
        if any(entry[0] != size or entry[2] is not None for entry in entries):
            self._free()
            errors = [entry[2] for entry in entries if entry[2] is not None]
            raise RuntimeError(f"HIP IPC allocation or bucket mismatch: {errors}")

        error = None
        try:
            for rank, (_, remote_handle, _) in enumerate(entries):
                if rank == self.rank:
                    self.peer_bases.append(self.base.value)
                    continue
                mapped = ct.c_void_p()
                _hip_call(
                    "hipIpcOpenMemHandle",
                    ct.byref(mapped),
                    _HipIpcHandle.from_buffer_copy(remote_handle),
                    _HIP_IPC_LAZY_ENABLE_PEER_ACCESS,
                )
                self._mapped.append(mapped)
                self.peer_bases.append(mapped.value)
        except Exception as exc:
            error = str(exc)
        errors = [None] * _WORLD
        dist.all_gather_object(errors, error, group=group)
        if any(error is not None for error in errors):
            self.close()
            raise RuntimeError(f"HIP IPC peer mapping failed: {errors}")

    def view(self, offset, shape, dtype):
        storage = torch._C._construct_storage_from_data_pointer(
            self.base.value + offset, self.device, prod(shape) * dtype.itemsize
        )
        return torch.empty(0, dtype=dtype, device=self.device).set_(storage).view(shape)

    def pointers(self, offset):
        # Offsets in the IPC slab are rounded to 256 bytes. Prove that
        # all mapped peer base addresses retain at least 16-byte alignment.
        if any((base + offset) % 16 for base in self.peer_bases):
            raise RuntimeError("HIP IPC peer pointer has insufficient alignment")
        return torch.tensor(
            [base + offset for base in self.peer_bases],
            dtype=torch.int64,
            device=self.device,
        )

    def _abandon_local(self):
        # Drop local references without hipFree so surviving peers cannot UAF
        # before driver cleanup on process exit.
        self._mapped.clear()
        self.peer_bases.clear()
        self.base = ct.c_void_p()

    def _free(self):
        if self.base.value is not None:
            _hip_call("hipFree", self.base)
            self.base = ct.c_void_p()

    def close(self, *, force_local_abort: bool = False):
        _close_ipc_slabs_collectively([self], force_local_abort=force_local_abort)


_ABANDONED_DEVICE_REFS: list[Any] = []


def _retain_abandoned_device_refs(refs: tuple[Any, ...]) -> tuple[Any, ...]:
    """Pin live non-IPC GPU tensors when Phase 1 synchronize did not complete.

    Prevents PyTorch's caching allocator from reclaiming non-IPC device buffers
    while an asynchronous kernel could still be in flight after an aborted or
    failed Phase 1 teardown.
    """
    kept = tuple(ref for ref in refs if ref is not None)
    for ref in kept:
        if isinstance(ref, torch.Tensor) and ref.is_cuda:
            _ABANDONED_DEVICE_REFS.append(ref)
    return kept


def _close_ipc_slabs_collectively(
    slabs: list[_HipIpcSlab],
    *,
    force_local_abort: bool = False,
    poisoned: bool = False,
    on_poisoned: Callable[[], None] | None = None,
    on_phase1_synced: Callable[[], None] | None = None,
    group_identity: tuple[object | None, bool] | None = None,
) -> None:
    """Three-phase collective IPC teardown preventing deadlock and cross-rank UAF.

    Phase 1: Synchronize each rank's device and exchange ``(poisoned, sync_err)``
             via ``all_gather_object``. If any rank fails synchronization or
             consensus fails, all 8 ranks mark poisoned, skip all
             ``hipIpcCloseMemHandle`` and ``hipFree`` calls, and raise.
    Phase 2: Close all remote IPC handles across all slabs (collecting errors
             without raising mid-loop) and exchange errors via ``all_gather_object``.
             If any rank fails unmapping or consensus fails, all 8 ranks mark
             poisoned, skip all ``hipFree`` calls, and raise.
    Phase 3: Only after Phase 1 and Phase 2 succeed on all 8 ranks, free all
             local IPC allocations and exchange local ``hipFree`` errors across
             all 8 ranks. Local frees cannot be rolled back; if Phase 3
             ``all_gather_object`` fails asymmetrically on a degraded transport
             link, the failing rank marks poisoned, warns, and raises while the
             outer worker supervisor (e.g., SGLang / torchrun) must terminate
             and recreate the EP8 worker group.
    """
    live_slabs = [
        s
        for s in slabs
        if s is not None and (s.base.value is not None or bool(s._mapped))
    ]
    if not live_slabs:
        return
    if force_local_abort:
        if on_poisoned is not None:
            on_poisoned()
        for slab in live_slabs:
            slab._abandon_local()
        return

    first = live_slabs[0]
    device = first.device
    group = first.group

    # Refuse single-rank fallback or teardown across a destroyed/recreated
    # ProcessGroup: every live slab must carry an explicit _group_identity
    # matching the exact original 8-rank ProcessGroup before any IPC call.
    expected_identity = (
        group_identity
        if group_identity is not None
        else getattr(first, "_group_identity", None)
    )
    if (
        not isinstance(expected_identity, tuple)
        or len(expected_identity) != 2
        or expected_identity[0] is None
    ):
        expected_identity = None
    else:
        exp_pg, exp_used_default = expected_identity
        for slab in live_slabs:
            slab_ident = getattr(slab, "_group_identity", None)
            if (
                not isinstance(slab_ident, tuple)
                or len(slab_ident) != 2
                or slab_ident[0] is not exp_pg
                or bool(slab_ident[1]) != bool(exp_used_default)
            ):
                expected_identity = None
                break

    dist_active = dist.is_available() and dist.is_initialized()
    group_ok = False
    orig_pg = None
    if dist_active and expected_identity is not None:
        orig_pg, used_default_group = expected_identity
        try:
            if used_default_group:
                cur_pg, _ = _resolve_ep8_group_identity(None)
                if cur_pg is orig_pg:
                    group_ok = dist.get_world_size(orig_pg) == _WORLD
            else:
                group_ok = dist.get_world_size(orig_pg) == _WORLD
        except Exception:
            group_ok = False
    if not group_ok:
        if on_poisoned is not None:
            on_poisoned()
        for slab in live_slabs:
            slab._abandon_local()
        if not dist_active:
            msg = (
                "Cannot close EP8 IPC workspace without an active distributed process "
                "group; aborting IPC free to prevent cross-rank UAF"
            )
        else:
            msg = (
                "Cannot close EP8 IPC workspace: original EP8 ProcessGroup is no "
                "longer active or was replaced; aborting IPC free to prevent "
                "cross-rank UAF"
            )
        warnings.warn(msg, stacklevel=3)
        raise RuntimeError(msg)

    # Pin all three collective phases strictly to the verified original
    # ProcessGroup object (never None) to close any default-group swap window.
    group = orig_pg

    # Phase 1: Device synchronize + 8-rank consensus.
    local_sync_err: str | None = None
    try:
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
    except Exception as exc:
        local_sync_err = repr(exc)

    try:
        peer_phase1 = [None] * _WORLD
        dist.all_gather_object(
            peer_phase1, (bool(poisoned), local_sync_err), group=group
        )
    except Exception as exc:
        if on_poisoned is not None:
            on_poisoned()
        for slab in live_slabs:
            slab._abandon_local()
        warnings.warn(
            "EP8 IPC close Phase 1 consensus failed; skipping hipIpcCloseMemHandle "
            "and hipFree to prevent cross-rank UAF",
            stacklevel=3,
        )
        raise RuntimeError(f"EP8 IPC close Phase 1 consensus failed: {exc!r}") from exc

    if any(p_flag for p_flag, _ in peer_phase1) and on_poisoned is not None:
        on_poisoned()
    sync_failures = [
        (r, err) for r, (_, err) in enumerate(peer_phase1) if err is not None
    ]
    if sync_failures:
        if on_poisoned is not None:
            on_poisoned()
        for slab in live_slabs:
            slab._abandon_local()
        warnings.warn(
            "EP8 IPC close Phase 1 synchronize failed on one or more ranks; "
            "skipping hipIpcCloseMemHandle and hipFree to prevent cross-rank UAF",
            stacklevel=3,
        )
        raise RuntimeError(f"EP8 IPC close Phase 1 synchronize failed: {sync_failures}")

    # Phase 1 device synchronize + 8-rank consensus succeeded: all in-flight
    # kernels referencing non-IPC workspace tensors or views have finished, so
    # callers may safely release Python references before Phase 2 IPC unmap.
    if on_phase1_synced is not None:
        on_phase1_synced()

    # Phase 2: Close all remote IPC mappings across all slabs + 8-rank consensus.
    # Wrap torch.cuda.device(device) itself so context entry/exit failures cannot
    # skip the Phase 2 collective exchange.
    local_close_errs: list[str] = []
    try:
        with torch.cuda.device(device):
            for slab in live_slabs:
                for pointer in slab._mapped:
                    try:
                        _hip_call("hipIpcCloseMemHandle", pointer)
                    except Exception as exc:
                        local_close_errs.append(repr(exc))
                slab._mapped.clear()
                slab.peer_bases.clear()
    except Exception as exc:
        local_close_errs.append(repr(exc))
        for slab in live_slabs:
            slab._mapped.clear()
            slab.peer_bases.clear()

    try:
        peer_close_errs = [None] * _WORLD
        dist.all_gather_object(peer_close_errs, local_close_errs, group=group)
    except Exception as exc:
        if on_poisoned is not None:
            on_poisoned()
        for slab in live_slabs:
            slab._abandon_local()
        warnings.warn(
            "EP8 IPC close Phase 2 consensus failed; skipping hipFree to prevent "
            "cross-rank UAF",
            stacklevel=3,
        )
        raise RuntimeError(f"EP8 IPC close Phase 2 consensus failed: {exc!r}") from exc

    close_failures = [(r, errs) for r, errs in enumerate(peer_close_errs) if errs]
    if close_failures:
        if on_poisoned is not None:
            on_poisoned()
        for slab in live_slabs:
            slab._abandon_local()
        warnings.warn(
            "EP8 IPC close Phase 2 hipIpcCloseMemHandle failed on one or more ranks; "
            "skipping hipFree to prevent cross-rank UAF",
            stacklevel=3,
        )
        raise RuntimeError(
            f"EP8 IPC close Phase 2 remote IPC unmap failed: {close_failures}"
        )

    # Phase 3: All 8 ranks confirmed stopped and unmapped; free local slabs and
    # exchange any local hipFree errors across all 8 ranks so every rank marks
    # poisoned and raises consistently.
    local_free_errs: list[str] = []
    try:
        with torch.cuda.device(device):
            for slab in live_slabs:
                try:
                    slab._free()
                except Exception as exc:
                    local_free_errs.append(repr(exc))
                    slab._abandon_local()
    except Exception as exc:
        local_free_errs.append(repr(exc))
        for slab in live_slabs:
            slab._abandon_local()

    try:
        peer_free_errs = [None] * _WORLD
        dist.all_gather_object(peer_free_errs, local_free_errs, group=group)
    except Exception as exc:
        if on_poisoned is not None:
            on_poisoned()
        warnings.warn(
            "EP8 IPC close Phase 3 consensus failed after local hipFree; "
            "asymmetric transport failure cannot be synchronized on a degraded "
            "process group—the outer worker supervisor must terminate and "
            "recreate the EP8 worker group",
            stacklevel=3,
        )
        raise RuntimeError(
            "EP8 IPC close Phase 3 consensus failed (outer worker supervisor "
            f"must terminate and recreate the EP8 worker group): {exc!r}"
        ) from exc

    free_failures = [(r, errs) for r, errs in enumerate(peer_free_errs) if errs]
    if free_failures:
        if on_poisoned is not None:
            on_poisoned()
        raise RuntimeError(
            f"EP8 IPC close Phase 3 local hipFree failed: {free_failures}"
        )


def _require_tensor(tensor, name, shape, dtype, device):
    dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.shape != shape
        or tensor.dtype not in dtypes
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous {dtype} {shape} on {device}")


def _bucket_geometry(tokens: int):
    route_slots = tokens * _TOP_K
    route_capacity = _WORLD * route_slots
    quant_group = 128 if route_capacity < 13 * _EXPERTS else 384
    block_m = (
        16
        if route_capacity <= 12 * _EXPERTS
        else 32 if route_capacity <= 25 * _EXPERTS else 64
    )
    routed_max_blocks = route_capacity // block_m + _LOCAL_EXPERTS
    sh_blocks = triton.cdiv(tokens, block_m)
    max_blocks = routed_max_blocks + sh_blocks
    padded_rows = max_blocks * block_m
    compact = quant_group == 128 and route_slots <= 256
    ring_slots = (
        max(128, triton.next_power_of_2(routed_max_blocks))
        if (compact and block_m == 16)
        else 128
    )
    ring_rows = (ring_slots + sh_blocks) * block_m
    needs_activation = quant_group == 384
    needs_ratios = not (quant_group == 128 and block_m == 16)
    return (
        route_slots,
        route_capacity,
        quant_group,
        block_m,
        max_blocks,
        padded_rows,
        compact,
        ring_slots,
        ring_rows,
        needs_activation,
        needs_ratios,
    )


def regime_signature(tokens: int, ncta: int = 256):
    route_slots, _, quant_group, block_m, _, _, compact, ring_slots, _, _, _ = (
        _bucket_geometry(tokens)
    )
    mask_words = triton.cdiv(route_slots, 32) if compact else 0
    bitmap_stride = triton.next_power_of_2(max(1, mask_words))
    whole_token = tokens >= ncta
    combine_width = _select_combine_width(
        tokens, ncta, bool(mask_words), block_m, ring_slots
    )
    return (
        bool(mask_words),
        bitmap_stride,
        whole_token,
        block_m,
        quant_group,
        combine_width,
        ring_slots,
    )


class HygonFP8MegaMoELocalScratchPool:
    """Decoupled local scratch pool shared across mutually-exclusive execution phases.

    Each named region is sized to the maximum byte requirement across all token
    buckets in ``1..max_tokens`` and allocated once at a fixed device address
    before Graph capture, so captured HIP Graphs retain valid pointers for their
    lifetime. Only non-IPC local scratch belongs here; IPC slabs and epoch/sync
    state remain per-workspace. Workspaces attached to the same pool must not
    execute concurrently across streams.
    """

    def __init__(self, max_tokens, *, device):
        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or not 1 <= max_tokens <= _MAX_TOKENS
        ):
            raise ValueError(f"FP8 MegaMoE supports 1..{_MAX_TOKENS} rows per rank")
        self.device = torch.device(device)
        self.max_tokens = int(max_tokens)
        probe_buckets = sorted(
            {
                1,
                min(self.max_tokens, 42),
                min(self.max_tokens, 96),
                min(self.max_tokens, 103),
                min(self.max_tokens, 200),
                self.max_tokens,
            }
        )
        max_ring_rows = 0
        max_padded_rows = 0
        max_a2_scale_bytes = 0
        max_act_bytes = 0
        max_ratios_bytes = 0
        max_wpp_bytes = 0
        for bucket in probe_buckets:
            (
                _,
                _,
                quant_group,
                _,
                _,
                padded_rows,
                _,
                _,
                ring_rows,
                needs_activation,
                needs_ratios,
            ) = _bucket_geometry(bucket)
            max_ring_rows = max(max_ring_rows, ring_rows)
            max_padded_rows = max(max_padded_rows, padded_rows)
            groups = _INTERMEDIATE // quant_group
            max_a2_scale_bytes = max(max_a2_scale_bytes, padded_rows * groups * 4)
            if needs_activation:
                max_act_bytes = max(max_act_bytes, ring_rows * _INTERMEDIATE * 2)
                max_wpp_bytes = max(
                    max_wpp_bytes, ring_rows * (_INTERMEDIATE // 128) * 4
                )
            if needs_ratios:
                max_ratios_bytes = max(max_ratios_bytes, padded_rows * groups * 4)

        route_capacity = _WORLD * self.max_tokens * _TOP_K
        specs = {
            "output": self.max_tokens * _HIDDEN * 2,
            "routes": _LOCAL_EXPERTS * route_capacity * 4,
            "ring_a1": max_ring_rows * _HIDDEN,
            "ring_a1_scale": max_ring_rows * 4,
            "activation": max_act_bytes,
            "a2": max_padded_rows * _INTERMEDIATE,
            "a2_scale": max_a2_scale_bytes,
            "activation_peaks": max_ratios_bytes,
            "w1_piece_peaks": max_wpp_bytes,
        }
        offsets = {}
        total = 0
        for name, nbytes in specs.items():
            total = triton.cdiv(total, 256) * 256
            offsets[name] = (total, nbytes)
            total += nbytes
        self._raw = torch.zeros(total, dtype=torch.uint8, device=self.device)
        self._offsets = offsets
        self.total_bytes = total

    def view(self, name, shape, dtype, device):
        if torch.device(device) != self.device:
            raise ValueError("Shared scratch pool device mismatch")
        offset, capacity = self._offsets[name]
        needed = prod(shape) * dtype.itemsize
        if needed > capacity:
            raise ValueError(
                f"Shared scratch region {name!r} needs {needed} bytes, pool has {capacity}"
            )
        return self._raw[offset : offset + needed].view(dtype).view(shape)


@dataclass
class HygonFP8MegaMoEWeights:
    """Immutable prepared FP8 expert weights with single zero-pitch MM16 W1 and 11-D MM16 W2."""

    _storage: tuple
    _shared_base: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise FrozenInstanceError("HygonFP8MegaMoEWeights is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise FrozenInstanceError("HygonFP8MegaMoEWeights is immutable")

    @property
    def has_shared(self) -> bool:
        return self._shared_base is not None


def _pack_w2_mm16(w2):
    experts, hidden, intermediate = w2.shape
    panels = w2.view(torch.uint8).reshape(
        experts, hidden // 128, 2, 4, 16, intermediate // 128, 2, 2, 2, 2, 8
    )
    return panels.permute(0, 1, 5, 2, 6, 3, 7, 8, 4, 9, 10).contiguous().view(w2.dtype)


class _PersistentSyncState:
    """Cross-rank flags and per-token arrival counters for lock-free EP8 execution.

    All ranks must construct and close the state collectively in the same order.
    """

    def __init__(self, ncta, *, tokens=_MAX_TOKENS, group=None, device=None):
        if not dist.is_initialized():
            raise RuntimeError("distributed group must be initialized")
        world = dist.get_world_size(group)
        if world != _WORLD:
            raise ValueError("FP8 MegaMoE requires EP8")
        local_error = None
        if isinstance(ncta, bool) or not isinstance(ncta, int) or ncta < 1:
            local_error = "ncta must be a positive integer"
        current = torch.device("cuda", torch.cuda.current_device())
        device = current if device is None else torch.device(device)
        if device != current:
            local_error = "device must be the current accelerator"
        proposals = [None] * world
        dist.all_gather_object(proposals, (ncta, local_error), group=group)
        if any(error is not None for _, error in proposals):
            raise ValueError(f"synchronization state validation failed: {proposals}")
        if any(value != ncta for value, _ in proposals):
            raise ValueError(f"all ranks must request the same ncta: {proposals}")
        self.world = world
        self.ncta = ncta
        self.device = device
        token_arrived_offset = 256
        token_arrived_bytes = 2 * int(tokens) * torch.int32.itemsize
        slab_bytes = triton.cdiv(token_arrived_offset + token_arrived_bytes, 256) * 256
        self._slab = _HipIpcSlab(slab_bytes, device, group)
        allocation_error = None
        try:
            self.flags = self._slab.view(0, (world,), torch.int32)
            self.flag_peers = self._slab.pointers(0)
            self.token_arrived = self._slab.view(
                token_arrived_offset, (2, int(tokens)), torch.int32
            )
            self.token_arrived_peers = self._slab.pointers(token_arrived_offset)
            self.released = torch.zeros(4, dtype=torch.int32, device=device)
            self.rank_released = torch.zeros(1, dtype=torch.int32, device=device)
        except Exception as exc:
            allocation_error = str(exc)
        errors = [None] * world
        dist.all_gather_object(errors, allocation_error, group=group)
        if any(error is not None for error in errors):
            self._slab.close()
            self._slab = None
            raise RuntimeError(f"persistent state allocation failed: {errors}")

    def _non_ipc_refs(self) -> tuple[Any, ...]:
        return (
            self.flags,
            self.flag_peers,
            self.token_arrived,
            self.token_arrived_peers,
            self.released,
            self.rank_released,
        )

    def _clear_views(self):
        self._slab = None
        self.flags = self.flag_peers = None
        self.token_arrived = self.token_arrived_peers = None
        self.released = self.rank_released = None

    def close(self, *, force_local_abort: bool = False):
        slab = self._slab
        if slab is None or (slab.base.value is None and not bool(slab._mapped)):
            if force_local_abort:
                self._abandoned_device_refs = _retain_abandoned_device_refs(
                    self._non_ipc_refs()
                )
            self._clear_views()
            return
        cleared = False

        def _on_phase1_synced():
            nonlocal cleared
            self._clear_views()
            cleared = True

        try:
            _close_ipc_slabs_collectively(
                [slab],
                force_local_abort=force_local_abort,
                on_phase1_synced=_on_phase1_synced,
            )
        finally:
            if not cleared:
                self._abandoned_device_refs = _retain_abandoned_device_refs(
                    self._non_ipc_refs()
                )
                self._clear_views()


@contextmanager
def _disable_hcu_buffer_ops():
    """Disable AMDGCN buffer-ops lowering only for this operator's compilation.

    With ``knobs.hcu.use_buffer_ops=True`` (the default), FlagTree's HCU
    buffer-ops pass emits invalid ``@llvm.amdgcn.make.buffer.rsrc.p8.p1``
    intrinsics for the persistent MegaMoE kernel, aborting ``clang-18`` IR
    verification ("Intrinsic has incorrect argument type! -> Broken module
    found"). Scoping the knob locally avoids requiring ``AMDGCN_USE_BUFFER_OPS=0``
    in inference environments and leaves other operators unaffected.
    """
    from triton import knobs

    hcu_knobs = getattr(knobs, "hcu", None)
    if hcu_knobs is None or not hasattr(hcu_knobs, "use_buffer_ops"):
        yield
        return
    with hcu_knobs.scope():
        hcu_knobs.use_buffer_ops = False
        yield


@contextmanager
def _enable_hcu_buffer_ops():
    """Enable AMDGCN buffer-ops lowering locally for prep kernels.

    The prep kernels only access strictly non-negative, within-2GB local
    offsets (peer pointers are loaded via int_to_ptr and stay global), so
    hardware bounds-checked buffer_load/buffer_store lowers VGPR pressure
    and cuts instruction count by ~10% with 0 spills on gfx938.
    """
    from triton import knobs

    hcu_knobs = getattr(knobs, "hcu", None)
    if hcu_knobs is None or not hasattr(hcu_knobs, "use_buffer_ops"):
        yield
        return
    with hcu_knobs.scope():
        hcu_knobs.use_buffer_ops = True
        yield


_WARNED_NO_CPP_OPS = False


def _load_host_launcher():
    """Return the optional prebuilt ``flaggems_vllm._cpp_ops`` HCU extension."""
    global _WARNED_NO_CPP_OPS
    ext = _host.extension()
    if ext is None and not _WARNED_NO_CPP_OPS:
        _WARNED_NO_CPP_OPS = True
        reason = _host.last_load_error() or "unknown error"
        warnings.warn(
            f"MegaMoE C++ extension flaggems_vllm._cpp_ops unavailable ({reason}); "
            "using Triton launcher",
            stacklevel=2,
        )
    return ext


load_host_launcher = _load_host_launcher


def _host_plan(kernel, entry, dynamic, slot_names=None):
    """Bind ordinary HCU launches with scalar and pointer arguments.

    Returns ``None`` on unsupported metadata (such as FlagPrism debug hooks).
    When ``slot_names`` is provided, returns ``(bytes, {name: word_index})``
    for runtime dynamic-T scalar patching in ``MegaMoEHostPlan``.
    """
    import struct

    fast = entry.fast
    md = kernel.metadata
    if (
        fast is None
        or type(kernel.run).__module__ != "triton.backends.hcu.driver"
        or md.warp_size != 64
        or md.num_ctas != 1
        or md.launch_cooperative_grid
        or getattr(md, "global_scratch_size", 0)
        or md.profile_scratch_size
        or getattr(md, "tensordesc_meta", None)
        or getattr(md, "debug_enabled", False)
        or getattr(md, "debug_launch_hidden_arg", False)
    ):
        return None
    sig_items = tuple(kernel.src.signature.items())
    if len(sig_items) != dynamic + len(entry.fixed_args) or not all(
        ty.startswith("*") for _, ty in sig_items[:dynamic]
    ):
        return None
    words = [
        fast.function,
        fast.grid_x,
        fast.grid_y,
        fast.grid_z,
        md.num_warps * md.warp_size,
        md.shared,
    ] + [0] * dynamic
    slots = {} if slot_names is not None else None
    wanted = set(slot_names) if slot_names is not None else ()
    for (name, ty), value in zip(sig_items[dynamic:], entry.fixed_args):
        if ty == "constexpr":
            continue
        if ty.startswith("*") and isinstance(value, torch.Tensor):
            if slots is not None and name in wanted:
                slots[name] = len(words)
            words.append(value.data_ptr())
        elif ty in ("i32", "i64", "u32", "u64") and type(value) is int and value >= 0:
            if (ty == "i32" and value >= 2**31) or (ty == "u32" and value >= 2**32):
                return None
            if slots is not None and name in wanted:
                slots[name] = len(words)
            words.append(value)
        else:
            return None
    if slots is not None and len(slots) != len(wanted):
        return None
    # HCU launcher ABI appends global and profile scratch pointers, both null here.
    words.extend((0, 0))
    if len(words) > 96 or not all(type(v) is int and 0 <= v < 2**64 for v in words):
        return None
    packed = struct.pack(f"<{len(words)}Q", *words)
    return (packed, slots) if slots is not None else packed


def _build_valid_rows_mask(cap_tokens: int, ncta: int, regime_sig) -> bytes:
    """Pack a 1024-bit mask where bit (r - 1) is set iff r fits regime_sig."""
    import struct

    words = [0] * 16
    for r in range(1, min(cap_tokens, _MAX_TOKENS) + 1):
        if regime_signature(r, ncta) == regime_sig:
            bit = r - 1
            words[bit >> 6] |= 1 << (bit & 63)
    return struct.pack("<16Q", *words)


class _LauncherCache(dict):
    """4-tuple launcher cache accepting legacy 3-tuple routed-only lookups.

    ``origin/main`` keyed ``_persistent_launchers`` by 3-tuple
    ``(ids_dtype, has_placement, output_scale)``. Normalizing 3-tuple queries
    to ``has_shared=False`` keeps legacy serving adapters from falsely missing
    and re-triggering collective ``warmup()`` on every eager Prefill layer.
    """

    def __init__(self, mapping=(), **kwargs):
        super().__init__()
        if mapping:
            items = mapping.items() if hasattr(mapping, "items") else mapping
            for k, v in items:
                super().__setitem__(self._normalize(k), v)
        for k, v in kwargs.items():
            super().__setitem__(self._normalize(k), v)

    @staticmethod
    def _normalize(key):
        if isinstance(key, tuple) and len(key) == 3:
            return (key[0], bool(key[1]), float(key[2]), False)
        return key

    def __setitem__(self, key, value):
        super().__setitem__(self._normalize(key), value)

    def __contains__(self, key):
        return super().__contains__(self._normalize(key))

    def __getitem__(self, key):
        return super().__getitem__(self._normalize(key))

    def get(self, key, default=None):
        return super().get(self._normalize(key), default)


class HygonFP8MegaMoEWorkspace:
    """Lock-free single-kernel persistent FP8 workspace for one EP8 token bucket on gfx938.

    Uses ordinary HIP launches with dynamic CTA role claiming, per-token
    arrival-driven combine, and GC-MoE even/odd parity double buffering, so the
    same workspace supports both eager execution and HIP Graph capture/replay
    without cooperative launch or multi-stream serialization glue.

    All ranks must construct, warm up, call, and close workspaces in the same
    order. Warm up outside Graph capture and keep the workspace and weights
    alive until all captured graphs are destroyed. The returned BF16 tensor
    aliases reusable workspace output storage.

    Stream-concurrency contract: execution is safe alongside unrelated GPU
    streams (e.g., shared-expert GEMM or HiCache transfers), but a single
    workspace instance is non-reentrant across concurrent streams and must not
    have overlapping launches; workspaces sharing one
    ``HygonFP8MegaMoELocalScratchPool`` must likewise execute mutually
    exclusively.

    Failure-poisoning contract: if any rank fails after kernel submission
    begins (``prep`` or ``main``), that workspace is permanently marked
    poisoned because the EP8 epoch may have diverged. All 8 ranks must
    collectively close/destroy and recreate the EP8 workspace group before
    resuming execution.
    """

    _prepared_weights_class = HygonFP8MegaMoEWeights
    _prepared_w1_k = 128
    _in_place_packed_attr = "_megamoe_fp8_in_place_packed"

    def __init__(
        self,
        tokens,
        *,
        group=None,
        device=None,
        ncta=None,
        local_scratch_pool=None,
    ):
        # Pre-group uncommunicable preconditions fail locally before collectives.
        if not dist.is_available() or not dist.is_initialized():
            raise NotImplementedError(
                "FP8 MegaMoE requires an initialized EP8 process group"
            )
        world = dist.get_world_size(group)
        if world != _WORLD:
            raise NotImplementedError(
                f"FP8 MegaMoE requires a local EP8 process group (got world_size={world})"
            )
        rank = dist.get_rank(group)
        if not (0 <= rank < _WORLD):
            raise ValueError(
                f"FP8 MegaMoE requires 0 <= rank < {_WORLD} (got rank={rank})"
            )
        self._group_identity = _resolve_ep8_group_identity(group)

        # Post-group local validation is aggregated collectively across all 8 ranks
        # so a single failing rank never strands healthy peers at the first collective.
        local_err: tuple[str, str] | None = None
        expected_ctas = 256
        resolved_ncta = expected_ctas if ncta is None else ncta
        resolved_device = None
        if (
            not isinstance(tokens, int)
            or isinstance(tokens, bool)
            or not 1 <= tokens <= _MAX_TOKENS
        ):
            local_err = (
                "ValueError",
                f"FP8 MegaMoE supports 1..{_MAX_TOKENS} rows per rank",
            )
        elif (
            isinstance(resolved_ncta, bool)
            or not isinstance(resolved_ncta, int)
            or resolved_ncta < 1
        ):
            local_err = ("ValueError", "ncta must be a positive integer")
        elif not torch.version.hip or not torch.cuda.is_available():
            local_err = ("NotImplementedError", "FP8 MegaMoE requires BW1101 gfx938")
        else:
            try:
                current = torch.device("cuda", torch.cuda.current_device())
                if device is None or device == "cuda" or device == torch.device("cuda"):
                    resolved_device = current
                elif isinstance(device, int):
                    resolved_device = torch.device("cuda", device)
                else:
                    resolved_device = torch.device(device)
                if (
                    resolved_device != current
                    or torch.cuda.get_device_properties(
                        resolved_device
                    ).gcnArchName.split(":")[0]
                    != "gfx938"
                ):
                    local_err = (
                        "NotImplementedError",
                        "FP8 MegaMoE requires the current device to be gfx938",
                    )
            except Exception as exc:
                local_err = (type(exc).__name__, str(exc))

        local_geom = None
        geom_tuple = None
        if local_err is None:
            geom_tuple = _bucket_geometry(tokens)
            route_slots_i, _, _, block_m_i, _, _, compact_i, _, _, _, _ = geom_tuple
            mask_words_init = triton.cdiv(route_slots_i, 32) if compact_i else 0
            bitmap_stride_init = triton.next_power_of_2(max(1, mask_words_init))
            local_geom = (
                _IPC_LAYOUT_VERSION,
                tokens,
                bool(compact_i),
                block_m_i,
                bitmap_stride_init,
                resolved_ncta,
            )

        peer_states = [None] * _WORLD
        dist.all_gather_object(peer_states, (local_err, local_geom), group=group)
        peer_errs = [err for err, _ in peer_states if err is not None]
        if peer_errs:
            if local_err is not None:
                err_cls_name, err_msg = local_err
                if err_cls_name == "ValueError":
                    raise ValueError(err_msg)
                if err_cls_name == "NotImplementedError":
                    raise NotImplementedError(err_msg)
                raise RuntimeError(f"{err_cls_name}: {err_msg}")
            raise RuntimeError(
                f"EP8 workspace initialization failed on peer rank(s): {peer_errs}"
            )
        peer_geoms = [geom for _, geom in peer_states]
        if any(geom != local_geom for geom in peer_geoms):
            raise ValueError(
                "all EP8 ranks must construct HygonFP8MegaMoEWorkspace with "
                "identical geometry (ipc_layout_version, cap_tokens, compact, "
                f"block_m, bitmap_stride, ncta): {peer_geoms}"
            )

        device = resolved_device
        ncta = resolved_ncta
        self.tokens = tokens
        self.device = device
        self._device_index = device.index
        self._device_is_gfx938 = _is_gfx938(device)
        self._hidden_shape = (tokens, _HIDDEN)
        self._route_shape = (tokens, _TOP_K)
        self.rank = rank
        self._local_scratch_pool = local_scratch_pool
        self._slab = None
        self._persistent_sync = None
        self._route_slab = None
        self._persistent_launchers = _LauncherCache()
        self._dynamic_launchers = {}
        self._warmed_tle_requests: dict[tuple, bool] = {}
        self._poisoned = False
        self._host_launcher = None
        self._host_plans = {}
        self._failed_host_plan_keys: set[tuple] = set()
        self._fast_host_plan = None
        self._fast_host_plan_tle: bool | None = None
        self._valid_rows_mask_bytes = None
        self._triton_launches = 0
        self._prewarm_weights_ok = 0
        self._prewarm_weights_failed = 0
        self.last_prewarm_error: str | None = None
        self._regime_sig = regime_signature(tokens, ncta or 256)

        (
            route_slots,
            route_capacity,
            quant_group,
            block_m,
            max_blocks,
            padded_rows,
            compact,
            ring_slots,
            ring_rows,
            needs_activation,
            needs_ratios,
        ) = geom_tuple
        self._quant_group = quant_group
        self._block_m = block_m
        self._ring_slots = ring_slots

        i32, f32, bf16, fp8 = (
            torch.int32,
            torch.float32,
            torch.bfloat16,
            torch.float8_e4m3fn,
        )

        def alloc_local(name, shape, dtype, *, zero=False):
            if local_scratch_pool is not None:
                return local_scratch_pool.view(name, shape, dtype, device)
            if zero:
                return torch.zeros(shape, dtype=dtype, device=device)
            return torch.empty(shape, dtype=dtype, device=device)

        # Allocate base HIP IPC slab for quantized input, scales, active route IDs,
        # route weights, and remote BF16 W2 partial outputs.
        definitions = (
            ((tokens, _HIDDEN), fp8),
            ((tokens,), f32),
            ((tokens, _TOP_K), i32),
            ((tokens, _TOP_K), f32),
            ((tokens * (_TOP_K + 1), _HIDDEN), bf16),
        )
        offsets = []
        size = 0
        for shape, dtype in definitions:
            size = triton.cdiv(size, 256) * 256
            offsets.append(size)
            size += prod(shape) * dtype.itemsize

        slab = _HipIpcSlab(size, device, group)
        view_error = None
        try:
            remapped_ids = torch.empty(
                (tokens, _TOP_K), dtype=torch.int64, device=device
            )
            quantized, scales, ids, mixing, partials = (
                slab.view(offset, shape, dtype)
                for offset, (shape, dtype) in zip(offsets, definitions)
            )
            qa_peers = slab.pointers(offsets[0])
            scale_peers = slab.pointers(offsets[1])
            partial_peers = slab.pointers(offsets[4])
        except Exception as exc:
            view_error = f"{type(exc).__name__}: {exc}"
        view_errors = [None] * _WORLD
        dist.all_gather_object(view_errors, view_error, group=group)
        if any(err is not None for err in view_errors):
            slab.close()
            raise RuntimeError(f"HIP IPC slab view setup failed: {view_errors}")
        self._slab = slab
        self._staging = (quantized, scales, remapped_ids, ids, mixing)
        self._peers = (qa_peers, scale_peers, partial_peers)
        self._partials = partials

        error = None
        try:
            self._epoch = torch.zeros(1, dtype=i32, device=device)
            self.sync_status = torch.zeros_like(self._epoch)
            self._output = alloc_local("output", (tokens, _HIDDEN), bf16)
            self._output_orig = self._output
            self._output_data_ptr = int(self._output.data_ptr())
            self._counts = torch.empty((_LOCAL_EXPERTS,), dtype=i32, device=device)
            self._ends = torch.empty((_LOCAL_EXPERTS,), dtype=i32, device=device)
            self._tickets = torch.zeros((8,), dtype=i32, device=device)
            self._routes = alloc_local("routes", (_LOCAL_EXPERTS, route_capacity), i32)
            self._a1 = alloc_local("ring_a1", (ring_rows, _HIDDEN), fp8)
            self._a1_scale = alloc_local("ring_a1_scale", (ring_rows,), f32)
            self._a2 = alloc_local("a2", (padded_rows, _INTERMEDIATE), fp8, zero=True)
            groups = _INTERMEDIATE // self._quant_group
            self._a2_scale = alloc_local(
                "a2_scale", (padded_rows, groups), f32, zero=True
            )
            # Only Dense (GROUP == 384) stages ring-indexed BF16 activations and
            # piece peaks across W1 panels; Sparse (GROUP == 128) fuses W1 + qA2
            # entirely in registers and needs no activation scratch.
            if needs_activation:
                self._activation = alloc_local(
                    "activation", (ring_rows, _INTERMEDIATE), bf16, zero=True
                )
                self._w1_piece_peaks = alloc_local(
                    "w1_piece_peaks", (ring_rows, _INTERMEDIATE // 128), f32
                )
            else:
                self._activation = torch.zeros(16, dtype=bf16, device=device)
                self._w1_piece_peaks = torch.zeros(16, dtype=f32, device=device)
            # Only M > 16 or Dense precomputes scale-ratio tables; compact Decode
            # (M == 16, GROUP == 128) computes ratios directly from a2_scale in W2.
            if needs_ratios:
                self._activation_peaks = alloc_local(
                    "activation_peaks", (padded_rows, groups), f32, zero=True
                )
            else:
                self._activation_peaks = torch.zeros(16, dtype=f32, device=device)

            self._ring_ready = torch.zeros(ring_slots, dtype=i32, device=device)
            self._ring_retired = torch.zeros_like(self._ring_ready)
            self._block_input_ready = torch.zeros(max_blocks, dtype=i32, device=device)
            self._block_q2_ready = torch.zeros_like(self._block_input_ready)
            # Per-workspace synchronization bitmasks remain tiny and never live in
            # the shared scratch pool so Decode epoch stamps and Prefill masks never collide.
            self._w1_piece_mask = torch.zeros(
                (max_blocks, groups), dtype=i32, device=device
            )
            self._w1_mask = torch.empty_like(self._block_input_ready)
            self._w2_block_done = torch.zeros_like(self._block_input_ready)
            self._block_retired = torch.zeros_like(self._block_input_ready)
            self._received = torch.empty(
                (_LOCAL_EXPERTS, _WORLD), dtype=i32, device=device
            )
        except Exception as exc:
            error = str(exc)
        errors = [None] * _WORLD
        dist.all_gather_object(errors, error, group=group)
        if any(error is not None for error in errors):
            self.close()
            raise RuntimeError(f"persistent scratch initialization failed: {errors}")

        try:
            self._persistent_sync = _PersistentSyncState(
                ncta, tokens=tokens, group=group, device=self.device
            )
            if self._persistent_sync.ncta != expected_ctas:
                raise ValueError(
                    f"FP8 MegaMoE requires a {expected_ctas} CTA grid for tokens={tokens}"
                )
            mask_words = triton.cdiv(route_slots, 32) if compact else 0
            inbox_shape = (
                (16,) if mask_words else (2, _LOCAL_EXPERTS, _WORLD, route_slots)
            )
            inbox_offset = (
                triton.cdiv(2 * _EXPERTS * (1 + mask_words) * torch.int32.itemsize, 256)
                * 256
            )
            self._mask_words = mask_words
            self._route_slab = _HipIpcSlab(
                inbox_offset + prod(inbox_shape) * torch.int32.itemsize,
                self.device,
                group,
            )
            error = None
            try:
                self._send_counts = self._route_slab.view(0, (2, _EXPERTS), torch.int32)
                self._count_peers = self._route_slab.pointers(0)
                self._send_counts.zero_()
                self._route_bits = (
                    self._route_slab.view(
                        2 * _EXPERTS * torch.int32.itemsize,
                        (2, _EXPERTS, mask_words),
                        torch.int32,
                    )
                    if mask_words
                    else None
                )
                if self._mask_words:
                    prep_grid = tokens + triton.cdiv(_EXPERTS, 16) * self._mask_words
                else:
                    prep_grid = tokens + triton.cdiv(route_slots, 256)
                self._prep_completion = torch.zeros(
                    1 + triton.cdiv(prep_grid, 16),
                    dtype=torch.int32,
                    device=self.device,
                )
                self._route_inbox = self._route_slab.view(
                    inbox_offset, inbox_shape, torch.int32
                )
                self._inbox_peers = self._route_slab.pointers(inbox_offset)
            except Exception as exc:
                error = str(exc)
            errors = [None] * _WORLD
            dist.all_gather_object(errors, error, group=group)
            if any(error is not None for error in errors):
                raise RuntimeError(f"route IPC view creation failed: {errors}")
        except Exception:
            self.close()
            raise

    def _validate_raw_weights(self, w1, w1_scale, w2, w2_scale):
        fp8 = torch.float8_e4m3fn
        _require_tensor(
            w1, "w1", (_LOCAL_EXPERTS, 2 * _INTERMEDIATE, _HIDDEN), fp8, self.device
        )
        _require_tensor(
            w2, "w2", (_LOCAL_EXPERTS, _HIDDEN, _INTERMEDIATE), fp8, self.device
        )
        _require_tensor(
            w1_scale,
            "w1_scale",
            (_LOCAL_EXPERTS, 2 * _INTERMEDIATE),
            torch.float32,
            self.device,
        )
        _require_tensor(
            w2_scale, "w2_scale", (_LOCAL_EXPERTS, _HIDDEN), torch.float32, self.device
        )

    def prepare_weights(self, w1, w1_scale, w2, w2_scale):
        """Pack FP8 weights into one universal zero-pitch MM16 W1 + 11-D MM16 W2 layout.

        The returned HygonFP8MegaMoEWeights stores a single physical copy of W1
        and W2 (zero duplicate W2 storage) and can be shared across every token
        bucket ``1..1024`` on the same device.
        """
        if self._slab is None or (
            getattr(getattr(self, "device", None), "type", None) == "cuda"
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError(
                "prepare_weights requires an open workspace outside capture"
            )
        if _is_packed_in_place(w1, self._in_place_packed_attr) or _is_packed_in_place(
            w2, self._in_place_packed_attr
        ):
            raise RuntimeError(
                "weights were already packed in place and cannot be repacked"
            )
        self._validate_raw_weights(w1, w1_scale, w2, w2_scale)
        e, output_channels, hidden = w1.shape
        k, n = self._prepared_w1_k, 128
        assert k == n == 128
        # Interleaved 16x16x32 dot fragment order with kWidth=16 and zero panel pitch.
        fragments = w1.view(torch.uint8).reshape(
            e, 2, output_channels // (2 * n), 2, 4, 16, hidden // k, 2, 2, 2, 2, 8
        )
        packed_w1 = (
            fragments.permute(0, 2, 6, 1, 3, 7, 4, 8, 9, 5, 10, 11)
            .contiguous()
            .view(w1.dtype)
        )
        packed_w2 = _pack_w2_mm16(w2)
        return self._prepared_weights_class((packed_w1, w1_scale, packed_w2, w2_scale))

    def prepare_weights_with_shared(
        self,
        w1,
        w1_scale,
        w2,
        w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
    ):
        """Pack 48 routed experts plus 1 shared expert into zero-concat storage."""
        if self._slab is None or (
            getattr(getattr(self, "device", None), "type", None) == "cuda"
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError(
                "prepare_weights_with_shared requires an open workspace outside capture"
            )
        routed = self.prepare_weights(w1, w1_scale, w2, w2_scale)
        return self.append_shared_expert_to_packed_weights(
            routed, shared_w1, shared_w1_scale, shared_w2, shared_w2_scale
        )

    def append_shared_expert_to_packed_weights(
        self,
        packed_routed,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
    ):
        """Attach 1 packed FP8 shared expert (~33.8 MiB) without copying routed weights."""
        if self._slab is None or (
            getattr(getattr(self, "device", None), "type", None) == "cuda"
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError(
                "append_shared_expert_to_packed_weights requires an open "
                "workspace outside capture"
            )
        if not isinstance(packed_routed, self._prepared_weights_class):
            raise TypeError("packed_routed must be prepared by this workspace")
        pw1, ps1, pw2, ps2 = packed_routed._storage
        if any(t.device != self.device for t in packed_routed._storage):
            raise ValueError(f"packed_routed tensors must all reside on {self.device}")
        if pw1.ndim != 12 or pw1.shape[0] != _LOCAL_EXPERTS:
            raise ValueError("packed_routed must hold 48 packed routed experts")
        if pw2.ndim != 11 or pw2.shape[0] != _LOCAL_EXPERTS:
            raise ValueError("packed_routed W2 must hold 48 packed routed experts")
        fp8 = torch.float8_e4m3fn
        expected_sh = (
            ("shared_w1", shared_w1, (2 * _INTERMEDIATE, _HIDDEN), fp8),
            ("shared_w1_scale", shared_w1_scale, (2 * _INTERMEDIATE,), torch.float32),
            ("shared_w2", shared_w2, (_HIDDEN, _INTERMEDIATE), fp8),
            ("shared_w2_scale", shared_w2_scale, (_HIDDEN,), torch.float32),
        )
        for name, tensor, shape, dtype in expected_sh:
            if (
                not isinstance(tensor, torch.Tensor)
                or tuple(tensor.shape) != shape
                or tensor.dtype != dtype
                or not tensor.is_contiguous()
                or tensor.device != self.device
            ):
                raise ValueError(
                    f"{name} must be contiguous {dtype} {shape} on {self.device}"
                )
        n, k = 128, 128
        shared_base = torch.empty(
            _SHARED_BASE_BYTES, dtype=torch.uint8, device=self.device
        )
        sh_frag = shared_w1.view(torch.uint8).reshape(
            2, (2 * _INTERMEDIATE) // (2 * n), 2, 4, 16, _HIDDEN // k, 2, 2, 2, 2, 8
        )
        shared_base[:_SHARED_W1_BYTES].view(
            (2 * _INTERMEDIATE) // (2 * n), _HIDDEN // k, 2, 2, 2, 4, 2, 2, 16, 2, 8
        ).copy_(sh_frag.permute(1, 5, 0, 2, 6, 3, 7, 8, 4, 9, 10))
        sh_w2_frag = shared_w2.view(torch.uint8).reshape(
            _HIDDEN // n, 2, 4, 16, _INTERMEDIATE // k, 2, 2, 2, 2, 8
        )
        shared_base[_SHARED_W2_OFF:_SHARED_S1_OFF].view(
            _HIDDEN // n, _INTERMEDIATE // k, 2, 2, 4, 2, 2, 16, 2, 8
        ).copy_(sh_w2_frag.permute(0, 4, 1, 5, 2, 6, 7, 3, 8, 9))
        shared_base[_SHARED_S1_OFF:_SHARED_S2_OFF].view(torch.float32).copy_(
            shared_w1_scale
        )
        shared_base[_SHARED_S2_OFF:_SHARED_BASE_BYTES].view(torch.float32).copy_(
            shared_w2_scale
        )
        return self._prepared_weights_class(
            (pw1, ps1, pw2, ps2), _shared_base=shared_base
        )

    def prepare_weights_in_place(self, w1, w1_scale, w2, w2_scale, *, scratch=None):
        """Permute FP8 weights in-place one expert at a time using bounded temporary storage.

        Peak temporary allocation is a single expert of W1 (~22.5 MiB) reused across
        all 48 local experts and all layers, avoiding the ~1.58 GiB full-layer spike.
        Produces the exact same single zero-pitch MM16 W1 + 11-D MM16 W2 layout as
        ``prepare_weights`` and can be shared across every token bucket ``1..1024``.

        Rejects tensors that were already packed in place: applying the permutation
        twice silently corrupts the weights and every subsequent output.
        """
        if self._slab is None or (
            getattr(getattr(self, "device", None), "type", None) == "cuda"
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError(
                "prepare_weights_in_place requires an open workspace outside capture"
            )
        if _is_packed_in_place(w1, self._in_place_packed_attr) or _is_packed_in_place(
            w2, self._in_place_packed_attr
        ):
            raise RuntimeError(
                "weights were already packed in place; prepare_weights_in_place "
                "must be called only once per weight tensor"
            )
        self._validate_raw_weights(w1, w1_scale, w2, w2_scale)
        if (
            _storages_overlap(w1, w2)
            or _storages_overlap(w1, w1_scale)
            or _storages_overlap(w1, w2_scale)
            or _storages_overlap(w2, w1_scale)
            or _storages_overlap(w2, w2_scale)
        ):
            raise ValueError(
                "in-place weight tensors (w1, w2, w1_scale, w2_scale) must not alias each other"
            )
        e, output_channels, hidden = w1.shape
        k, n = self._prepared_w1_k, 128
        assert k == n == 128
        w1_expert_bytes = output_channels * hidden
        w2_expert_bytes = w2.shape[1] * w2.shape[2]
        need_bytes = max(w1_expert_bytes, w2_expert_bytes)
        if scratch is not None:
            if (
                not isinstance(scratch, torch.Tensor)
                or scratch.dtype != torch.uint8
                or scratch.ndim != 1
                or not scratch.is_contiguous()
                or scratch.device != w1.device
                or scratch.numel() < need_bytes
            ):
                raise ValueError(
                    f"scratch must be a contiguous 1-D uint8 tensor on {w1.device} "
                    f"with at least {need_bytes} bytes"
                )
            scratch_used = scratch[:need_bytes]
            if any(
                _storages_overlap(scratch_used, t) for t in (w1, w1_scale, w2, w2_scale)
            ):
                raise ValueError(
                    "scratch buffer must not alias w1, w1_scale, w2, or w2_scale storage"
                )
        else:
            scratch = torch.empty(need_bytes, dtype=torch.uint8, device=w1.device)

        w1_u8 = w1.view(torch.uint8)
        w1_buf = scratch[:w1_expert_bytes]
        w1_shape = (
            output_channels // (2 * n),
            hidden // k,
            2,
            2,
            2,
            4,
            2,
            2,
            16,
            2,
            8,
        )
        dst_w1_view = w1_buf.view(w1_shape)
        for ex in range(e):
            frag = w1_u8[ex].reshape(
                2, output_channels // (2 * n), 2, 4, 16, hidden // k, 2, 2, 2, 2, 8
            )
            dst_w1_view.copy_(frag.permute(1, 5, 0, 2, 6, 3, 7, 8, 4, 9, 10))
            w1_u8[ex].view(-1).copy_(w1_buf)
        packed_w1 = w1.view((e,) + w1_shape)

        w2_u8 = w2.view(torch.uint8)
        w2_buf = scratch[:w2_expert_bytes]
        h, inter = w2.shape[1], w2.shape[2]
        w2_shape = (h // 128, inter // 128, 2, 2, 4, 2, 2, 16, 2, 8)
        dst_w2_view = w2_buf.view(w2_shape)
        for ex in range(e):
            panels = w2_u8[ex].reshape(h // 128, 2, 4, 16, inter // 128, 2, 2, 2, 2, 8)
            dst_w2_view.copy_(panels.permute(0, 4, 1, 5, 2, 6, 7, 3, 8, 9))
            w2_u8[ex].view(-1).copy_(w2_buf)
        packed_w2 = w2.view((e,) + w2_shape)

        setattr(w1, self._in_place_packed_attr, True)
        setattr(w2, self._in_place_packed_attr, True)
        _mark_storage_packed_in_place(w1)
        _mark_storage_packed_in_place(w2)
        return self._prepared_weights_class((packed_w1, w1_scale, packed_w2, w2_scale))

    def _collect_abandoned_device_refs(self) -> tuple[Any, ...]:
        refs: list[Any] = []
        sync = getattr(self, "_persistent_sync", None)
        if sync is not None and hasattr(sync, "_non_ipc_refs"):
            refs.extend(sync._non_ipc_refs())
        elif sync is not None:
            for attr in (
                "flags",
                "flag_peers",
                "token_arrived",
                "token_arrived_peers",
                "released",
                "rank_released",
            ):
                refs.append(getattr(sync, attr, None))
        for seq_attr in ("_staging", "_peers"):
            seq = getattr(self, seq_attr, ())
            if isinstance(seq, (tuple, list)):
                refs.extend(seq)
        for attr in (
            "_partials",
            "_output_orig",
            "_output",
            "_epoch",
            "sync_status",
            "_counts",
            "_ends",
            "_tickets",
            "_routes",
            "_a1",
            "_a1_scale",
            "_a2",
            "_a2_scale",
            "_activation",
            "_w1_piece_peaks",
            "_activation_peaks",
            "_ring_ready",
            "_ring_retired",
            "_block_input_ready",
            "_block_q2_ready",
            "_w1_piece_mask",
            "_w1_mask",
            "_w2_block_done",
            "_block_retired",
            "_received",
            "_send_counts",
            "_count_peers",
            "_route_bits",
            "_prep_completion",
            "_route_inbox",
            "_inbox_peers",
        ):
            refs.append(getattr(self, attr, None))
        return tuple(refs)

    def _clear_local_resources(self, *, close_custom_sync: bool = True) -> None:
        self._route_slab = None
        if self._persistent_sync is not None:
            if hasattr(self._persistent_sync, "_clear_views"):
                self._persistent_sync._clear_views()
            elif close_custom_sync:
                self._persistent_sync.close()
            self._persistent_sync = None
        self._slab = self._partials = None
        self._staging = self._peers = ()
        self._persistent_launchers.clear()
        self._dynamic_launchers.clear()
        getattr(self, "_warmed_tle_requests", {}).clear()
        getattr(self, "_host_plans", {}).clear()
        getattr(self, "_failed_host_plan_keys", set()).clear()
        self._fast_host_plan = None
        self._fast_host_plan_tle = None
        self._output_orig = None

    def close(self, *, force_local_abort: bool = False):
        """Collectively release HIP IPC mappings via three-phase 8-rank consensus.

        Default ``force_local_abort=False`` runs one workspace-wide three-phase
        consensus across all IPC slabs (Phase 1 device sync consensus -> release
        local views/buffers -> Phase 2 remote IPC unmap consensus -> Phase 3
        local ``hipFree`` + error exchange) verified against the exact original
        EP8 ``ProcessGroup`` identity. Any sync or unmap failure—or a
        destroyed/replaced ``ProcessGroup``—poisons all 8 ranks, retains live
        non-IPC device tensors when Phase 1 did not finish, and skips ``hipFree``
        to prevent cross-rank or async-stream UAF. If Phase 3
        ``all_gather_object`` fails asymmetrically after local ``hipFree`` on a
        degraded transport link, the failing rank poisons and raises while the
        outer worker supervisor must terminate and recreate the EP8 worker group.

        Pass ``force_local_abort=True`` only during emergency worker-group exit
        when a peer process crashed and cannot reach a collective: it marks the
        workspace poisoned, warns, skips all collectives, pins live non-IPC
        device tensors, and omits ``hipFree``.
        """
        if force_local_abort:
            self._poisoned = True
            warnings.warn(
                "Force-aborting HygonFP8MegaMoEWorkspace locally without collective "
                "barriers or hipFree; terminate and recreate the entire EP8 worker group",
                stacklevel=2,
            )
        slabs: list[_HipIpcSlab] = []
        if self._route_slab is not None:
            slabs.append(self._route_slab)
        if self._persistent_sync is not None:
            sync_slab = getattr(self._persistent_sync, "_slab", None)
            if sync_slab is not None:
                slabs.append(sync_slab)
        if self._slab is not None:
            slabs.append(self._slab)

        live_slabs = [s for s in slabs if s.base.value is not None or bool(s._mapped)]
        if not live_slabs:
            if force_local_abort:
                self._abandoned_device_refs = _retain_abandoned_device_refs(
                    self._collect_abandoned_device_refs()
                )
                self._clear_local_resources(close_custom_sync=False)
            else:
                self._clear_local_resources(close_custom_sync=True)
            return

        local_cleared = False

        def _mark_poisoned():
            self._poisoned = True

        def _on_phase1_synced():
            nonlocal local_cleared
            self._clear_local_resources(close_custom_sync=True)
            local_cleared = True

        try:
            _close_ipc_slabs_collectively(
                live_slabs,
                force_local_abort=force_local_abort,
                poisoned=bool(getattr(self, "_poisoned", False)),
                on_poisoned=_mark_poisoned,
                on_phase1_synced=_on_phase1_synced,
                group_identity=getattr(self, "_group_identity", None),
            )
        finally:
            if not local_cleared:
                self._abandoned_device_refs = _retain_abandoned_device_refs(
                    self._collect_abandoned_device_refs()
                )
                self._clear_local_resources(close_custom_sync=False)

    def _tle_mode_matches(self, key) -> bool:
        norm = _LauncherCache._normalize(key)
        req_map = getattr(self, "_warmed_tle_requests", None)
        if req_map is not None and norm in req_map:
            return req_map[norm] == _tle_set_layout_enabled()
        entry = self._persistent_launchers.get(norm)
        if entry is not None and entry[1] is not None:
            prep_params = entry[1][5]
            if isinstance(prep_params, dict) and "USE_TLE_SET_LAYOUT" in prep_params:
                return (
                    bool(prep_params["USE_TLE_SET_LAYOUT"]) == _tle_set_layout_enabled()
                )
        return True

    def is_warmed(
        self,
        ids_dtype,
        has_placement: bool = False,
        output_scale: float = 1.0,
        has_shared: bool = False,
    ) -> bool:
        """Return True if this workspace has a ready launcher for the signature."""
        key = (ids_dtype, bool(has_placement), float(output_scale), bool(has_shared))
        return key in self._persistent_launchers and self._tle_mode_matches(key)

    def warmup(
        self,
        hidden,
        topk_ids,
        topk_weights,
        weights,
        *,
        placement=None,
        output_scale=1.0,
    ):
        """Compile and load kernels on every rank and align all streams collectively."""
        packed = _validate_call(
            hidden, topk_ids, topk_weights, weights, self, placement, 10.0, output_scale
        )
        self._run(
            hidden,
            topk_ids,
            topk_weights,
            packed,
            placement,
            output_scale,
            compile_only=True,
        )
        if _host.is_enabled():
            try:
                self._host_launcher = _load_host_launcher()
                if (
                    self._host_launcher is not None
                    and hasattr(self._host_launcher, "create_megamoe_host_plan")
                    and getattr(self, "_device_is_gfx938", False)
                ):
                    key = (
                        topk_ids.dtype,
                        placement is not None,
                        float(output_scale),
                        getattr(packed, "_shared_base", None) is not None,
                    )
                    plan = self._build_host_plan(key)
                    if plan is not None:
                        self._fast_host_plan = plan
                        self._fast_host_plan_tle = _tle_set_layout_enabled()
            except Exception as exc:
                warnings.warn(
                    f"MegaMoE HostPlan warmup setup failed ({type(exc).__name__}: {exc}); "
                    "continuing with Triton launcher",
                    stacklevel=2,
                )
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self._slab.group)

    def _iter_unique_host_plans(self):
        seen = set()
        candidates = list(getattr(self, "_host_plans", {}).values())
        fast = getattr(self, "_fast_host_plan", None)
        if fast is not None:
            candidates.append(fast)
        for plan in candidates:
            if plan is None or id(plan) in seen:
                continue
            seen.add(id(plan))
            yield plan

    def _build_host_plan(self, key):
        """Build and cache a single C++ MegaMoEHostPlan for all dynamic T in regime."""
        # Validate workspace._output BEFORE building or caching any plan;
        # output corruption is a hard error and must never be swallowed as fallback.
        _validate_workspace_output(self)
        norm_key = _LauncherCache._normalize(key)
        cur_tle = _tle_set_layout_enabled()
        persistent = getattr(self, "_persistent_launchers", None)
        if persistent is None or not self._tle_mode_matches(norm_key):
            return None
        plan_key = (norm_key, cur_tle)
        failed_keys = getattr(self, "_failed_host_plan_keys", None)
        if failed_keys is None:
            self._failed_host_plan_keys = failed_keys = set()
        if plan_key in failed_keys:
            return None
        plans_cache = getattr(self, "_host_plans", None)
        if plans_cache is None:
            self._host_plans = plans_cache = {}
        if plan_key in plans_cache:
            return plans_cache[plan_key]
        launcher = getattr(self, "_host_launcher", None)
        create_fn = (
            getattr(launcher, "create_megamoe_host_plan", None)
            if launcher is not None
            else None
        )
        if create_fn is None:
            return None
        entry = persistent.get(norm_key)
        if entry is None:
            return None
        pair, meta = entry
        if meta is None or norm_key[0] not in (torch.int32, torch.int64):
            plans_cache[plan_key] = None
            return None
        is_bitmap = bool(getattr(self, "_mask_words", 0))
        prep_slot_names = (
            ("ROWS", "MAX_BLOCKS")
            if is_bitmap
            else ("ROWS", "MAX_BLOCKS", "SH_BASE_CLR")
        )
        try:
            prep_res = _host_plan(meta[0], pair[0], 4, slot_names=prep_slot_names)
            main_res = _host_plan(meta[1], pair[1], 5, slot_names=("TOKENS", "output"))
        except Exception as exc:
            failed_keys.add(plan_key)
            plans_cache[plan_key] = None
            warnings.warn(
                f"MegaMoE HostPlan packing failed ({type(exc).__name__}: {exc}); "
                "falling back to Triton launcher",
                stacklevel=2,
            )
            return None
        if prep_res is None or main_res is None:
            plans_cache[plan_key] = None
            return None
        prep_bytes, prep_slots = prep_res
        main_bytes, main_slots = main_res
        mask_bytes = getattr(self, "_valid_rows_mask_bytes", None)
        if mask_bytes is None:
            mask_bytes = _build_valid_rows_mask(
                self.tokens, self._persistent_sync.ncta, self._regime_sig
            )
            self._valid_rows_mask_bytes = mask_bytes
        try:
            plan = create_fn(
                _host.HOST_PLAN_ABI_VERSION,
                self._device_index,
                self.tokens,
                self._block_m,
                is_bitmap,
                bool(norm_key[1]),
                bool(norm_key[3]),
                norm_key[0] is torch.int64,
                float(norm_key[2]),
                mask_bytes,
                prep_bytes,
                prep_slots["ROWS"],
                prep_slots["MAX_BLOCKS"],
                prep_slots.get("SH_BASE_CLR", -1),
                main_bytes,
                main_slots["TOKENS"],
                main_slots["output"],
                self._prepared_weights_class,
                self._output,
            )
        except Exception as exc:
            failed_keys.add(plan_key)
            plans_cache[plan_key] = None
            warnings.warn(
                f"MegaMoE HostPlan construction failed ({type(exc).__name__}: {exc}); "
                "falling back to Triton launcher",
                stacklevel=2,
            )
            return None
        plans_cache[plan_key] = plan
        return plan

    def prewarm_host_plans(
        self,
        weights=None,
        *,
        ids_dtype=None,
        output_scale: float = 1.0,
        has_placement: bool = False,
    ) -> int:
        """Build cached C++ HostPlans (and optionally prime weight cache) outside capture."""
        if getattr(self, "_poisoned", False):
            raise RuntimeError(
                "Hygon FP8 MegaMoE workspace is poisoned after a partial kernel "
                "submission; close and recreate the EP8 workspace group"
            )
        if (
            self._slab is None
            or not getattr(self, "_device_is_gfx938", False)
            or torch.cuda.is_current_stream_capturing()
        ):
            return 0
        _validate_workspace_output(self)
        if getattr(self, "_host_launcher", None) is None:
            if not _host.is_enabled():
                return 0
            self._host_launcher = _load_host_launcher()
        launcher = getattr(self, "_host_launcher", None)
        if launcher is None or not hasattr(launcher, "create_megamoe_host_plan"):
            return 0
        if ids_dtype is not None:
            has_shared = getattr(weights, "_shared_base", None) is not None
            keys = [(ids_dtype, bool(has_placement), float(output_scale), has_shared)]
        else:
            keys = list(getattr(self, "_persistent_launchers", {}).keys())
        built = 0
        cur_tle = _tle_set_layout_enabled()
        if getattr(self, "_fast_host_plan_tle", None) != cur_tle:
            self._fast_host_plan = None
            self._fast_host_plan_tle = None
        for key in keys:
            plan = self._build_host_plan(key)
            if plan is not None:
                built += 1
                self._fast_host_plan = plan
                self._fast_host_plan_tle = cur_tle
                if weights is not None and hasattr(plan, "prewarm_weights"):
                    try:
                        ok = bool(plan.prewarm_weights(weights))
                    except Exception as exc:
                        self._prewarm_weights_failed = (
                            getattr(self, "_prewarm_weights_failed", 0) + 1
                        )
                        self.last_prewarm_error = f"{type(exc).__name__}: {exc}"
                        warnings.warn(
                            "MegaMoE HostPlan weight prewarm failed: "
                            f"{self.last_prewarm_error}",
                            stacklevel=2,
                        )
                    else:
                        if ok:
                            self._prewarm_weights_ok = (
                                getattr(self, "_prewarm_weights_ok", 0) + 1
                            )
                        else:
                            self._prewarm_weights_failed = (
                                getattr(self, "_prewarm_weights_failed", 0) + 1
                            )
                            self.last_prewarm_error = "prewarm_weights returned False"
        return built

    def host_launch_stats(self) -> dict[str, int]:
        """Return C++ and Triton dispatch telemetry for this workspace."""
        cpp_launches = 0
        cpp_rejections = 0
        wc_hits = 0
        wc_misses = 0
        active_plans = 0
        for plan in self._iter_unique_host_plans():
            if not hasattr(plan, "stats"):
                continue
            active_plans += 1
            launches, rejects, wh, wm = plan.stats()
            cpp_launches += int(launches)
            cpp_rejections += int(rejects)
            wc_hits += int(wh)
            wc_misses += int(wm)
        return {
            "cpp_launches": cpp_launches,
            "cpp_rejections": cpp_rejections,
            "triton_launches": int(getattr(self, "_triton_launches", 0)),
            "weight_cache_hits": wc_hits,
            "weight_cache_misses": wc_misses,
            "active_plans": active_plans,
            "prewarm_weights_ok": int(getattr(self, "_prewarm_weights_ok", 0)),
            "prewarm_weights_failed": int(getattr(self, "_prewarm_weights_failed", 0)),
        }

    def reset_host_launch_stats(self) -> None:
        """Reset C++ and Triton launch telemetry counters on this workspace."""
        self._triton_launches = 0
        self._prewarm_weights_ok = 0
        self._prewarm_weights_failed = 0
        self.last_prewarm_error = None
        for plan in self._iter_unique_host_plans():
            if hasattr(plan, "reset_stats"):
                plan.reset_stats()

    def _try_host_launch(
        self, hidden, ids, mix, weights, scale, placement=None, *, skip_plan=None
    ):
        # Accept warmed Eager calls across routed-only, fused shared expert,
        # optional placement, and all 11 dynamic-T regimes. Any miss returns
        # None before submitting either kernel so _validate_call preserves exact errors.
        if (
            self._slab is None
            or getattr(self, "_poisoned", False)
            or type(hidden) is not torch.Tensor
            or type(ids) is not torch.Tensor
            or type(mix) is not torch.Tensor
            or type(weights) is not self._prepared_weights_class
            or hidden.ndim != 2
            or type(scale) not in (float, int)
            or not isfinite(scale)
            or not _host.hooks_clear(_MEGAMOE_JIT_ENTRIES)
            or torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_device() != self._device_index
        ):
            return None
        key = (
            ids.dtype,
            placement is not None,
            float(scale),
            weights._shared_base is not None,
        )
        if not self._tle_mode_matches(key):
            return None
        plan = self._build_host_plan(key)
        if plan is None or plan is skip_plan:
            return None
        try:
            out = plan.launch_live(
                hidden,
                ids,
                mix,
                weights,
                placement,
                scale,
                getattr(self, "_output", None),
            )
        except BaseException:
            if getattr(plan, "poisoned", False):
                self._poisoned = True
            raise
        if out is not None:
            self._fast_host_plan = plan
            self._fast_host_plan_tle = _tle_set_layout_enabled()
        return out

    def _run(
        self,
        hidden,
        topk_ids,
        topk_weights,
        packed,
        placement,
        output_scale,
        *,
        compile_only=False,
    ):
        if getattr(self, "_poisoned", False):
            raise RuntimeError(
                "Hygon FP8 MegaMoE workspace is poisoned after a partial kernel "
                "submission; close and recreate the EP8 workspace group"
            )
        if isinstance(packed, HygonFP8MegaMoEWeights):
            w1, s1, w2, s2 = packed._storage
            shared_base = packed._shared_base
        else:
            w1, s1, w2, s2 = packed
            shared_base = None
        if w1.ndim != 12:
            raise ValueError("unrecognized W1 weight layout; expected 12-D MM16 tensor")
        if w2.ndim != 11:
            raise ValueError("unrecognized W2 weight layout; expected 11-D MM16 tensor")
        has_shared = shared_base is not None
        shared_arg = shared_base if has_shared else w1
        key = (topk_ids.dtype, placement is not None, float(output_scale), has_shared)
        if compile_only:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm up the workspace before Graph capture")
            args_prep = (
                hidden,
                topk_ids,
                topk_weights,
                placement if placement is not None else topk_ids,
                *self._staging,
                self._epoch,
                self.sync_status,
                self._a1,
                self._a1_scale,
            )
            if self._mask_words:
                args_prep += (
                    self._route_bits,
                    self._prep_completion,
                    self._persistent_sync.flag_peers,
                    self._tickets,
                    self._ring_ready,
                    self._ring_retired,
                    self._w1_mask,
                    self._w2_block_done,
                )
            else:
                args_prep += (
                    self._send_counts,
                    self._inbox_peers,
                    self._prep_completion,
                    self._persistent_sync.flag_peers,
                    self._tickets,
                    self._ring_ready,
                    self._ring_retired,
                    self._w1_mask,
                    self._w2_block_done,
                    self._w1_piece_mask,
                )
            _, _, _, ids, mixing = self._staging
            peer_a, peer_s, peer_partial = self._peers
            sync = self._persistent_sync
            args_main = (
                w1,
                s1,
                w2,
                s2,
                shared_arg,
                peer_a,
                peer_s,
                peer_partial,
                sync.flag_peers,
                self._partials,
                ids,
                mixing,
                self._output,
                self._counts,
                self._ends,
                self._tickets,
                self._routes,
                self._a1,
                self._a1_scale,
                self._activation,
                self._activation_peaks,
                self._a2,
                self._a2_scale,
                sync.released,
                sync.rank_released,
                self.sync_status,
                self._epoch,
                self._send_counts,
                self._count_peers,
                self._received,
                self._route_inbox,
                self._block_input_ready,
                self._block_q2_ready,
                self._ring_ready,
                self._ring_retired,
                self._w1_mask,
                self._block_retired,
                self._w1_piece_mask,
                self._w1_piece_peaks,
                sync.token_arrived_peers,
                self._w2_block_done,
            )
            self._warmup_persistent(key, args_prep, args_main)
            return
        _validate_workspace_output(self)
        place = placement if placement is not None else topk_ids
        if (
            hidden.data_ptr()
            | topk_ids.data_ptr()
            | topk_weights.data_ptr()
            | place.data_ptr()
            | w1.data_ptr()
            | s1.data_ptr()
            | w2.data_ptr()
            | s2.data_ptr()
            | shared_arg.data_ptr()
        ) & 15:
            raise ValueError(
                "FP8 MegaMoE requires 16-byte-aligned input and weight bases"
            )
        entry = self._persistent_launchers.get(key)
        if entry is None or not self._tle_mode_matches(key):
            raise RuntimeError("collectively warm up this signature before first use")
        stream = _current_raw_stream(self.device, self._device_index)
        actual_tokens = hidden.shape[0]
        if actual_tokens == self.tokens:
            (prep_entry, main_entry), _ = entry
        else:
            dyn_key = (key, actual_tokens)
            dyn_entry = self._dynamic_launchers.get(dyn_key)
            if dyn_entry is None:
                dyn_entry = self._bind_dynamic_launchers(key, entry, actual_tokens)
                self._dynamic_launchers[dyn_key] = dyn_entry
            prep_entry, main_entry = dyn_entry
        prep_runner, prep_fast, prep_fixed = prep_entry
        main_runner, main_fast, main_fixed = main_entry
        if (
            prep_fast is not None
            and main_fast is not None
            and _triton_hooks_clear(_MEGAMOE_JIT_ENTRIES)
        ):
            prep_run, pgx, pgy, pgz, prep_fn, prep_meta = prep_fast
            main_run, mgx, mgy, mgz, main_fn, main_meta = main_fast
            # Direct Triton CompiledKernel.run(gx, gy, gz, stream, fn, meta,
            # launch_metadata, launch_enter_hook, launch_exit_hook, *args).
            # Passing None for the three hook/metadata slots is safe because
            # _triton_hooks_clear() was checked above.
            try:
                prep_run(
                    pgx,
                    pgy,
                    pgz,
                    stream,
                    prep_fn,
                    prep_meta,
                    None,  # launch_metadata
                    None,  # launch_enter_hook
                    None,  # launch_exit_hook
                    hidden,
                    topk_ids,
                    topk_weights,
                    place,
                    *prep_fixed,
                )
                main_run(
                    mgx,
                    mgy,
                    mgz,
                    stream,
                    main_fn,
                    main_meta,
                    None,  # launch_metadata
                    None,  # launch_enter_hook
                    None,  # launch_exit_hook
                    w1,
                    s1,
                    w2,
                    s2,
                    shared_arg,
                    *main_fixed,
                )
            except BaseException:
                self._poisoned = True
                raise
        else:
            prep_jit = (
                _prepare_bitmap_dispatch
                if getattr(self, "_mask_words", 0)
                else _prepare_routed_dispatch
            )
            for hook in getattr(prep_jit, "pre_run_hooks", ()):
                hook(hidden, topk_ids, topk_weights, place, *prep_fixed)
            try:
                prep_runner(
                    hidden, topk_ids, topk_weights, place, *prep_fixed, stream=stream
                )
                for hook in getattr(_persistent_fp8_megamoe, "pre_run_hooks", ()):
                    hook(w1, s1, w2, s2, shared_arg, *main_fixed)
                main_runner(w1, s1, w2, s2, shared_arg, *main_fixed, stream=stream)
            except BaseException:
                self._poisoned = True
                raise
        self._triton_launches = getattr(self, "_triton_launches", 0) + 1

    def _warmup_persistent(self, key, args_prep, args_main):
        group = self._slab.group
        ncta = self._persistent_sync.ncta
        main_grid = (ncta, 1, 1)
        local_error = None
        launchers = None
        prep = main = None
        try:
            if any(tensor.data_ptr() % 16 for tensor in (*args_prep, *args_main)):
                raise ValueError("FP8 MegaMoE requires 16-byte-aligned bases")
            # Bound launchers take both runtime scalars (ROWS, MAX_BLOCKS, TOKENS)
            # and compile-time constexprs in signature order. Only tile/layout
            # parameters specialize; compiled binaries are shared across all
            # token lengths in the same regime while each workspace binds its
            # own exact grid and runtime scalar values.
            requested_tle = _tle_set_layout_enabled()
            prep_params = dict(
                HAS_PLACEMENT=key[1],
                ADVANCE_EPOCH=True,
                ROWS=self.tokens,
                CAP_TOKENS=self.tokens,
                MAX_BLOCKS=self._block_input_ready.numel(),
                M=self._block_m,
                HAS_SHARED=key[3],
                USE_TLE_SET_LAYOUT=requested_tle,
            )
            if self._mask_words:
                prep_kernel = _prepare_bitmap_dispatch
                prep_params.update(
                    PE=self.rank,
                    TILE_E=16,
                    RING_SLOTS=self._ring_slots,
                    NCTA=ncta,
                )
                prep_grid = (
                    self.tokens + triton.cdiv(_EXPERTS, 16) * self._mask_words,
                    1,
                    1,
                )
            else:
                prep_kernel = _prepare_routed_dispatch
                prep_params.update(
                    PE=self.rank,
                    RING_SLOTS=self._ring_slots,
                    SHARE_PROJECTION=self._quant_group == 384,
                    GROUPS=_INTERMEDIATE // self._quant_group,
                    SH_BASE_CLR=(_WORLD * self.tokens * _TOP_K) // self._block_m
                    + _LOCAL_EXPERTS,
                )
                prep_grid = (self.tokens + triton.cdiv(self.tokens * _TOP_K, 256), 1, 1)

            bitmap_stride = triton.next_power_of_2(max(1, self._mask_words))
            whole_token = self.tokens >= ncta
            combine_width = _select_combine_width(
                self.tokens,
                ncta,
                bool(self._mask_words),
                self._block_m,
                self._ring_slots,
            )
            main_params = dict(
                PE=self.rank,
                WORLD=_WORLD,
                WORLD_POW2=8,
                NCTA=ncta,
                LIMIT=_MAX_SPINS,
                TOKENS=self.tokens,
                CAP_TOKENS=self.tokens,
                COMPACT=bool(self._mask_words),
                BITMAP_STRIDE=bitmap_stride,
                WHOLE_TOKEN=whole_token,
                E=_LOCAL_EXPERTS,
                EXPERTS=_EXPERTS,
                EPAD=64,
                H=_HIDDEN,
                I=_INTERMEDIATE,
                TOP=_TOP_K,
                M=self._block_m,
                W1K=128,
                W2K=128,
                W2N=128,
                GROUP=self._quant_group,
                COMBINE_WIDTH=combine_width,
                OUTPUT_SCALE=key[2],
                RING_SLOTS=self._ring_slots,
                HAS_SHARED=key[3],
            )

            prep_key_base = (
                self._device_index,
                self.rank,
                bool(self._mask_words),
                args_prep[0].dtype,
                args_prep[1].dtype,
                args_prep[2].dtype,
                args_prep[3].dtype,
                key[1],
                self._ring_slots,
                ncta if self._mask_words else 0,
                self._block_m if key[3] else 0,
                self._quant_group if (not self._mask_words and key[3]) else 0,
                key[3],
            )
            prep_cache_key = prep_key_base + (requested_tle,)
            main_cache_key = (
                self._device_index,
                self.rank,
                ncta,
                _MAX_SPINS,
                bool(self._mask_words),
                bitmap_stride,
                whole_token,
                self._block_m,
                self._quant_group,
                combine_width,
                key[2],
                self._ring_slots,
                key[3],
            )

            prep = _COMPILED_PREP_CACHE.get(prep_cache_key)
            main = _COMPILED_MAIN_CACHE.get(main_cache_key)
            if prep is None:
                prep_warps = 8 if (bool(self._mask_words) or key[3]) else 4

                def _compile_prep_variant(tle_flag: bool):
                    params_try = dict(prep_params, USE_TLE_SET_LAYOUT=tle_flag)
                    try:
                        with _enable_hcu_buffer_ops():
                            compiled = prep_kernel.warmup(
                                *args_prep,
                                grid=prep_grid,
                                num_warps=prep_warps,
                                **params_try,
                            )
                            return (
                                compiled.result()
                                if hasattr(compiled, "result")
                                else compiled
                            )
                    except Exception:
                        with _disable_hcu_buffer_ops():
                            compiled = prep_kernel.warmup(
                                *args_prep,
                                grid=prep_grid,
                                num_warps=prep_warps,
                                **params_try,
                            )
                            return (
                                compiled.result()
                                if hasattr(compiled, "result")
                                else compiled
                            )

                actual_tle = requested_tle
                try:
                    prep = _compile_prep_variant(actual_tle)
                except Exception as tle_exc:
                    if not actual_tle:
                        raise
                    warnings.warn(
                        "MegaMoE prep TLE set_layout compilation failed "
                        f"({type(tle_exc).__name__}: {tle_exc}); falling back to "
                        "USE_TLE_SET_LAYOUT=False",
                        stacklevel=2,
                    )
                    actual_tle = False
                    prep_params["USE_TLE_SET_LAYOUT"] = False
                    prep_cache_key = prep_key_base + (False,)
                    prep = _COMPILED_PREP_CACHE.get(prep_cache_key)
                    if prep is None:
                        prep = _compile_prep_variant(False)
                if prep_cache_key not in _COMPILED_PREP_CACHE:
                    _COMPILED_PREP_CACHE[prep_cache_key] = prep
                    _COMPILE_COUNTS["prep"] += 1
            if main is None:
                with _disable_hcu_buffer_ops():
                    main = _persistent_fp8_megamoe.warmup(
                        *args_main,
                        grid=main_grid,
                        num_warps=4,
                        waves_per_eu=2,
                        num_stages=1,
                        launch_cooperative_grid=False,
                        kpack=2,
                        sched_latency=(
                            "mmac5-ds100" if self._block_m >= 32 else "mmac5-ds10"
                        ),
                        **main_params,
                    )
                    if hasattr(main, "result"):
                        main = main.result()
                _COMPILED_MAIN_CACHE[main_cache_key] = main
                _COMPILE_COUNTS["main"] += 1

            prep_param_tuple = tuple(
                prep_params[name] for name in prep_kernel.arg_names[len(args_prep) :]
            )
            main_param_tuple = tuple(
                main_params[name]
                for name in _persistent_fp8_megamoe.arg_names[len(args_main) :]
            )
            launchers = (
                _pack_compiled_launcher(
                    prep, prep_grid, args_prep[4:], prep_param_tuple
                ),
                _pack_compiled_launcher(
                    main, main_grid, args_main[5:], main_param_tuple
                ),
            )
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"
        errors = [None] * _WORLD
        dist.all_gather_object(errors, local_error, group=group)
        if any(error is not None for error in errors):
            raise RuntimeError(f"persistent warmup failed: {errors}")
        for cached in tuple(getattr(self, "_dynamic_launchers", {})):
            if isinstance(cached, tuple) and cached and cached[0] == key:
                del self._dynamic_launchers[cached]
        self._fast_host_plan = None
        self._fast_host_plan_tle = None
        norm_key = _LauncherCache._normalize(key)
        for cached in tuple(getattr(self, "_host_plans", {})):
            if cached == norm_key or (
                isinstance(cached, tuple) and cached and cached[0] == norm_key
            ):
                del self._host_plans[cached]
        failed_keys = getattr(self, "_failed_host_plan_keys", None)
        if failed_keys is not None:
            for cached in tuple(failed_keys):
                if cached == norm_key or (
                    isinstance(cached, tuple) and cached and cached[0] == norm_key
                ):
                    failed_keys.discard(cached)
        if not hasattr(self, "_warmed_tle_requests"):
            self._warmed_tle_requests = {}
        self._warmed_tle_requests[_LauncherCache._normalize(key)] = requested_tle
        self._persistent_launchers[key] = (
            launchers,
            (
                prep,
                main,
                args_prep[4:],
                args_main[5:],
                prep_kernel,
                prep_params,
                main_params,
            ),
        )

    def _bind_dynamic_launchers(self, key, entry, actual_tokens: int):
        _, meta = entry
        (
            prep,
            main,
            prep_base_args,
            main_base_args,
            prep_kernel,
            base_prep_p,
            base_main_p,
        ) = meta
        max_blocks_cur = (
            (_WORLD * actual_tokens * _TOP_K) // self._block_m
            + _LOCAL_EXPERTS
            + triton.cdiv(actual_tokens, self._block_m)
        )
        p_params = dict(base_prep_p)
        p_params["ROWS"] = actual_tokens
        p_params["MAX_BLOCKS"] = max_blocks_cur
        if self._mask_words:
            words_cur = triton.cdiv(actual_tokens * _TOP_K, 32)
            prep_grid = (actual_tokens + triton.cdiv(_EXPERTS, 16) * words_cur, 1, 1)
        else:
            p_params["SH_BASE_CLR"] = (
                _WORLD * actual_tokens * _TOP_K
            ) // self._block_m + _LOCAL_EXPERTS
            prep_grid = (actual_tokens + triton.cdiv(actual_tokens * _TOP_K, 256), 1, 1)
        m_params = dict(base_main_p)
        m_params["TOKENS"] = actual_tokens
        prep_param_tuple = tuple(
            p_params[name] for name in prep_kernel.arg_names[len(prep_base_args) + 4 :]
        )
        main_param_tuple = tuple(
            m_params[name]
            for name in _persistent_fp8_megamoe.arg_names[len(main_base_args) + 5 :]
        )
        main_grid = (self._persistent_sync.ncta, 1, 1)
        return (
            _pack_compiled_launcher(prep, prep_grid, prep_base_args, prep_param_tuple),
            _pack_compiled_launcher(main, main_grid, main_base_args, main_param_tuple),
        )

    def raise_if_sync_failed(self) -> None:
        """Synchronize the workspace device and raise if a collective timeout occurred.

        This explicit diagnostic sits outside the asynchronous ``megamoe_fp8``
        launch path so callers pay synchronization cost only at their chosen
        health-check boundary.
        """
        if self._slab is None or self.sync_status is None:
            raise RuntimeError("HygonFP8MegaMoEWorkspace is closed")
        try:
            torch.cuda.synchronize(self.device)
            status = int(self.sync_status.item())
        except BaseException:
            self._poisoned = True
            raise
        if status != 0:
            self._poisoned = True
            epoch = int(self._epoch.item()) if self._epoch is not None else -1
            raise RuntimeError(
                "Hygon FP8 MegaMoE reported an internal synchronization timeout; "
                f"discard the output and workspace (status={status}, epoch={epoch})"
            )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _validate_workspace_output(workspace) -> torch.Tensor:
    """Verify workspace._output integrity before submitting any kernel."""
    out = getattr(workspace, "_output", None)
    expected_shape = (workspace.tokens, _HIDDEN)
    if (
        type(out) is not torch.Tensor
        or out.device != workspace.device
        or out.dtype is not torch.bfloat16
        or out.shape != expected_shape
        or not out.is_contiguous()
        or out.requires_grad
        or out.data_ptr() == 0
        or (out.data_ptr() & 15) != 0
    ):
        raise RuntimeError(
            "Hygon FP8 MegaMoE workspace output buffer is invalid or mutated"
        )
    orig = getattr(workspace, "_output_orig", None)
    if orig is not None and out is not orig:
        raise RuntimeError(
            "Hygon FP8 MegaMoE workspace output buffer was replaced; "
            "close and recreate the EP8 workspace group"
        )
    expected_ptr = getattr(workspace, "_output_data_ptr", None)
    if expected_ptr is not None and out.data_ptr() != expected_ptr:
        raise RuntimeError(
            "Hygon FP8 MegaMoE workspace output buffer storage was rebound; "
            "close and recreate the EP8 workspace group"
        )
    return out


def _validate_call(
    hidden,
    topk_ids,
    topk_weights,
    weights,
    workspace,
    placement,
    activation_clamp,
    output_scale,
):
    if not isinstance(workspace, HygonFP8MegaMoEWorkspace) or workspace._slab is None:
        raise ValueError("FP8 MegaMoE requires an open HygonFP8MegaMoEWorkspace")
    if getattr(workspace, "_poisoned", False):
        raise RuntimeError(
            "Hygon FP8 MegaMoE workspace is poisoned after a partial kernel "
            "submission; close and recreate the EP8 workspace group"
        )
    device = workspace.device
    if torch.cuda.current_device() != workspace._device_index:
        raise ValueError("FP8 MegaMoE requires the workspace device to be current")
    actual_tokens = (
        hidden.shape[0] if (type(hidden) is torch.Tensor and hidden.ndim == 2) else -1
    )
    if actual_tokens == workspace.tokens:
        exp_h = workspace._hidden_shape
        exp_r = workspace._route_shape
    elif (
        1 <= actual_tokens < workspace.tokens
        and regime_signature(actual_tokens, workspace._persistent_sync.ncta)
        == workspace._regime_sig
    ):
        exp_h = (actual_tokens, _HIDDEN)
        exp_r = (actual_tokens, _TOP_K)
    else:
        exp_h = workspace._hidden_shape
        exp_r = workspace._route_shape
    if (
        type(hidden) is not torch.Tensor
        or hidden.shape != exp_h
        or hidden.dtype is not torch.bfloat16
        or hidden.device != device
        or not hidden.is_contiguous()
    ):
        _require_tensor(hidden, "hidden", exp_h, torch.bfloat16, device)
    if (
        type(topk_ids) is not torch.Tensor
        or topk_ids.shape != exp_r
        or (topk_ids.dtype is not torch.int32 and topk_ids.dtype is not torch.int64)
        or topk_ids.device != device
        or not topk_ids.is_contiguous()
    ):
        _require_tensor(topk_ids, "topk_ids", exp_r, (torch.int32, torch.int64), device)
    if (
        type(topk_weights) is not torch.Tensor
        or topk_weights.shape != exp_r
        or topk_weights.dtype is not torch.float32
        or topk_weights.device != device
        or not topk_weights.is_contiguous()
    ):
        _require_tensor(topk_weights, "topk_weights", exp_r, torch.float32, device)
    if placement is not None:
        _require_tensor(placement, "placement", (_EXPERTS,), torch.int64, device)
    if activation_clamp != 10.0:
        raise NotImplementedError("gfx938 FP8 MegaMoE specializes SwiGLU clamp at 10")
    if not isfinite(output_scale):
        raise ValueError("output_scale must be finite")
    packed = _validate_packed_weights(
        weights, workspace._prepared_weights_class, device
    )
    _validate_workspace_output(workspace)
    return packed


def _is_gfx938(device=None) -> bool:
    """Return True iff the target Hygon HIP device is BW1101 gfx938."""
    if not torch.version.hip or not torch.cuda.is_available():
        return False
    try:
        if isinstance(device, torch.device) and device.type == "cuda":
            idx = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
        elif isinstance(device, int):
            idx = device
        else:
            idx = torch.cuda.current_device()
        arch = str(
            getattr(torch.cuda.get_device_properties(idx), "gcnArchName", "")
        ).split(":", 1)[0]
    except Exception:
        return False
    return arch == "gfx938"


def megamoe_fp8(
    hidden,
    topk_ids,
    topk_weights,
    weights,
    workspace,
    *,
    placement=None,
    activation_clamp=10.0,
    output_scale=1.0,
):
    """Run FP8 routed experts from BF16 hidden rows on one gfx938 EP8 group.

    INT32 or INT64 IDs index 384 experts, with -1 denoting a masked route. Ranks own 48
    consecutive experts in physical placement order. Check the sticky
    ``workspace.sync_status`` after synchronizing the stream. Safe alongside
    unrelated concurrent streams, but a single ``workspace`` (or multiple
    workspaces sharing one ``HygonFP8MegaMoELocalScratchPool``) must not be
    invoked concurrently across streams. If a launch fails after kernel
    submission begins, the workspace is permanently poisoned and all 8
    ranks must collectively close and recreate the EP8 workspace group.

    When the optional prebuilt ``flaggems_vllm._cpp_ops`` HCU extension is
    installed, the C++ Eager launcher is enabled by default (set
    ``FLAGGEMS_MEGAMOE_CPP_LAUNCH=0`` before workspace warmup to disable it;
    no runtime compilation or Ninja required). It reuses warmed Triton
    kernels across routed-only, fused shared expert, optional placement, and
    all 11 dynamic token regimes. Missing/incompatible extensions, HIP Graph
    capture, active launch hooks, FlagPrism debug metadata, and unsupported
    signatures fall back cleanly to the Triton runner.

    Collective shape contract (EP8 equal-row requirement):
        Every rank in the EP8 group must pass the **exact same** ``hidden.shape[0]``
        (``1 <= T <= workspace.tokens``) on each call, even when reusing a larger
        regime-capacity ``workspace`` (``CAP_TOKENS``). Serving adapters with uneven
        or empty DP ranks must pad to the collective ``max_tokens`` with
        ``topk_ids = -1`` before invoking ``megamoe_fp8`` (matching native
        ``deepgemm.mega.fp8_mega_moe``).

    Numerical contract for ``output_scale``:
        - Routed-only (``weights.has_shared == False``): ``megamoe_fp8(..., output_scale=s)``
          is bitwise equivalent to ``megamoe_fp8(..., output_scale=1.0).mul_(s)``
          (FP32 route accumulation rounded to BF16 before multiplying by ``s``).
        - Fused shared expert (``weights.has_shared == True``): ``output_scale``
          scales **only the routed experts**, matching DeepSeek-V4.1-Flash / SGLang
          ``routed_scaling_factor`` semantics:
          ``BF16(BF16(BF16(routed_fp32) * output_scale) + BF16(shared_fp32))`` (with ``shared``
          added unscaled, so all-masked ``topk_ids=-1`` with ``output_scale=0`` still
          returns the shared-expert output).
        Callers that require single FP32 rounding before BF16 should pre-multiply
        ``routed_scaling_factor`` into FP32 ``topk_weights`` and pass
        ``output_scale=1.0``.
    """
    if getattr(workspace, "_poisoned", False):
        raise RuntimeError(
            "Hygon FP8 MegaMoE workspace is poisoned after a partial kernel "
            "submission; close and recreate the EP8 workspace group"
        )
    tried_plan = None
    fast_plan = getattr(workspace, "_fast_host_plan", None)
    if (
        fast_plan is not None
        and activation_clamp == 10.0
        and getattr(workspace, "_fast_host_plan_tle", None) == _tle_set_layout_enabled()
        and _host.hooks_clear(_MEGAMOE_JIT_ENTRIES)
        and not torch.cuda.is_current_stream_capturing()
    ):
        tried_plan = fast_plan
        try:
            out = fast_plan.launch_live(
                hidden,
                topk_ids,
                topk_weights,
                weights,
                placement,
                output_scale,
                getattr(workspace, "_output", None),
            )
        except BaseException:
            if getattr(fast_plan, "poisoned", False):
                workspace._poisoned = True
            raise
        if out is not None:
            return out
    if not (
        isinstance(workspace, HygonFP8MegaMoEWorkspace) and workspace._device_is_gfx938
    ):
        if not _is_gfx938(getattr(hidden, "device", None)):
            raise NotImplementedError("FP8 MegaMoE requires BW1101 gfx938")
    if (
        type(workspace) is HygonFP8MegaMoEWorkspace
        and getattr(workspace, "_host_launcher", None) is not None
        and activation_clamp == 10.0
    ):
        out = workspace._try_host_launch(
            hidden,
            topk_ids,
            topk_weights,
            weights,
            output_scale,
            placement,
            skip_plan=tried_plan,
        )
        if out is not None:
            return out
    packed = _validate_call(
        hidden,
        topk_ids,
        topk_weights,
        weights,
        workspace,
        placement,
        activation_clamp,
        output_scale,
    )
    workspace._run(hidden, topk_ids, topk_weights, packed, placement, output_scale)
    return (
        workspace._output
        if hidden.shape[0] == workspace.tokens
        else workspace._output[: hidden.shape[0]]
    )


@triton.jit
def _prepare_hidden(
    hidden,
    topk_ids,
    topk_weights,
    placement,
    quantized,
    scales,
    remapped_ids,
    active_ids,
    route_weights,
    epoch,
    status,
    a1,
    a1_scale,
    HAS_PLACEMENT: tl.constexpr,
    ADVANCE_EPOCH: tl.constexpr,
    M: tl.constexpr,
    RING_SLOTS: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    WRITE_REMAPPED: tl.constexpr = True,
    FAST_QUANT: tl.constexpr = False,
    PREP_WARPS: tl.constexpr = 4,
    USE_TLE_SET_LAYOUT: tl.constexpr = False,
):
    hidden_size: tl.constexpr = 5120
    experts: tl.constexpr = 384
    top_k: tl.constexpr = 6
    row = tl.program_id(0)
    if FAST_QUANT:
        h_row = hidden + row * hidden_size
        c0 = tl.arange(0, 4096)
        c1 = tl.arange(0, 1024)
        x0 = tl.load(h_row + c0).to(tl.float32)
        x1 = tl.load(h_row + 4096 + c1).to(tl.float32)
        m0 = tl.max(tl.abs(tl.reshape(x0, (1024, 4))), 1)
        peak = tl.maximum(tl.max(tl.maximum(m0, tl.abs(x1)), 0), 1.0e-4)
        scale = peak * (1.0 / 448.0)
        # Preserve the reciprocal and rounding order of the measured gfx938 path.
        inverse = tl.inline_asm_elementwise(
            "v_rcp_f32 $0, $1",
            constraints="=v,v",
            args=[scale],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        q0 = tl.minimum(448.0, tl.maximum(-448.0, x0 * inverse)).to(tl.float8e4nv)
        q1 = tl.minimum(448.0, tl.maximum(-448.0, x1 * inverse)).to(tl.float8e4nv)
        q_row = quantized + row * hidden_size
        tl.store(q_row + c0, q0)
        tl.store(q_row + 4096 + c1, q1)
        tl.store(scales + row, scale)
        if HAS_SHARED:
            sh_slot = RING_SLOTS + row // M
            sh_local = row % M
            a1_base = a1 + (sh_slot * M * hidden_size + sh_local * 128)
            g0 = tl.arange(0, 32)[:, None] * (M * 128) + tl.arange(0, 128)[None, :]
            g1 = tl.arange(0, 8)[:, None] * (M * 128) + tl.arange(0, 128)[None, :]
            tl.store(a1_base + g0, tl.reshape(q0, (32, 128)))
            tl.store(a1_base + 32 * (M * 128) + g1, tl.reshape(q1, (8, 128)))
            tl.store(a1_scale + sh_slot * M + sh_local, scale)
    else:
        columns = tl.arange(0, 8192)[None, :]
        x = tl.load(
            hidden + row * hidden_size + columns, columns < hidden_size, 0.0
        ).to(tl.float32)
        peak = tl.maximum(tl.max(tl.abs(x), 1), 1.0e-4)
        scale = peak * (1.0 / 448.0)
        # Preserve the reciprocal and rounding order of the measured gfx938 path.
        inverse = tl.inline_asm_elementwise(
            "v_rcp_f32 $0, $1",
            constraints="=v,v",
            args=[scale],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        q = tl.minimum(448.0, tl.maximum(-448.0, x * inverse[:, None])).to(
            tl.float8e4nv
        )
        if _HAS_TLE_SET_LAYOUT and USE_TLE_SET_LAYOUT:
            q_layout = tle.gpu.BlockEncoding(
                [1, 16 if PREP_WARPS == 4 else 8], [1, 64], [1, PREP_WARPS], [1, 0]
            )
            q = tle.gpu.set_layout(q, q_layout)
            s_off = tle.gpu.set_layout(
                tl.arange(0, 1), tle.gpu.SlicedEncoding(1, q_layout)
            )
        else:
            s_off = tl.arange(0, 1)
        tl.store(quantized + row * hidden_size + columns, q, columns < hidden_size)
        tl.store(scales + row + s_off, scale)
        if HAS_SHARED:
            sh_slot = RING_SLOTS + row // M
            sh_local = row % M
            a1_off = (
                sh_slot * M * hidden_size
                + (columns // 128) * (M * 128)
                + sh_local * 128
                + (columns % 128)
            )
            tl.store(a1 + a1_off, q, columns < hidden_size)
            tl.store(a1_scale + sh_slot * M + sh_local + s_off, scale)

    slots = tl.arange(0, 8)
    offsets = row * top_k + slots
    expert = tl.load(topk_ids + offsets, slots < top_k, -1)
    if HAS_PLACEMENT:
        valid = (expert >= 0) & (expert < experts)
        physical = tl.load(placement + tl.where(valid, expert, 0), valid, 0)
        expert = tl.where(valid, physical, expert)
    weight = tl.load(topk_weights + offsets, slots < top_k, 0.0).to(tl.float32)
    if _HAS_TLE_SET_LAYOUT and USE_TLE_SET_LAYOUT:
        weight = tle.gpu.set_layout(
            weight, tle.gpu.BlockEncoding([1], [64], [PREP_WARPS], [0])
        )
    if WRITE_REMAPPED:
        tl.store(remapped_ids + offsets, expert, slots < top_k)
    tl.store(active_ids + offsets, tl.where(weight != 0.0, expert, -1), slots < top_k)
    tl.store(route_weights + offsets, weight, slots < top_k)

    if ADVANCE_EPOCH:
        if row == 0:
            generation = tl.load(epoch)
            if (generation < 0) | (generation >= 0x3FFFFFFE):
                tl.atomic_or(status, 1, sem="relaxed")
            else:
                tl.store(epoch, generation + 1)


@triton.jit
def _cta_atomic_add(ptr, val):
    """CTA-uniform scalar atomic_add guarded against LDS[0] broadcast races."""
    tl.debug_barrier()
    out = tl.atomic_add(ptr, val, sem="relaxed", scope="gpu")
    tl.debug_barrier()
    return out


@triton.jit
def _cta_atomic_load_sys(ptr):
    """CTA-uniform scalar system-scope acquire load guarded against LDS[0] races."""
    tl.debug_barrier()
    out = tl.atomic_add(ptr, 0, sem="acquire", scope="sys")
    tl.debug_barrier()
    return out


@triton.jit
def _cta_atomic_load_gpu(ptr):
    """CTA-uniform scalar GPU-scope acquire load guarded against LDS[0] races."""
    tl.debug_barrier()
    out = tl.atomic_add(ptr, 0, sem="acquire", scope="gpu")
    tl.debug_barrier()
    return out


@triton.jit(
    do_not_specialize=["ROWS", "CAP_TOKENS", "MAX_BLOCKS", "SH_BASE_CLR"],
    do_not_specialize_on_alignment=["ROWS", "CAP_TOKENS", "MAX_BLOCKS", "SH_BASE_CLR"],
)
def _prepare_routed_dispatch(
    hidden,
    topk_ids,
    topk_weights,
    placement,
    quantized,
    scales,
    remapped_ids,
    active_ids,
    route_weights,
    epoch,
    status,
    a1,
    a1_scale,
    send_counts,
    inbox_peers,
    completion,
    flag_table,
    tickets,
    ring_ready,
    ring_retired,
    w1_mask,
    w2_block_done,
    w1_piece_mask,
    HAS_PLACEMENT: tl.constexpr,
    ADVANCE_EPOCH: tl.constexpr,
    ROWS,
    CAP_TOKENS,
    PE: tl.constexpr,
    MAX_BLOCKS,
    RING_SLOTS: tl.constexpr,
    M: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    SHARE_PROJECTION: tl.constexpr,
    GROUPS: tl.constexpr,
    SH_BASE_CLR,
    USE_TLE_SET_LAYOUT: tl.constexpr = False,
):
    pid = tl.program_id(0)
    prev_epoch = tl.load(epoch)
    bad_epoch = (prev_epoch < 0) | (prev_epoch >= 0x3FFFFFFE)
    sticky_bad = tl.load(status) != 0
    era = tl.where(bad_epoch, tl.maximum(prev_epoch, 1), prev_epoch + 1)
    cur_parity = era & 1
    if pid < ROWS:
        _prepare_hidden(
            hidden,
            topk_ids,
            topk_weights,
            placement,
            quantized,
            scales,
            remapped_ids,
            active_ids,
            route_weights,
            epoch,
            status,
            a1,
            a1_scale,
            HAS_PLACEMENT,
            False,
            M,
            RING_SLOTS,
            HAS_SHARED,
            not HAS_SHARED,
            HAS_SHARED,
            8 if HAS_SHARED else 4,
            USE_TLE_SET_LAYOUT,
        )
    else:
        if not (bad_epoch | sticky_bad):
            slot = (pid - ROWS) * 256 + tl.arange(0, 256)
            active = slot < ROWS * 6
            expert = tl.load(topk_ids + slot, active, -1)
            mix = tl.load(topk_weights + slot, active, 0.0)
            valid = active & (expert >= 0) & (expert < 384) & (mix != 0.0)
            if HAS_PLACEMENT:
                expert = tl.load(placement + tl.where(valid, expert, 0), valid, -1)
                valid = valid & (expert >= 0) & (expert < 384)
            safe = tl.where(valid, expert, 0)
            ordinal = tl.atomic_add(
                send_counts + cur_parity * 384 + safe,
                1,
                valid,
                sem="relaxed",
                scope="gpu",
            )
            max_inbox = CAP_TOKENS * 6
            in_bounds = valid & (ordinal >= 0) & (ordinal < max_inbox)
            # status is a sticky non-zero failure flag: prep OOB uses atomic_or(..., 1)
            # to avoid clobbering prior bits, while legacy main-kernel timeout paths still
            # write atomic_xchg(..., 1); treat any status != 0 as fatal without assuming
            # lossless bitmask preservation across all historical paths.
            if tl.sum((valid & (~in_bounds)).to(tl.int32), 0) > 0:
                tl.atomic_or(status, 1, sem="release", scope="sys")
            dest = tl.load(inbox_peers + safe // 48).to(tl.pointer_type(tl.int32))
            tl.store(
                dest
                + ((cur_parity * 48 + (safe % 48)) * 8 + PE) * max_inbox
                + tl.where(in_bounds, ordinal, 0),
                slot,
                in_bounds,
            )
    grid = tl.num_programs(0)
    clr_pid = (grid - 1 - pid) if HAS_SHARED else pid
    if clr_pid == 0:
        tl.store(tickets + tl.arange(0, 8), 0)
        slots = tl.arange(0, RING_SLOTS)
        tl.store(ring_ready + slots, 0)
        tl.store(ring_retired + slots, 0)
        if HAS_SHARED and SHARE_PROJECTION:
            sh_blks_clr = (ROWS + M - 1) // M
            sh_m_off = tl.arange(0, 128)
            tl.store(
                w1_piece_mask + SH_BASE_CLR * GROUPS + sh_m_off,
                0,
                sh_m_off < sh_blks_clr * GROUPS,
            )
    for base in range(clr_pid * 256, MAX_BLOCKS, grid * 256):
        off = base + tl.arange(0, 256)
        live = off < MAX_BLOCKS
        tl.store(w1_mask + off, 0, live)
        tl.store(w2_block_done + off, 0, live)
    # Each contributing CTA publishes after every wave has completed its stores.
    # The last arrival updates epoch once (race-free) and releases inputs to all peers.
    tl.debug_barrier()
    chunk = pid // 16
    size = tl.minimum(16, grid - chunk * 16)
    # Keep scope="sys" on the completion tree: on gfx938 FlagTree lowers gpu and
    # sys acq_rel atomics to identical AMDGCN ISA (0 instruction cost), while sys
    # conservatively preserves cross-device release ordering before flags + PE.
    arrived = tl.atomic_add(completion + 1 + chunk, 1, sem="acq_rel", scope="sys")
    tl.debug_barrier()
    final_in_chunk = arrived == size - 1
    if final_in_chunk:
        tl.atomic_xchg(completion + 1 + chunk, 0, sem="relaxed", scope="gpu")
    groups = tl.cdiv(grid, 16)
    if final_in_chunk:
        last = tl.atomic_add(completion, 1, sem="acq_rel", scope="sys")
        tl.debug_barrier()
        if last == groups - 1:
            tl.atomic_xchg(completion, 0, sem="relaxed", scope="gpu")
            if ADVANCE_EPOCH:
                if bad_epoch:
                    tl.atomic_or(status, 1, sem="relaxed", scope="gpu")
                else:
                    tl.store(epoch, era)
            status_word = _cta_atomic_load_gpu(status)
            peers = tl.arange(0, 8)
            flags = tl.load(flag_table + peers).to(tl.pointer_type(tl.int32))
            tl.atomic_xchg(
                flags + PE,
                tl.where((status_word == 0) & (not bad_epoch), era, -era),
                sem="release",
                scope="sys",
            )


@triton.jit(
    do_not_specialize=["ROWS", "CAP_TOKENS", "MAX_BLOCKS"],
    do_not_specialize_on_alignment=["ROWS", "CAP_TOKENS", "MAX_BLOCKS"],
)
def _prepare_bitmap_dispatch(
    hidden,
    topk_ids,
    topk_weights,
    placement,
    quantized,
    scales,
    remapped_ids,
    active_ids,
    route_weights,
    epoch,
    status,
    a1,
    a1_scale,
    masks,
    completion,
    flag_table,
    tickets,
    ring_ready,
    ring_retired,
    w1_mask,
    w2_block_done,
    MAX_BLOCKS,
    RING_SLOTS: tl.constexpr,
    NCTA: tl.constexpr,
    PE: tl.constexpr,
    HAS_PLACEMENT: tl.constexpr,
    ADVANCE_EPOCH: tl.constexpr,
    ROWS,
    CAP_TOKENS,
    TILE_E: tl.constexpr,
    M: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    USE_TLE_SET_LAYOUT: tl.constexpr = False,
):
    pid = tl.program_id(0)
    prev_epoch = tl.load(epoch)
    bad_epoch = (prev_epoch < 0) | (prev_epoch >= 0x3FFFFFFE)
    sticky_bad = tl.load(status) != 0
    era = tl.where(bad_epoch, tl.maximum(prev_epoch, 1), prev_epoch + 1)
    cur_parity = era & 1
    if pid < ROWS:
        _prepare_hidden(
            hidden,
            topk_ids,
            topk_weights,
            placement,
            quantized,
            scales,
            remapped_ids,
            active_ids,
            route_weights,
            epoch,
            status,
            a1,
            a1_scale,
            HAS_PLACEMENT,
            False,
            M,
            RING_SLOTS,
            HAS_SHARED,
            False,
            True,
            8,
            USE_TLE_SET_LAYOUT,
        )
    else:
        if not (bad_epoch | sticky_bad):
            words = (ROWS * 6 + 31) // 32
            job = pid - ROWS
            experts = (job // words) * TILE_E + tl.arange(0, TILE_E)
            word = job % words
            bit = tl.arange(0, 32)
            ordinal = word * 32 + bit
            expert = tl.load(topk_ids + ordinal, ordinal < ROWS * 6, -1)
            live = (ordinal < ROWS * 6) & (expert >= 0) & (expert < 384)
            if HAS_PLACEMENT:
                expert = tl.load(placement + tl.where(live, expert, 0), live, -1)
            mix = tl.load(topk_weights + ordinal, ordinal < ROWS * 6, 0.0)
            hit = (
                (expert[None, :] == experts[:, None])
                & live[None, :]
                & (mix[None, :] != 0.0)
            )
            if _HAS_TLE_SET_LAYOUT and USE_TLE_SET_LAYOUT:
                hit = tle.gpu.set_layout(
                    hit, tle.gpu.BlockEncoding([1, 1], [2, 32], [8, 1], [1, 0])
                )
            packed = tl.sum(hit.to(tl.uint32) << bit[None, :], 1)
            cap_words = (CAP_TOKENS * 6 + 31) // 32
            tl.store(
                masks + (cur_parity * 384 + experts) * cap_words + word,
                packed.to(tl.int32, bitcast=True),
                experts < 384,
            )
    grid = tl.num_programs(0)
    clr_pid = grid - 1 - pid
    if clr_pid == 0:
        tl.store(tickets + tl.arange(0, 8), 0)
        slots = tl.arange(0, RING_SLOTS)
        tl.store(ring_ready + slots, 0)
        tl.store(ring_retired + slots, 0)
    for base in range(clr_pid * 256, MAX_BLOCKS, grid * 256):
        off = base + tl.arange(0, 256)
        live = off < MAX_BLOCKS
        tl.store(w1_mask + off, 0, live)
        tl.store(w2_block_done + off, 0, live)
    # Publish Phase-0 readiness from the last-finishing prep CTA (race-free epoch update).
    tl.debug_barrier()
    chunk = pid // 16
    size = tl.minimum(16, grid - chunk * 16)
    # Keep scope="sys" on the completion tree: on gfx938 FlagTree lowers gpu and
    # sys acq_rel atomics to identical AMDGCN ISA (0 instruction cost), while sys
    # conservatively preserves cross-device release ordering before flags + PE.
    arrived = tl.atomic_add(completion + 1 + chunk, 1, sem="acq_rel", scope="sys")
    tl.debug_barrier()
    final_in_chunk = arrived == size - 1
    if final_in_chunk:
        tl.atomic_xchg(completion + 1 + chunk, 0, sem="relaxed", scope="gpu")
    groups = tl.cdiv(grid, 16)
    if final_in_chunk:
        last = tl.atomic_add(completion, 1, sem="acq_rel", scope="sys")
        tl.debug_barrier()
        if last == groups - 1:
            tl.atomic_xchg(completion, 0, sem="relaxed", scope="gpu")
            if ADVANCE_EPOCH:
                if bad_epoch:
                    tl.atomic_or(status, 1, sem="relaxed", scope="gpu")
                else:
                    tl.store(epoch, era)
            status_word = _cta_atomic_load_gpu(status)
            peers = tl.arange(0, 8)
            flags = tl.load(flag_table + peers).to(tl.pointer_type(tl.int32))
            tl.atomic_xchg(
                flags + PE,
                tl.where((status_word == 0) & (not bad_epoch), era, -era),
                sem="release",
                scope="sys",
            )


@triton.jit
def _popc_u32(x):
    return tl.inline_asm_elementwise(
        "v_bcnt_u32_b32 $0,$1,0",
        "=v,v",
        [x.to(tl.uint32)],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


_PREPARE_HIDDEN_BUFFER_OPS_MODE: dict[tuple, bool] = {}


def prepare_hidden(
    hidden,
    topk_ids,
    topk_weights,
    quantized,
    scales,
    remapped_ids,
    active_ids,
    route_weights,
    *,
    placement=None,
    device_epoch=None,
    sync_status=None,
    _compile_only=False,
):
    """Prepare one positive-size bucket on the current gfx938 stream.

    The caller owns contiguous buffers for BF16 [T,5120] input, E4M3FN
    [T,5120] output, FP32 [T] scales, INT32 or INT64 [T,6] input IDs,
    INT64 [T,6] remapped IDs, INT32 [T,6] active IDs, and FP32 [T,6] weights.
    placement, when supplied, maps 384 logical expert IDs to physical
    experts; the caller arranges the weights in that order. A device epoch and
    sticky synchronization status are both INT32 single-element tensors.
    """
    rows = hidden.shape[0]
    if rows == 0:
        raise ValueError("input preparation requires a positive row count")
    if (device_epoch is None) != (sync_status is None):
        raise ValueError("device_epoch and sync_status must be provided together")

    args = (
        hidden,
        topk_ids,
        topk_weights,
        placement if placement is not None else topk_ids,
        quantized,
        scales,
        remapped_ids,
        active_ids,
        route_weights,
        device_epoch if device_epoch is not None else topk_ids,
        sync_status if sync_status is not None else topk_ids,
        quantized,
        scales,
    )
    options = dict(
        HAS_PLACEMENT=placement is not None,
        ADVANCE_EPOCH=device_epoch is not None,
        M=16,
        RING_SLOTS=128,
        HAS_SHARED=False,
        num_warps=4,
    )
    sig_key = (
        hidden.device.type,
        hidden.device.index,
        rows,
        tuple(t.dtype for t in args),
        tuple(t.data_ptr() % 16 == 0 for t in args),
        placement is not None,
        device_epoch is not None,
    )
    if _compile_only or not torch.cuda.is_current_stream_capturing():
        try:
            with _enable_hcu_buffer_ops():
                compiled = _prepare_hidden.warmup(*args, grid=(rows,), **options)
                if hasattr(compiled, "result"):
                    compiled = compiled.result()
            _PREPARE_HIDDEN_BUFFER_OPS_MODE[sig_key] = True
        except Exception:
            with _disable_hcu_buffer_ops():
                compiled = _prepare_hidden.warmup(*args, grid=(rows,), **options)
                if hasattr(compiled, "result"):
                    compiled = compiled.result()
            _PREPARE_HIDDEN_BUFFER_OPS_MODE[sig_key] = False
        if _compile_only:
            return compiled
    if sig_key not in _PREPARE_HIDDEN_BUFFER_OPS_MODE:
        raise RuntimeError(
            "prepare_hidden signature was not warmed up before HIP Graph capture"
        )
    # Launch once using the per-signature compiled buffer-ops mode; never retry after submission.
    ctx = (
        _enable_hcu_buffer_ops()
        if _PREPARE_HIDDEN_BUFFER_OPS_MODE[sig_key]
        else _disable_hcu_buffer_ops()
    )
    with ctx:
        _prepare_hidden[(rows,)](*args, **options)


@triton.jit
def _expert_tile(
    block, counts, ends, E: tl.constexpr, EPAD: tl.constexpr, M: tl.constexpr
):
    e = tl.arange(0, EPAD)
    end = tl.load(ends + e, e < E, 0)
    expert = tl.sum(((e < E) & (block >= end)).to(tl.int32), 0)
    begin = tl.load(ends + expert - 1, expert > 0, 0)
    rows = (block - begin) * M + tl.arange(0, M)
    count = tl.load(counts + expert)
    return expert, rows, rows < count


@triton.jit
def _peer_i32_ptr(table, pe):
    return tl.load(table + pe).to(tl.pointer_type(tl.int32))


@triton.jit
def _publish_epoch(released, epoch, proposed):
    """Publish one immutable success/abort decision for an epoch."""

    observed = _cta_atomic_load_sys(released)
    if tl.abs(observed) < epoch:
        tl.debug_barrier()
        previous = tl.atomic_cas(
            released,
            observed,
            proposed,
            sem="acq_rel",
            scope="sys",
        )
        tl.debug_barrier()
        observed = tl.where(previous == observed, proposed, previous)
    return observed


@triton.jit
def _arrival_combine_1d(
    local_token_arrived,
    cur_parity,
    combine_ticket,
    status,
    LIMIT: tl.constexpr,
    partials,
    active_ids,
    mixing,
    output,
    TOKENS,
    ARRIVED_STRIDE,
    H: tl.constexpr,
    TOP: tl.constexpr,
    EXPERTS: tl.constexpr,
    N: tl.constexpr,
    OUTPUT_SCALE: tl.constexpr,
    WHOLE_TOKEN: tl.constexpr = False,
    HAS_SHARED: tl.constexpr = False,
):
    tl.static_assert(TOP == 6 and H % N == 0)
    tiles: tl.constexpr = H // N
    if WHOLE_TOKEN:
        c_more = tl.full((), True, tl.int1)
        while c_more:
            row = _cta_atomic_add(combine_ticket, 1)
            c_more = row < TOKENS
            if c_more:
                base_slot = row * TOP
                e0 = tl.load(active_ids + base_slot + 0)
                e1 = tl.load(active_ids + base_slot + 1)
                e2 = tl.load(active_ids + base_slot + 2)
                e3 = tl.load(active_ids + base_slot + 3)
                e4 = tl.load(active_ids + base_slot + 4)
                e5 = tl.load(active_ids + base_slot + 5)
                l0 = (e0 >= 0) & (e0 < EXPERTS)
                l1 = (e1 >= 0) & (e1 < EXPERTS)
                l2 = (e2 >= 0) & (e2 < EXPERTS)
                l3 = (e3 >= 0) & (e3 < EXPERTS)
                l4 = (e4 >= 0) & (e4 < EXPERTS)
                l5 = (e5 >= 0) & (e5 < EXPERTS)
                expected = (
                    l0.to(tl.int32)
                    + l1.to(tl.int32)
                    + l2.to(tl.int32)
                    + l3.to(tl.int32)
                    + l4.to(tl.int32)
                    + l5.to(tl.int32)
                    + (1 if HAS_SHARED else 0)
                )
                ok_row = tl.full((), True, tl.int1)
                if expected > 0:
                    arr_ptr = local_token_arrived + cur_parity * ARRIVED_STRIDE + row
                    seen = tl.full((), 0, tl.int32)
                    spins = 0
                    while (seen < expected) & (spins < LIMIT):
                        seen = _cta_atomic_load_sys(arr_ptr)
                        if seen < expected:
                            tl.inline_asm_elementwise(
                                "s_sleep 1\ns_mov_b32 $0, 0",
                                "=s",
                                [],
                                dtype=tl.int32,
                                is_pure=False,
                                pack=1,
                            )
                        spins += 1
                    if seen < expected:
                        tl.atomic_or(status, 2, sem="release", scope="sys")
                        ok_row = False
                if ok_row:
                    w0 = tl.where(l0, tl.load(mixing + base_slot + 0), 0.0)
                    w1 = tl.where(l1, tl.load(mixing + base_slot + 1), 0.0)
                    w2 = tl.where(l2, tl.load(mixing + base_slot + 2), 0.0)
                    w3 = tl.where(l3, tl.load(mixing + base_slot + 3), 0.0)
                    w4 = tl.where(l4, tl.load(mixing + base_slot + 4), 0.0)
                    w5 = tl.where(l5, tl.load(mixing + base_slot + 5), 0.0)
                    if H == 5120 and N == 1024:
                        c0 = tl.arange(0, 2048)
                        c1 = 2048 + tl.arange(0, 2048)
                        c2 = 4096 + tl.arange(0, 1024)
                        p0 = partials + (base_slot + 0) * H
                        p1 = partials + (base_slot + 1) * H
                        p2 = partials + (base_slot + 2) * H
                        p3 = partials + (base_slot + 3) * H
                        p4 = partials + (base_slot + 4) * H
                        p5 = partials + (base_slot + 5) * H
                        out_row = output + row * H
                        # Software-pipeline the 3 tiles (2048 + 2048 + 1024) and use FMA
                        # so tile k+1 global loads overlap tile k FMA + BF16 pack + store.
                        a0 = tl.load(p0 + c0, l0, 0.0)
                        a1_v = tl.load(p1 + c0, l1, 0.0)
                        a2_v = tl.load(p2 + c0, l2, 0.0)
                        a3 = tl.load(p3 + c0, l3, 0.0)
                        a4 = tl.load(p4 + c0, l4, 0.0)
                        a5 = tl.load(p5 + c0, l5, 0.0)
                        if HAS_SHARED:
                            sh_row = partials + (TOKENS * TOP + row) * H
                            sh0 = tl.load(sh_row + c0)
                        b0 = tl.load(p0 + c1, l0, 0.0)
                        b1 = tl.load(p1 + c1, l1, 0.0)
                        b2 = tl.load(p2 + c1, l2, 0.0)
                        b3 = tl.load(p3 + c1, l3, 0.0)
                        b4 = tl.load(p4 + c1, l4, 0.0)
                        b5 = tl.load(p5 + c1, l5, 0.0)
                        if HAS_SHARED:
                            sh1 = tl.load(sh_row + c1)
                        acc0 = a0.to(tl.float32) * w0
                        acc0 = tl.fma(a1_v.to(tl.float32), w1, acc0)
                        acc0 = tl.fma(a2_v.to(tl.float32), w2, acc0)
                        acc0 = tl.fma(a3.to(tl.float32), w3, acc0)
                        acc0 = tl.fma(a4.to(tl.float32), w4, acc0)
                        acc0 = tl.fma(a5.to(tl.float32), w5, acc0)
                        if OUTPUT_SCALE != 1.0:
                            acc0 = acc0.to(tl.bfloat16).to(tl.float32) * OUTPUT_SCALE
                        if HAS_SHARED:
                            acc0 = acc0.to(tl.bfloat16).to(tl.float32) + sh0.to(
                                tl.float32
                            )
                        tl.store(out_row + c0, acc0)
                        d0 = tl.load(p0 + c2, l0, 0.0)
                        d1 = tl.load(p1 + c2, l1, 0.0)
                        d2 = tl.load(p2 + c2, l2, 0.0)
                        d3 = tl.load(p3 + c2, l3, 0.0)
                        d4 = tl.load(p4 + c2, l4, 0.0)
                        d5 = tl.load(p5 + c2, l5, 0.0)
                        if HAS_SHARED:
                            sh2 = tl.load(sh_row + c2)
                        acc1 = b0.to(tl.float32) * w0
                        acc1 = tl.fma(b1.to(tl.float32), w1, acc1)
                        acc1 = tl.fma(b2.to(tl.float32), w2, acc1)
                        acc1 = tl.fma(b3.to(tl.float32), w3, acc1)
                        acc1 = tl.fma(b4.to(tl.float32), w4, acc1)
                        acc1 = tl.fma(b5.to(tl.float32), w5, acc1)
                        if OUTPUT_SCALE != 1.0:
                            acc1 = acc1.to(tl.bfloat16).to(tl.float32) * OUTPUT_SCALE
                        if HAS_SHARED:
                            acc1 = acc1.to(tl.bfloat16).to(tl.float32) + sh1.to(
                                tl.float32
                            )
                        tl.store(out_row + c1, acc1)
                        acc2 = d0.to(tl.float32) * w0
                        acc2 = tl.fma(d1.to(tl.float32), w1, acc2)
                        acc2 = tl.fma(d2.to(tl.float32), w2, acc2)
                        acc2 = tl.fma(d3.to(tl.float32), w3, acc2)
                        acc2 = tl.fma(d4.to(tl.float32), w4, acc2)
                        acc2 = tl.fma(d5.to(tl.float32), w5, acc2)
                        if OUTPUT_SCALE != 1.0:
                            acc2 = acc2.to(tl.bfloat16).to(tl.float32) * OUTPUT_SCALE
                        if HAS_SHARED:
                            acc2 = acc2.to(tl.bfloat16).to(tl.float32) + sh2.to(
                                tl.float32
                            )
                        tl.store(out_row + c2, acc2)
                    else:
                        for tile in tl.static_range(tiles):
                            cols = tile * N + tl.arange(0, N)
                            v0 = tl.load(partials + (base_slot + 0) * H + cols, l0, 0.0)
                            v1 = tl.load(partials + (base_slot + 1) * H + cols, l1, 0.0)
                            v2 = tl.load(partials + (base_slot + 2) * H + cols, l2, 0.0)
                            v3 = tl.load(partials + (base_slot + 3) * H + cols, l3, 0.0)
                            v4 = tl.load(partials + (base_slot + 4) * H + cols, l4, 0.0)
                            v5 = tl.load(partials + (base_slot + 5) * H + cols, l5, 0.0)
                            if HAS_SHARED:
                                sh_v = tl.load(
                                    partials + (TOKENS * TOP + row) * H + cols
                                )
                            acc = v0.to(tl.float32) * w0
                            acc = tl.fma(v1.to(tl.float32), w1, acc)
                            acc = tl.fma(v2.to(tl.float32), w2, acc)
                            acc = tl.fma(v3.to(tl.float32), w3, acc)
                            acc = tl.fma(v4.to(tl.float32), w4, acc)
                            acc = tl.fma(v5.to(tl.float32), w5, acc)
                            if OUTPUT_SCALE != 1.0:
                                acc = acc.to(tl.bfloat16).to(tl.float32) * OUTPUT_SCALE
                            if HAS_SHARED:
                                acc = acc.to(tl.bfloat16).to(tl.float32) + sh_v.to(
                                    tl.float32
                                )
                            tl.store(output + row * H + cols, acc)
                else:
                    for tile in tl.static_range(tiles):
                        cols = tile * N + tl.arange(0, N)
                        tl.store(output + row * H + cols, float("nan"))
    else:
        total_combine = TOKENS * tiles
        c_more = tl.full((), True, tl.int1)
        while c_more:
            cjob = _cta_atomic_add(combine_ticket, 1)
            c_more = cjob < total_combine
            if c_more:
                row = cjob // tiles
                tile = cjob % tiles
                base_slot = row * TOP
                e0 = tl.load(active_ids + base_slot + 0)
                e1 = tl.load(active_ids + base_slot + 1)
                e2 = tl.load(active_ids + base_slot + 2)
                e3 = tl.load(active_ids + base_slot + 3)
                e4 = tl.load(active_ids + base_slot + 4)
                e5 = tl.load(active_ids + base_slot + 5)
                l0 = (e0 >= 0) & (e0 < EXPERTS)
                l1 = (e1 >= 0) & (e1 < EXPERTS)
                l2 = (e2 >= 0) & (e2 < EXPERTS)
                l3 = (e3 >= 0) & (e3 < EXPERTS)
                l4 = (e4 >= 0) & (e4 < EXPERTS)
                l5 = (e5 >= 0) & (e5 < EXPERTS)
                expected = (
                    l0.to(tl.int32)
                    + l1.to(tl.int32)
                    + l2.to(tl.int32)
                    + l3.to(tl.int32)
                    + l4.to(tl.int32)
                    + l5.to(tl.int32)
                    + (1 if HAS_SHARED else 0)
                )
                ok_row = tl.full((), True, tl.int1)
                if expected > 0:
                    arr_ptr = local_token_arrived + cur_parity * ARRIVED_STRIDE + row
                    seen = tl.full((), 0, tl.int32)
                    spins = 0
                    while (seen < expected) & (spins < LIMIT):
                        seen = _cta_atomic_load_sys(arr_ptr)
                        if seen < expected:
                            tl.inline_asm_elementwise(
                                "s_sleep 1\ns_mov_b32 $0, 0",
                                "=s",
                                [],
                                dtype=tl.int32,
                                is_pure=False,
                                pack=1,
                            )
                        spins += 1
                    if seen < expected:
                        tl.atomic_or(status, 2, sem="release", scope="sys")
                        ok_row = False
                cols = tile * N + tl.arange(0, N)
                if ok_row:
                    w0 = tl.load(mixing + base_slot + 0)
                    w1 = tl.load(mixing + base_slot + 1)
                    w2 = tl.load(mixing + base_slot + 2)
                    w3 = tl.load(mixing + base_slot + 3)
                    w4 = tl.load(mixing + base_slot + 4)
                    w5 = tl.load(mixing + base_slot + 5)
                    p_cols = partials + cols
                    v0 = tl.load(p_cols + (base_slot + 0) * H, l0, 0.0)
                    v1 = tl.load(p_cols + (base_slot + 1) * H, l1, 0.0)
                    v2 = tl.load(p_cols + (base_slot + 2) * H, l2, 0.0)
                    v3 = tl.load(p_cols + (base_slot + 3) * H, l3, 0.0)
                    v4 = tl.load(p_cols + (base_slot + 4) * H, l4, 0.0)
                    v5 = tl.load(p_cols + (base_slot + 5) * H, l5, 0.0)
                    if HAS_SHARED:
                        sh_v = tl.load(p_cols + (TOKENS * TOP + row) * H)
                    acc = v0.to(tl.float32) * tl.where(l0, w0, 0.0)
                    acc = tl.fma(v1.to(tl.float32), tl.where(l1, w1, 0.0), acc)
                    acc = tl.fma(v2.to(tl.float32), tl.where(l2, w2, 0.0), acc)
                    acc = tl.fma(v3.to(tl.float32), tl.where(l3, w3, 0.0), acc)
                    acc = tl.fma(v4.to(tl.float32), tl.where(l4, w4, 0.0), acc)
                    acc = tl.fma(v5.to(tl.float32), tl.where(l5, w5, 0.0), acc)
                    if OUTPUT_SCALE != 1.0:
                        # Bitwise equivalent to megamoe_fp8(..., output_scale=1.0).mul_(output_scale):
                        # round FP32 accumulation to BF16 before multiplying by output_scale.
                        acc = acc.to(tl.bfloat16).to(tl.float32) * OUTPUT_SCALE
                    if HAS_SHARED:
                        acc = acc.to(tl.bfloat16).to(tl.float32) + sh_v.to(tl.float32)
                    tl.store(output + row * H + cols, acc)
                else:
                    tl.store(output + row * H + cols, float("nan"))


@triton.jit
def _fill_output_nan(output, TOKENS, H: tl.constexpr, N: tl.constexpr):
    tiles: tl.constexpr = (H + N - 1) // N
    for job in range(tl.program_id(0), TOKENS * tiles, tl.num_programs(0)):
        row, tile = job // tiles, job % tiles
        cols = tile * N + tl.arange(0, N)
        tl.store(output + row * H + cols, float("nan"), cols < H)


@triton.jit
def _acquire_route_groups(flags, block, epoch, status, LIMIT: tl.constexpr):
    groups = tl.arange(0, 32)
    live = groups < 18
    ptr = flags + block * 18 + groups
    ok = (
        tl.min(
            tl.where(
                live,
                tl.atomic_add(ptr, 0, live, sem="acquire", scope="sys") == epoch,
                1,
            ).to(tl.int32),
            0,
        )
        != 0
    )
    wait = 0
    while (not ok) & (wait < LIMIT):
        tl.inline_asm_elementwise(
            "s_sleep 1\ns_mov_b32 $0, 0",
            "=s",
            [],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
        seen = tl.atomic_add(ptr, 0, live, sem="acquire", scope="sys")
        ok = tl.min(tl.where(live, seen == epoch, 1).to(tl.int32), 0) != 0
        wait += 1
    if not ok:
        tl.atomic_or(status, 2, sem="acq_rel", scope="sys")
    tl.debug_barrier()
    return ok


@triton.jit
def _role_wait(ready, epoch, status, LIMIT: tl.constexpr):
    observed = epoch - 1
    spins = 0
    while (observed < epoch) & (spins < LIMIT):
        observed = _cta_atomic_load_gpu(ready)
        if observed < epoch:
            tl.inline_asm_elementwise(
                "s_sleep 2\ns_mov_b32 $0, 0",
                "=s",
                [],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        spins += 1
    ok = observed == epoch
    if not ok:
        tl.atomic_or(status, 2, sem="acq_rel", scope="sys")
    return ok


@triton.jit
def _role_gather_chunk_m32(
    slot,
    local_begin,
    expert,
    valid_rows,
    recv_base,
    c0,
    inbox,
    routes,
    peer_a,
    peer_s,
    a1,
    a1_scale,
    WORLD: tl.constexpr,
    SLOTS,
    INBOX_SLOTS,
    M: tl.constexpr,
    H: tl.constexpr,
    TOP: tl.constexpr,
    ROWS: tl.constexpr,
    START: tl.constexpr,
):
    """Gather one ROWS-chunk for M >= 32 (non-compact) without a depth-2 loop."""
    WORDS: tl.constexpr = 128
    tl.static_assert(WORDS % 16 == 0)
    route_shift: tl.constexpr = _ROUTE_SLOT_SHIFT_TL
    columns = tl.arange(0, WORDS)
    rows = START + tl.arange(0, ROWS)
    position = local_begin + rows
    live = rows < valid_rows
    acc = c0
    ge = position >= acc
    source = ge.to(tl.int32)
    prefix = tl.where(ge, acc, 0)
    for pe in range(1, 7):
        acc += tl.load(recv_base + pe)
        ge = position >= acc
        source += ge.to(tl.int32)
        prefix = tl.where(ge, acc, prefix)
    ix = tl.load(
        inbox + (expert * WORLD + source) * INBOX_SLOTS + position - prefix,
        live,
        0,
    )
    token = ix // TOP
    storage = a1.to(tl.pointer_type(tl.uint64))
    data_raw = tl.load(peer_a + source, live, 0).to(tl.int64)
    row_off = tl.multiple_of(
        ((data_raw - storage.to(tl.int64)) >> 3) + token.to(tl.int64) * (H // 8),
        2,
    )
    scale_ptr = tl.load(peer_s + source, live, 0).to(tl.pointer_type(tl.float32))
    dst = slot * M + rows
    tl.store(a1_scale + dst, tl.load(scale_ptr + token, live, 0.0))
    tl.store(
        routes + expert * WORLD * SLOTS + position,
        (source << route_shift) | ix,
        live,
    )
    # Factor slot_base/col_off/row_off_dst so LLVM does not CSE (tid << 7) across
    # Dispatch -> W1 -> W2 (+1 VGPR across peak W1/W2 blocks).
    slot_base = storage + slot * M * (H // 8)
    col_off = (columns // 16) * (M * 16) + (columns % 16)
    row_off_dst = rows * 16
    for panel in tl.static_range(H // (8 * WORDS)):
        cols = panel * WORDS + columns
        values = tl.load(
            storage + row_off[:, None] + cols[None, :],
            live[:, None],
            0,
        )
        tl.store(
            slot_base + panel * (8 * M * 16) + col_off[None, :] + row_off_dst[:, None],
            values,
        )


@triton.jit
def _role_gather_source_tile(
    slot,
    local_begin,
    expert,
    valid_rows,
    received,
    inbox,
    routes,
    peer_a,
    peer_s,
    a1,
    a1_scale,
    WORLD: tl.constexpr,
    SLOTS,
    INBOX_SLOTS,
    M: tl.constexpr,
    H: tl.constexpr,
    TOP: tl.constexpr,
    ROWS: tl.constexpr = 8,
    COMPACT_ROUTES: tl.constexpr = False,
):
    WORDS: tl.constexpr = 128
    tl.static_assert(H % (8 * WORDS) == 0 and M % ROWS == 0)
    tl.static_assert(WORLD == 8 and (H // 8) % 2 == 0)
    if (not COMPACT_ROUTES) and M == 64 and ROWS == 16:
        # Nested early-exit ladder: skips empty 16-row chunks identically to a
        # runtime valid_rows loop while staying at loop depth 1 (avoiding LLVM's
        # depth-2 SGPR spill-weight explosion on HAS_SHARED=True).
        recv_base = received + expert * WORLD
        c0 = tl.load(recv_base)
        _role_gather_chunk_m32(
            slot,
            local_begin,
            expert,
            valid_rows,
            recv_base,
            c0,
            inbox,
            routes,
            peer_a,
            peer_s,
            a1,
            a1_scale,
            WORLD,
            SLOTS,
            INBOX_SLOTS,
            M,
            H,
            TOP,
            ROWS,
            0,
        )
        if valid_rows > 16:
            _role_gather_chunk_m32(
                slot,
                local_begin,
                expert,
                valid_rows,
                recv_base,
                c0,
                inbox,
                routes,
                peer_a,
                peer_s,
                a1,
                a1_scale,
                WORLD,
                SLOTS,
                INBOX_SLOTS,
                M,
                H,
                TOP,
                ROWS,
                16,
            )
            if valid_rows > 32:
                _role_gather_chunk_m32(
                    slot,
                    local_begin,
                    expert,
                    valid_rows,
                    recv_base,
                    c0,
                    inbox,
                    routes,
                    peer_a,
                    peer_s,
                    a1,
                    a1_scale,
                    WORLD,
                    SLOTS,
                    INBOX_SLOTS,
                    M,
                    H,
                    TOP,
                    ROWS,
                    32,
                )
                if valid_rows > 48:
                    _role_gather_chunk_m32(
                        slot,
                        local_begin,
                        expert,
                        valid_rows,
                        recv_base,
                        c0,
                        inbox,
                        routes,
                        peer_a,
                        peer_s,
                        a1,
                        a1_scale,
                        WORLD,
                        SLOTS,
                        INBOX_SLOTS,
                        M,
                        H,
                        TOP,
                        ROWS,
                        48,
                    )
        return
    if (not COMPACT_ROUTES) and M == 32 and ROWS == 16:
        recv_base = received + expert * WORLD
        c0 = tl.load(recv_base)
        _role_gather_chunk_m32(
            slot,
            local_begin,
            expert,
            valid_rows,
            recv_base,
            c0,
            inbox,
            routes,
            peer_a,
            peer_s,
            a1,
            a1_scale,
            WORLD,
            SLOTS,
            INBOX_SLOTS,
            M,
            H,
            TOP,
            ROWS,
            0,
        )
        if valid_rows > 16:
            _role_gather_chunk_m32(
                slot,
                local_begin,
                expert,
                valid_rows,
                recv_base,
                c0,
                inbox,
                routes,
                peer_a,
                peer_s,
                a1,
                a1_scale,
                WORLD,
                SLOTS,
                INBOX_SLOTS,
                M,
                H,
                TOP,
                ROWS,
                16,
            )
        return
    if (not COMPACT_ROUTES) and M == 32 and ROWS == 8:
        recv_base = received + expert * WORLD
        c0 = tl.load(recv_base)
        _role_gather_chunk_m32(
            slot,
            local_begin,
            expert,
            valid_rows,
            recv_base,
            c0,
            inbox,
            routes,
            peer_a,
            peer_s,
            a1,
            a1_scale,
            WORLD,
            SLOTS,
            INBOX_SLOTS,
            M,
            H,
            TOP,
            ROWS,
            0,
        )
        if valid_rows > 8:
            _role_gather_chunk_m32(
                slot,
                local_begin,
                expert,
                valid_rows,
                recv_base,
                c0,
                inbox,
                routes,
                peer_a,
                peer_s,
                a1,
                a1_scale,
                WORLD,
                SLOTS,
                INBOX_SLOTS,
                M,
                H,
                TOP,
                ROWS,
                8,
            )
            if valid_rows > 16:
                _role_gather_chunk_m32(
                    slot,
                    local_begin,
                    expert,
                    valid_rows,
                    recv_base,
                    c0,
                    inbox,
                    routes,
                    peer_a,
                    peer_s,
                    a1,
                    a1_scale,
                    WORLD,
                    SLOTS,
                    INBOX_SLOTS,
                    M,
                    H,
                    TOP,
                    ROWS,
                    16,
                )
                if valid_rows > 24:
                    _role_gather_chunk_m32(
                        slot,
                        local_begin,
                        expert,
                        valid_rows,
                        recv_base,
                        c0,
                        inbox,
                        routes,
                        peer_a,
                        peer_s,
                        a1,
                        a1_scale,
                        WORLD,
                        SLOTS,
                        INBOX_SLOTS,
                        M,
                        H,
                        TOP,
                        ROWS,
                        24,
                    )
        return
    if not COMPACT_ROUTES:
        if M >= 32:
            recv_base = received + expert * WORLD
            c0 = tl.load(recv_base)
        else:
            sources = tl.arange(0, WORLD)
            counts = tl.load(received + expert * WORLD + sources)
            ends = tl.cumsum(counts, axis=0)
    columns = tl.arange(0, WORDS)
    row_index = tl.arange(0, ROWS)
    storage = a1.to(tl.pointer_type(tl.uint64))
    for start in range(0, M, ROWS):
        rows = start + row_index
        position = local_begin + rows
        live = rows < valid_rows
        route_shift: tl.constexpr = _ROUTE_SLOT_SHIFT_TL
        route_mask: tl.constexpr = _ROUTE_SLOT_MASK_TL
        if COMPACT_ROUTES:
            mapped = tl.load(routes + expert * WORLD * SLOTS + position, live, 0)
            source = mapped >> route_shift
            ix = mapped & route_mask
        elif M >= 32:
            acc = c0
            ge = position >= acc
            source = ge.to(tl.int32)
            prefix = tl.where(ge, acc, 0)
            for pe in range(1, 7):
                acc += tl.load(recv_base + pe)
                ge = position >= acc
                source += ge.to(tl.int32)
                prefix = tl.where(ge, acc, prefix)
            ix = tl.load(
                inbox + (expert * WORLD + source) * INBOX_SLOTS + position - prefix,
                live,
                0,
            )
        else:
            before = position[:, None] >= ends[None, :]
            source = tl.sum(before.to(tl.int32), 1)
            prefix = tl.sum(tl.where(before, counts[None, :], 0), 1)
            ix = tl.load(
                inbox + (expert * WORLD + source) * INBOX_SLOTS + position - prefix,
                live,
                0,
            )
        token = ix // TOP
        # Express 256B-aligned peer_a base + token row offset relative to 16B-aligned
        # storage (a1) in 1D so Triton proves 16-byte alignment (global_load_dwordx4)
        # and avoids per-panel 64-bit row-offset re-addition.
        data_raw = tl.load(peer_a + source, live, 0).to(tl.int64)
        row_off = tl.multiple_of(
            ((data_raw - storage.to(tl.int64)) >> 3) + token.to(tl.int64) * (H // 8),
            2,
        )
        scale_ptr = tl.load(peer_s + source, live, 0).to(tl.pointer_type(tl.float32))
        dst = slot * M + rows
        tl.store(a1_scale + dst, tl.load(scale_ptr + token, live, 0.0))
        if not COMPACT_ROUTES:
            tl.store(
                routes + expert * WORLD * SLOTS + position,
                (source << route_shift) | ix,
                live,
            )
        for panel in tl.static_range(H // (8 * WORDS)):
            cols = panel * WORDS + columns
            values = tl.load(
                storage + row_off[:, None] + cols[None, :],
                live[:, None],
                0,
            )
            packed = (
                slot * M * (H // 8)
                + (cols[None, :] // 16) * (M * 16)
                + rows[:, None] * 16
                + cols[None, :] % 16
            )
            tl.store(storage + packed, values)


@triton.jit
def _load_mm16_weights(base, K: tl.constexpr, N: tl.constexpr):
    physical = tl.load(base + tl.arange(0, K * N))
    tl.static_assert(K == 128 and N == 128)
    fragments = tl.reshape(physical, (2, 2, 4, 2, 2, 16, 2, 8))
    logical = tl.permute(fragments, (1, 3, 4, 6, 7, 0, 2, 5))
    return tl.reshape(logical, (K, N))


@triton.jit
def _gate_up_dot(
    panel,
    tile,
    row_offsets,
    M: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    PART: tl.constexpr,
):
    # Each K slab holds all 128 gate columns followed by all 128 up columns.
    # Keeping gate/up as the high output bit preserves contiguous MM16 column fragments.
    kk = tl.arange(0, 128)
    linear = tl.arange(0, 2 * W * 128)
    if W == 128:
        physical = linear
    else:
        physical = (
            (linear // (W * 128)) * (128 * 128) + PART * W * 128 + linear % (W * 128)
        )
    result = tl.full((M, 2 * W), 0.0, tl.float32)
    for slab in tl.range(H // 128, loop_unroll_factor=2):
        x = tl.load(tile + slab * M * 128 + row_offsets[:, None] * 128 + kk[None, :])
        raw = tl.load(panel + slab * (2 * 128 * 128) + physical)
        packed = tl.reshape(raw, (2 * W // 64, 2, 4, 2, 2, 16, 2, 8))
        weights = tl.reshape(tl.permute(packed, (1, 3, 4, 6, 7, 0, 2, 5)), (128, 2 * W))
        result = tl.dot(x, weights, result)
    return tl.split(tl.permute(tl.reshape(result, (M, 2, W)), (0, 2, 1)))


@triton.jit
def _role_w1_panel(
    slot,
    panel_id,
    expert,
    a1,
    a1_scale,
    w,
    scale,
    shared_base,
    H: tl.constexpr,
    I: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    E_ROUTED: tl.constexpr = 48,
    HAS_SHARED: tl.constexpr = False,
):
    tiles: tl.constexpr = I // N
    row_offsets = tl.arange(0, M)
    input_rows = slot * M + row_offsets
    cols = panel_id * N + tl.arange(0, N)
    kk = tl.arange(0, K)
    width: tl.constexpr = 2 * N * H
    if HAS_SHARED:
        is_sh = expert == E_ROUTED
        r_off = (expert.to(tl.int64) * tiles + panel_id.to(tl.int64)) * width
        if M >= 32:
            sh_panel = (shared_base + panel_id.to(tl.int64) * width).to(
                tl.pointer_type(tl.float8e4nv)
            )
            panel = tl.where(is_sh, sh_panel, w + r_off)
        else:
            sh_off = (
                shared_base.to(tl.int64)
                - w.to(tl.int64)
                + panel_id.to(tl.int64) * width
            )
            panel = w + tl.multiple_of(tl.where(is_sh, sh_off, r_off), 16)
    else:
        panel = w + (expert.to(tl.int64) * tiles + panel_id) * width
    gate = tl.full((M, N), 0.0, tl.float32)
    up = tl.full((M, N), 0.0, tl.float32)
    SLAB: tl.constexpr = 128
    tile = a1 + slot * M * H
    if M >= 16:
        gate, up = _gate_up_dot(panel, tile, row_offsets, M, H, 128, 0)
    else:
        for k in tl.range(H // K, loop_unroll_factor=2):
            column = k * K + kk
            x = tl.load(
                tile
                + (column[None, :] // SLAB) * (M * SLAB)
                + row_offsets[:, None] * SLAB
                + column[None, :] % SLAB
            )
            base = panel + k * (2 * N * K)
            gate_weight = _load_mm16_weights(base, K, N)
            up_weight = _load_mm16_weights(base + N * K, K, N)
            gate = tl.dot(x, gate_weight, gate)
            up = tl.dot(x, up_weight, up)
    xs = tl.load(a1_scale + input_rows)
    if HAS_SHARED:
        r_soff = expert.to(tl.int64) * (2 * I)
        sh_s = (shared_base + _SHARED_S1_OFF_TL).to(tl.pointer_type(tl.float32))
        s_row = tl.where(is_sh, sh_s, scale + r_soff)
        ws_gate = tl.load(s_row + cols)
        ws_up = tl.load(s_row + I + cols)
    else:
        ws_gate = tl.load(scale + expert * (2 * I) + cols)
        ws_up = tl.load(scale + expert * (2 * I) + I + cols)
    if M >= 32:
        # Fold -log2(e) and -ln(2) into 1D xs (4 regs/thread) so (-log2e)*(-ln2) == 1.0,
        # eliminating 32x 8-byte v_mul_f32_e64 inside exp(-gate) per W1 panel.
        xs_g = xs * (-1.4426950408889634)
        xs_u = xs * (-0.6931471805599453)
        ng = tl.maximum(gate * xs_g[:, None] * ws_gate[None, :], -14.426950408889634)
        nu = tl.minimum(
            6.931471805599453,
            tl.maximum(-6.931471805599453, up * xs_u[:, None] * ws_up[None, :]),
        )
        denominator = 1.0 + tl.math.exp2(ng)
        reciprocal = tl.inline_asm_elementwise(
            "v_rcp_f32 $0, $1",
            constraints="=v,v",
            args=[denominator],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        z = (ng * nu) * reciprocal
    else:
        gate = tl.minimum(gate * xs[:, None] * ws_gate[None, :], 10.0)
        up = tl.minimum(10.0, tl.maximum(-10.0, up * xs[:, None] * ws_up[None, :]))
        # Fast-math SwiGLU epilogue: form numerator before reciprocal multiply.
        denominator = 1.0 + tl.exp(-gate)
        reciprocal = tl.inline_asm_elementwise(
            "v_rcp_f32 $0, $1",
            constraints="=v,v",
            args=[denominator],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        z = (gate * up) * reciprocal
    return z, tl.max(tl.abs(z), 1)


@triton.jit
def _fast_rcp_f32(x):
    return tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1",
        constraints="=v,v",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(
    do_not_specialize=["TOKENS", "CAP_TOKENS"],
    do_not_specialize_on_alignment=["TOKENS", "CAP_TOKENS"],
)
def _persistent_fp8_megamoe(
    w1,
    s1,
    w2,
    s2,
    shared_base,
    peer_a,
    peer_s,
    peer_partial,
    peer_flags,
    partials,
    active_ids,
    mixing,
    output,
    counts,
    ends,
    tickets,
    routes,
    a1,
    a1_scale,
    activation,
    peaks,
    a2,
    a2_scale,
    released,
    rank_released,
    status,
    epoch_ptr,
    send_counts,
    count_peers,
    received,
    inbox,
    input_ready,
    q2_ready,
    ring_ready,
    ring_retired,
    w1_mask,
    block_retired,
    w1_piece_mask,
    w1_piece_peaks,
    token_arrived_peers,
    w2_block_done,
    PE: tl.constexpr,
    WORLD: tl.constexpr,
    WORLD_POW2: tl.constexpr,
    NCTA: tl.constexpr,
    LIMIT: tl.constexpr,
    TOKENS,
    CAP_TOKENS,
    COMPACT: tl.constexpr,
    BITMAP_STRIDE: tl.constexpr,
    WHOLE_TOKEN: tl.constexpr,
    E: tl.constexpr,
    EXPERTS: tl.constexpr,
    EPAD: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    TOP: tl.constexpr,
    M: tl.constexpr,
    W1K: tl.constexpr,
    W2K: tl.constexpr,
    W2N: tl.constexpr,
    GROUP: tl.constexpr,
    OUTPUT_SCALE: tl.constexpr,
    RING_SLOTS: tl.constexpr,
    COMBINE_WIDTH: tl.constexpr = 512,
    HAS_SHARED: tl.constexpr = False,
):
    GATHER_ROWS: tl.constexpr = 8 if GROUP == 128 else 16
    DISPATCH: tl.constexpr = (
        32
        if (M == 16 and COMPACT and RING_SLOTS >= 256)
        else (16 if (M == 16 and COMPACT) else 8)
    )
    tl.static_assert(RING_SLOTS >= DISPATCH and RING_SLOTS % DISPATCH == 0)
    tl.static_assert(NCTA > DISPATCH and NCTA >= WORLD and WORLD == 8)
    GROUPS: tl.constexpr = I // GROUP
    PARTS: tl.constexpr = GROUP // 128
    SHARE_PROJECTION: tl.constexpr = GROUP == 384
    PIECES: tl.constexpr = PARTS if SHARE_PROJECTION else 1
    JOBS: tl.constexpr = GROUPS * PIECES
    EARLY_W2: tl.constexpr = (
        96
        if (M == 16 and COMPACT and BITMAP_STRIDE >= 2)
        else (
            (80 if GROUP == 384 else 64)
            if HAS_SHARED
            else (112 if GROUP == 384 else 64)
        )
    )
    tl.static_assert(2 * DISPATCH + EARLY_W2 <= NCTA)
    FULL: tl.constexpr = (1 << GROUPS) - 1
    ROUTE_SHIFT: tl.constexpr = _ROUTE_SLOT_SHIFT_TL
    ROUTE_MASK: tl.constexpr = _ROUTE_SLOT_MASK_TL
    RANK_SLOTS = TOKENS * TOP
    tl.static_assert(GROUP % 128 == 0 and I % GROUP == 0 and GROUPS < 32)
    epoch = tl.load(epoch_ptr)
    if (epoch <= 0) | (tl.load(status) != 0):
        tl.atomic_xchg(status, 1, sem="release", scope="sys")
        _fill_output_nan(output, TOKENS, H, 512)
        return

    # Dynamic role claim: the earliest CTAs scheduled onto CUs claim leader,
    # interleaved Dispatch/W1 roles, and finally EARLY_W2 so forward progress
    # never requires 100% grid co-residency.
    role_id = _cta_atomic_add(tickets + 4, 1)
    cur_parity = epoch & 1
    prev_parity = cur_parity ^ 1
    local_token_arrived = _peer_i32_ptr(token_arrived_peers, PE)
    pre_p0_sh: tl.constexpr = HAS_SHARED
    tl.static_assert((not pre_p0_sh) or (EARLY_W2 > 0))
    if pre_p0_sh:
        _pre_disp = (role_id < 2 * DISPATCH) & ((role_id & 1) == 0)
        _pre_ew2 = (EARLY_W2 > 0) & (role_id >= NCTA - EARLY_W2)
        p1_synced = _pre_disp | _pre_ew2
        ok = tl.full((), True, tl.int1)
    else:
        p1_synced = True
    if pre_p0_sh and (not p1_synced):
        pass
    elif role_id == 0:
        local_flags = _peer_i32_ptr(peer_flags, PE)
        peers = tl.arange(0, WORLD_POW2)
        live = peers < WORLD
        observed = tl.atomic_add(
            local_flags + peers,
            0,
            mask=live,
            sem="acquire",
            scope="sys",
        )
        minimum = tl.min(tl.where(live, observed, epoch), axis=0)
        aborted = tl.max(
            tl.where(live & (observed == -epoch), 1, 0),
            axis=0,
        )
        spins = 0
        while (minimum < epoch) & (aborted == 0) & (spins < LIMIT):
            observed = tl.atomic_add(
                local_flags + peers,
                0,
                mask=live,
                sem="acquire",
                scope="sys",
            )
            minimum = tl.min(tl.where(live, observed, epoch), axis=0)
            aborted = tl.max(
                tl.where(live & (observed == -epoch), 1, 0),
                axis=0,
            )
            spins += 1
        peers_ready = (minimum >= epoch) & (aborted == 0)
        if peers_ready:
            # All 8 ranks have exited epoch-1 and published epoch's inputs;
            # in COMPACT mode defer prev_parity clear off the P0 wake-up path.
            if not COMPACT:
                experts = tl.arange(0, EPAD)
                sources = tl.arange(0, WORLD)
                source_base = tl.load(count_peers + sources).to(
                    tl.pointer_type(tl.int32)
                )
                remote_count = tl.load(
                    source_base[None, :]
                    + cur_parity * EXPERTS
                    + PE * E
                    + experts[:, None],
                    experts[:, None] < E,
                    0,
                )
                tl.store(
                    received + experts[:, None] * WORLD + sources[None, :],
                    remote_count,
                    experts[:, None] < E,
                )
                count = tl.sum(remote_count, 1)
                tl.store(counts + experts, count, experts < E)
                prefix = tl.cumsum(tl.cdiv(count, M), 0)
                tl.store(ends + experts, prefix, experts < E)
                tl.debug_barrier()
        else:
            tl.atomic_xchg(status, 1, sem="release", scope="sys")
            for peer in tl.static_range(0, WORLD):
                remote_flags = _peer_i32_ptr(peer_flags, peer)
                tl.atomic_xchg(remote_flags + PE, -epoch, sem="release", scope="sys")
        decision = _publish_epoch(
            rank_released,
            epoch,
            tl.where(peers_ready, epoch, -epoch),
        )
        ok = decision == epoch
        if not ok:
            tl.atomic_xchg(status, 1, sem="release", scope="sys")
            for peer in tl.static_range(0, WORLD):
                remote_flags = _peer_i32_ptr(peer_flags, peer)
                tl.atomic_xchg(remote_flags + PE, -epoch, sem="release", scope="sys")
    else:
        if role_id == NCTA - 1:
            # Free-ride local_token_arrived[prev_parity] clear on the last EARLY_W2 CTA
            # before P0 spin: strictly consumed before this rank exited epoch-1.
            for t_base in range(0, CAP_TOKENS, 256):
                t_off = t_base + tl.arange(0, 256)
                tl.store(
                    local_token_arrived + prev_parity * CAP_TOKENS + t_off,
                    0,
                    t_off < CAP_TOKENS,
                )
        decision = tl.full((), 0, tl.int32)
        spins = 0
        while (tl.abs(decision) < epoch) & (spins < 4 * LIMIT):
            decision = _cta_atomic_load_sys(rank_released)
            if tl.abs(decision) < epoch:
                tl.inline_asm_elementwise(
                    "s_sleep 1\ns_mov_b32 $0, 0",
                    "=s",
                    [],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
            spins += 1
        if tl.abs(decision) < epoch:
            decision = _publish_epoch(rank_released, epoch, -epoch)
        ok = decision == epoch
        if ok:
            if (role_id == NCTA - 1) and (not COMPACT):
                # All 8 ranks have passed epoch P0 (rank_released == epoch), so no peer
                # can still read prev_parity send_counts (including 0-route experts).
                ex_clr = tl.arange(0, triton.next_power_of_2(EXPERTS))
                tl.store(
                    send_counts + prev_parity * EXPERTS + ex_clr,
                    0,
                    ex_clr < EXPERTS,
                )
        else:
            tl.atomic_xchg(status, 1, sem="release", scope="sys")
    if (not pre_p0_sh) or p1_synced:
        tl.debug_barrier()
        if not ok:
            _fill_output_nan(output, TOKENS, H, 512)
            return

    if COMPACT and ((not pre_p0_sh) or p1_synced):
        # Dynamic work-stealing route bitmap unpack: even 1 resident CTA finishes all E experts.
        words = (RANK_SLOTS + 31) // 32
        cap_words = (CAP_TOKENS * TOP + 31) // 32
        stride: tl.constexpr = BITMAP_STRIDE
        indices = tl.arange(0, WORLD * stride)
        src = indices // stride
        windex = indices % stride
        peer = tl.load(count_peers + src).to(tl.pointer_type(tl.uint32))
        route_bit = tl.arange(0, 32)
        route_flag = tl.full((32,), 1, tl.uint32) << route_bit
        e_more = tl.full((), True, tl.int1)
        while e_more:
            e_idx = _cta_atomic_add(tickets + 6, 1)
            e_more = e_idx < E
            if e_more:
                route_mask = tl.load(
                    peer
                    + 2 * EXPERTS
                    + (cur_parity * EXPERTS + PE * E + e_idx) * cap_words
                    + windex,
                    windex < words,
                    0,
                )
                counts_word = _popc_u32(route_mask)
                total_c = tl.sum(counts_word, 0)
                tl.store(counts + e_idx, total_c)
                if total_c > 0:
                    route_prefix = tl.cumsum(counts_word, 0) - counts_word
                    route_hit = (route_mask[:, None] & route_flag[None, :]) != 0
                    route_prior = _popc_u32(
                        route_mask[:, None] & (route_flag[None, :] - 1)
                    )
                    route_pos = (src[:, None] << ROUTE_SHIFT) | (
                        windex[:, None] * 32 + route_bit[None, :]
                    )
                    tl.store(
                        routes
                        + e_idx * (WORLD * RANK_SLOTS)
                        + route_prefix[:, None]
                        + route_prior,
                        route_pos,
                        route_hit,
                    )
                tl.debug_barrier()
                done_e = tl.atomic_add(tickets + 2, 1, sem="acq_rel", scope="gpu")
                tl.debug_barrier()
                if done_e == E - 1:
                    ex = tl.arange(0, EPAD)
                    load = tl.load(counts + ex, ex < E, 0)
                    eprefix = tl.cumsum(tl.cdiv(load, M), 0)
                    tl.store(ends + ex, eprefix, ex < E)
                    tl.debug_barrier()
                    _publish_epoch(released + 3, epoch, epoch)
        decision = tl.full((), 0, tl.int32)
        spins = 0
        while (tl.abs(decision) < epoch) & (spins < LIMIT):
            decision = _cta_atomic_load_sys(released + 3)
            if tl.abs(decision) < epoch:
                tl.inline_asm_elementwise(
                    "s_sleep 1\ns_mov_b32 $0, 0",
                    "=s",
                    [],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
            spins += 1
        if tl.abs(decision) < epoch:
            decision = _publish_epoch(released + 3, epoch, -epoch)
        ok = decision == epoch
        if not ok:
            tl.atomic_xchg(status, 1, sem="release", scope="sys")
            _fill_output_nan(output, TOKENS, H, 512)
            return

    if pre_p0_sh:
        blocks = tl.load(ends + E - 1, mask=p1_synced, other=0)
    else:
        blocks = tl.load(ends + E - 1)
    running = tl.full((), True, tl.int1)
    # Interleave Dispatch Producers (even role_ids < 2*DISPATCH) with W1 Consumers
    # so any >=2 resident CTAs guarantee simultaneous Producer + Consumer progress.
    is_dispatch = (role_id < 2 * DISPATCH) & ((role_id & 1) == 0)
    is_early_w2 = (EARLY_W2 > 0) & (role_id >= NCTA - EARLY_W2)
    cap_slots = CAP_TOKENS * TOP
    inbox_cur = inbox + ((cur_parity * (E * WORLD * cap_slots)) if (not COMPACT) else 0)
    if is_dispatch:
        d_more = tl.full((), True, tl.int1)
        while d_more & running:
            block = _cta_atomic_add(tickets + 5, 1)
            d_more = block < blocks
            if d_more:
                slot = block % RING_SLOTS
                generation = block // RING_SLOTS + 1
                if COMPACT and M == 16:
                    if block >= RING_SLOTS:
                        running = _role_wait(
                            block_retired + block - RING_SLOTS, epoch, status, LIMIT
                        )
                else:
                    running = _role_wait(
                        ring_retired + slot, generation - 1, status, LIMIT
                    )
                if running:
                    expert, _, _ = _expert_tile(block, counts, ends, E, EPAD, M)
                    first = tl.load(ends + expert - 1, expert > 0, 0)
                    local_begin = (block - first) * M
                    valid_rows = tl.minimum(M, tl.load(counts + expert) - local_begin)
                    _role_gather_source_tile(
                        slot,
                        local_begin,
                        expert,
                        valid_rows,
                        received,
                        inbox_cur,
                        routes,
                        peer_a,
                        peer_s,
                        a1,
                        a1_scale,
                        WORLD,
                        RANK_SLOTS,
                        cap_slots,
                        M,
                        H,
                        TOP,
                        ROWS=GATHER_ROWS,
                        COMPACT_ROUTES=COMPACT,
                    )
                    if SHARE_PROJECTION:
                        g = tl.arange(0, triton.next_power_of_2(GROUPS))
                        tl.store(w1_piece_mask + block * GROUPS + g, 0, g < GROUPS)
                    tl.debug_barrier()
                    if COMPACT and M == 16:
                        tl.atomic_xchg(
                            input_ready + block, epoch, sem="release", scope="gpu"
                        )
                    tl.atomic_xchg(
                        ring_ready + slot, generation, sem="release", scope="gpu"
                    )

    sh_base = (WORLD * RANK_SLOTS) // M + E
    sh_blocks = (TOKENS + M - 1) // M if HAS_SHARED else 0

    if not is_early_w2:
        # Producers join the W1 work-stealing queue after publishing their last input block.
        # Expert #48 (shared) runs FIRST with zero ring_ready wait using a1[RING_SLOTS + sh_b],
        # sharing the exact unmodified _role_w1_panel / _gate_up_dot MFMA loop (zero spill).
        w1_experts = tl.arange(0, EPAD)
        if pre_p0_sh:
            w1_ends = tl.load(ends + w1_experts, (w1_experts < E) & p1_synced, 0)
        else:
            w1_ends = tl.load(ends + w1_experts, w1_experts < E, 0)
        sh_w1_tasks = sh_blocks * JOBS
        total_w1_tasks = sh_w1_tasks + blocks * JOBS
        task = tl.full((), 0, tl.int32)
        w1_more = tl.full((), True, tl.int1)
        while w1_more & running:
            task = _cta_atomic_add(tickets + 1, 1)
            if pre_p0_sh:
                if (not p1_synced) and (task >= sh_w1_tasks):
                    d0 = _cta_atomic_load_sys(rank_released)
                    sp0 = 0
                    while (tl.abs(d0) < epoch) & (sp0 < 4 * LIMIT):
                        tl.inline_asm_elementwise(
                            "s_sleep 2\ns_mov_b32 $0, 0",
                            "=s",
                            [],
                            dtype=tl.int32,
                            is_pure=False,
                            pack=1,
                        )
                        d0 = _cta_atomic_load_sys(rank_released)
                        sp0 += 1
                    if tl.abs(d0) < epoch:
                        d0 = _publish_epoch(rank_released, epoch, -epoch)
                    if d0 != epoch:
                        tl.atomic_xchg(status, 1, sem="release", scope="sys")
                        running = tl.full((), False, tl.int1)
                    if COMPACT and running:
                        d1 = _cta_atomic_load_sys(released + 3)
                        sp1 = 0
                        while (tl.abs(d1) < epoch) & (sp1 < LIMIT):
                            tl.inline_asm_elementwise(
                                "s_sleep 2\ns_mov_b32 $0, 0",
                                "=s",
                                [],
                                dtype=tl.int32,
                                is_pure=False,
                                pack=1,
                            )
                            d1 = _cta_atomic_load_sys(released + 3)
                            sp1 += 1
                        if tl.abs(d1) < epoch:
                            d1 = _publish_epoch(released + 3, epoch, -epoch)
                        if d1 != epoch:
                            tl.atomic_xchg(status, 1, sem="release", scope="sys")
                            running = tl.full((), False, tl.int1)
                    tl.debug_barrier()
                    if running:
                        blocks = tl.load(ends + E - 1)
                        w1_ends = tl.load(ends + w1_experts, w1_experts < E, 0)
                        total_w1_tasks = sh_w1_tasks + blocks * JOBS
                        p1_synced = tl.full((), True, tl.int1)
            w1_more = running & (task < total_w1_tasks)
            if w1_more:
                is_sh_w1 = HAS_SHARED and (task < sh_w1_tasks)
                if is_sh_w1:
                    SH_CLEN: tl.constexpr = 8 if M >= 32 else 4
                    c_id = task // (SH_CLEN * JOBS)
                    c_base = c_id * SH_CLEN
                    c_len = tl.minimum(SH_CLEN, sh_blocks - c_base)
                    c_off = task - c_id * (SH_CLEN * JOBS)
                    sh_b = c_base + c_off % c_len
                    group = c_off // c_len
                    piece = group % PIECES
                    group = group // PIECES
                    block = sh_base + sh_b
                    slot = RING_SLOTS + sh_b
                    generation = tl.full((), 0, tl.int32)
                    expert = tl.full((), E, tl.int32)
                    valid_limit = TOKENS - sh_b * M
                else:
                    r_task = task - sh_w1_tasks
                    block, group = r_task // JOBS, r_task % JOBS
                    tl.static_assert(RING_SLOTS % 2 == 0)
                    expert = tl.sum(
                        ((block >= w1_ends) & (w1_experts < E)).to(tl.int32), 0
                    )
                    first = tl.load(ends + expert - 1, expert > 0, 0)
                    end = tl.load(ends + expert)
                    window = block // RING_SLOTS * RING_SLOTS
                    start = tl.maximum(first, window)
                    stop = tl.minimum(end, window + RING_SLOTS)
                    offset = r_task - start * JOBS
                    extent = stop - start
                    if extent == 2:
                        block = start + (offset & 1)
                        group = offset >> 1
                    elif extent > 2:
                        c_id = offset // (8 * JOBS)
                        c_base = start + c_id * 8
                        c_len = tl.minimum(8, stop - c_base)
                        c_off = offset - c_id * (8 * JOBS)
                        block = c_base + c_off % c_len
                        group = c_off // c_len
                    piece = group % PIECES
                    group = group // PIECES
                    slot = block % RING_SLOTS
                    generation = block // RING_SLOTS + 1
                    if M == 16 and COMPACT:
                        running = _role_wait(input_ready + block, epoch, status, LIMIT)
                    else:
                        running = _role_wait(
                            ring_ready + slot, generation, status, LIMIT
                        )
                    valid_limit = tl.load(counts + expert) - (block - first) * M
                if running:
                    valid = tl.arange(0, M) < valid_limit
                    group_ready = tl.full((), True, tl.int1)
                    if SHARE_PROJECTION:
                        tl.static_assert(PIECES == PARTS)
                        self_panel = group * PARTS + piece
                        z_self, p_self = _role_w1_panel(
                            slot,
                            self_panel,
                            expert,
                            a1,
                            a1_scale,
                            w1,
                            s1,
                            shared_base,
                            H,
                            I,
                            M,
                            128,
                            W1K,
                            E_ROUTED=E,
                            HAS_SHARED=HAS_SHARED,
                        )
                        rows = block * M + tl.arange(0, M)
                        slot_rows = slot * M + tl.arange(0, M)
                        other_mask = ((1 << PIECES) - 1) ^ (1 << piece)
                        tl.debug_barrier()
                        seen = tl.atomic_add(
                            w1_piece_mask + block * GROUPS + group,
                            0,
                            sem="relaxed",
                            scope="gpu",
                        )
                        tl.debug_barrier()
                        if (seen & other_mask) == other_mask:
                            old = tl.atomic_or(
                                w1_piece_mask + block * GROUPS + group,
                                1 << piece,
                                sem="acq_rel",
                                scope="gpu",
                            )
                            tl.debug_barrier()
                            if old & (1 << piece):
                                tl.atomic_or(status, 4, sem="acq_rel", scope="sys")
                            group_ready = (old | (1 << piece)) == (1 << PIECES) - 1
                        else:
                            self_cols = self_panel * 128 + tl.arange(0, 128)
                            tl.store(
                                activation
                                + slot_rows[:, None] * I
                                + self_cols[None, :],
                                z_self,
                                valid[:, None],
                            )
                            tl.store(
                                w1_piece_peaks + slot_rows * (I // 128) + self_panel,
                                p_self,
                                valid,
                            )
                            tl.debug_barrier()
                            old = tl.atomic_or(
                                w1_piece_mask + block * GROUPS + group,
                                1 << piece,
                                sem="acq_rel",
                                scope="gpu",
                            )
                            tl.debug_barrier()
                            if old & (1 << piece):
                                tl.atomic_or(status, 4, sem="acq_rel", scope="sys")
                            group_ready = (old | (1 << piece)) == (1 << PIECES) - 1
                        if group_ready:
                            if M == 64 and PARTS == 3:
                                o0 = tl.where(piece == 0, 1, 0)
                                o1 = tl.where(piece == 2, 1, 2)
                                pbase = (
                                    w1_piece_peaks
                                    + slot_rows * (I // 128)
                                    + group * PARTS
                                )
                                p0 = tl.load(pbase + o0, valid, 0.0)
                                p1 = tl.load(pbase + o1, valid, 0.0)
                                act_base = activation + slot_rows[:, None] * I
                                a2_base = a2 + rows[:, None] * I
                                c0 = group * GROUP + o0 * 128 + tl.arange(0, 128)
                                v0 = tl.load(
                                    act_base + c0[None, :], valid[:, None], 0.0
                                )
                                peak = tl.where(
                                    valid,
                                    tl.maximum(
                                        tl.maximum(p_self, 1.0e-4), tl.maximum(p0, p1)
                                    ),
                                    1.0e-4,
                                )
                                inv448 = 448.0 * _fast_rcp_f32(peak[:, None])
                                tl.store(
                                    a2_scale + rows * GROUPS + group,
                                    peak * (1.0 / 448.0),
                                )
                                self_cols = self_panel * 128 + tl.arange(0, 128)
                                v_self = tl.where(
                                    valid[:, None],
                                    z_self.to(tl.bfloat16).to(tl.float32),
                                    0.0,
                                )
                                q_self = tl.minimum(
                                    448.0, tl.maximum(-448.0, v_self * inv448)
                                )
                                tl.store(
                                    a2_base + self_cols[None, :],
                                    q_self.to(tl.float8e4nv),
                                )
                                c1 = group * GROUP + o1 * 128 + tl.arange(0, 128)
                                v1 = tl.load(
                                    act_base + c1[None, :], valid[:, None], 0.0
                                )
                                q0 = tl.minimum(
                                    448.0,
                                    tl.maximum(-448.0, v0.to(tl.float32) * inv448),
                                )
                                tl.store(a2_base + c0[None, :], q0.to(tl.float8e4nv))
                                q1 = tl.minimum(
                                    448.0,
                                    tl.maximum(-448.0, v1.to(tl.float32) * inv448),
                                )
                                tl.store(a2_base + c1[None, :], q1.to(tl.float8e4nv))
                            else:
                                peak = tl.where(
                                    valid, tl.maximum(p_self, 1.0e-4), 1.0e-4
                                )
                                for sub in tl.static_range(PARTS):
                                    if sub != piece:
                                        p = tl.load(
                                            w1_piece_peaks
                                            + slot_rows * (I // 128)
                                            + group * PARTS
                                            + sub,
                                            valid,
                                            0.0,
                                        )
                                        peak = tl.maximum(peak, p)
                                inv = _fast_rcp_f32(peak[:, None])
                                self_cols = self_panel * 128 + tl.arange(0, 128)
                                v_self = tl.where(
                                    valid[:, None],
                                    z_self.to(tl.bfloat16).to(tl.float32),
                                    0.0,
                                )
                                q_self = tl.minimum(
                                    448.0,
                                    tl.maximum(-448.0, (v_self * 448.0) * inv),
                                )
                                tl.store(
                                    a2 + rows[:, None] * I + self_cols[None, :],
                                    q_self.to(tl.float8e4nv),
                                )
                                for sub in tl.static_range(PARTS):
                                    if sub != piece:
                                        cols = (
                                            group * GROUP
                                            + sub * 128
                                            + tl.arange(0, 128)
                                        )
                                        v = tl.load(
                                            activation
                                            + slot_rows[:, None] * I
                                            + cols[None, :],
                                            valid[:, None],
                                            0.0,
                                        )
                                        q = tl.minimum(
                                            448.0,
                                            tl.maximum(
                                                -448.0, (v.to(tl.float32) * 448.0) * inv
                                            ),
                                        )
                                        tl.store(
                                            a2 + rows[:, None] * I + cols[None, :],
                                            q.to(tl.float8e4nv),
                                        )
                                tl.store(
                                    a2_scale + rows * GROUPS + group,
                                    peak * (1.0 / 448.0),
                                )
                    else:
                        tl.static_assert(PARTS == 1)
                        value, peak = _role_w1_panel(
                            slot,
                            group,
                            expert,
                            a1,
                            a1_scale,
                            w1,
                            s1,
                            shared_base,
                            H,
                            I,
                            M,
                            128,
                            W1K,
                            E_ROUTED=E,
                            HAS_SHARED=HAS_SHARED,
                        )
                        peak = tl.where(valid, tl.maximum(peak, 1.0e-4), 1.0e-4)
                        rows = block * M + tl.arange(0, M)
                        cols = group * 128 + tl.arange(0, 128)
                        value = tl.where(valid[:, None], value, 0.0)
                        quantized = value * (448.0 * _fast_rcp_f32(peak[:, None]))
                        tl.store(
                            a2 + rows[:, None] * I + cols[None, :],
                            tl.minimum(448.0, tl.maximum(-448.0, quantized)).to(
                                tl.float8e4nv
                            ),
                        )
                        tl.store(a2_scale + rows * GROUPS + group, peak * (1.0 / 448.0))
                    if group_ready:
                        tl.debug_barrier()
                        if M == 16 and COMPACT:
                            tl.atomic_xchg(
                                w1_piece_mask + block * GROUPS + group,
                                epoch,
                                sem="release",
                                scope="sys",
                            )
                        bit = 1 << group
                        consumed = tl.atomic_or(
                            w1_mask + block, bit, sem="acq_rel", scope="gpu"
                        )
                        tl.debug_barrier()
                        if consumed & bit:
                            tl.atomic_or(status, 4, sem="acq_rel", scope="sys")
                        if ((consumed | bit) == FULL) & ((consumed & bit) == 0):
                            if not is_sh_w1:
                                if M == 16 and COMPACT:
                                    tl.atomic_xchg(
                                        block_retired + block,
                                        epoch,
                                        sem="release",
                                        scope="gpu",
                                    )
                                tl.atomic_xchg(
                                    ring_retired + slot,
                                    generation,
                                    sem="release",
                                    scope="gpu",
                                )
                            if not (GROUP == 128 and M == 16):
                                rr = block * M + tl.arange(0, M)
                                gg = tl.arange(0, triton.next_power_of_2(GROUPS))
                                ss = a2_scale + rr[:, None] * GROUPS
                                current_sf = tl.load(
                                    ss + gg[None, :], gg[None, :] < GROUPS, 1.0
                                )
                                previous_sf = tl.load(
                                    ss + tl.maximum(gg - 1, 0)[None, :],
                                    gg[None, :] < GROUPS,
                                    1.0,
                                )
                                ratio = previous_sf * _fast_rcp_f32(current_sf)
                                if GROUP == 128:
                                    last_sf = tl.load(ss + GROUPS - 1)
                                    address = (
                                        peaks
                                        + block * M * GROUPS
                                        + tl.arange(0, M)[:, None]
                                        + gg[None, :] * M
                                    )
                                    tl.store(
                                        address,
                                        tl.where(gg[None, :] == 0, last_sf, ratio),
                                        gg[None, :] < GROUPS,
                                    )
                                else:
                                    tl.store(
                                        peaks + rr[:, None] * GROUPS + gg[None, :],
                                        ratio,
                                        (gg[None, :] > 0) & (gg[None, :] < GROUPS),
                                    )
                                tl.debug_barrier()
                            tl.atomic_xchg(
                                q2_ready + block, epoch, sem="release", scope="gpu"
                            )

    panels: tl.constexpr = H // W2N
    expert_lanes = tl.arange(0, EPAD)
    expert_ends = tl.load(ends + expert_lanes, expert_lanes < E, 0)
    sh_w2_jobs = sh_blocks * panels
    total_w2_jobs = sh_w2_jobs + blocks * panels
    job = tl.full((), 0, tl.int32)
    w2_more = tl.full((), True, tl.int1)
    while w2_more & running:
        job = _cta_atomic_add(tickets, 1)
        w2_more = job < total_w2_jobs
        if w2_more:
            is_sh_w2 = HAS_SHARED and (job < sh_w2_jobs)
            if is_sh_w2:
                if sh_blocks == 1:
                    sh_b, panel = tl.full((), 0, tl.int32), job
                elif sh_blocks == 2:
                    sh_b = job & 1
                    panel = job >> 1
                else:
                    c_id = job // (8 * panels)
                    c_base = c_id * 8
                    c_len = tl.minimum(8, sh_blocks - c_base)
                    c_off = job - c_id * (8 * panels)
                    sh_b = c_base + c_off % c_len
                    panel = c_off // c_len
                block = sh_base + sh_b
                expert = tl.full((), E, tl.int32)
                local_begin = sh_b * M
                live_rows = TOKENS - local_begin
            else:
                r_job = job - sh_w2_jobs
                block, panel = r_job // panels, r_job % panels
                expert = tl.sum(
                    ((block >= expert_ends) & (expert_lanes < E)).to(tl.int32), 0
                )
                first = tl.load(ends + expert - 1, expert > 0, 0)
                block_count = tl.load(ends + expert) - first
                ticket_in_expert = r_job - first * panels
                if block_count == 1:
                    block, panel = first, ticket_in_expert
                elif block_count == 2:
                    block = first + (ticket_in_expert & 1)
                    panel = ticket_in_expert >> 1
                else:
                    c_id = ticket_in_expert // (8 * panels)
                    c_base = first + c_id * 8
                    c_len = tl.minimum(8, first + block_count - c_base)
                    c_off = ticket_in_expert - c_id * (8 * panels)
                    block = c_base + c_off % c_len
                    panel = c_off // c_len
                local_begin = (block - first) * M
                live_rows = tl.load(counts + expert) - local_begin
            if M == 16 and COMPACT:
                running = _acquire_route_groups(
                    w1_piece_mask, block, epoch, status, LIMIT
                )
            else:
                running = _role_wait(q2_ready + block, epoch, status, LIMIT)
            if running:
                if M == 32:
                    _w2_return_tile(
                        expert,
                        panel,
                        local_begin,
                        block * M,
                        live_rows,
                        routes,
                        a2,
                        a2_scale,
                        peaks,
                        w2,
                        s2,
                        shared_base,
                        peer_partial,
                        RANK_SLOTS,
                        H,
                        I,
                        GROUP,
                        32,
                        W2N,
                        W2K,
                        8,
                        PE=PE,
                        E_ROUTED=E,
                        HAS_SHARED=HAS_SHARED,
                        M32_FAST=True,
                    )
                elif live_rows <= 32:
                    _w2_return_tile(
                        expert,
                        panel,
                        local_begin,
                        block * M,
                        live_rows,
                        routes,
                        a2,
                        a2_scale,
                        peaks,
                        w2,
                        s2,
                        shared_base,
                        peer_partial,
                        RANK_SLOTS,
                        H,
                        I,
                        GROUP,
                        min(M, 32),
                        W2N,
                        W2K,
                        8,
                        PE=PE,
                        E_ROUTED=E,
                        HAS_SHARED=HAS_SHARED,
                    )
                else:
                    _w2_return_tile(
                        expert,
                        panel,
                        local_begin,
                        block * M,
                        live_rows,
                        routes,
                        a2,
                        a2_scale,
                        peaks,
                        w2,
                        s2,
                        shared_base,
                        peer_partial,
                        RANK_SLOTS,
                        H,
                        I,
                        GROUP,
                        M,
                        W2N,
                        W2K,
                        8,
                        PE=PE,
                        E_ROUTED=E,
                        HAS_SHARED=HAS_SHARED,
                    )
                tl.inline_asm_elementwise(
                    "s_waitcnt vmcnt(0)\ns_mov_b32 $0, 0",
                    "=s,~{memory}",
                    [],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
                tl.debug_barrier()
                # Keep scope="sys" on w2_block_done and local_token_arrived:
                # gfx938 emits identical ISA for gpu vs sys here (0 cost), while
                # w2_block_done bridges cross-CTA remote partial stores and
                # local_token_arrived is concurrently incremented by remote
                # scope="sys" routed arrivals on the exact same memory address.
                done_panels = tl.atomic_add(
                    w2_block_done + block, 1, sem="acq_rel", scope="sys"
                )
                tl.debug_barrier()
                if done_panels == panels - 1:
                    sig_lane = tl.arange(0, M)
                    sig_valid = sig_lane < live_rows
                    if is_sh_w2:
                        tl.atomic_add(
                            local_token_arrived
                            + cur_parity * CAP_TOKENS
                            + local_begin
                            + sig_lane,
                            1,
                            mask=sig_valid,
                            sem="release",
                            scope="sys",
                        )
                    else:
                        sig_route = tl.load(
                            routes
                            + expert * (WORLD * RANK_SLOTS)
                            + local_begin
                            + sig_lane,
                            sig_valid,
                            0,
                        )
                        sig_rank = sig_route >> ROUTE_SHIFT
                        sig_tok = (sig_route & ROUTE_MASK) // TOP
                        sig_arr = tl.load(token_arrived_peers + sig_rank).to(
                            tl.pointer_type(tl.int32)
                        )
                        tl.atomic_add(
                            sig_arr + cur_parity * CAP_TOKENS + sig_tok,
                            1,
                            mask=sig_valid,
                            sem="release",
                            scope="sys",
                        )

    if not running:
        _fill_output_nan(output, TOKENS, H, 512)
        return
    # Per-token arrival-driven combine without a full-grid barrier:
    # any free CTA dynamically claims arrived tokens and slices along H.
    _arrival_combine_1d(
        local_token_arrived,
        cur_parity,
        tickets + 3,
        status,
        LIMIT,
        partials,
        active_ids,
        mixing,
        output,
        TOKENS,
        CAP_TOKENS,
        H,
        TOP,
        EXPERTS,
        COMBINE_WIDTH,
        OUTPUT_SCALE,
        WHOLE_TOKEN=WHOLE_TOKEN,
        HAS_SHARED=HAS_SHARED,
    )


@triton.jit
def _w2_return_tile(
    expert,
    tile,
    local_begin,
    storage_begin,
    live_rows,
    routes,
    a2,
    scales,
    ratios,
    w,
    w_scale,
    shared_base,
    peers,
    RANK_SLOTS,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    COMPUTE_M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    RETURN_WIDTH: tl.constexpr,
    PE: tl.constexpr = 0,
    E_ROUTED: tl.constexpr = 48,
    HAS_SHARED: tl.constexpr = False,
    M32_FAST: tl.constexpr = False,
):
    groups: tl.constexpr = I // GROUP
    tiles: tl.constexpr = H // N
    route_shift: tl.constexpr = _ROUTE_SLOT_SHIFT_TL
    route_mask: tl.constexpr = _ROUTE_SLOT_MASK_TL
    capacity = RANK_SLOTS * 8
    tl.static_assert(K == 128 and N == 128 and groups % 2 == 0)
    lane = tl.arange(0, COMPUTE_M)
    rows = storage_begin + lane
    local_row = local_begin + lane
    valid = lane < live_rows
    cols = tile * N + tl.arange(0, N)
    kk = tl.arange(0, K)
    a = a2 + rows[:, None] * I + kk[None, :]
    if HAS_SHARED:
        is_sh_w = expert == E_ROUTED
        r_off = (expert.to(tl.int64) * tiles + tile.to(tl.int64)) * (N * I)
        sh_panel = (shared_base + _SHARED_W2_OFF_TL + tile.to(tl.int64) * (N * I)).to(
            tl.pointer_type(tl.float8e4nv)
        )
        panel = tl.where(is_sh_w, sh_panel, w + r_off)
    else:
        panel = w + (expert.to(tl.int64) * tiles + tile) * (N * I)
    packed_k: tl.constexpr = 128
    stride: tl.constexpr = N * packed_k
    acc = tl.full((COMPUTE_M, N), 0.0, tl.float32)
    row_scales = scales + rows * groups
    rcol = tl.arange(0, 2)
    if M32_FAST and GROUP == 384:
        tl.static_assert(GROUP // K == 3 and groups == 6)
        for batch in tl.static_range(3):
            gcol = batch * 2 + rcol
            rp = ratios + rows[:, None] * groups + gcol[None, :]
            if batch == 0:
                packed_ratios = tl.load(
                    rp, (rcol[None, :] < 2) & (gcol[None, :] > 0), 1.0
                )
            else:
                packed_ratios = tl.load(rp, rcol[None, :] < 2, 1.0)
            r0, r1 = tl.split(packed_ratios)
            for sub in tl.static_range(2):
                group = batch * 2 + sub
                ratio = r0 if sub == 0 else r1
                if group > 0:
                    acc = acc * ratio[:, None]
                if batch < 2 or sub == 0:
                    for piece in tl.static_range(3):
                        k = group * GROUP + piece * K
                        a_tile = tl.load(a + k)
                        weight = _load_mm16_weights(panel + (k // K) * stride, K, N)
                        acc = tl.dot(a_tile, weight, acc)
        k15 = 5 * GROUP
        a_tile = tl.load(a + k15)
        weight = _load_mm16_weights(panel + (k15 // K) * stride, K, N)
        acc = tl.dot(a_tile, weight, acc)
        k16 = 5 * GROUP + K
        a_tile = tl.load(a + k16)
        weight = _load_mm16_weights(panel + (k16 // K) * stride, K, N)
        if HAS_SHARED:
            is_sh = expert == E_ROUTED
            r_route = tl.load(
                routes + expert * capacity + local_row, valid & (not is_sh), 0
            )
            route_h = tl.where(
                is_sh, (PE << route_shift) | (RANK_SLOTS + local_row), r_route
            )
        else:
            route_h = tl.load(routes + expert * capacity + local_row, valid, 0)
        acc = tl.dot(a_tile, weight, acc)
        k17 = 5 * GROUP + 2 * K
        a_tile = tl.load(a + k17)
        weight = _load_mm16_weights(panel + (k17 // K) * stride, K, N)
        final_scale_h = tl.load(row_scales + groups - 1)
        if HAS_SHARED:
            r_wsoff = expert.to(tl.int64) * H
            sh_ws = (shared_base + _SHARED_S2_OFF_TL).to(tl.pointer_type(tl.float32))
            ws_h = tl.load(tl.where(is_sh_w, sh_ws, w_scale + r_wsoff) + cols)
        else:
            ws_h = tl.load(w_scale + expert * H + cols)
        mapped_h = tl.load(peers + (route_h >> route_shift))
        acc = tl.dot(a_tile, weight, acc)
    else:
        for batch in range(groups // 2):
            gcol = batch * 2 + rcol
            if GROUP == 128 and COMPUTE_M == 16:
                sf0 = tl.load(row_scales + batch * 2)
                sf1 = tl.load(row_scales + batch * 2 + 1)
                previous = tl.load(row_scales + tl.maximum(batch * 2 - 1, 0))
                r0 = previous * _fast_rcp_f32(sf0)
                r1 = sf0 * _fast_rcp_f32(sf1)
            else:
                if GROUP == 128:
                    rp = (
                        ratios
                        + storage_begin * groups
                        + gcol[None, :] * COMPUTE_M
                        + lane[:, None]
                    )
                else:
                    rp = ratios + rows[:, None] * groups + gcol[None, :]
                packed_ratios = tl.load(
                    rp, (rcol[None, :] < 2) & (gcol[None, :] > 0), 1.0
                )
                r0, r1 = tl.split(packed_ratios)
            for sub in tl.static_range(2):
                group = batch * 2 + sub
                ratio = r0 if sub == 0 else r1
                if group > 0:
                    acc = acc * ratio[:, None]
                for piece in tl.static_range(GROUP // K):
                    k = group * GROUP + piece * K
                    a_tile = tl.load(a + k)
                    weight = _load_mm16_weights(panel + (k // K) * stride, K, N)
                    acc = tl.dot(a_tile, weight, acc)
    if M32_FAST and GROUP == 384:
        total_acc = acc * final_scale_h[:, None]
        ws = ws_h
        route = route_h
        mapped = mapped_h
        slot = route & route_mask
        launched = total_acc * ws[None, :]
    else:
        if GROUP == 128 and COMPUTE_M == 16:
            final_scale = tl.load(row_scales + groups - 1)
        elif GROUP == 128:
            final_scale = tl.load(ratios + storage_begin * groups + lane)
        else:
            final_scale = tl.load(row_scales + groups - 1)
        total_acc = acc * final_scale[:, None]
        if HAS_SHARED:
            r_wsoff = expert.to(tl.int64) * H
            sh_ws = (shared_base + _SHARED_S2_OFF_TL).to(tl.pointer_type(tl.float32))
            ws_row = tl.where(is_sh_w, sh_ws, w_scale + r_wsoff)
            ws = tl.load(ws_row + cols)
        else:
            ws = tl.load(w_scale + expert * H + cols)
        if HAS_SHARED:
            is_sh = expert == E_ROUTED
            r_route = tl.load(
                routes + expert * capacity + local_row, valid & (not is_sh), 0
            )
            route = tl.where(
                is_sh,
                (PE << route_shift) | (RANK_SLOTS + local_row),
                r_route,
            )
        else:
            route = tl.load(routes + expert * capacity + local_row, valid, 0)
        mapped = tl.load(peers + (route >> route_shift))
        slot = route & route_mask
        launched = total_acc * ws[None, :]
    tl.static_assert(RETURN_WIDTH == 8)
    bits = launched.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    lo16, hi16 = tl.split(tl.reshape(bits, (COMPUTE_M, N // 2, 2)))
    u32 = lo16.to(tl.uint32) | (hi16.to(tl.uint32) << 16)
    lo32, hi32 = tl.split(tl.reshape(u32, (COMPUTE_M, N // 4, 2)))
    u64 = lo32.to(tl.uint64) | (hi32.to(tl.uint64) << 32)
    q0, q1 = tl.split(tl.reshape(u64, (COMPUTE_M, N // 8, 2)))
    w0 = q0.to(tl.uint32)
    w1 = (q0 >> 32).to(tl.uint32)
    w2_u = q1.to(tl.uint32)
    w3 = (q1 >> 32).to(tl.uint32)
    subtiles = tile * (N // 8) + tl.arange(0, N // 8)
    dest = (
        mapped[:, None].to(tl.uint64)
        + (slot[:, None] * H + subtiles[None, :] * 8).to(tl.uint64) * 2
    )
    active = tl.broadcast_to(valid[:, None], (COMPUTE_M, N // 8))
    tl.inline_asm_elementwise(
        """
        v_cmp_ne_u32_e64 s[42:43], 0, $7
        s_and_saveexec_b64 s[44:45], s[42:43]
        v_mov_b32 v36, $1
        v_mov_b32 v37, $2
        v_mov_b32 v32, $3
        v_mov_b32 v33, $4
        v_mov_b32 v34, $5
        v_mov_b32 v35, $6
        global_store_dwordx4 v[36:37], v[32:35], off
        s_mov_b64 exec, s[44:45]
        v_mov_b32 $0, 0
        """,
        "=&v,v,v,v,v,v,v,v,~{s42},~{s43},~{s44},~{s45},~{exec},~{scc},"
        "~{v32},~{v33},~{v34},~{v35},~{v36},~{v37},~{memory}",
        [
            dest.to(tl.uint32),
            (dest >> 32).to(tl.uint32),
            w0,
            w1,
            w2_u,
            w3,
            active.to(tl.uint32),
        ],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


_MEGAMOE_JIT_ENTRIES = (
    _prepare_routed_dispatch,
    _prepare_bitmap_dispatch,
    _persistent_fp8_megamoe,
)
