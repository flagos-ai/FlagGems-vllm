# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes as ct
import functools
from dataclasses import dataclass
from math import isfinite, prod

import torch
import torch.distributed as dist
import triton
import triton.language as tl

_WORLD = 8
_HIDDEN = 5120
_INTERMEDIATE = 2304
_EXPERTS = 384
_LOCAL_EXPERTS = _EXPERTS // _WORLD
_TOP_K = 6
_MAX_TOKENS = 1024
_PROGRAMS = 192
_MAX_SPINS = 2_000_000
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


class _HipIpcSlab:
    def __init__(self, size, device, group):
        self.device = device
        self.group = group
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

    def _free(self):
        if self.base.value is not None:
            _hip_call("hipFree", self.base)
            self.base = ct.c_void_p()

    def close(self):
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            for pointer in self._mapped:
                _hip_call("hipIpcCloseMemHandle", pointer)
            self._mapped.clear()
            self.peer_bases.clear()
            dist.barrier(group=self.group)
            self._free()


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


@dataclass(frozen=True)
class HygonFP8MegaMoEWeights:
    """Prepared expert weights. Construct through the workspace's prepare_weights."""

    _storage: tuple


class HygonFP8MegaMoEWorkspace:
    """Graph-stable storage for a fixed token bucket on eight local gfx938 devices.

    All ranks must construct, warm up, call and close in the same order. Use one
    stream per workspace and keep it and the weights alive until graphs are done.
    The returned BF16 tensor aliases reusable output storage.
    """

    def __init__(self, tokens, *, group=None, device=None):
        if (
            not isinstance(tokens, int)
            or isinstance(tokens, bool)
            or not 1 <= tokens <= _MAX_TOKENS
        ):
            raise ValueError(f"FP8 MegaMoE supports 1..{_MAX_TOKENS} rows per rank")
        if not dist.is_initialized() or dist.get_world_size(group) != _WORLD:
            raise NotImplementedError("FP8 MegaMoE requires a local EP8 process group")
        if not torch.version.hip or not torch.cuda.is_available():
            raise NotImplementedError("FP8 MegaMoE requires BW1101 gfx938")
        current = torch.device("cuda", torch.cuda.current_device())
        if device is None or device == "cuda" or device == torch.device("cuda"):
            device = current
        elif isinstance(device, int):
            device = torch.device("cuda", device)
        else:
            device = torch.device(device)
        if (
            device != current
            or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            != "gfx938"
        ):
            raise NotImplementedError(
                "FP8 MegaMoE requires the current device to be gfx938"
            )

        self.tokens = tokens
        self.device = device
        self.rank = dist.get_rank(group)
        self._block_m = 16 if tokens <= 32 else 32 if tokens <= 256 else 64
        long_m = 128 if tokens > 256 else 64
        if long_m not in (32, 64, 128):
            raise ValueError("Unsupported long-prefill M tile")
        if tokens > 64:
            self._block_m = long_m
        self._quant_group = 128 if tokens <= 32 else 384
        self._w1_warps = 4
        self._w1_k = 64
        self._w1_pack = 1
        if self._w1_pack not in (0, 1, 2):
            raise ValueError("Unknown W1 operand layout")
        self._w1_stages = 1 if tokens > 64 or tokens <= 8 else 2
        self._w2_warps = 4
        self._w2_pack = 1
        if self._w2_pack not in (0, 1, 2):
            raise ValueError("Unknown W2 weight layout")
        self._w2_k = 128 if tokens > 64 or tokens <= 8 else 64
        self._w2_n = 128
        self._w2_stages = 1 if tokens > 64 else 0
        self._w2_m = 64 if tokens > 64 else self._block_m
        if self._w1_k not in (32, 64, 128) or self._w2_k not in (32, 64, 128):
            raise ValueError("Unsupported FP8 K tile")
        if self._w2_n not in (64, 128, 256) or self._quant_group % self._w2_k:
            raise ValueError("Tile dimensions do not divide the product shape")
        route_slots = tokens * _TOP_K
        route_capacity = _WORLD * route_slots
        max_blocks = route_capacity // self._block_m + _LOCAL_EXPERTS
        padded_rows = max_blocks * self._block_m

        i32, f32, bf16, fp8 = (
            torch.int32,
            torch.float32,
            torch.bfloat16,
            torch.float8_e4m3fn,
        )

        def empty(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=device)

        self._return_width = 8 if tokens > 256 else (4 if tokens > 64 else 1)
        if self._return_width not in (1, 2, 4, 8):
            raise ValueError("Invalid BF16 IPC return width")
        self._epoch = torch.zeros(1, dtype=i32, device=device)
        self.sync_status = torch.zeros_like(self._epoch)
        self._output = empty((tokens, _HIDDEN), bf16)
        self._counts = empty((_LOCAL_EXPERTS,), i32)
        self._ends = empty((_LOCAL_EXPERTS,), i32)
        self._w2_ends = empty((_LOCAL_EXPERTS,), i32)
        self._routes = empty((_LOCAL_EXPERTS, route_capacity), i32)
        self._a1 = empty((padded_rows, _HIDDEN), fp8)
        self._a1_scale = empty((padded_rows,), f32)
        activation_dtype = f32 if self._quant_group == 128 else bf16
        self._activation = empty((padded_rows, _INTERMEDIATE), activation_dtype)
        self._a2 = empty((padded_rows, _INTERMEDIATE), fp8)
        self._a2_scale = empty((padded_rows, _INTERMEDIATE // self._quant_group), f32)
        self._activation_peaks = empty((padded_rows, _INTERMEDIATE // 128), f32)
        self._programs = min(_PROGRAMS, max_blocks * (_HIDDEN // 128))

        definitions = (
            ((tokens, _HIDDEN), fp8),
            ((tokens,), f32),
            ((tokens, _TOP_K), i32),
            ((tokens, _TOP_K), f32),
            ((route_slots, _HIDDEN), bf16),
            ((2,), i32),
        )
        offsets = []
        size = 0
        for shape, dtype in definitions:
            size = triton.cdiv(size, 256) * 256
            offsets.append(size)
            size += prod(shape) * dtype.itemsize

        remapped_ids = empty((tokens, _TOP_K), torch.int64)
        slab = _HipIpcSlab(size, device, group)
        try:
            quantized, scales, ids, mixing, partials, flags = (
                slab.view(offset, shape, dtype)
                for offset, (shape, dtype) in zip(offsets, definitions)
            )
            qa_peers, scale_peers, id_peers, _, partial_peers, flag_peers = (
                slab.pointers(offset) if index != 3 else None
                for index, offset in enumerate(offsets)
            )
        except Exception:
            slab.close()
            raise
        self._slab = slab
        self._staging = (quantized, scales, remapped_ids, ids, mixing)
        self._peers = (qa_peers, scale_peers, id_peers, partial_peers, flag_peers)
        self._partials = partials
        self._flags = flags

    def prepare_weights(self, w1, w1_scale, w2, w2_scale):
        """Retain logical [expert, output, input] FP8 weights and FP32 channel scales."""
        if self._slab is None or torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "prepare_weights requires an open workspace outside capture"
            )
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
        # Retain only packed weights and channel scales across token buckets.
        packed_w1 = pack_w1_panels(w1, 64, 1)
        packed_w2 = pack_w2_panels(w2, 128, 128, 1)
        return HygonFP8MegaMoEWeights((packed_w1, w1_scale, packed_w2, w2_scale))

    def close(self):
        """Collectively release mappings after all captured graphs are destroyed."""
        if self._slab is not None:
            self._slab.close()
            self._slab = self._partials = self._flags = None
            self._staging = self._peers = ()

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
        """Compile and load kernels on every rank before the first rendezvous."""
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
        dist.barrier(group=self._slab.group)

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
        def load_kernel(kernel):
            if hasattr(kernel, "result"):
                kernel = kernel.result()
            _ = kernel.run

        def launch(kernel, grid, *args, **options):
            if compile_only:
                load_kernel(kernel.warmup(*args, grid=grid, **options))
            else:
                kernel[grid](*args, **options)

        preparer = prepare_hidden(
            hidden,
            topk_ids,
            topk_weights,
            *self._staging,
            placement=placement,
            device_epoch=self._epoch,
            sync_status=self.sync_status,
            _compile_only=compile_only,
        )
        if compile_only:
            load_kernel(preparer)

        w1, s1, w2, s2 = packed
        peer_a, peer_s, peer_ids, peer_partial, peer_flags = self._peers
        _, _, _, active_ids, mixing = self._staging
        counts, ends, routes = self._counts, self._ends, self._routes
        rank_slots = self.tokens * _TOP_K
        sync = (self._flags, peer_flags, counts, self._epoch, self.sync_status)
        routing = (routes, counts, ends)
        grid = (self._programs,)
        common = dict(
            RANK_SLOTS=rank_slots,
            E=_LOCAL_EXPERTS,
            EPAD=64,
            M=self._block_m,
        )
        launch(
            _rank_fence,
            (1,),
            *sync,
            PHASE=0,
            WORLD=_WORLD,
            E=_LOCAL_EXPERTS,
            LIMIT=_MAX_SPINS,
            EPAD=64,
            num_warps=1,
        )
        launch(
            _route,
            (triton.cdiv(rank_slots, 256), _WORLD),
            peer_ids,
            routes,
            counts,
            self.sync_status,
            PE=self.rank,
            E=_LOCAL_EXPERTS,
            WORLD=_WORLD,
            RANK_SLOTS=rank_slots,
            BLOCK=256,
            num_warps=4,
        )
        launch(
            _expert_layout,
            (1,),
            counts,
            ends,
            self._w2_ends,
            E=_LOCAL_EXPERTS,
            EPAD=64,
            M=self._block_m,
            M2=self._w2_m,
            num_warps=1,
        )
        launch(
            _gather,
            grid,
            *routing,
            peer_a,
            peer_s,
            self._a1,
            self._a1_scale,
            H=_HIDDEN,
            N=256,
            WIDE=self.tokens > 64,
            **common,
            num_warps=4,
        )
        launch(
            _w1 if self.tokens > 64 else _w1_short,
            (1280,) if self.tokens > 64 else grid,
            counts,
            ends,
            self._a1,
            self._a1_scale,
            w1,
            s1,
            self._activation,
            self._activation_peaks,
            H=_HIDDEN,
            I=_INTERMEDIATE,
            E=_LOCAL_EXPERTS,
            EPAD=64,
            M=self._block_m,
            N=128,
            K=self._w1_k,
            WEIGHT_LAYOUT=self._w1_pack,
            num_warps=self._w1_warps,
            num_stages=self._w1_stages,
        )
        launch(
            _quantize_a2,
            grid,
            counts,
            ends,
            self._activation,
            self._activation_peaks,
            self._a2,
            self._a2_scale,
            I=_INTERMEDIATE,
            E=_LOCAL_EXPERTS,
            EPAD=64,
            M=self._block_m,
            GROUP=self._quant_group,
            Q=128,
            num_warps=4,
        )
        launch(
            _w2,
            (512,) if self.tokens > 64 else grid,
            *routing,
            self._w2_ends,
            self._a2,
            self._a2_scale,
            w2,
            s2,
            peer_partial,
            H=_HIDDEN,
            I=_INTERMEDIATE,
            GROUP=self._quant_group,
            N=self._w2_n,
            K=self._w2_k,
            RETURN_WIDTH=self._return_width,
            WEIGHT_LAYOUT=self._w2_pack,
            **dict(common, M=self._w2_m),
            M_LAYOUT=self._block_m,
            num_warps=self._w2_warps,
            num_stages=self._w2_stages or (1 if self._block_m == 64 else 2),
        )
        launch(
            _rank_fence,
            (1,),
            *sync,
            PHASE=1,
            WORLD=_WORLD,
            E=_LOCAL_EXPERTS,
            LIMIT=_MAX_SPINS,
            EPAD=64,
            num_warps=1,
        )
        launch(
            _combine,
            (self.tokens, triton.cdiv(_HIDDEN, 512)),
            self._partials,
            active_ids,
            mixing,
            self._output,
            self.sync_status,
            H=_HIDDEN,
            TOP=_TOP_K,
            E=_EXPERTS,
            N=512,
            OUTPUT_SCALE=output_scale,
            num_warps=4,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def pack_w1_panels(w1, k, mode):
    if mode == 0:
        return w1
    e, gate_and_up, hidden = w1.shape
    intermediate = gate_and_up // 2
    n = 128
    panels = w1.view(torch.uint8).reshape(e, 2, intermediate // n, n, hidden // k, k)
    order = (0, 2, 4, 1, 3, 5) if mode == 1 else (0, 2, 4, 5, 1, 3)
    return panels.permute(order).contiguous().view(w1.dtype)


def pack_w2_panels(w2, k, n, mode):
    if mode == 0:
        return w2
    experts, hidden, intermediate = w2.shape
    panels = w2.view(torch.uint8).reshape(experts, hidden // n, n, intermediate // k, k)
    order = (0, 1, 3, 2, 4) if mode == 1 else (0, 1, 3, 4, 2)
    return panels.permute(order).contiguous().view(w2.dtype)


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
    rows, device = workspace.tokens, workspace.device
    if torch.cuda.current_device() != device.index:
        raise ValueError("FP8 MegaMoE requires the workspace device to be current")
    _require_tensor(hidden, "hidden", (rows, _HIDDEN), torch.bfloat16, device)
    _require_tensor(
        topk_ids, "topk_ids", (rows, _TOP_K), (torch.int32, torch.int64), device
    )
    _require_tensor(topk_weights, "topk_weights", (rows, _TOP_K), torch.float32, device)
    if placement is not None:
        _require_tensor(placement, "placement", (_EXPERTS,), torch.int64, device)
    if activation_clamp != 10.0:
        raise NotImplementedError("gfx938 FP8 MegaMoE specializes SwiGLU clamp at 10")
    if not isfinite(output_scale):
        raise ValueError("output_scale must be finite")
    if (
        not isinstance(weights, HygonFP8MegaMoEWeights)
        or weights._storage[0].device != device
    ):
        raise ValueError("prepared FP8 weights must match the workspace device")
    return weights._storage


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
    workspace.sync_status after synchronizing the stream.
    """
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
    return workspace._output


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
    HAS_PLACEMENT: tl.constexpr,
    ADVANCE_EPOCH: tl.constexpr,
):
    hidden_size: tl.constexpr = 5120
    experts: tl.constexpr = 384
    top_k: tl.constexpr = 6
    row = tl.program_id(0)
    columns = tl.arange(0, 8192)
    x = tl.load(hidden + row * hidden_size + columns, columns < hidden_size, 0.0).to(
        tl.float32
    )
    peak = tl.maximum(tl.max(tl.abs(x), 0), 1.0e-4)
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
    q = tl.minimum(448.0, tl.maximum(-448.0, x * inverse)).to(tl.float8e4nv)
    tl.store(quantized + row * hidden_size + columns, q, columns < hidden_size)
    tl.store(scales + row, scale)

    slots = tl.arange(0, 8)
    offsets = row * top_k + slots
    expert = tl.load(topk_ids + offsets, slots < top_k, -1)
    if HAS_PLACEMENT:
        valid = (expert >= 0) & (expert < experts)
        physical = tl.load(placement + tl.where(valid, expert, 0), valid, 0)
        expert = tl.where(valid, physical, expert)
    weight = tl.load(topk_weights + offsets, slots < top_k, 0.0).to(tl.float32)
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
    )
    options = dict(
        HAS_PLACEMENT=placement is not None,
        ADVANCE_EPOCH=device_epoch is not None,
        num_warps=4,
    )
    if _compile_only:
        return _prepare_hidden.warmup(*args, grid=(rows,), **options)
    _prepare_hidden[(rows,)](*args, **options)


@triton.jit
def _rank_fence(
    flags,
    peers,
    counts,
    epoch_ptr,
    status,
    PHASE: tl.constexpr,
    WORLD: tl.constexpr,
    E: tl.constexpr,
    LIMIT: tl.constexpr,
    EPAD: tl.constexpr,
):
    epoch = tl.load(epoch_ptr)
    if PHASE == 0:
        expert = tl.arange(0, EPAD)
        tl.store(counts + expert, 0, expert < E)
    # A previous launch publishes its data before this release. The consuming
    # launch starts only after every peer's matching epoch has been acquired.
    decision = tl.where(tl.load(status) == 0, epoch, -epoch)
    tl.atomic_xchg(flags + PHASE, decision, sem="release", scope="sys")
    remote = tl.load(peers + tl.arange(0, WORLD)).to(tl.pointer_type(tl.int32))
    observed = tl.atomic_add(remote + PHASE, 0, sem="acquire", scope="sys")
    spins = 0
    while (tl.min(tl.abs(observed), 0) < epoch) & (spins < LIMIT):
        observed = tl.atomic_add(remote + PHASE, 0, sem="acquire", scope="sys")
        spins += 1
    if (tl.min(tl.abs(observed), 0) < epoch) | (tl.min(observed, 0) < 0):
        tl.atomic_xchg(flags + PHASE, -epoch, sem="release", scope="sys")
        tl.atomic_or(status, 1 << (PHASE + 1), sem="relaxed", scope="gpu")


@triton.jit
def _route(
    peer_ids,
    routes,
    counts,
    status,
    PE: tl.constexpr,
    E: tl.constexpr,
    WORLD: tl.constexpr,
    RANK_SLOTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if tl.load(status) == 0:
        source = tl.program_id(1)
        slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        peer = tl.load(peer_ids + source).to(tl.pointer_type(tl.int32))
        expert = tl.load(peer + slot, slot < RANK_SLOTS, -1) - PE * E
        valid = (expert >= 0) & (expert < E)
        expert = tl.where(valid, expert, 0)
        pos = tl.atomic_add(counts + expert, 1, valid, sem="relaxed", scope="gpu")
        tl.store(
            routes + expert * (WORLD * RANK_SLOTS) + pos,
            source * RANK_SLOTS + slot,
            valid,
        )


@triton.jit
def _expert_layout(
    counts,
    ends,
    ends2,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    M: tl.constexpr,
    M2: tl.constexpr,
):
    e = tl.arange(0, EPAD)
    count = tl.load(counts + e, e < E, 0)
    tl.store(ends + e, tl.cumsum(tl.cdiv(count, M), 0), e < E)
    if M != M2:
        tl.store(ends2 + e, tl.cumsum(tl.cdiv(count, M2), 0), e < E)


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
def _gather(
    routes,
    counts,
    ends,
    peers,
    peer_scales,
    a1,
    a1_scale,
    RANK_SLOTS: tl.constexpr,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    WIDE: tl.constexpr,
):
    tiles: tl.constexpr = H // N
    word: tl.constexpr = tl.uint64 if WIDE else tl.int8
    item_bytes: tl.constexpr = 8 if WIDE else 1
    capacity: tl.constexpr = RANK_SLOTS * 8
    total = tl.load(ends + E - 1)
    for job in range(tl.program_id(0), total * tiles, tl.num_programs(0)):
        block, tile = job // tiles, job % tiles
        expert, rows, valid = _expert_tile(block, counts, ends, E, EPAD, M)
        route = tl.load(routes + expert * capacity + rows, valid, 0)
        source, token = route // RANK_SLOTS, (route % RANK_SLOTS) // 6
        remote = tl.multiple_of(tl.load(peers + source), 16).to(tl.pointer_type(word))
        cols = tile * (N // item_bytes) + tl.arange(0, N // item_bytes)
        data = tl.load(
            remote[:, None] + token[:, None] * (H // item_bytes) + cols[None, :],
            valid[:, None],
            0,
        )
        row = block * M + tl.arange(0, M)
        tl.store(
            a1.to(tl.pointer_type(word))
            + row[:, None] * (H // item_bytes)
            + cols[None, :],
            data,
        )
        if tile == 0:
            remote_scale = tl.load(peer_scales + source).to(tl.pointer_type(tl.float32))
            scale = tl.load(remote_scale + token, valid, 0)
            tl.store(a1_scale + row, scale)


@triton.jit
def _w1_short(
    counts,
    ends,
    a1,
    a1_scale,
    w,
    scale,
    activation,
    peaks,
    H: tl.constexpr,
    I: tl.constexpr,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    WEIGHT_LAYOUT: tl.constexpr = 0,
):
    tiles: tl.constexpr = I // N
    total = tl.load(ends + E - 1)
    for job in range(tl.program_id(0), total * tiles, tl.num_programs(0)):
        block, tile = job // tiles, job % tiles
        expert, _, valid = _expert_tile(block, counts, ends, E, EPAD, M)
        rows = block * M + tl.arange(0, M)
        cols = tile * N + tl.arange(0, N)
        kk = tl.arange(0, K)
        a = a1 + rows[:, None] * H + kk[None, :]
        panel = w + (expert * tiles + tile) * (2 * N * H)
        col = tl.arange(0, N)
        b = panel + col[None, :] * K + kk[:, None]
        gate = tl.full((M, N), 0.0, tl.float32)
        up = tl.full((M, N), 0.0, tl.float32)
        for k in range(H // K):
            x = tl.load(a + k * K)
            wk = b + k * (2 * N * K)
            gate = tl.dot(x, tl.load(wk), gate)
            up = tl.dot(x, tl.load(wk + N * K), up)
        xs = tl.load(a1_scale + rows)
        ws_gate = tl.load(scale + expert * (2 * I) + cols)
        ws_up = tl.load(scale + expert * (2 * I) + I + cols)
        gate = tl.minimum(gate * xs[:, None] * ws_gate[None, :], 10.0)
        up = tl.minimum(10.0, tl.maximum(-10.0, up * xs[:, None] * ws_up[None, :]))
        z = (gate / (1.0 + tl.exp(-gate))) * up
        tl.store(activation + rows[:, None] * I + cols[None, :], z, valid[:, None])
        peak = tl.max(tl.abs(z), 1)
        tl.store(peaks + rows * tiles + tile, peak, valid)


@triton.jit
def _w1(
    counts,
    ends,
    a1,
    a1_scale,
    w,
    scale,
    activation,
    peaks,
    H: tl.constexpr,
    I: tl.constexpr,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    WEIGHT_LAYOUT: tl.constexpr = 0,
):
    tiles: tl.constexpr = I // N
    total = tl.load(ends + E - 1)
    for job in range(tl.program_id(0), total * tiles, tl.num_programs(0)):
        block, tile = job // tiles, job % tiles
        expert, _, valid = _expert_tile(block, counts, ends, E, EPAD, M)
        rows = block * M + tl.arange(0, M)
        cols = tile * N + tl.arange(0, N)
        kk = tl.arange(0, K)
        a = a1 + rows[:, None] * H + kk[None, :]
        # Keep the public logical [gate rows, up rows] weight layout.
        # An output tile reads N gate columns followed by N up columns.
        packed_col = tl.arange(0, 2 * N)
        if WEIGHT_LAYOUT == 0:
            weight_row = tile * N + packed_col % N + (packed_col // N) * I
            b = w + expert * (2 * I * H) + weight_row[None, :] * H + kk[:, None]
            stride: tl.constexpr = K
        else:
            panel = w + (expert * tiles + tile) * (2 * N * H)
            if WEIGHT_LAYOUT == 1:
                b = panel + packed_col[None, :] * K + kk[:, None]
            else:
                b = panel + kk[:, None] * (2 * N) + packed_col[None, :]
            stride: tl.constexpr = 2 * N * K
        acc = tl.full((M, 2 * N), 0.0, tl.float32)
        for k in range(H // K):
            x = tl.load(a + k * K)
            acc = tl.dot(x, tl.load(b + k * stride), acc)
        gate, up = tl.split(tl.permute(tl.reshape(acc, (M, 2, N)), (0, 2, 1)))
        xs = tl.load(a1_scale + rows)
        ws_gate = tl.load(scale + expert * (2 * I) + cols)
        ws_up = tl.load(scale + expert * (2 * I) + I + cols)
        gate = tl.minimum(gate * xs[:, None] * ws_gate[None, :], 10.0)
        up = tl.minimum(10.0, tl.maximum(-10.0, up * xs[:, None] * ws_up[None, :]))
        z = (gate / (1.0 + tl.exp(-gate))) * up
        tl.store(activation + rows[:, None] * I + cols[None, :], z, valid[:, None])
        peak = tl.max(tl.abs(z), 1)
        tl.store(peaks + rows * tiles + tile, peak, valid)


@triton.jit
def _quantize_a2(
    counts,
    ends,
    activation,
    peaks,
    a2,
    scales,
    I: tl.constexpr,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    M: tl.constexpr,
    GROUP: tl.constexpr,
    Q: tl.constexpr,
):
    groups: tl.constexpr = I // GROUP
    parts: tl.constexpr = GROUP // Q
    tiles: tl.constexpr = I // Q
    total = tl.load(ends + E - 1)
    for job in range(tl.program_id(0), total * tiles, tl.num_programs(0)):
        block, tile = job // tiles, job % tiles
        _, _, valid = _expert_tile(block, counts, ends, E, EPAD, M)
        rows = block * M + tl.arange(0, M)
        cols = tile * Q + tl.arange(0, Q)
        group = tile // parts
        peak = tl.full((M,), 1.0e-4, tl.float32)
        for part in tl.static_range(parts):
            peak = tl.maximum(
                peak, tl.load(peaks + rows * tiles + group * parts + part, valid, 0.0)
            )
        v = tl.load(activation + rows[:, None] * I + cols[None, :], valid[:, None], 0.0)
        q = tl.minimum(
            448.0, tl.maximum(-448.0, v.to(tl.float32) * (448.0 / peak[:, None]))
        )
        tl.store(a2 + rows[:, None] * I + cols[None, :], q.to(tl.float8e4nv))
        if tile % parts == 0:
            tl.store(scales + rows * groups + group, peak / 448.0)


@triton.jit
def _w2(
    routes,
    counts,
    ends,
    smaller_ends,
    a2,
    scales,
    w,
    w_scale,
    peers,
    RANK_SLOTS: tl.constexpr,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    M_LAYOUT: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    RETURN_WIDTH: tl.constexpr,
    WEIGHT_LAYOUT: tl.constexpr = 0,
):
    groups: tl.constexpr = I // GROUP
    tiles: tl.constexpr = H // N
    capacity: tl.constexpr = RANK_SLOTS * 8
    compute_ends = ends if M == M_LAYOUT else smaller_ends
    total = tl.load(compute_ends + E - 1)
    for job in range(tl.program_id(0), total * tiles, tl.num_programs(0)):
        block, tile = job // tiles, job % tiles
        expert, local_row, valid = _expert_tile(block, counts, compute_ends, E, EPAD, M)
        if M == M_LAYOUT:
            rows = block * M + tl.arange(0, M)
        else:
            storage_first = tl.load(ends + expert - 1, expert > 0, 0)
            rows = storage_first * M_LAYOUT + local_row
        cols = tile * N + tl.arange(0, N)
        kk = tl.arange(0, K)
        a = a2 + rows[:, None] * I + kk[None, :]
        if WEIGHT_LAYOUT == 0:
            b = w + expert * (H * I) + cols[None, :] * I + kk[:, None]
            stride: tl.constexpr = K
        else:
            panel = w + (expert * tiles + tile) * (N * I)
            ncols = tl.arange(0, N)
            packed_k: tl.constexpr = 128
            b = panel + ncols[None, :] * packed_k + kk[:, None]
            stride: tl.constexpr = N * packed_k
        total_acc = tl.full((M, N), 0.0, tl.float32)
        for group in range(groups):
            acc = tl.full((M, N), 0.0, tl.float32)
            for block_k in tl.static_range(GROUP // K):
                k = group * GROUP + block_k * K
                if WEIGHT_LAYOUT and K == 64:
                    offset = k // packed_k * stride + k % packed_k
                    acc = tl.dot(tl.load(a + k), tl.load(b + offset), acc)
                else:
                    acc = tl.dot(tl.load(a + k), tl.load(b + k // K * stride), acc)
            scale = tl.load(scales + rows * groups + group)
            total_acc += acc * scale[:, None]
        ws = tl.load(w_scale + expert * H + cols)
        route = tl.load(routes + expert * capacity + local_row, valid, 0)
        mapped = tl.load(peers + route // RANK_SLOTS)
        slot = route % RANK_SLOTS
        launched = total_acc * ws[None, :]
        if RETURN_WIDTH == 1:
            remote = mapped.to(tl.pointer_type(tl.bfloat16))
            tl.store(
                remote[:, None] + slot[:, None] * H + cols[None, :],
                launched,
                valid[:, None],
            )
        elif RETURN_WIDTH == 8:
            bits = launched.to(tl.bfloat16).to(tl.uint16, bitcast=True)
            even, odd = tl.split(tl.reshape(bits, (M, N // 8, 2, 2, 2)))
            p04, p26 = tl.split(even)
            p15, p37 = tl.split(odd)
            bf0, bf4 = tl.split(p04)
            bf2, bf6 = tl.split(p26)
            bf1, bf5 = tl.split(p15)
            bf3, bf7 = tl.split(p37)
            w0 = bf0.to(tl.uint32) | (bf1.to(tl.uint32) << 16)
            w1 = bf2.to(tl.uint32) | (bf3.to(tl.uint32) << 16)
            w2 = bf4.to(tl.uint32) | (bf5.to(tl.uint32) << 16)
            w3 = bf6.to(tl.uint32) | (bf7.to(tl.uint32) << 16)
            subtiles = tile * (N // 8) + tl.arange(0, N // 8)
            dest = (
                mapped[:, None].to(tl.uint64)
                + (slot[:, None] * H + subtiles[None, :] * 8).to(tl.uint64) * 2
            )
            active = tl.broadcast_to(valid[:, None], (M, N // 8))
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
                    w2,
                    w3,
                    active.to(tl.uint32),
                ],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        else:
            # Maintain exactly the old BF16 conversion and original output row order.
            bits = launched.to(tl.bfloat16).to(tl.uint16, bitcast=True)
            if RETURN_WIDTH == 2:
                lo, hi = tl.split(tl.reshape(bits, (M, N // 2, 2)))
                data = lo.to(tl.uint32) | (hi.to(tl.uint32) << 16)
                remote = mapped.to(tl.pointer_type(tl.uint32))
            else:
                even, odd = tl.split(tl.reshape(bits, (M, N // 4, 2, 2)))
                lo0, lo2 = tl.split(even)
                hi1, hi3 = tl.split(odd)
                data = (
                    lo0.to(tl.uint64)
                    | (hi1.to(tl.uint64) << 16)
                    | (lo2.to(tl.uint64) << 32)
                    | (hi3.to(tl.uint64) << 48)
                )
                remote = mapped.to(tl.pointer_type(tl.uint64))
            words = tile * (N // RETURN_WIDTH) + tl.arange(0, N // RETURN_WIDTH)
            tl.store(
                remote[:, None] + slot[:, None] * (H // RETURN_WIDTH) + words[None, :],
                data,
                valid[:, None],
            )


@triton.jit
def _combine(
    partials,
    ids,
    weights,
    output,
    status,
    H: tl.constexpr,
    TOP: tl.constexpr,
    E: tl.constexpr,
    N: tl.constexpr,
    OUTPUT_SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * N + tl.arange(0, N)
    if tl.load(status) == 0:
        acc = tl.full((N,), 0.0, tl.float32)
        for k in tl.static_range(TOP):
            slot = row * TOP + k
            expert = tl.load(ids + slot)
            weight = tl.load(weights + slot)
            values = tl.load(
                partials + slot * H + cols, (expert >= 0) & (expert < E), 0.0
            )
            acc += values.to(tl.float32) * tl.where(
                (expert >= 0) & (expert < E), weight, 0.0
            )
        result = acc * OUTPUT_SCALE
    else:
        result = tl.full((N,), float("nan"), tl.float32)
    tl.store(output + row * H + cols, result)
