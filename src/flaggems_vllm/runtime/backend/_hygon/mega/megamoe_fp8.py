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
_INPUT_RING_SLOTS = 8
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


class HygonFP8MegaMoELocalScratchPool:
    """Decoupled local scratch pool shared across mutually-exclusive execution phases.

    Each named region is sized to the maximum byte requirement across the phases
    sharing the pool and allocated once at a fixed device address before Graph
    capture, so captured HIP Graphs retain valid pointers for their lifetime.
    Only non-IPC local scratch belongs here; IPC slabs and epoch/sync state remain
    per-workspace.
    """

    def __init__(self, max_tokens, *, device):
        self.device = torch.device(device)
        self.max_tokens = int(max_tokens)
        route_slots = self.max_tokens * _TOP_K
        route_capacity = _WORLD * route_slots
        block_m = 16 if self.max_tokens <= 32 else 64
        max_blocks = route_capacity // block_m + _LOCAL_EXPERTS
        padded_rows = max_blocks * block_m
        decode_padded = (32 * _TOP_K * _WORLD // 16 + _LOCAL_EXPERTS) * 16
        # Ring rows: max(128 * 64 = 8192 for prefill, 256 * 16 = 4096 for decode)
        ring_rows = max(128 * 64, 256 * 16)
        specs = {
            "output": max(self.max_tokens, 32) * _HIDDEN * 2,
            "routes": _LOCAL_EXPERTS * route_capacity * 4,
            "ring_a1": ring_rows * _HIDDEN,
            "ring_a1_scale": ring_rows * 4,
            # Ring-indexed in TILE_GATHER Persistent mode (36 MiB instead of 243 MiB for cap=1024).
            "activation": max(
                ring_rows * _INTERMEDIATE * 2, decode_padded * _INTERMEDIATE * 4
            ),
            "a2": max(padded_rows, decode_padded) * _INTERMEDIATE,
            "a2_scale": max(
                padded_rows * (_INTERMEDIATE // 384),
                decode_padded * (_INTERMEDIATE // 128),
            )
            * 4,
            "activation_peaks": max(padded_rows, decode_padded)
            * (_INTERMEDIATE // 128)
            * 4,
            "w1_piece_peaks": ring_rows * (_INTERMEDIATE // 128) * 4,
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

    _prepared_weights_class = HygonFP8MegaMoEWeights
    _prepared_w1_k = 64

    def __init__(
        self,
        tokens,
        *,
        group=None,
        device=None,
        _allocate_a1=True,
        _shared_local_pool=None,
    ):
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
            self._block_m = 64 if not _allocate_a1 else long_m
        self._quant_group = 128 if tokens * _WORLD * _TOP_K < 13 * _EXPERTS else 384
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
        self._output = (
            _shared_local_pool.view("output", (tokens, _HIDDEN), bf16, device)
            if _shared_local_pool is not None
            else empty((tokens, _HIDDEN), bf16)
        )
        self._counts = empty((_LOCAL_EXPERTS,), i32)
        self._ends = empty((_LOCAL_EXPERTS,), i32)
        self._w2_ends = empty((_LOCAL_EXPERTS,), i32)

        def alloc_local(name, shape, dtype):
            if _shared_local_pool is not None:
                return _shared_local_pool.view(name, shape, dtype, device)
            return empty(shape, dtype)

        self._routes = alloc_local("routes", (_LOCAL_EXPERTS, route_capacity), i32)
        if _allocate_a1:
            self._a1 = empty((padded_rows, _HIDDEN), fp8)
            self._a1_scale = empty((padded_rows,), f32)
        else:
            self._a1 = None
            self._a1_scale = None
        activation_dtype = f32 if self._quant_group == 128 else bf16
        if _allocate_a1:
            self._activation = alloc_local(
                "activation", (padded_rows, _INTERMEDIATE), activation_dtype
            )
        else:
            self._activation = None
        self._a2 = alloc_local("a2", (padded_rows, _INTERMEDIATE), fp8)
        self._a2_scale = alloc_local(
            "a2_scale", (padded_rows, _INTERMEDIATE // self._quant_group), f32
        )
        self._activation_peaks = alloc_local(
            "activation_peaks", (padded_rows, _INTERMEDIATE // 128), f32
        )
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
        if getattr(self, "_tile_gather", False):
            e, output_channels, hidden = w1.shape
            k, n = self._prepared_w1_k, 128
            assert k == n == 128
            # For the interleaved 16x16x32 dot and kWidth=16, pair the
            # fourth low register bit with the first hardware lane group.
            fragments = w1.view(torch.uint8).reshape(
                e, 2, output_channels // (2 * n), 2, 4, 16, hidden // k, 2, 2, 2, 2, 8
            )
            layout = fragments.permute(0, 2, 6, 1, 3, 7, 4, 8, 9, 5, 10, 11)
            # Preserve the MM16 fragment order. A small gap between panels
            # changes their relative alignment for concurrently scheduled W1 reads.
            panel_bytes = 2 * n * hidden
            pitch = panel_bytes if self._graph_mode else panel_bytes + 4096
            storage = torch.empty(
                (e, layout.shape[1], pitch), dtype=torch.uint8, device=w1.device
            )
            packed_w1 = storage[:, :, :panel_bytes].view(layout.shape)
            packed_w1.copy_(layout)
            packed_w1 = packed_w1.view(w1.dtype)
        else:
            packed_w1 = pack_w1_panels(w1, self._prepared_w1_k, 1)
        if getattr(self, "_tile_gather", False):
            if self._graph_mode and self._persistent_m == 16:
                compact_w2 = pack_w2_panels(w2, 128, 128, 1)
                return self._prepared_weights_class(
                    (packed_w1, w1_scale, compact_w2, w2_scale)
                )
            # The physical K x N fragment order is the one consumed by
            # _load_mm16_weights. This is a byte permutation during preparation.
            e, h, i = w2.shape
            panels = w2.view(torch.uint8).reshape(
                e, h // 128, 2, 4, 16, i // 128, 2, 2, 2, 2, 8
            )
            packed_w2 = (
                panels.permute(0, 1, 5, 2, 6, 3, 7, 8, 4, 9, 10)
                .contiguous()
                .view(w2.dtype)
            )
        else:
            packed_w2 = pack_w2_panels(w2, 128, 128, 1)
        if getattr(self, "_tile_gather", False):
            if self._graph_mode:
                return self._prepared_weights_class(
                    (packed_w1, w1_scale, packed_w2, w2_scale)
                )
            # Both views own W2 bytes; W1 and both scale tensors are shared.
            compact_w2 = pack_w2_panels(w2, 128, 128, 1)
            return self._prepared_weights_class(
                (packed_w1, w1_scale, packed_w2, w2_scale),
                (packed_w1, w1_scale, compact_w2, w2_scale),
            )
        return self._prepared_weights_class((packed_w1, w1_scale, packed_w2, w2_scale))

    def prepare_weights_in_place(self, w1, w1_scale, w2, w2_scale, *, scratch=None):
        """Permute FP8 weights in-place one expert at a time using bounded temporary storage.

        Peak temporary allocation is a single expert of W1 (~22.5 MiB) reused across
        all 48 local experts and all layers, avoiding the ~1.58 GiB full-layer spike.
        Requires graph_mode=True (zero panel pitch) so packed W1/W2 fit exactly inside
        the original checkpoint storage.
        """
        if self._slab is None or torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "prepare_weights_in_place requires an open workspace outside capture"
            )
        if not getattr(self, "_graph_mode", False):
            raise ValueError("prepare_weights_in_place requires graph_mode=True")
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
        e, output_channels, hidden = w1.shape
        k, n = self._prepared_w1_k, 128
        assert k == n == 128
        w1_expert_bytes = output_channels * hidden
        w2_expert_bytes = w2.shape[1] * w2.shape[2]
        need_bytes = max(w1_expert_bytes, w2_expert_bytes)
        if (
            scratch is None
            or scratch.numel() < need_bytes
            or scratch.device != w1.device
        ):
            scratch = torch.empty(need_bytes, dtype=torch.uint8, device=w1.device)

        w1_u8 = w1.view(torch.uint8)
        w1_buf = scratch[:w1_expert_bytes]
        if getattr(self, "_tile_gather", False):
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
        else:
            w1_shape = (output_channels // (2 * n), hidden // k, 2, n, k)
            dst_w1_view = w1_buf.view(w1_shape)
            for ex in range(e):
                panels = w1_u8[ex].reshape(
                    2, output_channels // (2 * n), n, hidden // k, k
                )
                dst_w1_view.copy_(panels.permute(1, 3, 0, 2, 4))
                w1_u8[ex].view(-1).copy_(w1_buf)
            packed_w1 = w1.view((e,) + w1_shape)

        w2_u8 = w2.view(torch.uint8)
        w2_buf = scratch[:w2_expert_bytes]
        h, inter = w2.shape[1], w2.shape[2]
        if getattr(self, "_tile_gather", False) and not (
            self._graph_mode and self._persistent_m == 16
        ):
            w2_shape = (h // 128, inter // 128, 2, 2, 4, 2, 2, 16, 2, 8)
            dst_w2_view = w2_buf.view(w2_shape)
            for ex in range(e):
                panels = w2_u8[ex].reshape(
                    h // 128, 2, 4, 16, inter // 128, 2, 2, 2, 2, 8
                )
                dst_w2_view.copy_(panels.permute(0, 4, 1, 5, 2, 6, 7, 3, 8, 9))
                w2_u8[ex].view(-1).copy_(w2_buf)
            packed_w2 = w2.view((e,) + w2_shape)
        else:
            w2_shape = (h // 128, inter // 128, 128, 128)
            dst_w2_view = w2_buf.view(w2_shape)
            for ex in range(e):
                panels = w2_u8[ex].reshape(h // 128, 128, inter // 128, 128)
                dst_w2_view.copy_(panels.permute(0, 2, 1, 3))
                w2_u8[ex].view(-1).copy_(w2_buf)
            packed_w2 = w2.view((e,) + w2_shape)

        return self._prepared_weights_class((packed_w1, w1_scale, packed_w2, w2_scale))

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
        not isinstance(weights, workspace._prepared_weights_class)
        or weights._storage[0].device != device
    ):
        raise ValueError("prepared FP8 weights must match the workspace device")
    compact = getattr(weights, "_compact_storage", None)
    if compact is not None and getattr(workspace, "_persistent_m", None) == 16:
        return compact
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


@triton.jit
def _bw_prepare_routed(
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
    send_counts,
    inbox_peers,
    completion,
    flag_table,
    tickets,
    ring_ready,
    ring_retired,
    w1_mask,
    w2_block_done,
    HAS_PLACEMENT: tl.constexpr,
    ADVANCE_EPOCH: tl.constexpr,
    ROWS: tl.constexpr,
    PE: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    RING_SLOTS: tl.constexpr,
):
    pid = tl.program_id(0)
    prev_epoch = tl.load(epoch)
    bad_epoch = (prev_epoch < 0) | (prev_epoch >= 0x3FFFFFFE)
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
            HAS_PLACEMENT,
            False,
        )
    else:
        if not bad_epoch:
            slot = (pid - ROWS) * 128 + tl.arange(0, 128)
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
            dest = tl.load(inbox_peers + safe // 48).to(tl.pointer_type(tl.int32))
            tl.store(
                dest
                + ((cur_parity * 48 + (safe % 48)) * 8 + PE) * (ROWS * 6)
                + tl.where(valid, ordinal, 0),
                slot,
                valid,
            )
    if pid == 0:
        tl.store(tickets + tl.arange(0, 8), 0)
        slots = tl.arange(0, RING_SLOTS)
        tl.store(ring_ready + slots, 0)
        tl.store(ring_retired + slots, 0)
    grid = tl.num_programs(0)
    for base in range(pid * 256, MAX_BLOCKS, grid * 256):
        off = base + tl.arange(0, 256)
        live = off < MAX_BLOCKS
        tl.store(w1_mask + off, 0, live)
        tl.store(w2_block_done + off, 0, live)
    # Each contributing CTA publishes after every wave has completed its stores.
    # The last arrival updates epoch once (race-free) and releases inputs to all peers.
    tl.debug_barrier()
    chunk = pid // 16
    size = tl.minimum(16, grid - chunk * 16)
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
def _bw_prepare_bitmaps(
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
    masks,
    completion,
    flag_table,
    tickets,
    ring_ready,
    ring_retired,
    w1_mask,
    w2_block_done,
    MAX_BLOCKS: tl.constexpr,
    RING_SLOTS: tl.constexpr,
    NCTA: tl.constexpr,
    PE: tl.constexpr,
    HAS_PLACEMENT: tl.constexpr,
    ADVANCE_EPOCH: tl.constexpr,
    ROWS: tl.constexpr,
    TILE_E: tl.constexpr,
):
    pid = tl.program_id(0)
    prev_epoch = tl.load(epoch)
    bad_epoch = (prev_epoch < 0) | (prev_epoch >= 0x3FFFFFFE)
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
            HAS_PLACEMENT,
            False,
        )
    else:
        if not bad_epoch:
            words: tl.constexpr = triton.cdiv(ROWS * 6, 32)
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
            packed = tl.sum(hit.to(tl.uint32) << bit[None, :], 1)
            tl.store(
                masks + (cur_parity * 384 + experts) * words + word,
                packed.to(tl.int32, bitcast=True),
                experts < 384,
            )
    if pid == 0:
        tl.store(tickets + tl.arange(0, 8), 0)
        slots = tl.arange(0, RING_SLOTS)
        tl.store(ring_ready + slots, 0)
        tl.store(ring_retired + slots, 0)
    grid = tl.num_programs(0)
    for base in range(pid * 256, MAX_BLOCKS, grid * 256):
        off = base + tl.arange(0, 256)
        live = off < MAX_BLOCKS
        tl.store(w1_mask + off, 0, live)
        tl.store(w2_block_done + off, 0, live)
    # Publish Phase-0 readiness from the last-finishing prep CTA (race-free epoch update).
    tl.debug_barrier()
    chunk = pid // 16
    size = tl.minimum(16, grid - chunk * 16)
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
def _bw_popc(x):
    return tl.inline_asm_elementwise(
        "v_bcnt_u32_b32 $0,$1,0",
        "=v,v",
        [x.to(tl.uint32)],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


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
            448.0,
            tl.maximum(
                -448.0, (v.to(tl.float32) * 448.0) * _public_reciprocal(peak[:, None])
            ),
        )
        tl.store(a2 + rows[:, None] * I + cols[None, :], q.to(tl.float8e4nv))
        if tile % parts == 0:
            tl.store(scales + rows * groups + group, peak * (1.0 / 448.0))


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


# Epoch barriers for the cooperative eager FP8 kernel. The cross-rank
# barriers use system scope because the flags live in peer HIP IPC buffers.


@triton.jit
def _p1020_peer_i32(table, pe):
    return tl.load(table + pe).to(tl.pointer_type(tl.int32))


@triton.jit
def _p1020_publish_epoch(released, epoch, proposed):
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
def _p1020_local_epoch_barrier(
    done,
    released,
    sync_status,
    epoch,
    PHASE: tl.constexpr,
    NCTA: tl.constexpr,
    NCTA_POW2: tl.constexpr,
    MAX_SPINS: tl.constexpr,
):
    """Fail-closed grid barrier for a cooperative HIP launch.

    Cooperative launch guarantees that every CTA is resident.  Both leader
    and follower waits remain bounded because gfx936 HCU can stall on an
    unbounded dynamic loop.  The release slot is a one-way epoch state:
    ``+epoch`` means success and ``-epoch`` means abort.  CAS prevents a late
    publisher from replacing the decision made by an earlier timeout.
    """

    pid = tl.program_id(0)
    # A release atomic only orders writes performed by the executing lane.
    # Converge every warp in this CTA before publishing its grid arrival so
    # that consumers cannot observe ``done`` before peer-warp stores finish.
    tl.debug_barrier()
    tl.atomic_xchg(
        done + PHASE * NCTA + pid,
        epoch,
        sem="release",
        scope="sys",
    )
    if pid == 0:
        ctas = tl.arange(0, NCTA_POW2)
        live = ctas < NCTA
        observed = tl.atomic_add(
            done + PHASE * NCTA + ctas,
            0,
            mask=live,
            sem="acquire",
            scope="sys",
        )
        minimum = tl.min(tl.where(live, observed, epoch), axis=0)
        spins = 0
        while (minimum < epoch) & (spins < MAX_SPINS):
            observed = tl.atomic_add(
                done + PHASE * NCTA + ctas,
                0,
                mask=live,
                sem="acquire",
                scope="sys",
            )
            minimum = tl.min(tl.where(live, observed, epoch), axis=0)
            spins += 1
        arrived = minimum >= epoch
        if not arrived:
            tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
        decision = _p1020_publish_epoch(
            released + PHASE,
            epoch,
            tl.where(arrived, epoch, -epoch),
        )
    else:
        decision = tl.atomic_add(
            released + PHASE,
            0,
            sem="acquire",
            scope="sys",
        )
        spins = 0
        while (tl.abs(decision) < epoch) & (spins < MAX_SPINS):
            decision = tl.atomic_add(
                released + PHASE,
                0,
                sem="acquire",
                scope="sys",
            )
            spins += 1
        if tl.abs(decision) < epoch:
            decision = _p1020_publish_epoch(released + PHASE, epoch, -epoch)
    success = decision == epoch
    if not success:
        tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
    # The acquire decision is observed by one scalar control path.  Converge
    # the CTA again before any warp consumes the next phase or exits on abort.
    tl.debug_barrier()
    return success


@triton.jit
def _p1020_rank_epoch_barrier(
    flag_table,
    done,
    released,
    rank_released,
    sync_status,
    epoch,
    LOCAL_PHASE: tl.constexpr,
    RANK_PHASE: tl.constexpr,
    MY_PE: tl.constexpr,
    NPES: tl.constexpr,
    NPES_POW2: tl.constexpr,
    NCTA: tl.constexpr,
    NCTA_POW2: tl.constexpr,
    MAX_SPINS: tl.constexpr,
    CHECK_STATUS: tl.constexpr = False,
    LEADER_INIT_ONLY: tl.constexpr = False,
    OUTPUT_PREPUBLISHED: tl.constexpr = False,
):
    """Publish all preceding peer traffic and wait for every rank."""

    if NCTA == 1 or LEADER_INIT_ONLY or OUTPUT_PREPUBLISHED:
        # There is no grid rendezvous for a single CTA, but every warp must
        # still finish its preceding stores before CTA 0 publishes rank-ready.
        tl.debug_barrier()
        local_ready = True
    else:
        local_ready = _p1020_local_epoch_barrier(
            done,
            released,
            sync_status,
            epoch,
            LOCAL_PHASE,
            NCTA,
            NCTA_POW2,
            MAX_SPINS,
        )
    if not local_ready:
        return False
    pid = tl.program_id(0)
    if pid == 0:
        publish = epoch
        if CHECK_STATUS:
            local_status = tl.atomic_add(sync_status, 0, sem="acquire", scope="sys")
            publish = tl.where(local_status == 0, epoch, -epoch)
        if not OUTPUT_PREPUBLISHED and (not LEADER_INIT_ONLY or RANK_PHASE != 0):
            for peer in tl.static_range(0, NPES):
                # The HCU/DUSHMEM probe for this environment established the
                # release/acquire protocol with 32-bit system-scope atomics.  Keep
                # the production barrier on that proven representation instead of
                # relying on unverified gfx936 i64 atomic lowering.
                remote_flags = _p1020_peer_i32(flag_table, peer)
                tl.atomic_xchg(
                    remote_flags + RANK_PHASE * NPES + MY_PE,
                    publish,
                    sem="release",
                    scope="sys",
                )
        local_flags = _p1020_peer_i32(flag_table, MY_PE)
        peers = tl.arange(0, NPES_POW2)
        live = peers < NPES
        observed = tl.atomic_add(
            local_flags + RANK_PHASE * NPES + peers,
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
        while (minimum < epoch) & (aborted == 0) & (spins < MAX_SPINS):
            observed = tl.atomic_add(
                local_flags + RANK_PHASE * NPES + peers,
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
        peers_ready = (minimum >= epoch) & (aborted == 0) & (publish == epoch)
        if not peers_ready:
            tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
            for peer in tl.static_range(0, NPES):
                remote_flags = _p1020_peer_i32(flag_table, peer)
                tl.atomic_xchg(
                    remote_flags + RANK_PHASE * NPES + MY_PE,
                    -epoch,
                    sem="release",
                    scope="sys",
                )
        decision = _p1020_publish_epoch(
            rank_released + RANK_PHASE,
            epoch,
            tl.where(peers_ready, epoch, -epoch),
        )
        success = decision == epoch
        if not success:
            tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
            for peer in tl.static_range(0, NPES):
                remote_flags = _p1020_peer_i32(flag_table, peer)
                tl.atomic_xchg(
                    remote_flags + RANK_PHASE * NPES + MY_PE,
                    -epoch,
                    sem="release",
                    scope="sys",
                )
    else:
        decision = tl.atomic_add(
            rank_released + RANK_PHASE,
            0,
            sem="acquire",
            scope="sys",
        )
        spins = 0
        while (tl.abs(decision) < epoch) & (spins < MAX_SPINS):
            decision = tl.atomic_add(
                rank_released + RANK_PHASE,
                0,
                sem="acquire",
                scope="sys",
            )
            spins += 1
        if tl.abs(decision) < epoch:
            decision = _p1020_publish_epoch(
                rank_released + RANK_PHASE,
                epoch,
                -epoch,
            )
        success = decision == epoch
        if not success:
            tl.atomic_xchg(sync_status, 1, sem="release", scope="sys")
    # Release all warps together after the rank decision becomes visible.
    tl.debug_barrier()
    return success


@triton.jit
def _weave_combine_1d(
    local_token_arrived,
    cur_parity,
    combine_ticket,
    status,
    LIMIT: tl.constexpr,
    partials,
    active_ids,
    mixing,
    output,
    TOKENS: tl.constexpr,
    H: tl.constexpr,
    TOP: tl.constexpr,
    EXPERTS: tl.constexpr,
    N: tl.constexpr,
    OUTPUT_SCALE: tl.constexpr,
):
    tl.static_assert(TOP == 6 and H % N == 0)
    tiles: tl.constexpr = H // N
    total_combine: tl.constexpr = TOKENS * tiles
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
            )
            ok_row = tl.full((), True, tl.int1)
            if expected > 0:
                arr_ptr = local_token_arrived + cur_parity * TOKENS + row
                seen = tl.full((), 0, tl.int32)
                spins = 0
                while (seen < expected) & (spins < LIMIT):
                    seen = _cta_atomic_load_sys(arr_ptr)
                    spins += 1
                if seen < expected:
                    tl.atomic_or(status, 2, sem="release", scope="sys")
                    ok_row = False
            tl.debug_barrier()
            cols = tile * N + tl.arange(0, N)
            if ok_row:
                w0 = tl.load(mixing + base_slot + 0)
                w1 = tl.load(mixing + base_slot + 1)
                w2 = tl.load(mixing + base_slot + 2)
                w3 = tl.load(mixing + base_slot + 3)
                w4 = tl.load(mixing + base_slot + 4)
                w5 = tl.load(mixing + base_slot + 5)
                v0 = tl.load(partials + (base_slot + 0) * H + cols, l0, 0.0)
                v1 = tl.load(partials + (base_slot + 1) * H + cols, l1, 0.0)
                v2 = tl.load(partials + (base_slot + 2) * H + cols, l2, 0.0)
                v3 = tl.load(partials + (base_slot + 3) * H + cols, l3, 0.0)
                v4 = tl.load(partials + (base_slot + 4) * H + cols, l4, 0.0)
                v5 = tl.load(partials + (base_slot + 5) * H + cols, l5, 0.0)
                acc = (
                    v0.to(tl.float32) * tl.where(l0, w0, 0.0)
                    + v1.to(tl.float32) * tl.where(l1, w1, 0.0)
                    + v2.to(tl.float32) * tl.where(l2, w2, 0.0)
                    + v3.to(tl.float32) * tl.where(l3, w3, 0.0)
                    + v4.to(tl.float32) * tl.where(l4, w4, 0.0)
                    + v5.to(tl.float32) * tl.where(l5, w5, 0.0)
                )
                if OUTPUT_SCALE != 1.0:
                    acc = acc.to(tl.bfloat16).to(tl.float32) * OUTPUT_SCALE
                tl.store(output + row * H + cols, acc, cols < H)
            else:
                tl.store(output + row * H + cols, float("nan"), cols < H)


@triton.jit
def _p1020_combine_1d(
    partials,
    ids,
    weights,
    output,
    TOKENS: tl.constexpr,
    H: tl.constexpr,
    TOP: tl.constexpr,
    E: tl.constexpr,
    N: tl.constexpr,
    OUTPUT_SCALE: tl.constexpr,
):
    tl.static_assert(TOP == 6 and H % N == 0)
    tiles: tl.constexpr = H // N
    # Issue all 6 route loads in two independent 3-way groups with preloaded metadata
    # to maximize fine-grained memory-level parallelism on gfx938.
    for job in range(tl.program_id(0), TOKENS * tiles, tl.num_programs(0)):
        row, tile = job // tiles, job % tiles
        cols = tile * N + tl.arange(0, N)
        base_slot = row * TOP
        e0 = tl.load(ids + base_slot + 0)
        e1 = tl.load(ids + base_slot + 1)
        e2 = tl.load(ids + base_slot + 2)
        e3 = tl.load(ids + base_slot + 3)
        e4 = tl.load(ids + base_slot + 4)
        e5 = tl.load(ids + base_slot + 5)
        w0 = tl.load(weights + base_slot + 0)
        w1 = tl.load(weights + base_slot + 1)
        w2 = tl.load(weights + base_slot + 2)
        w3 = tl.load(weights + base_slot + 3)
        w4 = tl.load(weights + base_slot + 4)
        w5 = tl.load(weights + base_slot + 5)
        l0 = (e0 >= 0) & (e0 < E)
        l1 = (e1 >= 0) & (e1 < E)
        l2 = (e2 >= 0) & (e2 < E)
        l3 = (e3 >= 0) & (e3 < E)
        l4 = (e4 >= 0) & (e4 < E)
        l5 = (e5 >= 0) & (e5 < E)
        v0 = tl.load(partials + (base_slot + 0) * H + cols, l0, 0.0)
        v1 = tl.load(partials + (base_slot + 1) * H + cols, l1, 0.0)
        v2 = tl.load(partials + (base_slot + 2) * H + cols, l2, 0.0)
        v3 = tl.load(partials + (base_slot + 3) * H + cols, l3, 0.0)
        v4 = tl.load(partials + (base_slot + 4) * H + cols, l4, 0.0)
        v5 = tl.load(partials + (base_slot + 5) * H + cols, l5, 0.0)
        acc = (
            v0.to(tl.float32) * tl.where(l0, w0, 0.0)
            + v1.to(tl.float32) * tl.where(l1, w1, 0.0)
            + v2.to(tl.float32) * tl.where(l2, w2, 0.0)
            + v3.to(tl.float32) * tl.where(l3, w3, 0.0)
            + v4.to(tl.float32) * tl.where(l4, w4, 0.0)
            + v5.to(tl.float32) * tl.where(l5, w5, 0.0)
        )
        if OUTPUT_SCALE != 1.0:
            # The public operator returns BF16 before the caller scales its output.
            acc = acc.to(tl.bfloat16).to(tl.float32) * OUTPUT_SCALE
        tl.store(output + row * H + cols, acc, cols < H)


@triton.jit
def _bw_combine_when_sources_done(
    local_flags,
    epoch,
    status,
    LIMIT: tl.constexpr,
    partials,
    ids,
    weights,
    output,
    TOKENS: tl.constexpr,
    H: tl.constexpr,
    TOP: tl.constexpr,
    E: tl.constexpr,
    N: tl.constexpr,
    OUTPUT_SCALE: tl.constexpr,
):
    tiles: tl.constexpr = (H + N - 1) // N
    for job in range(tl.program_id(0), TOKENS * tiles, tl.num_programs(0)):
        row, tile = job // tiles, job % tiles
        k6 = tl.arange(0, 8)
        physical = tl.load(ids + row * TOP + k6, k6 < TOP, -1)
        used = (physical >= 0) & (physical < E)
        addr = local_flags + 24 + row * TOP + k6
        observed = tl.atomic_add(addr, 0, mask=used, sem="acquire", scope="sys")
        pending = tl.max((used & (tl.abs(observed) < epoch)).to(tl.int32), 0)
        tries = 0
        while (pending != 0) & (tries < LIMIT):
            observed = tl.atomic_add(addr, 0, mask=used, sem="acquire", scope="sys")
            pending = tl.max((used & (tl.abs(observed) < epoch)).to(tl.int32), 0)
            tries += 1
        invalid = tl.max((used & (observed != epoch)).to(tl.int32), 0)
        if invalid:
            tl.atomic_or(status, 2, sem="release", scope="sys")
        tl.debug_barrier()
        cols = tile * N + tl.arange(0, N)
        acc = tl.full((N,), float("nan"), tl.float32)
        if invalid == 0:
            acc = tl.full((N,), 0.0, tl.float32)
            for k in tl.static_range(TOP):
                slot = row * TOP + k
                expert = tl.load(ids + slot)
                weight = tl.load(weights + slot)
                live = (expert >= 0) & (expert < E) & (cols < H)
                values = tl.load(partials + slot * H + cols, live, 0.0)
                acc += values.to(tl.float32) * tl.where(live, weight, 0.0)
            if OUTPUT_SCALE != 1.0:
                # The public operator returns BF16 before the caller scales its output.
                acc = acc.to(tl.bfloat16).to(tl.float32) * OUTPUT_SCALE
        tl.store(output + row * H + cols, acc, cols < H)


@triton.jit
def _p1020_poison_output(
    output, TOKENS: tl.constexpr, H: tl.constexpr, N: tl.constexpr
):
    tiles: tl.constexpr = (H + N - 1) // N
    for job in range(tl.program_id(0), TOKENS * tiles, tl.num_programs(0)):
        row, tile = job // tiles, job % tiles
        cols = tile * N + tl.arange(0, N)
        tl.store(output + row * H + cols, float("nan"), cols < H)


@triton.jit
def _compact_acquire_all(flags, block, epoch, status, LIMIT: tl.constexpr):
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
        spins += 1
    ok = observed == epoch
    if not ok:
        tl.atomic_or(status, 2, sem="acq_rel", scope="sys")
    tl.debug_barrier()
    return ok


@triton.jit
def _role_push(
    ids,
    send_counts,
    inbox_peers,
    PE: tl.constexpr,
    E: tl.constexpr,
    WORLD: tl.constexpr,
    SLOTS: tl.constexpr,
    DISPATCH: tl.constexpr,
):
    pid = tl.program_id(0)
    B: tl.constexpr = 128
    for start in range(pid * B, SLOTS, DISPATCH * B):
        ix = start + tl.arange(0, B)
        expert = tl.load(ids + ix, ix < SLOTS, -1)
        live = (expert >= 0) & (expert < E * WORLD)
        safe = tl.where(live, expert, 0)
        position = tl.atomic_add(
            send_counts + safe, 1, live, sem="relaxed", scope="gpu"
        )
        inbox = tl.load(inbox_peers + safe // E).to(tl.pointer_type(tl.int32))
        inbox_offset = ((safe % E) * WORLD + PE) * SLOTS + tl.where(live, position, 0)
        tl.store(inbox + inbox_offset, ix, live)


@triton.jit
def _role_pull_counts(
    count_peers,
    received,
    PE: tl.constexpr,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    WORLD: tl.constexpr,
    DISPATCH: tl.constexpr,
):
    experts = tl.arange(0, EPAD)
    for src in range(tl.program_id(0), WORLD, DISPATCH):
        source_counts = tl.load(count_peers + src).to(tl.pointer_type(tl.int32))
        count = tl.load(source_counts + PE * E + experts, experts < E, 0)
        tl.store(received + experts * WORLD + src, count, experts < E)


@triton.jit
def _role_gather_row(
    slot,
    local,
    row,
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
    SLOTS: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    TOP: tl.constexpr,
):
    prefix = tl.full((), 0, tl.int32)
    source = tl.full((), 0, tl.int32)
    within = tl.full((), 0, tl.int32)
    for src in tl.static_range(WORLD):
        count = tl.load(received + expert * WORLD + src)
        from_source = (local >= prefix) & (local < prefix + count)
        source = tl.where(from_source, src, source)
        within = tl.where(from_source, local - prefix, within)
        prefix += count
    ix = tl.load(inbox + (expert * WORLD + source) * SLOTS + within)
    tl.store(routes + expert * WORLD * SLOTS + local, source * SLOTS + ix)
    data = tl.load(peer_a + source).to(tl.pointer_type(tl.int8))
    scale = tl.load(peer_s + source).to(tl.pointer_type(tl.float32))
    token = ix // TOP
    dst = slot * M + row
    tl.store(a1_scale + dst, tl.load(scale + token))
    out = a1.to(tl.pointer_type(tl.int8))
    cols = tl.arange(0, triton.next_power_of_2(H))
    x = tl.load(data + token * H + cols, cols < H, 0)
    tl.store(out + dst * H + cols, x, cols < H)
    # This producer contributes its arrival only after clearing the tail.
    if (row == valid_rows - 1) & (valid_rows < M):
        offsets = tl.arange(0, M)
        dst_rows = slot * M + offsets
        tail = offsets >= valid_rows
        tl.store(a1_scale + dst_rows, 0.0, tail)
        for panel in range(tl.cdiv(H, 128)):
            columns = panel * 128 + tl.arange(0, 128)
            tl.store(
                out + dst_rows[:, None] * H + columns[None, :],
                0,
                tail[:, None] & (columns[None, :] < H),
            )


# The builder inserts the measured stage implementation's original W1 and qA2
# panel math here. Each helper is now called for a particular block and panel.
@triton.jit
def _read_peer_vector1(addr, active):
    w0, w1, w2, w3 = tl.inline_asm_elementwise(
        asm=(
            "v_mov_b32 v40, $4\n"
            "v_mov_b32 v41, $5\n"
            "v_cmp_ne_u32_e64 s[42:43], 0, $6\n"
            "v_mov_b32 $0, 0\n"
            "v_mov_b32 $1, 0\n"
            "v_mov_b32 $2, 0\n"
            "v_mov_b32 $3, 0\n"
            "s_and_saveexec_b64 s[44:45], s[42:43]\n"
            "global_load_dwordx4 v[32:35], v[40:41], off\n"
            "s_waitcnt vmcnt(0)\n"
            "v_mov_b32 $0, v32\n"
            "v_mov_b32 $1, v33\n"
            "v_mov_b32 $2, v34\n"
            "v_mov_b32 $3, v35\n"
            "s_mov_b64 exec, s[44:45]"
        ),
        constraints=(
            "=&v,=&v,=&v,=&v,v,v,v,~{v32},~{v33},"
            "~{v34},~{v35},~{v40},~{v41},~{s42},~{s43},~{s44},~{s45},~{exec},~{scc},~{memory}"
        ),
        args=[addr.to(tl.uint32), (addr >> 32).to(tl.uint32), active.to(tl.uint32)],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=False,
        pack=1,
    )
    z0 = w0.to(tl.uint64) | (w1.to(tl.uint64) << 32)
    z1 = w2.to(tl.uint64) | (w3.to(tl.uint64) << 32)
    return z0, z1


@triton.jit
def _read_peer_vector2(addr, active):
    w0, w1, w2, w3, w4, w5, w6, w7 = tl.inline_asm_elementwise(
        asm=(
            "v_mov_b32 v40, $8\n"
            "v_mov_b32 v41, $9\n"
            "v_cmp_ne_u32_e64 s[42:43], 0, $10\n"
            "v_mov_b32 $0, 0\n"
            "v_mov_b32 $1, 0\n"
            "v_mov_b32 $2, 0\n"
            "v_mov_b32 $3, 0\n"
            "v_mov_b32 $4, 0\n"
            "v_mov_b32 $5, 0\n"
            "v_mov_b32 $6, 0\n"
            "v_mov_b32 $7, 0\n"
            "s_and_saveexec_b64 s[44:45], s[42:43]\n"
            "global_load_dwordx4 v[32:35], v[40:41], off\n"
            "global_load_dwordx4 v[36:39], v[40:41], off offset:1024\n"
            "s_waitcnt vmcnt(0)\n"
            "v_mov_b32 $0, v32\n"
            "v_mov_b32 $1, v33\n"
            "v_mov_b32 $2, v34\n"
            "v_mov_b32 $3, v35\n"
            "v_mov_b32 $4, v36\n"
            "v_mov_b32 $5, v37\n"
            "v_mov_b32 $6, v38\n"
            "v_mov_b32 $7, v39\n"
            "s_mov_b64 exec, s[44:45]"
        ),
        constraints=(
            "=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,v,"
            "v,v,~{v32},~{v33},~{v34},~{v35},~{v36},~{v37},~{v38},~{v39},~{v40},~{v41},"
            "~{s42},~{s43},~{s44},~{s45},~{exec},~{scc},~{memory}"
        ),
        args=[addr.to(tl.uint32), (addr >> 32).to(tl.uint32), active.to(tl.uint32)],
        dtype=(
            tl.uint32,
            tl.uint32,
            tl.uint32,
            tl.uint32,
            tl.uint32,
            tl.uint32,
            tl.uint32,
            tl.uint32,
        ),
        is_pure=False,
        pack=1,
    )
    z0 = w0.to(tl.uint64) | (w1.to(tl.uint64) << 32)
    z1 = w2.to(tl.uint64) | (w3.to(tl.uint64) << 32)
    z2 = w4.to(tl.uint64) | (w5.to(tl.uint64) << 32)
    z3 = w6.to(tl.uint64) | (w7.to(tl.uint64) << 32)
    return z0, z1, z2, z3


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
    SLOTS: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    TOP: tl.constexpr,
    ROWS: tl.constexpr = 8,
    COMPACT_ROUTES: tl.constexpr = False,
):
    WORDS: tl.constexpr = 128
    tl.static_assert(H % (8 * WORDS) == 0 and M % ROWS == 0)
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
        if COMPACT_ROUTES:
            mapped = tl.load(routes + expert * WORLD * SLOTS + position, live, 0)
            source = mapped // SLOTS
            ix = mapped % SLOTS
        else:
            before = position[:, None] >= ends[None, :]
            source = tl.sum(before.to(tl.int32), 1)
            prefix = tl.sum(tl.where(before, counts[None, :], 0), 1)
            ix = tl.load(
                inbox + (expert * WORLD + source) * SLOTS + position - prefix, live, 0
            )
        token = ix // TOP
        data_ptr = tl.load(peer_a + source, live, 0).to(tl.pointer_type(tl.uint64))
        scale_ptr = tl.load(peer_s + source, live, 0).to(tl.pointer_type(tl.float32))
        dst = slot * M + rows
        tl.store(a1_scale + dst, tl.load(scale_ptr + token, live, 0.0))
        if not COMPACT_ROUTES:
            tl.store(
                routes + expert * WORLD * SLOTS + position, source * SLOTS + ix, live
            )
        for panel in tl.static_range(H // (8 * WORDS)):
            cols = panel * WORDS + columns
            values = tl.load(
                data_ptr[:, None] + token[:, None] * (H // 8) + cols[None, :],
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
    block,
    slot,
    panel_id,
    expert,
    valid,
    a1,
    a1_scale,
    w,
    scale,
    activation,
    peaks,
    H: tl.constexpr,
    I: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PREFETCH: tl.constexpr = False,
    MM16: tl.constexpr = False,
    RETURN_TILE: tl.constexpr = False,
    PANEL_PITCH: tl.constexpr = 0,
):
    tiles: tl.constexpr = I // N
    row_offsets = tl.arange(0, M)
    rows = block * M + row_offsets
    input_rows = slot * M + row_offsets
    cols = panel_id * N + tl.arange(0, N)
    kk = tl.arange(0, K)
    a = a1 + input_rows[:, None] * H + kk[None, :]
    width: tl.constexpr = PANEL_PITCH if PANEL_PITCH else 2 * N * H
    panel = w + (expert.to(tl.int64) * tiles + panel_id) * width
    col = tl.arange(0, N)
    b = panel + col[None, :] * K + kk[:, None]
    gate = tl.full((M, N), 0.0, tl.float32)
    up = tl.full((M, N), 0.0, tl.float32)
    SLAB: tl.constexpr = 128
    tile = a1 + slot * M * H
    if MM16:
        if M >= 32:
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
    elif PREFETCH:
        for k in tl.range(H // K, loop_unroll_factor=2):
            column = k * K + kk
            x = tl.load(
                tile
                + (column[None, :] // SLAB) * (M * SLAB)
                + row_offsets[:, None] * SLAB
                + column[None, :] % SLAB
            )
            wk = b + k * (2 * N * K)
            gate_weight = tl.load(wk)
            up_weight = tl.load(wk + N * K)
            gate = tl.dot(x, gate_weight, gate)
            up = tl.dot(x, up_weight, up)
    else:
        for k in range(H // K):
            x = tl.load(a + k * K)
            wk = b + k * (2 * N * K)
            gate = tl.dot(x, tl.load(wk), gate)
            up = tl.dot(x, tl.load(wk + N * K), up)
    xs = tl.load(a1_scale + input_rows)
    ws_gate = tl.load(scale + expert * (2 * I) + cols)
    ws_up = tl.load(scale + expert * (2 * I) + I + cols)
    gate = tl.minimum(gate * xs[:, None] * ws_gate[None, :], 10.0)
    up = tl.minimum(10.0, tl.maximum(-10.0, up * xs[:, None] * ws_up[None, :]))
    # The public fast-math epilogue forms the numerator before its reciprocal multiply.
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
    if RETURN_TILE:
        return z, tl.max(tl.abs(z), 1)
    else:
        tl.store(activation + rows[:, None] * I + cols[None, :], z, valid[:, None])
        peak = tl.max(tl.abs(z), 1)
        tl.store(peaks + rows * tiles + panel_id, peak, valid)


@triton.jit
def _public_reciprocal(x):
    return tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1",
        constraints="=v,v",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _role_q2_panel(
    block,
    tile,
    valid,
    activation,
    peaks,
    a2,
    scales,
    I: tl.constexpr,
    M: tl.constexpr,
    GROUP: tl.constexpr,
    Q: tl.constexpr,
):
    groups: tl.constexpr = I // GROUP
    parts: tl.constexpr = GROUP // Q
    tiles: tl.constexpr = I // Q
    rows = block * M + tl.arange(0, M)
    cols = tile * Q + tl.arange(0, Q)
    group = tile // parts
    peak = tl.full((M,), 1.0e-4, tl.float32)
    for part in tl.static_range(parts):
        peak = tl.maximum(
            peak, tl.load(peaks + rows * tiles + group * parts + part, valid, 0.0)
        )
    v = tl.load(activation + rows[:, None] * I + cols[None, :], valid[:, None], 0.0)
    # Public gfx938 HT group-384 keeps the pre-round FP32 amax but
    # converts SwiGLU values to BF16 before the FP8 quantization.
    if GROUP == 384:
        v = v.to(tl.bfloat16).to(tl.float32)
    q = tl.minimum(
        448.0,
        tl.maximum(
            -448.0, (v.to(tl.float32) * 448.0) * _public_reciprocal(peak[:, None])
        ),
    )
    tl.store(a2 + rows[:, None] * I + cols[None, :], q.to(tl.float8e4nv))
    if tile % parts == 0:
        tl.store(scales + rows * groups + group, peak * (1.0 / 448.0))


@triton.jit
def _p1020_fp8_megamoe(
    peer_a,
    peer_s,
    peer_ids,
    peer_partial,
    peer_flags,
    partials,
    active_ids,
    mixing,
    output,
    counts,
    ends,
    ends2,
    routes,
    a1,
    a1_scale,
    w1,
    s1,
    activation,
    peaks,
    a2,
    a2_scale,
    w2,
    s2,
    done,
    released,
    rank_released,
    status,
    epoch_ptr,
    send_counts,
    count_peers,
    received,
    inbox,
    inbox_peers,
    input_ready,
    q2_ready,
    ring_ready,
    ring_retired,
    w1_owner,
    w1_mask,
    q2_mask,
    block_retired,
    gather_owners,
    gather_order,
    gather_arrivals,
    gather_publisher,
    w1_piece_mask,
    w1_piece_peaks,
    token_arrived_peers,
    w2_block_done,
    PE: tl.constexpr,
    WORLD: tl.constexpr,
    WORLD_POW2: tl.constexpr,
    NCTA: tl.constexpr,
    NCTA_POW2: tl.constexpr,
    LIMIT: tl.constexpr,
    TOKENS: tl.constexpr,
    RANK_SLOTS: tl.constexpr,
    E: tl.constexpr,
    EXPERTS: tl.constexpr,
    EPAD: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    TOP: tl.constexpr,
    M: tl.constexpr,
    M2: tl.constexpr,
    W1K: tl.constexpr,
    W2K: tl.constexpr,
    W2N: tl.constexpr,
    GROUP: tl.constexpr,
    SHORT: tl.constexpr,
    WIDE: tl.constexpr,
    OUTPUT_SCALE: tl.constexpr,
    RING_SLOTS: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    COMBINE_WIDTH: tl.constexpr = 512,
    W2_RETURN_WIDTH: tl.constexpr = 1,
    TILE_GATHER: tl.constexpr = False,
    W1_MM16: tl.constexpr = False,
    W2_MM16: tl.constexpr = False,
    W1_PANEL_PITCH: tl.constexpr = 0,
):
    GATHER_ROWS: tl.constexpr = 8 if GROUP == 128 else 16
    DISPATCH: tl.constexpr = 16 if GROUP == 128 else 16
    tl.static_assert(RING_SLOTS >= DISPATCH and RING_SLOTS % DISPATCH == 0)
    tl.static_assert(
        NCTA > DISPATCH and NCTA >= WORLD and WORLD == 8 and M == M2 and SHORT
    )
    GROUPS: tl.constexpr = I // GROUP
    PARTS: tl.constexpr = GROUP // 128
    SHARE_PROJECTION: tl.constexpr = TILE_GATHER and GROUP == 384
    BUNDLE: tl.constexpr = 1
    PIECES: tl.constexpr = triton.cdiv(PARTS, BUNDLE) if SHARE_PROJECTION else 1
    JOBS: tl.constexpr = GROUPS * PIECES
    W1_REGISTER_GROUP: tl.constexpr = True and TILE_GATHER
    EARLY_W2: tl.constexpr = 64 if (TILE_GATHER and GROUP == 384) else 0
    COMPUTE: tl.constexpr = NCTA - DISPATCH - EARLY_W2
    FULL: tl.constexpr = (1 << GROUPS) - 1
    COMPACT: tl.constexpr = TILE_GATHER and GROUP == 128 and RANK_SLOTS <= 256
    tl.static_assert(GROUP % 128 == 0 and I % GROUP == 0 and GROUPS < 32)
    pid = tl.program_id(0)
    epoch = tl.load(epoch_ptr)
    if (epoch <= 0) | (tl.load(status) != 0):
        tl.atomic_xchg(status, 1, sem="release", scope="sys")
        _p1020_poison_output(output, TOKENS, H, 512)
        return
    if TILE_GATHER:
        # Dynamic role claim: the earliest CTAs scheduled onto CUs claim leader,
        # interleaved Dispatch/W1 roles, and finally EARLY_W2 so forward progress
        # never requires 100% grid co-residency.
        role_id = _cta_atomic_add(ends2 + 4, 1)
        cur_parity = epoch & 1
        prev_parity = cur_parity ^ 1
        local_token_arrived = _p1020_peer_i32(token_arrived_peers, PE)
        if role_id == 0:
            local_flags = _p1020_peer_i32(peer_flags, PE)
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
                # safely clear the opposite parity buffer for epoch+1.
                for t_base in range(0, TOKENS, 256):
                    t_off = t_base + tl.arange(0, 256)
                    tl.store(
                        local_token_arrived + prev_parity * TOKENS + t_off,
                        0,
                        t_off < TOKENS,
                    )
                if not COMPACT:
                    ex_clr = tl.arange(0, triton.next_power_of_2(EXPERTS))
                    tl.store(
                        send_counts + prev_parity * EXPERTS + ex_clr,
                        0,
                        ex_clr < EXPERTS,
                    )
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
                    remote_flags = _p1020_peer_i32(peer_flags, peer)
                    tl.atomic_xchg(
                        remote_flags + PE, -epoch, sem="release", scope="sys"
                    )
            decision = _p1020_publish_epoch(
                rank_released,
                epoch,
                tl.where(peers_ready, epoch, -epoch),
            )
            ok = decision == epoch
            if not ok:
                tl.atomic_xchg(status, 1, sem="release", scope="sys")
                for peer in tl.static_range(0, WORLD):
                    remote_flags = _p1020_peer_i32(peer_flags, peer)
                    tl.atomic_xchg(
                        remote_flags + PE, -epoch, sem="release", scope="sys"
                    )
        else:
            decision = tl.full((), 0, tl.int32)
            spins = 0
            while (tl.abs(decision) < epoch) & (spins < LIMIT):
                decision = _cta_atomic_load_sys(rank_released)
                spins += 1
            if tl.abs(decision) < epoch:
                decision = _p1020_publish_epoch(rank_released, epoch, -epoch)
            ok = decision == epoch
            if not ok:
                tl.atomic_xchg(status, 1, sem="release", scope="sys")
        tl.debug_barrier()
        if not ok:
            _p1020_poison_output(output, TOKENS, H, 512)
            return
        if COMPACT:
            # Dynamic work-stealing route bitmap unpack: even 1 resident CTA finishes all E experts.
            words: tl.constexpr = triton.cdiv(RANK_SLOTS, 32)
            stride: tl.constexpr = triton.next_power_of_2(words)
            indices = tl.arange(0, WORLD * stride)
            src = indices // stride
            windex = indices % stride
            peer = tl.load(count_peers + src).to(tl.pointer_type(tl.uint32))
            route_bit = tl.arange(0, 32)
            route_flag = tl.full((32,), 1, tl.uint32) << route_bit
            e_more = tl.full((), True, tl.int1)
            while e_more:
                e_idx = _cta_atomic_add(ends2 + 6, 1)
                e_more = e_idx < E
                if e_more:
                    route_mask = tl.load(
                        peer
                        + 2 * EXPERTS
                        + (cur_parity * EXPERTS + PE * E + e_idx) * words
                        + windex,
                        windex < words,
                        0,
                    )
                    counts_word = _bw_popc(route_mask)
                    route_prefix = tl.cumsum(counts_word, 0) - counts_word
                    route_hit = (route_mask[:, None] & route_flag[None, :]) != 0
                    route_prior = _bw_popc(
                        route_mask[:, None] & (route_flag[None, :] - 1)
                    )
                    route_pos = (
                        src[:, None] * RANK_SLOTS
                        + windex[:, None] * 32
                        + route_bit[None, :]
                    )
                    tl.store(
                        routes
                        + e_idx * (WORLD * RANK_SLOTS)
                        + route_prefix[:, None]
                        + route_prior,
                        route_pos,
                        route_hit,
                    )
                    per_src = tl.sum(tl.reshape(counts_word, (WORLD, stride)), 1)
                    tl.store(received + e_idx * WORLD + tl.arange(0, WORLD), per_src)
                    tl.store(counts + e_idx, tl.sum(counts_word, 0))
                    tl.debug_barrier()
                    done_e = tl.atomic_add(ends2 + 2, 1, sem="acq_rel", scope="gpu")
                    tl.debug_barrier()
                    if done_e == E - 1:
                        ex = tl.arange(0, EPAD)
                        load = tl.load(counts + ex, ex < E, 0)
                        eprefix = tl.cumsum(tl.cdiv(load, M), 0)
                        tl.store(ends + ex, eprefix, ex < E)
                        tl.debug_barrier()
                        _p1020_publish_epoch(released + 3, epoch, epoch)
            decision = tl.full((), 0, tl.int32)
            spins = 0
            while (tl.abs(decision) < epoch) & (spins < LIMIT):
                decision = _cta_atomic_load_sys(released + 3)
                spins += 1
            if tl.abs(decision) < epoch:
                decision = _p1020_publish_epoch(released + 3, epoch, -epoch)
            ok = decision == epoch
            if not ok:
                tl.atomic_xchg(status, 1, sem="release", scope="sys")
            tl.debug_barrier()
            if not ok:
                _p1020_poison_output(output, TOKENS, H, 512)
                return
    else:
        role_id = pid
        cur_parity = epoch & 1
        prev_parity = cur_parity ^ 1
        local_token_arrived = _p1020_peer_i32(token_arrived_peers, PE)
        if pid == 0:
            ex = tl.arange(0, triton.next_power_of_2(EXPERTS))
            tl.store(send_counts + ex, 0, ex < EXPERTS)
            slots = tl.arange(0, RING_SLOTS)
            tl.store(ring_ready + slots, 0)
            tl.store(ring_retired + slots, 0)
            block_offsets = tl.arange(0, triton.next_power_of_2(MAX_BLOCKS))
            active = block_offsets < MAX_BLOCKS
            tl.store(w1_mask + block_offsets, 0, active)
            tl.store(q2_mask + block_offsets, 0, active)
            tl.store(gather_arrivals + block_offsets, 0, active)
            for group in range(GROUPS):
                tl.store(w1_owner + block_offsets * GROUPS + group, 0, active)
        ok = _p1020_rank_epoch_barrier(
            peer_flags,
            done,
            released,
            rank_released,
            status,
            epoch,
            0,
            0,
            PE,
            WORLD,
            WORLD_POW2,
            NCTA,
            NCTA_POW2,
            LIMIT,
            LEADER_INIT_ONLY=False,
        )
        if not ok:
            _p1020_poison_output(output, TOKENS, H, 512)
            return
        if pid < 4:
            _role_push(
                active_ids, send_counts, inbox_peers, PE, E, WORLD, RANK_SLOTS, 4
            )
        ok = _p1020_rank_epoch_barrier(
            peer_flags,
            done,
            released,
            rank_released,
            status,
            epoch,
            1,
            1,
            PE,
            WORLD,
            WORLD_POW2,
            NCTA,
            NCTA_POW2,
            LIMIT,
            True,
        )
        if not ok:
            _p1020_poison_output(output, TOKENS, H, 512)
            return
        if pid == 0:
            experts = tl.arange(0, EPAD)
            sources = tl.arange(0, WORLD)
            source_base = tl.load(count_peers + sources).to(tl.pointer_type(tl.int32))
            remote_count = tl.load(
                source_base[None, :] + PE * E + experts[:, None],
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
        if GROUP == 128:
            tl.debug_barrier()
            if pid == 0:
                decision = _p1020_publish_epoch(released + 3, epoch, epoch)
                ok = decision == epoch
            else:
                decision = tl.atomic_add(released + 3, 0, sem="acquire", scope="sys")
                spins = 0
                while (tl.abs(decision) < epoch) & (spins < LIMIT):
                    decision = tl.atomic_add(
                        released + 3, 0, sem="acquire", scope="sys"
                    )
                    spins += 1
                if tl.abs(decision) < epoch:
                    decision = _p1020_publish_epoch(released + 3, epoch, -epoch)
                ok = decision == epoch
            if not ok:
                tl.atomic_xchg(status, 1, sem="release", scope="sys")
            tl.debug_barrier()
        else:
            ok = _p1020_local_epoch_barrier(
                done, released, status, epoch, 3, NCTA, NCTA_POW2, LIMIT
            )
        if not ok:
            _p1020_poison_output(output, TOKENS, H, 512)
            return

    blocks = tl.load(ends + E - 1)
    running = tl.full((), True, tl.int1)
    # Interleave Dispatch Producers (even role_ids < 2*DISPATCH) with W1 Consumers
    # so any >=2 resident CTAs guarantee simultaneous Producer + Consumer progress.
    is_dispatch = (role_id < 2 * DISPATCH) & ((role_id & 1) == 0)
    is_early_w2 = (EARLY_W2 > 0) & (role_id >= NCTA - EARLY_W2)
    inbox_cur = inbox + (
        (cur_parity * (E * WORLD * RANK_SLOTS)) if (TILE_GATHER and not COMPACT) else 0
    )
    if TILE_GATHER and is_dispatch:
        d_more = tl.full((), True, tl.int1)
        while d_more & running:
            block = _cta_atomic_add(ends2 + 5, 1)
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
    elif (not TILE_GATHER) and pid < DISPATCH:
        block = 0
        while (block < blocks) & running:
            slot = block % RING_SLOTS
            generation = block // RING_SLOTS + 1
            expert, _, _ = _expert_tile(block, counts, ends, E, EPAD, M)
            first = tl.load(ends + expert - 1, expert > 0, 0)
            local_begin = (block - first) * M
            valid_rows = tl.minimum(M, tl.load(counts + expert) - local_begin)
            if pid < valid_rows:
                running = _role_wait(ring_retired + slot, generation - 1, status, LIMIT)
                if running:
                    for row in range(pid, valid_rows, DISPATCH):
                        logical_row = block * M + row
                        stamp = ((epoch.to(tl.uint32) << 2) | pid.to(tl.uint32)).to(
                            tl.int32
                        )
                        old_stamp = tl.atomic_xchg(
                            gather_owners + logical_row,
                            stamp,
                            sem="relaxed",
                            scope="gpu",
                        )
                        if (old_stamp.to(tl.uint32) >> 2) == epoch.to(tl.uint32):
                            tl.atomic_or(status, 8, sem="acq_rel", scope="sys")
                        _role_gather_row(
                            slot,
                            local_begin + row,
                            row,
                            expert,
                            valid_rows,
                            received,
                            inbox,
                            routes,
                            peer_a,
                            peer_s,
                            a1,
                            a1_scale,
                            WORLD,
                            RANK_SLOTS,
                            M,
                            H,
                            TOP,
                        )
                        tl.debug_barrier()
                        # Each acq_rel RMW acquires the earlier row producers.
                        arrival = tl.atomic_add(
                            gather_arrivals + block, 1, sem="acq_rel", scope="gpu"
                        )
                        tl.store(gather_order + logical_row, arrival)
                        if arrival == valid_rows - 1:
                            tl.store(gather_publisher + block, stamp)
                            tl.atomic_xchg(
                                input_ready + block, epoch, sem="release", scope="gpu"
                            )
                            tl.atomic_xchg(
                                ring_ready + slot,
                                generation,
                                sem="release",
                                scope="gpu",
                            )
            block += 1
    if (TILE_GATHER and (not is_early_w2)) or ((not TILE_GATHER) and pid >= DISPATCH):
        # Producers join the W1 work-stealing queue after publishing their last input block.
        # Single atomic inside the loop avoids LLVM TailMerging irreducible CFG (%irr.guard).
        if TILE_GATHER:
            w1_experts = tl.arange(0, EPAD)
            w1_ends = tl.load(ends + w1_experts, w1_experts < E, 0)
            task = tl.full((), 0, tl.int32)
            w1_more = tl.full((), True, tl.int1)
        else:
            task = pid - DISPATCH
            w1_more = task < blocks * JOBS
        while w1_more & running:
            if TILE_GATHER:
                task = _cta_atomic_add(ends2 + 1, 1)
                w1_more = task < blocks * JOBS
            if w1_more:
                block, group = task // JOBS, task % JOBS
                if TILE_GATHER:
                    # Pair only adjacent blocks of one expert in the same ring generation.
                    # The two CTAs reading a group's weights consume different M tiles.
                    tl.static_assert(RING_SLOTS % 2 == 0)
                    expert = tl.sum(
                        ((block >= w1_ends) & (w1_experts < E)).to(tl.int32), 0
                    )
                    first = tl.load(ends + expert - 1, expert > 0, 0)
                    end = tl.load(ends + expert)
                    window = block // RING_SLOTS * RING_SLOTS
                    start = tl.maximum(first, window)
                    stop = tl.minimum(end, window + RING_SLOTS)
                    offset = task - start * JOBS
                    extent = stop - start
                    if extent == 2:
                        block = start + (offset & 1)
                        group = offset >> 1
                    elif extent > 2:
                        block = start + offset % extent
                        group = offset // extent
                piece = group % PIECES
                group = group // PIECES
                slot = block % RING_SLOTS
                generation = block // RING_SLOTS + 1
                if TILE_GATHER and M == 16 and GROUP == 128 and RANK_SLOTS <= 256:
                    running = _role_wait(input_ready + block, epoch, status, LIMIT)
                else:
                    running = _role_wait(ring_ready + slot, generation, status, LIMIT)
                if running:
                    if (not SHARE_PROJECTION) and (not TILE_GATHER):
                        tl.store(w1_owner + block * GROUPS + group, pid + 1)
                    if TILE_GATHER:
                        valid = (block - first) * M + tl.arange(0, M) < tl.load(
                            counts + expert
                        )
                    else:
                        expert, _, valid = _expert_tile(block, counts, ends, E, EPAD, M)
                    group_ready = tl.full((), True, tl.int1)
                    if SHARE_PROJECTION:
                        tl.static_assert(BUNDLE == 1 and PIECES == PARTS)
                        self_panel = group * PARTS + piece
                        z_self, p_self = _role_w1_panel(
                            block,
                            slot,
                            self_panel,
                            expert,
                            valid,
                            a1,
                            a1_scale,
                            w1,
                            s1,
                            activation,
                            w1_piece_peaks,
                            H,
                            I,
                            M,
                            128,
                            W1K,
                            PREFETCH=True,
                            MM16=W1_MM16,
                            RETURN_TILE=True,
                            PANEL_PITCH=W1_PANEL_PITCH,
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
                            peak = tl.where(valid, tl.maximum(p_self, 1.0e-4), 1.0e-4)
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
                            inv = _public_reciprocal(peak[:, None])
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
                                    cols = group * GROUP + sub * 128 + tl.arange(0, 128)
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
                                a2_scale + rows * GROUPS + group, peak * (1.0 / 448.0)
                            )
                    elif PARTS == 1:
                        value, peak = _role_w1_panel(
                            block,
                            slot,
                            group,
                            expert,
                            valid,
                            a1,
                            a1_scale,
                            w1,
                            s1,
                            activation,
                            peaks,
                            H,
                            I,
                            M,
                            128,
                            W1K,
                            PREFETCH=TILE_GATHER,
                            MM16=W1_MM16,
                            PANEL_PITCH=W1_PANEL_PITCH,
                            RETURN_TILE=True,
                        )
                        peak = tl.where(valid, tl.maximum(peak, 1.0e-4), 1.0e-4)
                        rows = block * M + tl.arange(0, M)
                        cols = group * 128 + tl.arange(0, 128)
                        value = tl.where(valid[:, None], value, 0.0)
                        quantized = (value * 448.0) * _public_reciprocal(peak[:, None])
                        tl.store(
                            a2 + rows[:, None] * I + cols[None, :],
                            tl.minimum(448.0, tl.maximum(-448.0, quantized)).to(
                                tl.float8e4nv
                            ),
                        )
                        tl.store(a2_scale + rows * GROUPS + group, peak * (1.0 / 448.0))
                    elif W1_REGISTER_GROUP and PARTS >= 2:
                        v0, p0 = _role_w1_panel(
                            block,
                            slot,
                            group * PARTS + 0,
                            expert,
                            valid,
                            a1,
                            a1_scale,
                            w1,
                            s1,
                            activation,
                            peaks,
                            H,
                            I,
                            M,
                            128,
                            W1K,
                            PREFETCH=TILE_GATHER,
                            MM16=W1_MM16,
                            PANEL_PITCH=W1_PANEL_PITCH,
                            RETURN_TILE=True,
                        )
                        v1, p1 = _role_w1_panel(
                            block,
                            slot,
                            group * PARTS + 1,
                            expert,
                            valid,
                            a1,
                            a1_scale,
                            w1,
                            s1,
                            activation,
                            peaks,
                            H,
                            I,
                            M,
                            128,
                            W1K,
                            PREFETCH=TILE_GATHER,
                            MM16=W1_MM16,
                            PANEL_PITCH=W1_PANEL_PITCH,
                            RETURN_TILE=True,
                        )
                        if PARTS == 3:
                            v2, p2 = _role_w1_panel(
                                block,
                                slot,
                                group * PARTS + 2,
                                expert,
                                valid,
                                a1,
                                a1_scale,
                                w1,
                                s1,
                                activation,
                                peaks,
                                H,
                                I,
                                M,
                                128,
                                W1K,
                                PREFETCH=TILE_GATHER,
                                MM16=W1_MM16,
                                PANEL_PITCH=W1_PANEL_PITCH,
                                RETURN_TILE=True,
                            )
                        peak = tl.maximum(1.0e-4, tl.maximum(p0, p1))
                        if PARTS == 3:
                            peak = tl.maximum(peak, p2)
                        peak = tl.where(valid, peak, 1.0e-4)
                        rows = block * M + tl.arange(0, M)
                        cols = group * GROUP + tl.arange(0, 128)
                        out = a2 + rows[:, None] * I + cols[None, :]
                        inv = _public_reciprocal(peak[:, None])
                        for j in tl.static_range(PARTS):
                            if j == 0:
                                v = v0.to(tl.bfloat16)
                            elif j == 1:
                                v = v1.to(tl.bfloat16)
                            else:
                                v = v2.to(tl.bfloat16)
                            x = (
                                tl.where(valid[:, None], v.to(tl.float32), 0.0) * 448.0
                            ) * inv
                            q = tl.minimum(448.0, tl.maximum(-448.0, x))
                            tl.store(out + j * 128, q.to(tl.float8e4nv))
                        tl.store(a2_scale + rows * GROUPS + group, peak * (1.0 / 448.0))
                    else:
                        for part in range(PARTS):
                            panel = group * PARTS + part
                            _role_w1_panel(
                                block,
                                slot,
                                panel,
                                expert,
                                valid,
                                a1,
                                a1_scale,
                                w1,
                                s1,
                                activation,
                                peaks,
                                H,
                                I,
                                M,
                                128,
                                W1K,
                                PREFETCH=TILE_GATHER,
                                MM16=W1_MM16,
                                PANEL_PITCH=W1_PANEL_PITCH,
                            )
                    if group_ready:
                        tl.debug_barrier()
                        if (
                            TILE_GATHER
                            and M == 16
                            and GROUP == 128
                            and RANK_SLOTS <= 256
                        ):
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
                            if (not TILE_GATHER) or (
                                M == 16 and GROUP == 128 and RANK_SLOTS <= 256
                            ):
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
                            ratio = previous_sf * _public_reciprocal(current_sf)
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
                            if not TILE_GATHER:
                                tl.store(q2_mask + block, FULL)
                            tl.atomic_xchg(
                                q2_ready + block, epoch, sem="release", scope="gpu"
                            )
            if not TILE_GATHER:
                task += COMPUTE
                w1_more = task < blocks * JOBS

    DUAL_W2: tl.constexpr = TILE_GATHER and GROUP == 384 and W2_MM16 and M >= 64
    panels: tl.constexpr = (H // (2 * W2N)) if DUAL_W2 else (H // W2N)
    if TILE_GATHER:
        expert_lanes = tl.arange(0, EPAD)
        expert_ends = tl.load(ends + expert_lanes, expert_lanes < E, 0)
        job = tl.full((), 0, tl.int32)
        w2_more = tl.full((), True, tl.int1)
    else:
        job = pid
        w2_more = job < blocks * panels
    while w2_more & running:
        if TILE_GATHER:
            job = _cta_atomic_add(ends2, 1)
            w2_more = job < blocks * panels
        if w2_more:
            block, panel = job // panels, job % panels
            if TILE_GATHER:
                # Adjacent tickets reuse the same weight panel on consecutive M blocks.
                expert = tl.sum(
                    ((block >= expert_ends) & (expert_lanes < E)).to(tl.int32), 0
                )
                first = tl.load(ends + expert - 1, expert > 0, 0)
                block_count = tl.load(ends + expert) - first
                ticket_in_expert = job - first * panels
                if block_count == 1:
                    block, panel = first, ticket_in_expert
                elif block_count == 2:
                    block = first + (ticket_in_expert & 1)
                    panel = ticket_in_expert >> 1
                else:
                    block = first + ticket_in_expert % block_count
                    panel = ticket_in_expert // block_count
            if (
                TILE_GATHER
                and M == 16
                and GROUP == 128
                and RANK_SLOTS <= 256
                and not W2_MM16
            ):
                running = _compact_acquire_all(
                    w1_piece_mask, block, epoch, status, LIMIT
                )
            else:
                running = _role_wait(q2_ready + block, epoch, status, LIMIT)
            if running:
                if not TILE_GATHER:
                    expert, _, _ = _expert_tile(block, counts, ends, E, EPAD, M)
                    first = tl.load(ends + expert - 1, expert > 0, 0)
                local_begin = (block - first) * M
                live_rows = tl.load(counts + expert) - local_begin
                if DUAL_W2:
                    if live_rows <= 32:
                        _p1020_w2_dual_panel_ret8(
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
                            peer_partial,
                            RANK_SLOTS,
                            H,
                            I,
                            GROUP,
                            min(M, 32),
                            W2N,
                            W2K,
                            MM16=True,
                        )
                    else:
                        _p1020_w2_dual_panel_ret8(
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
                            peer_partial,
                            RANK_SLOTS,
                            H,
                            I,
                            GROUP,
                            M,
                            W2N,
                            W2K,
                            MM16=True,
                        )
                elif TILE_GATHER and live_rows <= 32:
                    _p1020_w2_tail_tile(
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
                        peer_partial,
                        RANK_SLOTS,
                        H,
                        I,
                        GROUP,
                        min(M, 32),
                        W2N,
                        W2K,
                        (
                            8
                            if (TILE_GATHER and GROUP == 384)
                            else (4 if TILE_GATHER else 1)
                        ),
                        1,
                        MM16=W2_MM16,
                    )
                else:
                    _p1020_w2_tail_tile(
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
                        peer_partial,
                        RANK_SLOTS,
                        H,
                        I,
                        GROUP,
                        M,
                        W2N,
                        W2K,
                        (
                            8
                            if (TILE_GATHER and GROUP == 384)
                            else (4 if TILE_GATHER else 1)
                        ),
                        1,
                        MM16=W2_MM16,
                    )
                if TILE_GATHER:
                    # Drain any pending inline-ASM global_store_dwordx4 remote partial writes
                    # on every warp BEFORE the CTA barrier and block completion counter.
                    tl.inline_asm_elementwise(
                        "s_waitcnt vmcnt(0)\nv_mov_b32 $0, 0",
                        "=v,~{memory}",
                        [],
                        dtype=tl.int32,
                        is_pure=False,
                        pack=1,
                    )
                    tl.debug_barrier()
                    done_panels = tl.atomic_add(
                        w2_block_done + block, 1, sem="acq_rel", scope="sys"
                    )
                    tl.debug_barrier()
                    if done_panels == panels - 1:
                        # Last panel for this M-block has acquired all panels' remote partial
                        # writes. Atomically increment per-token arrival count on each source rank.
                        sig_lane = tl.arange(0, M)
                        sig_valid = sig_lane < live_rows
                        sig_route = tl.load(
                            routes
                            + expert * (WORLD * RANK_SLOTS)
                            + local_begin
                            + sig_lane,
                            sig_valid,
                            0,
                        )
                        sig_rank = sig_route // RANK_SLOTS
                        sig_tok = (sig_route % RANK_SLOTS) // TOP
                        sig_arr = tl.load(token_arrived_peers + sig_rank).to(
                            tl.pointer_type(tl.int32)
                        )
                        tl.atomic_add(
                            sig_arr + cur_parity * TOKENS + sig_tok,
                            1,
                            mask=sig_valid,
                            sem="release",
                            scope="sys",
                        )
        if not TILE_GATHER:
            job += NCTA
            w2_more = job < blocks * panels
    if TILE_GATHER:
        if not running:
            _p1020_poison_output(output, TOKENS, H, 512)
            return
        # Weave per-token arrival-driven combine: NO tail tag-2 all-rank barrier and
        # NO full-grid barrier. Any free CTA slices arrived tokens along H dynamically.
        _weave_combine_1d(
            local_token_arrived,
            cur_parity,
            ends2 + 3,
            status,
            LIMIT,
            partials,
            active_ids,
            mixing,
            output,
            TOKENS,
            H,
            TOP,
            EXPERTS,
            COMBINE_WIDTH,
            OUTPUT_SCALE,
        )
    else:
        ok = _p1020_rank_epoch_barrier(
            peer_flags,
            done,
            released,
            rank_released,
            status,
            epoch,
            6,
            2,
            PE,
            WORLD,
            WORLD_POW2,
            NCTA,
            NCTA_POW2,
            LIMIT,
            True,
            OUTPUT_PREPUBLISHED=False,
        )
        if not ok:
            _p1020_poison_output(output, TOKENS, H, 512)
            return
        _p1020_combine_1d(
            partials,
            active_ids,
            mixing,
            output,
            TOKENS,
            H,
            TOP,
            EXPERTS,
            COMBINE_WIDTH,
            OUTPUT_SCALE,
        )


@triton.jit
def _p1020_w2_tail_tile(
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
    peers,
    RANK_SLOTS: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    COMPUTE_M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    RETURN_WIDTH: tl.constexpr,
    WEIGHT_LAYOUT: tl.constexpr,
    MM16: tl.constexpr = False,
):
    groups: tl.constexpr = I // GROUP
    tiles: tl.constexpr = H // N
    capacity: tl.constexpr = RANK_SLOTS * 8
    lane = tl.arange(0, COMPUTE_M)
    rows = storage_begin + lane
    local_row = local_begin + lane
    valid = lane < live_rows
    cols = tile * N + tl.arange(0, N)
    kk = tl.arange(0, K)
    a = a2 + rows[:, None] * I + kk[None, :]
    if WEIGHT_LAYOUT == 0:
        b = w + expert.to(tl.int64) * (H * I) + cols[None, :] * I + kk[:, None]
        stride: tl.constexpr = K
    else:
        panel = w + (expert.to(tl.int64) * tiles + tile) * (N * I)
        ncols = tl.arange(0, N)
        packed_k: tl.constexpr = 128
        b = panel + ncols[None, :] * packed_k + kk[:, None]
        stride: tl.constexpr = N * packed_k
    acc = tl.full((COMPUTE_M, N), 0.0, tl.float32)
    row_scales = scales + rows * groups
    if (MM16 or (WEIGHT_LAYOUT and K == 128 and N == 128)) and groups % 2 == 0:
        tl.static_assert(K == 128 and N == 128)
        rcol = tl.arange(0, 2)
        weight_base = w + (expert.to(tl.int64) * tiles + tile) * I * N
        for batch in range(groups // 2):
            gcol = batch * 2 + rcol
            if GROUP == 128:
                rp = (
                    ratios
                    + storage_begin * groups
                    + gcol[None, :] * COMPUTE_M
                    + lane[:, None]
                )
            else:
                rp = ratios + rows[:, None] * groups + gcol[None, :]
            if WEIGHT_LAYOUT == 1 and not MM16 and GROUP == 128 and COMPUTE_M == 16:
                sf0 = tl.load(row_scales + batch * 2)
                sf1 = tl.load(row_scales + batch * 2 + 1)
                previous = tl.load(row_scales + tl.maximum(batch * 2 - 1, 0))
                r0 = previous * _public_reciprocal(sf0)
                r1 = sf0 * _public_reciprocal(sf1)
            else:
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
                    if MM16:
                        weight = _load_mm16_weights(weight_base + k * N, K, N)
                    else:
                        weight = tl.load(b + (k // K) * stride)
                    acc = tl.dot(tl.load(a + k), weight, acc)
    else:
        for group in range(groups):
            if group > 0:
                if GROUP == 128:
                    ratio = tl.load(
                        ratios + storage_begin * groups + group * COMPUTE_M + lane
                    )
                else:
                    ratio = tl.load(ratios + rows * groups + group)
                acc = acc * ratio[:, None]
            for block_k in tl.static_range(GROUP // K):
                k = group * GROUP + block_k * K
                if MM16:
                    tl.static_assert(N == 128 and K == 128)
                    slab = w + ((expert.to(tl.int64) * tiles + tile) * I + k) * N
                    weight = _load_mm16_weights(slab, K, N)
                    acc = tl.dot(tl.load(a + k), weight, acc)
                elif WEIGHT_LAYOUT and K == 64:
                    offset = k // packed_k * stride + k % packed_k
                    acc = tl.dot(tl.load(a + k), tl.load(b + offset), acc)
                else:
                    acc = tl.dot(tl.load(a + k), tl.load(b + k // K * stride), acc)
    if WEIGHT_LAYOUT == 1 and not MM16 and GROUP == 128 and COMPUTE_M == 16:
        final_scale = tl.load(row_scales + groups - 1)
    elif GROUP == 128:
        final_scale = tl.load(ratios + storage_begin * groups + lane)
    else:
        final_scale = tl.load(row_scales + groups - 1)
    total_acc = acc * final_scale[:, None]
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
        even, odd = tl.split(tl.reshape(bits, (COMPUTE_M, N // 8, 2, 2, 2)))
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
            lo, hi = tl.split(tl.reshape(bits, (COMPUTE_M, N // 2, 2)))
            data = lo.to(tl.uint32) | (hi.to(tl.uint32) << 16)
            remote = mapped.to(tl.pointer_type(tl.uint32))
        else:
            even, odd = tl.split(tl.reshape(bits, (COMPUTE_M, N // 4, 2, 2)))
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
def _p1020_w2_dual_panel_ret8(
    expert,
    pair_id,
    local_begin,
    storage_begin,
    live_rows,
    routes,
    a2,
    scales,
    ratios,
    w,
    w_scale,
    peers,
    RANK_SLOTS: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    COMPUTE_M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    MM16: tl.constexpr = True,
):
    groups: tl.constexpr = I // GROUP
    tiles: tl.constexpr = H // N
    capacity: tl.constexpr = RANK_SLOTS * 8
    lane = tl.arange(0, COMPUTE_M)
    rows = storage_begin + lane
    local_row = local_begin + lane
    valid = lane < live_rows
    tile0 = pair_id * 2
    tile1 = tile0 + 1
    cols0 = tile0 * N + tl.arange(0, N)
    cols1 = tile1 * N + tl.arange(0, N)
    kk = tl.arange(0, K)
    a = a2 + rows[:, None] * I + kk[None, :]
    acc0 = tl.full((COMPUTE_M, N), 0.0, tl.float32)
    acc1 = tl.full((COMPUTE_M, N), 0.0, tl.float32)
    row_scales = scales + rows * groups
    rcol = tl.arange(0, 2)
    wbase0 = w + (expert.to(tl.int64) * tiles + tile0) * I * N
    wbase1 = w + (expert.to(tl.int64) * tiles + tile1) * I * N
    tl.static_assert(MM16 and K == 128 and N == 128 and groups % 2 == 0)
    for batch in range(groups // 2):
        gcol = batch * 2 + rcol
        rp = ratios + rows[:, None] * groups + gcol[None, :]
        packed_ratios = tl.load(rp, (rcol[None, :] < 2) & (gcol[None, :] > 0), 1.0)
        r0, r1 = tl.split(packed_ratios)
        for sub in tl.static_range(2):
            group = batch * 2 + sub
            ratio = r0 if sub == 0 else r1
            if group > 0:
                acc0 = acc0 * ratio[:, None]
                acc1 = acc1 * ratio[:, None]
            for piece in tl.static_range(GROUP // K):
                k = group * GROUP + piece * K
                a_tile = tl.load(a + k)
                w0 = _load_mm16_weights(wbase0 + k * N, K, N)
                acc0 = tl.dot(a_tile, w0, acc0)
                w1 = _load_mm16_weights(wbase1 + k * N, K, N)
                acc1 = tl.dot(a_tile, w1, acc1)
    final_scale = tl.load(row_scales + groups - 1)
    route = tl.load(routes + expert * capacity + local_row, valid, 0)
    mapped = tl.load(peers + route // RANK_SLOTS)
    slot = route % RANK_SLOTS
    active = tl.broadcast_to(valid[:, None], (COMPUTE_M, N // 8))
    for p_idx in tl.static_range(2):
        tile = tile0 if p_idx == 0 else tile1
        cols = cols0 if p_idx == 0 else cols1
        tot = (acc0 if p_idx == 0 else acc1) * final_scale[:, None]
        ws = tl.load(w_scale + expert * H + cols)
        launched = tot * ws[None, :]
        bits = launched.to(tl.bfloat16).to(tl.uint16, bitcast=True)
        even, odd = tl.split(tl.reshape(bits, (COMPUTE_M, N // 8, 2, 2, 2)))
        p04, p26 = tl.split(even)
        p15, p37 = tl.split(odd)
        bf0, bf4 = tl.split(p04)
        bf2, bf6 = tl.split(p26)
        bf1, bf5 = tl.split(p15)
        bf3, bf7 = tl.split(p37)
        w0 = bf0.to(tl.uint32) | (bf1.to(tl.uint32) << 16)
        w1 = bf2.to(tl.uint32) | (bf3.to(tl.uint32) << 16)
        w2_u = bf4.to(tl.uint32) | (bf5.to(tl.uint32) << 16)
        w3 = bf6.to(tl.uint32) | (bf7.to(tl.uint32) << 16)
        subtiles = tile * (N // 8) + tl.arange(0, N // 8)
        dest = (
            mapped[:, None].to(tl.uint64)
            + (slot[:, None] * H + subtiles[None, :] * 8).to(tl.uint64) * 2
        )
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


class _PersistentSyncState:
    """Cross-rank and local barriers for the cooperative eager workspace.

    All ranks must construct and close them collectively in the same order.
    The caller checks cooperative grid capacity for each compiled signature.
    """

    def __init__(self, ncta, *, tokens=_MAX_TOKENS, group=None, device=None):
        if not dist.is_initialized():
            raise RuntimeError("distributed group must be initialized")
        world = dist.get_world_size(group)
        if world != _WORLD:
            raise ValueError("persistent FP8 MegaMoE requires EP8")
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
            self.flags = self._slab.view(0, (3 * world,), torch.int32)
            self.flag_peers = self._slab.pointers(0)
            self.token_arrived = self._slab.view(
                token_arrived_offset, (2, int(tokens)), torch.int32
            )
            self.token_arrived_peers = self._slab.pointers(token_arrived_offset)
            self.done = torch.zeros((7, ncta), dtype=torch.int32, device=device)
            self.released = torch.zeros(7, dtype=torch.int32, device=device)
            self.rank_released = torch.zeros(3, dtype=torch.int32, device=device)
        except Exception as exc:
            allocation_error = str(exc)
        errors = [None] * world
        dist.all_gather_object(errors, allocation_error, group=group)
        if any(error is not None for error in errors):
            self._slab.close()
            self._slab = None
            raise RuntimeError(f"persistent state allocation failed: {errors}")

    def close(self):
        if self._slab is not None:
            self._slab.close()
            self._slab = None
            self.flags = self.flag_peers = None
            self.token_arrived = self.token_arrived_peers = None
            self.done = self.released = self.rank_released = None


@dataclass(frozen=True)
class HygonFP8MegaMoEPersistentWeights:
    """FP8 expert weights prepared with the persistent W1 and W2 layouts."""

    _storage: tuple
    _compact_storage: tuple | None = None


class HygonFP8MegaMoEPersistentWorkspace(HygonFP8MegaMoEWorkspace):
    """Persistent FP8 pipeline on gfx938, with optional HIP Graph recording.

    Every rank warms and calls the same token bucket in the same order. Calls
    use one stream per workspace. A failed epoch poisons the result and leaves
    a sticky status. Recreate the workspace collectively before retrying.
    In graph_mode all calls use an ordinary HIP launch on dedicated devices.
    Serialize eager execution and graph replays using this workspace. Warm up
    outside capture and keep the workspace and weights alive until graphs close.
    """

    _prepared_weights_class = HygonFP8MegaMoEPersistentWeights
    _prepared_w1_k = 128

    def __init__(
        self,
        tokens,
        *,
        group=None,
        device=None,
        ncta=None,
        graph_mode=False,
        local_scratch_pool=None,
    ):
        super().__init__(
            tokens,
            group=group,
            device=device,
            _allocate_a1=False,
            _shared_local_pool=local_scratch_pool,
        )
        self._graph_mode = graph_mode
        self._local_scratch_pool = local_scratch_pool
        self._persistent_sync = None
        self._route_slab = None
        self._persistent_launchers = {}
        self._call_args = {}
        self._persistent_stream = None
        expected_routes = tokens * _WORLD * _TOP_K
        self._persistent_m = (
            16
            if expected_routes <= 12 * _EXPERTS
            else 32 if expected_routes <= 20 * _EXPERTS else min(self._block_m, 64)
        )
        self._tile_gather = True
        self._ring_slots = 128 if self._tile_gather else _INPUT_RING_SLOTS
        expected_ctas = 192 if self._quant_group == 128 else 256
        if ncta is None:
            ncta = expected_ctas
        # Initialize padded rows before replacing A1 with a bounded input ring.
        error = None
        try:
            if local_scratch_pool is None:
                for tensor in (
                    self._activation_peaks,
                    self._a2,
                    self._a2_scale,
                ):
                    tensor.zero_()
            max_blocks = self._a2.shape[0] // self._persistent_m
            if (
                self._tile_gather
                and self._persistent_m == 16
                and self._quant_group == 128
                and tokens * _TOP_K <= 256
            ):
                # A route distribution can leave one partial M tile per local expert.
                # Size for the already allocated padded expert pool on this rank.
                self._ring_slots = max(
                    self._ring_slots, triton.next_power_of_2(max_blocks)
                )
            ring_rows = self._ring_slots * self._persistent_m
            act_dtype = torch.float32 if self._quant_group == 128 else torch.bfloat16
            act_rows = ring_rows if self._tile_gather else self._a2.shape[0]
            if local_scratch_pool is not None:
                self._a1 = local_scratch_pool.view(
                    "ring_a1", (ring_rows, _HIDDEN), torch.float8_e4m3fn, self.device
                )
                self._a1_scale = local_scratch_pool.view(
                    "ring_a1_scale", (ring_rows,), torch.float32, self.device
                )
                self._activation = local_scratch_pool.view(
                    "activation", (act_rows, _INTERMEDIATE), act_dtype, self.device
                )
            else:
                self._a1 = torch.empty(
                    (ring_rows, _HIDDEN), dtype=torch.float8_e4m3fn, device=self.device
                )
                self._a1_scale = torch.empty(
                    ring_rows, dtype=torch.float32, device=self.device
                )
                self._activation = torch.zeros(
                    (act_rows, _INTERMEDIATE), dtype=act_dtype, device=self.device
                )
            self._ring_ready = torch.zeros(
                self._ring_slots, dtype=torch.int32, device=self.device
            )
            self._ring_retired = torch.zeros_like(self._ring_ready)
            self._block_input_ready = torch.zeros(
                max_blocks, dtype=torch.int32, device=self.device
            )
            self._block_q2_ready = torch.zeros_like(self._block_input_ready)
            if self._quant_group == 128 and tokens * _TOP_K <= 256:
                self._w2_ends = torch.empty(
                    _LOCAL_EXPERTS + max_blocks, dtype=torch.int32, device=self.device
                )
            groups = _INTERMEDIATE // self._quant_group
            self._w1_owner = torch.empty(
                (max_blocks, groups), dtype=torch.int32, device=self.device
            )
            # Synchronization/epoch masks remain strictly per-workspace (tiny, <32 KiB)
            # so Prefill bitmasks (0..7) can never collide with Decode epoch stamps (1, 2, ...).
            self._w1_piece_mask = torch.zeros_like(self._w1_owner)
            wpp_shape = (
                (ring_rows, _INTERMEDIATE // 128)
                if self._tile_gather
                else self._activation_peaks.shape
            )
            if local_scratch_pool is not None:
                self._w1_piece_peaks = local_scratch_pool.view(
                    "w1_piece_peaks",
                    wpp_shape,
                    self._activation_peaks.dtype,
                    self.device,
                )
            else:
                self._w1_piece_peaks = torch.empty(
                    wpp_shape, dtype=self._activation_peaks.dtype, device=self.device
                )
            self._w1_mask = torch.empty_like(self._block_input_ready)
            self._w2_block_done = torch.zeros_like(self._block_input_ready)
            self._q2_mask = torch.empty_like(self._block_input_ready)
            self._block_retired = torch.zeros_like(self._block_input_ready)
            # Non-TILE_GATHER gather debug buffers are unused when _tile_gather is True.
            if self._tile_gather:
                tiny = torch.zeros(1, dtype=torch.int32, device=self.device)
                self._gather_owners = tiny
                self._gather_order = tiny
                self._gather_arrivals = torch.empty_like(self._block_input_ready)
                self._gather_publisher = tiny
            else:
                self._gather_owners = torch.zeros(
                    (max_blocks, self._persistent_m),
                    dtype=torch.int32,
                    device=self.device,
                )
                self._gather_order = torch.empty_like(self._gather_owners)
                self._gather_arrivals = torch.empty_like(self._block_input_ready)
                self._gather_publisher = torch.empty_like(self._block_input_ready)
            self._received = torch.empty(
                (_LOCAL_EXPERTS, _WORLD), dtype=torch.int32, device=self.device
            )
        except Exception as exc:
            error = str(exc)
        errors = [None] * _WORLD
        dist.all_gather_object(errors, error, group=group)
        if any(error is not None for error in errors):
            super().close()
            raise RuntimeError(f"persistent scratch initialization failed: {errors}")
        try:
            self._persistent_sync = _PersistentSyncState(
                ncta, tokens=tokens, group=group, device=self.device
            )
            if self._persistent_sync.ncta != expected_ctas:
                raise ValueError(
                    f"Persistent FP8 MegaMoE requires a {expected_ctas} CTA grid in this mode"
                )
            mask_words = (
                triton.cdiv(tokens * _TOP_K, 32)
                if self._tile_gather
                and self._quant_group == 128
                and tokens * _TOP_K <= 256
                else 0
            )
            inbox_shape = (
                (16,) if mask_words else (2, _LOCAL_EXPERTS, _WORLD, tokens * _TOP_K)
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
                    count = 1 + triton.cdiv(prep_grid, 16)
                    self._prep_completion = torch.zeros(
                        count, dtype=torch.int32, device=self.device
                    )
                else:
                    prep_grid = tokens + triton.cdiv(tokens * _TOP_K, 128)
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

    def close(self):
        if self._route_slab is not None:
            self._route_slab.close()
            self._route_slab = None
        if self._persistent_sync is not None:
            self._persistent_sync.close()
            self._persistent_sync = None
        self._call_args.clear()
        self._persistent_launchers.clear()
        super().close()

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
        torch.cuda.synchronize(self.device)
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
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and not self._graph_mode:
            raise NotImplementedError(
                "cooperative persistent MegaMoE requires an eager HIP stream"
            )
        if capturing and compile_only:
            raise RuntimeError("warm up the persistent workspace before Graph capture")

        w1, s1, w2, s2 = packed
        key = (topk_ids.dtype, placement is not None, float(output_scale))
        if w2.ndim == 5:
            # Previously prepared N-major weights keep their original lowering.
            key = key + ("w2_n_major",)
        elif w2.ndim != 11:
            raise ValueError("unrecognized persistent W2 weight layout")
        mm16_weights = w1.ndim == 12
        if mm16_weights and w1.stride(1) != 256 * _HIDDEN:
            key = key + (w1.stride(1),)
        if compile_only:
            args_prep = (
                hidden,
                topk_ids,
                topk_weights,
                placement if placement is not None else topk_ids,
                *self._staging,
                self._epoch,
                self.sync_status,
            )
            if self._mask_words:
                args_prep += (
                    self._route_bits,
                    self._prep_completion,
                    self._persistent_sync.flag_peers,
                    self._w2_ends,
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
                    self._w2_ends,
                    self._ring_ready,
                    self._ring_retired,
                    self._w1_mask,
                    self._w2_block_done,
                )
            _, _, _, ids, mixing = self._staging
            peer_a, peer_s, peer_ids, peer_partial, _ = self._peers
            sync = self._persistent_sync
            args_main = (
                peer_a,
                peer_s,
                peer_ids,
                peer_partial,
                sync.flag_peers,
                self._partials,
                ids,
                mixing,
                self._output,
                self._counts,
                self._ends,
                self._w2_ends,
                self._routes,
                self._a1,
                self._a1_scale,
                w1,
                s1,
                self._activation,
                self._activation_peaks,
                self._a2,
                self._a2_scale,
                w2,
                s2,
                sync.done,
                sync.released,
                sync.rank_released,
                self.sync_status,
                self._epoch,
                self._send_counts,
                self._count_peers,
                self._received,
                self._route_inbox,
                self._inbox_peers,
                self._block_input_ready,
                self._block_q2_ready,
                self._ring_ready,
                self._ring_retired,
                self._w1_owner,
                self._w1_mask,
                self._q2_mask,
                self._block_retired,
                self._gather_owners,
                self._gather_order,
                self._gather_arrivals,
                self._gather_publisher,
                self._w1_piece_mask,
                self._w1_piece_peaks,
                sync.token_arrived_peers,
                self._w2_block_done,
            )
            self._warmup_persistent(key, args_prep, args_main)
            ref = lambda t: t

            # Output and status are exposed to the caller. Let the launcher resolve them.
            def internal(index, tensor):
                return tensor if index in (8, 26) else ref(tensor)

            self._call_args[key] = (
                tuple(
                    ref(t) if t is not self.sync_status else t for t in args_prep[4:]
                ),
                tuple(internal(i, t) for i, t in enumerate(args_main[:15])),
                tuple(ref(t) for t in args_main[17:21]),
                tuple(internal(i, t) for i, t in enumerate(args_main[23:], 23)),
            )
            return
        place = placement if placement is not None else topk_ids
        if any(
            tensor.data_ptr() % 16
            for tensor in (hidden, topk_ids, topk_weights, place, *packed)
        ):
            raise ValueError(
                "persistent MegaMoE requires 16-byte-aligned input and weight bases"
            )
        if mm16_weights != self._tile_gather:
            raise ValueError("prepare W1 weights with the workspace's gather mode")
        if key not in self._persistent_launchers:
            raise RuntimeError(
                "collectively warm up this persistent signature before first use"
            )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if not self._graph_mode and self._persistent_stream is None:
            self._persistent_stream = stream
        if not self._graph_mode and self._persistent_stream != stream:
            raise RuntimeError(
                "persistent MegaMoE workspace belongs to one eager stream"
            )
        (prep, main, prep_constants, main_constants), _, _ = self._persistent_launchers[
            key
        ]
        tail, head, middle, end = self._call_args[key]
        prep(
            hidden, topk_ids, topk_weights, place, *tail, *prep_constants, stream=stream
        )
        main(*head, w1, s1, *middle, w2, s2, *end, *main_constants, stream=stream)

    def _warmup_persistent(self, key, args_prep, args_main):
        group = self._slab.group
        ncta = self._persistent_sync.ncta
        prep_grid, main_grid = (self.tokens, 1, 1), (ncta, 1, 1)
        local_error = None
        launchers = None
        try:
            if any(tensor.data_ptr() % 16 for tensor in (*args_prep, *args_main)):
                raise ValueError("persistent MegaMoE requires 16-byte-aligned bases")
            if (args_main[15].ndim == 12) != self._tile_gather:
                raise ValueError("prepare W1 weights with the workspace's gather mode")
            prep_constants = dict(HAS_PLACEMENT=key[1], ADVANCE_EPOCH=True)
            prep_kernel = _prepare_hidden
            if self._mask_words:
                prep_kernel = _bw_prepare_bitmaps
                prep_constants.update(PE=self.rank)
                prep_constants.update(
                    ROWS=self.tokens,
                    TILE_E=16,
                    MAX_BLOCKS=self._block_input_ready.numel(),
                    RING_SLOTS=self._ring_slots,
                    NCTA=ncta,
                )
                prep_grid = (
                    self.tokens + triton.cdiv(_EXPERTS, 16) * self._mask_words,
                    1,
                    1,
                )
            else:
                prep_kernel = _bw_prepare_routed
                prep_constants.update(
                    ROWS=self.tokens,
                    PE=self.rank,
                    MAX_BLOCKS=self._block_input_ready.numel(),
                    RING_SLOTS=self._ring_slots,
                )
                prep_grid = (self.tokens + triton.cdiv(self.tokens * _TOP_K, 128), 1, 1)
            main_constants = dict(
                PE=self.rank,
                WORLD=_WORLD,
                WORLD_POW2=8,
                NCTA=ncta,
                NCTA_POW2=triton.next_power_of_2(ncta),
                LIMIT=_MAX_SPINS,
                TOKENS=self.tokens,
                RANK_SLOTS=self.tokens * _TOP_K,
                E=_LOCAL_EXPERTS,
                EXPERTS=_EXPERTS,
                EPAD=64,
                H=_HIDDEN,
                I=_INTERMEDIATE,
                TOP=_TOP_K,
                M=self._persistent_m,
                M2=self._persistent_m,
                W1K=128,
                W2K=128,
                W2N=128,
                GROUP=self._quant_group,
                SHORT=True,
                WIDE=False,
                W2_RETURN_WIDTH=1,
                COMBINE_WIDTH=(
                    1024 if self.tokens * ((_HIDDEN + 1023) // 1024) >= ncta else 512
                ),
                OUTPUT_SCALE=key[2],
                RING_SLOTS=self._ring_slots,
                MAX_BLOCKS=self._block_input_ready.numel(),
                TILE_GATHER=self._tile_gather,
                W1_MM16=args_main[15].ndim == 12,
                W1_PANEL_PITCH=(
                    args_main[15].stride(1) if args_main[15].ndim == 12 else 0
                ),
                W2_MM16=args_main[21].ndim == 11,
            )
            prep = prep_kernel.warmup(
                *args_prep, grid=prep_grid, num_warps=4, **prep_constants
            )
            main = _p1020_fp8_megamoe.warmup(
                *args_main,
                grid=main_grid,
                num_warps=8 if self._persistent_m <= 16 else 4,
                num_stages=1,
                launch_cooperative_grid=not self._graph_mode,
                kpack=2 if self._quant_group in (256, 384) else 1,
                **main_constants,
            )
            if hasattr(prep, "result"):
                prep = prep.result()
            if hasattr(main, "result"):
                main = main.result()
            # Pin the very handle whose occupancy is checked. A later JIT
            # lookup cannot replace it with a different specialization.
            launchers = (
                prep[prep_grid],
                main[main_grid],
                tuple(
                    prep_constants[name]
                    for name in prep_kernel.arg_names[len(args_prep) :]
                ),
                tuple(
                    main_constants[name]
                    for name in _p1020_fp8_megamoe.arg_names[len(args_main) :]
                ),
            )
            occupancy = (
                _hip_runtime().hipModuleOccupancyMaxActiveBlocksPerMultiprocessor
            )
            occupancy.argtypes = (
                ct.POINTER(ct.c_int),
                ct.c_void_p,
                ct.c_int,
                ct.c_size_t,
            )
            occupancy.restype = ct.c_int
            blocks = ct.c_int()
            _hip_call(
                "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor",
                ct.byref(blocks),
                ct.c_void_p(int(main.function)),
                main.metadata.num_warps * 64,
                main.metadata.shared,
            )
            units = torch.cuda.get_device_properties(self.device).multi_processor_count
            capacity = blocks.value * units
            if (not self._graph_mode) and ncta > capacity:
                raise RuntimeError(
                    f"cooperative grid {ncta} exceeds occupancy {capacity}"
                )
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"
        errors = [None] * _WORLD
        mode = (self._tile_gather, self._graph_mode)
        dist.all_gather_object(errors, (local_error, mode), group=group)
        if any(error is not None for error, _ in errors):
            raise RuntimeError(f"persistent warmup failed: {errors}")
        if any(peer_mode != mode for _, peer_mode in errors):
            raise RuntimeError(
                "persistent warmup requires matching tile gather and launch modes"
            )
        self._persistent_launchers[key] = (launchers, (prep, main), capacity)
