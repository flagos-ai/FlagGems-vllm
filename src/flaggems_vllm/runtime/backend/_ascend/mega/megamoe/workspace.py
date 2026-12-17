# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Current single-node BF16 MegaMoE workspace.

Preparation and compilation are collective; weights are immutable and a workspace
has one in-flight invocation. Logical dimensions are padded to internal Cube tiles.
Destroy captured graphs before close(). No host collective participates in replay.
"""
from dataclasses import dataclass

import torch
import torch.distributed as dist
import triton

from . import bindings
from .kernel import _queue_pack
from .prepare import _copy, _copy_matrix, _zero
from .symmetric import SymmetricArena

_RETURN_CHUNK_TOKENS = 1024


@dataclass(frozen=True, eq=False)
class MegaMoEWeights:
    """Prepacked weights owned by one layer, independent of symmetric storage."""

    geometry: tuple[int, int, int]
    w1: torch.Tensor
    w2: torch.Tensor


class MegaMoEWorkspace:
    @staticmethod
    def pack_weights(w1, w2):
        """Pack a rank's expert weights outside capture, without collectives."""
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("pack weights before graph capture")
        if not isinstance(w1, (list, tuple)) or not isinstance(w2, (list, tuple)):
            raise TypeError("weights must be lists or tuples of expert tensors")
        if not w1 or len(w1) != len(w2):
            raise ValueError("matching nonempty expert lists required")
        if not all(
            isinstance(w, torch.Tensor) and w.ndim == 2 and w.layout == torch.strided
            for w in (*w1, *w2)
        ):
            raise NotImplementedError("MegaMoE requires rank-two strided weights")
        logical_h, doubled = w1[0].shape
        logical_i, e = doubled // 2, len(w1)
        if logical_h < 1 or logical_i < 1 or doubled % 2:
            raise NotImplementedError("weight dimensions must describe gate/up pairs")
        device = w1[0].device
        if device.type != "npu" or device.index != torch.npu.current_device():
            raise NotImplementedError("weights must be on the current NPU")
        for values, shape in ((w1, (logical_h, doubled)), (w2, (logical_i, logical_h))):
            if not all(
                tuple(w.shape) == shape
                and w.dtype == torch.bfloat16
                and w.device == device
                and not w.requires_grad
                for w in values
            ):
                raise NotImplementedError(
                    "MegaMoE requires matching BF16 inference weights on the current NPU"
                )
        h = triton.cdiv(logical_h, 256) * 256
        i = triton.cdiv(logical_i, 128) * 128
        gate_up = torch.empty((e, h, 2 * i), dtype=torch.bfloat16, device=device)
        down = torch.empty((e, i, h), dtype=torch.bfloat16, device=device)
        for values, packed, gated in ((w1, gate_up, True), (w2, down, False)):
            for index, value in enumerate(values):
                if (
                    not gated
                    and value.is_contiguous()
                    and tuple(value.shape) == tuple(packed[index].shape)
                ):
                    _copy[(triton.cdiv(value.numel(), 4096),)](
                        value, packed[index], value.numel(), 4096
                    )
                else:
                    _copy_matrix[(triton.cdiv(packed[index].numel(), 4096),)](
                        value,
                        packed[index],
                        *value.shape,
                        *packed[index].shape,
                        *value.stride(),
                        GATED=gated,
                    )
        return MegaMoEWeights((logical_h, logical_i, e), gate_up, down)

    def __init__(
        self,
        w1,
        w2,
        *,
        group,
        capacity_tokens,
        topk,
        rendezvous="tcp://127.0.0.1:29783",
    ):
        if not dist.is_initialized():
            raise RuntimeError("initialize the distributed process group first")
        self.world, self.rank = dist.get_world_size(group), dist.get_rank(group)
        if not 1 <= self.world <= 8:
            raise NotImplementedError("single-node 910B supports at most eight ranks")
        if type(capacity_tokens) is not int or capacity_tokens < 1:
            raise ValueError("capacity_tokens must be a positive integer")
        if rendezvous is not None and (
            not isinstance(rendezvous, str) or not rendezvous.startswith("tcp://")
        ):
            raise ValueError("rendezvous must be a tcp:// address or None")
        self.weights = self.pack_weights(w1, w2)
        logical_h, logical_i, e = self.weights.geometry
        if type(topk) is not int or not 1 <= topk <= e * self.world:
            raise ValueError("topk must be between one and the global expert count")
        device = self.weights.w1.device
        self.device = device
        _, i, h = self.weights.w2.shape
        c = triton.cdiv(capacity_tokens, 32) * 32
        # Route IDs and task counts remain int32; tensor offsets are int64.
        # A flattened buffer may therefore contain more than 2**31 elements.
        if self.world * (c * topk + e * 128) >= 2**31:
            raise NotImplementedError("routing and task counts must fit in int32")
        kp = max(8, triton.next_power_of_2(topk))
        dispatch_rows = 8 if h <= 4096 else 1
        count_stride = triton.cdiv(e, 8) * 8
        prefix = 5 * count_stride + 64 * kp
        tables = count_stride * (self.world + 2)
        payload = dispatch_rows * h // 2 + 8 + dispatch_rows * 12 * topk + e
        scratch_words = triton.next_power_of_2(prefix + max(tables, payload))
        queue_words = (self.world + 4) * count_stride + 32 * e * self.world
        if max(scratch_words, queue_words) * 4 > 128 * 1024:
            raise NotImplementedError("dispatch metadata exceeds UB budget")
        geometry = (logical_h, logical_i, e, topk, capacity_tokens, rendezvous)
        geometries = [None] * self.world
        dist.all_gather_object(geometries, geometry, group=group)
        if any(value != geometry for value in geometries):
            raise ValueError("rank geometry mismatch")
        self.logical_h = logical_h
        self.dispatch_aivs = {2: 8, 4: 24}.get(self.world, 2 * self.world)
        # Minimum token count for direct FP32 accumulation by valid-row DMA.
        self.atomic_from = triton.cdiv((32 if self.world == 2 else 2) * e, topk)
        self.max_tokens = capacity_tokens
        self.compiled = None
        self.capacity = c
        self.h, self.i, self.e, self.k = h, i, e, topk
        self.kp = kp
        self.group = group
        # Limit UB input staging without reviving a second dispatch algorithm.
        self.dispatch_rows = dispatch_rows
        self.total_groups = 20
        self.compute = self.total_groups - 1
        self.aiv_count = 2 * self.total_groups
        c, p, kp = self.capacity, self.world, self.kp
        self.return_chunks = triton.cdiv(c, _RETURN_CHUNK_TOKENS)
        symm_bytes = (
            c * h * 2
            + p * c * kp * 8
            + p * 16 * 4
            + c * self.world * h * 4
            + 3 * p * 16 * 8
            + p * (count_stride + self.return_chunks) * 4
        )
        heap = 1 << max(26, (symm_bytes + (64 << 20) - 1).bit_length())
        self.arena = SymmetricArena(group=group, rendezvous=rendezvous, heap_bytes=heap)
        try:
            # The arena owns the local tensors behind these per-rank views.
            _, self.peer_x = self.arena.allocate((c * h,), torch.bfloat16)
            _, self.peer_experts = self.arena.allocate((p * c * kp,), torch.int32)
            _, self.peer_weights = self.arena.allocate((p * c * kp,), torch.float32)
            _, self.peer_counts = self.arena.allocate((p * 16,), torch.int32)
            self.returned, self.peer_returns = self.arena.allocate(
                (c * self.world * h,), torch.float32
            )
            self.flags, self.peer_flags = self.arena.allocate(
                (3 * p * 16,), torch.int64
            )
            _, self.peer_expert_counts = self.arena.allocate(
                (p * count_stride,), torch.int32
            )
            _, self.peer_chunk_counts = self.arena.allocate(
                (p * self.return_chunks,), torch.int32
            )
            self._select_tiles(capacity_tokens)
            self._max_pool_rows = self._pool_rows(p * capacity_tokens * topk)
            # Ordered profiles below the threshold can use more slots than
            # larger profiles with direct FP32 accumulation.
            slot_rows = capacity_tokens * topk
            if self.atomic_partial:
                slot_rows = max(capacity_tokens, (self.atomic_from - 1) * topk)
            self._max_slots = p * slot_rows * h
            self.merged_packed = self.merged_headers = self.local_slots = None
            self._captured_scratch = None
            self.ready = torch.empty((e * p * 16,), dtype=torch.int64, device=device)
            self.plan = torch.empty(
                ((p + 2) * count_stride,), dtype=torch.int32, device=device
            )
            self.ring = torch.empty(
                (self.compute, 6, 16384), dtype=torch.float32, device=device
            )
            self.activation = torch.empty(
                (self.compute, 128, i), dtype=torch.bfloat16, device=device
            )
            control_shape = (self.aiv_count * 16,)
            self.send_control = torch.empty(
                control_shape, dtype=torch.int64, device=device
            )
            limit = p * c * topk // 32 + e
            self.queue_flags = torch.empty(
                (limit * 16,), dtype=torch.int64, device=device
            )
            self.task_meta = torch.empty((16,), dtype=torch.int64, device=device)
            self.progress = torch.empty(
                (p * self.return_chunks * self.compute * 2 * 16,),
                dtype=torch.int64,
                device=device,
            )
            self.output_requests = torch.empty(
                control_shape, dtype=torch.int64, device=device
            )
            self.output_assignments = torch.empty(
                control_shape, dtype=torch.int64, device=device
            )
            self.scratch_words = scratch_words
            self.errors = torch.empty(
                ((self.compute + 2 * p) * 16,), dtype=torch.int64, device=device
            )
            self.control = torch.empty(
                (self.compute, 3, 16), dtype=torch.int64, device=device
            )
            self.epoch = torch.empty((1,), dtype=torch.int64, device=device)
            self.publish_status = torch.empty((p,), dtype=torch.int64, device=device)
            for value in (
                self.flags,
                self.ready,
                self.errors,
                self.epoch,
                self.task_meta,
                self.queue_flags,
            ):
                _zero[(triton.cdiv(value.numel(), 1024),)](value, value.numel())
            torch.npu.synchronize()
            dist.barrier(group=group)
        except Exception:
            self.arena.close()
            raise

    def _select_tiles(self, t):
        expected_rows = t * self.k / self.e
        self.stream_return = expected_rows >= 128
        if self.stream_return:
            self.block_m, self.block_n = (128, 128)
            self.block_k = 256 if self.i % 256 == 0 else 128
            self.fused_g1 = True
        elif expected_rows >= 64:
            self.block_m = 64
            self.block_n = 256 if self.i % 256 == 0 else 128
            self.block_k = 128
            self.fused_g1 = False
        else:
            self.block_m = 32
            self.block_n = (
                512
                if self.h % 512 == 0 and self.i % 512 == 0
                else 256 if self.i % 256 == 0 else 128
            )
            self.block_k = 64
            self.fused_g1 = False

        # Keep return geometry independent of the compute headroom policy.
        self.return_m, self.return_n = self.block_m, self.block_n
        self.atomic_partial = (
            self.world in (2, 4) and self.k > 1 and t >= self.atomic_from
        )
        if self.k > 1 and (self.world == 2 or not self.atomic_partial):
            # EP2 needs the 32 KiB FP32 tile limit even after atomic scatter.
            self.return_m = min(self.return_m, 8192 // self.return_n)
        small_ep2 = self.world == 2 and expected_rows < 1
        if small_ep2:
            # Split columns to keep more AIVs busy when there are few rows.
            self.return_n = 128
        self.no_input_padding = small_ep2 or (
            self.world == 4 and 2 <= expected_rows < 128
        )
        if self.world == 4 and 32 <= expected_rows < 128:
            self.block_m = 64 if expected_rows < 64 else 128
            self.block_n = 128
            self.block_k = 256 if self.i % 256 == 0 and self.h % 256 == 0 else 128
            self.fused_g1 = True
            self.return_m = 16

    def _pool_rows(self, routes):
        # All routes can reach one rank. Each active expert pads at most
        # BM - 1 rows and the total is a multiple of BM. Keep one empty tile.
        bm = self.block_m
        return max(bm, (routes + min(routes, self.e) * (bm - 1)) // bm * bm)

    def _reserve_scratch(self, tokens, extent):
        rows = self._pool_rows(sum(tokens) * self.k)
        slots = self.world * extent * (1 if self.atomic_partial else self.k) * self.h
        self.pool_rows = rows
        grow_pool = self.merged_packed is None or rows > self.merged_packed.shape[0]
        grow_slots = self.local_slots is None or slots > self.local_slots.numel()
        if not (grow_pool or grow_slots):
            return

        captured = self._captured_scratch is not None
        if not captured and self.merged_packed is not None:
            # A previous eager launch may have used another stream.
            torch.npu.synchronize()
        # Grow directly to the limit after capture or above half capacity.
        # Thus a pinned old allocation costs at most half the full buffer.
        if grow_slots:
            self.local_slots = None
            if captured or 2 * slots > self._max_slots:
                slots = self._max_slots
        if grow_pool:
            self.merged_packed = self.merged_headers = None
            if captured or 2 * rows > self._max_pool_rows:
                rows = self._max_pool_rows
            self.merged_packed, self.merged_headers = (
                torch.empty((rows, self.h), dtype=torch.bfloat16, device=self.device),
                torch.empty((rows, 8), dtype=torch.int32, device=self.device),
            )
        if grow_slots:
            self.local_slots = torch.empty(
                (slots,), dtype=torch.float32, device=self.device
            )

    def _arguments(self, x, ids, probs, output, counts, weights, extent):
        return dict(
            TaskMeta=self.task_meta,
            MergedPacked=self.merged_packed,
            MergedHeaders=self.merged_headers,
            Plan=self.plan,
            LocalSlots=self.local_slots,
            SendControl=self.send_control,
            PeerX=self.peer_x,
            PeerExperts=self.peer_experts,
            PeerWeights=self.peer_weights,
            PeerCounts=self.peer_counts,
            PeerReturns=self.peer_returns,
            PeerFlags=self.peer_flags,
            LocalFlags=self.flags,
            Epoch=self.epoch,
            Ready=self.ready,
            Ring=self.ring,
            Activation=self.activation,
            Errors=self.errors,
            Control=self.control,
            W1=weights.w1,
            W2=weights.w2,
            POOL_ROWS=self.pool_rows,
            Return=self.returned,
            Output=output,
            Counts=counts,
            T=extent,
            OUTPUT_T=x.shape[0],
            H=self.h,
            I=self.i,
            K=self.k,
            KP=self.kp,
            E=self.e,
            C=self.capacity,
            WORLD=self.world,
            RANK=self.rank,
            COMPUTE=self.compute,
            DISPATCH_AIVS=self.dispatch_aivs,
            SCRATCH_WORDS=self.scratch_words,
            NATIVE_REV=bindings.REVISION,
            BATCH_ROWS=self.dispatch_rows,
            QueueFlags=self.queue_flags,
            Progress=self.progress,
            OutputRequests=self.output_requests,
            OutputAssignments=self.output_assignments,
            PeerExpertCounts=self.peer_expert_counts,
            BM=self.block_m,
            BN=self.block_n,
            BK=self.block_k,
            FUSED_G1=self.fused_g1,
            ATOMIC_PARTIAL=self.atomic_partial,
            NO_INPUT_PADDING=self.no_input_padding,
            RM=self.return_m,
            RN=self.return_n,
            LOGICAL_H=self.logical_h,
            X=x,
            Ids=ids,
            # CANN reads 16-bit routing probabilities as raw words.
            Probs=probs.view(torch.int16) if probs.element_size() == 2 else probs,
            PublishStatus=self.publish_status,
            X0=x.stride(0),
            X1=x.stride(1),
            I0=ids.stride(0),
            I1=ids.stride(1),
            P0=probs.stride(0),
            P1=probs.stride(1),
            ERROR_WORDS=self.errors.numel(),
            PeerChunkCounts=self.peer_chunk_counts,
            RETURN_CHUNKS=self.return_chunks,
            RETURN_BLOCK=_RETURN_CHUNK_TOKENS if self.stream_return else 0,
            AIVS=self.aiv_count,
            PROBS_BF16=probs.dtype == torch.bfloat16,
        )

    def _validate_inputs(self, x, ids, probs):
        if self.arena.closed:
            raise RuntimeError("workspace has been closed")
        if not all(
            isinstance(value, torch.Tensor)
            and value.ndim == 2
            and value.layout == torch.strided
            for value in (x, ids, probs)
        ):
            raise NotImplementedError("MegaMoE requires rank-two strided inputs")
        if torch.npu.current_device() != self.device.index:
            raise RuntimeError("select the workspace NPU before launch")
        t = x.shape[0]
        if t > self.max_tokens:
            raise ValueError("input exceeds prepared token capacity")
        for name, value, shape, dtypes in (
            ("x", x, (t, self.logical_h), (torch.bfloat16,)),
            ("ids", ids, (t, self.k), (torch.int32, torch.int64)),
            (
                "probs",
                probs,
                (t, self.k),
                (torch.float16, torch.bfloat16, torch.float32),
            ),
        ):
            if tuple(value.shape) != shape or value.dtype not in dtypes:
                raise NotImplementedError(f"unsupported {name} shape or dtype")
            if value.device != self.device or value.requires_grad:
                raise NotImplementedError(
                    f"{name} must be an inference tensor on the workspace NPU"
                )
        return (t, tuple((value.dtype, value.stride()) for value in (x, ids, probs)))

    def __call__(self, x, ids, probs, *, weights=None):
        key = self._validate_inputs(x, ids, probs)
        if key != self.compiled:
            raise RuntimeError("call workspace.compile collectively first")
        if weights is None:
            weights = self.weights
        elif (
            not isinstance(weights, MegaMoEWeights)
            or weights.geometry != self.weights.geometry
            or weights.w1.device != self.device
        ):
            raise ValueError("packed weights do not match this workspace")
        output = torch.empty(tuple(x.shape), dtype=x.dtype, device=x.device)
        counts = torch.empty((self.e,), dtype=torch.int32, device=x.device)
        args = self._arguments(x, ids, probs, output, counts, weights, self.extent)
        # The 3.6 Ascend launcher flattens peer tuples but keeps constexpr slots.
        flat = []
        for name in _queue_pack.arg_names:
            arg = args[name]
            flat.extend(arg if isinstance(arg, tuple) else (arg,))
        if self._captured_scratch is None and torch.npu.is_current_stream_capturing():
            self._captured_scratch = (
                self.merged_packed,
                self.merged_headers,
                self.local_slots,
            )
        self._runner(*flat)
        return output, counts

    def compile(self, x, ids, probs):
        """Activate one collective input profile; old captured graphs remain valid.

        Call collectively again before switching any rank's shape/dtype/strides.
        Keeping only the active profile avoids ambiguous local keys for ragged EP.
        """
        key = self._validate_inputs(x, ids, probs)
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("compile before graph capture")
        tokens = [None] * self.world
        dist.all_gather_object(tokens, key[0], group=self.group)
        extent = max(1, *tokens)
        self.compiled = None
        self._select_tiles(extent)
        self._reserve_scratch(tokens, extent)
        output = torch.empty(tuple(x.shape), dtype=x.dtype, device=x.device)
        counts = torch.empty((self.e,), dtype=torch.int32, device=x.device)
        grid = (self.total_groups, 1, 1)
        args = self._arguments(x, ids, probs, output, counts, self.weights, extent)
        kernel = _queue_pack.warmup(
            grid=grid,
            multibuffer=True,
            enable_preload=None,
            disable_auto_inject_block_sync=True,
            enable_auto_bind_sub_block=False,
            enable_legacy_insert_load_store_for_mix_cv=True,
            **args,
        )
        if hasattr(kernel, "result"):
            kernel = kernel.result()
        runner = kernel[grid]
        dist.barrier(group=self.group)
        self.compiled, self.extent, self._runner = key, extent, runner

    def close(self):
        self.arena.close()
        self.weights = self._runner = None
        self._captured_scratch = None
        self.merged_packed = self.merged_headers = self.local_slots = None
