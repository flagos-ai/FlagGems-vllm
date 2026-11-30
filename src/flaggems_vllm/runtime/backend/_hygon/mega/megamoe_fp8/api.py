# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Host contract for the BW1101 FP8 MegaMoE persistent CTA kernel."""

from dataclasses import dataclass
from math import isfinite, prod

import torch
import torch.distributed as dist
import triton
from triton import knobs

from .ipc import HipIpcSlab
from .preprocess import prepare_hidden

_WORLD = 8
_HIDDEN = 5120
_INTERMEDIATE = 2304
_EXPERTS = 384
_LOCAL_EXPERTS = _EXPERTS // _WORLD
_TOP_K = 6
_PHYSICAL_CTAS = 64
_MAX_TOKENS = 1024
_RING_ROWS = triton.cdiv(_PHYSICAL_CTAS * (3 + 2) * 128, _EXPERTS) * _EXPERTS


@dataclass(frozen=True)
class _Schedule:
    block_m: int
    logical_ctas: int
    dispatch: int
    waves: int
    pull_rows: int
    pull_words: int
    n1: int
    n2: int
    stripe: int = 1
    ring_blocks: int = 0


def _schedule(tokens):
    if tokens <= 32:
        return _Schedule(
            16,
            64,
            4 if tokens <= 16 else 2,
            8,
            16,
            128,
            128,
            256,
            stripe=4,
            ring_blocks=_RING_ROWS // 16,
        )
    # The three-cohort M64 path also handles sparse expert blocks. Use it
    # as soon as the LL wave-pull path's 256 global rows are exceeded.
    if tokens <= 256:
        return _Schedule(64, 192, 6, 4, 64, 16, 128, 256, ring_blocks=_RING_ROWS // 64)
    return _Schedule(128, 192, 12, 4, 128, 16, 128, 256, ring_blocks=_RING_ROWS // 128)


def _require_tensor(tensor, name, shape, dtype, device):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous {dtype} {shape} on {device}")


def _marlin_w6(logical, n, k):
    return (
        logical.view(torch.uint8)
        .view(_LOCAL_EXPERTS, n // 16, 16, k // 64, 4, 16)
        .permute(0, 3, 1, 4, 2, 5)
        .contiguous()
    )


def _lane_panels(weight, n, k, stripe, n_tile):
    weight = (
        weight.view(_LOCAL_EXPERTS, k // 64, n // 16, 2, 4, 16, 8)
        .permute(0, 1, 2, 4, 5, 3, 6)
        .contiguous()
    )
    if stripe != 1:
        weight = (
            weight.view(
                _LOCAL_EXPERTS, k // 64 // stripe, stripe, n // n_tile, n_tile * 64
            )
            .transpose(2, 3)
            .contiguous()
        )
    return weight.view(torch.float8_e4m3fn)


@dataclass(frozen=True)
class HygonFP8MegaMoEWeights:
    """Prepared expert weights. Construct through the workspace's prepare_weights."""

    _storage: tuple
    _packing: tuple


class HygonFP8MegaMoEWorkspace:
    """Collectively allocate one fixed token bucket on an eight-card gfx938 node.

    Call from all group ranks with the same token count and one local device
    per rank. Use sequential invocations on one stream and keep the workspace
    and packed weights alive until every captured graph is released. Each
    invocation returns a view of reusable output storage.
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
        if device is None:
            device = torch.cuda.current_device()
        device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        current_device = torch.device("cuda", torch.cuda.current_device())
        if device == torch.device("cuda"):
            device = current_device
        if (
            device != current_device
            or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            != "gfx938"
        ):
            raise NotImplementedError(
                "FP8 MegaMoE requires the current device to be gfx938"
            )
        if not hasattr(knobs, "PipelineTransform"):
            raise NotImplementedError(
                "FP8 MegaMoE requires FlagTree kernel-local pipeline transforms"
            )
        if knobs.hcu.use_buffer_ops:
            raise NotImplementedError("FP8 MegaMoE requires AMDGCN_USE_BUFFER_OPS=0")

        from .cta_v2 import fused

        self.tokens = tokens
        self.device = device
        self.rank = dist.get_rank(group)
        self._kernel = fused
        self._launch = fused[(_PHYSICAL_CTAS,)]
        schedule = self._schedule = _schedule(tokens)
        self._packing = (schedule.n1, schedule.stripe, schedule.logical_ctas == 192)
        rows = _WORLD * tokens * _TOP_K
        blocks = triton.cdiv(rows, schedule.block_m) + _LOCAL_EXPERTS
        input_blocks = (
            min(schedule.ring_blocks, blocks) if schedule.ring_blocks else blocks
        )

        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        fp8 = torch.float8_e4m3fn
        f32 = torch.float32
        self.sync_status = zeros((1,))
        self._epoch = zeros((1,))
        self._output = torch.empty(
            (tokens, _HIDDEN), dtype=torch.bfloat16, device=device
        )
        self._remapped_ids = torch.empty(
            (tokens, _TOP_K), dtype=torch.int64, device=device
        )

        # Scratch stays local and cacheable. Only the source tensors, flags
        # and mailboxes need the fine-grained peer allocation.
        scratch = (
            zeros((_EXPERTS,)),
            zeros((schedule.dispatch, _EXPERTS)),
            zeros((input_blocks * schedule.block_m, _HIDDEN), fp8),
            zeros(
                (input_blocks * schedule.block_m if schedule.ring_blocks else rows,),
                f32,
            ),
            torch.empty((rows,), dtype=torch.int32, device=device),
            zeros((blocks, _INTERMEDIATE * schedule.block_m), fp8),
            zeros((blocks, 18, schedule.block_m), f32),
            zeros((_LOCAL_EXPERTS + 1,)),
            zeros((_LOCAL_EXPERTS + 1,)),
            zeros((_EXPERTS,)),
            zeros((input_blocks,)),
            zeros((blocks,)),
        )
        local_flags = (
            zeros((9, schedule.logical_ctas)),
            zeros((9,)),
            zeros((2,)),
            self.sync_status,
            self._epoch,
        )
        self._tail = (
            zeros((8, schedule.logical_ctas), torch.int64),
            zeros((2, schedule.logical_ctas, _WORLD)),
            zeros((1,)),
            zeros((schedule.ring_blocks or 1,)),
            zeros((schedule.ring_blocks or 1,)),
            zeros((schedule.ring_blocks or 1,)),
        )

        definitions = (
            ((tokens, _HIDDEN), fp8),
            ((tokens,), f32),
            ((tokens, _TOP_K), torch.int32),
            ((tokens, _TOP_K), f32),
            ((tokens, _TOP_K, _HIDDEN), torch.bfloat16),
            ((2, _WORLD), torch.int32),
        )
        offsets = []
        cursor = 0
        for shape, dtype in definitions:
            cursor = triton.cdiv(cursor, 256) * 256
            offsets.append(cursor)
            cursor += prod(shape) * dtype.itemsize
        mailbox = triton.cdiv(cursor, 256) * 256
        mailbox_words = _EXPERTS * (tokens * _TOP_K + 1)
        self._slab = HipIpcSlab(mailbox + (mailbox_words + 16) * 4, device, group)

        def local_view(offset, shape, dtype):
            storage = torch._C._construct_storage_from_data_pointer(
                self._slab.base.value + offset, device, prod(shape) * dtype.itemsize
            )
            return torch.empty(0, dtype=dtype, device=device).set_(storage).view(shape)

        def table(offset):
            return torch.tensor(
                [base + offset for base in self._slab.peer_bases],
                dtype=torch.int64,
                device=device,
            )

        quantized, scales, ids, weights, partials, _ = (
            local_view(offset, shape, dtype)
            for offset, (shape, dtype) in zip(offsets, definitions)
        )
        self._staging = (quantized, scales, self._remapped_ids, ids, weights)
        peer_flags = (
            table(mailbox + mailbox_words * 4)
            if schedule.logical_ctas == 192
            else table(offsets[5])
        )
        self._args = (
            ids,
            weights,
            table(offsets[0]),
            table(offsets[1]),
            table(offsets[4]),
            partials,
            self._output,
            table(mailbox),
            *scratch,
            peer_flags,
            *local_flags,
        )
        self._options = dict(
            PE=self.rank,
            WORLD=_WORLD,
            E=_LOCAL_EXPERTS,
            EPAD=64,
            T=tokens,
            H=_HIDDEN,
            I=_INTERMEDIATE,
            TOP=_TOP_K,
            M=schedule.block_m,
            GRID=schedule.logical_ctas,
            DISPATCH=schedule.dispatch,
            LIMIT=2000000,
            AUDIT=False,
            CLOCKS=False,
            num_warps=schedule.waves,
            L1_N=schedule.n1,
            L2_N=schedule.n2,
            COMBINE_ROWS=16,
            PACK=True,
            TILE_A=True,
            FRAGMENT=1,
            PULL_ROWS=schedule.pull_rows,
            RESERVE=True,
            DEPTH=64,
            PIPE=False,
            DIRECT=0,
            Q2_TILE=True,
            STRIPE=schedule.stripe,
            UNROLL=1,
            PULL_WORDS=schedule.pull_words,
            HALF=True,
            META=False,
            POLL=False,
            RING=schedule.ring_blocks,
            LOOK=0,
            num_stages=1,
            kpack=1,
            matrix_instr_nonkdim=0,
            mmac_layout_force=-1,
            sched_latency="none",
        )

    def prepare_weights(self, w1, w1_scale, w2, w2_scale):
        """Pack row-major logical FP8 weights with FP32 channel scales.

        W1 starts with all gate rows followed by all up rows. W2 uses ordinary
        [expert, output, input] layout. Weight preparation runs before capture.
        """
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
        if self._slab is None or torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "prepare_weights requires an open workspace outside graph capture"
            )
        w1 = (
            w1.view(torch.uint8)
            .view(_LOCAL_EXPERTS, 2, _INTERMEDIATE // 8, 8, _HIDDEN)
            .transpose(1, 2)
            .contiguous()
            .view(_LOCAL_EXPERTS, 2 * _INTERMEDIATE, _HIDDEN)
        )
        scale = (
            w1_scale.view(_LOCAL_EXPERTS, 2, _INTERMEDIATE // 8, 8)
            .transpose(1, 2)
            .contiguous()
            .view(_LOCAL_EXPERTS, 2 * _INTERMEDIATE)
        )
        expert, n, k = w1.shape
        w1 = (
            _marlin_w6(w1, n, k)
            .view(expert, k // 64, n // 256, 16, 4, 16, 16)
            .permute(0, 1, 2, 3, 5, 4, 6)
            .contiguous()
        )
        n1, stripe, wide = self._packing
        if not wide:
            w1 = (
                w1.view(expert, 80, _INTERMEDIATE // n1, n1 // 8, 2, 8, 64)
                .transpose(3, 4)
                .contiguous()
            )
        w1 = (
            w1.view(expert, k // 64, n // 16, 16, 8, 8)
            .permute(0, 1, 2, 4, 3, 5)
            .contiguous()
        )
        packed1 = _lane_panels(w1, n, k, stripe, 2 * n1)
        w2 = (
            _marlin_w6(w2, _HIDDEN, _INTERMEDIATE)
            .view(expert, _INTERMEDIATE // 64, _HIDDEN // 16, 4, 16, 2, 8)
            .permute(0, 1, 2, 3, 5, 4, 6)
            .contiguous()
        )
        packed2 = _lane_panels(w2, _HIDDEN, _INTERMEDIATE, stripe, self._schedule.n2)
        return HygonFP8MegaMoEWeights(
            (packed1, scale, packed2, w2_scale), self._packing
        )

    def close(self):
        """Collectively release mappings after all captured graphs are destroyed."""
        if self._slab is not None:
            self._slab.close()
            self._slab = None
            self._args = self._staging = self._tail = ()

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
        """Compile and load both kernels before any rank enters the device rendezvous."""
        packed = self._weight_storage(weights)
        if not isfinite(output_scale):
            raise ValueError("output_scale must be finite")
        preprocess = prepare_hidden(
            hidden,
            topk_ids,
            topk_weights,
            *self._staging,
            placement=placement,
            device_epoch=self._epoch,
            sync_status=self.sync_status,
            _compile_only=True,
        )
        fused = self._kernel.warmup(
            *self._args,
            *packed,
            *self._tail,
            CLAMP=10.0,
            OUTPUT_SCALE=output_scale,
            grid=(_PHYSICAL_CTAS,),
            **self._options,
        )
        # FlagTree warmup compiles but leaves HIP module loading lazy. Loading
        # while another rank already waits on peer traffic can stall the driver.
        for kernel in (preprocess, fused):
            if hasattr(kernel, "result"):
                kernel = kernel.result()
            _ = kernel.run
        dist.barrier(group=self._slab.group)

    def _weight_storage(self, weights):
        if self._slab is None:
            raise ValueError("FP8 MegaMoE requires an open workspace")
        if not isinstance(weights, HygonFP8MegaMoEWeights) or (
            weights._packing != self._packing
            or weights._storage[0].device != self.device
        ):
            raise ValueError(
                "packed FP8 weights must match the workspace schedule and device"
            )
        return weights._storage

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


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
    """Run gfx938 FP8 MegaMoE from BF16 hidden rows with an EP8 workspace.

    IDs select the 384 global experts and -1 masks a slot. Each rank owns
    48 consecutive physical experts. An optional placement maps logical IDs
    to that order. Inputs, packed weights and epoch slots are graph-stable.
    Check the workspace's sticky sync_status after the stream has completed.
    """
    if not isinstance(workspace, HygonFP8MegaMoEWorkspace):
        raise ValueError("FP8 MegaMoE requires an open HygonFP8MegaMoEWorkspace")
    rows, device = workspace.tokens, workspace.device
    packed = workspace._weight_storage(weights)
    _require_tensor(hidden, "hidden", (rows, _HIDDEN), torch.bfloat16, device)
    _require_tensor(topk_ids, "topk_ids", (rows, _TOP_K), torch.int64, device)
    _require_tensor(topk_weights, "topk_weights", (rows, _TOP_K), torch.float32, device)
    if placement is not None:
        _require_tensor(placement, "placement", (_EXPERTS,), torch.int64, device)
    if activation_clamp != 10.0:
        raise NotImplementedError("gfx938 FP8 MegaMoE specializes SwiGLU clamp at 10")
    if not isfinite(output_scale):
        raise ValueError("output_scale must be finite")
    prepare_hidden(
        hidden,
        topk_ids,
        topk_weights,
        *workspace._staging,
        placement=placement,
        device_epoch=workspace._epoch,
        sync_status=workspace.sync_status,
    )
    workspace._launch(
        *workspace._args,
        *packed,
        *workspace._tail,
        CLAMP=activation_clamp,
        OUTPUT_SCALE=output_scale,
        **workspace._options,
    )
    return workspace._output
