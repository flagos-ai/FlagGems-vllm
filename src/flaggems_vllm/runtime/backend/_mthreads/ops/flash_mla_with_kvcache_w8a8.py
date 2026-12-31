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

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict
from contextlib import contextmanager
from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import validate_dense_outputs

logger = logging.getLogger(__name__)

_DENSE_TLE_PRIMITIVES = (
    "gpu.alloc",
    "gpu.alloc_barriers",
    "gpu.barrier_arrive",
    "gpu.barrier_wait",
    "gpu.copy",
    "gpu.local_ptr",
    "gpu.warp_specialize",
    "gpu.wgmma",
    "gpu.wgmma_wait",
)

try:
    import triton.experimental.tle as tle_api
    import triton.experimental.tle.language as tle

    HAS_TLE = bool(tle_api.is_tle_supported(_DENSE_TLE_PRIMITIVES))
except (ImportError, AttributeError, OSError, RuntimeError, TypeError):
    tle_api = None
    tle = None
    HAS_TLE = False
try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None

HAS_TLE_PIPELINE = HAS_TLE and TensorDescriptor is not None
_Task = tuple[int, int, int, int, int, int]
_Split = tuple[int, int, int]

D_CKV = 512
D_ROPE = 64
D_QK = 576
PAGE_SIZE = 64
DEFAULT_NUM_SMS = 60
_MAX_CACHED_WORKSPACE_BYTES = 512 * 1024 * 1024

# Pure FlagTree TLE MUSA compiler options (zero extern_libs, zero inline asm).
_TLE_MUSA_OPTIONS = {
    "exp2_native": True,
    "exp2_vector_width": 4,
    "fp32_vector_width": 4,
    "fp8_downcast_burst4": True,
    "local_max_vector_width": 4,
    "canonicalize_lane_shuffles": True,
    "mp31_vector_arithmetic": True,
    "tme_issue_warp": True,
    "enable_backend_opt": False,
    "enable_llc_opt": False,
    "llc_options": (
        "-mtgpu-opt-level=2 "
        "-mtgpu-combine-instr-with-burst=0 "
        "-mtgpu-combine-fop-instr=1 "
        "-misched=mtgpu-max-ilp"
    ),
}


class _StreamWorkspacePool:
    """Byte-bounded per-(device, stream) workspace pool with pre-allocation eviction."""

    def __init__(self, max_bytes: int = _MAX_CACHED_WORKSPACE_BYTES) -> None:
        self._lock = threading.Lock()
        self._buffers: "OrderedDict[tuple[int, int], torch.Tensor]" = OrderedDict()
        self._in_use: set[tuple[int, int]] = set()
        self._total_bytes = 0
        self.max_bytes = max_bytes

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def cached_count(self) -> int:
        with self._lock:
            return len(self._buffers)

    def clear(self) -> None:
        with self._lock:
            self._buffers.clear()
            self._total_bytes = 0

    @contextmanager
    def acquire(self, device: torch.device, total_bytes: int):
        aligned = max(256, _align_up(total_bytes))
        if torch.musa.is_current_stream_capturing():
            # Captured graphs freeze buffer addresses; never alias the shared pool.
            yield torch.empty((aligned,), dtype=torch.uint8, device=device)
            return
        stream_id = int(torch.musa.current_stream(device).musa_stream)
        key = (device.index if device.index is not None else 0, stream_id)
        pinned = False
        with self._lock:
            buf = self._buffers.get(key)
            if buf is not None and buf.numel() >= aligned:
                self._buffers.move_to_end(key)
                self._in_use.add(key)
                pinned = True
            else:
                # Drop undersized buffer before allocating to avoid doubling peak VRAM.
                if buf is not None and key not in self._in_use:
                    self._buffers.pop(key)
                    self._total_bytes -= buf.numel()
                    del buf
                # Evict idle LRU buffers from other streams before allocating.
                for old_key in list(self._buffers.keys()):
                    if self._total_bytes + aligned <= self.max_bytes:
                        break
                    if old_key in self._in_use:
                        continue
                    evicted = self._buffers.pop(old_key)
                    self._total_bytes -= evicted.numel()
                    del evicted
                buf = torch.empty((aligned,), dtype=torch.uint8, device=device)
                if (
                    key not in self._in_use
                    and aligned <= self.max_bytes
                    and self._total_bytes + aligned <= self.max_bytes
                ):
                    self._buffers[key] = buf
                    self._total_bytes += aligned
                    self._in_use.add(key)
                    pinned = True
        try:
            yield buf
        finally:
            if pinned:
                with self._lock:
                    self._in_use.discard(key)


_WORKSPACE_POOL = _StreamWorkspacePool()


def _align_up(value: int, alignment: int = 256) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _view_from_pool(
    pool_buf: torch.Tensor, offset: int, shape: tuple[int, ...], dtype: torch.dtype
) -> tuple[torch.Tensor, int]:
    elem_size = dtype.itemsize
    start = _align_up(offset, max(256, elem_size))
    end = start + math.prod(shape) * elem_size
    return pool_buf[start:end].view(dtype).view(shape), end


def _get_num_sms(device: torch.device) -> int:
    props = runtime.torch_device_fn.get_device_properties(device)
    return (
        int(props.multi_processor_count)
        if props.multi_processor_count > 0
        else DEFAULT_NUM_SMS
    )


def _select_kernel_topology(
    queries: int, heads: int, num_sms: int
) -> tuple[int, int, int, int]:
    """Return (n_wg, sub_bh, group_count, p_logical) for a given (SQ, H) pair."""
    qh = queries * heads
    # 1wgx16 uses ~95.8 KB SMEM -> 2 concurrent CTAs per SM.
    topo = {
        16: (1, 16, 1, num_sms * 2),
        32: (1, 32, 1, num_sms),
        64: (4, 16, 1, num_sms),
        128: (4, 32, 1, num_sms),
        256: (4, 32, 2, max(1, num_sms // 2)),
    }.get(qh)
    if topo is None:
        raise NotImplementedError(
            f"MThreads TLE dense W8A8 MLA requires seq_q * h_q in (16, 32, 64, 128, 256), got {qh}"
        )
    return topo


def _normalize_scales(
    q_scale: torch.Tensor, k_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    qs = (
        q_scale.squeeze(-1) if q_scale.ndim == 4 and q_scale.shape[-1] == 1 else q_scale
    )
    if k_scale.ndim == 4 and k_scale.shape[2] == 1 and k_scale.shape[3] == 1:
        ks = k_scale.squeeze(-1).squeeze(-1)
    elif k_scale.ndim == 3 and k_scale.shape[2] == 1:
        ks = k_scale.squeeze(-1)
    else:
        ks = k_scale
    return qs, ks


def _validate_inputs(inputs: tuple[torch.Tensor, ...], head_dim_v: int) -> None:
    q_nope, q_rope, k_cache_lora, k_cache_rope = inputs[:4]
    _, _, block_table, cache_seqlens = inputs[4:]
    if head_dim_v != D_CKV:
        raise ValueError(f"head_dim_v must be {D_CKV}, got {head_dim_v}")
    if q_nope.ndim != 4 or q_nope.shape[3] != D_CKV:
        raise ValueError(f"q_nope must have shape (B, SQ, H, {D_CKV})")
    if (
        q_rope.ndim != 4
        or q_rope.shape[:3] != q_nope.shape[:3]
        or q_rope.shape[3] != D_ROPE
    ):
        raise ValueError(f"q_rope must have shape (B, SQ, H, {D_ROPE})")
    if (
        q_rope.dtype not in (torch.bfloat16, torch.float16)
        or k_cache_rope.dtype != q_rope.dtype
    ):
        raise ValueError("q_rope and k_cache_rope must share bfloat16 or float16 dtype")
    if q_nope.dtype != torch.float8_e4m3fn or k_cache_lora.dtype != torch.float8_e4m3fn:
        raise ValueError("MThreads dense W8A8 MLA requires float8_e4m3fn Q/K nope")
    if block_table.ndim != 2 or block_table.shape[0] != q_nope.shape[0]:
        raise ValueError("block_table must have shape (B, max_num_blocks_per_seq)")
    if cache_seqlens.ndim != 1 or cache_seqlens.shape[0] != q_nope.shape[0]:
        raise ValueError("cache_seqlens must have shape (B,)")
    if any(t.device != q_nope.device for t in inputs[1:]):
        raise ValueError("All inputs must be on the same device as q_nope")


def _validate_outputs(
    out: Optional[torch.Tensor],
    lse: Optional[torch.Tensor],
    q_nope: torch.Tensor,
    output_dtype: torch.dtype,
    head_dim_v: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_dense_outputs(out, lse, q_nope, output_dtype, head_dim_v)
    batch, queries, heads, _ = q_nope.shape
    if out is None:
        out = torch.empty(
            (batch, queries, heads, head_dim_v),
            dtype=output_dtype,
            device=q_nope.device,
        )
    if lse is None:
        lse = torch.empty(
            (batch, heads, queries), dtype=torch.float32, device=q_nope.device
        )
    return out, lse


def _can_use_tle_fast_path(inputs: tuple[torch.Tensor, ...]) -> bool:
    if not HAS_TLE_PIPELINE:
        return False
    q_nope, _, k_cache_lora, k_cache_rope = inputs[:4]
    q_scale, k_scale, block_table, cache_seqlens = inputs[4:]
    batch, queries, heads, _ = q_nope.shape
    if batch <= 0 or queries not in (1, 2) or heads not in (16, 32, 64, 128):
        return False
    if (
        k_cache_lora.ndim != 4
        or k_cache_lora.shape[0] <= 0
        or k_cache_lora.shape[1] != PAGE_SIZE
        or k_cache_lora.shape[2] != 1
        or k_cache_rope.shape[:3] != k_cache_lora.shape[:3]
    ):
        return False
    if any(not t.is_contiguous() or t.data_ptr() % 16 != 0 for t in inputs[:4]):
        return False
    return (
        block_table.dtype == torch.int32
        and cache_seqlens.dtype == torch.int32
        and q_scale.dtype == torch.float32
        and k_scale.dtype == torch.float32
    )


@triton.jit
def _sum_max_combine(s0, m0, s1, m1):
    return s0 + s1, tl.maximum(m0, m1)


if HAS_TLE:

    @triton.jit
    def _dma_flat_worker(
        KS,
        Table,
        Tasks,
        QD,
        QRD,
        KD,
        RD,
        SQ,
        SQR,
        SK,
        SR,
        SKS,
        QB,
        QBR,
        KB,
        KBR,
        KSB_BAR,
        Free,
        KSB,
        KSTOKEN,
        TS,
        H: tl.constexpr,
        QLEN: tl.constexpr,
        SUB_BH: tl.constexpr,
        N_WG: tl.constexpr,
        G: tl.constexpr,
        PARTIAL_PAGE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t_idx = pid // G
        group = pid % G
        b = tl.load(Tasks + t_idx * 6 + 0)
        sp = tl.load(Tasks + t_idx * 6 + 1)
        n_fast = tl.load(Tasks + t_idx * 6 + 2)
        n_total = tl.load(Tasks + t_idx * 6 + 3)

        base_row = b * (QLEN * H) + group * (N_WG * SUB_BH)
        for g in tl.static_range(N_WG):
            r = base_row + g * SUB_BH
            tle.gpu.copy(
                QD, SQ.slot(g), shape=(SUB_BH, 512), offsets=(r, 0), barrier=QB[g]
            )
            tle.gpu.copy(
                QRD, SQR.slot(g), shape=(SUB_BH, 64), offsets=(r, 0), barrier=QBR[g]
            )

        tokens = tl.arange(0, 64)
        fast_end = n_fast if PARTIAL_PAGE else n_total
        for step in range(0, fast_end):
            slot = step & 1
            phase = (step >> 1) & 1
            if step >= 2:
                tle.gpu.barrier_wait(Free[slot], phaseIdx=((step - 2) >> 1) & 1)
            page_idx = sp + step
            page = tl.load(Table + b * TS + page_idx).to(tl.int32)
            tle.gpu.copy(
                KD,
                SK.slot(slot),
                shape=(64, 512),
                offsets=(page * 64, 0),
                barrier=KB[slot],
            )
            tle.gpu.copy(
                RD,
                SR.slot(slot),
                shape=(64, 64),
                offsets=(page * 64, 0),
                barrier=KBR[slot],
            )
            ks_val = tl.load(KS + page.to(tl.int64) * KSB + tokens * KSTOKEN)
            tl.store(tle.gpu.local_ptr(SKS.slot(slot)), ks_val)
            tle.gpu.barrier_arrive(KSB_BAR[slot], phaseIdx=phase)

        if PARTIAL_PAGE:
            tail_rem = tl.load(Tasks + t_idx * 6 + 5)
            for step in range(n_fast, n_total):
                slot = step & 1
                phase = (step >> 1) & 1
                if step >= 2:
                    tle.gpu.barrier_wait(Free[slot], phaseIdx=((step - 2) >> 1) & 1)
                page_idx = sp + step
                page = tl.load(Table + b * TS + page_idx).to(tl.int32)
                tle.gpu.copy(
                    KD,
                    SK.slot(slot),
                    shape=(64, 512),
                    offsets=(page * 64, 0),
                    barrier=KB[slot],
                )
                tle.gpu.copy(
                    RD,
                    SR.slot(slot),
                    shape=(64, 64),
                    offsets=(page * 64, 0),
                    barrier=KBR[slot],
                )
                valid = tokens < tail_rem
                ks_val = tl.load(
                    KS + page.to(tl.int64) * KSB + tokens * KSTOKEN, valid, 0.0
                )
                tl.store(tle.gpu.local_ptr(SKS.slot(slot)), ks_val)
                if tail_rem < 64:
                    tle.gpu.barrier_wait(KB[slot], phaseIdx=phase)
                    cols = tl.arange(0, 512)
                    zeros_fp8 = tl.zeros((512,), tl.float8e4nv)
                    for row in range(tail_rem, 64):
                        indices = tl.full((512,), row, tl.int32)
                        tl.store(
                            tle.gpu.local_ptr(SK.slot(slot), (indices, cols)), zeros_fp8
                        )
                tle.gpu.barrier_arrive(KSB_BAR[slot], phaseIdx=phase)

    @triton.jit
    def _cwg_flat_worker(
        QS,
        Tasks,
        Output,
        LSE,
        Partial,
        Stats,
        SQ,
        SQR,
        SK,
        SR,
        SKS,
        SP,
        QB,
        QBR,
        KB,
        KBR,
        KSB_BAR,
        Free,
        QSB,
        QSQ,
        QSH,
        H: tl.constexpr,
        QLEN: tl.constexpr,
        SCALE: tl.constexpr,
        SUBG: tl.constexpr,
        SUB_BH: tl.constexpr,
        N_WG: tl.constexpr,
        G: tl.constexpr,
        CAUSAL: tl.constexpr,
        HAS_TAIL: tl.constexpr,
        PARTIAL_PAGE: tl.constexpr,
        ALLOW_DUMMY: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t_idx = pid // G
        group = pid % G
        b0 = tl.load(Tasks + t_idx * 6 + 0)
        n_fast = tl.load(Tasks + t_idx * 6 + 2)
        heads_0 = group * (N_WG * SUB_BH) + SUBG * SUB_BH + tl.arange(0, SUB_BH)
        qs = tl.load(QS + b0 * QSB + (heads_0 // H) * QSQ + (heads_0 % H) * QSH) * (
            SCALE * 1.4426950408889634
        )
        tle.gpu.barrier_wait(QB[SUBG], phaseIdx=0)
        tle.gpu.barrier_wait(QBR[SUBG], phaseIdx=0)
        sq = SQ.slot(SUBG)
        sqr = SQR.slot(SUBG)
        sp_buf = SP.slot(SUBG)

        maximum = tl.full((SUB_BH,), -float("inf"), tl.float32)
        denominator = tl.zeros((SUB_BH,), tl.float32)
        running_scale = tl.zeros((SUB_BH,), tl.float32)
        acc = tl.zeros((SUB_BH, 512), tl.float32)

        for step in range(0, n_fast):
            slot = step & 1
            phase = (step >> 1) & 1
            tle.gpu.barrier_wait(KB[slot], phaseIdx=phase)
            tle.gpu.barrier_wait(KBR[slot], phaseIdx=phase)
            content = tle.gpu.wgmma(sq, SK.slot(slot), trans_b=True)
            content = tle.gpu.wgmma(sqr, SR.slot(slot), acc=content, trans_b=True)
            tle.gpu.barrier_wait(KSB_BAR[slot], phaseIdx=phase)
            ks = tl.load(tle.gpu.local_ptr(SKS.slot(slot)))
            content = tle.gpu.wgmma_wait(0, content)

            ck = content * ks[None, :]
            new_maximum = tl.maximum(maximum, tl.max(ck, axis=1) * qs)
            alpha = tl.exp2(maximum - new_maximum)
            probabilities = tl.exp2(ck * qs[:, None] - new_maximum[:, None])
            weights = probabilities * ks[None, :]
            row_sum, weight_max = tl.reduce(
                (probabilities, weights), 1, _sum_max_combine
            )
            page_scale = tl.maximum(weight_max * (1.0 / 448.0), 1.0e-30)
            inv_page_scale = 1.0 / page_scale
            denominator = denominator * alpha + row_sum
            rescale = running_scale * alpha * inv_page_scale
            running_scale = page_scale
            maximum = new_maximum
            tl.store(
                tle.gpu.local_ptr(sp_buf),
                (weights * inv_page_scale[:, None]).to(tl.float8e4nv),
            )

            acc = tle.gpu.wgmma(sp_buf, SK.slot(slot), acc=acc * rescale[:, None])
            acc = tle.gpu.wgmma_wait(0, acc)
            tle.gpu.barrier_arrive(Free[slot], phaseIdx=phase)

        if HAS_TAIL:
            n_total = tl.load(Tasks + t_idx * 6 + 3)
            tail_rem = tl.load(Tasks + t_idx * 6 + 5) if PARTIAL_PAGE else 64
            for step in range(n_fast, n_total):
                slot = step & 1
                phase = (step >> 1) & 1
                tle.gpu.barrier_wait(KB[slot], phaseIdx=phase)
                tle.gpu.barrier_wait(KBR[slot], phaseIdx=phase)
                # Waiting KSB_BAR before wgmma guarantees DMA finished zeroing any
                # invalid rows of SK on partial last pages without a separate VSync.
                tle.gpu.barrier_wait(KSB_BAR[slot], phaseIdx=phase)
                ks = tl.load(tle.gpu.local_ptr(SKS.slot(slot)))
                content = tle.gpu.wgmma(sq, SK.slot(slot), trans_b=True)
                content = tle.gpu.wgmma(sqr, SR.slot(slot), acc=content, trans_b=True)
                content = tle.gpu.wgmma_wait(0, content)

                tokens = tl.arange(0, 64)
                scores = (content * qs[:, None]) * ks[None, :]
                if CAUSAL:
                    valid = tokens[None, :] < (
                        tail_rem - QLEN + (heads_0 // H)[:, None] + 1
                    )
                else:
                    valid = tokens[None, :] < tail_rem
                masked_scores = tl.where(valid, scores, -float("inf"))
                new_maximum = tl.maximum(maximum, tl.max(masked_scores, axis=1))
                safe_maximum = tl.where(new_maximum == -float("inf"), 0.0, new_maximum)
                alpha = tl.where(
                    new_maximum == -float("inf"), 1.0, tl.exp2(maximum - safe_maximum)
                )
                probabilities = tl.exp2(masked_scores - safe_maximum[:, None])
                weights = probabilities * ks[None, :]
                row_sum, weight_max = tl.reduce(
                    (probabilities, weights), 1, _sum_max_combine
                )
                page_scale = tl.maximum(weight_max * (1.0 / 448.0), 1.0e-30)
                inv_page_scale = 1.0 / page_scale
                denominator = denominator * alpha + row_sum
                rescale = running_scale * alpha * inv_page_scale
                running_scale = page_scale
                maximum = new_maximum
                tl.store(
                    tle.gpu.local_ptr(sp_buf),
                    (weights * inv_page_scale[:, None]).to(tl.float8e4nv),
                )

                acc = tle.gpu.wgmma(sp_buf, SK.slot(slot), acc=acc * rescale[:, None])
                acc = tle.gpu.wgmma_wait(0, acc)
                tle.gpu.barrier_arrive(Free[slot], phaseIdx=phase)

        b_out = tl.load(Tasks + t_idx * 6 + 0).to(tl.int64)
        pslot = tl.load(Tasks + t_idx * 6 + 4).to(tl.int64)
        is_direct = pslot < 0
        d512 = tl.arange(0, 512)
        inv_denom = 1.0 / tl.where(denominator > 0.0, denominator / running_scale, 1.0)
        row_base = tl.where(
            is_direct,
            Output + b_out * (H * QLEN * 512),
            Partial + pslot * (H * QLEN * 512),
        )
        out_ptrs = row_base + heads_0[:, None] * 512 + d512[None, :]
        out_val = acc * inv_denom[:, None]

        logsum_log2 = tl.where(
            denominator > 0.0, maximum + tl.log2(denominator), -float("inf")
        )
        lse_scale = tl.where(is_direct, 0.6931471805599453, 1.0)
        lse_ptr = tl.where(
            is_direct,
            LSE + (b_out * H + heads_0 % H) * QLEN + heads_0 // H,
            Stats + pslot * (H * QLEN) + heads_0,
        )
        if ALLOW_DUMMY:
            is_active = pslot != -2
            tl.store(out_ptrs, out_val, mask=is_active)
            tl.store(lse_ptr, logsum_log2 * lse_scale, mask=is_active)
        else:
            tl.store(out_ptrs, out_val)
            tl.store(lse_ptr, logsum_log2 * lse_scale)

    @triton.jit
    def _mla_dense_1wg_kernel(
        QS,
        KS,
        Table,
        Tasks,
        QD,
        QRD,
        KD,
        RD,
        Output,
        LSE,
        Partial,
        Stats,
        QSB,
        QSQ,
        QSH,
        KSB,
        KSTOKEN,
        TS,
        H: tl.constexpr,
        QLEN: tl.constexpr,
        SCALE: tl.constexpr,
        SUB_BH: tl.constexpr,
        G: tl.constexpr,
        CAUSAL: tl.constexpr,
        HAS_TAIL: tl.constexpr,
        PARTIAL_PAGE: tl.constexpr,
        ALLOW_DUMMY: tl.constexpr,
        ROPE_DTYPE: tl.constexpr,
    ):
        sq = tle.gpu.alloc((1, SUB_BH, 512), tl.float8e4nv, nv_mma_shared_layout=True)
        sqr = tle.gpu.alloc((1, SUB_BH, 64), ROPE_DTYPE, nv_mma_shared_layout=True)
        sk = tle.gpu.alloc((2, 64, 512), tl.float8e4nv, nv_mma_shared_layout=True)
        sr = tle.gpu.alloc((2, 64, 64), ROPE_DTYPE, nv_mma_shared_layout=True)
        sks = tle.gpu.alloc((2, 64), tl.float32, nv_mma_shared_layout=False)
        sp = tle.gpu.alloc((1, SUB_BH, 64), tl.float8e4nv, nv_mma_shared_layout=True)
        qb = tle.gpu.alloc_barriers(1, arrive_count=1, expect_bytes=SUB_BH * 512)
        qbr = tle.gpu.alloc_barriers(1, arrive_count=1, expect_bytes=SUB_BH * 64 * 2)
        kb = tle.gpu.alloc_barriers(2, arrive_count=1, expect_bytes=64 * 512)
        kbr = tle.gpu.alloc_barriers(2, arrive_count=1, expect_bytes=64 * 64 * 2)
        ksb_bar = tle.gpu.alloc_barriers(2, arrive_count=4)
        free = tle.gpu.alloc_barriers(2, arrive_count=4)
        tl.debug_barrier()
        tle.gpu.warp_specialize(
            [
                (
                    _cwg_flat_worker,
                    (
                        QS,
                        Tasks,
                        Output,
                        LSE,
                        Partial,
                        Stats,
                        sq,
                        sqr,
                        sk,
                        sr,
                        sks,
                        sp,
                        qb,
                        qbr,
                        kb,
                        kbr,
                        ksb_bar,
                        free,
                        QSB,
                        QSQ,
                        QSH,
                        H,
                        QLEN,
                        SCALE,
                        0,
                        SUB_BH,
                        1,
                        G,
                        CAUSAL,
                        HAS_TAIL,
                        PARTIAL_PAGE,
                        ALLOW_DUMMY,
                    ),
                ),
                (
                    _dma_flat_worker,
                    (
                        KS,
                        Table,
                        Tasks,
                        QD,
                        QRD,
                        KD,
                        RD,
                        sq,
                        sqr,
                        sk,
                        sr,
                        sks,
                        qb,
                        qbr,
                        kb,
                        kbr,
                        ksb_bar,
                        free,
                        KSB,
                        KSTOKEN,
                        TS,
                        H,
                        QLEN,
                        SUB_BH,
                        1,
                        G,
                        PARTIAL_PAGE,
                    ),
                ),
            ],
            worker_num_warps=[4],
            worker_num_regs=[48],
        )

    @triton.jit
    def _mla_dense_4wg_kernel(
        QS,
        KS,
        Table,
        Tasks,
        QD,
        QRD,
        KD,
        RD,
        Output,
        LSE,
        Partial,
        Stats,
        QSB,
        QSQ,
        QSH,
        KSB,
        KSTOKEN,
        TS,
        H: tl.constexpr,
        QLEN: tl.constexpr,
        SCALE: tl.constexpr,
        SUB_BH: tl.constexpr,
        G: tl.constexpr,
        CAUSAL: tl.constexpr,
        HAS_TAIL: tl.constexpr,
        PARTIAL_PAGE: tl.constexpr,
        ALLOW_DUMMY: tl.constexpr,
        ROPE_DTYPE: tl.constexpr,
    ):
        sq = tle.gpu.alloc((4, SUB_BH, 512), tl.float8e4nv, nv_mma_shared_layout=True)
        sqr = tle.gpu.alloc((4, SUB_BH, 64), ROPE_DTYPE, nv_mma_shared_layout=True)
        sk = tle.gpu.alloc((2, 64, 512), tl.float8e4nv, nv_mma_shared_layout=True)
        sr = tle.gpu.alloc((2, 64, 64), ROPE_DTYPE, nv_mma_shared_layout=True)
        sks = tle.gpu.alloc((2, 64), tl.float32, nv_mma_shared_layout=False)
        sp = tle.gpu.alloc((4, SUB_BH, 64), tl.float8e4nv, nv_mma_shared_layout=True)
        qb = tle.gpu.alloc_barriers(4, arrive_count=1, expect_bytes=SUB_BH * 512)
        qbr = tle.gpu.alloc_barriers(4, arrive_count=1, expect_bytes=SUB_BH * 64 * 2)
        kb = tle.gpu.alloc_barriers(2, arrive_count=1, expect_bytes=64 * 512)
        kbr = tle.gpu.alloc_barriers(2, arrive_count=1, expect_bytes=64 * 64 * 2)
        ksb_bar = tle.gpu.alloc_barriers(2, arrive_count=4)
        free = tle.gpu.alloc_barriers(2, arrive_count=16)
        tl.debug_barrier()
        tle.gpu.warp_specialize(
            [
                (
                    _cwg_flat_worker,
                    (
                        QS,
                        Tasks,
                        Output,
                        LSE,
                        Partial,
                        Stats,
                        sq,
                        sqr,
                        sk,
                        sr,
                        sks,
                        sp,
                        qb,
                        qbr,
                        kb,
                        kbr,
                        ksb_bar,
                        free,
                        QSB,
                        QSQ,
                        QSH,
                        H,
                        QLEN,
                        SCALE,
                        0,
                        SUB_BH,
                        4,
                        G,
                        CAUSAL,
                        HAS_TAIL,
                        PARTIAL_PAGE,
                        ALLOW_DUMMY,
                    ),
                ),
                (
                    _cwg_flat_worker,
                    (
                        QS,
                        Tasks,
                        Output,
                        LSE,
                        Partial,
                        Stats,
                        sq,
                        sqr,
                        sk,
                        sr,
                        sks,
                        sp,
                        qb,
                        qbr,
                        kb,
                        kbr,
                        ksb_bar,
                        free,
                        QSB,
                        QSQ,
                        QSH,
                        H,
                        QLEN,
                        SCALE,
                        1,
                        SUB_BH,
                        4,
                        G,
                        CAUSAL,
                        HAS_TAIL,
                        PARTIAL_PAGE,
                        ALLOW_DUMMY,
                    ),
                ),
                (
                    _cwg_flat_worker,
                    (
                        QS,
                        Tasks,
                        Output,
                        LSE,
                        Partial,
                        Stats,
                        sq,
                        sqr,
                        sk,
                        sr,
                        sks,
                        sp,
                        qb,
                        qbr,
                        kb,
                        kbr,
                        ksb_bar,
                        free,
                        QSB,
                        QSQ,
                        QSH,
                        H,
                        QLEN,
                        SCALE,
                        2,
                        SUB_BH,
                        4,
                        G,
                        CAUSAL,
                        HAS_TAIL,
                        PARTIAL_PAGE,
                        ALLOW_DUMMY,
                    ),
                ),
                (
                    _cwg_flat_worker,
                    (
                        QS,
                        Tasks,
                        Output,
                        LSE,
                        Partial,
                        Stats,
                        sq,
                        sqr,
                        sk,
                        sr,
                        sks,
                        sp,
                        qb,
                        qbr,
                        kb,
                        kbr,
                        ksb_bar,
                        free,
                        QSB,
                        QSQ,
                        QSH,
                        H,
                        QLEN,
                        SCALE,
                        3,
                        SUB_BH,
                        4,
                        G,
                        CAUSAL,
                        HAS_TAIL,
                        PARTIAL_PAGE,
                        ALLOW_DUMMY,
                    ),
                ),
                (
                    _dma_flat_worker,
                    (
                        KS,
                        Table,
                        Tasks,
                        QD,
                        QRD,
                        KD,
                        RD,
                        sq,
                        sqr,
                        sk,
                        sr,
                        sks,
                        qb,
                        qbr,
                        kb,
                        kbr,
                        ksb_bar,
                        free,
                        KSB,
                        KSTOKEN,
                        TS,
                        H,
                        QLEN,
                        SUB_BH,
                        4,
                        G,
                        PARTIAL_PAGE,
                    ),
                ),
            ],
            worker_num_warps=[4, 4, 4, 4],
            worker_num_regs=[192, 192, 192, 48],
        )

    @triton.jit
    def _fast_combine_kernel(
        Partial,
        Stats,
        SplitList,
        Output,
        LSE,
        HEADS: tl.constexpr,
        H: tl.constexpr,
        QLEN: tl.constexpr,
        HEADS_PER_CTA: tl.constexpr,
        CHECK_ACTIVE: tl.constexpr,
    ):
        idx = tl.program_id(0)
        b = tl.load(SplitList + idx * 3 + 0).to(tl.int64)
        poff = tl.load(SplitList + idx * 3 + 1).to(tl.int64)
        nsplits = tl.load(SplitList + idx * 3 + 2)
        if (not CHECK_ACTIVE) or (nsplits > 0):
            base_h = tl.program_id(1) * HEADS_PER_CTA
            d = tl.arange(0, 512)
            row = HEADS * 512
            for chunk in tl.static_range(HEADS_PER_CTA // 8):
                h = base_h + chunk * 8 + tl.arange(0, 8)
                maximum = tl.full((8,), float("-inf"), tl.float32)
                denominator = tl.zeros((8,), tl.float32)
                result = tl.zeros((8, 512), tl.float32)
                for s in range(0, nsplits):
                    slot = poff + s
                    val = tl.load(Stats + slot * HEADS + h)
                    new_max = tl.maximum(maximum, val)
                    safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)
                    alpha = tl.exp2(maximum - safe_max)
                    w = tl.exp2(val - safe_max)
                    pv = tl.load(
                        Partial + slot * row + h[:, None] * 512 + d[None, :]
                    ).to(tl.float32)
                    result = result * alpha[:, None] + pv * w[:, None]
                    denominator = denominator * alpha + w
                    maximum = new_max
                valid = denominator > 0
                nat_lse = tl.where(
                    valid,
                    (tl.log2(denominator) + maximum) * 0.6931471805599453,
                    float("-inf"),
                )
                factor = tl.where(valid, 1.0 / denominator, 0.0)
                tl.store(
                    Output + b * row + h[:, None] * 512 + d[None, :],
                    result * factor[:, None],
                )
                tl.store(LSE + (b * H + h % H) * QLEN + h // H, nat_lse)


@triton.jit
def _plan_dynamic_worklist_kernel(
    Lengths,
    NumSplitsPtr,
    Tasks,
    SplitList,
    LS,
    B: tl.constexpr,
    P_LOGICAL: tl.constexpr,
    MAX_TASKS: tl.constexpr,
    QLEN: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_NUM_SPLITS: tl.constexpr,
    FORCE_NO_SPLIT: tl.constexpr,
):
    total_pages = 0
    for b in range(0, B):
        length = tl.load(Lengths + b * LS)
        pos_len = tl.where(length > 0, length, 0)
        total_pages += (pos_len + 63) // 64

    no_split = total_pages == 0
    if FORCE_NO_SPLIT:
        no_split = total_pages >= 0
    if HAS_NUM_SPLITS:
        ns_req = tl.load(NumSplitsPtr)
        no_split = no_split | (ns_req == 1)

    p_eff = tl.minimum(P_LOGICAL, tl.maximum(total_pages, 1))
    t_out = 0
    poff = 0
    cum = 0

    for b in range(0, B):
        length = tl.load(Lengths + b * LS)
        pos_len = tl.where(length > 0, length, 0)
        np = (pos_len + 63) // 64
        safe_toks = (pos_len - QLEN + 1) if CAUSAL else pos_len
        safe_toks = tl.where(safe_toks > 0, safe_toks, 0)
        fe = tl.minimum(np, safe_toks // 64)
        last_rem = tl.where(pos_len > 0, ((pos_len - 1) % 64) + 1, 64)

        if (np == 0) | no_split:
            tl.store(Tasks + t_out * 6 + 0, b)
            tl.store(Tasks + t_out * 6 + 1, 0)
            tl.store(Tasks + t_out * 6 + 2, fe)
            tl.store(Tasks + t_out * 6 + 3, np)
            tl.store(Tasks + t_out * 6 + 4, -1)
            tl.store(Tasks + t_out * 6 + 5, last_rem)
            t_out += 1
            tl.store(SplitList + b * 3 + 0, b)
            tl.store(SplitList + b * 3 + 1, 0)
            tl.store(SplitList + b * 3 + 2, 0)
        else:
            fb = ((cum + 1) * p_eff - 1) // total_pages
            lb = ((cum + np) * p_eff - 1) // total_pages
            ns = lb - fb + 1
            base = poff
            if ns > 1:
                tl.store(SplitList + b * 3 + 0, b)
                tl.store(SplitList + b * 3 + 1, base)
                tl.store(SplitList + b * 3 + 2, ns)
                poff += ns
            else:
                tl.store(SplitList + b * 3 + 0, b)
                tl.store(SplitList + b * 3 + 1, 0)
                tl.store(SplitList + b * 3 + 2, 0)
            for c in range(fb, lb + 1):
                gs = (total_pages * c) // p_eff
                ge = (total_pages * (c + 1)) // p_eff
                sp = tl.maximum(0, gs - cum)
                ep = tl.minimum(np, ge - cum)
                n_fast = tl.maximum(0, tl.minimum(ep, fe) - sp)
                pslot = tl.where(ns > 1, base + (c - fb), -1)
                tail_rem = tl.where(ep == np, last_rem, 64)
                tl.store(Tasks + t_out * 6 + 0, b)
                tl.store(Tasks + t_out * 6 + 1, sp)
                tl.store(Tasks + t_out * 6 + 2, n_fast)
                tl.store(Tasks + t_out * 6 + 3, ep - sp)
                tl.store(Tasks + t_out * 6 + 4, pslot)
                tl.store(Tasks + t_out * 6 + 5, tail_rem)
                t_out += 1
        cum += np

    for idx in range(t_out, MAX_TASKS):
        tl.store(Tasks + idx * 6 + 0, 0)
        tl.store(Tasks + idx * 6 + 1, 0)
        tl.store(Tasks + idx * 6 + 2, 0)
        tl.store(Tasks + idx * 6 + 3, 0)
        tl.store(Tasks + idx * 6 + 4, -2)
        tl.store(Tasks + idx * 6 + 5, 64)


@triton.jit
def _dense_fp8_mla_fallback_kernel(
    QN,
    QR,
    KN,
    KR,
    QS,
    KS,
    Table,
    Lengths,
    Out,
    LSE,
    MAX_BLKS,
    SCALE: tl.constexpr,
    QLEN: tl.constexpr,
    H: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    q_idx = tl.program_id(1).to(tl.int64)
    h_offs = (tl.program_id(2) * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
    h_mask = h_offs < H

    length = tl.load(Lengths + b)
    max_allowed = tl.minimum(
        length, (length - QLEN + q_idx.to(tl.int32) + 1) if CAUSAL else length
    )
    num_pages = (tl.maximum(max_allowed, 0) + 63) // 64

    d512 = tl.arange(0, 512)
    d64 = tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    qh_off = (b * QLEN + q_idx) * H + h_offs

    qs = tl.load(QS + qh_off, mask=h_mask, other=0.0).to(tl.float32) * (
        SCALE * 1.4426950408889634
    )
    qn = tl.load(
        QN + qh_off[:, None] * 512 + d512[None, :], mask=h_mask[:, None], other=0.0
    ).to(tl.float32)
    qr = tl.load(
        QR + qh_off[:, None] * 64 + d64[None, :], mask=h_mask[:, None], other=0.0
    ).to(tl.float32)

    maximum = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    denominator = tl.zeros((BLOCK_H,), tl.float32)
    acc = tl.zeros((BLOCK_H, 512), tl.float32)

    for p_idx in range(0, num_pages):
        page = tl.load(Table + b * MAX_BLKS + p_idx).to(tl.int64)
        valid = p_idx * 64 + tokens < max_allowed
        ks = tl.load(KS + page * 64 + tokens, mask=valid, other=0.0).to(tl.float32)
        kn = tl.load(
            KN + (page * 64 + tokens[:, None]) * 512 + d512[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        kr = tl.load(
            KR + (page * 64 + tokens[:, None]) * 64 + d64[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)

        scores = tl.dot(qn, tl.trans(kn), allow_tf32=False) + tl.dot(
            qr, tl.trans(kr), allow_tf32=False
        )
        masked_scores = tl.where(
            valid[None, :], (scores * qs[:, None]) * ks[None, :], -float("inf")
        )
        new_max = tl.maximum(maximum, tl.max(masked_scores, axis=1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.where(new_max == -float("inf"), 1.0, tl.exp2(maximum - safe_max))
        probs = tl.exp2(masked_scores - safe_max[:, None])
        acc = acc * alpha[:, None] + tl.dot(probs * ks[None, :], kn, allow_tf32=False)
        denominator = denominator * alpha + tl.sum(probs, axis=1)
        maximum = new_max

    inv_denom = tl.where(denominator > 0.0, 1.0 / denominator, 0.0)
    nat_lse = tl.where(
        denominator > 0.0,
        (maximum + tl.log2(denominator)) * 0.6931471805599453,
        -float("inf"),
    )
    tl.store(
        Out + qh_off[:, None] * 512 + d512[None, :],
        acc * inv_denom[:, None],
        mask=h_mask[:, None],
    )
    tl.store(LSE + (b * H + h_offs) * QLEN + q_idx, nat_lse, mask=h_mask)


_DUMMY_TASK: _Task = (0, 0, 0, 0, -2, 64)


def _interleave_padded(queues: list[list[_Task]]) -> list[_Task]:
    """Interleave per-SM queues with dummy padding so pid % len(queues) preserves SM."""
    num_queues = len(queues)
    max_depth = max(len(q) for q in queues)
    out: list[_Task] = []
    for layer in range(max_depth):
        limit = (
            num_queues
            if layer < max_depth - 1
            else max(idx for idx in range(num_queues) if layer < len(queues[idx])) + 1
        )
        for sm_idx in range(limit):
            q = queues[sm_idx]
            out.append(q[layer] if layer < len(q) else _DUMMY_TASK)
    return out


def _slice_equal_bins(
    order: Sequence[int],
    pages: list[int],
    fast_ends: list[int],
    last_rems: list[int],
    total_pages: int,
    p_eff: int,
    pad_sm: bool,
    fixed_oh: float,
    comb_oh: float,
) -> tuple[float, list[_Task], list[_Split], int]:
    bins: list[list[_Task]] = [[] for _ in range(p_eff)]
    splits: list[_Split] = []
    poff = cum = 0
    for b in order:
        num_pages = pages[b]
        if num_pages == 0:
            bins[0].append((b, 0, 0, 0, -1, last_rems[b]))
            continue
        fb = ((cum + 1) * p_eff - 1) // total_pages
        lb = ((cum + num_pages) * p_eff - 1) // total_pages
        ns, base = lb - fb + 1, poff
        if ns > 1:
            splits.append((b, base, ns))
            poff += ns
        for c in range(fb, lb + 1):
            sp = max(0, (total_pages * c) // p_eff - cum)
            ep = min(num_pages, (total_pages * (c + 1)) // p_eff - cum)
            n_fast = max(0, min(ep, fast_ends[b]) - sp)
            bins[c].append(
                (
                    b,
                    sp,
                    n_fast,
                    ep - sp,
                    base + (c - fb) if ns > 1 else -1,
                    last_rems[b] if ep == num_pages else 64,
                )
            )
        cum += num_pages
    for bucket in bins:
        bucket.sort(key=lambda item: -item[3])
    if pad_sm:
        interleaved = _interleave_padded(bins)
    else:
        max_depth = max(len(bucket) for bucket in bins)
        interleaved = [
            bins[c][layer]
            for layer in range(max_depth)
            for c in range(p_eff)
            if layer < len(bins[c])
        ]
    score = max(sum(item[3] + fixed_oh for item in bucket) for bucket in bins) + (
        comb_oh if splits else 0.0
    )
    return score, interleaved, splits, max(poff, 1)


def _plan_host_lpt_sm(
    lengths_list: Sequence[int],
    p_logical: int,
    qlen: int,
    causal: bool,
    device: torch.device,
    *,
    is_1wg: bool = False,
    force_no_split: bool = False,
    fixed_oh: float = 3.5,
    comb_oh: float = 6.0,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, bool, bool, bool]:
    """Build round-robin SM-balanced flat worklist from host sequence lengths."""
    batch = len(lengths_list)
    pages = [(max(int(length), 0) + 63) // 64 for length in lengths_list]
    fast_ends: list[int] = []
    last_rems: list[int] = []
    has_partial = has_tail = False
    for length, num_pages in zip(lengths_list, pages):
        clamped = max(int(length), 0)
        has_partial = has_partial or (clamped % 64 != 0)
        safe_toks = (clamped - qlen + 1) if causal else clamped
        fast_end = min(num_pages, max(safe_toks, 0) // 64)
        has_tail = has_tail or (num_pages > fast_end)
        fast_ends.append(fast_end)
        last_rems.append(((clamped - 1) % 64) + 1 if clamped > 0 else 64)

    total_pages = sum(pages)
    nz_pages = [p for p in pages if p > 0]
    if total_pages == 0 or force_no_split:
        tasks = [(b, 0, fast_ends[b], pages[b], -1, last_rems[b]) for b in range(batch)]
        return (
            torch.tensor(tasks, dtype=torch.int32, device=device),
            torch.tensor([[0, 0, 0]], dtype=torch.int32, device=device),
            len(tasks),
            0,
            1,
            has_tail,
            has_partial,
            False,
        )

    mean_p = sum(nz_pages) / len(nz_pages)
    is_uniform = (max(nz_pages) - min(nz_pages)) <= max(2, int(0.15 * mean_p))

    def _make_task(b: int, sp: int, ep: int, pslot: int) -> _Task:
        return (
            b,
            sp,
            max(0, min(ep, fast_ends[b]) - sp),
            ep - sp,
            pslot,
            last_rems[b] if ep == pages[b] else 64,
        )

    def _pack_round_robin(
        raw_tasks: list[_Task], num_splits: int
    ) -> tuple[float, list[_Task]]:
        sm_cost = [0.0] * p_logical
        sm_queues: list[list[_Task]] = [[] for _ in range(p_logical)]
        for task in sorted(raw_tasks, key=lambda item: -item[3]):
            target = min(range(p_logical), key=lambda idx: sm_cost[idx])
            sm_queues[target].append(task)
            sm_cost[target] += task[3] + fixed_oh
        return (
            max(sm_cost) + (comb_oh if num_splits > 0 else 0.0),
            _interleave_padded(sm_queues),
        )

    best_score, best_tasks = _pack_round_robin(
        [_make_task(b, 0, pages[b], -1) for b in range(batch)], 0
    )
    best_splits: list[_Split] = []
    best_poff = 1

    if is_uniform:
        p_target = (
            180 if (is_1wg and 100 <= batch <= 128 and p_logical >= 120) else p_logical
        )
        p_eff = min(p_target, total_pages)
        sc, inter, sl, poff = _slice_equal_bins(
            range(batch),
            pages,
            fast_ends,
            last_rems,
            total_pages,
            p_eff,
            p_eff <= p_logical,
            fixed_oh,
            comb_oh,
        )
        if sc < best_score:
            best_score, best_tasks, best_splits, best_poff = sc, inter, sl, poff
    else:
        p_eff = min(p_logical, total_pages)
        for order in (
            range(batch),
            sorted(range(batch), key=lambda b: -pages[b]),
            sorted(range(batch), key=lambda b: pages[b]),
        ):
            sc, inter, sl, poff = _slice_equal_bins(
                order,
                pages,
                fast_ends,
                last_rems,
                total_pages,
                p_eff,
                True,
                fixed_oh,
                comb_oh,
            )
            if sc < best_score:
                best_score, best_tasks, best_splits, best_poff = sc, inter, sl, poff
        max_p, ideal = max(nz_pages), total_pages / p_logical
        caps = sorted(
            {
                max(1, int(ideal * f))
                for f in (0.95, 0.75, 0.6, 0.5, 0.4, 0.33, 0.25, 0.2)
            },
            reverse=True,
        )
        for cap in caps:
            if cap >= max_p:
                continue
            raw_cand: list[_Task] = []
            sl_cand: list[_Split] = []
            poff_cand = 0
            for b in range(batch):
                num_pages = pages[b]
                if num_pages == 0:
                    raw_cand.append(_make_task(b, 0, 0, -1))
                    continue
                ns, base = max(1, (num_pages + cap - 1) // cap), poff_cand
                if ns > 1:
                    sl_cand.append((b, base, ns))
                    poff_cand += ns
                for s in range(ns):
                    sp, ep = (num_pages * s) // ns, (num_pages * (s + 1)) // ns
                    raw_cand.append(_make_task(b, sp, ep, base + s if ns > 1 else -1))
            sc, inter = _pack_round_robin(raw_cand, len(sl_cand))
            if sc < best_score:
                best_score, best_tasks, best_splits, best_poff = (
                    sc,
                    inter,
                    sl_cand,
                    max(poff_cand, 1),
                )

    return (
        torch.tensor(best_tasks, dtype=torch.int32, device=device),
        torch.tensor(best_splits or [[0, 0, 0]], dtype=torch.int32, device=device),
        len(best_tasks),
        len(best_splits),
        best_poff,
        has_tail,
        has_partial,
        any(task[4] == -2 for task in best_tasks),
    )


def _select_tle_kernel(n_wg: int):
    return _mla_dense_1wg_kernel if n_wg == 1 else _mla_dense_4wg_kernel


def _make_descriptors(q_nope, q_rope, k_cache_lora, k_cache_rope, sub_bh: int):
    return (
        TensorDescriptor.from_tensor(
            q_nope.reshape(-1, D_CKV), block_shape=[sub_bh, D_CKV]
        ),
        TensorDescriptor.from_tensor(
            q_rope.reshape(-1, D_ROPE), block_shape=[sub_bh, D_ROPE]
        ),
        TensorDescriptor.from_tensor(
            k_cache_lora.view(-1, D_CKV), block_shape=[PAGE_SIZE, D_CKV]
        ),
        TensorDescriptor.from_tensor(
            k_cache_rope.view(-1, D_ROPE), block_shape=[PAGE_SIZE, D_ROPE]
        ),
    )


def _launch_tle_kernel(kfn, grid_size: int, tensors: tuple, meta: tuple) -> None:
    qs, ks, block_table, tasks, descs, out, lse, partial, stats = tensors
    qd, qrd, kd, rd = descs
    kfn[(grid_size,)](
        qs,
        ks,
        block_table,
        tasks,
        qd,
        qrd,
        kd,
        rd,
        out,
        lse,
        partial,
        stats,
        qs.stride(0),
        qs.stride(1),
        qs.stride(2),
        ks.stride(0),
        ks.stride(1),
        block_table.stride(0),
        *meta,
        num_warps=4,
        num_stages=1,
        **_TLE_MUSA_OPTIONS,
    )


def _launch_dynamic_tle(
    inputs: tuple[torch.Tensor, ...],
    out: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    num_splits: Optional[int | torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_nope, q_rope, k_cache_lora, k_cache_rope = inputs[:4]
    q_scale, k_scale, block_table, cache_seqlens = inputs[4:]
    batch, queries, heads, _ = q_nope.shape
    qh = queries * heads
    n_wg, sub_bh, group_count, p_logical = _select_kernel_topology(
        queries, heads, _get_num_sms(q_nope.device)
    )
    qs, ks = _normalize_scales(q_scale, k_scale)
    force_no_split = isinstance(num_splits, int) and num_splits == 1
    has_ns_tensor = isinstance(num_splits, torch.Tensor)
    ns_ptr = num_splits if has_ns_tensor else cache_seqlens

    max_tasks = batch if force_no_split else (batch + p_logical)
    max_partial = 1 if force_no_split else (batch + p_logical)
    total_bytes = (
        _align_up(max_tasks * 24)
        + _align_up(batch * 12)
        + _align_up(max_partial * qh * D_CKV * out.element_size())
        + _align_up(max_partial * qh * 4)
        + 1024
    )
    with _WORKSPACE_POOL.acquire(q_nope.device, total_bytes) as pool_buf:
        tasks, off = _view_from_pool(pool_buf, 0, (max_tasks, 6), torch.int32)
        split_list, off = _view_from_pool(pool_buf, off, (batch, 3), torch.int32)
        partial, off = _view_from_pool(
            pool_buf, off, (max_partial, qh, D_CKV), out.dtype
        )
        stats, _ = _view_from_pool(pool_buf, off, (max_partial, qh), torch.float32)

        _plan_dynamic_worklist_kernel[(1,)](
            cache_seqlens,
            ns_ptr,
            tasks,
            split_list,
            cache_seqlens.stride(0),
            batch,
            p_logical,
            max_tasks,
            queries,
            causal,
            has_ns_tensor,
            force_no_split,
            num_warps=1,
        )
        descs = _make_descriptors(q_nope, q_rope, k_cache_lora, k_cache_rope, sub_bh)
        rope_tl_dtype = tl.bfloat16 if q_rope.dtype == torch.bfloat16 else tl.float16
        _launch_tle_kernel(
            _select_tle_kernel(n_wg),
            max_tasks * group_count,
            (qs, ks, block_table, tasks, descs, out, lse, partial, stats),
            (
                heads,
                queries,
                softmax_scale,
                sub_bh,
                group_count,
                causal,
                True,
                True,
                True,
                rope_tl_dtype,
            ),
        )
        if not force_no_split:
            hpc = 16 if qh >= 16 else 8
            _fast_combine_kernel[(batch, qh // hpc)](
                partial,
                stats,
                split_list,
                out,
                lse,
                qh,
                heads,
                queries,
                hpc,
                True,
                num_warps=4,
            )
    return out, lse


def _launch_fallback(
    inputs: tuple[torch.Tensor, ...],
    out: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: float,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_nope, q_rope, k_cache_lora, k_cache_rope = inputs[:4]
    q_scale, k_scale, block_table, cache_seqlens = inputs[4:]
    batch, queries, heads, _ = q_nope.shape
    qs, ks = _normalize_scales(q_scale, k_scale)
    kn = (
        k_cache_lora.squeeze(2) if k_cache_lora.ndim == 4 else k_cache_lora
    ).contiguous()
    kr = (
        k_cache_rope.squeeze(2) if k_cache_rope.ndim == 4 else k_cache_rope
    ).contiguous()
    table = block_table.contiguous()
    block_h = 16
    _dense_fp8_mla_fallback_kernel[(batch, queries, triton.cdiv(heads, block_h))](
        q_nope.contiguous(),
        q_rope.contiguous(),
        kn,
        kr,
        qs.contiguous(),
        ks.contiguous(),
        table,
        cache_seqlens.contiguous(),
        out,
        lse,
        table.shape[1],
        softmax_scale,
        queries,
        heads,
        causal,
        block_h,
        num_warps=4,
    )
    return out, lse


class FlashMLAFp8MthreadsPreparedHandle:
    """Reusable prepared decode handle for MThreads pure-TLE FP8 dense MLA."""

    def __init__(
        self,
        inputs: tuple[torch.Tensor, ...],
        softmax_scale: float,
        causal: bool,
        num_splits: Optional[int | torch.Tensor],
        initial_cache_seqlens: Optional[Sequence[int]],
    ) -> None:
        q_nope, q_rope, k_cache_lora, k_cache_rope = inputs[:4]
        q_scale, k_scale, block_table, cache_seqlens = inputs[4:]
        self._inputs = inputs
        self.q_nope = q_nope
        self.block_table = block_table
        self.cache_seqlens = cache_seqlens
        self.softmax_scale = softmax_scale
        self.causal = causal
        self.num_splits = num_splits

        self.batch, self.queries, self.heads, _ = q_nope.shape
        self.qh = self.queries * self.heads
        self.output_dtype = q_rope.dtype
        self.length_version = int(cache_seqlens._version)
        self.has_static_plan = False
        self.use_tle = _can_use_tle_fast_path(inputs)
        self.out = torch.empty(
            (self.batch, self.queries, self.heads, D_CKV),
            dtype=self.output_dtype,
            device=q_nope.device,
        )
        self.lse = torch.empty(
            (self.batch, self.heads, self.queries),
            dtype=torch.float32,
            device=q_nope.device,
        )
        self._cached_out: Optional[torch.Tensor] = None
        self._cached_lse: Optional[torch.Tensor] = None

        if self.use_tle and initial_cache_seqlens is not None:
            n_wg, sub_bh, group_count, p_logical = _select_kernel_topology(
                self.queries, self.heads, _get_num_sms(q_nope.device)
            )
            (
                self._tasks,
                self._split_list,
                self._num_tasks,
                self._num_splits,
                npoff,
                has_tail,
                has_partial,
                has_dummy,
            ) = _plan_host_lpt_sm(
                initial_cache_seqlens,
                p_logical,
                self.queries,
                causal,
                q_nope.device,
                is_1wg=(n_wg == 1),
                force_no_split=isinstance(num_splits, int) and num_splits == 1,
            )
            self._qs, self._ks = _normalize_scales(q_scale, k_scale)
            self._descs = _make_descriptors(
                q_nope, q_rope, k_cache_lora, k_cache_rope, sub_bh
            )
            self._partial = torch.empty(
                (npoff, self.qh, D_CKV), dtype=self.output_dtype, device=q_nope.device
            )
            self._stats = torch.empty(
                (npoff, self.qh), dtype=torch.float32, device=q_nope.device
            )
            self._kfn = _select_tle_kernel(n_wg)
            self._grid_size = self._num_tasks * group_count
            self._hpc = 16 if self.qh >= 16 else 8
            rope_tl = tl.bfloat16 if self.output_dtype == torch.bfloat16 else tl.float16
            self._meta = (
                self.heads,
                self.queries,
                softmax_scale,
                sub_bh,
                group_count,
                causal,
                has_tail,
                has_partial,
                has_dummy,
                rope_tl,
            )
            self.has_static_plan = True

    def _launch_static_kernels(self, out: torch.Tensor, lse: torch.Tensor) -> None:
        _launch_tle_kernel(
            self._kfn,
            self._grid_size,
            (
                self._qs,
                self._ks,
                self.block_table,
                self._tasks,
                self._descs,
                out,
                lse,
                self._partial,
                self._stats,
            ),
            self._meta,
        )
        if self._num_splits > 0:
            _fast_combine_kernel[(self._num_splits, self.qh // self._hpc)](
                self._partial,
                self._stats,
                self._split_list,
                out,
                lse,
                self.qh,
                self.heads,
                self.queries,
                self._hpc,
                False,
                num_warps=4,
            )

    def unbind(self) -> None:
        """Release caller input and descriptor references held by this handle."""
        self._inputs = None
        self.q_nope = None
        self.block_table = None
        self.cache_seqlens = None
        self._qs = None
        self._ks = None
        self._descs = None
        self._cached_out = None
        self._cached_lse = None
        self.has_static_plan = False

    def launch(
        self,
        *,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._inputs is None:
            raise RuntimeError("prepared handle is unbound")
        if (
            self.has_static_plan
            and out is self._cached_out
            and lse is self._cached_lse
            and self.cache_seqlens._version == self.length_version
            and not torch.musa.is_current_stream_capturing()
        ):
            self._launch_static_kernels(out, lse)
            return out, lse

        if (out is None) != (lse is None):
            raise ValueError("out and lse must be supplied together")
        if out is None:
            out, lse = self.out, self.lse
        else:
            out, lse = _validate_outputs(
                out, lse, self.q_nope, self.output_dtype, D_CKV
            )
        if self.batch == 0:
            return out, lse
        if not self.use_tle:
            return _launch_fallback(
                self._inputs, out, lse, self.softmax_scale, self.causal
            )
        if int(self.cache_seqlens._version) != self.length_version:
            self.has_static_plan = False
            self._cached_out = self._cached_lse = None
        if not self.has_static_plan or torch.musa.is_current_stream_capturing():
            return _launch_dynamic_tle(
                self._inputs,
                out,
                lse,
                self.softmax_scale,
                self.causal,
                num_splits=self.num_splits,
            )

        self._cached_out, self._cached_lse = out, lse
        self._launch_static_kernels(out, lse)
        return out, lse

    __call__ = launch


def prepare_flash_mla_with_kvcache_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int = D_CKV,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    num_splits: Optional[int | torch.Tensor] = None,
    *,
    initial_cache_seqlens: Optional[Sequence[int]] = None,
    max_cache_seqlens: Optional[Sequence[int]] = None,
) -> tuple[FlashMLAFp8MthreadsPreparedHandle, tuple[torch.Tensor, torch.Tensor]]:
    inputs = (
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        block_table,
        cache_seqlens,
    )
    _validate_inputs(inputs, head_dim_v)
    if max_cache_seqlens is not None and len(max_cache_seqlens) != q_nope.shape[0]:
        raise ValueError("max_cache_seqlens length must match batch size")
    scale = float(D_QK**-0.5 if softmax_scale is None else softmax_scale)
    handle = FlashMLAFp8MthreadsPreparedHandle(
        inputs, scale, causal, num_splits, initial_cache_seqlens
    )
    return handle, handle(out=handle.out, lse=handle.lse)


def flash_mla_with_kvcache_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int = D_CKV,
    tile_scheduler_metadata: Optional[object] = None,
    num_splits: Optional[int | torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = (
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        block_table,
        cache_seqlens,
    )
    _validate_inputs(inputs, head_dim_v)
    if tile_scheduler_metadata is not None:
        logger.debug("flash_mla FP8: ignoring external scheduler metadata on MThreads")
    out, lse = _validate_outputs(out, lse, q_nope, q_rope.dtype, head_dim_v)
    if q_nope.shape[0] == 0:
        return out, lse
    scale = float(D_QK**-0.5 if softmax_scale is None else softmax_scale)
    if _can_use_tle_fast_path(inputs):
        return _launch_dynamic_tle(
            inputs, out, lse, scale, causal, num_splits=num_splits
        )
    return _launch_fallback(inputs, out, lse, scale, causal)
