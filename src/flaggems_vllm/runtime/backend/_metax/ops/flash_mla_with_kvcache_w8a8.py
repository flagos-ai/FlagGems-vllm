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

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - non-FlagTree Triton builds
    tle = None

from flaggems_vllm.ops.flash_mla import _get_num_sms
from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import (
    validate_dense_int8_inputs,
    validate_dense_outputs,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._metax.ops._flash_mla_dense_tle_kernels import (
    _get_dense_u32_16_w4_layout,
    build_dense_persistent_plan_kernel,
    dense_fused_32kb_w4_kernel,
    dense_fused_32kb_w4_persistent_kernel,
    dense_scores_1x_i8_tle_kernel,
    dense_values_1x_i8_tle_kernel,
    merge_dense_1x_probs_kernel,
    merge_dense_persistent_fused_kernel,
)
from flaggems_vllm.runtime.backend._metax.ops._flash_mla_int8_common import (
    LOG2E,
    MAX_WORKSPACE_BYTES,
    BaseFlashMLAInt8Handle,
    _capture_tle_launch,
    _fast_launch_allowed,
    device_index_of,
    get_metax_tle_layouts,
    has_metax_commonir_tle,
    is_supported_metax_device,
    launch_batch_order,
    merge_int8_partials,
    merge_tle_fused_1w_kernel,
    merge_tle_v_1w_unperm_kernel,
    online_int8_mla_pv_step,
    replay_tle_launch_plan,
    select_balanced_batch_chunk,
    sort_batches_by_length,
    store_int8_mla_epilogue,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)
# 1-byte ScoresI8 fits 32K+ varlen dense batches (256 heads) within 1200 MiB.
STAGED_CHUNK_WORKSPACE_BYTES = 1200 * 1024 * 1024


@libentry()
@triton.jit
def dense_int8_mla_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Table,
    Lengths,
    Partial,
    Stats,
    Output,
    LSE,
    Q_STRIDES: tl.constexpr,
    QR_STRIDES: tl.constexpr,
    KV_STRIDES: tl.constexpr,
    KR_STRIDES: tl.constexpr,
    QS_STRIDES: tl.constexpr,
    KS_STRIDES: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    LENGTH_STRIDE: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE: tl.constexpr,
    SQ: tl.constexpr,
    CAUSAL: tl.constexpr,
    BH: tl.constexpr,
):
    head_tile, batch, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    heads = head_tile * BH + tl.arange(0, BH)
    queries, qheads = heads // H, heads % H
    merged_heads = SQ * H
    content_dims = tl.arange(0, 64)
    rope_dims = tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    q_base = (
        Q
        + batch * Q_STRIDES[0]
        + queries[:, None] * Q_STRIDES[1]
        + qheads[:, None] * Q_STRIDES[2]
    )
    qr = tl.load(
        QR
        + batch * QR_STRIDES[0]
        + queries[:, None] * QR_STRIDES[1]
        + qheads[:, None] * QR_STRIDES[2]
        + rope_dims[None, :],
        heads[:, None] < merged_heads,
        0,
    )
    qs = tl.load(
        QS + batch * QS_STRIDES[0] + queries * QS_STRIDES[1] + qheads * QS_STRIDES[2],
        heads < merged_heads,
        0,
    )
    length = tl.load(Lengths + batch * LENGTH_STRIDE)
    query_length = tl.full((BH,), length, tl.int32)
    if CAUSAL:
        query_length = tl.maximum(length - SQ + queries + 1, 0)
    maximum = tl.full((BH,), -float("inf"), tl.float32)
    denominator = tl.zeros((BH,), tl.float32)
    acc0 = tl.zeros((128, BH), tl.float32)
    acc1 = tl.zeros((128, BH), tl.float32)
    acc2 = tl.zeros((128, BH), tl.float32)
    acc3 = tl.zeros((128, BH), tl.float32)
    valid_pages = tl.cdiv(length, 64)
    first_page = valid_pages * split // SPLITS
    end_page = valid_pages * (split + 1) // SPLITS
    for page_idx in range(first_page, end_page):
        page = tl.load(Table + batch * TABLE_STRIDE + page_idx).to(tl.int64)
        valid = page_idx * 64 + tokens < length
        kv_base = KV + page * KV_STRIDES[0] + tokens[:, None] * KV_STRIDES[1]
        content_raw = tl.zeros((64, BH), tl.int32)
        # A full query tile kept across PV spills on C550.
        for chunk in tl.range(8, loop_unroll_factor=1, disable_licm=True):
            dims = chunk * 64 + content_dims
            q = tl.load(
                q_base + dims[None, :], heads[:, None] < merged_heads, 0, volatile=True
            )
            key = tl.load(kv_base + dims[None, :], valid[:, None], 0)
            content_raw = tl.dot(key, tl.trans(q), content_raw, out_dtype=tl.int32)
        kr = tl.load(
            KR
            + page * KR_STRIDES[0]
            + tokens[:, None] * KR_STRIDES[1]
            + rope_dims[None, :],
            valid[:, None],
            0,
        )
        ks = tl.load(KS + page * KS_STRIDES[0] + tokens * KS_STRIDES[1], valid, 0)
        content_scores = tl.trans(content_raw).to(tl.float32)
        rope_scores = tl.trans(tl.dot(kr, tl.trans(qr), out_dtype=tl.float32))
        scores = (
            (content_scores + rope_scores)
            * qs[:, None]
            * ks[None, :]
            * (SCALE * 1.4426950408889634)
        )
        scores = tl.where(
            page_idx * 64 + tokens[None, :] < query_length[:, None],
            scores,
            -float("inf"),
        )
        maximum, denominator, acc0, acc1, acc2, acc3 = online_int8_mla_pv_step(
            scores, ks, kv_base, valid, maximum, denominator, acc0, acc1, acc2, acc3
        )
    store_int8_mla_epilogue(
        acc0,
        acc1,
        acc2,
        acc3,
        maximum,
        denominator,
        Output,
        LSE,
        Partial,
        Stats,
        batch,
        heads,
        qheads,
        queries,
        heads < merged_heads,
        B,
        H,
        SQ,
        split,
        SPLITS,
    )


class FlashMLAInt8PreparedHandle(BaseFlashMLAInt8Handle):
    """Reuse workspace for decode; calls must be serialized on one stream."""

    def __init__(
        self,
        tensors: tuple[torch.Tensor, ...],
        splits: int,
        scale: float,
        causal: bool,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        *,
        allocate_split_workspace: bool = True,
    ):
        self.tensors = tensors
        query, rope = tensors[0], tensors[1]
        super().__init__(
            query,
            rope.dtype,
            splits,
            scale,
            out=out,
            lse=lse,
            allocate_split_workspace=allocate_split_workspace,
        )
        self.causal = causal
        self.kernel = dense_int8_mla_kernel

    def _prepare_batch_order(self):
        launch_batch_order(self.tensors[7], self.batch_order, self.batch)

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.batch == 0 or self.heads == 0:
            return self.output, self.lse
        query, rope, kv, kv_rope, qs, ks, table, lengths = self.tensors
        with torch_device_fn.device(query.device):
            self._prepare_batch_order()
            self.kernel[self.grid](
                *self.tensors,
                self.partial,
                self.stats,
                self.output,
                self.lse,
                query.stride(),
                rope.stride(),
                kv.stride(),
                kv_rope.stride(),
                qs.stride(),
                ks.stride(),
                table.stride(0),
                lengths.stride(0),
                self.batch,
                self.heads,
                self.splits,
                self.scale,
                self.queries,
                self.causal,
                BH=self.head_tile,
                num_warps=self.num_warps,
                num_stages=2,
                scenario="mla",
                **self.kernel_arguments,
            )
            if self.splits > 1:
                merge_int8_partials[(self.batch, self.queries * self.heads)](
                    self.partial,
                    self.stats,
                    self.output,
                    self.lse,
                    self.batch,
                    self.heads,
                    self.queries,
                    self.splits,
                    NORMALIZED=self.normalized_partials,
                    num_warps=4,
                )
        return self.output, self.lse


# ---------------------------------------------------------------------------
# Scheduling & Prepared Handles
# ---------------------------------------------------------------------------


def _dense_fused_splits(
    batch: int, merged_heads: int, capacity: int, num_sms: int
) -> int:
    max_pages = max(1, capacity // 64)
    if batch <= 16:
        target = max(1, (2 * num_sms) // max(1, batch))
        return max(1, min(16, max_pages, target))
    base = 8 if capacity >= 24576 else 4
    if batch <= 64:
        base = max(base, (2 * num_sms) // batch)
    return max(1, min(16, max_pages, base))


def _estimate_dense_staged_1x_bytes(
    b_chunk: int,
    merged_heads: int,
    capacity: int,
    score_splits: int,
    value_splits: int,
    fold_sc_splits: int,
    use_direct_exp: bool,
) -> int:
    max_pages = capacity // 64
    head_tiles = merged_heads // 64
    rows = b_chunk * merged_heads
    return (
        rows * capacity
        + rows * max_pages * 4
        + (rows * score_splits * 2 * 4 if score_splits > 1 else 0)
        + (rows * 4 if fold_sc_splits == 0 else 0)
        + rows * 4
        + (rows * value_splits * 512 * 4 if value_splits > 1 else 0)
        + (4 * score_splits * b_chunk * head_tiles if use_direct_exp else 0)
    )


def _dense_staged_schedule(
    batch: int, merged_heads: int, capacity: int, num_sms: int
) -> tuple[int, int, int, int, bool, int]:
    """Return (score_splits, value_splits, vdim, fold_sc_splits, use_batch_order, b_chunk)."""
    max_pages = max(1, capacity // 64)
    slots = 2 * num_sms
    if merged_heads == 64 and batch <= 16 and 2048 <= capacity <= 16384:
        if batch <= 4 and capacity <= 8192:
            sc_sp = max(1, min(max_pages, num_sms // batch))
            v_sp = max(1, min(max_pages, slots // (4 * batch)))
        elif batch == 8 and capacity <= 4096:
            sc_sp = max(1, min(max_pages, 64, slots // batch))
            v_sp = max(1, min(max_pages, 32, num_sms // (2 * batch)))
        else:
            sc_sp = max(1, min(max_pages, 64, slots // batch))
            v_sp = max(1, min(max_pages, 32, slots // (2 * batch)))
        fold = sc_sp if (sc_sp > 1 and v_sp > 1) else 0
        use_batch_order = False
        vdim = 256
    else:
        head_tiles = merged_heads // 64
        fold = 0
        # 1x-INT8 Values (24 KB SMEM, occ=2) beats vdim=512 (occ=1) across all capacities.
        vdim = 256
        if merged_heads == 64:
            if batch >= 64 and capacity <= 4096:
                sc_sp = max(1, min(max_pages, 4))
                v_sp = max(1, min(max_pages, 2))
                fold = sc_sp if (sc_sp > 1 and v_sp > 1) else 0
            else:
                sc_sp = max(
                    1, min(max_pages, 32, max(8, slots // max(1, batch * head_tiles)))
                )
                min_v_sp = 4 if (batch >= 64 and capacity >= 16384) else 2
                v_sp = max(
                    1,
                    min(
                        max_pages,
                        16,
                        max(min_v_sp, slots // max(1, batch * head_tiles * 2)),
                    ),
                )
        elif merged_heads == 128:
            sc_sp = max(
                1, min(max_pages, 32, max(4, slots // max(1, batch * head_tiles)))
            )
            if batch * head_tiles * 2 >= num_sms:
                v_sp = 1
            else:
                v_sp = max(
                    1,
                    min(max_pages, 16, slots // max(1, batch * head_tiles * 2)),
                )
        else:
            min_sc = 2 if (batch * head_tiles >= slots and capacity <= 12288) else 4
            sc_sp = max(
                1, min(max_pages, 32, max(min_sc, slots // max(1, batch * head_tiles)))
            )
            if batch * head_tiles * 2 >= num_sms:
                v_sp = 1
            else:
                v_sp = max(
                    1, min(max_pages, 16, slots // max(1, batch * head_tiles * 2))
                )
        use_batch_order = 1 < batch <= 256
    per_batch_bytes = _estimate_dense_staged_1x_bytes(
        1, merged_heads, capacity, sc_sp, v_sp, fold, batch >= 64
    )
    b_chunk = select_balanced_batch_chunk(
        batch, per_batch_bytes, STAGED_CHUNK_WORKSPACE_BYTES
    )
    return sc_sp, v_sp, vdim, fold, use_batch_order, b_chunk


def _has_metax_iglp() -> bool:
    if tle is None:
        return False
    try:
        return tle.gpu.metax.iglp is not None
    except AttributeError:
        return False


class TLEFusedDenseHandle(FlashMLAInt8PreparedHandle):
    """Pure FlagTree#1834 TLE 32 KB auto-aliased 1x-INT8 fused handle (BH=16/32)."""

    def __init__(
        self,
        tensors: tuple[torch.Tensor, ...],
        scale: float,
        causal: bool,
        splits: int,
        head_tile: int,
        num_sms: int,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
    ):
        self.use_persistent = head_tile == 16 and 16 <= tensors[0].shape[0] <= 256
        super().__init__(
            tensors,
            splits,
            scale,
            causal,
            out=out,
            lse=lse,
            allocate_split_workspace=(not self.use_persistent) and splits > 1,
        )
        device = tensors[0].device
        self.head_tile = head_tile
        self.capacity = tensors[6].shape[1] * 64
        self.layouts = get_metax_tle_layouts()
        self.use_iglp = head_tile == 16 and _has_metax_iglp()
        self._device_index = device_index_of(tensors[0])
        self._fast_key = None
        self._fast_plan: Optional[list] = None
        merged = self.queries * self.heads
        if self.use_persistent:
            self.workers = 2 * num_sms
            max_slots = min(2 * self.workers, self.workers + self.batch)
            self.cum_pages = torch.empty(
                (self.batch + 1,), dtype=torch.int32, device=device
            )
            self.batch_first_w = torch.empty(
                (self.batch,), dtype=torch.int32, device=device
            )
            self.batch_slot_start = torch.empty(
                (self.batch,), dtype=torch.int32, device=device
            )
            self.batch_num_splits = torch.empty(
                (self.batch,), dtype=torch.int32, device=device
            )
            self.partial = torch.empty(
                (max_slots, merged, 512), dtype=torch.float32, device=device
            )
            self.stats = torch.empty(
                (max_slots, 2, merged), dtype=torch.float32, device=device
            )
        elif 1 < self.batch <= 256:
            self.batch_order = torch.empty(
                (self.batch,), dtype=torch.int32, device=device
            )

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.batch == 0 or self.heads == 0:
            return self.output, self.lse
        q, qr, kv, kr, qs, ks, table, lengths = self.tensors
        key = (
            q.data_ptr(),
            qr.data_ptr(),
            kv.data_ptr(),
            kr.data_ptr(),
            qs.data_ptr(),
            ks.data_ptr(),
            table.data_ptr(),
            lengths.data_ptr(),
            self.output.data_ptr(),
            self.lse.data_ptr(),
        )
        allow_fast = _fast_launch_allowed()
        with torch_device_fn.device(q.device):
            if allow_fast and self._fast_plan is not None and self._fast_key == key:
                replay_tle_launch_plan(self._fast_plan, self._device_index)
                return self.output, self.lse
            plan: Optional[list] = [] if allow_fast else None
            ok = allow_fast
            merged = self.queries * self.heads
            lay = self.layouts
            if self.use_persistent:
                blk = triton.next_power_of_2(max(self.batch, 16))
                plan_args = (
                    lengths,
                    self.cum_pages,
                    self.batch_first_w,
                    self.batch_slot_start,
                    self.batch_num_splits,
                    self.batch,
                    self.workers,
                    blk,
                )
                ok = (
                    _capture_tle_launch(
                        build_dense_persistent_plan_kernel,
                        (1,),
                        plan_args,
                        {"num_warps": 4, "num_stages": 1},
                        plan if ok else None,
                    )
                    and ok
                )
                pers_args = (
                    q,
                    qr,
                    kv,
                    kr,
                    qs,
                    ks,
                    table,
                    lengths,
                    self.cum_pages,
                    self.batch_first_w,
                    self.batch_slot_start,
                    self.batch_num_splits,
                    self.output,
                    self.lse,
                    self.partial,
                    self.stats,
                    table.stride(0),
                    self.batch,
                    self.heads,
                    self.queries,
                    self.workers,
                    self.scale * LOG2E,
                    self.head_tile,
                    self.causal and self.queries > 1,
                    self.use_iglp,
                    lay["qk_4x1"],
                    lay["pv_4x1"],
                    lay["rope_4x1"],
                    lay["qt_128_4x1"],
                    lay["qrt_4x1"],
                    lay["k_sh"],
                    lay["r_sh"],
                    lay["p_sh"],
                    lay["v_lds_128_4x1"],
                )
                ok = (
                    _capture_tle_launch(
                        dense_fused_32kb_w4_persistent_kernel,
                        (merged // self.head_tile, self.workers),
                        pers_args,
                        {
                            "num_warps": 4,
                            "num_stages": 1,
                            "pipeline": "cpasync",
                            "scenario": "",
                        },
                        plan if ok else None,
                    )
                    and ok
                )
                merge_args = (
                    self.partial,
                    self.stats,
                    self.batch_slot_start,
                    self.batch_num_splits,
                    self.output,
                    self.lse,
                    self.heads,
                    self.queries,
                )
                ok = (
                    _capture_tle_launch(
                        merge_dense_persistent_fused_kernel,
                        (self.batch, merged),
                        merge_args,
                        {"num_warps": 1, "num_stages": 1},
                        plan if ok else None,
                    )
                    and ok
                )
            else:
                if self.batch_order is not None:
                    sort_args = (
                        lengths,
                        self.batch_order,
                        lengths.stride(0),
                        self.batch,
                        triton.next_power_of_2(self.batch),
                    )
                    ok = (
                        _capture_tle_launch(
                            sort_batches_by_length,
                            (1,),
                            sort_args,
                            {"num_warps": 4, "num_stages": 1},
                            plan if ok else None,
                        )
                        and ok
                    )
                is_bh32 = self.head_tile == 32
                fused_args = (
                    q,
                    qr,
                    kv,
                    kr,
                    qs,
                    ks,
                    table,
                    lengths,
                    self.batch_order,
                    self.output if self.splits == 1 else None,
                    self.lse if self.splits == 1 else None,
                    self.partial if self.splits > 1 else None,
                    self.stats if self.splits > 1 else None,
                    table.stride(0),
                    self.batch,
                    self.heads,
                    self.queries,
                    self.splits,
                    self.scale * LOG2E,
                    self.head_tile,
                    self.causal and self.queries > 1,
                    self.batch_order is not None,
                    not is_bh32,
                    self.use_iglp,
                    lay["qk_2x2"] if is_bh32 else lay["qk_4x1"],
                    lay["pv_4x1"],
                    lay["rope_2x2"] if is_bh32 else lay["rope_4x1"],
                    lay["qt_128_2x2"] if is_bh32 else lay["qt_128_4x1"],
                    lay["qrt_2x2"] if is_bh32 else lay["qrt_4x1"],
                    lay["k_sh"],
                    lay["r_sh"],
                    lay["p_sh"],
                    lay["v_lds_128_4x1"],
                )
                ok = (
                    _capture_tle_launch(
                        dense_fused_32kb_w4_kernel,
                        (merged // self.head_tile, self.splits, self.batch),
                        fused_args,
                        {
                            "num_warps": 4,
                            "num_stages": 1,
                            "pipeline": "cpasync",
                            "scenario": "",
                        },
                        plan if ok else None,
                    )
                    and ok
                )
                if self.splits > 1:
                    merge_args = (
                        self.partial,
                        self.stats,
                        self.output,
                        self.lse,
                        self.batch,
                        self.heads,
                        self.queries,
                        self.splits,
                        512,
                    )
                    ok = (
                        _capture_tle_launch(
                            merge_tle_fused_1w_kernel,
                            (self.batch, merged),
                            merge_args,
                            {"num_warps": 1, "num_stages": 1},
                            plan if ok else None,
                        )
                        and ok
                    )
            if ok and plan:
                self._fast_key = key
                self._fast_plan = plan
            else:
                self._fast_key = None
                self._fast_plan = None
        return self.output, self.lse


class TLEStagedDenseHandle(FlashMLAInt8PreparedHandle):
    """Pure FlagTree#1834 TLE batch-chunked 1x-INT8 staged dense handle (BH=64)."""

    def __init__(
        self,
        tensors: tuple[torch.Tensor, ...],
        scale: float,
        causal: bool,
        score_splits: int,
        value_splits: int,
        vdim: int,
        fold_sc_splits: int,
        use_batch_order: bool,
        b_chunk: int,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
    ):
        super().__init__(
            tensors,
            1,
            scale,
            causal,
            out=out,
            lse=lse,
            allocate_split_workspace=False,
        )
        merged = self.queries * self.heads
        device = tensors[0].device
        self.capacity = tensors[6].shape[1] * 64
        self.head_tile = 64
        self.head_tiles = merged // 64
        self.b_chunk = b_chunk
        self.score_splits = score_splits
        self.value_splits = value_splits
        self.vdim = vdim
        self.fold_sc_splits = fold_sc_splits
        self.use_direct_exp = self.batch >= 64
        self.layouts = get_metax_tle_layouts()
        self.u32_16_w4 = _get_dense_u32_16_w4_layout()
        self._device_index = device_index_of(tensors[0])
        self._fast_key = None
        self._fast_plan: Optional[list] = None
        if use_batch_order and self.batch > 1:
            self.batch_order = torch.empty(
                (self.batch,), dtype=torch.int32, device=device
            )
        max_pages = self.capacity // 64
        self.scores = torch.empty(
            (b_chunk, max_pages, merged, 64), dtype=torch.int8, device=device
        )
        self.scores_u32 = self.scores.view(torch.uint32)
        self.page_log_scale = torch.empty(
            (b_chunk, max_pages, merged), dtype=torch.float32, device=device
        )
        self.split_stats = (
            torch.empty(
                (b_chunk, score_splits, 2, merged), dtype=torch.float32, device=device
            )
            if score_splits > 1
            else None
        )
        self.global_max = (
            None
            if fold_sc_splits > 0
            else torch.empty((b_chunk, merged), dtype=torch.float32, device=device)
        )
        self.global_inv_den = torch.empty(
            (b_chunk, merged), dtype=torch.float32, device=device
        )
        self.row_bad = (
            torch.zeros(
                (score_splits * b_chunk * self.head_tiles,),
                dtype=torch.int32,
                device=device,
            )
            if self.use_direct_exp
            else None
        )
        self.partial = (
            torch.empty(
                (value_splits, b_chunk, merged, 512), dtype=torch.float32, device=device
            )
            if value_splits > 1
            else None
        )

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.batch == 0 or self.heads == 0:
            return self.output, self.lse
        q, qr, kv, kr, qs, ks, table, lengths = self.tensors
        key = (
            q.data_ptr(),
            qr.data_ptr(),
            kv.data_ptr(),
            kr.data_ptr(),
            qs.data_ptr(),
            ks.data_ptr(),
            table.data_ptr(),
            lengths.data_ptr(),
            0 if self.batch_order is None else self.batch_order.data_ptr(),
            self.output.data_ptr(),
            self.lse.data_ptr(),
        )
        allow_fast = _fast_launch_allowed()
        with torch_device_fn.device(q.device):
            if allow_fast and self._fast_plan is not None and self._fast_key == key:
                replay_tle_launch_plan(self._fast_plan, self._device_index)
                return self.output, self.lse

            plan: Optional[list] = [] if allow_fast else None
            ok = allow_fast
            has_order = self.batch_order is not None
            if has_order:
                sort_args = (
                    lengths,
                    self.batch_order,
                    lengths.stride(0),
                    self.batch,
                    triton.next_power_of_2(self.batch),
                )
                ok = (
                    _capture_tle_launch(
                        sort_batches_by_length,
                        (1,),
                        sort_args,
                        {"num_warps": 4, "num_stages": 1},
                        plan if ok else None,
                    )
                    and ok
                )

            merged = self.queries * self.heads
            lay = self.layouts
            scale_log2 = self.scale * LOG2E
            causal = self.causal and self.queries > 1
            i32_kv = kv.numel() < 2**31
            i32_sc = (
                kr.numel() < 2**31
                and q.numel() < 2**31
                and qr.numel() < 2**31
                and self.batch * table.stride(0) < 2**31
                and self.b_chunk * self.capacity * merged < 2**31
            )
            scores_kwargs = {
                "num_warps": 4,
                "num_stages": 2,
                "pipeline": "basic",
                "scenario": "mla",
            }
            values_kwargs = {
                "num_warps": 4,
                "num_stages": 1,
                "pipeline": "cpasync",
                "scenario": "",
            }
            for b0 in range(0, self.batch, self.b_chunk):
                bc = min(self.b_chunk, self.batch - b0)
                sc_args = (
                    q,
                    qr,
                    kv,
                    kr,
                    qs,
                    ks,
                    table,
                    lengths,
                    self.batch_order,
                    self.scores,
                    self.page_log_scale,
                    self.split_stats,
                    self.global_max if self.score_splits == 1 else None,
                    self.global_inv_den if self.score_splits == 1 else None,
                    self.lse if self.score_splits == 1 else None,
                    self.row_bad,
                    b0,
                    table.stride(0),
                    self.heads,
                    self.queries,
                    self.capacity,
                    self.score_splits,
                    scale_log2,
                    causal,
                    self.use_direct_exp,
                    False,
                    has_order,
                    lay["qk_1x4"],
                    lay["rope_1x4"],
                    lay["qt_128_1x4"],
                    lay["qrt_1x4"],
                    lay["k_sh"],
                    lay["r_sh"],
                    lay["mma_1x4_lin"],
                    lay["pe_lin_1x4"],
                    i32_kv,
                    i32_sc,
                )
                ok = (
                    _capture_tle_launch(
                        dense_scores_1x_i8_tle_kernel,
                        (self.score_splits, self.head_tiles, bc),
                        sc_args,
                        scores_kwargs,
                        plan if ok else None,
                    )
                    and ok
                )
                if self.use_direct_exp:
                    rep_args = (*sc_args[:24], False, True, *sc_args[26:])
                    ok = (
                        _capture_tle_launch(
                            dense_scores_1x_i8_tle_kernel,
                            (self.score_splits, self.head_tiles, bc),
                            rep_args,
                            scores_kwargs,
                            plan if ok else None,
                        )
                        and ok
                    )
                if self.score_splits > 1 and self.fold_sc_splits == 0:
                    mp_args = (
                        self.split_stats,
                        self.global_max,
                        self.global_inv_den,
                        self.lse,
                        self.batch_order,
                        b0,
                        bc,
                        self.heads,
                        self.queries,
                        self.score_splits,
                        has_order,
                    )
                    ok = (
                        _capture_tle_launch(
                            merge_dense_1x_probs_kernel,
                            (triton.cdiv(bc * merged, 64),),
                            mp_args,
                            {"num_warps": 4, "num_stages": 1},
                            plan if ok else None,
                        )
                        and ok
                    )
                v_args = (
                    kv,
                    table,
                    lengths,
                    self.batch_order,
                    self.scores_u32,
                    self.page_log_scale,
                    self.split_stats if self.fold_sc_splits > 0 else None,
                    self.global_max,
                    self.global_inv_den,
                    self.output if self.value_splits == 1 else None,
                    self.lse if self.fold_sc_splits > 0 else None,
                    self.partial,
                    b0,
                    bc,
                    table.stride(0),
                    self.heads,
                    self.queries,
                    self.capacity,
                    self.value_splits,
                    self.vdim,
                    has_order,
                    self.fold_sc_splits,
                    lay["pv_4x1"],
                    lay["k_sh"],
                    lay["v_lds_256"],
                    lay["p_sh"],
                    self.u32_16_w4,
                    i32_kv,
                    i32_sc,
                )
                ok = (
                    _capture_tle_launch(
                        dense_values_1x_i8_tle_kernel,
                        (512 // self.vdim, self.head_tiles, bc * self.value_splits),
                        v_args,
                        values_kwargs,
                        plan if ok else None,
                    )
                    and ok
                )
                if self.value_splits > 1:
                    mv_args = (
                        self.partial,
                        self.global_inv_den,
                        self.output,
                        self.batch_order,
                        b0,
                        bc,
                        merged,
                        self.value_splits,
                        self.vdim,
                        has_order,
                    )
                    ok = (
                        _capture_tle_launch(
                            merge_tle_v_1w_unperm_kernel,
                            (bc, merged * (512 // self.vdim)),
                            mv_args,
                            {"num_warps": 1, "num_stages": 1},
                            plan if ok else None,
                        )
                        and ok
                    )
            if ok and plan:
                self._fast_key = key
                self._fast_plan = plan
            else:
                self._fast_key = None
                self._fast_plan = None
        return self.output, self.lse


def prepare_flash_mla_with_kvcache_fwd_w8a8_int8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_lora: torch.Tensor,
    k_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int = 512,
    *,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    num_splits: Optional[int | torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
) -> tuple[FlashMLAInt8PreparedHandle, tuple[torch.Tensor, torch.Tensor]]:
    """Decode 64-token pages; RoPE is divided by the content scale as in PR851.

    Active page IDs and lengths must be valid, scales finite and positive.
    Causal queries attend the aligned suffix of the valid cache.
    """
    batch, queries, heads, tensors, scale = validate_dense_int8_inputs(
        q_nope,
        q_rope,
        k_lora,
        k_rope,
        q_scale,
        k_scale,
        block_table,
        cache_seqlens,
        head_dim_v,
        softmax_scale=softmax_scale,
        causal=causal,
        device_label="MetaX",
    )
    if isinstance(num_splits, torch.Tensor):
        # Avoid per-step D2H sync; derive splits from shape on MetaX.
        num_splits = None
    num_sms = _get_num_sms(q_nope.device)
    if num_splits is None:
        splits = min(
            16,
            triton.next_power_of_2(
                max(
                    1,
                    triton.cdiv(
                        4 * num_sms,
                        max(1, batch * triton.cdiv(queries * heads, 16)),
                    ),
                )
            ),
        )
        splits = min(splits, max(1, triton.next_power_of_2(block_table.shape[1])))
    else:
        splits = num_splits
    if (
        isinstance(splits, bool)
        or not isinstance(splits, int)
        or splits not in (1, 2, 4, 8, 16)
    ):
        raise ValueError("num_splits must be one of 1, 2, 4, 8, 16")
    validate_dense_outputs(out, lse, q_nope, q_rope.dtype, head_dim_v)
    output_bytes = batch * queries * heads * 512 * q_rope.element_size()
    partial_bytes = (splits if splits > 1 else 0) * batch * queries * heads * 512 * 4
    if max(output_bytes, partial_bytes) > 2**31 - 1:
        raise NotImplementedError(
            "output and partial workspaces must fit signed INT32 indexing"
        )
    capacity = block_table.shape[1] * 64
    merged_heads = queries * heads
    rows = batch * merged_heads
    use_tle_fused = merged_heads in (16, 32)
    fast_path = (
        has_metax_commonir_tle()
        and is_supported_metax_device(device_index_of(q_nope))
        and num_splits is None
        and 0 < batch < 2**14
        and (
            merged_heads in (16, 32) or (merged_heads >= 64 and merged_heads % 64 == 0)
        )
        and triton.cdiv(merged_heads, 64) < 2**16
        and 0 < capacity <= 65536
        and batch * capacity < 2**31
        and all(tensor.is_contiguous() for tensor in tensors)
        and all(tensor.data_ptr() % 16 == 0 for tensor in tensors[:6])
        and (out is None or (out.is_contiguous() and out.data_ptr() % 16 == 0))
        and (lse is None or lse.is_contiguous())
    )
    if fast_path and use_tle_fused:
        fused_splits = _dense_fused_splits(batch, merged_heads, capacity, num_sms)
        workspace_bytes = output_bytes + rows * 4
        if merged_heads == 16 and 16 <= batch <= 256:
            workers = 2 * num_sms
            max_slots = min(2 * workers, workers + batch)
            workspace_bytes += (
                max_slots * merged_heads * (512 + 2) * 4 + (4 * batch + 1) * 4
            )
        else:
            if fused_splits > 1:
                workspace_bytes += fused_splits * rows * (512 + 2) * 4
            if 1 < batch <= 256:
                workspace_bytes += 4 * batch
    elif fast_path:
        sc_sp, v_sp, vdim, fold_sc_splits, use_batch_order, b_chunk = (
            _dense_staged_schedule(batch, merged_heads, capacity, num_sms)
        )
        workspace_bytes = (
            output_bytes
            + rows * 4
            + _estimate_dense_staged_1x_bytes(
                b_chunk,
                merged_heads,
                capacity,
                sc_sp,
                v_sp,
                fold_sc_splits,
                batch >= 64,
            )
            + (4 * batch if use_batch_order else 0)
        )
    if fast_path:
        if torch.cuda.is_current_stream_capturing():
            fast_path = workspace_bytes <= MAX_WORKSPACE_BYTES
        else:
            free_bytes, _ = torch.cuda.mem_get_info(q_nope.device)
            free_bytes += torch.cuda.memory_reserved(
                q_nope.device
            ) - torch.cuda.memory_allocated(q_nope.device)
            fast_path = workspace_bytes <= min(MAX_WORKSPACE_BYTES, free_bytes // 2)
    if fast_path:
        if use_tle_fused:
            handle = TLEFusedDenseHandle(
                tensors,
                scale,
                causal,
                fused_splits,
                merged_heads,
                num_sms,
                out=out,
                lse=lse,
            )
        else:
            handle = TLEStagedDenseHandle(
                tensors,
                scale,
                causal,
                sc_sp,
                v_sp,
                vdim,
                fold_sc_splits,
                use_batch_order,
                b_chunk,
                out=out,
                lse=lse,
            )
    else:
        handle = FlashMLAInt8PreparedHandle(
            tensors, splits, scale, causal, out=out, lse=lse
        )
    return handle, handle()


def flash_mla_with_kvcache_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int = 512,
    tile_scheduler_metadata: object | None = None,
    num_splits: Optional[int | torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tile_scheduler_metadata is not None:
        logger.debug("flash_mla INT8: ignoring external scheduler metadata on MetaX")
    _, outputs = prepare_flash_mla_with_kvcache_fwd_w8a8_int8(
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        block_table,
        cache_seqlens,
        head_dim_v,
        softmax_scale=softmax_scale,
        causal=causal,
        num_splits=num_splits,
        out=out,
        lse=lse,
    )
    return outputs


def flash_mla_with_kvcache_fwd_w8a8_int8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_lora: torch.Tensor,
    k_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int = 512,
    tile_scheduler_metadata: object | None = None,
    num_splits: Optional[int | torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return flash_mla_with_kvcache_w8a8(
        q_nope,
        q_rope,
        k_lora,
        k_rope,
        q_scale,
        k_scale,
        block_table,
        cache_seqlens,
        head_dim_v,
        tile_scheduler_metadata=tile_scheduler_metadata,
        num_splits=num_splits,
        softmax_scale=softmax_scale,
        causal=causal,
        out=out,
        lse=lse,
    )
