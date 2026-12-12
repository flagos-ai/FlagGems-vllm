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

from flaggems_vllm.ops.flash_mla import _get_num_sms
from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import (
    validate_dense_int8_inputs,
    validate_dense_outputs,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._metax.ops._flash_mla_int8_common import (
    MAX_WORKSPACE_BYTES,
    STAGED_CHUNK_WORKSPACE_BYTES,
    BaseFlashMLAInt8Handle,
    TLEStagedWorkspace,
    device_index_of,
    estimate_tle_staged_workspace_bytes,
    get_metax_tle_layouts,
    has_metax_commonir_tle,
    is_supported_metax_device,
    launch_batch_order,
    launch_tle_fused,
    merge_int8_partials,
    online_int8_mla_pv_step,
    select_balanced_batch_chunk,
    store_int8_mla_epilogue,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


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


def _dense_fused_splits(
    batch: int, merged_heads: int, capacity: int, num_sms: int
) -> int:
    max_pages = max(1, capacity // 64)
    if batch <= 16:
        target = max(1, (2 * num_sms) // max(1, batch))
        return max(1, min(16, max_pages, target))
    base = 8 if capacity >= 32768 else 4
    if batch <= 64:
        base = max(base, (2 * num_sms) // batch)
    return max(1, min(16, max_pages, base))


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
        if merged_heads == 64:
            sc_sp = max(
                1, min(max_pages, 32, max(8, slots // max(1, batch * head_tiles)))
            )
            vdim = 256
            v_sp = max(
                1,
                min(max_pages, 16, max(2, slots // max(1, batch * head_tiles * 2))),
            )
        elif merged_heads == 128:
            sc_sp = max(
                1, min(max_pages, 32, max(4, slots // max(1, batch * head_tiles)))
            )
            vdim = 256 if capacity <= 4096 else 512
            if vdim == 256 and batch * head_tiles * 2 >= num_sms:
                v_sp = 1
            elif batch >= 64:
                v_sp = max(1, min(max_pages, 2))
            else:
                v_sp = max(
                    1,
                    min(
                        max_pages,
                        16,
                        slots // max(1, batch * head_tiles * (512 // vdim)),
                    ),
                )
        else:
            sc_sp = max(
                1, min(max_pages, 32, max(4, slots // max(1, batch * head_tiles)))
            )
            vdim = 512
            if batch * head_tiles >= slots:
                v_sp = 1
            else:
                v_sp = max(1, min(max_pages, 16, slots // max(1, batch * head_tiles)))
        fold = 0
        use_batch_order = 1 < batch <= 256
    per_batch_bytes = estimate_tle_staged_workspace_bytes(
        1, merged_heads, capacity, sc_sp, v_sp, fold, batch >= 64
    )
    b_chunk = select_balanced_batch_chunk(
        batch, per_batch_bytes, STAGED_CHUNK_WORKSPACE_BYTES
    )
    return sc_sp, v_sp, vdim, fold, use_batch_order, b_chunk


class TLEFusedDenseHandle(FlashMLAInt8PreparedHandle):
    """Pure FlagTree#1834 TLE 32 KB auto-aliased fused dense handle (BH=16/32)."""

    def __init__(
        self,
        tensors: tuple[torch.Tensor, ...],
        scale: float,
        causal: bool,
        splits: int,
        head_tile: int,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
    ):
        super().__init__(
            tensors,
            splits,
            scale,
            causal,
            out=out,
            lse=lse,
            allocate_split_workspace=splits > 1,
        )
        self.head_tile = head_tile
        self.capacity = tensors[6].shape[1] * 64
        self.layouts = get_metax_tle_layouts()
        if 1 < self.batch <= 256:
            self.batch_order = torch.empty(
                (self.batch,), dtype=torch.int32, device=tensors[0].device
            )

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.batch == 0 or self.heads == 0:
            return self.output, self.lse
        q, qr, kv, kr, qs, ks, table, lengths = self.tensors
        with torch_device_fn.device(q.device):
            self._prepare_batch_order()
            launch_tle_fused(
                q=q,
                qr=qr,
                kv=kv,
                kr=kr,
                qs=qs,
                ks=ks,
                selected_scales=None,
                table=table,
                lengths=lengths,
                batch_order=self.batch_order,
                output=self.output,
                lse=self.lse,
                partial=self.partial,
                stats=self.stats,
                table_stride=table.stride(0),
                batch=self.batch,
                heads=self.heads,
                queries=self.queries,
                capacity=self.capacity,
                splits=self.splits,
                scale=self.scale,
                head_tile=self.head_tile,
                is_sparse=False,
                uses_raw_indices=False,
                has_rope=True,
                causal=self.causal and self.queries > 1,
                layouts=self.layouts,
                num_stages=2,
                pipeline="basic",
            )
        return self.output, self.lse


class TLEStagedDenseHandle(FlashMLAInt8PreparedHandle):
    """Pure FlagTree#1834 TLE batch-chunked staged Scores+Values dense handle (BH=64)."""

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
        self.b_chunk = b_chunk
        if use_batch_order and self.batch > 1:
            self.batch_order = torch.empty(
                (self.batch,), dtype=torch.int32, device=device
            )
        self.staged = TLEStagedWorkspace(
            b_chunk=b_chunk,
            merged_heads=merged,
            capacity=self.capacity,
            score_splits=score_splits,
            value_splits=value_splits,
            vdim=vdim,
            fold_sc_splits=fold_sc_splits,
            use_direct_exp=self.batch >= 64,
            device=device,
        )

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.batch == 0 or self.heads == 0:
            return self.output, self.lse
        q, qr, kv, kr, qs, ks, table, lengths = self.tensors
        with torch_device_fn.device(q.device):
            self._prepare_batch_order()
            self.staged.launch(
                q=q,
                qr=qr,
                kv=kv,
                kr=kr,
                qs=qs,
                ks=ks,
                selected_scales=None,
                table=table,
                lengths=lengths,
                batch_order=self.batch_order,
                output=self.output,
                lse=self.lse,
                total_batch=self.batch,
                table_stride=table.stride(0),
                heads=self.heads,
                queries=self.queries,
                cache_tokens=0,
                scale=self.scale,
                is_sparse=False,
                uses_raw_indices=False,
                has_rope=True,
                causal=self.causal and self.queries > 1,
            )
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
            + estimate_tle_staged_workspace_bytes(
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
