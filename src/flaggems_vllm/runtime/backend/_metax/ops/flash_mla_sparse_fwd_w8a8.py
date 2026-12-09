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

import math
from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.flash_mla import _get_num_sms
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._metax.ops._flash_mla_int8_common import (
    device_index_of,
    fused_tle_32kb_w4_kernel,
    get_metax_tle_layouts,
    has_metax_commonir_tle,
    is_supported_metax_device,
    merge_int8_partials,
    merge_tle_fused_1w_kernel,
    merge_tle_probs_kernel,
    merge_tle_v_1w_unperm_kernel,
    scores_tle_kernel,
    values_tle_db_swar_kernel,
)
from flaggems_vllm.utils import libentry

MAX_SPARSE_ROWS = 16384
LENGTH_BLOCK = 256
COMPACT_BLOCK = 1024
MAX_WORKSPACE_BYTES = 8 * 1024**3
_CHUNK_WORKSPACE_BYTES = 1200 * 1024 * 1024
_LOG2E = 1.4426950408889634


@dataclass(frozen=True)
class SparseMLATensors:
    query_nope: torch.Tensor
    query_rope: torch.Tensor
    kv_nope: torch.Tensor
    kv_rope: torch.Tensor
    query_scale: torch.Tensor
    kv_scale: torch.Tensor
    page_table: torch.Tensor
    lengths: torch.Tensor


@libentry()
@triton.jit
def initialize_sparse_lengths(
    Counts, ROWS: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Counts + offsets, K, offsets < ROWS)


@libentry()
@triton.jit
def gather_sparse_scales(
    Indices,
    Scales,
    Selected,
    ELEMENTS: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(Indices + offsets, offsets < ELEMENTS, -1)
    valid = (ids >= 0) & (ids < TOKENS) & (offsets < ELEMENTS)
    weights = tl.load(Scales + ids, valid, -1.0)
    tl.store(Selected + offsets, weights, offsets < ELEMENTS)


@libentry()
@triton.jit
def compact_sparse_indices(
    Indices,
    Lengths,
    Table,
    Counts,
    K: tl.constexpr,
    CAP: tl.constexpr,
    TOKENS: tl.constexpr,
    HAS_LENGTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    length = tl.minimum(tl.maximum(tl.load(Lengths + row), 0), K) if HAS_LENGTH else K
    running_count = tl.zeros((), dtype=tl.int32)
    for tile_start in range(0, CAP, BLOCK):
        positions = tile_start + offsets
        selected = tl.load(Indices + row * K + positions, positions < K, -1)
        valid = (positions < length) & (selected >= 0) & (selected < TOKENS)
        ranks = running_count + tl.cumsum(valid.to(tl.int32)) - 1
        tl.store(Table + row * CAP + ranks, selected, valid)
        running_count += tl.sum(valid.to(tl.int32), 0)
    for tile_start in range(0, CAP, BLOCK):
        positions = tile_start + offsets
        tl.store(
            Table + row * CAP + positions,
            0,
            (positions >= running_count) & (positions < CAP),
        )
    tl.store(Counts + row, running_count)


@libentry()
@triton.jit
def sparse_output_epilogue(
    Source,
    LSE,
    Sink,
    Output,
    H: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    dims = tl.arange(0, 512)
    base = (row * H + head) * 512 + dims
    values = tl.load(Source + base)
    if HAS_SINK:
        lse = tl.load(LSE + row * H + head)
        sink = tl.load(Sink + head)
        # Empty rows use +inf LSE and must remain zero even for an infinite sink.
        delta = sink - lse
        ratio = tl.exp(-tl.abs(delta))
        weight = tl.where(delta > 0, ratio, 1.0) / (1.0 + ratio)
        values *= tl.where(lse == float("inf"), 0.0, weight)
    tl.store(Output + base, values)


@triton.jit
def _accumulate_sparse_int8_pv(
    KVBase, Valid, PHigh, PLow, Rescale, PScale, Accumulator, OFFSET: tl.constexpr
):
    dims = OFFSET + tl.arange(0, 128)
    value = tl.load(KVBase + dims[None, :], Valid[:, None], 0)
    high = tl.dot(tl.trans(value), tl.trans(PHigh), out_dtype=tl.int32).to(tl.float32)
    low = tl.dot(tl.trans(value), tl.trans(PLow), out_dtype=tl.int32).to(tl.float32)
    return (
        Accumulator * Rescale[None, :] + (high + low * (1.0 / 127.0)) * PScale[None, :]
    )


@libentry()
@triton.jit
def sparse_int8_mla_fallback_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    SelScales,
    Table,
    Lengths,
    Partial,
    Stats,
    Output,
    LSE,
    TABLE_STRIDE: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    CAP: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    BH: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    RAW_INDICES: tl.constexpr,
):
    head_tile, batch, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    heads = head_tile * BH + tl.arange(0, BH)
    head_mask = heads < H
    q_row = batch.to(tl.int64) * H + heads
    content_dims = tl.arange(0, 64)
    rope_dims = tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    q_base = Q + q_row[:, None] * 512
    if HAS_ROPE:
        qr = tl.load(
            QR + q_row[:, None] * 64 + rope_dims[None, :], head_mask[:, None], 0
        )
    qs = tl.load(QS + q_row, head_mask, 0.0)
    if RAW_INDICES:
        length = CAP
        valid_pages: tl.constexpr = CAP // 64
    else:
        length = tl.load(Lengths + batch)
        valid_pages = tl.cdiv(length, 64)
    maximum = tl.full((BH,), -float("inf"), tl.float32)
    denominator = tl.zeros((BH,), tl.float32)
    acc0 = tl.zeros((128, BH), tl.float32)
    acc1 = tl.zeros((128, BH), tl.float32)
    acc2 = tl.zeros((128, BH), tl.float32)
    acc3 = tl.zeros((128, BH), tl.float32)
    first_page = valid_pages * split // SPLITS
    end_page = valid_pages * (split + 1) // SPLITS
    for page_idx in range(first_page, end_page):
        if RAW_INDICES:
            tok = tl.load(
                Table + batch.to(tl.int64) * TABLE_STRIDE + page_idx * 64 + tokens
            )
            ks_raw = tl.load(
                SelScales + batch.to(tl.int64) * TABLE_STRIDE + page_idx * 64 + tokens
            )
            valid = ks_raw >= 0.0
            ks = tl.where(valid, ks_raw, 0.0)
            safe = tl.where(valid, tok, 0).to(tl.int64)
        else:
            valid = page_idx * 64 + tokens < length
            tok = tl.load(
                Table + batch.to(tl.int64) * TABLE_STRIDE + page_idx * 64 + tokens,
                mask=valid,
                other=0,
            )
            safe = tl.where(valid, tok, 0).to(tl.int64)
            ks = tl.load(KS + safe, mask=valid, other=0.0)
        kv_base = KV + safe[:, None] * 512
        content_raw = tl.zeros((64, BH), tl.int32)
        for chunk in tl.range(8, loop_unroll_factor=1, disable_licm=True):
            dims = chunk * 64 + content_dims
            q = tl.load(q_base + dims[None, :], head_mask[:, None], 0, volatile=True)
            key = tl.load(kv_base + dims[None, :], valid[:, None], 0)
            content_raw = tl.dot(key, tl.trans(q), content_raw, out_dtype=tl.int32)
        content_scores = tl.trans(content_raw).to(tl.float32)
        if HAS_ROPE:
            kr = tl.load(
                KR + safe[:, None] * 64 + rope_dims[None, :], valid[:, None], 0
            )
            rope_scores = tl.trans(tl.dot(kr, tl.trans(qr), out_dtype=tl.float32))
            score_f = content_scores + rope_scores
        else:
            score_f = content_scores
        scores = tl.where(
            valid[None, :],
            score_f * qs[:, None] * ks[None, :] * SCALE_LOG2,
            -float("inf"),
        )
        next_maximum = tl.maximum(maximum, tl.max(scores, 1))
        safe_maximum = tl.where(next_maximum == -float("inf"), 0.0, next_maximum)
        probabilities = tl.exp2(scores - safe_maximum[:, None])
        rescale = tl.exp2(maximum - safe_maximum)
        denominator = denominator * rescale + tl.sum(probabilities, 1)
        scaled = probabilities * ks[None, :]
        probability_scale = tl.maximum(tl.max(scaled, 1) / 127.0, 1.0e-30)
        scaled /= probability_scale[:, None]
        high = tl.floor(scaled + 0.5).to(tl.int8)
        low = tl.floor((scaled - high.to(tl.float32)) * 127.0 + 0.5).to(tl.int8)
        acc0 = _accumulate_sparse_int8_pv(
            kv_base, valid, high, low, rescale, probability_scale, acc0, 0
        )
        acc1 = _accumulate_sparse_int8_pv(
            kv_base, valid, high, low, rescale, probability_scale, acc1, 128
        )
        acc2 = _accumulate_sparse_int8_pv(
            kv_base, valid, high, low, rescale, probability_scale, acc2, 256
        )
        acc3 = _accumulate_sparse_int8_pv(
            kv_base, valid, high, low, rescale, probability_scale, acc3, 384
        )
        maximum = next_maximum
    out_dims = tl.arange(0, 128)
    if SPLITS == 1:
        inverse = 1.0 / tl.where(denominator > 0.0, denominator, 1.0)
        base = Output + q_row[None, :] * 512 + out_dims[:, None]
        tl.store(
            base,
            (acc0 * inverse[None, :]).to(Output.dtype.element_ty),
            head_mask[None, :],
        )
        tl.store(
            base + 128,
            (acc1 * inverse[None, :]).to(Output.dtype.element_ty),
            head_mask[None, :],
        )
        tl.store(
            base + 256,
            (acc2 * inverse[None, :]).to(Output.dtype.element_ty),
            head_mask[None, :],
        )
        tl.store(
            base + 384,
            (acc3 * inverse[None, :]).to(Output.dtype.element_ty),
            head_mask[None, :],
        )
        logsum = tl.where(
            denominator > 0.0,
            maximum * 0.6931471805599453 + tl.log(denominator),
            float("inf"),
        )
        tl.store(LSE + q_row, logsum, head_mask)
    else:
        base = (
            Partial
            + ((split.to(tl.int64) * B + batch) * H + heads[None, :]) * 512
            + out_dims[:, None]
        )
        tl.store(base, acc0, head_mask[None, :])
        tl.store(base + 128, acc1, head_mask[None, :])
        tl.store(base + 256, acc2, head_mask[None, :])
        tl.store(base + 384, acc3, head_mask[None, :])
        tl.store(
            Stats + (split.to(tl.int64) * 2 * B + batch) * H + heads,
            maximum,
            head_mask,
        )
        tl.store(
            Stats + ((split.to(tl.int64) * 2 + 1) * B + batch) * H + heads,
            denominator,
            head_mask,
        )


def _sparse_fused_splits(
    rows: int, heads: int, capacity: int, num_sms: int
) -> tuple[int, int]:
    """Return (head_tile, splits) for the 32 KB fused sparse TLE kernel."""
    bh = heads if heads <= 32 else 32
    head_tiles = heads // bh
    max_pages = max(1, capacity // 64)
    if capacity <= 128 and rows * head_tiles >= num_sms:
        return bh, 1
    if heads <= 32 and rows > 32:
        if rows > 256 or capacity < 256:
            return bh, 1
        return bh, max(1, min(4, max_pages))
    slots = 2 * num_sms
    splits = max(1, min(16, max_pages, slots // max(1, rows * head_tiles)))
    return bh, splits


def _sparse_staged_schedule(
    rows: int, heads: int, capacity: int, num_sms: int
) -> tuple[int, int, int, int, int]:
    """Return (score_splits, value_splits, vdim, fold_sc_splits, b_chunk)."""
    head_tiles = heads // 64
    max_pages = max(1, capacity // 64)
    if rows * head_tiles < num_sms and capacity >= 512:
        slots = 2 * num_sms
        sc_sp = max(1, min(32, max_pages, slots // (rows * head_tiles)))
        v_sp = max(
            1,
            min(
                16,
                max_pages,
                (
                    triton.cdiv(slots, rows * head_tiles * 2)
                    if rows * head_tiles * 2 > slots // 2
                    else slots // (rows * head_tiles * 2)
                ),
            ),
        )
        fold = sc_sp if (sc_sp > 1 and v_sp > 1) else 0
        return sc_sp, v_sp, 256, fold, rows

    vdim = 512 if capacity >= 4096 else 256
    per_row_bytes = (
        capacity * heads * 2 + max_pages * heads * 4 + heads * 8 + head_tiles * 4
    )
    max_chunk = max(1, _CHUNK_WORKSPACE_BYTES // max(1, per_row_bytes))
    if rows <= max_chunk:
        b_chunk = rows
    else:
        wave = max(1, num_sms // head_tiles)
        b_chunk = min(rows, max(wave, (max_chunk // wave) * wave))
    return 1, 1, vdim, 0, b_chunk


class _SparseFallbackRunner:
    """Pure-Triton fallback runner used when FlagTree#1834 CommonIR TLE is absent."""

    def __init__(
        self,
        tensors: SparseMLATensors,
        scale: float,
        capacity: int,
        uses_raw_indices: bool,
        selected_scales: Optional[torch.Tensor],
        output: torch.Tensor,
        lse: torch.Tensor,
    ):
        self.tensors = tensors
        self.scale = scale
        self.capacity = capacity
        self.uses_raw_indices = uses_raw_indices
        self.selected_scales = selected_scales
        self.output = output
        self.lse = lse
        self.rows = tensors.query_nope.shape[0]
        self.heads = tensors.query_nope.shape[2]
        self.has_rope = tensors.query_rope.shape[-1] > 0
        self.head_tile = 16
        num_sms = _get_num_sms(tensors.query_nope.device)
        max_pages = max(1, capacity // 64)
        base_ctas = self.rows * triton.cdiv(self.heads, self.head_tile)
        if base_ctas >= 2 * num_sms:
            self.splits = 1
        else:
            self.splits = min(
                16,
                triton.next_power_of_2(max_pages),
                triton.next_power_of_2(max(1, triton.cdiv(2 * num_sms, base_ctas))),
            )
        device = tensors.query_nope.device
        self.partial = (
            torch.empty(
                (self.splits, self.rows, self.heads, 512),
                dtype=torch.float32,
                device=device,
            )
            if self.splits > 1
            else None
        )
        self.stats = (
            torch.empty(
                (self.splits, 2, self.rows, self.heads),
                dtype=torch.float32,
                device=device,
            )
            if self.splits > 1
            else None
        )

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.tensors
        sparse_int8_mla_fallback_kernel[
            (triton.cdiv(self.heads, self.head_tile), self.rows, self.splits)
        ](
            t.query_nope,
            t.query_rope if self.has_rope else None,
            t.kv_nope,
            t.kv_rope if self.has_rope else None,
            t.query_scale,
            t.kv_scale,
            self.selected_scales,
            t.page_table,
            t.lengths,
            self.partial,
            self.stats,
            self.output,
            self.lse,
            self.capacity,
            self.rows,
            self.heads,
            self.capacity,
            self.splits,
            self.scale * _LOG2E,
            self.head_tile,
            self.has_rope,
            self.uses_raw_indices,
            num_warps=4,
            num_stages=2,
            scenario="mla",
        )
        if self.splits > 1:
            merge_int8_partials[(self.rows, self.heads)](
                self.partial,
                self.stats,
                self.output,
                self.lse,
                self.rows,
                self.heads,
                1,
                self.splits,
                NORMALIZED=False,
                num_warps=4,
            )
        return self.output, self.lse


class _TLEFusedSparseRunner:
    """Pure FlagTree#1834 TLE 32 KB auto-aliased fused sparse runner (BH=16/32)."""

    def __init__(
        self,
        tensors: SparseMLATensors,
        scale: float,
        capacity: int,
        uses_raw_indices: bool,
        selected_scales: Optional[torch.Tensor],
        head_tile: int,
        splits: int,
        output: torch.Tensor,
        lse: torch.Tensor,
    ):
        self.tensors = tensors
        self.scale = scale
        self.capacity = capacity
        self.uses_raw_indices = uses_raw_indices
        self.selected_scales = selected_scales
        self.head_tile = head_tile
        self.splits = splits
        self.output = output
        self.lse = lse
        self.rows = tensors.query_nope.shape[0]
        self.heads = tensors.query_nope.shape[2]
        self.has_rope = tensors.query_rope.shape[-1] > 0
        self.layouts = get_metax_tle_layouts()
        device = tensors.query_nope.device
        self.partial = (
            torch.empty(
                (splits, self.rows, self.heads, 512),
                dtype=torch.float32,
                device=device,
            )
            if splits > 1
            else None
        )
        self.stats = (
            torch.empty(
                (splits, 2, self.rows, self.heads),
                dtype=torch.float32,
                device=device,
            )
            if splits > 1
            else None
        )

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.tensors
        lay = self.layouts
        is_bh32 = self.head_tile == 32
        fused_tle_32kb_w4_kernel[
            (self.heads // self.head_tile, self.splits, self.rows)
        ](
            t.query_nope,
            t.query_rope if self.has_rope else None,
            t.kv_nope,
            t.kv_rope if self.has_rope else None,
            t.query_scale,
            t.kv_scale,
            self.selected_scales,
            t.page_table,
            t.lengths,
            None,
            self.output if self.splits == 1 else None,
            self.lse if self.splits == 1 else None,
            self.partial,
            self.stats,
            self.capacity,
            self.rows,
            self.heads,
            1,
            self.capacity,
            self.splits,
            self.scale * _LOG2E,
            self.head_tile,
            True,
            self.uses_raw_indices,
            self.has_rope,
            False,
            False,
            lay["qk_2x2"] if is_bh32 else lay["qk_4x1"],
            lay["pv_4x1"],
            lay["rope_2x2"] if is_bh32 else lay["rope_4x1"],
            lay["qt_128_2x2"] if is_bh32 else lay["qt_128_4x1"],
            lay["qrt_2x2"] if is_bh32 else lay["qrt_4x1"],
            lay["k_sh"],
            lay["r_sh"],
            lay["p_sh"],
            lay["v_lds_128_4x1"],
            num_warps=4,
            num_stages=1,
            scenario="mla",
        )
        if self.splits > 1:
            merge_tle_fused_1w_kernel[(self.rows, self.heads)](
                self.partial,
                self.stats,
                self.output,
                self.lse,
                self.rows,
                self.heads,
                1,
                self.splits,
                num_warps=1,
                num_stages=1,
            )
        return self.output, self.lse


class _TLEStagedSparseRunner:
    """Pure FlagTree#1834 TLE staged Scores+Values sparse runner (BH=64)."""

    def __init__(
        self,
        tensors: SparseMLATensors,
        scale: float,
        capacity: int,
        cache_tokens: int,
        uses_raw_indices: bool,
        selected_scales: Optional[torch.Tensor],
        score_splits: int,
        value_splits: int,
        vdim: int,
        fold_sc_splits: int,
        b_chunk: int,
        output: torch.Tensor,
        lse: torch.Tensor,
    ):
        self.tensors = tensors
        self.scale = scale
        self.capacity = capacity
        self.cache_tokens = cache_tokens
        self.uses_raw_indices = uses_raw_indices
        self.selected_scales = selected_scales
        self.score_splits = score_splits
        self.value_splits = value_splits
        self.vdim = vdim
        self.fold_sc_splits = fold_sc_splits
        self.b_chunk = b_chunk
        self.output = output
        self.lse = lse
        self.rows = tensors.query_nope.shape[0]
        self.heads = tensors.query_nope.shape[2]
        self.has_rope = tensors.query_rope.shape[-1] > 0
        self.head_tiles = self.heads // 64
        self.use_direct_exp = score_splits == 1
        self.layouts = get_metax_tle_layouts()
        max_pages = capacity // 64
        device = tensors.query_nope.device
        self.scores = torch.empty(
            (b_chunk, max_pages, self.heads, 64), dtype=torch.uint16, device=device
        )
        self.scores_u32 = self.scores.view(torch.uint32)
        self.page_exp = torch.empty(
            (b_chunk, max_pages, self.heads), dtype=torch.int32, device=device
        )
        self.split_stats = (
            torch.empty(
                (b_chunk, score_splits, 3, self.heads),
                dtype=torch.float32,
                device=device,
            )
            if score_splits > 1
            else None
        )
        self.global_exp = (
            None
            if fold_sc_splits > 0
            else torch.empty((b_chunk, self.heads), dtype=torch.int32, device=device)
        )
        self.output_scale = torch.empty(
            (b_chunk, self.heads), dtype=torch.float32, device=device
        )
        self.row_bad = (
            torch.zeros((b_chunk * self.head_tiles,), dtype=torch.int32, device=device)
            if self.use_direct_exp
            else None
        )
        self.partial = (
            torch.empty(
                (value_splits, b_chunk, self.heads, 512),
                dtype=torch.float32,
                device=device,
            )
            if value_splits > 1
            else None
        )

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.tensors
        lay = self.layouts
        use_v512 = self.vdim == 512
        qr_arg = t.query_rope if self.has_rope else None
        kr_arg = t.kv_rope if self.has_rope else None
        for b0 in range(0, self.rows, self.b_chunk):
            bc = min(self.b_chunk, self.rows - b0)
            scores_tle_kernel[(self.score_splits, self.head_tiles, bc)](
                t.query_nope,
                qr_arg,
                t.kv_nope,
                kr_arg,
                t.query_scale,
                t.kv_scale,
                self.selected_scales,
                t.page_table,
                t.lengths,
                None,
                self.scores,
                self.page_exp,
                self.split_stats,
                self.global_exp if self.score_splits == 1 else None,
                self.output_scale if self.score_splits == 1 else None,
                self.lse if self.score_splits == 1 else None,
                self.row_bad,
                b0,
                self.capacity,
                self.heads,
                1,
                self.capacity,
                self.score_splits,
                self.scale * _LOG2E,
                True,
                self.uses_raw_indices,
                self.has_rope,
                False,
                self.use_direct_exp,
                False,
                False,
                lay["qk_1x4"],
                lay["rope_1x4"],
                lay["qt_128_1x4"],
                lay["qrt_1x4"],
                lay["k_sh"],
                lay["r_sh"],
                lay["mma_1x4_lin"],
                num_warps=4,
                num_stages=1,
                scenario="mla",
            )
            if self.use_direct_exp:
                scores_tle_kernel[(1, self.head_tiles, bc)](
                    t.query_nope,
                    qr_arg,
                    t.kv_nope,
                    kr_arg,
                    t.query_scale,
                    t.kv_scale,
                    self.selected_scales,
                    t.page_table,
                    t.lengths,
                    None,
                    self.scores,
                    self.page_exp,
                    None,
                    self.global_exp,
                    self.output_scale,
                    self.lse,
                    self.row_bad,
                    b0,
                    self.capacity,
                    self.heads,
                    1,
                    self.capacity,
                    1,
                    self.scale * _LOG2E,
                    True,
                    self.uses_raw_indices,
                    self.has_rope,
                    False,
                    False,
                    True,
                    False,
                    lay["qk_1x4"],
                    lay["rope_1x4"],
                    lay["qt_128_1x4"],
                    lay["qrt_1x4"],
                    lay["k_sh"],
                    lay["r_sh"],
                    lay["mma_1x4_lin"],
                    num_warps=4,
                    num_stages=1,
                    scenario="mla",
                )
            elif self.score_splits > 1 and self.fold_sc_splits == 0:
                merge_tle_probs_kernel[(triton.cdiv(bc * self.heads, 64),)](
                    self.split_stats,
                    self.global_exp,
                    self.output_scale,
                    self.lse,
                    bc,
                    self.heads,
                    1,
                    self.score_splits,
                    num_warps=4,
                    num_stages=1,
                )
            values_tle_db_swar_kernel[
                (512 // self.vdim, self.head_tiles, bc * self.value_splits)
            ](
                t.kv_nope,
                t.page_table,
                t.lengths,
                None,
                self.scores_u32,
                self.page_exp,
                self.split_stats if self.fold_sc_splits > 0 else None,
                self.global_exp,
                self.output_scale,
                self.output if self.value_splits == 1 else None,
                self.lse if self.fold_sc_splits > 0 else None,
                self.partial,
                b0,
                bc,
                self.capacity,
                self.heads,
                1,
                self.capacity,
                self.cache_tokens,
                self.value_splits,
                self.vdim,
                True,
                self.uses_raw_indices,
                False,
                self.fold_sc_splits,
                lay["pv_8x1"] if use_v512 else lay["pv_4x1"],
                lay["k_sh"],
                lay["v_lds_512"] if use_v512 else lay["v_lds_256"],
                lay["p_sh"],
                lay["u32_w8"] if use_v512 else lay["u32_w4"],
                num_warps=8 if use_v512 else 4,
                num_stages=1,
                scenario="mla",
            )
            if self.value_splits > 1:
                merge_tle_v_1w_unperm_kernel[(bc, self.heads * (512 // self.vdim))](
                    self.partial,
                    self.output_scale,
                    self.output,
                    bc,
                    self.heads,
                    self.value_splits,
                    self.vdim,
                    num_warps=1,
                    num_stages=1,
                )
        return self.output, self.lse


class SparseMLAInt8PreparedHandle:
    """Reuse workspace; calls must be serialized on one stream. Indices may change."""

    def __init__(
        self,
        tensors: tuple[torch.Tensor, ...],
        lengths: Optional[torch.Tensor],
        sink: Optional[torch.Tensor],
        out: Optional[torch.Tensor],
        scale: float,
        tokens: int,
    ):
        q, qr, kv, kr, qs, ks, indices = tensors
        self.batch, self.queries, self.heads, _ = q.shape
        self.indices, self.lengths, self.sink = indices, lengths, sink
        self.capacity = max(64, triton.cdiv(indices.shape[-1], 64) * 64)
        rows = self.batch * self.queries
        self.rows = rows
        self.tokens = tokens
        self.empty_topk = indices.shape[-1] == 0
        self.uses_raw_indices = (
            indices.shape[-1] > 0
            and indices.shape[-1] % 64 == 0
            and lengths is None
            and self.tokens > 0
        )
        self.counts = torch.empty((rows,), dtype=torch.int32, device=q.device)
        if self.uses_raw_indices:
            self.table = indices.view(rows, self.capacity // 64, 64)
            if rows > 0 and self.heads > 0:
                with torch_device_fn.device(q.device):
                    initialize_sparse_lengths[(triton.cdiv(rows, LENGTH_BLOCK),)](
                        self.counts,
                        rows,
                        indices.shape[-1],
                        LENGTH_BLOCK,
                        num_warps=4,
                    )
        else:
            self.table = torch.empty(
                (rows, self.capacity // 64, 64), dtype=torch.int32, device=q.device
            )
        self.selected_scales = (
            torch.empty((rows, self.capacity), dtype=torch.float32, device=q.device)
            if (self.uses_raw_indices and rows > 0 and self.heads > 0)
            else None
        )
        self.native = None
        self.needs_epilogue = False
        if rows > 0 and self.heads > 0 and not self.empty_topk:
            direct_out = out is not None and sink is None and out.data_ptr() % 16 == 0
            self.needs_epilogue = sink is not None or (
                out is not None and not direct_out
            )
            native_dtype = torch.float32 if sink is not None else qr.dtype
            native_out = (
                out.view(rows, 1, self.heads, 512)
                if direct_out
                else torch.empty(
                    (rows, 1, self.heads, 512), dtype=native_dtype, device=q.device
                )
            )
            native_lse = torch.empty(
                (rows, self.heads, 1), dtype=torch.float32, device=q.device
            )
            native_tensors = SparseMLATensors(
                query_nope=q.view(rows, 1, self.heads, 512),
                query_rope=qr.view(rows, 1, self.heads, qr.shape[-1]),
                kv_nope=kv,
                kv_rope=kr,
                query_scale=qs.view(rows, 1, self.heads, 1),
                kv_scale=ks,
                page_table=self.table,
                lengths=self.counts,
            )
            num_sms = _get_num_sms(q.device)
            if not has_metax_commonir_tle():
                self.native = _SparseFallbackRunner(
                    native_tensors,
                    scale,
                    self.capacity,
                    self.uses_raw_indices,
                    self.selected_scales,
                    native_out,
                    native_lse,
                )
            elif self.heads <= 32 or (rows <= 32 and self.capacity <= 1024):
                bh, splits = _sparse_fused_splits(
                    rows, self.heads, self.capacity, num_sms
                )
                self.native = _TLEFusedSparseRunner(
                    native_tensors,
                    scale,
                    self.capacity,
                    self.uses_raw_indices,
                    self.selected_scales,
                    bh,
                    splits,
                    native_out,
                    native_lse,
                )
            else:
                sc_sp, v_sp, vdim, fold_sc, b_chunk = _sparse_staged_schedule(
                    rows, self.heads, self.capacity, num_sms
                )
                self.native = _TLEStagedSparseRunner(
                    native_tensors,
                    scale,
                    self.capacity,
                    self.tokens,
                    self.uses_raw_indices,
                    self.selected_scales,
                    sc_sp,
                    v_sp,
                    vdim,
                    fold_sc,
                    b_chunk,
                    native_out,
                    native_lse,
                )
            if out is not None:
                self.output = out
            elif sink is not None:
                self.output = torch.empty(q.shape, dtype=qr.dtype, device=q.device)
            else:
                self.output = native_out.view(self.batch, self.queries, self.heads, 512)
            self.lse = native_lse.view(self.batch, self.queries, self.heads).transpose(
                1, 2
            )
        else:
            self.output = (
                out
                if out is not None
                else torch.empty(
                    (self.batch, self.queries, self.heads, 512),
                    dtype=qr.dtype,
                    device=q.device,
                )
            )
            self.lse = torch.empty(
                (self.batch, self.heads, self.queries),
                dtype=torch.float32,
                device=q.device,
            )

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rows == 0 or self.heads == 0:
            return self.output, self.lse
        if self.empty_topk:
            self.output.zero_()
            self.lse.fill_(float("inf"))
            return self.output, self.lse
        with torch_device_fn.device(self.indices.device):
            if not self.uses_raw_indices:
                compact_block = min(
                    COMPACT_BLOCK, triton.next_power_of_2(self.capacity)
                )
                compact_sparse_indices[(self.rows,)](
                    self.indices,
                    self.lengths,
                    self.table,
                    self.counts,
                    self.indices.shape[-1],
                    self.capacity,
                    self.tokens,
                    self.lengths is not None,
                    compact_block,
                    num_warps=4,
                )
            if self.selected_scales is not None:
                count = self.indices.numel()
                # Prepared calls can receive updated indices and scale values.
                block = 128 if self.rows <= 32 else 512
                gather_sparse_scales[(triton.cdiv(count, block),)](
                    self.indices,
                    self.native.tensors.kv_scale,
                    self.selected_scales,
                    count,
                    self.tokens,
                    block,
                    num_warps=2 if block == 128 else 4,
                )
            native_output, _ = self.native()
            if self.needs_epilogue:
                sparse_output_epilogue[(self.rows, self.heads)](
                    native_output,
                    self.native.lse,
                    self.sink,
                    self.output,
                    self.heads,
                    self.sink is not None,
                    num_warps=4,
                )
        return self.output, self.lse


def prepare_flash_mla_sparse_fwd_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: Optional[torch.Tensor],
    q_scale: torch.Tensor,
    k_scale: Optional[torch.Tensor],
    indices: torch.Tensor,
    *,
    softmax_scale: Optional[float] = None,
    topk_length: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    cache_tokens: Optional[int] = None,
) -> tuple[SparseMLAInt8PreparedHandle, tuple[torch.Tensor, torch.Tensor]]:
    """Sparse INT8 MLA over physical page64 cache indices.

    RoPE is divided by the corresponding content scale.
    Negative/out-of-range indices are ignored; duplicates remain independent.
    Scales must be finite and positive. LSE excludes the optional attention sink.
    """
    if k_rope is None or k_scale is None:
        raise ValueError(
            "INT8 sparse FlashMLA requires explicit k_cache_rope and k_scale"
        )
    if q_nope.ndim != 4 or q_nope.shape[1] not in (1, 2) or q_nope.shape[-1] != 512:
        raise NotImplementedError("requires Q [batch, 1 or 2, heads, 512]")
    batch, queries, heads, _ = q_nope.shape
    if heads not in (0, 16, 32) and (heads < 64 or heads % 64 != 0):
        raise NotImplementedError("requires 16, 32, or a multiple of 64 query heads")
    if (
        k_nope.ndim not in (3, 4)
        or k_nope.shape[1] != 64
        or k_nope.shape[-1] != 512
        or (k_nope.ndim == 4 and k_nope.shape[2] != 1)
    ):
        raise NotImplementedError("requires KV [pages, 64, 512] or [pages, 64, 1, 512]")
    if q_nope.dtype != torch.int8 or k_nope.dtype != torch.int8:
        raise TypeError("Q and KV content must be INT8")
    if (
        q_rope.dtype not in (torch.bfloat16, torch.float16)
        or k_rope.dtype != q_rope.dtype
    ):
        raise TypeError("RoPE must have matching BF16 or FP16 dtype")
    if q_scale.dtype != torch.float32 or k_scale.dtype != torch.float32:
        raise TypeError("scales must be FP32")
    if (
        indices.ndim != 3
        or indices.shape[:2] != (batch, queries)
        or indices.shape[-1] > 65536
    ):
        raise ValueError("indices must have shape [batch, queries, topk <= 65536]")
    if indices.dtype != torch.int32:
        raise TypeError("indices must be INT32")
    if (
        q_rope.ndim != 4
        or q_rope.shape[-1] not in (0, 64)
        or q_rope.shape != (batch, queries, heads, q_rope.shape[-1])
        or k_rope.shape != (*k_nope.shape[:-1], q_rope.shape[-1])
        or q_scale.shape != (batch, queries, heads, 1)
        or k_scale.shape != (*k_nope.shape[:-1], 1)
    ):
        raise ValueError(
            "RoPE/scales must match content rows with trailing dimension 0 or 64 / 1"
        )
    tensors = (q_nope, q_rope, k_nope, k_rope, q_scale, k_scale, indices)
    optional = tuple(t for t in (topk_length, attn_sink, out) if t is not None)
    if q_nope.device.type != "cuda" or any(
        t.device != q_nope.device for t in tensors + optional
    ):
        raise ValueError("all inputs must share a MetaX device")
    if any(not t.is_contiguous() for t in tensors + optional):
        raise NotImplementedError("requires contiguous inputs and output")
    if any(t.numel() and t.data_ptr() % 16 for t in tensors[:6]):
        raise NotImplementedError("requires 16-byte aligned content, RoPE and scales")
    if topk_length is not None and queries == 1 and topk_length.shape == (batch,):
        topk_length = topk_length[:, None]
    if topk_length is not None and (
        topk_length.shape != (batch, queries) or topk_length.dtype != torch.int32
    ):
        raise ValueError("topk_length must be INT32 [batch, queries]")
    if attn_sink is not None and (
        attn_sink.shape != (heads,) or attn_sink.dtype != torch.float32
    ):
        raise ValueError("attn_sink must be FP32 [heads]")
    if out is not None and (
        out.shape != (batch, queries, heads, 512) or out.dtype != q_rope.dtype
    ):
        raise ValueError("out must match output shape and RoPE dtype")
    if (
        out is not None
        and out.numel()
        and any(
            out.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
            for tensor in tensors + optional[:-1]
        )
    ):
        raise ValueError("out must not alias an input")
    if softmax_scale is not None and (
        isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float))
    ):
        raise TypeError("softmax_scale must be a Python number")
    scale = (
        (512 + q_rope.shape[-1]) ** -0.5
        if softmax_scale is None
        else float(softmax_scale)
    )
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")
    if not is_supported_metax_device(device_index_of(q_nope)):
        raise NotImplementedError(
            "native sparse INT8 MLA requires MetaX compute capability 8.0"
        )
    max_tokens = k_nope.shape[0] * 64
    if cache_tokens is None:
        tokens = max_tokens
    else:
        if (
            isinstance(cache_tokens, bool)
            or not isinstance(cache_tokens, int)
            or cache_tokens < 0
            or cache_tokens > max_tokens
        ):
            raise ValueError(
                f"cache_tokens must be an integer in [0, {max_tokens}], got {cache_tokens!r}"
            )
        tokens = cache_tokens
    rows = batch * queries
    capacity = max(64, triton.cdiv(indices.shape[-1], 64) * 64)
    output_bytes = (
        (6 if out is None else 4)
        if attn_sink is not None
        else (2 if out is None else 0)
    )
    base_workspace = rows * (4 + capacity * 4 + heads * (512 * output_bytes + 4))
    if rows == 0 or heads == 0 or indices.shape[-1] == 0:
        fits = True
    else:
        num_sms = _get_num_sms(q_nope.device)
        if not has_metax_commonir_tle():
            base_ctas = rows * triton.cdiv(heads, 16)
            fb_splits = (
                1
                if base_ctas >= 2 * num_sms
                else min(
                    16,
                    triton.next_power_of_2(capacity // 64),
                    triton.next_power_of_2(max(1, triton.cdiv(2 * num_sms, base_ctas))),
                )
            )
            extra = fb_splits * rows * heads * (512 * 4 + 8) if fb_splits > 1 else 0
            fits = base_workspace + extra <= MAX_WORKSPACE_BYTES
        elif heads <= 32 or (rows <= 32 and capacity <= 1024):
            _, fused_splits = _sparse_fused_splits(rows, heads, capacity, num_sms)
            extra = (
                fused_splits * rows * heads * (512 * 4 + 8) if fused_splits > 1 else 0
            )
            fits = base_workspace + extra <= MAX_WORKSPACE_BYTES
        else:
            sc_sp, v_sp, _, fold_sc, b_chunk = _sparse_staged_schedule(
                rows, heads, capacity, num_sms
            )
            max_pages = capacity // 64
            staged = (
                b_chunk * capacity * heads * 2
                + b_chunk * max_pages * heads * 4
                + (b_chunk * sc_sp * 3 * heads * 4 if sc_sp > 1 else 0)
                + (b_chunk * heads * 4 if fold_sc == 0 else 0)
                + b_chunk * heads * 4
                + (v_sp * b_chunk * heads * 512 * 4 if v_sp > 1 else 0)
            )
            fits = base_workspace + staged <= MAX_WORKSPACE_BYTES
    if rows > MAX_SPARSE_ROWS or k_nope.shape[0] * 64 >= 2**31 or not fits:
        raise NotImplementedError(
            "native sparse workspace exceeds its indexing or 8 GiB budget"
        )
    handle = SparseMLAInt8PreparedHandle(
        tensors, topk_length, attn_sink, out, scale, tokens
    )
    return handle, handle()


def flash_mla_sparse_fwd_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: Optional[torch.Tensor],
    q_scale: torch.Tensor,
    k_scale: Optional[torch.Tensor],
    indices: torch.Tensor,
    softmax_scale: Optional[float] = None,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    *,
    cache_tokens: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse MLA on MetaX with signed INT8 NoPE and FP16/BF16 RoPE."""
    _, output = prepare_flash_mla_sparse_fwd_w8a8(
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        indices,
        softmax_scale=softmax_scale,
        topk_length=topk_length,
        attn_sink=attn_sink,
        cache_tokens=cache_tokens,
    )
    return output
