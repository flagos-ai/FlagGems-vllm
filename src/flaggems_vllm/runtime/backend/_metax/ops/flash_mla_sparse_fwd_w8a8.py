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

from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.flash_mla import _get_num_sms
from flaggems_vllm.ops.flash_mla_sparse_fwd_w8a8 import (
    validate_sparse_int8_inputs as _validate_sparse_int8_common,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._metax.ops._flash_mla_int8_common import (
    LOG2E,
    MAX_WORKSPACE_BYTES,
    STAGED_CHUNK_WORKSPACE_BYTES,
    TLEStagedWorkspace,
    _capture_tle_launch,
    device_index_of,
    estimate_tle_staged_workspace_bytes,
    get_metax_tle_layouts,
    has_metax_commonir_tle,
    is_supported_metax_device,
    launch_tle_fused,
    make_split_workspace,
    merge_int8_partials,
    online_int8_mla_pv_step,
    replay_tle_launch_plan,
    store_int8_mla_epilogue,
)
from flaggems_vllm.runtime.backend._metax.ops._flash_mla_sparse_tle_kernels import (
    get_metax_sparse_tle_layouts,
    has_metax_sparse_direct_tle,
    sparse_bh32_1x_exact_tle_kernel,
    sparse_bh32_repair_tle_kernel,
    sparse_fused_bh64_d512_w1_direct_tle_kernel,
    sparse_fused_bh64_d576_direct_tle_kernel,
    sparse_fused_bh64_s256_direct_tle_kernel,
    sparse_merge_direct_bf16_tle_kernel,
)
from flaggems_vllm.utils import libentry

MAX_SPARSE_ROWS = 16384
LENGTH_BLOCK = 256
COMPACT_BLOCK = 1024


def _hook_is_empty(hook: object) -> bool:
    if hook is None:
        return True
    try:
        return len(hook.calls) == 0
    except AttributeError:
        return False


def _fast_launch_allowed() -> bool:
    """Return True when no Triton launch enter/exit hooks are active."""
    try:
        runtime = triton.knobs.runtime
        return _hook_is_empty(runtime.launch_enter_hook) and _hook_is_empty(
            runtime.launch_exit_hook
        )
    except AttributeError:
        return True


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
    ELEMENTS,
    TOKENS,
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
        heads,
        tl.zeros((BH,), tl.int32),
        head_mask,
        B,
        H,
        1,
        split,
        SPLITS,
    )


def _use_sparse_tle_direct_bh64(
    rows: int, heads: int, capacity: int, uses_raw_indices: bool
) -> bool:
    """Return True when the single-pass BH=64 direct+repair TLE kernel applies."""
    return (
        has_metax_sparse_direct_tle()
        and uses_raw_indices
        and heads == 64
        and rows > 0
        and capacity >= 64
    )


def _use_sparse_d512_w1(
    has_rope: bool, splits: int, capacity: int, cache_tokens: int
) -> bool:
    """Return True when D=512 W1 (v4i8 LDS, zero gather) beats s256+gather."""
    if has_rope:
        return False
    if splits == 1:
        return capacity >= 640 and cache_tokens <= 1_500_000
    pages = max(1, capacity // 64)
    return capacity >= 2048 and pages // splits >= 12 and cache_tokens <= 524_288


def _sparse_direct_tail_split(
    rows: int, capacity: int, num_sms: int, splits: int
) -> int:
    """Return split count (>1) for the partial tail wave when rows % num_sms is small."""
    pages = max(1, capacity // 64)
    if splits != 1 or rows <= num_sms or pages < 10:
        return 1
    full_waves = rows // num_sms
    tail = rows % num_sms
    if tail == 0:
        return 1
    if full_waves > 32 or (full_waves > 16 and tail > num_sms // 4):
        return 1
    if tail > num_sms // 2:
        return 1
    max_sp = min(pages // 4, num_sms // tail)
    if max_sp < 2:
        return 1
    min_pps = triton.cdiv(pages, max_sp)
    tail_splits = triton.cdiv(pages, min_pps)
    return tail_splits if tail_splits >= 2 else 1


def _sparse_direct_bh64_schedule(
    rows: int, capacity: int, cache_tokens: int, num_sms: int, has_rope: bool = False
) -> tuple[int, bool, int]:
    """Return (splits, use_sel, tail_splits) for the single-pass BH=64 direct runner."""
    pages = max(1, capacity // 64)
    if pages <= 2:
        # BH=32 direct+inline-repair handles rows<=32 in 1 launch (zero merge);
        # split-2 with N_PAGES_C=1 lifts SM utilization on 33..num_sms//2 batches.
        splits = 2 if (not has_rope and pages == 2 and 32 < rows <= num_sms // 2) else 1
    elif rows >= num_sms:
        splits = 1
    elif rows * 2 > num_sms:
        max_sp = min(pages, (2 * num_sms) // rows)
        min_pps = triton.cdiv(pages, max(1, max_sp))
        splits = triton.cdiv(pages, min_pps)
    else:
        max_sp = min(32, pages, num_sms // rows)
        min_pps = triton.cdiv(pages, max(1, max_sp))
        splits = triton.cdiv(pages, min_pps)
    tail_splits = _sparse_direct_tail_split(rows, capacity, num_sms, splits)
    if (has_rope and cache_tokens <= 524_288) or _use_sparse_d512_w1(
        has_rope, splits, capacity, cache_tokens
    ):
        # L2-resident KS eliminates gather_sparse_scales on D=576 and D=512 W1.
        use_sel = False
    else:
        use_sel = rows * capacity >= 200_000
    return splits, use_sel, tail_splits


def _use_sparse_tle_fused(rows: int, heads: int, capacity: int, has_rope: bool) -> bool:
    """Return True when the 32 KB fused TLE kernel beats staged Scores+Values."""
    if heads <= 32:
        return True
    if capacity <= 512 and rows <= 32:
        return True
    if not has_rope and rows <= 12 and capacity <= 1024:
        return True
    return not has_rope and rows <= 4


def _largest_divisor_in_range(n: int, lo: int, hi: int) -> int:
    for d in range(hi, lo - 1, -1):
        if n % d == 0:
            return d
    return hi


def _sparse_fused_splits(
    rows: int, heads: int, capacity: int, num_sms: int
) -> tuple[int, int]:
    """Return (head_tile, splits) for the 32 KB fused sparse TLE kernel."""
    if heads <= 32:
        bh = heads
    elif rows <= 4 and capacity <= 1024:
        bh = 16
    else:
        bh = 32
    head_tiles = heads // bh
    max_pages = max(1, capacity // 64)
    if capacity <= 128:
        return bh, 1
    if heads <= 32 and rows > 32:
        if rows > 256 or capacity < 256:
            return bh, 1
        return bh, max(1, min(4, max_pages))
    slots = 2 * num_sms
    page_cap = max(1, max_pages // 2) if max_pages >= 4 else max_pages
    max_sp = max(1, min(32, page_cap, slots // max(1, rows * head_tiles)))
    splits = _largest_divisor_in_range(max_pages, max(1, max_sp // 2), max_sp)
    return bh, splits


def _sparse_staged_schedule(
    rows: int, heads: int, capacity: int, has_rope: bool, num_sms: int
) -> tuple[int, int, int, int, bool, bool, int]:
    """Return (score_splits, value_splits, vdim, fold_sc_splits, use_direct_exp, use_sel, b_chunk)."""
    head_tiles = heads // 64
    max_pages = max(1, capacity // 64)
    sc_base = rows * head_tiles
    sc_slots = (4 if not has_rope else 3) * num_sms
    v_slots = 2 * num_sms

    if sc_base < num_sms and capacity >= 512:
        use_sel = rows > 64
        if sc_base <= 32:
            max_sc = max(1, min(32, max_pages, sc_slots // sc_base))
            sc_sp = _largest_divisor_in_range(
                max_pages, max(1, (max_sc * 3) // 4), max_sc
            )
        elif max_pages >= 16 and max_pages % 8 == 0:
            sc_sp = 8
        else:
            sc_sp = max(1, min(8, max_pages, sc_slots // sc_base))
        v_base = sc_base * 2
        if v_base <= v_slots // 2:
            v_sp = max(
                1,
                min(16, max(1, max_pages // 3), v_slots // v_base),
            )
        else:
            v_sp = 3 if max_pages >= 12 else 1
        fold = sc_sp if (sc_sp > 1 and v_sp > 1) else 0
        return sc_sp, v_sp, 256, fold, False, use_sel, rows

    sc_sp = 1
    if has_rope and sc_base <= 5 * num_sms and max_pages >= 16:
        eff1 = sc_base / (triton.cdiv(sc_base, sc_slots) * sc_slots)
        best_score = eff1 + 0.08
        for cand in (2, 3):
            eff_c = (cand * sc_base) / (
                triton.cdiv(cand * sc_base, sc_slots) * sc_slots
            )
            score_c = eff_c - 0.09 * (cand - 1)
            if score_c > best_score:
                best_score = score_c
                sc_sp = cand

    fold = 0
    use_direct_exp = sc_sp == 1 and capacity >= 2048 and rows > 512
    per_row_bytes = estimate_tle_staged_workspace_bytes(
        1, heads, capacity, sc_sp, 1, fold, use_direct_exp
    )
    max_chunk = max(1, STAGED_CHUNK_WORKSPACE_BYTES // max(1, per_row_bytes))
    if rows <= max_chunk:
        b_chunk = rows
    else:
        wave = max(1, num_sms // head_tiles)
        b_chunk = min(rows, max(wave, (max_chunk // wave) * wave))
    return sc_sp, 1, 256, fold, use_direct_exp, True, b_chunk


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
        self.partial, self.stats = make_split_workspace(
            self.splits, self.rows, self.heads, tensors.query_nope.device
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
            self.scale * LOG2E,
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


class _TLEDirectFusedSparseRunner:
    """Single-pass BH=64 pure-TLE direct-exp sparse runner with RowBad repair."""

    def __init__(
        self,
        tensors: SparseMLATensors,
        scale: float,
        capacity: int,
        cache_tokens: int,
        selected_scales: Optional[torch.Tensor],
        splits: int,
        tail_splits: int,
        output: torch.Tensor,
        lse: torch.Tensor,
    ):
        self.tensors = tensors
        self.scale = scale
        self.capacity = capacity
        self.cache_tokens = cache_tokens
        self.selected_scales = selected_scales
        self.splits = splits
        self.tail_splits = tail_splits
        self.output = output
        self.lse = lse
        self.rows = tensors.query_nope.shape[0]
        self.heads = tensors.query_nope.shape[2]
        self.has_rope = tensors.query_rope.shape[-1] > 0
        self.layouts = get_metax_sparse_tle_layouts()
        self.use_bh32_exact = (
            splits == 1 and not self.has_rope and self.rows <= 32 and capacity <= 128
        )
        self.use_d512_w1 = _use_sparse_d512_w1(
            self.has_rope, splits, capacity, cache_tokens
        )
        device = tensors.query_nope.device
        self._device_index = device_index_of(tensors.query_nope)
        self._num_sms = _get_num_sms(device)
        if splits == 1 and tail_splits > 1:
            self.full_rows = (self.rows // self._num_sms) * self._num_sms
            self.tail_rows = self.rows - self.full_rows
        else:
            self.full_rows = self.rows
            self.tail_rows = 0
        self.row_bad = (
            torch.zeros((self.full_rows,), dtype=torch.int32, device=device)
            if (splits == 1 and not self.use_bh32_exact)
            else None
        )
        if splits > 1:
            self.partial = torch.empty(
                (splits, self.rows, self.heads, 512),
                dtype=torch.bfloat16,
                device=device,
            )
            self.den = torch.empty(
                (splits, self.rows, self.heads), dtype=torch.float32, device=device
            )
        elif self.tail_rows > 0:
            self.partial = torch.empty(
                (tail_splits, self.tail_rows, self.heads, 512),
                dtype=torch.bfloat16,
                device=device,
            )
            self.den = torch.empty(
                (tail_splits, self.tail_rows, self.heads),
                dtype=torch.float32,
                device=device,
            )
        else:
            self.partial = None
            self.den = None
        self._fast_plan: Optional[list] = None

    def _capture_main_and_merge(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        q_scale: torch.Tensor,
        selected_scales: Optional[torch.Tensor],
        page_table: torch.Tensor,
        partial: Optional[torch.Tensor],
        den: Optional[torch.Tensor],
        output: Optional[torch.Tensor],
        lse: Optional[torch.Tensor],
        row_bad: Optional[torch.Tensor],
        rows: int,
        splits: int,
        n_pages: int,
        scale_log2: float,
        i32_addr: bool,
        use_w1: bool,
        plan: Optional[list],
    ) -> bool:
        t = self.tensors
        lay = self.layouts
        use_sel = selected_scales is not None
        is_split = splits > 1
        grid = (rows,) if not is_split else (splits, rows)
        launch_kwargs = {
            "num_warps": 8,
            "num_stages": 1,
            "pipeline": "cpasync",
            "scenario": "",
        }
        if use_w1:
            is_short_k = self.capacity < 2048
            smem_epi = is_split or (
                is_short_k and output is not None and output.element_size() == 2
            )
            hoist_tbl = (not is_split) and is_short_k
            mask_last = not is_split
            w1_args = (
                q_nope,
                t.kv_nope,
                q_scale,
                t.kv_scale,
                page_table,
                partial,
                den,
                output if not is_split else None,
                lse if not is_split else None,
                row_bad,
                n_pages,
                self.capacity,
                rows,
                self.cache_tokens,
                splits,
                scale_log2,
                self.heads,
                is_split,
                2048.0,
                i32_addr,
                5,
                smem_epi,
                hoist_tbl,
                mask_last,
                lay["qk_4x2"],
                lay["pv_8x1"],
                lay["k_sh"],
                lay["p_sh"],
                lay["v_lds_512"],
                lay["out_sh_256"],
            )
            ok = _capture_tle_launch(
                sparse_fused_bh64_d512_w1_direct_tle_kernel,
                grid,
                w1_args,
                launch_kwargs,
                plan,
            )
        elif not self.has_rope:
            accp_hide = self.capacity >= 2048
            smem_epi = is_split or (output is not None and output.element_size() == 2)
            n_pages_c = (
                n_pages // splits
                if (n_pages % splits == 0 and n_pages // splits in (1, 2))
                else 0
            )
            single_loop = (not is_split) and (n_pages_c == 0)
            iglp_mode = 5 if n_pages_c == 0 else -1
            direct_args = (
                q_nope,
                t.kv_nope,
                q_scale,
                t.kv_scale,
                selected_scales,
                page_table,
                partial,
                den,
                output if not is_split else None,
                lse if not is_split else None,
                row_bad,
                n_pages,
                self.capacity,
                rows,
                self.cache_tokens,
                splits,
                scale_log2,
                self.heads,
                is_split,
                2048.0,
                use_sel,
                i32_addr,
                accp_hide,
                smem_epi,
                n_pages_c,
                single_loop,
                iglp_mode,
                lay["qk_4x2"],
                lay["pv_8x1"],
                lay["k_sh_256"],
                lay["p_sh"],
                lay["v_lds_256_8x1"],
                lay["out_sh_256"],
            )
            ok = _capture_tle_launch(
                sparse_fused_bh64_s256_direct_tle_kernel,
                grid,
                direct_args,
                launch_kwargs,
                plan,
            )
        else:
            single_loop = not is_split
            iglp_mode = 3 if not is_split else -1
            direct_args = (
                q_nope,
                q_rope,
                t.kv_nope,
                t.kv_rope,
                q_scale,
                t.kv_scale,
                selected_scales,
                page_table,
                partial,
                den,
                output if not is_split else None,
                lse if not is_split else None,
                row_bad,
                n_pages,
                self.capacity,
                rows,
                self.cache_tokens,
                splits,
                scale_log2,
                self.heads,
                is_split,
                2048.0,
                use_sel,
                i32_addr,
                single_loop,
                iglp_mode,
                lay["qk_4x2"],
                lay["pv_8x1"],
                lay["rope_4x2"],
                lay["k_sh"],
                lay["r_sh"],
                lay["p_sh"],
                lay["v_lds_512"],
            )
            ok = _capture_tle_launch(
                sparse_fused_bh64_d576_direct_tle_kernel,
                grid,
                direct_args,
                launch_kwargs,
                plan,
            )
        if is_split:
            bh_m = 2 if rows <= 4 else (8 if rows >= 32 else 4)
            merge_args = (
                partial,
                den,
                q_nope,
                q_rope if self.has_rope else None,
                t.kv_nope,
                t.kv_rope if self.has_rope else None,
                q_scale,
                t.kv_scale,
                selected_scales,
                page_table,
                output,
                lse,
                rows,
                splits,
                self.capacity,
                n_pages,
                self.cache_tokens,
                scale_log2,
                self.heads,
                self.has_rope,
                use_sel,
                bh_m,
            )
            ok = (
                _capture_tle_launch(
                    sparse_merge_direct_bf16_tle_kernel,
                    (self.heads // bh_m, rows),
                    merge_args,
                    {"num_warps": 4, "num_stages": 1},
                    plan if ok else None,
                )
                and ok
            )
        return ok

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        allow_fast = _fast_launch_allowed()
        if allow_fast and self._fast_plan is not None:
            replay_tle_launch_plan(self._fast_plan, self._device_index)
            return self.output, self.lse
        t = self.tensors
        lay = self.layouts
        use_sel = self.selected_scales is not None
        scale_log2 = self.scale * LOG2E
        n_pages = self.capacity // 64
        max_split_elems = max(
            self.splits * self.rows, self.tail_splits * self.tail_rows
        )
        i32_addr = (
            t.kv_nope.numel() < 2**31
            and (not self.has_rope or t.kv_rope.numel() < 2**31)
            and t.query_nope.numel() < 2**31
            and (not self.has_rope or t.query_rope.numel() < 2**31)
            and self.cache_tokens * 512 < 2**31
            and self.rows * self.capacity < 2**31
            and max_split_elems * self.heads * 512 < 2**31
        )
        plan: Optional[list] = [] if allow_fast else None
        ok = allow_fast
        if self.use_bh32_exact:
            exact_args = (
                t.query_nope,
                t.kv_nope,
                t.query_scale,
                t.kv_scale,
                t.page_table,
                self.output,
                self.lse,
                n_pages,
                self.capacity,
                self.cache_tokens,
                scale_log2,
                self.heads,
                lay["qk_2x2"],
                lay["pv_4x1"],
                lay["qt_128_2x2"],
                lay["k_sh"],
                lay["p_sh"],
                lay["v_lds_128_4x1"],
            )
            ok = (
                _capture_tle_launch(
                    sparse_bh32_1x_exact_tle_kernel,
                    (self.heads // 32, self.rows),
                    exact_args,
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
            self._fast_plan = plan if ok and plan else None
            return self.output, self.lse
        if self.tail_rows > 0:
            fr = self.full_rows
            sel_full = (
                self.selected_scales[:fr] if self.selected_scales is not None else None
            )
            sel_tail = (
                self.selected_scales[fr:] if self.selected_scales is not None else None
            )
            ok = (
                self._capture_main_and_merge(
                    t.query_nope[:fr],
                    t.query_rope[:fr],
                    t.query_scale[:fr],
                    sel_full,
                    t.page_table[:fr],
                    None,
                    None,
                    self.output[:fr],
                    self.lse[:fr],
                    self.row_bad,
                    fr,
                    1,
                    n_pages,
                    scale_log2,
                    i32_addr,
                    self.use_d512_w1,
                    plan if ok else None,
                )
                and ok
            )
            tail_use_w1 = _use_sparse_d512_w1(
                self.has_rope, self.tail_splits, self.capacity, self.cache_tokens
            )
            ok = (
                self._capture_main_and_merge(
                    t.query_nope[fr:],
                    t.query_rope[fr:],
                    t.query_scale[fr:],
                    sel_tail,
                    t.page_table[fr:],
                    self.partial,
                    self.den,
                    self.output[fr:],
                    self.lse[fr:],
                    None,
                    self.tail_rows,
                    self.tail_splits,
                    n_pages,
                    scale_log2,
                    i32_addr,
                    tail_use_w1,
                    plan if ok else None,
                )
                and ok
            )
        else:
            ok = (
                self._capture_main_and_merge(
                    t.query_nope,
                    t.query_rope,
                    t.query_scale,
                    self.selected_scales,
                    t.page_table,
                    self.partial,
                    self.den,
                    self.output,
                    self.lse,
                    self.row_bad,
                    self.rows,
                    self.splits,
                    n_pages,
                    scale_log2,
                    i32_addr,
                    self.use_d512_w1,
                    plan if ok else None,
                )
                and ok
            )
        if self.splits == 1:
            fr = self.full_rows
            sel_rep = (
                self.selected_scales[:fr]
                if (self.tail_rows > 0 and self.selected_scales is not None)
                else self.selected_scales
            )
            repair_ctas = min(triton.cdiv(fr, 64), self._num_sms)
            repair_args = (
                t.query_nope[:fr] if self.tail_rows > 0 else t.query_nope,
                (
                    (t.query_rope[:fr] if self.tail_rows > 0 else t.query_rope)
                    if self.has_rope
                    else None
                ),
                t.kv_nope,
                t.kv_rope if self.has_rope else None,
                t.query_scale[:fr] if self.tail_rows > 0 else t.query_scale,
                t.kv_scale,
                sel_rep,
                t.page_table[:fr] if self.tail_rows > 0 else t.page_table,
                self.output[:fr] if self.tail_rows > 0 else self.output,
                self.lse[:fr] if self.tail_rows > 0 else self.lse,
                self.row_bad,
                fr,
                self.capacity,
                n_pages,
                self.cache_tokens,
                scale_log2,
                self.heads,
                self.has_rope,
                use_sel,
                lay["qk_2x2"],
                lay["pv_4x1"],
                lay["rope_2x2"],
                lay["qt_128_2x2"],
                lay["qrt_2x2"],
                lay["k_sh"],
                lay["r_sh"],
                lay["p_sh"],
                lay["v_lds_128_4x1"],
            )
            ok = (
                _capture_tle_launch(
                    sparse_bh32_repair_tle_kernel,
                    (repair_ctas,),
                    repair_args,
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
        self._fast_plan = plan if ok and plan else None
        return self.output, self.lse


class _TLEFusedSparseRunner:
    """Pure FlagTree#1834 TLE 32 KB auto-aliased fused sparse runner (BH=16/32)."""

    def __init__(
        self,
        tensors: SparseMLATensors,
        scale: float,
        capacity: int,
        cache_tokens: int,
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
        self.cache_tokens = cache_tokens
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
        self.partial, self.stats = make_split_workspace(
            splits, self.rows, self.heads, tensors.query_nope.device
        )
        self._device_index = device_index_of(tensors.query_nope)
        self._fast_plan: Optional[list] = None

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        allow_fast = _fast_launch_allowed()
        if allow_fast and self._fast_plan is not None:
            replay_tle_launch_plan(self._fast_plan, self._device_index)
            return self.output, self.lse
        t = self.tensors
        plan: Optional[list] = [] if allow_fast else None
        ok = launch_tle_fused(
            q=t.query_nope,
            qr=t.query_rope if self.has_rope else None,
            kv=t.kv_nope,
            kr=t.kv_rope if self.has_rope else None,
            qs=t.query_scale,
            ks=t.kv_scale,
            selected_scales=self.selected_scales,
            table=t.page_table,
            lengths=t.lengths,
            batch_order=None,
            output=self.output,
            lse=self.lse,
            partial=self.partial,
            stats=self.stats,
            table_stride=self.capacity,
            batch=self.rows,
            heads=self.heads,
            queries=1,
            capacity=self.capacity,
            splits=self.splits,
            scale=self.scale,
            head_tile=self.head_tile,
            is_sparse=True,
            uses_raw_indices=self.uses_raw_indices,
            has_rope=self.has_rope,
            causal=False,
            layouts=self.layouts,
            num_stages=1,
            pipeline="cpasync",
            cache_tokens=self.cache_tokens,
            scenario="",
            fast_plan=plan,
        )
        self._fast_plan = plan if ok and plan else None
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
        use_direct_exp: bool,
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
        self.output = output
        self.lse = lse
        self.rows = tensors.query_nope.shape[0]
        self.heads = tensors.query_nope.shape[2]
        self.has_rope = tensors.query_rope.shape[-1] > 0
        self.staged = TLEStagedWorkspace(
            b_chunk=b_chunk,
            merged_heads=self.heads,
            capacity=capacity,
            score_splits=score_splits,
            value_splits=value_splits,
            vdim=vdim,
            fold_sc_splits=fold_sc_splits,
            use_direct_exp=use_direct_exp,
            device=tensors.query_nope.device,
        )

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.tensors
        self.staged.launch(
            q=t.query_nope,
            qr=t.query_rope if self.has_rope else None,
            kv=t.kv_nope,
            kr=t.kv_rope if self.has_rope else None,
            qs=t.query_scale,
            ks=t.kv_scale,
            selected_scales=self.selected_scales,
            table=t.page_table,
            lengths=t.lengths,
            batch_order=None,
            output=self.output,
            lse=self.lse,
            total_batch=self.rows,
            table_stride=self.capacity,
            heads=self.heads,
            queries=1,
            cache_tokens=self.cache_tokens,
            scale=self.scale,
            is_sparse=True,
            uses_raw_indices=self.uses_raw_indices,
            has_rope=self.has_rope,
            causal=False,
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
        has_rope = qr.shape[-1] > 0
        has_tle = has_metax_commonir_tle()
        use_direct_bh64 = (
            rows > 0
            and self.heads > 0
            and not self.empty_topk
            and _use_sparse_tle_direct_bh64(
                rows, self.heads, self.capacity, self.uses_raw_indices
            )
        )
        direct_cfg = None
        use_fused = False
        staged_cfg = None
        if rows > 0 and self.heads > 0 and not self.empty_topk and has_tle:
            num_sms = _get_num_sms(q.device)
            if use_direct_bh64:
                direct_cfg = _sparse_direct_bh64_schedule(
                    rows, self.capacity, self.tokens, num_sms, has_rope
                )
            elif _use_sparse_tle_fused(rows, self.heads, self.capacity, has_rope):
                use_fused = True
            else:
                staged_cfg = _sparse_staged_schedule(
                    rows, self.heads, self.capacity, has_rope, num_sms
                )
        needs_sel = (
            self.uses_raw_indices
            and rows > 0
            and self.heads > 0
            and not self.empty_topk
            and (
                not has_tle
                or (direct_cfg is not None and direct_cfg[1])
                or (staged_cfg is not None and staged_cfg[5])
            )
        )
        self.selected_scales = (
            torch.empty((rows, self.capacity), dtype=torch.float32, device=q.device)
            if needs_sel
            else None
        )
        self.native = None
        self.needs_epilogue = False
        self._device_index = device_index_of(q)
        self._gather_plan: Optional[list] = None
        self._fast_direct_plan: Optional[list] = None
        self._fast_result: Optional[tuple[torch.Tensor, torch.Tensor]] = None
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
            if not has_tle:
                self.native = _SparseFallbackRunner(
                    native_tensors,
                    scale,
                    self.capacity,
                    self.uses_raw_indices,
                    self.selected_scales,
                    native_out,
                    native_lse,
                )
            elif use_direct_bh64:
                direct_splits, _, tail_splits = direct_cfg
                self.native = _TLEDirectFusedSparseRunner(
                    native_tensors,
                    scale,
                    self.capacity,
                    self.tokens,
                    self.selected_scales,
                    direct_splits,
                    tail_splits,
                    native_out,
                    native_lse,
                )
            elif use_fused:
                bh, splits = _sparse_fused_splits(
                    rows, self.heads, self.capacity, num_sms
                )
                self.native = _TLEFusedSparseRunner(
                    native_tensors,
                    scale,
                    self.capacity,
                    self.tokens,
                    self.uses_raw_indices,
                    self.selected_scales,
                    bh,
                    splits,
                    native_out,
                    native_lse,
                )
            else:
                sc_sp, v_sp, vdim, fold_sc, use_direct_exp, _, b_chunk = staged_cfg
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
                    use_direct_exp,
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
        if (
            self._fast_direct_plan is not None
            and _fast_launch_allowed()
            and torch_device_fn.current_device() == self._device_index
        ):
            replay_tle_launch_plan(self._fast_direct_plan, self._device_index)
            return self._fast_result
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
                allow_fast = _fast_launch_allowed()
                if allow_fast and self._gather_plan is not None:
                    replay_tle_launch_plan(self._gather_plan, self._device_index)
                else:
                    count = self.indices.numel()
                    # Prepared calls can receive updated indices and scale values.
                    block = 128 if self.rows <= 32 else 512
                    plan: Optional[list] = [] if allow_fast else None
                    ok = _capture_tle_launch(
                        gather_sparse_scales,
                        (triton.cdiv(count, block),),
                        (
                            self.indices,
                            self.native.tensors.kv_scale,
                            self.selected_scales,
                            count,
                            self.tokens,
                            block,
                        ),
                        {"num_warps": 2 if block == 128 else 4},
                        plan,
                    )
                    self._gather_plan = plan if ok and plan else None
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
            elif (
                self.uses_raw_indices
                and isinstance(self.native, _TLEDirectFusedSparseRunner)
                and self.native._fast_plan is not None
                and (self.selected_scales is None or self._gather_plan is not None)
            ):
                combined = []
                if self._gather_plan is not None:
                    combined.extend(self._gather_plan)
                combined.extend(self.native._fast_plan)
                self._fast_direct_plan = combined
                self._fast_result = (self.output, self.lse)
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
    batch, queries, heads, _, _, _, scale, tokens, topk_length = (
        _validate_sparse_int8_common(
            q_nope,
            q_rope,
            k_nope,
            k_rope,
            q_scale,
            k_scale,
            indices,
            softmax_scale=softmax_scale,
            attn_sink=attn_sink,
            topk_length=topk_length,
            out=out,
            cache_tokens=cache_tokens,
            device_label="MetaX",
            allow_4d_kv=True,
            max_queries=2,
            max_topk=65536,
            allow_zero_heads=True,
            allow_wide_heads=True,
            topk_length_2d=True,
            require_aligned16=True,
        )
    )
    tensors = (q_nope, q_rope, k_nope, k_rope, q_scale, k_scale, indices)
    if not is_supported_metax_device(device_index_of(q_nope)):
        raise NotImplementedError(
            "native sparse INT8 MLA requires MetaX compute capability 8.0"
        )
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
        elif _use_sparse_tle_direct_bh64(
            rows,
            heads,
            capacity,
            indices.shape[-1] > 0
            and indices.shape[-1] % 64 == 0
            and topk_length is None
            and tokens > 0,
        ):
            direct_splits, _, tail_splits = _sparse_direct_bh64_schedule(
                rows, capacity, tokens, num_sms, q_rope.shape[-1] > 0
            )
            tail_rows = (rows % num_sms) if tail_splits > 1 else 0
            split_rows = rows if direct_splits > 1 else tail_rows
            split_k = direct_splits if direct_splits > 1 else tail_splits
            extra = rows * 4 + (
                split_k * split_rows * heads * (512 * 2 + 4) if split_k > 1 else 0
            )
            fits = base_workspace + extra <= MAX_WORKSPACE_BYTES
        elif _use_sparse_tle_fused(rows, heads, capacity, q_rope.shape[-1] > 0):
            _, fused_splits = _sparse_fused_splits(rows, heads, capacity, num_sms)
            extra = (
                fused_splits * rows * heads * (512 * 4 + 8) if fused_splits > 1 else 0
            )
            fits = base_workspace + extra <= MAX_WORKSPACE_BYTES
        else:
            sc_sp, v_sp, _, fold_sc, use_direct_exp, _, b_chunk = (
                _sparse_staged_schedule(
                    rows, heads, capacity, q_rope.shape[-1] > 0, num_sms
                )
            )
            staged = estimate_tle_staged_workspace_bytes(
                b_chunk, heads, capacity, sc_sp, v_sp, fold_sc, use_direct_exp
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
