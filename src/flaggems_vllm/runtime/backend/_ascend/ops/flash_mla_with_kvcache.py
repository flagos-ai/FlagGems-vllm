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

"""Ascend 910B implementation of ``flash_mla_with_kvcache``.

Serves V32 sparse FP8 decode (d_qk=576, 656-byte cache), MODEL1 sparse FP8
decode (d_qk=512, 584-byte page-oriented cache with optional dynamic topk_length
and extra KV cache), and paged dense BF16 decode (d_qk=576).

Sparse FP8 decode runs as explicit Mix-CV (``al.scope("cube")`` /
``al.scope("vector")``) using FlagTree TLE ``@dialect(name="cann")`` BF16 Cube
primitives (``cube_raw_ops.cpp``) and localized FP8->BF16 vector row
dequantizers (``mla_vec_raw_ops.cpp``), with closed-form uniform tile
partitioning across all 20 AIC cores and zero host-to-device scheduling copies.
"""

import logging
from collections import OrderedDict
from threading import RLock
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.flash_mla_with_kvcache import (
    FlashMLASchedMeta,
    prepare_call,
    validate_sparse_args,
)
from flaggems_vllm.runtime.backend._ascend.ops._flash_mla_kvcache_kernels import (
    _DEQUANT_ROWS_32,
    _SUB_HEADS,
    _alloc_dequant_scratch,
    _ascend_dense_decode_kernel,
    _ascend_mla_merge_kernel,
    _ascend_mla_merge_tiles_contig_kernel,
    _ascend_model1_fp8_kernel,
    _compute_sink_scale,
    _cube_load_q_v32,
    _cube_pv,
    _cube_qk_v32,
    _dequant_v32_tile_raw,
    _fold_tile_and_maybe_flush,
    _raw_dequant_model1_rows,
    _raw_dequant_v32_rows,
    _sync_cv,
    _sync_cv_mte2,
    _sync_vc,
    _tile_softmax_compute,
    _tile_softmax_store_weights,
    _uniform_part_range,
)
from flaggems_vllm.runtime.backend._ascend.ops.cube_raw_ops import (
    cube_nd2nz_bf16,
    ensure_cube_mix_mode,
)
from flaggems_vllm.runtime.backend._ascend.ops.flash_mla_with_kvcache_w8a8 import (
    ALIGN_I32,
    LAUNCH_OPTIONS,
    MAX_AIC_CORES,
    al,
    current_npu_stream,
    get_scratch_backing,
    has_sharedkv_fp8_ops,
    launch_fast_runner,
    lru_put,
    tle,
)

logger = logging.getLogger(__name__)
_MAX_SPLIT_TILES = 4096

_SCRATCH_LOCK = RLock()
_SCRATCH_VIEWS: OrderedDict[tuple[object, ...], tuple[torch.Tensor, tuple]] = (
    OrderedDict()
)
_MAX_SCRATCH_VIEWS = 64


def _round_up_i32(words: int) -> int:
    return ((words + ALIGN_I32 - 1) // ALIGN_I32) * ALIGN_I32


def _align_mask(tensors: tuple[torch.Tensor, ...]) -> int:
    mask = 0
    for idx, t in enumerate(tensors):
        if t.data_ptr() % 16 == 0:
            mask |= 1 << idx
    return mask


def _get_fp8_scratch(
    device: torch.device,
    dev_idx: int,
    stream: int,
    programs: int,
    tile_n: int,
    has_rope: bool,
    num_part_slots: int,
    split_bf16: bool = False,
):
    key = (dev_idx, stream, programs, tile_n, has_rope, num_part_slots, split_bf16)
    with _SCRATCH_LOCK:
        staged_nope_i32 = _round_up_i32((programs * 2 * tile_n * 512 + 1) // 2)
        staged_rope_i32 = (
            _round_up_i32((programs * 2 * tile_n * 64 + 1) // 2) if has_rope else 32
        )
        scores_i32 = _round_up_i32(programs * 2 * 64 * tile_n)
        weights_i32 = _round_up_i32((programs * 2 * 64 * tile_n + 1) // 2)
        if split_bf16:
            partial_pv_i32 = 32
            acc_i32 = 32
            part_out_i32 = (
                _round_up_i32((num_part_slots * 64 * 512 + 1) // 2)
                if num_part_slots > 0
                else 32
            )
        else:
            partial_pv_i32 = _round_up_i32(programs * 2 * 64 * 512)
            acc_i32 = _round_up_i32(programs * 64 * 512)
            part_out_i32 = (
                _round_up_i32(num_part_slots * 64 * 512) if num_part_slots > 0 else 32
            )
        part_lse_i32 = _round_up_i32(num_part_slots * 64) if num_part_slots > 0 else 32
        sizes = (
            staged_nope_i32,
            staged_rope_i32,
            scores_i32,
            weights_i32,
            partial_pv_i32,
            acc_i32,
            part_out_i32,
            part_lse_i32,
        )
        backing = get_scratch_backing(
            "mla_fp8_kvcache", device, dev_idx, stream, sum(sizes)
        )
        cached = _SCRATCH_VIEWS.get(key)
        if cached is not None and cached[0] is backing:
            _SCRATCH_VIEWS.move_to_end(key)
            return cached[1]
        (
            staged_nope,
            staged_rope,
            scores,
            weights,
            partial_pv,
            acc,
            part_out,
            part_lse,
        ) = backing[: sum(sizes)].split(sizes)
        views = (
            staged_nope.view(torch.bfloat16),
            staged_rope.view(torch.bfloat16),
            scores.view(torch.float32),
            weights.view(torch.bfloat16),
            partial_pv.view(torch.float32),
            acc.view(torch.float32),
            part_out.view(torch.bfloat16 if split_bf16 else torch.float32),
            part_lse.view(torch.float32),
        )
        lru_put(_SCRATCH_VIEWS, key, (backing, views), _MAX_SCRATCH_VIEWS)
        return views


# ============================================================================
# Kernel 1: V32 Sparse FP8 Decode (d_qk=576, 656 bytes/token)
# ============================================================================


@triton.jit
def _v32_vec_split_loop(
    KV_i8,
    Indices,
    Sinks,
    StagedNoPE,
    StagedRoPE,
    Scores,
    Weights,
    PartLse,
    Lse,
    scratch,
    sm_scale,
    lse_s0,
    lse_s1,
    lse_s2,
    SQ,
    topk,
    page_size,
    page_stride,
    total_tokens,
    tiles_per_q,
    pid,
    sub,
    g_start,
    steps,
    head_base,
    H_GROUPS: tl.constexpr,
    TILE_N: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IS_SINGLE_TILE: tl.constexpr,
    DEQUANT_ROWS: tl.constexpr,
):
    head = head_base + tl.arange(0, _SUB_HEADS)
    inner = tl.arange(0, TILE_N)
    for step in range(steps):
        bank = step & 1
        cur_g = g_start + step
        cur_q_grp = cur_g // tiles_per_q
        cur_tile = cur_g % tiles_per_q
        cur_req = cur_q_grp // H_GROUPS

        t_offs = cur_tile * TILE_N + inner
        in_b = t_offs < topk
        ids = tl.load(
            Indices + cur_req.to(tl.int64) * topk + t_offs,
            mask=in_b,
            other=-1,
        )
        tok_valid = in_b & (ids >= 0) & (ids < total_tokens)

        _sync_cv(bank, 2, True)
        bank_base = (pid * 2 + bank).to(tl.int64) * (64 * TILE_N)
        prob, tile_lse = _tile_softmax_compute(
            Scores, bank_base, head_base, tok_valid, sm_scale, TILE_N
        )
        if IS_SINGLE_TILE:
            hg = cur_q_grp % H_GROUPS
            i_b = cur_req // SQ
            i_sq = cur_req % SQ
            scale_v = _compute_sink_scale(Sinks, hg, head, tile_lse, HAS_SINK)
            prob = prob * scale_v[:, None]
            lse_out = tl.where(tile_lse == -float("inf"), float("inf"), tile_lse)
            tl.store(
                Lse
                + i_b.to(tl.int64) * lse_s0
                + (hg * 64 + head).to(tl.int64) * lse_s1
                + i_sq.to(tl.int64) * lse_s2,
                lse_out,
            )
        else:
            tl.store(PartLse + cur_g.to(tl.int64) * 64 + head, tile_lse)

        if step >= 2:
            _sync_cv_mte2(bank, 6, True)
        tl.store(
            Weights + bank_base + head[:, None] * TILE_N + inner[None, :],
            prob.to(tl.bfloat16),
        )
        _sync_vc(bank, 4, False)

        # Staged[bank] was already loaded into Cube L1 before cv(bank, 2).
        if step + 2 < steps:
            fg = g_start + step + 2
            _dequant_v32_tile_raw(
                KV_i8,
                Indices,
                (fg // tiles_per_q) // H_GROUPS,
                fg % tiles_per_q,
                pid * 2 + bank,
                sub,
                topk,
                page_size,
                page_stride,
                total_tokens,
                StagedNoPE,
                StagedRoPE,
                scratch,
                TILE_N,
                DEQUANT_ROWS,
            )
            _sync_vc(bank, 0, False)


@triton.jit
def _v32_vec_fold_loop(
    KV_i8,
    Indices,
    Sinks,
    StagedNoPE,
    StagedRoPE,
    Scores,
    Weights,
    PartialPV,
    Acc,
    PartOut,
    PartLse,
    Out,
    Lse,
    scratch,
    sm_scale,
    out_s0,
    out_s1,
    out_s2,
    lse_s0,
    lse_s1,
    lse_s2,
    SQ,
    topk,
    page_size,
    page_stride,
    total_tokens,
    tiles_per_q,
    total_tiles,
    programs,
    pid,
    sub,
    g_start,
    steps,
    head_base,
    H_GROUPS: tl.constexpr,
    TILE_N: tl.constexpr,
    HAS_SINK: tl.constexpr,
    DEQUANT_ROWS: tl.constexpr,
):
    inner = tl.arange(0, TILE_N)
    acc_base = pid.to(tl.int64) * 64 * 512
    run_lse = tl.full((_SUB_HEADS,), -float("inf"), tl.float32)
    prev_lse = tl.full((_SUB_HEADS,), -float("inf"), tl.float32)
    prev_g = g_start

    for step in range(steps):
        bank = step & 1
        nbank = 1 - bank
        cur_g = g_start + step
        cur_q_grp = cur_g // tiles_per_q
        cur_tile = cur_g % tiles_per_q
        cur_req = cur_q_grp // H_GROUPS

        t_offs = cur_tile * TILE_N + inner
        in_b = t_offs < topk
        ids = tl.load(
            Indices + cur_req.to(tl.int64) * topk + t_offs,
            mask=in_b,
            other=-1,
        )
        tok_valid = in_b & (ids >= 0) & (ids < total_tokens)

        _sync_cv(bank, 2, True)
        bank_base = (pid * 2 + bank).to(tl.int64) * (64 * TILE_N)
        cur_lse = _tile_softmax_store_weights(
            Scores, Weights, bank_base, head_base, tok_valid, sm_scale, TILE_N
        )
        _sync_vc(bank, 4, False)

        if step > 0:
            _sync_cv(nbank, 6, True)
            prev_q_grp = prev_g // tiles_per_q
            prev_tile = prev_g % tiles_per_q
            is_first = (prev_g == g_start) | (prev_tile == 0)
            is_last = (prev_tile + 1) == tiles_per_q
            pv_base = (pid * 2 + nbank).to(tl.int64) * (64 * 512)
            run_lse = _fold_tile_and_maybe_flush(
                PartialPV,
                Acc,
                PartOut,
                PartLse,
                Out,
                Lse,
                Sinks,
                pv_base,
                acc_base,
                head_base,
                prev_q_grp,
                pid,
                tiles_per_q,
                total_tiles,
                programs,
                H_GROUPS,
                SQ,
                out_s0,
                out_s1,
                out_s2,
                lse_s0,
                lse_s1,
                lse_s2,
                run_lse,
                prev_lse,
                is_first,
                is_last,
                HAS_SINK,
            )
            if step + 1 < steps:
                fg = g_start + step + 1
                _dequant_v32_tile_raw(
                    KV_i8,
                    Indices,
                    (fg // tiles_per_q) // H_GROUPS,
                    fg % tiles_per_q,
                    pid * 2 + nbank,
                    sub,
                    topk,
                    page_size,
                    page_stride,
                    total_tokens,
                    StagedNoPE,
                    StagedRoPE,
                    scratch,
                    TILE_N,
                    DEQUANT_ROWS,
                )
                _sync_vc(nbank, 0, False)

        prev_lse = cur_lse
        prev_g = cur_g

    last_bank = (steps - 1) & 1
    _sync_cv(last_bank, 6, True)
    prev_q_grp = prev_g // tiles_per_q
    prev_tile = prev_g % tiles_per_q
    is_first = (prev_g == g_start) | (prev_tile == 0)
    pv_base = (pid * 2 + last_bank).to(tl.int64) * (64 * 512)
    _fold_tile_and_maybe_flush(
        PartialPV,
        Acc,
        PartOut,
        PartLse,
        Out,
        Lse,
        Sinks,
        pv_base,
        acc_base,
        head_base,
        prev_q_grp,
        pid,
        tiles_per_q,
        total_tiles,
        programs,
        H_GROUPS,
        SQ,
        out_s0,
        out_s1,
        out_s2,
        lse_s0,
        lse_s1,
        lse_s2,
        run_lse,
        prev_lse,
        is_first,
        True,
        HAS_SINK,
    )


@triton.jit(
    do_not_specialize=[
        "out_s0",
        "out_s1",
        "out_s2",
        "lse_s0",
        "lse_s1",
        "lse_s2",
        "SQ",
        "topk",
        "page_size",
        "page_stride",
        "total_tokens",
        "tiles_per_q",
        "total_tiles",
        "programs",
    ]
)
def _ascend_v32_fp8_kernel(
    Q,
    KV_i8,
    Indices,
    Sinks,
    StagedNoPE,
    StagedRoPE,
    Scores,
    Weights,
    PartialPV,
    Acc,
    PartOut,
    PartLse,
    Out,
    Lse,
    sm_scale,
    out_s0,
    out_s1,
    out_s2,
    lse_s0,
    lse_s1,
    lse_s2,
    SQ,
    topk,
    page_size,
    page_stride,
    total_tokens,
    tiles_per_q,
    total_tiles,
    programs,
    H_GROUPS: tl.constexpr,
    TILE_N: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IS_SPLIT: tl.constexpr,
    IS_SINGLE_TILE: tl.constexpr,
    DEQUANT_ROWS: tl.constexpr,
    SCRATCH_COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    g_start, g_end = _uniform_part_range(pid, total_tiles, programs)
    steps = g_end - g_start

    with al.scope(core_mode="cube"):
        ensure_cube_mix_mode(Q, Scores)
        if steps > 0:
            q_l1: tl.constexpr = 0
            qr_l1: tl.constexpr = 65536
            kv_bytes: tl.constexpr = TILE_N * 512 * 2
            kr_bytes: tl.constexpr = TILE_N * 64 * 2
            kv_l1_0: tl.constexpr = 73728
            kr_l1_0: tl.constexpr = kv_l1_0 + kv_bytes
            kv_l1_1: tl.constexpr = kr_l1_0 + kr_bytes
            kr_l1_1: tl.constexpr = kv_l1_1 + kv_bytes
            p_l1: tl.constexpr = kr_l1_1 + kr_bytes
            cc_l0: tl.constexpr = 0
            tl.static_assert(p_l1 + 64 * TILE_N * 2 <= 512 * 1024)

            q_grp0 = g_start // tiles_per_q
            _cube_load_q_v32(Q, q_grp0, q_l1, qr_l1)
            last_q_grp = q_grp0

            slot0 = (pid * 2).to(tl.int64)
            _sync_vc(0, 0, True)
            cube_nd2nz_bf16(
                StagedNoPE + slot0 * (TILE_N * 512), kv_l1_0, TILE_N, 512, 512, TILE_N
            )
            cube_nd2nz_bf16(
                StagedRoPE + slot0 * (TILE_N * 64), kr_l1_0, TILE_N, 64, 64, TILE_N
            )
            _cube_qk_v32(
                q_l1,
                qr_l1,
                kv_l1_0,
                kr_l1_0,
                cc_l0,
                Scores + slot0 * (64 * TILE_N),
                TILE_N,
            )
            _sync_cv(0, 2, False)

            for step in range(steps):
                bank = step & 1
                nbank = 1 - bank
                if step + 1 < steps:
                    ng = g_start + step + 1
                    nq_grp = ng // tiles_per_q
                    if nq_grp != last_q_grp:
                        _cube_load_q_v32(Q, nq_grp, q_l1, qr_l1)
                        last_q_grp = nq_grp
                    _sync_vc(nbank, 0, True)
                    nslot = (pid * 2 + nbank).to(tl.int64)
                    nkv_off = tl.where(nbank == 0, kv_l1_0, kv_l1_1)
                    nkr_off = tl.where(nbank == 0, kr_l1_0, kr_l1_1)
                    cube_nd2nz_bf16(
                        StagedNoPE + nslot * (TILE_N * 512),
                        nkv_off,
                        TILE_N,
                        512,
                        512,
                        TILE_N,
                    )
                    cube_nd2nz_bf16(
                        StagedRoPE + nslot * (TILE_N * 64),
                        nkr_off,
                        TILE_N,
                        64,
                        64,
                        TILE_N,
                    )
                    _cube_qk_v32(
                        q_l1,
                        qr_l1,
                        nkv_off,
                        nkr_off,
                        cc_l0,
                        Scores + nslot * (64 * TILE_N),
                        TILE_N,
                    )
                    _sync_cv(nbank, 2, False)

                _sync_vc(bank, 4, True)
                cslot = (pid * 2 + bank).to(tl.int64)
                cube_nd2nz_bf16(
                    Weights + cslot * (64 * TILE_N), p_l1, 64, TILE_N, TILE_N, 64
                )
                ckv_off = tl.where(bank == 0, kv_l1_0, kv_l1_1)
                if IS_SPLIT:
                    if step + 2 < steps:
                        _sync_cv_mte2(bank, 6, False)
                    _cube_pv(
                        p_l1,
                        ckv_off,
                        cc_l0,
                        PartOut + (g_start + step).to(tl.int64) * (64 * 512),
                        TILE_N,
                        True,
                    )
                elif IS_SINGLE_TILE:
                    if step + 2 < steps:
                        _sync_cv_mte2(bank, 6, False)
                    cg = g_start + step
                    creq = cg // H_GROUPS
                    chg = cg % H_GROUPS
                    out_dst = (
                        Out
                        + (creq // SQ).to(tl.int64) * out_s0
                        + (creq % SQ).to(tl.int64) * out_s1
                        + (chg * 64).to(tl.int64) * out_s2
                    )
                    _cube_pv(p_l1, ckv_off, cc_l0, out_dst, TILE_N, True)
                else:
                    _cube_pv(
                        p_l1,
                        ckv_off,
                        cc_l0,
                        PartialPV + cslot * (64 * 512),
                        TILE_N,
                        False,
                    )
                    _sync_cv(bank, 6, False)

    with al.scope(core_mode="vector"):
        sub = tle.dsa.ascend.sub_vec_id()
        if steps > 0:
            scratch = _alloc_dequant_scratch(_DEQUANT_ROWS_32, SCRATCH_COLS)
            head_base = sub * _SUB_HEADS

            _dequant_v32_tile_raw(
                KV_i8,
                Indices,
                (g_start // tiles_per_q) // H_GROUPS,
                g_start % tiles_per_q,
                pid * 2,
                sub,
                topk,
                page_size,
                page_stride,
                total_tokens,
                StagedNoPE,
                StagedRoPE,
                scratch,
                TILE_N,
                DEQUANT_ROWS,
            )
            _sync_vc(0, 0, False)

            if steps > 1:
                g1 = g_start + 1
                _dequant_v32_tile_raw(
                    KV_i8,
                    Indices,
                    (g1 // tiles_per_q) // H_GROUPS,
                    g1 % tiles_per_q,
                    pid * 2 + 1,
                    sub,
                    topk,
                    page_size,
                    page_stride,
                    total_tokens,
                    StagedNoPE,
                    StagedRoPE,
                    scratch,
                    TILE_N,
                    DEQUANT_ROWS,
                )
                _sync_vc(1, 0, False)

            if IS_SPLIT or IS_SINGLE_TILE:
                _v32_vec_split_loop(
                    KV_i8,
                    Indices,
                    Sinks,
                    StagedNoPE,
                    StagedRoPE,
                    Scores,
                    Weights,
                    PartLse,
                    Lse,
                    scratch,
                    sm_scale,
                    lse_s0,
                    lse_s1,
                    lse_s2,
                    SQ,
                    topk,
                    page_size,
                    page_stride,
                    total_tokens,
                    tiles_per_q,
                    pid,
                    sub,
                    g_start,
                    steps,
                    head_base,
                    H_GROUPS,
                    TILE_N,
                    HAS_SINK,
                    IS_SINGLE_TILE,
                    DEQUANT_ROWS,
                )
            else:
                _v32_vec_fold_loop(
                    KV_i8,
                    Indices,
                    Sinks,
                    StagedNoPE,
                    StagedRoPE,
                    Scores,
                    Weights,
                    PartialPV,
                    Acc,
                    PartOut,
                    PartLse,
                    Out,
                    Lse,
                    scratch,
                    sm_scale,
                    out_s0,
                    out_s1,
                    out_s2,
                    lse_s0,
                    lse_s1,
                    lse_s2,
                    SQ,
                    topk,
                    page_size,
                    page_stride,
                    total_tokens,
                    tiles_per_q,
                    total_tiles,
                    programs,
                    pid,
                    sub,
                    g_start,
                    steps,
                    head_base,
                    H_GROUPS,
                    TILE_N,
                    HAS_SINK,
                    DEQUANT_ROWS,
                )


# ============================================================================
# Host Dispatchers & Public Entry
# ============================================================================


def _dispatch_v32_sparse(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    softmax_scale: float,
) -> None:
    batch, seq_q, h_q, _ = q.shape
    num_pages, page_size = k_cache.shape[0], k_cache.shape[1]
    topk = indices.shape[-1]
    h_groups = h_q // 64
    q_groups = batch * seq_q * h_groups

    q_c = q if q.is_contiguous() else q.contiguous()
    indices_c = indices if indices.is_contiguous() else indices.contiguous()
    kv_i8 = k_cache.view(torch.int8)
    sinks_t = attn_sink.contiguous() if attn_sink is not None else lse

    tile_n = 64 if topk == 64 else 128
    tiles_per_q = (topk + tile_n - 1) // tile_n
    total_tiles = q_groups * tiles_per_q
    programs = min(MAX_AIC_CORES, total_tiles)

    is_contig_sq1 = (seq_q == 1) and out.is_contiguous() and lse.is_contiguous()
    is_single_tile = (tiles_per_q == 1) and (out.stride(2) == 512)
    is_split = (
        (not is_single_tile)
        and (tiles_per_q > 1)
        and (total_tiles <= _MAX_SPLIT_TILES)
        and is_contig_sq1
    )
    has_part_merge = (
        (not is_split)
        and (not is_single_tile)
        and (tiles_per_q > 1)
        and ((q_groups % programs) != 0)
    )
    num_part_slots = (
        total_tiles if is_split else ((q_groups + programs) if has_part_merge else 0)
    )
    dequant_rows = 64 if tile_n == 128 else 32
    scratch_cols = 1216

    dev_idx = q.device.index if q.device.index is not None else 0
    stream = current_npu_stream(dev_idx)
    (
        staged_nope,
        staged_rope,
        scores,
        weights,
        partial_pv,
        acc,
        part_out,
        part_lse,
    ) = _get_fp8_scratch(
        q.device,
        dev_idx,
        stream,
        programs,
        tile_n,
        True,
        num_part_slots,
        split_bf16=is_split or is_single_tile,
    )

    has_sink = attn_sink is not None
    tensors = (
        q_c,
        kv_i8,
        indices_c,
        sinks_t,
        staged_nope,
        staged_rope,
        scores,
        weights,
        partial_pv,
        acc,
        part_out,
        part_lse,
        out,
        lse,
    )
    scalars = (
        float(softmax_scale),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        seq_q,
        topk,
        page_size,
        k_cache.stride(0),
        num_pages * page_size,
        tiles_per_q,
        total_tiles,
        programs,
        h_groups,
        tile_n,
        has_sink,
        is_split,
        is_single_tile,
        dequant_rows,
        scratch_cols,
    )
    ckey = (
        h_groups,
        tile_n,
        has_sink,
        is_split,
        is_single_tile,
        dequant_rows,
        scratch_cols,
    )
    launch_fast_runner(
        _ascend_v32_fp8_kernel,
        programs,
        dev_idx,
        stream,
        _align_mask(tensors),
        tensors,
        scalars,
        ckey,
        LAUNCH_OPTIONS,
    )

    if is_split:
        max_tiles = triton.next_power_of_2(max(2, tiles_per_q))
        merge_heads = 4 if q_groups <= 4 else (8 if q_groups <= 24 else 16)
        total_tasks = q_groups * (64 // merge_heads)
        m_progs = min(MAX_AIC_CORES * 2, total_tasks)
        m_tensors = (part_out, part_lse, sinks_t, out, lse)
        m_scalars = (
            tiles_per_q,
            total_tasks,
            m_progs,
            h_groups,
            merge_heads,
            max_tiles,
            has_sink,
        )
        m_ckey = (h_groups, merge_heads, max_tiles, has_sink)
        m_opts = {
            "enable_auto_bind_sub_block": False,
            "disable_auto_cv_work_space_manage": True,
            "multibuffer": True,
        }
        launch_fast_runner(
            _ascend_mla_merge_tiles_contig_kernel,
            m_progs,
            dev_idx,
            stream,
            _align_mask(m_tensors),
            m_tensors,
            m_scalars,
            m_ckey,
            m_opts,
        )
    elif has_part_merge:
        merge_heads = 16 if q_groups <= 16 else 32
        _ascend_mla_merge_kernel[(q_groups, 64 // merge_heads)](
            part_out,
            part_lse,
            sinks_t,
            out,
            lse,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            seq_q,
            tiles_per_q,
            total_tiles,
            programs,
            H_GROUPS=h_groups,
            MERGE_HEADS=merge_heads,
            HAS_SINK=has_sink,
            enable_auto_bind_sub_block=False,
            disable_auto_cv_work_space_manage=True,
            multibuffer=merge_heads <= 16,
        )


def _dispatch_model1_sparse(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
    extra_k_cache: Optional[torch.Tensor],
    extra_indices: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
    softmax_scale: float,
) -> None:
    batch, seq_q, h_q, _ = q.shape
    num_pages, page_size = k_cache.shape[0], k_cache.shape[1]
    topk = indices.shape[-1]
    has_extra = extra_k_cache is not None
    extra_topk = extra_indices.shape[-1] if has_extra else 0
    extra_num_pages = extra_k_cache.shape[0] if has_extra else 0
    extra_page_size = extra_k_cache.shape[1] if has_extra else 1
    extra_page_stride = extra_k_cache.stride(0) if has_extra else k_cache.stride(0)

    h_groups = h_q // 64
    q_groups = batch * seq_q * h_groups

    q_c = q if q.is_contiguous() else q.contiguous()
    indices_c = indices if indices.is_contiguous() else indices.contiguous()
    extra_indices_c = (
        (extra_indices if extra_indices.is_contiguous() else extra_indices.contiguous())
        if has_extra
        else indices_c
    )
    kv_i8 = k_cache.view(torch.int8)
    extra_kv_i8 = extra_k_cache.view(torch.int8) if has_extra else kv_i8
    sinks_t = attn_sink.contiguous() if attn_sink is not None else lse
    topk_len_t = topk_length if topk_length is not None else indices_c
    extra_topk_len_t = (
        extra_topk_length
        if (has_extra and extra_topk_length is not None)
        else topk_len_t
    )

    tile_n = 64 if (topk == 64 or (has_extra and extra_topk == 64)) else 128
    main_tiles = (topk + tile_n - 1) // tile_n
    extra_tiles = ((extra_topk + tile_n - 1) // tile_n) if has_extra else 0
    tiles_per_q = main_tiles + extra_tiles
    total_tiles = q_groups * tiles_per_q
    programs = min(MAX_AIC_CORES, total_tiles)
    has_split = (tiles_per_q > 1) and ((q_groups % programs) != 0)
    num_part_slots = (q_groups + programs) if has_split else 0

    dev_idx = q.device.index if q.device.index is not None else 0
    stream = current_npu_stream(dev_idx)
    (
        staged,
        _,
        scores,
        weights,
        partial_pv,
        acc,
        part_out,
        part_lse,
    ) = _get_fp8_scratch(
        q.device, dev_idx, stream, programs, tile_n, False, num_part_slots
    )

    _ascend_model1_fp8_kernel[(programs,)](
        q_c,
        kv_i8,
        indices_c,
        topk_len_t,
        extra_kv_i8,
        extra_indices_c,
        extra_topk_len_t,
        sinks_t,
        staged,
        scores,
        weights,
        partial_pv,
        acc,
        part_out,
        part_lse,
        out,
        lse,
        float(softmax_scale),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        seq_q,
        topk,
        extra_topk,
        page_size,
        k_cache.stride(0),
        num_pages * page_size,
        extra_page_size,
        extra_page_stride,
        extra_num_pages * extra_page_size,
        main_tiles,
        tiles_per_q,
        total_tiles,
        programs,
        H_GROUPS=h_groups,
        TILE_N=tile_n,
        HAS_SINK=attn_sink is not None,
        HAS_TOPK_LEN=topk_length is not None,
        HAS_EXTRA=has_extra,
        HAS_EXTRA_TOPK_LEN=has_extra and extra_topk_length is not None,
        **LAUNCH_OPTIONS,
    )

    if has_split:
        merge_heads = 16 if q_groups <= 16 else 32
        _ascend_mla_merge_kernel[(q_groups, 64 // merge_heads)](
            part_out,
            part_lse,
            sinks_t,
            out,
            lse,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            seq_q,
            tiles_per_q,
            total_tiles,
            programs,
            H_GROUPS=h_groups,
            MERGE_HEADS=merge_heads,
            HAS_SINK=attn_sink is not None,
            enable_auto_bind_sub_block=False,
            disable_auto_cv_work_space_manage=True,
            multibuffer=merge_heads <= 16,
        )


def _dispatch_dense(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: float,
) -> None:
    batch, seq_q, h_q, d_qk = q.shape
    page_size = k_cache.shape[1]
    d_v = out.shape[-1]
    kv_flat = k_cache.view(-1, d_qk).contiguous()
    bt_c = block_table.contiguous()
    seq_c = cache_seqlens.contiguous()
    block_h = 16
    block_n = 64
    grid = (triton.cdiv(h_q, block_h), batch * seq_q)
    _ascend_dense_decode_kernel[grid](
        q,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        kv_flat,
        kv_flat.stride(0),
        bt_c,
        bt_c.stride(0),
        seq_c,
        out,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse,
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        float(softmax_scale),
        seq_q,
        HQ=h_q,
        DQK=d_qk,
        DV=d_v,
        PAGE_SIZE=page_size,
        BLOCK_H=block_h,
        BLOCK_N=block_n,
    )


def is_available() -> bool:
    """Return True when Ascend TLE raw Cube/Vector ops are available."""
    return (
        has_sharedkv_fp8_ops()
        and _raw_dequant_v32_rows is not None
        and _raw_dequant_model1_rows is not None
    )


def flash_mla_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    head_dim_v: int,
    tile_scheduler_metadata: FlashMLASchedMeta,
    num_splits: None = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    is_fp8_kvcache: bool = False,
    indices: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    scale_fmt: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ascend 910B implementation of ``flash_mla_with_kvcache``."""
    logger.debug("GEMS_ASCEND FLASH_MLA_WITH_KVCACHE")
    _ = scale_fmt
    sched_meta = tile_scheduler_metadata
    out, lse, softmax_scale, topk = prepare_call(
        q,
        k_cache,
        head_dim_v,
        sched_meta,
        num_splits,
        softmax_scale,
        causal,
        is_fp8_kvcache,
        indices,
        extra_k_cache,
        extra_indices_in_kvcache,
        out,
    )
    batch_size, seq_q, num_heads_q, head_dim_k = q.shape
    num_heads_k = k_cache.shape[2]

    if indices is not None:
        validate_sparse_args(
            q,
            k_cache,
            indices,
            attn_sink,
            topk_length,
            extra_k_cache,
            extra_indices_in_kvcache,
            extra_topk_length,
            head_dim_v,
            topk,
            causal,
            is_fp8_kvcache,
        )
        if batch_size == 0 or seq_q == 0:
            return out, lse
        if not is_available():
            raise RuntimeError(
                "Ascend sparse FP8 flash_mla_with_kvcache requires FlagTree TLE "
                "support with native Cube and vector dequant custom ops."
            )
        with torch.npu.device(q.device):
            if head_dim_k == 576:
                _dispatch_v32_sparse(
                    q,
                    k_cache,
                    indices,
                    out,
                    lse,
                    attn_sink,
                    softmax_scale,
                )
            else:
                _dispatch_model1_sparse(
                    q,
                    k_cache,
                    indices,
                    out,
                    lse,
                    attn_sink,
                    topk_length,
                    extra_k_cache,
                    extra_indices_in_kvcache,
                    extra_topk_length,
                    softmax_scale,
                )
        return out, lse

    assert (
        attn_sink is None
        and extra_k_cache is None
        and extra_indices_in_kvcache is None
        and topk_length is None
        and extra_topk_length is None
    ), (
        "indices, attn_sink, extra_k_cache, extra_indices_in_kvcache, "
        "topk_length and extra_topk_length must be None when dense "
        "attention is used."
    )
    assert block_table is not None and cache_seqlens is not None, (
        "block_table and cache_seqlens must be provided when dense attention "
        "is used."
    )
    assert num_heads_k == 1, "Only num_heads_k == 1 is supported for dense MLA"
    if seq_q > 1 and causal:
        raise NotImplementedError(
            "causal dense attention with seq_q > 1 is not implemented"
        )
    if batch_size == 0 or seq_q == 0:
        return out, lse
    with torch.npu.device(q.device):
        _dispatch_dense(
            q,
            k_cache,
            block_table,
            cache_seqlens,
            out,
            lse,
            softmax_scale,
        )
    return out, lse


flash_mla_with_kvcache.is_available = is_available
