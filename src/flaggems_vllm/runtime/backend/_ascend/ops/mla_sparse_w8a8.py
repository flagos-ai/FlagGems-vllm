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

from collections import OrderedDict
from threading import RLock

import torch
import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
import triton.language.extra.cann.extension as al
from flagtree import _flagprism
from triton import knobs
from triton.runtime.driver import driver

from flaggems_vllm.runtime.backend._ascend.ops.attention import PIPE
from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8 import LAUNCH_OPTIONS
from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_window import (
    DEQ_BITS_FP16,
    DEQ_INV_SCALE_FP16,
    HAS_PAGED_INT8_OPS,
    TILE_PIPE_M,
    TILE_PIPE_MTE1,
    TILE_PIPE_MTE2,
    _quantize_s8_rint,
    _quantize_s8_rint_f16,
)

if HAS_PAGED_INT8_OPS:
    from triton.experimental.tle.language.dsa.ascend.custom_ops import (
        QUANT_MODE_DEQF16,
        QUANT_MODE_NO_QUANT,
    )

ALIGN_I32 = 32  # 128-byte alignment for interior scratch pointers.
FLAG_SLOT_WORDS = 16  # Two disjoint 32-byte PIPE_MTE3 lines per window step.
FLAG_SLOT_I32 = tl.constexpr(16)
FLAG_SUB_I32 = tl.constexpr(8)
# Minimum per-row softmax denominator to stay on the 1-digit FP16-exp fast path;
# sharper distributions (fewer than ~24 effective tokens) trigger exact FP32
# 2-digit p_hi + p_lo/127 refinement to stay within BF16 1e-2 accuracy.
FAST_L_SUM_THRESHOLD = tl.constexpr(24.0)

ScratchTuple = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]

_SCRATCH_LOCK = RLock()
_SCRATCH_BACKING: dict[tuple[int, int], torch.Tensor] = {}
_SCRATCH_VIEWS: OrderedDict[
    tuple[int, int, int, int, int, bool, int, int, int, int],
    tuple[torch.Tensor, ScratchTuple],
] = OrderedDict()
_MAX_SCRATCH_VIEWS = 64

_RUNNER_LOCK = RLock()
_COMPILED: OrderedDict[tuple[object, ...], object] = OrderedDict()
_RUNNERS: OrderedDict[tuple[object, ...], object] = OrderedDict()
_MAX_RUNNERS = 256


def _round_up_i32(words: int) -> int:
    return ((words + ALIGN_I32 - 1) // ALIGN_I32) * ALIGN_I32


def _scratch_sizes(
    cores: int,
    m: int,
    nchunks: int,
    has_rope: bool,
    splits: int,
    rows: int,
    heads: int,
    max_steps_per_core: int,
) -> tuple[int, ...]:
    g_tokens = nchunks * 128
    # 3 K_ws/KR_ws slots allow Vector to gather window g+2 while Cube runs QK(g+1)
    # and Vector runs Softmax(g), overlapping gather PIPE_MTE2 with softmax PIPE_V.
    k_ws_i32 = _round_up_i32((cores * 3 * g_tokens * 512 + 3) // 4)
    kr_ws_i32 = _round_up_i32((cores * 3 * g_tokens * 64 + 1) // 2) if has_rope else 32
    ks_ws_i32 = _round_up_i32(cores * 4 * g_tokens)
    c_i32 = _round_up_i32(cores * 2 * m * g_tokens)
    r_i32 = _round_up_i32(cores * 2 * m * g_tokens) if has_rope else 32
    p_i32 = _round_up_i32((cores * 2 * 2 * m * g_tokens + 3) // 4)
    pv_h_i32 = _round_up_i32((cores * 2 * 2 * m * 512 + 1) // 2)
    flags_i32 = _round_up_i32(cores * max(1, max_steps_per_core) * FLAG_SLOT_WORDS)
    if splits > 1:
        part_out_i32 = _round_up_i32((rows * splits * heads * 512 + 1) // 2)
        part_m_i32 = _round_up_i32(rows * splits * heads)
        part_l_i32 = _round_up_i32(rows * splits * heads)
    else:
        part_out_i32 = 32
        part_m_i32 = 32
        part_l_i32 = 32
    return (
        k_ws_i32,
        kr_ws_i32,
        ks_ws_i32,
        c_i32,
        r_i32,
        p_i32,
        pv_h_i32,
        flags_i32,
        part_out_i32,
        part_m_i32,
        part_l_i32,
    )


def _split_scratch_views(backing: torch.Tensor, sizes: tuple[int, ...]) -> ScratchTuple:
    used = sum(sizes)
    (
        k_ws,
        kr_ws,
        ks_ws,
        c_buf,
        r_buf,
        p_buf,
        pv_h,
        flags,
        part_out,
        part_m,
        part_l,
    ) = backing[:used].split(sizes)
    return (
        k_ws.view(torch.int8),
        kr_ws.view(torch.bfloat16),
        ks_ws.view(torch.float32),
        c_buf,
        r_buf.view(torch.float32),
        p_buf.view(torch.int8),
        pv_h.view(torch.float16),
        flags,
        part_out.view(torch.float16),
        part_m.view(torch.float32),
        part_l.view(torch.float32),
    )


def allocate_sparse_scratch(
    device: torch.device,
    cores: int,
    m: int,
    nchunks: int,
    has_rope: bool,
    splits: int,
    rows: int,
    heads: int,
    max_steps_per_core: int,
) -> ScratchTuple:
    """Allocate a fresh flat 128B-aligned workspace split into typed views.

    KS_ws uses 4 slots per core so neither AIV subcore overwrites a prior
    window's scales before its sibling finishes softmax. Flags uses one unique
    64-byte slot (two disjoint 32B PIPE_MTE3 lines) per (core, step) so AIC
    never re-reads a stale scalar D-cache line within a kernel invocation.
    """
    sizes = _scratch_sizes(
        cores, m, nchunks, has_rope, splits, rows, heads, max_steps_per_core
    )
    backing = torch.empty(sum(sizes), dtype=torch.int32, device=device)
    return _split_scratch_views(backing, sizes)


def get_sparse_scratch(
    device: torch.device,
    dev_idx: int,
    stream: int,
    cores: int,
    m: int,
    nchunks: int,
    has_rope: bool,
    splits: int,
    rows: int,
    heads: int,
    max_steps_per_core: int,
) -> ScratchTuple:
    """Return cached grow-only per-(device, stream) workspace views.

    Sequential launches on the same stream execute strictly in FIFO order, so
    reusing one grow-only buffer eliminates ~55 us of per-call split/view churn.
    """
    view_key = (
        dev_idx,
        stream,
        cores,
        m,
        nchunks,
        has_rope,
        splits,
        rows if splits > 1 else 0,
        heads,
        max_steps_per_core,
    )
    with _SCRATCH_LOCK:
        buf_key = (dev_idx, stream)
        backing = _SCRATCH_BACKING.get(buf_key)
        cached = _SCRATCH_VIEWS.get(view_key)
        if cached is not None and cached[0] is backing:
            _SCRATCH_VIEWS.move_to_end(view_key)
            return cached[1]
        sizes = _scratch_sizes(
            cores, m, nchunks, has_rope, splits, rows, heads, max_steps_per_core
        )
        needed = sum(sizes)
        if backing is None or backing.numel() < needed:
            backing = torch.empty(needed, dtype=torch.int32, device=device)
            _SCRATCH_BACKING[buf_key] = backing
        views = _split_scratch_views(backing, sizes)
        _SCRATCH_VIEWS[view_key] = (backing, views)
        if len(_SCRATCH_VIEWS) > _MAX_SCRATCH_VIEWS:
            _SCRATCH_VIEWS.popitem(last=False)
        return views


def launch_sparse(
    fn: triton.runtime.JITFunction,
    cores: int,
    dev_idx: int,
    stream: int,
    align_mask: int,
    tensors: tuple[torch.Tensor, ...],
    scalars: tuple[object, ...],
    constexpr_key: tuple[object, ...],
) -> None:
    """Fast runner cache lookup bypassing per-call 22-tensor introspection."""
    if (
        fn.pre_run_hooks
        or fn.debug
        or knobs.runtime.debug
        or _flagprism._registered_callbacks("apply_compile_options")
    ):
        fn[(cores,)](*tensors, *scalars, **LAUNCH_OPTIONS)
        return

    key = (fn, dev_idx, cores, align_mask, constexpr_key)
    runner = _RUNNERS.get(key)
    if runner is None:
        comp_key = (fn, dev_idx, align_mask, constexpr_key)
        with _RUNNER_LOCK:
            runner = _RUNNERS.get(key)
            if runner is None:
                compiled = _COMPILED.get(comp_key)
                if compiled is None:
                    compiled = fn[(cores,)](*tensors, *scalars, **LAUNCH_OPTIONS)
                    if compiled is not None:
                        _COMPILED[comp_key] = compiled
                        if len(_COMPILED) > _MAX_RUNNERS:
                            _COMPILED.popitem(last=False)
                        _RUNNERS[key] = compiled[(cores, 1, 1)]
                        if len(_RUNNERS) > _MAX_RUNNERS:
                            _RUNNERS.popitem(last=False)
                    return
                runner = compiled[(cores, 1, 1)]
                _RUNNERS[key] = runner
                if len(_RUNNERS) > _MAX_RUNNERS:
                    _RUNNERS.popitem(last=False)
    runner(*tensors, *scalars, stream=stream)


def current_npu_stream(dev_idx: int) -> int:
    return driver.active.get_current_stream(dev_idx)


@triton.jit(do_not_specialize=["TOTAL_ROWS", "GRID"])
def empty_sparse_kernel(Out, Lse, TOTAL_ROWS, GRID):
    pid = tl.program_id(0).to(tl.int64)
    stride = GRID.to(tl.int64)
    total = TOTAL_ROWS.to(tl.int64)
    cols = tl.arange(0, 512)
    zeros = tl.zeros((512,), dtype=tl.bfloat16)
    for row in range(pid, total, stride):
        tl.store(Out + row * 512 + cols, zeros)
        tl.store(Lse + row, float("inf"))


@triton.jit
def _sync_vc_g3(slot3, WAIT: tl.constexpr):
    # V->C gather-ready events use hardware flags 0, 1, 2 for the 3-slot K_ws ring.
    if WAIT:
        if slot3 == 0:
            al.sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        elif slot3 == 1:
            al.sync_block_wait("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        else:
            al.sync_block_wait("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
    elif slot3 == 0:
        al.sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
    elif slot3 == 1:
        al.sync_block_set("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
    else:
        al.sync_block_set("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)


@triton.jit
def _sync_vc_p(slot2, WAIT: tl.constexpr):
    # V->C softmax+flags-ready events use hardware flags 3, 4 (disjoint from 0..2 and 6).
    if WAIT:
        if slot2 == 0:
            al.sync_block_wait("vector", "cube", 3, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        else:
            al.sync_block_wait("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
    elif slot2 == 0:
        al.sync_block_set("vector", "cube", 3, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
    else:
        al.sync_block_set("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)


@triton.jit
def _sync_cv(slot2, base_id: tl.constexpr, WAIT: tl.constexpr):
    # C->V uses flags 0, 1 for QK-ready (base_id=0) and 2, 3 for PV-ready (base_id=2).
    if WAIT:
        if slot2 == 0:
            al.sync_block_wait("cube", "vector", base_id, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        else:
            al.sync_block_wait(
                "cube", "vector", base_id + 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2
            )
    elif slot2 == 0:
        al.sync_block_set("cube", "vector", base_id, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
    else:
        al.sync_block_set("cube", "vector", base_id + 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


@triton.jit
def _cube_load_q(Q, QR, q_l1, qr_l1, q_row, M: tl.constexpr, HAS_ROPE: tl.constexpr):
    qt = tle_raw.call(
        "ascend_data_copy_gm2l1_nd2nz",
        (Q + q_row * 512).to(tl.uint64),
        1,
        M,
        512,
        0,
        512,
        M,
        1,
        0,
        out=tle.dsa.to_tensor(q_l1, writable=True),
    )
    tle.dsa.to_buffer(qt, bind_buffer=q_l1)
    if HAS_ROPE:
        qrt = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (QR + q_row * 64).to(tl.uint64),
            1,
            M,
            64,
            0,
            64,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(qr_l1, writable=True),
        )
        tle.dsa.to_buffer(qrt, bind_buffer=qr_l1)


@triton.jit
def _cube_copy_k_ws_chunk(K_ws, k_l1, k_ws_base, ch: tl.constexpr):
    k_sub = tle.dsa.subview(k_l1, [ch, 0, 0, 0], [1, 16, 128, 32], [1, 1, 1, 1])
    kt = tle_raw.call(
        "ascend_data_copy_gm2l1_nd2nz",
        (K_ws + k_ws_base + ch * (128 * 512)).to(tl.uint64),
        1,
        128,
        512,
        0,
        512,
        128,
        1,
        0,
        out=tle.dsa.to_tensor(k_sub, writable=True),
    )
    tle.dsa.to_buffer(kt, bind_buffer=k_sub)


@triton.jit
def _cube_copy_kr_ws_chunk(KR_ws, kr_l1, kr_ws_base, ch: tl.constexpr):
    kr_sub = tle.dsa.subview(kr_l1, [ch, 0, 0, 0], [1, 4, 128, 16], [1, 1, 1, 1])
    krt = tle_raw.call(
        "ascend_data_copy_gm2l1_nd2nz",
        (KR_ws + kr_ws_base + ch * (128 * 64)).to(tl.uint64),
        1,
        128,
        64,
        0,
        64,
        128,
        1,
        0,
        out=tle.dsa.to_tensor(kr_sub, writable=True),
    )
    tle.dsa.to_buffer(krt, bind_buffer=kr_sub)


@triton.jit
def _cube_qk_window_n(
    q_l1,
    qr_l1,
    k_l1,
    K_ws,
    KR_ws,
    C,
    R,
    k_ws_base,
    kr_ws_base,
    c_base,
    M: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    ACTIVE: tl.constexpr,
):
    M_FRACTS: tl.constexpr = M // 16
    DB_L0C: tl.constexpr = (M <= 64) or (not HAS_ROPE)
    STEPS_PER_CH: tl.constexpr = 3 if HAS_ROPE else 2

    if HAS_ROPE:
        kr_l1 = tle.dsa.alloc([ACTIVE, 4, 128, 16], tl.bfloat16, tle.dsa.ascend.L1)

    if DB_L0C:
        c_l0_0 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)
        c_l0_1 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)
        if HAS_ROPE:
            r_l0_0 = tle.dsa.alloc([M, 128], tl.float32, tle.dsa.ascend.L0C)
            r_l0_1 = tle.dsa.alloc([M, 128], tl.float32, tle.dsa.ascend.L0C)
    else:
        c_l0 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)
        if HAS_ROPE:
            r_l0 = tle.dsa.alloc([M, 128], tl.float32, tle.dsa.ascend.L0C)

    _cube_copy_k_ws_chunk(K_ws, k_l1, k_ws_base, 0)
    if HAS_ROPE:
        _cube_copy_kr_ws_chunk(KR_ws, kr_l1, kr_ws_base, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    q_l1_r = tle.dsa.to_tensor(q_l1, writable=False)
    if HAS_ROPE:
        qr_l1_r = tle.dsa.to_tensor(qr_l1, writable=False)

    for ch in tl.static_range(0, ACTIVE):
        if ch + 1 < ACTIVE:
            _cube_copy_k_ws_chunk(K_ws, k_l1, k_ws_base, ch + 1)
            if HAS_ROPE:
                _cube_copy_kr_ws_chunk(KR_ws, kr_l1, kr_ws_base, ch + 1)
            tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, (ch + 1) & 1)

        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, ch & 1)
        k_l1_r = tle.dsa.to_tensor(k_l1, writable=False)

        for part in tl.static_range(0, 2):
            step = ch * STEPS_PER_CH + part
            l0_bank = step & 1
            l0_off = l0_bank * 32768
            if step >= 2:
                tle.dsa.tile_wait_flag(
                    TILE_PIPE_M, TILE_PIPE_MTE1, (ch * STEPS_PER_CH + part) & 1
                )

            for m_blk in tl.static_range(0, M_FRACTS):
                tle_raw.call(
                    "ascend_load_data_l12l0a",
                    l0_off + m_blk * 8 * 512,
                    q_l1_r,
                    (part * 8) * M_FRACTS + m_blk,
                    0,
                    M_FRACTS,
                    False,
                    8,
                    0,
                    0,
                )
            tle_raw.call(
                "ascend_load_data_l12l0b",
                l0_off,
                k_l1_r,
                ch * 128 + part * 64,
                0,
                1,
                False,
                64,
                0,
                0,
            )
            tle.dsa.tile_set_flag(
                TILE_PIPE_MTE1, TILE_PIPE_M, (ch * STEPS_PER_CH + part) & 1
            )
            tle.dsa.tile_wait_flag(
                TILE_PIPE_MTE1, TILE_PIPE_M, (ch * STEPS_PER_CH + part) & 1
            )

            if DB_L0C:
                if (ch & 1) == 0:
                    c_t = tle.dsa.to_tensor(c_l0_0, writable=True)
                else:
                    c_t = tle.dsa.to_tensor(c_l0_1, writable=True)
            else:
                c_t = tle.dsa.to_tensor(c_l0, writable=True)
            c_t = tle_raw.call(
                "ascend_mmad_s8",
                l0_off,
                l0_off,
                M,
                128,
                256,
                False,
                0,
                False,
                False,
                False,
                0,
                False,
                False,
                part == 0,
                out=c_t,
            )
            if DB_L0C:
                if (ch & 1) == 0:
                    tle.dsa.to_buffer(c_t, bind_buffer=c_l0_0)
                else:
                    tle.dsa.to_buffer(c_t, bind_buffer=c_l0_1)
            else:
                tle.dsa.to_buffer(c_t, bind_buffer=c_l0)
            tle.dsa.tile_set_flag(
                TILE_PIPE_M, TILE_PIPE_MTE1, (ch * STEPS_PER_CH + part) & 1
            )

        if DB_L0C:
            if (ch & 1) == 0:
                c_fix = tle.dsa.to_tensor(c_l0_0, writable=False)
            else:
                c_fix = tle.dsa.to_tensor(c_l0_1, writable=False)
        else:
            c_fix = tle.dsa.to_tensor(c_l0, writable=False)

        tle_raw.call(
            "ascend_fixpipe_l0c2gm",
            (C + c_base + ch * (M * 128)).to(tl.uint64),
            c_fix,
            128,
            M,
            M,
            128,
            QUANT_MODE_NO_QUANT,
            0,
            1,
            0,
            0,
            False,
            0,
            False,
        )

        if HAS_ROPE:
            kr_l1_r = tle.dsa.to_tensor(kr_l1, writable=False)
            r_step = ch * 3 + 2
            r_bank = r_step & 1
            r_off = r_bank * 32768
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, (ch * 3 + 2) & 1)

            for m_blk in tl.static_range(0, M_FRACTS):
                tle_raw.call(
                    "ascend_load_data_l12l0a",
                    r_off + m_blk * 4 * 512,
                    qr_l1_r,
                    m_blk,
                    0,
                    M_FRACTS,
                    False,
                    4,
                    0,
                    0,
                )
            tle_raw.call(
                "ascend_load_data_l12l0b",
                r_off,
                kr_l1_r,
                ch * 32,
                0,
                1,
                False,
                32,
                0,
                0,
            )
            tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (ch * 3 + 2) & 1)
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (ch * 3 + 2) & 1)

            if DB_L0C:
                if (ch & 1) == 0:
                    r_t = tle.dsa.to_tensor(r_l0_0, writable=True)
                else:
                    r_t = tle.dsa.to_tensor(r_l0_1, writable=True)
            else:
                r_t = tle.dsa.to_tensor(r_l0, writable=True)
            r_t = tle_raw.call(
                "ascend_mmad_bf16",
                r_off,
                r_off,
                M,
                128,
                64,
                False,
                0,
                False,
                False,
                False,
                0,
                False,
                False,
                True,
                out=r_t,
            )
            if DB_L0C:
                if (ch & 1) == 0:
                    tle.dsa.to_buffer(r_t, bind_buffer=r_l0_0)
                else:
                    tle.dsa.to_buffer(r_t, bind_buffer=r_l0_1)
            else:
                tle.dsa.to_buffer(r_t, bind_buffer=r_l0)
            tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, (ch * 3 + 2) & 1)

            if DB_L0C:
                if (ch & 1) == 0:
                    r_fix = tle.dsa.to_tensor(r_l0_0, writable=False)
                else:
                    r_fix = tle.dsa.to_tensor(r_l0_1, writable=False)
            else:
                r_fix = tle.dsa.to_tensor(r_l0, writable=False)
            tle_raw.call(
                "ascend_fixpipe_l0c2gm",
                (R + c_base + ch * (M * 128)).to(tl.uint64),
                r_fix,
                128,
                M,
                M,
                128,
                QUANT_MODE_NO_QUANT,
                0,
                1,
                0,
                0,
                False,
                0,
                False,
            )

    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)


@triton.jit
def _cube_qk_dispatch(
    q_l1,
    qr_l1,
    k_l1,
    K_ws,
    KR_ws,
    C,
    R,
    k_ws_base,
    kr_ws_base,
    c_base,
    active_chunks,
    M: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    NCHUNKS: tl.constexpr,
):
    if NCHUNKS == 1:
        _cube_qk_window_n(
            q_l1,
            qr_l1,
            k_l1,
            K_ws,
            KR_ws,
            C,
            R,
            k_ws_base,
            kr_ws_base,
            c_base,
            M,
            HAS_ROPE,
            1,
        )
    elif NCHUNKS == 2:
        if active_chunks == 2:
            _cube_qk_window_n(
                q_l1,
                qr_l1,
                k_l1,
                K_ws,
                KR_ws,
                C,
                R,
                k_ws_base,
                kr_ws_base,
                c_base,
                M,
                HAS_ROPE,
                2,
            )
        else:
            _cube_qk_window_n(
                q_l1,
                qr_l1,
                k_l1,
                K_ws,
                KR_ws,
                C,
                R,
                k_ws_base,
                kr_ws_base,
                c_base,
                M,
                HAS_ROPE,
                1,
            )
    else:
        if active_chunks == 3:
            _cube_qk_window_n(
                q_l1,
                qr_l1,
                k_l1,
                K_ws,
                KR_ws,
                C,
                R,
                k_ws_base,
                kr_ws_base,
                c_base,
                M,
                HAS_ROPE,
                3,
            )
        elif active_chunks == 2:
            _cube_qk_window_n(
                q_l1,
                qr_l1,
                k_l1,
                K_ws,
                KR_ws,
                C,
                R,
                k_ws_base,
                kr_ws_base,
                c_base,
                M,
                HAS_ROPE,
                2,
            )
        else:
            _cube_qk_window_n(
                q_l1,
                qr_l1,
                k_l1,
                K_ws,
                KR_ws,
                C,
                R,
                k_ws_base,
                kr_ws_base,
                c_base,
                M,
                HAS_ROPE,
                1,
            )


@triton.jit
def _cube_pv_single_n(
    p_gm_ptr,
    pv_gm_ptr,
    v_l1,
    M: tl.constexpr,
    ACTIVE: tl.constexpr,
):
    M_FRACTS: tl.constexpr = M // 16
    PV_N: tl.constexpr = 256 if M <= 64 else 128
    PV_NT: tl.constexpr = 512 // PV_N
    PV_B_REP: tl.constexpr = PV_N // 32
    PV_B_FRACTS: tl.constexpr = PV_N // 16

    p_l1 = tle.dsa.alloc([ACTIVE * 4, M, 32], tl.int8, tle.dsa.ascend.L1)
    c_l0_0 = tle.dsa.alloc([M, PV_N], tl.int32, tle.dsa.ascend.L0C)
    c_l0_1 = tle.dsa.alloc([M, PV_N], tl.int32, tle.dsa.ascend.L0C)

    for ch in tl.static_range(0, ACTIVE):
        p_sub = tle.dsa.subview(p_l1, [ch * 4, 0, 0], [4, M, 32], [1, 1, 1])
        p_t = tle_raw.call(
            "ascend_data_copy_gm2l1_nd2nz",
            (p_gm_ptr + ch * (M * 128)).to(tl.uint64),
            1,
            M,
            128,
            0,
            128,
            M,
            1,
            0,
            out=tle.dsa.to_tensor(p_sub, writable=True),
        )
        tle.dsa.to_buffer(p_t, bind_buffer=p_sub)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    p_l1_r = tle.dsa.to_tensor(p_l1, writable=False)
    v_l1_r = tle.dsa.to_tensor(v_l1, writable=False)

    for nt in tl.static_range(0, PV_NT):
        c_bank = nt & 1
        for kt in tl.static_range(0, ACTIVE):
            step_idx = nt * ACTIVE + kt
            l0_bank = step_idx & 1
            l0_off = l0_bank * 32768
            if step_idx >= 2:
                tle.dsa.tile_wait_flag(
                    TILE_PIPE_M, TILE_PIPE_MTE1, (nt * ACTIVE + kt) & 1
                )

            for m_blk in tl.static_range(0, M_FRACTS):
                tle_raw.call(
                    "ascend_load_data_l12l0a",
                    l0_off + m_blk * 4 * 512,
                    p_l1_r,
                    (kt * 4) * M_FRACTS + m_blk,
                    0,
                    M_FRACTS,
                    False,
                    4,
                    0,
                    0,
                )
            for kb in tl.static_range(0, 4):
                tle_raw.call(
                    "ascend_load_data_l12l0b_transpose",
                    l0_off + kb * PV_B_FRACTS * 512,
                    v_l1_r,
                    kt * 64 + (nt * PV_B_REP) * 4 + kb,
                    PV_B_REP,
                    4,
                    1,
                    0,
                    0,
                )

            tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (nt * ACTIVE + kt) & 1)
            tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, (nt * ACTIVE + kt) & 1)

            if c_bank == 0:
                c_t = tle.dsa.to_tensor(c_l0_0, writable=True)
            else:
                c_t = tle.dsa.to_tensor(c_l0_1, writable=True)
            c_t = tle_raw.call(
                "ascend_mmad_s8",
                l0_off,
                l0_off,
                M,
                PV_N,
                128,
                False,
                0,
                False,
                False,
                False,
                0,
                False,
                False,
                kt == 0,
                out=c_t,
            )
            if c_bank == 0:
                tle.dsa.to_buffer(c_t, bind_buffer=c_l0_0)
            else:
                tle.dsa.to_buffer(c_t, bind_buffer=c_l0_1)
            tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, (nt * ACTIVE + kt) & 1)

        if c_bank == 0:
            c_fix = tle.dsa.to_tensor(c_l0_0, writable=False)
        else:
            c_fix = tle.dsa.to_tensor(c_l0_1, writable=False)
        tle_raw.call(
            "ascend_fixpipe_l0c2gm",
            (pv_gm_ptr + nt * PV_N).to(tl.uint64),
            c_fix,
            PV_N,
            M,
            M,
            512,
            QUANT_MODE_DEQF16,
            DEQ_BITS_FP16,
            1,
            0,
            0,
            False,
            0,
            False,
        )

    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)


@triton.jit
def _cube_pv_dispatch(
    p_gm_ptr,
    pv_gm_ptr,
    v_l1,
    active_chunks,
    M: tl.constexpr,
    NCHUNKS: tl.constexpr,
):
    if NCHUNKS == 1:
        _cube_pv_single_n(p_gm_ptr, pv_gm_ptr, v_l1, M, 1)
    elif NCHUNKS == 2:
        if active_chunks == 2:
            _cube_pv_single_n(p_gm_ptr, pv_gm_ptr, v_l1, M, 2)
        else:
            _cube_pv_single_n(p_gm_ptr, pv_gm_ptr, v_l1, M, 1)
    else:
        if active_chunks == 3:
            _cube_pv_single_n(p_gm_ptr, pv_gm_ptr, v_l1, M, 3)
        elif active_chunks == 2:
            _cube_pv_single_n(p_gm_ptr, pv_gm_ptr, v_l1, M, 2)
        else:
            _cube_pv_single_n(p_gm_ptr, pv_gm_ptr, v_l1, M, 1)


@triton.jit
def _load_k64(K, raw_id, offs_512, SMALL_CACHE: tl.constexpr):
    if SMALL_CACHE:
        return tl.load(K + raw_id[:, None] * 512 + offs_512[None, :])
    return tl.load(K + raw_id.to(tl.int64)[:, None] * 512 + offs_512[None, :])


@triton.jit
def _load_ks64(KS, raw_id, offs_8, SMALL_CACHE: tl.constexpr):
    if SMALL_CACHE:
        return tl.load(KS + (raw_id & (-8))[:, None] + offs_8[None, :])
    return tl.load(KS + (raw_id.to(tl.int64) & (-8))[:, None] + offs_8[None, :])


@triton.jit
def _load_kr64(KR, raw_id, offs_64, SMALL_CACHE: tl.constexpr):
    if SMALL_CACHE:
        return tl.load(KR + raw_id[:, None] * 64 + offs_64[None, :])
    return tl.load(KR + raw_id.to(tl.int64)[:, None] * 64 + offs_64[None, :])


@triton.jit
def _select_ks_lane(vw, raw_id, offs_8):
    # Inline lane select avoids external @triton_gather calls and improves scheduling.
    return tl.sum(tl.where((raw_id & 7)[:, None] == offs_8[None, :], vw, 0.0), axis=1)


@triton.jit
def _gather_block_masked(
    K,
    KR,
    KS,
    K_ws,
    KR_ws,
    KS_ws,
    k_ws_base,
    kr_ws_base,
    ks_ws_base,
    ws_row_off,
    raw_id,
    valid,
    offs_8,
    offs_64,
    offs_512,
    HAS_ROPE: tl.constexpr,
):
    """Bounds-checked R=64 gather encoding invalid tokens as -1.0 in KS_ws."""
    safe_id = tl.where(valid, raw_id, 0)
    s64 = safe_id.to(tl.int64)
    k_tile = tl.load(K + s64[:, None] * 512 + offs_512[None, :])
    vw = tl.load(KS + (s64 & (-8))[:, None] + offs_8[None, :])
    tl.store(
        K_ws + k_ws_base + (ws_row_off + offs_64)[:, None] * 512 + offs_512[None, :],
        k_tile,
    )
    sel = _select_ks_lane(vw, safe_id, offs_8)
    tl.store(KS_ws + ks_ws_base + ws_row_off + offs_64, tl.where(valid, sel, -1.0))
    if HAS_ROPE:
        kr_tile = tl.load(KR + s64[:, None] * 64 + offs_64[None, :])
        kr_tile = tl.where(
            valid[:, None],
            kr_tile,
            tl.full((), 0.0, dtype=tl.bfloat16),
        )
        tl.store(
            KR_ws
            + kr_ws_base
            + (ws_row_off + offs_64)[:, None] * 64
            + offs_64[None, :],
            kr_tile,
        )


@triton.jit
def _vec_gather_window(
    K,
    KR,
    KS,
    Indices,
    K_ws,
    KR_ws,
    KS_ws,
    ind_base,
    k_ws_base,
    kr_ws_base,
    ks_ws_base,
    base_pos,
    split_end,
    total_tokens,
    sub_id,
    offs_8,
    offs_64,
    offs_512,
    HAS_ROPE: tl.constexpr,
    NCHUNKS: tl.constexpr,
    SMALL_CACHE: tl.constexpr,
):
    """Gather up to NCHUNKS 128-token chunks split evenly across the 2 AIV subcores.

    Full all-valid windows hoist one min/max bounds check across all chunks and
    double-buffer R=64 K/KS DMA loads against K_ws stores to keep UB lean and
    overlap PIPE_MTE2 with PIPE_MTE3.
    """
    G_TOKENS: tl.constexpr = NCHUNKS * 128
    rem = split_end - base_pos
    sub_off = sub_id * 64
    fast_done = tl.full((), False, dtype=tl.int1)
    if rem >= G_TOKENS:
        i0 = tl.load(Indices + ind_base + base_pos + sub_off + offs_64)
        lo_i = i0
        hi_i = i0
        if NCHUNKS >= 2:
            i1 = tl.load(Indices + ind_base + base_pos + 128 + sub_off + offs_64)
            lo_i = tl.minimum(lo_i, i1)
            hi_i = tl.maximum(hi_i, i1)
        if NCHUNKS >= 3:
            i2 = tl.load(Indices + ind_base + base_pos + 256 + sub_off + offs_64)
            lo_i = tl.minimum(lo_i, i2)
            hi_i = tl.maximum(hi_i, i2)
        if (tl.min(lo_i, axis=0) >= 0) & (tl.max(hi_i, axis=0) < total_tokens):
            k0 = _load_k64(K, i0, offs_512, SMALL_CACHE)
            v0 = _load_ks64(KS, i0, offs_8, SMALL_CACHE)
            tl.store(
                K_ws
                + k_ws_base
                + (sub_off + offs_64)[:, None] * 512
                + offs_512[None, :],
                k0,
            )
            if NCHUNKS >= 2:
                k1 = _load_k64(K, i1, offs_512, SMALL_CACHE)
                tl.store(
                    KS_ws + ks_ws_base + sub_off + offs_64,
                    _select_ks_lane(v0, i0, offs_8),
                )
                v1 = _load_ks64(KS, i1, offs_8, SMALL_CACHE)
                tl.store(
                    K_ws
                    + k_ws_base
                    + (128 + sub_off + offs_64)[:, None] * 512
                    + offs_512[None, :],
                    k1,
                )
                if NCHUNKS >= 3:
                    k2 = _load_k64(K, i2, offs_512, SMALL_CACHE)
                    tl.store(
                        KS_ws + ks_ws_base + 128 + sub_off + offs_64,
                        _select_ks_lane(v1, i1, offs_8),
                    )
                    v2 = _load_ks64(KS, i2, offs_8, SMALL_CACHE)
                    tl.store(
                        K_ws
                        + k_ws_base
                        + (256 + sub_off + offs_64)[:, None] * 512
                        + offs_512[None, :],
                        k2,
                    )
                    tl.store(
                        KS_ws + ks_ws_base + 256 + sub_off + offs_64,
                        _select_ks_lane(v2, i2, offs_8),
                    )
                else:
                    tl.store(
                        KS_ws + ks_ws_base + 128 + sub_off + offs_64,
                        _select_ks_lane(v1, i1, offs_8),
                    )
            else:
                tl.store(
                    KS_ws + ks_ws_base + sub_off + offs_64,
                    _select_ks_lane(v0, i0, offs_8),
                )
            if HAS_ROPE:
                kr0 = _load_kr64(KR, i0, offs_64, SMALL_CACHE)
                tl.store(
                    KR_ws
                    + kr_ws_base
                    + (sub_off + offs_64)[:, None] * 64
                    + offs_64[None, :],
                    kr0,
                )
                if NCHUNKS >= 2:
                    kr1 = _load_kr64(KR, i1, offs_64, SMALL_CACHE)
                    tl.store(
                        KR_ws
                        + kr_ws_base
                        + (128 + sub_off + offs_64)[:, None] * 64
                        + offs_64[None, :],
                        kr1,
                    )
                if NCHUNKS >= 3:
                    kr2 = _load_kr64(KR, i2, offs_64, SMALL_CACHE)
                    tl.store(
                        KR_ws
                        + kr_ws_base
                        + (256 + sub_off + offs_64)[:, None] * 64
                        + offs_64[None, :],
                        kr2,
                    )
            fast_done = tl.full((), True, dtype=tl.int1)

    if not fast_done:
        active = tl.minimum(NCHUNKS, tl.cdiv(rem, 128))
        for ch in range(0, active):
            half_pos = base_pos + ch * 128 + sub_off
            ws_off = ch * 128 + sub_off
            if half_pos + 64 <= split_end:
                raw64 = tl.load(Indices + ind_base + half_pos + offs_64)
                val64 = (raw64 >= 0) & (raw64 < total_tokens)
                _gather_block_masked(
                    K,
                    KR,
                    KS,
                    K_ws,
                    KR_ws,
                    KS_ws,
                    k_ws_base,
                    kr_ws_base,
                    ks_ws_base,
                    ws_off,
                    raw64,
                    val64,
                    offs_8,
                    offs_64,
                    offs_512,
                    HAS_ROPE,
                )
            elif half_pos < split_end:
                pos = half_pos + offs_64
                in_r = pos < split_end
                raw64 = tl.load(Indices + ind_base + pos, mask=in_r, other=-1)
                val64 = in_r & (raw64 >= 0) & (raw64 < total_tokens)
                _gather_block_masked(
                    K,
                    KR,
                    KS,
                    K_ws,
                    KR_ws,
                    KS_ws,
                    k_ws_base,
                    kr_ws_base,
                    ks_ws_base,
                    ws_off,
                    raw64,
                    val64,
                    offs_8,
                    offs_64,
                    offs_512,
                    HAS_ROPE,
                )
            else:
                if HAS_ROPE:
                    tl.store(
                        KR_ws
                        + kr_ws_base
                        + (ws_off + offs_64)[:, None] * 64
                        + offs_64[None, :],
                        tl.zeros((64, 64), dtype=tl.bfloat16),
                    )
                tl.store(
                    KS_ws + ks_ws_base + ws_off + offs_64,
                    tl.full((64,), -1.0, dtype=tl.float32),
                )


@triton.jit
def _sink_output_scale(safe_lse, sink):
    # Compute sigmoid(safe_lse - sink) without inf/inf for +-inf or large sinks.
    diff = sink - safe_lse
    pos = diff > 0.0
    e_pos = tl.exp(tl.where(pos, -diff, 0.0))
    e_neg = tl.exp(tl.where(pos, 0.0, diff))
    sig = tl.where(pos, e_pos / (1.0 + e_pos), 1.0 / (1.0 + e_neg))
    sig = tl.where(sink == float("inf"), 0.0, sig)
    sig = tl.where(sink == -float("inf"), 1.0, sig)
    return sig


@triton.jit
def _vec_merge_splits(
    PartOut,
    PartM,
    PartL,
    Sink,
    Out,
    Lse,
    ROWS,
    Q_LEN,
    core,
    sub_id,
    offs_512,
    CORES,
    H: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_MULTI_Q: tl.constexpr,
):
    al.sync_block_all("all_vector", 0)
    vid = core * 2 + sub_id
    MERGE_H: tl.constexpr = 8 if H >= 16 else H
    MERGE_GROUPS: tl.constexpr = H // MERGE_H
    total_merge = ROWS * MERGE_GROUPS
    offs_mh = tl.arange(0, MERGE_H)
    for mt in tl.range(vid, total_merge, CORES * 2, disable_licm=True):
        m_row = mt // MERGE_GROUPS
        m_h = (mt % MERGE_GROUPS) * MERGE_H
        m_all = tl.full((MERGE_H, 1), -float("inf"), dtype=tl.float32)
        for sp in tl.static_range(SPLITS):
            ps = (m_row.to(tl.int64) * SPLITS + sp) * H + m_h + offs_mh
            ms = tl.load(PartM + ps)[:, None]
            m_all = tl.maximum(m_all, ms, propagate_nan=tl.PropagateNan.ALL)

        safe_m = tl.where(m_all > -float("inf"), m_all, 0.0)
        denom = tl.zeros((MERGE_H, 1), dtype=tl.float32)
        m_acc = tl.zeros((MERGE_H, 512), dtype=tl.float32)
        for sp in tl.static_range(SPLITS):
            ps = (m_row.to(tl.int64) * SPLITS + sp) * H + m_h + offs_mh
            ms = tl.load(PartM + ps)[:, None]
            ls = tl.load(PartL + ps)[:, None]
            ws = ls * tl.exp(ms - safe_m)
            denom += ws
            po = tl.load(PartOut + ps[:, None] * 512 + offs_512[None, :]).to(tl.float32)
            m_acc += po * ws

        is_empty = denom <= 0.0
        safe_lse = tl.where(
            is_empty,
            0.0,
            safe_m + tl.log(tl.maximum(denom, 1.0e-30)),
        )
        lse_fin = tl.where(is_empty, float("inf"), safe_lse)
        inv_d = tl.where(is_empty, 0.0, 1.0 / tl.maximum(denom, 1.0e-30))
        if HAS_SINK:
            sink_v = tl.load(Sink + m_h + offs_mh)[:, None]
            inv_d = inv_d * _sink_output_scale(safe_lse, sink_v)

        out_r = m_row.to(tl.int64) * H + m_h + offs_mh
        tl.store(
            Out + out_r[:, None] * 512 + offs_512[None, :],
            (m_acc * inv_d).to(tl.bfloat16),
        )
        if HAS_MULTI_Q:
            b_idx = (m_row // Q_LEN).to(tl.int64)
            q_idx = (m_row % Q_LEN).to(tl.int64)
            lse_off = (b_idx * H + m_h + offs_mh) * Q_LEN + q_idx
        else:
            lse_off = out_r
        tl.store(Lse + lse_off, lse_fin.reshape(MERGE_H))


@triton.jit
def _gather_single_chunk_task(
    K,
    KR,
    KS,
    Indices,
    TopkLen,
    K_ws,
    KR_ws,
    KS_ws,
    task_id,
    slot3,
    slot4,
    core,
    sub_id,
    TOTAL_TOKENS,
    TOPK,
    offs_8,
    offs_64,
    offs_512,
    HEAD_GROUPS: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_TOPK_LEN: tl.constexpr,
    SMALL_CACHE: tl.constexpr,
):
    if SPLITS > 1:
        bt = task_id // SPLITS
        sp = task_id % SPLITS
    else:
        bt = task_id
        sp = 0
    row = bt // HEAD_GROUPS
    if HAS_TOPK_LEN:
        req_len = tl.minimum(tl.maximum(tl.load(TopkLen + row), 0), TOPK)
    else:
        req_len = TOPK
    if SPLITS > 1:
        ch_tot = tl.cdiv(req_len, 128)
        s_start = tl.minimum(((ch_tot * sp) // SPLITS) * 128, req_len)
        s_end = tl.minimum(((ch_tot * (sp + 1)) // SPLITS) * 128, req_len)
    else:
        s_start = 0
        s_end = req_len

    k_ws_base = (core * 3 + slot3).to(tl.int64) * (128 * 512)
    kr_ws_base = (core * 3 + slot3).to(tl.int64) * (128 * 64)
    ks_ws_base = (core * 4 + slot4).to(tl.int64) * 128
    ws_off = sub_id * 64
    half_pos = s_start + ws_off
    ind_base = row.to(tl.int64) * TOPK
    if half_pos + 64 <= s_end:
        raw64 = tl.load(Indices + ind_base + half_pos + offs_64)
        if (tl.min(raw64, axis=0) >= 0) & (tl.max(raw64, axis=0) < TOTAL_TOKENS):
            k_tile = _load_k64(K, raw64, offs_512, SMALL_CACHE)
            vw = _load_ks64(KS, raw64, offs_8, SMALL_CACHE)
            tl.store(
                K_ws
                + k_ws_base
                + (ws_off + offs_64)[:, None] * 512
                + offs_512[None, :],
                k_tile,
            )
            tl.store(
                KS_ws + ks_ws_base + ws_off + offs_64,
                _select_ks_lane(vw, raw64, offs_8),
            )
            if HAS_ROPE:
                kr_tile = _load_kr64(KR, raw64, offs_64, SMALL_CACHE)
                tl.store(
                    KR_ws
                    + kr_ws_base
                    + (ws_off + offs_64)[:, None] * 64
                    + offs_64[None, :],
                    kr_tile,
                )
        else:
            val64 = (raw64 >= 0) & (raw64 < TOTAL_TOKENS)
            _gather_block_masked(
                K,
                KR,
                KS,
                K_ws,
                KR_ws,
                KS_ws,
                k_ws_base,
                kr_ws_base,
                ks_ws_base,
                ws_off,
                raw64,
                val64,
                offs_8,
                offs_64,
                offs_512,
                HAS_ROPE,
            )
    elif half_pos < s_end:
        pos = half_pos + offs_64
        in_r = pos < s_end
        raw64 = tl.load(Indices + ind_base + pos, mask=in_r, other=-1)
        val64 = in_r & (raw64 >= 0) & (raw64 < TOTAL_TOKENS)
        _gather_block_masked(
            K,
            KR,
            KS,
            K_ws,
            KR_ws,
            KS_ws,
            k_ws_base,
            kr_ws_base,
            ks_ws_base,
            ws_off,
            raw64,
            val64,
            offs_8,
            offs_64,
            offs_512,
            HAS_ROPE,
        )
    else:
        if HAS_ROPE:
            tl.store(
                KR_ws
                + kr_ws_base
                + (ws_off + offs_64)[:, None] * 64
                + offs_64[None, :],
                tl.zeros((64, 64), dtype=tl.bfloat16),
            )
        tl.store(
            KS_ws + ks_ws_base + ws_off + offs_64,
            tl.full((64,), -1.0, dtype=tl.float32),
        )


@triton.jit
def _store_single_chunk_out(
    PV_h,
    Sink,
    PartOut,
    PartM,
    PartL,
    Out,
    Lse,
    m_buf,
    l_buf,
    step_buf,
    task_id,
    slot,
    lo_mask,
    core,
    sub,
    Q_LEN,
    offs_r,
    offs_512,
    H: tl.constexpr,
    M: tl.constexpr,
    SUB_M: tl.constexpr,
    ROW_TILE: tl.constexpr,
    NUM_TILES: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_MULTI_Q: tl.constexpr,
):
    if SPLITS > 1:
        bt = task_id // SPLITS
        sp = task_id % SPLITS
    else:
        bt = task_id
        sp = 0
    row = bt // HEAD_GROUPS
    h_sub = (bt % HEAD_GROUPS) * M + sub
    row_base = row.to(tl.int64) * H + h_sub
    slot_idx = (core * 2 + slot).to(tl.int64)
    pv_hi_base = slot_idx * (2 * M * 512) + sub * 512
    pv_lo_base = pv_hi_base + M * 512

    for t in range(NUM_TILES):
        t_off = t * ROW_TILE
        has_lo = (lo_mask >> t) & 1
        m_t = tle.dsa.to_tensor(
            tle.dsa.subview(m_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]),
            writable=False,
        )
        l_t = tle.dsa.to_tensor(
            tle.dsa.subview(l_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]),
            writable=False,
        )
        st_h = tle.dsa.to_tensor(
            tle.dsa.subview(step_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]),
            writable=False,
        ).to(tl.float16)
        pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[None, :]
        if has_lo != 0:
            upd_h = tl.load(PV_h + pv_hi_base + pv_off) + tl.load(
                PV_h + pv_lo_base + pv_off
            ) * tl.full((), 1.0 / 127.0, dtype=tl.float16)
        else:
            upd_h = tl.load(PV_h + pv_hi_base + pv_off)
        acc_fin_h = upd_h * st_h
        is_empty = l_t <= 0.0

        if SPLITS > 1:
            ps_base = (row.to(tl.int64) * SPLITS + sp) * H + h_sub + t_off
            tl.store(
                PartM + ps_base + offs_r,
                tl.where(is_empty, -float("inf"), m_t).reshape(ROW_TILE),
            )
            tl.store(
                PartL + ps_base + offs_r,
                tl.where(is_empty, 0.0, l_t).reshape(ROW_TILE),
            )
            tl.store(
                PartOut + (ps_base + offs_r)[:, None] * 512 + offs_512[None, :],
                tl.where(is_empty, tl.full((), 0.0, dtype=tl.float16), acc_fin_h),
            )
        else:
            safe_lse = tl.where(is_empty, 0.0, m_t + tl.log(tl.maximum(l_t, 1.0e-30)))
            lse_t = tl.where(is_empty, float("inf"), safe_lse)
            if HAS_MULTI_Q:
                b_idx = (row // Q_LEN).to(tl.int64)
                q_idx = (row % Q_LEN).to(tl.int64)
                lse_off = (b_idx * H + h_sub + t_off + offs_r) * Q_LEN + q_idx
            else:
                lse_off = row_base + t_off + offs_r
            tl.store(Lse + lse_off, lse_t.reshape(ROW_TILE))
            out_f = tl.where(is_empty, 0.0, acc_fin_h.to(tl.float32))
            if HAS_SINK:
                sink_v = tl.load(Sink + h_sub + t_off + offs_r)[:, None]
                out_f = out_f * _sink_output_scale(safe_lse, sink_v)
            r_idx = row_base + t_off + offs_r
            tl.store(
                Out + r_idx[:, None] * 512 + offs_512[None, :],
                out_f.to(tl.bfloat16),
            )


@triton.jit(
    do_not_specialize=[
        "ROWS",
        "Q_LEN",
        "TOTAL_TOKENS",
        "TOPK",
        "MAX_STEPS_PER_CORE",
        "CORES",
    ]
)
def sparse_single_chunk_pipeline(
    Q,
    QR,
    K,
    KR,
    QS,
    KS,
    Indices,
    TopkLen,
    Sink,
    K_ws,
    KR_ws,
    KS_ws,
    C,
    R,
    P,
    PV_h,
    Flags,
    PartOut,
    PartM,
    PartL,
    Out,
    Lse,
    ROWS,
    Q_LEN,
    TOTAL_TOKENS,
    TOPK,
    MAX_STEPS_PER_CORE,
    CORES,
    SCALE: tl.constexpr,
    H: tl.constexpr,
    M: tl.constexpr,
    NCHUNKS: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_TOPK_LEN: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_MULTI_Q: tl.constexpr,
    SMALL_CACHE: tl.constexpr,
):
    """Cross-task pipeline for single-chunk tasks (<= 128 tokens/split).

    Uses a 3-slot K_ws/KR_ws ring and 2-slot C/P/PV_h buffers so Vector overlaps
    Gather(task i+2) PIPE_MTE2 with Softmax(task i) PIPE_V while Cube runs
    QK(task i+1) and PV(task i).
    """
    HEAD_GROUPS: tl.constexpr = H // M
    SUB_M: tl.constexpr = M // 2
    ROW_TILE: tl.constexpr = 16 if SUB_M >= 16 else 8
    NUM_TILES: tl.constexpr = SUB_M // ROW_TILE
    INTERLEAVE: tl.constexpr = (M == 64) and (SPLITS == 1) and (not HAS_TOPK_LEN)

    core = tl.program_id(0)
    total_tasks = ROWS * HEAD_GROUPS * SPLITS
    n_my = tl.cdiv(tl.maximum(total_tasks - core, 0), CORES)
    flag_core_base = core.to(tl.int64) * MAX_STEPS_PER_CORE.to(tl.int64)

    with al.scope(core_mode="cube"):
        k0_l1 = tle.dsa.alloc([1, 16, 128, 32], tl.int8, tle.dsa.ascend.L1)
        k1_l1 = tle.dsa.alloc([1, 16, 128, 32], tl.int8, tle.dsa.ascend.L1)
        q_l1 = tle.dsa.alloc([16, M, 32], tl.int8, tle.dsa.ascend.L1)
        if HAS_ROPE:
            qr_l1 = tle.dsa.alloc([4, M, 16], tl.bfloat16, tle.dsa.ascend.L1)
        else:
            qr_l1 = q_l1

        if n_my > 0:
            ct0 = core
            cbt0 = ct0 // SPLITS if SPLITS > 1 else ct0
            _cube_load_q(
                Q,
                QR,
                q_l1,
                qr_l1,
                (cbt0 // HEAD_GROUPS).to(tl.int64) * H + (cbt0 % HEAD_GROUPS) * M,
                M,
                HAS_ROPE,
            )
            _sync_vc_g3(0, True)
            ck0 = (core * 3).to(tl.int64)
            cs0 = (core * 2).to(tl.int64)
            _cube_qk_window_n(
                q_l1,
                qr_l1,
                k0_l1,
                K_ws,
                KR_ws,
                C,
                R,
                ck0 * (128 * 512),
                ck0 * (128 * 64),
                cs0 * (M * 128),
                M,
                HAS_ROPE,
                1,
            )
            _sync_cv(0, 0, False)

            c_k3_n = tl.full((), 1, dtype=tl.int32)
            for ci in tl.range(0, n_my, disable_licm=True):
                c_slot = ci & 1
                if ci + 1 < n_my:
                    c_nxt = 1 - c_slot
                    ctn = core + (ci + 1) * CORES
                    cbtn = ctn // SPLITS if SPLITS > 1 else ctn
                    _cube_load_q(
                        Q,
                        QR,
                        q_l1,
                        qr_l1,
                        (cbtn // HEAD_GROUPS).to(tl.int64) * H
                        + (cbtn % HEAD_GROUPS) * M,
                        M,
                        HAS_ROPE,
                    )
                    _sync_vc_g3(c_k3_n, True)
                    ckn = (core * 3 + c_k3_n).to(tl.int64)
                    csn = (core * 2 + c_nxt).to(tl.int64)
                    if c_slot == 0:
                        _cube_qk_window_n(
                            q_l1,
                            qr_l1,
                            k1_l1,
                            K_ws,
                            KR_ws,
                            C,
                            R,
                            ckn * (128 * 512),
                            ckn * (128 * 64),
                            csn * (M * 128),
                            M,
                            HAS_ROPE,
                            1,
                        )
                    else:
                        _cube_qk_window_n(
                            q_l1,
                            qr_l1,
                            k0_l1,
                            K_ws,
                            KR_ws,
                            C,
                            R,
                            ckn * (128 * 512),
                            ckn * (128 * 64),
                            csn * (M * 128),
                            M,
                            HAS_ROPE,
                            1,
                        )
                    _sync_cv(c_nxt, 0, False)
                    c_k3_n = tl.where(c_k3_n == 2, 0, c_k3_n + 1)

                _sync_vc_p(c_slot, True)
                c_f_off = (flag_core_base + ci) * FLAG_SLOT_I32
                f0 = tl.load(Flags + c_f_off)
                f1 = tl.load(Flags + c_f_off + FLAG_SUB_I32)
                need_lo = (f0 | f1) != 0
                csi = (core * 2 + c_slot).to(tl.int64)
                p_hi_ptr = P + csi * (2 * M * 128)
                p_lo_ptr = p_hi_ptr + M * 128
                pv_hi_ptr = PV_h + csi * (2 * M * 512)
                pv_lo_ptr = pv_hi_ptr + M * 512
                if c_slot == 0:
                    _cube_pv_single_n(p_hi_ptr, pv_hi_ptr, k0_l1, M, 1)
                    if need_lo:
                        _cube_pv_single_n(p_lo_ptr, pv_lo_ptr, k0_l1, M, 1)
                else:
                    _cube_pv_single_n(p_hi_ptr, pv_hi_ptr, k1_l1, M, 1)
                    if need_lo:
                        _cube_pv_single_n(p_lo_ptr, pv_lo_ptr, k1_l1, M, 1)
                _sync_cv(c_slot, 2, False)

            al.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

    with al.scope(core_mode="vector"):
        sub_id = al.sub_vec_id()
        sub = sub_id * SUB_M
        offs_8 = tl.arange(0, 8)
        offs_64 = tl.arange(0, 64)
        offs_128 = tl.arange(0, 128)
        offs_512 = tl.arange(0, 512)
        offs_r = tl.arange(0, ROW_TILE)
        offs_sub = tl.arange(0, SUB_M)

        qs_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        m_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        l_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        step_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)

        if n_my > 0:
            _gather_single_chunk_task(
                K,
                KR,
                KS,
                Indices,
                TopkLen,
                K_ws,
                KR_ws,
                KS_ws,
                core,
                0,
                0,
                core,
                sub_id,
                TOTAL_TOKENS,
                TOPK,
                offs_8,
                offs_64,
                offs_512,
                HEAD_GROUPS,
                SPLITS,
                HAS_ROPE,
                HAS_TOPK_LEN,
                SMALL_CACHE,
            )
            _sync_vc_g3(0, False)
            if n_my > 1:
                _gather_single_chunk_task(
                    K,
                    KR,
                    KS,
                    Indices,
                    TopkLen,
                    K_ws,
                    KR_ws,
                    KS_ws,
                    core + CORES,
                    1,
                    1,
                    core,
                    sub_id,
                    TOTAL_TOKENS,
                    TOPK,
                    offs_8,
                    offs_64,
                    offs_512,
                    HEAD_GROUPS,
                    SPLITS,
                    HAS_ROPE,
                    HAS_TOPK_LEN,
                    SMALL_CACHE,
                )
                _sync_vc_g3(1, False)

            prev_lo_mask = tl.full((), 0, dtype=tl.int32)
            v_k3_n2 = tl.full((), 2, dtype=tl.int32)
            for vi in tl.range(0, n_my, disable_licm=True):
                v_slot = vi & 1
                v_prev = 1 - v_slot
                v_slot4 = vi & 3
                v_task = core + vi * CORES
                has_nxt2 = vi + 2 < n_my

                vbt = v_task // SPLITS if SPLITS > 1 else v_task
                v_row = vbt // HEAD_GROUPS
                v_h_sub = (vbt % HEAD_GROUPS) * M + sub
                qs_all = (
                    tl.load(QS + v_row.to(tl.int64) * H + v_h_sub + offs_sub) * SCALE
                )
                tle.dsa.to_buffer(qs_all.reshape(SUB_M, 1), bind_buffer=qs_buf)

                _sync_cv(v_slot, 0, True)

                ks_raw = tl.load(
                    KS_ws + (core * 4 + v_slot4).to(tl.int64) * 128 + offs_128
                )[None, :]
                ks_pos = tl.maximum(ks_raw, 0.0, propagate_nan=tl.PropagateNan.ALL)
                ks_max_s = tl.max(ks_pos)
                ks_sum_s = tl.sum(ks_pos)
                all_valid = tl.min(ks_raw) >= 0.0
                ks_outlier = (ks_max_s * 128.0) > (4.0 * ks_sum_s)

                vsi = (core * 2 + v_slot).to(tl.int64)
                c_sub_base = vsi * (M * 128) + sub * 128
                p_hi_base = vsi * (2 * M * 128) + sub * 128
                p_lo_base = p_hi_base + M * 128
                sub_lo_mask = tl.full((), 0, dtype=tl.int32)
                gathered_nxt2 = tl.full((), False, dtype=tl.int1)
                softmax_done = tl.full((), False, dtype=tl.int1)

                if INTERLEAVE:
                    ws_off_n2 = sub_id * 64
                    if (
                        all_valid
                        & (not ks_outlier)
                        & has_nxt2
                        & (ws_off_n2 + 64 <= TOPK)
                    ):
                        n2_task = core + (vi + 2) * CORES
                        n2_row = n2_task // HEAD_GROUPS
                        i_n2 = tl.load(
                            Indices + n2_row.to(tl.int64) * TOPK + ws_off_n2 + offs_64
                        )
                        if (tl.min(i_n2, axis=0) >= 0) & (
                            tl.max(i_n2, axis=0) < TOTAL_TOKENS
                        ):
                            ks_inv_max = 127.0 / tl.maximum(
                                ks_max_s, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_s0 = (ks_raw * ks_inv_max).to(tl.float16)
                            qs0 = tle.dsa.to_tensor(
                                tle.dsa.subview(qs_buf, [0, 0], [16, 1], [1, 1]),
                                writable=False,
                            )
                            qs1 = tle.dsa.to_tensor(
                                tle.dsa.subview(qs_buf, [16, 0], [16, 1], [1, 1]),
                                writable=False,
                            )
                            rc0 = c_sub_base + offs_r[:, None] * 128
                            rc1 = c_sub_base + (16 + offs_r)[:, None] * 128
                            c0 = tl.load(C + rc0 + offs_128[None, :])
                            c1 = tl.load(C + rc1 + offs_128[None, :])
                            if HAS_ROPE:
                                r0 = tl.load(R + rc0 + offs_128[None, :])
                                r1 = tl.load(R + rc1 + offs_128[None, :])

                            # Issue Gather(vi+2) loads before Softmax(vi) compute so
                            # PIPE_MTE2 overlaps both tiles of PIPE_V softmax.
                            k_n2 = _load_k64(K, i_n2, offs_512, SMALL_CACHE)
                            v_n2 = _load_ks64(KS, i_n2, offs_8, SMALL_CACHE)
                            if HAS_ROPE:
                                kr_n2 = _load_kr64(KR, i_n2, offs_64, SMALL_CACHE)

                            s0 = (
                                (c0.to(tl.float32) + r0) * (qs0 * ks_raw)
                                if HAS_ROPE
                                else c0.to(tl.float32) * (qs0 * ks_raw)
                            )
                            m0 = tl.max(s0, axis=1, keep_dims=True)
                            wh0 = tl.exp((s0 - m0).to(tl.float16))
                            p0 = _quantize_s8_rint_f16(wh0 * ks_s0)
                            l0 = tl.sum(wh0.to(tl.float32), axis=1, keep_dims=True)
                            st0 = (
                                ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0)
                            ) / tl.maximum(
                                l0, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                            )

                            s1 = (
                                (c1.to(tl.float32) + r1) * (qs1 * ks_raw)
                                if HAS_ROPE
                                else c1.to(tl.float32) * (qs1 * ks_raw)
                            )
                            m1 = tl.max(s1, axis=1, keep_dims=True)
                            wh1 = tl.exp((s1 - m1).to(tl.float16))
                            p1 = _quantize_s8_rint_f16(wh1 * ks_s0)
                            l1 = tl.sum(wh1.to(tl.float32), axis=1, keep_dims=True)
                            st1 = (
                                ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0)
                            ) / tl.maximum(
                                l1, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                            )

                            kn2_base = (core * 3 + v_k3_n2).to(tl.int64) * (128 * 512)
                            ksn2_base = (core * 4 + ((vi + 2) & 3)).to(tl.int64) * 128
                            tl.store(
                                K_ws
                                + kn2_base
                                + (ws_off_n2 + offs_64)[:, None] * 512
                                + offs_512[None, :],
                                k_n2,
                            )
                            tl.store(
                                KS_ws + ksn2_base + ws_off_n2 + offs_64,
                                _select_ks_lane(v_n2, i_n2, offs_8),
                            )
                            if HAS_ROPE:
                                krn2_base = (core * 3 + v_k3_n2).to(tl.int64) * (
                                    128 * 64
                                )
                                tl.store(
                                    KR_ws
                                    + krn2_base
                                    + (ws_off_n2 + offs_64)[:, None] * 64
                                    + offs_64[None, :],
                                    kr_n2,
                                )

                            rp0 = offs_r[:, None] * 128
                            rp1 = (16 + offs_r)[:, None] * 128
                            tl.store(P + p_hi_base + rp0 + offs_128[None, :], p0)
                            tl.store(P + p_hi_base + rp1 + offs_128[None, :], p1)

                            if tl.min(l0) < FAST_L_SUM_THRESHOLD:
                                sub_lo_mask = sub_lo_mask | 1
                                wf = tl.exp(s0 - m0)
                                rf = wf * ks_raw
                                l0 = tl.sum(wf, axis=1, keep_dims=True)
                                pk = tl.max(rf, axis=1, keep_dims=True)
                                inv_pk = tl.where(
                                    pk > 0.0, 127.0 / tl.maximum(pk, 1.0e-30), 0.0
                                )
                                st0 = (pk * (DEQ_INV_SCALE_FP16 / 127.0)) / tl.maximum(
                                    l0, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                qf = rf * inv_pk
                                qh = _quantize_s8_rint(qf)
                                tl.store(P + p_hi_base + rp0 + offs_128[None, :], qh)
                                tl.store(
                                    P + p_lo_base + rp0 + offs_128[None, :],
                                    _quantize_s8_rint((qf - qh.to(tl.float32)) * 127.0),
                                )
                            if tl.min(l1) < FAST_L_SUM_THRESHOLD:
                                sub_lo_mask = sub_lo_mask | 2
                                wf = tl.exp(s1 - m1)
                                rf = wf * ks_raw
                                l1 = tl.sum(wf, axis=1, keep_dims=True)
                                pk = tl.max(rf, axis=1, keep_dims=True)
                                inv_pk = tl.where(
                                    pk > 0.0, 127.0 / tl.maximum(pk, 1.0e-30), 0.0
                                )
                                st1 = (pk * (DEQ_INV_SCALE_FP16 / 127.0)) / tl.maximum(
                                    l1, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                qf = rf * inv_pk
                                qh = _quantize_s8_rint(qf)
                                tl.store(P + p_hi_base + rp1 + offs_128[None, :], qh)
                                tl.store(
                                    P + p_lo_base + rp1 + offs_128[None, :],
                                    _quantize_s8_rint((qf - qh.to(tl.float32)) * 127.0),
                                )

                            tle.dsa.to_buffer(
                                m0,
                                bind_buffer=tle.dsa.subview(
                                    m_buf, [v_slot * SUB_M, 0], [16, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                l0,
                                bind_buffer=tle.dsa.subview(
                                    l_buf, [v_slot * SUB_M, 0], [16, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                st0,
                                bind_buffer=tle.dsa.subview(
                                    step_buf, [v_slot * SUB_M, 0], [16, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                m1,
                                bind_buffer=tle.dsa.subview(
                                    m_buf, [v_slot * SUB_M + 16, 0], [16, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                l1,
                                bind_buffer=tle.dsa.subview(
                                    l_buf, [v_slot * SUB_M + 16, 0], [16, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                st1,
                                bind_buffer=tle.dsa.subview(
                                    step_buf, [v_slot * SUB_M + 16, 0], [16, 1], [1, 1]
                                ),
                            )
                            gathered_nxt2 = tl.full((), True, dtype=tl.int1)
                            softmax_done = tl.full((), True, dtype=tl.int1)

                if not softmax_done:
                    if all_valid & (not ks_outlier):
                        ks_inv_max = 127.0 / tl.maximum(
                            ks_max_s, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                        )
                        ks_s0 = (ks_raw * ks_inv_max).to(tl.float16)
                        for t in range(NUM_TILES):
                            t_off = t * ROW_TILE
                            qs_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            rc = c_sub_base + (t_off + offs_r)[:, None] * 128
                            c0 = tl.load(C + rc + offs_128[None, :]).to(tl.float32)
                            if HAS_ROPE:
                                c0 = c0 + tl.load(R + rc + offs_128[None, :])
                            s0 = c0 * (qs_t * ks_raw)
                            m_loc = tl.max(s0, axis=1, keep_dims=True)
                            wh0 = tl.exp((s0 - m_loc).to(tl.float16))
                            rp = (t_off + offs_r)[:, None] * 128
                            tl.store(
                                P + p_hi_base + rp + offs_128[None, :],
                                _quantize_s8_rint_f16(wh0 * ks_s0),
                            )
                            l_loc = tl.sum(wh0.to(tl.float32), axis=1, keep_dims=True)
                            step_t = (
                                ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0)
                            ) / tl.maximum(
                                l_loc, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                            )
                            if tl.min(l_loc) < FAST_L_SUM_THRESHOLD:
                                sub_lo_mask = sub_lo_mask | (1 << t)
                                wf = tl.exp(s0 - m_loc)
                                rf = wf * ks_raw
                                l_loc = tl.sum(wf, axis=1, keep_dims=True)
                                pk = tl.max(rf, axis=1, keep_dims=True)
                                inv_pk = tl.where(
                                    pk > 0.0, 127.0 / tl.maximum(pk, 1.0e-30), 0.0
                                )
                                step_t = (
                                    pk * (DEQ_INV_SCALE_FP16 / 127.0)
                                ) / tl.maximum(
                                    l_loc, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                qf = rf * inv_pk
                                qh = _quantize_s8_rint(qf)
                                tl.store(P + p_hi_base + rp + offs_128[None, :], qh)
                                tl.store(
                                    P + p_lo_base + rp + offs_128[None, :],
                                    _quantize_s8_rint((qf - qh.to(tl.float32)) * 127.0),
                                )
                            tle.dsa.to_buffer(
                                m_loc,
                                bind_buffer=tle.dsa.subview(
                                    m_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                            tle.dsa.to_buffer(
                                l_loc,
                                bind_buffer=tle.dsa.subview(
                                    l_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                            tle.dsa.to_buffer(
                                step_t,
                                bind_buffer=tle.dsa.subview(
                                    step_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                    else:
                        v0 = ks_raw >= 0.0
                        for t in range(NUM_TILES):
                            t_off = t * ROW_TILE
                            qs_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            rc = c_sub_base + (t_off + offs_r)[:, None] * 128
                            c0 = tl.load(C + rc + offs_128[None, :]).to(tl.float32)
                            if HAS_ROPE:
                                c0 = c0 + tl.load(R + rc + offs_128[None, :])
                            s0 = tl.where(v0, c0 * (qs_t * ks_pos), -float("inf"))
                            m_loc = tl.max(s0, axis=1, keep_dims=True)
                            safe_m = tl.where(m_loc > -float("inf"), m_loc, 0.0)
                            wf = tl.exp(s0 - safe_m)
                            rf = wf * ks_pos
                            l_loc = tl.sum(wf, axis=1, keep_dims=True)
                            has_any = tl.max(l_loc) > 0.0
                            need_t = has_any & (
                                ks_outlier
                                | (tl.min(l_loc) < FAST_L_SUM_THRESHOLD)
                                | (tl.max(l_loc) <= 64.0)
                            )
                            sub_lo_mask = sub_lo_mask | (
                                tl.where(need_t, 1, 0).to(tl.int32) << t
                            )
                            pk = tl.max(rf, axis=1, keep_dims=True)
                            inv_pk = tl.where(
                                pk > 0.0, 127.0 / tl.maximum(pk, 1.0e-30), 0.0
                            )
                            inv_l = tl.where(
                                l_loc > 0.0, 1.0 / tl.maximum(l_loc, 1.0e-30), 0.0
                            )
                            step_t = (pk * (DEQ_INV_SCALE_FP16 / 127.0)) * inv_l
                            rp = (t_off + offs_r)[:, None] * 128
                            qf = rf * inv_pk
                            qh = _quantize_s8_rint(qf)
                            tl.store(P + p_hi_base + rp + offs_128[None, :], qh)
                            if need_t:
                                tl.store(
                                    P + p_lo_base + rp + offs_128[None, :],
                                    _quantize_s8_rint((qf - qh.to(tl.float32)) * 127.0),
                                )
                            tle.dsa.to_buffer(
                                m_loc,
                                bind_buffer=tle.dsa.subview(
                                    m_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                            tle.dsa.to_buffer(
                                l_loc,
                                bind_buffer=tle.dsa.subview(
                                    l_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                            tle.dsa.to_buffer(
                                step_t,
                                bind_buffer=tle.dsa.subview(
                                    step_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )

                sub_need_lo = tl.where(sub_lo_mask != 0, 1, 0).to(tl.int32)
                v_f_off = (flag_core_base + vi) * FLAG_SLOT_I32 + sub_id * FLAG_SUB_I32
                tl.store(
                    Flags + v_f_off + offs_8,
                    tl.zeros((8,), dtype=tl.int32) + sub_need_lo,
                )
                _sync_vc_p(v_slot, False)

                if vi > 0:
                    _sync_cv(v_prev, 2, True)
                    _store_single_chunk_out(
                        PV_h,
                        Sink,
                        PartOut,
                        PartM,
                        PartL,
                        Out,
                        Lse,
                        m_buf,
                        l_buf,
                        step_buf,
                        core + (vi - 1) * CORES,
                        v_prev,
                        prev_lo_mask,
                        core,
                        sub,
                        Q_LEN,
                        offs_r,
                        offs_512,
                        H,
                        M,
                        SUB_M,
                        ROW_TILE,
                        NUM_TILES,
                        HEAD_GROUPS,
                        SPLITS,
                        HAS_SINK,
                        HAS_MULTI_Q,
                    )

                if has_nxt2:
                    if not gathered_nxt2:
                        _gather_single_chunk_task(
                            K,
                            KR,
                            KS,
                            Indices,
                            TopkLen,
                            K_ws,
                            KR_ws,
                            KS_ws,
                            core + (vi + 2) * CORES,
                            v_k3_n2,
                            (vi + 2) & 3,
                            core,
                            sub_id,
                            TOTAL_TOKENS,
                            TOPK,
                            offs_8,
                            offs_64,
                            offs_512,
                            HEAD_GROUPS,
                            SPLITS,
                            HAS_ROPE,
                            HAS_TOPK_LEN,
                            SMALL_CACHE,
                        )
                    _sync_vc_g3(v_k3_n2, False)
                    v_k3_n2 = tl.where(v_k3_n2 == 2, 0, v_k3_n2 + 1)

                prev_lo_mask = sub_lo_mask

            last = (n_my - 1) & 1
            _sync_cv(last, 2, True)
            _store_single_chunk_out(
                PV_h,
                Sink,
                PartOut,
                PartM,
                PartL,
                Out,
                Lse,
                m_buf,
                l_buf,
                step_buf,
                core + (n_my - 1) * CORES,
                last,
                prev_lo_mask,
                core,
                sub,
                Q_LEN,
                offs_r,
                offs_512,
                H,
                M,
                SUB_M,
                ROW_TILE,
                NUM_TILES,
                HEAD_GROUPS,
                SPLITS,
                HAS_SINK,
                HAS_MULTI_Q,
            )
            al.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

        if SPLITS > 1:
            _vec_merge_splits(
                PartOut,
                PartM,
                PartL,
                Sink,
                Out,
                Lse,
                ROWS,
                Q_LEN,
                core,
                sub_id,
                offs_512,
                CORES,
                H,
                SPLITS,
                HAS_SINK,
                HAS_MULTI_Q,
            )


@triton.jit
def _interleaved_fast_tile(
    K,
    KR,
    KS,
    K_ws,
    KR_ws,
    KS_ws,
    C,
    R,
    P,
    qs_buf,
    m_buf,
    l_buf,
    alpha_buf,
    step_buf,
    i_g,
    kn2_base,
    krn2_base,
    ksn2_base,
    ws_off_g,
    c_sub_base,
    p_hi_base,
    p_lo_base,
    v_slot,
    kr0,
    kr1,
    kr2,
    ks_s0,
    ks_s1,
    ks_s2,
    ks_max_s,
    offs_8,
    offs_64,
    offs_128,
    offs_512,
    offs_r,
    t_off,
    SUB_M: tl.constexpr,
    M: tl.constexpr,
    NCHUNKS: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SMALL_CACHE: tl.constexpr,
):
    """Overlap one R=64 gather of window vg+2 with one 16-row fast softmax tile of vg.

    Preconditions guaranteed by caller: window vg is full (v_active == NCHUNKS),
    all tokens in vg are valid with no KS outlier, and all 64 indices in i_g are
    in [0, TOTAL_TOKENS).
    """
    qs_t = tle.dsa.to_tensor(
        tle.dsa.subview(qs_buf, [t_off, 0], [16, 1], [1, 1]), writable=False
    )
    m_prev_t = tle.dsa.to_tensor(
        tle.dsa.subview(m_buf, [t_off, 0], [16, 1], [1, 1]), writable=False
    )
    l_prev_t = tle.dsa.to_tensor(
        tle.dsa.subview(l_buf, [t_off, 0], [16, 1], [1, 1]), writable=False
    )
    row_c_off = c_sub_base + (t_off + offs_r)[:, None] * 128
    c0 = tl.load(C + row_c_off + offs_128[None, :])
    if HAS_ROPE:
        r0 = tl.load(R + row_c_off + offs_128[None, :])
    if NCHUNKS >= 2:
        c1 = tl.load(C + row_c_off + (M * 128 + offs_128)[None, :])
        if HAS_ROPE:
            r1 = tl.load(R + row_c_off + (M * 128 + offs_128)[None, :])
    if NCHUNKS >= 3:
        c2 = tl.load(C + row_c_off + (2 * M * 128 + offs_128)[None, :])
        if HAS_ROPE:
            r2 = tl.load(R + row_c_off + (2 * M * 128 + offs_128)[None, :])

    # Queue K and KS DMA loads for window vg+2 so PIPE_MTE2 overlaps PIPE_V softmax.
    k_g = _load_k64(K, i_g, offs_512, SMALL_CACHE)
    v_g = _load_ks64(KS, i_g, offs_8, SMALL_CACHE)
    if HAS_ROPE:
        kr_g = _load_kr64(KR, i_g, offs_64, SMALL_CACHE)

    if HAS_ROPE:
        s0 = (c0.to(tl.float32) + r0) * (qs_t * kr0)
    else:
        s0 = c0.to(tl.float32) * (qs_t * kr0)
    t_max = s0
    if NCHUNKS >= 2:
        if HAS_ROPE:
            s1 = (c1.to(tl.float32) + r1) * (qs_t * kr1)
        else:
            s1 = c1.to(tl.float32) * (qs_t * kr1)
        t_max = tl.maximum(t_max, s1, propagate_nan=tl.PropagateNan.ALL)
    if NCHUNKS >= 3:
        if HAS_ROPE:
            s2 = (c2.to(tl.float32) + r2) * (qs_t * kr2)
        else:
            s2 = c2.to(tl.float32) * (qs_t * kr2)
        t_max = tl.maximum(t_max, s2, propagate_nan=tl.PropagateNan.ALL)

    m_local = tl.max(t_max, axis=1, keep_dims=True)
    m_now = tl.maximum(m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL)
    alpha_t = tl.exp(m_prev_t - m_now)
    beta_t = tl.exp(m_local - m_now)
    l_prev_scaled = l_prev_t * alpha_t

    wh0 = tl.exp((s0 - m_local).to(tl.float16))
    t_sum_h = wh0
    p0 = _quantize_s8_rint_f16(wh0 * ks_s0)
    if NCHUNKS >= 2:
        wh1 = tl.exp((s1 - m_local).to(tl.float16))
        t_sum_h = t_sum_h + wh1
        p1 = _quantize_s8_rint_f16(wh1 * ks_s1)
    if NCHUNKS >= 3:
        wh2 = tl.exp((s2 - m_local).to(tl.float16))
        t_sum_h = t_sum_h + wh2
        p2 = _quantize_s8_rint_f16(wh2 * ks_s2)

    local_sum = tl.sum(t_sum_h.to(tl.float32), axis=1, keep_dims=True)
    l_now = l_prev_scaled + local_sum * beta_t
    inv_l_now = 1.0 / tl.maximum(l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL)
    acc_scale_t = l_prev_scaled * inv_l_now
    step_t = (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0)) * beta_t * inv_l_now

    tl.store(
        K_ws + kn2_base + (ws_off_g + offs_64)[:, None] * 512 + offs_512[None, :],
        k_g,
    )
    tl.store(
        KS_ws + ksn2_base + ws_off_g + offs_64,
        _select_ks_lane(v_g, i_g, offs_8),
    )
    if HAS_ROPE:
        tl.store(
            KR_ws + krn2_base + (ws_off_g + offs_64)[:, None] * 64 + offs_64[None, :],
            kr_g,
        )

    row_p_off = (t_off + offs_r)[:, None] * 128
    tl.store(P + p_hi_base + row_p_off + offs_128[None, :], p0)
    if NCHUNKS >= 2:
        tl.store(P + p_hi_base + row_p_off + (M * 128 + offs_128)[None, :], p1)
    if NCHUNKS >= 3:
        tl.store(P + p_hi_base + row_p_off + (2 * M * 128 + offs_128)[None, :], p2)

    lo_hit = tl.full((), 0, dtype=tl.int32)
    if tl.min(l_now) < FAST_L_SUM_THRESHOLD:
        lo_hit = tl.full((), 1, dtype=tl.int32)
        sc0 = tl.load(C + row_c_off + offs_128[None, :]).to(tl.float32)
        if HAS_ROPE:
            sc0 = sc0 + tl.load(R + row_c_off + offs_128[None, :])
        wf0 = tl.exp(sc0 * (qs_t * kr0) - m_local)
        rf0 = wf0 * kr0
        t_sum_f = wf0
        peak_f = rf0
        if NCHUNKS >= 2:
            sc1 = tl.load(C + row_c_off + (M * 128 + offs_128)[None, :]).to(tl.float32)
            if HAS_ROPE:
                sc1 = sc1 + tl.load(R + row_c_off + (M * 128 + offs_128)[None, :])
            wf1 = tl.exp(sc1 * (qs_t * kr1) - m_local)
            rf1 = wf1 * kr1
            t_sum_f = t_sum_f + wf1
            peak_f = tl.maximum(peak_f, rf1, propagate_nan=tl.PropagateNan.ALL)
        if NCHUNKS >= 3:
            sc2 = tl.load(C + row_c_off + (2 * M * 128 + offs_128)[None, :]).to(
                tl.float32
            )
            if HAS_ROPE:
                sc2 = sc2 + tl.load(R + row_c_off + (2 * M * 128 + offs_128)[None, :])
            wf2 = tl.exp(sc2 * (qs_t * kr2) - m_local)
            rf2 = wf2 * kr2
            t_sum_f = t_sum_f + wf2
            peak_f = tl.maximum(peak_f, rf2, propagate_nan=tl.PropagateNan.ALL)
        l_now = l_prev_scaled + tl.sum(t_sum_f, axis=1, keep_dims=True) * beta_t
        pk_t = tl.max(peak_f, axis=1, keep_dims=True)
        inv_pk = tl.where(pk_t > 0.0, 127.0 / tl.maximum(pk_t, 1.0e-30), 0.0)
        inv_l_now = 1.0 / tl.maximum(l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL)
        acc_scale_t = l_prev_scaled * inv_l_now
        step_t = (pk_t * (DEQ_INV_SCALE_FP16 / 127.0)) * beta_t * inv_l_now
        qf0 = rf0 * inv_pk
        qh0 = _quantize_s8_rint(qf0)
        tl.store(P + p_hi_base + row_p_off + offs_128[None, :], qh0)
        tl.store(
            P + p_lo_base + row_p_off + offs_128[None, :],
            _quantize_s8_rint((qf0 - qh0.to(tl.float32)) * 127.0),
        )
        if NCHUNKS >= 2:
            qf1 = rf1 * inv_pk
            qh1 = _quantize_s8_rint(qf1)
            tl.store(P + p_hi_base + row_p_off + (M * 128 + offs_128)[None, :], qh1)
            tl.store(
                P + p_lo_base + row_p_off + (M * 128 + offs_128)[None, :],
                _quantize_s8_rint((qf1 - qh1.to(tl.float32)) * 127.0),
            )
        if NCHUNKS >= 3:
            qf2 = rf2 * inv_pk
            qh2 = _quantize_s8_rint(qf2)
            tl.store(P + p_hi_base + row_p_off + (2 * M * 128 + offs_128)[None, :], qh2)
            tl.store(
                P + p_lo_base + row_p_off + (2 * M * 128 + offs_128)[None, :],
                _quantize_s8_rint((qf2 - qh2.to(tl.float32)) * 127.0),
            )

    tle.dsa.to_buffer(
        m_now, bind_buffer=tle.dsa.subview(m_buf, [t_off, 0], [16, 1], [1, 1])
    )
    tle.dsa.to_buffer(
        l_now, bind_buffer=tle.dsa.subview(l_buf, [t_off, 0], [16, 1], [1, 1])
    )
    tle.dsa.to_buffer(
        acc_scale_t,
        bind_buffer=tle.dsa.subview(
            alpha_buf, [v_slot * SUB_M + t_off, 0], [16, 1], [1, 1]
        ),
    )
    tle.dsa.to_buffer(
        step_t,
        bind_buffer=tle.dsa.subview(
            step_buf, [v_slot * SUB_M + t_off, 0], [16, 1], [1, 1]
        ),
    )
    return lo_hit


@triton.jit(
    do_not_specialize=[
        "ROWS",
        "Q_LEN",
        "TOTAL_TOKENS",
        "TOPK",
        "MAX_STEPS_PER_CORE",
        "CORES",
    ]
)
def sparse_window_pipeline(
    Q,
    QR,
    K,
    KR,
    QS,
    KS,
    Indices,
    TopkLen,
    Sink,
    K_ws,
    KR_ws,
    KS_ws,
    C,
    R,
    P,
    PV_h,
    Flags,
    PartOut,
    PartM,
    PartL,
    Out,
    Lse,
    ROWS,
    Q_LEN,
    TOTAL_TOKENS,
    TOPK,
    MAX_STEPS_PER_CORE,
    CORES,
    SCALE: tl.constexpr,
    H: tl.constexpr,
    M: tl.constexpr,
    NCHUNKS: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_TOPK_LEN: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_MULTI_Q: tl.constexpr,
    SMALL_CACHE: tl.constexpr,
):
    G_TOKENS: tl.constexpr = NCHUNKS * 128
    HEAD_GROUPS: tl.constexpr = H // M
    SUB_M: tl.constexpr = M // 2
    ROW_TILE: tl.constexpr = 16 if SUB_M >= 16 else 8
    NUM_TILES: tl.constexpr = SUB_M // ROW_TILE
    INTERLEAVE: tl.constexpr = M == 64

    core = tl.program_id(0)
    base_tasks = ROWS * HEAD_GROUPS
    total_tasks = base_tasks * SPLITS
    flag_core_base = core.to(tl.int64) * MAX_STEPS_PER_CORE.to(tl.int64)

    with al.scope(core_mode="cube"):
        k0_l1 = tle.dsa.alloc([NCHUNKS, 16, 128, 32], tl.int8, tle.dsa.ascend.L1)
        k1_l1 = tle.dsa.alloc([NCHUNKS, 16, 128, 32], tl.int8, tle.dsa.ascend.L1)
        q_l1 = tle.dsa.alloc([16, M, 32], tl.int8, tle.dsa.ascend.L1)
        if HAS_ROPE:
            qr_l1 = tle.dsa.alloc([4, M, 16], tl.bfloat16, tle.dsa.ascend.L1)
        else:
            qr_l1 = q_l1

        c_step = tl.full((), 0, dtype=tl.int64)
        for c_task in tl.range(core, total_tasks, CORES, disable_licm=True):
            if SPLITS > 1:
                c_base_task = c_task // SPLITS
                c_split = c_task % SPLITS
            else:
                c_base_task = c_task
                c_split = 0
            c_row = c_base_task // HEAD_GROUPS
            c_head = (c_base_task % HEAD_GROUPS) * M

            if HAS_TOPK_LEN:
                c_req_len = tl.minimum(tl.maximum(tl.load(TopkLen + c_row), 0), TOPK)
            else:
                c_req_len = TOPK

            if SPLITS > 1:
                c_chunks = tl.cdiv(c_req_len, 128)
                c_s_start = tl.minimum(
                    ((c_chunks * c_split) // SPLITS) * 128, c_req_len
                )
                c_s_end = tl.minimum(
                    ((c_chunks * (c_split + 1)) // SPLITS) * 128, c_req_len
                )
                c_tokens = c_s_end - c_s_start
            else:
                c_tokens = c_req_len

            c_groups = tl.cdiv(c_tokens, G_TOKENS)
            if c_groups > 0:
                q_row_off = c_row.to(tl.int64) * H + c_head
                _cube_load_q(Q, QR, q_l1, qr_l1, q_row_off, M, HAS_ROPE)

                _sync_vc_g3(0, True)
                c_k0 = (core * 3).to(tl.int64)
                c_slot0 = (core * 2).to(tl.int64)
                active0 = tl.minimum(NCHUNKS, tl.cdiv(c_tokens, 128))
                _cube_qk_dispatch(
                    q_l1,
                    qr_l1,
                    k0_l1,
                    K_ws,
                    KR_ws,
                    C,
                    R,
                    c_k0 * (G_TOKENS * 512),
                    c_k0 * (G_TOKENS * 64),
                    c_slot0 * (M * G_TOKENS),
                    active0,
                    M,
                    HAS_ROPE,
                    NCHUNKS,
                )
                _sync_cv(0, 0, False)

                c_k3_n = tl.full((), 1, dtype=tl.int32)
                for cg in tl.range(0, c_groups, disable_licm=True):
                    c_slot = cg & 1
                    if cg + 1 < c_groups:
                        c_nxt = 1 - c_slot
                        _sync_vc_g3(c_k3_n, True)
                        c_kn = (core * 3 + c_k3_n).to(tl.int64)
                        c_slot_n = (core * 2 + c_nxt).to(tl.int64)
                        active_n = tl.minimum(
                            NCHUNKS, tl.cdiv(c_tokens - (cg + 1) * G_TOKENS, 128)
                        )
                        if c_slot == 0:
                            _cube_qk_dispatch(
                                q_l1,
                                qr_l1,
                                k1_l1,
                                K_ws,
                                KR_ws,
                                C,
                                R,
                                c_kn * (G_TOKENS * 512),
                                c_kn * (G_TOKENS * 64),
                                c_slot_n * (M * G_TOKENS),
                                active_n,
                                M,
                                HAS_ROPE,
                                NCHUNKS,
                            )
                        else:
                            _cube_qk_dispatch(
                                q_l1,
                                qr_l1,
                                k0_l1,
                                K_ws,
                                KR_ws,
                                C,
                                R,
                                c_kn * (G_TOKENS * 512),
                                c_kn * (G_TOKENS * 64),
                                c_slot_n * (M * G_TOKENS),
                                active_n,
                                M,
                                HAS_ROPE,
                                NCHUNKS,
                            )
                        _sync_cv(c_nxt, 0, False)
                        c_k3_n = tl.where(c_k3_n == 2, 0, c_k3_n + 1)

                    _sync_vc_p(c_slot, True)
                    c_f_off = (flag_core_base + c_step) * FLAG_SLOT_I32
                    f0 = tl.load(Flags + c_f_off)
                    f1 = tl.load(Flags + c_f_off + FLAG_SUB_I32)
                    c_step += 1
                    need_lo = (f0 | f1) != 0
                    c_slot_idx = (core * 2 + c_slot).to(tl.int64)
                    active_c = tl.minimum(
                        NCHUNKS, tl.cdiv(c_tokens - cg * G_TOKENS, 128)
                    )
                    p_hi_ptr = P + c_slot_idx * (2 * M * G_TOKENS)
                    p_lo_ptr = p_hi_ptr + M * G_TOKENS
                    pv_hi_ptr = PV_h + c_slot_idx * (2 * M * 512)
                    pv_lo_ptr = pv_hi_ptr + M * 512

                    if c_slot == 0:
                        _cube_pv_dispatch(
                            p_hi_ptr, pv_hi_ptr, k0_l1, active_c, M, NCHUNKS
                        )
                        if need_lo:
                            _cube_pv_dispatch(
                                p_lo_ptr, pv_lo_ptr, k0_l1, active_c, M, NCHUNKS
                            )
                    else:
                        _cube_pv_dispatch(
                            p_hi_ptr, pv_hi_ptr, k1_l1, active_c, M, NCHUNKS
                        )
                        if need_lo:
                            _cube_pv_dispatch(
                                p_lo_ptr, pv_lo_ptr, k1_l1, active_c, M, NCHUNKS
                            )
                    _sync_cv(c_slot, 2, False)

                al.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

    with al.scope(core_mode="vector"):
        sub_id = al.sub_vec_id()
        sub = sub_id * SUB_M
        offs_8 = tl.arange(0, 8)
        offs_64 = tl.arange(0, 64)
        offs_128 = tl.arange(0, 128)
        offs_512 = tl.arange(0, 512)
        offs_r = tl.arange(0, ROW_TILE)
        offs_sub = tl.arange(0, SUB_M)

        ks_buf = tle.dsa.alloc([NCHUNKS, 128], tl.float32, tle.dsa.ascend.UB)
        acc_buf = tle.dsa.alloc([SUB_M, 512], tl.float16, tle.dsa.ascend.UB)
        qs_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        m_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        l_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        alpha_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        step_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)

        v_step = tl.full((), 0, dtype=tl.int64)
        for v_task in tl.range(core, total_tasks, CORES, disable_licm=True):
            if SPLITS > 1:
                v_base_task = v_task // SPLITS
                v_split = v_task % SPLITS
            else:
                v_base_task = v_task
                v_split = 0
            v_row = v_base_task // HEAD_GROUPS
            v_head = (v_base_task % HEAD_GROUPS) * M
            h_sub = v_head + sub
            row_base = v_row.to(tl.int64) * H + h_sub
            ind_base = v_row.to(tl.int64) * TOPK

            if HAS_TOPK_LEN:
                v_req_len = tl.minimum(tl.maximum(tl.load(TopkLen + v_row), 0), TOPK)
            else:
                v_req_len = TOPK

            if SPLITS > 1:
                v_chunks = tl.cdiv(v_req_len, 128)
                v_s_start = tl.minimum(
                    ((v_chunks * v_split) // SPLITS) * 128, v_req_len
                )
                v_s_end = tl.minimum(
                    ((v_chunks * (v_split + 1)) // SPLITS) * 128, v_req_len
                )
            else:
                v_s_start = 0
                v_s_end = v_req_len

            v_tokens = v_s_end - v_s_start
            v_groups = tl.cdiv(v_tokens, G_TOKENS)

            if v_groups == 0:
                if SPLITS > 1:
                    ps_base = (v_row.to(tl.int64) * SPLITS + v_split) * H + h_sub
                    tl.store(
                        PartM + ps_base + offs_sub,
                        tl.full((SUB_M,), -float("inf"), dtype=tl.float32),
                    )
                    tl.store(
                        PartL + ps_base + offs_sub,
                        tl.zeros((SUB_M,), dtype=tl.float32),
                    )
                    for t in tl.static_range(NUM_TILES):
                        p_r = ps_base + t * ROW_TILE + offs_r
                        tl.store(
                            PartOut + p_r[:, None] * 512 + offs_512[None, :],
                            tl.zeros((ROW_TILE, 512), dtype=tl.float16),
                        )
                else:
                    if HAS_MULTI_Q:
                        b_idx = (v_row // Q_LEN).to(tl.int64)
                        q_idx = (v_row % Q_LEN).to(tl.int64)
                        lse_off = (b_idx * H + h_sub + offs_sub) * Q_LEN + q_idx
                    else:
                        lse_off = row_base + offs_sub
                    tl.store(
                        Lse + lse_off,
                        tl.full((SUB_M,), float("inf"), dtype=tl.float32),
                    )
                    for t in tl.static_range(NUM_TILES):
                        r_idx = row_base + t * ROW_TILE + offs_r
                        tl.store(
                            Out + r_idx[:, None] * 512 + offs_512[None, :],
                            tl.zeros((ROW_TILE, 512), dtype=tl.bfloat16),
                        )
            else:
                qs_all = tl.load(QS + row_base + offs_sub) * SCALE
                tle.dsa.to_buffer(qs_all.reshape(SUB_M, 1), bind_buffer=qs_buf)
                tle.dsa.to_buffer(
                    tl.full((SUB_M, 1), -float("inf"), dtype=tl.float32),
                    bind_buffer=m_buf,
                )
                tle.dsa.to_buffer(
                    tl.zeros((SUB_M, 1), dtype=tl.float32), bind_buffer=l_buf
                )
                # Keep prologue as a 1..2-iter loop so _vec_gather_window is inlined once.
                init_g = tl.minimum(2, v_groups)
                for pg in range(0, init_g):
                    v_kp = (core * 3 + pg).to(tl.int64)
                    v_slot4_p = (core * 4 + pg).to(tl.int64)
                    _vec_gather_window(
                        K,
                        KR,
                        KS,
                        Indices,
                        K_ws,
                        KR_ws,
                        KS_ws,
                        ind_base,
                        v_kp * (G_TOKENS * 512),
                        v_kp * (G_TOKENS * 64),
                        v_slot4_p * G_TOKENS,
                        v_s_start + pg * G_TOKENS,
                        v_s_end,
                        TOTAL_TOKENS,
                        sub_id,
                        offs_8,
                        offs_64,
                        offs_512,
                        HAS_ROPE,
                        NCHUNKS,
                        SMALL_CACHE,
                    )
                    _sync_vc_g3(pg, False)

                prev_lo_mask = tl.full((), 0, dtype=tl.int32)
                v_k3_n2 = tl.full((), 2, dtype=tl.int32)
                for vg in tl.range(0, v_groups, disable_licm=True):
                    v_slot = vg & 1
                    v_prev = 1 - v_slot
                    v_slot4 = vg & 3
                    has_nxt2 = vg + 2 < v_groups
                    n2_pos = v_s_start + (vg + 2) * G_TOKENS
                    v_kn2 = (core * 3 + v_k3_n2).to(tl.int64)
                    v_ks4_n2 = (core * 4 + ((vg + 2) & 3)).to(tl.int64)

                    # Wait for Cube QK(vg); transitively guarantees Cube finished
                    # reading K_ws[(vg-1)%3] == K_ws[(vg+2)%3] into L1.
                    _sync_cv(v_slot, 0, True)

                    v_active = tl.minimum(
                        NCHUNKS, tl.cdiv(v_tokens - vg * G_TOKENS, 128)
                    )
                    ks_ws_base = (core * 4 + v_slot4).to(tl.int64) * G_TOKENS
                    ks_max_v = tl.zeros((1, 128), dtype=tl.float32)
                    ks_min_v = tl.full((1, 128), 1.0, dtype=tl.float32)
                    ks_sum_v = tl.zeros((1, 128), dtype=tl.float32)
                    for ch in tl.static_range(0, NCHUNKS):
                        if ch < v_active:
                            ks_raw = tl.load(KS_ws + ks_ws_base + ch * 128 + offs_128)[
                                None, :
                            ]
                            tle.dsa.to_buffer(
                                ks_raw,
                                bind_buffer=tle.dsa.subview(
                                    ks_buf, [ch, 0], [1, 128], [1, 1]
                                ),
                            )
                            ks_min_v = tl.minimum(
                                ks_min_v, ks_raw, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_pos = tl.maximum(
                                ks_raw, 0.0, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_max_v = tl.maximum(
                                ks_max_v, ks_pos, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_sum_v += ks_pos
                        else:
                            tle.dsa.to_buffer(
                                tl.full((1, 128), -1.0, dtype=tl.float32),
                                bind_buffer=tle.dsa.subview(
                                    ks_buf, [ch, 0], [1, 128], [1, 1]
                                ),
                            )

                    ks_max_s = tl.max(ks_max_v)
                    ks_sum_s = tl.sum(ks_sum_v)
                    all_active_valid = tl.min(ks_min_v) >= 0.0
                    active_tok_f = (v_active * 128).to(tl.float32)
                    ks_outlier = (ks_max_s * active_tok_f) > (4.0 * ks_sum_s)

                    v_slot_idx = (core * 2 + v_slot).to(tl.int64)
                    c_sub_base = v_slot_idx * (M * G_TOKENS) + sub * 128
                    p_hi_base = v_slot_idx * (2 * M * G_TOKENS) + sub * 128
                    p_lo_base = p_hi_base + M * G_TOKENS

                    ks_inv_max = 127.0 / tl.maximum(
                        ks_max_s, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                    )
                    kr0 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [0, 0], [1, 128], [1, 1]),
                        writable=False,
                    )
                    if NCHUNKS >= 2:
                        kr1 = tle.dsa.to_tensor(
                            tle.dsa.subview(ks_buf, [1, 0], [1, 128], [1, 1]),
                            writable=False,
                        )
                    else:
                        kr1 = kr0
                    if NCHUNKS >= 3:
                        kr2 = tle.dsa.to_tensor(
                            tle.dsa.subview(ks_buf, [2, 0], [1, 128], [1, 1]),
                            writable=False,
                        )
                    else:
                        kr2 = kr0

                    sub_lo_mask = tl.full((), 0, dtype=tl.int32)
                    use_fast_win = all_active_valid & (not ks_outlier)
                    softmax_done = tl.full((), False, dtype=tl.int1)
                    gathered_nxt2 = tl.full((), False, dtype=tl.int1)
                    need_ch2_gather = tl.full((), False, dtype=tl.int1)

                    if INTERLEAVE:
                        if use_fast_win & has_nxt2 & (v_s_end - n2_pos >= G_TOKENS):
                            sub_off_g = sub_id * 64
                            ig0 = tl.load(
                                Indices + ind_base + n2_pos + sub_off_g + offs_64
                            )
                            ig1 = tl.load(
                                Indices + ind_base + n2_pos + 128 + sub_off_g + offs_64
                            )
                            lo_g = tl.minimum(ig0, ig1)
                            hi_g = tl.maximum(ig0, ig1)
                            if NCHUNKS >= 3:
                                ig2_chk = tl.load(
                                    Indices
                                    + ind_base
                                    + n2_pos
                                    + 256
                                    + sub_off_g
                                    + offs_64
                                )
                                lo_g = tl.minimum(lo_g, ig2_chk)
                                hi_g = tl.maximum(hi_g, ig2_chk)
                            if (tl.min(lo_g, axis=0) >= 0) & (
                                tl.max(hi_g, axis=0) < TOTAL_TOKENS
                            ):
                                ks_s0 = (kr0 * ks_inv_max).to(tl.float16)
                                ks_s1 = (kr1 * ks_inv_max).to(tl.float16)
                                ks_s2 = (
                                    (kr2 * ks_inv_max).to(tl.float16)
                                    if NCHUNKS >= 3
                                    else ks_s0
                                )
                                kn2_b = v_kn2 * (G_TOKENS * 512)
                                krn2_b = v_kn2 * (G_TOKENS * 64)
                                ksn2_b = v_ks4_n2 * G_TOKENS
                                # Keep as a dynamic 2-iter loop to halve inlined IR and
                                # cut BiShengIR compile time without hurting overlap.
                                for it in range(2):
                                    ig_t = tl.load(
                                        Indices
                                        + ind_base
                                        + n2_pos
                                        + it * 128
                                        + sub_off_g
                                        + offs_64
                                    )
                                    bit_t = _interleaved_fast_tile(
                                        K,
                                        KR,
                                        KS,
                                        K_ws,
                                        KR_ws,
                                        KS_ws,
                                        C,
                                        R,
                                        P,
                                        qs_buf,
                                        m_buf,
                                        l_buf,
                                        alpha_buf,
                                        step_buf,
                                        ig_t,
                                        kn2_b,
                                        krn2_b,
                                        ksn2_b,
                                        it * 128 + sub_off_g,
                                        c_sub_base,
                                        p_hi_base,
                                        p_lo_base,
                                        v_slot,
                                        kr0,
                                        kr1,
                                        kr2,
                                        ks_s0,
                                        ks_s1,
                                        ks_s2,
                                        ks_max_s,
                                        offs_8,
                                        offs_64,
                                        offs_128,
                                        offs_512,
                                        offs_r,
                                        it * 16,
                                        SUB_M,
                                        M,
                                        NCHUNKS,
                                        HAS_ROPE,
                                        SMALL_CACHE,
                                    )
                                    sub_lo_mask = sub_lo_mask | (bit_t << it)
                                softmax_done = tl.full((), True, dtype=tl.int1)
                                if NCHUNKS == 2:
                                    gathered_nxt2 = tl.full((), True, dtype=tl.int1)
                                else:
                                    need_ch2_gather = tl.full((), True, dtype=tl.int1)

                    if (not softmax_done) & use_fast_win:
                        ks_s0 = (kr0 * ks_inv_max).to(tl.float16)
                        if NCHUNKS >= 2:
                            ks_s1 = (
                                tl.maximum(kr1, 0.0, propagate_nan=tl.PropagateNan.ALL)
                                * ks_inv_max
                            ).to(tl.float16)
                        if NCHUNKS >= 3:
                            ks_s2 = (
                                tl.maximum(kr2, 0.0, propagate_nan=tl.PropagateNan.ALL)
                                * ks_inv_max
                            ).to(tl.float16)

                        for t in range(NUM_TILES):
                            t_off = t * ROW_TILE
                            qs_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            m_prev_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            l_prev_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            row_c_off = c_sub_base + (t_off + offs_r)[:, None] * 128

                            c0 = tl.load(C + row_c_off + offs_128[None, :])
                            if HAS_ROPE:
                                r0 = tl.load(R + row_c_off + offs_128[None, :])
                            if NCHUNKS >= 2:
                                if v_active >= 2:
                                    c1 = tl.load(
                                        C + row_c_off + (M * 128 + offs_128)[None, :]
                                    )
                                    if HAS_ROPE:
                                        r1 = tl.load(
                                            R
                                            + row_c_off
                                            + (M * 128 + offs_128)[None, :]
                                        )
                                else:
                                    c1 = tl.zeros((ROW_TILE, 128), dtype=tl.int32)
                                    if HAS_ROPE:
                                        r1 = tl.zeros((ROW_TILE, 128), dtype=tl.float32)
                            if HAS_ROPE:
                                s0 = (c0.to(tl.float32) + r0) * (qs_t * kr0)
                            else:
                                s0 = c0.to(tl.float32) * (qs_t * kr0)
                            t_max = s0

                            if NCHUNKS >= 3:
                                if v_active >= 3:
                                    c2 = tl.load(
                                        C
                                        + row_c_off
                                        + (2 * M * 128 + offs_128)[None, :]
                                    )
                                    if HAS_ROPE:
                                        r2 = tl.load(
                                            R
                                            + row_c_off
                                            + (2 * M * 128 + offs_128)[None, :]
                                        )
                                else:
                                    c2 = tl.zeros((ROW_TILE, 128), dtype=tl.int32)
                                    if HAS_ROPE:
                                        r2 = tl.zeros((ROW_TILE, 128), dtype=tl.float32)
                            if NCHUNKS >= 2:
                                if v_active >= 2:
                                    if HAS_ROPE:
                                        s1 = (c1.to(tl.float32) + r1) * (qs_t * kr1)
                                    else:
                                        s1 = c1.to(tl.float32) * (qs_t * kr1)
                                    t_max = tl.maximum(
                                        t_max, s1, propagate_nan=tl.PropagateNan.ALL
                                    )
                                else:
                                    s1 = tl.full(
                                        (ROW_TILE, 128),
                                        -float("inf"),
                                        dtype=tl.float32,
                                    )
                            if NCHUNKS >= 3:
                                if v_active >= 3:
                                    if HAS_ROPE:
                                        s2 = (c2.to(tl.float32) + r2) * (qs_t * kr2)
                                    else:
                                        s2 = c2.to(tl.float32) * (qs_t * kr2)
                                    t_max = tl.maximum(
                                        t_max, s2, propagate_nan=tl.PropagateNan.ALL
                                    )
                                else:
                                    s2 = tl.full(
                                        (ROW_TILE, 128),
                                        -float("inf"),
                                        dtype=tl.float32,
                                    )

                            m_local = tl.max(t_max, axis=1, keep_dims=True)
                            m_now = tl.maximum(
                                m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL
                            )
                            alpha_t = tl.exp(m_prev_t - m_now)
                            beta_t = tl.exp(m_local - m_now)
                            l_prev_scaled = l_prev_t * alpha_t

                            row_p_off = (t_off + offs_r)[:, None] * 128
                            wh0 = tl.exp((s0 - m_local).to(tl.float16))
                            t_sum_h = wh0
                            tl.store(
                                P + p_hi_base + row_p_off + offs_128[None, :],
                                _quantize_s8_rint_f16(wh0 * ks_s0),
                            )
                            if NCHUNKS >= 2:
                                if v_active >= 2:
                                    wh1 = tl.exp((s1 - m_local).to(tl.float16))
                                    t_sum_h = t_sum_h + wh1
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (M * 128 + offs_128)[None, :],
                                        _quantize_s8_rint_f16(wh1 * ks_s1),
                                    )
                            if NCHUNKS >= 3:
                                if v_active >= 3:
                                    wh2 = tl.exp((s2 - m_local).to(tl.float16))
                                    t_sum_h = t_sum_h + wh2
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (2 * M * 128 + offs_128)[None, :],
                                        _quantize_s8_rint_f16(wh2 * ks_s2),
                                    )

                            local_sum = tl.sum(
                                t_sum_h.to(tl.float32), axis=1, keep_dims=True
                            )
                            l_now = l_prev_scaled + local_sum * beta_t
                            inv_l_now = 1.0 / tl.maximum(
                                l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                            )
                            acc_scale_t = l_prev_scaled * inv_l_now
                            step_t = (
                                (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0))
                                * beta_t
                                * inv_l_now
                            )

                            if tl.min(l_now) < FAST_L_SUM_THRESHOLD:
                                sub_lo_mask = sub_lo_mask | (1 << t)
                                sc0 = tl.load(C + row_c_off + offs_128[None, :]).to(
                                    tl.float32
                                )
                                if HAS_ROPE:
                                    sc0 = sc0 + tl.load(
                                        R + row_c_off + offs_128[None, :]
                                    )
                                wf0 = tl.exp(sc0 * (qs_t * kr0) - m_local)
                                rf0 = wf0 * kr0
                                t_sum_f = wf0
                                peak_f = rf0
                                if NCHUNKS >= 2:
                                    if v_active >= 2:
                                        sc1 = tl.load(
                                            C
                                            + row_c_off
                                            + (M * 128 + offs_128)[None, :]
                                        ).to(tl.float32)
                                        if HAS_ROPE:
                                            sc1 = sc1 + tl.load(
                                                R
                                                + row_c_off
                                                + (M * 128 + offs_128)[None, :]
                                            )
                                        wf1 = tl.exp(sc1 * (qs_t * kr1) - m_local)
                                        rf1 = wf1 * kr1
                                        t_sum_f = t_sum_f + wf1
                                        peak_f = tl.maximum(
                                            peak_f,
                                            rf1,
                                            propagate_nan=tl.PropagateNan.ALL,
                                        )
                                    else:
                                        rf1 = tl.zeros(
                                            (ROW_TILE, 128), dtype=tl.float32
                                        )
                                if NCHUNKS >= 3:
                                    if v_active >= 3:
                                        sc2 = tl.load(
                                            C
                                            + row_c_off
                                            + (2 * M * 128 + offs_128)[None, :]
                                        ).to(tl.float32)
                                        if HAS_ROPE:
                                            sc2 = sc2 + tl.load(
                                                R
                                                + row_c_off
                                                + (2 * M * 128 + offs_128)[None, :]
                                            )
                                        wf2 = tl.exp(sc2 * (qs_t * kr2) - m_local)
                                        rf2 = wf2 * kr2
                                        t_sum_f = t_sum_f + wf2
                                        peak_f = tl.maximum(
                                            peak_f,
                                            rf2,
                                            propagate_nan=tl.PropagateNan.ALL,
                                        )
                                    else:
                                        rf2 = tl.zeros(
                                            (ROW_TILE, 128), dtype=tl.float32
                                        )
                                l_now = (
                                    l_prev_scaled
                                    + tl.sum(t_sum_f, axis=1, keep_dims=True) * beta_t
                                )
                                pk_t = tl.max(peak_f, axis=1, keep_dims=True)
                                inv_pk = tl.where(
                                    pk_t > 0.0,
                                    127.0 / tl.maximum(pk_t, 1.0e-30),
                                    0.0,
                                )
                                inv_l_now = 1.0 / tl.maximum(
                                    l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                acc_scale_t = l_prev_scaled * inv_l_now
                                step_t = (
                                    (pk_t * (DEQ_INV_SCALE_FP16 / 127.0))
                                    * beta_t
                                    * inv_l_now
                                )
                                qf0 = rf0 * inv_pk
                                qh0 = _quantize_s8_rint(qf0)
                                tl.store(
                                    P + p_hi_base + row_p_off + offs_128[None, :], qh0
                                )
                                tl.store(
                                    P + p_lo_base + row_p_off + offs_128[None, :],
                                    _quantize_s8_rint(
                                        (qf0 - qh0.to(tl.float32)) * 127.0
                                    ),
                                )
                                if NCHUNKS >= 2:
                                    if v_active >= 2:
                                        qf1 = rf1 * inv_pk
                                        qh1 = _quantize_s8_rint(qf1)
                                        tl.store(
                                            P
                                            + p_hi_base
                                            + row_p_off
                                            + (M * 128 + offs_128)[None, :],
                                            qh1,
                                        )
                                        tl.store(
                                            P
                                            + p_lo_base
                                            + row_p_off
                                            + (M * 128 + offs_128)[None, :],
                                            _quantize_s8_rint(
                                                (qf1 - qh1.to(tl.float32)) * 127.0
                                            ),
                                        )
                                if NCHUNKS >= 3:
                                    if v_active >= 3:
                                        qf2 = rf2 * inv_pk
                                        qh2 = _quantize_s8_rint(qf2)
                                        tl.store(
                                            P
                                            + p_hi_base
                                            + row_p_off
                                            + (2 * M * 128 + offs_128)[None, :],
                                            qh2,
                                        )
                                        tl.store(
                                            P
                                            + p_lo_base
                                            + row_p_off
                                            + (2 * M * 128 + offs_128)[None, :],
                                            _quantize_s8_rint(
                                                (qf2 - qh2.to(tl.float32)) * 127.0
                                            ),
                                        )

                            tle.dsa.to_buffer(
                                m_now,
                                bind_buffer=tle.dsa.subview(
                                    m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                l_now,
                                bind_buffer=tle.dsa.subview(
                                    l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                acc_scale_t,
                                bind_buffer=tle.dsa.subview(
                                    alpha_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                            tle.dsa.to_buffer(
                                step_t,
                                bind_buffer=tle.dsa.subview(
                                    step_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                    elif not softmax_done:
                        v0 = kr0 >= 0.0
                        ks0 = tl.where(v0, kr0, 0.0)
                        if NCHUNKS >= 2:
                            v1 = kr1 >= 0.0
                            ks1 = tl.where(v1, kr1, 0.0)
                        if NCHUNKS >= 3:
                            v2 = kr2 >= 0.0
                            ks2 = tl.where(v2, kr2, 0.0)
                        for t in range(NUM_TILES):
                            t_off = t * ROW_TILE
                            qs_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            m_prev_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            l_prev_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            row_c_off = c_sub_base + (t_off + offs_r)[:, None] * 128

                            g0 = tl.load(C + row_c_off + offs_128[None, :]).to(
                                tl.float32
                            )
                            if HAS_ROPE:
                                g0 = g0 + tl.load(R + row_c_off + offs_128[None, :])
                            s0 = tl.where(v0, g0 * (qs_t * ks0), -float("inf"))
                            t_max = s0
                            if NCHUNKS >= 2:
                                if v_active >= 2:
                                    g1 = tl.load(
                                        C + row_c_off + (M * 128 + offs_128)[None, :]
                                    ).to(tl.float32)
                                    if HAS_ROPE:
                                        g1 = g1 + tl.load(
                                            R
                                            + row_c_off
                                            + (M * 128 + offs_128)[None, :]
                                        )
                                    s1 = tl.where(v1, g1 * (qs_t * ks1), -float("inf"))
                                else:
                                    s1 = tl.full(
                                        (ROW_TILE, 128),
                                        -float("inf"),
                                        dtype=tl.float32,
                                    )
                                t_max = tl.maximum(
                                    t_max, s1, propagate_nan=tl.PropagateNan.ALL
                                )
                            if NCHUNKS >= 3:
                                if v_active >= 3:
                                    g2 = tl.load(
                                        C
                                        + row_c_off
                                        + (2 * M * 128 + offs_128)[None, :]
                                    ).to(tl.float32)
                                    if HAS_ROPE:
                                        g2 = g2 + tl.load(
                                            R
                                            + row_c_off
                                            + (2 * M * 128 + offs_128)[None, :]
                                        )
                                    s2 = tl.where(v2, g2 * (qs_t * ks2), -float("inf"))
                                else:
                                    s2 = tl.full(
                                        (ROW_TILE, 128),
                                        -float("inf"),
                                        dtype=tl.float32,
                                    )
                                t_max = tl.maximum(
                                    t_max, s2, propagate_nan=tl.PropagateNan.ALL
                                )

                            m_local = tl.max(t_max, axis=1, keep_dims=True)
                            safe_local = tl.where(m_local > -float("inf"), m_local, 0.0)
                            if vg == 0:
                                m_now = m_local
                                beta_t = tl.where(m_local > -float("inf"), 1.0, 0.0)
                                l_prev_scaled = tl.zeros(
                                    (ROW_TILE, 1), dtype=tl.float32
                                )
                            else:
                                m_now = tl.maximum(
                                    m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL
                                )
                                safe_now = tl.where(m_now > -float("inf"), m_now, 0.0)
                                alpha_t = tl.exp(m_prev_t - safe_now)
                                beta_t = tl.exp(m_local - safe_now)
                                l_prev_scaled = l_prev_t * alpha_t

                            w0 = tl.exp(s0 - safe_local)
                            t_sum = w0
                            rk0 = w0 * ks0
                            high_t = rk0
                            if NCHUNKS >= 2:
                                w1 = tl.exp(s1 - safe_local)
                                t_sum = t_sum + w1
                                rk1 = w1 * ks1
                                high_t = tl.maximum(
                                    high_t, rk1, propagate_nan=tl.PropagateNan.ALL
                                )
                            if NCHUNKS >= 3:
                                w2 = tl.exp(s2 - safe_local)
                                t_sum = t_sum + w2
                                rk2 = w2 * ks2
                                high_t = tl.maximum(
                                    high_t, rk2, propagate_nan=tl.PropagateNan.ALL
                                )

                            local_sum = tl.sum(t_sum, axis=1, keep_dims=True)
                            l_now = (
                                local_sum
                                if vg == 0
                                else (l_prev_scaled + local_sum * beta_t)
                            )
                            has_any = tl.max(local_sum) > 0.0
                            tile_need_lo = has_any & (
                                ks_outlier
                                | (tl.min(l_now) < FAST_L_SUM_THRESHOLD)
                                | (tl.max(local_sum) <= 64.0)
                            )
                            sub_lo_mask = sub_lo_mask | (
                                tl.where(tile_need_lo, 1, 0).to(tl.int32) << t
                            )

                            peak_t = tl.max(high_t, axis=1, keep_dims=True)
                            inv_step = tl.where(
                                peak_t > 0.0,
                                127.0 / tl.maximum(peak_t, 1.0e-30),
                                0.0,
                            )
                            inv_l_now = tl.where(
                                l_now > 0.0,
                                1.0 / tl.maximum(l_now, 1.0e-30),
                                0.0,
                            )
                            acc_scale_t = l_prev_scaled * inv_l_now
                            step_t = (
                                (peak_t * (DEQ_INV_SCALE_FP16 / 127.0))
                                * beta_t
                                * inv_l_now
                            )

                            row_p_off = (t_off + offs_r)[:, None] * 128
                            q_f0 = rk0 * inv_step
                            q_hi0 = _quantize_s8_rint(q_f0)
                            tl.store(
                                P + p_hi_base + row_p_off + offs_128[None, :], q_hi0
                            )
                            if tile_need_lo:
                                tl.store(
                                    P + p_lo_base + row_p_off + offs_128[None, :],
                                    _quantize_s8_rint(
                                        (q_f0 - q_hi0.to(tl.float32)) * 127.0
                                    ),
                                )
                            if NCHUNKS >= 2:
                                if v_active >= 2:
                                    q_f1 = rk1 * inv_step
                                    q_hi1 = _quantize_s8_rint(q_f1)
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (M * 128 + offs_128)[None, :],
                                        q_hi1,
                                    )
                                    if tile_need_lo:
                                        tl.store(
                                            P
                                            + p_lo_base
                                            + row_p_off
                                            + (M * 128 + offs_128)[None, :],
                                            _quantize_s8_rint(
                                                (q_f1 - q_hi1.to(tl.float32)) * 127.0
                                            ),
                                        )
                            if NCHUNKS >= 3:
                                if v_active >= 3:
                                    q_f2 = rk2 * inv_step
                                    q_hi2 = _quantize_s8_rint(q_f2)
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (2 * M * 128 + offs_128)[None, :],
                                        q_hi2,
                                    )
                                    if tile_need_lo:
                                        tl.store(
                                            P
                                            + p_lo_base
                                            + row_p_off
                                            + (2 * M * 128 + offs_128)[None, :],
                                            _quantize_s8_rint(
                                                (q_f2 - q_hi2.to(tl.float32)) * 127.0
                                            ),
                                        )

                            tle.dsa.to_buffer(
                                m_now,
                                bind_buffer=tle.dsa.subview(
                                    m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                l_now,
                                bind_buffer=tle.dsa.subview(
                                    l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                acc_scale_t,
                                bind_buffer=tle.dsa.subview(
                                    alpha_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                            tle.dsa.to_buffer(
                                step_t,
                                bind_buffer=tle.dsa.subview(
                                    step_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )

                    # Unique per-step Flags slot + 32B PIPE_MTE3 store guarantees
                    # AIC never observes a stale scalar D-cache line.
                    sub_need_lo = tl.where(sub_lo_mask != 0, 1, 0).to(tl.int32)
                    v_f_off = (
                        flag_core_base + v_step
                    ) * FLAG_SLOT_I32 + sub_id * FLAG_SUB_I32
                    tl.store(
                        Flags + v_f_off + offs_8,
                        tl.zeros((8,), dtype=tl.int32) + sub_need_lo,
                    )
                    v_step += 1
                    _sync_vc_p(v_slot, False)

                    if vg > 0:
                        _sync_cv(v_prev, 2, True)
                        prev_idx = (core * 2 + v_prev).to(tl.int64)
                        pv_hi_base = prev_idx * (2 * M * 512) + sub * 512
                        pv_lo_base = pv_hi_base + M * 512
                        for t in range(NUM_TILES):
                            t_off = t * ROW_TILE
                            prior_lo = (prev_lo_mask >> t) & 1
                            al_h = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    alpha_buf,
                                    [v_prev * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                                writable=False,
                            ).to(tl.float16)
                            st_h = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    step_buf,
                                    [v_prev * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                                writable=False,
                            ).to(tl.float16)
                            pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[None, :]
                            if prior_lo != 0:
                                upd_h = tl.load(PV_h + pv_hi_base + pv_off) + tl.load(
                                    PV_h + pv_lo_base + pv_off
                                ) * tl.full((), 1.0 / 127.0, dtype=tl.float16)
                            else:
                                upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                            acc_sv = tle.dsa.subview(
                                acc_buf, [t_off, 0], [ROW_TILE, 512], [1, 1]
                            )
                            if vg == 1:
                                acc_new = upd_h * st_h
                            else:
                                acc_new = (
                                    tle.dsa.to_tensor(acc_sv, writable=False) * al_h
                                    + upd_h * st_h
                                )
                            tle.dsa.to_buffer(acc_new, bind_buffer=acc_sv)

                    if has_nxt2:
                        if INTERLEAVE and NCHUNKS >= 3:
                            if need_ch2_gather:
                                sub_off_c2 = sub_id * 64
                                ig2 = tl.load(
                                    Indices
                                    + ind_base
                                    + n2_pos
                                    + 256
                                    + sub_off_c2
                                    + offs_64
                                )
                                k_c2 = _load_k64(K, ig2, offs_512, SMALL_CACHE)
                                v_c2 = _load_ks64(KS, ig2, offs_8, SMALL_CACHE)
                                tl.store(
                                    K_ws
                                    + v_kn2 * (G_TOKENS * 512)
                                    + (256 + sub_off_c2 + offs_64)[:, None] * 512
                                    + offs_512[None, :],
                                    k_c2,
                                )
                                tl.store(
                                    KS_ws
                                    + v_ks4_n2 * G_TOKENS
                                    + 256
                                    + sub_off_c2
                                    + offs_64,
                                    _select_ks_lane(v_c2, ig2, offs_8),
                                )
                                if HAS_ROPE:
                                    kr_c2 = _load_kr64(KR, ig2, offs_64, SMALL_CACHE)
                                    tl.store(
                                        KR_ws
                                        + v_kn2 * (G_TOKENS * 64)
                                        + (256 + sub_off_c2 + offs_64)[:, None] * 64
                                        + offs_64[None, :],
                                        kr_c2,
                                    )
                                gathered_nxt2 = tl.full((), True, dtype=tl.int1)
                        if not gathered_nxt2:
                            _vec_gather_window(
                                K,
                                KR,
                                KS,
                                Indices,
                                K_ws,
                                KR_ws,
                                KS_ws,
                                ind_base,
                                v_kn2 * (G_TOKENS * 512),
                                v_kn2 * (G_TOKENS * 64),
                                v_ks4_n2 * G_TOKENS,
                                n2_pos,
                                v_s_end,
                                TOTAL_TOKENS,
                                sub_id,
                                offs_8,
                                offs_64,
                                offs_512,
                                HAS_ROPE,
                                NCHUNKS,
                                SMALL_CACHE,
                            )
                        _sync_vc_g3(v_k3_n2, False)
                        v_k3_n2 = tl.where(v_k3_n2 == 2, 0, v_k3_n2 + 1)

                    prev_lo_mask = sub_lo_mask

                # Epilogue: consume final window PV and emit outputs or split partials.
                last = (v_groups - 1) & 1
                _sync_cv(last, 2, True)
                last_idx = (core * 2 + last).to(tl.int64)
                pv_hi_base = last_idx * (2 * M * 512) + sub * 512
                pv_lo_base = pv_hi_base + M * 512

                for t in range(NUM_TILES):
                    t_off = t * ROW_TILE
                    last_lo = (prev_lo_mask >> t) & 1
                    m_t = tle.dsa.to_tensor(
                        tle.dsa.subview(m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
                        writable=False,
                    )
                    l_t = tle.dsa.to_tensor(
                        tle.dsa.subview(l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
                        writable=False,
                    )
                    al_h = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            alpha_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    ).to(tl.float16)
                    st_h = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            step_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    ).to(tl.float16)
                    pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[None, :]
                    if last_lo != 0:
                        upd_h = tl.load(PV_h + pv_hi_base + pv_off) + tl.load(
                            PV_h + pv_lo_base + pv_off
                        ) * tl.full((), 1.0 / 127.0, dtype=tl.float16)
                    else:
                        upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                    if v_groups == 1:
                        acc_fin_h = upd_h * st_h
                    else:
                        acc_sv = tle.dsa.subview(
                            acc_buf, [t_off, 0], [ROW_TILE, 512], [1, 1]
                        )
                        acc_fin_h = (
                            tle.dsa.to_tensor(acc_sv, writable=False) * al_h
                            + upd_h * st_h
                        )

                    is_empty = l_t <= 0.0
                    if SPLITS > 1:
                        ps_base = (
                            (v_row.to(tl.int64) * SPLITS + v_split) * H + h_sub + t_off
                        )
                        tl.store(
                            PartM + ps_base + offs_r,
                            tl.where(is_empty, -float("inf"), m_t).reshape(ROW_TILE),
                        )
                        tl.store(
                            PartL + ps_base + offs_r,
                            tl.where(is_empty, 0.0, l_t).reshape(ROW_TILE),
                        )
                        p_out = tl.where(
                            is_empty, tl.full((), 0.0, dtype=tl.float16), acc_fin_h
                        )
                        tl.store(
                            PartOut
                            + (ps_base + offs_r)[:, None] * 512
                            + offs_512[None, :],
                            p_out,
                        )
                    else:
                        safe_lse = tl.where(
                            is_empty,
                            0.0,
                            m_t + tl.log(tl.maximum(l_t, 1.0e-30)),
                        )
                        lse_t = tl.where(is_empty, float("inf"), safe_lse)
                        if HAS_MULTI_Q:
                            b_idx = (v_row // Q_LEN).to(tl.int64)
                            q_idx = (v_row % Q_LEN).to(tl.int64)
                            lse_off = (
                                b_idx * H + h_sub + t_off + offs_r
                            ) * Q_LEN + q_idx
                        else:
                            lse_off = row_base + t_off + offs_r
                        tl.store(Lse + lse_off, lse_t.reshape(ROW_TILE))

                        out_f = tl.where(is_empty, 0.0, acc_fin_h.to(tl.float32))
                        if HAS_SINK:
                            sink_v = tl.load(Sink + h_sub + t_off + offs_r)[:, None]
                            out_f = out_f * _sink_output_scale(safe_lse, sink_v)
                        r_idx = row_base + t_off + offs_r
                        tl.store(
                            Out + r_idx[:, None] * 512 + offs_512[None, :],
                            out_f.to(tl.bfloat16),
                        )

                al.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

        if SPLITS > 1:
            _vec_merge_splits(
                PartOut,
                PartM,
                PartL,
                Sink,
                Out,
                Lse,
                ROWS,
                Q_LEN,
                core,
                sub_id,
                offs_512,
                CORES,
                H,
                SPLITS,
                HAS_SINK,
                HAS_MULTI_Q,
            )
