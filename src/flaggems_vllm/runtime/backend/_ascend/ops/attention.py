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


from dataclasses import dataclass, fields, replace
from functools import wraps
from typing import Optional, Tuple, Union

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

try:
    from triton.backends.ascend.compiler import NPUOptions

    _NPU_OPTION_INIT_FIELDS = frozenset(
        field.name for field in fields(NPUOptions) if field.init
    )
except (ImportError, TypeError):
    _NPU_OPTION_INIT_FIELDS = frozenset()

try:
    import triton.experimental.tle as tle
except ModuleNotFoundError:
    # TLE (Triton experimental language extensions) ships with FlagTree but
    # not with stock Triton. All `tle.*` references in this module occur
    # inside @triton.jit-traced function bodies, so the name only needs to
    # resolve lazily when those kernels are actually compiled/launched. This
    # stub keeps module import working on a stock-Triton environment and
    # raises a clear error only if a TLE-backed kernel in this module is
    # actually invoked.
    class _MissingTLE:
        def __getattr__(self, name):
            raise ModuleNotFoundError(
                "triton.experimental.tle is required to run the native "
                "attention kernels in "
                "flaggems_vllm.runtime.backend._ascend.ops.attention, but "
                "is not installed (requires FlagTree; see tools/setup.sh)."
            )

    tle = _MissingTLE()

from flaggems_vllm.ops.attention import (
    flash_attn_varlen_func as upstream_flash_attn_varlen_func,
)
from flaggems_vllm.ops.flash_kernel import (
    apply_alibi,
    apply_softcap,
    virtual_to_cache_offset,
)
from flaggems_vllm.runtime import torch_device_fn

PIPE = al.PIPE
RESIDUAL_SCALE_BITS = tl.constexpr(1048576000)
LOG2E = tl.constexpr(1.4426950408889634)
LN2 = tl.constexpr(0.6931471805599453)
DESCALE_BLOCK = tl.constexpr(128)
BLOCK_M = tl.constexpr(64)
BLOCK_N = tl.constexpr(128)
LAUNCH_CHUNK = 2048
HAS_REDUCE_SUM_STRENGTH = "enable_reduce_sum_strength" in _NPU_OPTION_INIT_FIELDS
HAS_DISABLE_AUTO_CV_WS = "disable_auto_cv_work_space_manage" in _NPU_OPTION_INIT_FIELDS
_NPU_CORE_COUNTS: dict[int, Tuple[int, int]] = {}


def _get_npu_core_counts(device: torch.device) -> Tuple[int, int]:
    dev_idx = (
        device.index if device.index is not None else torch_device_fn.current_device()
    )
    cached = _NPU_CORE_COUNTS.get(dev_idx)
    if cached is not None:
        return cached
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(dev_idx)
        aic = int(props["num_aicore"])
        aiv = int(props["num_vectorcore"])
        if aic > 0 and aiv > 0:
            _NPU_CORE_COUNTS[dev_idx] = (aic, aiv)
            return (aic, aiv)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        return (20, 40)
    return (20, 40)


# Native attention kernels


@triton.jit
def ub_zero():
    # Prevent loop hoisting of the initialization scalar.
    bits = tl.inline_asm_elementwise("MOV $0, 0", "=l", [], tl.int64, False, 1)
    return bits.to(tl.uint32).to(tl.float32, bitcast=True)


@dataclass(frozen=True)
class AttentionConfig:
    __triton_compile_time_value__ = True
    dim: int
    block_m: int
    block_n: int
    has_modifiers: bool = False
    direct_output: bool = False
    group_is_one: bool = False
    vector_elements: int = 8192
    group_size: int = 1


_NATIVE_DO_NOT_SPECIALIZE = [
    "batch",
    "kv_heads",
    "group",
    "group_shift",
    "kv_head_repeat_shift",
    "query_capacity",
    "key_capacity",
    "query_tiles",
    "total_query",
    "output_stride",
    "qs0",
    "qs1",
    "qs2",
    "ks0",
    "ks1",
    "ks2",
    "vs0",
    "vs1",
    "vs2",
    "scale",
    "cores",
    "causal",
    "left",
    "right",
    "softcap",
    "has_softcap",
    "has_alibi",
    "alibi_batch_stride",
    "alibi_head_stride",
    "query_stride",
    "task_offset",
    "tile_shift",
    "write_lse",
    "has_worklist",
    "filter_flags",
    "aggregate_flags",
    "key_head_major",
]


@triton.jit
def stage_sync(slot, kind: tl.constexpr, WAIT: tl.constexpr):
    if WAIT:
        if kind == 1:
            if slot == 0:
                al.sync_block_wait("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
            else:
                al.sync_block_wait("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        elif slot == 0:
            al.sync_block_wait("cube", "vector", kind, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        else:
            al.sync_block_wait(
                "cube", "vector", kind + 3, PIPE.PIPE_FIX, PIPE.PIPE_MTE2
            )
    elif kind == 1:
        if slot == 0:
            al.sync_block_set("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        else:
            al.sync_block_set("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
    elif slot == 0:
        al.sync_block_set("cube", "vector", kind, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
    else:
        al.sync_block_set("cube", "vector", kind + 3, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


@triton.jit
def native_cube_score(
    Query,
    Key,
    Score,
    column_tile,
    CONFIG: tl.constexpr,
    key_capacity,
    key_row_stride,
    q_row_stride,
    q_rows_valid,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    CM: tl.constexpr = 128 if M >= 128 else M
    CN: tl.constexpr = N if N <= 32768 // CM else 32768 // CM
    for column in range(0, N, CN):
        kp = tl.make_block_ptr(
            Key,
            (key_capacity, D),
            (key_row_stride, 1),
            (column_tile * N + column, 0),
            (CN, D),
            (1, 0),
        )
        key = tl.trans(tl.load(kp))
        for row in range(0, M, CM):
            qp = tl.make_block_ptr(
                Query,
                (q_rows_valid, D),
                (q_row_stride, 1),
                (row, 0),
                (CM, D),
                (1, 0),
            )
            if row + CM <= q_rows_valid:
                q_tile = tl.load(qp)
            else:
                q_tile = tl.load(qp, boundary_check=(0,), padding_option="zero")
            score = tl.dot(q_tile, key, out_dtype=tl.int32)
            sp = tl.make_block_ptr(
                Score, (M, N), (N, 1), (row, column), (CM, CN), (1, 0)
            )
            tl.store(sp, score)


@triton.jit
def native_cube_product(
    Probability,
    Value,
    Product,
    column_tile,
    CONFIG: tl.constexpr,
    RESIDUAL: tl.constexpr,
    key_capacity,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    CM: tl.constexpr = 128 if M >= 128 else M
    vp = tl.make_block_ptr(
        Value, (key_capacity, D), (D, 1), (column_tile * N, 0), (N, D), (1, 0)
    )
    value = tl.load(vp)
    for row in range(0, M, CM):
        pp = tl.make_block_ptr(Probability, (M, N), (N, 1), (row, 0), (CM, N), (1, 0))
        product = tl.dot(tl.load(pp), value, out_dtype=tl.float32)
        if RESIDUAL:
            rp = tl.make_block_ptr(
                Probability + M * N, (M, N), (N, 1), (row, 0), (CM, N), (1, 0)
            )
            product = tl.dot(tl.load(rp), value, product, out_dtype=tl.float32)
        else:
            pass
        op = tl.make_block_ptr(Product, (M, D), (D, 1), (row, 0), (CM, D), (1, 0))
        tl.store(op, product)


@triton.jit
def native_cube_main(
    Query,
    Key,
    Value,
    Cuq,
    Used,
    QueryBatch,
    QueryTile,
    Counts,
    ValueScale,
    Score,
    Probability,
    Product,
    CONFIG: tl.constexpr,
    Flags,
    UnsafeCount,
    B,
    HK,
    G,
    group_shift,
    kv_head_repeat_shift,
    query_capacity,
    key_capacity,
    query_tiles,
    cores,
    vs0,
    vs1,
    vs2,
    causal,
    query_stride,
    has_worklist,
    filter_flags,
    aggregate_flags,
    key_head_major,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    q_rows = M >> group_shift
    kv_heads_phys = HK >> kv_head_repeat_shift
    key_row_stride = tl.where(key_head_major != 0, D, kv_heads_phys * D)
    q_row_stride = tl.where(query_stride > 0, query_stride, D)
    core = tl.program_id(0)
    if has_worklist != 0:
        work_count = tl.load(Counts)
    else:
        work_count = query_tiles * B
    if aggregate_flags != 0:
        if tl.load(UnsafeCount) == 0:
            work_count = 0
    for task in tl.range(core, work_count * HK, cores, disable_licm=True):
        if has_worklist != 0:
            tile = tl.load(QueryTile + task // HK)
            batch = tl.load(QueryBatch + task // HK)
        else:
            tile = task // (B * HK)
            batch = task // HK % B
        head = task % HK
        phys_head = head >> kv_head_repeat_shift
        begin = tl.load(Cuq + batch)
        nq = tl.load(Cuq + batch + 1) - begin
        nk = tl.load(Used + batch)
        if filter_flags != 0:
            required = tl.load(Flags + task * 256) | tl.load(Flags + task * 256 + 128)
        else:
            required = 1
        if (tile * q_rows < nq) & (required != 0):
            batch64 = batch.to(tl.int64)
            tile64 = tile.to(tl.int64)
            head64 = head.to(tl.int64)
            if query_stride > 0:
                query = (
                    Query
                    + (begin.to(tl.int64) + tile64 * M) * query_stride
                    + head64 * D
                )
                q_rows_valid = nq - tile * M
            else:
                query = (
                    Query
                    + ((batch64 * HK + head64) * query_capacity * G + tile64 * M) * D
                )
                q_rows_valid = M
            if key_head_major != 0:
                key_base = (
                    Key + (batch64 * kv_heads_phys + phys_head) * key_capacity * D
                )
            else:
                key_base = (
                    Key + (batch64 * key_capacity * kv_heads_phys + phys_head) * D
                )
            value_base = (
                Value + (batch64 * kv_heads_phys + phys_head) * key_capacity * D
            )
            end = nk
            if causal != 0:
                end = tl.minimum(nk, (tile + 1) * q_rows + nk - nq)
            count = tl.cdiv(tl.maximum(end, 0), N)
            if count > 0:
                native_cube_score(
                    query,
                    key_base,
                    Score + core * 2 * M * N,
                    0,
                    CONFIG,
                    key_capacity,
                    key_row_stride,
                    q_row_stride,
                    q_rows_valid,
                )
                stage_sync(0, 0, False)
                for column_tile in tl.range(0, count, disable_licm=True):
                    slot = column_tile % 2
                    if column_tile + 1 < count:
                        next_slot = (column_tile + 1) % 2
                        native_cube_score(
                            query,
                            key_base,
                            Score + (core * 2 + next_slot) * M * N,
                            column_tile + 1,
                            CONFIG,
                            key_capacity,
                            key_row_stride,
                            q_row_stride,
                            q_rows_valid,
                        )
                        stage_sync(next_slot, 0, False)
                    else:
                        pass
                    stage_sync(slot, 1, True)
                    descale_block = column_tile * (N // 128)
                    value_scale = tl.load(
                        ValueScale + batch * vs0 + phys_head * vs1 + descale_block * vs2
                    )
                    scale_bits = value_scale.to(tl.int32, bitcast=True) & 2147483647
                    probability_base = Probability + (core * 2 + slot) * 2 * M * N
                    product_base = Product + (core * 2 + slot) * M * D
                    if scale_bits > RESIDUAL_SCALE_BITS:
                        native_cube_product(
                            probability_base,
                            value_base,
                            product_base,
                            column_tile,
                            CONFIG,
                            True,
                            key_capacity,
                        )
                    else:
                        native_cube_product(
                            probability_base,
                            value_base,
                            product_base,
                            column_tile,
                            CONFIG,
                            False,
                            key_capacity,
                        )
                    stage_sync(slot, 2, False)
            else:
                pass
        else:
            pass
    al.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)


@triton.jit
def apply_score_modifiers(
    scores,
    Alibi,
    batch,
    query_heads,
    query_rows,
    columns,
    nq,
    nk,
    CONFIG: tl.constexpr,
    causal,
    left,
    right,
    softcap,
    has_softcap,
    has_alibi,
    alibi_batch_stride,
    alibi_head_stride,
):
    if CONFIG.has_modifiers:
        if has_softcap != 0:
            scores = softcap * apply_softcap(scores, 1.0 / softcap, is_softcap=True)
        else:
            pass
        if has_alibi != 0:
            slopes = tl.load(
                Alibi + batch * alibi_batch_stride + query_heads * alibi_head_stride
            )
            scores = apply_alibi(
                scores,
                columns,
                query_rows,
                nq,
                nk,
                is_causal=False,
                is_alibi=True,
                alibi_slope=slopes[:, None],
            )
        else:
            pass
        anchor = query_rows + nk - nq
        zeros = anchor * 0
        col_lb = zeros
        if left >= 0:
            col_lb = tl.maximum(zeros, anchor - left)
        else:
            pass
        col_rb = zeros + (nk - 1)
        if causal != 0:
            col_rb = tl.minimum(col_rb, anchor)
        else:
            pass
        if right >= 0:
            col_rb = tl.minimum(col_rb, anchor + right)
        else:
            pass
        scores = tl.where(
            (columns[None, :] < col_lb[:, None]) | (columns[None, :] > col_rb[:, None]),
            float("-inf"),
            scores,
        )
    else:
        anchor = query_rows + nk - nq
        max_col = anchor * 0 + (nk - 1)
        col_rb = tl.where(causal != 0, tl.minimum(max_col, anchor), max_col)
        scores = tl.where(columns[None, :] > col_rb[:, None], float("-inf"), scores)
    return tl.where(query_rows[:, None] < nq, scores * LOG2E, float("-inf"))


@triton.jit
def native_softmax_block(
    Score,
    Probability,
    QueryScale,
    KeyScale,
    ValueScale,
    Alibi,
    MaxState,
    SumState,
    AlphaState,
    batch,
    head,
    tile,
    nq,
    nk,
    column_tile,
    sub,
    CONFIG: tl.constexpr,
    RESIDUAL: tl.constexpr,
    G,
    group_shift,
    kv_head_repeat_shift,
    qs0,
    qs1,
    qs2,
    ks0,
    ks1,
    ks2,
    scale,
    causal,
    left,
    right,
    softcap,
    has_softcap,
    has_alibi,
    alibi_batch_stride,
    alibi_head_stride,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    VR: tl.constexpr = M // 2
    CHUNK: tl.constexpr = (
        16 if VR >= 16 and M <= 256 and (N <= 256) else 8 if VR >= 8 else VR
    )
    columns = column_tile * N + tl.arange(0, N)
    descale_block = column_tile * (N // 128)
    key_scale = tl.load(
        KeyScale
        + batch * ks0
        + (head >> kv_head_repeat_shift) * ks1
        + descale_block * ks2
    )
    slot = column_tile % 2
    q_rows_per_tile = M >> group_shift
    group_mask = G - 1
    for piece in tl.range(0, VR, CHUNK, loop_unroll_factor=1, disable_licm=True):
        rows = sub * VR + piece + tl.arange(0, CHUNK)
        query_rows = tile * q_rows_per_tile + (rows >> group_shift)
        query_heads = head * G + (rows & group_mask)
        valid_rows = query_rows < nq
        query_scale = tl.load(
            QueryScale + batch * qs0 + query_heads * qs1 + query_rows // 128 * qs2,
            valid_rows,
            0,
        )
        sp = tl.make_block_ptr(
            Score, (M, N), (N, 1), (sub * VR + piece, 0), (CHUNK, N), (1, 0)
        )
        scores = tl.load(sp).to(tl.float32)
        scores *= (query_scale * key_scale * scale)[:, None]
        scores = apply_score_modifiers(
            scores,
            Alibi,
            batch,
            query_heads,
            query_rows,
            columns,
            nq,
            nk,
            CONFIG,
            causal,
            left,
            right,
            softcap,
            has_softcap,
            has_alibi,
            alibi_batch_stride,
            alibi_head_stride,
        )
        max_slot = tle.dsa.subview(MaxState, [piece], [CHUNK], [1])
        sum_slot = tle.dsa.subview(SumState, [piece], [CHUNK], [1])
        alpha_slot = tle.dsa.subview(AlphaState, [slot * VR + piece], [CHUNK], [1])
        maximum = tle.dsa.to_tensor(max_slot, writable=False)
        denominator = tle.dsa.to_tensor(sum_slot, writable=False)
        new_maximum = tl.maximum(maximum, tl.max(scores, 1))
        safe_maximum = tl.where(new_maximum == float("-inf"), 0, new_maximum)
        alpha = tl.exp2(maximum - safe_maximum)
        probability = tl.exp2(scores - safe_maximum[:, None])
        new_denominator = denominator * alpha + tl.sum(probability, 1)
        tle.dsa.to_buffer(alpha, bind_buffer=alpha_slot)
        tle.dsa.to_buffer(new_maximum, bind_buffer=max_slot)
        tle.dsa.to_buffer(new_denominator, bind_buffer=sum_slot)
        probability_half = probability.to(tl.float16)
        pp = tl.make_block_ptr(
            Probability, (M, N), (N, 1), (sub * VR + piece, 0), (CHUNK, N), (1, 0)
        )
        tl.store(pp, probability_half)
        if RESIDUAL:
            residual = (probability - probability_half.to(tl.float32)).to(tl.float16)
            rp = tl.make_block_ptr(
                Probability + M * N,
                (M, N),
                (N, 1),
                (sub * VR + piece, 0),
                (CHUNK, N),
                (1, 0),
            )
            tl.store(rp, residual)
        else:
            pass


@triton.jit
def native_prepare_probability(
    Score,
    Probability,
    QueryScale,
    KeyScale,
    ValueScale,
    Alibi,
    MaxState,
    SumState,
    AlphaState,
    batch,
    head,
    tile,
    nq,
    nk,
    column_tile,
    sub,
    CONFIG: tl.constexpr,
    G,
    group_shift,
    kv_head_repeat_shift,
    qs0,
    qs1,
    qs2,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    scale,
    causal,
    left,
    right,
    softcap,
    has_softcap,
    has_alibi,
    alibi_batch_stride,
    alibi_head_stride,
):
    N: tl.constexpr = CONFIG.block_n
    value_scale = tl.load(
        ValueScale
        + batch * vs0
        + (head >> kv_head_repeat_shift) * vs1
        + column_tile * (N // 128) * vs2
    )
    scale_bits = value_scale.to(tl.int32, bitcast=True) & 2147483647
    if scale_bits > RESIDUAL_SCALE_BITS:
        native_softmax_block(
            Score,
            Probability,
            QueryScale,
            KeyScale,
            ValueScale,
            Alibi,
            MaxState,
            SumState,
            AlphaState,
            batch,
            head,
            tile,
            nq,
            nk,
            column_tile,
            sub,
            CONFIG,
            True,
            G,
            group_shift,
            kv_head_repeat_shift,
            qs0,
            qs1,
            qs2,
            ks0,
            ks1,
            ks2,
            scale,
            causal,
            left,
            right,
            softcap,
            has_softcap,
            has_alibi,
            alibi_batch_stride,
            alibi_head_stride,
        )
    else:
        native_softmax_block(
            Score,
            Probability,
            QueryScale,
            KeyScale,
            ValueScale,
            Alibi,
            MaxState,
            SumState,
            AlphaState,
            batch,
            head,
            tile,
            nq,
            nk,
            column_tile,
            sub,
            CONFIG,
            False,
            G,
            group_shift,
            kv_head_repeat_shift,
            qs0,
            qs1,
            qs2,
            ks0,
            ks1,
            ks2,
            scale,
            causal,
            left,
            right,
            softcap,
            has_softcap,
            has_alibi,
            alibi_batch_stride,
            alibi_head_stride,
        )


@triton.jit
def native_accumulate_product(
    Product,
    ValueScale,
    AccState,
    AlphaState,
    batch,
    head,
    column_tile,
    sub,
    CONFIG: tl.constexpr,
    kv_head_repeat_shift,
    vs0,
    vs1,
    vs2,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    VR: tl.constexpr = M // 2
    CHUNK: tl.constexpr = (
        16 if VR >= 16 and M <= 256 and (N <= 256) else 8 if VR >= 8 else VR
    )
    value_scale = tl.load(
        ValueScale
        + batch * vs0
        + (head >> kv_head_repeat_shift) * vs1
        + column_tile * (N // 128) * vs2
    )
    slot = column_tile % 2
    for piece in tl.range(0, VR, CHUNK, loop_unroll_factor=1, disable_licm=True):
        acc_slot = tle.dsa.subview(AccState, [piece, 0], [CHUNK, D], [1, 1])
        alpha_slot = tle.dsa.subview(AlphaState, [slot * VR + piece], [CHUNK], [1])
        accumulator = tle.dsa.to_tensor(acc_slot, writable=False)
        alpha = tle.dsa.to_tensor(alpha_slot, writable=False)
        product_ptr = tl.make_block_ptr(
            Product, (M, D), (D, 1), (sub * VR + piece, 0), (CHUNK, D), (1, 0)
        )
        product = tl.load(product_ptr)
        updated = accumulator * alpha[:, None] + product * value_scale
        tle.dsa.to_buffer(updated, bind_buffer=acc_slot)


@triton.jit
def store_direct_grouped_output(
    Output,
    ub_buffer,
    begin,
    output_stride,
    head,
    token_start,
    nq,
    ub_row_offset,
    G: tl.constexpr,
    TOKENS: tl.constexpr,
    D: tl.constexpr,
):
    begin64 = begin.to(tl.int64)
    head_offset = (head * G).to(tl.int64) * D
    for tok_idx in tl.static_range(TOKENS):
        tok = token_start + tok_idx
        if tok < nq:
            row_slot = tle.dsa.subview(
                ub_buffer, [ub_row_offset + tok_idx * G, 0], [G, D], [1, 1]
            )
            row_vals = tle.dsa.to_tensor(row_slot, writable=False)
            target = tl.make_block_ptr(
                Output + (begin64 + tok) * output_stride + head_offset,
                (G, D),
                (D, 1),
                (0, 0),
                (G, D),
                (1, 0),
            )
            tl.store(target, row_vals.to(Output.dtype.element_ty))


@triton.jit
def write_output(
    Output,
    LSE,
    Cuq,
    AccState,
    MaxState,
    SumState,
    batch,
    head,
    tile,
    nq,
    sub,
    CONFIG: tl.constexpr,
    kv_heads,
    G,
    query_capacity,
    total_query,
    output_stride,
    write_lse,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    VR: tl.constexpr = M // 2
    CHUNK: tl.constexpr = (
        16 if VR >= 16 and M <= 256 and (N <= 256) else 8 if VR >= 8 else VR
    )
    output_base = (batch.to(tl.int64) * kv_heads + head) * query_capacity * G
    for piece in tl.range(0, VR, CHUNK, loop_unroll_factor=1, disable_licm=True):
        acc_slot = tle.dsa.subview(AccState, [piece, 0], [CHUNK, D], [1, 1])
        sum_slot = tle.dsa.subview(SumState, [piece], [CHUNK], [1])
        accumulator = tle.dsa.to_tensor(acc_slot, writable=False)
        denominator = tle.dsa.to_tensor(sum_slot, writable=False)
        output = accumulator / tl.where(denominator > 0, denominator, 1)[:, None]
        row = tile * M + sub * VR + piece
        if CONFIG.direct_output and CONFIG.group_is_one:
            begin = tl.load(Cuq + batch)
            target = tl.make_block_ptr(
                Output + begin.to(tl.int64) * output_stride + head.to(tl.int64) * D,
                (nq, D),
                (output_stride, 1),
                (row, 0),
                (CHUNK, D),
                (1, 0),
            )
            if row + CHUNK <= nq:
                tl.store(target, output.to(Output.dtype.element_ty))
            else:
                tl.store(
                    target,
                    output.to(Output.dtype.element_ty),
                    boundary_check=(0,),
                )
        elif CONFIG.direct_output:
            begin = tl.load(Cuq + batch)
            tle.dsa.to_buffer(output, bind_buffer=acc_slot)
            store_direct_grouped_output(
                Output,
                AccState,
                begin,
                output_stride,
                head,
                tile * (M // CONFIG.group_size)
                + (sub * VR + piece) // CONFIG.group_size,
                nq,
                piece,
                CONFIG.group_size,
                CHUNK // CONFIG.group_size,
                D,
            )
        else:
            target = tl.make_block_ptr(
                Output + output_base * D,
                (query_capacity * G, D),
                (D, 1),
                (row, 0),
                (CHUNK, D),
                (1, 0),
            )
            tl.store(target, output.to(Output.dtype.element_ty))
        if write_lse != 0:
            max_slot = tle.dsa.subview(MaxState, [piece], [CHUNK], [1])
            maximum = tle.dsa.to_tensor(max_slot, writable=False)
            lse = tl.where(
                denominator > 0,
                maximum * 0.6931471805599453 + tl.log(denominator),
                float("inf"),
            )
            if CONFIG.direct_output:
                lane = tl.arange(0, CHUNK)
                query_row = row + lane
                tl.store(
                    LSE
                    + head.to(tl.int64) * total_query
                    + begin.to(tl.int64)
                    + query_row,
                    lse,
                    query_row < nq,
                )
            else:
                lse_ptr = tl.make_block_ptr(
                    LSE + output_base,
                    (query_capacity * G,),
                    (1,),
                    (row,),
                    (CHUNK,),
                    (0,),
                )
                tl.store(lse_ptr, lse)


@triton.jit
def native_vector_main(
    Output,
    LSE,
    Cuq,
    Used,
    QueryBatch,
    QueryTile,
    Counts,
    QueryScale,
    KeyScale,
    ValueScale,
    Alibi,
    Score,
    Probability,
    Product,
    CONFIG: tl.constexpr,
    Flags,
    UnsafeCount,
    B,
    HK,
    G,
    group_shift,
    kv_head_repeat_shift,
    query_capacity,
    query_tiles,
    total_query,
    output_stride,
    cores,
    qs0,
    qs1,
    qs2,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    scale,
    causal,
    left,
    right,
    softcap,
    has_softcap,
    has_alibi,
    alibi_batch_stride,
    alibi_head_stride,
    write_lse,
    has_worklist,
    filter_flags,
    aggregate_flags,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    VR: tl.constexpr = M // 2
    q_rows = M >> group_shift
    core = tl.program_id(0)
    sub = al.sub_vec_id().to(tl.int32)
    max_state = tle.dsa.alloc([VR], tl.float32, tle.dsa.ascend.UB)
    sum_state = tle.dsa.alloc([VR], tl.float32, tle.dsa.ascend.UB)
    alpha_state = tle.dsa.alloc([2 * VR], tl.float32, tle.dsa.ascend.UB)
    acc_state = tle.dsa.alloc([VR, D], tl.float32, tle.dsa.ascend.UB)
    if has_worklist != 0:
        work_count = tl.load(Counts)
    else:
        work_count = query_tiles * B
    if aggregate_flags != 0:
        if tl.load(UnsafeCount) == 0:
            work_count = 0
    for task in tl.range(core, work_count * HK, cores, disable_licm=True):
        if has_worklist != 0:
            tile = tl.load(QueryTile + task // HK)
            batch = tl.load(QueryBatch + task // HK)
        else:
            tile = task // (B * HK)
            batch = task // HK % B
        head = task % HK
        nq = tl.load(Cuq + batch + 1) - tl.load(Cuq + batch)
        nk = tl.load(Used + batch)
        if filter_flags != 0:
            required = tl.load(Flags + task * 256) | tl.load(Flags + task * 256 + 128)
        else:
            required = 1
        if (tile * q_rows < nq) & (required != 0):
            zero = ub_zero()
            negative_infinity = (zero.to(tl.uint32, bitcast=True) | 0xFF800000).to(
                tl.float32, bitcast=True
            )
            tle.dsa.to_buffer(
                tl.full((VR,), negative_infinity, tl.float32), bind_buffer=max_state
            )
            tle.dsa.to_buffer(tl.full((VR,), zero, tl.float32), bind_buffer=sum_state)
            tle.dsa.to_buffer(tl.full((VR, D), zero, tl.float32), bind_buffer=acc_state)
            end = nk
            if causal != 0:
                end = tl.minimum(nk, (tile + 1) * q_rows + nk - nq)
            else:
                pass
            count = tl.cdiv(tl.maximum(end, 0), N)
            if count > 0:
                stage_sync(0, 0, True)
                native_prepare_probability(
                    Score + core * 2 * M * N,
                    Probability + core * 4 * M * N,
                    QueryScale,
                    KeyScale,
                    ValueScale,
                    Alibi,
                    max_state,
                    sum_state,
                    alpha_state,
                    batch,
                    head,
                    tile,
                    nq,
                    nk,
                    0,
                    sub,
                    CONFIG,
                    G,
                    group_shift,
                    kv_head_repeat_shift,
                    qs0,
                    qs1,
                    qs2,
                    ks0,
                    ks1,
                    ks2,
                    vs0,
                    vs1,
                    vs2,
                    scale,
                    causal,
                    left,
                    right,
                    softcap,
                    has_softcap,
                    has_alibi,
                    alibi_batch_stride,
                    alibi_head_stride,
                )
                stage_sync(0, 1, False)
                for column_tile in tl.range(0, count, disable_licm=True):
                    slot = column_tile % 2
                    if column_tile + 1 < count:
                        next_slot = (column_tile + 1) % 2
                        stage_sync(next_slot, 0, True)
                        native_prepare_probability(
                            Score + (core * 2 + next_slot) * M * N,
                            Probability + (core * 2 + next_slot) * 2 * M * N,
                            QueryScale,
                            KeyScale,
                            ValueScale,
                            Alibi,
                            max_state,
                            sum_state,
                            alpha_state,
                            batch,
                            head,
                            tile,
                            nq,
                            nk,
                            column_tile + 1,
                            sub,
                            CONFIG,
                            G,
                            group_shift,
                            kv_head_repeat_shift,
                            qs0,
                            qs1,
                            qs2,
                            ks0,
                            ks1,
                            ks2,
                            vs0,
                            vs1,
                            vs2,
                            scale,
                            causal,
                            left,
                            right,
                            softcap,
                            has_softcap,
                            has_alibi,
                            alibi_batch_stride,
                            alibi_head_stride,
                        )
                        stage_sync(next_slot, 1, False)
                    else:
                        pass
                    stage_sync(slot, 2, True)
                    native_accumulate_product(
                        Product + (core * 2 + slot) * M * D,
                        ValueScale,
                        acc_state,
                        alpha_state,
                        batch,
                        head,
                        column_tile,
                        sub,
                        CONFIG,
                        kv_head_repeat_shift,
                        vs0,
                        vs1,
                        vs2,
                    )
            else:
                pass
            write_output(
                Output,
                LSE,
                Cuq,
                acc_state,
                max_state,
                sum_state,
                batch,
                head,
                tile,
                nq,
                sub,
                CONFIG,
                HK,
                G,
                query_capacity,
                total_query,
                output_stride,
                write_lse,
            )
    al.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)


@triton.jit(do_not_specialize=_NATIVE_DO_NOT_SPECIALIZE)
def native_tle_attention(
    Query,
    Key,
    Value,
    Output,
    LSE,
    Cuq,
    Used,
    QueryBatch,
    QueryTile,
    Counts,
    QueryScale,
    KeyScale,
    ValueScale,
    Alibi,
    Score,
    Probability,
    Product,
    CONFIG: tl.constexpr,
    batch,
    kv_heads,
    group,
    group_shift,
    kv_head_repeat_shift,
    query_capacity,
    key_capacity,
    query_tiles,
    total_query,
    output_stride,
    qs0,
    qs1,
    qs2,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    scale,
    cores,
    causal,
    left,
    right,
    softcap,
    has_softcap,
    has_alibi,
    alibi_batch_stride,
    alibi_head_stride,
    query_stride,
    task_offset,
    tile_shift,
    write_lse,
    has_worklist,
    filter_flags,
    aggregate_flags,
    key_head_major,
    Flags,
    UnsafeCount,
):
    with al.scope(core_mode="cube"):
        native_cube_main(
            Query,
            Key,
            Value,
            Cuq,
            Used,
            QueryBatch,
            QueryTile,
            Counts,
            ValueScale,
            Score,
            Probability,
            Product,
            CONFIG,
            Flags,
            UnsafeCount,
            batch,
            kv_heads,
            group,
            group_shift,
            kv_head_repeat_shift,
            query_capacity,
            key_capacity,
            query_tiles,
            cores,
            vs0,
            vs1,
            vs2,
            causal,
            query_stride,
            has_worklist,
            filter_flags,
            aggregate_flags,
            key_head_major,
        )
    with al.scope(core_mode="vector"):
        native_vector_main(
            Output,
            LSE,
            Cuq,
            Used,
            QueryBatch,
            QueryTile,
            Counts,
            QueryScale,
            KeyScale,
            ValueScale,
            Alibi,
            Score,
            Probability,
            Product,
            CONFIG,
            Flags,
            UnsafeCount,
            batch,
            kv_heads,
            group,
            group_shift,
            kv_head_repeat_shift,
            query_capacity,
            query_tiles,
            total_query,
            output_stride,
            cores,
            qs0,
            qs1,
            qs2,
            ks0,
            ks1,
            ks2,
            vs0,
            vs1,
            vs2,
            scale,
            causal,
            left,
            right,
            softcap,
            has_softcap,
            has_alibi,
            alibi_batch_stride,
            alibi_head_stride,
            write_lse,
            has_worklist,
            filter_flags,
            aggregate_flags,
        )


# Prefill kernels


@triton.jit
def prefill_cube_score(
    query, Key, Score, column, CONFIG: tl.constexpr, key_capacity, key_row_stride
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    CN: tl.constexpr = 128 if N >= 128 else N
    for piece in range(0, N, CN):
        kp = tl.make_block_ptr(
            Key,
            (key_capacity, D),
            (key_row_stride, 1),
            (column * N + piece, 0),
            (CN, D),
            (1, 0),
        )
        score = tl.dot(query, tl.trans(tl.load(kp)), out_dtype=tl.int32)
        sp = tl.make_block_ptr(Score, (M, N), (N, 1), (0, piece), (M, CN), (1, 0))
        tl.store(sp, score)


@triton.jit
def cube_loop(
    Query,
    Key,
    Value,
    Score,
    Probability,
    Product,
    Flags,
    core,
    count,
    CONFIG: tl.constexpr,
    RESIDUAL: tl.constexpr,
    key_capacity,
    key_row_stride,
    q_row_stride,
    q_rows_valid,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    qp = tl.make_block_ptr(
        Query,
        (q_rows_valid, D),
        (q_row_stride, 1),
        (0, 0),
        (M, D),
        (1, 0),
    )
    if q_rows_valid >= M:
        query = tl.load(qp)
    else:
        query = tl.load(qp, boundary_check=(0,), padding_option="zero")
    accumulator = tl.zeros((M, D), tl.float32)
    prefill_cube_score(
        query,
        Key,
        Score + core * (2 * M * N) + 0 * M * N,
        0,
        CONFIG,
        key_capacity,
        key_row_stride,
    )
    stage_sync(0, 0, False)
    for column in tl.range(0, count, disable_licm=True):
        slot = column & 1
        if column + 1 < count:
            prefill_cube_score(
                query,
                Key,
                Score + core * (2 * M * N) + (column + 1 & 1) * M * N,
                column + 1,
                CONFIG,
                key_capacity,
                key_row_stride,
            )
            stage_sync(column + 1 & 1, 0, False)
        else:
            pass
        if N <= 256:
            value_ptr = tl.make_block_ptr(
                Value, (key_capacity, D), (D, 1), (column * N, 0), (N, D), (1, 0)
            )
            prefetched_value = tl.load(value_ptr)
        else:
            pass
        stage_sync(slot, 1, True)
        KN: tl.constexpr = 256 if N >= 256 else N
        for piece in range(0, N, KN):
            pp = tl.make_block_ptr(
                Probability + core * (4 * M * N) + slot * 2 * M * N,
                (M, N),
                (N, 1),
                (0, piece),
                (M, KN),
                (1, 0),
            )
            vp = tl.make_block_ptr(
                Value,
                (key_capacity, D),
                (D, 1),
                (column * N + piece, 0),
                (KN, D),
                (1, 0),
            )
            values = prefetched_value if N <= 256 else tl.load(vp)
            accumulator = tl.dot(tl.load(pp), values, accumulator, out_dtype=tl.float32)
            if RESIDUAL:
                rp = tl.make_block_ptr(
                    Probability + core * (4 * M * N) + slot * 2 * M * N + M * N,
                    (M, N),
                    (N, 1),
                    (0, piece),
                    (M, KN),
                    (1, 0),
                )
                accumulator = tl.dot(
                    tl.load(rp), values, accumulator, out_dtype=tl.float32
                )
            else:
                pass
    target = tl.make_block_ptr(
        Product + core * (M * D), (M, D), (D, 1), (0, 0), (M, D), (1, 0)
    )
    tl.store(target, accumulator)
    al.sync_block_set("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


@triton.jit
def prefill_cube_main(
    Query,
    Key,
    Value,
    Cuq,
    Used,
    QBatch,
    QTile,
    Counts,
    VS,
    Score,
    Probability,
    Product,
    Flags,
    CONFIG: tl.constexpr,
    B,
    HK,
    G,
    group_shift,
    kv_head_repeat_shift,
    query_capacity,
    key_capacity,
    query_tiles,
    cores,
    vs0,
    vs1,
    causal,
    query_stride,
    task_offset,
    tile_shift,
    has_worklist,
    key_head_major,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    q_rows = M >> group_shift
    kv_heads_phys = HK >> kv_head_repeat_shift
    key_row_stride = tl.where(key_head_major != 0, D, kv_heads_phys * D)
    q_row_stride = tl.where(query_stride > 0, query_stride, D)
    core = tl.program_id(0)
    if has_worklist != 0:
        work_count = tl.load(Counts)
    else:
        work_count = query_tiles * B
    for linear_task in tl.range(core, work_count * HK, cores, disable_licm=True):
        if task_offset > 0:
            shifted = (linear_task + task_offset) % (query_tiles * B * HK)
            shifted_head = shifted % HK
            shifted_tile = (
                shifted // (B * HK)
                + (shifted_head >> kv_head_repeat_shift) * tile_shift
            ) % query_tiles
            task = (shifted_tile * B + shifted // HK % B) * HK + shifted_head
        else:
            task = linear_task
        if has_worklist != 0:
            batch = tl.load(QBatch + task // HK)
            tile = tl.load(QTile + task // HK)
        else:
            batch = task // HK % B
            raw_tile = task // (B * HK)
            tile = tl.where(causal != 0, query_tiles - 1 - raw_tile, raw_tile)
        head = task % HK
        phys_head = head >> kv_head_repeat_shift
        flag_task = tl.where(
            has_worklist != 0,
            task,
            (tile * B + batch) * HK + head,
        )
        begin = tl.load(Cuq + batch)
        nq = tl.load(Cuq + batch + 1) - begin
        nk = tl.load(Used + batch)
        if tile * q_rows < nq:
            end = nk
            if causal != 0:
                end = tl.minimum(nk, (tile + 1) * q_rows + nk - nq)
            count = tl.cdiv(tl.maximum(end, 0), N)
            if count > 0:
                batch64 = batch.to(tl.int64)
                tile64 = tile.to(tl.int64)
                head64 = head.to(tl.int64)
                if query_stride > 0:
                    query = (
                        Query
                        + (begin.to(tl.int64) + tile64 * M) * query_stride
                        + head64 * D
                    )
                    q_rows_valid = nq - tile * M
                else:
                    query = (
                        Query
                        + ((batch64 * HK + head64) * query_capacity * G + tile64 * M)
                        * D
                    )
                    q_rows_valid = M
                if key_head_major != 0:
                    key = Key + (batch64 * kv_heads_phys + phys_head) * key_capacity * D
                else:
                    key = Key + (batch64 * key_capacity * kv_heads_phys + phys_head) * D
                value = Value + (batch64 * kv_heads_phys + phys_head) * key_capacity * D
                flag = Flags + flag_task * 256
                vs = tl.load(VS + batch * vs0 + phys_head * vs1)
                if not vs.to(tl.int32, bitcast=True) & 2147483647 > RESIDUAL_SCALE_BITS:
                    cube_loop(
                        query,
                        key,
                        value,
                        Score,
                        Probability,
                        Product,
                        flag,
                        core,
                        count,
                        CONFIG,
                        False,
                        key_capacity,
                        key_row_stride,
                        q_row_stride,
                        q_rows_valid,
                    )
    al.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)


@triton.jit
def prepare_block(
    Score,
    Probability,
    Flags,
    Coefficients,
    Denominator,
    batch,
    head,
    tile,
    nq,
    nk,
    column,
    sub,
    CONFIG: tl.constexpr,
    RESIDUAL: tl.constexpr,
    MASKED: tl.constexpr,
    FIRST: tl.constexpr,
    group_shift,
    causal,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    VR: tl.constexpr = M // 2
    C: tl.constexpr = (
        CONFIG.vector_elements // N if VR >= CONFIG.vector_elements // N else VR
    )
    q_rows_per_tile = M >> group_shift
    if (not MASKED) and (not RESIDUAL) and CONFIG.group_is_one and (VR == 64):
        H: tl.constexpr = 16
        sp0 = tl.make_block_ptr(
            Score, (M, N), (N, 1), (sub * VR + 0, 0), (H, N), (1, 0)
        )
        sp1 = tl.make_block_ptr(
            Score, (M, N), (N, 1), (sub * VR + 16, 0), (H, N), (1, 0)
        )
        sp2 = tl.make_block_ptr(
            Score, (M, N), (N, 1), (sub * VR + 32, 0), (H, N), (1, 0)
        )
        sp3 = tl.make_block_ptr(
            Score, (M, N), (N, 1), (sub * VR + 48, 0), (H, N), (1, 0)
        )
        pp0 = tl.make_block_ptr(
            Probability, (M, N), (N, 1), (sub * VR + 0, 0), (H, N), (1, 0)
        )
        pp1 = tl.make_block_ptr(
            Probability, (M, N), (N, 1), (sub * VR + 16, 0), (H, N), (1, 0)
        )
        pp2 = tl.make_block_ptr(
            Probability, (M, N), (N, 1), (sub * VR + 32, 0), (H, N), (1, 0)
        )
        pp3 = tl.make_block_ptr(
            Probability, (M, N), (N, 1), (sub * VR + 48, 0), (H, N), (1, 0)
        )
        raw0 = tl.load(sp0)
        raw1 = tl.load(sp1)
        p0 = tl.exp(raw0.to(tl.float32) * Coefficients + 2.772588722239781)
        tl.store(pp0, p0.to(tl.float16))
        ds0 = tle.dsa.subview(Denominator, [0], [H], [1])
        tle.dsa.to_buffer(
            tle.dsa.to_tensor(ds0, writable=False) + tl.sum(p0, 1), bind_buffer=ds0
        )
        raw2 = tl.load(sp2)
        p1 = tl.exp(raw1.to(tl.float32) * Coefficients + 2.772588722239781)
        tl.store(pp1, p1.to(tl.float16))
        ds1 = tle.dsa.subview(Denominator, [16], [H], [1])
        tle.dsa.to_buffer(
            tle.dsa.to_tensor(ds1, writable=False) + tl.sum(p1, 1), bind_buffer=ds1
        )
        raw3 = tl.load(sp3)
        p2 = tl.exp(raw2.to(tl.float32) * Coefficients + 2.772588722239781)
        tl.store(pp2, p2.to(tl.float16))
        ds2 = tle.dsa.subview(Denominator, [32], [H], [1])
        tle.dsa.to_buffer(
            tle.dsa.to_tensor(ds2, writable=False) + tl.sum(p2, 1), bind_buffer=ds2
        )
        p3 = tl.exp(raw3.to(tl.float32) * Coefficients + 2.772588722239781)
        tl.store(pp3, p3.to(tl.float16))
        ds3 = tle.dsa.subview(Denominator, [48], [H], [1])
        tle.dsa.to_buffer(
            tle.dsa.to_tensor(ds3, writable=False) + tl.sum(p3, 1), bind_buffer=ds3
        )
    elif (
        (not MASKED)
        and (not RESIDUAL)
        and (not CONFIG.group_is_one)
        and (VR == 64)
        and (C == 32)
    ):
        H2: tl.constexpr = 32
        sp0 = tl.make_block_ptr(
            Score, (M, N), (N, 1), (sub * VR + 0, 0), (H2, N), (1, 0)
        )
        sp1 = tl.make_block_ptr(
            Score, (M, N), (N, 1), (sub * VR + 32, 0), (H2, N), (1, 0)
        )
        pp0 = tl.make_block_ptr(
            Probability, (M, N), (N, 1), (sub * VR + 0, 0), (H2, N), (1, 0)
        )
        pp1 = tl.make_block_ptr(
            Probability, (M, N), (N, 1), (sub * VR + 32, 0), (H2, N), (1, 0)
        )
        raw0 = tl.load(sp0)
        raw1 = tl.load(sp1)
        p0 = tl.exp(raw0.to(tl.float32) * Coefficients[:, None] + 2.772588722239781)
        tl.store(pp0, p0.to(tl.float16))
        ds0 = tle.dsa.subview(Denominator, [0], [H2], [1])
        tle.dsa.to_buffer(
            tle.dsa.to_tensor(ds0, writable=False) + tl.sum(p0, 1), bind_buffer=ds0
        )
        p1 = tl.exp(raw1.to(tl.float32) * Coefficients[:, None] + 2.772588722239781)
        tl.store(pp1, p1.to(tl.float16))
        ds1 = tle.dsa.subview(Denominator, [32], [H2], [1])
        tle.dsa.to_buffer(
            tle.dsa.to_tensor(ds1, writable=False) + tl.sum(p1, 1), bind_buffer=ds1
        )
    else:
        for piece in tl.range(0, VR, C, disable_licm=True, loop_unroll_factor=1):
            rows = sub * VR + piece + tl.arange(0, C)
            qp = Coefficients
            sp = tl.make_block_ptr(
                Score, (M, N), (N, 1), (sub * VR + piece, 0), (C, N), (1, 0)
            )
            if MASKED:
                if CONFIG.group_is_one:
                    qr = tile * M + rows
                else:
                    qr = tile * q_rows_per_tile + (rows >> group_shift)
                kc = column * N + tl.arange(0, N)
                anchor = qr + nk - nq
                max_col = anchor * 0 + (nk - 1)
                col_limit = tl.where(causal != 0, tl.minimum(max_col, anchor), max_col)
                valid = (qr[:, None] < nq) & (kc[None, :] <= col_limit[:, None])
            else:
                pass
            if CONFIG.group_is_one:
                scores = tl.load(sp).to(tl.float32) * qp
            else:
                scores = tl.load(sp).to(tl.float32) * qp[:, None]
            if MASKED:
                scores = tl.where(valid, scores, float("-inf"))
            else:
                pass
            ds = tle.dsa.subview(Denominator, [piece], [C], [1])
            denominator = tle.dsa.to_tensor(ds, writable=False)
            # A fixed reference (-ln(16)) avoids per-block rescaling; unsafe rows are recomputed.
            p = tl.exp(scores + 2.772588722239781)
            block_sum = tl.sum(p, 1)
            tle.dsa.to_buffer(denominator + block_sum, bind_buffer=ds)
            half = p.to(tl.float16)
            pp = tl.make_block_ptr(
                Probability, (M, N), (N, 1), (sub * VR + piece, 0), (C, N), (1, 0)
            )
            tl.store(pp, half)
            if RESIDUAL:
                rp = tl.make_block_ptr(
                    Probability + M * N,
                    (M, N),
                    (N, 1),
                    (sub * VR + piece, 0),
                    (C, N),
                    (1, 0),
                )
                tl.store(rp, (p - half.to(tl.float32)).to(tl.float16))


@triton.jit
def prepare_selected(
    Score,
    Probability,
    Flags,
    Coefficients,
    Denominator,
    batch,
    head,
    tile,
    nq,
    nk,
    column,
    sub,
    bits,
    CONFIG: tl.constexpr,
    FIRST: tl.constexpr,
    group_shift,
    causal,
):
    query_rows = CONFIG.block_m >> group_shift
    half_rows = query_rows >> 1
    rows_full = tile * query_rows + (sub + 1) * half_rows <= nq
    columns_full = (column + 1) * CONFIG.block_n <= nk
    if causal != 0:
        columns_full &= (
            column + 1
        ) * CONFIG.block_n <= tile * query_rows + sub * half_rows + nk - nq + 1
    is_full = rows_full & columns_full
    if is_full:
        prepare_block(
            Score,
            Probability,
            Flags,
            Coefficients,
            Denominator,
            batch,
            head,
            tile,
            nq,
            nk,
            column,
            sub,
            CONFIG,
            False,
            False,
            FIRST,
            group_shift,
            causal,
        )
    else:
        prepare_block(
            Score,
            Probability,
            Flags,
            Coefficients,
            Denominator,
            batch,
            head,
            tile,
            nq,
            nk,
            column,
            sub,
            CONFIG,
            False,
            True,
            FIRST,
            group_shift,
            causal,
        )


@triton.jit
def prefill_vector_main(
    Output,
    LSE,
    Cuq,
    Used,
    QBatch,
    QTile,
    Counts,
    QS,
    KS,
    VS,
    Score,
    Probability,
    Product,
    Flags,
    CONFIG: tl.constexpr,
    UnsafeCount,
    B,
    HK,
    G,
    group_shift,
    kv_head_repeat_shift,
    query_capacity,
    query_tiles,
    total_query,
    output_stride,
    cores,
    qs0,
    qs1,
    ks0,
    ks1,
    vs0,
    vs1,
    scale,
    causal,
    task_offset,
    tile_shift,
    write_lse,
    has_worklist,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    VR: tl.constexpr = M // 2
    C: tl.constexpr = (
        CONFIG.vector_elements // N if VR >= CONFIG.vector_elements // N else VR
    )
    q_rows = M >> group_shift
    group_mask = G - 1
    core = tl.program_id(0)
    sub = al.sub_vec_id().to(tl.int32)
    denominator = tle.dsa.alloc([VR], tl.float32, tle.dsa.ascend.UB)
    if CONFIG.direct_output and (not CONFIG.group_is_one):
        out_ub = tle.dsa.alloc([16, D], tl.float32, tle.dsa.ascend.UB)
    else:
        out_ub = denominator
    if has_worklist != 0:
        work_count = tl.load(Counts)
    else:
        work_count = query_tiles * B
    for linear_task in tl.range(core, work_count * HK, cores, disable_licm=True):
        if task_offset > 0:
            shifted = (linear_task + task_offset) % (query_tiles * B * HK)
            shifted_head = shifted % HK
            shifted_tile = (
                shifted // (B * HK)
                + (shifted_head >> kv_head_repeat_shift) * tile_shift
            ) % query_tiles
            task = (shifted_tile * B + shifted // HK % B) * HK + shifted_head
        else:
            task = linear_task
        if has_worklist != 0:
            batch = tl.load(QBatch + task // HK)
            tile = tl.load(QTile + task // HK)
        else:
            batch = task // HK % B
            raw_tile = task // (B * HK)
            tile = tl.where(causal != 0, query_tiles - 1 - raw_tile, raw_tile)
        head = task % HK
        phys_head = head >> kv_head_repeat_shift
        flag_task = tl.where(
            has_worklist != 0,
            task,
            (tile * B + batch) * HK + head,
        )
        begin = tl.load(Cuq + batch)
        nq = tl.load(Cuq + batch + 1) - begin
        nk = tl.load(Used + batch)
        in_bounds = tile * q_rows < nq
        vs = tl.load(VS + batch * vs0 + phys_head * vs1, mask=in_bounds, other=0.0)
        bits = vs.to(tl.int32, bitcast=True) & 2147483647
        if in_bounds & (bits <= RESIDUAL_SCALE_BITS):
            zero = ub_zero()
            tle.dsa.to_buffer(tl.full((VR,), zero, tl.float32), bind_buffer=denominator)
            if CONFIG.group_is_one:
                qs = tl.load(QS + batch * qs0 + head * qs1)
            else:
                qheads = head * G + ((sub * VR + tl.arange(0, C)) & group_mask)
                qs = tl.load(QS + batch * qs0 + qheads * qs1)
            ks = tl.load(KS + batch * ks0 + phys_head * ks1)
            coefficients = qs * ks * scale
            end = nk
            if causal != 0:
                end = tl.minimum(nk, (tile + 1) * q_rows + nk - nq)
            count = tl.cdiv(tl.maximum(end, 0), N)
            flag = Flags + flag_task * 256
            if count > 0:
                stage_sync(0, 0, True)
                score = Score + core * (2 * M * N) + 0 * M * N
                probability = Probability + core * (4 * M * N) + 0 * 2 * M * N
                prepare_selected(
                    score,
                    probability,
                    flag,
                    coefficients,
                    denominator,
                    batch,
                    head,
                    tile,
                    nq,
                    nk,
                    0,
                    sub,
                    bits,
                    CONFIG,
                    True,
                    group_shift,
                    causal,
                )
                stage_sync(0, 1, False)
                for column in tl.range(1, count, disable_licm=True):
                    slot = column & 1
                    stage_sync(slot, 0, True)
                    score = Score + core * (2 * M * N) + slot * M * N
                    probability = Probability + core * (4 * M * N) + slot * 2 * M * N
                    prepare_selected(
                        score,
                        probability,
                        flag,
                        coefficients,
                        denominator,
                        batch,
                        head,
                        tile,
                        nq,
                        nk,
                        column,
                        sub,
                        bits,
                        CONFIG,
                        False,
                        group_shift,
                        causal,
                    )
                    stage_sync(slot, 1, False)
                al.sync_block_wait("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
            else:
                pass
            output_requires = tl.zeros((16,), tl.int32)
            for piece in range(0, VR, 16):
                ds = tle.dsa.subview(denominator, [piece], [16], [1])
                sums = tle.dsa.to_tensor(ds, writable=False)
                if count > 0:
                    source = tl.make_block_ptr(
                        Product + core * (M * D),
                        (M, D),
                        (D, 1),
                        (sub * VR + piece, 0),
                        (16, D),
                        (1, 0),
                    )
                    numerator = tl.load(source)
                    # Any nonfinite FP16 P makes every PV column nonfinite for finite V.
                    sample = tl.load(
                        Product
                        + core * (M * D)
                        + (sub * VR + piece + tl.arange(0, 16)) * D
                    )
                else:
                    numerator = tl.zeros((16, D), tl.float32)
                    sample = tl.zeros((16,), tl.float32)
                query_row = tile * q_rows + (
                    (sub * VR + piece + tl.arange(0, 16)) >> group_shift
                )
                has_keys = (query_row < nq) & (nk > 0)
                if causal != 0:
                    has_keys &= query_row + nk - nq >= 0
                output_requires = output_requires | (
                    has_keys & ((sums < 1.0) | ~(tl.abs(sample) < float("inf")))
                ).to(tl.int32)
                output = numerator / tl.where(sums > 0, sums, 1)[:, None] * vs
                base = (batch.to(tl.int64) * HK + head) * query_capacity * G
                row = tile * M + sub * VR + piece
                if CONFIG.direct_output and CONFIG.group_is_one:
                    target = tl.make_block_ptr(
                        Output
                        + begin.to(tl.int64) * output_stride
                        + head.to(tl.int64) * D,
                        (nq, D),
                        (output_stride, 1),
                        (row, 0),
                        (16, D),
                        (1, 0),
                    )
                    if row + 16 <= nq:
                        tl.store(target, output.to(Output.dtype.element_ty))
                    else:
                        tl.store(
                            target,
                            output.to(Output.dtype.element_ty),
                            boundary_check=(0,),
                        )
                elif CONFIG.direct_output:
                    out_slot = tle.dsa.subview(out_ub, [0, 0], [16, D], [1, 1])
                    tle.dsa.to_buffer(output, bind_buffer=out_slot)
                    store_direct_grouped_output(
                        Output,
                        out_ub,
                        begin,
                        output_stride,
                        head,
                        tile * q_rows + (sub * VR + piece) // CONFIG.group_size,
                        nq,
                        0,
                        CONFIG.group_size,
                        16 // CONFIG.group_size,
                        D,
                    )
                else:
                    target = tl.make_block_ptr(
                        Output + base * D,
                        (query_capacity * G, D),
                        (D, 1),
                        (row, 0),
                        (16, D),
                        (1, 0),
                    )
                    tl.store(target, output.to(Output.dtype.element_ty))
                if write_lse != 0:
                    maxima = tl.full((16,), -2.772588722239781, tl.float32)
                    lse = tl.where(sums > 0, maxima + tl.log(sums), float("inf"))
                    if CONFIG.direct_output:
                        lane = tl.arange(0, 16)
                        query_row = row + lane
                        tl.store(
                            LSE
                            + head.to(tl.int64) * total_query
                            + begin.to(tl.int64)
                            + query_row,
                            lse,
                            query_row < nq,
                        )
                    else:
                        lp = tl.make_block_ptr(
                            LSE + base,
                            (query_capacity * G,),
                            (1,),
                            (row,),
                            (16,),
                            (0,),
                        )
                        tl.store(lp, lse)
            task_unsafe = tl.max(output_requires, 0)
            tl.store(flag + sub * 128, task_unsafe)
            # Only zero/nonzero is used by the subsequent native recomputation kernel.
            if task_unsafe != 0:
                tl.atomic_add(UnsafeCount, 1)
        elif in_bounds:
            tl.store(Flags + flag_task * 256 + sub * 128, 1)
            tl.atomic_add(UnsafeCount, 1)
        else:
            tl.store(Flags + flag_task * 256 + sub * 128, 0)
    al.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)


@triton.jit(do_not_specialize=_NATIVE_DO_NOT_SPECIALIZE)
def prefill_attention(
    Query,
    Key,
    Value,
    Output,
    LSE,
    Cuq,
    Used,
    QBatch,
    QTile,
    Counts,
    QS,
    KS,
    VS,
    Alibi,
    Score,
    Probability,
    Product,
    Flags,
    CONFIG: tl.constexpr,
    batch,
    kv_heads,
    group,
    group_shift,
    kv_head_repeat_shift,
    query_capacity,
    key_capacity,
    query_tiles,
    total_query,
    output_stride,
    qs0,
    qs1,
    qs2,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    scale,
    cores,
    causal,
    left,
    right,
    softcap,
    has_softcap,
    has_alibi,
    alibi_batch_stride,
    alibi_head_stride,
    query_stride,
    task_offset,
    tile_shift,
    write_lse,
    has_worklist,
    filter_flags,
    aggregate_flags,
    key_head_major,
    UnsafeCount,
):
    with al.scope(core_mode="cube"):
        prefill_cube_main(
            Query,
            Key,
            Value,
            Cuq,
            Used,
            QBatch,
            QTile,
            Counts,
            VS,
            Score,
            Probability,
            Product,
            Flags,
            CONFIG,
            batch,
            kv_heads,
            group,
            group_shift,
            kv_head_repeat_shift,
            query_capacity,
            key_capacity,
            query_tiles,
            cores,
            vs0,
            vs1,
            causal,
            query_stride,
            task_offset,
            tile_shift,
            has_worklist,
            key_head_major,
        )
    with al.scope(core_mode="vector"):
        prefill_vector_main(
            Output,
            LSE,
            Cuq,
            Used,
            QBatch,
            QTile,
            Counts,
            QS,
            KS,
            VS,
            Score,
            Probability,
            Product,
            Flags,
            CONFIG,
            UnsafeCount,
            batch,
            kv_heads,
            group,
            group_shift,
            kv_head_repeat_shift,
            query_capacity,
            query_tiles,
            total_query,
            output_stride,
            cores,
            qs0,
            qs1,
            ks0,
            ks1,
            vs0,
            vs1,
            scale,
            causal,
            task_offset,
            tile_shift,
            write_lse,
            has_worklist,
        )


# Decode kernels


@dataclass(frozen=True)
class DecodeConfig(AttentionConfig):
    head_pack: int = 4
    query_cap: int = 1
    probability_digits: int = 3
    kv_heads_const: int = 0
    write_lse: bool = False


_PREPARE_DECODE_DO_NOT_SPECIALIZE = [
    "batch",
    "key_capacity",
    "query_stride",
    "vs0",
    "vs1",
    "vs2",
    "table_stride",
    "key_stride",
    "key_page_stride",
    "value_stride",
    "value_page_stride",
    "attention_n",
    "digits",
    "q1_only",
]


_DECODE_DO_NOT_SPECIALIZE = [
    "batch",
    "kv_heads",
    "key_capacity",
    "total_query",
    "output_stride",
    "qs0",
    "qs1",
    "ks0",
    "ks1",
    "ks2",
    "vs0",
    "vs1",
    "vs2",
    "scale",
    "causal",
    "left",
    "right",
    "softcap",
    "has_softcap",
    "has_alibi",
    "alibi_batch_stride",
    "alibi_head_stride",
    "q1_only",
    "cores",
]


@triton.jit
def pack_queries_diagonal(
    Query,
    Packed,
    Cuq,
    B,
    HKG,
    D: tl.constexpr,
    SQ,
    QC: tl.constexpr,
    PACK: tl.constexpr,
    q1_only,
):
    M: tl.constexpr = QC * 4 * PACK
    DP: tl.constexpr = D * PACK
    for task in range(tl.program_id(0), B * HKG, tl.num_programs(0)):
        batch = task // HKG
        head_group = task % HKG
        begin = tl.load(Cuq + batch).to(tl.int64)
        length = tl.load(Cuq + batch + 1) - begin
        if (length > 0) & ((q1_only == 0) | (length == 1)):
            packed_base = Packed + task.to(tl.int64) * M * DP
            if PACK == 1:
                source = tl.make_block_ptr(
                    Query + begin * SQ + head_group * 4 * D,
                    (length, 4 * D),
                    (SQ, 1),
                    (0, 0),
                    (QC, 4 * D),
                    (1, 0),
                )
                target = tl.make_block_ptr(
                    packed_base,
                    (QC, 4 * D),
                    (4 * D, 1),
                    (0, 0),
                    (QC, 4 * D),
                    (1, 0),
                )
                tl.store(
                    target, tl.load(source, boundary_check=(0,), padding_option="zero")
                )
            else:
                target = tl.make_block_ptr(
                    packed_base, (M, DP), (DP, 1), (0, 0), (M, DP), (1, 0)
                )
                tl.store(target, tl.zeros((M, DP), tl.int8))
                for local_head in range(PACK):
                    for query in range(QC):
                        if query < length:
                            source = tl.make_block_ptr(
                                Query
                                + (begin + query) * SQ
                                + (head_group * PACK + local_head) * 4 * D,
                                (4, D),
                                (D, 1),
                                (0, 0),
                                (4, D),
                                (1, 0),
                            )
                            diagonal = tl.make_block_ptr(
                                packed_base,
                                (M, DP),
                                (DP, 1),
                                ((local_head * QC + query) * 4, local_head * D),
                                (4, D),
                                (1, 0),
                            )
                            tl.store(diagonal, tl.load(source))


@triton.jit
def decode_pack_key_value(
    K,
    V,
    PackedK,
    PackedV,
    Cuq,
    Table,
    Used,
    batch,
    heads: tl.constexpr,
    capacity,
    page: tl.constexpr,
    table_stride,
    sk,
    pk,
    sv,
    pv,
    D: tl.constexpr,
    Meta,
    attention_n,
    q1_only,
):
    W: tl.constexpr = heads * D
    for sequence in range(tl.program_id(0), batch, tl.num_programs(0)):
        nq = tl.load(Cuq + sequence + 1) - tl.load(Cuq + sequence)
        if (nq > 0) & ((q1_only == 0) | (nq == 1)):
            length = tl.load(Used + sequence)
            first = tl.load(Table + sequence * table_stride, length > 0, 0).to(tl.int64)
            num_pages = tl.cdiv(length, page)
            contiguous = length % attention_n == 0
            for pg_start in range(0, num_pages, 64):
                pg = pg_start + tl.arange(0, 64)
                valid_pg = pg < num_pages
                physical = tl.load(
                    Table + sequence * table_stride + pg, valid_pg, 0
                ).to(tl.int64)
                chunk_ok = (
                    tl.sum(
                        tl.where(valid_pg, (physical == first + pg).to(tl.int32), 1),
                        0,
                    )
                    == 64
                )
                contiguous = contiguous & chunk_ok
            tl.store(Meta + sequence, tl.where(contiguous, first, -1).to(tl.int32))
            if not contiguous:
                seq64 = sequence.to(tl.int64)
                for logical in range(
                    tl.cdiv(length, attention_n) * (attention_n // page)
                ):
                    source_page = tl.load(
                        Table + sequence * table_stride + logical,
                        logical * page < length,
                        0,
                    ).to(tl.int64)
                    source_k = tl.make_block_ptr(
                        K + source_page * pk,
                        (page, W),
                        (sk, 1),
                        (0, 0),
                        (page, W),
                        (1, 0),
                    )
                    target_k = tl.make_block_ptr(
                        PackedK + seq64 * capacity * W,
                        (capacity, W),
                        (W, 1),
                        (logical * page, 0),
                        (page, W),
                        (1, 0),
                    )
                    tl.store(target_k, tl.load(source_k))
                    source_v = tl.make_block_ptr(
                        V + source_page * pv,
                        (page, W),
                        (sv, 1),
                        (0, 0),
                        (page, W),
                        (1, 0),
                    )
                    target_v = tl.make_block_ptr(
                        PackedV + seq64 * capacity * W,
                        (capacity, W),
                        (W, 1),
                        (logical * page, 0),
                        (page, W),
                        (1, 0),
                    )
                    tl.store(target_v, tl.load(source_v))
        else:
            tl.store(Meta + sequence, -1)


@triton.jit(do_not_specialize=_PREPARE_DECODE_DO_NOT_SPECIALIZE)
def prepare_decode_inputs(
    Q,
    Packed,
    K,
    V,
    Key,
    Value,
    Cuq,
    Used,
    Table,
    VS,
    Flags,
    Meta,
    CONFIG: tl.constexpr,
    batch,
    key_capacity,
    query_stride,
    vs0,
    vs1,
    vs2,
    table_stride,
    key_stride,
    key_page_stride,
    value_stride,
    value_page_stride,
    attention_n,
    digits,
    q1_only,
):
    HK: tl.constexpr = CONFIG.kv_heads_const
    PACK: tl.constexpr = CONFIG.head_pack
    HKG: tl.constexpr = HK // PACK
    D: tl.constexpr = CONFIG.dim
    QC: tl.constexpr = CONFIG.query_cap
    pack_queries_diagonal(
        Q, Packed, Cuq, batch, HKG, D, query_stride, QC, PACK, q1_only
    )
    for task in range(tl.program_id(0), batch * HKG, tl.num_programs(0)):
        seq = task // HKG
        head_group = task % HKG
        nq = tl.load(Cuq + seq + 1) - tl.load(Cuq + seq)
        if (nq > 0) & ((q1_only == 0) | (nq == 1)):
            nk = tl.load(Used + seq)
            heads = head_group * PACK + tl.arange(0, PACK)
            if vs2 == 0:
                values = tl.load(VS + seq * vs0 + heads * vs1)
                maximum = tl.max(tl.abs(values), 0)
            else:
                num_scale_blocks = tl.cdiv(nk, 128)
                maximum = tl.full((), 0.0, tl.float32)
                for sb_start in range(0, num_scale_blocks, 64):
                    sb = sb_start + tl.arange(0, 64)
                    values = tl.load(
                        VS + seq * vs0 + heads[:, None] * vs1 + sb[None, :] * vs2,
                        sb[None, :] < num_scale_blocks,
                        0.0,
                    )
                    maximum = tl.maximum(maximum, tl.max(tl.max(tl.abs(values), 1), 0))
            rounding = (
                8.0
                * (tl.cdiv(nk, attention_n) + 4)
                * 5.960464477539063e-08
                * (1.0 + 0.008 * nk)
            )
            if digits == 2:
                bound = 128.0 * maximum * rounding
                index = tl.arange(0, 256)
                payload = tl.where(
                    index & 127 == 1,
                    maximum.to(tl.int32, bitcast=True),
                    bound.to(tl.int32, bitcast=True),
                )
                target = tl.make_block_ptr(
                    Flags + task * 256, (256,), (1,), (0,), (256,), (0,)
                )
                tl.store(target, payload)
            else:
                quantization = nk * (1.0 / (2.0 * 2048383.0) + 1e-09)
                bound = 128.0 * maximum * (quantization + rounding)
                tl.store(Flags + task, (~(bound <= 0.01)).to(tl.int32))
        elif digits == 2:
            target = tl.make_block_ptr(
                Flags + task * 256, (256,), (1,), (0,), (256,), (0,)
            )
            tl.store(target, tl.zeros((256,), tl.int32))
        else:
            tl.store(Flags + task, 0)
    decode_pack_key_value(
        K,
        V,
        Key,
        Value,
        Cuq,
        Table,
        Used,
        batch,
        HK,
        key_capacity,
        16,
        table_stride,
        key_stride,
        key_page_stride,
        value_stride,
        value_page_stride,
        D,
        Meta,
        attention_n,
        q1_only,
    )


@triton.jit
def decode_cube_score(
    Query, Key, Score, column_tile, nk, CONFIG: tl.constexpr, key_capacity
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    DP: tl.constexpr = CONFIG.dim * CONFIG.head_pack
    KEY_STRIDE: tl.constexpr = CONFIG.kv_heads_const * CONFIG.dim
    CN0: tl.constexpr = N if N <= 32768 // M else 32768 // M
    CN: tl.constexpr = CN0 if CN0 <= 131072 // DP else 131072 // DP
    cap = tl.multiple_of(key_capacity, N)
    query_ptr = tl.make_block_ptr(Query, (M, DP), (DP, 1), (0, 0), (M, DP), (1, 0))
    query = tl.load(query_ptr)
    for column in range(0, N, CN):
        key_ptr = tl.make_block_ptr(
            Key,
            (cap, DP),
            (KEY_STRIDE, 1),
            (column_tile * N + column, 0),
            (CN, DP),
            (1, 0),
        )
        score = tl.dot(query, tl.trans(tl.load(key_ptr)), out_dtype=tl.int32)
        target = tl.make_block_ptr(Score, (M, N), (N, 1), (0, column), (M, CN), (1, 0))
        tl.store(target, score)


@triton.jit
def decode_cube_product(
    Probability,
    Value,
    Product,
    column_tile,
    CONFIG: tl.constexpr,
    RESIDUAL: tl.constexpr,
    nk,
    key_capacity,
):
    DIGITS: tl.constexpr = CONFIG.probability_digits
    PLANES: tl.constexpr = 2 if DIGITS == 2 else 4
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    DP: tl.constexpr = CONFIG.dim * CONFIG.head_pack
    VAL_STRIDE: tl.constexpr = CONFIG.kv_heads_const * CONFIG.dim
    KN: tl.constexpr = (
        256
        if DIGITS == 2 and CONFIG.query_cap == 1 and (N >= 256)
        else 512 if N >= 512 else N
    )
    cap = tl.multiple_of(key_capacity, N)
    accumulator = tl.zeros((PLANES * M, DP), tl.int32)
    for column in range(0, N, KN):
        vp = tl.make_block_ptr(
            Value,
            (cap, DP),
            (VAL_STRIDE, 1),
            (column_tile * N + column, 0),
            (KN, DP),
            (1, 0),
        )
        pp = tl.make_block_ptr(
            Probability, (DIGITS * M, N), (N, 1), (0, column), (PLANES * M, KN), (1, 0)
        )
        if DIGITS == 2:
            p = tl.load(pp)
        else:
            p = tl.load(pp, boundary_check=(0,), padding_option="zero")
        accumulator = tl.dot(p, tl.load(vp), accumulator, out_dtype=tl.int32)
    target = tl.make_block_ptr(
        Product, (PLANES * M, DP), (DP, 1), (0, 0), (PLANES * M, DP), (1, 0)
    )
    tl.store(target, accumulator)


@triton.jit
def cube_task(
    query,
    key_base,
    value_base,
    Score,
    Probability,
    Product,
    core,
    nq,
    nk,
    tile,
    CONFIG: tl.constexpr,
    key_capacity,
    causal,
):
    DIGITS: tl.constexpr = CONFIG.probability_digits
    PLANES: tl.constexpr = 2 if CONFIG.probability_digits == 2 else 4
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim * CONFIG.head_pack
    Q_ROWS: tl.constexpr = M // 4
    end = nk
    if causal != 0:
        end = tl.minimum(nk, (tile + 1) * Q_ROWS + nk - nq)
    else:
        pass
    count = tl.cdiv(tl.maximum(end, 0), N)
    if count > 0:
        decode_cube_score(
            query, key_base, Score + core * 2 * M * N, 0, nk, CONFIG, key_capacity
        )
        stage_sync(0, 0, False)
        for column_tile in tl.range(0, count, disable_licm=True):
            slot = column_tile % 2
            if column_tile + 1 < count:
                next_slot = (column_tile + 1) % 2
                decode_cube_score(
                    query,
                    key_base,
                    Score + (core * 2 + next_slot) * M * N,
                    column_tile + 1,
                    nk,
                    CONFIG,
                    key_capacity,
                )
                stage_sync(next_slot, 0, False)
            else:
                pass
            stage_sync(slot, 1, True)
            probability_base = Probability + (core * 2 + slot) * DIGITS * M * N
            product_base = Product + (core * 2 + slot) * PLANES * M * D
            decode_cube_product(
                probability_base,
                value_base,
                product_base,
                column_tile,
                CONFIG,
                False,
                nk,
                key_capacity,
            )
            stage_sync(slot, 2, False)
    else:
        pass


@triton.jit
def decode_cube_main(
    Query,
    Key,
    Value,
    Cuq,
    Used,
    RawK,
    RawV,
    Meta,
    ValueScale,
    Score,
    Probability,
    Product,
    CONFIG: tl.constexpr,
    B,
    key_capacity,
    causal,
    q1_only,
    cores,
):
    M: tl.constexpr = CONFIG.block_m
    D: tl.constexpr = CONFIG.dim
    PACK: tl.constexpr = CONFIG.head_pack
    HK: tl.constexpr = CONFIG.kv_heads_const
    HKG: tl.constexpr = HK // PACK
    core = tl.program_id(0)
    for task in tl.range(core, B * HKG, cores, disable_licm=True):
        batch = task // HKG
        head = task % HKG
        nq = tl.load(Cuq + batch + 1) - tl.load(Cuq + batch)
        nk = tl.load(Used + batch)
        if (nq > 0) & ((q1_only == 0) | (nq == 1)):
            batch64 = batch.to(tl.int64)
            query = Query + (batch64 * HKG + head) * M * D * PACK
            first = tl.load(Meta + batch).to(tl.int64)
            if first >= 0:
                cube_task(
                    query,
                    RawK + (first * 16 * HK + head * PACK) * D,
                    RawV + (first * 16 * HK + head * PACK) * D,
                    Score,
                    Probability,
                    Product,
                    core,
                    nq,
                    nk,
                    0,
                    CONFIG,
                    key_capacity,
                    causal,
                )
            else:
                cube_task(
                    query,
                    Key + (batch64 * key_capacity * HK + head * PACK) * D,
                    Value + (batch64 * key_capacity * HK + head * PACK) * D,
                    Score,
                    Probability,
                    Product,
                    core,
                    nq,
                    nk,
                    0,
                    CONFIG,
                    key_capacity,
                    causal,
                )
    al.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_S)


@triton.jit
def decode_softmax_block(
    Score,
    Probability,
    QueryScale,
    KeyScale,
    ValueScale,
    Alibi,
    MaxState,
    SumState,
    AlphaState,
    batch,
    head,
    tile,
    nq,
    nk,
    column_tile,
    sub,
    CONFIG: tl.constexpr,
    qs0,
    qs1,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    scale,
    causal,
    left,
    right,
    softcap,
    has_softcap,
    has_alibi,
    alibi_batch_stride,
    alibi_head_stride,
):
    DIGITS: tl.constexpr = CONFIG.probability_digits
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    VR: tl.constexpr = M // 2
    G: tl.constexpr = 4
    CHUNK: tl.constexpr = CONFIG.block_m // 2 if CONFIG.query_cap > 1 else G
    PAD: tl.constexpr = 1 if CONFIG.query_cap > 1 else 2
    QSHIFT: tl.constexpr = (
        0
        if CONFIG.query_cap == 1
        else 1 if CONFIG.query_cap == 2 else 2 if CONFIG.query_cap == 4 else 3
    )
    columns = column_tile * N + tl.arange(0, N)
    descale_block = column_tile * (N // 128)
    slot = column_tile % 2
    for piece in tl.range(0, VR, CHUNK, loop_unroll_factor=1, disable_licm=True):
        query_rows = sub * VR + piece + tl.arange(0, CHUNK) >> 2 & CONFIG.query_cap - 1
        kv_head = head * CONFIG.head_pack + (sub * VR + piece >> QSHIFT + 2)
        query_heads = kv_head * G + (sub * VR + piece + tl.arange(0, CHUNK) & 3)
        valid_rows = query_rows < nq
        query_scale = tl.load(
            QueryScale + batch * qs0 + query_heads * qs1,
            valid_rows,
            0,
        )
        sp = tl.make_block_ptr(
            Score, (M, N), (N, 1), (sub * VR + piece, 0), (CHUNK, N), (1, 0)
        )
        scores = tl.load(sp).to(tl.float32)
        key_scale = tl.load(
            KeyScale + batch * ks0 + kv_head * ks1 + descale_block * ks2
        )
        scores *= (query_scale * key_scale * scale)[:, None]
        if CONFIG.has_modifiers:
            scores = apply_score_modifiers(
                scores,
                Alibi,
                batch,
                query_heads,
                query_rows,
                columns,
                nq,
                nk,
                CONFIG,
                causal,
                left,
                right,
                softcap,
                has_softcap,
                has_alibi,
                alibi_batch_stride,
                alibi_head_stride,
            )
            scores *= 0.6931471805599453
        else:
            full_cols = (column_tile + 1) * N <= nk
            if causal != 0:
                full_cols &= (column_tile + 1) * N <= nk - nq + 1
            if not full_cols:
                anchor = query_rows + nk - nq
                col_limit = tl.where(causal != 0, tl.minimum(nk - 1, anchor), nk - 1)
                valid = (query_rows[:, None] < nq) & (
                    columns[None, :] <= col_limit[:, None]
                )
                scores = tl.where(valid, scores, float("-inf"))
        max_slot = tle.dsa.subview(MaxState, [piece * PAD], [CHUNK], [1])
        sum_slot = tle.dsa.subview(SumState, [piece * PAD], [CHUNK], [1])
        alpha_slot = tle.dsa.subview(
            AlphaState, [slot * VR * PAD + piece * PAD], [CHUNK], [1]
        )
        maximum = tle.dsa.to_tensor(max_slot, writable=False)
        denominator = tle.dsa.to_tensor(sum_slot, writable=False)
        block_maximum = tl.max(scores, 1)
        new_maximum = tl.maximum(maximum, block_maximum)
        safe_maximum = tl.where(new_maximum == float("-inf"), 0, new_maximum)
        alpha = tl.exp(maximum - safe_maximum)
        if DIGITS == 2:
            safe_block_maximum = tl.where(
                block_maximum == float("-inf"), 0.0, block_maximum
            )
            beta = tl.exp(block_maximum - safe_maximum)
            probability = tl.exp(scores - safe_block_maximum[:, None])
            new_denominator = denominator * alpha + beta * tl.sum(probability, 1)
        else:
            probability = tl.exp(scores - safe_maximum[:, None])
            new_denominator = denominator * alpha + tl.sum(probability, 1)
        tle.dsa.to_buffer(alpha, bind_buffer=alpha_slot)
        if DIGITS == 2:
            beta_slot = tle.dsa.subview(
                AlphaState, [3 * VR * PAD + slot * VR * PAD + piece * PAD], [CHUNK], [1]
            )
            tle.dsa.to_buffer(beta, bind_buffer=beta_slot)
        else:
            pass
        tle.dsa.to_buffer(new_maximum, bind_buffer=max_slot)
        tle.dsa.to_buffer(new_denominator, bind_buffer=sum_slot)
        remainder = probability
        for digit in tl.static_range(DIGITS):
            integer = tl.floor(remainder * 127.0 ** (digit + 1) + 0.5)
            quantized = al.cast(integer, tl.int8, overflow_mode="saturate")
            pp = tl.make_block_ptr(
                Probability + digit * M * N,
                (M, N),
                (N, 1),
                (sub * VR + piece, 0),
                (CHUNK, N),
                (1, 0),
            )
            tl.store(pp, quantized)
            if (DIGITS == 2) or (digit + 1 < DIGITS):
                remainder -= integer * (1.0 / 127.0 ** (digit + 1))
        if DIGITS == 2:
            error_slot = tle.dsa.subview(
                AlphaState, [2 * VR * PAD + piece * PAD], [CHUNK], [1]
            )
            previous_error = tle.dsa.to_tensor(error_slot, writable=False)
            value_scale = tl.load(
                ValueScale + batch * vs0 + kv_head * vs1 + descale_block * vs2
            )
            block_error = (
                128.0 * tl.abs(value_scale) * tl.sum(tl.abs(remainder) + 2e-08, 1)
            )
            tle.dsa.to_buffer(
                previous_error * alpha + block_error * beta, bind_buffer=error_slot
            )
        else:
            pass


@triton.jit
def decode_accumulate_product(
    Product,
    ValueScale,
    AccState,
    AlphaState,
    batch,
    head,
    column_tile,
    sub,
    CONFIG: tl.constexpr,
    vs0,
    vs1,
    vs2,
):
    DIGITS: tl.constexpr = CONFIG.probability_digits
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    DP: tl.constexpr = D * CONFIG.head_pack
    VR: tl.constexpr = M // 2
    G: tl.constexpr = 4
    QSHIFT: tl.constexpr = (
        0
        if CONFIG.query_cap == 1
        else 1 if CONFIG.query_cap == 2 else 2 if CONFIG.query_cap == 4 else 3
    )
    PAD: tl.constexpr = 1 if CONFIG.query_cap > 1 else 2
    C: tl.constexpr = VR if CONFIG.query_cap > 1 else G
    slot = column_tile % 2
    for piece in range(0, VR, C):
        local_head = sub * VR + piece >> QSHIFT + 2
        kv_head = head * CONFIG.head_pack + local_head
        value_scale = tl.load(
            ValueScale + batch * vs0 + kv_head * vs1 + column_tile * (N // 128) * vs2
        )
        acc_slot = tle.dsa.subview(AccState, [piece, 0], [C, D], [1, 1])
        alpha_slot = tle.dsa.subview(
            AlphaState, [slot * VR * PAD + piece * PAD], [C], [1]
        )
        accumulator = tle.dsa.to_tensor(acc_slot, writable=False)
        alpha = tle.dsa.to_tensor(alpha_slot, writable=False)
        if DIGITS == 2:
            beta_slot = tle.dsa.subview(
                AlphaState, [3 * VR * PAD + slot * VR * PAD + piece * PAD], [C], [1]
            )
            beta = tle.dsa.to_tensor(beta_slot, writable=False)
        else:
            pass
        product = tl.zeros((C, D), tl.float32)
        for digit in tl.static_range(DIGITS):
            source = tl.make_block_ptr(
                Product + digit * M * DP,
                (M, DP),
                (DP, 1),
                (sub * VR + piece, local_head * D),
                (C, D),
                (1, 0),
            )
            product += tl.load(source).to(tl.float32) * (1.0 / 127.0 ** (digit + 1))
        if DIGITS == 2:
            tle.dsa.to_buffer(
                accumulator * alpha[:, None] + product * (value_scale * beta)[:, None],
                bind_buffer=acc_slot,
            )
        else:
            tle.dsa.to_buffer(
                accumulator * alpha[:, None] + product * value_scale,
                bind_buffer=acc_slot,
            )


@triton.jit
def write_single_output(
    Output,
    LSE,
    Cuq,
    AccState,
    MaxState,
    SumState,
    batch,
    head,
    sub,
    CONFIG: tl.constexpr,
    Flags,
    nk,
    task,
    ErrorState,
    output_stride,
    total_query,
):
    DIGITS: tl.constexpr = CONFIG.probability_digits
    G: tl.constexpr = 4
    D: tl.constexpr = CONFIG.dim
    VR: tl.constexpr = CONFIG.block_m // 2
    QSHIFT: tl.constexpr = (
        0
        if CONFIG.query_cap == 1
        else 1 if CONFIG.query_cap == 2 else 2 if CONFIG.query_cap == 4 else 3
    )
    PAD: tl.constexpr = 1 if CONFIG.query_cap > 1 else 2
    begin = tl.load(Cuq + batch).to(tl.int64)
    nq = tl.load(Cuq + batch + 1) - begin
    if DIGITS == 2:
        metadata = Flags + task * 256 + sub * 128
        rounding_bound = tl.load(metadata).to(tl.float32, bitcast=True)
        unsafe = tl.full((), 0, tl.int32)
    else:
        pass
    if CONFIG.query_cap > 1:
        # When query_cap > 1, PAD == 1 so 4-element float32 subviews at odd
        # piece offsets violate Ascend's 32-byte UB alignment. Read the full
        # 32B-aligned VR state once, write normalized rows back into AccState,
        # and store each (G, D) query slice directly without tl.reshape (which
        # triggers a BiShengHIR memref.expand_shape UB address-space bug).
        Q_CHUNK: tl.constexpr = VR // G
        base_query = (sub * VR >> 2) & (CONFIG.query_cap - 1)
        local_head = sub * VR >> (QSHIFT + 2)
        query_head = (head * CONFIG.head_pack + local_head) * G
        if base_query < nq:
            acc_slot = tle.dsa.subview(AccState, [0, 0], [VR, D], [1, 1])
            sum_slot = tle.dsa.subview(SumState, [0], [VR], [1])
            accumulator = tle.dsa.to_tensor(acc_slot, writable=False)
            denominator = tle.dsa.to_tensor(sum_slot, writable=False)
            if DIGITS == 2:
                error_slot = tle.dsa.subview(ErrorState, [2 * VR], [VR], [1])
                quantization_bound = tle.dsa.to_tensor(
                    error_slot, writable=False
                ) / tl.where(denominator > 0, denominator, 1)
                valid_rows = (base_query + (tl.arange(0, VR) >> 2)) < nq
                bound = tl.where(
                    valid_rows & (denominator > 0),
                    quantization_bound + rounding_bound,
                    0.0,
                )
                unsafe = tl.maximum(unsafe, tl.max((~(bound <= 0.01)).to(tl.int32), 0))
            else:
                pass
            output = accumulator / tl.where(denominator > 0, denominator, 1)[:, None]
            tle.dsa.to_buffer(output, bind_buffer=acc_slot)
            for q_idx in tl.static_range(Q_CHUNK):
                if base_query + q_idx < nq:
                    row_slot = tle.dsa.subview(AccState, [q_idx * G, 0], [G, D], [1, 1])
                    row_out = tle.dsa.to_tensor(row_slot, writable=False)
                    target = tl.make_block_ptr(
                        Output
                        + (begin + base_query + q_idx) * output_stride
                        + query_head * D,
                        (G, D),
                        (D, 1),
                        (0, 0),
                        (G, D),
                        (1, 0),
                    )
                    tl.store(target, row_out.to(Output.dtype.element_ty))
                else:
                    pass
            if CONFIG.write_lse:
                max_slot = tle.dsa.subview(MaxState, [0], [VR], [1])
                maximum = tle.dsa.to_tensor(max_slot, writable=False)
                lse = tl.where(
                    denominator > 0,
                    maximum + tl.log(denominator),
                    float("inf"),
                )
                rows = tl.arange(0, VR)
                q_rows = base_query + (rows >> 2)
                q_heads = query_head + (rows & 3)
                tl.store(
                    LSE + q_heads.to(tl.int64) * total_query + begin + q_rows,
                    lse,
                    mask=q_rows < nq,
                )
            else:
                pass
        else:
            pass
    else:
        for piece in range(0, VR, G):
            query_index = sub * VR + piece >> 2 & CONFIG.query_cap - 1
            local_head = sub * VR + piece >> QSHIFT + 2
            query_head = (head * CONFIG.head_pack + local_head) * G
            if query_index < nq:
                acc_slot = tle.dsa.subview(AccState, [piece, 0], [G, D], [1, 1])
                sum_slot = tle.dsa.subview(SumState, [piece * PAD], [G], [1])
                accumulator = tle.dsa.to_tensor(acc_slot, writable=False)
                denominator = tle.dsa.to_tensor(sum_slot, writable=False)
                if DIGITS == 2:
                    error_slot = tle.dsa.subview(
                        ErrorState, [2 * VR * PAD + piece * PAD], [G], [1]
                    )
                    quantization_bound = tle.dsa.to_tensor(
                        error_slot, writable=False
                    ) / tl.where(denominator > 0, denominator, 1)
                    bound = tl.where(
                        denominator > 0, quantization_bound + rounding_bound, 0.0
                    )
                    unsafe = tl.maximum(
                        unsafe, tl.max((~(bound <= 0.01)).to(tl.int32), 0)
                    )
                else:
                    pass
                output = (
                    accumulator / tl.where(denominator > 0, denominator, 1)[:, None]
                )
                target = tl.make_block_ptr(
                    Output + (begin + query_index) * output_stride + query_head * D,
                    (G, D),
                    (D, 1),
                    (0, 0),
                    (G, D),
                    (1, 0),
                )
                tl.store(target, output.to(Output.dtype.element_ty))
                if CONFIG.write_lse:
                    max_slot = tle.dsa.subview(MaxState, [piece * PAD], [G], [1])
                    maximum = tle.dsa.to_tensor(max_slot, writable=False)
                    lse = tl.where(
                        denominator > 0,
                        maximum + tl.log(denominator),
                        float("inf"),
                    )
                    tl.store(
                        LSE
                        + (query_head + tl.arange(0, G)).to(tl.int64) * total_query
                        + begin
                        + query_index,
                        lse,
                    )
                else:
                    pass
            else:
                pass
    if DIGITS == 2:
        flag_target = tl.make_block_ptr(metadata, (128,), (1,), (0,), (128,), (0,))
        tl.store(flag_target, tl.full((128,), unsafe, tl.int32))
    else:
        pass


@triton.jit
def decode_vector_main(
    Output,
    LSE,
    Cuq,
    Used,
    QueryScale,
    KeyScale,
    ValueScale,
    Alibi,
    Score,
    Probability,
    Product,
    Flags,
    CONFIG: tl.constexpr,
    B,
    total_query,
    output_stride,
    qs0,
    qs1,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    scale,
    causal,
    left,
    right,
    softcap,
    has_softcap,
    has_alibi,
    alibi_batch_stride,
    alibi_head_stride,
    q1_only,
    cores,
):
    DIGITS: tl.constexpr = CONFIG.probability_digits
    PLANES: tl.constexpr = 2 if CONFIG.probability_digits == 2 else 4
    SLOTS: tl.constexpr = 5 if DIGITS == 2 else 2
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    VR: tl.constexpr = M // 2
    PAD: tl.constexpr = 1 if CONFIG.query_cap > 1 else 2
    G: tl.constexpr = 4
    HK: tl.constexpr = CONFIG.kv_heads_const // CONFIG.head_pack
    core = tl.program_id(0)
    sub = al.sub_vec_id().to(tl.int32)
    max_state = tle.dsa.alloc([VR * PAD], tl.float32, tle.dsa.ascend.UB)
    sum_state = tle.dsa.alloc([VR * PAD], tl.float32, tle.dsa.ascend.UB)
    alpha_state = tle.dsa.alloc([SLOTS * VR * PAD], tl.float32, tle.dsa.ascend.UB)
    acc_state = tle.dsa.alloc([VR, D], tl.float32, tle.dsa.ascend.UB)
    for task in tl.range(core, B * HK, cores, disable_licm=True):
        tile = 0
        batch = task // HK % B
        head = task % HK
        nq = tl.load(Cuq + batch + 1) - tl.load(Cuq + batch)
        nk = tl.load(Used + batch)
        if (tile * (M // G) < nq) & ((q1_only == 0) | (nq == 1)):
            zero = ub_zero()
            negative_infinity = (zero.to(tl.uint32, bitcast=True) | 0xFF800000).to(
                tl.float32, bitcast=True
            )
            tle.dsa.to_buffer(
                tl.full((VR * PAD,), negative_infinity, tl.float32),
                bind_buffer=max_state,
            )
            tle.dsa.to_buffer(
                tl.full((VR * PAD,), zero, tl.float32), bind_buffer=sum_state
            )
            tle.dsa.to_buffer(tl.full((VR, D), zero, tl.float32), bind_buffer=acc_state)
            if DIGITS == 2:
                error_state = tle.dsa.subview(
                    alpha_state, [2 * VR * PAD], [VR * PAD], [1]
                )
                tle.dsa.to_buffer(
                    tl.full((VR * PAD,), zero, tl.float32), bind_buffer=error_state
                )
            else:
                pass
            end = nk
            if causal != 0:
                end = tl.minimum(nk, (tile + 1) * (M // G) + nk - nq)
            else:
                pass
            count = tl.cdiv(tl.maximum(end, 0), N)
            if count > 0:
                stage_sync(0, 0, True)
                decode_softmax_block(
                    Score + core * 2 * M * N,
                    Probability + core * 2 * DIGITS * M * N,
                    QueryScale,
                    KeyScale,
                    ValueScale,
                    Alibi,
                    max_state,
                    sum_state,
                    alpha_state,
                    batch,
                    head,
                    tile,
                    nq,
                    nk,
                    0,
                    sub,
                    CONFIG,
                    qs0,
                    qs1,
                    ks0,
                    ks1,
                    ks2,
                    vs0,
                    vs1,
                    vs2,
                    scale,
                    causal,
                    left,
                    right,
                    softcap,
                    has_softcap,
                    has_alibi,
                    alibi_batch_stride,
                    alibi_head_stride,
                )
                stage_sync(0, 1, False)
                for column_tile in tl.range(0, count, disable_licm=True):
                    slot = column_tile % 2
                    if column_tile + 1 < count:
                        next_slot = (column_tile + 1) % 2
                        stage_sync(next_slot, 0, True)
                        decode_softmax_block(
                            Score + (core * 2 + next_slot) * M * N,
                            Probability + (core * 2 + next_slot) * DIGITS * M * N,
                            QueryScale,
                            KeyScale,
                            ValueScale,
                            Alibi,
                            max_state,
                            sum_state,
                            alpha_state,
                            batch,
                            head,
                            tile,
                            nq,
                            nk,
                            column_tile + 1,
                            sub,
                            CONFIG,
                            qs0,
                            qs1,
                            ks0,
                            ks1,
                            ks2,
                            vs0,
                            vs1,
                            vs2,
                            scale,
                            causal,
                            left,
                            right,
                            softcap,
                            has_softcap,
                            has_alibi,
                            alibi_batch_stride,
                            alibi_head_stride,
                        )
                        stage_sync(next_slot, 1, False)
                    else:
                        pass
                    stage_sync(slot, 2, True)
                    decode_accumulate_product(
                        Product + (core * 2 + slot) * PLANES * M * D * CONFIG.head_pack,
                        ValueScale,
                        acc_state,
                        alpha_state,
                        batch,
                        head,
                        column_tile,
                        sub,
                        CONFIG,
                        vs0,
                        vs1,
                        vs2,
                    )
            else:
                pass
            write_single_output(
                Output,
                LSE,
                Cuq,
                acc_state,
                max_state,
                sum_state,
                batch,
                head,
                sub,
                CONFIG,
                Flags,
                nk,
                task,
                alpha_state,
                output_stride,
                total_query,
            )
        else:
            pass
    al.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_S)


@triton.jit
def replay_ready(WAIT: tl.constexpr):
    if WAIT:
        al.sync_block_wait("cube", "vector", 0, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
    else:
        al.sync_block_set("cube", "vector", 0, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


@triton.jit
def replay_consumed(WAIT: tl.constexpr):
    if WAIT:
        al.sync_block_wait("vector", "cube", 1, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)
    else:
        al.sync_block_set("vector", "cube", 1, PIPE.PIPE_MTE2, PIPE.PIPE_FIX)


@triton.jit
def replay_cube_task(Query, Key, Score, nk, CONFIG: tl.constexpr, key_capacity):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    for column in range(tl.cdiv(nk, N)):
        decode_cube_score(
            Query, Key, Score + column * M * N, column, nk, CONFIG, key_capacity
        )
    replay_ready(False)
    replay_consumed(True)


@triton.jit
def replay_cube_main(
    Query,
    Key,
    RawK,
    Meta,
    Cuq,
    Used,
    Flags,
    Score,
    CONFIG: tl.constexpr,
    B,
    key_capacity,
    cores,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    PACK: tl.constexpr = CONFIG.head_pack
    HK: tl.constexpr = CONFIG.kv_heads_const
    HKG: tl.constexpr = HK // PACK
    BLOCKS = tl.cdiv(key_capacity, N)
    core = tl.program_id(0)
    for task in tl.range(core, B * HKG, cores, disable_licm=True):
        batch = task // HKG
        head = task % HKG
        if CONFIG.probability_digits == 2:
            flag = tl.load(Flags + task * 256, volatile=True) | tl.load(
                Flags + task * 256 + 128, volatile=True
            )
        else:
            flag = tl.load(Flags + task, volatile=True)
        if flag != 0:
            nk = tl.load(Used + batch)
            first = tl.load(Meta + batch).to(tl.int64)
            query = Query + task.to(tl.int64) * M * D * PACK
            target = Score + core * BLOCKS * M * N
            if first >= 0:
                replay_cube_task(
                    query,
                    RawK + (first * 16 * HK + head * PACK) * D,
                    target,
                    nk,
                    CONFIG,
                    key_capacity,
                )
            else:
                replay_cube_task(
                    query,
                    Key + (batch.to(tl.int64) * key_capacity * HK + head * PACK) * D,
                    target,
                    nk,
                    CONFIG,
                    key_capacity,
                )
    al.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)


@triton.jit
def replay_score_values(
    Score,
    QS,
    KS,
    Alibi,
    batch,
    query_head,
    kv_head,
    query,
    nq,
    nk,
    column,
    offset,
    logical_row,
    CONFIG: tl.constexpr,
    qs0,
    qs1,
    ks0,
    ks1,
    ks2,
    scale,
    causal,
    left,
    right,
    softcap,
    has_softcap,
    has_alibi,
    alibi_batch_stride,
    alibi_head_stride,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    columns = column * N + offset + tl.arange(0, 64)
    values = tl.load(
        Score + column * M * N + logical_row * N + offset + tl.arange(0, 64)
    ).to(tl.float32)
    qs = tl.load(QS + batch * qs0 + query_head * qs1)
    ks = tl.load(KS + batch * ks0 + kv_head * ks1 + column * (N // 128) * ks2)
    values *= qs * ks * scale
    scores = apply_score_modifiers(
        values[None, :],
        Alibi,
        batch,
        tl.full((1,), query_head, tl.int32),
        tl.full((1,), query, tl.int32),
        columns,
        nq,
        nk,
        CONFIG,
        causal,
        left,
        right,
        softcap,
        has_softcap,
        has_alibi,
        alibi_batch_stride,
        alibi_head_stride,
    )
    return tl.reshape(scores, (64,))


@triton.jit
def replay_rows(
    Score,
    Value,
    Output,
    QS,
    KS,
    VS,
    Alibi,
    begin,
    batch,
    head,
    sub,
    nq,
    nk,
    CONFIG: tl.constexpr,
    kv_heads,
    key_capacity,
    output_stride,
    qs0,
    qs1,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    scale,
    causal,
    left,
    right,
    softcap,
    has_softcap,
    has_alibi,
    alibi_batch_stride,
    alibi_head_stride,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    G: tl.constexpr = 4
    VR: tl.constexpr = M // 2
    QSHIFT: tl.constexpr = (
        0
        if CONFIG.query_cap == 1
        else 1 if CONFIG.query_cap == 2 else 2 if CONFIG.query_cap == 4 else 3
    )
    for local_row in range(VR):
        logical_row = sub * VR + local_row
        query = logical_row >> 2 & CONFIG.query_cap - 1
        local_head = logical_row >> QSHIFT + 2
        kv_head = head * CONFIG.head_pack + local_head
        query_head = kv_head * G + (logical_row & 3)
        if query < nq:
            maximum = tl.full((), float("-inf"), tl.float32)
            for column in range(tl.cdiv(nk, N)):
                for offset in range(0, N, 64):
                    score = replay_score_values(
                        Score,
                        QS,
                        KS,
                        Alibi,
                        batch,
                        query_head,
                        kv_head,
                        query,
                        nq,
                        nk,
                        column,
                        offset,
                        logical_row,
                        CONFIG,
                        qs0,
                        qs1,
                        ks0,
                        ks1,
                        ks2,
                        scale,
                        causal,
                        left,
                        right,
                        softcap,
                        has_softcap,
                        has_alibi,
                        alibi_batch_stride,
                        alibi_head_stride,
                    )
                    maximum = tl.maximum(maximum, tl.max(score, 0))
            safe_maximum = tl.where(maximum == float("-inf"), 0, maximum)
            numerator = tl.zeros((D,), tl.float32)
            denominator = tl.full((), 0.0, tl.float32)
            for column in range(tl.cdiv(nk, N)):
                v_scale = tl.load(
                    VS + batch * vs0 + kv_head * vs1 + column * (N // 128) * vs2
                )
                for offset in range(0, N, 64):
                    score = replay_score_values(
                        Score,
                        QS,
                        KS,
                        Alibi,
                        batch,
                        query_head,
                        kv_head,
                        query,
                        nq,
                        nk,
                        column,
                        offset,
                        logical_row,
                        CONFIG,
                        qs0,
                        qs1,
                        ks0,
                        ks1,
                        ks2,
                        scale,
                        causal,
                        left,
                        right,
                        softcap,
                        has_softcap,
                        has_alibi,
                        alibi_batch_stride,
                        alibi_head_stride,
                    )
                    probability = tl.exp2(score - safe_maximum)
                    denominator += tl.sum(probability, 0)
                    vp = tl.make_block_ptr(
                        Value,
                        (key_capacity, CONFIG.head_pack * D),
                        (kv_heads * D, 1),
                        (column * N + offset, local_head * D),
                        (64, D),
                        (1, 0),
                    )
                    values = tl.load(vp).to(tl.float32)
                    numerator += tl.sum(probability[:, None] * values, 0) * v_scale
            output = numerator / tl.where(denominator > 0, denominator, 1)
            tl.store(
                Output
                + (begin + query) * output_stride
                + query_head * D
                + tl.arange(0, D),
                output.to(Output.dtype.element_ty),
            )
        else:
            pass


@triton.jit
def replay_vector_main(
    Value,
    RawV,
    Meta,
    Output,
    Cuq,
    Used,
    QS,
    KS,
    VS,
    Alibi,
    Flags,
    Score,
    CONFIG: tl.constexpr,
    B,
    kv_heads,
    key_capacity,
    output_stride,
    qs0,
    qs1,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    scale,
    causal,
    left,
    right,
    softcap,
    has_softcap,
    has_alibi,
    alibi_batch_stride,
    alibi_head_stride,
    cores,
):
    M: tl.constexpr = CONFIG.block_m
    N: tl.constexpr = CONFIG.block_n
    D: tl.constexpr = CONFIG.dim
    PACK: tl.constexpr = CONFIG.head_pack
    HK: tl.constexpr = CONFIG.kv_heads_const
    HKG: tl.constexpr = HK // PACK
    BLOCKS = tl.cdiv(key_capacity, N)
    core = tl.program_id(0)
    sub = al.sub_vec_id().to(tl.int32)
    for task in tl.range(core, B * HKG, cores, disable_licm=True):
        if CONFIG.probability_digits == 2:
            flag_pointer = tl.make_block_ptr(
                Flags + task * 256, (256,), (1,), (0,), (256,), (0,)
            )
            flag = tl.max(tl.load(flag_pointer), 0)
        else:
            flag = tl.load(Flags + task)
        if flag != 0:
            batch = task // HKG
            head = task % HKG
            begin = tl.load(Cuq + batch).to(tl.int64)
            nq = tl.load(Cuq + batch + 1) - begin
            nk = tl.load(Used + batch)
            first = tl.load(Meta + batch).to(tl.int64)
            replay_ready(True)
            if first >= 0:
                replay_rows(
                    Score + core * BLOCKS * M * N,
                    RawV + (first * 16 * HK + head * PACK) * D,
                    Output,
                    QS,
                    KS,
                    VS,
                    Alibi,
                    begin,
                    batch,
                    head,
                    sub,
                    nq,
                    nk,
                    CONFIG,
                    kv_heads,
                    key_capacity,
                    output_stride,
                    qs0,
                    qs1,
                    ks0,
                    ks1,
                    ks2,
                    vs0,
                    vs1,
                    vs2,
                    scale,
                    causal,
                    left,
                    right,
                    softcap,
                    has_softcap,
                    has_alibi,
                    alibi_batch_stride,
                    alibi_head_stride,
                )
            else:
                replay_rows(
                    Score + core * BLOCKS * M * N,
                    Value + (batch.to(tl.int64) * key_capacity * HK + head * PACK) * D,
                    Output,
                    QS,
                    KS,
                    VS,
                    Alibi,
                    begin,
                    batch,
                    head,
                    sub,
                    nq,
                    nk,
                    CONFIG,
                    kv_heads,
                    key_capacity,
                    output_stride,
                    qs0,
                    qs1,
                    ks0,
                    ks1,
                    ks2,
                    vs0,
                    vs1,
                    vs2,
                    scale,
                    causal,
                    left,
                    right,
                    softcap,
                    has_softcap,
                    has_alibi,
                    alibi_batch_stride,
                    alibi_head_stride,
                )
            replay_consumed(False)
        else:
            pass
    al.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)


@triton.jit(do_not_specialize=_DECODE_DO_NOT_SPECIALIZE)
def decode_attention_kernel(
    Query,
    Key,
    Value,
    Output,
    LSE,
    Cuq,
    Used,
    RawK,
    RawV,
    Meta,
    QS,
    KS,
    VS,
    Alibi,
    Score,
    Probability,
    Product,
    Flags,
    ReplayScore,
    CONFIG: tl.constexpr,
    batch,
    kv_heads,
    key_capacity,
    total_query,
    output_stride,
    qs0,
    qs1,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    scale,
    causal,
    left,
    right,
    softcap,
    has_softcap,
    has_alibi,
    alibi_batch_stride,
    alibi_head_stride,
    q1_only,
    cores,
):
    with al.scope(core_mode="cube"):
        decode_cube_main(
            Query,
            Key,
            Value,
            Cuq,
            Used,
            RawK,
            RawV,
            Meta,
            VS,
            Score,
            Probability,
            Product,
            CONFIG,
            batch,
            key_capacity,
            causal,
            q1_only,
            cores,
        )
        if CONFIG.probability_digits == 2:
            al.sync_block_set("cube", "vector", 7, PIPE.PIPE_S, PIPE.PIPE_MTE2)
        replay_cube_main(
            Query,
            Key,
            RawK,
            Meta,
            Cuq,
            Used,
            Flags,
            ReplayScore,
            CONFIG,
            batch,
            key_capacity,
            cores,
        )
    with al.scope(core_mode="vector"):
        decode_vector_main(
            Output,
            LSE,
            Cuq,
            Used,
            QS,
            KS,
            VS,
            Alibi,
            Score,
            Probability,
            Product,
            Flags,
            CONFIG,
            batch,
            total_query,
            output_stride,
            qs0,
            qs1,
            ks0,
            ks1,
            ks2,
            vs0,
            vs1,
            vs2,
            scale,
            causal,
            left,
            right,
            softcap,
            has_softcap,
            has_alibi,
            alibi_batch_stride,
            alibi_head_stride,
            q1_only,
            cores,
        )
        if CONFIG.probability_digits == 2:
            al.sync_block_wait("cube", "vector", 7, PIPE.PIPE_S, PIPE.PIPE_MTE2)
        replay_vector_main(
            Value,
            RawV,
            Meta,
            Output,
            Cuq,
            Used,
            QS,
            KS,
            VS,
            Alibi,
            Flags,
            ReplayScore,
            CONFIG,
            batch,
            kv_heads,
            key_capacity,
            output_stride,
            qs0,
            qs1,
            ks0,
            ks1,
            ks2,
            vs0,
            vs1,
            vs2,
            scale,
            causal,
            left,
            right,
            softcap,
            has_softcap,
            has_alibi,
            alibi_batch_stride,
            alibi_head_stride,
            cores,
        )


def decode_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
    cuq: torch.Tensor,
    used: torch.Tensor,
    table: torch.Tensor,
    qs: torch.Tensor,
    ks: torch.Tensor,
    vs: torch.Tensor,
    max_query: int,
    max_key: int,
    scale: float,
    causal: bool,
    left: int,
    right: int,
    softcap: float,
    alibi: Optional[torch.Tensor],
    write_lse: bool,
    q1_only: bool = False,
) -> None:
    batch = cuq.shape[0] - 1
    heads = k.shape[-2]
    dim = q.shape[-1]
    query_cap = triton.next_power_of_2(max_query)
    pack = 4 if query_cap == 1 else 2 if query_cap <= 4 else 1
    digits = 2 if max_query == 1 and max_key > 1024 else 3
    planes = 2 if digits == 2 else 4
    rows = query_cap * 4 * pack
    columns = (
        (1024 if query_cap == 1 else 512)
        if (ks.stride(2) == 0 and vs.stride(2) == 0) or max_key <= 128
        else 128
    )
    capacity = triton.cdiv(max_key, columns) * columns
    groups = heads // pack
    aic_cores, aiv_cores = _get_npu_core_counts(q.device)
    cores = min(aic_cores, batch * groups)
    query = torch.empty(
        (batch, groups, rows, dim * pack), dtype=torch.int8, device=q.device
    )
    key = torch.empty((batch, capacity, heads, dim), dtype=torch.int8, device=q.device)
    value = torch.empty(
        (batch, capacity, heads, dim), dtype=torch.int8, device=q.device
    )
    metadata = torch.empty(batch, dtype=torch.int32, device=q.device)
    flag_words = 256 if digits == 2 else 1
    flags = torch.empty(batch * groups * flag_words, dtype=torch.int32, device=q.device)
    score = torch.empty((cores, 2, rows, columns), dtype=torch.int32, device=q.device)
    probability = torch.empty(
        (cores, 2, digits, rows, columns), dtype=torch.int8, device=q.device
    )
    product = torch.empty(
        (cores, 2, planes, rows, dim * pack), dtype=torch.int32, device=q.device
    )
    replay_score = torch.empty(
        (cores, triton.cdiv(capacity, columns), rows, columns),
        dtype=torch.int32,
        device=q.device,
    )
    alibi_batch_stride = 0
    alibi_head_stride = 0
    if alibi is not None:
        alibi_head_stride = alibi.stride(-1)
        if alibi.ndim == 2:
            alibi_batch_stride = alibi.stride(0)
        else:
            pass
    else:
        pass
    has_modifiers = (left >= 0 or right >= 0) or (softcap > 0) or (alibi is not None)
    prepare_configuration = DecodeConfig(
        dim=dim,
        block_m=rows,
        block_n=0,
        head_pack=pack,
        query_cap=query_cap,
        probability_digits=0,
        kv_heads_const=heads,
    )
    kernel_configuration = DecodeConfig(
        dim=dim,
        block_m=rows,
        block_n=columns,
        has_modifiers=has_modifiers,
        head_pack=pack,
        query_cap=query_cap,
        probability_digits=digits,
        kv_heads_const=heads,
        write_lse=write_lse,
    )
    prepare_decode_inputs[aiv_cores,](
        q,
        query,
        k,
        v,
        key,
        value,
        cuq,
        used,
        table,
        vs,
        flags,
        metadata,
        prepare_configuration,
        batch,
        capacity,
        q.stride(0),
        vs.stride(0),
        vs.stride(1),
        vs.stride(2),
        table.stride(0),
        k.stride(-3),
        k.stride(0),
        v.stride(-3),
        v.stride(0),
        columns,
        digits,
        1 if q1_only else 0,
    )
    decode_attention_kernel[cores,](
        query,
        key,
        value,
        output,
        lse,
        cuq,
        used,
        k,
        v,
        metadata,
        qs,
        ks,
        vs,
        alibi if alibi is not None else qs,
        score,
        probability,
        product,
        flags,
        replay_score,
        kernel_configuration,
        batch,
        heads,
        capacity,
        q.shape[0],
        output.stride(0),
        qs.stride(0),
        qs.stride(1),
        ks.stride(0),
        ks.stride(1),
        ks.stride(2),
        vs.stride(0),
        vs.stride(1),
        vs.stride(2),
        float(scale),
        1 if causal else 0,
        left,
        right,
        float(softcap) if softcap > 0 else 1.0,
        1 if softcap > 0 else 0,
        1 if alibi is not None else 0,
        alibi_batch_stride,
        alibi_head_stride,
        1 if q1_only else 0,
        cores,
        multibuffer=digits == 2 and query_cap == 1,
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
    )


# Input packing and public dispatch


@triton.jit(do_not_specialize=["B", "Q_ROWS", "N", "PAGE", "SPLIT_DECODE"])
def build_worklist(
    Cuq,
    Used,
    QueryBatch,
    QueryTile,
    KeyBatch,
    KeyPage,
    Counts,
    B,
    Q_ROWS,
    N,
    PAGE,
    SPLIT_DECODE,
    BB: tl.constexpr,
):
    sequences = tl.arange(0, BB)
    begin = tl.load(Cuq + sequences, sequences < B, 0)
    end = tl.load(Cuq + sequences + 1, sequences < B, 0)
    q_lens = end - begin
    active_prefill = (sequences < B) & ((SPLIT_DECODE == 0) | (q_lens > 1))
    query_counts = tl.where(active_prefill, tl.cdiv(q_lens, Q_ROWS), 0)
    key_lengths = tl.load(Used + sequences, sequences < B, 0)
    key_counts = tl.where(active_prefill, tl.cdiv(key_lengths, N) * (N // PAGE), 0)
    if tl.program_id(0) == 0:
        tl.store(Counts, tl.sum(query_counts, 0))
        tl.store(Counts + 1, tl.sum(key_counts, 0))
    for sequence in range(tl.program_id(0), B, tl.num_programs(0)):
        query_offset = tl.sum(tl.where(sequences < sequence, query_counts, 0), 0)
        key_offset = tl.sum(tl.where(sequences < sequence, key_counts, 0), 0)
        q_len = tl.load(Cuq + sequence + 1) - tl.load(Cuq + sequence)
        if (SPLIT_DECODE == 0) | (q_len > 1):
            query_count = tl.cdiv(q_len, Q_ROWS)
            key_count = tl.cdiv(tl.load(Used + sequence), N) * (N // PAGE)
        else:
            query_count = tl.full((), 0, tl.int32)
            key_count = tl.full((), 0, tl.int32)
        for start in range(0, query_count, 256):
            index = start + tl.arange(0, 256)
            tl.store(QueryBatch + query_offset + index, sequence, index < query_count)
            tl.store(QueryTile + query_offset + index, index, index < query_count)
        for start in range(0, key_count, 256):
            index = start + tl.arange(0, 256)
            tl.store(KeyBatch + key_offset + index, sequence, index < key_count)
            tl.store(KeyPage + key_offset + index, index, index < key_count)


@triton.jit
def pack_queries(
    Q,
    Packed,
    Cuq,
    QueryBatch,
    QueryTile,
    Counts,
    Q_ROWS,
    BLOCK: tl.constexpr,
    batch,
    heads,
    capacity,
    group: tl.constexpr,
    sq,
    D: tl.constexpr,
    HAS_WORKLIST,
):
    tiles = capacity // 16
    if HAS_WORKLIST != 0:
        count = tl.load(Counts) * heads
    else:
        count = batch * heads * tiles
    for task in range(tl.program_id(0), count, tl.num_programs(0)):
        if HAS_WORKLIST != 0:
            head = task % heads
            sequence = tl.load(QueryBatch + task // heads)
            tile = tl.load(QueryTile + task // heads)
        else:
            head = task // tiles % heads
            sequence = task // (tiles * heads)
            tile = task % tiles
        for piece in range(0, Q_ROWS, BLOCK):
            row = tile * Q_ROWS + piece
            begin_i32 = tl.load(Cuq + sequence)
            begin = begin_i32.to(tl.int64)
            length = tl.load(Cuq + sequence + 1) - begin_i32
            source = tl.make_block_ptr(
                Q + begin * sq + head * group * D,
                (length, group * D),
                (sq, 1),
                (row, 0),
                (BLOCK, group * D),
                (1, 0),
            )
            target = tl.make_block_ptr(
                Packed + (sequence.to(tl.int64) * heads + head) * capacity * group * D,
                (capacity, group * D),
                (group * D, 1),
                (row, 0),
                (BLOCK, group * D),
                (1, 0),
            )
            if row + BLOCK <= length:
                tl.store(target, tl.load(source), boundary_check=(0,))
            else:
                tl.store(
                    target,
                    tl.load(source, boundary_check=(0,), padding_option="zero"),
                    boundary_check=(0,),
                )


@triton.jit(
    do_not_specialize=[
        "Q_ROWS",
        "B",
        "HK",
        "CAP",
        "G",
        "STRIDE",
        "TOTAL",
        "WRITE_LSE",
        "HAS_WORKLIST",
    ]
)
def unpack_output(
    Packed,
    PackedLSE,
    Output,
    LSE,
    Cuq,
    QueryBatch,
    QueryTile,
    Counts,
    Q_ROWS,
    BLOCK: tl.constexpr,
    B,
    HK,
    CAP,
    G,
    D: tl.constexpr,
    STRIDE,
    TOTAL,
    WRITE_LSE,
    HAS_WORKLIST,
):
    tiles = CAP // 16
    if HAS_WORKLIST != 0:
        count = tl.load(Counts) * HK
    else:
        count = B * HK * tiles
    row_offsets = tl.arange(0, BLOCK)
    for task in range(tl.program_id(0), count, tl.num_programs(0)):
        if HAS_WORKLIST != 0:
            head = task % HK
            batch = tl.load(QueryBatch + task // HK)
            tile = tl.load(QueryTile + task // HK)
        else:
            head = task // tiles % HK
            batch = task // (tiles * HK)
            tile = task % tiles
        for piece in range(0, Q_ROWS, BLOCK):
            row = tile * Q_ROWS + piece
            begin = tl.load(Cuq + batch)
            length = tl.load(Cuq + batch + 1) - begin
            begin64 = begin.to(tl.int64)
            batch_head = (batch.to(tl.int64) * HK + head).to(tl.int64)
            packed_base = Packed + batch_head * CAP * G * D
            out_base = Output + begin64 * STRIDE + (head * G).to(tl.int64) * D
            for g in range(0, G):
                source = tl.make_block_ptr(
                    packed_base + g * D,
                    (CAP, D),
                    (G * D, 1),
                    (row, 0),
                    (BLOCK, D),
                    (1, 0),
                )
                target = tl.make_block_ptr(
                    out_base + g * D,
                    (length, D),
                    (STRIDE, 1),
                    (row, 0),
                    (BLOCK, D),
                    (1, 0),
                )
                if row + BLOCK <= length:
                    tl.store(target, tl.load(source))
                else:
                    tl.store(target, tl.load(source), boundary_check=(0,))
            if WRITE_LSE != 0:
                lse_rows = row + row_offsets
                lse_valid = (lse_rows < length) & (lse_rows < CAP)
                packed_lse_base = PackedLSE + batch_head * CAP * G
                for g in range(0, G):
                    lse_vals = tl.load(
                        packed_lse_base + lse_rows * G + g,
                        mask=lse_valid,
                        other=0.0,
                    )
                    tl.store(
                        LSE + (head * G + g).to(tl.int64) * TOTAL + begin64 + lse_rows,
                        lse_vals,
                        mask=lse_valid,
                    )


@triton.jit
def pack_key_value(
    K,
    V,
    PackedK,
    PackedV,
    Table,
    Used,
    KeyBatch,
    KeyPage,
    Counts,
    batch,
    heads: tl.constexpr,
    capacity,
    page: tl.constexpr,
    table_stride,
    sk,
    pk,
    sv,
    pv,
    D: tl.constexpr,
    HAS_WORKLIST,
    KEY_MAJOR,
):
    pages = capacity // page
    width: tl.constexpr = heads * D
    if HAS_WORKLIST != 0:
        count = tl.load(Counts + 1)
    else:
        count = batch * pages
    for task in range(tl.program_id(0), count, tl.num_programs(0)):
        if HAS_WORKLIST != 0:
            logical_page = tl.load(KeyPage + task)
            sequence = tl.load(KeyBatch + task)
        else:
            logical_page = task % pages
            sequence = task // pages
        seq64 = sequence.to(tl.int64)
        length = tl.load(Used + sequence)
        physical_page = tl.load(
            Table + sequence * table_stride + logical_page,
            logical_page * page < length,
            0,
        ).to(tl.int64)
        value = tl.make_block_ptr(
            V + physical_page * pv,
            (page, heads, D),
            (sv, D, 1),
            (0, 0, 0),
            (page, heads, D),
            (2, 1, 0),
        )
        value_target = tl.make_block_ptr(
            PackedV + seq64 * heads * capacity * D,
            (heads, capacity, D),
            (capacity * D, D, 1),
            (0, logical_page * page, 0),
            (heads, page, D),
            (2, 1, 0),
        )
        if KEY_MAJOR != 0:
            key3 = tl.make_block_ptr(
                K + physical_page * pk,
                (page, heads, D),
                (sk, D, 1),
                (0, 0, 0),
                (page, heads, D),
                (2, 1, 0),
            )
            values3 = tl.load(key3)
            target3 = tl.make_block_ptr(
                PackedK + seq64 * heads * capacity * D,
                (heads, capacity, D),
                (capacity * D, D, 1),
                (0, logical_page * page, 0),
                (heads, page, D),
                (2, 1, 0),
            )
            tl.store(target3, tl.permute(values3, (1, 0, 2)))
        else:
            key = tl.make_block_ptr(
                K + physical_page * pk,
                (page, width),
                (sk, 1),
                (0, 0),
                (page, width),
                (1, 0),
            )
            key_target = tl.make_block_ptr(
                PackedK + seq64 * capacity * width,
                (capacity, width),
                (width, 1),
                (logical_page * page, 0),
                (page, width),
                (1, 0),
            )
            tl.store(key_target, tl.load(key))
        tl.store(value_target, tl.permute(tl.load(value).to(tl.float16), (1, 0, 2)))


@triton.jit(
    do_not_specialize=[
        "Q_ROWS",
        "B",
        "H",
        "QCAP",
        "KCAP",
        "TABLE_STRIDE",
        "SQ",
        "SK",
        "PK",
        "SV",
        "PV",
        "HAS_WORKLIST",
        "INIT_UNSAFE",
        "KEY_MAJOR",
    ]
)
def pack_inputs(
    Q,
    K,
    V,
    Query,
    Key,
    Value,
    Cuq,
    Used,
    Table,
    QBatch,
    QTile,
    Counts,
    KBatch,
    KPage,
    Q_ROWS,
    BLOCK: tl.constexpr,
    B,
    H,
    H_KV: tl.constexpr,
    QCAP,
    G: tl.constexpr,
    KCAP,
    PAGE: tl.constexpr,
    TABLE_STRIDE,
    SQ,
    SK,
    PK,
    SV,
    PV,
    D: tl.constexpr,
    HAS_WORKLIST,
    UnsafeCount,
    INIT_UNSAFE,
    DIRECT_QUERY: tl.constexpr,
    KEY_MAJOR,
):
    if INIT_UNSAFE != 0:
        if tl.program_id(0) == 0:
            tl.store(UnsafeCount, 0)
    if not DIRECT_QUERY:
        pack_queries(
            Q,
            Query,
            Cuq,
            QBatch,
            QTile,
            Counts,
            Q_ROWS,
            BLOCK,
            B,
            H,
            QCAP,
            G,
            SQ,
            D,
            HAS_WORKLIST,
        )
    pack_key_value(
        K,
        V,
        Key,
        Value,
        Table,
        Used,
        KBatch,
        KPage,
        Counts,
        B,
        H_KV,
        KCAP,
        PAGE,
        TABLE_STRIDE,
        SK,
        PK,
        SV,
        PV,
        D,
        HAS_WORKLIST,
        KEY_MAJOR,
    )


@triton.jit
def load_fallback_k_tile(
    K,
    TABLE,
    batch,
    table_stride,
    kv_head,
    hk,
    sk,
    pk,
    k_start,
    nk,
    start,
    k_row,
    n_ok,
    d,
    paged,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    if paged != 0:
        if PAGE == BLOCK_N:
            page_id = tl.load(
                TABLE + batch * table_stride + start, start * PAGE < nk, 0
            ).to(tl.int64)
            k_page = tl.make_block_ptr(
                base=K + page_id * pk + kv_head * hk,
                shape=(PAGE, D),
                strides=(sk, 1),
                offsets=(0, 0),
                block_shape=(BLOCK_N, D),
                order=(1, 0),
            )
            k = tl.trans(tl.load(k_page))
        elif PAGE == 16:
            k_rows = tl.full((BLOCK_N, D), 0, tl.int8)
            first_page = start * (BLOCK_N // PAGE)
            for page_in_tile in tl.static_range(0, BLOCK_N // PAGE):
                page_number = first_page + page_in_tile
                physical_page = tl.load(
                    TABLE + batch * table_stride + page_number,
                    page_number < (nk + PAGE - 1) // PAGE,
                    0,
                ).to(tl.int64)
                k_page = tl.make_block_ptr(
                    base=K + physical_page * pk + kv_head * hk,
                    shape=(PAGE, D),
                    strides=(sk, 1),
                    offsets=(0, 0),
                    block_shape=(PAGE, D),
                    order=(1, 0),
                )
                k_rows = tle.dsa.insert_slice(
                    k_rows,
                    tl.load(k_page),
                    offsets=[page_in_tile * PAGE, 0],
                    sizes=[PAGE, D],
                    strides=[1, 1],
                )
            k = tl.trans(k_rows)
        else:
            k = tl.load(
                K + k_row[None, :] + kv_head * hk + d[:, None],
                n_ok[None, :],
                0,
            )
    elif (start + 1) * BLOCK_N <= nk:
        k_block_ptr = tl.make_block_ptr(
            base=K + k_start * sk + kv_head * hk,
            shape=(nk, D),
            strides=(sk, 1),
            offsets=(start * BLOCK_N, 0),
            block_shape=(BLOCK_N, D),
            order=(1, 0),
        )
        k = tl.trans(tl.load(k_block_ptr))
    else:
        k = tl.load(K + k_row[None, :] + kv_head * hk + d[:, None], n_ok[None, :], 0)
    return k


@triton.jit(
    do_not_specialize=[
        "task_begin",
        "batch_size",
        "heads",
        "group",
        "max_blocks",
        "sq",
        "hq",
        "sk",
        "hk",
        "pk",
        "sv",
        "hv",
        "pv",
        "so",
        "ho",
        "qs0",
        "qs1",
        "qs2",
        "ks0",
        "ks1",
        "ks2",
        "vs0",
        "vs1",
        "vs2",
        "table_stride",
        "alibi_batch_stride",
        "alibi_head_stride",
        "total_q",
        "scale",
        "causal",
        "left",
        "right",
        "softcap",
        "has_softcap",
        "has_alibi",
        "write_lse",
        "paged",
    ]
)
def flash_int8_fwd(
    Q,
    K,
    V,
    Output,
    LSE,
    PART_OUT,
    PART_MAX,
    PART_DENOM,
    CUQ,
    CUK,
    USED,
    TABLE,
    QS,
    KS,
    VS,
    ALIBI,
    task_begin,
    batch_size,
    heads,
    group,
    max_blocks,
    sq,
    hq,
    sk,
    hk,
    pk,
    sv,
    hv,
    pv,
    so,
    ho,
    qs0,
    qs1,
    qs2,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    table_stride,
    alibi_batch_stride,
    alibi_head_stride,
    total_q,
    scale,
    causal,
    left,
    right,
    softcap,
    has_softcap,
    has_alibi,
    write_lse,
    paged,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    SPLITS: tl.constexpr,
):
    task = task_begin + tl.program_id(0)
    tile_part = task // (batch_size * heads)
    part = tile_part % SPLITS
    tile = tile_part // SPLITS
    rem = task % (batch_size * heads)
    batch = rem // heads
    kv_head = rem % heads
    lane = tl.arange(0, BLOCK_M)
    rows_per_tile = BLOCK_M // group
    q_row = tile * rows_per_tile + lane // group
    q_head = kv_head * group + lane % group
    q_start_i32 = tl.load(CUQ + batch)
    q_end_i32 = tl.load(CUQ + batch + 1)
    q_start = q_start_i32.to(tl.int64)
    nq = q_end_i32 - q_start_i32
    if paged != 0:
        k_start = tl.full((), 0, tl.int64)
        nk = tl.load(USED + batch)
    else:
        k_start_i32 = tl.load(CUK + batch)
        k_end_i32 = tl.load(CUK + batch + 1)
        k_start = k_start_i32.to(tl.int64)
        nk = k_end_i32 - k_start_i32
    row_ok = (lane < rows_per_tile * group) & (q_row < nq)
    rows_safe = tl.where(row_ok, q_row, 0).to(tl.int64)
    d = tl.arange(0, D)
    if tile * rows_per_tile < nq:
        q = tl.load(
            Q + (q_start + rows_safe[:, None]) * sq + q_head[:, None] * hq + d[None, :],
            row_ok[:, None],
            0,
        )
        q_scale = tl.load(
            QS + batch * qs0 + q_head * qs1 + q_row // DESCALE_BLOCK * qs2, row_ok, 0
        )
        maximum = tl.full((BLOCK_M,), float("-inf"), tl.float32)
        denom = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
        slope = tl.zeros((BLOCK_M,), dtype=tl.float32)
        if has_alibi != 0:
            slope = tl.load(
                ALIBI + batch * alibi_batch_stride + q_head * alibi_head_stride
            )
        else:
            pass
        first = 0
        end = nk
        if left >= 0:
            first = tl.maximum(0, tile * rows_per_tile + nk - nq - left) // BLOCK_N
        else:
            pass
        if causal != 0:
            end = tl.minimum(end, (tile + 1) * rows_per_tile + nk - nq)
        else:
            pass
        if right >= 0:
            end = tl.minimum(end, (tile + 1) * rows_per_tile + nk - nq + right)
        else:
            pass
        anchor = q_row + nk - nq
        zeros = anchor * 0
        col_lb = zeros
        if left >= 0:
            col_lb = tl.maximum(zeros, anchor - left)
        else:
            pass
        col_rb = zeros + (nk - 1)
        if causal != 0:
            col_rb = tl.minimum(col_rb, anchor)
        else:
            pass
        if right >= 0:
            col_rb = tl.minimum(col_rb, anchor + right)
        else:
            pass
        part_blocks = (max_blocks + SPLITS - 1) // SPLITS
        for start in tl.range(part * part_blocks, (part + 1) * part_blocks):
            if (start >= first) & (start < max_blocks) & (start * BLOCK_N < end):
                n = start * BLOCK_N + tl.arange(0, BLOCK_N)
                n_ok = n < nk
                n_safe = tl.where(n_ok, n, 0).to(tl.int64)
                if paged != 0:
                    k_row = virtual_to_cache_offset(
                        n_safe,
                        nk,
                        TABLE + batch * table_stride,
                        PAGE,
                        sk,
                        pk,
                        boundary_check=True,
                    ).to(tl.int64)
                    v_row = virtual_to_cache_offset(
                        n_safe,
                        nk,
                        TABLE + batch * table_stride,
                        PAGE,
                        sv,
                        pv,
                        boundary_check=True,
                    ).to(tl.int64)
                else:
                    k_row = ((k_start + n_safe) * sk).to(tl.int64)
                    v_row = ((k_start + n_safe) * sv).to(tl.int64)
                k = load_fallback_k_tile(
                    K,
                    TABLE,
                    batch,
                    table_stride,
                    kv_head,
                    hk,
                    sk,
                    pk,
                    k_start,
                    nk,
                    start,
                    k_row,
                    n_ok,
                    d,
                    paged,
                    PAGE,
                    BLOCK_N,
                    D,
                )
                descale_block = start * BLOCK_N // DESCALE_BLOCK
                ks = tl.load(KS + batch * ks0 + kv_head * ks1 + descale_block * ks2)
                vs = tl.load(VS + batch * vs0 + kv_head * vs1 + descale_block * vs2)
                scores = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32)
                scores = scores * (q_scale * ks * scale)[:, None]
                if has_softcap != 0:
                    scores = softcap * apply_softcap(
                        scores, 1.0 / softcap, is_softcap=True
                    )
                else:
                    pass
                if has_alibi != 0:
                    scores = apply_alibi(
                        scores,
                        n,
                        q_row,
                        nq,
                        nk,
                        is_causal=False,
                        is_alibi=True,
                        alibi_slope=slope[:, None],
                    )
                else:
                    pass
                scores = tl.where(
                    (n[None, :] < col_lb[:, None]) | (n[None, :] > col_rb[:, None]),
                    float("-inf"),
                    scores,
                )
                scores = tl.where(row_ok[:, None], scores * LOG2E, float("-inf"))
                tile_maximum = tl.max(scores, 1)
                difference = maximum - tile_maximum
                alpha = tl.where(
                    maximum == float("-inf"), 0, tl.exp2(tl.minimum(difference, 0))
                )
                beta = tl.where(
                    tile_maximum == float("-inf"),
                    0,
                    tl.exp2(tl.minimum(-difference, 0)),
                )
                safe_tile_maximum = tl.where(
                    tile_maximum == float("-inf"), 0, tile_maximum
                )
                p = tl.exp2(scores - safe_tile_maximum[:, None])
                denom = denom * alpha + tl.sum(p, 1) * beta
                v = tl.load(
                    V + v_row[:, None] + kv_head * hv + d[None, :], n_ok[:, None], 0
                ).to(tl.float16)
                probability = p.to(tl.float16)
                partial = tl.dot(probability, v, out_dtype=tl.float32)
                if tl.abs(vs) > 0.25:
                    residual = (p - probability.to(tl.float32)).to(tl.float16)
                    partial += tl.dot(residual, v, out_dtype=tl.float32)
                acc = acc * alpha[:, None] + partial * (vs * beta)[:, None]
                maximum = tl.maximum(maximum, tile_maximum)
        if SPLITS > 1:
            part_row = task * BLOCK_M + lane
            tl.store(PART_OUT + part_row[:, None] * D + d[None, :], acc)
            tl.store(PART_MAX + part_row, maximum)
            tl.store(PART_DENOM + part_row, denom)
        else:
            result = acc / tl.where(denom > 0, denom, 1)[:, None]
            tl.store(
                Output
                + (q_start + rows_safe[:, None]) * so
                + q_head[:, None] * ho
                + d[None, :],
                result.to(OUT_DTYPE),
                row_ok[:, None],
            )
            if write_lse != 0:
                lse = tl.where(denom > 0, maximum * LN2 + tl.log(denom), float("inf"))
                tl.store(
                    LSE + q_head.to(tl.int64) * total_q + q_start + rows_safe,
                    lse,
                    row_ok,
                )
    else:
        pass


@triton.jit(
    do_not_specialize=["batch_size", "heads", "total_q", "so", "ho", "WRITE_LSE"]
)
def flash_int8_merge(
    Output,
    LSE,
    PART_OUT,
    PART_MAX,
    PART_DENOM,
    CUQ,
    batch_size,
    heads,
    group: tl.constexpr,
    total_q,
    so,
    ho,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    SPLITS: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    WRITE_LSE,
):
    task = tl.program_id(0)
    tile = task // (batch_size * heads)
    rem = task % (batch_size * heads)
    batch = rem // heads
    kv_head = rem % heads
    lane = tl.arange(0, BLOCK_M)
    d = tl.arange(0, D)
    q_start = tl.load(CUQ + batch).to(tl.int64)
    nq = tl.load(CUQ + batch + 1) - q_start
    q_row = tile * (BLOCK_M // group) + lane // group
    q_head = kv_head * group + lane % group
    row_ok = (lane < BLOCK_M // group * group) & (q_row < nq)
    rows_safe = tl.where(row_ok, q_row, 0).to(tl.int64)
    if tile * (BLOCK_M // group) < nq:
        maximum = tl.full((BLOCK_M,), float("-inf"), tl.float32)
        denom = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, D), tl.float32)
        for part in tl.static_range(0, SPLITS):
            part_row = (
                (tile * SPLITS + part) * batch_size * heads + rem
            ) * BLOCK_M + lane
            part_m = tl.load(PART_MAX + part_row)
            part_d = tl.load(PART_DENOM + part_row)
            part_a = tl.load(PART_OUT + part_row[:, None] * D + d[None, :])
            new_max = tl.maximum(maximum, part_m)
            safe_max = tl.where(new_max == float("-inf"), 0, new_max)
            alpha = tl.exp2(maximum - safe_max)
            beta = tl.exp2(part_m - safe_max)
            denom = denom * alpha + part_d * beta
            acc = acc * alpha[:, None] + part_a * beta[:, None]
            maximum = new_max
        result = acc / tl.where(denom > 0, denom, 1)[:, None]
        tl.store(
            Output
            + (q_start + rows_safe[:, None]) * so
            + q_head[:, None] * ho
            + d[None, :],
            result.to(OUT_DTYPE),
            row_ok[:, None],
        )
        if WRITE_LSE != 0:
            lse = tl.where(denom > 0, maximum * LN2 + tl.log(denom), float("inf"))
            tl.store(
                LSE + q_head.to(tl.int64) * total_q + q_start + rows_safe, lse, row_ok
            )
    else:
        pass


def check_descale(
    name: str,
    scale: Optional[torch.Tensor],
    batch: int,
    nheads: int,
    length: int,
    device: torch.device,
) -> None:
    if scale is None or scale.dtype != torch.float32 or scale.ndim != 3:
        raise TypeError(f"{name} must be a rank-3 float32 tensor")
    if scale.device != device:
        raise ValueError(f"{name} must be on the same device as Q")
    if scale.shape[0] != batch or scale.shape[1] != nheads:
        raise ValueError(f"{name} must have shape [batch, heads, blocks]")
    if length > 0:
        needed = (length + DESCALE_BLOCK.value - 1) // DESCALE_BLOCK.value
        if not scale.shape[-1] or (scale.stride(-1) != 0 and scale.shape[-1] < needed):
            raise ValueError(f"{name} covers {scale.shape[-1]} blocks, need {needed}")


@wraps(upstream_flash_attn_varlen_func, assigned=(), updated=())
def flash_attn_varlen_func_w8a8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    max_seqlen_q: int,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_k: int,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    q_v: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Optional[Tuple[int, int]] = None,
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    block_table: Optional[torch.Tensor] = None,
    return_softmax_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    scheduler_metadata: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    s_aux: Optional[torch.Tensor] = None,
    num_splits: int = 0,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    cp_tot_seqused_k: Optional[torch.Tensor] = None,
    fa_version: int = 2,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Ascend INT8 FA2 with native Triton QK, FP32 softmax and FP16 PV."""
    if dropout_p != 0 or return_attn_probs or q_v is not None:
        raise NotImplementedError(
            "Only attention inference without dropout is supported"
        )
    if scheduler_metadata is not None or s_aux is not None or num_splits != 0:
        raise NotImplementedError(
            "Scheduler, auxiliary and split-KV modes are unsupported"
        )
    if cp_world_size != 1 or cp_rank != 0 or cp_tot_seqused_k is not None:
        raise NotImplementedError("Context parallel attention is unsupported")
    if fa_version != 2:
        raise NotImplementedError("Only FA2 is implemented")
    from flaggems_vllm.ops.flash_api import CHECK_DEVICE

    CHECK_DEVICE(q)
    CHECK_DEVICE(k)
    CHECK_DEVICE(v)
    if q.dtype != torch.int8 or k.dtype != torch.int8 or v.dtype != torch.int8:
        raise NotImplementedError("Q/K/V must use INT8")
    if q.ndim != 3:
        raise ValueError("Q must have shape [total_q, heads, D]")
    if q.shape[-1] not in (64, 128):
        raise NotImplementedError("Only head dimensions 64 and 128 are supported")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise NotImplementedError("The last dimension of Q/K/V must be contiguous")
    paged = block_table is not None
    if paged and (k.ndim != 4 or v.ndim != 4):
        raise ValueError("Paged K/V must have shape [pages, page_size, kv_heads, D]")
    if not paged and (k.ndim != 3 or v.ndim != 3):
        raise ValueError("Packed K/V must have shape [total_k, kv_heads, D]")
    if k.shape != v.shape or k.shape[-1] != q.shape[-1]:
        raise ValueError("K and V must have matching shapes and share Q's head dim")
    if k.device != q.device or v.device != q.device:
        raise ValueError("Q, K and V must be on the same device")
    if seqused_k is not None and (not paged):
        raise NotImplementedError("seqused_k requires paged KV")
    if not paged and cu_seqlens_k is None:
        raise ValueError("Packed KV requires cu_seqlens_k")
    if paged and (seqused_k is None or block_table.ndim != 2):
        raise ValueError("Paged KV requires seqused_k and a rank-2 block_table")
    if max_seqlen_q < 0 or max_seqlen_k < 0:
        raise ValueError("max_seqlen_q and max_seqlen_k must be non-negative")
    if softcap < 0:
        raise ValueError("softcap must be non-negative")
    total, heads, dim = q.shape
    kv_heads = k.shape[-2]
    if not heads or not kv_heads or heads % kv_heads != 0:
        raise ValueError("Query heads must be a positive multiple of KV heads")
    if cu_seqlens_q.ndim != 1 or cu_seqlens_q.device != q.device:
        raise ValueError("cu_seqlens_q must be a vector on Q's device")
    if cu_seqlens_q.dtype not in (torch.int32, torch.int64):
        raise TypeError("cu_seqlens_q must be int32 or int64")
    batch = cu_seqlens_q.shape[0] - 1
    if batch < 1:
        raise ValueError("cu_seqlens_q must contain at least one sequence")
    # Kernels index length vectors and logical pages with unit stride and int32.
    cu_seqlens_q = cu_seqlens_q.to(torch.int32).contiguous()
    if paged:
        if seqused_k.shape != (batch,) or seqused_k.device != q.device:
            raise ValueError("seqused_k must have one length per batch on Q's device")
        if seqused_k.dtype not in (torch.int32, torch.int64):
            raise TypeError("seqused_k must be int32 or int64")
        if block_table.shape[0] != batch or block_table.device != q.device:
            raise ValueError("block_table must have one row per batch on Q's device")
        if block_table.dtype not in (torch.int32, torch.int64):
            raise TypeError("block_table must be int32 or int64")
        if k.shape[1] == 0:
            raise ValueError("KV page size must be positive")
        seqused_k = seqused_k.to(torch.int32).contiguous()
        if block_table.dtype != torch.int32 or block_table.stride(1) != 1:
            block_table = block_table.to(torch.int32).contiguous()
    else:
        if cu_seqlens_k.shape != (batch + 1,) or cu_seqlens_k.device != q.device:
            raise ValueError("cu_seqlens_k must match cu_seqlens_q on Q's device")
        if cu_seqlens_k.dtype not in (torch.int32, torch.int64):
            raise TypeError("cu_seqlens_k must be int32 or int64")
        cu_seqlens_k = cu_seqlens_k.to(torch.int32).contiguous()
    group = heads // kv_heads
    page = k.shape[1] if paged else 1
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    elif out.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError("out must be FP16 or BF16")
    elif out.shape != q.shape or out.device != q.device or out.stride(-1) != 1:
        raise ValueError(
            "out must match Q shape and device, with a contiguous last dim"
        )
    lse = (
        torch.empty((heads, total), dtype=torch.float32, device=q.device)
        if return_softmax_lse
        else None
    )
    if total == 0 or max_seqlen_q == 0:
        return (out, lse) if return_softmax_lse else out
    check_descale("q_descale", q_descale, batch, heads, max_seqlen_q, q.device)
    check_descale("k_descale", k_descale, batch, kv_heads, max_seqlen_k, q.device)
    check_descale("v_descale", v_descale, batch, kv_heads, max_seqlen_k, q.device)
    left, right = (-1, -1) if window_size is None else window_size
    effective_right = -1 if (causal and right == 0) else right
    no_window = left < 0 and effective_right < 0
    packed_native = (
        paged
        and max_seqlen_k > 0
        and k.shape[0] > 0
        and (page == 16)
        and (group <= 16)
        and (group & group - 1 == 0)
        and (q.stride(-2) == dim)
        and (k.stride(-2) == dim)
        and (v.stride(-2) == dim)
        and (out.stride(-2) == dim)
    )
    is_prefill_fast = (
        packed_native
        and (dim == 128)
        and (not return_softmax_lse)
        and max_seqlen_q > 8
        and (q_descale.stride(2) == 0 or max_seqlen_q <= 128)
        and (k_descale.stride(2) == 0 or max_seqlen_k <= 128)
        and (v_descale.stride(2) == 0 or max_seqlen_k <= 128)
        and (softcap == 0)
        and (alibi_slopes is None)
        and no_window
    )
    uniform_q_length = (
        max_seqlen_q if is_prefill_fast and total == batch * max_seqlen_q else 0
    )
    is_query_head_layout = (
        is_prefill_fast
        and uniform_q_length >= 512
        and (max_seqlen_k >= 512)
        and (uniform_q_length & uniform_q_length - 1 == 0)
        and (max_seqlen_k & max_seqlen_k - 1 == 0)
        and causal
        and (dim == 128)
        and (not return_softmax_lse)
    )
    use_direct_output = (
        (
            (
                is_query_head_layout
                and (uniform_q_length >= 512)
                and (uniform_q_length % 128 == 0)
            )
            or (is_prefill_fast and (group == 4))
        )
        and (not return_softmax_lse)
        and (dim == 128)
    )
    kv_head_repeat = group if is_query_head_layout else 1
    if is_query_head_layout:
        kv_heads = heads
        group = 1
    tile_n = (
        256
        if is_prefill_fast
        and k_descale.stride(2) == 0
        and (v_descale.stride(2) == 0)
        and max_seqlen_k > 512
        else 128
    )
    capacity = triton.cdiv(max_seqlen_k, tile_n) * tile_n
    use_tle = packed_native and max_seqlen_q > 0
    tle_rows = 128
    query_alignment = max(16, tle_rows // group) if use_tle else 16
    query_capacity = triton.cdiv(max_seqlen_q, query_alignment) * query_alignment
    if group > BLOCK_M.value:
        raise NotImplementedError("KV group larger than the M tile is unsupported")
    block_m = 32 if group <= 32 else BLOCK_M.value
    query_tile = block_m // group
    num_q_tiles = triton.cdiv(max_seqlen_q, query_tile)
    num_tasks = num_q_tiles * batch * kv_heads
    # Keep splits=1 in the non-TLE fallback: SPLITS=4 with BLOCK_M=32 overflows
    # Ascend 910B's 192 KB UB under CANN 9.0.0.
    splits = 1
    block_n = 128 if packed_native else BLOCK_N.value if block_m <= 32 else 32
    max_blocks = triton.cdiv(max_seqlen_k, block_n)
    alibi_batch_stride = 0
    alibi_head_stride = 0
    alibi_ptr = q_descale
    if alibi_slopes is not None:
        if alibi_slopes.device != q.device:
            raise ValueError("alibi_slopes must be on the same device as Q")
        if alibi_slopes.dtype != torch.float32:
            raise TypeError("alibi_slopes must be float32")
        alibi_ptr = alibi_slopes
        if alibi_slopes.ndim == 1:
            if alibi_slopes.shape != (heads,):
                raise ValueError("1-D alibi_slopes must have shape [heads]")
            alibi_head_stride = alibi_slopes.stride(0)
        elif alibi_slopes.ndim == 2:
            if alibi_slopes.shape != (batch, heads):
                raise ValueError("2-D alibi_slopes must have shape [batch, heads]")
            alibi_batch_stride = alibi_slopes.stride(0)
            alibi_head_stride = alibi_slopes.stride(1)
        else:
            raise ValueError("alibi_slopes must have shape [heads] or [batch, heads]")
    lse_ptr = lse if lse is not None else q_descale
    out_dtype = tl.bfloat16 if out.dtype == torch.bfloat16 else tl.float16
    scale = dim ** (-0.5) if softmax_scale is None else softmax_scale
    k_token_stride = k.stride(-3)
    v_token_stride = v.stride(-3)
    k_page_stride = k.stride(0) if paged else 0
    v_page_stride = v.stride(0) if paged else 0
    part_out = (
        torch.empty(
            (num_tasks * splits * block_m, dim), dtype=torch.float32, device=q.device
        )
        if splits > 1
        else q_descale
    )
    part_max = (
        torch.empty(num_tasks * splits * block_m, dtype=torch.float32, device=q.device)
        if splits > 1
        else q_descale
    )
    part_denom = (
        torch.empty(num_tasks * splits * block_m, dtype=torch.float32, device=q.device)
        if splits > 1
        else q_descale
    )
    decode_cap = triton.next_power_of_2(max(1, max_seqlen_q))
    decode_pack = 4 if decode_cap == 1 else 2 if decode_cap <= 4 else 1
    is_decode_fast = (
        packed_native
        and 0 < max_seqlen_q <= 8
        and (group == 4)
        and (kv_heads % decode_pack == 0)
        and (k_token_stride == kv_heads * dim)
        and (v_token_stride == kv_heads * dim)
        and (k_page_stride == page * kv_heads * dim)
        and (v_page_stride == page * kv_heads * dim)
        and (k_descale.stride(2) == 0 or max_seqlen_k <= 128)
        and (v_descale.stride(2) == 0 or max_seqlen_k <= 128)
        and (not return_softmax_lse)
        and (softcap == 0)
        and (alibi_slopes is None)
        and no_window
    )
    with torch_device_fn.device(q.device):
        if is_decode_fast:
            decode_attention(
                q,
                k,
                v,
                out,
                lse_ptr,
                cu_seqlens_q,
                seqused_k,
                block_table,
                q_descale,
                k_descale,
                v_descale,
                max_seqlen_q,
                max_seqlen_k,
                scale,
                causal,
                left,
                effective_right,
                softcap,
                alibi_slopes,
                return_softmax_lse,
            )
            return (out, lse) if return_softmax_lse else out
        if use_tle:
            aic_cores, aiv_cores = _get_npu_core_counts(q.device)
            query = (
                torch.empty(
                    (batch, kv_heads, query_capacity, group, dim),
                    dtype=torch.int8,
                    device=q.device,
                )
                if not is_query_head_layout
                else q
            )
            key_major_enabled = (
                use_direct_output and (group == 1) and (kv_head_repeat == 4)
            )
            key = torch.empty(
                (
                    (batch, kv_heads // kv_head_repeat, capacity, dim)
                    if key_major_enabled
                    else (batch, capacity, kv_heads // kv_head_repeat, dim)
                ),
                dtype=torch.int8,
                device=q.device,
            )
            value = torch.empty(
                (batch, kv_heads // kv_head_repeat, capacity, dim),
                dtype=torch.float16,
                device=q.device,
            )
            has_worklist = (
                batch > 1 and batch <= 128 and (total * 2 < batch * max_seqlen_q)
            )
            split_mixed_decode = (
                is_prefill_fast
                and has_worklist
                and (not is_query_head_layout)
                and (group == 4)
                and (kv_heads % 4 == 0)
                and (k_token_stride == kv_heads * dim)
                and (v_token_stride == kv_heads * dim)
                and (k_page_stride == page * kv_heads * dim)
                and (v_page_stride == page * kv_heads * dim)
                and (q_descale.stride(2) == 0)
                and (k_descale.stride(2) == 0 or max_seqlen_k <= 128)
                and (v_descale.stride(2) == 0 or max_seqlen_k <= 128)
                and (not return_softmax_lse)
                and (softcap == 0)
                and (alibi_slopes is None)
                and no_window
            )
            query_batch = query_tile = work_counts = key_batch = key_page = cu_seqlens_q
            if has_worklist:
                work_capacity = triton.cdiv(total, tle_rows // group) + batch
                query_batch = torch.empty(
                    work_capacity, dtype=torch.int32, device=q.device
                )
                query_tile = torch.empty(
                    work_capacity, dtype=torch.int32, device=q.device
                )
                key_batch = torch.empty(
                    batch * (capacity // page), dtype=torch.int32, device=q.device
                )
                key_page = torch.empty(
                    batch * (capacity // page), dtype=torch.int32, device=q.device
                )
                work_counts = torch.empty(2, dtype=torch.int32, device=q.device)
                build_worklist[aiv_cores,](
                    cu_seqlens_q,
                    seqused_k,
                    query_batch,
                    query_tile,
                    key_batch,
                    key_page,
                    work_counts,
                    batch,
                    tle_rows // group,
                    tile_n,
                    page,
                    1 if split_mixed_decode else 0,
                    128,
                )
            unsafe_count = (
                torch.empty(1, dtype=torch.int32, device=q.device)
                if is_prefill_fast
                else cu_seqlens_q
            )
            q_rows_pack = tle_rows // group if has_worklist else 16
            block_pack = min(16, q_rows_pack)
            pack_inputs[aiv_cores,](
                q,
                k,
                v,
                query,
                key,
                value,
                cu_seqlens_q,
                seqused_k,
                block_table,
                query_batch,
                query_tile,
                work_counts,
                key_batch,
                key_page,
                q_rows_pack,
                block_pack,
                batch,
                kv_heads,
                kv_heads // kv_head_repeat,
                query_capacity,
                group,
                capacity,
                page,
                block_table.stride(0),
                q.stride(0),
                k_token_stride,
                k_page_stride,
                v_token_stride,
                v_page_stride,
                dim,
                1 if has_worklist else 0,
                unsafe_count,
                1 if is_prefill_fast else 0,
                is_query_head_layout,
                1 if key_major_enabled else 0,
            )
            query_tiles = triton.cdiv(max_seqlen_q, tle_rows // group)
            core_count = min(aic_cores, query_tiles * batch * kv_heads)
            score = torch.empty(
                (core_count * (2 * tle_rows * tile_n),),
                dtype=torch.int32,
                device=q.device,
            )
            probability = torch.empty(
                (core_count * (4 * tle_rows * tile_n),),
                dtype=torch.float16,
                device=q.device,
            )
            product = torch.empty(
                (
                    (core_count * tle_rows * dim,)
                    if is_prefill_fast
                    else (core_count, 2, tle_rows, dim)
                ),
                dtype=torch.float32,
                device=q.device,
            )
            task_offset, tile_shift = (
                (72, 14)
                if is_query_head_layout
                and batch == 1
                and (kv_heads == 32)
                and (query_tiles == 16)
                else (0, 0)
            )
            has_modifiers = (
                (not no_window) or (softcap > 0) or (alibi_slopes is not None)
            )
            configuration = AttentionConfig(
                dim=dim,
                block_m=tle_rows,
                block_n=tile_n,
                has_modifiers=has_modifiers,
                direct_output=use_direct_output,
                group_is_one=group == 1,
                vector_elements=16384 if group == 1 else 8192,
                group_size=group if use_direct_output else 1,
            )
            group_shift = group.bit_length() - 1
            kv_head_repeat_shift = kv_head_repeat.bit_length() - 1
            native_base_args = (
                batch,
                kv_heads,
                group,
                group_shift,
                kv_head_repeat_shift,
                query_capacity,
                capacity,
                query_tiles,
                total,
                out.stride(0),
                q_descale.stride(0),
                q_descale.stride(1),
                q_descale.stride(2),
                k_descale.stride(0),
                k_descale.stride(1),
                k_descale.stride(2),
                v_descale.stride(0),
                v_descale.stride(1),
                v_descale.stride(2),
                float(scale),
                core_count,
                1 if causal else 0,
                left,
                effective_right,
                float(softcap) if softcap > 0 else 1.0,
                1 if softcap > 0 else 0,
                1 if alibi_slopes is not None else 0,
                alibi_batch_stride,
                alibi_head_stride,
                q.stride(0) if is_query_head_layout else 0,
                task_offset,
                tile_shift,
                1 if return_softmax_lse else 0,
                1 if has_worklist else 0,
            )
            native_runtime_args = (
                *native_base_args,
                0,
                0,
                1 if key_major_enabled else 0,
            )
            fallback_runtime_args = (
                *native_base_args,
                1,
                1,
                1 if key_major_enabled else 0,
            )
            native_output = (
                out
                if use_direct_output
                else torch.empty(
                    (batch, kv_heads, query_capacity * group, dim),
                    dtype=out.dtype,
                    device=q.device,
                )
            )
            native_lse = (
                lse_ptr
                if use_direct_output
                else (
                    torch.empty(
                        (batch, kv_heads, query_capacity * group),
                        dtype=torch.float32,
                        device=q.device,
                    )
                    if return_softmax_lse
                    else lse_ptr
                )
            )
            native_arguments = (
                query,
                key,
                value,
                native_output,
                native_lse,
                cu_seqlens_q,
                seqused_k,
                query_batch,
                query_tile,
                work_counts,
                q_descale,
                k_descale,
                v_descale,
                alibi_ptr,
                score,
                probability,
                product,
            )
            launch_options = dict(
                multibuffer=False,
                enable_auto_bind_sub_block=False,
                disable_auto_inject_block_sync=True,
            )
            if HAS_REDUCE_SUM_STRENGTH:
                launch_options["enable_reduce_sum_strength"] = True
            if is_prefill_fast:
                prefill_options = dict(launch_options)
                if key_major_enabled and HAS_DISABLE_AUTO_CV_WS:
                    prefill_options["disable_auto_cv_work_space_manage"] = True
                flags = torch.empty(
                    (query_tiles * batch * kv_heads, 256),
                    dtype=torch.int32,
                    device=q.device,
                )
                prefill_attention[core_count,](
                    *native_arguments,
                    flags,
                    configuration,
                    *native_runtime_args,
                    unsafe_count,
                    **prefill_options,
                )
                fallback_configuration = replace(
                    configuration,
                    block_n=128,
                    has_modifiers=True,
                    group_is_one=configuration.group_is_one,
                    vector_elements=8192,
                )
                fallback_product = torch.empty(
                    (core_count, 2, tle_rows, dim), dtype=torch.float32, device=q.device
                )
                fallback_arguments = (*native_arguments[:-1], fallback_product)
                native_tle_attention[core_count,](
                    *fallback_arguments,
                    fallback_configuration,
                    *fallback_runtime_args,
                    flags,
                    unsafe_count,
                    **launch_options,
                )
                del flags, fallback_product, fallback_arguments
            else:
                native_configuration = replace(
                    configuration,
                    has_modifiers=True,
                    group_is_one=False,
                    vector_elements=8192,
                )
                native_tle_attention[core_count,](
                    *native_arguments,
                    native_configuration,
                    *native_runtime_args,
                    cu_seqlens_q,
                    unsafe_count,
                    **launch_options,
                )
            if not use_direct_output:
                unpack_output[aiv_cores,](
                    native_output,
                    native_lse,
                    out,
                    lse_ptr,
                    cu_seqlens_q,
                    query_batch,
                    query_tile,
                    work_counts,
                    q_rows_pack,
                    8,
                    batch,
                    kv_heads,
                    query_capacity,
                    group,
                    dim,
                    out.stride(0),
                    total,
                    1 if return_softmax_lse else 0,
                    1 if has_worklist else 0,
                )
            if split_mixed_decode:
                del (
                    native_arguments,
                    query,
                    key,
                    value,
                    score,
                    probability,
                    product,
                    native_output,
                    native_lse,
                )
                decode_attention(
                    q,
                    k,
                    v,
                    out,
                    lse_ptr,
                    cu_seqlens_q,
                    seqused_k,
                    block_table,
                    q_descale,
                    k_descale,
                    v_descale,
                    1,
                    max_seqlen_k,
                    scale,
                    causal,
                    left,
                    effective_right,
                    softcap,
                    alibi_slopes,
                    return_softmax_lse,
                    q1_only=True,
                )
            return (out, lse) if return_softmax_lse else out
        query, key, value = (q, k, v)
        task_begin = 0
        while task_begin < num_tasks * splits:
            count = min(LAUNCH_CHUNK, num_tasks * splits - task_begin)
            flash_int8_fwd[count,](
                query,
                key,
                value,
                out,
                lse_ptr,
                part_out,
                part_max,
                part_denom,
                cu_seqlens_q,
                cu_seqlens_k if cu_seqlens_k is not None else cu_seqlens_q,
                seqused_k if seqused_k is not None else cu_seqlens_q,
                block_table if block_table is not None else cu_seqlens_q,
                q_descale,
                k_descale,
                v_descale,
                alibi_ptr,
                task_begin,
                batch,
                kv_heads,
                group,
                max_blocks,
                q.stride(0),
                q.stride(1),
                k_token_stride,
                k.stride(-2),
                k_page_stride,
                v_token_stride,
                v.stride(-2),
                v_page_stride,
                out.stride(0),
                out.stride(1),
                q_descale.stride(0),
                q_descale.stride(1),
                q_descale.stride(2),
                k_descale.stride(0),
                k_descale.stride(1),
                k_descale.stride(2),
                v_descale.stride(0),
                v_descale.stride(1),
                v_descale.stride(2),
                block_table.stride(0) if paged else 0,
                alibi_batch_stride,
                alibi_head_stride,
                total,
                scale,
                1 if causal else 0,
                left,
                effective_right,
                float(softcap) if softcap > 0 else 1.0,
                1 if softcap > 0 else 0,
                1 if alibi_slopes is not None else 0,
                1 if return_softmax_lse else 0,
                1 if paged else 0,
                D=dim,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                PAGE=page if paged else 0,
                OUT_DTYPE=out_dtype,
                SPLITS=splits,
            )
            task_begin += count
        if splits > 1:
            flash_int8_merge[num_tasks,](
                out,
                lse_ptr,
                part_out,
                part_max,
                part_denom,
                cu_seqlens_q,
                batch,
                kv_heads,
                group,
                total,
                out.stride(0),
                out.stride(1),
                D=dim,
                BLOCK_M=block_m,
                SPLITS=splits,
                OUT_DTYPE=out_dtype,
                WRITE_LSE=1 if return_softmax_lse else 0,
            )
        else:
            pass
    return (out, lse) if return_softmax_lse else out


@wraps(upstream_flash_attn_varlen_func)
def flash_attn_varlen_func(q, *args, **kwargs):
    if q.dtype == torch.int8:
        return flash_attn_varlen_func_w8a8(q, *args, **kwargs)
    return upstream_flash_attn_varlen_func(q, *args, **kwargs)
