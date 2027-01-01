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

"""CANN BM=256 FP16-Softmax BSND FlashAttention implementation for Ascend 910C.

High-throughput custom AscendC TLE raw implementation (BM=256 = 2x128 Q-tiles,
BS=512, D=128):
  - `fa_bsnd_cube_fp16_bm256_bf16` (`kernels/fa_cube_fp16_bm256.cpp`): shares
    K[512, 128] (BF16) and V[512, 128] (FP16) across Qa/Qb in 480 KB L1,
    contiguous [4, 128, 128] FP16 FIXPIPE, sequential PV_a -> PV_b.
  - `fa_bsnd_vec_fp16_bm256_bf16` (`kernels/fa_vec_fp16_bm256.cpp`):
    zero-conversion VM=32 FP16 Softmax, FP32 O accumulation, BF16 BSND store,
    and optional FP32 LSE output.
"""

from __future__ import annotations

import math
import os
from typing import Optional, Union

import torch
import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
from triton.experimental.tle.language.dsa.ascend import (
    PIPE,
    sub_vec_id,
    sync_block_set,
    sync_block_wait,
)
from triton.experimental.tle.raw import dialect

from flaggems_vllm.runtime.backend._ascend.ops.flash_attention_bsnd._utils import (
    resolve_cann_template_include,
    supports_cann_raw,
    validate_bsnd_inputs,
)

resolve_cann_template_include()

_KERNELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")


@dialect(
    name="cann",
    file=os.path.join(_KERNELS_DIR, "fa_cube_fp16_bm256.cpp"),
    extern_func_name="fa_bsnd_cube_fp16_bm256_bf16",
    pipeline={"core": "cube", "pipe": "PIPE_FIX"},
)
def _cube_fa_fp16_bm256(*args, **kwargs): ...


@dialect(
    name="cann",
    file=os.path.join(_KERNELS_DIR, "fa_vec_fp16_bm256.cpp"),
    extern_func_name="fa_bsnd_vec_fp16_bm256_bf16",
    pipeline={"core": "vector", "pipe": "PIPE_V"},
)
def _vec_fa_fp16_bm256(*args, **kwargs): ...


@triton.jit
def _pack_bsnd_to_bnsd_fp16_bm256_kernel(
    SRC,
    DST,
    SCALE,
    B,
    S_REAL,
    S_PAD,
    H,
    sSb,
    sSs,
    sSh,
    APPLY_SCALE: tl.constexpr,
    TO_FP16: tl.constexpr,
    D: tl.constexpr,
    ROW_BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_row_blks = tl.cdiv(S_PAD, ROW_BLK)
    bh = pid // num_row_blks
    rb = pid % num_row_blks
    b = bh // H
    h = bh % H

    rows = rb * ROW_BLK + tl.arange(0, ROW_BLK)
    cols = tl.arange(0, D)
    valid = rows < S_REAL
    in_pad = rows < S_PAD

    src_offs = (
        b.to(tl.int64) * sSb
        + rows[:, None].to(tl.int64) * sSs
        + h.to(tl.int64) * sSh
        + cols[None, :]
    )
    x = tl.load(SRC + src_offs, mask=valid[:, None], other=0.0)
    if APPLY_SCALE:
        x = (x.to(tl.float32) * SCALE).to(x.dtype)
    if TO_FP16:
        x = x.to(tl.float32).to(tl.float16)

    dst_offs = (bh.to(tl.int64) * S_PAD + rows[:, None].to(tl.int64)) * D + cols[
        None, :
    ]
    tl.store(DST + dst_offs, x, mask=in_pad[:, None])


@triton.jit
def _fa_bsnd_cann_fp16_bm256_kernel(
    Q_ADDR,
    K_ADDR,
    V_ADDR,
    SINK,
    OUT_ADDR,
    LSE_ADDR,
    SCORES_ADDR,
    PROBS_ADDR,
    PVWORK_ADDR,
    DUMMY_MAT,
    DUMMY_OUT,
    B,
    SQ,
    SKV,
    Q_HEAD_STRIDE,
    KV_HEAD_STRIDE,
    HAS_SINK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    NUM_CORES: tl.constexpr,
    HEAD_INTERL: tl.constexpr,
):
    worker = tl.program_id(0)
    num_q_blks = tl.cdiv(SQ, 256)
    total_tasks = B * HQ * num_q_blks
    full_num_st = tl.cdiv(SKV, 512)
    diag_shift = SKV - SQ
    gqa_group: tl.constexpr = HQ // HKV

    # Each core owns 3 ring slots of [2, 128, 512] FP16 and [2, 128, 128] FP32.
    sc_core = SCORES_ADDR + worker.to(tl.int64) * (3 * 2 * 128 * 512 * 2)
    p_core = PROBS_ADDR + worker.to(tl.int64) * (3 * 2 * 128 * 512 * 2)
    pv_core = PVWORK_ADDR + worker.to(tl.int64) * (3 * 2 * 128 * 128 * 4)

    cube_dummy = tle.dsa.alloc([16], tl.bfloat16, tle.dsa.ascend.L1)
    vec_ub = tle.dsa.alloc([42496], tl.float32, tle.dsa.ascend.UB)

    with tle.scope(core_mode="cube"):
        # Runtime-guarded 16x16 dot ensures triton-adapter-opt sets mix_mode="mix".
        if worker < 0:
            a = tl.load(
                tl.make_block_ptr(
                    DUMMY_MAT, (16, 16), (16, 1), (0, 0), (16, 16), (1, 0)
                )
            )
            c = tl.dot(a, a)
            tl.store(
                tl.make_block_ptr(
                    DUMMY_OUT, (16, 16), (16, 1), (0, 0), (16, 16), (1, 0)
                ),
                c,
            )
        d_cube = tle.dsa.to_tensor(cube_dummy, writable=True)
        task = worker
        while task < total_tasks:
            if IS_CAUSAL:
                wave = task // NUM_CORES
                lane = task % NUM_CORES
                k_fold = (wave // 2) * NUM_CORES + lane
                t_map = tl.where((wave & 1) == 0, k_fold, total_tasks - 1 - k_fold)
                bh = t_map % (B * HQ)
                q_blk = t_map // (B * HQ)
                q_max = tl.minimum((q_blk + 1) * 256 - 1, SQ - 1)
                k_lim = tl.minimum(SKV, q_max + diag_shift + 1)
                tile_num_st = tl.cdiv(tl.maximum(k_lim, 0), 512)
            else:
                if HEAD_INTERL:
                    bh = task % (B * HQ)
                    q_blk = task // (B * HQ)
                else:
                    bh = task // num_q_blks
                    q_blk = task % num_q_blks
                tile_num_st = full_num_st
            b = bh // HQ
            hq = bh % HQ
            hkv = hq // gqa_group
            b_hkv = b * HKV + hkv

            if tile_num_st > 0:
                q_addr = (
                    Q_ADDR
                    + (bh.to(tl.int64) * Q_HEAD_STRIDE + q_blk.to(tl.int64) * 256)
                    * D
                    * 2
                )
                kv_base = b_hkv.to(tl.int64) * KV_HEAD_STRIDE * D * 2

                d_cube = tle_raw.call(
                    _cube_fa_fp16_bm256,
                    [
                        q_addr,
                        K_ADDR + kv_base,
                        V_ADDR + kv_base,
                        sc_core,
                        p_core,
                        pv_core,
                        tile_num_st,
                        d_cube,
                    ],
                    output_indices=(7,),
                )
            sync_block_wait("vector", "cube", 9, PIPE.PIPE_MTE3, PIPE.PIPE_S)
            task += NUM_CORES
        tle.dsa.to_buffer(d_cube, bind_buffer=cube_dummy)

    with tle.scope(core_mode="vector"):
        sub = sub_vec_id()
        ub_t = tle.dsa.to_tensor(vec_ub, writable=True)
        sc_sub_base = sc_core + sub.to(tl.int64) * (64 * 128 * 2)
        p_sub_base = p_core + sub.to(tl.int64) * (64 * 128 * 2)
        pv_sub_base = pv_core + sub.to(tl.int64) * (64 * 128 * 4)
        out_row_stride = HQ * D

        task = worker
        while task < total_tasks:
            if IS_CAUSAL:
                wave = task // NUM_CORES
                lane = task % NUM_CORES
                k_fold = (wave // 2) * NUM_CORES + lane
                t_map = tl.where((wave & 1) == 0, k_fold, total_tasks - 1 - k_fold)
                bh = t_map % (B * HQ)
                q_blk = t_map // (B * HQ)
                q_max = tl.minimum((q_blk + 1) * 256 - 1, SQ - 1)
                k_lim = tl.minimum(SKV, q_max + diag_shift + 1)
                tile_num_st = tl.cdiv(tl.maximum(k_lim, 0), 512)
            else:
                if HEAD_INTERL:
                    bh = task % (B * HQ)
                    q_blk = task // (B * HQ)
                else:
                    bh = task // num_q_blks
                    q_blk = task % num_q_blks
                tile_num_st = full_num_st
            b = bh // HQ
            hq = bh % HQ

            qa_row_start = q_blk * 256 + sub * 64
            qb_row_start = q_blk * 256 + 128 + sub * 64
            valid_qa = tl.minimum(tl.maximum(SQ - qa_row_start, 0), 64)
            valid_qb = tl.minimum(tl.maximum(SQ - qb_row_start, 0), 64)
            out_a_sub = (
                OUT_ADDR
                + (
                    (b.to(tl.int64) * SQ + qa_row_start.to(tl.int64)) * HQ
                    + hq.to(tl.int64)
                )
                * D
                * 2
            )
            out_b_sub = (
                OUT_ADDR
                + (
                    (b.to(tl.int64) * SQ + qb_row_start.to(tl.int64)) * HQ
                    + hq.to(tl.int64)
                )
                * D
                * 2
            )
            lse_a_sub = (
                LSE_ADDR + (bh.to(tl.int64) * SQ + qa_row_start.to(tl.int64)) * 4
            )
            lse_b_sub = (
                LSE_ADDR + (bh.to(tl.int64) * SQ + qb_row_start.to(tl.int64)) * 4
            )

            if HAS_SINK:
                sink_v = tl.load(SINK + hq).to(tl.float32)
            else:
                sink_v = tl.full((), 0.0, dtype=tl.float32)

            ub_t = tle_raw.call(
                _vec_fa_fp16_bm256,
                [
                    sc_sub_base,
                    p_sub_base,
                    pv_sub_base,
                    out_a_sub,
                    out_b_sub,
                    lse_a_sub,
                    lse_b_sub,
                    out_row_stride,
                    SKV,
                    tile_num_st,
                    valid_qa,
                    valid_qb,
                    1 if HAS_SINK else 0,
                    sink_v,
                    1 if IS_CAUSAL else 0,
                    qa_row_start,
                    qb_row_start,
                    diag_shift,
                    1 if WRITE_LSE else 0,
                    ub_t,
                ],
                output_indices=(19,),
            )
            sync_block_set("vector", "cube", 9, PIPE.PIPE_MTE3, PIPE.PIPE_S)
            task += NUM_CORES
        tle.dsa.to_buffer(ub_t, bind_buffer=vec_ub)


_WS_CACHE: dict[tuple, dict[str, torch.Tensor]] = {}


def _get_workspace(
    device,
    num_cores: int,
    b: int,
    hq: int,
    hkv: int,
    sq_pad: int,
    skv_pad: int,
    d: int,
    dtype,
):
    key = (str(device), num_cores, b, hq, hkv, sq_pad, skv_pad, d, dtype)
    ws = _WS_CACHE.get(key)
    if ws is None:
        ws = {
            "q_pack": torch.empty((b * hq, sq_pad, d), device=device, dtype=dtype),
            "k_pack": torch.empty((b * hkv, skv_pad, d), device=device, dtype=dtype),
            "v_pack": torch.empty(
                (b * hkv, skv_pad, d), device=device, dtype=torch.float16
            ),
            "scores": torch.empty(
                (num_cores, 3, 2, 128, 512), device=device, dtype=torch.float16
            ),
            "probs": torch.empty(
                (num_cores, 3, 2, 128, 512), device=device, dtype=torch.float16
            ),
            "pvwork": torch.empty(
                (num_cores, 3, 2, 128, d), device=device, dtype=torch.float32
            ),
            "dummy_mat": torch.zeros((16, 16), device=device, dtype=dtype),
            "dummy_out": torch.zeros((16, 16), device=device, dtype=torch.float32),
        }
        _WS_CACHE[key] = ws
    return ws


def flash_attention_bsnd_cann_fp16_bm256(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    learnable_sink: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    causal: bool = False,
    return_lse: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Run CANN BM=256 FP16-Softmax BSND FlashAttention (bfloat16 Q/K/V/O)."""
    ok, reason = supports_cann_raw()
    if not ok:
        raise NotImplementedError(f"cann_fp16_bm256 backend unavailable: {reason}")

    b, sq, skv, hq, hkv, d = validate_bsnd_inputs(q, k, v, learnable_sink)
    if q.dtype != torch.bfloat16:
        raise NotImplementedError(
            f"cann_fp16_bm256 requires torch.bfloat16 inputs, got {q.dtype}; "
            "use impl='pure_tle' or impl='auto' for float16"
        )
    if scale is None:
        scale = 1.0 / math.sqrt(d)

    num_cores = 24
    sq_pad = ((sq + 255) // 256) * 256
    skv_pad = ((skv + 511) // 512) * 512

    ws = _get_workspace(q.device, num_cores, b, hq, hkv, sq_pad, skv_pad, d, q.dtype)
    q_pack, k_pack, v_pack = ws["q_pack"], ws["k_pack"], ws["v_pack"]

    row_blk = 64
    _pack_bsnd_to_bnsd_fp16_bm256_kernel[(b * hq * triton.cdiv(sq_pad, row_blk),)](
        q,
        q_pack,
        float(scale),
        b,
        sq,
        sq_pad,
        hq,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        True,
        False,
        d,
        row_blk,
    )
    _pack_bsnd_to_bnsd_fp16_bm256_kernel[(b * hkv * triton.cdiv(skv_pad, row_blk),)](
        k,
        k_pack,
        1.0,
        b,
        skv,
        skv_pad,
        hkv,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        False,
        False,
        d,
        row_blk,
    )
    _pack_bsnd_to_bnsd_fp16_bm256_kernel[(b * hkv * triton.cdiv(skv_pad, row_blk),)](
        v,
        v_pack,
        1.0,
        b,
        skv,
        skv_pad,
        hkv,
        v.stride(0),
        v.stride(1),
        v.stride(2),
        False,
        True,
        d,
        row_blk,
    )

    out = torch.empty((b, sq, hq, d), device=q.device, dtype=q.dtype)
    lse = (
        torch.empty((b, hq, sq), device=q.device, dtype=torch.float32)
        if return_lse
        else ws["dummy_out"]
    )
    has_sink = learnable_sink is not None
    sink_arg = (
        learnable_sink.contiguous()
        if (has_sink and learnable_sink.stride(0) != 1)
        else (learnable_sink if has_sink else ws["dummy_out"])
    )

    _fa_bsnd_cann_fp16_bm256_kernel[(num_cores,)](
        q_pack.data_ptr(),
        k_pack.data_ptr(),
        v_pack.data_ptr(),
        sink_arg,
        out.data_ptr(),
        lse.data_ptr(),
        ws["scores"].data_ptr(),
        ws["probs"].data_ptr(),
        ws["pvwork"].data_ptr(),
        ws["dummy_mat"],
        ws["dummy_out"],
        b,
        sq,
        skv,
        sq_pad,
        skv_pad,
        HAS_SINK=has_sink,
        IS_CAUSAL=causal,
        WRITE_LSE=return_lse,
        HQ=hq,
        HKV=hkv,
        D=d,
        NUM_CORES=num_cores,
        HEAD_INTERL=True,
    )
    return (out, lse) if return_lse else out
