# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton.runtime import driver

_compile_lock = Lock()


@triton.jit
def _scores(logits, bias):
    raw = tl.sqrt(
        tl.where(logits > 20.0, logits, tl.log(1.0 + tl.exp(tl.minimum(logits, 20.0))))
    )
    score = raw + bias
    return raw, tl.where(score == score, score, -1.0e30)


@al.register_custom_op
class dsv4_prefix_ids:
    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD

    def __init__(self, score, scratch, indices, reuse, direct, out=None):
        self.symbol = "dsv4_prefix_ids"
        self.bitcode = str(
            Path(os.environ["FLAGGEMS_DSV4_TOPK_ASCEND_BITCODE"]).resolve()
        )
        self.extra_buffers = [(tl.float16, 0)]


@triton.jit
def _prefix_ids(
    x,
    bias,
    w,
    idx,
    scale,
    T,
    E: tl.constexpr,
    B: tl.constexpr,
    M: tl.constexpr,
    REUSE: tl.constexpr,
    DIRECT: tl.constexpr,
):
    experts = tl.arange(0, B)
    valid = experts < E
    correction = tl.load(bias + experts, valid, 0.0)
    first = tl.program_id(0) * M
    slots = tl.arange(0, 8)
    scratch = tl.full((4 * B,), 0.0, tl.float32)
    ids_out = tl.full((8,), 0, tl.int32)
    if REUSE:
        # block_sort reads exactly E indices. Keep the prefix in the original
        # arange buffer because a 384-wide ID slice lowered to zeros on c220.
        block_ids = experts
    else:
        block_ids = ids_out
    for i in range(M):
        row = first + i
        if row < T:
            raw, score = _scores(tl.load(x + row * E + experts, valid, 0.0), correction)
            score = tle.dsa.extract_slice(score, offsets=[0], sizes=[E], strides=[1])
            ids = tle.dsa.ascend.raw(
                "dsv4_prefix_ids",
                score,
                scratch,
                block_ids,
                tl.full((), REUSE, tl.int64),
                tl.full((), DIRECT, tl.int64),
                out=ids_out,
            )
            weights = tl.where(
                slots < 6, tl.gather(raw, tl.where(slots < 6, ids, 0), 0), 0.0
            )
            total = tl.sum(weights, 0)
            weights *= scale / tl.where(total > 0, total, 1.0)
            tl.store(w + row * 6 + slots, weights, slots < 6)
            tl.store(idx + row * 6 + slots, ids, slots < 6)


@lru_cache(maxsize=64)
def _prepare(device, rows, experts, bitcode):
    programs = min(rows, 48)
    args = (
        rows,
        experts,
        triton.next_power_of_2(experts),
        triton.cdiv(rows, programs),
        1,
        1,
    )
    with _compile_lock, torch.npu.device(device):
        obj = _prefix_ids.warmup(
            torch.float32,
            torch.float32,
            torch.float32,
            torch.int32,
            1.0,
            *args,
            grid=(programs,),
            num_warps=1,
            num_stages=1,
        )
        return obj[(programs, 1, 1)], args


def launch_dsv4_topk(x, bias, weights, ids, scale):
    rows, experts = x.shape
    launcher, args = _prepare(
        x.device.index, rows, experts, os.environ["FLAGGEMS_DSV4_TOPK_ASCEND_BITCODE"]
    )
    stream = driver.active.get_current_stream(x.device.index)
    launcher(x, bias, weights, ids, scale, *args, stream=stream)
