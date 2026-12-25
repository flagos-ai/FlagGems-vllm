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

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_common import (
    LAUNCH_OPTIONS,
    current_npu_stream,
    get_scratch_backing,
    launch_cached,
)


@triton.jit
def empty_decode(Out, Lse):
    row = tl.program_id(0).to(tl.int64)
    channels = tl.arange(0, 512)
    tl.store(Out + row * 512 + channels, 0.0)
    tl.store(Lse + row, float("inf"))


@triton.jit
def scaled_page_scores(q, qr, k, kr, qs, ks, valid, SCALE: tl.constexpr):
    content = tl.dot(q, tl.trans(k), out_dtype=tl.int32)
    rope = tl.dot(qr, tl.trans(kr), out_dtype=tl.float32)
    scores = (content.to(tl.float32) + rope) * qs[:, None] * ks[None, :] * SCALE
    return tl.where(valid[None, :], scores, -float("inf"))


@triton.jit(do_not_specialize=["WIDTH"])
def paged_decode(
    Q,
    QR,
    K,
    KR,
    QS,
    KS,
    Table,
    Length,
    Out,
    Lse,
    H: tl.constexpr,
    S: tl.constexpr,
    WIDTH,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    SPLITS: tl.constexpr,
):
    task = tl.program_id(0)
    if SPLITS > 1:
        split = task % SPLITS
        task = task // SPLITS
    batch = task // ((H // 16) * S)
    query = task // (H // 16) % S
    heads = task % (H // 16) * 16 + tl.arange(0, 16)
    rows = task * 16 + tl.arange(0, 16)
    channels = tl.arange(0, 512)
    lanes = tl.arange(0, 64)
    q = tl.load(Q + rows[:, None] * 512 + channels[None, :])
    qr = tl.load(QR + rows[:, None] * 64 + lanes[None, :])
    qs = tl.load(QS + rows)
    length = tl.load(Length + batch)
    if CAUSAL:
        length = tl.maximum(length - S + query + 1, 0)
    anchor = tl.full((16,), -float("inf"), tl.float32)
    norm = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((16, 512), 0.0, tl.float32)
    # Each remaining coefficient contributes <= 128*tolerance to each channel.
    tolerance = (0.0001 / 128.0) / tl.maximum(length, 1)
    pages = tl.cdiv(length, 64)
    first, end = 0, pages
    if SPLITS > 1:
        first, end = pages * split // SPLITS, pages * (split + 1) // SPLITS
    for page in range(first, end):
        physical = tl.load(Table + batch * WIDTH + page).to(tl.int64)
        token = physical * 64 + lanes
        valid = page * 64 + lanes < length
        k = tl.load(K + token[:, None] * 512 + channels[None, :])
        kr = tl.load(KR + token[:, None] * 64 + lanes[None, :])
        ks = tl.load(KS + token, mask=valid, other=0.0)
        score = scaled_page_scores(q, qr, k, kr, qs, ks, valid, SCALE)
        next_anchor = tl.maximum(anchor, tl.max(score, 1))
        correction = tl.exp(anchor - next_anchor)
        weights = tl.exp(score - next_anchor[:, None])
        norm = norm * correction + tl.sum(weights, 1)
        acc = acc * correction[:, None]
        residual = weights * ks[None, :]
        peak = tl.max(tl.abs(residual), 1)
        if SPLITS:
            # The split-KV INT8 path represents P * token_scale with a high
            # digit and a residual digit, then accumulates both INT32 PV dots.
            step = peak / 127.0
            scaled = residual / tl.where(step > 0, step, 1.0)[:, None]
            high = tl.maximum(-127.0, tl.minimum(127.0, tl.floor(scaled + 0.5))).to(
                tl.int8
            )
            low = tl.floor((scaled - high.to(tl.float32)) * 127.0 + 0.5).to(tl.int8)
            pv_hi = tl.dot(high, k, out_dtype=tl.int32).to(tl.float32)
            pv_lo = tl.dot(low, k, out_dtype=tl.int32).to(tl.float32)
            acc += (pv_hi + pv_lo * (1.0 / 127.0)) * step[:, None]
        else:
            while tl.max(peak, 0) > tolerance:
                exponent = (peak.to(tl.int32, bitcast=True) >> 23) - 6
                unit = (tl.maximum(exponent, 1) << 23).to(tl.float32, bitcast=True)
                scaled = residual / tl.where(peak > tolerance, unit, 1.0)[:, None]
                digit = tl.where(
                    peak[:, None] > tolerance,
                    tl.maximum(-127.0, tl.minimum(127.0, tl.floor(scaled + 0.5))),
                    0.0,
                ).to(tl.int8)
                product = tl.dot(digit, k, out_dtype=tl.int32)
                acc += product.to(tl.float32) * unit[:, None]
                residual -= digit.to(tl.float32) * unit[:, None]
                peak = tl.max(tl.abs(residual), 1)
        anchor = next_anchor
    if SPLITS > 1:
        slot = rows.to(tl.int64) * SPLITS + split
        tl.store(Out + slot[:, None] * 512 + channels[None, :], acc)
        tl.store(Lse + slot * 2, anchor)
        tl.store(Lse + slot * 2 + 1, norm)
    else:
        denominator = tl.where(norm > 0.0, norm, 1.0)
        tl.store(
            Out + rows[:, None] * 512 + channels[None, :], acc / denominator[:, None]
        )
        tl.store(
            Lse + (batch * H + heads) * S + query,
            tl.where(norm > 0.0, anchor + tl.log(denominator), float("inf")),
        )


@triton.jit
def portable_merge(
    Partial,
    Stats,
    Out,
    Lse,
    H: tl.constexpr,
    S: tl.constexpr,
    W: tl.constexpr,
    PAD: tl.constexpr,
    PAGE_H: tl.constexpr,
):
    row = tl.program_id(0)
    pages = tl.arange(0, PAD)
    channels = tl.arange(0, 512)
    idx = (row // H * PAGE_H + row % H).to(tl.int64) * W + pages
    maxima = tl.load(Stats + idx * 2, mask=pages < W, other=-float("inf"))
    norms = tl.load(Stats + idx * 2 + 1, mask=pages < W, other=0.0)
    maximum = tl.max(maxima, 0)
    factors = tl.exp(maxima - tl.where(maximum == -float("inf"), 0.0, maximum))
    denom = tl.sum(norms * factors, 0)
    out = tl.load(
        Partial + idx[:, None] * 512 + channels[None, :],
        mask=pages[:, None] < W,
        other=0.0,
    )
    value = tl.sum(out * factors[:, None], 0) / tl.where(denom > 0.0, denom, 1.0)
    tl.store(Out + row * 512 + channels, value)
    b = row // (H * S)
    query = row // H % S
    head = row % H
    tl.store(
        Lse + (b * H + head) * S + query,
        tl.where(denom > 0.0, maximum + tl.log(denom), float("inf")),
    )


def launch(fn, cores, tensors, scalars):
    options = {} if fn is paged_decode else LAUNCH_OPTIONS
    launch_cached(fn, cores, tensors, scalars, options)


def allocate_scratch(device, words, pv_words):
    # Reuse a thread-safe per-(device, stream) backing buffer across decode calls
    # while keeping interior typed views disjoint.
    p_words = words // 2
    total = 2 * words + p_words + pv_words
    dev_idx = device.index if device.index is not None else 0
    stream = current_npu_stream(dev_idx)
    buf = get_scratch_backing("dense_mla", device, dev_idx, stream, total)
    backing = buf[:total]
    c, r, p, pv = backing.split((words, words, p_words, pv_words))
    return c, r.view(torch.float32), p.view(torch.int8), pv
