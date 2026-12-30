# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""MLU sampling with split integer RNG and bounded partial reductions."""
import triton
import triton.language as tl

from flaggems_vllm.ops.gumbel_sample import (
    _gumbel_from_uniform,
    _masked_argmax,
    _sample_scores,
)


# The 590 toolchain can miscompile 32-bit unsigned shifts on vector offsets.
# Read both halves of each seed and truncate widened products explicitly.
@triton.jit
def _cam_mix(h, x):
    k = (x.to(tl.int64) * -862048943) & 4294967295
    k = ((k << 15) | (k >> 17)) & 4294967295
    k = (k * 461845907) & 4294967295
    t = (h ^ k) & 4294967295
    t = ((t << 13) | (t >> 19)) & 4294967295
    return (t * 5 + 3864292196) & 4294967295


@triton.jit
def _split_uniform(lo, hi, pos, idx):
    h = _cam_mix(lo ^ lo, lo)
    h = _cam_mix(h, hi)
    h = _cam_mix(h, pos)
    h = _cam_mix(h, idx)
    h = h ^ 16
    h = ((h ^ (h >> 16)) * -2048144789) & 4294967295
    h = ((h ^ (h >> 13)) * -1028477387) & 4294967295
    v = (h ^ (h >> 16)) & 4294967295
    hi16 = (v >> 16).to(tl.int32).to(tl.float32)
    lo16 = (v & 65535).to(tl.int32).to(tl.float32)
    return hi16 * 1.52587890625e-05 + (lo16 + 0.5) * 2.3283064365386963e-10


@triton.jit
def _sample_tile(
    logits,
    seeds,
    positions,
    row,
    req,
    temp,
    tile,
    VOCAB: tl.constexpr,
    APPLY: tl.constexpr,
):
    idx = tile * 1024 + tl.arange(0, 1024)
    mask = idx < VOCAB
    x = tl.load(logits + row * VOCAB + idx, mask, float("-inf"))
    noise = tl.full((1024,), 0.0, tl.float32)
    if temp != 0.0:
        lo = tl.load(seeds + 2 * req)
        hi = tl.load(seeds + 2 * req + 1)
        p = tl.load(positions + 2 * row)
        noise = _gumbel_from_uniform(_split_uniform(lo, hi, p, idx), False)
    scores = _sample_scores(x, noise, temp, APPLY, False)
    return _masked_argmax(scores, idx, mask)


@triton.jit(do_not_specialize=["row_start"])
def _sample(
    logits,
    mapping,
    temperature,
    seeds,
    positions,
    ids,
    maxes,
    out,
    row_start,
    VOCAB: tl.constexpr,
    BLOCKS: tl.constexpr,
    APPLY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) + row_start
    block = tl.program_id(1)
    req = tl.load(mapping + row).to(tl.int64)
    temp = tl.load(temperature + req, req >= 0, 0.0).to(tl.float32)
    # Keep logical token indices for the RNG. Contiguous tile ranges and
    # strict updates preserve the lowest token ID on ties across both passes.
    tiles: tl.constexpr = (VOCAB + 1023) // 1024
    first = block
    if tiles > BLOCKS:
        first = block * tiles // BLOCKS
    mx, winner = _sample_tile(
        logits, seeds, positions, row, req, temp, first, VOCAB, APPLY
    )
    if tiles > BLOCKS:
        end = (block + 1) * tiles // BLOCKS
        for tile in range(first + 1, end):
            value, token = _sample_tile(
                logits, seeds, positions, row, req, temp, tile, VOCAB, APPLY
            )
            winner = tl.where(value > mx, token, winner)
            mx = tl.maximum(mx, value)
    if BLOCKS == 1:
        tl.store(out + row, winner.to(tl.int64))
    else:
        tl.store(ids + row * BLOCKS + block, winner.to(tl.int64))
        tl.store(maxes + row * BLOCKS + block, mx)
