# SPDX-License-Identifier: Apache-2.0
"""BW1000 FP32 dynamic Top-6 with per-device compiled launchers."""
import threading

import torch
import triton
import triton.language as tl


@triton.jit
def pick(a, i, w, b, j, v):
    take = (a > b) | ((a == b) & (i < j))
    return tl.where(take, a, b), tl.where(take, i, j), tl.where(take, w, v)


@triton.jit
def carry(x, b, w, ids, route, E: tl.constexpr, B: tl.constexpr, SCALE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    value = tl.load(x + row * E + col, col < E, 0.0)
    raw = tl.sqrt(tl.where(value > 20.0, value, tl.log(1.0 + tl.exp(value))))
    score = tl.where(col < E, raw + tl.load(b + col, col < E, 0.0), -float("inf"))
    index = tl.where(col < E, col, 2147483647)
    selected = ()
    total = 0.0
    for k in tl.static_range(6):
        _, expert, weight = tl.reduce((score, index, raw), 0, pick)
        selected += (weight,)
        total += weight
        tl.store(ids + row * 6 + k, expert)
        tl.store(route + row * 6 + k, row * 6 + k)
        score = tl.where(col == expert, -float("inf"), score)
        index = tl.where(col == expert, 2147483647, index)
    for k in tl.static_range(6):
        tl.store(
            w + row * 6 + k, selected[k] * (SCALE / tl.where(total > 0, total, 1.0))
        )


@triton.jit
def split(x, b, w, ids, aux, E: tl.constexpr, B: tl.constexpr, SCALE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    scores = ()
    raws = ()
    for j in tl.static_range(3):
        i = col + j * 128
        v = tl.load(x + row * 384 + i)
        raw = tl.sqrt(tl.where(v > 20.0, v, tl.log(1.0 + tl.exp(v))))
        scores += (raw + tl.load(b + i),)
        raws += (raw,)
    total = 0.0
    selected = ()
    for k in tl.static_range(6):
        s, idx, weight = pick(scores[0], col, raws[0], scores[1], col + 128, raws[1])
        s, idx, weight = pick(s, idx, weight, scores[2], col + 256, raws[2])
        _, winner, value = tl.reduce((s, idx, weight), 0, pick)
        tl.store(ids + row * 6 + k, winner)
        tl.store(aux + row * 6 + k, row * 6 + k)
        total += value
        selected += (value,)
        updated = ()
        for j in tl.static_range(3):
            updated += (tl.where(col + j * 128 == winner, -float("inf"), scores[j]),)
        scores = updated
    for k in tl.static_range(6):
        tl.store(
            w + row * 6 + k, selected[k] * (SCALE / tl.where(total > 0, total, 1.0))
        )


_cache = {}
_compile_lock = threading.Lock()
_dist_context = type(carry).run.__globals__.get("DistributedRtContext")


def _jit(tensors, rows, experts, block, scale):
    fn = split if experts == 384 else carry
    return fn[(rows,)](*tensors, experts, block, scale, num_warps=1)


def _active(hook):
    return bool(getattr(hook, "calls", hook))


def _launch(tensors, rows, experts, scale):
    logits = tensors[0]
    block = triton.next_power_of_2(experts)
    runtime = triton.knobs.runtime
    if (
        split.pre_run_hooks
        or carry.pre_run_hooks
        or _active(runtime.launch_enter_hook)
        or _active(runtime.launch_exit_hook)
        or runtime.debug
        or triton.knobs.compilation.instrumentation_mode
        or (_dist_context is not None and _dist_context().is_lite_mode)
    ):
        return _jit(tensors, rows, experts, block, scale)
    key = (
        logits.device.index,
        rows,
        experts,
        scale,
        tuple(t.data_ptr() % 16 for t in tensors),
    )
    entry = _cache.get(key)
    if entry is None:
        with _compile_lock:
            entry = _cache.get(key)
            if entry is None:
                kernel = _jit(tensors, rows, experts, block, scale)
                _cache[key] = (
                    kernel,
                    kernel.run,
                    kernel.function,
                    kernel.packed_metadata,
                )
                return kernel
    kernel, run, function, packed = entry
    stream = torch.cuda.current_stream(logits.device).cuda_stream
    run(
        rows,
        1,
        1,
        stream,
        function,
        packed,
        None,
        None,
        None,
        *tensors,
        experts,
        block,
        scale,
    )
    return kernel


def launch_dsv4_topk(logits, bias, weights, ids, scale):
    rows, experts = logits.shape
    with torch.cuda.device(logits.device):
        aux = torch.empty_like(ids)
        _launch((logits, bias, weights, ids, aux), rows, experts, float(scale))
