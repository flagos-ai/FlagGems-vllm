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


"""One MP31 program projects a tile of tokens and routes it to the best experts."""

import weakref

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.backends.mthreads.compiler import MUSAOptions
from triton.language import core
from triton.language.extra.musa import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor

# Newer MP31 compilers support sliced layout hints and vectorized reductions.
# FlagTree 0.7.0 can assign the layout to the full logits and winner tiles.
_VECTOR_OPTIONS = {
    "canonicalize_lane_shuffles": True,
    "mp31_vector_arithmetic": True,
    "fp32_vector_width": 4,
    "tme_issue_warp": True,
    "exp2_native": True,
    "exp2_vector_width": 4,
    "local_max_vector_width": 4,
    "disable_max_ilp_scheduler": True,
}
_HAS_VECTOR_OPTIONS = _VECTOR_OPTIONS.keys() <= MUSAOptions.__dataclass_fields__.keys()


@core.extern
def _musa_exp(x, _semantic=None):
    fp32 = core.dtype("fp32")
    return core.extern_elementwise(
        "",
        "",
        [x],
        {(fp32,): ("__mt_exp_fast_f32", fp32)},
        is_pure=True,
        _semantic=_semantic,
    )


@triton.jit
def _top_pair(a, b, c, d):
    return tl.maximum(a, c), tl.maximum(tl.minimum(a, c), tl.maximum(b, d))


@triton.jit
def _grouped_ranks(ranking, M: tl.constexpr):
    groups = tl.reshape(ranking, (M, 8, 32))
    first, second = tl.reduce(
        (groups, tl.full((M, 8, 32), -float("inf"), tl.float32)),
        axis=2,
        combine_fn=_top_pair,
    )
    scores = first + second
    g = tl.arange(0, 8)
    chosen = tl.full((M, 8), False, tl.int1)
    for step in tl.static_range(4):
        best = tl.max(scores, 1)
        group = tl.min(tl.where(scores == best[:, None], g[None, :], 8), 1)
        chosen = chosen | (group[:, None] == g[None, :])
        scores = tl.where(chosen, -float("inf"), scores)
    return tl.reshape(tl.where(chosen[:, :, None], groups, -float("inf")), (M, 256))


@triton.jit
def _scores(x, MODE: tl.constexpr):
    if MODE == "sqrt_softplus_bias":
        # softplus(x) = max(x, 0) + log1p(exp(-abs(x))). For small e,
        # avoid cancellation in log(1+e) with the first two Taylor terms.
        e = tl.exp2(-tl.abs(x) * 1.4426950408889634)
        softplus = tl.where(
            x < -7.0, e * (1.0 - e * 0.5), tl.log2(1.0 + e) * 0.6931471805599453
        )
        return tl.sqrt(tl.maximum(x, 0.0) + softplus)
    else:
        # Keep exp rounded before adding 1. The identity abs(exp(x))
        # prevents contraction of the final multiply with the addition,
        # which changes the stable order for nearly tied group scores.
        return libdevice.fast_dividef(1.0, 1.0 + tl.abs(_musa_exp(-x)))


@triton.jit
def _load_tiles(
    writer,
    X,
    X2,
    W,
    first,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    EXTRA: tl.constexpr,
    STAGES: tl.constexpr,
):
    for tile in tl.range(0, H // K, num_stages=1, loop_unroll_factor=STAGES):
        slot = writer.acquire(tile)
        tle.gpu.copy(X, slot.x, (M, K), (first, tile * K))
        if EXTRA:
            tle.gpu.copy(X2, slot.x2, (EXTRA, K), (first + M, tile * K))
        tle.gpu.copy(W, slot.w, (N, K), (0, tile * K))
        writer.commit(tile)


@triton.jit
def _projection_offsets(N: tl.constexpr, M: tl.constexpr, LEGACY: tl.constexpr):
    if LEGACY:
        # Keep the transposed store ranges distinct from the routing ranges.
        # FlagTree 0.7.0 otherwise merges them before assigning slice layouts
        # and uses the same value on incompatible axes.
        experts = tl.arange(N, 2 * N) - N
        rows = tl.arange(M, 2 * M) - M
    else:
        experts = tl.arange(0, N)
        rows = tl.arange(0, M)
    return experts[:, None] + rows[None, :] * N


@triton.jit
def _project(
    reader,
    Scratch,
    Scratch2,
    done,
    Bias,
    Weights,
    Ids,
    first,
    tokens,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TOP: tl.constexpr,
    SCALE: tl.constexpr,
    MODE: tl.constexpr,
    LAYOUT: tl.constexpr,
    WARPS: tl.constexpr,
    EXTRA: tl.constexpr,
    STAGES: tl.constexpr,
    ROWS_PER_WARP: tl.constexpr,
):
    # Project all experts in this CTA. An optional second token tile
    # reuses each weight tile without another round trip to global memory.
    acc = tl.full((N, M), 0.0, tl.float32)
    if EXTRA:
        acc2 = tl.full((N, EXTRA), 0.0, tl.float32)
    for tile in tl.range(0, H // K, num_stages=1, loop_unroll_factor=STAGES):
        loaded = reader.wait(tile)
        pending = tle.gpu.wgmma(loaded.slot.w, loaded.slot.x, acc, trans_b=True)
        if EXTRA:
            pending2 = tle.gpu.wgmma(loaded.slot.w, loaded.slot.x2, acc2, trans_b=True)
        acc = tle.gpu.wgmma_wait(0, pending)
        if EXTRA:
            acc2 = tle.gpu.wgmma_wait(0, pending2)
        reader.release(tile)
    # Match GateLinear's BF16 output before doing the FP32 routing math.
    # The barrier covers only the consumer warps that share these logits.
    ptr = tle.gpu.local_ptr(Scratch, (0,))
    offs = _projection_offsets(N, M, LAYOUT is None)
    tl.store(ptr + offs, acc.to(tl.bfloat16))

    if EXTRA:
        ptr2 = tle.gpu.local_ptr(Scratch2, (0,))
        offs2 = _projection_offsets(N, EXTRA, LAYOUT is None)
        tl.store(ptr2 + offs2, acc2.to(tl.bfloat16))

    tle.gpu.barrier_arrive(done, phaseIdx=0)
    tle.gpu.barrier_wait(done, phaseIdx=0)

    B: tl.constexpr = WARPS * ROWS_PER_WARP
    LANES: tl.constexpr = 32 // ROWS_PER_WARP
    off = tl.arange(0, B)[:, None] * N + tl.arange(0, N)[None, :]
    # Keep each row within a warp. An inferred cross-warp reduction can
    # reuse shared memory while other consumer warps still read it.
    ROUTE_LAYOUT: tl.constexpr = (
        LAYOUT
        if LAYOUT is not None
        else tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    )
    experts = tl.arange(0, N)
    lanes = tl.arange(0, LANES)
    row_indices = tl.arange(0, B)
    if LAYOUT is not None:
        experts = tle.gpu.set_layout(experts, tle.gpu.SlicedEncoding(0, LAYOUT))
        lanes = tle.gpu.set_layout(lanes, tle.gpu.SlicedEncoding(0, LAYOUT))
        row_indices = tle.gpu.set_layout(row_indices, tle.gpu.SlicedEncoding(1, LAYOUT))
    if MODE != "softmax":
        bias = tl.load(Bias + experts)
    for i in tl.range(0, tl.cdiv(M + EXTRA, B), num_stages=1, loop_unroll_factor=1):
        base = ptr + i * B * N
        if EXTRA:
            base = tl.where(i < M // B, base, ptr2 + (i * B - M) * N)
        offsets = off
        # Wrap inactive rows in the last strip within the smaller allocation.
        # Those rows are excluded by the two bounds on the final stores.
        if EXTRA and B > EXTRA:
            offsets = tl.where(i < M // B, off, off % (EXTRA * N))
        addresses = base + offsets
        if LAYOUT is not None:
            addresses = tle.gpu.set_layout(addresses, LAYOUT)
        logits = tl.load(addresses)
        logits = tle.gpu.set_layout(logits, ROUTE_LAYOUT)
        x = logits.to(tl.float32)
        if MODE == "softmax":
            # Sort BF16 by signed value, then prefer the lower expert index.
            bits = tl.where(x == 0.0, 0.0, x).to(tl.int32, bitcast=True)
            keys = (tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits) & -65536) | (
                N - 1 - experts
            )[None, :]
        else:
            ranking = _scores(x, MODE) + bias[None, :]
            if MODE == "grouped_sigmoid_bias":
                ranking = _grouped_ranks(ranking, B)
            # The payload fits exactly in 24 bits. The upper 8 break ties by
            # lower expert ID. The low 16 preserve the original BF16 logit
            # for normalization without correction bias.
            payload = (
                ((N - 1 - experts)[None, :] << 16)
                | ((x.to(tl.int32, bitcast=True) >> 16) & 65535)
            ).to(tl.float32)
        win = tl.full((B, LANES), 0, tl.int32)
        win = tle.gpu.set_layout(win, ROUTE_LAYOUT)
        for pick in tl.static_range(TOP):
            if MODE == "softmax":
                item = tl.max(keys, 1)
                keys = tl.where(keys == item[:, None], -2147483648, keys)
            else:
                best = tl.max(ranking, 1)
                item = tl.max(tl.where(ranking == best[:, None], payload, -1.0), 1)
                ranking = tl.where(payload == item[:, None], -float("inf"), ranking)
            win = tl.where(lanes[None, :] == pick, item[:, None].to(tl.int32), win)
        valid = lanes[None, :] < TOP
        if MODE == "softmax":
            picked = (tl.where(win < 0, win ^ 0x7FFFFFFF, win) & -65536).to(
                tl.float32, bitcast=True
            )
            values = tl.exp(
                picked - tl.max(tl.where(valid, picked, -float("inf")), 1)[:, None]
            )
            ids = (N - 1) - (win & 65535)
        else:
            values = _scores((win << 16).to(tl.float32, bitcast=True), MODE)
            ids = (N - 1) - (win >> 16)
        values = tl.where(valid, values, 0.0)
        weights = values * (SCALE / tl.sum(values, 1))[:, None]
        rows = first + i * B + row_indices
        out = rows[:, None] * TOP + lanes[None, :]
        mask = (rows[:, None] < tokens) & (rows[:, None] < first + M + EXTRA) & valid
        tl.store(Ids + out, ids, mask)
        tl.store(Weights + out, weights, mask)


@triton.jit
def _megagate_kernel(
    X,
    X2,
    W,
    Bias,
    Weights,
    Ids,
    tokens,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TOP: tl.constexpr,
    SCALE: tl.constexpr,
    MODE: tl.constexpr,
    LAYOUT: tl.constexpr,
    WARPS: tl.constexpr,
    STAGES: tl.constexpr,
    EXTRA: tl.constexpr,
    ROWS_PER_WARP: tl.constexpr,
):
    first = tl.program_id(0) * (M + EXTRA)
    x = tle.gpu.alloc((STAGES, M, K), tl.bfloat16)
    w = tle.gpu.alloc((STAGES, N, K), tl.bfloat16)
    if EXTRA:
        x2 = tle.gpu.alloc((STAGES, EXTRA, K), tl.bfloat16)
        pipe = tle.pipe(capacity=STAGES, name="tiles", x=x, x2=x2, w=w)
    else:
        pipe = tle.pipe(capacity=STAGES, name="tiles", x=x, w=w)
    done = tle.gpu.alloc_barrier(arrive_count=WARPS, init=tle.gpu.PENDING)
    scratch = tle.gpu.alloc((M * N,), tl.bfloat16)
    if EXTRA:
        scratch2 = tle.gpu.alloc((EXTRA * N,), tl.bfloat16)
    else:
        scratch2 = scratch
    tle.gpu.warp_specialize(
        [
            (
                _project,
                (
                    pipe.reader(),
                    scratch,
                    scratch2,
                    done,
                    Bias,
                    Weights,
                    Ids,
                    first,
                    tokens,
                    H,
                    M,
                    N,
                    K,
                    TOP,
                    SCALE,
                    MODE,
                    LAYOUT,
                    WARPS,
                    EXTRA,
                    STAGES,
                    ROWS_PER_WARP,
                ),
            ),
            (
                _load_tiles,
                (
                    pipe.writer(),
                    X,
                    X2 if EXTRA else X,
                    W,
                    first,
                    H,
                    M,
                    N,
                    K,
                    EXTRA,
                    STAGES,
                ),
            ),
        ],
        worker_num_warps=[4],
        worker_num_regs=[24],
    )


def _config(tokens, profile):
    """Return the two token tile sizes, reduction tile, stages and rows per warp."""
    # MP31 has 60 SMs on S5000. The extra 16 or 32 rows avoid another
    # partial wave of CTAs when the next power of two would waste work.
    if profile.experts == 512:
        if tokens <= 32 * 60:
            return 32, 0, 32, 3, 2
        if 64 * 60 < tokens <= 80 * 60 or tokens > 128 * 60:
            return 64, 16, 32, 3, 1
        return 64, 0, 32, 3, 2
    if tokens <= 32 * 60:
        return 32, 0, 64, 3, 2
    rows = 4 if profile.routing == "grouped_sigmoid_bias" else 2
    if tokens <= 64 * 60:
        return 64, 0, 32, 4, rows
    if tokens <= 96 * 60:
        return 64, 16 if tokens <= 80 * 60 else 32, 32, 4, rows
    # Large grouped routes benefit more from four rows per warp than
    # the smaller number of waves with the 144-row projection tile.
    if tokens <= 144 * 60 or (tokens > 128 * 120 and rows == 2):
        # The 144-row tile leaves no shared memory for a layout conversion.
        return 128, 16, 32, 4, 1
    return 128, 0, 32, 5, rows


class Prepared:
    """Compile once per shape and launch on the caller's current MUSA stream."""

    def __init__(self, x, weight, bias, profile):
        tokens, hidden = x.shape
        n = profile.experts
        m, extra, k, stages, rows = _config(tokens, profile)
        warps = 16
        if not _HAS_VECTOR_OPTIONS:
            # Leave room for shared-memory layout conversions.
            rows = 1
            stages = min(stages, 2 if extra and n == 512 else 4)
        layout = (
            tle.gpu.BlockEncoding([1, 1], [rows, 32 // rows], [warps, 1], [1, 0])
            if _HAS_VECTOR_OPTIONS
            else None
        )
        self._shape = (tokens, profile.topk)
        self._ids_dtype = (
            torch.int64 if profile.routing == "sqrt_softplus_bias" else torch.int32
        )
        self._meta = (
            tokens,
            hidden,
            m,
            n,
            k,
            profile.topk,
            profile.routed_scaling_factor,
            profile.routing,
            layout,
            warps,
            stages,
            extra,
            rows,
        )
        self._x_block = [m, k]
        self._tail_block = [extra, k] if extra else None
        self._w_block = [n, k]
        self._cached = None
        grid = (triton.cdiv(tokens, m + extra), 1, 1)
        kernel = _megagate_kernel.warmup(
            *self._descriptors(x, weight),
            bias,
            torch.float32,
            self._ids_dtype,
            *self._meta,
            grid=grid,
            num_warps=warps,
            num_stages=1,
            enable_backend_opt=True,
            **(_VECTOR_OPTIONS if _HAS_VECTOR_OPTIONS else {}),
        )
        self._launch = kernel[grid]

    def clear_cached_descriptors(self):
        self._cached = None

    def _descriptors(self, x, weight):
        # Cache metadata without extending the lifetime of model inputs.
        cached = self._cached
        if cached is not None and cached[0]() is x and cached[1]() is weight:
            return cached[2]
        x_ref = weakref.proxy(x)
        descriptors = (
            TensorDescriptor.from_tensor(x_ref, self._x_block),
            (
                TensorDescriptor.from_tensor(x_ref, self._tail_block)
                if self._tail_block
                else None
            ),
            TensorDescriptor.from_tensor(weakref.proxy(weight), self._w_block),
        )
        self._cached = (weakref.ref(x), weakref.ref(weight), descriptors)
        return descriptors

    def __call__(self, x, weight, bias):
        weights = torch.empty(self._shape, device=x.device, dtype=torch.float32)
        ids = torch.empty(self._shape, device=x.device, dtype=self._ids_dtype)
        self._launch(*self._descriptors(x, weight), bias, weights, ids, *self._meta)
        return weights, ids
