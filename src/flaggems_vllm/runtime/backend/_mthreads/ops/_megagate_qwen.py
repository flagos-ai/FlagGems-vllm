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


"""Single-launch Qwen projection and routing on MP31."""

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None
    tle = None

bitonic_topk = getattr(tl, "topk", None)


@triton.jit
def ordered_key(logits, expert, E: tl.constexpr):
    raw = tl.where(logits == 0, 0.0, logits).to(tl.bfloat16).to(tl.uint16, bitcast=True)
    ordered = raw ^ tl.where((raw & 0x8000) != 0, 0xFFFF, 0x8000).to(tl.uint16)
    return ordered.to(tl.uint32) * E + (E - 1 - expert[None, :]).to(tl.uint32)


@triton.jit
def write_keys(
    keys, Weights, IDs, rows, T: tl.constexpr, E: tl.constexpr, K: tl.constexpr
):
    S: tl.constexpr = triton.next_power_of_2(K)
    order = (keys // E).to(tl.uint16)
    raw = order ^ tl.where((order & 0x8000) != 0, 0x8000, 0xFFFF).to(tl.uint16)
    scores = raw.to(tl.bfloat16, bitcast=True).to(tl.float32)
    slots = tl.arange(0, S)
    weights = tl.exp(scores - tl.max(scores, 1)[:, None])
    weights = tl.where(slots[None, :] < K, weights, 0.0)
    out = rows[:, None] * K + slots[None, :]
    mask = (rows[:, None] < T) & (slots[None, :] < K)
    tl.store(Weights + out, weights / tl.sum(weights, 1)[:, None], mask)
    tl.store(IDs + out, (E - 1 - keys % E).to(tl.int32), mask)


@triton.jit
def publish_shard(
    acc,
    Scratch,
    rows,
    experts,
    shard,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
):
    P: tl.constexpr = E // BN
    S: tl.constexpr = triton.next_power_of_2(K)
    shards = bitonic_topk(
        ordered_key(acc.to(tl.bfloat16).to(tl.float32), experts, E), S
    )
    slots = shard * S + tl.arange(0, S)
    tl.store(
        Scratch + rows[:, None] * (P * S) + slots[None, :],
        shards,
        rows[:, None] < T,
    )


@triton.jit
def route_last(
    Scratch,
    Arrivals,
    Weights,
    IDs,
    tile,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    R: tl.constexpr,
):
    P: tl.constexpr = E // BN
    S: tl.constexpr = triton.next_power_of_2(K)
    # The caller synchronizes its writers before publishing the arrival.
    ticket = tl.atomic_add(Arrivals + tile, 1, sem="acq_rel", scope="gpu")
    if (ticket & (P - 1)) == P - 1:
        for chunk in range(BM // R):
            route_rows = tile * BM + chunk * R + tl.arange(0, R)
            slots = tl.arange(0, P * S)
            all_keys = tl.load(
                Scratch + route_rows[:, None] * (P * S) + slots[None, :],
                route_rows[:, None] < T,
                0,
                cache_modifier=".cg",
            )
            selected = bitonic_topk(all_keys, S)
            write_keys(selected, Weights, IDs, route_rows, T, E, K)


@triton.jit
def project_and_route_last(
    X,
    W,
    Scratch,
    Arrivals,
    Weights,
    IDs,
    T: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    R: tl.constexpr,
    STAGES: tl.constexpr,
):
    tile = tl.program_id(0)
    shard = tl.program_id(1)
    rows = tile * BM + tl.arange(0, BM)
    experts = shard * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for step in tl.range(H // BK, num_stages=STAGES):
        x = X.load([tile * BM, step * BK])
        w = W.load([shard * BN, step * BK])
        acc = tl.dot(x, tl.trans(w), acc)
    publish_shard(acc, Scratch, rows, experts, shard, T, E, K, BN)
    tl.debug_barrier()
    route_last(Scratch, Arrivals, Weights, IDs, tile, T, E, K, BM, BN, R)


@triton.jit
def load_dual_tiles(
    X,
    W,
    writer,
    row,
    H: tl.constexpr,
    BM: tl.constexpr,
    E: tl.constexpr,
    BK: tl.constexpr,
):
    for step in range(H // BK):
        slot = writer.acquire(step)
        tle.gpu.copy(X, slot.x, (BM, BK), (row, step * BK))
        tle.gpu.copy(W, slot.w0, (E // 2, BK), (0, step * BK))
        tle.gpu.copy(W, slot.w1, (E // 2, BK), (E // 2, step * BK))
        writer.commit(step)


@triton.jit
def compute_dual_tiles(
    reader,
    Weights,
    IDs,
    row,
    T: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    acc0 = tl.full((BM, E // 2), 0, tl.float32)
    acc1 = tl.full((BM, E // 2), 0, tl.float32)
    for step in range(H // BK):
        slot = reader.wait(step).slot
        acc0 = tle.gpu.wgmma(slot.x, slot.w0, acc0, trans_b=True)
        acc1 = tle.gpu.wgmma(slot.x, slot.w1, acc1, trans_b=True)
        acc0 = tle.gpu.wgmma_wait(0, acc0)
        acc1 = tle.gpu.wgmma_wait(0, acc1)
        reader.release(step)
    S: tl.constexpr = triton.next_power_of_2(K)
    experts = tl.arange(0, E // 2)
    k0 = bitonic_topk(ordered_key(acc0.to(tl.bfloat16).to(tl.float32), experts, E), S)
    k1 = bitonic_topk(
        ordered_key(acc1.to(tl.bfloat16).to(tl.float32), experts + E // 2, E), S
    )
    selected = bitonic_topk(tl.join(k0, k1).reshape(BM, 2 * S), S)
    rows = row + tl.arange(0, BM)
    write_keys(selected, Weights, IDs, rows, T, E, K)


@triton.jit
def project_dual_ws(
    X,
    W,
    Weights,
    IDs,
    T: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    STAGES: tl.constexpr,
):
    row = tl.program_id(0) * BM
    x = tle.gpu.alloc((STAGES, BM, BK), X.dtype)
    weight_tile: tl.constexpr = (STAGES, E // 2, BK)
    w0 = tle.gpu.alloc(weight_tile, W.dtype)
    w1 = tle.gpu.alloc(weight_tile, W.dtype)
    pipe = tle.pipe(capacity=STAGES, x=x, w0=w0, w1=w1)
    tle.gpu.warp_specialize(
        (
            (
                compute_dual_tiles,
                (pipe.reader(), Weights, IDs, row, T, H, E, K, BM, BK),
            ),
            (
                load_dual_tiles,
                (X, W, pipe.writer(), row, H, BM, E, BK),
            ),
        ),
        (4,),
        (64,),
    )


class ReboundDescriptor:
    """Reuse validated shape and stride metadata with a new address."""

    __slots__ = ("base", "shape", "strides", "block_shape", "padding", "__weakref__")

    def __init__(self, base, prepared):
        self.base = base
        self.shape = prepared.shape
        self.strides = prepared.strides
        self.block_shape = prepared.block_shape
        self.padding = prepared.padding


class Prepared:
    def __init__(self, x, weight, topk):
        if TensorDescriptor is None or bitonic_topk is None:
            raise NotImplementedError(
                "Qwen MegaGate requires FlagTree tensor descriptors and top-k"
            )
        tokens, hidden = x.shape
        experts = weight.shape[0]
        self._shape = (tokens, topk)
        self._device = x.device
        if hidden == 4096:
            bm, bn, bk = 64, 128, 128
            grid = (triton.cdiv(tokens, bm), experts // bn, 1)
            # A stream owns the scratch and counters for this runner. Each CTA
            # publishes its shard; only the last arrival runs the routing.
            counters = torch.zeros((grid[0],), device=x.device, dtype=torch.int32)
            width = grid[1] * triton.next_power_of_2(topk)
            scratch = torch.empty((tokens, width), device=x.device, dtype=torch.uint32)
            self._workspace = (scratch, counters)
            self._constants = (tokens, hidden, experts, topk, bm, bn, bk, 8, 1)
            warps = 4
            kernel = project_and_route_last
            options = {}
        else:
            if tokens < 2048:
                bm, bk, warps, stages = 32, 64, 4, 2
            elif tokens in (13421, 13422):
                bm, bk, warps, stages = 128, 32, 16, 3
            else:
                bm, bk, warps, stages = 64, 64, 8, 2
            bn = experts // 2
            grid = (triton.cdiv(tokens, bm), 1, 1)
            self._workspace = ()
            self._constants = (tokens, hidden, experts, topk, bm, bk, stages)
            kernel = project_dual_ws
            options = {"enable_backend_opt": True}

        self._x_desc = TensorDescriptor.from_tensor(x, [bm, bk])
        self._weight_desc = TensorDescriptor.from_tensor(weight, [bn, bk])
        self._kernel = kernel.warmup(
            self._x_desc,
            self._weight_desc,
            *self._workspace,
            *self._outputs(),
            *self._constants,
            grid=grid,
            num_warps=warps,
            num_stages=1,
            **options,
        )[grid]

    def _outputs(self):
        return (
            torch.empty(self._shape, device=self._device, dtype=torch.float32),
            torch.empty(self._shape, device=self._device, dtype=torch.int32),
        )

    def clear_cached_descriptors(self):
        self._x_desc = ReboundDescriptor(None, self._x_desc)
        self._weight_desc = ReboundDescriptor(None, self._weight_desc)

    def __call__(self, x, weight, bias):
        x_desc, w_desc = self._x_desc, self._weight_desc
        if x is not x_desc.base:
            x_desc = ReboundDescriptor(x, x_desc)
        if weight is not w_desc.base:
            w_desc = ReboundDescriptor(weight, w_desc)
        weights, ids = self._outputs()
        self._kernel(x_desc, w_desc, *self._workspace, weights, ids, *self._constants)
        return weights, ids
