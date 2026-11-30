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

"""Input preparation for the gfx938 FP8 MegaMoE backend."""

import triton
import triton.language as tl


@triton.jit
def _prepare_hidden(
    hidden,
    topk_ids,
    topk_weights,
    placement,
    quantized,
    scales,
    remapped_ids,
    active_ids,
    route_weights,
    epoch,
    status,
    HAS_PLACEMENT: tl.constexpr,
    ADVANCE_EPOCH: tl.constexpr,
):
    hidden_size: tl.constexpr = 5120
    experts: tl.constexpr = 384
    top_k: tl.constexpr = 6
    row = tl.program_id(0)
    columns = tl.arange(0, 8192)
    x = tl.load(hidden + row * hidden_size + columns, columns < hidden_size, 0.0).to(
        tl.float32
    )
    peak = tl.maximum(tl.max(tl.abs(x), 0), 1.0e-4)
    scale = peak * (1.0 / 448.0)
    # Preserve the reciprocal and rounding order of the measured gfx938 path.
    inverse = tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1",
        constraints="=v,v",
        args=[scale],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    q = tl.minimum(448.0, tl.maximum(-448.0, x * inverse)).to(tl.float8e4nv)
    tl.store(quantized + row * hidden_size + columns, q, columns < hidden_size)
    tl.store(scales + row, scale)

    slots = tl.arange(0, 8)
    offsets = row * top_k + slots
    expert = tl.load(topk_ids + offsets, slots < top_k, -1)
    if HAS_PLACEMENT:
        valid = (expert >= 0) & (expert < experts)
        physical = tl.load(placement + tl.where(valid, expert, 0), valid, 0)
        expert = tl.where(valid, physical, expert)
    weight = tl.load(topk_weights + offsets, slots < top_k, 0.0).to(tl.float32)
    tl.store(remapped_ids + offsets, expert, slots < top_k)
    tl.store(active_ids + offsets, tl.where(weight != 0.0, expert, -1), slots < top_k)
    tl.store(route_weights + offsets, weight, slots < top_k)

    if ADVANCE_EPOCH:
        if row == 0:
            generation = tl.load(epoch)
            if (generation < 0) | (generation >= 0x3FFFFFFE):
                tl.atomic_or(status, 1, sem="relaxed")
            else:
                tl.store(epoch, generation + 1)


def prepare_hidden(
    hidden,
    topk_ids,
    topk_weights,
    quantized,
    scales,
    remapped_ids,
    active_ids,
    route_weights,
    *,
    placement=None,
    device_epoch=None,
    sync_status=None,
    _compile_only=False,
):
    """Prepare one positive-size bucket on the current gfx938 stream.

    The caller owns contiguous buffers for BF16 [T,5120] input, E4M3FN
    [T,5120] output, FP32 [T] scales, INT64 [T,6] input and remapped IDs,
    INT32 [T,6] active IDs for the fused kernel, and FP32 [T,6] weights.
    placement, when supplied, maps 384 logical expert IDs to physical
    experts; the caller arranges the weights in that order. A device epoch and
    sticky synchronization status are both INT32 single-element tensors.
    """
    rows = hidden.shape[0]
    if rows == 0:
        raise ValueError("input preparation requires a positive row count")
    if (device_epoch is None) != (sync_status is None):
        raise ValueError("device_epoch and sync_status must be provided together")

    args = (
        hidden,
        topk_ids,
        topk_weights,
        placement if placement is not None else topk_ids,
        quantized,
        scales,
        remapped_ids,
        active_ids,
        route_weights,
        device_epoch if device_epoch is not None else topk_ids,
        sync_status if sync_status is not None else topk_ids,
    )
    options = dict(
        HAS_PLACEMENT=placement is not None,
        ADVANCE_EPOCH=device_epoch is not None,
        num_warps=4,
    )
    if _compile_only:
        return _prepare_hidden.warmup(*args, grid=(rows,), **options)
    _prepare_hidden[(rows,)](*args, **options)
