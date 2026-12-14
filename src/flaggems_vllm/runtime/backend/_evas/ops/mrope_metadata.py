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

"""EVAS MROPE with checked metadata and contiguous adjacent-pair rotation."""
import logging

import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.indices import checked_indices

from flaggems_vllm.ops.mrope import _axis_for_pair
from flaggems_vllm.ops.mrope import mrope as _mrope_impl
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _rotate_adjacent(
    query,
    key,
    cache,
    positions,
    axis_map,
    TOKENS: tl.constexpr,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    ST: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    GLM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    (token, head) = (tl.program_id(0), tl.program_id(1))
    col = tl.arange(0, BLOCK)
    valid = col < ROTARY_DIM
    pair = col // 2
    axis = _axis_for_pair(pair, axis_map, ST, SH, SW, INTERLEAVED, GLM, BLOCK)
    p0 = tl.load(positions + token)
    p1 = tl.load(positions + TOKENS + token)
    p2 = tl.load(positions + 2 * TOKENS + token)
    position = tl.where(axis == 0, p0, tl.where(axis == 1, p1, p2))
    cos = tl.load(cache + position * ROTARY_DIM + pair, valid, other=1).to(tl.float32)
    sin = tl.load(
        cache + position * ROTARY_DIM + ROTARY_DIM // 2 + pair, valid, other=0
    ).to(tl.float32)
    partner = col ^ 1
    first = col & 1 == 0
    if head < Q_HEADS:
        base = token * Q_HEADS * HEAD_SIZE + head * HEAD_SIZE
        values = tl.load(query + base + col, valid, other=0).to(tl.float32)
        paired = tl.gather(values, partner, 0)
        product = paired * sin
        result = tl.where(first, values * cos - product, values * cos + product)
        tl.store(query + base + col, result, valid)
    if head < K_HEADS:
        base = token * K_HEADS * HEAD_SIZE + head * HEAD_SIZE
        values = tl.load(key + base + col, valid, other=0).to(tl.float32)
        paired = tl.gather(values, partner, 0)
        product = paired * sin
        result = tl.where(first, values * cos - product, values * cos + product)
        tl.store(key + base + col, result, valid)


def mrope(
    query,
    key,
    cos_sin_cache,
    positions,
    section_t,
    section_h,
    section_w,
    head_size,
    rotary_dim,
    is_interleaved=False,
    is_interleaved_glm=False,
    is_neox_style=True,
    axis_map=None,
):
    logger.debug("GEMS_EVAS MROPE")
    positions_i32 = checked_indices(
        positions, cos_sin_cache.shape[0], "mrope positions"
    )
    axes_i32 = (
        checked_indices(axis_map, 3, "mrope axis map")
        if is_interleaved_glm and axis_map is not None
        else axis_map
    )
    if not is_neox_style:
        tokens = query.shape[0]
        q_heads = query.shape[1] // head_size
        k_heads = key.shape[1] // head_size
        with torch_device_fn.device(query.device):
            _rotate_adjacent[tokens, max(q_heads, k_heads)](
                query,
                key,
                cos_sin_cache,
                positions_i32,
                axes_i32 if axes_i32 is not None else positions_i32,
                tokens,
                q_heads,
                k_heads,
                head_size,
                rotary_dim,
                section_t,
                section_h,
                section_w,
                bool(is_interleaved),
                bool(is_interleaved_glm),
                BLOCK=triton.next_power_of_2(rotary_dim),
                num_warps=1,
                num_stages=1,
            )
        return (query, key)
    return _mrope_impl(
        query,
        key,
        cos_sin_cache,
        positions_i32,
        section_t,
        section_h,
        section_w,
        head_size,
        rotary_dim,
        is_interleaved,
        is_interleaved_glm,
        is_neox_style,
        axes_i32,
    )


def _install_mrope_override():
    try:
        import importlib

        _mod = importlib.import_module("flaggems_vllm.ops.mrope")
    except Exception:
        return
    if getattr(_mod, "mrope", None) is not mrope:
        setattr(_mod, "mrope", mrope)


_install_mrope_override()
