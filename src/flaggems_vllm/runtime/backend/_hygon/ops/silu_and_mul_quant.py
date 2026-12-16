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

"""Hygon BW1000 launch plan for :func:`flaggems_vllm.silu_and_mul_quant`.

The BW1000 back end keeps the CUDA personality, so the generic heuristic is
correct but not optimal: the wide rows it classifies as "large" want a block of
8192 with eight warps, and the widest rows want a much narrower block to keep
the per program row slice in registers.  Tiles were measured on a BW1000 with
``FGV_SILU_QUANT_BLOCK/WARPS/STAGES`` pinned; comments quote the per-call time
of the shape that motivated each entry.
"""

import importlib

_KERNEL = importlib.import_module("flaggems_vllm.ops.silu_and_mul_quant")

_TILES = (
    # hidden >= 12288: (4096, 14336) 305 us at 1 warp vs 310 us at 4.
    # A single warp per block keeps the fp32 pipeline of one lane busy and
    # still leaves enough blocks (7 per row) to fill the CUs.
    (12288, 2048, 1, 3),
    # hidden >= 4096: (4096, 8192) 174.7 us with a 4096 wide block and one
    # warp vs 196.5 us with two warps (measured on a BW1000, fp16/bf16).
    (4096, 4096, 1, 3),
    # hidden >= 2048: (4096, 2048) 73.6 us vs 75.4 us.
    (2048, 1024, 4, 3),
)

# Launch bound shapes: a single narrow row already costs ~66 us per call here,
# so the tile is irrelevant next to the dispatch overhead.
_SMALL = (1024, 4, 2)


def _config(m, d):
    for minimum, block, warps, stages in _TILES:
        if d >= minimum:
            return block, warps, stages
    if m * d <= (1 << 21):
        return _SMALL
    return None


def silu_and_mul_quant(x, scale, out=None):
    return _KERNEL.silu_and_mul_quant(x, scale, out)


def silu_and_mul_quant_out(x, scale, out):
    return _KERNEL.silu_and_mul_quant_out(x, scale, out)


_KERNEL.set_config_provider(_config)

# Measured on a BW1000: the elementwise f32 -> float8_e4m3fn cast costs ~190 us
# on (4096, 14336), i.e. 43% of the call, while the integer conversion in the
# shared kernel replaces it with three float ops and a few integer ops and wins
# ~155 us.  Prefer it; the native cast and the fp32 scratch path stay as
# fallbacks in case a future Triton lowers the cast differently.
_KERNEL.set_fp8_mode((5, 0, 2))

__all__ = ["silu_and_mul_quant", "silu_and_mul_quant_out"]
