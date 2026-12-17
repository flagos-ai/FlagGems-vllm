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

"""MetaX C550 launch plan for :func:`flaggems_vllm.silu_and_mul_quant`.

The fused kernel is shared with the CUDA backend, but the tile that saturates a
C550 is very different from the H100 one: wide rows prefer a stretched block and
eight warps, while the generic heuristic splits them into 512 element blocks and
loses up to 20% to extra bookkeeping.  Tiles below were measured with
``tests/../sq_sweep3.py`` over ``FGV_SILU_QUANT_BLOCK/WARPS/STAGES``; the
comments quote the per-call time for the shape that motivated each entry.
"""

import importlib

_KERNEL = importlib.import_module("flaggems_vllm.ops.silu_and_mul_quant")

_TILES = (
    # hidden >= 12288: (4096, 14336) 275 us with seven column blocks per CTA
    # against 291 us with one, at two warps.  Every extra block reuses the row
    # bounds and the reciprocal, and the longer CTA gives the scheduler
    # something to overlap with the loads, which the one block per CTA shape
    # leaves exposed.
    (12288, 2048, 2, 3, 7),
    # hidden >= 4096: (4096, 8192) 161 us at 4 warps, 7 blocks per CTA
    # (168 us with a single block); two warps tie here, four edges it out.
    (4096, 2048, 4, 3, 7),
    # hidden >= 2048: (4096, 2048) 26.9 us, tied with (2048, 4, 3); the row is
    # short enough that a single block per CTA already fills the device.
    (2048, 2048, 4, 3, 1),
)

# Launch bound shapes: one narrow row now costs ~24 us per call on this device,
# so the tile only matters through the number of programs it creates.
_SMALL = (1024, 4, 2)


def _config(m, d):
    for minimum, block, warps, stages, iters in _TILES:
        if d >= minimum:
            return block, warps, stages, iters
    if m * d <= (1 << 21):
        return _SMALL
    return None


def silu_and_mul_quant(x, scale, out=None):
    return _KERNEL.silu_and_mul_quant(x, scale, out)


def silu_and_mul_quant_out(x, scale, out):
    return _KERNEL.silu_and_mul_quant_out(x, scale, out)


_KERNEL.set_config_provider(_config)

# Measured on a C550: the elementwise f32 -> float8_e4m3fn cast costs ~200 us on
# (4096, 14336), i.e. 45% of the call, while the integer conversion in the
# shared kernel replaces it with three float ops and a few integer ops and wins
# ~150 us.  Prefer it; the native cast and the fp32 scratch path stay as
# fallbacks in case a future Triton lowers the cast differently.
_KERNEL.set_fp8_mode((5, 0, 2))

__all__ = ["silu_and_mul_quant", "silu_and_mul_quant_out"]
