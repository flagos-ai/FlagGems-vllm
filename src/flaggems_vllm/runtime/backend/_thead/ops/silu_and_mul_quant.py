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

"""PPU launch plan for :func:`flaggems_vllm.silu_and_mul_quant`.

PPU only accepts the ``float8_e4m3fnuz`` storage format, so the fused kernel
takes its scaled fallback path; that path issues fewer in flight stores per
program and therefore prefers small blocks.  The generic heuristic, tuned for
the CUDA forward path, overshoots by 4x on the narrow rows and loses up to 8% on
the middling ones.  Tiles were measured with ``FGV_SILU_QUANT_*`` pinned on a
PPU container; comments quote the per-call time of the motivating shape.
"""

import importlib

_KERNEL = importlib.import_module("flaggems_vllm.ops.silu_and_mul_quant")

_TILES = (
    # hidden >= 12288: four warps, not two.  Re-measured with the benchmark
    # itself (core shapes, fp16/bf16): (4096, 28672) 175.4 us -> 174.7 us.
    (12288, 2048, 4, 3),
    # hidden >= 4096 (after the fused halving, i.e. inputs 8192..24576 wide):
    # four warps.  (1024, 16384) 46.6 us -> 40.5 us, (2048, 16384) 75.6 ->
    # 70.2, (4096, 16384) 115.2 -> 111.6.  The old two-warp entry came from a
    # different fp8 conversion path and no longer holds.
    (4096, 2048, 4, 3),
    # hidden >= 2048: (4096, 2048) 16.2 us vs 17.2 us.
    (2048, 4096, 4, 3),
    # hidden >= 512: (65536, 512) 215 us vs 216 us.
    (512, 512, 4, 2),
)

# Launch bound shapes: the device spends ~30 us per call before the kernel
# starts, so only the program count matters.
_SMALL = (2048, 4, 3)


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

# The native Triton fp8 value type on this back end is ``fp8e4b15`` (bias 15),
# while the op must produce ``float8_e4m3fnuz`` bytes: a direct store leaves
# wrong bits (verified: every value off by up to 160 codes).  The integer fnuz
# conversion in the shared kernel is bit exact here (verified over 22M values
# against ``Tensor.to(torch.float8_e4m3fnuz)``), so it is preferred, and it also
# removes the fp32 scratch round trip of the old fallback path.
_KERNEL.set_fp8_mode((6, 2))

__all__ = ["silu_and_mul_quant", "silu_and_mul_quant_out"]
