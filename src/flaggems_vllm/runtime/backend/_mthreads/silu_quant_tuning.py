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

"""MUSA MTT S5000 launch plan for :func:`flaggems_vllm.silu_and_mul_quant`.

This lives next to the vendor package instead of ``ops/`` because importing
``flaggems_vllm.runtime.backend._mthreads.ops`` fails on Triton builds that ship
without ``triton.experimental.tle`` (a dependency of the MUSA INT8 matmul ops),
which would take the launch plan down with it.  The generic kernel looks this
module up lazily, so the tuned tiles still apply.

The S5000 reaches its best throughput with a 1024 element block and eight warps
on the 8192 wide rows, and with a 2048 element block on the widest ones; the
generic CUDA heuristic under-issues warps there and leaves 7-9% on the table.
Tiles were measured with ``FGV_SILU_QUANT_*`` pinned on a S5000 container; the
comments quote the per-call time of the shape that motivated each entry.
"""

_TILES = (
    # hidden >= 12288: (4096, 14336) 210 us vs 229 us.
    (12288, 2048, 8, 2),
    # hidden >= 4096: (4096, 8192) 123 us (fp16) / 142 us (bf16) vs 128 / 153.
    (4096, 1024, 8, 2),
)

# Launch bound shapes: ~40 us per call on this device, tile independent.
_SMALL = (1024, 4, 2)


def config(m, d):
    for minimum, block, warps, stages in _TILES:
        if d >= minimum:
            return block, warps, stages
    if m * d <= (1 << 21):
        return _SMALL
    return None
