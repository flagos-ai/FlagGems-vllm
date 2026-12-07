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

"""What the two FP8 sparse decode layouts on T-Head PPU have in common.

Everything that reads the cache -- the schedule, the tile loads, the
dequantization, the attention loop -- is layout-specific and lives in
flash_mla_with_kvcache_model1.py and flash_mla_with_kvcache_v32.py. What is
left is the same for both: the attention shape, the device constants above the
cache layout, and the launch parameters for merging partition results.
"""

import triton.language as tl

HEADS = tl.constexpr(64)
HEAD_DIM = tl.constexpr(512)
# KV tokens per tile. A 128-token tile halves the per-tile fixed costs but only
# fits with Q in registers instead of a shared tile, and measures slower both
# ways; 32 needs twice the tiles for the same work and measures twice as slow.
BLOCK_N = tl.constexpr(64)
LN2 = tl.constexpr(0.6931471805599453)
LOG2E = 1.4426950408889634
# Partitions (one program each). On the 810E this dominates every other tuning
# knob: a sweep of 8..128 is good at 20, 40 and 80 and markedly worse at 16,
# 24, 32 and 64, with 20 the best at every batch; below 20 the time scales as
# 1/PARTS. A high-water counter added to the attention kernel for the
# measurement showed the device keeping exactly 20 of its programs resident,
# and the same 20 whatever PARTS, the warp count and the shared-memory
# footprint were. Re-measure it if a schedule, a tile size or that footprint
# changes.
PARTS = 20
# combine: heads per program and warps; one head per program parallelizes best
# when a few long requests are spread over all partitions.
COMBINE_HEADS = 1
COMBINE_WARPS = 4
