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

"""Ascend 910B storage plan for :func:`flaggems_vllm.silu_and_mul_quant`.

The 910B has no fp8 dtype at all: ``torch_npu`` rejects
``Tensor.to(torch.float8_e4m3fn)`` and Triton rejects both ``tl.float8e4nv``
and ``tl.float8e4b15`` as value types, so neither an fp8 typed store nor the
scaled fp32 scratch fallback can run here.  The operator therefore stores the
same per-tensor scaled value as ``int8``, using the encoding vLLM-Ascend itself
applies to every W8A8 activation (``fmt`` 8)

    (out / scale).to(tl.float16).cast(tl.int8, overflow_mode="saturate")

i.e. the value is rounded onto the fp16 grid (ties to even), then truncated
toward zero and clamped to ``[-128, 127]``.  Two vector instructions with no
fp32 pass and no integer clamp, and the same tensor ``npu_swiglu_quant``
produces, so a fused Ascend pipeline can consume it unchanged.  ``fmt`` 7
(``round half to even``, the exact ``torch.round`` encoding) stays in the list
as the fallback for builds whose ``cast`` cannot saturate.

Versus the fp8 path this is finer over the representable range (8 magnitude
bits instead of 4, i.e. a 1/128 code step near 1.0 against 2**-3 for e4m3) and
coarser at the top end, because the rails are ``+-127 * scale`` rather than
``+-448 * scale``; consumers must dequantize with the same per-tensor scale
either way.
"""

import importlib

_KERNEL = importlib.import_module("flaggems_vllm.ops.silu_and_mul_quant")

# A wide block matters much more here than on the other backends: the int8 path
# has a single byte per element to write through the same store pipe that reads
# the two fp16 halves, so a narrow block turns the launch into tens of thousands
# of tiny programs (BLOCK 512 costs 3x on (4096, 14336), 3232 us against 1071 us
# for BLOCK 2048, both measured with the rounding encoder).
_TILES = (
    # 4096x14336 prefers the narrow block, 4096x8192 the wide one (524 us
    # instead of 622 us): the wide block folds two 2048 chunks into one
    # program only when the row still fills it, which 8192 does but 14336
    # does not.  Seven chunks per program (a whole row per CTA) is another
    # 1% on 14336 and cuts the launch from 4096 to 586 programs.
    (12288, 2048, 4, 3, 7),
    (2048, 4096, 2, 3, 1),
    (0, 1024, 4, 2, 1),
)
_SMALL = (1024, 4, 2)


def _config(m, d):
    if m * d <= 2**21:
        return _SMALL
    for minimum, block, warps, stages, iters in _TILES:
        if d >= minimum:
            return block, warps, stages, iters
    return None


def silu_and_mul_quant(x, scale, out=None):
    return _KERNEL.silu_and_mul_quant(x, scale, out)


def silu_and_mul_quant_out(x, scale, out):
    return silu_and_mul_quant(x, scale, out)


# The row walking kernel keeps a few hundred programs resident instead of one
# per tile, which is what FlagGems' Ascend pointwise config does
# (max_tile_size=4096, max_grid_size=(num_vectorcore, 1, 1)).  Eight rows per
# program - 512 programs for 4096 tokens - and no tail block on 8192.  Both int8
# encodings share the tile: 8 is what this backend probes for, 7 keeps the
# kernel available on a build that cannot lower the saturating cast.
#
# The trailing ``ds`` keeps the row kernel off 14336, where the 2-D kernel's
# seven-chunk tile is 4% faster (343 us against 356 us for one call on 4096
# rows); 8192 and 2048 keep it because their rows do fill the wide block.
_ROWS_PLAN = (8, 4096, 2048, (8, 7), 4, 3, (8192, 2048))

# Narrow 256-element rows leave the vector unit mostly idle when one row is
# walked per program; a [4, 256] 2-D tile per program brings (32768, 512) from
# the generic path's time to the 2.1-2.4x row above.  The tile kernel lives in
# the shared module; this backend only selects the plan.
_TILE2D_PLAN = (4, 256, 4, 8)


# Only int8 works on this device, so do not spend a failed fp8 probe on it.
_KERNEL.set_fp8_mode((8, 7))
_KERNEL.set_config_provider(_config)
_KERNEL.set_rows_plan(_ROWS_PLAN)
_KERNEL.set_tile2d_plan(_TILE2D_PLAN)

__all__ = ["silu_and_mul_quant", "silu_and_mul_quant_out"]
