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

"""Per-token signed INT8 activation quantization with FP32 scales."""
import logging

import torch
import triton
import triton.language as tl
from triton.language.extra.evas import libdevice

from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _quantize_rows(inp, quantized, scales, width: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    valid = columns < width
    value = tl.load(inp + row * width + columns, valid, other=0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(value), 0), 1e-10)
    scale = libdevice.div_rn(amax, 127.0)
    rounded = libdevice.rint(libdevice.div_rn(value, scale))
    rounded = tl.minimum(tl.maximum(rounded, -128.0), 127.0)
    tl.store(quantized + row * width + columns, rounded.to(tl.int8), valid)
    tl.store(scales + row, scale)


def quantize_int8(inp):
    logger.debug("GEMS_EVAS QUANTIZE_INT8")
    if inp.ndim != 2 or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("INT8 activation quantization expects a 2D real input")
    if not inp.shape[1]:
        raise ValueError(
            "INT8 activation quantization requires a nonempty feature axis"
        )
    inp = inp.contiguous()
    quantized = torch.empty(inp.shape, dtype=torch.int8, device=inp.device)
    scales = torch.empty((inp.shape[0], 1), dtype=torch.float32, device=inp.device)
    if inp.shape[0]:
        _quantize_rows[(inp.shape[0],)](
            inp,
            quantized,
            scales,
            inp.shape[1],
            BLOCK=triton.next_power_of_2(inp.shape[1]),
            num_warps=1,
            enable_fp_fusion=False,
        )
    return quantized, scales
