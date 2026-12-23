# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import logging
from typing import Tuple

import torch

from flaggems_vllm import runtime

logger = logging.getLogger(__name__)


def scaled_int8_quant_dynamic_bf16(
    input: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize finite BF16 rows with MetaX native-style reciprocal rounding.

    The input is a strided BF16 matrix with 1 to 16384 columns. Returns
    contiguous INT8 codes of the same shape and FP32 scales of shape
    [rows, 1]. Each row uses the MACA approximate reciprocal to compute
    its symmetric scale and round to nearest, ties to even. The codes
    lie in [-127, 127]. Zero lanes remain zero, including on rows whose
    inverse scale overflows. A zero row has zero scale. FP32 scales may
    differ from correctly rounded division by the reciprocal approximation.

    Callers must ensure all input values are finite. The operator does
    not scan for NaN or infinity to avoid synchronizing the device.
    Results for non-finite inputs are undefined.

    This opt-in operator requires the Triton MACA target.
    """
    logger.debug("GEMS SCALED_INT8_QUANT_DYNAMIC_BF16")
    if runtime.device.vendor_name != "metax":
        raise NotImplementedError("BF16 native-style INT8 quantization requires MetaX")
    from flaggems_vllm.runtime.backend._metax.ops.scaled_int8_quant_dynamic_bf16 import (
        scaled_int8_quant_dynamic_bf16 as metax_quantize,
    )

    return metax_quantize(input)
