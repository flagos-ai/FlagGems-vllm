# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

from typing import Tuple

import torch

from flaggems_vllm import runtime


def silu_and_mul_dynamic_int8_quant(
    gate_up: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply SwiGLU and symmetric per-token INT8 quantization on MetaX.

    ``gate_up`` is contiguous BF16 with shape ``[tokens, 2 * width]`` and the
    gate projection in the first half. The outputs are INT8 codes of shape
    ``[tokens, width]`` and FP32 scales of shape ``[tokens, 1]``. Each scale
    is the maximum absolute BF16 activation divided by 127. An all-zero
    activation row has zero codes and scale. This inference op is defined
    for finite activations and widths from 1 through 4096. Nonzero
    activations saturate to their signed endpoint when the FP32
    inverse scale overflows. The Triton target must be MACA.
    """
    if runtime.device.vendor_name != "metax":
        raise NotImplementedError("SwiGLU dynamic INT8 quantization requires MetaX")
    from flaggems_vllm.runtime.backend._metax.ops.silu_and_mul_dynamic_int8_quant import (
        silu_and_mul_dynamic_int8_quant as metax_silu_and_mul_dynamic_int8_quant,
    )

    return metax_silu_and_mul_dynamic_int8_quant(gate_up)
