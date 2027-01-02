# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Pack BF16 MLA queries with four local heads on MetaX."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.concat_mla_q import _validate_inputs
from flaggems_vllm.ops.concat_mla_q import concat_mla_q as _generic_concat_mla_q

logger = logging.getLogger(__name__)


@triton.jit
def _concat_mla_q_h4(nope, rope, out, ns0, ns1, rs0, rs1, os0, os1):
    # Map one program to one (token, head). Both segments have exact
    # power-of-two widths, so neither copy needs masks or column division.
    row = tl.program_id(0).to(tl.int64)
    token = row // 4
    head = row % 4
    dst = out + token * os0 + head * os1
    left = tl.arange(0, 512)
    right = tl.arange(0, 64)
    tl.store(dst + left, tl.load(nope + token * ns0 + head * ns1 + left))
    tl.store(dst + 512 + right, tl.load(rope + token * rs0 + head * rs1 + right))


def concat_mla_q(
    ql_nope: torch.Tensor, q_pe: torch.Tensor, q_out: torch.Tensor
) -> None:
    """Keep the generic contract for broadcast, other sizes and strided features."""
    logger.debug("GEMS_METAX CONCAT_MLA_Q")
    if (
        ql_nope.dtype != torch.bfloat16
        or ql_nope.shape[1:] != (4, 512)
        or q_pe.shape[1:] != (4, 64)
        or q_out.ndim != 3
        or any(t.stride(2) != 1 for t in (ql_nope, q_pe, q_out))
    ):
        return _generic_concat_mla_q(ql_nope, q_pe, q_out)

    _validate_inputs(ql_nope, q_pe, q_out)
    if not q_out.numel():
        return
    # The two-warp launch is fixed for this MetaX copy geometry. No
    # autotuning or scratch allocation on the graph capture path.
    with torch.cuda.device(ql_nope.device):
        _concat_mla_q_h4[(ql_nope.shape[0] * 4,)](
            ql_nope,
            q_pe,
            q_out,
            *ql_nope.stride()[:2],
            *q_pe.stride()[:2],
            *q_out.stride()[:2],
            num_warps=2,
        )


__all__ = ["concat_mla_q"]
