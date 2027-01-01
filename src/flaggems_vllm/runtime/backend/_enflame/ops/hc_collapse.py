# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Enflame (GCU) implementation of BF16 weighted hyperconnection collapse."""

import logging

import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.hc_collapse import validate_inputs
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

# GCU launcher limit on grid.x.
_GRID_X_MAX = 65535


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("hc_collapse"),
    key=["SPEC"],
    strategy=str,
    warmup=5,
    rep=20,
    use_cuda_graph=False,
)
@triton.jit
def _hc_collapse_kernel(X, P, Y, SPEC: tl.constexpr, BLOCK_H: tl.constexpr):
    T: tl.constexpr = SPEC[0]
    HC: tl.constexpr = SPEC[1]
    H: tl.constexpr = SPEC[2]
    ST: tl.constexpr = SPEC[3]
    SC: tl.constexpr = SPEC[4]
    SH: tl.constexpr = SPEC[5]
    PT: tl.constexpr = SPEC[6]
    PC: tl.constexpr = SPEC[7]
    TILES: tl.constexpr = triton.cdiv(H, BLOCK_H)
    JOBS: tl.constexpr = T * TILES
    cols = tl.arange(0, BLOCK_H)
    for job in tl.range(tl.program_id(0), JOBS, tl.num_programs(0)):
        row = job // TILES
        col = (job % TILES) * BLOCK_H + cols
        valid = col < H
        acc = tl.full((BLOCK_H,), 0, tl.float32)
        for channel in tl.static_range(HC):
            weight = tl.load(P + row * PT + channel * PC)
            offsets = row * ST + channel * SC + col * SH
            values = tl.load(X + offsets, valid, other=0).to(tl.float32)
            acc += weight * values
        tl.store(Y + row * H + col, acc.to(Y.dtype.element_ty), valid)


def hc_collapse(x, pre_mix):
    logger.debug("GEMS_ENFLAME HC_COLLAPSE")
    validate_inputs(x, pre_mix)
    if x.device.type != "gcu":
        raise NotImplementedError("hc_collapse requires an Enflame GCU device")
    t, hc, h = x.shape
    if not t or not h:
        return x.new_empty((t, h))
    if not hc:
        return x.new_zeros((t, h))
    out = x.new_empty((t, h))
    spec = (t, hc, h, *x.stride(), *pre_mix.stride())
    with runtime.torch_device_fn.device(x.device):
        _hc_collapse_kernel[
            lambda meta: (min(t * triton.cdiv(h, meta["BLOCK_H"]), _GRID_X_MAX),)
        ](
            x,
            pre_mix,
            out,
            spec,
            enable_fp_fusion=False,
        )
    return out


__all__ = ["hc_collapse"]
