# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from benchmark import base
from flaggems_vllm.models import mimo_v2_6 as fgv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="C550 only. Use a fresh private TRITON_CACHE_DIR and TRITON_DISABLE_SWIZZLE=1.",
)


def _generate(shape, dtype, device):
    n = shape[0]
    from types import SimpleNamespace

    dev = torch.device("cuda", torch.cuda.current_device())
    hooks = SimpleNamespace(
        align=fgv.mimo_align_routes,
        aq=fgv.mimo_aq_out,
        merge=fgv.mimo_merge_out,
        sequence=torch.arange,
    )
    values = [
        torch.zeros(shape, device=dev, dtype=torch.int8)
        for shape in [(256, 512, 4096), (256, 4096, 256)]
    ]
    scales = [torch.ones(256, k, 1, device=dev) for k in (512, 4096)]
    yield (
        torch.ones(n, 4096, device=dev, dtype=dtype),
        *values,
        *scales,
        torch.full((n, 8), 0.125, device=dev),
        torch.arange(8, device=dev, dtype=torch.int32).repeat(n, 1),
        fgv.mimo_prepare_w8a8(dev),
        hooks,
    )


def _reference(x, a, b, sa, sb, w, ids, handles, hooks):
    # Reference for the fixed [0..7] routing fixture, one projection per expert.
    def quant(t):
        amax = t.float().abs().amax(-1, keepdim=True)
        scale = torch.where(amax > 0, amax / 127.0, 1.0)
        return (t.float() / scale).round().clamp(-127, 127), scale

    xq, xs = quant(x)
    result = torch.zeros_like(x, dtype=torch.float32)
    for i in range(8):
        gate, up = ((xq @ a[i].float().T) * xs * sa[i].T).bfloat16().chunk(2, -1)
        yq, ys = quant((torch.nn.functional.silu(gate.float()) * up.float()).bfloat16())
        out = ((yq @ b[i].float().T) * ys * sb[i].T).bfloat16()
        result.add_((out.float() * w[:, i : i + 1]).bfloat16().float())
    return result.bfloat16()


class MiMoBenchmark(base.GenericBenchmark):
    def unpack_to_args_kwargs(self, input_tuple):
        # Keep opaque positional arguments that the generic tensor filter drops.
        return list(input_tuple), {}

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1,), (32,), (64,)]


@pytest.mark.mimo_w8a8_forward
def test_mimo_w8a8_forward():
    MiMoBenchmark(
        op_name="mimo_w8a8_forward",
        input_fn=_generate,
        torch_op=_reference,
        gems_op=lambda *a: fgv.mimo_w8a8_forward(*a[:-1], prefill=a[-1]),
        dtypes=[torch.bfloat16],
    ).run()
