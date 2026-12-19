# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Complete allocating native primitive chain and fused BF16 activation."""
import flag_gems
import pytest
import torch

from flaggems_vllm import runtime, situ_and_mul

from . import base, consts


def native_chain(x):
    gate, up = x.float().chunk(2, -1)
    gate = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)
    up = 25.0 * torch.tanh(up / 25.0)
    return (gate * up).to(x.dtype)


def fused(x):
    out = torch.empty((x.shape[0], x.shape[1] // 2), dtype=x.dtype, device=x.device)
    situ_and_mul(out, x, 4.0, 25.0)
    return out


class SiTUBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        rows = (1, 16, 64, 512, 4096)
        if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
            rows = (1, 2, 4, 8, 12, 16, 24, 32, 64, 128, 512, 1024, 4096)
        self.shapes = [(m, width) for m in rows for width in (1536, 8448)]

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield (torch.randn(shape, dtype=dtype, device=self.device),)


@pytest.mark.situ_and_mul
@pytest.mark.skipif(runtime.device.vendor_name != "metax", reason="MetaX SiTU")
def test_situ_and_mul():
    # Register the primitive baseline once, outside all timed calls.
    with flag_gems.use_gems():
        SiTUBenchmark(
            op_name="situ_and_mul",
            torch_op=native_chain,
            gems_op=fused,
            dtypes=[torch.bfloat16],
        ).run()
