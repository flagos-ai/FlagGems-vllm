# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flaggems_vllm

from . import base


class MThreadsPreNormBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "N, hidden_size"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(m, 3584) for m in (1, 8, 16, 32, 64, 65)]

    def get_input_iter(self, dtype):
        device = flaggems_vllm.device
        for n, h in self.shapes:
            x = torch.randn((n, 4, h), device=device, dtype=dtype)
            fn = torch.randn((24, 4 * h), device=device, dtype=torch.float32) * 0.003
            scale = torch.randn(3, device=device) * 0.1
            bias = torch.randn(24, device=device) * 0.1
            gamma = torch.randn(h, device=device, dtype=dtype)
            yield x, fn, scale, bias, 1e-6, 1e-6, 1e-6, 2.0, 20, 1, gamma, 1e-6


def _separate_pre_norm(*args):
    post, comb, y = flaggems_vllm.mhc_pre(*args[:10])
    return post, comb, flaggems_vllm.mhc_rms_norm(y, args[10], args[11])


@pytest.mark.mhc_pre_with_norm
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("mthreads", "enflame"), reason="MThreads only"
)
def test_mthreads_mhc_pre_with_norm():
    bench = MThreadsPreNormBenchmark(
        op_name="mhc_pre_with_norm",
        torch_op=_separate_pre_norm,
        gems_op=flaggems_vllm.mhc_pre_with_norm,
        dtypes=[torch.bfloat16],
    )
    bench.run()
