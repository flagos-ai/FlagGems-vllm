# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Standard repository benchmark for KDA gate plus chunk-local cumsum."""

from itertools import accumulate
from pathlib import Path

import pytest
import torch

import flaggems_vllm

from . import base


def gems(g, A, bias, cu, indices, host_cu):
    return flaggems_vllm.fused_kda_gate_chunk_cumsum(
        g, A, g_bias=bias, cu_seqlens=cu, chunk_indices=indices, safe_gate=True
    )


class GateCumsumBenchmark(base.Benchmark):
    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))

    def get_input_iter(self, dtype):
        for T, H, D, *lengths in self.shapes:
            torch.manual_seed(42)
            g = torch.randn(1, T, H, D).to(device=self.device, dtype=dtype).contiguous()
            A = (torch.randn(H) * 0.3 - 1).to(self.device)
            bias = (torch.randn(H * D) * 0.2).to(self.device)
            host_cu = [0, *accumulate(lengths)] if lengths else None
            cu = (
                torch.tensor(host_cu, dtype=torch.int32, device=self.device)
                if host_cu is not None
                else None
            )
            pairs = [
                (seq, chunk)
                for seq, length in enumerate(lengths)
                for chunk in range((length + 63) // 64)
            ]
            indices = (
                torch.tensor(pairs, dtype=torch.int32, device=self.device).reshape(
                    -1, 2
                )
                if host_cu is not None
                else None
            )
            yield g, A, bias, cu, indices, host_cu


@pytest.mark.fused_kda_gate_chunk_cumsum
def test_fused_kda_gate_chunk_cumsum():
    if flaggems_vllm.vendor_name == "ascend":
        from vllm_ascend.utils import enable_custom_op

        if not enable_custom_op():
            raise RuntimeError("vLLM-Ascend custom operators are unavailable")
        native = torch.ops._C_ascend.kda_gate_cumsum_vllm

        def baseline(g, A, bias, cu, indices, host_cu):
            return native(
                g,
                64,
                A_log=A,
                dt_bias=bias,
                cu_seqlens=host_cu,
                use_gate_in_kernel=True,
                safe_gate=True,
                lower_bound=-5.0,
                layout="BSND",
            )

    else:
        from vllm.models.glm5next.nvidia.ops.third_party.kda.kernels import (
            fused_kda_gate_chunk_cumsum as native,
        )

        def baseline(g, A, bias, cu, indices, host_cu):
            return native(
                g, A, g_bias=bias, cu_seqlens=cu, chunk_indices=indices, safe_gate=True
            )

    bench = GateCumsumBenchmark(
        op_name="fused_kda_gate_chunk_cumsum",
        torch_op=baseline,
        gems_op=gems,
        dtypes=[torch.bfloat16],
    )
    bench.run()
