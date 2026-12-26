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

import pytest
import torch

import flaggems_vllm

from . import base, consts

vendor_name = flaggems_vllm.vendor_name


class SelectiveScanBenchmark(base.Benchmark):
    def __init__(self, op_name, torch_op, dtypes):
        super().__init__(op_name, torch_op, dtypes)
        self.gems_op = None

    def set_shapes(self, shape_file_path=None):
        # (batch, dim, dstate, seqlen)
        self.shapes = [
            (1, 1024, 16, 128),
            (1, 2048, 16, 512),
            (1, 4096, 16, 1024),
            (4, 2048, 16, 1024),
            (8, 2048, 16, 2048),
        ]

    def get_input_iter(self, dtype):
        device = self.device
        for batch, dim, dstate, seqlen in self.shapes:
            u = torch.randn(batch, dim, seqlen, dtype=dtype, device=device)
            delta = torch.randn(batch, dim, seqlen, dtype=dtype, device=device) * 0.05
            A = -torch.rand(dim, dstate, dtype=torch.float32, device=device) * 0.5
            B = torch.randn(batch, 1, dstate, seqlen, dtype=dtype, device=device)
            C = torch.randn(batch, 1, dstate, seqlen, dtype=dtype, device=device)
            D = torch.randn(dim, dtype=torch.float32, device=device)
            z = torch.randn(batch, dim, seqlen, dtype=dtype, device=device)
            delta_bias = torch.randn(dim, dtype=torch.float32, device=device) * 0.05
            ssm_states = torch.zeros(
                batch, dim, dstate, dtype=torch.float32, device=device
            )
            yield (
                u,
                delta,
                A,
                B,
                C,
                D,
                z,
                delta_bias,
                True,  # delta_softplus
                None,  # query_start_loc
                None,  # cache_indices
                None,  # has_initial_state
                ssm_states,
                0,  # null_block_id
                1024,  # block_size
                None,  # block_idx_first_scheduled_token
                None,  # block_idx_last_scheduled_token
                None,  # initial_state_idx
                None,  # cu_chunk_seqlen
                None,  # last_chunk_indices
            )

    def set_gems(self, gems_op):
        self.gems_op = gems_op


def _has_vllm_selective_scan() -> bool:
    try:
        return torch._C._dispatch_has_kernel_for_dispatch_key(
            "_C::selective_scan_fwd", "CUDA"
        )
    except Exception:
        return False


@pytest.mark.selective_scan_fwd
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for selective_scan_fwd"
)
@pytest.mark.skipif(
    not _has_vllm_selective_scan(),
    reason="vLLM native selective_scan_fwd CUDA kernel is unavailable",
)
def test_selective_scan_fwd_perf():
    vllm_ops = pytest.importorskip("vllm._custom_ops")
    bench = SelectiveScanBenchmark(
        op_name="selective_scan_fwd",
        torch_op=vllm_ops.selective_scan_fwd,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flaggems_vllm.selective_scan_fwd)
    bench.run()
