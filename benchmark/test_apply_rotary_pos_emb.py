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

"""Compare in-place RoPE to a local native kernel or a collected NV baseline."""

import math
import statistics
import time

import pytest
import torch

import flaggems_vllm
from baseline import apply_rotary_pos_emb as rope

from . import base, consts
from .conftest import Config, update_result
from .utils import TIMED_CALLS, WARMUP_CALLS, event_samples


class RopeBenchmark(base.Benchmark):
    DEFAULT_SHAPE_FILES = str(rope.SHAPE_FILE)
    DEFAULT_SHAPE_DESC = "seq_len"
    is_neox = True

    def __init__(self):
        super().__init__(
            rope.OP_NAME,
            rope.native(flaggems_vllm.vendor_name, is_neox=self.is_neox),
            dtypes=rope.dtypes_for({"is_neox": self.is_neox}),
            gems_op=flaggems_vllm.apply_rotary_pos_emb,
            is_inplace=True,
        )
        # Both the native and Gems kernels promote rotary pairs to float.
        self.scaling_dtype = torch.float32
        self._native = self.torch_op
        if self.torch_op is None:
            print(f"RoPE native baseline unavailable: {rope.NATIVE_UNAVAILABLE_REASON}")
        else:
            print(f"RoPE live baseline (Torch Latency column): {self.torch_op}")

    def init_user_config(self):
        super().init_user_config()
        if self.mode == consts.BenchMode.CUDAGRAPH:
            pytest.skip("RoPE needs a fresh Q/K reset outside every measured call")

    def get_input_iter(self, dtype):
        # A vendor rejection of one dtype must not disable later dtypes.
        self.torch_op = self._native
        for (n,) in self.shapes:
            binding = {"length": n, "is_neox": self.is_neox}
            args, _ = rope.build_inputs(binding, dtype, self.device)
            yield args

    def record_shapes(self, positions, q, k, head_size, cache, is_neox):
        # The first tensor is the collector key. Positions alone are ambiguous.
        return super().record_shapes(q, k, positions, head_size, cache, is_neox)

    def get_baseline_scaling_factor(self, record, dtype):
        if self.mode != consts.BenchMode.KERNEL:
            raise ValueError("The collected RoPE baseline requires --mode kernel")
        factor = super().get_baseline_scaling_factor(record, dtype)
        if flaggems_vllm.vendor_name != "nvidia" and (
            factor is None or not math.isfinite(factor) or factor <= 0
        ):
            raise ValueError(
                "RoPE comparison requires a valid NVIDIA bottleneck scaling factor"
            )
        return factor

    def record_result(self, data):
        update_result(self.op_name, data, merge_by_dtype=True)

    def get_latency(self, op, positions, q, k, head_size, cache, is_neox):
        # Prepare metadata-only views before either timer starts.
        if op is self.gems_op:
            cos, sin = cache.chunk(2, dim=-1)
            args = (q, k, cos, sin, positions, not is_neox, True)
        elif flaggems_vllm.vendor_name == "ascend":
            # The NPU op takes contiguous [tokens, hidden] inputs.
            tokens = positions.numel()
            args = (
                positions.view(-1),
                q.view(tokens, -1),
                k.view(tokens, -1),
                head_size,
                cache,
                is_neox,
            )
        else:
            args = (positions, q, k, head_size, cache, is_neox)

        # Restore the original views, never replace them with contiguous clones.
        saved_q, saved_k = q.clone(), k.clone()

        def reset():
            q.copy_(saved_q)
            k.copy_(saved_k)

        device = base.torch_device_fn
        if self.mode == consts.BenchMode.KERNEL:
            return statistics.mean(event_samples(lambda: op(*args), device, reset))

        # Keep live operator/wrapper measurements separate from kernel timing.
        samples = []
        try:
            for i in range(WARMUP_CALLS + TIMED_CALLS):
                reset()
                device.synchronize()
                start = time.perf_counter()
                op(*args)
                if self.mode == consts.BenchMode.OPERATOR:
                    device.synchronize()
                elapsed = time.perf_counter() - start
                if i >= WARMUP_CALLS:
                    samples.append(elapsed * 1000)
        finally:
            reset()
            device.synchronize()
        return statistics.mean(samples)


class InterleavedViewsBenchmark(RopeBenchmark):
    DEFAULT_SHAPE_DESC = "tokens"
    is_neox = False

    def set_dtypes(self, user_desired_dtypes):
        # A mixed --dtypes filter can also include the NeoX-only dtypes.
        super().set_dtypes([torch.bfloat16])

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(n,) for n in rope.VIEW_TOKENS]


@pytest.mark.apply_rotary_pos_emb
def test_apply_rotary_pos_emb():
    RopeBenchmark().run()


@pytest.mark.apply_rotary_pos_emb
def test_apply_rotary_pos_emb_interleaved_views():
    if Config.user_desired_dtypes and torch.bfloat16 not in Config.user_desired_dtypes:
        pytest.skip("The interleaved projection views use BF16 only")
    InterleavedViewsBenchmark().run()
