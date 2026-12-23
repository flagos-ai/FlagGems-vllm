# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_vllm
from baseline.minimax_qknorm_rope_cache import native, separate_inputs


def ascend_native():
    """The installed vLLM-Ascend separate-cache API, if available."""
    try:
        from vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache import (
            minimax_qknorm_rope_cache,
        )
    except (ImportError, OSError, AttributeError):
        return None
    return minimax_qknorm_rope_cache


class MiniMaxWorkload:
    def set_shapes(self, shape_file_path=None):
        from .conftest import Config
        from .consts import BenchLevel

        tokens = (
            (16, 128, 256)
            if Config.bench_level == BenchLevel.CORE
            else (1, 4, 8, 16, 32, 64, 128, 192, 256, 512)
        )
        self.shapes = [(t, q, 16) for q in (8, 16) for t in tokens]
        self.shape_desc = "tokens, query heads, block size"

    def get_input_iter(self, dtype):
        for tokens, heads, block in self.shapes:
            yield (
                separate_inputs(
                    {"tokens": tokens, "heads": heads, "block_size": block},
                    dtype,
                    self.device,
                ),
            )

    def get_latency(self, op, **kwargs):
        if flaggems_vllm.vendor_name != "nvidia":
            return super().get_latency(op, **kwargs)

        packed = kwargs["packed"]
        working = torch.empty_like(packed)
        tokens, heads = packed.shape[0], kwargs["num_q_heads"]
        blocks, block_size = kwargs["key_cache"].shape[:2]
        if op is self.torch_op:
            native_cache = torch.empty(
                (blocks, 1, block_size, 256),
                dtype=packed.dtype,
                device=packed.device,
            )
            q_out = torch.empty(
                (tokens, heads * 128), dtype=packed.dtype, device=packed.device
            )
            iq_out = torch.empty(
                (tokens, 128), dtype=packed.dtype, device=packed.device
            )

            def call():
                op(
                    working,
                    kwargs["q_weight"],
                    kwargs["k_weight"],
                    kwargs["cos_sin_cache"],
                    kwargs["positions"],
                    heads,
                    1,
                    64,
                    kwargs["eps"],
                    kwargs["index_q_weight"],
                    kwargs["index_k_weight"],
                    1,
                    kwargs["slot_mapping"],
                    kwargs["index_slot_mapping"],
                    native_cache,
                    kwargs["index_cache"],
                    block_size,
                    q_out,
                    iq_out,
                    "auto",
                )

        else:
            kwargs["packed"] = working

            def call():
                op(**kwargs)

        # vLLM changes packed K/index-K in place. Reset the same amount of
        # input for both CUDA timings so each call sees the original data.
        def reset_and_call():
            working.copy_(packed)
            call()

        return super().get_latency(reset_and_call)


@pytest.mark.minimax_qknorm_rope_cache
@torch.inference_mode()
def test_perf_minimax_qknorm_rope_cache():
    from . import base
    from .conftest import Config
    from .consts import BenchMode

    class MiniMaxBenchmark(MiniMaxWorkload, base.Benchmark):
        pass

    vendor = flaggems_vllm.vendor_name
    reference = None
    if vendor == "nvidia" and torch.cuda.is_available():
        if not Config.query:
            base.import_vllm_benchmark_baseline("vllm._custom_ops")
            if not hasattr(torch.ops._C, "fused_minimax_m3_qknorm_rope_kv_insert"):
                pytest.skip("vLLM was built without the MiniMax M3 CUDA operator")
            reference = native()
            if reference is None:
                pytest.skip("NVIDIA vLLM native API unavailable")
            print("Both CUDA timings include one packed-input reset.")
    elif vendor == "ascend":
        if not torch.npu.get_device_name().startswith("Ascend910B"):
            pytest.skip("Ascend 910B benchmark")
        if not Config.query:
            reference = ascend_native()
            if reference is None:
                print(
                    "Installed vLLM-Ascend MiniMax unavailable; candidate-only timing."
                )
    elif vendor != "enflame":
        pytest.skip("MiniMax requires NVIDIA CUDA or Ascend 910B")
    if not Config.query and Config.mode != BenchMode.KERNEL:
        pytest.skip("MiniMax performance benchmark uses kernel timing")
    MiniMaxBenchmark(
        op_name="minimax_qknorm_rope_cache",
        torch_op=reference,
        gems_op=flaggems_vllm.minimax_qknorm_rope_cache,
        dtypes=[torch.bfloat16],
        is_inplace=True,
    ).run()
