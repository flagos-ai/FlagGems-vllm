# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Measure public MThreads MegaMHC against vLLM's MUSA provider."""

import os
import statistics

import pytest
import torch

import flaggems_vllm
from tests.test_megamhc import (
    CORE_TOKENS,
    EAGER_TOKENS,
    GRAPH_TOKENS,
    capture_graph,
    library_variable,
    make_inputs,
    musa_device,
    native_operator,
    run_candidate,
    run_native,
)

from .base import Benchmark
from .conftest import Config
from .consts import BenchLevel, BenchMode


class MegaMHCBenchmark(Benchmark):
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    DEFAULT_DTYPES = [torch.bfloat16]
    DEFAULT_SHAPE_DESC = "T, execution mode"

    def set_shapes(self, shape_file_path=None):
        tokens = (
            (*GRAPH_TOKENS, *EAGER_TOKENS)
            if Config.bench_level is BenchLevel.COMPREHENSIVE
            else CORE_TOKENS
        )
        self.shapes = [
            (token_count, "graph" if token_count in GRAPH_TOKENS else "eager")
            for token_count in tokens
        ]

    def record_shapes(self, inputs, **kwargs):
        tokens = inputs[0].shape[0]
        return (tokens, "graph" if tokens in GRAPH_TOKENS else "eager")

    def get_input_iter(self, dtype):
        device = musa_device()
        stream = torch.musa.Stream(device=device)
        with torch.musa.stream(stream):
            for tokens, _ in self.shapes:
                variable = library_variable(tokens)
                if variable is not None and not os.getenv(variable):
                    continue
                inputs = make_inputs(tokens, device)
                context = flaggems_vllm.create_mega_mhc_context(*inputs)
                yield inputs, {"context": context}
                stream.synchronize()

    def get_latency(self, op, inputs, **kwargs):
        if inputs[0].shape[0] not in GRAPH_TOKENS:
            return super().get_latency(op, inputs, **kwargs)
        stream = torch.musa.current_stream(inputs[0].device)
        calls_per_graph = 16
        graph, outputs = capture_graph(
            lambda: op(inputs, **kwargs), stream, calls=calls_per_graph
        )
        for _ in range(3):
            graph.replay()
        start = torch.musa.Event(enable_timing=True)
        stop = torch.musa.Event(enable_timing=True)
        times = []
        for _ in range(max(1, Config.repetition)):
            start.record(stream)
            graph.replay()
            stop.record(stream)
            stop.synchronize()
            times.append(start.elapsed_time(stop) / calls_per_graph)
        del outputs
        return statistics.median(times)


@pytest.mark.megamhc
def test_megamhc():
    musa_device()
    if Config.mode is not BenchMode.KERNEL:
        pytest.skip("MegaMHC uses fixed Graph/eager buckets in --mode kernel")
    native = native_operator()

    def baseline(inputs, context):
        return run_native(native, inputs)

    MegaMHCBenchmark(
        op_name="megamhc",
        torch_op=baseline,
        gems_op=run_candidate,
    ).run()
