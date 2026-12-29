# SPDX-License-Identifier: Apache-2.0
"""NVIDIA vLLM uses FP32 dots for the gated products. Launch pytest with
TRITON_F32_DEFAULT=ieee to compare both legs at full FP32 precision.
"""

import functools
import importlib.util
import inspect
import math
from pathlib import Path

import pytest
import torch

import flaggems_vllm as gems
from benchmark.base import Benchmark
from benchmark.conftest import Config, update_result
from tests.test_FLA.test_chunk_kda_scaled_dot_kkt_fwd import reference

spec = importlib.util.spec_from_file_location(
    "kda_kkt_workload",
    Path(__file__).resolve().parents[2] / "baseline/chunk_kda_scaled_dot_kkt_fwd.py",
)
workload = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workload)

# Only these measured bindings use the bounded native search. Custom and
# comprehensive-only shapes retain the provider's original configuration list.
_NATIVE_PROFILE_SHAPES = {
    (1, 65, 4, 128, 64),
    (1, 513, 4, 128, 64, 17, 0, 64, 432),
}


def _adapt_native_op(op):
    """Adapt the resolved native vLLM op to the workload's calling convention.

    The new-stack vLLM wrapper derives chunk indices from ``cu_seqlens``
    internally and dropped the explicit ``chunk_indices`` parameter that the
    flaggems op still accepts (the workload passes it for varlen shapes).
    Keep only kwargs the native signature still declares so the baseline leg
    stays measurable; on stacks that still accept them nothing is dropped.
    """
    native_params = set(inspect.signature(op).parameters)

    @functools.wraps(op)
    def wrapper(*args, **kwargs):
        dropped = [name for name in kwargs if name not in native_params]
        if dropped:
            print(
                f"[native-adapt] {workload.OP_NAME}: dropping kwargs {dropped} "
                "absent from the native signature"
            )
            kwargs = {
                name: value for name, value in kwargs.items() if name in native_params
            }
        return op(*args, **kwargs)

    return wrapper


_QUALIFY_NATIVE = ("ascend", "hygon", "metax", "mthreads", "thead")


def _native_slot(*args, **kwargs):
    raise RuntimeError("native slot must be resolved by get_latency")


def _check_call(op, args, kwargs, expected):
    # Isolate the probe so a rejected provider cannot corrupt the timed inputs.
    probe = tuple(x.clone() for x in args)
    options = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in kwargs.items()
    }
    actual = op(*probe, **options)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    left, right = actual
    if left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr():
        raise AssertionError("KKT outputs must be independent")
    torch.testing.assert_close(probe, args, rtol=0, atol=0)
    for key, value in kwargs.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(options[key], value, rtol=0, atol=0)
    return actual


class ChunkKDAScaledDotKKTFwdBenchmark(Benchmark):
    DEFAULT_SHAPE_FILES = str(Path(__file__).resolve().parents[1] / "core_shapes.yaml")
    DEFAULT_DTYPES = workload.DTYPES
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    DEFAULT_SHAPES = [
        (
            binding["B"],
            binding["T"],
            binding["H"],
            binding["K"],
            binding["BT"],
            *(binding["lengths"] or []),
        )
        for binding in workload.grid()
    ]
    DEFAULT_SHAPE_DESC = "B, T, H, K, BT, seq_lens... (omitted for fixed length)"

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)
        if any(len(shape) < 5 for shape in self.shapes):
            self.shapes = self.DEFAULT_SHAPES
            self.shape_desc = self.DEFAULT_SHAPE_DESC

    def set_more_shapes(self):
        return self.DEFAULT_SHAPES

    def run(self):
        gems_only = Config.user_desired_metrics == ["latency"]
        self.native_op = None
        self.native_reason = (
            "native timing disabled by --metrics" if gems_only else None
        )
        if not gems_only and not Config.query:
            try:
                native_op = workload.native(gems.vendor_name)
                if gems.vendor_name == "enflame":
                    native_op = _adapt_native_op(native_op)
                self.native_op = native_op
                self.native_reason = workload.NATIVE_UNAVAILABLE_REASON
                if self.native_op is self.gems_op:
                    self.native_op = None
                    self.native_reason = "native resolves to the Gems candidate"
            except Exception as error:
                self.native_reason = f"native resolution: {error!r}"
        with pytest.MonkeyPatch.context() as config:
            if gems_only:
                config.setattr(Config, "base_data", None)
            super().run()

    def get_input_iter(self, dtype):
        misses = []
        for b, t, h, k, bt, *lengths in self.shapes:
            binding = dict(B=b, T=t, H=h, K=k, BT=bt, lengths=lengths or None)
            args, kwargs = workload.build_inputs(binding, dtype, self.device)
            if gems.vendor_name in _QUALIFY_NATIVE:
                self.row_reference = tuple(
                    x.float().to(args[0].device)
                    for x in reference(*args, kwargs["scale"], bt, lengths or None)
                )
                self.row_gems = _check_call(
                    self.gems_op, args, kwargs, self.row_reference
                )
            elif gems.vendor_name == "nvidia":
                # Qualify both implementations against the same CPU FP64 oracle.
                # Candidate failures must propagate even when both baselines miss.
                self.row_reference = tuple(
                    x.to(device=args[0].device, dtype=kwargs["output_dtype"])
                    for x in reference(*args, kwargs["scale"], bt, lengths or None)
                )
                actual = self.gems_op(*args, **kwargs)
                torch.testing.assert_close(
                    actual, self.row_reference, rtol=2e-5, atol=2e-5
                )
            self.row_native_reason = self.native_reason
            yield (*args, kwargs)
            if self.row_native_reason:
                misses.append(
                    dict(
                        shape=self.record_shapes(*args, **kwargs),
                        reason=self.row_native_reason,
                    )
                )
        if misses:
            update_result(
                self.op_name,
                dict(
                    dtype=str(dtype),
                    native_baseline_skip_reason="; ".join(
                        dict.fromkeys(row["reason"] for row in misses)
                    ),
                    native_baseline_misses=misses,
                ),
            )

    def get_latency(self, op, *args, **kwargs):
        if op is not self.torch_op:
            return super().get_latency(op, *args, **kwargs)
        if self.native_op is None:
            return None

        expected = (
            self.row_reference
            if gems.vendor_name == "nvidia" or gems.vendor_name in _QUALIFY_NATIVE
            else self.gems_op(*args, **kwargs)
        )
        try:
            if gems.vendor_name in _QUALIFY_NATIVE:
                actual = _check_call(self.native_op, args, kwargs, expected)
                torch.testing.assert_close(actual, self.row_gems, rtol=2e-5, atol=2e-5)
            else:
                actual = self.native_op(*args, **kwargs)
                for got, want in zip(actual, expected, strict=True):
                    torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-5)
            latency = super().get_latency(self.native_op, *args, **kwargs)
            if not math.isfinite(latency) or latency <= 0:
                raise ValueError(f"invalid native latency: {latency}")
        except Exception as error:
            self.row_native_reason = f"native validation or timing: {error!r}"
            return None
        return latency


@pytest.mark.chunk_kda_scaled_dot_kkt_fwd
def test_chunk_kda_scaled_dot_kkt_fwd_perf():
    # enflame-only gate (2026-11-20 decision): the vLLM import chain
    # (vllm.config -> transformers.audio_utils -> torchaudio) can raise OSError
    # from a broken torchaudio/torch c10 ABI pairing in addition to ImportError,
    # neither of which is an op defect. Degrade to latency-only metrics
    # (torch_op=None) instead of failing the whole benchmark run. When the
    # native op does resolve, adapt its signature (see _adapt_native_op).
    if gems.vendor_name == "enflame":
        try:
            torch_op = workload.native(gems.vendor_name)
        except (ImportError, OSError) as exc:
            workload.NATIVE_UNAVAILABLE_REASON = repr(exc)
            torch_op = None
        if torch_op is not None:
            torch_op = _adapt_native_op(torch_op)
    elif gems.vendor_name == "nvidia" or gems.vendor_name in _QUALIFY_NATIVE:
        # get_latency qualifies native per row and keeps Gems timing on a miss.
        torch_op = _native_slot
    else:
        torch_op = workload.native(gems.vendor_name)
    bench = ChunkKDAScaledDotKKTFwdBenchmark(
        op_name=workload.OP_NAME,
        torch_op=torch_op,
    )
    bench.set_gems(gems.chunk_kda_scaled_dot_kkt_fwd)
    bench.run()
