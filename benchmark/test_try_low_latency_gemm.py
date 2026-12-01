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

"""Kernel benchmark of try_low_latency_gemm against vLLM's native function."""

import math

import pytest
import torch

import flaggems_vllm
from baseline import try_low_latency_gemm as workloads

from . import base, conftest, consts

# The output is BF16 rounded from an FP32 accumulation whose order differs from
# the reference; allow one BF16 unit in the last place (tests use the same).
TOLERANCE = dict(rtol=2**-7, atol=0.05)


def _check_full_output(output, x, weight):
    assert isinstance(output, torch.Tensor), "the operator did not apply"
    assert output.shape == (x.shape[0], weight.shape[0]), "output shape mismatch"
    assert output.dtype == torch.bfloat16, "output dtype mismatch"
    assert output.device == x.device, "output device mismatch"
    output_storage = output.untyped_storage().data_ptr()
    assert output_storage not in (
        x.untyped_storage().data_ptr(),
        weight.untyped_storage().data_ptr(),
    ), "output must have storage independent of both inputs"
    torch.testing.assert_close(
        output.float(), x.float() @ weight.float().t(), **TOLERANCE
    )


def _native_slot(*args, **kwargs):
    raise RuntimeError("native slot must be handled by get_latency")


class TryLowLatencyGemmBenchmark(base.Benchmark):
    """Time FlagGems-vllm and vLLM on the same (N, K, M) bindings.

    The operator applies where vLLM 0.32.0 applies on this GPU, and nowhere
    else. A binding that neither takes is skipped and the result records why.
    Where vLLM returns None and the operator applies, the native latency stays
    empty and the result records why.

    The baseline is the call vLLM's model code makes, a quant method that
    holds the plan it was built with. vLLM's public ``try_low_latency_gemm``
    looks the table up and rebuilds its plan on every call; its own docstring
    says production does not use that path. It decides which bindings apply,
    and it is the fallback for the timing where the model code has no call.
    """

    DEFAULT_SHAPE_DESC = "N, K, M"

    def init_user_config(self):
        super().init_user_config()
        if "latency_base" not in self.to_bench_metrics:
            self.native_op = None
            self.native_reason = "native timing disabled by --metrics"
            return

        try:
            self.native_op = workloads.native()
        except Exception as exc:
            self.native_op = None
            self.native_reason = f"native resolution: {type(exc).__name__}: {exc}"
            return
        self.native_reason = workloads.NATIVE_UNAVAILABLE_REASON
        if self.native_op is self.gems_op:
            self.native_op = None
            self.native_reason = "resolved native aliases the candidate callable"

    def set_more_shapes(self):
        # Every projection of the three vLLM tables, with every token count
        # from 1 to 16. The operator answers only where the table of this GPU
        # registers the binding.
        return [(n, k, m) for n, k in workloads.ALL_PROJECTIONS for m in range(1, 17)]

    def record_shapes(self, *args, **kwargs):
        return self._shape

    def get_input_iter(self, dtype):
        native = self.native_op
        misses = []
        for n, k, m in self.shapes:
            self._shape = [n, k, m]
            # None while vLLM is expected to answer; set below when it does not.
            self._native_reason = self.native_reason
            x = torch.randn((m, k), dtype=dtype, device=self.device)
            weight = torch.randn((n, k), dtype=dtype, device=self.device)
            if native is not None:
                try:
                    if native(x, weight) is None:
                        self._native_reason = (
                            f"vLLM returns None for (N, K, M) = ({n}, {k}, {m}) "
                            "on this device"
                        )
                except Exception as exc:
                    self._native_reason = (
                        f"native qualification: {type(exc).__name__}: {exc}"
                    )
            output = self.gems_op(x, weight)
            if output is None:
                # The operator applies where vLLM 0.32.0 applies and nowhere else.
                if not self._native_reason:
                    raise AssertionError(
                        f"FlagGems-vllm returns None for (N, K, M) = ({n}, {k}, {m}) "
                        "where vLLM applies"
                    )
                misses.append(
                    {
                        "shape": [n, k, m],
                        "reason": (
                            f"neither vLLM nor FlagGems-vllm applies to "
                            f"(N, K, M) = ({n}, {k}, {m}) on this device"
                        ),
                    }
                )
                continue
            # Candidate failures remain hard failures.
            _check_full_output(output, x, weight)
            # The time to beat is the call the model code of vLLM makes.
            self._baseline = native
            if native is not None and not self._native_reason:
                model_path = workloads.model_path(n, k)
                if model_path is not None and model_path(x, weight) is not None:
                    self._baseline = model_path
            yield x, weight, {}
            if self._native_reason:
                misses.append({"shape": [n, k, m], "reason": self._native_reason})
        if misses:
            conftest.update_result(
                self.op_name,
                {
                    "dtype": str(dtype),
                    "native_baseline_skip_reason": "; ".join(
                        dict.fromkeys(row["reason"] for row in misses)
                    ),
                    "native_baseline_misses": misses,
                },
            )

    def get_latency(self, op, *args, **kwargs):
        candidate = op is not self.torch_op
        if not candidate:
            if self._native_reason:
                return None
            op = self._baseline
        try:
            latency = super().get_latency(op, *args, **kwargs)
            if not math.isfinite(latency) or latency <= 0:
                raise ValueError(f"invalid latency: {latency!r}")
        except Exception as exc:
            if candidate:
                raise
            # Base.run fails the whole iterator on an exception; an invalid
            # native row must instead stay empty while later cases continue.
            self._native_reason = f"native timing invalid: {type(exc).__name__}: {exc}"
            return None
        return latency


@pytest.mark.try_low_latency_gemm
def test_try_low_latency_gemm():
    # kernel mode times the GPU work alone. operator mode also counts the time
    # to launch, which matters for these few-microsecond kernels. CUDA graphs
    # are not taken: the repository does not collect performance data with them.
    if conftest.Config.mode not in (consts.BenchMode.KERNEL, consts.BenchMode.OPERATOR):
        raise ValueError(
            "try_low_latency_gemm benchmark takes --mode kernel or operator"
        )
    bench = TryLowLatencyGemmBenchmark(
        op_name=workloads.OP_NAME,
        torch_op=_native_slot,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=workloads.DTYPES,
    )
    bench.run()
