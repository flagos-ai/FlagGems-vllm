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

"""Non-graph benchmark for the batch-invariant matmul.

Baseline policy (vendor-native first, never torch):

- NVIDIA: vLLM's ``matmul_batch_invariant``
  (``vllm.model_executor.determinism.batch_invariant``).
- Ascend: Huawei's vendor adaptation of the same op, a Triton kernel shipped
  with vllm-ascend (``vllm_ascend.ops.triton.batch_invariant.matmul``). Only
  the shapes it supports (2D/3D pairings and equal-leading-dim 4D x 4D) are
  benchmarked; broadcast and 5D combinations are excluded.
- Every other platform: no vendor-native implementation exists, so the
  baseline is ``None`` and performance is compared against chip-scaled H800
  records from ``--base-data``. vLLM main-repo code is never used as a
  baseline off NVIDIA, even when it imports successfully.

The baseline is resolved once in ``_native_reference()``; when it is None the
framework reports the FlagGems latency only and the ``--base-data`` path adds
the normalized vs-base speedup. Baseline failures while timing are handled by
the framework (vendor-native degrade to the NV baseline records).
"""

import warnings
from pathlib import Path

import pytest
import torch

import flaggems_vllm as gems
from baseline import matmul_persistent as workload
from tests.test_matmul_persistent import (
    TORCH_REF_RATIO,
    assert_case,
    rms_ratio,
    torch_reference,
)
from tests.test_matmul_persistent_ascend import (
    assert_ascend_output,
    build_ascend_inputs,
)

from . import base, consts

_IS_ASCEND = gems.vendor_name == "ascend"


def _nvidia_native_reference():
    try:
        from vllm.model_executor.determinism.batch_invariant import (
            matmul_batch_invariant as native,
        )
    except Exception as exc:
        warnings.warn(
            f"vLLM matmul_batch_invariant unavailable: {type(exc).__name__}: {exc}; "
            "the FlagGems latency is reported and --base-data provides the speedup."
        )
        return None
    return native


def _ascend_native_reference():
    """Huawei's vendor adaptation of the op, shipped with vllm-ascend."""
    try:
        from vllm_ascend.ops.triton.batch_invariant.matmul import (
            matmul_batch_invariant as native,
        )
    except Exception as exc:
        warnings.warn(
            f"vllm-ascend matmul_batch_invariant unavailable: "
            f"{type(exc).__name__}: {exc}; "
            "the FlagGems latency is reported and --base-data provides the speedup."
        )
        return None
    return native


def _native_reference():
    # Vendor-native baseline only on platforms that ship one. Every other
    # platform returns None so performance uses chip-scaled H800 records;
    # vLLM main-repo code must not become a baseline off NVIDIA even when it
    # imports successfully (it is vendor-agnostic torch code there).
    if gems.vendor_name == "nvidia":
        native = _nvidia_native_reference()
    elif _IS_ASCEND:
        native = _ascend_native_reference()
    else:
        return None
    if native is None:
        return None
    if not callable(native) or native is gems.matmul_persistent:
        warnings.warn(
            "An independent vendor-native reference is unavailable; "
            "the FlagGems latency is reported and --base-data provides the speedup."
        )
        return None
    return native


def _ascend_native_supports(a_shape, b_shape):
    """Mirror vllm-ascend's matmul_batch_invariant coverage.

    It handles 2D x 2D, 2D x 3D, 3D x 2D, 3D x 3D and 4D x 4D with equal
    leading dims; broadcast combinations (e.g. 4D x 2D, 3D x 4D) and 5D
    cases raise ValueError. On Ascend only the supported shapes are
    benchmarked.
    """
    rank_pair = (len(a_shape), len(b_shape))
    if rank_pair not in ((2, 2), (2, 3), (3, 2), (3, 3), (4, 4)):
        return False
    if min(rank_pair) >= 3:
        # Batched paths index both sides per batch: leading dims must match.
        return a_shape[:-2] == b_shape[:-2]
    return True


class MatmulPersistentBenchmark(base.Benchmark):
    BASELINE_METRICS = ("latency_base", "speedup")
    DEFAULT_SHAPE_DESC = "a.ndim, *a.shape, b.ndim, *b.shape"

    def __init__(self, torch_op, gems_op=None):
        super().__init__(
            workload.OP_NAME,
            torch_op,
            gems_op=gems_op,
            dtypes=workload.DTYPES,
            is_inplace=False,
        )
        if self.torch_op is None:
            # No usable native baseline: report the FlagGems latency only;
            # --base-data still adds the normalized vs-base speedup.
            self.metrics = [
                metric for metric in self.metrics if metric not in self.BASELINE_METRICS
            ]
            self.to_bench_metrics = self.metrics
        if base.Config.mode not in (consts.BenchMode.KERNEL, consts.BenchMode.OPERATOR):
            raise ValueError("Use non-Graph kernel/operator timing")

    def set_shapes(self, shape_file_path=None):
        if shape_file_path and Path(shape_file_path).resolve() not in (
            Path(self.DEFAULT_SHAPE_FILES).resolve(),
            Path(__file__).with_name("core_shapes.yaml").resolve(),
        ):
            super().set_shapes(shape_file_path)
        else:
            self.shapes = [tuple(workload.key_shape(b)) for b in workload.grid()]
        if _IS_ASCEND:
            # Only shapes the vllm-ascend native baseline supports are
            # benchmarked; it has no coverage for broadcast/5D combinations.
            self.shapes = [
                shape
                for shape in self.shapes
                if _ascend_native_supports(
                    *(
                        workload.binding_from_shape(shape)[key]
                        for key in ("a_shape", "b_shape")
                    )
                )
            ]
        self.shape_desc = self.DEFAULT_SHAPE_DESC

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            self.binding = workload.binding_from_shape(shape)
            if _IS_ASCEND:
                args = build_ascend_inputs(self.binding, dtype, gems.device)
                kwargs = {}
            else:
                args, kwargs = workload.build_inputs(self.binding, dtype, gems.device)
            # One light correctness check per shape, outside the timed region;
            # exhaustive accuracy coverage lives in tests/test_matmul_persistent*.
            self._check_once(args, kwargs)
            yield (*args, kwargs)

    def _check_once(self, args, kwargs):
        if _IS_ASCEND:
            a, b = args
            expected = a.cpu().double() @ b.cpu().double()
            assert_ascend_output(self.gems_op(*args, **kwargs), expected, a)
        elif gems.vendor_name == "enflame":
            # enflame: vendored baseline cannot compile and this backend is latency-only.
            a, b = args
            before = (a.clone(), b.clone())
            actual = self.gems_op(*args, **kwargs)
            assert actual.shape == torch.broadcast_shapes(
                a.shape[:-2], b.shape[:-2]
            ) + (a.shape[-2], b.shape[-1])
            assert actual.dtype == a.dtype and actual.device == a.device
            for x, saved in zip((a, b), before):
                torch.testing.assert_close(x, saved, rtol=0, atol=0, equal_nan=True)
            reference = torch_reference(*before)
            if torch.isfinite(reference).all():
                ratio = rms_ratio(reference, actual)
                limit = TORCH_REF_RATIO[actual.dtype]
                assert (
                    ratio < limit
                ), f"torch reference mismatch: rms ratio {ratio:.3e} (limit {limit})"
        else:
            assert_case(*args, **kwargs)

    def record_shapes(self, *args, **kwargs):
        # ``baseline_key`` matches the collector's semantic key_shape so the
        # --base-data lookup is unambiguous (shape dims alone collide here).
        return dict(
            baseline_key=list(workload.key_shape(self.binding)),
            inputs=super().record_shapes(*args, **kwargs),
        )


@pytest.mark.matmul_persistent
def test_matmul_persistent_benchmark():
    if _IS_ASCEND:
        assert torch.npu.is_available(), "Ascend NPU is unavailable"
    elif gems.vendor_name == "mthreads":
        assert torch.musa.is_available(), "MUSA GPU is unavailable"
    elif gems.vendor_name in ("nvidia", "hygon", "metax", "enflame", "thead"):
        assert torch.cuda.is_available(), gems.vendor_name + " GPU is unavailable"
    else:
        pytest.skip("Unsupported matmul_persistent benchmark backend")
    MatmulPersistentBenchmark(
        torch_op=_native_reference(),
        gems_op=gems.matmul_persistent,
    ).run()
