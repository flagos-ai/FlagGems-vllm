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

"""Benchmark the local and deferred shifted mHC boundaries on Hygon BW1101.

Use cudagraph mode for AITER + LightOp decode and operator mode for
DeepGEMM Mega mHC prefill. The deferred Decode benchmark includes FP8 output.
"""

from pathlib import Path

import pytest
import torch
import yaml

import flaggems_vllm

from . import base
from .test_mhc_shifted_post_pre import _build_inputs

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon", reason="requires Hygon"
)


class InLayerReference:
    """Native SGLang-DAS CP8 paths shared by the benchmark and numerical tests."""

    def __init__(self, mega_boundary):
        self.mhc = pytest.importorskip("sglang.kernels.ops.layernorm.mhc")
        if mega_boundary:
            backend = self.mhc.hcu_mega_mhc_backend()
            if backend is None:
                pytest.skip("requires HCU Mega mHC")
            self.pack = backend.mega_mhc_prepare_fn
        else:
            self.post = pytest.importorskip("aiter.ops.mhc").mhc_post
            self.lightop = pytest.importorskip("lightop")
            self.pack = self.lightop.split_tf32_hc_weight

    def prepare(self, fn):
        # SGLang prepares projection weights once, outside the timed region.
        self.packed = self.pack(fn)

    def __call__(
        self,
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        *,
        pre_mix,
        norm_weight,
        norm_eps,
        mega_boundary,
        capture_aux=False,
    ):
        assert hc_pre_eps == hc_sinkhorn_eps and hc_post_mult_value == 2.0
        assert not capture_aux
        if mega_boundary:
            r, normed, (pre, post, comb) = self.mhc.mhc_mega_boundary(
                x,
                residual,
                pre_mix,
                post_layer_mix,
                comb_res_mix,
                fn,
                hc_scale,
                hc_base,
                norm_weight,
                rms_eps,
                hc_pre_eps,
                norm_eps,
                sinkhorn_repeat,
                fn_packed=self.packed,
            )
        else:
            r = torch.empty_like(residual)
            self.post(r, x, residual, post_layer_mix, comb_res_mix)
            y = self.mhc.hc_combine(r.flatten(1), pre_mix, 4, r.dtype)
            normed = torch.empty_like(y)
            self.lightop.op.rms_norm_opt(normed, y, norm_weight, norm_eps)
            pre, post, comb = self.lightop.hc_mix_stats_sinkhorn_deepgemm(
                r.flatten(1),
                self.packed,
                hc_scale,
                hc_base,
                sinkhorn_repeat,
                rms_eps,
                hc_pre_eps,
            )
        return r, post.unsqueeze(-1), comb, normed, pre, r.new_empty(0, 5120)


class DeferredReference:
    """Complete SGLang HIP boundary, including all pending coefficient work."""

    def __init__(self, quantize=True):
        self.hip = pytest.importorskip("sglang.kernels.ops.layernorm.mhc_boundary_hip")
        if not hasattr(self.hip, "rmsnorm_per_token_fp8_with_sinkhorn"):
            pytest.skip("requires the SGLang HCU deferred mHC boundary")
        self.quantize = quantize

    def __call__(self, x, r, post, comb, pre, fn, scale, base, weight):
        updated, y, c = self.hip.hc_boundary_fused_deferred(
            x, r, post, comb, pre, fn, scale, base, 4, 20, 1e-20, 1e-6
        )
        if self.quantize:
            (q, sf, _), norm = self.hip.rmsnorm_per_token_fp8_with_sinkhorn(
                y, weight, 1e-20, c
            )
        else:
            _, norm = self.hip.rmsnorm_with_sinkhorn(
                y, weight, 1e-20, c, fake_quant=False
            )
            q = sf = None
        return updated, y, norm, q, sf, *c.tensors()


def run_deferred(x, r, post, comb, pre, fn, scale, base, weight, *, quantize=True):
    updated, y, mix, sq = flaggems_vllm.mega_mhc_shifted_partials(
        x, r, post, comb, pre, fn
    )
    return (
        updated,
        y,
        *flaggems_vllm.mega_mhc_shifted_norm(
            y, weight, mix, sq, scale, base, quantize=quantize
        ),
    )


class MegaMHCShiftedBenchmark(base.Benchmark):
    """Measure both implementations with the same activations and FP32 weights."""

    DEFAULT_SHAPE_FILES = Path(__file__).with_name("core_shapes.yaml")
    DEFAULT_DTYPES = [torch.bfloat16]
    DEFAULT_SHAPE_DESC = "N, H"

    def __init__(self, *, mega_boundary, deferred=False):
        if not torch.cuda.is_available() or (
            torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938"
        ):
            pytest.skip("requires gfx938")
        self.mega_boundary = mega_boundary
        self.deferred = deferred
        super().__init__(
            op_name="megamhc_shifted",
            torch_op=(
                DeferredReference() if deferred else InLayerReference(mega_boundary)
            ),
            gems_op=run_deferred if deferred else flaggems_vllm.mega_mhc_shifted,
        )

    strict_vendor_baseline = True

    def set_shapes(self, shape_file_path=None):
        shape_file_path = shape_file_path or self.DEFAULT_SHAPE_FILES
        with open(shape_file_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        # Older BW1101 profiles used the vLLM boundary name for replay files.
        for key in (self.op_name, "mega_mhc_shifted", "mhc_shifted_post_pre"):
            if key in config:
                entry = config[key]
                break
        else:
            raise ValueError(f"No MegaMHC Shifted shapes in {shape_file_path}")
        group = (
            "mega_shapes" if self.mega_boundary and "mega_shapes" in entry else "shapes"
        )
        self.shapes = [tuple(shape) for shape in entry[group]]
        if (
            group == "mega_shapes"
            and base.Config.bench_level == base.consts.BenchLevel.COMPREHENSIVE
        ):
            self.shapes.extend((n, 5120) for n in entry.get("extra_mega_rows", []))
        self.shape_desc = entry.get("shape_desc", self.DEFAULT_SHAPE_DESC)
        if not self.shapes or any(h != 5120 for _, h in self.shapes):
            raise ValueError("MegaMHC Shifted needs nonempty (N, 5120) shapes")

    def get_input_iter(self, dtype):
        for n, h in self.shapes:
            args, kwargs = _build_inputs(n, h, dtype, self.device)
            x, residual, post, comb, fn, scale, base = args[:7]
            if self.deferred:
                yield (
                    x,
                    residual,
                    post.squeeze(-1),
                    comb,
                    kwargs["pre_mix"],
                    fn,
                    scale,
                    base,
                    kwargs["norm_weight"],
                    {},
                )
                continue
            self.torch_op.prepare(fn)
            kwargs.update(
                norm_eps=1e-20, capture_aux=False, mega_boundary=self.mega_boundary
            )
            yield (
                x,
                residual,
                post.squeeze(-1),
                comb,
                fn,
                scale,
                base,
                1e-20,
                1e-6,
                1e-6,
                2.0,
                20,
                kwargs,
            )


@pytest.mark.megamhc_shifted
def test_megamhc_shifted():
    """In-layer decode against AITER post, HC combine and LightOp."""
    if base.Config.mode == base.consts.BenchMode.OPERATOR:
        pytest.skip("HCU CP8 uses graph replay for decode")
    MegaMHCShiftedBenchmark(mega_boundary=False).run()


@pytest.mark.megamhc_shifted
def test_megamhc_shifted_prefill_mega():
    """In-layer prefill against the native DeepGEMM Mega mHC boundary."""
    if base.Config.mode == base.consts.BenchMode.CUDAGRAPH:
        pytest.skip("HCU CP8 only uses Mega mHC in eager prefill")
    MegaMHCShiftedBenchmark(mega_boundary=True).run()


@pytest.mark.megamhc_shifted
def test_megamhc_shifted_deferred():
    """Decode with the native HIP fused boundary and per-token FP8."""
    if base.Config.mode == base.consts.BenchMode.OPERATOR:
        pytest.skip("HCU CP8 uses graph replay for decode")
    MegaMHCShiftedBenchmark(mega_boundary=False, deferred=True).run()
