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

"""Benchmark Hygon MegaMHC Shifted against the matching SGLang boundary.

Use cudagraph mode for Decode and operator mode for Prefill. Split and
Mega mHC references use the same inputs and different BF16 post rounding.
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


class MegaMHCShiftedBenchmark(base.Benchmark):
    """Use the HCU native path for this boundary. Pack weights before timing."""

    DEFAULT_SHAPE_FILES = Path(__file__).with_name("core_shapes.yaml")
    DEFAULT_DTYPES = [torch.bfloat16]
    DEFAULT_SHAPE_DESC = "N, H"

    def __init__(self, *, mega_boundary):
        if not torch.cuda.is_available() or (
            torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938"
        ):
            pytest.skip("requires gfx938")
        self.mega_boundary = mega_boundary
        self.mhc = pytest.importorskip("sglang.kernels.ops.layernorm.mhc")
        if mega_boundary:
            self.backend = self.mhc.hcu_mega_mhc_backend()
            if self.backend is None:
                pytest.skip("requires HCU Mega mHC")
        else:
            self.post = pytest.importorskip("aiter.ops.mhc").mhc_post
            self.lightop = pytest.importorskip("lightop")
            envs = pytest.importorskip("sglang.srt.environ").envs
            self.min_rows = envs.SGLANG_DSV4_HC_BF16X3_MIN_ROWS.get()
        super().__init__(
            op_name="megamhc_shifted",
            torch_op=self.reference,
            gems_op=flaggems_vllm.mega_mhc_shifted,
            is_inplace=False,
        )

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
        self.shape_desc = entry.get("shape_desc", self.DEFAULT_SHAPE_DESC)
        if not self.shapes or any(h != 5120 for _, h in self.shapes):
            raise ValueError("MegaMHC Shifted needs nonempty (N, 5120) shapes")

    def get_input_iter(self, dtype):
        for n, h in self.shapes:
            args, kwargs = _build_inputs(n, h, dtype, self.device)
            x, residual, post, comb, fn, scale, base = args[:7]
            if self.mega_boundary:
                self.packed = self.backend.mega_mhc_prepare_fn(fn)
            elif self.min_rows <= n <= 65536:
                self.packed = self.lightop.split_bf16_hc_weight(fn)
                self.stats = self.lightop.hc_mix_stats_sinkhorn_bf16x3
            else:
                self.packed = self.lightop.split_tf32_hc_weight(fn)
                self.stats = self.lightop.hc_mix_stats_sinkhorn_deepgemm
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

    def reference(
        self,
        x,
        residual,
        post,
        comb,
        fn,
        scale,
        base,
        rms_eps,
        pre_eps,
        sink_eps,
        post_mult,
        iters,
        *,
        pre_mix,
        norm_weight,
        norm_eps,
        capture_aux,
        mega_boundary,
    ):
        assert pre_eps == sink_eps and post_mult == 2.0 and not capture_aux
        if mega_boundary:
            r, normed, (pre, p, c) = self.mhc.mhc_mega_boundary(
                x,
                residual,
                pre_mix,
                post,
                comb,
                fn,
                scale,
                base,
                norm_weight,
                rms_eps,
                pre_eps,
                norm_eps,
                iters,
                fn_packed=self.packed,
            )
        else:
            r = torch.empty_like(residual)
            self.post(r, x, residual, post, comb)
            y = self.mhc.hc_combine(r.flatten(1), pre_mix, 4, r.dtype)
            normed = torch.empty_like(y)
            self.lightop.op.rms_norm_opt(normed, y, norm_weight, norm_eps)
            pre, p, c = self.stats(
                r.flatten(1), self.packed, scale, base, iters, rms_eps, pre_eps
            )
        return r, p.unsqueeze(-1), c, normed, pre, r.new_empty(0, 5120)


@pytest.mark.megamhc_shifted
def test_megamhc_shifted():
    """Decode or regular cross-layer prefill, using the matching shape file."""
    MegaMHCShiftedBenchmark(mega_boundary=False).run()


@pytest.mark.megamhc_shifted
def test_megamhc_shifted_prefill_mega():
    """In-layer prefill against the native DeepGEMM Mega mHC boundary."""
    if base.Config.mode == base.consts.BenchMode.CUDAGRAPH:
        pytest.skip("HCU CP8 only uses Mega mHC in eager prefill")
    MegaMHCShiftedBenchmark(mega_boundary=True).run()
