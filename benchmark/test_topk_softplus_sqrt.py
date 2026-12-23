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

"""topk_softplus_sqrt: vendor-native baselines only, H800 record as fallback.

The baseline is a vendor-native implementation, never a torch composition
(torch references are only allowed in ``tests/`` for accuracy checks), and
vLLM main-repo code is the baseline on NVIDIA only.

Ascend: vllm-ascend exposes the same sqrt-softplus gating math as a CANN
custom kernel (``moe_gating_top_k_hash`` with ``norm_type=2``, i.e.
softplus -> sqrt).  That is Huawei's vendor adaptation of this op and is the
native baseline there.

NVIDIA: the native baseline is vLLM's CUDA kernel
``torch.ops._moe_C.topk_softplus_sqrt``.  A successful Python import does not
guarantee the compiled custom op exists in the current vLLM install, so the
op is probed at runtime (``torch.ops._moe_C`` registration check, mirroring
``tests/test_topk_softplus_sqrt.py``'s ``_detect_vllm_topk_kernel()``).

Every other platform ships no native topk_softplus_sqrt: the benchmark
reports the FlagGems latency only, and with ``--base-data`` the harness
compares it against the recorded H800 vLLM baseline, normalized by this
chip's hardware scaling factor::

    vs_base = (base_ms / latency_gems) / factor

The ``gems_op`` below is the library's plain-Triton variant (e.g. Ascend
``use_ascend_tle=False``, or the per-vendor ``topk_softplus_sqrt_baseline``),
so this benchmark doubles as a plain-vs-optimized A/B inside the library;
the ``torch_op`` slot still follows the library's baseline rules.
"""

import functools

import pytest
import torch

import flaggems_vllm

from . import base

vendor = flaggems_vllm.vendor_name

# ---------------------------------------------------------------------------
# Per-vendor plain-Triton candidate (the op under optimization).
# ---------------------------------------------------------------------------
_gems_baseline_op = flaggems_vllm.topk_softplus_sqrt

if vendor == "ascend":
    # `use_ascend_tle` is pinned via functools.partial so the callable
    # drops into the benchmark framework's `gems_op` slot unchanged.
    _gems_baseline_op = functools.partial(
        flaggems_vllm.topk_softplus_sqrt, use_ascend_tle=False
    )
elif vendor == "mthreads":
    from flaggems_vllm.runtime.backend._mthreads.ops.topk_softplus_sqrt import (
        topk_softplus_sqrt_baseline as _gems_baseline_op,
    )
elif vendor == "thead":
    from flaggems_vllm.runtime.backend._thead.ops.topk_softplus_sqrt import (
        topk_softplus_sqrt_baseline as _gems_baseline_op,
    )
elif vendor == "hygon":
    from flaggems_vllm.runtime.backend._hygon.ops.topk_softplus_sqrt import (
        topk_softplus_sqrt_baseline as _gems_baseline_op,
    )
elif vendor == "iluvatar":
    from flaggems_vllm.runtime.backend._iluvatar.ops.topk_softplus_sqrt import (
        topk_softplus_sqrt_baseline as _gems_baseline_op,
    )


# ---------------------------------------------------------------------------
# Ascend vendor baseline: vllm-ascend CANN kernel (norm_type=2 = softplus->sqrt)
# ---------------------------------------------------------------------------
_ascend_gating = None
if vendor == "ascend":
    try:
        from vllm_ascend.utils import enable_custom_op

        enable_custom_op()
        _ascend_gating = torch.ops._C_ascend.moe_gating_top_k_hash
    except (ImportError, AttributeError, RuntimeError):
        _ascend_gating = None

HAS_ASCEND_GATING = _ascend_gating is not None

_TEI_TEMPLATE_CACHE = {}


def _tei_template(num_tokens, topk, device):
    """Cached ``token_expert_indices`` range tensor.

    vLLM's fused kernel writes this range inside the kernel; the CANN op does
    not have that output, so build the template once and copy it per call.  It
    must not be rebuilt with ``arange`` on every timed call or the baseline
    would be charged for several extra launches.
    """
    key = (num_tokens, topk, str(device))
    template = _TEI_TEMPLATE_CACHE.get(key)
    if template is None:
        template = (
            torch.arange(num_tokens, device=device).unsqueeze(1) * topk
            + torch.arange(topk, device=device).unsqueeze(0)
        ).to(torch.int32)
        _TEI_TEMPLATE_CACHE[key] = template
    return template


def _vllm_ascend_topk_softplus_sqrt_wrapper(
    topk_weights,
    topk_indices,
    token_expert_indices,
    gating_output,
    renormalize,
    routed_scaling_factor,
    correction_bias=None,
    input_ids=None,
    tid2eid=None,
):
    """vllm-ascend CANN kernel baseline (sqrt-softplus gating)."""
    num_tokens, topk = topk_weights.shape
    bias = (
        correction_bias.to(gating_output.dtype) if correction_bias is not None else None
    )
    y, eidx, _ = _ascend_gating(
        gating_output,
        k=topk,
        bias=bias,
        input_ids=input_ids,
        tid2eid=tid2eid,
        k_group=1,
        group_count=1,
        routed_scaling_factor=routed_scaling_factor,
        eps=1e-20,
        group_select_mode=0,
        renorm=0,
        norm_type=2,
    )
    topk_weights.copy_(y)
    topk_indices.copy_(eidx)
    token_expert_indices.copy_(_tei_template(num_tokens, topk, gating_output.device))


# ---------------------------------------------------------------------------
# NVIDIA vendor baseline: vLLM CUDA kernel
# ---------------------------------------------------------------------------
_vllm_topk_softplus_sqrt = None
HAS_VLLM_TOPK_KERNEL = False
if vendor == "nvidia":
    try:
        from vllm._custom_ops import topk_hash_softplus_sqrt as _vllm_topk_softplus_sqrt

        # HAS_VLLM only says the Python wrapper imported successfully; it does
        # not guarantee the CUDA custom op it calls has been compiled into the
        # current vllm install. Probe for the op at runtime so the benchmark
        # doesn't pick a baseline that will blow up when actually invoked.
        HAS_VLLM_TOPK_KERNEL = hasattr(torch.ops._moe_C, "topk_softplus_sqrt")
    except (ImportError, OSError):
        _vllm_topk_softplus_sqrt = None
        HAS_VLLM_TOPK_KERNEL = False


def _vllm_topk_softplus_sqrt_wrapper(
    topk_weights,
    topk_indices,
    token_expert_indices,
    gating_output,
    renormalize,
    routed_scaling_factor,
    correction_bias=None,
    input_ids=None,
    tid2eid=None,
):
    """vLLM CUDA kernel baseline."""
    _vllm_topk_softplus_sqrt(
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        renormalize,
        routed_scaling_factor,
        correction_bias,
        input_ids,
        tid2eid,
    )


def _get_baseline_op():
    """Vendor-native baseline for this platform, or None.

    Ascend: the vllm-ascend CANN kernel. NVIDIA: vLLM's CUDA kernel. Any
    other platform has no native topk_softplus_sqrt, so return None: the
    benchmark reports the FlagGems latency only, and with ``--base-data`` the
    harness compares it against the recorded H800 vLLM baseline, normalized
    by this chip's hardware scaling factor.
    """
    if vendor == "ascend":
        return _vllm_ascend_topk_softplus_sqrt_wrapper if HAS_ASCEND_GATING else None
    if vendor == "nvidia":
        return _vllm_topk_softplus_sqrt_wrapper if HAS_VLLM_TOPK_KERNEL else None
    return None


class TopkSoftplusSqrtBenchmark(base.Benchmark):
    BASELINE_METRICS = ("latency_base", "speedup")

    DEFAULT_SHAPE_DESC = "num_tokens, num_experts, topk"

    def __init__(self):
        super().__init__(
            "topk_softplus_sqrt",
            _get_baseline_op(),
            gems_op=_gems_baseline_op,
            dtypes=[torch.bfloat16],
        )
        if self.torch_op is None:
            # No usable native baseline: report the FlagGems latency only;
            # --base-data still adds the normalized vs-base speedup.
            self.metrics = [
                metric for metric in self.metrics if metric not in self.BASELINE_METRICS
            ]
            self.to_bench_metrics = self.metrics

    def record_shapes(self, *args, **kwargs):
        # args[0] = topk_weights (num_tokens, topk)
        # args[3] = gating_output (num_tokens, num_experts)
        num_tokens, num_experts = args[3].shape
        topk = args[0].shape[1]
        return {
            "baseline_key": [num_tokens, num_experts, topk],
            "args": super().record_shapes(*args, **kwargs),
        }

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (1, 256, 6),
            (10, 256, 6),
            (16, 256, 6),
            (128, 256, 6),
            (512, 256, 6),
            (1024, 256, 6),
            (2048, 256, 6),
            (4096, 256, 6),
        ]

    def get_input_iter(self, dtype):
        for num_tokens, num_experts, topk in self.shapes:
            torch.manual_seed(0)
            gating_output = torch.randn(
                (num_tokens, num_experts), dtype=dtype, device=self.device
            )
            correction_bias = torch.randn(
                (num_experts,), dtype=torch.float32, device=self.device
            )
            topk_weights = torch.empty(
                (num_tokens, topk), dtype=torch.float32, device=self.device
            )
            topk_indices = torch.empty(
                (num_tokens, topk), dtype=torch.int32, device=self.device
            )
            token_expert_indices = torch.empty(
                (num_tokens, topk), dtype=torch.int32, device=self.device
            )
            yield (
                topk_weights,
                topk_indices,
                token_expert_indices,
                gating_output,
                True,
                1.0,
                correction_bias,
            )


@pytest.mark.topk_softplus_sqrt
def test_topk_softplus_sqrt():
    TopkSoftplusSqrtBenchmark().run()
