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

"""QSA performance against a vendor-native op or collected NVIDIA baseline."""

from importlib import util
from pathlib import Path

import pytest
import torch

import flaggems_vllm
from baseline import qsa_sparse_paged_attention as qsa_baseline

from . import base

VENDOR = flaggems_vllm.vendor_name

pytestmark = pytest.mark.skipif(
    VENDOR == "thead",
    reason="T-Head retains the legacy QSA interface benchmarked in test_qsa_attention.py",
)


def _get_baseline_op():
    """Select the vendor-native baseline when one is configured."""
    if VENDOR == "nvidia":
        module = base.import_vllm_benchmark_baseline(
            "vllm.models.qwen4_exp.nvidia.ops.qsa"
        )
        return module.qsa_sparse_paged_attention
    return None


class QSASparsePagedAttentionBenchmark(base.Benchmark):
    def __init__(self, reference):
        super().__init__(
            qsa_baseline.OP_NAME,
            reference,
            qsa_baseline.DTYPES,
            gems_op=flaggems_vllm.qsa_sparse_paged_attention,
        )

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            args, kwargs = qsa_baseline.build_inputs(
                {"shape": shape}, dtype, flaggems_vllm.device
            )
            yield (*args, kwargs)


@pytest.mark.qsa_sparse_paged_attention
@torch.inference_mode()
def test_qsa_sparse_paged_attention_benchmark():
    baseline_op = _get_baseline_op()
    if VENDOR == "nvidia":
        assert callable(baseline_op), "vLLM native QSA attention is not available"
    QSASparsePagedAttentionBenchmark(baseline_op).run()


_C550_ATTENTION_CACHE = None


def _c550_attention_inputs(shape, dtype, device):
    rows, requests, _ = shape
    page = 1056
    active = 30
    global _C550_ATTENTION_CACHE
    if _C550_ATTENTION_CACHE is None:
        if torch.cuda.mem_get_info()[0] < 43 * 1024**3:
            pytest.skip("actual sparse-stride QSA benchmark needs 43 GiB free")
        _C550_ATTENTION_CACHE = torch.empty_strided(
            (3494, page, 2, 1, 256),
            (5744640, 512, 256, 256, 1),
            device=device,
            dtype=dtype,
        )
    raw = _C550_ATTENTION_CACHE
    physical = torch.randperm(3494, device=device)[: requests * active]
    data = (
        torch.randn(requests * active, page, 2, 1, 256, device=device, dtype=dtype)
        * 0.1
    )
    raw.index_copy_(0, physical, data)
    k, v = raw[:, :, 0], raw[:, :, 1]
    table = torch.full((requests, 996), -1, device=device, dtype=torch.int32)
    table[:, :active] = physical.to(torch.int32).view(requests, active)
    q = torch.randn(rows, 8, 256, device=device, dtype=dtype) * 0.1
    gate = torch.randn(rows, 8, 256, device=device, dtype=dtype)
    request = torch.arange(rows, device=device, dtype=torch.int32) % requests
    # Ordered four-token groups and three local tails, with per-row counts.
    generator = torch.Generator().manual_seed(901)
    index = torch.full((rows, 2052), -1, dtype=torch.int32)
    for r in range(rows):
        groups = torch.randperm(7680, generator=generator)[:512]
        index[r, :2048] = (groups[:, None] * 4 + torch.arange(4)).flatten()
        index[r, 2048:2051] = torch.tensor([30717, 30718, 30719])
        index[r, -1] = 2048 + r % 4
        index[r, int(index[r, -1]) : 2051] = -1
    indices = index.to(device)
    out = torch.empty_like(q)
    yield q, k, v, indices, table, request, rows > 64, {"out": out, "output_gate": gate}


def _c550_compatible_main():
    import importlib

    original = importlib.import_module(
        "flaggems_vllm.ops.qwen4.qsa_sparse_paged_attention"
    )
    spec = util.spec_from_file_location(
        "qsa_compatible_main_reference", Path(original.__file__)
    )
    reference = util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    reference._QSA_MIN_BLOCK_M = 16
    reference._QSA_HEURISTICS = {
        "NUM_SPLITS": lambda a: (
            8 if not a["use_prefill_config"] and a["num_rows"] in (20, 64) else 1
        ),
        "LAUNCH_CONFIG": lambda a: (16, 2, 1),
    }
    return reference.qsa_sparse_paged_attention


class _C550AttentionBenchmark(QSASparsePagedAttentionBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(20, 20, 7680), (6144, 1, 7680), (8192, 4, 7680)]
        self.shape_desc = "rows, requests, active context"

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield from _c550_attention_inputs(shape, dtype, self.device)


@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax" or "C550" not in torch.cuda.get_device_name(),
    reason="C550 production QSA layout",
)
@pytest.mark.qsa_sparse_paged_attention
def test_qsa_sparse_paged_attention_c550():
    print(
        "baseline=shared main with explicit C550-compatible geometry; not original defaults"
    )
    _C550AttentionBenchmark(_c550_compatible_main()).run()
