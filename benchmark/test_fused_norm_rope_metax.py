# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MetaX (C550) performance test for ``fused_norm_rope``.

vLLM has no MACA build of the DeepSeek-V3.2 fused kernel, so this backend is
timed on its own (``torch_op=None``) and compared with the *equivalent*
baseline: ``op_vllm_perf_baseline.json`` under ``optest/data`` holds the native
vLLM 0.32.0 latency on the reference H800 plus the per-chip
``_scaling_factors``. ``benchmark/base.py`` computes

    vs_base = (base_ms / gems_ms) / factor

with ``factor`` = C550/H800 bandwidth ratio for the record's bottleneck
resource (``mem`` for every shape). The file is auto-loaded from
``FLAGGEMS_FNR_BASE_DATA`` or the default optest path so plain ``pytest`` gives
the same column as the deep_gemm/other MetaX benchmarks.

Shapes come from ``benchmark/core_shapes.yaml`` for ``fused_norm_rope``; the two
MLA-cache write paths (bf16 and per-tensor FP8) are timed separately under the
same op name and matched to the baseline ``variants.{bf16,fp8}`` rows.
"""

import json
import os

import pytest
import torch

import flaggems_vllm

from . import base, consts
from .conftest import Config

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available(),
    reason="fused_norm_rope MetaX benchmark requires an available MetaX device",
)

EPS = 1e-6
MAX_POS = 8192
_DEFAULT_BASE_DATA = "/home/zhangbin/optest/data/op_vllm_perf_baseline.json"
# 1 = one do_bench median (default); N > 1 = min of N medians (low-noise mode).
_LOW_NOISE_REPEAT = max(1, int(os.environ.get("FLAGGEMS_FNR_LOW_NOISE", "1")))


def _ensure_base_data():
    """Load the optest baseline once so ``vs Base`` is always available here."""
    if Config.base_data is not None:
        return
    path = os.environ.get("FLAGGEMS_FNR_BASE_DATA", _DEFAULT_BASE_DATA)
    if os.path.isfile(path):
        with open(path, "r") as f:
            Config.base_data = json.load(f)
        print(f"[base-data] 已加载基线 {path}（等效性能对比）")


def make_cos_sin(max_pos, rot_dim, device):
    half = rot_dim // 2
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, dtype=torch.float32, device=device) / half)
    )
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


def make_inputs(shape, device, mla_dtype="bfloat16"):
    """vLLM-shaped inputs; the trailing dict becomes the op kwargs.

    Identical to ``benchmark/test_fused_norm_rope.py::make_inputs`` so the
    baseline tensor signature matches on both vendors.
    """
    num_tokens, q_lora, kv_lora, rope_dim, index_dim = shape
    pos = torch.arange(num_tokens, device=device, dtype=torch.int64) % MAX_POS
    q_c = torch.randn(num_tokens, q_lora, device=device, dtype=torch.bfloat16)
    kv_c = torch.randn(num_tokens, kv_lora, device=device, dtype=torch.bfloat16)
    k_pe = torch.randn(num_tokens, rope_dim, device=device, dtype=torch.bfloat16)
    qw = torch.randn(q_lora, device=device, dtype=torch.bfloat16)
    kvw = torch.randn(kv_lora, device=device, dtype=torch.bfloat16)
    ik = torch.randn(num_tokens, index_dim, device=device, dtype=torch.bfloat16)
    ikw = torch.randn(index_dim, device=device, dtype=torch.float32)
    ikb = torch.randn(index_dim, device=device, dtype=torch.float32)
    cos_sin = make_cos_sin(MAX_POS, rope_dim, device)
    idx_cos_sin = make_cos_sin(MAX_POS, rope_dim, device)

    block_size = MAX_POS
    mla_dim = kv_lora + rope_dim
    if mla_dtype == "fp8":
        mla_cache = torch.zeros(
            1, block_size, mla_dim, device=device, dtype=torch.uint8
        )
        mla_k_scale = torch.tensor([0.3], device=device, dtype=torch.float32)
    else:
        mla_cache = torch.zeros(
            1, block_size, mla_dim, device=device, dtype=torch.bfloat16
        )
        mla_k_scale = None
    idx_row = index_dim + index_dim // 128 * 4
    idx_cache = torch.zeros(1, block_size, idx_row, device=device, dtype=torch.uint8)
    slot = torch.arange(num_tokens, device=device, dtype=torch.int64)
    topk = torch.empty(num_tokens, 2048, device=device, dtype=torch.int32)

    args = (
        pos,
        q_c,
        qw,
        EPS,
        kv_c,
        kvw,
        EPS,
        k_pe,
        cos_sin,
        ik,
        ikw,
        ikb,
        EPS,
        idx_cos_sin,
        topk,
    )
    kwargs = dict(
        slot_mapping=slot,
        indexer_k_cache=idx_cache,
        mla_kv_cache=mla_cache,
        mla_kv_cache_dtype=mla_dtype,
        mla_k_scale=mla_k_scale,
        has_indexer=True,
        index_rope_interleave=False,
    )
    return (*args, kwargs)


class FusedNormRopeMetaxBenchmark(base.Benchmark):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:]
    mla_dtype = "bfloat16"

    def get_latency(self, op, *args, **kwargs):
        """Time the op, optionally with the low-noise estimator.

        A single ``do_bench`` median drifts by ~±1.5 % run to run on C550,
        which hides the 0.2-0.5 µs effects of small kernel changes. Setting
        ``FLAGGEMS_FNR_LOW_NOISE=N`` (N > 1) repeats the whole measurement N
        times and keeps the minimum, and prints the per-run values plus the
        spread so the noise floor stays visible.
        """
        latency = super().get_latency(op, *args, **kwargs)
        if _LOW_NOISE_REPEAT <= 1:
            return latency
        runs = [latency]
        for _ in range(_LOW_NOISE_REPEAT - 1):
            runs.append(super().get_latency(op, *args, **kwargs))
        best = min(runs)
        spread = (max(runs) - best) / best * 100.0 if best > 0 else 0.0
        print(
            "[low-noise] x%d min=%.2fus spread=%.1f%% runs=%s"
            % (
                _LOW_NOISE_REPEAT,
                best * 1000.0,
                spread,
                ",".join("%.2f" % (r * 1000.0) for r in runs),
            )
        )
        return best

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield make_inputs(shape, self.device, self.mla_dtype)


@pytest.mark.fused_norm_rope
def test_perf_fused_norm_rope_metax():
    """Default BF16 MLA-cache write path (vs optest H800 baseline)."""
    _ensure_base_data()
    bench = FusedNormRopeMetaxBenchmark(
        op_name="fused_norm_rope",
        torch_op=None,
        gems_op=flaggems_vllm.fused_norm_rope,
        dtypes=[torch.bfloat16],
    )
    bench.base_variant = "bf16"
    bench.run()


@pytest.mark.fused_norm_rope
def test_perf_fused_norm_rope_metax_fp8_cache():
    """Per-tensor FP8 MLA-cache write path (vs optest H800 baseline)."""
    _ensure_base_data()
    bench = FusedNormRopeMetaxBenchmark(
        op_name="fused_norm_rope",
        torch_op=None,
        gems_op=flaggems_vllm.fused_norm_rope,
        dtypes=[torch.bfloat16],
        mla_dtype="fp8",
    )
    bench.base_variant = "fp8"
    bench.run()
