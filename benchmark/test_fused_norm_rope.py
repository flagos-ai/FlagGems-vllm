# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Performance tests for ``fused_norm_rope`` against vLLM 0.32.

Baseline: ``vllm.models.deepseek_v32.common.kernels.fused_norm_rope`` (the vLLM
0.32 Triton kernel). Candidate: ``flaggems_vllm.fused_norm_rope`` (Hopper
implementation on SM90). Shapes follow the vLLM DeepSeek-V3.2 kernel tests:
GLM-5.2 / DeepSeek-V3.2 dims over the token counts of its ``num_tokens``
parametrization.

MThreads has no vLLM build to time in-process, so ``test_perf_*_mthreads_vs_h100``
compares the MUSA kernel against the vLLM 0.32 baseline collected by optest
(``op_vllm_perf_baseline.json``): ``vs Base = (base_ms / latency) / factor``
with the S5000-vs-H800 memory-bandwidth ratio, the same 等效口径 as the other
MThreads operators.
"""

import json
import os

import pytest
import torch

import flaggems_vllm

from . import base, consts
from .conftest import Config

try:
    from vllm.models.deepseek_v32.common.kernels import (
        fused_norm_rope as vllm_fused_norm_rope,
    )
except Exception:  # pragma: no cover - vLLM without DeepSeek-V3.2 kernels
    vllm_fused_norm_rope = None

EPS = 1e-6
MAX_POS = 8192
VLLM_AVAILABLE = vllm_fused_norm_rope is not None

# Hygon equivalent-performance check (vs_base >= MIN_VS_BASE). The baseline is
# the optest vLLM 0.32 recording; --base-data wins, else the env var, else the
# container default path.
DEFAULT_OPTEST_BASE_DATA = "/home/zhangbin/optest/data/op_vllm_perf_baseline.json"
MIN_VS_BASE = 0.95
# benchmark/core_shapes.yaml ``fused_norm_rope`` (GLM-5.2 / DeepSeek-V3.2).
HYGON_CORE_SHAPES = [
    (1, 1536, 512, 64, 128),
    (4, 1536, 512, 64, 128),
    (17, 1536, 512, 64, 128),
    (512, 1536, 512, 64, 128),
    (4096, 1536, 512, 64, 128),
    (1, 2048, 512, 64, 128),
    (4, 2048, 512, 64, 128),
    (17, 2048, 512, 64, 128),
    (512, 2048, 512, 64, 128),
    (4096, 2048, 512, 64, 128),
]


pytestmark = pytest.mark.fused_norm_rope


def _is_mthreads():
    """MUSA has no in-process vLLM to time; compare against the optest record."""
    return flaggems_vllm.vendor_name == "mthreads"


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

    The operator keeps one interface for both MLA-cache write paths. The
    benchmark times each path separately under the same op name, selecting the
    baseline row with ``Benchmark.base_variant`` ("bf16" / "fp8").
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

    # Single decode/prefill block covering every token, like the vLLM tests.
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


class FusedNormRopeBenchmark(base.Benchmark):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:]
    mla_dtype = "bfloat16"

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield make_inputs(shape, self.device, self.mla_dtype)


def _run_mthreads_baseline(mla_dtype):
    """Time the MUSA kernel against the vLLM 0.32 optest baseline.

    There is no vLLM on MUSA, so the reference is the vLLM record collected
    with the same inputs and timing method. ``base.Benchmark.run`` prints
    ``vs Base = (base_ms / latency) / factor`` and divides by the S5000-vs-H800
    ratio of the record's bottleneck resource (all records here are
    memory-bound, so the bandwidth ratio).
    """
    data = _optest_base_data()
    base.Config.base_data = data
    bench = FusedNormRopeBenchmark(
        op_name="fused_norm_rope",
        torch_op=None,
        dtypes=[torch.bfloat16],
        mla_dtype=mla_dtype,
    )
    bench.set_gems(flaggems_vllm.fused_norm_rope)
    # The baseline nests both cache write paths under variants.{bf16,fp8}.
    bench.base_variant = "fp8" if mla_dtype == "fp8" else "bf16"
    bench.run()


@pytest.mark.fused_norm_rope
@pytest.mark.skipif(
    not VLLM_AVAILABLE or _is_mthreads(),
    reason="in-process vLLM 0.32 fused_norm_rope required",
)
def test_perf_fused_norm_rope():
    """Default BF16 MLA-cache write path."""
    bench = FusedNormRopeBenchmark(
        op_name="fused_norm_rope",
        torch_op=vllm_fused_norm_rope,
        gems_op=flaggems_vllm.fused_norm_rope,
        dtypes=[torch.bfloat16],
    )
    bench.base_variant = "bf16"
    bench.run()


@pytest.mark.fused_norm_rope
@pytest.mark.skipif(
    not VLLM_AVAILABLE or _is_mthreads(),
    reason="in-process vLLM 0.32 fused_norm_rope required",
)
def test_perf_fused_norm_rope_fp8_cache():
    """Per-tensor FP8 MLA-cache write path of the same operator interface."""
    bench = FusedNormRopeBenchmark(
        op_name="fused_norm_rope",
        torch_op=vllm_fused_norm_rope,
        gems_op=flaggems_vllm.fused_norm_rope,
        dtypes=[torch.bfloat16],
        mla_dtype="fp8",
    )
    bench.base_variant = "fp8"
    bench.run()


def _optest_base_data():
    """Return the optest baseline dict, or skip when it is unavailable."""
    if Config.base_data is not None:
        return Config.base_data
    path = os.environ.get("FLAGGEMS_OPTEST_BASE_DATA", DEFAULT_OPTEST_BASE_DATA)
    if not os.path.isfile(path):
        pytest.skip(f"optest baseline not found: {path}")
    with open(path) as handle:
        return json.load(handle)


def _measure_gems(bench, args, kwargs, attempts=3):
    """Best of a few 100 ms medians, rejecting transient shared-DCU contention."""
    best = None
    for _ in range(attempts):
        latency = bench.get_latency(flaggems_vllm.fused_norm_rope, *args, **kwargs)
        best = latency if best is None else min(best, latency)
    return best


@pytest.mark.fused_norm_rope
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon", reason="Hygon DCU specialization only"
)
@pytest.mark.parametrize("shape", HYGON_CORE_SHAPES)
@pytest.mark.parametrize("mla_dtype", ["bfloat16", "fp8"])
def test_perf_fused_norm_rope_hygon_equivalent(shape, mla_dtype):
    """Equivalent performance vs the optest vLLM 0.32 baseline.

    ``vs_base = (base_ms / gems_ms) / factor`` where ``factor`` normalizes the
    Hygon chip's bottleneck resource to the reference chip (bandwidth for these
    memory-bound shapes). Every core shape must reach ``vs_base >= 0.95``.
    """
    data = _optest_base_data()
    bench = FusedNormRopeBenchmark(
        op_name="fused_norm_rope",
        torch_op=vllm_fused_norm_rope,
        gems_op=flaggems_vllm.fused_norm_rope,
        dtypes=[torch.bfloat16],
    )
    bench.base_variant = "bf16" if mla_dtype == "bfloat16" else "fp8"

    inputs = make_inputs(shape, bench.device, mla_dtype)
    args, kwargs = inputs[:-1], inputs[-1]
    gems_ms = _measure_gems(bench, args, kwargs)
    shape_detail = bench.record_shapes(*args, **kwargs)

    record, miss = consts.lookup_base_record_ex(
        data, "fused_norm_rope", torch.bfloat16, shape_detail, bench.base_variant
    )
    assert record is not None, f"optest baseline miss: {miss}"
    base_ms = record["latency_ms"]
    factor = consts.lookup_scaling_factor(
        data, flaggems_vllm.vendor_name, record.get("bottle_neck_unit"), torch.bfloat16
    )
    vs_base = base_ms / gems_ms
    if factor:
        vs_base /= factor

    print(
        f"[hygon eq-perf] shape={shape} cache={mla_dtype} "
        f"base={base_ms * 1e3:.2f}us gems={gems_ms * 1e3:.2f}us "
        f"factor={factor} vs_base={vs_base:.3f}"
    )
    assert vs_base >= MIN_VS_BASE, (
        f"fused_norm_rope shape={shape} cache={mla_dtype}: equivalent speedup "
        f"{vs_base:.3f} < {MIN_VS_BASE} (base={base_ms * 1e3:.2f}us, "
        f"gems={gems_ms * 1e3:.2f}us, factor={factor})"
    )


@pytest.mark.fused_norm_rope
@pytest.mark.skipif(not _is_mthreads(), reason="MThreads-only: H100-equivalent speedup")
def test_perf_fused_norm_rope_mthreads_vs_h100():
    """BF16 MLA-cache path vs the vLLM 0.32 optest baseline (等效口径)."""
    _run_mthreads_baseline("bfloat16")


@pytest.mark.fused_norm_rope
@pytest.mark.skipif(not _is_mthreads(), reason="MThreads-only: H100-equivalent speedup")
def test_perf_fused_norm_rope_fp8_cache_mthreads_vs_h100():
    """FP8 MLA-cache path vs the vLLM 0.32 optest baseline (等效口径)."""
    _run_mthreads_baseline("fp8")
