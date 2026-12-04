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

"""KDA (chunked linear attention) entries against vLLM, in milliseconds.

Four entry points are covered, matching the four vLLM surfaces the operator
replaces: the plain forward, the cumulative-gated forward, the fused
gate+beta forward and the standalone gate+beta kernel.

Shape provenance: ``[1, 8192, 8, 64, 64]`` is the GLM-5.3-Flash per-rank
prefill block (TP16-sharded 8 heads of a 128-head model, K=V=64), and the
other rows are the neighbouring tiles the production profiles exercise
(``kernel_details.csv`` in the per-rank baselines): a K=V=128 tile, two
shorter sequences and the 32-head EP-sharded variant.
"""

import importlib
import os

import pytest
import torch

import flaggems_vllm as gems

from . import base

KDA_SHAPES = (
    # Production tiles the per-rank serving profile exercises.
    (1, 8192, 8, 64, 64),
    (1, 8192, 8, 128, 128),
    (1, 4096, 8, 64, 64),
    (1, 2048, 8, 64, 64),
    (1, 8192, 32, 64, 64),
    # The rows FlagGems already declares for its KDA entries (kept so the new
    # entries are measured on the shapes the repository itself calls core).
    (1, 64, 8, 64, 64),
    (1, 512, 8, 128, 128),
)

# The tiles the per-op ``fg_kda`` benchmark swept before this merge.  They are
# the only rows that can be compared with that sweep one for one, so they are
# kept as a second batch instead of being folded into the production set:
# ``KDA_SHAPE_SET=fg`` selects them, the default stays on ``KDA_SHAPES``.
KDA_FG_SHAPES = (
    (1, 64, 32, 128, 128),
    (1, 512, 32, 128, 128),
    (1, 1024, 32, 128, 128),
    (1, 1216, 32, 128, 128),
    (1, 2048, 32, 128, 128),
    (1, 4096, 32, 128, 128),
    (1, 8192, 32, 128, 128),
    (1, 1024, 64, 128, 128),
    (1, 2048, 64, 128, 128),
    (1, 64, 8, 64, 64),
    (1, 384, 8, 64, 64),
    (1, 1024, 32, 64, 64),
    (1, 2048, 32, 64, 64),
    (1, 8192, 32, 64, 64),
    (1, 1024, 64, 64, 64),
    (1, 8192, 8, 128, 128),
)

KDA_SHAPE_SETS = {"core": KDA_SHAPES, "fg": KDA_FG_SHAPES}


def _kda_shapes():
    """Shape batch selected by ``KDA_SHAPE_SET`` (``core`` when unset)."""
    name = os.environ.get("KDA_SHAPE_SET", "core").strip().lower()
    if name not in KDA_SHAPE_SETS:
        raise ValueError(
            f"KDA_SHAPE_SET must be one of {sorted(KDA_SHAPE_SETS)}, got {name!r}"
        )
    return KDA_SHAPE_SETS[name]


# KDA entry points live in a different module on every vLLM release; resolve
# whichever one this environment ships.
_VLLM_KDA_MODULES = (
    # vLLM >= 0.32 (Kimi-K3 vendor copy, NVIDIA)
    "vllm.models.kimi_k3.nvidia.ops.third_party.kda",
    "vllm.models.kimi_k3.nvidia.ops.third_party.kda.chunk",
    "vllm.models.kimi_k3.nvidia.ops.third_party.kda.fused_recurrent",
    # vLLM >= 0.32 (shared FLA package)
    "vllm.third_party.flash_linear_attention.ops.kda",
    # vLLM <= 0.28 (model_executor FLA package)
    "vllm.model_executor.layers.fla.ops.kda",
    # vLLM >= 0.32 (Kimi-K3 vendor copy, AMD / other backends)
    "vllm.models.kimi_k3.amd.ops.kda_chunk",
    "vllm.models.kimi_k3.amd.ops.kda_prefill",
    "vllm.models.kimi_k3.amd.ops.third_party.kda.chunk",
    # vLLM >= 0.32 (GLM-5 next shared KDA helpers)
    "vllm.models.glm5next.common.kda",
)

# A package entry may lag behind the concrete modules across vLLM releases, so
# follow the package with the submodules that actually hold the entry points.
_VLLM_KDA_SUBMODULES = ("chunk", "fused_recurrent", "chunk_intra")


class _VllmKdaNamespace:
    """vLLM KDA entry points merged across every module that carries them.

    One release ships ``chunk_kda_fwd`` in the Kimi-K3 vendor copy and the
    cumulative-g / fused-gate entries somewhere else, so a single module is not
    a viable handle: resolve each name once and skip only the case whose entry
    point this environment lacks.
    """

    def __init__(self, modules):
        self._modules = tuple(modules)

    def __repr__(self):  # keep pytest ids readable
        return f"<vllm KDA from {', '.join(m.__name__ for m in self._modules)}>"

    def get(self, name, default=None):
        for module in self._modules:
            attr = getattr(module, name, None)
            if attr is not None:
                return attr
        return default

    def __getattr__(self, name):
        attr = self.get(name)
        if attr is not None:
            return attr
        pytest.skip(
            "installed vLLM has no "
            f"{name} (searched {', '.join(m.__name__ for m in self._modules)})"
        )


def _vllm_kda():
    required = (
        "chunk_kda_fwd",
        "chunk_kda",
        "_chunk_kda_fwd_with_cumulative_g",
        "chunk_kda_fwd_with_cumulative_g",
        "chunk_kda_with_fused_gate_fwd",
        "fused_kda_gate",
        "_fused_kda_gate_beta",
    )
    found = []
    seen = []
    for name in _VLLM_KDA_MODULES:
        for candidate in (name,) + tuple(
            f"{name}.{sub}" for sub in _VLLM_KDA_SUBMODULES
        ):
            try:
                module = importlib.import_module(candidate)
            except Exception:  # noqa: BLE001
                continue
            seen.append(candidate)
            if any(hasattr(module, attr) for attr in required):
                found.append(module)
    if found:
        return _VllmKdaNamespace(found)
    if seen:
        pytest.skip(f"vLLM KDA modules imported but expose none of {required}: {seen}")
    pytest.skip("no vLLM KDA module in this environment")


GEMS_ONLY = os.environ.get("FG_KDA_GEMS_ONLY", "").strip().lower() in (
    "1",
    "true",
    "yes",
)


def _baseline_guard(fn):
    """Turn an unusable vLLM baseline into a skip instead of a failure.

    A reference kernel that cannot even be compiled or launched on a device says
    nothing about the FlagGems implementation: MetaX C550, for example, rejects
    the ``maca.shfl.sync`` op emitted by vLLM's own
    ``chunk_kda_fwd_kernel_intra_sub_chunk`` with
    ``Internal Triton mlir opt error: custom op 'maca.shfl.sync' is unknown``.

    ``FG_KDA_GEMS_ONLY=1`` drops the reference entirely so the FlagGems latency
    is still recorded on devices whose vLLM baseline cannot run at all.
    """

    if GEMS_ONLY:
        return None

    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (RuntimeError, torch.AcceleratorError) as exc:
            pytest.skip(
                f"vLLM baseline unusable on this device: {type(exc).__name__}: {exc}"
            )

    return wrapper


def _chunk_inputs(shape, dtype, device):
    b, t, h, k, v = shape
    q = torch.randn(b, t, h, k, device=device, dtype=dtype) * 0.04
    kk = torch.randn(b, t, h, k, device=device, dtype=dtype) * 0.04
    vv = torch.randn(b, t, h, v, device=device, dtype=dtype) * 0.3
    g = -torch.rand(b, t, h, k, device=device, dtype=torch.float32) * 0.2
    beta = torch.rand(b, t, h, device=device, dtype=dtype)
    return q, kk, vv, g, beta


def _scale(shape):
    return shape[3] ** -0.5


# Rows whose vLLM baseline faults (rather than raising) on a given vendor.  A
# fault takes the whole device context with it, so these cannot be skipped per
# row at run time; declare them here instead.  Measured on MetaX C550: the two
# K=V=128 tiles make vLLM 0.32's ``chunk_kda_fwd`` fault with an Xnack/ATU
# error (its intra kernel asks for more than the 64 KB of shared memory), while
# the K=V=64 tiles run.
_BROKEN_BASELINE_SHAPES = {
    "metax": {
        (1, 8192, 8, 128, 128),
        (1, 512, 8, 128, 128),
    },
    # Ascend 910B: the vLLM 0.24 baseline emits non-finite values for the
    # 64-token row (measured on 910B4-1, bf16 and fp16, both with a zeroed
    # initial state), so its latency is meaningless as a speedup denominator.
    "ascend": {
        (1, 64, 8, 64, 64),
    },
}


class _KdaBenchmark(base.Benchmark):
    """Rows come from the ``chunk_kda`` block of ``benchmark/core_shapes.yaml``."""

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)
        # A --shape_file without a ``chunk_kda`` block loads the generic default
        # rows, which mean nothing for this operator; fall back to the
        # production tiles instead of benchmarking (1024**3,) here.
        if not self.shapes or list(self.shapes) == list(base.Benchmark.DEFAULT_SHAPES):
            self.shapes = _kda_shapes()
            self.shape_desc = "B,T,H,K,V"
        self.shapes = self._drop_broken_baselines(self.shapes, shape_file_path)

    def _drop_broken_baselines(self, shapes, shape_file_path):
        """Drop rows the platform's vLLM baseline cannot run.

        The baseline is the reference side of every row, and some of the small
        rows make it fault rather than raise (MetaX C550: an Xnack/ATU fault in
        ``chunk_kda_fwd_kernel_intra_token_parallel`` leaves the context
        unusable, so the fault cannot be caught and skipped per row).  The rows
        are therefore declared per vendor, and ``FG_KDA_BENCH_SKIP_SHAPES``
        (``B,T,H,K,V`` items, comma separated) adds to the list for a rerun.
        """
        skip = set(_BROKEN_BASELINE_SHAPES.get(base.vendor_name, ()))
        for item in os.environ.get("FG_KDA_BENCH_SKIP_SHAPES", "").split(","):
            fields = [f for f in item.replace("/", ",").split(",") if f.strip()]
            if len(fields) == 5:
                skip.add(tuple(int(f) for f in fields))
        if not skip:
            return shapes
        kept = [shape for shape in shapes if tuple(shape) not in skip]
        dropped = [shape for shape in shapes if tuple(shape) in skip]
        if dropped:
            print(
                f"chunk_kda benchmark: skipping {dropped} on {base.vendor_name} "
                "(the vLLM KDA baseline in this environment cannot run them)"
            )
        if not kept:
            pytest.skip("no KDA row has a runnable vLLM baseline on this device")
        return kept


class _ForwardBenchmark(_KdaBenchmark):
    def get_input_iter(self, dtype):
        for shape in self.shapes:
            q, k, v, g, beta = _chunk_inputs(shape, dtype, self.device)
            b, _, h = q.shape[0], q.shape[1], q.shape[2]
            kk, vv = shape[3], shape[4]
            h0 = torch.zeros(b, h, kk, vv, device=self.device, dtype=torch.float32)
            scale = _scale(shape)
            yield q, k, v, g, beta, scale, h0


class _GateBenchmark(_KdaBenchmark):
    def set_shapes(self, shape_file_path=None):
        # The gate kernel is elementwise over B*T*H*K; use the token count that
        # makes the launch overhead negligible.
        self.shapes = [(1, 32768, 8, 64, 64), (1, 8192, 8, 64, 64)]
        self.shape_desc = "B,T,H,K,V"

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            b, t, h, kk, _ = shape
            g4 = (2.0 * torch.randn(b, t, h, kk, device=self.device)).to(dtype)
            raw_beta = torch.randn(b, t, h, device=self.device).to(dtype)
            a_log = torch.log(torch.rand(h, device=self.device) * 15.0 + 1.0)
            yield g4, raw_beta, a_log


@pytest.mark.chunk_kda
def test_chunk_kda_fwd():
    kda = _vllm_kda()

    def _official(q, k, v, g, beta, scale, h0):
        return kda.chunk_kda_fwd(q, k, v, g, beta, scale, h0, False)

    def _gems(q, k, v, g, beta, scale, h0):
        return gems.chunk_kda_fwd(q, k, v, g, beta, scale, h0, False)

    bench = _ForwardBenchmark(
        op_name="chunk_kda_fwd",
        torch_op=_baseline_guard(_official),
        gems_op=_gems,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.run()


@pytest.mark.chunk_kda
def test_fused_kda_gate_beta():
    kda = _vllm_kda()
    beta_fn = getattr(kda, "_fused_kda_gate_beta", None)
    if beta_fn is None:
        pytest.skip("installed vLLM has no fused gate+beta kernel")

    bench = _GateBenchmark(
        op_name="fused_kda_gate_beta",
        torch_op=lambda g4, raw_beta, a_log: beta_fn(g4, raw_beta, a_log, None, -5.0),
        gems_op=lambda g4, raw_beta, a_log: gems.fused_kda_gate_beta(
            g4, raw_beta, a_log, None, -5.0
        ),
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.run()
