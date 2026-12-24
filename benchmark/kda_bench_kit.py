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

"""Shared plumbing for the per-operator KDA benchmark files.

vLLM keeps the KDA entry points in a different module on every release, and the
four FlagGems surfaces have different calling conventions, so each operator has
its own ``benchmark/test_<op>.py`` file.  This module holds the pieces those
files share: the vLLM entry-point resolver, the input builders, the production
shape table and the ``base.Benchmark`` subclasses.

Shape provenance: ``[1, 8192, 8, 64, 64]`` is the GLM-5.3-Flash per-rank
prefill block (TP16-sharded 8 heads of a 128-head model, K=V=64), and the other
rows are the neighbouring tiles the production profiles exercise
(``kernel_details.csv`` in the per-rank baselines): a K=V=128 tile, two shorter
sequences and the 32-head EP-sharded variant.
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

# Ascend 910B rows for the plain, cumulative-gated and fused-gate forward
# benchmarks.  Compare against the Huawei vLLM-Ascend implementation that runs
# on this NPU, on large prefills where both baselines produce finite outputs;
# the 64/256-token and K=V=128, T=512 tiny rows are intentionally omitted there.
_ASCEND_FWD_CUMG_SHAPES = (
    (1, 8192, 8, 64, 64),
    (1, 16384, 8, 64, 64),
    (1, 4096, 8, 64, 64),
    (1, 2048, 8, 64, 64),
    (1, 8192, 32, 64, 64),
    (1, 4096, 8, 128, 128),
    (1, 8192, 8, 128, 128),
)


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
    # vLLM 0.30 model-level KDA modules: the Kimi-K3 vendor copy the MetaX /
    # Hygon images still ship before the FLA package split.  Kept last so the
    # newer package paths above keep priority wherever they both import.
    "vllm.models.kimi_k3.nvidia.kda",
    "vllm.models.kimi_k3.amd.kda",
    "vllm.models.kimi_k3.common.kda",
)

# A package entry may lag behind the concrete modules across vLLM releases, so
# follow the package with the submodules that actually hold the entry points.
_VLLM_KDA_SUBMODULES = ("chunk", "fused_recurrent", "chunk_intra")

FG_CHUNK = 16
OFFICIAL_CHUNK = 64
RCP_LN2 = 1.4426950408889634

# The merged MUSA entries take 32-token chunks when the token axis divides
# evenly; the generic cumulative-g implementation keeps the reference 16-token
# layout, so only follow the wide-chunk rule when this build resolves to MUSA.
_MUSA_CUMULATIVE_G = "mthreads" in getattr(
    gems.chunk_kda_fwd_with_cumulative_g, "__module__", ""
)


# Every entry is also a perf entry of the six-platform matrix (NVIDIA, Ascend,
# Hygon, MetaX, MThreads, T-Head).  A backend with no tuned KDA implementation
# runs the generic Triton fallback from ``flaggems_vllm.ops.FLA``; that path
# still has to be correct (tests/test_FLA/test_chunk_kda.py covers it), but
# timing the fallback against a vendor kernel or an H100 baseline measures the
# fallback, not the platform, so the performance table is skipped there instead
# of being scored.
_PERF_TRACKED_VENDORS = frozenset(
    {"nvidia", "ascend", "hygon", "metax", "mthreads", "thead"}
)


def _fg_chunk(t_len: int) -> int:
    """Chunk width the FlagGems cumulative-g entry expects for this device."""
    if _MUSA_CUMULATIVE_G:
        return 32 if t_len % 32 == 0 else FG_CHUNK
    return FG_CHUNK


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


_HAS_VLLM_KDA = None


class _AscendVllmKda:
    """Expose vLLM-Ascend's KDA path with vLLM's cross-vendor spellings.

    On Ascend the generic vLLM FLA modules either do not apply or cannot emit
    kernel details with torch_npu's profiler.  The shipped Huawei path lives in
    ``vllm_ascend.ops.triton.kda``.  Keep this adapter in the benchmark so the
    Ascend rows are compared with the implementation that actually serves the
    model on NPU, rather than with the H100 latency ruler in ``base.py``.
    """

    def __init__(self):
        import vllm_ascend.ops.triton.kda.kda as va

        self._va = va

    def __repr__(self):
        return "<vllm-ascend KDA from vllm_ascend.ops.triton.kda.kda>"

    def get(self, name, default=None):
        return getattr(self, name, default)

    def chunk_kda_fwd(
        self,
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens=None,
    ):
        return self._va.chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
        )

    chunk_kda = chunk_kda_fwd

    def _chunk_kda_fwd_with_cumulative_g(
        self,
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens=None,
        chunk_size=OFFICIAL_CHUNK,
    ):
        """Huawei's chunk-KDA core with the caller's cumulative gate.

        ``vllm_ascend``'s public ``chunk_kda`` always runs
        ``chunk_local_cumsum`` first.  This entry point receives the already
        cumulative, log2-scaled gate, so mirror the remaining calls from
        ``vllm_ascend.ops.triton.kda.kda.chunk_kda_fwd`` without repeating the
        cumsum.  The normalisation, intra-chunk matrices, triangular solve,
        state scan and output are all Huawei's own Triton kernels.
        """
        va = self._va
        if cu_seqlens is not None:
            raise NotImplementedError("dense benchmark rows only")
        if chunk_size != OFFICIAL_CHUNK:
            raise ValueError(f"vLLM-Ascend uses {OFFICIAL_CHUNK}-token chunks")
        q = va.l2norm_fwd(q.contiguous(), use_tiled_kernel=True)
        k = va.l2norm_fwd(k.contiguous(), use_tiled_kernel=True)
        v = v.contiguous()
        beta = beta.contiguous()
        g = g.contiguous()
        initial_state = initial_state.contiguous()
        a, aqk = va.chunk_kda_scaled_dot_kkt_fwd(
            q=q,
            k=k,
            gk=g,
            beta=beta,
            scale=scale,
            cu_seqlens=None,
            chunk_indices=None,
            chunk_size=va.FLA_CHUNK_SIZE,
            output_dtype=torch.float32,
        )
        a = va.solve_tril_kda(
            A=a,
            cu_seqlens=None,
            chunk_indices=None,
            output_dtype=k.dtype,
        )
        w, u, _, kg = va.recompute_w_u_fwd(
            k=k,
            v=v,
            beta=beta,
            A=a,
            gk=g,
            cu_seqlens=None,
            chunk_indices=None,
        )
        h, v_new, final_state = va.chunk_gated_delta_rule_fwd_h_kda(
            k=kg,
            w=w,
            u=u,
            gk=g,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=None,
            chunk_indices=None,
            chunk_offsets=None,
        )
        o = va.chunk_gla_fwd_o_gk(
            q=q,
            v=v_new,
            g=g,
            A=aqk,
            h=h,
            o=v,
            scale=scale,
            cu_seqlens=None,
            chunk_indices=None,
            chunk_size=va.FLA_CHUNK_SIZE,
        )
        return o, final_state

    chunk_kda_fwd_with_cumulative_g = _chunk_kda_fwd_with_cumulative_g

    def chunk_kda_with_fused_gate_fwd(
        self,
        q,
        k,
        v,
        raw_g,
        raw_beta,
        a_log,
        g_bias,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens=None,
        lower_bound=-5.0,
    ):
        # vLLM-Ascend's fused-gate entry expands the bounded gate on the host
        # and expects the caller to have applied the beta sigmoid.
        return self._va.chunk_kda_with_fused_gate(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g,
            beta=torch.sigmoid(raw_beta),
            A_log=a_log,
            g_bias=g_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
            safe_gate=True,
            lower_bound=lower_bound,
        )

    def fused_kda_gate(self, g, A, head_k_dim, g_bias=None, beta=1.0, threshold=20.0):
        return self._va.fused_kda_gate(
            g, A, head_k_dim, g_bias=g_bias, beta=beta, threshold=threshold
        )

    def _fused_kda_gate_beta(self, g, raw_beta, a_log, g_bias=None, lower_bound=-5.0):
        # The Triton fallback has separate bounded-gate and beta primitives;
        # this is the pair a model layer executes on this Huawei stack.
        gate = self._va.apply_kda_gate(
            g, a_log, g_bias, safe_gate=True, lower_bound=lower_bound
        )
        return gate, torch.sigmoid(raw_beta)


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
    global _HAS_VLLM_KDA
    if base.vendor_name == "ascend":
        try:
            kda = _AscendVllmKda()
        except Exception as exc:  # noqa: BLE001
            print(
                "chunk_kda benchmark: vLLM-Ascend KDA import failed "
                f"({type(exc).__name__}: {exc}); recording FlagGems latency only"
            )
            _HAS_VLLM_KDA = False
            return None
        _HAS_VLLM_KDA = True
        return kda
    found = []
    seen = []
    errors = []
    for name in _VLLM_KDA_MODULES:
        for candidate in (name,) + tuple(
            f"{name}.{sub}" for sub in _VLLM_KDA_SUBMODULES
        ):
            try:
                module = importlib.import_module(candidate)
            except Exception as exc:  # noqa: BLE001
                # Keep looking, but remember why a candidate was rejected: a
                # silently swallowed ImportError is how the C550 image spent a
                # whole round looking like "vLLM has no KDA at all".
                errors.append(f"{candidate}: {type(exc).__name__}: {exc}")
                continue
            seen.append(candidate)
            if any(hasattr(module, attr) for attr in required):
                found.append(module)
    _HAS_VLLM_KDA = bool(found)
    if found:
        return _VllmKdaNamespace(found)
    # A vendor image may ship an older vLLM without the KDA entry points (the
    # C550 images still install vLLM 0.30).  That is not a reason to drop the
    # operator: the FlagGems kernel is still timed and compared against the
    # H100 --base-data ruler when one is supplied.  Returning None lets each
    # case fall back to a latency-only measurement instead of skipping.
    detail = (
        f"vLLM KDA modules imported but expose none of {required}: {seen}"
        if seen
        else "no vLLM KDA module in this environment"
    )
    if errors:
        detail += f" (import errors: {'; '.join(errors[:6])})"
    print(f"chunk_kda benchmark: {detail}; recording FlagGems latency only")
    return None


GEMS_ONLY = os.environ.get("FG_KDA_GEMS_ONLY", "").strip().lower() in (
    "1",
    "true",
    "yes",
)


def _kda_entry(kda, *names):
    """Resolve the first KDA entry point that the installed vLLM exposes.

    ``kda`` is either a plain module or the ``_VllmKdaNamespace`` aggregate, and
    older vLLM builds name the same op differently (``chunk_kda_fwd`` vs
    ``_chunk_kda_fwd_with_cumulative_g``) or omit it entirely, so touching it
    with ``kda.get`` raises ``AttributeError`` on plain modules.
    """

    if kda is None:
        return None
    for name in names:
        getter = getattr(kda, "get", None)
        entry = getter(name) if callable(getter) else None
        if entry is not None:
            return entry
        entry = getattr(kda, name, None)
        if entry is not None:
            return entry
    # Degrade to a FlagGems-only row instead of skipping: a vendor image may
    # import one KDA module but still lack this particular entry point (e.g.
    # the MetaX 0.30 build has chunk_kda_fwd but no cumulative-g kernel), and
    # ``benchmark/base.py`` falls back to the H100 ruler for that row.
    return None


def _reference(fn):
    """Return the vLLM baseline, or ``None`` when only FlagGems is wanted.

    A reference kernel that cannot even be compiled or launched on a device says
    nothing about the FlagGems implementation: MetaX C550, for example, rejects
    the ``maca.shfl.sync`` op emitted by vLLM's own
    ``chunk_kda_fwd_kernel_intra_sub_chunk`` with
    ``Internal Triton mlir opt error: custom op 'maca.shfl.sync' is unknown``.

    Such a failure must not skip the entry point: ``benchmark/base.py``
    classifies it per case (``_vendor_native_unavailable`` /
    ``_vendor_signature_mismatch``) and drops the baseline while still timing
    and printing the FlagGems latency of that row.  ``FG_KDA_GEMS_ONLY=1`` drops
    the reference up front for devices whose vLLM baseline cannot run at all.
    """

    if GEMS_ONLY:
        return None
    return fn


def _chunk_cumsum(x, chunk):
    """Chunk-local cumulative sum in float32, ``x`` is [B, T, H*D]."""
    b, t = x.shape[0], x.shape[1]
    d = x[0, 0].numel()
    x = x.reshape(b, t, d)
    xf = x.float()
    out = torch.empty_like(xf)
    for start in range(0, t, chunk):
        end = min(start + chunk, t)
        out[:, start:end] = xf[:, start:end].cumsum(dim=1)
    return out.reshape(b, t, d)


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


# Rows whose vLLM baseline cannot run, or cannot produce a meaningful latency,
# on a given vendor.  Both cases are undetectable per row at run time: MetaX C550
# first raises ``OutOfResources`` (its intra kernel asks for more than the 64 KB
# of shared memory) and then faults the device context with an Xnack/ATU error,
# and Ascend 910B's vLLM 0.24 baseline returns non-finite values for the 64-token
# row.  Such a row is therefore replaced by the closest tile that vendor's
# baseline can run -- measured by probing the baseline directly on each vendor --
# and the substitution is printed above the table.
_BASELINE_SHAPE_SUBSTITUTES = {
    # K=128 needs 72 KB of shared memory in vLLM 0.32's intra kernel, above the
    # 64 KB the C550 exposes, so the K=V=128 rows move to the neighbouring
    # K=V=64 tiles instead (one longer and one shorter prefill).
    "metax": {
        (1, 8192, 8, 128, 128): (1, 16384, 8, 64, 64),
        (1, 512, 8, 128, 128): (1, 1024, 8, 64, 64),
    },
    # Ascend 910B: the 64-token row is non-finite in the vLLM 0.24 baseline
    # (measured on 910B4-1 for fp16 and bf16 with a zeroed initial state); the
    # 256-token row runs.
    "ascend": {
        (1, 64, 8, 64, 64): (1, 256, 8, 64, 64),
    },
}


class KdaBenchmark(base.Benchmark):
    """Rows come from the ``chunk_kda`` block of ``benchmark/core_shapes.yaml``."""

    _ascend_shapes = None

    def run(self):
        self._prepare_row_source()
        return super().run()

    def _prepare_row_source(self):
        """Pick the reference row for this backend before any timing happens."""
        # Enflame tracks chunk_kda_fwd and fused_kda_gate_beta without the
        # generic fallback path; the focused tests gate their own baseline.
        if base.vendor_name == "enflame" and self.op_name in (
            "chunk_kda_fwd",
            "fused_kda_gate_beta",
        ):
            return
        if base.vendor_name not in _PERF_TRACKED_VENDORS:
            pytest.skip(
                f"{base.vendor_name} runs the generic Triton KDA implementation;"
                " its performance is not tracked"
            )

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)
        # A --shape_file without a ``chunk_kda`` block loads the generic default
        # rows, which mean nothing for this operator; fall back to the
        # production tiles instead of benchmarking (1024**3,) here.
        if not self.shapes or list(self.shapes) == list(base.Benchmark.DEFAULT_SHAPES):
            self.shapes = KDA_SHAPES
            self.shape_desc = "B,T,H,K,V"
        self.shapes = self._vendor_shapes(self.shapes)

    def _vendor_shapes(self, shapes):
        """Replace rows the platform's vLLM baseline cannot run.

        The baseline is the reference side of every row, so a row whose baseline
        faults (MetaX C550) or returns non-finite values (Ascend 910B) has to be
        substituted before the table is built; see ``_BASELINE_SHAPE_SUBSTITUTES``.
        ``FG_KDA_BENCH_SKIP_SHAPES`` (``B,T,H,K,V`` items, comma separated) still
        drops rows outright for a one-off rerun.
        """
        if base.vendor_name == "ascend" and self._ascend_shapes is not None:
            shapes = self._ascend_shapes
            print(f"chunk_kda benchmark: using Ascend 910B rows {list(shapes)}")
        substitutes = _BASELINE_SHAPE_SUBSTITUTES.get(base.vendor_name, {})
        if _HAS_VLLM_KDA is False:
            # No vendor baseline exists to substitute for; the H100 ruler
            # covers the production tiles directly.
            substitutes = {}
        if os.environ.get("FGV_BASELINE_SOURCE", "").strip().lower() in (
            "nvidia",
            "nv",
            "h100",
        ):
            # The substitutions exist because the *vendor* baseline cannot run
            # those rows (shared-memory limit, non-finite values); the H100 ruler
            # has no such limitation, and the H100 baseline table carries no
            # entries for the substituted tiles.  Keep the production tiles.
            substitutes = {}
        resolved = []
        swapped = []
        for shape in shapes:
            shape = tuple(shape)
            target = substitutes.get(shape)
            if target is not None:
                swapped.append((shape, target))
                shape = target
            resolved.append(shape)
        dropped = []
        for item in os.environ.get("FG_KDA_BENCH_SKIP_SHAPES", "").split(","):
            fields = [f for f in item.replace("/", ",").split(",") if f.strip()]
            if len(fields) == 5:
                dropped.append(tuple(int(f) for f in fields))
        if dropped:
            resolved = [shape for shape in resolved if shape not in dropped]
        if swapped:
            print(
                f"chunk_kda benchmark: the {base.vendor_name} vLLM baseline cannot"
                f" run {[source for source, _ in swapped]}; benchmarking"
                f" {[target for _, target in swapped]} instead"
            )
        if dropped:
            print(f"chunk_kda benchmark: skipping {dropped} (FG_KDA_BENCH_SKIP_SHAPES)")
        if not resolved:
            pytest.skip("no KDA row has a runnable vLLM baseline on this device")
        return resolved


class ForwardBenchmark(KdaBenchmark):
    _ascend_shapes = _ASCEND_FWD_CUMG_SHAPES

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            q, k, v, g, beta = _chunk_inputs(shape, dtype, self.device)
            b, _, h = q.shape[0], q.shape[1], q.shape[2]
            kk, vv = shape[3], shape[4]
            h0 = torch.zeros(b, h, kk, vv, device=self.device, dtype=torch.float32)
            scale = _scale(shape)
            yield q, k, v, g, beta, scale, h0


class CumulativeBenchmark(KdaBenchmark):
    _ascend_shapes = _ASCEND_FWD_CUMG_SHAPES

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            q, k, v, gate, beta = _chunk_inputs(shape, dtype, self.device)
            b, _, h = gate.shape[0], gate.shape[1], gate.shape[2]
            t = gate.shape[1]
            kk, vv = shape[3], shape[4]
            gate = gate.reshape(b, t, h * kk)
            g64 = _chunk_cumsum(gate, OFFICIAL_CHUNK) * RCP_LN2
            g16 = _chunk_cumsum(gate, _fg_chunk(t)) * RCP_LN2
            h0 = torch.zeros(b, h, kk, vv, device=self.device, dtype=torch.float32)
            scale = _scale(shape)
            yield q, k, v, g64, g16, beta, scale, h0


class FusedGateBenchmark(KdaBenchmark):
    _ascend_shapes = _ASCEND_FWD_CUMG_SHAPES

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            q, k, v, _, _ = _chunk_inputs(shape, dtype, self.device)
            b, t, h, kk, _ = shape
            raw_g = (2.0 * torch.randn(b, t, h, kk, device=self.device)).to(dtype)
            raw_beta = torch.randn(b, t, h, device=self.device).to(dtype)
            a_log = torch.log(torch.rand(h, device=self.device) * 15.0 + 1.0)
            g_bias = (torch.randn(h, kk, device=self.device) * 0.1).to(torch.float32)
            vv = shape[4]
            h0 = torch.zeros(b, h, kk, vv, device=self.device, dtype=torch.float32)
            yield q, k, v, raw_g, raw_beta, a_log, g_bias, _scale(shape), h0


class GateBenchmark(KdaBenchmark):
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
