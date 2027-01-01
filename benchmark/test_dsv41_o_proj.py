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

"""dsv41_o_proj (wo_a part): vendor-native baseline first, H800 records as fallback.

Every supported platform times the FlagGems op; what differs is the reference.

NVIDIA with FP8 tensor cores (compute capability 8.9+): the native baseline is
vLLM's ``deep_gemm_fp8_o_proj`` (Hopper only). Both sides run inverse RoPE +
FP8 quant + grouped FP8 GEMM; wo_b is an identity callback on the vLLM side,
so only the wo_a stage is timed. Small batches take one kernel launch and
large ones two; see ``dsv41_o_proj``.

Hygon: no matching native path. vllm_hcu (HYGON-AI/vllm-plugin-das) runs this
projection in BF16 without quantization, and its FP8 branch is unreachable on
the ROCm-type HCU platform. Ascend, MThreads and T-Head PPU compare the timed
per-128 FP8 weight workload to the H800 record supplied with ``--base-data``.
Use ``--mode kernel --warmup 25 --iter 100`` for its no-graph median protocol.

vLLM's op JIT-compiles its DeepGEMM kernels on first use, so importability is
not enough: ``_get_baseline_op`` probes it with a tiny call, and reports no
baseline when vLLM is missing or the launch fails (e.g. the DeepGEMM JIT
cannot compile against the installed CUDA toolkit). Without a native baseline
only the FlagGems latency is measured, and with ``--base-data`` the harness
compares it against the recorded H800 vLLM baseline, normalized by this chip's
hardware scaling factor::

    vs_base = (base_ms / latency_gems) / factor

Inputs are the same FP8 tensors on every platform, so the shapes match that
baseline.

Also run ``--mode operator``: it counts the CPU launch time the default mode
partly hides.
"""

import importlib
import inspect
import math
import os
import types

import pytest
import torch
import triton

import flaggems_vllm

from . import base

OP_NAME = "dsv41_o_proj"
VENDOR = flaggems_vllm.vendor_name

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
QUANT_BLOCK = 128
NOPE_DIM, ROPE_DIM = 448, 64
HEAD_DIM = NOPE_DIM + ROPE_DIM
MAX_POSITION = 8192


def is_hopper():
    if VENDOR != "nvidia" or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] == 9


def is_fp8_nvidia():
    if VENDOR != "nvidia" or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() >= (8, 9)


HOPPER = is_hopper()
FP8_GPU = is_fp8_nvidia()
ASCEND = VENDOR == "ascend" and torch.npu.is_available()
HYGON = VENDOR == "hygon" and torch.cuda.is_available()
METAX = VENDOR == "metax" and torch.cuda.is_available()
MTHREADS = VENDOR == "mthreads" and torch.musa.is_available()
THEAD = VENDOR == "thead" and torch.cuda.is_available()
SUPPORTED = (
    FP8_GPU or ASCEND or HYGON or METAX or MTHREADS or THEAD or VENDOR == "enflame"
)


def _deep_gemm_jit_available():
    # vLLM's bundled DeepGEMM JIT-compiles its kernels with nvcc on first use
    # (deep_jit::CUDA::find_cuda_toolkit), so a working CUDA toolkit is required
    # in addition to a supported GPU. Images that ship only the driver and CUDA
    # runtime have no nvcc, and every deep_gemm call then fails at launch time.
    nvcc = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc")
    return os.path.isfile(nvcc) and os.access(nvcc, os.X_OK)


HAS_VLLM = False
if HOPPER:
    try:
        from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj
        from vllm.utils.deep_gemm import is_deep_gemm_supported

        HAS_VLLM = is_deep_gemm_supported() and _deep_gemm_jit_available()
    except ImportError:
        pass


def _make_cos_sin_cache(device):
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, ROPE_DIM, 2, dtype=torch.float32) / ROPE_DIM)
    )
    freqs = torch.outer(torch.arange(MAX_POSITION, dtype=torch.float32), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(device)


def _per_block_cast_to_fp8(w):
    n, k = w.shape
    wb = w.float().view(n // QUANT_BLOCK, QUANT_BLOCK, k // QUANT_BLOCK, QUANT_BLOCK)
    scale = wb.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-4) / FP8_MAX
    q = (wb / scale).to(torch.float8_e4m3fn).view(n, k)
    return q, scale.view(n // QUANT_BLOCK, k // QUANT_BLOCK)


def _make_inputs(num_tokens, n_groups, hpg, rank, device, seed=0, *, bf16_weight=False):
    torch.manual_seed(seed)
    k = hpg * HEAD_DIM
    attn_out = torch.randn(
        num_tokens, n_groups * hpg, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    pos = torch.randint(0, MAX_POSITION, (num_tokens,), device=device)
    csc = _make_cos_sin_cache(device)
    weight_device = "cpu" if ASCEND and not bf16_weight else device
    weight = torch.randn(n_groups * rank, k, device=weight_device) / math.sqrt(k)
    if bf16_weight:
        return (
            attn_out,
            pos,
            csc,
            weight.to(torch.bfloat16).view(n_groups, rank, k),
            None,
        )
    w, ws = _per_block_cast_to_fp8(weight)
    if ASCEND:
        # The 910B cannot cast to E4M3. Transfer the encoded payload as bytes.
        w = w.view(torch.uint8).to(device).view(torch.float8_e4m3fn)
        ws = ws.to(device)
    return (
        attn_out,
        pos,
        csc,
        w.view(n_groups, rank, k),
        ws.view(n_groups, rank // QUANT_BLOCK, k // QUANT_BLOCK),
    )


def _vllm_wrapper(attn_out, pos, csc, w3, ws3):
    g, rank, k = w3.shape
    wo_a = types.SimpleNamespace(weight=w3, weight_scale_inv=ws3)
    # Identity wo_b: both sides allocate and return z, nothing else is timed.
    return deep_gemm_fp8_o_proj(
        attn_out,
        pos,
        csc,
        wo_a,
        lambda flat: flat,
        n_groups=g,
        heads_per_group=k // HEAD_DIM,
        nope_dim=NOPE_DIM,
        rope_dim=ROPE_DIM,
        o_lora_rank=rank,
        einsum_recipe=(1, 128, 128),
        tma_aligned_scales=False,
    )


def _gems_wrapper(attn_out, pos, csc, w3, ws3):
    g, rank, k = w3.shape
    return flaggems_vllm.dsv41_o_proj(
        attn_out,
        pos,
        csc,
        w3,
        ws3,
        n_groups=g,
        heads_per_group=k // HEAD_DIM,
        o_lora_rank=rank,
    )


def _get_baseline_op():
    """vLLM is the NVIDIA-native baseline; None when it cannot run.

    Importability is not enough: the DeepGEMM path compiles its kernels with
    nvcc on first use, and a mismatch between the installed vLLM / deep_gemm /
    CUDA toolkit makes that compile fail. Probe with a tiny call -- a failure
    here means "no usable native baseline", and the harness falls back to the
    recorded H800 baseline from ``--base-data``.
    """
    if METAX or not HAS_VLLM:
        return None
    try:
        # Probe with the smallest benchmarked shape: tokens=1, (8, 8, 1024).
        inputs = _make_inputs(1, 8, 8, 1024, flaggems_vllm.device)
        _vllm_wrapper(*inputs)
        torch.cuda.synchronize()
    except Exception:
        return None
    return _vllm_wrapper


def _default_vllm_launch_pdl(monkeypatch):
    """Give vLLM's quant kernel a ``launch_pdl`` default so it can always launch.

    ``_fused_inv_rope_fp8_quant_per_head`` declares ``launch_pdl: tl.constexpr``
    with no default, and vLLM passes it only when
    ``current_platform.is_arch_support_pdl()`` is true -- a live CUDA context is
    needed for that check and every exception in it becomes False. Where it is
    false the Triton binder is left without the argument and the launch raises
    TypeError, so the vLLM reference cannot run at all; the FlagOS CI image does
    that on H800. Default it to False without touching the kernel code; a stack
    that does pass ``launch_pdl=True`` still gets PDL. Same fix as
    ``benchmark/test_fused_inv_rope_fp8_quant.py``'s MUSA baseline, and pytest
    restores the original kernel afterwards, including on failure.
    """
    module = importlib.import_module(
        "vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant"
    )
    kernel_name = "_fused_inv_rope_fp8_quant_per_head"
    kernel = getattr(module, kernel_name, None)
    if kernel is None:
        return
    params = inspect.signature(kernel.fn).parameters
    pdl = params.get("launch_pdl")
    if pdl is None or pdl.default is not inspect.Parameter.empty:
        return
    if (
        next(reversed(params)) != "launch_pdl"
        or pdl.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
    ):
        raise RuntimeError("unsupported vLLM launch_pdl signature")

    fn = kernel.fn
    adapted_fn = types.FunctionType(
        fn.__code__, fn.__globals__, fn.__name__, (False,), fn.__closure__
    )
    adapted_fn.__annotations__ = fn.__annotations__.copy()
    adapted_fn.__module__ = fn.__module__
    adapted_fn.__qualname__ = fn.__qualname__
    adapted_kernel = triton.jit(
        adapted_fn,
        do_not_specialize=kernel.do_not_specialize,
        do_not_specialize_on_alignment=kernel.do_not_specialize_on_alignment,
        version=kernel.version,
        debug=kernel.debug,
        noinline=kernel.noinline,
        launch_metadata=kernel.launch_metadata,
    )
    monkeypatch.setattr(module, kernel_name, adapted_kernel)


class Dsv41OProjBenchmark(base.Benchmark):
    """Shape = (num_tokens, n_groups, heads_per_group, o_lora_rank)."""

    BASELINE_METRICS = ("latency_base", "speedup")
    DEFAULT_METRICS = base.consts.DEFAULT_METRICS[:] + ["tflops"]

    def __init__(self, *, bf16_weight=False):
        self.bf16_weight = bf16_weight
        super().__init__(
            OP_NAME, None if bf16_weight else _get_baseline_op(), [torch.bfloat16]
        )
        if self.torch_op is None:
            # No usable native baseline: report the FlagGems latency only;
            # --base-data still adds the normalized vs-base speedup.
            self.metrics = [
                metric for metric in self.metrics if metric not in self.BASELINE_METRICS
            ]
            self.to_bench_metrics = self.metrics
        # Hygon's BW1000 has no FP8 compute: an FP8 wo_a runs in INT8 there, so
        # tensor-bound vs-base points are normalized by the INT8 peak, not BF16.
        self.scaling_dtype = (
            torch.int8 if (HYGON or METAX) and not bf16_weight else None
        )
        if ASCEND:
            self.scaling_dtype = torch.bfloat16
        elif MTHREADS:
            self.scaling_dtype = torch.float8_e4m3fn
        self.set_gems(_gems_wrapper)

    def set_more_shapes(self):
        tokens = (1, 4, 8, 16, 32, 64, 96, 128, 512, 2048, 8192, 16384)
        groups = ((8, 8, 1024), (16, 8, 1024), (2, 8, 1024))
        return [(t, g, h, r) for (g, h, r) in groups for t in tokens]

    def get_input_iter(self, cur_dtype):
        del cur_dtype
        device = flaggems_vllm.device
        for t, g, h, r in self.shapes:
            inputs = _make_inputs(t, g, h, r, device, bf16_weight=self.bf16_weight)
            # Compile / tune outside the timed region. On Hygon the gems call
            # also builds the cached INT8 weight.
            if self.torch_op is not None:
                self.torch_op(*inputs)
            self.gems_op(*inputs)
            flaggems_vllm.runtime.torch_device_fn.synchronize()
            yield inputs

    def get_latency(self, op, *args, **kwargs):
        if ASCEND and base.Config.mode == base.consts.BenchMode.KERNEL:
            # The H800 record measures elapsed device time. The two prefill
            # streams overlap, so summing individual kernel durations overcounts.
            return triton.testing.do_bench(
                lambda: op(*args, **kwargs),
                warmup=base.Config.warm_up,
                rep=base.Config.repetition,
                return_mode="median",
            )
        return super().get_latency(op, *args, **kwargs)

    def get_tflops(self, op, *args, **kwargs):
        attn_out, _, _, w3, _ = args
        g, n, k = w3.shape
        return 2.0 * attn_out.shape[0] * g * n * k


@pytest.mark.dsv41_o_proj
@pytest.mark.skipif(
    not SUPPORTED,
    reason="requires an NVIDIA GPU with FP8 tensor cores (compute capability "
    "8.9+), Ascend NPU, Hygon DCU, MetaX, MThreads GPU or T-Head PPU",
)
def test_perf_dsv41_o_proj(monkeypatch):
    if HAS_VLLM:
        # Give vLLM's quant kernel a launch_pdl default so the baseline can
        # launch where the PDL platform check needs a live CUDA context.
        _default_vllm_launch_pdl(monkeypatch)
    bench = Dsv41OProjBenchmark()
    bench.run()


@pytest.mark.dsv41_o_proj
@pytest.mark.skipif(not METAX, reason="requires MetaX")
def test_perf_dsv41_o_proj_metax_bf16():
    Dsv41OProjBenchmark(bf16_weight=True).run()
