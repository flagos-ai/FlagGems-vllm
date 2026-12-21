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

"""Paired TP benchmark using the repository shape/metric/reporting framework.

Each iteration uses the maximum latency across ranks. The benchmark averages
those samples within each round and then averages five independent rounds.
Inputs are seeded synthetic tensors. --warmup/--iter are counts.
"""

import hashlib
import inspect
import json
import os
import statistics
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
import triton
import triton.language as tl

import flaggems_vllm
from tests.test_megapreattention import (
    Output,
    logical_ascend_cache,
    make_ascend_cache,
    run_distributed,
)

from . import base
from .conftest import Config, vendor_name


class NativeWindow:
    """Library AG/GEMM + original vLLM projection method + native cache op.

    The text baseline enables vLLM's own fast fused norm/RoPE/gate path.
    Multimodal checks use its original non-fused MRoPE path instead.
    """

    def __init__(self, inputs, rope, *, edge=False):
        from vllm import _custom_ops
        from vllm.model_executor.layers.layernorm import GemmaRMSNorm
        from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

        symm.enable_symm_mem_for_group(inputs.group.group_name)
        qnorm = SimpleNamespace(
            weight=inputs.q_norm, variance_epsilon=inputs.config.eps
        )
        knorm = SimpleNamespace(
            weight=inputs.k_norm, variance_epsilon=inputs.config.eps
        )
        qnorm_call = lambda x: GemmaRMSNorm.forward_native(qnorm, x)
        knorm_call = lambda x: GemmaRMSNorm.forward_native(knorm, x)
        # The projection method reads .weight even for its fused fast path.
        qnorm_call.weight, qnorm_call.variance_epsilon = (
            inputs.q_norm,
            inputs.config.eps,
        )
        knorm_call.weight, knorm_call.variance_epsilon = (
            inputs.k_norm,
            inputs.config.eps,
        )
        self.context = SimpleNamespace(
            use_fused_qk_norm_rope_gate=not edge,
            attn_output_gate=True,
            q_size=inputs.config.q_size,
            kv_size=inputs.config.kv_size,
            num_heads=inputs.config.num_q_heads,
            num_kv_heads=inputs.config.num_kv_heads,
            head_dim=inputs.config.head_dim,
            q_norm=qnorm_call,
            k_norm=knorm_call,
            rotary_emb=rope,
        )
        self.method, self.cache_op = (
            Qwen3NextAttention._project_qkv_gate,
            _custom_ops.reshape_and_cache_flash,
        )
        self.scale = inputs.scale
        self.group_name = inputs.group.group_name
        self.post = torch.compile(self._postprocess, fullgraph=True, dynamic=False)
        self.source_evidence = {
            "projection_method_sha256": hashlib.sha256(
                inspect.getsource(self.method).encode()
            ).hexdigest(),
            "projection_file": inspect.getfile(self.method),
            "text_fused_path": not edge,
            "cache_op": "vllm._custom_ops.reshape_and_cache_flash",
            "communication_gemm": "torch.ops.symm_mem.fused_all_gather_matmul.default",
            "compile": "fullgraph=True,dynamic=False; postprocessing only",
        }

    def _postprocess(self, qkv, positions, cache, slots):
        q, k, v, gate = self.method(self.context, qkv, positions)
        key_cache, value_cache = cache.transpose(1, 2).split(
            self.context.head_dim, dim=-1
        )
        self.cache_op(
            k.view(-1, self.context.num_kv_heads, self.context.head_dim),
            v.view(-1, self.context.num_kv_heads, self.context.head_dim),
            key_cache,
            value_cache,
            slots,
            "auto",
            self.scale,
            self.scale,
        )
        return (
            q,
            k,
            v,
            gate.view(q.shape[0], self.context.num_heads, self.context.head_dim),
        )

    def __call__(self, inputs):
        gathered, products = torch.ops.symm_mem.fused_all_gather_matmul.default(
            inputs.hidden, [inputs.weight.t()], 0, self.group_name
        )
        values = self.post(
            products[0], inputs.positions, inputs.cache, inputs.slots.contiguous()
        )
        return Output(*values, (gathered, products[0]))


@triton.jit
def _store_kv(
    key,
    value,
    cache,
    slots,
    K_WIDTH: tl.constexpr,
    V_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + token)
    d = tl.arange(0, triton.next_power_of_2(K_WIDTH))
    # Cache layout is [blocks, heads, block_size, 2 * head_dim].
    target = (
        (slot // BLOCK_SIZE) * BLOCK_SIZE * K_WIDTH * 2
        + (d // 256) * BLOCK_SIZE * 512
        + (slot % BLOCK_SIZE) * 512
        + d % 256
    )
    valid = (d < K_WIDTH) & (slot >= 0)
    k = tl.load(key + token * K_WIDTH + d, valid, other=0)
    v = tl.load(value + token * V_STRIDE + d, valid, other=0)
    tl.store(cache + target, k, valid)
    tl.store(cache + target + 256, v, valid)


PPU_SPLIT_BASELINE = (
    "SymmMem projection + Q/K copies + separate RMSNorm, MRoPE, KV store"
)


class SplitWindow:
    """Split baseline for the contiguous PPU performance workload."""

    def __init__(self, inputs, rope):
        self.group_name = inputs.group.group_name
        symm.enable_symm_mem_for_group(self.group_name)
        self.axis_map = None
        if inputs.config.mrope_mode == "interleaved":
            self.axis_map = torch.tensor(
                rope.mrope_dim[: inputs.config.rotary_dim // 2],
                device=inputs.hidden.device,
                dtype=torch.int32,
            )

    def __call__(self, inputs):
        c = inputs.config
        tokens = inputs.positions.shape[1]
        _, (qkv,) = torch.ops.symm_mem.fused_all_gather_matmul(
            inputs.hidden, [inputs.weight.t()], 0, self.group_name
        )
        qgate, key, value = qkv.split((2 * c.q_size, c.kv_size, c.kv_size), dim=-1)
        query, gate = qgate.view(tokens, c.num_q_heads, 2 * c.head_dim).chunk(2, dim=-1)
        query = flaggems_vllm.gemma_rms_norm(
            query.contiguous().view(-1, c.head_dim), inputs.q_norm, c.eps
        ).view(tokens, c.q_size)
        key = flaggems_vllm.gemma_rms_norm(
            key.contiguous().view(-1, c.head_dim), inputs.k_norm, c.eps
        ).view(tokens, c.kv_size)
        flaggems_vllm.mrope(
            query,
            key,
            inputs.rope,
            inputs.positions,
            *c.mrope_section,
            c.head_dim,
            c.rotary_dim,
            is_interleaved=True,
            is_interleaved_glm=self.axis_map is not None,
            axis_map=self.axis_map,
        )
        _store_kv[(tokens,)](
            key,
            value,
            inputs.cache,
            inputs.slots,
            c.kv_size,
            value.stride(0),
            inputs.cache.shape[2],
            num_warps=4,
        )
        return Output(query, key, value, gate, (qkv,))


class AscendNativeWindow:
    def __init__(self, inputs):
        import torch_npu

        # Initialize the upstream registry before importing its device adaptor.
        from vllm_ascend import ops  # noqa: F401
        from vllm_ascend.device.device_op import BaseDeviceAdaptor
        from vllm_ascend.ops import register_custom_ops  # noqa: F401
        from vllm_ascend.ops.linear import AscendQKVParallelLinear
        from vllm_ascend.ops.linear_op import SequenceColumnParallelOp
        from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import (
            triton_split_qkv_rmsnorm_mrope,
        )

        c = self.config = inputs.config
        with torch.device(inputs.hidden.device):
            self.layer = AscendQKVParallelLinear(
                hidden_size=inputs.hidden.shape[1],
                head_size=c.head_dim,
                total_num_heads=2 * c.num_q_heads * inputs.group.size(),
                total_num_kv_heads=c.global_kv_heads,
                bias=False,
                params_dtype=inputs.hidden.dtype,
                prefix="model.layers.3.self_attn.qkv_proj",
            )
        assert isinstance(self.layer.custom_op, SequenceColumnParallelOp)
        assert self.layer.weight.shape == inputs.weight.shape
        with torch.no_grad():
            self.layer.weight.copy_(inputs.weight)
        self.layer.quant_method.process_weights_after_loading(self.layer)
        self.post = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope
        self.cache_op = BaseDeviceAdaptor.reshape_and_cache
        self.cache = make_ascend_cache(inputs.cache)
        self.source_evidence = {
            "baseline_kind": "vllm_ascend_a2_flashcomm1",
            "padding": 0,
            "post_entry": "torch.ops.vllm.triton_split_qkv_rmsnorm_mrope",
            "weight_format": torch_npu.get_npu_format(self.layer.weight),
            "functions": {
                name: {
                    "file": inspect.getfile(fn),
                    "sha256": hashlib.sha256(
                        inspect.getsource(fn).encode()
                    ).hexdigest(),
                }
                for name, fn in {
                    "projection": self.layer.forward,
                    "dispatch": self.layer.custom_op.apply_impl,
                    "weight_loading": self.layer.quant_method.process_weights_after_loading,
                    "linear": self.layer.quant_method.apply,
                    "norm_rope": triton_split_qkv_rmsnorm_mrope,
                    "cache": self.cache_op,
                }.items()
            },
        }
        from vllm.config import get_current_vllm_config
        from vllm_ascend.ascend_config import get_ascend_config
        from vllm_ascend.compilation.compiler_interface import npugraph_ex_compile

        config = get_current_vllm_config()
        compilation = get_ascend_config().ascend_compilation_config
        self.source_evidence["enable_npugraph_ex"] = compilation.enable_npugraph_ex
        self.forward = self._forward
        if compilation.enable_npugraph_ex:

            def backend(graph, example_inputs):
                self.source_evidence["fx_graph"] = str(graph.graph)
                compiled, _ = npugraph_ex_compile(
                    graph, example_inputs, {}, config, compilation, None
                )
                return compiled

            self.forward = torch.compile(
                self._forward, backend=backend, fullgraph=True, dynamic=False
            )

    def __call__(self, inputs):
        return Output(
            *self.forward(
                inputs.hidden,
                inputs.positions,
                inputs.q_norm,
                inputs.k_norm,
                inputs.rope,
                inputs.slots,
            )
        )

    def _forward(self, hidden, positions, q_norm, k_norm, rope, slots):
        c = self.config
        qkv, _ = self.layer(hidden)
        # Match AscendQwen3NextAttention.forward, including these per-call ops.
        cos_sin = rope[positions]
        q, k, v, gate = self.post(
            qkv=qkv,
            q_weight=1.0 + q_norm,
            k_weight=1.0 + k_norm,
            cos_sin=cos_sin,
            num_q_heads=c.num_q_heads,
            num_kv_heads=c.num_kv_heads,
            head_size=c.head_dim,
            eps=c.eps,
            mrope_section=list(c.mrope_section),
            is_interleaved=True,
            rope_dim=c.rotary_dim,
            has_gate=True,
        )
        self.cache_op(
            k.view(-1, c.num_kv_heads, c.head_dim),
            v.view(-1, c.num_kv_heads, c.head_dim),
            self.cache[0],
            self.cache[1],
            slots,
        )
        return q, k, v, gate.view(-1, c.num_q_heads, c.head_dim)

    def logical_cache(self):
        """Convert only for validation; never include in native latency."""
        return logical_ascend_cache(self.cache)


class MetaXNativeWindow:
    """MCCL and the pinned vLLM-MetaX Qwen/FlashAttention operator window."""

    def __init__(self, inputs, rope):
        from vllm.model_executor.layers.layernorm import GemmaRMSNorm
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
        from vllm_metax.v1.attention.backends.fa_utils import reshape_and_cache_flash

        c = inputs.config
        with torch.device(inputs.hidden.device):
            q_norm = GemmaRMSNorm(c.head_dim, eps=c.eps)
            k_norm = GemmaRMSNorm(c.head_dim, eps=c.eps)
        q_norm.weight = torch.nn.Parameter(inputs.q_norm, requires_grad=False)
        k_norm.weight = torch.nn.Parameter(inputs.k_norm, requires_grad=False)
        self.context = SimpleNamespace(
            attn_output_gate=True,
            # The pinned Qwen selector requires current_platform.is_cuda().
            use_fused_qk_norm_rope_gate=False,
            q_size=c.q_size,
            kv_size=c.kv_size,
            num_heads=c.num_q_heads,
            num_kv_heads=c.num_kv_heads,
            head_dim=c.head_dim,
            q_norm=q_norm,
            k_norm=k_norm,
            rotary_emb=rope,
        )
        self.linear = UnquantizedLinearMethod()
        self.layer = SimpleNamespace(weight=inputs.weight)
        self.project_qkv_gate = Qwen3NextAttention._project_qkv_gate
        self.cache_op = reshape_and_cache_flash
        self.source_evidence = {
            "vllm_metax": version("vllm-metax"),
            "projection_method_sha256": hashlib.sha256(
                inspect.getsource(self.project_qkv_gate).encode()
            ).hexdigest(),
            "projection_file": inspect.getfile(self.project_qkv_gate),
            "all_gather": "torch.distributed.all_gather_into_tensor (MCCL)",
            "linear": "vllm UnquantizedLinearMethod.apply",
            "cache_op": "vllm_metax FlashAttention reshape_and_cache_flash",
            "fused_qk_norm_rope_gate": False,
        }

    def __call__(self, inputs):
        c = inputs.config
        tokens = inputs.hidden.shape[0] * inputs.group.size()
        hidden = inputs.hidden.new_empty((tokens, inputs.hidden.shape[1]))
        dist.all_gather_into_tensor(hidden, inputs.hidden, group=inputs.group)
        packed = self.linear.apply(self.layer, hidden)
        query, key, value, gate = self.project_qkv_gate(
            self.context, packed, inputs.positions
        )
        key_cache, value_cache = inputs.cache.transpose(1, 2).split(c.head_dim, dim=-1)
        self.cache_op(
            key.view(tokens, c.num_kv_heads, c.head_dim),
            value.view(tokens, c.num_kv_heads, c.head_dim),
            key_cache,
            value_cache,
            inputs.slots.contiguous(),
            "auto",
            inputs.scale,
            inputs.scale,
        )
        return Output(query, key, value, gate.view(tokens, c.num_q_heads, c.head_dim))


def distribution(samples):
    ordered = sorted(samples)

    def percentile(q):
        index = (len(ordered) - 1) * q
        lo = int(index)
        hi = min(lo + 1, len(ordered) - 1)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)

    median = statistics.median(samples)
    span = (percentile(0.9) - percentile(0.1)) / median
    return {
        "mean_ms": statistics.mean(samples),
        "median_ms": median,
        "span": span,
        "stable": len(samples) >= 10 and span <= 0.05,
        "samples_ms": samples,
    }


def measure_window(calls, names, iterations, *, device_api=torch.cuda):
    from torch._dynamo.utils import counters as dynamo_counters
    from triton.runtime.jit import JITFunction

    samples = {name: {"wall": [], "device": []} for name in names}
    compilations = []
    original_compile = JITFunction._do_compile

    def track_compile(*args, **kwargs):
        compilations.append(True)
        return original_compile(*args, **kwargs)

    before_dynamo = dict(dynamo_counters["stats"])
    JITFunction._do_compile = track_compile
    try:
        for repeat in range(iterations):
            shift = repeat % len(names)
            for name in names[shift:] + names[:shift]:
                start, end = device_api.Event(enable_timing=True), device_api.Event(
                    enable_timing=True
                )
                dist.barrier()
                device_api.synchronize()
                begin = time.perf_counter_ns()
                start.record()
                calls[name]()
                end.record()
                device_api.synchronize()
                samples[name]["wall"].append((time.perf_counter_ns() - begin) / 1.0e6)
                samples[name]["device"].append(start.elapsed_time(end))
    finally:
        JITFunction._do_compile = original_compile
    assert not compilations, "measurement triggered TLE/Triton JIT"
    assert before_dynamo == dict(
        dynamo_counters["stats"]
    ), "measurement triggered Dynamo recompilation"
    return samples


def summarize_samples(ranks, names, iterations):
    metrics = {}
    for name in names:
        metrics[name] = {}
        for kind in ("wall", "device"):
            per_rank_means = [statistics.mean(r["samples"][name][kind]) for r in ranks]
            rank_max = [
                max(r["samples"][name][kind][i] for r in ranks)
                for i in range(iterations)
            ]
            metrics[name][kind] = {
                "slowest_rank_mean_ms": max(per_rank_means),
                "rank_mean_ms": per_rank_means,
                "rank_max_distribution": distribution(rank_max),
            }
    return metrics


def summarize_rounds(reports, mode):
    summary = {}
    kind = "wall" if mode == "operator" else "device"
    for name in reports[0]["metrics"]:
        rank_max = [r["metrics"][name][kind]["rank_max_distribution"] for r in reports]
        times = [samples["mean_ms"] for samples in rank_max]
        summary[name] = {
            "latency_ms": statistics.mean(times),
            "round_latency_ms": times,
            "stable_all": all(samples["stable"] for samples in rank_max),
        }
    if "megapreattention" in summary:
        candidate = summary["megapreattention"]
        candidate["speedup"] = summary["native"]["latency_ms"] / candidate["latency_ms"]
        candidate["performance_threshold_passed"] = candidate["speedup"] >= 0.95
        candidate["validated_stable_ratio"] = (
            summary["native"]["stable_all"] and candidate["stable_all"]
        )
    return summary


class MegaPreAttentionBenchmark(base.Benchmark):
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    DEFAULT_DTYPES = (
        [torch.bfloat16, torch.float16, torch.float32]
        if vendor_name == "metax"
        else [torch.bfloat16]
    )
    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))

    def __init__(self):
        self.metax = vendor_name == "metax"
        self.baseline_only = self.metax and Config.user_desired_metrics == [
            "latency_base"
        ]
        super().__init__(
            "megapreattention",
            self.native,
            gems_op=None if self.baseline_only else self.candidate,
        )
        if self.baseline_only:
            self.metrics = ["latency_base"]
        self.paired_results = {}

    @staticmethod
    def native():
        """Baseline label; worker ranks execute the native window."""

    @staticmethod
    def candidate():
        """Candidate label; worker ranks execute megapreattention."""

    def get_input_iter(self, dtype):
        if not self.metax:
            yield from self.shapes
            return
        count = torch.cuda.device_count()
        available = [shape for shape in self.shapes if shape[1] <= count]
        if not available:
            pytest.skip(f"no requested MegaPreAttention TP fits {count} MetaX GPUs")
        if len(available) != len(self.shapes):
            print(
                f"MegaPreAttention: omitted {len(self.shapes) - len(available)} "
                f"shapes requiring more than {count} MetaX GPUs"
            )
        for shape in available:
            yield (*shape, dtype)

    def get_latency(
        self,
        op,
        tokens,
        tp,
        hidden,
        q_heads,
        kv_heads,
        head_dim,
        rotary_dim,
        dtype=torch.bfloat16,
    ):
        if flaggems_vllm.vendor_name in ("nvidia", "metax"):
            if not torch.cuda.is_available() or torch.cuda.device_count() < tp:
                pytest.skip(f"requires {tp} CUDA GPUs")
            if not self.metax and any(
                torch.cuda.get_device_capability(i) != (9, 0) for i in range(tp)
            ):
                pytest.skip("requires SM90 GPUs")
        if self.metax and (
            tp < 2
            or tokens <= 0
            or tokens % tp != 0
            or q_heads % tp != 0
            or kv_heads <= 0
            or max(kv_heads, tp) % min(kv_heads, tp) != 0
        ):
            raise ValueError("MegaPreAttention requires even token and head sharding")
        mode = Config.mode.value
        if mode not in ("kernel", "operator", "cudagraph"):
            raise ValueError(
                "megapreattention requires kernel, operator or cudagraph mode"
            )
        warmup = (
            Config.warm_up
            if any(a == "--warmup" or a.startswith("--warmup=") for a in sys.argv)
            else 20
        )
        iterations = (
            Config.repetition
            if any(a == "--iter" or a.startswith("--iter=") for a in sys.argv)
            else 100
        )
        key = (
            dtype,
            tokens,
            tp,
            hidden,
            q_heads,
            kv_heads,
            head_dim,
            rotary_dim,
            mode,
            warmup,
            iterations,
        )
        if key not in self.paired_results:
            self.paired_results[key] = run_distributed(
                tp,
                tokens,
                mode,
                warmup=warmup,
                iterations=iterations,
                rounds=5,
                model_dims=(hidden, q_heads, kv_heads),
                head_dim=head_dim,
                rotary_dim=rotary_dim,
                baseline_only=self.baseline_only,
                dtype=dtype,
                mrope_section=(
                    (11, 11, 10)
                    if rotary_dim == 64
                    else (
                        rotary_dim // 6,
                        rotary_dim // 6,
                        rotary_dim // 2 - 2 * (rotary_dim // 6),
                    )
                ),
            )
        name = "native" if op == self.native else "megapreattention"
        return self.paired_results[key]["summary"][name]["latency_ms"]


@pytest.mark.megapreattention
def test_megapreattention():
    if flaggems_vllm.vendor_name not in ("nvidia", "ascend", "metax"):
        pytest.skip("requires NVIDIA Hopper, Ascend, or MetaX")
    MegaPreAttentionBenchmark().run()


@pytest.mark.megapreattention
@pytest.mark.parametrize("tokens", [4096, 8192, 16384, 32768])
@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
def test_megapreattention_ppu(tokens, tp):
    if flaggems_vllm.vendor_name != "thead" or torch.cuda.device_count() < tp:
        pytest.skip(f"requires {tp} T-Head PPUs")
    warmup = (
        Config.warm_up if any(a.split("=")[0] == "--warmup" for a in sys.argv) else 20
    )
    iterations = (
        Config.repetition if any(a.split("=")[0] == "--iter" for a in sys.argv) else 100
    )
    if warmup < 1 or iterations < 1:
        raise ValueError("MegaPreAttention benchmark needs positive warmup and samples")
    mrope_mode = os.getenv("MEGAPREATTENTION_MROPE_MODE", "qwen")
    result = run_distributed(
        tp,
        tokens,
        "cudagraph",
        rounds=3,
        warmup=warmup,
        iterations=iterations,
        fixture_path=os.getenv("MEGAPREATTENTION_FIXTURE"),
        mrope_mode=mrope_mode,
        multimodal=mrope_mode == "interleaved",
    )
    result.update(baseline=PPU_SPLIT_BASELINE, warmup=warmup, iterations=iterations)
    print("MEGAPREATTENTION_RESULT " + json.dumps(result))
