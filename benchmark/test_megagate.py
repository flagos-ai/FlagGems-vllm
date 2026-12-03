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


"""Eager MetaX MegaGate benchmark using the repository operator timer.

Preparation and native layer construction occur outside timed calls. Public
operator dispatch, fresh output allocation and the single fused launch remain
in the callable passed to GenericBenchmark. The default is Eager operator
timing over the four core shapes. Pass --level comprehensive to run all 50.
"""

from contextlib import contextmanager
from functools import partial

import pytest
import torch

import flaggems_vllm
from tests.test_megagate import (
    METAX_CASES,
    METAX_MEGAGATE_AVAILABLE,
    METAX_PROFILES,
    make_inputs,
    model_spec,
    prepare_megagate,
)

from . import base, consts
from .conftest import Config


@contextmanager
def _native_baseline(rendezvous):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        fused_topk_bias,
    )
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm_metax.models.deepseek_v4.metax.gate_linear import MacaGateLinear
    from vllm_metax.patch.enhancement.performance.grouped_topk_router import (
        maca_grouped_topk,
    )

    def build(profile, x, weight, bias, spec):
        fp32 = spec.logit_dtype == torch.float32
        grouped = spec.groups > 1
        gate_cls = (
            MacaGateLinear if fp32 else GateLinear if grouped else ReplicatedLinear
        )
        gate_options = (
            {"out_dtype": torch.float32 if fp32 else None} if fp32 or grouped else {}
        )
        layer = (
            gate_cls(
                profile.hidden,
                profile.experts,
                bias=False,
                params_dtype=torch.bfloat16,
                prefix=f"benchmark.megagate.{profile.name}",
                **gate_options,
            )
            .to(x.device)
            .eval()
        )
        layer.weight.copy_(weight)

        def run():
            raw = layer(x)
            logits = raw[0] if isinstance(raw, tuple) else raw
            options = dict(
                hidden_states=x,
                gating_output=logits,
                topk=spec.top_k,
                renormalize=spec.renormalize,
                scoring_func=spec.scoring,
            )
            if grouped:
                return maca_grouped_topk(
                    **options,
                    num_expert_group=spec.groups,
                    topk_group=spec.top_groups,
                    routed_scaling_factor=spec.scale,
                    e_score_correction_bias=bias,
                )
            if fp32:
                return fused_topk_bias(
                    **options,
                    e_score_correction_bias=bias,
                    routed_scaling_factor=spec.scale,
                    indices_type=spec.index_dtype,
                )
            weights, ids, _ = fused_topk(**options, indices_type=spec.index_dtype)
            return weights, ids

        print(
            f"{profile.name}: {type(layer).__name__} + "
            f"{maca_grouped_topk.__name__ if grouped else fused_topk_bias.__name__ if fp32 else fused_topk.__name__}",
            flush=True,
        )
        return run

    # World size one initializes vLLM's layer metadata. No GPU payload is exchanged.
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            backend="gloo",
            distributed_init_method=rendezvous.as_uri(),
        )
        try:
            initialize_model_parallel(1, 1, backend="gloo")
            yield build
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


_PROFILE_BY_SIGNATURE = {(p.hidden, p.experts, p.topk): p for p in METAX_PROFILES}
CORE_SHAPES = tuple((p.hidden, p.experts, p.topk, p.tokens[0]) for p in METAX_PROFILES)
COMPREHENSIVE_SHAPES = tuple(
    (p.hidden, p.experts, p.topk, tokens) for p, tokens in METAX_CASES
)


class MegaGateBenchmark(base.GenericBenchmark):
    DEFAULT_SHAPES = list(CORE_SHAPES)
    DEFAULT_SHAPE_DESC = "H, E, K, T"

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        self.shapes = list(
            COMPREHENSIVE_SHAPES
            if Config.bench_level is consts.BenchLevel.COMPREHENSIVE
            else CORE_SHAPES
        )
        self.shape_desc = self.DEFAULT_SHAPE_DESC

    def record_shapes(self, x, weight, bias, *, spec, context, baseline):
        del bias, context, baseline
        return x.shape[1], weight.shape[0], spec.top_k, x.shape[0]


def _candidate(x, weight, bias, *, spec, context, baseline):
    del baseline
    return flaggems_vllm.megagate(x, weight, bias, spec=spec, context=context)


def _vllm_baseline(x, weight, bias, *, spec, context, baseline):
    del x, weight, bias, spec, context
    return baseline()


def _megagate_inputs(shape, dtype, device, *, build_baseline):
    if dtype != torch.bfloat16:
        raise ValueError("MetaX MegaGate requires BF16 activations and gate weights")
    hidden, experts, topk, tokens = shape
    profile = _PROFILE_BY_SIGNATURE[(hidden, experts, topk)]
    x, weight, bias = make_inputs(profile, tokens)
    if x.device.type != device.split(":")[0]:
        raise ValueError("MetaX MegaGate benchmark requires the selected GPU device")
    spec = model_spec(profile)
    run = prepare_megagate(x, weight, bias, spec)
    # Compile and prepare native launch metadata before the timer is called.
    run()
    torch.cuda.synchronize()
    native = build_baseline(profile, x, weight, bias, spec)
    yield x, weight, bias, {
        "spec": spec,
        "context": run.keywords["context"],
        "baseline": native,
    }


@pytest.mark.megagate
@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@torch.inference_mode()
def test_megagate(tmp_path, monkeypatch):
    if not Config.mode_explicit:
        monkeypatch.setattr(Config, "mode", consts.BenchMode.OPERATOR)
    if not Config.level_explicit:
        monkeypatch.setattr(Config, "bench_level", consts.BenchLevel.CORE)
    if Config.mode != consts.BenchMode.OPERATOR:
        pytest.skip("MetaX MegaGate benchmark requires Eager --mode operator")
    with _native_baseline(tmp_path / "rendezvous") as build_baseline:
        benchmark = MegaGateBenchmark(
            op_name="megagate",
            input_fn=partial(_megagate_inputs, build_baseline=build_baseline),
            torch_op=_vllm_baseline,
            gems_op=_candidate,
            dtypes=[torch.bfloat16],
        )
        benchmark.run()
