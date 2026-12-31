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

"""MegaGate contract and correctness tests across supported backends."""

from __future__ import annotations

import ctypes
import importlib
import inspect
import math
import os
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
import yaml

import flaggems_vllm
from baseline.megagate import (
    GATE_PROFILES,
    generate_gate_inputs,
    router_scores,
    torch_megagate,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate import MegaGateContext
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate import (
    api as megagate_api,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate import (
    capabilities as megagate_capabilities,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate import (
    create_megagate_context,
    megagate,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate import (
    sqrt_softplus_h4096_e256_k6 as dsv4_module,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate.api import (
    EXPERTS,
    HIDDEN,
    PROFILE,
    PROFILES,
    ROUTED_SCALING_FACTOR,
    SUPPORTED_TOKENS,
    TOPK,
    MegaGateContextError,
    UnpreparedShapeError,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate.capabilities import (
    _has_module_wide_named_barrier_support,
    is_megagate_available,
    require_megagate_tle,
    supports_megagate_tle,
    supports_module_wide_named_barriers,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate.registry import (
    ShapeKey,
    get_kernel_plan,
    get_profile,
)

from . import conftest as cfg

pytestmark = pytest.mark.megagate

DSV4_EAGER_TOKENS = (
    1028,
    2048,
    3076,
    3805,
    4100,
    4835,
    7884,
    8221,
    13021,
    16384,
)

# Cover each schedule family, the short-token tiles and the B80 tails. The full
# 50-shape performance matrix lives in the dedicated acceptance harness; this
# smaller set makes every distinct fused leaf compile and prove its numerical
# semantics in ordinary Hopper CI.
SCHEDULE_FAMILY_CASES = (
    ("dsv32", 1028, "v371"),
    ("dsv32", 1756, "v371"),
    ("dsv32", 8276, "v371"),
    ("dsv32", 12292, "v372"),
    ("dsv32", 14305, "v435"),
    ("qwen_h2048_e256_k8", 1034, "v366"),
    ("qwen_h2048_e256_k8", 2048, "v366"),
    ("qwen_h2048_e256_k8", 3104, "v366"),
    ("qwen_h2048_e256_k8", 4107, "v365"),
    # Cover each B80 tail. A bad register handoff here can poison the
    # CUDA context before the next test gets a chance to launch.
    ("qwen_h2048_e256_k8", 4434, "v364"),
    ("qwen_h2048_e256_k8", 4435, "v364"),
    ("qwen_h2048_e256_k8", 4436, "v364"),
    ("qwen_h2048_e256_k8", 9309, "v363"),
    ("qwen_h2048_e256_k8", 16384, "v367"),
    ("qwen_h4096_e512_k10", 1035, "v371"),
    ("qwen_h4096_e512_k10", 2048, "v400"),
    ("qwen_h4096_e512_k10", 4107, "v412"),
    ("qwen_h4096_e512_k10", 4434, "v414"),
    ("qwen_h4096_e512_k10", 5240, "v431"),
    ("qwen_h4096_e512_k10", 8214, "v394"),
    ("qwen_h4096_e512_k10", 13421, "v430"),
    ("qwen_h4096_e512_k10", 16384, "v415"),
)


def _has_hopper_megagate() -> bool:
    if flaggems_vllm.vendor_name != "nvidia" or not torch.cuda.is_available():
        return False
    if tuple(torch.cuda.get_device_capability()) != (9, 0):
        return False
    return is_megagate_available()


HOPPER_MEGAGATE_AVAILABLE = _has_hopper_megagate()


def test_megagate_queries_backend_for_all_tle_primitives(monkeypatch) -> None:
    query = Mock(return_value=True)
    tle_api = SimpleNamespace(
        is_tle_supported=query,
        language=SimpleNamespace(MeshConfig=object, gpu=SimpleNamespace(smem=object())),
    )
    experimental = importlib.import_module("triton.experimental")
    monkeypatch.setattr(experimental, "tle", tle_api, raising=False)
    monkeypatch.setitem(sys.modules, "triton.experimental.tle", tle_api)
    monkeypatch.setattr(
        megagate_capabilities, "supports_module_wide_named_barriers", lambda: True
    )

    assert is_megagate_available()
    query.assert_called_once()
    assert set(query.call_args.args[0]) == {
        "device_mesh",
        "distributed_barrier",
        "shard_id",
        "pipe",
        "pipe.reader",
        "pipe.reader.wait",
        "pipe.reader.release",
        "pipe.writer",
        "pipe.writer.acquire",
        "pipe.writer.commit",
        "gpu.alloc",
        "gpu.alloc_barrier",
        "gpu.barrier_wait",
        "gpu.buffered_tensor.subslice",
        "gpu.copy",
        "gpu.local_ptr",
        "gpu.warp_specialize",
        "gpu.wgmma",
        "gpu.wgmma_wait",
    }

    query.return_value = False
    assert not is_megagate_available()
    with pytest.raises(RuntimeError, match="requires TLE"):
        require_megagate_tle()

    query.side_effect = RuntimeError("backend unavailable")
    assert not is_megagate_available()
    del tle_api.is_tle_supported
    assert not is_megagate_available()


def test_megagate_checks_unregistered_tle_language_symbols() -> None:
    language = SimpleNamespace(MeshConfig=object, gpu=SimpleNamespace(smem=object()))
    tle_api = SimpleNamespace(is_tle_supported=lambda _: True, language=language)
    assert supports_megagate_tle(tle_api)
    language.MeshConfig = None
    assert not supports_megagate_tle(tle_api)
    language.MeshConfig = object
    del language.gpu.smem
    assert not supports_megagate_tle(tle_api)


def test_megagate_handles_missing_tle_shared_library(monkeypatch) -> None:
    original_import = __import__

    def import_without_cuda_runtime(name, *args, **kwargs):
        if name.startswith("triton.experimental.tle"):
            raise OSError("libcudart.so.12: cannot open shared object file")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", import_without_cuda_runtime)
    assert not is_megagate_available()
    # Probe without changing the cached result used by the other Hopper tests.
    assert not supports_module_wide_named_barriers.__wrapped__()
    with pytest.raises(RuntimeError, match="requires Triton TLE support") as exc:
        require_megagate_tle()
    assert isinstance(exc.value.__cause__, OSError)


def test_megagate_named_barrier_capability_requires_fixed_contract() -> None:
    def api(*args, **kwargs):
        raise AssertionError("capability probe executed a compiler API")

    def reserve(_semantic, count, _generator=None):
        raise AssertionError("capability probe executed the frontend allocator")

    core = SimpleNamespace(
        _FIRST_VIRTUAL_NAMED_BARRIER_ID=16,
        _reserve_named_barrier_ids=reserve,
    )
    libtriton = SimpleNamespace(
        tle=SimpleNamespace(
            passes=SimpleNamespace(add_allocate_named_barriers=api),
        )
    )

    assert _has_module_wide_named_barrier_support(core, libtriton)

    core._FIRST_VIRTUAL_NAMED_BARRIER_ID = 15
    assert not _has_module_wide_named_barrier_support(core, libtriton)
    core._FIRST_VIRTUAL_NAMED_BARRIER_ID = 16

    def legacy_reserve(_semantic, count):
        raise AssertionError("capability probe executed the legacy allocator")

    core._reserve_named_barrier_ids = legacy_reserve
    assert not _has_module_wide_named_barrier_support(core, libtriton)
    core._reserve_named_barrier_ids = object()
    assert not _has_module_wide_named_barrier_support(core, libtriton)
    core._reserve_named_barrier_ids = reserve

    libtriton.tle.passes.add_allocate_named_barriers = object()
    assert not _has_module_wide_named_barrier_support(core, libtriton)


def test_megagate_named_barrier_capability_is_cached() -> None:
    first = supports_module_wide_named_barriers()
    before = supports_module_wide_named_barriers.cache_info()
    assert supports_module_wide_named_barriers() is first
    after = supports_module_wide_named_barriers.cache_info()
    assert after.misses == before.misses
    assert after.hits == before.hits + 1


@pytest.mark.megagate
def test_megagate_dsv4_public_contract() -> None:
    assert PROFILE == "dsv4_flash"
    assert (HIDDEN, EXPERTS, TOPK) == (4096, 256, 6)
    assert ROUTED_SCALING_FACTOR == 1.5
    assert SUPPORTED_TOKENS == DSV4_EAGER_TOKENS

    context = MegaGateContext()
    factory_context = create_megagate_context()
    assert context.profile == PROFILE
    assert factory_context.profile == PROFILE
    assert context.prepared_tokens == ()
    assert context.kernel_count_per_call == 1
    assert set(dsv4_module.LEAF_IMPLEMENTATION_BY_TOKENS) == set(SUPPORTED_TOKENS)
    assert set(dsv4_module.LEAF_IMPLEMENTATION_BY_TOKENS.values()) == {
        "clusterless",
        "quadmath",
    }


@pytest.mark.parametrize("profile_name", tuple(PROFILES))
def test_megagate_profile_shape_plans_match_modules(profile_name: str) -> None:
    profile = PROFILES[profile_name]
    actual_leaves = {}
    implementation_modules = set()
    for tokens in profile.supported_tokens:
        plan = get_kernel_plan(profile.shape_key(tokens))
        module = importlib.import_module(plan.implementation_module)
        implementation_modules.add(module)
        assert (module.HIDDEN, module.EXPERTS, module.TOPK) == (
            profile.hidden,
            profile.experts,
            profile.topk,
        )
        assert module.ROUTED_SCALING_FACTOR == profile.routed_scaling_factor
        assert tokens in module.SUPPORTED_TOKENS
        assert module.TOKEN_TO_LEAF[tokens] == plan.source_leaf
        assert module.MegaGateContextError is MegaGateContextError
        assert module.UnpreparedShapeError is UnpreparedShapeError
        actual_leaves[tokens] = plan.source_leaf
    assert len(implementation_modules) == 1
    assert actual_leaves == dict(profile.source_leaf_by_tokens)

    context = create_megagate_context(profile=profile_name)
    assert context.profile == profile_name
    assert context.profile_spec is profile
    assert context.supported_tokens == profile.supported_tokens
    assert context.source_leaf_by_tokens == dict(profile.source_leaf_by_tokens)
    context.close()


def test_megagate_profile_aliases_are_not_dispatch_key_fields() -> None:
    assert {"model", "module", "name", "profile"}.isdisjoint(
        ShapeKey.__dataclass_fields__
    )
    assert "module" not in type(PROFILES["dsv4_flash"]).__dataclass_fields__
    for alias, canonical, tokens in (
        ("dsv4", "dsv4_flash", 1028),
        ("deepseek_v4", "dsv4_flash", 1028),
        ("deepseek_v3_2", "dsv32", 1028),
        ("qwen_h2048", "qwen_h2048_e256_k8", 1034),
        ("qwen_h4096", "qwen_h4096_e512_k10", 1035),
    ):
        alias_profile = get_profile(alias)
        canonical_profile = get_profile(canonical)
        alias_shape = alias_profile.shape_key(tokens)
        canonical_shape = canonical_profile.shape_key(tokens)
        assert alias_shape == canonical_shape
        assert get_kernel_plan(alias_shape) is get_kernel_plan(canonical_shape)


def test_megagate_api_signatures_keep_prepare_outside_hot_path() -> None:
    prepare = inspect.signature(MegaGateContext.prepare).parameters
    assert list(prepare) == [
        "self",
        "x",
        "gate_weight",
        "correction_bias",
        "routed_scaling_factor",
    ]
    assert prepare["routed_scaling_factor"].kind is inspect.Parameter.KEYWORD_ONLY
    assert prepare["routed_scaling_factor"].default is None
    assert prepare["correction_bias"].default is None

    hot_path = inspect.signature(megagate).parameters
    assert list(hot_path) == [
        "x",
        "gate_weight",
        "correction_bias",
        "context",
        "routed_scaling_factor",
    ]
    assert hot_path["context"].kind is inspect.Parameter.KEYWORD_ONLY
    assert hot_path["context"].default is inspect.Parameter.empty
    assert hot_path["routed_scaling_factor"].default is None


def test_megagate_rejects_unknown_profile() -> None:
    with pytest.raises(ValueError, match="unsupported MegaGate profile"):
        create_megagate_context(profile="not-a-profile")


def test_megagate_rejects_unknown_context_before_tensor_access() -> None:
    with pytest.raises(TypeError, match="context must be MegaGateContext"):
        megagate(None, None, None, context=object())


def test_megagate_context_close_releases_host_state() -> None:
    context = MegaGateContext()
    context.close()
    assert context.prepared_tokens == ()


def test_megagate_prepares_exact_plans_and_caches_device_capability(
    monkeypatch,
) -> None:
    # Backend adapters can remap torch.device("cuda", 0) to a non-CUDA device.
    # This host-only Hopper test needs a stable, hashable CUDA key.
    @dataclass(frozen=True)
    class Device:
        type: str = "cuda"
        index: int = 0

    class Tensor:
        def __init__(self, shape):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = torch.bfloat16
            self.device = Device()

    capability_queries = []
    plans = []
    closed = []

    def get_capability(device):
        capability_queries.append(device)
        return (9, 0)

    class HostContext:
        def prepare(self, x, weight, bias, *, routed_scaling_factor, plan):
            if not plans:
                plans.append(None)
                raise RuntimeError("injected prepare failure")
            plans.append(plan)

        def run(self, x, weight, bias, *, routed_scaling_factor):
            return x, weight

        def close(self):
            closed.append(self)

    monkeypatch.setattr(
        megagate_api,
        "torch",
        SimpleNamespace(
            Tensor=Tensor,
            cuda=SimpleNamespace(get_device_capability=get_capability),
        ),
    )
    monkeypatch.setattr(
        megagate_api,
        "_load_plan_module",
        lambda plan: SimpleNamespace(MegaGateContext=HostContext),
    )
    context = MegaGateContext()
    first, second = (Tensor((tokens, HIDDEN)) for tokens in SUPPORTED_TOKENS[:2])
    weight = Tensor((EXPERTS, HIDDEN))

    with pytest.raises(RuntimeError, match="injected prepare failure"):
        context.prepare(first, weight)
    assert context.prepared_tokens == ()
    with pytest.raises(UnpreparedShapeError):
        megagate(first, weight, context=context)

    for x in (first, second):
        context.prepare(x, weight)
        assert plans[-1] is get_kernel_plan(context.profile_spec.shape_key(x.shape[0]))
        assert megagate(x, weight, context=context) == (x, weight)
    assert context.prepared_tokens == SUPPORTED_TOKENS[:2]
    assert capability_queries == [first.device, first.device]

    context.close()
    assert context.prepared_tokens == ()
    assert len(closed) == 1
    with pytest.raises(UnpreparedShapeError):
        megagate(first, weight, context=context)
    assert capability_queries == [first.device, first.device]


@pytest.mark.parametrize("tokens", [1, 1024, 4101, 16385])
def test_megagate_exact_token_dispatch_fails_closed_on_cpu(tokens: int) -> None:
    # Meta tensors keep this source/API test cheap and prove that an unsupported
    # exact T is rejected before any CUDA or TLE operation is attempted.
    x = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device="meta")
    gate_weight = torch.empty((EXPERTS, HIDDEN), dtype=torch.bfloat16, device="meta")
    correction_bias = torch.empty((EXPERTS,), dtype=torch.float32, device="meta")
    with pytest.raises(ValueError, match=rf"rejects T={tokens}"):
        megagate(
            x,
            gate_weight,
            correction_bias,
            context=MegaGateContext(),
        )


def test_megagate_supported_token_rejects_non_cuda_abi() -> None:
    tokens = SUPPORTED_TOKENS[0]
    x = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device="meta")
    gate_weight = torch.empty((EXPERTS, HIDDEN), dtype=torch.bfloat16, device="meta")
    correction_bias = torch.empty((EXPERTS,), dtype=torch.float32, device="meta")
    with pytest.raises(ValueError, match="requires CUDA inputs"):
        megagate(
            x,
            gate_weight,
            correction_bias,
            context=MegaGateContext(),
        )


@pytest.mark.parametrize("tokens", (1028, 2048, 4835, 16384))
@pytest.mark.skipif(
    not HOPPER_MEGAGATE_AVAILABLE,
    reason="MegaGate correctness requires NVIDIA SM90 and its TLE APIs",
)
def test_megagate_dsv4_hopper_correctness_and_public_export(tokens: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20261112)
    x = torch.randn(
        (tokens, HIDDEN),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    gate_weight = torch.randn(
        (EXPERTS, HIDDEN),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    ).mul_(HIDDEN**-0.5)
    correction_bias = torch.randn(
        (EXPERTS,),
        dtype=torch.float32,
        device="cuda",
        generator=generator,
    ).mul_(0.01)

    assert flaggems_vllm.megagate is megagate
    assert flaggems_vllm.create_megagate_context is create_megagate_context

    context = flaggems_vllm.create_megagate_context(profile=PROFILE)
    context.prepare(
        x,
        gate_weight,
        correction_bias,
        routed_scaling_factor=ROUTED_SCALING_FACTOR,
    )
    assert context.prepared_tokens == (tokens,)

    weights, indices = flaggems_vllm.megagate(
        x,
        gate_weight,
        correction_bias,
        context=context,
        routed_scaling_factor=ROUTED_SCALING_FACTOR,
    )
    torch.cuda.synchronize()

    assert tuple(weights.shape) == (tokens, TOPK)
    assert tuple(indices.shape) == (tokens, TOPK)
    assert weights.dtype == torch.float32
    assert indices.dtype == torch.int64
    assert bool(torch.all((indices >= 0) & (indices < EXPERTS)))
    sorted_indices = indices.sort(dim=1).values
    assert bool(torch.all(sorted_indices[:, 1:] != sorted_indices[:, :-1]))

    try:
        logits = torch.mm(x, gate_weight.T, out_dtype=torch.float32)
    except TypeError:
        logits = x.float() @ gate_weight.float().T
    raw_scores = torch.nn.functional.softplus(logits).sqrt()
    ranking = raw_scores + correction_bias
    # vLLM's fused_topk_bias resolves equal ranking scores by preferring the
    # smaller expert id.  A stable descending sort preserves the original
    # ascending expert order and therefore models that tie rule exactly;
    # torch.topk does not define the order of equal elements.
    expected_indices = torch.argsort(
        ranking,
        dim=1,
        descending=True,
        stable=True,
    )[
        :, :TOPK
    ].to(torch.int64)
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)

    expected_weights = raw_scores.gather(1, expected_indices)
    expected_weights = (
        expected_weights / expected_weights.sum(dim=1, keepdim=True)
    ) * ROUTED_SCALING_FACTOR
    torch.testing.assert_close(weights, expected_weights, rtol=5e-3, atol=5e-4)

    if tokens == DSV4_EAGER_TOKENS[0]:
        rebound_x = x.clone()
        rebound_weight = gate_weight.clone()
        rebound_bias = correction_bias.clone()

        # Clearing address-bound descriptors and preparing an already-compiled
        # leaf must fully rebind both X and W before the next hot-path call.
        context.clear_cached_descriptors()
        context.prepare(rebound_x, rebound_weight, rebound_bias)
        assert context._weight_descriptor_entries[64] is not None
        actual_weights, actual_indices = flaggems_vllm.megagate(
            rebound_x,
            rebound_weight,
            rebound_bias,
            context=context,
            routed_scaling_factor=ROUTED_SCALING_FACTOR,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(actual_weights, weights, rtol=0, atol=0)
        torch.testing.assert_close(actual_indices, indices, rtol=0, atol=0)

        allocated_weights, allocated_indices = flaggems_vllm.megagate(
            rebound_x,
            rebound_weight,
            rebound_bias,
            context=context,
            routed_scaling_factor=ROUTED_SCALING_FACTOR,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(allocated_weights, weights, rtol=0, atol=0)
        torch.testing.assert_close(allocated_indices, indices, rtol=0, atol=0)


def _stable_descending_indices(values: torch.Tensor, topk: int) -> torch.Tensor:
    """Match the production tie rule: equal scores prefer smaller expert id."""

    return torch.argsort(values, dim=1, descending=True, stable=True)[:, :topk]


def _reference_non_dsv4_routing(
    profile_name: str,
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    profile = PROFILES[profile_name]
    if profile.routing == "grouped_sigmoid_bias":
        assert correction_bias is not None
        # DSV3.2 GateLinear keeps its model BF16 producer boundary.  Routing
        # itself is FP32, including sigmoid, correction bias, and normalization.
        logits = torch.mm(x, gate_weight.T).float()
        raw_scores = logits.sigmoid()
        ranking = raw_scores + correction_bias
        group_scores = (
            ranking.view(x.shape[0], 8, 32)
            .sort(dim=2, descending=True, stable=True)
            .values[:, :, :2]
            .sum(dim=2)
        )
        group_indices = _stable_descending_indices(group_scores, 4)
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, group_indices, True)
        expert_mask = group_mask.unsqueeze(2).expand(-1, -1, 32).reshape_as(ranking)
        ranking = ranking.masked_fill(~expert_mask, float("-inf"))
        indices = _stable_descending_indices(ranking, profile.topk)
        weights = raw_scores.gather(1, indices)
    else:
        assert profile.routing == "softmax"
        assert correction_bias is None
        # Qwen's production baseline is BF16 ReplicatedLinear followed by an
        # FP32 router.  Preserve that producer boundary before selecting and
        # normalizing experts; an FP32-accumulator-only oracle can disagree at
        # top-k boundaries and would not validate the chain being replaced.
        logits = torch.mm(x, gate_weight.T).float()
        indices = _stable_descending_indices(logits, profile.topk)
        # Selecting from the full softmax and then renormalizing is exactly a
        # softmax over the selected logits, while avoiding a large temporary.
        weights = torch.softmax(logits.gather(1, indices), dim=1)

    weights = weights / weights.sum(dim=1, keepdim=True)
    weights = weights * profile.routed_scaling_factor
    return weights.float(), indices.to(torch.int32)


@pytest.mark.parametrize(
    "profile_name,tokens,source_leaf",
    SCHEDULE_FAMILY_CASES,
    ids=[
        f"{profile_name}-{source_leaf}-T{tokens}"
        for profile_name, tokens, source_leaf in SCHEDULE_FAMILY_CASES
    ],
)
@pytest.mark.skipif(
    not HOPPER_MEGAGATE_AVAILABLE,
    reason="MegaGate correctness requires NVIDIA SM90 and its TLE APIs",
)
def test_megagate_new_schedule_family_hopper_correctness(
    profile_name: str,
    tokens: int,
    source_leaf: str,
) -> None:
    profile = PROFILES[profile_name]
    assert profile.source_leaf_by_tokens[tokens] == source_leaf
    generator = torch.Generator(device="cuda").manual_seed(
        20261112 + tokens + profile.hidden
    )
    x = torch.randn(
        (tokens, profile.hidden),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    gate_weight = torch.randn(
        (profile.experts, profile.hidden),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    ).mul_(profile.hidden**-0.5)
    correction_bias = None
    if profile.routing == "grouped_sigmoid_bias":
        correction_bias = torch.randn(
            (profile.experts,),
            dtype=torch.float32,
            device="cuda",
            generator=generator,
        ).mul_(0.01)

    context = create_megagate_context(profile=profile_name)
    try:
        context.prepare(
            x,
            gate_weight,
            correction_bias,
            routed_scaling_factor=profile.routed_scaling_factor,
        )
        assert context.prepared_tokens == (tokens,)
        assert context.source_leaf_by_tokens[tokens] == source_leaf

        actual_weights, actual_indices = megagate(
            x,
            gate_weight,
            correction_bias,
            context=context,
            routed_scaling_factor=profile.routed_scaling_factor,
        )
        torch.cuda.synchronize()
        expected_weights, expected_indices = _reference_non_dsv4_routing(
            profile_name,
            x,
            gate_weight,
            correction_bias,
        )
        torch.testing.assert_close(actual_indices, expected_indices, rtol=0, atol=0)
        torch.testing.assert_close(
            actual_weights,
            expected_weights,
            rtol=2.0e-4,
            atol=2.0e-4,
        )
        torch.testing.assert_close(
            actual_weights.sum(dim=1),
            torch.full(
                (tokens,),
                profile.routed_scaling_factor,
                dtype=torch.float32,
                device="cuda",
            ),
            rtol=0,
            atol=2.0e-3,
        )
    finally:
        context.close()


@pytest.mark.skipif(
    not HOPPER_MEGAGATE_AVAILABLE,
    reason="MegaGate correctness requires NVIDIA SM90 and its TLE APIs",
)
@pytest.mark.parametrize(
    "profile_name,tokens",
    (
        ("qwen_h2048_e256_k8", 1034),
        ("qwen_h2048_e256_k8", 3104),
        ("qwen_h2048_e256_k8", 4107),
        ("qwen_h2048_e256_k8", 4434),
        ("qwen_h2048_e256_k8", 9309),
        ("qwen_h2048_e256_k8", 16384),
        ("qwen_h4096_e512_k10", 1035),
    ),
)
def test_megagate_qwen_tied_experts(profile_name, tokens):
    """Exercise equal logits within one lane, across lanes and on a partial tile."""
    profile = PROFILES[profile_name]
    x = torch.zeros((tokens, profile.hidden), dtype=torch.bfloat16, device="cuda")
    gate = torch.zeros(
        (profile.experts, profile.hidden), dtype=x.dtype, device=x.device
    )
    x[::3, 0] = 1
    x[1::3, 0] = -1
    gate[:, 0] = -2
    gate[::32, 0] = -1
    gate[0, 0] = -0.5  # Unequal negative logits must decode to unequal weights.
    context = create_megagate_context(profile=profile_name)
    try:
        context.prepare(x, gate)
        for repeat in range(2):
            if repeat:
                # Change the winners while reusing descriptors, logits and tickets.
                x.neg_()
            weights, indices = megagate(x, gate, context=context)
            expected_weights, expected_indices = _reference_non_dsv4_routing(
                profile_name, x, gate, None
            )
            torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
            torch.testing.assert_close(weights, expected_weights, rtol=2e-4, atol=2e-4)
    finally:
        context.close()


@pytest.mark.skipif(
    not HOPPER_MEGAGATE_AVAILABLE,
    reason="MegaGate stream contract requires NVIDIA SM90 and its TLE APIs",
)
@pytest.mark.parametrize(
    "profile_name,tokens",
    (
        ("dsv4_flash", 1028),
        ("dsv32", 1028),
        ("qwen_h2048_e256_k8", 4434),
        ("qwen_h4096_e512_k10", 1035),
    ),
)
def test_megagate_requires_prepare_on_each_cuda_stream(
    profile_name: str, tokens: int
) -> None:
    profile = PROFILES[profile_name]
    x = torch.zeros((tokens, profile.hidden), dtype=torch.bfloat16, device="cuda")
    gate_weight = torch.zeros(
        (profile.experts, profile.hidden), dtype=torch.bfloat16, device="cuda"
    )
    correction_bias = (
        torch.zeros((profile.experts,), dtype=torch.float32, device="cuda")
        if profile.routing.endswith("_bias")
        else None
    )
    context = create_megagate_context(profile=profile_name)
    context.prepare(
        x,
        gate_weight,
        correction_bias,
        routed_scaling_factor=profile.routed_scaling_factor,
    )

    default_stream = torch.cuda.current_stream()
    other_stream = torch.cuda.Stream()
    other_stream.wait_stream(default_stream)
    with torch.cuda.stream(other_stream):
        with pytest.raises(UnpreparedShapeError, match="current CUDA stream"):
            megagate(
                x,
                gate_weight,
                correction_bias,
                context=context,
                routed_scaling_factor=profile.routed_scaling_factor,
            )
        context.prepare(
            x,
            gate_weight,
            correction_bias,
            routed_scaling_factor=profile.routed_scaling_factor,
        )
        weights, indices = megagate(
            x,
            gate_weight,
            correction_bias,
            context=context,
            routed_scaling_factor=profile.routed_scaling_factor,
        )
    other_stream.synchronize()
    assert tuple(weights.shape) == (tokens, profile.topk)
    assert tuple(indices.shape) == (tokens, profile.topk)
    context.close()


@pytest.mark.skipif(
    not HOPPER_MEGAGATE_AVAILABLE,
    reason="MegaGate prepare rollback requires NVIDIA SM90 and its TLE APIs",
)
def test_megagate_prepare_failure_rolls_back_context(monkeypatch) -> None:
    tokens = DSV4_EAGER_TOKENS[0]
    x = torch.zeros((tokens, HIDDEN), dtype=torch.bfloat16, device="cuda")
    gate_weight = torch.zeros((EXPERTS, HIDDEN), dtype=torch.bfloat16, device="cuda")
    correction_bias = torch.zeros((EXPERTS,), dtype=torch.float32, device="cuda")
    clusterless = dsv4_module._load_leaves()["clusterless"]

    def fail_warmup(*args, **kwargs):
        raise RuntimeError("injected compile failure")

    monkeypatch.setattr(
        clusterless._b128_clusterless_last_arriver_kernel,
        "warmup",
        fail_warmup,
    )
    context = create_megagate_context()
    with pytest.raises(RuntimeError, match="injected compile failure"):
        context.prepare(x, gate_weight, correction_bias)

    assert context.prepared_tokens == ()
    assert context._device_index is None
    assert context._modules is None
    assert context._workspaces == {}
    assert context._weight_descriptor_entries == {64: None, 256: None}


requires_ascend = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="requires Ascend ACL Graph"
)


@dataclass(frozen=True)
class GateCase:
    profile: str
    tokens: int
    hidden: int
    experts: int
    topk: int
    scoring: str
    groups: int = 1
    top_groups: int = 1
    scale: float = 1.0

    @property
    def input_dtype(self):
        if self.profile in ("v32", "kimi-k25", "qwen-35b", "qwen-397b"):
            return torch.bfloat16
        return torch.float32

    @property
    def logits_dtype(self):
        if self.profile in ("qwen-35b", "qwen-397b"):
            return torch.bfloat16
        return torch.float32

    @property
    def id(self):
        return f"{self.profile}-t{self.tokens}"


GATE_SHAPE_FILE = Path(__file__).resolve().parents[1] / "benchmark/core_shapes.yaml"


def load_gate_cases(shape_file=GATE_SHAPE_FILE, *, quick=False):
    with open(shape_file) as stream:
        config = (yaml.safe_load(stream) or {}).get("megagate")
    assert config, f"No megagate configuration in {shape_file}"
    cases = [GateCase(*shape) for shape in config["shapes"]]
    if quick:
        first_by_model = {}
        for case in cases:
            first_by_model.setdefault(case.profile, case)
        cases = list(first_by_model.values())
    assert cases, f"No matching megagate shapes in {shape_file}"
    return cases


def gate_inputs(case, seed):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(case.tokens, case.hidden, generator=rng, dtype=case.input_dtype)
    weight = (
        torch.randn(case.experts, case.hidden, generator=rng)
        .mul_(case.hidden**-0.5)
        .to(case.input_dtype)
    )
    bias = None
    if case.scoring != "softmax":
        bias = torch.randn(case.experts, generator=rng).mul_(0.02)
    return x, weight, bias


def gate_scores(case, x, weight, bias):
    logits = F.linear(x.float(), weight.float())
    if case.scoring == "sqrtsoftplus":
        scores = F.softplus(logits).sqrt()
    elif case.scoring == "sigmoid":
        scores = logits.sigmoid()
    else:
        scores = logits.softmax(-1)
    ranking = scores if bias is None else scores + bias
    if case.top_groups < case.groups:
        grouped = ranking.reshape(case.tokens, case.groups, -1)
        group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
        groups = group_scores.topk(case.top_groups, dim=-1).indices
        mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(
            1, groups, True
        )
        ranking = grouped.masked_fill(~mask.unsqueeze(-1), -torch.inf).flatten(1)
    return scores, ranking


def gate_weights(case, scores, ids):
    selected = scores.gather(-1, ids)
    return selected / (selected.sum(-1, keepdim=True) + 1e-20) * case.scale


def _valid_group_tie(case, ranking, ids):
    # The FP32 matmuls can disagree on a near-tie between the last admitted
    # group and the first excluded group. Require one legal set of whole
    # groups, then check every returned expert against that set's cutoff.
    group_tol = 2e-6
    width = case.experts // case.groups
    group_scores = ranking.reshape(case.groups, width).topk(2).values.sum(-1)
    group_cutoff = group_scores.topk(case.top_groups).values[-1]
    mandatory = set(torch.where(group_scores > group_cutoff + group_tol)[0].tolist())
    mandatory.update((ids // width).tolist())
    allowed = set(torch.where(group_scores >= group_cutoff - group_tol)[0].tolist())
    if len(mandatory) > case.top_groups or not mandatory <= allowed:
        return False
    for extra in combinations(
        sorted(allowed - mandatory), case.top_groups - len(mandatory)
    ):
        chosen = sorted(mandatory.union(extra))
        outside = sorted(set(range(case.groups)) - set(chosen))
        if group_scores[chosen].min() < group_scores[outside].max() - group_tol:
            continue
        omitted = ranking.clone()
        omitted[ids] = -torch.inf
        best_omitted = omitted.reshape(case.groups, width)[chosen].max()
        if ranking[ids].min() >= best_omitted - 2e-5:
            return True
    return False


def _check_qwen_bf16(case, inputs, ids, weights):
    x, weight, bias = inputs
    assert case.scoring == "softmax" and bias is None and case.groups == 1
    raw = F.linear(x.float(), weight.float())
    # FP32 reduction orders can land on opposite sides of a BF16 midpoint.
    # For these unit-variance logits, only bins reachable within 1e-5 of
    # the independent dot product are admissible.
    low = (raw - 1e-5).bfloat16().float()
    high = (raw + 1e-5).bfloat16().float()
    best_omitted = low.scatter(1, ids, -torch.inf).amax(-1, keepdim=True)
    low, high = low.gather(1, ids), high.gather(1, ids)
    assert (high >= best_omitted).all(), "expert outside BF16 cutoff"
    # Bound each selected probability with its own low (high) logit and
    # all other selected logits at their high (low) values.
    shift = high.amax(-1, keepdim=True)
    lo, hi = (low - shift).exp(), (high - shift).exp()
    lower = case.scale * lo / (hi.sum(-1, keepdim=True) - hi + lo)
    upper = case.scale * hi / (lo.sum(-1, keepdim=True) - lo + hi)
    assert (weights >= (lower - 2e-6).to(weights.dtype)).all()
    assert (weights <= (upper + 2e-6).to(weights.dtype)).all()


def check_gate(case, inputs, outputs, *, native=False):
    weights, ids = (tensor.cpu() for tensor in outputs)
    assert ids.shape == weights.shape == (case.tokens, case.topk)
    expected_ids = (
        torch.int32 if native or inputs[1].dtype == torch.float32 else torch.int64
    )
    assert ids.dtype == expected_ids
    assert weights.dtype == (case.logits_dtype if native else torch.float32)
    ids = ids.long()
    assert ((ids >= 0) & (ids < case.experts)).all()
    ordered = ids.sort(-1).values
    assert (ordered[:, 1:] != ordered[:, :-1]).all()

    if case.logits_dtype == torch.bfloat16:
        _check_qwen_bf16(case, inputs, ids, weights)
        return
    scores, ranking = gate_scores(case, *inputs)
    cutoff = ranking.topk(case.topk, dim=-1).values[:, -1:]
    # Ties can pick different IDs, but all dynamic experts must make the cut.
    valid = (ranking.gather(-1, ids) >= cutoff - 2e-5).all(-1)
    bad_rows = torch.where(~valid)[0].tolist()
    for row in bad_rows:
        assert case.top_groups < case.groups, f"expert cutoff mismatch at row {row}"
        row_scores = scores[row] if inputs[2] is None else scores[row] + inputs[2]
        assert _valid_group_tie(
            case, row_scores, ids[row]
        ), f"group or expert cutoff mismatch at row {row}"

    torch.testing.assert_close(
        weights, gate_weights(case, scores, ids).to(weights.dtype), rtol=2e-4, atol=2e-5
    )


def gate_baseline(
    case,
    x,
    weight,
    bias,
    *,
    input_ids=None,
    tid2eid=None,
    bias_vl=None,
    image_sentinel_lo=129257,
):
    if case.profile in ("v32", "kimi-k25"):
        # The BF16 fast path in AscendGateLinear.forward.
        logits = torch.mm(x, weight.t(), out_dtype=torch.float32)
    elif case.scoring == "sqrtsoftplus":
        logits = F.linear(x.float(), weight)
    else:
        # Qwen's unquantized ReplicatedLinear retains BF16 output rounding.
        logits = F.linear(x, weight)
    kwargs = dict(
        k=case.topk,
        k_group=case.top_groups,
        group_count=case.groups,
        group_select_mode=1,
        renorm=int(case.scoring != "sqrtsoftplus"),
        norm_type={"softmax": 0, "sigmoid": 1, "sqrtsoftplus": 2}[case.scoring],
        out_flag=False,
        routed_scaling_factor=case.scale,
        eps=1e-20,
    )
    if case.scoring == "sqrtsoftplus":
        if input_ids is not None:
            input_ids = torch.where(input_ids == -1, 0, input_ids.long())
        if bias_vl is not None:
            from vllm_ascend.device.hardware_profile import (
                HardwareCapability,
                get_current_hardware_profile,
            )

            fused_vision = get_current_hardware_profile().supports(
                HardwareCapability.MOE_GATING_TOP_K_HASH_VISION
            )
        if bias_vl is not None and not fused_vision:
            from vllm_ascend.ops.fused_moe.router.fused_topk_router import (
                select_deepseek_v4_vision_experts,
            )

            weights, ids = select_deepseek_v4_vision_experts(
                logits,
                input_ids,
                tid2eid,
                bias_vl,
                bias,
                case.topk,
                True,
                case.scale,
                image_sentinel_lo,
            )
            return weights, ids.int()
        if bias_vl is not None:
            kwargs.update(
                bias_vl=bias_vl,
                image_sentinel_lo=image_sentinel_lo,
                image_sentinel_count=5,
            )
        weights, ids, _ = torch.ops._C_ascend.moe_gating_top_k_hash(
            logits, bias=bias, input_ids=input_ids, tid2eid=tid2eid, **kwargs
        )
    else:
        # Initialize the native ops package before its device adaptor.
        import vllm_ascend.ops  # noqa: F401
        from vllm_ascend.device.device_op import DeviceOperator

        weights, ids, _ = DeviceOperator.moe_gating_top_k(
            logits, bias_opt=bias, **kwargs
        )
    return weights, ids.int()


def gate_kwargs(case):
    return dict(
        topk=case.topk,
        scoring=case.scoring,
        logits_dtype=case.logits_dtype,
        groups=case.groups,
        top_groups=case.top_groups,
        scale=case.scale,
    )


def capture_graph(fn, cpu_inputs, *, stream=None):
    inputs = tuple(
        tensor.npu() if tensor is not None else None for tensor in cpu_inputs
    )
    torch.npu.synchronize()
    with nullcontext() if stream is None else torch.npu.stream(stream):
        fn(*inputs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        outputs = fn(*inputs)
    return graph, inputs, outputs


@torch.inference_mode()
def validate_graph(fn, case, make_inputs, check, *, stream=None):
    original = make_inputs(case, 2026)
    graph, inputs, outputs = capture_graph(fn, original, stream=stream)
    for seed in (2026, 2027, 2028, 2026):
        cpu_inputs = original if seed == 2026 else make_inputs(case, seed)
        for dst, src in zip(inputs, cpu_inputs):
            if dst is not None:
                dst.copy_(src)
        graph.replay()
        torch.npu.synchronize()
        check(case, cpu_inputs, outputs)
    graph.reset()


def pytest_generate_tests(metafunc):
    if "ascend_case" in metafunc.fixturenames and flaggems_vllm.vendor_name == "ascend":
        cases = load_gate_cases(
            os.environ.get("MEGAGATE_SHAPE_FILE", GATE_SHAPE_FILE),
            quick=metafunc.config.getoption("--quick"),
        )
        metafunc.parametrize("ascend_case", cases, ids=[case.id for case in cases])


@requires_ascend
def test_megagate_graph(ascend_case):
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    validate_graph(
        partial(gate_baseline, ascend_case),
        ascend_case,
        gate_inputs,
        partial(check_gate, native=True),
    )
    validate_graph(
        partial(flaggems_vllm.megagate, **gate_kwargs(ascend_case)),
        ascend_case,
        gate_inputs,
        check_gate,
    )


@requires_ascend
def test_megagate_prepared_streams():
    from flaggems_vllm.runtime.backend._ascend.ops.megagate import prepare_megagate

    case = GateCase("prepared", 5, 2048, 256, 8, "softmax")
    kwargs = gate_kwargs(case)
    first_cpu = gate_inputs(case, 2026)
    second_cpu = gate_inputs(case, 2027)
    first = tuple(t.npu() if t is not None else None for t in first_cpu)
    second = tuple(t.npu() if t is not None else None for t in second_cpu)
    default = torch.npu.current_stream()
    other = torch.npu.Stream()
    prepared = prepare_megagate(*first, **kwargs)
    other.wait_stream(default)
    with torch.npu.stream(other):
        with pytest.raises(AssertionError, match="current stream"):
            flaggems_vllm.megagate(*second, prepared=prepared, **kwargs)
        other_prepared = prepare_megagate(*second, **kwargs)
        other_outputs = flaggems_vllm.megagate(
            *second, prepared=other_prepared, **kwargs
        )
    first_outputs = flaggems_vllm.megagate(*first, prepared=prepared, **kwargs)
    second_outputs = flaggems_vllm.megagate(*second, prepared=prepared, **kwargs)
    torch.npu.synchronize()
    check_gate(case, first_cpu, first_outputs)
    check_gate(case, second_cpu, second_outputs)
    check_gate(case, second_cpu, other_outputs)
    assert all(
        a.data_ptr() != b.data_ptr() for a, b in zip(first_outputs, second_outputs)
    )
    with pytest.raises(AssertionError, match="prepared shape"):
        flaggems_vllm.megagate(first[0][:-1], *first[1:], prepared=prepared, **kwargs)
    with pytest.raises(AssertionError, match="routing parameters"):
        flaggems_vllm.megagate(*first, prepared=prepared, **dict(kwargs, scale=2.0))
    validate_graph(
        partial(flaggems_vllm.megagate, prepared=other_prepared, **kwargs),
        case,
        gate_inputs,
        check_gate,
        stream=other,
    )


@requires_ascend
def test_megagate_v4_flash_no_bias_graph():
    case = GateCase("v4-flash", 5, 4096, 256, 6, "sqrtsoftplus", scale=1.5)

    def inputs(case, seed):
        x, weight, _ = gate_inputs(case, seed)
        if seed == 2026:
            x.zero_()
        return x, weight, None

    def check(case, inputs, outputs):
        check_gate(case, inputs, outputs)
        if not inputs[0].count_nonzero():
            expected = torch.arange(case.topk, dtype=torch.int32).expand(
                case.tokens, -1
            )
            torch.testing.assert_close(outputs[1].cpu(), expected)

    validate_graph(
        partial(flaggems_vllm.megagate, **gate_kwargs(case)), case, inputs, check
    )


@pytest.mark.parametrize(
    "geometry",
    [
        GateCase("all-groups", 7, 384, 48, 5, "sigmoid", groups=48, top_groups=48),
        GateCase("small-weights", 2048, 4096, 128, 5, "softmax"),
    ],
    ids=["all-groups", "small-weights"],
)
@requires_ascend
def test_megagate_general_shapes_graph(geometry):
    validate_graph(
        partial(flaggems_vllm.megagate, **gate_kwargs(geometry)),
        geometry,
        gate_inputs,
        check_gate,
    )


@pytest.fixture
def empty_gate_inputs():
    x = torch.empty((0, 4096), dtype=torch.bfloat16, device=flaggems_vllm.device)
    weight = torch.empty((256, 4096), dtype=torch.bfloat16, device=x.device)
    return x, weight


@requires_ascend
def test_megagate_empty(empty_gate_inputs):
    weights, ids = flaggems_vllm.megagate(*empty_gate_inputs)
    assert ids.shape == weights.shape == (0, 6)
    assert ids.dtype == torch.int64 and weights.dtype == torch.float32


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"output_dtypes": (torch.float32, torch.int8)}, "output_dtypes"),
        ({"logits_dtype": torch.float16}, "logits_dtype"),
        ({"topk": 6.0}, "must be integers"),
        ({"topk": True}, "must be integers"),
        ({"topk": 0}, "topk must be between"),
        ({"scoring": "invalid"}, "Unsupported MegaGate scoring"),
        ({"groups": 0}, "groups must divide experts"),
        ({"groups": 64, "top_groups": 1}, "at least topk experts"),
        ({"scale": float("inf")}, "scale must be finite"),
        ({"prepared": object()}, "Invalid prepared MegaGate handle"),
    ],
)
@requires_ascend
def test_megagate_invalid_parameters(empty_gate_inputs, kwargs, message):
    with pytest.raises(AssertionError, match=message):
        flaggems_vllm.megagate(*empty_gate_inputs, **kwargs)


def v4_route_inputs(case, mode, device):
    # Include padding, text, and the endpoints of the five image sentinels.
    ids = torch.tensor([129257, 1, 2, -1, 129256, 129261, 129262], device=device)
    ids = ids.repeat((case.tokens + 6) // 7)[: case.tokens]
    table = None
    if "hash" in mode:
        table = (
            torch.arange(129263, dtype=torch.int32, device=device)[:, None]
            + torch.arange(case.topk, dtype=torch.int32, device=device)
        ) % case.experts
    bias_vl = None
    if "vision" in mode:
        bias_vl = torch.linspace(-3, 3, case.experts, device=device)
    return dict(input_ids=ids, tid2eid=table, bias_vl=bias_vl)


@pytest.mark.parametrize("mode", ["hash", "vision", "vision-hash"])
@torch.inference_mode()
@requires_ascend
def test_megagate_v4_routes(mode):
    from vllm_ascend.utils import enable_custom_op

    from flaggems_vllm.runtime.backend._ascend.ops.megagate import prepare_megagate

    assert enable_custom_op()
    case = GateCase("v4-flash", 7, 4096, 256, 6, "sqrtsoftplus", scale=1.5)
    x, weight, bias = (t.npu() for t in gate_inputs(case, 2026))
    if "hash" in mode:
        bias = None
    routing = v4_route_inputs(case, mode, x.device)
    kwargs = dict(**gate_kwargs(case), **routing)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        handle = prepare_megagate(x, weight, bias, **kwargs)

    def call():
        return flaggems_vllm.megagate(x, weight, bias, prepared=handle, **kwargs)

    with torch.npu.stream(stream):
        call()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual = call()
    for offset in (0, 1):
        routing["input_ids"][1] = 1 + offset
        torch.npu.synchronize()
        with torch.npu.stream(stream):
            graph.replay()
        stream.synchronize()
        ref_weights, ref_ids = gate_baseline(case, x, weight, bias, **routing)
        eager = flaggems_vllm.megagate(x, weight, bias, **kwargs)
        for weights, ids in (actual, eager):
            torch.testing.assert_close(ids, ref_ids)
            torch.testing.assert_close(weights, ref_weights, rtol=2e-4, atol=2e-5)
            if routing["tid2eid"] is not None:
                assert ids[1, 0].item() == 1 + offset
    graph.reset()


@pytest.mark.parametrize("tokens", [2, 65])
@requires_ascend
def test_megagate_v4_fp32_cutoff(tokens):
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    case = GateCase("v4-flash", tokens, 4096, 256, 6, "sqrtsoftplus", scale=1.5)
    x = torch.zeros((tokens, case.hidden), device="npu")
    weight = torch.zeros((case.experts, case.hidden), device="npu")
    # Experts 5 and 6 straddle K. Their activation difference vanishes in BF16.
    # Place the competing values in opposite halves of a split projection.
    x[:, 0] = x[:, case.hidden // 2] = 1.0
    x[1::2, 0] = 1.001
    x[::2, case.hidden // 2] = 1.001
    weight[:5, 0] = torch.arange(2, 7, device=x.device)
    weight[5, 0] = weight[6, case.hidden // 2] = 1
    weights, ids = flaggems_vllm.megagate(x, weight, **gate_kwargs(case))
    ref_weights, ref_ids = gate_baseline(case, x, weight, None)
    assert ref_ids[:, -1].tolist() == ([6, 5] * ((tokens + 1) // 2))[:tokens]
    torch.testing.assert_close(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("tail", [0, 1])
@requires_ascend
def test_megagate_v4_non_power_of_two_rows(tail):
    from triton.runtime import driver
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()

    # Both geometries select a 96-row Cube tile; the second masks its final row.
    tokens = 96 * driver.active.utils.get_aicore_num() - tail
    case = GateCase("v4-flash", tokens, 4096, 256, 6, "sqrtsoftplus", scale=1.5)
    cpu_inputs = gate_inputs(case, 2026)
    graph, inputs, outputs = capture_graph(
        partial(flaggems_vllm.megagate, **gate_kwargs(case)), cpu_inputs
    )
    graph.replay()
    torch.npu.synchronize()
    weights, ids = outputs
    ref_weights, ref_ids = gate_baseline(case, *inputs)
    ids, order = ids.sort(dim=-1)
    ref_ids, ref_order = ref_ids.sort(dim=-1)
    torch.testing.assert_close(ids, ref_ids)
    torch.testing.assert_close(
        weights.gather(-1, order),
        ref_weights.gather(-1, ref_order),
        rtol=2e-4,
        atol=2e-5,
    )
    graph.reset()


@requires_ascend
def test_megagate_tle_capability_dispatch(monkeypatch):
    import triton.experimental.tle as tle

    from flaggems_vllm.runtime.backend._ascend.ops.megagate import _gate_launch_args

    # This Qwen shape normally selects the hardware sort. Exercise the registry
    # even on older wheels that only export the primitive symbols.
    case = GateCase("qwen-35b", 128, 2048, 256, 8, "softmax")
    x, weight, _ = gate_inputs(case, 2026)
    args = (x.npu(), weight.npu(), None, 8, "softmax", 1, 1, (None,) * 3, x.dtype)
    monkeypatch.setattr(
        tle, "is_tle_supported", lambda names: "raw.call" not in names, raising=False
    )
    _, _, _, options = _gate_launch_args(*args)
    assert not options["HARDWARE_TOPK"]
    check_gate(
        case, (x, weight, None), flaggems_vllm.megagate(*args[:3], **gate_kwargs(case))
    )
    monkeypatch.setattr(tle.dsa.ascend, "sync_block_all", None)
    with pytest.raises(RuntimeError, match="dsa.ascend.sync_block_all"):
        _gate_launch_args(*args)


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
@requires_ascend
def test_megagate_bf16_activation(weight_dtype):
    from flaggems_vllm.runtime.backend._ascend.ops.megagate import prepare_megagate

    case = GateCase("v4-flash", 5, 4096, 256, 6, "sqrtsoftplus", scale=1.5)
    x, weight, bias = gate_inputs(case, 2028)
    inputs = (x.bfloat16(), weight.to(weight_dtype), bias)
    tensors = tuple(t.npu() for t in inputs)
    handle = prepare_megagate(*tensors, **gate_kwargs(case))
    for prepared in (None, handle):
        result = flaggems_vllm.megagate(
            *tensors, prepared=prepared, **gate_kwargs(case)
        )
        check_gate(case, inputs, result)


@requires_ascend
def test_megagate_prepared_route_dtype():
    from flaggems_vllm.runtime.backend._ascend.ops.megagate import prepare_megagate

    case = GateCase("v4-flash", 3, 128, 16, 2, "sqrtsoftplus")
    x, weight, bias = (t.npu() for t in gate_inputs(case, 2026))
    routing = v4_route_inputs(case, "hash", x.device)
    kwargs = dict(**gate_kwargs(case), **routing)
    handle = prepare_megagate(x, weight, bias, **kwargs)
    kwargs["input_ids"] = routing["input_ids"].int()
    with pytest.raises(AssertionError, match="dtypes"):
        flaggems_vllm.megagate(x, weight, bias, prepared=handle, **kwargs)


@requires_ascend
def test_megagate_group_cutoff_tie():
    case = GateCase("group-tie", 1, 128, 6, 2, "sigmoid", 3, 1)
    ranking = torch.tensor([0.9, 0.8, 0.95, 0.750001, 0.6, 0.7])
    assert _valid_group_tie(case, ranking, torch.tensor([0, 1]))
    assert _valid_group_tie(case, ranking, torch.tensor([2, 3]))
    assert not _valid_group_tie(case, ranking, torch.tensor([0, 2]))
    assert not _valid_group_tie(case, ranking, torch.tensor([4, 5]))


@pytest.mark.parametrize(
    "geometry",
    [
        GateCase("qwen-35b", 2, 128, 16, 2, "softmax"),
        GateCase("qwen-35b", 32, 2048, 256, 8, "softmax"),
        GateCase("qwen-397b", 432, 4096, 512, 10, "softmax"),
    ],
    ids=["minimal", "256-experts", "512-experts"],
)
@requires_ascend
def test_megagate_qwen_logits_rounding(geometry):
    from vllm_ascend.utils import enable_custom_op

    from flaggems_vllm.runtime.backend._ascend.ops.megagate import prepare_megagate

    assert enable_custom_op()
    case = geometry
    x = torch.zeros((case.tokens, case.hidden), dtype=torch.bfloat16, device="npu")
    weight = torch.zeros((case.experts, case.hidden), dtype=x.dtype, device=x.device)
    # 1 and 1 + 2**-10 are distinct FP32 dot products but the same BF16 logit.
    x[:, 0] = 1
    x[::2, case.hidden // 2] = 2**-10
    x[1::2, case.hidden // 2] = -(2**-10)
    weight[: case.topk - 1, 0] = torch.arange(case.topk, 1, -1, device=x.device)
    weight[case.topk - 1 : case.topk + 1, 0] = 1
    weight[case.topk, case.hidden // 2] = 1
    kwargs = gate_kwargs(case)
    native_weights, native_ids = gate_baseline(case, x, weight, None)
    handle = prepare_megagate(x, weight, **kwargs)
    for prepared in (None, handle):
        weights, ids = flaggems_vllm.megagate(x, weight, prepared=prepared, **kwargs)
        torch.testing.assert_close(ids.int(), native_ids)
        torch.testing.assert_close(weights.bfloat16(), native_weights)
    fp32 = dict(kwargs, logits_dtype=torch.float32)
    _, ids = flaggems_vllm.megagate(x, weight, **fp32)
    assert ids[:, -1].tolist() == [case.topk, case.topk - 1] * (case.tokens // 2)
    assert native_ids[0, -1].item() == native_ids[1, -1].item()
    with pytest.raises(AssertionError, match="routing parameters"):
        flaggems_vllm.megagate(x, weight, prepared=handle, **fp32)


@pytest.mark.parametrize("weight_out", [torch.float32, torch.bfloat16])
@requires_ascend
def test_megagate_direct_outputs(weight_out):
    from flaggems_vllm.runtime.backend._ascend.ops.megagate import prepare_megagate

    case = GateCase("qwen-35b", 5, 2048, 256, 8, "softmax")
    args = tuple(t.npu() if t is not None else None for t in gate_inputs(case, 2026))
    kwargs = gate_kwargs(case)
    weights, ids = flaggems_vllm.megagate(*args, **kwargs)
    kwargs["output_dtypes"] = (weight_out, torch.int32)
    handle = prepare_megagate(*args, **kwargs)
    for prepared in (None, handle):
        out_weights, out_ids = flaggems_vllm.megagate(
            *args, **kwargs, prepared=prepared
        )
        torch.testing.assert_close(out_ids, ids.int(), rtol=0, atol=0)
        torch.testing.assert_close(out_weights, weights.to(weight_out), rtol=0, atol=0)
    with pytest.raises(AssertionError, match="routing parameters"):
        flaggems_vllm.megagate(*args, prepared=handle, **gate_kwargs(case))


@pytest.mark.parametrize(
    "geometry",
    [
        GateCase("v32", 16385, 4096, 256, 8, "sigmoid", 8, 4, 2.5),
        GateCase("v4-flash", 8193, 4096, 256, 6, "sqrtsoftplus", scale=1.5),
    ],
    ids=["bf16", "fp32"],
)
@requires_ascend
def test_megagate_long_prepared_replay(geometry):
    from flaggems_vllm.runtime.backend._ascend.ops.megagate import prepare_megagate

    # Exercise flag reuse and a tail tile with different input and weight values.
    case = geometry
    kwargs = dict(**gate_kwargs(case), output_dtypes=(torch.float32, torch.int32))
    tensors = tuple(t.npu() for t in gate_inputs(case, 2026))
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        handle = prepare_megagate(*tensors, **kwargs)
    validate_graph(
        partial(flaggems_vllm.megagate, prepared=handle, **kwargs),
        case,
        gate_inputs,
        partial(check_gate, native=True),
        stream=stream,
    )


@pytest.mark.parametrize(
    "experts,scoring,topk",
    [(384, "sigmoid", 8), (256, "softmax", 8), (512, "softmax", 10)],
)
@requires_ascend
def test_megagate_flat_topk_ties(experts, scoring, topk):
    x = torch.zeros((144, 2048), device="npu", dtype=torch.bfloat16)
    w = x.new_zeros((experts, x.shape[1]))
    bias = (
        x.new_zeros((experts,), dtype=torch.float32) if scoring == "sigmoid" else None
    )
    logits_dtype = torch.float32 if bias is not None else torch.bfloat16
    weights, ids = flaggems_vllm.megagate(
        x,
        w,
        bias,
        scoring=scoring,
        topk=topk,
        scale=1.0,
        logits_dtype=logits_dtype,
        output_dtypes=(logits_dtype, torch.int32),
    )
    expected_ids = torch.arange(topk, dtype=torch.int32).expand(x.shape[0], -1)
    torch.testing.assert_close(ids.cpu(), expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(
        weights.cpu(), torch.full(weights.shape, 1 / topk, dtype=logits_dtype)
    )


@pytest.mark.parametrize(
    "experts,tokens", [(256, 129), (256, 1028), (384, 433), (384, 1032)]
)
@requires_ascend
def test_megagate_sigmoid_group_and_expert_ties(experts, tokens):
    x = torch.zeros((tokens, 7168), dtype=torch.bfloat16, device="npu")
    weight = x.new_zeros((experts, x.shape[1]))
    bias = torch.zeros(experts)
    bias[2::32] = 0.25
    bias[31::32] = 0.125
    # The final group's maximum is larger, but its two largest scores
    # have the same sum as every other group's.
    bias[-32:] = 0
    bias[-1] = 0.375
    grouped = experts == 256
    weights, ids = flaggems_vllm.megagate(
        x,
        weight,
        bias.npu(),
        scoring="sigmoid",
        topk=8,
        groups=8 if grouped else 1,
        top_groups=4 if grouped else 1,
        scale=1.0,
        output_dtypes=(torch.float32, torch.int32),
    )
    if grouped:
        expected = [2, 34, 66, 98, 31, 63, 95, 127]
    else:
        expected = [383, 2, 34, 66, 98, 130, 162, 194]
    expected_ids = torch.tensor(expected, dtype=torch.int32).expand(tokens, -1)
    torch.testing.assert_close(ids.cpu(), expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(weights.cpu(), torch.full((tokens, 8), 0.125))


@requires_ascend
def test_megagate_prepared_fp32_topk():
    from flaggems_vllm.runtime.backend._ascend.ops.megagate import prepare_megagate

    geometry = GateCase("v4-flash", 64, 4096, 256, 6, "sqrtsoftplus", scale=1.5)
    x = torch.zeros((64, 4096), device="npu")
    weight = x.new_zeros((256, 4096))
    bias = torch.zeros(256)
    bias[31::32] = 1
    bias = bias.npu()
    kw = gate_kwargs(geometry)
    h = prepare_megagate(x, weight, bias, **kw)
    fn = partial(flaggems_vllm.megagate, prepared=h, **kw)
    weights, ids = fn(x, weight, bias)
    expected = torch.arange(31, 192, 32, dtype=torch.int32).expand(64, -1)
    torch.testing.assert_close(ids.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(weights.cpu(), torch.full((64, 6), 0.25))
    second = fn(x, weight, bias)
    for first, other in zip((weights, ids), second):
        assert first.is_contiguous() and other.is_contiguous()
        assert first.data_ptr() != other.data_ptr()
    with pytest.raises(AssertionError, match="contiguous"):
        fn(x.new_empty((64, 8192))[:, ::2], weight, bias)
    with pytest.raises(AssertionError, match="bias"):
        fn(x, weight, bias[:-1])


HYGON_MEGAGATE_AVAILABLE = (
    flaggems_vllm.vendor_name == "hygon"
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936")
)


@dataclass(frozen=True)
class HygonMegaGateProfile:
    name: str
    hidden: int
    experts: int
    topk: int
    scale: float
    routing: str
    tokens: tuple[int, ...]


# Exact supported shapes in FlagGems-vllm PR #1196 at ac152112.
HYGON_PROFILES = (
    HygonMegaGateProfile(
        "dsv4_flash",
        4096,
        256,
        6,
        1.5,
        "sqrtsoftplus",
        (1028, 2048, 3076, 3805, 4100, 4835, 7884, 8221, 13021, 16384),
    ),
    HygonMegaGateProfile(
        "dsv32",
        7168,
        256,
        8,
        2.5,
        "grouped_sigmoid",
        (1028, 1756, 2048, 3076, 3805, 8276, 12292, 12372, 14305, 16384),
    ),
    HygonMegaGateProfile(
        "qwen_h2048_e256_k8",
        2048,
        256,
        8,
        1.0,
        "softmax",
        (
            1034,
            1035,
            1036,
            1352,
            2048,
            3104,
            4107,
            4108,
            4138,
            4434,
            4435,
            4436,
            9309,
            9330,
            11469,
            13421,
            13422,
            16384,
        ),
    ),
    HygonMegaGateProfile(
        "qwen_h4096_e512_k10",
        4096,
        512,
        10,
        1.0,
        "softmax",
        (1035, 1036, 2048, 4107, 4108, 4434, 4435, 5240, 8214, 13421, 13422, 16384),
    ),
)


HYGON_CASES = tuple(
    (profile, tokens) for profile in HYGON_PROFILES for tokens in profile.tokens
)


def prepare_hygon_megagate(profile, x, weight, bias):
    context = flaggems_vllm.create_megagate_context(profile=profile.name)
    context.prepare(x)
    return partial(
        flaggems_vllm.megagate, x, weight, bias, profile=profile.name, context=context
    )


def make_hygon_inputs(profile, tokens):
    generator = torch.Generator(device="cuda").manual_seed(20261112 + tokens)
    x = torch.randn(
        (tokens, profile.hidden),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight = torch.randn(
        (profile.experts, profile.hidden),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).mul_(profile.hidden**-0.5)
    bias = None
    if profile.routing != "softmax":
        bias = torch.randn(
            (profile.experts,), device="cuda", dtype=torch.float32, generator=generator
        ).mul_(0.01)
    return x, weight, bias


def _hygon_project(profile, x, weight):
    if profile.routing == "sqrtsoftplus":
        return torch.mm(x, weight.T, out_dtype=torch.float32)
    return torch.mm(x, weight.T)


def capture_hygon_graph(run, calls):
    for _ in range(5):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        for _ in range(calls):
            result = run()
    graph.replay()
    return graph, result


def _count_hygon_kernel_nodes(graph):
    hip = ctypes.CDLL("libgalaxyhip.so.5")
    handle = ctypes.c_void_p(graph.raw_cuda_graph())
    node_count = ctypes.c_size_t()
    byref = ctypes.byref
    if hip.hipGraphGetNodes(handle, None, byref(node_count)):
        raise RuntimeError("hipGraphGetNodes failed")
    nodes = (ctypes.c_void_p * node_count.value)()
    if hip.hipGraphGetNodes(handle, nodes, byref(node_count)):
        raise RuntimeError("hipGraphGetNodes failed")
    kernels = 0
    for node in nodes:
        kind = ctypes.c_int()
        if hip.hipGraphNodeGetType(ctypes.c_void_p(node), byref(kind)):
            raise RuntimeError("hipGraphNodeGetType failed")
        # The DTK runtime reports native kernel nodes as type 200.
        if kind.value == 4:
            raise RuntimeError("Nested graph nodes require separate launch accounting")
        kernels += kind.value in (0, 200)
    return kernels


def _check_hygon_routing(profile, logits, bias, result):
    weights, indices = result
    expected_shape = (logits.shape[0], profile.topk)
    index_dtype = torch.int64 if profile.routing == "sqrtsoftplus" else torch.int32
    assert weights.shape == indices.shape == expected_shape
    assert weights.dtype == torch.float32 and indices.dtype == index_dtype
    ids = indices.long()
    sorted_ids = ids.sort(dim=-1).values
    assert (sorted_ids[:, 1:] != sorted_ids[:, :-1]).all()

    logits = logits.float()
    if profile.routing == "softmax":
        # Renormalizing the selected full-softmax weights is equivalent to this.
        ranking = logits
        expected_weights = logits.gather(1, ids).softmax(dim=-1)
    else:
        scores = (
            F.softplus(logits).sqrt()
            if profile.routing == "sqrtsoftplus"
            else logits.sigmoid()
        )
        ranking = scores + bias
        if profile.routing == "grouped_sigmoid":
            grouped = ranking.view(-1, 8, 32)
            group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
            group_ids = group_scores.topk(4, dim=-1).indices
            mask = torch.zeros_like(group_scores, dtype=torch.bool)
            mask.scatter_(1, group_ids, True)
            ranking = grouped.masked_fill(~mask.unsqueeze(-1), -torch.inf).flatten(1)
        selected = scores.gather(1, ids)
        expected_weights = selected / selected.sum(dim=-1, keepdim=True) * profile.scale

    # Compare ranking values to allow equivalent expert ids at exact score ties.
    selected_ranks = ranking.gather(1, ids).sort(dim=-1, descending=True).values
    expected_ranks = ranking.topk(profile.topk, dim=-1).values
    torch.testing.assert_close(selected_ranks, expected_ranks, rtol=0, atol=2e-6)
    torch.testing.assert_close(weights, expected_weights, rtol=5e-3, atol=5e-4)


def _check_bf16_softmax_boundary(exact_logits, result):
    weights, indices = result
    assert weights.shape == indices.shape and indices.dtype == torch.int32
    assert weights.dtype == torch.float32
    ids = indices.long()
    ordered = ids.sort(dim=-1).values
    assert (ordered[:, 1:] != ordered[:, :-1]).all()

    # Bound FP32 accumulation error before rounding each logit to BF16.
    # Only values within this interval of a BF16 midpoint can round differently.
    lower = (exact_logits - 1e-5).to(torch.bfloat16).float()
    upper = (exact_logits + 1e-5).to(torch.bfloat16).float()
    low_selected = lower.gather(1, ids)
    high_selected = upper.gather(1, ids)
    max_excluded = lower.scatter(1, ids, -torch.inf).amax(dim=1)
    assert (high_selected.amin(dim=1) >= max_excluded).all()

    low_exp = low_selected.exp()
    high_exp = high_selected.exp()
    weight_min = low_exp / (low_exp + high_exp.sum(dim=1, keepdim=True) - high_exp)
    weight_max = high_exp / (high_exp + low_exp.sum(dim=1, keepdim=True) - low_exp)
    assert ((weights >= weight_min - 5e-5) & (weights <= weight_max + 5e-5)).all()
    torch.testing.assert_close(weights.sum(dim=1), torch.ones_like(max_excluded))


def _check_hygon_megagate(profile, logits, x, weight, bias, result):
    assert result[0].shape == result[1].shape == (x.shape[0], profile.topk)
    try:
        _check_hygon_routing(profile, logits, bias, result)
    except AssertionError:
        if logits.dtype != torch.bfloat16:
            raise
        # Independent wide accumulation adjudicates BF16 rounding boundaries.
        exact_logits = x.double() @ weight.T.double()
        if profile.routing == "softmax":
            _check_bf16_softmax_boundary(exact_logits, result)
        else:
            try:
                _check_hygon_routing(
                    profile, exact_logits.to(torch.bfloat16), bias, result
                )
            except AssertionError:
                # Require a complete grouped routing match to an attainable
                # BF16 projection on either side of an FP32 rounding boundary.
                for offset in (-1e-5, 1e-5):
                    rounded = (exact_logits + offset).to(torch.bfloat16)
                    try:
                        _check_hygon_routing(profile, rounded, bias, result)
                    except AssertionError:
                        continue
                    return True
                raise


@pytest.mark.skipif(not HYGON_MEGAGATE_AVAILABLE, reason="Requires Hygon gfx936")
@pytest.mark.parametrize(
    "profile,tokens",
    [pytest.param(p, t, id=f"{p.name}-T{t}") for p, t in HYGON_CASES],
)
@torch.inference_mode()
def test_megagate_hygon(profile, tokens):
    x, weight, bias = make_hygon_inputs(profile, tokens)
    run = prepare_hygon_megagate(profile, x, weight, bias)
    graph, result = capture_hygon_graph(run, 1)
    assert _count_hygon_kernel_nodes(graph) == 1
    _check_hygon_megagate(
        profile, _hygon_project(profile, x, weight), x, weight, bias, result
    )

    # Changing the input between replays checks reuse of the prepared workspace.
    x.neg_()
    graph.replay()
    _check_hygon_megagate(
        profile, _hygon_project(profile, x, weight), x, weight, bias, result
    )


@pytest.mark.skipif(not HYGON_MEGAGATE_AVAILABLE, reason="Requires Hygon gfx936")
class TestHygonMegaGateContext:
    @pytest.mark.parametrize("profile", HYGON_PROFILES, ids=lambda p: p.name)
    @torch.inference_mode()
    def test_short_and_direct(self, profile):
        x, weight, bias = make_hygon_inputs(profile, 17)
        run = prepare_hygon_megagate(profile, x, weight, bias)
        logits = _hygon_project(profile, x, weight)
        graph, result = capture_hygon_graph(run, 1)
        assert _count_hygon_kernel_nodes(graph) == 1
        _check_hygon_megagate(profile, logits, x, weight, bias, result)
        direct = flaggems_vllm.megagate(x, weight, bias, profile=profile.name)
        _check_hygon_megagate(profile, logits, x, weight, bias, direct)

    @pytest.mark.parametrize("profile", HYGON_PROFILES[2:], ids=lambda p: p.name)
    @torch.inference_mode()
    def test_qwen_topk_ties(self, profile):
        # Leave a single valid row in the last 16-row extension on Qwen 397B.
        tokens = 35 * 144 + 129 if profile.experts == 512 else 1025
        x, weight, bias = make_hygon_inputs(profile, tokens)
        # Sixteen equal winners span all four expert blocks. A tie at the
        # cutoff favors lower expert IDs.
        stride = profile.experts // 16
        weight.zero_()
        weight[::stride, 0] = 1
        x[:, 0] = 1
        run = prepare_hygon_megagate(profile, x, weight, bias)
        graph, (weights, indices) = capture_hygon_graph(run, 1)
        assert _count_hygon_kernel_nodes(graph) == 1
        expected = torch.arange(profile.topk, device=x.device, dtype=indices.dtype)
        assert torch.equal(indices, (expected * stride).expand_as(indices))
        torch.testing.assert_close(weights, torch.full_like(weights, 1 / profile.topk))

        x[:, 0] = -1
        graph.replay()
        assert torch.equal(indices, (expected + 1).expand_as(indices))
        torch.testing.assert_close(weights, torch.full_like(weights, 1 / profile.topk))

    @pytest.mark.parametrize("warps", [8, 4])
    @torch.inference_mode()
    def test_qwen_routing_stays_in_tile(self, warps):
        # The public API launches the full grid. This check isolates one tile.
        from flaggems_vllm.runtime.backend._hygon.mega.megagate.kernels import (  # noqa: flaggems_vllm_dispatch
            _qwen_pruned_megagate,
        )

        # Launch only the first tile's four expert blocks. The next tile must
        # keep its sentinels even when the final batch has 48 or 16 spare rows.
        tokens, tile_rows = 192, 144
        profile = HYGON_PROFILES[-1]
        x, weight, _ = make_hygon_inputs(profile, tokens)
        partial = torch.zeros((tokens, 4 * 16), dtype=torch.int32, device=x.device)
        arrivals = partial.new_zeros(1)
        ids = partial.new_full((tokens, profile.topk), -1)
        weights = ids.float()
        _qwen_pruned_megagate[(4,)](
            x,
            weight,
            partial,
            arrivals,
            weights,
            ids,
            tokens,
            H=profile.hidden,
            E=profile.experts,
            TOPK=profile.topk,
            SCALE=profile.scale,
            BM=128,
            BN=128,
            TRANSPOSE=True,
            ROWS=8 * warps,
            BK=64,
            GROUP_M=0,
            WARPS=warps,
            TOKEN_ROWS=tile_rows,
            UNROLL=warps,
            ACTIVATION_ORDER=None,
            num_warps=warps,
            num_stages=1,
            matrix_instr_nonkdim=16,
            kpack=2,
            num_ldmatrixes=0,
        )
        assert (ids[:tile_rows] >= 0).all()
        assert (weights[:tile_rows] >= 0).all()
        assert (ids[tile_rows:] == -1).all()
        assert (weights[tile_rows:] == -1).all()

    @torch.inference_mode()
    def test_stream_and_graph_ownership(self):
        profile = HYGON_PROFILES[1]
        x, weight, bias = make_hygon_inputs(profile, 1028)
        other = x.neg()
        first = prepare_hygon_megagate(profile, x, weight, bias)
        second = prepare_hygon_megagate(profile, other, weight, bias)
        first()
        second()
        streams = [torch.cuda.Stream() for _ in range(2)]
        with torch.cuda.stream(streams[0]), pytest.raises(
            RuntimeError, match="eager stream"
        ):
            first()

        # Capture twice on the same stream. Stream identity alone cannot
        # distinguish these two graphs when they are replayed concurrently.
        graphs = [torch.cuda.CUDAGraph(keep_graph=True) for _ in range(2)]
        with torch.cuda.graph(graphs[0], stream=streams[0]):
            a = first()
        with torch.cuda.graph(graphs[1], stream=streams[0]):
            with pytest.raises(RuntimeError, match="graph capture"):
                first()
            b = second()
        for graph in graphs:
            assert _count_hygon_kernel_nodes(graph) == 1

        for _ in range(4):
            for stream, graph in zip(streams, graphs):
                with torch.cuda.stream(stream):
                    graph.replay()
            # The eager stream has separate counters, even for a captured plan.
            eager = first()
        torch.cuda.synchronize()
        for inp, result in ((x, a), (other, b), (x, eager)):
            _check_hygon_megagate(
                profile, _hygon_project(profile, inp, weight), inp, weight, bias, result
            )

    @torch.inference_mode()
    def test_serial_graph_pool(self):
        profile = HYGON_PROFILES[-1]
        pool = torch.cuda.graph_pool_handle()
        captures = []
        for tokens in (5240, 2048):
            x, weight, bias = make_hygon_inputs(profile, tokens)
            run = prepare_hygon_megagate(profile, x, weight, bias)
            run()
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, pool=pool):
                result = run()
            captures.append((run, graph, result))
        for _ in range(2):
            for run, graph, result in captures:
                x, weight, bias = run.args
                x.neg_()
                graph.replay()
                _check_hygon_megagate(
                    profile, _hygon_project(profile, x, weight), x, weight, bias, result
                )


# MetaX uses the same model shapes as Hopper, with a prepared context per stream.
requires_metax = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available(),
    reason="Requires MetaX GPU",
)


def _metax_kernels():
    # Only the configuration types and launcher wiring are backend-specific.
    # Exercise the operator itself through flaggems_vllm.megagate.
    from flaggems_vllm.runtime.backend._metax.mega.megagate import (  # noqa: flaggems_vllm_dispatch
        kernels,
    )

    return kernels


def metax_case(profile, tokens):
    scoring = {
        "sqrt_softplus_bias": "sqrtsoftplus",
        "grouped_sigmoid_bias": "sigmoid",
        "softmax": "softmax",
    }[profile.routing]
    return GateCase(
        profile.name,
        tokens,
        profile.hidden,
        profile.experts,
        profile.topk,
        scoring,
        groups=profile.expert_group_count or 1,
        top_groups=profile.topk_group or 1,
        scale=profile.routed_scaling_factor,
    )


METAX_CASES = tuple(
    metax_case(profile, tokens)
    for profile in PROFILES.values()
    for tokens in profile.supported_tokens
)


def metax_spec(case):
    fp32 = case.scoring == "sqrtsoftplus"
    return _metax_kernels().GateSpec(
        top_k=case.topk,
        scoring=case.scoring,
        logit_dtype=torch.float32 if fp32 else torch.bfloat16,
        groups=case.groups,
        top_groups=case.top_groups,
        scale=case.scale,
        index_dtype=torch.int64 if fp32 else torch.int32,
    )


def _metax_inputs(profile):
    tokens = profile.tokens
    generator = torch.Generator(device="cuda").manual_seed(20261112 + tokens)
    options = dict(device="cuda", dtype=torch.bfloat16, generator=generator)
    x = torch.randn((tokens, profile.hidden), **options)
    w = torch.randn((profile.experts, profile.hidden), **options).mul_(
        profile.hidden**-0.5
    )
    bias = None
    if profile.scoring != "softmax":
        bias = torch.randn(profile.experts, device="cuda", generator=generator).mul_(
            0.01
        )
    return x, w, bias


def prepare_metax_megagate(x, w, bias, spec):
    context = _metax_kernels().MegaGateContext(spec)
    context.prepare(x, w.shape[0])
    return partial(flaggems_vllm.megagate, x, w, bias, spec=spec, context=context)


def assert_eager_launch_count(run, count=1):
    # Initialize any one-time driver state and compile outside the trace.
    run()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        result = run()
        torch.cuda.synchronize()
    kernels = [
        event.name
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    assert len(kernels) == count, kernels
    if count:
        assert all("megagate" in name for name in kernels), kernels
    return result


def _check_routes(spec, logits, bias, result):
    weights, ids = result
    assert weights.shape == ids.shape == (logits.shape[0], spec.top_k)
    assert weights.dtype == torch.float32 and ids.dtype == spec.index_dtype
    ids = ids.long()
    assert ((ids >= 0) & (ids < logits.shape[1])).all()
    ordered = ids.sort(dim=1).values
    assert (ordered[:, 1:] != ordered[:, :-1]).all()

    logits = logits.float()
    if spec.scoring == "softmax":
        scores = logits.softmax(dim=-1)
        ranking = logits if bias is None and spec.groups == 1 else scores
    elif spec.scoring == "sigmoid":
        scores = logits.sigmoid()
        ranking = scores
    else:
        scores = F.softplus(logits).sqrt()
        ranking = scores
    if bias is not None:
        ranking = ranking + bias
    if spec.top_groups < spec.groups:
        grouped = ranking.reshape(
            logits.shape[0], spec.groups, logits.shape[1] // spec.groups
        )
        group_scores = grouped.topk(
            min(2 if bias is not None else 1, grouped.shape[-1]), dim=-1
        ).values.sum(-1)
        group_ids = group_scores.argsort(descending=True, stable=True)[
            :, : spec.top_groups
        ]
        mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(
            1, group_ids, True
        )
        ranking = grouped.masked_fill(~mask.unsqueeze(-1), -torch.inf).flatten(1)
    expected_ranks = ranking.topk(spec.top_k, dim=-1).values
    selected_ranks = ranking.gather(1, ids).sort(dim=-1, descending=True).values
    torch.testing.assert_close(selected_ranks, expected_ranks, rtol=0, atol=4e-6)
    expected = scores.gather(1, ids)
    if spec.renormalize:
        total = expected.sum(dim=-1, keepdim=True)
        expected = expected / torch.where(total > 0, total, 1.0)
    torch.testing.assert_close(weights, expected * spec.scale, rtol=5e-3, atol=5e-4)


def check_projection(spec, x, w, bias, result, context=None):
    logits = x.float() @ w.float().T
    try:
        _check_routes(spec, logits.to(spec.logit_dtype), bias, result)
    except AssertionError:
        if spec.logit_dtype != torch.bfloat16 or context is None:
            raise
        # Bound the FP32 summation error before BF16 rounding. Check every
        # projected element, then check the full routing against that projection.
        exact = x.double() @ w.double().T
        lower = (exact - 1e-5).bfloat16()
        upper = (exact + 1e-5).bfloat16()
        actual = context._workspace[1][:, : w.shape[0]]
        assert ((lower <= actual) & (actual <= upper)).all()
        _check_routes(spec, actual, bias, result)


@requires_metax
@pytest.mark.parametrize("profile", METAX_CASES, ids=lambda case: case.id)
@torch.inference_mode()
def test_megagate_metax(profile):
    x, w, bias = _metax_inputs(profile)
    spec = metax_spec(profile)
    run = prepare_metax_megagate(x, w, bias, spec)
    context = run.keywords["context"]
    eager_result = assert_eager_launch_count(run)
    check_projection(spec, x, w, bias, eager_result, context)
    result = run()
    check_projection(spec, x, w, bias, result, context)

    # Reuse the prepared context with modified input storage.
    x.neg_()
    w.mul_(0.75)
    if bias is not None:
        bias.neg_()
    result = run()
    check_projection(spec, x, w, bias, result, context)


@requires_metax
@pytest.mark.parametrize(
    "tokens,hidden,experts,top_k,scoring,groups,top_groups,normalize",
    [
        (0, 37, 11, 3, "softmax", 1, 1, True),
        (1, 127, 1, 1, "sigmoid", 1, 1, False),
        (19, 197, 70, 13, "softmax", 1, 1, False),
        (87, 257, 45, 7, "sigmoid", 9, 3, True),
        (257, 333, 69, 9, "sqrtsoftplus", 3, 2, True),
        (1039, 2071, 129, 5, "softmax", 1, 1, True),
    ],
)
@torch.inference_mode()
def test_megagate_general_shapes(
    tokens, hidden, experts, top_k, scoring, groups, top_groups, normalize
):
    spec = _metax_kernels().GateSpec(
        top_k, scoring, torch.float32, groups, top_groups, normalize, 1.25
    )
    options = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((hidden, tokens), **options).T
    w = torch.randn((experts, hidden * 2), **options)[:, ::2].mul_(hidden**-0.5)
    bias = torch.randn(experts, device="cuda") * 0.01
    result = assert_eager_launch_count(
        partial(flaggems_vllm.megagate, x, w, bias, spec=spec), int(tokens > 0)
    )
    check_projection(spec, x, w, bias, result)


@requires_metax
@pytest.mark.parametrize("python_only", [False, True])
@pytest.mark.parametrize(
    "profile",
    [metax_case(PROFILES[name], 1035) for name in ("dsv4_flash", "qwen_h2048_e256_k8")],
    ids=lambda case: case.id,
)
@torch.inference_mode()
def test_megagate_stream_and_batch_reuse(profile, python_only, monkeypatch):
    kernels = _metax_kernels()

    if python_only:
        monkeypatch.setattr(kernels, "_native_launcher", lambda: None)
    spec = metax_spec(profile)
    x, weight, bias = _metax_inputs(profile)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    batches = [x, -x]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(streams[0]):
        context = kernels.MegaGateContext(spec)
        context.prepare(x, weight.shape[0])
    pending = []
    for tokens in (1035, 1, 1035, 1, 1035, 33, 1, 1035):
        for stream, batch in zip(streams, batches):
            with torch.cuda.stream(stream):
                view = batch[:tokens]
                result = flaggems_vllm.megagate(
                    view, weight, bias, spec=spec, context=context
                )
                pending.append((view, result))
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    assert len(context._variants) == 3
    assert len({v.data_ptr() for _, pair in pending for v in pair}) == 2 * len(pending)
    # Check each input against an independent serial execution, including the
    # bounded BF16 projection error check used by the model-shape tests.
    for view, result in pending:
        serial = prepare_metax_megagate(view, weight, bias, spec)
        expected = serial()
        check_projection(spec, view, weight, bias, expected, serial.keywords["context"])
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    if python_only:
        assert context._compiled and not context._native
    elif kernels._native_launcher() is not None:
        assert context._native


@requires_metax
@pytest.mark.parametrize(
    "profile",
    [
        GateCase("softmax_e512", 3867, 1536, 512, 10, "softmax", scale=1.0),
        GateCase("softmax_e512_split", 1793, 1536, 512, 10, "softmax", scale=1.0),
        GateCase("softmax_e512_single_wave", 2191, 2560, 512, 10, "softmax", scale=1.0),
        GateCase("sqrtsoftplus_e256", 6501, 2048, 256, 7, "sqrtsoftplus", scale=1.7),
    ],
    ids=lambda case: case.id,
)
@torch.inference_mode()
def test_megagate_prepared_geometry(profile):
    x, weight, bias = _metax_inputs(profile)
    x[0].zero_()
    spec = metax_spec(profile)
    run = prepare_metax_megagate(x, weight, bias, spec)
    result = assert_eager_launch_count(run)
    check_projection(spec, x, weight, bias, result, run.keywords["context"])
    if spec.scoring == "softmax":
        ids = result[1]
        expected = torch.arange(spec.top_k, device=x.device, dtype=ids.dtype)
        torch.testing.assert_close(ids[0], expected)


@requires_metax
@pytest.mark.parametrize("height", [112, 272])
@torch.inference_mode()
def test_megagate_full_height_pair_tiles(height):
    processors = torch.cuda.get_device_properties(0).multi_processor_count
    tokens = height * (processors // 2)
    x = torch.randn((tokens, 512), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((512, 512), device=x.device, dtype=x.dtype).mul_(512**-0.5)
    spec = _metax_kernels().GateSpec(top_k=10)
    run = prepare_metax_megagate(x, weight, None, spec)
    result = assert_eager_launch_count(run)
    check_projection(spec, x, weight, None, result, run.keywords["context"])


@requires_metax
@torch.inference_mode()
def test_megagate_dual_projection_without_bias():
    processors = torch.cuda.get_device_properties(0).multi_processor_count
    tokens = 139 * processors + 1
    x = torch.randn((tokens, 1024), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((256, 1024), device=x.device, dtype=x.dtype).mul_(1024**-0.5)
    spec = _metax_kernels().GateSpec(
        top_k=7, scoring="sqrtsoftplus", logit_dtype=torch.float32, renormalize=False
    )
    run = prepare_metax_megagate(x, weight, None, spec)
    result = assert_eager_launch_count(run)
    check_projection(spec, x, weight, None, result, run.keywords["context"])


@requires_metax
@torch.inference_mode()
def test_megagate_compact_ties():
    options = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((33, 193), **options)
    w = torch.zeros((137, 193), **options)
    spec = _metax_kernels().GateSpec(top_k=11)
    weights, ids = flaggems_vllm.megagate(x, w, spec=spec)
    expected_ids = torch.arange(11, device="cuda", dtype=torch.int32).expand_as(ids)
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(weights, torch.full_like(weights, 1 / 11))


@requires_metax
@pytest.mark.parametrize(
    "groups,top_groups,normalize", [(1, 1, False), (5, 2, True), (5, 2, False)]
)
@torch.inference_mode()
def test_megagate_softmax_bias_and_groups(groups, top_groups, normalize):
    """Rank with bias, then gather unbiased scores using the full denominator."""
    spec = _metax_kernels().GateSpec(
        7, groups=groups, top_groups=top_groups, renormalize=normalize, scale=1.25
    )
    options = dict(device="cuda", dtype=torch.bfloat16)
    # Exactly representable logits remove any ambiguity from BF16 rounding.
    x = torch.zeros((67, 1024), **options)
    x[:, 0] = 1
    weight = torch.zeros((145, 1024), **options)
    weight[:, 0] = torch.arange(145, device="cuda") / 64
    bias = torch.zeros(145, device="cuda")
    bias[:2] = 1
    run = prepare_metax_megagate(x, weight, bias, spec)
    for correction in (1.0, -1.0, 1.0):
        bias[:2] = correction
        weights, ids = run()
        _check_routes(spec, weight[:, 0].expand(x.shape[0], -1), bias, (weights, ids))
        assert (ids[:, 0] == (1 if correction > 0 else 144)).all()


@requires_metax
@torch.inference_mode()
def test_megagate_prepared_launch_hook():
    import triton

    options = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((19, 128), **options)
    w = torch.randn((64, 128), **options)
    run = prepare_metax_megagate(x, w, None, _metax_kernels().GateSpec(top_k=4))
    run()
    observed = []
    hook = observed.append
    chain = triton.knobs.runtime.launch_enter_hook
    if not hasattr(chain, "add"):
        pytest.skip("Triton launch hook chains are unavailable")
    chain.add(hook)
    try:
        assert_eager_launch_count(run)
    finally:
        chain.remove(hook)
    assert len(observed) == 2


@requires_metax
@torch.inference_mode()
def test_megagate_sqrt_rank_window():
    x = torch.zeros((17, 512), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((256, 512), device=x.device, dtype=x.dtype)
    bias = torch.zeros(256, device=x.device, dtype=torch.float32)
    bias[241] = 1e12
    bias[6] = bias[32] = 0.25
    spec = _metax_kernels().GateSpec(
        top_k=6, scoring="sqrtsoftplus", logit_dtype=torch.float32
    )
    run = prepare_metax_megagate(x, weight, bias, spec)
    values, ids = assert_eager_launch_count(run)
    expected = torch.tensor([241, 6, 32, 0, 1, 2], device=x.device, dtype=ids.dtype)
    torch.testing.assert_close(ids, expected.expand_as(ids))
    torch.testing.assert_close(values, torch.full_like(values, 1 / 6))

    bias[241] = 0.125
    values, ids = run()
    expected = torch.tensor([6, 32, 241, 0, 1, 2], device=x.device, dtype=ids.dtype)
    torch.testing.assert_close(ids, expected.expand_as(ids))
    torch.testing.assert_close(values, torch.full_like(values, 1 / 6))


@requires_metax
@pytest.mark.parametrize(
    "profile",
    [metax_case(p, p.supported_tokens[0]) for p in PROFILES.values()],
    ids=lambda case: case.id,
)
@torch.inference_mode()
def test_megagate_prepared_graph_capture_replay(profile):
    x, weight, bias = _metax_inputs(profile)
    spec = metax_spec(profile)
    run = prepare_metax_megagate(x, weight, bias, spec)
    context = run.keywords["context"]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()

    # Evict the capture stream's eager workspace before replay.
    for tokens in (1, 2, 3):
        context._for_input(x[:tokens])
    assert all(state._key[1] != x.shape[0] for state in context._variants.values())
    for replay in range(2):
        if replay:
            x.normal_()
        graph.replay()
        eager = run()
        torch.testing.assert_close(captured[0], eager[0], rtol=0, atol=0)
        torch.testing.assert_close(captured[1], eager[1], rtol=0, atol=0)


@requires_metax
@torch.inference_mode()
def test_megagate_sqrt_bf16_rounding_tie_split_k():
    x = torch.ones((1039, 1024), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((64, 1024), device=x.device, dtype=x.dtype)
    weight[0, :256] = 0.001953125
    weight[1, :257] = 0.001953125
    spec = _metax_kernels().GateSpec(
        top_k=1,
        scoring="sqrtsoftplus",
        logit_dtype=torch.bfloat16,
        renormalize=False,
    )
    run = prepare_metax_megagate(x, weight, None, spec)
    context = run.keywords["context"]
    assert context._workspace[0][3] > 1
    weights, ids = run()
    expected = torch.zeros((1039, 1), device=x.device, dtype=ids.dtype)
    torch.testing.assert_close(ids, expected, rtol=0, atol=0)
    expected_weight = (0.5 + math.log1p(math.exp(-0.5))) ** 0.5
    torch.testing.assert_close(
        weights, torch.full_like(weights, expected_weight), rtol=0, atol=1e-7
    )


@requires_metax
@pytest.mark.parametrize("prepared", [False, True])
@torch.inference_mode()
def test_megagate_deterministic_allocation_launch_count(prepared):
    x = torch.ones((19, 128), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((64, 128), device=x.device, dtype=x.dtype)
    spec = _metax_kernels().GateSpec(top_k=4)
    if prepared:
        run = prepare_metax_megagate(x, weight, None, spec)
    else:
        run = partial(flaggems_vllm.megagate, x, weight, spec=spec)

    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = True
        values, ids = assert_eager_launch_count(run)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.utils.deterministic.fill_uninitialized_memory = fill
    expected = torch.arange(4, device=x.device, dtype=ids.dtype)
    torch.testing.assert_close(ids, expected.expand_as(ids))
    torch.testing.assert_close(values, torch.full_like(values, 0.25))


@requires_metax
@pytest.mark.parametrize(
    "hidden,tokens",
    [(1536, 1039), (2048, 2049), (2560, 1039), (2560, 2049), (2560, 4109)],
)
@pytest.mark.parametrize("top_k,scale", [(5, 1.0), (6, 1.7), (7, 0.75), (8, 1.25)])
@torch.inference_mode()
def test_megagate_eight_slot_parameters(hidden, tokens, top_k, scale):
    spec = _metax_kernels().GateSpec(top_k=top_k, scale=scale)
    options = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.empty((tokens, hidden), **options)
    weight = torch.empty((256, hidden), **options)
    run = prepare_metax_megagate(x, weight, None, spec)
    context = run.keywords["context"]
    if hidden <= 2048:
        assert context._panels is None and context._workspace[5]
        assert context._workspace[0][2] == 128
    else:
        assert context._panels is not None
    # Four fixed input sets reuse the same prepared context and input storage.
    for seed_index, seed in enumerate(
        (20261112 + tokens, 11, 12, 20261112 + tokens + 70001)
    ):
        generator = torch.Generator(device="cuda").manual_seed(seed)
        x.normal_(generator=generator)
        weight.normal_(generator=generator).mul_(hidden**-0.5)
        x[0].zero_()
        if seed_index == 0:
            result = assert_eager_launch_count(run)
        else:
            result = run()
        check_projection(spec, x, weight, None, result, context)
        expected = torch.arange(top_k, device=x.device, dtype=result[1].dtype)
        torch.testing.assert_close(result[1][0], expected)
        torch.testing.assert_close(
            result[0][0], torch.full_like(result[0][0], scale / top_k)
        )
        for _ in range(3):
            repeat = run()
            torch.testing.assert_close(result[0], repeat[0], rtol=0, atol=0)
            torch.testing.assert_close(result[1], repeat[1], rtol=0, atol=0)


@requires_metax
@pytest.mark.parametrize("hidden", [2048, 2560])
@torch.inference_mode()
def test_megagate_alternating_publication_modes(hidden):
    # A strided activation forces the generic split-K schedule even when
    # contiguous rows use a panel plan. Bias switches to whole-row routing.
    spec = _metax_kernels().GateSpec(top_k=8)
    padded = torch.zeros((1039, hidden + 8), device="cuda", dtype=torch.bfloat16)
    strided = padded[:, :hidden]
    x = strided.contiguous()
    weight = torch.zeros((256, hidden), device=x.device, dtype=x.dtype)
    bias = torch.arange(256, device=x.device, dtype=torch.float32)
    context = prepare_metax_megagate(x, weight, None, spec).keywords["context"]
    first = torch.arange(8, device=x.device, dtype=spec.index_dtype)
    for _ in range(3):
        for activations, correction in (
            (x, None),
            (strided, None),
            (x, bias),
            (strided, bias),
        ):
            weights, ids = flaggems_vllm.megagate(
                activations, weight, correction, spec=spec, context=context
            )
            expected = first if correction is None else 255 - first
            torch.testing.assert_close(ids, expected.expand_as(ids), rtol=0, atol=0)
            torch.testing.assert_close(weights, torch.full_like(weights, 0.125))


_GENERALIZED_CASES = (
    tuple(
        GateCase(
            f"sqrt_e{experts}",
            tokens,
            hidden,
            experts,
            top_k,
            "sqrtsoftplus",
            scale=1.3,
        )
        for experts in (64, 512)
        for tokens, hidden, top_k in ((1039, 512, 7), (4109, 1024, 5), (6501, 1536, 8))
    )
    + tuple(
        GateCase("softmax_e128", tokens, hidden, 128, top_k, "softmax", scale=scale)
        for tokens, hidden in ((1039, 1536), (2049, 2048), (3105, 1024), (4109, 2560))
        for top_k, scale in ((5, 1.0), (6, 1.25), (7, 1.7), (8, 0.75))
    )
    + tuple(
        GateCase("softmax_pair", tokens, 1536, 512, top_k, "softmax", scale=scale)
        for tokens in (1039, 2049, 4109, 4437, 5241, 8215, 13423, 16383)
        for top_k, scale in ((9, 1.0), (10, 1.25))
    )
)


@requires_metax
@pytest.mark.parametrize(
    "profile",
    _GENERALIZED_CASES,
    ids=lambda p: f"{p.profile}-T{p.tokens}-K{p.topk}-S{p.scale}",
)
@torch.inference_mode()
def test_megagate_generalized_paths(profile):
    tokens = profile.tokens
    spec = metax_spec(profile)
    options = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.empty((tokens, profile.hidden), **options)
    weight = torch.empty((profile.experts, profile.hidden), **options)
    bias = (
        torch.empty(profile.experts, device="cuda")
        if profile.scoring == "sqrtsoftplus"
        else None
    )
    run = prepare_metax_megagate(x, weight, bias, spec)
    context = run.keywords["context"]
    for seed_index, seed in enumerate(
        (20261112 + tokens, 11, 12, 20261112 + tokens + 70001)
    ):
        generator = torch.Generator(device="cuda").manual_seed(seed)
        x.normal_(generator=generator)
        weight.normal_(generator=generator).mul_(profile.hidden**-0.5)
        if bias is not None:
            bias.normal_(generator=generator).mul_(0.01)
        x[0].zero_()
        if seed_index == 0:
            result = assert_eager_launch_count(run)
        else:
            result = run()
        check_projection(spec, x, weight, bias, result, context)
        for _ in range(3):
            repeat = run()
            torch.testing.assert_close(result[0], repeat[0], rtol=0, atol=0)
            torch.testing.assert_close(result[1], repeat[1], rtol=0, atol=0)
        torch.testing.assert_close(
            result[0].sum(-1),
            torch.full((tokens,), spec.scale, device=x.device),
            rtol=0,
            atol=2e-3,
        )
        if bias is None:
            expected = torch.arange(spec.top_k, device=x.device, dtype=result[1].dtype)
            torch.testing.assert_close(result[1][0], expected)
            torch.testing.assert_close(
                result[0][0], torch.full_like(result[0][0], spec.scale / spec.top_k)
            )


@requires_metax
@pytest.mark.parametrize(
    "experts,normalize",
    [(64, True), (64, False), (512, True), (512, False), (257, True)],
)
@torch.inference_mode()
def test_megagate_generalized_rank_window_boundary(experts, normalize):
    x = torch.zeros((19, 512), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((experts, 512), device=x.device, dtype=x.dtype)
    bias = torch.zeros(experts, device=x.device)
    bias[-1] = 1e12
    bias[3] = bias[7] = 0.25
    spec = _metax_kernels().GateSpec(
        top_k=7,
        scoring="sqrtsoftplus",
        logit_dtype=torch.float32,
        renormalize=normalize,
        scale=1.3,
    )
    run = prepare_metax_megagate(x, weight, bias, spec)
    result = assert_eager_launch_count(run)
    check_projection(spec, x, weight, bias, result, run.keywords["context"])
    bias[-1] = -1e12
    captured = run()
    check_projection(spec, x, weight, bias, captured, run.keywords["context"])
    expected = torch.tensor(
        [3, 7, 0, 1, 2, 4, 5], device=x.device, dtype=captured[1].dtype
    )
    torch.testing.assert_close(captured[1], expected.expand_as(captured[1]))


def test_megagate_native_launcher_include_paths(tmp_path, monkeypatch):
    import subprocess

    from torch.utils import cpp_extension

    kernels = _metax_kernels()
    sdk = tmp_path / "maca"
    (sdk / "lib").mkdir(parents=True)
    (sdk / "lib/libmcruntime.so").touch()
    includes = [str(tmp_path / "torch include")]
    monkeypatch.setenv("MACA_PATH", str(sdk))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(cpp_extension, "include_paths", lambda: includes)
    monkeypatch.setattr(cpp_extension, "library_paths", lambda: [])
    commands = []

    def check_compile(command, **kwargs):
        commands.append(command)
        expected = [
            kernels.sysconfig.get_path("include"),
            *includes,
            sdk / "include",
            sdk / "tools/cu-bridge/include",
        ]
        assert all(f"-I{directory}" in command for directory in expected)
        # Exercise the supported compiler-failure fallback without building.
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(kernels.subprocess, "run", check_compile)
    assert kernels._native_launcher.__wrapped__() is None
    assert len(commands) == 1


def test_megagate_ci_source_selection():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "megagate_ci_selection", root / "tools/select_tests.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    folder = root / "src/flaggems_vllm/runtime/backend/_metax/mega/megagate"
    entry = folder.parents[1] / "ops/megagate.py"
    for path in (entry, *folder.rglob("*")):
        if path.suffix not in (".py", ".cpp"):
            continue
        source = path.relative_to(root).as_posix()
        assert module.tests_for_source(source, {"tests/test_megagate.py"}) == [
            "tests/test_megagate.py"
        ]
        assert module.benchmarks_for_source(source, {"benchmark/test_megagate.py"}) == [
            "benchmark/test_megagate.py"
        ]


_WAVE_CASES = tuple(
    GateCase("eight_wave", t, h, 256, k, "softmax", scale=1.3)
    for t, h, k in (
        (1153, 512, 6),
        (1281, 1024, 5),
        (1409, 1536, 7),
        (1601, 2560, 8),
        (1664, 4096, 6),
        (1665, 2048, 8),
        (1088, 2048, 5),
        (1089, 2048, 7),
    )
)


@requires_metax
@pytest.mark.parametrize(
    "profile", _WAVE_CASES, ids=lambda p: f"T{p.tokens}-H{p.hidden}-K{p.topk}"
)
def test_megagate_eight_wave_parameters(profile):
    # Reuse the four-input oracle, fresh-output, single-launch and repeat checks.
    test_megagate_generalized_paths(profile)


requires_ppu = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "thead" or not torch.cuda.is_available(),
    reason="requires T-Head PPU",
)


def _assert_routes(result, expected):
    weights, ids = result
    ref_weights, ref_ids = expected
    assert weights.dtype == torch.float32
    assert ids.dtype == torch.int64
    # The native router may order equal scores differently. Compare by ID.
    ids, order = ids.sort(dim=-1)
    ref_ids, ref_order = ref_ids.sort(dim=-1)
    torch.testing.assert_close(ids, ref_ids)
    torch.testing.assert_close(
        weights.gather(-1, order),
        ref_weights.gather(-1, ref_order),
        rtol=1e-3,
        atol=1e-4,
    )


@requires_ppu
@pytest.mark.parametrize("name", GATE_PROFILES)
@pytest.mark.parametrize("tokens", [1, 33] if cfg.QUICK_MODE else [1, 33, 1025])
def test_megagate_projection_and_routing(name, tokens):
    args, kwargs = generate_gate_inputs(GATE_PROFILES[name], tokens, "cuda")
    x, weight, k = args
    # Compute the reference projection with FP64 on CPU independently of GEMM.
    x_cpu, w_cpu = x.cpu().double(), weight.cpu().double()
    precise_logits = x_cpu @ w_cpu.T
    logits = precise_logits.to(kwargs["router_logits_dtype"])
    scores = router_scores(logits, kwargs["scoring_func"])
    bias = kwargs["bias"]
    ranking = scores if bias is None else scores + bias.cpu()
    groups, top_groups = kwargs["num_expert_group"], kwargs["topk_group"]
    if groups > top_groups:
        grouped = ranking.unflatten(-1, (groups, -1))
        group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
        group_ids = group_scores.topk(top_groups, dim=-1).indices
        mask = torch.zeros_like(group_scores, dtype=torch.bool)
        mask.scatter_(1, group_ids, True)
        ranking = grouped.masked_fill(~mask.unsqueeze(-1), -torch.inf).flatten(1)
    # The kernel's softmax selection exploits the monotonicity of exp.
    if kwargs["scoring_func"] == "softmax":
        ranking = logits.float()
    ref_ids = ranking.argsort(dim=-1, descending=True, stable=True)[:, :k]
    result = flaggems_vllm.megagate(*args, **kwargs)
    ids = result[1].cpu()
    assert ((0 <= ids) & (ids < weight.shape[0])).all()
    sorted_ids = ids.sort(dim=-1).values
    assert (sorted_ids[:, 1:] != sorted_ids[:, :-1]).all()
    # Selection can differ around a rounding boundary. The two sets must
    # have the same ranking scores within the gate projection tolerance.
    if kwargs["router_logits_dtype"] == torch.bfloat16:
        torch.testing.assert_close(
            ranking.gather(-1, ids).sort(dim=-1).values,
            ranking.gather(-1, ref_ids).sort(dim=-1).values,
            rtol=9e-3,
            atol=1e-5,
        )
    else:
        torch.testing.assert_close(
            ranking.gather(-1, ids).sort(dim=-1).values,
            ranking.gather(-1, ref_ids).sort(dim=-1).values,
            rtol=2e-5,
            atol=2e-5,
        )
    if kwargs["router_logits_dtype"] == torch.bfloat16:
        # FP32 accumulation can put a result on either side of a BF16
        # midpoint. Bound each selected score using both rounded endpoints.
        tolerance = 2e-5
        low = (precise_logits - tolerance).bfloat16().float().gather(-1, ids)
        high = (precise_logits + tolerance).bfloat16().float().gather(-1, ids)
        if kwargs["scoring_func"] == "softmax":
            shift = high.amax(-1, keepdim=True)
            low, high = (low - shift).exp(), (high - shift).exp()
        else:
            low = router_scores(low, kwargs["scoring_func"])
            high = router_scores(high, kwargs["scoring_func"])
        scale = kwargs["routed_scaling_factor"]
        min_weight = (low / (high.sum(-1, keepdim=True) - high + low)) * scale
        max_weight = (high / (low.sum(-1, keepdim=True) - low + high)) * scale
        actual = result[0].cpu()
        nearest = actual.clamp(min=min_weight, max=max_weight)
        torch.testing.assert_close(actual, nearest, rtol=1e-3, atol=1e-4)
    else:
        values = scores.gather(-1, ids)
        values = values / values.sum(-1, keepdim=True) * kwargs["routed_scaling_factor"]
        torch.testing.assert_close(result[0].cpu(), values, rtol=1e-3, atol=1e-4)


@requires_ppu
def test_megagate_hash_image_and_unbiased_scores():
    x = torch.ones((4, 257), dtype=torch.bfloat16, device="cuda")
    weight = torch.zeros((7, 257), dtype=torch.bfloat16, device="cuda")
    weight[:, 0] = torch.arange(7, device="cuda")
    fixed = torch.tensor(
        [[4, 2, 3, -1], [6, 0, 2, -1], [6, 0, 2, -1], [6, 0, 2, -1]],
        device="cuda",
    )[:, :3]
    image_mask = torch.tensor([False, True, False, True], device="cuda")
    fixed_mask = torch.tensor([True, False, False, True], device="cuda")
    bias = torch.tensor([20.0, 20.0, 20.0, 0.0, 0.0, 0.0, 0.0], device="cuda")
    image_bias = torch.tensor([0.0, 0.0, 0.0, 20.0, 20.0, 20.0, 0.0], device="cuda")
    expected_ids = torch.tensor(
        [[4, 2, 3], [5, 4, 3], [2, 1, 0], [6, 0, 2]], device="cuda"
    )
    weights, ids = flaggems_vllm.megagate(
        x,
        weight,
        3,
        bias=bias,
        image_bias=image_bias,
        image_token_mask=image_mask,
        unmapped_topk_idx=fixed,
        fix_routing_mask=fixed_mask,
        routed_scaling_factor=1.5,
    )
    torch.testing.assert_close(ids, expected_ids)
    scores = router_scores(expected_ids, "sqrtsoftplus")
    expect = scores / scores.sum(-1, keepdim=True) * 1.5
    torch.testing.assert_close(weights, expect, rtol=1e-4, atol=1e-5)


@requires_ppu
@pytest.mark.parametrize("scoring", ["sqrtsoftplus", "sigmoid", "identity", "softmax"])
@pytest.mark.parametrize("renormalize", [False, True])
def test_megagate_scoring_semantics(scoring, renormalize):
    x = torch.ones((3, 16), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((23, 16), device="cuda", dtype=torch.bfloat16)
    weight[:, 0] = torch.linspace(-40, 20, 23, device="cuda")
    args = (x, weight, 5)
    kwargs = {"scoring_func": scoring, "renormalize": renormalize}
    _assert_routes(
        flaggems_vllm.megagate(*args, **kwargs), torch_megagate(*args, **kwargs)
    )


@requires_ppu
def test_megagate_empty_and_ties():
    x = torch.zeros((0, 32), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((29, 32), device="cuda", dtype=torch.bfloat16)
    weights, ids = flaggems_vllm.megagate(x, weight, 5)
    assert weights.shape == ids.shape == (0, 5)
    x = torch.zeros((3, 32), device="cuda", dtype=torch.bfloat16)
    weights, ids = flaggems_vllm.megagate(x, weight, 5)
    expected = torch.arange(5, device="cuda").expand_as(ids)
    torch.testing.assert_close(ids, expected)
    torch.testing.assert_close(weights, torch.full_like(weights, 0.2))


@requires_ppu
def test_megagate_invalid_inputs():
    x = torch.zeros((2, 32), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((16, 32), device="cuda", dtype=torch.bfloat16)
    op = flaggems_vllm.megagate
    with pytest.raises(ValueError, match="num_topk"):
        op(x, weight, 0)
    with pytest.raises(ValueError, match="contiguous"):
        op(x.T, weight, 4)
    with pytest.raises(NotImplementedError, match="BF16"):
        op(x.float(), weight, 4)
    with pytest.raises(ValueError, match="supplied together"):
        op(x, weight, 4, image_bias=torch.empty(16, device="cuda"))
    with pytest.raises(ValueError, match="requires unmapped"):
        op(
            x,
            weight,
            4,
            fix_routing_mask=torch.ones(2, device="cuda", dtype=torch.bool),
        )


@requires_ppu
def test_megagate_concurrent_graph_replay():
    profile = GATE_PROFILES["dsv41-flash"]
    runs = []
    for tokens in (8, 33):
        args, kwargs = generate_gate_inputs(profile, tokens, "cuda")
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        flaggems_vllm.megagate(*args, **kwargs)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            out = flaggems_vllm.megagate(*args, **kwargs)
        runs.append((args, kwargs, stream, graph, out))

    for _ in range(3):
        for args, kwargs, stream, graph, _ in runs:
            with torch.cuda.stream(stream):
                args[0].neg_()
                kwargs["bias"].copy_(kwargs["bias"].roll(1))
                graph.replay()
        torch.cuda.synchronize()
        for args, kwargs, _, _, out in runs:
            _assert_routes(out, torch_megagate(*args, **kwargs))


@requires_ppu
def test_megagate_fixed_rows_and_nonfinite_padding():
    x = torch.ones((3, 32), device="cuda", dtype=torch.bfloat16)
    x[1].fill_(float("nan"))
    x[2].fill_(float("inf"))
    weight = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    fixed = torch.tensor([[1, 3, 2**32 + 8], [4, 5, 6], [9, 10, 11]], device="cuda")
    weights, ids = flaggems_vllm.megagate(x, weight, 3, unmapped_topk_idx=fixed)
    expected = fixed.clone()
    expected[0, 2] = -1
    torch.testing.assert_close(ids, expected)
    torch.testing.assert_close(weights[0], weights.new_tensor([0.5, 0.5, 0.0]))
    assert weights[1:].isnan().all()


@requires_ppu
@pytest.mark.parametrize("tokens", [7, 33])
def test_megagate_portable_projection(monkeypatch, tokens):
    impl = sys.modules[flaggems_vllm.megagate.__module__]
    monkeypatch.setattr(impl, "_HAS_ASYNC_LOAD", False)
    args, kwargs = generate_gate_inputs(GATE_PROFILES["dsv4-flash"], tokens, "cuda")
    _assert_routes(
        flaggems_vllm.megagate(*args, **kwargs), torch_megagate(*args, **kwargs)
    )
