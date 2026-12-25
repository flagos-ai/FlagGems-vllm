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

"""MetaX MegaGate correctness, input updates, and general-shape coverage."""

import math
from dataclasses import dataclass
from functools import partial

import pytest
import torch
import torch.nn.functional as F

import flaggems_vllm

pytestmark = pytest.mark.megagate

METAX_MEGAGATE_AVAILABLE = (
    flaggems_vllm.vendor_name == "metax" and torch.cuda.is_available()
)


@dataclass(frozen=True)
class MegaGateProfile:
    name: str
    hidden: int
    experts: int
    topk: int
    scale: float
    routing: str
    tokens: tuple[int, ...]


# The 50 model and token shapes shared with FlagGems-vllm PR #1196.
METAX_PROFILES = (
    MegaGateProfile(
        "dsv4_flash",
        4096,
        256,
        6,
        1.5,
        "sqrtsoftplus",
        (1028, 2048, 3076, 3805, 4100, 4835, 7884, 8221, 13021, 16384),
    ),
    MegaGateProfile(
        "dsv32",
        7168,
        256,
        8,
        2.5,
        "grouped_sigmoid",
        (1028, 1756, 2048, 3076, 3805, 8276, 12292, 12372, 14305, 16384),
    ),
    MegaGateProfile(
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
    MegaGateProfile(
        "qwen_h4096_e512_k10",
        4096,
        512,
        10,
        1.0,
        "softmax",
        (1035, 1036, 2048, 4107, 4108, 4434, 4435, 5240, 8214, 13421, 13422, 16384),
    ),
)


METAX_CASES = tuple(
    (profile, tokens) for profile in METAX_PROFILES for tokens in profile.tokens
)


def model_spec(profile):
    from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec

    grouped = profile.routing == "grouped_sigmoid"
    fp32 = profile.routing == "sqrtsoftplus"
    return GateSpec(
        top_k=profile.topk,
        scoring="sigmoid" if grouped else profile.routing,
        logit_dtype=torch.float32 if fp32 else torch.bfloat16,
        groups=8 if grouped else 1,
        top_groups=4 if grouped else 1,
        scale=profile.scale,
        index_dtype=torch.int64 if fp32 else torch.int32,
    )


def make_inputs(profile, tokens):
    generator = torch.Generator(device="cuda").manual_seed(20261112 + tokens)
    options = dict(device="cuda", dtype=torch.bfloat16, generator=generator)
    x = torch.randn((tokens, profile.hidden), **options)
    w = torch.randn((profile.experts, profile.hidden), **options).mul_(
        profile.hidden**-0.5
    )
    bias = None
    if profile.routing != "softmax":
        bias = torch.randn(profile.experts, device="cuda", generator=generator).mul_(
            0.01
        )
    return x, w, bias


def prepare_megagate(x, w, bias, spec):
    from flaggems_vllm.runtime.backend._metax.ops.megagate import MegaGateContext

    context = MegaGateContext(spec)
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


@pytest.mark.megagate
@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@pytest.mark.parametrize(
    "profile,tokens", [pytest.param(p, t, id=f"{p.name}-T{t}") for p, t in METAX_CASES]
)
@torch.inference_mode()
def test_megagate_metax(profile, tokens):
    x, w, bias = make_inputs(profile, tokens)
    spec = model_spec(profile)
    run = prepare_megagate(x, w, bias, spec)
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


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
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
    from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec

    spec = GateSpec(top_k, scoring, torch.float32, groups, top_groups, normalize, 1.25)
    options = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((hidden, tokens), **options).T
    w = torch.randn((experts, hidden * 2), **options)[:, ::2].mul_(hidden**-0.5)
    bias = torch.randn(experts, device="cuda") * 0.01
    result = assert_eager_launch_count(
        partial(flaggems_vllm.megagate, x, w, bias, spec=spec), int(tokens > 0)
    )
    check_projection(spec, x, w, bias, result)


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@pytest.mark.parametrize("python_only", [False, True])
@pytest.mark.parametrize(
    "profile", [METAX_PROFILES[0], METAX_PROFILES[2]], ids=lambda p: p.name
)
@torch.inference_mode()
def test_megagate_stream_and_batch_reuse(profile, python_only, monkeypatch):
    from flaggems_vllm.runtime.backend._metax.mega.megagate import kernels

    if python_only:
        monkeypatch.setattr(kernels, "_native_launcher", lambda: None)
    spec = model_spec(profile)
    x, weight, bias = make_inputs(profile, 1035)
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
        serial = prepare_megagate(view, weight, bias, spec)
        expected = serial()
        check_projection(spec, view, weight, bias, expected, serial.keywords["context"])
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    if python_only:
        assert context._compiled and not context._native
    elif kernels._native_launcher() is not None:
        assert context._native


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@pytest.mark.parametrize(
    "profile",
    [
        MegaGateProfile("softmax_e512", 1536, 512, 10, 1.0, "softmax", (3867,)),
        MegaGateProfile("softmax_e512_split", 1536, 512, 10, 1.0, "softmax", (1793,)),
        MegaGateProfile(
            "softmax_e512_single_wave", 2560, 512, 10, 1.0, "softmax", (2191,)
        ),
        MegaGateProfile(
            "sqrtsoftplus_e256", 2048, 256, 7, 1.7, "sqrtsoftplus", (6501,)
        ),
    ],
    ids=lambda profile: profile.name,
)
@torch.inference_mode()
def test_megagate_prepared_geometry(profile):
    x, weight, bias = make_inputs(profile, profile.tokens[0])
    x[0].zero_()
    spec = model_spec(profile)
    run = prepare_megagate(x, weight, bias, spec)
    result = assert_eager_launch_count(run)
    check_projection(spec, x, weight, bias, result, run.keywords["context"])
    if spec.scoring == "softmax":
        ids = result[1]
        expected = torch.arange(spec.top_k, device=x.device, dtype=ids.dtype)
        torch.testing.assert_close(ids[0], expected)


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@pytest.mark.parametrize("height", [112, 272])
@torch.inference_mode()
def test_megagate_full_height_pair_tiles(height):
    from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec

    processors = torch.cuda.get_device_properties(0).multi_processor_count
    tokens = height * (processors // 2)
    x = torch.randn((tokens, 512), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((512, 512), device=x.device, dtype=x.dtype).mul_(512**-0.5)
    spec = GateSpec(top_k=10)
    run = prepare_megagate(x, weight, None, spec)
    result = assert_eager_launch_count(run)
    check_projection(spec, x, weight, None, result, run.keywords["context"])


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@torch.inference_mode()
def test_megagate_dual_projection_without_bias():
    from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec

    processors = torch.cuda.get_device_properties(0).multi_processor_count
    tokens = 139 * processors + 1
    x = torch.randn((tokens, 1024), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((256, 1024), device=x.device, dtype=x.dtype).mul_(1024**-0.5)
    spec = GateSpec(
        top_k=7, scoring="sqrtsoftplus", logit_dtype=torch.float32, renormalize=False
    )
    run = prepare_megagate(x, weight, None, spec)
    result = assert_eager_launch_count(run)
    check_projection(spec, x, weight, None, result, run.keywords["context"])


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@torch.inference_mode()
def test_megagate_compact_ties():
    from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec

    options = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((33, 193), **options)
    w = torch.zeros((137, 193), **options)
    spec = GateSpec(top_k=11)
    weights, ids = flaggems_vllm.megagate(x, w, spec=spec)
    expected_ids = torch.arange(11, device="cuda", dtype=torch.int32).expand_as(ids)
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(weights, torch.full_like(weights, 1 / 11))


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@pytest.mark.parametrize(
    "groups,top_groups,normalize", [(1, 1, False), (5, 2, True), (5, 2, False)]
)
@torch.inference_mode()
def test_megagate_softmax_bias_and_groups(groups, top_groups, normalize):
    """Rank with bias, then gather unbiased scores using the full denominator."""
    from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec

    spec = GateSpec(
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
    run = prepare_megagate(x, weight, bias, spec)
    for correction in (1.0, -1.0, 1.0):
        bias[:2] = correction
        weights, ids = run()
        _check_routes(spec, weight[:, 0].expand(x.shape[0], -1), bias, (weights, ids))
        assert (ids[:, 0] == (1 if correction > 0 else 144)).all()


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@torch.inference_mode()
def test_megagate_prepared_launch_hook():
    import triton

    from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec

    options = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((19, 128), **options)
    w = torch.randn((64, 128), **options)
    run = prepare_megagate(x, w, None, GateSpec(top_k=4))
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


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@torch.inference_mode()
def test_megagate_sqrt_rank_window():
    from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec

    x = torch.zeros((17, 512), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((256, 512), device=x.device, dtype=x.dtype)
    bias = torch.zeros(256, device=x.device, dtype=torch.float32)
    bias[241] = 1e12
    bias[6] = bias[32] = 0.25
    spec = GateSpec(top_k=6, scoring="sqrtsoftplus", logit_dtype=torch.float32)
    run = prepare_megagate(x, weight, bias, spec)
    values, ids = assert_eager_launch_count(run)
    expected = torch.tensor([241, 6, 32, 0, 1, 2], device=x.device, dtype=ids.dtype)
    torch.testing.assert_close(ids, expected.expand_as(ids))
    torch.testing.assert_close(values, torch.full_like(values, 1 / 6))

    bias[241] = 0.125
    values, ids = run()
    expected = torch.tensor([6, 32, 241, 0, 1, 2], device=x.device, dtype=ids.dtype)
    torch.testing.assert_close(ids, expected.expand_as(ids))
    torch.testing.assert_close(values, torch.full_like(values, 1 / 6))


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@pytest.mark.parametrize("profile", METAX_PROFILES, ids=lambda p: p.name)
@torch.inference_mode()
def test_megagate_prepared_graph_capture_replay(profile):
    x, weight, bias = make_inputs(profile, profile.tokens[0])
    spec = model_spec(profile)
    run = prepare_megagate(x, weight, bias, spec)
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


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@torch.inference_mode()
def test_megagate_sqrt_bf16_rounding_tie_split_k():
    from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec

    x = torch.ones((1039, 1024), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((64, 1024), device=x.device, dtype=x.dtype)
    weight[0, :256] = 0.001953125
    weight[1, :257] = 0.001953125
    spec = GateSpec(
        top_k=1,
        scoring="sqrtsoftplus",
        logit_dtype=torch.bfloat16,
        renormalize=False,
    )
    run = prepare_megagate(x, weight, None, spec)
    context = run.keywords["context"]
    assert context._workspace[0][3] > 1
    weights, ids = run()
    expected = torch.zeros((1039, 1), device=x.device, dtype=ids.dtype)
    torch.testing.assert_close(ids, expected, rtol=0, atol=0)
    expected_weight = (0.5 + math.log1p(math.exp(-0.5))) ** 0.5
    torch.testing.assert_close(
        weights, torch.full_like(weights, expected_weight), rtol=0, atol=1e-7
    )


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@pytest.mark.parametrize("prepared", [False, True])
@torch.inference_mode()
def test_megagate_deterministic_allocation_launch_count(prepared):
    from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec

    x = torch.ones((19, 128), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((64, 128), device=x.device, dtype=x.dtype)
    spec = GateSpec(top_k=4)
    if prepared:
        run = prepare_megagate(x, weight, None, spec)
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


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@pytest.mark.parametrize(
    "hidden,tokens",
    [(1536, 1039), (2048, 2049), (2560, 1039), (2560, 2049), (2560, 4109)],
)
@pytest.mark.parametrize("top_k,scale", [(5, 1.0), (6, 1.7), (7, 0.75), (8, 1.25)])
@torch.inference_mode()
def test_megagate_eight_slot_parameters(hidden, tokens, top_k, scale):
    from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec

    spec = GateSpec(top_k=top_k, scale=scale)
    options = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.empty((tokens, hidden), **options)
    weight = torch.empty((256, hidden), **options)
    run = prepare_megagate(x, weight, None, spec)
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


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@pytest.mark.parametrize("hidden", [2048, 2560])
@torch.inference_mode()
def test_megagate_alternating_publication_modes(hidden):
    from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec

    # A strided activation forces the generic split-K schedule even when
    # contiguous rows use a panel plan. Bias switches to whole-row routing.
    spec = GateSpec(top_k=8)
    padded = torch.zeros((1039, hidden + 8), device="cuda", dtype=torch.bfloat16)
    strided = padded[:, :hidden]
    x = strided.contiguous()
    weight = torch.zeros((256, hidden), device=x.device, dtype=x.dtype)
    bias = torch.arange(256, device=x.device, dtype=torch.float32)
    context = prepare_megagate(x, weight, None, spec).keywords["context"]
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
        MegaGateProfile(
            f"sqrt_e{experts}", hidden, experts, top_k, 1.3, "sqrtsoftplus", (tokens,)
        )
        for experts in (64, 512)
        for tokens, hidden, top_k in ((1039, 512, 7), (4109, 1024, 5), (6501, 1536, 8))
    )
    + tuple(
        MegaGateProfile("softmax_e128", hidden, 128, top_k, scale, "softmax", (tokens,))
        for tokens, hidden in ((1039, 1536), (2049, 2048), (3105, 1024), (4109, 2560))
        for top_k, scale in ((5, 1.0), (6, 1.25), (7, 1.7), (8, 0.75))
    )
    + tuple(
        MegaGateProfile("softmax_pair", 1536, 512, top_k, scale, "softmax", (tokens,))
        for tokens in (1039, 2049, 4109, 4437, 5241, 8215, 13423, 16383)
        for top_k, scale in ((9, 1.0), (10, 1.25))
    )
)


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@pytest.mark.parametrize(
    "profile",
    _GENERALIZED_CASES,
    ids=lambda p: f"{p.name}-T{p.tokens[0]}-K{p.topk}-S{p.scale}",
)
@torch.inference_mode()
def test_megagate_generalized_paths(profile):
    tokens = profile.tokens[0]
    spec = model_spec(profile)
    options = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.empty((tokens, profile.hidden), **options)
    weight = torch.empty((profile.experts, profile.hidden), **options)
    bias = (
        torch.empty(profile.experts, device="cuda")
        if profile.routing == "sqrtsoftplus"
        else None
    )
    run = prepare_megagate(x, weight, bias, spec)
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


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@pytest.mark.parametrize(
    "experts,normalize",
    [(64, True), (64, False), (512, True), (512, False), (257, True)],
)
@torch.inference_mode()
def test_megagate_generalized_rank_window_boundary(experts, normalize):
    from flaggems_vllm.runtime.backend._metax.ops.megagate import GateSpec

    x = torch.zeros((19, 512), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((experts, 512), device=x.device, dtype=x.dtype)
    bias = torch.zeros(experts, device=x.device)
    bias[-1] = 1e12
    bias[3] = bias[7] = 0.25
    spec = GateSpec(
        top_k=7,
        scoring="sqrtsoftplus",
        logit_dtype=torch.float32,
        renormalize=normalize,
        scale=1.3,
    )
    run = prepare_megagate(x, weight, bias, spec)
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

    from flaggems_vllm.runtime.backend._metax.mega.megagate import kernels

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
    import importlib.util
    from pathlib import Path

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
        assert module.tests_for_source(source, {"tests/test_metax_megagate.py"}) == [
            "tests/test_metax_megagate.py"
        ]
        assert module.benchmarks_for_source(
            source, {"benchmark/test_metax_megagate.py"}
        ) == ["benchmark/test_metax_megagate.py"]


_WAVE_CASES = tuple(
    MegaGateProfile("eight_wave", h, 256, k, 1.3, "softmax", (t,))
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


@pytest.mark.skipif(not METAX_MEGAGATE_AVAILABLE, reason="Requires MetaX GPU")
@pytest.mark.parametrize(
    "profile", _WAVE_CASES, ids=lambda p: f"T{p.tokens[0]}-H{p.hidden}-K{p.topk}"
)
def test_megagate_eight_wave_parameters(profile):
    # Reuse the four-input oracle, fresh-output, single-launch and repeat checks.
    test_megagate_generalized_paths(profile)
