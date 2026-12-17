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

import pytest
import torch

import flaggems_vllm
from benchmark import test_fused_save_compress_norm as _benchmark
from flaggems_vllm.runtime import torch_device_fn

BASE_SHAPES = [
    (1, 1),
    (8, 8),
    (512, 128),
    (1024, 64),
    (2048, 512),
    (4096, 1),
    (8192, 64),
    (16384, 256),
    (32768, 512),
]
SHAPE_TRIPLES = [
    (num_tokens, num_reqs, 2 * num_reqs) for num_tokens, num_reqs in BASE_SHAPES
]
SHAPE_IDS = [
    f"t{num_tokens}_r{num_reqs}_b{block_nums}"
    for num_tokens, num_reqs, block_nums in SHAPE_TRIPLES
]
DEVICE = flaggems_vllm.device
GRAPH_TYPE = getattr(
    torch_device_fn,
    {"cuda": "CUDAGraph", "musa": "MUSAGraph", "npu": "NPUGraph"}.get(DEVICE),
    None,
)
GRAPH_SUPPORTED = (
    GRAPH_TYPE is not None
    and hasattr(torch_device_fn, "Stream")
    and hasattr(torch_device_fn, "stream")
    and hasattr(torch_device_fn, "graph")
)

ASCEND_STATE_BLOCK = 32

VLLM_NATIVE = _benchmark._get_baseline_op()
HAS_VLLM_NATIVE = callable(VLLM_NATIVE)
ASCEND_BASELINE = VLLM_NATIVE if flaggems_vllm.vendor_name == "ascend" else None
ASCEND_BASELINE_UNAVAILABLE = (
    flaggems_vllm.vendor_name == "ascend" and ASCEND_BASELINE is None
)
ASCEND_BASELINE_SKIP_REASON = "Ascend composite baseline unavailable" + (
    f": {_benchmark.NATIVE_UNAVAILABLE_REASON}"
    if _benchmark.NATIVE_UNAVAILABLE_REASON
    else ""
)

pytestmark = [
    pytest.mark.fused_save_compress_norm,
    pytest.mark.skipif(
        torch_device_fn.device_count() < 1,
        reason="fused_save_compress_norm requires an accelerator",
    ),
    pytest.mark.skipif(
        ASCEND_BASELINE_UNAVAILABLE,
        reason=ASCEND_BASELINE_SKIP_REASON,
    ),
]


def build_inputs(binding, dtype, device, *, invalid_slot_every=0):
    args, kwargs = _benchmark._build_inputs(binding, dtype, device)
    if invalid_slot_every > 0:
        args[3][::invalid_slot_every] = -1
    return args, kwargs


_ASCEND_REFERENCE = None


def _ascend_reference(
    kv_score,
    positions,
    state_cache,
    slot_mapping,
    query_start_loc,
    token_to_req_indices,
    rms_norm_weight,
    rms_norm_eps,
    compress_ratio,
    latent_out,
):
    """Run the Ascend compressor and RMSNorm without mutating caller tensors."""
    global _ASCEND_REFERENCE
    if _ASCEND_REFERENCE is None:
        _ASCEND_REFERENCE = _benchmark._get_baseline_op()
    if _ASCEND_REFERENCE is None:
        raise RuntimeError(
            "Ascend reference unavailable: " f"{_benchmark.NATIVE_UNAVAILABLE_REASON}"
        )

    reference_args = list(
        value.clone() if isinstance(value, torch.Tensor) else value
        for value in (
            kv_score,
            positions,
            state_cache,
            slot_mapping,
            query_start_loc,
            token_to_req_indices,
            rms_norm_weight,
            rms_norm_eps,
            compress_ratio,
            latent_out,
        )
    )
    reference_args[-1].fill_(float("nan"))
    _ASCEND_REFERENCE(*reference_args)
    return reference_args[2], reference_args[-1]


def _can_use_ascend_reference(
    state_cache,
    slot_mapping,
    query_start_loc,
    compress_ratio,
    latent_out,
):
    if not (_benchmark.VENDOR == "ascend") or latent_out.device.type != "npu":
        return False
    if compress_ratio == 1:
        return True
    if state_cache is None or query_start_loc is None:
        return False
    if state_cache.shape[1:] != (ASCEND_STATE_BLOCK, 1024):
        return False
    starts = query_start_loc[:-1].to(torch.int64)
    start_slots = slot_mapping.index_select(0, starts)
    return bool((start_slots > 0).all().item())


def _pool_rows(rows):
    stacked = torch.stack(rows)
    kv = stacked[:, :512]
    score = stacked[:, 512:]
    return (kv * torch.softmax(score, dim=0)).sum(dim=0)


def _normalize(pooled, weight, eps):
    variance = pooled.square().mean()
    return pooled * torch.rsqrt(variance + eps) * weight.float()


def torch_reference(
    kv_score,
    positions,
    state_cache,
    slot_mapping,
    query_start_loc,
    token_to_req_indices,
    rms_norm_weight,
    rms_norm_eps,
    compress_ratio,
    latent_out,
    *,
    use_ascend=True,
):
    """Reference implementation of ``fused_save_compress_norm``.

    Returns ``(expected_state_cache, expected_latent_out)``. ``latent_out`` is
    used only for its shape, dtype and device; the supplied tensors are not
    modified.
    """
    if use_ascend and (_benchmark.VENDOR == "ascend"):
        if not _can_use_ascend_reference(
            state_cache,
            slot_mapping,
            query_start_loc,
            compress_ratio,
            latent_out,
        ):
            raise RuntimeError(
                "Ascend composite reference is not applicable to this input"
            )
        return _ascend_reference(
            kv_score,
            positions,
            state_cache,
            slot_mapping,
            query_start_loc,
            token_to_req_indices,
            rms_norm_weight,
            rms_norm_eps,
            compress_ratio,
            latent_out,
        )

    expected_latent = torch.full(
        latent_out.shape,
        float("nan"),
        dtype=torch.float32,
        device=latent_out.device,
    )
    expected_state = state_cache.clone() if state_cache is not None else None
    num_slots = slot_mapping.numel()

    if compress_ratio == 1:
        for token in range(num_slots):
            if slot_mapping[token].item() < 0:
                continue
            pooled = kv_score[token, :512]
            expected_latent[token] = _normalize(pooled, rms_norm_weight, rms_norm_eps)
        return expected_state, expected_latent

    history = state_cache
    capacity = history.shape[1]
    num_reqs = query_start_loc.numel() - 1
    actual_tokens = int(query_start_loc[-1].item())

    # Request programs close a group crossing the chunk boundary, then retain
    # only the newest capacity rows in each request's ring block.
    for req in range(num_reqs):
        start = int(query_start_loc[req].item())
        end = int(query_start_loc[req + 1].item())
        if start >= end or slot_mapping[start].item() < 0:
            continue

        position = int(positions[start].item())
        if (position + 1) % 2 == 0:
            current_slot = int(slot_mapping[start].item())
            block = current_slot // capacity
            previous = history[block, (position - 1) % capacity]
            pooled = _pool_rows([previous, kv_score[start]])
            expected_latent[start] = _normalize(pooled, rms_norm_weight, rms_norm_eps)

        num_rows = min(end - start, capacity)
        for token in range(end - num_rows, end):
            slot = int(slot_mapping[token].item())
            if slot < 0:
                continue
            block = slot // capacity
            offset = slot % capacity
            expected_state[block, offset] = kv_score[token]

    # Group programs handle pairs wholly inside the current chunk. The first
    # token of each request chunk belongs to its request program.
    for base in range(0, actual_tokens, compress_ratio):
        token = base + (int(positions[base].item()) + 1) % compress_ratio
        if token >= actual_tokens or slot_mapping[token].item() < 0:
            continue
        req = int(token_to_req_indices[token].item())
        if token == int(query_start_loc[req].item()):
            continue
        pooled = _pool_rows([kv_score[token - 1], kv_score[token]])
        expected_latent[token] = _normalize(pooled, rms_norm_weight, rms_norm_eps)

    return expected_state, expected_latent


def _make_case(
    compress_ratio,
    num_tokens,
    num_reqs,
    block_nums,
    *,
    invalid_slot_every=0,
):
    torch.manual_seed(42)
    binding = {
        "num_tokens": num_tokens,
        "num_reqs": num_reqs,
        "block_nums": block_nums,
        "compress_ratio": compress_ratio,
    }
    if DEVICE == "npu" and compress_ratio == 2:
        binding.update(
            capacity=ASCEND_STATE_BLOCK,
            reserve_block_zero=True,
        )
    args, _ = build_inputs(
        binding,
        torch.float32,
        DEVICE,
        invalid_slot_every=invalid_slot_every,
    )
    args[-1].fill_(float("nan"))
    return args


def _run_and_compare(args):
    kv_before = args[0].clone()
    expected_state, expected_latent = torch_reference(*args)
    flaggems_vllm.fused_save_compress_norm(*args)
    _assert_results(args, expected_state, expected_latent, kv_before)


def _assert_results(
    args,
    expected_state,
    expected_latent,
    kv_before,
    *,
    rtol=0.004,
    atol=1e-6,
):
    kv_score, _, state, _, _, _, _, _, _, latent = args
    assert torch.equal(kv_score, kv_before)
    if state is not None:
        assert torch.equal(state, expected_state)
    assert torch.equal(latent.isnan(), expected_latent.isnan())
    valid = ~expected_latent.isnan()
    torch.testing.assert_close(
        latent[valid].float(),
        expected_latent[valid].float(),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.fused_save_compress_norm
@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize("use_graph", [False, True])
@pytest.mark.parametrize(
    "num_tokens,num_reqs,block_nums",
    SHAPE_TRIPLES,
    ids=SHAPE_IDS,
)
@torch.inference_mode()
def test_matches_pytorch_reference(
    compress_ratio,
    use_graph,
    num_tokens,
    num_reqs,
    block_nums,
):
    if use_graph and not GRAPH_SUPPORTED:
        pytest.skip(f"{DEVICE} graph capture API is unavailable")

    args = _make_case(compress_ratio, num_tokens, num_reqs, block_nums)
    kv_score, _, state, _, _, _, _, _, _, latent = args

    def run():
        flaggems_vllm.fused_save_compress_norm(*args)

    run()

    graph = None
    if use_graph:
        stream = torch_device_fn.Stream()
        stream.wait_stream(torch_device_fn.current_stream())
        with torch_device_fn.stream(stream):
            run()
        torch_device_fn.current_stream().wait_stream(stream)
        graph = GRAPH_TYPE()
        with torch_device_fn.graph(graph):
            run()

    for _ in range(3):
        kv_score.normal_()
        if state is not None:
            state.normal_()
        latent.fill_(float("nan"))
        kv_before = kv_score.clone()
        expected_state, expected_latent = torch_reference(*args)
        if graph is None:
            run()
        else:
            graph.replay()
        _assert_results(args, expected_state, expected_latent, kv_before)


@pytest.mark.fused_save_compress_norm
@pytest.mark.skipif(not HAS_VLLM_NATIVE, reason="vLLM native baseline unavailable")
@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize(
    "num_tokens,num_reqs,block_nums",
    SHAPE_TRIPLES,
    ids=SHAPE_IDS,
)
@torch.inference_mode()
def test_gems_matches_vllm_native(
    compress_ratio,
    num_tokens,
    num_reqs,
    block_nums,
):
    args = _make_case(compress_ratio, num_tokens, num_reqs, block_nums)
    native_args = [
        value.clone() if isinstance(value, torch.Tensor) else value for value in args
    ]
    VLLM_NATIVE(*native_args)
    torch_device_fn.synchronize()

    kv_before = args[0].clone()
    flaggems_vllm.fused_save_compress_norm(*args)
    # The benchmark compares BF16 latents from two independently reduced
    # kernels; allow one BF16 rounding step while still checking the result.
    _assert_results(
        args, native_args[2], native_args[-1], kv_before, rtol=1e-2, atol=1e-2
    )


@pytest.mark.fused_save_compress_norm
@torch.inference_mode()
def test_ratio1_non_multiple_of_launch_tile():
    """Exercise a CR1 tail block for every current backend launch policy."""
    args = _make_case(
        compress_ratio=1,
        num_tokens=16385,
        num_reqs=512,
        block_nums=1024,
    )
    _run_and_compare(args)


@pytest.mark.parametrize("compress_ratio", [1, 2])
@torch.inference_mode()
def test_invalid_slots_match_reference(compress_ratio):
    use_ascend_reference = DEVICE == "npu" and compress_ratio == 2
    args = _make_case(
        compress_ratio,
        64,
        16,
        32,
        invalid_slot_every=0 if use_ascend_reference else 3,
    )
    if use_ascend_reference:
        # The Ascend compressor requires valid request-start slots. Exercise
        # invalid intermediate slots while keeping the full Ascend reference
        # path enabled.
        slot_mapping = args[3]
        query_start_loc = args[4]
        starts = query_start_loc[:-1].to(torch.int64)
        invalid = (
            torch.arange(
                slot_mapping.numel(),
                device=slot_mapping.device,
            )
            % 3
            == 0
        )
        invalid[starts] = False
        slot_mapping[invalid] = -1
        kv_before = args[0].clone()
        expected_state, _ = torch_reference(*args, use_ascend=False)
        _, expected_latent = torch_reference(*args)
        flaggems_vllm.fused_save_compress_norm(*args)
        _assert_results(args, expected_state, expected_latent, kv_before)
    else:
        _run_and_compare(args)


@pytest.mark.parametrize(
    "lengths,start_positions",
    [
        ((7, 8, 8), (7, 8, 13)),
        ((9, 10, 11), (8, 9, 10)),
    ],
)
@torch.inference_mode()
def test_ratio2_fused_state_store_ring_edges(lengths, start_positions):
    """Exercise endpoint ownership and predecessor-slot collisions."""
    torch.manual_seed(23)
    capacity = 32 if DEVICE == "npu" else 8
    actual_tokens = sum(lengths)
    positions = torch.empty(actual_tokens, dtype=torch.int64, device=DEVICE)
    slots = torch.empty_like(positions)
    query_start_loc = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()],
        dtype=torch.int32,
        device=DEVICE,
    )
    req_ids = torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.int32, device=DEVICE),
        torch.tensor(lengths, dtype=torch.int64, device=DEVICE),
    )
    if DEVICE == "npu":
        blocks = (2, 1, 3)
    else:
        blocks = (2, 0, 1)
    cursor = 0
    for req, (length, position) in enumerate(zip(lengths, start_positions)):
        rows = slice(cursor, cursor + length)
        req_positions = torch.arange(
            position,
            position + length,
            dtype=torch.int64,
            device=DEVICE,
        )
        positions[rows] = req_positions
        slots[rows] = blocks[req] * capacity + req_positions % capacity
        cursor += length

    state = torch.randn(
        max(blocks) + 1,
        capacity,
        1024,
        dtype=torch.float32,
        device=DEVICE,
    )
    args = (
        torch.randn(actual_tokens, 1024, dtype=torch.float32, device=DEVICE),
        positions,
        state,
        slots,
        query_start_loc,
        req_ids,
        torch.randn(512, dtype=torch.bfloat16, device=DEVICE),
        1e-20,
        2,
        torch.empty(actual_tokens, 512, dtype=torch.bfloat16, device=DEVICE),
    )
    args[-1].fill_(float("nan"))
    _run_and_compare(args)


@torch.inference_mode()
def test_ratio2_single_request_uses_real_query_end():
    """Graph padding must not extend the single request's ring state range."""
    torch.manual_seed(29)
    num_tokens = 48
    actual_tokens = 40
    capacity = 32
    positions = torch.arange(num_tokens, dtype=torch.int64, device=DEVICE)
    slots = torch.full(
        (num_tokens,),
        -1,
        dtype=torch.int64,
        device=DEVICE,
    )
    slots[:actual_tokens] = capacity + positions[:actual_tokens] % capacity
    args = (
        torch.randn(num_tokens, 1024, dtype=torch.float32, device=DEVICE),
        positions,
        torch.randn(2, capacity, 1024, dtype=torch.float32, device=DEVICE),
        slots,
        torch.tensor([0, actual_tokens], dtype=torch.int32, device=DEVICE),
        torch.zeros(num_tokens, dtype=torch.int32, device=DEVICE),
        torch.randn(512, dtype=torch.bfloat16, device=DEVICE),
        1e-20,
        2,
        torch.empty(num_tokens, 512, dtype=torch.bfloat16, device=DEVICE),
    )
    args[-1].fill_(float("nan"))
    _run_and_compare(args)


@pytest.mark.parametrize("compress_ratio", [1, 2])
@torch.inference_mode()
def test_empty_mapping_is_noop(compress_ratio):
    num_tokens = 4
    kv_score = torch.randn(
        num_tokens,
        512 * compress_ratio,
        dtype=torch.float32,
        device=DEVICE,
    )
    positions = torch.arange(num_tokens, dtype=torch.int64, device=DEVICE)
    slots = torch.empty(0, dtype=torch.int64, device=DEVICE)
    weight = torch.randn(512, dtype=torch.bfloat16, device=DEVICE)
    latent = torch.zeros(num_tokens, 512, dtype=torch.bfloat16, device=DEVICE)
    latent_before = latent.clone()
    kv_before = kv_score.clone()
    if compress_ratio == 2:
        state = torch.randn(1, 8, 1024, dtype=torch.float32, device=DEVICE)
        state_before = state.clone()
        qsl = torch.tensor([0, 0], dtype=torch.int32, device=DEVICE)
        req_ids = torch.empty(0, dtype=torch.int32, device=DEVICE)
    else:
        state = state_before = qsl = req_ids = None

    flaggems_vllm.fused_save_compress_norm(
        kv_score,
        positions,
        state,
        slots,
        qsl,
        req_ids,
        weight,
        1e-20,
        compress_ratio,
        latent,
    )

    assert torch.equal(kv_score, kv_before)
    assert torch.equal(latent, latent_before)
    if state is not None:
        assert torch.equal(state, state_before)


@torch.inference_mode()
def test_rejects_unsupported_compress_ratio():
    with pytest.raises(AssertionError):
        flaggems_vllm.fused_save_compress_norm(
            torch.empty(1, 1536, dtype=torch.float32, device=DEVICE),
            torch.zeros(1, dtype=torch.int64, device=DEVICE),
            None,
            torch.zeros(1, dtype=torch.int64, device=DEVICE),
            None,
            None,
            torch.empty(512, dtype=torch.bfloat16, device=DEVICE),
            1e-20,
            3,
            torch.empty(1, 512, dtype=torch.bfloat16, device=DEVICE),
        )


@torch.inference_mode()
def test_baseline_input_contract():
    args, _ = build_inputs(
        {
            "num_tokens": 16,
            "num_reqs": 4,
            "block_nums": 8,
            "compress_ratio": 2,
        },
        torch.float32,
        DEVICE,
    )
    repeated_args, _ = build_inputs(
        {
            "num_tokens": 16,
            "num_reqs": 4,
            "block_nums": 8,
            "compress_ratio": 2,
        },
        torch.float32,
        DEVICE,
    )
    assert args[0].shape == (16, 1024)
    assert args[2].shape == (8, 8, 1024)
    query_start_loc = args[4]
    lengths = query_start_loc[1:] - query_start_loc[:-1]
    assert torch.equal(query_start_loc, repeated_args[4])
    assert torch.equal(args[5], repeated_args[5])
    assert torch.all(lengths > 0)
    assert int(lengths.sum()) == 16
    assert int(lengths.min()) < int(lengths.max())
