# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""One Mamba2 case matrix for NVIDIA, MThreads, T-Head, MetaX, Hygon and Ascend 910B.

Accuracy cases use representative combinations of the upstream shapes and dtypes.
MThreads, T-Head and supported NVIDIA environments use native vLLM. Other
devices use the independent PyTorch convolution and SSM reference below.
"""

import copy
import importlib.metadata
import sys
from contextlib import contextmanager
from itertools import accumulate, product
from types import SimpleNamespace

import pytest
import torch

import flaggems_vllm as gems
from baseline import mamba_mixer2 as workload
from tests import conftest as cfg

if gems.vendor_name in ("hygon", "ascend", "thead", "enflame"):
    # Exercise the same public entry that vLLM callers use.
    from flaggems_vllm import mamba_mixer2, mamba_mixer2_forward
else:
    from flaggems_vllm.ops.mamba_mixer2 import mamba_mixer2, mamba_mixer2_forward

if gems.vendor_name == "thead":
    from flaggems_vllm.runtime.backend._thead.ops.mamba_mixer2 import convolution
elif gems.vendor_name == "enflame":
    from flaggems_vllm.runtime.backend._enflame.ops.mamba_mixer2 import convolution
else:
    from flaggems_vllm.ops.mamba_mixer2 import convolution

# NGC vLLM 0.31 lacks the 0.32 state protocol. Use the same
# independent reference as other backends while exercising the CUDA candidate.
_USE_NATIVE_REFERENCE = gems.vendor_name in ("mthreads", "thead") or (
    gems.vendor_name == "nvidia"
    and importlib.metadata.version("vllm").split("+")[0] != "0.31.0"
)
_TEST_DEVICE = gems.device
_device_fn = gems.runtime.torch_device_fn
pytestmark = pytest.mark.usefixtures("require_mamba_mixer2_accelerator")


def require_modern_vllm():
    if not _USE_NATIVE_REFERENCE:
        return
    if importlib.metadata.version("vllm") not in workload.MODERN_VLLM_VERSIONS:
        pytest.fail(f"Mamba2 state protocol requires {workload.MODERN_VLLM_VERSIONS}")


def check_modern_native(data, context_entry=False):
    """Compare every persistent state using the backend's reference provider."""
    if not _USE_NATIVE_REFERENCE:
        expected = _torch_reference_expected(data)
        if context_entry:
            call = _reference_op().prepare(data)
            with _override_reference_context(call.context):
                mamba_mixer2(data["projected_states"], data["output"], "fixture")
        else:
            mamba_mixer2_forward(**data)
        _assert_torch_reference_result(data, expected)
        return
    from vllm.forward_context import override_forward_context

    native = _reference_op()
    assert native is not None, workload.NATIVE_UNAVAILABLE_REASON
    before = workload.snapshot(data)
    call = native.prepare(data)
    call()
    expected = workload.snapshot(data)
    workload.restore(data, before)
    if context_entry:
        # The native adapter may use the equivalent dense FlashInfer layout.
        call.context.attn_metadata["fixture"].query_start_loc_d = data[
            "metadata"
        ].query_start_loc_d
        with override_forward_context(call.context):
            mamba_mixer2(data["projected_states"], data["output"], "fixture")
    else:
        mamba_mixer2_forward(**data)
    actual = workload.snapshot(data)
    rtol, atol = (8e-3, 3e-3) if data["output"].dtype == torch.float32 else (5e-2, 5e-2)
    for name, value in expected.items():
        if name == "projected_states":
            torch.testing.assert_close(actual[name], before[name], rtol=0, atol=0)
            continue
        torch.testing.assert_close(
            actual[name],
            value,
            rtol=rtol,
            atol=atol,
            msg=lambda message: f"{name}: {message}",
        )


# optest looks for op_timeout and the operator marker on the same function.
@pytest.mark.op_timeout(12600)
@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("case", workload.modern_cases(), ids=lambda case: case.name)
def test_mamba_mixer2_032_shared_case(case):
    """Use the exact performance/collector geometry for native state parity."""
    import json

    require_modern_vllm()
    binding = {"case": case.name}
    assert binding in workload.grid()
    assert _unsupported_reason(binding, case.dtype) is None
    # Config is written by the standard collector, including nested ReplaySSM
    # tensors, checkpoint metadata and integer-keyed scheduler dictionaries.
    description = json.loads(json.dumps(workload.config(binding, case.dtype)))
    assert description["dims"]["case"] == case.name
    args, data = _build_collector_inputs(binding, case.dtype, gems.device)
    assert not args
    data.pop("_prepared_call")
    check_modern_native(data)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["DS", "SD"])
@pytest.mark.parametrize("num_spec", [0, 3])
def test_mamba_mixer2_032_align_checkpoint(dtype, layout, num_spec):
    require_modern_vllm()
    data = _build_inputs(
        2,
        [35, 17],
        dtype=dtype,
        conv_layout=layout,
        chunk_size=8,
        cache_mode="align",
        num_spec=num_spec,
        decode_lengths=[num_spec + 1, 1],
        checkpoint_offsets=[5, 0],
    )
    check_modern_native(data, context_entry=True)
    # Resume directly from the saved middle-of-prefill checkpoint.
    follow = _build_inputs(
        0,
        [30],
        dtype=dtype,
        conv_layout=layout,
        chunk_size=8,
        cache_mode="align",
        checkpoint_offsets=[13],
    )
    src = data["metadata"].checkpoint_meta.state_indices[0]
    dst = follow["metadata"].state_indices_tensor_p[0]
    for name in ("conv_state", "ssm_state"):
        follow[name][dst, ..., : follow[name].shape[-1]].copy_(
            data[name][src, ..., : follow[name].shape[-1]]
        )
    check_modern_native(follow)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize(
    "dtype,layout,window",
    [
        pytest.param(dtype, layout, window, id=f"{window}-{layout}-dtype{index}")
        for window in (1, 3)
        for layout in ("DS", "SD")
        for index, dtype in enumerate((torch.float32, torch.float16, torch.bfloat16))
        if window == 1 or dtype == torch.bfloat16
    ],
)
def test_mamba_mixer2_032_replayssm_triton(dtype, layout, window):
    require_modern_vllm()
    data = _build_inputs(
        3,
        [],
        dtype=dtype,
        conv_layout=layout,
        heads=4,
        head_dim=17,
        state_size=23,
        groups=2,
        replay_window=window,
        padding=2,
    )
    for step in range(window * 2 + 1):
        data["projected_states"].normal_()
        data["metadata"].write_pos_d.fill_(step % window)
        data["metadata"].is_flush_d.fill_(step % window == window - 1)
        check_modern_native(data, context_entry=True)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_mamba_mixer2_032_replayssm_mixed_prefill(dtype):
    require_modern_vllm()
    data = _build_inputs(
        2,
        [35, 17],
        dtype=dtype,
        state_dtype=dtype,
        chunk_size=8,
        cache_mode="align",
        checkpoint_offsets=[5, 0],
        replay_window=3,
    )
    data["metadata"].is_flush_d[1] = 1
    check_modern_native(data, context_entry=True)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("layout", ["DS", "SD"])
def test_mamba_mixer2_032_shared_pages(layout):
    require_modern_vllm()
    data = _build_inputs(
        2,
        [35, 17],
        dtype=torch.float16,
        conv_layout=layout,
        cache_mode="align",
        checkpoint_offsets=[5, 0],
        chunk_size=8,
        replay_window=3,
        paged_cache=True,
    )
    raw = data["metadata"]._cache_storage
    before = raw.clone()
    check_modern_native(data, context_entry=True)
    page = data["metadata"]._page_layout[0]
    padding = torch.ones(page, device=_TEST_DEVICE, dtype=torch.bool)
    for start, size in data["metadata"]._page_regions:
        padding[start : start + size] = False
    torch.testing.assert_close(
        raw.view(-1, page)[:, padding],
        before.view(-1, page)[:, padding],
        rtol=0,
        atol=0,
    )


@pytest.mark.mamba_mixer2
def test_mamba_mixer2_032_prefill_resets_ring_trackers():
    require_modern_vllm()
    data = _build_inputs(
        0,
        [35, 17],
        cache_mode="align",
        chunk_size=8,
        checkpoint_offsets=[5, 0],
        replay_window=4,
        replay_backend="flashinfer",
    )
    for key in ("ring_start", "prev_num_accepted", "prev_query_len"):
        data["replay"][key].fill_(3)
    check_modern_native(data, context_entry=True)


def native_expected(data):
    """Run the selected reference and restore the candidate's input state."""
    if not _USE_NATIVE_REFERENCE:
        expected = _torch_reference_expected(data)
        return tuple(
            expected[name].to(data[name].device)
            for name in ("output", "conv_state", "ssm_state")
        )
    if (
        data["metadata"].num_prefill_tokens
        and data["output"].dtype == torch.bfloat16
        and data["ssm_state"].shape[-1] > 128
    ):
        pytest.fail(
            "BF16 large-state prefill has no safe native reference on this compiler; "
            "this combination must not be included in the test matrix"
        )
    op = _reference_op()
    if op is None:
        pytest.fail(workload.NATIVE_UNAVAILABLE_REASON or "vLLM native unavailable")
    before = workload.snapshot(data)
    reference = workload.native_reference_inputs(data)
    pool = data["ssm_state"].shape[0]
    try:
        call = op.prepare(reference)
        call()
        return (
            reference["output"].clone(),
            reference["conv_state"][:pool].clone(),
            reference["ssm_state"][:pool].clone(),
        )
    finally:
        workload.restore(data, before)


def assert_result(data, expected, dtype):
    rtol, atol = {
        torch.float32: (8e-3, 3e-3),
        torch.float16: (1e-2, 1e-2),
        torch.bfloat16: (5e-2, 5e-2),
    }[dtype]
    # vLLM leaves null-request output rows undefined. Compare valid rows and
    # separately assert the candidate's stronger no-write behavior in null tests.
    ignored = set()
    meta = data.get("metadata")
    partitions = (("d", 0), ("p", meta.num_decode_tokens)) if meta is not None else ()
    for suffix, offset in partitions:
        table = getattr(meta, "state_indices_tensor_" + suffix)
        if table.ndim == 1:
            table = table[:, None]
        cu = getattr(meta, "query_start_loc_" + suffix).cpu().tolist()
        for req, row in enumerate(table.cpu().tolist()):
            if row and row[0] <= 0:
                ignored.update(range(offset + cu[req], offset + cu[req + 1]))
    for name, value in zip(("output", "conv_state", "ssm_state"), expected):
        actual = data[name]
        if name == "output" and ignored:
            rows = [row for row in range(actual.shape[0]) if row not in ignored]
            actual, value = actual[rows], value[rows]
        torch.testing.assert_close(
            actual.cpu(),
            value.cpu(),
            rtol=rtol,
            atol=atol,
            msg=lambda message: f"{name}: {message}",
        )


TEST_DTYPES = [torch.bfloat16] if cfg.QUICK_MODE else workload.DTYPES
TEST_LAYOUTS = ["SD"] if cfg.QUICK_MODE else ["DS", "SD"]


# Check padding and unused slots once per batch shape. The strided tests
# below still exercise decode, prefill and mixed batches with all dtypes.
NATIVE_CASES = [
    (1, [], torch.bfloat16, True),
    (0, [33], torch.bfloat16, True),
    (3, [17, 65], torch.bfloat16, True),
]
if not cfg.QUICK_MODE:
    NATIVE_CASES += [
        (0, [1, 31, 32, 63], torch.float32, False),
        (16, [], torch.float16, False),
        (0, [0, 65, 0], torch.float16, False),
        (0, [257], torch.float32, False),
        (0, [], torch.float32, False),
        (0, [0], torch.float16, False),
    ]


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("nd,lengths,dtype,initial", NATIVE_CASES)
def test_mamba_mixer2_native_matrix(nd, lengths, dtype, initial):
    data = _build_inputs(nd, lengths, dtype=dtype, initial=initial, padding=2)
    expected = native_expected(data)
    before = workload.snapshot(data)
    mamba_mixer2_forward(**data)
    _device_fn.synchronize()
    assert_result(data, expected, dtype)
    torch.testing.assert_close(
        data["projected_states"], before["projected_states"], rtol=0, atol=0
    )
    used = set(
        data["metadata"].state_indices_tensor_d.cpu().flatten().tolist()
        + data["metadata"].state_indices_tensor_p.cpu().tolist()
    )
    unused = [i for i in range(data["ssm_state"].shape[0]) if i not in used]
    for name in ("conv_state", "ssm_state"):
        torch.testing.assert_close(
            data[name][unused], before[name][unused], rtol=0, atol=0
        )
    torch.testing.assert_close(
        data["output"][-2:], before["output"][-2:], rtol=0, atol=0
    )


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("nd,lengths", [(1, []), (0, [33, 65]), (3, [17, 65])])
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("layout", TEST_LAYOUTS)
def test_mamba_mixer2_native(nd, lengths, dtype, layout):
    data = _build_inputs(nd, lengths, dtype=dtype, strided=True, conv_layout=layout)
    native = _reference_op()
    if native is None:
        pytest.fail(workload.NATIVE_UNAVAILABLE_REASON or "Native unavailable")
    expected = native_expected(data)
    mamba_mixer2_forward(**data)
    _device_fn.synchronize()
    assert_result(data, expected, dtype)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("dtype", TEST_DTYPES)
def test_mamba_mixer2_low_precision_caches_and_optional_bias(dtype):
    for nd, lengths in ((2, []), (0, [17, 65])):
        data = _build_inputs(
            nd,
            lengths,
            dtype=dtype,
            state_dtype=dtype,
            conv_dtype=torch.float32,
            bias=False,
            activation=None,
            heads=4,
            head_dim=17,
            state_size=23,
        )
        expected = native_expected(data)
        mamba_mixer2_forward(**data)
        assert_result(data, expected, dtype)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("width,chunk", [(2, 16), (3, 64), (4, 128), (4, 256)])
def test_mamba_mixer2_chunk_and_convolution_boundaries(width, chunk):
    data = _build_inputs(
        2, [1, chunk - 1, chunk, chunk + 1], width=width, chunk_size=chunk, padding=1
    )
    expected = native_expected(data)
    mamba_mixer2_forward(**data)
    assert_result(data, expected, torch.float32)


@pytest.mark.mamba_mixer2
def test_mamba_mixer2_null_decode_slots():
    data = _build_inputs(3, [])
    data["metadata"].state_indices_tensor_d[0] = 0
    data["metadata"].state_indices_tensor_d[1] = 0
    expected = native_expected(data)
    before = workload.snapshot(data)
    mamba_mixer2_forward(**data)
    assert_result(data, expected, torch.float32)
    torch.testing.assert_close(data["output"][:2], before["output"][:2], rtol=0, atol=0)


@pytest.mark.mamba_mixer2
def test_mamba_mixer2_strided_state_indices():
    data = _build_inputs(3, [17, 65], conv_layout="SD")
    for suffix in ("d", "p"):
        name = "state_indices_tensor_" + suffix
        slots = getattr(data["metadata"], name).flatten()
        storage = torch.empty(
            (slots.numel(), 3), device=_TEST_DEVICE, dtype=slots.dtype
        )
        storage[:, 0] = slots
        setattr(
            data["metadata"], name, storage[:, :1] if suffix == "d" else storage[:, 0]
        )
    expected = native_expected(data)
    mamba_mixer2_forward(**data)
    assert_result(data, expected, torch.float32)


@pytest.mark.mamba_mixer2
def test_mamba_mixer2_nonfinite_decode():
    data = _build_inputs(3, [])
    data["projected_states"][:, -4:] = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), -0.0], device=_TEST_DEVICE
    )
    expected = native_expected(data)
    mamba_mixer2_forward(**data)
    for name, ref in zip(("output", "conv_state", "ssm_state"), expected):
        torch.testing.assert_close(
            data[name].cpu(), ref.cpu(), rtol=8e-3, atol=3e-3, equal_nan=True
        )


@pytest.mark.mamba_mixer2
def test_mamba_mixer2_prefill_then_decode():
    data = _build_inputs(0, [17, 65], dtype=torch.float32)
    expected = native_expected(data)
    mamba_mixer2_forward(**data)
    assert_result(data, expected, torch.float32)
    slots = data["metadata"].state_indices_tensor_p
    for step in range(4):
        next_data = _build_inputs(2, [], dtype=torch.float32, seed=step + 30)
        next_data["conv_state"] = data["conv_state"]
        next_data["ssm_state"] = data["ssm_state"]
        for name in ("conv_weight", "conv_bias", "A", "D", "dt_bias"):
            next_data[name] = data[name]
        next_data["metadata"].state_indices_tensor_d = slots
        expected = native_expected(next_data)
        mamba_mixer2_forward(**next_data)
        assert_result(next_data, expected, torch.float32)


@pytest.mark.mamba_mixer2
def test_mamba_mixer2_context_entry(monkeypatch):
    data = _build_inputs(2, [17])
    expected = native_expected(data)
    h, p = data["ssm_state"].shape[1:3]
    layer = SimpleNamespace(
        kv_cache=(data["conv_state"], data["ssm_state"]),
        conv_weights=data["conv_weight"],
        conv1d=SimpleNamespace(bias=data["conv_bias"]),
        A=data["A"],
        D=data["D"],
        dt_bias=data["dt_bias"],
        activation="silu",
        cache_config=SimpleNamespace(mamba_cache_mode="none"),
        num_spec=0,
    )
    context = SimpleNamespace(
        no_compile_layers={"test": layer}, attn_metadata={"test": data["metadata"]}
    )
    modules = {
        "vllm.forward_context": SimpleNamespace(get_forward_context=lambda: context),
        "vllm.model_executor.layers.mamba.mamba_utils": SimpleNamespace(
            is_conv_state_dim_first=lambda: True
        ),
        "vllm.utils.torch_utils": SimpleNamespace(
            _resolve_layer_name=lambda name: name
        ),
    }
    for name, value in modules.items():
        monkeypatch.setitem(sys.modules, name, value)
    assert data["output"].shape[1] == h * p
    assert mamba_mixer2(data["projected_states"], data["output"], "test") is None
    assert_result(data, expected, torch.float32)
    # vLLM creates A/D/dt_bias as Parameters; inference mode must still accept them.
    for name in ("A", "D", "dt_bias"):
        setattr(layer, name, torch.nn.Parameter(data[name]))
    before = workload.snapshot(data)
    with pytest.raises(NotImplementedError, match="inference"):
        mamba_mixer2(data["projected_states"], data["output"], "test")
    for name, value in before.items():
        torch.testing.assert_close(data[name], value, rtol=0, atol=0)
    expected = native_expected(data)
    with torch.inference_mode():
        mamba_mixer2(data["projected_states"], data["output"], "test")
    assert_result(data, expected, torch.float32)
    context.attn_metadata = None
    saved = workload.snapshot(data)
    mamba_mixer2(data["projected_states"], data["output"], "test")
    for name, value in saved.items():
        torch.testing.assert_close(data[name], value, rtol=0, atol=0)


@pytest.fixture(scope="module")
def native_mixer():
    native = _reference_op()
    if native is None:
        pytest.fail(workload.NATIVE_UNAVAILABLE_REASON or "Native unavailable")
    return native


def upstream_supported_cases():
    return [
        pytest.param(case, id=case.name)
        for case in workload.perf_cases()
        if not case.unsupported_reason and (not cfg.QUICK_MODE or case.core)
    ]


def check_native(data, native_mixer):
    """Compare output and caches with native vLLM or the PyTorch reference."""
    expected = native_expected(data)
    mamba_mixer2_forward(**data)
    assert_result(data, expected, data["output"].dtype)


def assert_untouched(data, before):
    torch.testing.assert_close(
        data["projected_states"], before["projected_states"], rtol=0, atol=0
    )
    used = sorted(workload.written_state_slots(data))
    untouched = torch.ones(
        data["ssm_state"].shape[0], device=data["ssm_state"].device, dtype=torch.bool
    )
    untouched[used] = False
    torch.testing.assert_close(
        data["ssm_state"][untouched], before["ssm_state"][untouched], rtol=0, atol=0
    )


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("case", upstream_supported_cases())
def test_mamba_mixer2_upstream_supported(case, native_mixer):
    """Every supported binding used by the upstream-derived benchmark matrix."""
    data = _build_inputs(case.nd, case.lengths, dtype=case.dtype, **case.parameters)
    check_native(data, native_mixer)


def continuous_prefill_cases():
    axes, _, _ = workload._test_parameters(
        "test_mamba_ssm_ssd.py", "test_mamba_chunk_scan_cont_batch"
    )
    # Replay each schedule on the smallest ragged and largest aligned heads.
    # upstream_supported_cases already covers the full head geometry grid.
    geometries = [
        (min(axes["n_heads"]), min(axes["d_head"])),
        (max(axes["n_heads"]), max(axes["d_head"])),
    ]
    return [
        pytest.param(
            (dtype, h, p, chunk, rounds),
            TEST_LAYOUTS[index % len(TEST_LAYOUTS)],
            id=f"h{h}_p{p}_full{full}_c{chunk}_schedule{index}",
        )
        for h, p in geometries
        for dtype in axes["itype"]
        for index, (full, chunk, _, rounds) in enumerate(
            axes["seq_len_chunk_size_cases"]
        )
        if not cfg.QUICK_MODE or ((h, p) == geometries[-1] and full > 256)
    ]


def check_prefill_partition(rounds, native_mixer, **parameters):
    """Consume each sequence in order, carrying both real caches between calls.

    Compare every round with native, then reassemble sequence-major outputs and
    compare them and the entire final cache pool with a single full invocation.
    Every round uses fresh scheduler metadata, and retains the full run's slots.
    """
    lengths = [sum(parts) for parts in zip(*rounds)]
    full = _build_inputs(0, lengths, **parameters)
    initial = parameters.get("initial", False)
    before = workload.snapshot(full)
    check_native(full, native_mixer)
    expected = tuple(full[k].clone() for k in ("output", "conv_state", "ssm_state"))
    workload.restore(full, before)
    boundaries = list(accumulate([0, *lengths]))
    taken = [0] * len(lengths)
    outputs = [[] for _ in lengths]
    for step, parts in enumerate(rounds):
        options = dict(parameters, initial=initial or step > 0)
        part = _build_inputs(0, parts, **options)
        for name in (
            "conv_weight",
            "conv_bias",
            "A",
            "D",
            "dt_bias",
            "conv_state",
            "ssm_state",
        ):
            part[name] = full[name]
        part["metadata"].state_indices_tensor_p = full[
            "metadata"
        ].state_indices_tensor_p
        rows = [
            full["projected_states"][start + offset : start + offset + count]
            for start, offset, count in zip(boundaries, taken, parts)
        ]
        part["projected_states"].copy_(torch.cat(rows))
        check_native(part, native_mixer)
        for i, output in enumerate(part["output"].split(parts)):
            outputs[i].append(output.clone())
            taken[i] += parts[i]
    full["output"] = torch.cat([torch.cat(sequence) for sequence in outputs])
    assert_result(full, expected, full["output"].dtype)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("case,layout", continuous_prefill_cases())
def test_mamba_mixer2_upstream_continuous_prefill(case, layout, native_mixer):
    dtype, h, p, chunk, rounds = case
    check_prefill_partition(
        rounds,
        native_mixer,
        heads=h,
        head_dim=p,
        state_size=p,
        groups=h,
        dtype=dtype,
        state_dtype=dtype,
        chunk_size=chunk,
        initial=False,
        conv_layout=layout,
    )


def split_prefill_cases():
    axes, constants, _ = workload._test_parameters(
        "test_mamba_ssm_ssd.py", "test_mamba_chunk_scan_cont_batch_prefill_chunking"
    )
    variants = [("DS", False, torch.float32), ("SD", True, torch.bfloat16)]
    seqlens = axes["seqlens"]
    if cfg.QUICK_MODE:
        variants = variants[-1:]
        seqlens = seqlens[-1:]

    return [
        pytest.param(
            layout,
            initial,
            dtype,
            (lengths, chunk, constants["n_heads"], constants["d_head"]),
            id=f"{layout}-{initial}-dtype{index}-t{'x'.join(map(str, lengths))}_c{chunk}",
        )
        for index, (layout, initial, dtype) in enumerate(variants)
        for chunk, lengths in product(axes["chunk_size"], seqlens)
        # The native SSD BMM is unstable for this BF16 prefill on MUSA.
        if not (
            layout == "SD"
            and initial
            and dtype == torch.bfloat16
            and chunk == 256
            and tuple(lengths) == (270, 88, 212, 203)
        )
    ]


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("layout,initial,dtype,case", split_prefill_cases())
def test_mamba_mixer2_prefill_split_equivalence(
    case, dtype, initial, layout, native_mixer
):
    lengths, chunk, h, p = case
    first = tuple(length // 2 for length in lengths)
    second = tuple(length - count for length, count in zip(lengths, first))
    check_prefill_partition(
        [first, second],
        native_mixer,
        heads=h,
        head_dim=p,
        state_size=p,
        groups=h,
        dtype=dtype,
        state_dtype=dtype,
        chunk_size=chunk,
        initial=initial,
        conv_layout=layout,
    )


def convolution_cases():
    """Keep every convolution geometry and both layouts for single-token updates."""
    # Vary bias independently of activation and padding between adjacent shapes.
    # Single-valued upstream axes (e.g. BF16 for varlen) always take precedence.
    profiles = (
        dict(
            itype=torch.float32,
            silu_activation=False,
            has_bias=False,
            with_padding=True,
        ),
        dict(
            itype=torch.bfloat16,
            silu_activation=True,
            has_bias=True,
            with_padding=False,
        ),
        dict(
            itype=torch.bfloat16,
            silu_activation=False,
            has_bias=True,
            with_padding=True,
        ),
        dict(
            itype=torch.float32,
            silu_activation=True,
            has_bias=False,
            with_padding=False,
        ),
    )
    cases = []
    for name in (
        "test_causal_conv1d_update",
        "test_causal_conv1d_update_with_batch_gather",
        "test_causal_conv1d_varlen",
    ):
        axes, _, _ = workload._test_parameters("test_causal_conv1d.py", name)
        shape_axes = {
            key: values for key, values in axes.items() if key not in profiles[0]
        }
        shapes = list(product(*shape_axes.values()))
        for index, shape in enumerate(shapes):
            if cfg.QUICK_MODE and index not in (0, len(shapes) - 1):
                continue
            layouts = TEST_LAYOUTS
            if not cfg.QUICK_MODE and name != "test_causal_conv1d_update":
                # Pair each layout with both even and odd bias profiles.
                layouts = [("SD", "DS", "DS", "SD")[index % 4]]
            for layout in layouts:
                profile = profiles[2 * (index % 2) + (layout == "SD")]
                params = dict(zip(shape_axes, shape))
                for key in profile.keys() & axes.keys():
                    params[key] = axes[key][0] if len(axes[key]) == 1 else profile[key]
                case_id = "_".join(
                    f"{key}={str(params[key]).removeprefix('torch.')}" for key in axes
                )
                cases.append(
                    pytest.param(
                        (name, params), layout, id=f"{layout}-{name}_{case_id}"
                    )
                )
    return cases


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("case,layout", convolution_cases())
def test_mamba_mixer2_upstream_convolution(case, layout):
    name, params = case
    dtype, dim, width = params["itype"], params["dim"], params["width"]
    varlen = name == "test_causal_conv1d_varlen"
    batch = params.get("batch", params.get("batch_size", 2))
    padding = (3 if varlen else 5) if params.get("with_padding", False) else 0
    if varlen:
        total = params["seqlen"]
        generator = torch.Generator().manual_seed(0)
        positions = (
            torch.randperm(total - 1, generator=generator)[: batch + padding - 1]
            .sort()
            .values
        )
        lengths = torch.diff(
            torch.cat([torch.tensor([-1]), positions, torch.tensor([total - 1])])
        ).tolist()
    else:
        lengths = [params["seqlen"]] * (batch + padding)
    cu = list(accumulate([0, *lengths]))
    torch.manual_seed(17)
    x = torch.randn((cu[-1], dim + 7), device=_TEST_DEVICE, dtype=dtype)[:, :dim]
    weight = torch.randn((dim, width), device=_TEST_DEVICE, dtype=dtype)
    bias = (
        torch.randn(dim, device=_TEST_DEVICE, dtype=dtype)
        if params["has_bias"]
        else None
    )
    activation = "silu" if params["silu_activation"] else None
    pool = 10 * batch
    state = torch.randn((pool, dim, width - 1), device=_TEST_DEVICE, dtype=dtype)
    if layout == "SD":
        state = state.transpose(-1, -2).contiguous().transpose(-1, -2)
    expected_state = state.clone()
    slots = torch.randperm(pool - 1, device=_TEST_DEVICE, dtype=torch.int32)[:batch] + 1
    slots = torch.cat(
        [slots, torch.zeros(padding, device=_TEST_DEVICE, dtype=torch.int32)]
    )[: len(lengths)]
    initial = (
        torch.arange(len(lengths), device=_TEST_DEVICE) % 2 == 0 if varlen else None
    )
    if _USE_NATIVE_REFERENCE:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    else:
        causal_conv1d_fn = _torch_causal_conv1d_fn

    valid_rows = [
        index
        for req, (begin, end) in enumerate(zip(cu, cu[1:]))
        if int(slots[req]) > 0
        for index in range(begin, end)
    ]
    query_start = torch.tensor(cu, device=_TEST_DEVICE, dtype=torch.int32)
    native_input = x.clone()
    expected_output = causal_conv1d_fn(
        native_input.T,
        weight,
        bias,
        expected_state,
        query_start,
        cache_indices=slots,
        has_initial_state=(
            initial
            if initial is not None
            else torch.ones(len(lengths), device=_TEST_DEVICE, dtype=torch.bool)
        ),
        activation=activation,
    ).T
    tensor = lambda values: torch.tensor(values, device=_TEST_DEVICE, dtype=torch.int32)
    if varlen:
        chunks, seq = [0], []
        for req, (begin, end) in enumerate(zip(cu, cu[1:])):
            for start in range(begin, end, 256):
                chunks.append(min(start + 256, end))
                seq.append(req)
        extra = dict(
            initial=initial, chunks=tensor(chunks), seq_ids=tensor(seq), chunk_size=256
        )
    else:
        extra = dict(chunk_size=params["seqlen"])
    before = x.clone()
    actual = convolution(
        x, weight, bias, state, tensor(cu), slots, activation=activation, **extra
    )
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
    torch.testing.assert_close(x, before, rtol=0, atol=0)
    rtol, atol = (3e-4, 1e-3) if dtype == torch.float32 else (1e-2, 5e-2)
    torch.testing.assert_close(
        actual[valid_rows], expected_output[valid_rows], rtol=rtol, atol=atol
    )


def check_extended(data, native_mixer):
    before = workload.snapshot(data)
    check_native(data, native_mixer)
    assert_untouched(data, before)


def _speculative_mixed_cases():
    # Cover all cache precisions in both modes. Sweep the full set of
    # speculation lengths in FP32 and use the extremes for matched caches.
    middle = [("SD", "none", 3), ("DS", "align", 3)]
    extremes = [("DS", "none", 1), ("SD", "align", 7)]
    for dtype in TEST_DTYPES:
        cache_dtypes = dict.fromkeys((dtype, torch.float32))
        for state, conv in product(cache_dtypes, repeat=2):
            if cfg.QUICK_MODE:
                profiles = [("SD", "none", 3), ("SD", "align", 3)]
            elif dtype == torch.float32:
                profiles = middle + extremes
            elif state == conv == dtype:
                profiles = extremes
            else:
                profiles = middle
            for layout, mode, spec in profiles:
                yield dtype, state, conv, layout, mode, spec


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize(
    "dtype,state_dtype,conv_dtype,layout,cache_mode,num_spec",
    list(_speculative_mixed_cases()),
)
def test_mamba_mixer2_speculative_mixed(
    cache_mode, num_spec, dtype, state_dtype, conv_dtype, layout, native_mixer
):
    k = num_spec + 1
    data = _build_inputs(
        4,
        [35, 2],
        num_spec=num_spec,
        decode_lengths=[k, 1, k - 1, 0],
        accepted_tokens=[1, k, max(1, k - 1), 1],
        cache_mode=cache_mode,
        mamba_block_size=64,
        chunk_size=8,
        dtype=dtype,
        state_dtype=state_dtype,
        conv_dtype=conv_dtype,
        conv_layout=layout,
        heads=4,
        head_dim=17,
        state_size=23,
        groups=2,
        width=3 if num_spec == 1 else 4,
        padding=2,
        strided=True,
        computed_tokens=[63, 63, 63, 63, 68, 0],
    )
    data["metadata"].state_indices_tensor_d[-1].zero_()
    data["metadata"].has_initial_states_p[1] = False
    check_extended(data, native_mixer)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("cache_mode", ["none", "align"])
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("layout", TEST_LAYOUTS)
def test_mamba_mixer2_speculative_acceptance_rounds(
    cache_mode, dtype, layout, native_mixer
):
    previous = None
    computed = [128] * 4
    rounds = [
        ([4, 1, 3, 0], [1, 4, 2, 1]),
        ([1, 4, 2, 0], [4, 1, 2, 1]),
        ([3, 2, 4, 0], [1, 3, 2, 1]),
        ([4, 4, 1, 0], [2, 2, 4, 1]),
    ]
    for step, (lengths, accepted) in enumerate(rounds):
        if step:
            computed = [n + a for n, a in zip(computed, accepted)]
        data = _build_inputs(
            4,
            num_spec=3,
            decode_lengths=lengths,
            accepted_tokens=accepted,
            cache_mode=cache_mode,
            mamba_block_size=64,
            computed_tokens=computed,
            dtype=dtype,
            state_dtype=dtype,
            conv_layout=layout,
            heads=4,
            head_dim=17,
            state_size=23,
            groups=2,
            seed=40 + step,
        )
        if previous is not None:
            for key in (
                "conv_weight",
                "conv_bias",
                "A",
                "D",
                "dt_bias",
                "conv_state",
                "ssm_state",
            ):
                data[key] = previous[key]
            data["metadata"].state_indices_tensor_d = previous[
                "metadata"
            ].state_indices_tensor_d
        data["metadata"].state_indices_tensor_d[-1].zero_()
        check_extended(data, native_mixer)
        previous = data


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("mode,num_spec", [("none", 3), ("align", 0), ("align", 3)])
def test_mamba_mixer2_extended_cuda_graph(mode, num_spec, native_mixer):
    data = _build_inputs(
        3,
        [33, 65],
        cache_mode=mode,
        mamba_block_size=32,
        chunk_size=8,
        num_spec=num_spec,
        decode_lengths=[num_spec + 1, 1, max(1, num_spec)],
        paged_cache=True,
    )
    before = workload.snapshot(data)
    expected = native_expected(data)
    mamba_mixer2_forward(**data)
    workload.restore(data, before)
    _device_fn.synchronize()
    graph = _new_graph()
    with _device_fn.graph(graph):
        mamba_mixer2_forward(**data)
    for step in range(2):
        workload.restore(data, before)
        if step and num_spec:
            data["metadata"].num_accepted_tokens.copy_(
                torch.tensor([4, 3, 1], device=_TEST_DEVICE, dtype=torch.int32)
            )
            expected = native_expected(data)
        graph.replay()
        _device_fn.synchronize()
        assert_result(data, expected, torch.float32)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("layout", TEST_LAYOUTS)
@pytest.mark.parametrize("num_spec,mode", [(0, "align"), (3, "align"), (3, "none")])
def test_mamba_mixer2_single_token_with_wide_block_table(
    dtype, layout, num_spec, mode, native_mixer
):
    """Compare wide-block-table decode directly against the full native mixer."""
    data = _build_inputs(
        3,
        cache_mode=mode,
        mamba_block_size=64,
        num_spec=num_spec,
        dtype=dtype,
        state_dtype=dtype,
        conv_layout=layout,
        computed_tokens=[64, 65, 127],
        heads=4,
        head_dim=17,
        state_size=23,
    )
    meta = data["metadata"]
    meta.num_accepted_tokens = None
    check_native(data, native_mixer)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize(
    "size,dtype", [(1, torch.float32), (1, torch.bfloat16), (256, torch.float32)]
)
@pytest.mark.parametrize("mode", ["none", "align"])
def test_mamba_mixer2_extended_dimension_limits(size, dtype, mode, native_mixer):
    data = _build_inputs(
        2,
        [17],
        heads=4,
        head_dim=size,
        state_size=size,
        groups=1,
        dtype=dtype,
        state_dtype=dtype,
        num_spec=3,
        decode_lengths=[4, 1],
        accepted_tokens=[4, 1],
        chunk_size=8,
        cache_mode=mode,
        mamba_block_size=32,
        initial=True,
    )
    check_extended(data, native_mixer)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("mode", ["none", "align"])
def test_mamba_mixer2_empty_speculative_batch(mode):
    data = _build_inputs(
        3,
        num_spec=3,
        decode_lengths=[0, 0, 0],
        cache_mode=mode,
        mamba_block_size=32,
        padding=2,
    )
    # Inactive requests are excluded from the native scheduler metadata.
    expected = native_expected(data)
    before = workload.snapshot(data)
    mamba_mixer2_forward(**data)
    assert_result(data, expected, torch.float32)
    for name, value in before.items():
        torch.testing.assert_close(data[name], value, rtol=0, atol=0)


def _shared_paged_cases():
    # Cross both cache modes with each precision pair. Use speculative
    # decode for mixed precision and ordinary decode for matching caches.
    for dtype in TEST_DTYPES:
        for state in dict.fromkeys((dtype, torch.float32)):
            if cfg.QUICK_MODE:
                profiles = [("SD", 0, "none"), ("SD", 3, "align")]
            elif dtype == state:
                profiles = [("DS", 0, "none"), ("SD", 0, "align")]
            else:
                profiles = [("SD", 3, "none"), ("DS", 3, "align")]
            for layout, spec, mode in profiles:
                yield dtype, state, layout, spec, mode


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize(
    "dtype,state_dtype,layout,num_spec,mode", list(_shared_paged_cases())
)
def test_mamba_mixer2_shared_paged_cache(
    dtype, state_dtype, layout, num_spec, mode, native_mixer
):
    data = _build_inputs(
        2,
        [33, 65],
        cache_mode=mode,
        mamba_block_size=32,
        chunk_size=8,
        num_spec=num_spec,
        decode_lengths=[num_spec + 1, 1],
        dtype=dtype,
        state_dtype=state_dtype,
        conv_layout=layout,
        heads=4,
        head_dim=17,
        state_size=23,
        groups=2,
        paged_cache=True,
    )
    raw = data["metadata"]._cache_storage
    page, conv_bytes, offset, state_bytes = data["metadata"]._page_layout
    before = raw.view(-1, page).clone()
    assert (
        data["conv_state"].untyped_storage().data_ptr()
        == data["ssm_state"].untyped_storage().data_ptr()
    )
    check_extended(data, native_mixer)
    after = raw.view(-1, page)
    for start, end in ((conv_bytes, offset), (offset + state_bytes, page)):
        torch.testing.assert_close(
            after[:, start:end], before[:, start:end], rtol=0, atol=0
        )


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("chunk", [8, 256])
@pytest.mark.parametrize(
    "dtype,initial,mode",
    [
        (torch.float32, False, "none"),
        (torch.float32 if cfg.QUICK_MODE else torch.float16, True, "align"),
    ],
)
def test_mamba_mixer2_large_state_native(dtype, chunk, initial, mode):
    # Covers the single-dot large-state path, including ragged state dimensions,
    # multiple chunks, different cache precisions and shared padded pages.
    conv_dtype, state_dtype = {
        torch.float16: (torch.bfloat16, torch.float32),
        torch.float32: (torch.bfloat16, torch.bfloat16),
    }[dtype]
    data = _build_inputs(
        0,
        [chunk + 1, 2 * chunk + 5],
        heads=4,
        head_dim=17,
        state_size=129,
        groups=2,
        dtype=dtype,
        conv_dtype=conv_dtype,
        state_dtype=state_dtype,
        num_spec=3,
        chunk_size=chunk,
        initial=initial,
        cache_mode=mode,
        mamba_block_size=max(8, 2 * chunk),
        paged_cache=True,
        conv_layout="SD",
    )
    expected = native_expected(data)
    before = workload.snapshot(data)
    mamba_mixer2_forward(**data)
    assert_result(data, expected, dtype)
    torch.testing.assert_close(data["conv_state"], expected[1], rtol=0, atol=0)
    torch.testing.assert_close(
        data["projected_states"], before["projected_states"], rtol=0, atol=0
    )


# A 512-token chunk still exercises the tiled scan. Larger chunks cause
# expensive cold compilation in the native vLLM cumsum autotuner on PPU.
# Keep the same shapes on all backends.
LARGE_PREFILL_SHAPES = [
    (17, 23, 1),
    (17, 23, 2),
    (17, 23, 4),
    (257, 23, 8),
    (512, 23, 32),
    (1024, 23, 8),
    (17, 257, 8),
    (17, 512, 32),
    (17, 1024, 8),
    (257, 513, 8),
    (17, 23, 512),
]
if cfg.QUICK_MODE:
    LARGE_PREFILL_SHAPES = [(17, 23, 1)]


def _large_prefill_dtypes(shape):
    # Native BF16 prefill is unsafe above state size 128.
    _, state_size, _ = shape
    return [
        dtype
        for dtype in (torch.float32, torch.float16, torch.bfloat16)
        if dtype in TEST_DTYPES and (dtype != torch.bfloat16 or state_size <= 128)
    ]


def _large_prefill_cases():
    cases = []
    for index, shape in enumerate(LARGE_PREFILL_SHAPES):
        dtypes = _large_prefill_dtypes(shape)
        if dtypes:
            initial = bool(index % 2)
            cases.extend(
                [
                    (*shape, dtypes[0], initial, "none"),
                    (*shape, dtypes[-1], not initial, "align"),
                ]
            )
    return cases


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("p,n,chunk,dtype,initial,mode", _large_prefill_cases())
def test_mamba_mixer2_large_parameter_prefill(p, n, chunk, dtype, initial, mode):
    # Exercise full and partial chunks, zero-length rows, a misaligned APC
    # prefix, mixed decode/prefill, and real shared padded state pages.
    # Compare against native output and cache writes, including cache tails.
    data = _build_inputs(
        3,
        [chunk + 1, 0, 2 * chunk + 3],
        heads=2,
        groups=1,
        head_dim=p,
        state_size=n,
        chunk_size=chunk,
        dtype=dtype,
        state_dtype=dtype if initial else torch.float32,
        conv_dtype=torch.float32 if initial else dtype,
        initial=initial,
        cache_mode=mode,
        mamba_block_size=max(8, 2 * chunk),
        num_spec=3,
        decode_lengths=[4, 0, 1],
        accepted_tokens=[4, 1, 2],
        conv_layout="SD" if initial else "DS",
        paged_cache=True,
        strided=True,
        padding=2,
    )
    expected = native_expected(data)
    before = workload.snapshot(data)
    raw = data["metadata"]._cache_storage
    page, conv_bytes, offset, state_bytes = data["metadata"]._page_layout
    raw_before = raw.view(-1, page).clone()
    mamba_mixer2_forward(**data)
    assert_result(data, expected, dtype)
    torch.testing.assert_close(data["conv_state"], expected[1], rtol=0, atol=0)
    assert_untouched(data, before)
    torch.testing.assert_close(
        data["output"][-2:], before["output"][-2:], rtol=0, atol=0
    )
    for start, end in ((conv_bytes, offset), (offset + state_bytes, page)):
        torch.testing.assert_close(
            raw.view(-1, page)[:, start:end], raw_before[:, start:end], rtol=0, atol=0
        )


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize(
    "p,n,dtype,route,layout",
    (
        [
            (257, 257, torch.bfloat16, "decode", "SD"),
            (257, 257, torch.bfloat16, "align_spec", "SD"),
        ]
        if cfg.QUICK_MODE
        else [
            (512, 32, torch.float32, "decode", "DS"),
            (512, 32, torch.bfloat16, "align_spec", "SD"),
            (32, 512, torch.float16, "spec", "DS"),
            (32, 512, torch.float32, "align", "SD"),
            (257, 513, torch.bfloat16, "align", "DS"),
            (257, 513, torch.float16, "spec", "SD"),
            (1024, 1024, torch.float32, "align_spec", "DS"),
            (1024, 1024, torch.bfloat16, "decode", "SD"),
        ]
    ),
)
def test_mamba_mixer2_large_parameter_decode(p, n, dtype, route, layout, native_mixer):
    spec = "spec" in route
    data = _build_inputs(
        3,
        heads=2,
        groups=1,
        head_dim=p,
        state_size=n,
        dtype=dtype,
        state_dtype=dtype,
        conv_layout=layout,
        num_spec=7 if spec else 0,
        decode_lengths=[8, 1, 4] if spec else [1, 1, 1],
        accepted_tokens=[8, 1, 4] if spec else None,
        cache_mode="align" if "align" in route else "none",
        mamba_block_size=64,
        paged_cache=True,
        padding=2,
        strided=True,
    )
    check_extended(data, native_mixer)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16] if cfg.QUICK_MODE else [torch.float32, torch.bfloat16]
)
def test_mamba_mixer2_large_decode_null_slots(dtype):
    data = _build_inputs(
        3, head_dim=257, state_size=513, heads=2, groups=1, dtype=dtype, padding=2
    )
    data["metadata"].state_indices_tensor_d[0] = 0
    data["metadata"].state_indices_tensor_d[1] = 0
    expected = native_expected(data)
    before = workload.snapshot(data)
    mamba_mixer2_forward(**data)
    assert_result(data, expected, dtype)
    assert_untouched(data, before)
    torch.testing.assert_close(data["output"][:2], before["output"][:2], rtol=0, atol=0)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize(
    "p,n,chunk,dtype",
    # Both states exceed the safe BF16 limit, including in quick mode.
    (
        [(17, 257, 512, torch.float16)]
        if cfg.QUICK_MODE
        else [
            (*shape, dtype)
            for shape in [(257, 513, 8), (17, 257, 512)]
            for dtype in _large_prefill_dtypes(shape)
        ]
    ),
)
def test_mamba_mixer2_large_prefill_partition(p, n, chunk, dtype):
    rounds = [(chunk - 3, 0), (9, chunk + 5), (chunk + 1, 3)]
    lengths = [sum(parts) for parts in zip(*rounds)]
    parameters = dict(
        heads=2,
        groups=1,
        head_dim=p,
        state_size=n,
        chunk_size=chunk,
        dtype=dtype,
        state_dtype=torch.float32,
        initial=False,
        paged_cache=True,
    )
    full = _build_inputs(0, lengths, **parameters)
    expected = native_expected(full)
    before = workload.snapshot(full)
    mamba_mixer2_forward(**full)
    assert_result(full, expected, dtype)
    final = tuple(full[k].clone() for k in ("output", "conv_state", "ssm_state"))
    workload.restore(full, before)
    boundaries = list(accumulate([0, *lengths]))
    taken = [0] * len(lengths)
    outputs = [[] for _ in lengths]
    for step, parts in enumerate(rounds):
        part = _build_inputs(0, parts, **dict(parameters, initial=step > 0))
        # A request with no tokens in earlier rounds still has no initial state.
        has_initial = [used > 0 for used in taken]
        part["metadata"].has_initial_states_p.copy_(
            torch.tensor(has_initial, device=_TEST_DEVICE, dtype=torch.bool)
        )
        part["metadata"].prep_initial_states = any(has_initial)
        for name in (
            "conv_weight",
            "conv_bias",
            "A",
            "D",
            "dt_bias",
            "conv_state",
            "ssm_state",
        ):
            part[name] = full[name]
        part["metadata"].state_indices_tensor_p = full[
            "metadata"
        ].state_indices_tensor_p
        part["projected_states"].copy_(
            torch.cat(
                [
                    full["projected_states"][begin + used : begin + used + count]
                    for begin, used, count in zip(boundaries, taken, parts)
                ]
            )
        )
        mamba_mixer2_forward(**part)
        for i, output in enumerate(part["output"].split(parts)):
            outputs[i].append(output.clone())
            taken[i] += parts[i]
    full["output"] = torch.cat([torch.cat(sequence) for sequence in outputs])
    assert_result(full, final, dtype)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize(
    "case", workload.large_parameter_cases(), ids=lambda case: case.name
)
def test_mamba_mixer2_large_parameter_native(case, native_mixer):
    data = _build_inputs(case.nd, case.lengths, dtype=case.dtype, **case.parameters)
    check_extended(data, native_mixer)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize("num_spec", [0, 3])
def test_mamba_mixer2_decode_many_state_tiles(num_spec):
    # More than 32 partial sums exercises the bounded second-stage reduction.
    data = _build_inputs(
        2,
        heads=1,
        groups=1,
        head_dim=3,
        state_size=8193,
        num_spec=num_spec,
        decode_lengths=[num_spec + 1, 1],
        padding=1,
        paged_cache=True,
    )
    expected = native_expected(data)
    before = workload.snapshot(data)
    mamba_mixer2_forward(**data)
    assert_result(data, expected, torch.float32)
    assert_untouched(data, before)


@pytest.mark.mamba_mixer2
def test_mamba_mixer2_large_decode_cuda_graph():
    data = _build_inputs(
        2,
        [],
        heads=2,
        groups=1,
        head_dim=17,
        state_size=513,
        chunk_size=512,
        num_spec=0,
        decode_lengths=[1, 1],
        dtype=torch.bfloat16,
        state_dtype=torch.float32,
        cache_mode="none",
        mamba_block_size=1024,
        paged_cache=True,
    )
    before = workload.snapshot(data)
    mamba_mixer2_forward(**data)
    workload.restore(data, before)
    _device_fn.synchronize()
    graph = _new_graph()
    with _device_fn.graph(graph):
        mamba_mixer2_forward(**data)
    for _ in range(2):
        workload.restore(data, before)
        expected = native_expected(data)
        graph.replay()
        _device_fn.synchronize()
        assert_result(data, expected, torch.bfloat16)
        assert_untouched(data, before)


@pytest.mark.mamba_mixer2
def test_mamba_mixer2_frozen_workloads_without_checkout(monkeypatch):
    monkeypatch.setenv("MAMBA2_VLLM_SOURCE", "/nonexistent/vllm-checkout")
    workload._fixture.cache_clear()
    workload.perf_cases.cache_clear()
    workload._collection_cases.cache_clear()
    cases = (*workload.perf_cases(), *workload.large_parameter_cases())
    assert len(cases) == 170
    assert len({case.name for case in cases}) == 170
    all_cases = (*cases, *workload.modern_cases())
    assert len(all_cases) == len(workload.grid()) == 172
    assert {binding["case"] for binding in workload.grid()} == {
        case.name for case in all_cases
    }
    for filename, function in [
        ("test_mamba_ssm_ssd.py", "test_mamba_chunk_scan_cont_batch"),
        ("test_causal_conv1d.py", "test_causal_conv1d_varlen"),
    ]:
        axes, _, _ = workload._test_parameters(filename, function)
        assert axes
    provenance = workload.provenance()
    try:
        installed_version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        installed_version = None
    # Vendor images may install vLLM even when the oracle does not use it.
    assert provenance["vllm_version"] == installed_version
    assert provenance["shape_source_vllm_version"] == "0.24.0"
    assert "installed vLLM" in provenance["baseline"]
    workload._load_native.cache_clear()
    native = _reference_op()
    assert native is not None, workload.NATIVE_UNAVAILABLE_REASON
    if _USE_NATIVE_REFERENCE:
        assert native.native_api == (
            "vllm.model_executor.layers.mamba.mamba_mixer2.mamba_mixer2"
        )
    else:
        assert native.native_api == "PyTorch conv+SSM reference"
    data = _build_inputs(1, [17])
    expected = native_expected(data)
    mamba_mixer2_forward(**data)
    assert_result(data, expected, torch.float32)


@pytest.mark.mamba_mixer2
def test_mamba_mixer2_native_reference_keeps_candidate_empty_rows():
    # Preserve empty candidate rows while filtering the native scheduler rows.
    for chunk in (1, 2, 8):
        data = _build_inputs(
            2,
            [0, 17],
            num_spec=3,
            decode_lengths=[0, 1],
            cache_mode="align",
            checkpoint_offsets=[0, 5],
            mamba_block_size=16,
            chunk_size=chunk,
            initial=True,
            paged_cache=True,
        )
        meta = data["metadata"]
        before = workload.snapshot(data)
        reference = workload.native_reference_inputs(data)
        assert (meta.num_decodes, meta.num_prefills) == (2, 2)
        assert (
            reference["metadata"].num_decodes,
            reference["metadata"].num_prefills,
        ) == (
            1,
            1,
        )
        assert reference["projected_states"] is data["projected_states"]
        for name, value in before.items():
            torch.testing.assert_close(data[name], value, rtol=0, atol=0)
        expected = native_expected(data)
        mamba_mixer2_forward(**data)
        assert_result(data, expected, torch.float32)
        for table in (meta.state_indices_tensor_d, meta.state_indices_tensor_p):
            empty_slots = table[0].flatten().long()
            for name in ("conv_state", "ssm_state"):
                torch.testing.assert_close(
                    data[name][empty_slots], before[name][empty_slots], rtol=0, atol=0
                )


def _software_rounding_reference(values, seed, base, rounds):
    """Independent NumPy Philox + FlashInfer software conversion oracle."""
    import numpy as np

    offsets = np.arange(values.numel(), dtype=np.uint64) + np.uint64(base)
    mask = np.uint64(0xFFFFFFFF)
    c0, c1 = offsets & mask, offsets >> np.uint64(32)
    c2, c3 = np.zeros_like(c0), np.zeros_like(c0)
    k0, k1 = seed & 0xFFFFFFFF, seed >> 32
    for _ in range(rounds):
        a, b = c0 * np.uint64(0xD2511F53), c2 * np.uint64(0xCD9E8D57)
        c0, c1, c2, c3 = (
            (b >> np.uint64(32)) ^ c1 ^ k0,
            b & mask,
            (a >> np.uint64(32)) ^ c3 ^ k1,
            a & mask,
        )
        k0, k1 = (k0 + 0x9E3779B9) & 0xFFFFFFFF, (k1 + 0xBB67AE85) & 0xFFFFFFFF
    bits = values.cpu().numpy().view(np.uint32).astype(np.uint64)
    magnitude = ((bits & 0x7FFFFFFF) + (c0 & 0x1FFF)) & mask
    exponent, mantissa = (magnitude >> np.uint64(23)) & 255, magnitude & 0x7FFFFF
    converted = np.where(
        exponent == 255,
        np.where(mantissa != 0, 0x7E00, 0x7C00),
        np.where(
            exponent > 142,
            0x7C00,
            np.where(
                exponent < 113,
                0,
                ((exponent - 112) << np.uint64(10)) | (mantissa >> np.uint64(13)),
            ),
        ),
    )
    converted = (
        converted.astype(np.uint64) | ((bits >> np.uint64(16)) & 0x8000)
    ).astype(np.uint16)
    return torch.from_numpy(converted.view(np.float16)).to(values.device)


# Test-only reference implementation; never imported by production.


def _torch_reference_clone(value, device):
    """Copy a fixture while preserving views, page padding and storage aliases."""
    tensors, objects = {}, {}

    def clone(item):
        if id(item) in objects:
            return objects[id(item)]
        if isinstance(item, torch.Tensor):
            storage = item.untyped_storage()
            key = (item.device, storage.data_ptr())
            if key not in tensors:
                raw = torch.empty(0, dtype=torch.uint8, device=item.device).set_(
                    storage, 0, (storage.nbytes(),), (1,)
                )
                tensors[key] = raw.to(device=device).clone()
            result = (
                tensors[key]
                .view(item.dtype)
                .as_strided(item.shape, item.stride(), item.storage_offset())
            )
        elif isinstance(item, dict):
            result = {}
            objects[id(item)] = result
            result.update((key, clone(child)) for key, child in item.items())
        elif isinstance(item, (list, tuple)):
            result = type(item)(clone(child) for child in item)
        elif hasattr(item, "__dict__"):
            result = copy.copy(item)
            objects[id(item)] = result
            for key, child in vars(item).items():
                setattr(result, key, clone(child))
        else:
            return item
        objects[id(item)] = result
        return result

    return clone(value)


def _torch_reference_inputs(nd=1, lengths=(), *, device="cpu", **parameters):
    """Use frozen fixtures without FlashInfer's optional scratch allocator.

    The FlashInfer *state protocol* is ordinary tensors and can be tested on
    MUSA/CPU. Its native CUDA workspace is not an input to our tensor API.
    """
    parameters = copy.deepcopy(parameters)
    paged = parameters.pop("paged_cache", False)
    flashinfer_ring = (
        parameters.get("replay_backend") == "flashinfer"
        and parameters.get("replay_window") is not None
    )
    window = parameters.pop("replay_window") if flashinfer_ring else None
    if flashinfer_ring:
        parameters.pop("replay_backend")
    data = workload.build(nd, lengths, device=device, **parameters)
    if flashinfer_ring:
        state, meta = data["ssm_state"], data["metadata"]
        pool, heads, head_dim, state_size = state.shape
        groups = (data["conv_weight"].shape[0] - heads * head_dim) // (2 * state_size)
        length = window + 1 + data["num_spec"]
        dtype = data["projected_states"].dtype
        data["replay"] = dict(
            backend="flashinfer",
            window=window,
            num_spec=data["num_spec"],
            x_cache=torch.randn(
                pool, heads, length, head_dim, device=device, dtype=dtype
            ),
            dt_cache=torch.rand(pool, heads, length, device=device) * 0.1,
            B_cache=torch.randn(
                pool, groups, length, state_size, device=device, dtype=dtype
            ),
            **{
                name: torch.zeros(pool, device=device, dtype=torch.int32)
                for name in ("ring_start", "prev_num_accepted", "prev_query_len")
            },
        )
        meta.state_indices_tensor_d = meta.state_indices_tensor_d[:, :1].contiguous()
        meta.replayssm_state_indices_d = meta.state_indices_tensor_d[:, 0]
    if paged:
        workload.make_paged_cache(data)
    return data


def _torch_reference_convolution(data, suffix):
    """Depthwise causal convolution plus the native history-write contract."""
    meta, cache = data["metadata"], data["conv_state"]
    heads, head_dim = data["ssm_state"].shape[1:3]
    dim, width = data["conv_weight"].shape
    offset = meta.num_decode_tokens if suffix == "p" else 0
    count = meta.num_prefill_tokens if suffix == "p" else meta.num_decode_tokens
    raw = data["projected_states"][
        offset : offset + count, heads * head_dim : heads * head_dim + dim
    ]
    result = raw.clone()
    cu = getattr(meta, "query_start_loc_" + suffix).tolist()
    slots = getattr(meta, "state_indices_tensor_" + suffix)
    slots = slots[:, None] if slots.ndim == 1 else slots
    for req, (begin, end) in enumerate(zip(cu, cu[1:])):
        slot = int(slots[req, 0])
        if slot <= 0 or begin == end:
            continue
        old = cache[slot].clone()
        initial = getattr(meta, "has_initial_states_p", None)
        use_initial = suffix == "d" or initial is None or bool(initial[req])
        accepted = getattr(meta, "num_accepted_tokens", None)
        shift = int(accepted[req]) - 1 if suffix == "d" and accepted is not None else 0
        history = old[:, shift : shift + width - 1].T
        if not use_initial:
            history = torch.zeros_like(history)
        inputs = raw[begin:end].to(cache.dtype)
        sequence = torch.cat((history, inputs), dim=0)
        acc = torch.zeros((end - begin, dim), device=raw.device, dtype=torch.float32)
        for k in range(width):
            acc += (
                sequence[k : k + end - begin].float()
                * data["conv_weight"][:, k].float()
            )
        if data["conv_bias"] is not None:
            acc += data["conv_bias"].float()
        if data["activation"] in (True, "silu", "swish"):
            acc = torch.nn.functional.silu(acc)
        result[begin:end] = acc.to(cache.dtype).to(raw.dtype)
        if suffix == "p":
            cache[slot, :, : width - 1].copy_(sequence[-(width - 1) :].T)
        elif accepted is not None:
            # Retain the previous accepted history and all candidate inputs;
            # unused tail entries are deliberately left untouched.
            updated = torch.cat((old[:, shift + 1 : shift + width - 1].T, inputs))
            cache[slot, :, : updated.shape[0]].copy_(updated.T)
        else:
            # A wide non-speculative block table reduces effective history.
            bound = 1 if not data["num_spec"] else slots.shape[1]
            keep = max(0, width - 1 - bound + end - begin)
            for j in range(keep):
                source = j - (width - 1 - bound)
                value = old[:, j + end - begin] if source < 0 else inputs[source]
                cache[slot, :, j].copy_(value)
    return result


def _torch_reference_step(data, row, xbc, current):
    """FP32 selective SSM recurrence; return pre-cache-rounding readout."""
    heads, head_dim, state_size = current.shape
    groups = (xbc.numel() - heads * head_dim) // (2 * state_size)
    group = torch.arange(heads, device=xbc.device) // (heads // groups)
    x = xbc[: heads * head_dim].float().view(heads, head_dim)
    b = (
        xbc[heads * head_dim : heads * head_dim + groups * state_size]
        .float()
        .view(groups, state_size)
    )
    c = xbc[heads * head_dim + groups * state_size :].float().view(groups, state_size)
    delta = torch.nn.functional.softplus(
        data["projected_states"][row, -heads:].float() + data["dt_bias"].float()
    )
    current = (
        current * torch.exp(delta * data["A"].float())[:, None, None]
        + x[:, :, None] * (delta[:, None] * b[group])[:, None, :]
    )
    out = (current * c[group, None, :]).sum(-1) + x * data["D"].float()[:, None]
    return current, out.flatten(), (x, b, c, delta, group)


def _torch_reference_store(data, slot, current):
    state = data["ssm_state"]
    options = data.get("rounding")
    if options is None:
        options = data.get("replay") or {}
    if options.get("enable_stochastic_rounding"):
        if state.dtype != torch.float16:
            raise ValueError("stochastic rounding requires FP16 cache")
        seed = options.get("rand_seed")
        if seed is None:
            raise ValueError("the independent oracle requires an explicit rand_seed")
        current = _software_rounding_reference(
            current.reshape(-1),
            int(seed.item()),
            slot * state.stride(0),
            options.get("stochastic_rounding_philox_rounds", 0) or 10,
        ).reshape_as(current)
    state[slot].copy_(current)


def _torch_reference_replay(data, req, begin, end, xbc):
    replay, meta, state = data["replay"], data["metadata"], data["ssm_state"]
    fi = replay["backend"] == "flashinfer"
    slots = meta.replayssm_state_indices_d if fi else meta.state_indices_tensor_d[:, 0]
    slot = int(slots[req])
    if slot <= 0:
        return
    ring = replay["x_cache"].shape[2]
    start = int(replay["ring_start"][slot]) if fi else 0
    pos = int(replay["prev_num_accepted"][slot]) if fi else int(meta.write_pos_d[req])
    if fi and data["num_spec"] and replay.get("commits_trackers", True):
        previous = int(replay["prev_query_len"][slot])
        committed = previous > 0 and pos + previous > replay["window"]
        if committed:
            start = (start + pos) % ring
        pos = (
            (int(meta.num_accepted_tokens[req]) + (0 if committed else pos))
            if previous
            else 0
        )
        replay["ring_start"][slot] = start
        replay["prev_num_accepted"][slot] = pos
        replay["prev_query_len"][slot] = end - begin
    # Tracker commits also apply to empty rows; tensor/circular histories do not.
    if begin == end:
        if fi and not data["num_spec"] and replay.get("updates_trackers", True):
            flush = pos + 1 > replay["window"]
            replay["ring_start"][slot] = (start + pos) % ring if flush else start
            replay["prev_num_accepted"][slot] = 1 if flush else pos + 1
        return
    flush = pos + end - begin > replay["window"] if fi else bool(meta.is_flush_d[req])
    current = state[slot].float().clone()
    _, _, parts = _torch_reference_step(data, begin, xbc[begin], current)
    _, _, _, _, group = parts
    # Rebuild accepted history from the persistent checkpoint. Flush protocols
    # quantize B*weight in the input dtype before their matrix product.
    include = pos + (0 if fi else 1)
    deltas = [
        replay["dt_cache"][slot, :, (start + j) % ring].float() for j in range(pos)
    ]
    if not fi:
        deltas.append(parts[3])
    if include:
        deltas = torch.stack(deltas, dim=1)
        total = deltas.sum(-1)
        weights = deltas * torch.exp(
            data["A"].float()[:, None] * (total[:, None] - deltas.cumsum(-1))
        )
        current = current * torch.exp(data["A"].float() * total)[:, None, None]
        for j in range(include):
            index = (start + j) % ring
            x = (
                parts[0]
                if not fi and j == pos
                else replay["x_cache"][slot, :, index].float()
            )
            b = (
                parts[1]
                if not fi and j == pos
                else replay["B_cache"][slot, :, index].float()
            )
            scaled = b[group] * weights[:, j, None]
            if flush:
                scaled = scaled.to(xbc.dtype).float()
            current += x[:, :, None] * scaled[:, None, :]
    if flush:
        _torch_reference_store(data, slot, current)
        if fi:
            # Readout uses nearest-rounded checkpoint even when the persistent
            # write uses stochastic rounding (FlashInfer's software protocol).
            current = current.to(state.dtype).float()
    if not fi:
        c = parts[2][group]
        data["output"][begin].copy_(
            (
                (current * c[:, None, :]).sum(-1)
                + parts[0] * data["D"].float()[:, None]
            ).flatten()
        )
        if not flush:
            # Scratch contains B_j dot C for the accepted history and new token.
            scratch = meta.bc_pre_scratch[req]
            for j in range(pos + 1):
                b = parts[1] if j == pos else replay["B_cache"][slot, :, j].float()
                scratch[:, j] = (b * parts[2]).sum(-1)
            replay["x_cache"][slot, :, pos].copy_(parts[0])
            replay["B_cache"][slot, :, pos].copy_(parts[1])
            replay["dt_cache"][slot, :, pos].copy_(parts[3])
        return
    for row in range(begin, end):
        current, out, parts = _torch_reference_step(data, row, xbc[row], current)
        data["output"][row].copy_(out)
        index = (start + pos + row - begin) % ring
        replay["x_cache"][slot, :, index].copy_(parts[0])
        replay["B_cache"][slot, :, index].copy_(parts[1])
        replay["dt_cache"][slot, :, index].copy_(parts[3])
    if not data["num_spec"] and replay.get("updates_trackers", True):
        replay["ring_start"][slot] = (start + pos) % ring if flush else start
        replay["prev_num_accepted"][slot] = 1 if flush else pos + 1


@torch.no_grad()
def torch_mamba_mixer2_reference(data):
    """In-place PyTorch conv+SSM oracle for the vLLM 0.32 tensor protocol.

    This deliberately uses sequential recurrence, independent of SSD/Triton
    kernels. Input/cache casts occur at their semantic boundaries; prefill
    accumulates FP32 state and rounds only persistent checkpoints. The legacy
    0.24 cache-all API and vLLM context/graph integration are not emulated.
    """
    if data.get("cache_mode", "none") not in ("none", "align"):
        raise NotImplementedError(
            "PyTorch oracle supports the vLLM 0.32 none/align protocol"
        )
    meta, state = data["metadata"], data["ssm_state"]
    replay = data.get("replay")
    if replay and replay["backend"] not in ("triton", "flashinfer"):
        raise ValueError("unknown ReplaySSM protocol")
    if replay and replay["backend"] == "triton" and data["num_spec"]:
        raise NotImplementedError("Triton ReplaySSM only supports single-token decode")
    prefill = _torch_reference_convolution(data, "p")
    starts = meta.query_start_loc_p.tolist()
    checkpoint = getattr(meta, "checkpoint_meta", None)
    heads, head_dim = state.shape[1:3]
    for req, (begin, end) in enumerate(zip(starts, starts[1:])):
        slot = int(meta.state_indices_tensor_p[req])
        if slot <= 0 or begin == end:
            continue
        mask = meta.has_initial_states_p
        initial = meta.prep_initial_states and mask is not None and bool(mask[req])
        current = (
            state[slot].float().clone()
            if initial
            else torch.zeros_like(state[slot], dtype=torch.float32)
        )
        for index in range(begin, end):
            row = meta.num_decode_tokens + index
            current, out, _ = _torch_reference_step(data, row, prefill[index], current)
            data["output"][row].copy_(out)
            if checkpoint is not None and index - begin + 1 == int(
                checkpoint.checkpoint_offsets[req]
            ):
                dst = int(checkpoint.state_indices[req])
                state[dst].copy_(current)
                width = data["conv_weight"].shape[1] - 1
                first = row + 1 - width
                dim = data["conv_weight"].shape[0]
                data["conv_state"][dst, :, :width].copy_(
                    data["projected_states"][
                        first : row + 1, heads * head_dim : heads * head_dim + dim
                    ].T
                )
        state[slot].copy_(current)
    if (
        replay
        and replay["backend"] == "flashinfer"
        and replay.get("updates_trackers", True)
    ):
        # The scheduler resets every scheduled positive prefill slot, including
        # zero-token requests; their convolution and SSM values remain intact.
        for slot in meta.state_indices_tensor_p.tolist():
            if slot > 0:
                for name in ("ring_start", "prev_num_accepted", "prev_query_len"):
                    replay[name][slot] = 0
    decode_xbc = _torch_reference_convolution(data, "d")
    starts = meta.query_start_loc_d.tolist()
    for req, (begin, end) in enumerate(zip(starts, starts[1:])):
        if replay:
            _torch_reference_replay(data, req, begin, end, decode_xbc)
            continue
        slots = meta.state_indices_tensor_d[req].reshape(-1)
        accepted = getattr(meta, "num_accepted_tokens", None)
        source = int(accepted[req]) - 1 if accepted is not None else 0
        slot = int(slots[source])
        if slot <= 0 or begin == end:
            continue
        current = state[slot].float().clone()
        for row in range(begin, end):
            current, out, _ = _torch_reference_step(data, row, decode_xbc[row], current)
            data["output"][row].copy_(out)
            if accepted is not None:
                dst = int(slots[row - begin])
                if dst > 0:
                    _torch_reference_store(data, dst, current)
        if accepted is None:
            _torch_reference_store(data, int(slots[0]), current)


def _torch_reference_expected(data):
    reference = _torch_reference_clone(
        data, "cpu" if cfg.TO_CPU else data["output"].device
    )
    options = reference.get("rounding") or reference.get("replay") or {}
    if options.get("enable_stochastic_rounding") and options.get("rand_seed") is None:
        # Only the oracle gets a fixed independent stream. The candidate still
        # exercises the original case's default device RNG, including capture.
        options["rand_seed"] = torch.tensor(
            [817], device=reference["output"].device, dtype=torch.int64
        )
    torch_mamba_mixer2_reference(reference)
    expected = workload.snapshot(reference)
    if hasattr(reference["metadata"], "_cache_storage"):
        expected["page_storage"] = reference["metadata"]._cache_storage.clone()
    return expected


def _assert_torch_reference_result(data, expected):
    actual = workload.snapshot(data)
    rtol, atol = {
        torch.float32: (8e-3, 3e-3),
        torch.float16: (1e-2, 1e-2),
        torch.bfloat16: (5e-2, 5e-2),
    }[data["output"].dtype]
    for name, value in actual.items():
        exact = (
            name in ("projected_states", "conv_state") or not value.is_floating_point()
        )
        torch.testing.assert_close(
            value.cpu(),
            expected[name].cpu(),
            rtol=0 if exact else rtol,
            atol=0 if exact else atol,
            equal_nan=True,
            msg=lambda message: f"{name}: {message}",
        )
    # Tolerances apply only to computed values. Unscheduled cache slots and
    # output padding must remain bit-for-bit unchanged, even for FP16/BF16.
    written = workload.written_state_slots(data)
    checkpoint = getattr(data["metadata"], "checkpoint_meta", None)
    if checkpoint is not None:
        written.update(
            int(slot)
            for offset, slot in zip(
                checkpoint.checkpoint_offsets, checkpoint.state_indices
            )
            if int(offset) > 0 and int(slot) > 0
        )
    unused = [slot for slot in range(data["ssm_state"].shape[0]) if slot not in written]
    torch.testing.assert_close(
        actual["ssm_state"].cpu()[unused],
        expected["ssm_state"].cpu()[unused],
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    for name in ("replay:x_cache", "replay:dt_cache", "replay:B_cache"):
        if name in actual:
            torch.testing.assert_close(
                actual[name].cpu()[unused],
                expected[name].cpu()[unused],
                rtol=0,
                atol=0,
                equal_nan=True,
            )
    meta = data["metadata"]
    valid = meta.num_decode_tokens + meta.num_prefill_tokens
    torch.testing.assert_close(
        actual["output"].cpu()[valid:],
        expected["output"].cpu()[valid:],
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    if "page_storage" in expected:
        meta = data["metadata"]
        page = meta._page_layout[0]
        padding = torch.ones(page, dtype=torch.bool)
        for begin, size in meta._page_regions:
            padding[begin : begin + size] = False
        torch.testing.assert_close(
            meta._cache_storage.cpu().view(-1, page)[:, padding],
            expected["page_storage"].cpu().view(-1, page)[:, padding],
            rtol=0,
            atol=0,
        )


def _build_inputs(*args, **kwargs):
    kwargs.setdefault("device", _TEST_DEVICE)
    if _USE_NATIVE_REFERENCE:
        return workload.build(*args, **kwargs)
    return _torch_reference_inputs(*args, **kwargs)


def _unsupported_reason(binding, dtype):
    return workload.unsupported_reason(
        binding, dtype, require_native=_USE_NATIVE_REFERENCE
    )


def _build_collector_inputs(binding, dtype, device):
    if _USE_NATIVE_REFERENCE:
        return workload.build_inputs(binding, dtype, device)
    case = workload._collection_cases()[binding["case"]]
    reason = _unsupported_reason(binding, dtype)
    if reason:
        raise ValueError(reason)
    data = _build_inputs(
        case.nd, case.lengths, dtype=dtype, device=device, **case.parameters
    )
    return (), dict(data, _prepared_call=_reference_op().prepare(data))


def _new_graph():
    if gems.vendor_name == "ascend":
        return _device_fn.NPUGraph()
    if gems.vendor_name == "enflame":
        return _device_fn.GCUGraph()
    return (
        _device_fn.MUSAGraph()
        if gems.vendor_name == "mthreads"
        else _device_fn.CUDAGraph()
    )


_REFERENCE_CONTEXT = None


@contextmanager
def _override_reference_context(context):
    global _REFERENCE_CONTEXT
    previous = _REFERENCE_CONTEXT
    _REFERENCE_CONTEXT = context
    try:
        yield
    finally:
        _REFERENCE_CONTEXT = previous


def _reference_op():
    return workload.native() if _USE_NATIVE_REFERENCE else _TorchMixerReference()


class _TorchMixerReference:
    """Test reference callable and fixture layer; never impersonates native vLLM."""

    native_api = "PyTorch conv+SSM reference"

    def __call__(self, data=None, **kwargs):
        data = kwargs if data is None else data
        expected = _torch_reference_expected(
            {key: value for key, value in data.items() if key != "_prepared_call"}
        )
        for name, value in expected.items():
            if name == "page_storage":
                continue
            if name.startswith("replay:"):
                target = data["replay"][name.split(":", 1)[1]]
            elif name.startswith("metadata:"):
                target = getattr(data["metadata"], name.split(":", 1)[1])
            else:
                target = data[name]
            target.copy_(value)

    def prepare(self, data):
        h, p, n = data["ssm_state"].shape[1:]
        replay = data.get("replay")
        options = data.get("rounding") or replay or {}
        layer = SimpleNamespace(
            kv_cache=(data["conv_state"], data["ssm_state"])
            + (
                tuple(replay[k] for k in ("x_cache", "dt_cache", "B_cache"))
                if replay
                else ()
            ),
            conv_weights=data["conv_weight"],
            conv1d=SimpleNamespace(bias=data["conv_bias"]),
            A=data["A"],
            D=data["D"],
            dt_bias=data["dt_bias"],
            activation=data["activation"],
            num_spec=data["num_spec"],
            cache_config=SimpleNamespace(
                mamba_cache_mode=data["cache_mode"],
                mamba_block_size=data.get("mamba_block_size"),
            ),
            mamba_config=SimpleNamespace(
                backend=options.get("backend", "triton"),
                enable_stochastic_rounding=options.get(
                    "enable_stochastic_rounding", False
                ),
                stochastic_rounding_philox_rounds=options.get(
                    "stochastic_rounding_philox_rounds", 0
                ),
            ),
            use_replayssm=bool(replay),
            replayssm_buffer_len=replay["window"] if replay else 0,
            num_heads=h,
            head_dim=p,
            ssm_state_size=n,
            tp_size=1,
            get_state_dtype=lambda: (data["conv_state"].dtype, data["ssm_state"].dtype),
        )
        if replay:
            for field, key in (
                ("_replayssm_ring_start", "ring_start"),
                ("_replayssm_prev_num_accepted", "prev_num_accepted"),
                ("_replayssm_prev_query_len", "prev_query_len"),
            ):
                setattr(layer, field, replay.get(key))
            layer._commits_replayssm_trackers = replay.get("commits_trackers", True)
            layer._updates_replayssm_trackers = replay.get("updates_trackers", True)
        context = SimpleNamespace(
            no_compile_layers={"fixture": layer},
            attn_metadata={"fixture": data["metadata"]},
        )

        class PreparedReference:
            def __call__(inner):
                self(data)

        call = PreparedReference()
        call.context, call.layer = context, layer
        return call


def _torch_causal_conv1d_fn(
    x, weight, bias, state, query_start, *, cache_indices, has_initial_state, activation
):
    """Independent depthwise causal convolution for the original unit cases."""
    device = "cpu" if cfg.TO_CPU else x.device
    inputs, w = x.to(device), weight.to(device).float()
    cache = state.to(device).clone()
    result = torch.empty_like(inputs)
    starts = query_start.cpu().tolist()
    width = weight.shape[1]
    for req, (begin, end) in enumerate(zip(starts, starts[1:])):
        slot = int(cache_indices[req])
        if slot <= 0 or begin == end:
            continue
        history = (
            cache[slot]
            if bool(has_initial_state[req])
            else torch.zeros_like(cache[slot])
        )
        sequence = torch.cat((history, inputs[:, begin:end].to(cache.dtype)), dim=1)
        acc = torch.zeros((inputs.shape[0], end - begin), device=device)
        for k in range(width):
            acc += sequence[:, k : k + end - begin].float() * w[:, k, None]
        if bias is not None:
            acc += bias.to(device).float()[:, None]
        if activation in (True, "silu", "swish"):
            acc = torch.nn.functional.silu(acc)
        result[:, begin:end] = acc.to(cache.dtype).to(x.dtype)
        cache[slot].copy_(sequence[:, -(width - 1) :])
    state.copy_(cache)
    return result.to(x.device)


@pytest.fixture(autouse=True)
def _platform_test_adapters(monkeypatch):
    """Supply fixture-only context APIs on platforms without installed vLLM.

    The tensor and context entries still execute the real Triton implementation.
    No shim supplies any expected mathematics; that comes from the oracle above.
    Native tests use the installed vLLM context directly.
    """
    if _USE_NATIVE_REFERENCE:
        yield
        return
    import importlib
    import importlib.machinery
    import types

    modules = [
        "vllm",
        "vllm.forward_context",
        "vllm.compilation",
        "vllm.compilation.breakable_cudagraph",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.mamba",
        "vllm.model_executor.layers.mamba.mamba_utils",
        "vllm.utils",
        "vllm.utils.torch_utils",
    ]
    for name in modules:
        mod = types.ModuleType(name)
        mod.__path__ = []
        mod.__spec__ = importlib.machinery.ModuleSpec(
            name, loader=None, is_package=True
        )
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules["vllm.forward_context"].get_forward_context = lambda: _REFERENCE_CONTEXT
    sys.modules["vllm.forward_context"].override_forward_context = (
        _override_reference_context
    )
    sys.modules["vllm.compilation.breakable_cudagraph"].eager_break_during_capture = (
        lambda fn: fn
    )
    sys.modules[
        "vllm.model_executor.layers.mamba.mamba_utils"
    ].is_conv_state_dim_first = lambda: True
    sys.modules["vllm.utils.torch_utils"]._resolve_layer_name = lambda name: name
    if gems.vendor_name == "enflame":
        module = importlib.import_module(
            "flaggems_vllm.runtime.backend._enflame.ops.mamba_mixer2"
        )
    else:
        module = importlib.import_module("flaggems_vllm.ops.mamba_mixer2")
    module._capture_entry.cache_clear()

    yield
    module._capture_entry.cache_clear()
