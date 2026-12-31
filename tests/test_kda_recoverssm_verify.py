# SPDX-License-Identifier: Apache-2.0
"""KDA RecoverSSM speculative verify: native baseline and Gems parity.

The native vLLM baseline is resolved through the benchmark module and checked
against an independent fp64 torch oracle (allowed in tests only); the
FlagGems-vllm implementation is
then checked against the native outputs on Kimi K3 production shapes and
against the interface contract of the vLLM kernel.
"""

import multiprocessing
import types
from functools import partial
from typing import NamedTuple, Optional

import pytest
import torch
import torch.nn.functional as F

import flaggems_vllm as gems
from benchmark import test_kda_recoverssm_verify as bench_module
from flaggems_vllm.runtime import torch_device_fn


class Case(NamedTuple):
    name: str
    lengths: list  # speculative tokens per request, each <= window
    window: int = 2  # spec_query_len = 1 + num_spec (K3 MTP window: 2..8)
    heads: int = 12  # per-rank KDA heads (K3: 96 global -> 96/24/48/12 at TP1/2/4/8)
    head_dim: int = 128  # KDA: keys = values = head_dim (K3 config: 128)
    lower_bound: Optional[float] = -5.0  # K3 gate_lower_bound; None = softplus path
    null_requests: tuple = ()  # requests without a checkpoint (NULL_BLOCK_ID)


PRODUCTION_CASES = [
    # Kimi K3 production shapes: window = 1 + num_spec (MTP-1 -> 2, spec-3 -> 4,
    # max 8), per-rank heads = 96/TP, decode batch up to 256, head_dim 128,
    # gate_lower_bound -5.0.
    Case("k3_tp8_mtp1_bs32", [2] * 32, window=2, heads=12),
    Case("k3_tp8_mtp1_bs128", [2] * 128, window=2, heads=12),
    Case("k3_tp8_mtp1_bs256", [2] * 256, window=2, heads=12),
    Case("k3_tp8_spec3_bs32", [4] * 32, window=4, heads=12),
    Case("k3_tp8_spec3_bs128", [4] * 128, window=4, heads=12),
    Case("k3_tp8_win8_bs32", [8] * 32, window=8, heads=12),
    Case("k3_tp4_mtp1_bs64", [2] * 64, window=2, heads=24),
    Case("k3_tp2_mtp1_bs64", [2] * 64, window=2, heads=48),
    Case("k3_tp1_mtp1_bs8", [2] * 8, window=2, heads=96),
    Case("k3_tp1_spec3_bs16", [4] * 16, window=4, heads=96),
]

EDGE_CASES = [
    # Functional edge cases, excluded from production performance aggregation.
    Case("ragged", [8, 3, 6, 1, 8], window=8, heads=12),
    Case("null_ckpt", [4] * 4, window=4, heads=12, null_requests=(1, 3)),
    Case("lb_none_small", [2] * 4, window=2, heads=4, lower_bound=None),
]

PERF_CASES = PRODUCTION_CASES + EDGE_CASES

pytestmark = pytest.mark.skipif(
    not torch_device_fn.is_available(), reason="Accelerator required"
)

build = partial(bench_module._build_inputs, vendor=gems.vendor_name)
DTYPES = [torch.float16, torch.bfloat16]
PRECISIONS = [
    pytest.param(torch.bfloat16, torch.float32, id="bf16_activation_fp32_state"),
    pytest.param(torch.bfloat16, torch.bfloat16, id="bf16_activation_bf16_state"),
    pytest.param(torch.float16, torch.float32, id="fp16_activation_fp32_state"),
]
# bf16/fp16 outputs are produced by fp32 math rounded once on store.
OUT_TOL = {torch.float16: 1.5e-2, torch.bfloat16: 3e-2}
CORRECTION_TOL = 1e-3  # records.correction is stored in fp32


def reference(case, inputs):
    """Vectorized fp64 torch oracle of the kernel semantics (test-only).

    Returns (out [1,T,H,V] fp64, corrections [B,H,W,V] fp64, written [B,W]
    bool). Slots with written=False (padding of short windows and NULL
    requests) are not stored by the kernel and must not be compared.
    """
    case = Case(*case)
    if not gems.runtime.device.support_fp64:
        # Move inputs to the host before the oracle's first FP64 operation.
        inputs = {
            key: value.cpu() if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()
            if key not in ("out", "records", "correction_cache", "kg_cache")
        }
    q, k, v = inputs["q"], inputs["k"], inputs["v"]
    raw_g, raw_beta = inputs["raw_g"], inputs["raw_beta"]
    batch, heads, dim = len(case.lengths), case.heads, case.head_dim
    window = inputs["spec_query_len"]
    total_tokens = q.shape[1]
    bos = torch.tensor(inputs["query_start_loc"][:-1].tolist(), device=q.device)
    lengths = torch.tensor(case.lengths, device=q.device)
    state_idx = inputs["state_indices"]
    has_state = state_idx > 0  # NULL_BLOCK_ID: the kernel writes zeros
    state = inputs["checkpoint_state"][state_idx.clamp(min=0)]
    state = state.to(torch.float64).clone()  # [B,H,V,K]
    dt_bias = inputs["dt_bias"].to(torch.float64).view(heads, dim)
    a = torch.exp(inputs["A_log"].to(torch.float64))  # [H]
    out = torch.zeros_like(v, dtype=torch.float64)
    corr_all = torch.zeros(
        batch, heads, window, v.shape[-1], dtype=torch.float64, device=q.device
    )
    written = torch.zeros(batch, window, dtype=torch.bool, device=q.device)
    for off in range(max(case.lengths, default=0)):
        t = (bos + off).clamp(max=total_tokens - 1)
        valid = (off < lengths) & has_state
        qn = q[0, t].to(torch.float64)  # [B,H,K]
        kn = k[0, t].to(torch.float64)
        gate_in = raw_g[0, t].to(torch.float64) + dt_bias
        if case.lower_bound is not None:
            gate = case.lower_bound * torch.sigmoid(a[None, :, None] * gate_in)
        else:
            gate = -a[None, :, None] * F.softplus(gate_in, beta=1.0, threshold=20.0)
        qn = qn * torch.rsqrt((qn * qn).sum(-1, keepdim=True) + 1e-6) * (dim**-0.5)
        kn = kn * torch.rsqrt((kn * kn).sum(-1, keepdim=True) + 1e-6)
        state = state * torch.exp(gate)[:, :, None, :]
        corr = v[0, t].to(torch.float64) - (state * kn[:, :, None, :]).sum(-1)
        corr = corr * torch.sigmoid(raw_beta[0, t].to(torch.float64))[..., None]
        new_state = state + corr[..., None] * kn[:, :, None, :]
        state = torch.where(valid[:, None, None, None], new_state, state)
        step_out = (state * qn[:, :, None, :]).sum(-1)  # [B,H,V]
        out[0, t] = torch.where(valid[:, None, None], step_out, out[0, t])
        corr_all[:, :, off] = corr
        written[:, off] = valid
    return out, corr_all, written


def records_by_request(inputs):
    if "records" in inputs:
        return inputs["records"]
    # Gather physical checkpoint slots in request order for comparison.
    # The assertions below inspect only valid rows and token positions.
    rows = inputs["state_indices"].clamp_min(0).long()
    return types.SimpleNamespace(
        correction=inputs["correction_cache"].index_select(0, rows),
        key_gate=inputs["kg_cache"].index_select(0, rows),
    )


def assert_records_match(case, inputs, records, ref_corr, written):
    case = Case(*case)
    d = case.head_dim
    correction = records.correction.to(ref_corr.device)
    for b in range(len(case.lengths)):
        for off in range(case.lengths[b]):
            if not written[b, off]:
                continue
            rec = correction[b, :, off].to(torch.float64)
            err = (rec - ref_corr[b, :, off]).abs().max().item()
            assert err <= CORRECTION_TOL, f"correction err {err:.3e} at ({b}, {off})"
            t = int(inputs["query_start_loc"][b]) + off
            assert torch.equal(records.key_gate[b, :, off, :d], inputs["k"][0, t])
            assert torch.equal(records.key_gate[b, :, off, d:], inputs["raw_g"][0, t])


def _native_op_or_skip():
    op = bench_module._vllm_native_op()
    if op is None:
        pytest.skip("native baseline unavailable")
    return op


@pytest.mark.kda_recoverssm_verify
@pytest.mark.parametrize("case", PERF_CASES, ids=[c.name for c in PERF_CASES])
@pytest.mark.parametrize("dtype,state_dtype", PRECISIONS)
def test_native_against_torch_oracle(case, dtype, state_dtype):
    if gems.vendor_name == "enflame" and case.name == "k3_tp8_mtp1_bs256":
        pytest.skip(
            "enflame GCU grid.y hardware limit 255: vLLM native "
            "kda_recoverssm_verify launches batch rows on grid.y"
        )
    inputs = build(case, dtype, gems.device, state_dtype, for_native=True)
    checkpoint_before = inputs["checkpoint_state"].clone()

    out = _native_op_or_skip()(**inputs)
    torch_device_fn.synchronize()

    ref_out, ref_corr, written = reference(case, inputs)
    case = Case(*case)

    err = (out.to(ref_out.device) - ref_out).abs().max().item()
    assert err <= OUT_TOL[dtype], f"out max abs err {err:.3e}"
    for b in case.null_requests:
        bos = int(inputs["query_start_loc"][b])
        eos = int(inputs["query_start_loc"][b + 1])
        assert out[0, bos:eos].abs().max().item() == 0.0
    assert torch.equal(inputs["checkpoint_state"], checkpoint_before)
    assert_records_match(case, inputs, records_by_request(inputs), ref_corr, written)


@pytest.mark.kda_recoverssm_verify
@pytest.mark.parametrize("case", PERF_CASES, ids=[c.name for c in PERF_CASES])
@pytest.mark.parametrize("dtype,state_dtype", PRECISIONS)
def test_gems_matches_native(case, dtype, state_dtype):
    if gems.vendor_name == "enflame" and case.name == "k3_tp8_mtp1_bs256":
        pytest.skip(
            "enflame GCU grid.y hardware limit 255: vLLM native "
            "kda_recoverssm_verify launches batch rows on grid.y"
        )
    gems_inputs = build(case, dtype, gems.device, state_dtype, for_native=True)
    native_inputs = bench_module._native_inputs(gems_inputs)
    checkpoint_before = gems_inputs["checkpoint_state"].clone()

    native_out = _native_op_or_skip()(**native_inputs)
    gems_out = gems.kda_recoverssm_verify(**gems_inputs)
    torch_device_fn.synchronize()

    # Every out row is a valid token of some request, so out is fully
    # written; only reduction-order ULPs may differ between configs.
    rtol, atol = {torch.float16: (3e-3, 3e-3), torch.bfloat16: (2e-2, 2e-2)}[dtype]
    torch.testing.assert_close(gems_out, native_out, rtol=rtol, atol=atol)
    # Record slots beyond a request's token count (and rows of NULL
    # requests) are never written by either kernel; compare written slots.
    case = Case(*case)
    native_records = records_by_request(native_inputs)
    gems_records = records_by_request(gems_inputs)
    for b, length in enumerate(case.lengths):
        if b in case.null_requests:
            continue
        native_corr = native_records.correction[b, :, :length]
        gems_corr = gems_records.correction[b, :, :length]
        torch.testing.assert_close(gems_corr, native_corr, rtol=1e-4, atol=1e-5)
        native_kg = native_records.key_gate[b, :, :length]
        gems_kg = gems_records.key_gate[b, :, :length]
        assert torch.equal(gems_kg, native_kg)
    assert torch.equal(gems_inputs["checkpoint_state"], checkpoint_before)


@pytest.mark.kda_recoverssm_verify
@pytest.mark.parametrize(
    "case", PRODUCTION_CASES, ids=[c.name for c in PRODUCTION_CASES]
)
def test_benchmark_preallocated_out_reference(case):
    """Match the old benchmark accuracy path on production workloads."""
    if gems.vendor_name == "enflame" and case.name == "k3_tp8_mtp1_bs256":
        pytest.skip(
            "enflame GCU grid.y hardware limit 255: vLLM native "
            "kda_recoverssm_verify launches batch rows on grid.y"
        )
    dtype = torch.bfloat16
    inputs = build(case, dtype, gems.device, for_native=True)
    expected, ref_corr, written = reference(case, inputs)

    native_kwargs = bench_module._native_inputs(inputs)
    native_kwargs["out"] = torch.empty_like(native_kwargs["v"])
    native_out = _native_op_or_skip()(**native_kwargs)
    torch_device_fn.synchronize()
    torch.testing.assert_close(
        native_out.to(expected.device).to(expected.dtype),
        expected,
        rtol=OUT_TOL[dtype],
        atol=OUT_TOL[dtype],
    )
    assert_records_match(
        case, native_kwargs, records_by_request(native_kwargs), ref_corr, written
    )

    gems_kwargs = dict(inputs)
    gems_kwargs["out"] = torch.empty_like(gems_kwargs["v"])
    gems_out = gems.kda_recoverssm_verify(**gems_kwargs)
    torch_device_fn.synchronize()
    torch.testing.assert_close(
        gems_out.to(expected.device).to(expected.dtype),
        expected,
        rtol=OUT_TOL[dtype],
        atol=OUT_TOL[dtype],
    )
    assert_records_match(
        case, gems_kwargs, records_by_request(gems_kwargs), ref_corr, written
    )


@pytest.mark.kda_recoverssm_verify
@pytest.mark.parametrize("dtype", DTYPES)
def test_out_argument_and_duck_typed_records(dtype):
    case = Case("k3_tp8_mtp1_bs32", [2] * 32, window=2, heads=12)
    inputs = build(case, dtype, gems.device)
    inputs["records"] = types.SimpleNamespace(
        correction=torch.empty_like(inputs["records"].correction),
        key_gate=torch.empty_like(inputs["records"].key_gate),
    )
    out = torch.empty_like(inputs["v"])
    returned = gems.kda_recoverssm_verify(**inputs, out=out)
    torch_device_fn.synchronize()
    assert returned.data_ptr() == out.data_ptr()
    ref_out, ref_corr, written = reference(case, inputs)
    err = (out.to(ref_out.device) - ref_out).abs().max().item()
    assert err <= OUT_TOL[dtype], f"out max abs err {err:.3e}"
    assert_records_match(case, inputs, inputs["records"], ref_corr, written)


@pytest.mark.kda_recoverssm_verify
@pytest.mark.parametrize("dtype", DTYPES)
def test_empty_tokens_early_return(dtype):
    case = Case("k3_tp8_mtp1_bs32", [2] * 32, window=2, heads=12)
    inputs = build(case, dtype, gems.device)
    for name in ("q", "k", "v", "raw_g"):
        inputs[name] = inputs[name][:, :0]
    inputs["raw_beta"] = inputs["raw_beta"][:, :0]
    inputs["query_start_loc"] = torch.zeros_like(inputs["query_start_loc"])
    out = gems.kda_recoverssm_verify(**inputs)
    assert out.shape == inputs["v"].shape


CONTRACT_ERRORS = [
    # (mutator, message fragment)
    (
        lambda i: i.update(q=i["q"].squeeze(0)),
        "q must have shape",
    ),
    (
        lambda i: i.update(k=i["k"][:, :, :, : i["k"].shape[-1] // 2]),
        "q, k, and v shapes are incompatible",
    ),
    (
        lambda i: i.update(raw_beta=i["raw_beta"][..., :1]),
        "gate or beta shape is incompatible",
    ),
    (
        lambda i: i.update(
            q=torch.empty(
                (1, i["q"].shape[1], i["q"].shape[2], i["q"].shape[3] * 2),
                dtype=i["q"].dtype,
                device=i["q"].device,
            )[..., : i["q"].shape[3]].copy_(i["q"])
        ),
        "heads must be contiguous",
    ),
    (
        lambda i: i.update(checkpoint_state=i["checkpoint_state"][:, :, :, :-1]),
        "checkpoint shape is incompatible",
    ),
    (
        lambda i: i.update(A_log=i["A_log"][:-1]),
        "gate parameters are incompatible",
    ),
    (
        lambda i: i.update(dt_bias=i["dt_bias"][::2]),
        "gate parameters",
    ),
    (
        lambda i: i.update(query_start_loc=i["query_start_loc"][:-1]),
        "query metadata is incompatible",
    ),
    (
        lambda i: i.update(out=i["v"].new_empty((1, 1, 1, 1))),
        "output shape is incompatible",
    ),
]


@pytest.mark.kda_recoverssm_verify
@pytest.mark.parametrize("mutate, message", CONTRACT_ERRORS)
def test_contract_errors(mutate, message):
    case = Case("contract", [2] * 4, window=2, heads=4)
    inputs = build(case, torch.bfloat16, gems.device)
    mutate(inputs)
    with pytest.raises(ValueError, match=message):
        gems.kda_recoverssm_verify(**inputs)


@pytest.mark.kda_recoverssm_verify
def test_device_mismatch_rejected():
    case = Case("contract", [2] * 4, window=2, heads=4)
    inputs = build(case, torch.bfloat16, gems.device)
    inputs["state_indices"] = inputs["state_indices"].cpu()
    with pytest.raises(ValueError, match="same device"):
        gems.kda_recoverssm_verify(**inputs)


@pytest.mark.kda_recoverssm_verify
@pytest.mark.parametrize(
    "by_block", [False, True], ids=["request_rows", "physical_blocks"]
)
@pytest.mark.parametrize("call_style", ["positional", "keyword", "mixed"])
@pytest.mark.parametrize("dim", [32, 128])
def test_native_host_signatures(by_block, call_style, dim):
    case = Case(
        "cache_rows", [2, 1, 1, 3], window=4, heads=1, head_dim=dim, null_requests=(1,)
    )
    inputs = build(case, torch.float16, gems.device)
    prefix = [
        inputs[name]
        for name in (
            "q",
            "k",
            "v",
            "raw_g",
            "raw_beta",
            "A_log",
            "dt_bias",
            "lower_bound",
            "checkpoint_state",
        )
    ]
    rows = inputs["checkpoint_state"].size(0) if by_block else len(case.lengths) + 1
    shape = (rows, case.heads, case.window)
    correction = inputs["v"].new_full((*shape, dim), -37, dtype=torch.float32)
    key_gate = inputs["k"].new_full((*shape, 2 * dim), -37)
    inputs.pop("records")
    cache = (
        dict(correction_cache=correction, kg_cache=key_gate)
        if by_block
        else dict(
            records=types.SimpleNamespace(correction=correction, key_gate=key_gate)
        )
    )
    inputs.update(cache)
    out = torch.full_like(inputs["v"], float("nan"))
    if call_style == "keyword":
        result = gems.kda_recoverssm_verify(**inputs, out=out)
    elif call_style == "positional":
        result = gems.kda_recoverssm_verify(
            *prefix,
            *cache.values(),
            inputs["query_start_loc"],
            inputs["state_indices"],
            case.window,
            out,
        )
    else:
        result = gems.kda_recoverssm_verify(
            *prefix,
            *cache.values(),
            query_start_loc=inputs["query_start_loc"],
            state_indices=inputs["state_indices"],
            spec_query_len=case.window,
            out=out,
        )

    assert result.data_ptr() == out.data_ptr()
    expected, corr, written = reference(case, inputs)
    torch.testing.assert_close(
        out.to(expected), expected, rtol=0, atol=OUT_TOL[out.dtype]
    )
    assert_records_match(case, inputs, records_by_request(inputs), corr, written)
    untouched = torch.ones((rows, case.window), device=out.device, dtype=torch.bool)
    slots = inputs["state_indices"].tolist()
    for b, length in enumerate(case.lengths):
        if b not in case.null_requests:
            untouched[slots[b] if by_block else b, :length] = False
    for buf in (correction, key_gate):
        assert (buf.transpose(1, 2)[untouched] == -37).all()


@pytest.mark.kda_recoverssm_verify
def test_ragged_window_with_partial_key_and_value_tiles():
    case = Case(
        "partial_tiles",
        [1, 3, 2, 8],
        window=8,
        heads=2,
        head_dim=70,
        null_requests=(2,),
    )
    inputs = build(case, torch.float16, gems.device)
    value_dim = 37
    inputs["v"] = inputs["v"][..., :value_dim].contiguous()
    inputs["checkpoint_state"] = inputs["checkpoint_state"][:, :, :value_dim, :]
    records = inputs["records"]
    records.correction = records.correction[..., :value_dim]
    records.correction.fill_(-37)
    records.key_gate.fill_(-37)

    expected, corr, written = reference(case, inputs)
    actual = gems.kda_recoverssm_verify(**inputs)
    torch.testing.assert_close(
        actual.to(expected), expected, rtol=0, atol=OUT_TOL[actual.dtype]
    )
    assert_records_match(case, inputs, records, corr, written)
    for buf in (records.correction, records.key_gate):
        assert (buf.transpose(1, 2)[~written.to(buf.device)] == -37).all()


def _overlong_window_inputs(by_block):
    case = Case("overlong", [6, 2], window=4, heads=1, head_dim=32)
    inputs = build(case, torch.float16, gems.device)
    if by_block:
        records = inputs.pop("records")
        rows = inputs["checkpoint_state"].size(0)
        inputs["correction_cache"] = records.correction.new_empty(
            (rows, *records.correction.shape[1:])
        )
        inputs["kg_cache"] = records.key_gate.new_empty(
            (rows, *records.key_gate.shape[1:])
        )
    return inputs


def _check_device_window_assert(by_block):
    inputs = _overlong_window_inputs(by_block)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            torch,
            "_assert_async",
            lambda *args: pytest.fail("unexpected host assertion"),
        )
        # Warm a valid window, then change the offsets in the same device buffer.
        inputs["query_start_loc"][1] = 4
        gems.kda_recoverssm_verify(**inputs)
        torch_device_fn.synchronize()
        inputs["query_start_loc"][1] = 6
        with pytest.raises(RuntimeError, match="device-side assert"):
            gems.kda_recoverssm_verify(**inputs)
            torch_device_fn.synchronize()


@pytest.mark.kda_recoverssm_verify
@pytest.mark.parametrize(
    "by_block", [False, True], ids=["request_rows", "physical_blocks"]
)
def test_request_exceeds_window(monkeypatch, by_block):
    if gems.vendor_name in ("nvidia", "mthreads"):
        # A failed device assertion can invalidate the accelerator context.
        child = multiprocessing.get_context("spawn").Process(
            target=_check_device_window_assert, args=(by_block,)
        )
        child.start()
        child.join()
        assert child.exitcode == 0
        return

    # A failing device assert can invalidate the pytest process's accelerator
    # context. Use the same assertion on CPU after evaluating the real device check.
    assert_async = torch._assert_async
    monkeypatch.setattr(
        torch, "_assert_async", lambda valid, msg: assert_async(valid.cpu(), msg)
    )
    inputs = _overlong_window_inputs(by_block)
    # Exercise both the reporting program's request and a later request.
    for split in (6, 2):
        inputs["query_start_loc"][1] = split
        with pytest.raises(RuntimeError, match="spec_query_len"):
            gems.kda_recoverssm_verify(**inputs)
            torch_device_fn.synchronize()
    if gems.vendor_name == "ascend":
        # The ops export uses the generic launcher even on Ascend.
        with pytest.raises(RuntimeError, match="spec_query_len"):
            gems.ops.kda_recoverssm_verify(**inputs)
            torch_device_fn.synchronize()
