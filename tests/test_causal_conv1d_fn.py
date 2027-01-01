# Copyright 2026- Xcoresigma Technology Co., Ltd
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

"""Correctness coverage for the Ascend causal-conv1d-fn kernel.

The kernel under test is the Ascend TLE-DSA port living in
``flaggems_vllm/runtime/backend/_ascend/ops/causal_conv1d_fn.py`` and
exported as ``flaggems_vllm.causal_conv1d_fn`` via the vendor op registrar.

Torch references live in this test module only. The production wrapper keeps
its vendor-port torch compute calls (dtype cast / contiguous / copy_) and is
exercised as-is.
"""

import random
from itertools import accumulate

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
import torch.nn.functional as F  # noqa: E402

import flaggems_vllm  # noqa: E402

if flaggems_vllm.vendor_name == "ascend":
    pytest.importorskip("torch_npu")

from baseline import native_api  # noqa: E402

try:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (  # noqa: E402
        causal_conv1d_fn as _vllm_causal_conv1d_fn,
    )
except ImportError:
    _vllm_causal_conv1d_fn = None

from .conftest import QUICK_MODE  # noqa: E402

_IS_ASCEND = (
    flaggems_vllm.vendor_name == "ascend"
    and hasattr(torch, "npu")
    and torch.npu.is_available()
)
_IS_ENFLAME = flaggems_vllm.vendor_name == "enflame"
_IS_HYGON = flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available()

device = "gcu" if _IS_ENFLAME else ("npu" if _IS_ASCEND else flaggems_vllm.device)
PAD_SLOT_ID = -1

if QUICK_MODE:
    BATCH = [4]
    WITH_PADDING = [True]
    DIM = [64]
    SEQS = [8]
    WIDTH = [4]
    HAS_BIAS = [True]
    SILU = [True]
    ITYPES = [torch.bfloat16]
else:
    BATCH = [4, 10]
    WITH_PADDING = [True, False]
    DIM = [64, 4096]
    SEQS = [8, 249, 4096]
    WIDTH = [4]
    HAS_BIAS = [True]
    SILU = [True]
    ITYPES = [torch.bfloat16, torch.float16]


def causal_conv1d_ref(
    x,
    weight,
    bias=None,
    initial_states=None,
    return_final_states=False,
    final_states_out=None,
    activation="silu",
):
    """Per-sequence torch reference; test-only, never imported by production.

    x: (batch, dim, seqlen); weight: (dim, width); bias: (dim,)
    initial_states / final_states_out: (batch, dim, width - 1)
    """
    if activation not in [None, "silu", "swish"]:
        raise NotImplementedError("activation must be None, silu, or swish")
    dtype_in = x.dtype
    x = x.to(weight.dtype)
    seqlen = x.shape[-1]
    dim, width = weight.shape
    if initial_states is None:
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=width - 1, groups=dim)
    else:
        x = torch.cat([initial_states, x], dim=-1)
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=0, groups=dim)
    out = out[..., :seqlen]
    if return_final_states:
        final_states = F.pad(x, (width - 1 - x.shape[-1], 0)).to(dtype_in)
        if final_states_out is not None:
            final_states_out.copy_(final_states)
        else:
            final_states_out = final_states
    out = (out if activation is None else F.silu(out)).to(dtype=dtype_in)
    return (out, None) if not return_final_states else (out, final_states_out)


def _load_vllm_ascend_ref():
    """vllm-ascend's causal_conv1d_fn: Ascend only.

    ``native_api`` resolves the platform's own API (AscendC on Ascend, vLLM
    elsewhere); this remains as the Ascend-specific fallback when the AscendC
    kernel is unavailable.
    """
    if flaggems_vllm.vendor_name != "ascend":
        return None
    try:
        from vllm_ascend.ops.causal_conv1d import causal_conv1d_fn as native
    except Exception:  # ImportError, or an older tree that raises on import
        return None
    return native


VLLM_ASCEND_FN = _load_vllm_ascend_ref()
# Platform-isolated: AscendC/vllm-ascend on Ascend, vLLM's own op elsewhere.
NATIVE_FN, NATIVE_SOURCE = native_api.causal_conv1d_fn() if _IS_ASCEND else (None, None)
# "torch" is the local per-sequence reference; "vllm_ascend" is the vendor API
# and is only collected when that API exists in the environment.
REF_SOURCES = ["torch"] + (["native"] if NATIVE_FN is not None else [])


@pytest.mark.causal_conv1d_fn
@pytest.mark.skipif(
    not (_IS_ASCEND or _IS_ENFLAME),
    reason="causal_conv1d_fn requires an Ascend NPU or Enflame GCU",
)
@pytest.mark.parametrize("ref_source", REF_SOURCES)
@pytest.mark.parametrize("itype", ITYPES)
@pytest.mark.parametrize("silu_activation", SILU)
@pytest.mark.parametrize("has_bias", HAS_BIAS)
@pytest.mark.parametrize("width", WIDTH)
@pytest.mark.parametrize("seqlen", SEQS)
@pytest.mark.parametrize("dim", DIM)
@pytest.mark.parametrize("with_padding", WITH_PADDING)
@pytest.mark.parametrize("batch", BATCH)
@pytest.mark.parametrize("channel_first", [False, True])
def test_causal_conv1d_varlen(
    batch,
    with_padding,
    dim,
    seqlen,
    width,
    has_bias,
    silu_activation,
    itype,
    channel_first,
    ref_source,
):
    rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (3e-3, 5e-3)
    if itype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    if itype == torch.float16:
        rtol, atol = 1e-2, 5e-2

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    batch_size = batch
    padding = 3 if with_padding else 0
    padded_batch_size = batch_size + padding
    nsplits = padded_batch_size - 1

    if flaggems_vllm.vendor_name == "enflame" and seqlen < padded_batch_size:
        pytest.skip(
            "enflame test input requires seqlen >= padded_batch_size "
            "to form one positive segment per request"
        )

    # Randomly split the total seqlen into padded_batch_size sequences.
    eos_pos = torch.randperm(seqlen - 1)[:nsplits].sort().values
    seqlens = [
        torch.diff(
            torch.cat([torch.tensor([-1]), eos_pos, torch.tensor([seqlen - 1])])
        ).tolist()
    ]
    assert sum(seqlens[-1]) == seqlen
    assert all(s > 0 for s in seqlens[-1])

    total_entries = batch_size * 10
    cumsum = torch.cumsum(torch.tensor(seqlens[0]), dim=0).to(torch.int32)
    query_start_loc = torch.concat(
        [torch.tensor([0], dtype=torch.int32), cumsum], dim=0
    )

    # x: (1, dim, seqlen), slice from a wider tensor to avoid contiguity shortcuts.
    # ``channel_first`` then makes the token axis the unit-strided one, the
    # operator's own [dim, tokens] contract: the kernel consumes it directly and
    # fuses the transpose into its tile loads instead of copying up front.
    x = torch.randn(1, seqlen, 4096 + dim + 64, device=device, dtype=itype)
    x = x.transpose(1, 2)[:, 4096 : 4096 + dim, :]
    if channel_first:
        x = x.contiguous()

    weight = torch.randn(dim, width, device=device, dtype=itype)
    bias = torch.randn(dim, device=device, dtype=itype) if has_bias else None
    x_ref = x.clone()
    weight_ref = weight.clone()
    bias_ref = bias.clone() if bias is not None else None
    activation = None if not silu_activation else "silu"

    # conv_states: (total_entries, dim, width - 1), updated in place by the kernel.
    final_states = torch.randn(
        total_entries, width - 1, dim, device=device, dtype=itype
    ).transpose(1, 2)
    final_states_ref = final_states.clone()
    has_initial_states = torch.randint(
        0, 2, (query_start_loc.shape[0] - 1,), dtype=torch.bool, device=device
    )
    state_indices = torch.randperm(total_entries, dtype=torch.int32, device=device)[
        :batch_size
    ]
    padded_state_indices = torch.concat(
        [
            state_indices,
            torch.as_tensor([PAD_SLOT_ID] * padding, dtype=torch.int32, device=device),
        ],
        dim=-1,
    )

    out = flaggems_vllm.causal_conv1d_fn(
        x.squeeze(0),
        weight,
        bias=bias,
        conv_states=final_states,
        query_start_loc=(
            query_start_loc.to(device)
            if flaggems_vllm.vendor_name == "enflame"
            else query_start_loc.npu()
        ),
        cache_indices=padded_state_indices,
        has_initial_state=has_initial_states,
        activation=activation,
        pad_slot_id=PAD_SLOT_ID,
    )

    # Reference: the local per-sequence torch loop by default, or vllm-ascend's
    # native API when the environment has it. Both update the conv-state cache
    # in place, so they run on their own copy of the states.
    if ref_source == "native" and padding:
        # The AscendC kernel requires a dense cache-slot batch: with PAD slots
        # in cache_indices its output diverges from this operator's compacted
        # layout (and some shapes fail to tile at all, 561002). vllm-ascend
        # never calls it that way -- it repacks the state rows into a dense
        # batch and remaps the indices first.
        pytest.skip("vendor causal_conv1d requires dense cache slots, no pad slots")

    if ref_source == "native":
        if NATIVE_SOURCE == "fla_npu.ops.ascendc":
            # The AscendC kernel takes kernel layouts: x [tokens, channels],
            # weight [width, channels], conv_states [cache, state_len, channels].
            native_states = final_states_ref.transpose(1, 2).contiguous()
            try:
                out_native = NATIVE_FN(
                    x_ref.squeeze(0).transpose(0, 1),
                    weight_ref.transpose(0, 1).contiguous(),
                    bias_ref,
                    conv_states=native_states,
                    query_start_loc=query_start_loc.npu(),
                    cache_indices=padded_state_indices,
                    has_initial_state=has_initial_states,
                    activation=activation,
                    pad_slot_id=PAD_SLOT_ID,
                    null_block_id=PAD_SLOT_ID,
                )
            except RuntimeError as exc:
                # The AscendC kernel rejects some padded shapes (561002, a
                # tiling error); vllm-ascend itself repacks the state rows into
                # a dense batch before calling it.
                pytest.skip(f"vendor causal_conv1d rejects this case: {exc}")
            final_states_ref = native_states.transpose(1, 2)
            # The kernel writes the full padded token space, like this
            # operator. The comparison below slices on the reference length, so
            # a full-length reference is compared token-for-token.
            out_ref_tensor = out_native.transpose(0, 1).unsqueeze(0)
        else:
            out_ref_tensor = NATIVE_FN(
                x_ref.squeeze(0),
                weight_ref,
                bias=bias_ref,
                activation=activation,
                conv_states=final_states_ref,
                has_initial_state=has_initial_states,
                cache_indices=padded_state_indices,
                query_start_loc=(
                    query_start_loc.to(device)
                    if flaggems_vllm.vendor_name == "enflame"
                    else query_start_loc.npu()
                ),
                pad_slot_id=PAD_SLOT_ID,
            ).unsqueeze(0)
    else:
        # Run the first batch_size sequences one by one (skip pad slots),
        # writing final conv states back into final_states_ref in place.
        out_ref_b = []
        splits = torch.split(x_ref, seqlens[0], dim=-1)
        for i in range(len(seqlens[0])):
            x_s = splits[i]
            if padded_state_indices[i] == PAD_SLOT_ID:
                continue
            out_ref_b.append(
                causal_conv1d_ref(
                    x_s,
                    weight_ref,
                    bias_ref,
                    activation=activation,
                    return_final_states=True,
                    final_states_out=final_states_ref[
                        padded_state_indices[i]
                    ].unsqueeze(0),
                    initial_states=(
                        final_states_ref[padded_state_indices[i]].unsqueeze(0)
                        if has_initial_states[i]
                        else None
                    ),
                )
            )
        out_ref_tensor = torch.cat([t[0] for t in out_ref_b], dim=2)

    # 1. in-place conv-state update matches the reference
    assert torch.allclose(
        final_states[state_indices],
        final_states_ref[state_indices],
        rtol=rtol,
        atol=atol,
    )

    # 2. mainline output matches the per-sequence reference concatenation
    unpadded_out = out[:, : out_ref_tensor.shape[-1]]
    assert torch.allclose(unpadded_out, out_ref_tensor, rtol=rtol, atol=atol)
    if channel_first:
        # Fused-transpose path: the result stays in the caller's [dim, tokens]
        # layout, with no separate transpose copy.
        assert out.is_contiguous()


# ---------------------------------------------------------------------------
# Hygon DCU torch reference, workload matrix, and accuracy tests
# ---------------------------------------------------------------------------

# Case ID, request lengths, channels, kernel width, dtype, channel-contiguous x.
PREFILL_CASES = (
    ("P01", (2, 2, 2, 2), 64, 4, torch.bfloat16, True),
    ("P02", (72, 35, 35, 35, 35, 35, 2), 4096, 4, torch.bfloat16, True),
    ("P03", (316,) * 12 + (304,), 4096, 4, torch.bfloat16, True),
    ("P04", (512,), 1024, 3, torch.bfloat16, True),
    ("P05", (2048,), 2048, 3, torch.bfloat16, True),
    ("P06", (4096,), 10240, 4, torch.bfloat16, True),
    ("P07", (1, 0, 17, 129), 65, 4, torch.float32, False),
    ("P08", (1, 3, 33, 257), 1536, 2, torch.float16, False),
    ("P09", (65, 513, 1025), 4096, 4, torch.float16, True),
    ("P10", (2048,), 4096, 4, torch.bfloat16, False),
    ("P11", (1024,) * 4, 1024, 3, torch.bfloat16, True),
    ("P12", (2048,), 8192, 4, torch.bfloat16, True),
)

_PREFILL_NO_BIAS = frozenset({"P11", "P12"})
_PREFILL_NO_ACTIVATION = frozenset({"P11"})

BENCHMARK_PREFILL_CASE_IDS = frozenset(
    {"P02", "P03", "P05", "P06", "P09", "P10", "P11", "P12"}
)
BENCHMARK_PREFILL_CASES = tuple(
    case for case in PREFILL_CASES if case[0] in BENCHMARK_PREFILL_CASE_IDS
)


def make_prefill_case(case, target_device, *, accuracy=False):
    """Construct reproducible prefill inputs and metadata for one case."""
    case_id, lengths, dim, width, dtype, channels_last = case
    batch = len(lengths)
    generator = torch.Generator(device=target_device).manual_seed(42)

    def rand(*shape):
        return torch.randn(
            *shape, device=target_device, dtype=dtype, generator=generator
        )

    x = rand(sum(lengths), dim).T if channels_last else rand(dim, sum(lengths))
    history = width + 1
    if channels_last:
        conv_states = rand(batch + 2, history, dim).transpose(1, 2)
    else:
        conv_states = rand(batch + 2, dim, history)
    weight = rand(dim, width)
    bias = None if case_id in _PREFILL_NO_BIAS else rand(dim)
    activation = None if case_id in _PREFILL_NO_ACTIVATION else "silu"

    slots = list(range(batch, 0, -1))
    if accuracy and batch > 2:
        slots[-1] = -1
    initial = [accuracy and (i % 2 == 0) for i in range(batch)]

    starts = torch.tensor(
        [0, *accumulate(lengths)], device=target_device, dtype=torch.int32
    )
    cache_indices = torch.tensor(slots, device=target_device, dtype=torch.int32)
    has_initial_state = torch.tensor(initial, device=target_device, dtype=torch.bool)
    kwargs = {
        "cache_indices": cache_indices,
        "has_initial_state": has_initial_state,
        "activation": activation,
    }
    return (x, weight, bias, conv_states, starts), kwargs, lengths, slots, initial


def causal_conv1d_fn_hygon_golden(
    x,
    weight,
    bias,
    conv_states,
    query_start_loc,
    cache_indices=None,
    has_initial_state=None,
    activation="silu",
    pad_slot_id=-1,
    null_block_id=-1,
):
    """Unified vLLM upstream Triton golden for Hygon causal_conv1d_fn accuracy & perf."""
    if _vllm_causal_conv1d_fn is None:
        raise RuntimeError(
            "vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_fn "
            "is required as the Hygon golden baseline"
        )
    return _vllm_causal_conv1d_fn(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        activation=activation,
        pad_slot_id=pad_slot_id,
        null_block_id=null_block_id,
    )


@pytest.mark.causal_conv1d_fn
@pytest.mark.skipif(
    not _IS_HYGON, reason="causal_conv1d_fn Hygon test requires Hygon DCU"
)
@pytest.mark.parametrize("version", ("v0", "v1", "v2"))
@pytest.mark.parametrize("case", PREFILL_CASES, ids=[case[0] for case in PREFILL_CASES])
def test_causal_conv1d_fn_hygon_accuracy(case, version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    args, kwargs, lengths, slots, _initial = make_prefill_case(
        case, flaggems_vllm.device, accuracy=True
    )
    x, weight, bias, conv_states, starts = args
    ref_states = conv_states.clone()

    expected = causal_conv1d_fn_hygon_golden(
        x.clone(),
        weight,
        bias,
        ref_states,
        starts,
        **kwargs,
    )
    actual = flaggems_vllm.causal_conv1d_fn(*args, **kwargs)
    if actual.dtype == torch.float32:
        atol, rtol = 1e-3, 3e-4
    else:
        atol, rtol = 5e-2, 1e-2
    pos = 0
    for length, slot in zip(lengths, slots):
        if length == 0:
            continue
        seg_actual = actual[:, pos : pos + length]
        if slot < 0:
            torch.testing.assert_close(
                seg_actual.cpu(),
                torch.zeros_like(seg_actual, device="cpu"),
                atol=0,
                rtol=0,
            )
        else:
            torch.testing.assert_close(
                seg_actual.cpu(),
                expected[:, pos : pos + length].cpu(),
                atol=atol,
                rtol=rtol,
            )
        pos += length
    torch.testing.assert_close(conv_states.cpu(), ref_states.cpu(), atol=0, rtol=0)


@pytest.mark.causal_conv1d_fn
@pytest.mark.skipif(
    not _IS_ASCEND, reason="causal_conv1d_fn Ascend version test requires Ascend NPU"
)
@pytest.mark.parametrize("version", ("v0", "v1", "v2"))
@pytest.mark.parametrize("case", PREFILL_CASES, ids=[case[0] for case in PREFILL_CASES])
def test_causal_conv1d_fn_ascend_accuracy(case, version, monkeypatch):
    if version != "v0":
        pytest.importorskip("triton.experimental.tle.language")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    args, kwargs, lengths, slots, initial = make_prefill_case(
        case, device, accuracy=True
    )
    x, weight, bias, conv_states, starts = args
    ref_states = conv_states.clone()
    x_ref = x.clone()

    expected_chunks = []
    pos = 0
    for length, slot, use_init in zip(lengths, slots, initial):
        if length == 0:
            continue
        seg = x_ref[:, pos : pos + length]
        if slot < 0:
            expected_chunks.append(torch.zeros_like(seg))
        else:
            out_seg, _ = causal_conv1d_ref(
                seg.unsqueeze(0),
                weight,
                bias=bias,
                initial_states=(
                    ref_states[slot, :, : weight.shape[1] - 1].unsqueeze(0).clone()
                    if use_init
                    else None
                ),
                return_final_states=True,
                final_states_out=ref_states[slot, :, : weight.shape[1] - 1].unsqueeze(
                    0
                ),
                activation=kwargs["activation"],
            )
            expected_chunks.append(out_seg.squeeze(0))
        pos += length
    expected = (
        torch.cat(expected_chunks, dim=1)
        if expected_chunks
        else torch.empty_like(x_ref)
    )

    actual = flaggems_vllm.causal_conv1d_fn(*args, **kwargs)
    if actual.dtype == torch.float32:
        atol, rtol = 1e-3, 3e-4
    else:
        atol, rtol = 5e-2, 1e-2
    pos = 0
    for length, slot in zip(lengths, slots):
        if length == 0:
            continue
        if slot >= 0:
            seg_actual = actual[:, pos : pos + length]
            torch.testing.assert_close(
                seg_actual.cpu(),
                expected[:, pos : pos + length].cpu(),
                atol=atol,
                rtol=rtol,
            )
        pos += length
    torch.testing.assert_close(conv_states.cpu(), ref_states.cpu(), atol=0, rtol=0)
