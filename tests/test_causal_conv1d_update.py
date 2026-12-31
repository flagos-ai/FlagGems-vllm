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

"""Correctness coverage for the Ascend causal-conv1d-update (decode) kernel.

The kernel under test is the Ascend TLE-DSA port living in
``flaggems_vllm/runtime/backend/_ascend/ops/causal_conv1d_update.py`` and
exported as ``flaggems_vllm.causal_conv1d_update`` via the vendor op registrar.

Torch references live in this test module only. The production wrapper keeps
its vendor-port torch compute calls (dtype cast / contiguous) and is
exercised as-is.
"""

from itertools import accumulate

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
import flaggems_vllm  # noqa: E402

if flaggems_vllm.vendor_name == "ascend":
    pytest.importorskip("torch_npu")
import torch.nn.functional as F  # noqa: E402

from baseline import native_api  # noqa: E402

try:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (  # noqa: E402
        causal_conv1d_update as _vllm_causal_conv1d_update,
    )
except ImportError:
    _vllm_causal_conv1d_update = None

from .conftest import QUICK_MODE  # noqa: E402

_IS_ASCEND = (
    flaggems_vllm.vendor_name == "ascend"
    and hasattr(torch, "npu")
    and torch.npu.is_available()
)
_IS_HYGON = flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available()

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "enflame" and not _IS_ASCEND and not _IS_HYGON,
    reason="causal_conv1d_update requires an Ascend NPU or Hygon DCU",
)

device = "npu" if _IS_ASCEND else flaggems_vllm.device
PAD_SLOT_ID = -1

if QUICK_MODE:
    BATCH = [3]
    WITH_PADDING = [True]
    DIM = [2048 + 16]
    SEQS = [1]
    WIDTH = [3]
    HAS_BIAS = [True]
    SILU = [True]
    ITYPES = [torch.bfloat16]
else:
    BATCH = [3, 64]
    WITH_PADDING = [True, False]
    DIM = [2048 + 16, 4096]
    SEQS = [1, 3]
    WIDTH = [3, 4]
    HAS_BIAS = [False, True]
    SILU = [True]
    ITYPES = [torch.bfloat16]


def causal_conv1d_update_ref(
    x, conv_state, weight, bias=None, activation=None, cache_seqlens=None
):
    """Per-sequence torch reference; test-only, never imported by production.

    x: (batch, dim) or (batch, dim, seqlen)
    conv_state: (batch, dim, state_len), where state_len >= width - 1; updated
    in place by taking the last state_len columns of concat(conv_state, x).
    weight: (dim, width); bias: (dim,)
    """
    if activation not in [None, "silu", "swish"]:
        raise NotImplementedError("activation must be None, silu, or swish")
    dtype_in = x.dtype
    unsqueeze = x.dim() == 2
    if unsqueeze:
        x = x.unsqueeze(-1)
    batch, dim, seqlen = x.shape
    width = weight.shape[1]
    state_len = conv_state.shape[-1]
    assert conv_state.shape == (batch, dim, state_len)
    assert weight.shape == (dim, width)
    if cache_seqlens is None:
        x_new = torch.cat([conv_state, x], dim=-1).to(
            weight.dtype
        )  # (batch, dim, state_len + seqlen)
        conv_state.copy_(x_new[:, :, -state_len:])
    else:
        width_idx = torch.arange(
            -(width - 1), 0, dtype=torch.long, device=x.device
        ).unsqueeze(0) + cache_seqlens.unsqueeze(1)
        width_idx = (
            torch.remainder(width_idx, state_len).unsqueeze(1).expand(-1, dim, -1)
        )
        x_new = torch.cat([conv_state.gather(2, width_idx), x], dim=-1).to(weight.dtype)
        copy_idx = torch.arange(seqlen, dtype=torch.long, device=x.device).unsqueeze(
            0
        ) + cache_seqlens.unsqueeze(1)
        copy_idx = torch.remainder(copy_idx, state_len).unsqueeze(1).expand(-1, dim, -1)
        conv_state.scatter_(2, copy_idx, x)
    out = F.conv1d(x_new, weight.unsqueeze(1), bias, padding=0, groups=dim)[
        :, :, -seqlen:
    ]
    if unsqueeze:
        out = out.squeeze(-1)
    return (out if activation is None else F.silu(out)).to(dtype=dtype_in)


def _load_vllm_ascend_ref():
    """vllm-ascend's causal_conv1d_update: Ascend only.

    ``native_api`` resolves the platform's own API (AscendC on Ascend, vLLM
    elsewhere); this remains as the Ascend-specific fallback.
    """
    if flaggems_vllm.vendor_name != "ascend":
        return None
    try:
        from vllm_ascend.ops.causal_conv1d import causal_conv1d_update as native
    except Exception:  # ImportError, or an older tree that raises on import
        return None
    return native


VLLM_ASCEND_UPDATE = _load_vllm_ascend_ref()
# Platform-isolated: AscendC/vllm-ascend on Ascend, vLLM's own op elsewhere.
NATIVE_UPDATE, NATIVE_UPDATE_SOURCE = (
    native_api.causal_conv1d_update()
    if _IS_ASCEND or flaggems_vllm.vendor_name == "enflame"
    else (None, None)
)
REF_SOURCES = ["torch"] + (["native"] if NATIVE_UPDATE is not None else [])


@pytest.mark.causal_conv1d_update
@pytest.mark.skipif(
    not _IS_ASCEND and flaggems_vllm.vendor_name != "enflame",
    reason="causal_conv1d_update Ascend test requires an Ascend NPU",
)
@pytest.mark.parametrize("ref_source", REF_SOURCES)
@pytest.mark.parametrize("itype", ITYPES)
@pytest.mark.parametrize("silu_activation", SILU)
@pytest.mark.parametrize("has_bias", HAS_BIAS)
@pytest.mark.parametrize("seqlen", SEQS)
@pytest.mark.parametrize("width", WIDTH)
@pytest.mark.parametrize("dim", DIM)
@pytest.mark.parametrize("with_padding", WITH_PADDING)
@pytest.mark.parametrize("batch_size", BATCH)
def test_causal_conv1d_update_with_batch_gather(
    batch_size,
    with_padding,
    dim,
    width,
    seqlen,
    has_bias,
    silu_activation,
    itype,
    ref_source,
):
    rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (3e-3, 5e-3)
    if itype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2

    torch.manual_seed(0)

    padding = 5 if with_padding else 0
    padded_batch_size = batch_size + padding
    # total_entries = number of cache line
    total_entries = 10 * batch_size

    # x will be (batch, dim, seqlen) with contiguous along dim-axis. The
    # channel-last base is kept because vllm-ascend's native API infers the
    # feature dim from x.shape[-1] and therefore wants (batch, seqlen, dim).
    x_channel_last = torch.randn(
        padded_batch_size, seqlen, dim, device=device, dtype=itype
    )
    x = x_channel_last.transpose(1, 2)

    x_ref = x[:batch_size].clone()
    conv_state_indices = torch.randperm(total_entries)[:batch_size].to(
        dtype=torch.int32, device=device
    )
    padded_state_indices = torch.concat(
        [
            conv_state_indices,
            torch.as_tensor([PAD_SLOT_ID] * padding, dtype=torch.int32, device=device),
        ],
        dim=0,
    )

    # conv_state will be (cache_lines, dim, state_len)
    # with contiguous along dim-axis
    conv_state = torch.randn(
        total_entries, width - 1, dim, device=device, dtype=itype
    ).transpose(1, 2)

    weight = torch.randn(dim, width, device=device, dtype=itype)
    bias = torch.randn(dim, device=device, dtype=itype) if has_bias else None
    conv_state_ref = conv_state[conv_state_indices, :].detach().clone()
    activation = None if not silu_activation else "silu"
    # The kernel writes its result over x in place, so snapshot what the native
    # reference needs before the call.
    native_x = x_channel_last.clone() if ref_source == "native" else None
    native_state = conv_state.clone() if ref_source == "native" else None
    npu_out = flaggems_vllm.causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias,
        activation=activation,
        conv_state_indices=padded_state_indices,
        pad_slot_id=PAD_SLOT_ID,
    )

    if ref_source == "native":
        if NATIVE_UPDATE_SOURCE == "fla_npu.ops.ascendc":
            # AscendC kernel layouts: x [batch, seqlen, channels], weight
            # [width, channels], conv_state [cache, state_len, channels].
            # AscendC UPDATE does not recognize PAD_SLOT_ID (-1): a negative
            # null_block_id disables its null-block check and lets padded rows
            # index conv_state at -1. Reserve a non-negative dummy slot at the
            # end and remap PAD_SLOT_ID entries to it (matching vllm-ascend).
            null_block_id = total_entries
            native_states = torch.empty(
                (total_entries + 1, width - 1, dim),
                device=device,
                dtype=itype,
            )
            native_states[:total_entries].copy_(native_state.transpose(1, 2))
            native_states[null_block_id].zero_()
            native_state_indices = padded_state_indices.masked_fill(
                padded_state_indices == PAD_SLOT_ID, null_block_id
            )
            try:
                out_ref = NATIVE_UPDATE(
                    native_x,
                    native_states,
                    weight.transpose(0, 1).contiguous(),
                    bias,
                    activation=activation,
                    conv_state_indices=native_state_indices,
                    null_block_id=null_block_id,
                ).transpose(1, 2)[:batch_size]
            except RuntimeError as exc:
                pytest.skip(f"vendor causal_conv1d rejects this case: {exc}")
            native_state = native_states[:total_entries].transpose(1, 2)
        elif flaggems_vllm.vendor_name == "enflame":
            # vLLM's Triton update expects x as (batch, dim, seqlen) and skips
            # padded entries equal to null_block_id.
            out_ref = NATIVE_UPDATE(
                native_x.transpose(1, 2),
                native_state,
                weight,
                bias,
                activation=activation,
                conv_state_indices=padded_state_indices,
                null_block_id=PAD_SLOT_ID,
            )[:batch_size]
        else:
            out_ref = NATIVE_UPDATE(
                native_x,
                native_state,
                weight,
                bias,
                activation=activation,
                conv_state_indices=padded_state_indices,
            ).transpose(1, 2)[:batch_size]
        conv_state_ref = native_state[conv_state_indices, :].detach().clone()
    else:
        out_ref = causal_conv1d_update_ref(
            x_ref, conv_state_ref, weight, bias, activation=activation
        )

    npu_out = npu_out.cpu()
    out_ref = out_ref.cpu()

    # 1. mainline output matches the reference
    assert torch.allclose(npu_out[:batch_size], out_ref, rtol=rtol, atol=atol)

    # 2. in-place conv-state update matches the reference
    assert torch.allclose(
        conv_state[conv_state_indices].cpu(),
        conv_state_ref.cpu(),
        rtol=rtol,
        atol=atol,
    )


# ---------------------------------------------------------------------------
# Hygon DCU torch reference, workload matrix, and accuracy tests
# ---------------------------------------------------------------------------

# Case ID, requests, tokens/request (tuple for varlen), channels, width, dtype,
# channels_last layout.
UPDATE_CASES = (
    ("U01", 3, 1, 2064, 4, torch.bfloat16, True),
    ("U02", 64, 1, 4096, 4, torch.bfloat16, True),
    ("U03", 64, 3, 4096, 4, torch.bfloat16, True),
    ("U04", 1, 1, 1024, 3, torch.bfloat16, True),
    ("U05", 16, 1, 2048, 3, torch.bfloat16, True),
    ("U06", 128, 1, 10240, 4, torch.bfloat16, True),
    ("U07", 32, 1, 3072, 4, torch.float16, False),
    ("U08", 1, 1, 63, 2, torch.float32, False),
    ("U09", 5, 7, 257, 4, torch.float16, False),
    ("U10", 4, (1, 0, 1, 1), 1025, 3, torch.bfloat16, True),
    ("U11", 16, 2, 4096, 4, torch.bfloat16, True),
    ("U12", 16, 1, 4096, 4, torch.bfloat16, False),
    ("U13", 4, 1, 1024, 3, torch.bfloat16, True),
    ("U14", 64, 1, 8192, 4, torch.bfloat16, True),
)

_UPDATE_NO_BIAS = frozenset({"U13", "U14"})
_UPDATE_NO_ACTIVATION = frozenset({"U13"})

BENCHMARK_UPDATE_CASE_IDS = frozenset({"U02", "U03", "U06", "U07", "U11", "U12", "U14"})
BENCHMARK_UPDATE_CASES = tuple(
    case for case in UPDATE_CASES if case[0] in BENCHMARK_UPDATE_CASE_IDS
)


def make_update_case(case, target_device, *, accuracy=False):
    """Construct reproducible decode inputs and metadata for one case."""
    case_id, batch, step, dim, width, dtype, channels_last = case
    lengths = step if isinstance(step, tuple) else (step,) * batch
    generator = torch.Generator(device=target_device).manual_seed(42)

    def rand(*shape):
        return torch.randn(
            *shape, device=target_device, dtype=dtype, generator=generator
        )

    if isinstance(step, tuple):
        x = rand(sum(lengths), dim)
    else:
        x = (
            rand(batch, step, dim).transpose(1, 2)
            if channels_last
            else rand(batch, dim, step)
        )
        if step == 1:
            x = x.squeeze(-1)

    history = width + 1
    if channels_last:
        conv_state = rand(batch + 2, history, dim).transpose(1, 2)
    else:
        conv_state = rand(batch + 2, dim, history)
    weight = rand(dim, width)
    if not accuracy:
        weight = weight * 0.25
    bias = None if case_id in _UPDATE_NO_BIAS else rand(dim)
    activation = None if case_id in _UPDATE_NO_ACTIVATION else "silu"

    slots = list(range(batch, 0, -1))
    if accuracy and batch > 2:
        slots[-1] = -1

    conv_state_indices = torch.tensor(slots, device=target_device, dtype=torch.int32)
    starts = torch.tensor(
        [0, *accumulate(lengths)], device=target_device, dtype=torch.int32
    )
    kwargs = {
        "conv_state_indices": conv_state_indices,
        "activation": activation,
    }
    if isinstance(step, tuple):
        kwargs["query_start_loc"] = starts
    return (x, conv_state, weight, bias), kwargs, lengths, slots


def causal_conv1d_update_hygon_golden(
    x,
    conv_state,
    weight,
    bias=None,
    activation=None,
    conv_state_indices=None,
    query_start_loc=None,
    max_query_len=-1,
    null_block_id=-1,
):
    """Unified vLLM upstream Triton golden for Hygon causal_conv1d_update."""
    if _vllm_causal_conv1d_update is None:
        raise RuntimeError(
            "vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_update "
            "is required as the Hygon golden baseline"
        )
    return _vllm_causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias=bias,
        activation=activation,
        conv_state_indices=conv_state_indices,
        query_start_loc=query_start_loc,
        max_query_len=max_query_len,
        null_block_id=null_block_id,
    )


@pytest.mark.causal_conv1d_update
@pytest.mark.skipif(
    not _IS_HYGON, reason="causal_conv1d_update Hygon test requires Hygon DCU"
)
@pytest.mark.parametrize("version", ("v0", "v1", "v2"))
@pytest.mark.parametrize("case", UPDATE_CASES, ids=[case[0] for case in UPDATE_CASES])
def test_causal_conv1d_update_hygon_accuracy(case, version, monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    args, kwargs, lengths, slots = make_update_case(
        case, flaggems_vllm.device, accuracy=True
    )
    x, conv_state, weight, bias = args
    ref_state = conv_state.clone()
    golden_kwargs = {
        "activation": kwargs["activation"],
        "conv_state_indices": kwargs.get("conv_state_indices"),
        "query_start_loc": kwargs.get("query_start_loc"),
        "max_query_len": max(lengths) if "query_start_loc" in kwargs else -1,
    }
    expected = causal_conv1d_update_hygon_golden(
        x.clone(),
        ref_state,
        weight,
        bias,
        **golden_kwargs,
    )
    actual = flaggems_vllm.causal_conv1d_update(*args, **kwargs)
    if actual.dtype == torch.float32:
        atol, rtol = 1e-3, 3e-4
    else:
        atol, rtol = 5e-2, 1e-2

    if "query_start_loc" in kwargs:
        pos = 0
        for length, slot in zip(lengths, slots):
            if length == 0:
                continue
            seg_actual = actual[pos : pos + length]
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
                    expected[pos : pos + length].cpu(),
                    atol=atol,
                    rtol=rtol,
                )
            pos += length
    else:
        for req_idx, slot in enumerate(slots):
            seg_actual = actual[req_idx]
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
                    expected[req_idx].cpu(),
                    atol=atol,
                    rtol=rtol,
                )
    torch.testing.assert_close(conv_state.cpu(), ref_state.cpu(), atol=0, rtol=0)
