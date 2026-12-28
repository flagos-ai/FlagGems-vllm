# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Gate activation and chunk-local prefix-sum numerical boundaries."""

import math

import pytest
import torch
import torch.nn.functional as F

import flaggems_vllm
from flaggems_vllm import fused_kda_gate_chunk_cumsum

from .conftest import QUICK_MODE

DTYPES = [torch.float16, torch.float32]
if flaggems_vllm.runtime.device.support_bf16:
    DTYPES.append(torch.bfloat16)
CASES = [
    ((1, 1, 4, 128), None, 64),
    ((2, 65, 3, 80), None, 64),
    ((1, 129, 4, 128), (64, 65), 64),
]
if not QUICK_MODE:
    CASES += [
        ((1, 64, 4, 128), None, 64),
        ((1, 193, 4, 128), (1, 63, 64, 65), 64),
        ((1, 97, 4, 128), (32, 65), 32),
        ((1, 257, 4, 128), (257,), 128),
    ]


def make_inputs(shape, lengths=None, chunk_size=64, dtype=torch.float32, bias=True):
    B, T, H, D = shape
    torch.manual_seed(42)
    g = torch.randn(shape).to(device=flaggems_vllm.device, dtype=dtype).contiguous()
    A = (torch.randn(H) * 0.3 - 1).to(g.device)
    kwargs = dict(
        g_bias=(torch.randn(H * D) * 0.2).to(g.device) if bias else None,
        chunk_size=chunk_size,
    )
    if lengths is not None:
        assert B == 1 and sum(lengths) == T
        boundaries, pairs = [0], []
        for sequence, length in enumerate(lengths):
            boundaries.append(boundaries[-1] + length)
            pairs.extend(
                (sequence, chunk)
                for chunk in range((length + chunk_size - 1) // chunk_size)
            )
        kwargs["cu_seqlens"] = torch.tensor(
            boundaries, dtype=torch.int64, device=g.device
        )
        kwargs["chunk_indices"] = torch.tensor(
            pairs, dtype=torch.int64, device=g.device
        ).reshape(-1, 2)
    return (g, A), kwargs


def reference(
    g,
    A,
    g_bias=None,
    chunk_size=64,
    safe_gate=False,
    lower_bound=-5.0,
    beta=1.0,
    threshold=20.0,
    cu_seqlens=None,
    chunk_indices=None,
    output_dtype=torch.float32,
):
    raw = g.cpu().float()
    B, T, H, D = raw.shape
    scale = A.cpu().float().view(1, 1, H, 1).exp()
    bias = g_bias.cpu().float().view(1, 1, H, D) if g_bias is not None else 0
    y = torch.empty_like(raw)
    boundaries = cu_seqlens.cpu().tolist() if cu_seqlens is not None else [0, T]
    triangle = torch.ones(chunk_size, chunk_size).tril()
    for begin, end in zip(boundaries, boundaries[1:]):
        for start in range(begin, end, chunk_size):
            stop = min(start + chunk_size, end)
            tile = torch.zeros(B, chunk_size, H, D)
            tile[:, : stop - start] = raw[:, start:stop]
            x = tile + bias
            gate = (
                lower_bound * torch.sigmoid(scale * x)
                if safe_gate
                else -scale * F.softplus(x, beta=beta, threshold=threshold)
            )
            # Independent matrix definition also preserves upstream 0*NaN/Inf
            # behavior for future and padded rows of a logical chunk.
            prefix = torch.einsum("ij,bjhd->bihd", triangle, gate)
            y[:, start:stop] = prefix[:, : stop - start] / math.log(2.0)
    return y.to(output_dtype or g.dtype)


def check(args, kwargs):
    expected = reference(*args, **kwargs)
    actual = fused_kda_gate_chunk_cumsum(*args, **kwargs)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.device == args[0].device
    tolerance = (
        1e-4
        if actual.dtype == torch.float32
        else (2e-3 if actual.dtype == torch.float16 else 1e-2)
    )
    torch.testing.assert_close(
        actual.cpu(),
        expected,
        rtol=tolerance,
        atol=1e-5 if actual.dtype == torch.float32 else tolerance,
        equal_nan=True,
    )


@pytest.mark.fused_kda_gate_chunk_cumsum
@pytest.mark.parametrize("shape,lengths,chunk_size", CASES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "safe_gate,has_bias", [(False, False), (False, True), (True, False), (True, True)]
)
def test_fused_kda_gate_chunk_cumsum(
    shape, lengths, chunk_size, dtype, safe_gate, has_bias
):
    args, kwargs = make_inputs(shape, lengths, chunk_size, dtype, has_bias)
    check(args, dict(kwargs, safe_gate=safe_gate))


@pytest.mark.fused_kda_gate_chunk_cumsum
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("safe_gate", [False, True])
@pytest.mark.parametrize("use_indices", [False, True])
def test_sequence_boundaries_and_optional_indices(index_dtype, safe_gate, use_indices):
    args, kwargs = make_inputs((1, 65, 2, 80), (0, 1, 0, 64))
    kwargs["cu_seqlens"] = kwargs["cu_seqlens"].to(index_dtype)
    kwargs["chunk_indices"] = (
        kwargs["chunk_indices"].to(index_dtype) if use_indices else None
    )
    check(args, dict(kwargs, safe_gate=safe_gate))


@pytest.mark.fused_kda_gate_chunk_cumsum
@pytest.mark.parametrize("safe_gate", [False, True])
@pytest.mark.parametrize("output_dtype", [None, *DTYPES])
def test_output_dtype(safe_gate, output_dtype):
    args, kwargs = make_inputs((1, 65, 2, 80), (1, 64), dtype=torch.float16)
    check(args, dict(kwargs, output_dtype=output_dtype, safe_gate=safe_gate))


@pytest.mark.fused_kda_gate_chunk_cumsum
@pytest.mark.parametrize(
    "safe_gate,beta,threshold,lower_bound",
    [
        (False, 0.5, 5.0, -5.0),
        (False, 2.0, 10.0, -5.0),
        (True, 1.0, 20.0, -2.0),
        (True, 1.0, 20.0, 0.0),
    ],
)
def test_scalar_parameters(safe_gate, beta, threshold, lower_bound):
    args, kwargs = make_inputs((1, 65, 2, 80), (1, 64), bias=False)
    values = torch.tensor(
        [
            -1000.0,
            0.0,
            (threshold - 1e-3) / beta,
            threshold / beta,
            (threshold + 1e-3) / beta,
            1000.0,
        ],
        device=args[0].device,
    )
    count = args[0].numel()
    args[0].copy_(values.repeat((count + 5) // 6)[:count].view(args[0].shape))
    check(
        args,
        dict(
            kwargs,
            safe_gate=safe_gate,
            beta=beta,
            threshold=threshold,
            lower_bound=lower_bound,
        ),
    )


@pytest.mark.fused_kda_gate_chunk_cumsum
@pytest.mark.parametrize("safe_gate", [False, True])
@pytest.mark.parametrize("parameter", ["g", "A", "bias"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_values_and_padded_rows(safe_gate, parameter, value):
    args, kwargs = make_inputs((1, 2, 2, 4), (2,))
    if parameter == "g":
        args[0][0, 1, 0, 0] = value
    elif parameter == "A":
        args[1][0] = value
    else:
        kwargs["g_bias"][0] = value
    check(args, dict(kwargs, safe_gate=safe_gate))


@pytest.mark.fused_kda_gate_chunk_cumsum
@pytest.mark.parametrize("shape", [(0, 65, 4, 128), (1, 0, 4, 128)])
def test_empty(shape):
    args, kwargs = make_inputs(shape)
    check(args, kwargs)


@pytest.mark.fused_kda_gate_chunk_cumsum
@pytest.mark.parametrize("safe_gate", [False, True])
def test_many_short_packed_sequences(safe_gate):
    # Covers compact automatic metadata, repeated prefixes and partial chunks.
    lengths = tuple([0, 1, 63, 64] * 32)
    args, kwargs = make_inputs((1, sum(lengths), 2, 80), lengths)
    kwargs["chunk_indices"] = None
    check(args, dict(kwargs, safe_gate=safe_gate))
