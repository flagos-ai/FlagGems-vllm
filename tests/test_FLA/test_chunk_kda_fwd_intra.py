# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch
import torch.nn.functional as F

import flaggems_vllm as gems
from flaggems_vllm import runtime


def make_inputs(b, t, h, hv, k, dtype, chunk_size, lengths=None, seed=42):
    generator = torch.Generator().manual_seed(seed)
    q, key = (
        F.normalize(torch.rand((b, t, h, k), generator=generator), dim=-1).to(dtype)
        for _ in range(2)
    )
    g = -0.7 * torch.rand((b, t, hv, k), generator=generator)
    beta = torch.rand((b, t, hv), generator=generator)
    spans = [(i, 0, t) for i in range(b)]
    if lengths is not None:
        spans = [
            (0, sum(lengths[:i]), sum(lengths[: i + 1])) for i in range(len(lengths))
        ]
    for ib, start, end in spans:
        for begin in range(start, end, chunk_size):
            sl = slice(begin, min(end, begin + chunk_size))
            g[ib, sl] = g[ib, sl].cumsum(0)
    args = tuple(x.to(gems.device).contiguous() for x in (q, key, g, beta))
    kwargs = dict(scale=1 / math.sqrt(k), chunk_size=chunk_size)
    if lengths is not None:
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        kwargs["cu_seqlens"] = torch.tensor(
            offsets, device=gems.device, dtype=torch.int64
        )
        kwargs["chunk_indices"] = torch.tensor(
            [
                (i, c)
                for i, n in enumerate(lengths)
                for c in range(math.ceil(n / chunk_size))
            ],
            device=gems.device,
            dtype=torch.int64,
        ).reshape(-1, 2)
    return args, kwargs


def reference_tiles(args, kwargs, output, sampled=False):
    q, k, g, beta = args
    b, t, h, _ = q.shape
    hv, bt = g.shape[2], kwargs["chunk_size"]
    lengths = kwargs.get("cu_seqlens")
    if lengths is None:
        spans = [(i, 0, t) for i in range(b)]
    else:
        offsets = lengths.cpu().tolist()
        spans = [(0, a, z) for a, z in zip(offsets, offsets[1:])]
    chunks = [
        (ib, begin, min(end, begin + bt))
        for ib, start, end in spans
        for begin in range(start, end, bt)
    ]
    if sampled and chunks:
        chunks = [chunks[i] for i in sorted({0, len(chunks) // 2, len(chunks) - 1})]
    heads = sorted({0, hv // 2, hv - 1}) if sampled else range(hv)
    for ib, begin, end in chunks:
        size = end - begin
        causal = torch.ones((size, size), dtype=torch.bool).tril()
        strict = causal.tril(-1)
        for i in heads:
            sl = slice(begin, end)
            qh = i // (hv // h)
            qs = q[ib, sl, qh].cpu().double()
            ks = k[ib, sl, qh].cpu().double()
            gs = g[ib, sl, i].cpu().double()
            bs = beta[ib, sl, i].cpu().double()
            delta = gs[:, None, :] - gs[None, :, :]
            gate = torch.exp2(torch.where(causal[:, :, None], delta, 0.0))
            aq = torch.where(
                causal,
                (qs[:, None] * ks[None, :] * gate).sum(-1) * kwargs["scale"],
                0.0,
            )
            raw = torch.where(
                strict, (ks[:, None] * ks[None, :] * gate).sum(-1) * bs[:, None], 0.0
            )
            eye = torch.eye(size, dtype=torch.float64)
            inv = torch.linalg.solve_triangular(
                eye + raw, eye, upper=False, unitriangular=True
            )
            for got, expected in zip(output, (aq, inv)):
                actual = got[ib, sl, i, :size].cpu().float()
                torch.testing.assert_close(
                    actual, expected.to(got.dtype).float(), atol=0.003, rtol=0.03
                )
                assert torch.count_nonzero(got[ib, sl, i, size:]).item() == 0


@pytest.mark.chunk_kda_fwd_intra
@pytest.mark.parametrize(
    "case",
    [
        (1, 64, 1, 1, 64, 64, None),
        (2, 128, 2, 2, 128, 64, None),
        (1, 128, 2, 4, 256, 64, None),
        (1, 192, 2, 2, 128, 64, [64, 128]),
        (1, 149, 2, 4, 128, 64, [31, 65, 53]),
        (1, 65, 1, 1, 60, 32, None),
        (1, 0, 1, 1, 64, 64, None),
    ],
)
@torch.inference_mode()
def test_intra_reference(case, caplog):
    from tests import accuracy_utils as utils

    b, t, h, hv, k, bt, lengths = case
    args, kwargs = make_inputs(b, t, h, hv, k, torch.bfloat16, bt, lengths)
    copies = [x.clone() for x in args]
    entry = gems.chunk_kda_fwd_intra
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(entry)):
        actual = entry(*args, **kwargs)
    assert f"{utils.gems_log_prefix(entry)} CHUNK_KDA_FWD_INTRA" in caplog.messages
    for out in actual:
        assert out.shape == (b, t, hv, bt) and out.dtype == args[0].dtype
        assert torch.isfinite(out).all()
    if t:
        assert actual[0].data_ptr() != actual[1].data_ptr()
        reference_tiles(args, kwargs, actual)
        repeated = gems.chunk_kda_fwd_intra(*args, **kwargs)
        for a, c in zip(actual, repeated):
            torch.testing.assert_close(a, c, atol=0, rtol=0)
    for a, c in zip(args, copies):
        torch.testing.assert_close(a, c, atol=0, rtol=0)


@pytest.mark.chunk_kda_fwd_intra
@pytest.mark.parametrize("lengths", [[31, 65, 53], [64, 128], [64]])
@torch.inference_mode()
def test_intra_builds_packed_indices(lengths):
    args, kwargs = make_inputs(1, sum(lengths), 2, 4, 128, torch.bfloat16, 64, lengths)
    kwargs.pop("chunk_indices")
    actual = gems.chunk_kda_fwd_intra(*args, **kwargs)
    for out in actual:
        assert out.shape == (1, sum(lengths), 4, 64)
    reference_tiles(args, kwargs, actual)
    repeated = gems.chunk_kda_fwd_intra(*args, **kwargs)
    for a, c in zip(actual, repeated):
        torch.testing.assert_close(a, c, atol=0, rtol=0)


@pytest.mark.chunk_kda_fwd_intra
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_intra_large_gate(dtype, score_profiles):
    args, kwargs = make_inputs(1, 64, 1, 1, 64, dtype, 64)
    args[2].mul_(50)
    actual = gems.chunk_kda_fwd_intra(*args, **kwargs)
    if dtype != torch.bfloat16:
        assert not score_profiles  # Non-BF16 uses the portable path.
    for out in actual:
        assert torch.isfinite(out).all()
    reference_tiles(args, kwargs, actual)


@pytest.mark.chunk_kda_fwd_intra
@torch.inference_mode()
def test_intra_invalid_shape():
    args, kwargs = make_inputs(1, 64, 2, 2, 64, torch.bfloat16, 64)
    with pytest.raises(ValueError, match="HV"):
        gems.chunk_kda_fwd_intra(args[0], args[1], args[2][:, :, :1], args[3], **kwargs)
    with pytest.raises(NotImplementedError, match="contiguous"):
        gems.chunk_kda_fwd_intra(*(x[..., ::2] for x in args[:3]), args[3], **kwargs)


@pytest.fixture
def score_profiles(monkeypatch):
    """Capture the selected YAML profile through the public runtime accessor."""
    profiles = []
    get_tuned_config = runtime.get_tuned_config

    def capture(op_name):
        configs = get_tuned_config(op_name)
        if op_name.startswith("chunk_kda_intra_score_"):
            config = configs[0]
            profiles.append((config.kwargs["BK"], config.num_warps, config.num_stages))
        return configs

    monkeypatch.setattr(runtime, "get_tuned_config", capture)
    return profiles


@pytest.mark.chunk_kda_fwd_intra
@pytest.mark.skipif(
    gems.vendor_name not in ("metax", "hygon", "mthreads", "thead"),
    reason="GPU specialized path",
)
@pytest.mark.parametrize(
    "chunk_size,k,lengths,beta",
    [
        (64, 128, [31, 65, 53], 1.0),
        (32, 60, [31, 65, 64], 1.0),
        (32, 60, [1, 32, 33], 0.01),
        (64, 256, [63, 1, 65], 0.01),
    ],
)
@torch.inference_mode()
def test_gpu_grouped_packed_fast_path(
    score_profiles, caplog, chunk_size, k, lengths, beta
):
    from tests import accuracy_utils as utils

    args, kwargs = make_inputs(
        1, sum(lengths), 2, 4, k, torch.bfloat16, chunk_size, lengths
    )
    # Exercise automatic metadata construction and both inverse norm branches.
    kwargs.pop("chunk_indices")
    args[3].fill_(beta)
    entry = gems.chunk_kda_fwd_intra
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(entry)):
        actual = entry(*args, **kwargs)
    assert f"{utils.gems_log_prefix(entry)} CHUNK_KDA_FWD_INTRA" in caplog.messages
    # Only the GPU score path reads these profiles; the portable path does not.
    assert len(score_profiles) == 1
    for out in actual:
        assert out.dtype == torch.bfloat16
        assert torch.isfinite(out).all()
    reference_tiles(args, kwargs, actual)


@pytest.mark.chunk_kda_fwd_intra
@pytest.mark.skipif(
    gems.vendor_name not in ("hygon", "mthreads", "thead"),
    reason="GPU backend score profiles",
)
@pytest.mark.parametrize(
    "dk,chunk,work,expected",
    [
        (60, 32, 128, ((64, 4), (64, 8), (64, 8))),
        (64, 64, 128, ((64, 4), (64, 8), (64, 4))),
        (128, 32, 128, ((128, 4), (64, 8), (64, 8))),
        (128, 64, 4096, ((128, 4), (64, 8), (128, 8))),
        (128, 64, 4097, ((128, 4), (64, 8), (128, 4))),
        (256, 64, 128, ((128, 4), (64, 8), (64, 4))),
    ],
)
@torch.inference_mode()
def test_gpu_score_launch_profiles(score_profiles, dk, chunk, work, expected):
    # B=HV=1 makes T equal to the launch policy's work parameter (B*T*HV).
    # Use non-fallback workloads and test both sides of the T-Head threshold.
    args, kwargs = make_inputs(1, work, 1, 1, dk, torch.bfloat16, chunk)
    actual = gems.chunk_kda_fwd_intra(*args, **kwargs)
    vendor_index = ("hygon", "mthreads", "thead").index(gems.vendor_name)
    assert score_profiles == [(*expected[vendor_index], 1)]
    reference_tiles(args, kwargs, actual, sampled=True)
