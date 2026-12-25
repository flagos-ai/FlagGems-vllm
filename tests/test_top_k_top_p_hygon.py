"""Independent HCU correctness checks for Ascend-compatible positional filtering."""

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.runtime.backend._hygon.ops.top_k_top_p import top_k_top_p

pytestmark = [
    pytest.mark.top_k_top_p,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "hygon", reason="HCU-only implementation"
    ),
]


def positional_reference(logits, p=None, k=None):
    values, indices = logits.to(torch.float32).sort(
        dim=-1, descending=True, stable=True
    )
    ranks = torch.arange(logits.shape[1], device=logits.device)[None, :]
    keep = torch.ones_like(values, dtype=torch.bool)
    if k is not None:
        keep &= ranks < k[:, None]
    if p is not None:
        # Preserve the source reference's actual softmax operator and rounding.
        probs = values.masked_fill(~keep, -float("inf")).softmax(-1)
        keep &= (probs.cumsum(-1) - probs <= p[:, None]) | (ranks == 0)
        if k is None and bool((p == 1).all()):
            keep.fill_(True)
    result = torch.full_like(logits, -float("inf"))
    result.scatter_(
        1, indices, values.to(logits.dtype).masked_fill(~keep, -float("inf"))
    )
    return result


def assert_filter(actual, expected, original):
    assert actual.shape == expected.shape and actual.dtype == original.dtype
    assert not torch._C._is_alias_of(actual, original)
    assert torch.equal(torch.isneginf(actual), torch.isneginf(expected))
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    finite = torch.isfinite(expected)
    assert torch.equal(torch.signbit(actual[finite]), torch.signbit(expected[finite]))


@pytest.mark.parametrize("shape", [(1, 17), (4, 257), (2, 4096), (4, 8193)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["k", "p", "both"])
def test_hygon_filter(shape, dtype, mode):
    torch.manual_seed(42)
    logits = torch.randn(shape, device="cuda", dtype=dtype)
    before = logits.clone()
    p = torch.full((shape[0],), 0.90, device="cuda") if mode != "k" else None
    k = (
        torch.full((shape[0],), min(5, shape[1]), device="cuda", dtype=torch.int32)
        if mode != "p"
        else None
    )
    expected = positional_reference(logits, p, k)
    actual = top_k_top_p(
        logits, p, k, topk_len_override=min(5, shape[1]) if k is not None else None
    )
    assert_filter(actual, expected, logits)
    torch.testing.assert_close(logits, before, rtol=0, atol=0)


@pytest.mark.parametrize("p_value", [0.0, 0.5, 0.95, 1.0])
@pytest.mark.parametrize("kind", ["uniform", "masked", "peaked"])
def test_boundary_distributions(p_value, kind):
    torch.manual_seed(123)
    x = torch.randn((3, 1031), device="cuda")
    if kind == "uniform":
        x.zero_()
        x[:, 0] = -0.0
    elif kind == "masked":
        x[:, 7:] = -float("inf")
    else:
        x[:, 4] = 80.0
    p = torch.full((3,), p_value, device="cuda")
    assert_filter(top_k_top_p(x, p), positional_reference(x, p), x)


def test_per_row_parameters_and_strides():
    torch.manual_seed(2026)
    storage = torch.randn((6, 2054), device="cuda")
    x = storage[::2, 3::2]
    k = torch.tensor([1, 5, 20], device="cuda", dtype=torch.int64)
    p_storage = torch.tensor([0.0, 9.0, 0.6, 9.0, 1.0, 9.0], device="cuda")
    p = p_storage[::2]
    assert_filter(
        top_k_top_p(x, p, k, topk_len_override=20), positional_reference(x, p, k), x
    )
    assert_filter(top_k_top_p(x, p), positional_reference(x, p), x)


def test_dynamic_k_control():
    x = torch.randn((2, 4097), device="cuda")
    k = torch.tensor([7, 20], device="cuda", dtype=torch.int32)
    p = torch.full((2,), 0.95, device="cuda")
    assert_filter(top_k_top_p(x, p, k), positional_reference(x, p, k), x)
    with pytest.raises(ValueError):
        top_k_top_p(x, p, torch.tensor([0, 5], device="cuda", dtype=torch.int32))
    with pytest.raises(ValueError):
        top_k_top_p(
            x, p, torch.tensor([2**32 + 7, 20], device="cuda", dtype=torch.int64)
        )


def test_mixed_identity_nonfinite():
    x = torch.randn((3, 257), device="cuda")
    x[0, 1] = float("nan")
    x[1, 4] = float("inf")
    p = torch.tensor([1.0, 1.0, 0.9], device="cuda")
    assert_filter(top_k_top_p(x, p), positional_reference(x, p), x)


def test_large_full_sort_filter():
    torch.manual_seed(20260730 + 24)
    x = torch.randn((24, 129280), device="cuda") / 0.6
    p = torch.full((24,), 0.95, device="cuda")
    # Full matrix from the independent performance acceptance set.
    actual, expected = top_k_top_p(x, p), positional_reference(x, p)
    mismatch = (
        (torch.isneginf(actual) != torch.isneginf(expected)).float().mean().item()
    )
    assert mismatch <= 1e-3
    common = torch.isfinite(actual) & torch.isfinite(expected)
    torch.testing.assert_close(actual[common], expected[common], rtol=0, atol=0)


def test_empty_identity_and_api_errors():
    x = torch.empty((0, 257), device="cuda")
    assert top_k_top_p(x, torch.empty(0, device="cuda")).shape == x.shape
    x = torch.tensor([[3.0], [-0.0]], device="cuda")
    assert_filter(top_k_top_p(x, torch.zeros(2, device="cuda")), x, x)
    with pytest.raises(ValueError):
        top_k_top_p(x)
    with pytest.raises(ValueError):
        top_k_top_p(x, torch.ones(3, device="cuda"))
    with pytest.raises(NotImplementedError):
        top_k_top_p(x.to(torch.int64), torch.ones(2, device="cuda"))


def test_nonfinite_matches_ascend_positional_formula():
    x = torch.randn((3, 257), device="cuda")
    x[0, 1] = float("nan")
    x[1, 4] = float("inf")
    x[2].fill_(-float("inf"))
    p = torch.full((3,), 0.9, device="cuda")
    assert_filter(top_k_top_p(x, p), positional_reference(x, p), x)
    p.fill_(1.0)
    assert_filter(top_k_top_p(x, p), positional_reference(x, p), x)
    x = torch.randn((3, 4097), device="cuda")
    x[0, 1] = float("nan")
    x[1, 4] = float("inf")
    assert_filter(top_k_top_p(x, p), positional_reference(x, p), x)


def test_package_dispatch():
    assert flaggems_vllm.top_k_top_p is top_k_top_p


@pytest.mark.parametrize("shape", [(1, 256), (2, 4096), (4, 8192)])
@pytest.mark.parametrize("topk", [None, 5, 20])
def test_original_ascend_matrix(shape, topk):
    torch.manual_seed(42)
    x = torch.randn(shape, device="cuda")
    p = torch.full((shape[0],), 0.90, device="cuda")
    k = (
        None
        if topk is None
        else torch.full((shape[0],), topk, device="cuda", dtype=torch.int32)
    )
    assert_filter(
        top_k_top_p(x, p, k, topk_len_override=topk), positional_reference(x, p, k), x
    )


@pytest.mark.parametrize("vocab", [4097, 32768, 129280])
def test_large_vocab_mixed_p_and_adversarial(vocab):
    torch.manual_seed(20261217 + vocab)
    x = torch.randn((6, vocab), device="cuda", dtype=torch.float32) / 0.6
    p = torch.tensor([0.0, 1e-5, 0.5, 0.95, 0.99999, 1.0], device="cuda")
    actual, expected = top_k_top_p(x, p), positional_reference(x, p)
    mismatch = (
        (torch.isneginf(actual) != torch.isneginf(expected)).float().mean().item()
    )
    assert mismatch <= 1e-3
    common = torch.isfinite(actual) & torch.isfinite(expected)
    torch.testing.assert_close(actual[common], expected[common], rtol=0, atol=0)


def test_large_vocab_heavy_ties_and_cluster():
    # 10k identical values at the cutoff plus a 20k distinct micro-cluster
    x = torch.full((4, 129280), -5.0, device="cuda")
    x[:, :2000] = 2.0
    x[:, 2000:12000] = 0.0
    x[2, 2000:12000:2] = -0.0
    x[3, 2000:22000] = torch.linspace(0.0, 1e-4, 20000, device="cuda")
    p = torch.tensor([0.3, 0.7, 0.95, 0.99], device="cuda")
    actual, expected = top_k_top_p(x, p), positional_reference(x, p)
    mismatch = (
        (torch.isneginf(actual) != torch.isneginf(expected)).float().mean().item()
    )
    assert mismatch <= 1e-3
    common = torch.isfinite(actual) & torch.isfinite(expected)
    torch.testing.assert_close(actual[common], expected[common], rtol=0, atol=0)
    assert torch.equal(torch.signbit(actual[common]), torch.signbit(expected[common]))


def test_large_vocab_strided_fp16_bf16_and_nonfinite():
    for dt in (torch.float16, torch.bfloat16):
        torch.manual_seed(999)
        raw = torch.randn((6, 258560), device="cuda", dtype=dt)
        x = raw[::2, 1::2]
        p = torch.tensor([0.0, 0.95, 1.0], device="cuda")
        actual, expected = top_k_top_p(x, p), positional_reference(x, p)
        mismatch = (
            (torch.isneginf(actual) != torch.isneginf(expected)).float().mean().item()
        )
        assert mismatch <= 1e-3
        common = torch.isfinite(actual) & torch.isfinite(expected)
        torch.testing.assert_close(actual[common], expected[common], rtol=0, atol=0)

    x_nf = torch.randn((4, 129280), device="cuda")
    x_nf[0, 50000] = float("nan")
    x_nf[1, 70000] = float("inf")
    x_nf[2].fill_(-float("inf"))
    p_nf = torch.full((4,), 0.95, device="cuda")
    actual, expected = top_k_top_p(x_nf, p_nf), positional_reference(x_nf, p_nf)
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    mismatch = (
        (torch.isneginf(actual) != torch.isneginf(expected)).float().mean().item()
    )
    assert mismatch <= 1e-3


def test_large_vocab_small_k_pigeonhole_and_overflow():
    n = 129280
    torch.manual_seed(20261218)
    x = torch.randn((4, n), device="cuda") / 0.6
    k = torch.tensor([1, 5, 20, 64], device="cuda", dtype=torch.int32)
    p = torch.tensor([0.0, 0.5, 0.95, 1.0], device="cuda")
    assert_filter(
        top_k_top_p(x, p, k, topk_len_override=64), positional_reference(x, p, k), x
    )
    assert_filter(
        top_k_top_p(x, None, k, topk_len_override=64),
        positional_reference(x, None, k),
        x,
    )

    # Adversarial overflow: reverse-sorted, ascending-sorted, all-ties, 4k boundary ties
    x_ovf = torch.empty((4, n), device="cuda")
    x_ovf[0] = torch.arange(n, 0, -1, device="cuda", dtype=torch.float32) * 1e-3
    x_ovf[1] = torch.arange(0, n, 1, device="cuda", dtype=torch.float32) * 1e-3
    x_ovf[2] = 0.0
    x_ovf[2, ::2] = -0.0
    x_ovf[3] = -10.0
    x_ovf[3, 500:510] = 5.0
    x_ovf[3, 1000:5000] = 2.0
    k20 = torch.full((4,), 20, device="cuda", dtype=torch.int32)
    p4 = torch.tensor([0.95, 0.95, 0.5, 0.95], device="cuda")
    assert_filter(
        top_k_top_p(x_ovf, p4, k20, topk_len_override=20),
        positional_reference(x_ovf, p4, k20),
        x_ovf,
    )
    assert_filter(
        top_k_top_p(x_ovf, None, k20, topk_len_override=20),
        positional_reference(x_ovf, None, k20),
        x_ovf,
    )


@pytest.mark.parametrize("k_val", [1023, 1024, 2047, 2048])
def test_large_vocab_medium_k_up_to_2048(k_val):
    n = 129280
    torch.manual_seed(20261218 + k_val)
    x = torch.randn((4, n), device="cuda") / 0.6
    k = torch.full((4,), k_val, device="cuda", dtype=torch.int32)
    p = torch.full((4,), 0.95, device="cuda")
    assert_filter(
        top_k_top_p(x, p, k, topk_len_override=k_val), positional_reference(x, p, k), x
    )
    assert_filter(
        top_k_top_p(x, None, k, topk_len_override=k_val),
        positional_reference(x, None, k),
        x,
    )


def test_k_2048_adversarial_and_limit():
    n = 129280
    x = torch.full((4, n), -10.0, device="cuda")
    x[0] = 0.0
    x[0, ::2] = -0.0
    x[1, :500] = 5.0
    x[1, 500:10500] = 2.0
    x[2, :500] = 5.0
    x[2, 500:20500] = torch.linspace(0.0, 1e-4, 20000, device="cuda")
    x[3, 100:] = -float("inf")
    k = torch.full((4,), 2048, device="cuda", dtype=torch.int32)
    p = torch.tensor([0.5, 0.95, 0.95, 0.95], device="cuda")
    assert_filter(
        top_k_top_p(x, p, k, topk_len_override=2048), positional_reference(x, p, k), x
    )
    assert_filter(
        top_k_top_p(x, None, k, topk_len_override=2048),
        positional_reference(x, None, k),
        x,
    )
    with pytest.raises(ValueError):
        top_k_top_p(
            x[:2], p[:2], torch.full((2,), 2049, device="cuda", dtype=torch.int32)
        )
