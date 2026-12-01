# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_vllm

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon" or not torch.cuda.is_available(),
    reason="requires the Hygon Lightning Attention operators",
)


def strided_input(shape, dtype):
    # Retain a genuine inner stride when transferring test values to the device.
    backing = torch.randn(*shape[:-1], shape[-1] * 2, dtype=dtype, device="cuda")
    return backing[..., ::2].mul_(0.125)


def prefill_reference(q, k, v, slopes, initial):
    q, k, v = (tensor.cpu().double() for tensor in (q, k, v))
    b, h, t, d = q.shape
    e = v.shape[-1]
    decay = torch.exp(-slopes.cpu().double().reshape(1, h, 1, 1))
    state = torch.zeros(b, h, d, e, dtype=torch.float64)
    if initial is not None:
        state.copy_(initial.cpu())
    y = torch.empty(b, h, t, e, dtype=torch.float64)
    snapshots = [state]
    for start in range(0, t, 256):
        length = min(t - start, 256)
        contribution = torch.zeros_like(state)
        for pos in range(length):
            i = start + pos
            contribution = (
                decay * contribution + k[:, :, i, :, None] * v[:, :, i, None, :]
            )
            current = contribution + decay.pow(pos) * state
            y[:, :, i] = (q[:, :, i, None, :] @ current).squeeze(-2)
        state = decay.pow(length) * state + contribution
        snapshots.append(state)
    return y, torch.stack(snapshots, dim=2)


def assert_relative_l2(actual, expected, tolerance):
    assert actual.shape == expected.shape
    if expected.numel():
        error = (actual.cpu().double() - expected).norm()
        assert error / expected.norm().clamp_min(1e-12) <= tolerance


@pytest.mark.lightning_attention
@pytest.mark.parametrize(
    "tokens,d,e,dtype,history_dtype",
    [
        (0, 64, 37, torch.float32, None),
        (0, 128, 33, torch.float16, torch.bfloat16),
        (7, 64, 37, torch.float16, None),
        (17, 128, 33, torch.bfloat16, torch.float32),
        (257, 64, 37, torch.float32, torch.bfloat16),
        (2049, 64, 37, torch.float32, torch.bfloat16),
    ],
)
def test_lightning_attention_prefill(tokens, d, e, dtype, history_dtype):
    torch.manual_seed(139)
    b, h = 2, 2
    q = strided_input((b, h, tokens, d), dtype)
    k = strided_input((b, h, tokens, d), dtype)
    v = strided_input((b, h, tokens, e), dtype)
    slopes = torch.tensor([0.0, 0.017], device="cuda")
    initial = None
    if history_dtype is not None:
        initial = strided_input((b, h, d, e), history_dtype)
    saved = None if initial is None else initial.clone()
    expected, snapshots = prefill_reference(q, k, v, slopes, initial)
    out, history = flaggems_vllm.lightning_attention(
        q, k, v, slopes, kv_history=initial
    )
    assert out.dtype == dtype and history.dtype == torch.float32
    assert_relative_l2(out, expected, 0.003)
    assert history.shape == snapshots.shape
    for actual, target in zip(history.unbind(2), snapshots.unbind(2)):
        assert_relative_l2(actual, target, 0.003)
    if saved is not None:
        assert torch.equal(initial, saved)


@pytest.mark.linear_decode_forward_triton
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_lightning_attention_decode_padding_and_strides(dtype):
    torch.manual_seed(239)
    b, h, d = 3, 2, 37
    q, k, v = (strided_input((b, h, 1, d), dtype) for _ in range(3))
    cache = strided_input((7, h, d, d), torch.bfloat16)
    slopes = torch.tensor([0.0, 1.0, 0.023, 1.0], device="cuda")[::2]
    slots = torch.tensor([5, 0, -1, 0, 1, 0], device="cuda", dtype=torch.int64)[::2]
    expected_state = cache.cpu()
    decay = torch.exp(-slopes.cpu().double()).view(h, 1, 1)
    qc, kc, vc = (x.cpu().double()[:, :, 0] for x in (q, k, v))
    for _ in range(3):
        before = cache.cpu()
        output = flaggems_vllm.linear_decode_forward_triton(
            q, k, v, cache, slopes, slots
        )
        assert output.shape == (b, h * d) and output.dtype == dtype
        for sequence, slot in ((0, 5), (2, 1)):
            state = decay * expected_state[slot].double()
            state += kc[sequence, :, :, None] * vc[sequence, :, None, :]
            expected_state[slot] = state.to(cache.dtype)
            target = (qc[sequence, :, None, :] @ state).reshape(-1)
            assert_relative_l2(output[sequence], target, 0.008)
            assert_relative_l2(cache[slot], expected_state[slot].double(), 0.008)
        # vLLM leaves the padding sequence's output unspecified.
        for slot in (0, 2, 3, 4, 6):
            assert torch.equal(cache[slot].cpu(), before[slot])


@pytest.mark.linear_decode_forward_triton
def test_lightning_attention_decode_empty_and_invalid():
    q = torch.empty(0, 2, 1, 32, device="cuda")
    cache = torch.zeros(4, 2, 32, 32, device="cuda")
    slopes = torch.ones(2, device="cuda")
    slots = torch.empty(0, device="cuda", dtype=torch.int32)
    output = flaggems_vllm.linear_decode_forward_triton(q, q, q, cache, slopes, slots)
    assert output.shape == (0, 64) and torch.count_nonzero(cache) == 0
    with pytest.raises((ValueError, TypeError)):
        flaggems_vllm.linear_decode_forward_triton(
            q, q, q, cache, slopes, slots.float()
        )
    with pytest.raises((ValueError, NotImplementedError)):
        flaggems_vllm.lightning_attention(q, q, q, slopes)
