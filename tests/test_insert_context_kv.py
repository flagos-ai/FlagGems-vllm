# SPDX-License-Identifier: Apache-2.0
"""Accelerator accuracy tests for DSpark context insertion."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import flaggems_vllm
from baseline.insert_context_kv import HEAD_DIM, cpu_insert_context_kv, make_case


@pytest.mark.insert_context_kv
@pytest.mark.parametrize("cache_format", ["bf16", "fp8", "v4", "v41"])
@pytest.mark.parametrize(
    "tokens,quadrant,padding", [(0, True, 16), (17, True, 0), (65, False, 16)]
)
def test_insert_context_kv_matches_full_backing(
    cache_format, tokens, quadrant, padding
):
    case = make_case(
        cache_format, tokens=tokens, quadrant=quadrant, padding=padding, skip_slots=True
    )
    expected = cpu_insert_context_kv(case)
    actual = case.to(flaggems_vllm.device)
    cache_pointer = actual.k_cache.data_ptr()
    for _ in range(2):
        assert flaggems_vllm.insert_context_kv(*actual.arguments()) is None
        assert actual.k_cache.data_ptr() == cache_pointer
        torch.testing.assert_close(actual.backing.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(actual.kv.cpu(), case.kv, rtol=0, atol=0)


@pytest.mark.insert_context_kv
@pytest.mark.parametrize("bad", ["dtype", "shape", "stride", "cache_width", "scale"])
def test_insert_context_kv_rejects_bad_metadata(bad):
    case = make_case("fp8" if bad == "scale" else "bf16")
    args = list(case.to(flaggems_vllm.device).arguments())
    if bad == "dtype":
        args[2] = args[2].int()
    elif bad == "shape":
        args[3] = args[3][:1]
    elif bad == "stride":
        args[4] = args[4].T.contiguous().T
    elif bad == "cache_width":
        args[1] = args[1][..., :-1]
    else:
        args[6] = None
    with pytest.raises(NotImplementedError):
        flaggems_vllm.insert_context_kv(*args)


@pytest.mark.insert_context_kv
def test_insert_context_kv_all_negative_slots_do_not_read_positions():
    case = make_case("v4")
    case.slot_mapping.fill_(-1)
    case.position_ids.fill_(-999)
    actual = case.to(flaggems_vllm.device)
    flaggems_vllm.insert_context_kv(*actual.arguments())
    torch.testing.assert_close(actual.backing.cpu(), case.backing, rtol=0, atol=0)


@pytest.mark.insert_context_kv
@pytest.mark.parametrize("cache_format", ["v4", "v41"])
def test_insert_context_kv_ue8m0_boundary(cache_format):
    case = make_case(cache_format, tokens=1, quadrant=True)
    case.slot_mapping.zero_()
    case.kv.zero_()
    group_size = 64 if cache_format == "v4" else 32
    case.kv[0, 0] = 448
    case.kv[0, group_size] = 450
    expected = cpu_insert_context_kv(case)
    scales = case.cache_block_size * 576 if cache_format == "v4" else 512
    assert expected[0, scales : scales + 2].tolist() == [127, 128]
    actual = case.to(flaggems_vllm.device)
    flaggems_vllm.insert_context_kv(*actual.arguments())
    torch.testing.assert_close(actual.backing.cpu(), expected, rtol=0, atol=0)


@pytest.mark.insert_context_kv
def test_insert_context_kv_fp8_clamps_nan_from_reciprocal_overflow():
    case = make_case("fp8", tokens=1, quadrant=True)
    case.kv.zero_()
    case.slot_mapping.zero_()
    case.fp8_scale.fill_(1.0e-40)
    actual = case.to(flaggems_vllm.device)
    flaggems_vllm.insert_context_kv(*actual.arguments())
    expected = case.backing.clone()
    expected[0, :HEAD_DIM] = 0xFE
    torch.testing.assert_close(actual.backing.cpu(), expected, rtol=0, atol=0)


@pytest.mark.insert_context_kv
def test_insert_context_kv_fp8_reciprocal_rounds_before_quantization():
    case = make_case("fp8", tokens=1, quadrant=True)
    case.kv.zero_()
    case.kv[0, 448] = 1
    case.slot_mapping.zero_()
    midpoint_input = torch.tensor(0x3A333333, dtype=torch.int32).view(torch.float32)
    case.cos_sin_cache[:, 0] = midpoint_input
    expected = cpu_insert_context_kv(case)
    assert expected[0, 448].item() == 0
    actual = case.to(flaggems_vllm.device)
    flaggems_vllm.insert_context_kv(*actual.arguments())
    torch.testing.assert_close(actual.backing.cpu(), expected, rtol=0, atol=0)


@pytest.mark.insert_context_kv
def test_insert_context_kv_fp8_subnormal_reciprocal():
    case = make_case("fp8", tokens=1, quadrant=True)
    case.kv.zero_()
    case.kv[0, 0] = 2.0**127
    case.slot_mapping.zero_()
    case.fp8_scale.fill_(2.0**127)

    def cpu_reference():
        # Reproduce hosts that flush subnormal FP32 reciprocals to zero.
        # The floating-point mode is local to this worker thread.
        torch.set_flush_denormal(True)
        return cpu_insert_context_kv(case)

    with ThreadPoolExecutor(max_workers=1) as executor:
        expected = executor.submit(cpu_reference).result()
    assert expected[0, 0].item() == 0x38
    actual = case.to(flaggems_vllm.device)
    flaggems_vllm.insert_context_kv(*actual.arguments())
    torch.testing.assert_close(actual.backing.cpu(), expected, rtol=0, atol=0)


@pytest.mark.insert_context_kv
def test_insert_context_kv_mxfp8_rotary_overflow():
    case = make_case("v41", tokens=1)
    case.kv.fill_(1)
    case.kv[0, 448:450] = torch.finfo(torch.bfloat16).max
    case.cos_sin_cache.fill_(1)
    case.slot_mapping.zero_()
    expected = cpu_insert_context_kv(case)
    assert expected[0, 449] == 0xFE
    assert expected[0, 526] == 255
    actual = case.to(flaggems_vllm.device)
    flaggems_vllm.insert_context_kv(*actual.arguments())
    torch.testing.assert_close(actual.backing.cpu(), expected, rtol=0, atol=0)
