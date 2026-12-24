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

"""Accuracy and interface tests for grouped_matmul against a torch reference.

The reference multiplies every group in FP32 with torch and casts back to the
input dtype. ``torch.nn.functional.grouped_mm`` is not used as the oracle: on
the DTK build it is a per-group fallback that showed rare mismatches itself.
It stays the performance baseline in the benchmark.

Both the Ascend and Hygon backends behind ``flaggems_vllm.grouped_matmul`` are
covered for ``v0`` (standard Triton) and ``v1`` (FlagTree TLE / Ascend compile
hint with CANN fallback).

The 143 cases are the acceptance set of the optimization work: 30 historical
cases (15 shapes shared with the Ascend work), 48 tuning, 20 held-out, 42
generalization and 3 built like the shapes of the official benchmark. Every
group list is a literal or comes from a small seeded generator, so the cases
reproduce anywhere.
"""

from __future__ import annotations

import builtins
import ctypes
import importlib
import os
import random
import types

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn

from .conftest import QUICK_MODE

ON_HYGON = flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available()
HAS_DEVICE = torch_device_fn.is_available()
ON_ASCEND = flaggems_vllm.vendor_name == "ascend" and HAS_DEVICE
ON_ENFLAME = flaggems_vllm.vendor_name == "enflame" and HAS_DEVICE
ON_BACKEND = ON_HYGON or ON_ASCEND or ON_ENFLAME
DTYPES = (torch.float16, torch.bfloat16)
DTYPE_IDS = ("fp16", "bf16")
VERSIONS = ("v0", "v1")
BACKEND_MODULE = "flaggems_vllm.runtime.backend._hygon.ops.grouped_matmul"
ASCEND_BACKEND_MODULE = "flaggems_vllm.runtime.backend._ascend.ops.grouped_matmul"


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------
def _split(total, groups, mode, seed):
    """Row counts of one split; plain ``random`` so a case reproduces anywhere."""
    rng = random.Random(seed)
    if mode == "uniform":
        base, extra = divmod(total, groups)
        return [base + (1 if i < extra else 0) for i in range(groups)]
    if mode == "random":
        weights = [rng.random() + 0.05 for _ in range(groups)]
        scale = total / sum(weights)
        sizes = [max(int(w * scale), 0) for w in weights]
        sizes[rng.randrange(groups)] += total - sum(sizes)
        if sizes[rng.randrange(groups)] < 0:
            return _split(total, groups, mode, seed + 1)
    elif mode == "skewed":
        sizes = [
            rng.randint(0, max(total // (groups * 8), 1)) for _ in range(groups - 1)
        ]
        sizes.append(total - sum(sizes))
        if sizes[-1] < 0:
            return _split(total, groups, mode, seed + 1)
    elif mode == "empty":
        empties = max(groups // 4, 1)
        sizes = [0] * empties
        rest = total
        weights = [rng.random() + 0.05 for _ in range(groups - empties)]
        scale = rest / sum(weights)
        sizes += [max(int(w * scale), 0) for w in weights]
        sizes[-1] += rest - sum(sizes[empties:])
        if sizes[-1] < 0:
            return _split(total, groups, mode, seed + 1)
    elif mode == "zipf":
        weights = [1.0 / ((i + 1) ** 1.2) for i in range(groups)]
        scale = total / sum(weights)
        sizes = [max(int(w * scale), 0) for w in weights]
        sizes[rng.randrange(groups)] += total - sum(sizes)
        if min(sizes) < 0:
            return _split(total, groups, mode, seed + 1)
    elif mode == "onebig":
        sizes = [1] * (groups - 1) + [total - (groups - 1)]
    elif mode == "altempty":
        sizes = []
        remaining = total
        half = (groups + 1) // 2
        for i in range(groups):
            if i % 2 == 0:
                sizes.append(0)
            else:
                take = (
                    max(remaining // half, 1)
                    if remaining > (half - (i // 2))
                    else remaining
                )
                sizes.append(min(take, remaining))
                remaining -= sizes[-1]
        if remaining > 0:
            sizes[-1] += remaining
    else:
        raise ValueError(mode)
    assert sum(sizes) == total and all(s >= 0 for s in sizes)
    return sizes


def _case(name, sizes, k, n, group_list_type, tensor_seed):
    """One case: name, shapes, the group list in both encodings, the input seed."""
    ends, run = [], 0
    for size in sizes:
        run += size
        ends.append(run)
    return {
        "name": name,
        "m": run,
        "k": k,
        "n": n,
        "groups": len(sizes),
        "group_list_type": group_list_type,
        "sizes": sizes,
        "ends": ends,
        "tensor_seed": tensor_seed,
    }


# The 15 historical shapes: M, K, N and the row counts of the 32 groups.
HISTORICAL_SIZES = {
    # name: M, K, N, and the row counts of the 32 groups
    "random_case0": (
        1024,
        4096,
        2048,
        "0 19 28 18 1 90 44 48 9 56 27 5 63 36 62 12 28 110 57 1 12 15 7 28 10 5 41 75 26 24 2 65",
    ),
    "random_case1": (
        1024,
        1024,
        4096,
        "1 89 16 43 5 5 33 14 4 25 73 113 82 2 10 5 36 36 8 4 13 12 29 8 12 136 52 5 26 45 75 7",
    ),
    "random_case2": (
        2560,
        4096,
        2048,
        "6 115 17 13 4 16 58 13 7 98 343 17 1 25 339 153 12 144 32 82 42 121 12 89 158 60 31 97 253 "
        "28 30 144",
    ),
    "random_case3": (
        2560,
        1024,
        4096,
        "35 20 136 59 147 156 110 11 9 4 109 48 119 49 30 161 84 211 76 27 50 7 69 148 50 60 111 74 "
        "132 156 101 1",
    ),
    "random_case4": (
        3339,
        1024,
        4096,
        "55 73 163 5 379 24 70 13 21 150 205 28 108 41 25 248 200 8 265 2 34 157 35 136 34 6 64 242 "
        "89 44 316 99",
    ),
    "random_case5": (
        7354,
        1024,
        4096,
        "27 379 357 82 395 293 566 605 151 487 107 311 149 270 90 288 87 344 183 69 65 304 12 427 152 "
        "39 278 267 299 136 59 76",
    ),
    "random_case6": (
        7354,
        4096,
        2048,
        "68 608 141 266 150 133 184 684 334 156 462 194 101 320 98 31 43 56 101 72 417 517 263 270 17 "
        "64 218 238 298 733 34 83",
    ),
    "random_case7": (
        4096,
        2048,
        4096,
        "244 67 28 11 257 25 49 39 138 159 24 0 22 337 35 180 158 44 393 89 118 126 74 216 188 147 "
        "214 464 94 110 22 24",
    ),
    "fixed_case0": (
        1024,
        4096,
        2048,
        "36 19 11 23 61 1 38 51 9 21 119 3 8 32 30 16 58 35 1 59 55 33 67 17 10 101 34 8 12 2 16 38",
    ),
    "fixed_case1": (
        1024,
        1024,
        4096,
        "8 5 101 4 3 8 27 14 14 28 33 13 123 46 0 5 54 12 21 21 18 0 24 18 40 31 43 28 14 49 145 74",
    ),
    "fixed_case2": (
        2560,
        4096,
        2048,
        "20 1 249 146 7 32 14 59 56 78 183 55 221 86 16 118 106 191 128 41 75 21 18 59 278 81 33 20 6 "
        "71 27 64",
    ),
    "fixed_case3": (
        2560,
        1024,
        4096,
        "7 55 87 54 355 34 192 84 6 134 205 39 106 13 44 11 129 41 24 20 8 104 223 24 37 73 1 63 163 "
        "113 76 35",
    ),
    "fixed_case4": (
        3339,
        1024,
        4096,
        "266 9 98 319 34 39 24 42 8 52 81 177 57 133 114 6 142 83 60 41 166 104 415 83 79 23 111 271 "
        "33 133 111 25",
    ),
    "fixed_case5": (
        7354,
        1024,
        4096,
        "283 401 298 85 134 239 182 266 101 61 1165 170 148 16 327 57 990 342 65 231 228 77 95 408 "
        "101 90 233 32 23 159 221 126",
    ),
    "fixed_case6": (
        7354,
        4096,
        2048,
        "276 548 13 277 278 346 408 101 107 53 339 70 128 230 420 58 44 207 136 10 52 104 677 333 64 "
        "248 988 6 169 119 377 168",
    ),
}


def _historical_cases():
    cases = []
    for name, (m, k, n, counts) in HISTORICAL_SIZES.items():
        sizes = [int(value) for value in counts.split()]
        assert len(sizes) == 32 and sum(sizes) == m, name
        for group_list_type in (0, 1):
            cases.append(
                _case(
                    f"{name}_type{group_list_type}",
                    sizes,
                    k,
                    n,
                    group_list_type,
                    1000 + int(name[-1]),
                )
            )
    return cases


# name, G, K, N, M, split, seed
TRAIN_SPECS = (
    ("t00", 32, 4096, 2048, 128, "uniform", 4100),
    ("t01", 32, 4096, 2048, 1024, "uniform", 4101),
    ("t02", 32, 4096, 2048, 4096, "uniform", 4102),
    ("t03", 32, 4096, 2048, 16384, "uniform", 4103),
    ("t04", 32, 4096, 2048, 65536, "uniform", 4104),
    ("t05", 32, 1024, 4096, 16384, "uniform", 4105),
    ("t06", 32, 8192, 1024, 16384, "uniform", 4106),
    ("t07", 8, 4096, 2048, 4096, "uniform", 4107),
    ("t08", 8, 4096, 2048, 16384, "uniform", 4108),
    ("t09", 128, 4096, 2048, 16384, "uniform", 4109),
    ("t10", 128, 1024, 4096, 4096, "uniform", 4110),
    ("t11", 128, 2048, 2048, 65536, "uniform", 4111),
    ("t12", 32, 4096, 2048, 8192, "skewed", 4112),
    ("t13", 64, 2048, 2048, 8192, "empty", 4113),
    ("t14", 32, 2048, 1024, 8192, "uniform", 4114),
    ("t15", 16, 4096, 4096, 4096, "uniform", 4115),
    ("t16", 64, 1024, 1024, 4096, "uniform", 4116),
    ("t17", 8, 2048, 2048, 512, "uniform", 4117),
    ("t18", 128, 4096, 1024, 1024, "uniform", 4118),
    ("t19", 32, 4096, 2048, 2048, "random", 4119),
    ("t20", 32, 4096, 2048, 8192, "random", 4120),
    ("t21", 64, 2048, 4096, 8192, "uniform", 4121),
    ("t22", 8, 8192, 2048, 8192, "uniform", 4122),
    ("t23", 128, 8192, 1024, 32768, "uniform", 4123),
)

# Shapes off the tuning grid: group counts, K and N the heuristic never saw.
HOLDOUT_SPECS = (
    ("h00", 48, 3072, 2560, 7680, "uniform", 9200),
    ("h01", 24, 2048, 1536, 2304, "uniform", 9201),
    ("h02", 96, 4096, 2048, 36864, "uniform", 9202),
    ("h03", 16, 5120, 1024, 12288, "uniform", 9203),
    ("h04", 64, 1024, 5120, 3072, "uniform", 9204),
    ("h05", 40, 2048, 2048, 480, "uniform", 9205),
    ("h06", 8, 6144, 2048, 11520, "skewed", 9206),
    ("h07", 128, 1536, 1280, 12288, "random", 9207),
    ("h08", 32, 4096, 2048, 32768, "random", 9208),
    ("h09", 56, 3072, 3072, 35840, "empty", 9209),
)

# G in {1, 2, 4} and {256, 512}, N not a multiple of 256, K = 512, tiny M,
# a DeepSeek-style G = 256 with K = 7168, and skewed or alternating splits.
GENERAL_SPECS = (
    ("g00", 1, 4096, 2048, 4096, "uniform", 5100),
    ("g01", 2, 2048, 2048, 8192, "uniform", 5101),
    ("g02", 4, 1024, 4096, 4096, "uniform", 5102),
    ("g03", 256, 4096, 2048, 512, "uniform", 5103),
    ("g04", 256, 2048, 4096, 1024, "uniform", 5104),
    ("g05", 256, 2048, 2048, 65536, "uniform", 5105),
    ("g06", 512, 1024, 1024, 1024, "uniform", 5106),
    ("g07", 512, 1024, 1024, 8192, "uniform", 5107),
    ("g08", 96, 2048, 2048, 24576, "uniform", 5108),
    ("g09", 64, 2048, 2048, 16384, "uniform", 5109),
    ("g10", 32, 2048, 2048, 8160, "uniform", 5110),
    ("g11", 32, 4096, 1008, 4096, "uniform", 5111),
    ("g12", 32, 512, 2048, 4096, "uniform", 5112),
    ("g13", 8, 2048, 768, 4096, "uniform", 5113),
    ("g14", 64, 1024, 2048, 16384, "zipf", 5114),
    ("g15", 32, 2048, 2048, 16384, "onebig", 5115),
    ("g16", 128, 1024, 1024, 4096, "altempty", 5116),
    ("g17", 8, 4096, 2048, 64, "uniform", 5117),
    ("g18", 8, 2048, 1024, 16, "uniform", 5118),
    ("g19", 256, 7168, 2048, 8192, "uniform", 5119),
    ("g20", 64, 4096, 4096, 32768, "uniform", 5120),
)

# G, N, K of the three shapes of the official benchmark; the row counts of
# every group are drawn from [1, 16384].
OFFICIAL_SHAPES = ((16, 512, 2048), (16, 2560, 2048), (64, 2048, 128))


def _split_cases(prefix, specs, seed_offset):
    return [
        _case(
            f"{prefix}{name}_type{group_list_type}",
            _split(m, groups, mode, seed + group_list_type),
            k,
            n,
            group_list_type,
            seed + group_list_type + seed_offset,
        )
        for name, groups, k, n, m, mode, seed in specs
        for group_list_type in (0, 1)
    ]


def _official_cases():
    cases = []
    for index, (groups, n, k) in enumerate(OFFICIAL_SHAPES):
        generator = random.Random(9000 + index)
        sizes = [generator.randint(1, 16384) for _ in range(groups)]
        cases.append(_case(f"official_{index}", sizes, k, n, 0, 6000 + index))
    return cases


CASES = (
    _historical_cases()
    + _split_cases("tune_", TRAIN_SPECS, 321)
    + _split_cases("hold_", HOLDOUT_SPECS, 321)
    + _split_cases("gen_", GENERAL_SPECS, 777)
    + _official_cases()
)
BY_NAME = [case["name"] for case in CASES]
QUICK_CASES = frozenset(
    (
        "random_case0_type0",
        "random_case1_type1",
        "fixed_case5_type0",
        "tune_t00_type0",
        "tune_t03_type1",
        "tune_t13_type0",
        "hold_h05_type1",
        "gen_g00_type0",
        "gen_g01_type1",
        "gen_g11_type0",
        "gen_g14_type1",
        "gen_g18_type0",
        "gen_g19_type0",
        "official_0",
    )
)
EXPLICIT_CASES = CASES[:8] + [
    case
    for case in CASES
    if case["name"].split("_type")[0] in ("gen_g17", "gen_g18", "gen_g19", "gen_g20")
]


def _quick_guard(case):
    if QUICK_MODE and case["name"] not in QUICK_CASES:
        pytest.skip("not a quick-mode case")


# ---------------------------------------------------------------------------
# Inputs and reference
# ---------------------------------------------------------------------------
def make_inputs(case, dtype, device):
    """X and Weight from the case seed, signed so that cancellation is exercised."""
    generator = torch.Generator().manual_seed(case["tensor_seed"])
    x = torch.rand((case["m"], case["k"]), dtype=dtype, generator=generator)
    weight = torch.rand(
        (case["groups"], case["k"], case["n"]), dtype=dtype, generator=generator
    )
    x, weight = x.to(device), weight.to(device)
    # In place: (t - 0.5) * 0.2 would hold two more copies of the biggest weight
    # (7.5 GB each) at the same time, with the same rounded results.
    x.sub_(0.5).mul_(0.2)
    weight.sub_(0.5).mul_(0.2)
    return x, weight


def make_group_list(case, group_list_type=None, dtype=torch.int64, device=None):
    """The group list of a case in the requested encoding and dtype."""
    group_list_type = (
        case["group_list_type"] if group_list_type is None else group_list_type
    )
    values = case["ends"] if group_list_type == 0 else case["sizes"]
    return torch.tensor(values, dtype=dtype, device=device or flaggems_vllm.device)


def torch_reference(x, weight, ends, *, trans_weight=False):
    """Per-group FP32 matmul on the device of ``x``, cast back to its dtype."""
    out_n = weight.shape[1] if trans_weight else weight.shape[2]
    output = torch.empty((x.shape[0], out_n), device=x.device, dtype=torch.float32)
    start = 0
    for group, end in enumerate(ends):
        if end > start:
            w_g = weight[group].float().T if trans_weight else weight[group].float()
            output[start:end] = x[start:end].float() @ w_g
        start = end
    assert start == x.shape[0]
    return output.to(x.dtype)


def tolerance(dtype):
    return 0.002 if dtype == torch.float16 else 0.02


def _backend():
    return importlib.import_module(BACKEND_MODULE)


def _ascend_backend():
    return importlib.import_module(ASCEND_BACKEND_MODULE)


ASCEND_BACKEND_CASE_NAMES = {
    "gen_g11_type0",
    "gen_g11_type1",
    "gen_g17_type0",
    "gen_g17_type1",
    "gen_g18_type0",
    "gen_g18_type1",
}
ASCEND_BACKEND_CASES = tuple(
    case
    for case in CASES
    if not case["name"].startswith(("tune_", "hold_", "gen_"))
    or case["name"] in ASCEND_BACKEND_CASE_NAMES
)
BACKEND_CASES = ASCEND_BACKEND_CASES if ON_ASCEND else CASES
BACKEND_BY_NAME = [case["name"] for case in BACKEND_CASES]


def _assert_close(actual, expected, dtype):
    torch.testing.assert_close(
        actual, expected, rtol=tolerance(dtype), atol=tolerance(dtype)
    )


# ---------------------------------------------------------------------------
# Accuracy against the torch reference
# ---------------------------------------------------------------------------
@pytest.mark.op_timeout(7200)
@pytest.mark.skipif(not ON_BACKEND, reason="requires Ascend or Hygon backend")
@pytest.mark.parametrize("case", BACKEND_CASES, ids=BACKEND_BY_NAME)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_matches_reference(monkeypatch, version, dtype, case):
    _quick_guard(case)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    x, weight = make_inputs(case, dtype, device)
    groups = make_group_list(case, device=device)
    expected = torch_reference(x, weight, case["ends"])
    actual = flaggems_vllm.grouped_matmul(x, weight, groups, case["group_list_type"])
    _assert_close(actual, expected, dtype)


@pytest.mark.skipif(not ON_BACKEND, reason="requires Ascend or Hygon backend")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("group_type", (0, 1))
@pytest.mark.parametrize(
    "shape_spec",
    (
        (512, 4, 1024, 512, (128, 128, 128, 128)),
        (1024, 8, 512, 2048, (0, 256, 129, 0, 191, 200, 120, 128)),
        (137, 5, 73, 197, (0, 17, 0, 55, 65)),
    ),
    ids=("aligned_g4", "wide_n_empty", "unaligned_ragged"),
)
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_trans_weight_matches_reference(
    monkeypatch, version, dtype, group_type, shape_spec
):
    """trans_weight=True computes X_i @ W_i^T for contiguous [G, N, K] weights."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    m, groups_count, k, n, sizes = shape_spec
    torch.manual_seed(6150 + m + k + n)
    x = torch.randn((m, k), device=device, dtype=dtype) * 0.1
    weight = torch.randn((groups_count, n, k), device=device, dtype=dtype) * 0.1
    ends = torch.tensor(sizes).cumsum(0).tolist()
    values = ends if group_type == 0 else list(sizes)
    groups = torch.tensor(values, device=device, dtype=torch.int64)
    expected = torch_reference(x, weight, ends, trans_weight=True)
    actual = flaggems_vllm.grouped_matmul(
        x, weight, group_list=groups, group_list_type=group_type, trans_weight=True
    )
    _assert_close(actual, expected, dtype)
    out = torch.full((m, n), float("nan"), device=device, dtype=dtype)
    reused = flaggems_vllm.grouped_matmul(x, weight, groups, group_type, True, out=out)
    assert reused is out
    _assert_close(reused, expected, dtype)


@pytest.mark.skipif(not ON_BACKEND, reason="requires Ascend or Hygon backend")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("group_dtype", (torch.int32, torch.int64), ids=("i32", "i64"))
@pytest.mark.parametrize("group_type", (0, 1))
@pytest.mark.parametrize("k,n", ((1024, 512), (1536, 768), (2048, 2048), (6144, 1024)))
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_ragged_groups_change(
    monkeypatch, version, group_dtype, group_type, k, n, dtype
):
    """Both group dtypes and encodings, with the groups rewritten between calls."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    torch.manual_seed(6100)
    x = torch.randn((2309, k), device=device, dtype=dtype) * 0.1
    weight = torch.randn((4, k, n), device=device, dtype=dtype) * 0.1
    groups = torch.empty((4,), device=device, dtype=group_dtype)
    output = torch.empty((2309, n), device=device, dtype=dtype)
    for sizes in ((0, 257, 0, 2052), (1, 0, 1795, 513)):
        ends = torch.tensor(sizes).cumsum(0).tolist()
        values = ends if group_type == 0 else sizes
        groups.copy_(torch.tensor(values, dtype=group_dtype, device=device))
        x.neg_()
        expected = torch_reference(x, weight, ends)
        output.fill_(float("nan"))
        actual = flaggems_vllm.grouped_matmul(x, weight, groups, group_type, out=output)
        assert actual is output
        _assert_close(actual, expected, dtype)


@pytest.mark.skipif(not ON_BACKEND, reason="requires Ascend or Hygon backend")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("group_type", (0, 1))
@pytest.mark.parametrize("k,n", ((19, 37), (0, 37), (32, 0)))
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_empty_groups_and_output_reuse(
    monkeypatch, version, dtype, group_type, k, n
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    torch.manual_seed(6200)
    x = torch.randn((69, k), device=device, dtype=dtype) * 0.1
    weight = torch.randn((5, k, n), device=device, dtype=dtype) * 0.1
    ends = [0, 1, 1, 33, 69]
    values = ends if group_type == 0 else [0, 1, 0, 32, 36]
    groups = torch.tensor(values, device=device, dtype=torch.int32)
    output = torch.full((69, n), float("nan"), device=device, dtype=dtype)
    actual = flaggems_vllm.grouped_matmul(x, weight, groups, group_type, out=output)
    assert actual is output
    _assert_close(actual, torch_reference(x, weight, ends), dtype)


@pytest.mark.skipif(not ON_BACKEND, reason="requires Ascend or Hygon backend")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_large_group_address(monkeypatch, version):
    """Group 128 starts at 2**31 elements; int32 address math would wrap."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    g, k, n = 129, 2048, 8192
    x = torch.full((g * 256, k), 0.125, device=device, dtype=torch.float16)
    weight = torch.zeros((g, k, n), device=device, dtype=x.dtype)
    weight[-3].fill_(0.25)
    weight[-2].fill_(0.5)
    weight[-1].fill_(-0.125)
    groups = torch.arange(1, g + 1, device=device, dtype=torch.int64) * 256
    expected = torch.zeros((g * 256, n), device=device, dtype=x.dtype)
    expected[-768:-512].fill_(64)
    expected[-512:-256].fill_(128)
    expected[-256:].fill_(-32)
    actual = flaggems_vllm.grouped_matmul(x, weight, groups, 0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend has versions")
@pytest.mark.parametrize(
    "config",
    (
        (16, 64, 32, 4, 2, 1),
        (128, 256, 32, 8, 2, 4),
        (32, 128, 32, 4, 4, 2),
    ),
    ids=("m16", "wide_n", "deep_small"),
)
@pytest.mark.parametrize(
    "case", EXPLICIT_CASES, ids=[case["name"] for case in EXPLICIT_CASES]
)
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_explicit_tile_configs(
    monkeypatch, version, case, config
):
    """Smallest and widest tiles and a deep pipeline, none chosen by the heuristic."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    x, weight = make_inputs(case, torch.float16, device)
    groups = make_group_list(case, device=device)
    expected = torch_reference(x, weight, case["ends"])
    backend = _backend()
    cumsum, extract_tile = backend._version_primitives(version)
    output = torch.empty((case["m"], case["n"]), device=device, dtype=torch.float16)
    backend._launch_tuned(
        x,
        weight,
        groups,
        case["group_list_type"],
        output,
        backend._validate_config(config),
        cumsum,
        extract_tile,
    )
    _assert_close(output, expected, torch.float16)


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend has versions")
@pytest.mark.parametrize(
    "config",
    (
        (256, 256, 64, 8, 3, 2),
        (64, 128, 128, 8, 4, 4),
    ),
    ids=("m256n256", "deep_pipeline"),
)
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_oversized_tiles_fail_cleanly(
    monkeypatch, version, config
):
    """gfx936 has 64 KiB of LDS: these tiles exceed it and must not give wrong numbers."""
    from triton.runtime.errors import OutOfResources

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    case = next(case for case in CASES if case["name"] == "random_case1_type0")
    x, weight = make_inputs(case, torch.float16, device)
    groups = make_group_list(case, device=device)
    backend = _backend()
    cumsum, extract_tile = backend._version_primitives(version)
    output = torch.empty((case["m"], case["n"]), device=device, dtype=torch.float16)
    with pytest.raises(OutOfResources):
        backend._launch_tuned(
            x,
            weight,
            groups,
            case["group_list_type"],
            output,
            backend._validate_config(config),
            cumsum,
            extract_tile,
        )


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend has versions")
@pytest.mark.parametrize(
    "case_name",
    ("tune_t10_type1", "tune_t18_type1"),
    ids=("g128_k1024_n4096", "g128_k4096_n1024"),
)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_tle_metadata_changes(monkeypatch, case_name, dtype):
    """v1 reads all 128 group entries with TLE; the values change on every call."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    device = flaggems_vllm.device
    case = next(case for case in CASES if case["name"] == case_name)
    x, weight = make_inputs(case, dtype, device)
    altered_sizes = list(case["sizes"])
    donor = next(
        index for index, count in enumerate(altered_sizes) if index > 0 and count > 0
    )
    altered_sizes[0] += 1
    altered_sizes[donor] -= 1
    altered_ends = [
        sum(altered_sizes[: index + 1]) for index in range(len(altered_sizes))
    ]
    first = make_group_list(case, group_list_type=1, device=device)
    altered = torch.tensor(altered_sizes, device=device, dtype=first.dtype)
    groups = first.clone()
    references = (
        torch_reference(x, weight, case["ends"]),
        torch_reference(x, weight, altered_ends),
    )
    output = torch.empty_like(references[0])
    for repeat in range(25):
        groups.copy_(altered if repeat % 2 else first)
        output.fill_(float("nan"))
        flaggems_vllm.grouped_matmul(x, weight, groups, 1, out=output)
        _assert_close(output, references[repeat % 2], dtype)


# ---------------------------------------------------------------------------
# No framework GEMM, graph capture, dispatch
# ---------------------------------------------------------------------------
def _forbid_framework_gemm(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("a framework GEMM must not be called")

    for name in ("matmul", "mm", "_grouped_mm", "bmm"):
        monkeypatch.setattr(torch, name, forbidden)
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", forbidden, raising=False)
    try:
        import torch_npu
    except ImportError:
        return
    monkeypatch.setattr(torch_npu, "npu_grouped_matmul", forbidden, raising=False)


@pytest.mark.skipif(not ON_BACKEND, reason="requires Ascend or Hygon backend")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("m", (64, 512))
@pytest.mark.parametrize("k", (32, 512))
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_never_calls_a_framework_gemm(
    monkeypatch, version, m, k
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    x = torch.full((m, k), 0.1, device=device, dtype=torch.float16)
    weight = torch.full((2, k, 64), 0.1, device=device, dtype=x.dtype)
    groups = torch.tensor([m // 2, m], device=device, dtype=torch.int64)
    expected = torch_reference(x, weight, [m // 2, m])
    _forbid_framework_gemm(monkeypatch)
    actual = flaggems_vllm.grouped_matmul(x, weight, groups)
    _assert_close(actual, expected, torch.float16)


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend has versions")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("group_type", (0, 1))
@pytest.mark.parametrize(
    "groups_count", (3, 32), ids=("3_groups_direct", "32_groups_tiles")
)
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_graph_replay_follows_new_groups(
    monkeypatch, version, group_type, groups_count
):
    """The groups live in device memory: a replay must use the values found then."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    torch.manual_seed(6300)
    m, k, n = 2048, 1024, 512
    sizes = (683, 683, 682) if groups_count == 3 else (64,) * 32
    ends = [sum(sizes[: index + 1]) for index in range(groups_count)]
    x = torch.randn((m, k), device=device, dtype=torch.float16) * 0.1
    weight = torch.randn((groups_count, k, n), device=device, dtype=x.dtype) * 0.1
    groups = torch.zeros((groups_count,), device=device, dtype=torch.int64)
    output = torch.empty((m, n), device=device, dtype=x.dtype)
    if group_type == 0:
        groups.copy_(torch.tensor(ends, device=device, dtype=groups.dtype))
    else:
        groups.copy_(torch.tensor(sizes, device=device, dtype=groups.dtype))
    flaggems_vllm.grouped_matmul(x, weight, groups, group_type, out=output)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flaggems_vllm.grouped_matmul(x, weight, groups, group_type, out=output)
    splits = (
        [(1, 1790, 257), (0, 2048, 0), (1024, 512, 512)]
        if groups_count == 3
        else [tuple([1] * 31 + [2017]), tuple([0] * 16 + [128] * 16), tuple([64] * 32)]
    )
    for sizes in splits:
        ends = torch.tensor(sizes).cumsum(0).tolist()
        values = ends if group_type == 0 else sizes
        groups.copy_(torch.tensor(values, dtype=groups.dtype, device=groups.device))
        x.neg_()
        expected = torch_reference(x, weight, ends)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _assert_close(output, expected, torch.float16)


class _KernelRecorder:
    """Stands in for a Triton kernel and notes the keyword arguments of each launch."""

    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.calls.append((self.name, kwargs))


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend has versions")
@pytest.mark.grouped_matmul
def test_grouped_matmul_version_dispatch(monkeypatch):
    backend = _backend()
    op = flaggems_vllm.grouped_matmul
    assert op is backend.grouped_matmul

    device = flaggems_vllm.device
    k, n = 1024, 2048
    wide = (
        torch.rand((4096, k), device=device, dtype=torch.float16),
        torch.rand((8, k, n), device=device, dtype=torch.float16),
        torch.full((8,), 512, device=device, dtype=torch.int64),
    )
    narrow = (
        torch.rand((256, k), device=device, dtype=torch.float16),
        torch.rand((8, k, n), device=device, dtype=torch.float16),
        torch.full((8,), 32, device=device, dtype=torch.int64),
    )

    calls = []
    monkeypatch.setattr(
        backend,
        "_launch_direct",
        lambda *args, **kwargs: calls.append(("direct", args[5])),
    )
    monkeypatch.setattr(
        backend, "_grouped_matmul_tuned_kernel", _KernelRecorder("tiles", calls)
    )
    for version, uses_tle in (("v0", False), ("v1", True), (None, False)):
        if version:
            monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        else:
            monkeypatch.delenv("GET_FLAGGEMS_VERSION")
        calls.clear()
        op(*wide)
        op(*narrow)
        # v0 never touches TLE; v1 reads the groups with it; the default is v0.
        assert calls[0][0] == "direct" and calls[1][0] == "tiles", version
        assert (calls[0][1] == "v1") == uses_tle, version
        assert (calls[1][1]["TLE_EXTRACT"] is not None) == uses_tle, version

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v2")
    with pytest.raises(NotImplementedError):
        op(None, None, None)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v3")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        op(None, None, None)


@pytest.mark.skipif(not ON_ASCEND, reason="Ascend backend dispatch test")
@pytest.mark.grouped_matmul
def test_grouped_matmul_ascend_version_dispatch(monkeypatch):
    backend = _ascend_backend()
    op = flaggems_vllm.grouped_matmul
    assert op is backend.grouped_matmul

    device = flaggems_vllm.device
    panel_case = (
        torch.rand((1024, 512), device=device, dtype=torch.float16),
        torch.rand((4, 512, 2048), device=device, dtype=torch.float16),
        torch.tensor([256, 512, 768, 1024], device=device, dtype=torch.int64),
    )
    nd_case = (
        torch.rand((1024, 2048), device=device, dtype=torch.float16),
        torch.rand((4, 2048, 1024), device=device, dtype=torch.float16),
        torch.tensor([256, 512, 768, 1024], device=device, dtype=torch.int64),
    )
    small_m_case = (
        torch.rand((64, 2048), device=device, dtype=torch.float16),
        nd_case[1],
        torch.tensor([16, 32, 48, 64], device=device, dtype=torch.int64),
    )

    calls = []
    monkeypatch.setattr(
        backend, "_grouped_matmul_panel_kernel", _KernelRecorder("panel", calls)
    )
    monkeypatch.setattr(
        backend, "_grouped_matmul_nd_kernel", _KernelRecorder("nd", calls)
    )
    monkeypatch.setattr(backend, "_get_l2_cache_bytes", lambda _idx: 1024 * 1024)
    monkeypatch.setattr(backend, "_get_l2_noalloc_offset", lambda _idx: 0x100000000000)
    for version, uses_hint in (("v0", False), ("v1", True), (None, True)):
        if version:
            monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        else:
            monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
        calls.clear()
        op(*panel_case)
        op(*nd_case)
        # trans_weight=True on a panel-eligible shape must take _grouped_matmul_nd_kernel.
        op(
            panel_case[0],
            panel_case[1].transpose(-1, -2).contiguous(),
            panel_case[2],
            trans_weight=True,
        )
        op(*small_m_case)
        expected_hint = uses_hint and backend._ensure_compile_hint() is not None
        expected_l2_offset = 0x100000000000 if uses_hint else 0
        assert calls[0][0] == "panel" and calls[1][0] == "nd", version
        assert calls[2][0] == "nd" and calls[2][1]["TRANS_B"] is True, version
        assert calls[3][0] == "nd", version
        assert calls[0][1]["USE_COMPILE_HINT"] is expected_hint, version
        assert calls[1][1]["USE_COMPILE_HINT"] is expected_hint, version
        assert calls[2][1]["USE_COMPILE_HINT"] is expected_hint, version
        assert calls[0][1]["B_L2_OFFSET"] == expected_l2_offset, version
        assert calls[1][1]["B_L2_OFFSET"] == 0, version
        assert calls[2][1]["B_L2_OFFSET"] == 0, version
        assert calls[3][1]["B_L2_OFFSET"] == expected_l2_offset, version

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v2")
    with pytest.raises(NotImplementedError):
        op(None, None, None)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v3")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        op(None, None, None)


@pytest.mark.skipif(not ON_ASCEND, reason="Ascend compile_hint fallback test")
@pytest.mark.grouped_matmul
def test_grouped_matmul_ascend_compile_hint_fallback(monkeypatch):
    """Ascend v1 prefers TLE, falls back to CANN extension, then degrades cleanly."""
    backend = _ascend_backend()
    device = flaggems_vllm.device
    x = torch.full((256, 256), 0.125, device=device, dtype=torch.float16)
    weight = torch.full((2, 256, 128), 0.25, device=device, dtype=x.dtype)
    groups = torch.tensor([128, 256], device=device, dtype=torch.int64)
    expected = torch.full((256, 128), 8.0, device=device, dtype=x.dtype)
    # Pre-compile hintless kernel before blocking imports (FlagTree compiler imports TLE).
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    flaggems_vllm.grouped_matmul(x, weight, groups)

    real_import = builtins.__import__

    # Tier 2: block TLE only -> falls back to cann.extension (or None if absent).
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    monkeypatch.setattr(backend, "_ASCEND_COMPILE_HINT", None)
    monkeypatch.setattr(backend, "_COMPILE_HINT_RESOLVED", False)

    def without_tle(name, *args, **kwargs):
        if name.startswith("triton.experimental.tle"):
            raise ImportError("TLE disabled by test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_tle)
    fallback_hint = backend._ensure_compile_hint()
    if fallback_hint is not None:
        assert "cann.extension" in getattr(fallback_hint, "__module__", "")

    # Tier 3: block both TLE and CANN extension -> degrades to hintless without raising.
    monkeypatch.setattr(backend, "_ASCEND_COMPILE_HINT", None)
    monkeypatch.setattr(backend, "_COMPILE_HINT_RESOLVED", False)

    def without_all_hints(name, *args, **kwargs):
        if name.startswith(("triton.experimental.tle", "triton.language.extra.cann")):
            raise ImportError("all compile_hint providers disabled by test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_all_hints)
    assert backend._ensure_compile_hint() is None
    actual = flaggems_vllm.grouped_matmul(x, weight, groups)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not ON_ASCEND, reason="Ascend L2 no-allocate cache test")
@pytest.mark.grouped_matmul
def test_grouped_matmul_ascend_l2_noalloc_offset_caching(monkeypatch):
    """_get_l2_noalloc_offset resolves libruntime.so once and caches 0 / per-card values."""
    backend = _ascend_backend()
    # Ensure NPU runtime is initialized so zero/error outcomes are cached.
    _ = torch.empty((1,), device=flaggems_vllm.device)
    fake_props = types.SimpleNamespace(name="Ascend910B3", L2_cache_size=0)

    class _FakeQuery:
        def __init__(self, fn):
            self.fn = fn
            self.argtypes = None
            self.restype = None

        def __call__(self, dev_id, out_ptr):
            return self.fn(dev_id, out_ptr)

    # 1. Failed/zero rtGetL2CacheOffset call caches 0 and loads libruntime.so once.
    cdll_calls = 0
    query_calls = 0

    def fail_query(dev_id, out_ptr):
        nonlocal query_calls
        query_calls += 1
        out_ptr._obj.value = 0
        return 107001

    def fake_cdll(_name):
        nonlocal cdll_calls
        cdll_calls += 1
        return types.SimpleNamespace(rtGetL2CacheOffset=_FakeQuery(fail_query))

    monkeypatch.setattr(backend, "_L2_NOALLOC_OFFSETS", {})
    monkeypatch.setattr(backend, "_RT_GET_L2_CACHE_OFFSET", None)
    monkeypatch.setattr(backend, "_RT_GET_L2_CACHE_OFFSET_RESOLVED", False)
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _idx: fake_props)
    assert backend._get_l2_noalloc_offset(0) == 0
    assert backend._get_l2_noalloc_offset(0) == 0
    assert cdll_calls == 1
    assert query_calls == 1
    assert backend._L2_NOALLOC_OFFSETS[0] == 0

    # 2. Missing libruntime.so caches 0 and only attempts dlopen once.
    missing_calls = 0

    def missing_cdll(_name):
        nonlocal missing_calls
        missing_calls += 1
        raise OSError("libruntime.so unavailable")

    monkeypatch.setattr(backend, "_L2_NOALLOC_OFFSETS", {})
    monkeypatch.setattr(backend, "_RT_GET_L2_CACHE_OFFSET", None)
    monkeypatch.setattr(backend, "_RT_GET_L2_CACHE_OFFSET_RESOLVED", False)
    monkeypatch.setattr(ctypes, "CDLL", missing_cdll)
    assert backend._get_l2_noalloc_offset(0) == 0
    assert backend._get_l2_noalloc_offset(0) == 0
    assert backend._get_l2_noalloc_offset(1) == 0
    assert missing_calls == 1
    assert backend._L2_NOALLOC_OFFSETS == {0: 0, 1: 0}

    # 3. Logical multi-card indices query and cache independently with one dlopen.
    seen_ids = []
    multi_cdll_calls = 0

    def ok_query(dev_id, out_ptr):
        seen_ids.append(dev_id)
        out_ptr._obj.value = 0x100000000000 + dev_id * 0x1000
        return 0

    def multi_cdll(_name):
        nonlocal multi_cdll_calls
        multi_cdll_calls += 1
        return types.SimpleNamespace(rtGetL2CacheOffset=_FakeQuery(ok_query))

    monkeypatch.setattr(backend, "_L2_NOALLOC_OFFSETS", {})
    monkeypatch.setattr(backend, "_RT_GET_L2_CACHE_OFFSET", None)
    monkeypatch.setattr(backend, "_RT_GET_L2_CACHE_OFFSET_RESOLVED", False)
    monkeypatch.setattr(ctypes, "CDLL", multi_cdll)
    assert backend._get_l2_noalloc_offset(0) == 0x100000000000
    assert backend._get_l2_noalloc_offset(1) == 0x100000001000
    assert backend._get_l2_noalloc_offset(0) == 0x100000000000
    assert backend._get_l2_noalloc_offset(1) == 0x100000001000
    assert multi_cdll_calls == 1
    assert seen_ids == [0, 1]

    # 4. _get_l2_cache_bytes caches 0 when L2_cache_size is unavailable.
    props_calls = 0

    def count_props(_idx):
        nonlocal props_calls
        props_calls += 1
        return fake_props

    monkeypatch.setattr(backend, "_L2_CACHE_BYTES", {})
    monkeypatch.setattr(torch.npu, "get_device_properties", count_props)
    assert backend._get_l2_cache_bytes(0) == 0
    assert backend._get_l2_cache_bytes(0) == 0
    assert props_calls == 1
    assert backend._L2_CACHE_BYTES[0] == 0


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend requires TLE for v1")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_v1_needs_tle(monkeypatch, version):
    """With the TLE import blocked, Hygon v1 reports it and v0 still launches."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    x = torch.full((1024, 1024), 0.125, device=device, dtype=torch.float16)
    weight = torch.full((2, 1024, 512), 0.25, device=device, dtype=x.dtype)
    groups = torch.tensor([512, 1024], device=device, dtype=torch.int64)
    if version == "v0":
        flaggems_vllm.grouped_matmul(x, weight, groups)
    real_import = builtins.__import__

    def without_tle(name, *args, **kwargs):
        if name.startswith("triton.experimental.tle"):
            raise ImportError("TLE disabled by the test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_tle)
    if version == "v1":
        with pytest.raises(RuntimeError, match="TLE"):
            flaggems_vllm.grouped_matmul(x, weight, groups)
    else:
        actual = flaggems_vllm.grouped_matmul(x, weight, groups)
        torch.testing.assert_close(actual, torch.full_like(actual, 32), rtol=0, atol=0)


@pytest.mark.skipif(not ON_HYGON, reason="Hygon scoped block ping-pong check")
@pytest.mark.grouped_matmul
def test_grouped_matmul_hygon_scoped_pingpong_does_not_mutate_globals(monkeypatch):
    """Importing and running grouped_matmul must not leak global ping-pong settings."""
    import triton

    backend = _backend()
    monkeypatch.delenv("TRITON_HIP_USE_BLOCK_PINGPONG", raising=False)
    hcu_knobs = getattr(getattr(triton, "knobs", None), "hcu", None)
    if hcu_knobs is not None:
        hcu_knobs.use_block_pingpong = None

    device = flaggems_vllm.device
    x = torch.full((64, 64), 0.25, device=device, dtype=torch.float16)
    weight = torch.full((2, 64, 64), 0.5, device=device, dtype=torch.float16)
    groups = torch.tensor([32, 64], device=device, dtype=torch.int64)
    out = flaggems_vllm.grouped_matmul(x, weight, groups)
    torch.testing.assert_close(out, torch.full_like(out, 8.0), rtol=0, atol=0)
    assert "TRITON_HIP_USE_BLOCK_PINGPONG" not in os.environ
    if hcu_knobs is not None:
        assert hcu_knobs.use_block_pingpong is None
        with backend._scoped_block_pingpong():
            assert hcu_knobs.use_block_pingpong is True
        assert hcu_knobs.use_block_pingpong is None
        # Respect explicit user override.
        with hcu_knobs.scope():
            hcu_knobs.use_block_pingpong = False
            with backend._scoped_block_pingpong():
                assert hcu_knobs.use_block_pingpong is False


@pytest.mark.skipif(not ON_HYGON, reason="Hygon direct cache & register/spill check")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.grouped_matmul
def test_grouped_matmul_hygon_direct_cache_bounded_across_m_and_zero_spills(
    monkeypatch, version
):
    """Direct kernel compiles once across M values and keeps n_regs <= 256, n_spills == 0."""
    properties = torch.cuda.get_device_properties(0)
    if properties.gcnArchName.split(":")[0] != "gfx936" or (
        properties.shared_memory_per_block < 65536
    ):
        pytest.skip("direct kernel requires gfx936 and 64 KiB LDS")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    backend = _backend()
    backend._direct_handles.clear()
    device = flaggems_vllm.device
    g, k, n = 2, 1024, 512
    weight = torch.full((g, k, n), 0.25, device=device, dtype=torch.float16)
    for m in (1024, 1280, 1536, 2048):
        x = torch.full((m, k), 0.125, device=device, dtype=torch.float16)
        groups = torch.tensor([m // 2, m], device=device, dtype=torch.int64)
        out = flaggems_vllm.grouped_matmul(x, weight, groups)
        torch.testing.assert_close(out, torch.full_like(out, 32.0), rtol=0, atol=0)
    assert len(backend._direct_handles) == 1
    compiled = next(iter(backend._direct_handles.values()))
    assert compiled.n_regs <= 256
    assert compiled.n_spills == 0


@pytest.mark.skipif(not ON_HYGON, reason="Hygon direct ABI fallback check")
@pytest.mark.grouped_matmul
def test_grouped_matmul_hygon_direct_abi_mismatch_falls_back_to_tuned(monkeypatch):
    """If FlagTree direct launcher ABI changes, v0 falls back cleanly to tuned tiles."""
    properties = torch.cuda.get_device_properties(0)
    if properties.gcnArchName.split(":")[0] != "gfx936" or (
        properties.shared_memory_per_block < 65536
    ):
        pytest.skip("direct kernel requires gfx936 and 64 KiB LDS")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    backend = _backend()
    backend._direct_handles.clear()
    monkeypatch.setattr(backend, "_check_direct_launcher_abi", lambda compiled: False)
    device = flaggems_vllm.device
    x = torch.full((1024, 1024), 0.125, device=device, dtype=torch.float16)
    weight = torch.full((2, 1024, 512), 0.25, device=device, dtype=torch.float16)
    groups = torch.tensor([512, 1024], device=device, dtype=torch.int64)
    actual = flaggems_vllm.grouped_matmul(x, weight, groups)
    torch.testing.assert_close(actual, torch.full_like(actual, 32.0), rtol=0, atol=0)


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend has versions")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("which", ("x", "weight", "out"))
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_unaligned_buffers_skip_direct(
    monkeypatch, version, which, dtype
):
    """The direct kernel needs 16-byte buffers; a shifted one must take the tiles."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    m, k, n = 1024, 1024, 512
    x = torch.full((m, k), 0.125, device=device, dtype=dtype)
    weight = torch.full((2, k, n), 0.25, device=device, dtype=dtype)
    output = torch.empty((m, n), device=device, dtype=dtype)
    if which == "x":
        x = torch.full((m * k + 1,), 0.125, device=device, dtype=dtype)[1:].view(m, k)
    elif which == "weight":
        weight = torch.full((2 * k * n + 1,), 0.25, device=device, dtype=dtype)[
            1:
        ].view(2, k, n)
    else:
        output = torch.empty((m * n + 1,), device=device, dtype=dtype)[1:].view(m, n)
    groups = torch.tensor([257, m], device=device, dtype=torch.int64)

    def forbidden(*args, **kwargs):
        raise AssertionError("unaligned inputs must not use the direct kernel")

    monkeypatch.setattr(_backend(), "_launch_direct", forbidden)
    actual = flaggems_vllm.grouped_matmul(x, weight, groups, out=output)
    torch.testing.assert_close(actual, torch.full_like(output, 32), rtol=0, atol=0)


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend has versions")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("group_dtype", (torch.int32, torch.int64), ids=("i32", "i64"))
@pytest.mark.parametrize("group_type", (0, 1))
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_wide_medium_groups_take_direct(
    monkeypatch, version, group_dtype, group_type, dtype
):
    """81 rows per group on average with N = 2048 is enough for the direct kernel."""
    properties = torch.cuda.get_device_properties(0)
    if properties.gcnArchName.split(":")[0] != "gfx936" or (
        properties.shared_memory_per_block < 65536
    ):
        pytest.skip("the direct kernel needs gfx936 and 64 KiB of shared memory")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    backend = _backend()
    m, k, n, group_count = 2601, 1024, 2048, 32
    torch.manual_seed(6400)
    x = torch.randn((m, k), device=device, dtype=dtype) * 0.1
    weight = torch.randn((group_count, k, n), device=device, dtype=dtype) * 0.1
    groups = torch.empty((group_count,), device=device, dtype=group_dtype)
    out = torch.empty((m, n), device=device, dtype=dtype)
    uniform = [m // group_count + (i < m % group_count) for i in range(group_count)]
    skewed = [0] * (group_count - 5) + [1, 63, 129, 257, m - 450]
    launch_direct = backend._launch_direct
    launches = []

    def counted_launch(*args, **kwargs):
        launches.append(1)
        return launch_direct(*args, **kwargs)

    monkeypatch.setattr(backend, "_launch_direct", counted_launch)
    for sizes in (uniform, skewed, skewed[::-1]):
        ends = torch.tensor(sizes).cumsum(0).tolist()
        values = ends if group_type == 0 else sizes
        groups.copy_(torch.tensor(values, dtype=group_dtype, device=device))
        out.fill_(float("nan"))
        actual = flaggems_vllm.grouped_matmul(x, weight, groups, group_type, out=out)
        assert actual is out
        _assert_close(actual, torch_reference(x, weight, ends), dtype)
    assert launches == [1, 1, 1]


# ---------------------------------------------------------------------------
# Rejected inputs and out= storage aliasing checks
# ---------------------------------------------------------------------------
def _small_inputs(dtype=torch.float16):
    device = flaggems_vllm.device
    x = torch.rand((128, 64), device=device, dtype=dtype)
    weight = torch.rand((4, 64, 32), device=device, dtype=dtype)
    groups = torch.tensor((32, 64, 96, 128), device=device, dtype=torch.int64)
    return x, weight, groups


BREAK_INPUTS = {
    "x_not_tensor": lambda x, w, g, d: ((x.tolist(), w, g), {}),
    "x_1d": lambda x, w, g, d: ((x[0], w, g), {}),
    "weight_2d": lambda x, w, g, d: ((x, w[0], g), {}),
    "x_float32": lambda x, w, g, d: ((x.float(), w, g), {}),
    "weight_dtype": lambda x, w, g, d: (
        (x, w.to(torch.bfloat16 if d == torch.float16 else torch.float16), g),
        {},
    ),
    "group_list_float": lambda x, w, g, d: ((x, w, g.float()), {}),
    "x_strided": lambda x, w, g, d: (
        (torch.rand((128, 128), device=x.device, dtype=d)[:, ::2], w, g),
        {},
    ),
    "group_list_type": lambda x, w, g, d: ((x, w, g, 2), {}),
    "trans_weight_not_bool": lambda x, w, g, d: ((x, w, g, 0, 1), {}),
    "k_mismatch": lambda x, w, g, d: (
        (x, torch.rand((4, 32, 32), device=x.device, dtype=d), g),
        {},
    ),
    "group_count": lambda x, w, g, d: ((x, w, g[:3]), {}),
    "no_groups_with_rows": lambda x, w, g, d: ((x, w[:0], g[:0]), {}),
    "group_list_other_device": lambda x, w, g, d: ((x, w, g.cpu()), {}),
    "cpu_inputs": lambda x, w, g, d: ((x.cpu(), w.cpu(), g.cpu()), {}),
}
BREAK_OUTPUTS = {
    "out_not_tensor": lambda x, w, g, d: [1.0] * (x.shape[0] * w.shape[2]),
    "out_shape": lambda x, w, g, d: torch.empty(
        (x.shape[0], 1), device=x.device, dtype=d
    ),
    "out_dtype": lambda x, w, g, d: torch.empty(
        (x.shape[0], w.shape[2]), device=x.device, dtype=torch.float32
    ),
    "out_strided": lambda x, w, g, d: torch.empty(
        (w.shape[2], x.shape[0]), device=x.device, dtype=d
    ).T,
    "out_other_device": lambda x, w, g, d: torch.empty(
        (x.shape[0], w.shape[2]), dtype=d
    ),
    "out_aliases_weight": lambda x, w, g, d: w.view(-1)[: x.shape[0] * w.shape[2]].view(
        x.shape[0], w.shape[2]
    ),
}
REJECTIONS = (
    ("x_not_tensor", TypeError, "must be tensors"),
    ("x_1d", ValueError, r"X\[M,K\]"),
    ("weight_2d", ValueError, r"Weight\[G,K,N\]"),
    ("x_float32", TypeError, "FP16/BF16"),
    ("weight_dtype", TypeError, "same FP16/BF16"),
    ("group_list_float", TypeError, "int32 or int64"),
    ("x_strided", ValueError, "contiguous"),
    ("group_list_type", ValueError, "group_list_type"),
    ("trans_weight_not_bool", TypeError, "trans_weight"),
    ("k_mismatch", ValueError, "incompatible K"),
    ("group_count", ValueError, "group count"),
    ("no_groups_with_rows", ValueError, "empty-group"),
    ("group_list_other_device", ValueError, "same device"),
    ("cpu_inputs", NotImplementedError, "accelerator"),
    ("out_not_tensor", ValueError, "out must be"),
    ("out_shape", ValueError, "out must be"),
    ("out_dtype", ValueError, "out must be"),
    ("out_strided", ValueError, "out must be"),
    ("out_other_device", ValueError, "out must be"),
    ("out_aliases_weight", ValueError, "overlapping storage"),
)


@pytest.mark.skipif(not ON_BACKEND, reason="requires Ascend or Hygon backend")
@pytest.mark.parametrize(
    "kind,exception,match", REJECTIONS, ids=[r[0] for r in REJECTIONS]
)
@pytest.mark.grouped_matmul
def test_grouped_matmul_rejects_unsupported_inputs(kind, exception, match):
    x, weight, groups = _small_inputs()
    if kind in BREAK_OUTPUTS:
        args, kwargs = (x, weight, groups), {
            "out": BREAK_OUTPUTS[kind](x, weight, groups, torch.float16)
        }
    else:
        args, kwargs = BREAK_INPUTS[kind](x, weight, groups, torch.float16)
    with pytest.raises(exception, match=match):
        flaggems_vllm.grouped_matmul(*args, **kwargs)


@pytest.mark.skipif(not ON_BACKEND, reason="requires Ascend or Hygon backend")
@pytest.mark.grouped_matmul
def test_grouped_matmul_out_storage_aliasing_checks():
    """out overlapping x, weight, or group_list is rejected; disjoint slices work."""
    device = flaggems_vllm.device
    m, k, n, g = 64, 64, 64, 2
    x = torch.full((m, k), 0.25, device=device, dtype=torch.float16)
    # Shared buffer holding weight followed by a disjoint out region.
    buf = torch.empty((g * k * n + m * n,), device=device, dtype=torch.float16)
    weight = buf[: g * k * n].view(g, k, n)
    weight.fill_(0.5)
    disjoint_out = buf[g * k * n :].view(m, n)
    groups = torch.tensor([32, 64], device=device, dtype=torch.int64)

    # Overlapping x
    with pytest.raises(ValueError, match="overlapping storage"):
        flaggems_vllm.grouped_matmul(x, weight, groups, out=x)
    # Overlapping weight
    with pytest.raises(ValueError, match="overlapping storage"):
        flaggems_vllm.grouped_matmul(
            x, weight, groups, out=buf[k * n : k * n + m * n].view(m, n)
        )
    # Overlapping group_list (shared byte buffer)
    raw = torch.zeros((m * n * 2 + 64,), device=device, dtype=torch.uint8)
    aliased_out = raw[: m * n * 2].view(torch.float16).view(m, n)
    aliased_groups = raw[:16].view(torch.int64)
    aliased_groups.copy_(groups)
    with pytest.raises(ValueError, match="overlapping storage"):
        flaggems_vllm.grouped_matmul(x, weight, aliased_groups, out=aliased_out)

    # Disjoint slice of the same underlying storage succeeds.
    res = flaggems_vllm.grouped_matmul(x, weight, groups, out=disjoint_out)
    assert res is disjoint_out
    torch.testing.assert_close(res, torch.full_like(res, 8.0), rtol=0, atol=0)


@pytest.mark.skipif(not ON_BACKEND, reason="requires Ascend or Hygon backend")
@pytest.mark.parametrize(
    "version,exception",
    (("v2", NotImplementedError), ("v3", ValueError)),
    ids=("v2", "v3"),
)
@pytest.mark.grouped_matmul
def test_grouped_matmul_rejects_unsupported_version_before_inputs(
    monkeypatch, version, exception
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    with pytest.raises(exception):
        flaggems_vllm.grouped_matmul(None, None, None)


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend has a tile heuristic")
@pytest.mark.parametrize(
    "config",
    (
        (),
        (16, 64, 32, 4, 2),
        (16, 64, 32, 4, 2, 1, 0, 4),
        (24, 64, 32, 4, 2, 1),
        (16, 64, 32, 3, 2, 1),
        (16, 64, 32, 4, 0, 1),
        (16, 64, 32, 4, 2, 0),
        (16, 64, 32, 4, 2, 1, 2),
        (16, 64, 32, 4, 2, 1.0),
    ),
)
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_rejects_invalid_tile_config(config):
    with pytest.raises(ValueError):
        _backend()._validate_config(config)


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend has a tile heuristic")
@pytest.mark.grouped_matmul
def test_grouped_matmul_backend_heuristic_is_shape_only_and_bounded():
    backend = _backend()
    for groups, k, n in ((8, 1024, 1024), (32, 4096, 2048), (128, 8192, 1024)):
        for avg in (1, 8, 64, 512, 4096):
            cfg = backend.pick_config(avg * groups, groups, k, n)
            block_m, block_n, block_k, warps, stages, grid_mult = cfg[:6]
            assert block_m in (16, 32, 64, 128, 256)
            assert block_n in (64, 128, 256) and block_n <= max(n, 64)
            assert block_k in (32, 64, 128)
            assert warps in (4, 8) and stages in (1, 2, 3, 4)
            assert grid_mult in (1, 2, 4)
            assert cfg[6] in (0, 1) and cfg[7] in (1, 2)
            assert backend._validate_config(cfg) == cfg
