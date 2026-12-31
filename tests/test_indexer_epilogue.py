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

"""Accuracy of indexer_epilogue on Ascend and Hygon.

The operator's id in conf/operators.yaml is indexer_epilogue, so that is the
marker on every test function. Ascend keeps its original tests unchanged; Hygon
checks v0, v1 and v2 in the Hygon backend against a pure-PyTorch CPU reference
across production shapes, causal masks, pool_out=True, non-zero token_start,
empty batches, strided inputs, invalid inputs, version dispatch from a cleared
TLE state, and a launch whose tensors sit on a card other than the current one.
"""

import importlib

import pytest
import torch

import flaggems_vllm

from .conftest import QUICK_MODE

OP_NAME = "indexer_epilogue"
ON_ASCEND = flaggems_vllm.vendor_name == "ascend"
ON_ENFLAME = flaggems_vllm.vendor_name == "enflame"
ON_HYGON = flaggems_vllm.vendor_name == "hygon"
if ON_ASCEND:
    torch_npu = pytest.importorskip("torch_npu")

DEVICE = "gcu" if ON_ENFLAME else ("npu" if ON_ASCEND else flaggems_vllm.device)
KPOOL = 4
POOL_TOPK = 512

pytestmark = pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME or ON_HYGON),
    reason="indexer_epilogue targets Ascend, Enflame, and Hygon",
)

# Production context: GLM-5.3-Flash-W8A8 serving profile (random 16k-in /
# 1k-out @ 4-way concurrency, TP16 + EP16, MTP spec=3).  Shape source:
# kernel_details.csv of the per-rank baseline profiles (aggregated in
# analysis/op_catalog.csv).
# NOTE: accuracy parametrisation adds pos_base (the first token's global
# position) on top of the perf (rows, pools) pairs: production prefill rows
# sit at high positions (8192), decode/short rows at low positions.
FULL_CASES = (
    # rows, pools, pos_base
    # ---- production shapes (kernel_details) ----
    (8192, 6220, 8192),  # (rows,pools,pos_base) production prefill at high positions
    (8180, 6220, 8192),  # spec-boundary row count, high positions
    (56, 6220, 8192),  # chunked-prefill tail rows, high positions
    (16, 6220, 0),  # decode step rows, from-zero positions
    # ---- stress shapes ----
    (16384, 6220, 8192),  # stress: doubled rows (2 blocks)
    (8192, 12440, 8192),  # stress: doubled pool count
    (8192, 6221, 8192),  # stress: non-pow2 pools (tail tile partial)
    (128, 1024, 0),  # stress: small pool, decode rows
    (1, 6220, 8192),  # stress: single row
    (64, 777, 1024),  # stress: ragged small pool at mid positions
)
CASES = (FULL_CASES[0], FULL_CASES[2]) if QUICK_MODE else FULL_CASES


# ---------------------------------------------------------------- Ascend


def _make_topk(rows, pools, neg_frac=0.2):
    scores = torch.randn(rows, pools, dtype=torch.float32, device=DEVICE)
    neg = torch.rand(rows, pools, device=DEVICE) < neg_frac
    scores = torch.where(neg, torch.full_like(scores, float("-inf")), scores)
    topk = min(POOL_TOPK, pools)
    return torch.topk(scores, topk, dim=1)


def _official_epilogue(
    topk_vals, pool_ids, positions, pool_topk=POOL_TOPK, index_kpool=KPOOL
):
    """The exact replaced torch chain, lifted verbatim from the vllm-ascend
    wrapper (ops/triton/glm5_next_lightning_indexer.py, the post-topk section
    of the non-triton path): topk -> -inf masking -> pool*4+offset expansion
    -> pad to pool_topk -> causal tail -> cat/cast.
    """
    dev = topk_vals.device
    rows = topk_vals.shape[0]
    topk = topk_vals.shape[1]
    token_offsets = torch.arange(index_kpool, device=dev)
    tail_offsets = torch.arange(index_kpool - 1, device=dev)
    pool_ids = torch.where(
        topk_vals == float("-inf"),
        torch.full_like(pool_ids, -1),
        pool_ids,
    )
    history = pool_ids.unsqueeze(-1) * index_kpool + token_offsets
    history = torch.where(
        pool_ids.unsqueeze(-1) >= 0,
        history,
        torch.full_like(history, -1),
    ).reshape(rows, topk * index_kpool)
    if topk < pool_topk:
        history = torch.nn.functional.pad(
            history, (0, (pool_topk - topk) * index_kpool), value=-1
        )
    pos = positions.to(dev)
    tail_start = (pos + 1) // index_kpool * index_kpool
    tail_count = pos + 1 - tail_start
    tail = torch.where(
        tail_offsets[None, :] < tail_count[:, None],
        tail_start[:, None] + tail_offsets[None, :],
        -1,
    )
    return torch.cat([history, tail], dim=1).to(torch.int32).view(rows, 1, -1)


@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized indexer epilogue targets Ascend and Enflame",
)
@pytest.mark.indexer_epilogue
@pytest.mark.parametrize("rows,pools,pos_base", CASES)
def test_indexer_epilogue_accuracy(rows, pools, pos_base):
    tv, pid = _make_topk(rows, pools)
    positions = (torch.arange(rows) + pos_base).to(torch.int64).to(DEVICE)
    expected = _official_epilogue(tv, pid, positions)
    actual = flaggems_vllm.indexer_epilogue(tv, pid, positions, 0, POOL_TOPK, KPOOL)
    if ON_ENFLAME:
        flaggems_vllm.runtime.torch_device_fn.synchronize()
    else:
        torch.npu.synchronize()
    assert torch.equal(actual, expected)


@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized indexer epilogue targets Ascend and Enflame",
)
@pytest.mark.indexer_epilogue
def test_indexer_epilogue_pool_out():
    tv, pid = _make_topk(64, 128)
    positions = torch.arange(64, dtype=torch.int64, device=DEVICE)
    out = flaggems_vllm.indexer_epilogue(
        tv, pid, positions, 0, POOL_TOPK, KPOOL, pool_out=True
    )
    assert out.shape == (64, 1, POOL_TOPK + 1)
    if ON_ENFLAME:
        flaggems_vllm.runtime.torch_device_fn.synchronize()
    else:
        torch.npu.synchronize()
    # pair-leader contract applies to the topk columns only: within the first
    # POOL_TOPK columns a valid id must never follow a -1 (the consumer stops
    # scanning at the first -1).  The trailing tail-pool column is always
    # written when non-empty and may legitimately sit after -1s.
    topk_part = out.view(64, -1)[:, :POOL_TOPK]
    valid_after = ((topk_part == -1).float().cumsum(dim=1) > 0) & (topk_part != -1)
    assert not valid_after.any()


# ----------------------------------------------------------------- Hygon

VERSIONS = ["v0", "v1", "v2"]


def _hygon_reference(
    topk_vals,
    pool_ids,
    positions,
    token_start=0,
    pool_topk=POOL_TOPK,
    kpool=KPOOL,
    pool_out=False,
):
    """Independent CPU reference covering non-zero token_start and pool_out."""
    rows, topk = topk_vals.shape
    pos = positions[token_start : token_start + rows].to(torch.int64)
    if not pool_out:
        out_width = pool_topk * kpool + kpool - 1
        if rows == 0:
            return torch.empty((0, 1, out_width), dtype=torch.int32)
        return _official_epilogue(
            topk_vals,
            pool_ids.to(torch.int64),
            pos,
            pool_topk=pool_topk,
            index_kpool=kpool,
        )

    out_width = pool_topk + 1
    if rows == 0:
        return torch.empty((0, 1, out_width), dtype=torch.int32)
    masked_pids = torch.where(
        (topk_vals != float("-inf")) & (pool_ids >= 0),
        pool_ids.to(torch.int64),
        torch.full((rows, topk), -1, dtype=torch.int64),
    )
    if topk < pool_topk:
        hist_pools = torch.nn.functional.pad(
            masked_pids, (0, pool_topk - topk), value=-1
        )
    else:
        hist_pools = masked_pids[:, :pool_topk]
    tail_pool = torch.div(pos + 1, kpool, rounding_mode="floor")
    tail_valid = torch.remainder(pos + 1, kpool) != 0
    tail_col = torch.where(
        tail_valid, tail_pool, torch.full_like(tail_pool, -1)
    ).unsqueeze(1)
    return torch.cat([hist_pools, tail_col], dim=1).to(torch.int32).view(rows, 1, -1)


def _case(
    case_id,
    rows,
    pools,
    pos_base=0,
    dtype=torch.float32,
    pid_dtype=torch.int64,
    pos_dtype=torch.int64,
    token_start=0,
    pool_topk=POOL_TOPK,
    kpool=KPOOL,
    pool_out=False,
    mode="dense",
):
    return {
        "id": case_id,
        "rows": rows,
        "pools": pools,
        "pos_base": pos_base,
        "dtype": dtype,
        "pid_dtype": pid_dtype,
        "pos_dtype": pos_dtype,
        "token_start": token_start,
        "pool_topk": pool_topk,
        "kpool": kpool,
        "pool_out": pool_out,
        "mode": mode,
    }


HYGON_CASES = []
# 1. All 10 official FULL_CASES (production + stress).
for _rows, _pools, _pos_base in FULL_CASES:
    HYGON_CASES.append(
        _case(
            f"official_{_rows}x{_pools}_pos{_pos_base}",
            _rows,
            _pools,
            _pos_base,
        )
    )

# 2. Mid-batch & pool_out=True on representative shapes.
for _rows, _pools, _pos_base in (
    (1, 6220, 8192),
    (16, 6220, 0),
    (64, 128, 0),
    (256, 6220, 8192),
    (512, 6220, 3),
    (2048, 6220, 8192),
):
    HYGON_CASES.append(
        _case(
            f"pool_out_{_rows}x{_pools}_pos{_pos_base}",
            _rows,
            _pools,
            _pos_base,
            pool_out=True,
        )
    )
HYGON_CASES.append(_case("mid_batch_256x6220", 256, 6220, 8192))
HYGON_CASES.append(_case("mid_batch_512x6220", 512, 6220, 0))
HYGON_CASES.append(_case("mid_prefill_2048x6220", 2048, 6220, 8192))

# 3. Score dtypes (fp16, bf16, fp32) x index dtypes (int32, int64).
for _dtype in (torch.float16, torch.bfloat16, torch.float32):
    _dname = str(_dtype).split(".")[-1]
    for _pid_dt, _pos_dt in (
        (torch.int64, torch.int64),
        (torch.int32, torch.int32),
        (torch.int32, torch.int64),
        (torch.int64, torch.int32),
    ):
        _iname = f"{str(_pid_dt).split('.')[-1]}_{str(_pos_dt).split('.')[-1]}"
        HYGON_CASES.append(
            _case(
                f"dtypes_{_dname}_{_iname}",
                32,
                300,
                15,
                dtype=_dtype,
                pid_dtype=_pid_dt,
                pos_dtype=_pos_dt,
                mode="causal",
            )
        )

# 4. Causal masks, all -inf, no -inf (including pool 0), special floats & sentinel -1.
HYGON_CASES += [
    _case("causal_varlen_128x1024", 128, 1024, 0, mode="causal"),
    _case("causal_varlen_pool_out", 128, 1024, 0, pool_out=True, mode="causal"),
    _case("all_neg_inf", 32, 512, 7, mode="all_neg_inf"),
    _case("all_neg_inf_pool_out", 32, 512, 7, pool_out=True, mode="all_neg_inf"),
    _case("no_neg_inf_with_pool0", 32, 512, 0, mode="no_neg_inf"),
    _case("special_floats_and_neg_pid", 16, 64, 2, mode="special_floats"),
    _case("positions_with_minus_one", 16, 128, -1, mode="pos_minus_one"),
    _case(
        "positions_with_minus_one_pool_out",
        16,
        128,
        -1,
        pool_out=True,
        mode="pos_minus_one",
    ),
]

# 5. Short history (topk < pool_topk), topk == 0, non-pow2 pool_topk & varied kpool.
HYGON_CASES += [
    _case("zero_topk", 16, 0, 5),
    _case("zero_topk_pool_out", 16, 0, 5, pool_out=True),
    _case("topk1_short", 16, 1, 0),
    _case("short_128_of_512", 64, 128, 0, mode="causal"),
    _case("short_300_of_512", 48, 300, 11, mode="causal"),
    _case("non_pow2_pool_topk_300", 32, 200, 9, pool_topk=300, kpool=4),
    _case(
        "non_pow2_pool_topk_17_pool_out",
        19,
        12,
        4,
        pool_topk=17,
        kpool=4,
        pool_out=True,
    ),
    _case("pool_topk_1_kpool_4", 8, 1, 2, pool_topk=1, kpool=4),
    _case("mid_rows_small_pool_topk_64", 128, 64, 3, pool_topk=64, kpool=4),
    _case("large_rows_small_pool_topk_64", 4096, 64, 7, pool_topk=64, kpool=4),
    _case("kpool_1_no_tail", 24, 128, 0, pool_topk=64, kpool=1),
    _case("kpool_1_pool_out", 24, 128, 0, pool_topk=64, kpool=1, pool_out=True),
    _case("kpool_2", 24, 128, 3, pool_topk=64, kpool=2),
    _case("kpool_6_non_pow2", 24, 200, 5, pool_topk=100, kpool=6),
    _case(
        "kpool_6_non_pow2_pool_out", 24, 200, 5, pool_topk=100, kpool=6, pool_out=True
    ),
    _case("kpool_8", 24, 300, 7, pool_topk=256, kpool=8),
]

# 6. Non-zero token_start, empty batch (rows == 0), and strided / broadcast layouts.
HYGON_CASES += [
    _case("token_start_13", 32, 600, 100, token_start=13),
    _case("token_start_128_pool_out", 40, 600, 8192, token_start=128, pool_out=True),
    _case("empty_rows_0", 0, 512, 0),
    _case("empty_rows_0_pool_out", 0, 512, 0, token_start=7, pool_out=True),
    _case("strided_padded_rows", 37, 300, 19, token_start=5, mode="strided"),
    _case(
        "strided_padded_pool_out",
        37,
        300,
        19,
        token_start=5,
        pool_out=True,
        mode="strided",
    ),
    _case("broadcast_zero_row_stride", 16, 256, 4, mode="broadcast"),
]

SMALL_CASE_ID = "official_16x6220_pos0"
LARGE_CASE_ID = "official_8192x6220_pos8192"
BY_ID = [c["id"] for c in HYGON_CASES]
QUICK_IDS = {
    "official_8192x6220_pos8192",
    "mid_prefill_2048x6220",
    "mid_batch_256x6220",
    "official_16x6220_pos0",
    "pool_out_64x128_pos0",
    "causal_varlen_128x1024",
    "token_start_13",
    "empty_rows_0",
    "strided_padded_rows",
}
HYGON_PYTEST_CASES = (
    [c for c in HYGON_CASES if c["id"] in QUICK_IDS] if QUICK_MODE else HYGON_CASES
)

_CPU_CACHE = {}


def _build_cpu(case):
    """Build deterministic inputs on CPU once per case id so CPU golden and
    accelerator inputs contain identical numbers."""
    cid = case["id"]
    if cid in _CPU_CACHE:
        return _CPU_CACHE[cid]

    rows = case["rows"]
    pools = case["pools"]
    pos_base = case["pos_base"]
    dtype = case["dtype"]
    pid_dtype = case["pid_dtype"]
    pos_dtype = case["pos_dtype"]
    token_start = case["token_start"]
    pool_topk = case["pool_topk"]
    kpool = case["kpool"]
    mode = case["mode"]
    topk = min(pool_topk, pools)

    seed = sum((i + 1) * ord(ch) for i, ch in enumerate(cid)) & 0x7FFFFFFF
    gen = torch.Generator().manual_seed(seed)

    pos_len = token_start + rows + 5
    pos_vals = torch.arange(pos_len, dtype=pos_dtype) + pos_base
    if token_start > 0:
        # Sentinel values outside [token_start, token_start + rows) catch wrong indexing.
        pos_vals[:token_start] = 999991
    pos_vals[token_start + rows :] = 888883
    if mode == "pos_minus_one" and rows > 0:
        # Explicitly cover pos = -1, 0, 1, 2, 3, 4, ...
        pos_vals[token_start : token_start + rows] = (
            torch.arange(rows, dtype=pos_dtype) - 1
        )

    if rows == 0 or topk == 0:
        tv = torch.empty((rows, topk), dtype=dtype)
        pid = torch.empty((rows, topk), dtype=pid_dtype)
    elif mode == "all_neg_inf":
        tv = torch.full((rows, topk), float("-inf"), dtype=dtype)
        pid = torch.randint(
            0, max(1, pools), (rows, topk), generator=gen, dtype=pid_dtype
        )
    elif mode == "no_neg_inf":
        base = (
            torch.linspace(10.0, 1.0, topk, dtype=torch.float32)
            .unsqueeze(0)
            .repeat(rows, 1)
        )
        tv = base.to(dtype)
        pid = (
            torch.arange(topk, dtype=pid_dtype).unsqueeze(0)
            + torch.arange(rows, dtype=pid_dtype).unsqueeze(1)
        ) % max(1, pools)
        pid[0, 0] = 0  # explicit pool 0
    elif mode == "special_floats":
        tv = torch.zeros((rows, topk), dtype=dtype)
        pid = torch.arange(topk, dtype=pid_dtype).unsqueeze(0).repeat(rows, 1)
        tv[:, 0] = float("inf")
        tv[:, 1] = float("nan")
        tv[:, 2] = -0.0
        tv[:, 3] = 0.0
        if topk > 5:
            # Finite score paired with negative pool_id (-1) -> must become -1.
            pid[:, 4] = -1
            tv[:, 5:] = float("-inf")
    else:
        # Sorted descending finite values with trailing -inf entries (preserves
        # topk's pair-leader invariant for pool_out=True as well).
        vals = torch.rand((rows, topk), generator=gen, dtype=torch.float32) + 0.1
        vals, _ = torch.sort(vals, dim=1, descending=True)
        pid = torch.randint(
            0, max(1, pools), (rows, topk), generator=gen, dtype=pid_dtype
        )
        if mode == "causal":
            row_pos = pos_vals[token_start : token_start + rows].to(torch.int64)
            vis = ((row_pos + 1) // kpool).clamp(min=0, max=topk)
            col_idx = torch.arange(topk, dtype=torch.int64).unsqueeze(0)
            vals = torch.where(col_idx < vis.unsqueeze(1), vals, float("-inf"))
        else:
            # Leave ~15% of rows with partial -inf tails even on large pool counts.
            tail_cut = torch.randint(0, topk + 1, (rows, 1), generator=gen)
            use_partial = (torch.arange(rows) % 6 == 0).unsqueeze(1)
            col_idx = torch.arange(topk).unsqueeze(0)
            vals = torch.where(use_partial & (col_idx >= tail_cut), float("-inf"), vals)
        tv = vals.to(dtype)

    if mode == "strided":
        tv_pad = torch.full((rows, topk + 19), -1234.0, dtype=dtype)
        tv_pad[:, :topk] = tv
        pid_pad = torch.full((rows, topk + 11), 777777, dtype=pid_dtype)
        pid_pad[:, :topk] = pid
        pos_pad = torch.full((pos_len * 3,), 555555, dtype=pos_dtype)
        pos_pad[::3] = pos_vals
        built = {
            "kind": "strided",
            "tv_back": tv_pad,
            "pid_back": pid_pad,
            "pos_back": pos_pad,
            "topk": topk,
        }
    elif mode == "broadcast":
        tv_one = tv[:1].contiguous()
        pid_one = pid[:1].contiguous()
        built = {
            "kind": "broadcast",
            "tv_back": tv_one,
            "pid_back": pid_one,
            "pos_back": pos_vals,
            "rows": rows,
            "topk": topk,
        }
    else:
        built = {
            "kind": "dense",
            "tv_back": tv,
            "pid_back": pid,
            "pos_back": pos_vals,
        }

    _CPU_CACHE[cid] = built
    return built


def _materialize(case, device):
    """Move CPU backings to `device` first, then take strided/broadcast views."""
    cpu = _build_cpu(case)
    tv_back = cpu["tv_back"].to(device).clone()
    pid_back = cpu["pid_back"].to(device).clone()
    pos_back = cpu["pos_back"].to(device).clone()
    kind = cpu["kind"]
    if kind == "strided":
        topk = cpu["topk"]
        tv = tv_back[:, :topk]
        pid = pid_back[:, :topk]
        pos = pos_back[::3]
    elif kind == "broadcast":
        rows, topk = cpu["rows"], cpu["topk"]
        tv = tv_back.expand(rows, topk)
        pid = pid_back.expand(rows, topk)
        pos = pos_back
    else:
        tv, pid, pos = tv_back, pid_back, pos_back

    args = (
        tv,
        pid,
        pos,
        case["token_start"],
        case["pool_topk"],
        case["kpool"],
        case["pool_out"],
    )
    return args, (tv_back, pid_back, pos_back)


def _same_storage(left, right):
    """Bitwise equality including NaN bit/is-nan equivalence on float tensors."""
    a, b = left.cpu(), right.cpu()
    if a.is_floating_point():
        return torch.equal(torch.isnan(a), torch.isnan(b)) and torch.equal(
            torch.nan_to_num(a, 0.0), torch.nan_to_num(b, 0.0)
        )
    return torch.equal(a, b)


def run_case(op, case, device=flaggems_vllm.device):
    """Compare candidate `op` on `device` against the CPU reference, checking
    output equality, input backing preservation, and pool_out pair-leader order.
    Returns the candidate's output."""
    cpu_args, _ = _materialize(case, "cpu")
    expected = _hygon_reference(*cpu_args)

    dev_args, backings = _materialize(case, device)
    before = [b.clone() for b in backings]
    actual = op(*dev_args)
    torch.cuda.synchronize(device)

    assert actual.dtype == torch.int32
    assert actual.shape == expected.shape
    assert torch.equal(actual.cpu(), expected)
    for after_b, before_b in zip(backings, before):
        assert _same_storage(after_b, before_b)

    if case["pool_out"] and case["rows"] > 0 and case["mode"] != "special_floats":
        pt = case["pool_topk"]
        topk_part = actual.view(case["rows"], -1)[:, :pt]
        valid_after = ((topk_part == -1).float().cumsum(dim=1) > 0) & (topk_part != -1)
        assert not valid_after.any()
    return actual


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend selects versions")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "case", HYGON_PYTEST_CASES, ids=[c["id"] for c in HYGON_PYTEST_CASES]
)
@pytest.mark.indexer_epilogue
def test_indexer_epilogue_backend_versions(monkeypatch, version, case):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    run_case(flaggems_vllm.indexer_epilogue, case)


def _valid_args():
    dev = flaggems_vllm.device
    tv = torch.zeros((4, 8), dtype=torch.float32, device=dev)
    pid = torch.arange(8, dtype=torch.int64, device=dev).unsqueeze(0).repeat(4, 1)
    pos = torch.arange(10, dtype=torch.int64, device=dev)
    return tv, pid, pos, 0, 8, 4, False


UNSUPPORTED = [
    (
        "non_bool_pool_out",
        lambda tv, pid, pos, ts, pt, kp, po: (tv, pid, pos, ts, pt, kp, 1),
        "pool_out",
    ),
    (
        "negative_token_start",
        lambda tv, pid, pos, ts, pt, kp, po: (tv, pid, pos, -1, pt, kp, po),
        "token_start",
    ),
    (
        "bool_token_start",
        lambda tv, pid, pos, ts, pt, kp, po: (tv, pid, pos, True, pt, kp, po),
        "token_start",
    ),
    (
        "zero_pool_topk",
        lambda tv, pid, pos, ts, pt, kp, po: (tv, pid, pos, ts, 0, kp, po),
        "pool_topk",
    ),
    (
        "zero_kpool",
        lambda tv, pid, pos, ts, pt, kp, po: (tv, pid, pos, ts, pt, 0, po),
        "kpool",
    ),
    (
        "1d_topk_vals",
        lambda tv, pid, pos, ts, pt, kp, po: (tv[0], pid, pos, ts, pt, kp, po),
        "expected 2-D",
    ),
    (
        "pid_shape_mismatch",
        lambda tv, pid, pos, ts, pt, kp, po: (tv, pid[:, :-1], pos, ts, pt, kp, po),
        "expected 2-D",
    ),
    (
        "topk_exceeds_pool_topk",
        lambda tv, pid, pos, ts, pt, kp, po: (tv, pid, pos, ts, 4, kp, po),
        "exceed pool_topk",
    ),
    (
        "2d_positions",
        lambda tv, pid, pos, ts, pt, kp, po: (
            tv,
            pid,
            pos.unsqueeze(1),
            ts,
            pt,
            kp,
            po,
        ),
        "expected 1-D positions",
    ),
    (
        "short_positions",
        lambda tv, pid, pos, ts, pt, kp, po: (tv, pid, pos[:3], ts, pt, kp, po),
        "expected 1-D positions",
    ),
    (
        "short_positions_with_token_start",
        lambda tv, pid, pos, ts, pt, kp, po: (tv, pid, pos[:6], 4, pt, kp, po),
        "expected 1-D positions",
    ),
    (
        "float64_topk_vals",
        lambda tv, pid, pos, ts, pt, kp, po: (tv.double(), pid, pos, ts, pt, kp, po),
        "fp16, bf16 and fp32",
    ),
    (
        "float_pool_ids",
        lambda tv, pid, pos, ts, pt, kp, po: (tv, pid.float(), pos, ts, pt, kp, po),
        "pool_ids must be int32 or int64",
    ),
    (
        "int16_pool_ids",
        lambda tv, pid, pos, ts, pt, kp, po: (
            tv,
            pid.to(torch.int16),
            pos,
            ts,
            pt,
            kp,
            po,
        ),
        "pool_ids must be int32 or int64",
    ),
    (
        "int16_positions",
        lambda tv, pid, pos, ts, pt, kp, po: (
            tv,
            pid,
            pos.to(torch.int16),
            ts,
            pt,
            kp,
            po,
        ),
        "positions must be int32 or int64",
    ),
    (
        "cpu_tensors",
        lambda tv, pid, pos, ts, pt, kp, po: (
            tv.cpu(),
            pid.cpu(),
            pos.cpu(),
            ts,
            pt,
            kp,
            po,
        ),
        "must be on one",
    ),
    (
        "positions_on_cpu",
        lambda tv, pid, pos, ts, pt, kp, po: (tv, pid, pos.cpu(), ts, pt, kp, po),
        "must be on one",
    ),
    (
        "strided_topk_cols",
        lambda tv, pid, pos, ts, pt, kp, po: (
            tv[:, ::2],
            pid[:, ::2],
            pos,
            ts,
            pt,
            kp,
            po,
        ),
        "rows must be dense",
    ),
    (
        "strided_pid_cols",
        lambda tv, pid, pos, ts, pt, kp, po: (
            tv[:, :4],
            pid[:, ::2],
            pos,
            ts,
            pt,
            kp,
            po,
        ),
        "rows must be dense",
    ),
]


@pytest.mark.skipif(
    not ON_HYGON, reason="only the Hygon backend reads GET_FLAGGEMS_VERSION"
)
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "break_input,match",
    [(fn, match) for _, fn, match in UNSUPPORTED],
    ids=[name for name, _, _ in UNSUPPORTED],
)
@pytest.mark.indexer_epilogue
def test_indexer_epilogue_rejects_unsupported_inputs(
    monkeypatch, version, break_input, match
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    with pytest.raises((NotImplementedError, ValueError), match=match):
        flaggems_vllm.indexer_epilogue(*break_input(*_valid_args()))


class _LaunchRecorder:
    """Stands in for a Triton kernel and records each launch."""

    def __init__(self, name, launches):
        self.name, self.launches = name, launches

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append(self.name)


@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend selects versions")
@pytest.mark.indexer_epilogue
def test_indexer_epilogue_version_dispatch(monkeypatch):
    """Runs on its own: the TLE state starts cleared whatever ran before, `v0`
    has to leave it cleared and every TLE version has to load HCU TLE through
    the real initializer."""
    backend = importlib.import_module(
        "flaggems_vllm.runtime.backend._hygon.ops.indexer_epilogue"
    )
    op = flaggems_vllm.indexer_epilogue
    assert op is backend.indexer_epilogue

    def forbidden(*_a, **_kw):
        raise AssertionError("TLE initializer was called on v0")

    small = next(c for c in HYGON_CASES if c["id"] == SMALL_CASE_ID)
    mid = next(c for c in HYGON_CASES if c["id"] == "mid_prefill_2048x6220")
    large = next(c for c in HYGON_CASES if c["id"] == LARGE_CASE_ID)
    general = next(c for c in HYGON_CASES if c["id"] == "kpool_6_non_pow2")
    case_args = {
        c["id"]: _materialize(c, flaggems_vllm.device)[0]
        for c in (small, mid, large, general)
    }

    orig_init = backend._init_hcu_tle
    monkeypatch.setattr(backend, "_tle", None)
    monkeypatch.setattr(backend, "_init_hcu_tle", forbidden)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    for c in (small, mid, large, general):
        run_case(op, c)
    assert backend._tle is None

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v3")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        op(*case_args[small["id"]])

    launches = []
    monkeypatch.setattr(backend, "_init_hcu_tle", orig_init)
    monkeypatch.setattr(
        backend, "_indexer_epilogue_tle_kernel", _LaunchRecorder("tle", launches)
    )
    monkeypatch.setattr(
        backend, "_indexer_epilogue_kernel", _LaunchRecorder("plain", launches)
    )
    for version, expected in (
        ("v0", ["plain", "plain", "plain", "plain"]),
        ("v1", ["tle", "tle", "tle", "tle"]),
        ("v2", ["tle", "tle", "tle", "tle"]),
        (None, ["tle", "tle", "tle", "tle"]),
    ):
        if version:
            monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        else:
            monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
        # Cleared first, so a TLE version has to load HCU TLE in this very call.
        backend._tle = None
        launches.clear()
        for c in (small, mid, large, general):
            op(*case_args[c["id"]])
        assert launches == expected, version
        wants_tle = version != "v0"
        assert (backend._tle is not None) is wants_tle, version


@pytest.mark.skipif(not ON_HYGON, reason="Hygon multi-device test runs on Hygon")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.indexer_epilogue
def test_indexer_epilogue_hygon_non_default_device(monkeypatch, version):
    """Tensors on cuda:1 while cuda:0 is current: the backend allocates and
    launches on the tensors' card and leaves cuda:0 current afterwards."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 Hygon accelerator devices")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    previous = torch.cuda.current_device()
    torch.cuda.set_device(0)
    target = torch.device("cuda:1")
    try:
        for case_id in (
            SMALL_CASE_ID,  # 16 rows: direct store / set_layout TLE mode
            "mid_prefill_2048x6220",  # 4-warp band, shared-memory TLE modes
            LARGE_CASE_ID,  # 8192 rows: block copy TLE mode
            "kpool_6_non_pow2",  # general path outside the unrolled kpool=4 one
        ):
            case = next(c for c in HYGON_CASES if c["id"] == case_id)
            out = run_case(flaggems_vllm.indexer_epilogue, case, target)
            assert out.device == target
            assert torch.cuda.current_device() == 0
    finally:
        torch.cuda.set_device(previous)
