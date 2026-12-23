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

"""Accuracy of compute_slot_mappings on Ascend and Hygon.

The operator's id in conf/operators.yaml is compute_slot_mappings, so that is
the marker. Ascend's existing tests are preserved untouched. On Hygon, every
backend version (v0, v1, v2) and the default version (v1) are checked against
an independent zero-dependency CPU reference across production/stress shapes,
skewed varlen and empty-request batches, non-power-of-2 block sizes, Context
Parallelism interleaving, strided block tables, sentinel guard regions,
every unsupported input in the contract, version dispatch from a cleared TLE
state, and a launch whose tensors sit on a card other than the current one.
"""

import importlib

import pytest
import torch

import flaggems_vllm

from .conftest import QUICK_MODE

OP_NAME = "compute_slot_mappings"
ON_ASCEND = flaggems_vllm.vendor_name == "ascend"
ON_ENFLAME = flaggems_vllm.vendor_name == "enflame"
ON_HYGON = flaggems_vllm.vendor_name == "hygon"

if ON_ASCEND:
    torch_npu = pytest.importorskip("torch_npu")

_DEVICE = "gcu" if ON_ENFLAME else ("npu" if ON_ASCEND else flaggems_vllm.device)
_SYNC_MOD = getattr(torch, "npu", None)
if ON_ENFLAME:
    _SYNC_MOD = torch.gcu

pytestmark = pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME or ON_HYGON),
    reason="compute_slot_mappings targets Ascend, Enflame, and Hygon",
)

# Production context: GLM-5.3-Flash-W8A8 serving profile (random 16k-in /
# 1k-out @ 4-way concurrency, TP16 + EP16, MTP spec=3).  Shape source:
# kernel_details.csv of the per-rank baseline profiles (aggregated in
# analysis/op_catalog.csv).
# NOTE: unlike the perf benchmark (3-tuple nreq/maxtok/bs), the accuracy UT
# pins per-request tlen so the varlen packing arithmetic is exercised.
FULL_CASES = (
    # ---- production shapes (kernel_details) ----
    # reqs, tokens, maxtokens, blocksize
    (4, 200, 8192, 128),  # 4 reqs x 200 tok, MLA KV table (bs=128), maxtok 8192
    (8, 200, 8192, 128),  # 8 reqs, recorded upper end of concurrent requests
    (12, 200, 8192, 128),  # 12 reqs, recorded mid point
    (16, 200, 8192, 128),  # 16 reqs, full c16 concurrency point
    (4, 200, 8192, 16),  # compressor-state table (bs=16) at c4
    # ---- stress shapes ----
    (32, 200, 8192, 128),  # 32 reqs: max_num_seqs boundary
    (128, 64, 8192, 128),  # 128 reqs, decode-phase form (128x64=8192 tokens)
    (8, 200, 8192, 16),  # compressor table at higher concurrency
    (8, 200, 16384, 128),  # doubled maxtok deployment
    (1, 200, 8192, 128),  # single request
)
CASES = (FULL_CASES[0], FULL_CASES[2]) if QUICK_MODE else FULL_CASES

_upstream_slot_kernel = None


def _ref_slot_mapping(
    num_tokens, qsl_host, positions, block_table, block_size, pad_id=-1
):
    """Per-request torch reference of the stock kernel's semantics."""
    out = torch.full((len(positions),), pad_id, dtype=torch.int64)
    nreq = len(qsl_host) - 1
    for r in range(nreq):
        for t in range(qsl_host[r], qsl_host[r + 1]):
            pos = int(positions[t])
            blk = pos // block_size
            num = int(block_table[r][blk])
            out[t] = num * block_size + (pos % block_size)
    return out


def _load_upstream_kernel() -> bool:
    """Load the exact replaced per-request kernel from the vllm package when
    present; extension-free environments fall back to the torch reference."""
    global _upstream_slot_kernel
    try:
        from vllm.v1.worker.block_table import _compute_slot_mapping_kernel

        _upstream_slot_kernel = _compute_slot_mapping_kernel
        return True
    except Exception:
        _upstream_slot_kernel = None
        return False


HAS_UPSTREAM = _load_upstream_kernel()
if flaggems_vllm.vendor_name == "enflame" and not HAS_UPSTREAM:
    _upstream_slot_kernel = None


# ---------------------------------------------------------------- Ascend


@pytest.mark.compute_slot_mappings
@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized slot mapping targets Ascend and Enflame",
)
@pytest.mark.parametrize("nreq,tlen,maxtok,bs", CASES)
def test_slot_mapping_accuracy(nreq, tlen, maxtok, bs):
    torch.manual_seed(0)
    lens = [tlen] * nreq
    qsl_host = [0]
    for n in lens:
        qsl_host.append(qsl_host[-1] + n)
    qsl = torch.tensor(qsl_host, dtype=torch.int32, device=_DEVICE)
    pos = torch.cat([torch.arange(tlen, dtype=torch.int32) for _ in range(nreq)]).to(
        _DEVICE
    )
    # block-table depth must cover the largest position any case reaches
    # (nreq=128 stress reaches position ~25.6k at tlen=200)
    max_pos = nreq * tlen
    maxb = (max_pos + bs - 1) // bs + 1
    btab = (torch.arange(nreq * maxb, dtype=torch.int32).reshape(nreq, maxb) % 900).to(
        _DEVICE
    )
    expected = _ref_slot_mapping(sum(lens), qsl_host, pos.cpu(), btab.cpu(), bs).to(
        _DEVICE
    )

    out = torch.full((maxtok,), -1, dtype=torch.int64, device=_DEVICE)
    flaggems_vllm.compute_slot_mappings(
        nreq, sum(lens), maxtok, qsl, pos, btab, btab.stride(0), bs, out
    )
    _SYNC_MOD.synchronize()
    assert torch.equal(out[: sum(lens)], expected)


@pytest.mark.compute_slot_mappings
@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME),
    reason="the optimized slot mapping targets Ascend and Enflame",
)
@pytest.mark.skipif(not HAS_UPSTREAM, reason="vllm package not available")
@pytest.mark.parametrize("nreq,tlen,maxtok,bs", CASES)
def test_slot_mapping_matches_upstream_kernel(nreq, tlen, maxtok, bs):
    """Bitwise parity against the exact replaced per-request kernel."""
    torch.manual_seed(0)
    lens = [tlen] * nreq
    qsl_host = [0]
    for n in lens:
        qsl_host.append(qsl_host[-1] + n)
    qsl = torch.tensor(qsl_host, dtype=torch.int32, device=_DEVICE)
    pos = torch.cat([torch.arange(tlen, dtype=torch.int32) for _ in range(nreq)]).to(
        _DEVICE
    )
    # block-table depth must cover the largest position any case reaches
    # (nreq=128 stress reaches position ~25.6k at tlen=200)
    max_pos = nreq * tlen
    maxb = (max_pos + bs - 1) // bs + 1
    btab = (torch.arange(nreq * maxb, dtype=torch.int32).reshape(nreq, maxb) % 900).to(
        _DEVICE
    )

    old = torch.full((maxtok,), -1, dtype=torch.int64, device=_DEVICE)
    _upstream_slot_kernel[(nreq + 1,)](
        sum(lens),
        maxtok,
        qsl,
        pos,
        btab,
        btab.stride(0),
        bs,
        old,
        BLOCK_SIZE=1024,
        TOTAL_CP_WORLD_SIZE=1,
        TOTAL_CP_RANK=0,
        CP_KV_CACHE_INTERLEAVE_SIZE=1,
        PAD_ID=-1,
    )
    new = torch.full((maxtok,), -1, dtype=torch.int64, device=_DEVICE)
    flaggems_vllm.compute_slot_mappings(
        nreq, sum(lens), maxtok, qsl, pos, btab, btab.stride(0), bs, new
    )
    _SYNC_MOD.synchronize()
    assert torch.equal(old[: sum(lens)], new[: sum(lens)])


# ----------------------------------------------------------------- Hygon

VERSIONS = ["v0", "v1", "v2"]
GUARD = 16
SENTINEL = 777777


def _oracle_full(
    num_reqs,
    num_tokens,
    max_num_tokens,
    qsl_cpu,
    pos_cpu,
    btab_cpu,
    btab_stride,
    block_size,
    backing_cpu,
    out_offset,
    cp_world_size=1,
    cp_rank=0,
    cp_kv_cache_interleave_size=1,
    pad_id=-1,
):
    """Independent CPU reference covering CP interleaving, [num_tokens:max_num_tokens]
    pad fill, strided/flat block_table, and untouched sentinel regions."""
    total_elems = (
        btab_cpu.untyped_storage().nbytes() // btab_cpu.element_size()
        - btab_cpu.storage_offset()
    )
    btab_flat = torch.empty(0, dtype=btab_cpu.dtype).set_(
        btab_cpu.untyped_storage(), btab_cpu.storage_offset(), (total_elems,), (1,)
    )
    vbs = block_size * cp_world_size
    inter = cp_kv_cache_interleave_size
    for r in range(num_reqs):
        s = int(qsl_cpu[r].item())
        e = int(qsl_cpu[r + 1].item())
        row_base = r * btab_stride
        for t in range(s, e):
            p = int(pos_cpu[t].item())
            blk = p // vbs
            bnum = int(btab_flat[row_base + blk].item())
            voff = p - blk * vbs
            is_local = ((voff // inter) % cp_world_size) == cp_rank
            if is_local:
                loff = (voff // (cp_world_size * inter)) * inter + (voff % inter)
                backing_cpu[out_offset + t] = bnum * block_size + loff
            else:
                backing_cpu[out_offset + t] = pad_id
    for t in range(num_tokens, max_num_tokens):
        backing_cpu[out_offset + t] = pad_id


def _make_case(
    case_id,
    lens,
    maxtok,
    bs,
    qsl_dtype=torch.int32,
    pos_dtype=torch.int32,
    btab_dtype=torch.int32,
    layout="dense",
    cp=(1, 0, 1),
    pad_id=-1,
    large_block_num=False,
    pos_offset=0,
    extra_tail=0,
):
    return {
        "id": case_id,
        "lens": list(lens),
        "maxtok": maxtok,
        "bs": bs,
        "qsl_dtype": qsl_dtype,
        "pos_dtype": pos_dtype,
        "btab_dtype": btab_dtype,
        "layout": layout,
        "cp": cp,
        "pad_id": pad_id,
        "large_block_num": large_block_num,
        "pos_offset": pos_offset,
        "extra_tail": extra_tail,
    }


HYGON_CASES = []
for _nreq, _tlen, _maxtok, _bs in FULL_CASES:
    HYGON_CASES.append(
        _make_case(
            f"official_{_nreq}x{_tlen}_{_maxtok}_bs{_bs}",
            [_tlen] * _nreq,
            _maxtok,
            _bs,
        )
    )
    if (_nreq, _bs) in {(4, 128), (16, 128), (128, 128)}:
        HYGON_CASES.append(
            _make_case(
                f"official_offset_{_nreq}x{_tlen}_{_maxtok}_bs{_bs}",
                [_tlen] * _nreq,
                _maxtok,
                _bs,
                pos_offset=1537,
                extra_tail=13,
            )
        )

# Skewed varlen, empty requests in batch, long prefill, high-concurrency decode, non-pow2 bs
HYGON_CASES += [
    _make_case("varlen_with_zeros", [1500, 0, 1, 37, 0, 513], 2500, 128, pos_offset=99),
    _make_case("varlen_compressor_bs16", [0, 300, 0, 0, 19], 512, 16, pos_offset=41),
    _make_case("single_long_unaligned", [4099], 5000, 128, pos_offset=250),
    _make_case("two_long_16k_prefill", [16384, 16384], 33000, 128),
    _make_case("mtp_decode_64x4", [4] * 64, 300, 128, pos_offset=4096),
    _make_case("decode_256x1", [1] * 256, 512, 16, pos_offset=2048),
    _make_case("non_pow2_bs24", [100, 77, 1], 256, 24, pos_offset=17),
    _make_case("non_pow2_bs48", [500, 0, 130], 700, 48, pos_offset=63),
]

# All 8 (qsl_dtype, pos_dtype, btab_dtype) combinations + >32-bit physical slot IDs
for _qd in (torch.int32, torch.int64):
    for _pd in (torch.int32, torch.int64):
        for _bd in (torch.int32, torch.int64):
            _qn = str(_qd).split(".")[-1]
            _pn = str(_pd).split(".")[-1]
            _bn = str(_bd).split(".")[-1]
            HYGON_CASES.append(
                _make_case(
                    f"dtypes_{_qn}_{_pn}_{_bn}",
                    [65, 0, 129, 3],
                    256,
                    32,
                    qsl_dtype=_qd,
                    pos_dtype=_pd,
                    btab_dtype=_bd,
                    pos_offset=11,
                )
            )
HYGON_CASES.append(
    _make_case(
        "int64_slot_above_2pow31",
        [33, 19],
        64,
        1024,
        pos_dtype=torch.int64,
        btab_dtype=torch.int64,
        large_block_num=True,
    )
)

# Strided 2D block_table (row padding) and flat 1D block_table
for _bs in (16, 24, 128):
    HYGON_CASES.append(
        _make_case(
            f"strided_btab_bs{_bs}",
            [140, 0, 35, 9],
            256,
            _bs,
            layout="strided_2d",
            pos_offset=73,
            extra_tail=29,
        )
    )
HYGON_CASES.append(
    _make_case(
        "flat_1d_btab",
        [80, 15, 210],
        384,
        64,
        layout="flat_1d",
        pos_offset=19,
    )
)

# Context Parallelism interleaving and custom pad_id
for _cp in ((2, 0, 1), (2, 1, 1), (2, 0, 16), (2, 1, 16), (4, 2, 8), (4, 3, 4)):
    for _bs in (128, 24):
        HYGON_CASES.append(
            _make_case(
                f"cp_{_cp[0]}r{_cp[1]}i{_cp[2]}_bs{_bs}",
                [135, 0, 67, 4],
                256,
                _bs,
                cp=_cp,
                pos_offset=31,
            )
        )
for _pad in (-42, 0):
    HYGON_CASES.append(_make_case(f"custom_pad_{_pad}", [45, 12], 96, 16, pad_id=_pad))

# Boundary and empty patterns (including high-nreq packed-kernel branches)
HYGON_CASES += [
    _make_case("empty_zero_maxtok_zero_reqs", [], 0, 128),
    _make_case("empty_zero_maxtok_four_reqs", [0, 0, 0, 0], 0, 128),
    _make_case("pad_only_zero_reqs", [], 257, 128),
    _make_case("pad_only_empty_reqs", [0, 0, 0, 0], 1024, 128),
    _make_case("exact_full_no_pad", [200, 200, 200, 200], 800, 128),
    _make_case(
        "pack_varlen_100reqs_cp",
        [150] + [1] * 99,
        512,
        24,
        cp=(2, 1, 8),
        pos_offset=17,
    ),
    _make_case("pack_pad_only_96reqs", [0] * 96, 300, 128),
    _make_case("large_33k_cp", [16384, 16384], 33000, 128, cp=(2, 1, 8)),
    _make_case("bs1_pow2", [19, 0, 65], 128, 1, pos_offset=7),
    _make_case(
        "pack_96reqs_bs1_int64",
        [2] * 96,
        256,
        1,
        qsl_dtype=torch.int64,
        pos_dtype=torch.int64,
        btab_dtype=torch.int64,
        pos_offset=5,
    ),
    _make_case(
        "int64_pos_above_2pow31",
        [17, 9],
        64,
        2**20,
        pos_dtype=torch.int64,
        btab_dtype=torch.int64,
        pos_offset=2**31 + 5,
    ),
    _make_case("single_col_transposed_btab", [5, 0, 8, 3], 32, 128, layout="col1_T"),
    _make_case(
        "single_col_row_padded_btab", [5, 0, 8, 3], 32, 128, layout="col1_padded"
    ),
]

BY_ID = [c["id"] for c in HYGON_CASES]
SMALL_CASE_ID = "official_4x200_8192_bs128"


def _build(case, device):
    """Build deterministic inputs on CPU first, then move to device and slice
    views so strides and sentinel regions are identical on CPU and device."""
    lens = case["lens"]
    nreq = len(lens)
    num_tokens = sum(lens)
    maxtok = case["maxtok"]
    bs = case["bs"]
    cp_world, cp_rank, cp_inter = case["cp"]
    seed = sum(ord(ch) * (idx + 1) for idx, ch in enumerate(case["id"]))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    qsl_list = [0]
    for length in lens:
        qsl_list.append(qsl_list[-1] + length)
    # Give query_start_loc and positions optional extra trailing elements when requested
    extra = case["extra_tail"]
    qsl_cpu = torch.tensor(
        qsl_list + [num_tokens] * extra, dtype=case["qsl_dtype"], device="cpu"
    )

    pos_parts = []
    for r, length in enumerate(lens):
        if length > 0:
            start = case["pos_offset"] + r * 7
            pos_parts.append(
                torch.arange(start, start + length, dtype=case["pos_dtype"])
            )
    if pos_parts:
        pos_core = torch.cat(pos_parts)
    else:
        pos_core = torch.empty(0, dtype=case["pos_dtype"])
    if extra > 0:
        pos_cpu = torch.cat([pos_core, torch.zeros(extra, dtype=case["pos_dtype"])])
    else:
        pos_cpu = pos_core

    vbs = bs * cp_world
    max_pos = int(pos_core.max().item()) if num_tokens > 0 else 0
    maxb = max(2, (max_pos // vbs) + 3)
    rows = max(1, nreq + (2 if extra else 0))
    base_num = 3_000_000 if case["large_block_num"] else 0
    if case["layout"] == "strided_2d":
        stride0 = maxb + 19
        raw_btab = (
            torch.randint(1, 2000, (rows, stride0), generator=gen, dtype=torch.int64)
            + base_num
        ).to(case["btab_dtype"])
        btab_dev = raw_btab.to(device)[:, :maxb]
        btab_stride = stride0
    elif case["layout"] == "flat_1d":
        stride0 = maxb + 7
        raw_btab = (
            torch.randint(1, 2000, (rows * stride0,), generator=gen, dtype=torch.int64)
            + base_num
        ).to(case["btab_dtype"])
        btab_dev = raw_btab.to(device)
        btab_stride = stride0
    elif case["layout"] == "col1_T":
        raw_btab = (
            torch.randint(1, 2000, (1, rows), generator=gen, dtype=torch.int64)
            + base_num
        ).to(case["btab_dtype"])
        btab_dev = raw_btab.to(device).T
        btab_stride = btab_dev.stride(0)
    elif case["layout"] == "col1_padded":
        raw_btab = (
            torch.randint(1, 2000, (rows, 4), generator=gen, dtype=torch.int64)
            + base_num
        ).to(case["btab_dtype"])
        btab_dev = raw_btab.to(device)[:, ::4]
        btab_stride = btab_dev.stride(0)
    else:
        raw_btab = (
            torch.randint(1, 2000, (rows, maxb), generator=gen, dtype=torch.int64)
            + base_num
        ).to(case["btab_dtype"])
        btab_dev = raw_btab.to(device)
        btab_stride = maxb

    backing_len = GUARD + maxtok + extra + GUARD
    backing = torch.full((backing_len,), SENTINEL, dtype=torch.int64, device=device)
    # Distinguish pre-existing values inside [0:maxtok] from both pad_id and SENTINEL
    if maxtok > 0:
        backing[GUARD : GUARD + maxtok] = SENTINEL - 13
    slot_view = backing[GUARD : GUARD + maxtok + extra]

    return {
        "args": (
            nreq,
            num_tokens,
            maxtok,
            qsl_cpu.to(device),
            pos_cpu.to(device),
            btab_dev,
            btab_stride,
            bs,
            slot_view,
            cp_world,
            cp_rank,
            cp_inter,
            case["pad_id"],
        ),
        "backing": backing,
    }


def run_case(op, case, device=flaggems_vllm.device):
    """Run `case` on `device` and compare the whole output backing (guard
    elements included) against the CPU oracle."""
    ref = _build(case, "cpu")
    _oracle_full(
        ref["args"][0],
        ref["args"][1],
        ref["args"][2],
        ref["args"][3],
        ref["args"][4],
        ref["args"][5],
        ref["args"][6],
        ref["args"][7],
        ref["backing"],
        GUARD,
        cp_world_size=ref["args"][9],
        cp_rank=ref["args"][10],
        cp_kv_cache_interleave_size=ref["args"][11],
        pad_id=ref["args"][12],
    )
    actual = _build(case, device)
    # Default-argument call path exercised when CP=(1,0,1) and pad_id==-1
    if case["cp"] == (1, 0, 1) and case["pad_id"] == -1:
        ret = op(*actual["args"][:9])
    else:
        ret = op(*actual["args"])
    torch.cuda.synchronize(device)
    assert ret is None
    assert torch.equal(actual["backing"].cpu(), ref["backing"])


@pytest.mark.compute_slot_mappings
@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend selects versions")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case", HYGON_CASES, ids=BY_ID)
def test_compute_slot_mappings_backend_versions(monkeypatch, version, case):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    run_case(flaggems_vllm.compute_slot_mappings, case)


def _valid_args():
    device = flaggems_vllm.device
    nreq, num_tokens, maxtok, bs = 3, 12, 32, 16
    qsl = torch.tensor([0, 4, 9, 12], dtype=torch.int32, device=device)
    pos = torch.arange(12, dtype=torch.int32, device=device)
    btab = torch.arange(12, dtype=torch.int32, device=device).reshape(3, 4)
    out = torch.full((maxtok,), -1, dtype=torch.int64, device=device)
    return (
        nreq,
        num_tokens,
        maxtok,
        qsl,
        pos,
        btab,
        btab.stride(0),
        bs,
        out,
        1,
        0,
        1,
        -1,
    )


def _with_arg(args, idx, val):
    items = list(args)
    items[idx] = val
    return tuple(items)


def _aliased_qsl(args):
    out = args[8]
    view = torch.empty(0, dtype=torch.int32, device=out.device).set_(
        out.untyped_storage(), 0, (args[0] + 1,), (1,)
    )
    return _with_arg(args, 3, view)


def _aliased_pos(args):
    out = args[8]
    view = torch.empty(0, dtype=torch.int32, device=out.device).set_(
        out.untyped_storage(), 0, (args[1],), (1,)
    )
    return _with_arg(args, 4, view)


def _aliased_btab(args):
    out = args[8]
    view = torch.empty(0, dtype=torch.int32, device=out.device).set_(
        out.untyped_storage(), 0, (args[0], 4), (4, 1)
    )
    return _with_arg(args, 5, view)


def _aliased_nonzero_offset(args):
    buf = torch.full((64,), -1, dtype=torch.int64, device=args[8].device)
    out_slice = buf[16 : 16 + args[2]]
    pos_slice = buf[:12].view(torch.int32)[: args[1]]
    items = list(args)
    items[4] = pos_slice
    items[8] = out_slice
    return tuple(items)


def _aliased_pos_zero_tokens(args):
    out = args[8]
    qsl_zero = torch.zeros((args[0] + 1,), dtype=torch.int32, device=out.device)
    pos_view = torch.empty(0, dtype=torch.int32, device=out.device).set_(
        out.untyped_storage(), 0, (4,), (1,)
    )
    items = list(args)
    items[1] = 0
    items[3] = qsl_zero
    items[4] = pos_view
    return tuple(items)


def _strided_out(args):
    buf = torch.full((args[2] * 2,), -1, dtype=torch.int64, device=args[8].device)
    return _with_arg(args, 8, buf[::2])


def _strided_btab_cols(args):
    buf = torch.zeros((args[0], 8), dtype=torch.int32, device=args[8].device)
    sub = buf[:, ::2]
    items = list(args)
    items[5] = sub
    items[6] = sub.stride(0)
    return tuple(items)


def _all_cpu(args):
    items = list(args)
    for idx in (3, 4, 5, 8):
        items[idx] = items[idx].cpu()
    return tuple(items)


def _all_meta(args):
    items = list(args)
    for idx in (3, 4, 5, 8):
        items[idx] = torch.empty_like(items[idx], device="meta")
    return tuple(items)


def _overflow_maxtok(args):
    big = 2**31 - 1
    out = torch.empty(1, dtype=torch.int64, device=args[8].device).expand(big)
    return _with_arg(_with_arg(args, 2, big), 8, out)


def _overflow_nreq(args):
    big_nreq = 2**31 - 1
    qsl = torch.zeros(1, dtype=torch.int32, device=args[8].device).expand(big_nreq + 1)
    btab = torch.zeros((1, 4), dtype=torch.int32, device=args[8].device).expand(
        big_nreq, 4
    )
    items = list(args)
    items[0] = big_nreq
    items[3] = qsl
    items[5] = btab
    return tuple(items)


UNSUPPORTED = [
    ("negative_num_reqs", lambda a: _with_arg(a, 0, -1), ValueError, "0 <= num_reqs"),
    (
        "negative_num_tokens",
        lambda a: _with_arg(a, 1, -1),
        ValueError,
        "0 <= num_tokens",
    ),
    (
        "num_tokens_exceeds_max",
        lambda a: _with_arg(a, 1, a[2] + 1),
        ValueError,
        "max_num_tokens",
    ),
    ("zero_block_size", lambda a: _with_arg(a, 7, 0), ValueError, "block_size"),
    (
        "negative_btab_stride",
        lambda a: _with_arg(a, 6, -1),
        ValueError,
        "block_table_stride",
    ),
    (
        "invalid_cp_world_size",
        lambda a: _with_arg(a, 9, 0),
        ValueError,
        "cp_world_size",
    ),
    (
        "invalid_cp_rank",
        lambda a: _with_arg(_with_arg(a, 9, 2), 10, 2),
        ValueError,
        "cp_rank",
    ),
    (
        "invalid_cp_interleave",
        lambda a: _with_arg(a, 11, 0),
        ValueError,
        "cp_kv_cache_interleave_size",
    ),
    ("qsl_2d", lambda a: _with_arg(a, 3, a[3].unsqueeze(0)), ValueError, "expected 1D"),
    (
        "btab_3d",
        lambda a: _with_arg(a, 5, a[5].unsqueeze(0)),
        ValueError,
        "1D/2D block_table",
    ),
    (
        "qsl_too_short",
        lambda a: _with_arg(a, 3, a[3][: a[0]]),
        ValueError,
        "query_start_loc is shorter",
    ),
    (
        "positions_too_short",
        lambda a: _with_arg(a, 4, a[4][: a[1] - 1]),
        ValueError,
        "positions is shorter",
    ),
    (
        "slot_mapping_too_short",
        lambda a: _with_arg(a, 8, a[8][: a[2] - 1]),
        ValueError,
        "slot_mapping is shorter",
    ),
    (
        "btab_too_few_rows",
        lambda a: _with_arg(a, 5, a[5][: a[0] - 1]),
        ValueError,
        "block_table has fewer rows",
    ),
    (
        "float_qsl",
        lambda a: _with_arg(a, 3, a[3].float()),
        NotImplementedError,
        "query_start_loc must be",
    ),
    (
        "int16_positions",
        lambda a: _with_arg(a, 4, a[4].to(torch.int16)),
        NotImplementedError,
        "positions must be",
    ),
    (
        "float_btab",
        lambda a: _with_arg(a, 5, a[5].float()),
        NotImplementedError,
        "block_table must be",
    ),
    (
        "int32_slot_mapping",
        lambda a: _with_arg(a, 8, a[8].to(torch.int32)),
        NotImplementedError,
        "slot_mapping must be int64",
    ),
    ("cpu_tensors", _all_cpu, NotImplementedError, "must be on one"),
    ("meta_tensors", _all_meta, NotImplementedError, "must be on one"),
    (
        "positions_on_cpu",
        lambda a: _with_arg(a, 4, a[4].cpu()),
        ValueError,
        "must be on one device",
    ),
    (
        "slot_mapping_on_cpu",
        lambda a: _with_arg(a, 8, a[8].cpu()),
        ValueError,
        "must be on one device",
    ),
    ("overflow_max_num_tokens", _overflow_maxtok, NotImplementedError, "int32 range"),
    ("overflow_num_reqs", _overflow_nreq, NotImplementedError, "int32 range"),
    ("strided_slot_mapping", _strided_out, NotImplementedError, "unit inner stride"),
    ("strided_btab_cols", _strided_btab_cols, NotImplementedError, "unit inner stride"),
    ("aliased_qsl", _aliased_qsl, NotImplementedError, "share storage"),
    ("aliased_positions", _aliased_pos, NotImplementedError, "share storage"),
    ("aliased_btab", _aliased_btab, NotImplementedError, "share storage"),
    (
        "aliased_nonzero_offset",
        _aliased_nonzero_offset,
        NotImplementedError,
        "share storage",
    ),
    (
        "aliased_pos_zero_tokens",
        _aliased_pos_zero_tokens,
        NotImplementedError,
        "share storage",
    ),
]


@pytest.mark.compute_slot_mappings
@pytest.mark.skipif(
    not ON_HYGON, reason="only the Hygon backend reads GET_FLAGGEMS_VERSION"
)
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "break_input,exc_cls,match",
    [(fn, cls, m) for _, fn, cls, m in UNSUPPORTED],
    ids=[name for name, _, _, _ in UNSUPPORTED],
)
def test_compute_slot_mappings_rejects_unsupported_inputs(
    monkeypatch, version, break_input, exc_cls, match
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    with pytest.raises(exc_cls, match=match):
        flaggems_vllm.compute_slot_mappings(*break_input(_valid_args()))


class _LaunchRecorder:
    """Stands in for a Triton kernel and notes each launch and BLOCK."""

    def __init__(self, name, launches):
        self.name, self.launches = name, launches

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append(
            (self.name, kwargs.get("BLOCK"))
        )


@pytest.mark.compute_slot_mappings
@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend selects versions")
def test_compute_slot_mappings_version_dispatch(monkeypatch):
    """Runs on its own: the TLE state starts cleared whatever ran before, `v0`
    has to leave it cleared and every TLE version has to load HCU TLE through
    the real initializer."""
    backend = importlib.import_module(
        "flaggems_vllm.runtime.backend._hygon.ops.compute_slot_mappings"
    )
    op = flaggems_vllm.compute_slot_mappings
    assert op is backend.compute_slot_mappings

    small = next(c for c in HYGON_CASES if c["id"] == SMALL_CASE_ID)
    small_args = _build(small, flaggems_vllm.device)["args"][:9]
    large = next(c for c in HYGON_CASES if c["id"] == "two_long_16k_prefill")
    large_args = _build(large, flaggems_vllm.device)["args"][:9]
    packed = next(c for c in HYGON_CASES if c["id"] == "official_128x64_8192_bs128")
    packed_args = _build(packed, flaggems_vllm.device)["args"][:9]
    cp_case = next(c for c in HYGON_CASES if c["id"] == "cp_2r1i16_bs24")
    cp_args = _build(cp_case, flaggems_vllm.device)["args"]
    large_cp = next(c for c in HYGON_CASES if c["id"] == "large_33k_cp")
    large_cp_args = _build(large_cp, flaggems_vllm.device)["args"]
    pack_cp = next(c for c in HYGON_CASES if c["id"] == "pack_varlen_100reqs_cp")
    pack_cp_args = _build(pack_cp, flaggems_vllm.device)["args"]

    def forbidden(*_a, **_k):
        raise AssertionError("TLE initializer was called on v0")

    orig_init = backend._init_hcu_tle
    monkeypatch.setattr(backend, "_tle", None)
    monkeypatch.setattr(backend, "_init_hcu_tle", forbidden)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    run_case(op, small)
    run_case(op, packed)
    assert backend._tle is None

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v9")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        op(*small_args)

    launches = []
    monkeypatch.setattr(backend, "_init_hcu_tle", orig_init)
    for attr, tag in (
        ("_compute_slot_mappings_kernel", "plain"),
        ("_compute_slot_mappings_tle_kernel", "tle"),
        ("_compute_slot_mappings_pack_kernel", "plain_pack"),
        ("_compute_slot_mappings_tle_pack_kernel", "tle_pack"),
        ("_compute_slot_mappings_general_kernel", "plain_gen"),
        ("_compute_slot_mappings_tle_general_kernel", "tle_gen"),
        ("_compute_slot_mappings_pack_general_kernel", "plain_pack_gen"),
        ("_compute_slot_mappings_tle_pack_general_kernel", "tle_pack_gen"),
    ):
        monkeypatch.setattr(backend, attr, _LaunchRecorder(tag, launches))

    for ver, exp_small, exp_large, exp_pack, exp_cp, exp_lcp, exp_pcp in (
        (
            "v0",
            ("plain", 512),
            ("plain", 512),
            ("plain_pack", None),
            ("plain_gen", 512),
            ("plain_gen", 512),
            ("plain_pack_gen", None),
        ),
        (
            "v1",
            ("tle", 512),
            ("tle", 1024),
            ("tle_pack", None),
            ("tle_gen", 512),
            ("tle_gen", 1024),
            ("tle_pack_gen", None),
        ),
        (
            "v2",
            ("tle", 512),
            ("tle", 1024),
            ("tle_pack", None),
            ("tle_gen", 512),
            ("tle_gen", 1024),
            ("tle_pack_gen", None),
        ),
        (
            None,
            ("tle", 512),
            ("tle", 1024),
            ("tle_pack", None),
            ("tle_gen", 512),
            ("tle_gen", 1024),
            ("tle_pack_gen", None),
        ),
    ):
        if ver is None:
            monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
        else:
            monkeypatch.setenv("GET_FLAGGEMS_VERSION", ver)
        # Cleared first, so a TLE version has to load HCU TLE in this very call.
        backend._tle = None
        for call_args, expected in (
            (small_args, exp_small),
            (large_args, exp_large),
            (packed_args, exp_pack),
            (cp_args, exp_cp),
            (large_cp_args, exp_lcp),
            (pack_cp_args, exp_pcp),
        ):
            launches.clear()
            op(*call_args)
            assert launches == [expected], (ver, expected, launches)
        wants_tle = ver != "v0"
        assert (backend._tle is not None) is wants_tle, ver


@pytest.mark.compute_slot_mappings
@pytest.mark.skipif(not ON_HYGON, reason="Hygon multi-device test runs on Hygon")
@pytest.mark.parametrize("version", VERSIONS)
def test_compute_slot_mappings_hygon_non_default_device(monkeypatch, version):
    """Tensors on cuda:1 while cuda:0 is current: the backend launches on the
    tensors' card and leaves cuda:0 current afterwards."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 Hygon accelerator devices")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    previous = torch.cuda.current_device()
    torch.cuda.set_device(0)
    target = torch.device("cuda:1")
    try:
        for case_id in (
            SMALL_CASE_ID,  # 2D kernel
            "two_long_16k_prefill",  # large tile (BLOCK=1024 under TLE)
            "official_128x64_8192_bs128",  # packed kernel
            "cp_2r1i16_bs24",  # general kernel (non-pow2 block size, CP)
        ):
            case = next(c for c in HYGON_CASES if c["id"] == case_id)
            run_case(flaggems_vllm.compute_slot_mappings, case, target)
            assert torch.cuda.current_device() == 0
    finally:
        torch.cuda.set_device(previous)


@pytest.mark.compute_slot_mappings
@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend loads HCU TLE")
def test_compute_slot_mappings_tle_missing_primitive(monkeypatch):
    backend = importlib.import_module(
        "flaggems_vllm.runtime.backend._hygon.ops.compute_slot_mappings"
    )
    monkeypatch.setattr(backend, "_tle", None)
    with pytest.raises(NotImplementedError, match="needs HCU TLE"):
        backend._init_hcu_tle(required=("missing.primitive",))
