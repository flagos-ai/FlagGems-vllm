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

"""Accuracy of kda_gate_cumsum_triton on Ascend and Hygon.

The operator's id in conf/operators.yaml is kda_gate_cumsum_triton, so that is
the marker. The Ascend tests stay as written. On Hygon, v0, v1 and v2 are
checked against a pure-PyTorch CPU golden reference across production shapes,
ragged varlen splits, non-power-of-two head dimensions and chunk sizes, strided
inputs, out-of-bounds chunk_indices guards, unsupported input checks, and
version dispatch.
"""

import importlib
import math

import pytest
import torch

import flaggems_vllm

from .conftest import QUICK_MODE

ON_ASCEND = flaggems_vllm.vendor_name == "ascend"
ON_HYGON = flaggems_vllm.vendor_name == "hygon"
ON_ENFLAME = flaggems_vllm.vendor_name == "enflame"
if flaggems_vllm.vendor_name != "enflame":
    torch_npu = pytest.importorskip("torch_npu")

_DEVICE = "gcu" if flaggems_vllm.vendor_name == "enflame" else "npu"
_SYNC_MOD = getattr(torch, "npu", None)
if flaggems_vllm.vendor_name == "enflame":
    _SYNC_MOD = torch.gcu

CHUNK = 64
# H=4 is the production per-rank head count ([1,T,4,128] with A_log[4] /
# dt_bias[512] in the kernel_details records, TP16-sharded); 32 is a stress
# variant beyond the production shape.
HEAD_COUNTS = (4, 32)
D = 128
LOWER_BOUND = -5.0

# Production context: GLM-5.3-Flash-W8A8 serving profile (random 16k-in /
# 1k-out @ 4-way concurrency, TP16 + EP16, MTP spec=3).  Shape source:
# kernel_details.csv of the per-rank baseline profiles (aggregated in
# analysis/op_catalog.csv).
FULL_CASES = (
    # lens: per-sequence token counts (list)
    # ---- production shapes (kernel_details) ----
    [8192],  # full prefill block (8192 tok, 1 seq)
    [8188],  # spec-boundary block (8192-4 draft tokens)
    [8184],  # spec-boundary block (8192-8)
    [8180],  # spec-boundary block (8192-12)
    [40],  # chunked-prefill tail step
    [36],  # chunked-prefill tail step
    [24],  # chunked-prefill tail step
    # ---- stress shapes ----
    [4096, 4096],  # stress: full block split into 2 requests
    [4096, 2044, 2044],  # stress: ragged 3-request split of a full block
    [
        2048,
        2048,
        2048,
        2048,
    ],  # stress: even 4-way split of a full block (constructed; the profile records step totals only)
)
CASES = (FULL_CASES[0], FULL_CASES[1], FULL_CASES[4]) if QUICK_MODE else FULL_CASES

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend"
    and flaggems_vllm.vendor_name != "hygon"
    and flaggems_vllm.vendor_name != "enflame",
    reason="the optimized KDA gate cumsum targets Ascend and Hygon",
)


def _chunk_indices_host(cu_host, chunk):
    import triton

    idx = []
    for s in range(len(cu_host) - 1):
        n = triton.cdiv(cu_host[s + 1] - cu_host[s], chunk)
        idx.extend((s, c) for c in range(n))
    if not idx:
        return torch.zeros((0, 2), dtype=torch.int64)
    return torch.tensor(idx, dtype=torch.int64)


def _official(g, A_log, dt_bias, cu_host, lower_bound, chunk):
    """Torch reference of the fused safe-gate + chunk-local cumsum semantics."""
    _, T, Hh, Dd = g.shape
    gate = lower_bound * torch.sigmoid(
        (g.float() + dt_bias.view(1, 1, Hh, Dd)) * torch.exp(A_log).view(1, 1, Hh, 1)
    )
    out = torch.empty_like(gate)
    for s in range(len(cu_host) - 1):
        bos, eos = cu_host[s], cu_host[s + 1]
        for cs in range(bos, eos, chunk):
            ce = min(cs + chunk, eos)
            out[0, cs:ce] = gate[0, cs:ce].cumsum(dim=0)
    return out * (1.0 / math.log(2.0))


def _make_inputs(lens, dtype=torch.bfloat16, H=4):
    torch.manual_seed(hash(tuple(lens)) % 100000)
    T = sum(lens)
    cu_host = [0]
    for n in lens:
        cu_host.append(cu_host[-1] + n)
    cu_dev = torch.tensor(cu_host, dtype=torch.int64, device=_DEVICE)
    chunk_indices = _chunk_indices_host(cu_host, CHUNK).to(_DEVICE)
    g = (torch.rand(1, T, H, D, dtype=torch.float32, device=_DEVICE) * 6 - 3).to(dtype)
    A_log = torch.rand(H, dtype=torch.float32, device=_DEVICE) - 2.0
    dt_bias = torch.rand(H * D, dtype=torch.float32, device=_DEVICE) * 0.4 - 0.2
    return g, A_log, dt_bias, cu_dev, chunk_indices, cu_host


def _load_ascendc_op() -> bool:
    """Load the replaced AscendC operator when the vllm-ascend extension is
    available (CI/dev boxes with vllm_ascend installed); plain flaggems
    environments fall back to the torch-chain reference instead."""
    try:
        import os

        import vllm_ascend

        so = os.path.join(
            os.path.dirname(vllm_ascend.__file__),
            "vllm_ascend_C.cpython-312-aarch64-linux-gnu.so",
        )
        if not os.path.exists(so):
            return False
        from vllm_ascend.utils import bootstrap_custom_op_env

        bootstrap_custom_op_env(include_vendor_lib=True)
        torch.ops.load_library(so)
        return hasattr(torch.ops._C_ascend, "kda_gate_cumsum")
    except Exception:
        return False


HAS_ASCENDC = _load_ascendc_op() if ON_ASCEND else False


def _ascendc(g, A_log, dt_bias, cu_dev, chunk_indices, lower_bound, chunk):
    """The exact replaced operator (host contract included: host cu_seqlens)."""
    return torch.ops._C_ascend.kda_gate_cumsum(
        g.contiguous(),
        chunk,
        A_log=A_log.contiguous(),
        dt_bias=dt_bias.contiguous(),
        cu_seqlens=tuple(cu_dev.tolist()),
        use_gate_in_kernel=True,
        safe_gate=True,
        lower_bound=lower_bound,
        layout="BSND",
    )


# Shape provenance: the T values (8192/8180/8184/8188 series and the small
# chunked-prefill tails 56/24/40) are the real per-step token counts recorded
# in the production torch profiler (kernel_details of the GLM-5.3-Flash baseline
# run); the ragged tuples are edge cases beyond the profiled set.


@pytest.mark.kda_gate_cumsum_triton
@pytest.mark.skipif(
    not ON_ASCEND and not ON_ENFLAME, reason="Ascend test path uses npu tensors"
)
@pytest.mark.parametrize("lens", CASES)
@pytest.mark.parametrize("H", HEAD_COUNTS)
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
def test_kda_gate_cumsum_accuracy(lens, H, dtype):
    g, A_log, dt_bias, cu_dev, chunk_indices, cu_host = _make_inputs(lens, dtype, H)
    expected = _official(g, A_log, dt_bias, cu_host, LOWER_BOUND, CHUNK)
    actual = flaggems_vllm.kda_gate_cumsum_triton(
        g, A_log, dt_bias, cu_dev, chunk_indices, LOWER_BOUND, CHUNK
    )
    _SYNC_MOD.synchronize()
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.kda_gate_cumsum_triton
@pytest.mark.skipif(
    not ON_ASCEND and not ON_ENFLAME, reason="Ascend test path uses npu tensors"
)
def test_kda_gate_cumsum_empty_batch():
    g, A_log, dt_bias, cu_dev, chunk_indices, cu_host = _make_inputs([0])
    out = flaggems_vllm.kda_gate_cumsum_triton(
        g, A_log, dt_bias, cu_dev, chunk_indices, LOWER_BOUND, CHUNK
    )
    assert out.shape == g.shape


@pytest.mark.kda_gate_cumsum_triton
@pytest.mark.skipif(not HAS_ASCENDC, reason="vllm_ascend extension not available")
@pytest.mark.parametrize("lens", CASES)
@pytest.mark.parametrize("H", HEAD_COUNTS)
def test_kda_gate_cumsum_matches_ascendc(lens, H):
    """Parity against the exact replaced AscendC operator."""
    g, A_log, dt_bias, cu_dev, chunk_indices, cu_host = _make_inputs(lens, H=H)
    ref = _ascendc(g, A_log, dt_bias, cu_dev, chunk_indices, LOWER_BOUND, CHUNK)
    actual = flaggems_vllm.kda_gate_cumsum_triton(
        g, A_log, dt_bias, cu_dev, chunk_indices, LOWER_BOUND, CHUNK
    )
    _SYNC_MOD.synchronize()
    torch.testing.assert_close(actual, ref, rtol=1e-4, atol=1e-5)


# ----------------------------------------------------------------- Hygon

VERSIONS = ["v0", "v1", "v2"]
SMALL_CASE_ID = "prod_40_h4_d128_c64_bfloat16_int64"
LARGE_CASE_ID = "prod_8192_h4_d128_c64_bfloat16_int64"
SINGLE_TOK_CASE_ID = "edge_1_h4_d128_c64_float16_int32"


def _hygon_seed(case_id: str) -> int:
    acc = 2166136261
    for ch in case_id:
        acc = ((acc ^ ord(ch)) * 16777619) & 0x7FFFFFFF
    return acc


def _hygon_case(
    prefix,
    lens,
    H=4,
    Dd=128,
    chunk=64,
    dtype=torch.bfloat16,
    idx_dtype=torch.int64,
    lower_bound=LOWER_BOUND,
    layout="contiguous",
    oob_extra=False,
):
    lens_str = "_".join(map(str, lens)) if lens else "empty0"
    dt_name = str(dtype).split(".")[-1]
    ix_name = str(idx_dtype).split(".")[-1]
    cid = f"{prefix}_{lens_str}_h{H}_d{Dd}_c{chunk}_{dt_name}_{ix_name}"
    if layout != "contiguous":
        cid += f"_{layout}"
    if oob_extra:
        cid += "_oob"
    if lower_bound != LOWER_BOUND:
        cid += f"_lb{str(lower_bound).replace('-', 'm').replace('.', 'p')}"
    return {
        "id": cid,
        "lens": list(lens),
        "H": H,
        "D": Dd,
        "chunk": chunk,
        "dtype": dtype,
        "idx_dtype": idx_dtype,
        "lower_bound": lower_bound,
        "layout": layout,
        "oob_extra": oob_extra,
    }


HYGON_CASES = []
for _lens in FULL_CASES:
    for _h in HEAD_COUNTS:
        for _dt in (torch.bfloat16, torch.float32):
            if QUICK_MODE and (_lens not in CASES or _h != 4):
                continue
            HYGON_CASES.append(_hygon_case("prod", _lens, H=_h, dtype=_dt))

HYGON_CASES += [
    # Empty inputs
    _hygon_case("edge", [0], H=4, Dd=128),
    _hygon_case("edge", [], H=4, Dd=128),
    _hygon_case("edge", [0, 64, 0, 19], H=4, Dd=128),
    # Single token & non-multiple tails across fp16 / bf16 / fp32 and int32 / int64
    _hygon_case("edge", [1], H=4, Dd=128, dtype=torch.float16, idx_dtype=torch.int32),
    _hygon_case("edge", [17, 65, 3], H=4, Dd=128, dtype=torch.float16),
    _hygon_case("edge", [63, 64, 65], H=4, Dd=128, idx_dtype=torch.int32),
    # Non-power-of-two head dimensions, wider D, H=1, and non-power-of-two chunk_size
    _hygon_case("edge", [130, 45], H=1, Dd=64),
    _hygon_case("edge", [95, 33], H=4, Dd=80),
    _hygon_case("edge", [100], H=4, Dd=192),
    _hygon_case("edge", [200, 77], H=4, Dd=256),
    _hygon_case("edge", [110, 50], H=4, Dd=128, chunk=48),
    _hygon_case("edge", [300], H=4, Dd=128, chunk=128),
    # Alternative lower_bound values (including 0.0)
    _hygon_case("edge", [70], H=4, Dd=128, lower_bound=0.0),
    _hygon_case("edge", [70], H=4, Dd=128, lower_bound=-10.0),
    # Non-contiguous / strided layouts (sliced from fused QKV+gate buffer, strided bias/indices)
    _hygon_case("strided", [128, 40], H=4, Dd=128, layout="strided_g"),
    _hygon_case("strided", [96, 17], H=4, Dd=128, layout="strided_all"),
    # Out-of-bounds chunk_indices rows safely skipped without touching memory
    _hygon_case("guard", [64, 30], H=4, Dd=128, oob_extra=True),
]


def _build_hygon(case, device):
    """Build deterministic inputs on CPU first, then move to device so CPU
    golden and device execution see bit-identical inputs."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_hygon_seed(case["id"]))

    lens = case["lens"]
    Hh, Dd, chunk = case["H"], case["D"], case["chunk"]
    dtype, idx_dtype = case["dtype"], case["idx_dtype"]

    cu_host = [0]
    for n in lens:
        cu_host.append(cu_host[-1] + n)
    T = cu_host[-1]

    cu_cpu = torch.tensor(cu_host, dtype=idx_dtype)
    ci_cpu = _chunk_indices_host(cu_host, chunk).to(idx_dtype)
    if case["oob_extra"] and T > 0:
        extra = torch.tensor(
            [[-1, 0], [len(cu_host) + 3, 0], [0, 9999]], dtype=idx_dtype
        )
        ci_cpu = torch.cat([extra[:1], ci_cpu, extra[1:]], dim=0)

    if case["layout"] == "strided_g":
        # Simulate slicing g out of a wider fused projection [1, T, H + 2, D + 16]
        g_base_cpu = (
            torch.rand((1, T, Hh + 2, Dd + 16), generator=gen, dtype=torch.float32) * 6
            - 3
        ).to(dtype)
        a_base_cpu = torch.rand((Hh,), generator=gen, dtype=torch.float32) - 2.0
        b_base_cpu = (
            torch.rand((Hh * Dd,), generator=gen, dtype=torch.float32) * 0.4 - 0.2
        )
        g_dev_base = g_base_cpu.to(device)
        g = g_dev_base[:, :, 1 : 1 + Hh, :Dd]
        A_log = a_base_cpu.to(device)
        dt_bias = b_base_cpu.to(device)
        cu_dev = cu_cpu.to(device)
        ci_dev = ci_cpu.to(device)
    elif case["layout"] == "strided_all":
        g_base_cpu = (
            torch.rand(
                (1, T * 2 if T > 0 else 0, Hh, Dd * 2),
                generator=gen,
                dtype=torch.float32,
            )
            * 6
            - 3
        ).to(dtype)
        a_base_cpu = torch.rand((Hh * 2,), generator=gen, dtype=torch.float32) - 2.0
        b_base_cpu = (
            torch.rand((Hh * Dd * 2,), generator=gen, dtype=torch.float32) * 0.4 - 0.2
        )
        cu_pad_cpu = torch.stack([cu_cpu, cu_cpu], dim=1)
        ci_pad_cpu = torch.zeros((ci_cpu.shape[0], 4), dtype=idx_dtype)
        ci_pad_cpu[:, 0] = ci_cpu[:, 0]
        ci_pad_cpu[:, 2] = ci_cpu[:, 1]
        g = g_base_cpu.to(device)[:, ::2, :, ::2]
        A_log = a_base_cpu.to(device)[::2]
        dt_bias = b_base_cpu.to(device)[::2]
        cu_dev = cu_pad_cpu.to(device)[:, 0]
        ci_dev = ci_pad_cpu.to(device)[:, ::2]
    else:
        g_cpu = (
            torch.rand((1, T, Hh, Dd), generator=gen, dtype=torch.float32) * 6 - 3
        ).to(dtype)
        a_cpu = torch.rand((Hh,), generator=gen, dtype=torch.float32) - 2.0
        b_cpu = torch.rand((Hh * Dd,), generator=gen, dtype=torch.float32) * 0.4 - 0.2
        g = g_cpu.to(device)
        A_log = a_cpu.to(device)
        dt_bias = b_cpu.to(device)
        cu_dev = cu_cpu.to(device)
        ci_dev = ci_cpu.to(device)

    return (g, A_log, dt_bias, cu_dev, ci_dev, case["lower_bound"], chunk), cu_host


def _tensor_or_scalar_equal(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return torch.equal(a.cpu(), b.cpu())
    return a == b


def run_case(op, case):
    """Run one case on the device and compare against the independent CPU oracle."""
    cpu_args, cu_host = _build_hygon(case, "cpu")
    expected = _official(
        cpu_args[0],
        cpu_args[1],
        cpu_args[2],
        cu_host,
        cpu_args[5],
        cpu_args[6],
    )

    dev_args, _ = _build_hygon(case, flaggems_vllm.device)
    snapshots = [
        arg.clone() if isinstance(arg, torch.Tensor) else arg for arg in dev_args
    ]
    actual = op(*dev_args)
    torch.cuda.synchronize()

    for arg, snap in zip(dev_args, snapshots):
        assert _tensor_or_scalar_equal(arg, snap), "operator modified an input tensor"
    assert actual.dtype == torch.float32
    assert actual.shape == expected.shape
    assert actual.is_contiguous()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.kda_gate_cumsum_triton
@pytest.mark.skipif(
    not ON_HYGON and not ON_ENFLAME, reason="Hygon backend accuracy suite"
)
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case", HYGON_CASES, ids=[c["id"] for c in HYGON_CASES])
def test_kda_gate_cumsum_triton_hygon(monkeypatch, version, case):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    run_case(flaggems_vllm.kda_gate_cumsum_triton, case)


def _valid_inputs(device=None):
    target = flaggems_vllm.device if device is None else device
    args, _ = _build_hygon(_hygon_case("valid", [16], H=4, Dd=128), target)
    return args


UNSUPPORTED = [
    (
        "not_a_tensor",
        lambda g, a, b, cu, ci, lb, ch: ([1.0], a, b, cu, ci, lb, ch),
        "must be tensors",
    ),
    (
        "cpu_tensors",
        lambda g, a, b, cu, ci, lb, ch: (
            g.cpu(),
            a.cpu(),
            b.cpu(),
            cu.cpu(),
            ci.cpu(),
            lb,
            ch,
        ),
        "must be on one",
    ),
    (
        "mixed_device",
        lambda g, a, b, cu, ci, lb, ch: (g, a.cpu(), b, cu, ci, lb, ch),
        "must be on one",
    ),
    (
        "g_float64",
        lambda g, a, b, cu, ci, lb, ch: (g.to(torch.float64), a, b, cu, ci, lb, ch),
        "g dtype",
    ),
    (
        "a_log_bfloat16",
        lambda g, a, b, cu, ci, lb, ch: (g, a.to(torch.bfloat16), b, cu, ci, lb, ch),
        "A_log and dt_bias",
    ),
    (
        "dt_bias_float16",
        lambda g, a, b, cu, ci, lb, ch: (g, a, b.to(torch.float16), cu, ci, lb, ch),
        "A_log and dt_bias",
    ),
    (
        "cu_float32",
        lambda g, a, b, cu, ci, lb, ch: (g, a, b, cu.to(torch.float32), ci, lb, ch),
        "cu_seqlens",
    ),
    (
        "ci_int16",
        lambda g, a, b, cu, ci, lb, ch: (g, a, b, cu, ci.to(torch.int16), lb, ch),
        "int32 or int64",
    ),
    (
        "g_3d",
        lambda g, a, b, cu, ci, lb, ch: (g[0], a, b, cu, ci, lb, ch),
        "4D",
    ),
    (
        "g_batch2",
        lambda g, a, b, cu, ci, lb, ch: (g.expand(2, -1, -1, -1), a, b, cu, ci, lb, ch),
        "expected g shape",
    ),
    (
        "a_log_wrong_len",
        lambda g, a, b, cu, ci, lb, ch: (g, a[:-1], b, cu, ci, lb, ch),
        "expected A_log shape",
    ),
    (
        "dt_bias_wrong_len",
        lambda g, a, b, cu, ci, lb, ch: (g, a, b[:-1], cu, ci, lb, ch),
        "expected dt_bias shape",
    ),
    (
        "cu_too_short_for_nonempty",
        lambda g, a, b, cu, ci, lb, ch: (g, a, b, cu[:1], ci, lb, ch),
        "cu_seqlens",
    ),
    (
        "ci_wrong_cols",
        lambda g, a, b, cu, ci, lb, ch: (g, a, b, cu, ci[:, :1], lb, ch),
        "expected chunk_indices shape",
    ),
    (
        "ci_empty_for_nonempty_t",
        lambda g, a, b, cu, ci, lb, ch: (g, a, b, cu, ci[:0], lb, ch),
        "chunk_indices cannot be empty",
    ),
    (
        "chunk_zero",
        lambda g, a, b, cu, ci, lb, ch: (g, a, b, cu, ci, lb, 0),
        "chunk_size",
    ),
    (
        "chunk_too_large",
        lambda g, a, b, cu, ci, lb, ch: (g, a, b, cu, ci, lb, 2048),
        "chunk_size",
    ),
    (
        "lower_bound_bool",
        lambda g, a, b, cu, ci, lb, ch: (g, a, b, cu, ci, True, ch),
        "lower_bound",
    ),
]


@pytest.mark.kda_gate_cumsum_triton
@pytest.mark.skipif(
    not ON_HYGON and not ON_ENFLAME,
    reason="only the Hygon backend reads GET_FLAGGEMS_VERSION",
)
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(
    "break_input,match",
    [(fn, match) for _, fn, match in UNSUPPORTED],
    ids=[name for name, _, _ in UNSUPPORTED],
)
def test_kda_gate_cumsum_triton_rejects_unsupported_inputs(
    monkeypatch, version, break_input, match
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    with pytest.raises((NotImplementedError, ValueError), match=match):
        flaggems_vllm.kda_gate_cumsum_triton(*break_input(*_valid_inputs()))


class _LaunchRecorder:
    """Stands in for a Triton kernel and notes each launch."""

    def __init__(self, name, launches):
        self.name, self.launches = name, launches

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append(self.name)


@pytest.mark.kda_gate_cumsum_triton
@pytest.mark.skipif(not ON_HYGON, reason="only the Hygon backend selects versions")
def test_kda_gate_cumsum_triton_version_dispatch(monkeypatch):
    backend = importlib.import_module(
        "flaggems_vllm.runtime.backend._hygon.ops.kda_gate_cumsum_triton"
    )
    op = flaggems_vllm.kda_gate_cumsum_triton
    assert op is backend.kda_gate_cumsum_triton

    small = next(c for c in HYGON_CASES if c["id"] == SMALL_CASE_ID)
    large = next(c for c in HYGON_CASES if c["id"] == LARGE_CASE_ID)
    single_tok = next(c for c in HYGON_CASES if c["id"] == SINGLE_TOK_CASE_ID)
    small_args, _ = _build_hygon(small, flaggems_vllm.device)
    large_args, _ = _build_hygon(large, flaggems_vllm.device)
    single_args, _ = _build_hygon(single_tok, flaggems_vllm.device)

    def forbidden(*_a, **_kw):
        raise AssertionError("TLE initializer was called")

    monkeypatch.setattr(backend, "_init_hcu_tle", forbidden)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    run_case(op, small)
    run_case(op, large)
    run_case(op, single_tok)

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v3")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        op(*small_args)

    launches = []
    monkeypatch.setattr(backend, "_init_hcu_tle", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        backend, "_kda_gate_cumsum_triton_tle_kernel", _LaunchRecorder("tle", launches)
    )
    monkeypatch.setattr(
        backend, "_kda_gate_cumsum_triton_kernel", _LaunchRecorder("plain", launches)
    )
    for version, expected in (
        ("v0", ["plain", "plain", "plain"]),
        ("v1", ["tle", "tle", "tle"]),
        ("v2", ["tle", "tle", "tle"]),
        (None, ["tle", "tle", "tle"]),
    ):
        if version:
            monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        else:
            monkeypatch.delenv("GET_FLAGGEMS_VERSION")
        launches.clear()
        op(*small_args)
        op(*large_args)
        op(*single_args)
        assert launches == expected, (version, launches)
