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

"""Ascend-only coverage for pack_seq's TensorView path.

tests/test_pack_seq.py pins the operator's behaviour and runs everywhere. This
file covers what is specific to the Ascend override and cannot be seen from
outside it: that the TensorView kernels agree with the generic kernel bit for
bit, that each routing gate sends a call where it is meant to, and that the
fallback hands the call back to the generic kernel when TensorView cannot be
used.

The module import is deferred into a fixture: on a non-Ascend backend
`_ascend.ops.pack_seq` pulls in torch_npu, so importing it at module scope would
turn a skip into a collection error.
"""

import importlib

import pytest
import torch

import flaggems_vllm as gems

pytestmark = pytest.mark.pack_seq_triton

_ASCEND_MODULE = "flaggems_vllm.runtime.backend._ascend.ops.pack_seq"
_TENSORVIEW_MODULE = "flaggems_vllm.runtime.backend._ascend.tensorview"


@pytest.fixture(scope="module")
def pack_mod():
    if gems.vendor_name != "ascend" or not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return importlib.import_module(_ASCEND_MODULE)


@pytest.fixture(scope="module")
def tv_mod(pack_mod):
    module = importlib.import_module(_TENSORVIEW_MODULE)
    if not module.HAS_TENSORVIEW:
        pytest.skip("this FlagTree has no usable TensorView surface")
    return module


def _inputs(B, Lmax, D, dtype, seed=0):
    """Ragged lengths with one sequence pinned to Lmax, and matching input."""
    torch.manual_seed(seed)
    lengths = torch.randint(1, Lmax + 1, (B,), dtype=torch.int32, device=gems.device)
    lengths[0] = Lmax
    N = int(lengths.sum().item())
    raw = torch.randint(0, 127, (N, D), dtype=torch.uint8, device=gems.device)
    if dtype == torch.uint8:
        x = raw
    elif dtype == torch.int8:
        x = (raw.to(torch.int16) - 64).to(torch.int8)
    else:
        x = raw.to(dtype)
    return x, lengths, N


def _both_paths(mod, x, lengths, pad, B, Lmax, D, N):
    from flaggems_vllm.ops.data_movement import contiguous_copy

    is_uint8 = x.dtype == torch.uint8
    args = (
        x,
        contiguous_copy(lengths, torch.int32),
        int(pad) if is_uint8 else float(pad),
        is_uint8,
        64,
        64,
        B,
        Lmax,
        D,
        N,
    )
    return mod._pack_seq_tensorview(*args), mod._pack_seq_generic(*args)


# B = 128 is _SERIAL_PREFIX_MAX_B, so 128 and 256 land on opposite sides of the
# prefix-sum switch. uint8 at 32x512x128 is above _BYTE_FILL_MIN_ELEMS and so
# takes the fill-then-store path; D = 96 is not a power of two, which makes the
# tile wider than the view.
TV_CASES = [
    (8, 64, 128, torch.float16, -1.0),
    (128, 256, 128, torch.float16, -1.0),
    (256, 64, 128, torch.float16, -1.0),
    (4, 2048, 1024, torch.float16, -1.0),
    (8, 32, 64, torch.float32, 0.0),
    (6, 48, 96, torch.float16, 2.5),
    (32, 512, 128, torch.uint8, 7),
    (16, 128, 128, torch.uint8, 0),
]


@pytest.mark.parametrize("B, Lmax, D, dtype, pad", TV_CASES)
def test_pack_seq_tv_matches_generic(pack_mod, tv_mod, B, Lmax, D, dtype, pad):
    """The fast path must be indistinguishable from the kernel it replaces."""
    x, lengths, N = _inputs(B, Lmax, D, dtype)
    fast, generic = _both_paths(pack_mod, x, lengths, pad, B, Lmax, D, N)
    assert fast.shape == generic.shape and fast.dtype == generic.dtype
    assert torch.equal(fast, generic), "TensorView output differs from generic"


@pytest.mark.parametrize(
    "B, Lmax, D, dtype, expected",
    [
        # uint8 is eligible only once the output is large enough to absorb the
        # extra fill launch; below that it stays on the generic kernel.
        (16, 128, 128, torch.uint8, True),  # exactly _BYTE_FILL_MIN_ELEMS
        (8, 64, 128, torch.uint8, False),  # half of it
        (3, 5, 64, torch.uint8, False),
        # Signed bytes keep the generic kernel's fp32 pad semantics.
        (16, 128, 128, torch.int8, False),
        (16, 128, 128, torch.float16, True),
    ],
)
def test_pack_seq_tv_eligibility_gates(pack_mod, tv_mod, B, Lmax, D, dtype, expected):
    x, lengths, N = _inputs(B, Lmax, D, dtype)
    assert pack_mod._pack_tv_eligible(x, 64, 64, B, Lmax, D, N) is expected


def test_pack_seq_byte_path_routes_and_agrees(pack_mod, tv_mod, monkeypatch):
    """uint8 above the gate goes through the fill + store pair, and is correct."""
    B, Lmax, D = 16, 128, 128
    x, lengths, N = _inputs(B, Lmax, D, torch.uint8)
    assert B * Lmax * D >= pack_mod._BYTE_FILL_MIN_ELEMS

    launched = []
    for name in ("_pack_seq_fill_kernel", "_pack_seq_tv_bytes_kernel"):
        original = getattr(pack_mod, name)

        class Recorder:
            def __init__(self, inner, tag):
                self._inner = inner
                self._tag = tag

            def __getitem__(self, grid):
                launched.append(self._tag)
                return self._inner[grid]

        monkeypatch.setattr(pack_mod, name, Recorder(original, name))

    fast, generic = _both_paths(pack_mod, x, lengths, 7, B, Lmax, D, N)
    assert launched == ["_pack_seq_fill_kernel", "_pack_seq_tv_bytes_kernel"]
    assert torch.equal(fast, generic)
    # The pad has to reach the rows past each sequence, which is the whole
    # reason the fill kernel exists.
    for i, n in enumerate(lengths.tolist()):
        if n < Lmax:
            assert torch.all(fast[i, n:] == 7), "pad missing past sequence %d" % i


@pytest.mark.parametrize("B", [128, 256])
def test_pack_seq_prefix_switch_both_branches(pack_mod, tv_mod, B):
    """Both prefix-sum forms are reachable and give the same answer."""
    serial = B <= pack_mod._SERIAL_PREFIX_MAX_B
    assert serial is (B == 128), "the switch no longer straddles these B"
    x, lengths, N = _inputs(B, 64, 128, torch.float16)
    fast, generic = _both_paths(pack_mod, x, lengths, -1.0, B, 64, 128, N)
    assert torch.equal(fast, generic)


def test_pack_seq_falls_back_on_compile_error(pack_mod, tv_mod, monkeypatch):
    """A toolchain rejection must degrade to generic, not propagate."""

    class CompilationError(Exception):
        pass

    # tensorview._is_compile_error recognises Triton's own error classes by
    # module and name, so mimic one rather than depending on the real build.
    CompilationError.__module__ = "triton.compiler.errors"

    def boom(*args, **kwargs):
        raise CompilationError("pretend bishengir-compile refused this")

    B, Lmax, D = 8, 64, 128
    x, lengths, N = _inputs(B, Lmax, D, torch.float16)
    # Take the reference before patching: _both_paths would otherwise call the
    # raising stub for its fast half.
    _, generic = _both_paths(pack_mod, x, lengths, -1.0, B, Lmax, D, N)

    monkeypatch.setattr(pack_mod, "_pack_seq_tensorview", boom)
    monkeypatch.setattr(tv_mod, "_state", tv_mod._UNKNOWN)
    monkeypatch.setattr(tv_mod, "_STRICT", False)
    out = gems.pack_seq_triton(x, lengths, -1.0, max_length=Lmax)

    assert torch.equal(out, generic)
    assert not tv_mod.tensorview_available(), "the failure should be memoized"


def test_pack_seq_tv_rejects_noncontiguous(pack_mod, tv_mod):
    """A strided input cannot be addressed by a strided view built from D."""
    B, Lmax, D = 8, 64, 128
    x, lengths, N = _inputs(B, Lmax, 2 * D, torch.float16)
    view = x[:, ::2]
    assert not view.is_contiguous()
    assert pack_mod._pack_tv_eligible(view, 64, 64, B, Lmax, D, N) is False
