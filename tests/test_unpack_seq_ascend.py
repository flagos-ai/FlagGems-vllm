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

"""Ascend-only coverage for unpack_seq's TensorView path.

Counterpart to tests/test_pack_seq_ascend.py; see that file for why the module
import is deferred into a fixture. unpack has no pad to write, so it has no
byte-specific path -- one-byte dtypes go through the same kernel as the rest.
"""

import importlib

import pytest
import torch

import flaggems_vllm as gems

pytestmark = pytest.mark.unpack_seq_triton

_ASCEND_MODULE = "flaggems_vllm.runtime.backend._ascend.ops.unpack_seq"
_TENSORVIEW_MODULE = "flaggems_vllm.runtime.backend._ascend.tensorview"


@pytest.fixture(scope="module")
def unpack_mod():
    if gems.vendor_name != "ascend" or not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    return importlib.import_module(_ASCEND_MODULE)


@pytest.fixture(scope="module")
def tv_mod(unpack_mod):
    module = importlib.import_module(_TENSORVIEW_MODULE)
    if not module.HAS_TENSORVIEW:
        pytest.skip("this FlagTree has no usable TensorView surface")
    return module


def _inputs(B, Lmax, D, dtype, seed=0):
    """A padded [B, Lmax, D] tensor whose padding is distinct from the data."""
    torch.manual_seed(seed)
    lengths = torch.randint(1, Lmax + 1, (B,), dtype=torch.int32, device=gems.device)
    lengths[0] = Lmax
    N = int(lengths.sum().item())
    body = torch.randint(1, 127, (B, Lmax, D), dtype=torch.uint8, device=gems.device)
    packed = body if dtype == torch.uint8 else body.to(dtype)
    # Poison the padding: anything that leaks out of a tail tile shows up as a
    # mismatch rather than coincidentally matching the reference.
    rows = torch.arange(Lmax, device=gems.device)[None, :] >= lengths[:, None]
    packed[rows] = 0
    return packed.contiguous(), lengths, N


def _both_paths(mod, packed, lengths, B, Lmax, D, N):
    from flaggems_vllm.ops.data_movement import contiguous_copy

    args = (packed, contiguous_copy(lengths, torch.int32), 64, 64, B, Lmax, D, N)
    return mod._unpack_seq_tensorview(*args), mod._unpack_seq_generic(*args)


def _reference(packed, lengths):
    return torch.cat(
        [packed[i, : int(n)] for i, n in enumerate(lengths.tolist())], dim=0
    )


# B = 128 is _SERIAL_PREFIX_MAX_B, so 128 and 256 land on opposite sides of the
# prefix-sum switch. D = 96 is not a power of two, which makes the tile wider
# than the view.
TV_CASES = [
    (8, 64, 128, torch.float16),
    (128, 256, 128, torch.float16),
    (256, 64, 128, torch.float16),
    (4, 2048, 1024, torch.float16),
    (8, 32, 64, torch.float32),
    (6, 48, 96, torch.float16),
    (32, 512, 128, torch.uint8),
    (4, 16, 32, torch.int8),
]


@pytest.mark.parametrize("B, Lmax, D, dtype", TV_CASES)
def test_unpack_seq_tv_matches_generic(unpack_mod, tv_mod, B, Lmax, D, dtype):
    """The fast path must be indistinguishable from the kernel it replaces."""
    packed, lengths, N = _inputs(B, Lmax, D, dtype)
    fast, generic = _both_paths(unpack_mod, packed, lengths, B, Lmax, D, N)
    assert fast.shape == generic.shape and fast.dtype == generic.dtype
    assert torch.equal(fast, generic), "TensorView output differs from generic"
    assert torch.equal(fast, _reference(packed, lengths))


@pytest.mark.parametrize("B", [128, 256])
def test_unpack_seq_prefix_switch_both_branches(unpack_mod, tv_mod, B):
    """Both prefix-sum forms are reachable and give the same answer."""
    serial = B <= unpack_mod._SERIAL_PREFIX_MAX_B
    assert serial is (B == 128), "the switch no longer straddles these B"
    packed, lengths, N = _inputs(B, 64, 128, torch.float16)
    fast, generic = _both_paths(unpack_mod, packed, lengths, B, 64, 128, N)
    assert torch.equal(fast, generic)


def test_unpack_seq_tail_tile_does_not_spill(unpack_mod, tv_mod):
    """A tile straddling a sequence end must not write into the next sequence.

    The output view's shape is the only thing stopping it, so use lengths that
    are deliberately not tile-aligned.
    """
    B, Lmax, D = 12, 130, 64
    torch.manual_seed(1)
    lengths = torch.tensor(
        [1, 2, 3, 5, 7, 63, 65, 127, 129, 130, 64, 128],
        dtype=torch.int32,
        device=gems.device,
    )
    assert lengths.numel() == B and int(lengths.max()) == Lmax
    N = int(lengths.sum().item())
    packed = torch.randint(
        1, 127, (B, Lmax, D), dtype=torch.uint8, device=gems.device
    ).to(torch.float16)
    rows = torch.arange(Lmax, device=gems.device)[None, :] >= lengths[:, None]
    packed[rows] = 0
    packed = packed.contiguous()

    fast, generic = _both_paths(unpack_mod, packed, lengths, B, Lmax, D, N)
    assert torch.equal(fast, generic)
    assert torch.equal(fast, _reference(packed, lengths))
    assert not torch.any(fast == 0), "padding leaked into the packed output"


def test_unpack_seq_falls_back_on_compile_error(unpack_mod, tv_mod, monkeypatch):
    """A toolchain rejection must degrade to generic, not propagate."""

    class CompilationError(Exception):
        pass

    # tensorview._is_compile_error recognises Triton's own error classes by
    # module and name, so mimic one rather than depending on the real build.
    CompilationError.__module__ = "triton.compiler.errors"

    def boom(*args, **kwargs):
        raise CompilationError("pretend bishengir-compile refused this")

    B, Lmax, D = 8, 64, 128
    packed, lengths, N = _inputs(B, Lmax, D, torch.float16)
    # Take the reference before patching: _both_paths would otherwise call the
    # raising stub for its fast half.
    _, generic = _both_paths(unpack_mod, packed, lengths, B, Lmax, D, N)

    monkeypatch.setattr(unpack_mod, "_unpack_seq_tensorview", boom)
    monkeypatch.setattr(tv_mod, "_state", tv_mod._UNKNOWN)
    monkeypatch.setattr(tv_mod, "_STRICT", False)
    out = gems.unpack_seq_triton(packed, lengths, total_tokens=N)

    assert torch.equal(out, generic)
    assert not tv_mod.tensorview_available(), "the failure should be memoized"


def test_unpack_seq_tv_rejects_noncontiguous(unpack_mod, tv_mod):
    """A strided input cannot be addressed by a strided view built from D."""
    B, Lmax, D = 8, 64, 128
    packed, lengths, N = _inputs(B, Lmax, 2 * D, torch.float16)
    view = packed[:, :, ::2]
    assert not view.is_contiguous()
    assert unpack_mod._unpack_tv_eligible(view, 64, 64, B, Lmax, D, N) is False
