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

"""CPU-only tests for the pair-split launch-shape helpers (PR #1579 review).

``_pick_block_t`` / ``_pick_head_group`` are pure Python and carry the shape
policy of the pair-split fast path; these tests pin their invariants without
requiring an Ascend device.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

import flaggems_vllm


def _load_rotary_module():
    """Load the Ascend rotary module without its ``ops`` package.

    ``_ascend/ops/__init__.py`` imports every Ascend op, and several of them
    need ``triton.language.extra.cann``. Loading the file directly keeps these
    pure-Python checks running on every backend.
    """
    name = "flaggems_vllm.runtime.backend._ascend.ops.rotary_embedding"
    if name in sys.modules:
        return sys.modules[name]
    path = (
        Path(flaggems_vllm.__file__).parent
        / "runtime"
        / "backend"
        / "_ascend"
        / "ops"
        / "rotary_embedding.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_flaggems_vllm_ascend_rotary_embedding", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_rotary = _load_rotary_module()
_MAX_BLOCK_T = _rotary._MAX_BLOCK_T
_half_pad = _rotary._half_pad
_pick_block_t = _rotary._pick_block_t
_pick_head_group = _rotary._pick_head_group

HEAD_DIMS = [64, 96, 128, 256, 512, 1024]
TOKENS = [1, 2, 8, 128, 4096, 262144, 1048576]
BUDGETS = [512, 2048]


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p *= 2
    return p


def test_block_t_never_below_two():
    """Review: at head_dim=1024 the cap is 1, so the guard must be skipped."""
    for hd in HEAD_DIMS:
        hp = _half_pad(hd)
        for budget in BUDGETS:
            for n_tokens in TOKENS:
                bt = _pick_block_t(n_tokens, hp, budget)
                assert bt >= 2, f"BLOCK_T < 2 miscompiles: hd={hd} budget={budget}"


def test_block_t_respects_ub_budget():
    """Above BLOCK_T >= 2, BLOCK_T never exceeds the UB-derived cap."""
    for hd in HEAD_DIMS:
        hp = _half_pad(hd)
        for budget in BUDGETS:
            cap = _next_pow2(max(1, budget // hp))
            for n_tokens in TOKENS:
                bt = _pick_block_t(n_tokens, hp, budget)
                assert bt <= _MAX_BLOCK_T
                if cap >= 2:
                    assert bt <= cap, f"UB overflow: hd={hd} budget={budget} bt={bt}"
                else:
                    # cap == 1: BLOCK_T=2 is the sanctioned 4 KiB exception
                    assert bt == 2


def test_long_sequences_do_not_widen_block_t():
    """Grid-stride loop handles >65535 blocks; BLOCK_T stays budget-bound."""
    for hd in HEAD_DIMS:
        hp = _half_pad(hd)
        bt_small = _pick_block_t(4096, hp, 2048)
        bt_huge = _pick_block_t(1048576, hp, 2048)
        assert bt_small == bt_huge


@pytest.mark.parametrize("block_t", [8, 64, 128])
def test_head_group_divides_heads(block_t):
    for n_heads in (1, 2, 4, 6, 8, 16):
        for n_tokens in (8, 4096, 262144):
            hg = _pick_head_group(n_tokens, n_heads, block_t)
            assert n_heads % hg == 0
            assert 1 <= hg <= 8


def test_head_group_keeps_programs_in_flight():
    """Single-tile grids keep at least 8 programs (review guidance)."""
    assert _pick_head_group(4, 8, 8) == 1  # 1 tile x 8 heads -> no grouping
    assert _pick_head_group(8192, 8, 64) == 8  # many tiles -> full grouping
