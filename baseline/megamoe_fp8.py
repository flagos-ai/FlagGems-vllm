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

"""Hygon BW1101 (gfx938) FP8 MegaMoE native DeepGEMM baseline.

Centralizes ``deepgemm.mega.mega_moe`` discovery, symmetric buffer lifecycle,
weight transformation, input preprocessing, real-inference shape tables, and
native tolerance bounds so both ``tests/test_megamoe.py`` and
``benchmark/test_megamoe.py`` depend one-way on ``baseline/``.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import torch
import torch.distributed as dist

OP_NAME = "megamoe_fp8"
DTYPES = [torch.bfloat16]
IS_INPLACE = False

HIDDEN = 5120
INTERMEDIATE = 2304
NUM_EXPERTS = 384
TOP_K = 6
NUM_RANKS = 8
ACTIVATION_CLAMP = 10.0

# gfx938, 8 ranks x 44 real-inference shapes (1,663,303,680 BF16 elements).
# Against installed Hygon native deepgemm.mega.mega_moe (per-token 2304-wide
# qA2 vs FlagTree per-group 128/384-wide qA2), measured max_rel_l2 = 0.025999,
# worst_row_rel_l2 = 0.039362, min_cos = 0.999662, max_abs = 0.047852, and
# 0 elements outside atol = rtol = 2^-4 (0.0625).
FP8_NATIVE_RTOL = 2**-4
FP8_NATIVE_ATOL = 2**-4
FP8_NATIVE_REL_L2_LIMIT = 0.035

# Real-inference EP8 shape suite on BW1101 (gfx938):
# 6 Decode Graph buckets + 38 Prefill Eager buckets = 44 shapes total.
DECODE_SHAPES = (
    ("decode8", 8, 1, "graph"),
    ("decode8c4", 8, 4, "graph"),
    ("decode8c8", 8, 8, "graph"),
    ("decode16", 16, 16, "graph"),
    ("decode24", 24, 24, "graph"),
    ("decode32", 32, 32, "graph"),
)
PREFILL_TOKENS = (
    16,
    32,
    120,
    128,
    232,
    240,
    248,
    256,
    296,
    304,
    312,
    344,
    352,
    376,
    384,
    432,
    488,
    496,
    504,
    512,
    560,
    632,
    640,
    664,
    672,
    680,
    688,
    696,
    744,
    752,
    760,
    768,
    888,
    896,
    1000,
    1008,
    1016,
    1024,
)
PREFILL_SHAPES = tuple(
    (f"prefill{tokens}", tokens, tokens, "eager") for tokens in PREFILL_TOKENS
)
INFERENCE_SHAPES = DECODE_SHAPES + PREFILL_SHAPES
CORE_CASE_IDS = frozenset(
    {
        "decode8",
        "decode16",
        "decode24",
        "decode32",
        "prefill120",
        "prefill256",
        "prefill304",
        "prefill512",
        "prefill768",
        "prefill1024",
    }
)


def load_native_megamoe():
    """Return installed ``deepgemm.mega.mega_moe`` module, or ``None`` if absent."""
    try:
        return importlib.import_module("deepgemm.mega.mega_moe")
    except ImportError:
        return None


def require_native_megamoe():
    """Return installed ``deepgemm.mega.mega_moe`` module or raise ``ImportError``."""
    return importlib.import_module("deepgemm.mega.mega_moe")


def native_preprocess(
    hidden,
    ids,
    weights,
    quantized,
    scales,
    remapped_ids,
    active_ids,
    route_weights,
):
    """Run installed ``deepgemm.mega.mega_moe.mega_moe_preprocess``."""
    native = require_native_megamoe()
    buffer = SimpleNamespace(
        x=quantized,
        x_sf=scales,
        topk_idx=remapped_ids,
        topk_weights=route_weights,
    )
    # The candidate also writes active_ids. Both paths omit remapping and epoch.
    native.mega_moe_preprocess(hidden, ids, weights, buffer, hidden.shape[0])


class HygonFP8NativeMegaMoEBaseline:
    """Lifecycle wrapper around installed Hygon native ``deepgemm.mega.mega_moe``."""

    def __init__(
        self,
        weights,
        *,
        max_tokens: int = 1024,
        group=None,
        cuda_graph_max_tokens_per_rank: int | None = None,
    ):
        self._native = require_native_megamoe()
        self._group = dist.group.WORLD if group is None else group
        w1, s1, w2, s2 = weights
        self._native_w1, self._native_w2 = self._native.transform_weights_for_mega_moe(
            (w1, s1), (w2, s2)
        )
        graph_max = (
            max_tokens
            if cuda_graph_max_tokens_per_rank is None
            else cuda_graph_max_tokens_per_rank
        )
        self._symm = self._native.get_symm_buffer_for_mega_moe(
            self._group,
            NUM_EXPERTS,
            max_tokens,
            TOP_K,
            HIDDEN,
            INTERMEDIATE,
            cuda_graph_max_tokens_per_rank=graph_max,
        )

    @classmethod
    def try_create(
        cls,
        weights,
        *,
        max_tokens: int = 1024,
        group=None,
        cuda_graph_max_tokens_per_rank: int | None = None,
    ):
        """Construct the native baseline if ``deepgemm.mega.mega_moe`` is installed."""
        if load_native_megamoe() is None:
            return None
        return cls(
            weights,
            max_tokens=max_tokens,
            group=group,
            cuda_graph_max_tokens_per_rank=cuda_graph_max_tokens_per_rank,
        )

    def make_runner(self, inputs, output):
        """Return a zero-allocation callable executing native preprocess + FP8 MoE."""
        hidden, topk_ids, topk_weights = inputs
        tokens = hidden.shape[0]
        native = self._native
        symm = self._symm
        native_w1 = self._native_w1
        native_w2 = self._native_w2

        def _run():
            native.mega_moe_preprocess(hidden, topk_ids, topk_weights, symm, tokens)
            native.fp8_mega_moe(
                output,
                native_w1,
                native_w2,
                symm,
                activation_clamp=ACTIVATION_CLAMP,
                tokens_all_ranks=NUM_RANKS * tokens,
            )
            return output

        return _run

    def run(self, inputs, *, output_scale: float = 1.0):
        """Execute native baseline once, synchronize across EP8, and return FP32 output."""
        output = torch.empty_like(inputs[0])
        self.make_runner(inputs, output)()
        if output_scale != 1.0:
            output.mul_(float(output_scale))
        torch.cuda.synchronize()
        dist.barrier(group=self._group)
        return output.float()

    def close(self):
        """Collectively destroy the native symmetric buffer."""
        if self._symm is not None:
            torch.cuda.synchronize()
            dist.barrier(group=self._group)
            self._symm.destroy()
            self._symm = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
