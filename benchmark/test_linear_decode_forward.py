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

"""MiniMax Lightning Attention decode benchmark."""

import pytest
import torch

import flaggems_vllm
from tests.test_lightning_attention import (
    IS_ASCEND,
    IS_MTHREADS,
    IS_THEAD,
    assert_relative,
    case_id,
    make_state,
)
from tests.test_linear_decode_forward import DECODE_CASES, make_decode_inputs

from .test_lightning_attention import AttentionBenchmark

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name
    not in {"ascend", "enflame", "hygon", "metax", "mthreads", "nvidia", "thead"}
    or not hasattr(flaggems_vllm, "linear_decode_forward"),
    reason="requires a supported Lightning Attention backend",
)

_CORE = {
    "d-minimax-tp8-b1h8t1d128e128",
    "d-minimax-tp8-b8h8t1d128e128",
}


@pytest.mark.linear_decode_forward
@pytest.mark.parametrize("case", DECODE_CASES, ids=case_id)
@torch.inference_mode()
def test_linear_decode_forward_benchmark(case, request):
    bench = AttentionBenchmark(case, request, _CORE)
    if not IS_THEAD:
        native = pytest.importorskip("vllm.model_executor.layers.lightning_attn")

    device = flaggems_vllm.device
    q, k, v = bench.make_inputs()
    fns = {}
    baseline = "torch" if IS_THEAD else "vllm"
    active_only = IS_ASCEND or IS_THEAD
    slope, slots, initial = make_decode_inputs(case, device, active_only=active_only)
    # Use one physical cache across providers, including the high slot offsets.
    cache = make_state(case, case.cache_rows, device)
    live_cache = cache[-case.b :] if active_only else cache

    def reset():
        live_cache.copy_(initial)

    if not (IS_ASCEND or IS_MTHREADS):
        # All benchmark slots are active and distinct.
        indices = slots.long()

        def torch_decode():
            old = cache.index_select(0, indices).float()
            state = torch.exp(-slope.reshape(1, -1, 1, 1)) * old
            state = state + k[:, :, 0, :, None].float() * v[:, :, 0, None, :].float()
            out = (q.float() @ state).reshape(case.b, -1).to(q.dtype)
            cache.index_copy_(0, indices, state.to(cache.dtype))
            return out

        fns["torch"] = torch_decode
    if not IS_THEAD:
        fns[baseline] = lambda: native.linear_decode_forward_triton(
            q, k, v, cache, slope, slots, case.block
        )
    fns[bench.provider] = lambda: flaggems_vllm.linear_decode_forward(
        q, k, v, cache, slope, slots, case.block
    )
    calls = 32
    if IS_THEAD:
        calls = 8
        reset()
        ref, expected_cache = fns["torch"](), live_cache.clone()
        reset()
        assert_relative(fns[bench.provider](), ref, 2e-4)
        assert_relative(live_cache, expected_cache, 2e-4)
        del ref, expected_cache

    bench.run(
        "linear_decode_forward", "decode", q.shape, fns, baseline, calls, reset=reset
    )
