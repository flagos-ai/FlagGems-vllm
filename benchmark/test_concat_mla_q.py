# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
import pytest
import torch

import flaggems_vllm

from . import base, consts


def torch_concat_mla_q(ql_nope, q_pe, q_out):
    width = ql_nope.shape[-1]
    q_out[..., :width].copy_(ql_nope)
    q_out[..., width:].copy_(q_pe)


class ConcatMLAQBenchmark(base.GenericBenchmark):
    # 285B production shapes added: tokens=8192 (prefill) and 128 (decode),
    # heads=16, nope=512, rope=64 — from CSV [[8192,16,512],[8192,16,64],[8192,16,576]].
    DEFAULT_SHAPES = [
        (1, 64, 512, 64),
        (7, 64, 512, 64),
        (128, 64, 512, 64),
        (128, 16, 512, 64),
        (8192, 64, 512, 64),
        (8192, 16, 512, 64),
    ]
    DEFAULT_SHAPE_DESC = "tokens, heads, nope_width, rope_width"

    def set_more_shapes(self):
        return [(1, 1, 3, 5), (7, 4, 31, 17)]


@pytest.mark.concat_mla_q
def test_concat_mla_q():
    def input_kwargs(shape, dtype, device):
        tokens, heads, nope, rope = shape
        yield (
            torch.randn(tokens, heads, nope, dtype=dtype, device=device),
            torch.randn(tokens, 1, rope, dtype=dtype, device=device),
            torch.empty(tokens, heads, nope + rope, dtype=dtype, device=device),
        )

    bench = ConcatMLAQBenchmark(
        op_name="concat_mla_q",
        input_fn=input_kwargs,
        torch_op=torch_concat_mla_q,
        gems_op=flaggems_vllm.concat_mla_q,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


class MetaxH4ConcatBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(t, 4, 512, 64) for t in (1, 14, 32, 4096, 8192)]
        self.shape_desc = "tokens, heads, nope_width, rope_width"

    def get_input_iter(self, dtype):
        opts = dict(dtype=dtype, device=self.device)
        for tokens, heads, nope, rope in self.shapes:
            yield (
                torch.randn(heads, tokens, nope, **opts).transpose(0, 1),
                torch.randn(tokens, heads, 256, **opts)[..., -rope:],
                torch.empty(tokens, heads, nope + rope, **opts),
            )


@pytest.mark.concat_mla_q
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX H4 dispatch")
def test_metax_h4_concat_mla_q():
    pytest.importorskip("vllm._custom_ops")
    if not hasattr(torch.ops._C_cache_ops, "concat_mla_q"):
        pytest.skip("Native vLLM concat_mla_q is unavailable")
    MetaxH4ConcatBenchmark(
        op_name="concat_mla_q",
        torch_op=torch.ops._C_cache_ops.concat_mla_q.default,
        gems_op=flaggems_vllm.concat_mla_q,
        dtypes=[torch.bfloat16],
        is_inplace=True,
    ).run()
