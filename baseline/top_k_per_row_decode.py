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

import torch

OP_NAME = "top_k_per_row_decode"
DTYPES = [torch.float32]
IS_INPLACE = True
MUTATED_INPUTS = (3,)  # Only the output indices are overwritten.
NATIVE_UNAVAILABLE_REASON = None
SHAPE_FIELDS = ("num_rows", "vocab_size", "next_n", "top_k", "stride0", "stride1")


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        import vllm._custom_ops  # noqa: F401 - registers the native operators

        op = torch.ops._C.top_k_per_row_decode
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op


def grid():
    shapes = [
        (rows, 262144, 1, 512, 262144, 1)
        for rows in (1, 496, 512, 16, 32, 48, 40, 56, 4, 8, 24)
    ]
    return [dict(zip(SHAPE_FIELDS, shape)) for shape in shapes]


def key_shape(binding):
    return [binding["num_rows"], binding["vocab_size"], binding["top_k"]]


def build_inputs(binding, dtype, device):
    rows, width, next_n, top_k, stride0, stride1 = (
        binding[field] for field in SHAPE_FIELDS
    )
    generator = torch.Generator(device=device).manual_seed(42)
    buf = torch.randn(
        (rows - 1) * stride0 + (width - 1) * stride1 + 1,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    logits = buf.as_strided((rows, width), (stride0, stride1))
    seq_lens = torch.full((rows // next_n,), width, dtype=torch.int32, device=device)
    indices = torch.zeros((rows, top_k), dtype=torch.int32, device=device)
    return (logits, next_n, seq_lens, indices, rows, stride0, stride1, top_k), {}


def config(binding, dtype):
    rows, width, top_k = key_shape(binding)
    indices = {"shape": [rows, top_k], "dtype": "torch.int32"}
    return {
        "inputs": {
            "logits": {
                "shape": [rows, width],
                "dtype": str(dtype),
                "stride": [binding["stride0"], binding["stride1"]],
            },
            "next_n": {"scalar": binding["next_n"]},
            "seq_lens": {
                "shape": [rows // binding["next_n"]],
                "dtype": "torch.int32",
                "fill": width,
            },
            "indices": indices,
            "num_rows": {"scalar": rows},
            "stride0": {"scalar": binding["stride0"]},
            "stride1": {"scalar": binding["stride1"]},
            "top_k": {"scalar": top_k},
        },
        "outputs": {"indices": indices},
        "dims": dict(binding),
    }
