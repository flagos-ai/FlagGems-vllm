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

OP_NAME = "top_k_per_row_prefill"
DTYPES = [torch.float32]
IS_INPLACE = True
MUTATED_INPUTS = (3,)  # Only the output indices are overwritten.
NATIVE_UNAVAILABLE_REASON = None
SHAPE_FIELDS = ("num_rows", "vocab_size", "top_k", "stride0", "stride1")


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        import vllm._custom_ops  # noqa: F401 - registers the native operators

        op = torch.ops._C.top_k_per_row_prefill
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op


def grid():
    shapes = [
        (64, 129280, 1024, 129280, 1),
        # DeepSeek-V4-Flash logits with padded rows.
        (4, 8193, 512, 8456, 1),
        (16383, 4095, 512, 4352, 1),
        (4, 16385, 512, 16648, 1),
        (12961, 4100, 512, 4360, 1),
        (16380, 5115, 512, 5376, 1),
        (4100, 1025, 512, 1288, 1),
        # 285B prefill, TP=8.
        (8192, 8192, 2048, 8192, 1),
        (8192, 16384, 2048, 16384, 1),
    ]
    return [dict(zip(SHAPE_FIELDS, shape)) for shape in shapes]


def key_shape(binding):
    return [binding["num_rows"], binding["vocab_size"], binding["top_k"]]


def build_inputs(binding, dtype, device):
    rows, width, top_k, stride0, stride1 = (binding[field] for field in SHAPE_FIELDS)
    generator = torch.Generator(device=device).manual_seed(42)
    buf = torch.randn(
        (rows - 1) * stride0 + (width - 1) * stride1 + 1,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    logits = buf.as_strided((rows, width), (stride0, stride1))
    starts = torch.zeros(rows, dtype=torch.int32, device=device)
    ends = torch.full((rows,), width, dtype=torch.int32, device=device)
    indices = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    return (logits, starts, ends, indices, rows, stride0, stride1, top_k), {}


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
            "row_starts": {"shape": [rows], "dtype": "torch.int32", "fill": 0},
            "row_ends": {"shape": [rows], "dtype": "torch.int32", "fill": width},
            "indices": indices,
            "num_rows": {"scalar": rows},
            "stride0": {"scalar": binding["stride0"]},
            "stride1": {"scalar": binding["stride1"]},
            "top_k": {"scalar": top_k},
        },
        "outputs": {"indices": indices},
        "dims": dict(binding),
    }
