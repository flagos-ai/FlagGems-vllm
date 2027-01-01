# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""GLM5Next indexer K normalization shared by the collector and benchmark."""

import importlib
import inspect
from pathlib import Path

import torch
import yaml

OP_NAME = "fused_indexer_k_norm"
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None
SHAPE_FILE = Path(__file__).resolve().parents[1] / "benchmark" / "core_shapes.yaml"
EPS = 1e-6
SEED = 20261106


def native():
    """Return the original vLLM entry from the installed GLM5Next layout."""
    global NATIVE_UNAVAILABLE_REASON
    errors = []
    for namespace in ("common", "nvidia"):
        module = f"vllm.models.glm5next.{namespace}.attention"
        try:
            op = importlib.import_module(module)._fused_indexer_k_norm
            if not callable(op) or inspect.unwrap(op).__module__ != module:
                raise TypeError("not the original vLLM callable")
        except (
            ImportError,
            AttributeError,
            TypeError,
            ValueError,
            OSError,
            RuntimeError,
        ) as exc:
            errors.append(f"{module}: {exc!r}")
            continue
        NATIVE_UNAVAILABLE_REASON = None
        return op
    NATIVE_UNAVAILABLE_REASON = "; ".join(errors)
    return None


def grid(shapes=None):
    # Only Gems accepts an out buffer. Both modes use the same native call.
    if shapes is None:
        with SHAPE_FILE.open(encoding="utf-8") as stream:
            shapes = yaml.safe_load(stream)[OP_NAME]["shapes"]
    return [dict(M=m, D=d, row_gap=gap) for m, d, gap in shapes]


def key_shape(binding):
    return "m{M}_d{D}_gap{row_gap}".format(**binding)


def build_inputs(binding, dtype, device):
    m, d, gap = binding["M"], binding["D"], binding["row_gap"]
    gen = torch.Generator(device="cpu").manual_seed(SEED)

    def rand(shape):
        return torch.rand(shape, generator=gen, device="cpu", dtype=torch.float32)

    parent = (rand((m, d + gap)) * 6 - 3).to(dtype).to(device)
    weight = (rand((d,)) * 3 - 1.5).to(device)
    bias = (rand((d,)) * 3 - 1.5).to(device)
    return (parent[:, :d], weight, bias, d, EPS), {}


def config(binding, dtype):
    m, d, gap = binding["M"], binding["D"], binding["row_gap"]
    vector = {"shape": [d], "stride": [1], "dtype": str(torch.float32)}
    return {
        "inputs": {
            "x": {"shape": [m, d], "stride": [d + gap, 1], "dtype": str(dtype)},
            "weight": vector,
            "bias": vector,
            "dim": {"scalar": d},
            "eps": {"scalar": EPS},
        },
        "outputs": {"output": {"shape": [m, d], "stride": [d, 1], "dtype": str(dtype)}},
        "alias": "fresh output, inputs unchanged",
    }
