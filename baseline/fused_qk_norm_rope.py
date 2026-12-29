# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA baseline definition for ``fused_qk_norm_rope``.

``fused_qk_norm_rope`` rewrites the packed QKV tensor in place (RMSNorm + RoPE
on the Q and K heads, V heads untouched), so the binding carries the full
``qkv`` tensor and every scalar knob of vLLM's C++ op.

The native reference is vLLM's ``torch.ops._C.fused_qk_norm_rope`` wrapper; when
vLLM is not importable ``native()`` returns ``None`` and the collector records
the op as unavailable on this host instead of substituting something else.
"""

import importlib
import inspect
import json
import os

import torch

OP_NAME = "fused_qk_norm_rope"
DTYPES = [torch.bfloat16, torch.float16]
IS_INPLACE = True
MUTATED_INPUTS = (0,)  # qkv: positional index 0 (collector restore scope)

NATIVE_MODULE = "vllm._custom_ops"
NATIVE_NAME = "fused_qk_norm_rope"
NATIVE_MODULE_ENV = "FGV_NATIVE_MODULE"
NATIVE_NAME_ENV = "FGV_NATIVE_NAME"
NATIVE_UNAVAILABLE_REASON = ""

# (tokens, num_heads_q, num_heads_k, num_heads_v, head_dim, rotary_dim)
# vLLM's own kernel test (tests/kernels/core/test_fused_qk_norm_rope.py) runs
# nq=16/nkv=4/hd=128 with 4 tokens and rotary_ratio in {1.0, 0.5, 0.25}
# (rotary_dim 128/64/32), in both rope layouts; grid() adds the layout axis.
SHAPES = [
    (4, 16, 4, 4, 128, 128),
    (4, 16, 4, 4, 128, 64),
    (4, 16, 4, 4, 128, 32),
]
EPS = 1e-6


_EXPECTED_POSITIONAL_ARGS = 12


def _accepts_arity(op, arity: int) -> bool:
    """Whether ``op`` can be called with ``arity`` positional arguments.

    vLLM 0.13 ships an unrelated ``fused_qk_norm_rope`` with one parameter
    fewer than the 0.24 signature this baseline targets; timing it would raise
    ``TypeError`` mid-benchmark, so the baseline must report "unavailable"
    instead and let ``[vs Base]`` carry the number.
    """
    try:
        sig = inspect.signature(op)
    except (TypeError, ValueError):  # C++ builtins may not expose one
        return True
    kinds = [p.kind for p in sig.parameters.values()]
    if inspect.Parameter.VAR_POSITIONAL in kinds:
        return True
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    required = [p for p in positional if p.default is inspect.Parameter.empty]
    return len(required) <= arity <= len(positional)


def native(backend=None):
    """Resolve the vendor-native callable, or ``None`` with the reason kept.

    The default target is vLLM's own native op.  A vendor plugin can point this
    module at its chip-specific native interface without editing the file by
    exporting ``FGV_NATIVE_MODULE`` and ``FGV_NATIVE_NAME`` (the ``backend``
    argument is informational only; it does not select the target).
    """
    global NATIVE_UNAVAILABLE_REASON
    NATIVE_UNAVAILABLE_REASON = ""
    module_name = os.environ.get(NATIVE_MODULE_ENV, NATIVE_MODULE)
    op_name = os.environ.get(NATIVE_NAME_ENV, NATIVE_NAME)
    origin = f"{module_name}.{op_name}"
    try:
        module = importlib.import_module(module_name)
        op = getattr(module, op_name)
        if not callable(op):
            raise TypeError(f"{origin} is not callable")
        if not _accepts_arity(op, _EXPECTED_POSITIONAL_ARGS):
            raise TypeError(
                f"{origin} takes "
                f"{len(inspect.signature(op).parameters)} parameters, "
                f"need {_EXPECTED_POSITIONAL_ARGS} positional arguments"
            )
        if (
            module_name == NATIVE_MODULE
            and getattr(op, "__module__", module.__name__) != module.__name__
        ):
            raise TypeError(
                f"{op_name} is re-exported from "
                f"{getattr(op, '__module__', '?')}, refusing to use it"
            )
        return op
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{origin}: {type(exc).__name__}: {exc}"
        return None


def grid():
    """Every measured variant: shape x rope layout.

    The positions dtype is pinned to int64 (vLLM checks ``Long``) so that the
    two rope layouts are the only bindings sharing a tensor-shape signature;
    ``config()`` exposes ``is_neox`` as a scalar and ``benchmark/consts.py``
    uses that scalar to pick the right baseline record.
    """
    bindings = []
    for tokens, nq, nk, nv, head_dim, rotary_dim in SHAPES:
        for is_neox in (True, False):
            bindings.append(
                {
                    "tokens": tokens,
                    "num_heads_q": nq,
                    "num_heads_k": nk,
                    "num_heads_v": nv,
                    "head_dim": head_dim,
                    "rotary_dim": rotary_dim,
                    "is_neox": is_neox,
                    "positions_dtype": "int64",
                    "forced_token_heads_per_warp": -1,
                }
            )
    return bindings


def _positions_dtype(binding):
    return getattr(torch, binding["positions_dtype"])


def build_inputs(binding, dtype, device):
    tokens = binding["tokens"]
    head_dim = binding["head_dim"]
    rotary_dim = binding["rotary_dim"]
    heads = binding["num_heads_q"] + binding["num_heads_k"] + binding["num_heads_v"]

    generator = torch.Generator(device="cpu").manual_seed(20261106)
    qkv = torch.randn((tokens, heads * head_dim), generator=generator)
    q_weight = torch.randn((head_dim,), generator=generator) * 0.1
    k_weight = torch.randn((head_dim,), generator=generator) * 0.1
    angle = torch.randn((max(tokens, 1), rotary_dim // 2), generator=generator)
    cos_sin_cache = torch.cat((angle.cos(), angle.sin()), -1)
    positions = torch.arange(max(tokens, 1), dtype=_positions_dtype(binding))
    positions = positions[:tokens]

    def to_dev(tensor, target_dtype=dtype):
        return tensor.to(device=device, dtype=target_dtype).contiguous()

    args = (
        to_dev(qkv),
        binding["num_heads_q"],
        binding["num_heads_k"],
        binding["num_heads_v"],
        head_dim,
        EPS,
        to_dev(q_weight),
        to_dev(k_weight),
        to_dev(cos_sin_cache, dtype),
        binding["is_neox"],
        to_dev(positions, _positions_dtype(binding)),
        binding["forced_token_heads_per_warp"],
    )
    return args, {}


def key_shape(binding):
    """Stable identity of one measured variant inside ``config()``."""
    return json.dumps(binding, sort_keys=True, separators=(",", ":"))


def config(binding, dtype):
    tokens = binding["tokens"]
    head_dim = binding["head_dim"]
    heads = binding["num_heads_q"] + binding["num_heads_k"] + binding["num_heads_v"]
    q_heads = binding["num_heads_q"]
    k_heads = binding["num_heads_k"]
    v_heads = binding["num_heads_v"]
    return {
        "inputs": {
            "is_neox": {"scalar": binding["is_neox"]},
            "qkv": {
                "shape": [tokens, heads * head_dim],
                "dtype": str(dtype).replace("torch.", ""),
            },
            "q_weight": {
                "shape": [head_dim],
                "dtype": str(dtype).replace("torch.", ""),
            },
            "k_weight": {
                "shape": [head_dim],
                "dtype": str(dtype).replace("torch.", ""),
            },
            "cos_sin_cache": {
                "shape": [max(tokens, 1), binding["rotary_dim"]],
                "dtype": str(dtype).replace("torch.", ""),
            },
            "position_ids": {
                "shape": [tokens],
                "dtype": binding["positions_dtype"],
            },
        },
        "outputs": {
            "qkv": {
                "shape": [tokens, heads * head_dim],
                "dtype": str(dtype).replace("torch.", ""),
            }
        },
        "compute_dtype": "float32",
        "semantics": (
            "in-place fused RMSNorm+RoPE over the packed QKV layout "
            f"[q:{q_heads} heads | k:{k_heads} heads | v:{v_heads} heads], "
            f"head_dim={head_dim}, rotary_dim={binding['rotary_dim']}, "
            f"is_neox={binding['is_neox']}"
        ),
        "mutated_inputs": list(MUTATED_INPUTS),
        "binding": binding,
    }
