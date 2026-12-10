# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA baseline definition for ``fused_mla_kv_concat``.

Platform name for vLLM's ``concat_and_cache_mla_rope_fused``
(``torch.ops._C_cache_ops``): rotate the q/k pe parts in place and write
``[kv_c | k_pe]`` into the paged MLA cache at ``slot_mapping``.

The native op lives in vLLM's ``_custom_ops`` wrapper; on hosts without vLLM
``native()`` returns ``None`` so the collector marks the entry unavailable
instead of comparing against a different kernel.
"""

import importlib
import json
import os

import torch

OP_NAME = "fused_mla_kv_concat"
# vLLM 0.24's concat_and_cache_mla_rope_fused dispatches on the tensor
# dtype, so fp16 is a real vendor-native data point (probed on H100).
DTYPES = [torch.bfloat16, torch.float16]
IS_INPLACE = True
MUTATED_INPUTS = (1, 2, 7)  # q_pe, k_pe, kv_cache positional indices

NATIVE_MODULE = "vllm._custom_ops"
NATIVE_NAME = "concat_and_cache_mla_rope_fused"
NATIVE_MODULE_ENV = "FGV_NATIVE_MODULE"
NATIVE_NAME_ENV = "FGV_NATIVE_NAME"
NATIVE_UNAVAILABLE_REASON = ""

# vLLM's own kernel test (tests/kernels/core/test_rotary_embedding_mla_cache_fused.py)
# runs seq_len {11, 42} x qk_rope_head_dim {64, 128} x kv_cache_dtype {auto, fp8}
# x block_size {16, 64, 256}, with num_q_heads=128, kv_lora_rank=512 and
# num_blocks=64; both rope layouts.  The core grid below keeps that parameter
# set and pins num_blocks=64 as the test does.
KV_LORA_RANK = 512
NUM_BLOCKS = 64

# (tokens, num_q_heads, kv_cache_dtype, is_neox, padded_tokens, rope_dim, block_size)
SHAPES = [
    (11, 128, "auto", True, 0, 64, 16),
    (42, 128, "auto", True, 0, 64, 16),
    (11, 128, "auto", True, 0, 128, 16),
    (42, 128, "auto", True, 0, 128, 16),
    (42, 128, "auto", True, 0, 128, 64),
    (42, 128, "auto", True, 0, 128, 256),
    (42, 128, "fp8", True, 0, 128, 16),
    (42, 128, "auto", False, 0, 128, 16),
    # The upstream test's ``padded_tokens=8`` variant is intentionally NOT a perf
    # collection point: it only rewrites the leading ``slot_mapping`` entries to
    # -1, so its tensor signature is identical to the ``padded_tokens=0`` row
    # above and the timing harness cannot tell the two apart — the baseline
    # lookup would silently resolve pad=8 to pad=0.  Padded rows stay covered
    # functionally by ``tests/test_fused_mla_kv_concat.py``.
]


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
    bindings = []
    for tokens, heads, kv_cache_dtype, is_neox, padded, rope_dim, block_size in SHAPES:
        bindings.append(
            {
                "tokens": tokens,
                "num_q_heads": heads,
                "rope_dim": rope_dim,
                "kv_lora_rank": KV_LORA_RANK,
                "block_size": block_size,
                "num_blocks": NUM_BLOCKS,
                "kv_cache_dtype": kv_cache_dtype,
                "is_neox": is_neox,
                "padded_tokens": padded,
            }
        )
    return bindings


def build_inputs(binding, dtype, device):
    tokens = binding["tokens"]
    heads = binding["num_q_heads"]
    max_pos = max(tokens, 1)
    generator = torch.Generator(device="cpu").manual_seed(20261106)

    def floats(shape):
        return (
            torch.randn(shape, generator=generator)
            .to(device=device, dtype=dtype)
            .contiguous()
        )

    positions = torch.randint(
        max_pos, (tokens,), generator=generator, dtype=torch.int64
    ).to(device)
    q_pe = floats((tokens, heads, binding["rope_dim"]))
    k_pe = floats((tokens, binding["rope_dim"]))
    kv_c = floats((tokens, binding["kv_lora_rank"]))
    angle = torch.randn((max_pos, binding["rope_dim"] // 2), generator=generator)
    cos_sin_cache = torch.cat((angle.cos(), angle.sin()), -1).to(
        device=device, dtype=dtype
    )
    slots = torch.randperm(binding["num_blocks"] * binding["block_size"])[:tokens]
    # vLLM 0.24 requires Long slot_mapping (cache_kernels_fused.cu:272).
    slot_mapping = slots.to(torch.int64)
    for i in range(binding["padded_tokens"]):
        slot_mapping[i] = -1
    slot_mapping = slot_mapping.to(device)

    width = binding["kv_lora_rank"] + binding["rope_dim"]
    shape = (binding["num_blocks"], binding["block_size"], width)
    if binding["kv_cache_dtype"] == "auto":
        kv_cache = torch.zeros(shape, device=device, dtype=dtype)
        scale = torch.ones(1, device=device, dtype=torch.float32)
    else:
        kv_cache = torch.zeros(shape, device=device, dtype=torch.uint8)
        scale = torch.tensor(1.0, device=device, dtype=torch.float32)

    args = (
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        binding["is_neox"],
        slot_mapping,
        kv_cache,
    )
    # benchmark/base.py drops non-tensor, non-int/float entries from the
    # positional tuple when it re-splits a yielded item, so the string cache
    # dtype travels as a keyword argument (and keeps the scale next to it).
    kwargs = {
        "kv_cache_dtype": binding["kv_cache_dtype"],
        "kv_cache_scale": scale,
    }
    return args, kwargs


def key_shape(binding):
    return json.dumps(binding, sort_keys=True, separators=(",", ":"))


_ARG_NAMES = (
    "positions",
    "q_pe",
    "k_pe",
    "kv_c",
    "cos_sin_cache",
    "is_neox",
    "slot_mapping",
    "kv_cache",
    "kv_cache_dtype",
    "kv_cache_scale",
)
# Scalar discriminators: benchmark/consts.py only uses config scalars to break
# a tensor-signature tie, so they must exist on both sides (config + record).
_DISCRIMINATOR_KEYS = ("is_neox", "kv_cache_dtype")


def _dtype_name(tensor):
    return str(tensor.dtype).replace("torch.", "")


def config(binding, dtype):
    """Describe one collection point.

    ``inputs`` is derived from ``build_inputs`` so its tensor-shape multiset is
    exactly the one ``record_shapes()`` produces at benchmark time -- the
    signature fallback in ``benchmark/consts.py`` matches on equality, not
    inclusion.  ``kv_cache`` is an input as well: it is passed positionally.
    """
    args, kwargs = build_inputs(binding, dtype, "cpu")
    inputs = {}
    for name, value in list(zip(_ARG_NAMES, args)) + list(kwargs.items()):
        if isinstance(value, torch.Tensor):
            inputs[name] = {"shape": list(value.shape), "dtype": _dtype_name(value)}
        elif name in _DISCRIMINATOR_KEYS:
            inputs[name] = {"scalar": value}
    outputs = {}
    for key in MUTATED_INPUTS:
        name = _ARG_NAMES[key] if isinstance(key, int) else key
        if name in inputs:
            outputs[name] = {
                "shape": inputs[name]["shape"],
                "dtype": inputs[name]["dtype"],
            }
    return {
        "inputs": inputs,
        "outputs": outputs,
        "compute_dtype": "float32",
        "semantics": (
            "fused MLA KV concat: RoPE the q_pe heads and the shared k_pe in "
            f"place (rope_dim={binding['rope_dim']}, "
            f"is_neox={binding['is_neox']}), then store "
            f"[kv_c:{binding['kv_lora_rank']} | k_pe] into the paged cache at "
            "slot_mapping; padded slots are skipped"
        ),
        "mutated_inputs": [
            _ARG_NAMES[key] if isinstance(key, int) else key for key in MUTATED_INPUTS
        ],
        "binding": binding,
    }
