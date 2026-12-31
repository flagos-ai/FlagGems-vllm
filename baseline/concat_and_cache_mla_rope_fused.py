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

"""Pinned workloads and native vLLM resolution for MLA RoPE cache fusion."""

import importlib

import torch

OP_NAME = "concat_and_cache_mla_rope_fused"
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
IS_INPLACE = True
MUTATED_INPUTS = (1, 2, 7)  # q_pe, k_pe and kv_cache

NATIVE_MODULE = "vllm._custom_ops"
NATIVE_NAME = OP_NAME
NATIVE_UNAVAILABLE_REASON = None

# kv_lora_rank, rot_dim, num_tokens, block_size, num_blocks
SHAPES = (
    (512, 64, 42, 16, 8),
    (512, 64, 128, 16, 64),
    (512, 64, 1024, 16, 128),
    (512, 64, 4096, 64, 256),
    (1024, 64, 84, 16, 8),
)

NUM_Q_HEADS = 16
IS_NEOX = True
KV_CACHE_DTYPE = "auto"
MAX_POSITION = 4096


def native():
    """Resolve vLLM's native Python wrapper without an eager fallback."""
    global NATIVE_UNAVAILABLE_REASON
    NATIVE_UNAVAILABLE_REASON = None
    origin = f"{NATIVE_MODULE}.{NATIVE_NAME}"
    try:
        module = importlib.import_module(NATIVE_MODULE)
        op = getattr(module, NATIVE_NAME)
        if not callable(op):
            raise TypeError(f"{origin} is not callable")
        return op
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{origin}: {type(exc).__name__}: {exc}"
        return None


def _make_binding(shape):
    kv_lora_rank, rot_dim, num_tokens, block_size, num_blocks = shape
    return {
        "kv_lora_rank": kv_lora_rank,
        "rot_dim": rot_dim,
        "num_tokens": num_tokens,
        "block_size": block_size,
        "num_blocks": num_blocks,
        "num_q_heads": NUM_Q_HEADS,
        "is_neox": IS_NEOX,
        "kv_cache_dtype": KV_CACHE_DTYPE,
    }


def grid():
    """Return the same pinned workloads used by the benchmark."""
    return [_make_binding(shape) for shape in SHAPES]


def key_shape(binding):
    """Match the numeric shape key in benchmark/core_shapes.yaml."""
    return [
        binding["kv_lora_rank"],
        binding["rot_dim"],
        binding["num_tokens"],
        binding["block_size"],
        binding["num_blocks"],
    ]


def binding_for_shape(shape):
    """Resolve a benchmark YAML shape to its baseline binding."""
    shape = list(shape)
    for binding in grid():
        if key_shape(binding) == shape:
            return binding
    raise ValueError(f"Shape is outside the pinned baseline grid: {shape}")


def build_inputs(binding, dtype, device):
    """Build repeatable native-call arguments without mutating global state."""
    if dtype not in DTYPES:
        raise ValueError(f"Unsupported benchmark dtype: {dtype}")

    rank = binding["kv_lora_rank"]
    rot_dim = binding["rot_dim"]
    tokens = binding["num_tokens"]
    block_size = binding["block_size"]
    num_blocks = binding["num_blocks"]
    heads = binding["num_q_heads"]

    generator = torch.Generator(device="cpu")
    generator.manual_seed(20261221 + tokens + rank)

    def floats(shape):
        return (
            torch.randn(shape, generator=generator, dtype=torch.float32)
            .to(device=device, dtype=dtype)
            .contiguous()
        )

    positions = torch.randint(
        0,
        MAX_POSITION,
        (tokens,),
        generator=generator,
        dtype=torch.int64,
    ).to(device)
    q_pe = floats((tokens, heads, rot_dim))
    k_pe = floats((tokens, rot_dim))
    kv_c = floats((tokens, rank))

    angle = torch.randn(
        (MAX_POSITION, rot_dim // 2),
        generator=generator,
        dtype=torch.float32,
    )
    cos_sin_cache = torch.cat((angle.cos(), angle.sin()), dim=-1).to(
        device=device, dtype=dtype
    )

    total_slots = num_blocks * block_size
    if tokens > total_slots:
        raise ValueError("num_tokens exceeds the available cache slots")
    slot_mapping = torch.randperm(
        total_slots,
        generator=generator,
        dtype=torch.int64,
    )[
        :tokens
    ].to(device)

    kv_cache = torch.zeros(
        num_blocks,
        block_size,
        rank + rot_dim,
        dtype=dtype,
        device=device,
    )
    scale = torch.ones((), dtype=torch.float32, device=device)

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
    # Keep the string in kwargs because GenericBenchmark drops strings from
    # positional benchmark inputs when it splits the yielded tuple.
    kwargs = {
        "kv_cache_dtype": binding["kv_cache_dtype"],
        "kv_cache_scale": scale,
    }
    return args, kwargs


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


def _dtype_name(tensor):
    return str(tensor.dtype).replace("torch.", "")


def config(binding, dtype):
    """Describe tensor layouts and scalar discriminators for this workload."""
    args, kwargs = build_inputs(binding, dtype, "cpu")
    inputs = {}
    values = list(zip(_ARG_NAMES, args)) + list(kwargs.items())
    for name, value in values:
        if isinstance(value, torch.Tensor):
            inputs[name] = {
                "shape": list(value.shape),
                "dtype": _dtype_name(value),
            }
        else:
            inputs[name] = {"scalar": value}

    outputs = {
        name: {
            "shape": inputs[name]["shape"],
            "dtype": inputs[name]["dtype"],
            "inplace": True,
        }
        for name in ("q_pe", "k_pe", "kv_cache")
    }
    return {
        "inputs": inputs,
        "outputs": outputs,
        "dims": dict(binding),
        "mutation": ["q_pe", "k_pe", "kv_cache"],
        "host_work": (
            "vLLM native MLA RoPE, latent/RoPE concatenation and paged "
            "cache insertion"
        ),
    }
