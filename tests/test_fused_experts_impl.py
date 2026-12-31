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

import importlib
import os
import random
from math import ceil

import pytest
import torch
import triton

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn

if flaggems_vllm.vendor_name == "enflame":
    pytest.importorskip("zmq", reason="enflame: vllm runtime requires pyzmq")

from .conftest import QUICK_MODE  # noqa: E402

random.seed(42)

# Vendor-dispatched entry points: flaggems_vllm/__init__.py calls
# runtime.replace_customized_ops() at import time, so on backends with a
# specialized implementation (ascend/hygon/metax/mthreads/thead) these names
# already point at the vendor version; on NVIDIA they are the generic ones.
fused_experts_impl = flaggems_vllm.ops_experts_impl

device = flaggems_vllm.device
vendor_name = flaggems_vllm.vendor_name

if vendor_name in ("thead", "metax", "mthreads", "hygon", "nvidia", "ascend"):
    # These vendors use the production FusedMoE path, not the stock function.
    from benchmark.test_fused_moe import production_moe_op

    _vllm_moe_reference = production_moe_op(vendor_name)
    _VLLM_REF_DTYPES = (
        [torch.bfloat16] if vendor_name == "thead" else [torch.bfloat16, torch.float16]
    )
else:
    # Keep the plain reference aligned with benchmark/test_fused_moe.py:
    # vendors without a production adapter have no benchmark baseline rather
    # than silently falling back to stock vLLM.
    _vllm_moe_reference = None
    _VLLM_REF_DTYPES = [torch.bfloat16, torch.float16]

# Per-vendor fused_moe precision coverage: (fp8, int8). Kept in sync with
# benchmark/test_fused_moe_int8.py::_OFFICIAL_PRECISION; vendors that are not
# listed are treated as uncovered and their quantized cases are skipped.
_OFFICIAL_PRECISION = {
    "nvidia": (True, True),
    "mthreads": (True, False),
    "hygon": (False, True),
    "metax": (False, True),
    "thead": (False, True),
    "ascend": (False, True),
}
_SUPPORTS_FP8, _SUPPORTS_INT8 = _OFFICIAL_PRECISION.get(vendor_name, (False, False))

# Vendors whose vLLM integration exposes a production INT8 W8A8 FusedMoE layer.
# Keep in sync with benchmark/test_fused_moe_int8.py::_PRODUCTION_BASELINE_VENDORS.
_INT8_PRODUCTION_BASELINE_VENDORS = {"nvidia", "hygon", "metax", "thead", "ascend"}


# vLLM APIs imported by the production baseline adapters. Vendor images may
# ship an older vLLM than the adapters target; probe these capabilities so the
# cross-check tests skip explicitly instead of failing or falling back to a
# stock vLLM baseline. Iluvatar is intentionally not part of this gate.
_VLLM_FUSED_MOE_FACTORY_REQUIREMENTS = (
    ("vllm.config", ("VllmConfig", "set_current_vllm_config")),
    ("vllm.forward_context", ("set_forward_context",)),
    ("vllm.model_executor.layers.fused_moe", ("FusedMoEFactory",)),
    ("vllm.v1.worker.workspace", ("init_workspace_manager",)),
)

_VLLM_INT8_QUANT_REQUIREMENTS = (
    (
        "compressed_tensors.quantization",
        ("QuantizationArgs", "QuantizationStrategy", "QuantizationType"),
    ),
    (
        "vllm.model_executor.layers.quantization.compressed_tensors."
        "compressed_tensors",
        ("CompressedTensorsConfig",),
    ),
)

_VLLM_ASCEND_COMMON_REQUIREMENTS = (
    ("torch_npu", ()),
    ("vllm.config", ("ModelConfig", "VllmConfig", "set_current_vllm_config")),
    ("vllm.forward_context", ("set_forward_context",)),
    (
        "vllm.model_executor.layers.fused_moe.activation",
        ("MoEActivation",),
    ),
    (
        "vllm.model_executor.layers.fused_moe.config",
        ("FusedMoEConfig", "FusedMoEParallelConfig", "RoutingMethodType"),
    ),
    (
        "vllm_ascend.ascend_config",
        ("get_ascend_config", "init_ascend_config"),
    ),
    (
        "vllm_ascend.ascend_forward_context",
        ("_EXTRA_CTX", "MoECommType"),
    ),
)

_VLLM_ASCEND_PLAIN_REQUIREMENTS = _VLLM_ASCEND_COMMON_REQUIREMENTS + (
    (
        "vllm_ascend.ops.fused_moe.moe_comm_method",
        ("AllGatherCommImpl",),
    ),
    (
        "vllm_ascend.ops.fused_moe.routed_experts",
        ("AscendUnquantizedFusedMoEMethod",),
    ),
)

_VLLM_ASCEND_INT8_REQUIREMENTS = _VLLM_ASCEND_COMMON_REQUIREMENTS + (
    (
        "vllm_ascend.ops.fused_moe.moe_comm_method",
        ("AllGatherCommImpl",),
    ),
    (
        "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic",
        ("AscendW8A8DynamicFusedMoEMethod",),
    ),
    ("vllm_ascend.utils", ("enable_custom_op",)),
)


def _production_baseline_skip_reason(kind, requirements):
    """Return a skip reason when required vLLM production APIs are missing."""
    missing = []
    for module_name, attrs in requirements:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            missing.append(f"{module_name} ({exc})")
            continue
        for attr in attrs:
            if not hasattr(module, attr):
                missing.append(f"{module_name}.{attr}")
    if not missing:
        return None
    return (
        f"{vendor_name} {kind} production baseline requires vLLM API(s) "
        f"missing in this build: {', '.join(missing)}; skipping "
        "cross-check instead of falling back to stock vLLM"
    )


def _plain_production_requirements():
    if vendor_name == "ascend":
        return _VLLM_ASCEND_PLAIN_REQUIREMENTS
    requirements = list(_VLLM_FUSED_MOE_FACTORY_REQUIREMENTS)
    if vendor_name == "mthreads":
        requirements += [
            ("vllm.model_executor.layers.fused_moe.fused_moe", ()),
            ("vllm_musa", ()),
            ("vllm_musa.model_executor", ()),
        ]
    elif vendor_name == "metax":
        requirements += [
            ("vllm_metax", ("_out_of_tree",)),
            ("vllm_metax.patch.enhancement.utils", ()),
        ]
    elif vendor_name == "hygon":
        requirements += [("vllm.config", ("ModelConfig",))]
    return tuple(requirements)


def _int8_production_requirements():
    if vendor_name == "ascend":
        return _VLLM_ASCEND_INT8_REQUIREMENTS
    requirements = list(_VLLM_FUSED_MOE_FACTORY_REQUIREMENTS) + list(
        _VLLM_INT8_QUANT_REQUIREMENTS
    )
    if vendor_name == "metax":
        requirements += [
            ("vllm_metax", ("register_out_of_tree",)),
            ("vllm_metax.patch.enhancement.utils", ()),
            (
                "vllm_metax.registry.quant_config.compressed_tensors",
                ("MacaCompressedTensorsConfig",),
            ),
        ]
    elif vendor_name == "hygon":
        requirements += [("vllm.config", ("ModelConfig",))]
    return tuple(requirements)


def _fp8_production_requirements():
    requirements = list(_VLLM_FUSED_MOE_FACTORY_REQUIREMENTS) + [
        (
            "vllm.distributed.parallel_state",
            ("init_distributed_environment", "initialize_model_parallel"),
        ),
        ("vllm.model_executor.layers.fused_moe.fused_moe", ()),
        ("vllm.model_executor.layers.quantization.fp8", ("Fp8Config",)),
        ("vllm.model_executor.utils", ("weights_already_processed",)),
        ("vllm.plugins", ("load_general_plugins",)),
    ]
    if vendor_name == "mthreads":
        requirements += [
            ("vllm_musa", ()),
            ("vllm_musa.model_executor", ()),
        ]
    return tuple(requirements)


def _is_hopper_class():
    if device != "cuda" or not torch.cuda.is_available():
        return False
    try:
        major, minor = torch.cuda.get_device_capability()
    except Exception:
        return False
    sm = major * 10 + minor
    return 90 <= sm < 100


# FP8 additionally requires a real Hopper-class device on NVIDIA: the vendor
# table records what the vendor can do, not what this particular card has.
FP8_AVAILABLE = _SUPPORTS_FP8 and (vendor_name != "nvidia" or _is_hopper_class())

# Platform coverage policy: NVIDIA Hopper (H800 class) and MThreads run plain,
# FP8, and block-wise FP8; every other platform runs plain and INT8 W8A8.
RUN_FP8_MODES = vendor_name == "mthreads" or (
    vendor_name == "nvidia" and _is_hopper_class()
)
RUN_INT8_MODES = not (vendor_name == "nvidia" and _is_hopper_class())

# Tolerance per quantization mode: (rtol, atol floor, ratio of |ref|max).
TOLERANCE = {
    "plain": (1e-1, 1e-2, 1e-5),
    "fp8": (5e-1, 2e-1, 1e-1),
    "fp8_blockwise": (2e-1, 5e-2, 5e-2),
    "int8": (2e-1, 5e-2, 2e-2),
    "int8_w8a16": (2e-1, 5e-2, 2e-2),
    "int4_w4a16": (3e-1, 1e-1, 5e-2),
}


def assert_moe_close(result, ref, mode="plain", msg=""):
    """Compare a fused MoE result with its reference under the mode's tolerance."""
    rtol, atol_floor, ratio = TOLERANCE[mode]
    atol = max(atol_floor, float(ref.abs().max()) * ratio)
    torch.testing.assert_close(result, ref, rtol=rtol, atol=atol, msg=msg)


# Large production-like MoE shapes can allocate tens of GiB for weights alone.
# Keep the default per-op run bounded; opt in explicitly for stress coverage.
RUN_LARGE_MOE_TESTS = not QUICK_MODE and os.environ.get(
    "FLAGGEMS_VLLM_RUN_LARGE_MOE_TESTS", "0"
).lower() in {"1", "true", "yes", "on"}

# Representative Qwen3.6-35B-A3B prefill endpoints from the benchmark shape
# list. They cover both intermediate sizes at the small/large token counts.
QWEN_REPRESENTATIVE_CONFIGS = [
    (1036, 256, 2048, 128, 8),
    (16384, 256, 2048, 128, 8),
    (1036, 256, 2048, 512, 8),
    (16384, 256, 2048, 512, 8),
]

FUSED_MOE_CONFIGS = [
    # Qwen3.6 production shape (TP=8): the plain (bf16) dense grouped path, and
    # with it the TLE GEMMs, only engages from 4096 tokens on, so these two
    # are the smallest plain-config cases that cover it.  (The blockwise FP8
    # dense path has no such floor -- see GEMS_FP8_DENSE_M.)
    (4096, 256, 2048, 512, 8),
    (16384, 256, 2048, 512, 8),
    # (num_tokens, num_experts, hidden_size, intermediate_size, topk)
    (1, 8, 128, 256, 2),
    (4, 8, 128, 256, 2),
    (8, 4, 64, 128, 2),
    (16, 8, 256, 512, 2),
    (32, 8, 128, 256, 4),
    (64, 8, 256, 512, 2),
    (128, 16, 128, 256, 4),
    (4, 16, 512, 1024, 2),
    # Qwen3.5 shapes (TP=4)
    (10, 256, 2048, 128, 8),
    (256, 256, 2048, 128, 8),
    # Representative Qwen benchmark shapes; Qwen I512 at M=16384 is the second
    # entry above.
    (1036, 256, 2048, 128, 8),
    (16384, 256, 2048, 128, 8),
    (1036, 256, 2048, 512, 8),
]

if RUN_LARGE_MOE_TESTS:
    FUSED_MOE_CONFIGS += [
        # Mixtral-like shapes
        (1, 8, 4096, 14336, 2),
        (4, 8, 4096, 14336, 2),
        (16, 8, 4096, 14336, 2),
        (64, 8, 4096, 14336, 2),
        (128, 8, 4096, 14336, 2),
        (256, 8, 4096, 14336, 2),
        (512, 8, 4096, 14336, 2),
        # DeepSeek-V3-like shapes (TP=8 shard)
        (1, 256, 7168, 2048, 8),
        (4, 256, 7168, 2048, 8),
        (16, 256, 7168, 2048, 8),
        (64, 256, 7168, 2048, 8),
        (128, 256, 7168, 2048, 8),
        (256, 256, 7168, 2048, 8),
        # Wide shards that push the grouped GEMM past int32: 256 x 4096 x 4096
        # elements per weight slab, and a 2**21-row TME descriptor view. The
        # literal DeepSeek-V3 shard (7168/2048) does not fit in a test process
        # once the reference and both transposed copies are live.
        (4096, 256, 4096, 2048, 8),
        (4096, 256, 512, 4096, 8),
    ]


FUSED_MOE_QUANT_CONFIGS = [
    # (num_tokens, num_experts, hidden_size, intermediate_size, topk)
    (1, 8, 128, 256, 2),
    (4, 8, 128, 256, 2),
    (16, 8, 256, 512, 2),
    (32, 8, 128, 256, 4),
    (64, 8, 256, 512, 2),
    (128, 16, 128, 256, 4),
]

if RUN_LARGE_MOE_TESTS:
    FUSED_MOE_QUANT_CONFIGS += [
        # benchmark/test_fused_moe_fp8.py Mixtral-like shapes
        (1, 8, 4096, 14336, 2),
        (4, 8, 4096, 14336, 2),
        (16, 8, 4096, 14336, 2),
        (64, 8, 4096, 14336, 2),
        (128, 8, 4096, 14336, 2),
        (256, 8, 4096, 14336, 2),
        (512, 8, 4096, 14336, 2),
        # benchmark/test_fused_moe_fp8*.py Qwen3.6-35B-A3B production shapes
        (1, 256, 2048, 128, 8),
        (16, 256, 2048, 128, 8),
        (64, 256, 2048, 128, 8),
        (512, 256, 2048, 128, 8),
        (1035, 256, 2048, 128, 8),
        # MTT S5000 deployed target shape (O/P guard shape; not in benchmark list)
        (1036, 256, 2048, 128, 8),
        # DeepSeek-V3/285B benchmark shapes are intentionally omitted here: the
        # pure-PyTorch reference needs >80 GiB once fp32 weights, both transposed
        # copies and outputs are live. Their performance coverage stays in
        # benchmark/test_fused_moe_fp8*.py.
    ]

# FP8 uses the shared base shapes plus the smallest representative Qwen prefill
# endpoint. Its fake-quant reference is per-token, so the other Qwen endpoints
# and the benchmark-only shapes stay in the large-only coverage.
FUSED_MOE_FP8_CONFIGS = list(
    dict.fromkeys(FUSED_MOE_QUANT_CONFIGS + [QWEN_REPRESENTATIVE_CONFIGS[0]])
)

FUSED_MOE_FP8_BLOCKWISE_CONFIGS = list(
    dict.fromkeys(FUSED_MOE_QUANT_CONFIGS + QWEN_REPRESENTATIVE_CONFIGS)
)

if RUN_LARGE_MOE_TESTS:
    FUSED_MOE_FP8_BLOCKWISE_CONFIGS += [
        # Qwen3.5-397B-A17B
        (1, 512, 4096, 1024, 10),
        (4, 512, 4096, 1024, 10),
        (16, 512, 4096, 1024, 10),
        (64, 512, 4096, 1024, 10),
        (128, 512, 4096, 1024, 10),
        (256, 512, 4096, 1024, 10),
    ]
    FUSED_MOE_FP8_BLOCKWISE_CONFIGS = list(
        dict.fromkeys(FUSED_MOE_FP8_BLOCKWISE_CONFIGS)
    )


# INT8 W8A8 shapes from benchmark/test_fused_moe_int8.py.  These carry the
# production-like weight sizes, so they are opt-in with RUN_LARGE_MOE_TESTS.
INT8_BENCHMARK_CONFIGS = [
    # Mixtral-like
    (1, 8, 4096, 14336, 2),
    (4, 8, 4096, 14336, 2),
    (16, 8, 4096, 14336, 2),
    (64, 8, 4096, 14336, 2),
    (128, 8, 4096, 14336, 2),
    (256, 8, 4096, 14336, 2),
    (512, 8, 4096, 14336, 2),
    # DeepSeek-V3-like (TP=8 shard)
    (1, 256, 7168, 2048, 8),
    (4, 256, 7168, 2048, 8),
    (16, 256, 7168, 2048, 8),
    (64, 256, 7168, 2048, 8),
    (128, 256, 7168, 2048, 8),
    (256, 256, 7168, 2048, 8),
    # Qwen3.6-35B-A3B, real prefill chunks from p1024/p4096/p32768.
    (1036, 256, 2048, 128, 8),
    (4435, 256, 2048, 128, 8),
    (4108, 256, 2048, 128, 8),
    (13422, 256, 2048, 128, 8),
    (16384, 256, 2048, 128, 8),
    (1036, 256, 2048, 512, 8),
    (4435, 256, 2048, 512, 8),
    (4108, 256, 2048, 512, 8),
    (13422, 256, 2048, 512, 8),
    (16384, 256, 2048, 512, 8),
    # 285B profiling shapes
    (8192, 256, 4096, 4096, 8),
    (1, 256, 4096, 4096, 8),
]

INT8_EXTRA_CONFIGS = [
    (64, 128, 6144, 384, 4),
    (1024, 128, 6144, 384, 4),
    (8192, 128, 6144, 384, 4),
]

if RUN_LARGE_MOE_TESTS:
    FUSED_MOE_INT8_CONFIGS = list(
        dict.fromkeys(
            FUSED_MOE_QUANT_CONFIGS + INT8_EXTRA_CONFIGS + INT8_BENCHMARK_CONFIGS
        )
    )
else:
    FUSED_MOE_INT8_CONFIGS = list(
        dict.fromkeys(FUSED_MOE_QUANT_CONFIGS + QWEN_REPRESENTATIVE_CONFIGS)
    )


def make_topk_routing(gating, topk, dtype):
    """Build routing tensors using the production int32 expert-id contract."""
    topk_weights, topk_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    # Production routing weights stay float32; only the ids use the int32
    # expert-id contract. mctlass stage2 also requires float32 weights.
    topk_ids = topk_ids.to(torch.int32)
    assert topk_weights.dtype == torch.float32
    assert topk_ids.dtype == torch.int32
    return topk_weights, topk_ids


def torch_fused_moe_reference(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    weight_on_input=False,
) -> torch.Tensor:
    """Pure PyTorch reference implementation of fused MoE (no vLLM dependency).

    Computes:
        Y_m = sum_j  A_mj * W2[e_mj] @ SiLU(W1[e_mj] @ H_m)_{:D} ) * (W1[e_mj] @ H_m)_{D:})

    Args:
        hidden_states: (M, K)
        w1: (E, 2D, K)  -- gate + up projection concatenated
        w2: (E, K, D)   -- down projection
        topk_weights: (M, topk)
        topk_ids: (M, topk)

    Returns:
        output: (M, K)
    """
    M, K = hidden_states.shape
    num_experts = w1.shape[0]
    topk = topk_ids.shape[1]
    D = w1.shape[1] // 2

    # Expand each token once per routed slot, then run one dense matmul per
    # expert. This replaces the per-(token, slot) Python loop (M*topk device
    # syncs) with E loops, independent of the token count.
    x = hidden_states.to(torch.float32).repeat_interleave(topk, dim=0)
    flat_ids = topk_ids.reshape(-1).to(torch.int64)
    flat_weights = topk_weights.reshape(-1).to(torch.float32)
    if weight_on_input:
        x *= flat_weights[:, None]

    z = torch.empty(M * topk, 2 * D, device=hidden_states.device, dtype=torch.float32)
    for e in range(num_experts):
        sel = flat_ids == e
        if sel.any():
            z[sel] = x[sel] @ w1[e].to(torch.float32).T

    gate, up = z[:, :D], z[:, D:]
    act = (gate * torch.sigmoid(gate)) * up  # SiLU(gate) * up

    r = torch.empty(M * topk, K, device=hidden_states.device, dtype=torch.float32)
    for e in range(num_experts):
        sel = flat_ids == e
        if sel.any():
            r[sel] = act[sel] @ w2[e].to(torch.float32).T

    if not weight_on_input:
        r *= flat_weights[:, None]
    output = r.view(M, topk, K).sum(dim=1)
    return output.to(hidden_states.dtype)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "mthreads", reason="MUSA dense MoE graph padding")
def test_mthreads_dense_moe_graph_replay():
    # 4096 tokens select dense MoE. Keep the expert weights small for CI.
    tokens, experts, dim = 4096, 8, 256
    torch.manual_seed(0)
    kw = {"device": device, "dtype": torch.bfloat16}
    x = torch.randn(tokens, dim, **kw)
    w1 = torch.randn(experts, 2 * dim, dim, **kw) / dim**0.5
    w2 = torch.randn(experts, dim, dim, **kw) / dim**0.5
    weights = torch.full((tokens, 2), 0.5, device=device, dtype=torch.float32)
    ids = torch.tensor([2, 3], device=device, dtype=torch.int32).repeat(tokens, 1)

    fused_experts_impl(x, w1, w2, weights, ids)
    torch_device_fn.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        out = fused_experts_impl(x, w1, w2, weights, ids)

    # Change the number of padded expert rows without recapturing the graph.
    for pair in ([4, 5], [2, 3]):
        ids[::3] = torch.tensor(pair, device=device, dtype=ids.dtype)
        out.fill_(float("nan"))
        graph.replay()
        torch_device_fn.synchronize()
        assert_moe_close(out, torch_fused_moe_reference(x, w1, w2, weights, ids))


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("config", FUSED_MOE_CONFIGS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_moe_vs_ref(config, dtype):
    """Test FlagGems fused_moe against a pure PyTorch reference."""
    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    device = flaggems_vllm.device

    torch.manual_seed(0)

    # Generate inputs with controlled magnitude to avoid numerical blow-up
    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
    w1 = torch.randn(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=dtype,
    ) * (1.0 / hidden_size**0.5)
    w2 = torch.randn(
        num_experts, hidden_size, intermediate_size, device=device, dtype=dtype
    ) * (1.0 / intermediate_size**0.5)

    # Generate routing
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, dtype)

    # FlagGems result
    result = fused_experts_impl(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
    )

    # Pure PyTorch reference (no vLLM dependency)
    ref = torch_fused_moe_reference(hidden_states, w1, w2, topk_weights, topk_ids)

    torch_device_fn.synchronize()

    # Fused bf16/fp16 kernels accumulate rounding errors across two GEMMs
    # and an activation; use tolerances proportional to output magnitude.
    assert_moe_close(result, ref)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "mthreads", reason="MUSA launch selection")
@pytest.mark.parametrize("tokens", [2047, 2048, 3072, 3073, 8255, 8256, 16384, 16385])
@pytest.mark.parametrize("down", [False, True])
def test_mthreads_prefill_launch(monkeypatch, tokens, down):
    import triton.language as tl

    torch.manual_seed(0)
    n, k = (3584, 512) if down else (1024, 3584)
    opts = dict(device=device, dtype=torch.bfloat16)
    a = torch.randn((tokens * 4 if down else tokens, k), **opts)
    b = torch.randn((64, n, k), **opts) / k**0.5
    logits = torch.randn(tokens, 64, device=device, dtype=torch.float32)
    weights, ids = make_topk_routing(logits, 4, torch.bfloat16)
    routing = flaggems_vllm.moe_align_block_size(ids, 128, 64)
    config = dict(
        BLOCK_SIZE_M=128,
        BLOCK_SIZE_N=128,
        BLOCK_SIZE_K=64,
        GROUP_SIZE_M=1 if tokens < 8256 else 16,
        SPLIT_K=1,
        num_warps=8,
        num_stages=3,
    )

    def launch(cfg):
        original = cfg.copy()
        out = torch.empty((tokens, 4, n), **opts)
        flaggems_vllm.invoke_fused_moe_triton_kernel(
            a,
            b,
            out,
            None,
            None,
            weights if down else None,
            *routing,
            down,
            1 if down else 4,
            cfg,
            tl.bfloat16,
        )
        assert cfg == original
        return out

    monkeypatch.delenv("FLAGGEMS_MUSA_MOE_TUNING", raising=False)
    baseline = launch(config)
    monkeypatch.setenv("FLAGGEMS_MUSA_MOE_TUNING", "1")
    for cfg in (config, dict(config, num_stages=2)):
        actual = launch(cfg)
        torch.testing.assert_close(actual, baseline, rtol=0.025, atol=0.03)


@pytest.fixture
def plain_production_baseline():
    from benchmark.test_fused_moe import production_moe_op

    if production_moe_op(vendor_name) is not None:
        reason = _production_baseline_skip_reason(
            "plain", _plain_production_requirements()
        )
        if reason:
            pytest.skip(reason)
    from benchmark import test_fused_moe as benchmark_plain

    release = getattr(benchmark_plain, "_release_vendor_layer", None)
    if release is not None:
        release()
    try:
        yield
    finally:
        if release is not None:
            release()


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("config", FUSED_MOE_CONFIGS)
@pytest.mark.parametrize("dtype", _VLLM_REF_DTYPES)
def test_fused_moe_vs_vllm(config, dtype, plain_production_baseline):
    """Test FlagGems fused_moe against the vLLM reference implementation."""
    if flaggems_vllm.vendor_name == "enflame":
        pytest.skip(
            "enflame: vLLM fused_experts_impl reference requires vllm._C ops "
            "(_moe_C.moe_align_block_size) and platform get_device_name(), both "
            "unavailable in the enflame image"
        )
    if _vllm_moe_reference is None:
        pytest.skip("no production FusedMoE baseline for this vendor")
    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    device = flaggems_vllm.device

    torch.manual_seed(0)

    # Generate inputs with controlled magnitude to avoid numerical blow-up
    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
    w1 = torch.randn(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=dtype,
    ) * (1.0 / hidden_size**0.5)
    w2 = torch.randn(
        num_experts, hidden_size, intermediate_size, device=device, dtype=dtype
    ) * (1.0 / intermediate_size**0.5)

    # Generate routing
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, dtype)

    # FlagGems result
    result = fused_experts_impl(hidden_states, w1, w2, topk_weights, topk_ids)

    # Reference result
    ref = _vllm_moe_reference(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
    )

    torch_device_fn.synchronize()

    # Fused bf16/fp16 kernels accumulate rounding errors across two GEMMs
    # and an activation; use tolerances proportional to output magnitude.
    assert_moe_close(result, ref)


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("tokens", [0, 1, 3, 4, 16, 30, 31, 32, 33, 40, 64, 65])
@pytest.mark.parametrize("down", [False, True])
@pytest.mark.skipif(vendor_name != "mthreads", reason="MUSA MoE projections")
def test_mthreads_decode_projections(monkeypatch, tokens, down):
    check_mthreads_decode_projection(monkeypatch, tokens, down, experts=64)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "mthreads", reason="MUSA launch selection")
@pytest.mark.parametrize("tokens", [1, 3, 4, 30, 31, 32, 33, 64, 65])
@pytest.mark.parametrize("down", [False, True])
def test_mthreads_decode_other_expert_count(monkeypatch, tokens, down):
    check_mthreads_decode_projection(monkeypatch, tokens, down, experts=32)


def check_mthreads_decode_projection(monkeypatch, tokens, down, experts):
    import triton.language as tl

    torch.manual_seed(0)
    n, k = (3584, 512) if down else (1024, 3584)
    opts = dict(device=device, dtype=torch.bfloat16)
    a = torch.randn((tokens * 4 if down else tokens, k), **opts)
    b = torch.randn((experts, n, k), **opts) / k**0.5
    logits = torch.randn(tokens, experts, device=device, dtype=torch.float32)
    weights, ids = make_topk_routing(logits, 4, torch.bfloat16)
    config = dict(
        BLOCK_SIZE_M=16 if tokens <= 32 else 32,
        BLOCK_SIZE_N=64,
        BLOCK_SIZE_K=128,
        GROUP_SIZE_M=1,
        SPLIT_K=1,
        num_warps=4,
        num_stages=4 if tokens <= 32 else 3,
    )
    routing = flaggems_vllm.moe_align_block_size(ids, config["BLOCK_SIZE_M"], experts)

    # Compute each routed projection in FP32 without expanding the expert weights.
    expected = torch.empty((tokens, 4, n), **opts)
    for expert in ids.unique().tolist():
        rows, slots = torch.where(ids == expert)
        x = a[rows * 4 + slots] if down else a[rows]
        projected = x.float() @ b[expert].float().T
        if down:
            projected *= weights[rows, slots, None]
        expected[rows, slots] = projected.bfloat16()

    def check_projection(cfg):
        original = cfg.copy()
        out = torch.full_like(expected, float("nan"))
        flaggems_vllm.invoke_fused_moe_triton_kernel(
            a,
            b,
            out,
            None,
            None,
            weights if down else None,
            *routing,
            down,
            1 if down else 4,
            cfg,
            tl.bfloat16,
        )
        assert cfg == original
        torch.testing.assert_close(out, expected, rtol=0.025, atol=0.03)

    monkeypatch.delenv("FLAGGEMS_MUSA_MOE_TUNING", raising=False)
    check_projection(config)
    monkeypatch.setenv("FLAGGEMS_MUSA_MOE_TUNING", "1")
    check_projection(config)
    check_projection(dict(config, num_stages=2))


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("num_tokens", (4108, 4435))
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX FP16 overflow regression")
def test_fused_moe_fp16_router_weight_overflow(num_tokens, plain_production_baseline):
    num_experts, hidden_size, intermediate_size, topk = 256, 2048, 128, 8
    device = flaggems_vllm.device
    dtype = torch.float16
    torch.manual_seed(0)
    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
    w1 = torch.randn(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=dtype,
    )
    w2 = torch.randn(
        num_experts, hidden_size, intermediate_size, device=device, dtype=dtype
    )
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, dtype)

    result = fused_experts_impl(hidden_states, w1, w2, topk_weights, topk_ids)
    ref = _vllm_moe_reference(hidden_states, w1, w2, topk_weights, topk_ids)
    torch_device_fn.synchronize()

    assert torch.isfinite(result).all()
    assert torch.isfinite(ref).all()
    rel_l2 = (result.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
    assert rel_l2 < 1e-2, f"relative L2 error is too large: {rel_l2}"


def _make_fp8_w8a8_inputs(config):
    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    device = flaggems_vllm.device
    dtype = torch.bfloat16

    torch.manual_seed(0)

    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)

    # Create FP8 weights: quantize and store scale
    w1_fp32 = torch.randn(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=torch.float32,
    ) * (1.0 / hidden_size**0.5)
    w2_fp32 = torch.randn(
        num_experts,
        hidden_size,
        intermediate_size,
        device=device,
        dtype=torch.float32,
    ) * (1.0 / intermediate_size**0.5)

    # Per-tensor quantization of weights
    finfo = torch.finfo(torch.float8_e4m3fn)
    fp8_max = finfo.max
    eps = 1e-10

    # Quantize w1 per-expert
    w1_scales = []
    w1_fp8_list = []
    for e in range(num_experts):
        amax = w1_fp32[e].abs().amax().clamp(min=eps)
        scale = amax / fp8_max
        w1_q = (w1_fp32[e] / scale).clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn)
        w1_fp8_list.append(w1_q)
        w1_scales.append(scale)
    w1_fp8 = torch.stack(w1_fp8_list)
    w1_scale = torch.tensor(w1_scales, device=device, dtype=torch.float32)

    # Quantize w2 per-expert
    w2_scales = []
    w2_fp8_list = []
    for e in range(num_experts):
        amax = w2_fp32[e].abs().amax().clamp(min=eps)
        scale = amax / fp8_max
        w2_q = (w2_fp32[e] / scale).clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn)
        w2_fp8_list.append(w2_q)
        w2_scales.append(scale)
    w2_fp8 = torch.stack(w2_fp8_list)
    w2_scale = torch.tensor(w2_scales, device=device, dtype=torch.float32)

    # Generate routing
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, dtype)

    return hidden_states, w1_fp8, w2_fp8, topk_weights, topk_ids, w1_scale, w2_scale


def _run_fp8_baseline(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    blockwise=False,
):
    """Run the same FP8 baseline selector as the FP8 benchmarks."""
    if blockwise:
        from benchmark.test_fused_moe_fp8_blockwise import fp8_blockwise_baseline_op

        op = fp8_blockwise_baseline_op(vendor_name)
    else:
        from benchmark.test_fused_moe_fp8 import fp8_baseline_op

        op = fp8_baseline_op(vendor_name)
    if op is None:
        raise RuntimeError(f"no FP8 benchmark baseline for vendor {vendor_name!r}")
    if blockwise:
        # Blockwise production adapters take the scales before the routing.
        return op(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
        )
    return op(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )


def _fp8_production_baseline_skip_reason(blockwise=False):
    """Return a skip reason when the production FP8 baseline API is missing.

    The production FP8 adapter targets the vLLM >= 0.32 FusedMoE API.
    Older vendor images (for example the vLLM 0.28 MThreads CI image) lack
    ``weights_already_processed`` and related helpers. Skip the cross-check
    explicitly instead of falling back to the stock vLLM baseline.
    """
    if blockwise:
        from benchmark.test_fused_moe_fp8_blockwise import production_fp8_moe_op
    else:
        from benchmark.test_fused_moe_fp8 import production_fp8_moe_op

    if production_fp8_moe_op(vendor_name) is None:
        return None
    return _production_baseline_skip_reason(
        "blockwise FP8" if blockwise else "FP8",
        _fp8_production_requirements(),
    )


@pytest.fixture
def fp8_production_baseline():
    reason = _fp8_production_baseline_skip_reason()
    if reason:
        pytest.skip(reason)
    from benchmark.test_fused_moe_fp8 import _release_layer

    _release_layer()
    try:
        yield
    finally:
        _release_layer()


@pytest.fixture
def fp8_blockwise_production_baseline():
    reason = _fp8_production_baseline_skip_reason(blockwise=True)
    if reason:
        pytest.skip(reason)
    from benchmark.test_fused_moe_fp8_blockwise import _release_layer

    _release_layer()
    try:
        yield
    finally:
        _release_layer()


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("config", FUSED_MOE_FP8_CONFIGS)
@pytest.mark.skipif(
    not (FP8_AVAILABLE and RUN_FP8_MODES),
    reason="FP8 quantization requires NVIDIA Hopper or an FP8-capable accelerator "
    "in the FP8 coverage set",
)
def test_accuracy_fused_moe_fp8(config):
    """Test FlagGems fused_moe with FP8 W8A8 quantization."""
    (
        hidden_states,
        w1_fp8,
        w2_fp8,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    ) = _make_fp8_w8a8_inputs(config)

    # FlagGems FP8 result
    result = fused_experts_impl(
        hidden_states,
        w1_fp8,
        w2_fp8,
        topk_weights,
        topk_ids,
        use_fp8_w8a8=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )

    # Reference: use the dequantized weights (fp8 → float) for reference
    w1_deq = torch.empty(
        w1_fp8.shape, device=flaggems_vllm.device, dtype=torch.bfloat16
    )
    w2_deq = torch.empty(
        w2_fp8.shape, device=flaggems_vllm.device, dtype=torch.bfloat16
    )
    for e in range(w1_fp8.shape[0]):
        w1_deq[e] = (w1_fp8[e].float() * w1_scale[e]).to(torch.bfloat16)
        w2_deq[e] = (w2_fp8[e].float() * w2_scale[e]).to(torch.bfloat16)

    ref = torch_fused_moe_quantized_reference(
        hidden_states, w1_deq, w2_deq, topk_weights, topk_ids, quant_mode="fp8"
    )

    torch_device_fn.synchronize()

    # FP8 quantization introduces more error than bf16: two quantized GEMMs
    # plus the activation accumulate rounding error.
    assert_moe_close(result, ref, "fp8")


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("config", FUSED_MOE_FP8_CONFIGS)
@pytest.mark.skipif(
    not (FP8_AVAILABLE and RUN_FP8_MODES),
    reason="FP8 vLLM cross-check requires NVIDIA Hopper or an FP8-capable "
    "accelerator in the FP8 coverage set",
)
def test_fused_moe_fp8_vs_vllm(config, fp8_production_baseline):
    """Cross-check FP8 W8A8 against the benchmark production baseline."""
    (
        hidden_states,
        w1_fp8,
        w2_fp8,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    ) = _make_fp8_w8a8_inputs(config)

    result = fused_experts_impl(
        hidden_states,
        w1_fp8,
        w2_fp8,
        topk_weights,
        topk_ids,
        use_fp8_w8a8=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )
    ref = _run_fp8_baseline(
        hidden_states,
        w1_fp8,
        w2_fp8,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        blockwise=False,
    )

    torch_device_fn.synchronize()
    assert_moe_close(result, ref, "fp8")


def _fake_quantize_fp8(tensor: torch.Tensor):
    """Simulate FP8 E4M3 quantization round-trip for reference computation."""
    finfo = torch.finfo(torch.float8_e4m3fn)
    fp8_max = finfo.max
    eps = 1e-10
    # Per-token quantization (matches the fused Triton quant path in
    # flaggems_vllm.ops.fused_moe._fp8_quantize: one scale per row)
    amax = tensor.abs().amax(dim=-1, keepdim=True).clamp(min=eps).float()
    scale = amax / fp8_max
    q = (tensor.float() / scale).clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn)
    return q.float() * scale  # dequantized


def _fake_quantize_int8(tensor: torch.Tensor):
    """Simulate INT8 quantization round-trip for reference computation."""
    eps = 1e-10
    # Per-token quantization
    amax = tensor.abs().amax(dim=-1, keepdim=True).clamp(min=eps).float()
    scale = amax / 127.0
    q = (tensor.float() / scale).round().clamp(-128, 127).to(torch.int8)

    return q.float() * scale  # dequantized


def torch_fused_moe_quantized_reference(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    quant_mode: str = "fp8",
) -> torch.Tensor:
    """Reference fused MoE with simulated quantization noise.

    Simulates the quantization → dequantization round-trip on activations
    to model the same numerical behavior as the quantized kernel path.
    """
    M, K = hidden_states.shape
    topk = topk_ids.shape[1]
    output = torch.zeros(M, K, device=hidden_states.device, dtype=hidden_states.dtype)

    if quant_mode == "fp8":
        fake_quant = _fake_quantize_fp8
    else:
        fake_quant = _fake_quantize_int8

    for m in range(M):
        for j in range(topk):
            e = topk_ids[m, j].item()
            weight = topk_weights[m, j]
            # Quantize activation before GEMM1
            h_q = fake_quant(hidden_states[m].unsqueeze(0)).squeeze(0)
            # GEMM1
            z = h_q.float() @ w1[e].T.float()
            # SiLU-and-Mul
            D = z.shape[-1] // 2
            gate, up = z[:D], z[D:]
            s = (gate * torch.sigmoid(gate)) * up
            # Quantize intermediate before GEMM2
            s_q = fake_quant(s.unsqueeze(0)).squeeze(0)
            # GEMM2
            r = s_q.float() @ w2[e].T.float()
            output[m] += (weight.float() * r).to(output.dtype)

    return output


def _make_int8_benchmark_inputs(config):
    """Build production-contract INT8 W8A8 inputs for a benchmark shape.

    Uses direct INT8 random weights with realistic per-channel scales and the
    production int32 expert-id / float32 router-weight contract.  Unlike the
    historical fp32 weight construction this never materializes fp32 weights,
    so the largest benchmark shapes fit in device memory.
    """
    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    device = flaggems_vllm.device
    dtype = torch.bfloat16
    torch.manual_seed(0)

    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
    w1_int8 = torch.empty(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=torch.int8,
    )
    w2_int8 = torch.empty(
        num_experts,
        hidden_size,
        intermediate_size,
        device=device,
        dtype=torch.int8,
    )
    # Fill one expert at a time: Ascend's int8 randint path allocates a large
    # temporary, so the full DeepSeek/285B tensors cannot be generated at once
    # on 64 GiB cards.
    for expert in range(num_experts):
        w1_int8[expert] = torch.randint(
            -127,
            128,
            (intermediate_size * 2, hidden_size),
            device=device,
            dtype=torch.int8,
        )
        w2_int8[expert] = torch.randint(
            -127,
            128,
            (hidden_size, intermediate_size),
            device=device,
            dtype=torch.int8,
        )
    w1_scale = (
        torch.rand(num_experts, intermediate_size * 2, device=device) * 0.5 + 0.5
    ) / (127.0 * hidden_size**0.5)
    w2_scale = (torch.rand(num_experts, hidden_size, device=device) * 0.5 + 0.5) / (
        127.0 * intermediate_size**0.5
    )
    if vendor_name == "ascend":
        # Ascend production layers store scales in the model dtype; round both
        # Gems and baseline inputs identically before comparing.
        w1_scale = w1_scale.to(dtype).to(torch.float32)
        w2_scale = w2_scale.to(dtype).to(torch.float32)
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, dtype)
    return (
        hidden_states,
        w1_int8,
        w2_int8,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    )


def torch_fused_moe_int8_reference(
    hidden_states,
    w1_int8,
    w2_int8,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    weight_on_input=False,
):
    """Low-memory pure-PyTorch reference for per-channel W8A8 INT8 MoE.

    Mirrors the production quantization contract: per-token dynamic INT8
    quantization for both activations, per-output-channel INT8 weights, and
    fp32 accumulation of the routed expert outputs.  It dequantizes one
    expert at a time so the benchmark-sized shapes fit in GPU memory.
    """
    device = hidden_states.device
    dtype = hidden_states.dtype
    num_tokens, hidden_size = hidden_states.shape
    topk = topk_ids.shape[1]
    intermediate_size = w1_int8.shape[1] // 2
    eps = 1e-10

    x = hidden_states.to(torch.float32)
    x_amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    x_scale = x_amax / 127.0
    h_q = (x / x_scale).round().clamp(-128, 127) * x_scale

    flat_ids = topk_ids.reshape(-1).to(torch.int64)
    flat_weights = topk_weights.reshape(-1).to(torch.float32)
    token_ids = torch.arange(num_tokens, device=device).repeat_interleave(topk)
    out = torch.zeros(num_tokens, hidden_size, device=device, dtype=torch.float32)

    for expert in range(w1_int8.shape[0]):
        selected = flat_ids == expert
        if not selected.any():
            continue
        rows = token_ids[selected]
        w1 = (
            (w1_int8[expert].to(torch.float32) * w1_scale[expert][:, None])
            .to(dtype)
            .to(torch.float32)
        )
        z = h_q[rows] @ w1.T
        if weight_on_input:
            z *= flat_weights[selected][:, None]
        gate, up = z[:, :intermediate_size], z[:, intermediate_size:]
        act = (gate * torch.sigmoid(gate)) * up
        act_amax = act.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
        act_scale = act_amax / 127.0
        act_q = (act / act_scale).round().clamp(-128, 127) * act_scale
        w2 = (
            (w2_int8[expert].to(torch.float32) * w2_scale[expert][:, None])
            .to(dtype)
            .to(torch.float32)
        )
        expert_out = act_q @ w2.T
        if not weight_on_input:
            expert_out *= flat_weights[selected][:, None]
        out.index_add_(0, rows, expert_out)
    return out.to(dtype)


def torch_w8a8_block_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    block_size: list[int],
    output_dtype: torch.dtype,
    compute_type: torch.dtype = torch.float32,
) -> torch.Tensor:
    a = a.to(compute_type)
    b = b.to(compute_type)
    assert a.shape[-1] == b.shape[-1]
    assert b.ndim == 2 and b.is_contiguous() and b_scales.ndim == 2
    assert len(block_size) == 2
    block_n, block_k = block_size
    assert (a.shape[-1] + block_k - 1) // block_k == a_scales.shape[-1]
    assert a.shape[:-1] == a_scales.shape[:-1]

    m = a.numel() // a.shape[-1]
    n, k = b.shape
    origin_c_shape = a.shape[:-1] + (n,)
    a = a.reshape(m, a.shape[-1])
    a_scales = a_scales.reshape(m, a_scales.shape[-1])
    n_tiles = (n + block_n - 1) // block_n
    k_tiles = (k + block_k - 1) // block_k
    assert n_tiles == b_scales.shape[0]
    assert k_tiles == b_scales.shape[1]

    c = torch.zeros((m, n), dtype=compute_type, device=a.device)
    a_tiles = [a[:, i * block_k : min((i + 1) * block_k, k)] for i in range(k_tiles)]
    b_tiles = [
        [
            b[
                j * block_n : min((j + 1) * block_n, n),
                i * block_k : min((i + 1) * block_k, k),
            ]
            for i in range(k_tiles)
        ]
        for j in range(n_tiles)
    ]
    c_tiles = [c[:, j * block_n : min((j + 1) * block_n, n)] for j in range(n_tiles)]
    a_scale_tiles = [a_scales[:, i : i + 1] for i in range(k_tiles)]

    for i in range(k_tiles):
        for j in range(n_tiles):
            scale = a_scale_tiles[i] * b_scales[j][i]
            c_tiles[j][:, :] += torch.matmul(a_tiles[i], b_tiles[j][i].t()) * scale

    return c.reshape(origin_c_shape).to(output_dtype)


def torch_per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    dtype: torch.dtype = torch.float8_e4m3fn,
):
    assert x.shape[-1] % group_size == 0
    assert x.is_contiguous()

    finfo = torch.finfo(dtype)
    x_reshaped = x.reshape(x.numel() // group_size, group_size)
    # gcu400: aten max(dim) with bf16 inputs aborts the process (torch_gcu
    # raises TOPSATEN_STATUS_NOT_SUPPORT via Check failed); amax has no index
    # output and is bitwise-identical to max(dim)[0].
    if flaggems_vllm.vendor_name == "enflame":
        amax = x_reshaped.abs().amax(dim=-1, keepdim=True)
    else:
        amax = x_reshaped.abs().max(dim=-1, keepdim=True)[0]
    amax = amax.clamp(min=eps).to(torch.float32)
    x_scales = amax / finfo.max
    x_quant = (x_reshaped / x_scales).clamp(min=finfo.min, max=finfo.max).to(dtype)
    x_quant = x_quant.reshape(x.shape)
    x_scales = x_scales.reshape(x.shape[:-1] + (x.shape[-1] // group_size,))

    return x_quant, x_scales


def torch_w8a8_block_fp8_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    block_shape: list[int],
):
    batch_size, hidden_size = hidden_states.shape
    topk = topk_ids.size(1)
    expanded_hidden = hidden_states.view(batch_size, -1, hidden_size).repeat(1, topk, 1)
    expanded_hidden = expanded_hidden.reshape(-1, hidden_size)
    out = torch.zeros(
        batch_size * topk,
        w2.shape[1],
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )

    flat_weights = topk_weights.view(-1)
    flat_ids = topk_ids.view(-1)
    _, block_k = block_shape
    hidden_q, hidden_scale = torch_per_token_group_quant_fp8(expanded_hidden, block_k)
    hidden_q = hidden_q.to(torch.float32)

    def silu_and_mul(x):
        import torch.nn.functional as F

        d = x.shape[-1] // 2
        return F.silu(x[..., :d]) * x[..., d:]

    for expert_idx in range(w1.shape[0]):
        mask = flat_ids == expert_idx
        if mask.sum():
            inter = torch_w8a8_block_matmul(
                hidden_q[mask],
                w1[expert_idx],
                hidden_scale[mask],
                w1_scale[expert_idx],
                block_shape,
                output_dtype=hidden_states.dtype,
            )
            act = silu_and_mul(inter)
            act_q, act_scale = torch_per_token_group_quant_fp8(act, block_k)
            out[mask] = torch_w8a8_block_matmul(
                act_q,
                w2[expert_idx],
                act_scale,
                w2_scale[expert_idx],
                block_shape,
                output_dtype=hidden_states.dtype,
            )

    return (
        out.view(batch_size, -1, w2.shape[1])
        * flat_weights.view(batch_size, -1, 1).to(out.dtype)
    ).sum(dim=1)


def _make_fp8_blockwise_inputs(config, block_shape, positive_scales=False):
    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    device = flaggems_vllm.device
    dtype = torch.bfloat16
    torch.manual_seed(0)

    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
    w1_fp8 = (
        torch.randn(
            num_experts,
            intermediate_size * 2,
            hidden_size,
            device=device,
            dtype=torch.float32,
        )
        * (1.0 / hidden_size**0.5)
    ).to(torch.float8_e4m3fn)
    w2_fp8 = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=torch.float32,
        )
        * (1.0 / intermediate_size**0.5)
    ).to(torch.float8_e4m3fn)

    w1_scale_shape = (
        num_experts,
        ceil(intermediate_size * 2 / block_shape[0]),
        ceil(hidden_size / block_shape[1]),
    )
    w2_scale_shape = (
        num_experts,
        ceil(hidden_size / block_shape[0]),
        ceil(intermediate_size / block_shape[1]),
    )
    if positive_scales:
        w1_scale = torch.rand(w1_scale_shape, device=device, dtype=torch.float32) + 0.01
        w2_scale = torch.rand(w2_scale_shape, device=device, dtype=torch.float32) + 0.01
    else:
        w1_scale = torch.randn(w1_scale_shape, device=device, dtype=torch.float32)
        w2_scale = torch.randn(w2_scale_shape, device=device, dtype=torch.float32)

    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, dtype)

    return hidden_states, w1_fp8, w2_fp8, topk_weights, topk_ids, w1_scale, w2_scale


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("config", FUSED_MOE_FP8_BLOCKWISE_CONFIGS)
@pytest.mark.parametrize("block_shape", [[128, 128]])
@pytest.mark.skipif(
    not (FP8_AVAILABLE and RUN_FP8_MODES),
    reason="FP8 blockwise quantization requires NVIDIA Hopper or an FP8-capable "
    "accelerator in the FP8 coverage set",
)
def test_fused_moe_fp8_blockwise(config, block_shape):
    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    if hidden_size % block_shape[1] != 0:
        # Invalid shape for block-wise quantization
        pytest.skip("FP8 blockwise test requires aligned projection sizes")
    if intermediate_size % block_shape[0] != 0:
        # Invalid shape for block-wise quantization
        pytest.skip("FP8 blockwise test requires aligned projection sizes")

    (
        hidden_states,
        w1_fp8,
        w2_fp8,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    ) = _make_fp8_blockwise_inputs(config, block_shape)

    result = fused_experts_impl(
        hidden_states,
        w1_fp8,
        w2_fp8,
        topk_weights,
        topk_ids,
        use_fp8_w8a8=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        block_shape=block_shape,
    )

    ref = torch_w8a8_block_fp8_moe(
        hidden_states,
        w1_fp8,
        w2_fp8,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        block_shape,
    )

    torch_device_fn.synchronize()

    assert_moe_close(result, ref, "fp8_blockwise")


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("config", FUSED_MOE_FP8_BLOCKWISE_CONFIGS)
@pytest.mark.parametrize("block_shape", [[128, 128]])
@pytest.mark.skipif(
    not (FP8_AVAILABLE and RUN_FP8_MODES),
    reason="FP8 blockwise vLLM cross-check requires NVIDIA Hopper or an "
    "FP8-capable accelerator in the FP8 coverage set",
)
def test_fused_moe_fp8_blockwise_vs_vllm(
    config, block_shape, fp8_blockwise_production_baseline
):
    """Cross-check FP8 blockwise against the benchmark production baseline."""
    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    if hidden_size % block_shape[1] != 0:
        pytest.skip("FP8 blockwise test requires aligned projection sizes")
    if intermediate_size % block_shape[0] != 0:
        pytest.skip("FP8 blockwise test requires aligned projection sizes")

    (
        hidden_states,
        w1_fp8,
        w2_fp8,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    ) = _make_fp8_blockwise_inputs(config, block_shape, positive_scales=True)

    result = fused_experts_impl(
        hidden_states,
        w1_fp8,
        w2_fp8,
        topk_weights,
        topk_ids,
        use_fp8_w8a8=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        block_shape=block_shape,
    )
    ref = _run_fp8_baseline(
        hidden_states,
        w1_fp8,
        w2_fp8,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        blockwise=True,
    )

    torch_device_fn.synchronize()
    assert_moe_close(result, ref, "fp8_blockwise")


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("config", FUSED_MOE_INT8_CONFIGS)
@pytest.mark.skipif(
    not _SUPPORTS_INT8 or not RUN_INT8_MODES,
    reason="INT8 W8A8 is not covered on this vendor (see _OFFICIAL_PRECISION)",
)
def test_fused_moe_int8(config):
    """Test FlagGems fused_moe with INT8 W8A8 per-channel quantization."""
    if config in INT8_BENCHMARK_CONFIGS:
        # Benchmark shapes carry production-sized weight slabs; use direct INT8
        # inputs and the per-expert reference to stay memory bounded.
        (
            hidden_states,
            w1_int8,
            w2_int8,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
        ) = _make_int8_benchmark_inputs(config)

        result = fused_experts_impl(
            hidden_states,
            w1_int8,
            w2_int8,
            topk_weights,
            topk_ids,
            use_int8_w8a8=True,
            per_channel_quant=True,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
        )

        ref = torch_fused_moe_int8_reference(
            hidden_states,
            w1_int8,
            w2_int8,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
        )

        torch_device_fn.synchronize()
        assert_moe_close(result, ref, "int8")
        return

    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    device = flaggems_vllm.device
    dtype = torch.bfloat16

    torch.manual_seed(0)

    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)

    # Create INT8 weights: quantize per-channel (per output column of each expert)
    w1_fp32 = torch.randn(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=torch.float32,
    ) * (1.0 / hidden_size**0.5)
    w2_fp32 = torch.randn(
        num_experts,
        hidden_size,
        intermediate_size,
        device=device,
        dtype=torch.float32,
    ) * (1.0 / intermediate_size**0.5)

    eps = 1e-10

    # Per-channel quantization of weights: scale per [expert, output_dim]
    # w1 shape: [E, 2D, K] → scale shape: [E, 2D, 1]
    w1_amax = w1_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    w1_scale_full = w1_amax / 127.0
    w1_int8 = (w1_fp32 / w1_scale_full).round().clamp(-128, 127).to(torch.int8)
    # For the kernel: w1_scale shape [E, 2D] (per-channel: one scale per output dim)
    w1_scale = w1_scale_full.squeeze(-1)

    w2_amax = w2_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    w2_scale_full = w2_amax / 127.0
    w2_int8 = (w2_fp32 / w2_scale_full).round().clamp(-128, 127).to(torch.int8)
    w2_scale = w2_scale_full.squeeze(-1)

    # Generate routing
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, dtype)

    # FlagGems INT8 result
    result = fused_experts_impl(
        hidden_states,
        w1_int8,
        w2_int8,
        topk_weights,
        topk_ids,
        use_int8_w8a8=True,
        per_channel_quant=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )

    # Reference: use dequantized weights
    w1_deq = (w1_int8.float() * w1_scale_full).to(dtype)
    w2_deq = (w2_int8.float() * w2_scale_full).to(dtype)

    ref = torch_fused_moe_quantized_reference(
        hidden_states,
        w1_deq,
        w2_deq,
        topk_weights,
        topk_ids,
        quant_mode="int8",
    )

    torch_device_fn.synchronize()

    assert_moe_close(result, ref, "int8")


@pytest.fixture
def int8_production_baseline():
    from benchmark.test_fused_moe_int8 import _release_baseline_layer, production_moe_op

    production_op = production_moe_op(vendor_name)
    if production_op is not None:
        reason = _production_baseline_skip_reason(
            "INT8", _int8_production_requirements()
        )
        if reason:
            pytest.skip(reason)
    _release_baseline_layer()
    try:
        yield production_op
    finally:
        _release_baseline_layer()


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("config", FUSED_MOE_INT8_CONFIGS)
@pytest.mark.skipif(
    not _SUPPORTS_INT8
    or not RUN_INT8_MODES
    or vendor_name not in _INT8_PRODUCTION_BASELINE_VENDORS,
    reason="needs an INT8 platform and a production vLLM INT8 baseline",
)
def test_fused_moe_int8_vs_vllm(config, int8_production_baseline):
    """Cross-check INT8 W8A8 against the production vLLM FusedMoE baseline."""
    baseline = int8_production_baseline
    if baseline is None:
        pytest.skip("no production INT8 W8A8 FusedMoE baseline on this vendor")

    (
        hidden_states,
        w1_int8,
        w2_int8,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    ) = _make_int8_benchmark_inputs(config)

    result = fused_experts_impl(
        hidden_states,
        w1_int8,
        w2_int8,
        topk_weights,
        topk_ids,
        use_int8_w8a8=True,
        per_channel_quant=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )

    ref = baseline(
        hidden_states,
        w1_int8,
        w2_int8,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    )

    torch_device_fn.synchronize()
    assert_moe_close(result, ref, "int8")


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX INT8 decode")
@pytest.mark.parametrize("topk", [2, 8])
def test_metax_int8_decode(topk, monkeypatch):
    from importlib import import_module

    moe = import_module("flaggems_vllm.runtime.backend._metax.ops.fused_moe")
    if moe._get_device_name() != "MetaX_C550":
        pytest.skip("C550-specific decode path")
    torch.manual_seed(91)
    experts, hidden, intermediate = 4 * topk, 2048, 2048
    x = torch.randn(1, hidden, device=device, dtype=torch.bfloat16)
    w1 = torch.randint(
        -128, 128, (experts, intermediate * 2, hidden), device=device, dtype=torch.int8
    )
    w2 = torch.randint(
        -128, 128, (experts, hidden, intermediate), device=device, dtype=torch.int8
    )
    # Match the production router contract: int32 expert ids.
    ids = torch.arange(
        experts - 1, experts - topk - 1, -1, dtype=torch.int32, device=device
    )[None, :]
    weights = torch.softmax(torch.randn(1, topk, device=device), dim=1)
    scales = torch.rand(experts, 2 * intermediate, 2, device=device) * 0.01
    s2 = torch.rand(experts, hidden, 1, device=device) * 0.01

    def run(s1):
        return fused_experts_impl(
            x,
            w1,
            w2,
            weights,
            ids,
            use_int8_w8a8=True,
            per_channel_quant=True,
            w1_scale=s1,
            w2_scale=s2,
        )

    # A strided scale selects the general path with identical input values.
    ref = run(scales[..., 0])
    original = moe._metax_int8_decode
    calls = []

    def capture(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(moe, "_metax_int8_decode", capture)
    actual = run(scales[..., 0].contiguous())
    assert calls == [True]
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX INT8 row quantization")
@pytest.mark.parametrize("width", [127, 128, 512, 2048, 4096])
def test_metax_int8_quantize_rows(width):
    from flaggems_vllm.ops.fused_moe import _int8_quantize_per_token_triton
    from flaggems_vllm.runtime.backend._metax.ops.fused_moe import _int8_quantize

    torch.manual_seed(92)
    x = torch.randn(1025, width * 2, dtype=torch.bfloat16, device=device)[:, ::2]
    x[0] = 0
    x[1, 0] = float("nan")
    x[2, 1] = float("inf")
    x[3, :5] = torch.tensor([127, 0.5, -1.5, 2.5, -3.5], device=device)
    expected = _int8_quantize_per_token_triton(x)
    actual = _int8_quantize(x, None, True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX INT8 regression")
@pytest.mark.parametrize("num_tokens,intermediate_size", [(4108, 128), (13422, 512)])
def test_fused_moe_int8_metax_qwen(num_tokens, intermediate_size):
    from benchmark.test_fused_moe_int8 import metax_int8_moe_op

    num_experts, hidden_size, topk = 256, 2048, 8
    device = flaggems_vllm.device
    torch.manual_seed(0)
    hidden_states = torch.randn(
        num_tokens, hidden_size, device=device, dtype=torch.bfloat16
    )
    w1_int8 = torch.randint(
        -127,
        128,
        (num_experts, intermediate_size * 2, hidden_size),
        device=device,
        dtype=torch.int8,
    )
    w2_int8 = torch.randint(
        -127,
        128,
        (num_experts, hidden_size, intermediate_size),
        device=device,
        dtype=torch.int8,
    )
    w1_scale = (
        torch.rand(num_experts, intermediate_size * 2, device=device) * 0.5 + 0.5
    ) / (127.0 * hidden_size**0.5)
    w2_scale = (torch.rand(num_experts, hidden_size, device=device) * 0.5 + 0.5) / (
        127.0 * intermediate_size**0.5
    )
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, torch.bfloat16)

    ref = metax_int8_moe_op(
        hidden_states,
        w1_int8,
        w2_int8,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    )
    result = fused_experts_impl(
        hidden_states,
        w1_int8,
        w2_int8,
        topk_weights,
        topk_ids,
        use_int8_w8a8=True,
        per_channel_quant=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )

    torch_device_fn.synchronize()
    assert_moe_close(result, ref, "int8")


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize(
    "config,special_values",
    [
        ((40, 16, 128, 8), False),
        ((16, 8, 2048, 8), False),
        ((40, 16, 2048, 8), False),
        ((1036, 256, 2048, 8), False),
        ((4096, 256, 2048, 8), False),
        ((4108, 256, 2048, 8), False),
        ((6, 8, 2048, 2), True),
        ((4, 8, 4096, 2), False),
        ((3, 16, 7168, 8), False),
        ((65, 256, 7168, 8), True),
        ((2, 8, 2560, 2), False),
        ((6, 8, 4096, 2), True),
        ((4096, 8, 4096, 2), True),
    ],
)
@pytest.mark.skipif(vendor_name != "ascend", reason="requires Ascend INT8 kernels")
def test_fused_moe_int8_ascend_dynamic_quant_scatter(config, special_values):
    from flaggems_vllm.runtime.backend._ascend.ops.fused_moe import (
        _align_experts,
        _align_experts_inverse,
        _gather_quantize_int8,
    )

    num_tokens, num_experts, hidden_size, topk = config
    dtype = torch.bfloat16
    torch.manual_seed(19)
    hidden = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
    if special_values:
        halfways = torch.tensor(
            [-128.0] + [i + 0.5 for i in range(-128, 127)] + [-0.5, 0.5, 127.0],
            device=device,
            dtype=dtype,
        )
        hidden[0].zero_()
        hidden[0, 0] = 127.0
        hidden[0, 1 : 1 + halfways.numel()] = halfways
        hidden[1].zero_()
        hidden[2].zero_()
        hidden[2, 0] = float("inf")
        hidden[3].zero_()
        hidden[3, 0] = float("-inf")
        hidden[4].zero_()
        hidden[4, 0] = float("nan")
        hidden[5].zero_()
        hidden[5, 0] = -0.0

    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, dtype)
    sorted_token_ids, expected_counts = _align_experts(topk_ids, num_experts)
    if topk_ids.numel() > 256:
        inverse = torch.empty_like(sorted_token_ids)
        counts = _align_experts_inverse(topk_ids, num_experts, inverse)
        assert torch.equal(counts, expected_counts)
        quantized, scales, inverse = _gather_quantize_int8(
            hidden, topk_ids, None, inverse
        )
    else:
        quantized, scales, inverse = _gather_quantize_int8(
            hidden, topk_ids, sorted_token_ids
        )

    float_hidden = hidden.float()
    eps = torch.tensor(1e-10, device=device, dtype=torch.float32).to(dtype).float()
    amax = float_hidden.abs().amax(dim=1).maximum(eps)
    amax = torch.where(float_hidden.isnan().any(dim=1), float("nan"), amax)
    reference_scales = amax * (1.0 / 127.0)
    quotient = float_hidden / reference_scales[:, None]
    reference_quantized = torch.where(
        quotient.isnan(), 0.0, quotient.round().clamp(-128, 127)
    ).to(torch.int8)

    flat_ids = sorted_token_ids.to(torch.int64)
    source_rows = flat_ids // topk
    expected_inverse = torch.empty_like(inverse)
    expected_inverse[flat_ids] = torch.arange(
        sorted_token_ids.numel(), device=device, dtype=torch.int32
    )
    torch_device_fn.synchronize()
    assert torch.equal(quantized, reference_quantized.index_select(0, source_rows))
    torch.testing.assert_close(
        scales,
        reference_scales.index_select(0, source_rows)[:, None],
        rtol=1e-3,
        atol=0.0,
        equal_nan=True,
    )
    assert torch.equal(inverse, expected_inverse)


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.skipif(vendor_name != "ascend", reason="requires Ascend INT8 kernels")
def test_fused_moe_int8_ascend_quant_extrema(dtype):
    from flaggems_vllm.runtime.backend._ascend.ops.fused_moe import _quantize_int8

    # Sweep the finite row maxima across exponents, including the largest value.
    info = torch.finfo(dtype)
    peaks = torch.tensor(
        [
            0.0,
            info.tiny,
            1.0,
            127.0,
            info.max / 2,
            info.max,
            float("inf"),
            float("nan"),
        ],
        dtype=dtype,
    )
    hidden = torch.zeros((peaks.numel(), 512), dtype=dtype)
    hidden[:, 0] = peaks
    hidden[:, 1] = -peaks
    hidden[3, 2:256] = torch.arange(-127, 127, dtype=torch.float32) + 0.5
    hidden = hidden.to(device)
    q, scale = _quantize_int8(hidden)
    # The Ascend kernel uses a nonzero FP32 floor even for all-zero FP16 rows.
    # Creating the constant as a torch.float16 tensor would underflow to zero.
    amax = hidden.float().abs().amax(dim=1, keepdim=True)
    ref_scale = amax.clamp_min(1e-10) * (1.0 / 127.0)
    quotient = hidden.float() / ref_scale
    expected = torch.where(quotient.isnan(), 0.0, quotient.round().clamp(-128, 127))
    assert torch.equal(q, expected.to(torch.int8))
    torch.testing.assert_close(scale, ref_scale, rtol=1e-3, atol=0.0, equal_nan=True)


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize(
    "config,special_values",
    [
        ((65, 512), False),
        ((17, 512), True),
        ((17, 2048), True),
        ((129, 2048), True),
        ((129, 14336), True),
        ((257, 14336), True),
        ((513, 14336), True),
        ((513, 4096), True),
        ((65, 4096), True),
        ((6, 5136), True),
        ((6, 14336), True),
    ],
)
@pytest.mark.skipif(vendor_name != "ascend", reason="requires Ascend INT8 kernels")
def test_fused_moe_int8_ascend_quant_tile_stats(config, special_values):
    from flaggems_vllm.runtime.backend._ascend.ops.fused_moe import _quantize_int8

    rows, columns = config
    torch.manual_seed(29)
    hidden = torch.randn(rows, columns, device=device, dtype=torch.bfloat16)
    if special_values:
        hidden[0].zero_()
        hidden[1].zero_()
        hidden[1, 0] = float("inf")
        hidden[2].zero_()
        hidden[2, 0] = float("-inf")
        hidden[3].zero_()
        hidden[3, 0] = float("nan")
        hidden[4].zero_()
        hidden[4, 0] = -0.0
        halfways = torch.tensor(
            [-128.0] + [i + 0.5 for i in range(-128, 127)] + [-0.5, 0.5, 127.0],
            device=device,
            dtype=hidden.dtype,
        )
        hidden[5].zero_()
        hidden[5, 0] = 127.0
        hidden[5, 1 : 1 + halfways.numel()] = halfways

    num_tiles = (columns + 127) // 128
    tile_amax = torch.empty(rows, num_tiles, device=device, dtype=torch.float32)
    tile_nan = torch.empty_like(tile_amax)
    for tile in range(num_tiles):
        values = hidden[:, tile * 128 : (tile + 1) * 128].float()
        tile_amax[:, tile] = values.abs().amax(dim=1)
        tile_nan[:, tile] = torch.where(values.isnan(), values, 0.0).sum(dim=1)

    expected_q, expected_scale = _quantize_int8(hidden)
    result_q, result_scale = _quantize_int8(hidden, tile_amax, tile_nan)
    float_hidden = hidden.float()
    eps = torch.tensor(1e-10, device=device, dtype=hidden.dtype).float()
    amax = float_hidden.abs().amax(dim=1).maximum(eps)
    amax = torch.where(float_hidden.isnan().any(dim=1), float("nan"), amax)
    reference_scales = (amax * (1.0 / 127.0))[:, None]
    quotient = float_hidden / reference_scales
    reference_q = torch.where(
        quotient.isnan(), 0.0, quotient.round().clamp(-128, 127)
    ).to(torch.int8)
    torch_device_fn.synchronize()
    assert torch.equal(expected_q, reference_q)
    assert torch.equal(result_q, reference_q)
    torch.testing.assert_close(
        result_scale, expected_scale, rtol=0, atol=0, equal_nan=True
    )
    torch.testing.assert_close(
        expected_scale, reference_scales, rtol=1e-3, atol=0, equal_nan=True
    )


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize(
    "experts,rows",
    [(8, 129), (256, 2048), (256, 2049), (256, 16383), (256, 16385)],
)
@pytest.mark.skipif(vendor_name != "ascend", reason="requires Ascend INT8 kernels")
def test_fused_moe_int8_ascend_sorted_routes(experts, rows):
    from flaggems_vllm.runtime.backend._ascend.ops.fused_moe import (
        _align_experts_inverse,
    )

    # An entire block can go to the last expert. Include empty experts and
    # a partial block with the largest valid ID next to the padding sentinel.
    ids = torch.arange(rows, dtype=torch.int32) % 3
    ids[-min(rows, 4097) :] = experts - 1
    inverse = torch.empty(rows, dtype=torch.int32, device=device)
    counts = _align_experts_inverse(ids.to(device), experts, inverse)
    expected = ids.argsort(stable=True).argsort()
    assert torch.equal(inverse.cpu(), expected.int())
    assert torch.equal(counts.cpu(), ids.bincount(minlength=experts).int())


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("k,rows", [(128, 8193), (128, 9217), (512, 16385)])
@pytest.mark.skipif(vendor_name != "ascend", reason="requires Ascend INT8 kernels")
def test_fused_moe_int8_ascend_scheduled_down(k, rows):
    from flaggems_vllm.runtime.backend._ascend.ops.fused_moe import _grouped_matmul_int8

    torch.manual_seed(41)
    n = 2048
    x = torch.randint(-127, 128, (rows, k), device=device, dtype=torch.int8)
    w = torch.randint(-127, 128, (256, n, k), device=device, dtype=torch.int8)
    xs = torch.rand(rows, device=device) * 0.01
    ws = torch.rand(256, n, device=device) * 0.01
    counts = torch.zeros(256, dtype=torch.int32)
    counts[0], counts[127], counts[255] = 1, 128, rows - 129

    def run(start, end, left, right):
        return _grouped_matmul_int8(
            x[start:end],
            w[left:right],
            xs[start:end],
            ws[left:right],
            counts[left:right].to(device),
            torch.bfloat16,
        )

    # Two smaller expert groups use the original scheduler on the same rows.
    actual = run(0, rows, 0, 256)
    assert torch.equal(actual[:129], run(0, 129, 0, 128))
    assert torch.equal(actual[129:], run(129, rows, 128, 256))


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize(
    "hidden,intermediate,topk",
    [(4096, 2048, 2), (4096, 4096, 8), (7168, 2048, 8)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.skipif(vendor_name != "ascend", reason="requires Ascend INT8 kernels")
def test_fused_moe_int8_ascend_direct_routes(hidden, intermediate, topk, dtype):
    from flaggems_vllm.runtime.backend._ascend.ops.fused_moe import fused_experts_int8

    torch.manual_seed(43)
    experts = 8
    x = torch.randn(2, hidden, dtype=dtype, device=device)
    w1 = torch.randint(
        -127, 128, (experts, 2 * intermediate, hidden), dtype=torch.int8, device=device
    )
    w2 = torch.randint(
        -127, 128, (experts, hidden, intermediate), dtype=torch.int8, device=device
    )
    s1 = torch.rand(experts, 2 * intermediate, device=device) * 0.01
    s2 = torch.rand(experts, hidden, device=device) * 0.01
    weights = torch.rand(2, topk, dtype=dtype, device=device)
    ids = torch.tensor(
        [[7, 0, 6, 3, 2, 1, 4, 5], [6, 6, 0, 7, 6, 3, 2, 0]],
        dtype=torch.int32,
        device=device,
    )[:, :topk].contiguous()
    # Two tokens take the sorted path, including repeated expert IDs.
    expected = fused_experts_int8(x, w1, w2, weights, ids, False, s1, s2)
    for row in range(2):
        sl = slice(row, row + 1)
        value = x[sl].clone()
        actual = fused_experts_int8(value, w1, w2, weights[sl], ids[sl], True, s1, s2)
        assert actual.data_ptr() == value.data_ptr()
        torch.testing.assert_close(actual, expected[sl], rtol=0, atol=0, equal_nan=True)


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.skipif(vendor_name != "ascend", reason="requires Ascend INT8 kernels")
def test_fused_moe_int8_ascend_wide_quant(dtype):
    from flaggems_vllm.runtime.backend._ascend.ops.fused_moe import (
        _grouped_matmul_silu_quant_int8,
    )

    # Test a partial final tile, empty experts and non-finite input scales.
    # Splitting at 32 rows per expert forces the original narrow tile and RNE.
    torch.manual_seed(321)
    rows, experts, hidden = 1955, 8, 2048
    x = torch.randint(-127, 128, (rows, hidden), device=device, dtype=torch.int8)
    w = torch.randint(
        -127, 128, (experts, 256, hidden), device=device, dtype=torch.int8
    )
    ws = torch.rand(experts, 256, device=device) * 0.01
    xs = torch.rand(rows, 1, device=device) * 0.01
    xs[:5, 0] = torch.tensor(
        [0.0, float("nan"), float("inf"), 1e-25, 0.125], device=device
    )

    def run(start, end):
        counts = torch.zeros(experts, dtype=torch.int32, device=device)
        counts[0] = end - start
        return _grouped_matmul_silu_quant_int8(
            x[start:end], w, xs[start:end], ws, counts, dtype
        )

    actual = run(0, rows)
    step = 32 * experts
    parts = [run(i, min(i + step, rows)) for i in range(0, rows, step)]
    for result, chunks in zip(actual, zip(*parts)):
        torch.testing.assert_close(
            result, torch.cat(chunks), rtol=0, atol=0, equal_nan=True
        )


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize(
    "config",
    [
        (128, 128, 4),
        (130, 2048, 8),
        (130, 2560, 8),
        (128, 4096, 2),
        (256, 7168, 8),
        (4096, 2048, 8),
    ],
)
@pytest.mark.skipif(vendor_name != "ascend", reason="requires Ascend INT8 kernels")
def test_fused_moe_int8_ascend_unsort_weighted_sum(config):
    import triton

    from flaggems_vllm.runtime.backend._ascend.ops.fused_moe import (
        _moe_unsort_weighted_sum_kernel,
        _unsort_weighted_sum,
    )

    num_tokens, hidden_size, topk = config
    routed_rows = num_tokens * topk
    torch.manual_seed(23)
    cache = torch.randn(routed_rows, hidden_size, device=device, dtype=torch.bfloat16)
    inverse = torch.randperm(routed_rows, device=device, dtype=torch.int32)
    weights = torch.rand(num_tokens, topk, device=device, dtype=torch.bfloat16)
    expected = torch.empty(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)
    result = torch.empty_like(expected)
    block_n = min(1024, triton.next_power_of_2(hidden_size))
    _moe_unsort_weighted_sum_kernel[(num_tokens * triton.cdiv(hidden_size, block_n),)](
        cache,
        inverse,
        weights,
        expected,
        hidden_size,
        top_k=topk,
        BLOCK_N=block_n,
        MASK_N=True,
    )
    _unsort_weighted_sum(cache, inverse, weights, result, topk)
    torch_device_fn.synchronize()
    assert torch.equal(result, expected)


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize(
    "config",
    [
        (1, 8, 128, 256, 2),
        (128, 16, 128, 256, 4),
        (1, 1, 64, 5120, 1),
        (1, 1, 64, 5136, 1),
        (256, 8, 2048, 128, 4),
        (256, 8, 2048, 512, 4),
    ],
)
@pytest.mark.skipif(vendor_name != "ascend", reason="requires vllm-ascend")
def test_fused_moe_int8_ascend_production_baseline(config, int8_production_baseline):
    """Validate the baseline and compare FlagGems directly against it."""
    from benchmark.test_fused_moe_int8 import _ASCEND_CACHE, _ASCEND_FUSED_GMM_MAX_N

    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    dtype = torch.bfloat16
    torch.manual_seed(0)
    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
    w1_int8 = torch.randint(
        -128,
        127,
        (num_experts, intermediate_size * 2, hidden_size),
        device=device,
        dtype=torch.int8,
    )
    w2_int8 = torch.randint(
        -128,
        127,
        (num_experts, hidden_size, intermediate_size),
        device=device,
        dtype=torch.int8,
    )
    w1_scale = (
        (torch.rand(num_experts, intermediate_size * 2, device=device) * 0.01 + 0.001)
        .to(dtype)
        .to(torch.float32)
    )
    w2_scale = (
        (torch.rand(num_experts, hidden_size, device=device) * 0.01 + 0.001)
        .to(dtype)
        .to(torch.float32)
    )
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, dtype)

    native = int8_production_baseline
    assert native is not None
    result = native(
        hidden_states,
        w1_int8,
        w2_int8,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
    )
    assert _ASCEND_CACHE["method"].use_fusion == (
        w1_int8.shape[1] <= _ASCEND_FUSED_GMM_MAX_N
    )
    torch.testing.assert_close(
        _ASCEND_CACHE["layer"].w13_weight_scale_fp32,
        w1_scale,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        _ASCEND_CACHE["layer"].w2_weight_scale.to(torch.float32),
        w2_scale,
        rtol=0,
        atol=0,
    )

    gems_result = fused_experts_impl(
        hidden_states,
        w1_int8,
        w2_int8,
        topk_weights,
        topk_ids,
        use_int8_w8a8=True,
        per_channel_quant=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )
    w1_deq = (w1_int8.float() * w1_scale.unsqueeze(-1)).to(dtype)
    w2_deq = (w2_int8.float() * w2_scale.unsqueeze(-1)).to(dtype)
    ref = torch_fused_moe_quantized_reference(
        hidden_states,
        w1_deq,
        w2_deq,
        topk_weights,
        topk_ids,
        quant_mode="int8",
    )
    torch_device_fn.synchronize()
    assert result.shape == ref.shape
    assert result.dtype == ref.dtype
    assert gems_result.shape == result.shape
    assert gems_result.dtype == result.dtype
    assert_moe_close(result, ref, "int8", "Ascend native vs reference")
    assert_moe_close(gems_result, result, "int8", "FlagGems vs Ascend native")


def torch_fused_moe_weight_only_reference(
    hidden_states: torch.Tensor,
    w1_int: torch.Tensor,
    w2_int: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Reference fused MoE for weight-only quantization.

    Weights are dequantized (w_int * scale) then used in FP computation.
    Activations remain in original precision (no activation quantization).
    """
    M, K = hidden_states.shape
    topk = topk_ids.shape[1]
    output = torch.zeros(M, K, device=hidden_states.device, dtype=hidden_states.dtype)

    for m in range(M):
        for j in range(topk):
            e = topk_ids[m, j].item()
            weight = topk_weights[m, j]
            # Dequantize weights
            w1_deq = w1_int[e].float() * w1_scale[e].unsqueeze(-1).float()
            w2_deq = w2_int[e].float() * w2_scale[e].unsqueeze(-1).float()
            # GEMM1
            z = hidden_states[m].float() @ w1_deq.T
            # SiLU-and-Mul
            D = z.shape[-1] // 2
            gate, up = z[:D], z[D:]
            s = (gate * torch.sigmoid(gate)) * up
            # GEMM2
            r = s @ w2_deq.T
            output[m] += (weight.float() * r).to(output.dtype)

    return output


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("config", FUSED_MOE_QUANT_CONFIGS)
@pytest.mark.skip(reason="W8A16 is outside the fused_experts_impl gating scope")
@pytest.mark.skipif(
    not _SUPPORTS_INT8 or vendor_name == "ascend",
    reason="no native INT8 support on this vendor (see _OFFICIAL_PRECISION); "
    "W8A16 is not covered on Ascend (INT8 W8A8 is the Ascend scope)",
)
def test_fused_moe_int8_w8a16(config):
    """Test FlagGems fused_moe with INT8 W8A16 (weight-only) quantization."""
    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    device = flaggems_vllm.device
    dtype = torch.bfloat16

    torch.manual_seed(0)

    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)

    # Create INT8 weights per-channel
    w1_fp32 = torch.randn(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=torch.float32,
    ) * (1.0 / hidden_size**0.5)
    w2_fp32 = torch.randn(
        num_experts,
        hidden_size,
        intermediate_size,
        device=device,
        dtype=torch.float32,
    ) * (1.0 / intermediate_size**0.5)

    eps = 1e-10
    # Per-channel quantization
    w1_amax = w1_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    w1_scale_full = w1_amax / 127.0
    w1_int8 = (w1_fp32 / w1_scale_full).round().clamp(-128, 127).to(torch.int8)
    w1_scale = w1_scale_full.squeeze(-1)  # [E, 2D]

    w2_amax = w2_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    w2_scale_full = w2_amax / 127.0
    w2_int8 = (w2_fp32 / w2_scale_full).round().clamp(-128, 127).to(torch.int8)
    w2_scale = w2_scale_full.squeeze(-1)  # [E, K]

    # Generate routing
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, dtype)

    # FlagGems INT8 W8A16 result
    result = fused_experts_impl(
        hidden_states,
        w1_int8,
        w2_int8,
        topk_weights,
        topk_ids,
        use_int8_w8a16=True,
        per_channel_quant=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )

    # Reference
    ref = torch_fused_moe_weight_only_reference(
        hidden_states,
        w1_int8,
        w2_int8,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
    )

    torch_device_fn.synchronize()

    # Weight-only quantization keeps activations in full precision, so only
    # the weight rounding error remains.
    assert_moe_close(result, ref, "int8_w8a16")


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize("config", FUSED_MOE_QUANT_CONFIGS)
@pytest.mark.skip(reason="INT4 is outside the fused_experts_impl gating scope")
@pytest.mark.skipif(
    not _SUPPORTS_INT8,
    reason="no native INT8 support on this vendor (see _OFFICIAL_PRECISION)",
)
def test_fused_moe_int4_w4a16(config):
    """Test FlagGems fused_moe with INT4 W4A16 (weight-only) quantization."""
    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    device = flaggems_vllm.device
    dtype = torch.bfloat16

    torch.manual_seed(0)

    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)

    # Create INT4 weights stored in INT8 containers, per-channel
    w1_fp32 = torch.randn(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=torch.float32,
    ) * (1.0 / hidden_size**0.5)
    w2_fp32 = torch.randn(
        num_experts,
        hidden_size,
        intermediate_size,
        device=device,
        dtype=torch.float32,
    ) * (1.0 / intermediate_size**0.5)

    eps = 1e-10
    int4_max = 7
    int4_min = -8

    w1_amax = w1_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    w1_scale_full = w1_amax / int4_max
    w1_int4 = (w1_fp32 / w1_scale_full).round().clamp(int4_min, int4_max).to(torch.int8)
    w1_scale = w1_scale_full.squeeze(-1)

    w2_amax = w2_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    w2_scale_full = w2_amax / int4_max
    w2_int4 = (w2_fp32 / w2_scale_full).round().clamp(int4_min, int4_max).to(torch.int8)
    w2_scale = w2_scale_full.squeeze(-1)

    # Generate routing
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, dtype)

    # FlagGems INT4 W4A16 result
    result = fused_experts_impl(
        hidden_states,
        w1_int4,
        w2_int4,
        topk_weights,
        topk_ids,
        use_int4_w4a16=True,
        per_channel_quant=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )

    # Reference
    ref = torch_fused_moe_weight_only_reference(
        hidden_states,
        w1_int4,
        w2_int4,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
    )

    torch_device_fn.synchronize()

    # INT4 has a coarser quantum, so it needs the widest tolerance.
    assert_moe_close(result, ref, "int4_w4a16")


@pytest.mark.fused_experts_impl
@pytest.mark.parametrize(
    "config",
    [
        (1, 8, 128, 256, 1),
        (4, 8, 128, 256, 2),
        (16, 8, 256, 512, 2),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_moe_apply_router_weight_on_input(config, dtype):
    """Test apply_router_weight_on_input vs default (weight on output)."""
    num_tokens, num_experts, hidden_size, intermediate_size, topk = config
    device = flaggems_vllm.device

    torch.manual_seed(0)

    hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
    w1 = torch.randn(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=dtype,
    ) * (1.0 / hidden_size**0.5)
    w2 = torch.randn(
        num_experts, hidden_size, intermediate_size, device=device, dtype=dtype
    ) * (1.0 / intermediate_size**0.5)

    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, dtype)
    topk_weights[:, 0] = 0.25
    if topk == 2:
        topk_weights[:, 1] = 0.75

    # Default (weight on GEMM2 output)
    result_default = fused_experts_impl(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        apply_router_weight_on_input=False,
    )

    # Weight on GEMM1 input
    result_on_input = fused_experts_impl(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        apply_router_weight_on_input=True,
    )

    torch_device_fn.synchronize()

    # Due to SiLU nonlinearity, these will differ, but both should be
    # close to the reference with weight on the respective path.
    ref = torch_fused_moe_reference(hidden_states, w1, w2, topk_weights, topk_ids)

    # The default (weight on output) should match our standard reference.
    assert_moe_close(result_default, ref)

    ref_on_input = torch_fused_moe_reference(
        hidden_states, w1, w2, topk_weights, topk_ids, weight_on_input=True
    )
    assert_moe_close(result_on_input, ref_on_input)

    assert torch.isfinite(
        result_on_input
    ).all(), "result_on_input has non-finite values"
    assert result_on_input.abs().sum() > 0, "result_on_input is all zeros"


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    not (RUN_INT8_MODES and _SUPPORTS_INT8), reason="INT8 platforms only"
)
@pytest.mark.parametrize("tokens,topk", [(1, 1), (1, 2), (4, 2), (64, 2)])
def test_moe_int8_weight_on_input(tokens, topk):
    config = (tokens, 8, 128, 256, topk)
    x, w1, w2, weights, ids, s1, s2 = _make_int8_benchmark_inputs(config)
    weights[:, 0] = 0.25
    if topk == 2:
        weights[:, 1] = 0.75
    actual = fused_experts_impl(
        x,
        w1,
        w2,
        weights,
        ids,
        apply_router_weight_on_input=True,
        use_int8_w8a8=True,
        per_channel_quant=True,
        w1_scale=s1,
        w2_scale=s2,
    )
    ref = torch_fused_moe_int8_reference(
        x, w1, w2, weights, ids, s1, s2, weight_on_input=True
    )
    assert_moe_close(actual, ref, "int8")


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    vendor_name not in ("mthreads", "thead") or not RUN_LARGE_MOE_TESTS,
    reason="large grouped W8A8 activation boundary (~5 GiB)",
)
def test_grouped_moe_wide_padded_activation():
    # M=32768, topk=8: moving one route between two balanced experts
    # adds a 128-row tile. The last real rows start beyond INT32_MAX.
    rows, width = 32768 * 8 + 128, 4096
    gate_up = torch.zeros((rows, 2 * width), device=device, dtype=torch.bfloat16)
    gate_up[-1].fill_(1)
    if vendor_name == "thead":
        from flaggems_vllm.runtime.backend._thead.ops.fused_moe import (
            silu_mul_quant_i8_kernel,
        )

        out = torch.empty((rows, width), device=device, dtype=torch.int8)
        scale = torch.empty(rows, device=device, dtype=torch.float32)
        padded = torch.tensor([rows], dtype=torch.int32, device=device)
        silu_mul_quant_i8_kernel[(rows,)](
            gate_up, out, scale, padded, width, num_warps=4
        )
        qmax = 127
    else:
        from flaggems_vllm.runtime.backend._mthreads.ops.fused_moe import (
            _fp8_dense_silu_quant,
        )

        out = torch.empty((rows, width), device=device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((rows, width // 128), device=device, dtype=torch.float32)
        _fp8_dense_silu_quant[(rows, width // 512)](
            gate_up, out, scale, width, width // 128, 512, 4
        )
        qmax = 448
    assert (out[-1].float() == qmax).all()
    assert (out[-2].float() == 0).all()
    torch.testing.assert_close(
        scale[-1] * qmax, torch.full_like(scale[-1], 0.73105858), rtol=1e-4, atol=1e-6
    )


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "thead", reason="PPU TLE capability probe")
def test_grouped_int8_tle_probe():
    from types import SimpleNamespace

    from flaggems_vllm.runtime.backend._thead.ops.fused_moe import _supports_grouped_tle

    def broken(features):
        raise KeyError("unknown primitive on an older build")

    assert not _supports_grouped_tle(SimpleNamespace())
    assert not _supports_grouped_tle(SimpleNamespace(is_tle_supported=broken))
    assert not _supports_grouped_tle(SimpleNamespace(is_tle_supported=lambda _: False))
    assert _supports_grouped_tle(
        SimpleNamespace(is_tle_supported=lambda f: f == ("load",))
    )


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "mthreads", reason="MUSA per-tensor FP8")
@pytest.mark.parametrize("static", [False, True])
def test_moe_fp8_tensor_scale(static):
    from flaggems_vllm.runtime.backend._mthreads.ops.fused_moe import _fp8_quantize

    # Unequal row peaks, a zero row and a final partial tile. A per-token
    # implementation would map 1 to 448 instead of 28 in the dynamic case.
    x = torch.zeros((1025, 1025), dtype=torch.bfloat16, device=device)
    x[0].fill_(1)
    x[-1, -1] = -16
    expected = torch.tensor([1 / 32 if static else 16 / 448], device=device)
    q, scale = _fp8_quantize(x, expected if static else None, False)
    torch.testing.assert_close(scale, expected)
    ref = (x.float() / expected).clamp(-448, 448).to(torch.float8_e4m3fn)
    torch.testing.assert_close(q.float(), ref.float(), rtol=0, atol=0)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    vendor_name not in ("mthreads", "thead"), reason="dense W8A8 dispatch"
)
def test_grouped_moe_strided_scale(monkeypatch):
    from importlib import import_module

    moe = import_module(f"flaggems_vllm.runtime.backend._{vendor_name}.ops.fused_moe")
    shape = (512, 8, 256, 128, 8)
    if vendor_name == "thead":
        x, w1, w2, weights, ids, s1, s2 = _make_int8_benchmark_inputs(shape)
        options = dict(use_int8_w8a8=True, per_channel_quant=True)
        path = "_run_grouped_int8"
    else:
        x, w1, w2, weights, ids, s1, s2 = _make_fp8_blockwise_inputs(
            shape, [128, 128], positive_scales=True
        )
        options = dict(use_fp8_w8a8=True, block_shape=[128, 128])
        path = "_dense_fused_moe_fp8"

    def run(scale):
        return fused_experts_impl(
            x, w1, w2, weights, ids, w1_scale=scale, w2_scale=s2, **options
        )

    expected = run(s1)
    strided = torch.stack((s1, torch.zeros_like(s1)), dim=-1)[..., 0]

    def reject(*args, **kwargs):
        pytest.fail("unexpected fast path for strided quantization scales")

    monkeypatch.setattr(moe, path, reject)
    # The strided-scale fallback and the dense/grouped fast path can round
    # slightly differently; the scan below is about dispatch, not precision.
    torch.testing.assert_close(run(strided), expected, rtol=0.02, atol=0.02)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX per-stage MoE tuning")
@pytest.mark.parametrize("tle_enabled", [False, True])
def test_metax_tle_stage_collision(monkeypatch, tle_enabled):
    import flaggems_vllm.runtime.backend._metax.ops.fused_moe as moe

    monkeypatch.setattr(moe, "fused_moe_tle_available", lambda: tle_enabled)
    monkeypatch.setattr(moe, "get_moe_configs", lambda *args: None)

    def config(hidden, intermediate, stage):
        return moe.try_get_optimal_moe_config(
            (256, 2 * intermediate, hidden),
            (256, hidden, intermediate),
            8,
            "bf16",
            1036,
            256,
            gemm_stage=stage,
        )

    assert not config(512, 1024, "gemm1").get("METAX_TLE_GEMM2")
    assert bool(config(2048, 512, "gemm2").get("METAX_TLE_GEMM2")) == tle_enabled


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX down projection bias")
def test_metax_tle_down_bias(monkeypatch):
    import flaggems_vllm.runtime.backend._metax.ops.fused_moe as moe

    def reject(*args, **kwargs):
        pytest.fail("TLE GEMM2 cannot apply bias")

    monkeypatch.setattr(moe, "launch_metax_tle_gemm2", reject)
    m, e, h, i, k = 1036, 256, 2048, 512, 8
    opts = dict(device=device, dtype=torch.bfloat16)
    x = torch.zeros((m, h), **opts)
    w1 = torch.zeros((e, 2 * i, h), **opts)
    w2 = torch.zeros((e, h, i), **opts)
    ids = torch.arange(k, device=device, dtype=torch.int32).repeat(m, 1)
    weights = torch.full((m, k), 1 / k, device=device, dtype=torch.float32)
    result = fused_experts_impl(
        x, w1, w2, weights, ids, w2_bias=torch.ones((e, h), **opts)
    )
    torch.testing.assert_close(result, torch.ones_like(x), rtol=0, atol=0)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend row quantizer grid")
def test_moe_int8_quantize_grid_tail():
    from flaggems_vllm.runtime.backend._ascend.ops.fused_moe import _quantize_int8

    x = torch.zeros((65537, 3072), device=device, dtype=torch.bfloat16)
    x[::32768, 0] = 127
    q, scale = _quantize_int8(x)
    torch.testing.assert_close(scale[::32768], torch.ones_like(scale[::32768]))
    assert (q[::32768, 0] == 127).all()
    assert (q[1::32768, 0] == 0).all()


def _expert_counts(ids, num_experts):
    valid = (ids >= 0) & (ids < num_experts)
    return torch.bincount(ids[valid].to(torch.int64), minlength=num_experts)


def _set_route_pattern(ids, weights, mode, num_experts, topk, seed=0):
    """Fill fixed-address routing tensors with a requested distribution."""
    num_tokens = ids.shape[0]
    if mode == "all_invalid":
        ids.fill_(-1)
        weights.zero_()
        return
    torch.manual_seed(seed)
    if mode == "skew":
        route = torch.arange(topk, device=ids.device, dtype=ids.dtype)
        new_ids = route.unsqueeze(0).expand(num_tokens, topk).contiguous()
        new_weights = torch.full(
            (num_tokens, topk),
            1.0 / topk,
            device=weights.device,
            dtype=weights.dtype,
        )
    else:
        gating = torch.randn(
            num_tokens, num_experts, device=ids.device, dtype=torch.float32
        )
        new_weights, new_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
        new_weights = new_weights / new_weights.sum(dim=-1, keepdim=True)
        new_ids = new_ids.to(ids.dtype)
        new_weights = new_weights.to(weights.dtype)
    ids.copy_(new_ids)
    weights.copy_(new_weights)


def _invalid_route_variants(ids, weights, num_experts):
    """Build mixed/all-invalid routing variants plus their clamped reference."""
    variants = []

    def add(name, mutate):
        new_ids = ids.clone()
        new_weights = weights.clone()
        mutate(new_ids, new_weights)
        variants.append((name, new_ids, new_weights))

    def pad(vi, vw):
        vi[0, 0] = -1
        vw[0, 0] = 0.0

    def out_of_range(vi, vw):
        vi[1, 0] = num_experts + 3
        vw[1, 0] = 0.0

    def invalid_nonzero_weight(vi, vw):
        vi[2, 0] = -1
        vw[2, 0] = 0.5

    def all_invalid_row(vi, vw):
        vi[3, :] = -1
        vw[3, :] = 0.0

    def all_invalid_batch(vi, vw):
        vi.fill_(-1)
        vw.zero_()

    def valid_zero(vi, vw):
        vi[4, 0] = 0
        vw[4, 0] = 1.0 / ids.shape[1]

    for name, fn in (
        ("pad", pad),
        ("oob", out_of_range),
        ("invalid_weight", invalid_nonzero_weight),
        ("all_invalid_row", all_invalid_row),
        ("all_invalid_batch", all_invalid_batch),
        ("valid_zero", valid_zero),
    ):
        add(name, fn)
    return variants


def _invalid_reference(ids, weights, num_experts):
    valid = (ids >= 0) & (ids < num_experts)
    return (
        torch.where(valid, ids, torch.zeros_like(ids)),
        torch.where(valid, weights, torch.zeros_like(weights)),
    )


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    vendor_name != "mthreads", reason="MUSA dense FP8 native graph capture"
)
def test_mthreads_dense_fp8_graph_replay(monkeypatch):
    from importlib import import_module

    moe = import_module("flaggems_vllm.runtime.backend._mthreads.ops.fused_moe")
    if not getattr(moe, "_HAS_TLE", False):
        pytest.skip("dense FP8 path needs TLE")
    api = torch.musa
    graph_type = getattr(api, "MUSAGraph", None)
    if graph_type is None or not hasattr(api, "graph"):
        pytest.skip("Device runtime has no graph API")
    shape = (512, 16, 256, 128, 4)
    x, w1, w2, weights, ids, s1, s2 = _make_fp8_blockwise_inputs(
        shape, [128, 128], positive_scales=True
    )
    options = dict(use_fp8_w8a8=True, block_shape=[128, 128])

    def run():
        return fused_experts_impl(
            x, w1, w2, weights, ids, w1_scale=s1, w2_scale=s2, **options
        )

    fast = moe._dense_fused_moe_fp8
    calls = {"n": 0}

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return fast(*args, **kwargs)

    monkeypatch.setattr(moe, "_dense_fused_moe_fp8", wrapped)
    stream = api.Stream()
    stream.wait_stream(api.current_stream())
    with api.stream(stream), monkeypatch.context() as patch:
        # Warm the exact capture variant (worst-case rows/descriptors).
        patch.setattr(moe, "_stream_is_capturing", lambda: True)
        run()
    stream.synchronize()
    calls["n"] = 0
    graph = graph_type()
    with api.stream(stream):
        with api.graph(graph, stream=stream):
            actual = run()
    assert calls["n"] == 1, "capture must execute the dense FP8 fast path"
    torch_device_fn.synchronize()

    prev_counts = None
    for mode, seed in (("uniform", 0), ("skew", 1), ("all_invalid", 2), ("recover", 3)):
        _set_route_pattern(ids, weights, mode, shape[1], shape[4], seed)
        counts = _expert_counts(ids, shape[1])
        if mode == "all_invalid":
            assert int(counts.sum()) == 0
        else:
            assert int(counts.sum()) == ids.numel()
        if prev_counts is not None:
            assert not torch.equal(
                counts, prev_counts
            ), f"routing did not change: {mode}"
        prev_counts = counts
        graph.replay()
        torch_device_fn.synchronize()
        expected = run()
        torch_device_fn.synchronize()
        if mode == "all_invalid":
            torch.testing.assert_close(actual, torch.zeros_like(actual), rtol=0, atol=0)
        else:
            assert_moe_close(actual, expected, "fp8_blockwise", msg=mode)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "thead", reason="T-Head grouped INT8 native graph")
def test_thead_grouped_graph_replay(monkeypatch):
    from importlib import import_module

    moe = import_module("flaggems_vllm.runtime.backend._thead.ops.fused_moe")
    api = torch.cuda
    graph_type = getattr(api, "CUDAGraph", None)
    if graph_type is None or not hasattr(api, "graph"):
        pytest.skip("Device runtime has no graph API")
    shape = (1024, 16, 256, 128, 4)
    x, w1, w2, weights, ids, s1, s2 = _make_int8_benchmark_inputs(shape)
    options = dict(use_int8_w8a8=True, per_channel_quant=True)

    def run():
        return fused_experts_impl(
            x, w1, w2, weights, ids, w1_scale=s1, w2_scale=s2, **options
        )

    fast = moe._run_grouped_int8
    calls = {"n": 0}

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return fast(*args, **kwargs)

    monkeypatch.setattr(moe, "_run_grouped_int8", wrapped)
    stream = api.Stream()
    stream.wait_stream(api.current_stream())
    with api.stream(stream), monkeypatch.context() as patch:
        patch.setattr(moe, "_stream_is_capturing", lambda: True)
        run()
    stream.synchronize()
    calls["n"] = 0
    graph = graph_type()
    with api.stream(stream):
        with api.graph(graph, stream=stream):
            actual = run()
    assert calls["n"] == 1, "capture must execute the grouped INT8 fast path"
    torch_device_fn.synchronize()

    prev_counts = None
    for mode, seed in (("uniform", 0), ("skew", 1), ("all_invalid", 2), ("recover", 3)):
        _set_route_pattern(ids, weights, mode, shape[1], shape[4], seed)
        counts = _expert_counts(ids, shape[1])
        if mode == "all_invalid":
            assert int(counts.sum()) == 0
        else:
            assert int(counts.sum()) == ids.numel()
        if prev_counts is not None:
            assert not torch.equal(
                counts, prev_counts
            ), f"routing did not change: {mode}"
        prev_counts = counts
        graph.replay()
        torch_device_fn.synchronize()
        expected = run()
        torch_device_fn.synchronize()
        if mode == "all_invalid":
            torch.testing.assert_close(actual, torch.zeros_like(actual), rtol=0, atol=0)
        else:
            assert_moe_close(actual, expected, "int8", msg=mode)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    vendor_name not in ("mthreads", "thead", "hygon", "metax"),
    reason="backend expert-map dispatch",
)
def test_fused_moe_expert_map_remote_routes_zero():
    """Exercise the remote-expert (-1) blocks in the vendor fused kernels."""
    local_experts, global_experts, topk = 4, 8, 2
    hidden_size, intermediate_size = 256, 128
    x = torch.randn(64, hidden_size, device=device, dtype=torch.bfloat16)
    w1 = torch.randn(
        local_experts,
        2 * intermediate_size,
        hidden_size,
        device=device,
        dtype=torch.bfloat16,
    ) * (hidden_size**-0.5)
    w2 = torch.randn(
        local_experts,
        hidden_size,
        intermediate_size,
        device=device,
        dtype=torch.bfloat16,
    ) * (intermediate_size**-0.5)
    ids = torch.arange(64 * topk, device=device, dtype=torch.int32) % global_experts
    ids = ids.view(64, topk).contiguous()
    weights = torch.full((64, topk), 1.0 / topk, device=device, dtype=torch.float32)
    expert_map = torch.tensor(
        [0, 1, 2, 3, -1, -1, -1, -1], device=device, dtype=torch.int32
    )

    result = fused_experts_impl(
        x,
        w1,
        w2,
        weights,
        ids,
        global_num_experts=global_experts,
        expert_map=expert_map,
    )
    remote = (ids < 0) | (ids >= local_experts)
    exp_ids = torch.where(remote, torch.zeros_like(ids), ids)
    exp_weights = torch.where(remote, torch.zeros_like(weights), weights)
    expected = fused_experts_impl(x, w1, w2, exp_weights, exp_ids)
    torch_device_fn.synchronize()
    assert_moe_close(result, expected, "plain", msg="expert_map_remote")


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "mthreads", reason="MUSA invalid routing")
def test_mthreads_dense_fp8_invalid_routes():
    shape = (512, 16, 256, 128, 4)
    x, w1, w2, weights, ids, s1, s2 = _make_fp8_blockwise_inputs(
        shape, [128, 128], positive_scales=True
    )
    options = dict(use_fp8_w8a8=True, block_shape=[128, 128])
    for name, variant_ids, variant_weights in _invalid_route_variants(
        ids, weights, shape[1]
    ):
        exp_ids, exp_weights = _invalid_reference(
            variant_ids, variant_weights, shape[1]
        )
        result = fused_experts_impl(
            x, w1, w2, variant_weights, variant_ids, w1_scale=s1, w2_scale=s2, **options
        )
        ref = torch_w8a8_block_fp8_moe(
            x, w1, w2, s1, s2, exp_weights, exp_ids, [128, 128]
        )
        torch_device_fn.synchronize()
        if name == "all_invalid_batch":
            torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)
        else:
            assert_moe_close(result, ref, "fp8_blockwise", msg=name)

    # Non-power-of-two expert count and int64 IDs beyond int32 range.
    shape = (512, 12, 256, 128, 4)
    x, w1, w2, weights, ids, s1, s2 = _make_fp8_blockwise_inputs(
        shape, [128, 128], positive_scales=True
    )
    variant_ids = ids.to(torch.int64)
    variant_weights = weights.clone()
    variant_ids[0, 0] = -1
    variant_weights[0, 0] = 0.0
    variant_ids[1, 0] = 2**40
    variant_weights[1, 0] = 0.0
    exp_ids, exp_weights = _invalid_reference(variant_ids, variant_weights, shape[1])
    result = fused_experts_impl(
        x, w1, w2, variant_weights, variant_ids, w1_scale=s1, w2_scale=s2, **options
    )
    ref = torch_w8a8_block_fp8_moe(x, w1, w2, s1, s2, exp_weights, exp_ids, [128, 128])
    torch_device_fn.synchronize()
    assert_moe_close(result, ref, "fp8_blockwise", msg="non_pow2_int64")


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "mthreads", reason="MUSA BF16 dense routing")
def test_mthreads_dense_bf16_invalid_routes():
    shape = (4096, 8, 256, 256, 2)
    x = torch.randn(shape[0], shape[2], device=device, dtype=torch.bfloat16)
    w1 = torch.randn(
        shape[1], 2 * shape[3], shape[2], device=device, dtype=torch.bfloat16
    ) * (shape[2] ** -0.5)
    w2 = torch.randn(
        shape[1], shape[2], shape[3], device=device, dtype=torch.bfloat16
    ) * (shape[3] ** -0.5)
    gating = torch.randn(shape[0], shape[1], device=device, dtype=torch.float32)
    weights, ids = make_topk_routing(gating, shape[4], torch.bfloat16)
    for name, variant_ids, variant_weights in _invalid_route_variants(
        ids, weights, shape[1]
    ):
        exp_ids, exp_weights = _invalid_reference(
            variant_ids, variant_weights, shape[1]
        )
        result = fused_experts_impl(x, w1, w2, variant_weights, variant_ids)
        expected = fused_experts_impl(x, w1, w2, exp_weights, exp_ids)
        torch_device_fn.synchronize()
        if name == "all_invalid_batch":
            torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)
        else:
            assert_moe_close(result, expected, "plain", msg=name)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "mthreads", reason="MUSA aligned/naive routing")
@pytest.mark.parametrize(
    "shape",
    [(64, 8, 256, 128, 2), (8, 64, 256, 128, 2)],
    ids=lambda s: "aligned" if s[1] == 8 else "naive",
)
def test_mthreads_general_naive_invalid_routes(shape):
    x = torch.randn(shape[0], shape[2], device=device, dtype=torch.bfloat16)
    w1 = torch.randn(
        shape[1], 2 * shape[3], shape[2], device=device, dtype=torch.bfloat16
    ) * (shape[2] ** -0.5)
    w2 = torch.randn(
        shape[1], shape[2], shape[3], device=device, dtype=torch.bfloat16
    ) * (shape[3] ** -0.5)
    gating = torch.randn(shape[0], shape[1], device=device, dtype=torch.float32)
    weights, ids = make_topk_routing(gating, shape[4], torch.bfloat16)
    for name, variant_ids, variant_weights in _invalid_route_variants(
        ids, weights, shape[1]
    ):
        exp_ids, exp_weights = _invalid_reference(
            variant_ids, variant_weights, shape[1]
        )
        result = fused_experts_impl(x, w1, w2, variant_weights, variant_ids)
        expected = fused_experts_impl(x, w1, w2, exp_weights, exp_ids)
        torch_device_fn.synchronize()
        if name == "all_invalid_batch":
            torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)
        else:
            assert_moe_close(result, expected, "plain", msg=name)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "thead", reason="T-Head grouped invalid routing")
@pytest.mark.parametrize("gather", [False, True])
def test_thead_grouped_invalid_routes(gather):
    shape = (1024, 16, 512, 256, 4) if gather else (1024, 16, 256, 128, 4)
    x, w1, w2, weights, ids, s1, s2 = _make_int8_benchmark_inputs(shape)
    options = dict(use_int8_w8a8=True, per_channel_quant=True)
    for name, variant_ids, variant_weights in _invalid_route_variants(
        ids, weights, shape[1]
    ):
        exp_ids, exp_weights = _invalid_reference(
            variant_ids, variant_weights, shape[1]
        )
        result = fused_experts_impl(
            x, w1, w2, variant_weights, variant_ids, w1_scale=s1, w2_scale=s2, **options
        )
        expected = fused_experts_impl(
            x, w1, w2, exp_weights, exp_ids, w1_scale=s1, w2_scale=s2, **options
        )
        torch_device_fn.synchronize()
        if name == "all_invalid_batch":
            torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)
        else:
            assert_moe_close(result, expected, "int8", msg=name)

    # int64 IDs beyond int32 range.
    variant_ids = ids.to(torch.int64)
    variant_weights = weights.clone()
    variant_ids[0, 0] = 2**40
    variant_weights[0, 0] = 0.0
    exp_ids, exp_weights = _invalid_reference(variant_ids, variant_weights, shape[1])
    result = fused_experts_impl(
        x, w1, w2, variant_weights, variant_ids, w1_scale=s1, w2_scale=s2, **options
    )
    expected = fused_experts_impl(
        x, w1, w2, exp_weights, exp_ids, w1_scale=s1, w2_scale=s2, **options
    )
    torch_device_fn.synchronize()
    assert_moe_close(result, expected, "int8", msg="int64_oob")


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "thead", reason="T-Head grouped invalid routing")
def test_thead_grouped_invalid_routes_tle_off(monkeypatch):
    from importlib import import_module

    moe = import_module("flaggems_vllm.runtime.backend._thead.ops.fused_moe")
    monkeypatch.setattr(moe, "_HAS_TLE", False)
    shape = (1024, 16, 256, 128, 4)
    x, w1, w2, weights, ids, s1, s2 = _make_int8_benchmark_inputs(shape)
    options = dict(use_int8_w8a8=True, per_channel_quant=True)
    for name, variant_ids, variant_weights in _invalid_route_variants(
        ids, weights, shape[1]
    ):
        exp_ids, exp_weights = _invalid_reference(
            variant_ids, variant_weights, shape[1]
        )
        result = fused_experts_impl(
            x, w1, w2, variant_weights, variant_ids, w1_scale=s1, w2_scale=s2, **options
        )
        expected = fused_experts_impl(
            x, w1, w2, exp_weights, exp_ids, w1_scale=s1, w2_scale=s2, **options
        )
        torch_device_fn.synchronize()
        if name == "all_invalid_batch":
            torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)
        else:
            assert_moe_close(result, expected, "int8", msg=name)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "mthreads", reason="MUSA FP8 assign kernel bounds")
def test_mthreads_fp8_assign_kernel_invalid_ids():
    from flaggems_vllm.runtime.backend._mthreads.ops.fused_moe import (
        _fp8_assign_kernel,
        _histogram_kernel,
        _padded_offsets_kernel,
    )

    num_tokens, num_experts, topk, BM = 16, 6, 4, 128
    numel = num_tokens * topk
    torch.manual_seed(0)
    ids = torch.randint(
        0, num_experts, (num_tokens, topk), device=device, dtype=torch.int64
    )
    ids[0, 0] = -1
    ids[1, 0] = num_experts
    ids[2, 0] = 2**40
    ids[3, 0] = -7
    valid = (ids >= 0) & (ids < num_experts)
    valid_count = int(valid.sum())
    max_tokens = ((numel + num_experts * (BM - 1) + BM - 1) // BM) * BM
    m_indices = torch.full((max_tokens,), -7, dtype=torch.int32, device=device)
    inv_perm = torch.full((numel,), -999, dtype=torch.int32, device=device)
    meta_hist = torch.zeros(3 * num_experts + 1, dtype=torch.int32, device=device)
    h_counts = meta_hist[:num_experts]
    h_offsets = meta_hist[num_experts : 2 * num_experts + 1]
    h_counters = meta_hist[2 * num_experts + 1 :]
    _histogram_kernel[(triton.cdiv(numel, 2048),)](
        ids.reshape(-1),
        h_counts,
        numel,
        NEXP=num_experts,
        NBINS=triton.next_power_of_2(num_experts),
        BLOCK=2048,
    )
    _padded_offsets_kernel[(1,)](
        h_counts,
        h_offsets,
        E=num_experts,
        BM=BM,
        BLOCK=triton.next_power_of_2(num_experts),
    )
    total = int(h_offsets[num_experts].item())
    _fp8_assign_kernel[(triton.cdiv(numel, 1024),)](
        ids.reshape(-1),
        h_offsets,
        h_counters,
        m_indices,
        inv_perm,
        numel,
        NEXP=num_experts,
        topk=topk,
        BLOCK=1024,
    )
    torch_device_fn.synchronize()
    assert int(h_counts.sum()) == valid_count
    expected_total = sum(
        ((int(c) + BM - 1) // BM) * BM for c in h_counts.tolist() if int(c) > 0
    )
    assert total == expected_total
    invalid_flat = (~valid).reshape(-1)
    assert bool((inv_perm[invalid_flat] == -1).all())
    assert bool((inv_perm[~invalid_flat] >= 0).all())
    assert bool((inv_perm[~invalid_flat] < total).all())
    assert int(h_counters.sum()) == valid_count
    assert int(h_offsets[num_experts].item()) == total
    # Every non-empty expert block has a valid expert ID at its first row.
    for e in range(num_experts):
        if int(h_counts[e]) > 0:
            assert int(m_indices[int(h_offsets[e])].item()) == e
    assert bool((m_indices == -7).any()) or not bool((m_indices < 0).any())


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    vendor_name != "mthreads" or not RUN_LARGE_MOE_TESTS,
    reason="opt-in MUSA nopad invalid routing (~8192 tokens)",
)
def test_mthreads_nopad_invalid_routes(monkeypatch):
    from importlib import import_module

    moe = import_module("flaggems_vllm.runtime.backend._mthreads.ops.fused_moe")
    original = moe.nopad_fused_moe
    calls = {"n": 0}

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(moe, "nopad_fused_moe", wrapped)
    shape = (8192, 8, 256, 128, 2)
    x = torch.randn(shape[0], shape[2], device=device, dtype=torch.bfloat16)
    w1 = torch.randn(
        shape[1], 2 * shape[3], shape[2], device=device, dtype=torch.bfloat16
    ) * (shape[2] ** -0.5)
    w2 = torch.randn(
        shape[1], shape[2], shape[3], device=device, dtype=torch.bfloat16
    ) * (shape[3] ** -0.5)
    gating = torch.randn(shape[0], shape[1], device=device, dtype=torch.float32)
    weights, ids = make_topk_routing(gating, shape[4], torch.bfloat16)
    for name, variant_ids, variant_weights in _invalid_route_variants(
        ids, weights, shape[1]
    ):
        exp_ids, exp_weights = _invalid_reference(
            variant_ids, variant_weights, shape[1]
        )
        result = fused_experts_impl(x, w1, w2, variant_weights, variant_ids)
        expected = fused_experts_impl(x, w1, w2, exp_weights, exp_ids)
        torch_device_fn.synchronize()
        if name == "all_invalid_batch":
            torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)
        else:
            assert_moe_close(result, expected, "plain", msg=name)
    assert calls["n"] > 0, "test shape must dispatch to nopad_fused_moe"


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    vendor_name != "mthreads" or not RUN_LARGE_MOE_TESTS,
    reason="opt-in MUSA dense FP8 graph variants (BM64 / non-fused m_indices)",
)
@pytest.mark.parametrize(
    "shape,fused",
    [
        ((512, 64, 256, 128, 4), 0),
        ((512, 64, 256, 128, 4), 1),
        ((512, 16, 256, 128, 4), 0),
    ],
    ids=["bm64_fused0", "bm64_fused1", "bm128_fused0"],
)
def test_mthreads_dense_fp8_graph_variants(monkeypatch, shape, fused):
    from importlib import import_module

    moe = import_module("flaggems_vllm.runtime.backend._mthreads.ops.fused_moe")
    if not getattr(moe, "_HAS_TLE", False):
        pytest.skip("dense FP8 path needs TLE")
    api = torch.musa
    graph_type = getattr(api, "MUSAGraph", None)
    if graph_type is None or not hasattr(api, "graph"):
        pytest.skip("Device runtime has no graph API")
    x, w1, w2, weights, ids, s1, s2 = _make_fp8_blockwise_inputs(
        shape, [128, 128], positive_scales=True
    )
    options = dict(use_fp8_w8a8=True, block_shape=[128, 128])
    monkeypatch.setattr(moe, "_FP8_MINDICES_FUSED", fused)

    def run():
        return fused_experts_impl(
            x, w1, w2, weights, ids, w1_scale=s1, w2_scale=s2, **options
        )

    stream = api.Stream()
    stream.wait_stream(api.current_stream())
    with api.stream(stream), monkeypatch.context() as patch:
        patch.setattr(moe, "_stream_is_capturing", lambda: True)
        run()
    stream.synchronize()
    graph = graph_type()
    with api.stream(stream):
        with api.graph(graph, stream=stream):
            actual = run()
    _set_route_pattern(ids, weights, "skew", shape[1], shape[4], 7)
    graph.replay()
    torch_device_fn.synchronize()
    expected = run()
    torch_device_fn.synchronize()
    assert_moe_close(actual, expected, "fp8_blockwise", msg=f"fused={fused}")


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    vendor_name != "thead" or not RUN_LARGE_MOE_TESTS,
    reason="opt-in T-Head gather/TLE-off graph variants",
)
@pytest.mark.parametrize("tle_enabled", [False, True])
@pytest.mark.parametrize(
    "shape",
    [(1024, 16, 512, 256, 4), (4096, 16, 512, 256, 8)],
    ids=["bm64", "bm128"],
)
def test_thead_grouped_graph_variants(monkeypatch, tle_enabled, shape):
    from importlib import import_module

    moe = import_module("flaggems_vllm.runtime.backend._thead.ops.fused_moe")
    monkeypatch.setattr(moe, "_HAS_TLE", tle_enabled)
    api = torch.cuda
    graph_type = getattr(api, "CUDAGraph", None)
    if graph_type is None or not hasattr(api, "graph"):
        pytest.skip("Device runtime has no graph API")
    x, w1, w2, weights, ids, s1, s2 = _make_int8_benchmark_inputs(shape)
    options = dict(use_int8_w8a8=True, per_channel_quant=True)

    def run():
        return fused_experts_impl(
            x, w1, w2, weights, ids, w1_scale=s1, w2_scale=s2, **options
        )

    stream = api.Stream()
    stream.wait_stream(api.current_stream())
    with api.stream(stream), monkeypatch.context() as patch:
        patch.setattr(moe, "_stream_is_capturing", lambda: True)
        run()
    stream.synchronize()
    graph = graph_type()
    with api.stream(stream):
        with api.graph(graph, stream=stream):
            actual = run()
    _set_route_pattern(ids, weights, "skew", shape[1], shape[4], 11)
    graph.replay()
    torch_device_fn.synchronize()
    expected = run()
    torch_device_fn.synchronize()
    assert_moe_close(
        actual, expected, "int8", msg=f"gather_tle_{tle_enabled}_{shape[0]}"
    )


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    vendor_name != "mthreads" or not RUN_LARGE_MOE_TESTS,
    reason="opt-in MUSA grouped workspace concurrency check",
)
def test_grouped_moe_fp8_two_streams():
    from flaggems_vllm.runtime.backend._mthreads.ops.fused_moe import (
        _HAS_TLE,
        _dense_fused_moe_fp8,
    )

    if not _HAS_TLE:
        pytest.skip("Grouped FP8 needs TLE")
    args = _make_fp8_blockwise_inputs(
        (512, 8, 256, 128, 8), [128, 128], positive_scales=True
    )
    expected = _dense_fused_moe_fp8(*args)
    zero = torch.zeros_like(args[0])
    streams = (torch.musa.Stream(), torch.musa.Stream())
    for stream in streams:
        stream.wait_stream(torch.musa.current_stream())
    results = []
    for _ in range(4):
        with torch.musa.stream(streams[0]):
            results.append(_dense_fused_moe_fp8(*args))
        with torch.musa.stream(streams[1]):
            results.append(_dense_fused_moe_fp8(zero, *args[1:]))
    for stream in streams:
        stream.synchronize()
    for idx, result in enumerate(results):
        ref = expected if idx % 2 == 0 else torch.zeros_like(expected)
        torch.testing.assert_close(result, ref, rtol=0.01, atol=0.01)


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "metax", reason="requires MetaX GPU")
@pytest.mark.parametrize("num_tokens", [1, 8, 9, 19])
def test_metax_fused_experts_invalid_routes(num_tokens):
    from flaggems_vllm.runtime.backend._metax.ops.fused_moe import _fused_experts_impl

    num_experts, hidden_size, intermediate_size, topk = 256, 2048, 128, 8
    torch.manual_seed(1234)
    w1 = torch.randn(
        num_experts,
        2 * intermediate_size,
        hidden_size,
        device=device,
        dtype=torch.bfloat16,
    ) * (hidden_size**-0.5)
    w2 = torch.randn(
        num_experts, hidden_size, intermediate_size, device=device, dtype=torch.bfloat16
    ) * (intermediate_size**-0.5)
    torch.manual_seed(100 + num_tokens)
    hidden = (
        torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16) * 0.5
    )
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, torch.bfloat16)

    # Row 0: padding (-1) plus an out-of-range positive expert id.
    topk_ids[0, -2:] = -1
    topk_weights[0, -2:] = 0.0
    topk_ids[0, 0] = num_experts + 3
    topk_weights[0, 0] = 0.0
    # M=8 is naive + deferred router weight; M>=9 is aligned.
    if num_tokens >= 8:
        topk_ids[-1, 0] = num_experts + 3
        topk_weights[-1, 0] = 0.0
    if num_tokens >= 9:
        topk_ids[-1, :] = -1
        topk_weights[-1, :] = 0.0

    # Poison caller-supplied workspaces with NaN: aligned routes skip invalid
    # ids during scatter, leaving those GEMM2 cache slots uninitialized.
    workspace2 = torch.full(
        (num_tokens * topk * max(2 * intermediate_size, hidden_size),),
        float("nan"),
        device=device,
        dtype=hidden.dtype,
    )
    workspace13 = torch.full(
        (num_tokens * topk * intermediate_size,),
        float("nan"),
        device=device,
        dtype=hidden.dtype,
    )
    out = torch.full_like(hidden, float("nan"))
    result = _fused_experts_impl(
        hidden,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation="silu",
        global_num_experts=num_experts,
        out=out,
        workspace13=workspace13,
        workspace2=workspace2,
    )
    torch_device_fn.synchronize()
    assert torch.isfinite(result).all()

    # Invalid slots carry zero weight; clamp their ids for the reference so
    # every reference workspace row is initialized (the reference assumes
    # valid ids).
    ref_ids = topk_ids.clamp(min=0, max=num_experts - 1)
    ref = torch_fused_moe_reference(hidden, w1, w2, topk_weights, ref_ids)
    all_invalid = ~(topk_ids >= 0).any(dim=1)
    if all_invalid.any():
        assert torch.equal(result[all_invalid], torch.zeros_like(result[all_invalid]))
    valid_rows = ~all_invalid
    assert_moe_close(result[valid_rows], ref[valid_rows], "plain")


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX INT8 decode fast path")
def test_metax_int8_decode_invalid_routes(monkeypatch):
    """The M=1 INT8 per-channel decode path must skip invalid expert routes."""
    from flaggems_vllm.runtime.backend._metax.ops import fused_moe as moe

    num_experts, hidden_size, intermediate_size, topk = 8, 2048, 2048, 2
    (
        hidden_states,
        w1_int8,
        w2_int8,
        _,
        _,
        w1_scale,
        w2_scale,
    ) = _make_int8_benchmark_inputs(
        (1, num_experts, hidden_size, intermediate_size, topk)
    )

    calls = {"n": 0}
    original_decode = moe._metax_int8_decode

    def counting_decode(*args, **kwargs):
        calls["n"] += 1
        return original_decode(*args, **kwargs)

    monkeypatch.setattr(moe, "_metax_int8_decode", counting_decode)

    def run_routes(ids, weights):
        return fused_experts_impl(
            hidden_states,
            w1_int8,
            w2_int8,
            torch.tensor([weights], device=device, dtype=torch.float32),
            torch.tensor([ids], device=device, dtype=torch.int32),
            use_int8_w8a8=True,
            per_channel_quant=True,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
        )

    ref = run_routes([0, 0], [0.0, 1.0])  # route 0 with output weight 1
    torch_device_fn.synchronize()
    assert calls["n"] >= 1, "expected the M=1 INT8 decode fast path"
    assert torch.isfinite(ref).all()

    # Padding (-1), other negative ids and out-of-range positive ids must all
    # be skipped without indexing weights out of bounds.
    for ids, weights in (
        ([-1, 0], [0.0, 1.0]),
        ([-5, 0], [0.0, 1.0]),
        ([num_experts + 3, 0], [0.0, 1.0]),
    ):
        result = run_routes(ids, weights)
        torch_device_fn.synchronize()
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, ref, rtol=1e-3, atol=1e-4)

    all_invalid = run_routes([num_experts + 3, -1], [0.0, 0.0])
    torch_device_fn.synchronize()
    assert torch.isfinite(all_invalid).all()
    torch.testing.assert_close(all_invalid, torch.zeros_like(all_invalid))


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX small-route alignment")
@pytest.mark.parametrize("tokens", [1, 8, 16, 32, 33])
def test_metax_small_grouped_align_matches_ref(tokens):
    torch.manual_seed(0)
    experts, hidden_size, intermediate_size, topk = 64, 128, 32, 4
    hidden_states = torch.randn(
        tokens, hidden_size, device=device, dtype=torch.bfloat16
    )
    w1 = torch.randn(
        experts,
        intermediate_size * 2,
        hidden_size,
        device=device,
        dtype=torch.bfloat16,
    ) * (1.0 / hidden_size**0.5)
    w2 = torch.randn(
        experts, hidden_size, intermediate_size, device=device, dtype=torch.bfloat16
    ) * (1.0 / intermediate_size**0.5)
    gating = torch.randn(tokens, experts, device=device, dtype=torch.float32)
    topk_weights, topk_ids = make_topk_routing(gating, topk, torch.bfloat16)
    result = fused_experts_impl(hidden_states, w1, w2, topk_weights, topk_ids)
    torch_device_fn.synchronize()
    ref = torch_fused_moe_reference(hidden_states, w1, w2, topk_weights, topk_ids)
    assert_moe_close(result, ref)
