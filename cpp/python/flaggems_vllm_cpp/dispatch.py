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

"""Opt-in native wrappers installed after vendor dispatch."""

import json
import warnings
from functools import update_wrapper
from importlib import import_module
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from types import FunctionType

# Also read by setup_cpp.py, without importing Torch or any device plugin.
WRAPPER_ABI = 8
BACKENDS = {
    "nvidia": "CUDA",
    "hygon": "HCU",
    "iluvatar": "IX",
    "mthreads": "MUSA",
    "cambricon": "MLU",
    "ascend": "NPU",
}
COMMON_OPS = frozenset(
    {
        "add_rms_norm",
        "apply_rotary_pos_emb",
        "cast_sigmoid",
        "combine_topk_swa_indices",
        "compute_global_topk_indices_and_lens",
        "cp_gather_indexer_k_quant_cache",
        "expand_pools_and_append_tail",
        "fused_add_rms_norm",
        "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
        "fused_indexer_weight_scale",
        "fused_kda_gate",
        "fused_kda_gate_chunk_cumsum",
        "fused_kimi_k3_mla_decode_q_concat_ds_mla_insert",
        "fused_kimi_k3_mla_decode_q_concat_kv_cache_insert",
        "fused_kimi_k3_mla_key_concat_ds_mla_insert",
        "fused_kimi_k3_mla_key_concat_kv_cache_insert",
        "fused_kimi_k3_mla_kv_concat",
        "fused_mla_kv_concat",
        "fused_q_kv_rmsnorm",
        "fused_qk_norm_rope",
        "fused_qk_rmsnorm_rope_gate",
        "fused_recurrent_kda_fwd",
        "gate_sigmoid_mul",
        "gemma_rms_norm",
        "hc_combine",
        "hc_expand",
        "mhc_pre",
        "mhc_pre_broadcast",
        "moe_align_block_size",
        "moe_sum",
        "pack_seq_triton",
        "pad_indexer_heads",
        "ple_gate",
        "rejection_sample",
        "silu_and_mul_quant",
        "silu_and_mul_with_clamp",
        "topk_softplus_sqrt",
        "triton_ihc_post",
        "triton_ihc_pre",
        "unpack_seq_triton",
    }
)
ENABLED_OPS = {
    "CUDA": frozenset(),
    # MegaMHC Shifted uses its own host binding and opt-in policy.
    "HCU": frozenset(),
    "IX": frozenset(),
    "MUSA": frozenset(),
    "MLU": COMMON_OPS,
    "NPU": frozenset(),
}


def _load_extension(backend):
    import torch

    module = "flaggems_vllm._cpp_ops"
    spec = find_spec(module)
    if not spec or not spec.origin:
        raise ImportError(f"{module} is not installed")
    manifest = Path(spec.origin).with_name("_cpp_build.json")
    info = json.loads(manifest.read_text(encoding="utf-8"))
    native = f"flag-gems-cpp-{backend.lower()}"
    expected = {
        "backend": backend,
        "wrapper_abi": WRAPPER_ABI,
        "torch": version("torch"),
        "native": f"{native}=={version(native)}",
        "flaggems_vllm": version("flaggems-vllm"),
        "cxx11_abi": int(torch._C._GLIBCXX_USE_CXX11_ABI),
    }
    if not isinstance(info, dict) or any(info.get(k) != v for k, v in expected.items()):
        raise ImportError(f"incompatible native build: {info!r}, expected {expected!r}")
    ext = import_module(module)
    if ext.backend != backend or ext.cxx11_abi != expected["cxx11_abi"]:
        raise ImportError("native backend or Torch ABI mismatch")
    modules = getattr(ext, "_modules", None)
    if (
        getattr(ext, "_wrapper_abi", None) != WRAPPER_ABI
        or not isinstance(modules, dict)
        or modules.keys() != ENABLED_OPS[backend]
        or not all(callable(getattr(ext, name, None)) for name in modules)
    ):
        raise ImportError("incompatible operator bindings")
    return ext


def _public_entry(original, native):
    # Keep inspect.signature, the defining module, annotations and its globals.
    # The leaf module retains the unwrapped launcher for fallback and measurement.
    def call(*args, **kwargs):
        return native(*args, **kwargs)

    entry = FunctionType(
        call.__code__, original.__globals__, original.__name__, closure=call.__closure__
    )
    update_wrapper(entry, original)
    # Pickle resolves functions by module and qualified name. Leave the
    # original name bound to the Python launcher, including for factory ops.
    entry.__qualname__ = "_cpp_" + original.__name__
    entry.__cpp_impl__ = native
    return entry


def install_cpp_ops(namespace, vendor):
    backend = BACKENDS.get(vendor)
    if not ENABLED_OPS.get(backend):
        return
    try:
        ext = _load_extension(backend)
        # Only replace the original public entry, never a vendor override.
        bindings = ext._modules
        updates = {}
        aliases = []
        for name, module in bindings.items():
            original = getattr(import_module(f"flaggems_vllm.ops.{module}"), name)
            if namespace.get(name) is original:
                native = getattr(ext, name)
                entry = _public_entry(original, native)
                updates[name] = entry
                aliases.append(
                    (import_module(entry.__module__), entry.__qualname__, entry)
                )
                # Keep package re-exports consistent, but never replace overrides.
                parts = module.split(".")[:-1]
                for end in range(len(parts) + 1):
                    package = import_module(
                        ".".join(["flaggems_vllm.ops", *parts[:end]])
                    )
                    if getattr(package, name, None) is original:
                        aliases.append((package, name, entry))
        if not updates:
            return
        namespace.update(updates)
        for package, name, entry in aliases:
            setattr(package, name, entry)
    except (ImportError, OSError, ValueError, AttributeError, RuntimeError) as exc:
        warnings.warn(
            f"FlagGems-vllm C++ disabled for {vendor}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
