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

"""Pinned ``flash_mla`` dense MLA decode workloads and CUDA native resolution."""

import importlib
import importlib.machinery
import importlib.util
import inspect
import sys
from pathlib import Path

import torch

OP_NAME = "flash_mla"
DTYPES = [torch.bfloat16]
IS_INPLACE = False
MUTATED_INPUTS = ()
NATIVE_UNAVAILABLE_REASON = None

_BATCH = 128
_S_Q = 1
_H_Q = 128
_H_KV = 1
_D = 576
_D_V = 512
_BLOCK_SIZE = 64

_SEQLENS = [1024, 2048, 4096, 8192, 16384]

_NATIVE_CANDIDATES = (
    "vllm.third_party.flashmla.flash_mla_interface",
    "flash_mla",
    "vllm.v1.attention.ops.flashmla",
)
_EXT_CACHE_KEY = "_external_flash_mla"
_EXT_IFACE_KEY = "_external_flash_mla_interface"


def _external_sys_path():
    repo_root = Path(__file__).resolve().parents[1]
    baseline_dir = Path(__file__).resolve().parent
    paths = []
    for entry in sys.path:
        try:
            resolved = Path(entry or ".").resolve()
        except OSError:
            continue
        if resolved in (baseline_dir, repo_root):
            continue
        paths.append(entry)
    return paths


def _has_flash_mla_api(module):
    return callable(getattr(module, "flash_mla_with_kvcache", None)) and callable(
        getattr(module, "get_mla_metadata", None)
    )


def _load_external_flash_mla():
    """Find and load the installed external ``flash_mla`` outside the repo."""
    cached = sys.modules.get(_EXT_CACHE_KEY)
    if cached is not None:
        return cached

    spec = importlib.machinery.PathFinder.find_spec("flash_mla", _external_sys_path())
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError("No external module named 'flash_mla'")

    # Prefer loading flash_mla_interface.py directly so sys.modules["flash_mla"]
    # (which holds this baseline module under collect_baseline_nvidia) stays intact.
    for loc in spec.submodule_search_locations or ():
        iface = Path(loc) / "flash_mla_interface.py"
        if iface.is_file():
            iface_spec = importlib.util.spec_from_file_location(_EXT_IFACE_KEY, iface)
            if iface_spec is not None and iface_spec.loader is not None:
                mod = importlib.util.module_from_spec(iface_spec)
                sys.modules[_EXT_IFACE_KEY] = mod
                try:
                    iface_spec.loader.exec_module(mod)
                except Exception:
                    sys.modules.pop(_EXT_IFACE_KEY, None)
                else:
                    if _has_flash_mla_api(mod):
                        sys.modules[_EXT_CACHE_KEY] = mod
                        return mod
                    sys.modules.pop(_EXT_IFACE_KEY, None)

    ext = importlib.util.module_from_spec(spec)
    saved = sys.modules.get("flash_mla")
    sys.modules["flash_mla"] = ext
    try:
        spec.loader.exec_module(ext)
    finally:
        if saved is not None:
            sys.modules["flash_mla"] = saved
        else:
            sys.modules.pop("flash_mla", None)
    sys.modules[_EXT_CACHE_KEY] = ext
    return ext


def _meta_takes_no_args(meta_fn):
    try:
        params = inspect.signature(meta_fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return not any(
        p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for p in params
    )


def _wrap_native(fn, meta_fn):
    no_arg_meta = _meta_takes_no_args(meta_fn)

    def _flash_mla(q, k_cache, block_table, cache_seqlens, head_dim_v, causal=True):
        _, s_q, h_q, _ = q.shape
        h_kv = k_cache.shape[2]
        q_tokens_per_kv = s_q * h_q // h_kv
        meta = (
            meta_fn() if no_arg_meta else meta_fn(cache_seqlens, q_tokens_per_kv, h_kv)
        )
        tile_scheduler_metadata, num_splits = meta
        return fn(
            q,
            k_cache,
            block_table,
            cache_seqlens,
            head_dim_v,
            tile_scheduler_metadata,
            num_splits,
            causal=causal,
        )

    _flash_mla.__name__ = getattr(fn, "__name__", "flash_mla_with_kvcache")
    _flash_mla.__qualname__ = _flash_mla.__name__
    return _flash_mla


def native():
    """Resolve the CUDA FlashMLA KV-cache decode kernel, or None if missing."""
    global NATIVE_UNAVAILABLE_REASON
    errors = []
    for name in _NATIVE_CANDIDATES:
        try:
            module = (
                _load_external_flash_mla()
                if name == "flash_mla"
                else importlib.import_module(name)
            )
            if _has_flash_mla_api(module):
                NATIVE_UNAVAILABLE_REASON = None
                return _wrap_native(
                    module.flash_mla_with_kvcache, module.get_mla_metadata
                )
            errors.append(
                f"{name}: missing callable flash_mla_with_kvcache/get_mla_metadata"
            )
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    NATIVE_UNAVAILABLE_REASON = "; ".join(errors)
    return None


def grid():
    return [{"batch": _BATCH, "seqlen": seqlen} for seqlen in _SEQLENS]


def _layout_dims(binding):
    batch = binding.get("batch", _BATCH)
    seqlen = binding["seqlen"]
    longest = seqlen + 2 * (batch - 1)
    max_seqlen_pad = -(-longest // 256) * 256
    blocks_per_seq = max_seqlen_pad // _BLOCK_SIZE
    num_blocks = batch * blocks_per_seq
    return batch, seqlen, blocks_per_seq, num_blocks


def build_inputs(binding, dtype, device):
    batch, seqlen, blocks_per_seq, num_blocks = _layout_dims(binding)
    generator = torch.Generator(device=device).manual_seed(42)
    cache_seqlens = torch.tensor(
        [seqlen + 2 * i for i in range(batch)],
        dtype=torch.int32,
        device=device,
    )
    q = torch.randn(
        [batch, _S_Q, _H_Q, _D], dtype=dtype, device=device, generator=generator
    )
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).view(
        batch, blocks_per_seq
    )
    k_cache = torch.randn(
        [num_blocks, _BLOCK_SIZE, _H_KV, _D],
        dtype=dtype,
        device=device,
        generator=generator,
    )
    return (q, k_cache, block_table, cache_seqlens, _D_V), {"causal": True}


def key_shape(binding):
    batch = binding.get("batch", _BATCH)
    return [batch, _S_Q, _H_Q, _D, binding["seqlen"]]


def config(binding, dtype):
    batch, seqlen, blocks_per_seq, num_blocks = _layout_dims(binding)
    dt = str(dtype)
    return {
        "inputs": {
            "q": {"shape": [batch, _S_Q, _H_Q, _D], "dtype": dt},
            "k_cache": {"shape": [num_blocks, _BLOCK_SIZE, _H_KV, _D], "dtype": dt},
            "block_table": {
                "shape": [batch, blocks_per_seq],
                "dtype": "torch.int32",
            },
            "cache_seqlens": {"shape": [batch], "dtype": "torch.int32"},
            "head_dim_v": {"scalar": _D_V},
            "causal": {"scalar": True},
        },
        "outputs": {
            "out": {"shape": [batch, _S_Q, _H_Q, _D_V], "dtype": dt},
        },
        "dims": {
            "batch": batch,
            "s_q": _S_Q,
            "h_q": _H_Q,
            "h_kv": _H_KV,
            "d": _D,
            "dv": _D_V,
            "block_size": _BLOCK_SIZE,
            "seqlen": seqlen,
            "causal": True,
        },
    }
