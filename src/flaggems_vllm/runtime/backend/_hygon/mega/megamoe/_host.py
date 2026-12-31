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

"""Worker-local access to the optional FlagGems-vllm HCU extension for MegaMoE."""

import os
import sys

import triton

HOST_PLAN_ABI_VERSION = 2

_KNOBS = getattr(triton, "knobs", None)
_HOOK_CHAIN = getattr(_KNOBS, "HookChain", None)

_EXTENSION = None
_LAST_LOAD_ERROR: str | None = None


def is_enabled() -> bool:
    """Return True unless the caller disabled the C++ Eager MegaMoE host path."""
    return os.environ.get("FLAGGEMS_MEGAMOE_CPP_LAUNCH", "1") == "1"


def last_load_error() -> str | None:
    """Return the most recent failure reason from ``extension()``, if any."""
    return _LAST_LOAD_ERROR


def clear_cache() -> None:
    """Clear the cached extension reference and last failure reason."""
    global _EXTENSION, _LAST_LOAD_ERROR
    _EXTENSION = None
    _LAST_LOAD_ERROR = None


def extension():
    """Return the prebuilt HCU ``flaggems_vllm._cpp_ops`` extension if available.

    Only successful loads are cached so a process can recover if conditions
    change; ``last_load_error()`` preserves the failure reason for diagnostics.
    """
    global _EXTENSION, _LAST_LOAD_ERROR
    if _EXTENSION is not None:
        return _EXTENSION
    try:
        from flaggems_vllm import _cpp_ops
    except (ImportError, OSError) as exc:
        _LAST_LOAD_ERROR = f"{type(exc).__name__}: {exc}"
        return None
    backend = getattr(_cpp_ops, "backend", None)
    if backend != "HCU":
        _LAST_LOAD_ERROR = f"unexpected _cpp_ops.backend={backend!r} (expected 'HCU')"
        return None
    if not hasattr(_cpp_ops, "create_megamoe_host_plan"):
        _LAST_LOAD_ERROR = "_cpp_ops is missing create_megamoe_host_plan"
        return None
    abi = getattr(_cpp_ops, "HOST_PLAN_ABI_VERSION", None)
    if abi != HOST_PLAN_ABI_VERSION:
        _LAST_LOAD_ERROR = (
            f"unexpected _cpp_ops.HOST_PLAN_ABI_VERSION={abi!r} "
            f"(expected {HOST_PLAN_ABI_VERSION})"
        )
        return None
    _LAST_LOAD_ERROR = None
    _EXTENSION = _cpp_ops
    return _EXTENSION


def _hook_inactive(hook) -> bool:
    if hook is None:
        return True
    if _HOOK_CHAIN is not None and type(hook) is _HOOK_CHAIN:
        return not hook.calls
    # Conservatively treat unknown non-None hook objects as active.
    return False


def hooks_clear(entries=(), runtime_knobs=None) -> bool:
    """Return True only when no Triton/FlagPrism debug or launch hooks are active.

    Covers Triton ``knobs.runtime`` hooks, ``knobs.compilation.instrumentation_mode``,
    FlagPrism ``_components``, and kernel ``pre_run_hooks``.
    """
    knobs = getattr(triton, "knobs", None)
    runtime = (
        runtime_knobs
        if runtime_knobs is not None
        else (getattr(knobs, "runtime", None) if knobs is not None else None)
    )
    if runtime is not None:
        if getattr(runtime, "debug", False):
            return False
        if not _hook_inactive(getattr(runtime, "launch_enter_hook", None)):
            return False
        if not _hook_inactive(getattr(runtime, "launch_exit_hook", None)):
            return False
    if knobs is not None:
        compilation = getattr(knobs, "compilation", None)
        if compilation is not None and getattr(
            compilation, "instrumentation_mode", False
        ):
            return False
    prism = sys.modules.get("flagtree._flagprism")
    if prism is not None and getattr(prism, "_components", None):
        return False
    for entry in entries:
        if getattr(entry, "pre_run_hooks", None):
            return False
        jit_fn = getattr(entry, "jit_function", None)
        if jit_fn is not None and getattr(jit_fn, "pre_run_hooks", None):
            return False
    return True
